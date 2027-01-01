mod ppo_bindings;
mod search_bindings;
mod v21_bindings;
mod v8_search_bindings;

use arknova_core::data::game_data;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::hex::Zoo;
use arknova_core::ids::{
    BuildingKind, CardId, Continent, Icon, MapId, SupportRow, Terrain, University, N_PLAYERS,
};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::{GameRng, PyMt19937};
use arknova_core::scoring;
use arknova_core::state::GameState;
use arknova_core::{ENGINE_VERSION, ORACLE_EXPECTED_SHA256};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatch};
use arknova_encode::vocab as EV;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::Instant;

pub(crate) fn encoded_batch_to_pydict<'py>(
    py: Python<'py>,
    batch: EncodedBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let b = batch.batch_size;
    let m = batch.total_options;
    let cfg = batch.config;
    let n_sc = cfg.total_scalars();
    let n_sets = cfg.n_set_slots();
    let ms = cfg.max_seats;
    let d = PyDict::new(py);

    d.set_item(
        "scalars",
        PyArray1::from_vec(py, batch.scalars).reshape([b, n_sc])?,
    )?;
    d.set_item(
        "context",
        PyArray1::from_vec(py, batch.context).reshape([b, 2])?,
    )?;
    d.set_item(
        "sets",
        PyArray1::from_vec(py, batch.sets).reshape([b, n_sets])?,
    )?;
    d.set_item(
        "set_extras",
        PyArray1::from_vec(py, batch.set_extras).reshape([b, n_sets, cfg.set_extra_stride()])?,
    )?;
    d.set_item(
        "maps_dyn",
        PyArray1::from_vec(py, batch.maps_dyn).reshape([
            b,
            ms,
            EV::N_CELLS,
            cfg.cell_feature_stride(),
        ])?,
    )?;
    d.set_item(
        "maps_bid",
        PyArray1::from_vec(py, batch.maps_bid).reshape([b, ms])?,
    )?;
    d.set_item(
        "priv_sets",
        PyArray1::from_vec(py, batch.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
    )?;
    d.set_item(
        "priv_positions",
        PyArray1::from_vec(py, batch.priv_positions).reshape([b, EV::PRIV_SLOTS, 1])?,
    )?;
    d.set_item(
        "priv_scalars",
        PyArray1::from_vec(py, batch.priv_scalars).reshape([b, EV::PRIV_SCALARS])?,
    )?;
    d.set_item(
        "option_words",
        PyArray1::from_vec(py, batch.option_words).reshape([m, 3])?,
    )?;
    d.set_item(
        "option_cards",
        PyArray1::from_vec(py, batch.option_cards).reshape([m, 5])?,
    )?;
    d.set_item(
        "option_numbers",
        PyArray1::from_vec(py, batch.option_numbers).reshape([m, EV::OPTION_NUMBERS])?,
    )?;
    if cfg.compact_option_cells {
        d.set_item(
            "option_cell_ids",
            PyArray1::from_vec(py, batch.option_cells).reshape([m, EV::MAX_OPTION_CELLS])?,
        )?;
    } else {
        d.set_item(
            "option_cells",
            PyArray1::from_vec(py, batch.option_cells).reshape([m, EV::N_CELLS])?,
        )?;
    }
    d.set_item(
        "option_slots",
        PyArray1::from_vec(py, batch.option_slots).reshape([m, 5])?,
    )?;
    if !cfg.omit_option_effects {
        d.set_item(
            "option_effects",
            PyArray1::from_vec(py, vec![0.0f32; m * EV::LOOKAHEAD_FEATURES])
                .reshape([m, EV::LOOKAHEAD_FEATURES])?,
        )?;
    }
    d.set_item("counts", PyArray1::from_vec(py, batch.counts))?;
    d.set_item("owner", PyArray1::from_vec(py, batch.owner))?;
    d.set_item("pack_len", batch.pack_len)?;
    Ok(d)
}

#[pyfunction]
fn v17_words() -> Vec<&'static str> {
    EV::WORDS.to_vec()
}

/// Canonical sorted list of all 17 Endgame scoring card IDs (`CardId.0` integers, sorted by `lex_rank`).
#[pyfunction]
fn final_card_ids() -> Vec<u16> {
    game_data().final_card_ids.iter().map(|c| c.0).collect()
}

/// Precomputed 16-bit canonical zoo-card belief tag masks (`uint16[num_cards + 1]`, indexed by `CardId.0`).
#[pyfunction]
fn card_belief_tag_masks<'py>(py: Python<'py>) -> Bound<'py, PyArray1<u16>> {
    PyArray1::from_slice(py, &game_data().belief_tag_masks)
}

/// Fixed feature dimension (`128`) of the strictly public opponent action-history vector.
#[pyfunction]
fn pub_history_dim() -> usize {
    PUB_HISTORY_DIM
}

/// Exact reverse-scan computation of `opp_next_turn_action[0..T]` across SelfPlay & VsOpponent slots
/// (zero off-by-one, zero cross-episode bleed; output values in `{-1, 0, 1, 2, 3, 4}`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn compute_opp_next_turn_targets<'py>(
    py: Python<'py>,
    slot_id: PyReadonlyArray1<'_, i32>,
    episode_id: PyReadonlyArray1<'_, u64>,
    actor: PyReadonlyArray1<'_, u8>,
    done: PyReadonlyArray1<'_, u8>,
    truncated: PyReadonlyArray1<'_, u8>,
    step_turn_action: PyReadonlyArray1<'_, i8>,
    opp_turn_after: PyReadonlyArray1<'_, i8>,
) -> PyResult<Bound<'py, PyArray1<i8>>> {
    let s_vec: Vec<i32>;
    let e_vec: Vec<u64>;
    let a_vec: Vec<u8>;
    let d_vec: Vec<u8>;
    let tr_vec: Vec<u8>;
    let st_vec: Vec<i8>;
    let ot_vec: Vec<i8>;
    let s_sl = match slot_id.as_slice() {
        Ok(x) => x,
        Err(_) => {
            s_vec = slot_id.as_array().iter().copied().collect();
            &s_vec
        }
    };
    let e_sl = match episode_id.as_slice() {
        Ok(x) => x,
        Err(_) => {
            e_vec = episode_id.as_array().iter().copied().collect();
            &e_vec
        }
    };
    let a_sl = match actor.as_slice() {
        Ok(x) => x,
        Err(_) => {
            a_vec = actor.as_array().iter().copied().collect();
            &a_vec
        }
    };
    let d_sl = match done.as_slice() {
        Ok(x) => x,
        Err(_) => {
            d_vec = done.as_array().iter().copied().collect();
            &d_vec
        }
    };
    let tr_sl = match truncated.as_slice() {
        Ok(x) => x,
        Err(_) => {
            tr_vec = truncated.as_array().iter().copied().collect();
            &tr_vec
        }
    };
    let st_sl = match step_turn_action.as_slice() {
        Ok(x) => x,
        Err(_) => {
            st_vec = step_turn_action.as_array().iter().copied().collect();
            &st_vec
        }
    };
    let ot_sl = match opp_turn_after.as_slice() {
        Ok(x) => x,
        Err(_) => {
            ot_vec = opp_turn_after.as_array().iter().copied().collect();
            &ot_vec
        }
    };
    let n = s_sl.len();
    if e_sl.len() != n
        || a_sl.len() != n
        || d_sl.len() != n
        || tr_sl.len() != n
        || st_sl.len() != n
        || ot_sl.len() != n
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "all input arrays to compute_opp_next_turn_targets must have identical length",
        ));
    }
    let out = arknova_search::compute_opp_next_turn_targets(
        s_sl, e_sl, a_sl, d_sl, tr_sl, st_sl, ot_sl,
    );
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn version() -> &'static str {
    ENGINE_VERSION
}

#[pyfunction]
fn slice_scope() -> &'static str {
    arknova_encode::slice_scope()
}

#[pyfunction]
fn encoder_version() -> u32 {
    arknova_search::encoder_version()
}

#[pyfunction]
fn oracle_expected_sha() -> &'static str {
    ORACLE_EXPECTED_SHA256
}

#[pyfunction]
fn all_map_names() -> Vec<&'static str> {
    MapId::ALL_10.iter().map(|m| m.as_str()).collect()
}

#[pyfunction]
fn all_supported_map_names() -> Vec<&'static str> {
    MapId::ALL_25.iter().map(|m| m.as_str()).collect()
}

#[pyfunction]
fn family_balanced_weights(map_pool: Vec<String>) -> PyResult<Vec<f32>> {
    let parsed = parse_map_pool(Some(map_pool))?;
    Ok(MapId::family_balanced_weights(&parsed))
}

#[pyfunction]
fn v19_map_descriptors() -> String {
    let entries: Vec<serde_json::Value> = MapId::ALL_25
        .iter()
        .map(|&m| {
            serde_json::json!({
                "name": m.as_str(),
                "oracle_board_id": m.oracle_board_id(),
                "oracle_onehot_idx": m.oracle_onehot_idx(),
                "family_id": m.family_id(),
                "is_alt_side": m.is_alt_side(),
                "has_twin_side": m.has_twin_side(),
                "mechanic_bits": m.v19_mechanic_bits(),
            })
        })
        .collect();
    serde_json::json!({
        "family_count": MapId::FAMILY_COUNT,
        "mechanic_bits_count": MapId::V19_MECHANIC_BITS,
        "map_onehot_scalar_offset_2p": arknova_encode::v17::EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        }.map_onehot_scalar_offset(),
        "maps": entries,
    })
    .to_string()
}

pub(crate) fn parse_map_pool(map_pool: Option<Vec<String>>) -> PyResult<Vec<MapId>> {
    match map_pool {
        None => Ok(vec![MapId::Map0]),
        Some(names) => {
            if names.is_empty() {
                return Ok(vec![MapId::Map0]);
            }
            let mut out = Vec::with_capacity(names.len());
            for raw in names {
                let low = raw.trim().to_ascii_lowercase();
                if low == "10maps" || low == "all10" || low == "all" {
                    out.extend_from_slice(&MapId::ALL_10);
                    continue;
                }
                if low == "18maps" || low == "all18" {
                    out.extend_from_slice(&MapId::ALL_18);
                    continue;
                }
                if low == "orig8" {
                    out.extend_from_slice(&MapId::ORIG_8);
                    continue;
                }
                if low == "exp7" {
                    out.extend_from_slice(&MapId::EXP_7);
                    continue;
                }
                if low == "25maps" || low == "all25" {
                    out.extend_from_slice(&MapId::ALL_25);
                    continue;
                }
                let mid = MapId::parse(&low).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!("unknown map name '{raw}'"))
                })?;
                out.push(mid);
            }
            Ok(out)
        }
    }
}

/// Zero-copy NumPy 2.x FFI smoke check.
#[pyfunction]
fn numpy_sum_f32(arr: PyReadonlyArray1<'_, f32>) -> PyResult<f64> {
    let slice = arr.as_slice()?;
    Ok(slice.iter().map(|&x| x as f64).sum())
}

/// Cross-language bit-exact verification probe for `PyMt19937` vs CPython 3.12 `random.Random`.
#[pyfunction]
fn rng_probe(seed: u64) -> (Vec<u32>, Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
    let mut rng = PyMt19937::from_seed_u64(seed);
    let u32s: Vec<u32> = (0..10_000).map(|_| rng.next_u32()).collect();

    let ns = [1usize, 2, 3, 5, 7, 8, 13, 16, 31, 32, 50];
    let mut rbs = Vec::with_capacity(ns.len() * 100);
    for _ in 0..100 {
        for &n in &ns {
            rbs.push(rng.randrange(n));
        }
    }

    let mut shufs = Vec::new();
    for &n in &[0usize, 1, 2, 3, 6, 10, 20, 58, 299] {
        let mut arr: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut arr);
        shufs.push(arr);
    }

    let mut choices = Vec::with_capacity(32);
    for n in 1usize..=32 {
        let arr: Vec<usize> = (0..n).collect();
        choices.push(*rng.choice(&arr).expect("non-empty"));
    }

    (u32s, rbs, shufs, choices)
}

/// Step-by-step parity environment wrapping `arknova_core::state::GameState` plus
/// per-seat `PublicKnowledgeTracker`s (`Public-Info v2 + Plan11Stored`).
#[pyclass]
pub(crate) struct ParityEnv {
    pub(crate) state: GameState,
    pub(crate) knowledge: [PublicKnowledgeTracker; N_PLAYERS],
    pub(crate) history: PublicHistoryTracker,
}

#[pymethods]
impl ParityEnv {
    #[new]
    #[pyo3(signature = (seed=0, use_py_rng=true, map_name="map0", seat_maps=None, promo_packs=None, merge_effect_choices=false))]
    fn new(
        seed: u64,
        use_py_rng: bool,
        map_name: &str,
        seat_maps: Option<(String, String)>,
        promo_packs: Option<Vec<String>>,
        merge_effect_choices: bool,
    ) -> PyResult<Self> {
        let gd = game_data();
        let sm = if let Some((m0, m1)) = seat_maps {
            let id0 = MapId::parse(&m0).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("unknown map name '{m0}'"))
            })?;
            let id1 = MapId::parse(&m1).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("unknown map name '{m1}'"))
            })?;
            [id0, id1]
        } else {
            let map_id = MapId::parse(map_name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("unknown map name '{map_name}'"))
            })?;
            [map_id, map_id]
        };
        let promo_mask: u8 = match promo_packs {
            None => 0b11,
            Some(packs) => {
                let mut m: u8 = 0;
                for raw in packs {
                    match raw.trim().to_ascii_lowercase().as_str() {
                        "" | "none" => {}
                        "all" => m |= 0b11,
                        "arcade" => m |= 0b01,
                        "dice-tower-2024" => m |= 0b10,
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown promo pack '{other}'"
                            )));
                        }
                    }
                }
                m
            }
        };
        let (mut state, init_evs) = public_events::capture_public_events_ret(|| {
            engine::new_game_with_seat_maps_and_promos(seed, sm, promo_mask, gd, use_py_rng)
        });
        state.merge_effect_choices = merge_effect_choices;
        let mut knowledge = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];
        for tk in &mut knowledge {
            tk.observe_all(&init_evs);
        }
        Ok(Self {
            state,
            knowledge,
            history: PublicHistoryTracker::new(),
        })
    }

    fn map_name(&self) -> &'static str {
        self.state.seat_maps[0].as_str()
    }

    fn seat_maps(&self) -> (&'static str, &'static str) {
        (self.state.seat_maps[0].as_str(), self.state.seat_maps[1].as_str())
    }

    fn is_over(&self) -> bool {
        self.state.over
    }

    fn to_move(&self) -> PyResult<u8> {
        if self.state.over {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("game is over"));
        }
        Ok(engine::to_move(&self.state))
    }

    fn legal_keys_json(&self) -> Vec<String> {
        let gd = game_data();
        engine::legal_options(&self.state, gd)
            .iter()
            .map(|k| k.to_canonical_json(gd))
            .collect()
    }

    fn n_players(&self) -> usize {
        N_PLAYERS
    }

    fn is_end_triggered(&self) -> bool {
        self.state.end_by.is_some()
    }

    fn break_pos(&self) -> i32 {
        self.state.break_pos
    }

    fn total_turns(&self) -> i32 {
        (self.state.players[0].turns_taken + self.state.players[1].turns_taken) as i32
    }

    fn step(&mut self, idx: usize) -> PyResult<()> {
        if self.state.over {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("game is over"));
        }
        let gd = game_data();
        let opts = engine::legal_options(&self.state, gd);
        if idx >= opts.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "action index {idx} out of range for {} legal options",
                opts.len()
            )));
        }
        let actor = engine::to_move(&self.state);
        let snap = PublicPreSnap::capture(&self.state, actor);
        let evs = public_events::capture_public_events(|| {
            engine::step_trusted(&mut self.state, &opts[idx], gd);
        });
        self.history
            .record_public_action_snap(actor, &snap, &opts[idx], &self.state, gd);
        for tk in &mut self.knowledge {
            tk.observe_all(&evs);
        }
        Ok(())
    }

    /// Mirror `py_room_worker._bring_frame_to_top` for simultaneous per-seat stack blocks
    /// (`action_draft`, `setup_keep`, `discard_hand`, `discard_final`) so chronological
    /// multi-client replay and out-of-order simultaneous queries stay 100% bit-exact.
    fn bring_simultaneous_to_top(&mut self, seat: u8) -> bool {
        if self.state.over || self.state.stack.is_empty() {
            return false;
        }
        let top_kind = self.state.stack.last().unwrap().kind_str();
        if !matches!(
            top_kind,
            "action_draft" | "setup_keep" | "discard_hand" | "discard_final"
        ) {
            return self.state.stack.last().unwrap().player() == seat;
        }
        if self.state.stack.last().unwrap().player() == seat {
            return true;
        }
        let mut idx = self.state.stack.len();
        while idx > 0 {
            idx -= 1;
            let f = &self.state.stack[idx];
            if f.kind_str() != top_kind {
                break;
            }
            if f.player() == seat {
                let frame = self.state.stack.remove(idx);
                self.state.stack.push(frame);
                return true;
            }
        }
        false
    }

    fn step_by_key_json(&mut self, key_json: &str) -> PyResult<()> {
        let gd = game_data();
        let actor = engine::to_move(&self.state);
        let snap = PublicPreSnap::capture(&self.state, actor);
        let matched_opt = engine::legal_options(&self.state, gd)
            .into_iter()
            .find(|k| k.to_canonical_json(gd) == key_json);
        let (res, evs) = public_events::capture_public_events_ret(|| {
            if let Some(ref opt) = matched_opt {
                engine::step_trusted(&mut self.state, opt, gd);
                Ok(())
            } else {
                engine::step_by_key_json(&mut self.state, key_json, gd)
            }
        });
        res.map_err(pyo3::exceptions::PyValueError::new_err)?;
        if let Some(ref opt) = matched_opt {
            self.history
                .record_public_action_snap(actor, &snap, opt, &self.state, gd);
        }
        for tk in &mut self.knowledge {
            tk.observe_all(&evs);
        }
        Ok(())
    }

    #[pyo3(signature = (seat=None))]
    fn pub_history<'py>(&self, py: Python<'py>, seat: Option<u8>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let mut h = [0.0f32; PUB_HISTORY_DIM];
        if !self.state.over {
            let actor = match seat {
                Some(s) => {
                    if (s as usize) >= self.state.n_players() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "seat={s} out of range for n_players={}",
                            self.state.n_players()
                        )));
                    }
                    s
                }
                None => engine::to_move(&self.state),
            };
            self.history.encode_for_actor(actor, &self.state, &mut h);
        }
        Ok(PyArray1::from_slice(py, &h))
    }

    fn snapshot_json(&self) -> String {
        let gd = game_data();
        self.state.to_snapshot_json(gd).to_string()
    }

    fn projected_final_vps(&self) -> [f32; 2] {
        let gd = game_data();
        scoring::projected_final_vps(&self.state, gd)
    }

    fn scores(&self) -> Option<[i32; 2]> {
        self.state.scores
    }

    fn winners(&self) -> PyResult<Vec<u8>> {
        if !self.state.over {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("game not over"));
        }
        Ok(engine::winners(&self.state).to_vec())
    }

    fn top_frame_kind(&self) -> Option<&'static str> {
        self.state.stack.last().map(|f| f.kind_str())
    }

    fn clone_env(&self) -> Self {
        Self {
            state: self.state.clone(),
            knowledge: self.knowledge.clone(),
            history: self.history.clone(),
        }
    }

    fn determinize(&self, actor: u8, det_seed: u64) -> Self {
        let gd = game_data();
        let mut rng = GameRng::fast(det_seed);
        let st_det = determinize::determinize(&self.state, actor, &mut rng, gd);
        // RT-74: Never clone opponent private `PublicKnowledgeTracker` into a determinized world!
        let n_p = self.state.n_players() as u8;
        let sanitized_knowledge = std::array::from_fn(|s| {
            if s as u8 == actor {
                self.knowledge[s].clone()
            } else {
                PublicKnowledgeTracker::new_for_players(s as u8, n_p)
            }
        });
        Self {
            state: st_det,
            knowledge: sanitized_knowledge,
            history: self.history.clone(),
        }
    }

    fn determinize_v2(&self, actor: u8, det_seed: u64) -> Self {
        let gd = game_data();
        let mut rng = GameRng::fast(det_seed);
        let (st_det, _, _) = determinize::constrained_determinize_v2_with_learned_belief_flags(
            &self.state,
            actor,
            &self.knowledge[(actor as usize) % self.knowledge.len()],
            &mut rng,
            gd,
            0.0,
            None,
        );
        // RT-74: Never clone opponent private `PublicKnowledgeTracker` into a determinized world!
        let n_p = self.state.n_players() as u8;
        let sanitized_knowledge = std::array::from_fn(|s| {
            if s as u8 == actor {
                self.knowledge[s].clone()
            } else {
                PublicKnowledgeTracker::new_for_players(s as u8, n_p)
            }
        });
        Self {
            state: st_det,
            knowledge: sanitized_knowledge,
            history: self.history.clone(),
        }
    }

    #[pyo3(signature = (privileged=false, max_seats=2, compact_option_cells=false, omit_option_effects=false, v18_housing=false, enc_v20=false, collect_history=false))]
    #[allow(clippy::too_many_arguments)]
    fn encode_v17<'py>(
        &self,
        py: Python<'py>,
        privileged: bool,
        max_seats: usize,
        compact_option_cells: bool,
        omit_option_effects: bool,
        v18_housing: bool,
        enc_v20: bool,
        collect_history: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.state.over {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("game is over"));
        }
        let gd = game_data();
        let opts = engine::legal_options(&self.state, gd);
        let cfg = EncodeConfig {
            max_seats,
            privileged,
            compact_option_cells,
            omit_option_effects,
            v18_housing: v18_housing || enc_v20,
        };
        if enc_v20 || collect_history {
            let bv20 = arknova_encode::encode_batch_v20(&[(&self.state, opts.as_slice())], cfg, enc_v20, gd);
            let ph = if collect_history {
                let actor = engine::to_move(&self.state);
                let mut h = [0.0f32; arknova_core::public_history::PUB_HISTORY_DIM];
                self.history.encode_for_actor(actor, &self.state, &mut h);
                Some(h.to_vec())
            } else {
                None
            };
            search_bindings::encoded_batch_v20_to_pydict(py, bv20, ph)
        } else {
            let batch = encode_batch(&[(&self.state, opts.as_slice())], cfg, gd);
            encoded_batch_to_pydict(py, batch)
        }
    }
}

#[pyfunction]
#[pyo3(signature = (envs, privileged=false, max_seats=2, compact_option_cells=true, omit_option_effects=true, v18_housing=false, enc_v20=false, collect_history=false))]
#[allow(clippy::too_many_arguments)]
fn encode_v17_batch<'py>(
    py: Python<'py>,
    envs: Vec<PyRef<'py, ParityEnv>>,
    privileged: bool,
    max_seats: usize,
    compact_option_cells: bool,
    omit_option_effects: bool,
    v18_housing: bool,
    enc_v20: bool,
    collect_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let gd = game_data();
    let cfg = EncodeConfig {
        max_seats,
        privileged,
        compact_option_cells,
        omit_option_effects,
        v18_housing: v18_housing || enc_v20,
    };
    let opt_vecs: Vec<_> = envs
        .iter()
        .map(|e| engine::legal_options(&e.state, gd))
        .collect();
    let pairs: Vec<_> = envs
        .iter()
        .zip(opt_vecs.iter())
        .map(|(e, o)| (&e.state, o.as_slice()))
        .collect();
    if enc_v20 || collect_history {
        let bv20 = arknova_encode::encode_batch_v20(&pairs, cfg, enc_v20, gd);
        let ph = if collect_history {
            let mut out = Vec::with_capacity(envs.len() * arknova_core::public_history::PUB_HISTORY_DIM);
            let mut h = [0.0f32; arknova_core::public_history::PUB_HISTORY_DIM];
            for e in &envs {
                let actor = engine::to_move(&e.state);
                e.history.encode_for_actor(actor, &e.state, &mut h);
                out.extend_from_slice(&h);
            }
            Some(out)
        } else {
            None
        };
        search_bindings::encoded_batch_v20_to_pydict(py, bv20, ph)
    } else {
        let batch = encode_batch(&pairs, cfg, gd);
        encoded_batch_to_pydict(py, batch)
    }
}

/// Phase 1 G5 pure-Rust single-core rollout throughput benchmark.
#[pyfunction]
#[pyo3(signature = (n_games=100, seed_start=0, use_py_rng=false))]
fn bench_rollout(n_games: u64, seed_start: u64, use_py_rng: bool) -> (u64, u64, f64) {
    let gd = game_data();
    let t0 = Instant::now();
    let mut total_decisions: u64 = 0;
    let mut finished: u64 = 0;
    let mut policy_rng: u64 =
        0x9E37_79B9_7F4A_7C15 ^ seed_start.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for g in 0..n_games {
        let mut st = engine::new_game(seed_start + g, gd, use_py_rng);
        while !st.over {
            let opts = engine::legal_options(&st, gd);
            let n = opts.len();
            policy_rng ^= policy_rng << 13;
            policy_rng ^= policy_rng >> 7;
            policy_rng ^= policy_rng << 17;
            let idx = (policy_rng as usize) % n;
            engine::step_trusted(&mut st, &opts[idx], gd);
            total_decisions += 1;
        }
        finished += 1;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    (total_decisions, finished, elapsed)
}

/// Phase 1 G5 pure-Rust midgame state clone latency benchmark.
#[pyfunction]
#[pyo3(signature = (seed=0, steps=120, n_clones=100_000))]
fn bench_clone(seed: u64, steps: usize, n_clones: usize) -> (f64, usize) {
    let gd = game_data();
    let mut st = engine::new_game(seed, gd, false);
    let mut r: u64 = 0xD1B5_4A32_D192_ED03 ^ seed;
    for _ in 0..steps {
        if st.over {
            break;
        }
        let opts = engine::legal_options(&st, gd);
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        engine::step_trusted(&mut st, &opts[(r as usize) % opts.len()], gd);
    }
    let t0 = Instant::now();
    let mut acc: usize = 0;
    for _ in 0..n_clones {
        let cloned = std::hint::black_box(st.clone());
        acc = acc.wrapping_add(cloned.players[0].zoo.buildings.len());
    }
    std::hint::black_box(acc);
    let elapsed_ns = t0.elapsed().as_secs_f64() * 1e9;
    (
        elapsed_ns / (n_clones as f64),
        std::mem::size_of::<GameState>(),
    )
}

type BldgSpec = (String, u8, Vec<(i8, i8)>, bool, Option<String>);
type StdQuery = (String, u8, bool, u8, u8, u8, bool, bool, bool);
type SponsorQuery = (String, bool, bool);

/// M1.2 Parity probe for all 17 Marine endgame cards & `projected_final_vps` on synthetic states.
#[pyfunction]
fn m12_scoring_probe(state_json: &str) -> PyResult<String> {
    let gd = game_data();
    let v: serde_json::Value = serde_json::from_str(state_json)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let mut st = engine::new_game(0, gd, true);
    st.final_card_discarded = v["final_card_discarded"].as_bool().unwrap_or(false);
    for (p, pv) in v["players"].as_array().unwrap().iter().enumerate() {
        let pl = &mut st.players[p];
        pl.appeal = pv["appeal"].as_i64().unwrap() as i32;
        pl.conservation = pv["conservation"].as_i64().unwrap() as i32;
        pl.reputation = pv["reputation"].as_i64().unwrap() as i32;
        pl.zoo_cards = pv["zoo_cards"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| gd.id_of(x.as_str().unwrap()).unwrap())
            .collect();
        pl.final_cards = pv["final_cards"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| gd.id_of(x.as_str().unwrap()).unwrap())
            .collect();
        pl.partner_zoos = pv["partner_zoos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| Continent::parse(x.as_str().unwrap()).unwrap())
            .collect();
        pl.universities = pv["universities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| University::parse(x.as_str().unwrap()).unwrap())
            .collect();
        pl.support_history = pv["support_history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|arr| {
                let a = arr.as_array().unwrap();
                let cid = gd.id_of(a[0].as_str().unwrap()).unwrap();
                let row = if a[1].as_str().unwrap() == "base" {
                    SupportRow::Base
                } else {
                    SupportRow::Published
                };
                let tag = a[2].as_str().unwrap().to_string();
                (cid, row, tag)
            })
            .collect();
        pl.zoo = Zoo::new();
        for bv in pv["buildings"].as_array().unwrap() {
            let kind = BuildingKind::parse(bv["kind"].as_str().unwrap()).unwrap();
            let size = bv["size"].as_u64().unwrap() as u8;
            let mut mask = 0u64;
            for c in bv["cells"].as_array().unwrap() {
                let q = c[0].as_i64().unwrap() as i8;
                let r = c[1].as_i64().unwrap() as i8;
                mask |= gd.map0().bits.cell_of(q, r).unwrap().bit();
            }
            let name_id = bv["name"]
                .as_str()
                .and_then(|s| gd.id_of(s))
                .unwrap_or(CardId::NONE);
            let (bid, _) = pl.zoo.place(gd.map0(), kind, size, mask, name_id);
            pl.zoo.buildings[bid as usize].occupied = bv["occupied"].as_bool().unwrap_or(false);
        }
    }

    let mut per_endgame = serde_json::Map::new();
    for &cid in &gd.initial_final_deck {
        let (c0, v0) = scoring::final_conservation_and_value(&st, 0, cid, gd);
        let (c1, v1) = scoring::final_conservation_and_value(&st, 1, cid, gd);
        per_endgame.insert(
            gd.id_str(cid).to_string(),
            serde_json::json!([[c0, v0], [c1, v1]]),
        );
    }
    let proj = scoring::projected_final_vps(&st, gd);
    Ok(serde_json::json!({
        "endgame": per_endgame,
        "projected_final_vps": proj,
    })
    .to_string())
}

/// M1.1 Parity probe: serialize loaded 299 cards & map0 cells as JSON string for Python Oracle diff.
#[pyfunction]
fn m11_catalog_json() -> String {
    let gd = game_data();
    let cards_v: Vec<serde_json::Value> = gd.cards[1..]
        .iter()
        .map(|c| {
            let mut icons = serde_json::Map::new();
            for icon in Icon::ALL {
                let cnt = c.printed_icons[icon.idx()];
                if cnt > 0 {
                    icons.insert(icon.as_str().to_string(), serde_json::json!(cnt));
                }
            }
            let mb = c.marine_building.as_ref().map(|b| {
                serde_json::json!({
                    "size": b.size,
                    "need_rock": b.need_rock,
                    "need_water": b.need_water,
                    "min_border": b.min_border,
                    "is_tunnel": b.is_tunnel,
                })
            });
            serde_json::json!({
                "idx": c.id.0,
                "id": c.id_str,
                "type": c.card_type.as_str(),
                "cost": c.cost,
                "size": c.size,
                "level": c.level,
                "appeal": c.appeal,
                "conservation": c.conservation,
                "reputation": c.reputation,
                "wave": c.wave,
                "reef_dweller": c.reef_dweller,
                "is_small": c.is_small,
                "is_large": c.is_large,
                "is_person_sponsor": c.is_person_sponsor,
                "printed_icons": icons,
                "marine_building": mb,
            })
        })
        .collect();

    let cells_v: Vec<serde_json::Value> = gd
        .map0()
        .cells
        .iter()
        .map(|cell| {
            serde_json::json!({
                "idx": cell.id.0,
                "q": cell.q,
                "r": cell.r,
                "terrain": match cell.terrain {
                    Terrain::Plain => "plain",
                    Terrain::Water => "water",
                    Terrain::Rock => "rock",
                },
                "bonus": cell.bonus.map(|b| b.as_str()),
                "build2_only": cell.build2_only,
            })
        })
        .collect();

    serde_json::json!({
        "cards": cards_v,
        "map0_cells": cells_v,
        "initial_marine_deck_base": gd.initial_marine_deck_base.iter().map(|&id| gd.id_str(id)).collect::<Vec<_>>(),
        "initial_promo_deck_cards": gd.initial_promo_deck_cards.iter().map(|&id| gd.id_str(id)).collect::<Vec<_>>(),
        "initial_final_deck": gd.initial_final_deck.iter().map(|&id| gd.id_str(id)).collect::<Vec<_>>(),
        "initial_base_projects": gd.initial_base_projects.iter().map(|&id| gd.id_str(id)).collect::<Vec<_>>(),
    })
    .to_string()
}

/// M1.1 Parity probe: reconstruct a Zoo from Python building list, evaluate standard & sponsor
/// legal placements, adjacent terrain counts, kiosk income, full cover, expand options & shape keys.
#[pyfunction]
fn m11_zoo_probe(
    buildings: Vec<BldgSpec>,
    std_queries: Vec<StdQuery>,
    sponsor_queries: Vec<SponsorQuery>,
    adj_queries: Vec<(Vec<(i8, i8)>, String)>,
    expand_queries: Vec<(bool, bool)>,
) -> PyResult<String> {
    let gd = game_data();
    let map0 = gd.map0();
    let mut zoo = Zoo::new();

    for (kind_str, size, coords, occupied, name_opt) in buildings {
        let kind = BuildingKind::parse(&kind_str).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("bad kind {kind_str}"))
        })?;
        let mut mask = 0u64;
        for (q, r) in coords {
            let cid = map0.bits.cell_of(q, r).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("bad cell ({q},{r})"))
            })?;
            mask |= cid.bit();
        }
        let name_id = match name_opt {
            Some(s) => gd.id_of(&s).unwrap_or(CardId::NONE),
            None => CardId::NONE,
        };
        let (bid, _) = zoo.place(map0, kind, size, mask, name_id);
        zoo.buildings[bid as usize].occupied = occupied;
    }

    let mask_to_json = |m: u64| -> Vec<[i8; 2]> {
        map0.bits
            .mask_to_coords(m)
            .into_iter()
            .map(|(q, r)| [q, r])
            .collect()
    };

    let std_results: Vec<Vec<Vec<[i8; 2]>>> = std_queries
        .into_iter()
        .map(
            |(kstr, sz, build2, nrock, nwater, minb, adj, anyt, allowt)| {
                let kind = BuildingKind::parse(&kstr).expect("valid kind");
                zoo.legal_placements(
                    map0, kind, sz, build2, nrock, nwater, minb, adj, anyt, allowt,
                )
                .into_iter()
                .map(mask_to_json)
                .collect()
            },
        )
        .collect();

    let sponsor_results: Vec<Vec<Vec<[i8; 2]>>> = sponsor_queries
        .into_iter()
        .map(|(cid_str, build2, anyt)| {
            let cid = gd.id_of(&cid_str).expect("valid sponsor card");
            let spec = gd
                .card(cid)
                .marine_building
                .as_ref()
                .expect("sponsor has marine_building");
            zoo.sponsor_building_spots(map0, spec, build2, anyt)
                .into_iter()
                .map(mask_to_json)
                .collect()
        })
        .collect();

    let adj_results: Vec<u8> = adj_queries
        .into_iter()
        .map(|(coords, tstr)| {
            let mut mask = 0u64;
            for (q, r) in coords {
                mask |= map0.bits.cell_of(q, r).expect("valid cell").bit();
            }
            let terrain = match tstr.as_str() {
                "rock" => Terrain::Rock,
                "water" => Terrain::Water,
                _ => Terrain::Plain,
            };
            zoo.adjacent_terrain(&map0.bits, mask, terrain)
        })
        .collect();

    let expand_results: Vec<Vec<(u8, [i8; 2])>> = expand_queries
        .into_iter()
        .map(|(build2, anyt)| {
            zoo.expand_enclosure_options(map0, build2, anyt)
                .into_iter()
                .map(|(bid, cid)| {
                    let (q, r) = map0.bits.coords[cid.index()];
                    (bid, [q, r])
                })
                .collect()
        })
        .collect();

    let shape_keys: Vec<Vec<[i8; 2]>> = zoo
        .buildings
        .iter()
        .filter(|b| b.cells != 0)
        .map(|b| {
            map0.bits
                .shape_key(b.cells)
                .into_iter()
                .map(|(q, r)| [q, r])
                .collect()
        })
        .collect();

    Ok(serde_json::json!({
        "std": std_results,
        "sponsor": sponsor_results,
        "adj": adj_results,
        "expand": expand_results,
        "kiosk_income": zoo.kiosk_income(&map0.bits),
        "fully_covered": zoo.is_fully_covered(&map0.bits),
        "shape_keys": shape_keys,
    })
    .to_string())
}

#[pymodule]
fn arknova_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ParityEnv>()?;
    m.add_class::<search_bindings::PyEndgameMatchRunner>()?;
    m.add_class::<search_bindings::PyGumbelBatchPool>()?;
    m.add_class::<search_bindings::PyReplayBuffer>()?;
    m.add_class::<search_bindings::PyHeadToHeadRunner>()?;
    m.add_class::<search_bindings::PyMacroSearcher>()?;
    m.add_class::<search_bindings::PyMacroH2HRunner>()?;
    m.add_class::<ppo_bindings::PyPpoVecEnv>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(slice_scope, m)?)?;
    m.add_function(wrap_pyfunction!(encoder_version, m)?)?;
    m.add_function(wrap_pyfunction!(oracle_expected_sha, m)?)?;
    m.add_function(wrap_pyfunction!(all_map_names, m)?)?;
    m.add_function(wrap_pyfunction!(all_supported_map_names, m)?)?;
    m.add_function(wrap_pyfunction!(family_balanced_weights, m)?)?;
    m.add_function(wrap_pyfunction!(v19_map_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_sum_f32, m)?)?;
    m.add_function(wrap_pyfunction!(rng_probe, m)?)?;
    m.add_function(wrap_pyfunction!(m11_catalog_json, m)?)?;
    m.add_function(wrap_pyfunction!(m11_zoo_probe, m)?)?;
    m.add_function(wrap_pyfunction!(m12_scoring_probe, m)?)?;
    m.add_function(wrap_pyfunction!(bench_rollout, m)?)?;
    m.add_function(wrap_pyfunction!(bench_clone, m)?)?;
    m.add_function(wrap_pyfunction!(v17_words, m)?)?;
    m.add_function(wrap_pyfunction!(final_card_ids, m)?)?;
    m.add_function(wrap_pyfunction!(card_belief_tag_masks, m)?)?;
    m.add_function(wrap_pyfunction!(pub_history_dim, m)?)?;
    m.add_function(wrap_pyfunction!(compute_opp_next_turn_targets, m)?)?;
    m.add_function(wrap_pyfunction!(encode_v17_batch, m)?)?;
    m.add_function(wrap_pyfunction!(search_bindings::encode_root_determinizations, m)?)?;
    v21_bindings::register(m)?;
    v8_search_bindings::register_v8_module(m)?;
    Ok(())
}
