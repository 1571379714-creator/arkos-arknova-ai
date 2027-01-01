//! PyO3 bindings for `arknova-search`:
//! - `EndgameMatchRunner` (single-model & dual-model `next_batch_dual`)
//! - `GumbelBatchPool` (unified PCR + full KataGo aux targets)
//! - `ReplayBuffer` (compact Rust ring buffer + zero-copy `push_from_pool` + parallel `sample_batch`)
//! - `HeadToHeadRunner` (`N=100` symmetric paired deals + full behavioral health audit)

use crate::ppo_bindings::{
    extract_opt_bufs, extract_opt_rw, extract_rw, extract_state_bufs, map_ppo_err, verify_disjoint,
};
use crate::{encoded_batch_to_pydict, ParityEnv};
use arknova_core::data::game_data;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::N_PLAYERS;
use arknova_core::public_history::PUB_HISTORY_DIM;
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, GameState};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatchV20};
use arknova_encode::v21::{PackedV21OptionBuffers, PackedV21StateBuffers};
use arknova_encode::vocab as EV;
use arknova_search::{
    AgentSpec, BatchKind, EndgameConfig, EndgameMatchRunner as RustEndgameRunner, ExitDrainBatch,
    GumbelBatchPool as RustPool, GumbelConfig, HeadToHeadRunner as RustH2HRunner, MacroBatchKind,
    MacroConfig, MacroExportConfig, MacroGameResult, MacroH2HRunner as RustMacroH2HRunner,
    ReplayBuffer as RustReplayBuffer, SampledBatch, SiblingDrainBatch,
    SingleMacroRunner as RustSingleMacroRunner, UnifiedAgentSpec, VSearchDrainBatch,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn sampled_batch_to_pydict<'py>(py: Python<'py>, sb: SampledBatch) -> PyResult<Bound<'py, PyDict>> {
    let d = encoded_batch_to_pydict(py, sb.encoded)?;
    d.set_item(
        "improved_policy",
        PyArray1::from_vec(py, sb.improved_policy),
    )?;
    d.set_item("outcome_win", PyArray1::from_vec(py, sb.outcome_win))?;
    d.set_item("vp_margin", PyArray1::from_vec(py, sb.vp_margin))?;
    d.set_item("my_final_vp", PyArray1::from_vec(py, sb.my_final_vp))?;
    d.set_item("opp_final_vp", PyArray1::from_vec(py, sb.opp_final_vp))?;
    d.set_item("my_final_cons", PyArray1::from_vec(py, sb.my_final_cons))?;
    d.set_item("opp_final_cons", PyArray1::from_vec(py, sb.opp_final_cons))?;
    d.set_item(
        "turns_remaining",
        PyArray1::from_vec(py, sb.turns_remaining),
    )?;
    d.set_item("turn_number", PyArray1::from_vec(py, sb.turn_number))?;
    d.set_item(
        "my_final_upgrades",
        PyArray1::from_vec(py, sb.my_final_upgrades),
    )?;
    d.set_item(
        "opp_final_upgrades",
        PyArray1::from_vec(py, sb.opp_final_upgrades),
    )?;
    d.set_item(
        "my_base_projects",
        PyArray1::from_vec(py, sb.my_base_projects),
    )?;
    d.set_item(
        "opp_base_projects",
        PyArray1::from_vec(py, sb.opp_base_projects),
    )?;
    d.set_item("is_full_search", PyArray1::from_vec(py, sb.is_full_search))?;
    d.set_item("actor", PyArray1::from_vec(py, sb.actor))?;
    Ok(d)
}

#[pyclass(name = "EndgameMatchRunner")]
pub struct PyEndgameMatchRunner {
    inner: RustEndgameRunner,
}

#[pymethods]
impl PyEndgameMatchRunner {
    #[new]
    #[pyo3(signature = (
        games,
        det_base_seed=20261127,
        vp_thresh=-18,
        dets=6,
        beam_width=3,
        max_turn_depth=2,
        max_substeps=10,
        max_rollout_steps=40,
        max_cands=10,
        prior_weight=0.004,
        use_privileged_leaf_value=true,
        use_py_rng=false,
        challenger_v18_housing=false,
        challenger_sims=0,
        challenger_build_sims=24,
        challenger_sub_sims=12,
        challenger_privileged=false,
        challenger_num_worlds=1,
        challenger_c_scale=0.1,
        challenger_q_floor=0.25,
        endgame_v18_housing=false,
        endgame_midgame_sims=0,
        endgame_midgame_build_sims=24,
        endgame_midgame_sub_sims=12,
        endgame_midgame_privileged=false,
        endgame_midgame_num_worlds=1,
        endgame_midgame_c_scale=0.1,
        endgame_midgame_q_floor=0.25
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        games: Vec<(u64, Option<u8>)>,
        det_base_seed: u64,
        vp_thresh: i32,
        dets: usize,
        beam_width: usize,
        max_turn_depth: i32,
        max_substeps: usize,
        max_rollout_steps: usize,
        max_cands: usize,
        prior_weight: f32,
        use_privileged_leaf_value: bool,
        use_py_rng: bool,
        challenger_v18_housing: bool,
        challenger_sims: u32,
        challenger_build_sims: u32,
        challenger_sub_sims: u32,
        challenger_privileged: bool,
        challenger_num_worlds: usize,
        challenger_c_scale: f32,
        challenger_q_floor: f32,
        endgame_v18_housing: bool,
        endgame_midgame_sims: u32,
        endgame_midgame_build_sims: u32,
        endgame_midgame_sub_sims: u32,
        endgame_midgame_privileged: bool,
        endgame_midgame_num_worlds: usize,
        endgame_midgame_c_scale: f32,
        endgame_midgame_q_floor: f32,
    ) -> Self {
        let cfg = EndgameConfig {
            vp_thresh,
            dets,
            beam_width,
            max_turn_depth,
            max_substeps,
            max_rollout_steps,
            max_cands,
            prior_weight,
            use_privileged_leaf_value,
        };
        let gd = game_data();
        let mut inner =
            py.detach(|| RustEndgameRunner::new(&games, det_base_seed, cfg, use_py_rng, gd));
        inner.challenger_v18_housing = challenger_v18_housing;
        inner.endgame_v18_housing = endgame_v18_housing;
        if endgame_midgame_sims > 0 {
            inner.endgame_midgame_gumbel_cfg = Some(GumbelConfig {
                full_sims_strategic: endgame_midgame_sims,
                fast_sims_strategic: endgame_midgame_sims,
                full_sims_build: endgame_midgame_build_sims,
                sub_sims: endgame_midgame_sub_sims,
                fast_sims_sub: endgame_midgame_sub_sims,
                full_search_prob: 1.0,
                add_gumbel_noise: false,
                use_privileged_value: endgame_midgame_privileged,
                num_worlds: endgame_midgame_num_worlds.max(1),
                c_scale: endgame_midgame_c_scale,
                q_rescale_floor: endgame_midgame_q_floor,
                ..GumbelConfig::default()
            });
        }
        if challenger_sims > 0 {
            inner.challenger_gumbel_cfg = Some(GumbelConfig {
                full_sims_strategic: challenger_sims,
                fast_sims_strategic: challenger_sims,
                full_sims_build: challenger_build_sims,
                sub_sims: challenger_sub_sims,
                fast_sims_sub: challenger_sub_sims,
                full_search_prob: 1.0,
                add_gumbel_noise: false,
                use_privileged_value: challenger_privileged,
                num_worlds: challenger_num_worlds.max(1),
                c_scale: challenger_c_scale,
                q_rescale_floor: challenger_q_floor,
                ..GumbelConfig::default()
            });
        }
        Self { inner }
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(&'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some((kind, batch)) => {
                let kind_str = match kind {
                    BatchKind::Policy => "policy",
                    BatchKind::ValueOnly => "value",
                    BatchKind::PolicyAndValue => "policy_value",
                };
                let d = encoded_batch_to_pydict(py, batch)?;
                Ok(Some((kind_str, d)))
            }
        }
    }

    /// Dual-model batch dispatcher: `model_id=0` is the challenger (non-endgame seat),
    /// `model_id=1` is the EndgameBot seat (plus all its internal beam/rollout/leaf evals).
    fn next_batch_dual<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch_dual(gd));
        match res {
            None => Ok(None),
            Some((model_id, kind, batch)) => {
                let kind_str = match kind {
                    BatchKind::Policy => "policy",
                    BatchKind::ValueOnly => "value",
                    BatchKind::PolicyAndValue => "policy_value",
                };
                let d = encoded_batch_to_pydict(py, batch)?;
                Ok(Some((model_id, kind_str, d)))
            }
        }
    }

    fn submit_results(
        &mut self,
        py: Python<'_>,
        output: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let data = output.as_slice()?.to_vec();
        let gd = game_data();
        py.detach(|| self.inner.submit_results(&data, gd));
        Ok(())
    }

    fn submit_gumbel_results(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let l = logits.as_slice()?.to_vec();
        let v = values.as_slice()?.to_vec();
        let gd = game_data();
        py.detach(|| self.inner.submit_gumbel_results(&l, &v, gd));
        Ok(())
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let raw = self.inner.results();
        let mut out = Vec::with_capacity(raw.len());
        for r in raw {
            let d = PyDict::new(py);
            d.set_item("seed", r.seed)?;
            d.set_item("endgame_seat", r.endgame_seat)?;
            d.set_item("scores", r.scores.to_vec())?;
            d.set_item("winners", r.winners)?;
            d.set_item("decisions", r.decisions)?;
            d.set_item("endgame_calls", r.endgame_calls)?;
            d.set_item("overrides", r.overrides)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "GumbelBatchPool")]
pub struct PyGumbelBatchPool {
    pub(crate) inner: RustPool,
}

#[pymethods]
impl PyGumbelBatchPool {
    #[new]
    #[pyo3(signature = (
        n_envs,
        base_seed=42,
        num_threads=12,
        full_sims_strategic=64,
        fast_sims_strategic=12,
        full_sims_build=24,
        sub_sims=12,
        fast_sims_sub=8,
        full_search_prob=0.30,
        sub_search_prob_mult=1.0,
        passthrough_prob_thresh=0.90,
        max_passthrough_steps=6,
        max_considered_actions=8,
        build_per_bucket_k=2,
        build_max_cands=24,
        c_visit=50.0,
        c_scale=0.1,
        q_rescale_floor=0.25,
        full_gumbel_scale=1.0,
        fast_gumbel_scale=0.25,
        add_gumbel_noise=true,
        use_privileged_value=false,
        num_worlds=1,
        record_samples=false,
        keep_fast_prob=0.10,
        v18_housing=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_envs: usize,
        base_seed: u64,
        num_threads: usize,
        full_sims_strategic: u32,
        fast_sims_strategic: u32,
        full_sims_build: u32,
        sub_sims: u32,
        fast_sims_sub: u32,
        full_search_prob: f32,
        sub_search_prob_mult: f32,
        passthrough_prob_thresh: f32,
        max_passthrough_steps: usize,
        max_considered_actions: usize,
        build_per_bucket_k: usize,
        build_max_cands: usize,
        c_visit: f32,
        c_scale: f32,
        q_rescale_floor: f32,
        full_gumbel_scale: f32,
        fast_gumbel_scale: f32,
        add_gumbel_noise: bool,
        use_privileged_value: bool,
        num_worlds: usize,
        record_samples: bool,
        keep_fast_prob: f32,
        v18_housing: bool,
    ) -> Self {
        let cfg = GumbelConfig {
            full_sims_strategic,
            fast_sims_strategic,
            full_sims_build,
            sub_sims,
            fast_sims_sub,
            full_search_prob,
            sub_search_prob_mult,
            passthrough_prob_thresh,
            max_passthrough_steps,
            max_considered_actions,
            build_per_bucket_k,
            build_max_cands,
            c_visit,
            c_scale,
            q_rescale_floor,
            full_gumbel_scale,
            fast_gumbel_scale,
            add_gumbel_noise,
            use_privileged_value,
            num_worlds: num_worlds.max(1),
        };
        let gd = game_data();
        let inner = py.detach(|| {
            RustPool::new(
                n_envs,
                cfg,
                base_seed,
                num_threads,
                record_samples,
                keep_fast_prob,
                v18_housing,
                gd,
            )
        });
        Self { inner }
    }

    fn n_envs(&self) -> usize {
        self.inner.n_envs()
    }

    fn set_record_samples(&mut self, on: bool) {
        self.inner.set_record_samples(on);
    }

    fn collect_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let batch = py.detach(|| self.inner.collect_batch(gd));
        encoded_batch_to_pydict(py, batch)
    }

    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let logits_vec = logits.as_slice()?.to_vec();
        let values_vec = values.as_slice()?.to_vec();
        let gd = game_data();
        py.detach(|| self.inner.submit_evals(&logits_vec, &values_vec, gd));
        Ok(())
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("total_evals", s.total_evals)?;
        d.set_item("total_decisions", s.total_decisions)?;
        d.set_item("total_games", s.total_games)?;
        d.set_item("pending_completed_samples", s.pending_completed_samples)?;
        Ok(d)
    }

    #[pyo3(signature = (privileged=false, v18_housing=false))]
    fn drain_encoded_samples<'py>(
        &mut self,
        py: Python<'py>,
        privileged: bool,
        v18_housing: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let gd = game_data();
        let drained = py.detach(|| self.inner.drain_samples());
        if drained.is_empty() {
            return Ok(None);
        }
        let sb = py.detach(|| {
            let refs: Vec<&_> = drained.iter().collect();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .unwrap();
            arknova_search::encode_sample_refs(&refs, &pool, privileged, v18_housing, gd)
        });
        Ok(Some(sampled_batch_to_pydict(py, sb)?))
    }
}

#[pyclass(name = "ReplayBuffer")]
pub struct PyReplayBuffer {
    inner: RustReplayBuffer,
}

#[pymethods]
impl PyReplayBuffer {
    #[new]
    #[pyo3(signature = (capacity=350000, num_threads=12))]
    fn new(capacity: usize, num_threads: usize) -> Self {
        Self {
            inner: RustReplayBuffer::new(capacity, num_threads),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn total_pushed(&self) -> u64 {
        self.inner.total_pushed()
    }

    fn total_full_pushed(&self) -> u64 {
        self.inner.total_full_pushed()
    }

    fn push_from_pool(&mut self, pool: &mut PyGumbelBatchPool) -> usize {
        self.inner.push_from_pool(&mut pool.inner)
    }

    #[pyo3(signature = (batch_size, seed, privileged=false, v18_housing=false))]
    fn sample_batch<'py>(
        &self,
        py: Python<'py>,
        batch_size: usize,
        seed: u64,
        privileged: bool,
        v18_housing: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let sb = py.detach(|| {
            self.inner
                .sample_batch(batch_size, seed, privileged, v18_housing, gd)
        });
        sampled_batch_to_pydict(py, sb)
    }

    #[pyo3(signature = (max_n, privileged=false, v18_housing=false))]
    fn encode_recent<'py>(
        &self,
        py: Python<'py>,
        max_n: usize,
        privileged: bool,
        v18_housing: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let sb = py.detach(|| self.inner.encode_recent(max_n, privileged, v18_housing, gd));
        sampled_batch_to_pydict(py, sb)
    }
}

pub(crate) fn encoded_batch_v20_to_pydict<'py>(
    py: Python<'py>,
    bv20: EncodedBatchV20,
    pub_history: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let enc_v20 = bv20.enc_v20;
    let v20_global = bv20.v20_global;
    let batch = bv20.base;
    let b = batch.batch_size;
    let m = batch.total_options;
    let cfg = batch.config;
    let n_sc = cfg.total_scalars();
    let n_sets = cfg.n_set_slots();
    let ms = cfg.max_seats;
    let se_stride = cfg.set_extra_stride_v20(enc_v20);
    let cell_stride = cfg.cell_feature_stride_v20(enc_v20);
    let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);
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
        PyArray1::from_vec(py, batch.set_extras).reshape([b, n_sets, se_stride])?,
    )?;
    d.set_item(
        "maps_dyn",
        PyArray1::from_vec(py, batch.maps_dyn).reshape([b, ms, EV::N_CELLS, cell_stride])?,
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
        PyArray1::from_vec(py, batch.option_numbers).reshape([m, opt_num_stride])?,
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
    if enc_v20 {
        d.set_item(
            "v20_global",
            PyArray1::from_vec(py, v20_global).reshape([b, EV::V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(ph) = pub_history {
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, ph).reshape([b, PUB_HISTORY_DIM])?,
        )?;
    }
    Ok(d)
}

#[pyclass(name = "HeadToHeadRunner")]
pub struct PyHeadToHeadRunner {
    inner: RustH2HRunner,
}

#[pymethods]
impl PyHeadToHeadRunner {
    #[new]
    #[pyo3(signature = (
        games,
        a_sims=0,
        a_build_sims=16,
        a_sub_sims=8,
        a_privileged=false,
        a_v18_housing=false,
        a_num_worlds=1,
        a_c_scale=0.1,
        a_q_floor=0.25,
        b_sims=0,
        b_build_sims=16,
        b_sub_sims=8,
        b_privileged=false,
        b_v18_housing=false,
        b_num_worlds=1,
        b_c_scale=0.1,
        b_q_floor=0.25,
        det_base_seed=20261205,
        num_threads=12,
        use_py_rng=false,
        map_pool=None,
        b_map_pool=None,
        a_enc_v20=false,
        b_enc_v20=false,
        a_collect_history=false,
        b_collect_history=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        games: Vec<(u64, u8)>,
        a_sims: u32,
        a_build_sims: u32,
        a_sub_sims: u32,
        a_privileged: bool,
        a_v18_housing: bool,
        a_num_worlds: usize,
        a_c_scale: f32,
        a_q_floor: f32,
        b_sims: u32,
        b_build_sims: u32,
        b_sub_sims: u32,
        b_privileged: bool,
        b_v18_housing: bool,
        b_num_worlds: usize,
        b_c_scale: f32,
        b_q_floor: f32,
        det_base_seed: u64,
        num_threads: usize,
        use_py_rng: bool,
        map_pool: Option<Vec<String>>,
        b_map_pool: Option<Vec<String>>,
        a_enc_v20: bool,
        b_enc_v20: bool,
        a_collect_history: bool,
        b_collect_history: bool,
    ) -> PyResult<Self> {
        let parsed_maps = crate::parse_map_pool(map_pool)?;
        let parsed_b_maps = if let Some(bm) = b_map_pool {
            if bm.is_empty() {
                Vec::new()
            } else {
                crate::parse_map_pool(Some(bm))?
            }
        } else {
            Vec::new()
        };
        let spec_a = if a_sims == 0 {
            AgentSpec::Greedy {
                v18_housing: a_v18_housing || a_enc_v20,
                enc_v20: a_enc_v20,
                collect_history: a_collect_history,
            }
        } else {
            AgentSpec::Gumbel {
                strategic_sims: a_sims,
                build_sims: a_build_sims,
                sub_sims: a_sub_sims,
                num_worlds: a_num_worlds.max(1),
                c_scale: a_c_scale,
                q_rescale_floor: a_q_floor,
                privileged_value: a_privileged,
                v18_housing: a_v18_housing || a_enc_v20,
                enc_v20: a_enc_v20,
                collect_history: a_collect_history,
            }
        };
        let spec_b = if b_sims == 0 {
            AgentSpec::Greedy {
                v18_housing: b_v18_housing || b_enc_v20,
                enc_v20: b_enc_v20,
                collect_history: b_collect_history,
            }
        } else {
            AgentSpec::Gumbel {
                strategic_sims: b_sims,
                build_sims: b_build_sims,
                sub_sims: b_sub_sims,
                num_worlds: b_num_worlds.max(1),
                c_scale: b_c_scale,
                q_rescale_floor: b_q_floor,
                privileged_value: b_privileged,
                v18_housing: b_v18_housing || b_enc_v20,
                enc_v20: b_enc_v20,
                collect_history: b_collect_history,
            }
        };
        let gd = game_data();
        let inner = py.detach(|| {
            RustH2HRunner::new_with_seat_map_pools(
                &games,
                &parsed_maps,
                &parsed_b_maps,
                spec_a,
                spec_b,
                det_base_seed,
                num_threads,
                use_py_rng,
                gd,
            )
        });
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<(u8, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some((mid, batch, pub_hist)) => {
                let d = encoded_batch_v20_to_pydict(py, batch, pub_hist)?;
                Ok(Some((mid, d)))
            }
        }
    }

    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let lv = logits.as_slice()?.to_vec();
        let vv = values.as_slice()?.to_vec();
        let gd = game_data();
        py.detach(|| self.inner.submit_evals(&lv, &vv, gd));
        Ok(())
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let gd = game_data();
        let raw = self.inner.results(gd);
        let mut out = Vec::with_capacity(raw.len());
        for r in raw {
            let d = PyDict::new(py);
            d.set_item("seed", r.seed)?;
            d.set_item("seat_a", r.seat_a)?;
            d.set_item("map_name", r.map_id.as_str())?;
            d.set_item("seat_maps", vec![r.seat_maps[0].as_str(), r.seat_maps[1].as_str()])?;
            d.set_item("scores", r.scores.to_vec())?;
            d.set_item("winners", r.winners)?;
            d.set_item("decisions", r.decisions)?;
            d.set_item("truncated", r.truncated)?;
            let mut seats_list = Vec::with_capacity(2);
            for s in &r.seats {
                let sd = PyDict::new(py);
                sd.set_item("score", s.score)?;
                sd.set_item("turns", s.turns)?;
                sd.set_item("final_appeal", s.final_appeal)?;
                sd.set_item("final_cons", s.final_cons)?;
                sd.set_item("upgrades_mask", s.upgrades_mask)?;
                sd.set_item("enclosure_sizes", s.enclosure_sizes.to_vec())?;
                sd.set_item("pavilion_cnt", s.pavilion_cnt)?;
                sd.set_item("kiosk_cnt", s.kiosk_cnt)?;
                sd.set_item("special_bldg_cnt", s.special_bldg_cnt)?;
                sd.set_item("animals_played", s.animals_played)?;
                sd.set_item("sponsors_played", s.sponsors_played)?;
                sd.set_item("projects_supported", s.projects_supported)?;
                sd.set_item("first_proj_turn", s.first_proj_turn)?;
                sd.set_item("first_upg_turn", s.first_upg_turn)?;
                sd.set_item("turn10_appeal", s.turn10_appeal)?;
                sd.set_item("turn10_cons", s.turn10_cons)?;
                sd.set_item("break2_turn", s.break2_turn)?;
                sd.set_item("break2_appeal", s.break2_appeal)?;
                sd.set_item("break2_cons", s.break2_cons)?;
                seats_list.push(sd);
            }
            d.set_item("seats", seats_list)?;
            out.push(d);
        }
        Ok(out)
    }
}


// ============================================================================
// MacroSearch v5.0 PyO3 Bindings (`MacroH2HRunner`, `MacroSearcher`, `encode_root_determinizations`)
// ============================================================================

fn macro_batch_kind_str(kind: MacroBatchKind) -> &'static str {
    match kind {
        MacroBatchKind::PolicyOnly => "policy",
        MacroBatchKind::ValueOnly => "value",
        MacroBatchKind::PolicyAndValue => "policy_value",
        MacroBatchKind::RootBelief => "root_belief",
    }
}

fn write_opt_pub_history_buf(
    target_buf: &Bound<'_, PyDict>,
    hist: &[f32],
) -> PyResult<()> {
    let Some(item) = target_buf.get_item("pub_history")? else {
        return Ok(());
    };
    let mut arr: PyReadwriteArrayDyn<'_, f32> = item.extract().map_err(|e| {
        PyValueError::new_err(format!(
            "buffer key 'pub_history' must be a writable float32 numpy ndarray: {e}"
        ))
    })?;
    let sl = arr.as_slice_mut().map_err(|e| {
        PyValueError::new_err(format!(
            "buffer key 'pub_history' must be C-contiguous and writable: {e}"
        ))
    })?;
    if sl.len() < hist.len() {
        return Err(pyo3::exceptions::PyBufferError::new_err(format!(
            "buffer 'pub_history' too small: len={} < needed={}",
            sl.len(),
            hist.len()
        )));
    }
    sl[..hist.len()].copy_from_slice(hist);
    Ok(())
}

fn hist_to_pyarray2<'py>(py: Python<'py>, hist: &[f32]) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let b = hist.len() / PUB_HISTORY_DIM;
    PyArray1::from_slice(py, hist)
        .reshape([b, PUB_HISTORY_DIM])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape pub_history: {e}")))
}

fn exit_drain_to_pydict<'py>(py: Python<'py>, eb: ExitDrainBatch) -> PyResult<Bound<'py, PyDict>> {
    let b = eb.batch_size;
    let m = eb.total_options;
    let pl = eb.pack_len;
    let cfg = eb.enc_cfg;
    let n_sc = cfg.total_scalars();
    let se = cfg.set_extra_stride();
    let ms = cfg.max_seats;
    let cf = cfg.cell_feature_stride();
    let oc = cfg.option_cell_stride();
    let d = PyDict::new(py);
    d.set_item("batch_size", b)?;
    d.set_item("total_options", m)?;
    d.set_item("pack_len", pl)?;
    d.set_item("scalars", PyArray1::from_vec(py, eb.scalars).reshape([b, n_sc])?)?;
    d.set_item("context", PyArray1::from_vec(py, eb.context).reshape([b, 2])?)?;
    d.set_item(
        "packed_card_ids",
        PyArray1::from_vec(py, eb.packed_card_ids).reshape([b, pl])?,
    )?;
    d.set_item(
        "packed_set_extras",
        PyArray1::from_vec(py, eb.packed_set_extras).reshape([b, pl, se])?,
    )?;
    d.set_item(
        "packed_slot_kind",
        PyArray1::from_vec(py, eb.packed_slot_kind).reshape([b, pl])?,
    )?;
    d.set_item(
        "maps_dyn",
        PyArray1::from_vec(py, eb.maps_dyn).reshape([b, ms, EV::N_CELLS, cf])?,
    )?;
    d.set_item("maps_bid", PyArray1::from_vec(py, eb.maps_bid).reshape([b, ms])?)?;
    d.set_item("option_words", PyArray1::from_vec(py, eb.option_words).reshape([m, 3])?)?;
    d.set_item(
        "option_cards",
        PyArray1::from_vec(py, eb.option_cards).reshape([m, EV::OPTION_CARDS])?,
    )?;
    d.set_item(
        "option_numbers",
        PyArray1::from_vec(py, eb.option_numbers).reshape([m, EV::OPTION_NUMBERS])?,
    )?;
    d.set_item(
        "option_cell_ids",
        PyArray1::from_vec(py, eb.option_cell_ids).reshape([m, oc])?,
    )?;
    d.set_item(
        "option_packed_slots",
        PyArray1::from_vec(py, eb.option_packed_slots).reshape([m, EV::OPTION_CARDS])?,
    )?;
    d.set_item("option_build_cat", PyArray1::from_vec(py, eb.option_build_cat))?;
    d.set_item("counts", PyArray1::from_vec(py, eb.counts))?;
    d.set_item("owner", PyArray1::from_vec(py, eb.owner))?;
    d.set_item("cand_q", PyArray1::from_vec(py, eb.cand_q))?;
    d.set_item("cand_mask", PyArray1::from_vec(py, eb.cand_mask))?;
    d.set_item("prior_prob", PyArray1::from_vec(py, eb.prior_prob))?;
    d.set_item("chosen_idx", PyArray1::from_vec(py, eb.chosen_idx))?;
    d.set_item("greedy_idx", PyArray1::from_vec(py, eb.greedy_idx))?;
    d.set_item("was_searched", PyArray1::from_vec(py, eb.was_searched))?;
    d.set_item("was_override", PyArray1::from_vec(py, eb.was_override))?;
    d.set_item("frame_kind", PyArray1::from_vec(py, eb.frame_kind))?;
    d.set_item("turn_pp", PyArray1::from_vec(py, eb.turn_pp))?;
    d.set_item("outcome_win", PyArray1::from_vec(py, eb.outcome_win))?;
    d.set_item("outcome_mgn", PyArray1::from_vec(py, eb.outcome_mgn))?;
    d.set_item("game_id", PyArray1::from_vec(py, eb.game_id))?;
    d.set_item("deal_seed", PyArray1::from_vec(py, eb.deal_seed))?;
    d.set_item("actor", PyArray1::from_vec(py, eb.actor))?;
    d.set_item("model_id", PyArray1::from_vec(py, eb.model_id))?;
    Ok(d)
}

fn sibling_drain_to_pydict<'py>(
    py: Python<'py>,
    sb: SiblingDrainBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let p = sb.num_pairs;
    let pl = sb.pack_len;
    let cfg = sb.enc_cfg;
    let n_sc = cfg.total_scalars();
    let se = cfg.set_extra_stride();
    let ms = cfg.max_seats;
    let cf = cfg.cell_feature_stride();
    let d = PyDict::new(py);
    d.set_item("num_pairs", p)?;
    d.set_item("pack_len", pl)?;
    d.set_item(
        "leaf_a_scalars",
        PyArray1::from_vec(py, sb.leaf_a_scalars).reshape([p, n_sc])?,
    )?;
    d.set_item(
        "leaf_a_context",
        PyArray1::from_vec(py, sb.leaf_a_context).reshape([p, 2])?,
    )?;
    d.set_item(
        "leaf_a_packed_card_ids",
        PyArray1::from_vec(py, sb.leaf_a_packed_card_ids).reshape([p, pl])?,
    )?;
    d.set_item(
        "leaf_a_packed_set_extras",
        PyArray1::from_vec(py, sb.leaf_a_packed_set_extras).reshape([p, pl, se])?,
    )?;
    d.set_item(
        "leaf_a_packed_slot_kind",
        PyArray1::from_vec(py, sb.leaf_a_packed_slot_kind).reshape([p, pl])?,
    )?;
    d.set_item(
        "leaf_a_maps_dyn",
        PyArray1::from_vec(py, sb.leaf_a_maps_dyn).reshape([p, ms, EV::N_CELLS, cf])?,
    )?;
    d.set_item(
        "leaf_a_maps_bid",
        PyArray1::from_vec(py, sb.leaf_a_maps_bid).reshape([p, ms])?,
    )?;
    d.set_item(
        "leaf_a_priv_sets",
        PyArray1::from_vec(py, sb.leaf_a_priv_sets).reshape([p, EV::PRIV_SLOTS])?,
    )?;
    d.set_item(
        "leaf_a_priv_positions",
        PyArray1::from_vec(py, sb.leaf_a_priv_positions).reshape([p, EV::PRIV_SLOTS, 1])?,
    )?;
    d.set_item(
        "leaf_a_priv_scalars",
        PyArray1::from_vec(py, sb.leaf_a_priv_scalars).reshape([p, EV::PRIV_SCALARS])?,
    )?;
    d.set_item(
        "leaf_b_scalars",
        PyArray1::from_vec(py, sb.leaf_b_scalars).reshape([p, n_sc])?,
    )?;
    d.set_item(
        "leaf_b_context",
        PyArray1::from_vec(py, sb.leaf_b_context).reshape([p, 2])?,
    )?;
    d.set_item(
        "leaf_b_packed_card_ids",
        PyArray1::from_vec(py, sb.leaf_b_packed_card_ids).reshape([p, pl])?,
    )?;
    d.set_item(
        "leaf_b_packed_set_extras",
        PyArray1::from_vec(py, sb.leaf_b_packed_set_extras).reshape([p, pl, se])?,
    )?;
    d.set_item(
        "leaf_b_packed_slot_kind",
        PyArray1::from_vec(py, sb.leaf_b_packed_slot_kind).reshape([p, pl])?,
    )?;
    d.set_item(
        "leaf_b_maps_dyn",
        PyArray1::from_vec(py, sb.leaf_b_maps_dyn).reshape([p, ms, EV::N_CELLS, cf])?,
    )?;
    d.set_item(
        "leaf_b_maps_bid",
        PyArray1::from_vec(py, sb.leaf_b_maps_bid).reshape([p, ms])?,
    )?;
    d.set_item(
        "leaf_b_priv_sets",
        PyArray1::from_vec(py, sb.leaf_b_priv_sets).reshape([p, EV::PRIV_SLOTS])?,
    )?;
    d.set_item(
        "leaf_b_priv_positions",
        PyArray1::from_vec(py, sb.leaf_b_priv_positions).reshape([p, EV::PRIV_SLOTS, 1])?,
    )?;
    d.set_item(
        "leaf_b_priv_scalars",
        PyArray1::from_vec(py, sb.leaf_b_priv_scalars).reshape([p, EV::PRIV_SCALARS])?,
    )?;
    d.set_item("q_a", PyArray1::from_vec(py, sb.q_a))?;
    d.set_item("q_b", PyArray1::from_vec(py, sb.q_b))?;
    d.set_item("v_base_a", PyArray1::from_vec(py, sb.v_base_a))?;
    d.set_item("v_base_b", PyArray1::from_vec(py, sb.v_base_b))?;
    d.set_item("sign_a", PyArray1::from_vec(py, sb.sign_a))?;
    d.set_item("sign_b", PyArray1::from_vec(py, sb.sign_b))?;
    d.set_item("turn_pp", PyArray1::from_vec(py, sb.turn_pp))?;
    d.set_item("game_id", PyArray1::from_vec(py, sb.game_id))?;
    d.set_item("deal_seed", PyArray1::from_vec(py, sb.deal_seed))?;
    d.set_item("world_id", PyArray1::from_vec(py, sb.world_id))?;
    d.set_item("n_common_worlds", PyArray1::from_vec(py, sb.n_common_worlds))?;
    Ok(d)
}

fn vsearch_drain_to_pydict<'py>(
    py: Python<'py>,
    vb: VSearchDrainBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let b = vb.batch_size;
    let pl = vb.pack_len;
    let cfg = vb.enc_cfg;
    let n_sc = cfg.total_scalars();
    let se = cfg.set_extra_stride_v20(vb.enc_v20);
    let ms = cfg.max_seats;
    let cf = cfg.cell_feature_stride_v20(vb.enc_v20);
    let d = PyDict::new(py);
    d.set_item("batch_size", b)?;
    d.set_item("pack_len", pl)?;
    d.set_item("scalars", PyArray1::from_vec(py, vb.scalars).reshape([b, n_sc])?)?;
    d.set_item("context", PyArray1::from_vec(py, vb.context).reshape([b, 2])?)?;
    d.set_item(
        "packed_card_ids",
        PyArray1::from_vec(py, vb.packed_card_ids).reshape([b, pl])?,
    )?;
    d.set_item(
        "packed_set_extras",
        PyArray1::from_vec(py, vb.packed_set_extras).reshape([b, pl, se])?,
    )?;
    d.set_item(
        "packed_slot_kind",
        PyArray1::from_vec(py, vb.packed_slot_kind).reshape([b, pl])?,
    )?;
    d.set_item(
        "maps_dyn",
        PyArray1::from_vec(py, vb.maps_dyn).reshape([b, ms, EV::N_CELLS, cf])?,
    )?;
    d.set_item("maps_bid", PyArray1::from_vec(py, vb.maps_bid).reshape([b, ms])?)?;
    d.set_item(
        "priv_sets",
        PyArray1::from_vec(py, vb.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
    )?;
    d.set_item(
        "priv_positions",
        PyArray1::from_vec(py, vb.priv_positions).reshape([b, EV::PRIV_SLOTS, 1])?,
    )?;
    d.set_item(
        "priv_scalars",
        PyArray1::from_vec(py, vb.priv_scalars).reshape([b, EV::PRIV_SCALARS])?,
    )?;
    d.set_item("z_win", PyArray1::from_vec(py, vb.z_win))?;
    d.set_item("z_margin", PyArray1::from_vec(py, vb.z_margin))?;
    d.set_item("rem_turns", PyArray1::from_vec(py, vb.rem_turns))?;
    d.set_item("rem_breaks", PyArray1::from_vec(py, vb.rem_breaks))?;
    d.set_item("game_id", PyArray1::from_vec(py, vb.game_id))?;
    d.set_item("deal_seed", PyArray1::from_vec(py, vb.deal_seed))?;
    d.set_item("seat", PyArray1::from_vec(py, vb.seat))?;
    d.set_item("model_id", PyArray1::from_vec(py, vb.model_id))?;
    d.set_item("turn_idx", PyArray1::from_vec(py, vb.turn_idx))?;
    d.set_item("turn_pp", PyArray1::from_vec(py, vb.turn_pp))?;
    d.set_item("breaks_done", PyArray1::from_vec(py, vb.breaks_done))?;
    d.set_item("was_searched", PyArray1::from_vec(py, vb.was_searched))?;
    d.set_item("was_override", PyArray1::from_vec(py, vb.was_override))?;
    d.set_item("dq_search", PyArray1::from_vec(py, vb.dq_search))?;
    d.set_item("chosen_idx", PyArray1::from_vec(py, vb.chosen_idx))?;
    if vb.enc_v20 {
        d.set_item(
            "v20_global",
            PyArray1::from_vec(py, vb.v20_global).reshape([b, EV::V20_GLOBAL_DIM])?,
        )?;
    }
    if !vb.pub_history.is_empty() {
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, vb.pub_history).reshape([b, arknova_core::public_history::PUB_HISTORY_DIM])?,
        )?;
    }
    Ok(d)
}

fn copy_1d_f32(a: PyReadonlyArray1<'_, f32>) -> Vec<f32> {
    match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => a.as_array().iter().copied().collect(),
    }
}

fn flatten_belief_2d(
    arr: Option<PyReadonlyArray2<'_, f32>>,
    expected_cols: usize,
    name: &str,
) -> PyResult<Option<Vec<f32>>> {
    match arr {
        None => Ok(None),
        Some(a) => {
            let sh = a.shape();
            if sh.len() != 2 || sh[1] != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "{name} must have shape (B, {expected_cols}), got {sh:?}"
                )));
            }
            let flat = match a.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => a.as_array().iter().copied().collect(),
            };
            Ok(Some(flat))
        }
    }
}

fn parse_unified_spec(d: &Bound<'_, PyDict>) -> PyResult<UnifiedAgentSpec> {
    let kind: String = d
        .get_item("kind")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "greedy".to_string());
    let enc_v21: bool = d
        .get_item("enc_v21")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false);
    let enc_v20: bool = d
        .get_item("enc_v20")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false)
        && !enc_v21;
    let collect_history: bool = d
        .get_item("collect_history")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false)
        || enc_v21;
    let v18: bool = d
        .get_item("v18_housing")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(true)
        || enc_v20
        || enc_v21;
    let max_seats: usize = d
        .get_item("max_seats")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(N_PLAYERS);
    if max_seats != N_PLAYERS {
        return Err(PyValueError::new_err(format!(
            "2P MacroSearch v5 engine requires max_seats={N_PLAYERS} (got {max_seats})"
        )));
    }
    match kind.as_str() {
        "greedy" => Ok(UnifiedAgentSpec::Greedy {
            v18_housing: v18,
            max_seats,
            enc_v20,
            enc_v21,
            collect_history,
        }),
        "gumbel" => {
            let get_u32 = |k: &str, def: u32| -> PyResult<u32> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(def))
            };
            let get_usize = |k: &str, def: usize| -> PyResult<usize> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(def))
            };
            let get_f32 = |k: &str, def: f32| -> PyResult<f32> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(def))
            };
            let get_bool = |k: &str, def: bool| -> PyResult<bool> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(def))
            };
            Ok(UnifiedAgentSpec::Gumbel {
                strategic_sims: get_u32("sims", 64)?,
                build_sims: get_u32("build_sims", 16)?,
                sub_sims: get_u32("sub_sims", 8)?,
                num_worlds: get_usize("num_worlds", 4)?,
                c_scale: get_f32("c_scale", 0.1)?,
                q_rescale_floor: get_f32("q_floor", 0.25)?,
                privileged_value: get_bool("privileged", true)?,
                v18_housing: v18,
                max_seats,
                enc_v20,
                enc_v21,
                collect_history,
            })
        }
        "macro" => {
            let def = MacroConfig::default();
            let get_usize = |k: &str, v0: usize| -> PyResult<usize> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_i32 = |k: &str, v0: i32| -> PyResult<i32> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_f32 = |k: &str, v0: f32| -> PyResult<f32> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_u8 = |k: &str, v0: u8| -> PyResult<u8> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_u16 = |k: &str, v0: u16| -> PyResult<u16> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_u32 = |k: &str, v0: u32| -> PyResult<u32> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let get_bool = |k: &str, v0: bool| -> PyResult<bool> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let terminal_anchor_mode = get_u8("terminal_anchor_mode", def.terminal_anchor_mode)?;
            if terminal_anchor_mode > 2 {
                return Err(PyValueError::new_err(format!(
                    "terminal_anchor_mode must be 0, 1, or 2 (got {terminal_anchor_mode})"
                )));
            }
            let score_center_scale = get_f32("score_center_scale", def.score_center_scale)?;
            if !score_center_scale.is_finite() || score_center_scale <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "score_center_scale must be finite and > 0 (got {score_center_scale})"
                )));
            }
            let race_t_stop = get_f32("race_t_stop", def.race_t_stop)?;
            if !race_t_stop.is_finite() || race_t_stop <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "race_t_stop must be finite and > 0 (got {race_t_stop})"
                )));
            }
            let opp_pikl_eta = get_f32("opp_pikl_eta", def.opp_pikl_eta)?;
            if !opp_pikl_eta.is_finite() || opp_pikl_eta < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "opp_pikl_eta must be finite and >= 0 (got {opp_pikl_eta})"
                )));
            }
            let upgrade_prior_weight = get_f32("upgrade_prior_weight", def.upgrade_prior_weight)?;
            if !upgrade_prior_weight.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "upgrade_prior_weight must be finite (got {upgrade_prior_weight})"
                )));
            }
            let belief_hand_mode = match d.get_item("belief_hand_mode")? {
                Some(v) => {
                    let s: String = v.extract()?;
                    determinize::BeliefHandMode::parse_str(&s).map_err(PyValueError::new_err)?
                }
                None => def.belief_hand_mode,
            };
            let me_next_cands = get_usize("me_next_cands", def.me_next_cands)?;
            if me_next_cands == 1 {
                eprintln!(
                    "[WARN arknova-search] me_next_cands=1 degenerates to 2-ply (3-ply follow-up requires me_next_cands >= 2); use 0 for 2-ply or >= 2 for 3-ply."
                );
            }
            let build_per_bucket = get_usize("build_per_bucket", def.build_per_bucket)?.max(1);
            Ok(UnifiedAgentSpec::Macro(MacroConfig {
                num_worlds: get_usize("num_worlds", def.num_worlds)?,
                horizon_turns: get_i32("horizon_turns", def.horizon_turns)?,
                max_rollout_steps: get_usize("max_rollout_steps", def.max_rollout_steps)?,
                max_cands: get_usize("max_cands", def.max_cands)?,
                opening_worlds: get_usize("opening_worlds", def.opening_worlds)?,
                opening_horizon_turns: get_i32(
                    "opening_horizon_turns",
                    def.opening_horizon_turns,
                )?,
                opening_max_cands: get_usize("opening_max_cands", def.opening_max_cands)?,
                endgame_vp_thresh: get_i32("endgame_vp_thresh", def.endgame_vp_thresh)?,
                endgame_worlds: get_usize("endgame_worlds", def.endgame_worlds)?,
                endgame_horizon_turns: get_i32(
                    "endgame_horizon_turns",
                    def.endgame_horizon_turns,
                )?,
                skip_p1_thresh: get_f32("skip_p1_thresh", def.skip_p1_thresh)?,
                endgame_skip_p1_thresh: get_f32(
                    "endgame_skip_p1_thresh",
                    def.endgame_skip_p1_thresh,
                )?,
                min_cand_prob: get_f32("min_cand_prob", def.min_cand_prob)?,
                build_per_bucket,
                frame_scope: get_u8("frame_scope", def.frame_scope)?,
                prior_weight: get_f32("prior_weight", def.prior_weight)?,
                use_privileged_value: get_bool("privileged", def.use_privileged_value)?,
                endgame_proj_blend: get_f32("endgame_proj_blend", def.endgame_proj_blend)?,
                halving_first_worlds: get_usize(
                    "halving_first_worlds",
                    def.halving_first_worlds,
                )?,
                rollout_temp: get_f32("rollout_temp", def.rollout_temp)?,
                v18_housing: v18,
                max_seats,
                term_mgn_w: get_f32("term_mgn_w", def.term_mgn_w)?,
                belief_final_beta: get_f32("belief_final_beta", def.belief_final_beta)?,
                expand_turn_macros: get_usize("expand_turn_macros", def.expand_turn_macros)?,
                opp_reply_cands: get_usize("opp_reply_cands", def.opp_reply_cands)?,
                opp_reply_p_thresh: get_f32("opp_reply_p_thresh", def.opp_reply_p_thresh)?,
                opp_minimax_w: get_f32("opp_minimax_w", def.opp_minimax_w)?,
                traj_val_turn: get_i32("traj_val_turn", def.traj_val_turn)?,
                traj_val_weight: get_f32("traj_val_weight", def.traj_val_weight)?,
                me_next_cands,
                me_next_p_thresh: get_f32("me_next_p_thresh", def.me_next_p_thresh)?,
                me_max_w: get_f32("me_max_w", def.me_max_w)?,
                verify_extra_worlds: get_usize("verify_extra_worlds", def.verify_extra_worlds)?,
                verify_margin: get_f32("verify_margin", def.verify_margin)?,
                verify_top_k: get_usize("verify_top_k", def.verify_top_k)?,
                opp_sub_fork: get_bool("opp_sub_fork", def.opp_sub_fork)?,
                me_sub_fork: get_bool("me_sub_fork", def.me_sub_fork)?,
                traj_val_turn2: get_i32("traj_val_turn2", def.traj_val_turn2)?,
                traj_val_weight2: get_f32("traj_val_weight2", def.traj_val_weight2)?,
                verify_t_thresh: get_f32("verify_t_thresh", def.verify_t_thresh)?,
                verify_stage3_worlds: get_usize(
                    "verify_stage3_worlds",
                    def.verify_stage3_worlds,
                )?,
                verify_stage3_t_thresh: get_f32(
                    "verify_stage3_t_thresh",
                    def.verify_stage3_t_thresh,
                )?,
                turn_skip_p1_thresh: get_f32("turn_skip_p1_thresh", def.turn_skip_p1_thresh)?,
                terminal_anchor_mode,
                use_public_info_v2: get_bool("use_public_info_v2", def.use_public_info_v2)?,
                soft_term_anchor_turns: get_u16(
                    "soft_term_anchor_turns",
                    def.soft_term_anchor_turns,
                )?,
                dynamic_score_center: get_bool(
                    "dynamic_score_center",
                    def.dynamic_score_center,
                )?,
                score_center_scale,
                legacy_nonterm_score_center_zero: get_bool(
                    "legacy_nonterm_score_center_zero",
                    def.legacy_nonterm_score_center_zero,
                )?,
                top_two_racing: get_bool("top_two_racing", def.top_two_racing)?,
                race_batch_worlds: get_u16("race_batch_worlds", def.race_batch_worlds)?,
                race_t_stop,
                race_max_worlds: get_u16("race_max_worlds", def.race_max_worlds)?,
                opp_pikl_eta,
                force_expand_all_upgrades: get_bool(
                    "force_expand_all_upgrades",
                    def.force_expand_all_upgrades,
                )?,
                upgrade_prior_weight,
                // ---- MacroSearch v5.0 flags (all default OFF) ----
                v5_aux_root_gating: get_bool("v5_aux_root_gating", def.v5_aux_root_gating)?,
                v5_root_probe_worlds: get_usize(
                    "v5_root_probe_worlds",
                    def.v5_root_probe_worlds,
                )?,
                v5_endgame_rem_turns_thresh: get_f32(
                    "v5_endgame_rem_turns_thresh",
                    def.v5_endgame_rem_turns_thresh,
                )?,
                v5_endgame_rem_breaks_thresh: get_f32(
                    "v5_endgame_rem_breaks_thresh",
                    def.v5_endgame_rem_breaks_thresh,
                )?,
                v5_proj_race_thresh: get_f32("v5_proj_race_thresh", def.v5_proj_race_thresh)?,
                v5_break_align_thresh: get_i32(
                    "v5_break_align_thresh",
                    def.v5_break_align_thresh,
                )?,
                v5_break_align_max_extra_steps: get_u16(
                    "v5_break_align_max_extra_steps",
                    def.v5_break_align_max_extra_steps,
                )?,
                v5_exact_post_crossing: get_bool(
                    "v5_exact_post_crossing",
                    def.v5_exact_post_crossing,
                )?,
                v5_post_crossing_worlds: get_usize(
                    "v5_post_crossing_worlds",
                    def.v5_post_crossing_worlds,
                )?,
                v5_post_crossing_max_cands: get_usize(
                    "v5_post_crossing_max_cands",
                    def.v5_post_crossing_max_cands,
                )?,
                v5_post_crossing_macro_sub: get_usize(
                    "v5_post_crossing_macro_sub",
                    def.v5_post_crossing_macro_sub,
                )?,
                v5_post_crossing_opp_replies: get_usize(
                    "v5_post_crossing_opp_replies",
                    def.v5_post_crossing_opp_replies,
                )?,
                v5_build_top2_strat: get_bool("v5_build_top2_strat", def.v5_build_top2_strat)?,
                v5_build_exact_dedup: get_bool("v5_build_exact_dedup", def.v5_build_exact_dedup)?,
                v5_adaptive_windows: get_bool("v5_adaptive_windows", def.v5_adaptive_windows)?,
                v5_opening_worlds: get_usize("v5_opening_worlds", def.v5_opening_worlds)?,
                v5_opening_max_cands: get_usize(
                    "v5_opening_max_cands",
                    def.v5_opening_max_cands,
                )?,
                v5_opening_horizon_turns: get_i32(
                    "v5_opening_horizon_turns",
                    def.v5_opening_horizon_turns,
                )?,
                v5_first_upgrade_expand_all: get_bool(
                    "v5_first_upgrade_expand_all",
                    def.v5_first_upgrade_expand_all,
                )?,
                v5_pre_break_thresh: get_i32("v5_pre_break_thresh", def.v5_pre_break_thresh)?,
                v5_pre_break_worlds: get_usize("v5_pre_break_worlds", def.v5_pre_break_worlds)?,
                v5_pre_break_opp_replies: get_usize(
                    "v5_pre_break_opp_replies",
                    def.v5_pre_break_opp_replies,
                )?,
                v5_precross_worlds: get_usize("v5_precross_worlds", def.v5_precross_worlds)?,
                v5_precross_verify_worlds: get_usize(
                    "v5_precross_verify_worlds",
                    def.v5_precross_verify_worlds,
                )?,
                v5_precross_opp_replies: get_usize(
                    "v5_precross_opp_replies",
                    def.v5_precross_opp_replies,
                )?,
                v5_precross_me_next: get_usize("v5_precross_me_next", def.v5_precross_me_next)?,
                v5_decided_v_thresh: get_f32("v5_decided_v_thresh", def.v5_decided_v_thresh)?,
                v5_decided_worlds: get_usize("v5_decided_worlds", def.v5_decided_worlds)?,
                v5_build_skip_p1_thresh: get_f32(
                    "v5_build_skip_p1_thresh",
                    def.v5_build_skip_p1_thresh,
                )?,
                time_budget_ms: get_u32("time_budget_ms", def.time_budget_ms)?,
                // ---- Route 1 + Route 2 belief & S2 flags (all default OFF) ----
                use_learned_belief: get_bool("use_learned_belief", def.use_learned_belief)?,
                belief_final_temp: get_f32("belief_final_temp", def.belief_final_temp)?,
                belief_final_min_turn: get_i32(
                    "belief_final_min_turn",
                    def.belief_final_min_turn,
                )?,
                belief_hand_beta: get_f32("belief_hand_beta", def.belief_hand_beta)?,
                belief_hand_mode,
                s2_adaptive_worlds: get_bool("s2_adaptive_worlds", def.s2_adaptive_worlds)?,
                s2_gap_lo: get_f32("s2_gap_lo", def.s2_gap_lo)?,
                s2_gap_hi: get_f32("s2_gap_hi", def.s2_gap_hi)?,
                s2_lo_mult: get_f32("s2_lo_mult", def.s2_lo_mult)?,
                s2_hi_mult: get_f32("s2_hi_mult", def.s2_hi_mult)?,
                opp_intent_beta: get_f32("opp_intent_beta", def.opp_intent_beta)?,
                v6_setup_funnel: get_bool("v6_setup_funnel", def.v6_setup_funnel)?,
                v6_setup_stage1_cands: get_usize("v6_setup_stage1_cands", def.v6_setup_stage1_cands)?,
                v6_setup_stage1_worlds: get_usize("v6_setup_stage1_worlds", def.v6_setup_stage1_worlds)?,
                v6_setup_stage1_horizon: get_i32("v6_setup_stage1_horizon", def.v6_setup_stage1_horizon)?,
                v6_setup_stage2_cands: get_usize("v6_setup_stage2_cands", def.v6_setup_stage2_cands)?,
                v6_setup_stage2_horizon: get_i32("v6_setup_stage2_horizon", def.v6_setup_stage2_horizon)?,
                v6_expand_all_action_draft: get_bool(
                    "v6_expand_all_action_draft",
                    def.v6_expand_all_action_draft,
                )?,
                v6_endgame_beam: get_bool("v6_endgame_beam", def.v6_endgame_beam)?,
                v6_endgame_vp_trigger: get_i32("v6_endgame_vp_trigger", def.v6_endgame_vp_trigger)?,
                v6_endgame_beam_depth: get_usize("v6_endgame_beam_depth", def.v6_endgame_beam_depth)?,
                v6_endgame_beam_width: get_usize("v6_endgame_beam_width", def.v6_endgame_beam_width)?,
                v6_endgame_worlds: get_usize("v6_endgame_worlds", def.v6_endgame_worlds)?,
                v6_endgame_max_nodes: get_usize("v6_endgame_max_nodes", def.v6_endgame_max_nodes)?,
                v6_cond_deepen: get_bool("v6_cond_deepen", def.v6_cond_deepen)?,
                v6_cond_deepen_margin: get_f32("v6_cond_deepen_margin", def.v6_cond_deepen_margin)?,
                v6_cond_deepen_t_thresh: get_f32("v6_cond_deepen_t_thresh", def.v6_cond_deepen_t_thresh)?,
                v6_cond_deepen_top_k: get_usize("v6_cond_deepen_top_k", def.v6_cond_deepen_top_k)?,
                v6_cond_deepen_worlds: get_usize("v6_cond_deepen_worlds", def.v6_cond_deepen_worlds)?,
                v6_cond_deepen_opp_sub_fork: get_bool(
                    "v6_cond_deepen_opp_sub_fork",
                    def.v6_cond_deepen_opp_sub_fork,
                )?,
                v6_cond_deepen_me_next: get_usize("v6_cond_deepen_me_next", def.v6_cond_deepen_me_next)?,
                v6_cond_deepen_me_sub_fork: get_bool(
                    "v6_cond_deepen_me_sub_fork",
                    def.v6_cond_deepen_me_sub_fork,
                )?,
                enc_v20,
                enc_v21,
                collect_history,
                rollout_skip_trivial_frames: get_bool(
                    "rollout_skip_trivial_frames",
                    def.rollout_skip_trivial_frames,
                )?,
                sub_horizon_turns: get_i32("sub_horizon_turns", def.sub_horizon_turns)?,
                sub_num_worlds: get_usize("sub_num_worlds", def.sub_num_worlds)?,
                sub_opp_reply_cands: get_i32("sub_opp_reply_cands", def.sub_opp_reply_cands)?,
                endgame_opp_reply_cands: get_i32(
                    "endgame_opp_reply_cands",
                    def.endgame_opp_reply_cands,
                )?,
                sub_skip_p1_thresh: get_f32("sub_skip_p1_thresh", def.sub_skip_p1_thresh)?,
                discard_skip_p1_thresh: get_f32(
                    "discard_skip_p1_thresh",
                    def.discard_skip_p1_thresh,
                )?,
                cand_min_ratio: get_f32("cand_min_ratio", def.cand_min_ratio)?,
                cand_cum_prob: get_f32("cand_cum_prob", def.cand_cum_prob)?,
                screen_horizon_turns: get_i32("screen_horizon_turns", def.screen_horizon_turns)?,
                screen_worlds: get_usize("screen_worlds", def.screen_worlds)?,
                screen_top_k: get_usize("screen_top_k", def.screen_top_k)?,
                screen_t_stop: get_f32("screen_t_stop", def.screen_t_stop)?,
                race_eps: get_f32("race_eps", def.race_eps)?,
                macro_pac_t_stop: get_f32("macro_pac_t_stop", def.macro_pac_t_stop)?,
                macro_pac_min_worlds: get_usize("macro_pac_min_worlds", def.macro_pac_min_worlds)?,
                macro_pac_batch_worlds: get_usize(
                    "macro_pac_batch_worlds",
                    def.macro_pac_batch_worlds,
                )?,
                macro_low_roi_worlds: get_usize("macro_low_roi_worlds", def.macro_low_roi_worlds)?,
                macro_late_boost_min_turn: get_i32(
                    "macro_late_boost_min_turn",
                    def.macro_late_boost_min_turn,
                )?,
                macro_late_boost_worlds: get_usize(
                    "macro_late_boost_worlds",
                    def.macro_late_boost_worlds,
                )?,
                macro_selective_3ply_me_cands: get_usize(
                    "macro_selective_3ply_me_cands",
                    def.macro_selective_3ply_me_cands,
                )?,
                macro_selective_3ply_min_turn: get_i32(
                    "macro_selective_3ply_min_turn",
                    def.macro_selective_3ply_min_turn,
                )?,
                macro_selective_3ply_z: get_f32(
                    "macro_selective_3ply_z",
                    def.macro_selective_3ply_z,
                )?,
                macro_selective_3ply_worlds: get_usize(
                    "macro_selective_3ply_worlds",
                    def.macro_selective_3ply_worlds,
                )?,
                semantic_sub_strat: get_bool("semantic_sub_strat", def.semantic_sub_strat)?,
            }))
        }
        other => Err(PyValueError::new_err(format!("unknown agent kind: {other}"))),
    }
}

type PackedMacroRet = (u8, &'static str, usize, usize, usize, bool);
type PackedSingleMacroRet = (&'static str, usize, usize, usize, bool);

fn macro_results_to_pylist<'py>(
    py: Python<'py>,
    raw: Vec<MacroGameResult>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(raw.len());
    for r in raw {
        let d = PyDict::new(py);
        d.set_item("seed", r.seed)?;
        d.set_item("seat_a", r.seat_a)?;
        d.set_item("n_players", r.n_players)?;
        d.set_item("map_name", r.map_id.as_str())?;
        let seat_map_names: Vec<&'static str> = r.seat_maps.iter().map(|m| m.as_str()).collect();
        d.set_item("seat_maps", seat_map_names)?;
        d.set_item("scores", r.scores.to_vec())?;
        d.set_item("winners", r.winners)?;
        d.set_item("outcomes", r.outcomes.to_vec())?;
        d.set_item("margins", r.margins.to_vec())?;
        d.set_item("ranks", r.ranks.to_vec())?;
        d.set_item("decisions", r.decisions)?;
        d.set_item("truncated", r.truncated)?;
        let mut seats_list = Vec::with_capacity(r.seats.len());
        for s in &r.seats {
            let sd = PyDict::new(py);
            sd.set_item("score", s.score)?;
            sd.set_item("turns", s.turns)?;
            sd.set_item("final_appeal", s.final_appeal)?;
            sd.set_item("final_cons", s.final_cons)?;
            sd.set_item("upgrades_mask", s.upgrades_mask)?;
            sd.set_item("enclosure_sizes", s.enclosure_sizes.to_vec())?;
            sd.set_item("pavilion_cnt", s.pavilion_cnt)?;
            sd.set_item("kiosk_cnt", s.kiosk_cnt)?;
            sd.set_item("special_bldg_cnt", s.special_bldg_cnt)?;
            sd.set_item("animals_played", s.animals_played)?;
            sd.set_item("sponsors_played", s.sponsors_played)?;
            sd.set_item("projects_supported", s.projects_supported)?;
            sd.set_item("first_proj_turn", s.first_proj_turn)?;
            sd.set_item("first_upg_turn", s.first_upg_turn)?;
            sd.set_item("first_upg_taken", s.first_upg_taken)?;
            sd.set_item("turn10_appeal", s.turn10_appeal)?;
            sd.set_item("turn10_cons", s.turn10_cons)?;
            sd.set_item("break2_turn", s.break2_turn)?;
            sd.set_item("break2_appeal", s.break2_appeal)?;
            sd.set_item("break2_cons", s.break2_cons)?;
            seats_list.push(sd);
        }
        d.set_item("seats", seats_list)?;
        out.push(d);
    }
    Ok(out)
}

/// Zero-leak root determinization batch encoder (`K=8` default) for `estimate_root_public_winrate`
/// (`18793` UI winrate display when `use_obs_value=False` on `M5-v4-20M`).
/// NEVER exposes true hidden zones; strictly uses `constrained_determinize_v2_with_belief` (or
/// `determinize_with_belief`) from the current actor's public perspective!
#[pyfunction]
#[pyo3(signature = (
    env,
    num_worlds=8,
    det_seed=20261205,
    v18_housing=true,
    max_seats=2,
    privileged=true,
    belief_final_beta=0.0,
    use_public_info_v2=true,
    enc_v20=false,
    collect_history=false
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_root_determinizations<'py>(
    py: Python<'py>,
    env: &ParityEnv,
    num_worlds: usize,
    det_seed: u64,
    v18_housing: bool,
    max_seats: usize,
    privileged: bool,
    belief_final_beta: f32,
    use_public_info_v2: bool,
    enc_v20: bool,
    collect_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if env.state.over {
        return Err(PyRuntimeError::new_err("game is over"));
    }
    if max_seats != N_PLAYERS {
        return Err(PyValueError::new_err(format!(
            "2P MacroSearch v5 requires max_seats={N_PLAYERS} (got {max_seats})"
        )));
    }
    let k = num_worlds.max(1);
    let gd = game_data();
    let actor = engine::to_move(&env.state);
    let mut rng = GameRng::fast(det_seed);
    let worlds: Vec<GameState> = (0..k)
        .map(|_| {
            if use_public_info_v2 {
                determinize::constrained_determinize_v2_with_belief(
                    &env.state,
                    actor,
                    &env.knowledge[actor as usize],
                    &mut rng,
                    gd,
                    belief_final_beta,
                )
            } else {
                determinize::determinize_with_belief(
                    &env.state,
                    actor,
                    &mut rng,
                    gd,
                    belief_final_beta,
                )
            }
        })
        .collect();
    let empty_opts: [ActionKey; 0] = [];
    let items: Vec<(&GameState, &[ActionKey])> = worlds
        .iter()
        .map(|w| (w, empty_opts.as_slice()))
        .collect();
    let cfg = EncodeConfig {
        max_seats,
        privileged,
        compact_option_cells: true,
        omit_option_effects: true,
        v18_housing: v18_housing || enc_v20,
    };
    if enc_v20 || collect_history {
        let bv20 = arknova_encode::encode_batch_v20(&items, cfg, enc_v20, gd);
        let ph = if collect_history {
            let mut h = [0.0f32; PUB_HISTORY_DIM];
            env.history.encode_for_actor(actor, &env.state, &mut h);
            let mut ph_vec = Vec::with_capacity(k * PUB_HISTORY_DIM);
            for _ in 0..k {
                ph_vec.extend_from_slice(&h);
            }
            Some(ph_vec)
        } else {
            None
        };
        encoded_batch_v20_to_pydict(py, bv20, ph)
    } else {
        let batch = encode_batch(&items, cfg, gd);
        encoded_batch_to_pydict(py, batch)
    }
}

#[pyclass(name = "MacroH2HRunner")]
pub struct PyMacroH2HRunner {
    inner: RustMacroH2HRunner,
}

#[pymethods]
impl PyMacroH2HRunner {
    #[new]
    #[pyo3(signature = (
        games,
        spec_a,
        spec_b,
        det_base_seed=20261205,
        num_threads=8,
        max_batch_size=2048,
        use_py_rng=false,
        map_pool=None,
        b_map_pool=None,
        max_seats=None,
        record_exit=false,
        exit_seat_mask=3,
        exit_max_samples=65536,
        record_sibling_leaves=false,
        sibling_seat_mask=3,
        sibling_max_pairs_per_search=2,
        sibling_max_worlds_per_pair=1,
        sibling_max_pairs=32768,
        record_vsearch_traj=false,
        vsearch_seat_mask=3,
        vsearch_max_samples=65536,
        vsearch_sample_stride=1
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        games: Vec<(u64, u8)>,
        spec_a: &Bound<'_, PyDict>,
        spec_b: &Bound<'_, PyDict>,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        map_pool: Option<Vec<String>>,
        b_map_pool: Option<Vec<String>>,
        max_seats: Option<usize>,
        record_exit: bool,
        exit_seat_mask: u8,
        exit_max_samples: usize,
        record_sibling_leaves: bool,
        sibling_seat_mask: u8,
        sibling_max_pairs_per_search: usize,
        sibling_max_worlds_per_pair: usize,
        sibling_max_pairs: usize,
        record_vsearch_traj: bool,
        vsearch_seat_mask: u8,
        vsearch_max_samples: usize,
        vsearch_sample_stride: u32,
    ) -> PyResult<Self> {
        for &(_, seat_a) in &games {
            if seat_a >= N_PLAYERS as u8 {
                return Err(PyValueError::new_err(format!(
                    "seat_a={seat_a} out of range for 2P"
                )));
            }
        }
        let parsed_maps = crate::parse_map_pool(map_pool)?;
        let parsed_b_maps = if let Some(bm) = b_map_pool {
            if bm.is_empty() {
                Vec::new()
            } else {
                crate::parse_map_pool(Some(bm))?
            }
        } else {
            Vec::new()
        };
        let mut sa = parse_unified_spec(spec_a)?;
        let mut sb = parse_unified_spec(spec_b)?;
        if let Some(ms) = max_seats {
            if ms != N_PLAYERS {
                return Err(PyValueError::new_err(format!(
                    "2P MacroH2HRunner requires max_seats={N_PLAYERS} (got {ms})"
                )));
            }
            sa.set_max_seats(ms);
            sb.set_max_seats(ms);
        }
        let export_cfg = MacroExportConfig {
            record_exit,
            exit_seat_mask,
            exit_max_samples,
            record_sibling_leaves,
            sibling_seat_mask,
            sibling_max_pairs_per_search,
            sibling_max_worlds_per_pair: sibling_max_worlds_per_pair.clamp(1, 4),
            sibling_max_pairs,
            record_vsearch_traj,
            vsearch_seat_mask,
            vsearch_max_samples,
            vsearch_sample_stride: vsearch_sample_stride.max(1),
        };
        let gd = game_data();
        let inner = py.detach(|| {
            RustMacroH2HRunner::new_with_maps_and_export(
                &games,
                &parsed_maps,
                &parsed_b_maps,
                sa,
                sb,
                det_base_seed,
                num_threads,
                max_batch_size,
                use_py_rng,
                export_cfg,
                gd,
            )
        });
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn set_merge_same_model(&mut self, enable: bool) -> PyResult<()> {
        self.inner
            .set_merge_same_model(enable)
            .map_err(PyValueError::new_err)
    }

    fn last_batch_side_counts(&self) -> (usize, usize) {
        self.inner.last_batch_side_counts()
    }

    fn model_enc_v21(&self, model_id: u8) -> bool {
        self.inner.model_enc_v21(model_id)
    }

    fn peek_next_batch(&self) -> Option<(u8, &'static str, bool)> {
        self.inner
            .peek_next_batch()
            .map(|(m, kind, need_priv)| (m, macro_batch_kind_str(kind), need_priv))
    }

    fn next_batch_v21<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py
            .detach(|| self.inner.next_batch_v21(gd))
            .map_err(map_ppo_err)?;
        match res {
            None => Ok(None),
            Some((model_id, kind, slabs)) => {
                let include_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
                let d = crate::v21_bindings::v21_batch_to_pydict(py, slabs, include_opts)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((model_id, macro_batch_kind_str(kind), d)))
            }
        }
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        if let Some((mid, _, _)) = self.inner.peek_next_batch() {
            if self.inner.model_enc_v21(mid) {
                return self.next_batch_v21(py);
            }
        }
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch_v20(gd));
        match res {
            None => Ok(None),
            Some((model_id, kind, bv20)) => {
                let hist_slice = self.inner.last_batch_pub_history();
                let ph = if !hist_slice.is_empty() {
                    Some(hist_slice.to_vec())
                } else if kind == MacroBatchKind::RootBelief {
                    Some(self.inner.last_root_belief_history().to_vec())
                } else {
                    None
                };
                let d = encoded_batch_v20_to_pydict(py, bv20, ph)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((model_id, macro_batch_kind_str(kind), d)))
            }
        }
    }

    #[pyo3(signature = (buf_a, buf_b=None))]
    fn next_batch_into(
        &mut self,
        py: Python<'_>,
        buf_a: &Bound<'_, PyDict>,
        buf_b: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<PackedMacroRet>> {
        let Some((model_id, kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if self.inner.model_enc_v21(model_id) {
            return Err(PyValueError::new_err(format!(
                "model_id={model_id} uses enc_v21=True; call next_batch_v21() instead of legacy packed next_batch_into()"
            )));
        }
        let target_buf = if model_id == 0 {
            buf_a
        } else {
            buf_b.unwrap_or(buf_a)
        };
        let need_v20 = self.inner.model_enc_v20(model_id);
        let need_hist = self.inner.model_collect_history(model_id);
        let (_state_guards, mut state_ptrs) = extract_state_bufs(target_buf, need_priv)?;
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
        let (_opt_guards, mut opt_ptrs) = if need_opts {
            let (g, p) = extract_opt_bufs(target_buf)?;
            (Some(g), Some(p))
        } else {
            (None, None)
        };
        let (_vg_guard, mut vg_ptr) = match extract_opt_rw::<f32>(target_buf, "v20_global")? {
            Some((g, p)) => (Some(g), Some(p)),
            None => {
                if need_v20 {
                    return Err(PyValueError::new_err(
                        "enc_v20=true requires writable 'v20_global' buffer in target_buf",
                    ));
                }
                (None, None)
            }
        };
        if need_hist && target_buf.get_item("pub_history")?.is_none() {
            return Err(PyValueError::new_err(
                "collect_history=true requires writable 'pub_history' buffer in target_buf",
            ));
        }
        let mut ranges = Vec::with_capacity(20);
        state_ptrs.push_ranges(&mut ranges);
        if let Some(ref op) = opt_ptrs {
            op.push_ranges(&mut ranges);
        }
        if let Some(ref vp) = vg_ptr {
            ranges.push(vp.byte_range());
        }
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta_opt = py
            .detach(|| {
                let mut sb = unsafe { state_ptrs.as_packed() };
                let mut ob = opt_ptrs.as_mut().map(|p| unsafe { p.as_packed() });
                let vg = vg_ptr.as_mut().map(|p| unsafe { p.as_mut_slice() });
                self.inner.next_batch_into_v20(&mut sb, ob.as_mut(), vg, gd)
            })
            .map_err(map_ppo_err)?;
        if meta_opt.is_some() {
            let hist = self.inner.last_batch_pub_history();
            if !hist.is_empty() {
                write_opt_pub_history_buf(target_buf, hist)?;
            }
        }
        Ok(meta_opt.map(|m| {
            (
                m.model_id,
                macro_batch_kind_str(m.kind),
                m.batch_size,
                m.total_options,
                m.pack_len,
                m.privileged,
            )
        }))
    }

    #[pyo3(signature = (buf_a, buf_b=None))]
    fn next_batch_into_v21(
        &mut self,
        py: Python<'_>,
        buf_a: &Bound<'_, PyDict>,
        buf_b: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<PackedMacroRet>> {
        let Some((model_id, kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if !self.inner.model_enc_v21(model_id) {
            return Err(PyValueError::new_err(format!(
                "model_id={model_id} does not use enc_v21=True; call next_batch_into() instead of next_batch_into_v21()"
            )));
        }
        let target_buf = if model_id == 0 {
            buf_a
        } else {
            buf_b.unwrap_or(buf_a)
        };
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);

        let (_g_fp16, mut p_fp16) = extract_rw::<u16>(target_buf, "fp16_slab")?;
        let (_g_u8, mut p_u8) = extract_rw::<u8>(target_buf, "int_u8_slab")?;
        let (_g_i16, mut p_i16) = extract_rw::<i16>(target_buf, "int_i16_slab")?;

        let (_g_priv, mut p_priv) = if need_priv {
            let (gps, pps) = extract_rw::<i16>(target_buf, "priv_sets")?;
            let (gpfp, ppfp) = extract_rw::<u16>(target_buf, "priv_fp16_slab")?;
            (Some((gps, gpfp)), Some((pps, ppfp)))
        } else {
            (None, None)
        };

        let (_g_opts, mut p_opts) = if need_opts {
            let (gofp, pofp) = extract_rw::<u16>(target_buf, "opt_fp16")?;
            let (goi16, poi16) = extract_rw::<i16>(target_buf, "opt_i16_slab")?;
            let (gou8, pou8) = extract_rw::<u8>(target_buf, "opt_u8_slab")?;
            let (gocnt, pocnt) = extract_rw::<i32>(target_buf, "counts")?;
            let (goown, poown) = extract_rw::<i32>(target_buf, "owner")?;
            (
                Some((gofp, goi16, gou8, gocnt, goown)),
                Some((pofp, poi16, pou8, pocnt, poown)),
            )
        } else {
            (None, None)
        };

        let mut ranges = Vec::with_capacity(10);
        ranges.push(p_fp16.byte_range());
        ranges.push(p_u8.byte_range());
        ranges.push(p_i16.byte_range());
        if let Some((ref pps, ref ppfp)) = p_priv {
            ranges.push(pps.byte_range());
            ranges.push(ppfp.byte_range());
        }
        if let Some((ref pofp, ref poi16, ref pou8, ref pocnt, ref poown)) = p_opts {
            ranges.push(pofp.byte_range());
            ranges.push(poi16.byte_range());
            ranges.push(pou8.byte_range());
            ranges.push(pocnt.byte_range());
            ranges.push(poown.byte_range());
        }
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta_opt = py
            .detach(|| {
                let (priv_sets, priv_fp16_slab) = match p_priv.as_mut() {
                    Some((pps, ppfp)) => (
                        Some(unsafe { pps.as_mut_slice() }),
                        Some(unsafe { ppfp.as_mut_slice() }),
                    ),
                    None => (None, None),
                };
                let mut sb = PackedV21StateBuffers {
                    fp16_slab: unsafe { p_fp16.as_mut_slice() },
                    int_u8_slab: unsafe { p_u8.as_mut_slice() },
                    int_i16_slab: unsafe { p_i16.as_mut_slice() },
                    priv_sets,
                    priv_fp16_slab,
                };
                let mut ob = p_opts.as_mut().map(|(pofp, poi16, pou8, pocnt, poown)| {
                    PackedV21OptionBuffers {
                        opt_fp16: unsafe { pofp.as_mut_slice() },
                        opt_i16_slab: unsafe { poi16.as_mut_slice() },
                        opt_u8_slab: unsafe { pou8.as_mut_slice() },
                        opt_counts: unsafe { pocnt.as_mut_slice() },
                        opt_owner: unsafe { poown.as_mut_slice() },
                    }
                });
                self.inner.next_batch_into_v21(&mut sb, ob.as_mut(), gd)
            })
            .map_err(map_ppo_err)?;

        Ok(meta_opt.map(|m| {
            (
                m.model_id,
                macro_batch_kind_str(m.kind),
                m.batch_size,
                m.total_options,
                m.pack_len,
                m.privileged,
            )
        }))
    }

    fn last_root_belief_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        hist_to_pyarray2(py, self.inner.last_root_belief_history())
    }

    fn last_batch_pub_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        hist_to_pyarray2(py, self.inner.last_batch_pub_history())
    }

    fn last_value_score_centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        Ok(PyArray1::from_slice(py, self.inner.last_value_score_centers()))
    }

    #[pyo3(signature = (
        logits,
        values,
        aux_rem_turns=None,
        aux_rem_breaks=None,
        aux_proj_race=None,
        belief_final=None,
        belief_hand=None,
        s2_gap=None,
        opp_intent=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
        aux_rem_turns: Option<PyReadonlyArray1<'_, f32>>,
        aux_rem_breaks: Option<PyReadonlyArray1<'_, f32>>,
        aux_proj_race: Option<PyReadonlyArray1<'_, f32>>,
        belief_final: Option<PyReadonlyArray2<'_, f32>>,
        belief_hand: Option<PyReadonlyArray2<'_, f32>>,
        s2_gap: Option<PyReadonlyArray1<'_, f32>>,
        opp_intent: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<()> {
        let lv = copy_1d_f32(logits);
        let vv = copy_1d_f32(values);
        let rt = aux_rem_turns.map(copy_1d_f32);
        let rb = aux_rem_breaks.map(copy_1d_f32);
        let pr = aux_proj_race.map(copy_1d_f32);
        let bf = flatten_belief_2d(belief_final, 17, "belief_final")?;
        let bh = flatten_belief_2d(belief_hand, 16, "belief_hand")?;
        let sg = s2_gap.map(copy_1d_f32);
        let oi = flatten_belief_2d(opp_intent, 5, "opp_intent")?;
        let gd = game_data();
        py.detach(|| {
            self.inner.submit_evals_full(
                &lv,
                &vv,
                rt.as_deref(),
                rb.as_deref(),
                pr.as_deref(),
                bf.as_deref(),
                bh.as_deref(),
                sg.as_deref(),
                oi.as_deref(),
                gd,
            )
        })
        .map_err(PyValueError::new_err)
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let gd = game_data();
        let raw = py.detach(|| self.inner.results(gd));
        macro_results_to_pylist(py, raw)
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.telemetry();
        let side_to_dict =
            |st: &arknova_search::macro_search::MacroSideTelemetry| -> PyResult<Bound<'py, PyDict>> {
                let sd = PyDict::new(py);
                sd.set_item("decisions", st.decisions)?;
                sd.set_item("searches", st.searches)?;
                sd.set_item("verified", st.verified)?;
                sd.set_item("overrides", st.overrides)?;
                sd.set_item("terminal_leaves", st.terminal_leaves)?;
                sd.set_item("total_leaves", st.total_leaves)?;
                sd.set_item("rollout_steps", st.rollout_steps)?;
                let bf = PyDict::new(py);
                for (&k, &(tot, srch, ov)) in &st.by_frame {
                    bf.set_item(k, (tot, srch, ov))?;
                }
                sd.set_item("by_frame", bf)?;
                sd.set_item("upgrade_switch_counts", st.upgrade_switch_counts.to_vec())?;
                sd.set_item("root_probes", st.root_probes)?;
                sd.set_item("dynamic_endgame_triggers", st.dynamic_endgame_triggers)?;
                sd.set_item(
                    "exact_post_crossing_decisions",
                    st.exact_post_crossing_decisions,
                )?;
                sd.set_item("break_align_extensions", st.break_align_extensions)?;
                sd.set_item("decided_fast_cuts", st.decided_fast_cuts)?;
                sd.set_item("pre_break_boosts", st.pre_break_boosts)?;
                sd.set_item("build_dedup_removed", st.build_dedup_removed)?;
                sd.set_item("timed_out_decisions", st.timed_out_decisions)?;
                sd.set_item("root_belief_queries", st.root_belief_queries)?;
                sd.set_item(
                    "belief_final_weighted_worlds",
                    st.belief_final_weighted_worlds,
                )?;
                sd.set_item(
                    "belief_hand_weighted_worlds",
                    st.belief_hand_weighted_worlds,
                )?;
                sd.set_item("s2_worlds_sum", st.s2_worlds_sum)?;
                sd.set_item("opp_intent_biased_replies", st.opp_intent_biased_replies)?;
                sd.set_item("v6_setup_funnels", st.v6_setup_funnels)?;
                sd.set_item(
                    "v6_action_draft_full_expansions",
                    st.v6_action_draft_full_expansions,
                )?;
                sd.set_item("v6_endgame_beam_decisions", st.v6_endgame_beam_decisions)?;
                sd.set_item("v6_endgame_beam_nodes", st.v6_endgame_beam_nodes)?;
                sd.set_item("v6_endgame_beam_terminals", st.v6_endgame_beam_terminals)?;
                sd.set_item("v6_cond_deepen_triggers", st.v6_cond_deepen_triggers)?;
                sd.set_item("macro_pac_early_stops", st.macro_pac_early_stops)?;
                sd.set_item(
                    "macro_selective_3ply_triggers",
                    st.macro_selective_3ply_triggers,
                )?;
                Ok(sd)
            };
        let d = PyDict::new(py);
        d.set_item("decisions_a", t.decisions_a)?;
        d.set_item("decisions_b", t.decisions_b)?;
        d.set_item("searches_a", t.searches_a)?;
        d.set_item("verified_a", t.verified_a)?;
        d.set_item("overrides_a", t.overrides_a)?;
        d.set_item("terminal_leaves_a", t.terminal_leaves_a)?;
        d.set_item("total_leaves_a", t.total_leaves_a)?;
        d.set_item("rollout_steps_a", t.rollout_steps_a)?;
        let by_f = PyDict::new(py);
        for (k, (tot, srch, ov)) in t.by_frame_a {
            by_f.set_item(k, (tot, srch, ov))?;
        }
        d.set_item("by_frame_a", by_f)?;
        d.set_item("upgrade_switch_counts", t.upgrade_switch_counts.to_vec())?;
        // Symmetric Side B mirrors (RT-71)
        d.set_item("searches_b", t.searches_b)?;
        d.set_item("verified_b", t.verified_b)?;
        d.set_item("overrides_b", t.overrides_b)?;
        d.set_item("terminal_leaves_b", t.terminal_leaves_b)?;
        d.set_item("total_leaves_b", t.total_leaves_b)?;
        d.set_item("rollout_steps_b", t.rollout_steps_b)?;
        let by_fb = PyDict::new(py);
        for (k, (tot, srch, ov)) in t.by_frame_b {
            by_fb.set_item(k, (tot, srch, ov))?;
        }
        d.set_item("by_frame_b", by_fb)?;
        d.set_item("upgrade_switch_counts_b", t.upgrade_switch_counts_b.to_vec())?;
        d.set_item("side_a", side_to_dict(&t.side_a)?)?;
        d.set_item("side_b", side_to_dict(&t.side_b)?)?;
        // MacroSearch v5.0 telemetry counters (Seat A flat compat)
        d.set_item("root_probes", t.root_probes)?;
        d.set_item("dynamic_endgame_triggers", t.dynamic_endgame_triggers)?;
        d.set_item("exact_post_crossing_decisions", t.exact_post_crossing_decisions)?;
        d.set_item("break_align_extensions", t.break_align_extensions)?;
        d.set_item("decided_fast_cuts", t.decided_fast_cuts)?;
        d.set_item("pre_break_boosts", t.pre_break_boosts)?;
        d.set_item("build_dedup_removed", t.build_dedup_removed)?;
        d.set_item("timed_out_decisions", t.timed_out_decisions)?;
        d.set_item("root_belief_queries", t.root_belief_queries)?;
        d.set_item("belief_final_weighted_worlds", t.belief_final_weighted_worlds)?;
        d.set_item("belief_hand_weighted_worlds", t.belief_hand_weighted_worlds)?;
        d.set_item("s2_worlds_sum", t.s2_worlds_sum)?;
        d.set_item("opp_intent_biased_replies", t.opp_intent_biased_replies)?;
        d.set_item("v6_setup_funnels", t.v6_setup_funnels)?;
        d.set_item(
            "v6_action_draft_full_expansions",
            t.v6_action_draft_full_expansions,
        )?;
        d.set_item("v6_endgame_beam_decisions", t.v6_endgame_beam_decisions)?;
        d.set_item("v6_endgame_beam_nodes", t.v6_endgame_beam_nodes)?;
        d.set_item("v6_endgame_beam_terminals", t.v6_endgame_beam_terminals)?;
        d.set_item("v6_cond_deepen_triggers", t.v6_cond_deepen_triggers)?;
        d.set_item("macro_pac_early_stops", t.macro_pac_early_stops)?;
        d.set_item(
            "macro_selective_3ply_triggers",
            t.macro_selective_3ply_triggers,
        )?;
        Ok(d)
    }

    fn exit_sample_count(&self) -> usize {
        self.inner.exit_sample_count()
    }

    fn sibling_pair_count(&self) -> usize {
        self.inner.sibling_pair_count()
    }

    #[pyo3(signature = (max_samples=None))]
    fn drain_exit_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_samples: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let eb = py.detach(|| self.inner.drain_exit_batch(max_samples, gd));
        exit_drain_to_pydict(py, eb)
    }

    #[pyo3(signature = (max_pairs=None))]
    fn drain_sibling_pairs<'py>(
        &mut self,
        py: Python<'py>,
        max_pairs: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let sb = py.detach(|| self.inner.drain_sibling_pairs(max_pairs, gd));
        sibling_drain_to_pydict(py, sb)
    }

    fn vsearch_sample_count(&self) -> usize {
        self.inner.vsearch_sample_count()
    }

    #[pyo3(signature = (max_samples=None))]
    fn drain_vsearch_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_samples: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let vb = py.detach(|| self.inner.drain_vsearch_batch(max_samples, gd));
        vsearch_drain_to_pydict(py, vb)
    }
}

#[pyclass(name = "MacroSearcher")]
pub struct PyMacroSearcher {
    inner: RustSingleMacroRunner,
}

#[pymethods]
impl PyMacroSearcher {
    #[new]
    #[pyo3(signature = (env, spec, det_seed=20261205, num_threads=8, max_batch_size=2048, pub_history=None, opp_pub_history=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        env: &ParityEnv,
        spec: &Bound<'_, PyDict>,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        pub_history: Option<PyReadonlyArray1<'_, f32>>,
        opp_pub_history: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<Self> {
        let parsed = parse_unified_spec(spec)?;
        let cfg = match parsed {
            UnifiedAgentSpec::Macro(c) => c,
            _ => {
                return Err(PyValueError::new_err(
                    "MacroSearcher requires spec with kind='macro'",
                ));
            }
        };
        let gd = game_data();
        let st = env.state.clone();
        let actor = if st.over { 0 } else { engine::to_move(&st) as usize };
        let pk_opt = if cfg.use_public_info_v2 {
            env.knowledge.get(actor).cloned()
        } else {
            None
        };
        if cfg.collect_history && (pub_history.is_some() != opp_pub_history.is_some()) {
            return Err(PyValueError::new_err(
                "MacroSearcher with collect_history=True requires BOTH pub_history and opp_pub_history when overriding history explicitly (or pass neither to use live env.history); refusing silent zero opp_pub_history on opponent nodes (RT-39)!"
            ));
        }
        let mut root_hist = [0.0f32; PUB_HISTORY_DIM];
        let mut opp_hist = [0.0f32; PUB_HISTORY_DIM];
        let has_explicit_root = pub_history.is_some();
        if let Some(oh_arr) = opp_pub_history {
            let v = copy_1d_f32(oh_arr);
            if v.len() != PUB_HISTORY_DIM {
                return Err(PyValueError::new_err(format!(
                    "opp_pub_history must have length {PUB_HISTORY_DIM}, got {}",
                    v.len()
                )));
            }
            opp_hist.copy_from_slice(&v);
        } else if !st.over && st.n_players() >= 2 {
            let opp_seat = ((actor + 1) % st.n_players()) as u8;
            env.history.encode_for_actor(opp_seat, &st, &mut opp_hist);
        }
        if let Some(ph_arr) = pub_history {
            let v = copy_1d_f32(ph_arr);
            if v.len() != PUB_HISTORY_DIM {
                return Err(PyValueError::new_err(format!(
                    "pub_history must have length {PUB_HISTORY_DIM}, got {}",
                    v.len()
                )));
            }
            root_hist.copy_from_slice(&v);
        } else if !st.over {
            env.history
                .encode_for_actor(actor as u8, &st, &mut root_hist);
        }
        // RT-68: Always keep live `env.history` tracker active when `collect_history=true` so in-tree
        // rollouts dynamically evolve (`roll_ph != root_ph`), even if root `pub_history` is overridden!
        let tracker_opt = if cfg.collect_history {
            Some(env.history.clone())
        } else {
            None
        };
        let mut inner = py
            .detach(|| {
                RustSingleMacroRunner::new_with_knowledge_and_tracker(
                    &st,
                    pk_opt.as_ref(),
                    root_hist,
                    tracker_opt.as_ref(),
                    cfg,
                    det_seed,
                    num_threads,
                    max_batch_size,
                    gd,
                )
            })
            .map_err(PyValueError::new_err)?;
        if has_explicit_root {
            inner.set_override_root_pub_history(true);
        }
        inner.set_opp_root_pub_history(opp_hist);
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    #[pyo3(signature = (ms=None))]
    fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        self.inner.set_elapsed_ms_override(ms);
    }

    fn enc_v21(&self) -> bool {
        self.inner.enc_v21()
    }

    fn peek_next_batch(&self) -> Option<(&'static str, bool)> {
        self.inner
            .peek_next_batch()
            .map(|(kind, need_priv)| (macro_batch_kind_str(kind), need_priv))
    }

    fn next_batch_v21<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(&'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py
            .detach(|| self.inner.next_batch_v21(gd))
            .map_err(map_ppo_err)?;
        match res {
            None => Ok(None),
            Some((kind, slabs)) => {
                let include_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
                let d = crate::v21_bindings::v21_batch_to_pydict(py, slabs, include_opts)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((macro_batch_kind_str(kind), d)))
            }
        }
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(&'static str, Bound<'py, PyDict>)>> {
        if self.inner.enc_v21() {
            return self.next_batch_v21(py);
        }
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch_v20(gd));
        match res {
            None => Ok(None),
            Some((kind, bv20)) => {
                let hist_slice = self.inner.last_batch_pub_history();
                let ph = if !hist_slice.is_empty() {
                    Some(hist_slice.to_vec())
                } else if kind == MacroBatchKind::RootBelief {
                    Some(self.inner.last_root_belief_history().to_vec())
                } else {
                    None
                };
                let d = encoded_batch_v20_to_pydict(py, bv20, ph)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((macro_batch_kind_str(kind), d)))
            }
        }
    }

    fn next_batch_into(
        &mut self,
        py: Python<'_>,
        buf: &Bound<'_, PyDict>,
    ) -> PyResult<Option<PackedSingleMacroRet>> {
        if self.inner.enc_v21() {
            return Err(PyValueError::new_err(
                "MacroSearcher has enc_v21=True; call next_batch_v21() instead of legacy packed next_batch_into()",
            ));
        }
        let Some((kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        let need_v20 = self.inner.enc_v20();
        let need_hist = self.inner.collect_history();
        let (_state_guards, mut state_ptrs) = extract_state_bufs(buf, need_priv)?;
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
        let (_opt_guards, mut opt_ptrs) = if need_opts {
            let (g, p) = extract_opt_bufs(buf)?;
            (Some(g), Some(p))
        } else {
            (None, None)
        };
        let (_vg_guard, mut vg_ptr) = match extract_opt_rw::<f32>(buf, "v20_global")? {
            Some((g, p)) => (Some(g), Some(p)),
            None => {
                if need_v20 {
                    return Err(PyValueError::new_err(
                        "enc_v20=true requires writable 'v20_global' buffer in MacroSearcher buf",
                    ));
                }
                (None, None)
            }
        };
        if need_hist && buf.get_item("pub_history")?.is_none() {
            return Err(PyValueError::new_err(
                "collect_history=true requires writable 'pub_history' buffer in MacroSearcher buf",
            ));
        }
        let mut ranges = Vec::with_capacity(20);
        state_ptrs.push_ranges(&mut ranges);
        if let Some(ref op) = opt_ptrs {
            op.push_ranges(&mut ranges);
        }
        if let Some(ref vp) = vg_ptr {
            ranges.push(vp.byte_range());
        }
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta_opt = py
            .detach(|| {
                let mut sb = unsafe { state_ptrs.as_packed() };
                let mut ob = opt_ptrs.as_mut().map(|p| unsafe { p.as_packed() });
                let vg = vg_ptr.as_mut().map(|p| unsafe { p.as_mut_slice() });
                self.inner.next_batch_into_v20(&mut sb, ob.as_mut(), vg, gd)
            })
            .map_err(map_ppo_err)?;
        if meta_opt.is_some() {
            let hist = self.inner.last_batch_pub_history();
            if !hist.is_empty() {
                write_opt_pub_history_buf(buf, hist)?;
            }
        }
        Ok(meta_opt.map(|m| {
            (
                macro_batch_kind_str(m.kind),
                m.batch_size,
                m.total_options,
                m.pack_len,
                m.privileged,
            )
        }))
    }

    fn last_root_belief_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        hist_to_pyarray2(py, self.inner.last_root_belief_history())
    }

    fn last_batch_pub_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        hist_to_pyarray2(py, self.inner.last_batch_pub_history())
    }

    fn last_value_score_centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        Ok(PyArray1::from_slice(py, self.inner.last_value_score_centers()))
    }

    #[pyo3(signature = (
        logits,
        values,
        aux_rem_turns=None,
        aux_rem_breaks=None,
        aux_proj_race=None,
        belief_final=None,
        belief_hand=None,
        s2_gap=None,
        opp_intent=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
        aux_rem_turns: Option<PyReadonlyArray1<'_, f32>>,
        aux_rem_breaks: Option<PyReadonlyArray1<'_, f32>>,
        aux_proj_race: Option<PyReadonlyArray1<'_, f32>>,
        belief_final: Option<PyReadonlyArray2<'_, f32>>,
        belief_hand: Option<PyReadonlyArray2<'_, f32>>,
        s2_gap: Option<PyReadonlyArray1<'_, f32>>,
        opp_intent: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<()> {
        let lv = copy_1d_f32(logits);
        let vv = copy_1d_f32(values);
        let rt = aux_rem_turns.map(copy_1d_f32);
        let rb = aux_rem_breaks.map(copy_1d_f32);
        let pr = aux_proj_race.map(copy_1d_f32);
        let bf = flatten_belief_2d(belief_final, 17, "belief_final")?;
        let bh = flatten_belief_2d(belief_hand, 16, "belief_hand")?;
        let sg = s2_gap.map(copy_1d_f32);
        let oi = flatten_belief_2d(opp_intent, 5, "opp_intent")?;
        let gd = game_data();
        py.detach(|| {
            self.inner.submit_evals_full(
                &lv,
                &vv,
                rt.as_deref(),
                rb.as_deref(),
                pr.as_deref(),
                bf.as_deref(),
                bh.as_deref(),
                sg.as_deref(),
                oi.as_deref(),
                gd,
            )
        })
        .map_err(PyValueError::new_err)
    }

    fn result<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let (res, key_json, root_probs) =
            self.inner.take_result_bundle(gd).ok_or_else(|| {
                PyRuntimeError::new_err("MacroSearcher not done or result already taken")
            })?;
        let d = PyDict::new(py);
        d.set_item("chosen_idx", res.chosen_idx)?;
        d.set_item("greedy_idx", res.greedy_idx)?;
        d.set_item("chosen_key_json", key_json)?;
        d.set_item("root_probs", root_probs)?;
        d.set_item("cands", res.cands.clone())?;
        d.set_item("cand_scores", res.cand_scores.clone())?;
        d.set_item("searched", res.searched)?;
        d.set_item("verified", res.verified)?;
        d.set_item("frame_kind", res.frame_kind)?;
        let best_score = if res.searched {
            res.cands
                .iter()
                .zip(res.cand_scores.iter())
                .filter(|&(&ri, _)| ri == res.chosen_idx)
                .map(|(_, &sc)| sc)
                .reduce(f32::max)
        } else {
            None
        };
        d.set_item("best_score", best_score)?;
        // MacroSearch v5.0 diagnostics
        d.set_item("root_v_det_mean", res.root_v_det_mean)?;
        d.set_item("root_rem_turns_hat", res.root_rem_turns_hat)?;
        d.set_item("root_rem_breaks_hat", res.root_rem_breaks_hat)?;
        d.set_item("root_proj_race_hat", res.root_proj_race_hat)?;
        d.set_item("exact_post_crossing", res.exact_post_crossing)?;
        d.set_item("dynamic_endgame_triggered", res.dynamic_endgame_triggered)?;
        d.set_item("timed_out_stage", res.timed_out_stage)?;
        d.set_item("build_dedup_removed", res.build_dedup_removed)?;
        d.set_item("break_align_extensions", res.break_align_extensions)?;
        d.set_item("decided_fast_cut", res.decided_fast_cut)?;
        d.set_item("pre_break_boosted", res.pre_break_boosted)?;
        d.set_item("terminal_leaves", res.terminal_leaves)?;
        d.set_item("total_leaves", res.total_leaves)?;
        d.set_item("root_belief_queried", res.root_belief_queried)?;
        d.set_item("belief_final_weighted_worlds", res.belief_final_weighted_worlds)?;
        d.set_item("belief_hand_weighted_worlds", res.belief_hand_weighted_worlds)?;
        d.set_item("root_s2_gap", res.root_s2_gap)?;
        d.set_item("s2_worlds_chosen", res.s2_worlds_chosen)?;
        d.set_item("opp_intent_biased_replies", res.opp_intent_biased_replies)?;
        d.set_item("v6_setup_funnels", res.v6_setup_funnels)?;
        d.set_item(
            "v6_action_draft_full_expansions",
            res.v6_action_draft_full_expansions,
        )?;
        d.set_item("v6_endgame_beam_decisions", res.v6_endgame_beam_decisions)?;
        d.set_item("v6_endgame_beam_nodes", res.v6_endgame_beam_nodes)?;
        d.set_item("v6_endgame_beam_terminals", res.v6_endgame_beam_terminals)?;
        d.set_item("v6_cond_deepen_triggers", res.v6_cond_deepen_triggers)?;
        d.set_item("macro_pac_early_stops", res.macro_pac_early_stops)?;
        d.set_item(
            "macro_selective_3ply_triggers",
            res.macro_selective_3ply_triggers,
        )?;
        Ok(d)
    }
}
