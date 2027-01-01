//! PyO3 bindings for `arknova-search`:
//! - `EndgameMatchRunner` (single-model & dual-model `next_batch_dual`)
//! - `GumbelBatchPool` (unified PCR + full KataGo aux targets)
//! - `ReplayBuffer` (compact Rust ring buffer + zero-copy `push_from_pool` + parallel `sample_batch`)
//! - `HeadToHeadRunner` (`N=100` symmetric paired deals + full behavioral health audit)

use crate::encoded_batch_to_pydict;
use crate::ppo_bindings::{
    extract_opt_bufs, extract_rw, extract_state_bufs, map_ppo_err, verify_disjoint,
};
use arknova_core::data::game_data;
use arknova_core::engine;
use arknova_core::ids::{parse_promo_packs_mask, Ruleset, MAX_PLAYERS};
use arknova_encode::v21::{PackedV21OptionBuffers, PackedV21StateBuffers};
use arknova_search::{
    AgentSpec, BatchKind, EndgameConfig, EndgameMatchRunner as RustEndgameRunner,
    GumbelBatchPool as RustPool, GumbelConfig, HeadToHeadRunner as RustH2HRunner, MacroBatchKind,
    MacroConfig, MacroGameResult, MacroH2HRunner as RustMacroH2HRunner, MacroTelemetry,
    ReplayBuffer as RustReplayBuffer, SampledBatch, SingleMacroRunner as RustSingleMacroRunner,
    UnifiedAgentSpec,
};
use numpy::{PyArray1, PyReadonlyArray1};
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
        b_map_pool=None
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
                v18_housing: a_v18_housing,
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
                v18_housing: a_v18_housing,
            }
        };
        let spec_b = if b_sims == 0 {
            AgentSpec::Greedy {
                v18_housing: b_v18_housing,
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
                v18_housing: b_v18_housing,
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
            Some((mid, batch)) => {
                let d = encoded_batch_to_pydict(py, batch)?;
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

fn macro_batch_kind_str(kind: MacroBatchKind) -> &'static str {
    match kind {
        MacroBatchKind::PolicyOnly => "policy",
        MacroBatchKind::ValueOnly => "value",
        MacroBatchKind::PolicyAndValue => "policy_value",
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
        || enc_v21;
    let max_seats: usize = d
        .get_item("max_seats")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(MAX_PLAYERS);
    if !(2..=MAX_PLAYERS).contains(&max_seats) {
        return Err(PyValueError::new_err(format!(
            "max_seats must be in 2..={MAX_PLAYERS} (got {max_seats})"
        )));
    }
    match kind.as_str() {
        "greedy" => Ok(UnifiedAgentSpec::Greedy {
            v18_housing: v18,
            max_seats,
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
                    "score_center_scale must be finite and > 0.0 (got {score_center_scale})"
                )));
            }
            let race_t_stop = get_f32("race_t_stop", def.race_t_stop)?;
            if !race_t_stop.is_finite() || race_t_stop < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "race_t_stop must be finite and >= 0.0 (got {race_t_stop})"
                )));
            }
            let opp_pikl_eta = get_f32("opp_pikl_eta", def.opp_pikl_eta)?;
            if !opp_pikl_eta.is_finite() || opp_pikl_eta < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "opp_pikl_eta must be finite and >= 0.0 (got {opp_pikl_eta})"
                )));
            }
            let frame_scope = get_u8("frame_scope", def.frame_scope)?;
            if frame_scope > 4 {
                return Err(PyValueError::new_err(format!(
                    "frame_scope must be in 0..=4 (got {frame_scope})"
                )));
            }
            let upgrade_prior_weight =
                get_f32("upgrade_prior_weight", def.upgrade_prior_weight)?;
            if !upgrade_prior_weight.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "upgrade_prior_weight must be finite (got {upgrade_prior_weight})"
                )));
            }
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
                build_per_bucket: get_usize("build_per_bucket", def.build_per_bucket)?.max(1),
                semantic_sub_strat: get_bool("semantic_sub_strat", def.semantic_sub_strat)?,
                frame_scope,
                prior_weight: get_f32("prior_weight", def.prior_weight)?,
                use_privileged_value: get_bool("privileged", def.use_privileged_value)?,
                endgame_proj_blend: get_f32("endgame_proj_blend", def.endgame_proj_blend)?,
                halving_first_worlds: get_usize("halving_first_worlds", def.halving_first_worlds)?,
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
                me_next_cands: get_usize("me_next_cands", def.me_next_cands)?,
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
                time_budget_ms: get_u32("time_budget_ms", def.time_budget_ms)?,
                enc_v21,
                collect_history,
                rollout_skip_trivial_frames: get_bool(
                    "rollout_skip_trivial_frames",
                    def.rollout_skip_trivial_frames,
                )?,
                v5_build_top2_strat: get_bool("v5_build_top2_strat", def.v5_build_top2_strat)?,
                v5_build_exact_dedup: get_bool("v5_build_exact_dedup", def.v5_build_exact_dedup)?,
                cand_min_ratio: get_f32("cand_min_ratio", def.cand_min_ratio)?,
                cand_cum_prob: get_f32("cand_cum_prob", def.cand_cum_prob)?,
                sub_skip_p1_thresh: get_f32("sub_skip_p1_thresh", def.sub_skip_p1_thresh)?,
                discard_skip_p1_thresh: get_f32(
                    "discard_skip_p1_thresh",
                    def.discard_skip_p1_thresh,
                )?,
                sub_horizon_turns: get_i32("sub_horizon_turns", def.sub_horizon_turns)?,
                sub_num_worlds: get_usize("sub_num_worlds", def.sub_num_worlds)?,
                sub_opp_reply_cands: get_i32("sub_opp_reply_cands", def.sub_opp_reply_cands)?,
                endgame_opp_reply_cands: get_i32(
                    "endgame_opp_reply_cands",
                    def.endgame_opp_reply_cands,
                )?,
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
        d.set_item("ruleset", r.ruleset.as_str())?;
        d.set_item("marine_draft", r.marine_draft)?;
        d.set_item("peaceful", r.peaceful)?;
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

fn macro_telemetry_to_pydict<'py>(
    py: Python<'py>,
    t: MacroTelemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("decisions_a", t.decisions_a)?;
    d.set_item("decisions_b", t.decisions_b)?;
    d.set_item("searches_a", t.searches_a)?;
    d.set_item("verified_a", t.verified_a)?;
    d.set_item("overrides_a", t.overrides_a)?;
    d.set_item("terminal_leaves_a", t.terminal_leaves_a)?;
    d.set_item("total_leaves_a", t.total_leaves_a)?;
    d.set_item("rollout_steps_a", t.rollout_steps_a)?;
    let bf = PyDict::new(py);
    for (k, (tot, srch, ov)) in t.by_frame_a {
        bf.set_item(k, (tot, srch, ov))?;
    }
    d.set_item("by_frame_a", bf)?;
    d.set_item("upgrade_switch_counts", t.upgrade_switch_counts.to_vec())?;
    d.set_item("macro_pac_early_stops_a", t.macro_pac_early_stops_a)?;
    d.set_item("macro_selective_3ply_triggers_a", t.macro_selective_3ply_triggers_a)?;
    // Symmetric Side B mirrors
    d.set_item("searches_b", t.searches_b)?;
    d.set_item("verified_b", t.verified_b)?;
    d.set_item("overrides_b", t.overrides_b)?;
    d.set_item("terminal_leaves_b", t.terminal_leaves_b)?;
    d.set_item("total_leaves_b", t.total_leaves_b)?;
    d.set_item("rollout_steps_b", t.rollout_steps_b)?;
    let bfb = PyDict::new(py);
    for (k, (tot, srch, ov)) in t.by_frame_b {
        bfb.set_item(k, (tot, srch, ov))?;
    }
    d.set_item("by_frame_b", bfb)?;
    d.set_item("upgrade_switch_counts_b", t.upgrade_switch_counts_b.to_vec())?;
    d.set_item("macro_pac_early_stops_b", t.macro_pac_early_stops_b)?;
    d.set_item("macro_selective_3ply_triggers_b", t.macro_selective_3ply_triggers_b)?;
    Ok(d)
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
        n_players=2,
        ruleset="marine",
        marine_draft=true,
        peaceful=false,
        promo_packs="all",
        max_seats=None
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
        n_players: u8,
        ruleset: &str,
        marine_draft: bool,
        peaceful: bool,
        promo_packs: &str,
        max_seats: Option<usize>,
    ) -> PyResult<Self> {
        if !(2..=MAX_PLAYERS as u8).contains(&n_players) {
            return Err(PyValueError::new_err(format!(
                "n_players must be in 2..={MAX_PLAYERS}, got {n_players}"
            )));
        }
        for &(_, seat_a) in &games {
            if seat_a >= n_players {
                return Err(PyValueError::new_err(format!(
                    "seat_a={seat_a} out of range for n_players={n_players}"
                )));
            }
        }
        let rs = Ruleset::parse(ruleset)
            .ok_or_else(|| PyValueError::new_err(format!("unknown ruleset '{ruleset}'")))?;
        let promo_mask = parse_promo_packs_mask(promo_packs).map_err(PyValueError::new_err)?;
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
            if !(2..=MAX_PLAYERS).contains(&ms) || ms < n_players as usize {
                return Err(PyValueError::new_err(format!(
                    "max_seats={ms} invalid for n_players={n_players}"
                )));
            }
            sa.set_max_seats(ms);
            sb.set_max_seats(ms);
        } else {
            if sa.max_seats() < n_players as usize {
                return Err(PyValueError::new_err(format!(
                    "spec_a max_seats={} < n_players={n_players}",
                    sa.max_seats()
                )));
            }
            if sb.max_seats() < n_players as usize {
                return Err(PyValueError::new_err(format!(
                    "spec_b max_seats={} < n_players={n_players}",
                    sb.max_seats()
                )));
            }
        }
        let gd = game_data();
        let inner = py.detach(|| {
            RustMacroH2HRunner::new_with_config(
                &games,
                &parsed_maps,
                &parsed_b_maps,
                sa,
                sb,
                det_base_seed,
                num_threads,
                max_batch_size,
                use_py_rng,
                n_players,
                rs,
                marine_draft,
                peaceful,
                promo_mask,
                gd,
            )
        });
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn model_enc_v21(&self, model_id: u8) -> bool {
        self.inner.model_enc_v21(model_id)
    }

    fn set_merge_same_model(&mut self, enable: bool) -> PyResult<()> {
        self.inner
            .set_merge_same_model(enable)
            .map_err(PyValueError::new_err)
    }

    fn last_batch_side_counts(&self) -> (usize, usize) {
        self.inner.last_batch_side_counts()
    }

    fn last_value_score_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, self.inner.last_value_score_centers())
    }

    fn peek_next_batch(&self) -> Option<(u8, &'static str, bool)> {
        self.inner
            .peek_next_batch()
            .map(|(mid, kind, priv_flag)| (mid, macro_batch_kind_str(kind), priv_flag))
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
            Some((mid, kind, batch)) => {
                let inc_opts = kind != MacroBatchKind::ValueOnly;
                let d = crate::v21_bindings::v21_batch_to_pydict(py, batch, inc_opts)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((mid, macro_batch_kind_str(kind), d)))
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
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some((mid, kind, batch)) => {
                let d = encoded_batch_to_pydict(py, batch)?;
                if kind == MacroBatchKind::ValueOnly {
                    d.set_item(
                        "score_center",
                        PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                    )?;
                }
                Ok(Some((mid, macro_batch_kind_str(kind), d)))
            }
        }
    }

    /// Zero-copy packed batch encoding directly into caller-owned pinned staging buffers
    /// (`PinnedStagingBuffer.rust_dict`). Pass `(buf_a, buf_b)` when models A and B have
    /// different encoder/privilege settings, or just `(buf_a,)` to share one buffer.
    ///
    /// Returns `None` when done, else `(model_id, kind_str, batch_size, total_options, pack_len, privileged)`.
    /// Raises `BufferError` (without mutating pending state!) if `option_cap` is too small.
    #[pyo3(signature = (buf_a, buf_b=None))]
    fn next_batch_into(
        &mut self,
        py: Python<'_>,
        buf_a: &Bound<'_, PyDict>,
        buf_b: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<PackedMacroRet>> {
        let Some((mid, kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if self.inner.model_enc_v21(mid) {
            return Err(PyValueError::new_err(format!(
                "model_id={mid} uses enc_v21=True; call next_batch_into_v21() or next_batch_v21() instead"
            )));
        }
        let target_dict = if mid == 0 {
            buf_a
        } else {
            buf_b.unwrap_or(buf_a)
        };
        let (_state_guards, mut state_ptrs) = extract_state_bufs(target_dict, need_priv)?;
        let need_opts = kind != MacroBatchKind::ValueOnly;
        let (_opt_guards, mut opt_ptrs) = if need_opts {
            let (g, p) = extract_opt_bufs(target_dict)?;
            (Some(g), Some(p))
        } else {
            (None, None)
        };
        let mut ranges = Vec::with_capacity(18);
        state_ptrs.push_ranges(&mut ranges);
        if let Some(ref op) = opt_ptrs {
            op.push_ranges(&mut ranges);
        }
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta_opt = py
            .detach(|| {
                let mut sb = unsafe { state_ptrs.as_packed() };
                let mut ob = opt_ptrs.as_mut().map(|p| unsafe { p.as_packed() });
                self.inner.next_batch_into(&mut sb, ob.as_mut(), gd)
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

    /// Zero-copy `enc_v21` (`V21U`) packed batch encoding directly into caller-owned pinned 3-slab staging buffers.
    #[pyo3(signature = (buf_a, buf_b=None))]
    fn next_batch_into_v21(
        &mut self,
        py: Python<'_>,
        buf_a: &Bound<'_, PyDict>,
        buf_b: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<PackedMacroRet>> {
        let Some((mid, kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if !self.inner.model_enc_v21(mid) {
            return Err(PyValueError::new_err(format!(
                "model_id={mid} does not use enc_v21=True; call next_batch_into() instead"
            )));
        }
        let target_buf = if mid == 0 {
            buf_a
        } else {
            buf_b.unwrap_or(buf_a)
        };
        let need_opts = kind != MacroBatchKind::ValueOnly;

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
        macro_results_to_pylist(py, self.inner.results(gd))
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        macro_telemetry_to_pydict(py, self.inner.telemetry())
    }
}

#[pyclass(name = "MacroSearcher")]
pub struct PyMacroSearcher {
    inner: RustSingleMacroRunner,
}

#[pymethods]
impl PyMacroSearcher {
    #[new]
    #[pyo3(signature = (env, spec, det_seed=20261205, num_threads=8, max_batch_size=2048))]
    fn new(
        py: Python<'_>,
        env: &crate::ParityEnv,
        spec: &Bound<'_, PyDict>,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
    ) -> PyResult<Self> {
        let cfg = match parse_unified_spec(spec)? {
            UnifiedAgentSpec::Macro(mc) => mc,
            _ => {
                return Err(PyValueError::new_err(
                    "MacroSearcher requires spec with kind='macro'",
                ))
            }
        };
        if env.state.over {
            return Err(PyValueError::new_err("game is over"));
        }
        let gd = game_data();
        let state = env.state.clone();
        let actor = engine::to_move(&state) as usize;
        let pk = env.knowledge[actor].clone();
        let hist = env.history.clone();
        let inner = py
            .detach(|| {
                RustSingleMacroRunner::new_with_knowledge_and_tracker(
                    &state,
                    Some(&pk),
                    Some(&hist),
                    cfg,
                    det_seed,
                    num_threads,
                    max_batch_size,
                    gd,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn enc_v21(&self) -> bool {
        self.inner.enc_v21()
    }

    fn last_value_score_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, self.inner.last_value_score_centers())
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
            Some((kind, batch)) => {
                let inc_opts = kind != MacroBatchKind::ValueOnly;
                let d = crate::v21_bindings::v21_batch_to_pydict(py, batch, inc_opts)?;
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
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some((kind, batch)) => {
                let d = encoded_batch_to_pydict(py, batch)?;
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

    /// Zero-copy packed batch encoding directly into caller-owned `PinnedStagingBuffer.rust_dict`.
    /// Returns `None` when done, else `(kind_str, batch_size, total_options, pack_len, privileged)`.
    /// Raises `BufferError` (without mutating pending state!) if `option_cap` is too small.
    fn next_batch_into(
        &mut self,
        py: Python<'_>,
        buf: &Bound<'_, PyDict>,
    ) -> PyResult<Option<PackedSingleMacroRet>> {
        let Some((kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if self.inner.enc_v21() {
            return Err(PyValueError::new_err(
                "MacroSearcher uses enc_v21=True; call next_batch_into_v21() or next_batch_v21() instead",
            ));
        }
        let (_state_guards, mut state_ptrs) = extract_state_bufs(buf, need_priv)?;
        let need_opts = kind != MacroBatchKind::ValueOnly;
        let (_opt_guards, mut opt_ptrs) = if need_opts {
            let (g, p) = extract_opt_bufs(buf)?;
            (Some(g), Some(p))
        } else {
            (None, None)
        };
        let mut ranges = Vec::with_capacity(18);
        state_ptrs.push_ranges(&mut ranges);
        if let Some(ref op) = opt_ptrs {
            op.push_ranges(&mut ranges);
        }
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta_opt = py
            .detach(|| {
                let mut sb = unsafe { state_ptrs.as_packed() };
                let mut ob = opt_ptrs.as_mut().map(|p| unsafe { p.as_packed() });
                self.inner.next_batch_into(&mut sb, ob.as_mut(), gd)
            })
            .map_err(map_ppo_err)?;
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

    /// Zero-copy `enc_v21` (`V21U`) packed batch encoding directly into caller-owned pinned 3-slab staging buffers.
    fn next_batch_into_v21(
        &mut self,
        py: Python<'_>,
        buf: &Bound<'_, PyDict>,
    ) -> PyResult<Option<PackedSingleMacroRet>> {
        let Some((kind, need_priv)) = self.inner.peek_next_batch() else {
            return Ok(None);
        };
        if !self.inner.enc_v21() {
            return Err(PyValueError::new_err(
                "MacroSearcher does not use enc_v21=True; call next_batch_into() instead",
            ));
        }
        let need_opts = kind != MacroBatchKind::ValueOnly;

        let (_g_fp16, mut p_fp16) = extract_rw::<u16>(buf, "fp16_slab")?;
        let (_g_u8, mut p_u8) = extract_rw::<u8>(buf, "int_u8_slab")?;
        let (_g_i16, mut p_i16) = extract_rw::<i16>(buf, "int_i16_slab")?;

        let (_g_priv, mut p_priv) = if need_priv {
            let (gps, pps) = extract_rw::<i16>(buf, "priv_sets")?;
            let (gpfp, ppfp) = extract_rw::<u16>(buf, "priv_fp16_slab")?;
            (Some((gps, gpfp)), Some((pps, ppfp)))
        } else {
            (None, None)
        };

        let (_g_opts, mut p_opts) = if need_opts {
            let (gofp, pofp) = extract_rw::<u16>(buf, "opt_fp16")?;
            let (goi16, poi16) = extract_rw::<i16>(buf, "opt_i16_slab")?;
            let (gou8, pou8) = extract_rw::<u8>(buf, "opt_u8_slab")?;
            let (gocnt, pocnt) = extract_rw::<i32>(buf, "counts")?;
            let (goown, poown) = extract_rw::<i32>(buf, "owner")?;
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
                macro_batch_kind_str(m.kind),
                m.batch_size,
                m.total_options,
                m.pack_len,
                m.privileged,
            )
        }))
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
        py.detach(|| self.inner.submit_evals(&lv, &vv, gd))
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
        Ok(d)
    }
}
