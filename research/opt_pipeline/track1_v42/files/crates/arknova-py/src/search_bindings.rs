//! PyO3 bindings for `arknova-search`:
//! - `EndgameMatchRunner` (single-model & dual-model `next_batch_dual`)
//! - `GumbelBatchPool` (unified PCR + full KataGo aux targets)
//! - `ReplayBuffer` (compact Rust ring buffer + zero-copy `push_from_pool` + parallel `sample_batch`)
//! - `HeadToHeadRunner` (`N=100` symmetric paired deals + full behavioral health audit)

use crate::encoded_batch_to_pydict;
use crate::ppo_bindings::{extract_opt_bufs, extract_state_bufs, map_ppo_err, verify_disjoint};
use arknova_core::data::game_data;
use arknova_search::{
    AgentSpec, BatchKind, EndgameConfig, EndgameMatchRunner as RustEndgameRunner,
    GumbelBatchPool as RustPool, GumbelConfig, HeadToHeadRunner as RustH2HRunner, MacroBatchKind,
    MacroConfig, MacroH2HRunner as RustMacroH2HRunner, ReplayBuffer as RustReplayBuffer,
    SampledBatch, UnifiedAgentSpec,
};
use numpy::{PyArray1, PyReadonlyArray1};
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
        v18_housing=false,
        map_pool=None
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
        map_pool: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let parsed_maps = crate::parse_map_pool(map_pool)?;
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
            RustPool::new_with_maps(
                n_envs,
                cfg,
                base_seed,
                num_threads,
                record_samples,
                keep_fast_prob,
                v18_housing,
                &parsed_maps,
                gd,
            )
        });
        Ok(Self { inner })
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
        let sb = py.detach(|| self.inner.encode_drained_samples(privileged, v18_housing, gd));
        match sb {
            None => Ok(None),
            Some(batch) => Ok(Some(sampled_batch_to_pydict(py, batch)?)),
        }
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
    let v18: bool = d
        .get_item("v18_housing")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(true);
    match kind.as_str() {
        "greedy" => Ok(UnifiedAgentSpec::Greedy { v18_housing: v18 }),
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
            let get_bool = |k: &str, v0: bool| -> PyResult<bool> {
                Ok(d.get_item(k)?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(v0))
            };
            let terminal_anchor_mode = get_u8("terminal_anchor_mode", def.terminal_anchor_mode)?;
            if terminal_anchor_mode > 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "terminal_anchor_mode must be 0, 1, or 2 (got {terminal_anchor_mode})"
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
                frame_scope: get_u8("frame_scope", def.frame_scope)?,
                prior_weight: get_f32("prior_weight", def.prior_weight)?,
                use_privileged_value: get_bool("privileged", def.use_privileged_value)?,
                endgame_proj_blend: get_f32("endgame_proj_blend", def.endgame_proj_blend)?,
                halving_first_worlds: get_usize("halving_first_worlds", def.halving_first_worlds)?,
                rollout_temp: get_f32("rollout_temp", def.rollout_temp)?,
                v18_housing: v18,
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
            }))
        }
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown agent kind: {other}"
        ))),
    }
}

#[pyclass(name = "MacroH2HRunner")]
pub struct PyMacroH2HRunner {
    inner: RustMacroH2HRunner,
}

type PackedMacroRet = (u8, &'static str, usize, usize, usize, bool);

#[pymethods]
impl PyMacroH2HRunner {
    #[new]
    #[pyo3(signature = (
        games,
        spec_a,
        spec_b,
        det_base_seed=20261205,
        num_threads=6,
        max_batch_size=2048,
        use_py_rng=false,
        map_pool=None,
        b_map_pool=None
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
        let sa = parse_unified_spec(spec_a)?;
        let sb = parse_unified_spec(spec_b)?;
        let gd = game_data();
        let inner = py.detach(|| {
            RustMacroH2HRunner::new_with_seat_map_pools(
                &games,
                &parsed_maps,
                &parsed_b_maps,
                sa,
                sb,
                det_base_seed,
                num_threads,
                max_batch_size,
                use_py_rng,
                gd,
            )
        });
        Ok(Self { inner })
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn peek_next_batch(&self) -> Option<(u8, &'static str, bool)> {
        self.inner
            .peek_next_batch()
            .map(|(mid, kind, priv_flag)| (mid, macro_batch_kind_str(kind), priv_flag))
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some((mid, kind, batch)) => {
                let d = encoded_batch_to_pydict(py, batch)?;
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
            d.set_item(
                "seat_maps",
                vec![r.seat_maps[0].as_str(), r.seat_maps[1].as_str()],
            )?;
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

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.telemetry();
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
        Ok(d)
    }
}
