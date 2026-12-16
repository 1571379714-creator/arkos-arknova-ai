//! Track #4 High-Throughput Batched Opening Determinization Evaluator (`OpeningDetEvalRunner`).
//!
//! Powers ALL 3 Track #4 evaluation & labeling workloads at `B = 1024–2048` packed `PolicyOnly`
//! throughput (`TRACK4_MULTI_ARCHETYPE_SPEC.md v2`, `P0-T4.1` / `P1-T4.3` / `P1-T4.4`):
//! 1. **Hard Dev `20261300` Split-Determinization Oracle Gate** (`mode="setup_keep"`,
//!    `split_sel_eval=True`, `include_true_deal=True`, `k_det=8`):
//!    - Advances `ActionDraft` (and Seat 0's `SetupKeep` for `seat=1`) using neutral `model_id=0`
//!      (`M4 3B`), pausing strictly at `to_move == seat && Frame::SetupKeep { player: seat }`.
//!    - Spawns `k_det` selection worlds (`split_tag=0`) + `k_det` disjoint eval worlds (`split_tag=1`)
//!      via Track #1's 0-bit Zero-Leak `constrained_determinize_v2_with_belief` + true deal (`split_tag=2`).
//! 2. **Companion Full Step-0 Standalone H2H** (`mode="full_step0"`, `k_det=0`, `include_true_deal=True`).
//! 3. **Stage B Multi-World `ΔEV` Teacher Labeling** (`opp_arms=[0, 1]` for 50/50 vs `E_B` & `E_S`)
//!    AND **`B2 M4-Cond` Zero-Bias Turn-0 `PolicyOnly` Routing** (pure full-game rollouts to
//!    `state.over == true`, ZERO `V_leaf` calls!).

use crate::endgame::advance_forced;
use crate::ppo_env::PpoError;
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::MapId;
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{encode_batch_packed_into, EncodeConfig, PackedOptionBuffers, PackedStateBuffers};
use rayon::prelude::*;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OpeningDetMode {
    /// Advance neutral `model_id=0` through `ActionDraft` (and Seat 0 `SetupKeep` when `seat==1`),
    /// pausing strictly at `to_move == seat && Frame::SetupKeep { player: seat }`.
    SetupKeep,
    /// Evaluate directly from Step 0 (`ActionDraft`-inclusive).
    FullStep0,
}

#[derive(Clone, Debug)]
pub struct OpeningDetEvalConfig {
    pub deal_seeds: Vec<u64>,
    pub map_pool: Vec<MapId>,
    pub k_det: usize,
    pub split_sel_eval: bool,
    pub include_true_deal: bool,
    pub det_base_seed: u64,
    pub v18_housing: bool,
    pub num_threads: usize,
    pub max_batch_size: usize,
    pub mode: OpeningDetMode,
    pub seats: Vec<u8>,
    pub opp_arms: Vec<u8>,
    pub use_py_rng: bool,
    pub max_decisions: u32,
}

/// Completed Paired-CRN opening evaluation result for one `(deal_seed, seat, split_tag, world_idx, arm, opp_arm)`.
#[derive(Clone, Debug)]
pub struct OpeningDetResult {
    pub deal_seed: u64,
    pub seat: u8,
    pub map_id: MapId,
    pub seat_maps: [MapId; 2],
    /// `0` = selection determinization, `1` = disjoint eval determinization, `2` = true un-determinized deal.
    pub split_tag: u8,
    /// `0..k_det` for sel, `k_det..2*k_det` for eval, `-1` for true deal.
    pub world_idx: i32,
    /// `0` = `E_B` (`model_id=0`), `1` = `E_S` (`model_id=1`).
    pub arm: u8,
    pub opp_arm: u8,
    /// `+1.0` solo win, `0.0` tie, `-1.0` loss for focal `seat` (or `0.0` if truncated).
    pub winner: f32,
    pub vp_me: i32,
    pub vp_opp: i32,
    pub vp_margin: i32,
    pub turns: u16,
    pub decisions: u32,
    pub truncated: bool,
    pub upgrades_mask_me: u8,
    pub upgrades_mask_opp: u8,
}

struct SetupPreJob {
    deal_seed: u64,
    seat: u8,
    map_id: MapId,
    state: GameState,
    opts: Vec<ActionKey>,
    knowledge: PublicKnowledgeTracker,
    decisions: u32,
    paused: bool,
    spawned: bool,
    failed: bool,
}

impl SetupPreJob {
    #[inline]
    fn is_at_pause_point(state: &GameState, seat: u8) -> bool {
        !state.over
            && engine::to_move(state) == seat
            && matches!(state.stack.last(), Some(Frame::SetupKeep { player }) if *player == seat)
    }

    fn new(
        deal_seed: u64,
        seat: u8,
        map_id: MapId,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        let mut state =
            engine::new_game_with_seat_maps(deal_seed, [map_id, map_id], data, use_py_rng);
        let mut knowledge = PublicKnowledgeTracker::new(seat);
        let (opts, evs) =
            public_events::capture_public_events_ret(|| advance_forced(&mut state, data));
        knowledge.observe_all(&evs);
        let paused = Self::is_at_pause_point(&state, seat);
        let failed = state.over || opts.is_empty();
        Self {
            deal_seed,
            seat,
            map_id,
            state,
            opts,
            knowledge,
            decisions: 0,
            paused,
            spawned: false,
            failed,
        }
    }

    fn step_one(&mut self, action_idx: usize, max_decisions: u32, data: &GameData) {
        let chosen = self.opts[action_idx].clone();
        let (next_opts, evs) = public_events::capture_public_events_ret(|| {
            engine::step_trusted(&mut self.state, &chosen, data);
            advance_forced(&mut self.state, data)
        });
        self.knowledge.observe_all(&evs);
        self.decisions += 1;
        self.opts = next_opts;
        if Self::is_at_pause_point(&self.state, self.seat) {
            self.paused = true;
        } else if self.state.over || self.opts.is_empty() || self.decisions >= max_decisions {
            self.failed = true;
        }
    }
}

struct EvalGameJob {
    deal_seed: u64,
    seat: u8,
    map_id: MapId,
    split_tag: u8,
    world_idx: i32,
    arm: u8,
    opp_arm: u8,
    state: GameState,
    opts: Vec<ActionKey>,
    decisions: u32,
    done: bool,
    truncated: bool,
}

impl EvalGameJob {
    #[inline]
    fn active_model_id(&self) -> u8 {
        if engine::to_move(&self.state) == self.seat {
            self.arm
        } else {
            self.opp_arm
        }
    }

    fn step_one(&mut self, action_idx: usize, max_decisions: u32, data: &GameData) {
        debug_assert!(!self.done);
        let chosen = self.opts[action_idx].clone();
        engine::step_trusted(&mut self.state, &chosen, data);
        self.decisions += 1;
        self.opts = advance_forced(&mut self.state, data);
        if self.state.over {
            self.done = true;
            self.truncated = false;
        } else if self.opts.is_empty() || self.decisions >= max_decisions {
            self.done = true;
            self.truncated = true;
        }
    }

    fn to_result(&self) -> OpeningDetResult {
        let me = self.seat as usize;
        let op = 1 - me;
        let scores = self.state.scores.unwrap_or_else(|| {
            [
                self.state.players[0].victory_points(),
                self.state.players[1].victory_points(),
            ]
        });
        let winner = if self.truncated || !self.state.over {
            0.0f32
        } else {
            let wins = engine::winners(&self.state);
            if wins.contains(&self.seat) {
                if wins.len() == 1 {
                    1.0f32
                } else {
                    0.0f32
                }
            } else {
                -1.0f32
            }
        };
        OpeningDetResult {
            deal_seed: self.deal_seed,
            seat: self.seat,
            map_id: self.map_id,
            seat_maps: self.state.seat_maps,
            split_tag: self.split_tag,
            world_idx: self.world_idx,
            arm: self.arm,
            opp_arm: self.opp_arm,
            winner,
            vp_me: scores[me],
            vp_opp: scores[op],
            vp_margin: scores[me] - scores[op],
            turns: self.state.players[0].turns_taken + self.state.players[1].turns_taken,
            decisions: self.decisions,
            truncated: self.truncated || !self.state.over,
            upgrades_mask_me: self.state.players[me].upgraded,
            upgrades_mask_opp: self.state.players[op].upgraded,
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum PendingTarget {
    PreJob(usize),
    EvalJob(usize),
}

/// High-throughput zero-copy packed opening determinization & paired-CRN evaluator.
pub struct OpeningDetEvalRunner {
    cfg: OpeningDetEvalConfig,
    pool: rayon::ThreadPool,
    pre_jobs: Vec<SetupPreJob>,
    eval_jobs: Vec<EvalGameJob>,
    pending_model_id: Option<u8>,
    pending_targets: Vec<PendingTarget>,
}

impl OpeningDetEvalRunner {
    pub fn new(mut cfg: OpeningDetEvalConfig, data: &GameData) -> Self {
        if cfg.map_pool.is_empty() {
            cfg.map_pool.push(MapId::Map0);
        }
        if cfg.seats.is_empty() {
            cfg.seats = vec![0, 1];
        }
        if cfg.opp_arms.is_empty() {
            cfg.opp_arms = vec![0];
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.num_threads.max(1))
            .build()
            .expect("failed to build OpeningDetEvalRunner rayon pool");

        let mut pre_jobs = Vec::new();
        let mut eval_jobs = Vec::new();

        match cfg.mode {
            OpeningDetMode::SetupKeep => {
                let pairs: Vec<(u64, u8, MapId)> = cfg
                    .deal_seeds
                    .iter()
                    .enumerate()
                    .flat_map(|(di, &seed)| {
                        let mid = cfg.map_pool[di % cfg.map_pool.len()];
                        cfg.seats.iter().map(move |&seat| (seed, seat, mid))
                    })
                    .collect();
                pre_jobs = pool.install(|| {
                    pairs
                        .par_iter()
                        .map(|&(seed, seat, mid)| {
                            SetupPreJob::new(seed, seat, mid, cfg.use_py_rng, data)
                        })
                        .collect()
                });
            }
            OpeningDetMode::FullStep0 => {
                let pairs: Vec<(u64, u8, MapId)> = cfg
                    .deal_seeds
                    .iter()
                    .enumerate()
                    .flat_map(|(di, &seed)| {
                        let mid = cfg.map_pool[di % cfg.map_pool.len()];
                        cfg.seats.iter().map(move |&seat| (seed, seat, mid))
                    })
                    .collect();
                let spawned: Vec<Vec<EvalGameJob>> = pool.install(|| {
                    pairs
                        .par_iter()
                        .map(|&(seed, seat, mid)| {
                            let mut st = engine::new_game_with_seat_maps(
                                seed,
                                [mid, mid],
                                data,
                                cfg.use_py_rng,
                            );
                            let mut pk = PublicKnowledgeTracker::new(seat);
                            let (opts, evs) = public_events::capture_public_events_ret(|| {
                                advance_forced(&mut st, data)
                            });
                            pk.observe_all(&evs);
                            Self::spawn_eval_jobs_for_paused(
                                seed, seat, mid, &st, &opts, &pk, 0, &cfg, data,
                            )
                        })
                        .collect()
                });
                for mut v in spawned {
                    eval_jobs.append(&mut v);
                }
            }
        }

        let mut runner = Self {
            cfg,
            pool,
            pre_jobs,
            eval_jobs,
            pending_model_id: None,
            pending_targets: Vec::new(),
        };
        runner.spawn_ready_pre_jobs(data);
        runner
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_eval_jobs_for_paused(
        deal_seed: u64,
        seat: u8,
        map_id: MapId,
        paused_state: &GameState,
        paused_opts: &[ActionKey],
        pk: &PublicKnowledgeTracker,
        base_decisions: u32,
        cfg: &OpeningDetEvalConfig,
        data: &GameData,
    ) -> Vec<EvalGameJob> {
        let mut worlds: Vec<(u8, i32, GameState, Vec<ActionKey>)> = Vec::new();
        let mut clean_state = paused_state.clone();
        let opp = 1 - (seat as usize);
        clean_state.players[opp].public_hand = pk.sanitized_public_hand(data);

        let n_det = if cfg.split_sel_eval {
            cfg.k_det * 2
        } else {
            cfg.k_det
        };
        for w in 0..n_det {
            let split_tag: u8 = if cfg.split_sel_eval && w >= cfg.k_det {
                1
            } else {
                0
            };
            let w_seed = mix64(
                cfg.det_base_seed
                    ^ deal_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (((seat as u64) + 1).wrapping_mul(0xD1B5_4A32_D192_ED03))
                    ^ (((w as u64) + 1).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );
            let mut det_rng = GameRng::fast(w_seed);
            let mut w_st = determinize::constrained_determinize_v2_with_belief(
                &clean_state,
                seat,
                pk,
                &mut det_rng,
                data,
                0.0,
            );
            let w_opts = advance_forced(&mut w_st, data);
            worlds.push((split_tag, w as i32, w_st, w_opts));
        }
        if cfg.include_true_deal {
            worlds.push((2u8, -1i32, clean_state, paused_opts.to_vec()));
        }

        let mut out = Vec::with_capacity(worlds.len() * cfg.opp_arms.len() * 2);
        for (split_tag, world_idx, w_st, w_opts) in worlds {
            let is_over = w_st.over;
            let is_trunc = !is_over && w_opts.is_empty();
            for &opp_arm in &cfg.opp_arms {
                for arm in [0u8, 1u8] {
                    out.push(EvalGameJob {
                        deal_seed,
                        seat,
                        map_id,
                        split_tag,
                        world_idx,
                        arm,
                        opp_arm,
                        state: w_st.clone(),
                        opts: w_opts.clone(),
                        decisions: base_decisions,
                        done: is_over || is_trunc,
                        truncated: is_trunc,
                    });
                }
            }
        }
        out
    }

    fn spawn_ready_pre_jobs(&mut self, data: &GameData) {
        let ready_indices: Vec<usize> = self
            .pre_jobs
            .iter()
            .enumerate()
            .filter(|(_, pj)| pj.paused && !pj.spawned && !pj.failed)
            .map(|(i, _)| i)
            .collect();
        if ready_indices.is_empty() {
            return;
        }
        let cfg = &self.cfg;
        let pre_jobs_ref = &self.pre_jobs;
        let batches: Vec<Vec<EvalGameJob>> = self.pool.install(|| {
            ready_indices
                .par_iter()
                .map(|&idx| {
                    let pj = &pre_jobs_ref[idx];
                    Self::spawn_eval_jobs_for_paused(
                        pj.deal_seed,
                        pj.seat,
                        pj.map_id,
                        &pj.state,
                        &pj.opts,
                        &pj.knowledge,
                        pj.decisions,
                        cfg,
                        data,
                    )
                })
                .collect()
        });
        for idx in ready_indices {
            self.pre_jobs[idx].spawned = true;
        }
        for mut v in batches {
            self.eval_jobs.append(&mut v);
        }
    }

    pub fn is_done(&self) -> bool {
        self.pending_model_id.is_none()
            && self.pre_jobs.iter().all(|p| p.spawned || p.failed)
            && self.eval_jobs.iter().all(|j| j.done)
    }

    fn select_next_model(&self) -> Option<(u8, usize, usize)> {
        let mut counts_by_model = [0usize; 4];
        let mut opts_by_model = [0usize; 4];
        for pj in &self.pre_jobs {
            if !pj.paused && !pj.spawned && !pj.failed {
                counts_by_model[0] += 1;
                opts_by_model[0] += pj.opts.len();
            }
        }
        for ej in &self.eval_jobs {
            if !ej.done {
                let mid = (ej.active_model_id() as usize).min(3);
                counts_by_model[mid] += 1;
                opts_by_model[mid] += ej.opts.len();
            }
        }
        let mut best_m = 0usize;
        let mut best_cnt = 0usize;
        for (m, &c) in counts_by_model.iter().enumerate() {
            if c > best_cnt {
                best_cnt = c;
                best_m = m;
            }
        }
        if best_cnt == 0 {
            None
        } else {
            let cap = self.cfg.max_batch_size.max(64);
            Some((best_m as u8, best_cnt.min(cap), opts_by_model[best_m]))
        }
    }

    pub fn peek_next_batch(&self) -> Option<(u8, usize, usize)> {
        self.select_next_model()
    }

    /// Encode the next packed `PolicyOnly` batch (`privileged = false`) for `model_id` into
    /// caller-owned pinned staging buffers. Strictly idempotent on `BufferTooSmall`.
    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: &mut PackedOptionBuffers<'_>,
        data: &GameData,
    ) -> Result<Option<(u8, usize, usize, usize)>, PpoError> {
        if self.pending_model_id.is_some() {
            return Err(PpoError::InvalidState(
                "submit_actions must be called before next_batch_into".to_string(),
            ));
        }
        let Some((mid, _, _)) = self.select_next_model() else {
            return Ok(None);
        };
        let cap = self.cfg.max_batch_size.max(64);
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing,
        };
        let (enc_res, targets) = {
            let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(cap);
            let mut targets: Vec<PendingTarget> = Vec::with_capacity(cap);
            if mid == 0 {
                for (pi, pj) in self.pre_jobs.iter().enumerate() {
                    if !pj.paused && !pj.spawned && !pj.failed {
                        items.push((&pj.state, pj.opts.as_slice()));
                        targets.push(PendingTarget::PreJob(pi));
                        if items.len() >= cap {
                            break;
                        }
                    }
                }
            }
            if items.len() < cap {
                for (ei, ej) in self.eval_jobs.iter().enumerate() {
                    if !ej.done && ej.active_model_id() == mid {
                        items.push((&ej.state, ej.opts.as_slice()));
                        targets.push(PendingTarget::EvalJob(ei));
                        if items.len() >= cap {
                            break;
                        }
                    }
                }
            }
            let enc_res = self
                .pool
                .install(|| {
                    encode_batch_packed_into(&items, enc_cfg, data, state_bufs, Some(opt_bufs))
                })
                .map_err(PpoError::BufferTooSmall)?;
            (enc_res, targets)
        };
        self.pending_model_id = Some(mid);
        self.pending_targets = targets;
        Ok(Some((
            mid,
            enc_res.batch_size,
            enc_res.total_options,
            enc_res.pack_len,
        )))
    }

    pub fn submit_actions(&mut self, actions: &[i32], data: &GameData) -> Result<(), PpoError> {
        if self.pending_model_id.is_none() {
            return Err(PpoError::InvalidState(
                "submit_actions called with no pending batch".to_string(),
            ));
        }
        if actions.len() != self.pending_targets.len() {
            return Err(PpoError::InvalidAction(format!(
                "actions len {} != pending batch {}",
                actions.len(),
                self.pending_targets.len()
            )));
        }
        // Validate ALL actions before mutating!
        for (&t, &a) in self.pending_targets.iter().zip(actions.iter()) {
            let n_opts = match t {
                PendingTarget::PreJob(pi) => self.pre_jobs[pi].opts.len(),
                PendingTarget::EvalJob(ei) => self.eval_jobs[ei].opts.len(),
            };
            if a < 0 || (a as usize) >= n_opts {
                return Err(PpoError::InvalidAction(format!(
                    "action {a} out of range [0, {n_opts})"
                )));
            }
        }
        self.pending_model_id = None;
        let targets = std::mem::take(&mut self.pending_targets);

        let mut pre_acts: Vec<Option<usize>> = vec![None; self.pre_jobs.len()];
        let mut eval_acts: Vec<Option<usize>> = vec![None; self.eval_jobs.len()];
        let mut any_pre = false;
        let mut any_eval = false;
        for (&t, &a) in targets.iter().zip(actions.iter()) {
            match t {
                PendingTarget::PreJob(pi) => {
                    pre_acts[pi] = Some(a as usize);
                    any_pre = true;
                }
                PendingTarget::EvalJob(ei) => {
                    eval_acts[ei] = Some(a as usize);
                    any_eval = true;
                }
            }
        }

        let max_dec = self.cfg.max_decisions;
        self.pool.install(|| {
            if any_pre {
                self.pre_jobs
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(pi, pj)| {
                        if let Some(a) = pre_acts[pi] {
                            pj.step_one(a, max_dec, data);
                        }
                    });
            }
            if any_eval {
                self.eval_jobs
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(ei, ej)| {
                        if let Some(a) = eval_acts[ei] {
                            ej.step_one(a, max_dec, data);
                        }
                    });
            }
        });
        if any_pre {
            self.spawn_ready_pre_jobs(data);
        }
        Ok(())
    }

    pub fn results(&self) -> Vec<OpeningDetResult> {
        self.eval_jobs.iter().map(EvalGameJob::to_result).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_encode::vocab as EV;

    #[test]
    fn opening_det_setup_keep_pause_zero_leak_and_split_eval() {
        let gd = game_data();
        let cfg = OpeningDetEvalConfig {
            deal_seeds: vec![20400001],
            map_pool: vec![MapId::Plan8a],
            k_det: 2,
            split_sel_eval: true,
            include_true_deal: true,
            det_base_seed: 20320000,
            v18_housing: true,
            num_threads: 2,
            max_batch_size: 128,
            mode: OpeningDetMode::SetupKeep,
            seats: vec![0, 1],
            opp_arms: vec![0],
            use_py_rng: false,
            max_decisions: 2500,
        };
        let mut runner = OpeningDetEvalRunner::new(cfg, gd);
        let max_b = 128usize;
        let max_m = max_b * 128;
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let mut scalars = vec![0.0f32; max_b * enc_cfg.total_scalars()];
        let mut context = vec![0i16; max_b * 2];
        let mut packed_card_ids = vec![0i16; max_b * enc_cfg.n_set_slots()];
        let mut packed_set_extras =
            vec![0.0f32; max_b * enc_cfg.n_set_slots() * enc_cfg.set_extra_stride()];
        let mut packed_slot_kind = vec![0u8; max_b * enc_cfg.n_set_slots()];
        let mut maps_dyn = vec![0u8; max_b * 2 * EV::N_CELLS * enc_cfg.cell_feature_stride()];
        let mut maps_bid = vec![0i16; max_b * 2];
        let mut option_words = vec![0i16; max_m * 3];
        let mut option_cards = vec![0i16; max_m * 5];
        let mut option_numbers = vec![0.0f32; max_m * EV::OPTION_NUMBERS];
        let mut option_cell_ids = vec![0u8; max_m * EV::MAX_OPTION_CELLS];
        let mut option_packed_slots = vec![0i16; max_m * 5];
        let mut option_build_cat = vec![0u8; max_m];
        let mut counts = vec![0i32; max_b];
        let mut owner = vec![0i32; max_m];

        let mut checked_zero_leak = false;
        let mut rng: u64 = 0x9988_7766_5544_3322;
        while !runner.is_done() {
            if !checked_zero_leak && runner.pre_jobs.iter().all(|p| p.paused) {
                for pj in &runner.pre_jobs {
                    assert!(SetupPreJob::is_at_pause_point(&pj.state, pj.seat));
                    // 0-bit Zero-Leak check: scrambling hidden deck / opp hand / opp finals / display
                    // MUST produce bit-identical determinized state!
                    let mut scrambled = pj.state.clone();
                    scrambled.deck.reverse();
                    scrambled.final_deck.reverse();
                    let opp = 1 - (pj.seat as usize);
                    scrambled.players[opp].hand.reverse();
                    scrambled.players[opp].final_cards.reverse();
                    let mut r1 = GameRng::fast(424242);
                    let mut r2 = GameRng::fast(424242);
                    let w1 = determinize::constrained_determinize_v2_with_belief(
                        &pj.state,
                        pj.seat,
                        &pj.knowledge,
                        &mut r1,
                        gd,
                        0.0,
                    );
                    let w2 = determinize::constrained_determinize_v2_with_belief(
                        &scrambled,
                        pj.seat,
                        &pj.knowledge,
                        &mut r2,
                        gd,
                        0.0,
                    );
                    assert_eq!(w1.deck, w2.deck);
                    assert_eq!(w1.players[opp].hand, w2.players[opp].hand);
                    assert_eq!(w1.players[opp].final_cards, w2.players[opp].final_cards);
                    assert_eq!(w1.display, w2.display);
                }
                checked_zero_leak = true;
            }
            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut packed_card_ids,
                packed_set_extras: &mut packed_set_extras,
                packed_slot_kind: &mut packed_slot_kind,
                maps_dyn: &mut maps_dyn,
                maps_bid: &mut maps_bid,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            let mut ob = PackedOptionBuffers {
                option_words: &mut option_words,
                option_cards: &mut option_cards,
                option_numbers: &mut option_numbers,
                option_cell_ids: &mut option_cell_ids,
                option_packed_slots: &mut option_packed_slots,
                option_build_cat: &mut option_build_cat,
                counts: &mut counts,
                owner: &mut owner,
            };
            let Some((_mid, bs, _m, _pk)) = runner.next_batch_into(&mut sb, &mut ob, gd).unwrap()
            else {
                break;
            };
            let mut acts = Vec::with_capacity(bs);
            for &c in counts.iter().take(bs) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                acts.push((rng as usize % (c as usize)) as i32);
            }
            runner.submit_actions(&acts, gd).unwrap();
        }
        assert!(checked_zero_leak, "both seats must reach SetupKeep pause point");
        let res = runner.results();
        // 1 deal * 2 seats * (2 sel + 2 eval + 1 true = 5 worlds) * 2 arms = 20 results!
        assert_eq!(res.len(), 20);
        assert!(res.iter().all(|r| !r.truncated));
        assert_eq!(res.iter().filter(|r| r.split_tag == 0).count(), 8);
        assert_eq!(res.iter().filter(|r| r.split_tag == 1).count(), 8);
        assert_eq!(res.iter().filter(|r| r.split_tag == 2).count(), 4);
    }
}
