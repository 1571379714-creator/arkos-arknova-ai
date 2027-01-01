//! Pure-Rust Exact Endgame Solver (`arknova/rl/endgame.py` + `EndgameOnlyPolicyBot`)
//! implemented as a zero-blocking batched state machine for both single-game `<1.0s` latency
//! and massive concurrent `N >= 100` paired-deal evaluation.

use crate::buckets::select_endgame_candidates;
use crate::gumbel::{GumbelConfig, GumbelSearch};
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::rng::GameRng;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatch};
use rayon::prelude::*;

#[derive(Copy, Clone, Debug)]
pub struct EndgameConfig {
    pub vp_thresh: i32,
    pub dets: usize,
    pub beam_width: usize,
    pub max_turn_depth: i32,
    pub max_substeps: usize,
    pub max_rollout_steps: usize,
    pub max_cands: usize,
    pub prior_weight: f32,
    pub use_privileged_leaf_value: bool,
}

impl Default for EndgameConfig {
    fn default() -> Self {
        Self {
            vp_thresh: -18,
            dets: 6,
            beam_width: 3,
            max_turn_depth: 2,
            max_substeps: 10,
            max_rollout_steps: 40,
            max_cands: 10,
            prior_weight: 0.004,
            use_privileged_leaf_value: true,
        }
    }
}

#[inline]
pub fn is_endgame(state: &GameState, vp_thresh: i32) -> bool {
    if state.over || state.stack.is_empty() {
        return false;
    }
    if state.end_by.is_some() {
        return true;
    }
    state
        .players
        .iter()
        .any(|pl| pl.victory_points() >= vp_thresh)
}

#[inline]
pub fn total_turns(state: &GameState) -> i32 {
    (state.players[0].turns_taken + state.players[1].turns_taken) as i32
}

#[inline]
pub fn prior_bonus(prob: f32, weight: f32) -> f32 {
    weight * prob.max(0.02).ln()
}

/// Exact match to `arknova/rl/endgame.py:107-122`.
pub fn exact_leaf_value(
    state: &GameState,
    actor: u8,
    net_val_for_actor: Option<f32>,
    data: &GameData,
) -> f32 {
    if state.over {
        let win = engine::winners(state);
        let outcome = if win.contains(&actor) {
            if win.len() == 1 {
                1.0f32
            } else {
                0.0f32
            }
        } else {
            -1.0f32
        };
        let my_vp = state.players[actor as usize].victory_points() as f32;
        let opp_vp = state.players[1 - (actor as usize)].victory_points() as f32;
        return outcome + 0.08 * ((my_vp - opp_vp) / 15.0).tanh();
    }
    let vps = scoring::projected_final_vps(state, data);
    let my_proj = vps[actor as usize];
    let opp_proj = vps[1 - (actor as usize)];
    let proj_val = ((my_proj - opp_proj) / 14.0).tanh();
    match net_val_for_actor {
        None => proj_val,
        Some(nv) => {
            let w_exact = if state.end_by.is_some() { 0.75 } else { 0.55 };
            w_exact * proj_val + (1.0 - w_exact) * nv
        }
    }
}

/// Advance all forced 1-option frames in place; returns the pending options (`len > 1` or empty if over).
pub fn advance_forced(state: &mut GameState, data: &GameData) -> Vec<ActionKey> {
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.len() > 1 {
            return opts;
        }
        if opts.is_empty() {
            return opts;
        }
        engine::step_trusted(state, &opts[0], data);
    }
    Vec::new()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

// ---- Per-branch beam/rollout state inside one endgame search ----------------

struct BeamBranch {
    cand_idx: usize,
    init_turns: i32,
    beam: Vec<GameState>,
    beam_opts: Vec<Vec<ActionKey>>,
    finished: Vec<GameState>,
    next_states: Vec<GameState>,
    substep: usize,
    beam_done: bool,
    final_world: Option<GameState>,
    rollout_opts: Vec<ActionKey>,
    rollout_done: bool,
    leaf_score: Option<f32>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SearchPhase {
    BeamPolicy,
    BeamPruneVal,
    BeamFinishVal,
    RolloutPolicy,
    FinalLeafVal,
}

struct ActiveEndgame {
    actor: u8,
    root_opts: Vec<ActionKey>,
    root_probs: Vec<f32>,
    cands: Vec<usize>,
    target_turns: i32,
    phase: SearchPhase,
    rollout_step: usize,
    branches: Vec<BeamBranch>, // len = dets * cands.len()
}

enum SlotState {
    NeedRootPolicy {
        opts: Vec<ActionKey>,
    },
    InChallengerGumbel {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<GumbelSearch>,
    },
    InEndgame(Box<ActiveEndgame>),
    Finished,
}

#[derive(Clone, Debug)]
pub struct MatchGameResult {
    pub seed: u64,
    pub endgame_seat: Option<u8>,
    pub scores: [i32; 2],
    pub winners: Vec<u8>,
    pub decisions: u32,
    pub endgame_calls: u32,
    pub overrides: u32,
}

struct GameSlot {
    seed: u64,
    endgame_seat: Option<u8>,
    state: GameState,
    det_rng: GameRng,
    decisions: u32,
    endgame_calls: u32,
    overrides: u32,
    slot_state: SlotState,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BatchKind {
    Policy,         // privileged=false, need_value=false -> returns logits
    ValueOnly,      // privileged=cfg.use_privileged_leaf_value, value_only=true -> returns values
    PolicyAndValue, // challenger Gumbel MCTS -> returns (logits, values)
}

#[derive(Copy, Clone, Debug)]
enum PendingTarget {
    RootPolicy {
        slot: usize,
    },
    ChallengerGumbel {
        slot: usize,
        world: usize,
    },
    BeamPolicy {
        slot: usize,
        br: usize,
        b_idx: usize,
    },
    BeamPruneVal {
        slot: usize,
        br: usize,
        n_idx: usize,
    },
    BeamFinishVal {
        slot: usize,
        br: usize,
        f_idx: usize,
    },
    RolloutPolicy {
        slot: usize,
        br: usize,
    },
    FinalLeafVal {
        slot: usize,
        br: usize,
    },
}

/// Multi-game concurrent exact endgame runner (works identically for `N=1` single-game latency
/// or `N=200` paired-deal batch evaluation).
pub struct EndgameMatchRunner {
    cfg: EndgameConfig,
    pub challenger_v18_housing: bool,
    pub challenger_gumbel_cfg: Option<GumbelConfig>,
    pub endgame_v18_housing: bool,
    pub endgame_midgame_gumbel_cfg: Option<GumbelConfig>,
    slots: Vec<GameSlot>,
    pending_kind: Option<BatchKind>,
    pending_targets: Vec<PendingTarget>,
    pending_counts: Vec<usize>,
}

impl EndgameMatchRunner {
    pub fn new(
        games: &[(u64, Option<u8>)],
        det_base_seed: u64,
        cfg: EndgameConfig,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        let slots: Vec<GameSlot> = games
            .par_iter()
            .enumerate()
            .map(|(gi, &(seed, endgame_seat))| {
                let mut state = engine::new_game(seed, data, use_py_rng);
                let opts = advance_forced(&mut state, data);
                let slot_state = if state.over || opts.is_empty() {
                    SlotState::Finished
                } else {
                    SlotState::NeedRootPolicy { opts }
                };
                GameSlot {
                    seed,
                    endgame_seat,
                    state,
                    det_rng: GameRng::fast(
                        det_base_seed
                            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ ((gi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    ),
                    decisions: 0,
                    endgame_calls: 0,
                    overrides: 0,
                    slot_state,
                }
            })
            .collect();
        Self {
            cfg,
            challenger_v18_housing: false,
            challenger_gumbel_cfg: None,
            endgame_v18_housing: false,
            endgame_midgame_gumbel_cfg: None,
            slots,
            pending_kind: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.slot_state, SlotState::Finished))
    }

    /// Submit `(logits, values)` for a `PolicyAndValue` challenger Gumbel batch and step trees!
    pub fn submit_gumbel_results(&mut self, logits: &[f32], values: &[f32], data: &GameData) {
        let kind = self
            .pending_kind
            .take()
            .expect("submit_gumbel_results called without pending batch");
        assert_eq!(kind, BatchKind::PolicyAndValue);
        let targets = std::mem::take(&mut self.pending_targets);
        let counts = std::mem::take(&mut self.pending_counts);
        assert_eq!(values.len(), targets.len());

        let mut offset = 0usize;
        for ((&t, &cnt), &val) in targets.iter().zip(counts.iter()).zip(values.iter()) {
            let PendingTarget::ChallengerGumbel { slot, world } = t else {
                unreachable!()
            };
            let sl_logits = &logits[offset..offset + cnt];
            offset += cnt;
            let s = &mut self.slots[slot];
            let finished_chosen = {
                let SlotState::InChallengerGumbel { ref mut search, .. } = s.slot_state else {
                    unreachable!()
                };
                search.apply_eval_world(world, sl_logits, val, data);
                if search.is_done() {
                    Some(
                        search
                            .take_result()
                            .expect("done without result")
                            .chosen_idx,
                    )
                } else {
                    None
                }
            };
            if let Some(chosen_idx) = finished_chosen {
                let SlotState::InChallengerGumbel { opts, .. } =
                    std::mem::replace(&mut s.slot_state, SlotState::Finished)
                else {
                    unreachable!()
                };
                engine::step_trusted(&mut s.state, &opts[chosen_idx], data);
                s.decisions += 1;
                let next_opts = advance_forced(&mut s.state, data);
                s.slot_state = if s.state.over || next_opts.is_empty() {
                    SlotState::Finished
                } else {
                    SlotState::NeedRootPolicy { opts: next_opts }
                };
            }
        }
        debug_assert_eq!(offset, logits.len());
    }

    pub fn results(&self) -> Vec<MatchGameResult> {
        self.slots
            .iter()
            .map(|s| MatchGameResult {
                seed: s.seed,
                endgame_seat: s.endgame_seat,
                scores: s.state.scores_2p().unwrap_or([0, 0]),
                winners: if s.state.over {
                    engine::winners(&s.state).to_vec()
                } else {
                    Vec::new()
                },
                decisions: s.decisions,
                endgame_calls: s.endgame_calls,
                overrides: s.overrides,
            })
            .collect()
    }

    /// Collect the next batch of neural evaluations needed by active games.
    /// Returns `None` once all games have finished.
    pub fn next_batch(&mut self, data: &GameData) -> Option<(BatchKind, EncodedBatch)> {
        assert!(
            self.pending_kind.is_none(),
            "must call submit_results before next_batch"
        );
        // Advance any purely-CPU transitions inside active endgame slots (e.g. terminal leaves, 1-state prune)
        loop {
            let mut progressed = false;
            for slot in &mut self.slots {
                let mut completed = false;
                if let SlotState::InEndgame(ref mut eg) = slot.slot_state {
                    if advance_endgame_cpu(eg, &self.cfg, data) {
                        progressed = true;
                        // Check if endgame search completed!
                        if eg.phase == SearchPhase::FinalLeafVal
                            && eg.branches.iter().all(|b| b.leaf_score.is_some())
                        {
                            completed = true;
                        }
                    }
                }
                if completed {
                    finish_endgame_slot(slot, &self.cfg, data);
                }
            }
            if !progressed {
                break;
            }
        }

        // Count pending policy vs value requests across all slots
        let mut pol_targets = Vec::new();
        let mut val_targets = Vec::new();

        for (si, slot) in self.slots.iter().enumerate() {
            match &slot.slot_state {
                SlotState::Finished => {}
                SlotState::NeedRootPolicy { .. } => {
                    pol_targets.push(PendingTarget::RootPolicy { slot: si });
                }
                SlotState::InChallengerGumbel { .. } => {}
                SlotState::InEndgame(eg) => match eg.phase {
                    SearchPhase::BeamPolicy => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.beam_done {
                                for k in 0..br.beam.len() {
                                    pol_targets.push(PendingTarget::BeamPolicy {
                                        slot: si,
                                        br: bi,
                                        b_idx: k,
                                    });
                                }
                            }
                        }
                    }
                    SearchPhase::BeamPruneVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.beam_done && br.next_states.len() > self.cfg.beam_width {
                                for (k, st) in br.next_states.iter().enumerate() {
                                    if !st.over && !st.stack.is_empty() {
                                        val_targets.push(PendingTarget::BeamPruneVal {
                                            slot: si,
                                            br: bi,
                                            n_idx: k,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    SearchPhase::BeamFinishVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if br.final_world.is_none() && br.finished.len() > 1 {
                                for (k, st) in br.finished.iter().enumerate() {
                                    if !st.over && !st.stack.is_empty() {
                                        val_targets.push(PendingTarget::BeamFinishVal {
                                            slot: si,
                                            br: bi,
                                            f_idx: k,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    SearchPhase::RolloutPolicy => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.rollout_done {
                                pol_targets.push(PendingTarget::RolloutPolicy { slot: si, br: bi });
                            }
                        }
                    }
                    SearchPhase::FinalLeafVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if br.leaf_score.is_none() {
                                if let Some(ref st) = br.final_world {
                                    if !st.over && !st.stack.is_empty() {
                                        val_targets
                                            .push(PendingTarget::FinalLeafVal { slot: si, br: bi });
                                    }
                                }
                            }
                        }
                    }
                },
            }
        }

        if pol_targets.is_empty() && val_targets.is_empty() {
            return None;
        }

        // Prioritize whichever queue is larger (keeps GPU saturated!)
        let (kind, targets) = if val_targets.len() >= pol_targets.len() && !val_targets.is_empty() {
            (BatchKind::ValueOnly, val_targets)
        } else {
            (BatchKind::Policy, pol_targets)
        };

        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(targets.len());
        let mut counts: Vec<usize> = Vec::with_capacity(targets.len());

        for &t in &targets {
            match t {
                PendingTarget::RootPolicy { slot } => {
                    let s = &self.slots[slot];
                    let SlotState::NeedRootPolicy { ref opts } = s.slot_state else {
                        unreachable!()
                    };
                    items.push((&s.state, opts.as_slice()));
                    counts.push(opts.len());
                }
                PendingTarget::ChallengerGumbel { slot, world } => {
                    let SlotState::InChallengerGumbel { ref search, .. } =
                        self.slots[slot].slot_state
                    else {
                        unreachable!()
                    };
                    let (_, st, opts) = search
                        .pending_evals()
                        .into_iter()
                        .find(|(wi, _, _)| *wi == world)
                        .expect("challenger gumbel world pending");
                    items.push((st, opts));
                    counts.push(opts.len());
                }
                PendingTarget::BeamPolicy { slot, br, b_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    let b = &eg.branches[br];
                    items.push((&b.beam[b_idx], b.beam_opts[b_idx].as_slice()));
                    counts.push(b.beam_opts[b_idx].len());
                }
                PendingTarget::BeamPruneVal { slot, br, n_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((&eg.branches[br].next_states[n_idx], &empty_opts));
                    counts.push(0);
                }
                PendingTarget::BeamFinishVal { slot, br, f_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((&eg.branches[br].finished[f_idx], &empty_opts));
                    counts.push(0);
                }
                PendingTarget::RolloutPolicy { slot, br } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    let b = &eg.branches[br];
                    items.push((b.final_world.as_ref().unwrap(), b.rollout_opts.as_slice()));
                    counts.push(b.rollout_opts.len());
                }
                PendingTarget::FinalLeafVal { slot, br } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((eg.branches[br].final_world.as_ref().unwrap(), &empty_opts));
                    counts.push(0);
                }
            }
        }

        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: kind == BatchKind::ValueOnly && self.cfg.use_privileged_leaf_value,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: false,
            euclid_rel_seat: false,
        };
        let batch = encode_batch(&items, enc_cfg, data);
        self.pending_kind = Some(kind);
        self.pending_targets = targets;
        self.pending_counts = counts;
        Some((kind, batch))
    }

    /// Dual-model batch dispatcher: `model_id=0` evaluates the challenger (non-endgame seat),
    /// while `model_id=1` evaluates the EndgameBot seat and all its internal beam/rollout/leaf evals.
    pub fn next_batch_dual(&mut self, data: &GameData) -> Option<(u8, BatchKind, EncodedBatch)> {
        assert!(
            self.pending_kind.is_none(),
            "must call submit_results before next_batch_dual"
        );
        loop {
            let mut progressed = false;
            for slot in &mut self.slots {
                let mut completed = false;
                if let SlotState::InEndgame(ref mut eg) = slot.slot_state {
                    if advance_endgame_cpu(eg, &self.cfg, data) {
                        progressed = true;
                        if eg.phase == SearchPhase::FinalLeafVal
                            && eg.branches.iter().all(|b| b.leaf_score.is_some())
                        {
                            completed = true;
                        }
                    }
                }
                if completed {
                    finish_endgame_slot(slot, &self.cfg, data);
                }
            }
            if !progressed {
                break;
            }
        }

        if self.challenger_gumbel_cfg.is_some() || self.endgame_midgame_gumbel_cfg.is_some() {
            for slot in &mut self.slots {
                if let SlotState::NeedRootPolicy { .. } = slot.slot_state {
                    let actor = engine::to_move(&slot.state);
                    let is_eg_seat = slot.endgame_seat == Some(actor);
                    let chosen_cfg = if is_eg_seat {
                        if !is_endgame(&slot.state, self.cfg.vp_thresh) {
                            self.endgame_midgame_gumbel_cfg.map(|c| (1u8, c))
                        } else {
                            None
                        }
                    } else {
                        self.challenger_gumbel_cfg.map(|c| (0u8, c))
                    };
                    if let Some((mid, gcfg)) = chosen_cfg {
                        let SlotState::NeedRootPolicy { opts } =
                            std::mem::replace(&mut slot.slot_state, SlotState::Finished)
                        else {
                            unreachable!()
                        };
                        let search = GumbelSearch::start(
                            &slot.state,
                            opts.clone(),
                            gcfg,
                            &mut slot.det_rng,
                            data,
                        );
                        slot.slot_state = SlotState::InChallengerGumbel {
                            model_id: mid,
                            opts,
                            search: Box::new(search),
                        };
                    }
                }
            }
        }

        let mut m0_pol = Vec::new();
        let mut m0_gumbel = Vec::new();
        let mut m1_pol = Vec::new();
        let mut m1_val = Vec::new();
        let mut m1_gumbel = Vec::new();

        for (si, slot) in self.slots.iter().enumerate() {
            match &slot.slot_state {
                SlotState::Finished => {}
                SlotState::NeedRootPolicy { .. } => {
                    let actor = engine::to_move(&slot.state);
                    if slot.endgame_seat == Some(actor) {
                        m1_pol.push(PendingTarget::RootPolicy { slot: si });
                    } else {
                        m0_pol.push(PendingTarget::RootPolicy { slot: si });
                    }
                }
                SlotState::InChallengerGumbel {
                    model_id, search, ..
                } => {
                    let pe = search.pending_evals();
                    let q = if *model_id == 0 {
                        &mut m0_gumbel
                    } else {
                        &mut m1_gumbel
                    };
                    if q.is_empty() || q.len() + pe.len() <= 256 {
                        for (wi, _, _) in pe {
                            q.push(PendingTarget::ChallengerGumbel {
                                slot: si,
                                world: wi,
                            });
                        }
                    }
                }
                SlotState::InEndgame(eg) => match eg.phase {
                    SearchPhase::BeamPolicy => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.beam_done {
                                for k in 0..br.beam.len() {
                                    m1_pol.push(PendingTarget::BeamPolicy {
                                        slot: si,
                                        br: bi,
                                        b_idx: k,
                                    });
                                }
                            }
                        }
                    }
                    SearchPhase::BeamPruneVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.beam_done && br.next_states.len() > self.cfg.beam_width {
                                for (k, st) in br.next_states.iter().enumerate() {
                                    if !st.over && !st.stack.is_empty() {
                                        m1_val.push(PendingTarget::BeamPruneVal {
                                            slot: si,
                                            br: bi,
                                            n_idx: k,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    SearchPhase::BeamFinishVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if br.final_world.is_none() && br.finished.len() > 1 {
                                for (k, st) in br.finished.iter().enumerate() {
                                    if !st.over && !st.stack.is_empty() {
                                        m1_val.push(PendingTarget::BeamFinishVal {
                                            slot: si,
                                            br: bi,
                                            f_idx: k,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    SearchPhase::RolloutPolicy => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if !br.rollout_done {
                                m1_pol.push(PendingTarget::RolloutPolicy { slot: si, br: bi });
                            }
                        }
                    }
                    SearchPhase::FinalLeafVal => {
                        for (bi, br) in eg.branches.iter().enumerate() {
                            if br.leaf_score.is_none() {
                                if let Some(ref st) = br.final_world {
                                    if !st.over && !st.stack.is_empty() {
                                        m1_val
                                            .push(PendingTarget::FinalLeafVal { slot: si, br: bi });
                                    }
                                }
                            }
                        }
                    }
                },
            }
        }

        if m0_pol.is_empty()
            && m0_gumbel.is_empty()
            && m1_pol.is_empty()
            && m1_val.is_empty()
            && m1_gumbel.is_empty()
        {
            return None;
        }
        let m0_len = m0_gumbel.len().max(m0_pol.len());
        let m1_eg_len = m1_val.len().max(m1_pol.len());
        let (model_id, kind, targets) =
            if m1_gumbel.len() >= m1_eg_len && m1_gumbel.len() >= m0_len && !m1_gumbel.is_empty() {
                (1u8, BatchKind::PolicyAndValue, m1_gumbel)
            } else if m1_val.len() >= m1_pol.len() && m1_val.len() >= m0_len && !m1_val.is_empty() {
                (1u8, BatchKind::ValueOnly, m1_val)
            } else if m1_pol.len() >= m0_len && !m1_pol.is_empty() {
                (1u8, BatchKind::Policy, m1_pol)
            } else if !m0_gumbel.is_empty() {
                (0u8, BatchKind::PolicyAndValue, m0_gumbel)
            } else {
                (0u8, BatchKind::Policy, m0_pol)
            };

        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(targets.len());
        let mut counts: Vec<usize> = Vec::with_capacity(targets.len());
        for &t in &targets {
            match t {
                PendingTarget::RootPolicy { slot } => {
                    let s = &self.slots[slot];
                    let SlotState::NeedRootPolicy { ref opts } = s.slot_state else {
                        unreachable!()
                    };
                    items.push((&s.state, opts.as_slice()));
                    counts.push(opts.len());
                }
                PendingTarget::ChallengerGumbel { slot, world } => {
                    let SlotState::InChallengerGumbel { ref search, .. } =
                        self.slots[slot].slot_state
                    else {
                        unreachable!()
                    };
                    let (_, st, opts) = search
                        .pending_evals()
                        .into_iter()
                        .find(|(wi, _, _)| *wi == world)
                        .expect("challenger gumbel world pending");
                    items.push((st, opts));
                    counts.push(opts.len());
                }
                PendingTarget::BeamPolicy { slot, br, b_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    let b = &eg.branches[br];
                    items.push((&b.beam[b_idx], b.beam_opts[b_idx].as_slice()));
                    counts.push(b.beam_opts[b_idx].len());
                }
                PendingTarget::BeamPruneVal { slot, br, n_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((&eg.branches[br].next_states[n_idx], &empty_opts));
                    counts.push(0);
                }
                PendingTarget::BeamFinishVal { slot, br, f_idx } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((&eg.branches[br].finished[f_idx], &empty_opts));
                    counts.push(0);
                }
                PendingTarget::RolloutPolicy { slot, br } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    let b = &eg.branches[br];
                    items.push((b.final_world.as_ref().unwrap(), b.rollout_opts.as_slice()));
                    counts.push(b.rollout_opts.len());
                }
                PendingTarget::FinalLeafVal { slot, br } => {
                    let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                        unreachable!()
                    };
                    items.push((eg.branches[br].final_world.as_ref().unwrap(), &empty_opts));
                    counts.push(0);
                }
            }
        }
        let g_priv = if model_id == 0 {
            self.challenger_gumbel_cfg
                .is_some_and(|gc| gc.use_privileged_value)
        } else {
            self.endgame_midgame_gumbel_cfg
                .is_some_and(|gc| gc.use_privileged_value)
        };
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: (kind == BatchKind::ValueOnly && self.cfg.use_privileged_leaf_value)
                || (kind == BatchKind::PolicyAndValue && g_priv),
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: if model_id == 0 {
                self.challenger_v18_housing
            } else {
                self.endgame_v18_housing
            },
            euclid_rel_seat: false,
        };
        let batch = encode_batch(&items, enc_cfg, data);
        self.pending_kind = Some(kind);
        self.pending_targets = targets;
        self.pending_counts = counts;
        Some((model_id, kind, batch))
    }

    /// Submit NN outputs (`logits` for `Policy` batch, `values` for `ValueOnly` batch) and advance!
    pub fn submit_results(&mut self, output: &[f32], data: &GameData) {
        let kind = self
            .pending_kind
            .take()
            .expect("submit_results called without pending batch");
        let targets = std::mem::take(&mut self.pending_targets);
        let counts = std::mem::take(&mut self.pending_counts);

        match kind {
            BatchKind::Policy => {
                // Pre-slice logits per target
                let mut offset = 0usize;
                // Group BeamPolicy updates so we mutate cleanly
                let mut beam_expansions: Vec<(usize, usize, Vec<GameState>)> = Vec::new();
                let mut cur_beam_key: Option<(usize, usize)> = None;
                let mut cur_beam_next: Vec<GameState> = Vec::new();
                let mut touched_beam_slots: Vec<usize> = Vec::new();
                let mut touched_rollout_slots: Vec<usize> = Vec::new();

                for (&t, &cnt) in targets.iter().zip(counts.iter()) {
                    let sl_logits = &output[offset..offset + cnt];
                    offset += cnt;
                    match t {
                        PendingTarget::RootPolicy { slot } => {
                            let probs = softmax(sl_logits);
                            handle_root_policy(&mut self.slots[slot], probs, &self.cfg, data);
                        }
                        PendingTarget::BeamPolicy { slot, br, b_idx } => {
                            if cur_beam_key != Some((slot, br)) {
                                if let Some((ps, pb)) = cur_beam_key.replace((slot, br)) {
                                    beam_expansions.push((
                                        ps,
                                        pb,
                                        std::mem::take(&mut cur_beam_next),
                                    ));
                                }
                            }
                            let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                                unreachable!()
                            };
                            let branch = &eg.branches[br];
                            let s = &branch.beam[b_idx];
                            let opts = &branch.beam_opts[b_idx];
                            let mut ranked: Vec<usize> = (0..opts.len()).collect();
                            ranked.sort_by(|&a, &b| {
                                sl_logits[b]
                                    .total_cmp(&sl_logits[a])
                                    .then_with(|| a.cmp(&b))
                            });
                            ranked.truncate(self.cfg.beam_width.min(opts.len()));
                            for &idx in &ranked {
                                let mut ns = s.clone();
                                engine::step_trusted(&mut ns, &opts[idx], data);
                                advance_forced(&mut ns, data);
                                cur_beam_next.push(ns);
                            }
                            if !touched_beam_slots.contains(&slot) {
                                touched_beam_slots.push(slot);
                            }
                        }
                        PendingTarget::RolloutPolicy { slot, br } => {
                            let best = (0..cnt)
                                .max_by(|&a, &b| {
                                    sl_logits[a]
                                        .total_cmp(&sl_logits[b])
                                        .then_with(|| b.cmp(&a))
                                })
                                .unwrap_or(0);
                            let SlotState::InEndgame(ref mut eg) = self.slots[slot].slot_state
                            else {
                                unreachable!()
                            };
                            let branch = &mut eg.branches[br];
                            let chosen = branch.rollout_opts[best].clone();
                            let w = branch.final_world.as_mut().unwrap();
                            engine::step_trusted(w, &chosen, data);
                            advance_forced(w, data);
                            if !touched_rollout_slots.contains(&slot) {
                                touched_rollout_slots.push(slot);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                if let Some((ps, pb)) = cur_beam_key {
                    beam_expansions.push((ps, pb, cur_beam_next));
                }
                for (si, bi, next_states) in beam_expansions {
                    let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state else {
                        unreachable!()
                    };
                    let br = &mut eg.branches[bi];
                    br.beam.clear();
                    br.beam_opts.clear();
                    br.next_states = next_states;
                    br.substep += 1;
                }
                for si in touched_beam_slots {
                    if let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state {
                        eg.phase = SearchPhase::BeamPruneVal;
                    }
                }
                for si in touched_rollout_slots {
                    if let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state {
                        eg.rollout_step += 1;
                    }
                }
            }
            BatchKind::PolicyAndValue => {
                panic!("PolicyAndValue batch must call submit_gumbel_results(logits, values)")
            }
            BatchKind::ValueOnly => {
                // Map returned net values into per-slot/branch score tables
                // Group by (slot, br)
                type BranchScores = Vec<(usize, usize, Vec<(usize, f32)>)>;
                let mut prune_scores: BranchScores = Vec::new();
                let mut finish_scores: BranchScores = Vec::new();
                let mut leaf_slots_touched: Vec<usize> = Vec::new();

                for (&t, &raw_val) in targets.iter().zip(output.iter()) {
                    match t {
                        PendingTarget::BeamPruneVal { slot, br, n_idx } => {
                            let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                                unreachable!()
                            };
                            let st = &eg.branches[br].next_states[n_idx];
                            let cur_p = engine::to_move(st);
                            let nv = if cur_p == eg.actor { raw_val } else { -raw_val };
                            let sc = exact_leaf_value(st, eg.actor, Some(nv), data);
                            if prune_scores
                                .last()
                                .is_some_and(|x| x.0 == slot && x.1 == br)
                            {
                                prune_scores.last_mut().unwrap().2.push((n_idx, sc));
                            } else {
                                prune_scores.push((slot, br, vec![(n_idx, sc)]));
                            }
                        }
                        PendingTarget::BeamFinishVal { slot, br, f_idx } => {
                            let SlotState::InEndgame(ref eg) = self.slots[slot].slot_state else {
                                unreachable!()
                            };
                            let st = &eg.branches[br].finished[f_idx];
                            let cur_p = engine::to_move(st);
                            let nv = if cur_p == eg.actor { raw_val } else { -raw_val };
                            let sc = exact_leaf_value(st, eg.actor, Some(nv), data);
                            if finish_scores
                                .last()
                                .is_some_and(|x| x.0 == slot && x.1 == br)
                            {
                                finish_scores.last_mut().unwrap().2.push((f_idx, sc));
                            } else {
                                finish_scores.push((slot, br, vec![(f_idx, sc)]));
                            }
                        }
                        PendingTarget::FinalLeafVal { slot, br } => {
                            let SlotState::InEndgame(ref mut eg) = self.slots[slot].slot_state
                            else {
                                unreachable!()
                            };
                            let st = eg.branches[br].final_world.as_ref().unwrap();
                            let cur_p = engine::to_move(st);
                            let nv = if cur_p == eg.actor { raw_val } else { -raw_val };
                            eg.branches[br].leaf_score =
                                Some(exact_leaf_value(st, eg.actor, Some(nv), data));
                            if !leaf_slots_touched.contains(&slot) {
                                leaf_slots_touched.push(slot);
                            }
                        }
                        _ => unreachable!(),
                    }
                }

                // Apply BeamPruneVal rankings
                let mut prune_slots_touched = Vec::new();
                for (si, bi, mut scored) in prune_scores {
                    let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state else {
                        unreachable!()
                    };
                    let br = &mut eg.branches[bi];
                    // Add any terminal states from `next_states` that weren't sent to NN
                    for (idx, st) in br.next_states.iter().enumerate() {
                        if st.over || st.stack.is_empty() {
                            scored.push((idx, exact_leaf_value(st, eg.actor, None, data)));
                        }
                    }
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    scored.truncate(self.cfg.beam_width);
                    let mut all = std::mem::take(&mut br.next_states);
                    let mut chosen_idx: Vec<usize> = scored.into_iter().map(|(i, _)| i).collect();
                    chosen_idx.sort_unstable();
                    let mut kept = Vec::with_capacity(chosen_idx.len());
                    for (i, st) in all.drain(..).enumerate() {
                        if chosen_idx.binary_search(&i).is_ok() {
                            kept.push(st);
                        }
                    }
                    br.beam = kept;
                    if !prune_slots_touched.contains(&si) {
                        prune_slots_touched.push(si);
                    }
                }
                for si in prune_slots_touched {
                    if let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state {
                        eg.phase = SearchPhase::BeamPolicy;
                    }
                }

                // Apply BeamFinishVal rankings
                let mut finish_slots_touched = Vec::new();
                for (si, bi, mut scored) in finish_scores {
                    let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state else {
                        unreachable!()
                    };
                    let br = &mut eg.branches[bi];
                    for (idx, st) in br.finished.iter().enumerate() {
                        if st.over || st.stack.is_empty() {
                            scored.push((idx, exact_leaf_value(st, eg.actor, None, data)));
                        }
                    }
                    let best_idx = scored
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                        .map(|&(i, _)| i)
                        .unwrap_or(0);
                    let chosen = br.finished.swap_remove(best_idx);
                    br.finished.clear();
                    br.final_world = Some(chosen);
                    if !finish_slots_touched.contains(&si) {
                        finish_slots_touched.push(si);
                    }
                }
                for si in finish_slots_touched {
                    if let SlotState::InEndgame(ref mut eg) = self.slots[si].slot_state {
                        if eg.branches.iter().all(|b| b.final_world.is_some()) {
                            eg.phase = SearchPhase::RolloutPolicy;
                        }
                    }
                }

                // Check if any FinalLeafVal slots finished completely
                for si in leaf_slots_touched {
                    let done = matches!(
                        &self.slots[si].slot_state,
                        SlotState::InEndgame(eg) if eg.branches.iter().all(|b| b.leaf_score.is_some())
                    );
                    if done {
                        finish_endgame_slot(&mut self.slots[si], &self.cfg, data);
                    }
                }
            }
        }
    }
}

fn handle_root_policy(slot: &mut GameSlot, probs: Vec<f32>, cfg: &EndgameConfig, data: &GameData) {
    let SlotState::NeedRootPolicy { opts } =
        std::mem::replace(&mut slot.slot_state, SlotState::Finished)
    else {
        unreachable!()
    };
    let actor = engine::to_move(&slot.state);
    let use_eg = slot.endgame_seat == Some(actor) && is_endgame(&slot.state, cfg.vp_thresh);
    if use_eg {
        let (mut cands, mode) = select_endgame_candidates(&slot.state, &opts, &probs);
        if mode != "fast" && cands.len() > 1 {
            cands.truncate(cfg.max_cands.min(cands.len()));
            slot.endgame_calls += 1;
            let root_turns = total_turns(&slot.state);
            let target_turns = root_turns + cfg.max_turn_depth;
            let mut branches = Vec::with_capacity(cfg.dets * cands.len());
            for _d in 0..cfg.dets {
                // Strict CRN pairing: all candidates share the EXACT same 6-zone determinized base world!
                let base_world =
                    determinize::determinize(&slot.state, actor, &mut slot.det_rng, data);
                for &ci in &cands {
                    let mut w = base_world.clone();
                    engine::step_trusted(&mut w, &opts[ci], data);
                    advance_forced(&mut w, data);
                    let init_turns = total_turns(&w);
                    let is_over = w.over;
                    branches.push(BeamBranch {
                        cand_idx: ci,
                        init_turns,
                        beam: if is_over { Vec::new() } else { vec![w.clone()] },
                        beam_opts: Vec::new(),
                        finished: if is_over { vec![w] } else { Vec::new() },
                        next_states: Vec::new(),
                        substep: 0,
                        beam_done: is_over,
                        final_world: None,
                        rollout_opts: Vec::new(),
                        rollout_done: is_over,
                        leaf_score: None,
                    });
                }
            }
            slot.slot_state = SlotState::InEndgame(Box::new(ActiveEndgame {
                actor,
                root_opts: opts,
                root_probs: probs,
                cands,
                target_turns,
                phase: SearchPhase::BeamPolicy,
                rollout_step: 0,
                branches,
            }));
            return;
        }
    }

    // Greedy move
    let best = (0..probs.len())
        .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
        .unwrap_or(0);
    engine::step_trusted(&mut slot.state, &opts[best], data);
    slot.decisions += 1;
    let next_opts = advance_forced(&mut slot.state, data);
    slot.slot_state = if slot.state.over || next_opts.is_empty() {
        SlotState::Finished
    } else {
        SlotState::NeedRootPolicy { opts: next_opts }
    };
}

/// Pure-CPU phase transitions inside an active endgame search; returns true if state changed.
fn advance_endgame_cpu(eg: &mut ActiveEndgame, cfg: &EndgameConfig, data: &GameData) -> bool {
    let mut changed = false;
    match eg.phase {
        SearchPhase::BeamPolicy => {
            let mut any_active = false;
            for br in &mut eg.branches {
                if br.beam_done {
                    continue;
                }
                if br.substep >= cfg.max_substeps || br.beam.is_empty() {
                    br.finished.append(&mut br.beam);
                    br.beam_opts.clear();
                    br.beam_done = true;
                    changed = true;
                    continue;
                }
                let mut active_s = Vec::new();
                let mut active_o = Vec::new();
                for mut s in br.beam.drain(..) {
                    let opts = advance_forced(&mut s, data);
                    if s.over
                        || s.stack.is_empty()
                        || engine::to_move(&s) != eg.actor
                        || total_turns(&s) > br.init_turns
                    {
                        br.finished.push(s);
                        changed = true;
                    } else {
                        active_s.push(s);
                        active_o.push(opts);
                    }
                }
                if active_s.is_empty() {
                    br.beam_done = true;
                    changed = true;
                } else {
                    br.beam = active_s;
                    br.beam_opts = active_o;
                    any_active = true;
                }
            }
            if !any_active {
                eg.phase = SearchPhase::BeamFinishVal;
                changed = true;
            }
        }
        SearchPhase::BeamPruneVal => {
            // Branches with `next_states.len() <= beam_width` OR all-terminal next_states can prune on CPU!
            let mut needs_nn = false;
            for br in &mut eg.branches {
                if br.beam_done || br.next_states.is_empty() {
                    continue;
                }
                if br.next_states.len() <= cfg.beam_width {
                    br.beam = std::mem::take(&mut br.next_states);
                    changed = true;
                } else if br
                    .next_states
                    .iter()
                    .all(|st| st.over || st.stack.is_empty())
                {
                    let mut scored: Vec<(usize, f32)> = br
                        .next_states
                        .iter()
                        .enumerate()
                        .map(|(i, st)| (i, exact_leaf_value(st, eg.actor, None, data)))
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    scored.truncate(cfg.beam_width);
                    let mut all = std::mem::take(&mut br.next_states);
                    let mut idxs: Vec<usize> = scored.into_iter().map(|(i, _)| i).collect();
                    idxs.sort_unstable();
                    br.beam = all
                        .drain(..)
                        .enumerate()
                        .filter(|(i, _)| idxs.binary_search(i).is_ok())
                        .map(|(_, s)| s)
                        .collect();
                    changed = true;
                } else {
                    needs_nn = true;
                }
            }
            if !needs_nn {
                eg.phase = SearchPhase::BeamPolicy;
                changed = true;
            }
        }
        SearchPhase::BeamFinishVal => {
            let mut needs_nn = false;
            for br in &mut eg.branches {
                if br.final_world.is_some() {
                    continue;
                }
                if br.finished.len() == 1 {
                    br.final_world = br.finished.pop();
                    changed = true;
                } else if br.finished.iter().all(|st| st.over || st.stack.is_empty()) {
                    let best = (0..br.finished.len())
                        .max_by(|&a, &b| {
                            let va = exact_leaf_value(&br.finished[a], eg.actor, None, data);
                            let vb = exact_leaf_value(&br.finished[b], eg.actor, None, data);
                            va.total_cmp(&vb).then_with(|| b.cmp(&a))
                        })
                        .unwrap_or(0);
                    let w = br.finished.swap_remove(best);
                    br.finished.clear();
                    br.final_world = Some(w);
                    changed = true;
                } else {
                    needs_nn = true;
                }
            }
            if !needs_nn {
                eg.phase = SearchPhase::RolloutPolicy;
                changed = true;
            }
        }
        SearchPhase::RolloutPolicy => {
            let mut any_active = false;
            for br in &mut eg.branches {
                if br.rollout_done {
                    continue;
                }
                if eg.rollout_step >= cfg.max_rollout_steps {
                    br.rollout_done = true;
                    changed = true;
                    continue;
                }
                let w = br.final_world.as_mut().unwrap();
                let opts = advance_forced(w, data);
                if w.over
                    || w.stack.is_empty()
                    || opts.is_empty()
                    || (total_turns(w) >= eg.target_turns
                        && matches!(w.stack.last(), Some(Frame::Turn { .. })))
                {
                    br.rollout_opts.clear();
                    br.rollout_done = true;
                    changed = true;
                } else {
                    br.rollout_opts = opts;
                    any_active = true;
                }
            }
            if !any_active {
                eg.phase = SearchPhase::FinalLeafVal;
                changed = true;
            }
        }
        SearchPhase::FinalLeafVal => {
            for br in &mut eg.branches {
                if br.leaf_score.is_some() {
                    continue;
                }
                let w = br.final_world.as_mut().unwrap();
                advance_forced(w, data);
                if w.over || w.stack.is_empty() {
                    br.leaf_score = Some(exact_leaf_value(w, eg.actor, None, data));
                    changed = true;
                }
            }
        }
    }
    changed
}

fn finish_endgame_slot(slot: &mut GameSlot, cfg: &EndgameConfig, data: &GameData) {
    let SlotState::InEndgame(eg) = std::mem::replace(&mut slot.slot_state, SlotState::Finished)
    else {
        unreachable!()
    };
    let n_cands = eg.cands.len();
    let mut sums = vec![0.0f32; n_cands];
    let mut cnts = vec![0u32; n_cands];
    for br in &eg.branches {
        if let Some(sc) = br.leaf_score {
            if let Some(pos) = eg.cands.iter().position(|&c| c == br.cand_idx) {
                sums[pos] += sc;
                cnts[pos] += 1;
            }
        }
    }
    let greedy_ci = (0..eg.root_probs.len())
        .max_by(|&a, &b| {
            eg.root_probs[a]
                .total_cmp(&eg.root_probs[b])
                .then_with(|| b.cmp(&a))
        })
        .unwrap_or(0);
    let best_pos = (0..n_cands)
        .max_by(|&a, &b| {
            let qa = sums[a] / (cnts[a].max(1) as f32)
                + prior_bonus(eg.root_probs[eg.cands[a]], cfg.prior_weight);
            let qb = sums[b] / (cnts[b].max(1) as f32)
                + prior_bonus(eg.root_probs[eg.cands[b]], cfg.prior_weight);
            qa.total_cmp(&qb).then_with(|| b.cmp(&a))
        })
        .unwrap_or(0);
    let best_ci = eg.cands[best_pos];
    if best_ci != greedy_ci {
        slot.overrides += 1;
    }
    engine::step_trusted(&mut slot.state, &eg.root_opts[best_ci], data);
    slot.decisions += 1;
    let next_opts = advance_forced(&mut slot.state, data);
    slot.slot_state = if slot.state.over || next_opts.is_empty() {
        SlotState::Finished
    } else {
        SlotState::NeedRootPolicy { opts: next_opts }
    };
}
