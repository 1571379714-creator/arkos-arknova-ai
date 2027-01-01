//! Arkos-Search v8: CRN Turn-Macro Gumbel-IS-MCTS (`Arkos 2.2`).
//!
//! Mandatory Red-Team Day-1 Invariants (`#11` / `#14`):
//! - **Zero-Leak CRN Foundation**: Strictly uses `determinize::constrained_determinize_v2`
//!   (preserving `RT-74` `AbPick/AbResist` scrub & `RT-72` R3 draft slot-priority), shared CRN
//!   deal seeds (`RT-63`, `A/A == 0.000 VP`), dynamic `PublicHistoryTracker` (`RT-84`), and
//!   Dynamic Score Center `c = +root_vp_lead`.
//! - **CB-2 (Zero Hidden NN Passthrough)**: 0-NN stepping is strictly limited to `n_opts == 1`
//!   and canonical order auto-frames (`MarineReefOrder`, `MarineProjectRewardOrder`,
//!   `MarineAnimalsReputation`). Every NN evaluation is counted honestly in telemetry.
//! - **CB-3 (Distinct Batch Kinds)**: Separates `RootPolicy` (public-only), `JointLeaf`
//!   (`Joint(P+Q+V)` ONLY at newly expanded leaves), `RolloutPolicy` (`PolicyOnly` for `H_roll>0`
//!   rollout steps), and `RolloutLeafValue` (`ValueOnly` at non-terminal `H_roll>0` leaves).
//! - **CB-4 (Exact `hidden_reveal_epoch` Subtree Reuse)**: Intra-turn subtree reuse is gated
//!   strictly on `hidden_reveal_epoch` unchanged + `actor == prev_actor` + `display / my_hand /
//!   my_final` unchanged + matching child state/options across all `K` worlds.
//! - **HR-1 (`H_roll ∈ {0, 2, 4}` Leaf-Rollout Bridge)**: Optional short `PolicyOnly` greedy
//!   rollout at newly expanded leaves before value evaluation (default `0` = pure MCTS).
//! - **Asymmetric `IS-piKL` + Full-`K` CRN Sequential Halving**: Our internal nodes use Danihelka
//!   Eq. 14 visit-matching; opponent internal nodes use `IS-piKL` (`eta_opp ∈ [4.0, 6.0]`);
//!   root uses full-`K` pooled CRN sequential halving (no premature `K=6`) + tight PAC-LUCB.

use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{CardId, MapId, N_PLAYERS};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::GameRng;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v21::{encode_batch_v21_slabs, EncodedBatchV21Slabs};
use arknova_encode::v17::{
    count_present_set_slots, encode_batch_packed_v20_into, EncodeConfig, PackedOptionBuffers,
    PackedStateBuffers,
};
use arknova_encode::vocab as EV;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::buckets::stratified_build_candidates_prior_merged;
use smallvec::SmallVec;

use crate::macro_search::{
    backfill_unified_samples, compute_completed_q_pi_imp, encode_unified_drain_batch_with_v21,
    frame_kind_code, hybrid_rank_outcomes_and_margins, is_opening_frame, is_pcr_opening_or_upgrade,
    is_rollout_auto_trivial, log_softmax_and_probs, macro_break_left, macro_is_endgame,
    macro_total_turns, state_scores_and_tiebreaks, terminal_value_weighted_centered,
    vp_lead_vs_best_opp, BreakIncomeTracker, MacroBatchKind, MacroConfig, MacroGameResult,
    MacroSearch, MacroSeatStats, UnifiedSearchDrainBatch, UnifiedSearchSample,
};

const MAX_V8_DECISIONS: u32 = 4000;

/// Strict CB-3 batch separation so non-leaf steps NEVER waste critic FLOPs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum V8BatchKind {
    /// Public-only policy forward on `true_state` root (0 priv!).
    RootPolicy = 0,
    /// Fused `Joint(P+Q+V)` forward strictly on newly expanded determinized tree leaves.
    JointLeaf = 1,
    /// `PolicyOnly` forward strictly for `H_roll > 0` leaf rollout steps or `MacroSearch` opponent.
    RolloutPolicy = 2,
    /// `ValueOnly` forward strictly at non-terminal `H_roll > 0` leaf endpoints or `MacroSearch` opponent.
    RolloutLeafValue = 3,
}

impl V8BatchKind {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            V8BatchKind::RootPolicy => "root_policy",
            V8BatchKind::JointLeaf => "joint_leaf",
            V8BatchKind::RolloutPolicy => "rollout_policy",
            V8BatchKind::RolloutLeafValue => "rollout_leaf_value",
        }
    }

    #[inline]
    pub fn needs_options(self) -> bool {
        !matches!(self, V8BatchKind::RolloutLeafValue)
    }

    #[inline]
    pub fn needs_privileged(self) -> bool {
        matches!(self, V8BatchKind::JointLeaf | V8BatchKind::RolloutLeafValue)
    }
}

/// Configuration for `Arkos-Search v8` (`CRN Turn-Macro Gumbel-IS-MCTS`).
#[derive(Copy, Clone, Debug)]
pub struct V8Config {
    /// Determinized CRN worlds (midgame / opening / endgame).
    pub num_worlds: usize,
    pub opening_worlds: usize,
    pub endgame_worlds: usize,
    /// Base leaf expansions per world per searched move (modulated by public leverage `L(s)`).
    pub sims_per_world: u32,
    /// Intra-world Virtual Loss parallel leaves (`1` for H2H batched, `2..=4` for online single-move).
    pub virtual_loss_batch: usize,
    pub virtual_loss_penalty: f32,
    /// Action abstraction caps (`build_per_bucket=2`, `max_considered=8`, `SetupKeep 16/70`).
    pub max_considered: usize,
    pub opening_max_cands: usize,
    pub action_draft_expand_all: bool,
    pub build_per_bucket: usize,
    pub min_cand_prob: f32,
    /// CB-2: strictly 0-NN deterministic stepping ONLY for `n_opts == 1` & canonical order frames.
    pub skip_trivial_frames: bool,
    /// Conservative root skip thresholds (`v4.3` verified; never aggressive `0.85/0.90`).
    pub skip_p1_thresh: f32,
    pub turn_skip_p1_thresh: f32,
    pub endgame_skip_p1_thresh: f32,
    pub opening_skip_p1_thresh: f32,
    /// Root Gumbel noise (OFF for eval Axis A/B/C1; ON for Role A1 training self-play).
    pub add_gumbel_noise: bool,
    pub gumbel_scale: f32,
    /// Full-`K` CRN Sequential Halving minimum visits/world per phase before any elimination.
    pub min_visits_per_phase: u32,
    /// Tight PAC-LUCB early stop (`race_eps=0.020, race_t_stop=2.5`; disabled if `race_t_stop <= 0`).
    pub race_eps: f32,
    pub race_t_stop: f32,
    pub race_min_visits_per_world: u32,
    /// Internal selection: our Danihelka Eq. 14 (`c_visit, c_scale_me`) + opp `IS-piKL` (`opp_pikl_eta`).
    pub c_visit: f32,
    pub c_scale_me: f32,
    pub q_rescale_floor: f32,
    pub opp_pikl_eta: f32,
    /// Optional residual `A_Q(s,a)` warm-start for unvisited edges (`default false`).
    pub use_aq_prior: bool,
    pub aq_clip: f32,
    /// Endgame & Dynamic Score Center alignment.
    pub endgame_vp_thresh: i32,
    pub dynamic_score_center: bool,
    pub score_center_scale: f32,
    pub term_mgn_w: f32,
    /// Public-state leverage dynamic compute multiplier `L(s)` (0-bit private leak).
    pub use_leverage_budget: bool,
    /// HR-1: optional short PolicyOnly greedy rollout at newly expanded leaves (`0` = pure MCTS; `2` or `4`).
    pub h_roll_turns: i32,
    /// If `> 0`, only apply `h_roll_turns` when `root_turns <= h_roll_early_only_turn` and `end_by.is_none()`.
    pub h_roll_early_only_turn: i32,
    pub h_roll_max_steps: usize,
    /// CB-4: strict `hidden_reveal_epoch` intra-turn subtree reuse.
    pub enable_subtree_reuse: bool,
    /// Wall-clock hard budget per move in ms (`0` = unlimited; Axis B GPU `4500`, 6c CPU `5500`).
    pub time_budget_ms: u32,
    /// Encoder & Completed-Q target params.
    pub enc_v20: bool,
    pub enc_v21: bool,
    pub collect_history: bool,
    pub v18_housing: bool,
    pub max_seats: usize,
    pub beta_imp: f32,
    pub se_floor: f32,
}

impl Default for V8Config {
    fn default() -> Self {
        Self {
            num_worlds: 16,
            opening_worlds: 24,
            endgame_worlds: 24,
            sims_per_world: 240,
            virtual_loss_batch: 1,
            virtual_loss_penalty: 1.0,
            max_considered: 8,
            opening_max_cands: 16,
            action_draft_expand_all: true,
            build_per_bucket: 2,
            min_cand_prob: 0.005,
            skip_trivial_frames: true,
            skip_p1_thresh: 0.975,
            turn_skip_p1_thresh: 0.988,
            endgame_skip_p1_thresh: 0.992,
            opening_skip_p1_thresh: 0.995,
            add_gumbel_noise: false,
            gumbel_scale: 1.0,
            min_visits_per_phase: 2,
            race_eps: 0.0,
            race_t_stop: 3.0,
            race_min_visits_per_world: 8,
            c_visit: 25.0,
            c_scale_me: 1.0,
            q_rescale_floor: 0.15,
            opp_pikl_eta: 5.0,
            use_aq_prior: false,
            aq_clip: 0.15,
            endgame_vp_thresh: -18,
            dynamic_score_center: true,
            score_center_scale: 20.0,
            term_mgn_w: 0.15,
            use_leverage_budget: true,
            h_roll_turns: 0,
            h_roll_early_only_turn: 0,
            h_roll_max_steps: 64,
            enable_subtree_reuse: true,
            time_budget_ms: 0,
            enc_v20: false,
            enc_v21: false,
            collect_history: true,
            v18_housing: true,
            max_seats: N_PLAYERS,
            beta_imp: 18.0,
            se_floor: 0.025,
        }
    }
}

impl V8Config {
    /// CB-2 recalibrated Regime-A1 fast-PCR config (`K=4 × 16 = 64` sims, `w_pol = 0` value-only).
    pub fn pcr_a1_fast_from(base: V8Config) -> Self {
        Self {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 6,
            sims_per_world: 16,
            max_considered: 6,
            opening_max_cands: 8,
            add_gumbel_noise: true,
            gumbel_scale: 0.25,
            race_t_stop: 0.0,
            use_leverage_budget: false,
            ..base
        }
    }
}

/// Asymmetric PCR + Unified export configuration for `V8H2HRunner`.
#[derive(Copy, Clone, Debug)]
pub struct V8ExportConfig {
    pub record_unified: bool,
    pub unified_seat_mask: u8,
    pub unified_max_samples: usize,
    pub unified_beta_imp: f32,
    pub unified_se_floor: f32,
    pub pcr_enabled: bool,
    pub pcr_p_full_opening: f32,
    pub pcr_p_full_mid: f32,
    pub pcr_fast_v8_cfg: Option<V8Config>,
}

impl Default for V8ExportConfig {
    fn default() -> Self {
        Self {
            record_unified: false,
            unified_seat_mask: 0b11,
            unified_max_samples: 65536,
            unified_beta_imp: 18.0,
            unified_se_floor: 0.025,
            pcr_enabled: false,
            pcr_p_full_opening: 1.0,
            pcr_p_full_mid: 0.30,
            pcr_fast_v8_cfg: None,
        }
    }
}

#[inline]
fn sample_gumbel(rng: &mut GameRng) -> f32 {
    let r = rng.randrange(1 << 30) as f64;
    let u = ((r + 0.5) / ((1u64 << 30) as f64)).clamp(1e-12, 1.0 - 1e-12);
    (-(-u.ln()).ln()) as f32
}

#[inline]
fn step_v8_with_hist(
    state: &mut GameState,
    opt: &ActionKey,
    hist: &mut PublicHistoryTracker,
    data: &GameData,
) {
    let actor = engine::to_move(state);
    let snap = PublicPreSnap::capture(state, actor);
    engine::step_trusted(state, opt, data);
    hist.record_public_action_snap(actor, &snap, opt, state, data);
}

/// CB-2: Strictly 0-NN stepping for `opts.len() == 1` and canonical trivial order frames ONLY.
fn advance_zero_nn_with_hist(
    state: &mut GameState,
    hist: &mut PublicHistoryTracker,
    skip_trivial: bool,
    data: &GameData,
) -> Vec<ActionKey> {
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.is_empty() {
            return opts;
        }
        if opts.len() == 1
            || (skip_trivial && state.stack.last().is_some_and(is_rollout_auto_trivial))
        {
            step_v8_with_hist(state, &opts[0], hist, data);
            continue;
        }
        return opts;
    }
    Vec::new()
}

/// Public-state leverage multiplier `L(s)` (reads 0 bits of private information).
#[inline]
fn public_leverage_multiplier(state: &GameState, cfg: &V8Config) -> f32 {
    if !cfg.use_leverage_budget {
        return 1.0;
    }
    let top = state.stack.last();
    if matches!(top, Some(Frame::SetupKeep { .. })) {
        return 2.5;
    }
    if matches!(
        top,
        Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. } | Frame::DiscardFinal { .. })
    ) {
        return 1.8;
    }
    if state.end_by.is_some()
        || macro_is_endgame(state, cfg.endgame_vp_thresh)
        || (macro_break_left(state) > 0 && macro_break_left(state) <= 2)
    {
        return 1.6;
    }
    if matches!(top, Some(Frame::ActionDraft { .. })) {
        return 1.5;
    }
    if matches!(top, Some(Frame::ActBuild { .. })) {
        return 1.2;
    }
    if matches!(top, Some(Frame::Turn { .. })) {
        return 1.0;
    }
    0.6
}

/// A single MCTS node inside one determinized world tree.
#[derive(Clone, Debug)]
pub struct V8Node {
    pub state: GameState,
    pub history: PublicHistoryTracker,
    pub actor: u8,
    pub options: Vec<ActionKey>,
    pub log_priors: Vec<f32>,
    pub priors: Vec<f32>,
    /// Optional residual `A_Q(s,a)` prior (`None` unless `use_aq_prior` & supplied by `JointLeaf`).
    pub aq_priors: Option<Vec<f32>>,
    pub raw_value: f32,
    pub visit_counts: Vec<u32>,
    pub value_sums: Vec<f32>,
    pub vl_counts: Vec<u32>,
    pub vl_sums: Vec<f32>,
    pub children: Vec<Option<usize>>,
    pub total_visits: u32,
    pub total_vl: u32,
}

impl V8Node {
    pub fn new(
        state: GameState,
        history: PublicHistoryTracker,
        options: Vec<ActionKey>,
        logits: &[f32],
        raw_value: f32,
        aq_priors: Option<Vec<f32>>,
    ) -> Self {
        let actor = if state.over {
            0
        } else {
            engine::to_move(&state)
        };
        let n = options.len();
        let (log_priors, priors) = if logits.len() == n && n > 0 {
            log_softmax_and_probs(logits)
        } else {
            let u = 1.0f32 / (n.max(1) as f32);
            (vec![u.ln(); n], vec![u; n])
        };
        Self {
            state,
            history,
            actor,
            options,
            log_priors,
            priors,
            aq_priors,
            raw_value,
            visit_counts: vec![0; n],
            value_sums: vec![0.0; n],
            vl_counts: vec![0; n],
            vl_sums: vec![0.0; n],
            children: vec![None; n],
            total_visits: 0,
            total_vl: 0,
        }
    }

    #[inline]
    pub fn q_value(&self, idx: usize) -> f32 {
        let n = self.visit_counts[idx] + self.vl_counts[idx];
        if n == 0 {
            self.raw_value
        } else {
            (self.value_sums[idx] + self.vl_sums[idx]) / (n as f32)
        }
    }

    #[inline]
    pub fn q_value_clean(&self, idx: usize) -> f32 {
        let n = self.visit_counts[idx];
        if n == 0 {
            self.raw_value
        } else {
            self.value_sums[idx] / (n as f32)
        }
    }

    #[inline]
    pub fn max_child_visits(&self) -> u32 {
        self.visit_counts.iter().copied().max().unwrap_or(0)
    }

    /// Danihelka Eq. 11 `v_mix`.
    pub fn v_mix(&self) -> f32 {
        let mut p_vis = 0.0f32;
        let mut pq_sum = 0.0f32;
        for i in 0..self.options.len() {
            if self.visit_counts[i] > 0 {
                p_vis += self.priors[i];
                pq_sum += self.priors[i] * self.q_value_clean(i);
            }
        }
        let n_sum = self.total_visits as f32;
        if p_vis <= 1e-8 || n_sum <= 0.0 {
            self.raw_value
        } else {
            (self.raw_value + (n_sum / p_vis) * pq_sum) / (1.0 + n_sum)
        }
    }

    /// Completed Q (raw scale in `[-1, 1]`), with optional clipped residual `A_Q` for unvisited edges.
    pub fn completed_q_raw(&self, cfg: &V8Config) -> Vec<f32> {
        let vm = self.v_mix();
        let clip = cfg.aq_clip.abs();
        (0..self.options.len())
            .map(|i| {
                if self.visit_counts[i] + self.vl_counts[i] > 0 {
                    self.q_value(i)
                } else if cfg.use_aq_prior {
                    if let Some(ref aq) = self.aq_priors {
                        let a = aq.get(i).copied().unwrap_or(0.0);
                        if a.is_finite() {
                            (vm + a.clamp(-clip, clip)).clamp(-1.0, 1.0)
                        } else {
                            vm
                        }
                    } else {
                        vm
                    }
                } else {
                    vm
                }
            })
            .collect()
    }

    /// Asymmetric internal edge selection:
    /// - Our nodes (`self.actor == root_actor`): Danihelka Eq. 14 visit-matching (`c_visit, c_scale_me`).
    /// - Opponent nodes (`self.actor != root_actor`): `IS-piKL` regularized visit-matching (`opp_pikl_eta`).
    pub fn select_internal_edge(&self, root_actor: u8, cfg: &V8Config) -> usize {
        let n = self.options.len();
        if n <= 1 {
            return 0;
        }
        let qs_raw = self.completed_q_raw(cfg);
        let scores: Vec<f32> = if self.actor == root_actor {
            let mut q_min = f32::INFINITY;
            let mut q_max = f32::NEG_INFINITY;
            for &q in &qs_raw {
                if q < q_min {
                    q_min = q;
                }
                if q > q_max {
                    q_max = q;
                }
            }
            let denom = (q_max - q_min).max(cfg.q_rescale_floor.max(1e-4));
            let scale = (cfg.c_visit + (self.max_child_visits() as f32)) * cfg.c_scale_me;
            (0..n)
                .map(|i| self.log_priors[i] + scale * ((qs_raw[i] - q_min) / denom))
                .collect()
        } else {
            // IS-piKL opponent model anchored to public-obs policy prior (`eta ∈ [4.0, 6.0]`)
            let eta = cfg.opp_pikl_eta.max(0.0);
            (0..n)
                .map(|i| self.log_priors[i] + (eta * qs_raw[i]).clamp(-12.0, 12.0))
                .collect()
        };
        let (_, pi) = log_softmax_and_probs(&scores);
        let denom = 1.0 + ((self.total_visits + self.total_vl) as f32);
        let mut best_i = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for (i, &p) in pi.iter().enumerate() {
            let n_eff = (self.visit_counts[i] + self.vl_counts[i]) as f32;
            let sc = p - n_eff / denom;
            if sc > best_sc {
                best_sc = sc;
                best_i = i;
            }
        }
        best_i
    }

    #[inline]
    pub fn apply_virtual_loss(&mut self, edge_idx: usize, penalty: f32) {
        self.vl_counts[edge_idx] += 1;
        self.vl_sums[edge_idx] -= penalty;
        self.total_vl += 1;
    }

    #[inline]
    pub fn revert_virtual_loss(&mut self, edge_idx: usize, penalty: f32) {
        self.vl_counts[edge_idx] = self.vl_counts[edge_idx].saturating_sub(1);
        self.vl_sums[edge_idx] += penalty;
        self.total_vl = self.total_vl.saturating_sub(1);
    }

    #[inline]
    pub fn record_visit(&mut self, edge_idx: usize, value_for_actor: f32) {
        self.visit_counts[edge_idx] += 1;
        self.value_sums[edge_idx] += value_for_actor;
        self.total_visits += 1;
    }
}

/// Pending leaf expansion or `H_roll > 0` bridge rollout inside one world tree.
#[derive(Clone, Debug)]
struct PendingLeafJob {
    world_idx: usize,
    path: Vec<(usize, usize)>,
    state: Box<GameState>,
    history: Box<PublicHistoryTracker>,
    options: Vec<ActionKey>,
    /// `None` => awaiting `JointLeaf`; `Some(node_id)` => already added node to tree, now running `H_roll > 0` rollout!
    rollout_node_id: Option<usize>,
    rollout_target_turns: i32,
    rollout_steps: usize,
    needs_rollout_value: bool,
    /// True IFF `apply_virtual_loss` was actually invoked for this job (`wave_iters > 1`).
    had_vl: bool,
}

/// One determinized world tree.
#[derive(Clone, Debug)]
pub struct V8WorldTree {
    pub nodes: Vec<V8Node>,
}

impl V8WorldTree {
    /// Extract compacted reachable subtree rooted at `new_root_id`, freeing dead sibling nodes.
    fn reroot_at(&self, new_root_id: usize) -> Self {
        let mut old_to_new: HashMap<usize, usize> = HashMap::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut new_nodes: Vec<V8Node> = Vec::new();
        old_to_new.insert(new_root_id, 0);
        queue.push_back(new_root_id);
        while let Some(old_id) = queue.pop_front() {
            let mut nd = self.nodes[old_id].clone();
            // Clear any transient virtual loss defensively
            nd.vl_counts.fill(0);
            nd.vl_sums.fill(0.0);
            nd.total_vl = 0;
            for ch in &mut nd.children {
                if let Some(cid) = *ch {
                    let next_id = if let Some(&mapped) = old_to_new.get(&cid) {
                        mapped
                    } else {
                        let nid = old_to_new.len();
                        old_to_new.insert(cid, nid);
                        queue.push_back(cid);
                        nid
                    };
                    *ch = Some(next_id);
                }
            }
            new_nodes.push(nd);
        }
        Self { nodes: new_nodes }
    }
}

/// CB-4: Strict zero-contradiction intra-turn subtree reuse cache.
#[derive(Clone, Debug)]
pub struct V8ReuseCache {
    pub actor: u8,
    pub hidden_reveal_epoch: u64,
    pub display: [Option<CardId>; 6],
    pub my_hand: Vec<CardId>,
    pub my_final: Vec<CardId>,
    pub chosen_action: ActionKey,
    pub worlds: Vec<V8WorldTree>,
    pub root_score_center: f32,
    pub dynamic_score_center: bool,
}

impl V8ReuseCache {
    /// Returns `true` IFF reusing this cache on `(state, actor, opts)` is guaranteed 0-leak and
    /// 0-contradiction with `Public-Info v2` (`CB-4`).
    pub fn can_reuse(&self, state: &GameState, actor: u8, opts: &[ActionKey]) -> bool {
        if state.over || self.worlds.is_empty() {
            return false;
        }
        if self.actor != actor {
            return false;
        }
        // CB-4 HARD INVARIANT: ANY hidden-revealing event (including SearchDeckMisses with
        // unchanged deck.len(), RevealAllHand, DeckReshuffled, PouchRelease, PilferTransfer,
        // FinalDiscardToBottom) strictly increments `hidden_reveal_epoch` and invalidates reuse!
        if self.hidden_reveal_epoch != state.hidden_reveal_epoch {
            return false;
        }
        if self.display != state.display {
            return false;
        }
        let pl = &state.players[actor as usize];
        if self.my_hand != pl.hand || self.my_final.as_slice() != pl.final_cards.as_slice() {
            return false;
        }
        if self.dynamic_score_center {
            let cur_sc = vp_lead_vs_best_opp(state, actor);
            if (self.root_score_center - cur_sc).abs() > 1e-3 {
                return false;
            }
        }
        let cur_fk = state.stack.last().map(frame_kind_code);
        let cur_slen = state.stack.len();
        for wt in &self.worlds {
            if wt.nodes.is_empty() {
                return false;
            }
            let root = &wt.nodes[0];
            let Some(edge_idx) = root.options.iter().position(|o| o == &self.chosen_action) else {
                return false;
            };
            let Some(cid) = root.children[edge_idx] else {
                return false;
            };
            let ch = &wt.nodes[cid];
            if ch.actor != actor {
                return false;
            }
            if ch.state.stack.last().map(frame_kind_code) != cur_fk
                || ch.state.stack.len() != cur_slen
                || ch.options != opts
            {
                return false;
            }
        }
        true
    }

    fn reroot_all(&self) -> (Vec<V8WorldTree>, u64) {
        let mut out = Vec::with_capacity(self.worlds.len());
        let mut reused_visits = 0u64;
        for wt in &self.worlds {
            let root = &wt.nodes[0];
            let edge_idx = root
                .options
                .iter()
                .position(|o| o == &self.chosen_action)
                .expect("validated reuse edge");
            let cid = root.children[edge_idx].expect("validated reuse child");
            let sub = wt.reroot_at(cid);
            reused_visits += sub.nodes[0].total_visits as u64;
            out.push(sub);
        }
        (out, reused_visits)
    }
}

/// Output of one finished `GumbelIsMcts` search.
#[derive(Clone, Debug)]
pub struct V8SearchResult {
    pub chosen_idx: usize,
    pub greedy_idx: usize,
    pub searched: bool,
    pub pi_prior: Vec<f32>,
    pub pi_imp: Vec<f32>,
    pub cand_q: Vec<f32>,
    pub cand_se_crn: Vec<f32>,
    pub cand_mask: Vec<u8>,
    pub q_root: f32,
    pub root_pol_states: u64,
    pub joint_leaf_states: u64,
    pub rollout_pol_states: u64,
    pub rollout_val_states: u64,
    pub terminal_leaves: u64,
    pub total_leaves: u64,
    pub subtree_reused: bool,
    pub reused_visits: u64,
    pub timed_out: bool,
    pub pac_early_stopped: bool,
    pub next_reuse_cache: Option<V8ReuseCache>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum V8Phase {
    NeedRootPolicy,
    Running,
    Done,
}

/// Core single-decision `Arkos-Search v8` (`CRN Turn-Macro Gumbel-IS-MCTS`) state machine.
pub struct GumbelIsMcts {
    pub true_state: GameState,
    pub root_history: PublicHistoryTracker,
    pub root_knowledge: Option<PublicKnowledgeTracker>,
    pub actor: u8,
    pub root_options: Vec<ActionKey>,
    pub cfg: V8Config,
    phase: V8Phase,
    start_instant: Instant,
    elapsed_ms_override: Option<u32>,
    root_score_center: f32,
    root_log_priors: Vec<f32>,
    root_probs: Vec<f32>,
    greedy_idx: usize,
    gumbels: Vec<f32>,
    worlds: Vec<V8WorldTree>,
    active_cands: Vec<usize>,
    initial_cands: Vec<usize>,
    total_rounds_target: u32,
    rounds_done: u32,
    phases_remaining: u32,
    phase_visits_left: u32,
    phase_cursor: usize,
    eff_h_roll: i32,
    pending_jobs: Vec<PendingLeafJob>,
    // Telemetry
    root_pol_states: u64,
    joint_leaf_states: u64,
    rollout_pol_states: u64,
    rollout_val_states: u64,
    terminal_leaves: u64,
    total_leaves: u64,
    subtree_reused: bool,
    reused_visits: u64,
    timed_out: bool,
    pac_early_stopped: bool,
    result: Option<V8SearchResult>,
}

impl GumbelIsMcts {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: V8Config,
        knowledge: Option<&PublicKnowledgeTracker>,
        history: PublicHistoryTracker,
        reuse_cache: Option<&V8ReuseCache>,
        det_rng: &mut GameRng,
        data: &GameData,
    ) -> Self {
        let actor = if true_state.over {
            0
        } else {
            engine::to_move(true_state)
        };
        let root_turns = macro_total_turns(true_state);
        let root_score_center = if cfg.dynamic_score_center {
            vp_lead_vs_best_opp(true_state, actor)
        } else {
            0.0
        };
        let n = root_options.len();
        let mut gumbels = vec![0.0f32; n];
        if cfg.add_gumbel_noise && cfg.gumbel_scale > 0.0 {
            for g in &mut gumbels {
                *g = cfg.gumbel_scale * sample_gumbel(det_rng);
            }
        }
        let eff_h_roll = if cfg.h_roll_turns > 0
            && (true_state.end_by.is_some()
                || cfg.h_roll_early_only_turn <= 0
                || root_turns <= cfg.h_roll_early_only_turn)
        {
            cfg.h_roll_turns
        } else {
            0
        };

        let mut s = Self {
            true_state: true_state.clone(),
            root_history: history,
            root_knowledge: knowledge.cloned(),
            actor,
            root_options,
            cfg,
            phase: V8Phase::NeedRootPolicy,
            start_instant: Instant::now(),
            elapsed_ms_override: None,
            root_score_center,
            root_log_priors: Vec::new(),
            root_probs: Vec::new(),
            greedy_idx: 0,
            gumbels,
            worlds: Vec::new(),
            active_cands: Vec::new(),
            initial_cands: Vec::new(),
            total_rounds_target: 0,
            rounds_done: 0,
            phases_remaining: 1,
            phase_visits_left: 0,
            phase_cursor: 0,
            eff_h_roll,
            pending_jobs: Vec::new(),
            root_pol_states: 0,
            joint_leaf_states: 0,
            rollout_pol_states: 0,
            rollout_val_states: 0,
            terminal_leaves: 0,
            total_leaves: 0,
            subtree_reused: false,
            reused_visits: 0,
            timed_out: false,
            pac_early_stopped: false,
            result: None,
        };

        if n <= 1 || true_state.over {
            s.finish_greedy();
            return s;
        }

        // CB-4: Check strict zero-contradiction intra-turn subtree reuse!
        if cfg.enable_subtree_reuse {
            if let Some(cache) = reuse_cache {
                if cache.can_reuse(true_state, actor, &s.root_options) {
                    let (reused_worlds, r_vis) = cache.reroot_all();
                    let r0 = &reused_worlds[0].nodes[0];
                    s.root_log_priors = r0.log_priors.clone();
                    s.root_probs = r0.priors.clone();
                    s.greedy_idx = (0..n)
                        .max_by(|&a, &b| {
                            s.root_probs[a]
                                .total_cmp(&s.root_probs[b])
                                .then_with(|| b.cmp(&a))
                        })
                        .unwrap_or(0);
                    s.worlds = reused_worlds;
                    s.subtree_reused = true;
                    s.reused_visits = r_vis;
                    s.init_plan_after_root_priors(det_rng, data, true);
                    return s;
                }
            }
        }
        s
    }

    pub fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        self.elapsed_ms_override = ms;
    }

    #[inline]
    fn elapsed_ms(&self) -> u32 {
        self.elapsed_ms_override
            .unwrap_or_else(|| self.start_instant.elapsed().as_millis().min(u32::MAX as u128) as u32)
    }

    #[inline]
    fn budget_exceeded(&self) -> bool {
        self.cfg.time_budget_ms > 0 && self.elapsed_ms() >= self.cfg.time_budget_ms
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.phase == V8Phase::Done
    }

    pub fn take_result(&mut self) -> Option<V8SearchResult> {
        self.result.take()
    }

    /// Pending batch kind strictly honoring CB-3 separation.
    pub fn pending_kind(&self) -> Option<V8BatchKind> {
        match self.phase {
            V8Phase::Done => None,
            V8Phase::NeedRootPolicy => Some(V8BatchKind::RootPolicy),
            V8Phase::Running => {
                if self.pending_jobs.iter().any(|j| j.rollout_node_id.is_none()) {
                    Some(V8BatchKind::JointLeaf)
                } else if self
                    .pending_jobs
                    .iter()
                    .any(|j| j.rollout_node_id.is_some() && !j.needs_rollout_value)
                {
                    Some(V8BatchKind::RolloutPolicy)
                } else if self.pending_jobs.iter().any(|j| j.needs_rollout_value) {
                    Some(V8BatchKind::RolloutLeafValue)
                } else {
                    None
                }
            }
        }
    }

    /// Collect pending items for `kind`: `(job_idx, state_ref, opts_slice, history_ref, score_center)`.
    pub fn collect_pending<'a>(
        &'a self,
        kind: V8BatchKind,
        out: &mut Vec<(usize, &'a GameState, &'a [ActionKey], &'a PublicHistoryTracker, f32)>,
    ) {
        match (self.phase, kind) {
            (V8Phase::NeedRootPolicy, V8BatchKind::RootPolicy) => {
                out.push((
                    0,
                    &self.true_state,
                    self.root_options.as_slice(),
                    &self.root_history,
                    self.root_score_center,
                ));
            }
            (V8Phase::Running, V8BatchKind::JointLeaf) => {
                for (ji, job) in self.pending_jobs.iter().enumerate() {
                    if job.rollout_node_id.is_none() {
                        let sc = self.score_center_for(&job.state);
                        out.push((ji, &job.state, job.options.as_slice(), &job.history, sc));
                    }
                }
            }
            (V8Phase::Running, V8BatchKind::RolloutPolicy) => {
                for (ji, job) in self.pending_jobs.iter().enumerate() {
                    if job.rollout_node_id.is_some() && !job.needs_rollout_value {
                        out.push((ji, &job.state, job.options.as_slice(), &job.history, 0.0));
                    }
                }
            }
            (V8Phase::Running, V8BatchKind::RolloutLeafValue) => {
                for (ji, job) in self.pending_jobs.iter().enumerate() {
                    if job.needs_rollout_value {
                        let sc = self.score_center_for(&job.state);
                        out.push((ji, &job.state, &[], &job.history, sc));
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn score_center_for(&self, state: &GameState) -> f32 {
        if !self.cfg.dynamic_score_center || state.over {
            return 0.0;
        }
        let leaf_actor = engine::to_move(state);
        if leaf_actor == self.actor {
            self.root_score_center
        } else {
            -self.root_score_center
        }
    }

    #[inline]
    fn eval_terminal_static(
        cfg: &V8Config,
        root_actor: u8,
        root_score_center: f32,
        state: &GameState,
        perspective: u8,
    ) -> f32 {
        let sc = if cfg.dynamic_score_center {
            if perspective == root_actor {
                root_score_center
            } else {
                -root_score_center
            }
        } else {
            0.0
        };
        terminal_value_weighted_centered(
            state,
            perspective,
            cfg.term_mgn_w,
            sc,
            cfg.score_center_scale,
        )
    }

    #[inline]
    fn eval_terminal_for_actor(&self, state: &GameState, perspective: u8) -> f32 {
        Self::eval_terminal_static(
            &self.cfg,
            self.actor,
            self.root_score_center,
            state,
            perspective,
        )
    }

    /// Apply `RootPolicy` logits (`true_state` public obs ONLY) and plan search.
    pub fn apply_root_policy(&mut self, logits: &[f32], det_rng: &mut GameRng, data: &GameData) {
        debug_assert_eq!(self.phase, V8Phase::NeedRootPolicy);
        self.root_pol_states += 1;
        let (lp, probs) = log_softmax_and_probs(logits);
        self.greedy_idx = (0..probs.len())
            .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        self.root_log_priors = lp;
        self.root_probs = probs;
        self.init_plan_after_root_priors(det_rng, data, false);
    }

    fn init_plan_after_root_priors(
        &mut self,
        det_rng: &mut GameRng,
        data: &GameData,
        already_has_worlds: bool,
    ) {
        let n = self.root_options.len();
        let frame = self.true_state.stack.last();
        let is_open = frame.is_some_and(is_opening_frame);
        let is_setup = matches!(frame, Some(Frame::SetupKeep { .. }));
        let is_draft = matches!(frame, Some(Frame::ActionDraft { .. }));
        let is_build = matches!(frame, Some(Frame::ActBuild { .. }));
        let is_turn = matches!(frame, Some(Frame::Turn { .. }));
        let is_eg =
            self.true_state.end_by.is_some() || macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh);

        let p1 = self.root_probs[self.greedy_idx];
        let skip_thresh = if is_open {
            self.cfg.opening_skip_p1_thresh
        } else if is_eg {
            self.cfg.endgame_skip_p1_thresh
        } else if is_turn {
            self.cfg.turn_skip_p1_thresh
        } else {
            self.cfg.skip_p1_thresh
        };
        let force_no_skip = (is_draft && self.cfg.action_draft_expand_all) || is_setup;
        if n <= 1 || (!force_no_skip && p1 >= skip_thresh) {
            self.finish_greedy();
            return;
        }

        // Candidate selection: ActionDraft all, SetupKeep Top-16/70, ActBuild RT-73 bpb=2, else Top-m
        let cands: Vec<usize> = if is_draft && self.cfg.action_draft_expand_all {
            let mut all: Vec<usize> = (0..n).collect();
            all.sort_by(|&a, &b| {
                (self.gumbels[b] + self.root_log_priors[b])
                    .total_cmp(&(self.gumbels[a] + self.root_log_priors[a]))
                    .then_with(|| a.cmp(&b))
            });
            all
        } else if is_setup {
            let mut all: Vec<usize> = (0..n).collect();
            all.sort_by(|&a, &b| {
                (self.gumbels[b] + self.root_log_priors[b])
                    .total_cmp(&(self.gumbels[a] + self.root_log_priors[a]))
                    .then_with(|| a.cmp(&b))
            });
            all.truncate(self.cfg.opening_max_cands.max(2).min(n));
            all
        } else if is_build {
            let bpb = self.cfg.build_per_bucket.max(1);
            let max_c = self.cfg.max_considered.max(2).min(n);
            let strat = stratified_build_candidates_prior_merged(
                &self.root_options,
                &self.root_probs,
                bpb,
                if bpb > 1 { n } else { max_c },
            );
            let mut flt: Vec<usize> = strat
                .into_iter()
                .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob * 0.5)
                .take(max_c)
                .collect();
            if flt.len() < 2 {
                let mut all: Vec<usize> = (0..n).collect();
                all.sort_by(|&a, &b| {
                    self.root_probs[b]
                        .total_cmp(&self.root_probs[a])
                        .then_with(|| a.cmp(&b))
                });
                flt = all.into_iter().take(2.min(n)).collect();
            }
            flt
        } else {
            let max_c = if is_open {
                self.cfg.opening_max_cands.max(2).min(n)
            } else {
                self.cfg.max_considered.max(2).min(n)
            };
            let mut all: Vec<usize> = (0..n).collect();
            all.sort_by(|&a, &b| {
                (self.gumbels[b] + self.root_log_priors[b])
                    .total_cmp(&(self.gumbels[a] + self.root_log_priors[a]))
                    .then_with(|| a.cmp(&b))
            });
            let mut flt: Vec<usize> = all
                .iter()
                .copied()
                .take(max_c)
                .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob)
                .collect();
            if flt.len() < 2 {
                flt = all.into_iter().take(2.min(n)).collect();
            }
            flt
        };

        if cands.len() < 2 {
            self.finish_greedy();
            return;
        }

        // Determine world count `K` and total rounds per world via public leverage `L(s)`
        let k_worlds = if already_has_worlds {
            self.worlds.len().max(1)
        } else if is_open {
            self.cfg.opening_worlds.max(1)
        } else if is_eg {
            self.cfg.endgame_worlds.max(1)
        } else {
            self.cfg.num_worlds.max(1)
        };

        if !already_has_worlds {
            self.worlds = Vec::with_capacity(k_worlds);
            for _ in 0..k_worlds {
                let det_st = if let Some(ref pk) = self.root_knowledge {
                    determinize::constrained_determinize_v2(
                        &self.true_state,
                        self.actor,
                        pk,
                        det_rng,
                        data,
                    )
                } else {
                    determinize::determinize(&self.true_state, self.actor, det_rng, data)
                };
                let root_nd = V8Node {
                    state: det_st,
                    history: self.root_history.clone(),
                    actor: self.actor,
                    options: self.root_options.clone(),
                    log_priors: self.root_log_priors.clone(),
                    priors: self.root_probs.clone(),
                    aq_priors: None,
                    raw_value: 0.0,
                    visit_counts: vec![0; n],
                    value_sums: vec![0.0; n],
                    vl_counts: vec![0; n],
                    vl_sums: vec![0.0; n],
                    children: vec![None; n],
                    total_visits: 0,
                    total_vl: 0,
                };
                self.worlds.push(V8WorldTree {
                    nodes: vec![root_nd],
                });
            }
        }

        let lev = public_leverage_multiplier(&self.true_state, &self.cfg);
        let target_sims = ((self.cfg.sims_per_world as f32) * lev).round().max(4.0) as u32;
        self.total_rounds_target = target_sims.max((cands.len() as u32) * self.cfg.min_visits_per_phase.max(1));
        self.rounds_done = 0;

        let m = cands.len();
        let phases = (m as f32).log2().ceil().max(1.0) as u32;
        self.initial_cands = cands.clone();
        self.active_cands = cands;
        self.phases_remaining = phases;
        self.phase_cursor = 0;
        self.phase_visits_left = self.compute_phase_visits();
        self.phase = V8Phase::Running;
        self.schedule_next_wave(data);
    }

    fn compute_phase_visits(&self) -> u32 {
        let rem = self.total_rounds_target.saturating_sub(self.rounds_done);
        let m = self.active_cands.len().max(1) as u32;
        let ph = self.phases_remaining.max(1);
        (rem / (ph * m)).max(self.cfg.min_visits_per_phase.max(1))
    }

    /// Pooled CRN mean `Q` and paired-CRN `t`-stat between two root actions across all `K` worlds.
    fn pooled_root_stats(&self) -> (Vec<f32>, Vec<f32>, Vec<u8>, u32) {
        let n = self.root_options.len();
        let k = self.worlds.len().max(1);
        let mut cand_q = vec![0.0f32; n];
        let mut cand_se = vec![0.0f32; n];
        let mut cand_mask = vec![0u8; n];
        let mut max_n = 0u32;

        for i in 0..n {
            let mut vals: Vec<f64> = Vec::with_capacity(k);
            let mut tot_v = 0u32;
            for wt in &self.worlds {
                let r = &wt.nodes[0];
                let vc = r.visit_counts[i];
                if vc > 0 {
                    vals.push(r.q_value_clean(i) as f64);
                    tot_v += vc;
                }
            }
            if !vals.is_empty() {
                let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
                cand_q[i] = mean as f32;
                cand_mask[i] = 1;
                max_n = max_n.max(tot_v / (vals.len() as u32));
                if vals.len() >= 2 {
                    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                        / ((vals.len() - 1) as f64);
                    cand_se[i] = (var / (vals.len() as f64)).sqrt() as f32;
                } else {
                    cand_se[i] = 0.0;
                }
            }
        }
        (cand_q, cand_se, cand_mask, max_n)
    }

    /// Strictly dimensionless paired CRN `t`-statistic (`eps = 0.0`) across worlds where BOTH `a` & `b`
    /// have accumulated at least `min_vis_per_world` visits.
    /// Zero-variance ties (`mean <= 0.0` or `se <= 1e-6 * |mean|` with `mean <= 0`) NEVER trigger `+1e6`!
    fn paired_crn_t_root(&self, a: usize, b: usize, min_vis_per_world: u32) -> (f32, usize) {
        let mut diffs: Vec<f64> = Vec::with_capacity(self.worlds.len());
        for wt in &self.worlds {
            let r = &wt.nodes[0];
            if r.visit_counts[a] >= min_vis_per_world && r.visit_counts[b] >= min_vis_per_world {
                diffs.push((r.q_value_clean(a) - r.q_value_clean(b)) as f64);
            }
        }
        let n = diffs.len();
        if n < 2 {
            return (0.0, n);
        }
        let mean = diffs.iter().sum::<f64>() / (n as f64);
        if mean <= 0.0 {
            return (0.0, n);
        }
        let var = diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / ((n - 1) as f64);
        let se = (var / (n as f64)).sqrt();
        // Guard against deterministic depth-1 zero-variance illusions (`se == 0` in MCTS):
        // require genuine finite inter-world variance (`se > 1e-6 * mean`) to claim statistical separation.
        if se <= 1e-6 * mean.abs() {
            (0.0, n)
        } else {
            ((mean / se) as f32, n)
        }
    }

    fn pooled_completed_q_rescaled(&self) -> (Vec<f32>, u32) {
        let n = self.root_options.len();
        let (cand_q, _, cand_mask, max_n) = self.pooled_root_stats();
        let mut p_vis = 0.0f32;
        let mut pq = 0.0f32;
        let mut q_sum = 0.0f32;
        let mut q_cnt = 0usize;
        for i in 0..n {
            if cand_mask[i] != 0 {
                p_vis += self.root_probs[i];
                pq += self.root_probs[i] * cand_q[i];
                q_sum += cand_q[i];
                q_cnt += 1;
            }
        }
        let v_mix = if p_vis > 1e-8 {
            pq / p_vis
        } else if q_cnt > 0 {
            q_sum / (q_cnt as f32)
        } else {
            0.0
        };
        let mut qs: Vec<f32> = (0..n)
            .map(|i| if cand_mask[i] != 0 { cand_q[i] } else { v_mix })
            .collect();
        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &q in &qs {
            if q < q_min {
                q_min = q;
            }
            if q > q_max {
                q_max = q;
            }
        }
        let denom = (q_max - q_min).max(self.cfg.q_rescale_floor.max(1e-4));
        for q in &mut qs {
            *q = (*q - q_min) / denom;
        }
        (qs, max_n)
    }

    fn maybe_halve_or_pac_stop(&mut self) -> bool {
        // Strict dimensionless PAC-LUCB early stop when eval (`!add_gumbel_noise`):
        // requires EVERY active candidate to have `>= min_vis_req` visits PER WORLD across `>= min(K, 8)` worlds!
        if !self.cfg.add_gumbel_noise
            && self.cfg.race_t_stop > 0.0
            && self.active_cands.len() >= 2
        {
            let min_vis_req = self.cfg.race_min_visits_per_world.max(4);
            let min_worlds_req = self.worlds.len().clamp(2, 8);
            let all_deep_enough = self.active_cands.iter().all(|&c| {
                self.worlds
                    .iter()
                    .filter(|wt| wt.nodes[0].visit_counts[c] >= min_vis_req)
                    .count()
                    >= min_worlds_req
            });
            if all_deep_enough {
                let (cand_q, _, _, _) = self.pooled_root_stats();
                let mut sorted = self.active_cands.clone();
                sorted.sort_by(|&a, &b| cand_q[b].total_cmp(&cand_q[a]).then_with(|| a.cmp(&b)));
                let best = sorted[0];
                let all_beaten = sorted[1..].iter().all(|&rival| {
                    let (t, n_pair) = self.paired_crn_t_root(best, rival, min_vis_req);
                    n_pair >= min_worlds_req && t >= self.cfg.race_t_stop
                });
                if all_beaten {
                    self.pac_early_stopped = true;
                    return true;
                }
            }
        }
        // Full-K CRN Sequential Halving after phase visits complete
        if self.phase_visits_left == 0 && self.active_cands.len() > 1 {
            let (qs, max_n) = self.pooled_completed_q_rescaled();
            let scale = (self.cfg.c_visit + (max_n as f32)) * self.cfg.c_scale_me;
            let gumbels = &self.gumbels;
            let lp = &self.root_log_priors;
            self.active_cands.sort_by(|&a, &b| {
                let sa = gumbels[a] + lp[a] + scale * qs[a];
                let sb = gumbels[b] + lp[b] + scale * qs[b];
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            let next_len = self.active_cands.len().div_ceil(2).max(1);
            self.active_cands.truncate(next_len);
            self.phases_remaining = self.phases_remaining.saturating_sub(1).max(1);
            self.phase_cursor = 0;
            self.phase_visits_left = self.compute_phase_visits();
        }
        false
    }

    fn next_root_action(&mut self) -> usize {
        if self.active_cands.len() <= 1 {
            return self.active_cands.first().copied().unwrap_or(self.greedy_idx);
        }
        let chosen = self.active_cands[self.phase_cursor];
        self.phase_cursor += 1;
        if self.phase_cursor >= self.active_cands.len() {
            self.phase_cursor = 0;
            self.phase_visits_left = self.phase_visits_left.saturating_sub(1);
        }
        chosen
    }

    fn schedule_next_wave(&mut self, data: &GameData) {
        let vl_batch = self.cfg.virtual_loss_batch.max(1);
        let vl_pen = self.cfg.virtual_loss_penalty;
        loop {
            if self.rounds_done >= self.total_rounds_target {
                self.finalize();
                return;
            }
            if self.rounds_done > 0 && self.budget_exceeded() {
                self.timed_out = true;
                self.finalize();
                return;
            }
            if self.maybe_halve_or_pac_stop() {
                self.finalize();
                return;
            }

            let wave_iters = vl_batch.min((self.total_rounds_target - self.rounds_done) as usize);
            self.pending_jobs.clear();

            for _ in 0..wave_iters {
                if self.phase_visits_left == 0
                    && self.active_cands.len() > 1
                    && self.maybe_halve_or_pac_stop()
                {
                    break;
                }
                let root_edge = self.next_root_action();
                self.rounds_done += 1;

                for w in 0..self.worlds.len() {
                    let mut path: Vec<(usize, usize)> = Vec::with_capacity(12);
                    let mut cur_id = 0usize;
                    let mut edge = root_edge;

                    loop {
                        path.push((cur_id, edge));
                        if let Some(child_id) = self.worlds[w].nodes[cur_id].children[edge] {
                            cur_id = child_id;
                            edge = self.worlds[w].nodes[cur_id]
                                .select_internal_edge(self.actor, &self.cfg);
                        } else {
                            break;
                        }
                    }

                    let (parent_id, edge_idx) = *path.last().unwrap();
                    let parent_actor = self.worlds[w].nodes[parent_id].actor;
                    let mut next_state = self.worlds[w].nodes[parent_id].state.clone();
                    let mut next_hist = self.worlds[w].nodes[parent_id].history.clone();
                    let chosen_opt = self.worlds[w].nodes[parent_id].options[edge_idx].clone();

                    step_v8_with_hist(&mut next_state, &chosen_opt, &mut next_hist, data);
                    let next_opts = advance_zero_nn_with_hist(
                        &mut next_state,
                        &mut next_hist,
                        self.cfg.skip_trivial_frames,
                        data,
                    );

                    if next_state.over || next_opts.is_empty() {
                        let tv = self.eval_terminal_for_actor(&next_state, parent_actor);
                        Self::backup_world(&mut self.worlds[w].nodes, &path, tv, parent_actor);
                        self.terminal_leaves += 1;
                        self.total_leaves += 1;
                    } else {
                        // Apply virtual loss along path so concurrent leaves diverge cleanly
                        let applied_vl = wave_iters > 1;
                        if applied_vl {
                            for &(nid, eidx) in &path {
                                self.worlds[w].nodes[nid].apply_virtual_loss(eidx, vl_pen);
                            }
                        }
                        self.pending_jobs.push(PendingLeafJob {
                            world_idx: w,
                            path,
                            state: Box::new(next_state),
                            history: Box::new(next_hist),
                            options: next_opts,
                            rollout_node_id: None,
                            rollout_target_turns: 0,
                            rollout_steps: 0,
                            needs_rollout_value: false,
                            had_vl: applied_vl,
                        });
                    }
                }
            }

            if !self.pending_jobs.is_empty() {
                return;
            }
        }
    }

    /// Apply fused `JointLeaf` result `(logits, leaf_val, optional_aq)` to `pending_jobs[job_idx]`.
    pub fn apply_joint_leaf(
        &mut self,
        job_idx: usize,
        logits: &[f32],
        leaf_val: f32,
        aq: Option<&[f32]>,
        data: &GameData,
    ) {
        self.joint_leaf_states += 1;
        let job = &mut self.pending_jobs[job_idx];
        debug_assert!(job.rollout_node_id.is_none());
        let w = job.world_idx;
        let leaf_actor = engine::to_move(&job.state);
        let new_id = self.worlds[w].nodes.len();
        let aq_vec = if self.cfg.use_aq_prior {
            aq.map(|s| s.to_vec())
        } else {
            None
        };
        let node = V8Node::new(
            (*job.state).clone(),
            (*job.history).clone(),
            job.options.clone(),
            logits,
            leaf_val,
            aq_vec,
        );
        self.worlds[w].nodes.push(node);
        let (parent_id, edge_idx) = *job.path.last().unwrap();
        // Guard against duplicate parallel VL expansion of the exact same edge
        if self.worlds[w].nodes[parent_id].children[edge_idx].is_none() {
            self.worlds[w].nodes[parent_id].children[edge_idx] = Some(new_id);
        }

        // HR-1: Optional short PolicyOnly greedy rollout bridge (`H_roll ∈ {2, 4}`)
        let cfg = self.cfg;
        let root_actor = self.actor;
        let rsc = self.root_score_center;
        let eff_h_roll = self.eff_h_roll;
        let mut terminal_val: Option<f32> = None;
        let mut do_leaf_backup = false;
        if eff_h_roll > 0 {
            job.rollout_node_id = Some(new_id);
            job.rollout_target_turns = macro_total_turns(&job.state) + eff_h_roll;
            job.rollout_steps = 0;
            // Immediately execute first greedy rollout step using the logits we ALREADY have!
            let best_i = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then_with(|| b.cmp(&a)))
                .unwrap_or(0);
            let opt = job.options[best_i].clone();
            step_v8_with_hist(&mut job.state, &opt, &mut job.history, data);
            job.rollout_steps += 1;
            let next_opts = advance_zero_nn_with_hist(
                &mut job.state,
                &mut job.history,
                cfg.skip_trivial_frames,
                data,
            );
            if job.state.over || next_opts.is_empty() {
                terminal_val = Some(Self::eval_terminal_static(
                    &cfg,
                    root_actor,
                    rsc,
                    &job.state,
                    leaf_actor,
                ));
            } else if (job.state.end_by.is_none()
                && macro_total_turns(&job.state) >= job.rollout_target_turns)
                || job.rollout_steps >= cfg.h_roll_max_steps
            {
                job.options.clear();
                job.needs_rollout_value = true;
            } else {
                job.options = next_opts;
            }
        } else {
            do_leaf_backup = true;
        }
        if let Some(tv) = terminal_val {
            self.finish_job_backup(job_idx, tv, leaf_actor, true);
        } else if do_leaf_backup {
            self.finish_job_backup(job_idx, leaf_val, leaf_actor, false);
        }
    }

    /// Apply `RolloutPolicy` logits (strictly `PolicyOnly`, zero critic waste) for `H_roll > 0` bridge.
    pub fn apply_rollout_policy(&mut self, job_idx: usize, logits: &[f32], data: &GameData) {
        self.rollout_pol_states += 1;
        let cfg = self.cfg;
        let root_actor = self.actor;
        let rsc = self.root_score_center;
        let terminal_val: Option<f32> = {
            let job = &mut self.pending_jobs[job_idx];
            debug_assert!(job.rollout_node_id.is_some() && !job.needs_rollout_value);
            let best_i = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then_with(|| b.cmp(&a)))
                .unwrap_or(0);
            let opt = job.options[best_i].clone();
            step_v8_with_hist(&mut job.state, &opt, &mut job.history, data);
            job.rollout_steps += 1;
            let next_opts = advance_zero_nn_with_hist(
                &mut job.state,
                &mut job.history,
                cfg.skip_trivial_frames,
                data,
            );
            if job.state.over || next_opts.is_empty() {
                Some(Self::eval_terminal_static(
                    &cfg,
                    root_actor,
                    rsc,
                    &job.state,
                    root_actor,
                ))
            } else if (job.state.end_by.is_none()
                && macro_total_turns(&job.state) >= job.rollout_target_turns)
                || job.rollout_steps >= cfg.h_roll_max_steps
            {
                job.options.clear();
                job.needs_rollout_value = true;
                None
            } else {
                job.options = next_opts;
                None
            }
        };
        if let Some(tv) = terminal_val {
            self.finish_job_backup(job_idx, tv, root_actor, true);
        }
    }

    /// Apply `RolloutLeafValue` scalar for non-terminal `H_roll > 0` leaf endpoints.
    pub fn apply_rollout_value(&mut self, job_idx: usize, leaf_val: f32) {
        self.rollout_val_states += 1;
        let leaf_actor = engine::to_move(&self.pending_jobs[job_idx].state);
        self.finish_job_backup(job_idx, leaf_val, leaf_actor, false);
    }

    fn finish_job_backup(&mut self, job_idx: usize, val: f32, val_actor: u8, is_terminal: bool) {
        let vl_pen = self.cfg.virtual_loss_penalty;
        let had_vl = self.pending_jobs[job_idx].had_vl;
        let w = self.pending_jobs[job_idx].world_idx;
        let path = std::mem::take(&mut self.pending_jobs[job_idx].path);
        if had_vl {
            for &(nid, eidx) in &path {
                self.worlds[w].nodes[nid].revert_virtual_loss(eidx, vl_pen);
            }
        }
        Self::backup_world(&mut self.worlds[w].nodes, &path, val, val_actor);
        if is_terminal {
            self.terminal_leaves += 1;
        }
        self.total_leaves += 1;
        self.pending_jobs[job_idx].needs_rollout_value = false;
        self.pending_jobs[job_idx].options.clear();
        self.pending_jobs[job_idx].rollout_node_id = Some(usize::MAX);
    }

    /// Call once after submitting a wave's batch evals to advance completed waves cleanly.
    pub fn after_wave_update(&mut self, data: &GameData) {
        if self.phase != V8Phase::Running {
            return;
        }
        self.pending_jobs
            .retain(|j| j.rollout_node_id != Some(usize::MAX));
        if self.pending_jobs.is_empty() {
            self.schedule_next_wave(data);
        }
    }

    fn backup_world(
        nodes: &mut [V8Node],
        path: &[(usize, usize)],
        leaf_val: f32,
        leaf_actor: u8,
    ) {
        let mut cur_val = leaf_val;
        let mut cur_actor = leaf_actor;
        for &(nid, eidx) in path.iter().rev() {
            let p_actor = nodes[nid].actor;
            if cur_actor != p_actor {
                cur_val = -cur_val;
                cur_actor = p_actor;
            }
            nodes[nid].record_visit(eidx, cur_val);
        }
    }

    fn finish_greedy(&mut self) {
        let n = self.root_options.len();
        let pi_prior = if self.root_probs.len() == n && n > 0 {
            self.root_probs.clone()
        } else {
            let u = 1.0f32 / (n.max(1) as f32);
            vec![u; n]
        };
        self.result = Some(V8SearchResult {
            chosen_idx: self.greedy_idx,
            greedy_idx: self.greedy_idx,
            searched: false,
            pi_prior: pi_prior.clone(),
            pi_imp: pi_prior,
            cand_q: vec![0.0f32; n],
            cand_se_crn: vec![0.0f32; n],
            cand_mask: vec![0u8; n],
            q_root: 0.0,
            root_pol_states: self.root_pol_states,
            joint_leaf_states: self.joint_leaf_states,
            rollout_pol_states: self.rollout_pol_states,
            rollout_val_states: self.rollout_val_states,
            terminal_leaves: self.terminal_leaves,
            total_leaves: self.total_leaves,
            subtree_reused: self.subtree_reused,
            reused_visits: self.reused_visits,
            timed_out: self.timed_out,
            pac_early_stopped: self.pac_early_stopped,
            next_reuse_cache: None,
        });
        self.phase = V8Phase::Done;
    }

    fn finalize(&mut self) {
        let (cand_q, mut cand_se_crn, cand_mask, max_n) = self.pooled_root_stats();
        let (qs_rescaled, _) = self.pooled_completed_q_rescaled();
        let scale = (self.cfg.c_visit + (max_n as f32)) * self.cfg.c_scale_me;

        let chosen_idx = self
            .active_cands
            .iter()
            .copied()
            .max_by(|&a, &b| {
                if self.cfg.add_gumbel_noise {
                    let sa = self.gumbels[a] + self.root_log_priors[a] + scale * qs_rescaled[a];
                    let sb = self.gumbels[b] + self.root_log_priors[b] + scale * qs_rescaled[b];
                    sa.total_cmp(&sb).then_with(|| b.cmp(&a))
                } else {
                    // Eval mode: deterministic max pooled CRN Q (with tiny prior tiebreak)
                    let qa = if cand_mask[a] != 0 {
                        cand_q[a] + 0.003 * self.root_log_priors[a]
                    } else {
                        f32::NEG_INFINITY
                    };
                    let qb = if cand_mask[b] != 0 {
                        cand_q[b] + 0.003 * self.root_log_priors[b]
                    } else {
                        f32::NEG_INFINITY
                    };
                    qa.total_cmp(&qb).then_with(|| b.cmp(&a))
                }
            })
            .unwrap_or(self.greedy_idx);

        // Compute paired-CRN SE relative to `chosen_idx` for every searched candidate
        for i in 0..self.root_options.len() {
            if cand_mask[i] != 0 && i != chosen_idx {
                let mut diffs: Vec<f64> = Vec::with_capacity(self.worlds.len());
                for wt in &self.worlds {
                    let r = &wt.nodes[0];
                    if r.visit_counts[i] > 0 && r.visit_counts[chosen_idx] > 0 {
                        diffs.push((r.q_value_clean(i) - r.q_value_clean(chosen_idx)) as f64);
                    }
                }
                if diffs.len() >= 2 {
                    let m = diffs.iter().sum::<f64>() / (diffs.len() as f64);
                    let v = diffs.iter().map(|d| (d - m) * (d - m)).sum::<f64>()
                        / ((diffs.len() - 1) as f64);
                    cand_se_crn[i] = (v / (diffs.len() as f64)).sqrt() as f32;
                }
            }
        }

        let (pi_imp, q_root) = compute_completed_q_pi_imp(
            &self.root_probs,
            &cand_q,
            &cand_mask,
            &cand_se_crn,
            self.cfg.beta_imp,
            self.cfg.se_floor,
        );

        let next_reuse_cache = if self.cfg.enable_subtree_reuse && !self.worlds.is_empty() {
            let pl = &self.true_state.players[self.actor as usize];
            Some(V8ReuseCache {
                actor: self.actor,
                hidden_reveal_epoch: self.true_state.hidden_reveal_epoch,
                display: self.true_state.display,
                my_hand: pl.hand.clone(),
                my_final: pl.final_cards.to_vec(),
                chosen_action: self.root_options[chosen_idx].clone(),
                worlds: std::mem::take(&mut self.worlds),
                root_score_center: self.root_score_center,
                dynamic_score_center: self.cfg.dynamic_score_center,
            })
        } else {
            None
        };

        self.result = Some(V8SearchResult {
            chosen_idx,
            greedy_idx: self.greedy_idx,
            searched: true,
            pi_prior: self.root_probs.clone(),
            pi_imp,
            cand_q,
            cand_se_crn,
            cand_mask,
            q_root,
            root_pol_states: self.root_pol_states,
            joint_leaf_states: self.joint_leaf_states,
            rollout_pol_states: self.rollout_pol_states,
            rollout_val_states: self.rollout_val_states,
            terminal_leaves: self.terminal_leaves,
            total_leaves: self.total_leaves,
            subtree_reused: self.subtree_reused,
            reused_visits: self.reused_visits,
            timed_out: self.timed_out,
            pac_early_stopped: self.pac_early_stopped,
            next_reuse_cache,
        });
        self.phase = V8Phase::Done;
    }

    #[allow(clippy::too_many_arguments)]
    fn build_unified_sample(
        &self,
        res: &V8SearchResult,
        pub_history: [f32; PUB_HISTORY_DIM],
        was_full_pcr: bool,
        game_id: i32,
        deal_seed: u64,
        model_id: u8,
        decision_seq: u32,
    ) -> UnifiedSearchSample {
        let frame_kind = self
            .true_state
            .stack
            .last()
            .map_or(12u8, frame_kind_code);
        let seat = self.actor;
        let turn_pp = self.true_state.players[seat as usize].turns_taken;
        let turn_idx = macro_total_turns(&self.true_state).max(0) as u16;
        let map_id = self.true_state.map_id_for(seat) as u8;
        let cur_appeal = [
            self.true_state.players[0].appeal as i16,
            self.true_state.players[1].appeal as i16,
        ];
        let cur_cons = [
            self.true_state.players[0].conservation as i16,
            self.true_state.players[1].conservation as i16,
        ];
        let cur_vp = [
            self.true_state.players[0].victory_points() as i16,
            self.true_state.players[1].victory_points() as i16,
        ];
        UnifiedSearchSample {
            state: self.true_state.clone(),
            pub_history,
            history_tracker: if self.cfg.enc_v21 {
                Some(self.root_history.clone())
            } else {
                None
            },
            options: self.root_options.clone(),
            pi_prior: res.pi_prior.clone(),
            pi_imp: res.pi_imp.clone(),
            cand_q: res.cand_q.clone(),
            cand_se_crn: res.cand_se_crn.clone(),
            cand_mask: res.cand_mask.clone(),
            q_root: res.q_root,
            chosen_idx: res.chosen_idx as i32,
            greedy_idx: res.greedy_idx as i32,
            was_searched: u8::from(res.searched),
            was_override: u8::from(res.searched && res.chosen_idx != res.greedy_idx),
            was_full_pcr: u8::from(was_full_pcr),
            frame_kind,
            turn_pp,
            turn_idx,
            seat,
            map_id,
            model_id,
            game_id,
            deal_seed,
            decision_seq,
            cur_appeal,
            cur_cons,
            cur_vp,
            z_win_search: f32::NAN,
            z_mgn_search: f32::NAN,
            inc_aux_12: [0.0f32; 12],
            inc_aux_valid: 0,
        }
    }
}

/// Agent specification for `V8H2HRunner` — supports true-CRN H2H across `V8`, `MacroSearch`
/// (`v43_fast` & `v43_titan`), and `Greedy`!
#[derive(Copy, Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum V8AgentSpec {
    V8(V8Config),
    Macro(MacroConfig),
    Greedy {
        enc_v20: bool,
        enc_v21: bool,
        collect_history: bool,
        v18_housing: bool,
        max_seats: usize,
    },
}

impl V8AgentSpec {
    #[inline]
    pub fn enc_v20(&self) -> bool {
        match *self {
            V8AgentSpec::V8(c) => c.enc_v20,
            V8AgentSpec::Macro(c) => c.enc_v20,
            V8AgentSpec::Greedy { enc_v20, .. } => enc_v20,
        }
    }

    #[inline]
    pub fn enc_v21(&self) -> bool {
        match *self {
            V8AgentSpec::V8(c) => c.enc_v21,
            V8AgentSpec::Macro(_) => false,
            V8AgentSpec::Greedy { enc_v21, .. } => enc_v21,
        }
    }

    #[inline]
    pub fn collect_history(&self) -> bool {
        match *self {
            V8AgentSpec::V8(c) => c.collect_history,
            V8AgentSpec::Macro(c) => c.collect_history,
            V8AgentSpec::Greedy { collect_history, .. } => collect_history,
        }
    }

    #[inline]
    pub fn v18_housing(&self) -> bool {
        match *self {
            V8AgentSpec::V8(c) => c.v18_housing || c.enc_v20,
            V8AgentSpec::Macro(c) => c.v18_housing || c.enc_v20,
            V8AgentSpec::Greedy {
                v18_housing,
                enc_v20,
                ..
            } => v18_housing || enc_v20,
        }
    }

    #[inline]
    pub fn max_seats(&self) -> usize {
        match *self {
            V8AgentSpec::V8(c) => c.max_seats,
            V8AgentSpec::Macro(c) => c.max_seats,
            V8AgentSpec::Greedy { max_seats, .. } => max_seats,
        }
    }
}

/// Symmetric per-side telemetry for `V8H2HRunner` (honest CB-2/CB-3 NN call accounting).
#[derive(Default, Clone, Debug)]
pub struct V8SideTelemetry {
    pub decisions: u64,
    pub searches: u64,
    pub overrides: u64,
    pub root_pol_states: u64,
    pub joint_leaf_states: u64,
    pub rollout_pol_states: u64,
    pub rollout_val_states: u64,
    pub terminal_leaves: u64,
    pub total_leaves: u64,
    pub subtree_reuses: u64,
    pub reused_visits: u64,
    pub timed_out_decisions: u64,
    pub pac_early_stops: u64,
    pub full_pcr_searches: u64,
    pub fast_pcr_searches: u64,
}

#[derive(Clone, Debug, Default)]
pub struct V8Telemetry {
    pub side_a: V8SideTelemetry,
    pub side_b: V8SideTelemetry,
}

/// Packed batch output from `V8H2HRunner::next_batch` / `SingleV8Runner::next_batch`.
pub struct V8EncodedBatch {
    pub model_id: u8,
    pub kind: V8BatchKind,
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub enc_cfg: EncodeConfig,
    pub enc_v20: bool,
    pub enc_v21: bool,
    pub v21_slabs: Option<EncodedBatchV21Slabs>,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub v20_global: Vec<f32>,
    pub pub_history: Vec<f32>,
    pub priv_sets: Vec<i16>,
    pub priv_positions: Vec<f32>,
    pub priv_scalars: Vec<f32>,
    pub option_words: Vec<i16>,
    pub option_cards: Vec<i16>,
    pub option_numbers: Vec<f32>,
    pub option_cell_ids: Vec<u8>,
    pub option_packed_slots: Vec<i16>,
    pub option_build_cat: Vec<u8>,
    pub counts: Vec<i32>,
    pub owner: Vec<i32>,
    pub score_centers: Vec<f32>,
    pub side_counts: (usize, usize),
}

enum V8SlotMode {
    GreedyWait {
        model_id: u8,
        opts: Vec<ActionKey>,
    },
    V8Wait {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<GumbelIsMcts>,
        was_full_pcr: bool,
    },
    MacroWait {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<MacroSearch>,
    },
    Finished,
}

struct V8Slot {
    game_id: i32,
    seed: u64,
    seat_a: u8,
    state: GameState,
    rng: GameRng,
    pcr_rng: GameRng,
    knowledge: [PublicKnowledgeTracker; N_PLAYERS],
    history: PublicHistoryTracker,
    break_tracker: BreakIncomeTracker,
    reuse_cache: [Option<V8ReuseCache>; N_PLAYERS],
    decisions: u32,
    tel: [V8SideTelemetry; 2],
    pending_unified: Vec<UnifiedSearchSample>,
    mode: V8SlotMode,
}

impl V8Slot {
    fn step_real(&mut self, opt: &ActionKey, data: &GameData) {
        let actor = engine::to_move(&self.state);
        let snap = PublicPreSnap::capture(&self.state, actor);
        let evs = public_events::capture_public_events(|| {
            engine::step_trusted(&mut self.state, opt, data);
        });
        self.history
            .record_public_action_snap(actor, &snap, opt, &self.state, data);
        for tk in &mut self.knowledge {
            tk.observe_all(&evs);
        }
        self.break_tracker.observe_events(self.decisions, &evs);
    }

    fn setup_next_decision(
        &mut self,
        specs: [V8AgentSpec; 2],
        export_cfg: V8ExportConfig,
        data: &GameData,
    ) {
        if self.decisions >= MAX_V8_DECISIONS {
            backfill_unified_samples(&mut self.pending_unified, &self.state, &self.break_tracker);
            self.mode = V8SlotMode::Finished;
            return;
        }
        let history = &mut self.history;
        let state = &mut self.state;
        let (opts, evs) = public_events::capture_public_events_ret(|| {
            while !state.over {
                let opts = engine::legal_options(state, data);
                if opts.len() != 1 {
                    return opts;
                }
                let a = engine::to_move(state);
                let snap = PublicPreSnap::capture(state, a);
                engine::step_trusted(state, &opts[0], data);
                history.record_public_action_snap(a, &snap, &opts[0], state, data);
            }
            Vec::new()
        });
        for tk in &mut self.knowledge {
            tk.observe_all(&evs);
        }
        self.break_tracker.observe_events(self.decisions, &evs);
        if self.state.over || opts.is_empty() {
            backfill_unified_samples(&mut self.pending_unified, &self.state, &self.break_tracker);
            self.mode = V8SlotMode::Finished;
            return;
        }
        let actor = engine::to_move(&self.state);
        let model_id: u8 = if actor == self.seat_a { 0 } else { 1 };
        match specs[model_id as usize] {
            V8AgentSpec::Greedy { .. } => {
                self.mode = V8SlotMode::GreedyWait { model_id, opts };
            }
            V8AgentSpec::V8(vcfg) => {
                let (eff_cfg, was_full_pcr) = if export_cfg.pcr_enabled {
                    let is_open_upg = self
                        .state
                        .stack
                        .last()
                        .is_some_and(is_pcr_opening_or_upgrade);
                    let p_full = if is_open_upg {
                        export_cfg.pcr_p_full_opening
                    } else {
                        export_cfg.pcr_p_full_mid
                    };
                    let take_full = if p_full >= 1.0 {
                        true
                    } else if p_full <= 0.0 {
                        false
                    } else {
                        let u = (self.pcr_rng.randrange(1 << 24) as f32) / ((1u32 << 24) as f32);
                        u < p_full
                    };
                    if take_full {
                        (vcfg, true)
                    } else {
                        (
                            export_cfg
                                .pcr_fast_v8_cfg
                                .unwrap_or_else(|| V8Config::pcr_a1_fast_from(vcfg)),
                            false,
                        )
                    }
                } else {
                    (vcfg, true)
                };
                let cache_ref = self.reuse_cache[actor as usize].take();
                let search = GumbelIsMcts::start(
                    &self.state,
                    opts.clone(),
                    eff_cfg,
                    Some(&self.knowledge[actor as usize]),
                    self.history.clone(),
                    cache_ref.as_ref(),
                    &mut self.rng,
                    data,
                );
                self.mode = V8SlotMode::V8Wait {
                    model_id,
                    opts,
                    search: Box::new(search),
                    was_full_pcr,
                };
            }
            V8AgentSpec::Macro(mcfg) => {
                let mut h_arr = [0.0f32; PUB_HISTORY_DIM];
                self.history.encode_for_actor(actor, &self.state, &mut h_arr);
                let search = MacroSearch::start_with_knowledge_and_tracker(
                    &self.state,
                    opts.clone(),
                    mcfg,
                    Some(&self.knowledge[actor as usize]),
                    h_arr,
                    Some(&self.history),
                    data,
                );
                self.mode = V8SlotMode::MacroWait {
                    model_id,
                    opts,
                    search: Box::new(search),
                };
            }
        }
    }
}

/// Batched true-CRN H2H & Role A1 PCR self-play runner supporting `V8`, `MacroSearch` (`v43_fast` /
/// `v43_titan`), and `Greedy`.
pub struct V8H2HRunner {
    specs: [V8AgentSpec; 2],
    slots: Vec<V8Slot>,
    pool: rayon::ThreadPool,
    max_batch_size: usize,
    merge_same_model: bool,
    pending_key: Option<(u8, V8BatchKind)>,
    pending_targets: Vec<(usize, usize)>,
    pending_counts: Vec<usize>,
    queue_wait_age: [[u32; 4]; 2],
    last_served_model: u8,
    export_cfg: V8ExportConfig,
    completed_unified: VecDeque<UnifiedSearchSample>,
    unified_resident: Arc<AtomicUsize>,
}

impl V8H2HRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: V8AgentSpec,
        spec_b: V8AgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        export_cfg: V8ExportConfig,
        data: &GameData,
    ) -> Self {
        let a_maps: &[MapId] = if a_map_pool.is_empty() {
            &[MapId::Map0]
        } else {
            a_map_pool
        };
        let mut seed_to_idx: HashMap<u64, usize> = HashMap::new();
        let pair_maps: Vec<(MapId, MapId)> = games
            .iter()
            .map(|&(seed, _)| {
                let next_idx = seed_to_idx.len();
                let idx = *seed_to_idx.entry(seed).or_insert(next_idx);
                let am = a_maps[idx % a_maps.len()];
                let bm = if b_map_pool.is_empty() {
                    am
                } else {
                    b_map_pool[idx % b_map_pool.len()]
                };
                (am, bm)
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
            .expect("failed to build v8 h2h rayon pool");
        let specs = [spec_a, spec_b];
        let slots: Vec<V8Slot> = pool.install(|| {
            games
                .par_iter()
                .enumerate()
                .map(|(gi, &(seed, seat_a))| {
                    let (am, bm) = pair_maps[gi];
                    let seat_maps_arr = if seat_a == 0 { [am, bm] } else { [bm, am] };
                    let (state, init_evs) = public_events::capture_public_events_ret(|| {
                        engine::new_game_with_seat_maps(seed, seat_maps_arr, data, use_py_rng)
                    });
                    let mut knowledge = [
                        PublicKnowledgeTracker::new_for_players(0, N_PLAYERS as u8),
                        PublicKnowledgeTracker::new_for_players(1, N_PLAYERS as u8),
                    ];
                    for tk in &mut knowledge {
                        tk.observe_all(&init_evs);
                    }
                    // RT-63: strict CRN deal seed (NO `^ gi`) => exact A/A 0.000 VP parity!
                    let rng =
                        GameRng::fast(det_base_seed ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let pcr_rng = GameRng::fast(
                        det_base_seed
                            ^ 0xA22_0008u64
                            ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                    );
                    let mut sl = V8Slot {
                        game_id: gi as i32,
                        seed,
                        seat_a,
                        state,
                        rng,
                        pcr_rng,
                        knowledge,
                        history: PublicHistoryTracker::new(),
                        break_tracker: BreakIncomeTracker::default(),
                        reuse_cache: [None, None],
                        decisions: 0,
                        tel: [V8SideTelemetry::default(), V8SideTelemetry::default()],
                        pending_unified: Vec::new(),
                        mode: V8SlotMode::Finished,
                    };
                    sl.setup_next_decision(specs, export_cfg, data);
                    sl
                })
                .collect()
        });
        Self {
            specs,
            slots,
            pool,
            max_batch_size: max_batch_size.max(1),
            merge_same_model: false,
            pending_key: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
            queue_wait_age: [[0; 4]; 2],
            last_served_model: 1,
            export_cfg,
            completed_unified: VecDeque::new(),
            unified_resident: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn set_merge_same_model(&mut self, enable: bool) {
        self.merge_same_model = enable;
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.mode, V8SlotMode::Finished))
    }

    pub fn unified_sample_count(&self) -> usize {
        self.completed_unified.len()
    }

    fn slot_pending_key(sl: &V8Slot) -> Option<(u8, V8BatchKind)> {
        match &sl.mode {
            V8SlotMode::Finished => None,
            V8SlotMode::GreedyWait { model_id, .. } => Some((*model_id, V8BatchKind::RootPolicy)),
            V8SlotMode::V8Wait {
                model_id, search, ..
            } => search.pending_kind().map(|k| (*model_id, k)),
            V8SlotMode::MacroWait {
                model_id, search, ..
            } => search.pending_kind().map(|mk| {
                let k = match mk {
                    MacroBatchKind::PolicyOnly => V8BatchKind::RolloutPolicy,
                    MacroBatchKind::ValueOnly => V8BatchKind::RolloutLeafValue,
                    MacroBatchKind::PolicyAndValue => V8BatchKind::JointLeaf,
                    MacroBatchKind::RootBelief => V8BatchKind::RootPolicy,
                };
                (*model_id, k)
            }),
        }
    }

    fn select_next_queue(&mut self) -> Option<(u8, V8BatchKind)> {
        let mut counts = [[0usize; 4]; 2];
        for sl in &self.slots {
            if let Some((mid, k)) = Self::slot_pending_key(sl) {
                let m = if self.merge_same_model { 0 } else { mid as usize };
                counts[m][k as usize] += 1;
            }
        }
        let mut best: Option<(u8, V8BatchKind)> = None;
        let mut best_score = 0usize;
        for m in 0..2 {
            for k in 0..4 {
                let c = counts[m][k];
                if c == 0 {
                    self.queue_wait_age[m][k] = 0;
                    continue;
                }
                let age = self.queue_wait_age[m][k] as usize;
                let fairness = if (m as u8) != self.last_served_model { 1 } else { 0 };
                let score = c + age * 4 + fairness;
                if score > best_score {
                    best_score = score;
                    best = Some((
                        m as u8,
                        match k {
                            0 => V8BatchKind::RootPolicy,
                            1 => V8BatchKind::JointLeaf,
                            2 => V8BatchKind::RolloutPolicy,
                            _ => V8BatchKind::RolloutLeafValue,
                        },
                    ));
                }
            }
        }
        if let Some((bm, bk)) = best {
            for m in 0..2 {
                for k in 0..4 {
                    if counts[m][k] > 0 {
                        if m == bm as usize && k == bk as usize {
                            self.queue_wait_age[m][k] = 0;
                        } else {
                            self.queue_wait_age[m][k] = self.queue_wait_age[m][k].saturating_add(1);
                        }
                    }
                }
            }
            self.last_served_model = bm;
        }
        best
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<V8EncodedBatch> {
        // First auto-complete any V8 slots whose search finished synchronously (e.g. reuse+skip)
        self.advance_sync_done(data);
        let (target_model, kind) = self.select_next_queue()?;
        let spec = self.specs[target_model as usize];
        let enc_v20 = spec.enc_v20();
        let enc_v21 = spec.enc_v21();
        let enc_cfg = EncodeConfig {
            max_seats: spec.max_seats(),
            privileged: kind.needs_privileged(),
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: spec.v18_housing(),
        };

        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut v21_hists: Vec<Option<&PublicHistoryTracker>> = Vec::new();
        let mut targets: Vec<(usize, usize)> = Vec::new();
        let mut counts_usize: Vec<usize> = Vec::new();
        let mut pub_history: Vec<f32> = Vec::new();
        let mut score_centers: Vec<f32> = Vec::new();
        let mut side_a_n = 0usize;
        let mut side_b_n = 0usize;

        let mut tmp_v8: Vec<(usize, &GameState, &[ActionKey], &PublicHistoryTracker, f32)> =
            Vec::new();
        let zero_hist = [0.0f32; PUB_HISTORY_DIM];
        let empty_opts: [ActionKey; 0] = [];

        for (si, sl) in self.slots.iter().enumerate() {
            if items.len() >= self.max_batch_size {
                break;
            }
            let Some((mid, sk)) = Self::slot_pending_key(sl) else {
                continue;
            };
            let eff_m = if self.merge_same_model { 0 } else { mid };
            if eff_m != target_model || sk != kind {
                continue;
            }
            let rem = self.max_batch_size - items.len();
            match &sl.mode {
                V8SlotMode::GreedyWait { opts, .. } => {
                    let mut h = [0.0f32; PUB_HISTORY_DIM];
                    let act = engine::to_move(&sl.state);
                    sl.history.encode_for_actor(act, &sl.state, &mut h);
                    items.push((&sl.state, opts.as_slice()));
                    v21_hists.push(Some(&sl.history));
                    targets.push((si, 0));
                    counts_usize.push(opts.len());
                    pub_history.extend_from_slice(&h);
                    score_centers.push(0.0);
                    if mid == 0 {
                        side_a_n += 1;
                    } else {
                        side_b_n += 1;
                    }
                }
                V8SlotMode::V8Wait { search, .. } => {
                    tmp_v8.clear();
                    search.collect_pending(kind, &mut tmp_v8);
                    for &(ji, st, opts, hist, sc) in tmp_v8.iter().take(rem) {
                        let mut h = [0.0f32; PUB_HISTORY_DIM];
                        let act = if st.over { 0 } else { engine::to_move(st) };
                        hist.encode_for_actor(act, st, &mut h);
                        items.push((st, opts));
                        v21_hists.push(Some(hist));
                        targets.push((si, ji));
                        counts_usize.push(opts.len());
                        pub_history.extend_from_slice(&h);
                        score_centers.push(sc);
                        if mid == 0 {
                            side_a_n += 1;
                        } else {
                            side_b_n += 1;
                        }
                    }
                }
                V8SlotMode::MacroWait { search, .. } => {
                    let before = items.len();
                    if kind == V8BatchKind::RolloutPolicy {
                        search.collect_pending_policy_with_hist(
                            si,
                            &mut items,
                            &mut targets,
                            &mut counts_usize,
                            Some(&mut pub_history),
                            &zero_hist,
                            self.max_batch_size,
                        );
                        let added = items.len() - before;
                        v21_hists.resize(v21_hists.len() + added, Some(&sl.history));
                        score_centers.resize(score_centers.len() + added, 0.0);
                        if mid == 0 {
                            side_a_n += added;
                        } else {
                            side_b_n += added;
                        }
                    } else if kind == V8BatchKind::RolloutLeafValue {
                        search.collect_pending_value_with_hist(
                            si,
                            &empty_opts,
                            &mut items,
                            &mut targets,
                            &mut counts_usize,
                            Some(&mut pub_history),
                            &zero_hist,
                            &mut score_centers,
                            self.max_batch_size,
                        );
                        let added = items.len() - before;
                        v21_hists.resize(v21_hists.len() + added, Some(&sl.history));
                        if mid == 0 {
                            side_a_n += added;
                        } else {
                            side_b_n += added;
                        }
                    }
                }
                V8SlotMode::Finished => {}
            }
        }

        let b = items.len();
        if b == 0 {
            return None;
        }
        let batch = encode_v8_items(
            target_model,
            kind,
            &items,
            &v21_hists,
            enc_cfg,
            enc_v20,
            enc_v21,
            pub_history,
            score_centers,
            (side_a_n, side_b_n),
            &self.pool,
            data,
        );
        self.pending_key = Some((target_model, kind));
        self.pending_targets = targets;
        self.pending_counts = counts_usize;
        Some(batch)
    }

    fn advance_sync_done(&mut self, data: &GameData) {
        let specs = self.specs;
        let export_cfg = self.export_cfg;
        let unified_resident = Arc::clone(&self.unified_resident);
        for sl in &mut self.slots {
            loop {
                let done_v8 = matches!(
                    &sl.mode,
                    V8SlotMode::V8Wait { search, .. } if search.is_done()
                );
                if !done_v8 {
                    break;
                }
                let (m_id, res, chosen, is_full_pcr, sample_opt) = match &mut sl.mode {
                    V8SlotMode::V8Wait {
                        model_id,
                        opts,
                        search,
                        was_full_pcr,
                    } => {
                        let m_id = *model_id;
                        let is_full = *was_full_pcr;
                        let res = search.take_result().expect("v8 done");
                        let chosen = opts[res.chosen_idx].clone();
                        let sample_opt = if export_cfg.record_unified
                            && (export_cfg.unified_seat_mask & (1u8 << m_id)) != 0
                            && opts.len() > 1
                            && try_reserve_cap_v8(&unified_resident, export_cfg.unified_max_samples)
                        {
                            let mut h = [0.0f32; PUB_HISTORY_DIM];
                            sl.history
                                .encode_for_actor(search.actor, &sl.state, &mut h);
                            Some(search.build_unified_sample(
                                &res,
                                h,
                                is_full,
                                sl.game_id,
                                sl.seed,
                                m_id,
                                sl.decisions,
                            ))
                        } else {
                            None
                        };
                        (m_id, res, chosen, is_full, sample_opt)
                    }
                    _ => unreachable!(),
                };
                if let Some(smp) = sample_opt {
                    sl.pending_unified.push(smp);
                }
                record_v8_tel(&mut sl.tel[m_id as usize], &res, is_full_pcr);
                let act = engine::to_move(&sl.state);
                sl.reuse_cache[act as usize] = res.next_reuse_cache;
                sl.step_real(&chosen, data);
                sl.decisions += 1;
                sl.setup_next_decision(specs, export_cfg, data);
            }
            if export_cfg.record_unified
                && matches!(sl.mode, V8SlotMode::Finished)
                && !sl.pending_unified.is_empty()
            {
                self.completed_unified.extend(sl.pending_unified.drain(..));
            }
        }
    }

    /// Submit NN outputs for the pending batch (`logits` `[M]`, `values` `[B]`, optional `aq` `[M]`).
    pub fn submit_evals(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aq: Option<&[f32]>,
        data: &GameData,
    ) -> Result<(), String> {
        let Some((_, kind)) = self.pending_key.take() else {
            return Err("submit_evals called with no pending V8 batch".into());
        };
        let b = self.pending_targets.len();
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(b);
        let mut cursor = 0usize;
        for &cnt in &self.pending_counts {
            offsets.push((cursor, cnt));
            cursor += cnt;
        }
        if kind.needs_options() && logits.len() != cursor {
            return Err(format!(
                "logits len {} != expected {} for {:?}",
                logits.len(),
                cursor,
                kind
            ));
        }
        if kind.needs_privileged() && values.len() != b {
            return Err(format!(
                "values len {} != expected {} for {:?}",
                values.len(),
                b,
                kind
            ));
        }
        if let Some(aq_s) = aq {
            if aq_s.len() != cursor {
                return Err(format!("aq len {} != expected {}", aq_s.len(), cursor));
            }
        }

        let mut slot_evals: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.slots.len()];
        for (pos, &(si, ji)) in self.pending_targets.iter().enumerate() {
            slot_evals[si].push((ji, pos));
        }
        let specs = self.specs;
        let export_cfg = self.export_cfg;
        let unified_resident = Arc::clone(&self.unified_resident);

        self.pool.install(|| {
            self.slots.par_iter_mut().enumerate().for_each(|(si, sl)| {
                if slot_evals[si].is_empty() {
                    return;
                }
                match &mut sl.mode {
                    V8SlotMode::GreedyWait { model_id, opts } => {
                        let m_id = *model_id;
                        let (_, pos) = slot_evals[si][0];
                        let (st, cnt) = offsets[pos];
                        let lg = &logits[st..st + cnt];
                        let best = (0..cnt)
                            .max_by(|&a, &b| lg[a].total_cmp(&lg[b]).then_with(|| b.cmp(&a)))
                            .unwrap_or(0);
                        let chosen = opts[best].clone();
                        sl.tel[m_id as usize].decisions += 1;
                        sl.tel[m_id as usize].root_pol_states += 1;
                        sl.step_real(&chosen, data);
                        sl.decisions += 1;
                        sl.setup_next_decision(specs, export_cfg, data);
                    }
                    V8SlotMode::V8Wait {
                        model_id,
                        opts,
                        search,
                        was_full_pcr,
                    } => {
                        let m_id = *model_id;
                        let is_full = *was_full_pcr;
                        match kind {
                            V8BatchKind::RootPolicy => {
                                let (_, pos) = slot_evals[si][0];
                                let (st, cnt) = offsets[pos];
                                search.apply_root_policy(&logits[st..st + cnt], &mut sl.rng, data);
                            }
                            V8BatchKind::JointLeaf => {
                                for &(ji, pos) in &slot_evals[si] {
                                    let (st, cnt) = offsets[pos];
                                    let aq_slice = aq.map(|s| &s[st..st + cnt]);
                                    search.apply_joint_leaf(
                                        ji,
                                        &logits[st..st + cnt],
                                        values[pos],
                                        aq_slice,
                                        data,
                                    );
                                }
                                search.after_wave_update(data);
                            }
                            V8BatchKind::RolloutPolicy => {
                                for &(ji, pos) in &slot_evals[si] {
                                    let (st, cnt) = offsets[pos];
                                    search.apply_rollout_policy(ji, &logits[st..st + cnt], data);
                                }
                                search.after_wave_update(data);
                            }
                            V8BatchKind::RolloutLeafValue => {
                                for &(ji, pos) in &slot_evals[si] {
                                    search.apply_rollout_value(ji, values[pos]);
                                }
                                search.after_wave_update(data);
                            }
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("v8 done");
                            if export_cfg.record_unified
                                && (export_cfg.unified_seat_mask & (1u8 << m_id)) != 0
                                && opts.len() > 1
                                && try_reserve_cap_v8(
                                    &unified_resident,
                                    export_cfg.unified_max_samples,
                                )
                            {
                                let mut h = [0.0f32; PUB_HISTORY_DIM];
                                sl.history
                                    .encode_for_actor(search.actor, &sl.state, &mut h);
                                sl.pending_unified.push(search.build_unified_sample(
                                    &res,
                                    h,
                                    is_full,
                                    sl.game_id,
                                    sl.seed,
                                    m_id,
                                    sl.decisions,
                                ));
                            }
                            let chosen = opts[res.chosen_idx].clone();
                            record_v8_tel(&mut sl.tel[m_id as usize], &res, is_full);
                            let act = engine::to_move(&sl.state);
                            sl.reuse_cache[act as usize] = res.next_reuse_cache;
                            sl.step_real(&chosen, data);
                            sl.decisions += 1;
                            sl.setup_next_decision(specs, export_cfg, data);
                        }
                    }
                    V8SlotMode::MacroWait {
                        model_id,
                        opts,
                        search,
                    } => {
                        let m_id = *model_id;
                        if kind == V8BatchKind::RolloutPolicy {
                            sl.tel[m_id as usize].rollout_pol_states += slot_evals[si].len() as u64;
                            if let Some(MacroBatchKind::PolicyOnly) = search.pending_kind() {
                                if search.is_waiting_root_policy() {
                                    let (_, pos) = slot_evals[si][0];
                                    let (st, cnt) = offsets[pos];
                                    search.apply_root_policy(
                                        &logits[st..st + cnt],
                                        &mut sl.rng,
                                        data,
                                    );
                                } else if search.is_waiting_macro_sub_policy() {
                                    for &(ji, pos) in &slot_evals[si] {
                                        let (st, cnt) = offsets[pos];
                                        search.apply_macro_sub_policy(ji, &logits[st..st + cnt]);
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                } else {
                                    for &(ji, pos) in &slot_evals[si] {
                                        let (st, cnt) = offsets[pos];
                                        search.apply_rollout_policy(
                                            ji,
                                            &logits[st..st + cnt],
                                            data,
                                        );
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                            }
                        } else if kind == V8BatchKind::RolloutLeafValue {
                            sl.tel[m_id as usize].rollout_val_states += slot_evals[si].len() as u64;
                            for &(ji, pos) in &slot_evals[si] {
                                search.apply_leaf_value(ji, values[pos], data);
                            }
                            search.after_batch_update(&mut sl.rng, data);
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("macro done");
                            let chosen = opts[res.chosen_idx].clone();
                            sl.tel[m_id as usize].decisions += 1;
                            if res.searched {
                                sl.tel[m_id as usize].searches += 1;
                                if res.chosen_idx != res.greedy_idx {
                                    sl.tel[m_id as usize].overrides += 1;
                                }
                            }
                            sl.tel[m_id as usize].terminal_leaves += res.terminal_leaves as u64;
                            sl.tel[m_id as usize].total_leaves += res.total_leaves as u64;
                            sl.step_real(&chosen, data);
                            sl.decisions += 1;
                            sl.setup_next_decision(specs, export_cfg, data);
                        }
                    }
                    V8SlotMode::Finished => {}
                }
            });
        });

        self.advance_sync_done(data);
        Ok(())
    }

    pub fn drain_unified_batch(
        &mut self,
        max_samples: Option<usize>,
        data: &GameData,
    ) -> UnifiedSearchDrainBatch {
        let mask = self.export_cfg.unified_seat_mask;
        let spec = if (mask & 0b01) != 0 {
            self.specs[0]
        } else {
            self.specs[1]
        };
        let enc_v20 = spec.enc_v20();
        let enc_cfg = EncodeConfig {
            max_seats: spec.max_seats(),
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: spec.v18_housing(),
        };
        let avail = self.completed_unified.len();
        let take_n = max_samples.map_or(avail, |m| m.min(avail));
        let mut samples = Vec::with_capacity(take_n);
        for _ in 0..take_n {
            if let Some(s) = self.completed_unified.pop_front() {
                samples.push(s);
            }
        }
        let b = samples.len();
        if b > 0 {
            self.unified_resident.fetch_sub(b, Ordering::AcqRel);
        }
        encode_unified_drain_batch_with_v21(samples, enc_cfg, enc_v20, spec.enc_v21(), &self.pool, data)
    }

    pub fn telemetry(&self) -> V8Telemetry {
        let mut t = V8Telemetry::default();
        for sl in &self.slots {
            add_v8_tel(&mut t.side_a, &sl.tel[0]);
            add_v8_tel(&mut t.side_b, &sl.tel[1]);
        }
        t
    }

    pub fn results(&self, data: &GameData) -> Vec<MacroGameResult> {
        let _ = data;
        self.slots
            .iter()
            .map(|sl| {
                let (sc_arr, tb_arr, n_p) = state_scores_and_tiebreaks(&sl.state);
                let (outs, mgns, rks) =
                    hybrid_rank_outcomes_and_margins(&sc_arr[..n_p], &tb_arr[..n_p]);
                let scores: SmallVec<[i32; N_PLAYERS]> = sc_arr[..n_p].iter().copied().collect();
                let outcomes: SmallVec<[f32; N_PLAYERS]> = outs[..n_p].iter().copied().collect();
                let margins: SmallVec<[f32; N_PLAYERS]> = mgns[..n_p].iter().copied().collect();
                let ranks: SmallVec<[f32; N_PLAYERS]> = rks[..n_p].iter().copied().collect();
                let winners: Vec<u8> = if sl.state.over {
                    engine::winners(&sl.state).into_iter().collect()
                } else {
                    Vec::new()
                };
                let seat_maps: SmallVec<[MapId; N_PLAYERS]> = (0..n_p)
                    .map(|s| sl.state.map_id_for(s as u8))
                    .collect();
                let seats: SmallVec<[MacroSeatStats; N_PLAYERS]> = (0..n_p)
                    .map(|s| {
                        let pl = &sl.state.players[s];
                        MacroSeatStats {
                            score: scores[s],
                            turns: pl.turns_taken,
                            final_appeal: pl.appeal,
                            final_cons: pl.conservation,
                            upgrades_mask: pl.upgraded,
                            enclosure_sizes: [0; 5],
                            pavilion_cnt: 0,
                            kiosk_cnt: 0,
                            special_bldg_cnt: 0,
                            animals_played: 0,
                            sponsors_played: 0,
                            projects_supported: pl.projects_supported() as u16,
                            first_proj_turn: 0,
                            first_upg_turn: 0,
                            first_upg_taken: 255,
                            turn10_appeal: 0,
                            turn10_cons: 0,
                            break2_turn: 0,
                            break2_appeal: 0,
                            break2_cons: 0,
                        }
                    })
                    .collect();
                MacroGameResult {
                    seed: sl.seed,
                    seat_a: sl.seat_a,
                    n_players: n_p as u8,
                    map_id: sl.state.map_id_for(sl.seat_a),
                    seat_maps,
                    scores,
                    winners,
                    outcomes,
                    margins,
                    ranks,
                    decisions: sl.decisions,
                    truncated: !sl.state.over,
                    seats,
                }
            })
            .collect()
    }
}

/// Interactive single-move `Arkos-Search v8` runner with persistent `CB-4` intra-turn subtree reuse
/// and `VL = 2..4` intra-world GPU batching (Axis B `18793/18796` GPU & 6-core CPU).
pub struct SingleV8Runner {
    cfg: V8Config,
    pool: rayon::ThreadPool,
    max_batch_size: usize,
    reuse_cache: Option<V8ReuseCache>,
    search: Option<GumbelIsMcts>,
    rng: GameRng,
    pending_kind: Option<V8BatchKind>,
    pending_jobs: Vec<usize>,
    pending_counts: Vec<usize>,
}

impl SingleV8Runner {
    pub fn new(cfg: V8Config, det_seed: u64, num_threads: usize, max_batch_size: usize) -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.max(1))
            .build()
            .expect("failed to build single v8 rayon pool");
        Self {
            cfg,
            pool,
            max_batch_size: max_batch_size.max(1),
            reuse_cache: None,
            search: None,
            rng: GameRng::fast(det_seed),
            pending_kind: None,
            pending_jobs: Vec::new(),
            pending_counts: Vec::new(),
        }
    }

    pub fn clear_reuse_cache(&mut self) {
        self.reuse_cache = None;
    }

    pub fn can_reuse_for(&self, state: &GameState, actor: u8, opts: &[ActionKey]) -> bool {
        self.reuse_cache
            .as_ref()
            .is_some_and(|c| c.can_reuse(state, actor, opts))
    }

    pub fn start_move(
        &mut self,
        state: &GameState,
        opts: Vec<ActionKey>,
        knowledge: Option<&PublicKnowledgeTracker>,
        history: PublicHistoryTracker,
        data: &GameData,
    ) {
        let cache = self.reuse_cache.take();
        let search = GumbelIsMcts::start(
            state,
            opts,
            self.cfg,
            knowledge,
            history,
            cache.as_ref(),
            &mut self.rng,
            data,
        );
        self.search = Some(search);
        self.pending_kind = None;
    }

    pub fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        if let Some(ref mut s) = self.search {
            s.set_elapsed_ms_override(ms);
        }
    }

    pub fn is_done(&self) -> bool {
        self.search.as_ref().is_none_or(GumbelIsMcts::is_done)
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<V8EncodedBatch> {
        let s = self.search.as_ref()?;
        let kind = s.pending_kind()?;
        let enc_v20 = self.cfg.enc_v20;
        let enc_v21 = self.cfg.enc_v21;
        let enc_cfg = EncodeConfig {
            max_seats: self.cfg.max_seats,
            privileged: kind.needs_privileged(),
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.cfg.v18_housing || enc_v20,
        };
        let mut tmp: Vec<(usize, &GameState, &[ActionKey], &PublicHistoryTracker, f32)> = Vec::new();
        s.collect_pending(kind, &mut tmp);
        if tmp.is_empty() {
            return None;
        }
        tmp.truncate(self.max_batch_size);
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(tmp.len());
        let mut v21_hists: Vec<Option<&PublicHistoryTracker>> = Vec::with_capacity(tmp.len());
        let mut job_ids: Vec<usize> = Vec::with_capacity(tmp.len());
        let mut counts_u: Vec<usize> = Vec::with_capacity(tmp.len());
        let mut pub_history: Vec<f32> = Vec::with_capacity(tmp.len() * PUB_HISTORY_DIM);
        let mut score_centers: Vec<f32> = Vec::with_capacity(tmp.len());
        for (ji, st, opts, hist, sc) in tmp {
            let mut h = [0.0f32; PUB_HISTORY_DIM];
            let act = if st.over { 0 } else { engine::to_move(st) };
            hist.encode_for_actor(act, st, &mut h);
            items.push((st, opts));
            v21_hists.push(Some(hist));
            job_ids.push(ji);
            counts_u.push(opts.len());
            pub_history.extend_from_slice(&h);
            score_centers.push(sc);
        }
        let b = items.len();
        let batch = encode_v8_items(
            0,
            kind,
            &items,
            &v21_hists,
            enc_cfg,
            enc_v20,
            enc_v21,
            pub_history,
            score_centers,
            (b, 0),
            &self.pool,
            data,
        );
        self.pending_kind = Some(kind);
        self.pending_jobs = job_ids;
        self.pending_counts = counts_u;
        Some(batch)
    }

    pub fn submit_evals(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aq: Option<&[f32]>,
        data: &GameData,
    ) -> Result<(), String> {
        let Some(kind) = self.pending_kind.take() else {
            return Err("SingleV8Runner::submit_evals called with no pending batch".into());
        };
        let Some(ref mut s) = self.search else {
            return Err("SingleV8Runner has no active search".into());
        };
        let mut cursor = 0usize;
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(self.pending_counts.len());
        for &c in &self.pending_counts {
            offsets.push((cursor, c));
            cursor += c;
        }
        match kind {
            V8BatchKind::RootPolicy => {
                let (st, cnt) = offsets[0];
                s.apply_root_policy(&logits[st..st + cnt], &mut self.rng, data);
            }
            V8BatchKind::JointLeaf => {
                for (pos, &ji) in self.pending_jobs.iter().enumerate() {
                    let (st, cnt) = offsets[pos];
                    let aq_s = aq.map(|a| &a[st..st + cnt]);
                    s.apply_joint_leaf(ji, &logits[st..st + cnt], values[pos], aq_s, data);
                }
                s.after_wave_update(data);
            }
            V8BatchKind::RolloutPolicy => {
                for (pos, &ji) in self.pending_jobs.iter().enumerate() {
                    let (st, cnt) = offsets[pos];
                    s.apply_rollout_policy(ji, &logits[st..st + cnt], data);
                }
                s.after_wave_update(data);
            }
            V8BatchKind::RolloutLeafValue => {
                for (pos, &ji) in self.pending_jobs.iter().enumerate() {
                    s.apply_rollout_value(ji, values[pos]);
                }
                s.after_wave_update(data);
            }
        }
        Ok(())
    }

    pub fn take_result(&mut self) -> Option<V8SearchResult> {
        let mut res = self.search.as_mut()?.take_result()?;
        self.reuse_cache = res.next_reuse_cache.take();
        Some(res)
    }
}

#[inline]
fn try_reserve_cap_v8(counter: &AtomicUsize, cap: usize) -> bool {
    if cap == 0 {
        return false;
    }
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            if cur < cap {
                Some(cur + 1)
            } else {
                None
            }
        })
        .is_ok()
}

fn record_v8_tel(dst: &mut V8SideTelemetry, res: &V8SearchResult, was_full_pcr: bool) {
    dst.decisions += 1;
    if res.searched {
        dst.searches += 1;
        if res.chosen_idx != res.greedy_idx {
            dst.overrides += 1;
        }
        if was_full_pcr {
            dst.full_pcr_searches += 1;
        } else {
            dst.fast_pcr_searches += 1;
        }
    }
    dst.root_pol_states += res.root_pol_states;
    dst.joint_leaf_states += res.joint_leaf_states;
    dst.rollout_pol_states += res.rollout_pol_states;
    dst.rollout_val_states += res.rollout_val_states;
    dst.terminal_leaves += res.terminal_leaves;
    dst.total_leaves += res.total_leaves;
    if res.subtree_reused {
        dst.subtree_reuses += 1;
        dst.reused_visits += res.reused_visits;
    }
    if res.timed_out {
        dst.timed_out_decisions += 1;
    }
    if res.pac_early_stopped {
        dst.pac_early_stops += 1;
    }
}

fn add_v8_tel(dst: &mut V8SideTelemetry, src: &V8SideTelemetry) {
    dst.decisions += src.decisions;
    dst.searches += src.searches;
    dst.overrides += src.overrides;
    dst.root_pol_states += src.root_pol_states;
    dst.joint_leaf_states += src.joint_leaf_states;
    dst.rollout_pol_states += src.rollout_pol_states;
    dst.rollout_val_states += src.rollout_val_states;
    dst.terminal_leaves += src.terminal_leaves;
    dst.total_leaves += src.total_leaves;
    dst.subtree_reuses += src.subtree_reuses;
    dst.reused_visits += src.reused_visits;
    dst.timed_out_decisions += src.timed_out_decisions;
    dst.pac_early_stops += src.pac_early_stops;
    dst.full_pcr_searches += src.full_pcr_searches;
    dst.fast_pcr_searches += src.fast_pcr_searches;
}

#[allow(clippy::too_many_arguments)]
fn encode_v8_items(
    model_id: u8,
    kind: V8BatchKind,
    items: &[(&GameState, &[ActionKey])],
    v21_hists: &[Option<&PublicHistoryTracker>],
    enc_cfg: EncodeConfig,
    enc_v20: bool,
    enc_v21: bool,
    pub_history: Vec<f32>,
    score_centers: Vec<f32>,
    side_counts: (usize, usize),
    pool: &rayon::ThreadPool,
    data: &GameData,
) -> V8EncodedBatch {
    let b = items.len();
    let need_opts = kind.needs_options();
    let need_priv = kind.needs_privileged();
    let total_options: usize = if need_opts {
        items.iter().map(|(_, o)| o.len()).sum()
    } else {
        0
    };
    if enc_v21 {
        let empty: [ActionKey; 0] = [];
        let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = items
            .iter()
            .enumerate()
            .map(|(i, &(st, opts))| {
                let h = v21_hists.get(i).copied().flatten();
                (st, h, if need_opts { opts } else { &empty[..] })
            })
            .collect();
        let slabs = pool.install(|| encode_batch_v21_slabs(&v21_items, need_priv, None, data));
        let pack_len = slabs.pack_len;
        return V8EncodedBatch {
            model_id,
            kind,
            batch_size: b,
            total_options: slabs.total_options,
            pack_len,
            enc_cfg,
            enc_v20: false,
            enc_v21: true,
            v21_slabs: Some(slabs),
            scalars: Vec::new(),
            context: Vec::new(),
            packed_card_ids: Vec::new(),
            packed_set_extras: Vec::new(),
            packed_slot_kind: Vec::new(),
            maps_dyn: Vec::new(),
            maps_bid: Vec::new(),
            v20_global: Vec::new(),
            pub_history: Vec::new(),
            priv_sets: Vec::new(),
            priv_positions: Vec::new(),
            priv_scalars: Vec::new(),
            option_words: Vec::new(),
            option_cards: Vec::new(),
            option_numbers: Vec::new(),
            option_cell_ids: Vec::new(),
            option_packed_slots: Vec::new(),
            option_build_cat: Vec::new(),
            counts: Vec::new(),
            owner: Vec::new(),
            score_centers,
            side_counts,
        };
    }
    let mut pack_len = 1usize;
    for (st, _) in items {
        pack_len = pack_len.max(count_present_set_slots(st));
    }
    pack_len = pack_len.clamp(1, enc_cfg.n_set_slots());

    let n_sc = enc_cfg.total_scalars();
    let se_stride = enc_cfg.set_extra_stride_v20(enc_v20);
    let map_dyn_len = enc_cfg.max_seats * EV::N_CELLS * enc_cfg.cell_feature_stride_v20(enc_v20);
    let opt_num_stride = enc_cfg.option_numbers_stride_v20(enc_v20);

    let mut scalars = vec![0.0f32; b * n_sc];
    let mut context = vec![0i16; b * 2];
    let mut packed_card_ids = vec![0i16; b * pack_len];
    let mut packed_set_extras = vec![0.0f32; b * pack_len * se_stride];
    let mut packed_slot_kind = vec![0u8; b * pack_len];
    let mut maps_dyn = vec![0u8; b * map_dyn_len];
    let mut maps_bid = vec![0i16; b * enc_cfg.max_seats];
    let mut v20_global = if enc_v20 {
        vec![0.0f32; b * EV::V20_GLOBAL_DIM]
    } else {
        Vec::new()
    };
    let need_priv = kind.needs_privileged();
    let mut priv_sets = if need_priv {
        vec![0i16; b * EV::PRIV_SLOTS]
    } else {
        Vec::new()
    };
    let mut priv_positions = if need_priv {
        vec![0.0f32; b * EV::PRIV_SLOTS]
    } else {
        Vec::new()
    };
    let mut priv_scalars = if need_priv {
        vec![0.0f32; b * EV::PRIV_SCALARS]
    } else {
        Vec::new()
    };

    let need_opts = kind.needs_options();
    let mut option_words = if need_opts {
        vec![0i16; total_options * 3]
    } else {
        Vec::new()
    };
    let mut option_cards = if need_opts {
        vec![0i16; total_options * 5]
    } else {
        Vec::new()
    };
    let mut option_numbers = if need_opts {
        vec![0.0f32; total_options * opt_num_stride]
    } else {
        Vec::new()
    };
    let mut option_cell_ids = if need_opts {
        vec![0u8; total_options * EV::MAX_OPTION_CELLS]
    } else {
        Vec::new()
    };
    let mut option_packed_slots = if need_opts {
        vec![0i16; total_options * 5]
    } else {
        Vec::new()
    };
    let mut option_build_cat = if need_opts {
        vec![0u8; total_options]
    } else {
        Vec::new()
    };
    let mut counts = if need_opts {
        vec![0i32; b]
    } else {
        Vec::new()
    };
    let mut owner = if need_opts {
        vec![0i32; total_options]
    } else {
        Vec::new()
    };

    {
        let mut sb = PackedStateBuffers {
            scalars: &mut scalars,
            context: &mut context,
            packed_card_ids: &mut packed_card_ids,
            packed_set_extras: &mut packed_set_extras,
            packed_slot_kind: &mut packed_slot_kind,
            maps_dyn: &mut maps_dyn,
            maps_bid: &mut maps_bid,
            priv_sets: if need_priv {
                Some(&mut priv_sets)
            } else {
                None
            },
            priv_positions: if need_priv {
                Some(&mut priv_positions)
            } else {
                None
            },
            priv_scalars: if need_priv {
                Some(&mut priv_scalars)
            } else {
                None
            },
        };
        let vg_opt = if enc_v20 {
            Some(v20_global.as_mut_slice())
        } else {
            None
        };
        if need_opts {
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
            pool.install(|| {
                encode_batch_packed_v20_into(items, enc_cfg, enc_v20, data, &mut sb, Some(&mut ob), vg_opt)
            })
            .expect("v8 packed encode buffers sized exactly");
        } else {
            pool.install(|| {
                encode_batch_packed_v20_into(items, enc_cfg, enc_v20, data, &mut sb, None, vg_opt)
            })
            .expect("v8 packed value encode buffers sized exactly");
        }
    }

    V8EncodedBatch {
        model_id,
        kind,
        batch_size: b,
        total_options,
        pack_len,
        enc_cfg,
        enc_v20,
        enc_v21: false,
        v21_slabs: None,
        scalars,
        context,
        packed_card_ids,
        packed_set_extras,
        packed_slot_kind,
        maps_dyn,
        maps_bid,
        v20_global,
        pub_history,
        priv_sets,
        priv_positions,
        priv_scalars,
        option_words,
        option_cards,
        option_numbers,
        option_cell_ids,
        option_packed_slots,
        option_build_cat,
        counts,
        owner,
        score_centers,
        side_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::effects as E;
    use arknova_core::ids::CardId;

    fn dummy_logits(n: usize) -> Vec<f32> {
        (0..n).map(|i| -0.1 * (i as f32)).collect()
    }

    #[test]
    fn cb4_hidden_reveal_epoch_invalidates_reuse_on_search_deck_misses_reveal_and_reshuffle() {
        let gd = game_data();
        let st = engine::new_game_with_map(20351001, MapId::Map0, gd, false);
        let opts = engine::legal_options(&st, gd);
        let actor = engine::to_move(&st);
        let cfg = V8Config {
            num_worlds: 4,
            opening_worlds: 4,
            sims_per_world: 8,
            enable_subtree_reuse: true,
            ..V8Config::default()
        };
        let mut runner = SingleV8Runner::new(cfg, 12345, 2, 64);
        runner.start_move(&st, opts.clone(), None, PublicHistoryTracker::new(), gd);
        while let Some(batch) = runner.next_batch(gd) {
            let lg = dummy_logits(batch.total_options);
            let vs = vec![0.05f32; batch.batch_size];
            runner.submit_evals(&lg, &vs, None, gd).unwrap();
        }
        let res = runner.take_result().expect("v8 done");
        assert!(res.searched);
        assert!(runner.reuse_cache.is_some());

        // 1. SearchDeckMisses with UNCHANGED deck.len() MUST increment hidden_reveal_epoch & block reuse!
        let mut st_miss = st.clone();
        let len_before = st_miss.deck.len();
        let epoch_before = st_miss.hidden_reveal_epoch;
        // Predicate that matches no card => 0 hits, all popped misses pushed back to bottom (deck.len() unchanged!)
        E::search_deck(&mut st_miss, actor, |_| false, false);
        assert_eq!(
            st_miss.deck.len(),
            len_before,
            "0-hit search_deck preserves deck.len()!"
        );
        assert!(
            st_miss.hidden_reveal_epoch > epoch_before,
            "CB-4: SearchDeckMisses MUST increment hidden_reveal_epoch!"
        );
        assert!(
            !runner.can_reuse_for(&st_miss, actor, &opts),
            "CB-4: reuse MUST be invalidated after SearchDeckMisses!"
        );

        // 2. DeckReshuffled (via empty deck + discard) MUST increment hidden_reveal_epoch & block reuse!
        let mut st_shuf = st.clone();
        let ep0 = st_shuf.hidden_reveal_epoch;
        let drained: Vec<CardId> = std::mem::take(&mut st_shuf.deck);
        st_shuf.discard.extend(drained);
        let _ = E::draw_from_deck(&mut st_shuf);
        assert!(
            st_shuf.hidden_reveal_epoch >= ep0 + 2,
            "CB-4: DeckReshuffled + DeckPopped MUST increment hidden_reveal_epoch!"
        );
        assert!(!runner.can_reuse_for(&st_shuf, actor, &opts));

        // 3. RevealAllHand (via mark_hidden_reveal / event) & probing_venom immunity
        let mut st_probe = st.clone();
        let ep_p = st_probe.hidden_reveal_epoch;
        st_probe.probing_venom = true;
        public_events::mark_hidden_reveal(&mut st_probe);
        assert_eq!(
            st_probe.hidden_reveal_epoch, ep_p,
            "probing_venom must NEVER mutate hidden_reveal_epoch"
        );
        st_probe.probing_venom = false;
        public_events::mark_hidden_reveal(&mut st_probe);
        assert_eq!(st_probe.hidden_reveal_epoch, ep_p + 1);
        assert!(!runner.can_reuse_for(&st_probe, actor, &opts));
    }

    #[test]
    fn v8_aa_mirror_true_crn_zero_vp_and_h_roll_bridge_and_unified_drain() {
        let gd = game_data();
        for h_roll in [0i32, 2i32] {
            let cfg = V8Config {
                num_worlds: 2,
                opening_worlds: 2,
                endgame_worlds: 2,
                sims_per_world: 4,
                max_considered: 3,
                opening_max_cands: 4,
                action_draft_expand_all: false,
                min_visits_per_phase: 1,
                h_roll_turns: h_roll,
                h_roll_max_steps: 12,
                ..V8Config::default()
            };
            let export_cfg = V8ExportConfig {
                record_unified: h_roll == 0,
                pcr_enabled: h_roll == 0,
                pcr_p_full_opening: 1.0,
                pcr_p_full_mid: 0.5,
                ..V8ExportConfig::default()
            };
            let games = vec![(20351010u64, 0u8), (20351010u64, 1u8)];
            let mut runner = V8H2HRunner::new(
                &games,
                &[MapId::Map0],
                &[MapId::Map0],
                V8AgentSpec::V8(cfg),
                V8AgentSpec::V8(cfg),
                20351010,
                2,
                128,
                false,
                export_cfg,
                gd,
            );
            let mut saw_joint = false;
            let mut saw_roll_pol = false;
            while let Some(batch) = runner.next_batch(gd) {
                if batch.kind == V8BatchKind::JointLeaf {
                    saw_joint = true;
                }
                if batch.kind == V8BatchKind::RolloutPolicy {
                    saw_roll_pol = true;
                }
                // Deterministic hash-like logits independent of hidden info
                let lg: Vec<f32> = (0..batch.total_options)
                    .map(|i| {
                        let w0 = batch.option_words[i * 3] as f32;
                        let w1 = batch.option_words[i * 3 + 1] as f32;
                        0.001 * w0 - 0.0007 * w1
                    })
                    .collect();
                let vs: Vec<f32> = (0..batch.batch_size)
                    .map(|i| (batch.scalars[i * batch.enc_cfg.total_scalars()] * 0.01).clamp(-0.9, 0.9))
                    .collect();
                runner.submit_evals(&lg, &vs, None, gd).unwrap();
            }
            assert!(runner.is_done());
            assert!(saw_joint);
            if h_roll > 0 {
                assert!(saw_roll_pol, "HR-1 H_roll>0 must dispatch RolloutPolicy (CB-3)");
            } else {
                assert!(!saw_roll_pol, "H_roll==0 must NOT dispatch RolloutPolicy");
            }
            let res = runner.results(gd);
            assert_eq!(res.len(), 2);
            assert!(!res[0].truncated && !res[1].truncated);
            // Exact A/A true-CRN mirror parity: swapped-seat margins MUST cancel to 0!
            let m0 = res[0].scores[res[0].seat_a as usize] - res[0].scores[1 - res[0].seat_a as usize];
            let m1 = res[1].scores[res[1].seat_a as usize] - res[1].scores[1 - res[1].seat_a as usize];
            assert_eq!(
                m0 + m1,
                0,
                "A/A true-CRN mirror must yield exact 0 paired VP (m0={m0}, m1={m1}, h_roll={h_roll})"
            );
            if h_roll == 0 {
                assert!(runner.unified_sample_count() > 0);
                let db = runner.drain_unified_batch(Some(64), gd);
                assert!(db.batch_size > 0);
                assert_eq!(db.inc_aux_12.len(), db.batch_size * 12);
                assert!(db.z_win_search.iter().all(|z| z.is_finite()));
                // Verify opening/upgrade frames had was_full_pcr == 1
                for i in 0..db.batch_size {
                    if matches!(db.frame_kind[i], 1 | 2 | 3 | 4 | 7) {
                        assert_eq!(db.was_full_pcr[i], 1);
                    }
                }
            }
        }
    }

    #[test]
    fn macro_pcr_a0_unified_drain_and_aa_zero_vp() {
        use crate::macro_search::{MacroExportConfig, MacroH2HRunner, MacroPcrExportConfig, UnifiedAgentSpec};
        let data = game_data();
        let base = MacroConfig {
            num_worlds: 2,
            opening_worlds: 2,
            endgame_worlds: 2,
            max_cands: 3,
            opening_max_cands: 4,
            horizon_turns: 2,
            opening_horizon_turns: 2,
            max_rollout_steps: 16,
            opp_reply_cands: 1,
            me_next_cands: 1,
            verify_extra_worlds: 0,
            verify_stage3_worlds: 0,
            build_per_bucket: 2,
            v6_setup_funnel: true,
            v6_setup_stage1_cands: 4,
            v6_setup_stage1_worlds: 2,
            v6_setup_stage1_horizon: 2,
            v6_setup_stage2_cands: 2,
            v6_setup_stage2_horizon: 2,
            use_public_info_v2: true,
            use_privileged_value: true,
            enc_v20: true,
            ..MacroConfig::default()
        };
        let mut fast = base;
        fast.num_worlds = 1;
        fast.opening_worlds = 1;
        fast.max_cands = 2;

        let pcr = MacroPcrExportConfig {
            record_unified: true,
            unified_seat_mask: 0b11,
            unified_max_samples: 4096,
            unified_beta_imp: 18.0,
            unified_se_floor: 0.025,
            pcr_enabled: true,
            pcr_p_full_opening: 1.0,
            pcr_p_full_mid: 0.30,
            pcr_fast_cfg: Some(fast),
        };

        let games = vec![(91003u64, 0u8), (91003u64, 1u8)];
        let spec = UnifiedAgentSpec::Macro(base);
        let mut runner = MacroH2HRunner::new_with_maps_export_and_pcr(
            &games,
            &[MapId::Map0],
            &[],
            spec,
            spec,
            20261225,
            1,
            256,
            false,
            MacroExportConfig::default(),
            pcr,
            data,
        );
        runner.set_merge_same_model(true).unwrap();
        let mut steps = 0usize;
        while let Some((_mid, kind, b)) = runner.next_batch_v20(data) {
            steps += 1;
            let n = b.base.batch_size;
            let tot = b.base.total_options;
            let logits = if kind == MacroBatchKind::ValueOnly {
                Vec::new()
            } else {
                vec![0.0f32; tot]
            };
            let values = if kind == MacroBatchKind::PolicyOnly {
                Vec::new()
            } else {
                vec![0.0f32; n]
            };
            runner.submit_evals(&logits, &values, data);
            assert!(steps < 20000);
        }
        let res = runner.results(data);
        assert_eq!(res.len(), 2);
        let a_vp0 = res[0].scores[res[0].seat_a as usize] - res[0].scores[1 - res[0].seat_a as usize];
        let a_vp1 = res[1].scores[res[1].seat_a as usize] - res[1].scores[1 - res[1].seat_a as usize];
        assert_eq!(a_vp0 + a_vp1, 0, "Regime A0 MacroPcr A/A mirror MUST achieve exact 0.000 VP paired diff!");
        assert!(runner.unified_sample_count() > 0);
        let batch = runner.drain_unified_batch(Some(64), data);
        assert!(batch.batch_size > 0);
        assert_eq!(batch.inc_aux_12.len(), batch.batch_size * 12);
        for &v in &batch.inc_aux_12 {
            assert!(v.is_finite());
        }
        // Opening/upgrade frames (kind 1,2,3,4,7) MUST have was_full_pcr == 1 when p_full_opening == 1.0
        for i in 0..batch.batch_size {
            let fk = batch.frame_kind[i];
            if matches!(fk, 1 | 2 | 3 | 4 | 7) {
                assert_eq!(batch.was_full_pcr[i], 1, "opening/upgrade frame kind {fk} must draw full PCR");
            }
        }
    }

    #[test]
    fn v8_pac_no_false_stop_on_ties_and_wave1_zero_vl_leak() {
        let data = game_data();
        let mut st = engine::new_game(20269910, data, false);
        for _ in 0..80 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, data);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 3 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let opts = engine::legal_options(&st, data);
        assert!(opts.len() >= 3);
        let cfg = V8Config {
            num_worlds: 8,
            sims_per_world: 17, // 17 % 4 == 1 => triggers wave_iters == 1 tail wave!
            virtual_loss_batch: 4,
            virtual_loss_penalty: 1.0,
            max_considered: 4,
            skip_p1_thresh: 0.999,
            turn_skip_p1_thresh: 0.999,
            add_gumbel_noise: false,
            race_t_stop: 2.5,
            race_min_visits_per_world: 4,
            use_leverage_budget: false,
            h_roll_turns: 0,
            ..V8Config::default()
        };
        let mut det_rng = GameRng::fast(20269911);
        let mut search = GumbelIsMcts::start(
            &st,
            opts,
            cfg,
            None,
            PublicHistoryTracker::default(),
            None,
            &mut det_rng,
            data,
        );
        while !search.is_done() {
            let kind = search.pending_kind().expect("pending kind");
            let job_lens: Vec<(usize, usize)> = {
                let mut items = Vec::new();
                search.collect_pending(kind, &mut items);
                items.into_iter().map(|(ji, _, o, _, _)| (ji, o.len())).collect()
            };
            match kind {
                V8BatchKind::RootPolicy => {
                    search.apply_root_policy(&vec![0.0f32; job_lens[0].1], &mut det_rng, data);
                }
                V8BatchKind::JointLeaf => {
                    // Constant value across every world & candidate -> exact tie (se == 0, mean == 0)!
                    for (ji, olen) in job_lens {
                        search.apply_joint_leaf(ji, &vec![0.0f32; olen], 0.25, None, data);
                    }
                    search.after_wave_update(data);
                }
                _ => unreachable!(),
            }
        }
        // Assert ZERO residual virtual loss on EVERY node in EVERY world after wave_iters == 1!
        for wt in &search.worlds {
            for nd in &wt.nodes {
                assert_eq!(nd.total_vl, 0, "total_vl leaked after wave_iters == 1!");
                for &v in &nd.vl_sums {
                    assert!(v.abs() < 1e-6, "vl_sums leaked: {v}");
                }
                for &c in &nd.vl_counts {
                    assert_eq!(c, 0, "vl_counts leaked: {c}");
                }
            }
        }
        let res = search.take_result().expect("v8 result");
        assert!(
            !res.pac_early_stopped,
            "PAC MUST NOT false-stop on exact ties (`mean == 0, se == 0`)!"
        );
        assert!(
            res.joint_leaf_states >= 8 * 17,
            "Without false PAC abort, all 17 rounds x 8 worlds must execute (got {})",
            res.joint_leaf_states
        );
    }

    #[test]
    fn v8_hroll_stays_active_in_post_crossing_endgame_both_seats() {
        let data = game_data();
        let mut base = engine::new_game(20269912, data, false);
        for _ in 0..80 {
            if base.over {
                break;
            }
            let opts = engine::legal_options(&base, data);
            if matches!(base.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 2 {
                break;
            }
            engine::step_trusted(&mut base, &opts[0], data);
        }
        // Trigger post-crossing endgame (`end_by = Some(0)`) for BOTH Seat 0 and Seat 1 actors!
        for trigger_seat in [0u8, 1u8] {
            let mut st = base.clone();
            st.end_by = Some(trigger_seat);
            st.final_turns = Some(1);
            st.players[0].conservation = 15;
            st.players[0].appeal = 75;
            st.players[1].conservation = 15;
            st.players[1].appeal = 75;
            let opts = engine::legal_options(&st, data);
            let cfg = V8Config {
                num_worlds: 4,
                endgame_worlds: 4,
                sims_per_world: 4,
                max_considered: 2,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                endgame_skip_p1_thresh: 0.999,
                h_roll_turns: 4,
                h_roll_max_steps: 96,
                use_leverage_budget: false,
                ..V8Config::default()
            };
            let mut det_rng = GameRng::fast(20269913 + trigger_seat as u64);
            let mut search = GumbelIsMcts::start(
                &st,
                opts,
                cfg,
                None,
                PublicHistoryTracker::default(),
                None,
                &mut det_rng,
                data,
            );
            assert_eq!(
                search.eff_h_roll, 4,
                "eff_h_roll MUST stay active when end_by = Some({trigger_seat})!"
            );
            while !search.is_done() {
                let kind = search.pending_kind().expect("pending kind");
                let job_lens: Vec<(usize, usize)> = {
                    let mut items = Vec::new();
                    search.collect_pending(kind, &mut items);
                    items.into_iter().map(|(ji, _, o, _, _)| (ji, o.len())).collect()
                };
                match kind {
                    V8BatchKind::RootPolicy => {
                        search.apply_root_policy(&vec![0.0f32; job_lens[0].1], &mut det_rng, data);
                    }
                    V8BatchKind::JointLeaf => {
                        for (ji, olen) in job_lens {
                            search.apply_joint_leaf(ji, &vec![0.0f32; olen], 0.0, None, data);
                        }
                        search.after_wave_update(data);
                    }
                    V8BatchKind::RolloutPolicy => {
                        for (ji, olen) in job_lens {
                            search.apply_rollout_policy(ji, &vec![0.0f32; olen], data);
                        }
                        search.after_wave_update(data);
                    }
                    V8BatchKind::RolloutLeafValue => {
                        for (ji, _) in job_lens {
                            search.apply_rollout_value(ji, 0.0);
                        }
                        search.after_wave_update(data);
                    }
                }
            }
            let res = search.take_result().expect("v8 endgame result");
            assert!(
                res.terminal_leaves > 0,
                "H_roll in post-crossing endgame (end_by=Some({trigger_seat})) MUST reach exact terminal leaves!"
            );
        }
    }
}
