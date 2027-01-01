//! High-Compute Macro-Horizon CRN Multi-World Search (`MacroSearch v4.3 / v10 / v10-MP`) for
//! `Arkos 2.2 Universal` (`2..=4` players, 25 Maps, Marine/Base, Draft/NoDraft, Plan 11 Caves).
//!
//! Features (all strictly 0-bit 6+1-zone zero-leak verified across `2P/3P/4P`):
//! 1. Adaptive uncertainty gating + 13-bucket `ActBuild` candidate stratification (`build_per_bucket >= 1`,
//!    ReptileHouse/Aviary rare-build preservation, optional `v5_build_top2_strat` / `v5_build_exact_dedup`,
//!    and `Axis D-Semantic` sub-frame stratification for `ActAnimals` / `ActAssociation` / `FreeBuild` / `ActCards`)
//! 2. CRN-paired Multi-World determinization (`v4.1` legacy OR Public-Info v2 constrained Hall-safe
//!    determinizer + root `public_hand` sanitization across all opponents) with optional Bayesian
//!    final-card weighting
//! 3. Deep multi-turn lockstep policy rollouts (`H = 2..99` full turns) to clean `Frame::Turn`
//!    boundaries (`Frame::Turn { player: self.actor }` in 3P/4P so `ValueOnly` ALWAYS evaluates
//!    from `self.actor`'s exact perspective with zero invalid `-V(opp)` negation!) or exact
//!    terminal game-over states (`state.over == true`), with `terminal_anchor_mode` (`0/1/2`) and
//!    horizon-gated Soft-Rao-Blackwell terminal anchor ramp + Dynamic Score Center (`last_value_score_centers`)
//! 4. Exact `hybrid_rank_outcomes_and_margins` terminal scoring (`2P/3P/4P`, Marine & Base tiebreaks)
//! 5. Deterministic Compound Turn-Macro Lifting (`expand_turn_macros`: `Turn -> Top-B Sub-Actions`,
//!    100% same-actor so fully active in `2P`, `3P`, AND `4P`!)
//! 6. 2-Ply Adversarial Opponent Counterplay (`opp_reply_cands` + `opp_sub_fork` + T1-4 `piKL`) &
//!    3-Ply Max-Min-Max Follow-up (`me_next_cands` + `me_sub_fork` + Selective 3-Ply) in `2P`
//!    (auto-clamped to clean 1-ply in `3P/4P`)
//! 7. Dual-Point TD(lambda) Trajectory Critic Anchor (`traj_val_turn`, `traj_val_turn2`)
//! 8. Exact Paired-CRN Student-t Finals Verification + Dimensionless PAC Mini-Batching + Top-Two CRN Racing
//! 9. Native `enc_v21` (`Arkos 2.2 Universal` 3-slab + live per-node `PublicHistoryTracker` + segregated
//!    `priv_slab`) AND legacy `v17`/`v18` encoders on BOTH `MacroH2HRunner` (with `merge_same_model`
//!    and RT-71 anti-starvation scheduling) and `SingleMacroRunner` (`MacroSearcher`)

use crate::buckets::{
    act_build_bucket, append_rare_special_build_top1, is_rare_special_build_bucket,
    select_v5_build_candidates_k, stratified_build_candidates_prior_merged,
    stratified_sub_candidates_prior_merged,
};
use crate::endgame::advance_forced;
use crate::gumbel::{is_strategic_frame, GumbelConfig, GumbelSearch};
use crate::ppo_env::{hybrid_rank_outcomes_and_margins, PpoError};
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId, Ruleset, MAX_PLAYERS, PROMO_ALL};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap};
use arknova_core::rng::GameRng;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, Frame, GameConfig, GameState};
use arknova_encode::v17::{
    encode_batch, encode_batch_packed_into, EncodeConfig, EncodedBatch, PackedOptionBuffers,
    PackedStateBuffers,
};
use arknova_encode::v21::{
    encode_batch_v21_slabs, encode_batch_v21_slabs_into, EncodedBatchV21Slabs,
    PackedV21OptionBuffers, PackedV21StateBuffers,
};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::HashMap;

const MAX_EVAL_DECISIONS: u32 = 4000;

#[derive(Copy, Clone, Debug)]
pub struct MacroConfig {
    pub num_worlds: usize,
    pub horizon_turns: i32,
    pub max_rollout_steps: usize,
    pub max_cands: usize,
    pub opening_worlds: usize,
    pub opening_horizon_turns: i32,
    pub opening_max_cands: usize,
    pub endgame_vp_thresh: i32,
    pub endgame_worlds: usize,
    pub endgame_horizon_turns: i32,
    pub skip_p1_thresh: f32,
    pub endgame_skip_p1_thresh: f32,
    pub min_cand_prob: f32,
    /// Max hex-placement candidates retained per `ActBuild` building category bucket (default `1`
    /// for backward `v4.3` parity; set `>= 2` to compare multiple hex sites of the same building).
    pub build_per_bucket: usize,
    /// Axis D-Semantic (default `false`): semantic action stratification on `ActAnimals`,
    /// `ActAssociation`, `FreeBuild`, and `Turn -> Act(Cards)` macro lifting.
    pub semantic_sub_strat: bool,
    pub frame_scope: u8,
    pub prior_weight: f32,
    pub use_privileged_value: bool,
    pub endgame_proj_blend: f32,
    pub halving_first_worlds: usize,
    pub rollout_temp: f32,
    pub v18_housing: bool,
    /// Encoder seat tensor width (`2..=4`; default `4` for Arkos 1.9 Universal).
    pub max_seats: usize,
    pub term_mgn_w: f32,
    pub belief_final_beta: f32,
    pub expand_turn_macros: usize,
    pub opp_reply_cands: usize,
    pub opp_reply_p_thresh: f32,
    pub opp_minimax_w: f32,
    pub traj_val_turn: i32,
    pub traj_val_weight: f32,
    pub me_next_cands: usize,
    pub me_next_p_thresh: f32,
    pub me_max_w: f32,
    pub verify_extra_worlds: usize,
    pub verify_margin: f32,
    pub verify_top_k: usize,
    /// Gen-4: Also fork opponent's uncertain action sub-frame if opponent's Turn was high-confidence (2P only).
    pub opp_sub_fork: bool,
    /// Gen-4: Also fork actor's next-turn uncertain action sub-frame if actor's Turn t+2 was high-confidence (2P only).
    pub me_sub_fork: bool,
    /// Gen-4: Second TD trajectory critic anchor at `root_turns + traj_val_turn2` (`0` = disabled).
    pub traj_val_turn2: i32,
    pub traj_val_weight2: f32,
    /// Gen-4: Paired-CRN Student-t threshold for Adaptive Finals Verification (`0.0` = use scalar `verify_margin`).
    pub verify_t_thresh: f32,
    /// Gen-4.1: Stage-3 Championship Tiebreaker extra CRN worlds for top-2 distinct-root finalists (`0` = disabled).
    pub verify_stage3_worlds: usize,
    /// Gen-4.1: Paired-CRN Student-t threshold to trigger Stage-3 Championship Tiebreaker.
    pub verify_stage3_t_thresh: f32,
    /// Gen-4.1: Optional dedicated skip_p1 threshold on high-leverage Frame::Turn (`0.0` = use `skip_p1_thresh`).
    pub turn_skip_p1_thresh: f32,
    /// Gen-4.2: Terminal trajectory-anchor handling (`0` = v4.1 legacy blend into exact terminal;
    /// `1` = skip anchor blend whenever branch reaches `state.over`;
    /// `2` = disable trajectory anchors completely in endgame + skip anchor when `state.over`).
    pub terminal_anchor_mode: u8,
    /// Gen-4.2: Enable Public-Info v2 (`PublicKnowledgeTracker` + reverse-epoch Hall-safe
    /// `constrained_determinize_v2_with_belief` + root `public_hand` ghost-card sanitization).
    pub use_public_info_v2: bool,
    /// Tier-1 T1-2 (`MacroSearch v4.3`, default OFF = 0): horizon-gated Soft-Rao-Blackwell
    /// terminal anchor ramp (turns post-anchor; `0.0` weight when `end_by.is_some()` at root).
    pub soft_term_anchor_turns: u16,
    /// Tier-1 T1-2 (default OFF = false): KataGo Dynamic Score Center (`root_vp_lead`) on
    /// terminal VP-margin `tanh((final_margin - root_vp_lead) / score_center_scale)`.
    pub dynamic_score_center: bool,
    /// Tier-1 T1-2 (default 20.0): denominator scale for centered terminal margin `tanh`.
    pub score_center_scale: f32,
    /// Legacy A/B toggle (default `false`): when `true`, non-terminal leaves receive `score_center = 0.0`
    /// even when `dynamic_score_center = true`.
    pub legacy_nonterm_score_center_zero: bool,
    /// Tier-1 T1-3 (default OFF = false): mini-batched Top-Two Paired-CRN racing replacing
    /// rigid Stage 2/3 verification blocks while strictly preserving CRN world pairing.
    pub top_two_racing: bool,
    pub race_batch_worlds: u16,
    pub race_t_stop: f32,
    pub race_max_worlds: u16,
    /// Tier-1 T1-4 (default OFF = 0.0, 2P only): log-space `piKL`-Boltzmann soft-min opponent reply
    /// inverse-temperature (`log w_r = ln(max(pi_opp(r), 1e-12)) - eta * Q(w, a, r)`).
    pub opp_pikl_eta: f32,
    /// Track #4 (`M4-Free5`, default OFF = false): on `Frame::Upgrade` and `Frame::UpgradeOrWorker`,
    /// bypass `skip_p1_thresh`, `min_cand_prob`, `max_cands`, and Stage-1 sequential halving so ALL
    /// legal upgrade choices (plus `Worker` if legal, <= 6 options) are evaluated via Paired-CRN rollouts.
    pub force_expand_all_upgrades: bool,
    /// Track #4 (`M4-Free5`, default `-1.0`): optional `prior_weight` override on forced upgrade frames
    /// (`< 0.0` = use `prior_weight * prior_logp.max(-3.5)` floor; `0.0` = strictly prior-free Q ranking).
    pub upgrade_prior_weight: f32,
    /// RT-75: Stage-boundary hard wall-clock budget in milliseconds (`0` = disabled; NEVER breaks CRN mid-batch!).
    pub time_budget_ms: u32,
    /// Opt-in Arkos 2.2 Universal native `enc_v21` 3-slab encoder (`false` default -> `0.00e+00` legacy parity).
    pub enc_v21: bool,
    /// Maintain live per-node `PublicHistoryTracker` across root/sub-probe/rollout branches (auto-enabled by `enc_v21`).
    pub collect_history: bool,
    /// Rollout-only deterministic resolution of pure reward-order / trivial reputation frames (`opts[0]`).
    pub rollout_skip_trivial_frames: bool,
    /// Optional `ActBuild` root Top-2 global prior + cross-bucket stratification & exact 25-map dedup.
    pub v5_build_top2_strat: bool,
    pub v5_build_exact_dedup: bool,
    /// Adaptive relative candidate pruning (`> 0.0`): 3rd+ candidates require `p_i >= cand_min_ratio * p1` (keeps >= 2).
    pub cand_min_ratio: f32,
    /// Adaptive cumulative probability mass cutoff (`(0.0, 1.0]`): stop adding 3rd+ candidates once cum mass >= threshold.
    pub cand_cum_prob: f32,
    /// Optional midgame sub-action frame overrides (`0` / `0.0` / `-1` = inherit).
    pub sub_skip_p1_thresh: f32,
    pub discard_skip_p1_thresh: f32,
    pub sub_horizon_turns: i32,
    pub sub_num_worlds: usize,
    pub sub_opp_reply_cands: i32,
    pub endgame_opp_reply_cands: i32,
    // ---- Upgraded MacroSearch v8 / v10 (ALL default OFF/0/0.0 => exact 0.00e+00 legacy parity!) ----
    /// Dimensionless Paired-CRN PAC early-stop threshold (`t_pure >= macro_pac_t_stop`; `0.0` = OFF).
    pub macro_pac_t_stop: f32,
    /// Hard minimum matched CRN worlds before PAC can early-stop (enforced `.max(8)` when PAC is ON).
    pub macro_pac_min_worlds: usize,
    /// Mini-batch chunk size (in CRN worlds) for Stage-1/2/3 PAC checking (`default 4`, `.max(1)`).
    pub macro_pac_batch_worlds: usize,
    /// Optional world budget trim ONLY for `ActionDraft` & `DiscardFinal` (`0` = OFF; clamped `.max(8)`).
    pub macro_low_roi_worlds: usize,
    /// Per-player turn threshold (`players[actor].turns_taken >= min_turn`) for late-game world boost (`0` = OFF).
    pub macro_late_boost_min_turn: i32,
    /// Extra Stage-1 CRN worlds added on non-endgame high-leverage mid/late frames (`0` = OFF).
    pub macro_late_boost_worlds: usize,
    /// Dimensionless Selective 3-Ply actor follow-up candidates (2P only; `0` or `1` = OFF; `>= 2` enables).
    pub macro_selective_3ply_me_cands: usize,
    /// Per-player turn threshold for Selective 3-Ply (`default 12`).
    pub macro_selective_3ply_min_turn: i32,
    /// Dimensionless `|t_pure(best, runner)| < z` trigger for Selective 3-Ply (`default 1.5`).
    pub macro_selective_3ply_z: f32,
    /// Dedicated 3-ply CRN world count after cleanly resetting Stage-1 accumulators (`default 10`).
    pub macro_selective_3ply_worlds: usize,
}

impl Default for MacroConfig {
    fn default() -> Self {
        Self {
            num_worlds: 16,
            horizon_turns: 4,
            max_rollout_steps: 160,
            max_cands: 6,
            opening_worlds: 24,
            opening_horizon_turns: 6,
            opening_max_cands: 10,
            endgame_vp_thresh: -18,
            endgame_worlds: 24,
            endgame_horizon_turns: 99,
            skip_p1_thresh: 0.92,
            endgame_skip_p1_thresh: 0.985,
            min_cand_prob: 0.015,
            build_per_bucket: 1,
            semantic_sub_strat: false,
            frame_scope: 1,
            prior_weight: 0.01,
            use_privileged_value: true,
            endgame_proj_blend: 0.0,
            halving_first_worlds: 0,
            rollout_temp: 0.0,
            v18_housing: true,
            max_seats: MAX_PLAYERS,
            term_mgn_w: 0.15,
            belief_final_beta: 0.0,
            expand_turn_macros: 0,
            opp_reply_cands: 0,
            opp_reply_p_thresh: 0.85,
            opp_minimax_w: 0.70,
            traj_val_turn: 0,
            traj_val_weight: 0.0,
            me_next_cands: 0,
            me_next_p_thresh: 0.80,
            me_max_w: 0.75,
            verify_extra_worlds: 0,
            verify_margin: 0.08,
            verify_top_k: 3,
            opp_sub_fork: false,
            me_sub_fork: false,
            traj_val_turn2: 0,
            traj_val_weight2: 0.0,
            verify_t_thresh: 0.0,
            verify_stage3_worlds: 0,
            verify_stage3_t_thresh: 0.0,
            turn_skip_p1_thresh: 0.0,
            terminal_anchor_mode: 0,
            use_public_info_v2: false,
            soft_term_anchor_turns: 0,
            dynamic_score_center: false,
            score_center_scale: 20.0,
            legacy_nonterm_score_center_zero: false,
            top_two_racing: false,
            race_batch_worlds: 8,
            race_t_stop: 2.4,
            race_max_worlds: 128,
            opp_pikl_eta: 0.0,
            force_expand_all_upgrades: false,
            upgrade_prior_weight: -1.0,
            time_budget_ms: 0,
            enc_v21: false,
            collect_history: false,
            rollout_skip_trivial_frames: false,
            v5_build_top2_strat: false,
            v5_build_exact_dedup: false,
            cand_min_ratio: 0.0,
            cand_cum_prob: 0.0,
            sub_skip_p1_thresh: 0.0,
            discard_skip_p1_thresh: 0.0,
            sub_horizon_turns: 0,
            sub_num_worlds: 0,
            sub_opp_reply_cands: -1,
            endgame_opp_reply_cands: -1,
            macro_pac_t_stop: 0.0,
            macro_pac_min_worlds: 8,
            macro_pac_batch_worlds: 4,
            macro_low_roi_worlds: 0,
            macro_late_boost_min_turn: 0,
            macro_late_boost_worlds: 0,
            macro_selective_3ply_me_cands: 0,
            macro_selective_3ply_min_turn: 12,
            macro_selective_3ply_z: 1.5,
            macro_selective_3ply_worlds: 10,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MacroBatchKind {
    PolicyOnly,
    ValueOnly,
    PolicyAndValue,
}

#[inline]
fn macro_total_turns(state: &GameState) -> i32 {
    state.players.iter().map(|p| p.turns_taken as i32).sum()
}

#[inline]
fn macro_is_endgame(state: &GameState, vp_thresh: i32) -> bool {
    state.end_by.is_some()
        || state
            .players
            .iter()
            .any(|p| p.victory_points() >= vp_thresh)
}

#[inline]
fn vp_lead_vs_best_opp(state: &GameState, actor: u8) -> f32 {
    let n = state.n_players();
    let my_vp = state.players[actor as usize].victory_points();
    let best_opp = (0..n)
        .filter(|&j| j != actor as usize)
        .map(|j| state.players[j].victory_points())
        .max()
        .unwrap_or(my_vp);
    (my_vp - best_opp) as f32
}

#[inline]
fn is_horizon_turn(state: &GameState, actor: u8) -> bool {
    if state.n_players() == 2 {
        matches!(state.stack.last(), Some(Frame::Turn { .. }))
    } else {
        matches!(state.stack.last(), Some(Frame::Turn { player }) if *player == actor)
    }
}

/// Canonicalize a non-terminal 3P/4P rollout cutoff leaf to `actor`'s perspective so `v17`/`v18`
/// encodes `self.actor` in relative seat 0 without any invalid `-V(opp)` sign negation.
/// Only invoked when `rollout_done == true` (branch is never stepped again).
#[inline]
fn canonicalize_multiseat_leaf(state: &mut GameState, actor: u8) {
    if state.n_players() >= 3 && !state.over && engine::to_move(state) != actor {
        state.stack.clear();
        state.stack.push(Frame::Turn { player: actor });
        state.current = actor;
    }
}

#[inline]
fn is_opening_frame(frame: &Frame) -> bool {
    matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
}

#[inline]
fn is_major_action_frame(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::ActBuild { .. }
            | Frame::ActAnimals { .. }
            | Frame::ActAssociation { .. }
            | Frame::ActSponsors { .. }
            | Frame::ActCards { .. }
            | Frame::DiscardHand { .. }
            | Frame::TakeCard { .. }
            | Frame::FreeBuild { .. }
            | Frame::ConservationTile { .. }
            | Frame::MarineDigging { .. }
    )
}

#[inline]
fn is_forkable_subframe(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::ActBuild { .. }
            | Frame::ActAnimals { .. }
            | Frame::ActAssociation { .. }
            | Frame::ActSponsors { .. }
            | Frame::ActCards { .. }
            | Frame::TakeCard { .. }
    )
}

#[inline]
fn is_trivial_order_frame(frame: &Frame) -> bool {
    matches!(
        frame.kind_str(),
        "marine_reef_order"
            | "marine_project_reward_order"
            | "token"
            | "marine_animals_reputation"
    )
}

#[inline]
fn should_consider_frame(frame: &Frame, scope: u8) -> bool {
    match scope {
        0 => is_strategic_frame(frame),
        1 => is_strategic_frame(frame) || is_major_action_frame(frame),
        2 => !is_trivial_order_frame(frame),
        4 => matches!(frame, Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. }),
        _ => true,
    }
}

#[inline]
fn is_deterministic_macro_subframe(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::ActBuild { .. }
            | Frame::ActAnimals { .. }
            | Frame::ActAssociation { .. }
            | Frame::ActSponsors { .. }
    )
}

#[inline]
fn state_scores_and_tiebreaks(state: &GameState) -> ([i32; MAX_PLAYERS], [u8; MAX_PLAYERS], usize) {
    let n = state.n_players();
    let mut sc = [0i32; MAX_PLAYERS];
    let mut tb = [0u8; MAX_PLAYERS];
    for i in 0..n {
        sc[i] = state
            .scores
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or_else(|| state.players[i].victory_points());
        tb[i] = state.players[i].projects_supported() as u8;
    }
    (sc, tb, n)
}

/// Multi-seat (`2..=4`) terminal value matching `Arkos 1.9 Universal`'s exact
/// `hybrid_rank_outcomes_and_margins` (bit-identical to `v4.3` in 2P, exact `[+1,-0.3,-0.7]` in 3P,
/// exact `[+1,-1/15,-5/15,-9/15]` in 4P, with Marine & Base `projects_supported` tiebreaks).
#[inline]
fn terminal_value_weighted(state: &GameState, actor: u8, mgn_w: f32) -> f32 {
    terminal_value_weighted_centered(state, actor, mgn_w, 0.0, 20.0)
}

/// T1-2 KataGo Dynamic Score Center terminal evaluator (`root_actor` perspective, `2..=4` seats).
#[inline]
fn terminal_value_weighted_centered(
    state: &GameState,
    actor: u8,
    mgn_w: f32,
    score_center: f32,
    score_scale: f32,
) -> f32 {
    debug_assert!(state.over);
    let (sc, tb, n) = state_scores_and_tiebreaks(state);
    let (outcomes, margins, _) = hybrid_rank_outcomes_and_margins(&sc[..n], &tb[..n]);
    let outcome = outcomes[actor as usize];
    let margin = margins[actor as usize];
    let w = mgn_w.clamp(0.0, 1.0);
    let scale = score_scale.max(1.0);
    (1.0 - w) * outcome + w * ((margin - score_center) / scale).tanh()
}

/// T1-4 Numerically stable log-space `piKL`-Boltzmann soft-min opponent reply aggregation:
///   `log w_r = ln(pi_opp(r).max(1e-12)) - eta * Q(w, a, r)` (shifted by max in `f64`).
/// Falls back cleanly to prior-weighted expectation `E_pi[Q]` (or uniform mean if all priors are 0)
/// whenever weights degenerate.
#[inline]
pub(crate) fn pikl_soft_min_opp(replies: &[(f32, f32)], eta: f32) -> f32 {
    if replies.is_empty() {
        return 0.0;
    }
    if replies.len() == 1 {
        return replies[0].1;
    }
    let prior_fallback = || -> f32 {
        let mut wsum = 0.0f64;
        let mut wtot = 0.0f64;
        let mut usum = 0.0f64;
        for &(p, q) in replies {
            let pf = if p.is_finite() && p > 0.0 {
                p as f64
            } else {
                0.0
            };
            let qf = q as f64;
            wsum += pf * qf;
            wtot += pf;
            usum += qf;
        }
        if wtot > 1e-12 {
            (wsum / wtot) as f32
        } else {
            (usum / (replies.len() as f64)) as f32
        }
    };
    if !eta.is_finite() || eta <= 0.0 {
        return prior_fallback();
    }
    let eta64 = eta as f64;
    let mut max_lw = f64::NEG_INFINITY;
    for &(p, q) in replies {
        let p_safe = if p.is_finite() {
            (p as f64).max(1e-12)
        } else {
            1e-12
        };
        let lw = p_safe.ln() - eta64 * (q as f64);
        if !lw.is_finite() {
            return prior_fallback();
        }
        if lw > max_lw {
            max_lw = lw;
        }
    }
    if !max_lw.is_finite() {
        return prior_fallback();
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &(p, q) in replies {
        let p_safe = if p.is_finite() {
            (p as f64).max(1e-12)
        } else {
            1e-12
        };
        let lw = p_safe.ln() - eta64 * (q as f64);
        let w = (lw - max_lw).exp();
        num += w * (q as f64);
        den += w;
    }
    if !den.is_finite() || den <= 1e-30 || !num.is_finite() {
        return prior_fallback();
    }
    (num / den) as f32
}

fn log_softmax_and_probs(logits: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
    let log_sum = sum.ln();
    let log_p: Vec<f32> = logits.iter().map(|&x| (x - m) - log_sum).collect();
    for e in &mut exps {
        *e /= sum;
    }
    (log_p, exps)
}

fn pick_rollout_action(logits: &[f32], temp: f32, rng: &mut GameRng) -> usize {
    if temp <= 1e-4 || logits.len() <= 1 {
        return (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
    }
    let inv_t = 1.0 / temp;
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    let mut weights = Vec::with_capacity(logits.len());
    for &x in logits {
        let w = ((x - m) * inv_t).exp();
        sum += w;
        weights.push(w);
    }
    let u = ((rng.randrange(1 << 24) as f32) / ((1u32 << 24) as f32)) * sum;
    let mut acc = 0.0f32;
    for (i, &w) in weights.iter().enumerate() {
        acc += w;
        if acc >= u {
            return i;
        }
    }
    logits.len() - 1
}

#[derive(Clone, Debug)]
pub struct MacroResult {
    pub chosen_idx: usize,
    pub greedy_idx: usize,
    pub searched: bool,
    pub verified: bool,
    pub frame_kind: &'static str,
    pub cands: Vec<usize>,
    pub cand_scores: Vec<f32>,
    pub terminal_leaves: u32,
    pub total_leaves: u32,
    pub rollout_steps_sum: u32,
    pub macro_pac_early_stops: u64,
    pub macro_selective_3ply_triggers: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MacroPhase {
    NeedRootPolicy,
    NeedMacroSubPolicy,
    RolloutPolicy,
    LeafValue,
    Done,
}

#[inline]
pub(crate) fn step_with_opt_hist(
    state: &mut GameState,
    opt: &ActionKey,
    hist: &mut Option<PublicHistoryTracker>,
    data: &GameData,
) {
    if let Some(h) = hist.as_mut() {
        let actor = engine::to_move(state);
        let snap = PublicPreSnap::capture(state, actor);
        engine::step_trusted(state, opt, data);
        h.record_public_action_snap(actor, &snap, opt, state, data);
    } else {
        engine::step_trusted(state, opt, data);
    }
}

#[inline]
pub(crate) fn is_rollout_auto_trivial(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::MarineReefOrder { .. }
            | Frame::MarineProjectRewardOrder { .. }
            | Frame::MarineAnimalsReputation { .. }
    )
}

pub(crate) fn advance_forced_with_opt_hist(
    state: &mut GameState,
    hist: &mut Option<PublicHistoryTracker>,
    data: &GameData,
) -> Vec<ActionKey> {
    if let Some(h) = hist.as_mut() {
        while !state.over {
            let opts = engine::legal_options(state, data);
            if opts.len() != 1 {
                return opts;
            }
            let actor = engine::to_move(state);
            let snap = PublicPreSnap::capture(state, actor);
            engine::step_trusted(state, &opts[0], data);
            h.record_public_action_snap(actor, &snap, &opts[0], state, data);
        }
        Vec::new()
    } else {
        advance_forced(state, data)
    }
}

/// Rollout-only forced advancement: identical to `advance_forced_with_opt_hist` when
/// `skip_trivial == false`; when `true`, deterministically resolves pure reward-order and
/// trivial reputation frames (`opts[0]`) without incurring a neural policy query.
pub(crate) fn advance_rollout_forced(
    state: &mut GameState,
    hist: &mut Option<PublicHistoryTracker>,
    data: &GameData,
    skip_trivial: bool,
) -> Vec<ActionKey> {
    if !skip_trivial {
        return advance_forced_with_opt_hist(state, hist, data);
    }
    while !state.over {
        let opts = engine::legal_options(state, data);
        if opts.is_empty() {
            return opts;
        }
        let auto_step = opts.len() == 1
            || state
                .stack
                .last()
                .is_some_and(is_rollout_auto_trivial);
        if !auto_step {
            return opts;
        }
        step_with_opt_hist(state, &opts[0], hist, data);
    }
    Vec::new()
}

#[derive(Clone)]
struct MacroCand {
    root_idx: usize,
    sub_opt: Option<ActionKey>,
    prior_logp: f32,
}

struct PendingSubProbe {
    root_idx: usize,
    mid_state: GameState,
    mid_history: Option<PublicHistoryTracker>,
    mid_opts: Vec<ActionKey>,
    done: bool,
}

struct RolloutBranch {
    cand_pos: usize,
    world_id: u32,
    group_id: usize,
    opp_sub_id: usize,
    opp_prior_w: f32,
    me_prior_w: f32,
    opp_forked: bool,
    me_forked: bool,
    state: GameState,
    history: Option<PublicHistoryTracker>,
    opts: Vec<ActionKey>,
    steps: usize,
    rollout_done: bool,
    is_terminal: bool,
    /// 0 = no anchor pending, 1 = anchor1 pending, 2 = anchor2 pending
    pending_anchor: u8,
    anchor1: Option<f32>,
    anchor2: Option<f32>,
    score: Option<f32>,
}

/// Zero-leak CRN Multi-World Macro-Horizon Search (`v4.3 / v10` 2P, `v4.3-MP / v10-MP` 3P-4P) for ONE decision.
pub struct MacroSearch {
    cfg: MacroConfig,
    true_state: GameState,
    knowledge: Option<PublicKnowledgeTracker>,
    /// Live root `PublicHistoryTracker` cloned & stepped inside sub-probe / rollout branches
    /// whenever `cfg.collect_history || cfg.enc_v21` (`RT-04`/`RT-68`: zero frozen-root paradox!).
    root_history: Option<PublicHistoryTracker>,
    actor: u8,
    frame_kind: &'static str,
    root_options: Vec<ActionKey>,
    root_log_priors: Vec<f32>,
    root_probs: Vec<f32>,
    greedy_idx: usize,
    phase: MacroPhase,
    sub_probes: Vec<PendingSubProbe>,
    macro_cands: Vec<MacroCand>,
    root_turns: i32,
    root_vp_lead: f32,
    root_end_triggered: bool,
    target_turns: i32,
    anchor1_turns: i32,
    anchor2_turns: i32,
    total_worlds_target: usize,
    worlds_spawned: usize,
    next_world_id: u32,
    stage: u8,
    verified: bool,
    cand_sums: Vec<f32>,
    cand_cnts: Vec<u32>,
    /// Per-world CRN scores and matching monotonic `world_id`s for each candidate
    /// (enables exact paired-CRN Student-t verification, PAC early-stop, AND Top-Two racing!).
    cand_world_scores: Vec<Vec<f32>>,
    cand_world_ids: Vec<Vec<u32>>,
    /// Distinct-root finalists participating in T1-3 Top-Two Paired-CRN racing.
    race_pool: Vec<usize>,
    race_rounds: u32,
    next_opp_sub_id: usize,
    branches: Vec<RolloutBranch>,
    pending_forks: Vec<RolloutBranch>,
    terminal_leaves: u32,
    total_leaves: u32,
    rollout_steps_sum: u32,
    // Per-decision effective overrides
    eff_opp_reply_cands: usize,
    eff_me_next_cands: usize,
    eff_verify_extra_worlds: usize,
    eff_verify_stage3_worlds: usize,
    // Upgraded MacroSearch v8 / v10 PAC & Selective 3-Ply state (100% inert when OFF)
    macro_pac_active_cands: Vec<usize>,
    macro_stage2_remaining: usize,
    macro_stage3_remaining: usize,
    macro_pac_early_stopped: bool,
    macro_selective_3ply_done: bool,
    macro_selective_3ply_triggered: bool,
    search_start: Option<std::time::Instant>,
    timed_out_stage: u8,
    result: Option<MacroResult>,
}

impl MacroSearch {
    pub fn start(true_state: &GameState, root_options: Vec<ActionKey>, cfg: MacroConfig) -> Self {
        Self::start_inner(true_state.clone(), root_options, cfg, None, None)
    }

    /// Start a `MacroSearch` with optional Public-Info v2 `PublicKnowledgeTracker`.
    pub fn start_with_knowledge(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        data: &GameData,
    ) -> Self {
        Self::start_with_knowledge_and_tracker(
            true_state,
            root_options,
            cfg,
            knowledge,
            None,
            data,
        )
    }

    /// Start a `MacroSearch` with optional Public-Info v2 `PublicKnowledgeTracker` AND live
    /// `PublicHistoryTracker` advanced dynamically across every sub-probe and rollout step.
    pub fn start_with_knowledge_and_tracker(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        mut cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        root_history: Option<&PublicHistoryTracker>,
        data: &GameData,
    ) -> Self {
        let mut root_copy = true_state.clone();
        let kept_pk = if cfg.use_public_info_v2 {
            if let Some(pk) = knowledge {
                let actor = engine::to_move(&root_copy);
                for (opp, pl) in root_copy.players.iter_mut().enumerate() {
                    if opp as u8 != actor {
                        pl.public_hand = pk.sanitized_public_hand_for(opp, data);
                    }
                }
                Some(pk.clone())
            } else {
                None
            }
        } else {
            None
        };
        if cfg.enc_v21 {
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        let kept_hist = if cfg.collect_history || cfg.enc_v21 {
            root_history.cloned()
        } else {
            None
        };
        Self::start_inner(root_copy, root_options, cfg, kept_pk, kept_hist)
    }

    fn start_inner(
        true_state: GameState,
        root_options: Vec<ActionKey>,
        mut cfg: MacroConfig,
        knowledge: Option<PublicKnowledgeTracker>,
        root_history: Option<PublicHistoryTracker>,
    ) -> Self {
        let n_p = true_state.n_players();
        // Auto-clamp ALL 2-player adversarial reply / follow-up branching when `n_players >= 3`
        // (preserving `expand_turn_macros`, which is 100% same-actor!).
        if n_p >= 3 {
            cfg.opp_reply_cands = 0;
            cfg.sub_opp_reply_cands = 0;
            cfg.endgame_opp_reply_cands = 0;
            cfg.opp_pikl_eta = 0.0;
            cfg.opp_sub_fork = false;
            cfg.me_next_cands = 0;
            cfg.me_sub_fork = false;
            cfg.macro_selective_3ply_me_cands = 0;
        }
        if cfg.enc_v21 {
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        let actor = engine::to_move(&true_state);
        let frame_kind = true_state
            .stack
            .last()
            .map(Frame::kind_str)
            .unwrap_or("empty");
        let root_turns = macro_total_turns(&true_state);
        let root_vp_lead = vp_lead_vs_best_opp(&true_state, actor);
        let root_end_triggered = true_state.end_by.is_some();
        let search_start = if cfg.time_budget_ms > 0 {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let eff_opp_reply_cands = cfg.opp_reply_cands;
        let eff_me_next_cands = cfg.me_next_cands;
        let eff_verify_extra_worlds = cfg.verify_extra_worlds;
        let eff_verify_stage3_worlds = cfg.verify_stage3_worlds;
        Self {
            cfg,
            true_state,
            knowledge,
            root_history,
            actor,
            frame_kind,
            root_options,
            root_log_priors: Vec::new(),
            root_probs: Vec::new(),
            greedy_idx: 0,
            phase: MacroPhase::NeedRootPolicy,
            sub_probes: Vec::new(),
            macro_cands: Vec::new(),
            root_turns,
            root_vp_lead,
            root_end_triggered,
            target_turns: root_turns,
            anchor1_turns: 0,
            anchor2_turns: 0,
            total_worlds_target: 0,
            worlds_spawned: 0,
            next_world_id: 0,
            stage: 0,
            verified: false,
            cand_sums: Vec::new(),
            cand_cnts: Vec::new(),
            cand_world_scores: Vec::new(),
            cand_world_ids: Vec::new(),
            race_pool: Vec::new(),
            race_rounds: 0,
            next_opp_sub_id: 0,
            branches: Vec::new(),
            pending_forks: Vec::new(),
            terminal_leaves: 0,
            total_leaves: 0,
            rollout_steps_sum: 0,
            eff_opp_reply_cands,
            eff_me_next_cands,
            eff_verify_extra_worlds,
            eff_verify_stage3_worlds,
            macro_pac_active_cands: Vec::new(),
            macro_stage2_remaining: 0,
            macro_stage3_remaining: 0,
            macro_pac_early_stopped: false,
            macro_selective_3ply_done: false,
            macro_selective_3ply_triggered: false,
            search_start,
            timed_out_stage: 0,
            result: None,
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u32 {
        self.search_start
            .map_or(0, |t| t.elapsed().as_millis().min(u32::MAX as u128) as u32)
    }

    #[inline]
    fn budget_exceeded(&self) -> bool {
        self.cfg.time_budget_ms > 0 && self.elapsed_ms() >= self.cfg.time_budget_ms
    }

    pub fn is_done(&self) -> bool {
        self.phase == MacroPhase::Done
    }

    pub fn take_result(&mut self) -> Option<MacroResult> {
        self.result.take()
    }

    pub fn pending_kind(&self) -> Option<MacroBatchKind> {
        match self.phase {
            MacroPhase::NeedRootPolicy
            | MacroPhase::NeedMacroSubPolicy
            | MacroPhase::RolloutPolicy => Some(MacroBatchKind::PolicyOnly),
            MacroPhase::LeafValue => Some(MacroBatchKind::ValueOnly),
            MacroPhase::Done => None,
        }
    }

    pub fn collect_pending_policy<'a>(
        &'a self,
        slot_idx: usize,
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        cap: usize,
    ) {
        self.collect_pending_policy_with_trackers(
            slot_idx,
            out_items,
            out_targets,
            out_counts,
            None,
            cap,
        );
    }

    pub fn collect_pending_policy_with_trackers<'a>(
        &'a self,
        slot_idx: usize,
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        mut out_trackers: Option<&mut Vec<Option<&'a PublicHistoryTracker>>>,
        cap: usize,
    ) {
        match self.phase {
            MacroPhase::NeedRootPolicy => {
                if out_items.is_empty() || out_items.len() < cap {
                    out_items.push((&self.true_state, self.root_options.as_slice()));
                    out_targets.push((slot_idx, usize::MAX));
                    out_counts.push(self.root_options.len());
                    if let Some(ref mut ot) = out_trackers {
                        ot.push(self.root_history.as_ref());
                    }
                }
            }
            MacroPhase::NeedMacroSubPolicy => {
                for (pi, pr) in self.sub_probes.iter().enumerate() {
                    if !pr.done {
                        if !out_items.is_empty() && out_items.len() >= cap {
                            break;
                        }
                        out_items.push((&pr.mid_state, pr.mid_opts.as_slice()));
                        out_targets.push((slot_idx, pi));
                        out_counts.push(pr.mid_opts.len());
                        if let Some(ref mut ot) = out_trackers {
                            ot.push(pr.mid_history.as_ref());
                        }
                    }
                }
            }
            MacroPhase::RolloutPolicy => {
                for (bi, br) in self.branches.iter().enumerate() {
                    if !br.rollout_done && br.pending_anchor == 0 {
                        if !out_items.is_empty() && out_items.len() >= cap {
                            break;
                        }
                        out_items.push((&br.state, br.opts.as_slice()));
                        out_targets.push((slot_idx, bi));
                        out_counts.push(br.opts.len());
                        if let Some(ref mut ot) = out_trackers {
                            ot.push(br.history.as_ref());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Signed KataGo Dynamic Score Center for a non-terminal leaf evaluated from `to_move(state)`.
    /// Matches terminal leaf `tanh((final_margin - root_vp_lead) / score_center_scale)` identically
    /// even when `apply_leaf_value` negates `-raw_val` for `to_move != actor` in 2P!
    /// On 3P/4P, `is_horizon_turn` and `canonicalize_multiseat_leaf` guarantee `to_move == self.actor`.
    #[inline]
    fn nonterm_score_center_for(&self, state: &GameState) -> f32 {
        if !self.cfg.dynamic_score_center || self.cfg.legacy_nonterm_score_center_zero {
            return 0.0;
        }
        let leaf_actor = if state.over {
            self.actor
        } else {
            engine::to_move(state)
        };
        if leaf_actor == self.actor {
            self.root_vp_lead
        } else {
            -self.root_vp_lead
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_value<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        out_score_centers: &mut Vec<f32>,
        cap: usize,
    ) {
        self.collect_pending_value_with_trackers(
            slot_idx,
            empty_opts,
            out_items,
            out_targets,
            out_counts,
            None,
            out_score_centers,
            cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_value_with_trackers<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        mut out_trackers: Option<&mut Vec<Option<&'a PublicHistoryTracker>>>,
        out_score_centers: &mut Vec<f32>,
        cap: usize,
    ) {
        if self.phase != MacroPhase::LeafValue {
            return;
        }
        for (bi, br) in self.branches.iter().enumerate() {
            if br.pending_anchor > 0
                || (br.rollout_done && br.score.is_none() && !br.is_terminal)
            {
                if !out_items.is_empty() && out_items.len() >= cap {
                    break;
                }
                out_items.push((&br.state, empty_opts));
                out_targets.push((slot_idx, bi));
                out_counts.push(0);
                if let Some(ref mut ot) = out_trackers {
                    ot.push(br.history.as_ref());
                }
                out_score_centers.push(self.nonterm_score_center_for(&br.state));
            }
        }
    }

    #[inline]
    fn blend_with_anchors(&self, base_v: f32, a1: Option<f32>, a2: Option<f32>) -> f32 {
        let w1 = if a1.is_some() {
            self.cfg.traj_val_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w2 = if a2.is_some() {
            self.cfg.traj_val_weight2.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w_sum = w1 + w2;
        if w_sum <= 1e-6 {
            return base_v;
        }
        let (eff_w1, eff_w2, eff_base) = if w_sum >= 0.99 {
            (w1 / w_sum, w2 / w_sum, 0.0)
        } else {
            (w1, w2, 1.0 - w_sum)
        };
        eff_base * base_v + eff_w1 * a1.unwrap_or(0.0) + eff_w2 * a2.unwrap_or(0.0)
    }

    #[inline]
    fn eval_terminal_value(&self, state: &GameState) -> f32 {
        if self.cfg.dynamic_score_center {
            terminal_value_weighted_centered(
                state,
                self.actor,
                self.cfg.term_mgn_w,
                self.root_vp_lead,
                self.cfg.score_center_scale,
            )
        } else {
            terminal_value_weighted(state, self.actor, self.cfg.term_mgn_w)
        }
    }

    #[inline]
    fn blend_terminal_with_anchors(
        &self,
        tv: f32,
        term_turns: i32,
        a1: Option<f32>,
        a2: Option<f32>,
    ) -> f32 {
        if self.cfg.terminal_anchor_mode >= 1 {
            return tv;
        }
        if self.cfg.soft_term_anchor_turns == 0 {
            return self.blend_with_anchors(tv, a1, a2);
        }
        if self.root_end_triggered {
            return tv;
        }
        let denom = self.cfg.soft_term_anchor_turns as f32;
        let w1 = if a1.is_some() && self.anchor1_turns > 0 {
            let post = (term_turns - self.anchor1_turns).max(0) as f32;
            self.cfg.traj_val_weight.clamp(0.0, 1.0) * (post / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w2 = if a2.is_some() && self.anchor2_turns > 0 {
            let post = (term_turns - self.anchor2_turns).max(0) as f32;
            self.cfg.traj_val_weight2.clamp(0.0, 1.0) * (post / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w_sum = w1 + w2;
        if w_sum <= 1e-6 {
            return tv;
        }
        let (eff_w1, eff_w2, eff_base) = if w_sum >= 0.99 {
            (w1 / w_sum, w2 / w_sum, 0.0)
        } else {
            (w1, w2, 1.0 - w_sum)
        };
        eff_base * tv + eff_w1 * a1.unwrap_or(0.0) + eff_w2 * a2.unwrap_or(0.0)
    }

    #[inline]
    fn is_force_upgrade_root(&self) -> bool {
        self.cfg.force_expand_all_upgrades
            && matches!(
                self.true_state.stack.last(),
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
    }

    pub fn apply_root_policy(
        &mut self,
        logits: &[f32],
        det_rng: &mut GameRng,
        data: &GameData,
    ) {
        debug_assert_eq!(self.phase, MacroPhase::NeedRootPolicy);
        let (log_p, probs) = log_softmax_and_probs(logits);
        let greedy = (0..probs.len())
            .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        self.root_log_priors = log_p;
        self.root_probs = probs;
        self.greedy_idx = greedy;

        let n_opts = self.root_options.len();
        let frame = self.true_state.stack.last();
        let is_open = frame.is_some_and(is_opening_frame);
        let is_eg = macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh);
        let is_trivial = frame.is_some_and(is_trivial_order_frame);
        let is_turn_root = matches!(frame, Some(Frame::Turn { .. }));
        let is_force_upg = self.is_force_upgrade_root();
        let is_build = matches!(frame, Some(Frame::ActBuild { .. }));
        let is_discard_hand = matches!(frame, Some(Frame::DiscardHand { .. }));
        let is_midgame_sub = !is_open
            && !is_eg
            && !is_turn_root
            && !is_force_upg
            && !matches!(
                frame,
                Some(
                    Frame::Upgrade { .. }
                        | Frame::UpgradeOrWorker { .. }
                        | Frame::DiscardFinal { .. }
                )
            );
        let frame_ok = if self.cfg.frame_scope == 4 {
            matches!(
                frame,
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
        } else {
            is_open
                || is_force_upg
                || (!is_trivial
                    && (is_eg
                        || frame.is_some_and(|f| should_consider_frame(f, self.cfg.frame_scope))))
        };
        let p1 = self.root_probs[greedy];
        let skip_thresh = if is_open {
            0.995
        } else if is_eg {
            self.cfg.endgame_skip_p1_thresh
        } else if is_discard_hand && self.cfg.discard_skip_p1_thresh > 0.0 {
            self.cfg.discard_skip_p1_thresh
        } else if is_midgame_sub && self.cfg.sub_skip_p1_thresh > 0.0 {
            self.cfg.sub_skip_p1_thresh
        } else if is_turn_root && self.cfg.turn_skip_p1_thresh > 0.0 {
            self.cfg.turn_skip_p1_thresh
        } else {
            self.cfg.skip_p1_thresh
        };

        let greedy_bkt = if is_build {
            act_build_bucket(&self.root_options[greedy])
        } else {
            usize::MAX
        };
        let has_unselected_rare_build = is_build
            && frame_ok
            && skip_thresh > 0.0
            && self.root_options.iter().any(|o| {
                let bkt = act_build_bucket(o);
                is_rare_special_build_bucket(bkt) && bkt != greedy_bkt
            });

        if n_opts <= 1
            || (!is_force_upg && (!frame_ok || (p1 >= skip_thresh && !has_unselected_rare_build)))
        {
            self.finish_greedy();
            return;
        }

        let max_c = if is_force_upg {
            n_opts.max(2)
        } else if is_open {
            self.cfg.opening_max_cands.max(2)
        } else {
            self.cfg.max_cands.max(2)
        };
        let mut cands: Vec<usize> = if is_force_upg {
            let mut all: Vec<usize> = (0..n_opts).collect();
            all.sort_by(|&a, &b| {
                self.root_probs[b]
                    .total_cmp(&self.root_probs[a])
                    .then_with(|| a.cmp(&b))
            });
            all
        } else if is_build {
            let b_per = self.cfg.build_per_bucket.max(1);
            if self.cfg.v5_build_top2_strat || self.cfg.v5_build_exact_dedup {
                let (sel, _removed) = select_v5_build_candidates_k(
                    &self.true_state,
                    self.actor,
                    &self.root_options,
                    &self.root_probs,
                    max_c,
                    self.cfg.min_cand_prob,
                    self.cfg.v5_build_top2_strat,
                    self.cfg.v5_build_exact_dedup,
                    b_per,
                    data,
                );
                sel
            } else {
                let strat_cap = if b_per > 1 { n_opts } else { max_c };
                let strat = stratified_build_candidates_prior_merged(
                    &self.root_options,
                    &self.root_probs,
                    b_per,
                    strat_cap,
                );
                let mut filtered: Vec<usize> = strat
                    .into_iter()
                    .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob * 0.5)
                    .take(max_c)
                    .collect();
                if filtered.len() < 2 {
                    let mut all: Vec<usize> = (0..n_opts).collect();
                    all.sort_by(|&a, &b| {
                        self.root_probs[b]
                            .total_cmp(&self.root_probs[a])
                            .then_with(|| a.cmp(&b))
                    });
                    all.truncate(2.min(n_opts));
                    filtered = all;
                }
                append_rare_special_build_top1(
                    &self.root_options,
                    &self.root_probs,
                    None,
                    &mut filtered,
                );
                filtered
            }
        } else if self.cfg.semantic_sub_strat
            && matches!(
                frame,
                Some(
                    Frame::ActAnimals { .. }
                        | Frame::ActAssociation { .. }
                        | Frame::FreeBuild { .. }
                )
            )
        {
            let fr = frame.unwrap();
            let strat = stratified_sub_candidates_prior_merged(
                fr,
                &self.root_options,
                &self.root_probs,
                2,
                max_c,
            );
            let mut filtered: Vec<usize> = strat
                .iter()
                .copied()
                .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob)
                .collect();
            if filtered.len() < 2 {
                if strat.len() >= 2 {
                    filtered = strat.into_iter().take(2).collect();
                } else {
                    let mut all: Vec<usize> = (0..n_opts).collect();
                    all.sort_by(|&a, &b| {
                        self.root_probs[b]
                            .total_cmp(&self.root_probs[a])
                            .then_with(|| a.cmp(&b))
                    });
                    filtered = all.into_iter().take(2.min(n_opts)).collect();
                }
            }
            filtered
        } else {
            let mut all: Vec<usize> = (0..n_opts).collect();
            all.sort_by(|&a, &b| {
                self.root_probs[b]
                    .total_cmp(&self.root_probs[a])
                    .then_with(|| a.cmp(&b))
            });
            let mut filtered: Vec<usize> = all
                .iter()
                .copied()
                .take(max_c)
                .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob)
                .collect();
            if filtered.len() < 2 {
                filtered = all.into_iter().take(2.min(n_opts)).collect();
            }
            filtered
        };
        if !cands.contains(&greedy) {
            cands.insert(0, greedy);
            if is_build {
                let mut reg_cnt = cands
                    .iter()
                    .filter(|&&ci| {
                        !is_rare_special_build_bucket(act_build_bucket(&self.root_options[ci]))
                    })
                    .count();
                while reg_cnt > max_c {
                    if let Some(pos) = cands.iter().rposition(|&ci| {
                        !is_rare_special_build_bucket(act_build_bucket(&self.root_options[ci]))
                    }) {
                        cands.remove(pos);
                        reg_cnt -= 1;
                    } else {
                        break;
                    }
                }
            } else {
                cands.truncate(max_c);
            }
        }
        // Adaptive relative-ratio & cumulative-mass candidate pruning (strictly inert when OFF;
        // always keeps >= 2 and preserves rare special-build buckets 10/11).
        if !is_force_upg
            && cands.len() > 2
            && (self.cfg.cand_min_ratio > 0.0 || self.cfg.cand_cum_prob > 0.0)
        {
            let min_p_rel = if self.cfg.cand_min_ratio > 0.0 {
                p1 * self.cfg.cand_min_ratio
            } else {
                0.0
            };
            let cum_cap = self.cfg.cand_cum_prob;
            let mut pruned: Vec<usize> = Vec::with_capacity(cands.len());
            let mut cum_p = 0.0f32;
            let mut cum_exceeded = false;
            for (rank, &ci) in cands.iter().enumerate() {
                let keep_rare = is_build
                    && is_rare_special_build_bucket(act_build_bucket(&self.root_options[ci]));
                if rank < 2 || keep_rare {
                    pruned.push(ci);
                    cum_p += self.root_probs[ci];
                } else {
                    if cum_exceeded || (cum_cap > 0.0 && cum_p >= cum_cap) {
                        cum_exceeded = true;
                        if !is_build {
                            break;
                        }
                        continue;
                    }
                    if min_p_rel > 0.0 && self.root_probs[ci] < min_p_rel {
                        continue;
                    }
                    pruned.push(ci);
                    cum_p += self.root_probs[ci];
                }
            }
            cands = pruned;
        }
        if cands.len() <= 1 {
            self.finish_greedy();
            return;
        }

        let (mut k_worlds, h_turns) = if is_open {
            (
                self.cfg.opening_worlds.max(1),
                self.cfg.opening_horizon_turns.max(1),
            )
        } else if is_eg {
            (
                self.cfg.endgame_worlds.max(1),
                self.cfg.endgame_horizon_turns.max(1),
            )
        } else {
            let base_k = if is_midgame_sub && self.cfg.sub_num_worlds > 0 {
                self.cfg.sub_num_worlds
            } else {
                self.cfg.num_worlds
            };
            let base_h = if is_midgame_sub && self.cfg.sub_horizon_turns > 0 {
                self.cfg.sub_horizon_turns
            } else {
                self.cfg.horizon_turns
            };
            (base_k.max(1), base_h.max(1))
        };

        self.eff_opp_reply_cands = if self.true_state.n_players() >= 3 {
            0
        } else if is_eg && self.cfg.endgame_opp_reply_cands >= 0 {
            self.cfg.endgame_opp_reply_cands as usize
        } else if is_midgame_sub && self.cfg.sub_opp_reply_cands >= 0 {
            self.cfg.sub_opp_reply_cands as usize
        } else {
            self.cfg.opp_reply_cands
        };
        self.eff_me_next_cands = if self.true_state.n_players() >= 3 {
            0
        } else {
            self.cfg.me_next_cands
        };
        self.eff_verify_extra_worlds = self.cfg.verify_extra_worlds;
        self.eff_verify_stage3_worlds = self.cfg.verify_stage3_worlds;

        // Upgraded MacroSearch v8 / v10: opt-in frame-aware low-ROI trim & per-player `T >= min_turn` late boost
        let is_low_roi_frame = matches!(
            frame,
            Some(Frame::ActionDraft { .. } | Frame::DiscardFinal { .. })
        );
        if self.cfg.macro_low_roi_worlds > 0 && is_low_roi_frame {
            let cap_w = self.cfg.macro_low_roi_worlds.max(8);
            k_worlds = k_worlds.min(cap_w);
            self.eff_verify_extra_worlds = self.eff_verify_extra_worlds.min(cap_w);
            self.eff_verify_stage3_worlds = 0;
        }
        if self.cfg.macro_late_boost_worlds > 0
            && self.cfg.macro_late_boost_min_turn > 0
            && !is_open
            && !is_eg
            && !is_low_roi_frame
        {
            let turn_pp = self.true_state.players[self.actor as usize].turns_taken as i32;
            let is_high_lev_late = matches!(
                frame,
                Some(
                    Frame::Turn { .. }
                        | Frame::ActBuild { .. }
                        | Frame::Upgrade { .. }
                        | Frame::UpgradeOrWorker { .. }
                        | Frame::ActAnimals { .. }
                        | Frame::ActAssociation { .. }
                        | Frame::ActSponsors { .. }
                        | Frame::ActCards { .. }
                )
            );
            if turn_pp >= self.cfg.macro_late_boost_min_turn && is_high_lev_late {
                k_worlds = k_worlds.saturating_add(self.cfg.macro_late_boost_worlds);
            }
        }

        self.target_turns = self.root_turns + h_turns;
        let disable_eg_anchors = is_eg && self.cfg.terminal_anchor_mode == 2;
        self.anchor1_turns = if !disable_eg_anchors
            && self.cfg.traj_val_turn > 0
            && self.cfg.traj_val_weight > 0.0
            && self.cfg.traj_val_turn < h_turns
        {
            self.root_turns + self.cfg.traj_val_turn
        } else {
            0
        };
        self.anchor2_turns = if !disable_eg_anchors
            && self.cfg.traj_val_turn2 > 0
            && self.cfg.traj_val_weight2 > 0.0
            && self.cfg.traj_val_turn2 < h_turns
            && self.cfg.traj_val_turn2 > self.cfg.traj_val_turn
        {
            self.root_turns + self.cfg.traj_val_turn2
        } else {
            0
        };
        self.total_worlds_target = k_worlds;
        self.worlds_spawned = 0;
        self.stage = 0;

        let is_turn = matches!(frame, Some(Frame::Turn { .. }));
        if is_turn && self.cfg.expand_turn_macros >= 2 {
            let orig_deck_len = self.true_state.deck.len();
            let orig_final_len = self.true_state.final_deck.len();
            self.macro_cands.clear();
            self.sub_probes.clear();
            for &ci in &cands {
                let mut mid = self.true_state.clone();
                let mut mid_hist = self.root_history.clone();
                step_with_opt_hist(&mut mid, &self.root_options[ci], &mut mid_hist, data);
                let mid_opts = advance_forced_with_opt_hist(&mut mid, &mut mid_hist, data);
                let safe_lift = !mid.over
                    && mid_opts.len() >= 2
                    && mid.deck.len() == orig_deck_len
                    && mid.final_deck.len() == orig_final_len
                    && engine::to_move(&mid) == self.actor
                    && mid.stack.last().is_some_and(|f| {
                        is_deterministic_macro_subframe(f)
                            || (self.cfg.semantic_sub_strat
                                && matches!(f, Frame::ActCards { .. })
                                && mid.break_by == self.true_state.break_by)
                    });
                if safe_lift {
                    self.sub_probes.push(PendingSubProbe {
                        root_idx: ci,
                        mid_state: mid,
                        mid_history: mid_hist,
                        mid_opts,
                        done: false,
                    });
                } else {
                    self.macro_cands.push(MacroCand {
                        root_idx: ci,
                        sub_opt: None,
                        prior_logp: self.root_log_priors[ci],
                    });
                }
            }
            if !self.sub_probes.is_empty() {
                self.phase = MacroPhase::NeedMacroSubPolicy;
                return;
            }
        } else {
            self.macro_cands = cands
                .into_iter()
                .map(|ci| MacroCand {
                    root_idx: ci,
                    sub_opt: None,
                    prior_logp: self.root_log_priors[ci],
                })
                .collect();
        }

        self.start_stage0(det_rng, data);
    }

    pub fn apply_macro_sub_policy(&mut self, probe_idx: usize, logits: &[f32]) {
        let pr = &mut self.sub_probes[probe_idx];
        debug_assert!(!pr.done);
        pr.done = true;
        let (sub_lp, sub_p) = log_softmax_and_probs(logits);
        let best_sub = (0..sub_p.len())
            .max_by(|&a, &b| sub_p[a].total_cmp(&sub_p[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        let root_ci = pr.root_idx;
        let root_lp = self.root_log_priors[root_ci];

        let max_b = self.cfg.expand_turn_macros;
        let sub_skip = if max_b >= 4 { 0.94 } else { 0.90 };
        let sub_min_p = if max_b >= 4 { 0.03 } else { 0.05 };
        let is_build = matches!(pr.mid_state.stack.last(), Some(Frame::ActBuild { .. }));
        let best_sub_bkt = if is_build && best_sub < pr.mid_opts.len() {
            act_build_bucket(&pr.mid_opts[best_sub])
        } else {
            usize::MAX
        };
        let has_unselected_rare_special = is_build
            && pr.mid_opts.iter().any(|o| {
                let bkt = act_build_bucket(o);
                is_rare_special_build_bucket(bkt) && bkt != best_sub_bkt
            });
        if sub_p[best_sub] >= sub_skip && !has_unselected_rare_special {
            self.macro_cands.push(MacroCand {
                root_idx: root_ci,
                sub_opt: None,
                prior_logp: root_lp,
            });
            return;
        }
        let chosen_subs: Vec<usize> = if is_build {
            let mut flt: Vec<usize> = if sub_p[best_sub] >= sub_skip {
                vec![best_sub]
            } else {
                let per_bucket = self.cfg.build_per_bucket.max(1);
                let strat_cap = if per_bucket > 1 {
                    pr.mid_opts.len()
                } else {
                    max_b
                };
                let strat = stratified_build_candidates_prior_merged(
                    &pr.mid_opts,
                    &sub_p,
                    per_bucket,
                    strat_cap,
                );
                let mut f: Vec<usize> = strat
                    .into_iter()
                    .filter(|&i| sub_p[i] >= sub_min_p)
                    .take(max_b)
                    .collect();
                if f.is_empty() {
                    f.push(best_sub);
                }
                f
            };
            append_rare_special_build_top1(&pr.mid_opts, &sub_p, None, &mut flt);
            flt
        } else if self.cfg.semantic_sub_strat {
            let mut flt: Vec<usize> = if let Some(mid_frame) = pr.mid_state.stack.last() {
                stratified_sub_candidates_prior_merged(mid_frame, &pr.mid_opts, &sub_p, 1, max_b)
                    .into_iter()
                    .filter(|&i| sub_p[i] >= sub_min_p)
                    .collect()
            } else {
                let mut order: Vec<usize> = (0..sub_p.len()).collect();
                order.sort_by(|&a, &b| sub_p[b].total_cmp(&sub_p[a]).then_with(|| a.cmp(&b)));
                order
                    .into_iter()
                    .take(max_b)
                    .filter(|&i| sub_p[i] >= sub_min_p)
                    .collect()
            };
            if flt.is_empty() {
                flt.push(best_sub);
            }
            flt
        } else {
            let mut order: Vec<usize> = (0..sub_p.len()).collect();
            order.sort_by(|&a, &b| sub_p[b].total_cmp(&sub_p[a]).then_with(|| a.cmp(&b)));
            let mut flt: Vec<usize> = order
                .into_iter()
                .take(max_b)
                .filter(|&i| sub_p[i] >= sub_min_p)
                .collect();
            if flt.is_empty() {
                flt.push(best_sub);
            }
            flt
        };
        if chosen_subs.len() == 1 {
            self.macro_cands.push(MacroCand {
                root_idx: root_ci,
                sub_opt: None,
                prior_logp: root_lp,
            });
        } else {
            for si in chosen_subs {
                self.macro_cands.push(MacroCand {
                    root_idx: root_ci,
                    sub_opt: Some(pr.mid_opts[si].clone()),
                    prior_logp: root_lp + 0.5 * sub_lp[si],
                });
            }
        }
    }

    fn start_stage0(&mut self, det_rng: &mut GameRng, data: &GameData) {
        self.sub_probes.clear();
        let m = self.macro_cands.len();
        self.cand_sums = vec![0.0f32; m];
        self.cand_cnts = vec![0u32; m];
        self.cand_world_scores = (0..m)
            .map(|_| Vec::with_capacity(self.total_worlds_target))
            .collect();
        self.cand_world_ids = (0..m)
            .map(|_| Vec::with_capacity(self.total_worlds_target))
            .collect();
        self.next_world_id = 0;
        self.race_pool.clear();
        self.race_rounds = 0;
        self.macro_pac_active_cands.clear();
        self.macro_stage2_remaining = 0;
        self.macro_stage3_remaining = 0;
        self.macro_pac_early_stopped = false;
        self.macro_selective_3ply_done = false;
        self.macro_selective_3ply_triggered = false;
        let k_worlds = self.total_worlds_target;
        let has_halving = self.cfg.halving_first_worlds > 0
            && self.cfg.halving_first_worlds < k_worlds
            && m > 2;
        let active_positions: Vec<usize> = (0..m).collect();
        if has_halving {
            let first_k = self.cfg.halving_first_worlds;
            self.spawn_world_batch(first_k, &active_positions, det_rng, data);
        } else if self.cfg.macro_pac_t_stop > 0.0 {
            let k_min = self.cfg.macro_pac_min_worlds.max(8);
            let first_k = k_min.min(k_worlds);
            self.stage = 1;
            self.macro_pac_active_cands = active_positions.clone();
            self.spawn_world_batch(first_k, &active_positions, det_rng, data);
        } else {
            self.spawn_world_batch(k_worlds, &active_positions, det_rng, data);
        }
    }

    fn spawn_world_batch(
        &mut self,
        n_worlds: usize,
        cand_positions: &[usize],
        det_rng: &mut GameRng,
        data: &GameData,
    ) {
        self.branches.clear();
        self.pending_forks.clear();
        self.branches.reserve(n_worlds * cand_positions.len());
        let mut next_group_id = 0usize;
        self.next_opp_sub_id = 0;
        for _ in 0..n_worlds {
            let wid = self.next_world_id;
            self.next_world_id += 1;
            let base = if self.cfg.use_public_info_v2 {
                if let Some(ref pk) = self.knowledge {
                    determinize::constrained_determinize_v2_with_belief(
                        &self.true_state,
                        self.actor,
                        pk,
                        det_rng,
                        data,
                        self.cfg.belief_final_beta,
                    )
                } else {
                    determinize::determinize_with_belief(
                        &self.true_state,
                        self.actor,
                        det_rng,
                        data,
                        self.cfg.belief_final_beta,
                    )
                }
            } else {
                determinize::determinize_with_belief(
                    &self.true_state,
                    self.actor,
                    det_rng,
                    data,
                    self.cfg.belief_final_beta,
                )
            };
            for &cpos in cand_positions {
                let mc = &self.macro_cands[cpos];
                let mut st = base.clone();
                let mut br_hist = self.root_history.clone();
                step_with_opt_hist(&mut st, &self.root_options[mc.root_idx], &mut br_hist, data);
                let mut opts = advance_rollout_forced(
                    &mut st,
                    &mut br_hist,
                    data,
                    self.cfg.rollout_skip_trivial_frames,
                );
                if let Some(ref sub_opt) = mc.sub_opt {
                    if !st.over && !opts.is_empty() {
                        step_with_opt_hist(&mut st, sub_opt, &mut br_hist, data);
                        opts = advance_rollout_forced(
                            &mut st,
                            &mut br_hist,
                            data,
                            self.cfg.rollout_skip_trivial_frames,
                        );
                    }
                }
                let is_term = st.over || opts.is_empty();
                let at_horizon = !is_term
                    && macro_total_turns(&st) >= self.target_turns
                    && is_horizon_turn(&st, self.actor);
                let rollout_done = is_term || at_horizon || self.cfg.max_rollout_steps == 0;
                if rollout_done && !is_term {
                    opts.clear();
                    canonicalize_multiseat_leaf(&mut st, self.actor);
                }
                let score = if is_term {
                    self.terminal_leaves += 1;
                    self.total_leaves += 1;
                    Some(self.eval_terminal_value(&st))
                } else {
                    None
                };
                let gid = next_group_id;
                next_group_id += 1;
                let osid = self.next_opp_sub_id;
                self.next_opp_sub_id += 1;
                self.branches.push(RolloutBranch {
                    cand_pos: cpos,
                    world_id: wid,
                    group_id: gid,
                    opp_sub_id: osid,
                    opp_prior_w: 1.0,
                    me_prior_w: 1.0,
                    opp_forked: false,
                    me_forked: false,
                    state: st,
                    history: br_hist,
                    opts,
                    steps: 0,
                    rollout_done,
                    is_terminal: is_term,
                    pending_anchor: 0,
                    anchor1: None,
                    anchor2: None,
                    score,
                });
            }
        }
        self.worlds_spawned += n_worlds;
        self.transition_phase(det_rng, data);
    }

    pub fn apply_rollout_policy(
        &mut self,
        branch_idx: usize,
        logits: &[f32],
        data: &GameData,
    ) {
        // Level 1: 2-Ply Adversarial Opponent Counterplay (2P only; clamped to 0 in 3P/4P)
        let opp_check = {
            let br = &self.branches[branch_idx];
            if self.eff_opp_reply_cands >= 2
                && !br.opp_forked
                && br.opts.len() >= 2
                && engine::to_move(&br.state) != self.actor
            {
                let cur_t = macro_total_turns(&br.state);
                let is_turn = matches!(br.state.stack.last(), Some(Frame::Turn { .. }));
                let is_sub = self.cfg.opp_sub_fork
                    && cur_t <= self.root_turns + 2
                    && br.state.stack.last().is_some_and(is_forkable_subframe);
                if is_turn {
                    1u8
                } else if is_sub {
                    2u8
                } else {
                    0u8
                }
            } else {
                0u8
            }
        };

        if opp_check > 0 {
            let (_, probs) = log_softmax_and_probs(logits);
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let p1 = probs[order[0]];
            let sub_thresh = if opp_check == 2 {
                self.cfg.opp_reply_p_thresh.min(0.82)
            } else {
                self.cfg.opp_reply_p_thresh
            };
            if p1 < sub_thresh {
                self.branches[branch_idx].opp_forked = true;
                let max_r = if opp_check == 2 {
                    self.eff_opp_reply_cands.min(2)
                } else {
                    self.eff_opp_reply_cands
                };
                let mut replies: Vec<usize> = order
                    .iter()
                    .copied()
                    .take(max_r)
                    .filter(|&i| probs[i] >= 0.08)
                    .collect();
                if replies.len() < 2 {
                    replies = order.into_iter().take(2).collect();
                }
                let p_sum: f32 = replies.iter().map(|&i| probs[i]).sum::<f32>().max(1e-8);
                let base_state = self.branches[branch_idx].state.clone();
                let base_hist = self.branches[branch_idx].history.clone();
                let base_opts = self.branches[branch_idx].opts.clone();
                let base_cpos = self.branches[branch_idx].cand_pos;
                let base_wid = self.branches[branch_idx].world_id;
                let base_gid = self.branches[branch_idx].group_id;
                let base_steps = self.branches[branch_idx].steps;
                let base_a1 = self.branches[branch_idx].anchor1;
                let base_a2 = self.branches[branch_idx].anchor2;
                for &ri in &replies[1..] {
                    let mut st = base_state.clone();
                    let mut fh = base_hist.clone();
                    step_with_opt_hist(&mut st, &base_opts[ri], &mut fh, data);
                    let osid = self.next_opp_sub_id;
                    self.next_opp_sub_id += 1;
                    let mut fb = RolloutBranch {
                        cand_pos: base_cpos,
                        world_id: base_wid,
                        group_id: base_gid,
                        opp_sub_id: osid,
                        opp_prior_w: probs[ri] / p_sum,
                        me_prior_w: 1.0,
                        opp_forked: true,
                        me_forked: false,
                        state: st,
                        history: fh,
                        opts: Vec::new(),
                        steps: base_steps + 1,
                        rollout_done: false,
                        is_terminal: false,
                        pending_anchor: 0,
                        anchor1: base_a1,
                        anchor2: base_a2,
                        score: None,
                    };
                    self.rollout_steps_sum += 1;
                    self.advance_after_step(&mut fb, data);
                    self.pending_forks.push(fb);
                }
                let r0 = replies[0];
                let opt0 = self.branches[branch_idx].opts[r0].clone();
                self.branches[branch_idx].opp_prior_w = probs[r0] / p_sum;
                {
                    let br = &mut self.branches[branch_idx];
                    step_with_opt_hist(&mut br.state, &opt0, &mut br.history, data);
                }
                self.branches[branch_idx].steps += 1;
                self.rollout_steps_sum += 1;
                self.advance_branch_in_place(branch_idx, data);
                return;
            } else if (opp_check == 1 && !self.cfg.opp_sub_fork) || opp_check == 2 {
                self.branches[branch_idx].opp_forked = true;
            }
        }

        // Level 2: 3-Ply Max-Min-Max: Actor's next Turn (2P only; clamped to 0 in 3P/4P)
        let me_check = {
            let br = &self.branches[branch_idx];
            if self.eff_me_next_cands >= 2
                && !br.me_forked
                && br.opts.len() >= 2
                && engine::to_move(&br.state) == self.actor
                && macro_total_turns(&br.state) >= self.root_turns + 2
            {
                let cur_t = macro_total_turns(&br.state);
                let is_turn = matches!(br.state.stack.last(), Some(Frame::Turn { .. }));
                let is_sub = self.cfg.me_sub_fork
                    && cur_t <= self.root_turns + 3
                    && br.state.stack.last().is_some_and(is_forkable_subframe);
                if is_turn {
                    1u8
                } else if is_sub {
                    2u8
                } else {
                    0u8
                }
            } else {
                0u8
            }
        };

        if me_check > 0 {
            let (_, probs) = log_softmax_and_probs(logits);
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let p1 = probs[order[0]];
            let me_thresh = if me_check == 2 {
                self.cfg.me_next_p_thresh.min(0.82)
            } else {
                self.cfg.me_next_p_thresh
            };
            if p1 < me_thresh {
                self.branches[branch_idx].me_forked = true;
                self.branches[branch_idx].opp_forked = true;
                let mut moves: Vec<usize> = order
                    .iter()
                    .copied()
                    .take(self.eff_me_next_cands)
                    .filter(|&i| probs[i] >= 0.10)
                    .collect();
                if moves.len() < 2 {
                    moves = order.into_iter().take(2).collect();
                }
                let p_sum: f32 = moves.iter().map(|&i| probs[i]).sum::<f32>().max(1e-8);
                let base_state = self.branches[branch_idx].state.clone();
                let base_hist = self.branches[branch_idx].history.clone();
                let base_opts = self.branches[branch_idx].opts.clone();
                let base_cpos = self.branches[branch_idx].cand_pos;
                let base_wid = self.branches[branch_idx].world_id;
                let base_gid = self.branches[branch_idx].group_id;
                let base_osid = self.branches[branch_idx].opp_sub_id;
                let base_opp_w = self.branches[branch_idx].opp_prior_w;
                let base_steps = self.branches[branch_idx].steps;
                let base_a1 = self.branches[branch_idx].anchor1;
                let base_a2 = self.branches[branch_idx].anchor2;
                for &mi in &moves[1..] {
                    let mut st = base_state.clone();
                    let mut fh = base_hist.clone();
                    step_with_opt_hist(&mut st, &base_opts[mi], &mut fh, data);
                    let mut fb = RolloutBranch {
                        cand_pos: base_cpos,
                        world_id: base_wid,
                        group_id: base_gid,
                        opp_sub_id: base_osid,
                        opp_prior_w: base_opp_w,
                        me_prior_w: probs[mi] / p_sum,
                        opp_forked: true,
                        me_forked: true,
                        state: st,
                        history: fh,
                        opts: Vec::new(),
                        steps: base_steps + 1,
                        rollout_done: false,
                        is_terminal: false,
                        pending_anchor: 0,
                        anchor1: base_a1,
                        anchor2: base_a2,
                        score: None,
                    };
                    self.rollout_steps_sum += 1;
                    self.advance_after_step(&mut fb, data);
                    self.pending_forks.push(fb);
                }
                let m0 = moves[0];
                let opt0 = self.branches[branch_idx].opts[m0].clone();
                self.branches[branch_idx].me_prior_w = probs[m0] / p_sum;
                {
                    let br = &mut self.branches[branch_idx];
                    step_with_opt_hist(&mut br.state, &opt0, &mut br.history, data);
                }
                self.branches[branch_idx].steps += 1;
                self.rollout_steps_sum += 1;
                self.advance_branch_in_place(branch_idx, data);
                return;
            } else if (me_check == 1 && !self.cfg.me_sub_fork) || me_check == 2 {
                self.branches[branch_idx].me_forked = true;
            }
        }

        // Standard single rollout step
        let chosen = {
            let br = &mut self.branches[branch_idx];
            debug_assert!(!br.rollout_done && br.pending_anchor == 0);
            pick_rollout_action(logits, self.cfg.rollout_temp, &mut br.state.rng)
        };
        let opt = self.branches[branch_idx].opts[chosen].clone();
        {
            let br = &mut self.branches[branch_idx];
            step_with_opt_hist(&mut br.state, &opt, &mut br.history, data);
        }
        self.branches[branch_idx].steps += 1;
        self.rollout_steps_sum += 1;
        self.advance_branch_in_place(branch_idx, data);
    }

    fn advance_branch_in_place(&mut self, branch_idx: usize, data: &GameData) {
        let target_turns = self.target_turns;
        let a1_turns = self.anchor1_turns;
        let a2_turns = self.anchor2_turns;
        let max_steps = self.cfg.max_rollout_steps;
        let skip_triv = self.cfg.rollout_skip_trivial_frames;
        let actor = self.actor;
        let mgn_w = self.cfg.term_mgn_w;
        let dyn_center = self.cfg.dynamic_score_center;
        let score_center = self.root_vp_lead;
        let score_scale = self.cfg.score_center_scale;
        let (is_over, tv, term_turns, a1, a2) = {
            let br = &mut self.branches[branch_idx];
            let next_opts = advance_rollout_forced(&mut br.state, &mut br.history, data, skip_triv);
            if br.state.over || next_opts.is_empty() {
                br.opts.clear();
                br.rollout_done = true;
                br.is_terminal = true;
                let tv = if dyn_center {
                    terminal_value_weighted_centered(
                        &br.state,
                        actor,
                        mgn_w,
                        score_center,
                        score_scale,
                    )
                } else {
                    terminal_value_weighted(&br.state, actor, mgn_w)
                };
                (
                    true,
                    tv,
                    macro_total_turns(&br.state),
                    br.anchor1,
                    br.anchor2,
                )
            } else if br.steps >= max_steps
                || (macro_total_turns(&br.state) >= target_turns
                    && is_horizon_turn(&br.state, actor))
            {
                br.opts.clear();
                br.rollout_done = true;
                canonicalize_multiseat_leaf(&mut br.state, actor);
                (false, 0.0, 0, None, None)
            } else {
                br.opts = next_opts;
                let cur_t = macro_total_turns(&br.state);
                let is_t = is_horizon_turn(&br.state, actor);
                if is_t && a1_turns > 0 && br.anchor1.is_none() && cur_t >= a1_turns {
                    br.pending_anchor = 1;
                } else if is_t && a2_turns > 0 && br.anchor2.is_none() && cur_t >= a2_turns {
                    br.pending_anchor = 2;
                }
                (false, 0.0, 0, None, None)
            }
        };
        if is_over {
            let final_v = self.blend_terminal_with_anchors(tv, term_turns, a1, a2);
            self.branches[branch_idx].score = Some(final_v);
            self.terminal_leaves += 1;
            self.total_leaves += 1;
        }
    }

    fn advance_after_step(&mut self, br: &mut RolloutBranch, data: &GameData) {
        let next_opts = advance_rollout_forced(
            &mut br.state,
            &mut br.history,
            data,
            self.cfg.rollout_skip_trivial_frames,
        );
        if br.state.over || next_opts.is_empty() {
            br.opts.clear();
            br.rollout_done = true;
            br.is_terminal = true;
            let tv = self.eval_terminal_value(&br.state);
            let final_v = self.blend_terminal_with_anchors(
                tv,
                macro_total_turns(&br.state),
                br.anchor1,
                br.anchor2,
            );
            br.score = Some(final_v);
            self.terminal_leaves += 1;
            self.total_leaves += 1;
        } else if br.steps >= self.cfg.max_rollout_steps
            || (macro_total_turns(&br.state) >= self.target_turns
                && is_horizon_turn(&br.state, self.actor))
        {
            br.opts.clear();
            br.rollout_done = true;
            canonicalize_multiseat_leaf(&mut br.state, self.actor);
        } else {
            br.opts = next_opts;
            let cur_t = macro_total_turns(&br.state);
            let is_t = is_horizon_turn(&br.state, self.actor);
            if is_t && self.anchor1_turns > 0 && br.anchor1.is_none() && cur_t >= self.anchor1_turns
            {
                br.pending_anchor = 1;
            } else if is_t
                && self.anchor2_turns > 0
                && br.anchor2.is_none()
                && cur_t >= self.anchor2_turns
            {
                br.pending_anchor = 2;
            }
        }
    }

    pub fn apply_leaf_value(&mut self, branch_idx: usize, raw_val: f32, data: &GameData) {
        let (pend, leaf_actor, end_by_some, a1, a2) = {
            let br = &self.branches[branch_idx];
            (
                br.pending_anchor,
                engine::to_move(&br.state),
                br.state.end_by.is_some(),
                br.anchor1,
                br.anchor2,
            )
        };
        let nv = if leaf_actor == self.actor {
            raw_val
        } else {
            // Only reachable in 2P (zero-sum symmetric); 3P/4P always evaluate from `self.actor`!
            debug_assert_eq!(self.true_state.n_players(), 2);
            -raw_val
        };
        if pend == 1 {
            let br = &mut self.branches[branch_idx];
            br.anchor1 = Some(nv);
            br.pending_anchor = 0;
            return;
        }
        if pend == 2 {
            let br = &mut self.branches[branch_idx];
            br.anchor2 = Some(nv);
            br.pending_anchor = 0;
            return;
        }
        debug_assert!(
            self.branches[branch_idx].score.is_none() && !self.branches[branch_idx].is_terminal
        );
        let base_v = if self.cfg.endgame_proj_blend > 0.0 && end_by_some {
            let vps = scoring::projected_final_vps(&self.branches[branch_idx].state, data);
            let n = self.branches[branch_idx].state.n_players();
            let my_p = vps[self.actor as usize];
            let best_opp = (0..n)
                .filter(|&j| j != self.actor as usize)
                .map(|j| vps[j])
                .fold(f32::NEG_INFINITY, f32::max);
            let proj = ((my_p - best_opp) / 14.0).tanh();
            let w = self.cfg.endgame_proj_blend.clamp(0.0, 1.0);
            w * proj + (1.0 - w) * nv
        } else {
            nv
        };
        let final_v = self.blend_with_anchors(base_v, a1, a2);
        self.branches[branch_idx].score = Some(final_v);
        self.total_leaves += 1;
    }

    pub fn after_batch_update(&mut self, det_rng: &mut GameRng, data: &GameData) {
        if !self.pending_forks.is_empty() {
            self.branches.append(&mut self.pending_forks);
        }
        if self.phase == MacroPhase::NeedMacroSubPolicy {
            if self.sub_probes.iter().all(|p| p.done) {
                self.start_stage0(det_rng, data);
            }
            return;
        }
        self.transition_phase(det_rng, data);
    }

    fn paired_crn_t(&self, a: usize, b: usize) -> f32 {
        let wa = &self.cand_world_ids[a];
        let wb = &self.cand_world_ids[b];
        let sa = &self.cand_world_scores[a];
        let sb = &self.cand_world_scores[b];
        let prior_diff = self.eff_prior_term(a) - self.eff_prior_term(b);
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut n = 0usize;
        let mut sum = 0.0f64;
        while ia < wa.len() && ib < wb.len() {
            match wa[ia].cmp(&wb[ib]) {
                std::cmp::Ordering::Equal => {
                    sum += (sa[ia] - sb[ib]) as f64 + prior_diff as f64;
                    n += 1;
                    ia += 1;
                    ib += 1;
                }
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
            }
        }
        if n < 2 {
            return 0.0;
        }
        let mean = sum / (n as f64);
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut var_sum = 0.0f64;
        while ia < wa.len() && ib < wb.len() {
            match wa[ia].cmp(&wb[ib]) {
                std::cmp::Ordering::Equal => {
                    let d = (sa[ia] - sb[ib]) as f64 + prior_diff as f64 - mean;
                    var_sum += d * d;
                    ia += 1;
                    ib += 1;
                }
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
            }
        }
        let se = ((var_sum / ((n - 1) as f64)) / (n as f64)).sqrt();
        if se <= 1e-9 {
            if mean > 0.0 {
                1e6
            } else {
                -1e6
            }
        } else {
            (mean / se) as f32
        }
    }

    /// Strictly dimensionless, scale-invariant paired-CRN Student-t statistic over matched worlds:
    /// `d_w = Q_w(a) - Q_w(b)` (ZERO `prior_diff`!). Invariant under `Q -> c * Q` for `c > 0`.
    fn paired_crn_t_dimensionless(&self, a: usize, b: usize) -> (f32, usize) {
        let wa = &self.cand_world_ids[a];
        let wb = &self.cand_world_ids[b];
        let sa = &self.cand_world_scores[a];
        let sb = &self.cand_world_scores[b];
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut n = 0usize;
        let mut sum = 0.0f64;
        while ia < wa.len() && ib < wb.len() {
            match wa[ia].cmp(&wb[ib]) {
                std::cmp::Ordering::Equal => {
                    sum += (sa[ia] - sb[ib]) as f64;
                    n += 1;
                    ia += 1;
                    ib += 1;
                }
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
            }
        }
        if n < 2 {
            return (0.0, n);
        }
        let mean = sum / (n as f64);
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut var_sum = 0.0f64;
        while ia < wa.len() && ib < wb.len() {
            match wa[ia].cmp(&wb[ib]) {
                std::cmp::Ordering::Equal => {
                    let d = (sa[ia] - sb[ib]) as f64 - mean;
                    var_sum += d * d;
                    ia += 1;
                    ib += 1;
                }
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
            }
        }
        let se = ((var_sum / ((n - 1) as f64)) / (n as f64)).sqrt();
        let scale_eps = 1e-9 * mean.abs();
        if se <= scale_eps {
            if mean > 0.0 {
                (1e6, n)
            } else if mean < 0.0 {
                (-1e6, n)
            } else {
                (0.0, n)
            }
        } else {
            ((mean / se) as f32, n)
        }
    }

    /// Dimensionless Paired-CRN PAC early-stop check (`K_min >= 8` hard floor).
    fn macro_pac_is_decided(&self, active: &[usize]) -> bool {
        if self.cfg.macro_pac_t_stop <= 0.0 || active.is_empty() {
            return false;
        }
        let k_min = self.cfg.macro_pac_min_worlds.max(8);
        if active.len() < 2 {
            return self.cand_cnts[active[0]] >= (k_min as u32);
        }
        let pure_q = |pos: usize| -> f32 {
            self.cand_sums[pos] / (self.cand_cnts[pos].max(1) as f32)
        };
        let mut by_q: Vec<usize> = active.to_vec();
        by_q.sort_by(|&a, &b| pure_q(b).total_cmp(&pure_q(a)).then_with(|| a.cmp(&b)));
        let best_q = by_q[0];
        let best_sc = active
            .iter()
            .copied()
            .max_by(|&a, &b| {
                self.cand_score_at(a)
                    .total_cmp(&self.cand_score_at(b))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(best_q);
        let top_root = self.macro_cands[best_q].root_idx;
        if self.macro_cands[best_sc].root_idx != top_root {
            return false;
        }
        if self.cand_cnts[best_q] < (k_min as u32) {
            return false;
        }
        for &rival in by_q.iter().skip(1) {
            if self.macro_cands[rival].root_idx == top_root {
                continue;
            }
            let (t_pure, n_pair) = self.paired_crn_t_dimensionless(best_q, rival);
            if n_pair < k_min || t_pure < self.cfg.macro_pac_t_stop {
                return false;
            }
        }
        true
    }

    fn finalize_now(&mut self) {
        let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
        let use_race_pool =
            self.cfg.top_two_racing && self.race_rounds > 0 && !self.race_pool.is_empty();
        let mut best_pos = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        let mut scores = Vec::with_capacity(self.macro_cands.len());
        let mut root_cands = Vec::with_capacity(self.macro_cands.len());
        for i in 0..self.macro_cands.len() {
            let sc = self.cand_score_at(i);
            scores.push(sc);
            root_cands.push(self.macro_cands[i].root_idx);
            let is_eligible = if use_race_pool {
                self.race_pool.contains(&i)
            } else {
                self.cand_cnts[i] == max_cnt
            };
            if is_eligible && sc > best_sc {
                best_sc = sc;
                best_pos = i;
            }
        }

        self.result = Some(MacroResult {
            chosen_idx: self.macro_cands[best_pos].root_idx,
            greedy_idx: self.greedy_idx,
            searched: true,
            verified: self.verified,
            frame_kind: self.frame_kind,
            cands: root_cands,
            cand_scores: scores,
            terminal_leaves: self.terminal_leaves,
            total_leaves: self.total_leaves,
            rollout_steps_sum: self.rollout_steps_sum,
            macro_pac_early_stops: u64::from(self.macro_pac_early_stopped),
            macro_selective_3ply_triggers: u64::from(self.macro_selective_3ply_triggered),
        });
        self.phase = MacroPhase::Done;
    }

    fn transition_phase(&mut self, det_rng: &mut GameRng, data: &GameData) {
        if self.phase == MacroPhase::Done {
            return;
        }
        if self
            .branches
            .iter()
            .any(|b| !b.rollout_done && b.pending_anchor == 0)
        {
            self.phase = MacroPhase::RolloutPolicy;
            return;
        }
        if self.branches.iter().any(|b| {
            b.pending_anchor > 0 || (b.rollout_done && b.score.is_none() && !b.is_terminal)
        }) {
            self.phase = MacroPhase::LeafValue;
            return;
        }

        // Exact 2-Level Minimax Aggregation (MeNext MAX -> OppReply MIN/piKL -> World CRN score)
        let max_osid = self.branches.iter().map(|b| b.opp_sub_id).max().unwrap_or(0);
        let mut sub_gid = vec![usize::MAX; max_osid + 1];
        let mut sub_cpos = vec![usize::MAX; max_osid + 1];
        let mut sub_wid = vec![0u32; max_osid + 1];
        let mut sub_oppw = vec![1.0f32; max_osid + 1];
        let mut sub_max = vec![f32::NEG_INFINITY; max_osid + 1];
        let mut sub_wsum = vec![0.0f32; max_osid + 1];
        let mut sub_wtot = vec![0.0f32; max_osid + 1];
        let mut sub_cnt = vec![0u32; max_osid + 1];
        for br in &self.branches {
            if let Some(sc) = br.score {
                let s = br.opp_sub_id;
                sub_gid[s] = br.group_id;
                sub_cpos[s] = br.cand_pos;
                sub_wid[s] = br.world_id;
                sub_oppw[s] = br.opp_prior_w;
                if sc > sub_max[s] {
                    sub_max[s] = sc;
                }
                sub_wsum[s] += br.me_prior_w * sc;
                sub_wtot[s] += br.me_prior_w;
                sub_cnt[s] += 1;
            }
        }
        let max_gid = self.branches.iter().map(|b| b.group_id).max().unwrap_or(0);
        let mut grp_cpos = vec![usize::MAX; max_gid + 1];
        let mut grp_wid = vec![0u32; max_gid + 1];
        let mut grp_min = vec![f32::INFINITY; max_gid + 1];
        let mut grp_wsum = vec![0.0f32; max_gid + 1];
        let mut grp_wtot = vec![0.0f32; max_gid + 1];
        let mut grp_cnt = vec![0u32; max_gid + 1];
        let use_pikl = self.cfg.opp_pikl_eta > 0.0;
        let mut grp_replies: Vec<Vec<(f32, f32)>> = if use_pikl {
            vec![Vec::new(); max_gid + 1]
        } else {
            Vec::new()
        };
        let me_w = self.cfg.me_max_w.clamp(0.0, 1.0);
        for s in 0..=max_osid {
            if sub_cnt[s] == 0 {
                continue;
            }
            let s_sc = if sub_cnt[s] == 1 {
                sub_max[s]
            } else {
                let exp_sc = sub_wsum[s] / sub_wtot[s].max(1e-8);
                me_w * sub_max[s] + (1.0 - me_w) * exp_sc
            };
            let g = sub_gid[s];
            grp_cpos[g] = sub_cpos[s];
            grp_wid[g] = sub_wid[s];
            if s_sc < grp_min[g] {
                grp_min[g] = s_sc;
            }
            grp_wsum[g] += sub_oppw[s] * s_sc;
            grp_wtot[g] += sub_oppw[s];
            grp_cnt[g] += 1;
            if use_pikl {
                grp_replies[g].push((sub_oppw[s], s_sc));
            }
        }
        let opp_w = self.cfg.opp_minimax_w.clamp(0.0, 1.0);
        for g in 0..=max_gid {
            if grp_cnt[g] == 0 {
                continue;
            }
            let cpos = grp_cpos[g];
            let g_sc = if grp_cnt[g] == 1 {
                grp_min[g]
            } else if use_pikl {
                pikl_soft_min_opp(&grp_replies[g], self.cfg.opp_pikl_eta)
            } else {
                let exp_sc = grp_wsum[g] / grp_wtot[g].max(1e-8);
                opp_w * grp_min[g] + (1.0 - opp_w) * exp_sc
            };
            debug_assert!(self.cand_world_ids[cpos]
                .last()
                .is_none_or(|&prev| prev < grp_wid[g]));
            self.cand_sums[cpos] += g_sc;
            self.cand_cnts[cpos] += 1;
            self.cand_world_scores[cpos].push(g_sc);
            self.cand_world_ids[cpos].push(grp_wid[g]);
        }
        self.branches.clear();

        // Optional Stage 1: CRN Sequential Halving (Stage-boundary `time_budget_ms` preserves CRN pairing!)
        if self.stage == 0 && self.worlds_spawned < self.total_worlds_target {
            if self.budget_exceeded() {
                self.timed_out_stage = 1;
            } else {
                self.stage = 1;
                let rem_k = self.total_worlds_target - self.worlds_spawned;
                let mut order: Vec<usize> = (0..self.macro_cands.len()).collect();
                order.sort_by(|&a, &b| {
                    self.cand_score_at(b)
                        .total_cmp(&self.cand_score_at(a))
                        .then_with(|| a.cmp(&b))
                });
                let kept_order: Vec<usize> = if self.is_force_upgrade_root() {
                    order
                } else {
                    let keep = self
                        .macro_cands
                        .len()
                        .div_ceil(2)
                        .max(2)
                        .min(self.macro_cands.len());
                    let mut ko: Vec<usize> = Vec::with_capacity(keep);
                    let mut seen_roots: Vec<usize> = Vec::with_capacity(keep);
                    for &idx in &order {
                        let r = self.macro_cands[idx].root_idx;
                        if !seen_roots.contains(&r) {
                            seen_roots.push(r);
                            ko.push(idx);
                            if ko.len() >= keep {
                                break;
                            }
                        }
                    }
                    if ko.len() < 2 {
                        ko = order.into_iter().take(keep).collect();
                    }
                    ko
                };
                if self.cfg.macro_pac_t_stop > 0.0 {
                    self.macro_pac_active_cands = kept_order.clone();
                    if self.macro_pac_is_decided(&self.macro_pac_active_cands) {
                        self.macro_pac_early_stopped = true;
                        self.finalize_now();
                        return;
                    }
                    let k_min = self.cfg.macro_pac_min_worlds.max(8);
                    let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                    let chunk = if self.worlds_spawned < k_min {
                        (k_min - self.worlds_spawned).min(rem_k)
                    } else {
                        batch_w.min(rem_k)
                    };
                    self.spawn_world_batch(chunk, &kept_order, det_rng, data);
                } else {
                    self.spawn_world_batch(rem_k, &kept_order, det_rng, data);
                }
                return;
            }
        }

        // Upgraded MacroSearch v8 / v10: Stage-1 mini-batched PAC continuation
        if self.timed_out_stage == 0
            && self.cfg.macro_pac_t_stop > 0.0
            && self.stage == 1
            && self.worlds_spawned < self.total_worlds_target
        {
            if self.macro_pac_is_decided(&self.macro_pac_active_cands) {
                self.macro_pac_early_stopped = true;
                self.finalize_now();
                return;
            }
            if self.budget_exceeded() {
                self.timed_out_stage = 1;
            } else {
                let rem_k = self.total_worlds_target - self.worlds_spawned;
                let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                let chunk = batch_w.min(rem_k);
                let active_c = self.macro_pac_active_cands.clone();
                self.spawn_world_batch(chunk, &active_c, det_rng, data);
                return;
            }
        }

        // Upgraded MacroSearch v8 / v10: Stage-2 mini-batched PAC continuation
        if self.timed_out_stage == 0 && self.stage == 2 && self.macro_stage2_remaining > 0 {
            if self.cfg.macro_pac_t_stop > 0.0
                && self.macro_pac_is_decided(&self.macro_pac_active_cands)
            {
                self.macro_pac_early_stopped = true;
                self.macro_stage2_remaining = 0;
                self.finalize_now();
                return;
            }
            if self.budget_exceeded() {
                self.timed_out_stage = 2;
                self.macro_stage2_remaining = 0;
            } else {
                let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                let chunk = batch_w.min(self.macro_stage2_remaining);
                self.macro_stage2_remaining -= chunk;
                let active_c = self.macro_pac_active_cands.clone();
                self.spawn_world_batch(chunk, &active_c, det_rng, data);
                return;
            }
        }

        // Upgraded MacroSearch v8 / v10: Stage-3 mini-batched PAC continuation
        if self.timed_out_stage == 0 && self.stage == 3 && self.macro_stage3_remaining > 0 {
            if self.cfg.macro_pac_t_stop > 0.0
                && self.macro_pac_is_decided(&self.macro_pac_active_cands)
            {
                self.macro_pac_early_stopped = true;
                self.macro_stage3_remaining = 0;
                self.finalize_now();
                return;
            }
            if self.budget_exceeded() {
                self.timed_out_stage = 3;
                self.macro_stage3_remaining = 0;
            } else {
                let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                let chunk = batch_w.min(self.macro_stage3_remaining);
                self.macro_stage3_remaining -= chunk;
                let active_c = self.macro_pac_active_cands.clone();
                self.spawn_world_batch(chunk, &active_c, det_rng, data);
                return;
            }
        }

        // Upgraded MacroSearch v8 / v10: Post-Stage-1 PAC stop check (skips Stage-2/3 & Selective 3-Ply if decisive!)
        if self.timed_out_stage == 0
            && self.cfg.macro_pac_t_stop > 0.0
            && self.stage < 2
            && !self.macro_pac_active_cands.is_empty()
            && (self.eff_verify_extra_worlds > 0
                || self.eff_verify_stage3_worlds > 0
                || self.cfg.macro_selective_3ply_me_cands >= 2)
            && self.macro_pac_is_decided(&self.macro_pac_active_cands)
        {
            self.macro_pac_early_stopped = true;
            self.finalize_now();
            return;
        }

        // Upgraded MacroSearch v8 / v10: Dimensionless Selective 3-Ply (2P ONLY; strictly resets Stage-1
        // accumulators before spawning 3-ply worlds so 2-ply and 3-ply scores NEVER mix!)
        if self.timed_out_stage == 0
            && self.cfg.macro_selective_3ply_me_cands >= 2
            && !self.macro_selective_3ply_done
            && self.stage < 2
            && self.true_state.n_players() == 2
            && self.cfg.macro_selective_3ply_worlds > 0
            && self.eff_me_next_cands < self.cfg.macro_selective_3ply_me_cands
        {
            let turn_pp = self.true_state.players[self.actor as usize].turns_taken as i32;
            let is_eg_now = macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh);
            let frame_ok = is_eg_now
                || matches!(
                    self.true_state.stack.last(),
                    Some(Frame::Turn { .. } | Frame::ActBuild { .. })
                );
            if turn_pp >= self.cfg.macro_selective_3ply_min_turn && frame_ok {
                self.macro_selective_3ply_done = true;
                let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
                let mut active: Vec<usize> = (0..self.macro_cands.len())
                    .filter(|&i| self.cand_cnts[i] == max_cnt)
                    .collect();
                active.sort_by(|&a, &b| {
                    self.cand_score_at(b)
                        .total_cmp(&self.cand_score_at(a))
                        .then_with(|| a.cmp(&b))
                });
                let mut distinct: Vec<usize> = Vec::with_capacity(active.len());
                let mut seen_roots: Vec<usize> = Vec::with_capacity(active.len());
                for idx in active {
                    let r = self.macro_cands[idx].root_idx;
                    if !seen_roots.contains(&r) {
                        seen_roots.push(r);
                        distinct.push(idx);
                    }
                }
                if distinct.len() >= 2 {
                    let best = distinct[0];
                    let runner = distinct[1];
                    let (t_pure, n_pair) = self.paired_crn_t_dimensionless(best, runner);
                    if n_pair >= 2 && t_pure.abs() < self.cfg.macro_selective_3ply_z {
                        if self.budget_exceeded() {
                            self.timed_out_stage = 2;
                        } else {
                            let m = self.macro_cands.len();
                            self.cand_sums = vec![0.0f32; m];
                            self.cand_cnts = vec![0u32; m];
                            for v in &mut self.cand_world_scores {
                                v.clear();
                            }
                            for v in &mut self.cand_world_ids {
                                v.clear();
                            }
                            self.eff_opp_reply_cands = self.eff_opp_reply_cands.max(2);
                            self.eff_me_next_cands = self.cfg.macro_selective_3ply_me_cands;
                            self.macro_selective_3ply_triggered = true;
                            self.verified = true;
                            self.stage = 2;
                            let finalists = vec![best, runner];
                            let w3 = self.cfg.macro_selective_3ply_worlds;
                            if self.cfg.macro_pac_t_stop > 0.0 {
                                let k_min = self.cfg.macro_pac_min_worlds.max(8);
                                let first_3ply = k_min.min(w3);
                                self.macro_pac_active_cands = finalists.clone();
                                self.macro_stage2_remaining = w3.saturating_sub(first_3ply);
                                self.spawn_world_batch(first_3ply, &finalists, det_rng, data);
                            } else {
                                self.macro_stage2_remaining = 0;
                                self.spawn_world_batch(w3, &finalists, det_rng, data);
                            }
                            return;
                        }
                    }
                }
            }
        }

        // T1-3 Mini-Batched Top-Two Paired-CRN Racing (opt-in; replaces rigid Stage 2/3 when ON!)
        if self.timed_out_stage == 0 && self.cfg.top_two_racing && self.macro_cands.len() >= 2 {
            if self.budget_exceeded() {
                self.timed_out_stage = 2;
            } else {
            if self.stage < 2 {
                let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
                let mut active: Vec<usize> = (0..self.macro_cands.len())
                    .filter(|&i| self.cand_cnts[i] == max_cnt)
                    .collect();
                active.sort_by(|&a, &b| {
                    self.cand_score_at(b)
                        .total_cmp(&self.cand_score_at(a))
                        .then_with(|| a.cmp(&b))
                });
                let mut distinct: Vec<usize> = Vec::with_capacity(active.len());
                let mut seen_roots: Vec<usize> = Vec::with_capacity(active.len());
                for idx in active {
                    let r = self.macro_cands[idx].root_idx;
                    if !seen_roots.contains(&r) {
                        seen_roots.push(r);
                        distinct.push(idx);
                    }
                }
                self.stage = 2;
                if distinct.len() >= 2 {
                    let best = distinct[0];
                    let pool_cap = self.cfg.verify_top_k.max(2);
                    let mut rivals: Vec<(usize, f32)> = distinct
                        .iter()
                        .skip(1)
                        .copied()
                        .map(|i| (i, self.paired_crn_t(best, i)))
                        .filter(|&(_, t)| t < self.cfg.race_t_stop)
                        .collect();
                    rivals.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let mut pool = vec![best];
                    for (ri, _) in rivals {
                        pool.push(ri);
                        if pool.len() >= pool_cap {
                            break;
                        }
                    }
                    self.race_pool = pool;
                } else {
                    self.race_pool = distinct;
                }
            }

            if self.race_pool.len() >= 2 {
                let leader = self
                    .race_pool
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        self.cand_score_at(a)
                            .total_cmp(&self.cand_score_at(b))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap();
                let (challenger, min_t) = self
                    .race_pool
                    .iter()
                    .copied()
                    .filter(|&i| i != leader)
                    .map(|i| (i, self.paired_crn_t(leader, i)))
                    .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                    .unwrap();
                let max_w = (self.cfg.race_max_worlds as u32).max(1);
                let top_cnt = self.cand_cnts[leader].max(self.cand_cnts[challenger]);
                let rem_w = max_w.saturating_sub(top_cnt);
                let max_rounds = (self.race_pool.len() as u32).saturating_mul(max_w).max(1);
                if min_t < self.cfg.race_t_stop && rem_w > 0 && self.race_rounds < max_rounds {
                    let batch_k = (self.cfg.race_batch_worlds as usize)
                        .max(1)
                        .min(rem_w as usize);
                    self.verified = true;
                    self.race_rounds += 1;
                    self.spawn_world_batch(batch_k, &[leader, challenger], det_rng, data);
                    return;
                }
            }
            }
        } else if self.timed_out_stage == 0 {
            // Gen-3/Gen-4 Stage 2: Adaptive Finals CRN Verification (exact paired Student-t OR scalar margin!)
            if self.stage < 2
                && self.eff_verify_extra_worlds > 0
                && self.macro_cands.len() >= 2
            {
                let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
                let mut active: Vec<usize> = (0..self.macro_cands.len())
                    .filter(|&i| self.cand_cnts[i] == max_cnt)
                    .collect();
                if active.len() >= 2 {
                    active.sort_by(|&a, &b| {
                        self.cand_score_at(b)
                            .total_cmp(&self.cand_score_at(a))
                            .then_with(|| a.cmp(&b))
                    });
                    let best = active[0];
                    let top_root = self.macro_cands[best].root_idx;
                    let top_k = self.cfg.verify_top_k.max(2);

                    let finalists: Vec<usize> = if self.cfg.verify_t_thresh > 0.0 {
                        let use_dimless = self.cfg.macro_pac_t_stop > 0.0;
                        let mut rivals: Vec<(usize, f32)> = active
                            .iter()
                            .skip(1)
                            .copied()
                            .filter(|&i| self.macro_cands[i].root_idx != top_root)
                            .map(|i| {
                                let t_val = if use_dimless {
                                    self.paired_crn_t_dimensionless(best, i).0
                                } else {
                                    self.paired_crn_t(best, i)
                                };
                                (i, t_val)
                            })
                            .filter(|&(_, t)| t < self.cfg.verify_t_thresh)
                            .collect();
                        rivals.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                        if rivals.is_empty() {
                            Vec::new()
                        } else {
                            let mut f = vec![best];
                            let mut seen_roots = vec![top_root];
                            for (ri, _) in rivals {
                                let r_idx = self.macro_cands[ri].root_idx;
                                if !seen_roots.contains(&r_idx) {
                                    seen_roots.push(r_idx);
                                    f.push(ri);
                                    if f.len() >= top_k {
                                        break;
                                    }
                                }
                            }
                            f
                        }
                    } else {
                        let best_sc = self.cand_score_at(best);
                        let second_sc = self.cand_score_at(active[1]);
                        let has_close_rival = active.iter().skip(1).any(|&i| {
                            self.macro_cands[i].root_idx != top_root
                                && (best_sc - self.cand_score_at(i)) < self.cfg.verify_margin
                        });
                        if (best_sc - second_sc) < self.cfg.verify_margin && has_close_rival {
                            let mut f: Vec<usize> = vec![best];
                            let mut seen_roots: Vec<usize> = vec![top_root];
                            for &i in active.iter().skip(1) {
                                let r_idx = self.macro_cands[i].root_idx;
                                if !seen_roots.contains(&r_idx)
                                    && (best_sc - self.cand_score_at(i)) < self.cfg.verify_margin
                                {
                                    seen_roots.push(r_idx);
                                    f.push(i);
                                    if f.len() >= top_k {
                                        break;
                                    }
                                }
                            }
                            if f.len() < 2 {
                                if let Some(&rival) = active
                                    .iter()
                                    .skip(1)
                                    .find(|&&i| self.macro_cands[i].root_idx != top_root)
                                {
                                    f.push(rival);
                                }
                            }
                            f
                        } else {
                            Vec::new()
                        }
                    };

                    if finalists.len() >= 2 {
                        if self.budget_exceeded() {
                            self.timed_out_stage = 2;
                        } else {
                            self.stage = 2;
                            self.verified = true;
                            let extra_k = self.eff_verify_extra_worlds;
                            if self.cfg.macro_pac_t_stop > 0.0 {
                                let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                                let first_k = batch_w.min(extra_k);
                                self.macro_pac_active_cands = finalists.clone();
                                self.macro_stage2_remaining = extra_k.saturating_sub(first_k);
                                self.spawn_world_batch(first_k, &finalists, det_rng, data);
                            } else {
                                self.spawn_world_batch(extra_k, &finalists, det_rng, data);
                            }
                            return;
                        }
                    }
                }
            }

            // Gen-4.1 Stage 3: Championship Tiebreaker
            if self.timed_out_stage == 0
                && self.stage == 2
                && self.eff_verify_stage3_worlds > 0
                && self.cfg.verify_stage3_t_thresh > 0.0
            {
                let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
                let mut active: Vec<usize> = (0..self.macro_cands.len())
                    .filter(|&i| self.cand_cnts[i] == max_cnt)
                    .collect();
                if active.len() >= 2 {
                    active.sort_by(|&a, &b| {
                        self.cand_score_at(b)
                            .total_cmp(&self.cand_score_at(a))
                            .then_with(|| a.cmp(&b))
                    });
                    let best = active[0];
                    let top_root = self.macro_cands[best].root_idx;
                    if let Some(&runner_up) = active
                        .iter()
                        .skip(1)
                        .find(|&&i| self.macro_cands[i].root_idx != top_root)
                    {
                        let t_s3 = if self.cfg.macro_pac_t_stop > 0.0 {
                            self.paired_crn_t_dimensionless(best, runner_up).0
                        } else {
                            self.paired_crn_t(best, runner_up)
                        };
                        if t_s3 < self.cfg.verify_stage3_t_thresh {
                            if self.budget_exceeded() {
                                self.timed_out_stage = 3;
                            } else {
                                self.stage = 3;
                                let extra3 = self.eff_verify_stage3_worlds;
                                let pair = [best, runner_up];
                                if self.cfg.macro_pac_t_stop > 0.0 {
                                    let batch_w = self.cfg.macro_pac_batch_worlds.max(1);
                                    let first_k = batch_w.min(extra3);
                                    self.macro_pac_active_cands = pair.to_vec();
                                    self.macro_stage3_remaining = extra3.saturating_sub(first_k);
                                    self.spawn_world_batch(first_k, &pair, det_rng, data);
                                } else {
                                    self.spawn_world_batch(extra3, &pair, det_rng, data);
                                }
                                return;
                            }
                        }
                    }
                }
            }
        }

        self.finalize_now();
    }

    #[inline]
    fn eff_prior_term(&self, pos: usize) -> f32 {
        let lp = self.macro_cands[pos].prior_logp;
        if self.is_force_upgrade_root() {
            if self.cfg.upgrade_prior_weight >= 0.0 {
                self.cfg.upgrade_prior_weight * lp
            } else {
                self.cfg.prior_weight * lp.max(-3.5)
            }
        } else {
            self.cfg.prior_weight * lp
        }
    }

    #[inline]
    fn cand_score_at(&self, pos: usize) -> f32 {
        let q = self.cand_sums[pos] / (self.cand_cnts[pos].max(1) as f32);
        q + self.eff_prior_term(pos)
    }

    fn finish_greedy(&mut self) {
        self.result = Some(MacroResult {
            chosen_idx: self.greedy_idx,
            greedy_idx: self.greedy_idx,
            searched: false,
            verified: false,
            frame_kind: self.frame_kind,
            cands: vec![self.greedy_idx],
            cand_scores: vec![0.0],
            terminal_leaves: 0,
            total_leaves: 0,
            rollout_steps_sum: 0,
            macro_pac_early_stops: 0,
            macro_selective_3ply_triggers: 0,
        });
        self.phase = MacroPhase::Done;
    }
}

// ============================================================================
// Unified Concurrent Multi-Seat Runner: Greedy / Gumbel / MacroSearch (`2..=4` seats)
// ============================================================================

#[derive(Copy, Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum UnifiedAgentSpec {
    Greedy {
        v18_housing: bool,
        max_seats: usize,
        enc_v21: bool,
        collect_history: bool,
    },
    Gumbel {
        strategic_sims: u32,
        build_sims: u32,
        sub_sims: u32,
        num_worlds: usize,
        c_scale: f32,
        q_rescale_floor: f32,
        privileged_value: bool,
        v18_housing: bool,
        max_seats: usize,
        enc_v21: bool,
        collect_history: bool,
    },
    Macro(MacroConfig),
}

impl UnifiedAgentSpec {
    #[inline]
    pub fn v18_housing(&self) -> bool {
        match *self {
            Self::Greedy {
                v18_housing,
                enc_v21,
                ..
            } => v18_housing || enc_v21,
            Self::Gumbel {
                v18_housing,
                enc_v21,
                ..
            } => v18_housing || enc_v21,
            Self::Macro(c) => c.v18_housing || c.enc_v21,
        }
    }

    #[inline]
    pub fn enc_v21(&self) -> bool {
        match *self {
            Self::Greedy { enc_v21, .. } => enc_v21,
            Self::Gumbel { enc_v21, .. } => enc_v21,
            Self::Macro(c) => c.enc_v21,
        }
    }

    #[inline]
    pub fn collect_history(&self) -> bool {
        match *self {
            Self::Greedy {
                collect_history,
                enc_v21,
                ..
            } => collect_history || enc_v21,
            Self::Gumbel {
                collect_history,
                enc_v21,
                ..
            } => collect_history || enc_v21,
            Self::Macro(c) => c.collect_history || c.enc_v21,
        }
    }

    #[inline]
    pub fn privileged_value(&self) -> bool {
        match *self {
            Self::Greedy { .. } => false,
            Self::Gumbel {
                privileged_value, ..
            } => privileged_value,
            Self::Macro(c) => c.use_privileged_value,
        }
    }

    #[inline]
    pub fn max_seats(&self) -> usize {
        match *self {
            Self::Greedy { max_seats, .. } => max_seats,
            Self::Gumbel { max_seats, .. } => max_seats,
            Self::Macro(c) => c.max_seats,
        }
    }

    #[inline]
    pub fn set_max_seats(&mut self, ms: usize) {
        match self {
            Self::Greedy { max_seats, .. } => *max_seats = ms,
            Self::Gumbel { max_seats, .. } => *max_seats = ms,
            Self::Macro(c) => c.max_seats = ms,
        }
    }
}

/// Per-seat behavioral audit stats for `MacroH2HRunner` (all 19 `AuditSeatStats` fields + `first_upg_taken`).
#[derive(Clone, Debug)]
pub struct MacroSeatStats {
    pub score: i32,
    pub turns: u16,
    pub final_appeal: i32,
    pub final_cons: i32,
    pub upgrades_mask: u8,
    pub enclosure_sizes: [u16; 5],
    pub pavilion_cnt: u16,
    pub kiosk_cnt: u16,
    pub special_bldg_cnt: u16,
    pub animals_played: u16,
    pub sponsors_played: u16,
    pub projects_supported: u16,
    pub first_proj_turn: u16,
    pub first_upg_turn: u16,
    pub first_upg_taken: u8,
    pub turn10_appeal: i16,
    pub turn10_cons: i16,
    pub break2_turn: u16,
    pub break2_appeal: i16,
    pub break2_cons: i16,
}

/// Multi-seat (`2..=4`) game result returned by `MacroH2HRunner::results`.
#[derive(Clone, Debug)]
pub struct MacroGameResult {
    pub seed: u64,
    pub seat_a: u8,
    pub n_players: u8,
    pub ruleset: Ruleset,
    pub marine_draft: bool,
    pub peaceful: bool,
    pub map_id: MapId,
    pub seat_maps: SmallVec<[MapId; MAX_PLAYERS]>,
    pub scores: SmallVec<[i32; MAX_PLAYERS]>,
    pub winners: Vec<u8>,
    pub outcomes: SmallVec<[f32; MAX_PLAYERS]>,
    pub margins: SmallVec<[f32; MAX_PLAYERS]>,
    pub ranks: SmallVec<[f32; MAX_PLAYERS]>,
    pub decisions: u32,
    pub truncated: bool,
    pub seats: SmallVec<[MacroSeatStats; MAX_PLAYERS]>,
}

enum SlotMode {
    GreedyWait {
        model_id: u8,
        opts: Vec<ActionKey>,
    },
    GumbelWait {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<GumbelSearch>,
    },
    MacroWait {
        model_id: u8,
        opts: Vec<ActionKey>,
        search: Box<MacroSearch>,
    },
    Finished,
}

#[derive(Default, Clone, Debug)]
pub struct MacroTelemetry {
    pub decisions_a: u64,
    pub decisions_b: u64,
    pub searches_a: u64,
    pub verified_a: u64,
    pub overrides_a: u64,
    pub terminal_leaves_a: u64,
    pub total_leaves_a: u64,
    pub rollout_steps_a: u64,
    pub by_frame_a: HashMap<&'static str, (u64, u64, u64)>,
    pub upgrade_switch_counts: [u32; 5],
    pub macro_pac_early_stops_a: u64,
    pub macro_selective_3ply_triggers_a: u64,
    pub searches_b: u64,
    pub verified_b: u64,
    pub overrides_b: u64,
    pub terminal_leaves_b: u64,
    pub total_leaves_b: u64,
    pub rollout_steps_b: u64,
    pub by_frame_b: HashMap<&'static str, (u64, u64, u64)>,
    pub upgrade_switch_counts_b: [u32; 5],
    pub macro_pac_early_stops_b: u64,
    pub macro_selective_3ply_triggers_b: u64,
}

#[derive(Copy, Clone, Debug)]
struct SeatRhythm {
    first_proj_turn: u16,
    first_upg_turn: u16,
    first_upg_taken: u8,
    turn10_done: bool,
    turn10_appeal: i16,
    turn10_cons: i16,
    break2_done: bool,
    break2_turn: u16,
    break2_appeal: i16,
    break2_cons: i16,
}

impl Default for SeatRhythm {
    fn default() -> Self {
        Self {
            first_proj_turn: 0,
            first_upg_turn: 0,
            first_upg_taken: 255,
            turn10_done: false,
            turn10_appeal: 0,
            turn10_cons: 0,
            break2_done: false,
            break2_turn: 0,
            break2_appeal: 0,
            break2_cons: 0,
        }
    }
}

struct UnifiedSlot {
    seed: u64,
    seat_a: u8,
    state: GameState,
    rng: GameRng,
    knowledge: SmallVec<[PublicKnowledgeTracker; MAX_PLAYERS]>,
    history: PublicHistoryTracker,
    decisions: u32,
    decisions_a: u32,
    decisions_b: u32,
    searches_a: u64,
    verified_a: u64,
    overrides_a: u64,
    terminal_leaves_a: u64,
    total_leaves_a: u64,
    rollout_steps_a: u64,
    by_frame_a: HashMap<&'static str, (u64, u64, u64)>,
    upgrade_switch_counts: [u32; 5],
    macro_pac_early_stops_a: u64,
    macro_selective_3ply_triggers_a: u64,
    searches_b: u64,
    verified_b: u64,
    overrides_b: u64,
    terminal_leaves_b: u64,
    total_leaves_b: u64,
    rollout_steps_b: u64,
    by_frame_b: HashMap<&'static str, (u64, u64, u64)>,
    upgrade_switch_counts_b: [u32; 5],
    macro_pac_early_stops_b: u64,
    macro_selective_3ply_triggers_b: u64,
    last_break_pos: i32,
    breaks_seen: u16,
    rhythm: SmallVec<[SeatRhythm; MAX_PLAYERS]>,
    mode: SlotMode,
}

impl UnifiedSlot {
    fn update_rhythm(&mut self) {
        if self.state.break_pos < self.last_break_pos {
            self.breaks_seen = self.breaks_seen.saturating_add(1);
        }
        self.last_break_pos = self.state.break_pos;
        let n_p = self.state.n_players();
        for seat in 0..n_p {
            let pl = &self.state.players[seat];
            let r = &mut self.rhythm[seat];
            if r.first_proj_turn == 0 && pl.projects_supported() > 0 {
                r.first_proj_turn = pl.turns_taken.max(1);
            }
            if r.first_upg_turn == 0 && pl.upgraded != 0 {
                r.first_upg_turn = pl.turns_taken.max(1);
                r.first_upg_taken = pl.upgraded.trailing_zeros() as u8;
            }
            if !r.turn10_done && pl.turns_taken >= 10 {
                r.turn10_done = true;
                r.turn10_appeal = pl.appeal as i16;
                r.turn10_cons = pl.conservation as i16;
            }
            if !r.break2_done && self.breaks_seen >= 2 {
                r.break2_done = true;
                r.break2_turn = pl.turns_taken;
                r.break2_appeal = pl.appeal as i16;
                r.break2_cons = pl.conservation as i16;
            }
        }
    }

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
    }

    fn setup_next_decision(&mut self, specs: [UnifiedAgentSpec; 2], data: &GameData) {
        self.update_rhythm();
        if self.decisions >= MAX_EVAL_DECISIONS {
            self.mode = SlotMode::Finished;
            return;
        }
        let mut opts = Vec::new();
        while !self.state.over {
            let cur = engine::legal_options(&self.state, data);
            if cur.len() != 1 {
                opts = cur;
                break;
            }
            let actor = engine::to_move(&self.state);
            let snap = PublicPreSnap::capture(&self.state, actor);
            let evs = public_events::capture_public_events(|| {
                engine::step_trusted(&mut self.state, &cur[0], data);
            });
            self.history
                .record_public_action_snap(actor, &snap, &cur[0], &self.state, data);
            for tk in &mut self.knowledge {
                tk.observe_all(&evs);
            }
        }
        self.update_rhythm();
        if self.state.over || opts.is_empty() {
            self.mode = SlotMode::Finished;
            return;
        }
        let actor = engine::to_move(&self.state);
        let model_id: u8 = if actor == self.seat_a { 0 } else { 1 };
        match specs[model_id as usize] {
            UnifiedAgentSpec::Greedy { .. } => {
                self.mode = SlotMode::GreedyWait { model_id, opts };
            }
            UnifiedAgentSpec::Gumbel {
                strategic_sims,
                build_sims,
                sub_sims,
                num_worlds,
                c_scale,
                q_rescale_floor,
                privileged_value,
                ..
            } => {
                let cfg = GumbelConfig {
                    full_sims_strategic: strategic_sims,
                    fast_sims_strategic: strategic_sims,
                    full_sims_build: build_sims,
                    sub_sims,
                    fast_sims_sub: sub_sims,
                    full_search_prob: 1.0,
                    add_gumbel_noise: false,
                    c_scale,
                    q_rescale_floor,
                    use_privileged_value: privileged_value,
                    num_worlds: num_worlds.max(1),
                    ..GumbelConfig::default()
                };
                let search =
                    GumbelSearch::start(&self.state, opts.clone(), cfg, &mut self.rng, data);
                self.mode = SlotMode::GumbelWait {
                    model_id,
                    opts,
                    search: Box::new(search),
                };
            }
            UnifiedAgentSpec::Macro(mcfg) => {
                let search = MacroSearch::start_with_knowledge_and_tracker(
                    &self.state,
                    opts.clone(),
                    mcfg,
                    Some(&self.knowledge[actor as usize]),
                    Some(&self.history),
                    data,
                );
                self.mode = SlotMode::MacroWait {
                    model_id,
                    opts,
                    search: Box::new(search),
                };
            }
        }
    }
}

fn collect_macro_seat_stats(
    state: &GameState,
    seat: usize,
    rhythm: &SeatRhythm,
    data: &GameData,
) -> MacroSeatStats {
    let pl = &state.players[seat];
    let mut enc = [0u16; 5];
    let mut pav = 0u16;
    let mut kiosk = 0u16;
    let mut spec = 0u16;
    for b in &pl.zoo.buildings {
        if b.cells == 0 {
            continue;
        }
        match b.kind {
            BuildingKind::Enclosure => {
                let sz = (b.size.clamp(1, 5) - 1) as usize;
                enc[sz] += 1;
            }
            BuildingKind::Pavilion => pav += 1,
            BuildingKind::Kiosk => kiosk += 1,
            BuildingKind::PettingZoo
            | BuildingKind::ReptileHouse
            | BuildingKind::Aviary
            | BuildingKind::SmallAquarium
            | BuildingKind::LargeAquarium => spec += 1,
            _ => {}
        }
    }
    let mut animals = 0u16;
    let mut sponsors = 0u16;
    for &cid in &pl.zoo_cards {
        match data.card(cid).card_type {
            CardType::Animal => animals += 1,
            CardType::Sponsor => sponsors += 1,
            _ => {}
        }
    }
    MacroSeatStats {
        score: state
            .scores
            .as_ref()
            .and_then(|s| s.get(seat).copied())
            .unwrap_or_else(|| pl.victory_points()),
        turns: pl.turns_taken,
        final_appeal: pl.appeal,
        final_cons: pl.conservation,
        upgrades_mask: pl.upgraded,
        enclosure_sizes: enc,
        pavilion_cnt: pav,
        kiosk_cnt: kiosk,
        special_bldg_cnt: spec,
        animals_played: animals,
        sponsors_played: sponsors,
        projects_supported: pl.projects_supported() as u16,
        first_proj_turn: rhythm.first_proj_turn,
        first_upg_turn: rhythm.first_upg_turn,
        first_upg_taken: rhythm.first_upg_taken,
        turn10_appeal: if rhythm.turn10_done {
            rhythm.turn10_appeal
        } else {
            pl.appeal as i16
        },
        turn10_cons: if rhythm.turn10_done {
            rhythm.turn10_cons
        } else {
            pl.conservation as i16
        },
        break2_turn: if rhythm.break2_done {
            rhythm.break2_turn
        } else {
            pl.turns_taken
        },
        break2_appeal: if rhythm.break2_done {
            rhythm.break2_appeal
        } else {
            pl.appeal as i16
        },
        break2_cons: if rhythm.break2_done {
            rhythm.break2_cons
        } else {
            pl.conservation as i16
        },
    }
}

/// Metadata returned by zero-copy `MacroH2HRunner::next_batch_into`.
#[derive(Copy, Clone, Debug)]
pub struct PackedMacroMeta {
    pub model_id: u8,
    pub kind: MacroBatchKind,
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub privileged: bool,
}

struct CollectedQueue<'a> {
    items: Vec<(&'a GameState, &'a [ActionKey])>,
    hist_trackers: Vec<Option<&'a PublicHistoryTracker>>,
    targets: Vec<(usize, usize)>,
    counts: Vec<usize>,
    value_score_centers: Vec<f32>,
    enc_cfg: EncodeConfig,
    side_counts: (usize, usize),
}

pub struct MacroH2HRunner {
    specs: [UnifiedAgentSpec; 2],
    slots: Vec<UnifiedSlot>,
    pool: rayon::ThreadPool,
    max_batch_size: usize,
    merge_same_model: bool,
    last_batch_side_counts: (usize, usize),
    pending_key: Option<(u8, MacroBatchKind)>,
    pending_targets: Vec<(usize, usize)>,
    pending_counts: Vec<usize>,
    /// Per-`(model_id, batch_kind)` dispatch wait age + last served model (`RT-71` anti-starvation).
    queue_wait_age: [[u32; 3]; 2],
    last_served_model: u8,
    last_value_score_centers: Vec<f32>,
}

impl MacroH2HRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        games: &[(u64, u8)],
        map_pool: &[MapId],
        spec_a: UnifiedAgentSpec,
        spec_b: UnifiedAgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
        Self::new_with_config(
            games,
            map_pool,
            &[],
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            max_batch_size,
            use_py_rng,
            2,
            Ruleset::Marine,
            true,
            false,
            PROMO_ALL,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_config(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: UnifiedAgentSpec,
        spec_b: UnifiedAgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        n_players: u8,
        ruleset: Ruleset,
        marine_draft: bool,
        peaceful: bool,
        promo_packs: u8,
        data: &GameData,
    ) -> Self {
        let n_p = n_players as usize;
        assert!(
            (2..=MAX_PLAYERS).contains(&n_p),
            "n_players must be 2..=4, got {n_p}"
        );
        let a_maps: &[MapId] = if a_map_pool.is_empty() {
            &[MapId::Map0]
        } else {
            a_map_pool
        };
        let mut seed_to_idx: HashMap<u64, usize> = HashMap::new();
        let game_pair_maps: Vec<(MapId, MapId)> = games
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
            .expect("failed to build macro h2h rayon pool");
        let specs = [spec_a, spec_b];
        let slots: Vec<UnifiedSlot> = pool.install(|| {
            games
                .par_iter()
                .enumerate()
                .map(|(gi, &(seed, seat_a))| {
                    assert!(
                        (seat_a as usize) < n_p,
                        "seat_a={seat_a} out of range for n_players={n_p}"
                    );
                    let (am, bm) = game_pair_maps[gi];
                    let mut seat_maps: SmallVec<[MapId; MAX_PLAYERS]> = SmallVec::new();
                    for s in 0..n_p {
                        seat_maps.push(if s as u8 == seat_a { am } else { bm });
                    }
                    let cfg = GameConfig::with_seat_maps_slice(
                        n_players,
                        ruleset,
                        marine_draft,
                        peaceful,
                        promo_packs,
                        &seat_maps,
                    );
                    let (state, init_evs) = public_events::capture_public_events_ret(|| {
                        engine::new_game_with_config(seed, &cfg, data, use_py_rng)
                    });
                    let mut knowledge: SmallVec<[PublicKnowledgeTracker; MAX_PLAYERS]> =
                        (0..n_p)
                            .map(|s| PublicKnowledgeTracker::new_for_players(s as u8, n_players))
                            .collect();
                    for tk in &mut knowledge {
                        tk.observe_all(&init_evs);
                    }
                    // RT-63: Derive determinization RNG strictly from `(det_base_seed, seed)` (NO `^ gi`!)
                    // so cyclic seat-rotation games sharing `seed` receive identical CRN determinization streams
                    // (exact 0.000 VP paired diff for mirror X vs X across 2P/3P/4P).
                    let rng = GameRng::fast(
                        det_base_seed ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    let init_bp = state.break_pos;
                    let mut sl = UnifiedSlot {
                        seed,
                        seat_a,
                        state,
                        rng,
                        knowledge,
                        history: PublicHistoryTracker::new(),
                        decisions: 0,
                        decisions_a: 0,
                        decisions_b: 0,
                        searches_a: 0,
                        verified_a: 0,
                        overrides_a: 0,
                        terminal_leaves_a: 0,
                        total_leaves_a: 0,
                        rollout_steps_a: 0,
                        by_frame_a: HashMap::new(),
                        upgrade_switch_counts: [0; 5],
                        macro_pac_early_stops_a: 0,
                        macro_selective_3ply_triggers_a: 0,
                        searches_b: 0,
                        verified_b: 0,
                        overrides_b: 0,
                        terminal_leaves_b: 0,
                        total_leaves_b: 0,
                        rollout_steps_b: 0,
                        by_frame_b: HashMap::new(),
                        upgrade_switch_counts_b: [0; 5],
                        macro_pac_early_stops_b: 0,
                        macro_selective_3ply_triggers_b: 0,
                        last_break_pos: init_bp,
                        breaks_seen: 0,
                        rhythm: SmallVec::from_elem(SeatRhythm::default(), n_p),
                        mode: SlotMode::Finished,
                    };
                    sl.setup_next_decision(specs, data);
                    sl
                })
                .collect()
        });
        Self {
            specs,
            slots,
            pool,
            max_batch_size: max_batch_size.max(64),
            merge_same_model: false,
            last_batch_side_counts: (0, 0),
            pending_key: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
            queue_wait_age: [[0; 3]; 2],
            last_served_model: 1,
            last_value_score_centers: Vec::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.mode, SlotMode::Finished))
    }

    #[inline]
    pub fn model_enc_v21(&self, model_id: u8) -> bool {
        self.specs
            .get(model_id as usize)
            .is_some_and(UnifiedAgentSpec::enc_v21)
    }

    pub fn last_value_score_centers(&self) -> &[f32] {
        &self.last_value_score_centers
    }

    pub fn last_batch_side_counts(&self) -> (usize, usize) {
        self.last_batch_side_counts
    }

    /// Opt-in same-model batch coalescing: merges `model_id=0` and `model_id=1` into unified
    /// queues (`mid=0`) when both seats evaluate the identical neural checkpoint & encoder mode,
    /// doubling batch saturation without affecting game RNG or per-side telemetry.
    pub fn set_merge_same_model(&mut self, enable: bool) -> Result<(), String> {
        if !enable {
            self.merge_same_model = false;
            return Ok(());
        }
        let s0 = self.specs[0];
        let s1 = self.specs[1];
        let mut mismatches: Vec<&'static str> = Vec::new();
        if s0.enc_v21() != s1.enc_v21() {
            mismatches.push("enc_v21");
        }
        if s0.v18_housing() != s1.v18_housing() {
            mismatches.push("v18_housing");
        }
        if s0.collect_history() != s1.collect_history() {
            mismatches.push("collect_history");
        }
        if s0.privileged_value() != s1.privileged_value() {
            mismatches.push("privileged_value");
        }
        if s0.max_seats() != s1.max_seats() {
            mismatches.push("max_seats");
        }
        if !mismatches.is_empty() {
            self.merge_same_model = false;
            return Err(format!(
                "set_merge_same_model(true) refused due to heterogeneous seat specs: {}",
                mismatches.join(", ")
            ));
        }
        self.merge_same_model = true;
        Ok(())
    }

    fn need_privileged_for(&self, model_id: u8, kind: MacroBatchKind) -> bool {
        let check_one = |mid: usize| -> bool {
            let spec = self.specs[mid];
            match (kind, spec) {
                (MacroBatchKind::ValueOnly, UnifiedAgentSpec::Macro(mc)) => mc.use_privileged_value,
                (
                    MacroBatchKind::PolicyAndValue,
                    UnifiedAgentSpec::Gumbel {
                        privileged_value, ..
                    },
                ) => privileged_value,
                _ => false,
            }
        };
        if self.merge_same_model {
            check_one(0) || check_one(1)
        } else {
            check_one(model_id as usize)
        }
    }

    fn estimate_queue_sizes(&self) -> ([[usize; 3]; 2], [usize; 2]) {
        let mut q_est = [[0usize; 3]; 2];
        let mut q_greedy_slots = [0usize; 2];
        for sl in &self.slots {
            match &sl.mode {
                SlotMode::GreedyWait { model_id, .. } => {
                    let qm = if self.merge_same_model {
                        0usize
                    } else {
                        *model_id as usize
                    };
                    q_est[qm][0] += 1;
                    q_greedy_slots[qm] += 1;
                }
                SlotMode::GumbelWait {
                    model_id, search, ..
                } => {
                    let qm = if self.merge_same_model {
                        0usize
                    } else {
                        *model_id as usize
                    };
                    q_est[qm][2] += search.pending_evals().len();
                }
                SlotMode::MacroWait {
                    model_id, search, ..
                } => {
                    let qm = if self.merge_same_model {
                        0usize
                    } else {
                        *model_id as usize
                    };
                    match search.pending_kind() {
                        Some(MacroBatchKind::PolicyOnly) => {
                            let cnt = match search.phase {
                                MacroPhase::NeedRootPolicy => 1,
                                MacroPhase::NeedMacroSubPolicy => {
                                    search.sub_probes.iter().filter(|p| !p.done).count()
                                }
                                MacroPhase::RolloutPolicy => search
                                    .branches
                                    .iter()
                                    .filter(|b| !b.rollout_done && b.pending_anchor == 0)
                                    .count(),
                                _ => 0,
                            };
                            q_est[qm][0] += cnt;
                        }
                        Some(MacroBatchKind::ValueOnly) => {
                            let cnt = search
                                .branches
                                .iter()
                                .filter(|b| {
                                    b.pending_anchor > 0
                                        || (b.rollout_done && b.score.is_none() && !b.is_terminal)
                                })
                                .count();
                            q_est[qm][1] += cnt;
                        }
                        _ => {}
                    }
                }
                SlotMode::Finished => {}
            }
        }
        (q_est, q_greedy_slots)
    }

    #[inline]
    fn batch_kind_idx(kind: MacroBatchKind) -> usize {
        match kind {
            MacroBatchKind::PolicyOnly => 0,
            MacroBatchKind::ValueOnly => 1,
            MacroBatchKind::PolicyAndValue => 2,
        }
    }

    fn record_queue_dispatched(&mut self, served_m: u8, kind: MacroBatchKind, q_est: &[[usize; 3]; 2]) {
        let served_k = Self::batch_kind_idx(kind);
        for (m, row) in q_est.iter().enumerate() {
            for (k, &sz) in row.iter().enumerate() {
                if m == served_m as usize && k == served_k {
                    self.queue_wait_age[m][k] = 0;
                } else if sz > 0 {
                    self.queue_wait_age[m][k] = self.queue_wait_age[m][k].saturating_add(1);
                } else {
                    self.queue_wait_age[m][k] = 0;
                }
            }
        }
        self.last_served_model = served_m;
    }

    /// Fair anti-starvation queue selection (`RT-71`): coalesces small `ValueOnly` batches behind
    /// saturated `PolicyOnly` waves without starving either queue, and alternates Side A / Side B
    /// fairly when both models have saturated queues.
    fn select_next_queue(&self) -> Option<(u8, MacroBatchKind, usize)> {
        let (q_est, q_greedy_slots) = self.estimate_queue_sizes();
        let cap_upper = if self.slots.len() <= 100 { 1024 } else { 1536 };
        let cap_half = (self.max_batch_size / 2).clamp(256, cap_upper);

        let mut starve_pick: Option<(u8, usize, usize, u32)> = None;
        for (m, row) in q_est.iter().enumerate() {
            for (k, &sz) in row.iter().enumerate() {
                if sz == 0 {
                    continue;
                }
                let age = self.queue_wait_age[m][k];
                let hit = (k == 1 && ((sz >= 256 && age >= 8) || age >= 16))
                    || ((k == 0 || k == 2) && age >= 8);
                if hit {
                    let better = match starve_pick {
                        None => true,
                        Some((pm, _, psz, page)) => {
                            (age, sz, usize::from(m as u8 != self.last_served_model))
                                > (page, psz, usize::from(pm != self.last_served_model))
                        }
                    };
                    if better {
                        starve_pick = Some((m as u8, k, sz, age));
                    }
                }
            }
        }
        if let Some((best_m, best_k_idx, best_sz, _)) = starve_pick {
            let kind = match best_k_idx {
                0 => MacroBatchKind::PolicyOnly,
                1 => MacroBatchKind::ValueOnly,
                _ => MacroBatchKind::PolicyAndValue,
            };
            return Some((best_m, kind, best_sz));
        }

        let pref_m = 1u8.saturating_sub(self.last_served_model) as usize;
        let max_per_m = [
            q_est[0].iter().copied().max().unwrap_or(0),
            q_est[1].iter().copied().max().unwrap_or(0),
        ];
        let mut best_m = 0u8;
        let mut best_k_idx = 0usize;
        let mut best_sz = 0usize;
        if max_per_m[0] >= cap_half && max_per_m[1] >= cap_half {
            for (k, &sz) in q_est[pref_m].iter().enumerate() {
                if sz > best_sz {
                    best_sz = sz;
                    best_m = pref_m as u8;
                    best_k_idx = k;
                }
            }
        } else {
            for (m, row) in q_est.iter().enumerate() {
                for (k, &sz) in row.iter().enumerate() {
                    if sz > best_sz
                        || (sz > 0 && sz == best_sz && m == pref_m && best_m as usize != pref_m)
                    {
                        best_sz = sz;
                        best_m = m as u8;
                        best_k_idx = k;
                    }
                }
            }
        }
        if best_sz > 0 && best_sz < cap_half {
            for (m, &gcnt) in q_greedy_slots.iter().enumerate() {
                if gcnt >= 24 && q_est[m][0] == gcnt {
                    best_m = m as u8;
                    best_k_idx = 0;
                    best_sz = gcnt;
                    break;
                }
            }
        }
        if best_sz == 0 {
            return None;
        }
        let kind = match best_k_idx {
            0 => MacroBatchKind::PolicyOnly,
            1 => MacroBatchKind::ValueOnly,
            _ => MacroBatchKind::PolicyAndValue,
        };
        Some((best_m, kind, best_sz))
    }

    fn collect_items_for_queue<'a>(
        &'a self,
        best_m: u8,
        kind: MacroBatchKind,
        best_sz: usize,
        empty_opts: &'a [ActionKey],
    ) -> CollectedQueue<'a> {
        let spec = self.specs[best_m as usize];
        let want_v21 = spec.enc_v21();
        let cap = self.max_batch_size;
        let mut items: Vec<(&'a GameState, &'a [ActionKey])> = Vec::with_capacity(cap.min(best_sz));
        let mut hist_trackers: Vec<Option<&'a PublicHistoryTracker>> = if want_v21 {
            Vec::with_capacity(cap.min(best_sz))
        } else {
            Vec::new()
        };
        let mut targets: Vec<(usize, usize)> = Vec::with_capacity(cap.min(best_sz));
        let mut counts: Vec<usize> = Vec::with_capacity(cap.min(best_sz));
        let mut value_score_centers: Vec<f32> = if kind == MacroBatchKind::ValueOnly {
            Vec::with_capacity(cap.min(best_sz))
        } else {
            Vec::new()
        };

        let mut side_counts = [0usize; 2];
        for (si, sl) in self.slots.iter().enumerate() {
            if !items.is_empty() && items.len() >= cap {
                break;
            }
            let prev_len = items.len();
            let mut trackers_emitted = false;
            let mut slot_mid = best_m as usize;
            match &sl.mode {
                SlotMode::GreedyWait { model_id, opts }
                    if (self.merge_same_model || *model_id == best_m)
                        && kind == MacroBatchKind::PolicyOnly =>
                {
                    slot_mid = *model_id as usize;
                    items.push((&sl.state, opts.as_slice()));
                    targets.push((si, usize::MAX));
                    counts.push(opts.len());
                }
                SlotMode::GumbelWait {
                    model_id, search, ..
                } if (self.merge_same_model || *model_id == best_m)
                    && kind == MacroBatchKind::PolicyAndValue =>
                {
                    slot_mid = *model_id as usize;
                    let pe = search.pending_evals();
                    if !items.is_empty() && items.len() + pe.len() > cap {
                        break;
                    }
                    for (wi, st, opts) in pe {
                        items.push((st, opts));
                        targets.push((si, wi));
                        counts.push(opts.len());
                    }
                }
                SlotMode::MacroWait {
                    model_id, search, ..
                } if (self.merge_same_model || *model_id == best_m) => {
                    slot_mid = *model_id as usize;
                    if kind == MacroBatchKind::PolicyOnly {
                        search.collect_pending_policy_with_trackers(
                            si,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            if want_v21 {
                                Some(&mut hist_trackers)
                            } else {
                                None
                            },
                            cap,
                        );
                        trackers_emitted = want_v21;
                    } else if kind == MacroBatchKind::ValueOnly {
                        search.collect_pending_value_with_trackers(
                            si,
                            empty_opts,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            if want_v21 {
                                Some(&mut hist_trackers)
                            } else {
                                None
                            },
                            &mut value_score_centers,
                            cap,
                        );
                        trackers_emitted = want_v21;
                    }
                }
                _ => {}
            }
            let added = items.len() - prev_len;
            if added > 0 {
                side_counts[slot_mid.min(1)] += added;
            }
            if want_v21 && !trackers_emitted && added > 0 {
                for _ in 0..added {
                    hist_trackers.push(Some(&sl.history));
                }
            }
        }

        let privileged = self.need_privileged_for(best_m, kind);
        let enc_cfg = EncodeConfig {
            max_seats: spec.max_seats(),
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: spec.v18_housing(),
            euclid_rel_seat: false,
        };
        CollectedQueue {
            items,
            hist_trackers,
            targets,
            counts,
            value_score_centers,
            enc_cfg,
            side_counts: (side_counts[0], side_counts[1]),
        }
    }

    /// Inspect which `(model_id, kind, need_privileged)` batch is ready next without mutating state.
    pub fn peek_next_batch(&self) -> Option<(u8, MacroBatchKind, bool)> {
        let (mid, kind, _) = self.select_next_queue()?;
        Some((mid, kind, self.need_privileged_for(mid, kind)))
    }

    /// Zero-copy packed batch encoder writing directly into caller-owned pinned staging buffers.
    /// Strictly idempotent on `Err(PpoError::BufferTooSmall(_))`: never marks a batch pending on
    /// overflow so the caller can grow `option_cap` and retry immediately.
    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedMacroMeta>, PpoError> {
        if self.pending_key.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_into".to_string(),
            ));
        }
        let (q_est, _) = self.estimate_queue_sizes();
        let Some((best_m, kind, best_sz)) = self.select_next_queue() else {
            return Ok(None);
        };
        let need_opts = kind != MacroBatchKind::ValueOnly;
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for PolicyOnly / PolicyAndValue batch".to_string(),
            ));
        }
        let opt_arg = if need_opts { opt_bufs } else { None };
        let (enc_res, privileged, targets, counts, value_score_centers, side_counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let enc_res = self
                .pool
                .install(|| encode_batch_packed_into(&q.items, q.enc_cfg, data, state_bufs, opt_arg))
                .map_err(PpoError::BufferTooSmall)?;
            (
                enc_res,
                q.enc_cfg.privileged,
                q.targets,
                q.counts,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some(PackedMacroMeta {
            model_id: best_m,
            kind,
            batch_size: enc_res.batch_size,
            total_options: enc_res.total_options,
            pack_len: enc_res.pack_len,
            privileged,
        }))
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<(u8, MacroBatchKind, EncodedBatch)> {
        assert!(self.pending_key.is_none(), "submit_evals before next_batch");
        let (q_est, _) = self.estimate_queue_sizes();
        let (best_m, kind, best_sz) = self.select_next_queue()?;
        let (batch, targets, counts, value_score_centers, side_counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let batch = self.pool.install(|| encode_batch(&q.items, q.enc_cfg, data));
            (
                batch,
                q.targets,
                q.counts,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Some((best_m, kind, batch))
    }

    /// Encode the next pending queue in native Arkos 2.2 Universal `enc_v21` 3-slab format
    /// (with live per-node `PublicHistoryTracker` -> `pub_history_v2` 130d and segregated `priv_slab`).
    pub fn next_batch_v21(
        &mut self,
        data: &GameData,
    ) -> Result<Option<(u8, MacroBatchKind, EncodedBatchV21Slabs)>, PpoError> {
        if self.pending_key.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_v21".to_string(),
            ));
        }
        let (q_est, _) = self.estimate_queue_sizes();
        let Some((best_m, kind, best_sz)) = self.select_next_queue() else {
            return Ok(None);
        };
        if !self.specs[best_m as usize].enc_v21() {
            return Err(PpoError::InvalidState(format!(
                "model_id={best_m} does not have enc_v21=true; call next_batch_into/next_batch instead"
            )));
        }
        let (batch, targets, counts, value_score_centers, side_counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = q
                .items
                .iter()
                .zip(q.hist_trackers.iter())
                .map(|(&(st, opts), &ht)| (st, ht, opts))
                .collect();
            let batch = self
                .pool
                .install(|| encode_batch_v21_slabs(&v21_items, q.enc_cfg.privileged, None, data));
            (
                batch,
                q.targets,
                q.counts,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some((best_m, kind, batch)))
    }

    /// Zero-copy `enc_v21` batch encoder writing tightly packed `(B, pack_len)` 3-slab rows directly
    /// into caller-owned pinned staging buffers (`PinnedV21USlabBuffer`).
    /// Strictly idempotent on `Err(PpoError::BufferTooSmall(_))`: validates ALL capacities before
    /// mutating `pending_key`, `queue_wait_age`, `last_batch_side_counts`, or `last_value_score_centers`.
    pub fn next_batch_into_v21(
        &mut self,
        state_bufs: &mut PackedV21StateBuffers<'_>,
        opt_bufs: Option<&mut PackedV21OptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedMacroMeta>, PpoError> {
        if self.pending_key.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_into_v21".to_string(),
            ));
        }
        let (q_est, _) = self.estimate_queue_sizes();
        let Some((best_m, kind, best_sz)) = self.select_next_queue() else {
            return Ok(None);
        };
        if !self.specs[best_m as usize].enc_v21() {
            return Err(PpoError::InvalidState(format!(
                "model_id={best_m} does not have enc_v21=true; call next_batch_into/next_batch instead"
            )));
        }
        let need_opts = kind != MacroBatchKind::ValueOnly;
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for v21 PolicyOnly / PolicyAndValue batch".to_string(),
            ));
        }
        let opt_arg = if need_opts { opt_bufs } else { None };
        let (enc_meta, targets, counts, value_score_centers, side_counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = q
                .items
                .iter()
                .zip(q.hist_trackers.iter())
                .map(|(&(st, opts), &ht)| (st, ht, opts))
                .collect();
            let enc_meta = self
                .pool
                .install(|| {
                    encode_batch_v21_slabs_into(
                        &v21_items,
                        q.enc_cfg.privileged,
                        None,
                        data,
                        state_bufs,
                        opt_arg,
                    )
                })
                .map_err(PpoError::BufferTooSmall)?;
            (
                enc_meta,
                q.targets,
                q.counts,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some(PackedMacroMeta {
            model_id: best_m,
            kind,
            batch_size: enc_meta.batch_size,
            total_options: enc_meta.total_options,
            pack_len: enc_meta.pack_len,
            privileged: enc_meta.privileged,
        }))
    }

    pub fn submit_evals(&mut self, logits: &[f32], values: &[f32], data: &GameData) {
        let (_mid, kind) = self.pending_key.take().expect("no pending batch");
        let targets = std::mem::take(&mut self.pending_targets);
        let counts = std::mem::take(&mut self.pending_counts);

        let mut offsets = Vec::with_capacity(targets.len());
        let mut off = 0usize;
        for &c in &counts {
            offsets.push((off, c));
            off += c;
        }
        if kind != MacroBatchKind::ValueOnly {
            debug_assert_eq!(off, logits.len());
        }
        if kind != MacroBatchKind::PolicyOnly {
            debug_assert_eq!(values.len(), targets.len());
        }

        let mut slot_evals: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.slots.len()];
        for (pos, &(si, sub)) in targets.iter().enumerate() {
            slot_evals[si].push((sub, pos));
        }

        let specs = self.specs;
        self.pool.install(|| {
            self.slots.par_iter_mut().enumerate().for_each(|(si, sl)| {
                if slot_evals[si].is_empty() {
                    return;
                }
                match &mut sl.mode {
                    SlotMode::GreedyWait { model_id, opts } => {
                        let m_id = *model_id;
                        let (_, pos) = slot_evals[si][0];
                        let (start, cnt) = offsets[pos];
                        let sl_logits = &logits[start..start + cnt];
                        let best = (0..cnt)
                            .max_by(|&a, &b| {
                                sl_logits[a]
                                    .total_cmp(&sl_logits[b])
                                    .then_with(|| b.cmp(&a))
                            })
                            .unwrap_or(0);
                        let chosen = opts[best].clone();
                        sl.step_real(&chosen, data);
                        sl.decisions += 1;
                        if m_id == 0 {
                            sl.decisions_a += 1;
                        } else {
                            sl.decisions_b += 1;
                        }
                        sl.setup_next_decision(specs, data);
                    }
                    SlotMode::GumbelWait {
                        model_id,
                        opts,
                        search,
                    } => {
                        let m_id = *model_id;
                        for &(wi, pos) in &slot_evals[si] {
                            let (start, cnt) = offsets[pos];
                            search.apply_eval_world(
                                wi,
                                &logits[start..start + cnt],
                                values[pos],
                                data,
                            );
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("gumbel done");
                            let chosen = opts[res.chosen_idx].clone();
                            sl.step_real(&chosen, data);
                            sl.decisions += 1;
                            if m_id == 0 {
                                sl.decisions_a += 1;
                            } else {
                                sl.decisions_b += 1;
                            }
                            sl.setup_next_decision(specs, data);
                        }
                    }
                    SlotMode::MacroWait {
                        model_id,
                        opts,
                        search,
                    } => {
                        let m_id = *model_id;
                        match kind {
                            MacroBatchKind::PolicyOnly => match search.phase {
                                MacroPhase::NeedRootPolicy => {
                                    let (_, pos) = slot_evals[si][0];
                                    let (start, cnt) = offsets[pos];
                                    search.apply_root_policy(
                                        &logits[start..start + cnt],
                                        &mut sl.rng,
                                        data,
                                    );
                                }
                                MacroPhase::NeedMacroSubPolicy => {
                                    for &(pi, pos) in &slot_evals[si] {
                                        let (start, cnt) = offsets[pos];
                                        search.apply_macro_sub_policy(
                                            pi,
                                            &logits[start..start + cnt],
                                        );
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                MacroPhase::RolloutPolicy => {
                                    for &(bi, pos) in &slot_evals[si] {
                                        let (start, cnt) = offsets[pos];
                                        search.apply_rollout_policy(
                                            bi,
                                            &logits[start..start + cnt],
                                            data,
                                        );
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                _ => unreachable!(),
                            },
                            MacroBatchKind::ValueOnly => {
                                for &(bi, pos) in &slot_evals[si] {
                                    search.apply_leaf_value(bi, values[pos], data);
                                }
                                search.after_batch_update(&mut sl.rng, data);
                            }
                            MacroBatchKind::PolicyAndValue => unreachable!(),
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("macro done");
                            let chosen = opts[res.chosen_idx].clone();
                            if m_id == 0 {
                                sl.decisions_a += 1;
                                let e = sl.by_frame_a.entry(res.frame_kind).or_insert((0, 0, 0));
                                e.0 += 1;
                                if res.searched {
                                    sl.searches_a += 1;
                                    e.1 += 1;
                                    if res.verified {
                                        sl.verified_a += 1;
                                    }
                                    sl.terminal_leaves_a += res.terminal_leaves as u64;
                                    sl.total_leaves_a += res.total_leaves as u64;
                                    sl.rollout_steps_a += res.rollout_steps_sum as u64;
                                    sl.macro_pac_early_stops_a += res.macro_pac_early_stops;
                                    sl.macro_selective_3ply_triggers_a +=
                                        res.macro_selective_3ply_triggers;
                                    if res.chosen_idx != res.greedy_idx {
                                        sl.overrides_a += 1;
                                        e.2 += 1;
                                        if let ActionKey::Upgrade(ak) = &chosen {
                                            sl.upgrade_switch_counts[ak.idx()] += 1;
                                        }
                                    }
                                }
                            } else {
                                sl.decisions_b += 1;
                                let e = sl.by_frame_b.entry(res.frame_kind).or_insert((0, 0, 0));
                                e.0 += 1;
                                if res.searched {
                                    sl.searches_b += 1;
                                    e.1 += 1;
                                    if res.verified {
                                        sl.verified_b += 1;
                                    }
                                    sl.terminal_leaves_b += res.terminal_leaves as u64;
                                    sl.total_leaves_b += res.total_leaves as u64;
                                    sl.rollout_steps_b += res.rollout_steps_sum as u64;
                                    sl.macro_pac_early_stops_b += res.macro_pac_early_stops;
                                    sl.macro_selective_3ply_triggers_b +=
                                        res.macro_selective_3ply_triggers;
                                    if res.chosen_idx != res.greedy_idx {
                                        sl.overrides_b += 1;
                                        e.2 += 1;
                                        if let ActionKey::Upgrade(ak) = &chosen {
                                            sl.upgrade_switch_counts_b[ak.idx()] += 1;
                                        }
                                    }
                                }
                            }
                            sl.step_real(&chosen, data);
                            sl.decisions += 1;
                            sl.setup_next_decision(specs, data);
                        }
                    }
                    SlotMode::Finished => unreachable!(),
                }
            });
        });
    }

    pub fn results(&self, data: &GameData) -> Vec<MacroGameResult> {
        self.slots
            .iter()
            .map(|sl| {
                let (sc_arr, tb_arr, n_p) = state_scores_and_tiebreaks(&sl.state);
                let scores = SmallVec::from_slice(&sc_arr[..n_p]);
                let (outs_arr, mgns_arr, rnks_arr) =
                    hybrid_rank_outcomes_and_margins(&sc_arr[..n_p], &tb_arr[..n_p]);
                let truncated = !sl.state.over;
                let winners = if truncated {
                    Vec::new()
                } else {
                    engine::winners(&sl.state).to_vec()
                };
                let mut seats = SmallVec::new();
                for s in 0..n_p {
                    seats.push(collect_macro_seat_stats(&sl.state, s, &sl.rhythm[s], data));
                }
                MacroGameResult {
                    seed: sl.seed,
                    seat_a: sl.seat_a,
                    n_players: n_p as u8,
                    ruleset: sl.state.ruleset,
                    marine_draft: sl.state.draft_enabled,
                    peaceful: sl.state.peaceful,
                    map_id: sl.state.map_id_for(sl.seat_a),
                    seat_maps: sl.state.seat_maps.clone(),
                    scores,
                    winners,
                    outcomes: SmallVec::from_slice(&outs_arr[..n_p]),
                    margins: SmallVec::from_slice(&mgns_arr[..n_p]),
                    ranks: SmallVec::from_slice(&rnks_arr[..n_p]),
                    decisions: sl.decisions,
                    truncated,
                    seats,
                }
            })
            .collect()
    }

    pub fn telemetry(&self) -> MacroTelemetry {
        let mut t = MacroTelemetry::default();
        for sl in &self.slots {
            t.decisions_a += sl.decisions_a as u64;
            t.decisions_b += sl.decisions_b as u64;
            t.searches_a += sl.searches_a;
            t.verified_a += sl.verified_a;
            t.overrides_a += sl.overrides_a;
            t.terminal_leaves_a += sl.terminal_leaves_a;
            t.total_leaves_a += sl.total_leaves_a;
            t.rollout_steps_a += sl.rollout_steps_a;
            t.macro_pac_early_stops_a += sl.macro_pac_early_stops_a;
            t.macro_selective_3ply_triggers_a += sl.macro_selective_3ply_triggers_a;
            for (&k, &(tot, srch, ov)) in &sl.by_frame_a {
                let e = t.by_frame_a.entry(k).or_insert((0, 0, 0));
                e.0 += tot;
                e.1 += srch;
                e.2 += ov;
            }
            for (dst, &src) in t
                .upgrade_switch_counts
                .iter_mut()
                .zip(sl.upgrade_switch_counts.iter())
            {
                *dst += src;
            }
            t.searches_b += sl.searches_b;
            t.verified_b += sl.verified_b;
            t.overrides_b += sl.overrides_b;
            t.terminal_leaves_b += sl.terminal_leaves_b;
            t.total_leaves_b += sl.total_leaves_b;
            t.rollout_steps_b += sl.rollout_steps_b;
            t.macro_pac_early_stops_b += sl.macro_pac_early_stops_b;
            t.macro_selective_3ply_triggers_b += sl.macro_selective_3ply_triggers_b;
            for (&k, &(tot, srch, ov)) in &sl.by_frame_b {
                let e = t.by_frame_b.entry(k).or_insert((0, 0, 0));
                e.0 += tot;
                e.1 += srch;
                e.2 += ov;
            }
            for (dst, &src) in t
                .upgrade_switch_counts_b
                .iter_mut()
                .zip(sl.upgrade_switch_counts_b.iter())
            {
                *dst += src;
            }
        }
        t
    }
}

// ============================================================================
// Interactive Single-Position Runner (`MacroSearcher` for 18793 Web Frontend)
// ============================================================================

/// Metadata returned by `SingleMacroRunner::next_batch_into` after zero-copy packed encoding.
#[derive(Copy, Clone, Debug)]
pub struct PackedSingleMacroMeta {
    pub kind: MacroBatchKind,
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub privileged: bool,
}

/// Interactive single-position runner for `MacroSearch v4.3 / v10 / v10-MP` (supports `2..=4` players,
/// `max_seats=2..=4`, Public-Info v2, live `PublicHistoryTracker`, native `enc_v21`, and zero-copy Packed-Obs).
pub struct SingleMacroRunner {
    search: MacroSearch,
    rng: GameRng,
    pool: rayon::ThreadPool,
    max_seats: usize,
    v18_housing: bool,
    enc_v21: bool,
    collect_history: bool,
    use_privileged_value: bool,
    max_batch_size: usize,
    pending: Option<(MacroBatchKind, MacroPhase)>,
    pending_targets: Vec<usize>,
    pending_counts: Vec<usize>,
    last_value_score_centers: Vec<f32>,
}

impl SingleMacroRunner {
    pub fn new(
        state: &GameState,
        cfg: MacroConfig,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        data: &GameData,
    ) -> Result<Self, String> {
        Self::new_with_knowledge_and_tracker(
            state,
            None,
            None,
            cfg,
            det_seed,
            num_threads,
            max_batch_size,
            data,
        )
    }

    pub fn new_with_knowledge(
        state: &GameState,
        knowledge: Option<&PublicKnowledgeTracker>,
        cfg: MacroConfig,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        data: &GameData,
    ) -> Result<Self, String> {
        Self::new_with_knowledge_and_tracker(
            state,
            knowledge,
            None,
            cfg,
            det_seed,
            num_threads,
            max_batch_size,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_knowledge_and_tracker(
        state: &GameState,
        knowledge: Option<&PublicKnowledgeTracker>,
        root_history: Option<&PublicHistoryTracker>,
        mut cfg: MacroConfig,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        data: &GameData,
    ) -> Result<Self, String> {
        if state.over {
            return Err("game is over".to_string());
        }
        if cfg.use_privileged_value && state.n_players() > 2 {
            return Err(
                "privileged=True is only supported for 2-player games (v17 privileged slots only hold 1 opponent); use privileged=False with V_obs in 3P/4P (RT-84)".to_string()
            );
        }
        let n_p = state.n_players();
        if !(2..=MAX_PLAYERS).contains(&cfg.max_seats) || cfg.max_seats < n_p {
            return Err(format!(
                "invalid max_seats={} for n_players={n_p}",
                cfg.max_seats
            ));
        }
        let opts = engine::legal_options(state, data);
        if opts.is_empty() {
            return Err("no legal options for MacroSearch".to_string());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.clamp(1, 8))
            .build()
            .map_err(|e| format!("rayon pool init failed: {e}"))?;
        if cfg.enc_v21 {
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        let search = MacroSearch::start_with_knowledge_and_tracker(
            state,
            opts,
            cfg,
            knowledge,
            root_history,
            data,
        );
        Ok(Self {
            search,
            rng: GameRng::fast(det_seed),
            pool,
            max_seats: cfg.max_seats,
            v18_housing: cfg.v18_housing || cfg.enc_v21,
            enc_v21: cfg.enc_v21,
            collect_history: cfg.collect_history || cfg.enc_v21,
            use_privileged_value: cfg.use_privileged_value,
            max_batch_size: max_batch_size.max(64),
            pending: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
            last_value_score_centers: Vec::new(),
        })
    }

    #[inline]
    pub fn enc_v21(&self) -> bool {
        self.enc_v21
    }

    #[inline]
    pub fn collect_history(&self) -> bool {
        self.collect_history
    }

    pub fn last_value_score_centers(&self) -> &[f32] {
        &self.last_value_score_centers
    }

    pub fn is_done(&self) -> bool {
        self.search.is_done()
    }

    pub fn peek_next_batch(&self) -> Option<(MacroBatchKind, bool)> {
        if self.search.is_done() {
            return None;
        }
        let kind = self.search.pending_kind()?;
        let need_priv = kind == MacroBatchKind::ValueOnly && self.use_privileged_value;
        Some((kind, need_priv))
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<(MacroBatchKind, EncodedBatch)> {
        assert!(self.pending.is_none(), "submit_evals before next_batch");
        if self.search.is_done() {
            return None;
        }
        let kind = self.search.pending_kind()?;
        let phase = self.search.phase;
        let cap = self.max_batch_size;
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut raw_targets: Vec<(usize, usize)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut value_score_centers: Vec<f32> = Vec::new();

        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search
                    .collect_pending_policy(0, &mut items, &mut raw_targets, &mut counts, cap);
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::PolicyAndValue => unreachable!(),
        }
        if items.is_empty() {
            return None;
        }
        let privileged = kind == MacroBatchKind::ValueOnly && self.use_privileged_value;
        let enc_cfg = EncodeConfig {
            max_seats: self.max_seats,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.v18_housing,
            euclid_rel_seat: false,
        };
        let batch = self.pool.install(|| encode_batch(&items, enc_cfg, data));
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Some((kind, batch))
    }

    /// Encode the next pending interactive search batch in native Arkos 2.2 Universal `enc_v21` 3-slab format.
    pub fn next_batch_v21(
        &mut self,
        data: &GameData,
    ) -> Result<Option<(MacroBatchKind, EncodedBatchV21Slabs)>, PpoError> {
        if self.pending.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_v21".to_string(),
            ));
        }
        if !self.enc_v21 {
            return Err(PpoError::InvalidState(
                "SingleMacroRunner was not created with enc_v21=true".to_string(),
            ));
        }
        if self.search.is_done() {
            return Ok(None);
        }
        let Some(kind) = self.search.pending_kind() else {
            return Ok(None);
        };
        let phase = self.search.phase;
        let cap = self.max_batch_size;
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut trackers: Vec<Option<&PublicHistoryTracker>> = Vec::new();
        let mut raw_targets: Vec<(usize, usize)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut value_score_centers: Vec<f32> = Vec::new();

        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search.collect_pending_policy_with_trackers(
                    0,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    Some(&mut trackers),
                    cap,
                );
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value_with_trackers(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    Some(&mut trackers),
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::PolicyAndValue => unreachable!(),
        }
        if items.is_empty() {
            return Ok(None);
        }
        let privileged = kind == MacroBatchKind::ValueOnly && self.use_privileged_value;
        let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = items
            .iter()
            .zip(trackers.iter())
            .map(|(&(st, opts), &ht)| (st, ht, opts))
            .collect();
        let batch = self
            .pool
            .install(|| encode_batch_v21_slabs(&v21_items, privileged, None, data));
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some((kind, batch)))
    }

    /// Zero-copy packed `enc_v21` encoding into caller-owned staging buffers.
    /// Does NOT mutate pending state if `PpoError::BufferTooSmall` is returned so caller may grow and retry.
    pub fn next_batch_into_v21(
        &mut self,
        state_bufs: &mut PackedV21StateBuffers<'_>,
        opt_bufs: Option<&mut PackedV21OptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedSingleMacroMeta>, PpoError> {
        if self.pending.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_into_v21".to_string(),
            ));
        }
        if !self.enc_v21 {
            return Err(PpoError::InvalidState(
                "SingleMacroRunner was not created with enc_v21=true".to_string(),
            ));
        }
        if self.search.is_done() {
            return Ok(None);
        }
        let Some(kind) = self.search.pending_kind() else {
            return Ok(None);
        };
        let need_opts = kind != MacroBatchKind::ValueOnly;
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for v21 PolicyOnly batch".to_string(),
            ));
        }
        let phase = self.search.phase;
        let cap = self.max_batch_size;
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut trackers: Vec<Option<&PublicHistoryTracker>> = Vec::new();
        let mut raw_targets: Vec<(usize, usize)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut value_score_centers: Vec<f32> = Vec::new();

        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search.collect_pending_policy_with_trackers(
                    0,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    Some(&mut trackers),
                    cap,
                );
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value_with_trackers(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    Some(&mut trackers),
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::PolicyAndValue => unreachable!(),
        }
        if items.is_empty() {
            return Ok(None);
        }
        let privileged = kind == MacroBatchKind::ValueOnly && self.use_privileged_value;
        let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = items
            .iter()
            .zip(trackers.iter())
            .map(|(&(st, opts), &ht)| (st, ht, opts))
            .collect();
        let opt_arg = if need_opts { opt_bufs } else { None };
        let enc_meta = self
            .pool
            .install(|| {
                encode_batch_v21_slabs_into(
                    &v21_items,
                    privileged,
                    None,
                    data,
                    state_bufs,
                    opt_arg,
                )
            })
            .map_err(PpoError::BufferTooSmall)?;
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some(PackedSingleMacroMeta {
            kind,
            batch_size: enc_meta.batch_size,
            total_options: enc_meta.total_options,
            pack_len: enc_meta.pack_len,
            privileged: enc_meta.privileged,
        }))
    }

    /// Zero-copy packed encoding into caller-owned staging buffers.
    /// Does NOT mutate pending state if `PpoError::BufferTooSmall` is returned so caller may grow and retry.
    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedSingleMacroMeta>, PpoError> {
        if self.pending.is_some() {
            return Err(PpoError::InvalidState(
                "submit_evals must be called before next_batch_into".to_string(),
            ));
        }
        if self.search.is_done() {
            return Ok(None);
        }
        let Some(kind) = self.search.pending_kind() else {
            return Ok(None);
        };
        let need_opts = kind != MacroBatchKind::ValueOnly;
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for PolicyOnly batch".to_string(),
            ));
        }
        let phase = self.search.phase;
        let cap = self.max_batch_size;
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut raw_targets: Vec<(usize, usize)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut value_score_centers: Vec<f32> = Vec::new();

        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search
                    .collect_pending_policy(0, &mut items, &mut raw_targets, &mut counts, cap);
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::PolicyAndValue => unreachable!(),
        }
        if items.is_empty() {
            return Ok(None);
        }
        let privileged = kind == MacroBatchKind::ValueOnly && self.use_privileged_value;
        let enc_cfg = EncodeConfig {
            max_seats: self.max_seats,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.v18_housing,
            euclid_rel_seat: false,
        };
        let opt_arg = if need_opts { opt_bufs } else { None };
        let enc_res = self
            .pool
            .install(|| encode_batch_packed_into(&items, enc_cfg, data, state_bufs, opt_arg))
            .map_err(PpoError::BufferTooSmall)?;
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some(PackedSingleMacroMeta {
            kind,
            batch_size: enc_res.batch_size,
            total_options: enc_res.total_options,
            pack_len: enc_res.pack_len,
            privileged,
        }))
    }

    pub fn submit_evals(
        &mut self,
        logits: &[f32],
        values: &[f32],
        data: &GameData,
    ) -> Result<(), String> {
        let (kind, phase) = self
            .pending
            .take()
            .ok_or_else(|| "no pending batch".to_string())?;
        let targets = std::mem::take(&mut self.pending_targets);
        let counts = std::mem::take(&mut self.pending_counts);

        let mut offsets = Vec::with_capacity(targets.len());
        let mut off = 0usize;
        for &c in &counts {
            offsets.push((off, c));
            off += c;
        }
        if kind != MacroBatchKind::ValueOnly && off != logits.len() {
            return Err(format!(
                "logits length mismatch: expected {off}, got {}",
                logits.len()
            ));
        }
        if kind != MacroBatchKind::PolicyOnly && values.len() != targets.len() {
            return Err(format!(
                "values length mismatch: expected {}, got {}",
                targets.len(),
                values.len()
            ));
        }

        match phase {
            MacroPhase::NeedRootPolicy => {
                let (start, cnt) = offsets[0];
                self.search
                    .apply_root_policy(&logits[start..start + cnt], &mut self.rng, data);
            }
            MacroPhase::NeedMacroSubPolicy => {
                for (&pi, &(start, cnt)) in targets.iter().zip(offsets.iter()) {
                    self.search
                        .apply_macro_sub_policy(pi, &logits[start..start + cnt]);
                }
                self.search.after_batch_update(&mut self.rng, data);
            }
            MacroPhase::RolloutPolicy => {
                for (&bi, &(start, cnt)) in targets.iter().zip(offsets.iter()) {
                    self.search
                        .apply_rollout_policy(bi, &logits[start..start + cnt], data);
                }
                self.search.after_batch_update(&mut self.rng, data);
            }
            MacroPhase::LeafValue => {
                for (&bi, &val) in targets.iter().zip(values.iter()) {
                    self.search.apply_leaf_value(bi, val, data);
                }
                self.search.after_batch_update(&mut self.rng, data);
            }
            MacroPhase::Done => return Err("MacroSearch already done".to_string()),
        }
        Ok(())
    }

    pub fn take_result_bundle(
        &mut self,
        data: &GameData,
    ) -> Option<(MacroResult, String, Vec<f32>)> {
        let res = self.search.take_result()?;
        let key_json = self.search.root_options[res.chosen_idx].to_canonical_json(data);
        Some((res, key_json, self.search.root_probs.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::ids::ActionCardVariant;
    use arknova_encode::vocab as EV;

    fn mock_eval_from_batch(batch: &EncodedBatch, is_value_only: bool) -> (Vec<f32>, Vec<f32>) {
        let b = batch.batch_size;
        let sc_stride = batch.config.total_scalars();
        let set_stride = batch.config.n_set_slots();
        let mut vals = Vec::with_capacity(b);
        let mut row_hashes = Vec::with_capacity(b);
        for i in 0..b {
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for &x in &batch.scalars[i * sc_stride..(i + 1) * sc_stride] {
                h ^= x.to_bits() as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
            for &x in &batch.sets[i * set_stride..(i + 1) * set_stride] {
                h ^= x as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
            if batch.config.privileged && !batch.priv_sets.is_empty() {
                for &x in &batch.priv_sets[i * EV::PRIV_SLOTS..(i + 1) * EV::PRIV_SLOTS] {
                    h ^= (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h = h.wrapping_mul(0x100_0000_01B3);
                }
                for &x in &batch.priv_scalars[i * EV::PRIV_SCALARS..(i + 1) * EV::PRIV_SCALARS] {
                    h ^= x.to_bits() as u64;
                    h = h.wrapping_mul(0x100_0000_01B3);
                }
            }
            row_hashes.push(h);
            let v = (((h >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
            vals.push(v);
        }
        if is_value_only {
            return (Vec::new(), vals);
        }
        let mut logits = Vec::with_capacity(batch.total_options);
        for m in 0..batch.total_options {
            let owner = batch.owner[m] as usize;
            let mut oh = row_hashes[owner] ^ (m as u64);
            for j in 0..3 {
                oh ^= batch.option_words[m * 3 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            for j in 0..5 {
                oh ^= batch.option_cards[m * 5 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            // Keep priors moderate so search is never skipped on p1 >= thresh
            let l = ((((oh >> 8) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.4;
            logits.push(l);
        }
        (logits, vals)
    }

    fn scramble_all_zones_multiseat(base: &GameState, actor: u8) -> GameState {
        let n_p = base.n_players();
        let mut s = base.clone();
        let mut r = GameRng::fast(0xDEAD_BEEF_CAFE_BABEu64 ^ (actor as u64));
        s.rng = GameRng::fast(0x1234_5678_9ABC_DEF0);

        let mut pool = s.deck.clone();
        let mut opp_shapes = Vec::new();
        for opp in 0..n_p {
            if opp == actor as usize {
                continue;
            }
            let hlen = s.players[opp].hand.len();
            let slen = s.players[opp].stored_cards.len();
            let tlen = s.players[opp].tucked.len();
            pool.extend_from_slice(&s.players[opp].hand);
            pool.extend_from_slice(&s.players[opp].stored_cards);
            pool.extend_from_slice(&s.players[opp].tucked);
            let pshapes: Vec<_> = s.players[opp]
                .marine_pouches
                .iter()
                .map(|(k, v)| (*k, v.len()))
                .collect();
            for (_, v) in &s.players[opp].marine_pouches {
                pool.extend_from_slice(v);
            }
            s.players[opp].public_hand.clear();
            opp_shapes.push((opp, hlen, slen, tlen, pshapes));
        }
        let disp_hidden = matches!(
            s.stack.last(),
            Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
        );
        let mut dslots = Vec::new();
        if disp_hidden {
            for (i, slot) in s.display.iter().enumerate() {
                if let Some(c) = *slot {
                    pool.push(c);
                    dslots.push(i);
                }
            }
        }
        r.shuffle(&mut pool);
        let mut pos = 0usize;
        for (opp, hlen, slen, tlen, pshapes) in opp_shapes {
            s.players[opp].hand = pool[pos..pos + hlen].to_vec();
            pos += hlen;
            s.players[opp].stored_cards = SmallVec::from_slice(&pool[pos..pos + slen]);
            pos += slen;
            s.players[opp].tucked = pool[pos..pos + tlen].to_vec();
            pos += tlen;
            s.players[opp].marine_pouches.clear();
            for (k, len) in pshapes.into_iter().rev() {
                s.players[opp]
                    .marine_pouches
                    .push((k, SmallVec::from_slice(&pool[pos..pos + len])));
                pos += len;
            }
        }
        if disp_hidden {
            for i in dslots {
                s.display[i] = Some(pool[pos]);
                pos += 1;
            }
        }
        s.deck = pool[pos..].to_vec();

        let mut fpool = s.final_deck.clone();
        let fdcnt = s.final_discard.len();
        fpool.extend_from_slice(&s.final_discard);
        let mut fshapes = Vec::new();
        for opp in 0..n_p {
            if opp != actor as usize {
                let n = s.players[opp].final_cards.len();
                fpool.extend_from_slice(&s.players[opp].final_cards);
                fshapes.push((opp, n));
            }
        }
        r.shuffle(&mut fpool);
        let mut fpos = 0usize;
        for (opp, n) in fshapes {
            s.players[opp].final_cards = SmallVec::from_slice(&fpool[fpos..fpos + n]);
            fpos += n;
        }
        s.final_discard = fpool[fpos..fpos + fdcnt].to_vec();
        s.final_deck = fpool[fpos + fdcnt..].to_vec();

        if let Some(ref mut ad) = s.action_draft {
            let mut dp: Vec<ActionCardVariant> = Vec::new();
            let mut dshapes = Vec::new();
            for opp in 0..n_p {
                if opp != actor as usize {
                    dshapes.push((opp, ad.packets[opp].len(), ad.kept[opp].len()));
                    dp.extend_from_slice(&ad.packets[opp]);
                    dp.extend_from_slice(&ad.kept[opp]);
                }
            }
            dp.extend_from_slice(&ad.pool);
            r.shuffle(&mut dp);
            let mut dpos = 0usize;
            for (opp, pl, kl) in dshapes {
                ad.packets[opp] = SmallVec::from_slice(&dp[dpos..dpos + pl]);
                dpos += pl;
                ad.kept[opp] = SmallVec::from_slice(&dp[dpos..dpos + kl]);
                dpos += kl;
            }
            ad.pool = SmallVec::from_slice(&dp[dpos..]);
        }
        s
    }

    #[test]
    fn terminal_value_matches_hybrid_rank_2p_3p_4p() {
        let gd = game_data();
        for (n_p, scores) in [
            (2usize, vec![30i32, 10]),
            (3usize, vec![30, 20, 10]),
            (4usize, vec![40, 30, 20, 10]),
        ] {
            let cfg = GameConfig {
                n_players: n_p as u8,
                seat_maps: SmallVec::from_elem(MapId::Map0, n_p),
                ..GameConfig::default()
            };
            let mut st = engine::new_game_with_config(101 + n_p as u64, &cfg, gd, false);
            st.over = true;
            st.scores = Some(SmallVec::from_slice(&scores));
            let tbs = vec![0u8; n_p];
            let (outs, mgns, _) = hybrid_rank_outcomes_and_margins(&scores, &tbs);
            for s in 0..n_p {
                let got = terminal_value_weighted(&st, s as u8, 0.15);
                let exp = 0.85 * outs[s] + 0.15 * (mgns[s] / 20.0).tanh();
                assert!(
                    (got - exp).abs() < 1e-6,
                    "n_p={n_p} seat={s}: got={got} exp={exp}"
                );
                let got_c = terminal_value_weighted_centered(&st, s as u8, 0.15, 5.0, 20.0);
                let exp_c = 0.85 * outs[s] + 0.15 * ((mgns[s] - 5.0) / 20.0).tanh();
                assert!(
                    (got_c - exp_c).abs() < 1e-6,
                    "centered n_p={n_p} seat={s}: got={got_c} exp={exp_c}"
                );
            }
        }
    }

    #[test]
    fn macro_search_zero_leak_2p_3p_4p_with_public_info_v2() {
        let gd = game_data();
        for n_p in [2usize, 3usize, 4usize] {
            let cfg = GameConfig {
                n_players: n_p as u8,
                seat_maps: SmallVec::from_elem(MapId::Plan11, n_p),
                ..GameConfig::default()
            };
            let (mut st, init_evs) = public_events::capture_public_events_ret(|| {
                engine::new_game_with_config(202 + n_p as u64, &cfg, gd, false)
            });
            let mut pks: Vec<PublicKnowledgeTracker> = (0..n_p)
                .map(|s| PublicKnowledgeTracker::new_for_players(s as u8, n_p as u8))
                .collect();
            for tk in &mut pks {
                tk.observe_all(&init_evs);
            }
            // Advance through opening to Turn 1
            for _ in 0..(n_p * 4) {
                let opts = engine::legal_options(&st, gd);
                let evs = public_events::capture_public_events(|| {
                    engine::step_trusted(&mut st, &opts[0], gd);
                });
                for tk in &mut pks {
                    tk.observe_all(&evs);
                }
            }
            assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
            let actor = engine::to_move(&st);
            let scram = scramble_all_zones_multiseat(&st, actor);

            for use_priv in [false, true] {
                let mcfg = MacroConfig {
                    num_worlds: 4,
                    horizon_turns: 2,
                    max_rollout_steps: 12,
                    max_cands: 3,
                    skip_p1_thresh: 0.999,
                    turn_skip_p1_thresh: 0.999,
                    frame_scope: 2,
                    expand_turn_macros: 2,
                    opp_reply_cands: 2,
                    opp_pikl_eta: 6.0,
                    me_next_cands: 2,
                    traj_val_turn: 1,
                    traj_val_weight: 0.25,
                    use_privileged_value: use_priv,
                    use_public_info_v2: true,
                    dynamic_score_center: true,
                    soft_term_anchor_turns: 2,
                    max_seats: 4,
                    v18_housing: true,
                    ..MacroConfig::default()
                };
                if n_p > 2 && use_priv {
                    assert!(
                        SingleMacroRunner::new_with_knowledge(
                            &st,
                            Some(&pks[actor as usize]),
                            mcfg,
                            777_777,
                            2,
                            256,
                            gd,
                        )
                        .is_err(),
                        "3P/4P privileged=true must be rejected (RT-84)"
                    );
                    continue;
                }
                let run_one = |state: &GameState| -> MacroResult {
                    let mut runner = SingleMacroRunner::new_with_knowledge(
                        state,
                        Some(&pks[actor as usize]),
                        mcfg,
                        777_777,
                        2,
                        256,
                        gd,
                    )
                    .unwrap();
                    while let Some((kind, batch)) = runner.next_batch(gd) {
                        let (l, v) =
                            mock_eval_from_batch(&batch, kind == MacroBatchKind::ValueOnly);
                        runner.submit_evals(&l, &v, gd).unwrap();
                    }
                    runner.take_result_bundle(gd).unwrap().0
                };
                let r1 = run_one(&st);
                let r2 = run_one(&scram);
                assert!(r1.searched);
                assert_eq!(
                    r1.chosen_idx, r2.chosen_idx,
                    "n_p={n_p} priv={use_priv}: chosen_idx leaked!"
                );
                assert_eq!(
                    r1.cand_scores.len(),
                    r2.cand_scores.len(),
                    "n_p={n_p} priv={use_priv}: cand_scores len leaked!"
                );
                for (a, b) in r1.cand_scores.iter().zip(r2.cand_scores.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "n_p={n_p} priv={use_priv}: cand_score leaked!"
                    );
                }
            }
        }
    }

    #[test]
    fn single_macro_runner_packed_retry_and_multiseat_cutoff_2p_3p_4p() {
        let gd = game_data();
        for n_p in [2usize, 3usize, 4usize] {
            let cfg = GameConfig {
                n_players: n_p as u8,
                seat_maps: SmallVec::from_elem(MapId::Map0, n_p),
                ..GameConfig::default()
            };
            let mut st = engine::new_game_with_config(303 + n_p as u64, &cfg, gd, false);
            for _ in 0..(n_p * 4) {
                let opts = engine::legal_options(&st, gd);
                engine::step_trusted(&mut st, &opts[0], gd);
            }
            // Deliberately tiny max_rollout_steps=3 to stress-test 3P/4P canonical leaf cutoff!
            let mcfg = MacroConfig {
                num_worlds: 4,
                horizon_turns: 4,
                max_rollout_steps: 3,
                max_cands: 3,
                skip_p1_thresh: 0.999,
                frame_scope: 2,
                expand_turn_macros: 2,
                use_privileged_value: n_p == 2,
                use_public_info_v2: true,
                max_seats: 4,
                v18_housing: true,
                ..MacroConfig::default()
            };
            if n_p > 2 {
                let mut bad_mcfg = mcfg;
                bad_mcfg.use_privileged_value = true;
                assert!(
                    SingleMacroRunner::new(&st, bad_mcfg, 555, 2, 256, gd).is_err(),
                    "3P/4P privileged=true must be rejected by SingleMacroRunner (RT-84)"
                );
            }
            let mut r_unp = SingleMacroRunner::new(&st, mcfg, 555, 2, 256, gd).unwrap();
            let mut r_pck = SingleMacroRunner::new(&st, mcfg, 555, 2, 256, gd).unwrap();

            let enc_cfg = EncodeConfig {
                max_seats: 4,
                privileged: n_p == 2,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
                euclid_rel_seat: false,
            };
            let bs_cap = 256usize;
            let mut opt_cap = 8usize; // Deliberately tiny to force BufferTooSmall retry!
            let mut overflows = 0usize;

            let mut scalars = vec![0.0f32; bs_cap * enc_cfg.total_scalars()];
            let mut context = vec![0i16; bs_cap * 2];
            let mut packed_card_ids = vec![0i16; bs_cap * enc_cfg.n_set_slots()];
            let mut packed_set_extras =
                vec![0.0f32; bs_cap * enc_cfg.n_set_slots() * enc_cfg.set_extra_stride()];
            let mut packed_slot_kind = vec![0u8; bs_cap * enc_cfg.n_set_slots()];
            let mut maps_dyn =
                vec![0u8; bs_cap * 4 * EV::N_CELLS * enc_cfg.cell_feature_stride()];
            let mut maps_bid = vec![0i16; bs_cap * 4];
            let mut priv_sets = vec![0i16; bs_cap * EV::PRIV_SLOTS];
            let mut priv_positions = vec![0.0f32; bs_cap * EV::PRIV_SLOTS];
            let mut priv_scalars = vec![0.0f32; bs_cap * EV::PRIV_SCALARS];

            let mut option_words = vec![0i16; opt_cap * 3];
            let mut option_cards = vec![0i16; opt_cap * 5];
            let mut option_numbers = vec![0.0f32; opt_cap * EV::OPTION_NUMBERS];
            let mut option_cell_ids = vec![0u8; opt_cap * EV::MAX_OPTION_CELLS];
            let mut option_packed_slots = vec![0i16; opt_cap * 5];
            let mut option_build_cat = vec![0u8; opt_cap];
            let mut counts = vec![0i32; bs_cap];
            let mut owner = vec![0i32; opt_cap];

            while let Some((kind_u, batch_u)) = r_unp.next_batch(gd) {
                let meta = loop {
                    let mut sb = PackedStateBuffers {
                        scalars: &mut scalars,
                        context: &mut context,
                        packed_card_ids: &mut packed_card_ids,
                        packed_set_extras: &mut packed_set_extras,
                        packed_slot_kind: &mut packed_slot_kind,
                        maps_dyn: &mut maps_dyn,
                        maps_bid: &mut maps_bid,
                        priv_sets: Some(&mut priv_sets),
                        priv_positions: Some(&mut priv_positions),
                        priv_scalars: Some(&mut priv_scalars),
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
                    let opt_arg = if kind_u == MacroBatchKind::ValueOnly {
                        None
                    } else {
                        Some(&mut ob)
                    };
                    match r_pck.next_batch_into(&mut sb, opt_arg, gd) {
                        Ok(Some(m)) => break m,
                        Ok(None) => panic!("packed returned None while unpacked had batch"),
                        Err(PpoError::BufferTooSmall(_)) => {
                            overflows += 1;
                            opt_cap = (opt_cap * 2).max(batch_u.total_options + 16);
                            option_words.resize(opt_cap * 3, 0);
                            option_cards.resize(opt_cap * 5, 0);
                            option_numbers.resize(opt_cap * EV::OPTION_NUMBERS, 0.0);
                            option_cell_ids.resize(opt_cap * EV::MAX_OPTION_CELLS, 0);
                            option_packed_slots.resize(opt_cap * 5, 0);
                            option_build_cat.resize(opt_cap, 0);
                            owner.resize(opt_cap, 0);
                        }
                        Err(e) => panic!("unexpected err: {e:?}"),
                    }
                };
                assert_eq!(meta.kind, kind_u);
                assert_eq!(meta.batch_size, batch_u.batch_size);
                assert_eq!(meta.total_options, batch_u.total_options);
                assert_eq!(meta.pack_len, batch_u.pack_len);
                // Exact scalar match!
                let n_sc = batch_u.scalars.len();
                assert_eq!(&scalars[..n_sc], batch_u.scalars.as_slice());

                let (l, v) = mock_eval_from_batch(&batch_u, kind_u == MacroBatchKind::ValueOnly);
                r_unp.submit_evals(&l, &v, gd).unwrap();
                r_pck.submit_evals(&l, &v, gd).unwrap();
            }
            assert!(r_pck.is_done());
            assert!(overflows >= 1, "n_p={n_p}: expected BufferTooSmall retry");
            let res_u = r_unp.take_result_bundle(gd).unwrap();
            let res_p = r_pck.take_result_bundle(gd).unwrap();
            assert_eq!(res_u.0.chosen_idx, res_p.0.chosen_idx);
            assert_eq!(res_u.1, res_p.1);
        }
    }

    #[test]
    fn macro_h2h_runner_smoke_2p_3p_4p_marine_and_base() {
        let gd = game_data();
        for (n_p, ruleset, draft) in [
            (2u8, Ruleset::Marine, true),
            (3u8, Ruleset::Marine, true),
            (4u8, Ruleset::Base, false),
        ] {
            let spec_a = UnifiedAgentSpec::Macro(MacroConfig {
                num_worlds: 2,
                horizon_turns: 1,
                max_rollout_steps: 10,
                max_cands: 2,
                opening_worlds: 2,
                opening_horizon_turns: 1,
                opening_max_cands: 2,
                endgame_worlds: 2,
                endgame_horizon_turns: 4,
                skip_p1_thresh: 0.90,
                turn_skip_p1_thresh: 0.90,
                endgame_skip_p1_thresh: 0.90,
                frame_scope: 1,
                use_public_info_v2: true,
                max_seats: 4,
                v18_housing: true,
                ..MacroConfig::default()
            });
            let spec_b = UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 4,
                enc_v21: false,
                collect_history: false,
            };
            let games = vec![(800 + n_p as u64, 0u8)];
            let mut runner = MacroH2HRunner::new_with_config(
                &games,
                &[MapId::Map0],
                &[],
                spec_a,
                spec_b,
                9001,
                2,
                256,
                false,
                n_p,
                ruleset,
                draft,
                false,
                PROMO_ALL,
                gd,
            );
            while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
                let (l, v) = mock_eval_from_batch(&batch, kind == MacroBatchKind::ValueOnly);
                runner.submit_evals(&l, &v, gd);
            }
            assert!(runner.is_done());
            let res = runner.results(gd);
            assert_eq!(res.len(), 1);
            let r = &res[0];
            assert!(!r.truncated, "n_p={n_p} game truncated unexpectedly");
            assert_eq!(r.n_players, n_p);
            assert_eq!(r.scores.len(), n_p as usize);
            assert_eq!(r.outcomes.len(), n_p as usize);
            assert_eq!(r.seats.len(), n_p as usize);
            let sum_o: f32 = r.outcomes.iter().sum();
            assert!(
                sum_o.abs() < 1e-5,
                "n_p={n_p}: hybrid_rank outcomes not zero-sum: {sum_o}"
            );
            let tel = runner.telemetry();
            assert!(tel.decisions_a > 0);
        }
    }

    fn mock_eval_from_v21_batch(
        batch: &EncodedBatchV21Slabs,
        is_value_only: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let b = batch.batch_size;
        let fp16_stride = arknova_encode::v21::fp16_state_stride(batch.pack_len);
        let u8_stride = arknova_encode::v21::int_u8_stride(batch.pack_len);
        let i16_stride = arknova_encode::v21::int_i16_stride(batch.pack_len);
        let mut vals = Vec::with_capacity(b);
        let mut row_hashes = Vec::with_capacity(b);
        for i in 0..b {
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for &x in &batch.fp16_slab[i * fp16_stride..(i + 1) * fp16_stride] {
                h ^= x as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
            for &x in &batch.int_u8_slab[i * u8_stride..(i + 1) * u8_stride] {
                h ^= x as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
            for &x in &batch.int_i16_slab[i * i16_stride..(i + 1) * i16_stride] {
                h ^= (x as u16) as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
            if batch.privileged && !batch.priv_sets.is_empty() {
                for &x in &batch.priv_sets[i * EV::PRIV_SLOTS..(i + 1) * EV::PRIV_SLOTS] {
                    h ^= (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h = h.wrapping_mul(0x100_0000_01B3);
                }
                for &x in &batch.priv_fp16_slab[i * arknova_encode::v21::PRIV_FP16_STRIDE
                    ..(i + 1) * arknova_encode::v21::PRIV_FP16_STRIDE]
                {
                    h ^= x as u64;
                    h = h.wrapping_mul(0x100_0000_01B3);
                }
            }
            row_hashes.push(h);
            let v = (((h >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
            vals.push(v);
        }
        if is_value_only {
            return (Vec::new(), vals);
        }
        let mut logits = Vec::with_capacity(batch.total_options);
        let mut local_idx = vec![0u64; b];
        for m in 0..batch.total_options {
            let owner = batch.opt_owner[m] as usize;
            let li = local_idx[owner];
            local_idx[owner] += 1;
            let mut oh = row_hashes[owner] ^ li;
            for j in 0..arknova_encode::v21::OPT_I16_STRIDE {
                oh ^= (batch.opt_i16_slab[m * arknova_encode::v21::OPT_I16_STRIDE + j] as u16)
                    as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            let l = ((((oh >> 8) & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.4;
            logits.push(l);
        }
        (logits, vals)
    }

    #[test]
    fn macro_v21u_h2h_and_single_zero_leak_2p_3p_4p() {
        let gd = game_data();
        for n_p in [2usize, 3usize, 4usize] {
            let cfg = GameConfig {
                n_players: n_p as u8,
                seat_maps: SmallVec::from_elem(MapId::Plan11, n_p),
                ..GameConfig::default()
            };
            let (mut st, init_evs) = public_events::capture_public_events_ret(|| {
                engine::new_game_with_config(606 + n_p as u64, &cfg, gd, false)
            });
            let mut pks: Vec<PublicKnowledgeTracker> = (0..n_p)
                .map(|s| PublicKnowledgeTracker::new_for_players(s as u8, n_p as u8))
                .collect();
            for tk in &mut pks {
                tk.observe_all(&init_evs);
            }
            let mut hist = PublicHistoryTracker::new();
            for _ in 0..(n_p * 4) {
                let opts = engine::legal_options(&st, gd);
                let act = engine::to_move(&st);
                let snap = PublicPreSnap::capture(&st, act);
                let evs = public_events::capture_public_events(|| {
                    engine::step_trusted(&mut st, &opts[0], gd);
                });
                hist.record_public_action_snap(act, &snap, &opts[0], &st, gd);
                for tk in &mut pks {
                    tk.observe_all(&evs);
                }
            }
            let actor = engine::to_move(&st);
            let scram = scramble_all_zones_multiseat(&st, actor);

            let mcfg = MacroConfig {
                num_worlds: 8,
                horizon_turns: 2,
                max_rollout_steps: 10,
                max_cands: 4,
                build_per_bucket: 2,
                semantic_sub_strat: true,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                frame_scope: 2,
                expand_turn_macros: 2,
                opp_reply_cands: 2,
                opp_pikl_eta: 6.0,
                me_next_cands: 2,
                macro_pac_t_stop: 2.5,
                macro_pac_min_worlds: 8,
                macro_pac_batch_worlds: 4,
                macro_selective_3ply_me_cands: 2,
                macro_selective_3ply_min_turn: 0,
                macro_selective_3ply_z: 1.5,
                macro_selective_3ply_worlds: 8,
                use_privileged_value: n_p == 2,
                use_public_info_v2: true,
                dynamic_score_center: true,
                enc_v21: true,
                collect_history: true,
                max_seats: 4,
                v18_housing: true,
                ..MacroConfig::default()
            };

            let run_single = |state: &GameState| -> MacroResult {
                let mut r_alloc = SingleMacroRunner::new_with_knowledge_and_tracker(
                    state,
                    Some(&pks[actor as usize]),
                    Some(&hist),
                    mcfg,
                    888_888,
                    2,
                    256,
                    gd,
                )
                .unwrap();
                let mut r_into = SingleMacroRunner::new_with_knowledge_and_tracker(
                    state,
                    Some(&pks[actor as usize]),
                    Some(&hist),
                    mcfg,
                    888_888,
                    2,
                    256,
                    gd,
                )
                .unwrap();
                assert!(r_alloc.enc_v21());
                let bs_cap = 256usize;
                let pk_cap = EV::N_SET_SLOTS_4P;
                let mut opt_cap = 16usize;
                let mut fp16_slab =
                    vec![0u16; bs_cap * arknova_encode::v21::fp16_state_stride(pk_cap)];
                let mut int_u8_slab =
                    vec![0u8; bs_cap * arknova_encode::v21::int_u8_stride(pk_cap)];
                let mut int_i16_slab =
                    vec![0i16; bs_cap * arknova_encode::v21::int_i16_stride(pk_cap)];
                let mut priv_sets = vec![0i16; bs_cap * EV::PRIV_SLOTS];
                let mut priv_fp16_slab =
                    vec![0u16; bs_cap * arknova_encode::v21::PRIV_FP16_STRIDE];
                let mut opt_fp16 = vec![0u16; opt_cap * arknova_encode::v21::OPT_NUMBERS_V21];
                let mut opt_i16_slab = vec![0i16; opt_cap * arknova_encode::v21::OPT_I16_STRIDE];
                let mut opt_u8_slab = vec![0u8; opt_cap * arknova_encode::v21::OPT_U8_STRIDE];
                let mut opt_counts = vec![0i32; bs_cap];
                let mut opt_owner = vec![0i32; opt_cap];

                while let Some((kind, batch)) = r_alloc.next_batch_v21(gd).unwrap() {
                    let meta = loop {
                        let mut sb = PackedV21StateBuffers {
                            fp16_slab: &mut fp16_slab,
                            int_u8_slab: &mut int_u8_slab,
                            int_i16_slab: &mut int_i16_slab,
                            priv_sets: if n_p == 2 { Some(&mut priv_sets) } else { None },
                            priv_fp16_slab: if n_p == 2 {
                                Some(&mut priv_fp16_slab)
                            } else {
                                None
                            },
                        };
                        let mut ob = PackedV21OptionBuffers {
                            opt_fp16: &mut opt_fp16,
                            opt_i16_slab: &mut opt_i16_slab,
                            opt_u8_slab: &mut opt_u8_slab,
                            opt_counts: &mut opt_counts,
                            opt_owner: &mut opt_owner,
                        };
                        let opt_arg = if kind == MacroBatchKind::ValueOnly {
                            None
                        } else {
                            Some(&mut ob)
                        };
                        match r_into.next_batch_into_v21(&mut sb, opt_arg, gd) {
                            Ok(Some(m)) => break m,
                            Ok(None) => panic!("into returned None while alloc had batch"),
                            Err(PpoError::BufferTooSmall(_)) => {
                                opt_cap = (opt_cap * 2).max(batch.total_options + 16);
                                opt_fp16.resize(
                                    opt_cap * arknova_encode::v21::OPT_NUMBERS_V21,
                                    0,
                                );
                                opt_i16_slab.resize(
                                    opt_cap * arknova_encode::v21::OPT_I16_STRIDE,
                                    0,
                                );
                                opt_u8_slab.resize(
                                    opt_cap * arknova_encode::v21::OPT_U8_STRIDE,
                                    0,
                                );
                                opt_owner.resize(opt_cap, 0);
                            }
                            Err(e) => panic!("unexpected v21 err: {e:?}"),
                        }
                    };
                    assert_eq!(meta.batch_size, batch.batch_size);
                    assert_eq!(meta.pack_len, batch.pack_len);
                    assert_eq!(meta.total_options, batch.total_options);
                    assert_eq!(
                        &fp16_slab[..batch.fp16_slab.len()],
                        batch.fp16_slab.as_slice(),
                        "n_p={n_p}: v21 next_batch_into_v21 != next_batch_v21!"
                    );
                    if kind == MacroBatchKind::ValueOnly {
                        assert_eq!(
                            r_alloc.last_value_score_centers().len(),
                            batch.batch_size
                        );
                        assert_eq!(
                            r_alloc.last_value_score_centers(),
                            r_into.last_value_score_centers()
                        );
                    }
                    let (l, v) =
                        mock_eval_from_v21_batch(&batch, kind == MacroBatchKind::ValueOnly);
                    r_alloc.submit_evals(&l, &v, gd).unwrap();
                    r_into.submit_evals(&l, &v, gd).unwrap();
                }
                assert!(r_into.is_done());
                r_alloc.take_result_bundle(gd).unwrap().0
            };

            let r1 = run_single(&st);
            let r2 = run_single(&scram);
            assert!(r1.searched);
            assert_eq!(r1.chosen_idx, r2.chosen_idx, "v21u n_p={n_p}: chosen_idx leaked!");
            for (a, b) in r1.cand_scores.iter().zip(r2.cand_scores.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "v21u n_p={n_p}: cand_score leaked!");
            }

            // Also verify MacroH2HRunner mirror A/A with merge_same_model(true) & RT-63 paired_vp == 0.000!
            let h2h_cfg = MacroConfig {
                num_worlds: 2,
                horizon_turns: 1,
                max_rollout_steps: 8,
                max_cands: 2,
                opening_worlds: 2,
                opening_horizon_turns: 1,
                opening_max_cands: 2,
                endgame_worlds: 2,
                endgame_horizon_turns: 3,
                skip_p1_thresh: 0.90,
                frame_scope: 1,
                build_per_bucket: 2,
                semantic_sub_strat: true,
                use_privileged_value: n_p == 2,
                use_public_info_v2: true,
                dynamic_score_center: true,
                enc_v21: true,
                collect_history: true,
                max_seats: 4,
                v18_housing: true,
                ..MacroConfig::default()
            };
            let games: Vec<(u64, u8)> = (0..n_p).map(|s| (9100 + n_p as u64, s as u8)).collect();
            let mut h2h = MacroH2HRunner::new_with_config(
                &games,
                &[MapId::Map0],
                &[],
                UnifiedAgentSpec::Macro(h2h_cfg),
                UnifiedAgentSpec::Macro(h2h_cfg),
                12345,
                2,
                256,
                false,
                n_p as u8,
                Ruleset::Marine,
                true,
                false,
                PROMO_ALL,
                gd,
            );
            assert!(h2h.model_enc_v21(0));
            assert!(h2h.model_enc_v21(1));
            h2h.set_merge_same_model(true).unwrap();
            while let Some((mid, kind, batch)) = h2h.next_batch_v21(gd).unwrap() {
                assert_eq!(mid, 0, "merge_same_model must coalesce into mid=0");
                let (l, v) = mock_eval_from_v21_batch(&batch, kind == MacroBatchKind::ValueOnly);
                h2h.submit_evals(&l, &v, gd);
            }
            assert!(h2h.is_done());
            let results = h2h.results(gd);
            assert_eq!(results.len(), n_p);
            // RT-63 exact CRN mirror identity: all n_p cyclic seat rotations play the EXACT same game!
            for r in &results[1..] {
                assert_eq!(
                    r.scores, results[0].scores,
                    "v21u mirror A/A n_p={n_p}: RT-63 cyclic rotations must produce bit-identical scores!"
                );
                assert_eq!(
                    r.winners, results[0].winners,
                    "v21u mirror A/A n_p={n_p}: RT-63 cyclic rotations must produce bit-identical winners!"
                );
            }
            let sum_out: f32 = results
                .iter()
                .map(|r| r.outcomes[r.seat_a as usize])
                .sum();
            assert!(
                sum_out.abs() < 1e-5,
                "v21u mirror A/A n_p={n_p}: RT-63 cyclic paired hybrid outcome sum must be 0.0, got {sum_out}"
            );
            let sum_vp_vs_avg: f64 = results
                .iter()
                .map(|r| {
                    let sa = r.seat_a as usize;
                    let opp_avg = (0..n_p)
                        .filter(|&j| j != sa)
                        .map(|j| r.scores[j] as f64)
                        .sum::<f64>()
                        / (n_p - 1) as f64;
                    r.scores[sa] as f64 - opp_avg
                })
                .sum();
            assert!(
                sum_vp_vs_avg.abs() < 1e-9,
                "v21u mirror A/A n_p={n_p}: RT-63 cyclic paired VP-vs-avg sum must be 0.0, got {sum_vp_vs_avg}"
            );
            if n_p == 2 {
                let sum_mgn: f32 = results
                    .iter()
                    .map(|r| r.margins[r.seat_a as usize])
                    .sum();
                assert!(
                    sum_mgn.abs() < 1e-5,
                    "v21u mirror A/A n_p=2: RT-63 cyclic paired margin sum must be 0.0, got {sum_mgn}"
                );
            }
            let tel = h2h.telemetry();
            assert!(tel.decisions_a > 0 && tel.decisions_b > 0);
            assert!(tel.searches_a > 0 && tel.searches_b > 0);
        }
    }
}
