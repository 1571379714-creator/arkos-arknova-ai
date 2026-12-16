//! High-Compute Macro-Horizon CRN Multi-World Search (`MacroSearch` v4.2 & `MacroH2HRunner`).
//!
//! Features (all strictly 0-bit 6+1-zone zero-leak verified):
//! 1. Adaptive uncertainty gating + 13-bucket `ActBuild` candidate stratification
//! 2. CRN-paired Multi-World determinization (`v4.1` legacy OR Public-Info v2 constrained Hall-safe
//!    determinizer + root `public_hand` sanitization) with optional Bayesian final-card weighting
//! 3. Deep multi-turn lockstep policy rollouts (`H = 2..99` full turns) to clean `Frame::Turn` boundaries
//!    or exact terminal game-over states (`state.over == true`), with `terminal_anchor_mode` (`0/1/2`)
//! 4. Deterministic Compound Turn-Macro Lifting (`expand_turn_macros`: `Turn -> Top-B Sub-Actions`)
//! 5. 2-Ply Adversarial Opponent Counterplay (`opp_reply_cands` + Gen-4 `opp_sub_fork` on Turn/Sub!)
//! 6. 3-Ply Max-Min-Max Follow-up (`me_next_cands` + Gen-4 `me_sub_fork` on Turn/Sub!)
//! 7. Dual-Point TD(lambda) Trajectory Critic Anchor (`traj_val_turn`, `traj_val_turn2`)
//! 8. Exact Paired-CRN Student-t Finals Verification (`verify_t_thresh` + `verify_extra_worlds`)
//! 9. Optional 2-stage CRN Sequential Halving (`halving_first_worlds`, distinct-root deduped)
//! 10. Zero-copy packed `next_batch_into` + legacy `next_batch` feeder-boosted batch scheduler

use crate::buckets::stratified_build_candidates;
use crate::endgame::{advance_forced, is_endgame, total_turns};
use crate::eval_match::{AuditSeatStats, H2HGameResult};
use crate::gumbel::{is_strategic_frame, GumbelConfig, GumbelSearch};
use crate::ppo_env::PpoError;
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::rng::GameRng;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_encode::v17::{encode_batch, EncodeConfig, EncodedBatch};
use arknova_encode::vocab as EV;
use arknova_encode::{encode_batch_packed_into, PackedOptionBuffers, PackedStateBuffers};
use rayon::prelude::*;
use std::collections::HashMap;

const MAX_EVAL_DECISIONS: u32 = 2500;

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
    pub frame_scope: u8,
    pub prior_weight: f32,
    pub use_privileged_value: bool,
    pub endgame_proj_blend: f32,
    pub halving_first_worlds: usize,
    pub rollout_temp: f32,
    pub v18_housing: bool,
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
    /// Gen-4: Also fork opponent's uncertain action sub-frame if opponent's Turn was high-confidence.
    pub opp_sub_fork: bool,
    /// Gen-4: Also fork actor's next-turn uncertain action sub-frame if actor's Turn t+2 was high-confidence.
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
    /// Track #4 (`W2@1w` Tier 1 Probe): on `Frame::UpgradeOrWorker` with `workers == 1`, bypass
    /// `skip_p1_thresh`, guarantee both `ActionKey::Worker` and top `ActionKey::Upgrade(*)` survive
    /// to Finals, and log Paired-CRN `ΔQ` records into `MacroTelemetry::uow_1w_probes`.
    pub force_uow_worker_probe: bool,
    /// Track #3 (`Vrank-M4` Collector): capture close distinct-root sibling pairs at search
    /// finalization for unbiased fresh-CRN post-leaf continuation labeling.
    pub capture_close_pairs: bool,
    pub capture_delta_q_thresh: f32,
    pub capture_t_thresh: f32,
    pub capture_sample_prob: f32,
    pub capture_max_per_game: usize,
    /// Tier-1 T1-2 (`MacroSearch v4.3`, default OFF = 0): horizon-gated Soft-Rao-Blackwell
    /// terminal anchor ramp (turns post-anchor; `0.0` weight when `end_by.is_some()` at root).
    pub soft_term_anchor_turns: u16,
    /// Tier-1 T1-2 (default OFF = false): KataGo Dynamic Score Center (`root_vp_lead`) on
    /// terminal VP-margin `tanh((final_margin - root_vp_lead) / score_center_scale)`.
    pub dynamic_score_center: bool,
    /// Tier-1 T1-2 (default 20.0): denominator scale for centered terminal margin `tanh`.
    pub score_center_scale: f32,
    /// Tier-1 T1-3 (default OFF = false): mini-batched Top-Two Paired-CRN racing replacing
    /// rigid Stage 2/3 verification blocks while strictly preserving CRN world pairing.
    pub top_two_racing: bool,
    pub race_batch_worlds: u16,
    pub race_t_stop: f32,
    pub race_max_worlds: u16,
    /// Tier-1 T1-4 (default OFF = 0.0): log-space `piKL`-Boltzmann soft-min opponent reply
    /// inverse-temperature (`log w_r = ln(max(pi_opp(r), 1e-12)) - eta * Q(w, a, r)`).
    pub opp_pikl_eta: f32,
    /// Track #4 (`M4-Free5`, default OFF = false): on `Frame::Upgrade` and `Frame::UpgradeOrWorker`,
    /// bypass `skip_p1_thresh`, `min_cand_prob`, `max_cands`, and Stage-1 sequential halving so ALL
    /// legal upgrade choices (plus `Worker` if legal, <= 6 options) are evaluated via Paired-CRN rollouts.
    pub force_expand_all_upgrades: bool,
    /// Track #4 (`M4-Free5`, default `-1.0`): optional `prior_weight` override on forced upgrade frames
    /// (`< 0.0` = use `prior_weight * prior_logp.max(-3.5)` floor; `0.0` = strictly prior-free Q ranking).
    pub upgrade_prior_weight: f32,
    /// Track #4 (`M4-Free5` ExIt, default OFF = false): capture unbiased equal-K upgrade-frame Q-vectors.
    pub capture_upgrade_exit: bool,
    /// Track #4 (`M4-Free5` ExIt, default OFF = 0.0): uniform sampling probability on non-upgrade
    /// 0-sim decisions to populate the anti-drift ExIt anchor buffer.
    pub capture_anchor_prob: f32,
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
            frame_scope: 1,
            prior_weight: 0.01,
            use_privileged_value: true,
            endgame_proj_blend: 0.0,
            halving_first_worlds: 0,
            rollout_temp: 0.0,
            v18_housing: true,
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
            force_uow_worker_probe: false,
            capture_close_pairs: false,
            capture_delta_q_thresh: 0.14,
            capture_t_thresh: 2.5,
            capture_sample_prob: 0.25,
            capture_max_per_game: 16,
            soft_term_anchor_turns: 0,
            dynamic_score_center: false,
            score_center_scale: 20.0,
            top_two_racing: false,
            race_batch_worlds: 8,
            race_t_stop: 2.4,
            race_max_worlds: 128,
            opp_pikl_eta: 0.0,
            force_expand_all_upgrades: false,
            upgrade_prior_weight: -1.0,
            capture_upgrade_exit: false,
            capture_anchor_prob: 0.0,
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
fn terminal_value_weighted(state: &GameState, actor: u8, mgn_w: f32) -> f32 {
    debug_assert!(state.over);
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
    let w = mgn_w.clamp(0.0, 1.0);
    (1.0 - w) * outcome + w * ((my_vp - opp_vp) / 20.0).tanh()
}

/// T1-2 KataGo Dynamic Score Center terminal evaluator (`root_actor` perspective).
/// Strictly seat-antisymmetric: swapping seats `0 <-> 1` negates both `final_margin` and
/// `score_center` (`root_vp_lead`), negating the output bit-for-bit.
#[inline]
fn terminal_value_weighted_centered(
    state: &GameState,
    actor: u8,
    mgn_w: f32,
    score_center: f32,
    score_scale: f32,
) -> f32 {
    debug_assert!(state.over);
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
    let w = mgn_w.clamp(0.0, 1.0);
    let scale = score_scale.max(1.0);
    (1.0 - w) * outcome + w * (((my_vp - opp_vp) - score_center) / scale).tanh()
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
            let pf = if p.is_finite() && p > 0.0 { p as f64 } else { 0.0 };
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
        let p_safe = if p.is_finite() { (p as f64).max(1e-12) } else { 1e-12 };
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
        let p_safe = if p.is_finite() { (p as f64).max(1e-12) } else { 1e-12 };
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

/// Track #4 `W2@1w` Tier 1 Probe record captured whenever `force_uow_worker_probe=true` evaluates
/// a `Frame::UpgradeOrWorker` decision with `workers == 1`.
#[derive(Clone, Debug)]
pub struct Uow1wProbeRecord {
    pub seed: u64,
    pub turn: u16,
    pub actor: u8,
    pub map_name: &'static str,
    pub worker_q: f32,
    pub best_upgrade_q: f32,
    pub delta_q: f32,
    pub worker_prior: f32,
    pub best_upgrade_prior: f32,
    pub best_upgrade_kind: &'static str,
    pub k_worlds: u32,
}

#[derive(Clone, Debug)]
struct Uow1wProbeLocal {
    worker_q: f32,
    best_upgrade_q: f32,
    delta_q: f32,
    worker_prior: f32,
    best_upgrade_prior: f32,
    best_upgrade_kind: &'static str,
    k_worlds: u32,
}

#[derive(Clone, Debug)]
struct ClosePairLocal {
    cand_a_root: ActionKey,
    cand_a_sub: Option<ActionKey>,
    cand_b_root: ActionKey,
    cand_b_sub: Option<ActionKey>,
    horizon_turns: i32,
    search_delta_q: f32,
    search_t_stat: f32,
}

/// Captured close distinct-root sibling pair for Track #3 (`Vrank-M4`) fresh-CRN post-leaf
/// continuation labeling (eliminates trigger-world Winner's Curse!).
#[derive(Clone)]
pub struct CapturedClosePair {
    pub game_id: i32,
    pub deal_seed: u64,
    pub decision_id: i32,
    pub root_state: GameState,
    pub knowledge: PublicKnowledgeTracker,
    pub root_actor: u8,
    pub root_turn: u16,
    pub frame_kind: &'static str,
    pub map_ids: [MapId; 2],
    pub cand_a_root: ActionKey,
    pub cand_a_sub: Option<ActionKey>,
    pub cand_b_root: ActionKey,
    pub cand_b_sub: Option<ActionKey>,
    pub det_seed_base: u64,
    pub horizon_turns: i32,
    pub search_delta_q: f32,
    pub search_t_stat: f32,
}

#[inline]
fn is_capture_eligible_frame(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::Turn { .. }
            | Frame::ActBuild { .. }
            | Frame::ActAnimals { .. }
            | Frame::ActAssociation { .. }
            | Frame::ActSponsors { .. }
            | Frame::ActCards { .. }
            | Frame::SetupKeep { .. }
            | Frame::ActionDraft { .. }
            | Frame::FreeBuild { .. }
            | Frame::DiscardHand { .. }
            | Frame::ConservationTile { .. }
            | Frame::TakeCard { .. }
            | Frame::Upgrade { .. }
            | Frame::UpgradeOrWorker { .. }
    )
}

#[inline]
fn mix_u64_capture(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
struct UpgradeExitLocal {
    frame_kind_id: u8, // 0 = Upgrade, 1 = UpgradeOrWorker
    upgrade_count: u8,
    n_opts: u8,
    pi_0: [f32; 6],
    q_mean: [f32; 6],
    q_se_vs_best: [f32; 6],
    k_worlds: u16,
    chosen_idx: u8,
    greedy_idx: u8,
}

#[derive(Clone)]
struct CapturedUpgradeExit {
    game_id: i32,
    deal_seed: i64,
    seat: u8,
    turn_number: i16,
    frame_kind_id: u8,
    upgrade_count: u8,
    n_opts: u8,
    pi_0: [f32; 6],
    q_mean: [f32; 6],
    q_se_vs_best: [f32; 6],
    k_worlds: u16,
    chosen_idx: u8,
    greedy_idx: u8,
    state: GameState,
    opts: Vec<ActionKey>,
}

#[derive(Clone)]
struct CapturedAnchorSample {
    game_id: i32,
    deal_seed: i64,
    seat: u8,
    turn_number: i16,
    frame_kind: &'static str,
    state: GameState,
    opts: Vec<ActionKey>,
    logp_0: Vec<f32>,
}

/// De-privileged (`privileged = false`, 0-bit Zero-Leak) packed `v18` Upgrade-Frame ExIt batch.
pub struct EncodedUpgradeExitBatch {
    pub num_rows: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub v18_housing: bool,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub option_words: Vec<i16>,
    pub option_cards: Vec<i16>,
    pub option_numbers: Vec<f32>,
    pub option_cell_ids: Vec<u8>,
    pub option_packed_slots: Vec<i16>,
    pub option_build_cat: Vec<u8>,
    pub counts: Vec<i32>,
    pub owner: Vec<i32>,
    pub deal_seed: Vec<i64>,
    pub game_id: Vec<i32>,
    pub seat: Vec<u8>,
    pub turn_number: Vec<i16>,
    pub frame_kind: Vec<u8>,
    pub upgrade_count: Vec<u8>,
    pub n_opts: Vec<u8>,
    pub pi_0: Vec<f32>,         // flat [N * 6]
    pub q_mean: Vec<f32>,       // flat [N * 6], raw unbiased Q (zero prior_weight!)
    pub q_se_vs_best: Vec<f32>, // flat [N * 6], exact Paired-CRN SE vs best
    pub k_worlds: Vec<u16>,
    pub chosen_idx: Vec<u8>,
    pub greedy_idx: Vec<u8>,
}

/// De-privileged (`privileged = false`, 0-bit Zero-Leak) packed `v18` non-upgrade Anchor batch.
pub struct EncodedAnchorBatch {
    pub num_rows: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub v18_housing: bool,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub option_words: Vec<i16>,
    pub option_cards: Vec<i16>,
    pub option_numbers: Vec<f32>,
    pub option_cell_ids: Vec<u8>,
    pub option_packed_slots: Vec<i16>,
    pub option_build_cat: Vec<u8>,
    pub counts: Vec<i32>,
    pub owner: Vec<i32>,
    pub logp_0: Vec<f32>, // flat [M], exact frozen pre-distill log-probabilities
    pub deal_seed: Vec<i64>,
    pub game_id: Vec<i32>,
    pub seat: Vec<u8>,
    pub turn_number: Vec<i16>,
    pub frame_kind: Vec<&'static str>,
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
    uow_probe: Option<Uow1wProbeLocal>,
    close_pair: Option<ClosePairLocal>,
    upgrade_exit: Option<UpgradeExitLocal>,
    anchor_logp0: Option<Vec<f32>>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MacroPhase {
    NeedRootPolicy,
    NeedMacroSubPolicy,
    RolloutPolicy,
    LeafValue,
    Done,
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

/// Zero-leak CRN Multi-World 3-Ply Max-Min-Max Macro-Horizon Search v4.2/v4.3 for ONE decision.
pub struct MacroSearch {
    cfg: MacroConfig,
    true_state: GameState,
    knowledge: Option<PublicKnowledgeTracker>,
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
    /// (enables exact paired-CRN Student-t verification AND Top-Two racing!).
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
    result: Option<MacroResult>,
}

impl MacroSearch {
    pub fn start(true_state: &GameState, root_options: Vec<ActionKey>, cfg: MacroConfig) -> Self {
        Self::start_inner(true_state.clone(), root_options, cfg, None)
    }

    /// Start a `MacroSearch` with optional Public-Info v2 `PublicKnowledgeTracker`.
    /// When `cfg.use_public_info_v2` is true and `knowledge` is `Some(pk)`, sanitizes
    /// `players[opp].public_hand` on the search's root copy so `v18` `SLICE_OTHER_KNOWN`
    /// never sees reshuffle ghost cards or cards proven pouched via `RevealAllHand`.
    pub fn start_with_knowledge(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        data: &GameData,
    ) -> Self {
        let mut root_copy = true_state.clone();
        let kept_pk = if cfg.use_public_info_v2 {
            if let Some(pk) = knowledge {
                let actor = engine::to_move(&root_copy);
                let opp = 1 - (actor as usize);
                root_copy.players[opp].public_hand = pk.sanitized_public_hand(data);
                Some(pk.clone())
            } else {
                None
            }
        } else {
            None
        };
        Self::start_inner(root_copy, root_options, cfg, kept_pk)
    }

    fn start_inner(
        true_state: GameState,
        root_options: Vec<ActionKey>,
        cfg: MacroConfig,
        knowledge: Option<PublicKnowledgeTracker>,
    ) -> Self {
        let actor = engine::to_move(&true_state);
        let frame_kind = true_state
            .stack
            .last()
            .map(Frame::kind_str)
            .unwrap_or("empty");
        let root_turns = total_turns(&true_state);
        let my_root_vp = true_state.players[actor as usize].victory_points() as f32;
        let opp_root_vp = true_state.players[1 - (actor as usize)].victory_points() as f32;
        let root_vp_lead = my_root_vp - opp_root_vp;
        let root_end_triggered = true_state.end_by.is_some();
        Self {
            cfg,
            true_state,
            knowledge,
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
            result: None,
        }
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
        match self.phase {
            MacroPhase::NeedRootPolicy => {
                if out_items.is_empty() || out_items.len() < cap {
                    out_items.push((&self.true_state, self.root_options.as_slice()));
                    out_targets.push((slot_idx, usize::MAX));
                    out_counts.push(self.root_options.len());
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
                    }
                }
            }
            _ => {}
        }
    }

    pub fn collect_pending_value<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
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

    /// T1-2 Horizon-Gated Soft-Rao-Blackwell terminal anchor blend:
    /// - `soft_term_anchor_turns == 0` (default OFF): preserves exact `v4.2` `terminal_anchor_mode`.
    /// - `soft_term_anchor_turns > 0`:
    ///   * Returns exact `tv` (`w_eff = 0.0`) whenever `true_state.end_by.is_some()` at root;
    ///   * Otherwise scales each active anchor smoothly over post-anchor turns
    ///     `post = (term_turns - anchor_turns).max(0)` via `min(1.0, post / soft_term_anchor_turns)`,
    ///     keeping full Rao-Blackwell variance reduction on noisy late-midgame rollouts while
    ///     decaying cleanly to exact `tv` when the game terminates right at/before the anchor!
    #[inline]
    fn blend_terminal_with_anchors(
        &self,
        tv: f32,
        term_turns: i32,
        a1: Option<f32>,
        a2: Option<f32>,
    ) -> f32 {
        if self.cfg.soft_term_anchor_turns == 0 {
            return if self.cfg.terminal_anchor_mode >= 1 {
                tv
            } else {
                self.blend_with_anchors(tv, a1, a2)
            };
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
    fn is_uow_1w_probe(&self) -> bool {
        self.cfg.force_uow_worker_probe
            && matches!(
                self.true_state.stack.last(),
                Some(Frame::UpgradeOrWorker { player })
                    if self.true_state.players[*player as usize].workers == 1
            )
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
        let is_eg = is_endgame(&self.true_state, self.cfg.endgame_vp_thresh);
        let is_trivial = frame.is_some_and(is_trivial_order_frame);
        let is_turn_root = matches!(frame, Some(Frame::Turn { .. }));
        let is_uow_probe = self.is_uow_1w_probe();
        let is_force_upg = self.is_force_upgrade_root();
        // CRITICAL short-circuit guard for `frame_scope == 4` (`UpgradeOnly` ExIt collector):
        // prevent `is_open` / `is_eg` from triggering search on non-upgrade frames!
        let frame_ok = if self.cfg.frame_scope == 4 {
            matches!(
                frame,
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
        } else {
            is_open
                || is_uow_probe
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
        } else if is_turn_root && self.cfg.turn_skip_p1_thresh > 0.0 {
            self.cfg.turn_skip_p1_thresh
        } else {
            self.cfg.skip_p1_thresh
        };

        if n_opts <= 1 || (!is_uow_probe && !is_force_upg && (!frame_ok || p1 >= skip_thresh)) {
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
        let is_build = matches!(frame, Some(Frame::ActBuild { .. }));
        let mut cands: Vec<usize> = if is_force_upg {
            // Bypass `min_cand_prob` & `max_cands`: expand ALL legal upgrades (+ Worker if legal, <= 6)!
            let mut all: Vec<usize> = (0..n_opts).collect();
            all.sort_by(|&a, &b| {
                self.root_probs[b]
                    .total_cmp(&self.root_probs[a])
                    .then_with(|| a.cmp(&b))
            });
            all
        } else if is_build {
            let strat = stratified_build_candidates(&self.root_options, &self.root_probs, 1, max_c);
            let mut filtered: Vec<usize> = strat
                .into_iter()
                .filter(|&i| self.root_probs[i] >= self.cfg.min_cand_prob * 0.5)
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
            cands.truncate(max_c);
        }
        if is_uow_probe {
            // Guarantee BOTH `ActionKey::Worker` and top-prior `ActionKey::Upgrade(_)` are searched!
            if let Some(w_idx) = self
                .root_options
                .iter()
                .position(|o| matches!(o, ActionKey::Worker))
            {
                if !cands.contains(&w_idx) {
                    if cands.len() >= max_c {
                        cands.pop();
                    }
                    cands.push(w_idx);
                }
            }
            if let Some(u_idx) = (0..n_opts)
                .filter(|&i| matches!(self.root_options[i], ActionKey::Upgrade(_)))
                .max_by(|&a, &b| {
                    self.root_probs[a]
                        .total_cmp(&self.root_probs[b])
                        .then_with(|| b.cmp(&a))
                })
            {
                if !cands.contains(&u_idx) {
                    if cands.len() >= max_c {
                        cands.pop();
                    }
                    cands.push(u_idx);
                }
            }
        }
        if cands.len() <= 1 {
            self.finish_greedy();
            return;
        }

        let (k_worlds, h_turns) = if is_open {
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
            (
                self.cfg.num_worlds.max(1),
                self.cfg.horizon_turns.max(1),
            )
        };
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
                engine::step_trusted(&mut mid, &self.root_options[ci], data);
                let mid_opts = advance_forced(&mut mid, data);
                let safe_lift = !mid.over
                    && mid_opts.len() >= 2
                    && mid.deck.len() == orig_deck_len
                    && mid.final_deck.len() == orig_final_len
                    && engine::to_move(&mid) == self.actor
                    && mid.stack.last().is_some_and(is_deterministic_macro_subframe);
                if safe_lift {
                    self.sub_probes.push(PendingSubProbe {
                        root_idx: ci,
                        mid_state: mid,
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
        if sub_p[best_sub] >= sub_skip {
            self.macro_cands.push(MacroCand {
                root_idx: root_ci,
                sub_opt: None,
                prior_logp: root_lp,
            });
            return;
        }
        let is_build = matches!(pr.mid_state.stack.last(), Some(Frame::ActBuild { .. }));
        let chosen_subs: Vec<usize> = if is_build {
            let strat = stratified_build_candidates(&pr.mid_opts, &sub_p, 1, max_b);
            let mut flt: Vec<usize> = strat
                .into_iter()
                .filter(|&i| sub_p[i] >= sub_min_p)
                .collect();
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
        let k_worlds = self.total_worlds_target;
        let first_k = if self.cfg.halving_first_worlds > 0
            && self.cfg.halving_first_worlds < k_worlds
            && m > 2
        {
            self.cfg.halving_first_worlds
        } else {
            k_worlds
        };
        let active_positions: Vec<usize> = (0..m).collect();
        self.spawn_world_batch(first_k, &active_positions, det_rng, data);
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
                engine::step_trusted(&mut st, &self.root_options[mc.root_idx], data);
                let mut opts = advance_forced(&mut st, data);
                if let Some(ref sub_opt) = mc.sub_opt {
                    if !st.over && !opts.is_empty() {
                        engine::step_trusted(&mut st, sub_opt, data);
                        opts = advance_forced(&mut st, data);
                    }
                }
                let is_term = st.over || opts.is_empty();
                let at_horizon = !is_term
                    && total_turns(&st) >= self.target_turns
                    && matches!(st.stack.last(), Some(Frame::Turn { .. }));
                let rollout_done = is_term || at_horizon || self.cfg.max_rollout_steps == 0;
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
        // Level 1: 2-Ply Adversarial Opponent Counterplay (Turn OR uncertain Sub-Frame if opp_sub_fork!)
        let opp_check = {
            let br = &self.branches[branch_idx];
            if self.cfg.opp_reply_cands >= 2
                && !br.opp_forked
                && br.opts.len() >= 2
                && engine::to_move(&br.state) != self.actor
            {
                let cur_t = total_turns(&br.state);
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
                    self.cfg.opp_reply_cands.min(2)
                } else {
                    self.cfg.opp_reply_cands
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
                let base_opts = self.branches[branch_idx].opts.clone();
                let base_cpos = self.branches[branch_idx].cand_pos;
                let base_wid = self.branches[branch_idx].world_id;
                let base_gid = self.branches[branch_idx].group_id;
                let base_steps = self.branches[branch_idx].steps;
                let base_a1 = self.branches[branch_idx].anchor1;
                let base_a2 = self.branches[branch_idx].anchor2;
                for &ri in &replies[1..] {
                    let mut st = base_state.clone();
                    engine::step_trusted(&mut st, &base_opts[ri], data);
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
                engine::step_trusted(&mut self.branches[branch_idx].state, &opt0, data);
                self.branches[branch_idx].steps += 1;
                self.rollout_steps_sum += 1;
                self.advance_branch_in_place(branch_idx, data);
                return;
            } else if (opp_check == 1 && !self.cfg.opp_sub_fork) || opp_check == 2 {
                self.branches[branch_idx].opp_forked = true;
            }
        }

        // Level 2: 3-Ply Max-Min-Max: Actor's next Turn (OR uncertain Sub-Frame if me_sub_fork!)
        let me_check = {
            let br = &self.branches[branch_idx];
            if self.cfg.me_next_cands >= 2
                && !br.me_forked
                && br.opts.len() >= 2
                && engine::to_move(&br.state) == self.actor
                && total_turns(&br.state) >= self.root_turns + 2
            {
                let cur_t = total_turns(&br.state);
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
                    .take(self.cfg.me_next_cands)
                    .filter(|&i| probs[i] >= 0.10)
                    .collect();
                if moves.len() < 2 {
                    moves = order.into_iter().take(2).collect();
                }
                let p_sum: f32 = moves.iter().map(|&i| probs[i]).sum::<f32>().max(1e-8);
                let base_state = self.branches[branch_idx].state.clone();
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
                    engine::step_trusted(&mut st, &base_opts[mi], data);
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
                engine::step_trusted(&mut self.branches[branch_idx].state, &opt0, data);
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
        engine::step_trusted(&mut self.branches[branch_idx].state, &opt, data);
        self.branches[branch_idx].steps += 1;
        self.rollout_steps_sum += 1;
        self.advance_branch_in_place(branch_idx, data);
    }

    fn advance_branch_in_place(&mut self, branch_idx: usize, data: &GameData) {
        let target_turns = self.target_turns;
        let a1_turns = self.anchor1_turns;
        let a2_turns = self.anchor2_turns;
        let max_steps = self.cfg.max_rollout_steps;
        let actor = self.actor;
        let mgn_w = self.cfg.term_mgn_w;
        let dyn_center = self.cfg.dynamic_score_center;
        let score_center = self.root_vp_lead;
        let score_scale = self.cfg.score_center_scale;
        let (is_over, tv, term_turns, a1, a2) = {
            let br = &mut self.branches[branch_idx];
            let next_opts = advance_forced(&mut br.state, data);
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
                    total_turns(&br.state),
                    br.anchor1,
                    br.anchor2,
                )
            } else if br.steps >= max_steps
                || (total_turns(&br.state) >= target_turns
                    && matches!(br.state.stack.last(), Some(Frame::Turn { .. })))
            {
                br.opts.clear();
                br.rollout_done = true;
                (false, 0.0, 0, None, None)
            } else {
                br.opts = next_opts;
                let cur_t = total_turns(&br.state);
                let is_t = matches!(br.state.stack.last(), Some(Frame::Turn { .. }));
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
        let next_opts = advance_forced(&mut br.state, data);
        if br.state.over || next_opts.is_empty() {
            br.opts.clear();
            br.rollout_done = true;
            br.is_terminal = true;
            let tv = self.eval_terminal_value(&br.state);
            let final_v = self.blend_terminal_with_anchors(
                tv,
                total_turns(&br.state),
                br.anchor1,
                br.anchor2,
            );
            br.score = Some(final_v);
            self.terminal_leaves += 1;
            self.total_leaves += 1;
        } else if br.steps >= self.cfg.max_rollout_steps
            || (total_turns(&br.state) >= self.target_turns
                && matches!(br.state.stack.last(), Some(Frame::Turn { .. })))
        {
            br.opts.clear();
            br.rollout_done = true;
        } else {
            br.opts = next_opts;
            let cur_t = total_turns(&br.state);
            let is_t = matches!(br.state.stack.last(), Some(Frame::Turn { .. }));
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
        debug_assert!(self.branches[branch_idx].score.is_none() && !self.branches[branch_idx].is_terminal);
        let base_v = if self.cfg.endgame_proj_blend > 0.0 && end_by_some {
            let vps = scoring::projected_final_vps(&self.branches[branch_idx].state, data);
            let my_p = vps[self.actor as usize];
            let opp_p = vps[1 - (self.actor as usize)];
            let proj = ((my_p - opp_p) / 14.0).tanh();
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
        // Two-pointer O(n) exact CRN `world_id` pairing (bit-exact to 0..n when world_ids match,
        // and strictly preserves paired-CRN alignment across dynamic Top-Two racing batches!).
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

    /// Pure prior-free Paired-CRN standard error of `Q(a) - Q(b)` across shared `world_id`s.
    fn paired_crn_se_raw(&self, a: usize, b: usize) -> f32 {
        if a == b {
            return 0.0;
        }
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
            return 0.0;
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
        ((var_sum / ((n - 1) as f64)) / (n as f64)).sqrt() as f32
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

        // Optional Stage 1: CRN Sequential Halving
        if self.stage == 0 && self.worlds_spawned < self.total_worlds_target {
            self.stage = 1;
            let rem_k = self.total_worlds_target - self.worlds_spawned;
            let mut order: Vec<usize> = (0..self.macro_cands.len()).collect();
            order.sort_by(|&a, &b| {
                self.cand_score_at(b)
                    .total_cmp(&self.cand_score_at(a))
                    .then_with(|| a.cmp(&b))
            });
            if self.is_force_upgrade_root() {
                // Force-expand-all-5 upgrades: bypass Stage-1 halving so ALL <= 6 options get equal K!
                self.spawn_world_batch(rem_k, &order, det_rng, data);
                return;
            }
            let keep = self
                .macro_cands
                .len()
                .div_ceil(2)
                .max(2)
                .min(self.macro_cands.len());
            // Deduplicate by distinct `root_idx` so halving never wastes all slots on 1 root move.
            let mut kept_order: Vec<usize> = Vec::with_capacity(keep);
            let mut seen_roots: Vec<usize> = Vec::with_capacity(keep);
            for &idx in &order {
                let r = self.macro_cands[idx].root_idx;
                if !seen_roots.contains(&r) {
                    seen_roots.push(r);
                    kept_order.push(idx);
                    if kept_order.len() >= keep {
                        break;
                    }
                }
            }
            if kept_order.len() < 2 {
                kept_order = order.into_iter().take(keep).collect();
            }
            if self.is_uow_1w_probe() {
                if let Some(w_pos) = self
                    .macro_cands
                    .iter()
                    .position(|mc| matches!(self.root_options[mc.root_idx], ActionKey::Worker))
                {
                    if !kept_order.contains(&w_pos) {
                        kept_order.push(w_pos);
                    }
                }
                if let Some(u_pos) = (0..self.macro_cands.len())
                    .filter(|&i| {
                        matches!(
                            self.root_options[self.macro_cands[i].root_idx],
                            ActionKey::Upgrade(_)
                        )
                    })
                    .max_by(|&a, &b| {
                        self.cand_score_at(a)
                            .total_cmp(&self.cand_score_at(b))
                            .then_with(|| b.cmp(&a))
                    })
                {
                    if !kept_order.contains(&u_pos) {
                        kept_order.push(u_pos);
                    }
                }
            }
            self.spawn_world_batch(rem_k, &kept_order, det_rng, data);
            return;
        }

        // T1-3 Mini-Batched Top-Two Paired-CRN Racing (opt-in; replaces rigid Stage 2/3 when ON!)
        if self.cfg.top_two_racing && self.macro_cands.len() >= 2 {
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
                // Strictly deduplicate by `root_idx` (best macro cand per root move) to eliminate
                // duplicate-root bias in Top-Two racing.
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
        } else {
            // Gen-3/Gen-4 Stage 2: Adaptive Finals CRN Verification (exact paired Student-t OR scalar margin!)
            if self.stage < 2
                && self.cfg.verify_extra_worlds > 0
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
                        // Exact Paired-CRN Student-t Selection!
                        let mut rivals: Vec<(usize, f32)> = active
                            .iter()
                            .skip(1)
                            .copied()
                            .filter(|&i| self.macro_cands[i].root_idx != top_root)
                            .map(|i| (i, self.paired_crn_t(best, i)))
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
                        self.stage = 2;
                        self.verified = true;
                        let extra_k = self.cfg.verify_extra_worlds;
                        self.spawn_world_batch(extra_k, &finalists, det_rng, data);
                        return;
                    }
                }
            }

            // Gen-4.1 Stage 3: Championship Tiebreaker (top-2 distinct-root finalists when still unresolved!)
            if self.stage == 2
                && self.cfg.verify_stage3_worlds > 0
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
                        if self.paired_crn_t(best, runner_up) < self.cfg.verify_stage3_t_thresh {
                            self.stage = 3;
                            let extra3 = self.cfg.verify_stage3_worlds;
                            self.spawn_world_batch(extra3, &[best, runner_up], det_rng, data);
                            return;
                        }
                    }
                }
            }
        }

        // Finalize!
        let max_cnt = self.cand_cnts.iter().copied().max().unwrap_or(0);
        let use_race_pool =
            self.cfg.top_two_racing && self.race_rounds > 0 && !self.race_pool.is_empty();
        let mut best_pos = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        let mut scores = Vec::with_capacity(self.macro_cands.len());
        let mut root_cands = Vec::with_capacity(self.macro_cands.len());
        let mut active_full: Vec<usize> = Vec::with_capacity(self.macro_cands.len());
        for i in 0..self.macro_cands.len() {
            let sc = self.cand_score_at(i);
            scores.push(sc);
            root_cands.push(self.macro_cands[i].root_idx);
            let is_eligible = if use_race_pool {
                self.race_pool.contains(&i)
            } else {
                self.cand_cnts[i] == max_cnt
            };
            if is_eligible {
                active_full.push(i);
                if sc > best_sc {
                    best_sc = sc;
                    best_pos = i;
                }
            }
        }

        // Track #4 `W2@1w` Tier 1 Probe telemetry extraction
        let uow_probe = if self.is_uow_1w_probe() {
            let worker_pos = self
                .macro_cands
                .iter()
                .position(|mc| matches!(self.root_options[mc.root_idx], ActionKey::Worker));
            let upg_pos = (0..self.macro_cands.len())
                .filter(|&i| {
                    self.cand_cnts[i] > 0
                        && matches!(
                            self.root_options[self.macro_cands[i].root_idx],
                            ActionKey::Upgrade(_)
                        )
                })
                .max_by(|&a, &b| {
                    let qa = self.cand_sums[a] / (self.cand_cnts[a].max(1) as f32);
                    let qb = self.cand_sums[b] / (self.cand_cnts[b].max(1) as f32);
                    qa.total_cmp(&qb).then_with(|| b.cmp(&a))
                });
            match (worker_pos, upg_pos) {
                (Some(wp), Some(up)) if self.cand_cnts[wp] > 0 && self.cand_cnts[up] > 0 => {
                    let wq = self.cand_sums[wp] / (self.cand_cnts[wp] as f32);
                    let uq = self.cand_sums[up] / (self.cand_cnts[up] as f32);
                    let w_ri = self.macro_cands[wp].root_idx;
                    let u_ri = self.macro_cands[up].root_idx;
                    let u_kind = match self.root_options[u_ri] {
                        ActionKey::Upgrade(ak) => ak.as_str(),
                        _ => "unknown",
                    };
                    Some(Uow1wProbeLocal {
                        worker_q: wq,
                        best_upgrade_q: uq,
                        delta_q: wq - uq,
                        worker_prior: self.root_probs.get(w_ri).copied().unwrap_or(0.0),
                        best_upgrade_prior: self.root_probs.get(u_ri).copied().unwrap_or(0.0),
                        best_upgrade_kind: u_kind,
                        k_worlds: self.cand_cnts[wp].min(self.cand_cnts[up]),
                    })
                }
                _ => None,
            }
        } else {
            None
        };

        // Track #3 Close Distinct-Root Sibling Pair capture trigger
        let close_pair = if self.cfg.capture_close_pairs
            && active_full.len() >= 2
            && self.true_state.stack.last().is_some_and(is_capture_eligible_frame)
        {
            active_full.sort_by(|&a, &b| {
                self.cand_score_at(b)
                    .total_cmp(&self.cand_score_at(a))
                    .then_with(|| a.cmp(&b))
            });
            let best_i = active_full[0];
            let top_root = self.macro_cands[best_i].root_idx;
            if let Some(&runner_i) = active_full
                .iter()
                .skip(1)
                .find(|&&i| self.macro_cands[i].root_idx != top_root)
            {
                let dq = (self.cand_score_at(best_i) - self.cand_score_at(runner_i)).abs();
                let t_stat = self.paired_crn_t(best_i, runner_i);
                if dq <= self.cfg.capture_delta_q_thresh || t_stat < self.cfg.capture_t_thresh {
                    let is_open = self.true_state.stack.last().is_some_and(is_opening_frame);
                    let h_turns = if is_open {
                        self.cfg.opening_horizon_turns.max(1)
                    } else {
                        self.cfg.horizon_turns.max(1)
                    };
                    Some(ClosePairLocal {
                        cand_a_root: self.root_options[self.macro_cands[best_i].root_idx].clone(),
                        cand_a_sub: self.macro_cands[best_i].sub_opt.clone(),
                        cand_b_root: self.root_options[self.macro_cands[runner_i].root_idx].clone(),
                        cand_b_sub: self.macro_cands[runner_i].sub_opt.clone(),
                        horizon_turns: h_turns,
                        search_delta_q: dq,
                        search_t_stat: t_stat,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Track #4 (`M4-Free5`) Upgrade-Frame-Only Unbiased ExIt Q-vector capture
        let upgrade_exit = if self.cfg.capture_upgrade_exit {
            let fkind_opt = match self.true_state.stack.last() {
                Some(Frame::Upgrade { .. }) => Some(0u8),
                Some(Frame::UpgradeOrWorker { .. }) => Some(1u8),
                _ => None,
            };
            let n_opts = self.root_options.len();
            if let (Some(frame_kind_id), true) = (fkind_opt, (2..=6).contains(&n_opts)) {
                let mut pos_for_opt = [usize::MAX; 6];
                for (ci, mc) in self.macro_cands.iter().enumerate() {
                    if mc.root_idx < n_opts && self.cand_cnts[ci] > 0 {
                        pos_for_opt[mc.root_idx] = ci;
                    }
                }
                if (0..n_opts).all(|ri| pos_for_opt[ri] != usize::MAX) {
                    let mut pi_0 = [0.0f32; 6];
                    let mut q_mean = [0.0f32; 6];
                    let mut q_se_vs_best = [0.0f32; 6];
                    let mut min_k = u32::MAX;
                    let mut best_raw_ri = 0usize;
                    let mut best_raw_q = f32::NEG_INFINITY;
                    for ri in 0..n_opts {
                        let ci = pos_for_opt[ri];
                        let cnt = self.cand_cnts[ci];
                        min_k = min_k.min(cnt);
                        let q = self.cand_sums[ci] / (cnt as f32);
                        pi_0[ri] = self.root_probs.get(ri).copied().unwrap_or(0.0);
                        q_mean[ri] = q;
                        if q > best_raw_q {
                            best_raw_q = q;
                            best_raw_ri = ri;
                        }
                    }
                    let best_raw_pos = pos_for_opt[best_raw_ri];
                    for (se_dst, &opt_pos) in q_se_vs_best.iter_mut().zip(pos_for_opt.iter()).take(n_opts) {
                        *se_dst = self.paired_crn_se_raw(best_raw_pos, opt_pos);
                    }
                    Some(UpgradeExitLocal {
                        frame_kind_id,
                        upgrade_count: self.true_state.players[self.actor as usize].upgrade_count()
                            as u8,
                        n_opts: n_opts as u8,
                        pi_0,
                        q_mean,
                        q_se_vs_best,
                        k_worlds: min_k.min(u16::MAX as u32) as u16,
                        chosen_idx: self.macro_cands[best_pos].root_idx as u8,
                        greedy_idx: self.greedy_idx as u8,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let anchor_logp0 = if self.cfg.capture_anchor_prob > 0.0
            && self.root_options.len() >= 2
            && !matches!(
                self.true_state.stack.last(),
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
        {
            Some(self.root_log_priors.clone())
        } else {
            None
        };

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
            uow_probe,
            close_pair,
            upgrade_exit,
            anchor_logp0,
        });
        self.phase = MacroPhase::Done;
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
        let anchor_logp0 = if self.cfg.capture_anchor_prob > 0.0
            && self.root_options.len() >= 2
            && !matches!(
                self.true_state.stack.last(),
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
        {
            Some(self.root_log_priors.clone())
        } else {
            None
        };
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
            uow_probe: None,
            close_pair: None,
            upgrade_exit: None,
            anchor_logp0,
        });
        self.phase = MacroPhase::Done;
    }
}

// ============================================================================
// Unified Concurrent Runner: Greedy / Gumbel / MacroSearch Head-to-Head!
// ============================================================================

#[derive(Copy, Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum UnifiedAgentSpec {
    Greedy { v18_housing: bool },
    Gumbel {
        strategic_sims: u32,
        build_sims: u32,
        sub_sims: u32,
        num_worlds: usize,
        c_scale: f32,
        q_rescale_floor: f32,
        privileged_value: bool,
        v18_housing: bool,
    },
    Macro(MacroConfig),
}

impl UnifiedAgentSpec {
    fn v18_housing(&self) -> bool {
        match *self {
            Self::Greedy { v18_housing } => v18_housing,
            Self::Gumbel { v18_housing, .. } => v18_housing,
            Self::Macro(c) => c.v18_housing,
        }
    }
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
    pub uow_1w_probes: Vec<Uow1wProbeRecord>,
    /// Track #4 (`M4-Free5`): count of Seat-A search overrides onto each `ActionKey::Upgrade(ak)` (`[An,Bu,Ca,As,Sp]`).
    pub upgrade_switch_counts: [u32; 5],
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
    game_idx: usize,
    seed: u64,
    seat_a: u8,
    state: GameState,
    rng: GameRng,
    knowledge: [PublicKnowledgeTracker; 2],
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
    uow_1w_probes: Vec<Uow1wProbeRecord>,
    upgrade_switch_counts: [u32; 5],
    captured_pairs: Vec<CapturedClosePair>,
    capture_bucket_cnts: [usize; 4],
    captured_upgrade_exits: Vec<CapturedUpgradeExit>,
    captured_anchors: Vec<CapturedAnchorSample>,
    last_break_pos: i32,
    breaks_seen: u16,
    rhythm: [SeatRhythm; 2],
    mode: SlotMode,
}

impl UnifiedSlot {
    fn update_rhythm(&mut self) {
        if self.state.break_pos < self.last_break_pos {
            self.breaks_seen = self.breaks_seen.saturating_add(1);
        }
        self.last_break_pos = self.state.break_pos;
        for seat in 0..2 {
            let pl = &self.state.players[seat];
            let r = &mut self.rhythm[seat];
            if r.first_proj_turn == 0 && !pl.support_history.is_empty() {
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
        let evs = public_events::capture_public_events(|| {
            engine::step_trusted(&mut self.state, opt, data);
        });
        self.knowledge[0].observe_all(&evs);
        self.knowledge[1].observe_all(&evs);
    }

    fn setup_next_decision(&mut self, specs: [UnifiedAgentSpec; 2], data: &GameData) {
        self.update_rhythm();
        if self.decisions >= MAX_EVAL_DECISIONS {
            self.mode = SlotMode::Finished;
            return;
        }
        let (opts, evs) =
            public_events::capture_public_events_ret(|| advance_forced(&mut self.state, data));
        self.knowledge[0].observe_all(&evs);
        self.knowledge[1].observe_all(&evs);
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
                let search = MacroSearch::start_with_knowledge(
                    &self.state,
                    opts.clone(),
                    mcfg,
                    Some(&self.knowledge[actor as usize]),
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

fn collect_audit_seat(
    state: &GameState,
    seat: usize,
    rhythm: &SeatRhythm,
    data: &GameData,
) -> AuditSeatStats {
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
    AuditSeatStats {
        score: state
            .scores
            .map(|s| s[seat])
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
        projects_supported: pl.support_history.len() as u16,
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
    targets: Vec<(usize, usize)>,
    counts: Vec<usize>,
    enc_cfg: EncodeConfig,
}

pub struct MacroH2HRunner {
    specs: [UnifiedAgentSpec; 2],
    slots: Vec<UnifiedSlot>,
    pool: rayon::ThreadPool,
    max_batch_size: usize,
    pending_key: Option<(u8, MacroBatchKind)>,
    pending_targets: Vec<(usize, usize)>,
    pending_counts: Vec<usize>,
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
        Self::new_with_seat_map_pools(
            games,
            map_pool,
            &[],
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            max_batch_size,
            use_py_rng,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_seat_map_pools(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: UnifiedAgentSpec,
        spec_b: UnifiedAgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        data: &GameData,
    ) -> Self {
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
                    let (am, bm) = game_pair_maps[gi];
                    let seat_maps = if seat_a == 0 { [am, bm] } else { [bm, am] };
                    let state = engine::new_game_with_seat_maps(seed, seat_maps, data, use_py_rng);
                    let rng = GameRng::fast(
                        det_base_seed
                            ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ ((gi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    );
                    let init_bp = state.break_pos;
                    let mut sl = UnifiedSlot {
                        game_idx: gi,
                        seed,
                        seat_a,
                        state,
                        rng,
                        knowledge: [
                            PublicKnowledgeTracker::new(0),
                            PublicKnowledgeTracker::new(1),
                        ],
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
                        uow_1w_probes: Vec::new(),
                        upgrade_switch_counts: [0; 5],
                        captured_pairs: Vec::new(),
                        capture_bucket_cnts: [0; 4],
                        captured_upgrade_exits: Vec::new(),
                        captured_anchors: Vec::new(),
                        last_break_pos: init_bp,
                        breaks_seen: 0,
                        rhythm: [SeatRhythm::default(); 2],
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
            pending_key: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.mode, SlotMode::Finished))
    }

    fn need_privileged_for(&self, model_id: u8, kind: MacroBatchKind) -> bool {
        let spec = self.specs[model_id as usize];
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
    }

    fn select_next_queue(&self) -> Option<(u8, MacroBatchKind, usize)> {
        let mut q_est = [[0usize; 3]; 2];
        let mut q_greedy_slots = [0usize; 2];
        for sl in &self.slots {
            match &sl.mode {
                SlotMode::GreedyWait { model_id, .. } => {
                    q_est[*model_id as usize][0] += 1;
                    q_greedy_slots[*model_id as usize] += 1;
                }
                SlotMode::GumbelWait { model_id, search, .. } => {
                    q_est[*model_id as usize][2] += search.pending_evals().len();
                }
                SlotMode::MacroWait { model_id, search, .. } => match search.pending_kind() {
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
                        q_est[*model_id as usize][0] += cnt;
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
                        q_est[*model_id as usize][1] += cnt;
                    }
                    _ => {}
                },
                SlotMode::Finished => {}
            }
        }

        let cap_half = (self.max_batch_size / 2).max(256);
        let mut best_m = 0u8;
        let mut best_k_idx = 0usize;
        let mut best_sz = 0usize;
        for (m, row) in q_est.iter().enumerate() {
            for (k, &sz) in row.iter().enumerate() {
                if sz > best_sz {
                    best_sz = sz;
                    best_m = m as u8;
                    best_k_idx = k;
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
        let cap = self.max_batch_size;
        let mut items: Vec<(&'a GameState, &'a [ActionKey])> = Vec::with_capacity(cap.min(best_sz));
        let mut targets: Vec<(usize, usize)> = Vec::with_capacity(cap.min(best_sz));
        let mut counts: Vec<usize> = Vec::with_capacity(cap.min(best_sz));

        for (si, sl) in self.slots.iter().enumerate() {
            if !items.is_empty() && items.len() >= cap {
                break;
            }
            match &sl.mode {
                SlotMode::GreedyWait { model_id, opts }
                    if *model_id == best_m && kind == MacroBatchKind::PolicyOnly =>
                {
                    items.push((&sl.state, opts.as_slice()));
                    targets.push((si, usize::MAX));
                    counts.push(opts.len());
                }
                SlotMode::GumbelWait { model_id, search, .. }
                    if *model_id == best_m && kind == MacroBatchKind::PolicyAndValue =>
                {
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
                SlotMode::MacroWait { model_id, search, .. } if *model_id == best_m => {
                    if kind == MacroBatchKind::PolicyOnly {
                        search.collect_pending_policy(si, &mut items, &mut targets, &mut counts, cap);
                    } else if kind == MacroBatchKind::ValueOnly {
                        search.collect_pending_value(
                            si,
                            empty_opts,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            cap,
                        );
                    }
                }
                _ => {}
            }
        }

        let spec = self.specs[best_m as usize];
        let privileged = self.need_privileged_for(best_m, kind);
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: spec.v18_housing(),
        };
        CollectedQueue {
            items,
            targets,
            counts,
            enc_cfg,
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
        let (enc_res, privileged, targets, counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let enc_res = self
                .pool
                .install(|| encode_batch_packed_into(&q.items, q.enc_cfg, data, state_bufs, opt_arg))
                .map_err(PpoError::BufferTooSmall)?;
            (enc_res, q.enc_cfg.privileged, q.targets, q.counts)
        };
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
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
        let (best_m, kind, best_sz) = self.select_next_queue()?;
        let (batch, targets, counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let batch = self.pool.install(|| encode_batch(&q.items, q.enc_cfg, data));
            (batch, q.targets, q.counts)
        };
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        Some((best_m, kind, batch))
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
                            search.apply_eval_world(wi, &logits[start..start + cnt], values[pos], data);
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
                                        search.apply_macro_sub_policy(pi, &logits[start..start + cnt]);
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
                            let actor = engine::to_move(&sl.state);
                            if let Some(up) = res.uow_probe {
                                if m_id == 0 {
                                    sl.uow_1w_probes.push(Uow1wProbeRecord {
                                        seed: sl.seed,
                                        turn: (sl.state.players[0].turns_taken
                                            + sl.state.players[1].turns_taken),
                                        actor,
                                        map_name: sl.state.map_id_for(actor).as_str(),
                                        worker_q: up.worker_q,
                                        best_upgrade_q: up.best_upgrade_q,
                                        delta_q: up.delta_q,
                                        worker_prior: up.worker_prior,
                                        best_upgrade_prior: up.best_upgrade_prior,
                                        best_upgrade_kind: up.best_upgrade_kind,
                                        k_worlds: up.k_worlds,
                                    });
                                }
                            }
                            if let Some(cp) = res.close_pair {
                                if let UnifiedAgentSpec::Macro(mc) = specs[m_id as usize] {
                                    let max_cap = mc.capture_max_per_game;
                                    let turn_now = sl.state.players[0].turns_taken
                                        + sl.state.players[1].turns_taken;
                                    // `turn_now` is combined plies (0..62 across both seats);
                                    // stratify evenly across opening / early-mid / late-mid / endgame!
                                    let bucket = if turn_now <= 20 {
                                        0
                                    } else if turn_now <= 40 {
                                        1
                                    } else if turn_now <= 52 {
                                        2
                                    } else {
                                        3
                                    };
                                    let bucket_cap = max_cap.div_ceil(4).max(1);
                                    if sl.captured_pairs.len() < max_cap
                                        && sl.capture_bucket_cnts[bucket] < bucket_cap
                                    {
                                        let h = mix_u64_capture(
                                            sl.seed
                                                ^ ((sl.game_idx as u64)
                                                    .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                                ^ ((sl.decisions as u64 + 1)
                                                    .wrapping_mul(0xD1B5_4A32_D192_ED03)),
                                        );
                                        let u =
                                            ((h >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                                        if u < mc.capture_sample_prob {
                                            let pk = sl.knowledge[actor as usize].clone();
                                            let mut root_st = sl.state.clone();
                                            // Sanitize `opp.public_hand` with Public-Info v2 tracker!
                                            let opp = 1 - (actor as usize);
                                            root_st.players[opp].public_hand =
                                                pk.sanitized_public_hand(data);
                                            let det_seed_base =
                                                mix_u64_capture(h ^ 0xA076_1D64_78BD_642F);
                                            let dec_id = ((sl.game_idx as i32)
                                                .wrapping_mul(10_000))
                                                .wrapping_add(sl.decisions as i32);
                                            sl.capture_bucket_cnts[bucket] += 1;
                                            sl.captured_pairs.push(CapturedClosePair {
                                                game_id: sl.game_idx as i32,
                                                deal_seed: sl.seed,
                                                decision_id: dec_id,
                                                root_state: root_st,
                                                knowledge: pk,
                                                root_actor: actor,
                                                root_turn: turn_now,
                                                frame_kind: res.frame_kind,
                                                map_ids: sl.state.seat_maps,
                                                cand_a_root: cp.cand_a_root,
                                                cand_a_sub: cp.cand_a_sub,
                                                cand_b_root: cp.cand_b_root,
                                                cand_b_sub: cp.cand_b_sub,
                                                det_seed_base,
                                                horizon_turns: cp.horizon_turns,
                                                search_delta_q: cp.search_delta_q,
                                                search_t_stat: cp.search_t_stat,
                                            });
                                        }
                                    }
                                }
                            }
                            if let Some(ue) = res.upgrade_exit {
                                let turn_now = (sl.state.players[0].turns_taken
                                    + sl.state.players[1].turns_taken)
                                    as i16;
                                let mut root_st = sl.state.clone();
                                let opp = 1 - (actor as usize);
                                root_st.players[opp].public_hand =
                                    sl.knowledge[actor as usize].sanitized_public_hand(data);
                                sl.captured_upgrade_exits.push(CapturedUpgradeExit {
                                    game_id: sl.game_idx as i32,
                                    deal_seed: sl.seed as i64,
                                    seat: actor,
                                    turn_number: turn_now,
                                    frame_kind_id: ue.frame_kind_id,
                                    upgrade_count: ue.upgrade_count,
                                    n_opts: ue.n_opts,
                                    pi_0: ue.pi_0,
                                    q_mean: ue.q_mean,
                                    q_se_vs_best: ue.q_se_vs_best,
                                    k_worlds: ue.k_worlds,
                                    chosen_idx: ue.chosen_idx,
                                    greedy_idx: ue.greedy_idx,
                                    state: root_st,
                                    opts: opts.clone(),
                                });
                            }
                            if let Some(lp0) = res.anchor_logp0 {
                                if let UnifiedAgentSpec::Macro(mc) = specs[m_id as usize] {
                                    if mc.capture_anchor_prob > 0.0 && lp0.len() == opts.len() {
                                        let h = mix_u64_capture(
                                            sl.seed
                                                ^ ((sl.game_idx as u64)
                                                    .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                                ^ ((sl.decisions as u64 + 1)
                                                    .wrapping_mul(0x6C62_272E_07BB_0142)),
                                        );
                                        let u =
                                            ((h >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                                        if u < mc.capture_anchor_prob {
                                            let turn_now = (sl.state.players[0].turns_taken
                                                + sl.state.players[1].turns_taken)
                                                as i16;
                                            let mut root_st = sl.state.clone();
                                            let opp = 1 - (actor as usize);
                                            root_st.players[opp].public_hand = sl.knowledge
                                                [actor as usize]
                                                .sanitized_public_hand(data);
                                            sl.captured_anchors.push(CapturedAnchorSample {
                                                game_id: sl.game_idx as i32,
                                                deal_seed: sl.seed as i64,
                                                seat: actor,
                                                turn_number: turn_now,
                                                frame_kind: res.frame_kind,
                                                state: root_st,
                                                opts: opts.clone(),
                                                logp_0: lp0,
                                            });
                                        }
                                    }
                                }
                            }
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

    pub fn results(&self, data: &GameData) -> Vec<H2HGameResult> {
        self.slots
            .iter()
            .map(|sl| {
                let scores = sl.state.scores.unwrap_or_else(|| {
                    [
                        sl.state.players[0].victory_points(),
                        sl.state.players[1].victory_points(),
                    ]
                });
                let truncated = !sl.state.over;
                let winners = if truncated {
                    Vec::new()
                } else {
                    engine::winners(&sl.state).to_vec()
                };
                H2HGameResult {
                    seed: sl.seed,
                    seat_a: sl.seat_a,
                    map_id: sl.state.map_id_for(sl.seat_a),
                    seat_maps: sl.state.seat_maps,
                    scores,
                    winners,
                    decisions: sl.decisions,
                    truncated,
                    seats: [
                        collect_audit_seat(&sl.state, 0, &sl.rhythm[0], data),
                        collect_audit_seat(&sl.state, 1, &sl.rhythm[1], data),
                    ],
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
            for (&k, &(tot, srch, ov)) in &sl.by_frame_a {
                let e = t.by_frame_a.entry(k).or_insert((0, 0, 0));
                e.0 += tot;
                e.1 += srch;
                e.2 += ov;
            }
            t.uow_1w_probes.extend(sl.uow_1w_probes.iter().cloned());
            for (dst, &src) in t
                .upgrade_switch_counts
                .iter_mut()
                .zip(sl.upgrade_switch_counts.iter())
            {
                *dst += src;
            }
        }
        t
    }

    /// Drain all captured Track #3 close distinct-root sibling pairs across all game slots.
    pub fn take_captured_pairs(&mut self) -> Vec<CapturedClosePair> {
        let mut out = Vec::new();
        for sl in &mut self.slots {
            if !sl.captured_pairs.is_empty() {
                out.append(&mut sl.captured_pairs);
            }
        }
        out
    }

    /// Drain & encode all captured Track #4 (`M4-Free5`) unbiased Upgrade-Frame ExIt records
    /// strictly with `privileged = false` (0-bit Zero-Leak on policy distillation inputs!).
    pub fn drain_upgrade_exit_batch(
        &mut self,
        v18_housing: bool,
        data: &GameData,
    ) -> EncodedUpgradeExitBatch {
        let mut recs = Vec::new();
        for sl in &mut self.slots {
            if !sl.captured_upgrade_exits.is_empty() {
                recs.append(&mut sl.captured_upgrade_exits);
            }
        }
        let n = recs.len();
        if n == 0 {
            return EncodedUpgradeExitBatch {
                num_rows: 0,
                total_options: 0,
                pack_len: 1,
                v18_housing,
                scalars: Vec::new(),
                context: Vec::new(),
                packed_card_ids: Vec::new(),
                packed_set_extras: Vec::new(),
                packed_slot_kind: Vec::new(),
                maps_dyn: Vec::new(),
                maps_bid: Vec::new(),
                option_words: Vec::new(),
                option_cards: Vec::new(),
                option_numbers: Vec::new(),
                option_cell_ids: Vec::new(),
                option_packed_slots: Vec::new(),
                option_build_cat: Vec::new(),
                counts: Vec::new(),
                owner: Vec::new(),
                deal_seed: Vec::new(),
                game_id: Vec::new(),
                seat: Vec::new(),
                turn_number: Vec::new(),
                frame_kind: Vec::new(),
                upgrade_count: Vec::new(),
                n_opts: Vec::new(),
                pi_0: Vec::new(),
                q_mean: Vec::new(),
                q_se_vs_best: Vec::new(),
                k_worlds: Vec::new(),
                chosen_idx: Vec::new(),
                greedy_idx: Vec::new(),
            };
        }

        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing,
        };
        let n_sc = cfg.total_scalars();
        let n_slots = cfg.n_set_slots();
        let se = cfg.set_extra_stride();
        let cf = cfg.cell_feature_stride();
        let map_stride = 2 * EV::N_CELLS * cf;
        const PACKED_SLOT_KIND_PAD_2P: u8 = 8;

        let m_tot: usize = recs.iter().map(|r| r.opts.len()).sum();
        let mut scalars = vec![0.0f32; n * n_sc];
        let mut context = vec![0i16; n * 2];
        let mut packed_card_ids = vec![0i16; n * n_slots];
        let mut packed_set_extras = vec![0.0f32; n * n_slots * se];
        let mut packed_slot_kind = vec![PACKED_SLOT_KIND_PAD_2P; n * n_slots];
        let mut maps_dyn = vec![0u8; n * map_stride];
        let mut maps_bid = vec![0i16; n * 2];

        let mut option_words = vec![0i16; m_tot * 3];
        let mut option_cards = vec![0i16; m_tot * 5];
        let mut option_numbers = vec![0.0f32; m_tot * EV::OPTION_NUMBERS];
        let mut option_cell_ids = vec![0u8; m_tot * EV::MAX_OPTION_CELLS];
        let mut option_packed_slots = vec![0i16; m_tot * 5];
        let mut option_build_cat = vec![0u8; m_tot];
        let mut counts = vec![0i32; n];
        let mut owner = vec![0i32; m_tot];

        let enc_res = {
            let items: Vec<(&GameState, &[ActionKey])> = recs
                .iter()
                .map(|r| (&r.state, r.opts.as_slice()))
                .collect();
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
            self.pool
                .install(|| encode_batch_packed_into(&items, cfg, data, &mut sb, Some(&mut ob)))
                .expect("exact-sized upgrade exit buffers cannot overflow")
        };
        let pk = enc_res.pack_len.max(1);
        packed_card_ids.truncate(n * pk);
        packed_set_extras.truncate(n * pk * se);
        packed_slot_kind.truncate(n * pk);

        let mut deal_seed = Vec::with_capacity(n);
        let mut game_id = Vec::with_capacity(n);
        let mut seat = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);
        let mut frame_kind = Vec::with_capacity(n);
        let mut upgrade_count = Vec::with_capacity(n);
        let mut n_opts = Vec::with_capacity(n);
        let mut pi_0 = Vec::with_capacity(n * 6);
        let mut q_mean = Vec::with_capacity(n * 6);
        let mut q_se_vs_best = Vec::with_capacity(n * 6);
        let mut k_worlds = Vec::with_capacity(n);
        let mut chosen_idx = Vec::with_capacity(n);
        let mut greedy_idx = Vec::with_capacity(n);
        for r in recs {
            deal_seed.push(r.deal_seed);
            game_id.push(r.game_id);
            seat.push(r.seat);
            turn_number.push(r.turn_number);
            frame_kind.push(r.frame_kind_id);
            upgrade_count.push(r.upgrade_count);
            n_opts.push(r.n_opts);
            pi_0.extend_from_slice(&r.pi_0);
            q_mean.extend_from_slice(&r.q_mean);
            q_se_vs_best.extend_from_slice(&r.q_se_vs_best);
            k_worlds.push(r.k_worlds);
            chosen_idx.push(r.chosen_idx);
            greedy_idx.push(r.greedy_idx);
        }

        EncodedUpgradeExitBatch {
            num_rows: n,
            total_options: m_tot,
            pack_len: pk,
            v18_housing,
            scalars,
            context,
            packed_card_ids,
            packed_set_extras,
            packed_slot_kind,
            maps_dyn,
            maps_bid,
            option_words,
            option_cards,
            option_numbers,
            option_cell_ids,
            option_packed_slots,
            option_build_cat,
            counts,
            owner,
            deal_seed,
            game_id,
            seat,
            turn_number,
            frame_kind,
            upgrade_count,
            n_opts,
            pi_0,
            q_mean,
            q_se_vs_best,
            k_worlds,
            chosen_idx,
            greedy_idx,
        }
    }

    /// Drain & encode all uniformly sampled Track #4 (`M4-Free5`) non-upgrade Anchor states
    /// strictly with `privileged = false` (0-bit Zero-Leak).
    pub fn drain_anchor_batch(&mut self, v18_housing: bool, data: &GameData) -> EncodedAnchorBatch {
        let mut recs = Vec::new();
        for sl in &mut self.slots {
            if !sl.captured_anchors.is_empty() {
                recs.append(&mut sl.captured_anchors);
            }
        }
        let n = recs.len();
        if n == 0 {
            return EncodedAnchorBatch {
                num_rows: 0,
                total_options: 0,
                pack_len: 1,
                v18_housing,
                scalars: Vec::new(),
                context: Vec::new(),
                packed_card_ids: Vec::new(),
                packed_set_extras: Vec::new(),
                packed_slot_kind: Vec::new(),
                maps_dyn: Vec::new(),
                maps_bid: Vec::new(),
                option_words: Vec::new(),
                option_cards: Vec::new(),
                option_numbers: Vec::new(),
                option_cell_ids: Vec::new(),
                option_packed_slots: Vec::new(),
                option_build_cat: Vec::new(),
                counts: Vec::new(),
                owner: Vec::new(),
                logp_0: Vec::new(),
                deal_seed: Vec::new(),
                game_id: Vec::new(),
                seat: Vec::new(),
                turn_number: Vec::new(),
                frame_kind: Vec::new(),
            };
        }

        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing,
        };
        let n_sc = cfg.total_scalars();
        let n_slots = cfg.n_set_slots();
        let se = cfg.set_extra_stride();
        let cf = cfg.cell_feature_stride();
        let map_stride = 2 * EV::N_CELLS * cf;
        const PACKED_SLOT_KIND_PAD_2P: u8 = 8;

        let m_tot: usize = recs.iter().map(|r| r.opts.len()).sum();
        let mut scalars = vec![0.0f32; n * n_sc];
        let mut context = vec![0i16; n * 2];
        let mut packed_card_ids = vec![0i16; n * n_slots];
        let mut packed_set_extras = vec![0.0f32; n * n_slots * se];
        let mut packed_slot_kind = vec![PACKED_SLOT_KIND_PAD_2P; n * n_slots];
        let mut maps_dyn = vec![0u8; n * map_stride];
        let mut maps_bid = vec![0i16; n * 2];

        let mut option_words = vec![0i16; m_tot * 3];
        let mut option_cards = vec![0i16; m_tot * 5];
        let mut option_numbers = vec![0.0f32; m_tot * EV::OPTION_NUMBERS];
        let mut option_cell_ids = vec![0u8; m_tot * EV::MAX_OPTION_CELLS];
        let mut option_packed_slots = vec![0i16; m_tot * 5];
        let mut option_build_cat = vec![0u8; m_tot];
        let mut counts = vec![0i32; n];
        let mut owner = vec![0i32; m_tot];

        let enc_res = {
            let items: Vec<(&GameState, &[ActionKey])> = recs
                .iter()
                .map(|r| (&r.state, r.opts.as_slice()))
                .collect();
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
            self.pool
                .install(|| encode_batch_packed_into(&items, cfg, data, &mut sb, Some(&mut ob)))
                .expect("exact-sized anchor buffers cannot overflow")
        };
        let pk = enc_res.pack_len.max(1);
        packed_card_ids.truncate(n * pk);
        packed_set_extras.truncate(n * pk * se);
        packed_slot_kind.truncate(n * pk);

        let mut logp_0 = Vec::with_capacity(m_tot);
        let mut deal_seed = Vec::with_capacity(n);
        let mut game_id = Vec::with_capacity(n);
        let mut seat = Vec::with_capacity(n);
        let mut turn_number = Vec::with_capacity(n);
        let mut frame_kind = Vec::with_capacity(n);
        for r in recs {
            logp_0.extend_from_slice(&r.logp_0);
            deal_seed.push(r.deal_seed);
            game_id.push(r.game_id);
            seat.push(r.seat);
            turn_number.push(r.turn_number);
            frame_kind.push(r.frame_kind);
        }

        EncodedAnchorBatch {
            num_rows: n,
            total_options: m_tot,
            pack_len: pk,
            v18_housing,
            scalars,
            context,
            packed_card_ids,
            packed_set_extras,
            packed_slot_kind,
            maps_dyn,
            maps_bid,
            option_words,
            option_cards,
            option_numbers,
            option_cell_ids,
            option_packed_slots,
            option_build_cat,
            counts,
            owner,
            logp_0,
            deal_seed,
            game_id,
            seat,
            turn_number,
            frame_kind,
        }
    }
}

/// Metadata returned by `SingleMacroRunner::next_batch_into` after zero-copy packed encoding.
#[derive(Copy, Clone, Debug)]
pub struct PackedSingleMacroMeta {
    pub kind: MacroBatchKind,
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub privileged: bool,
}

/// Interactive single-position runner for `MacroSearch v4.3` (supports Public-Info v2 & zero-copy Packed-Obs).
pub struct SingleMacroRunner {
    search: MacroSearch,
    rng: GameRng,
    pool: rayon::ThreadPool,
    v18_housing: bool,
    use_privileged_value: bool,
    max_batch_size: usize,
    pending: Option<(MacroBatchKind, MacroPhase)>,
    pending_targets: Vec<usize>,
    pending_counts: Vec<usize>,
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
        Self::new_with_knowledge(state, None, cfg, det_seed, num_threads, max_batch_size, data)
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
        if state.over {
            return Err("game is over".to_string());
        }
        let opts = engine::legal_options(state, data);
        if opts.is_empty() {
            return Err("no legal options for MacroSearch".to_string());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.clamp(1, 8))
            .build()
            .map_err(|e| format!("rayon pool init failed: {e}"))?;
        let search = MacroSearch::start_with_knowledge(state, opts, cfg, knowledge, data);
        Ok(Self {
            search,
            rng: GameRng::fast(det_seed),
            pool,
            v18_housing: cfg.v18_housing,
            use_privileged_value: cfg.use_privileged_value,
            max_batch_size: max_batch_size.max(64),
            pending: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
        })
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
            max_seats: 2,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.v18_housing,
        };
        let batch = self.pool.install(|| encode_batch(&items, enc_cfg, data));
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        Some((kind, batch))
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
            max_seats: 2,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: self.v18_housing,
        };
        let opt_arg = if need_opts { opt_bufs } else { None };
        let enc_res = self
            .pool
            .install(|| encode_batch_packed_into(&items, enc_cfg, data, state_bufs, opt_arg))
            .map_err(PpoError::BufferTooSmall)?;
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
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

    pub fn take_result_bundle(&mut self, data: &GameData) -> Option<(MacroResult, String, Vec<f32>)> {
        let res = self.search.take_result()?;
        let key_json = self.search.root_options[res.chosen_idx].to_canonical_json(data);
        Some((res, key_json, self.search.root_probs.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::ids::CardId;
    use smallvec::SmallVec;

    fn mock_pol(st: &GameState, opts: &[ActionKey], gd: &GameData) -> Vec<f32> {
        let b = encode_batch(
            &[(st, opts)],
            EncodeConfig {
                max_seats: 2,
                privileged: false,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
            },
            gd,
        );
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &x in &b.scalars {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        for &x in &b.sets {
            h ^= x as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        let mut logits = Vec::with_capacity(opts.len());
        for i in 0..opts.len() {
            let mut oh = h ^ (i as u64);
            for j in 0..3 {
                oh ^= b.option_words[i * 3 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            for j in 0..5 {
                oh ^= b.option_cards[i * 5 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            logits.push((((oh & 0xFFFF) as f32) / 65536.0) - 0.5);
        }
        logits
    }

    fn mock_val_adversarial_priv(st: &GameState, use_priv: bool, gd: &GameData) -> f32 {
        let empty: [ActionKey; 0] = [];
        let enc = encode_batch(
            &[(st, &empty[..])],
            EncodeConfig {
                max_seats: 2,
                privileged: use_priv,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
            },
            gd,
        );
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        for &x in &enc.scalars {
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.to_bits() as u64);
        }
        if use_priv {
            for &x in &enc.priv_sets {
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x as u64);
            }
            for &x in &enc.priv_positions {
                h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (x.to_bits() as u64);
            }
            for &x in &enc.priv_scalars {
                h = h.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (x.to_bits() as u64);
            }
        }
        (((h >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0
    }

    fn scramble_all_6_hidden_zones(base: &GameState, actor: u8) -> GameState {
        let mut s = base.clone();
        let opp = 1 - (actor as usize);
        let mut r = GameRng::fast(0xDEAD_BEEF_CAFE_BABEu64 ^ (actor as u64));
        s.rng = GameRng::fast(0x1111_2222_3333_4444);

        let mut pool = s.deck.clone();
        let mut pub_rem = s.players[opp].public_hand.clone();
        let mut kept = Vec::new();
        let mut hcnt = 0usize;
        for &c in &s.players[opp].hand {
            if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                pub_rem.remove(i);
                kept.push(c);
            } else {
                pool.push(c);
                hcnt += 1;
            }
        }
        let tcnt = s.players[opp].tucked.len();
        pool.extend_from_slice(&s.players[opp].tucked);
        let pshapes: Vec<(CardId, usize)> = s.players[opp]
            .marine_pouches
            .iter()
            .map(|(k, v)| (*k, v.len()))
            .collect();
        for (_, v) in &s.players[opp].marine_pouches {
            pool.extend_from_slice(v);
        }
        let display_hidden = matches!(
            s.stack.last(),
            Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
        );
        let mut dslots = Vec::new();
        if display_hidden {
            for (i, slot) in s.display.iter().enumerate() {
                if let Some(c) = *slot {
                    pool.push(c);
                    dslots.push(i);
                }
            }
        }
        r.shuffle(&mut pool);
        let mut pos = 0;
        kept.extend_from_slice(&pool[pos..pos + hcnt]);
        pos += hcnt;
        s.players[opp].hand = kept;
        s.players[opp].tucked = pool[pos..pos + tcnt].to_vec();
        pos += tcnt;
        s.players[opp].marine_pouches.clear();
        for (k, len) in pshapes.into_iter().rev() {
            let mut v = SmallVec::new();
            v.extend_from_slice(&pool[pos..pos + len]);
            pos += len;
            s.players[opp].marine_pouches.push((k, v));
        }
        if display_hidden {
            for i in dslots {
                s.display[i] = Some(pool[pos]);
                pos += 1;
            }
        }
        s.deck = pool[pos..].to_vec();

        let mut fpool = s.final_deck.clone();
        let fdcnt = s.final_discard.len();
        fpool.extend_from_slice(&s.final_discard);
        let ofcnt = s.players[opp].final_cards.len();
        fpool.extend_from_slice(&s.players[opp].final_cards);
        r.shuffle(&mut fpool);
        s.players[opp].final_cards = SmallVec::from_slice(&fpool[..ofcnt]);
        s.final_discard = fpool[ofcnt..ofcnt + fdcnt].to_vec();
        s.final_deck = fpool[ofcnt + fdcnt..].to_vec();

        if let Some(ref mut ad) = s.action_draft {
            let mut dp: Vec<_> = ad.packets[opp]
                .iter()
                .chain(ad.kept[opp].iter())
                .chain(ad.pool.iter())
                .copied()
                .collect();
            r.shuffle(&mut dp);
            let pl = ad.packets[opp].len();
            let kl = ad.kept[opp].len();
            ad.packets[opp] = SmallVec::from_slice(&dp[..pl]);
            ad.kept[opp] = SmallVec::from_slice(&dp[pl..pl + kl]);
            ad.pool = SmallVec::from_slice(&dp[pl + kl..]);
        }
        s
    }

    fn run_macro_mock_cfg(
        state: &GameState,
        cfg: MacroConfig,
        pk: Option<&PublicKnowledgeTracker>,
        gd: &GameData,
    ) -> MacroResult {
        let opts = engine::legal_options(state, gd);
        let use_priv = cfg.use_privileged_value;
        let mut rng = GameRng::fast(555_555);
        let mut ms = MacroSearch::start_with_knowledge(state, opts, cfg, pk, gd);
        while !ms.is_done() {
            match ms.pending_kind().unwrap() {
                MacroBatchKind::PolicyOnly => match ms.phase {
                    MacroPhase::NeedRootPolicy => {
                        let l = mock_pol(&ms.true_state, &ms.root_options, gd);
                        ms.apply_root_policy(&l, &mut rng, gd);
                    }
                    MacroPhase::NeedMacroSubPolicy => {
                        let todo: Vec<(usize, Vec<f32>)> = ms
                            .sub_probes
                            .iter()
                            .enumerate()
                            .filter(|(_, p)| !p.done)
                            .map(|(pi, p)| (pi, mock_pol(&p.mid_state, &p.mid_opts, gd)))
                            .collect();
                        for (pi, l) in todo {
                            ms.apply_macro_sub_policy(pi, &l);
                        }
                        ms.after_batch_update(&mut rng, gd);
                    }
                    MacroPhase::RolloutPolicy => {
                        let todo: Vec<(usize, Vec<f32>)> = ms
                            .branches
                            .iter()
                            .enumerate()
                            .filter(|(_, b)| !b.rollout_done && b.pending_anchor == 0)
                            .map(|(bi, b)| (bi, mock_pol(&b.state, &b.opts, gd)))
                            .collect();
                        for (bi, l) in todo {
                            ms.apply_rollout_policy(bi, &l, gd);
                        }
                        ms.after_batch_update(&mut rng, gd);
                    }
                    _ => unreachable!(),
                },
                MacroBatchKind::ValueOnly => {
                    let todo: Vec<(usize, f32)> = ms
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.pending_anchor > 0
                                || (b.rollout_done && b.score.is_none() && !b.is_terminal)
                        })
                        .map(|(bi, b)| (bi, mock_val_adversarial_priv(&b.state, use_priv, gd)))
                        .collect();
                    for (bi, v) in todo {
                        ms.apply_leaf_value(bi, v, gd);
                    }
                    ms.after_batch_update(&mut rng, gd);
                }
                MacroBatchKind::PolicyAndValue => unreachable!(),
            }
        }
        ms.take_result().unwrap()
    }

    fn base_test_cfg(
        use_priv: bool,
        terminal_anchor_mode: u8,
        use_public_info_v2: bool,
    ) -> MacroConfig {
        MacroConfig {
            num_worlds: 4,
            horizon_turns: 6,
            max_rollout_steps: 32,
            max_cands: 4,
            opening_worlds: 4,
            opening_horizon_turns: 6,
            opening_max_cands: 4,
            endgame_vp_thresh: -18,
            endgame_worlds: 4,
            endgame_horizon_turns: 6,
            skip_p1_thresh: 1.0,
            endgame_skip_p1_thresh: 1.0,
            min_cand_prob: 0.0,
            frame_scope: 3,
            prior_weight: 0.01,
            use_privileged_value: use_priv,
            endgame_proj_blend: 0.3,
            halving_first_worlds: 0,
            rollout_temp: 0.25,
            v18_housing: true,
            term_mgn_w: 0.25,
            belief_final_beta: 0.7,
            expand_turn_macros: 4,
            opp_reply_cands: 3,
            opp_reply_p_thresh: 0.99,
            opp_minimax_w: 0.70,
            traj_val_turn: 2,
            traj_val_weight: 0.25,
            me_next_cands: 2,
            me_next_p_thresh: 0.99,
            me_max_w: 0.75,
            verify_extra_worlds: 4,
            verify_margin: 0.07,
            verify_top_k: 3,
            opp_sub_fork: true,
            me_sub_fork: true,
            traj_val_turn2: 4,
            traj_val_weight2: 0.30,
            verify_t_thresh: 50.0, // force paired-CRN t-test verification in unit test!
            verify_stage3_worlds: 4,
            verify_stage3_t_thresh: 50.0, // force Stage-3 championship tiebreaker in unit test!
            turn_skip_p1_thresh: 1.0,
            terminal_anchor_mode,
            use_public_info_v2,
            ..MacroConfig::default()
        }
    }

    fn run_macro_mock_v4(state: &GameState, use_priv: bool, gd: &GameData) -> MacroResult {
        run_macro_mock_cfg(state, base_test_cfg(use_priv, 0, false), None, gd)
    }

    /// Mandatory Iron Law #5 Zero-Leak Test for MacroSearch v4 (all Gen-4 features active:
    /// opp_sub_fork, me_sub_fork, dual TD trajectory anchors, paired-CRN t-test finals verification,
    /// B=4 Compound Turn-Macro, belief final cards, and adversarial priv_* bit-hashing)
    /// across ALL 6 hidden zones x 4 game phases!
    #[test]
    fn macro_search_v4_zero_leak_all_6_zones_across_4_phases() {
        let gd = game_data();
        let mut st = engine::new_game(314, gd, true);

        let check = |state: &GameState, label: &str| {
            let actor = engine::to_move(state);
            let scrambled = scramble_all_6_hidden_zones(state, actor);
            for use_priv in [false, true] {
                let r1 = run_macro_mock_v4(state, use_priv, gd);
                let r2 = run_macro_mock_v4(&scrambled, use_priv, gd);
                assert!(r1.searched, "{label}: expected search to run");
                assert!(r1.verified, "{label}: expected paired-CRN t-test verify to fire");
                assert_eq!(
                    r1.chosen_idx, r2.chosen_idx,
                    "{label} (priv={use_priv}) chosen_idx leaked!"
                );
                assert_eq!(
                    r1.cands, r2.cands,
                    "{label} (priv={use_priv}) cands leaked!"
                );
                let max_diff = r1
                    .cand_scores
                    .iter()
                    .zip(&r2.cand_scores)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    max_diff, 0.0,
                    "{label} (priv={use_priv}) cand_scores leaked! diff={max_diff}"
                );
            }
        };

        check(&st, "action_draft");
        for _ in 0..6 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        check(&st, "setup_keep");
        for _ in 0..2 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let p1_pub = st.players[1].hand[0];
        st.players[1].public_hand.push(p1_pub);
        let t1 = st.deck.pop().unwrap();
        st.players[1].tucked.push(t1);
        let pa = st.deck.pop().unwrap();
        let pb = st.deck.pop().unwrap();
        st.players[1].add_pouch_cards(gd.special.c401, &[pa, pb]);
        let fd = st.final_deck.pop().unwrap();
        st.final_discard.push(fd);
        st.players[0].turns_taken = 12;
        st.players[1].turns_taken = 12;
        st.final_card_discarded = true;
        check(&st, "midgame_v4");

        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        assert!(is_endgame(&st, -18));
        check(&st, "endgame_v4");
    }

    /// Mandatory Iron Law #5 Zero-Leak Test for MacroSearch v4.2 (`use_public_info_v2=true`,
    /// `terminal_anchor_mode=1`, root `public_hand` ghost-card corruption, pouches, final discards)
    /// across ALL 6+1 hidden zones x 4 game phases!
    #[test]
    fn macro_search_v42_zero_leak_public_info_v2() {
        let gd = game_data();
        let mut st = engine::new_game(315, gd, true);
        let mut pks = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];

        let check = |state: &GameState, pks_ref: &[PublicKnowledgeTracker; 2], label: &str| {
            let actor = engine::to_move(state);
            let opp = 1 - (actor as usize);
            let mut scrambled = scramble_all_6_hidden_zones(state, actor);
            // Adversarially inject a ghost card into scrambled `public_hand`!
            if let Some(&dk) = scrambled.deck.first() {
                scrambled.players[opp].public_hand.push(dk);
            }
            let pk = &pks_ref[actor as usize];
            for use_priv in [false, true] {
                for mode in [1u8, 2u8] {
                    let cfg = base_test_cfg(use_priv, mode, true);
                    let r1 = run_macro_mock_cfg(state, cfg, Some(pk), gd);
                    let r2 = run_macro_mock_cfg(&scrambled, cfg, Some(pk), gd);
                    assert!(r1.searched, "{label}: expected search to run");
                    assert_eq!(
                        r1.chosen_idx, r2.chosen_idx,
                        "{label} (priv={use_priv}, mode={mode}) chosen_idx leaked!"
                    );
                    assert_eq!(
                        r1.cands, r2.cands,
                        "{label} (priv={use_priv}, mode={mode}) cands leaked!"
                    );
                    let max_diff = r1
                        .cand_scores
                        .iter()
                        .zip(&r2.cand_scores)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert_eq!(
                        max_diff, 0.0,
                        "{label} (priv={use_priv}, mode={mode}) cand_scores leaked! diff={max_diff}"
                    );
                }
            }
        };

        check(&st, &pks, "v42_action_draft_r1");
        for _ in 0..6 {
            let o = engine::legal_options(&st, gd);
            let evs = public_events::capture_public_events(|| {
                engine::step_trusted(&mut st, &o[0], gd);
            });
            pks[0].observe_all(&evs);
            pks[1].observe_all(&evs);
        }
        check(&st, &pks, "v42_setup_keep");
        for _ in 0..2 {
            let o = engine::legal_options(&st, gd);
            let evs = public_events::capture_public_events(|| {
                engine::step_trusted(&mut st, &o[0], gd);
            });
            pks[0].observe_all(&evs);
            pks[1].observe_all(&evs);
        }
        // Populate public_hand, pouch, tucked, and final discards tracked via PublicEvent
        let taken = st.deck.pop().unwrap();
        let evs = public_events::capture_public_events(|| {
            arknova_core::effects::to_hand(&mut st, 1, taken, true);
        });
        pks[0].observe_all(&evs);
        pks[1].observe_all(&evs);
        let t1 = st.players[1].hand.pop().unwrap();
        st.players[1].tucked.push(t1);
        pks[0].observe(&public_events::PublicEvent::PouchTuck {
            player: 1,
            source: None,
            count: 1,
        });
        let f_bot = st.players[0].final_cards.pop().unwrap();
        st.final_deck.insert(0, f_bot);
        pks[0].observe(&public_events::PublicEvent::FinalDiscardToBottom {
            player: 0,
            card: f_bot,
            final_deck_len_after: st.final_deck.len(),
        });
        st.players[0].turns_taken = 12;
        st.players[1].turns_taken = 12;
        st.final_card_discarded = true;
        check(&st, &pks, "v42_midgame");

        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        assert!(is_endgame(&st, -18));
        check(&st, &pks, "v42_endgame");
    }

    #[test]
    fn terminal_anchor_mode_0_1_2_behavior() {
        let gd = game_data();
        let mut st = engine::new_game(404, gd, false);
        for _ in 0..8 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        // Trigger endgame state (`appeal=78, cons=10 -> VP > -18`)
        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        assert!(is_endgame(&st, -22));

        let opts = engine::legal_options(&st, gd);
        let logits = vec![0.0f32; opts.len()];

        // Mode 0 (legacy) vs Mode 1 (skip_anchor_when_over) vs Mode 2 (endgame_no_anchor):
        for mode in [0u8, 1u8, 2u8] {
            let cfg = MacroConfig {
                num_worlds: 1,
                endgame_worlds: 1,
                endgame_vp_thresh: -22,
                endgame_horizon_turns: 99,
                endgame_skip_p1_thresh: 1.0,
                skip_p1_thresh: 1.0,
                min_cand_prob: 0.0,
                frame_scope: 3,
                traj_val_turn: 8,
                traj_val_weight: 0.45,
                term_mgn_w: 0.15,
                terminal_anchor_mode: mode,
                ..MacroConfig::default()
            };
            let mut rng = GameRng::fast(999);
            let mut ms = MacroSearch::start(&st, opts.clone(), cfg);
            ms.apply_root_policy(&logits, &mut rng, gd);
            if mode == 2 {
                assert_eq!(
                    ms.anchor1_turns, 0,
                    "mode=2 must disable anchor1 in endgame!"
                );
                assert_eq!(
                    ms.anchor2_turns, 0,
                    "mode=2 must disable anchor2 in endgame!"
                );
            } else {
                assert!(
                    ms.anchor1_turns > 0,
                    "mode={mode} should keep anchor1 active for non-terminal endgame leaves!"
                );
            }

            // Force branch 0 into an exact terminal state with a synthetic anchor1 = -0.80
            let br = &mut ms.branches[0];
            br.state.over = true;
            br.state.scores = Some([25, 5]); // seat 0 clearly wins!
            br.anchor1 = Some(-0.80);
            br.rollout_done = false;
            br.is_terminal = false;
            br.score = None;
            let expected_tv = terminal_value_weighted(&br.state, ms.actor, cfg.term_mgn_w);
            ms.advance_branch_in_place(0, gd);
            let got = ms.branches[0].score.expect("terminal branch must have score");
            if mode == 0 {
                let blended = 0.55 * expected_tv + 0.45 * (-0.80);
                assert!(
                    (got - blended).abs() < 1e-5,
                    "mode=0 legacy should blend anchor into terminal: got={got} expected={blended}"
                );
            } else {
                assert!(
                    (got - expected_tv).abs() < 1e-5,
                    "mode={mode} MUST NOT blend anchor into exact terminal: got={got} expected_tv={expected_tv}"
                );
            }
        }
    }

    #[test]
    fn packed_next_batch_into_matches_unpacked() {
        let gd = game_data();
        let games = vec![(20261350u64, 0u8), (20261350u64, 1u8)];
        let maps = vec![MapId::Map0, MapId::Plan1a];
        let spec_a = UnifiedAgentSpec::Macro(MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 12,
            max_cands: 3,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 3,
            endgame_worlds: 2,
            endgame_horizon_turns: 4,
            skip_p1_thresh: 0.90,
            frame_scope: 1,
            use_privileged_value: true,
            v18_housing: true,
            terminal_anchor_mode: 1,
            use_public_info_v2: true,
            ..MacroConfig::default()
        });
        let spec_b = UnifiedAgentSpec::Greedy { v18_housing: true };

        let mut r_unpacked =
            MacroH2HRunner::new(&games, &maps, spec_a, spec_b, 7777, 2, 128, false, gd);
        let mut r_packed =
            MacroH2HRunner::new(&games, &maps, spec_a, spec_b, 7777, 2, 128, false, gd);

        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let b_cap = 128usize;
        let mut opt_cap = 2usize; // Intentionally tiny to test BufferTooSmall idempotent retry!
        let mut scalars = vec![0.0f32; b_cap * enc_cfg.total_scalars()];
        let mut context = vec![0i16; b_cap * 2];
        let mut packed_card_ids = vec![0i16; b_cap * enc_cfg.n_set_slots()];
        let mut packed_set_extras =
            vec![0.0f32; b_cap * enc_cfg.n_set_slots() * enc_cfg.set_extra_stride()];
        let mut packed_slot_kind = vec![0u8; b_cap * enc_cfg.n_set_slots()];
        let mut maps_dyn =
            vec![0u8; b_cap * 2 * arknova_encode::N_CELLS * enc_cfg.cell_feature_stride()];
        let mut maps_bid = vec![0i16; b_cap * 2];
        let mut priv_sets = vec![0i16; b_cap * 38];
        let mut priv_positions = vec![0.0f32; b_cap * 38];
        let mut priv_scalars = vec![0.0f32; b_cap * 21];

        let mut option_words = vec![0i16; opt_cap * 3];
        let mut option_cards = vec![0i16; opt_cap * 5];
        let mut option_numbers = vec![0.0f32; opt_cap * 15];
        let mut option_cell_ids = vec![0u8; opt_cap * 5];
        let mut option_packed_slots = vec![0i16; opt_cap * 5];
        let mut option_build_cat = vec![0u8; opt_cap];
        let mut counts = vec![0i32; b_cap];
        let mut owner = vec![0i32; opt_cap];

        let mut saw_overflow_retry = false;
        let mut batches = 0usize;
        while batches < 40 {
            let u = r_unpacked.next_batch(gd);
            let peek = r_packed.peek_next_batch();
            assert_eq!(u.is_some(), peek.is_some());
            let Some((u_mid, u_kind, u_batch)) = u else {
                break;
            };
            let (p_mid, p_kind, p_priv) = peek.unwrap();
            assert_eq!(u_mid, p_mid);
            assert_eq!(u_kind, p_kind);

            let meta = loop {
                let mut sb = PackedStateBuffers {
                    scalars: &mut scalars,
                    context: &mut context,
                    packed_card_ids: &mut packed_card_ids,
                    packed_set_extras: &mut packed_set_extras,
                    packed_slot_kind: &mut packed_slot_kind,
                    maps_dyn: &mut maps_dyn,
                    maps_bid: &mut maps_bid,
                    priv_sets: if p_priv { Some(&mut priv_sets) } else { None },
                    priv_positions: if p_priv {
                        Some(&mut priv_positions)
                    } else {
                        None
                    },
                    priv_scalars: if p_priv {
                        Some(&mut priv_scalars)
                    } else {
                        None
                    },
                };
                let res = if p_kind != MacroBatchKind::ValueOnly {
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
                    r_packed.next_batch_into(&mut sb, Some(&mut ob), gd)
                } else {
                    r_packed.next_batch_into(&mut sb, None, gd)
                };
                match res {
                    Ok(Some(m)) => break m,
                    Err(PpoError::BufferTooSmall(_)) => {
                        saw_overflow_retry = true;
                        opt_cap *= 4;
                        option_words.resize(opt_cap * 3, 0);
                        option_cards.resize(opt_cap * 5, 0);
                        option_numbers.resize(opt_cap * 15, 0.0);
                        option_cell_ids.resize(opt_cap * 5, 0);
                        option_packed_slots.resize(opt_cap * 5, 0);
                        option_build_cat.resize(opt_cap, 0);
                        owner.resize(opt_cap, 0);
                    }
                    other => panic!("unexpected next_batch_into result: {other:?}"),
                }
            };

            assert_eq!(meta.batch_size, u_batch.batch_size);
            assert_eq!(meta.total_options, u_batch.total_options);
            assert_eq!(meta.pack_len, u_batch.pack_len);
            let n_sc = enc_cfg.total_scalars();
            assert_eq!(
                &scalars[..meta.batch_size * n_sc],
                u_batch.scalars.as_slice()
            );
            assert_eq!(&context[..meta.batch_size * 2], u_batch.context.as_slice());
            if meta.kind != MacroBatchKind::ValueOnly {
                assert_eq!(&counts[..meta.batch_size], u_batch.counts.as_slice());
                assert_eq!(
                    &option_words[..meta.total_options * 3],
                    u_batch.option_words.as_slice()
                );
            }

            // Deterministic eval response identical for both runners
            let logits: Vec<f32> = (0..meta.total_options)
                .map(|i| (((i * 37 + batches * 13) % 97) as f32) * 0.01)
                .collect();
            let values: Vec<f32> = (0..meta.batch_size)
                .map(|i| (((i * 19 + batches * 7) % 53) as f32) * 0.02 - 0.5)
                .collect();
            r_unpacked.submit_evals(&logits, &values, gd);
            r_packed.submit_evals(&logits, &values, gd);
            batches += 1;
        }
        assert!(
            saw_overflow_retry,
            "expected initial opt_cap=2 to trigger idempotent BufferTooSmall retry!"
        );
        assert!(batches >= 10);
    }

    fn run_macro_mock_state(
        state: &GameState,
        cfg: MacroConfig,
        pk: Option<&PublicKnowledgeTracker>,
        gd: &GameData,
    ) -> MacroSearch {
        let opts = engine::legal_options(state, gd);
        let use_priv = cfg.use_privileged_value;
        let mut rng = GameRng::fast(555_555);
        let mut ms = MacroSearch::start_with_knowledge(state, opts, cfg, pk, gd);
        while !ms.is_done() {
            match ms.pending_kind().unwrap() {
                MacroBatchKind::PolicyOnly => match ms.phase {
                    MacroPhase::NeedRootPolicy => {
                        let l = mock_pol(&ms.true_state, &ms.root_options, gd);
                        ms.apply_root_policy(&l, &mut rng, gd);
                    }
                    MacroPhase::NeedMacroSubPolicy => {
                        let todo: Vec<(usize, Vec<f32>)> = ms
                            .sub_probes
                            .iter()
                            .enumerate()
                            .filter(|(_, p)| !p.done)
                            .map(|(pi, p)| (pi, mock_pol(&p.mid_state, &p.mid_opts, gd)))
                            .collect();
                        for (pi, l) in todo {
                            ms.apply_macro_sub_policy(pi, &l);
                        }
                        ms.after_batch_update(&mut rng, gd);
                    }
                    MacroPhase::RolloutPolicy => {
                        let todo: Vec<(usize, Vec<f32>)> = ms
                            .branches
                            .iter()
                            .enumerate()
                            .filter(|(_, b)| !b.rollout_done && b.pending_anchor == 0)
                            .map(|(bi, b)| (bi, mock_pol(&b.state, &b.opts, gd)))
                            .collect();
                        for (bi, l) in todo {
                            ms.apply_rollout_policy(bi, &l, gd);
                        }
                        ms.after_batch_update(&mut rng, gd);
                    }
                    _ => unreachable!(),
                },
                MacroBatchKind::ValueOnly => {
                    let todo: Vec<(usize, f32)> = ms
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.pending_anchor > 0
                                || (b.rollout_done && b.score.is_none() && !b.is_terminal)
                        })
                        .map(|(bi, b)| (bi, mock_val_adversarial_priv(&b.state, use_priv, gd)))
                        .collect();
                    for (bi, v) in todo {
                        ms.apply_leaf_value(bi, v, gd);
                    }
                    ms.after_batch_update(&mut rng, gd);
                }
                MacroBatchKind::PolicyAndValue => unreachable!(),
            }
        }
        ms
    }

    #[test]
    fn tier1_defaults_off_exact_v42_parity() {
        let def = MacroConfig::default();
        assert_eq!(def.soft_term_anchor_turns, 0);
        assert!(!def.dynamic_score_center);
        assert!((def.score_center_scale - 20.0).abs() < 1e-6);
        assert!(!def.top_two_racing);
        assert_eq!(def.race_batch_worlds, 8);
        assert!((def.race_t_stop - 2.4).abs() < 1e-6);
        assert_eq!(def.race_max_worlds, 128);
        assert_eq!(def.opp_pikl_eta, 0.0);

        let gd = game_data();
        let mut st = engine::new_game(707, gd, false);
        for _ in 0..10 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let cfg_a = base_test_cfg(true, 0, false);
        let cfg_b = MacroConfig {
            soft_term_anchor_turns: 0,
            dynamic_score_center: false,
            score_center_scale: 20.0,
            top_two_racing: false,
            opp_pikl_eta: 0.0,
            ..cfg_a
        };
        let r_a = run_macro_mock_cfg(&st, cfg_a, None, gd);
        let r_b = run_macro_mock_cfg(&st, cfg_b, None, gd);
        assert_eq!(r_a.chosen_idx, r_b.chosen_idx);
        assert_eq!(r_a.cand_scores, r_b.cand_scores);
        assert_eq!(r_a.terminal_leaves, r_b.terminal_leaves);
        assert_eq!(r_a.total_leaves, r_b.total_leaves);
        assert_eq!(r_a.rollout_steps_sum, r_b.rollout_steps_sum);
    }

    #[test]
    fn t14_pikl_soft_min_monotonicity_and_zero_prior_safety() {
        let replies = [(0.65f32, 0.35f32), (0.25f32, -0.10f32), (0.10f32, -0.60f32)];
        let exp_pi = 0.65 * 0.35 + 0.25 * (-0.10) + 0.10 * (-0.60);
        let min_q = -0.60f32;

        // eta -> 0+ equals E_pi[Q]
        let v0 = pikl_soft_min_opp(&replies, 0.0);
        let v_tiny = pikl_soft_min_opp(&replies, 1e-6);
        assert!((v0 - exp_pi).abs() < 1e-5, "v0={v0} exp_pi={exp_pi}");
        assert!((v_tiny - exp_pi).abs() < 1e-5, "v_tiny={v_tiny} exp_pi={exp_pi}");

        // Monotonically non-increasing across eta
        let etas = [0.0f32, 0.5, 2.0, 6.0, 20.0, 200.0];
        let mut prev = f32::INFINITY;
        for &eta in &etas {
            let v = pikl_soft_min_opp(&replies, eta);
            assert!(v.is_finite(), "non-finite piKL output at eta={eta}");
            assert!(
                v <= prev + 1e-6,
                "piKL must be monotonically non-increasing: eta={eta} v={v} prev={prev}"
            );
            prev = v;
        }
        // eta -> +inf equals min_r Q
        let v_inf = pikl_soft_min_opp(&replies, 1e4);
        assert!((v_inf - min_q).abs() < 1e-5, "v_inf={v_inf} min_q={min_q}");

        // Zero-prior safety (single zero prior and ALL zero priors + degenerate eta)
        let with_zero = [(0.0f32, -0.90f32), (1.0f32, 0.20f32)];
        let vz = pikl_soft_min_opp(&with_zero, 6.0);
        assert!(vz.is_finite() && (vz - 0.20).abs() < 1e-4, "vz={vz}");

        let all_zero = [(0.0f32, -0.40f32), (0.0f32, 0.30f32)];
        let vaz = pikl_soft_min_opp(&all_zero, 6.0);
        assert!(
            vaz.is_finite() && (-0.40 - 1e-5..=0.30 + 1e-5).contains(&vaz),
            "vaz={vaz}"
        );
        assert!(pikl_soft_min_opp(&all_zero, 0.0).is_finite());
        assert!(pikl_soft_min_opp(&replies, f32::NAN).is_finite());
        assert!(pikl_soft_min_opp(&replies, f32::INFINITY).is_finite());

        // End-to-end MacroSearch smoke with opp_pikl_eta = 6.0
        let gd = game_data();
        let mut st = engine::new_game(808, gd, false);
        for _ in 0..10 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let cfg = MacroConfig {
            opp_pikl_eta: 6.0,
            ..base_test_cfg(true, 0, false)
        };
        let res = run_macro_mock_cfg(&st, cfg, None, gd);
        assert!(res.searched);
        assert!(res.cand_scores.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn t12_soft_rao_blackwell_and_dynamic_score_center_symmetry() {
        let gd = game_data();
        let mut st0 = engine::new_game(909, gd, false);
        while !matches!(st0.stack.last(), Some(Frame::Turn { .. })) {
            let o = engine::legal_options(&st0, gd);
            engine::step_trusted(&mut st0, &o[0], gd);
        }
        let a0 = engine::to_move(&st0);
        let o0 = 1 - a0;
        // Root with +28 VP lead for active seat `a0` (`appeal=80, cons=12` vs `appeal=52, cons=12`)
        st0.players[a0 as usize].appeal = 80;
        st0.players[a0 as usize].conservation = 12;
        st0.players[o0 as usize].appeal = 52;
        st0.players[o0 as usize].conservation = 12;
        st0.end_by = None;

        // 1) Seat-relabeling mirror (swap players 0<->1 AND flip active seat): MUST be invariant (+tv0)
        let mut st_relabel = st0.clone();
        st_relabel.players.swap(0, 1);
        if let Some(Frame::Turn { player }) = st_relabel.stack.last_mut() {
            *player = o0;
        }
        // 2) Zero-sum opponent perspective (same board, flip active seat ONLY): MUST negate (-tv0)
        let mut st_opp = st0.clone();
        if let Some(Frame::Turn { player }) = st_opp.stack.last_mut() {
            *player = o0;
        }
        assert_eq!(engine::to_move(&st_relabel), o0);
        assert_eq!(engine::to_move(&st_opp), o0);

        let cfg = MacroConfig {
            num_worlds: 1,
            endgame_worlds: 1,
            horizon_turns: 16,
            opening_horizon_turns: 16,
            endgame_horizon_turns: 99,
            traj_val_turn: 8,
            traj_val_weight: 0.45,
            term_mgn_w: 0.15,
            soft_term_anchor_turns: 2,
            dynamic_score_center: true,
            score_center_scale: 20.0,
            skip_p1_thresh: 1.0,
            endgame_skip_p1_thresh: 1.0,
            min_cand_prob: 0.0,
            frame_scope: 3,
            ..MacroConfig::default()
        };
        let opts0 = engine::legal_options(&st0, gd);
        let opts_rel = engine::legal_options(&st_relabel, gd);
        let opts_opp = engine::legal_options(&st_opp, gd);
        let mut rng = GameRng::fast(1234);
        let mut ms0 = MacroSearch::start(&st0, opts0.clone(), cfg);
        let mut ms_rel = MacroSearch::start(&st_relabel, opts_rel.clone(), cfg);
        let mut ms_opp = MacroSearch::start(&st_opp, opts_opp.clone(), cfg);
        ms0.apply_root_policy(&vec![0.0f32; opts0.len()], &mut rng, gd);
        ms_rel.apply_root_policy(&vec![0.0f32; opts_rel.len()], &mut rng, gd);
        ms_opp.apply_root_policy(&vec![0.0f32; opts_opp.len()], &mut rng, gd);
        assert!(
            (ms0.root_vp_lead - ms_rel.root_vp_lead).abs() < 1e-6,
            "seat relabeling must preserve root_vp_lead: {} vs {}",
            ms0.root_vp_lead,
            ms_rel.root_vp_lead
        );
        assert!(
            (ms0.root_vp_lead + ms_opp.root_vp_lead).abs() < 1e-6,
            "opponent perspective must negate root_vp_lead: {} vs {}",
            ms0.root_vp_lead,
            ms_opp.root_vp_lead
        );

        // Terminal leaf: active seat `a0` wins by +35 VP (`appeal=87` vs `52`, centered around +28 -> +7)
        let mut leaf0 = st0.clone();
        leaf0.over = true;
        leaf0.players[a0 as usize].appeal = 87;
        leaf0.players[o0 as usize].appeal = 52;
        let mut sc = [0i32; 2];
        sc[a0 as usize] = 35;
        sc[o0 as usize] = 0;
        leaf0.scores = Some(sc);

        let mut leaf_rel = leaf0.clone();
        leaf_rel.players.swap(0, 1);
        leaf_rel.scores = Some([sc[1], sc[0]]);

        let tv0 = ms0.eval_terminal_value(&leaf0);
        let tv_rel = ms_rel.eval_terminal_value(&leaf_rel);
        let tv_opp = ms_opp.eval_terminal_value(&leaf0);
        assert!(
            (tv0 - tv_rel).abs() < 1e-6,
            "Dynamic Score Center must be seat-relabel invariant: tv0={tv0} tv_rel={tv_rel}"
        );
        assert!(
            (tv0 + tv_opp).abs() < 1e-6,
            "Dynamic Score Center must be strictly zero-sum antisymmetric: tv0={tv0} tv_opp={tv_opp}"
        );

        // Verify Dynamic Score Center keeps high gradient in blowouts (+35 vs +25 around +28)
        let mut leaf_smaller = leaf0.clone();
        leaf_smaller.players[a0 as usize].appeal = 77; // +25 VP (below +28 center!)
        let tv_smaller = ms0.eval_terminal_value(&leaf_smaller);
        assert!(
            tv0 > tv_smaller + 0.05,
            "Dynamic Score Center must strongly distinguish +35 vs +25 around +28 lead: {tv0} vs {tv_smaller}"
        );

        // Soft-Rao-Blackwell horizon ramp check: post=0 -> exact tv; post=1 -> 0.5*w; post>=2 -> full w
        let anc = -0.60f32;
        let a1_t = ms0.anchor1_turns;
        assert!(a1_t > 0, "expected active anchor1_turns > 0");
        let v_post0 = ms0.blend_terminal_with_anchors(tv0, a1_t, Some(anc), None);
        let v_post1 = ms0.blend_terminal_with_anchors(tv0, a1_t + 1, Some(anc), None);
        let v_post2 = ms0.blend_terminal_with_anchors(tv0, a1_t + 2, Some(anc), None);
        assert!((v_post0 - tv0).abs() < 1e-6, "post=0 must be exact tv: {v_post0} vs {tv0}");
        let exp1 = (1.0 - 0.225) * tv0 + 0.225 * anc;
        let exp2 = (1.0 - 0.45) * tv0 + 0.45 * anc;
        assert!((v_post1 - exp1).abs() < 1e-5, "post=1 mismatch: {v_post1} vs {exp1}");
        assert!((v_post2 - exp2).abs() < 1e-5, "post=2 mismatch: {v_post2} vs {exp2}");

        // Zero-sum antisymmetry holds through blend_terminal_with_anchors too!
        let v_post1_opp =
            ms_opp.blend_terminal_with_anchors(tv_opp, ms_opp.anchor1_turns + 1, Some(-anc), None);
        assert!(
            (v_post1 + v_post1_opp).abs() < 1e-6,
            "Soft-Rao-Blackwell blend must be seat-antisymmetric: {v_post1} vs {v_post1_opp}"
        );

        // When root already has `end_by.is_some()`, soft_term_anchor_turns forces exact `tv` (w=0.0)!
        let mut st_end = st0.clone();
        st_end.end_by = Some(a0);
        let mut ms_end = MacroSearch::start(&st_end, opts0.clone(), cfg);
        ms_end.apply_root_policy(&vec![0.0f32; opts0.len()], &mut rng, gd);
        let v_end =
            ms_end.blend_terminal_with_anchors(tv0, ms_end.anchor1_turns + 10, Some(anc), None);
        assert!(
            (v_end - tv0).abs() < 1e-6,
            "root.end_by.is_some() MUST force exact tv (w=0.0): {v_end} vs {tv0}"
        );
    }

    #[test]
    fn t13_top_two_racing_crn_pairing_and_finite_termination() {
        let gd = game_data();
        let mut st = engine::new_game(1010, gd, false);
        while !matches!(st.stack.last(), Some(Frame::Turn { .. })) {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }

        // Case 1: High `race_t_stop=50.0` forces multi-round racing cleanly up to `race_max_worlds=12`
        let cfg_race = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            opening_horizon_turns: 4,
            max_rollout_steps: 24,
            max_cands: 4,
            opening_max_cands: 4,
            skip_p1_thresh: 1.0,
            endgame_skip_p1_thresh: 1.0,
            min_cand_prob: 0.0,
            frame_scope: 3,
            verify_top_k: 3,
            top_two_racing: true,
            race_batch_worlds: 4,
            race_t_stop: 50.0,
            race_max_worlds: 12,
            ..MacroConfig::default()
        };
        let mut ms = run_macro_mock_state(&st, cfg_race, None, gd);
        assert!(ms.is_done(), "Top-Two racing must always terminate finitely");
        assert!(ms.race_rounds > 0, "expected >=1 racing round when race_t_stop=50.0");
        assert!(ms.verified);
        for (ci, &cnt) in ms.cand_cnts.iter().enumerate() {
            assert!(
                cnt <= 12,
                "cand {ci} exceeded race_max_worlds=12 (got {cnt})"
            );
            assert_eq!(cnt as usize, ms.cand_world_ids[ci].len());
            assert_eq!(cnt as usize, ms.cand_world_scores[ci].len());
            for w in ms.cand_world_ids[ci].windows(2) {
                assert!(w[0] < w[1], "world_ids must be strictly increasing for cand {ci}");
            }
        }
        // Zero duplicate `root_idx` inside `race_pool`
        let mut pool_roots: Vec<usize> = ms
            .race_pool
            .iter()
            .map(|&ci| ms.macro_cands[ci].root_idx)
            .collect();
        let n_pool = pool_roots.len();
        pool_roots.sort_unstable();
        pool_roots.dedup();
        assert_eq!(pool_roots.len(), n_pool, "race_pool must never contain duplicate root_idx");

        // Verify exact two-pointer CRN world-ID alignment on sparse/non-contiguous shared worlds:
        // cand 0 has worlds [0,1,2,3, 4,5, 6,7], cand 1 has worlds [0,1,2,3, 6,7].
        // On ALL 6 shared worlds, sa[w] - sb[w] == +0.20 exactly (even though cand 0's unshared
        // worlds 4,5 have huge -9.0 outliers!). Exact CRN matching MUST ignore worlds 4,5!
        ms.cfg.prior_weight = 0.0;
        ms.cand_world_ids[0] = vec![0, 1, 2, 3, 4, 5, 6, 7];
        ms.cand_world_scores[0] = vec![0.3, 0.4, 0.5, 0.6, -9.0, -9.0, 0.7, 0.8];
        ms.cand_world_ids[1] = vec![0, 1, 2, 3, 6, 7];
        ms.cand_world_scores[1] = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let t_exact = ms.paired_crn_t(0, 1);
        assert!(
            t_exact > 1e5,
            "two-pointer CRN pairing must match shared world_ids [0..3,6,7] and ignore unshared [4,5], got t={t_exact}"
        );

        // Case 2: Budget cap `race_max_worlds == num_worlds` exits immediately with 0 extra rounds
        let cfg_capped = MacroConfig {
            race_max_worlds: 4,
            ..cfg_race
        };
        let ms_capped = run_macro_mock_state(&st, cfg_capped, None, gd);
        assert!(ms_capped.is_done());
        assert_eq!(ms_capped.race_rounds, 0);
    }

    #[test]
    fn free5_force_expand_all_upgrades_bypasses_gates_and_prior_zero() {
        let gd = game_data();
        let mut st = engine::new_game(20420001, gd, false);
        while !matches!(st.stack.last(), Some(Frame::Turn { .. })) {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let actor = engine::to_move(&st);
        let mut st_upg = st.clone();
        st_upg.players[actor as usize].upgraded = 0;
        st_upg.stack.push(Frame::Upgrade { player: actor });
        let opts_upg = engine::legal_options(&st_upg, gd);
        assert_eq!(opts_upg.len(), 5);

        let spiked = vec![15.0f32, 0.0, 0.0, 0.0, 0.0]; // p1 > 0.99999

        // 1. Default OFF skips on p1 >= skip_p1_thresh
        let cfg_off = MacroConfig {
            num_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_rollout_steps: 20,
            max_cands: 3,
            skip_p1_thresh: 0.50,
            endgame_skip_p1_thresh: 0.50,
            min_cand_prob: 0.25,
            halving_first_worlds: 2,
            force_expand_all_upgrades: false,
            ..MacroConfig::default()
        };
        let mut rng_off = GameRng::fast(99);
        let mut ms_off = MacroSearch::start(&st_upg, opts_upg.clone(), cfg_off);
        ms_off.apply_root_policy(&spiked, &mut rng_off, gd);
        assert!(ms_off.is_done());
        assert!(!ms_off.take_result().unwrap().searched);

        // 2. Force-expand ON bypasses skip_p1_thresh, min_cand_prob, max_cands=3, AND halving!
        let cfg_on = MacroConfig {
            force_expand_all_upgrades: true,
            upgrade_prior_weight: 0.0,
            capture_upgrade_exit: true,
            ..cfg_off
        };
        let mut rng_on = GameRng::fast(99);
        let mut ms_on = MacroSearch::start(&st_upg, opts_upg.clone(), cfg_on);
        ms_on.apply_root_policy(&spiked, &mut rng_on, gd);
        assert!(!ms_on.is_done());
        assert_eq!(ms_on.macro_cands.len(), 5, "must expand ALL 5 upgrades even when max_cands=3");
        while !ms_on.is_done() {
            match ms_on.phase {
                MacroPhase::RolloutPolicy => {
                    for bi in 0..ms_on.branches.len() {
                        if !ms_on.branches[bi].rollout_done && ms_on.branches[bi].pending_anchor == 0 {
                            let l = mock_pol(&ms_on.branches[bi].state, &ms_on.branches[bi].opts, gd);
                            ms_on.apply_rollout_policy(bi, &l, gd);
                        }
                    }
                    ms_on.after_batch_update(&mut rng_on, gd);
                }
                MacroPhase::LeafValue => {
                    for bi in 0..ms_on.branches.len() {
                        if ms_on.branches[bi].pending_anchor > 0
                            || (ms_on.branches[bi].rollout_done
                                && ms_on.branches[bi].score.is_none()
                                && !ms_on.branches[bi].is_terminal)
                        {
                            let v = mock_val_adversarial_priv(&ms_on.branches[bi].state, false, gd);
                            ms_on.apply_leaf_value(bi, v, gd);
                        }
                    }
                    ms_on.after_batch_update(&mut rng_on, gd);
                }
                _ => break,
            }
        }
        assert!(ms_on.is_done());
        for ci in 0..5 {
            assert_eq!(ms_on.cand_cnts[ci], 4, "halving must be bypassed -> equal K=4 on all 5");
            let raw_q = ms_on.cand_sums[ci] / 4.0;
            assert!(
                (ms_on.cand_score_at(ci) - raw_q).abs() < 1e-6,
                "upgrade_prior_weight=0.0 must yield exact raw_q"
            );
        }
        let res_on = ms_on.take_result().unwrap();
        assert!(res_on.searched);
        let ue = res_on.upgrade_exit.expect("expected UpgradeExitLocal record");
        assert_eq!(ue.n_opts, 5);
        assert_eq!(ue.k_worlds, 4);
        assert_eq!(ue.frame_kind_id, 0);

        // 3. UpgradeOrWorker at workers == 1 expands all 6 options (5 upgrades + Worker)
        let mut st_uow = st.clone();
        st_uow.players[actor as usize].upgraded = 0;
        st_uow.players[actor as usize].workers = 1;
        st_uow.stack.push(Frame::UpgradeOrWorker { player: actor });
        let opts_uow = engine::legal_options(&st_uow, gd);
        assert_eq!(opts_uow.len(), 6);
        let mut rng_uow = GameRng::fast(101);
        let mut ms_uow = MacroSearch::start(&st_uow, opts_uow, cfg_on);
        ms_uow.apply_root_policy(&[15.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut rng_uow, gd);
        assert_eq!(ms_uow.macro_cands.len(), 6, "must expand all 5 upgrades + Worker");

        // 4. At upgrade_count == 4 (only Skip legal, n_opts == 1), finishes greedy cleanly
        let mut st_done = st.clone();
        st_done.players[actor as usize].upgraded = 0b01111; // 4 upgrades already taken
        st_done.stack.push(Frame::Upgrade { player: actor });
        let opts_done = engine::legal_options(&st_done, gd);
        assert_eq!(opts_done.len(), 1);
        let mut rng_done = GameRng::fast(102);
        let mut ms_done = MacroSearch::start(&st_done, opts_done, cfg_on);
        ms_done.apply_root_policy(&[0.0], &mut rng_done, gd);
        assert!(ms_done.is_done());
        assert!(!ms_done.take_result().unwrap().searched);

        // 5. 6-zone Zero-Leak invariance with force_expand_all_upgrades=true & capture_upgrade_exit=true
        let opp = 1 - (actor as usize);
        let p1_pub = st_upg.players[opp].hand[0];
        st_upg.players[opp].public_hand.push(p1_pub);
        let t1 = st_upg.deck.pop().unwrap();
        st_upg.players[opp].tucked.push(t1);
        let pa = st_upg.deck.pop().unwrap();
        let pb = st_upg.deck.pop().unwrap();
        st_upg.players[opp].add_pouch_cards(gd.special.c401, &[pa, pb]);
        let fd = st_upg.final_deck.pop().unwrap();
        st_upg.final_discard.push(fd);
        let scrambled_upg = scramble_all_6_hidden_zones(&st_upg, actor);
        for use_priv in [false, true] {
            let zcfg = MacroConfig {
                force_expand_all_upgrades: true,
                upgrade_prior_weight: 0.0,
                capture_upgrade_exit: true,
                use_privileged_value: use_priv,
                ..cfg_off
            };
            let r1 = run_macro_mock_cfg(&st_upg, zcfg, None, gd);
            let r2 = run_macro_mock_cfg(&scrambled_upg, zcfg, None, gd);
            assert!(r1.searched && r2.searched);
            assert_eq!(r1.chosen_idx, r2.chosen_idx, "force_expand Zero-Leak chosen_idx (priv={use_priv})");
            assert_eq!(r1.cand_scores, r2.cand_scores, "force_expand Zero-Leak cand_scores (priv={use_priv})");
            let u1 = r1.upgrade_exit.expect("u1");
            let u2 = r2.upgrade_exit.expect("u2");
            assert_eq!(u1.q_mean, u2.q_mean, "force_expand Zero-Leak q_mean (priv={use_priv})");
            assert_eq!(u1.q_se_vs_best, u2.q_se_vs_best, "force_expand Zero-Leak q_se (priv={use_priv})");
        }
    }

    #[test]
    fn free5_upgrade_only_scope4_and_exit_collector_zero_leak() {
        let gd = game_data();
        let cfg = MacroConfig {
            num_worlds: 4,
            opening_worlds: 8,
            endgame_worlds: 4,
            horizon_turns: 4,
            endgame_horizon_turns: 8,
            max_rollout_steps: 16,
            max_cands: 4,
            skip_p1_thresh: 0.99,
            endgame_skip_p1_thresh: 0.99,
            min_cand_prob: 0.0,
            frame_scope: 4, // UpgradeOnly collector mode!
            halving_first_worlds: 0,
            verify_extra_worlds: 0,
            force_expand_all_upgrades: true,
            upgrade_prior_weight: 0.0,
            capture_upgrade_exit: true,
            capture_anchor_prob: 0.20,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let spec = UnifiedAgentSpec::Macro(cfg);
        let mut runner = MacroH2HRunner::new(
            &[(20420100, 0), (20420101, 1)],
            &[],
            spec,
            spec,
            20420999,
            2,
            256,
            false,
            gd,
        );
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        while !runner.is_done() {
            let Some((_, kind, batch)) = runner.next_batch(gd) else {
                break;
            };
            let logits = if kind != MacroBatchKind::ValueOnly {
                let mut v = Vec::with_capacity(batch.total_options);
                for _ in 0..batch.total_options {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    v.push((((rng & 0xFFFF) as f32) / 65535.0) - 0.5);
                }
                v
            } else {
                Vec::new()
            };
            let values = if kind != MacroBatchKind::PolicyOnly {
                vec![0.0f32; batch.batch_size]
            } else {
                Vec::new()
            };
            runner.submit_evals(&logits, &values, gd);
        }
        let tel = runner.telemetry();
        for (&fk, &(_tot, srch, _ov)) in &tel.by_frame_a {
            if fk != "upgrade" && fk != "upgrade_or_worker" {
                assert_eq!(
                    srch, 0,
                    "frame_scope=4 MUST NEVER search non-upgrade frame '{fk}' (got {srch})"
                );
            }
        }
        let res = runner.results(gd);
        for g in &res {
            for s in &g.seats {
                if s.upgrades_mask != 0 {
                    assert!(s.first_upg_taken < 5);
                    assert_eq!((s.upgrades_mask >> s.first_upg_taken) & 1, 1);
                } else {
                    assert_eq!(s.first_upg_taken, 255);
                }
            }
        }
        let ueb = runner.drain_upgrade_exit_batch(true, gd);
        assert!(ueb.num_rows > 0, "expected >= 1 captured upgrade exit row");
        assert_eq!(ueb.counts.iter().map(|&c| c as usize).sum::<usize>(), ueb.total_options);
        for &kw in &ueb.k_worlds {
            assert_eq!(kw, 4, "all upgrade exit rows must have exact equal K=4");
        }
        assert!(ueb.q_mean.iter().all(|v| v.is_finite()));
        assert!(ueb.q_se_vs_best.iter().all(|v| v.is_finite() && *v >= 0.0));

        let anb = runner.drain_anchor_batch(true, gd);
        assert!(anb.num_rows > 0, "expected >= 1 captured non-upgrade anchor row");
        assert_eq!(anb.logp_0.len(), anb.total_options);
        for &fk in &anb.frame_kind {
            assert!(
                fk != "upgrade" && fk != "upgrade_or_worker",
                "anchor batch must NEVER contain upgrade frames"
            );
        }
    }
}
