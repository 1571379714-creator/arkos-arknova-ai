//! High-Compute Macro-Horizon CRN Multi-World Search (`MacroSearch v4.3 / v4.3-MP`) for
//! `Arkos 1.9 Universal` (`2..=4` players, 25 Maps, Marine/Base, Draft/NoDraft, Plan 11 Caves).
//!
//! Features (all strictly 0-bit 6+1-zone zero-leak verified across `2P/3P/4P`):
//! 1. Adaptive uncertainty gating + 13-bucket `ActBuild` candidate stratification
//! 2. CRN-paired Multi-World determinization (`v4.1` legacy OR Public-Info v2 constrained Hall-safe
//!    determinizer + root `public_hand` sanitization across all opponents) with optional Bayesian
//!    final-card weighting
//! 3. Deep multi-turn lockstep policy rollouts (`H = 2..99` full turns) to clean `Frame::Turn`
//!    boundaries (`Frame::Turn { player: self.actor }` in 3P/4P so `ValueOnly` ALWAYS evaluates
//!    from `self.actor`'s exact perspective with zero invalid `-V(opp)` negation!) or exact
//!    terminal game-over states (`state.over == true`), with `terminal_anchor_mode` (`0/1/2`) and
//!    T1-2 horizon-gated Soft-Rao-Blackwell terminal anchor ramp + Dynamic Score Center
//! 4. Exact `hybrid_rank_outcomes_and_margins` terminal scoring (`2P/3P/4P`, Marine & Base tiebreaks)
//! 5. Deterministic Compound Turn-Macro Lifting (`expand_turn_macros`: `Turn -> Top-B Sub-Actions`,
//!    100% same-actor so fully active in `2P`, `3P`, AND `4P`!)
//! 6. 2-Ply Adversarial Opponent Counterplay (`opp_reply_cands` + `opp_sub_fork` + T1-4 `piKL`) &
//!    3-Ply Max-Min-Max Follow-up (`me_next_cands` + `me_sub_fork`) in `2P` (auto-clamped to clean
//!    1-ply in `3P/4P`)
//! 7. Dual-Point TD(lambda) Trajectory Critic Anchor (`traj_val_turn`, `traj_val_turn2`)
//! 8. Exact Paired-CRN Student-t Finals Verification + T1-3 Mini-Batched Top-Two CRN Racing
//! 9. Interactive `SingleMacroRunner` (18793 web frontend `MacroSearcher`) & Multi-Seat
//!    `MacroH2HRunner` with zero-copy packed `next_batch_into` (non-mutating `BufferTooSmall` retry)
//!    and legacy `next_batch` parity

use crate::buckets::{
    act_build_bucket, append_rare_special_build_top1, is_rare_special_build_bucket,
    select_v5_build_candidates_k, stratified_build_candidates_prior_merged,
    stratified_sub_candidates_prior_merged,
};
use crate::endgame::advance_forced;
use crate::gumbel::{is_strategic_frame, GumbelConfig, GumbelSearch};
use crate::ppo_env::PpoError;
use arknova_core::data::GameData;
use arknova_core::determinize;
use arknova_core::engine;
use arknova_core::ids::{BuildingKind, CardType, MapId, N_PLAYERS};
use arknova_core::public_events::{self, PublicKnowledgeTracker};
use arknova_core::public_history::{PublicHistoryTracker, PublicPreSnap, PUB_HISTORY_DIM};
use arknova_core::rng::GameRng;
use arknova_core::scoring;
use arknova_core::state::{ActionKey, Frame, GameState};
use arknova_core::tables as T;
use std::time::Instant;

/// Exact 2-player Ark Nova terminal `(outcomes, margins, ranks)` with tie-break awareness.
#[inline]
pub(crate) fn hybrid_rank_outcomes_and_margins(
    scores: &[i32],
    tiebreaks: &[u8],
) -> ([f32; N_PLAYERS], [f32; N_PLAYERS], [f32; N_PLAYERS]) {
    debug_assert_eq!(scores.len(), N_PLAYERS);
    debug_assert_eq!(tiebreaks.len(), N_PLAYERS);
    let k0 = (scores[0], tiebreaks[0]);
    let k1 = (scores[1], tiebreaks[1]);
    let (o0, o1, r0, r1) = match k0.cmp(&k1) {
        std::cmp::Ordering::Greater => (1.0f32, -1.0f32, 1.0f32, 2.0f32),
        std::cmp::Ordering::Less => (-1.0f32, 1.0f32, 2.0f32, 1.0f32),
        std::cmp::Ordering::Equal => (0.0f32, 0.0f32, 1.5f32, 1.5f32),
    };
    let d0 = (scores[0] - scores[1]) as f32;
    ([o0, o1], [d0, -d0], [r0, r1])
}
use arknova_encode::v21::{
    encode_batch_v21_slabs, encode_batch_v21_slabs_into, EncodedBatchV21Slabs,
    PackedV21OptionBuffers, PackedV21StateBuffers,
};
use arknova_encode::v17::{
    count_present_set_slots, encode_batch_packed_into, encode_batch_packed_v20_into,
    encode_batch_v20, EncodeConfig, EncodedBatch, EncodedBatchV20, PackedOptionBuffers,
    PackedStateBuffers,
};
use arknova_encode::vocab as EV;
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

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
    /// 3-ply actor follow-up candidates (`2P` only). Requires `>= 2` to activate 3-ply expansion
    /// (`macro_search.rs` gates on `eff_me_next_cands >= 2`); `0` or `1` runs 2-ply.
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
    /// Gen-4.2: Terminal trajectory-anchor handling:
    /// - `1` (Clean default in V43): ALWAYS return exact terminal value `tv` (0% `anchor1` contamination)
    ///   whenever a rollout reaches `state.over`, never overridden by `soft_term_anchor_turns`.
    /// - `2`: same as `1`, plus disables trajectory anchors completely in endgame.
    /// - `0` (Legacy): blends `anchor1`/`anchor2` into exact terminal states (directly if
    ///   `soft_term_anchor_turns == 0` [v4.1], or via the Soft-Rao-Blackwell ramp if `> 0` [pre-Clean v4.3]).
    pub terminal_anchor_mode: u8,
    /// Gen-4.2: Enable Public-Info v2 (`PublicKnowledgeTracker` + reverse-epoch Hall-safe
    /// `constrained_determinize_v2_with_belief` + root `public_hand` ghost-card sanitization).
    pub use_public_info_v2: bool,
    /// Legacy Soft-Rao-Blackwell terminal anchor ramp (default `0` = OFF). Only active when
    /// `terminal_anchor_mode == 0` AND `soft_term_anchor_turns > 0` (retained solely for H2H
    /// reproduction of pre-Clean `v4.3` / `18793/18796` via `--legacy-soft-term-anchor-turns 2`).
    pub soft_term_anchor_turns: u16,
    /// Tier-1 T1-2 (default OFF = false): KataGo Dynamic Score Center (`root_vp_lead`) on BOTH
    /// terminal VP-margin `tanh((final_margin - root_vp_lead) / score_center_scale)` AND
    /// non-terminal leaf/anchor/beam VP-margin (via `last_value_score_centers()`, sign-flipped
    /// for opponent-to-move leaves).
    pub dynamic_score_center: bool,
    /// Tier-1 T1-2 (default 20.0): denominator scale for centered VP-margin `tanh`.
    pub score_center_scale: f32,
    /// Legacy A/B toggle (default OFF = false): when `true`, restores the pre-T0 bug where
    /// non-terminal leaves always received `score_center = 0.0` even when `dynamic_score_center = true`.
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

    // ---- MacroSearch v5.0 flags (ALL default OFF => exact 0.00e+00 v4.3 parity!) ----
    /// `E1`: Stage-0 zero-leak root probe (`K = v5_root_probe_worlds`) consuming `aux_inc_world` / `aux_binary`.
    pub v5_aux_root_gating: bool,
    pub v5_root_probe_worlds: usize,
    pub v5_endgame_rem_turns_thresh: f32,
    pub v5_endgame_rem_breaks_thresh: f32,
    pub v5_proj_race_thresh: f32,
    /// `E1`: Break-Boundary Alignment (extend rollout leaves past `target_turns` when `break_left <= thresh`).
    pub v5_break_align_thresh: i32,
    pub v5_break_align_max_extra_steps: u16,
    /// `E1`: Post-crossing (`end_by.is_some()`) batched exact 2-Ply Expectimax (zero leaf value error!).
    pub v5_exact_post_crossing: bool,
    pub v5_post_crossing_worlds: usize,
    pub v5_post_crossing_max_cands: usize,
    pub v5_post_crossing_macro_sub: usize,
    pub v5_post_crossing_opp_replies: usize,
    /// `E2b`: `ActBuild` root Top-2 global prior + cross-bucket stratification & 100% exact 25-map dedup.
    pub v5_build_top2_strat: bool,
    pub v5_build_exact_dedup: bool,
    /// `E2c`: 3 high-leverage adaptive windows + zero-leak `|E[V_world(det)]| > v5_decided_v_thresh` fast-cut.
    pub v5_adaptive_windows: bool,
    pub v5_opening_worlds: usize,
    pub v5_opening_max_cands: usize,
    pub v5_opening_horizon_turns: i32,
    pub v5_first_upgrade_expand_all: bool,
    pub v5_pre_break_thresh: i32,
    pub v5_pre_break_worlds: usize,
    pub v5_pre_break_opp_replies: usize,
    pub v5_precross_worlds: usize,
    pub v5_precross_verify_worlds: usize,
    pub v5_precross_opp_replies: usize,
    pub v5_precross_me_next: usize,
    pub v5_decided_v_thresh: f32,
    pub v5_decided_worlds: usize,
    pub v5_build_skip_p1_thresh: f32,
    /// `E2c`: Stage-boundary hard wall-clock budget in milliseconds (`0` = disabled; NEVER breaks CRN mid-batch!).
    pub time_budget_ms: u32,
    // ---- Route 1 + Route 2: Root-Only Learned BeliefNet + S2 Adaptive World Allocation (ALL default OFF) ----
    /// Enable root-only public BeliefNet query (`MacroPhase::NeedRootBelief`) to weight determinizations.
    pub use_learned_belief: bool,
    /// Inverse-temperature multiplier for learned opponent Zone 5 final-card sampling (`<= 0.0` disables).
    /// Larger values are SHARPER (`exp(((lw - mean_lw) * belief_final_temp).clamp(-6, 6))`: `0.80` > `0.50`).
    pub belief_final_temp: f32,
    /// Minimum opponent `turns_taken` before learned Zone 5 final-card weighting activates (default `13`,
    /// avoiding the `T <= 12` negative-NLL zone; always active once `final_card_discarded`).
    pub belief_final_min_turn: i32,
    /// Sampling strength for learned opponent Zone 2 hidden non-public hand tag weighting (`0.0` = OFF).
    pub belief_hand_beta: f32,
    /// Hidden-hand belief sampling mode (`Off` [default] or deprecated `Legacy` for H2H reproduction).
    pub belief_hand_mode: determinize::BeliefHandMode,
    /// Enable S2 adaptive Stage-1 world allocation from root public `|V_world - V_obs|` uncertainty gap.
    pub s2_adaptive_worlds: bool,
    pub s2_gap_lo: f32,
    pub s2_gap_hi: f32,
    pub s2_lo_mult: f32,
    pub s2_hi_mult: f32,
    /// Plan 1 opponent next-turn intent log-prior bias strength at ply-2 `opp_reply_cands` (`0.0` = OFF).
    pub opp_intent_beta: f32,
    // ---- MacroSearch v6 M1.1: Opening / ActionDraft Widening (default OFF) ----
    pub v6_setup_funnel: bool,
    pub v6_setup_stage1_cands: usize,
    pub v6_setup_stage1_worlds: usize,
    pub v6_setup_stage1_horizon: i32,
    pub v6_setup_stage2_cands: usize,
    pub v6_setup_stage2_horizon: i32,
    pub v6_expand_all_action_draft: bool,
    // ---- MacroSearch v6 M1.2: Near-Deterministic Multi-Ply Endgame Beam Solver (default OFF) ----
    pub v6_endgame_beam: bool,
    pub v6_endgame_vp_trigger: i32,
    pub v6_endgame_beam_depth: usize,
    pub v6_endgame_beam_width: usize,
    pub v6_endgame_worlds: usize,
    pub v6_endgame_max_nodes: usize,
    // ---- MacroSearch v6 M1.3: Conditional Stage-2 3-Ply + Sub-Fork Deepening (default OFF) ----
    pub v6_cond_deepen: bool,
    pub v6_cond_deepen_margin: f32,
    pub v6_cond_deepen_t_thresh: f32,
    pub v6_cond_deepen_top_k: usize,
    pub v6_cond_deepen_worlds: usize,
    pub v6_cond_deepen_opp_sub_fork: bool,
    pub v6_cond_deepen_me_next: usize,
    pub v6_cond_deepen_me_sub_fork: bool,
    /// Opt-in `enc_v20` additive suffix encoder (`18/21/34` strides + `70d` `v20_global`).
    pub enc_v20: bool,
    /// Opt-in Arkos 2.2 native `enc_v21` 3-slab encoder (`false` default -> `0.00e+00` legacy parity).
    pub enc_v21: bool,
    /// Opt-in per-batch `128d` strictly-public opponent action history across ALL batch kinds.
    pub collect_history: bool,
    // ---- MacroSearch v7 Turbo (all default OFF/0/-1 => exact 0.00e+00 v4.3 parity!) ----
    /// Skip pure reward-order / trivial reputation frames (`MarineReefOrder`,
    /// `MarineProjectRewardOrder`, `MarineAnimalsReputation`) deterministically (`opts[0]`)
    /// inside rollout simulation ONLY (NEVER affects root decisions!).
    pub rollout_skip_trivial_frames: bool,
    /// Optional shorter rollout horizon (`> 0`) for midgame sub-action frames
    /// (non-opening, non-endgame, non-Turn, non-Upgrade/UpgradeOrWorker, non-DiscardFinal).
    pub sub_horizon_turns: i32,
    /// Optional dedicated Stage-1 world count (`> 0`) for midgame sub-action frames.
    pub sub_num_worlds: usize,
    /// Optional opponent reply branching override (`>= 0`) for midgame sub-action frames (`-1` = inherit).
    pub sub_opp_reply_cands: i32,
    /// Optional opponent reply branching override (`>= 0`) for endgame frames (`-1` = inherit).
    pub endgame_opp_reply_cands: i32,
    /// Optional skip_p1 threshold (`> 0.0`) for midgame sub-action frames (non-Turn, non-DiscardHand).
    pub sub_skip_p1_thresh: f32,
    /// Optional dedicated skip_p1 threshold (`> 0.0`) for `Frame::DiscardHand` (non-endgame).
    pub discard_skip_p1_thresh: f32,
    /// Adaptive relative candidate pruning (`> 0.0`): 3rd+ candidates require `p_i >= cand_min_ratio * p1`
    /// (always keeps at least top-2 candidates).
    pub cand_min_ratio: f32,
    /// Adaptive cumulative probability mass cutoff (`(0.0, 1.0]`): stop adding 3rd+ candidates once
    /// cumulative prior mass reaches `cand_cum_prob` (always keeps at least top-2).
    pub cand_cum_prob: f32,
    /// Multi-Fidelity Stage-0 fast screening horizon (`> 0` and `< main_h`): screens all `macro_cands`
    /// on `screen_worlds` at short horizon `screen_horizon_turns`, then either early-stops if
    /// `paired_crn_t(best, runner) >= screen_t_stop` OR resets accumulators and promotes top-`screen_top_k`
    /// distinct-root finalists to the full horizon `main_h` (NEVER mixes different-horizon scores!).
    pub screen_horizon_turns: i32,
    pub screen_worlds: usize,
    pub screen_top_k: usize,
    pub screen_t_stop: f32,
    /// PAC-LUCB indifference tolerance (`V_leaf` units, default 0.0 = classic `t_stop`).
    /// Stops racing pair `(best, rival)` whenever `((Q_best - Q_rival) + race_eps) / SE >= race_t_stop`,
    /// avoiding wasted worlds on zero-regret near-ties while still racing high-variance decisions.
    pub race_eps: f32,
    // ---- Upgraded MacroSearch v8 (all default OFF/0/0.0 => exact 0.00e+00 legacy parity!) ----
    /// Dimensionless Paired-CRN PAC early-stop threshold (`t_pure >= macro_pac_t_stop`; `0.0` = OFF).
    /// Strictly scale-invariant under `Q -> c * Q` (ZERO `prior_diff`, ZERO `race_eps`).
    pub macro_pac_t_stop: f32,
    /// Hard minimum matched CRN worlds before PAC can early-stop (enforced `.max(8)` when PAC is ON).
    pub macro_pac_min_worlds: usize,
    /// Mini-batch chunk size (in CRN worlds) for Stage-1/2/3 PAC checking (`default 4`, `.max(1)`).
    pub macro_pac_batch_worlds: usize,
    /// Optional world budget trim ONLY for `ActionDraft` & `DiscardFinal` (`0` = OFF; clamped `.max(8)`,
    /// disables Stage-3 on those two frames without truncating any legal options).
    pub macro_low_roi_worlds: usize,
    /// Per-player turn threshold (`players[actor].turns_taken >= min_turn`) for late-game world boost (`0` = OFF).
    pub macro_late_boost_min_turn: i32,
    /// Extra Stage-1 CRN worlds added on non-endgame high-leverage mid/late frames when `turn_pp >= min_turn` (`0` = OFF).
    pub macro_late_boost_worlds: usize,
    /// Dimensionless Selective 3-Ply actor follow-up candidates (`0` or `1` = OFF; `>= 2` enables).
    /// Triggers after Stage-1 ONLY on 2P, `turn_pp >= min_turn`, `Turn | ActBuild | Endgame`, and
    /// `|t_pure(best, runner)| < macro_selective_3ply_z`; strictly resets Stage-1 accumulators!
    pub macro_selective_3ply_me_cands: usize,
    /// Per-player turn threshold (`players[actor].turns_taken >= min_turn`) for Selective 3-Ply (`default 12`).
    pub macro_selective_3ply_min_turn: i32,
    /// Dimensionless closeness gate `|t_pure(best, runner)| < z` for Selective 3-Ply (`default 1.5`).
    pub macro_selective_3ply_z: f32,
    /// Stage-2 3-ply CRN world count on top-2 distinct finalists when Selective 3-Ply triggers (`default 10`).
    pub macro_selective_3ply_worlds: usize,
    /// Axis D-Semantic opt-in non-Build semantic candidate stratification (`default false` -> exact `0.00e+00`
    /// backward parity on all legacy presets). When `true`:
    /// - Root `ActAnimals | ActAssociation | FreeBuild`: prior-merged `per_group_k = 2` via `macro_sub_strat_key`;
    /// - `Turn -> Act(Animals | Association | Sponsors | Cards)` sub-policy: prior-merged `per_group_k = 1`;
    /// - Allows `Frame::ActCards` in deterministic `Turn` macro expansion (strictly zero-leak guarded by
    ///   `probe.deck.len() == orig_deck_len` and rejecting Break / `variant=2` `MarineDigging`).
    pub semantic_sub_strat: bool,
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
            frame_scope: 1,
            prior_weight: 0.01,
            use_privileged_value: true,
            endgame_proj_blend: 0.0,
            halving_first_worlds: 0,
            rollout_temp: 0.0,
            v18_housing: true,
            max_seats: N_PLAYERS,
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
            v5_aux_root_gating: false,
            v5_root_probe_worlds: 6,
            v5_endgame_rem_turns_thresh: 6.5,
            v5_endgame_rem_breaks_thresh: 0.35,
            v5_proj_race_thresh: 0.35,
            v5_break_align_thresh: 2,
            v5_break_align_max_extra_steps: 0,
            v5_exact_post_crossing: false,
            v5_post_crossing_worlds: 12,
            v5_post_crossing_max_cands: 6,
            v5_post_crossing_macro_sub: 3,
            v5_post_crossing_opp_replies: 3,
            v5_build_top2_strat: false,
            v5_build_exact_dedup: false,
            v5_adaptive_windows: false,
            v5_opening_worlds: 32,
            v5_opening_max_cands: 8,
            v5_opening_horizon_turns: 18,
            v5_first_upgrade_expand_all: false,
            v5_pre_break_thresh: 3,
            v5_pre_break_worlds: 24,
            v5_pre_break_opp_replies: 3,
            v5_precross_worlds: 24,
            v5_precross_verify_worlds: 24,
            v5_precross_opp_replies: 3,
            v5_precross_me_next: 2,
            v5_decided_v_thresh: 0.85,
            v5_decided_worlds: 8,
            v5_build_skip_p1_thresh: 0.88,
            time_budget_ms: 0,
            use_learned_belief: false,
            belief_final_temp: 0.0,
            belief_final_min_turn: 13,
            belief_hand_beta: 0.0,
            belief_hand_mode: determinize::BeliefHandMode::Off,
            s2_adaptive_worlds: false,
            s2_gap_lo: 0.08,
            s2_gap_hi: 0.22,
            s2_lo_mult: 0.70,
            s2_hi_mult: 1.45,
            opp_intent_beta: 0.0,
            v6_setup_funnel: false,
            v6_setup_stage1_cands: 20,
            v6_setup_stage1_worlds: 8,
            v6_setup_stage1_horizon: 18,
            v6_setup_stage2_cands: 4,
            v6_setup_stage2_horizon: 28,
            v6_expand_all_action_draft: false,
            v6_endgame_beam: false,
            v6_endgame_vp_trigger: -16,
            v6_endgame_beam_depth: 4,
            v6_endgame_beam_width: 3,
            v6_endgame_worlds: 12,
            v6_endgame_max_nodes: 256,
            v6_cond_deepen: false,
            v6_cond_deepen_margin: 0.08,
            v6_cond_deepen_t_thresh: 2.0,
            v6_cond_deepen_top_k: 2,
            v6_cond_deepen_worlds: 16,
            v6_cond_deepen_opp_sub_fork: true,
            v6_cond_deepen_me_next: 2,
            v6_cond_deepen_me_sub_fork: true,
            enc_v20: false,
            enc_v21: false,
            collect_history: false,
            rollout_skip_trivial_frames: false,
            sub_horizon_turns: 0,
            sub_num_worlds: 0,
            sub_opp_reply_cands: -1,
            endgame_opp_reply_cands: -1,
            sub_skip_p1_thresh: 0.0,
            discard_skip_p1_thresh: 0.0,
            cand_min_ratio: 0.0,
            cand_cum_prob: 0.0,
            screen_horizon_turns: 0,
            screen_worlds: 0,
            screen_top_k: 2,
            screen_t_stop: 0.0,
            race_eps: 0.0,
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
            semantic_sub_strat: false,
        }
    }
}

impl MacroConfig {
    /// Default Regime-A0 fast-PCR `MacroConfig` (v7_turbo-class speed, preserving encoding/v2 flags).
    pub fn pcr_fast_from(base: MacroConfig) -> Self {
        Self {
            num_worlds: 4,
            sub_num_worlds: 4,
            opening_worlds: 6,
            endgame_worlds: 6,
            horizon_turns: 12,
            opening_horizon_turns: 14,
            sub_horizon_turns: 7,
            endgame_vp_thresh: -16,
            endgame_horizon_turns: 99,
            max_rollout_steps: 200,
            max_cands: 4,
            opening_max_cands: 6,
            traj_val_turn: 6,
            traj_val_weight: 0.45,
            traj_val_turn2: 0,
            traj_val_weight2: 0.0,
            halving_first_worlds: 0,
            top_two_racing: true,
            race_batch_worlds: 4,
            race_t_stop: 1.65,
            race_max_worlds: 8,
            race_eps: 0.095,
            cand_cum_prob: 0.955,
            rollout_skip_trivial_frames: true,
            v5_exact_post_crossing: true,
            v5_post_crossing_worlds: 8,
            v5_post_crossing_max_cands: 5,
            v5_post_crossing_opp_replies: 2,
            verify_extra_worlds: 0,
            verify_stage3_worlds: 0,
            v6_setup_funnel: false,
            ..base
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MacroBatchKind {
    PolicyOnly,
    ValueOnly,
    PolicyAndValue,
    RootBelief,
}

#[inline]
pub(crate) fn macro_total_turns(state: &GameState) -> i32 {
    state.players.iter().map(|p| p.turns_taken as i32).sum()
}

#[inline]
pub(crate) fn macro_break_left(state: &GameState) -> i32 {
    (T::BREAK_TRACK_2P - state.break_pos).max(0)
}

/// Shared E1 Break-Boundary Alignment check used by BOTH `advance_branch_in_place` and `advance_after_step`.
/// Returns `true` when a horizon leaf sits `1..=thresh` steps before a Break and should be extended by 1 ply.
#[inline]
fn should_extend_break_align(
    state: &GameState,
    break_align_extra: &mut u16,
    max_extra: u16,
    thresh: i32,
    allow_align: bool,
) -> bool {
    if !allow_align || max_extra == 0 || *break_align_extra >= max_extra {
        return false;
    }
    let b_left = macro_break_left(state);
    if b_left > 0 && b_left <= thresh {
        *break_align_extra += 1;
        true
    } else {
        false
    }
}

#[inline]
pub(crate) fn macro_is_endgame(state: &GameState, vp_thresh: i32) -> bool {
    state.end_by.is_some()
        || state
            .players
            .iter()
            .any(|p| p.victory_points() >= vp_thresh)
}

#[inline]
pub(crate) fn vp_lead_vs_best_opp(state: &GameState, actor: u8) -> f32 {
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
pub(crate) fn is_opening_frame(frame: &Frame) -> bool {
    matches!(frame, Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
}

/// Canonical strategic frame code for Plan 2 (`Macro-Frame Strategic ExIt`):
/// `0=Turn, 1=Upgrade, 2=UpgradeOrWorker, 3=SetupKeep, 4=ActionDraft`.
/// Strictly matches `gumbel::is_strategic_frame`; non-strategic frames (`ActBuild`, `DiscardHand`,
/// `TakeCard`, etc.) return `None` and are NEVER exported.
#[inline]
fn strategic_frame_code(frame: &Frame) -> Option<u8> {
    match frame {
        Frame::Turn { .. } => Some(0),
        Frame::Upgrade { .. } => Some(1),
        Frame::UpgradeOrWorker { .. } => Some(2),
        Frame::SetupKeep { .. } => Some(3),
        Frame::ActionDraft { .. } => Some(4),
        _ => None,
    }
}

/// Opt-in Plan 2 (`record_exit`) + Plan 3 (`record_sibling_leaves`) export configuration
/// for `MacroH2HRunner`. Default is all OFF (`0.00e+00` backward parity, zero overhead).
#[derive(Copy, Clone, Debug)]
pub struct MacroExportConfig {
    pub record_exit: bool,
    /// Bitmask of `model_id`s to record (`bit0 = Seat A / model 0`, `bit1 = Seat B / model 1`, `3 = Both`).
    pub exit_seat_mask: u8,
    /// Hard resident sample cap to bound memory (`<200 MB`).
    pub exit_max_samples: usize,
    pub record_sibling_leaves: bool,
    /// Bitmask of `model_id`s to record sibling leaves (`3 = Both`).
    pub sibling_seat_mask: u8,
    /// Maximum distinct candidate pairs per search (`best vs 2nd`, `+ best vs 3rd` if `>= 2`).
    pub sibling_max_pairs_per_search: usize,
    /// Maximum matched CRN worlds (`1..=4`) emitted per candidate pair.
    pub sibling_max_worlds_per_pair: usize,
    /// Hard resident pair cap to bound memory (`<200 MB`).
    pub sibling_max_pairs: usize,
    // ---- M2: Search-Game V_search Trajectory Exporter (default OFF) ----
    pub record_vsearch_traj: bool,
    /// Bitmask of `model_id`s to record (`bit0 = Seat A`, `bit1 = Seat B`, `3 = Both`).
    pub vsearch_seat_mask: u8,
    /// Hard resident sample cap to bound memory.
    pub vsearch_max_samples: usize,
    /// Sample 1 of every `vsearch_sample_stride` eligible routine turns (overrides bypass stride).
    pub vsearch_sample_stride: u32,
}

impl Default for MacroExportConfig {
    fn default() -> Self {
        Self {
            record_exit: false,
            exit_seat_mask: 0b11,
            exit_max_samples: 65536,
            record_sibling_leaves: false,
            sibling_seat_mask: 0b11,
            sibling_max_pairs_per_search: 2,
            sibling_max_worlds_per_pair: 1,
            sibling_max_pairs: 32768,
            record_vsearch_traj: false,
            vsearch_seat_mask: 0b11,
            vsearch_max_samples: 65536,
            vsearch_sample_stride: 1,
        }
    }
}

/// Arkos 2.2 companion config for `UnifiedSearchSample` drain and Asymmetric PCR toggle
/// on `MacroH2HRunner`. Isolated from `MacroExportConfig` to keep legacy `search_bindings.rs`
/// 100% source-compatible with zero diff.
#[derive(Copy, Clone, Debug)]
pub struct MacroPcrExportConfig {
    pub record_unified: bool,
    /// Bitmask of `model_id`s to record (`bit0 = Seat A`, `bit1 = Seat B`, `3 = Both`).
    pub unified_seat_mask: u8,
    /// Hard resident cap for `UnifiedSearchSample` to bound host RAM (`<= 8 GiB` WSL2 safe).
    pub unified_max_samples: usize,
    /// KL-regularized Completed-Q sharpness `beta_imp` (`pi_imp ∝ pi_prior * exp(beta_imp * A_search)`).
    pub unified_beta_imp: f32,
    /// CRN SE damping floor (`>0` damps high-variance candidate jumps smoothly; `0` disables).
    pub unified_se_floor: f32,
    /// Asymmetric Playout-Cap Randomization (PCR) toggle for Regime A0 training data generation.
    pub pcr_enabled: bool,
    /// Full-search probability on high-leverage opening/upgrade frames (`ActionDraft/SetupKeep/DiscardFinal/Upgrade/UoW`).
    pub pcr_p_full_opening: f32,
    /// Full-search probability on routine midgame & sub-action frames (`frame_scope=2`).
    pub pcr_p_full_mid: f32,
    /// Fast-mode `MacroConfig` executed when PCR draws `fast` (`was_full_pcr == 0`).
    pub pcr_fast_cfg: Option<MacroConfig>,
}

impl Default for MacroPcrExportConfig {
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
            pcr_fast_cfg: None,
        }
    }
}

/// Canonical full-frame taxonomy for `UnifiedSearchSample.frame_kind` (`Arkos 2.2`):
/// `0=Turn, 1=Upgrade, 2=UpgradeOrWorker, 3=SetupKeep, 4=ActionDraft, 5=ActBuild,
///  6=DiscardHand, 7=DiscardFinal, 8=ActAnimals, 9=ActAssociation, 10=ActSponsors,
///  11=ActCards, 12=Other`.
#[inline]
pub fn frame_kind_code(frame: &Frame) -> u8 {
    match frame {
        Frame::Turn { .. } => 0,
        Frame::Upgrade { .. } => 1,
        Frame::UpgradeOrWorker { .. } => 2,
        Frame::SetupKeep { .. } => 3,
        Frame::ActionDraft { .. } => 4,
        Frame::ActBuild { .. } => 5,
        Frame::DiscardHand { .. } => 6,
        Frame::DiscardFinal { .. } => 7,
        Frame::ActAnimals { .. } => 8,
        Frame::ActAssociation { .. } => 9,
        Frame::ActSponsors { .. } => 10,
        Frame::ActCards { .. } => 11,
        _ => 12,
    }
}

/// High-leverage opening/upgrade frames always forced to `p_full_opening` (`1.0`) under asymmetric PCR.
#[inline]
pub fn is_pcr_opening_or_upgrade(frame: &Frame) -> bool {
    matches!(
        frame,
        Frame::ActionDraft { .. }
            | Frame::SetupKeep { .. }
            | Frame::DiscardFinal { .. }
            | Frame::Upgrade { .. }
            | Frame::UpgradeOrWorker { .. }
    )
}

/// Compute KL-regularized Completed-Q improved policy `pi_imp` and centered `q_root = Σ pi_imp * Q_comp`.
/// Eliminates the `Plan 2a` prior-blind softmax entropy ratchet while preserving prior mass outside `C`.
pub fn compute_completed_q_pi_imp(
    prior: &[f32],
    cand_q: &[f32],
    cand_mask: &[u8],
    cand_se: &[f32],
    beta_imp: f32,
    se_floor: f32,
) -> (Vec<f32>, f32) {
    let n = prior.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mut p_c = 0.0f32;
    let mut pq_c = 0.0f32;
    let mut n_c = 0usize;
    let mut q_sum = 0.0f32;
    for i in 0..n {
        if cand_mask[i] != 0 && cand_q[i].is_finite() {
            let p = prior[i].max(0.0);
            p_c += p;
            pq_c += p * cand_q[i];
            q_sum += cand_q[i];
            n_c += 1;
        }
    }
    if n_c == 0 {
        let p_tot: f32 = prior.iter().copied().map(|x| x.max(0.0)).sum();
        let pi = if p_tot > 1e-12 {
            prior.iter().map(|&x| x.max(0.0) / p_tot).collect()
        } else {
            vec![1.0 / (n as f32); n]
        };
        return (pi, 0.0);
    }
    let v_mix = if p_c > 1e-8 {
        pq_c / p_c
    } else {
        q_sum / (n_c as f32)
    };
    let mut q_comp = vec![v_mix; n];
    let mut q_base = 0.0f32;
    for i in 0..n {
        if cand_mask[i] != 0 && cand_q[i].is_finite() {
            q_comp[i] = cand_q[i];
        }
        q_base += prior[i].max(0.0) * q_comp[i];
    }
    let beta = beta_imp.max(0.0);
    let mut scores = vec![0.0f32; n];
    for i in 0..n {
        let lp = prior[i].max(1e-12).ln();
        let bonus = if cand_mask[i] != 0 && cand_q[i].is_finite() {
            let mut adv = q_comp[i] - q_base;
            if se_floor > 0.0 && cand_se[i].is_finite() && cand_se[i] > se_floor {
                adv *= se_floor / cand_se[i];
            }
            (beta * adv).clamp(-12.0, 12.0)
        } else {
            0.0
        };
        scores[i] = lp + bonus;
    }
    let (_, pi_imp) = log_softmax_and_probs(&scores);
    let mut q_root = 0.0f32;
    for i in 0..n {
        q_root += pi_imp[i] * q_comp[i];
    }
    (pi_imp, q_root)
}

/// Realized break-income tracker per game slot for exact Canonical 12-Target `inc_aux_12` backfill.
#[derive(Clone, Debug, Default)]
pub struct BreakIncomeTracker {
    in_break_money_start: Option<[i32; N_PLAYERS]>,
    /// Completed breaks: `(decision_seq_at_end, [inc_seat0, inc_seat1])`.
    pub records: Vec<(u32, [f32; N_PLAYERS])>,
}

impl BreakIncomeTracker {
    pub fn observe_events(&mut self, decision_seq: u32, evs: &[public_events::PublicEvent]) {
        for ev in evs {
            match *ev {
                public_events::PublicEvent::BreakIncomeBegin { money, .. } => {
                    self.in_break_money_start = Some(money);
                }
                public_events::PublicEvent::BreakIncomeEnd { money, .. } => {
                    if let Some(start_m) = self.in_break_money_start.take() {
                        let mut inc = [0.0f32; N_PLAYERS];
                        for s in 0..N_PLAYERS {
                            inc[s] = (money[s] - start_m[s]).max(0) as f32;
                        }
                        self.records.push((decision_seq, inc));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Unified high-SNR search sample shared across Regime A0 (`MacroH2HRunner`) and Regime A1 (`V8H2HRunner`).
#[derive(Clone)]
pub struct UnifiedSearchSample {
    pub state: GameState,
    pub pub_history: [f32; PUB_HISTORY_DIM],
    pub history_tracker: Option<PublicHistoryTracker>,
    pub options: Vec<ActionKey>,
    pub pi_prior: Vec<f32>,
    pub pi_imp: Vec<f32>,
    pub cand_q: Vec<f32>,
    pub cand_se_crn: Vec<f32>,
    pub cand_mask: Vec<u8>,
    pub q_root: f32,
    pub chosen_idx: i32,
    pub greedy_idx: i32,
    pub was_searched: u8,
    pub was_override: u8,
    pub was_full_pcr: u8,
    pub frame_kind: u8,
    pub turn_pp: u16,
    pub turn_idx: u16,
    pub seat: u8,
    pub map_id: u8,
    pub model_id: u8,
    pub game_id: i32,
    pub deal_seed: u64,
    pub decision_seq: u32,
    pub cur_appeal: [i16; N_PLAYERS],
    pub cur_cons: [i16; N_PLAYERS],
    pub cur_vp: [i16; N_PLAYERS],
    pub z_win_search: f32,
    pub z_mgn_search: f32,
    pub inc_aux_12: [f32; 12],
    pub inc_aux_valid: u8,
}

/// Packed Arkos 2.2 `UnifiedSearchSample` drain batch with segregated `obs_priv` (`v_obs_priv_leak == 0.0`).
pub struct UnifiedSearchDrainBatch {
    pub batch_size: usize,
    pub total_options: usize,
    pub total_cands: usize,
    pub pack_len: usize,
    pub enc_cfg: EncodeConfig,
    pub enc_v20: bool,
    pub enc_v21: bool,
    pub v21_slabs: Option<EncodedBatchV21Slabs>,
    // Public state tensors (zero private info!)
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub v20_global: Vec<f32>,
    pub pub_history: Vec<f32>,
    // Segregated privileged state tensors (for V_search training ONLY!)
    pub priv_sets: Vec<i16>,
    pub priv_positions: Vec<f32>,
    pub priv_scalars: Vec<f32>,
    // Ragged options `[M]`
    pub option_words: Vec<i16>,
    pub option_cards: Vec<i16>,
    pub option_numbers: Vec<f32>,
    pub option_cell_ids: Vec<u8>,
    pub option_packed_slots: Vec<i16>,
    pub option_build_cat: Vec<u8>,
    pub counts: Vec<i32>,
    pub owner: Vec<i32>,
    // Per-option & candidate search supervision
    pub pi_prior: Vec<f32>,
    pub pi_imp: Vec<f32>,
    pub cand_q: Vec<f32>,
    pub cand_se_crn: Vec<f32>,
    pub cand_mask: Vec<u8>,
    pub cand_indices: Vec<i32>,
    pub cand_counts: Vec<i32>,
    // Per-sample metadata & realized search-play outcomes
    pub q_root: Vec<f32>,
    pub chosen_idx: Vec<i32>,
    pub greedy_idx: Vec<i32>,
    pub was_searched: Vec<u8>,
    pub was_override: Vec<u8>,
    pub was_full_pcr: Vec<u8>,
    pub frame_kind: Vec<u8>,
    pub turn_pp: Vec<u16>,
    pub turn_idx: Vec<u16>,
    pub seat: Vec<u8>,
    pub map_id: Vec<u8>,
    pub model_id: Vec<u8>,
    pub game_id: Vec<i32>,
    pub deal_seed: Vec<u64>,
    pub z_win_search: Vec<f32>,
    pub z_mgn_search: Vec<f32>,
    pub inc_aux_12: Vec<f32>,
    pub inc_aux_valid: Vec<u8>,
}

/// Backfill exact terminal search outcomes `(z_win_search, z_mgn_search)` and Canonical 12-Target
/// `inc_aux_12` (bit-aligned with `python/ppo/gae.py:501-512`) onto completed game samples.
pub fn backfill_unified_samples(
    samples: &mut [UnifiedSearchSample],
    end_state: &GameState,
    breaks: &BreakIncomeTracker,
) {
    if samples.is_empty() {
        return;
    }
    if !end_state.over {
        for s in samples {
            s.z_win_search = f32::NAN;
            s.z_mgn_search = f32::NAN;
            s.inc_aux_12 = [0.0f32; 12];
            s.inc_aux_valid = 0;
        }
        return;
    }
    let (sc_arr, tb_arr, n_p) = state_scores_and_tiebreaks(end_state);
    let (outs, mgns, _) = hybrid_rank_outcomes_and_margins(&sc_arr[..n_p], &tb_arr[..n_p]);
    let end_turns = macro_total_turns(end_state).max(0) as f32;
    let end_ap = [
        end_state.players[0].appeal as f32,
        end_state.players[1].appeal as f32,
    ];
    let end_co = [
        end_state.players[0].conservation as f32,
        end_state.players[1].conservation as f32,
    ];
    let end_vp = [sc_arr[0] as f32, sc_arr[1] as f32];

    for s in samples {
        let me = (s.seat as usize).min(n_p - 1);
        let op = 1usize.saturating_sub(me).min(n_p - 1);
        s.z_win_search = outs[me];
        s.z_mgn_search = mgns[me];

        let mut next_inc = [0.0f32; N_PLAYERS];
        let mut rem_inc = [0.0f32; N_PLAYERS];
        let mut rem_brk = 0.0f32;
        let mut seen_first = false;
        for &(b_seq, b_inc) in &breaks.records {
            if b_seq >= s.decision_seq {
                if !seen_first {
                    next_inc = b_inc;
                    seen_first = true;
                }
                for p in 0..N_PLAYERS {
                    rem_inc[p] += b_inc[p];
                }
                rem_brk += 1.0;
            }
        }
        s.inc_aux_12 = [
            next_inc[me] / 25.0,
            next_inc[op] / 25.0,
            rem_inc[me] / 75.0,
            rem_inc[op] / 75.0,
            rem_brk / 4.0,
            (end_turns - (s.turn_idx as f32)).max(0.0) / 40.0,
            (end_ap[me] - (s.cur_appeal[me] as f32)) / 45.0,
            (end_ap[op] - (s.cur_appeal[op] as f32)) / 45.0,
            (end_co[me] - (s.cur_cons[me] as f32)) / 18.0,
            (end_co[op] - (s.cur_cons[op] as f32)) / 18.0,
            (end_vp[me] - (s.cur_vp[me] as f32)) / 50.0,
            (end_vp[op] - (s.cur_vp[op] as f32)) / 50.0,
        ];
        s.inc_aux_valid = 1;
    }
}

/// Encode drained `UnifiedSearchSample`s into a zero-leak packed `UnifiedSearchDrainBatch`
/// (public tensors + segregated `priv_*` + ragged options + Completed-Q supervision).
pub fn encode_unified_drain_batch(
    samples: Vec<UnifiedSearchSample>,
    enc_cfg: EncodeConfig,
    enc_v20: bool,
    pool: &rayon::ThreadPool,
    data: &GameData,
) -> UnifiedSearchDrainBatch {
    encode_unified_drain_batch_with_v21(samples, enc_cfg, enc_v20, false, pool, data)
}

pub fn encode_unified_drain_batch_with_v21(
    samples: Vec<UnifiedSearchSample>,
    enc_cfg: EncodeConfig,
    enc_v20: bool,
    enc_v21: bool,
    pool: &rayon::ThreadPool,
    data: &GameData,
) -> UnifiedSearchDrainBatch {
    let b = samples.len();
    if b == 0 {
        return UnifiedSearchDrainBatch {
            batch_size: 0,
            total_options: 0,
            total_cands: 0,
            pack_len: 1,
            enc_cfg,
            enc_v20,
            enc_v21,
            v21_slabs: None,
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
            pi_prior: Vec::new(),
            pi_imp: Vec::new(),
            cand_q: Vec::new(),
            cand_se_crn: Vec::new(),
            cand_mask: Vec::new(),
            cand_indices: Vec::new(),
            cand_counts: Vec::new(),
            q_root: Vec::new(),
            chosen_idx: Vec::new(),
            greedy_idx: Vec::new(),
            was_searched: Vec::new(),
            was_override: Vec::new(),
            was_full_pcr: Vec::new(),
            frame_kind: Vec::new(),
            turn_pp: Vec::new(),
            turn_idx: Vec::new(),
            seat: Vec::new(),
            map_id: Vec::new(),
            model_id: Vec::new(),
            game_id: Vec::new(),
            deal_seed: Vec::new(),
            z_win_search: Vec::new(),
            z_mgn_search: Vec::new(),
            inc_aux_12: Vec::new(),
            inc_aux_valid: Vec::new(),
        };
    }

    let mut total_options = 0usize;
    let mut total_cands = 0usize;
    for s in &samples {
        total_options += s.options.len();
        total_cands += s.cand_mask.iter().filter(|&&m| m != 0).count();
    }

    let mut pack_len = 1usize;
    let mut scalars = Vec::new();
    let mut context = Vec::new();
    let mut packed_card_ids = Vec::new();
    let mut packed_set_extras = Vec::new();
    let mut packed_slot_kind = Vec::new();
    let mut maps_dyn = Vec::new();
    let mut maps_bid = Vec::new();
    let mut v20_global = Vec::new();
    let mut priv_sets = Vec::new();
    let mut priv_positions = Vec::new();
    let mut priv_scalars = Vec::new();
    let mut option_words = Vec::new();
    let mut option_cards = Vec::new();
    let mut option_numbers = Vec::new();
    let mut option_cell_ids = Vec::new();
    let mut option_packed_slots = Vec::new();
    let mut option_build_cat = Vec::new();
    let mut counts;
    let mut owner;
    let mut v21_slabs: Option<EncodedBatchV21Slabs> = None;

    if enc_v21 {
        let v21_items: Vec<(&GameState, Option<&PublicHistoryTracker>, &[ActionKey])> = samples
            .iter()
            .map(|s| (&s.state, s.history_tracker.as_ref(), s.options.as_slice()))
            .collect();
        let slabs = pool.install(|| encode_batch_v21_slabs(&v21_items, true, None, data));
        pack_len = slabs.pack_len;
        counts = slabs.opt_counts.clone();
        owner = slabs.opt_owner.clone();
        v21_slabs = Some(slabs);
    } else {
        for s in &samples {
            pack_len = pack_len.max(count_present_set_slots(&s.state));
        }
        pack_len = pack_len.clamp(1, enc_cfg.n_set_slots());

        let n_sc = enc_cfg.total_scalars();
        let se_stride = enc_cfg.set_extra_stride_v20(enc_v20);
        let map_dyn_len = enc_cfg.max_seats * EV::N_CELLS * enc_cfg.cell_feature_stride_v20(enc_v20);
        let opt_num_stride = enc_cfg.option_numbers_stride_v20(enc_v20);

        scalars = vec![0.0f32; b * n_sc];
        context = vec![0i16; b * 2];
        packed_card_ids = vec![0i16; b * pack_len];
        packed_set_extras = vec![0.0f32; b * pack_len * se_stride];
        packed_slot_kind = vec![0u8; b * pack_len];
        maps_dyn = vec![0u8; b * map_dyn_len];
        maps_bid = vec![0i16; b * enc_cfg.max_seats];
        if enc_v20 {
            v20_global = vec![0.0f32; b * EV::V20_GLOBAL_DIM];
        }
        priv_sets = vec![0i16; b * EV::PRIV_SLOTS];
        priv_positions = vec![0.0f32; b * EV::PRIV_SLOTS];
        priv_scalars = vec![0.0f32; b * EV::PRIV_SCALARS];
        option_words = vec![0i16; total_options * 3];
        option_cards = vec![0i16; total_options * 5];
        option_numbers = vec![0.0f32; total_options * opt_num_stride];
        option_cell_ids = vec![0u8; total_options * EV::MAX_OPTION_CELLS];
        option_packed_slots = vec![0i16; total_options * 5];
        option_build_cat = vec![0u8; total_options];
        counts = vec![0i32; b];
        owner = vec![0i32; total_options];

        let items: Vec<(&GameState, &[ActionKey])> = samples
            .iter()
            .map(|s| (&s.state, s.options.as_slice()))
            .collect();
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
        let vg_opt = if enc_v20 {
            Some(v20_global.as_mut_slice())
        } else {
            None
        };
        pool.install(|| {
            encode_batch_packed_v20_into(&items, enc_cfg, enc_v20, data, &mut sb, Some(&mut ob), vg_opt)
        })
        .expect("unified drain buffers sized exactly");
    }

    let mut pub_history = Vec::with_capacity(b * PUB_HISTORY_DIM);
    let mut pi_prior = Vec::with_capacity(total_options);
    let mut pi_imp = Vec::with_capacity(total_options);
    let mut cand_q = Vec::with_capacity(total_options);
    let mut cand_se_crn = Vec::with_capacity(total_options);
    let mut cand_mask = Vec::with_capacity(total_options);
    let mut cand_indices = Vec::with_capacity(total_cands);
    let mut cand_counts = Vec::with_capacity(b);
    let mut q_root = Vec::with_capacity(b);
    let mut chosen_idx = Vec::with_capacity(b);
    let mut greedy_idx = Vec::with_capacity(b);
    let mut was_searched = Vec::with_capacity(b);
    let mut was_override = Vec::with_capacity(b);
    let mut was_full_pcr = Vec::with_capacity(b);
    let mut frame_kind = Vec::with_capacity(b);
    let mut turn_pp = Vec::with_capacity(b);
    let mut turn_idx = Vec::with_capacity(b);
    let mut seat = Vec::with_capacity(b);
    let mut map_id = Vec::with_capacity(b);
    let mut model_id = Vec::with_capacity(b);
    let mut game_id = Vec::with_capacity(b);
    let mut deal_seed = Vec::with_capacity(b);
    let mut z_win_search = Vec::with_capacity(b);
    let mut z_mgn_search = Vec::with_capacity(b);
    let mut inc_aux_12 = Vec::with_capacity(b * 12);
    let mut inc_aux_valid = Vec::with_capacity(b);

    for s in samples {
        pub_history.extend_from_slice(&s.pub_history);
        pi_prior.extend_from_slice(&s.pi_prior);
        pi_imp.extend_from_slice(&s.pi_imp);
        cand_q.extend_from_slice(&s.cand_q);
        cand_se_crn.extend_from_slice(&s.cand_se_crn);
        let mut cc = 0i32;
        for (idx, &m) in s.cand_mask.iter().enumerate() {
            cand_mask.push(m);
            if m != 0 {
                cand_indices.push(idx as i32);
                cc += 1;
            }
        }
        cand_counts.push(cc);
        q_root.push(s.q_root);
        chosen_idx.push(s.chosen_idx);
        greedy_idx.push(s.greedy_idx);
        was_searched.push(s.was_searched);
        was_override.push(s.was_override);
        was_full_pcr.push(s.was_full_pcr);
        frame_kind.push(s.frame_kind);
        turn_pp.push(s.turn_pp);
        turn_idx.push(s.turn_idx);
        seat.push(s.seat);
        map_id.push(s.map_id);
        model_id.push(s.model_id);
        game_id.push(s.game_id);
        deal_seed.push(s.deal_seed);
        z_win_search.push(s.z_win_search);
        z_mgn_search.push(s.z_mgn_search);
        inc_aux_12.extend_from_slice(&s.inc_aux_12);
        inc_aux_valid.push(s.inc_aux_valid);
    }

    UnifiedSearchDrainBatch {
        batch_size: b,
        total_options,
        total_cands,
        pack_len,
        enc_cfg,
        enc_v20,
        enc_v21,
        v21_slabs,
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
        pi_prior,
        pi_imp,
        cand_q,
        cand_se_crn,
        cand_mask,
        cand_indices,
        cand_counts,
        q_root,
        chosen_idx,
        greedy_idx,
        was_searched,
        was_override,
        was_full_pcr,
        frame_kind,
        turn_pp,
        turn_idx,
        seat,
        map_id,
        model_id,
        game_id,
        deal_seed,
        z_win_search,
        z_mgn_search,
        inc_aux_12,
        inc_aux_valid,
    }
}

#[inline]
fn try_reserve_cap(counter: &AtomicUsize, cap: usize) -> bool {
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

struct SiblingLeafSnap {
    state: GameState,
    v_base: f32,
    sign: f32,
    opp_prior_w: f32,
    is_anchor1: bool,
}

struct ExitSample {
    state: GameState,
    options: Vec<ActionKey>,
    cand_q: Vec<f32>,
    cand_mask: Vec<u8>,
    prior_prob: Vec<f32>,
    chosen_idx: i32,
    greedy_idx: i32,
    was_searched: u8,
    was_override: u8,
    frame_kind: u8,
    turn_pp: u16,
    outcome_win: f32,
    outcome_mgn: f32,
    game_id: i32,
    deal_seed: u64,
    actor: u8,
    model_id: u8,
}

struct SiblingPair {
    leaf_a: GameState,
    leaf_b: GameState,
    q_a: f32,
    q_b: f32,
    v_base_a: f32,
    v_base_b: f32,
    sign_a: f32,
    sign_b: f32,
    turn_pp: u16,
    game_id: i32,
    deal_seed: u64,
    world_id: u32,
    n_common_worlds: u16,
}

/// Packed strictly-public strategic-frame ExIt batch drained from `MacroH2HRunner`.
pub struct ExitDrainBatch {
    pub batch_size: usize,
    pub total_options: usize,
    pub pack_len: usize,
    pub enc_cfg: EncodeConfig,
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
    pub cand_q: Vec<f32>,
    pub cand_mask: Vec<u8>,
    pub prior_prob: Vec<f32>,
    pub chosen_idx: Vec<i32>,
    pub greedy_idx: Vec<i32>,
    pub was_searched: Vec<u8>,
    pub was_override: Vec<u8>,
    pub frame_kind: Vec<u8>,
    pub turn_pp: Vec<u16>,
    pub outcome_win: Vec<f32>,
    pub outcome_mgn: Vec<f32>,
    pub game_id: Vec<i32>,
    pub deal_seed: Vec<u64>,
    pub actor: Vec<u8>,
    pub model_id: Vec<u8>,
}

/// Packed privileged paired-CRN sibling leaf batch drained from `MacroH2HRunner` (shared `pack_len`).
pub struct SiblingDrainBatch {
    pub num_pairs: usize,
    pub pack_len: usize,
    pub enc_cfg: EncodeConfig,
    pub leaf_a_scalars: Vec<f32>,
    pub leaf_a_context: Vec<i16>,
    pub leaf_a_packed_card_ids: Vec<i16>,
    pub leaf_a_packed_set_extras: Vec<f32>,
    pub leaf_a_packed_slot_kind: Vec<u8>,
    pub leaf_a_maps_dyn: Vec<u8>,
    pub leaf_a_maps_bid: Vec<i16>,
    pub leaf_a_priv_sets: Vec<i16>,
    pub leaf_a_priv_positions: Vec<f32>,
    pub leaf_a_priv_scalars: Vec<f32>,
    pub leaf_b_scalars: Vec<f32>,
    pub leaf_b_context: Vec<i16>,
    pub leaf_b_packed_card_ids: Vec<i16>,
    pub leaf_b_packed_set_extras: Vec<f32>,
    pub leaf_b_packed_slot_kind: Vec<u8>,
    pub leaf_b_maps_dyn: Vec<u8>,
    pub leaf_b_maps_bid: Vec<i16>,
    pub leaf_b_priv_sets: Vec<i16>,
    pub leaf_b_priv_positions: Vec<f32>,
    pub leaf_b_priv_scalars: Vec<f32>,
    pub q_a: Vec<f32>,
    pub q_b: Vec<f32>,
    pub v_base_a: Vec<f32>,
    pub v_base_b: Vec<f32>,
    pub sign_a: Vec<f32>,
    pub sign_b: Vec<f32>,
    pub turn_pp: Vec<u16>,
    pub game_id: Vec<i32>,
    pub deal_seed: Vec<u64>,
    pub world_id: Vec<u32>,
    pub n_common_worlds: Vec<u16>,
}

struct VSearchSample {
    state: GameState,
    pub_history: [f32; PUB_HISTORY_DIM],
    game_id: i32,
    deal_seed: u64,
    seat: u8,
    model_id: u8,
    turn_idx: u16,
    turn_pp: u16,
    breaks_done: u16,
    was_searched: u8,
    was_override: u8,
    dq_search: f32,
    chosen_idx: i32,
    z_win: f32,
    z_margin: f32,
    rem_turns: f32,
    rem_breaks: f32,
}

/// Packed privileged search-game trajectory batch drained from `MacroH2HRunner` for M2 `V_search`.
pub struct VSearchDrainBatch {
    pub batch_size: usize,
    pub pack_len: usize,
    pub enc_cfg: EncodeConfig,
    pub enc_v20: bool,
    pub v20_global: Vec<f32>,
    pub pub_history: Vec<f32>,
    pub scalars: Vec<f32>,
    pub context: Vec<i16>,
    pub packed_card_ids: Vec<i16>,
    pub packed_set_extras: Vec<f32>,
    pub packed_slot_kind: Vec<u8>,
    pub maps_dyn: Vec<u8>,
    pub maps_bid: Vec<i16>,
    pub priv_sets: Vec<i16>,
    pub priv_positions: Vec<f32>,
    pub priv_scalars: Vec<f32>,
    pub z_win: Vec<f32>,
    pub z_margin: Vec<f32>,
    pub rem_turns: Vec<f32>,
    pub rem_breaks: Vec<f32>,
    pub game_id: Vec<i32>,
    pub deal_seed: Vec<u64>,
    pub seat: Vec<u8>,
    pub model_id: Vec<u8>,
    pub turn_idx: Vec<u16>,
    pub turn_pp: Vec<u16>,
    pub breaks_done: Vec<u16>,
    pub was_searched: Vec<u8>,
    pub was_override: Vec<u8>,
    pub dq_search: Vec<f32>,
    pub chosen_idx: Vec<i32>,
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
pub(crate) fn state_scores_and_tiebreaks(state: &GameState) -> ([i32; N_PLAYERS], [u8; N_PLAYERS], usize) {
    let n = state.n_players();
    let mut sc = [0i32; N_PLAYERS];
    let mut tb = [0u8; N_PLAYERS];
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
pub(crate) fn terminal_value_weighted_centered(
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

pub(crate) fn log_softmax_and_probs(logits: &[f32]) -> (Vec<f32>, Vec<f32>) {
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
    // MacroSearch v5.0 diagnostics
    pub root_v_det_mean: Option<f32>,
    pub root_rem_turns_hat: Option<f32>,
    pub root_rem_breaks_hat: Option<f32>,
    pub root_proj_race_hat: Option<f32>,
    pub exact_post_crossing: bool,
    pub dynamic_endgame_triggered: bool,
    pub timed_out_stage: u8,
    pub build_dedup_removed: usize,
    pub break_align_extensions: u32,
    pub decided_fast_cut: bool,
    pub pre_break_boosted: bool,
    pub root_probed: bool,
    // Route 1 + Route 2 belief & S2 diagnostics
    pub root_belief_queried: bool,
    pub belief_final_weighted_worlds: u64,
    pub belief_hand_weighted_worlds: u64,
    pub root_s2_gap: Option<f32>,
    pub s2_worlds_chosen: u64,
    pub opp_intent_biased_replies: u64,
    // MacroSearch v6 M1 diagnostics
    pub v6_setup_funnels: u64,
    pub v6_action_draft_full_expansions: u64,
    pub v6_endgame_beam_decisions: u64,
    pub v6_endgame_beam_nodes: u64,
    pub v6_endgame_beam_terminals: u64,
    pub v6_cond_deepen_triggers: u64,
    // Upgraded MacroSearch v8 diagnostics
    pub macro_pac_early_stops: u64,
    pub macro_selective_3ply_triggers: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MacroPhase {
    NeedRootPolicy,
    NeedRootBelief,
    NeedRootProbe,
    NeedMacroSubPolicy,
    RolloutPolicy,
    LeafValue,
    BeamPolicy,
    BeamValue,
    Done,
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum BeamNodeStatus {
    NeedPolicy,
    Expanded,
    NeedLeafValue,
    Terminal(f32),
    Evaluated(f32),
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

struct BeamNode {
    world_idx: usize,
    world_id: u32,
    root_cand_pos: usize,
    state: GameState,
    history: Option<PublicHistoryTracker>,
    opts: Vec<ActionKey>,
    actor: u8,
    prior_prob: f32,
    turn_depth: usize,
    sub_steps: usize,
    sub_forked_this_turn: bool,
    status: BeamNodeStatus,
    children: SmallVec<[usize; 6]>,
}

struct RootProbeWorld {
    state: GameState,
    done: bool,
    v_det: f32,
    rem_turns: Option<f32>,
    rem_breaks: Option<f32>,
    proj_race: Option<f32>,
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
    break_align_extra: u16,
    score: Option<f32>,
}

/// Zero-leak CRN Multi-World Macro-Horizon Search (`v4.3` 2P / `v4.3-MP` 3P-4P) for ONE decision.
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
    // ---- MacroSearch v5.0 per-decision state & effective overrides ----
    root_probe_worlds: Vec<RootProbeWorld>,
    root_probed: bool,
    root_v_det_mean: Option<f32>,
    root_rem_turns_hat: Option<f32>,
    root_rem_breaks_hat: Option<f32>,
    root_proj_race_hat: Option<f32>,
    exact_post_crossing: bool,
    dynamic_endgame_triggered: bool,
    decided_fast_cut: bool,
    pre_break_boosted: bool,
    build_dedup_removed: usize,
    break_align_extensions: u32,
    timed_out_stage: u8,
    eff_expand_turn_macros: usize,
    eff_opp_reply_cands: usize,
    eff_opp_pikl_eta: f32,
    eff_opp_sub_fork: bool,
    eff_me_next_cands: usize,
    eff_me_sub_fork: bool,
    eff_verify_extra_worlds: usize,
    eff_verify_stage3_worlds: usize,
    eff_traj_val_weight: f32,
    eff_traj_val_weight2: f32,
    eff_soft_term_anchor_turns: u16,
    eff_halving_first_worlds: usize,
    search_start: Option<Instant>,
    elapsed_ms_override: Option<u32>,
    // Route 1 + Route 2 root belief & S2 state
    root_belief_queried: bool,
    pending_root_probe_after_belief: bool,
    root_opp_final_logw: Option<[f32; 17]>,
    root_opp_hand_logw: Option<[f32; 16]>,
    root_s2_gap: Option<f32>,
    root_opp_intent: Option<[f32; 5]>,
    root_pub_history: [f32; PUB_HISTORY_DIM],
    /// When `true`, `NeedRootPolicy` emits explicit `root_pub_history` while in-tree rollouts
    /// still advance `root_history` dynamically (`RT-68`: never freeze tree history!).
    override_root_pub_history: bool,
    /// Live root `PublicHistoryTracker` cloned & stepped inside rollout/sub-probe/beam branches
    /// whenever `cfg.collect_history == true` (`RT-04`/`RT-68`: zero frozen-root paradox, 100% H2H/Single parity!).
    root_history: Option<PublicHistoryTracker>,
    belief_final_weighted_worlds: u64,
    belief_hand_weighted_worlds: u64,
    s2_worlds_chosen: u64,
    opp_intent_biased_replies: u64,
    // Plan 3 opt-in paired-CRN sibling leaf snapshots (empty when OFF)
    record_sibling_leaves: bool,
    sibling_leaf_snaps: HashMap<(usize, u32), SiblingLeafSnap>,
    // M1 MacroSearch v6 per-decision state (all inert/empty when OFF)
    v6_setup_funnel_active: bool,
    v6_setup_funnel_stage2_done: bool,
    v6_setup_stage2_worlds: usize,
    v6_setup_funnel_triggered: bool,
    v6_action_draft_full_expanded: bool,
    v6_endgame_beam_used: bool,
    v6_endgame_beam_verified: bool,
    v6_endgame_beam_nodes: u64,
    v6_endgame_beam_terminals: u64,
    beam_nodes: Vec<BeamNode>,
    beam_root_children: Vec<(usize, u32, usize)>,
    /// Per-`(world_idx * m + root_cand_pos)` node count so `cpos=0` can NEVER starve sibling candidates!
    beam_cand_node_counts: Vec<usize>,
    beam_per_cand_max_nodes: usize,
    v6_cond_deepen_done: bool,
    v6_cond_deepen_triggered: bool,
    // MacroSearch v7 Turbo multi-fidelity Stage-0 screening state (all inert when screen_horizon_turns==0)
    screen_funnel_active: bool,
    screen_funnel_done: bool,
    main_h_turns: i32,
    main_k_worlds: usize,
    main_eff_traj_turn: i32,
    main_disable_eg_anchors: bool,
    main_eff_opp_reply_cands: usize,
    // Upgraded MacroSearch v8 per-decision state (100% inert when OFF)
    macro_pac_active_cands: Vec<usize>,
    macro_stage2_remaining: usize,
    macro_stage3_remaining: usize,
    macro_pac_early_stopped: bool,
    macro_selective_3ply_done: bool,
    macro_selective_3ply_triggered: bool,
    result: Option<MacroResult>,
}

impl MacroSearch {
    pub fn start(true_state: &GameState, root_options: Vec<ActionKey>, cfg: MacroConfig) -> Self {
        Self::start_inner(
            true_state.clone(),
            root_options,
            cfg,
            None,
            [0.0; PUB_HISTORY_DIM],
            None,
        )
    }

    /// Start a `MacroSearch` with optional Public-Info v2 `PublicKnowledgeTracker`.
    pub fn start_with_knowledge(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        data: &GameData,
    ) -> Self {
        Self::start_with_knowledge_and_history(
            true_state,
            root_options,
            cfg,
            knowledge,
            [0.0; PUB_HISTORY_DIM],
            data,
        )
    }

    /// Start a `MacroSearch` with optional Public-Info v2 `PublicKnowledgeTracker` and pre-encoded
    /// 128-dim strictly public opponent action history (`root_pub_history`).
    pub fn start_with_knowledge_and_history(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        root_pub_history: [f32; PUB_HISTORY_DIM],
        data: &GameData,
    ) -> Self {
        Self::start_with_knowledge_and_tracker(
            true_state,
            root_options,
            cfg,
            knowledge,
            root_pub_history,
            None,
            data,
        )
    }

    /// Start a `MacroSearch` with optional `PublicKnowledgeTracker`, root encoded history, AND live
    /// `PublicHistoryTracker` to advance dynamically across every in-tree rollout / sub-probe / beam step!
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_knowledge_and_tracker(
        true_state: &GameState,
        root_options: Vec<ActionKey>,
        mut cfg: MacroConfig,
        knowledge: Option<&PublicKnowledgeTracker>,
        root_pub_history: [f32; PUB_HISTORY_DIM],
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
        let kept_hist = if cfg.collect_history || cfg.enc_v21 {
            root_history.cloned()
        } else {
            None
        };
        if cfg.enc_v21 {
            cfg.collect_history = true;
            cfg.v18_housing = true;
        }
        Self::start_inner(
            root_copy,
            root_options,
            cfg,
            kept_pk,
            root_pub_history,
            kept_hist,
        )
    }

    fn start_inner(
        true_state: GameState,
        root_options: Vec<ActionKey>,
        mut cfg: MacroConfig,
        knowledge: Option<PublicKnowledgeTracker>,
        root_pub_history: [f32; PUB_HISTORY_DIM],
        root_history: Option<PublicHistoryTracker>,
    ) -> Self {
        let n_p = true_state.n_players();
        // Auto-clamp 2-player adversarial reply / follow-up branching when `n_players >= 3`
        // (preserving `expand_turn_macros`, which is 100% same-actor!).
        if n_p >= 3 {
            cfg.opp_reply_cands = 0;
            cfg.me_next_cands = 0;
            cfg.opp_pikl_eta = 0.0;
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
            Some(Instant::now())
        } else {
            None
        };
        let eff_expand_turn_macros = cfg.expand_turn_macros;
        let eff_opp_reply_cands = cfg.opp_reply_cands;
        let eff_opp_pikl_eta = cfg.opp_pikl_eta;
        let eff_opp_sub_fork = cfg.opp_sub_fork;
        let eff_me_next_cands = cfg.me_next_cands;
        let eff_me_sub_fork = cfg.me_sub_fork;
        let eff_verify_extra_worlds = cfg.verify_extra_worlds;
        let eff_verify_stage3_worlds = cfg.verify_stage3_worlds;
        let eff_traj_val_weight = cfg.traj_val_weight;
        let eff_traj_val_weight2 = cfg.traj_val_weight2;
        let eff_soft_term_anchor_turns = cfg.soft_term_anchor_turns;
        let eff_halving_first_worlds = cfg.halving_first_worlds;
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
            root_probe_worlds: Vec::new(),
            root_probed: false,
            root_v_det_mean: None,
            root_rem_turns_hat: None,
            root_rem_breaks_hat: None,
            root_proj_race_hat: None,
            exact_post_crossing: false,
            dynamic_endgame_triggered: false,
            decided_fast_cut: false,
            pre_break_boosted: false,
            build_dedup_removed: 0,
            break_align_extensions: 0,
            timed_out_stage: 0,
            eff_expand_turn_macros,
            eff_opp_reply_cands,
            eff_opp_pikl_eta,
            eff_opp_sub_fork,
            eff_me_next_cands,
            eff_me_sub_fork,
            eff_verify_extra_worlds,
            eff_verify_stage3_worlds,
            eff_traj_val_weight,
            eff_traj_val_weight2,
            eff_soft_term_anchor_turns,
            eff_halving_first_worlds,
            search_start,
            elapsed_ms_override: None,
            root_belief_queried: false,
            pending_root_probe_after_belief: false,
            root_opp_final_logw: None,
            root_opp_hand_logw: None,
            root_s2_gap: None,
            root_opp_intent: None,
            root_pub_history,
            override_root_pub_history: false,
            root_history,
            belief_final_weighted_worlds: 0,
            belief_hand_weighted_worlds: 0,
            s2_worlds_chosen: 0,
            opp_intent_biased_replies: 0,
            record_sibling_leaves: false,
            sibling_leaf_snaps: HashMap::new(),
            v6_setup_funnel_active: false,
            v6_setup_funnel_stage2_done: false,
            v6_setup_stage2_worlds: 0,
            v6_setup_funnel_triggered: false,
            v6_action_draft_full_expanded: false,
            v6_endgame_beam_used: false,
            v6_endgame_beam_verified: false,
            v6_endgame_beam_nodes: 0,
            v6_endgame_beam_terminals: 0,
            beam_nodes: Vec::new(),
            beam_root_children: Vec::new(),
            beam_cand_node_counts: Vec::new(),
            beam_per_cand_max_nodes: 2,
            v6_cond_deepen_done: false,
            v6_cond_deepen_triggered: false,
            screen_funnel_active: false,
            screen_funnel_done: false,
            main_h_turns: 0,
            main_k_worlds: 0,
            main_eff_traj_turn: 0,
            main_disable_eg_anchors: false,
            main_eff_opp_reply_cands: 0,
            macro_pac_active_cands: Vec::new(),
            macro_stage2_remaining: 0,
            macro_stage3_remaining: 0,
            macro_pac_early_stopped: false,
            macro_selective_3ply_done: false,
            macro_selective_3ply_triggered: false,
            result: None,
        }
    }

    /// Pure CRN-averaged `Q(chosen) - Q(greedy)` for M2 `V_search` diagnostics (`0.0` if unsearched).
    fn chosen_minus_greedy_q(&self, res: &MacroResult) -> f32 {
        if !res.searched {
            return 0.0;
        }
        let best_for = |target_root: usize| -> Option<f32> {
            let mut best_cnt = 0u32;
            let mut best_q = f32::NEG_INFINITY;
            for (pos, mc) in self.macro_cands.iter().enumerate() {
                if mc.root_idx != target_root {
                    continue;
                }
                let cnt = self.cand_cnts.get(pos).copied().unwrap_or(0);
                if cnt == 0 {
                    continue;
                }
                let q = self.cand_sums[pos] / (cnt as f32);
                if !q.is_finite() {
                    continue;
                }
                if cnt > best_cnt || (cnt == best_cnt && q > best_q) {
                    best_cnt = cnt;
                    best_q = q;
                }
            }
            if best_cnt > 0 { Some(best_q) } else { None }
        };
        match (best_for(res.chosen_idx), best_for(res.greedy_idx)) {
            (Some(qc), Some(qg)) => qc - qg,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn enable_sibling_leaf_capture(&mut self) {
        self.record_sibling_leaves = true;
    }

    #[inline]
    fn root_strategic_frame_code(&self) -> Option<u8> {
        self.true_state
            .stack
            .last()
            .and_then(strategic_frame_code)
    }

    /// Build a Plan 2 strategic-frame `ExitSample` from this finished search (both searched and
    /// skipped confirmation frames). Pure CRN-averaged `Q(idx)` per distinct searched `root_idx`.
    fn build_exit_sample(
        &self,
        res: &MacroResult,
        frame_kind: u8,
        game_id: i32,
        deal_seed: u64,
        model_id: u8,
    ) -> ExitSample {
        let n_opts = self.root_options.len();
        let mut cand_q = vec![f32::NAN; n_opts];
        let mut cand_mask = vec![0u8; n_opts];
        if res.searched {
            let mut best_cnt = vec![0u32; n_opts];
            for (pos, mc) in self.macro_cands.iter().enumerate() {
                let cnt = self.cand_cnts.get(pos).copied().unwrap_or(0);
                if cnt == 0 || mc.root_idx >= n_opts {
                    continue;
                }
                let q_mean = self.cand_sums[pos] / (cnt as f32);
                if !q_mean.is_finite() {
                    continue;
                }
                let r = mc.root_idx;
                if cand_mask[r] == 0
                    || cnt > best_cnt[r]
                    || (cnt == best_cnt[r] && q_mean > cand_q[r])
                {
                    best_cnt[r] = cnt;
                    cand_mask[r] = 1;
                    cand_q[r] = q_mean;
                }
            }
        }
        let prior_prob = if self.root_probs.len() == n_opts {
            self.root_probs.clone()
        } else {
            let u = 1.0f32 / (n_opts.max(1) as f32);
            vec![u; n_opts]
        };
        let turn_pp = self.true_state.players[self.actor as usize].turns_taken;
        ExitSample {
            state: self.true_state.clone(),
            options: self.root_options.clone(),
            cand_q,
            cand_mask,
            prior_prob,
            chosen_idx: res.chosen_idx as i32,
            greedy_idx: res.greedy_idx as i32,
            was_searched: u8::from(res.searched),
            was_override: u8::from(res.searched && res.chosen_idx != res.greedy_idx),
            frame_kind,
            turn_pp,
            outcome_win: f32::NAN,
            outcome_mgn: f32::NAN,
            game_id,
            deal_seed,
            actor: self.actor,
            model_id,
        }
    }

    /// Build a unified Arkos 2.2 `UnifiedSearchSample` capturing full-frame CRN `cand_q`,
    /// per-candidate paired-CRN `cand_se_crn`, KL-regularized Completed-Q `pi_imp`, and `q_root`.
    #[allow(clippy::too_many_arguments)]
    fn build_unified_sample(
        &self,
        res: &MacroResult,
        pub_history: [f32; PUB_HISTORY_DIM],
        history_tracker: Option<PublicHistoryTracker>,
        was_full_pcr: bool,
        beta_imp: f32,
        se_floor: f32,
        game_id: i32,
        deal_seed: u64,
        model_id: u8,
        decision_seq: u32,
    ) -> UnifiedSearchSample {
        let n_opts = self.root_options.len();
        let mut cand_q = vec![0.0f32; n_opts];
        let mut cand_se_crn = vec![0.0f32; n_opts];
        let mut cand_mask = vec![0u8; n_opts];
        let mut best_pos_for_root = vec![usize::MAX; n_opts];
        if res.searched {
            let mut best_cnt = vec![0u32; n_opts];
            for (pos, mc) in self.macro_cands.iter().enumerate() {
                let cnt = self.cand_cnts.get(pos).copied().unwrap_or(0);
                if cnt == 0 || mc.root_idx >= n_opts {
                    continue;
                }
                let q_mean = self.cand_sums[pos] / (cnt as f32);
                if !q_mean.is_finite() {
                    continue;
                }
                let r = mc.root_idx;
                if cand_mask[r] == 0
                    || cnt > best_cnt[r]
                    || (cnt == best_cnt[r] && q_mean > cand_q[r])
                {
                    best_cnt[r] = cnt;
                    cand_mask[r] = 1;
                    cand_q[r] = q_mean;
                    best_pos_for_root[r] = pos;
                }
            }
            let ref_pos = best_pos_for_root
                .get(res.chosen_idx)
                .copied()
                .unwrap_or(usize::MAX);
            for r in 0..n_opts {
                let pos = best_pos_for_root[r];
                if pos == usize::MAX {
                    continue;
                }
                let scores = &self.cand_world_scores[pos];
                let mut se_val = 0.0f32;
                if ref_pos != usize::MAX && ref_pos != pos {
                    let wa = &self.cand_world_ids[pos];
                    let wb = &self.cand_world_ids[ref_pos];
                    let sa = scores;
                    let sb = &self.cand_world_scores[ref_pos];
                    let (mut ia, mut ib) = (0usize, 0usize);
                    let mut diffs: SmallVec<[f64; 32]> = SmallVec::new();
                    while ia < wa.len() && ib < wb.len() {
                        match wa[ia].cmp(&wb[ib]) {
                            std::cmp::Ordering::Equal => {
                                diffs.push((sa[ia] - sb[ib]) as f64);
                                ia += 1;
                                ib += 1;
                            }
                            std::cmp::Ordering::Less => ia += 1,
                            std::cmp::Ordering::Greater => ib += 1,
                        }
                    }
                    if diffs.len() >= 2 {
                        let m = diffs.iter().sum::<f64>() / (diffs.len() as f64);
                        let var = diffs.iter().map(|d| (d - m) * (d - m)).sum::<f64>()
                            / ((diffs.len() - 1) as f64);
                        se_val = (var / (diffs.len() as f64)).sqrt() as f32;
                    }
                }
                if !se_val.is_finite() && scores.len() >= 2 {
                    let m = scores.iter().map(|&x| x as f64).sum::<f64>() / (scores.len() as f64);
                    let var = scores
                        .iter()
                        .map(|&x| {
                            let d = (x as f64) - m;
                            d * d
                        })
                        .sum::<f64>()
                        / ((scores.len() - 1) as f64);
                    se_val = (var / (scores.len() as f64)).sqrt() as f32;
                }
                if !se_val.is_finite() {
                    se_val = 0.0;
                }
                cand_se_crn[r] = se_val;
            }
        }
        let pi_prior = if self.root_probs.len() == n_opts {
            self.root_probs.clone()
        } else {
            let u = 1.0f32 / (n_opts.max(1) as f32);
            vec![u; n_opts]
        };
        let (pi_imp, q_root) = compute_completed_q_pi_imp(
            &pi_prior,
            &cand_q,
            &cand_mask,
            &cand_se_crn,
            beta_imp,
            se_floor,
        );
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
            history_tracker,
            options: self.root_options.clone(),
            pi_prior,
            pi_imp,
            cand_q,
            cand_se_crn,
            cand_mask,
            q_root,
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

    /// Compute exact paired-CRN `(mean_a, mean_b, n_common)` over the common `world_id` intersection
    /// of candidate positions `a` and `b`.
    fn paired_crn_means(&self, a: usize, b: usize) -> Option<(f32, f32, u16)> {
        let wa = &self.cand_world_ids[a];
        let wb = &self.cand_world_ids[b];
        let sa = &self.cand_world_scores[a];
        let sb = &self.cand_world_scores[b];
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut n = 0usize;
        while ia < wa.len() && ib < wb.len() {
            match wa[ia].cmp(&wb[ib]) {
                std::cmp::Ordering::Equal => {
                    sum_a += sa[ia] as f64;
                    sum_b += sb[ib] as f64;
                    n += 1;
                    ia += 1;
                    ib += 1;
                }
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
            }
        }
        if n == 0 {
            return None;
        }
        let ma = (sum_a / (n as f64)) as f32;
        let mb = (sum_b / (n as f64)) as f32;
        if !ma.is_finite() || !mb.is_finite() {
            return None;
        }
        Some((ma, mb, n.min(u16::MAX as usize) as u16))
    }

    /// Extract Plan 3 paired-CRN sibling leaf pairs `(leaf_a, leaf_b)` from distinct `root_idx`
    /// candidates sharing the EXACT same determinized world `w in 0..4` with `q_a - q_b >= 0.015`.
    fn extract_sibling_pairs(
        &self,
        game_id: i32,
        deal_seed: u64,
        max_pairs_per_search: usize,
        max_worlds_per_pair: usize,
    ) -> Vec<SiblingPair> {
        const MIN_Q_GAP: f32 = 0.015;
        let mut out = Vec::new();
        if !self.record_sibling_leaves
            || self.sibling_leaf_snaps.is_empty()
            || max_pairs_per_search == 0
            || max_worlds_per_pair == 0
        {
            return out;
        }
        // Pick best MacroCand representative per distinct root_idx (highest cnt, tie-break highest q_mean)
        let mut by_root: HashMap<usize, (usize, u32, f32)> = HashMap::new();
        for (pos, mc) in self.macro_cands.iter().enumerate() {
            let cnt = self.cand_cnts.get(pos).copied().unwrap_or(0);
            if cnt == 0 {
                continue;
            }
            let q = self.cand_sums[pos] / (cnt as f32);
            if !q.is_finite() {
                continue;
            }
            match by_root.get(&mc.root_idx).copied() {
                None => {
                    by_root.insert(mc.root_idx, (pos, cnt, q));
                }
                Some((_, pc, pq)) => {
                    if cnt > pc || (cnt == pc && q > pq) {
                        by_root.insert(mc.root_idx, (pos, cnt, q));
                    }
                }
            }
        }
        if by_root.len() < 2 {
            return out;
        }
        let mut reps: Vec<(usize, f32)> = by_root.into_values().map(|(pos, _, q)| (pos, q)).collect();
        reps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let turn_pp = self.true_state.players[self.actor as usize].turns_taken;
        let best_pos = reps[0].0;
        let w_cap = max_worlds_per_pair.clamp(1, 4);
        let mut emitted_cand_pairs = 0usize;
        for &(other_pos, _) in reps.iter().skip(1) {
            if emitted_cand_pairs >= max_pairs_per_search {
                break;
            }
            let Some((qa_raw, qb_raw, n_common)) = self.paired_crn_means(best_pos, other_pos) else {
                continue;
            };
            let (pa, pb, q_a, q_b) = if qa_raw >= qb_raw {
                (best_pos, other_pos, qa_raw, qb_raw)
            } else {
                (other_pos, best_pos, qb_raw, qa_raw)
            };
            if q_a - q_b < MIN_Q_GAP {
                continue;
            }
            let mut emitted_w = 0usize;
            for wid in 0u32..4u32 {
                if emitted_w >= w_cap {
                    break;
                }
                if let (Some(sa), Some(sb)) = (
                    self.sibling_leaf_snaps.get(&(pa, wid)),
                    self.sibling_leaf_snaps.get(&(pb, wid)),
                ) {
                    if sa.state.over || sb.state.over {
                        continue;
                    }
                    out.push(SiblingPair {
                        leaf_a: sa.state.clone(),
                        leaf_b: sb.state.clone(),
                        q_a,
                        q_b,
                        v_base_a: sa.v_base,
                        v_base_b: sb.v_base,
                        sign_a: sa.sign,
                        sign_b: sb.sign,
                        turn_pp,
                        game_id,
                        deal_seed,
                        world_id: wid,
                        n_common_worlds: n_common,
                    });
                    emitted_w += 1;
                }
            }
            if emitted_w > 0 {
                emitted_cand_pairs += 1;
            }
        }
        out
    }

    pub fn is_done(&self) -> bool {
        self.phase == MacroPhase::Done
    }

    pub fn take_result(&mut self) -> Option<MacroResult> {
        self.result.take()
    }

    #[inline]
    pub fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        self.elapsed_ms_override = ms;
    }

    #[inline]
    fn elapsed_ms(&self) -> u32 {
        if let Some(ms) = self.elapsed_ms_override {
            return ms;
        }
        self.search_start
            .map_or(0, |t| t.elapsed().as_millis().min(u32::MAX as u128) as u32)
    }

    #[inline]
    fn budget_exceeded(&self) -> bool {
        self.cfg.time_budget_ms > 0 && self.elapsed_ms() >= self.cfg.time_budget_ms
    }

    #[inline]
    fn learned_belief_weights(&self) -> Option<determinize::LearnedBeliefWeights<'_>> {
        if !self.cfg.use_learned_belief {
            return None;
        }
        let lb = determinize::LearnedBeliefWeights {
            opp_final_logw: self.root_opp_final_logw.as_ref(),
            final_temp: self.cfg.belief_final_temp,
            final_min_turn: self.cfg.belief_final_min_turn,
            opp_hand_tag_logw: self.root_opp_hand_logw.as_ref(),
            hand_beta: self.cfg.belief_hand_beta,
            hand_mode: self.cfg.belief_hand_mode,
        };
        if lb.is_active() {
            Some(lb)
        } else {
            None
        }
    }

    /// Unified root world determinizer (used by BOTH `NeedRootProbe` and `spawn_world_batch`).
    /// Strictly 0.00e+00 identical to legacy `v4.3`/`v5.0` when `use_learned_belief == false`.
    #[inline]
    fn determinize_world(&mut self, det_rng: &mut GameRng, data: &GameData) -> GameState {
        let learned = self.learned_belief_weights();
        let (w, fw, hw) = if self.cfg.use_public_info_v2 {
            if let Some(ref pk) = self.knowledge {
                determinize::constrained_determinize_v2_with_learned_belief_flags(
                    &self.true_state,
                    self.actor,
                    pk,
                    det_rng,
                    data,
                    self.cfg.belief_final_beta,
                    learned.as_ref(),
                )
            } else {
                determinize::determinize_with_learned_belief_flags(
                    &self.true_state,
                    self.actor,
                    det_rng,
                    data,
                    self.cfg.belief_final_beta,
                    learned.as_ref(),
                )
            }
        } else {
            determinize::determinize_with_learned_belief_flags(
                &self.true_state,
                self.actor,
                det_rng,
                data,
                self.cfg.belief_final_beta,
                learned.as_ref(),
            )
        };
        if fw {
            self.belief_final_weighted_worlds += 1;
        }
        if hw {
            self.belief_hand_weighted_worlds += 1;
        }
        w
    }

    #[inline]
    pub(crate) fn is_waiting_root_policy(&self) -> bool {
        self.phase == MacroPhase::NeedRootPolicy
    }

    #[inline]
    pub(crate) fn is_waiting_macro_sub_policy(&self) -> bool {
        self.phase == MacroPhase::NeedMacroSubPolicy
    }

    pub fn pending_kind(&self) -> Option<MacroBatchKind> {
        match self.phase {
            MacroPhase::NeedRootPolicy
            | MacroPhase::NeedMacroSubPolicy
            | MacroPhase::RolloutPolicy
            | MacroPhase::BeamPolicy => Some(MacroBatchKind::PolicyOnly),
            MacroPhase::NeedRootBelief => Some(MacroBatchKind::RootBelief),
            MacroPhase::NeedRootProbe | MacroPhase::LeafValue | MacroPhase::BeamValue => {
                Some(MacroBatchKind::ValueOnly)
            }
            MacroPhase::Done => None,
        }
    }

    #[inline]
    fn wants_root_belief(&self) -> bool {
        self.cfg.use_learned_belief
            || self.cfg.s2_adaptive_worlds
            || self.cfg.opp_intent_beta > 0.0
    }

    #[inline]
    pub fn set_override_root_pub_history(&mut self, v: bool) {
        self.override_root_pub_history = v;
    }

    #[inline]
    pub fn root_pub_history(&self) -> &[f32; PUB_HISTORY_DIM] {
        &self.root_pub_history
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_root_belief<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        out_hist: &mut Vec<f32>,
        cap: usize,
    ) {
        if self.phase == MacroPhase::NeedRootBelief
            && (out_items.is_empty() || out_items.len() < cap)
        {
            out_items.push((&self.true_state, empty_opts));
            out_targets.push((slot_idx, usize::MAX));
            out_counts.push(0);
            out_hist.extend_from_slice(&self.root_pub_history);
        }
    }

    #[inline]
    fn push_encoded_hist(
        &self,
        hist_opt: &Option<PublicHistoryTracker>,
        st: &GameState,
        opp_fallback: &[f32; PUB_HISTORY_DIM],
        out_hist: &mut Vec<f32>,
    ) {
        let st_actor = st.stack.last().map_or(self.actor, |f| f.player());
        if let Some(h) = hist_opt.as_ref() {
            let mut arr = [0.0f32; PUB_HISTORY_DIM];
            h.encode_for_actor(st_actor, st, &mut arr);
            out_hist.extend_from_slice(&arr);
        } else if st_actor == self.actor {
            out_hist.extend_from_slice(&self.root_pub_history);
        } else {
            out_hist.extend_from_slice(opp_fallback);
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
        let zeros = [0.0f32; PUB_HISTORY_DIM];
        self.collect_pending_policy_with_hist(
            slot_idx,
            out_items,
            out_targets,
            out_counts,
            None,
            &zeros,
            cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_policy_with_hist<'a>(
        &'a self,
        slot_idx: usize,
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        out_hist: Option<&mut Vec<f32>>,
        opp_fallback: &[f32; PUB_HISTORY_DIM],
        cap: usize,
    ) {
        self.collect_pending_policy_with_hist_and_trackers(
            slot_idx,
            out_items,
            out_targets,
            out_counts,
            out_hist,
            None,
            opp_fallback,
            cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_policy_with_hist_and_trackers<'a>(
        &'a self,
        slot_idx: usize,
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        mut out_hist: Option<&mut Vec<f32>>,
        mut out_trackers: Option<&mut Vec<Option<&'a PublicHistoryTracker>>>,
        opp_fallback: &[f32; PUB_HISTORY_DIM],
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
                    if let Some(ref mut oh) = out_hist {
                        if self.override_root_pub_history {
                            oh.extend_from_slice(&self.root_pub_history);
                        } else {
                            self.push_encoded_hist(&self.root_history, &self.true_state, opp_fallback, oh);
                        }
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
                        if let Some(ref mut oh) = out_hist {
                            self.push_encoded_hist(&pr.mid_history, &pr.mid_state, opp_fallback, oh);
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
                        if let Some(ref mut oh) = out_hist {
                            self.push_encoded_hist(&br.history, &br.state, opp_fallback, oh);
                        }
                    }
                }
            }
            MacroPhase::BeamPolicy => {
                for (ni, nd) in self.beam_nodes.iter().enumerate() {
                    if nd.status == BeamNodeStatus::NeedPolicy {
                        if !out_items.is_empty() && out_items.len() >= cap {
                            break;
                        }
                        out_items.push((&nd.state, nd.opts.as_slice()));
                        out_targets.push((slot_idx, ni));
                        out_counts.push(nd.opts.len());
                        if let Some(ref mut ot) = out_trackers {
                            ot.push(nd.history.as_ref());
                        }
                        if let Some(ref mut oh) = out_hist {
                            self.push_encoded_hist(&nd.history, &nd.state, opp_fallback, oh);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Signed KataGo Dynamic Score Center for a non-terminal leaf evaluated from `to_move(state)`.
    /// Matches terminal leaf `tanh((final_margin - root_vp_lead) / score_center_scale)` identically
    /// even when `apply_leaf_value` / `apply_beam_value` negates `-raw_val` for `to_move != actor` in 2P!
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
        let zeros = [0.0f32; PUB_HISTORY_DIM];
        self.collect_pending_value_with_hist(
            slot_idx,
            empty_opts,
            out_items,
            out_targets,
            out_counts,
            None,
            &zeros,
            out_score_centers,
            cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_value_with_hist<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        out_hist: Option<&mut Vec<f32>>,
        opp_fallback: &[f32; PUB_HISTORY_DIM],
        out_score_centers: &mut Vec<f32>,
        cap: usize,
    ) {
        self.collect_pending_value_with_hist_and_trackers(
            slot_idx,
            empty_opts,
            out_items,
            out_targets,
            out_counts,
            out_hist,
            None,
            opp_fallback,
            out_score_centers,
            cap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn collect_pending_value_with_hist_and_trackers<'a>(
        &'a self,
        slot_idx: usize,
        empty_opts: &'a [ActionKey],
        out_items: &mut Vec<(&'a GameState, &'a [ActionKey])>,
        out_targets: &mut Vec<(usize, usize)>,
        out_counts: &mut Vec<usize>,
        mut out_hist: Option<&mut Vec<f32>>,
        mut out_trackers: Option<&mut Vec<Option<&'a PublicHistoryTracker>>>,
        opp_fallback: &[f32; PUB_HISTORY_DIM],
        out_score_centers: &mut Vec<f32>,
        cap: usize,
    ) {
        if self.phase == MacroPhase::NeedRootProbe {
            for (pi, rp) in self.root_probe_worlds.iter().enumerate() {
                if !rp.done {
                    if !out_items.is_empty() && out_items.len() >= cap {
                        break;
                    }
                    out_items.push((&rp.state, empty_opts));
                    out_targets.push((slot_idx, pi));
                    out_counts.push(0);
                    if let Some(ref mut ot) = out_trackers {
                        ot.push(self.root_history.as_ref());
                    }
                    if let Some(ref mut oh) = out_hist {
                        self.push_encoded_hist(&self.root_history, &rp.state, opp_fallback, oh);
                    }
                    // Root decidedness probe measures absolute win-probability, never score-centered!
                    out_score_centers.push(0.0);
                }
            }
            return;
        }
        if self.phase == MacroPhase::BeamValue {
            for (ni, nd) in self.beam_nodes.iter().enumerate() {
                if nd.status == BeamNodeStatus::NeedLeafValue {
                    if !out_items.is_empty() && out_items.len() >= cap {
                        break;
                    }
                    out_items.push((&nd.state, empty_opts));
                    out_targets.push((slot_idx, ni));
                    out_counts.push(0);
                    if let Some(ref mut ot) = out_trackers {
                        ot.push(nd.history.as_ref());
                    }
                    if let Some(ref mut oh) = out_hist {
                        self.push_encoded_hist(&nd.history, &nd.state, opp_fallback, oh);
                    }
                    out_score_centers.push(self.nonterm_score_center_for(&nd.state));
                }
            }
            return;
        }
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
                if let Some(ref mut oh) = out_hist {
                    self.push_encoded_hist(&br.history, &br.state, opp_fallback, oh);
                }
                out_score_centers.push(self.nonterm_score_center_for(&br.state));
            }
        }
    }

    #[inline]
    fn blend_with_anchors(&self, base_v: f32, a1: Option<f32>, a2: Option<f32>) -> f32 {
        let w1 = if a1.is_some() {
            self.eff_traj_val_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w2 = if a2.is_some() {
            self.eff_traj_val_weight2.clamp(0.0, 1.0)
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
        // Exact terminal outcomes MUST return exact `tv` (0% stale anchor contamination)
        // whenever `terminal_anchor_mode >= 1` (never hijacked by `soft_term_anchor_turns`).
        if self.exact_post_crossing
            || self.root_end_triggered
            || self.cfg.terminal_anchor_mode >= 1
        {
            return tv;
        }
        if self.eff_soft_term_anchor_turns == 0 {
            return self.blend_with_anchors(tv, a1, a2);
        }
        // Legacy pre-Clean v4.3 Soft-Rao-Blackwell ramp (active ONLY when `terminal_anchor_mode == 0`
        // AND `soft_term_anchor_turns > 0`, e.g. `--legacy-soft-term-anchor-turns 2` for H2H reproduction).
        let denom = self.eff_soft_term_anchor_turns as f32;
        let w1 = if a1.is_some() && self.anchor1_turns > 0 {
            let post = (term_turns - self.anchor1_turns).max(0) as f32;
            self.eff_traj_val_weight.clamp(0.0, 1.0) * (post / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w2 = if a2.is_some() && self.anchor2_turns > 0 {
            let post = (term_turns - self.anchor2_turns).max(0) as f32;
            self.eff_traj_val_weight2.clamp(0.0, 1.0) * (post / denom).clamp(0.0, 1.0)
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
        let is_upg = matches!(
            self.true_state.stack.last(),
            Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
        );
        if !is_upg {
            return false;
        }
        if self.cfg.force_expand_all_upgrades {
            return true;
        }
        self.cfg.v5_first_upgrade_expand_all
            && self.true_state.players[self.actor as usize].upgrade_count() == 0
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
        self.greedy_idx = greedy;
        self.root_log_priors = log_p;
        self.root_probs = probs;

        let n_opts = self.root_options.len();
        let frame = self.true_state.stack.last();
        let is_open = frame.is_some_and(is_opening_frame);
        let is_trivial = frame.is_some_and(is_trivial_order_frame);
        let is_force_upg = self.is_force_upgrade_root();

        // Fast-exit strictly trivial / single-option frames before any root probe
        if n_opts <= 1 || (!is_force_upg && !is_open && is_trivial) {
            self.finish_greedy();
            return;
        }

        // Strict backward-compatibility gate: when neither `v5_aux_root_gating` nor `v5_adaptive_windows`
        // is enabled, NEVER enter `NeedRootProbe` and NEVER advance `det_rng` extra times!
        let need_root_probe = (self.cfg.v5_aux_root_gating || self.cfg.v5_adaptive_windows)
            && self.cfg.v5_root_probe_worlds > 0
            && !is_open
            && !is_force_upg
            && !(self.cfg.v5_exact_post_crossing && self.true_state.end_by.is_some())
            && self.cfg.frame_scope != 4;

        if need_root_probe {
            let p1 = self.root_probs[greedy];
            let upper_skip = self
                .cfg
                .endgame_skip_p1_thresh
                .max(self.cfg.turn_skip_p1_thresh)
                .max(self.cfg.skip_p1_thresh);
            let could_consider = frame.is_some_and(|f| {
                !is_trivial_order_frame(f)
                    && (should_consider_frame(f, self.cfg.frame_scope)
                        || macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh)
                        || self.cfg.v5_aux_root_gating)
            });
            if !could_consider || p1 >= upper_skip {
                self.finish_greedy();
                return;
            }
            if self.wants_root_belief() && !self.root_belief_queried {
                self.root_belief_queried = true;
                self.pending_root_probe_after_belief = true;
                self.phase = MacroPhase::NeedRootBelief;
                return;
            }
            self.spawn_root_probe_worlds(det_rng, data);
            return;
        }

        self.finalize_root_plan(det_rng, data);
    }

    fn spawn_root_probe_worlds(&mut self, det_rng: &mut GameRng, data: &GameData) {
        let k_probe = self.cfg.v5_root_probe_worlds.max(1);
        self.root_probe_worlds.clear();
        self.root_probe_worlds.reserve(k_probe);
        for _ in 0..k_probe {
            let w = self.determinize_world(det_rng, data);
            self.root_probe_worlds.push(RootProbeWorld {
                state: w,
                done: false,
                v_det: 0.0,
                rem_turns: None,
                rem_breaks: None,
                proj_race: None,
            });
        }
        self.root_probed = true;
        self.phase = MacroPhase::NeedRootProbe;
    }

    pub fn apply_root_belief(
        &mut self,
        opp_final_logw: Option<&[f32; 17]>,
        opp_hand_logw: Option<&[f32; 16]>,
        s2_gap: Option<f32>,
        opp_intent: Option<&[f32; 5]>,
        det_rng: &mut GameRng,
        data: &GameData,
    ) {
        debug_assert_eq!(self.phase, MacroPhase::NeedRootBelief);
        self.root_opp_final_logw = opp_final_logw.copied();
        self.root_opp_hand_logw = opp_hand_logw.copied();
        self.root_s2_gap = s2_gap.filter(|v| v.is_finite());
        self.root_opp_intent = opp_intent.copied();
        if self.pending_root_probe_after_belief {
            self.pending_root_probe_after_belief = false;
            self.spawn_root_probe_worlds(det_rng, data);
        } else {
            self.finalize_root_plan(det_rng, data);
        }
    }

    pub fn apply_root_probe_value(
        &mut self,
        probe_idx: usize,
        raw_val: f32,
        aux_rem_turns: Option<f32>,
        aux_rem_breaks: Option<f32>,
        aux_proj_race: Option<f32>,
    ) {
        debug_assert_eq!(self.phase, MacroPhase::NeedRootProbe);
        let rp = &mut self.root_probe_worlds[probe_idx];
        debug_assert!(!rp.done);
        rp.done = true;
        // Root probe states are determinized copies of `true_state` BEFORE stepping => `to_move == self.actor`.
        rp.v_det = raw_val;
        rp.rem_turns = aux_rem_turns.filter(|v| v.is_finite());
        rp.rem_breaks = aux_rem_breaks.filter(|v| v.is_finite());
        rp.proj_race = aux_proj_race.filter(|v| v.is_finite());
    }

    fn finalize_root_probe_and_plan(&mut self, det_rng: &mut GameRng, data: &GameData) {
        let n = self.root_probe_worlds.len().max(1) as f32;
        let v_sum: f32 = self.root_probe_worlds.iter().map(|r| r.v_det).sum();
        self.root_v_det_mean = Some(v_sum / n);

        let mut rt_sum = 0.0f32;
        let mut rt_cnt = 0u32;
        let mut rb_sum = 0.0f32;
        let mut rb_cnt = 0u32;
        let mut pr_sum = 0.0f32;
        let mut pr_cnt = 0u32;
        for r in &self.root_probe_worlds {
            if let Some(x) = r.rem_turns {
                rt_sum += x;
                rt_cnt += 1;
            }
            if let Some(x) = r.rem_breaks {
                rb_sum += x;
                rb_cnt += 1;
            }
            if let Some(x) = r.proj_race {
                pr_sum += x;
                pr_cnt += 1;
            }
        }
        if rt_cnt > 0 {
            self.root_rem_turns_hat = Some(rt_sum / rt_cnt as f32);
        }
        if rb_cnt > 0 {
            self.root_rem_breaks_hat = Some(rb_sum / rb_cnt as f32);
        }
        if pr_cnt > 0 {
            self.root_proj_race_hat = Some(pr_sum / pr_cnt as f32);
        }
        self.root_probe_worlds.clear();
        self.finalize_root_plan(det_rng, data);
    }

    fn finalize_root_plan(&mut self, det_rng: &mut GameRng, data: &GameData) {
        let greedy = self.greedy_idx;
        let n_opts = self.root_options.len();
        let frame = self.true_state.stack.last();
        let is_open = frame.is_some_and(is_opening_frame);
        let is_eg_static = macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh);
        let is_eg_dyn = !is_eg_static
            && self.cfg.v5_aux_root_gating
            && self.root_turns >= 12
            && (self
                .root_rem_turns_hat
                .is_some_and(|rt| rt <= self.cfg.v5_endgame_rem_turns_thresh)
                || self
                    .root_rem_breaks_hat
                    .is_some_and(|rb| rb <= self.cfg.v5_endgame_rem_breaks_thresh));
        if is_eg_dyn {
            self.dynamic_endgame_triggered = true;
        }
        let is_eg = is_eg_static || is_eg_dyn;
        let is_exact_pc = self.cfg.v5_exact_post_crossing && self.true_state.end_by.is_some();
        self.exact_post_crossing = is_exact_pc;

        let is_trivial = frame.is_some_and(is_trivial_order_frame);
        let is_turn_root = matches!(frame, Some(Frame::Turn { .. }));
        let is_build = matches!(frame, Some(Frame::ActBuild { .. }));
        let is_major = frame.is_some_and(is_major_action_frame);
        let is_discard_hand = matches!(frame, Some(Frame::DiscardHand { .. }));
        let is_upgrade_root = matches!(
            frame,
            Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
        );
        let is_discard_final = matches!(frame, Some(Frame::DiscardFinal { .. }));
        let is_midgame_sub =
            !is_open && !is_eg && !is_exact_pc && !is_turn_root && !is_upgrade_root && !is_discard_final;
        let is_force_upg = self.is_force_upgrade_root();
        let is_force_action_draft = self.cfg.v6_expand_all_action_draft
            && matches!(frame, Some(Frame::ActionDraft { .. }))
            && n_opts > 1;
        let is_setup_funnel = self.cfg.v6_setup_funnel
            && matches!(frame, Some(Frame::SetupKeep { .. }))
            && n_opts > 1;
        // M1.2 trigger reads ONLY public `end_by` and public `victory_points()` (0-bit Zero-Leak!)
        let max_public_vp = (0..self.true_state.n_players())
            .map(|i| self.true_state.players[i].victory_points())
            .max()
            .unwrap_or(-100);
        let is_v6_beam = self.cfg.v6_endgame_beam
            && !is_open
            && !is_trivial
            && (self.true_state.end_by.is_some() || max_public_vp >= self.cfg.v6_endgame_vp_trigger);

        let root_break_left = macro_break_left(&self.true_state);
        let has_rem_breaks = self.root_rem_breaks_hat.unwrap_or(1.0) >= 0.5;
        let is_pre_break = self.cfg.v5_adaptive_windows
            && !is_open
            && !is_eg
            && has_rem_breaks
            && root_break_left > 0
            && root_break_left <= self.cfg.v5_pre_break_thresh
            && (is_turn_root || is_major);

        let is_proj_race = self.cfg.v5_aux_root_gating
            && self
                .root_proj_race_hat
                .is_some_and(|pr| pr > self.cfg.v5_proj_race_thresh)
            && matches!(frame, Some(Frame::Turn { .. } | Frame::ActAssociation { .. }));

        let frame_ok = if self.cfg.frame_scope == 4 {
            matches!(
                frame,
                Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. })
            )
        } else {
            is_open
                || is_force_upg
                || is_force_action_draft
                || is_setup_funnel
                || (!is_trivial
                    && (is_eg
                        || is_v6_beam
                        || frame.is_some_and(|f| should_consider_frame(f, self.cfg.frame_scope))))
        };
        let p1 = self.root_probs[greedy];
        let skip_thresh = if is_open {
            0.995
        } else if is_eg || is_v6_beam || is_proj_race {
            self.cfg.endgame_skip_p1_thresh
        } else if is_discard_hand && self.cfg.discard_skip_p1_thresh > 0.0 {
            self.cfg.discard_skip_p1_thresh
        } else if self.cfg.v5_adaptive_windows && is_build && !is_pre_break {
            self.cfg.v5_build_skip_p1_thresh.min(self.cfg.skip_p1_thresh)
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
        let force_no_skip = is_force_upg || is_force_action_draft || is_setup_funnel;
        if n_opts <= 1
            || (!force_no_skip && (!frame_ok || (p1 >= skip_thresh && !has_unselected_rare_build)))
        {
            self.finish_greedy();
            return;
        }

        let mut max_c = if is_force_upg || is_force_action_draft {
            n_opts.max(2)
        } else if is_setup_funnel {
            self.cfg.v6_setup_stage1_cands.max(2).min(n_opts)
        } else if is_v6_beam {
            self.cfg
                .max_cands
                .max(self.cfg.v6_endgame_beam_width)
                .max(2)
        } else if is_exact_pc {
            self.cfg.v5_post_crossing_max_cands.max(2)
        } else if is_open {
            if self.cfg.v5_adaptive_windows {
                self.cfg.v5_opening_max_cands.max(2)
            } else {
                self.cfg.opening_max_cands.max(2)
            }
        } else {
            self.cfg.max_cands.max(2)
        };
        if is_proj_race && !force_no_skip {
            max_c = (max_c + 1).min(n_opts.max(2));
        }

        let mut cands: Vec<usize> = if is_force_upg || is_force_action_draft {
            let mut all: Vec<usize> = (0..n_opts).collect();
            all.sort_by(|&a, &b| {
                self.root_probs[b]
                    .total_cmp(&self.root_probs[a])
                    .then_with(|| a.cmp(&b))
            });
            all
        } else if is_setup_funnel {
            let mut all: Vec<usize> = (0..n_opts).collect();
            all.sort_by(|&a, &b| {
                self.root_probs[b]
                    .total_cmp(&self.root_probs[a])
                    .then_with(|| a.cmp(&b))
            });
            all.truncate(max_c);
            all
        } else if is_build {
            let b_per = self.cfg.build_per_bucket.max(1);
            if self.cfg.v5_build_top2_strat || self.cfg.v5_build_exact_dedup {
                let (sel, removed) = select_v5_build_candidates_k(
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
                self.build_dedup_removed = removed;
                sel
            } else {
                let per_bucket = self.cfg.build_per_bucket.max(1);
                let strat_cap = if per_bucket > 1 { n_opts } else { max_c };
                let strat = stratified_build_candidates_prior_merged(
                    &self.root_options,
                    &self.root_probs,
                    per_bucket,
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
        // MacroSearch v7 Turbo: adaptive relative-ratio & cumulative-mass candidate pruning
        // (strictly inert when both `cand_min_ratio <= 0.0` and `cand_cum_prob <= 0.0`, always keeps >= 2;
        // preserves appended rare special-build buckets 10/11 when `is_build`).
        if !force_no_skip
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

        // Route 1 + Route 2 + Plan 1: query root-only public BeliefNet / S2 / OppIntent ONLY for non-skipped nodes!
        if self.wants_root_belief() && !self.root_belief_queried {
            self.root_belief_queried = true;
            self.pending_root_probe_after_belief = false;
            self.phase = MacroPhase::NeedRootBelief;
            return;
        }

        // Base (K, H) selection + MacroSearch v5.0 phase-adaptive & exact-crossing overrides
        let (mut k_worlds, mut h_turns) = if is_exact_pc {
            (self.cfg.v5_post_crossing_worlds.max(1), 99)
        } else if is_open {
            if self.cfg.v5_adaptive_windows {
                (
                    self.cfg.v5_opening_worlds.max(1),
                    self.cfg.v5_opening_horizon_turns.max(1),
                )
            } else {
                (
                    self.cfg.opening_worlds.max(1),
                    self.cfg.opening_horizon_turns.max(1),
                )
            }
        } else if is_eg {
            if self.cfg.v5_adaptive_windows {
                (self.cfg.v5_precross_worlds.max(1), 99)
            } else {
                (
                    self.cfg.endgame_worlds.max(1),
                    self.cfg.endgame_horizon_turns.max(1),
                )
            }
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

        // Reset effective per-decision overrides to config defaults before applying window rules
        self.eff_expand_turn_macros = self.cfg.expand_turn_macros;
        self.eff_opp_reply_cands = if is_eg && self.cfg.endgame_opp_reply_cands >= 0 {
            self.cfg.endgame_opp_reply_cands as usize
        } else if is_midgame_sub && self.cfg.sub_opp_reply_cands >= 0 {
            self.cfg.sub_opp_reply_cands as usize
        } else {
            self.cfg.opp_reply_cands
        };
        self.eff_opp_pikl_eta = self.cfg.opp_pikl_eta;
        self.eff_opp_sub_fork = self.cfg.opp_sub_fork;
        self.eff_me_next_cands = self.cfg.me_next_cands;
        self.eff_me_sub_fork = self.cfg.me_sub_fork;

        self.eff_verify_extra_worlds = self.cfg.verify_extra_worlds;
        self.eff_verify_stage3_worlds = self.cfg.verify_stage3_worlds;
        self.eff_traj_val_weight = self.cfg.traj_val_weight;
        self.eff_traj_val_weight2 = self.cfg.traj_val_weight2;
        self.eff_soft_term_anchor_turns = self.cfg.soft_term_anchor_turns;

        // M1.1 ActionDraft full expansion (no halving)
        if is_force_action_draft {
            self.eff_halving_first_worlds = 0;
            self.v6_action_draft_full_expanded = true;
        }
        // M1.2 Near-Deterministic Multi-Ply Endgame Beam Solver (strictly inside determinized CRN worlds!)
        if is_v6_beam {
            self.start_endgame_beam(&cands, det_rng, data);
            return;
        }
        // M1.1 SetupKeep 2-Stage CRN Funnel (screens Top-stage1_cands at stage1_horizon, promotes Top-stage2_cands to deep H=28!)
        if is_setup_funnel {
            self.v6_setup_funnel_active = true;
            self.v6_setup_funnel_stage2_done = false;
            self.v6_setup_stage2_worlds = k_worlds.max(1);
            k_worlds = self.cfg.v6_setup_stage1_worlds.max(1);
            h_turns = self.cfg.v6_setup_stage1_horizon.max(1);
        }
        self.eff_halving_first_worlds = if is_force_action_draft || is_setup_funnel {
            0
        } else {
            self.cfg.halving_first_worlds
        };

        if is_exact_pc {
            // C2: Batched Exact 2-Ply Post-Crossing Expectimax (0 leaf value error!)
            self.eff_expand_turn_macros = self.cfg.v5_post_crossing_macro_sub;
            self.eff_opp_reply_cands = self.cfg.v5_post_crossing_opp_replies;
            self.eff_opp_pikl_eta = self.cfg.opp_pikl_eta.max(6.0);
            self.eff_me_next_cands = 0;
            self.eff_traj_val_weight = 0.0;
            self.eff_traj_val_weight2 = 0.0;
            self.eff_soft_term_anchor_turns = 0;
            self.eff_verify_extra_worlds = 0;
            self.eff_verify_stage3_worlds = 0;
            self.eff_halving_first_worlds = 0;
        } else if self.cfg.v5_adaptive_windows {
            if is_eg {
                // C1: Pre-Crossing Race
                self.eff_verify_extra_worlds = self.cfg.v5_precross_verify_worlds;
                self.eff_opp_reply_cands = self.eff_opp_reply_cands.max(self.cfg.v5_precross_opp_replies);
                self.eff_me_next_cands = self.eff_me_next_cands.max(self.cfg.v5_precross_me_next);
            } else if is_pre_break {
                // Window B: Pre-Break Critical Window (`break_left <= 3 && rem_breaks >= 0.5`)
                k_worlds = k_worlds.max(self.cfg.v5_pre_break_worlds.max(1));
                self.eff_opp_reply_cands = self.eff_opp_reply_cands.max(self.cfg.v5_pre_break_opp_replies);
                self.pre_break_boosted = true;
            } else if !is_open && !is_proj_race {
                // Zero-Leak Decided-Game Fast-Cut: strictly uses Stage-0 determinized mean `|E[V_world(det)]| > thresh`!
                if let Some(v_det) = self.root_v_det_mean {
                    if v_det.abs() > self.cfg.v5_decided_v_thresh {
                        k_worlds = k_worlds.min(self.cfg.v5_decided_worlds.max(2));
                        self.eff_verify_extra_worlds = 0;
                        self.eff_verify_stage3_worlds = 0;
                        self.decided_fast_cut = true;
                    }
                }
            }
        }

        // E1 Dynamic Horizon Clamping (midgame only, strictly zero-shaping)
        let mut eff_traj_turn = self.cfg.traj_val_turn;
        if self.cfg.v5_aux_root_gating && !is_eg && !is_open && !is_exact_pc {
            if let Some(rt) = self.root_rem_turns_hat {
                let dyn_h = (rt.ceil() as i32 + 2).clamp(10, h_turns.max(10));
                h_turns = dyn_h;
                if eff_traj_turn > 0 {
                    let half_rt = (0.5 * rt).floor() as i32;
                    if half_rt >= 4 {
                        eff_traj_turn = eff_traj_turn.min(half_rt);
                    }
                }
            }
        }

        self.target_turns = self.root_turns + h_turns;
        let disable_eg_anchors = is_exact_pc || (is_eg && self.cfg.terminal_anchor_mode == 2);
        self.anchor1_turns = if !disable_eg_anchors
            && eff_traj_turn > 0
            && self.eff_traj_val_weight > 0.0
            && eff_traj_turn < h_turns
        {
            self.root_turns + eff_traj_turn
        } else {
            0
        };
        self.anchor2_turns = if !disable_eg_anchors
            && self.cfg.traj_val_turn2 > 0
            && self.eff_traj_val_weight2 > 0.0
            && self.cfg.traj_val_turn2 < h_turns
            && self.cfg.traj_val_turn2 > eff_traj_turn
        {
            self.root_turns + self.cfg.traj_val_turn2
        } else {
            0
        };
        // Route 2 S2 Adaptive Stage-1 World Allocation based on public root uncertainty gap `|V_world - V_obs|`.
        if self.cfg.s2_adaptive_worlds {
            if let Some(gap) = self.root_s2_gap {
                if gap.is_finite() {
                    let lo = self.cfg.s2_gap_lo;
                    let hi = self.cfg.s2_gap_hi.max(lo + 1e-6);
                    let t = ((gap - lo) / (hi - lo)).clamp(0.0, 1.0);
                    let mult =
                        self.cfg.s2_lo_mult + t * (self.cfg.s2_hi_mult - self.cfg.s2_lo_mult);
                    let max_w = self
                        .cfg
                        .opening_worlds
                        .max(self.cfg.endgame_worlds)
                        .max(self.cfg.num_worlds.saturating_mul(2))
                        .max(8);
                    let min_w = 8usize.min(max_w);
                    k_worlds = ((k_worlds as f32) * mult).round().max(1.0) as usize;
                    k_worlds = k_worlds.clamp(min_w, max_w);
                }
            }
            self.s2_worlds_chosen = k_worlds as u64;
        }

        // Upgraded MacroSearch v8: opt-in frame-aware low-ROI trim & per-player `T >= min_turn` late boost
        // (100% inert when `macro_low_roi_worlds == 0` and `macro_late_boost_worlds == 0`).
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

        self.total_worlds_target = k_worlds;
        self.worlds_spawned = 0;
        self.stage = 0;
        self.screen_funnel_active = false;
        self.screen_funnel_done = false;
        self.main_h_turns = h_turns;
        self.main_k_worlds = k_worlds;
        self.main_eff_traj_turn = eff_traj_turn;
        self.main_disable_eg_anchors = disable_eg_anchors;
        self.main_eff_opp_reply_cands = self.eff_opp_reply_cands;

        let is_turn = matches!(frame, Some(Frame::Turn { .. }));
        if is_turn && self.eff_expand_turn_macros >= 2 {
            let orig_deck_len = self.true_state.deck.len();
            let orig_fdeck_len = self.true_state.final_deck.len();
            let mut probes: Vec<PendingSubProbe> = Vec::new();
            let mut direct: Vec<MacroCand> = Vec::new();
            for ci in cands {
                let mut probe = self.true_state.clone();
                let mut probe_hist = self.root_history.clone();
                step_with_opt_hist(&mut probe, &self.root_options[ci], &mut probe_hist, data);
                let next_opts = advance_forced_with_opt_hist(&mut probe, &mut probe_hist, data);
                let safe_det = !probe.over
                    && next_opts.len() >= 2
                    && engine::to_move(&probe) == self.actor
                    && probe.deck.len() == orig_deck_len
                    && probe.final_deck.len() == orig_fdeck_len
                    && probe.stack.last().is_some_and(|f| {
                        is_deterministic_macro_subframe(f)
                            || (self.cfg.semantic_sub_strat
                                && matches!(f, Frame::ActCards { .. })
                                && probe.break_by == self.true_state.break_by)
                    });
                if safe_det {
                    probes.push(PendingSubProbe {
                        root_idx: ci,
                        mid_state: probe,
                        mid_history: probe_hist,
                        mid_opts: next_opts,
                        done: false,
                    });
                } else {
                    direct.push(MacroCand {
                        root_idx: ci,
                        sub_opt: None,
                        prior_logp: self.root_log_priors[ci],
                    });
                }
            }
            if !probes.is_empty() {
                self.macro_cands = direct;
                self.sub_probes = probes;
                self.phase = MacroPhase::NeedMacroSubPolicy;
                return;
            }
            self.macro_cands = direct;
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

        let max_b = self.eff_expand_turn_macros;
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
        // MacroSearch v7 Turbo Multi-Fidelity Stage-0 Screening Funnel:
        // when `screen_horizon_turns` is strictly shorter than `main_h_turns`, screen all `m`
        // macro candidates at `screen_horizon_turns` (1-ply, zero anchors) on `screen_worlds` first,
        // then early-stop or reset accumulators & promote top-`screen_top_k` to full `main_h_turns`.
        let use_screen = !self.exact_post_crossing
            && !self.v6_setup_funnel_active
            && !self.v6_endgame_beam_used
            && !self.is_force_upgrade_root()
            && self.cfg.screen_horizon_turns > 0
            && self.cfg.screen_worlds > 0
            && self.cfg.screen_horizon_turns < self.main_h_turns
            && m >= 2
            && m > self.cfg.screen_top_k.max(2);
        if use_screen {
            self.screen_funnel_active = true;
            self.screen_funnel_done = false;
            self.target_turns = self.root_turns + self.cfg.screen_horizon_turns;
            self.anchor1_turns = 0;
            self.anchor2_turns = 0;
            self.eff_opp_reply_cands = 0;
            let k_screen = self.cfg.screen_worlds.max(1);
            self.total_worlds_target = k_screen;
            let active_positions: Vec<usize> = (0..m).collect();
            self.spawn_world_batch(k_screen, &active_positions, det_rng, data);
            return;
        }
        self.macro_pac_active_cands.clear();
        self.macro_stage2_remaining = 0;
        self.macro_stage3_remaining = 0;
        self.macro_pac_early_stopped = false;
        self.macro_selective_3ply_done = false;
        self.macro_selective_3ply_triggered = false;
        let k_worlds = self.total_worlds_target;
        let has_halving = self.eff_halving_first_worlds > 0
            && self.eff_halving_first_worlds < k_worlds
            && m > 2;
        let active_positions: Vec<usize> = (0..m).collect();
        if has_halving {
            let first_k = self.eff_halving_first_worlds;
            self.spawn_world_batch(first_k, &active_positions, det_rng, data);
        } else if self.cfg.macro_pac_t_stop > 0.0 && !self.v6_setup_funnel_active {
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
            let base = self.determinize_world(det_rng, data);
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
                let mut break_align_extra = 0u16;
                let allow_break_align =
                    !self.exact_post_crossing && self.root_rem_breaks_hat.unwrap_or(1.0) >= 0.5;
                let at_horizon = !is_term
                    && macro_total_turns(&st) >= self.target_turns
                    && is_horizon_turn(&st, self.actor)
                    && {
                        if should_extend_break_align(
                            &st,
                            &mut break_align_extra,
                            self.cfg.v5_break_align_max_extra_steps,
                            self.cfg.v5_break_align_thresh,
                            allow_break_align,
                        ) {
                            self.break_align_extensions += 1;
                            false
                        } else {
                            true
                        }
                    };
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
                    break_align_extra,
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
                let is_sub = self.eff_opp_sub_fork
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

        let mut biased_opp_logits: Option<Vec<f32>> = None;
        if opp_check > 0 {
            if opp_check == 1
                && self.cfg.opp_intent_beta > 0.0
                && macro_total_turns(&self.branches[branch_idx].state) <= self.root_turns + 2
            {
                if let Some(intent) = self.root_opp_intent {
                    let mut legal_kinds = [false; 5];
                    for opt in &self.branches[branch_idx].opts {
                        if let ActionKey::Act { action, .. } = *opt {
                            legal_kinds[action.idx()] = true;
                        }
                    }
                    let mut sum_i = 0.0f32;
                    let mut cnt_i = 0usize;
                    for k in 0..5 {
                        if legal_kinds[k] && intent[k].is_finite() {
                            sum_i += intent[k];
                            cnt_i += 1;
                        }
                    }
                    if cnt_i >= 2 {
                        let mean_i = sum_i / (cnt_i as f32);
                        let mut biased = logits.to_vec();
                        let mut any_applied = false;
                        for (opt, l) in self.branches[branch_idx]
                            .opts
                            .iter()
                            .zip(biased.iter_mut())
                        {
                            if let ActionKey::Act { action, .. } = *opt {
                                let iv = intent[action.idx()];
                                if iv.is_finite() {
                                    let delta = (self.cfg.opp_intent_beta * (iv - mean_i))
                                        .clamp(-1.5, 1.5);
                                    *l += delta;
                                    any_applied = true;
                                }
                            }
                        }
                        if any_applied {
                            self.opp_intent_biased_replies += 1;
                            biased_opp_logits = Some(biased);
                        }
                    }
                }
            }
            let eff_opp_logits = biased_opp_logits.as_deref().unwrap_or(logits);
            let (_, probs) = log_softmax_and_probs(eff_opp_logits);
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let p1 = probs[order[0]];
            let sub_thresh = if self.exact_post_crossing {
                0.995
            } else if opp_check == 2 {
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
                let reply_floor = if self.exact_post_crossing { 0.02 } else { 0.08 };
                let mut replies: Vec<usize> = order
                    .iter()
                    .copied()
                    .take(max_r)
                    .filter(|&i| probs[i] >= reply_floor)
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
                        break_align_extra: 0,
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
            } else if (opp_check == 1 && !self.eff_opp_sub_fork) || opp_check == 2 {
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
                let is_sub = self.eff_me_sub_fork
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
                        break_align_extra: 0,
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
            } else if (me_check == 1 && !self.eff_me_sub_fork) || me_check == 2 {
                self.branches[branch_idx].me_forked = true;
            }
        }

        // Standard single rollout step
        let chosen = {
            let br = &mut self.branches[branch_idx];
            debug_assert!(!br.rollout_done && br.pending_anchor == 0);
            let step_logits = biased_opp_logits.as_deref().unwrap_or(logits);
            pick_rollout_action(step_logits, self.cfg.rollout_temp, &mut br.state.rng)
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
        let actor = self.actor;
        let mgn_w = self.cfg.term_mgn_w;
        let dyn_center = self.cfg.dynamic_score_center;
        let score_center = self.root_vp_lead;
        let score_scale = self.cfg.score_center_scale;
        let allow_break_align =
            !self.exact_post_crossing && self.root_rem_breaks_hat.unwrap_or(1.0) >= 0.5;
        let ba_max = self.cfg.v5_break_align_max_extra_steps;
        let ba_thresh = self.cfg.v5_break_align_thresh;
        let skip_triv = self.cfg.rollout_skip_trivial_frames;
        let (is_over, tv, term_turns, a1, a2, aligned_ext) = {
            let br = &mut self.branches[branch_idx];
            let next_opts = advance_rollout_forced(&mut br.state, &mut br.history, data, skip_triv);
            let mut ext = 0u32;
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
                    0,
                )
            } else if br.steps >= max_steps
                || (macro_total_turns(&br.state) >= target_turns
                    && is_horizon_turn(&br.state, actor)
                    && {
                        if should_extend_break_align(
                            &br.state,
                            &mut br.break_align_extra,
                            ba_max,
                            ba_thresh,
                            allow_break_align,
                        ) {
                            ext = 1;
                            false
                        } else {
                            true
                        }
                    })
            {
                br.opts.clear();
                br.rollout_done = true;
                canonicalize_multiseat_leaf(&mut br.state, actor);
                (false, 0.0, 0, None, None, ext)
            } else {
                br.opts = next_opts;
                let cur_t = macro_total_turns(&br.state);
                let is_t = is_horizon_turn(&br.state, actor);
                if is_t && a1_turns > 0 && br.anchor1.is_none() && cur_t >= a1_turns {
                    br.pending_anchor = 1;
                } else if is_t && a2_turns > 0 && br.anchor2.is_none() && cur_t >= a2_turns {
                    br.pending_anchor = 2;
                }
                (false, 0.0, 0, None, None, ext)
            }
        };
        self.break_align_extensions += aligned_ext;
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
        let allow_break_align =
            !self.exact_post_crossing && self.root_rem_breaks_hat.unwrap_or(1.0) >= 0.5;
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
                && is_horizon_turn(&br.state, self.actor)
                && {
                    if should_extend_break_align(
                        &br.state,
                        &mut br.break_align_extra,
                        self.cfg.v5_break_align_max_extra_steps,
                        self.cfg.v5_break_align_thresh,
                        allow_break_align,
                    ) {
                        self.break_align_extensions += 1;
                        false
                    } else {
                        true
                    }
                })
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
        let (pend, leaf_actor, end_by_some, a1, a2, is_over, cpos, wid, opp_w) = {
            let br = &self.branches[branch_idx];
            (
                br.pending_anchor,
                engine::to_move(&br.state),
                br.state.end_by.is_some(),
                br.anchor1,
                br.anchor2,
                br.state.over,
                br.cand_pos,
                br.world_id,
                br.opp_prior_w,
            )
        };
        let sign = if leaf_actor == self.actor {
            1.0f32
        } else {
            -1.0f32
        };
        let nv = if leaf_actor == self.actor {
            raw_val
        } else {
            // Only reachable in 2P (zero-sum symmetric); 3P/4P always evaluate from `self.actor`!
            debug_assert_eq!(self.true_state.n_players(), 2);
            -raw_val
        };
        if self.record_sibling_leaves
            && !is_over
            && wid < 4
            && (pend == 0 || pend == 1)
            && nv.is_finite()
        {
            let is_anchor1 = pend == 1;
            let key = (cpos, wid);
            let should_store = match self.sibling_leaf_snaps.get(&key) {
                None => true,
                Some(prev) => {
                    (!prev.is_anchor1 && is_anchor1)
                        || (prev.is_anchor1 == is_anchor1 && opp_w > prev.opp_prior_w)
                }
            };
            if should_store {
                self.sibling_leaf_snaps.insert(
                    key,
                    SiblingLeafSnap {
                        state: self.branches[branch_idx].state.clone(),
                        v_base: nv,
                        sign,
                        opp_prior_w: opp_w,
                        is_anchor1,
                    },
                );
            }
        }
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


    // ========================================================================
    // M1.2 Near-Deterministic Multi-Ply Endgame Beam Solver (0-bit Zero-Leak)
    // ========================================================================
    fn start_endgame_beam(&mut self, cands: &[usize], det_rng: &mut GameRng, data: &GameData) {
        self.macro_cands.clear();
        for &ci in cands {
            self.macro_cands.push(MacroCand {
                root_idx: ci,
                sub_opt: None,
                prior_logp: self.root_log_priors[ci],
            });
        }
        let m = self.macro_cands.len();
        let k_beam = self.cfg.v6_endgame_worlds.max(1);

        self.cand_sums = vec![0.0f32; m];
        self.cand_cnts = vec![0u32; m];
        self.cand_world_scores = (0..m).map(|_| Vec::with_capacity(k_beam)).collect();
        self.cand_world_ids = (0..m).map(|_| Vec::with_capacity(k_beam)).collect();
        self.next_world_id = 0;
        self.race_pool.clear();
        self.race_rounds = 0;
        self.branches.clear();
        self.pending_forks.clear();
        self.v6_endgame_beam_used = true;
        self.v6_endgame_beam_verified = false;
        self.v6_endgame_beam_nodes = 0;
        self.v6_endgame_beam_terminals = 0;
        self.exact_post_crossing = self.true_state.end_by.is_some();

        let all_cands: Vec<usize> = (0..m).collect();
        self.spawn_beam_worlds(k_beam, &all_cands, det_rng, data);
        self.advance_beam_phase(det_rng, data);
    }

    fn spawn_beam_worlds(
        &mut self,
        k_beam: usize,
        active_cands: &[usize],
        det_rng: &mut GameRng,
        data: &GameData,
    ) {
        let m = self.macro_cands.len();
        let n_active = active_cands.len().max(1);
        let max_depth = self.cfg.v6_endgame_beam_depth.max(1);
        let total_max_nodes = self.cfg.v6_endgame_max_nodes.max(n_active.saturating_mul(2));
        // Fair per-root-candidate node quota inside each determinized world so `cpos=0` can NEVER
        // exhaust the world budget and starve sibling root candidates!
        let per_cand_max = (total_max_nodes / n_active).max(2);
        self.beam_per_cand_max_nodes = per_cand_max;

        self.beam_nodes.clear();
        self.beam_root_children.clear();
        self.beam_cand_node_counts = vec![0usize; k_beam * m];

        self.beam_nodes.reserve(k_beam * n_active * 4);
        self.beam_root_children.reserve(k_beam * n_active);

        for w in 0..k_beam {
            let wid = self.next_world_id;
            self.next_world_id += 1;
            let base = self.determinize_world(det_rng, data);
            for &cpos in active_cands {
                let mc_root_idx = self.macro_cands[cpos].root_idx;
                let mut st = base.clone();
                let mut nd_hist = self.root_history.clone();
                step_with_opt_hist(&mut st, &self.root_options[mc_root_idx], &mut nd_hist, data);
                let opts = advance_forced_with_opt_hist(&mut st, &mut nd_hist, data);
                let is_term = st.over || opts.is_empty();
                let next_td = usize::from(macro_total_turns(&st) > self.root_turns);
                let status = if is_term {
                    self.v6_endgame_beam_terminals += 1;
                    self.terminal_leaves += 1;
                    self.total_leaves += 1;
                    BeamNodeStatus::Terminal(self.eval_terminal_value(&st))
                } else if next_td >= max_depth || per_cand_max <= 1 {
                    canonicalize_multiseat_leaf(&mut st, self.actor);
                    BeamNodeStatus::NeedLeafValue
                } else {
                    BeamNodeStatus::NeedPolicy
                };
                let actor = if st.over {
                    self.actor
                } else {
                    engine::to_move(&st)
                };
                let ni = self.beam_nodes.len();
                self.beam_nodes.push(BeamNode {
                    world_idx: w,
                    world_id: wid,
                    root_cand_pos: cpos,
                    state: st,
                    history: nd_hist,
                    opts: if status == BeamNodeStatus::NeedPolicy {
                        opts
                    } else {
                        Vec::new()
                    },
                    actor,
                    prior_prob: 1.0,
                    turn_depth: next_td,
                    sub_steps: 1,
                    sub_forked_this_turn: false,
                    status,
                    children: SmallVec::new(),
                });
                self.beam_root_children.push((cpos, wid, ni));
                self.beam_cand_node_counts[w * m + cpos] = 1;
                self.v6_endgame_beam_nodes += 1;
            }
        }
    }

    pub fn apply_beam_policy(&mut self, node_idx: usize, logits: &[f32], data: &GameData) {
        const MAX_BEAM_SUBSTEPS: usize = 40;
        debug_assert_eq!(self.phase, MacroPhase::BeamPolicy);
        if self.beam_nodes[node_idx].status != BeamNodeStatus::NeedPolicy {
            return;
        }
        let w = self.beam_nodes[node_idx].world_idx;
        let wid = self.beam_nodes[node_idx].world_id;
        let cpos = self.beam_nodes[node_idx].root_cand_pos;
        let cur_td = self.beam_nodes[node_idx].turn_depth;
        let cur_sub = self.beam_nodes[node_idx].sub_steps;
        let sub_forked = self.beam_nodes[node_idx].sub_forked_this_turn;
        let cur_turns = macro_total_turns(&self.beam_nodes[node_idx].state);
        let max_depth = self.cfg.v6_endgame_beam_depth.max(1);
        let per_cand_max = self.beam_per_cand_max_nodes.max(2);
        let slot = w * self.macro_cands.len() + cpos;
        let avail = per_cand_max.saturating_sub(self.beam_cand_node_counts[slot]);
        if avail == 0 || cur_td >= max_depth || cur_sub >= MAX_BEAM_SUBSTEPS || logits.is_empty() {
            let actor = self.actor;
            let nd = &mut self.beam_nodes[node_idx];
            nd.opts.clear();
            canonicalize_multiseat_leaf(&mut nd.state, actor);
            nd.status = BeamNodeStatus::NeedLeafValue;
            return;
        }

        let (_, probs) = log_softmax_and_probs(logits);
        let frame = self.beam_nodes[node_idx].state.stack.last();
        let is_turn = matches!(frame, Some(Frame::Turn { .. }));
        let is_build = matches!(frame, Some(Frame::ActBuild { .. }));
        let is_trivial = frame.is_some_and(is_trivial_order_frame);
        let is_major = frame.is_some_and(is_major_action_frame)
            || matches!(frame, Some(Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. }));

        let mut order: Vec<usize> = if is_build {
            stratified_build_candidates_prior_merged(
                &self.beam_nodes[node_idx].opts,
                &probs,
                self.cfg.build_per_bucket.max(1),
                self.cfg.v6_endgame_beam_width.clamp(1, 6),
            )
        } else {
            let mut o: Vec<usize> = (0..probs.len()).collect();
            o.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            o
        };
        if order.is_empty() {
            let actor = self.actor;
            let nd = &mut self.beam_nodes[node_idx];
            nd.opts.clear();
            canonicalize_multiseat_leaf(&mut nd.state, actor);
            nd.status = BeamNodeStatus::NeedLeafValue;
            return;
        }
        let p1 = probs[order[0]];
        let want_k = if is_trivial {
            1
        } else if is_turn {
            if p1 >= 0.96 {
                1
            } else {
                self.cfg.v6_endgame_beam_width.max(1)
            }
        } else if is_major && !sub_forked && p1 < 0.85 {
            self.cfg.v6_endgame_beam_width.clamp(1, 2)
        } else {
            1
        };
        let cap_k = want_k.min(avail).min(order.len()).max(1);
        let mut chosen: Vec<usize> = if cap_k == 1 {
            vec![order[0]]
        } else {
            let mut f: Vec<usize> = order
                .iter()
                .copied()
                .take(cap_k)
                .filter(|&i| probs[i] >= 0.04)
                .collect();
            if f.len() < 2.min(cap_k) {
                f = order.drain(..2.min(cap_k)).collect();
            }
            f
        };
        chosen.truncate(avail.min(6));
        if chosen.is_empty() {
            let actor = self.actor;
            let nd = &mut self.beam_nodes[node_idx];
            nd.opts.clear();
            canonicalize_multiseat_leaf(&mut nd.state, actor);
            nd.status = BeamNodeStatus::NeedLeafValue;
            return;
        }

        let p_sum: f32 = chosen.iter().map(|&i| probs[i]).sum::<f32>().max(1e-8);
        let parent_state = self.beam_nodes[node_idx].state.clone();
        let parent_hist = self.beam_nodes[node_idx].history.clone();
        let parent_opts = std::mem::take(&mut self.beam_nodes[node_idx].opts);
        let mut child_indices: SmallVec<[usize; 6]> = SmallVec::new();
        let child_sub_forked_base = (!is_turn && chosen.len() > 1) || sub_forked;

        for ci in chosen {
            let mut st = parent_state.clone();
            let mut child_hist = parent_hist.clone();
            step_with_opt_hist(&mut st, &parent_opts[ci], &mut child_hist, data);
            self.rollout_steps_sum += 1;
            let opts = advance_forced_with_opt_hist(&mut st, &mut child_hist, data);
            let is_term = st.over || opts.is_empty();
            let advanced_turn = macro_total_turns(&st) > cur_turns;
            let next_td = cur_td + usize::from(advanced_turn);
            let next_sub = cur_sub + 1;
            let next_sub_forked = if advanced_turn {
                false
            } else {
                child_sub_forked_base
            };
            let c_after = self.beam_cand_node_counts[slot] + 1;
            let status = if is_term {
                self.v6_endgame_beam_terminals += 1;
                self.terminal_leaves += 1;
                self.total_leaves += 1;
                BeamNodeStatus::Terminal(self.eval_terminal_value(&st))
            } else if next_td >= max_depth || next_sub >= MAX_BEAM_SUBSTEPS || c_after >= per_cand_max
            {
                canonicalize_multiseat_leaf(&mut st, self.actor);
                BeamNodeStatus::NeedLeafValue
            } else {
                BeamNodeStatus::NeedPolicy
            };
            let actor = if st.over {
                self.actor
            } else {
                engine::to_move(&st)
            };
            let child_idx = self.beam_nodes.len();
            self.beam_nodes.push(BeamNode {
                world_idx: w,
                world_id: wid,
                root_cand_pos: cpos,
                state: st,
                history: child_hist,
                opts: if status == BeamNodeStatus::NeedPolicy {
                    opts
                } else {
                    Vec::new()
                },
                actor,
                prior_prob: (probs[ci] / p_sum).max(1e-6),
                turn_depth: next_td,
                sub_steps: next_sub,
                sub_forked_this_turn: next_sub_forked,
                status,
                children: SmallVec::new(),
            });
            child_indices.push(child_idx);
            self.beam_cand_node_counts[slot] = c_after;
            self.v6_endgame_beam_nodes += 1;
        }
        self.beam_nodes[node_idx].children = child_indices;
        self.beam_nodes[node_idx].status = BeamNodeStatus::Expanded;
    }

    pub fn apply_beam_value(&mut self, node_idx: usize, raw_val: f32) {
        debug_assert_eq!(self.phase, MacroPhase::BeamValue);
        let nd = &mut self.beam_nodes[node_idx];
        debug_assert_eq!(nd.status, BeamNodeStatus::NeedLeafValue);
        let leaf_actor = if nd.state.over {
            self.actor
        } else {
            engine::to_move(&nd.state)
        };
        let sign = if leaf_actor == self.actor {
            1.0f32
        } else {
            -1.0f32
        };
        let nv = if leaf_actor == self.actor {
            raw_val
        } else {
            debug_assert_eq!(self.true_state.n_players(), 2);
            -raw_val
        };
        if self.record_sibling_leaves && !nd.state.over && nd.world_id < 4 && nv.is_finite() {
            let key = (nd.root_cand_pos, nd.world_id);
            self.sibling_leaf_snaps.entry(key).or_insert_with(|| SiblingLeafSnap {
                state: nd.state.clone(),
                v_base: nv,
                sign,
                opp_prior_w: nd.prior_prob,
                is_anchor1: false,
            });
        }
        nd.status = BeamNodeStatus::Evaluated(nv);
        self.total_leaves += 1;
    }

    fn advance_beam_phase(&mut self, det_rng: &mut GameRng, data: &GameData) {
        let has_need_policy = self
            .beam_nodes
            .iter()
            .any(|n| n.status == BeamNodeStatus::NeedPolicy);
        if has_need_policy {
            if self.budget_exceeded() {
                self.timed_out_stage = 1;
                let actor = self.actor;
                for nd in &mut self.beam_nodes {
                    if nd.status == BeamNodeStatus::NeedPolicy {
                        nd.opts.clear();
                        canonicalize_multiseat_leaf(&mut nd.state, actor);
                        nd.status = BeamNodeStatus::NeedLeafValue;
                    }
                }
            } else {
                self.phase = MacroPhase::BeamPolicy;
                return;
            }
        }
        if self
            .beam_nodes
            .iter()
            .any(|n| n.status == BeamNodeStatus::NeedLeafValue)
        {
            self.phase = MacroPhase::BeamValue;
            return;
        }
        self.finish_endgame_beam(det_rng, data);
    }

    fn finish_endgame_beam(&mut self, det_rng: &mut GameRng, data: &GameData) {
        let n = self.beam_nodes.len();
        let mut vals = vec![0.0f32; n];
        let eta = self.eff_opp_pikl_eta.max(6.0);
        // Guaranteed topological bottom-up because every child_idx > parent_idx!
        for i in (0..n).rev() {
            match self.beam_nodes[i].status {
                BeamNodeStatus::Terminal(v) | BeamNodeStatus::Evaluated(v) => {
                    vals[i] = v;
                }
                BeamNodeStatus::Expanded => {
                    let ch = &self.beam_nodes[i].children;
                    if ch.is_empty() {
                        vals[i] = 0.0;
                    } else if ch.len() == 1 {
                        vals[i] = vals[ch[0]];
                    } else if self.beam_nodes[i].actor == self.actor {
                        let mut best = f32::NEG_INFINITY;
                        for &c in ch {
                            if vals[c] > best {
                                best = vals[c];
                            }
                        }
                        vals[i] = best;
                    } else {
                        let replies: SmallVec<[(f32, f32); 6]> = ch
                            .iter()
                            .map(|&c| (self.beam_nodes[c].prior_prob, vals[c]))
                            .collect();
                        vals[i] = pikl_soft_min_opp(&replies, eta);
                    }
                }
                BeamNodeStatus::NeedPolicy | BeamNodeStatus::NeedLeafValue => {
                    debug_assert!(false, "unfinished beam node at backup");
                }
            }
        }
        for &(cpos, wid, ni) in &self.beam_root_children {
            let v = vals[ni];
            self.cand_sums[cpos] += v;
            self.cand_cnts[cpos] += 1;
            self.cand_world_scores[cpos].push(v);
            self.cand_world_ids[cpos].push(wid);
        }
        self.beam_nodes.clear();
        self.beam_root_children.clear();
        self.beam_cand_node_counts.clear();

        // Stage-2 homogeneous paired-CRN Beam verification when Top-2 distinct-root candidates are close
        // (avoids silently skipping verification while NEVER mixing Beam and Rollout estimators!).
        if !self.v6_endgame_beam_verified
            && self.timed_out_stage == 0
            && self.eff_verify_extra_worlds > 0
            && self.macro_cands.len() >= 2
        {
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
                let close = if self.cfg.verify_t_thresh > 0.0 {
                    self.paired_crn_t(best, runner) < self.cfg.verify_t_thresh
                } else {
                    (self.cand_score_at(best) - self.cand_score_at(runner)).abs()
                        < self.cfg.verify_margin
                };
                if close {
                    if self.budget_exceeded() {
                        self.timed_out_stage = 2;
                    } else {
                        let top_k = self.cfg.verify_top_k.max(2).min(distinct.len());
                        let finalists: Vec<usize> = distinct.into_iter().take(top_k).collect();
                        let extra_k = self
                            .eff_verify_extra_worlds
                            .min(self.cfg.v6_endgame_worlds.max(2));
                        self.v6_endgame_beam_verified = true;
                        self.verified = true;
                        self.spawn_beam_worlds(extra_k, &finalists, det_rng, data);
                        self.advance_beam_phase(det_rng, data);
                        return;
                    }
                }
            }
        }
        self.finalize_now();
    }

    pub fn after_batch_update(&mut self, det_rng: &mut GameRng, data: &GameData) {
        if self.phase == MacroPhase::BeamPolicy || self.phase == MacroPhase::BeamValue {
            self.advance_beam_phase(det_rng, data);
            return;
        }
        if !self.pending_forks.is_empty() {
            self.branches.append(&mut self.pending_forks);
        }
        if self.phase == MacroPhase::NeedRootProbe {
            if self.root_probe_worlds.iter().all(|p| p.done) {
                self.finalize_root_probe_and_plan(det_rng, data);
            }
            return;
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
        self.paired_crn_t_eps(a, b, 0.0)
    }

    fn paired_crn_t_eps(&self, a: usize, b: usize, eps: f32) -> f32 {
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
        let adj_mean = mean + eps.max(0.0) as f64;
        if se <= 1e-9 {
            if adj_mean > 0.0 {
                1e6
            } else {
                -1e6
            }
        } else {
            (adj_mean / se) as f32
        }
    }

    /// Strictly dimensionless, scale-invariant paired-CRN Student-t statistic over matched worlds:
    /// `d_w = Q_w(a) - Q_w(b)` (ZERO `prior_diff`, ZERO `race_eps`!).
    /// Invariant under `Q -> c * Q` for every `c > 0`.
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

    /// Dimensionless Paired-CRN PAC early-stop check (`K_min >= 8` hard floor, `eps = 0`).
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
        let use_pikl = self.eff_opp_pikl_eta > 0.0;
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
                pikl_soft_min_opp(&grp_replies[g], self.eff_opp_pikl_eta)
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

        // MacroSearch v7 Turbo Multi-Fidelity Stage-0 Screening Funnel:
        // Either early-stop when Stage-0 paired-CRN `t >= screen_t_stop`, OR reset accumulators
        // cleanly and promote top-`screen_top_k` distinct-root finalists to full horizon `main_h_turns`!
        if self.timed_out_stage == 0 && self.screen_funnel_active && !self.screen_funnel_done {
            self.screen_funnel_done = true;
            if self.budget_exceeded() {
                self.timed_out_stage = 1;
                self.finalize_now();
                return;
            }
            let mut order: Vec<usize> = (0..self.macro_cands.len()).collect();
            order.sort_by(|&a, &b| {
                self.cand_score_at(b)
                    .total_cmp(&self.cand_score_at(a))
                    .then_with(|| a.cmp(&b))
            });
            let mut distinct: Vec<usize> = Vec::with_capacity(order.len());
            let mut seen_roots: Vec<usize> = Vec::with_capacity(order.len());
            for &idx in &order {
                let r = self.macro_cands[idx].root_idx;
                if !seen_roots.contains(&r) {
                    seen_roots.push(r);
                    distinct.push(idx);
                }
            }
            if distinct.len() < 2 {
                self.finalize_now();
                return;
            }
            let allow_screen_early = self.main_h_turns < 50
                && !self
                    .true_state
                    .stack
                    .last()
                    .is_some_and(is_opening_frame);
            if allow_screen_early
                && self.cfg.screen_t_stop > 0.0
                && self.paired_crn_t(distinct[0], distinct[1]) >= self.cfg.screen_t_stop
            {
                self.finalize_now();
                return;
            }
            let k_top = self.cfg.screen_top_k.max(2).min(distinct.len());
            let finalists: Vec<usize> = distinct.into_iter().take(k_top).collect();
            // Strictly reset Stage-0 short-horizon accumulators (NEVER mix short-H and main-H scores!)
            let m = self.macro_cands.len();
            self.cand_sums = vec![0.0f32; m];
            self.cand_cnts = vec![0u32; m];
            for v in &mut self.cand_world_scores {
                v.clear();
            }
            for v in &mut self.cand_world_ids {
                v.clear();
            }
            let h_main = self.main_h_turns.max(1);
            let eff_tt = self.main_eff_traj_turn;
            let dis_eg = self.main_disable_eg_anchors;
            self.target_turns = self.root_turns + h_main;
            self.anchor1_turns = if !dis_eg
                && eff_tt > 0
                && self.eff_traj_val_weight > 0.0
                && eff_tt < h_main
            {
                self.root_turns + eff_tt
            } else {
                0
            };
            self.anchor2_turns = if !dis_eg
                && self.cfg.traj_val_turn2 > 0
                && self.eff_traj_val_weight2 > 0.0
                && self.cfg.traj_val_turn2 < h_main
                && self.cfg.traj_val_turn2 > eff_tt
            {
                self.root_turns + self.cfg.traj_val_turn2
            } else {
                0
            };
            self.eff_opp_reply_cands = self.main_eff_opp_reply_cands;
            let w_main = self.main_k_worlds.max(1);
            self.stage = 1;
            self.total_worlds_target = w_main;
            self.worlds_spawned = 0;
            self.spawn_world_batch(w_main, &finalists, det_rng, data);
            return;
        }

        // M1.1 SetupKeep 2-Stage CRN Funnel: promote Top-stage2_cands from short H1 to deep H2!
        if self.timed_out_stage == 0
            && self.v6_setup_funnel_active
            && !self.v6_setup_funnel_stage2_done
        {
            self.v6_setup_funnel_stage2_done = true;
            if self.budget_exceeded() {
                self.timed_out_stage = 1;
            } else {
                let mut order: Vec<usize> = (0..self.macro_cands.len()).collect();
                order.sort_by(|&a, &b| {
                    self.cand_score_at(b)
                        .total_cmp(&self.cand_score_at(a))
                        .then_with(|| a.cmp(&b))
                });
                let k2 = self
                    .cfg
                    .v6_setup_stage2_cands
                    .max(2)
                    .min(order.len());
                let mut finalists: Vec<usize> = Vec::with_capacity(k2);
                let mut seen_roots: Vec<usize> = Vec::with_capacity(k2);
                for &idx in &order {
                    let r = self.macro_cands[idx].root_idx;
                    if !seen_roots.contains(&r) {
                        seen_roots.push(r);
                        finalists.push(idx);
                        if finalists.len() >= k2 {
                            break;
                        }
                    }
                }
                if finalists.len() < 2 {
                    finalists = order.into_iter().take(k2).collect();
                }
                // Reset Stage-1 short-horizon accumulators so Stage-2 evaluates purely at deep H2!
                let m = self.macro_cands.len();
                self.cand_sums = vec![0.0f32; m];
                self.cand_cnts = vec![0u32; m];
                for v in &mut self.cand_world_scores {
                    v.clear();
                }
                for v in &mut self.cand_world_ids {
                    v.clear();
                }
                let h2 = self.cfg.v6_setup_stage2_horizon.max(1);
                self.target_turns = self.root_turns + h2;
                self.anchor1_turns = if self.cfg.traj_val_turn > 0
                    && self.eff_traj_val_weight > 0.0
                    && self.cfg.traj_val_turn < h2
                {
                    self.root_turns + self.cfg.traj_val_turn
                } else {
                    0
                };
                self.anchor2_turns = if self.cfg.traj_val_turn2 > 0
                    && self.eff_traj_val_weight2 > 0.0
                    && self.cfg.traj_val_turn2 < h2
                    && self.cfg.traj_val_turn2 != self.cfg.traj_val_turn
                {
                    self.root_turns + self.cfg.traj_val_turn2
                } else {
                    0
                };
                let w2 = self.v6_setup_stage2_worlds.max(1);
                self.stage = 1;
                self.total_worlds_target = w2;
                self.worlds_spawned = 0;
                self.v6_setup_funnel_triggered = true;
                self.spawn_world_batch(w2, &finalists, det_rng, data);
                return;
            }
        }

        // Optional Stage 1: CRN Sequential Halving (Stage-boundary `time_budget_ms` check preserves CRN pairing!)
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

        // Upgraded MacroSearch v8: Stage-1 mini-batched PAC continuation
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

        // Upgraded MacroSearch v8: Stage-2 mini-batched PAC continuation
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

        // Upgraded MacroSearch v8: Stage-3 mini-batched PAC continuation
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

        // Upgraded MacroSearch v8: Post-Stage-1 PAC stop check (skips Stage-2/3 & Selective 3-Ply if decisive!)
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

        // Upgraded MacroSearch v8: Dimensionless Selective 3-Ply (`T >= min_turn`, `Turn|ActBuild|Endgame`,
        // `|t_pure(best, runner)| < z_close`, strictly resetting Stage-1 accumulators before 3-ply worlds!)
        if self.timed_out_stage == 0
            && self.cfg.macro_selective_3ply_me_cands >= 2
            && !self.macro_selective_3ply_done
            && self.stage < 2
            && self.true_state.n_players() == 2
            && self.cfg.macro_selective_3ply_worlds > 0
            && self.eff_me_next_cands < self.cfg.macro_selective_3ply_me_cands
            && !self.v6_endgame_beam_used
        {
            let turn_pp = self.true_state.players[self.actor as usize].turns_taken as i32;
            let is_eg_now = macro_is_endgame(&self.true_state, self.cfg.endgame_vp_thresh)
                || self.dynamic_endgame_triggered;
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
                            // Strictly reset Stage-1 accumulators so 2-ply and 3-ply scores NEVER mix!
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

        // M1.3 Conditional Stage-2 3-Ply + Sub-Fork Deepening on close midgame strategic frames
        if self.timed_out_stage == 0
            && self.cfg.v6_cond_deepen
            && !self.v6_cond_deepen_done
            && self.stage < 2
            && self.true_state.n_players() == 2
            && self.cfg.v6_cond_deepen_worlds > 0
            && !self.v6_endgame_beam_used
            && self.true_state.stack.last().is_some_and(|f| {
                is_strategic_frame(f) && !is_opening_frame(f)
            })
        {
            self.v6_cond_deepen_done = true;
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
                let q_gap = (self.cand_score_at(best) - self.cand_score_at(runner)).abs();
                let t_abs = self.paired_crn_t(best, runner).abs();
                if q_gap < self.cfg.v6_cond_deepen_margin
                    || t_abs < self.cfg.v6_cond_deepen_t_thresh
                {
                    if self.budget_exceeded() {
                        self.timed_out_stage = 2;
                    } else {
                        let k = self
                            .cfg
                            .v6_cond_deepen_top_k
                            .max(2)
                            .min(distinct.len());
                        let finalists: Vec<usize> = distinct.into_iter().take(k).collect();
                        let new_opp_reply = self.eff_opp_reply_cands.max(2);
                        let new_opp_sub = self.cfg.v6_cond_deepen_opp_sub_fork;
                        let new_me_next =
                            self.eff_me_next_cands.max(self.cfg.v6_cond_deepen_me_next);
                        let new_me_sub = self.cfg.v6_cond_deepen_me_sub_fork;
                        let tree_changed = new_opp_reply != self.eff_opp_reply_cands
                            || new_opp_sub != self.eff_opp_sub_fork
                            || new_me_next != self.eff_me_next_cands
                            || new_me_sub != self.eff_me_sub_fork;
                        // When deepening changes tree topology (e.g. 2-ply -> 3-ply or sub-fork),
                        // reset Stage-1 accumulators so 2-ply and 3-ply world scores are NEVER
                        // mixed in `cand_sums` or `paired_crn_t` (identical to M1.1 SetupKeep Stage 2).
                        if tree_changed {
                            let m = self.macro_cands.len();
                            self.cand_sums = vec![0.0f32; m];
                            self.cand_cnts = vec![0u32; m];
                            for v in &mut self.cand_world_scores {
                                v.clear();
                            }
                            for v in &mut self.cand_world_ids {
                                v.clear();
                            }
                        }
                        self.eff_opp_reply_cands = new_opp_reply;
                        self.eff_opp_sub_fork = new_opp_sub;
                        self.eff_me_next_cands = new_me_next;
                        self.eff_me_sub_fork = new_me_sub;
                        self.v6_cond_deepen_triggered = true;
                        self.verified = true;
                        self.stage = 2;
                        if self.cfg.top_two_racing {
                            self.race_pool = finalists.clone();
                        }
                        let extra_k = self.cfg.v6_cond_deepen_worlds;
                        self.spawn_world_batch(extra_k, &finalists, det_rng, data);
                        return;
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
                        .map(|i| (i, self.paired_crn_t_eps(best, i, self.cfg.race_eps)))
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
                    .map(|i| (i, self.paired_crn_t_eps(leader, i, self.cfg.race_eps)))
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

            // Gen-4.1 Stage 3: Championship Tiebreaker (with Stage-boundary `time_budget_ms` check)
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
            root_v_det_mean: self.root_v_det_mean,
            root_rem_turns_hat: self.root_rem_turns_hat,
            root_rem_breaks_hat: self.root_rem_breaks_hat,
            root_proj_race_hat: self.root_proj_race_hat,
            exact_post_crossing: self.exact_post_crossing,
            dynamic_endgame_triggered: self.dynamic_endgame_triggered,
            timed_out_stage: self.timed_out_stage,
            build_dedup_removed: self.build_dedup_removed,
            break_align_extensions: self.break_align_extensions,
            decided_fast_cut: self.decided_fast_cut,
            pre_break_boosted: self.pre_break_boosted,
            root_probed: self.root_probed,
            root_belief_queried: self.root_belief_queried,
            belief_final_weighted_worlds: self.belief_final_weighted_worlds,
            belief_hand_weighted_worlds: self.belief_hand_weighted_worlds,
            root_s2_gap: self.root_s2_gap,
            s2_worlds_chosen: self.s2_worlds_chosen,
            opp_intent_biased_replies: self.opp_intent_biased_replies,
            v6_setup_funnels: u64::from(self.v6_setup_funnel_triggered),
            v6_action_draft_full_expansions: u64::from(self.v6_action_draft_full_expanded),
            v6_endgame_beam_decisions: u64::from(self.v6_endgame_beam_used),
            v6_endgame_beam_nodes: self.v6_endgame_beam_nodes,
            v6_endgame_beam_terminals: self.v6_endgame_beam_terminals,
            v6_cond_deepen_triggers: u64::from(self.v6_cond_deepen_triggered),
            macro_pac_early_stops: u64::from(self.macro_pac_early_stopped),
            macro_selective_3ply_triggers: u64::from(self.macro_selective_3ply_triggered),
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
            root_v_det_mean: self.root_v_det_mean,
            root_rem_turns_hat: self.root_rem_turns_hat,
            root_rem_breaks_hat: self.root_rem_breaks_hat,
            root_proj_race_hat: self.root_proj_race_hat,
            exact_post_crossing: self.exact_post_crossing,
            dynamic_endgame_triggered: self.dynamic_endgame_triggered,
            timed_out_stage: self.timed_out_stage,
            build_dedup_removed: self.build_dedup_removed,
            break_align_extensions: self.break_align_extensions,
            decided_fast_cut: self.decided_fast_cut,
            pre_break_boosted: self.pre_break_boosted,
            root_probed: self.root_probed,
            root_belief_queried: self.root_belief_queried,
            belief_final_weighted_worlds: self.belief_final_weighted_worlds,
            belief_hand_weighted_worlds: self.belief_hand_weighted_worlds,
            root_s2_gap: self.root_s2_gap,
            s2_worlds_chosen: self.s2_worlds_chosen,
            opp_intent_biased_replies: self.opp_intent_biased_replies,
            v6_setup_funnels: 0,
            v6_action_draft_full_expansions: 0,
            v6_endgame_beam_decisions: 0,
            v6_endgame_beam_nodes: 0,
            v6_endgame_beam_terminals: 0,
            v6_cond_deepen_triggers: 0,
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
        enc_v20: bool,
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
        enc_v20: bool,
        enc_v21: bool,
        collect_history: bool,
    },
    Macro(MacroConfig),
}

impl UnifiedAgentSpec {
    #[inline]
    pub fn v18_housing(&self) -> bool {
        match *self {
            Self::Greedy { v18_housing, enc_v20, enc_v21, .. } => v18_housing || enc_v20 || enc_v21,
            Self::Gumbel { v18_housing, enc_v20, enc_v21, .. } => v18_housing || enc_v20 || enc_v21,
            Self::Macro(c) => c.v18_housing || c.enc_v20 || c.enc_v21,
        }
    }

    #[inline]
    pub fn enc_v20(&self) -> bool {
        match *self {
            Self::Greedy { enc_v20, enc_v21, .. } => enc_v20 && !enc_v21,
            Self::Gumbel { enc_v20, enc_v21, .. } => enc_v20 && !enc_v21,
            Self::Macro(c) => c.enc_v20 && !c.enc_v21,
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
            Self::Greedy { collect_history, enc_v21, .. } => collect_history || enc_v21,
            Self::Gumbel { collect_history, enc_v21, .. } => collect_history || enc_v21,
            Self::Macro(c) => c.collect_history || c.enc_v21,
        }
    }

    #[inline]
    pub fn privileged_value(&self) -> bool {
        match *self {
            Self::Greedy { .. } => false,
            Self::Gumbel { privileged_value, .. } => privileged_value,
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
    pub map_id: MapId,
    pub seat_maps: SmallVec<[MapId; N_PLAYERS]>,
    pub scores: SmallVec<[i32; N_PLAYERS]>,
    pub winners: Vec<u8>,
    pub outcomes: SmallVec<[f32; N_PLAYERS]>,
    pub margins: SmallVec<[f32; N_PLAYERS]>,
    pub ranks: SmallVec<[f32; N_PLAYERS]>,
    pub decisions: u32,
    pub truncated: bool,
    pub seats: SmallVec<[MacroSeatStats; N_PLAYERS]>,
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
        was_full_pcr: bool,
    },
    Finished,
}

/// Per-side aggregated search telemetry (`RT-71`: symmetric tracking for BOTH Side A and Side B).
#[derive(Default, Clone, Debug)]
pub struct MacroSideTelemetry {
    pub decisions: u64,
    pub searches: u64,
    pub verified: u64,
    pub overrides: u64,
    pub terminal_leaves: u64,
    pub total_leaves: u64,
    pub rollout_steps: u64,
    pub by_frame: HashMap<&'static str, (u64, u64, u64)>,
    pub upgrade_switch_counts: [u32; 5],
    // MacroSearch v5.0 telemetry counters
    pub root_probes: u64,
    pub dynamic_endgame_triggers: u64,
    pub exact_post_crossing_decisions: u64,
    pub break_align_extensions: u64,
    pub decided_fast_cuts: u64,
    pub pre_break_boosts: u64,
    pub build_dedup_removed: u64,
    pub timed_out_decisions: u64,
    // Route 1 + Route 2 belief & S2 telemetry
    pub root_belief_queries: u64,
    pub belief_final_weighted_worlds: u64,
    pub belief_hand_weighted_worlds: u64,
    pub s2_worlds_sum: u64,
    pub opp_intent_biased_replies: u64,
    // MacroSearch v6 M1 telemetry counters
    pub v6_setup_funnels: u64,
    pub v6_action_draft_full_expansions: u64,
    pub v6_endgame_beam_decisions: u64,
    pub v6_endgame_beam_nodes: u64,
    pub v6_endgame_beam_terminals: u64,
    pub v6_cond_deepen_triggers: u64,
    // Upgraded MacroSearch v8 telemetry counters
    pub macro_pac_early_stops: u64,
    pub macro_selective_3ply_triggers: u64,
}

impl MacroSideTelemetry {
    fn record_macro_result(&mut self, res: &MacroResult, chosen: &ActionKey) {
        self.decisions += 1;
        if res.root_probed {
            self.root_probes += 1;
        }
        if res.dynamic_endgame_triggered {
            self.dynamic_endgame_triggers += 1;
        }
        if res.exact_post_crossing {
            self.exact_post_crossing_decisions += 1;
        }
        self.break_align_extensions += res.break_align_extensions as u64;
        if res.decided_fast_cut {
            self.decided_fast_cuts += 1;
        }
        if res.pre_break_boosted {
            self.pre_break_boosts += 1;
        }
        self.build_dedup_removed += res.build_dedup_removed as u64;
        if res.timed_out_stage > 0 {
            self.timed_out_decisions += 1;
        }
        if res.root_belief_queried {
            self.root_belief_queries += 1;
        }
        self.belief_final_weighted_worlds += res.belief_final_weighted_worlds;
        self.belief_hand_weighted_worlds += res.belief_hand_weighted_worlds;
        self.s2_worlds_sum += res.s2_worlds_chosen;
        self.opp_intent_biased_replies += res.opp_intent_biased_replies;
        self.v6_setup_funnels += res.v6_setup_funnels;
        self.v6_action_draft_full_expansions += res.v6_action_draft_full_expansions;
        self.v6_endgame_beam_decisions += res.v6_endgame_beam_decisions;
        self.v6_endgame_beam_nodes += res.v6_endgame_beam_nodes;
        self.v6_endgame_beam_terminals += res.v6_endgame_beam_terminals;
        self.v6_cond_deepen_triggers += res.v6_cond_deepen_triggers;
        self.macro_pac_early_stops += res.macro_pac_early_stops;
        self.macro_selective_3ply_triggers += res.macro_selective_3ply_triggers;
        let e = self.by_frame.entry(res.frame_kind).or_insert((0, 0, 0));
        e.0 += 1;
        if res.searched {
            self.searches += 1;
            e.1 += 1;
            if res.verified {
                self.verified += 1;
            }
            self.terminal_leaves += res.terminal_leaves as u64;
            self.total_leaves += res.total_leaves as u64;
            self.rollout_steps += res.rollout_steps_sum as u64;
            if res.chosen_idx != res.greedy_idx {
                self.overrides += 1;
                e.2 += 1;
                if let ActionKey::Upgrade(ak) = chosen {
                    self.upgrade_switch_counts[ak.idx()] += 1;
                }
            }
        }
    }

    fn merge_from(&mut self, other: &Self) {
        self.decisions += other.decisions;
        self.searches += other.searches;
        self.verified += other.verified;
        self.overrides += other.overrides;
        self.terminal_leaves += other.terminal_leaves;
        self.total_leaves += other.total_leaves;
        self.rollout_steps += other.rollout_steps;
        self.root_probes += other.root_probes;
        self.dynamic_endgame_triggers += other.dynamic_endgame_triggers;
        self.exact_post_crossing_decisions += other.exact_post_crossing_decisions;
        self.break_align_extensions += other.break_align_extensions;
        self.decided_fast_cuts += other.decided_fast_cuts;
        self.pre_break_boosts += other.pre_break_boosts;
        self.build_dedup_removed += other.build_dedup_removed;
        self.timed_out_decisions += other.timed_out_decisions;
        self.root_belief_queries += other.root_belief_queries;
        self.belief_final_weighted_worlds += other.belief_final_weighted_worlds;
        self.belief_hand_weighted_worlds += other.belief_hand_weighted_worlds;
        self.s2_worlds_sum += other.s2_worlds_sum;
        self.opp_intent_biased_replies += other.opp_intent_biased_replies;
        self.v6_setup_funnels += other.v6_setup_funnels;
        self.v6_action_draft_full_expansions += other.v6_action_draft_full_expansions;
        self.v6_endgame_beam_decisions += other.v6_endgame_beam_decisions;
        self.v6_endgame_beam_nodes += other.v6_endgame_beam_nodes;
        self.v6_endgame_beam_terminals += other.v6_endgame_beam_terminals;
        self.v6_cond_deepen_triggers += other.v6_cond_deepen_triggers;
        self.macro_pac_early_stops += other.macro_pac_early_stops;
        self.macro_selective_3ply_triggers += other.macro_selective_3ply_triggers;
        for (&k, &(tot, srch, ov)) in &other.by_frame {
            let e = self.by_frame.entry(k).or_insert((0, 0, 0));
            e.0 += tot;
            e.1 += srch;
            e.2 += ov;
        }
        for (dst, &src) in self
            .upgrade_switch_counts
            .iter_mut()
            .zip(other.upgrade_switch_counts.iter())
        {
            *dst += src;
        }
    }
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
    // Symmetric Side B mirrors (RT-71)
    pub searches_b: u64,
    pub verified_b: u64,
    pub overrides_b: u64,
    pub terminal_leaves_b: u64,
    pub total_leaves_b: u64,
    pub rollout_steps_b: u64,
    pub by_frame_b: HashMap<&'static str, (u64, u64, u64)>,
    pub upgrade_switch_counts_b: [u32; 5],
    // MacroSearch v5.0 telemetry counters (Seat A flat compat)
    pub root_probes: u64,
    pub dynamic_endgame_triggers: u64,
    pub exact_post_crossing_decisions: u64,
    pub break_align_extensions: u64,
    pub decided_fast_cuts: u64,
    pub pre_break_boosts: u64,
    pub build_dedup_removed: u64,
    pub timed_out_decisions: u64,
    // Route 1 + Route 2 belief & S2 telemetry (Seat A flat compat)
    pub root_belief_queries: u64,
    pub belief_final_weighted_worlds: u64,
    pub belief_hand_weighted_worlds: u64,
    pub s2_worlds_sum: u64,
    pub opp_intent_biased_replies: u64,
    // MacroSearch v6 M1 telemetry counters (Seat A flat compat)
    pub v6_setup_funnels: u64,
    pub v6_action_draft_full_expansions: u64,
    pub v6_endgame_beam_decisions: u64,
    pub v6_endgame_beam_nodes: u64,
    pub v6_endgame_beam_terminals: u64,
    pub v6_cond_deepen_triggers: u64,
    // Upgraded MacroSearch v8 telemetry counters (Seat A flat compat)
    pub macro_pac_early_stops: u64,
    pub macro_selective_3ply_triggers: u64,
    /// Full symmetric per-side telemetry (`RT-71`).
    pub side_a: MacroSideTelemetry,
    pub side_b: MacroSideTelemetry,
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
    game_id: i32,
    seed: u64,
    seat_a: u8,
    state: GameState,
    rng: GameRng,
    knowledge: SmallVec<[PublicKnowledgeTracker; N_PLAYERS]>,
    history: PublicHistoryTracker,
    decisions: u32,
    tel: [MacroSideTelemetry; 2],
    last_break_pos: i32,
    breaks_seen: u16,
    rhythm: SmallVec<[SeatRhythm; N_PLAYERS]>,
    pcr_rng: GameRng,
    break_tracker: BreakIncomeTracker,
    pending_exit: Vec<ExitSample>,
    pending_siblings: Vec<SiblingPair>,
    pending_vsearch: Vec<VSearchSample>,
    pending_unified: Vec<UnifiedSearchSample>,
    vsearch_eligible_ctr: u32,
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
        self.break_tracker.observe_events(self.decisions, &evs);
    }

    fn backfill_pending_exit_outcomes(&mut self) {
        if !self.pending_unified.is_empty() {
            backfill_unified_samples(&mut self.pending_unified, &self.state, &self.break_tracker);
        }
        if self.pending_exit.is_empty() && self.pending_vsearch.is_empty() {
            return;
        }
        if self.state.over {
            let (sc_arr, tb_arr, n_p) = state_scores_and_tiebreaks(&self.state);
            let (outs, mgns, _) = hybrid_rank_outcomes_and_margins(&sc_arr[..n_p], &tb_arr[..n_p]);
            for s in &mut self.pending_exit {
                let a = (s.actor as usize).min(n_p - 1);
                s.outcome_win = outs[a];
                s.outcome_mgn = mgns[a];
            }
            let total_turns = macro_total_turns(&self.state).max(0) as u16;
            let total_breaks = self.breaks_seen;
            for s in &mut self.pending_vsearch {
                let a = (s.seat as usize).min(n_p - 1);
                s.z_win = outs[a];
                s.z_margin = mgns[a];
                s.rem_turns = total_turns.saturating_sub(s.turn_idx) as f32;
                s.rem_breaks = total_breaks.saturating_sub(s.breaks_done) as f32;
            }
        } else {
            for s in &mut self.pending_exit {
                s.outcome_win = f32::NAN;
                s.outcome_mgn = f32::NAN;
            }
            for s in &mut self.pending_vsearch {
                s.z_win = f32::NAN;
                s.z_margin = f32::NAN;
                s.rem_turns = f32::NAN;
                s.rem_breaks = f32::NAN;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_record_vsearch(
        &mut self,
        export_cfg: MacroExportConfig,
        vsearch_resident: &AtomicUsize,
        model_id: u8,
        was_searched: u8,
        was_override: u8,
        dq_search: f32,
        chosen_idx: i32,
    ) {
        if !export_cfg.record_vsearch_traj
            || (export_cfg.vsearch_seat_mask & (1u8 << model_id)) == 0
            || self.state.over
        {
            return;
        }
        let top = self.state.stack.last();
        let is_turn = matches!(top, Some(Frame::Turn { .. }));
        let is_strat_override = was_override == 1 && top.is_some_and(is_strategic_frame);
        if !is_turn && !is_strat_override {
            return;
        }
        let stride = export_cfg.vsearch_sample_stride.max(1);
        let pass_stride = was_override == 1 || self.vsearch_eligible_ctr.is_multiple_of(stride);
        self.vsearch_eligible_ctr = self.vsearch_eligible_ctr.wrapping_add(1);
        if !pass_stride || !try_reserve_cap(vsearch_resident, export_cfg.vsearch_max_samples) {
            return;
        }
        let seat = engine::to_move(&self.state);
        let turn_idx = macro_total_turns(&self.state).max(0) as u16;
        let turn_pp = self.state.players[seat as usize].turns_taken;
        let mut vs_hist = [0.0f32; PUB_HISTORY_DIM];
        self.history.encode_for_actor(seat, &self.state, &mut vs_hist);
        self.pending_vsearch.push(VSearchSample {
            state: self.state.clone(),
            pub_history: vs_hist,
            game_id: self.game_id,
            deal_seed: self.seed,
            seat,
            model_id,
            turn_idx,
            turn_pp,
            breaks_done: self.breaks_seen,
            was_searched,
            was_override,
            dq_search: if dq_search.is_finite() { dq_search } else { 0.0 },
            chosen_idx,
            z_win: f32::NAN,
            z_margin: f32::NAN,
            rem_turns: f32::NAN,
            rem_breaks: f32::NAN,
        });
    }

    fn setup_next_decision(
        &mut self,
        specs: [UnifiedAgentSpec; 2],
        export_cfg: MacroExportConfig,
        pcr_cfg: MacroPcrExportConfig,
        sibling_resident: &AtomicUsize,
        data: &GameData,
    ) {
        self.update_rhythm();
        if self.decisions >= MAX_EVAL_DECISIONS {
            self.backfill_pending_exit_outcomes();
            self.mode = SlotMode::Finished;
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
        self.update_rhythm();
        if self.state.over || opts.is_empty() {
            self.backfill_pending_exit_outcomes();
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
                let (eff_cfg, was_full_pcr) = if pcr_cfg.pcr_enabled {
                    let is_open_upg = self
                        .state
                        .stack
                        .last()
                        .is_some_and(is_pcr_opening_or_upgrade);
                    let p_full = if is_open_upg {
                        pcr_cfg.pcr_p_full_opening
                    } else {
                        pcr_cfg.pcr_p_full_mid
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
                        (mcfg, true)
                    } else {
                        (
                            pcr_cfg
                                .pcr_fast_cfg
                                .unwrap_or_else(|| MacroConfig::pcr_fast_from(mcfg)),
                            false,
                        )
                    }
                } else {
                    (mcfg, true)
                };
                let mut h_arr = [0.0f32; PUB_HISTORY_DIM];
                self.history.encode_for_actor(actor, &self.state, &mut h_arr);
                let mut search = MacroSearch::start_with_knowledge_and_tracker(
                    &self.state,
                    opts.clone(),
                    eff_cfg,
                    Some(&self.knowledge[actor as usize]),
                    h_arr,
                    Some(&self.history),
                    data,
                );
                if export_cfg.record_sibling_leaves
                    && (export_cfg.sibling_seat_mask & (1u8 << model_id)) != 0
                    && sibling_resident.load(Ordering::Relaxed) < export_cfg.sibling_max_pairs
                {
                    search.enable_sibling_leaf_capture();
                }
                self.mode = SlotMode::MacroWait {
                    model_id,
                    opts,
                    search: Box::new(search),
                    was_full_pcr,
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
    pub_history: Vec<f32>,
    value_score_centers: Vec<f32>,
    enc_cfg: EncodeConfig,
    enc_v20: bool,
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
    queue_wait_age: [[u32; 4]; 2],
    last_served_model: u8,
    last_root_belief_hist: Vec<f32>,
    last_batch_pub_history: Vec<f32>,
    last_value_score_centers: Vec<f32>,
    export_cfg: MacroExportConfig,
    pcr_cfg: MacroPcrExportConfig,
    completed_exit: VecDeque<ExitSample>,
    completed_siblings: VecDeque<SiblingPair>,
    completed_vsearch: VecDeque<VSearchSample>,
    completed_unified: VecDeque<UnifiedSearchSample>,
    exit_resident: Arc<AtomicUsize>,
    sibling_resident: Arc<AtomicUsize>,
    vsearch_resident: Arc<AtomicUsize>,
    unified_resident: Arc<AtomicUsize>,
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
        Self::new_with_maps(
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
    pub fn new_with_maps(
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
        Self::new_with_maps_and_export(
            games,
            a_map_pool,
            b_map_pool,
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            max_batch_size,
            use_py_rng,
            MacroExportConfig::default(),
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_maps_and_export(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: UnifiedAgentSpec,
        spec_b: UnifiedAgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        export_cfg: MacroExportConfig,
        data: &GameData,
    ) -> Self {
        Self::new_with_maps_export_and_pcr(
            games,
            a_map_pool,
            b_map_pool,
            spec_a,
            spec_b,
            det_base_seed,
            num_threads,
            max_batch_size,
            use_py_rng,
            export_cfg,
            MacroPcrExportConfig::default(),
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_maps_export_and_pcr(
        games: &[(u64, u8)],
        a_map_pool: &[MapId],
        b_map_pool: &[MapId],
        spec_a: UnifiedAgentSpec,
        spec_b: UnifiedAgentSpec,
        det_base_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        use_py_rng: bool,
        export_cfg: MacroExportConfig,
        pcr_cfg: MacroPcrExportConfig,
        data: &GameData,
    ) -> Self {
        let n_p = N_PLAYERS;
        let exit_resident = Arc::new(AtomicUsize::new(0));
        let sibling_resident = Arc::new(AtomicUsize::new(0));
        let vsearch_resident = Arc::new(AtomicUsize::new(0));
        let unified_resident = Arc::new(AtomicUsize::new(0));
        let n_players = N_PLAYERS as u8;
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
                    let seat_maps_arr = if seat_a == 0 { [am, bm] } else { [bm, am] };
                    let (state, init_evs) = public_events::capture_public_events_ret(|| {
                        engine::new_game_with_seat_maps(seed, seat_maps_arr, data, use_py_rng)
                    });
                    let mut knowledge: SmallVec<[PublicKnowledgeTracker; N_PLAYERS]> =
                        (0..n_p)
                            .map(|s| PublicKnowledgeTracker::new_for_players(s as u8, n_players))
                            .collect();
                    for tk in &mut knowledge {
                        tk.observe_all(&init_evs);
                    }
                    // RT-63: Derive determinization RNG strictly from `(det_base_seed, seed)` (NO `^ gi`!)
                    // so swap-paired games `(seed, seat_a=0)` and `(seed, seat_a=1)` receive identical
                    // CRN determinization streams (exact 0.000 VP paired diff for mirror X vs X).
                    let rng = GameRng::fast(
                        det_base_seed ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    let init_bp = state.break_pos;
                    let mut sl = UnifiedSlot {
                        game_id: gi as i32,
                        seed,
                        seat_a,
                        state,
                        rng,
                        knowledge,
                        history: PublicHistoryTracker::new(),
                        decisions: 0,
                        tel: [MacroSideTelemetry::default(), MacroSideTelemetry::default()],
                        last_break_pos: init_bp,
                        breaks_seen: 0,
                        rhythm: SmallVec::from_elem(SeatRhythm::default(), n_p),
                        pcr_rng: GameRng::fast(
                            det_base_seed
                                ^ 0xA22_0001u64
                                ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                        ),
                        break_tracker: BreakIncomeTracker::default(),
                        pending_exit: Vec::new(),
                        pending_siblings: Vec::new(),
                        pending_vsearch: Vec::new(),
                        pending_unified: Vec::new(),
                        vsearch_eligible_ctr: 0,
                        mode: SlotMode::Finished,
                    };
                    sl.setup_next_decision(specs, export_cfg, pcr_cfg, &sibling_resident, data);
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
            queue_wait_age: [[0; 4]; 2],
            last_served_model: 1,
            last_root_belief_hist: Vec::new(),
            last_batch_pub_history: Vec::new(),
            last_value_score_centers: Vec::new(),
            export_cfg,
            pcr_cfg,
            completed_exit: VecDeque::new(),
            completed_siblings: VecDeque::new(),
            completed_vsearch: VecDeque::new(),
            completed_unified: VecDeque::new(),
            exit_resident,
            sibling_resident,
            vsearch_resident,
            unified_resident,
        }
    }

    pub fn exit_sample_count(&self) -> usize {
        self.completed_exit.len()
    }

    pub fn sibling_pair_count(&self) -> usize {
        self.completed_siblings.len()
    }

    pub fn vsearch_sample_count(&self) -> usize {
        self.completed_vsearch.len()
    }

    pub fn unified_sample_count(&self) -> usize {
        self.completed_unified.len()
    }

    /// Drain up to `max_samples` completed Arkos 2.2 `UnifiedSearchSample`s into a zero-leak packed
    /// `UnifiedSearchDrainBatch` (public obs + segregated `priv_*` + options + Completed-Q + `inc_aux_12`).
    pub fn drain_unified_batch(
        &mut self,
        max_samples: Option<usize>,
        data: &GameData,
    ) -> UnifiedSearchDrainBatch {
        let mask = self.pcr_cfg.unified_seat_mask;
        let spec = if (mask & 0b01) != 0 {
            self.specs[0]
        } else {
            self.specs[1]
        };
        let enc_v20 = spec.enc_v20();
        let enc_v21 = spec.enc_v21();
        let (v18_housing, max_seats) = self.export_encode_shape(mask);
        let enc_cfg = EncodeConfig {
            max_seats,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: v18_housing || enc_v20,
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
        encode_unified_drain_batch_with_v21(samples, enc_cfg, enc_v20, enc_v21, &self.pool, data)
    }

    fn export_encode_shape(&self, seat_mask: u8) -> (bool, usize) {
        let spec = if seat_mask == 0b10 {
            self.specs[1]
        } else {
            self.specs[0]
        };
        match spec {
            UnifiedAgentSpec::Greedy {
                v18_housing,
                max_seats,
                ..
            }
            | UnifiedAgentSpec::Gumbel {
                v18_housing,
                max_seats,
                ..
            } => (v18_housing, max_seats),
            UnifiedAgentSpec::Macro(mc) => (mc.v18_housing, mc.max_seats),
        }
    }

    /// Drain up to `max_samples` completed-game strategic-frame ExIt samples into a packed
    /// strictly-public (`privileged=false`, ZERO `priv_*` keys) batch ready for `FastArkNovaPPONet`.
    pub fn drain_exit_batch(&mut self, max_samples: Option<usize>, data: &GameData) -> ExitDrainBatch {
        let (v18_housing, max_seats) = self.export_encode_shape(self.export_cfg.exit_seat_mask);
        let enc_cfg = EncodeConfig {
            max_seats,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing,
        };
        let avail = self.completed_exit.len();
        let take_n = max_samples.map_or(avail, |m| m.min(avail));
        let mut samples = Vec::with_capacity(take_n);
        for _ in 0..take_n {
            if let Some(s) = self.completed_exit.pop_front() {
                samples.push(s);
            }
        }
        let b = samples.len();
        if b > 0 {
            self.exit_resident.fetch_sub(b, Ordering::AcqRel);
        }
        if b == 0 {
            return ExitDrainBatch {
                batch_size: 0,
                total_options: 0,
                pack_len: 1,
                enc_cfg,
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
                cand_q: Vec::new(),
                cand_mask: Vec::new(),
                prior_prob: Vec::new(),
                chosen_idx: Vec::new(),
                greedy_idx: Vec::new(),
                was_searched: Vec::new(),
                was_override: Vec::new(),
                frame_kind: Vec::new(),
                turn_pp: Vec::new(),
                outcome_win: Vec::new(),
                outcome_mgn: Vec::new(),
                game_id: Vec::new(),
                deal_seed: Vec::new(),
                actor: Vec::new(),
                model_id: Vec::new(),
            };
        }

        let mut pack_len = 1usize;
        let mut total_options = 0usize;
        for s in &samples {
            pack_len = pack_len.max(count_present_set_slots(&s.state));
            total_options += s.options.len();
        }
        pack_len = pack_len.clamp(1, enc_cfg.n_set_slots());

        let n_sc = enc_cfg.total_scalars();
        let se_stride = enc_cfg.set_extra_stride();
        let map_dyn_len = enc_cfg.max_seats * EV::N_CELLS * enc_cfg.cell_feature_stride();
        let opt_cell_stride = enc_cfg.option_cell_stride();

        let mut scalars = vec![0.0f32; b * n_sc];
        let mut context = vec![0i16; b * 2];
        let mut packed_card_ids = vec![0i16; b * pack_len];
        let mut packed_set_extras = vec![0.0f32; b * pack_len * se_stride];
        let mut packed_slot_kind = vec![0u8; b * pack_len];
        let mut maps_dyn = vec![0u8; b * map_dyn_len];
        let mut maps_bid = vec![0i16; b * enc_cfg.max_seats];
        let mut option_words = vec![0i16; total_options * 3];
        let mut option_cards = vec![0i16; total_options * EV::OPTION_CARDS];
        let mut option_numbers = vec![0.0f32; total_options * EV::OPTION_NUMBERS];
        let mut option_cell_ids = vec![0u8; total_options * opt_cell_stride];
        let mut option_packed_slots = vec![0i16; total_options * EV::OPTION_CARDS];
        let mut option_build_cat = vec![0u8; total_options];
        let mut counts = vec![0i32; b];
        let mut owner = vec![0i32; total_options];

        let items: Vec<(&GameState, &[ActionKey])> = samples
            .iter()
            .map(|s| (&s.state, s.options.as_slice()))
            .collect();
        let enc_res = {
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
                .install(|| encode_batch_packed_into(&items, enc_cfg, data, &mut sb, Some(&mut ob)))
                .expect("exit packed encode buffers sized exactly")
        };
        debug_assert_eq!(enc_res.batch_size, b);
        debug_assert_eq!(enc_res.total_options, total_options);
        debug_assert_eq!(enc_res.pack_len, pack_len);

        let mut cand_q = Vec::with_capacity(total_options);
        let mut cand_mask = Vec::with_capacity(total_options);
        let mut prior_prob = Vec::with_capacity(total_options);
        let mut chosen_idx = Vec::with_capacity(b);
        let mut greedy_idx = Vec::with_capacity(b);
        let mut was_searched = Vec::with_capacity(b);
        let mut was_override = Vec::with_capacity(b);
        let mut frame_kind = Vec::with_capacity(b);
        let mut turn_pp = Vec::with_capacity(b);
        let mut outcome_win = Vec::with_capacity(b);
        let mut outcome_mgn = Vec::with_capacity(b);
        let mut game_id = Vec::with_capacity(b);
        let mut deal_seed = Vec::with_capacity(b);
        let mut actor = Vec::with_capacity(b);
        let mut model_id = Vec::with_capacity(b);

        for s in samples {
            cand_q.extend_from_slice(&s.cand_q);
            cand_mask.extend_from_slice(&s.cand_mask);
            prior_prob.extend_from_slice(&s.prior_prob);
            chosen_idx.push(s.chosen_idx);
            greedy_idx.push(s.greedy_idx);
            was_searched.push(s.was_searched);
            was_override.push(s.was_override);
            frame_kind.push(s.frame_kind);
            turn_pp.push(s.turn_pp);
            outcome_win.push(s.outcome_win);
            outcome_mgn.push(s.outcome_mgn);
            game_id.push(s.game_id);
            deal_seed.push(s.deal_seed);
            actor.push(s.actor);
            model_id.push(s.model_id);
        }

        ExitDrainBatch {
            batch_size: b,
            total_options,
            pack_len,
            enc_cfg,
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
            cand_q,
            cand_mask,
            prior_prob,
            chosen_idx,
            greedy_idx,
            was_searched,
            was_override,
            frame_kind,
            turn_pp,
            outcome_win,
            outcome_mgn,
            game_id,
            deal_seed,
            actor,
            model_id,
        }
    }

    /// Drain up to `max_pairs` paired-CRN sibling leaf pairs into aligned packed privileged
    /// state batches (`leaf_a_*` and `leaf_b_*`, NO options, identical shared `pack_len`).
    pub fn drain_sibling_pairs(
        &mut self,
        max_pairs: Option<usize>,
        data: &GameData,
    ) -> SiblingDrainBatch {
        let (v18_housing, max_seats) = self.export_encode_shape(self.export_cfg.sibling_seat_mask);
        let enc_cfg = EncodeConfig {
            max_seats,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing,
        };
        let avail = self.completed_siblings.len();
        let take_n = max_pairs.map_or(avail, |m| m.min(avail));
        let mut pairs = Vec::with_capacity(take_n);
        for _ in 0..take_n {
            if let Some(sp) = self.completed_siblings.pop_front() {
                pairs.push(sp);
            }
        }
        let p = pairs.len();
        if p > 0 {
            self.sibling_resident.fetch_sub(p, Ordering::AcqRel);
        }
        if p == 0 {
            return SiblingDrainBatch {
                num_pairs: 0,
                pack_len: 1,
                enc_cfg,
                leaf_a_scalars: Vec::new(),
                leaf_a_context: Vec::new(),
                leaf_a_packed_card_ids: Vec::new(),
                leaf_a_packed_set_extras: Vec::new(),
                leaf_a_packed_slot_kind: Vec::new(),
                leaf_a_maps_dyn: Vec::new(),
                leaf_a_maps_bid: Vec::new(),
                leaf_a_priv_sets: Vec::new(),
                leaf_a_priv_positions: Vec::new(),
                leaf_a_priv_scalars: Vec::new(),
                leaf_b_scalars: Vec::new(),
                leaf_b_context: Vec::new(),
                leaf_b_packed_card_ids: Vec::new(),
                leaf_b_packed_set_extras: Vec::new(),
                leaf_b_packed_slot_kind: Vec::new(),
                leaf_b_maps_dyn: Vec::new(),
                leaf_b_maps_bid: Vec::new(),
                leaf_b_priv_sets: Vec::new(),
                leaf_b_priv_positions: Vec::new(),
                leaf_b_priv_scalars: Vec::new(),
                q_a: Vec::new(),
                q_b: Vec::new(),
                v_base_a: Vec::new(),
                v_base_b: Vec::new(),
                sign_a: Vec::new(),
                sign_b: Vec::new(),
                turn_pp: Vec::new(),
                game_id: Vec::new(),
                deal_seed: Vec::new(),
                world_id: Vec::new(),
                n_common_worlds: Vec::new(),
            };
        }

        let mut pack_len = 1usize;
        for sp in &pairs {
            pack_len = pack_len
                .max(count_present_set_slots(&sp.leaf_a))
                .max(count_present_set_slots(&sp.leaf_b));
        }
        pack_len = pack_len.clamp(1, enc_cfg.n_set_slots());

        let n2 = 2 * p;
        let n_sc = enc_cfg.total_scalars();
        let se_stride = enc_cfg.set_extra_stride();
        let map_dyn_len = enc_cfg.max_seats * EV::N_CELLS * enc_cfg.cell_feature_stride();

        let mut scalars = vec![0.0f32; n2 * n_sc];
        let mut context = vec![0i16; n2 * 2];
        let mut packed_card_ids = vec![0i16; n2 * pack_len];
        let mut packed_set_extras = vec![0.0f32; n2 * pack_len * se_stride];
        let mut packed_slot_kind = vec![0u8; n2 * pack_len];
        let mut maps_dyn = vec![0u8; n2 * map_dyn_len];
        let mut maps_bid = vec![0i16; n2 * enc_cfg.max_seats];
        let mut priv_sets = vec![0i16; n2 * EV::PRIV_SLOTS];
        let mut priv_positions = vec![0.0f32; n2 * EV::PRIV_SLOTS];
        let mut priv_scalars = vec![0.0f32; n2 * EV::PRIV_SCALARS];

        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::with_capacity(n2);
        for sp in &pairs {
            items.push((&sp.leaf_a, &empty_opts));
        }
        for sp in &pairs {
            items.push((&sp.leaf_b, &empty_opts));
        }
        let enc_res = {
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
            self.pool
                .install(|| encode_batch_packed_into(&items, enc_cfg, data, &mut sb, None))
                .expect("sibling packed encode buffers sized exactly")
        };
        debug_assert_eq!(enc_res.batch_size, n2);
        debug_assert_eq!(enc_res.pack_len, pack_len);

        let leaf_b_scalars = scalars.split_off(p * n_sc);
        let leaf_b_context = context.split_off(p * 2);
        let leaf_b_packed_card_ids = packed_card_ids.split_off(p * pack_len);
        let leaf_b_packed_set_extras = packed_set_extras.split_off(p * pack_len * se_stride);
        let leaf_b_packed_slot_kind = packed_slot_kind.split_off(p * pack_len);
        let leaf_b_maps_dyn = maps_dyn.split_off(p * map_dyn_len);
        let leaf_b_maps_bid = maps_bid.split_off(p * enc_cfg.max_seats);
        let leaf_b_priv_sets = priv_sets.split_off(p * EV::PRIV_SLOTS);
        let leaf_b_priv_positions = priv_positions.split_off(p * EV::PRIV_SLOTS);
        let leaf_b_priv_scalars = priv_scalars.split_off(p * EV::PRIV_SCALARS);

        let mut q_a = Vec::with_capacity(p);
        let mut q_b = Vec::with_capacity(p);
        let mut v_base_a = Vec::with_capacity(p);
        let mut v_base_b = Vec::with_capacity(p);
        let mut sign_a = Vec::with_capacity(p);
        let mut sign_b = Vec::with_capacity(p);
        let mut turn_pp = Vec::with_capacity(p);
        let mut game_id = Vec::with_capacity(p);
        let mut deal_seed = Vec::with_capacity(p);
        let mut world_id = Vec::with_capacity(p);
        let mut n_common_worlds = Vec::with_capacity(p);
        for sp in pairs {
            q_a.push(sp.q_a);
            q_b.push(sp.q_b);
            v_base_a.push(sp.v_base_a);
            v_base_b.push(sp.v_base_b);
            sign_a.push(sp.sign_a);
            sign_b.push(sp.sign_b);
            turn_pp.push(sp.turn_pp);
            game_id.push(sp.game_id);
            deal_seed.push(sp.deal_seed);
            world_id.push(sp.world_id);
            n_common_worlds.push(sp.n_common_worlds);
        }

        SiblingDrainBatch {
            num_pairs: p,
            pack_len,
            enc_cfg,
            leaf_a_scalars: scalars,
            leaf_a_context: context,
            leaf_a_packed_card_ids: packed_card_ids,
            leaf_a_packed_set_extras: packed_set_extras,
            leaf_a_packed_slot_kind: packed_slot_kind,
            leaf_a_maps_dyn: maps_dyn,
            leaf_a_maps_bid: maps_bid,
            leaf_a_priv_sets: priv_sets,
            leaf_a_priv_positions: priv_positions,
            leaf_a_priv_scalars: priv_scalars,
            leaf_b_scalars,
            leaf_b_context,
            leaf_b_packed_card_ids,
            leaf_b_packed_set_extras,
            leaf_b_packed_slot_kind,
            leaf_b_maps_dyn,
            leaf_b_maps_bid,
            leaf_b_priv_sets,
            leaf_b_priv_positions,
            leaf_b_priv_scalars,
            q_a,
            q_b,
            v_base_a,
            v_base_b,
            sign_a,
            sign_b,
            turn_pp,
            game_id,
            deal_seed,
            world_id,
            n_common_worlds,
        }
    }

    /// Drain up to `max_samples` completed-game privileged trajectory states with exact backfilled
    /// outcomes (`z_win`, `z_margin`, `rem_turns`, `rem_breaks`) for M2 `V_search` training.
    pub fn drain_vsearch_batch(
        &mut self,
        max_samples: Option<usize>,
        data: &GameData,
    ) -> VSearchDrainBatch {
        let spec = if self.export_cfg.vsearch_seat_mask == 0b10 {
            self.specs[1]
        } else {
            self.specs[0]
        };
        let enc_v20 = spec.enc_v20();
        let collect_hist = spec.collect_history();
        let (v18_housing, max_seats) = self.export_encode_shape(self.export_cfg.vsearch_seat_mask);
        let enc_cfg = EncodeConfig {
            max_seats,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: v18_housing || enc_v20,
        };
        let avail = self.completed_vsearch.len();
        let take_n = max_samples.map_or(avail, |m| m.min(avail));
        let mut samples = Vec::with_capacity(take_n);
        for _ in 0..take_n {
            if let Some(s) = self.completed_vsearch.pop_front() {
                samples.push(s);
            }
        }
        let b = samples.len();
        if b > 0 {
            self.vsearch_resident.fetch_sub(b, Ordering::AcqRel);
        }
        if b == 0 {
            return VSearchDrainBatch {
                batch_size: 0,
                pack_len: 1,
                enc_cfg,
                enc_v20,
                v20_global: Vec::new(),
                pub_history: Vec::new(),
                scalars: Vec::new(),
                context: Vec::new(),
                packed_card_ids: Vec::new(),
                packed_set_extras: Vec::new(),
                packed_slot_kind: Vec::new(),
                maps_dyn: Vec::new(),
                maps_bid: Vec::new(),
                priv_sets: Vec::new(),
                priv_positions: Vec::new(),
                priv_scalars: Vec::new(),
                z_win: Vec::new(),
                z_margin: Vec::new(),
                rem_turns: Vec::new(),
                rem_breaks: Vec::new(),
                game_id: Vec::new(),
                deal_seed: Vec::new(),
                seat: Vec::new(),
                model_id: Vec::new(),
                turn_idx: Vec::new(),
                turn_pp: Vec::new(),
                breaks_done: Vec::new(),
                was_searched: Vec::new(),
                was_override: Vec::new(),
                dq_search: Vec::new(),
                chosen_idx: Vec::new(),
            };
        }

        let mut pack_len = 1usize;
        for s in &samples {
            pack_len = pack_len.max(count_present_set_slots(&s.state));
        }
        pack_len = pack_len.clamp(1, enc_cfg.n_set_slots());

        let n_sc = enc_cfg.total_scalars();
        let se_stride = enc_cfg.set_extra_stride_v20(enc_v20);
        let map_dyn_len = enc_cfg.max_seats * EV::N_CELLS * enc_cfg.cell_feature_stride_v20(enc_v20);

        let mut scalars = vec![0.0f32; b * n_sc];
        let mut context = vec![0i16; b * 2];
        let mut packed_card_ids = vec![0i16; b * pack_len];
        let mut packed_set_extras = vec![0.0f32; b * pack_len * se_stride];
        let mut packed_slot_kind = vec![0u8; b * pack_len];
        let mut maps_dyn = vec![0u8; b * map_dyn_len];
        let mut maps_bid = vec![0i16; b * enc_cfg.max_seats];
        let mut priv_sets = vec![0i16; b * EV::PRIV_SLOTS];
        let mut priv_positions = vec![0.0f32; b * EV::PRIV_SLOTS];
        let mut priv_scalars = vec![0.0f32; b * EV::PRIV_SCALARS];
        let mut v20_global = if enc_v20 {
            vec![0.0f32; b * EV::V20_GLOBAL_DIM]
        } else {
            Vec::new()
        };

        let empty_opts: [ActionKey; 0] = [];
        let items: Vec<(&GameState, &[ActionKey])> = samples
            .iter()
            .map(|s| (&s.state, empty_opts.as_slice()))
            .collect();
        let enc_res = {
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
            let vg_opt = if enc_v20 {
                Some(v20_global.as_mut_slice())
            } else {
                None
            };
            self.pool
                .install(|| encode_batch_packed_v20_into(&items, enc_cfg, enc_v20, data, &mut sb, None, vg_opt))
                .expect("vsearch packed encode buffers sized exactly")
        };
        debug_assert_eq!(enc_res.batch_size, b);
        debug_assert_eq!(enc_res.pack_len, pack_len);

        let mut z_win = Vec::with_capacity(b);
        let mut z_margin = Vec::with_capacity(b);
        let mut rem_turns = Vec::with_capacity(b);
        let mut rem_breaks = Vec::with_capacity(b);
        let mut game_id = Vec::with_capacity(b);
        let mut deal_seed = Vec::with_capacity(b);
        let mut seat = Vec::with_capacity(b);
        let mut model_id = Vec::with_capacity(b);
        let mut turn_idx = Vec::with_capacity(b);
        let mut turn_pp = Vec::with_capacity(b);
        let mut breaks_done = Vec::with_capacity(b);
        let mut was_searched = Vec::with_capacity(b);
        let mut was_override = Vec::with_capacity(b);
        let mut dq_search = Vec::with_capacity(b);
        let mut chosen_idx = Vec::with_capacity(b);
        let mut pub_history = if collect_hist {
            Vec::with_capacity(b * PUB_HISTORY_DIM)
        } else {
            Vec::new()
        };
        for s in samples {
            if collect_hist {
                pub_history.extend_from_slice(&s.pub_history);
            }
            z_win.push(s.z_win);
            z_margin.push(s.z_margin);
            rem_turns.push(s.rem_turns);
            rem_breaks.push(s.rem_breaks);
            game_id.push(s.game_id);
            deal_seed.push(s.deal_seed);
            seat.push(s.seat);
            model_id.push(s.model_id);
            turn_idx.push(s.turn_idx);
            turn_pp.push(s.turn_pp);
            breaks_done.push(s.breaks_done);
            was_searched.push(s.was_searched);
            was_override.push(s.was_override);
            dq_search.push(s.dq_search);
            chosen_idx.push(s.chosen_idx);
        }

        VSearchDrainBatch {
            batch_size: b,
            pack_len,
            enc_cfg,
            enc_v20,
            v20_global,
            pub_history,
            scalars,
            context,
            packed_card_ids,
            packed_set_extras,
            packed_slot_kind,
            maps_dyn,
            maps_bid,
            priv_sets,
            priv_positions,
            priv_scalars,
            z_win,
            z_margin,
            rem_turns,
            rem_breaks,
            game_id,
            deal_seed,
            seat,
            model_id,
            turn_idx,
            turn_pp,
            breaks_done,
            was_searched,
            was_override,
            dq_search,
            chosen_idx,
        }
    }

    /// Flattened `(B * PUB_HISTORY_DIM)` public opponent history vector for the most recent
    /// `MacroBatchKind::RootBelief` batch returned by `next_batch` / `next_batch_into`.
    pub fn last_root_belief_history(&self) -> &[f32] {
        &self.last_root_belief_hist
    }

    /// Flattened `(B * PUB_HISTORY_DIM)` public opponent history vector for the most recent
    /// batch returned by `next_batch*` when `collect_history=true` or `kind == RootBelief`.
    pub fn last_batch_pub_history(&self) -> &[f32] {
        &self.last_batch_pub_history
    }

    #[inline]
    pub fn model_enc_v20(&self, model_id: u8) -> bool {
        self.specs[model_id as usize].enc_v20()
    }

    #[inline]
    pub fn model_enc_v21(&self, model_id: u8) -> bool {
        self.specs[model_id as usize].enc_v21()
    }

    #[inline]
    pub fn model_collect_history(&self, model_id: u8) -> bool {
        self.specs[model_id as usize].collect_history()
    }

    /// Per-item signed KataGo Dynamic Score Center (`float32[B]`) for the most recent
    /// `MacroBatchKind::ValueOnly` batch returned by `next_batch` / `next_batch_into`.
    /// Each element is in the perspective of `to_move(leaf_state)` (`+root_vp_lead` if
    /// `to_move == root_actor`, `-root_vp_lead` if `to_move != root_actor`, `0.0` for root probes
    /// or when `dynamic_score_center == false` / `legacy_nonterm_score_center_zero == true`).
    pub fn last_value_score_centers(&self) -> &[f32] {
        &self.last_value_score_centers
    }

    pub fn is_done(&self) -> bool {
        self.slots
            .iter()
            .all(|s| matches!(s.mode, SlotMode::Finished))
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

    /// Opt-in same-model batch coalescing: merges `model_id=0` and `model_id=1` into unified
    /// queues (`mid=0`) when both seats evaluate the identical neural checkpoint & forward mode,
    /// doubling batch saturation without affecting game RNG or per-side telemetry.
    /// Strictly fail-closed (`Err`): refuses merging whenever ANY of `(enc_v21, enc_v20,
    /// v18_housing, collect_history, privileged_value, max_seats)` differ across seats.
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
        if s0.enc_v20() != s1.enc_v20() {
            mismatches.push("enc_v20");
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

    pub fn last_batch_side_counts(&self) -> (usize, usize) {
        self.last_batch_side_counts
    }

    fn estimate_queue_sizes(&self) -> ([[usize; 4]; 2], [usize; 2]) {
        let mut q_est = [[0usize; 4]; 2];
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
                                MacroPhase::BeamPolicy => search
                                    .beam_nodes
                                    .iter()
                                    .filter(|n| n.status == BeamNodeStatus::NeedPolicy)
                                    .count(),
                                _ => 0,
                            };
                            q_est[qm][0] += cnt;
                        }
                        Some(MacroBatchKind::ValueOnly) => {
                            let cnt = match search.phase {
                                MacroPhase::NeedRootProbe => {
                                    search.root_probe_worlds.iter().filter(|p| !p.done).count()
                                }
                                MacroPhase::LeafValue => search
                                    .branches
                                    .iter()
                                    .filter(|b| {
                                        b.pending_anchor > 0
                                            || (b.rollout_done && b.score.is_none() && !b.is_terminal)
                                    })
                                    .count(),
                                MacroPhase::BeamValue => search
                                    .beam_nodes
                                    .iter()
                                    .filter(|n| n.status == BeamNodeStatus::NeedLeafValue)
                                    .count(),
                                _ => 0,
                            };
                            q_est[qm][1] += cnt;
                        }
                        Some(MacroBatchKind::RootBelief)
                            if search.phase == MacroPhase::NeedRootBelief =>
                        {
                            q_est[qm][3] += 1;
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
            MacroBatchKind::RootBelief => 3,
        }
    }

    fn record_queue_dispatched(&mut self, served_m: u8, kind: MacroBatchKind, q_est: &[[usize; 4]; 2]) {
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

    /// Pure fair anti-starvation queue-selection kernel (`RT-71` + Wave-1 P1):
    ///
    /// 1. Prevents `RootBelief` (high-fanout bottleneck capped at <= n_slots) from starving behind
    ///    large `PolicyOnly` / `ValueOnly` queues by dispatching once `>= rb_ready_thresh` slots
    ///    accumulate OR wait age reaches 6 (`max_rb_wait <= 7`).
    /// 2. Coalesces small `ValueOnly` batches (`k == 1`) behind saturated `PolicyOnly` waves without
    ///    preempting `PolicyOnly`: dispatches when `(sz >= 256 && age >= 8) || age >= 16`.
    ///    `PolicyOnly` / `PolicyAndValue` (`k == 0 | 2`) retain bounded wait age `>= 8`.
    /// 3. Alternates models fairly when both Side A and Side B have saturated queues (`>= cap_half`).
    fn select_queue_from_estimates(
        q_est: &[[usize; 4]; 2],
        q_greedy_slots: &[usize; 2],
        queue_wait_age: &[[u32; 4]; 2],
        last_served_model: u8,
        max_batch_size: usize,
        n_slots: usize,
    ) -> Option<(u8, MacroBatchKind, usize)> {
        let cap_upper = if n_slots <= 100 { 1024 } else { 1536 };
        let cap_half = (max_batch_size / 2).clamp(256, cap_upper);
        let rb_ready_thresh = (n_slots / 8).clamp(8, 64);

        // 1. Anti-starvation pass: RootBelief ready/aged OR bounded-age ValueOnly/PolicyOnly.
        let mut starve_pick: Option<(u8, usize, usize, u8, u32)> = None; // (m, k, sz, prio, age)
        for (m, row) in q_est.iter().enumerate() {
            for (k, &sz) in row.iter().enumerate() {
                if sz == 0 {
                    continue;
                }
                let age = queue_wait_age[m][k];
                let prio = if k == 3 && (sz >= rb_ready_thresh || age >= 6) {
                    2u8
                } else if (k == 1 && ((sz >= 256 && age >= 8) || age >= 16))
                    || ((k == 0 || k == 2) && age >= 8)
                {
                    1u8
                } else {
                    0u8
                };
                if prio > 0 {
                    let better = match starve_pick {
                        None => true,
                        Some((pm, _, psz, pprio, page)) => {
                            (prio, age, sz, usize::from(m as u8 != last_served_model))
                                > (pprio, page, psz, usize::from(pm != last_served_model))
                        }
                    };
                    if better {
                        starve_pick = Some((m as u8, k, sz, prio, age));
                    }
                }
            }
        }
        if let Some((best_m, best_k_idx, best_sz, _, _)) = starve_pick {
            let kind = match best_k_idx {
                0 => MacroBatchKind::PolicyOnly,
                1 => MacroBatchKind::ValueOnly,
                2 => MacroBatchKind::PolicyAndValue,
                _ => MacroBatchKind::RootBelief,
            };
            return Some((best_m, kind, best_sz));
        }

        // 2. Normal saturated/largest queue pass with fair model alternation when both models >= cap_half.
        let pref_m = 1u8.saturating_sub(last_served_model) as usize;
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
            2 => MacroBatchKind::PolicyAndValue,
            _ => MacroBatchKind::RootBelief,
        };
        Some((best_m, kind, best_sz))
    }

    fn select_next_queue(&self) -> Option<(u8, MacroBatchKind, usize)> {
        let (q_est, q_greedy_slots) = self.estimate_queue_sizes();
        Self::select_queue_from_estimates(
            &q_est,
            &q_greedy_slots,
            &self.queue_wait_age,
            self.last_served_model,
            self.max_batch_size,
            self.slots.len(),
        )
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
        let want_hist = kind == MacroBatchKind::RootBelief || (spec.collect_history() && !want_v21);
        let cap = self.max_batch_size;
        let mut items: Vec<(&'a GameState, &'a [ActionKey])> = Vec::with_capacity(cap.min(best_sz));
        let mut hist_trackers: Vec<Option<&'a PublicHistoryTracker>> = if want_v21 {
            Vec::with_capacity(cap.min(best_sz))
        } else {
            Vec::new()
        };
        let mut targets: Vec<(usize, usize)> = Vec::with_capacity(cap.min(best_sz));
        let mut counts: Vec<usize> = Vec::with_capacity(cap.min(best_sz));
        let mut pub_history: Vec<f32> = if want_hist {
            Vec::with_capacity(cap.min(best_sz) * PUB_HISTORY_DIM)
        } else {
            Vec::new()
        };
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
            let mut hist_emitted = false;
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
                    let zeros = [0.0f32; PUB_HISTORY_DIM];
                    if kind == MacroBatchKind::PolicyOnly {
                        search.collect_pending_policy_with_hist_and_trackers(
                            si,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            if want_hist { Some(&mut pub_history) } else { None },
                            if want_v21 { Some(&mut hist_trackers) } else { None },
                            &zeros,
                            cap,
                        );
                        hist_emitted = want_hist;
                        trackers_emitted = want_v21;
                    } else if kind == MacroBatchKind::ValueOnly {
                        search.collect_pending_value_with_hist_and_trackers(
                            si,
                            empty_opts,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            if want_hist { Some(&mut pub_history) } else { None },
                            if want_v21 { Some(&mut hist_trackers) } else { None },
                            &zeros,
                            &mut value_score_centers,
                            cap,
                        );
                        hist_emitted = want_hist;
                        trackers_emitted = want_v21;
                    } else if kind == MacroBatchKind::RootBelief {
                        search.collect_pending_root_belief(
                            si,
                            empty_opts,
                            &mut items,
                            &mut targets,
                            &mut counts,
                            &mut pub_history,
                            cap,
                        );
                        hist_emitted = true;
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
            if want_hist && !hist_emitted && added > 0 {
                let mut h_arr = [0.0f32; PUB_HISTORY_DIM];
                for &(st, _) in &items[prev_len..] {
                    let st_actor = st.stack.last().map_or(0, |f| f.player());
                    sl.history.encode_for_actor(st_actor, st, &mut h_arr);
                    pub_history.extend_from_slice(&h_arr);
                }
            }
        }

        let privileged = self.need_privileged_for(best_m, kind);
        let enc_v20 = spec.enc_v20();
        let enc_cfg = EncodeConfig {
            max_seats: spec.max_seats(),
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: spec.v18_housing() || enc_v20,
        };
        CollectedQueue {
            items,
            hist_trackers,
            targets,
            counts,
            pub_history,
            value_score_centers,
            enc_cfg,
            enc_v20,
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
        self.next_batch_into_v20(state_bufs, opt_bufs, None, data)
    }

    pub fn next_batch_into_v20(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        v20_global_buf: Option<&mut [f32]>,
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
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for PolicyOnly / PolicyAndValue batch".to_string(),
            ));
        }
        if self.specs[best_m as usize].enc_v20() && v20_global_buf.is_none() {
            return Err(PpoError::InvalidState(
                "enc_v20=true requires 'v20_global' staging buffer in next_batch_into".to_string(),
            ));
        }
        let opt_arg = if need_opts { opt_bufs } else { None };
        let (enc_res, privileged, targets, counts, pub_history, value_score_centers, side_counts) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let enc_res = self
                .pool
                .install(|| {
                    encode_batch_packed_v20_into(
                        &q.items,
                        q.enc_cfg,
                        q.enc_v20,
                        data,
                        state_bufs,
                        opt_arg,
                        v20_global_buf,
                    )
                })
                .map_err(PpoError::BufferTooSmall)?;
            (
                enc_res,
                q.enc_cfg.privileged,
                q.targets,
                q.counts,
                q.pub_history,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = pub_history.clone();
        }
        self.last_batch_pub_history = pub_history;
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

    pub fn next_batch_v20(&mut self, data: &GameData) -> Option<(u8, MacroBatchKind, EncodedBatchV20)> {
        assert!(self.pending_key.is_none(), "submit_evals before next_batch");
        let (q_est, _) = self.estimate_queue_sizes();
        let (best_m, kind, best_sz) = self.select_next_queue()?;
        let (batch, targets, counts, pub_history, value_score_centers) = {
            let empty_opts: [ActionKey; 0] = [];
            let q = self.collect_items_for_queue(best_m, kind, best_sz, &empty_opts);
            let batch = self
                .pool
                .install(|| encode_batch_v20(&q.items, q.enc_cfg, q.enc_v20, data));
            (batch, q.targets, q.counts, q.pub_history, q.value_score_centers)
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = pub_history.clone();
        }
        self.last_batch_pub_history = pub_history;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Some((best_m, kind, batch))
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<(u8, MacroBatchKind, EncodedBatch)> {
        self.next_batch_v20(data).map(|(m, k, bv20)| (m, k, bv20.base))
    }

    /// Encode the next pending queue in native Arkos 2.2 `enc_v21` 3-slab format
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
                "model_id={best_m} does not have enc_v21=true; call next_batch_into/next_batch_v20 instead"
            )));
        }
        let (batch, targets, counts, pub_history, value_score_centers, side_counts) = {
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
                q.pub_history,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = pub_history.clone();
        }
        self.last_batch_pub_history = pub_history;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some((best_m, kind, batch)))
    }

    /// Zero-copy `enc_v21` batch encoder writing tightly packed `(B, pack_len)` 3-slab rows directly
    /// into caller-owned pinned staging buffers (`PinnedV21SlabBuffer`).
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
                "model_id={best_m} does not have enc_v21=true; call next_batch_into/next_batch_v20 instead"
            )));
        }
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for v21 PolicyOnly / PolicyAndValue batch".to_string(),
            ));
        }
        let opt_arg = if need_opts { opt_bufs } else { None };
        let (enc_meta, targets, counts, pub_history, value_score_centers, side_counts) = {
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
                q.pub_history,
                q.value_score_centers,
                q.side_counts,
            )
        };
        self.record_queue_dispatched(best_m, kind, &q_est);
        self.last_batch_side_counts = side_counts;
        self.pending_key = Some((best_m, kind));
        self.pending_targets = targets;
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = pub_history.clone();
        }
        self.last_batch_pub_history = pub_history;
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
        self.submit_evals_with_aux(logits, values, None, None, None, data)
            .expect("submit_evals_with_aux failed");
    }

    pub fn submit_evals_with_aux(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aux_rem_turns: Option<&[f32]>,
        aux_rem_breaks: Option<&[f32]>,
        aux_proj_race: Option<&[f32]>,
        data: &GameData,
    ) -> Result<(), String> {
        self.submit_evals_full(
            logits,
            values,
            aux_rem_turns,
            aux_rem_breaks,
            aux_proj_race,
            None,
            None,
            None,
            None,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_evals_full(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aux_rem_turns: Option<&[f32]>,
        aux_rem_breaks: Option<&[f32]>,
        aux_proj_race: Option<&[f32]>,
        belief_final: Option<&[f32]>,
        belief_hand: Option<&[f32]>,
        s2_gap: Option<&[f32]>,
        opp_intent: Option<&[f32]>,
        data: &GameData,
    ) -> Result<(), String> {
        let (_mid, kind) = self
            .pending_key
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
        if kind == MacroBatchKind::RootBelief {
            if let Some(bf) = belief_final {
                let exp = targets.len() * 17;
                if bf.len() != exp {
                    return Err(format!(
                        "belief_final flat length mismatch: expected {exp}, got {}",
                        bf.len()
                    ));
                }
            }
            if let Some(bh) = belief_hand {
                let exp = targets.len() * 16;
                if bh.len() != exp {
                    return Err(format!(
                        "belief_hand flat length mismatch: expected {exp}, got {}",
                        bh.len()
                    ));
                }
            }
            if let Some(sg) = s2_gap {
                if sg.len() != targets.len() {
                    return Err(format!(
                        "s2_gap length mismatch: expected {}, got {}",
                        targets.len(),
                        sg.len()
                    ));
                }
            }
            if let Some(oi) = opp_intent {
                let exp = targets.len() * 5;
                if oi.len() != exp {
                    return Err(format!(
                        "opp_intent flat length mismatch: expected {exp}, got {}",
                        oi.len()
                    ));
                }
            }
        } else {
            if kind != MacroBatchKind::ValueOnly {
                debug_assert_eq!(off, logits.len());
            }
            if kind != MacroBatchKind::PolicyOnly {
                if values.len() != targets.len() {
                    return Err(format!(
                        "values length mismatch: expected {}, got {}",
                        targets.len(),
                        values.len()
                    ));
                }
                for (name, opt_arr) in [
                    ("aux_rem_turns", aux_rem_turns),
                    ("aux_rem_breaks", aux_rem_breaks),
                    ("aux_proj_race", aux_proj_race),
                ] {
                    if let Some(a) = opt_arr {
                        if a.len() != targets.len() {
                            return Err(format!(
                                "{name} length mismatch: expected {}, got {}",
                                targets.len(),
                                a.len()
                            ));
                        }
                    }
                }
            }
        }

        let mut slot_evals: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.slots.len()];
        for (pos, &(si, sub)) in targets.iter().enumerate() {
            slot_evals[si].push((sub, pos));
        }

        let specs = self.specs;
        let export_cfg = self.export_cfg;
        let pcr_cfg = self.pcr_cfg;
        let exit_resident = Arc::clone(&self.exit_resident);
        let sibling_resident = Arc::clone(&self.sibling_resident);
        let vsearch_resident = Arc::clone(&self.vsearch_resident);
        let unified_resident = Arc::clone(&self.unified_resident);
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
                        sl.maybe_record_vsearch(
                            export_cfg,
                            &vsearch_resident,
                            m_id,
                            0,
                            0,
                            0.0,
                            best as i32,
                        );
                        sl.step_real(&chosen, data);
                        sl.decisions += 1;
                        sl.tel[m_id as usize].decisions += 1;
                        sl.setup_next_decision(specs, export_cfg, pcr_cfg, &sibling_resident, data);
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
                            sl.tel[m_id as usize].decisions += 1;
                            sl.setup_next_decision(specs, export_cfg, pcr_cfg, &sibling_resident, data);
                        }
                    }
                    SlotMode::MacroWait {
                        model_id,
                        opts,
                        search,
                        was_full_pcr,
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
                                MacroPhase::BeamPolicy => {
                                    for &(ni, pos) in &slot_evals[si] {
                                        let (start, cnt) = offsets[pos];
                                        search.apply_beam_policy(
                                            ni,
                                            &logits[start..start + cnt],
                                            data,
                                        );
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                _ => unreachable!(),
                            },
                            MacroBatchKind::ValueOnly => match search.phase {
                                MacroPhase::NeedRootProbe => {
                                    for &(pi, pos) in &slot_evals[si] {
                                        search.apply_root_probe_value(
                                            pi,
                                            values[pos],
                                            aux_rem_turns.map(|a| a[pos]),
                                            aux_rem_breaks.map(|a| a[pos]),
                                            aux_proj_race.map(|a| a[pos]),
                                        );
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                MacroPhase::LeafValue => {
                                    for &(bi, pos) in &slot_evals[si] {
                                        search.apply_leaf_value(bi, values[pos], data);
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                MacroPhase::BeamValue => {
                                    for &(ni, pos) in &slot_evals[si] {
                                        search.apply_beam_value(ni, values[pos]);
                                    }
                                    search.after_batch_update(&mut sl.rng, data);
                                }
                                _ => unreachable!(),
                            },
                            MacroBatchKind::RootBelief => {
                                let (_, pos) = slot_evals[si][0];
                                let bf_arr: Option<[f32; 17]> = belief_final.map(|bf| {
                                    let mut arr = [0.0f32; 17];
                                    arr.copy_from_slice(&bf[pos * 17..(pos + 1) * 17]);
                                    arr
                                });
                                let bh_arr: Option<[f32; 16]> = belief_hand.map(|bh| {
                                    let mut arr = [0.0f32; 16];
                                    arr.copy_from_slice(&bh[pos * 16..(pos + 1) * 16]);
                                    arr
                                });
                                let sg_val = s2_gap.map(|sg| sg[pos]);
                                let oi_arr: Option<[f32; 5]> = opp_intent.map(|oi| {
                                    let mut arr = [0.0f32; 5];
                                    arr.copy_from_slice(&oi[pos * 5..(pos + 1) * 5]);
                                    arr
                                });
                                search.apply_root_belief(
                                    bf_arr.as_ref(),
                                    bh_arr.as_ref(),
                                    sg_val,
                                    oi_arr.as_ref(),
                                    &mut sl.rng,
                                    data,
                                );
                            }
                            MacroBatchKind::PolicyAndValue => unreachable!(),
                        }
                        if search.is_done() {
                            let res = search.take_result().expect("macro done");
                            if export_cfg.record_exit
                                && (export_cfg.exit_seat_mask & (1u8 << m_id)) != 0
                                && opts.len() > 1
                            {
                                if let Some(fk) = search.root_strategic_frame_code() {
                                    if try_reserve_cap(&exit_resident, export_cfg.exit_max_samples) {
                                        sl.pending_exit.push(search.build_exit_sample(
                                            &res,
                                            fk,
                                            sl.game_id,
                                            sl.seed,
                                            m_id,
                                        ));
                                    }
                                }
                            }
                            if export_cfg.record_sibling_leaves
                                && res.searched
                                && (export_cfg.sibling_seat_mask & (1u8 << m_id)) != 0
                            {
                                let extracted = search.extract_sibling_pairs(
                                    sl.game_id,
                                    sl.seed,
                                    export_cfg.sibling_max_pairs_per_search,
                                    export_cfg.sibling_max_worlds_per_pair,
                                );
                                for sp in extracted {
                                    if try_reserve_cap(
                                        &sibling_resident,
                                        export_cfg.sibling_max_pairs,
                                    ) {
                                        sl.pending_siblings.push(sp);
                                    } else {
                                        break;
                                    }
                                }
                            }
                            let dq_s = if export_cfg.record_vsearch_traj {
                                search.chosen_minus_greedy_q(&res)
                            } else {
                                0.0
                            };
                            let was_ov = u8::from(res.searched && res.chosen_idx != res.greedy_idx);
                            let is_full_pcr = *was_full_pcr;
                            if pcr_cfg.record_unified
                                && (pcr_cfg.unified_seat_mask & (1u8 << m_id)) != 0
                                && opts.len() > 1
                                && try_reserve_cap(&unified_resident, pcr_cfg.unified_max_samples)
                            {
                                let mut u_hist = [0.0f32; PUB_HISTORY_DIM];
                                sl.history.encode_for_actor(search.actor, &sl.state, &mut u_hist);
                                sl.pending_unified.push(search.build_unified_sample(
                                    &res,
                                    u_hist,
                                    Some(sl.history.clone()),
                                    is_full_pcr,
                                    pcr_cfg.unified_beta_imp,
                                    pcr_cfg.unified_se_floor,
                                    sl.game_id,
                                    sl.seed,
                                    m_id,
                                    sl.decisions,
                                ));
                            }
                            let chosen = opts[res.chosen_idx].clone();
                            sl.tel[m_id as usize].record_macro_result(&res, &chosen);
                            sl.maybe_record_vsearch(
                                export_cfg,
                                &vsearch_resident,
                                m_id,
                                u8::from(res.searched),
                                was_ov,
                                dq_s,
                                res.chosen_idx as i32,
                            );
                            sl.step_real(&chosen, data);
                            sl.decisions += 1;
                            sl.setup_next_decision(specs, export_cfg, pcr_cfg, &sibling_resident, data);
                        }
                    }
                    SlotMode::Finished => unreachable!(),
                }
            });
        });
        if self.export_cfg.record_exit {
            for sl in &mut self.slots {
                if matches!(sl.mode, SlotMode::Finished) && !sl.pending_exit.is_empty() {
                    self.completed_exit.extend(sl.pending_exit.drain(..));
                }
            }
        }
        if self.export_cfg.record_sibling_leaves {
            for sl in &mut self.slots {
                if !sl.pending_siblings.is_empty() {
                    self.completed_siblings.extend(sl.pending_siblings.drain(..));
                }
            }
        }
        if self.export_cfg.record_vsearch_traj {
            for sl in &mut self.slots {
                if matches!(sl.mode, SlotMode::Finished) && !sl.pending_vsearch.is_empty() {
                    self.completed_vsearch.extend(sl.pending_vsearch.drain(..));
                }
            }
        }
        if self.pcr_cfg.record_unified {
            for sl in &mut self.slots {
                if matches!(sl.mode, SlotMode::Finished) && !sl.pending_unified.is_empty() {
                    self.completed_unified.extend(sl.pending_unified.drain(..));
                }
            }
        }
        Ok(())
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
                    map_id: sl.state.map_id_for(sl.seat_a),
                    seat_maps: SmallVec::from_slice(&sl.state.seat_maps),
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
            t.side_a.merge_from(&sl.tel[0]);
            t.side_b.merge_from(&sl.tel[1]);
        }
        // Populate top-level flat fields for 100% backward compat (Side A) + symmetric Side B mirrors (`RT-71`).
        t.decisions_a = t.side_a.decisions;
        t.decisions_b = t.side_b.decisions;
        t.searches_a = t.side_a.searches;
        t.verified_a = t.side_a.verified;
        t.overrides_a = t.side_a.overrides;
        t.terminal_leaves_a = t.side_a.terminal_leaves;
        t.total_leaves_a = t.side_a.total_leaves;
        t.rollout_steps_a = t.side_a.rollout_steps;
        t.by_frame_a = t.side_a.by_frame.clone();
        t.upgrade_switch_counts = t.side_a.upgrade_switch_counts;
        t.searches_b = t.side_b.searches;
        t.verified_b = t.side_b.verified;
        t.overrides_b = t.side_b.overrides;
        t.terminal_leaves_b = t.side_b.terminal_leaves;
        t.total_leaves_b = t.side_b.total_leaves;
        t.rollout_steps_b = t.side_b.rollout_steps;
        t.by_frame_b = t.side_b.by_frame.clone();
        t.upgrade_switch_counts_b = t.side_b.upgrade_switch_counts;
        t.root_probes = t.side_a.root_probes;
        t.dynamic_endgame_triggers = t.side_a.dynamic_endgame_triggers;
        t.exact_post_crossing_decisions = t.side_a.exact_post_crossing_decisions;
        t.break_align_extensions = t.side_a.break_align_extensions;
        t.decided_fast_cuts = t.side_a.decided_fast_cuts;
        t.pre_break_boosts = t.side_a.pre_break_boosts;
        t.build_dedup_removed = t.side_a.build_dedup_removed;
        t.timed_out_decisions = t.side_a.timed_out_decisions;
        t.root_belief_queries = t.side_a.root_belief_queries;
        t.belief_final_weighted_worlds = t.side_a.belief_final_weighted_worlds;
        t.belief_hand_weighted_worlds = t.side_a.belief_hand_weighted_worlds;
        t.s2_worlds_sum = t.side_a.s2_worlds_sum;
        t.opp_intent_biased_replies = t.side_a.opp_intent_biased_replies;
        t.v6_setup_funnels = t.side_a.v6_setup_funnels;
        t.v6_action_draft_full_expansions = t.side_a.v6_action_draft_full_expansions;
        t.v6_endgame_beam_decisions = t.side_a.v6_endgame_beam_decisions;
        t.v6_endgame_beam_nodes = t.side_a.v6_endgame_beam_nodes;
        t.v6_endgame_beam_terminals = t.side_a.v6_endgame_beam_terminals;
        t.v6_cond_deepen_triggers = t.side_a.v6_cond_deepen_triggers;
        t.macro_pac_early_stops = t.side_a.macro_pac_early_stops;
        t.macro_selective_3ply_triggers = t.side_a.macro_selective_3ply_triggers;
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

/// Interactive single-position runner for `MacroSearch v4.3 / v4.3-MP` (supports `2..=4` players,
/// `max_seats=2..=4`, Public-Info v2, and zero-copy Packed-Obs).
pub struct SingleMacroRunner {
    search: MacroSearch,
    rng: GameRng,
    pool: rayon::ThreadPool,
    max_seats: usize,
    v18_housing: bool,
    enc_v20: bool,
    enc_v21: bool,
    collect_history: bool,
    opp_root_pub_history: [f32; PUB_HISTORY_DIM],
    use_privileged_value: bool,
    max_batch_size: usize,
    pending: Option<(MacroBatchKind, MacroPhase)>,
    pending_targets: Vec<usize>,
    pending_counts: Vec<usize>,
    last_root_belief_hist: Vec<f32>,
    last_batch_pub_history: Vec<f32>,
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
        Self::new_with_knowledge_and_history(
            state,
            knowledge,
            [0.0; PUB_HISTORY_DIM],
            cfg,
            det_seed,
            num_threads,
            max_batch_size,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_knowledge_and_history(
        state: &GameState,
        knowledge: Option<&PublicKnowledgeTracker>,
        root_pub_history: [f32; PUB_HISTORY_DIM],
        cfg: MacroConfig,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        data: &GameData,
    ) -> Result<Self, String> {
        Self::new_with_knowledge_and_tracker(
            state,
            knowledge,
            root_pub_history,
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
        root_pub_history: [f32; PUB_HISTORY_DIM],
        root_history: Option<&PublicHistoryTracker>,
        cfg: MacroConfig,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
        data: &GameData,
    ) -> Result<Self, String> {
        if state.over {
            return Err("game is over".to_string());
        }
        let n_p = state.n_players();
        if !(2..=N_PLAYERS).contains(&cfg.max_seats) || cfg.max_seats < n_p {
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
        let mut cfg = cfg;
        if cfg.enc_v21 {
            cfg.collect_history = true;
            cfg.v18_housing = true;
            cfg.enc_v20 = false;
        }
        let search = MacroSearch::start_with_knowledge_and_tracker(
            state,
            opts,
            cfg,
            knowledge,
            root_pub_history,
            root_history,
            data,
        );
        Ok(Self {
            search,
            rng: GameRng::fast(det_seed),
            pool,
            max_seats: cfg.max_seats,
            v18_housing: cfg.v18_housing || cfg.enc_v20 || cfg.enc_v21,
            enc_v20: cfg.enc_v20 && !cfg.enc_v21,
            enc_v21: cfg.enc_v21,
            collect_history: cfg.collect_history || cfg.enc_v21,
            opp_root_pub_history: [0.0; PUB_HISTORY_DIM],
            use_privileged_value: cfg.use_privileged_value,
            max_batch_size: max_batch_size.max(64),
            pending: None,
            pending_targets: Vec::new(),
            pending_counts: Vec::new(),
            last_root_belief_hist: Vec::new(),
            last_batch_pub_history: Vec::new(),
            last_value_score_centers: Vec::new(),
        })
    }

    pub fn set_opp_root_pub_history(&mut self, opp_hist: [f32; PUB_HISTORY_DIM]) {
        self.opp_root_pub_history = opp_hist;
    }

    pub fn set_override_root_pub_history(&mut self, v: bool) {
        self.search.set_override_root_pub_history(v);
    }

    pub fn last_root_belief_history(&self) -> &[f32] {
        &self.last_root_belief_hist
    }

    pub fn last_batch_pub_history(&self) -> &[f32] {
        &self.last_batch_pub_history
    }

    #[inline]
    pub fn enc_v20(&self) -> bool {
        self.enc_v20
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

    pub fn next_batch_v20(&mut self, data: &GameData) -> Option<(MacroBatchKind, EncodedBatchV20)> {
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
        let mut batch_hist: Vec<f32> = Vec::new();

        let mut value_score_centers: Vec<f32> = Vec::new();
        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search.collect_pending_policy_with_hist(
                    0,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    if self.collect_history {
                        Some(&mut batch_hist)
                    } else {
                        None
                    },
                    &self.opp_root_pub_history,
                    cap,
                );
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value_with_hist(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    if self.collect_history {
                        Some(&mut batch_hist)
                    } else {
                        None
                    },
                    &self.opp_root_pub_history,
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::RootBelief => {
                self.search.collect_pending_root_belief(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    &mut batch_hist,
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
            v18_housing: self.v18_housing || self.enc_v20,
        };
        let enc_v20 = self.enc_v20;
        let batch = self
            .pool
            .install(|| encode_batch_v20(&items, enc_cfg, enc_v20, data));
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = batch_hist.clone();
        }
        self.last_batch_pub_history = batch_hist;
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Some((kind, batch))
    }

    pub fn next_batch(&mut self, data: &GameData) -> Option<(MacroBatchKind, EncodedBatch)> {
        self.next_batch_v20(data).map(|(k, bv20)| (k, bv20.base))
    }

    /// Encode the next pending interactive search batch in native Arkos 2.2 `enc_v21` 3-slab format.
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
                self.search.collect_pending_policy_with_hist_and_trackers(
                    0,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    None,
                    Some(&mut trackers),
                    &self.opp_root_pub_history,
                    cap,
                );
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value_with_hist_and_trackers(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    None,
                    Some(&mut trackers),
                    &self.opp_root_pub_history,
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::RootBelief => {
                let mut bh = Vec::new();
                self.search.collect_pending_root_belief(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    &mut bh,
                    cap,
                );
                trackers.resize(items.len(), self.search.root_history.as_ref());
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
        self.last_batch_pub_history.clear();
        if kind == MacroBatchKind::ValueOnly {
            self.last_value_score_centers = value_score_centers;
        } else {
            self.last_value_score_centers.clear();
        }
        Ok(Some((kind, batch)))
    }

    /// Zero-copy packed encoding into caller-owned staging buffers.
    /// Does NOT mutate pending state if `PpoError::BufferTooSmall` is returned so caller may grow and retry.
    pub fn next_batch_into(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        data: &GameData,
    ) -> Result<Option<PackedSingleMacroMeta>, PpoError> {
        self.next_batch_into_v20(state_bufs, opt_bufs, None, data)
    }

    pub fn next_batch_into_v20(
        &mut self,
        state_bufs: &mut PackedStateBuffers<'_>,
        opt_bufs: Option<&mut PackedOptionBuffers<'_>>,
        v20_global_buf: Option<&mut [f32]>,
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
        let need_opts = !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
        if need_opts && opt_bufs.is_none() {
            return Err(PpoError::InvalidState(
                "option buffers required for PolicyOnly batch".to_string(),
            ));
        }
        if self.enc_v20 && v20_global_buf.is_none() {
            return Err(PpoError::InvalidState(
                "enc_v20=true requires 'v20_global' staging buffer in SingleMacroRunner::next_batch_into".to_string(),
            ));
        }
        let phase = self.search.phase;
        let cap = self.max_batch_size;
        let empty_opts: [ActionKey; 0] = [];
        let mut items: Vec<(&GameState, &[ActionKey])> = Vec::new();
        let mut raw_targets: Vec<(usize, usize)> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut batch_hist: Vec<f32> = Vec::new();
        let mut value_score_centers: Vec<f32> = Vec::new();

        match kind {
            MacroBatchKind::PolicyOnly => {
                self.search.collect_pending_policy_with_hist(
                    0,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    if self.collect_history {
                        Some(&mut batch_hist)
                    } else {
                        None
                    },
                    &self.opp_root_pub_history,
                    cap,
                );
            }
            MacroBatchKind::ValueOnly => {
                self.search.collect_pending_value_with_hist(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    if self.collect_history {
                        Some(&mut batch_hist)
                    } else {
                        None
                    },
                    &self.opp_root_pub_history,
                    &mut value_score_centers,
                    cap,
                );
            }
            MacroBatchKind::RootBelief => {
                self.search.collect_pending_root_belief(
                    0,
                    &empty_opts,
                    &mut items,
                    &mut raw_targets,
                    &mut counts,
                    &mut batch_hist,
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
            v18_housing: self.v18_housing || self.enc_v20,
        };
        let opt_arg = if need_opts { opt_bufs } else { None };
        let enc_v20 = self.enc_v20;
        let enc_res = self
            .pool
            .install(|| {
                encode_batch_packed_v20_into(
                    &items,
                    enc_cfg,
                    enc_v20,
                    data,
                    state_bufs,
                    opt_arg,
                    v20_global_buf,
                )
            })
            .map_err(PpoError::BufferTooSmall)?;
        self.pending = Some((kind, phase));
        self.pending_targets = raw_targets.into_iter().map(|(_, sub)| sub).collect();
        self.pending_counts = counts;
        if kind == MacroBatchKind::RootBelief {
            self.last_root_belief_hist = batch_hist.clone();
        }
        self.last_batch_pub_history = batch_hist;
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

    pub fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        self.search.set_elapsed_ms_override(ms);
    }

    pub fn submit_evals(
        &mut self,
        logits: &[f32],
        values: &[f32],
        data: &GameData,
    ) -> Result<(), String> {
        self.submit_evals_with_aux(logits, values, None, None, None, data)
    }

    pub fn submit_evals_with_aux(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aux_rem_turns: Option<&[f32]>,
        aux_rem_breaks: Option<&[f32]>,
        aux_proj_race: Option<&[f32]>,
        data: &GameData,
    ) -> Result<(), String> {
        self.submit_evals_full(
            logits,
            values,
            aux_rem_turns,
            aux_rem_breaks,
            aux_proj_race,
            None,
            None,
            None,
            None,
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_evals_full(
        &mut self,
        logits: &[f32],
        values: &[f32],
        aux_rem_turns: Option<&[f32]>,
        aux_rem_breaks: Option<&[f32]>,
        aux_proj_race: Option<&[f32]>,
        belief_final: Option<&[f32]>,
        belief_hand: Option<&[f32]>,
        s2_gap: Option<&[f32]>,
        opp_intent: Option<&[f32]>,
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
        if kind == MacroBatchKind::RootBelief {
            if let Some(bf) = belief_final {
                let exp = targets.len() * 17;
                if bf.len() != exp {
                    return Err(format!(
                        "belief_final flat length mismatch: expected {exp}, got {}",
                        bf.len()
                    ));
                }
            }
            if let Some(bh) = belief_hand {
                let exp = targets.len() * 16;
                if bh.len() != exp {
                    return Err(format!(
                        "belief_hand flat length mismatch: expected {exp}, got {}",
                        bh.len()
                    ));
                }
            }
            if let Some(sg) = s2_gap {
                if sg.len() != targets.len() {
                    return Err(format!(
                        "s2_gap length mismatch: expected {}, got {}",
                        targets.len(),
                        sg.len()
                    ));
                }
            }
            if let Some(oi) = opp_intent {
                let exp = targets.len() * 5;
                if oi.len() != exp {
                    return Err(format!(
                        "opp_intent flat length mismatch: expected {exp}, got {}",
                        oi.len()
                    ));
                }
            }
        } else {
            if kind != MacroBatchKind::ValueOnly && off != logits.len() {
                return Err(format!(
                    "logits length mismatch: expected {off}, got {}",
                    logits.len()
                ));
            }
            if kind != MacroBatchKind::PolicyOnly {
                if values.len() != targets.len() {
                    return Err(format!(
                        "values length mismatch: expected {}, got {}",
                        targets.len(),
                        values.len()
                    ));
                }
                for (name, opt_arr) in [
                    ("aux_rem_turns", aux_rem_turns),
                    ("aux_rem_breaks", aux_rem_breaks),
                    ("aux_proj_race", aux_proj_race),
                ] {
                    if let Some(a) = opt_arr {
                        if a.len() != targets.len() {
                            return Err(format!(
                                "{name} length mismatch: expected {}, got {}",
                                targets.len(),
                                a.len()
                            ));
                        }
                    }
                }
            }
        }

        match phase {
            MacroPhase::NeedRootPolicy => {
                let (start, cnt) = offsets[0];
                self.search
                    .apply_root_policy(&logits[start..start + cnt], &mut self.rng, data);
            }
            MacroPhase::NeedRootBelief => {
                let bf_arr: Option<[f32; 17]> = belief_final.map(|bf| {
                    let mut arr = [0.0f32; 17];
                    arr.copy_from_slice(&bf[0..17]);
                    arr
                });
                let bh_arr: Option<[f32; 16]> = belief_hand.map(|bh| {
                    let mut arr = [0.0f32; 16];
                    arr.copy_from_slice(&bh[0..16]);
                    arr
                });
                let sg_val = s2_gap.map(|sg| sg[0]);
                let oi_arr: Option<[f32; 5]> = opp_intent.map(|oi| {
                    let mut arr = [0.0f32; 5];
                    arr.copy_from_slice(&oi[0..5]);
                    arr
                });
                self.search.apply_root_belief(
                    bf_arr.as_ref(),
                    bh_arr.as_ref(),
                    sg_val,
                    oi_arr.as_ref(),
                    &mut self.rng,
                    data,
                );
            }
            MacroPhase::NeedRootProbe => {
                for (&pi, (idx, &val)) in targets.iter().zip(values.iter().enumerate()) {
                    self.search.apply_root_probe_value(
                        pi,
                        val,
                        aux_rem_turns.map(|a| a[idx]),
                        aux_rem_breaks.map(|a| a[idx]),
                        aux_proj_race.map(|a| a[idx]),
                    );
                }
                self.search.after_batch_update(&mut self.rng, data);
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
            MacroPhase::BeamPolicy => {
                for (&ni, &(start, cnt)) in targets.iter().zip(offsets.iter()) {
                    self.search
                        .apply_beam_policy(ni, &logits[start..start + cnt], data);
                }
                self.search.after_batch_update(&mut self.rng, data);
            }
            MacroPhase::BeamValue => {
                for (&ni, &val) in targets.iter().zip(values.iter()) {
                    self.search.apply_beam_value(ni, val);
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
    use arknova_core::ids::ActionKind;
    use arknova_core::public_events::capture_public_events;
    use arknova_encode::v17::{encode_batch, EncodeConfig};

    fn mock_public_eval(
        st: &GameState,
        opts: &[ActionKey],
        privileged: bool,
        data: &GameData,
    ) -> (Vec<f32>, f32) {
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let b = encode_batch(&[(st, opts)], cfg, data);
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &x in &b.scalars {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        for &x in &b.sets {
            h ^= x as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        if privileged {
            for &x in &b.priv_sets {
                h ^= x as u64;
                h = h.wrapping_mul(0x100_0000_01B3);
            }
        }
        let val = (((h & 0xFFFF) as f32) / 32768.0) - 1.0;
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
            let l = (((oh & 0xFFFF) as f32) / 32768.0) - 1.0;
            logits.push(l * 0.25);
        }
        (logits, val)
    }

    fn scramble_opp_hidden(state: &GameState, actor: u8) -> GameState {
        let mut s = state.clone();
        let opp = 1 - (actor as usize);
        let mut pool = Vec::new();
        pool.extend_from_slice(&s.deck);
        let opp_h = s.players[opp].hand.len();
        pool.extend_from_slice(&s.players[opp].hand);
        let opp_s = s.players[opp].stored_cards.len();
        pool.extend_from_slice(&s.players[opp].stored_cards);
        pool.reverse();
        let mut pos = 0;
        s.players[opp].hand = pool[pos..pos + opp_h].to_vec();
        pos += opp_h;
        s.players[opp].stored_cards = SmallVec::from_slice(&pool[pos..pos + opp_s]);
        pos += opp_s;
        s.deck = pool[pos..].to_vec();
        s.final_deck.reverse();
        s
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single(
        st: &GameState,
        pk: Option<&PublicKnowledgeTracker>,
        cfg: MacroConfig,
        det_seed: u64,
        aux_rt: Option<f32>,
        aux_rb: Option<f32>,
        aux_pr: Option<f32>,
        force_v_det: Option<f32>,
        elapsed_override: Option<u32>,
        gd: &GameData,
    ) -> MacroResult {
        let mut runner = SingleMacroRunner::new_with_knowledge(st, pk, cfg, det_seed, 2, 256, gd).unwrap();
        let mut step_n = 0usize;
        while let Some((kind, batch)) = runner.next_batch(gd) {
            step_n += 1;
            if let Some(ov) = elapsed_override {
                // Inject simulated timeout right after Stage 0 completes
                if step_n >= 3 {
                    runner.set_elapsed_ms_override(Some(ov));
                }
            }
            let bs = batch.counts.len();
            let mut logits = Vec::new();
            let mut vals = Vec::new();
            match kind {
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    logits.resize(tot, 0.0f32);
                    // deterministic logits keyed by batch scalars & option_words
                    let mut off = 0usize;
                    for (bi, &cnt_i) in batch.counts.iter().enumerate() {
                        let cnt = cnt_i as usize;
                        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (cnt as u64);
                        let sc_w = batch.scalars.len() / bs.max(1);
                        for &x in &batch.scalars[bi * sc_w..(bi + 1) * sc_w] {
                            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.to_bits() as u64);
                        }
                        for j in 0..cnt {
                            let oi = off + j;
                            let mut oh = h ^ (j as u64);
                            for k in 0..3 {
                                oh = oh.wrapping_mul(0x94D0_49BB_1331_11EB)
                                    ^ (batch.option_words[oi * 3 + k] as u64);
                            }
                            for k in 0..5 {
                                oh = oh.wrapping_mul(0xD1B5_4A32_D192_ED03)
                                    ^ (batch.option_cards[oi * 5 + k] as u64);
                            }
                            logits[oi] = ((((oh >> 16) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.25;
                        }
                        off += cnt;
                    }
                }
                MacroBatchKind::ValueOnly => {
                    vals.resize(bs, 0.0f32);
                    let sc_w = batch.scalars.len() / bs.max(1);
                    let ps_w = batch.priv_sets.len() / bs.max(1);
                    for bi in 0..bs {
                        if let Some(fv) = force_v_det {
                            vals[bi] = fv;
                        } else {
                            let mut h = 0x517C_C1B7_2722_0A95u64;
                            for &x in &batch.scalars[bi * sc_w..(bi + 1) * sc_w] {
                                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.to_bits() as u64);
                            }
                            if ps_w > 0 {
                                for &x in &batch.priv_sets[bi * ps_w..(bi + 1) * ps_w] {
                                    h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (x as u64);
                                }
                            }
                            vals[bi] = (((h >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.5;
                        }
                    }
                }
                MacroBatchKind::PolicyAndValue | MacroBatchKind::RootBelief => unreachable!(),
            }
            let rt_vec = aux_rt.map(|v| vec![v; bs]);
            let rb_vec = aux_rb.map(|v| vec![v; bs]);
            let pr_vec = aux_pr.map(|v| vec![v; bs]);
            runner
                .submit_evals_with_aux(
                    &logits,
                    &vals,
                    rt_vec.as_deref(),
                    rb_vec.as_deref(),
                    pr_vec.as_deref(),
                    gd,
                )
                .unwrap();
        }
        runner.take_result_bundle(gd).unwrap().0
    }

    fn advance_to_midgame(seed: u64, map_id: MapId, turns: usize, gd: &GameData) -> (GameState, [PublicKnowledgeTracker; 2]) {
        let (mut st, init_evs) = public_events::capture_public_events_ret(|| {
            engine::new_game_with_map(seed, map_id, gd, false)
        });
        let mut pks = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];
        for pk in &mut pks {
            pk.observe_all(&init_evs);
        }
        let mut steps = 0usize;
        while !st.over && (macro_total_turns(&st) < turns as i32 || !matches!(st.stack.last(), Some(Frame::Turn { .. }))) && steps < 400 {
            let opts = engine::legal_options(&st, gd);
            if opts.is_empty() {
                break;
            }
            let evs = capture_public_events(|| {
                engine::step_trusted(&mut st, &opts[0], gd);
            });
            for pk in &mut pks {
                pk.observe_all(&evs);
            }
            steps += 1;
        }
        (st, pks)
    }

    #[test]
    fn v5_e0_default_flags_off_deterministic_and_zero_leak() {
        let gd = game_data();
        let (st, pks) = advance_to_midgame(20269901, MapId::Plan11, 14, gd);
        let actor = engine::to_move(&st);
        let scram = scramble_opp_hidden(&st, actor);
        let cfg = MacroConfig {
            num_worlds: 6,
            horizon_turns: 4,
            max_cands: 4,
            halving_first_worlds: 3,
            opp_reply_cands: 2,
            opp_pikl_eta: 6.0,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let r1 = run_single(&st, Some(&pks[actor as usize]), cfg, 777, None, None, None, None, None, gd);
        let r2 = run_single(&scram, Some(&pks[actor as usize]), cfg, 777, None, None, None, None, None, gd);
        assert!(r1.searched);
        assert!(!r1.root_probed, "E0 default must NOT enter NeedRootProbe!");
        assert!(!r1.exact_post_crossing);
        assert!(!r1.dynamic_endgame_triggered);
        assert_eq!(r1.chosen_idx, r2.chosen_idx);
        assert_eq!(r1.cand_scores, r2.cand_scores);
        assert_eq!(r1.total_leaves, r2.total_leaves);
    }

    #[test]
    fn v5_e1_aux_root_probe_zero_leak_and_dynamic_endgame_trigger() {
        let gd = game_data();
        let (mut st, pks) = advance_to_midgame(20269902, MapId::PlanA, 14, gd);
        // Ensure static VP is strictly below -22 so static endgame is FALSE!
        st.players[0].appeal = 10;
        st.players[0].conservation = 2;
        st.players[1].appeal = 10;
        st.players[1].conservation = 2;
        assert!(!macro_is_endgame(&st, -22));
        let actor = engine::to_move(&st);
        let scram = scramble_opp_hidden(&st, actor);
        let cfg = MacroConfig {
            num_worlds: 4,
            endgame_worlds: 6,
            horizon_turns: 6,
            endgame_horizon_turns: 6,
            max_cands: 3,
            endgame_vp_thresh: -22,
            use_public_info_v2: true,
            v5_aux_root_gating: true,
            v5_root_probe_worlds: 4,
            v5_endgame_rem_turns_thresh: 6.5,
            ..MacroConfig::default()
        };
        // Pass rem_turns_hat = 4.5 <= 6.5 -> MUST dynamically trigger endgame with 0-bit zero-leak!
        let r1 = run_single(&st, Some(&pks[actor as usize]), cfg, 888, Some(4.5), Some(0.2), Some(0.45), None, None, gd);
        let r2 = run_single(&scram, Some(&pks[actor as usize]), cfg, 888, Some(4.5), Some(0.2), Some(0.45), None, None, gd);
        assert!(r1.root_probed);
        assert!(r1.dynamic_endgame_triggered, "rem_turns_hat=4.5 must trigger dynamic endgame!");
        assert!((r1.root_rem_turns_hat.unwrap() - 4.5).abs() < 1e-5);
        assert_eq!(r1.root_v_det_mean.unwrap().to_bits(), r2.root_v_det_mean.unwrap().to_bits());
        assert_eq!(r1.chosen_idx, r2.chosen_idx);
        assert_eq!(r1.cand_scores, r2.cand_scores);
    }

    #[test]
    fn v5_e1_post_crossing_exact_2ply_expectimax_zero_leaf_error() {
        let gd = game_data();
        let (mut st, pks) = advance_to_midgame(20269903, MapId::Map0, 14, gd);
        let actor = engine::to_move(&st);
        // Simulate crossing already triggered by actor (so opp gets 1 final turn, or opp triggered and actor gets final turn!)
        st.end_by = Some(1 - actor);
        st.final_turns = Some(2);
        st.players[0].appeal = 65;
        st.players[0].conservation = 18;
        st.players[1].appeal = 62;
        st.players[1].conservation = 17;
        let scram = scramble_opp_hidden(&st, actor);
        let cfg = MacroConfig {
            num_worlds: 6,
            max_cands: 4,
            use_public_info_v2: true,
            v5_exact_post_crossing: true,
            v5_post_crossing_worlds: 8,
            v5_post_crossing_max_cands: 6,
            v5_post_crossing_macro_sub: 3,
            v5_post_crossing_opp_replies: 3,
            traj_val_turn: 4,
            traj_val_weight: 0.45,
            soft_term_anchor_turns: 2,
            ..MacroConfig::default()
        };
        let r1 = run_single(&st, Some(&pks[actor as usize]), cfg, 999, None, None, None, None, None, gd);
        let r2 = run_single(&scram, Some(&pks[actor as usize]), cfg, 999, None, None, None, None, None, gd);
        assert!(r1.searched);
        assert!(r1.exact_post_crossing, "end_by.is_some() must enter exact post-crossing 2-Ply Expectimax!");
        assert_eq!(
            r1.terminal_leaves, r1.total_leaves,
            "Post-crossing exact solver must reach 100% terminal leaves with 0 leaf value error!"
        );
        assert!(r1.total_leaves >= 8);
        assert_eq!(r1.chosen_idx, r2.chosen_idx);
        assert_eq!(r1.cand_scores, r2.cand_scores);
    }

    #[test]
    fn v5_e2c_decided_fast_cut_and_stage_boundary_time_budget_preserve_crn() {
        let gd = game_data();
        let (mut st, pks) = advance_to_midgame(20269904, MapId::Plan3a, 14, gd);
        // Pin midgame non-endgame / non-pre-break state to cleanly isolate decided-game fast-cut
        st.break_pos = 0;
        st.players[0].appeal = 12;
        st.players[0].conservation = 2;
        st.players[1].appeal = 12;
        st.players[1].conservation = 2;
        let actor = engine::to_move(&st);
        let scram = scramble_opp_hidden(&st, actor);

        // 1) Decided-game fast-cut strictly from Stage-0 determinized mean |E[V_world(det)]| = 0.92 > 0.85
        let cfg_cut = MacroConfig {
            num_worlds: 16,
            horizon_turns: 4,
            max_cands: 3,
            halving_first_worlds: 0,
            verify_extra_worlds: 8,
            use_public_info_v2: true,
            v5_adaptive_windows: true,
            v5_root_probe_worlds: 4,
            v5_decided_v_thresh: 0.85,
            v5_decided_worlds: 6,
            ..MacroConfig::default()
        };
        let rc1 = run_single(&st, Some(&pks[actor as usize]), cfg_cut, 1001, Some(16.0), Some(2.0), Some(0.1), Some(0.92), None, gd);
        let rc2 = run_single(&scram, Some(&pks[actor as usize]), cfg_cut, 1001, Some(16.0), Some(2.0), Some(0.1), Some(0.92), None, gd);
        assert!(rc1.decided_fast_cut, "|E[V_world(det)]|=0.92 > 0.85 must trigger zero-leak decided fast-cut!");
        assert!(!rc1.verified, "Decided fast-cut must suppress Stage 2 verification!");
        assert_eq!(rc1.chosen_idx, rc2.chosen_idx);
        assert_eq!(rc1.cand_scores, rc2.cand_scores);

        // 2) Stage-boundary `time_budget_ms` stops cleanly before Stage 1 while preserving exact CRN pairing!
        let cfg_to = MacroConfig {
            num_worlds: 12,
            horizon_turns: 3,
            max_cands: 3,
            halving_first_worlds: 4,
            verify_extra_worlds: 6,
            use_public_info_v2: true,
            time_budget_ms: 50,
            ..MacroConfig::default()
        };
        let rt = run_single(&st, Some(&pks[actor as usize]), cfg_to, 1002, None, None, None, None, Some(100), gd);
        assert!(rt.searched);
        assert_eq!(rt.timed_out_stage, 1, "Simulated elapsed=100ms >= 50ms must cleanly halt at Stage 1 boundary!");
        assert!(!rt.cand_scores.is_empty());
        assert!(rt.cand_scores.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn v5_e1_break_alignment_and_e2b_build_integration() {
        let gd = game_data();
        // Force a state with break_left == 1 right before horizon!
        let (mut st, pks) = advance_to_midgame(20269905, MapId::Plan13, 12, gd);
        st.break_pos = T::BREAK_TRACK_2P - 1; // break_left == 1 <= 2!
        let actor = engine::to_move(&st);
        let cfg = MacroConfig {
            num_worlds: 4,
            horizon_turns: 2,
            max_cands: 3,
            use_public_info_v2: true,
            v5_aux_root_gating: true,
            v5_root_probe_worlds: 3,
            v5_break_align_thresh: 2,
            v5_break_align_max_extra_steps: 3,
            v5_adaptive_windows: true,
            v5_pre_break_thresh: 3,
            v5_pre_break_worlds: 6,
            v5_pre_break_opp_replies: 3,
            ..MacroConfig::default()
        };
        let res = run_single(&st, Some(&pks[actor as usize]), cfg, 1003, Some(18.0), Some(2.0), Some(0.1), None, None, gd);
        assert!(res.searched);
        assert!(res.pre_break_boosted, "break_left=1 <= 3 must boost Pre-Break window!");

        // Dedicated Break-Boundary Alignment test: horizon=2 with break_left=2 ensures branches reach
        // `target_turns` inside `advance_branch_in_place` with `break_left in 1..=2`, firing alignment!
        let mut st_ba = st.clone();
        st_ba.break_pos = T::BREAK_TRACK_2P - 2; // break_left == 2
        let cfg_ba = MacroConfig {
            num_worlds: 4,
            horizon_turns: 2,
            max_cands: 3,
            use_public_info_v2: true,
            v5_aux_root_gating: false, // keep exact H=2 without dynamic clamping to 10!
            v5_break_align_thresh: 2,
            v5_break_align_max_extra_steps: 3,
            ..MacroConfig::default()
        };
        let res_ba = run_single(&st_ba, Some(&pks[actor as usize]), cfg_ba, 1005, None, None, None, None, None, gd);
        assert!(res_ba.searched);
        assert!(
            res_ba.break_align_extensions > 0,
            "Break-Boundary Alignment in advance_branch_in_place MUST fire when horizon leaf has break_left <= 2!"
        );

        // Exercise E2b `ActBuild` root path directly
        let (mut st_b, _) = advance_to_midgame(20269906, MapId::Map0, 2, gd);
        let opts = engine::legal_options(&st_b, gd);
        if let Some(bi) = opts.iter().position(|o| matches!(o, ActionKey::Act { action: ActionKind::Build, .. })) {
            engine::step_trusted(&mut st_b, &opts[bi], gd);
            if matches!(st_b.stack.last(), Some(Frame::ActBuild { .. })) {
                let cfg_b = MacroConfig {
                    num_worlds: 4,
                    horizon_turns: 2,
                    max_cands: 4,
                    v5_build_top2_strat: true,
                    v5_build_exact_dedup: true,
                    ..MacroConfig::default()
                };
                let rb = run_single(&st_b, None, cfg_b, 1004, None, None, None, None, None, gd);
                assert!(rb.searched);
                assert!(rb.cand_scores.iter().all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn v5_h2h_runner_smoke_with_v5_telemetry() {
        let gd = game_data();
        let spec_a = UnifiedAgentSpec::Macro(MacroConfig {
            num_worlds: 2,
            opening_worlds: 2,
            endgame_worlds: 2,
            horizon_turns: 2,
            opening_horizon_turns: 2,
            endgame_horizon_turns: 4,
            max_cands: 2,
            opening_max_cands: 2,
            skip_p1_thresh: 0.50,
            use_public_info_v2: true,
            v5_aux_root_gating: true,
            v5_root_probe_worlds: 2,
            v5_exact_post_crossing: true,
            v5_post_crossing_worlds: 2,
            v5_post_crossing_max_cands: 3,
            v5_build_top2_strat: true,
            v5_build_exact_dedup: true,
            ..MacroConfig::default()
        });
        let spec_b = UnifiedAgentSpec::Greedy {
            v18_housing: true,
            max_seats: 2,
            enc_v20: false,
            enc_v21: false,
            collect_history: false,
        };
        let mut runner = MacroH2HRunner::new(
            &[(20269910, 0)],
            &[MapId::Plan9],
            spec_a,
            spec_b,
            20261205,
            2,
            256,
            false,
            gd,
        );
        let mut step_rng = GameRng::fast(20269999);
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
            let logits: Vec<f32> = if kind == MacroBatchKind::ValueOnly {
                Vec::new()
            } else {
                // Mildly varied pseudo-random logits so mock players actually finish a full Ark Nova game!
                (0..tot)
                    .map(|_| ((step_rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                    .collect()
            };
            let vals = vec![0.1f32; if kind == MacroBatchKind::PolicyOnly { 0 } else { bs }];
            let rt = if kind == MacroBatchKind::PolicyOnly { None } else { Some(vec![15.0f32; bs]) };
            let rb = if kind == MacroBatchKind::PolicyOnly { None } else { Some(vec![2.0f32; bs]) };
            let pr = if kind == MacroBatchKind::PolicyOnly { None } else { Some(vec![0.1f32; bs]) };
            runner
                .submit_evals_with_aux(&logits, &vals, rt.as_deref(), rb.as_deref(), pr.as_deref(), gd)
                .unwrap();
        }
        assert!(runner.is_done(), "MacroH2HRunner must finish cleanly without stalling on NeedRootProbe!");
        let res = runner.results(gd);
        assert_eq!(res.len(), 1);
        assert!(!res[0].truncated, "Game must finish cleanly with truncated=false!");
        let tel = runner.telemetry();
        assert!(tel.decisions_a > 0);
        assert!(tel.root_probes > 0, "E1 NeedRootProbe must actually execute and increment root_probes!");
        let _ = mock_public_eval; // keep helper used
    }
    #[test]
    fn v5_root_belief_zero_leak_and_s2_adaptive_worlds_scaling() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(20265511, MapId::Map0, gd, false);
        let mut trackers = [
            PublicKnowledgeTracker::new(0),
            PublicKnowledgeTracker::new(1),
        ];
        // Advance past opening into mid-game Turn
        for _ in 0..16 {
            let opts = engine::legal_options(&st, gd);
            if opts.is_empty() || st.over {
                break;
            }
            let evs = capture_public_events(|| {
                engine::step_trusted(&mut st, &opts[0], gd);
            });
            for tk in &mut trackers {
                tk.observe_all(&evs);
            }
        }
        let actor = engine::to_move(&st);
        let opp = 1 - actor as usize;
        st.players[opp].turns_taken = 12;
        st.final_card_discarded = true;
        if let Some(t1) = st.deck.pop() {
            st.players[opp].tucked.push(t1);
        }
        if let Some(fd) = st.final_deck.pop() {
            st.final_discard.push(fd);
            let ev = arknova_core::public_events::PublicEvent::FinalDiscardToPile {
                player: actor,
                cards: vec![fd],
            };
            trackers[actor as usize].observe(&ev);
        }

        // Scramble all 6 hidden zones while keeping public state + actor private hand/finals identical
        let mut scram = st.clone();
        scram.deck.reverse();
        scram.players[opp].hand.reverse();
        scram.players[opp].final_cards.reverse();
        scram.final_deck.reverse();
        let _ = scram.rng.randrange(1 << 20);

        let run_one = |s: &GameState, use_belief: bool, use_s2: bool, s2_gap_val: f32| -> (MacroResult, usize) {
            let cfg = MacroConfig {
                num_worlds: 12,
                horizon_turns: 4,
                max_cands: 3,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                use_public_info_v2: true,
                use_learned_belief: use_belief,
                belief_final_temp: if use_belief { 0.8 } else { 0.0 },
                belief_final_min_turn: 6,
                belief_hand_beta: if use_belief { 0.4 } else { 0.0 },
                belief_hand_mode: if use_belief {
                    determinize::BeliefHandMode::Legacy
                } else {
                    determinize::BeliefHandMode::Off
                },
                s2_adaptive_worlds: use_s2,
                s2_gap_lo: 0.08,
                s2_gap_hi: 0.22,
                s2_lo_mult: 0.70,
                s2_hi_mult: 1.50,
                ..MacroConfig::default()
            };
            let mut runner = SingleMacroRunner::new_with_knowledge(
                s,
                Some(&trackers[actor as usize]),
                cfg,
                20265599,
                1,
                256,
                gd,
            )
            .unwrap();
            let mut belief_batches = 0usize;
            while let Some((peek_kind, peek_priv)) = runner.peek_next_batch() {
                if peek_kind == MacroBatchKind::RootBelief {
                    assert!(!peek_priv, "SingleMacroRunner RootBelief peek must report privileged=false!");
                }
                let (kind, batch) = runner.next_batch(gd).unwrap();
                assert_eq!(kind, peek_kind);
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        let mut logits = vec![0.0f32; tot];
                        let mut off = 0usize;
                        for (bi, &cnt_i) in batch.counts.iter().enumerate() {
                            let cnt = cnt_i as usize;
                            for oi in 0..cnt {
                                logits[off + oi] = -0.05 * (oi as f32) + 0.01 * ((bi % 5) as f32);
                            }
                            off += cnt;
                        }
                        runner.submit_evals_full(&logits, &[], None, None, None, None, None, None, None, gd).unwrap();
                    }
                    MacroBatchKind::ValueOnly => {
                        let vals: Vec<f32> = (0..bs)
                            .map(|bi| {
                                let sc_w = batch.scalars.len() / bs.max(1);
                                let mut h = 0x9E37_79B9_7F4A_7C15u64;
                                for &x in &batch.scalars[bi * sc_w..(bi + 1) * sc_w] {
                                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.to_bits() as u64);
                                }
                                ((h & 0xFFFF) as f32 / 32768.0) - 1.0
                            })
                            .collect();
                        runner.submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd).unwrap();
                    }
                    MacroBatchKind::RootBelief => {
                        belief_batches += 1;
                        // RootBelief MUST NEVER populate privileged tensors!
                        assert!(
                            batch.priv_sets.iter().all(|&x| x == 0)
                                && batch.priv_positions.iter().all(|&x| x == 0.0)
                                && batch.priv_scalars.iter().all(|&x| x == 0.0),
                            "RootBelief batch must be strictly public-only (all priv tensors zero)!"
                        );
                        let mut bf = Vec::with_capacity(bs * 17);
                        let mut bh = Vec::with_capacity(bs * 16);
                        let sg = vec![s2_gap_val; bs];
                        for _ in 0..bs {
                            for j in 0..17 {
                                bf.push(((j as f32) - 8.0) * 0.25);
                            }
                            for j in 0..16 {
                                bh.push(if j % 2 == 0 { 0.4 } else { -0.2 });
                            }
                        }
                        runner
                            .submit_evals_full(&[], &[], None, None, None, Some(&bf), Some(&bh), Some(&sg), None, gd)
                            .unwrap();
                    }
                    MacroBatchKind::PolicyAndValue => unreachable!(),
                }
            }
            (runner.take_result_bundle(gd).unwrap().0, belief_batches)
        };

        // 1. Flags OFF: zero RootBelief batches!
        let (r_off, nb_off) = run_one(&st, false, false, 0.15);
        assert_eq!(nb_off, 0);
        assert!(!r_off.root_belief_queried);
        assert_eq!(r_off.belief_final_weighted_worlds, 0);
        assert_eq!(r_off.belief_hand_weighted_worlds, 0);

        // 2. Flags ON + 6-Zone Zero-Leak: real vs scrambled MUST be bit-identical!
        let (r_lo, nb_lo) = run_one(&st, true, true, 0.02);
        let (r_lo_scram, _) = run_one(&scram, true, true, 0.02);
        assert_eq!(nb_lo, 1);
        assert!(r_lo.root_belief_queried);
        assert!(r_lo.belief_final_weighted_worlds > 0);
        assert!(r_lo.belief_hand_weighted_worlds > 0);
        assert_eq!(r_lo.chosen_idx, r_lo_scram.chosen_idx);
        assert_eq!(r_lo.cand_scores, r_lo_scram.cand_scores);
        assert_eq!(r_lo.s2_worlds_chosen, r_lo_scram.s2_worlds_chosen);

        // 3. S2 Adaptive Worlds: high gap (0.30) MUST allocate strictly more worlds than low gap (0.02)!
        let (r_hi, nb_hi) = run_one(&st, true, true, 0.30);
        assert_eq!(nb_hi, 1);
        assert!(
            r_hi.s2_worlds_chosen > r_lo.s2_worlds_chosen,
            "S2 high gap ({}) must allocate more worlds than low gap ({})",
            r_hi.s2_worlds_chosen,
            r_lo.s2_worlds_chosen
        );
    }

    #[test]
    fn v5_h2h_runner_e2e_with_root_belief_and_s2_adaptive_worlds() {
        let gd = game_data();
        let cfg_a = MacroConfig {
            num_worlds: 8,
            opening_worlds: 8,
            endgame_worlds: 8,
            horizon_turns: 2,
            max_cands: 2,
            skip_p1_thresh: 0.99,
            turn_skip_p1_thresh: 0.99,
            use_public_info_v2: true,
            use_learned_belief: true,
            belief_final_temp: 0.7,
            belief_final_min_turn: 4,
            belief_hand_beta: 0.3,
            belief_hand_mode: determinize::BeliefHandMode::Legacy,
            s2_adaptive_worlds: true,
            s2_gap_lo: 0.08,
            s2_gap_hi: 0.22,
            s2_lo_mult: 0.75,
            s2_hi_mult: 1.50,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20265588, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_a),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20265588,
            2,
            256,
            false,
            gd,
        );
        let mut step_rng = GameRng::fast(20265588);
        let mut root_belief_batches = 0usize;
        while let Some((_pm, pk, ppriv)) = runner.peek_next_batch() {
            if pk == MacroBatchKind::RootBelief {
                assert!(!ppriv, "MacroH2HRunner RootBelief peek must report privileged=false!");
            }
            let (_mid, kind, batch) = runner.next_batch(gd).unwrap();
            assert_eq!(kind, pk);
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::RootBelief => {
                    root_belief_batches += 1;
                    assert!(
                        batch.priv_sets.iter().all(|&x| x == 0)
                            && batch.priv_positions.iter().all(|&x| x == 0.0)
                            && batch.priv_scalars.iter().all(|&x| x == 0.0),
                        "H2H RootBelief must be strictly public-only (all priv tensors zero)!"
                    );
                    let bf = vec![0.25f32; bs * 17];
                    let bh = vec![0.15f32; bs * 16];
                    let sg = vec![0.18f32; bs];
                    runner
                        .submit_evals_full(&[], &[], None, None, None, Some(&bf), Some(&bh), Some(&sg), None, gd)
                        .unwrap();
                }
                MacroBatchKind::ValueOnly => {
                    let vals = vec![0.05f32; bs];
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((step_rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                        .collect();
                    runner
                        .submit_evals_full(&logits, &[], None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyAndValue => unreachable!(),
            }
        }
        assert!(runner.is_done(), "MacroH2HRunner must finish cleanly without stalling on NeedRootBelief!");
        let res = runner.results(gd);
        assert_eq!(res.len(), 1);
        assert!(!res[0].truncated, "H2H game with RootBelief must complete with truncated=false!");
        let tel = runner.telemetry();
        assert!(root_belief_batches > 0);
        assert!(tel.root_belief_queries > 0);
        assert!(tel.belief_final_weighted_worlds > 0);
        assert!(tel.belief_hand_weighted_worlds > 0);
        assert!(tel.s2_worlds_sum > 0);
    }
    #[test]
    fn v6_h2h_runner_e2e_with_pub_history_and_opp_intent_bias() {
        let gd = game_data();
        let cfg_a = MacroConfig {
            num_worlds: 8,
            opening_worlds: 8,
            endgame_worlds: 8,
            horizon_turns: 4,
            max_cands: 2,
            opp_reply_cands: 2,
            opp_reply_p_thresh: 0.99,
            skip_p1_thresh: 0.99,
            turn_skip_p1_thresh: 0.99,
            use_public_info_v2: true,
            use_learned_belief: true,
            belief_final_temp: 0.7,
            belief_final_min_turn: 4,
            belief_hand_beta: 0.3,
            opp_intent_beta: 0.35,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20266301, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_a),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20266301,
            2,
            256,
            false,
            gd,
        );
        let mut step_rng = GameRng::fast(20266301);
        let mut saw_nonzero_pub_hist = false;
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::RootBelief => {
                    let ph = runner.last_root_belief_history();
                    assert_eq!(ph.len(), bs * PUB_HISTORY_DIM);
                    assert!(ph.iter().all(|x| x.is_finite()));
                    if ph.iter().any(|&x| x != 0.0) {
                        saw_nonzero_pub_hist = true;
                    }
                    let bf = vec![0.2f32; bs * 17];
                    let bh = vec![0.1f32; bs * 16];
                    let mut oi = Vec::with_capacity(bs * 5);
                    for _ in 0..bs {
                        oi.extend_from_slice(&[0.8, -0.4, 0.2, 0.5, -0.3]);
                    }
                    runner
                        .submit_evals_full(
                            &[],
                            &[],
                            None,
                            None,
                            None,
                            Some(&bf),
                            Some(&bh),
                            None,
                            Some(&oi),
                            gd,
                        )
                        .unwrap();
                }
                MacroBatchKind::ValueOnly => {
                    let vals = vec![0.05f32; bs];
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((step_rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.25)
                        .collect();
                    runner
                        .submit_evals_full(
                            &logits,
                            &[],
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            gd,
                        )
                        .unwrap();
                }
                MacroBatchKind::PolicyAndValue => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let res = runner.results(gd);
        assert_eq!(res.len(), 1);
        assert!(!res[0].truncated, "Plan 1 H2H game must finish without truncation!");
        let tel = runner.telemetry();
        assert!(saw_nonzero_pub_hist, "MacroH2HRunner must populate non-zero pub_history during game");
        assert!(tel.root_belief_queries > 0);
        assert!(
            tel.opp_intent_biased_replies > 0,
            "expected opp_intent_beta=0.35 to bias ply-2 opponent Turn replies, got 0"
        );
    }
    #[test]
    fn v6_plan2_plan3_default_off_bit_exact_parity() {
        let gd = game_data();
        let cfg_a = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_cands: 3,
            frame_scope: 0,
            opp_reply_cands: 0,
            skip_p1_thresh: 0.90,
            turn_skip_p1_thresh: 0.90,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let run_one = |export_cfg: MacroExportConfig| {
            let mut runner = MacroH2HRunner::new_with_maps_and_export(
                &[(20267001, 0)],
                &[MapId::Map0],
                &[],
                UnifiedAgentSpec::Macro(cfg_a),
                UnifiedAgentSpec::Greedy {
                    v18_housing: true,
                    max_seats: 2,
                    enc_v20: false,
                    enc_v21: false,
                    collect_history: false,
                },
                20267001,
                2,
                256,
                false,
                export_cfg,
                gd,
            );
            let mut rng = GameRng::fast(20267001);
            while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::ValueOnly => {
                        let vals: Vec<f32> = (0..bs)
                            .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                            .collect();
                        runner
                            .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                            .unwrap();
                    }
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        let logits: Vec<f32> = (0..tot)
                            .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 1.2)
                            .collect();
                        runner
                            .submit_evals_full(
                                &logits, &[], None, None, None, None, None, None, None, gd,
                            )
                            .unwrap();
                    }
                    _ => unreachable!(),
                }
            }
            assert_eq!(runner.exit_sample_count(), 0);
            assert_eq!(runner.sibling_pair_count(), 0);
            let res = runner.results(gd);
            let tel = runner.telemetry();
            (res[0].scores.clone(), res[0].decisions, tel.searches_a, tel.overrides_a)
        };
        let r_def = run_one(MacroExportConfig::default());
        let r_off = run_one(MacroExportConfig {
            record_exit: false,
            record_sibling_leaves: false,
            ..MacroExportConfig::default()
        });
        assert_eq!(r_def, r_off);
    }

    #[test]
    fn v6_plan2_exit_exporter_strategic_only_confirmation_and_outcomes() {
        let gd = game_data();
        // Low skip threshold on some frames (to guarantee both searched=1 and confirmation searched=0!)
        let cfg_m0b = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_cands: 3,
            frame_scope: 1, // searches non-strategic frames too, proving exporter STILL filters strictly strategic!
            opp_reply_cands: 0,
            skip_p1_thresh: 0.45,
            turn_skip_p1_thresh: 0.45,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let export_cfg = MacroExportConfig {
            record_exit: true,
            exit_seat_mask: 0b11,
            exit_max_samples: 65536,
            record_sibling_leaves: false,
            ..MacroExportConfig::default()
        };
        let mut runner = MacroH2HRunner::new_with_maps_and_export(
            &[(20267002, 0), (20267003, 1)],
            &[MapId::Map0],
            &[],
            UnifiedAgentSpec::Macro(cfg_m0b),
            UnifiedAgentSpec::Macro(cfg_m0b),
            20267002,
            2,
            256,
            false,
            export_cfg,
            gd,
        );
        let mut rng = GameRng::fast(20267002);
        let mut step_ctr = 0usize;
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            step_ctr += 1;
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::ValueOnly => {
                    let vals: Vec<f32> = (0..bs)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.5)
                        .collect();
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let mut logits = Vec::new();
                    for &c in &batch.counts {
                        let cu = c as usize;
                        // Alternate confident (triggers confirmation skip!) and flat (triggers search!)
                        if step_ctr.is_multiple_of(3) && cu >= 2 {
                            logits.push(4.0f32);
                            logits.extend(std::iter::repeat_n(0.0f32, cu - 1));
                        } else {
                            for _ in 0..cu {
                                logits.push(((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.3);
                            }
                        }
                    }
                    runner
                        .submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let res = runner.results(gd);
        assert!(res.iter().all(|r| !r.truncated));
        let cnt = runner.exit_sample_count();
        assert!(cnt > 30, "expected >30 ExIt samples across 2 both-sided games, got {cnt}");

        let drained = runner.drain_exit_batch(None, gd);
        assert_eq!(runner.exit_sample_count(), 0);
        assert_eq!(drained.batch_size, cnt);
        assert!(!drained.enc_cfg.privileged, "ExIt batch MUST be strictly public (privileged=false)!");
        assert!(drained.scalars.iter().all(|x| x.is_finite()));
        assert!(drained.frame_kind.iter().all(|&f| f <= 4));
        let n_searched = drained.was_searched.iter().filter(|&&w| w == 1).count();
        let n_confirm = drained.was_searched.iter().filter(|&&w| w == 0).count();
        assert!(n_searched > 5, "expected searched samples, got {n_searched}");
        assert!(n_confirm > 5, "expected confirmation (was_searched=0) samples, got {n_confirm}");

        // Validate flat cand_mask / cand_q / prior_prob alignment & backfilled outcomes
        let mut off = 0usize;
        for i in 0..drained.batch_size {
            let c = drained.counts[i] as usize;
            assert!(c > 1);
            let p_sum: f32 = drained.prior_prob[off..off + c].iter().sum();
            assert!((p_sum - 1.0).abs() < 1e-3, "prior_prob must sum to 1, got {p_sum}");
            let m_sum: usize = drained.cand_mask[off..off + c]
                .iter()
                .map(|&m| m as usize)
                .sum();
            if drained.was_searched[i] == 1 {
                assert!(m_sum >= 2, "searched frame must have >=2 cand_mask entries");
                for j in off..off + c {
                    if drained.cand_mask[j] == 1 {
                        assert!(drained.cand_q[j].is_finite());
                    } else {
                        assert!(drained.cand_q[j].is_nan());
                    }
                }
            } else {
                assert_eq!(m_sum, 0, "confirmation frame must have 0 cand_mask entries");
                assert_eq!(drained.was_override[i], 0);
                assert_eq!(drained.chosen_idx[i], drained.greedy_idx[i]);
                assert!(drained.cand_q[off..off + c].iter().all(|x| x.is_nan()));
            }
            assert!(drained.outcome_win[i].is_finite());
            assert!(drained.outcome_mgn[i].is_finite());
            assert!(drained.game_id[i] == 0 || drained.game_id[i] == 1);
            off += c;
        }
        assert_eq!(off, drained.total_options);
    }

    #[test]
    fn v6_plan3_sibling_leaves_paired_crn_sign_and_privileged_tensors() {
        let gd = game_data();
        let cfg_fast = MacroConfig {
            num_worlds: 6,
            opening_worlds: 6,
            endgame_worlds: 6,
            horizon_turns: 8,
            traj_val_turn: 4,
            traj_val_weight: 0.35,
            max_cands: 4,
            opp_reply_cands: 2,
            opp_reply_p_thresh: 0.99,
            skip_p1_thresh: 0.99,
            turn_skip_p1_thresh: 0.99,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let export_cfg = MacroExportConfig {
            record_exit: false,
            record_sibling_leaves: true,
            sibling_seat_mask: 0b01,
            sibling_max_pairs_per_search: 2,
            sibling_max_worlds_per_pair: 2,
            sibling_max_pairs: 200, // also exercises hard memory cap!
            ..MacroExportConfig::default()
        };
        let mut runner = MacroH2HRunner::new_with_maps_and_export(
            &[(20267004, 0)],
            &[MapId::Map0],
            &[],
            UnifiedAgentSpec::Macro(cfg_fast),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20267004,
            2,
            256,
            false,
            export_cfg,
            gd,
        );
        let mut rng = GameRng::fast(20267004);
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::ValueOnly => {
                    // Use non-constant leaf values so distinct candidates get |q_a - q_b| >= 0.015
                    let vals: Vec<f32> = (0..bs)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.6)
                        .collect();
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.25)
                        .collect();
                    runner
                        .submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let p_cnt = runner.sibling_pair_count();
        assert!(p_cnt > 10 && p_cnt <= 200, "expected 10 < pairs <= 200 cap, got {p_cnt}");

        let drained = runner.drain_sibling_pairs(None, gd);
        assert_eq!(runner.sibling_pair_count(), 0);
        assert_eq!(drained.num_pairs, p_cnt);
        assert!(drained.enc_cfg.privileged, "sibling leaves MUST be encoded privileged=true!");
        assert_eq!(drained.leaf_a_packed_card_ids.len(), p_cnt * drained.pack_len);
        assert_eq!(drained.leaf_b_packed_card_ids.len(), p_cnt * drained.pack_len);
        assert_eq!(drained.leaf_a_priv_sets.len(), p_cnt * EV::PRIV_SLOTS);
        assert_eq!(drained.leaf_b_priv_sets.len(), p_cnt * EV::PRIV_SLOTS);
        assert!(drained.leaf_a_scalars.iter().all(|x| x.is_finite()));
        assert!(drained.leaf_b_scalars.iter().all(|x| x.is_finite()));
        assert!(drained.leaf_a_priv_scalars.iter().all(|x| x.is_finite()));
        assert!(drained.leaf_b_priv_scalars.iter().all(|x| x.is_finite()));
        for i in 0..p_cnt {
            assert!(
                drained.q_a[i] - drained.q_b[i] >= 0.015 - 1e-6,
                "pair {i}: expected q_a - q_b >= 0.015, got {} - {}",
                drained.q_a[i],
                drained.q_b[i]
            );
            assert!(drained.v_base_a[i].is_finite() && drained.v_base_b[i].is_finite());
            assert!(drained.sign_a[i] == 1.0 || drained.sign_a[i] == -1.0);
            assert!(drained.sign_b[i] == 1.0 || drained.sign_b[i] == -1.0);
            assert!(drained.world_id[i] < 4);
            assert!(drained.n_common_worlds[i] >= 1);
            assert_eq!(drained.game_id[i], 0);
            assert_eq!(drained.deal_seed[i], 20267004);
        }
    }
    #[test]
    fn v6_m11_m12_m13_m2_default_off_exact_parity() {
        let gd = game_data();
        let cfg = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_cands: 3,
            frame_scope: 0,
            opp_reply_cands: 0,
            skip_p1_thresh: 0.90,
            turn_skip_p1_thresh: 0.90,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20268001, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20268001,
            2,
            256,
            false,
            gd,
        );
        let mut rng = GameRng::fast(20268001);
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::ValueOnly => {
                    let vals: Vec<f32> = (0..bs)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                        .collect();
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.8)
                        .collect();
                    runner
                        .submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let tel = runner.telemetry();
        assert_eq!(tel.v6_setup_funnels, 0);
        assert_eq!(tel.v6_action_draft_full_expansions, 0);
        assert_eq!(tel.v6_endgame_beam_decisions, 0);
        assert_eq!(tel.v6_endgame_beam_nodes, 0);
        assert_eq!(tel.v6_endgame_beam_terminals, 0);
        assert_eq!(tel.v6_cond_deepen_triggers, 0);
        assert_eq!(runner.vsearch_sample_count(), 0);
    }

    #[test]
    fn v6_m11_m12_m13_h2h_triggers_and_zero_truncation() {
        let gd = game_data();
        let cfg_v6 = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_cands: 3,
            frame_scope: 1,
            opp_reply_cands: 2,
            opp_reply_p_thresh: 0.99,
            skip_p1_thresh: 0.99,
            turn_skip_p1_thresh: 0.99,
            use_public_info_v2: true,
            v6_setup_funnel: true,
            v6_setup_stage1_cands: 8,
            v6_setup_stage1_worlds: 2,
            v6_setup_stage1_horizon: 4,
            v6_setup_stage2_cands: 3,
            v6_setup_stage2_horizon: 6,
            v6_expand_all_action_draft: true,
            v6_endgame_beam: true,
            v6_endgame_vp_trigger: -24,
            v6_endgame_beam_depth: 3,
            v6_endgame_beam_width: 2,
            v6_endgame_worlds: 4,
            v6_endgame_max_nodes: 64,
            v6_cond_deepen: true,
            v6_cond_deepen_margin: 0.50,
            v6_cond_deepen_t_thresh: 2.5,
            v6_cond_deepen_top_k: 2,
            v6_cond_deepen_worlds: 2,
            v6_cond_deepen_opp_sub_fork: true,
            v6_cond_deepen_me_next: 2,
            v6_cond_deepen_me_sub_fork: true,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20268002, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_v6),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20268002,
            2,
            256,
            false,
            gd,
        );
        let mut rng = GameRng::fast(20268002);
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::ValueOnly => {
                    let vals: Vec<f32> = (0..bs)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                        .collect();
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.25)
                        .collect();
                    runner
                        .submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let res = runner.results(gd);
        assert!(!res[0].truncated, "M1 v6 combined game must finish cleanly without truncation");
        let tel = runner.telemetry();
        assert!(tel.v6_setup_funnels > 0, "expected M1.1 setup funnel triggers");
        assert!(
            tel.v6_action_draft_full_expansions > 0,
            "expected M1.1 action_draft full expansion triggers"
        );
        assert!(tel.v6_endgame_beam_decisions > 0, "expected M1.2 endgame beam decisions");
        assert!(tel.v6_endgame_beam_nodes > 0, "expected M1.2 endgame beam nodes");
        assert!(tel.v6_cond_deepen_triggers > 0, "expected M1.3 cond_deepen triggers");
    }

    #[test]
    fn v6_m12_endgame_beam_zero_leak_all_6_hidden_zones() {
        let gd = game_data();
        let mut st = engine::new_game(20268003, gd, false);
        for _ in 0..80 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 2 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        // Push both players near crossing (cons=15 -> target=78, appeal=72 -> vp=-6 >= -20)
        st.players[0].conservation = 15;
        st.players[0].appeal = 72;
        st.players[1].conservation = 15;
        st.players[1].appeal = 70;
        let actor = engine::to_move(&st);
        let mut scrambled = scramble_opp_hidden(&st, actor);
        // Also rotate remaining final_deck & deck tail for full 6-zone adversarial scramble
        if scrambled.deck.len() >= 4 {
            scrambled.deck.rotate_left(2);
        }
        if scrambled.final_deck.len() >= 2 {
            scrambled.final_deck.rotate_left(1);
        }

        let cfg = MacroConfig {
            num_worlds: 4,
            max_cands: 3,
            skip_p1_thresh: 0.99,
            endgame_skip_p1_thresh: 0.99,
            use_public_info_v2: false,
            v6_endgame_beam: true,
            v6_endgame_vp_trigger: -20,
            v6_endgame_beam_depth: 3,
            v6_endgame_beam_width: 2,
            v6_endgame_worlds: 4,
            v6_endgame_max_nodes: 48,
            ..MacroConfig::default()
        };
        let run_beam = |state: &GameState| {
            let mut r = SingleMacroRunner::new(state, cfg, 77777, 1, 256, gd).unwrap();
            while let Some((kind, batch)) = r.next_batch(gd) {
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        let mut logits = Vec::with_capacity(tot);
                        for i in 0..tot {
                            logits.push(((i % 7) as f32 - 3.0) * 0.12);
                        }
                        r.submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                    }
                    MacroBatchKind::ValueOnly => {
                        let mut vals = Vec::with_capacity(bs);
                        for i in 0..bs {
                            let h: f32 = batch.priv_scalars[i * EV::PRIV_SCALARS]
                                + batch.scalars[i * batch.config.total_scalars()];
                            vals.push((h * 0.05).tanh());
                        }
                        r.submit_evals_full(
                            &[], &vals, None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                    }
                    _ => unreachable!(),
                }
            }
            r.take_result_bundle(gd).unwrap().0
        };
        let r1 = run_beam(&st);
        let r2 = run_beam(&scrambled);
        assert_eq!(r1.v6_endgame_beam_decisions, 1);
        assert!(r1.v6_endgame_beam_nodes > 0);
        assert_eq!(r1.chosen_idx, r2.chosen_idx, "M1.2 beam leaked hidden zones!");
        assert_eq!(r1.cand_scores, r2.cand_scores, "M1.2 beam cand_scores leaked!");
        assert_eq!(r1.v6_endgame_beam_nodes, r2.v6_endgame_beam_nodes);
        assert_eq!(r1.v6_endgame_beam_terminals, r2.v6_endgame_beam_terminals);
    }

    #[test]
    fn v6_m2_vsearch_traj_exporter_exact_outcomes_and_cap() {
        let gd = game_data();
        let cfg_a = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 4,
            max_cands: 2,
            frame_scope: 0,
            opp_reply_cands: 0,
            skip_p1_thresh: 0.90,
            turn_skip_p1_thresh: 0.90,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let export_cfg = MacroExportConfig {
            record_vsearch_traj: true,
            vsearch_seat_mask: 0b11, // both Macro Seat A AND Greedy Seat B!
            vsearch_max_samples: 65536,
            vsearch_sample_stride: 1,
            ..MacroExportConfig::default()
        };
        let mut runner = MacroH2HRunner::new_with_maps_and_export(
            &[(20268004, 0), (20268005, 1)],
            &[MapId::Map0],
            &[],
            UnifiedAgentSpec::Macro(cfg_a),
            UnifiedAgentSpec::Greedy {
                v18_housing: true,
                max_seats: 2,
                enc_v20: false,
                enc_v21: false,
                collect_history: false,
            },
            20268004,
            2,
            256,
            false,
            export_cfg,
            gd,
        );
        let mut rng = GameRng::fast(20268004);
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let bs = batch.counts.len();
            match kind {
                MacroBatchKind::ValueOnly => {
                    let vals: Vec<f32> = (0..bs)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.5)
                        .collect();
                    runner
                        .submit_evals_full(&[], &vals, None, None, None, None, None, None, None, gd)
                        .unwrap();
                }
                MacroBatchKind::PolicyOnly => {
                    let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                    let logits: Vec<f32> = (0..tot)
                        .map(|_| ((rng.randrange(1000) as f32) / 500.0 - 1.0) * 0.4)
                        .collect();
                    runner
                        .submit_evals_full(
                            &logits, &[], None, None, None, None, None, None, None, gd,
                        )
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        assert!(runner.is_done());
        let res = runner.results(gd);
        assert!(res.iter().all(|r| !r.truncated));
        let cnt = runner.vsearch_sample_count();
        assert!(cnt > 30, "expected >30 M2 vsearch samples, got {cnt}");

        let drained = runner.drain_vsearch_batch(None, gd);
        assert_eq!(runner.vsearch_sample_count(), 0);
        assert_eq!(drained.batch_size, cnt);
        assert!(drained.enc_cfg.privileged);
        assert!(drained.scalars.iter().all(|x| x.is_finite()));
        assert!(drained.priv_scalars.iter().all(|x| x.is_finite()));

        let mut saw_m0 = false;
        let mut saw_m1 = false;
        for i in 0..cnt {
            let gid = drained.game_id[i] as usize;
            let seat = drained.seat[i] as usize;
            assert_eq!(drained.z_win[i], res[gid].outcomes[seat]);
            assert_eq!(drained.z_margin[i], res[gid].margins[seat]);
            assert!(drained.rem_turns[i] >= 0.0 && drained.rem_turns[i].is_finite());
            assert!(drained.rem_breaks[i] >= 0.0 && drained.rem_breaks[i].is_finite());
            assert!(drained.dq_search[i].is_finite());
            if drained.model_id[i] == 0 {
                saw_m0 = true;
            } else {
                saw_m1 = true;
            }
        }
        assert!(saw_m0 && saw_m1, "expected samples from both Macro(0) and Greedy(1) seats");
    }

    #[test]
    fn v20_macro_h2h_runner_mixed_enc_v20_and_pub_history() {
        let gd = game_data();
        let cfg_v20 = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 40,
            max_cands: 3,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 3,
            endgame_worlds: 2,
            endgame_horizon_turns: 10,
            enc_v20: true,
            collect_history: true,
            ..MacroConfig::default()
        };
        let spec_b = UnifiedAgentSpec::Greedy {
            v18_housing: true,
            max_seats: 2,
            enc_v20: false,
            enc_v21: false,
            collect_history: false,
        };
        let mut runner = MacroH2HRunner::new(
            &[(20269951, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_v20),
            spec_b,
            20269951,
            2,
            256,
            false,
            gd,
        );
        assert!(runner.model_enc_v20(0));
        assert!(runner.model_collect_history(0));
        assert!(!runner.model_enc_v20(1));
        assert!(!runner.model_collect_history(1));

        let mut checked_failfast = false;
        let mut saw_a_v20_pol = false;
        let mut saw_a_v20_val = false;
        let mut saw_a_nonzero_vg = false;
        let mut saw_a_nonzero_hist = false;
        let mut saw_b_v18 = false;
        let mut rng_state: u64 = 20269951;

        while let Some((pm, _pk, _ppriv)) = runner.peek_next_batch() {
            if pm == 0 && !checked_failfast {
                let mut dummy_sc = vec![0.0f32; 1];
                let mut dummy_cx = vec![0i16; 1];
                let mut dummy_pc = vec![0i16; 1];
                let mut dummy_ps = vec![0.0f32; 1];
                let mut dummy_pk = vec![0u8; 1];
                let mut dummy_md = vec![0u8; 1];
                let mut dummy_mb = vec![0i16; 1];
                let mut sb = PackedStateBuffers {
                    scalars: &mut dummy_sc,
                    context: &mut dummy_cx,
                    packed_card_ids: &mut dummy_pc,
                    packed_set_extras: &mut dummy_ps,
                    packed_slot_kind: &mut dummy_pk,
                    maps_dyn: &mut dummy_md,
                    maps_bid: &mut dummy_mb,
                    priv_sets: None,
                    priv_positions: None,
                    priv_scalars: None,
                };
                let mut ow = vec![0i16; 1];
                let mut oc = vec![0i16; 1];
                let mut on = vec![0.0f32; 1];
                let mut ol = vec![0u8; 1];
                let mut os = vec![0i16; 1];
                let mut obc = vec![0u8; 1];
                let mut cnt = vec![0i32; 1];
                let mut own = vec![0i32; 1];
                let mut ob = PackedOptionBuffers {
                    option_words: &mut ow,
                    option_cards: &mut oc,
                    option_numbers: &mut on,
                    option_cell_ids: &mut ol,
                    option_packed_slots: &mut os,
                    option_build_cat: &mut obc,
                    counts: &mut cnt,
                    owner: &mut own,
                };
                let err = runner.next_batch_into_v20(&mut sb, Some(&mut ob), None, gd);
                assert!(err.is_err(), "enc_v20=true MUST fail fast when v20_global_buf is None");
                checked_failfast = true;
            }
            let Some((mid, kind, bv20)) = runner.next_batch_v20(gd) else {
                break;
            };
            let b = bv20.base.batch_size;
            let m = bv20.base.total_options;
            if mid == 0 {
                assert!(bv20.enc_v20);
                assert_eq!(bv20.v20_global.len(), b * EV::V20_GLOBAL_DIM);
                assert_eq!(runner.last_batch_pub_history().len(), b * PUB_HISTORY_DIM);
                assert_eq!(bv20.base.option_numbers.len(), m * EV::OPT_NUMBERS_V20);
                if bv20.v20_global.iter().any(|&x| x != 0.0) {
                    saw_a_nonzero_vg = true;
                }
                if runner.last_batch_pub_history().iter().any(|&x| x != 0.0) {
                    saw_a_nonzero_hist = true;
                }
                if kind == MacroBatchKind::PolicyOnly {
                    saw_a_v20_pol = true;
                } else if kind == MacroBatchKind::ValueOnly {
                    saw_a_v20_val = true;
                }
            } else {
                assert!(!bv20.enc_v20);
                assert!(bv20.v20_global.is_empty());
                assert!(runner.last_batch_pub_history().is_empty());
                assert_eq!(bv20.base.option_numbers.len(), m * EV::OPTION_NUMBERS);
                saw_b_v18 = true;
            }
            let logits: Vec<f32> = (0..m).map(|_| { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; (rng_state % 100) as f32 * 0.01 }).collect();
            let vals: Vec<f32> = vec![0.0; b];
            runner.submit_evals(&logits, &vals, gd);
        }
        assert!(checked_failfast);
        assert!(saw_a_v20_pol && saw_a_v20_val);
        assert!(saw_a_nonzero_vg && saw_a_nonzero_hist);
        assert!(saw_b_v18);
        assert!(runner.is_done());
    }

    #[test]
    fn macro_search_in_tree_history_parity_and_build_per_bucket() {
        use arknova_core::ids::BuildingKind;
        use arknova_core::state::BuildVerb;

        let gd = game_data();
        let mut st = engine::new_game_with_map(20269961, MapId::Map0, gd, false);
        let mut hist = PublicHistoryTracker::new();
        for _ in 0..16 {
            let opts = engine::legal_options(&st, gd);
            if opts.is_empty() || st.over {
                break;
            }
            let a = engine::to_move(&st);
            let snap = PublicPreSnap::capture(&st, a);
            engine::step_trusted(&mut st, &opts[0], gd);
            hist.record_public_action_snap(a, &snap, &opts[0], &st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && st.players[0].turns_taken >= 2 {
                break;
            }
        }
        let actor = engine::to_move(&st);
        let mut root_h = [0.0f32; PUB_HISTORY_DIM];
        hist.encode_for_actor(actor, &st, &mut root_h);

        let cfg = MacroConfig {
            num_worlds: 4,
            horizon_turns: 4,
            max_cands: 3,
            skip_p1_thresh: 0.9999,
            enc_v20: true,
            collect_history: true,
            build_per_bucket: 2,
            ..MacroConfig::default()
        };

        let mut single = SingleMacroRunner::new_with_knowledge_and_tracker(
            &st,
            None,
            root_h,
            Some(&hist),
            cfg,
            77777,
            1,
            64,
            gd,
        )
        .expect("SingleMacroRunner init");
        let mut saw_evolved_hist = false;
        let mut saw_leaf_value = false;
        let mut leaf_hists_single: Vec<f32> = Vec::new();
        while !single.is_done() {
            let Some((kind, bv20)) = single.next_batch_v20(gd) else {
                break;
            };
            let b = bv20.base.batch_size;
            let m = bv20.base.total_options;
            let h_slice = single.last_batch_pub_history();
            assert_eq!(h_slice.len(), b * PUB_HISTORY_DIM);
            if kind == MacroBatchKind::ValueOnly {
                saw_leaf_value = true;
                leaf_hists_single.extend_from_slice(h_slice);
                for row in 0..b {
                    let row_h = &h_slice[row * PUB_HISTORY_DIM..(row + 1) * PUB_HISTORY_DIM];
                    if row_h != &root_h[..] {
                        saw_evolved_hist = true;
                    }
                    if row_h[13] > 0.0 {
                        let non_turn: f32 = row_h[..13].iter().chain(row_h[15..].iter()).map(|x| x.abs()).sum();
                        assert!(non_turn > 0.0, "In-tree leaf history paradox at row {row}: opp_turn>0 with zero action history!");
                    }
                }
            }
            let logits = vec![0.0f32; m];
            let values = vec![0.0f32; b];
            single.submit_evals(&logits, &values, gd).unwrap();
        }
        assert!(saw_leaf_value && saw_evolved_hist, "Expected evolving in-tree pub_history at rollout leaves!");

        let opts = engine::legal_options(&st, gd);
        let mut ms = MacroSearch::start_with_knowledge_and_tracker(
            &st,
            opts,
            cfg,
            None,
            root_h,
            Some(&hist),
            gd,
        );
        let mut rng2 = GameRng::fast(77777);
        let mut leaf_hists_direct: Vec<f32> = Vec::new();
        let empty_opts: [ActionKey; 0] = [];
        let zeros = [0.0f32; PUB_HISTORY_DIM];
        while !ms.is_done() {
            let Some(kind) = ms.pending_kind() else { break };
            let phase = ms.phase;
            let mut items = Vec::new();
            let mut tgts = Vec::new();
            let mut cnts = Vec::new();
            let mut h_out = Vec::new();
            match kind {
                MacroBatchKind::PolicyOnly => {
                    ms.collect_pending_policy_with_hist(0, &mut items, &mut tgts, &mut cnts, Some(&mut h_out), &zeros, 64);
                    for ((_, sub), &c) in tgts.iter().zip(cnts.iter()) {
                        let lg = vec![0.0f32; c];
                        match phase {
                            MacroPhase::NeedRootPolicy => ms.apply_root_policy(&lg, &mut rng2, gd),
                            MacroPhase::NeedMacroSubPolicy => ms.apply_macro_sub_policy(*sub, &lg),
                            MacroPhase::RolloutPolicy => ms.apply_rollout_policy(*sub, &lg, gd),
                            MacroPhase::BeamPolicy => ms.apply_beam_policy(*sub, &lg, gd),
                            _ => unreachable!(),
                        }
                    }
                    if phase != MacroPhase::NeedRootPolicy {
                        ms.after_batch_update(&mut rng2, gd);
                    }
                }
                MacroBatchKind::ValueOnly => {
                    let mut sc_out = Vec::new();
                    ms.collect_pending_value_with_hist(0, &empty_opts, &mut items, &mut tgts, &mut cnts, Some(&mut h_out), &zeros, &mut sc_out, 64);
                    leaf_hists_direct.extend_from_slice(&h_out);
                    for &(_, sub) in &tgts {
                        match phase {
                            MacroPhase::NeedRootProbe => ms.apply_root_probe_value(sub, 0.0, None, None, None),
                            MacroPhase::BeamValue => ms.apply_beam_value(sub, 0.0),
                            MacroPhase::LeafValue => ms.apply_leaf_value(sub, 0.0, gd),
                            _ => unreachable!(),
                        }
                    }
                    ms.after_batch_update(&mut rng2, gd);
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(
            leaf_hists_single, leaf_hists_direct,
            "SingleMacroRunner and MacroSearch/H2HRunner MUST produce 100% bit-identical leaf pub_history!"
        );

        let b_opts = vec![
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 2, cells: 0b11 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 2, cells: 0b1100 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: 0b10000 },
        ];
        let b_priors = vec![0.50f32, 0.35, 0.15];
        let sel1 = stratified_build_candidates_prior_merged(&b_opts, &b_priors, 1, 3);
        let sel2 = stratified_build_candidates_prior_merged(&b_opts, &b_priors, 2, 3);
        assert_eq!(sel1, vec![0, 2]);
        // RT-73: global prior merge after per-bucket cap keeps 0.35 (idx 1) at #2 ahead of 0.15 (idx 2)!
        assert_eq!(sel2, vec![0, 1, 2]);
    }

    #[test]
    fn dynamic_score_center_aligns_nonterm_leaves_with_sign_flip_and_legacy_toggle() {
        let gd = game_data();
        let mut st = engine::new_game(20269001, gd, false);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 2 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        let actor = engine::to_move(&st) as usize;
        let opp = 1 - actor;

        for &lead in &[20i32, -20i32] {
            let mut s_case = st.clone();
            // Set appeal so `my_vp - opp_vp == lead` (keeping conservation equal and well below crossing)
            s_case.players[actor].conservation = 2;
            s_case.players[opp].conservation = 2;
            s_case.players[actor].appeal = (30 + lead).max(0);
            s_case.players[opp].appeal = 30;
            let actual_lead = (s_case.players[actor].victory_points()
                - s_case.players[opp].victory_points()) as f32;
            assert!(
                (actual_lead - (lead as f32)).abs() < 1e-4,
                "expected lead={lead}, got {actual_lead}"
            );

            // 1. Default fixed mode (`dynamic_score_center=true`, `legacy_nonterm_score_center_zero=false`):
            //    every non-terminal leaf MUST receive signed `score_center = ±root_vp_lead`
            //    matching `to_move(leaf) == actor` vs `to_move(leaf) != actor`, and after `apply_leaf_value`
            //    a leaf predicting `(vw=0.0, vm=±actual_lead)` MUST evaluate to exact `0.0`,
            //    matching a terminal leaf with `final_margin == actual_lead` (`tanh(0) = 0`)!
            let cfg_fixed = MacroConfig {
                num_worlds: 4,
                horizon_turns: 2, // anchor1 at root+1 (opp-to-move) and leaf at root+2 (actor-to-move)
                max_cands: 2,
                frame_scope: 2,
                opp_reply_cands: 0,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                dynamic_score_center: true,
                score_center_scale: 20.0,
                legacy_nonterm_score_center_zero: false,
                traj_val_turn: 1,
                traj_val_weight: 0.45,
                term_mgn_w: 0.15,
                use_public_info_v2: false,
                ..MacroConfig::default()
            };
            let mut runner = SingleMacroRunner::new(&s_case, cfg_fixed, 70001, 1, 256, gd).unwrap();
            let mut saw_pos_sc = false;
            let mut saw_neg_sc = false;
            let mut val_batches = 0usize;
            while let Some((kind, batch)) = runner.next_batch(gd) {
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        let logits = vec![0.0f32; tot];
                        runner.submit_evals(&logits, &[], gd).unwrap();
                    }
                    MacroBatchKind::ValueOnly => {
                        val_batches += 1;
                        let sc = runner.last_value_score_centers().to_vec();
                        assert_eq!(sc.len(), bs);
                        let mut vals = Vec::with_capacity(bs);
                        for &c in &sc {
                            assert!(
                                (c.abs() - actual_lead.abs()).abs() < 1e-4,
                                "expected |score_center|=={}, got {c}",
                                actual_lead.abs()
                            );
                            if c > 0.0 {
                                saw_pos_sc = true;
                            } else if c < 0.0 {
                                saw_neg_sc = true;
                            }
                            // Simulate calibrated leaf predicting unchanged margin `vm = c` (in `to_move` perspective)
                            // and neutral outcome `vw = 0.0`: centered blend MUST be exact 0.0!
                            let v_blended = 0.85 * 0.0 + 0.15 * ((c - c) / 20.0).tanh();
                            vals.push(v_blended);
                        }
                        runner.submit_evals(&[], &vals, gd).unwrap();
                    }
                    _ => unreachable!(),
                }
            }
            assert!(val_batches > 0, "expected at least one ValueOnly batch");
            assert!(
                saw_pos_sc && saw_neg_sc,
                "expected BOTH +lead and -lead score centers across actor/opp leaves for lead={lead} (pos={saw_pos_sc}, neg={saw_neg_sc})"
            );
            let (res, _, _) = runner.take_result_bundle(gd).unwrap();
            for &sc in &res.cand_scores {
                // Only tiny prior_weight * logp remains; centered Q must be ~0.0 (no ±0.114 bias!)
                assert!(
                    sc.abs() < 0.05,
                    "centered Q should be ~0 for unchanged margin lead={lead}, got {sc}"
                );
            }

            // 2. Verify exact terminal vs non-terminal equivalence at `final_margin == actual_lead`:
            let mut s_term = s_case.clone();
            s_term.over = true;
            s_term.scores = Some([
                s_term.players[0].victory_points(),
                s_term.players[1].victory_points(),
            ]);
            let tv_centered = terminal_value_weighted_centered(
                &s_term,
                actor as u8,
                0.15,
                actual_lead,
                20.0,
            );
            let outcome_actor = if lead > 0 { 1.0f32 } else { -1.0f32 };
            let nv_actor = 0.85 * outcome_actor + 0.15 * ((actual_lead - actual_lead) / 20.0).tanh();
            let nv_opp_raw =
                0.85 * (-outcome_actor) + 0.15 * (((-actual_lead) - (-actual_lead)) / 20.0).tanh();
            assert!((tv_centered - nv_actor).abs() < 1e-6);
            assert!((tv_centered - (-nv_opp_raw)).abs() < 1e-6);

            // 3. `dynamic_score_center = false` AND `legacy_nonterm_score_center_zero = true`
            //    MUST both emit exact 0.0 score centers for all ValueOnly items!
            for (dsc, leg) in [(false, false), (true, true)] {
                let cfg_zero = MacroConfig {
                    dynamic_score_center: dsc,
                    legacy_nonterm_score_center_zero: leg,
                    ..cfg_fixed
                };
                let mut r0 = SingleMacroRunner::new(&s_case, cfg_zero, 70001, 1, 256, gd).unwrap();
                while let Some((kind, batch)) = r0.next_batch(gd) {
                    let bs = batch.counts.len();
                    match kind {
                        MacroBatchKind::PolicyOnly => {
                            let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                            r0.submit_evals(&vec![0.0f32; tot], &[], gd).unwrap();
                        }
                        MacroBatchKind::ValueOnly => {
                            let sc = r0.last_value_score_centers();
                            assert_eq!(sc.len(), bs);
                            assert!(
                                sc.iter().all(|&x| x == 0.0),
                                "expected all-zero score_center when dsc={dsc}, legacy={leg}, got {sc:?}"
                            );
                            r0.submit_evals(&[], &vec![0.0f32; bs], gd).unwrap();
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    #[test]
    fn v6_m12_beam_fair_per_cand_budget_and_stage2_verify() {
        let gd = game_data();
        let mut st = engine::new_game(20269002, gd, false);
        for _ in 0..80 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 4 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        st.players[0].conservation = 15;
        st.players[0].appeal = 72;
        st.players[1].conservation = 15;
        st.players[1].appeal = 70;

        let cfg = MacroConfig {
            num_worlds: 4,
            max_cands: 4,
            skip_p1_thresh: 0.999,
            endgame_skip_p1_thresh: 0.999,
            use_public_info_v2: false,
            v6_endgame_beam: true,
            v6_endgame_vp_trigger: -20,
            v6_endgame_beam_depth: 4,
            v6_endgame_beam_width: 3,
            v6_endgame_worlds: 4,
            // Tight total budget=24 across 4 candidates -> 6 nodes/cand, MUST NOT starve cpos=1..3!
            v6_endgame_max_nodes: 24,
            verify_extra_worlds: 4,
            verify_margin: 0.50, // force Stage-2 Beam verification on close candidates
            verify_t_thresh: 10.0,
            verify_top_k: 2,
            ..MacroConfig::default()
        };
        let opts = engine::legal_options(&st, gd);
        let mut search = MacroSearch::start(&st, opts, cfg);
        let mut det_rng = GameRng::fast(80808);
        let root_logits = vec![0.0f32; search.root_options.len()];
        search.apply_root_policy(&root_logits, &mut det_rng, gd);
        assert!(search.v6_endgame_beam_used);
        let m = search.macro_cands.len();
        assert!(m >= 3, "expected >=3 root candidates, got {m}");

        // Drive beam policy & value until Stage 1 finishes and verify per-candidate node counts
        let mut checked_stage1_fairness = false;
        let mut rng_eval = GameRng::fast(80809);
        while !search.is_done() {
            match search.phase {
                MacroPhase::BeamPolicy => {
                    let pending: Vec<(usize, usize)> = search
                        .beam_nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| n.status == BeamNodeStatus::NeedPolicy)
                        .map(|(i, n)| (i, n.opts.len()))
                        .collect();
                    for (ni, nopt) in pending {
                        let logits = vec![0.0f32; nopt];
                        search.apply_beam_policy(ni, &logits, gd);
                    }
                    search.after_batch_update(&mut det_rng, gd);
                }
                MacroPhase::BeamValue => {
                    if !checked_stage1_fairness && !search.v6_endgame_beam_verified {
                        checked_stage1_fairness = true;
                        // Every root candidate `cpos` in world 0 MUST have expanded beyond 1 node
                        // (proving `cpos=0` did not starve `cpos=1..m-1`!)
                        for cpos in 0..m {
                            let c_nodes = search.beam_cand_node_counts[cpos];
                            assert!(
                                c_nodes >= 2 && c_nodes <= search.beam_per_cand_max_nodes,
                                "cpos={cpos} starved or over-budget: nodes={c_nodes}, cap={}",
                                search.beam_per_cand_max_nodes
                            );
                        }
                    }
                    let pending: Vec<usize> = search
                        .beam_nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| n.status == BeamNodeStatus::NeedLeafValue)
                        .map(|(i, _)| i)
                        .collect();
                    for ni in pending {
                        let v = ((rng_eval.randrange(100) as f32) / 50.0 - 1.0) * 0.02;
                        search.apply_beam_value(ni, v);
                    }
                    search.after_batch_update(&mut det_rng, gd);
                }
                _ => unreachable!("unexpected phase {:?} inside M1.2 beam", search.phase),
            }
        }
        assert!(checked_stage1_fairness, "expected BeamValue phase during Stage 1");
        let res = search.take_result().unwrap();
        assert!(res.verified, "M1.2 Beam MUST run Stage-2 Beam verification on close finalists");
        assert_eq!(res.v6_endgame_beam_decisions, 1);
    }

    #[test]
    fn v6_m13_cond_deepen_resets_accumulators_when_tree_deepens() {
        let gd = game_data();
        let mut st = engine::new_game(20269003, gd, false);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 3 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));

        let cfg = MacroConfig {
            num_worlds: 6,
            horizon_turns: 4,
            max_cands: 3,
            frame_scope: 2,
            opp_reply_cands: 2,
            opp_reply_p_thresh: 0.99,
            me_next_cands: 0, // Stage 1 is 2-ply
            skip_p1_thresh: 0.999,
            turn_skip_p1_thresh: 0.999,
            use_public_info_v2: false,
            verify_stage3_worlds: 0,
            v6_cond_deepen: true,
            v6_cond_deepen_margin: 1.0, // force trigger
            v6_cond_deepen_t_thresh: 10.0,
            v6_cond_deepen_top_k: 2,
            v6_cond_deepen_worlds: 3, // deepened Stage 2 has 3 worlds (distinct from 6 + 3 = 9!)
            v6_cond_deepen_opp_sub_fork: true,
            v6_cond_deepen_me_next: 2, // deepens 2-ply -> 3-ply!
            v6_cond_deepen_me_sub_fork: true,
            ..MacroConfig::default()
        };
        let opts = engine::legal_options(&st, gd);
        let mut search = MacroSearch::start(&st, opts, cfg);
        let mut det_rng = GameRng::fast(90909);
        let root_logits = vec![0.0f32; search.root_options.len()];
        search.apply_root_policy(&root_logits, &mut det_rng, gd);

        while !search.is_done() {
            match search.phase {
                MacroPhase::NeedMacroSubPolicy => {
                    for pi in 0..search.sub_probes.len() {
                        if !search.sub_probes[pi].done {
                            let n = search.sub_probes[pi].mid_opts.len();
                            search.apply_macro_sub_policy(pi, &vec![0.0f32; n]);
                        }
                    }
                    search.after_batch_update(&mut det_rng, gd);
                }
                MacroPhase::RolloutPolicy => {
                    let pending: Vec<(usize, usize)> = search
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| !b.rollout_done && b.pending_anchor == 0)
                        .map(|(i, b)| (i, b.opts.len()))
                        .collect();
                    for (bi, n) in pending {
                        search.apply_rollout_policy(bi, &vec![0.0f32; n], gd);
                    }
                    search.after_batch_update(&mut det_rng, gd);
                }
                MacroPhase::LeafValue => {
                    let pending: Vec<usize> = search
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| {
                            b.pending_anchor > 0
                                || (b.rollout_done && b.score.is_none() && !b.is_terminal)
                        })
                        .map(|(i, _)| i)
                        .collect();
                    for bi in pending {
                        search.apply_leaf_value(bi, 0.0, gd);
                    }
                    search.after_batch_update(&mut det_rng, gd);
                }
                _ => unreachable!("unexpected phase {:?} in M1.3 test", search.phase),
            }
        }
        assert!(search.v6_cond_deepen_triggered, "expected M1.3 cond_deepen trigger");
        let max_cnt = search.cand_cnts.iter().copied().max().unwrap_or(0);
        // Must equal strictly the 3 deepened 3-ply worlds, NOT 6 (2-ply) + 3 (3-ply) = 9!
        assert_eq!(
            max_cnt, 3,
            "M1.3 must reset Stage-1 2-ply accumulators on tree deepening (got max_cnt={max_cnt}, expected 3)"
        );
        let non_finalist_cnts: Vec<u32> = search
            .cand_cnts
            .iter()
            .copied()
            .filter(|&c| c != max_cnt)
            .collect();
        assert!(
            non_finalist_cnts.iter().all(|&c| c == 0),
            "non-finalists must be cleared to 0 after accumulator reset, got {non_finalist_cnts:?}"
        );
    }

    #[test]
    fn terminal_anchor_mode_1_returns_exact_tv_even_past_root_plus_12_and_legacy_reproduces_ramp() {
        let gd = game_data();
        let mut st = engine::new_game(20269010, gd, false);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 2 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        let opts = engine::legal_options(&st, gd);
        let root_t = macro_total_turns(&st);
        let tv = 0.92f32;
        let a1 = -0.30f32;

        // 1. Clean V43 default (`terminal_anchor_mode=1, soft_term_anchor_turns=0`):
        //    even when exact terminal happens at `root + 12` half-turns (4 past Turn-8 anchor1),
        //    `blend_terminal_with_anchors` MUST return exact `tv` (0.0 error, 0% anchor1 pollution)!
        let cfg_clean = MacroConfig {
            terminal_anchor_mode: 1,
            soft_term_anchor_turns: 0,
            traj_val_turn: 8,
            traj_val_weight: 0.45,
            horizon_turns: 18,
            ..MacroConfig::default()
        };
        let mut s_clean = MacroSearch::start(&st, opts.clone(), cfg_clean);
        s_clean.anchor1_turns = root_t + 8;
        s_clean.eff_traj_val_weight = 0.45;
        let got_clean = s_clean.blend_terminal_with_anchors(tv, root_t + 12, Some(a1), None);
        assert_eq!(
            got_clean, tv,
            "Clean V43 terminal_anchor_mode=1 must return exact tv (0.0 diff), got {got_clean} vs {tv}"
        );

        // 2. Anti-hijack guard: even if `soft_term_anchor_turns=2` is set alongside `terminal_anchor_mode=1`,
        //    `terminal_anchor_mode >= 1` MUST STILL return exact `tv` (cannot be hijacked)!
        let cfg_guard = MacroConfig {
            terminal_anchor_mode: 1,
            soft_term_anchor_turns: 2,
            ..cfg_clean
        };
        let mut s_guard = MacroSearch::start(&st, opts.clone(), cfg_guard);
        s_guard.anchor1_turns = root_t + 8;
        s_guard.eff_traj_val_weight = 0.45;
        let got_guard = s_guard.blend_terminal_with_anchors(tv, root_t + 12, Some(a1), None);
        assert_eq!(
            got_guard, tv,
            "terminal_anchor_mode=1 must never be hijacked by soft_term_anchor_turns=2"
        );

        // 3. Explicit legacy pre-Clean v4.3 mode (`terminal_anchor_mode=0, soft_term_anchor_turns=2`):
        //    reproduces exact old ramp (0% at root+8, 22.5% at root+9, 45% at root+10 & root+12, 0% if root_end_triggered).
        let cfg_legacy = MacroConfig {
            terminal_anchor_mode: 0,
            soft_term_anchor_turns: 2,
            ..cfg_clean
        };
        let mut s_leg = MacroSearch::start(&st, opts, cfg_legacy);
        s_leg.anchor1_turns = root_t + 8;
        s_leg.eff_traj_val_weight = 0.45;
        assert_eq!(
            s_leg.blend_terminal_with_anchors(tv, root_t + 8, Some(a1), None),
            tv
        );
        let got_p1 = s_leg.blend_terminal_with_anchors(tv, root_t + 9, Some(a1), None);
        let want_p1 = 0.775 * tv + 0.225 * a1;
        assert!((got_p1 - want_p1).abs() < 1e-6, "got {got_p1} vs {want_p1}");
        let got_p4 = s_leg.blend_terminal_with_anchors(tv, root_t + 12, Some(a1), None);
        let want_p4 = 0.55 * tv + 0.45 * a1;
        assert!((got_p4 - want_p4).abs() < 1e-6, "got {got_p4} vs {want_p4}");
        s_leg.root_end_triggered = true;
        assert_eq!(
            s_leg.blend_terminal_with_anchors(tv, root_t + 12, Some(a1), None),
            tv
        );
    }

    #[test]
    fn default_belief_hand_mode_is_off_and_final_min_turn_is_13() {
        let def = MacroConfig::default();
        assert_eq!(def.belief_hand_mode, determinize::BeliefHandMode::Off);
        assert_eq!(def.belief_hand_beta, 0.0);
        assert_eq!(def.belief_final_min_turn, 13);

        let gd = game_data();
        let (mut st, pks) = advance_to_midgame(20269011, MapId::Map0, 10, gd);
        let actor = engine::to_move(&st);
        let opp = 1 - actor as usize;
        st.final_card_discarded = false;

        let run_at_turn = |opp_turns: u16| -> MacroResult {
            let mut s_case = st.clone();
            s_case.players[opp].turns_taken = opp_turns;
            let cfg = MacroConfig {
                num_worlds: 4,
                horizon_turns: 2,
                max_cands: 2,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                use_public_info_v2: true,
                use_learned_belief: true,
                belief_final_temp: 0.80,
                belief_hand_beta: 0.35, // still ignored because default belief_hand_mode == Off!
                ..MacroConfig::default()
            };
            let mut runner = SingleMacroRunner::new_with_knowledge(
                &s_case,
                Some(&pks[actor as usize]),
                cfg,
                20269012,
                1,
                128,
                gd,
            )
            .unwrap();
            while let Some((kind, batch)) = runner.next_batch(gd) {
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        runner
                            .submit_evals_full(
                                &vec![0.0f32; tot], &[], None, None, None, None, None, None, None, gd,
                            )
                            .unwrap();
                    }
                    MacroBatchKind::ValueOnly => {
                        runner
                            .submit_evals_full(
                                &[], &vec![0.0f32; bs], None, None, None, None, None, None, None, gd,
                            )
                            .unwrap();
                    }
                    MacroBatchKind::RootBelief => {
                        let bf = vec![0.3f32; bs * 17];
                        let bh = vec![1.5f32; bs * 16];
                        runner
                            .submit_evals_full(
                                &[], &[], None, None, None, Some(&bf), Some(&bh), None, None, gd,
                            )
                            .unwrap();
                    }
                    MacroBatchKind::PolicyAndValue => unreachable!(),
                }
            }
            runner.take_result_bundle(gd).unwrap().0
        };

        // At opp_turns=12 (< default min_turn 13, !final_card_discarded): neither final nor hand weights active
        let r12 = run_at_turn(12);
        assert!(r12.root_belief_queried);
        assert_eq!(r12.belief_final_weighted_worlds, 0);
        assert_eq!(r12.belief_hand_weighted_worlds, 0);

        // At opp_turns=13 (>= default min_turn 13): final weighting activates, hand STILL stays 0 under default Off!
        let r13 = run_at_turn(13);
        assert!(r13.root_belief_queried);
        assert!(r13.belief_final_weighted_worlds > 0);
        assert_eq!(r13.belief_hand_weighted_worlds, 0);
    }

    #[test]
    fn rt21_build_per_bucket_retains_multiple_hex_placements_for_same_building() {
        use crate::buckets::act_build_bucket;
        use arknova_core::ids::ActionKind;
        use arknova_core::state::ActionKey;

        let gd = game_data();
        let mut st = engine::new_game(20269013, gd, false);
        // Advance past opening draft & setup into first Turn, then pick ActBuild!
        for _ in 0..30 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                if let Some(build_opt) = opts.iter().find(|o| {
                    matches!(
                        o,
                        ActionKey::Act {
                            action: ActionKind::Build,
                            ..
                        }
                    )
                }) {
                    engine::step_trusted(&mut st, build_opt, gd);
                    break;
                }
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(
            matches!(st.stack.last(), Some(Frame::ActBuild { .. })),
            "expected Frame::ActBuild, got {:?}",
            st.stack.last()
        );
        let opts = engine::legal_options(&st, gd);
        // Find a building bucket (e.g. Pavilion/Kiosk/Size-1 Enclosure) with >= 3 distinct hex placements
        let mut bucket_indices: [Vec<usize>; 13] = std::array::from_fn(|_| Vec::new());
        for (i, o) in opts.iter().enumerate() {
            bucket_indices[act_build_bucket(o)].push(i);
        }
        let target_bucket = (0..12)
            .find(|&b| bucket_indices[b].len() >= 3)
            .expect("ActBuild must have a building category with >= 3 distinct hex placements");
        assert_ne!(
            opts[bucket_indices[target_bucket][0]],
            opts[bucket_indices[target_bucket][1]]
        );

        // Give top-2 hex placements of `target_bucket` strong distinct priors (remaining categories low)
        let mut logits = vec![-6.0f32; opts.len()];
        logits[bucket_indices[target_bucket][0]] = 2.6;
        logits[bucket_indices[target_bucket][1]] = 2.5;
        // Also give 2 other buckets moderate logits so round-robin pass-0 fills viable buckets first
        let mut extra_buckets = 0usize;
        for b in 0..13 {
            if b != target_bucket && !bucket_indices[b].is_empty() && extra_buckets < 2 {
                logits[bucket_indices[b][0]] = 1.6 - (extra_buckets as f32) * 0.1;
                extra_buckets += 1;
            }
        }

        let make_cands = |per_bucket: usize| -> Vec<usize> {
            let cfg = MacroConfig {
                num_worlds: 2,
                horizon_turns: 2,
                max_cands: 6,
                opening_max_cands: 6,
                build_per_bucket: per_bucket,
                min_cand_prob: 0.008,
                frame_scope: 2,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                use_public_info_v2: false,
                ..MacroConfig::default()
            };
            let mut search = MacroSearch::start(&st, opts.clone(), cfg);
            let mut rng = GameRng::fast(33333);
            search.apply_root_policy(&logits, &mut rng, gd);
            search.macro_cands.iter().map(|mc| mc.root_idx).collect()
        };

        let c1 = make_cands(1);
        let cnt_b1 = c1
            .iter()
            .filter(|&&idx| act_build_bucket(&opts[idx]) == target_bucket)
            .count();
        assert_eq!(
            cnt_b1, 1,
            "build_per_bucket=1 must retain only 1 placement in target_bucket={target_bucket}, got {cnt_b1} (cands={c1:?})"
        );

        let c2 = make_cands(2);
        let same_b2: Vec<usize> = c2
            .iter()
            .copied()
            .filter(|&idx| act_build_bucket(&opts[idx]) == target_bucket)
            .collect();
        assert_eq!(
            same_b2.len(),
            2,
            "build_per_bucket=2 must retain 2 distinct hex placements in target_bucket={target_bucket}, got {same_b2:?} (cands={c2:?})"
        );
        assert_ne!(opts[same_b2[0]], opts[same_b2[1]]);
        // Also verify RT-73 under tight `v43_fast` `max_cands=4` with 5+ distinct building categories:
        // top-2 placements of `target_bucket` (0.45, 0.35) MUST NOT be starved by 4 tiny other buckets (0.06..0.03)!
        let mut logits_rt73 = vec![-12.0f32; opts.len()];
        logits_rt73[bucket_indices[target_bucket][0]] = 3.0;
        logits_rt73[bucket_indices[target_bucket][1]] = 2.75; // prior ~0.35 (global #2)
        let mut other_cnt = 0usize;
        for b in 0..13 {
            if b != target_bucket && !bucket_indices[b].is_empty() && other_cnt < 4 {
                logits_rt73[bucket_indices[b][0]] = 1.0 - (other_cnt as f32) * 0.2;
                other_cnt += 1;
            }
        }
        if other_cnt >= 4 {
            let cfg_fast4 = MacroConfig {
                num_worlds: 2,
                horizon_turns: 2,
                max_cands: 4,
                opening_max_cands: 4,
                build_per_bucket: 2,
                min_cand_prob: 0.008,
                frame_scope: 2,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                use_public_info_v2: false,
                ..MacroConfig::default()
            };
            let mut s73 = MacroSearch::start(&st, opts.clone(), cfg_fast4);
            let mut r73 = GameRng::fast(33334);
            s73.apply_root_policy(&logits_rt73, &mut r73, gd);
            let c73: Vec<usize> = s73.macro_cands.iter().map(|mc| mc.root_idx).collect();
            assert_eq!(
                c73[0], bucket_indices[target_bucket][0],
                "RT-73: #1 site must be rank 0"
            );
            assert_eq!(
                c73[1], bucket_indices[target_bucket][1],
                "RT-73: high-prior #2 site in same bucket MUST be rank 1 under max_cands=4, got cands={c73:?}"
            );
        }
    }

    #[test]
    fn rt63_and_rt71_mirror_swap_exact_zero_crn_and_dual_telemetry() {
        let gd = game_data();
        let cfg = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 24,
            max_cands: 2,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 3,
            endgame_worlds: 2,
            endgame_horizon_turns: 6,
            frame_scope: 2,
            skip_p1_thresh: 0.995,
            turn_skip_p1_thresh: 0.995,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let deals = [20284001u64, 20284002u64, 20284003u64];
        let mut games = Vec::new();
        for &s in &deals {
            games.push((s, 0u8));
            games.push((s, 1u8));
        }
        let mut runner = MacroH2HRunner::new(
            &games,
            &[arknova_core::ids::MapId::Map0],
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Macro(cfg),
            20284999,
            2,
            256,
            false,
            gd,
        );
        // Deterministic state-dependent policy/value oracle (depends ONLY on encoded state, NOT game_id)
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let b = batch.counts.len();
            let n_opts: usize = batch.counts.iter().map(|&c| c as usize).sum();
            let word_stride = batch.option_words.len().checked_div(n_opts).unwrap_or(1);
            let scalar_stride = batch.scalars.len().checked_div(b).unwrap_or(1);
            let logits: Vec<f32> = if kind == MacroBatchKind::PolicyOnly {
                (0..n_opts)
                    .map(|i| {
                        let w0 = batch.option_words[i * word_stride] as f32;
                        let w1 = batch.option_words[i * word_stride + 1.min(word_stride - 1)] as f32;
                        0.03 * ((w0 * 1.7 + w1 * 0.9).sin())
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let values: Vec<f32> = if kind == MacroBatchKind::ValueOnly {
                (0..b)
                    .map(|r| {
                        let sc = batch.scalars[r * scalar_stride]
                            + batch.scalars[r * scalar_stride + 1.min(scalar_stride - 1)];
                        (sc * 0.1).tanh()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            runner.submit_evals(&logits, &values, gd);
        }
        let res = runner.results(gd);
        assert_eq!(res.len(), deals.len() * 2);
        for d in 0..deals.len() {
            let r0 = &res[d * 2];
            let r1 = &res[d * 2 + 1];
            assert_eq!(r0.seed, r1.seed);
            assert_eq!(r0.seat_a, 0);
            assert_eq!(r1.seat_a, 1);
            let m0 = (r0.scores[0] - r0.scores[1]) as f64;
            let m1 = (r1.scores[1] - r1.scores[0]) as f64;
            let paired = 0.5 * (m0 + m1);
            assert_eq!(
                r0.scores, r1.scores,
                "RT-63 violation on deal {}: swapped identical mirror games diverged! {:?} vs {:?}",
                deals[d], r0.scores, r1.scores
            );
            assert_eq!(paired, 0.0, "RT-63 violation: paired_vp must be exact 0.000, got {paired}");
        }
        let tel = runner.telemetry();
        assert!(tel.decisions_a > 0 && tel.decisions_b > 0);
        assert!(tel.searches_a > 0 && tel.searches_b > 0, "RT-71: Side B searches must be tracked!");
        assert_eq!(tel.searches_a, tel.searches_b, "Mirror Side A & Side B searches must match exactly");
        assert_eq!(tel.total_leaves_a, tel.total_leaves_b);
        assert_eq!(tel.side_a.searches, tel.searches_a);
        assert_eq!(tel.side_b.searches, tel.searches_b);
        assert!(!tel.by_frame_b.is_empty());
    }

    #[test]
    fn rt71_select_next_queue_never_starves_root_belief() {
        let gd = game_data();
        let cfg_a = MacroConfig {
            num_worlds: 4,
            horizon_turns: 4,
            max_rollout_steps: 40,
            max_cands: 3,
            opening_worlds: 4,
            opening_horizon_turns: 4,
            opening_max_cands: 4,
            frame_scope: 2,
            skip_p1_thresh: 0.9999,
            turn_skip_p1_thresh: 0.9999,
            use_public_info_v2: true,
            use_learned_belief: true,
            belief_final_temp: 0.5,
            belief_final_min_turn: 13,
            ..MacroConfig::default()
        };
        let cfg_b = MacroConfig {
            use_learned_belief: false,
            belief_final_temp: 0.0,
            ..cfg_a
        };
        let mut games = Vec::new();
        for d in 0..8u64 {
            games.push((20284100 + d, 0u8));
            games.push((20284100 + d, 1u8));
        }
        let mut runner = MacroH2HRunner::new(
            &games,
            &[arknova_core::ids::MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_a),
            UnifiedAgentSpec::Macro(cfg_b),
            20284998,
            2,
            256,
            false,
            gd,
        );
        let mut max_rb_wait = 0u32;
        let mut rb_dispatches = 0usize;
        let mut cur_rb_wait = 0u32;
        for _ in 0..240 {
            let (q_est, _) = runner.estimate_queue_sizes();
            let rb_waiting = q_est[0][3] > 0;
            let Some((mid, kind, batch)) = runner.next_batch(gd) else {
                break;
            };
            if kind == MacroBatchKind::RootBelief {
                rb_dispatches += 1;
                cur_rb_wait = 0;
            } else if rb_waiting {
                cur_rb_wait += 1;
                max_rb_wait = max_rb_wait.max(cur_rb_wait);
            }
            let b = batch.counts.len();
            let n_opts: usize = batch.counts.iter().map(|&c| c as usize).sum();
            match kind {
                MacroBatchKind::PolicyOnly => {
                    let logits = vec![0.0f32; n_opts];
                    runner.submit_evals(&logits, &[], gd);
                }
                MacroBatchKind::ValueOnly => {
                    let values = vec![0.0f32; b];
                    runner.submit_evals(&[], &values, gd);
                }
                MacroBatchKind::RootBelief => {
                    assert_eq!(mid, 0);
                    let bf = vec![0.0f32; b * 17];
                    let bh = vec![0.0f32; b * 16];
                    let sg = vec![0.1f32; b];
                    runner
                        .submit_evals_full(
                            &[],
                            &[],
                            None,
                            None,
                            None,
                            Some(&bf),
                            Some(&bh),
                            Some(&sg),
                            None,
                            gd,
                        )
                        .unwrap();
                }
                MacroBatchKind::PolicyAndValue => unreachable!(),
            }
        }
        assert!(rb_dispatches > 0, "RootBelief queue must be dispatched");
        assert!(
            max_rb_wait <= 7,
            "RT-71: RootBelief queue starved for {max_rb_wait} consecutive dispatches (> 7)!"
        );
    }

    #[test]
    fn v7_turbo_screen_funnel_resets_accumulators_and_early_stops_cleanly() {
        let gd = game_data();
        let mut st = engine::new_game(20287001, gd, false);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 4 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));
        let opts = engine::legal_options(&st, gd);
        let n_opts = opts.len();
        assert!(n_opts >= 4);

        // Case 1: Promote top-2 from short screen (H=1, W=3) -> full main (H=4, W=2) with reset
        let cfg_promote = MacroConfig {
            num_worlds: 2,
            horizon_turns: 4,
            max_rollout_steps: 60,
            max_cands: 4,
            frame_scope: 2,
            skip_p1_thresh: 0.999,
            turn_skip_p1_thresh: 0.999,
            use_public_info_v2: false,
            rollout_skip_trivial_frames: true,
            screen_horizon_turns: 1,
            screen_worlds: 3,
            screen_top_k: 2,
            screen_t_stop: 0.0,
            ..MacroConfig::default()
        };
        let mut s1 = MacroSearch::start(&st, opts.clone(), cfg_promote);
        let mut rng1 = GameRng::fast(70001);
        s1.apply_root_policy(&vec![0.0f32; n_opts], &mut rng1, gd);
        assert!(s1.screen_funnel_active, "screen funnel must activate when m > screen_top_k and H_screen < H_main");
        assert_eq!(s1.target_turns, s1.root_turns + 1);
        while !s1.is_done() {
            match s1.phase {
                MacroPhase::RolloutPolicy => {
                    let pend: Vec<(usize, usize)> = s1
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| !b.rollout_done && b.pending_anchor == 0)
                        .map(|(i, b)| (i, b.opts.len()))
                        .collect();
                    for (bi, n) in pend {
                        s1.apply_rollout_policy(bi, &vec![0.0f32; n], gd);
                    }
                    s1.after_batch_update(&mut rng1, gd);
                }
                MacroPhase::LeafValue => {
                    let pend: Vec<usize> = s1
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.pending_anchor > 0 || (b.rollout_done && b.score.is_none() && !b.is_terminal))
                        .map(|(i, _)| i)
                        .collect();
                    for bi in pend {
                        let cpos = s1.branches[bi].cand_pos;
                        // Give distinct deterministic values per cand
                        s1.apply_leaf_value(bi, 0.05 * (cpos as f32), gd);
                    }
                    s1.after_batch_update(&mut rng1, gd);
                }
                _ => unreachable!("unexpected phase {:?}", s1.phase),
            }
        }
        assert!(s1.screen_funnel_done);
        assert_eq!(s1.target_turns, s1.root_turns + 4, "must restore main horizon after Stage-0");
        let max_cnt = s1.cand_cnts.iter().copied().max().unwrap_or(0);
        // Must be strictly 2 (main_k_worlds), NEVER 3 + 2 = 5!
        assert_eq!(max_cnt, 2, "screen funnel MUST reset Stage-0 accumulators before main stage (got {max_cnt})");
        let finalists_cnt = s1.cand_cnts.iter().filter(|&&c| c == 2).count();
        assert_eq!(finalists_cnt, 2, "only top-2 finalists should be evaluated at main horizon");

        // Case 2: Strong separation in Stage-0 triggers early-stop (zero main-horizon worlds!)
        let cfg_early = MacroConfig {
            screen_t_stop: 1.5,
            ..cfg_promote
        };
        let mut s2 = MacroSearch::start(&st, opts, cfg_early);
        let mut rng2 = GameRng::fast(70002);
        s2.apply_root_policy(&vec![0.0f32; n_opts], &mut rng2, gd);
        while !s2.is_done() {
            match s2.phase {
                MacroPhase::RolloutPolicy => {
                    let pend: Vec<(usize, usize)> = s2
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| !b.rollout_done && b.pending_anchor == 0)
                        .map(|(i, b)| (i, b.opts.len()))
                        .collect();
                    for (bi, n) in pend {
                        s2.apply_rollout_policy(bi, &vec![0.0f32; n], gd);
                    }
                    s2.after_batch_update(&mut rng2, gd);
                }
                MacroPhase::LeafValue => {
                    let pend: Vec<usize> = s2
                        .branches
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.pending_anchor > 0 || (b.rollout_done && b.score.is_none() && !b.is_terminal))
                        .map(|(i, _)| i)
                        .collect();
                    for bi in pend {
                        let cpos = s2.branches[bi].cand_pos;
                        let sign = if engine::to_move(&s2.branches[bi].state) == s2.actor {
                            1.0
                        } else {
                            -1.0
                        };
                        let val = if cpos == 0 { 0.80 } else { -0.20 };
                        s2.apply_leaf_value(bi, sign * val, gd);
                    }
                    s2.after_batch_update(&mut rng2, gd);
                }
                _ => unreachable!("unexpected phase {:?}", s2.phase),
            }
        }
        // Early-stopped at Stage-0: target_turns never expanded to +4 and all cands have screen_worlds=3!
        assert_eq!(s2.target_turns, s2.root_turns + 1, "expected early stop at Stage-0 screen horizon");
        assert!(s2.cand_cnts.iter().all(|&c| c == 3));
        let res2 = s2.take_result().unwrap();
        assert_eq!(res2.chosen_idx, s2.macro_cands[0].root_idx);
    }

    #[test]
    fn v7_turbo_cand_ratio_pruning_and_mirror_crn_zero_parity() {
        let gd = game_data();
        let mut st = engine::new_game(20287002, gd, false);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) && opts.len() >= 4 {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        let opts = engine::legal_options(&st, gd);
        assert!(opts.len() >= 4);
        // Construct skewed logits: p0 ~ 0.78, p1 ~ 0.17, p2 ~ 0.025, p3 ~ 0.025
        let mut logits = vec![-10.0f32; opts.len()];
        logits[0] = 3.45;
        logits[1] = 1.92;
        logits[2] = 0.0;
        logits[3] = 0.0;

        let cfg_base = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_cands: 4,
            min_cand_prob: 0.008,
            frame_scope: 2,
            skip_p1_thresh: 0.99,
            turn_skip_p1_thresh: 0.99,
            use_public_info_v2: false,
            ..MacroConfig::default()
        };
        let mut sb = MacroSearch::start(&st, opts.clone(), cfg_base);
        let mut rb = GameRng::fast(70010);
        sb.apply_root_policy(&logits, &mut rb, gd);
        assert_eq!(sb.macro_cands.len(), 4, "baseline without cand_min_ratio keeps all 4");

        let cfg_pruned = MacroConfig {
            cand_min_ratio: 0.10, // 0.10 * 0.78 = 0.078 -> drops p2/p3 (0.025), keeps top-2!
            ..cfg_base
        };
        let mut sp = MacroSearch::start(&st, opts, cfg_pruned);
        let mut rp = GameRng::fast(70010);
        sp.apply_root_policy(&logits, &mut rp, gd);
        assert_eq!(sp.macro_cands.len(), 2, "cand_min_ratio=0.10 must prune weak 3rd/4th cands to top-2");

        // Mirror CRN 0.000 VP invariant with ALL v7 Turbo features enabled!
        let cfg_v7 = MacroConfig {
            num_worlds: 2,
            horizon_turns: 4,
            sub_horizon_turns: 1,
            sub_num_worlds: 2,
            sub_opp_reply_cands: 0,
            endgame_opp_reply_cands: 2,
            sub_skip_p1_thresh: 0.85,
            discard_skip_p1_thresh: 0.65,
            cand_min_ratio: 0.10,
            cand_cum_prob: 0.92,
            rollout_skip_trivial_frames: true,
            screen_horizon_turns: 1,
            screen_worlds: 2,
            screen_top_k: 2,
            screen_t_stop: 2.0,
            top_two_racing: true,
            race_batch_worlds: 2,
            race_t_stop: 1.8,
            race_max_worlds: 4,
            max_rollout_steps: 40,
            max_cands: 4,
            opening_worlds: 2,
            opening_horizon_turns: 4,
            opening_max_cands: 4,
            endgame_vp_thresh: -12,
            endgame_worlds: 2,
            endgame_horizon_turns: 99,
            frame_scope: 1,
            skip_p1_thresh: 0.92,
            turn_skip_p1_thresh: 0.92,
            use_public_info_v2: true,
            ..MacroConfig::default()
        };
        let deals = [20287011u64, 20287012u64];
        let mut games = Vec::new();
        for &s in &deals {
            games.push((s, 0u8));
            games.push((s, 1u8));
        }
        let mut runner = MacroH2HRunner::new(
            &games,
            &[arknova_core::ids::MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_v7),
            UnifiedAgentSpec::Macro(cfg_v7),
            20287999,
            2,
            256,
            false,
            gd,
        );
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let b = batch.counts.len();
            let n_opts: usize = batch.counts.iter().map(|&c| c as usize).sum();
            let ws = batch.option_words.len().checked_div(n_opts).unwrap_or(1);
            let ss = batch.scalars.len().checked_div(b).unwrap_or(1);
            let logits: Vec<f32> = if kind == MacroBatchKind::PolicyOnly {
                (0..n_opts)
                    .map(|i| 0.04 * (batch.option_words[i * ws] as f32 * 1.3).sin())
                    .collect()
            } else {
                Vec::new()
            };
            let values: Vec<f32> = if kind == MacroBatchKind::ValueOnly {
                (0..b)
                    .map(|r| (batch.scalars[r * ss] * 0.1).tanh())
                    .collect()
            } else {
                Vec::new()
            };
            runner.submit_evals(&logits, &values, gd);
        }
        let res = runner.results(gd);
        for d in 0..deals.len() {
            assert_eq!(
                res[d * 2].scores,
                res[d * 2 + 1].scores,
                "v7 Turbo mirror CRN violated on deal {}",
                deals[d]
            );
        }
    }

    #[test]
    fn v8_macro_paired_crn_t_dimensionless_is_scale_invariant_and_respects_kmin8() {
        let gd = game_data();
        let st = engine::new_game(20269901, gd, false);
        let opts = engine::legal_options(&st, gd);
        let cfg = MacroConfig {
            macro_pac_t_stop: 2.5,
            macro_pac_min_worlds: 2, // deliberately below floor -> MUST clamp to 8!
            prior_weight: 0.0,
            ..MacroConfig::default()
        };
        let mut ms = MacroSearch::start(&st, opts, cfg);
        ms.macro_cands = vec![
            MacroCand { root_idx: 0, sub_opt: None, prior_logp: -0.5 },
            MacroCand { root_idx: 1, sub_opt: None, prior_logp: -0.9 },
        ];
        // Test exact scale invariance over 8 matched worlds: Q -> c * Q for c in {0.01, 1.0, 100.0}
        let base_a = [0.42f32, 0.35, 0.51, 0.44, 0.39, 0.48, 0.41, 0.46];
        let base_b = [0.20f32, 0.22, 0.19, 0.25, 0.21, 0.23, 0.18, 0.24];
        let mut t_ref: Option<f32> = None;
        for &c in &[0.01f32, 1.0, 100.0] {
            ms.cand_world_ids = vec![(0u32..8).collect(), (0u32..8).collect()];
            ms.cand_world_scores = vec![
                base_a.iter().map(|&v| v * c).collect(),
                base_b.iter().map(|&v| v * c).collect(),
            ];
            ms.cand_cnts = vec![8, 8];
            ms.cand_sums = vec![
                ms.cand_world_scores[0].iter().sum(),
                ms.cand_world_scores[1].iter().sum(),
            ];
            let (t, n) = ms.paired_crn_t_dimensionless(0, 1);
            assert_eq!(n, 8);
            assert!(t > 10.0, "expected strong positive t, got {t}");
            if let Some(tr) = t_ref {
                assert!(
                    (t - tr).abs() < 1e-4,
                    "dimensionless t MUST be invariant under Q -> c*Q: ref={tr}, c={c} -> {t}"
                );
            } else {
                t_ref = Some(t);
            }
            assert!(
                ms.macro_pac_is_decided(&[0, 1]),
                "PAC must decide at 8 worlds when t >> 2.5"
            );
        }
        // Hard floor K_min >= 8: 7 worlds MUST NOT trigger PAC even with huge t!
        ms.cand_world_ids = vec![(0u32..7).collect(), (0u32..7).collect()];
        ms.cand_world_scores = vec![base_a[..7].to_vec(), base_b[..7].to_vec()];
        ms.cand_cnts = vec![7, 7];
        ms.cand_sums = vec![
            ms.cand_world_scores[0].iter().sum(),
            ms.cand_world_scores[1].iter().sum(),
        ];
        assert!(
            !ms.macro_pac_is_decided(&[0, 1]),
            "PAC MUST enforce K_min >= 8 hard floor even when cfg.macro_pac_min_worlds < 8!"
        );
        // Zero-variance exact tie (mean == 0, se == 0) MUST return t == 0.0 and NEVER PAC-stop!
        ms.cand_world_ids = vec![(0u32..8).collect(), (0u32..8).collect()];
        ms.cand_world_scores = vec![vec![0.5; 8], vec![0.5; 8]];
        ms.cand_cnts = vec![8, 8];
        ms.cand_sums = vec![4.0, 4.0];
        let (t_tie, n_tie) = ms.paired_crn_t_dimensionless(0, 1);
        assert_eq!(n_tie, 8);
        assert_eq!(t_tie, 0.0);
        assert!(!ms.macro_pac_is_decided(&[0, 1]));
    }

    #[test]
    fn v8_macro_selective_3ply_gate_and_accumulator_reset() {
        let gd = game_data();
        let (st, pks) = advance_to_midgame(20269902, MapId::Map0, 10, gd);
        let actor = engine::to_move(&st);
        let run_at = |turns_pp: u16| -> MacroResult {
            let mut s = st.clone();
            s.players[actor as usize].turns_taken = turns_pp;
            let cfg = MacroConfig {
                num_worlds: 8,
                horizon_turns: 4,
                max_cands: 3,
                skip_p1_thresh: 0.999,
                turn_skip_p1_thresh: 0.999,
                halving_first_worlds: 0,
                opp_reply_cands: 2,
                opp_pikl_eta: 6.0,
                me_next_cands: 0,
                verify_extra_worlds: 0,
                verify_stage3_worlds: 0,
                macro_pac_t_stop: 0.0,
                macro_selective_3ply_me_cands: 2,
                macro_selective_3ply_min_turn: 12,
                macro_selective_3ply_z: 100.0, // force close gate whenever turn & frame pass
                macro_selective_3ply_worlds: 4,
                ..MacroConfig::default()
            };
            let mut runner = SingleMacroRunner::new_with_knowledge(
                &s,
                Some(&pks[actor as usize]),
                cfg,
                20269903,
                1,
                128,
                gd,
            )
            .unwrap();
            while let Some((kind, batch)) = runner.next_batch(gd) {
                let bs = batch.counts.len();
                match kind {
                    MacroBatchKind::PolicyOnly => {
                        let tot: usize = batch.counts.iter().map(|&c| c as usize).sum();
                        runner.submit_evals(&vec![0.0f32; tot], &[], gd).unwrap();
                    }
                    MacroBatchKind::ValueOnly => {
                        runner.submit_evals(&[], &vec![0.1f32; bs], gd).unwrap();
                    }
                    _ => unreachable!(),
                }
            }
            runner.search.take_result().unwrap()
        };
        let r_early = run_at(11);
        assert_eq!(
            r_early.macro_selective_3ply_triggers, 0,
            "Selective 3-Ply MUST NOT fire below T=12 per-player turn!"
        );
        let r_late = run_at(12);
        assert_eq!(
            r_late.macro_selective_3ply_triggers, 1,
            "Selective 3-Ply MUST fire on Turn frame at T>=12 when |t_pure| < z_close!"
        );
        assert!(r_late.verified);
    }

    #[test]
    fn v8_macro_legacy_v43_defaults_zero_diff_and_aa_mirror_exact_zero() {
        let gd = game_data();
        let cfg_v8 = MacroConfig {
            num_worlds: 12,
            opening_worlds: 12,
            endgame_worlds: 12,
            horizon_turns: 4,
            opening_horizon_turns: 4,
            endgame_horizon_turns: 8,
            max_rollout_steps: 80,
            max_cands: 4,
            build_per_bucket: 2,
            halving_first_worlds: 6,
            opp_reply_cands: 2,
            opp_pikl_eta: 6.0,
            verify_extra_worlds: 4,
            verify_stage3_worlds: 4,
            macro_pac_t_stop: 3.0,
            macro_pac_min_worlds: 8,
            macro_pac_batch_worlds: 4,
            macro_low_roi_worlds: 8,
            macro_late_boost_min_turn: 12,
            macro_late_boost_worlds: 4,
            macro_selective_3ply_me_cands: 2,
            macro_selective_3ply_min_turn: 12,
            macro_selective_3ply_z: 1.5,
            macro_selective_3ply_worlds: 8,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20269905, 0), (20269905, 1)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_v8),
            UnifiedAgentSpec::Macro(cfg_v8),
            20269905,
            2,
            256,
            false,
            gd,
        );
        while let Some((_mid, kind, batch)) = runner.next_batch(gd) {
            let b = batch.counts.len();
            let n_opts: usize = batch.counts.iter().map(|&c| c as usize).sum();
            let ws = batch.option_words.len().checked_div(n_opts).unwrap_or(1);
            let ss = batch.scalars.len().checked_div(b).unwrap_or(1);
            let logits: Vec<f32> = if kind == MacroBatchKind::PolicyOnly {
                (0..n_opts)
                    .map(|i| 0.05 * (batch.option_words[i * ws] as f32 * 1.1).sin())
                    .collect()
            } else {
                Vec::new()
            };
            let values: Vec<f32> = if kind == MacroBatchKind::ValueOnly {
                (0..b)
                    .map(|r| (batch.scalars[r * ss] * 0.1).tanh())
                    .collect()
            } else {
                Vec::new()
            };
            runner.submit_evals(&logits, &values, gd);
        }
        let res = runner.results(gd);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].scores, res[1].scores, "v8_macro A/A mirror MUST be bit-exact 0.000 VP!");
        let tel = runner.telemetry();
        assert!(
            tel.side_a.searches > 0 && tel.side_b.searches > 0,
            "both sides must have executed v8_macro searches"
        );
        assert_eq!(
            tel.side_a.macro_pac_early_stops, tel.side_b.macro_pac_early_stops,
            "A/A mirror PAC early-stop count must match symmetrically"
        );
    }

    #[test]
    fn macro_h2h_and_single_enc_v21_heterogeneous_isolation() {
        let gd = game_data();
        // 1. Heterogeneous H2H: Side A = native enc_v21 Macro, Side B = enc_v20 Macro
        let cfg_v21 = MacroConfig {
            num_worlds: 4,
            opening_worlds: 4,
            endgame_worlds: 4,
            horizon_turns: 2,
            opening_horizon_turns: 2,
            endgame_horizon_turns: 4,
            max_cands: 2,
            opening_max_cands: 2,
            build_per_bucket: 2,
            verify_extra_worlds: 0,
            verify_stage3_worlds: 0,
            enc_v21: true,
            collect_history: true,
            ..MacroConfig::default()
        };
        let cfg_v20 = MacroConfig {
            enc_v21: false,
            enc_v20: true,
            collect_history: true,
            ..cfg_v21
        };
        let mut runner = MacroH2HRunner::new(
            &[(20354001, 0)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg_v21),
            UnifiedAgentSpec::Macro(cfg_v20),
            20354010,
            2,
            128,
            false,
            gd,
        );
        assert!(runner.model_enc_v21(0));
        assert!(!runner.model_enc_v21(1));
        assert!(!runner.model_enc_v20(0));
        assert!(runner.model_enc_v20(1));
        // Must refuse merging heterogeneous generations (fail-closed Err)
        assert!(runner.set_merge_same_model(true).is_err());
        assert!(!runner.merge_same_model);

        let mut saw_v21_pol = 0usize;
        let mut saw_v21_val = 0usize;
        let mut saw_v20_pol = 0usize;
        let mut saw_v20_val = 0usize;
        let mut steps = 0usize;
        while !runner.is_done() && steps < 40 {
            let Some((mid, kind, _priv)) = runner.peek_next_batch() else {
                break;
            };
            steps += 1;
            if runner.model_enc_v21(mid) {
                let (m2, k2, slabs) = runner.next_batch_v21(gd).unwrap().unwrap();
                assert_eq!((m2, k2), (mid, kind));
                if kind == MacroBatchKind::PolicyOnly {
                    assert!(!slabs.privileged, "v21 PolicyOnly MUST NOT carry priv_slab!");
                    saw_v21_pol += 1;
                    let logits = vec![0.0f32; slabs.total_options];
                    runner.submit_evals(&logits, &[], gd);
                } else {
                    assert!(slabs.privileged, "v21 ValueOnly MUST carry priv_slab when use_privileged_value=true");
                    saw_v21_val += 1;
                    let vals = vec![0.0f32; slabs.batch_size];
                    runner.submit_evals(&[], &vals, gd);
                }
            } else {
                let (m2, k2, bv20) = runner.next_batch_v20(gd).unwrap();
                assert_eq!((m2, k2), (mid, kind));
                assert!(bv20.enc_v20);
                if kind == MacroBatchKind::PolicyOnly {
                    saw_v20_pol += 1;
                    let logits = vec![0.0f32; bv20.base.total_options];
                    runner.submit_evals(&logits, &[], gd);
                } else {
                    saw_v20_val += 1;
                    let vals = vec![0.0f32; bv20.base.batch_size];
                    runner.submit_evals(&[], &vals, gd);
                }
            }
        }
        assert!(saw_v21_pol > 0 && saw_v21_val > 0, "Side A must emit v21 policy+value batches");
        assert!(saw_v20_pol > 0 && saw_v20_val > 0, "Side B must emit v20 policy+value batches");

        // 2. SingleMacroRunner with enc_v21=true (online interactive MacroSearcher path)
        let mut st = engine::new_game_with_seat_maps(20354020, [MapId::PlanA, MapId::PlanA], gd, false);
        let mut hist = PublicHistoryTracker::new();
        for _ in 0..16 {
            if st.over {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            let actor = engine::to_move(&st);
            let snap = PublicPreSnap::capture(&st, actor);
            engine::step_trusted(&mut st, &opts[0], gd);
            hist.record_public_action_snap(actor, &snap, &opts[0], &st, gd);
        }
        let mut single = SingleMacroRunner::new_with_knowledge_and_tracker(
            &st,
            None,
            [0.0; PUB_HISTORY_DIM],
            Some(&hist),
            cfg_v21,
            20354030,
            2,
            128,
            gd,
        )
        .unwrap();
        assert!(single.enc_v21());
        let mut s_pol = 0usize;
        let mut s_val = 0usize;
        while !single.is_done() {
            let Some((kind, slabs)) = single.next_batch_v21(gd).unwrap() else {
                break;
            };
            if kind == MacroBatchKind::PolicyOnly {
                assert!(!slabs.privileged);
                s_pol += 1;
                let logits = vec![0.0f32; slabs.total_options];
                single.submit_evals(&logits, &[], gd).unwrap();
            } else {
                s_val += 1;
                let vals = vec![0.0f32; slabs.batch_size];
                single.submit_evals(&[], &vals, gd).unwrap();
            }
        }
        let (out, _key_json, _probs) = single.take_result_bundle(gd).unwrap();
        assert!(s_pol > 0 && s_val > 0, "SingleMacroRunner(enc_v21) must emit policy+value slabs");
        assert!(out.chosen_idx < engine::legal_options(&st, gd).len());
    }

    #[test]
    fn wave1_p1_set_merge_same_model_fail_closed_all_5_specs() {
        let gd = game_data();
        let base = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 20,
            max_cands: 2,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 2,
            v18_housing: true,
            enc_v20: false,
            enc_v21: false,
            collect_history: false,
            use_privileged_value: true,
            ..MacroConfig::default()
        };
        let games = [(20369910, 0u8)];
        let maps = [MapId::Map0];

        // 1. Identical specs -> Ok(()) and merge enabled
        let mut r_ok = MacroH2HRunner::new(
            &games,
            &maps,
            UnifiedAgentSpec::Macro(base),
            UnifiedAgentSpec::Macro(base),
            20369911,
            1,
            64,
            false,
            gd,
        );
        assert!(r_ok.set_merge_same_model(true).is_ok());
        assert!(r_ok.merge_same_model);
        assert!(r_ok.set_merge_same_model(false).is_ok());
        assert!(!r_ok.merge_same_model);

        // 2. All 5 heterogeneous spec mismatches must fail-closed with Err and merge_same_model==false
        let cases: [(&str, MacroConfig, MacroConfig); 5] = [
            (
                "enc_v21",
                MacroConfig { enc_v21: true, collect_history: true, ..base },
                MacroConfig { enc_v21: false, collect_history: true, ..base },
            ),
            (
                "enc_v20",
                MacroConfig { enc_v20: true, ..base },
                MacroConfig { enc_v20: false, ..base },
            ),
            (
                "v18_housing",
                MacroConfig { v18_housing: true, ..base },
                MacroConfig { v18_housing: false, ..base },
            ),
            (
                "collect_history",
                MacroConfig { collect_history: true, ..base },
                MacroConfig { collect_history: false, ..base },
            ),
            (
                "privileged_value",
                MacroConfig { use_privileged_value: true, ..base },
                MacroConfig { use_privileged_value: false, ..base },
            ),
        ];
        for (name, sa, sb) in cases {
            let mut r = MacroH2HRunner::new(
                &games,
                &maps,
                UnifiedAgentSpec::Macro(sa),
                UnifiedAgentSpec::Macro(sb),
                20369912,
                1,
                64,
                false,
                gd,
            );
            let err = r
                .set_merge_same_model(true)
                .expect_err(&format!("mismatch on {name} must return Err"));
            assert!(
                err.contains(name),
                "error for {name} mismatch should identify '{name}', got: {err}"
            );
            assert!(!r.merge_same_model, "merge_same_model must stay false on {name}");
        }
    }

    #[test]
    fn wave1_p1_value_only_defer_no_preempt_and_bounded_wait() {
        let gd = game_data();
        // Construct a runner with two identical specs and drive it to a state where both PolicyOnly
        // and ValueOnly queues are non-empty, then verify exact select_next_queue prioritization.
        let cfg = MacroConfig {
            num_worlds: 4,
            horizon_turns: 2,
            max_rollout_steps: 24,
            max_cands: 2,
            opening_worlds: 4,
            opening_horizon_turns: 2,
            opening_max_cands: 2,
            frame_scope: 2,
            skip_p1_thresh: 0.9999,
            turn_skip_p1_thresh: 0.9999,
            ..MacroConfig::default()
        };
        let mut games = Vec::new();
        for i in 0..24u64 {
            games.push((20369920 + i, 0u8));
            games.push((20369920 + i, 1u8));
        }
        let mut runner = MacroH2HRunner::new(
            &games,
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Macro(cfg),
            20369921,
            2,
            2048,
            false,
            gd,
        );
        runner.set_merge_same_model(true).unwrap();

        // Advance until both PolicyOnly (k=0) and ValueOnly (k=1) are simultaneously queued
        let mut found_dual = false;
        for _ in 0..80 {
            let (q_est, _) = runner.estimate_queue_sizes();
            if q_est[0][0] > q_est[0][1] && q_est[0][1] > 0 {
                found_dual = true;
                break;
            }
            let Some((_m, kind, batch)) = runner.next_batch(gd) else {
                break;
            };
            let b = batch.counts.len();
            let n_opts: usize = batch.counts.iter().map(|&c| c as usize).sum();
            match kind {
                MacroBatchKind::PolicyOnly => runner.submit_evals(&vec![0.0f32; n_opts], &[], gd),
                MacroBatchKind::ValueOnly => runner.submit_evals(&[], &vec![0.0f32; b], gd),
                _ => unreachable!(),
            }
        }
        assert!(found_dual, "expected simultaneous PolicyOnly and ValueOnly queues");
        let (q_est, _) = runner.estimate_queue_sizes();
        let val_sz = q_est[0][1];
        assert!(val_sz > 0 && val_sz < q_est[0][0]);

        // Case 1: ValueOnly(sz < 256, age = 1) must NOT preempt larger PolicyOnly
        runner.queue_wait_age = [[0; 4]; 2];
        runner.queue_wait_age[0][1] = 1;
        let (_, k1, _) = runner.select_next_queue().unwrap();
        assert_eq!(k1, MacroBatchKind::PolicyOnly);

        // Case 2: Small ValueOnly(sz < 256, age = 8) STILL defers behind saturated PolicyOnly!
        if val_sz < 256 {
            runner.queue_wait_age = [[0; 4]; 2];
            runner.queue_wait_age[0][1] = 8;
            let (_, k8, _) = runner.select_next_queue().unwrap();
            assert_eq!(
                k8,
                MacroBatchKind::PolicyOnly,
                "small ValueOnly(sz={val_sz}, age=8) must defer behind PolicyOnly"
            );
        }

        // Case 3: ValueOnly at age = 16 MUST dispatch (bounded starvation guarantee!)
        runner.queue_wait_age = [[0; 4]; 2];
        runner.queue_wait_age[0][1] = 16;
        let (_, k16, _) = runner.select_next_queue().unwrap();
        assert_eq!(
            k16,
            MacroBatchKind::ValueOnly,
            "ValueOnly at age=16 must dispatch"
        );

        // Deterministic boundary matrix on pure kernel (#288 #P1-1 exact assertions):
        let q_small = [[2048usize, 32, 0, 0], [0, 0, 0, 0]];
        let q_med = [[2048usize, 256, 0, 0], [0, 0, 0, 0]];
        let greedy = [0usize; 2];
        // ValueOnly(sz=32, age=8) defers behind saturated PolicyOnly(2048)
        let (_, k_s8, _) = MacroH2HRunner::select_queue_from_estimates(
            &q_small,
            &greedy,
            &[[0, 8, 0, 0], [0, 0, 0, 0]],
            0,
            3072,
            100,
        )
        .unwrap();
        assert_eq!(k_s8, MacroBatchKind::PolicyOnly);
        // ValueOnly(sz=32, age=16) dispatches
        let (_, k_s16, _) = MacroH2HRunner::select_queue_from_estimates(
            &q_small,
            &greedy,
            &[[0, 16, 0, 0], [0, 0, 0, 0]],
            0,
            3072,
            100,
        )
        .unwrap();
        assert_eq!(k_s16, MacroBatchKind::ValueOnly);
        // ValueOnly(sz=256, age=1) MUST NOT preempt saturated PolicyOnly(2048)!
        let (_, k_m1, _) = MacroH2HRunner::select_queue_from_estimates(
            &q_med,
            &greedy,
            &[[0, 1, 0, 0], [0, 0, 0, 0]],
            0,
            3072,
            100,
        )
        .unwrap();
        assert_eq!(k_m1, MacroBatchKind::PolicyOnly);
        // ValueOnly(sz=256, age=8) dispatches cleanly
        let (_, k_m8, _) = MacroH2HRunner::select_queue_from_estimates(
            &q_med,
            &greedy,
            &[[0, 8, 0, 0], [0, 0, 0, 0]],
            0,
            3072,
            100,
        )
        .unwrap();
        assert_eq!(k_m8, MacroBatchKind::ValueOnly);
        // RootBelief(sz=1, age=6) still preempts with prio=2 (RT-71)
        let q_rb = [[2048usize, 256, 0, 1], [0, 0, 0, 0]];
        let (_, k_rb, _) = MacroH2HRunner::select_queue_from_estimates(
            &q_rb,
            &greedy,
            &[[0, 16, 0, 6], [0, 0, 0, 0]],
            0,
            3072,
            100,
        )
        .unwrap();
        assert_eq!(k_rb, MacroBatchKind::RootBelief);
    }

    #[test]
    fn wave1_p2a_next_batch_into_v21_parity_and_idempotent_overflow() {
        use arknova_encode::v21::{
            fp16_state_stride, int_i16_stride, int_u8_stride, OPT_I16_STRIDE, OPT_NUMBERS_V21,
            OPT_U8_STRIDE, PRIV_FP16_STRIDE,
        };
        use arknova_encode::vocab as EV;

        let gd = game_data();
        let cfg = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 24,
            max_cands: 2,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 2,
            frame_scope: 2,
            skip_p1_thresh: 0.9999,
            turn_skip_p1_thresh: 0.9999,
            enc_v21: true,
            collect_history: true,
            use_privileged_value: true,
            ..MacroConfig::default()
        };
        let games = [(20369930, 0u8), (20369930, 1u8)];
        let maps = [MapId::Map0];
        let mut r_ref = MacroH2HRunner::new(
            &games,
            &maps,
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Macro(cfg),
            20369931,
            2,
            128,
            false,
            gd,
        );
        let mut r_into = MacroH2HRunner::new(
            &games,
            &maps,
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Macro(cfg),
            20369931,
            2,
            128,
            false,
            gd,
        );
        r_ref.set_merge_same_model(true).unwrap();
        r_into.set_merge_same_model(true).unwrap();

        let max_b = 128usize;
        let max_pk = EV::N_SET_SLOTS_2P;
        let max_opt = 16384usize;
        let mut fp16_buf = vec![0u16; max_b * fp16_state_stride(max_pk)];
        let mut u8_buf = vec![0u8; max_b * int_u8_stride(max_pk)];
        let mut i16_buf = vec![0i16; max_b * int_i16_stride(max_pk)];
        let mut ps_buf = vec![-321i16; max_b * EV::PRIV_SLOTS];
        let mut pfp_buf = vec![0xFACEu16; max_b * PRIV_FP16_STRIDE];
        let mut ofp16_buf = vec![0u16; max_opt * OPT_NUMBERS_V21];
        let mut oi16_buf = vec![0i16; max_opt * OPT_I16_STRIDE];
        let mut ou8_buf = vec![0u8; max_opt * OPT_U8_STRIDE];
        let mut ocnt_buf = vec![0i32; max_b];
        let mut oown_buf = vec![0i32; max_opt];

        let mut saw_pol = 0usize;
        let mut saw_val = 0usize;
        let mut tested_overflow = false;
        for _ in 0..40 {
            let Some((m_ref, k_ref, b_ref)) = r_ref.next_batch_v21(gd).unwrap() else {
                break;
            };
            let need_priv = b_ref.privileged;
            let need_opts = !matches!(k_ref, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);

            // Force an idempotent BufferTooSmall overflow on the first PolicyOnly batch
            if need_opts && !tested_overflow && b_ref.total_options > 2 {
                tested_overflow = true;
                let age_before = r_into.queue_wait_age;
                let mut sb_small = PackedV21StateBuffers {
                    fp16_slab: &mut fp16_buf,
                    int_u8_slab: &mut u8_buf,
                    int_i16_slab: &mut i16_buf,
                    priv_sets: None,
                    priv_fp16_slab: None,
                };
                let mut tiny_ofp = vec![0u16; OPT_NUMBERS_V21];
                let mut tiny_oi16 = vec![0i16; OPT_I16_STRIDE];
                let mut tiny_ou8 = vec![0u8; OPT_U8_STRIDE];
                let mut tiny_own = vec![0i32; 1];
                let mut ob_small = PackedV21OptionBuffers {
                    opt_fp16: &mut tiny_ofp,
                    opt_i16_slab: &mut tiny_oi16,
                    opt_u8_slab: &mut tiny_ou8,
                    opt_counts: &mut ocnt_buf,
                    opt_owner: &mut tiny_own,
                };
                let err = r_into
                    .next_batch_into_v21(&mut sb_small, Some(&mut ob_small), gd)
                    .unwrap_err();
                assert!(matches!(err, PpoError::BufferTooSmall(_)));
                assert!(r_into.pending_key.is_none(), "pending_key must stay None on overflow");
                assert_eq!(r_into.queue_wait_age, age_before, "queue_wait_age must stay unchanged on overflow");
            }

            if !need_priv {
                ps_buf.fill(-321);
                pfp_buf.fill(0xFACE);
            }
            let mut sb = PackedV21StateBuffers {
                fp16_slab: &mut fp16_buf,
                int_u8_slab: &mut u8_buf,
                int_i16_slab: &mut i16_buf,
                priv_sets: if need_priv { Some(&mut ps_buf) } else { None },
                priv_fp16_slab: if need_priv { Some(&mut pfp_buf) } else { None },
            };
            let mut ob = PackedV21OptionBuffers {
                opt_fp16: &mut ofp16_buf,
                opt_i16_slab: &mut oi16_buf,
                opt_u8_slab: &mut ou8_buf,
                opt_counts: &mut ocnt_buf,
                opt_owner: &mut oown_buf,
            };
            let meta = r_into
                .next_batch_into_v21(&mut sb, if need_opts { Some(&mut ob) } else { None }, gd)
                .unwrap()
                .expect("into runner must emit matching batch");

            assert_eq!(meta.model_id, m_ref);
            assert_eq!(meta.kind, k_ref);
            assert_eq!(meta.batch_size, b_ref.batch_size);
            assert_eq!(meta.pack_len, b_ref.pack_len);
            assert_eq!(meta.total_options, b_ref.total_options);
            assert_eq!(meta.privileged, b_ref.privileged);
            assert_eq!(r_into.last_batch_side_counts(), r_ref.last_batch_side_counts());
            assert_eq!(r_into.last_value_score_centers(), r_ref.last_value_score_centers());
            assert_eq!(&fp16_buf[..b_ref.fp16_slab.len()], &b_ref.fp16_slab[..]);
            assert_eq!(&u8_buf[..b_ref.int_u8_slab.len()], &b_ref.int_u8_slab[..]);
            assert_eq!(&i16_buf[..b_ref.int_i16_slab.len()], &b_ref.int_i16_slab[..]);
            if need_priv {
                assert_eq!(&ps_buf[..b_ref.priv_sets.len()], &b_ref.priv_sets[..]);
                assert_eq!(&pfp_buf[..b_ref.priv_fp16_slab.len()], &b_ref.priv_fp16_slab[..]);
            } else {
                assert!(ps_buf.iter().all(|&x| x == -321));
                assert!(pfp_buf.iter().all(|&x| x == 0xFACE));
            }
            if need_opts {
                saw_pol += 1;
                assert_eq!(&ofp16_buf[..b_ref.opt_fp16.len()], &b_ref.opt_fp16[..]);
                assert_eq!(&oi16_buf[..b_ref.opt_i16_slab.len()], &b_ref.opt_i16_slab[..]);
                assert_eq!(&ou8_buf[..b_ref.opt_u8_slab.len()], &b_ref.opt_u8_slab[..]);
                assert_eq!(&ocnt_buf[..b_ref.batch_size], &b_ref.opt_counts[..]);
                assert_eq!(&oown_buf[..b_ref.total_options], &b_ref.opt_owner[..]);
                let logits = vec![0.0f32; b_ref.total_options];
                r_ref.submit_evals(&logits, &[], gd);
                r_into.submit_evals(&logits, &[], gd);
            } else {
                saw_val += 1;
                let vals = vec![0.0f32; b_ref.batch_size];
                r_ref.submit_evals(&[], &vals, gd);
                r_into.submit_evals(&[], &vals, gd);
            }
        }
        assert!(tested_overflow, "must test BufferTooSmall overflow path");
        assert!(saw_pol > 0 && saw_val > 0, "must cover both PolicyOnly and ValueOnly");
    }

    #[test]
    fn wave1_unified_sample_preserves_history_tracker_for_v21_drain() {
        use arknova_encode::v21::{fp16_state_stride, ACTION_SLOTS_V21_DIM, SCALARS_V21_DIM};
        use arknova_encode::public_history::PUB_HISTORY_V2_DIM;

        let gd = game_data();
        let cfg = MacroConfig {
            num_worlds: 2,
            horizon_turns: 2,
            max_rollout_steps: 20,
            max_cands: 2,
            opening_worlds: 2,
            opening_horizon_turns: 2,
            opening_max_cands: 2,
            frame_scope: 2,
            skip_p1_thresh: 0.9999,
            turn_skip_p1_thresh: 0.9999,
            enc_v21: true,
            collect_history: true,
            ..MacroConfig::default()
        };
        let mut runner = MacroH2HRunner::new(
            &[(20369940, 0u8)],
            &[MapId::Map0],
            UnifiedAgentSpec::Macro(cfg),
            UnifiedAgentSpec::Macro(cfg),
            20369941,
            2,
            128,
            false,
            gd,
        );
        runner.pcr_cfg = MacroPcrExportConfig {
            record_unified: true,
            unified_seat_mask: 0b11,
            unified_max_samples: 500,
            ..MacroPcrExportConfig::default()
        };
        // Play until at least 18 game decisions so PublicHistoryTracker accumulates non-zero events
        let mut steps = 0usize;
        while !runner.is_done() && steps < 300 {
            let Some((_m, kind, batch)) = runner.next_batch_v21(gd).unwrap() else {
                break;
            };
            steps += 1;
            match kind {
                MacroBatchKind::PolicyOnly => {
                    runner.submit_evals(&vec![0.0f32; batch.total_options], &[], gd);
                }
                MacroBatchKind::ValueOnly => {
                    runner.submit_evals(&[], &vec![0.0f32; batch.batch_size], gd);
                }
                _ => unreachable!(),
            }
            if runner.slots[0].pending_unified.len() >= 18 {
                break;
            }
        }
        let samples = &runner.slots[0].pending_unified;
        assert!(samples.len() >= 12, "expected unified samples recorded");
        assert!(
            samples.iter().all(|s| s.history_tracker.is_some()),
            "build_unified_sample must populate history_tracker"
        );
        let enc_cfg = EncodeConfig {
            max_seats: 2,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let drained = encode_unified_drain_batch_with_v21(
            samples.clone(),
            enc_cfg,
            true,
            true,
            &runner.pool,
            gd,
        );
        let slabs = drained.v21_slabs.expect("enc_v21 unified drain must attach v21_slabs");
        let stride = fp16_state_stride(slabs.pack_len);
        let ph_off = SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM;
        let mut nz_count = 0usize;
        for bi in 0..slabs.batch_size {
            let row = &slabs.fp16_slab[bi * stride + ph_off..bi * stride + ph_off + PUB_HISTORY_V2_DIM];
            if row.iter().any(|&bits| bits != 0 && bits != 0x8000) {
                nz_count += 1;
            }
        }
        assert!(
            nz_count > 0,
            "pub_history_v2[130] in v21 unified drain must be non-zero after midgame actions"
        );
    }

    #[test]
    fn rare_special_build_buckets_10_11_exempt_in_act_build_root_and_turn_macro_expansion() {
        use arknova_core::ids::ActionKind;
        use arknova_core::state::BuildVerb;

        let gd = game_data();
        // Build a real live Turn state where Seat 0 has Build II upgraded + $30 cash + Build at strength 5!
        let mut st_turn = engine::new_game_with_map(20372900, MapId::Map0, gd, false);
        let mut rng = GameRng::fast(20372901);
        for _ in 0..40 {
            if st_turn.over {
                break;
            }
            if matches!(st_turn.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let opts = engine::legal_options(&st_turn, gd);
            let idx = rng.randrange(opts.len());
            engine::step_trusted(&mut st_turn, &opts[idx], gd);
        }
        assert!(matches!(st_turn.stack.last(), Some(Frame::Turn { .. })));
        let actor = engine::to_move(&st_turn) as usize;
        st_turn.players[actor].money = 30;
        st_turn.players[actor].set_upgraded(ActionKind::Build);
        // Put Build at slot 4 (strength 5) so BOTH ReptileHouse (size 5) and Aviary (size 5) are 100% legal!
        let build_pos = st_turn.players[actor]
            .slots
            .iter()
            .position(|&a| a == ActionKind::Build)
            .expect("Build must be in slots");
        st_turn.players[actor].slots.swap(build_pos, 4);

        // Step into Frame::ActBuild with strength 5 to obtain REAL legal Build-II options containing Buckets 10 & 11!
        let turn_opts = engine::legal_options(&st_turn, gd);
        let build_act_idx = turn_opts
            .iter()
            .position(|o| matches!(o, ActionKey::Act { action: ActionKind::Build, .. }))
            .expect("Act(Build) must be legal at Turn");
        let mut st_build = st_turn.clone();
        engine::step_trusted(&mut st_build, &turn_opts[build_act_idx], gd);
        assert!(matches!(st_build.stack.last(), Some(Frame::ActBuild { .. })));
        let build_opts = engine::legal_options(&st_build, gd);

        // Find real legal representatives for >= 5 regular buckets + ReptileHouse (10) + Aviary (11)
        let mut by_bkt: [Vec<usize>; 13] = std::array::from_fn(|_| Vec::new());
        for (i, o) in build_opts.iter().enumerate() {
            by_bkt[act_build_bucket(o)].push(i);
        }
        assert!(!by_bkt[10].is_empty(), "live Build-II state must have legal ReptileHouse placements");
        assert!(!by_bkt[11].is_empty(), "live Build-II state must have legal Aviary placements");
        let rh_top1 = by_bkt[10][0];
        let av_top1 = by_bkt[11][0];

        // Construct realistic starved-prior logits: 5 regular buckets share ~99.8% prob,
        // while ALL ReptileHouse get <= 0.04% (rh_top1 = 0.0004) and ALL Aviary get <= 0.05% (av_top1 = 0.0005)!
        let build_logits_for = |opts: &[ActionKey], top_reg_prob: f32| -> Vec<f32> {
            let mut probs = vec![1e-6f32; opts.len()];
            let mut reg_assigned = 0usize;
            let reg_mass = [top_reg_prob, 0.04f32, 0.03f32, 0.02f32, 0.015f32];
            for bkt in [0usize, 1, 2, 3, 4] {
                if let Some(i) = opts.iter().position(|o| act_build_bucket(o) == bkt) {
                    if reg_assigned < reg_mass.len() {
                        probs[i] = reg_mass[reg_assigned];
                        reg_assigned += 1;
                    }
                }
            }
            if let Some(i) = opts.iter().position(|o| act_build_bucket(o) == 10) {
                probs[i] = 0.0004;
            }
            if let Some(i) = opts.iter().position(|o| act_build_bucket(o) == 11) {
                probs[i] = 0.0005;
            }
            probs.into_iter().map(|p| p.ln()).collect()
        };

        // --- PATH A & B: ActBuild Root Frame (v43_fast / v9_fast non-v5 path + cand_min_ratio/cand_cum_prob protection!) ---
        for (cand_min_ratio, cand_cum_prob, top_p) in [
            (0.0f32, 0.0f32, 0.55f32),   // v43_fast / v9_fast normal
            (0.05f32, 0.90f32, 0.55f32), // cand_min_ratio + cand_cum_prob active
            (0.0f32, 0.0f32, 0.985f32),  // p1 >= skip_p1_thresh=0.975 blind-skip guard!
        ] {
            let cfg = MacroConfig {
                max_cands: 4,
                min_cand_prob: 0.008,
                skip_p1_thresh: 0.975,
                frame_scope: 2,
                v5_build_top2_strat: false,
                v5_build_exact_dedup: false,
                cand_min_ratio,
                cand_cum_prob,
                num_worlds: 2,
                horizon_turns: 1,
                max_rollout_steps: 10,
                ..MacroConfig::default()
            };
            let mut ms = MacroSearch::start(&st_build, build_opts.clone(), cfg);
            let logits = build_logits_for(&build_opts, top_p);
            let mut det_rng = GameRng::fast(20372910);
            ms.apply_root_policy(&logits, &mut det_rng, gd);
            let cand_roots: Vec<usize> = ms.macro_cands.iter().map(|c| c.root_idx).collect();
            assert!(
                cand_roots.contains(&rh_top1),
                "ActBuild root must retain Top-1 ReptileHouse (ratio={cand_min_ratio}, cum={cand_cum_prob}, top_p={top_p}), got {cand_roots:?}"
            );
            assert!(
                cand_roots.contains(&av_top1),
                "ActBuild root must retain Top-1 Aviary (ratio={cand_min_ratio}, cum={cand_cum_prob}, top_p={top_p}), got {cand_roots:?}"
            );
        }

        // --- PATH C: Frame::Turn -> Act(Build) macro expansion (`apply_macro_sub_policy`, BOTH normal & sub_p >= 0.90!) ---
        for top_sub_p in [0.55f32, 0.94f32] {
            let cfg_t = MacroConfig {
                max_cands: 4,
                expand_turn_macros: 2,
                min_cand_prob: 0.008,
                skip_p1_thresh: 0.975,
                turn_skip_p1_thresh: 0.988,
                frame_scope: 2,
                num_worlds: 2,
                horizon_turns: 1,
                max_rollout_steps: 10,
                ..MacroConfig::default()
            };
            let mut ms_t = MacroSearch::start(&st_turn, turn_opts.clone(), cfg_t);
            // Put Act(Build) + another action above min_cand_prob so Turn probes Act(Build)!
            let mut t_logits = vec![-10.0f32; turn_opts.len()];
            t_logits[build_act_idx] = 0.0;
            let other_idx = if build_act_idx == 0 { 1 } else { 0 };
            t_logits[other_idx] = -0.1;
            let mut det_rng = GameRng::fast(20372920);
            ms_t.apply_root_policy(&t_logits, &mut det_rng, gd);
            assert_eq!(ms_t.phase, MacroPhase::NeedMacroSubPolicy);
            let probe_i = ms_t
                .sub_probes
                .iter()
                .position(|p| p.root_idx == build_act_idx)
                .expect("Act(Build) probe must be queued");
            let sub_logits = build_logits_for(&ms_t.sub_probes[probe_i].mid_opts, top_sub_p);
            ms_t.apply_macro_sub_policy(probe_i, &sub_logits);

            let expanded_bkts: Vec<usize> = ms_t
                .macro_cands
                .iter()
                .filter(|c| c.root_idx == build_act_idx)
                .filter_map(|c| c.sub_opt.as_ref().map(act_build_bucket))
                .collect();
            assert!(
                expanded_bkts.contains(&10),
                "Turn->Act(Build) must expand ReptileHouse (top_sub_p={top_sub_p}), got {expanded_bkts:?}"
            );
            assert!(
                expanded_bkts.contains(&11),
                "Turn->Act(Build) must expand Aviary (top_sub_p={top_sub_p}), got {expanded_bkts:?}"
            );
        }

        // --- REVERSE: Unupgraded Build I (NO legal ReptileHouse / Aviary) -> 100% bit-identical regular selection ---
        let mut st_build1 = st_turn.clone();
        st_build1.players[actor].upgraded &= !ActionKind::Build.bit();
        let t1_opts = engine::legal_options(&st_build1, gd);
        let b1_act = t1_opts
            .iter()
            .position(|o| matches!(o, ActionKey::Act { action: ActionKind::Build, .. }))
            .unwrap();
        engine::step_trusted(&mut st_build1, &t1_opts[b1_act], gd);
        let b1_opts = engine::legal_options(&st_build1, gd);
        assert!(b1_opts.iter().all(|o| !is_rare_special_build_bucket(act_build_bucket(o))));
        let cfg_b1 = MacroConfig {
            max_cands: 3,
            min_cand_prob: 0.008,
            skip_p1_thresh: 0.975,
            frame_scope: 2,
            num_worlds: 2,
            horizon_turns: 1,
            max_rollout_steps: 10,
            ..MacroConfig::default()
        };
        let mut ms_b1 = MacroSearch::start(&st_build1, b1_opts.clone(), cfg_b1);
        let b1_logits = build_logits_for(&b1_opts, 0.55);
        let mut det_rng = GameRng::fast(20372930);
        ms_b1.apply_root_policy(&b1_logits, &mut det_rng, gd);
        assert_eq!(ms_b1.macro_cands.len(), 3, "Build-I frame must keep exact max_cands=3 with zero extra slots");
        // Verify no BuildVerb::Build ReptileHouse/Aviary exists
        let _ = BuildVerb::Build;
    }

    #[test]
    fn axis_d_semantic_sub_strat_act_cards_zero_leak_and_root_sub_diversification() {
        use arknova_core::data::MetricSpec;
        use arknova_core::ids::ActionKind;
        use arknova_core::state::{AnimalPhase, BuildVerb, ProjectTarget};

        let gd = game_data();
        // 1. Live Turn state for Act(Cards) positive + negative (legacy OFF, Break, variant=2 MarineDigging) tests
        let mut st_turn = engine::new_game_with_map(20380901, MapId::Map0, gd, false);
        let mut rng = GameRng::fast(20380902);
        for _ in 0..40 {
            if st_turn.over || matches!(st_turn.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let opts = engine::legal_options(&st_turn, gd);
            let idx = rng.randrange(opts.len());
            engine::step_trusted(&mut st_turn, &opts[idx], gd);
        }
        assert!(matches!(st_turn.stack.last(), Some(Frame::Turn { .. })));
        let actor = engine::to_move(&st_turn) as usize;
        // Put Cards at slot 4 (strength 5 => may_snap=true!) and ensure variant=0 and break_pos far from Break
        let cards_pos = st_turn.players[actor]
            .slots
            .iter()
            .position(|&a| a == ActionKind::Cards)
            .expect("Cards must be in slots");
        st_turn.players[actor].slots.swap(cards_pos, 4);
        st_turn.players[actor].action_variants[ActionKind::Cards.idx()] = 0;
        st_turn.break_pos = 0;
        let orig_deck = st_turn.deck.clone();

        let turn_opts = engine::legal_options(&st_turn, gd);
        let cards_act_idx = turn_opts
            .iter()
            .position(|o| matches!(o, ActionKey::Act { action: ActionKind::Cards, .. }))
            .expect("Act(Cards) must be legal");
        let other_idx = if cards_act_idx == 0 { 1 } else { 0 };
        let mut t_logits = vec![-10.0f32; turn_opts.len()];
        t_logits[cards_act_idx] = 0.0;
        t_logits[other_idx] = -0.1;

        let make_turn_cfg = |sem: bool| MacroConfig {
            max_cands: 4,
            expand_turn_macros: 3,
            min_cand_prob: 0.008,
            skip_p1_thresh: 0.975,
            turn_skip_p1_thresh: 0.988,
            frame_scope: 2,
            num_worlds: 2,
            horizon_turns: 1,
            max_rollout_steps: 10,
            semantic_sub_strat: sem,
            ..MacroConfig::default()
        };

        // Positive: `semantic_sub_strat=true` probes `Turn -> Act(Cards)` cleanly and expands Deck + Snap(i)
        // with ZERO mutation of `true_state.deck`!
        let mut ms_on = MacroSearch::start(&st_turn, turn_opts.clone(), make_turn_cfg(true));
        let mut det_rng = GameRng::fast(20380910);
        ms_on.apply_root_policy(&t_logits, &mut det_rng, gd);
        assert_eq!(ms_on.phase, MacroPhase::NeedMacroSubPolicy);
        let c_probe = ms_on
            .sub_probes
            .iter()
            .position(|p| p.root_idx == cards_act_idx)
            .expect("Act(Cards) probe must be queued when semantic_sub_strat=true");
        assert!(matches!(
            ms_on.sub_probes[c_probe].mid_state.stack.last(),
            Some(Frame::ActCards { .. })
        ));
        assert_eq!(ms_on.sub_probes[c_probe].mid_state.deck, orig_deck, "ActCards probe must draw 0 cards");
        assert_eq!(ms_on.true_state.deck, orig_deck, "true_state.deck must remain untouched");
        let n_sub = ms_on.sub_probes[c_probe].mid_opts.len();
        assert!(n_sub >= 2);
        let sub_logits = vec![0.0f32; n_sub];
        ms_on.apply_macro_sub_policy(c_probe, &sub_logits);
        let expanded_cards: Vec<&ActionKey> = ms_on
            .macro_cands
            .iter()
            .filter(|c| c.root_idx == cards_act_idx)
            .filter_map(|c| c.sub_opt.as_ref())
            .collect();
        assert!(
            expanded_cards.len() >= 2
                && expanded_cards.iter().any(|o| matches!(o, ActionKey::Deck))
                && expanded_cards.iter().any(|o| matches!(o, ActionKey::Snap(_))),
            "Turn->Act(Cards) must expand Deck + Snap(i), got {expanded_cards:?}"
        );

        // Negative 1: `semantic_sub_strat=false` does NOT probe `Act(Cards)` (exact legacy parity)
        let mut ms_off = MacroSearch::start(&st_turn, turn_opts.clone(), make_turn_cfg(false));
        let mut det_rng = GameRng::fast(20380910);
        ms_off.apply_root_policy(&t_logits, &mut det_rng, gd);
        assert!(
            !ms_off.sub_probes.iter().any(|p| p.root_idx == cards_act_idx),
            "semantic_sub_strat=false must NOT probe Act(Cards)"
        );

        // Negative 2: `Act(Cards)` triggering Break MUST be rejected by `safe_det` (0 deck leak!)
        let mut st_break = st_turn.clone();
        st_break.break_pos = T::BREAK_TRACK_2P - 1;
        let mut ms_brk = MacroSearch::start(&st_break, turn_opts.clone(), make_turn_cfg(true));
        let mut det_rng = GameRng::fast(20380911);
        ms_brk.apply_root_policy(&t_logits, &mut det_rng, gd);
        assert!(
            !ms_brk.sub_probes.iter().any(|p| p.root_idx == cards_act_idx),
            "Act(Cards) triggering Break MUST NOT enter deterministic macro sub-probe"
        );
        assert_eq!(ms_brk.true_state.deck, orig_deck);

        // Negative 3: `Act(Cards)` with Marine Worlds `variant=2` (pushes `MarineDigging`) MUST be rejected!
        let mut st_dig = st_turn.clone();
        st_dig.players[actor].action_variants[ActionKind::Cards.idx()] = 2;
        let mut ms_dig = MacroSearch::start(&st_dig, turn_opts.clone(), make_turn_cfg(true));
        let mut det_rng = GameRng::fast(20380912);
        ms_dig.apply_root_policy(&t_logits, &mut det_rng, gd);
        assert!(
            !ms_dig.sub_probes.iter().any(|p| p.root_idx == cards_act_idx),
            "Act(Cards) variant=2 (MarineDigging) MUST NOT enter deterministic macro sub-probe"
        );
        assert_eq!(ms_dig.true_state.deck, orig_deck);

        // 2. Real legal ActAssociation: BOTH root (`per_group_k=2`) AND `Turn -> Act(Association)` (`per_group_k=1`)
        let (pid, need_icon) = st_turn
            .base_projects
            .iter()
            .copied()
            .find_map(|p| {
                let spec = gd.card(p).project.as_ref()?;
                if let MetricSpec::CountIcons { tag, .. } = spec.metric {
                    Some((p, tag))
                } else {
                    None
                }
            })
            .expect("base_projects must include a CountIcons project");
        let mut st_assoc_turn = st_turn.clone();
        let assoc_pos = st_assoc_turn.players[actor]
            .slots
            .iter()
            .position(|&a| a == ActionKind::Association)
            .expect("Association must be in slots");
        st_assoc_turn.players[actor].slots.swap(assoc_pos, 4);
        st_assoc_turn.players[actor].action_variants[ActionKind::Association.idx()] = 0;
        st_assoc_turn.players[actor].workers = 3;
        st_assoc_turn.players[actor].workers_out = [0; 4];
        st_assoc_turn.players[actor].reputation = 5;
        st_assoc_turn.players[actor].money = 30;
        let icon_cards: Vec<arknova_core::ids::CardId> = gd
            .cards
            .iter()
            .filter(|c| c.card_type == CardType::Animal && c.printed_icons[need_icon.idx()] > 0)
            .map(|c| c.id)
            .take(5)
            .collect();
        assert_eq!(icon_cards.len(), 5);
        st_assoc_turn.players[actor].zoo_cards.extend(icon_cards);

        let mut st_assoc = st_assoc_turn.clone();
        st_assoc.stack.push(Frame::ActAssociation {
            player: actor as u8,
            strength: 5,
            remaining: 5,
            used: 0,
            donated: false,
            side2: true,
            variant: 0,
        });
        let assoc_opts = engine::legal_options(&st_assoc, gd);
        let mut open_pos: Vec<u8> = assoc_opts
            .iter()
            .filter_map(|o| match o {
                ActionKey::ProjectSupport {
                    target: ProjectTarget::Card(c),
                    pos,
                    ..
                } if *c == pid => Some(*pos),
                _ => None,
            })
            .collect();
        open_pos.sort_unstable();
        open_pos.dedup();
        assert!(open_pos.len() >= 2, "base project must have >=2 open slot tiers, got {open_pos:?}");
        let (pos_a, pos_b) = (open_pos[0], open_pos[1]);
        let pos_a_idxs: Vec<usize> = assoc_opts
            .iter()
            .enumerate()
            .filter_map(|(i, o)| match o {
                ActionKey::ProjectSupport {
                    target: ProjectTarget::Card(c),
                    pos,
                    ..
                } if *c == pid && *pos == pos_a => Some(i),
                _ => None,
            })
            .collect();
        let pos_b_idx = assoc_opts
            .iter()
            .position(|o| {
                matches!(
                    o,
                    ActionKey::ProjectSupport {
                        target: ProjectTarget::Card(c),
                        pos,
                        ..
                    } if *c == pid && *pos == pos_b
                )
            })
            .expect("real ActAssociation must have legal second-tier project support");
        let pz_idx = assoc_opts
            .iter()
            .position(|o| matches!(o, ActionKey::PartnerZoo { .. }))
            .expect("real ActAssociation must have legal PartnerZoo");
        assert!(pos_a_idxs.len() >= 3, "need >=3 real map cube tokens for pos_a");
        let (t0, t1, t2) = (pos_a_idxs[0], pos_a_idxs[1], pos_a_idxs[2]);

        let mut assoc_logits = vec![-20.0f32; assoc_opts.len()];
        assoc_logits[t0] = 0.35f32.ln();
        assoc_logits[t1] = 0.25f32.ln();
        assoc_logits[t2] = 0.20f32.ln();
        assoc_logits[pos_b_idx] = 0.12f32.ln();
        assoc_logits[pz_idx] = 0.08f32.ln();

        let cfg_r_off = MacroConfig {
            max_cands: 4,
            min_cand_prob: 0.008,
            skip_p1_thresh: 0.975,
            frame_scope: 2,
            num_worlds: 2,
            horizon_turns: 1,
            max_rollout_steps: 10,
            semantic_sub_strat: false,
            ..MacroConfig::default()
        };
        let cfg_r_on = MacroConfig {
            semantic_sub_strat: true,
            ..cfg_r_off
        };
        let mut ms_a_off = MacroSearch::start(&st_assoc, assoc_opts.clone(), cfg_r_off);
        let mut det_rng = GameRng::fast(20380913);
        ms_a_off.apply_root_policy(&assoc_logits, &mut det_rng, gd);
        let c_off: Vec<usize> = ms_a_off.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(c_off, vec![t0, t1, t2, pos_b_idx], "legacy OFF keeps raw top-4 (3 duplicate tokens)");

        let mut ms_a_on = MacroSearch::start(&st_assoc, assoc_opts, cfg_r_on);
        let mut det_rng = GameRng::fast(20380913);
        ms_a_on.apply_root_policy(&assoc_logits, &mut det_rng, gd);
        let c_on: Vec<usize> = ms_a_on.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(
            c_on,
            vec![t0, t1, pos_b_idx, pz_idx],
            "semantic_sub_strat=true caps duplicate tokens at 2 and surfaces PartnerZoo while preserving second pos tier"
        );

        // 2b. `Turn -> Act(Association)` `apply_macro_sub_policy` (`per_group_k=1` vs raw OFF)
        let assoc_turn_opts = engine::legal_options(&st_assoc_turn, gd);
        let assoc_act_idx = assoc_turn_opts
            .iter()
            .position(|o| matches!(o, ActionKey::Act { action: ActionKind::Association, .. }))
            .expect("Act(Association) must be legal");
        let other_a_idx = if assoc_act_idx == 0 { 1 } else { 0 };
        let mut at_logits = vec![-10.0f32; assoc_turn_opts.len()];
        at_logits[assoc_act_idx] = 0.0;
        at_logits[other_a_idx] = -0.1;

        for sem in [false, true] {
            let mut ms_at = MacroSearch::start(&st_assoc_turn, assoc_turn_opts.clone(), make_turn_cfg(sem));
            let mut det_rng = GameRng::fast(20380916);
            ms_at.apply_root_policy(&at_logits, &mut det_rng, gd);
            let a_probe = ms_at
                .sub_probes
                .iter()
                .position(|p| p.root_idx == assoc_act_idx)
                .expect("Act(Association) probe must be queued");
            let mid_opts = &ms_at.sub_probes[a_probe].mid_opts;
            let mpa: Vec<usize> = mid_opts
                .iter()
                .enumerate()
                .filter_map(|(i, o)| match o {
                    ActionKey::ProjectSupport {
                        target: ProjectTarget::Card(c),
                        pos,
                        ..
                    } if *c == pid && *pos == pos_a => Some(i),
                    _ => None,
                })
                .collect();
            let mpb = mid_opts
                .iter()
                .position(|o| {
                    matches!(
                        o,
                        ActionKey::ProjectSupport {
                            target: ProjectTarget::Card(c),
                            pos,
                            ..
                        } if *c == pid && *pos == pos_b
                    )
                })
                .expect("sub probe must include second pos tier");
            let mpz = mid_opts
                .iter()
                .position(|o| matches!(o, ActionKey::PartnerZoo { .. }))
                .expect("sub probe must include PartnerZoo");
            assert!(mpa.len() >= 3);
            let mut sl = vec![-20.0f32; mid_opts.len()];
            sl[mpa[0]] = 0.35f32.ln();
            sl[mpa[1]] = 0.25f32.ln();
            sl[mpa[2]] = 0.20f32.ln();
            sl[mpb] = 0.12f32.ln();
            sl[mpz] = 0.08f32.ln();
            let want_on = vec![
                mid_opts[mpa[0]].clone(),
                mid_opts[mpb].clone(),
                mid_opts[mpz].clone(),
            ];
            let want_off = vec![
                mid_opts[mpa[0]].clone(),
                mid_opts[mpa[1]].clone(),
                mid_opts[mpa[2]].clone(),
            ];
            ms_at.apply_macro_sub_policy(a_probe, &sl);
            let got: Vec<ActionKey> = ms_at
                .macro_cands
                .iter()
                .filter(|c| c.root_idx == assoc_act_idx)
                .filter_map(|c| c.sub_opt.clone())
                .collect();
            if sem {
                assert_eq!(got, want_on, "Turn->Act(Association) per_group_k=1 must collapse duplicate pos_a tokens and keep pos_b + PartnerZoo");
            } else {
                assert_eq!(got, want_off, "Turn->Act(Association) OFF must keep raw top-3 duplicate tokens");
            }
        }

        // 3. Real legal `ActAnimals` root diversification (`per_group_k=2`)
        let mut st_ani = st_turn.clone();
        st_ani.players[actor].money = 50;
        let orig_stack_len = st_ani.stack.len();
        let map_def = gd.map(st_ani.players[actor].zoo.map_id);
        for _ in 0..3 {
            let spots = st_ani.players[actor].zoo.legal_placements(
                map_def,
                BuildingKind::Enclosure,
                2,
                false,
                0,
                0,
                0,
                true,
                false,
                false,
            );
            assert!(!spots.is_empty(), "must have >=3 legal size-2 enclosure placements");
            arknova_core::effects::place_building(
                &mut st_ani,
                actor as u8,
                BuildingKind::Enclosure,
                2,
                spots[0],
                None,
                0,
                gd,
            );
            st_ani.stack.truncate(orig_stack_len);
        }
        let simple_animals: Vec<arknova_core::ids::CardId> = gd
            .cards
            .iter()
            .filter(|c| {
                c.card_type == CardType::Animal
                    && matches!(c.standard_size, Some(1 | 2))
                    && c.animal_reqs.is_empty()
                    && c.enc_rock == 0
                    && c.enc_water == 0
                    && c.cost <= 15
                    && c.flock_size.is_none()
            })
            .map(|c| c.id)
            .take(2)
            .collect();
        assert_eq!(simple_animals.len(), 2);
        let (c_a, c_b) = (simple_animals[0], simple_animals[1]);
        st_ani.players[actor].hand = vec![c_a, c_b];
        st_ani.stack.push(Frame::ActAnimals {
            player: actor as u8,
            remaining: 2,
            played: 0,
            phase: AnimalPhase::Play,
            all_small: false,
            upgraded: true,
            variant: 0,
            strength: 5,
        });
        let ani_opts = engine::legal_options(&st_ani, gd);
        let a_idxs: Vec<usize> = ani_opts
            .iter()
            .enumerate()
            .filter_map(|(i, o)| match o {
                ActionKey::AnimalPlay {
                    target: ProjectTarget::Card(c),
                    ..
                } if *c == c_a => Some(i),
                _ => None,
            })
            .collect();
        let b_idx = ani_opts
            .iter()
            .position(|o| {
                matches!(
                    o,
                    ActionKey::AnimalPlay {
                        target: ProjectTarget::Card(c),
                        ..
                    } if *c == c_b
                )
            })
            .expect("second animal card must have legal AnimalPlay");
        assert!(a_idxs.len() >= 3, "need >=3 legal enclosures for card A, got {}", a_idxs.len());
        let mut ani_logits = vec![-20.0f32; ani_opts.len()];
        ani_logits[a_idxs[0]] = 0.40f32.ln();
        ani_logits[a_idxs[1]] = 0.30f32.ln();
        ani_logits[a_idxs[2]] = 0.20f32.ln();
        ani_logits[b_idx] = 0.10f32.ln();

        let cfg_ani_off = MacroConfig { max_cands: 3, ..cfg_r_off };
        let cfg_ani_on = MacroConfig { max_cands: 3, ..cfg_r_on };
        let mut ms_ani_off = MacroSearch::start(&st_ani, ani_opts.clone(), cfg_ani_off);
        let mut det_rng = GameRng::fast(20380914);
        ms_ani_off.apply_root_policy(&ani_logits, &mut det_rng, gd);
        let c_ani_off: Vec<usize> = ms_ani_off.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(c_ani_off, vec![a_idxs[0], a_idxs[1], a_idxs[2]], "ActAnimals OFF keeps 3 duplicate enclosures");

        let mut ms_ani_on = MacroSearch::start(&st_ani, ani_opts, cfg_ani_on);
        let mut det_rng = GameRng::fast(20380914);
        ms_ani_on.apply_root_policy(&ani_logits, &mut det_rng, gd);
        let c_ani_on: Vec<usize> = ms_ani_on.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(
            c_ani_on,
            vec![a_idxs[0], a_idxs[1], b_idx],
            "ActAnimals root per_group_k=2 must cap card A enclosures at 2 and surface card B"
        );

        // 4. Real legal `FreeBuild` root diversification (`per_group_k=2` on BuildVerb::Place)
        let mut st_fb = st_turn.clone();
        st_fb.stack.push(Frame::FreeBuild {
            player: actor as u8,
            kinds: [(BuildingKind::Kiosk, 1), (BuildingKind::Pavilion, 1)]
                .into_iter()
                .collect(),
            left: 1,
        });
        let fb_opts = engine::legal_options(&st_fb, gd);
        let k_idxs: Vec<usize> = fb_opts
            .iter()
            .enumerate()
            .filter_map(|(i, o)| match o {
                ActionKey::Build {
                    verb: BuildVerb::Place,
                    kind: BuildingKind::Kiosk,
                    ..
                } => Some(i),
                _ => None,
            })
            .collect();
        let pav_idx = fb_opts
            .iter()
            .position(|o| {
                matches!(
                    o,
                    ActionKey::Build {
                        verb: BuildVerb::Place,
                        kind: BuildingKind::Pavilion,
                        ..
                    }
                )
            })
            .expect("FreeBuild must have legal Pavilion placement");
        assert!(k_idxs.len() >= 3, "need >=3 legal Kiosk placements in FreeBuild, got {}", k_idxs.len());
        let mut fb_logits = vec![-20.0f32; fb_opts.len()];
        fb_logits[k_idxs[0]] = 0.40f32.ln();
        fb_logits[k_idxs[1]] = 0.30f32.ln();
        fb_logits[k_idxs[2]] = 0.20f32.ln();
        fb_logits[pav_idx] = 0.10f32.ln();

        let mut ms_fb_off = MacroSearch::start(&st_fb, fb_opts.clone(), cfg_ani_off);
        let mut det_rng = GameRng::fast(20380915);
        ms_fb_off.apply_root_policy(&fb_logits, &mut det_rng, gd);
        let c_fb_off: Vec<usize> = ms_fb_off.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(c_fb_off, vec![k_idxs[0], k_idxs[1], k_idxs[2]], "FreeBuild OFF keeps 3 duplicate Kiosks");

        let mut ms_fb_on = MacroSearch::start(&st_fb, fb_opts, cfg_ani_on);
        let mut det_rng = GameRng::fast(20380915);
        ms_fb_on.apply_root_policy(&fb_logits, &mut det_rng, gd);
        let c_fb_on: Vec<usize> = ms_fb_on.macro_cands.iter().map(|c| c.root_idx).collect();
        assert_eq!(
            c_fb_on,
            vec![k_idxs[0], k_idxs[1], pav_idx],
            "FreeBuild root per_group_k=2 must cap Kiosk bucket at 2 and surface Pavilion"
        );
    }
}
