//! PyO3 bindings for Arkos 2.2 Search (`Arkos-Search v8` & Regime A0/A1 `UnifiedSearchSample` Drain).
//!
//! Strictly isolated from legacy `search_bindings.rs` (`0.00e+00` backward parity).
//! Exposes:
//! - `GumbelIsMctsRunner` (`V8H2HRunner`: V8 vs V8 / MacroSearch `v43_fast` / `v43_titan` / Greedy + Regime A1 PCR drain)
//! - `SingleV8Runner` (online interactive single-move V8 with `CB-4` `hidden_reveal_epoch` subtree reuse)
//! - `MacroPcrRunner` (`MacroH2HRunner` with Regime A0 Asymmetric PCR + `UnifiedSearchSample` drain + `bpb>=2` + `SetupKeep 16/70`)
//! - `state_hidden_reveal_epoch(env)` (`CB-4` observability helper)
//! - `unified_search_sample_schema()` (canonical cross-line key contract)

use crate::search_bindings::encoded_batch_v20_to_pydict;
use crate::ParityEnv;
use arknova_core::data::game_data;
use arknova_core::determinize::{self, BeliefHandMode};
use arknova_core::effects;
use arknova_core::engine;
use arknova_core::ids::{CardId, N_PLAYERS};
use arknova_core::public_events;
use arknova_core::public_history::PUB_HISTORY_DIM;
use arknova_core::rng::GameRng;
use arknova_encode::v21::{
    fp16_state_stride, int_i16_stride, int_u8_stride, OPT_I16_STRIDE, OPT_NUMBERS_V21,
    OPT_U8_STRIDE, PRIV_FP16_STRIDE, V21_VERSION,
};
use arknova_encode::vocab as EV;
use arknova_search::{
    GumbelIsMcts, MacroBatchKind, MacroConfig, MacroExportConfig, MacroGameResult,
    MacroH2HRunner as RustMacroH2HRunner, MacroPcrExportConfig, MacroSideTelemetry,
    SingleV8Runner as RustSingleV8Runner, UnifiedAgentSpec, UnifiedSearchDrainBatch, V8AgentSpec,
    V8Config, V8EncodedBatch, V8ExportConfig, V8H2HRunner as RustV8H2HRunner, V8SearchResult,
    V8SideTelemetry, V8Telemetry,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

// ============================================================================
// Canonical Schema Contract (Shared with train-strategist `exit_shards.py`)
// ============================================================================

const UNIFIED_SEARCH_SAMPLE_KEYS: &[&str] = &[
    "batch_size",
    "total_options",
    "total_cands",
    "pack_len",
    "enc_v20",
    // Public state observation tensors (0-bit private info!)
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "v20_global",
    "pub_history",
    // Segregated privileged observation tensors (V_search / critic training ONLY!)
    "priv_sets",
    "priv_positions",
    "priv_scalars",
    // Ragged legal options `[M]`
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_packed_slots",
    "option_build_cat",
    "counts",
    "owner",
    // Search Completed-Q & policy supervision
    "pi_prior",
    "pi_imp",
    "cand_q",
    "cand_se_crn",
    "cand_mask",
    "cand_indices",
    "cand_counts",
    // Metadata & realized search-play outcomes + Canonical 12-Target inc_aux_12
    "q_root",
    "chosen_idx",
    "greedy_idx",
    "was_searched",
    "was_override",
    "was_full_pcr",
    "frame_kind",
    "turn_pp",
    "turn_idx",
    "seat",
    "map_id",
    "model_id",
    "game_id",
    "deal_seed",
    "z_win_search",
    "z_mgn_search",
    "inc_aux_12",
    "inc_aux_valid",
];

// ============================================================================
// Dict Parsing Helpers (`V8Config`, `MacroConfig`, `V8AgentSpec`, `UnifiedAgentSpec`)
// ============================================================================

fn get_bool(d: &Bound<'_, PyDict>, k: &str, def: bool) -> PyResult<bool> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<bool>(),
        _ => Ok(def),
    }
}
fn get_usize(d: &Bound<'_, PyDict>, k: &str, def: usize) -> PyResult<usize> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<usize>(),
        _ => Ok(def),
    }
}
fn get_i32(d: &Bound<'_, PyDict>, k: &str, def: i32) -> PyResult<i32> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<i32>(),
        _ => Ok(def),
    }
}
fn get_u8(d: &Bound<'_, PyDict>, k: &str, def: u8) -> PyResult<u8> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<u8>(),
        _ => Ok(def),
    }
}
fn get_u16(d: &Bound<'_, PyDict>, k: &str, def: u16) -> PyResult<u16> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<u16>(),
        _ => Ok(def),
    }
}
fn get_u32(d: &Bound<'_, PyDict>, k: &str, def: u32) -> PyResult<u32> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<u32>(),
        _ => Ok(def),
    }
}
fn get_f32(d: &Bound<'_, PyDict>, k: &str, def: f32) -> PyResult<f32> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<f32>(),
        _ => Ok(def),
    }
}
fn get_string(d: &Bound<'_, PyDict>, k: &str, def: &str) -> PyResult<String> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => v.extract::<String>(),
        _ => Ok(def.to_string()),
    }
}

fn parse_v8_config(d: &Bound<'_, PyDict>) -> PyResult<V8Config> {
    let def = V8Config::default();
    let enc_v21 = get_bool(d, "enc_v21", def.enc_v21)?;
    let enc_v20 = get_bool(d, "enc_v20", def.enc_v20)?;
    let v18_housing = get_bool(d, "v18_housing", def.v18_housing)? || enc_v20 || enc_v21;
    let max_seats = get_usize(d, "max_seats", def.max_seats)?;
    if max_seats != N_PLAYERS {
        return Err(PyValueError::new_err(format!(
            "Arkos-Search v8 2P requires max_seats={N_PLAYERS} (got {max_seats})"
        )));
    }
    let h_roll_turns = get_i32(d, "h_roll_turns", def.h_roll_turns)?;
    if h_roll_turns < 0 {
        return Err(PyValueError::new_err(format!(
            "h_roll_turns must be >= 0 (got {h_roll_turns})"
        )));
    }
    let build_per_bucket = get_usize(d, "build_per_bucket", def.build_per_bucket)?;
    if build_per_bucket == 0 {
        return Err(PyValueError::new_err("build_per_bucket must be >= 1"));
    }
    let virtual_loss_batch = get_usize(d, "virtual_loss_batch", def.virtual_loss_batch)?;
    if virtual_loss_batch == 0 {
        return Err(PyValueError::new_err("virtual_loss_batch must be >= 1"));
    }
    Ok(V8Config {
        num_worlds: get_usize(d, "num_worlds", def.num_worlds)?.max(1),
        opening_worlds: get_usize(d, "opening_worlds", def.opening_worlds)?.max(1),
        endgame_worlds: get_usize(d, "endgame_worlds", def.endgame_worlds)?.max(1),
        sims_per_world: get_u32(d, "sims_per_world", def.sims_per_world)?.max(1),
        virtual_loss_batch,
        virtual_loss_penalty: get_f32(d, "virtual_loss_penalty", def.virtual_loss_penalty)?,
        max_considered: get_usize(d, "max_considered", def.max_considered)?.max(2),
        opening_max_cands: get_usize(d, "opening_max_cands", def.opening_max_cands)?.max(2),
        action_draft_expand_all: get_bool(
            d,
            "action_draft_expand_all",
            def.action_draft_expand_all,
        )?,
        build_per_bucket,
        min_cand_prob: get_f32(d, "min_cand_prob", def.min_cand_prob)?,
        skip_trivial_frames: get_bool(d, "skip_trivial_frames", def.skip_trivial_frames)?,
        skip_p1_thresh: get_f32(d, "skip_p1_thresh", def.skip_p1_thresh)?,
        turn_skip_p1_thresh: get_f32(d, "turn_skip_p1_thresh", def.turn_skip_p1_thresh)?,
        endgame_skip_p1_thresh: get_f32(
            d,
            "endgame_skip_p1_thresh",
            def.endgame_skip_p1_thresh,
        )?,
        opening_skip_p1_thresh: get_f32(
            d,
            "opening_skip_p1_thresh",
            def.opening_skip_p1_thresh,
        )?,
        add_gumbel_noise: get_bool(d, "add_gumbel_noise", def.add_gumbel_noise)?,
        gumbel_scale: get_f32(d, "gumbel_scale", def.gumbel_scale)?,
        min_visits_per_phase: get_u32(d, "min_visits_per_phase", def.min_visits_per_phase)?.max(1),
        race_eps: get_f32(d, "race_eps", def.race_eps)?,
        race_t_stop: get_f32(d, "race_t_stop", def.race_t_stop)?,
        race_min_visits_per_world: get_u32(
            d,
            "race_min_visits_per_world",
            def.race_min_visits_per_world,
        )?
        .max(1),
        c_visit: get_f32(d, "c_visit", def.c_visit)?,
        c_scale_me: get_f32(d, "c_scale_me", def.c_scale_me)?,
        q_rescale_floor: get_f32(d, "q_rescale_floor", def.q_rescale_floor)?,
        opp_pikl_eta: get_f32(d, "opp_pikl_eta", def.opp_pikl_eta)?,
        use_aq_prior: get_bool(d, "use_aq_prior", def.use_aq_prior)?,
        aq_clip: get_f32(d, "aq_clip", def.aq_clip)?,
        endgame_vp_thresh: get_i32(d, "endgame_vp_thresh", def.endgame_vp_thresh)?,
        dynamic_score_center: get_bool(d, "dynamic_score_center", def.dynamic_score_center)?,
        score_center_scale: get_f32(d, "score_center_scale", def.score_center_scale)?,
        term_mgn_w: get_f32(d, "term_mgn_w", def.term_mgn_w)?,
        use_leverage_budget: get_bool(d, "use_leverage_budget", def.use_leverage_budget)?,
        h_roll_turns,
        h_roll_early_only_turn: get_i32(
            d,
            "h_roll_early_only_turn",
            def.h_roll_early_only_turn,
        )?,
        h_roll_max_steps: get_usize(d, "h_roll_max_steps", def.h_roll_max_steps)?.max(1),
        enable_subtree_reuse: get_bool(d, "enable_subtree_reuse", def.enable_subtree_reuse)?,
        time_budget_ms: get_u32(d, "time_budget_ms", def.time_budget_ms)?,
        enc_v20,
        enc_v21,
        collect_history: get_bool(d, "collect_history", def.collect_history)?,
        v18_housing,
        max_seats,
        beta_imp: get_f32(d, "beta_imp", def.beta_imp)?,
        se_floor: get_f32(d, "se_floor", def.se_floor)?,
    })
}

fn parse_macro_config(d: &Bound<'_, PyDict>) -> PyResult<MacroConfig> {
    let def = MacroConfig::default();
    let enc_v21 = get_bool(d, "enc_v21", def.enc_v21)?;
    let enc_v20 = get_bool(d, "enc_v20", def.enc_v20)? && !enc_v21;
    let v18_housing = get_bool(d, "v18_housing", def.v18_housing)? || enc_v20 || enc_v21;
    let max_seats = get_usize(d, "max_seats", def.max_seats)?;
    if max_seats != N_PLAYERS {
        return Err(PyValueError::new_err(format!(
            "2P MacroConfig requires max_seats={N_PLAYERS} (got {max_seats})"
        )));
    }
    let bhm_str = get_string(d, "belief_hand_mode", "off")?;
    let belief_hand_mode = match bhm_str.to_ascii_lowercase().as_str() {
        "off" | "" => BeliefHandMode::Off,
        "legacy" => BeliefHandMode::Legacy,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid belief_hand_mode='{other}'"
            )));
        }
    };
    let build_per_bucket = get_usize(d, "build_per_bucket", def.build_per_bucket)?;
    if build_per_bucket == 0 {
        return Err(PyValueError::new_err("build_per_bucket must be >= 1"));
    }
    let terminal_anchor_mode = get_u8(d, "terminal_anchor_mode", def.terminal_anchor_mode)?;
    Ok(MacroConfig {
        num_worlds: get_usize(d, "num_worlds", def.num_worlds)?,
        horizon_turns: get_i32(d, "horizon_turns", def.horizon_turns)?,
        max_rollout_steps: get_usize(d, "max_rollout_steps", def.max_rollout_steps)?,
        max_cands: get_usize(d, "max_cands", def.max_cands)?,
        opening_worlds: get_usize(d, "opening_worlds", def.opening_worlds)?,
        opening_horizon_turns: get_i32(d, "opening_horizon_turns", def.opening_horizon_turns)?,
        opening_max_cands: get_usize(d, "opening_max_cands", def.opening_max_cands)?,
        endgame_vp_thresh: get_i32(d, "endgame_vp_thresh", def.endgame_vp_thresh)?,
        endgame_worlds: get_usize(d, "endgame_worlds", def.endgame_worlds)?,
        endgame_horizon_turns: get_i32(d, "endgame_horizon_turns", def.endgame_horizon_turns)?,
        skip_p1_thresh: get_f32(d, "skip_p1_thresh", def.skip_p1_thresh)?,
        endgame_skip_p1_thresh: get_f32(
            d,
            "endgame_skip_p1_thresh",
            def.endgame_skip_p1_thresh,
        )?,
        min_cand_prob: get_f32(d, "min_cand_prob", def.min_cand_prob)?,
        build_per_bucket,
        frame_scope: get_u8(d, "frame_scope", def.frame_scope)?,
        prior_weight: get_f32(d, "prior_weight", def.prior_weight)?,
        use_privileged_value: get_bool(d, "privileged", def.use_privileged_value)?,
        endgame_proj_blend: get_f32(d, "endgame_proj_blend", def.endgame_proj_blend)?,
        halving_first_worlds: get_usize(d, "halving_first_worlds", def.halving_first_worlds)?,
        rollout_temp: get_f32(d, "rollout_temp", def.rollout_temp)?,
        v18_housing,
        max_seats,
        term_mgn_w: get_f32(d, "term_mgn_w", def.term_mgn_w)?,
        belief_final_beta: get_f32(d, "belief_final_beta", def.belief_final_beta)?,
        expand_turn_macros: get_usize(d, "expand_turn_macros", def.expand_turn_macros)?,
        opp_reply_cands: get_usize(d, "opp_reply_cands", def.opp_reply_cands)?,
        opp_reply_p_thresh: get_f32(d, "opp_reply_p_thresh", def.opp_reply_p_thresh)?,
        opp_minimax_w: get_f32(d, "opp_minimax_w", def.opp_minimax_w)?,
        traj_val_turn: get_i32(d, "traj_val_turn", def.traj_val_turn)?,
        traj_val_weight: get_f32(d, "traj_val_weight", def.traj_val_weight)?,
        me_next_cands: get_usize(d, "me_next_cands", def.me_next_cands)?,
        me_next_p_thresh: get_f32(d, "me_next_p_thresh", def.me_next_p_thresh)?,
        me_max_w: get_f32(d, "me_max_w", def.me_max_w)?,
        verify_extra_worlds: get_usize(d, "verify_extra_worlds", def.verify_extra_worlds)?,
        verify_margin: get_f32(d, "verify_margin", def.verify_margin)?,
        verify_top_k: get_usize(d, "verify_top_k", def.verify_top_k)?,
        opp_sub_fork: get_bool(d, "opp_sub_fork", def.opp_sub_fork)?,
        me_sub_fork: get_bool(d, "me_sub_fork", def.me_sub_fork)?,
        traj_val_turn2: get_i32(d, "traj_val_turn2", def.traj_val_turn2)?,
        traj_val_weight2: get_f32(d, "traj_val_weight2", def.traj_val_weight2)?,
        verify_t_thresh: get_f32(d, "verify_t_thresh", def.verify_t_thresh)?,
        verify_stage3_worlds: get_usize(d, "verify_stage3_worlds", def.verify_stage3_worlds)?,
        verify_stage3_t_thresh: get_f32(
            d,
            "verify_stage3_t_thresh",
            def.verify_stage3_t_thresh,
        )?,
        turn_skip_p1_thresh: get_f32(d, "turn_skip_p1_thresh", def.turn_skip_p1_thresh)?,
        terminal_anchor_mode,
        use_public_info_v2: get_bool(d, "use_public_info_v2", def.use_public_info_v2)?,
        soft_term_anchor_turns: get_u16(
            d,
            "soft_term_anchor_turns",
            def.soft_term_anchor_turns,
        )?,
        dynamic_score_center: get_bool(d, "dynamic_score_center", def.dynamic_score_center)?,
        score_center_scale: get_f32(d, "score_center_scale", def.score_center_scale)?,
        legacy_nonterm_score_center_zero: get_bool(
            d,
            "legacy_nonterm_score_center_zero",
            def.legacy_nonterm_score_center_zero,
        )?,
        top_two_racing: get_bool(d, "top_two_racing", def.top_two_racing)?,
        race_batch_worlds: get_u16(d, "race_batch_worlds", def.race_batch_worlds)?,
        race_t_stop: get_f32(d, "race_t_stop", def.race_t_stop)?,
        race_max_worlds: get_u16(d, "race_max_worlds", def.race_max_worlds)?,
        opp_pikl_eta: get_f32(d, "opp_pikl_eta", def.opp_pikl_eta)?,
        force_expand_all_upgrades: get_bool(
            d,
            "force_expand_all_upgrades",
            def.force_expand_all_upgrades,
        )?,
        upgrade_prior_weight: get_f32(d, "upgrade_prior_weight", def.upgrade_prior_weight)?,
        v5_aux_root_gating: get_bool(d, "v5_aux_root_gating", def.v5_aux_root_gating)?,
        v5_root_probe_worlds: get_usize(d, "v5_root_probe_worlds", def.v5_root_probe_worlds)?,
        v5_endgame_rem_turns_thresh: get_f32(
            d,
            "v5_endgame_rem_turns_thresh",
            def.v5_endgame_rem_turns_thresh,
        )?,
        v5_endgame_rem_breaks_thresh: get_f32(
            d,
            "v5_endgame_rem_breaks_thresh",
            def.v5_endgame_rem_breaks_thresh,
        )?,
        v5_proj_race_thresh: get_f32(d, "v5_proj_race_thresh", def.v5_proj_race_thresh)?,
        v5_break_align_thresh: get_i32(d, "v5_break_align_thresh", def.v5_break_align_thresh)?,
        v5_break_align_max_extra_steps: get_u16(
            d,
            "v5_break_align_max_extra_steps",
            def.v5_break_align_max_extra_steps,
        )?,
        v5_exact_post_crossing: get_bool(
            d,
            "v5_exact_post_crossing",
            def.v5_exact_post_crossing,
        )?,
        v5_post_crossing_worlds: get_usize(
            d,
            "v5_post_crossing_worlds",
            def.v5_post_crossing_worlds,
        )?,
        v5_post_crossing_max_cands: get_usize(
            d,
            "v5_post_crossing_max_cands",
            def.v5_post_crossing_max_cands,
        )?,
        v5_post_crossing_macro_sub: get_usize(
            d,
            "v5_post_crossing_macro_sub",
            def.v5_post_crossing_macro_sub,
        )?,
        v5_post_crossing_opp_replies: get_usize(
            d,
            "v5_post_crossing_opp_replies",
            def.v5_post_crossing_opp_replies,
        )?,
        v5_build_top2_strat: get_bool(d, "v5_build_top2_strat", def.v5_build_top2_strat)?,
        v5_build_exact_dedup: get_bool(d, "v5_build_exact_dedup", def.v5_build_exact_dedup)?,
        v5_adaptive_windows: get_bool(d, "v5_adaptive_windows", def.v5_adaptive_windows)?,
        v5_opening_worlds: get_usize(d, "v5_opening_worlds", def.v5_opening_worlds)?,
        v5_opening_max_cands: get_usize(d, "v5_opening_max_cands", def.v5_opening_max_cands)?,
        v5_opening_horizon_turns: get_i32(
            d,
            "v5_opening_horizon_turns",
            def.v5_opening_horizon_turns,
        )?,
        v5_first_upgrade_expand_all: get_bool(
            d,
            "v5_first_upgrade_expand_all",
            def.v5_first_upgrade_expand_all,
        )?,
        v5_pre_break_thresh: get_i32(d, "v5_pre_break_thresh", def.v5_pre_break_thresh)?,
        v5_pre_break_worlds: get_usize(d, "v5_pre_break_worlds", def.v5_pre_break_worlds)?,
        v5_pre_break_opp_replies: get_usize(
            d,
            "v5_pre_break_opp_replies",
            def.v5_pre_break_opp_replies,
        )?,
        v5_precross_worlds: get_usize(d, "v5_precross_worlds", def.v5_precross_worlds)?,
        v5_precross_verify_worlds: get_usize(
            d,
            "v5_precross_verify_worlds",
            def.v5_precross_verify_worlds,
        )?,
        v5_precross_opp_replies: get_usize(
            d,
            "v5_precross_opp_replies",
            def.v5_precross_opp_replies,
        )?,
        v5_precross_me_next: get_usize(d, "v5_precross_me_next", def.v5_precross_me_next)?,
        v5_decided_v_thresh: get_f32(d, "v5_decided_v_thresh", def.v5_decided_v_thresh)?,
        v5_decided_worlds: get_usize(d, "v5_decided_worlds", def.v5_decided_worlds)?,
        v5_build_skip_p1_thresh: get_f32(
            d,
            "v5_build_skip_p1_thresh",
            def.v5_build_skip_p1_thresh,
        )?,
        time_budget_ms: get_u32(d, "time_budget_ms", def.time_budget_ms)?,
        use_learned_belief: get_bool(d, "use_learned_belief", def.use_learned_belief)?,
        belief_final_temp: get_f32(d, "belief_final_temp", def.belief_final_temp)?,
        belief_final_min_turn: get_i32(d, "belief_final_min_turn", def.belief_final_min_turn)?,
        belief_hand_beta: get_f32(d, "belief_hand_beta", def.belief_hand_beta)?,
        belief_hand_mode,
        s2_adaptive_worlds: get_bool(d, "s2_adaptive_worlds", def.s2_adaptive_worlds)?,
        s2_gap_lo: get_f32(d, "s2_gap_lo", def.s2_gap_lo)?,
        s2_gap_hi: get_f32(d, "s2_gap_hi", def.s2_gap_hi)?,
        s2_lo_mult: get_f32(d, "s2_lo_mult", def.s2_lo_mult)?,
        s2_hi_mult: get_f32(d, "s2_hi_mult", def.s2_hi_mult)?,
        opp_intent_beta: get_f32(d, "opp_intent_beta", def.opp_intent_beta)?,
        v6_setup_funnel: get_bool(d, "v6_setup_funnel", def.v6_setup_funnel)?,
        v6_setup_stage1_cands: get_usize(d, "v6_setup_stage1_cands", def.v6_setup_stage1_cands)?,
        v6_setup_stage1_worlds: get_usize(
            d,
            "v6_setup_stage1_worlds",
            def.v6_setup_stage1_worlds,
        )?,
        v6_setup_stage1_horizon: get_i32(
            d,
            "v6_setup_stage1_horizon",
            def.v6_setup_stage1_horizon,
        )?,
        v6_setup_stage2_cands: get_usize(d, "v6_setup_stage2_cands", def.v6_setup_stage2_cands)?,
        v6_setup_stage2_horizon: get_i32(
            d,
            "v6_setup_stage2_horizon",
            def.v6_setup_stage2_horizon,
        )?,
        v6_expand_all_action_draft: get_bool(
            d,
            "v6_expand_all_action_draft",
            def.v6_expand_all_action_draft,
        )?,
        v6_endgame_beam: get_bool(d, "v6_endgame_beam", def.v6_endgame_beam)?,
        v6_endgame_vp_trigger: get_i32(d, "v6_endgame_vp_trigger", def.v6_endgame_vp_trigger)?,
        v6_endgame_beam_depth: get_usize(d, "v6_endgame_beam_depth", def.v6_endgame_beam_depth)?,
        v6_endgame_beam_width: get_usize(d, "v6_endgame_beam_width", def.v6_endgame_beam_width)?,
        v6_endgame_worlds: get_usize(d, "v6_endgame_worlds", def.v6_endgame_worlds)?,
        v6_endgame_max_nodes: get_usize(d, "v6_endgame_max_nodes", def.v6_endgame_max_nodes)?,
        v6_cond_deepen: get_bool(d, "v6_cond_deepen", def.v6_cond_deepen)?,
        v6_cond_deepen_margin: get_f32(d, "v6_cond_deepen_margin", def.v6_cond_deepen_margin)?,
        v6_cond_deepen_t_thresh: get_f32(
            d,
            "v6_cond_deepen_t_thresh",
            def.v6_cond_deepen_t_thresh,
        )?,
        v6_cond_deepen_top_k: get_usize(d, "v6_cond_deepen_top_k", def.v6_cond_deepen_top_k)?,
        v6_cond_deepen_worlds: get_usize(d, "v6_cond_deepen_worlds", def.v6_cond_deepen_worlds)?,
        v6_cond_deepen_opp_sub_fork: get_bool(
            d,
            "v6_cond_deepen_opp_sub_fork",
            def.v6_cond_deepen_opp_sub_fork,
        )?,
        v6_cond_deepen_me_next: get_usize(
            d,
            "v6_cond_deepen_me_next",
            def.v6_cond_deepen_me_next,
        )?,
        v6_cond_deepen_me_sub_fork: get_bool(
            d,
            "v6_cond_deepen_me_sub_fork",
            def.v6_cond_deepen_me_sub_fork,
        )?,
        enc_v20,
        enc_v21,
        collect_history: get_bool(d, "collect_history", def.collect_history)? || enc_v21,
        rollout_skip_trivial_frames: get_bool(
            d,
            "rollout_skip_trivial_frames",
            def.rollout_skip_trivial_frames,
        )?,
        sub_horizon_turns: get_i32(d, "sub_horizon_turns", def.sub_horizon_turns)?,
        sub_num_worlds: get_usize(d, "sub_num_worlds", def.sub_num_worlds)?,
        sub_opp_reply_cands: get_i32(d, "sub_opp_reply_cands", def.sub_opp_reply_cands)?,
        endgame_opp_reply_cands: get_i32(
            d,
            "endgame_opp_reply_cands",
            def.endgame_opp_reply_cands,
        )?,
        sub_skip_p1_thresh: get_f32(d, "sub_skip_p1_thresh", def.sub_skip_p1_thresh)?,
        discard_skip_p1_thresh: get_f32(
            d,
            "discard_skip_p1_thresh",
            def.discard_skip_p1_thresh,
        )?,
        cand_min_ratio: get_f32(d, "cand_min_ratio", def.cand_min_ratio)?,
        cand_cum_prob: get_f32(d, "cand_cum_prob", def.cand_cum_prob)?,
        screen_horizon_turns: get_i32(d, "screen_horizon_turns", def.screen_horizon_turns)?,
        screen_worlds: get_usize(d, "screen_worlds", def.screen_worlds)?,
        screen_top_k: get_usize(d, "screen_top_k", def.screen_top_k)?,
        screen_t_stop: get_f32(d, "screen_t_stop", def.screen_t_stop)?,
        race_eps: get_f32(d, "race_eps", def.race_eps)?,
        macro_pac_t_stop: get_f32(d, "macro_pac_t_stop", def.macro_pac_t_stop)?,
        macro_pac_min_worlds: get_usize(d, "macro_pac_min_worlds", def.macro_pac_min_worlds)?,
        macro_pac_batch_worlds: get_usize(
            d,
            "macro_pac_batch_worlds",
            def.macro_pac_batch_worlds,
        )?,
        macro_low_roi_worlds: get_usize(d, "macro_low_roi_worlds", def.macro_low_roi_worlds)?,
        macro_late_boost_min_turn: get_i32(
            d,
            "macro_late_boost_min_turn",
            def.macro_late_boost_min_turn,
        )?,
        macro_late_boost_worlds: get_usize(
            d,
            "macro_late_boost_worlds",
            def.macro_late_boost_worlds,
        )?,
        macro_selective_3ply_me_cands: get_usize(
            d,
            "macro_selective_3ply_me_cands",
            def.macro_selective_3ply_me_cands,
        )?,
        macro_selective_3ply_min_turn: get_i32(
            d,
            "macro_selective_3ply_min_turn",
            def.macro_selective_3ply_min_turn,
        )?,
        macro_selective_3ply_z: get_f32(
            d,
            "macro_selective_3ply_z",
            def.macro_selective_3ply_z,
        )?,
        macro_selective_3ply_worlds: get_usize(
            d,
            "macro_selective_3ply_worlds",
            def.macro_selective_3ply_worlds,
        )?,
        semantic_sub_strat: get_bool(d, "semantic_sub_strat", def.semantic_sub_strat)?,
    })
}

fn parse_v8_agent_spec(d: &Bound<'_, PyDict>) -> PyResult<V8AgentSpec> {
    let kind = get_string(d, "kind", "v8")?;
    match kind.to_ascii_lowercase().as_str() {
        "v8" | "gumbel_is_mcts" => Ok(V8AgentSpec::V8(parse_v8_config(d)?)),
        "macro" | "macro_search" => Ok(V8AgentSpec::Macro(parse_macro_config(d)?)),
        "greedy" => {
            let enc_v21 = get_bool(d, "enc_v21", false)?;
            let enc_v20 = get_bool(d, "enc_v20", false)?;
            let v18_housing = get_bool(d, "v18_housing", true)? || enc_v20 || enc_v21;
            let collect_history = get_bool(d, "collect_history", false)?;
            let max_seats = get_usize(d, "max_seats", N_PLAYERS)?;
            if max_seats != N_PLAYERS {
                return Err(PyValueError::new_err(format!(
                    "2P Greedy spec requires max_seats={N_PLAYERS} (got {max_seats})"
                )));
            }
            Ok(V8AgentSpec::Greedy {
                enc_v20,
                enc_v21,
                collect_history,
                v18_housing,
                max_seats,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown V8AgentSpec kind='{other}' (expected 'v8'|'macro'|'greedy')"
        ))),
    }
}

fn parse_macro_agent_spec(d: &Bound<'_, PyDict>) -> PyResult<UnifiedAgentSpec> {
    let kind = get_string(d, "kind", "macro")?;
    match kind.to_ascii_lowercase().as_str() {
        "macro" | "macro_search" => Ok(UnifiedAgentSpec::Macro(parse_macro_config(d)?)),
        "greedy" => {
            let enc_v21 = get_bool(d, "enc_v21", false)?;
            let enc_v20 = get_bool(d, "enc_v20", false)? && !enc_v21;
            let v18_housing = get_bool(d, "v18_housing", true)? || enc_v20 || enc_v21;
            let collect_history = get_bool(d, "collect_history", false)? || enc_v21;
            let max_seats = get_usize(d, "max_seats", N_PLAYERS)?;
            if max_seats != N_PLAYERS {
                return Err(PyValueError::new_err(format!(
                    "2P Greedy spec requires max_seats={N_PLAYERS} (got {max_seats})"
                )));
            }
            Ok(UnifiedAgentSpec::Greedy {
                v18_housing,
                max_seats,
                enc_v20,
                enc_v21,
                collect_history,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "MacroPcrRunner expects spec kind='macro' or 'greedy' (got '{other}')"
        ))),
    }
}

// ============================================================================
// Batch & Result Converters
// ============================================================================

fn v8_batch_to_pydict<'py>(py: Python<'py>, batch: V8EncodedBatch) -> PyResult<Bound<'py, PyDict>> {
    if let Some(v21) = batch.v21_slabs {
        let b = v21.batch_size;
        let pk = v21.pack_len;
        let m = v21.total_options;
        let d = PyDict::new(py);
        d.set_item("encoder_version", V21_VERSION)?;
        d.set_item("enc_v21", true)?;
        d.set_item("batch_size", b)?;
        d.set_item("pack_len", pk)?;
        d.set_item("total_options", m)?;
        d.set_item("privileged", v21.privileged)?;
        d.set_item("kind", batch.kind.as_str())?;

        let fp16_u16 = PyArray1::from_vec(py, v21.fp16_slab).reshape([b, fp16_state_stride(pk)])?;
        d.set_item("fp16_slab", fp16_u16.as_any().call_method1("view", ("float16",))?)?;

        let int_d = PyDict::new(py);
        int_d.set_item(
            "u8_slab",
            PyArray1::from_vec(py, v21.int_u8_slab).reshape([b, int_u8_stride(pk)])?,
        )?;
        int_d.set_item(
            "i16_slab",
            PyArray1::from_vec(py, v21.int_i16_slab).reshape([b, int_i16_stride(pk)])?,
        )?;
        d.set_item("int_slab", int_d)?;

        if batch.kind.needs_options() {
            let opt_d = PyDict::new(py);
            let opt_fp16_u16 = PyArray1::from_vec(py, v21.opt_fp16).reshape([m, OPT_NUMBERS_V21])?;
            opt_d.set_item(
                "fp16",
                opt_fp16_u16.as_any().call_method1("view", ("float16",))?,
            )?;
            opt_d.set_item(
                "i16_slab",
                PyArray1::from_vec(py, v21.opt_i16_slab).reshape([m, OPT_I16_STRIDE])?,
            )?;
            opt_d.set_item(
                "u8_slab",
                PyArray1::from_vec(py, v21.opt_u8_slab).reshape([m, OPT_U8_STRIDE])?,
            )?;
            opt_d.set_item("counts", PyArray1::from_vec(py, v21.opt_counts))?;
            opt_d.set_item("owner", PyArray1::from_vec(py, v21.opt_owner))?;
            d.set_item("opt_slab", opt_d)?;
        } else {
            d.set_item("opt_slab", py.None())?;
        }

        if v21.privileged {
            let priv_d = PyDict::new(py);
            priv_d.set_item(
                "priv_sets",
                PyArray1::from_vec(py, v21.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
            )?;
            let priv_fp16_u16 =
                PyArray1::from_vec(py, v21.priv_fp16_slab).reshape([b, PRIV_FP16_STRIDE])?;
            priv_d.set_item(
                "priv_fp16_slab",
                priv_fp16_u16.as_any().call_method1("view", ("float16",))?,
            )?;
            d.set_item("priv_slab", priv_d)?;
        } else {
            d.set_item("priv_slab", py.None())?;
        }
        if !batch.score_centers.is_empty() {
            d.set_item("score_center", PyArray1::from_vec(py, batch.score_centers))?;
        }
        return Ok(d);
    }

    let b = batch.batch_size;
    let m = batch.total_options;
    let pl = batch.pack_len;
    let cfg = batch.enc_cfg;
    let enc_v20 = batch.enc_v20;
    let n_sc = cfg.total_scalars();
    let se_stride = cfg.set_extra_stride_v20(enc_v20);
    let ms = cfg.max_seats;
    let cell_stride = cfg.cell_feature_stride_v20(enc_v20);
    let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);

    let d = PyDict::new(py);
    d.set_item("batch_size", b)?;
    d.set_item("total_options", m)?;
    d.set_item("pack_len", pl)?;
    d.set_item("enc_v20", enc_v20)?;
    d.set_item("kind", batch.kind.as_str())?;
    d.set_item(
        "scalars",
        PyArray1::from_vec(py, batch.scalars).reshape([b, n_sc])?,
    )?;
    d.set_item(
        "context",
        PyArray1::from_vec(py, batch.context).reshape([b, 2])?,
    )?;
    d.set_item(
        "packed_card_ids",
        PyArray1::from_vec(py, batch.packed_card_ids).reshape([b, pl])?,
    )?;
    d.set_item(
        "packed_set_extras",
        PyArray1::from_vec(py, batch.packed_set_extras).reshape([b, pl, se_stride])?,
    )?;
    d.set_item(
        "packed_slot_kind",
        PyArray1::from_vec(py, batch.packed_slot_kind).reshape([b, pl])?,
    )?;
    d.set_item(
        "maps_dyn",
        PyArray1::from_vec(py, batch.maps_dyn).reshape([b, ms, EV::N_CELLS, cell_stride])?,
    )?;
    d.set_item(
        "maps_bid",
        PyArray1::from_vec(py, batch.maps_bid).reshape([b, ms])?,
    )?;
    if enc_v20 {
        d.set_item(
            "v20_global",
            PyArray1::from_vec(py, batch.v20_global).reshape([b, EV::V20_GLOBAL_DIM])?,
        )?;
    }
    if !batch.pub_history.is_empty() {
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, batch.pub_history).reshape([b, PUB_HISTORY_DIM])?,
        )?;
    }
    if batch.kind.needs_privileged() {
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
    }
    if batch.kind.needs_options() {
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
        d.set_item(
            "option_cell_ids",
            PyArray1::from_vec(py, batch.option_cell_ids).reshape([m, EV::MAX_OPTION_CELLS])?,
        )?;
        d.set_item(
            "option_packed_slots",
            PyArray1::from_vec(py, batch.option_packed_slots).reshape([m, 5])?,
        )?;
        d.set_item(
            "option_build_cat",
            PyArray1::from_vec(py, batch.option_build_cat),
        )?;
        d.set_item("counts", PyArray1::from_vec(py, batch.counts))?;
        d.set_item("owner", PyArray1::from_vec(py, batch.owner))?;
    }
    if !batch.score_centers.is_empty() {
        d.set_item("score_center", PyArray1::from_vec(py, batch.score_centers))?;
    }
    Ok(d)
}

fn unified_drain_to_pydict<'py>(
    py: Python<'py>,
    ub: UnifiedSearchDrainBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let b = ub.batch_size;
    let m = ub.total_options;
    let pl = ub.pack_len;
    let cfg = ub.enc_cfg;
    let enc_v20 = ub.enc_v20;
    let n_sc = cfg.total_scalars();
    let se_stride = cfg.set_extra_stride_v20(enc_v20);
    let ms = cfg.max_seats;
    let cell_stride = cfg.cell_feature_stride_v20(enc_v20);
    let opt_num_stride = cfg.option_numbers_stride_v20(enc_v20);

    let d = PyDict::new(py);
    d.set_item("batch_size", b)?;
    d.set_item("total_options", m)?;
    d.set_item("total_cands", ub.total_cands)?;
    d.set_item("pack_len", pl)?;
    d.set_item("enc_v20", enc_v20)?;
    d.set_item("enc_v21", ub.enc_v21)?;

    if let Some(v21) = ub.v21_slabs {
        let pk = v21.pack_len;
        let i16_stride = int_i16_stride(pk);
        let mut ctx_vec = Vec::with_capacity(b * 2);
        for i in 0..b {
            ctx_vec.push(v21.int_i16_slab[i * i16_stride]);
            ctx_vec.push(v21.int_i16_slab[i * i16_stride + 1]);
        }
        d.set_item("encoder_version", V21_VERSION)?;
        d.set_item("context", PyArray1::from_vec(py, ctx_vec).reshape([b, 2])?)?;
        let fp16_u16 = PyArray1::from_vec(py, v21.fp16_slab).reshape([b, fp16_state_stride(pk)])?;
        d.set_item("fp16_slab", fp16_u16.as_any().call_method1("view", ("float16",))?)?;
        d.set_item(
            "int_u8_slab",
            PyArray1::from_vec(py, v21.int_u8_slab).reshape([b, int_u8_stride(pk)])?,
        )?;
        d.set_item(
            "int_i16_slab",
            PyArray1::from_vec(py, v21.int_i16_slab).reshape([b, i16_stride])?,
        )?;
        let opt_fp16_u16 = PyArray1::from_vec(py, v21.opt_fp16).reshape([m, OPT_NUMBERS_V21])?;
        d.set_item("opt_fp16", opt_fp16_u16.as_any().call_method1("view", ("float16",))?)?;
        d.set_item(
            "opt_i16_slab",
            PyArray1::from_vec(py, v21.opt_i16_slab).reshape([m, OPT_I16_STRIDE])?,
        )?;
        d.set_item(
            "opt_u8_slab",
            PyArray1::from_vec(py, v21.opt_u8_slab).reshape([m, OPT_U8_STRIDE])?,
        )?;
        d.set_item("counts", PyArray1::from_vec(py, v21.opt_counts))?;
        d.set_item("owner", PyArray1::from_vec(py, v21.opt_owner))?;
        // Segregated privileged slabs (`priv_*` prefix ONLY!)
        d.set_item(
            "priv_sets",
            PyArray1::from_vec(py, v21.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
        )?;
        let priv_fp16_u16 =
            PyArray1::from_vec(py, v21.priv_fp16_slab).reshape([b, PRIV_FP16_STRIDE])?;
        d.set_item(
            "priv_fp16_slab",
            priv_fp16_u16.as_any().call_method1("view", ("float16",))?,
        )?;
    } else {
        // Public observation tensors (0-bit private info!)
        d.set_item(
            "scalars",
            PyArray1::from_vec(py, ub.scalars).reshape([b, n_sc])?,
        )?;
        d.set_item(
            "context",
            PyArray1::from_vec(py, ub.context).reshape([b, 2])?,
        )?;
        d.set_item(
            "packed_card_ids",
            PyArray1::from_vec(py, ub.packed_card_ids).reshape([b, pl])?,
        )?;
        d.set_item(
            "packed_set_extras",
            PyArray1::from_vec(py, ub.packed_set_extras).reshape([b, pl, se_stride])?,
        )?;
        d.set_item(
            "packed_slot_kind",
            PyArray1::from_vec(py, ub.packed_slot_kind).reshape([b, pl])?,
        )?;
        d.set_item(
            "maps_dyn",
            PyArray1::from_vec(py, ub.maps_dyn).reshape([b, ms, EV::N_CELLS, cell_stride])?,
        )?;
        d.set_item(
            "maps_bid",
            PyArray1::from_vec(py, ub.maps_bid).reshape([b, ms])?,
        )?;
        if enc_v20 {
            d.set_item(
                "v20_global",
                PyArray1::from_vec(py, ub.v20_global).reshape([b, EV::V20_GLOBAL_DIM])?,
            )?;
        } else {
            d.set_item(
                "v20_global",
                PyArray1::from_vec(py, Vec::<f32>::new()).reshape([b, 0])?,
            )?;
        }
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, ub.pub_history).reshape([b, PUB_HISTORY_DIM])?,
        )?;

        // Segregated privileged tensors (for V_search / privileged critic training ONLY!)
        d.set_item(
            "priv_sets",
            PyArray1::from_vec(py, ub.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
        )?;
        d.set_item(
            "priv_positions",
            PyArray1::from_vec(py, ub.priv_positions).reshape([b, EV::PRIV_SLOTS, 1])?,
        )?;
        d.set_item(
            "priv_scalars",
            PyArray1::from_vec(py, ub.priv_scalars).reshape([b, EV::PRIV_SCALARS])?,
        )?;

        // Ragged options `[M]`
        d.set_item(
            "option_words",
            PyArray1::from_vec(py, ub.option_words).reshape([m, 3])?,
        )?;
        d.set_item(
            "option_cards",
            PyArray1::from_vec(py, ub.option_cards).reshape([m, 5])?,
        )?;
        d.set_item(
            "option_numbers",
            PyArray1::from_vec(py, ub.option_numbers).reshape([m, opt_num_stride])?,
        )?;
        d.set_item(
            "option_cell_ids",
            PyArray1::from_vec(py, ub.option_cell_ids).reshape([m, EV::MAX_OPTION_CELLS])?,
        )?;
        d.set_item(
            "option_packed_slots",
            PyArray1::from_vec(py, ub.option_packed_slots).reshape([m, 5])?,
        )?;
        d.set_item("option_build_cat", PyArray1::from_vec(py, ub.option_build_cat))?;
        d.set_item("counts", PyArray1::from_vec(py, ub.counts))?;
        d.set_item("owner", PyArray1::from_vec(py, ub.owner))?;
    }

    // Completed-Q & search policy targets
    d.set_item("pi_prior", PyArray1::from_vec(py, ub.pi_prior))?;
    d.set_item("pi_imp", PyArray1::from_vec(py, ub.pi_imp))?;
    d.set_item("cand_q", PyArray1::from_vec(py, ub.cand_q))?;
    d.set_item("cand_se_crn", PyArray1::from_vec(py, ub.cand_se_crn))?;
    d.set_item("cand_mask", PyArray1::from_vec(py, ub.cand_mask))?;
    d.set_item("cand_indices", PyArray1::from_vec(py, ub.cand_indices))?;
    d.set_item("cand_counts", PyArray1::from_vec(py, ub.cand_counts))?;

    // Per-sample metadata & realized search-play outcomes
    d.set_item("q_root", PyArray1::from_vec(py, ub.q_root))?;
    d.set_item("chosen_idx", PyArray1::from_vec(py, ub.chosen_idx))?;
    d.set_item("greedy_idx", PyArray1::from_vec(py, ub.greedy_idx))?;
    d.set_item("was_searched", PyArray1::from_vec(py, ub.was_searched))?;
    d.set_item("was_override", PyArray1::from_vec(py, ub.was_override))?;
    d.set_item("was_full_pcr", PyArray1::from_vec(py, ub.was_full_pcr))?;
    d.set_item("frame_kind", PyArray1::from_vec(py, ub.frame_kind))?;
    d.set_item("turn_pp", PyArray1::from_vec(py, ub.turn_pp))?;
    d.set_item("turn_idx", PyArray1::from_vec(py, ub.turn_idx))?;
    d.set_item("seat", PyArray1::from_vec(py, ub.seat))?;
    d.set_item("map_id", PyArray1::from_vec(py, ub.map_id))?;
    d.set_item("model_id", PyArray1::from_vec(py, ub.model_id))?;
    d.set_item("game_id", PyArray1::from_vec(py, ub.game_id))?;
    d.set_item("deal_seed", PyArray1::from_vec(py, ub.deal_seed))?;
    d.set_item("z_win_search", PyArray1::from_vec(py, ub.z_win_search))?;
    d.set_item("z_mgn_search", PyArray1::from_vec(py, ub.z_mgn_search))?;
    d.set_item(
        "inc_aux_12",
        PyArray1::from_vec(py, ub.inc_aux_12).reshape([b, 12])?,
    )?;
    d.set_item("inc_aux_valid", PyArray1::from_vec(py, ub.inc_aux_valid))?;
    Ok(d)
}

fn game_results_to_pylist<'py>(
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

fn v8_side_tel_to_pydict<'py>(
    py: Python<'py>,
    s: &V8SideTelemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("decisions", s.decisions)?;
    d.set_item("searches", s.searches)?;
    d.set_item("overrides", s.overrides)?;
    d.set_item("root_pol_states", s.root_pol_states)?;
    d.set_item("joint_leaf_states", s.joint_leaf_states)?;
    d.set_item("rollout_pol_states", s.rollout_pol_states)?;
    d.set_item("rollout_val_states", s.rollout_val_states)?;
    d.set_item("terminal_leaves", s.terminal_leaves)?;
    d.set_item("total_leaves", s.total_leaves)?;
    d.set_item("subtree_reuses", s.subtree_reuses)?;
    d.set_item("reused_visits", s.reused_visits)?;
    d.set_item("timed_out_decisions", s.timed_out_decisions)?;
    d.set_item("pac_early_stops", s.pac_early_stops)?;
    d.set_item("full_pcr_searches", s.full_pcr_searches)?;
    d.set_item("fast_pcr_searches", s.fast_pcr_searches)?;
    Ok(d)
}

fn v8_telemetry_to_pydict<'py>(
    py: Python<'py>,
    t: &V8Telemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("side_a", v8_side_tel_to_pydict(py, &t.side_a)?)?;
    d.set_item("side_b", v8_side_tel_to_pydict(py, &t.side_b)?)?;
    Ok(d)
}

fn v8_search_result_to_pydict<'py>(
    py: Python<'py>,
    r: V8SearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("chosen_idx", r.chosen_idx)?;
    d.set_item("greedy_idx", r.greedy_idx)?;
    d.set_item("searched", r.searched)?;
    d.set_item("pi_prior", PyArray1::from_vec(py, r.pi_prior))?;
    d.set_item("pi_imp", PyArray1::from_vec(py, r.pi_imp))?;
    d.set_item("cand_q", PyArray1::from_vec(py, r.cand_q))?;
    d.set_item("cand_se_crn", PyArray1::from_vec(py, r.cand_se_crn))?;
    d.set_item("cand_mask", PyArray1::from_vec(py, r.cand_mask))?;
    d.set_item("q_root", r.q_root)?;
    d.set_item("root_pol_states", r.root_pol_states)?;
    d.set_item("joint_leaf_states", r.joint_leaf_states)?;
    d.set_item("rollout_pol_states", r.rollout_pol_states)?;
    d.set_item("rollout_val_states", r.rollout_val_states)?;
    d.set_item("terminal_leaves", r.terminal_leaves)?;
    d.set_item("total_leaves", r.total_leaves)?;
    d.set_item("subtree_reused", r.subtree_reused)?;
    d.set_item("reused_visits", r.reused_visits)?;
    d.set_item("timed_out", r.timed_out)?;
    d.set_item("pac_early_stopped", r.pac_early_stopped)?;
    Ok(d)
}

fn macro_side_tel_to_pydict<'py>(
    py: Python<'py>,
    s: &MacroSideTelemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("decisions", s.decisions)?;
    d.set_item("searches", s.searches)?;
    d.set_item("verified", s.verified)?;
    d.set_item("overrides", s.overrides)?;
    d.set_item("terminal_leaves", s.terminal_leaves)?;
    d.set_item("total_leaves", s.total_leaves)?;
    d.set_item("rollout_steps", s.rollout_steps)?;
    d.set_item("v6_setup_funnels", s.v6_setup_funnels)?;
    d.set_item(
        "v6_action_draft_full_expansions",
        s.v6_action_draft_full_expansions,
    )?;
    d.set_item("v6_endgame_beam_decisions", s.v6_endgame_beam_decisions)?;
    d.set_item("v6_cond_deepen_triggers", s.v6_cond_deepen_triggers)?;
    d.set_item("macro_pac_early_stops", s.macro_pac_early_stops)?;
    d.set_item(
        "macro_selective_3ply_triggers",
        s.macro_selective_3ply_triggers,
    )?;
    d.set_item("timed_out_decisions", s.timed_out_decisions)?;
    Ok(d)
}

fn macro_batch_kind_str(kind: MacroBatchKind) -> &'static str {
    match kind {
        MacroBatchKind::PolicyOnly => "policy",
        MacroBatchKind::ValueOnly => "value",
        MacroBatchKind::PolicyAndValue => "policy_value",
        MacroBatchKind::RootBelief => "root_belief",
    }
}

// ============================================================================
// 1. GumbelIsMctsRunner (V8H2HRunner — Axis A/B/C H2H & Regime A1 PCR)
// ============================================================================

#[pyclass(name = "GumbelIsMctsRunner")]
pub struct PyGumbelIsMctsRunner {
    inner: RustV8H2HRunner,
    last_side_counts: (usize, usize),
}

#[pymethods]
impl PyGumbelIsMctsRunner {
    #[new]
    #[pyo3(signature = (
        games,
        spec_a,
        spec_b,
        det_base_seed=20261225,
        num_threads=8,
        max_batch_size=2048,
        use_py_rng=false,
        map_pool=None,
        b_map_pool=None,
        record_unified=false,
        unified_seat_mask=3,
        unified_max_samples=65536,
        unified_beta_imp=18.0,
        unified_se_floor=0.025,
        pcr_enabled=false,
        pcr_p_full_opening=1.0,
        pcr_p_full_mid=0.30,
        pcr_fast_spec=None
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
        record_unified: bool,
        unified_seat_mask: u8,
        unified_max_samples: usize,
        unified_beta_imp: f32,
        unified_se_floor: f32,
        pcr_enabled: bool,
        pcr_p_full_opening: f32,
        pcr_p_full_mid: f32,
        pcr_fast_spec: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        for &(_, seat_a) in &games {
            if seat_a >= N_PLAYERS as u8 {
                return Err(PyValueError::new_err(format!(
                    "seat_a={seat_a} out of range for 2P"
                )));
            }
        }
        let parsed_maps = crate::parse_map_pool(map_pool)?;
        let parsed_b_maps = match b_map_pool {
            Some(bm) if !bm.is_empty() => crate::parse_map_pool(Some(bm))?,
            _ => Vec::new(),
        };
        let sa = parse_v8_agent_spec(spec_a)?;
        let sb = parse_v8_agent_spec(spec_b)?;
        let pcr_fast_v8_cfg = match pcr_fast_spec {
            Some(fd) => Some(parse_v8_config(fd)?),
            None => None,
        };
        let export_cfg = V8ExportConfig {
            record_unified,
            unified_seat_mask,
            unified_max_samples,
            unified_beta_imp,
            unified_se_floor,
            pcr_enabled,
            pcr_p_full_opening,
            pcr_p_full_mid,
            pcr_fast_v8_cfg,
        };
        let gd = game_data();
        let inner = py.detach(|| {
            RustV8H2HRunner::new(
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
        Ok(Self {
            inner,
            last_side_counts: (0, 0),
        })
    }

    fn set_merge_same_model(&mut self, enable: bool) {
        self.inner.set_merge_same_model(enable);
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn last_batch_side_counts(&self) -> (usize, usize) {
        self.last_side_counts
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        let gd = game_data();
        let res = py.detach(|| self.inner.next_batch(gd));
        match res {
            None => Ok(None),
            Some(batch) => {
                let mid = batch.model_id;
                let kstr = batch.kind.as_str();
                self.last_side_counts = batch.side_counts;
                let d = v8_batch_to_pydict(py, batch)?;
                Ok(Some((mid, kstr, d)))
            }
        }
    }

    #[pyo3(signature = (logits=None, values=None, aq=None))]
    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: Option<PyReadonlyArray1<'_, f32>>,
        values: Option<PyReadonlyArray1<'_, f32>>,
        aq: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let l_slice: &[f32] = match &logits {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let v_slice: &[f32] = match &values {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let aq_slice: Option<&[f32]> = match &aq {
            Some(a) => Some(a.as_slice()?),
            None => None,
        };
        let gd = game_data();
        py.detach(|| self.inner.submit_evals(l_slice, v_slice, aq_slice, gd))
            .map_err(PyRuntimeError::new_err)
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let gd = game_data();
        let raw = py.detach(|| self.inner.results(gd));
        game_results_to_pylist(py, raw)
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.telemetry();
        v8_telemetry_to_pydict(py, &t)
    }

    fn unified_sample_count(&self) -> usize {
        self.inner.unified_sample_count()
    }

    #[pyo3(signature = (max_samples=None))]
    fn drain_unified_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_samples: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let ub = py.detach(|| self.inner.drain_unified_batch(max_samples, gd));
        unified_drain_to_pydict(py, ub)
    }
}

// ============================================================================
// 2. SingleV8Runner (Online Interactive Search with CB-4 Subtree Reuse)
// ============================================================================

#[pyclass(name = "SingleV8Runner")]
pub struct PySingleV8Runner {
    inner: RustSingleV8Runner,
}

#[pymethods]
impl PySingleV8Runner {
    #[new]
    #[pyo3(signature = (spec, det_seed=20261225, num_threads=4, max_batch_size=512))]
    fn new(
        spec: &Bound<'_, PyDict>,
        det_seed: u64,
        num_threads: usize,
        max_batch_size: usize,
    ) -> PyResult<Self> {
        let cfg = parse_v8_config(spec)?;
        Ok(Self {
            inner: RustSingleV8Runner::new(cfg, det_seed, num_threads, max_batch_size),
        })
    }

    fn clear_reuse_cache(&mut self) {
        self.inner.clear_reuse_cache();
    }

    fn can_reuse_for(&self, env: &ParityEnv) -> bool {
        let gd = game_data();
        let actor = engine::to_move(&env.state);
        let opts = engine::legal_options(&env.state, gd);
        self.inner.can_reuse_for(&env.state, actor, &opts)
    }

    fn start_move(&mut self, py: Python<'_>, env: &ParityEnv) -> PyResult<()> {
        let gd = game_data();
        let state = env.state.clone();
        let actor = engine::to_move(&state);
        let know = env.knowledge[actor as usize].clone();
        let hist = env.history.clone();
        py.detach(|| {
            let opts = engine::legal_options(&state, gd);
            self.inner
                .start_move(&state, opts, Some(&know), hist, gd);
        });
        Ok(())
    }

    fn set_elapsed_ms_override(&mut self, ms: Option<u32>) {
        self.inner.set_elapsed_ms_override(ms);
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
            Some(batch) => {
                let kstr = batch.kind.as_str();
                let d = v8_batch_to_pydict(py, batch)?;
                Ok(Some((kstr, d)))
            }
        }
    }

    #[pyo3(signature = (logits=None, values=None, aq=None))]
    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: Option<PyReadonlyArray1<'_, f32>>,
        values: Option<PyReadonlyArray1<'_, f32>>,
        aq: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let l_slice: &[f32] = match &logits {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let v_slice: &[f32] = match &values {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let aq_slice: Option<&[f32]> = match &aq {
            Some(a) => Some(a.as_slice()?),
            None => None,
        };
        let gd = game_data();
        py.detach(|| self.inner.submit_evals(l_slice, v_slice, aq_slice, gd))
            .map_err(PyRuntimeError::new_err)
    }

    fn take_result<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.take_result() {
            None => Ok(None),
            Some(r) => Ok(Some(v8_search_result_to_pydict(py, r)?)),
        }
    }
}

// ============================================================================
// 3. MacroPcrRunner (Regime A0 MacroH2HRunner + UnifiedSearchSample Drain)
// ============================================================================

#[pyclass(name = "MacroPcrRunner")]
pub struct PyMacroPcrRunner {
    inner: RustMacroH2HRunner,
}

#[pymethods]
impl PyMacroPcrRunner {
    #[new]
    #[pyo3(signature = (
        games,
        spec_a,
        spec_b,
        det_base_seed=20261225,
        num_threads=8,
        max_batch_size=2048,
        use_py_rng=false,
        map_pool=None,
        b_map_pool=None,
        record_unified=false,
        unified_seat_mask=3,
        unified_max_samples=65536,
        unified_beta_imp=18.0,
        unified_se_floor=0.025,
        pcr_enabled=false,
        pcr_p_full_opening=1.0,
        pcr_p_full_mid=0.30,
        pcr_fast_spec=None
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
        record_unified: bool,
        unified_seat_mask: u8,
        unified_max_samples: usize,
        unified_beta_imp: f32,
        unified_se_floor: f32,
        pcr_enabled: bool,
        pcr_p_full_opening: f32,
        pcr_p_full_mid: f32,
        pcr_fast_spec: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        for &(_, seat_a) in &games {
            if seat_a >= N_PLAYERS as u8 {
                return Err(PyValueError::new_err(format!(
                    "seat_a={seat_a} out of range for 2P"
                )));
            }
        }
        let parsed_maps = crate::parse_map_pool(map_pool)?;
        let parsed_b_maps = match b_map_pool {
            Some(bm) if !bm.is_empty() => crate::parse_map_pool(Some(bm))?,
            _ => Vec::new(),
        };
        let sa = parse_macro_agent_spec(spec_a)?;
        let sb = parse_macro_agent_spec(spec_b)?;
        let pcr_fast_cfg = match pcr_fast_spec {
            Some(fd) => Some(parse_macro_config(fd)?),
            None => None,
        };
        let pcr_cfg = MacroPcrExportConfig {
            record_unified,
            unified_seat_mask,
            unified_max_samples,
            unified_beta_imp,
            unified_se_floor,
            pcr_enabled,
            pcr_p_full_opening,
            pcr_p_full_mid,
            pcr_fast_cfg,
        };
        let gd = game_data();
        let inner = py.detach(|| {
            RustMacroH2HRunner::new_with_maps_export_and_pcr(
                &games,
                &parsed_maps,
                &parsed_b_maps,
                sa,
                sb,
                det_base_seed,
                num_threads,
                max_batch_size,
                use_py_rng,
                MacroExportConfig::default(),
                pcr_cfg,
                gd,
            )
        });
        Ok(Self { inner })
    }

    fn set_merge_same_model(&mut self, enable: bool) -> PyResult<()> {
        self.inner
            .set_merge_same_model(enable)
            .map_err(PyValueError::new_err)
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn last_batch_side_counts(&self) -> (usize, usize) {
        self.inner.last_batch_side_counts()
    }

    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(u8, &'static str, Bound<'py, PyDict>)>> {
        if let Some((mid, _, _)) = self.inner.peek_next_batch() {
            if self.inner.model_enc_v21(mid) {
                let gd = game_data();
                let res = py
                    .detach(|| self.inner.next_batch_v21(gd))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                return match res {
                    None => Ok(None),
                    Some((model_id, kind, slabs)) => {
                        let include_opts =
                            !matches!(kind, MacroBatchKind::ValueOnly | MacroBatchKind::RootBelief);
                        let d = crate::v21_bindings::v21_batch_to_pydict(py, slabs, include_opts)?;
                        if kind == MacroBatchKind::ValueOnly {
                            d.set_item(
                                "score_center",
                                PyArray1::from_slice(py, self.inner.last_value_score_centers()),
                            )?;
                        }
                        Ok(Some((model_id, macro_batch_kind_str(kind), d)))
                    }
                };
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

    #[pyo3(signature = (logits=None, values=None))]
    fn submit_evals(
        &mut self,
        py: Python<'_>,
        logits: Option<PyReadonlyArray1<'_, f32>>,
        values: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let l_slice: &[f32] = match &logits {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let v_slice: &[f32] = match &values {
            Some(a) => a.as_slice()?,
            None => &[],
        };
        let gd = game_data();
        py.detach(|| self.inner.submit_evals(l_slice, v_slice, gd));
        Ok(())
    }

    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let gd = game_data();
        let raw = py.detach(|| self.inner.results(gd));
        game_results_to_pylist(py, raw)
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.telemetry();
        let d = PyDict::new(py);
        d.set_item("side_a", macro_side_tel_to_pydict(py, &t.side_a)?)?;
        d.set_item("side_b", macro_side_tel_to_pydict(py, &t.side_b)?)?;
        Ok(d)
    }

    fn unified_sample_count(&self) -> usize {
        self.inner.unified_sample_count()
    }

    #[pyo3(signature = (max_samples=None))]
    fn drain_unified_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_samples: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let gd = game_data();
        let ub = py.detach(|| self.inner.drain_unified_batch(max_samples, gd));
        unified_drain_to_pydict(py, ub)
    }
}

// ============================================================================
// 4. Standalone Helpers (`CB-4` Epoch Inspection + Schema Contract)
// ============================================================================

/// Read the monotonic `hidden_reveal_epoch` (`CB-4`) directly from a `ParityEnv`.
#[pyfunction]
pub(crate) fn state_hidden_reveal_epoch(env: &ParityEnv) -> u64 {
    env.state.hidden_reveal_epoch
}

/// Return the canonical ordered list of keys emitted by `drain_unified_batch()`.
#[pyfunction]
pub(crate) fn unified_search_sample_schema() -> Vec<&'static str> {
    UNIFIED_SEARCH_SAMPLE_KEYS.to_vec()
}

/// Clone `ParityEnv` and scramble all hidden zones consistent with the current actor's
/// `PublicKnowledgeTracker` (`constrained_determinize_v2`) for white-box 0-bit leak audits.
#[pyfunction]
#[pyo3(signature = (env, det_seed=12345))]
pub(crate) fn clone_with_scrambled_private(env: &ParityEnv, det_seed: u64) -> ParityEnv {
    let actor = engine::to_move(&env.state);
    let mut rng = GameRng::fast(det_seed);
    let st = determinize::constrained_determinize_v2(
        &env.state,
        actor,
        &env.knowledge[actor as usize],
        &mut rng,
        game_data(),
    );
    ParityEnv {
        state: st,
        knowledge: env.knowledge.clone(),
        history: env.history.clone(),
    }
}

/// Clone `ParityEnv` and trigger a real hidden-card reveal engine event (`search_deck_misses`,
/// `deck_reshuffled`, `deck_popped`, or `reveal_all_hand`) to verify `CB-4` `hidden_reveal_epoch`
/// invalidation end-to-end in Python tests without mocking.
#[pyfunction]
pub(crate) fn probe_hidden_reveal_event(env: &ParityEnv, kind: &str) -> PyResult<ParityEnv> {
    let mut st = env.state.clone();
    let actor = engine::to_move(&st);
    match kind {
        "search_deck_misses" => {
            effects::search_deck(&mut st, actor, |_| false, false);
        }
        "deck_reshuffled" => {
            let drained: Vec<CardId> = std::mem::take(&mut st.deck);
            st.discard.extend(drained);
            let _ = effects::draw_from_deck(&mut st);
        }
        "deck_popped" => {
            let _ = effects::draw_from_deck(&mut st);
        }
        "reveal_all_hand" => {
            public_events::mark_hidden_reveal(&mut st);
        }
        "probing_venom_noop" => {
            st.probing_venom = true;
            public_events::mark_hidden_reveal(&mut st);
            st.probing_venom = false;
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown probe_hidden_reveal_event kind='{other}'"
            )));
        }
    }
    Ok(ParityEnv {
        state: st,
        knowledge: env.knowledge.clone(),
        history: env.history.clone(),
    })
}

/// Minimal module registration hook called once from `arknova_rs` in `lib.rs`.
pub(crate) fn register_v8_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = std::mem::size_of::<GumbelIsMcts>();
    m.add_class::<PyGumbelIsMctsRunner>()?;
    m.add_class::<PySingleV8Runner>()?;
    m.add_class::<PyMacroPcrRunner>()?;
    m.add_function(wrap_pyfunction!(state_hidden_reveal_epoch, m)?)?;
    m.add_function(wrap_pyfunction!(unified_search_sample_schema, m)?)?;
    m.add_function(wrap_pyfunction!(clone_with_scrambled_private, m)?)?;
    m.add_function(wrap_pyfunction!(probe_hidden_reveal_event, m)?)?;
    Ok(())
}
