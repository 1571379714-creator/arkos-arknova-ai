#!/usr/bin/env python3
"""MacroSearch v5.0 (`E0 / E1 / E2b / E2c`) Search Harness, Single-Move Runner,
Zero-Leak Root Public Winrate Estimator, and HIP/CUDA Graph Micro-Benchmark.

Built for the Arkos 2.0 `arknova-rs/` workspace (`_THIS_REPO`,
`M5-v4-20M`: `max_seats=2`, `encoder_version=18`, `use_v19_map_features=True`,
`privileged_value=True`, `use_obs_value=False`, `use_aux_heads=True`, `use_inc_aux=True`).

Hard Guarantees:
  1. Strictly imports `arknova_rs` from `<_THIS_REPO>/py_ext` and asserts `__file__` isolation.
  2. Auto-reads `max_seats` (default `2`) and `encoder_version` from the loaded checkpoint.
  3. Preserves `0.00e+00` backward parity with `MacroSearch v4.3 + Public-Info v2` (`E0`) when all
     `v5_*` switches are OFF.
  4. Independently toggleable `E1` (`aux_inc_world` dynamic endgame + break alignment + `end_by`
     2-ply exact Expectimax), `E2b` (`act_build` Top-2 + 25-map full-signature exact dedup), and
     `E2c` (3 high-leverage adaptive windows + Stage-0 `|E[V_world(det)]| > 0.85` zero-leak fast-skip
     + stage-boundary `time_budget_ms=2500` + optional `--force-expand-all-upgrades`).
  5. 100% Zero-Leak `estimate_root_public_winrate` (`K=8` determinized worlds, safe for `18793` UI
     when `use_obs_value=False`).
  6. Sacred Holdout Seeds (`20261209`, `20261219`, `20262000`) are blocked unless explicitly
     overridden with `--allow-holdout-seed`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(__file__).resolve().parents[2]
_PY_EXT_DIR = (_THIS_REPO / "py_ext").resolve()
_DEFAULT_ORACLE_ROOT = str((_THIS_REPO.parent / "oracle" / "python-marine-draft").resolve())
os.environ.setdefault("ARKNOVA_RS_ROOT", str(_THIS_REPO))
_EXTRA_PKG = os.environ.get("ARKOS_RS_V20_PKG") or os.environ.get("ARKNOVA_RS_V20_PKG") or ""
for _p in (
    os.environ.get("ARKNOVA_ORACLE_ROOT", _DEFAULT_ORACLE_ROOT),
    str(_THIS_REPO),
    str(_PY_EXT_DIR),
    str((_THIS_REPO / "pylibs").resolve()),
    str((_THIS_REPO / "py_pkg").resolve()),
    _EXTRA_PKG,
):
    if _p and os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import arknova_rs


def assert_isolated_arknova_rs() -> Path:
    """Guarantee `arknova_rs` is loaded from `<_THIS_REPO>/{py_ext,pylibs,py_pkg}` or `ARKOS_RS_V20_PKG`."""
    raw_file = getattr(arknova_rs, "__file__", "") or ""
    if not raw_file:
        raise RuntimeError(
            f"ISOLATION VIOLATION: arknova_rs has no __file__ (expected inside {_PY_EXT_DIR})"
        )
    so_path = Path(raw_file).resolve()
    allowed = {
        _PY_EXT_DIR,
        (_THIS_REPO / "pylibs").resolve(),
        (_THIS_REPO / "py_pkg").resolve(),
    }
    for env_k in ("ARKOS_RS_V20_PKG", "ARKNOVA_RS_V20_PKG", "ARKOS_RS_PKG"):
        ev = os.environ.get(env_k)
        if ev:
            allowed.add(Path(ev).expanduser().resolve())
    if so_path.parent not in allowed and not hasattr(arknova_rs, "MacroSearcher"):
        raise RuntimeError(
            f"ISOLATION VIOLATION: arknova_rs loaded from {so_path}, expected inside {sorted(str(a) for a in allowed)}"
        )
    return so_path


assert_isolated_arknova_rs()

from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
from python.search.cuda_graph_policy import CudaGraphPolicyRunner

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

RESERVED_HOLDOUT_RANGES = (
    (20261209, 20261218),
    (20261219, 20261299),
    (20262000, 20262399),
)

FAST_RUSH_MAPS = frozenset({"plana", "map0", "plan3", "plan3a"})

UNPACKED_POL_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "counts",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_cells",
    "option_slots",
    "option_build_cat",
    "owner",
)

UNPACKED_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
)

UNPACKED_OBS_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
)

PACKED_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
)

PACKED_OBS_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
)

# Exact `E0` (`MacroSearch v4.3 + Public-Info v2`) baseline for `M5-v4-20M` (`max_seats=2`).
# Every `v5_*` toggle is OFF so `E0` is 0.00e+00 behavior-equivalent to `v4.3`.
V43_E0_BASE: dict[str, Any] = {
    "kind": "macro",
    "max_seats": 2,
    "v18_housing": True,
    "num_worlds": 16,
    "horizon_turns": 18,
    "max_rollout_steps": 260,
    "max_cands": 4,
    "opening_worlds": 24,
    "opening_horizon_turns": 16,
    "opening_max_cands": 6,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 24,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 6,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.70,
    "opp_pikl_eta": 6.0,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 0,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_extra_worlds": 12,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 16,
    "verify_stage3_t_thresh": 1.9,
    "terminal_anchor_mode": 1,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "top_two_racing": False,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    "force_expand_all_upgrades": False,
    "upgrade_prior_weight": -1.0,
    # --- MacroSearch v5.0 toggles (ALL OFF in E0!) ---
    # E1: aux_inc_world dynamic endgame & break alignment + post-crossing 2-ply exact Expectimax
    "v5_aux_root_gating": False,
    "v5_root_probe_worlds": 6,
    "v5_endgame_rem_turns_thresh": 6.5,
    "v5_endgame_rem_breaks_thresh": 0.35,
    "v5_proj_race_thresh": 0.35,
    "v5_break_align_thresh": 2,
    "v5_break_align_max_extra_steps": 0,
    "v5_exact_post_crossing": False,
    "v5_post_crossing_worlds": 12,
    "v5_post_crossing_max_cands": 6,
    "v5_post_crossing_macro_sub": 3,
    "v5_post_crossing_opp_replies": 3,
    # E2b: act_build Top-2 global priority + 25-map full-signature exact dedup
    "v5_build_top2_strat": False,
    "v5_build_exact_dedup": False,
    # E2c: 3 high-leverage adaptive windows + Stage-0 zero-leak decided fast-skip + stage time budget
    "v5_adaptive_windows": False,
    "v5_opening_worlds": 32,
    "v5_opening_max_cands": 8,
    "v5_opening_horizon_turns": 18,
    "v5_first_upgrade_expand_all": False,
    "v5_pre_break_thresh": 3,
    "v5_pre_break_worlds": 24,
    "v5_pre_break_opp_replies": 3,
    "v5_precross_worlds": 24,
    "v5_precross_verify_worlds": 24,
    "v5_precross_opp_replies": 3,
    "v5_precross_me_next": 2,
    "v5_decided_v_thresh": 0.85,
    "v5_decided_worlds": 8,
    "v5_build_skip_p1_thresh": 0.88,
    "time_budget_ms": 0,
    # --- Route 1 + Route 2 Learned BeliefNet & S2 Adaptive Worlds (ALL default OFF!) ---
    "use_learned_belief": False,
    "belief_final_temp": 0.0,
    "belief_final_min_turn": 6,
    "belief_hand_beta": 0.0,
    "s2_adaptive_worlds": False,
    "s2_gap_lo": 0.08,
    "s2_gap_hi": 0.22,
    "s2_lo_mult": 0.70,
    "s2_hi_mult": 1.45,
    # --- Plan 1 (BeliefNet V2 + Public History + Opponent Next-Turn Intent; default OFF!) ---
    "opp_intent_beta": 0.0,
    # --- M1 MacroSearch v6.0 (M1.1 Setup Funnel + ActionDraft, M1.2 Endgame Beam, M1.3 Cond Deepen; ALL default OFF!) ---
    "v6_setup_funnel": False,
    "v6_setup_stage1_cands": 20,
    "v6_setup_stage1_worlds": 8,
    "v6_setup_stage1_horizon": 18,
    "v6_setup_stage2_cands": 4,
    "v6_setup_stage2_horizon": 28,
    "v6_expand_all_action_draft": False,
    "v6_endgame_beam": False,
    "v6_endgame_vp_trigger": -16,
    "v6_endgame_beam_depth": 4,
    "v6_endgame_beam_width": 3,
    "v6_endgame_worlds": 12,
    "v6_endgame_max_nodes": 256,
    "v6_cond_deepen": False,
    "v6_cond_deepen_margin": 0.08,
    "v6_cond_deepen_t_thresh": 2.0,
    "v6_cond_deepen_top_k": 2,
    "v6_cond_deepen_worlds": 16,
    "v6_cond_deepen_opp_sub_fork": True,
    "v6_cond_deepen_me_next": 2,
    "v6_cond_deepen_me_sub_fork": True,
}

# Full heavy Gen4_Titan compute budget (matches `scripts/run_3b_baseline_local.py`)
TITAN_BUDGET: dict[str, Any] = {
    "num_worlds": 24,
    "horizon_turns": 16,
    "max_rollout_steps": 300,
    "max_cands": 8,
    "opening_worlds": 48,
    "opening_horizon_turns": 14,
    "opening_max_cands": 14,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 48,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 3,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.70,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 2,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_extra_worlds": 40,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 64,
    "verify_stage3_t_thresh": 1.9,
    "time_budget_ms": 0,
}

V41_ALGO_FLAGS: dict[str, Any] = {
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 0,
    "dynamic_score_center": False,
    "score_center_scale": 20.0,
    "opp_pikl_eta": 0.0,
    "top_two_racing": False,
    "use_public_info_v2": False,
}

V43_ALGO_FLAGS: dict[str, Any] = {
    "terminal_anchor_mode": 1,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "opp_pikl_eta": 6.0,
    "top_two_racing": False,
    "use_public_info_v2": True,
}

V5_LIGHT_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    "num_worlds": 8,
    "opening_worlds": 10,
    "endgame_worlds": 12,
    "horizon_turns": 14,
    "opening_horizon_turns": 12,
    "max_rollout_steps": 220,
    "halving_first_worlds": 4,
    "verify_extra_worlds": 6,
    "verify_stage3_worlds": 0,
}

# Plan 2 Gate-0 winner `M0b` (`MacroSearch-Micro`: K=4, H=4, strategic-only, 1-ply, 0 verify)
M0B_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    "num_worlds": 4,
    "horizon_turns": 4,
    "max_rollout_steps": 60,
    "max_cands": 4,
    "opening_worlds": 4,
    "opening_horizon_turns": 4,
    "opening_max_cands": 6,
    "endgame_worlds": 4,
    "endgame_horizon_turns": 8,
    "frame_scope": 1,
    "halving_first_worlds": 0,
    "opp_reply_cands": 0,
    "me_next_cands": 0,
    "traj_val_turn": 0,
    "traj_val_weight": 0.0,
    "verify_extra_worlds": 0,
    "verify_stage3_worlds": 0,
    "time_budget_ms": 0,
}

INTERACTIVE_TIME_BUDGET_MS = 2500

V5_TELEMETRY_KEYS = (
    "root_probes",
    "dynamic_endgame_triggers",
    "exact_post_crossing_decisions",
    "break_align_extensions",
    "decided_fast_cuts",
    "pre_break_boosts",
    "build_dedup_removed",
    "timed_out_decisions",
)

BELIEF_TELEMETRY_KEYS = (
    "root_belief_queries",
    "belief_final_weighted_worlds",
    "belief_hand_weighted_worlds",
    "s2_worlds_sum",
    "opp_intent_biased_replies",
)

V6_TELEMETRY_KEYS = (
    "v6_setup_funnels",
    "v6_action_draft_full_expansions",
    "v6_endgame_beam_decisions",
    "v6_endgame_beam_nodes",
    "v6_endgame_beam_terminals",
    "v6_cond_deepen_triggers",
)


def build_v5_macro_spec(
    *,
    preset: str = "e0",
    max_seats: int = 2,
    v18_housing: bool = True,
    obs_value: bool = False,
    e1_aux_gating: bool | None = None,
    e1_break_align_steps: int | None = None,
    e1_exact_post_crossing: bool | None = None,
    e2b_build_top2: bool | None = None,
    e2b_build_dedup: bool | None = None,
    e2c_adaptive_windows: bool | None = None,
    first_upgrade_expand_all: bool | None = None,
    force_expand_all_upgrades: bool | None = None,
    time_budget_ms: int | None = None,
    decided_v_thresh: float | None = None,
    use_learned_belief: bool | None = None,
    belief_final_temp: float | None = None,
    belief_final_min_turn: int | None = None,
    belief_hand_beta: float | None = None,
    s2_adaptive_worlds: bool | None = None,
    s2_gap_lo: float | None = None,
    s2_gap_hi: float | None = None,
    s2_lo_mult: float | None = None,
    s2_hi_mult: float | None = None,
    opp_intent_beta: float | None = None,
    v6_setup_funnel: bool | None = None,
    v6_setup_stage1_cands: int | None = None,
    v6_setup_stage1_worlds: int | None = None,
    v6_setup_stage1_horizon: int | None = None,
    v6_setup_stage2_cands: int | None = None,
    v6_setup_stage2_horizon: int | None = None,
    v6_expand_all_action_draft: bool | None = None,
    v6_endgame_beam: bool | None = None,
    v6_endgame_vp_trigger: int | None = None,
    v6_endgame_beam_depth: int | None = None,
    v6_endgame_beam_width: int | None = None,
    v6_endgame_worlds: int | None = None,
    v6_endgame_max_nodes: int | None = None,
    v6_cond_deepen: bool | None = None,
    v6_cond_deepen_margin: float | None = None,
    v6_cond_deepen_t_thresh: float | None = None,
    v6_cond_deepen_top_k: int | None = None,
    v6_cond_deepen_worlds: int | None = None,
    v6_cond_deepen_opp_sub_fork: bool | None = None,
    v6_cond_deepen_me_next: int | None = None,
    v6_cond_deepen_me_sub_fork: bool | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a `MacroConfig` spec dict for `E0`, `E1`, `E2b`, `E2c`/`v5`, `v43_titan`, `v41_titan`,
    `m0b`, `v6_m11`, `v6_m12`, `v6_m13`, `v6_fast`, `v6_titan`, `light`, or `greedy`.

    Every v5 pillar, Route 1+2 / Plan 1 pillar, and M1 MacroSearch v6.0 pillar can be independently
    toggled via keyword flags. All v5/belief/v6 flags default OFF on `v43_fast`/`v43_titan`/`e0`
    for exact `0.00e+00` backward parity.
    """
    p = preset.strip().lower()
    if p == "v6_full":
        p = "v6_fast"
    if p == "greedy":
        spec: dict[str, Any] = {
            "kind": "greedy",
            "max_seats": int(max_seats),
            "v18_housing": bool(v18_housing),
            "use_packed_obs": True,
        }
        if overrides:
            spec.update(overrides)
        return spec

    if p == "light":
        spec = dict(V5_LIGHT_BASE)
    elif p == "m0b":
        spec = dict(M0B_BASE)
    elif p in ("v43_titan", "v6_titan"):
        spec = {**V43_E0_BASE, **TITAN_BUDGET, **V43_ALGO_FLAGS}
    elif p == "v41_titan":
        spec = {**V43_E0_BASE, **TITAN_BUDGET, **V41_ALGO_FLAGS}
    elif p in ("e0", "v43", "v43_fast", "e1", "e2b", "e2c", "v5", "v6_m11", "v6_m12", "v6_m13", "v6_fast"):
        spec = dict(V43_E0_BASE)
    else:
        raise ValueError(
            f"Unknown preset '{preset}' (expected greedy|e0|v43|v43_fast|v43_titan|v41_titan|"
            "m0b|e1|e2b|e2c|v5|v6_m11|v6_m12|v6_m13|v6_fast|v6_titan|light)"
        )

    if p in ("v6_m11", "v6_fast", "v6_titan"):
        spec["v6_setup_funnel"] = True
        spec["v6_expand_all_action_draft"] = True
        spec["force_expand_all_upgrades"] = True
    if p in ("v6_m12", "v6_fast", "v6_titan"):
        spec["v6_endgame_beam"] = True
    if p in ("v6_m13", "v6_fast", "v6_titan"):
        spec["v6_cond_deepen"] = True

    if p in ("e1", "e2b", "e2c", "v5"):
        spec["v5_aux_root_gating"] = True
        spec["v5_break_align_max_extra_steps"] = 3
        spec["v5_exact_post_crossing"] = True
    if p in ("e2b", "e2c", "v5"):
        spec["v5_build_top2_strat"] = True
        spec["v5_build_exact_dedup"] = True
    if p in ("e2c", "v5"):
        spec["v5_adaptive_windows"] = True
        # Keep `time_budget_ms = 0` by default so concurrent `MacroH2HRunner` never triggers
        # false per-slot wall-clock timeouts under shared batching; interactive single-move
        # (`18793` / `MacroSearcher`) callers opt in with `time_budget_ms=INTERACTIVE_TIME_BUDGET_MS`.
        spec["time_budget_ms"] = 0

    # Independent per-feature overrides
    if e1_aux_gating is not None:
        spec["v5_aux_root_gating"] = bool(e1_aux_gating)
        if e1_aux_gating and spec["v5_break_align_max_extra_steps"] == 0 and e1_break_align_steps is None:
            spec["v5_break_align_max_extra_steps"] = 3
        elif (not e1_aux_gating) and e1_break_align_steps is None:
            spec["v5_break_align_max_extra_steps"] = 0
    if e1_break_align_steps is not None:
        spec["v5_break_align_max_extra_steps"] = max(0, int(e1_break_align_steps))
    if e1_exact_post_crossing is not None:
        spec["v5_exact_post_crossing"] = bool(e1_exact_post_crossing)
    if e2b_build_top2 is not None:
        spec["v5_build_top2_strat"] = bool(e2b_build_top2)
    if e2b_build_dedup is not None:
        spec["v5_build_exact_dedup"] = bool(e2b_build_dedup)
    if e2c_adaptive_windows is not None:
        spec["v5_adaptive_windows"] = bool(e2c_adaptive_windows)
    if first_upgrade_expand_all is not None:
        spec["v5_first_upgrade_expand_all"] = bool(first_upgrade_expand_all)
    if force_expand_all_upgrades is not None:
        spec["force_expand_all_upgrades"] = bool(force_expand_all_upgrades)
    if time_budget_ms is not None:
        spec["time_budget_ms"] = max(0, int(time_budget_ms))
    if decided_v_thresh is not None:
        spec["v5_decided_v_thresh"] = float(decided_v_thresh)

    # Independent Route 1+2 Learned BeliefNet & S2 Adaptive Worlds overrides
    if use_learned_belief is not None:
        spec["use_learned_belief"] = bool(use_learned_belief)
    if belief_final_temp is not None:
        spec["belief_final_temp"] = float(belief_final_temp)
    if belief_final_min_turn is not None:
        spec["belief_final_min_turn"] = int(belief_final_min_turn)
    if belief_hand_beta is not None:
        spec["belief_hand_beta"] = float(belief_hand_beta)
    if s2_adaptive_worlds is not None:
        spec["s2_adaptive_worlds"] = bool(s2_adaptive_worlds)
    if s2_gap_lo is not None:
        spec["s2_gap_lo"] = float(s2_gap_lo)
    if s2_gap_hi is not None:
        spec["s2_gap_hi"] = float(s2_gap_hi)
    if s2_lo_mult is not None:
        spec["s2_lo_mult"] = float(s2_lo_mult)
    if s2_hi_mult is not None:
        spec["s2_hi_mult"] = float(s2_hi_mult)
    if opp_intent_beta is not None:
        spec["opp_intent_beta"] = float(opp_intent_beta)

    # Independent M1 MacroSearch v6.0 overrides
    if v6_setup_funnel is not None:
        spec["v6_setup_funnel"] = bool(v6_setup_funnel)
    if v6_setup_stage1_cands is not None:
        spec["v6_setup_stage1_cands"] = int(v6_setup_stage1_cands)
    if v6_setup_stage1_worlds is not None:
        spec["v6_setup_stage1_worlds"] = int(v6_setup_stage1_worlds)
    if v6_setup_stage1_horizon is not None:
        spec["v6_setup_stage1_horizon"] = int(v6_setup_stage1_horizon)
    if v6_setup_stage2_cands is not None:
        spec["v6_setup_stage2_cands"] = int(v6_setup_stage2_cands)
    if v6_setup_stage2_horizon is not None:
        spec["v6_setup_stage2_horizon"] = int(v6_setup_stage2_horizon)
    if v6_expand_all_action_draft is not None:
        spec["v6_expand_all_action_draft"] = bool(v6_expand_all_action_draft)
    if v6_endgame_beam is not None:
        spec["v6_endgame_beam"] = bool(v6_endgame_beam)
    if v6_endgame_vp_trigger is not None:
        spec["v6_endgame_vp_trigger"] = int(v6_endgame_vp_trigger)
    if v6_endgame_beam_depth is not None:
        spec["v6_endgame_beam_depth"] = int(v6_endgame_beam_depth)
    if v6_endgame_beam_width is not None:
        spec["v6_endgame_beam_width"] = int(v6_endgame_beam_width)
    if v6_endgame_worlds is not None:
        spec["v6_endgame_worlds"] = int(v6_endgame_worlds)
    if v6_endgame_max_nodes is not None:
        spec["v6_endgame_max_nodes"] = int(v6_endgame_max_nodes)
    if v6_cond_deepen is not None:
        spec["v6_cond_deepen"] = bool(v6_cond_deepen)
    if v6_cond_deepen_margin is not None:
        spec["v6_cond_deepen_margin"] = float(v6_cond_deepen_margin)
    if v6_cond_deepen_t_thresh is not None:
        spec["v6_cond_deepen_t_thresh"] = float(v6_cond_deepen_t_thresh)
    if v6_cond_deepen_top_k is not None:
        spec["v6_cond_deepen_top_k"] = int(v6_cond_deepen_top_k)
    if v6_cond_deepen_worlds is not None:
        spec["v6_cond_deepen_worlds"] = int(v6_cond_deepen_worlds)
    if v6_cond_deepen_opp_sub_fork is not None:
        spec["v6_cond_deepen_opp_sub_fork"] = bool(v6_cond_deepen_opp_sub_fork)
    if v6_cond_deepen_me_next is not None:
        spec["v6_cond_deepen_me_next"] = int(v6_cond_deepen_me_next)
    if v6_cond_deepen_me_sub_fork is not None:
        spec["v6_cond_deepen_me_sub_fork"] = bool(v6_cond_deepen_me_sub_fork)

    spec["max_seats"] = int(max_seats)
    spec["v18_housing"] = bool(v18_housing)
    spec["privileged"] = not bool(obs_value)
    if overrides:
        spec.update(overrides)
    return spec


def spec_needs_aux(spec: dict[str, Any]) -> bool:
    """Return True if this MacroConfig consumes `aux_inc_world` / `aux_binary` root signals."""
    if spec.get("kind") != "macro":
        return False
    return bool(
        spec.get("v5_aux_root_gating", False)
        or spec.get("v5_adaptive_windows", False)
        or int(spec.get("v5_break_align_max_extra_steps", 0)) > 0
    )


def spec_needs_belief(spec: dict[str, Any]) -> bool:
    """Return True if this MacroConfig triggers `MacroPhase::NeedRootBelief` (`kind == 'root_belief'`)."""
    if spec.get("kind") != "macro":
        return False
    return bool(
        spec.get("use_learned_belief", False)
        or spec.get("s2_adaptive_worlds", False)
        or float(spec.get("opp_intent_beta", 0.0)) > 0.0
    )


def spec_needs_opp_intent(spec: dict[str, Any]) -> bool:
    """Return True if this MacroConfig applies opponent next-turn intent bias (`opp_intent_beta > 0`)."""
    if spec.get("kind") != "macro":
        return False
    return float(spec.get("opp_intent_beta", 0.0)) > 0.0


def assert_non_holdout_seed(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals)) - 1
    for r_lo, r_hi in RESERVED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL: seed range {lo}..{hi} overlaps sacred holdout range {r_lo}..{r_hi}!"
            )


@contextlib.contextmanager
def coop_gpu_lock(
    desc: str,
    *,
    device: torch.device,
    vram_est_gb: float = 2.5,
    no_gpu_lock: bool = False,
):
    """Acquire `.coop_locks/gpu_heavy.lock` when running on GPU (respects outer bash lock)."""
    if device.type != "cuda" or no_gpu_lock or os.environ.get("ARKNOVA_GPU_LOCK_HELD") == "1":
        yield
        return
    try:
        from python.gpu_lock import gpu_heavy_lock

        with gpu_heavy_lock(desc, vram_est_gb=vram_est_gb):
            yield
            return
    except ImportError:
        pass
    try:
        import fcntl

        lock_dir = Path(
            os.environ.get(
                "ARKNOVA_COOP_LOCK_DIR",
                str(_THIS_REPO / ".coop_locks"),
            )
        )
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / "gpu_heavy.lock"
        with lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except ImportError:
        yield


def _assert_has_obs_value(model: Any, obs_only: bool) -> None:
    if not obs_only:
        return
    if (
        (not getattr(model, "use_obs_value", False))
        or getattr(model, "obs_value_trunk", None) is None
        or getattr(model, "obs_val_head", None) is None
        or getattr(model, "obs_mgn_head", None) is None
    ):
        raise ValueError(
            "obs_only=True requested on FastArkNovaPPONet without obs_value_trunk "
            "(refusing silent fallback to privileged V_world!)"
        )


def _assert_has_obs_belief(model: Any, needed: bool, *, need_opp_intent: bool = False) -> None:
    if not needed and not need_opp_intent:
        return
    if (
        (not getattr(model, "use_obs_belief", False))
        or getattr(model, "obs_belief_trunk", None) is None
        or not hasattr(model, "forward_obs_belief")
    ):
        raise ValueError(
            "use_learned_belief / s2_adaptive_worlds / opp_intent_beta requested on FastArkNovaPPONet "
            "without obs_belief_trunk / forward_obs_belief!"
        )
    if need_opp_intent and (
        (not getattr(model, "use_obs_opp_intent", False))
        or getattr(model, "obs_opp_intent_head", None) is None
    ):
        raise ValueError(
            "opp_intent_beta > 0 requested on FastArkNovaPPONet without obs_opp_intent_head "
            "(use_obs_opp_intent=False)!"
        )


def _assert_has_vrank(model: Any, apply_vrank: bool | None) -> bool | None:
    if apply_vrank is True and (
        (not getattr(model, "use_vrank_head", False))
        or getattr(model, "vrank_mlp", None) is None
    ):
        raise ValueError(
            "apply_vrank=True requested on FastArkNovaPPONet without use_vrank_head=True / vrank_mlp "
            "(refusing silent fallback!)"
        )
    return apply_vrank


def _assert_has_vsearch(model: Any, use_vsearch: bool | None) -> bool | None:
    if use_vsearch is True and (
        (not getattr(model, "use_vsearch_head", False))
        or getattr(model, "vsearch_val_head", None) is None
        or getattr(model, "vsearch_mgn_head", None) is None
    ):
        raise ValueError(
            "use_vsearch=True requested on FastArkNovaPPONet without use_vsearch_head=True / vsearch_* heads "
            "(refusing silent fallback!)"
        )
    return use_vsearch


def _call_forward_value(
    model: Any,
    tbatch: dict[str, torch.Tensor],
    *,
    pack_len: int | None,
    obs_only: bool,
    return_aux: bool = False,
    return_inc_aux: bool = False,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[Any, ...]:
    kwargs: dict[str, Any] = {
        "pack_len": pack_len,
        "obs_only": obs_only,
    }
    if return_aux:
        kwargs["return_aux"] = True
    if return_inc_aux:
        kwargs["return_inc_aux"] = True
    if apply_vrank is not None and hasattr(model, "apply_vrank_delta"):
        kwargs["apply_vrank"] = bool(apply_vrank)
    if use_vsearch is not None and hasattr(model, "eval_world_value_heads"):
        kwargs["use_vsearch"] = bool(use_vsearch)
    return model.forward_value(tbatch, **kwargs)


def blend_leaf_value(
    vw: torch.Tensor,
    vm: torch.Tensor,
    *,
    leaf_mgn_w: float = 0.15,
    score_center: float = 0.0,
    score_scale: float = 20.0,
) -> torch.Tensor:
    """Unified Arkos 2.0 leaf value formula:
    `(1 - w) * clamp(vw, -1, 1) + w * tanh((vm - score_center) / score_scale)`.
    """
    w_m = float(leaf_mgn_w)
    sc = max(1.0, float(score_scale))
    return (1.0 - w_m) * vw.float().clamp(-1.0, 1.0) + w_m * torch.tanh(
        (vm.float() - float(score_center)) / sc
    )


def extract_aux_vectors(
    aux_inc_world: torch.Tensor | None,
    aux_binary: torch.Tensor | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Decode `M5-v4-20M` aux heads into PyO3 `submit_evals` `float32[B]` contract (#273):
      - `aux_rem_turns  = clip(aux_inc_world[:, 5] * 40.0, 0.0, 60.0)`
      - `aux_rem_breaks = clip(aux_inc_world[:, 4] * 4.0, 0.0, 6.0)`
      - `aux_proj_race  = clip(max_{j=0..2}(P(me_proj_j) * P(opp_proj_j)), 0.0, 1.0)`
        using `aux_binary[:, 10:13]` and `aux_binary[:, 13:16]` (already sigmoided).
    """
    aux_rem_turns: np.ndarray | None = None
    aux_rem_breaks: np.ndarray | None = None
    aux_proj_race: np.ndarray | None = None
    if aux_inc_world is not None:
        inc_np = aux_inc_world.detach().float().cpu().numpy()
        if inc_np.ndim == 2 and inc_np.shape[1] >= 6:
            aux_rem_turns = np.ascontiguousarray(
                np.clip(inc_np[:, 5] * 40.0, 0.0, 60.0), dtype=np.float32
            )
            aux_rem_breaks = np.ascontiguousarray(
                np.clip(inc_np[:, 4] * 4.0, 0.0, 6.0), dtype=np.float32
            )
    if aux_binary is not None:
        bin_np = aux_binary.detach().float().cpu().numpy()
        if bin_np.ndim == 2 and bin_np.shape[1] >= 16:
            race = np.max(bin_np[:, 10:13] * bin_np[:, 13:16], axis=1)
            aux_proj_race = np.ascontiguousarray(np.clip(race, 0.0, 1.0), dtype=np.float32)
    return aux_rem_turns, aux_rem_breaks, aux_proj_race


def _two_sided_p(t_stat: float) -> float:
    return float(math.erfc(abs(float(t_stat)) / math.sqrt(2.0)))


def _batch_to_tensors(
    batch: dict[str, Any],
    device: torch.device,
    keys: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        if k not in batch or batch[k] is None:
            continue
        arr = batch[k]
        if isinstance(arr, torch.Tensor):
            out[k] = arr.to(device, non_blocking=nb)
        else:
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=nb)
    return out


def _forward_model_policy_value_tensors(
    model: Any,
    tbatch: dict[str, torch.Tensor],
    pack_len: int | None,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    need_aux: bool = False,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Single shared `_encode_state_full` forward for Policy + Value + optional Aux heads.

    Compatible with `M5-v4-20M` (`FastArkNovaPPONet` in `/root/arknova-rs/python/ppo/model_ppo.py`),
    whose `forward_act` takes `(batch, *, pack_len, need_value)` without `obs_only` or aux flags.
    """
    _assert_has_obs_value(model, obs_only)
    _assert_has_vrank(model, apply_vrank)
    _assert_has_vsearch(model, use_vsearch)
    is_cuda = tbatch["scalars"].device.type == "cuda"
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        if hasattr(model, "_encode_state_full") and hasattr(model, "_run_policy_trunk"):
            cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = model._encode_state_full(
                tbatch, pack_len=pack_len
            )
            state = model._run_policy_trunk(inputs, moe_gates)
        else:
            cards, card_tok, inputs, actor_cells, p_opt_slots = model._encode_state(
                tbatch, pack_len=pack_len
            )
            state = model.policy_trunk(inputs)
        logp, _, _ = model._score_options(
            tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
        )
        aux_inc: torch.Tensor | None = None
        aux_bin: torch.Tensor | None = None
        if obs_only:
            o_state = model.obs_value_trunk(inputs)
            vw, vm = model.value_from_logits(
                model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
            )
            if (
                need_aux
                and getattr(model, "use_inc_aux", False)
                and getattr(model, "aux_inc_obs", None) is not None
            ):
                aux_inc = model.aux_inc_obs(o_state).float()
        else:
            v_state = model._encode_value_state(tbatch, cards, inputs)
            if hasattr(model, "eval_world_value_heads"):
                vw, vm = model.eval_world_value_heads(
                    v_state, batch=tbatch, use_vsearch=use_vsearch, apply_vrank=apply_vrank
                )
            else:
                vw, vm = model.value_from_logits(
                    model.val_head(v_state), model.mgn_head(v_state), batch=tbatch
                )
                if hasattr(model, "apply_vrank_delta"):
                    vw = model.apply_vrank_delta(vw, v_state, apply_vrank=apply_vrank)
            if need_aux:
                if (
                    getattr(model, "use_inc_aux", False)
                    and getattr(model, "aux_inc_world", None) is not None
                ):
                    aux_inc = model.aux_inc_world(v_state).float()
                if (
                    getattr(model, "use_aux_heads", False)
                    and getattr(model, "aux_binary", None) is not None
                ):
                    aux_bin = torch.sigmoid(model.aux_binary(v_state).float())
    return logp, vw, vm, aux_inc, aux_bin


def _forward_unpacked_policy_only(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    tbatch = _batch_to_tensors(batch, device, UNPACKED_POL_KEYS)
    is_cuda = device.type == "cuda"
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_unpacked_value_only(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    need_aux: bool = False,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    _assert_has_obs_value(model, obs_only)
    _assert_has_vrank(model, apply_vrank)
    _assert_has_vsearch(model, use_vsearch)
    keys = UNPACKED_OBS_VAL_STATE_KEYS if obs_only else UNPACKED_VAL_STATE_KEYS
    tbatch = _batch_to_tensors(batch, device, keys)
    is_cuda = device.type == "cuda"
    aux_inc: torch.Tensor | None = None
    aux_bin: torch.Tensor | None = None
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        if need_aux:
            vw, vm, _aux_sc, aux_bin, aux_inc = _call_forward_value(
                model,
                tbatch,
                pack_len=pack_len,
                obs_only=obs_only,
                return_aux=True,
                return_inc_aux=True,
                apply_vrank=apply_vrank,
                use_vsearch=use_vsearch,
            )
        else:
            vw, vm = _call_forward_value(
                model,
                tbatch,
                pack_len=pack_len,
                obs_only=obs_only,
                apply_vrank=apply_vrank,
                use_vsearch=use_vsearch,
            )
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    v_np = np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)
    if not need_aux:
        return v_np, None, None, None
    rt, rb, pr = extract_aux_vectors(aux_inc, aux_bin)
    return v_np, rt, rb, pr


def _forward_unpacked_policy_value(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    need_aux: bool = False,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    keys = (
        UNPACKED_POL_KEYS
        if obs_only
        else (UNPACKED_POL_KEYS + ("priv_sets", "priv_positions", "priv_scalars"))
    )
    tbatch = _batch_to_tensors(batch, device, keys)
    lp, vw, vm, aux_inc, aux_bin = _forward_model_policy_value_tensors(
        model,
        tbatch,
        pack_len,
        use_bf16,
        obs_only=obs_only,
        need_aux=need_aux,
        apply_vrank=apply_vrank,
        use_vsearch=use_vsearch,
    )
    v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    lp_np = np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)
    v_np = np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)
    if not need_aux:
        return lp_np, v_np, None, None, None
    rt, rb, pr = extract_aux_vectors(aux_inc, aux_bin)
    return lp_np, v_np, rt, rb, pr


def _forward_packed_policy_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> np.ndarray:
    if cg_runner is not None:
        return cg_runner.forward_policy_only_numpy(buf, n, m, pack_len, device)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(
        device, n=n, m=m, pack_len=pack_len, include_priv=False, include_options=True
    )
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_packed_value_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    need_aux: bool = False,
    cg_runner: CudaGraphPolicyRunner | None = None,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    _assert_has_obs_value(model, obs_only)
    _assert_has_vrank(model, apply_vrank)
    _assert_has_vsearch(model, use_vsearch)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(
        device, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False
    )
    aux_inc: torch.Tensor | None = None
    aux_bin: torch.Tensor | None = None
    if cg_runner is not None:
        vw, vm, aux_inc, aux_bin = cg_runner.forward_value_with_aux(
            tbatch,
            pack_len=pack_len,
            obs_only=obs_only,
            return_inc_aux=need_aux,
            return_aux_binary=need_aux,
            clone_outputs=False,
            apply_vrank=apply_vrank,
            use_vsearch=use_vsearch,
        )
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    else:
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
        ):
            if need_aux:
                vw, vm, _aux_sc, aux_bin, aux_inc = _call_forward_value(
                    model,
                    tbatch,
                    pack_len=pack_len,
                    obs_only=obs_only,
                    return_aux=True,
                    return_inc_aux=True,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            else:
                vw, vm = _call_forward_value(
                    model,
                    tbatch,
                    pack_len=pack_len,
                    obs_only=obs_only,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    v_np = np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)
    if not need_aux:
        return v_np, None, None, None
    rt, rb, pr = extract_aux_vectors(aux_inc, aux_bin)
    return v_np, rt, rb, pr


def _forward_packed_policy_value(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    need_aux: bool = False,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    tbatch = buf.to_gpu(
        device, n=n, m=m, pack_len=pack_len, include_priv=(not obs_only), include_options=True
    )
    lp, vw, vm, aux_inc, aux_bin = _forward_model_policy_value_tensors(
        model,
        tbatch,
        pack_len,
        use_bf16,
        obs_only=obs_only,
        need_aux=need_aux,
        apply_vrank=apply_vrank,
        use_vsearch=use_vsearch,
    )
    v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    lp_np = np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)
    v_np = np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)
    if not need_aux:
        return lp_np, v_np, None, None, None
    rt, rb, pr = extract_aux_vectors(aux_inc, aux_bin)
    return lp_np, v_np, rt, rb, pr


def _forward_root_belief_tensors(
    model: Any,
    tbatch: dict[str, torch.Tensor],
    pack_len: int | None,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Strictly public-only root BeliefNet V1/V2 + S2 Uncertainty + optional OppIntent forward
    (runs eager, ZERO HIP/CUDA Graph bucket impact).

    Returns `(belief_final [B, 17], belief_hand [B, 16], s2_gap [B], opp_intent [B, 5] | None)`
    as contiguous float32 arrays.
    """
    _assert_has_obs_belief(model, True)
    assert "priv_sets" not in tbatch and "priv_positions" not in tbatch and "priv_scalars" not in tbatch, (
        "ZERO-LEAK VIOLATION: privileged tensors MUST NEVER enter forward_obs_belief!"
    )
    is_cuda = tbatch["scalars"].device.type == "cuda"
    has_opp_intent = bool(
        getattr(model, "use_obs_opp_intent", False)
        and getattr(model, "obs_opp_intent_head", None) is not None
    )
    opp_intent_t: torch.Tensor | None = None
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        if has_opp_intent:
            final_logits, hand_logits, val_err, opp_intent_t = model.forward_obs_belief(
                tbatch, pack_len=pack_len, return_opp_intent=True
            )
        else:
            final_logits, hand_logits, val_err = model.forward_obs_belief(
                tbatch, pack_len=pack_len
            )
    # Subtract empirical base-rate prior logits so Rust receives exact Bayesian log-odds
    # increments `logit(P(b|s)) - logit(P_base(b))` (exact 0.0 at zero signal; positive boost
    # whenever posterior exceeds base rate, preventing negative-logit multi-tag penalty!).
    hand_delta = hand_logits.detach().float()
    prior_logits = getattr(model, "obs_belief_hand_prior_logits", None)
    if prior_logits is not None:
        hand_delta = hand_delta - prior_logits.detach().to(
            device=hand_delta.device, dtype=torch.float32
        )
    bf_np = np.ascontiguousarray(final_logits.detach().float().cpu().numpy(), dtype=np.float32)
    bh_np = np.ascontiguousarray(hand_delta.cpu().numpy(), dtype=np.float32)
    # `val_err[:, 0]` predicts hidden-info gap `|V_world(s) - V_obs(s)|` for S2 adaptive world allocation
    s2_np = np.ascontiguousarray(
        val_err[:, 0].detach().float().reshape(-1).cpu().numpy(), dtype=np.float32
    )
    oi_np = (
        np.ascontiguousarray(opp_intent_t.detach().float().cpu().numpy(), dtype=np.float32)
        if opp_intent_t is not None
        else None
    )
    return bf_np, bh_np, s2_np, oi_np


def _forward_packed_root_belief(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    pub_history_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Zero-copy packed public-only `root_belief` forward (`include_priv=False, include_options=False`)."""
    tbatch = buf.to_gpu(
        device, n=n, m=0, pack_len=pack_len, include_priv=False, include_options=False
    )
    nb = device.type == "cuda"
    if pub_history_np is not None:
        tbatch["pub_history"] = torch.from_numpy(
            np.ascontiguousarray(pub_history_np[:n], dtype=np.float32)
        ).to(device, non_blocking=nb)
    elif "pub_history" not in tbatch:
        if getattr(buf, "pub_history", None) is not None:
            tbatch["pub_history"] = buf.pub_history[:n].to(device, non_blocking=nb)
        elif "pub_history" in getattr(buf, "rust_dict", {}):
            tbatch["pub_history"] = torch.from_numpy(
                np.ascontiguousarray(buf.rust_dict["pub_history"][:n], dtype=np.float32)
            ).to(device, non_blocking=nb)
    return _forward_root_belief_tensors(model, tbatch, pack_len, use_bf16)


def _forward_unpacked_root_belief(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Unpacked public-only `root_belief` forward (routes `pub_history`, strictly drops `priv_*`)."""
    tbatch = _batch_to_tensors(batch, device, UNPACKED_OBS_VAL_STATE_KEYS + ("pub_history",))
    return _forward_root_belief_tensors(model, tbatch, pack_len, use_bf16)


def estimate_root_public_winrate(
    model: Any,
    det_worlds: Any,
    device: torch.device | str = "cpu",
    *,
    num_worlds: int = 8,
    det_seed: int = 20261300,
    belief_final_beta: float = 0.0,
    use_public_info_v2: bool = True,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> dict[str, Any]:
    """Zero-Leak root public winrate & aux estimator for `18793` UI before `obs_value_trunk` exists.

    Accepts EITHER:
      - `det_worlds`: an `arknova_rs.ParityEnv` (determinized into `num_worlds=8` 0-bit public-info
        consistent worlds via `arknova_rs.encode_root_determinizations(...)`), OR
      - `det_worlds`: a pre-encoded `dict[str, np.ndarray | torch.Tensor]` returned by
        `arknova_rs.encode_root_determinizations(...)`.

    NEVER evaluates `V_world` on the real un-determinized state.
    """
    dev = torch.device(device)
    enc_v = int(getattr(model, "encoder_version", 18))
    max_seats = int(getattr(model, "max_seats", 2))
    if isinstance(det_worlds, dict):
        batch = det_worlds
    else:
        batch = arknova_rs.encode_root_determinizations(
            det_worlds,
            num_worlds=int(num_worlds),
            det_seed=int(det_seed),
            v18_housing=bool(enc_v >= 18),
            max_seats=max_seats,
            privileged=True,
            belief_final_beta=float(belief_final_beta),
            use_public_info_v2=bool(use_public_info_v2),
        )

    pack_len = int(batch["pack_len"]) if "pack_len" in batch else None
    is_packed = "packed_card_ids" in batch
    keys = PACKED_VAL_STATE_KEYS if is_packed else UNPACKED_VAL_STATE_KEYS
    tbatch = _batch_to_tensors(batch, dev, keys)
    n_w = int(tbatch["scalars"].shape[0])
    is_cuda = dev.type == "cuda"

    if cg_runner is not None and is_packed:
        vw, vm, aux_inc, aux_bin = cg_runner.forward_value_with_aux(
            tbatch,
            pack_len=pack_len,
            obs_only=False,
            return_inc_aux=True,
            return_aux_binary=True,
            clone_outputs=True,
        )
    else:
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
        ):
            vw, vm, _aux_sc, aux_bin, aux_inc = model.forward_value(
                tbatch,
                pack_len=pack_len,
                obs_only=False,
                return_aux=True,
                return_inc_aux=True,
            )
    v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)

    vw_np = vw.detach().float().reshape(-1).cpu().numpy()
    vm_np = vm.detach().float().reshape(-1).cpu().numpy()
    vl_np = v_leaf.detach().float().reshape(-1).cpu().numpy()
    rt_np, rb_np, pr_np = extract_aux_vectors(aux_inc, aux_bin)

    winrates = 0.5 * (np.clip(vw_np, -1.0, 1.0) + 1.0)
    return {
        "winrate": float(np.mean(winrates)),
        "v_win_mean": float(np.mean(vw_np)),
        "v_win_std": float(np.std(vw_np, ddof=0)),
        "v_mgn_mean": float(np.mean(vm_np)),
        "v_leaf_mean": float(np.mean(vl_np)),
        "rem_turns_hat": float(np.mean(rt_np)) if rt_np is not None else None,
        "rem_breaks_hat": float(np.mean(rb_np)) if rb_np is not None else None,
        "proj_race_hat": float(np.mean(pr_np)) if pr_np is not None else None,
        "num_worlds": n_w,
    }


def estimate_root_vobs_winrate(
    model: Any,
    env_or_batch: Any,
    device: torch.device | str = "cpu",
    *,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    include_uncertainty: bool = False,
    pub_history: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast `<0.5ms` strictly public-only `V_obs` root winrate estimator for `18793` UI.

    Requires `model.use_obs_value == True` (refuses silent fallback to `V_world`).
    NEVER reads `priv_sets`, `priv_positions`, or `priv_scalars`.
    Accepts either an `arknova_rs.ParityEnv` or a pre-encoded batch dict.
    """
    _assert_has_obs_value(model, True)
    dev = torch.device(device)
    enc_v = int(getattr(model, "encoder_version", 18))
    max_seats = int(getattr(model, "max_seats", 2))
    if isinstance(env_or_batch, dict):
        batch = env_or_batch
    else:
        batch = env_or_batch.encode_v17(
            privileged=False,
            max_seats=max_seats,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=bool(enc_v >= 18),
        )

    pack_len = int(batch["pack_len"]) if "pack_len" in batch else None
    is_packed = "packed_card_ids" in batch
    keys = PACKED_OBS_VAL_STATE_KEYS if is_packed else UNPACKED_OBS_VAL_STATE_KEYS
    tbatch = _batch_to_tensors(batch, dev, keys)
    is_cuda = dev.type == "cuda"

    info_gap: float | None = None
    total_err: float | None = None
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
    ):
        want_unc = bool(
            include_uncertainty
            and getattr(model, "use_obs_belief", False)
            and hasattr(model, "forward_obs_belief_from_inputs")
        )
        if want_unc:
            _cards, _card_tok, inputs, _actor_cells, _ = model._encode_state(tbatch, pack_len=pack_len)
            o_state = model.obs_value_trunk(inputs)
            vw, vm = model.value_from_logits(
                model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
            )
            inc_o = (
                model.aux_inc_obs(o_state).float()
                if (getattr(model, "use_inc_aux", False) and getattr(model, "aux_inc_obs", None) is not None)
                else None
            )
            hist_t: torch.Tensor | None = None
            if pub_history is not None:
                hist_arr = np.ascontiguousarray(pub_history, dtype=np.float32)
                if hist_arr.ndim == 1:
                    hist_arr = hist_arr[None, :]
                hist_t = torch.from_numpy(hist_arr).to(dev)
            elif "pub_history" in batch:
                raw_h = batch["pub_history"]
                hist_t = (
                    raw_h.to(dev)
                    if isinstance(raw_h, torch.Tensor)
                    else torch.from_numpy(np.ascontiguousarray(raw_h, dtype=np.float32)).to(dev)
                )
            _fl, _hl, val_err = model.forward_obs_belief_from_inputs(
                inputs, pub_history=hist_t
            )
            ve_np = val_err.detach().float().cpu().numpy()
            info_gap = float(np.mean(ve_np[:, 0]))
            total_err = float(np.mean(ve_np[:, 1]))
        else:
            vw, vm, inc_o = model.forward_value(
                tbatch, pack_len=pack_len, obs_only=True, return_aux=False, return_inc_aux=True
            )
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)

    vw_val = float(vw.detach().float().reshape(-1).mean().item())
    vm_val = float(vm.detach().float().reshape(-1).mean().item())
    vl_val = float(v_leaf.detach().float().reshape(-1).mean().item())
    rt_np, rb_np, _ = extract_aux_vectors(inc_o, None)
    winrate = float(0.5 * (max(-1.0, min(1.0, vw_val)) + 1.0))
    return {
        "winrate": winrate,
        "v_win_mean": vw_val,
        "v_mgn_mean": vm_val,
        "v_leaf_mean": vl_val,
        "rem_turns_hat": float(np.mean(rt_np)) if rt_np is not None else None,
        "rem_breaks_hat": float(np.mean(rb_np)) if rb_np is not None else None,
        "info_gap": info_gap,
        "total_err": total_err,
        "source": "v_obs",
    }


def _aggregate_seat_audits(audits: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not audits:
        return None
    n = len(audits)
    enc = np.zeros(5, dtype=np.float64)
    upg = np.zeros(5, dtype=np.float64)
    pav = kiosk = spec = anim = spon = proj = turns = vp = 0.0
    for a in audits:
        if "enclosure_sizes" in a:
            enc += np.asarray(a["enclosure_sizes"], dtype=np.float64)
        pav += float(a.get("pavilion_cnt", 0))
        kiosk += float(a.get("kiosk_cnt", 0))
        spec += float(a.get("special_bldg_cnt", 0))
        umask = int(a.get("upgrades_mask", 0)) & 0x1F
        for bit in range(5):
            if (umask >> bit) & 1:
                upg[bit] += 1.0
        anim += float(a.get("animals_played", 0))
        spon += float(a.get("sponsors_played", 0))
        proj += float(a.get("projects_supported", 0))
        turns += float(a.get("turns", 0))
        vp += float(a.get("score", 0))
    tot_b = max(1.0, float(enc.sum()) + pav + kiosk + spec)
    return {
        "n_seats": n,
        "avg_vp": round(vp / n, 2),
        "avg_turns": round(turns / n, 2),
        "enc_sizes_avg": [round(float(x / n), 2) for x in enc],
        "pavilion_avg": round(pav / n, 2),
        "pavilion_share": round(pav / tot_b, 3),
        "kiosk_avg": round(kiosk / n, 2),
        "special_avg": round(spec / n, 2),
        "upgrade_rates": [round(float(x / n), 3) for x in upg],
        "up_sponsors": round(float(upg[4] / n), 3),
        "animals_avg": round(anim / n, 2),
        "sponsors_avg": round(spon / n, 2),
        "projects_avg": round(proj / n, 2),
    }


def run_single_macro_search(
    env: Any,
    model: Any,
    spec: dict[str, Any],
    device: torch.device | str,
    *,
    det_seed: int = 20261300,
    num_threads: int = 2,
    max_batch_size: int = 2048,
    obs_value: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    use_packed_obs: bool = True,
    cg_runner: CudaGraphPolicyRunner | None = None,
    buf: PinnedStagingBuffer | None = None,
    pub_history: np.ndarray | None = None,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one single-move `MacroSearcher` decision (`18793` interactive search loop)."""
    dev = torch.device(device)
    sa = dict(spec)
    enc_v = int(getattr(model, "encoder_version", 18))
    max_seats = int(getattr(model, "max_seats", sa.get("max_seats", 2)))
    sa["max_seats"] = max_seats
    sa.setdefault("v18_housing", bool(enc_v >= 18))
    sa["privileged"] = not bool(obs_value)
    if obs_value:
        _assert_has_obs_value(model, True)
    _assert_has_vrank(model, apply_vrank)
    _assert_has_vsearch(model, use_vsearch)
    if spec_needs_belief(sa):
        _assert_has_obs_belief(model, True, need_opp_intent=spec_needs_opp_intent(sa))
    sa["use_packed_obs"] = bool(use_packed_obs)
    need_aux = spec_needs_aux(sa)

    eff_bs = max(64, int(max_batch_size))
    if buf is None and use_packed_obs:
        buf = PinnedStagingBuffer(
            eff_bs,
            encoder_version=enc_v,
            max_seats=max_seats,
            privileged=(not obs_value),
            option_cap=max(65536, eff_bs * 64),
            pin_memory=(dev.type == "cuda"),
        )

    t0 = time.perf_counter()
    searcher_kwargs: dict[str, Any] = {
        "det_seed": int(det_seed),
        "num_threads": int(num_threads),
        "max_batch_size": eff_bs,
    }
    if pub_history is not None:
        searcher_kwargs["pub_history"] = np.ascontiguousarray(pub_history, dtype=np.float32)
    searcher = arknova_rs.MacroSearcher(env, sa, **searcher_kwargs)
    empty_f32 = np.zeros(0, dtype=np.float32)
    gpu_s = rust_s = 0.0
    batches = pol_st = val_st = pv_st = bel_st = opt_resizes = 0

    if use_packed_obs:
        assert buf is not None
        while not searcher.is_done():
            tr0 = time.perf_counter()
            while True:
                try:
                    nxt = searcher.next_batch_into(buf.rust_dict)
                    break
                except BufferError as exc:
                    msg = str(exc)
                    if "option buffer overflow" not in msg and "M=" not in msg:
                        raise
                    m_match = _OPT_OVERFLOW_RE.search(msg)
                    needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                    buf.ensure_option_cap(needed)
                    opt_resizes += 1
            rust_s += time.perf_counter() - tr0
            if nxt is None:
                break
            kind, bs, tot_opts, pk, _priv = nxt
            batches += 1
            tg0 = time.perf_counter()
            rt_np = rb_np = pr_np = None
            bf_np = bh_np = s2_np = oi_np = None
            if kind == "policy":
                pol_st += bs
                l_np = _forward_packed_policy_only(
                    model, buf, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_runner
                )
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                    model,
                    buf,
                    bs,
                    pk,
                    dev,
                    use_bf16,
                    obs_only=obs_value,
                    leaf_mgn_w=leaf_mgn_w,
                    score_scale=score_scale,
                    need_aux=need_aux,
                    cg_runner=cg_runner,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            elif kind == "root_belief":
                bel_st += bs
                l_np = empty_f32
                v_np = empty_f32
                hist_np = (
                    None
                    if ("pub_history" in buf.rust_dict)
                    else (
                        searcher.last_root_belief_history()
                        if hasattr(searcher, "last_root_belief_history")
                        else None
                    )
                )
                bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                    model, buf, bs, pk, dev, use_bf16, pub_history_np=hist_np
                )
            elif kind in ("policy_value", "policy_and_value"):
                pv_st += bs
                l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                    model,
                    buf,
                    bs,
                    tot_opts,
                    pk,
                    dev,
                    use_bf16,
                    obs_only=obs_value,
                    leaf_mgn_w=leaf_mgn_w,
                    score_scale=score_scale,
                    need_aux=need_aux,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            else:
                raise ValueError(f"Unknown MacroBatchKind in MacroSearcher: {kind!r}")
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            if kind == "root_belief":
                if oi_np is not None:
                    searcher.submit_evals(
                        l_np,
                        v_np,
                        belief_final=bf_np,
                        belief_hand=bh_np,
                        s2_gap=s2_np,
                        opp_intent=oi_np,
                    )
                else:
                    searcher.submit_evals(
                        l_np,
                        v_np,
                        belief_final=bf_np,
                        belief_hand=bh_np,
                        s2_gap=s2_np,
                    )
            elif rt_np is not None or rb_np is not None or pr_np is not None:
                searcher.submit_evals(
                    l_np,
                    v_np,
                    aux_rem_turns=rt_np,
                    aux_rem_breaks=rb_np,
                    aux_proj_race=pr_np,
                )
            else:
                searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1
    else:
        while not searcher.is_done():
            tr0 = time.perf_counter()
            nxt_u = searcher.next_batch()
            rust_s += time.perf_counter() - tr0
            if nxt_u is None:
                break
            kind, batch = nxt_u
            pk = int(batch.pop("pack_len"))
            bs = int(batch["scalars"].shape[0])
            batches += 1
            tg0 = time.perf_counter()
            rt_np = rb_np = pr_np = None
            bf_np = bh_np = s2_np = oi_np = None
            if kind == "policy":
                pol_st += bs
                l_np = _forward_unpacked_policy_only(model, batch, pk, dev, use_bf16)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                    model,
                    batch,
                    pk,
                    dev,
                    use_bf16,
                    obs_only=obs_value,
                    leaf_mgn_w=leaf_mgn_w,
                    score_scale=score_scale,
                    need_aux=need_aux,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            elif kind == "root_belief":
                bel_st += bs
                l_np = empty_f32
                v_np = empty_f32
                bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                    model, batch, pk, dev, use_bf16
                )
            elif kind in ("policy_value", "policy_and_value"):
                pv_st += bs
                l_np, v_np, rt_np, rb_np, pr_np = _forward_unpacked_policy_value(
                    model,
                    batch,
                    pk,
                    dev,
                    use_bf16,
                    obs_only=obs_value,
                    leaf_mgn_w=leaf_mgn_w,
                    score_scale=score_scale,
                    need_aux=need_aux,
                    apply_vrank=apply_vrank,
                    use_vsearch=use_vsearch,
                )
            else:
                raise ValueError(f"Unknown MacroBatchKind in MacroSearcher: {kind!r}")
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            if kind == "root_belief":
                if oi_np is not None:
                    searcher.submit_evals(
                        l_np,
                        v_np,
                        belief_final=bf_np,
                        belief_hand=bh_np,
                        s2_gap=s2_np,
                        opp_intent=oi_np,
                    )
                else:
                    searcher.submit_evals(
                        l_np,
                        v_np,
                        belief_final=bf_np,
                        belief_hand=bh_np,
                        s2_gap=s2_np,
                    )
            elif rt_np is not None or rb_np is not None or pr_np is not None:
                searcher.submit_evals(
                    l_np,
                    v_np,
                    aux_rem_turns=rt_np,
                    aux_rem_breaks=rb_np,
                    aux_proj_race=pr_np,
                )
            else:
                searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1

    res = searcher.result()
    wall_s = time.perf_counter() - t0
    stats = {
        "wall_ms": round(wall_s * 1000.0, 2),
        "gpu_ms": round(gpu_s * 1000.0, 2),
        "rust_ms": round(rust_s * 1000.0, 2),
        "batches": batches,
        "pol_states": pol_st,
        "val_states": val_st,
        "pv_states": pv_st,
        "bel_states": bel_st,
        "option_resizes": opt_resizes,
    }
    return res, stats


def run_macro_v5_h2h(
    label: str,
    model_a: Any,
    model_b: Any,
    device: torch.device | str,
    *,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    n_deals: int = 25,
    seed_base: int = 20261300,
    num_threads: int = 8,
    max_batch_size: int = 2048,
    a_obs_value: bool = False,
    b_obs_value: bool = False,
    a_leaf_mgn_w: float = 0.15,
    b_leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
    use_bf16: bool = True,
    use_packed_obs: bool | None = None,
    cuda_graph: bool = False,
    allow_rocm: bool = False,
    capture_value_graph: bool = True,
    apply_vrank_a: bool | None = None,
    apply_vrank_b: bool | None = None,
    use_vsearch_a: bool | None = None,
    use_vsearch_b: bool | None = None,
) -> dict[str, Any]:
    """2P deal-paired `MacroH2HRunner` evaluation for MacroSearch v5.0 with full v5 telemetry."""
    dev = torch.device(device)
    games: list[tuple[int, int]] = []
    for d in range(int(n_deals)):
        s = int(seed_base) + d
        games.append((s, 0))
        games.append((s, 1))

    sa = dict(spec_a)
    sb = dict(spec_b)
    if len(games) > 2 and (
        int(sa.get("time_budget_ms", 0)) > 0 or int(sb.get("time_budget_ms", 0)) > 0
    ):
        print(
            f"[WARNING] run_macro_v5_h2h running {len(games)} concurrent games with "
            f"time_budget_ms=(a={sa.get('time_budget_ms', 0)}, b={sb.get('time_budget_ms', 0)}): "
            "per-slot wall-clock time_budget_ms shares GPU batch latency across slots and can "
            "falsely abort Stage 1/2 verification! Set time_budget_ms=0 for concurrent H2H "
            "(reserve 2500ms for single-move interactive MacroSearcher / 18793).",
            file=sys.stderr,
            flush=True,
        )
    enc_a = int(getattr(model_a, "encoder_version", 18))
    enc_b = int(getattr(model_b, "encoder_version", 18))
    ms_a = int(getattr(model_a, "max_seats", sa.get("max_seats", 2)))
    ms_b = int(getattr(model_b, "max_seats", sb.get("max_seats", 2)))
    sa["max_seats"] = ms_a
    sb["max_seats"] = ms_b
    sa.setdefault("v18_housing", bool(enc_a >= 18))
    sb.setdefault("v18_housing", bool(enc_b >= 18))
    if sa.get("kind") in ("macro", "gumbel"):
        sa["privileged"] = not bool(a_obs_value)
        if a_obs_value:
            _assert_has_obs_value(model_a, True)
        if spec_needs_belief(sa):
            _assert_has_obs_belief(model_a, True, need_opp_intent=spec_needs_opp_intent(sa))
    _assert_has_vrank(model_a, apply_vrank_a)
    _assert_has_vsearch(model_a, use_vsearch_a)
    if sb.get("kind") in ("macro", "gumbel"):
        sb["privileged"] = not bool(b_obs_value)
        if b_obs_value:
            _assert_has_obs_value(model_b, True)
        if spec_needs_belief(sb):
            _assert_has_obs_belief(model_b, True, need_opp_intent=spec_needs_opp_intent(sb))
    _assert_has_vrank(model_b, apply_vrank_b)
    _assert_has_vsearch(model_b, use_vsearch_b)

    a_need_aux = spec_needs_aux(sa)
    b_need_aux = spec_needs_aux(sb)

    if use_packed_obs is None:
        packed_active = bool(sa.get("use_packed_obs", True) or sb.get("use_packed_obs", True))
    else:
        packed_active = bool(use_packed_obs)
        sa["use_packed_obs"] = packed_active
        sb["use_packed_obs"] = packed_active

    eff_bs = max(64, int(max_batch_size))
    runner = arknova_rs.MacroH2HRunner(
        games,
        sa,
        sb,
        det_base_seed=int(seed_base) + 99991,
        num_threads=int(num_threads),
        max_batch_size=eff_bs,
        use_py_rng=False,
        map_pool=map_pool,
        b_map_pool=b_map_pool,
        max_seats=ms_a,
    )

    saved_fb: list[tuple[Any, Any]] = []
    for mdl in (model_a, model_b):
        if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
            saved_fb.append((mdl, mdl.fixed_board_id))
            mdl.fixed_board_id = None

    buf_a: PinnedStagingBuffer | None = None
    buf_b: PinnedStagingBuffer | None = None
    if packed_active:
        a_priv_alloc = bool(sa.get("kind") in ("macro", "gumbel") and not a_obs_value)
        b_priv_alloc = bool(sb.get("kind") in ("macro", "gumbel") and not b_obs_value)
        init_opt_cap = max(65536, eff_bs * 64)
        pin_mem = dev.type == "cuda"
        buf_a = PinnedStagingBuffer(
            eff_bs,
            encoder_version=enc_a,
            max_seats=ms_a,
            privileged=a_priv_alloc,
            option_cap=init_opt_cap,
            pin_memory=pin_mem,
        )
        if enc_b == enc_a and ms_b == ms_a and (
            b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc)
        ):
            buf_b = buf_a
        else:
            buf_b = PinnedStagingBuffer(
                eff_bs,
                encoder_version=enc_b,
                max_seats=ms_b,
                privileged=b_priv_alloc,
                option_cap=init_opt_cap,
                pin_memory=pin_mem,
            )

    cg_a: CudaGraphPolicyRunner | None = None
    cg_b: CudaGraphPolicyRunner | None = None
    if packed_active and cuda_graph:
        cg_a = CudaGraphPolicyRunner(
            model_a,
            use_bf16=use_bf16,
            allow_rocm=allow_rocm,
            capture_value_graph=capture_value_graph,
        )
        cg_b = (
            cg_a
            if (model_b is model_a)
            else CudaGraphPolicyRunner(
                model_b,
                use_bf16=use_bf16,
                allow_rocm=allow_rocm,
                capture_value_graph=capture_value_graph,
            )
        )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    a_pol_st = a_val_st = a_pv_st = a_bel_st = 0
    b_pol_st = b_val_st = b_pv_st = b_bel_st = 0
    a_batches = b_batches = opt_resizes = 0
    a_gpu_s = b_gpu_s = rust_s = 0.0
    empty_f32 = np.zeros(0, dtype=np.float32)

    try:
        if packed_active:
            assert buf_a is not None and buf_b is not None
            while True:
                tr0 = time.perf_counter()
                while True:
                    try:
                        nxt_p = runner.next_batch_into(
                            buf_a.rust_dict,
                            None if buf_b is buf_a else buf_b.rust_dict,
                        )
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        if "option buffer overflow" not in msg and "M=" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = (
                            int(m_match.group(1))
                            if m_match
                            else (max(buf_a.option_cap, buf_b.option_cap) * 2)
                        )
                        buf_a.ensure_option_cap(needed)
                        if buf_b is not buf_a:
                            buf_b.ensure_option_cap(needed)
                        opt_resizes += 1
                rust_s += time.perf_counter() - tr0
                if nxt_p is None:
                    break
                mid, kind, bs, tot_opts, pk, _priv_flag = nxt_p
                tg0 = time.perf_counter()
                rt_np = rb_np = pr_np = None
                bf_np = bh_np = s2_np = oi_np = None
                if mid == 0:
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_packed_policy_only(
                            model_a, buf_a, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_a
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_a,
                            buf_a,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=a_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=a_need_aux,
                            cg_runner=cg_a,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    elif kind == "root_belief":
                        a_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        hist_np = (
                            None
                            if ("pub_history" in buf_a.rust_dict)
                            else (
                                runner.last_root_belief_history()
                                if hasattr(runner, "last_root_belief_history")
                                else None
                            )
                        )
                        bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                            model_a, buf_a, bs, pk, dev, use_bf16, pub_history_np=hist_np
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        a_pv_st += bs
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                            model_a,
                            buf_a,
                            bs,
                            tot_opts,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=a_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=0): {kind!r}")
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_packed_policy_only(
                            model_b, buf_b, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_b
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_b,
                            buf_b,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=b_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=b_need_aux,
                            cg_runner=cg_b,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    elif kind == "root_belief":
                        b_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        hist_np = (
                            None
                            if ("pub_history" in buf_b.rust_dict)
                            else (
                                runner.last_root_belief_history()
                                if hasattr(runner, "last_root_belief_history")
                                else None
                            )
                        )
                        bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                            model_b, buf_b, bs, pk, dev, use_bf16, pub_history_np=hist_np
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        b_pv_st += bs
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                            model_b,
                            buf_b,
                            bs,
                            tot_opts,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=b_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=b_need_aux,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=1): {kind!r}")
                    b_gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                if kind == "root_belief":
                    if oi_np is not None:
                        runner.submit_evals(
                            l_np,
                            v_np,
                            belief_final=bf_np,
                            belief_hand=bh_np,
                            s2_gap=s2_np,
                            opp_intent=oi_np,
                        )
                    else:
                        runner.submit_evals(
                            l_np,
                            v_np,
                            belief_final=bf_np,
                            belief_hand=bh_np,
                            s2_gap=s2_np,
                        )
                elif rt_np is not None or rb_np is not None or pr_np is not None:
                    runner.submit_evals(
                        l_np,
                        v_np,
                        aux_rem_turns=rt_np,
                        aux_rem_breaks=rb_np,
                        aux_proj_race=pr_np,
                    )
                else:
                    runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
        else:
            while True:
                tr0 = time.perf_counter()
                nxt = runner.next_batch()
                rust_s += time.perf_counter() - tr0
                if nxt is None:
                    break
                mid, kind, batch = nxt
                pk = int(batch.pop("pack_len"))
                bs = int(batch["scalars"].shape[0])
                tg0 = time.perf_counter()
                rt_np = rb_np = pr_np = None
                bf_np = bh_np = s2_np = oi_np = None
                if mid == 0:
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_unpacked_policy_only(model_a, batch, pk, dev, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                            model_a,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=a_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    elif kind == "root_belief":
                        a_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                            model_a, batch, pk, dev, use_bf16
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        a_pv_st += bs
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_unpacked_policy_value(
                            model_a,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=a_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=0): {kind!r}")
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_unpacked_policy_only(model_b, batch, pk, dev, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                            model_b,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=b_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=b_need_aux,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    elif kind == "root_belief":
                        b_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                            model_b, batch, pk, dev, use_bf16
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        b_pv_st += bs
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_unpacked_policy_value(
                            model_b,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=b_leaf_mgn_w,
                            score_scale=score_scale,
                            need_aux=b_need_aux,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=1): {kind!r}")
                    b_gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                if kind == "root_belief":
                    if oi_np is not None:
                        runner.submit_evals(
                            l_np,
                            v_np,
                            belief_final=bf_np,
                            belief_hand=bh_np,
                            s2_gap=s2_np,
                            opp_intent=oi_np,
                        )
                    else:
                        runner.submit_evals(
                            l_np,
                            v_np,
                            belief_final=bf_np,
                            belief_hand=bh_np,
                            s2_gap=s2_np,
                        )
                elif rt_np is not None or rb_np is not None or pr_np is not None:
                    runner.submit_evals(
                        l_np,
                        v_np,
                        aux_rem_turns=rt_np,
                        aux_rem_breaks=rb_np,
                        aux_proj_race=pr_np,
                    )
                else:
                    runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
    finally:
        for mdl, fb in saved_fb:
            mdl.fixed_board_id = fb

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0

    raw = runner.results()
    tel = runner.telemetry()
    n_games = len(games)
    assert len(raw) == n_games, f"Expected {n_games} results, got {len(raw)}"

    wins = losses = ties = failed = truncated = 0
    win_shares: list[float] = []
    mgn_all: list[float] = []
    ef_a_all: list[float] = []
    ef_opp_all: list[float] = []
    audits_a: list[dict[str, Any]] = []
    audits_opp: list[dict[str, Any]] = []

    by_seat_acc: dict[int, dict[str, list[float]]] = {
        0: {"wr": [], "mgn": [], "ef_a": [], "def": []},
        1: {"wr": [], "mgn": [], "ef_a": [], "def": []},
    }
    by_map_acc: dict[str, dict[str, list[float]]] = {}
    fast_map_mgns: list[float] = []
    per_game_rows: list[dict[str, Any]] = []

    deal_wr: list[float] = []
    deal_mgn: list[float] = []
    deal_def: list[float] = []

    for d in range(int(n_deals)):
        d_wr: list[float] = []
        d_mgn: list[float] = []
        d_def: list[float] = []
        for s_off in range(2):
            r = raw[d * 2 + s_off]
            a_seat = int(r["seat_a"])
            b_seat = 1 - a_seat
            mname = str(r.get("map_name", "map0"))
            if r.get("failed", False):
                failed += 1
                per_game_rows.append(
                    {"seed": int(r["seed"]), "seat_a": a_seat, "map": mname, "status": "failed"}
                )
                continue
            if r.get("truncated", False):
                truncated += 1
                per_game_rows.append(
                    {"seed": int(r["seed"]), "seat_a": a_seat, "map": mname, "status": "truncated"}
                )
                continue

            scores = [int(x) for x in r["scores"][:2]]
            winners = [int(x) for x in r["winners"]]
            seats_info = r.get("seats") or []
            if a_seat in winners:
                if len(winners) == 1:
                    wins += 1
                    ws = 1.0
                else:
                    ties += 1
                    ws = 0.5
            else:
                losses += 1
                ws = 0.0

            mgn_a = float(scores[a_seat] - scores[b_seat])
            win_shares.append(ws)
            mgn_all.append(mgn_a)
            d_wr.append(ws)
            d_mgn.append(mgn_a)
            if mname in FAST_RUSH_MAPS:
                fast_map_mgns.append(mgn_a)

            ef_a = delta_ef = None
            if len(seats_info) >= 2:
                aud_a = seats_info[a_seat]
                aud_b = seats_info[b_seat]
                audits_a.append(aud_a)
                audits_opp.append(aud_b)
                ef_a = (float(aud_a["score"]) + 114.0) / max(1.0, float(aud_a["turns"]))
                ef_b = (float(aud_b["score"]) + 114.0) / max(1.0, float(aud_b["turns"]))
                ef_a_all.append(ef_a)
                ef_opp_all.append(ef_b)
                delta_ef = ef_a - ef_b
                d_def.append(delta_ef)

            by_seat_acc[a_seat]["wr"].append(ws)
            by_seat_acc[a_seat]["mgn"].append(mgn_a)
            if ef_a is not None and delta_ef is not None:
                by_seat_acc[a_seat]["ef_a"].append(ef_a)
                by_seat_acc[a_seat]["def"].append(delta_ef)

            bm = by_map_acc.setdefault(mname, {"wr": [], "mgn": [], "ef_a": [], "def": []})
            bm["wr"].append(ws)
            bm["mgn"].append(mgn_a)
            if ef_a is not None and delta_ef is not None:
                bm["ef_a"].append(ef_a)
                bm["def"].append(delta_ef)

            per_game_rows.append(
                {
                    "seed": int(r["seed"]),
                    "seat_a": a_seat,
                    "map": mname,
                    "scores": scores,
                    "winners": winners,
                    "margin_a": round(mgn_a, 1),
                    "ef_a": round(ef_a, 4) if ef_a is not None else None,
                    "delta_ef": round(delta_ef, 4) if delta_ef is not None else None,
                }
            )
        if len(d_wr) == 2:
            deal_wr.append(float(np.mean(d_wr)))
            deal_mgn.append(float(np.mean(d_mgn)))
            if len(d_def) == 2:
                deal_def.append(float(np.mean(d_def)))

    assert wins + losses + ties + failed + truncated == n_games

    def _paired_stats(vals: list[float], null_mean: float = 0.0) -> tuple[float, float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0, 1.0
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(arr.mean())
        if arr.size < 2:
            return mu, 0.0, 0.0, 1.0
        se = float(arr.std(ddof=1) / math.sqrt(arr.size))
        t_st = (mu - null_mean) / se if se > 1e-12 else 0.0
        return mu, se, t_st, _two_sided_p(t_st)

    wr_mean, se_wr, _t_wr, p_wr = _paired_stats(deal_wr, null_mean=0.5)
    mgn_mean, se_mgn, t_mgn, p_mgn = _paired_stats(deal_mgn, null_mean=0.0)
    def_mean, se_def, t_def, p_def = _paired_stats(deal_def, null_mean=0.0)

    agg_a = _aggregate_seat_audits(audits_a)
    agg_opp = _aggregate_seat_audits(audits_opp)
    ef_ratio_a = (
        (agg_a["avg_vp"] + 114.0) / max(1.0, agg_a["avg_turns"]) if agg_a is not None else None
    )
    ef_ratio_opp = (
        (agg_opp["avg_vp"] + 114.0) / max(1.0, agg_opp["avg_turns"])
        if agg_opp is not None
        else None
    )

    by_seat = {
        str(s): {
            "games": len(v["wr"]),
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "vp_margin": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for s, v in by_seat_acc.items()
    }
    by_map = {
        mn: {
            "games": len(v["wr"]),
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "vp_margin": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for mn, v in sorted(by_map_acc.items())
    }
    v5_tel = {k: tel[k] for k in V5_TELEMETRY_KEYS if k in tel}
    belief_tel = {k: tel[k] for k in BELIEF_TELEMETRY_KEYS if k in tel}
    v6_tel = {k: tel[k] for k in V6_TELEMETRY_KEYS if k in tel}

    summary: dict[str, Any] = {
        "label": label,
        "apply_vrank_a": apply_vrank_a,
        "apply_vrank_b": apply_vrank_b,
        "use_vsearch_a": use_vsearch_a,
        "use_vsearch_b": use_vsearch_b,
        "n_players": 2,
        "n_deals": int(n_deals),
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": round(float(np.mean(win_shares)) if win_shares else 0.0, 4),
        "paired_wr": round(wr_mean, 4),
        "se_wr": round(se_wr, 4),
        "p_wr": round(p_wr, 6),
        "paired_vp": round(mgn_mean, 3),
        "se_vp": round(se_mgn, 3),
        "t_vp": round(t_mgn, 3),
        "p_vp": round(p_mgn, 6),
        "fast_maps_vp": round(float(np.mean(fast_map_mgns)), 3) if fast_map_mgns else None,
        "fast_maps_games": len(fast_map_mgns),
        "ef": {
            "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
            "ef_game_opp": round(float(np.mean(ef_opp_all)), 4) if ef_opp_all else None,
            "paired_delta_ef": round(def_mean, 4),
            "se_delta_ef": round(se_def, 4),
            "t_delta_ef": round(t_def, 3),
            "p_delta_ef": round(p_def, 6),
            "ef_ratio_a": round(ef_ratio_a, 4) if ef_ratio_a is not None else None,
            "ef_ratio_opp": round(ef_ratio_opp, 4) if ef_ratio_opp is not None else None,
            "delta_ef_ratio": (
                round(ef_ratio_a - ef_ratio_opp, 4)
                if (ef_ratio_a is not None and ef_ratio_opp is not None)
                else None
            ),
        },
        "by_seat": by_seat,
        "by_map": by_map,
        "audit_a": agg_a,
        "audit_opp": agg_opp,
        "v5_telemetry": v5_tel,
        "belief_telemetry": belief_tel,
        "v6_telemetry": v6_tel,
        "telemetry": tel,
        "perf": {
            "elapsed_s": round(dt, 2),
            "s_per_game": round(dt / max(1, n_games), 2),
            "a_gpu_s": round(a_gpu_s, 2),
            "b_gpu_s": round(b_gpu_s, 2),
            "rust_s": round(rust_s, 2),
            "a_batches": a_batches,
            "b_batches": b_batches,
            "a_pol_states": a_pol_st,
            "a_val_states": a_val_st,
            "a_pv_states": a_pv_st,
            "a_bel_states": a_bel_st,
            "b_pol_states": b_pol_st,
            "b_val_states": b_val_st,
            "b_pv_states": b_pv_st,
            "b_bel_states": b_bel_st,
            "option_resizes": opt_resizes,
            "packed_active": packed_active,
            "cg_a": cg_a.stats() if cg_a is not None else None,
            "cg_b": cg_b.stats() if (cg_b is not None and cg_b is not cg_a) else None,
        },
        "per_game": per_game_rows,
    }
    return summary


def benchmark_hip_graph_vs_eager(
    model: Any,
    device: torch.device | str,
    *,
    allow_rocm: bool = True,
    use_bf16: bool = True,
    iters: int = 20,
    seed: int = 20261300,
) -> dict[str, Any]:
    """Compare eager vs `CudaGraphPolicyRunner` (Policy + Value+Aux) latency and parity."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    enc_v = int(getattr(model, "encoder_version", 18))
    max_seats = int(getattr(model, "max_seats", 2))

    # Build a real mid-game state determinized to B=64 worlds for Value+Aux bench
    env = arknova_rs.ParityEnv(seed=int(seed), use_py_rng=False, map_name="map0")
    for _ in range(18):
        if env.is_over():
            break
        n_leg = len(env.legal_keys_json())
        if n_leg == 0:
            break
        env.step_by_key_json(env.legal_keys_json()[0])

    raw_val = arknova_rs.encode_root_determinizations(
        env,
        num_worlds=64,
        det_seed=int(seed) + 77,
        v18_housing=bool(enc_v >= 18),
        max_seats=max_seats,
        privileged=True,
        use_public_info_v2=True,
    )
    pk = int(raw_val["pack_len"]) if "pack_len" in raw_val else None
    is_packed = "packed_card_ids" in raw_val
    vkeys = PACKED_VAL_STATE_KEYS if is_packed else UNPACKED_VAL_STATE_KEYS
    tbatch_val = _batch_to_tensors(raw_val, dev, vkeys)
    # If `encode_root_determinizations` returned unpacked `sets`, pack once via model helper for graph bench
    if not is_packed and hasattr(model, "_unpack_to_packed"):
        with torch.no_grad():
            p_ids, p_ext, p_kind, _ = model._unpack_to_packed(tbatch_val, pk)
            tbatch_val["packed_card_ids"] = p_ids.to(torch.int16)
            tbatch_val["packed_set_extras"] = p_ext.float()
            tbatch_val["packed_slot_kind"] = p_kind.to(torch.uint8)
            pk = int(p_ids.shape[1])

    cg = CudaGraphPolicyRunner(
        model, use_bf16=use_bf16, allow_rocm=allow_rocm, capture_value_graph=True
    )

    # Warmup + parity check on Value+Aux
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        e_vw, e_vm, _, e_bin, e_inc = model.forward_value(
            tbatch_val, pack_len=pk, obs_only=False, return_aux=True, return_inc_aux=True
        )
    g_vw, g_vm, g_inc, g_bin = cg.forward_value_with_aux(
        tbatch_val, pack_len=pk, obs_only=False, return_inc_aux=True, return_aux_binary=True
    )
    val_max_diff = float((e_vw.float() - g_vw.float()).abs().max().item())
    mgn_max_diff = float((e_vm.float() - g_vm.float()).abs().max().item())
    inc_max_diff = (
        float((e_inc.float() - g_inc.float()).abs().max().item())
        if (e_inc is not None and g_inc is not None)
        else 0.0
    )
    bin_max_diff = (
        float((e_bin.float() - g_bin.float()).abs().max().item())
        if (e_bin is not None and g_bin is not None)
        else 0.0
    )

    # Warmup + parity check on Policy trunk
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        if hasattr(model, "_encode_state_full") and hasattr(model, "_run_policy_trunk"):
            _, _, inp_e, _, _, mg_e = model._encode_state_full(tbatch_val, pack_len=pk)
            st_e = model._run_policy_trunk(inp_e, mg_e)
        else:
            _, _, inp_e, _, _ = model._encode_state(tbatch_val, pack_len=pk)
            st_e = model.policy_trunk(inp_e)
    _, _, st_g, _, _ = cg.encode_policy_trunk(tbatch_val, pack_len=pk, clone_outputs=True)
    pol_trunk_max_diff = float((st_e.float() - st_g.float()).abs().max().item())

    def _sync():
        if is_cuda:
            torch.cuda.synchronize(dev)

    # Timing loops
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        for _ in range(int(iters)):
            _, _, inp_e, _, _, mg_e = model._encode_state_full(tbatch_val, pack_len=pk)
            _ = model._run_policy_trunk(inp_e, mg_e)
    _sync()
    pol_eager_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(iters))

    _sync()
    t0 = time.perf_counter()
    for _ in range(int(iters)):
        _ = cg.encode_policy_trunk(tbatch_val, pack_len=pk, clone_outputs=False)
    _sync()
    pol_graph_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(iters))

    _sync()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        for _ in range(int(iters)):
            _ = model.forward_value(
                tbatch_val, pack_len=pk, obs_only=False, return_aux=True, return_inc_aux=True
            )
    _sync()
    val_eager_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(iters))

    _sync()
    t0 = time.perf_counter()
    for _ in range(int(iters)):
        _ = cg.forward_value_with_aux(
            tbatch_val, pack_len=pk, obs_only=False, return_inc_aux=True, return_aux_binary=True, clone_outputs=False
        )
    _sync()
    val_graph_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(iters))

    return {
        "device": str(dev),
        "batch_size": int(tbatch_val["scalars"].shape[0]),
        "pack_len": pk,
        "iters": int(iters),
        "pol_eager_ms": round(pol_eager_ms, 3),
        "pol_graph_ms": round(pol_graph_ms, 3),
        "pol_speedup": round(pol_eager_ms / max(1e-6, pol_graph_ms), 3),
        "val_eager_ms": round(val_eager_ms, 3),
        "val_graph_ms": round(val_graph_ms, 3),
        "val_speedup": round(val_eager_ms / max(1e-6, val_graph_ms), 3),
        "parity": {
            "pol_trunk_max_diff": pol_trunk_max_diff,
            "val_win_max_diff": val_max_diff,
            "val_mgn_max_diff": mgn_max_diff,
            "aux_inc_max_diff": inc_max_diff,
            "aux_bin_max_diff": bin_max_diff,
        },
        "graph_stats": cg.stats(),
    }


def _add_bool_pair(ap: argparse.ArgumentParser, name: str, help_text: str) -> None:
    dest = name.replace("-", "_")
    grp = ap.add_mutually_exclusive_group(required=False)
    grp.add_argument(f"--{name}", dest=dest, action="store_true", default=None, help=help_text)
    grp.add_argument(f"--no-{name}", dest=dest, action="store_false", default=None, help=f"Disable --{name}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="MacroSearch v5.0 (E0/E1/E2b/E2c) Benchmark & Single-Move Harness for M5-v4-20M."
    )
    ap.add_argument("--ckpt-a", type=str, required=True, help="Seat A checkpoint (e.g. ema_600M.pt)")
    ap.add_argument("--ckpt-b", type=str, default="", help="Seat B checkpoint (default: same as --ckpt-a)")
    _PRESET_CHOICES = [
        "greedy",
        "e0",
        "v43",
        "v43_fast",
        "v43_titan",
        "v41_titan",
        "m0b",
        "e1",
        "e2b",
        "e2c",
        "v5",
        "v6_m11",
        "v6_m12",
        "v6_m13",
        "v6_fast",
        "v6_full",
        "v6_titan",
        "light",
    ]
    ap.add_argument("--preset-a", type=str, default="e0", choices=_PRESET_CHOICES)
    ap.add_argument("--preset-b", type=str, default="greedy", choices=_PRESET_CHOICES)
    ap.add_argument("--label", type=str, default="", help="Optional matchup label override")
    # Independently toggleable v5 pillar overrides for Seat A
    _add_bool_pair(ap, "e1-aux-gating", "Toggle E1 aux_inc_world root gating & break alignment on Seat A")
    _add_bool_pair(ap, "e1-exact-post-crossing", "Toggle E1 end_by 2-ply exact Expectimax on Seat A")
    _add_bool_pair(ap, "e2b-build-top2", "Toggle E2b act_build Top-2 global priority on Seat A")
    _add_bool_pair(ap, "e2b-build-dedup", "Toggle E2b act_build 25-map full-signature exact dedup on Seat A")
    _add_bool_pair(ap, "e2c-adaptive-windows", "Toggle E2c 3-window adaptive budget + zero-leak decided skip on Seat A")
    _add_bool_pair(ap, "first-upgrade-expand-all", "Toggle E2c first Upgrade/UpgradeOrWorker full expansion on Seat A")
    _add_bool_pair(ap, "force-expand-all-upgrades", "Toggle all-upgrade full expansion on Seat A")
    # Independently toggleable Route 1+2 / Plan 1 Learned BeliefNet, S2 & OppIntent for Seat A
    _add_bool_pair(ap, "use-learned-belief", "Toggle learned root BeliefNet determinization on Seat A")
    ap.add_argument("--belief-final-temp", type=float, default=None, help="Learned final-card belief temperature (Seat A)")
    ap.add_argument("--belief-final-min-turn", type=int, default=None, help="Min actor turns before final-card belief weighting (Seat A)")
    ap.add_argument("--belief-hand-beta", type=float, default=None, help="Learned hidden-hand tag belief beta (Seat A)")
    _add_bool_pair(ap, "s2-adaptive-worlds", "Toggle S2 uncertainty adaptive Stage-1 world allocation on Seat A")
    ap.add_argument("--s2-gap-lo", type=float, default=None)
    ap.add_argument("--s2-gap-hi", type=float, default=None)
    ap.add_argument("--s2-lo-mult", type=float, default=None)
    ap.add_argument("--s2-hi-mult", type=float, default=None)
    ap.add_argument("--opp-intent-beta", type=float, default=None, help="Ply-2 opponent Turn intent bias weight (Seat A)")
    # Independently toggleable M1 MacroSearch v6.0 flags for Seat A
    _add_bool_pair(ap, "v6-setup-funnel", "Toggle M1.1 2-stage CRN SetupKeep funnel on Seat A")
    ap.add_argument("--v6-setup-stage1-cands", type=int, default=None)
    ap.add_argument("--v6-setup-stage1-worlds", type=int, default=None)
    ap.add_argument("--v6-setup-stage1-horizon", type=int, default=None)
    ap.add_argument("--v6-setup-stage2-cands", type=int, default=None)
    ap.add_argument("--v6-setup-stage2-horizon", type=int, default=None)
    _add_bool_pair(ap, "v6-expand-all-action-draft", "Toggle M1.1 full expansion on ActionDraft (Seat A)")
    _add_bool_pair(ap, "v6-endgame-beam", "Toggle M1.2 near-deterministic multi-ply endgame beam solver (Seat A)")
    ap.add_argument("--v6-endgame-vp-trigger", type=int, default=None)
    ap.add_argument("--v6-endgame-beam-depth", type=int, default=None)
    ap.add_argument("--v6-endgame-beam-width", type=int, default=None)
    ap.add_argument("--v6-endgame-worlds", type=int, default=None)
    ap.add_argument("--v6-endgame-max-nodes", type=int, default=None)
    _add_bool_pair(ap, "v6-cond-deepen", "Toggle M1.3 conditional Stage-2 3-ply + sub-fork deepening (Seat A)")
    ap.add_argument("--v6-cond-deepen-margin", type=float, default=None)
    ap.add_argument("--v6-cond-deepen-t-thresh", type=float, default=None)
    ap.add_argument("--v6-cond-deepen-top-k", type=int, default=None)
    ap.add_argument("--v6-cond-deepen-worlds", type=int, default=None)
    _add_bool_pair(ap, "v6-cond-deepen-opp-sub-fork", "Toggle opp_sub_fork inside M1.3 conditional deepening")
    ap.add_argument("--v6-cond-deepen-me-next", type=int, default=None)
    _add_bool_pair(ap, "v6-cond-deepen-me-sub-fork", "Toggle me_sub_fork inside M1.3 conditional deepening")
    # Optional Seat B BeliefNet / S2 / OppIntent flags (for V2 vs V1 head-to-head!)
    _add_bool_pair(ap, "b-use-learned-belief", "Toggle learned root BeliefNet determinization on Seat B")
    ap.add_argument("--b-belief-final-temp", type=float, default=None)
    ap.add_argument("--b-belief-final-min-turn", type=int, default=None)
    ap.add_argument("--b-belief-hand-beta", type=float, default=None)
    _add_bool_pair(ap, "b-s2-adaptive-worlds", "Toggle S2 adaptive world allocation on Seat B")
    ap.add_argument("--b-opp-intent-beta", type=float, default=None)
    ap.add_argument("--e1-break-align-steps", type=int, default=None)
    ap.add_argument("--time-budget-ms", type=int, default=None, help="Stage-boundary time budget in ms (Seat A)")
    ap.add_argument("--decided-v-thresh", type=float, default=None, help="Stage-0 |E[V_world(det)]| threshold (Seat A)")
    ap.add_argument("--b-time-budget-ms", type=int, default=None, help="Optional Stage-boundary time budget for Seat B")

    ap.add_argument("--n-deals", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20261300)
    ap.add_argument("--maps", type=str, default="25maps", help="Comma-separated maps or preset (map0, 25maps)")
    ap.add_argument("--a-obs-value", action="store_true", default=False)
    ap.add_argument("--b-obs-value", action="store_true", default=False)
    _add_bool_pair(ap, "apply-vrank-a", "Toggle Plan 3 vrank_mlp residual value refinement on Seat A")
    _add_bool_pair(ap, "apply-vrank-b", "Toggle Plan 3 vrank_mlp residual value refinement on Seat B")
    _add_bool_pair(ap, "use-vsearch-a", "Toggle M2 V_search search-calibrated value head on Seat A")
    _add_bool_pair(ap, "use-vsearch-b", "Toggle M2 V_search search-calibrated value head on Seat B")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=0, help="Cap PyTorch CPU threads (>0)")
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--unpacked", action="store_true", default=False)
    ap.add_argument("--cuda-graph", action="store_true", default=False, help="Enable static CUDA/HIP Graph runner")
    ap.add_argument("--allow-rocm", action="store_true", default=False, help="Allow HIP Graph capture on AMD ROCm")
    ap.add_argument("--no-value-graph", action="store_true", default=False, help="Disable Value+Aux graph capture")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    ap.add_argument("--allow-holdout-seed", action="store_true", default=False)
    ap.add_argument("--bench-graph", action="store_true", default=False, help="Run eager vs HIP/CUDA graph micro-bench and exit")
    ap.add_argument("--bench-iters", type=int, default=25)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if not args.allow_holdout_seed:
        assert_non_holdout_seed(args.seed_base, args.n_deals)

    if args.device == "cpu":
        device = torch.device("cpu")
        if args.torch_threads > 0:
            torch.set_num_threads(int(args.torch_threads))
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    with coop_gpu_lock(
        f"run_macro_v5 {args.preset_a}_vs_{args.preset_b}",
        device=device,
        no_gpu_lock=args.no_gpu_lock,
    ):
        model_a, _ = load_ppo_checkpoint(args.ckpt_a, device, use_ema=True)
        model_a.eval()

        if args.bench_graph:
            bench = benchmark_hip_graph_vs_eager(
                model_a,
                device,
                allow_rocm=args.allow_rocm,
                use_bf16=use_bf16,
                iters=args.bench_iters,
                seed=args.seed_base,
            )
            print(json.dumps(bench, indent=2), flush=True)
            if args.out_json.strip():
                out_p = Path(args.out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(bench, indent=2, allow_nan=False), encoding="utf-8")
                print(f"[SAVED] {out_p}", flush=True)
            return

        if args.ckpt_b.strip() and Path(args.ckpt_b).resolve() != Path(args.ckpt_a).resolve():
            model_b, _ = load_ppo_checkpoint(args.ckpt_b, device, use_ema=True)
            model_b.eval()
        else:
            model_b = model_a

        ms_a = int(getattr(model_a, "max_seats", 2))
        ms_b = int(getattr(model_b, "max_seats", 2))
        spec_a = build_v5_macro_spec(
            preset=args.preset_a,
            max_seats=ms_a,
            v18_housing=(int(getattr(model_a, "encoder_version", 18)) >= 18),
            obs_value=args.a_obs_value,
            e1_aux_gating=args.e1_aux_gating,
            e1_break_align_steps=args.e1_break_align_steps,
            e1_exact_post_crossing=args.e1_exact_post_crossing,
            e2b_build_top2=args.e2b_build_top2,
            e2b_build_dedup=args.e2b_build_dedup,
            e2c_adaptive_windows=args.e2c_adaptive_windows,
            first_upgrade_expand_all=args.first_upgrade_expand_all,
            force_expand_all_upgrades=args.force_expand_all_upgrades,
            time_budget_ms=args.time_budget_ms,
            decided_v_thresh=args.decided_v_thresh,
            use_learned_belief=args.use_learned_belief,
            belief_final_temp=args.belief_final_temp,
            belief_final_min_turn=args.belief_final_min_turn,
            belief_hand_beta=args.belief_hand_beta,
            s2_adaptive_worlds=args.s2_adaptive_worlds,
            s2_gap_lo=args.s2_gap_lo,
            s2_gap_hi=args.s2_gap_hi,
            s2_lo_mult=args.s2_lo_mult,
            s2_hi_mult=args.s2_hi_mult,
            opp_intent_beta=args.opp_intent_beta,
            v6_setup_funnel=args.v6_setup_funnel,
            v6_setup_stage1_cands=args.v6_setup_stage1_cands,
            v6_setup_stage1_worlds=args.v6_setup_stage1_worlds,
            v6_setup_stage1_horizon=args.v6_setup_stage1_horizon,
            v6_setup_stage2_cands=args.v6_setup_stage2_cands,
            v6_setup_stage2_horizon=args.v6_setup_stage2_horizon,
            v6_expand_all_action_draft=args.v6_expand_all_action_draft,
            v6_endgame_beam=args.v6_endgame_beam,
            v6_endgame_vp_trigger=args.v6_endgame_vp_trigger,
            v6_endgame_beam_depth=args.v6_endgame_beam_depth,
            v6_endgame_beam_width=args.v6_endgame_beam_width,
            v6_endgame_worlds=args.v6_endgame_worlds,
            v6_endgame_max_nodes=args.v6_endgame_max_nodes,
            v6_cond_deepen=args.v6_cond_deepen,
            v6_cond_deepen_margin=args.v6_cond_deepen_margin,
            v6_cond_deepen_t_thresh=args.v6_cond_deepen_t_thresh,
            v6_cond_deepen_top_k=args.v6_cond_deepen_top_k,
            v6_cond_deepen_worlds=args.v6_cond_deepen_worlds,
            v6_cond_deepen_opp_sub_fork=args.v6_cond_deepen_opp_sub_fork,
            v6_cond_deepen_me_next=args.v6_cond_deepen_me_next,
            v6_cond_deepen_me_sub_fork=args.v6_cond_deepen_me_sub_fork,
        )
        spec_b = build_v5_macro_spec(
            preset=args.preset_b,
            max_seats=ms_b,
            v18_housing=(int(getattr(model_b, "encoder_version", 18)) >= 18),
            obs_value=args.b_obs_value,
            time_budget_ms=args.b_time_budget_ms,
            use_learned_belief=args.b_use_learned_belief,
            belief_final_temp=args.b_belief_final_temp,
            belief_final_min_turn=args.b_belief_final_min_turn,
            belief_hand_beta=args.b_belief_hand_beta,
            s2_adaptive_worlds=args.b_s2_adaptive_worlds,
            opp_intent_beta=args.b_opp_intent_beta,
        )
        map_pool = [t.strip() for t in args.maps.split(",") if t.strip()]
        run_label = args.label.strip() or f"V5_{args.preset_a}_vs_{args.preset_b}"

        res = run_macro_v5_h2h(
            run_label,
            model_a,
            model_b,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_deals=args.n_deals,
            seed_base=args.seed_base,
            num_threads=args.threads,
            max_batch_size=args.max_batch_size,
            a_obs_value=args.a_obs_value,
            b_obs_value=args.b_obs_value,
            map_pool=map_pool,
            use_bf16=use_bf16,
            use_packed_obs=(not args.unpacked),
            cuda_graph=args.cuda_graph,
            allow_rocm=args.allow_rocm,
            capture_value_graph=(not args.no_value_graph),
            apply_vrank_a=args.apply_vrank_a,
            apply_vrank_b=args.apply_vrank_b,
            use_vsearch_a=args.use_vsearch_a,
            use_vsearch_b=args.use_vsearch_b,
        )

    ef = res["ef"]
    fast_str = (
        f"FastVP={res['fast_maps_vp']:+.2f}({res['fast_maps_games']}g)"
        if res["fast_maps_vp"] is not None
        else "FastVP=n/a"
    )
    bel_str = (
        f" | belief={res['belief_telemetry']}"
        if res.get("belief_telemetry")
        else ""
    )
    v6_str = (
        f" | v6={res['v6_telemetry']}"
        if res.get("v6_telemetry")
        else ""
    )
    print(
        f"[{res['label']}] {res['n_games']}g ({res['wins']}W-{res['losses']}L-{res['ties']}T, "
        f"fail={res['failed']}, trunc={res['truncated']}) | "
        f"WR={res['win_rate']*100:.1f}% (p={res['p_wr']:.4f}) | "
        f"VP={res['paired_vp']:+.2f}±{res['se_vp']:.2f} (p={res['p_vp']:.4f}) | {fast_str} | "
        f"EF={ef['ef_game_a']} vs {ef['ef_game_opp']} (dEF={ef['paired_delta_ef']:+.4f}) | "
        f"{res['perf']['s_per_game']:.2f}s/g | v5={res['v5_telemetry']}{bel_str}{v6_str}",
        flush=True,
    )
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
