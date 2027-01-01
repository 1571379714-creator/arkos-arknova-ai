#!/usr/bin/env python3
"""MacroSearch v5.0 (`E0 / E1 / E2b / E2c`) Search Harness, Single-Move Runner,
Zero-Leak Root Public Winrate Estimator, and HIP/CUDA Graph Micro-Benchmark.

Built exclusively for the isolated repo workspace (`_THIS_REPO`, e.g. `/root/arknova-rs-v6/`,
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
import concurrent.futures
import contextlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(__file__).resolve().parents[2]
_PY_EXT_DIR = Path(
    os.environ.get("ARKOS_RS_V22_PKG")
    or os.environ.get("ARKOS_RS_V20_PKG")
    or os.environ.get("ARKNOVA_RS_V20_PKG")
    or str(_THIS_REPO / "py_ext")
).resolve()
_DEFAULT_ORACLE_ROOT = (
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
    "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
    "research/python-marine-draft-20261114"
)
os.environ.setdefault("ARKNOVA_RS_ROOT", str(_THIS_REPO))
for _p in (
    os.environ.get("ARKNOVA_ORACLE_ROOT", _DEFAULT_ORACLE_ROOT),
    str(_THIS_REPO),
    str(_PY_EXT_DIR),
):
    if _p and os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import arknova_rs


def assert_isolated_arknova_rs() -> Path:
    """Guarantee `arknova_rs` is loaded strictly from `<_THIS_REPO>/py_ext`."""
    raw_file = getattr(arknova_rs, "__file__", "") or ""
    if not raw_file:
        raise RuntimeError(
            f"ISOLATION VIOLATION: arknova_rs has no __file__ (expected inside {_PY_EXT_DIR})"
        )
    so_path = Path(raw_file).resolve()
    if so_path.parent != _PY_EXT_DIR:
        raise RuntimeError(
            f"ISOLATION VIOLATION: arknova_rs loaded from {so_path}, expected strictly inside {_PY_EXT_DIR}"
        )
    return so_path


assert_isolated_arknova_rs()

from python.ppo.buffers import PinnedStagingBuffer, PinnedV21SlabBuffer
from python.ppo.model_arkos22 import (
    Arkos22ESNet,
    is_arkos22_checkpoint,
    load_arkos22_checkpoint,
)
from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
from python.search.cuda_graph_policy import CudaGraphPolicyRunner


def _is_arkos22_model(model: Any) -> bool:
    return isinstance(model, Arkos22ESNet) or int(getattr(model, "encoder_version", 18)) == 21


def load_search_checkpoint(
    path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Auto-detect & load `FastArkNovaV21FPNet` (`v21_fp`), `Arkos22ESNet` (`enc_v21`), or `FastArkNovaPPONet` (`v18`/`v20`)."""
    from python.ppo.model_v21_fp import is_v21_fp_checkpoint, load_v21_fp_checkpoint

    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if is_v21_fp_checkpoint(raw):
        return load_v21_fp_checkpoint(
            path,
            device=device,
            use_ema=use_ema,
            strict_v21_inputs=True,
        )
    if is_arkos22_checkpoint(raw):
        return load_arkos22_checkpoint(
            path,
            device=device,
            use_ema=use_ema,
            strict_v21_inputs=True,
        )
    return load_ppo_checkpoint(path, device, use_ema=use_ema)


def _arkos22_value_head(use_vsearch: bool | None) -> str:
    """Resolve Arkos 2.2 privileged world value head.

    Defaults safely to `"rl"` (`v_rl_*`) whenever `use_vsearch` is `None` or `False`;
    selects `"search"` (`v_search_*`) ONLY when `use_vsearch is True`.
    """
    return "search" if use_vsearch is True else "rl"


def _arkos22_vsearch_cache_key(model: Any) -> tuple[Any, ...] | None:
    win_head = getattr(model, "v_search_win_head", None)
    mgn_head = getattr(model, "v_search_mgn_head", None)
    if win_head is None or mgn_head is None:
        return None
    win_net = getattr(win_head, "net", None)
    mgn_net = getattr(mgn_head, "net", None)
    if win_net is None or mgn_net is None or len(win_net) == 0 or len(mgn_net) == 0:
        return None
    win_out = win_net[-1]
    mgn_out = mgn_net[-1]
    ww = getattr(win_out, "weight", None)
    wb = getattr(win_out, "bias", None)
    mw = getattr(mgn_out, "weight", None)
    mb = getattr(mgn_out, "bias", None)
    if ww is None or mw is None:
        return None
    vs_blk = getattr(model, "v_search_block", None)
    vs_ls = getattr(vs_blk, "ls", None) if vs_blk is not None else None
    vs_bn = getattr(getattr(vs_blk, "norm", None), "weight", None) if vs_blk is not None else None
    vs_out = getattr(model, "v_search_out", None)
    vs_o0 = getattr(vs_out[0], "weight", None) if (vs_out is not None and len(vs_out) > 0) else None
    vs_o2 = getattr(vs_out[2], "weight", None) if (vs_out is not None and len(vs_out) > 2) else None

    def _sig(t: Any) -> tuple[int, int]:
        if t is None:
            return (0, -1)
        return (int(t.data_ptr()), int(getattr(t, "_version", -1)))

    return (
        _sig(ww),
        _sig(wb),
        _sig(mw),
        _sig(mb),
        _sig(vs_ls),
        _sig(vs_bn),
        _sig(vs_o0),
        _sig(vs_o2),
        getattr(model, "v_search_trained", None),
    )


def _assert_arkos22_vsearch_trained(model: Any) -> None:
    """Fail-closed guard refusing `use_vsearch=True` on untrained / near-zero-init Arkos 2.2 `v_search_*` heads.

    Catches freshly initialized `Arkos22ESNet` and Stage 1 DAgger / Stage 2 PPO checkpoints where
    `v_search_*` stays frozen at small-init (`win_w_rms~0.00361, max<=0.00625, bias=0.0`, producing
    coin-flip `std~0.002 / R^2~0`), while allowing any legitimately fitted `v_search` head
    (full ExIt, copy-from-`v_rl`, head-only calibration, or explicit `v_search_trained=True`).
    """
    ckey = _arkos22_vsearch_cache_key(model)
    if ckey is not None and getattr(model, "_verified_vsearch_cache_key", None) == ckey:
        return

    win_head = getattr(model, "v_search_win_head", None)
    mgn_head = getattr(model, "v_search_mgn_head", None)
    win_net = getattr(win_head, "net", None) if win_head is not None else None
    mgn_net = getattr(mgn_head, "net", None) if mgn_head is not None else None
    if win_net is None or mgn_net is None or len(win_net) == 0 or len(mgn_net) == 0:
        raise ValueError(
            "use_vsearch=True requested on Arkos22ESNet without valid v_search_win_head/v_search_mgn_head "
            "(refusing silent fallback!)"
        )

    meta_flag = getattr(model, "v_search_trained", None)
    if meta_flag is False:
        raise ValueError(
            "use_vsearch=True requested on Arkos22ESNet with explicit v_search_trained=False "
            "(omit --use-vsearch-* to use trained v_rl, or train v_search first!)"
        )

    win_out = win_net[-1]
    mgn_out = mgn_net[-1]
    ww = getattr(win_out, "weight", None)
    wb = getattr(win_out, "bias", None)
    mw = getattr(mgn_out, "weight", None)
    mb = getattr(mgn_out, "bias", None)
    if ww is None or mw is None:
        raise ValueError("use_vsearch=True requested on Arkos22ESNet with missing v_search output weights")

    with torch.no_grad():
        ww_f = ww.detach().float()
        mw_f = mw.detach().float()
        wb_f = wb.detach().float() if wb is not None else None
        mb_f = mb.detach().float() if mb is not None else None

        finite_ok = bool(torch.isfinite(ww_f).all().item() and torch.isfinite(mw_f).all().item())
        if wb_f is not None:
            finite_ok = finite_ok and bool(torch.isfinite(wb_f).all().item())
        if mb_f is not None:
            finite_ok = finite_ok and bool(torch.isfinite(mb_f).all().item())
        if not finite_ok:
            raise ValueError("use_vsearch=True requested on Arkos22ESNet with non-finite v_search head weights")

        win_w_rms = float(ww_f.pow(2).mean().sqrt().item())
        win_w_max = float(ww_f.abs().max().item())
        win_b_max = float(wb_f.abs().max().item()) if wb_f is not None else 0.0
        mgn_w_rms = float(mw_f.pow(2).mean().sqrt().item())
        mgn_w_max = float(mw_f.abs().max().item())
        mgn_b_max = float(mb_f.abs().max().item()) if mb_f is not None else 0.0

        if win_w_rms <= 1e-6 or mgn_w_rms <= 1e-6:
            raise ValueError(
                "use_vsearch=True requested on Arkos22ESNet with degenerate zero v_search head "
                f"(win_w_rms={win_w_rms:.6g}, mgn_w_rms={mgn_w_rms:.6g})"
            )

        if meta_flag is True:
            if ckey is not None:
                model._verified_vsearch_cache_key = ckey
            return

        # Exact small_policy_init bounds for `_HLGaussHead.net[-1]`: U(-1/sqrt(in), +1/sqrt(in)) * 0.1, bias=0.
        in_w = max(1, int(ww_f.shape[1])) if ww_f.ndim >= 2 else max(1, int(ww_f.numel()))
        small_max_w = 0.1 / math.sqrt(float(in_w))
        small_rms_w = small_max_w / math.sqrt(3.0)
        win_at_small_init = (
            win_w_max <= small_max_w * 1.05
            and win_w_rms <= small_rms_w * 1.25
            and win_b_max <= 1e-5
        )
        if win_at_small_init:
            raise ValueError(
                "use_vsearch=True requested on Arkos22ESNet with UNTRAINED near-zero-init v_search_win_head "
                f"(win_w_rms={win_w_rms:.6f} <= {small_rms_w * 1.25:.6f}, "
                f"win_w_max={win_w_max:.6f} <= {small_max_w * 1.05:.6f}, "
                f"win_b_max={win_b_max:.6f}, mgn_w_rms={mgn_w_rms:.6f}, mgn_b_max={mgn_b_max:.6f}). "
                "Refusing silent coin-flip search evaluation! Omit --use-vsearch-* (defaults to trained v_rl) "
                "or pass an ExIt-trained v_search checkpoint."
            )

        # Also catch untrained `small_policy_init=False` fresh init (exact constant ls=0.25 & RMSNorm=1.0).
        small_init_cfg = bool(getattr(getattr(model, "cfg", None), "small_policy_init", True))
        if not small_init_cfg:
            vs_blk = getattr(model, "v_search_block", None)
            vs_out = getattr(model, "v_search_out", None)
            ls_drift = (
                float((vs_blk.ls.detach().float() - 0.25).abs().max().item())
                if (vs_blk is not None and hasattr(vs_blk, "ls"))
                else 1.0
            )
            norm_drifts = []
            if vs_blk is not None and hasattr(vs_blk, "norm") and hasattr(vs_blk.norm, "weight"):
                norm_drifts.append(float((vs_blk.norm.weight.detach().float() - 1.0).abs().max().item()))
            if vs_out is not None:
                for idx in (0, 2):
                    if len(vs_out) > idx and hasattr(vs_out[idx], "weight"):
                        norm_drifts.append(float((vs_out[idx].weight.detach().float() - 1.0).abs().max().item()))
            norm_drift = max(norm_drifts) if norm_drifts else 1.0
            raw_max_w = 1.0 / math.sqrt(float(in_w))
            if ls_drift <= 1e-5 and norm_drift <= 1e-5 and win_w_max <= raw_max_w * 1.05:
                raise ValueError(
                    "use_vsearch=True requested on Arkos22ESNet (small_policy_init=False) with UNTRAINED "
                    f"v_search branch (ls_drift={ls_drift:.6f}, norm_drift={norm_drift:.6f}, "
                    f"win_w_max={win_w_max:.6f}). Refusing silent untrained v_search evaluation!"
                )

    if ckey is not None:
        model._verified_vsearch_cache_key = ckey


def _v21_to_device(obj: Any, dev: torch.device, *, strip_priv: bool = False) -> Any:
    nb = dev.type == "cuda"
    if isinstance(obj, dict):
        return {
            k: _v21_to_device(v, dev, strip_priv=strip_priv)
            for k, v in obj.items()
            if not (strip_priv and k == "priv_slab")
        }
    if isinstance(obj, torch.Tensor):
        return obj.to(dev, non_blocking=nb)
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).to(dev, non_blocking=nb)
    return obj


@torch.no_grad()
def _forward_v21_policy_only(
    model: Any,
    batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    cg_runner: Arkos22GraphRunner | None = None,
) -> np.ndarray:
    if cg_runner is not None:
        res = cg_runner.forward_policy_only(batch, device=dev)
        return res["logp"].detach().float().contiguous().cpu().numpy().reshape(-1)
    tb = _v21_to_device(batch, dev, strip_priv=True)
    pk = int(batch["pack_len"]) if "pack_len" in batch else None
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        res = model.forward_policy_only(tb, pack_len=pk)
    return res["logp"].detach().float().contiguous().cpu().numpy().reshape(-1)


@torch.no_grad()
def _forward_v21_value_only(
    model: Any,
    batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
    cg_runner: Arkos22GraphRunner | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, None, None, None]:
    if obs_only:
        if cg_runner is not None:
            res = cg_runner.forward_obs_value(batch, device=dev)
        else:
            tb = _v21_to_device(batch, dev, strip_priv=True)
            pk = int(batch["pack_len"]) if "pack_len" in batch else None
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
                res = model.forward_obs_value(tb, pack_len=pk)
        vw, vm = res["obs_win"].float(), res["obs_mgn"].float()
    else:
        vhead = _arkos22_value_head(use_vsearch)
        if vhead == "search":
            _assert_arkos22_vsearch_trained(model)
        if cg_runner is not None:
            res = cg_runner.forward_value_only(batch, value_head=vhead, device=dev)
        else:
            tb = _v21_to_device(batch, dev, strip_priv=False)
            pk = int(batch["pack_len"]) if "pack_len" in batch else None
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
                res = model.forward_value_only(tb, pack_len=pk, value_head=vhead)
        vw, vm = res["v_win"].float(), res["v_mgn"].float()
    v_comb = blend_leaf_value(
        vw,
        vm,
        leaf_mgn_w=leaf_mgn_w,
        score_center=score_center,
        score_scale=score_scale,
    )
    return v_comb.detach().float().contiguous().cpu().numpy().reshape(-1), None, None, None


@torch.no_grad()
def _forward_v21_policy_value(
    model: Any,
    batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    cg_runner: Arkos22GraphRunner | None = None,
    use_vsearch: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, None, None, None]:
    if obs_only:
        l_np = _forward_v21_policy_only(model, batch, dev, use_bf16, cg_runner=cg_runner)
        v_np, _, _, _ = _forward_v21_value_only(
            model,
            batch,
            dev,
            use_bf16,
            obs_only=True,
            leaf_mgn_w=leaf_mgn_w,
            score_center=0.0,
            score_scale=score_scale,
            cg_runner=cg_runner,
            use_vsearch=use_vsearch,
        )
        return l_np, v_np, None, None, None
    vhead = _arkos22_value_head(use_vsearch)
    if vhead == "search":
        _assert_arkos22_vsearch_trained(model)
    if cg_runner is not None:
        res = cg_runner.forward_joint_pqv(batch, value_head=vhead, device=dev)
    else:
        tb = _v21_to_device(batch, dev, strip_priv=False)
        pk = int(batch["pack_len"]) if "pack_len" in batch else None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            res = model.forward_joint_pqv(tb, pack_len=pk, value_head=vhead)
    v_comb = blend_leaf_value(
        res["v_win"].float(),
        res["v_mgn"].float(),
        leaf_mgn_w=leaf_mgn_w,
        score_center=0.0,
        score_scale=score_scale,
    )
    return (
        res["logp"].detach().float().contiguous().cpu().numpy().reshape(-1),
        v_comb.detach().float().contiguous().cpu().numpy().reshape(-1),
        None,
        None,
        None,
    )

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

RESERVED_HOLDOUT_RANGES = (
    (20261200, 20261299),
    (20262000, 20264499),
)

FAST_RUSH_MAPS = frozenset({"plana", "map0", "plan3", "plan3a"})

UNPACKED_POL_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "v20_global",
    "pub_history",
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
    "v20_global",
    "pub_history",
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
    "v20_global",
    "pub_history",
)

PACKED_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "v20_global",
    "pub_history",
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
    "v20_global",
    "pub_history",
)

# Exact `E0` (`MacroSearch v4.3 + Public-Info v2`) baseline for `M5-v4-20M` (`max_seats=2`).
# Dead/shadowed legacy fields removed (`RT-84`): `opp_minimax_w` is shadowed when `opp_pikl_eta > 0`,
# `verify_margin` is shadowed when `verify_t_thresh > 0`, `me_next_p_thresh`/`me_max_w` are inert when
# `me_next_cands == 0`, and zero/False Rust defaults (`rollout_temp`, `endgame_proj_blend`,
# `belief_final_beta`, `opp_sub_fork`, `me_sub_fork`, `traj_val_turn2`, `traj_val_weight2`) are omitted.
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
    "build_per_bucket": 1,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "halving_first_worlds": 6,
    "term_mgn_w": 0.15,
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_pikl_eta": 6.0,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    # 3-ply actor follow-up requires `me_next_cands >= 2` (0 or 1 runs 2-ply).
    "me_next_cands": 0,
    "verify_extra_worlds": 12,
    "verify_top_k": 3,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 16,
    "verify_stage3_t_thresh": 1.9,
    # Current baseline `C*_Uniform` (pending RT-85 unconfounded true-CRN + SPRT re-verification after RT-63):
    # - `terminal_anchor_mode=0, soft_term_anchor_turns=2`: near-terminal (<= root+8) returns exact `tv`,
    #   while far single-trajectory terminals (>= root+10) apply 2-turn TD anchor variance damping.
    #   Rust `terminal_anchor_mode >= 1` semantics remain strictly exact `tv` (pass `--exact-terminal-only` /
    #   `--terminal-anchor-mode 1` / `--soft-term-anchor-turns 0` to switch to pure exact `tv`).
    # - `dynamic_score_center=True, legacy_nonterm_score_center_zero=False`: post-graph unified
    #   `c = +root_vp_lead` across both terminal & non-terminal leaves.
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "legacy_nonterm_score_center_zero": False,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    "time_budget_ms": 0,
    # --- Route 1 Learned BeliefNet (ALL default OFF; BeliefHand default Off, BeliefFinal min_turn=13) ---
    # NOTE: `belief_final_temp` is an INVERSE-temperature multiplier (larger = sharper: 0.80 > 0.50; <=0 disables).
    "use_learned_belief": False,
    "belief_final_temp": 0.0,
    "belief_final_min_turn": 13,
    "belief_hand_beta": 0.0,
    "belief_hand_mode": "off",
}

# Full heavy Gen4_Titan compute budget (matches `scripts/run_3b_baseline_local.py`; dead fields stripped per RT-84)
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
    "build_per_bucket": 1,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "halving_first_worlds": 0,
    "term_mgn_w": 0.15,
    "expand_turn_macros": 3,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    # `>= 2` activates 3-ply actor follow-up (0 or 1 runs 2-ply).
    "me_next_cands": 2,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_extra_worlds": 40,
    "verify_top_k": 3,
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
    "opp_minimax_w": 0.70,
    "use_public_info_v2": False,
}

V43_ALGO_FLAGS: dict[str, Any] = {
    # Current baseline `C*_Uniform` (pending RT-85 true-CRN + SPRT confirmation).
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "legacy_nonterm_score_center_zero": False,
    "opp_pikl_eta": 6.0,
    "use_public_info_v2": True,
}

# MacroSearch v9-Fast (`S-3a` Pareto winner, #313):
# Preserves 100% of `v43_titan`'s 10-field super-additive synergy skeleton
# (`H=16/14, max_steps=300, K=0, cands=8/14, exp=3, me_next=2, p=0.80, w=0.75, ...`)
# while scaling ONLY the 5 world-count fields (`14/24/28/20/32` -> ~1.61x pol, ~1.02x
# legacy `v43_fast` wall-clock under Wave-1 P1+P2A): +3.645 ± 1.328 VP (58.50% WR,
# p=0.0072, EF=4.3035) vs `v43_fast` on `2.0-5.5B`. ZERO `v7_turbo` shortcuts.
V9_FAST_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **TITAN_BUDGET,
    **V43_ALGO_FLAGS,
    "num_worlds": 14,
    "opening_worlds": 24,
    "endgame_worlds": 28,
    "verify_extra_worlds": 20,
    "verify_stage3_worlds": 32,
}

# MacroSearch v9-Titan (`S-3b` Axis C validated ceiling, #376/#382/#385/#388):
# Preserves 100% of `v43_titan`'s 10-field super-additive synergy skeleton while
# unlocking `build_per_bucket=2` (3-model 300d/600g sweep vs `v43_fast`: 58.25% WR,
# +4.345 ± 0.663 VP, t=+6.55, p=2.46e-10, 0/672,264 fb; 2.163x GPU on `5.5B-v21FP`).
# ZERO `v7_turbo` shortcuts.
V9_TITAN_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **TITAN_BUDGET,
    **V43_ALGO_FLAGS,
    "build_per_bucket": 2,
}

# MacroSearch v10-Fast (online `high` tier, validated #467/#474 `v10_fast_v2`, 100d 25maps):
# `1.35B + v10_fast` vs `2.0-5.5B + v43_fast`: 55.25% WR / +4.110 ± 1.192 VP (p=0.000831,
# MDE cleared), Fast +5.91 VP (p=0.032), NonFast +3.77 VP (p=0.0061), dEF=+0.1442 (p=0.0011),
# gpu=1.162x, 6-core CPU mean=1.086x / p90=5.07s (<6s) / 100d-norm=1.065x, 0/299,925 fb.
# Preserves `v9_titan`'s 10-field 3-ply synergy skeleton + `bpb=2` + `semantic_sub_strat=True`.
# ZERO `v7_turbo` shortcuts.
V10_FAST_BASE: dict[str, Any] = {
    **V9_TITAN_BASE,
    "num_worlds": 12,
    "opening_worlds": 20,
    "endgame_worlds": 24,
    "verify_extra_worlds": 18,
    "verify_stage3_worlds": 28,
    "semantic_sub_strat": True,
}

# MacroSearch v10-Pro (online `max` tier, validated #470/#474 `v10_pro_v2`, 100d 25maps):
# `1.35B + v10_pro` vs `2.0-5.5B + v43_pro`: 57.75% WR (p=0.0273) / +3.120 ± 1.513 VP
# (p=0.0418), NonFast 58.33% (p=0.0309) / +3.38 VP, dEF=+0.1098 (p=0.0480), gpu=1.084x,
# 6-core CPU 100d-norm=1.167x, 0/345,139 fb. ZERO `v7_turbo` shortcuts.
V10_PRO_BASE: dict[str, Any] = {
    **V9_TITAN_BASE,
    "build_per_bucket": 3,
    "num_worlds": 20,
    "opening_worlds": 36,
    "endgame_worlds": 40,
    "verify_extra_worlds": 32,
    "verify_stage3_worlds": 48,
    "semantic_sub_strat": True,
}

# MacroSearch v10-Apex (Axis D validated Grand Showdown winner D3 = D2 + semantic_sub_strat,
# #425/#430/#433/#436):
# Preserves `v9_titan`'s 10-field synergy skeleton + zero `v7_turbo` shortcuts while scaling
# candidate breadth (`bpb=3, max_cands=10, min_cand_prob=0.005, turn_skip=0.994, exp=4`),
# world verification (`W=32/64/56/80, verify_top_k=4`), and Axis D-Semantic sub-action
# stratification (`semantic_sub_strat=True`).
# Validated (25maps vs `v43_fast`, 0/1,023,038 HIP Graph fb):
#   - Dev `2.0-5.5B` (100d): 62.75% WR / +5.025 ± 1.501 VP (p=0.00115)
#   - Held-Out `4.5B` (100d): 60.75% WR / +6.560 ± 1.298 VP (p=1.99e-6, 130.5% VP retention)
#   - Combined `ema_650M 1.0B` vs `2.0-5.5B + v43_fast` (100d): 64.25% WR / +7.000 ± 1.254 VP
#     (5.58σ, p=2.08e-7, gpu=2.867x [0.696x/state]).
V10_APEX_BASE: dict[str, Any] = {
    **V9_TITAN_BASE,
    "build_per_bucket": 3,
    "max_cands": 10,
    "min_cand_prob": 0.005,
    "turn_skip_p1_thresh": 0.994,
    "expand_turn_macros": 4,
    "num_worlds": 32,
    "endgame_worlds": 64,
    "verify_extra_worlds": 56,
    "verify_stage3_worlds": 80,
    "verify_top_k": 4,
    "semantic_sub_strat": True,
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

# MacroSearch v10-Light (online `medium` tier, validated #472/#474 `v10_light_v2`, 100d 25maps):
# `1.35B + v10_light` vs `2.0-5.5B + v5_light`: 59.25% WR (p=0.00238) / +3.760 ± 1.289 VP
# (p=0.00439, MDE cleared), Fast 68.75% (p=0.0285) / +4.72 VP, NonFast 57.44% / +3.58 VP
# (p=0.0138), dEF=+0.1374 (p=0.0044), gpu=1.175x, 6-core CPU mean=1.171x / 100d-norm=1.014x,
# 0/183,808 fb. Eliminates noisy K=4 halving + adds `bpb=2` + `semantic_sub_strat=True`.
# ZERO `v7_turbo` shortcuts.
V10_LIGHT_BASE: dict[str, Any] = {
    **V5_LIGHT_BASE,
    "num_worlds": 8,
    "opening_worlds": 12,
    "endgame_worlds": 14,
    "max_cands": 6,
    "opening_max_cands": 8,
    "halving_first_worlds": 0,
    "verify_extra_worlds": 10,
    "verify_stage3_worlds": 0,
    "build_per_bucket": 2,
    "semantic_sub_strat": True,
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

# MacroSearch v7 Turbo family: Horizon-Stratified Full-2-Ply PAC-LUCB CRN Racing
# Built on RT-85 verified C*_Uniform (DSC + soft=2 + piKL eta=6.0 + Public-Info v2 + exact post-crossing).
# Key empirically proven laws vs v43_fast (~485k st/g/side):
#   - Full 65-search coverage (frame_scope=2, v43 skip_p1 thresholds) + 2-ply ALL + prior_weight=0.003
#   - Zero 1-ply screen (avoids opening/Fast-map myopia) + K=4->8 (0-bias override parity)
#   - Deep main/opening/endgame horizons (H=12/14/99) with compressed midgame sub-action horizon (sub_H=7)
#   - PAC-LUCB indifference racing (`race_eps=0.095`) + `enable_fast_inference()` + `pipe=2` + `merge_same_model`
#     => <= 10.0 min / 1,000 games (~15x compute reduction vs v43_fast) on local RX 9070!
V7_TURBO_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    "rollout_skip_trivial_frames": True,
    "frame_scope": 2,
    "expand_turn_macros": 2,
    "max_rollout_steps": 200,
    "prior_weight": 0.003,
    "min_cand_prob": 0.008,
    "cand_min_ratio": 0.0,
    "cand_cum_prob": 0.955,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "sub_skip_p1_thresh": 0.0,
    "discard_skip_p1_thresh": 0.0,
    "horizon_turns": 12,
    "opening_horizon_turns": 14,
    "sub_horizon_turns": 7,
    "traj_val_turn": 6,
    "traj_val_weight": 0.45,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "endgame_vp_thresh": -16,
    "endgame_horizon_turns": 99,
    "max_cands": 4,
    "opening_max_cands": 6,
    "num_worlds": 4,
    "sub_num_worlds": 4,
    "opening_worlds": 7,
    "endgame_worlds": 6,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "sub_opp_reply_cands": -1,
    "endgame_opp_reply_cands": -1,
    "screen_horizon_turns": 0,
    "screen_worlds": 0,
    "screen_top_k": 2,
    "screen_t_stop": 0.0,
    "halving_first_worlds": 0,
    "top_two_racing": True,
    "race_batch_worlds": 4,
    "race_t_stop": 1.65,
    "race_max_worlds": 8,
    "race_eps": 0.095,
    "v5_build_exact_dedup": False,
    "v5_exact_post_crossing": True,
    "v5_post_crossing_worlds": 8,
    "v5_post_crossing_max_cands": 5,
    "v5_post_crossing_opp_replies": 2,
    "verify_extra_worlds": 0,
    "verify_stage3_worlds": 0,
    "time_budget_ms": 0,
}

V7_TURBO_FAST_BASE: dict[str, Any] = {
    **V7_TURBO_BASE,
    "horizon_turns": 10,
    "opening_horizon_turns": 12,
    "sub_horizon_turns": 6,
    "traj_val_turn": 5,
    "traj_val_weight": 0.40,
    "opening_worlds": 6,
    "endgame_vp_thresh": -14,
    "endgame_worlds": 6,
    "cand_cum_prob": 0.95,
    "race_t_stop": 1.60,
    "race_eps": 0.10,
}

V7_TURBO_HQ_BASE: dict[str, Any] = {
    **V7_TURBO_BASE,
    "horizon_turns": 14,
    "opening_horizon_turns": 16,
    "sub_horizon_turns": 8,
    "traj_val_turn": 7,
    "traj_val_weight": 0.45,
    "opening_worlds": 10,
    "endgame_vp_thresh": -18,
    "endgame_worlds": 7,
    "max_rollout_steps": 260,
    "cand_cum_prob": 0.98,
    "race_t_stop": 1.75,
    "race_eps": 0.06,
}

# Upgraded MacroSearch v8 family (Arkos 2.2 V2.1 Step 0A):
# Strictly built on RT-85 verified C*_Uniform + S1-A validated `build_per_bucket=2` +
# dimensionless Paired-CRN PAC (`eps=0`, `K_min>=8`) + frame-aware low-ROI trim
# (`ActionDraft`/`DiscardFinal` only) + `T>=12` per-player late-game boost +
# dimensionless Selective 3-Ply (resetting Stage-1 accumulators before 3-ply worlds).
# HARD RULE: ZERO `v7_turbo` heuristic leakage (NO `race_eps`, NO `sub_H=7`, NO `K=4`,
# NO `cand_cum_prob`, NO `min_cand_prob=0.008`, NO `rollout_skip_trivial_frames`).
_V8_MACRO_ZERO_V7_GUARDS: dict[str, Any] = {
    "min_cand_prob": 0.005,
    "cand_min_ratio": 0.0,
    "cand_cum_prob": 0.0,
    "top_two_racing": False,
    "race_eps": 0.0,
    "sub_horizon_turns": 0,
    "sub_num_worlds": 0,
    "sub_opp_reply_cands": -1,
    "endgame_opp_reply_cands": -1,
    "sub_skip_p1_thresh": 0.0,
    "discard_skip_p1_thresh": 0.0,
    "rollout_skip_trivial_frames": False,
    "screen_horizon_turns": 0,
    "screen_worlds": 0,
    "screen_t_stop": 0.0,
}

V8_MACRO_FAST_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **_V8_MACRO_ZERO_V7_GUARDS,
    "build_per_bucket": 2,
    "max_cands": 6,
    "opening_max_cands": 6,
    "halving_first_worlds": 6,
    "num_worlds": 16,
    "opening_worlds": 24,
    "endgame_worlds": 24,
    "horizon_turns": 18,
    "opening_horizon_turns": 16,
    "endgame_horizon_turns": 99,
    "verify_extra_worlds": 12,
    "verify_stage3_worlds": 16,
    "macro_pac_t_stop": 3.0,
    "macro_pac_min_worlds": 8,
    "macro_pac_batch_worlds": 4,
    "macro_low_roi_worlds": 10,
    "macro_late_boost_min_turn": 12,
    "macro_late_boost_worlds": 4,
    "macro_selective_3ply_me_cands": 2,
    "macro_selective_3ply_min_turn": 12,
    "macro_selective_3ply_z": 1.5,
    "macro_selective_3ply_worlds": 10,
    "time_budget_ms": 0,
}

# Preserved Step 1 (S2) Dev winner (`S2-A`, #106/#110):
#   - Dev 2.0-5.5B (`enc_v20`): +2.890 ± 0.967 VP (55.37% WR, p=0.00314, H1_ACCEPT, dEF=+0.1081, gpu=1.022x).
#   - Dev 4.5B (`v18`): +0.915 ± 0.930 VP (p=0.327, gpu=1.022x); Dev pooled +1.864 ± 0.670 VP (p=0.00568).
#   - Held-Out Cross-Model Gate (`v18` T_bu_20m + 3.0B, 400d/800g): FAIL (+0.354 ± 0.612 VP, p=0.563,
#     p_deg=0.0483 <= 0.10, retention=0.190x < 0.50x).
# NOT promoted as universal baseline (`v43_fast` stays locked for Gate P1 Stage-4); retained per user
# decision for post-P1 testing on the sharper `Arkos 2.2-ES (enc_v21)` backbone. ZERO `v7_turbo` constants.
V8_MACRO_S2A_BASE: dict[str, Any] = {
    **V8_MACRO_FAST_BASE,
    **_V8_MACRO_ZERO_V7_GUARDS,
    "build_per_bucket": 2,
    "max_cands": 6,
    "opening_max_cands": 6,
    "halving_first_worlds": 6,
    "num_worlds": 14,
    "opening_worlds": 20,
    "endgame_worlds": 22,
    "verify_extra_worlds": 8,
    "verify_stage3_worlds": 12,
    "macro_pac_t_stop": 2.2,
    "macro_pac_min_worlds": 14,
    "macro_pac_batch_worlds": 8,
    "macro_low_roi_worlds": 10,
    "macro_late_boost_worlds": 0,
    "macro_selective_3ply_me_cands": 0,
    "time_budget_ms": 0,
}

V8_MACRO_ONLINE_MED_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **_V8_MACRO_ZERO_V7_GUARDS,
    "build_per_bucket": 2,
    "max_cands": 4,
    "opening_max_cands": 6,
    "halving_first_worlds": 6,
    "num_worlds": 8,
    "opening_worlds": 8,
    "endgame_worlds": 8,
    "horizon_turns": 8,
    "opening_horizon_turns": 8,
    "endgame_horizon_turns": 99,
    "max_rollout_steps": 140,
    "traj_val_turn": 4,
    "traj_val_weight": 0.45,
    "verify_extra_worlds": 4,
    "verify_stage3_worlds": 0,
    "macro_pac_t_stop": 2.8,
    "macro_pac_min_worlds": 8,
    "macro_pac_batch_worlds": 4,
    "macro_low_roi_worlds": 8,
    "macro_late_boost_min_turn": 0,
    "macro_late_boost_worlds": 0,
    "macro_selective_3ply_me_cands": 0,
    "macro_selective_3ply_min_turn": 12,
    "macro_selective_3ply_z": 1.5,
    "macro_selective_3ply_worlds": 8,
    "time_budget_ms": 950,
}

V8_MACRO_ONLINE_HIGH_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **_V8_MACRO_ZERO_V7_GUARDS,
    "build_per_bucket": 2,
    "max_cands": 6,
    "opening_max_cands": 6,
    "halving_first_worlds": 6,
    "num_worlds": 12,
    "opening_worlds": 14,
    "endgame_worlds": 16,
    "horizon_turns": 14,
    "opening_horizon_turns": 12,
    "endgame_horizon_turns": 99,
    "max_rollout_steps": 220,
    "traj_val_turn": 6,
    "traj_val_weight": 0.45,
    "verify_extra_worlds": 8,
    "verify_stage3_worlds": 8,
    "macro_pac_t_stop": 2.8,
    "macro_pac_min_worlds": 8,
    "macro_pac_batch_worlds": 4,
    "macro_low_roi_worlds": 8,
    "macro_late_boost_min_turn": 12,
    "macro_late_boost_worlds": 2,
    "macro_selective_3ply_me_cands": 2,
    "macro_selective_3ply_min_turn": 12,
    "macro_selective_3ply_z": 1.3,
    "macro_selective_3ply_worlds": 6,
    "time_budget_ms": 3600,
}

V8_MACRO_TITAN_BASE: dict[str, Any] = {
    **V43_E0_BASE,
    **TITAN_BUDGET,
    **V43_ALGO_FLAGS,
    **_V8_MACRO_ZERO_V7_GUARDS,
    "build_per_bucket": 2,
    "max_cands": 8,
    "opening_worlds": 36,
    "endgame_worlds": 36,
    "verify_extra_worlds": 32,
    "verify_stage3_worlds": 48,
    "halving_first_worlds": 0,
    "macro_pac_t_stop": 2.6,
    "macro_pac_min_worlds": 8,
    "macro_pac_batch_worlds": 4,
    "macro_low_roi_worlds": 12,
    "macro_late_boost_min_turn": 0,
    "macro_late_boost_worlds": 0,
    "macro_selective_3ply_me_cands": 0,
    "macro_selective_3ply_min_turn": 12,
    "macro_selective_3ply_z": 1.5,
    "macro_selective_3ply_worlds": 12,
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

V8_TELEMETRY_KEYS = (
    "macro_pac_early_stops",
    "macro_selective_3ply_triggers",
)


def build_v5_macro_spec(
    *,
    preset: str = "e0",
    max_seats: int = 2,
    v18_housing: bool = True,
    enc_v20: bool = False,
    enc_v21: bool = False,
    collect_history: bool = False,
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
    belief_hand_mode: str | None = None,
    dynamic_score_center: bool | None = None,
    legacy_nonterm_score_center_zero: bool | None = None,
    legacy_soft_term_anchor_turns: int | None = None,
    terminal_anchor_mode: int | None = None,
    exact_terminal_only: bool | None = None,
    build_per_bucket: int | None = None,
    me_next_cands: int | None = None,
    halving_first_worlds: int | None = None,
    opp_pikl_eta: float | None = None,
    term_mgn_w: float | None = None,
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
    macro_pac_t_stop: float | None = None,
    macro_pac_min_worlds: int | None = None,
    macro_pac_batch_worlds: int | None = None,
    macro_low_roi_worlds: int | None = None,
    macro_late_boost_min_turn: int | None = None,
    macro_late_boost_worlds: int | None = None,
    macro_selective_3ply_me_cands: int | None = None,
    macro_selective_3ply_min_turn: int | None = None,
    macro_selective_3ply_z: float | None = None,
    macro_selective_3ply_worlds: int | None = None,
    semantic_sub_strat: bool | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a `MacroConfig` spec dict for `E0`, `E1`, `E2b`, `E2c`/`v5`, `v43_titan`, `v41_titan`,
    `v9_fast`, `v9_titan`, `v10_light`, `v10_fast`, `v10_pro`, `v10_apex`, `m0b`, `v6_m11`, `v6_m12`,
    `v6_m13`, `v6_fast`, `v6_titan`, `light`, or `greedy`.

    Every v5 pillar, Route 1+2 / Plan 1 pillar, and M1 MacroSearch v6.0 pillar can be independently
    toggled via keyword flags. All v5/belief/v6 flags default OFF on `v43_fast`/`v43_titan`/`v9_fast`/`v9_titan`/`e0`
    for exact `0.00e+00` backward parity.
    """
    p = preset.strip().lower()
    if bool(enc_v21) and ("v7_turbo" in p or "v7turbo" in p):
        raise ValueError(
            f"Preset '{preset}' is forbidden with Arkos22ESNet (enc_v21=True): "
            "v7_turbo shortcuts are permanently banned in Arkos 2.2 (use v8_macro_fast / v8_macro_online_{med,high} / v43_fast)"
        )
    if p == "v6_full":
        p = "v6_fast"
    if p == "greedy":
        spec: dict[str, Any] = {
            "kind": "greedy",
            "max_seats": int(max_seats),
            "v18_housing": bool(v18_housing or enc_v20 or enc_v21),
            "enc_v20": bool(enc_v20 and not enc_v21),
            "enc_v21": bool(enc_v21),
            "collect_history": bool(collect_history or enc_v21),
            "use_packed_obs": True,
        }
        if overrides:
            spec.update(overrides)
        return spec

    if p == "light":
        spec = dict(V5_LIGHT_BASE)
    elif p == "m0b":
        spec = dict(M0B_BASE)
    elif p == "v7_turbo":
        spec = dict(V7_TURBO_BASE)
    elif p == "v7_turbo_fast":
        spec = dict(V7_TURBO_FAST_BASE)
    elif p == "v7_turbo_hq":
        spec = dict(V7_TURBO_HQ_BASE)
    elif p == "v8_macro_fast":
        spec = dict(V8_MACRO_FAST_BASE)
    elif p == "v8_macro_s2a":
        spec = dict(V8_MACRO_S2A_BASE)
    elif p == "v8_macro_online_med":
        spec = dict(V8_MACRO_ONLINE_MED_BASE)
    elif p == "v8_macro_online_high":
        spec = dict(V8_MACRO_ONLINE_HIGH_BASE)
    elif p == "v8_macro_titan":
        spec = dict(V8_MACRO_TITAN_BASE)
    elif p == "v9_fast":
        spec = dict(V9_FAST_BASE)
    elif p == "v9_titan":
        spec = dict(V9_TITAN_BASE)
    elif p == "v10_light":
        spec = dict(V10_LIGHT_BASE)
    elif p == "v10_fast":
        spec = dict(V10_FAST_BASE)
    elif p == "v10_pro":
        spec = dict(V10_PRO_BASE)
    elif p == "v10_apex":
        spec = dict(V10_APEX_BASE)
    elif p in ("v43_titan", "v6_titan"):
        spec = {**V43_E0_BASE, **TITAN_BUDGET, **V43_ALGO_FLAGS}
    elif p == "v41_titan":
        spec = {**V43_E0_BASE, **TITAN_BUDGET, **V41_ALGO_FLAGS}
    elif p in ("e0", "v43", "v43_fast", "e1", "e2b", "e2c", "v5", "v6_m11", "v6_m12", "v6_m13", "v6_fast"):
        spec = dict(V43_E0_BASE)
    else:
        raise ValueError(
            f"Unknown preset '{preset}' (expected greedy|e0|v43|v43_fast|v43_titan|v41_titan|v9_fast|v9_titan|"
            "v10_light|v10_fast|v10_pro|v10_apex|m0b|v7_turbo|v7_turbo_fast|v7_turbo_hq|v8_macro_fast|v8_macro_s2a|"
            "v8_macro_online_med|v8_macro_online_high|v8_macro_titan|e1|e2b|e2c|v5|v6_m11|v6_m12|v6_m13|v6_fast|"
            "v6_titan|light)"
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
        if e1_aux_gating and spec.get("v5_break_align_max_extra_steps", 0) == 0 and e1_break_align_steps is None:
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
    if belief_hand_mode is not None:
        spec["belief_hand_mode"] = normalize_belief_hand_mode(belief_hand_mode)
    if dynamic_score_center is not None:
        spec["dynamic_score_center"] = bool(dynamic_score_center)
    if legacy_nonterm_score_center_zero is not None:
        spec["legacy_nonterm_score_center_zero"] = bool(legacy_nonterm_score_center_zero)
    if legacy_soft_term_anchor_turns is not None:
        st = max(0, int(legacy_soft_term_anchor_turns))
        spec["soft_term_anchor_turns"] = st
        # `st > 0` selects the 2-turn TD anchor ramp (`terminal_anchor_mode=0`);
        # explicit `st == 0` switches cleanly to exact `tv` (`terminal_anchor_mode=1`),
        # unless overridden below by explicit `terminal_anchor_mode=0` (v4.1 full blend).
        spec["terminal_anchor_mode"] = 0 if st > 0 else 1
    if exact_terminal_only is True:
        spec["terminal_anchor_mode"] = 1
        spec["soft_term_anchor_turns"] = 0
    if terminal_anchor_mode is not None:
        tam = int(terminal_anchor_mode)
        if tam not in (0, 1, 2):
            raise ValueError(f"terminal_anchor_mode must be 0, 1, or 2 (got {tam})")
        spec["terminal_anchor_mode"] = tam
        if tam >= 1 and legacy_soft_term_anchor_turns is None:
            spec["soft_term_anchor_turns"] = 0
    if build_per_bucket is not None:
        spec["build_per_bucket"] = max(1, int(build_per_bucket))
    if me_next_cands is not None:
        spec["me_next_cands"] = max(0, int(me_next_cands))
    if halving_first_worlds is not None:
        spec["halving_first_worlds"] = max(0, int(halving_first_worlds))
    if opp_pikl_eta is not None:
        spec["opp_pikl_eta"] = max(0.0, float(opp_pikl_eta))
    if term_mgn_w is not None:
        spec["term_mgn_w"] = float(term_mgn_w)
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
    if macro_pac_t_stop is not None:
        spec["macro_pac_t_stop"] = float(macro_pac_t_stop)
    if macro_pac_min_worlds is not None:
        spec["macro_pac_min_worlds"] = int(macro_pac_min_worlds)
    if macro_pac_batch_worlds is not None:
        spec["macro_pac_batch_worlds"] = int(macro_pac_batch_worlds)
    if macro_low_roi_worlds is not None:
        spec["macro_low_roi_worlds"] = int(macro_low_roi_worlds)
    if macro_late_boost_min_turn is not None:
        spec["macro_late_boost_min_turn"] = int(macro_late_boost_min_turn)
    if macro_late_boost_worlds is not None:
        spec["macro_late_boost_worlds"] = int(macro_late_boost_worlds)
    if macro_selective_3ply_me_cands is not None:
        spec["macro_selective_3ply_me_cands"] = int(macro_selective_3ply_me_cands)
    if macro_selective_3ply_min_turn is not None:
        spec["macro_selective_3ply_min_turn"] = int(macro_selective_3ply_min_turn)
    if macro_selective_3ply_z is not None:
        spec["macro_selective_3ply_z"] = float(macro_selective_3ply_z)
    if macro_selective_3ply_worlds is not None:
        spec["macro_selective_3ply_worlds"] = int(macro_selective_3ply_worlds)
    if semantic_sub_strat is not None:
        spec["semantic_sub_strat"] = bool(semantic_sub_strat)

    spec["max_seats"] = int(max_seats)
    spec["v18_housing"] = bool(v18_housing or enc_v20 or enc_v21)
    spec["enc_v20"] = bool(enc_v20 and not enc_v21)
    spec["enc_v21"] = bool(enc_v21)
    spec["collect_history"] = bool(collect_history or enc_v21)
    spec["privileged"] = not bool(obs_value)
    if overrides:
        spec.update(overrides)
    validate_macro_spec(spec, role=f"preset={preset}")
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
    """Strictly refuse any closed seed interval `[seed_base, seed_base + deals - 1]`
    overlapping `RESERVED_HOLDOUT_RANGES` (for `n_deals <= 0`, still checks `[seed_base, seed_base]`)."""
    lo = int(seed_base)
    deals = int(n_deals)
    hi = lo + max(1, deals) - 1
    for r_lo, r_hi in RESERVED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL: seed range [{lo}, {hi}] (deals={deals}) "
                f"overlaps sacred holdout range [{r_lo}, {r_hi}]!"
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
                "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
                "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/.coop_locks",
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
    if _is_arkos22_model(model):
        has_obs = hasattr(model, "forward_obs_value") and (
            getattr(model, "obs_win_head", None) is not None
            or (
                bool(getattr(model, "use_obs_value", False))
                and getattr(model, "obs_value_trunk", None) is not None
                and getattr(model, "obs_val_head", None) is not None
                and getattr(model, "obs_mgn_head", None) is not None
            )
        )
        if not has_obs:
            raise ValueError("enc_v21 model missing fitted V_obs heads (refusing silent fallback to V_world)!")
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
    if _is_arkos22_model(model):
        if apply_vrank is True:
            raise ValueError("apply_vrank=True is not supported on Arkos22ESNet (use v_search/v_rl heads)")
        return None
    if apply_vrank is True and (
        (not getattr(model, "use_vrank_head", False))
        or getattr(model, "vrank_mlp", None) is None
    ):
        raise ValueError(
            "apply_vrank=True requested on FastArkNovaPPONet without use_vrank_head=True / vrank_mlp "
            "(refusing silent fallback!)"
        )
    return apply_vrank


def normalize_belief_hand_mode(mode: Any) -> str:
    """Validate and normalize `belief_hand_mode` to `'off' | 'legacy'` (`'off'` is default; `'exact_cond'` removed)."""
    if mode is None:
        return "off"
    s = str(mode).strip().lower()
    if s in ("", "off", "none", "disabled"):
        return "off"
    if s == "legacy":
        return "legacy"
    raise ValueError(
        f"Invalid belief_hand_mode={mode!r} (expected 'off' or 'legacy'; 'exact_cond' was removed)"
    )


def validate_macro_spec(spec: dict[str, Any], *, role: str = "macro") -> dict[str, Any]:
    """Validate a `MacroConfig` spec dict and warn on misconfigurations (e.g., `me_next_cands=1`)."""
    if spec.get("kind", "macro") != "macro":
        return spec
    spec["belief_hand_mode"] = normalize_belief_hand_mode(spec.get("belief_hand_mode", "off"))
    if "build_per_bucket" in spec:
        bpb = int(spec["build_per_bucket"])
        if bpb < 1:
            raise ValueError(f"[{role}] build_per_bucket must be >= 1 (got {bpb})")
        spec["build_per_bucket"] = bpb
    if "semantic_sub_strat" in spec:
        spec["semantic_sub_strat"] = bool(spec["semantic_sub_strat"])
    me_next = int(spec.get("me_next_cands", 0))
    if me_next == 1:
        msg = (
            f"[{role}] me_next_cands=1 degenerates to 2-ply (3-ply actor follow-up expansion "
            "requires me_next_cands >= 2 in macro_search.rs); use 0 for 2-ply or >= 2 for 3-ply."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
    if bool(spec.get("enc_v21", False)):
        if (
            bool(spec.get("top_two_racing", False))
            or float(spec.get("race_eps", 0.0)) > 0.0
            or bool(spec.get("rollout_skip_trivial_frames", False))
            or float(spec.get("cand_cum_prob", 0.0)) > 0.0
            or int(spec.get("sub_horizon_turns", 0)) > 0
            or int(spec.get("sub_num_worlds", 0)) > 0
            or int(spec.get("screen_worlds", 0)) > 0
        ):
            raise ValueError(
                f"[{role}] v7_turbo shortcut flags are permanently forbidden with Arkos22ESNet (enc_v21=True)!"
            )
    return spec


def _assert_model_obs_contract(
    model: Any,
    spec: dict[str, Any] | None = None,
    *,
    buf: PinnedStagingBuffer | None = None,
    role: str = "model",
) -> None:
    """Fail-fast obs-dimension & encoder-version guard for search inference.

    Refuses silent zero-padding or truncation when a checkpoint's `encoder_version`,
    `max_seats`, or projection input dimensions diverge from the `arknova-rs-v6`
    v17/v18 Rust encoder or `PinnedStagingBuffer`.
    """
    if _is_arkos22_model(model):
        if spec is not None:
            if int(spec.get("max_seats", 2)) != 2:
                raise ValueError(f"[{role}] Arkos22ESNet requires max_seats=2, got {spec.get('max_seats')}")
            if not bool(spec.get("enc_v21", False)):
                raise ValueError(f"[{role}] Arkos22ESNet requires spec enc_v21=True")
            if bool(spec.get("enc_v20", False)):
                raise ValueError(f"[{role}] Arkos22ESNet forbids spec enc_v20=True (native enc_v21 only)")
            if not bool(spec.get("collect_history", False)):
                raise ValueError(f"[{role}] Arkos22ESNet requires spec collect_history=True for pub_history_v2")
        if buf is not None:
            raise ValueError(f"[{role}] Arkos22ESNet uses native 3-slab enc_v21, not legacy PinnedStagingBuffer")
        return
    enc_v = int(getattr(model, "encoder_version", 18))
    is_v20 = bool(getattr(model, "enc_v20", False))
    use_v20_hist = bool(getattr(model, "use_v20_public_history", False))
    if enc_v not in (17, 18):
        raise ValueError(
            f"[{role}] Unsupported encoder_version={enc_v}: "
            "MacroSearch encodes v17/v18 (+ optional enc_v20) only; refusing silent zero-padding!"
        )
    if bool(getattr(model, "allow_zero_pad_graft", False)):
        raise ValueError(
            f"[{role}] allow_zero_pad_graft=True is forbidden during search inference "
            "(refusing silent zero-padding!)."
        )
    ms = int(getattr(model, "max_seats", 2))
    if spec is not None:
        spec_ms = int(spec.get("max_seats", ms))
        if spec_ms != ms:
            raise ValueError(
                f"[{role}] max_seats mismatch: model={ms} vs spec={spec_ms}"
            )
        expected_v18 = bool(enc_v >= 18 or is_v20)
        spec_v18 = bool(spec.get("v18_housing", expected_v18))
        if spec_v18 != expected_v18:
            raise ValueError(
                f"[{role}] encoder_version mismatch: model encoder_version={enc_v} "
                f"(v18_housing={expected_v18}) vs spec v18_housing={spec_v18}"
            )
        spec_v20 = bool(spec.get("enc_v20", False))
        if spec_v20 != is_v20:
            raise ValueError(
                f"[{role}] enc_v20 mismatch: model enc_v20={is_v20} vs spec enc_v20={spec_v20}"
            )
        if use_v20_hist and not bool(spec.get("collect_history", False)):
            raise ValueError(
                f"[{role}] model requires use_v20_public_history=True but spec collect_history=False!"
            )
    try:
        from arknova.rl import encode as _enc
        from python.ppo.buffers import MAP_DYN_V20, OPT_NUMBERS_V20, SET_EXTRA_V20

        size = _enc.sizes(max_seats=ms)
        exp_scalars = int(size["scalars"])
        exp_se = SET_EXTRA_V20 if is_v20 else (int(size["set_extra"]) + (5 if enc_v >= 18 else 0))
        exp_cell = MAP_DYN_V20 if is_v20 else (int(_enc.CELL_FEATURES) + (2 if enc_v >= 18 else 0))
        exp_board = int(_enc.BOARD_FEATURES)
        exp_opt_num = OPT_NUMBERS_V20 if is_v20 else int(size["option_numbers"])
    except Exception:
        return

    model_se = getattr(model, "_set_extra_dim", None)
    if model_se is not None and int(model_se) != exp_se:
        raise ValueError(
            f"[{role}] set_extra_dim mismatch: model={model_se} vs v{enc_v} encoder={exp_se}"
        )
    card_ctx = getattr(model, "card_context", None)
    if card_ctx is not None and hasattr(card_ctx, "in_features") and int(card_ctx.in_features) != exp_se:
        raise ValueError(
            f"[{role}] card_context.in_features={card_ctx.in_features} != v{enc_v} set_extra_dim={exp_se}"
        )
    model_cell = getattr(model, "_dyn_cell_dim", None)
    if model_cell is not None and int(model_cell) != exp_cell:
        raise ValueError(
            f"[{role}] dyn_cell_dim mismatch: model={model_cell} vs v{enc_v} encoder={exp_cell}"
        )
    map_cell = getattr(model, "map_cell", None)
    if (
        map_cell is not None
        and hasattr(map_cell, "in_features")
        and int(map_cell.in_features) != (exp_cell + exp_board)
    ):
        raise ValueError(
            f"[{role}] map_cell.in_features={map_cell.in_features} != "
            f"v{enc_v} (dyn_cell={exp_cell} + board={exp_board})"
        )
    opt_num = getattr(model, "opt_num", None)
    if opt_num is not None and hasattr(opt_num, "in_features") and int(opt_num.in_features) != exp_opt_num:
        raise ValueError(
            f"[{role}] opt_num.in_features={opt_num.in_features} != v{enc_v} option_numbers={exp_opt_num}"
        )
    if hasattr(model, "validate_obs_spec"):
        model.validate_obs_spec(
            encoder_version=enc_v,
            max_seats=ms,
            scalars_dim=exp_scalars,
            set_extra_dim=exp_se,
            map_dyn_dim=exp_cell,
            opt_num_dim=exp_opt_num,
            pub_history_dim=128 if (getattr(model, "use_obs_history", False) or use_v20_hist) else None,
            enc_v20=is_v20,
        )
    if buf is not None:
        if (
            int(buf.encoder_version) != enc_v
            or int(buf.max_seats) != ms
            or int(buf.n_scalars) != exp_scalars
            or int(buf.se_dim) != exp_se
            or int(buf.cell_dim) != exp_cell
            or int(buf.opt_num_dim) != exp_opt_num
        ):
            raise ValueError(
                f"[{role}] PinnedStagingBuffer obs contract mismatch: "
                f"buf(enc={buf.encoder_version}, seats={buf.max_seats}, sc={buf.n_scalars}, "
                f"se={buf.se_dim}, cell={buf.cell_dim}, opt_num={buf.opt_num_dim}) vs "
                f"model(enc={enc_v}, seats={ms}, sc={exp_scalars}, se={exp_se}, "
                f"cell={exp_cell}, opt_num={exp_opt_num})"
            )


def _assert_has_vsearch(model: Any, use_vsearch: bool | None) -> bool | None:
    if _is_arkos22_model(model):
        if use_vsearch is True:
            _assert_arkos22_vsearch_trained(model)
        return use_vsearch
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
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
) -> torch.Tensor:
    """Unified Arkos 2.0 leaf value formula (strictly post-graph; zero CUDA/HIP Graph impact):
    `(1 - w) * clamp(vw, -1, 1) + w * tanh((vm - score_center) / score_scale)`.

    `score_center` may be a scalar float OR a per-item 1D array/tensor (`float32[B]`) supplied by
    Rust `last_value_score_centers()` in the perspective of each leaf's `to_move` player so
    terminal and non-terminal leaves share the exact same KataGo Dynamic Score Center!
    """
    w_m = float(leaf_mgn_w)
    sc = max(1.0, float(score_scale))
    vw_f = vw.float()
    vm_f = vm.float()
    if isinstance(score_center, (int, float)):
        center_t: float | torch.Tensor = float(score_center)
    else:
        center_t = (
            score_center.to(device=vm_f.device, dtype=torch.float32)
            if isinstance(score_center, torch.Tensor)
            else torch.as_tensor(score_center, device=vm_f.device, dtype=torch.float32)
        )
        if center_t.ndim > 0:
            if center_t.numel() != vm_f.numel():
                raise ValueError(
                    f"score_center length mismatch: got {center_t.numel()} elements for vm shape {tuple(vm_f.shape)}"
                )
            center_t = center_t.reshape(vm_f.shape)
    return (1.0 - w_m) * vw_f.clamp(-1.0, 1.0) + w_m * torch.tanh((vm_f - center_t) / sc)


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


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) in [0, 1] (no scipy dependency)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(max(0.0, min(1.0, val)))


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal quantile Phi^{-1}(p) (~1e-9 accuracy)."""
    p = float(p)
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    if p == 0.5:
        return 0.0
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value `P(|T_df| >= |t_stat|) = I_{df/(df+t^2)}(df/2, 1/2)` (`RT-71`)."""
    t = abs(float(t_stat))
    if not math.isfinite(t):
        return 0.0
    if t == 0.0:
        return 1.0
    if df <= 0:
        return float(math.erfc(t / math.sqrt(2.0)))
    x = float(df) / (float(df) + t * t)
    return _betainc_reg(0.5 * float(df), 0.5, x)


def _student_t_quantile(p: float, df: int) -> float:
    """Upper quantile `t_{p, df}` for `p in (0.5, 1)` via bisection on exact Student-t CDF."""
    p = float(p)
    if p <= 0.5:
        return 0.0
    if df <= 0:
        return _norm_ppf(p)
    target_two_sided = 2.0 * (1.0 - p)
    lo = 0.0
    hi = max(4.0, _norm_ppf(p) * 2.0 + 2.0)
    while _student_t_two_sided_p(hi, df) > target_two_sided and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > target_two_sided:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _two_sided_p(t_stat: float, df: int | None = None) -> float:
    """Exact two-sided Student-t p-value when `df >= 1` is provided; normal fallback if `df is None`."""
    if df is not None and int(df) >= 1:
        return _student_t_two_sided_p(t_stat, int(df))
    return float(math.erfc(abs(float(t_stat)) / math.sqrt(2.0)))


_GL8_NODES = (
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
)
_GL8_WEIGHTS = (
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
)


def _noncentral_t_two_sided_power(df: int, t_crit: float, ncp: float) -> float:
    """Exact two-sided non-central Student-t rejection probability `P(|T_{df}(ncp)| > t_crit)`.

    Integrates over `X = sqrt(V / df)` with `V ~ chi2_df`:
        P(|Z + ncp| > t_crit * X) = E_X[ Phi(ncp - t_crit * X) + Phi(-ncp - t_crit * X) ]
    using composite 8-point Gauss-Legendre quadrature (16 panels, 128 points) in log-density space.
    Guarantees exact `alpha` at `ncp = 0` and strict monotonicity `alpha <= power <= 1` for all `df >= 1`.
    """
    nu = int(df)
    tc = abs(float(t_crit))
    mu = abs(float(ncp))
    if nu <= 0:
        inv_s2 = 1.0 / math.sqrt(2.0)
        return float(min(1.0, max(0.0, 0.5 * math.erfc((tc - mu) * inv_s2) + 0.5 * math.erfc((tc + mu) * inv_s2))))
    if tc <= 0.0:
        return 1.0
    if not math.isfinite(mu):
        return 1.0

    # Density of X = sqrt(V / nu) on (0, inf):
    #   log f_X(x) = log(2) + (nu/2)*log(nu/2) - lgamma(nu/2) + (nu - 1)*log(x) - (nu/2)*x^2
    half_nu = 0.5 * float(nu)
    log_norm = math.log(2.0) + half_nu * math.log(half_nu) - math.lgamma(half_nu)
    mode = math.sqrt(float(nu - 1) / float(nu)) if nu > 1 else 0.0
    sigma_x = 1.0 / math.sqrt(2.0 * float(nu))
    x_lo = max(0.0, mode - 12.0 * sigma_x)
    # cond_p(x) = Phi(mu - tc*x) + Phi(-mu - tc*x) < 1e-20 whenever tc*x - mu > 9.5
    x_hi = min(mode + 12.0 * sigma_x, (mu + 9.5) / tc)
    if x_hi <= x_lo:
        return 0.0

    # Place breakpoints around the sigmoid transition x* = mu / tc and the density mode
    # so sharp transitions (e.g., df=1, t_crit=12.71 or alpha=0.001) achieve <1e-12 quadrature error.
    x_star = mu / tc
    trans_w = 6.0 / tc
    cuts = [x_lo, x_hi]
    for pt in (x_star - trans_w, x_star, x_star + trans_w, mode):
        if x_lo < pt < x_hi:
            cuts.append(pt)
    cuts.sort()
    spans: list[tuple[float, float]] = []
    for i in range(len(cuts) - 1):
        if cuts[i + 1] - cuts[i] > 1e-14:
            spans.append((cuts[i], cuts[i + 1]))

    inv_s2 = 1.0 / math.sqrt(2.0)
    nu_m1 = float(nu - 1)
    n_panels = 8
    total = 0.0
    for sa, sb in spans:
        panel_w = (sb - sa) / float(n_panels)
        half_w = 0.5 * panel_w
        for p in range(n_panels):
            mid = sa + (p + 0.5) * panel_w
            panel_acc = 0.0
            for node, weight in zip(_GL8_NODES, _GL8_WEIGHTS):
                x = mid + half_w * node
                if x <= 0.0:
                    continue
                log_fx = log_norm + (nu_m1 * math.log(x) if nu > 1 else 0.0) - half_nu * x * x
                if log_fx < -700.0:
                    continue
                fx = math.exp(log_fx)
                tcx = tc * x
                # Phi(mu - tcx) + Phi(-mu - tcx) = 0.5*erfc((tcx - mu)/sqrt(2)) + 0.5*erfc((tcx + mu)/sqrt(2))
                cond_p = 0.5 * math.erfc((tcx - mu) * inv_s2) + 0.5 * math.erfc((tcx + mu) * inv_s2)
                panel_acc += weight * cond_p * fx
            total += half_w * panel_acc
    return float(max(0.0, min(1.0, total)))


def _noncentral_t_ncp_for_power(df: int, t_crit: float, target_power: float) -> float:
    """Invert `_noncentral_t_two_sided_power(df, t_crit, ncp) == target_power` via bisection."""
    tp = float(target_power)
    if tp <= 0.0:
        return 0.0
    base_p = _noncentral_t_two_sided_power(df, t_crit, 0.0)
    if tp <= base_p:
        return 0.0
    lo = 0.0
    hi = max(1.0, t_crit + _norm_ppf(min(0.999999, tp)))
    while _noncentral_t_two_sided_power(df, t_crit, hi) < tp and hi < 1e6:
        hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _noncentral_t_two_sided_power(df, t_crit, mid) < tp:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_paired_power_stats(
    vals: list[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Compute empirical paired SD, exact non-central Student-t 80%-power MDE, and power at +1/+2 VP (`RT-65`)."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return {
            "paired_deals": n,
            "paired_sd": None,
            "se_vp": None,
            "mde_80pct_vp": None,
            "power_at_1vp": None,
            "power_at_2vp": None,
            "deals_needed_80pct_1vp": None,
            "games_needed_80pct_1vp": None,
            "deals_needed_80pct_2vp": None,
            "games_needed_80pct_2vp": None,
        }
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t_crit = _student_t_quantile(1.0 - 0.5 * alpha, df)
    z_crit = _norm_ppf(1.0 - 0.5 * alpha)
    z_beta = _norm_ppf(target_power)
    ncp_target = _noncentral_t_ncp_for_power(df, t_crit, target_power)
    mde_80 = ncp_target * se
    if se > 1e-12:
        ncp1 = 1.0 / se
        ncp2 = 2.0 / se
        pwr1 = _noncentral_t_two_sided_power(df, t_crit, ncp1)
        pwr2 = _noncentral_t_two_sided_power(df, t_crit, ncp2)
    else:
        pwr1 = 1.0
        pwr2 = 1.0

    def _deals_needed_exact(delta: float) -> int:
        if sd <= 1e-12:
            return 2
        est = max(2, int(math.ceil((((z_crit + z_beta) * sd) / delta) ** 2)))
        # Refine small/moderate sample sizes with exact non-central Student-t power
        while est < 100000:
            tc_e = _student_t_quantile(1.0 - 0.5 * alpha, est - 1)
            ncp_e = delta / (sd / math.sqrt(float(est)))
            if _noncentral_t_two_sided_power(est - 1, tc_e, ncp_e) >= target_power:
                return est
            est += 1
        return est

    deals_1 = _deals_needed_exact(1.0)
    deals_2 = _deals_needed_exact(2.0)
    return {
        "paired_deals": n,
        "paired_sd": round(sd, 3),
        "se_vp": round(se, 3),
        "mde_80pct_vp": round(mde_80, 3),
        "power_at_1vp": round(pwr1, 4),
        "power_at_2vp": round(pwr2, 4),
        "deals_needed_80pct_1vp": deals_1,
        "games_needed_80pct_1vp": 2 * deals_1,
        "deals_needed_80pct_2vp": deals_2,
        "games_needed_80pct_2vp": 2 * deals_2,
    }


def compute_paired_vp_sprt(
    deal_mgns: list[float] | np.ndarray,
    *,
    vp0: float = 0.0,
    vp1: float = 1.5,
    alpha: float = 0.05,
    beta: float = 0.05,
    min_deals: int = 200,
) -> dict[str, Any]:
    """Wald SPRT on paired deal VP differences testing H0: mu <= vp0 vs H1: mu >= vp1 (`RT-65`).

    Uses the empirical paired variance `s^2` (ddof=1) on accumulated deals `d_1..d_N`:
        LLR_N = N * (vp1 - vp0) * (mean_d - 0.5 * (vp0 + vp1)) / s^2
    Upper boundary `A = ln((1 - beta) / alpha)` accepts H1; lower boundary `B = ln(beta / (1 - alpha))`
    rejects H1 (accepts H0). Early stopping is gated by `N >= min_deals` to stabilize variance estimation.
    """
    if vp1 <= vp0:
        raise ValueError(f"SPRT requires vp1 > vp0 (got vp0={vp0}, vp1={vp1})")
    if not (0.0 < alpha < 0.5 and 0.0 < beta < 0.5):
        raise ValueError(f"SPRT requires alpha, beta in (0, 0.5) (got alpha={alpha}, beta={beta})")
    arr = np.asarray(deal_mgns, dtype=np.float64)
    n = int(arr.size)
    bound_high = math.log((1.0 - beta) / alpha)
    bound_low = math.log(beta / (1.0 - alpha))
    if n < 2:
        return {
            "deals": n,
            "games": 2 * n,
            "mean_vp": round(float(arr.mean()), 3) if n == 1 else 0.0,
            "paired_sd": None,
            "se_vp": None,
            "t_vp": 0.0,
            "p_vp": 1.0,
            "vp0": float(vp0),
            "vp1": float(vp1),
            "alpha": float(alpha),
            "beta": float(beta),
            "min_deals": int(min_deals),
            "llr": 0.0,
            "bound_low": round(bound_low, 4),
            "bound_high": round(bound_high, 4),
            "decision": "CONTINUE",
        }
    mu = float(arr.mean())
    var = float(arr.var(ddof=1))
    sd = math.sqrt(max(0.0, var))
    se = sd / math.sqrt(n)
    t_st = mu / se if se > 1e-12 else 0.0
    p_val = _two_sided_p(t_st, df=n - 1)
    mid = 0.5 * (vp0 + vp1)
    if var > 1e-12:
        llr = float(n * (vp1 - vp0) * (mu - mid) / var)
    else:
        if mu > mid:
            llr = bound_high + 1.0
        elif mu < mid:
            llr = bound_low - 1.0
        else:
            llr = 0.0
    if n < int(min_deals):
        decision = "CONTINUE"
    elif llr >= bound_high:
        decision = "H1_ACCEPT"
    elif llr <= bound_low:
        decision = "H0_REJECT"
    else:
        decision = "CONTINUE"
    return {
        "deals": n,
        "games": 2 * n,
        "mean_vp": round(mu, 3),
        "paired_sd": round(sd, 3),
        "se_vp": round(se, 3),
        "t_vp": round(t_st, 3),
        "p_vp": round(p_val, 6),
        "vp0": float(vp0),
        "vp1": float(vp1),
        "alpha": float(alpha),
        "beta": float(beta),
        "min_deals": int(min_deals),
        "llr": round(llr, 4),
        "bound_low": round(bound_low, 4),
        "bound_high": round(bound_high, 4),
        "decision": decision,
    }


def validate_turn0_map_route_gate(
    summary: dict[str, Any],
    *,
    mode: str = "turn0_map_id",
    min_paired_deals: int = 200,
    max_p_vp: float = 0.05,
    max_compute_ratio: float = 1.05,
) -> dict[str, Any]:
    """Hard admission gate for specialist routing (`RT-87`).

    - Explicitly REJECTS turn-level multi-expert Q-voting / cross-policy rollout blending
      (disproved by cross-expert value intercept mismatch and OOD rollout continuation collapse).
    - Allows ONLY zero-overhead deterministic Turn-0 `map_id` routing, strictly gated on:
      1. True swap-CRN paired search evidence (`failed == 0`, `truncated == 0`, `deals >= min_paired_deals`),
      2. Positive paired VP gain (`paired_vp > 0`) with exact Student-t `p_vp < max_p_vp`,
      3. Compute parity (`total_states_ratio_ab <= max_compute_ratio`).
    """
    m = str(mode).strip().lower()
    if m != "turn0_map_id":
        raise ValueError(
            f"RT-87 POLICY REFUSAL: routing mode={mode!r} is banned (turn-level multi-expert "
            "Q-voting / cross-policy blending is deprecated due to uncalibrated value intercepts "
            "and OOD rollout collapse); ONLY deterministic 'turn0_map_id' routing is permitted."
        )
    reasons: list[str] = []
    deals = int(summary.get("n_deals", summary.get("deals", 0)))
    failed = int(summary.get("failed", 0))
    truncated = int(summary.get("truncated", 0))
    paired_vp = float(summary.get("paired_vp", 0.0))
    p_vp = float(summary.get("p_vp", 1.0))
    cp = summary.get("compute_parity") or {}
    st_ratio = cp.get("total_states_ratio_ab")
    if failed > 0 or truncated > 0:
        reasons.append(f"nonzero_fail_or_trunc(failed={failed}, truncated={truncated})")
    if deals < int(min_paired_deals):
        reasons.append(f"insufficient_deals({deals} < {min_paired_deals})")
    if paired_vp <= 0.0:
        reasons.append(f"non_positive_paired_vp({paired_vp:+.3f})")
    if not (p_vp < float(max_p_vp)):
        reasons.append(f"not_significant(p_vp={p_vp:.6f} >= {max_p_vp})")
    if st_ratio is not None and float(st_ratio) > float(max_compute_ratio):
        reasons.append(f"compute_parity_exceeded(ratio={float(st_ratio):.3f} > {max_compute_ratio})")
    return {
        "passed": len(reasons) == 0,
        "mode": "turn0_map_id",
        "deals": deals,
        "paired_vp": paired_vp,
        "p_vp": p_vp,
        "total_states_ratio_ab": st_ratio,
        "reasons": reasons,
    }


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
            if getattr(model, "pol_v20_side", None) is not None:
                state = model._run_policy_trunk(inputs, moe_gates, batch=tbatch)
            else:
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
            # RT-67: Always route through `_run_obs_value_trunk` so `obs_val_v20_side` is active!
            if hasattr(model, "_run_obs_value_trunk"):
                o_state = model._run_obs_value_trunk(inputs, batch=tbatch)
            else:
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
            v_state = model._encode_value_state(tbatch, cards, inputs, use_vsearch=use_vsearch)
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
    score_center: float | np.ndarray | torch.Tensor = 0.0,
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
        v_leaf = blend_leaf_value(
            vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
        )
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
    score_center: float | np.ndarray | torch.Tensor = 0.0,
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
    v_leaf = blend_leaf_value(
        vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
    )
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
    score_center: float | np.ndarray | torch.Tensor = 0.0,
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
    aux_inc: torch.Tensor | None = None
    aux_bin: torch.Tensor | None = None
    if cg_runner is not None:
        # Static CUDA/HIP Graph captures strictly `(vw, vm, aux_inc, aux_bin)`;
        # `blend_leaf_value(..., score_center=...)` stays 100% OUTSIDE the graph (0 eager fallback!).
        if hasattr(cg_runner, "forward_value_from_pinned"):
            vw, vm, aux_inc, aux_bin = cg_runner.forward_value_from_pinned(
                buf,
                n,
                pack_len,
                device,
                obs_only=obs_only,
                return_inc_aux=need_aux,
                return_aux_binary=need_aux,
                clone_outputs=False,
                apply_vrank=apply_vrank,
                use_vsearch=use_vsearch,
            )
        else:
            tbatch = buf.to_gpu(
                device, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False
            )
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
        v_leaf = blend_leaf_value(
            vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
        )
    else:
        tbatch = buf.to_gpu(
            device, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False
        )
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
            v_leaf = blend_leaf_value(
                vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
            )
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
    score_center: float | np.ndarray | torch.Tensor = 0.0,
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
    v_leaf = blend_leaf_value(
        vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
    )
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
    *,
    belief_hand_mode: str = "off",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Strictly public-only root BeliefNet V1/V2 + S2 Uncertainty + optional OppIntent forward
    (runs eager, ZERO HIP/CUDA Graph bucket impact).

    - In `belief_hand_mode == "off"` (default): zeroes out `belief_hand` (Zone 2 uniform).
    - In `belief_hand_mode == "legacy"` (deprecated, H2H reproduction only): subtracts the globally
      pooled `obs_belief_hand_prior_logits` (matching pre-Clean `18793/18796`).
    - Returns `(belief_final [B, 17], belief_hand [B, 16], s2_gap [B], opp_intent [B, 5] | None)`
      as contiguous float32 arrays.
    """
    _assert_has_obs_belief(model, True)
    assert "priv_sets" not in tbatch and "priv_positions" not in tbatch and "priv_scalars" not in tbatch, (
        "ZERO-LEAK VIOLATION: privileged tensors MUST NEVER enter forward_obs_belief!"
    )
    hand_mode = normalize_belief_hand_mode(belief_hand_mode)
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
    hand_out = hand_logits.detach().float()
    if hand_mode == "legacy":
        prior_logits = getattr(model, "obs_belief_hand_prior_logits", None)
        if prior_logits is not None:
            hand_out = hand_out - prior_logits.detach().to(
                device=hand_out.device, dtype=torch.float32
            )
        bh_np = np.ascontiguousarray(hand_out.cpu().numpy(), dtype=np.float32)
    else:
        bh_np = np.zeros(hand_out.shape, dtype=np.float32)
    bf_np = np.ascontiguousarray(final_logits.detach().float().cpu().numpy(), dtype=np.float32)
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
    belief_hand_mode: str = "off",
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
    return _forward_root_belief_tensors(
        model, tbatch, pack_len, use_bf16, belief_hand_mode=belief_hand_mode
    )


def _forward_unpacked_root_belief(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    belief_hand_mode: str = "off",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Unpacked public-only `root_belief` forward (routes `pub_history`, strictly drops `priv_*`)."""
    tbatch = _batch_to_tensors(batch, device, UNPACKED_OBS_VAL_STATE_KEYS + ("pub_history",))
    return _forward_root_belief_tensors(
        model, tbatch, pack_len, use_bf16, belief_hand_mode=belief_hand_mode
    )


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
    _assert_model_obs_contract(model, role="estimate_root_public_winrate")
    enc_v = int(getattr(model, "encoder_version", 18))
    enc_v20 = bool(getattr(model, "enc_v20", False))
    use_v20_hist = bool(getattr(model, "use_v20_public_history", False))
    max_seats = int(getattr(model, "max_seats", 2))
    if isinstance(det_worlds, dict):
        batch = det_worlds
    else:
        batch = arknova_rs.encode_root_determinizations(
            det_worlds,
            num_worlds=int(num_worlds),
            det_seed=int(det_seed),
            v18_housing=bool(enc_v >= 18 or enc_v20),
            max_seats=max_seats,
            privileged=True,
            belief_final_beta=float(belief_final_beta),
            use_public_info_v2=bool(use_public_info_v2),
            enc_v20=enc_v20,
            collect_history=use_v20_hist,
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
    _assert_model_obs_contract(model, role="estimate_root_vobs_winrate")
    dev = torch.device(device)
    if _is_arkos22_model(model):
        if isinstance(env_or_batch, dict):
            batch_v21 = env_or_batch
        else:
            batch_v21 = arknova_rs.encode_v21_batch_slabs(
                [env_or_batch], privileged=False, pack_len=None, include_options=False
            )
        tb_v21 = _v21_to_device(batch_v21, dev, strip_priv=True)
        pk_v21 = int(batch_v21["pack_len"]) if "pack_len" in batch_v21 else None
        is_cuda = dev.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)
        ):
            out_v21 = model.forward_obs_value(tb_v21, pack_len=pk_v21)
            vw = out_v21["obs_win"].float()
            vm = out_v21["obs_mgn"].float()
            v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
        vw_val = float(vw.detach().float().reshape(-1).mean().item())
        vm_val = float(vm.detach().float().reshape(-1).mean().item())
        vl_val = float(v_leaf.detach().float().reshape(-1).mean().item())
        return {
            "winrate": float(0.5 * (max(-1.0, min(1.0, vw_val)) + 1.0)),
            "v_win_mean": vw_val,
            "v_mgn_mean": vm_val,
            "v_leaf_mean": vl_val,
            "rem_turns_hat": None,
            "rem_breaks_hat": None,
            "info_gap": None,
            "total_err": None,
            "source": "v_obs",
        }
    enc_v = int(getattr(model, "encoder_version", 18))
    enc_v20 = bool(getattr(model, "enc_v20", False))
    use_v20_hist = bool(getattr(model, "use_v20_public_history", False))
    use_obs_hist = bool(getattr(model, "use_obs_history", False))
    max_seats = int(getattr(model, "max_seats", 2))
    if isinstance(env_or_batch, dict):
        batch = env_or_batch
    else:
        batch = env_or_batch.encode_v17(
            privileged=False,
            max_seats=max_seats,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=bool(enc_v >= 18 or enc_v20),
            enc_v20=enc_v20,
            collect_history=bool(use_v20_hist or use_obs_hist or include_uncertainty),
        )

    pack_len = int(batch["pack_len"]) if "pack_len" in batch else None
    is_packed = "packed_card_ids" in batch
    keys = PACKED_OBS_VAL_STATE_KEYS if is_packed else UNPACKED_OBS_VAL_STATE_KEYS
    tbatch = _batch_to_tensors(batch, dev, keys)
    hist_t: torch.Tensor | None = None
    if pub_history is not None:
        hist_arr = np.ascontiguousarray(pub_history, dtype=np.float32)
        if hist_arr.ndim == 1:
            hist_arr = hist_arr[None, :]
        hist_t = torch.from_numpy(hist_arr).to(dev)
        tbatch["pub_history"] = hist_t
    elif "pub_history" in tbatch:
        hist_t = tbatch["pub_history"]
    elif "pub_history" in batch:
        raw_h = batch["pub_history"]
        hist_t = (
            raw_h.to(dev)
            if isinstance(raw_h, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(raw_h, dtype=np.float32)).to(dev)
        )
        tbatch["pub_history"] = hist_t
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
            # RT-67: Route through `_run_obs_value_trunk` & pass `v20_global` to belief trunk!
            if hasattr(model, "_run_obs_value_trunk"):
                o_state = model._run_obs_value_trunk(inputs, batch=tbatch)
            else:
                o_state = model.obs_value_trunk(inputs)
            vw, vm = model.value_from_logits(
                model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
            )
            inc_o = (
                model.aux_inc_obs(o_state).float()
                if (getattr(model, "use_inc_aux", False) and getattr(model, "aux_inc_obs", None) is not None)
                else None
            )
            v20_g_t = tbatch.get("v20_global") if enc_v20 else None
            if v20_g_t is not None or enc_v20:
                _fl, _hl, val_err = model.forward_obs_belief_from_inputs(
                    inputs, pub_history=hist_t, v20_global=v20_g_t
                )
            else:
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
    leaf_mgn_w: float | None = None,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    use_packed_obs: bool = True,
    cg_runner: CudaGraphPolicyRunner | None = None,
    buf: PinnedStagingBuffer | None = None,
    pub_history: np.ndarray | None = None,
    opp_pub_history: np.ndarray | None = None,
    apply_vrank: bool | None = None,
    use_vsearch: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one single-move `MacroSearcher` decision (`18793` interactive search loop)."""
    dev = torch.device(device)
    sa = dict(spec)
    is_v21 = _is_arkos22_model(model)
    enc_v = int(getattr(model, "encoder_version", 18))
    enc_v20 = bool((not is_v21) and getattr(model, "enc_v20", False))
    use_v20_hist = bool((not is_v21) and getattr(model, "use_v20_public_history", False))
    max_seats = int(getattr(model, "max_seats", sa.get("max_seats", 2)))
    sa["max_seats"] = max_seats
    sa["enc_v21"] = is_v21
    sa["enc_v20"] = enc_v20
    sa["collect_history"] = bool(sa.get("collect_history", False) or use_v20_hist or is_v21)
    sa["v18_housing"] = bool(sa.get("v18_housing", enc_v >= 18) or enc_v20 or is_v21)
    sa["privileged"] = not bool(obs_value)
    validate_macro_spec(sa, role="single_macro_search")
    # RT-84: Propagate `spec["term_mgn_w"]` when caller does not override `leaf_mgn_w` (never hardcode 0.15!).
    eff_leaf_mgn_w = float(sa.get("term_mgn_w", 0.15)) if leaf_mgn_w is None else float(leaf_mgn_w)
    eff_score_scale = float(sa.get("score_center_scale", score_scale))
    hand_mode = sa["belief_hand_mode"]
    _assert_model_obs_contract(model, sa, buf=(None if is_v21 else buf), role="single_macro_search")
    if obs_value:
        _assert_has_obs_value(model, True)
    _assert_has_vrank(model, apply_vrank)
    _assert_has_vsearch(model, use_vsearch)
    if spec_needs_belief(sa):
        _assert_has_obs_belief(model, True, need_opp_intent=spec_needs_opp_intent(sa))
    sa["use_packed_obs"] = bool(use_packed_obs and not is_v21)
    need_aux = spec_needs_aux(sa)

    eff_bs = max(64, int(max_batch_size))
    if (not is_v21) and buf is None and use_packed_obs:
        buf = PinnedStagingBuffer(
            eff_bs,
            encoder_version=enc_v,
            max_seats=max_seats,
            privileged=(not obs_value),
            option_cap=max(65536, eff_bs * 64),
            pin_memory=(dev.type == "cuda"),
            enc_v20=enc_v20,
            collect_history=bool(sa["collect_history"]),
        )
        _assert_model_obs_contract(model, sa, buf=buf, role="single_macro_search")

    t0 = time.perf_counter()
    searcher_kwargs: dict[str, Any] = {
        "det_seed": int(det_seed),
        "num_threads": int(num_threads),
        "max_batch_size": eff_bs,
    }
    # RT-68: Support both `pub_history` and `opp_pub_history` without hitting RT-39 ValueError,
    # while keeping live `env.history` dynamic in-tree rollouts active inside `MacroSearcher`!
    if pub_history is not None:
        searcher_kwargs["pub_history"] = np.ascontiguousarray(pub_history, dtype=np.float32)
        if opp_pub_history is not None:
            searcher_kwargs["opp_pub_history"] = np.ascontiguousarray(opp_pub_history, dtype=np.float32)
        elif sa["collect_history"] and hasattr(env, "pub_history") and hasattr(env, "to_move"):
            opp_seat = (int(env.to_move()) + 1) % max_seats
            try:
                searcher_kwargs["opp_pub_history"] = np.ascontiguousarray(
                    env.pub_history(opp_seat), dtype=np.float32
                )
            except TypeError:
                pass
    elif opp_pub_history is not None:
        searcher_kwargs["opp_pub_history"] = np.ascontiguousarray(opp_pub_history, dtype=np.float32)
        if sa["collect_history"] and hasattr(env, "pub_history"):
            searcher_kwargs["pub_history"] = np.ascontiguousarray(env.pub_history(), dtype=np.float32)
    searcher = arknova_rs.MacroSearcher(env, sa, **searcher_kwargs)
    empty_f32 = np.zeros(0, dtype=np.float32)
    saved_strict = getattr(model, "strict_v20_inputs", None)
    if (enc_v20 or use_v20_hist) and hasattr(model, "strict_v20_inputs"):
        model.strict_v20_inputs = True

    gpu_s = rust_s = 0.0
    batches = pol_st = val_st = pv_st = bel_st = opt_resizes = 0

    try:
        if is_v21:
            es_cg = cg_runner if isinstance(cg_runner, Arkos22GraphRunner) else None
            while not searcher.is_done():
                tr0 = time.perf_counter()
                nxt_v21 = searcher.next_batch_v21()
                rust_s += time.perf_counter() - tr0
                if nxt_v21 is None:
                    break
                kind, batch = nxt_v21
                bs = int(batch["batch_size"])
                batches += 1
                tg0 = time.perf_counter()
                if kind == "policy":
                    pol_st += bs
                    l_np = _forward_v21_policy_only(model, batch, dev, use_bf16, cg_runner=es_cg)
                    v_np = empty_f32
                elif kind == "value":
                    val_st += bs
                    l_np = empty_f32
                    sc_np = (
                        batch["score_center"]
                        if "score_center" in batch
                        else (
                            searcher.last_value_score_centers()
                            if hasattr(searcher, "last_value_score_centers")
                            else 0.0
                        )
                    )
                    v_np, _, _, _ = _forward_v21_value_only(
                        model,
                        batch,
                        dev,
                        use_bf16,
                        obs_only=obs_value,
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_center=sc_np,
                        score_scale=eff_score_scale,
                        cg_runner=es_cg,
                        use_vsearch=use_vsearch,
                    )
                elif kind in ("policy_value", "policy_and_value"):
                    pv_st += bs
                    l_np, v_np, _, _, _ = _forward_v21_policy_value(
                        model,
                        batch,
                        dev,
                        use_bf16,
                        obs_only=obs_value,
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_scale=eff_score_scale,
                        cg_runner=es_cg,
                        use_vsearch=use_vsearch,
                    )
                else:
                    raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet in MacroSearcher: {kind!r}")
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                searcher.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
        elif use_packed_obs:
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
                    sc_np = (
                        searcher.last_value_score_centers()
                        if hasattr(searcher, "last_value_score_centers")
                        else 0.0
                    )
                    v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                        model,
                        buf,
                        bs,
                        pk,
                        dev,
                        use_bf16,
                        obs_only=obs_value,
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_center=sc_np,
                        score_scale=eff_score_scale,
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
                        model,
                        buf,
                        bs,
                        pk,
                        dev,
                        use_bf16,
                        pub_history_np=hist_np,
                        belief_hand_mode=hand_mode,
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
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_scale=eff_score_scale,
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
                    sc_np = batch.get("score_center", 0.0)
                    v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                        model,
                        batch,
                        pk,
                        dev,
                        use_bf16,
                        obs_only=obs_value,
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_center=sc_np,
                        score_scale=eff_score_scale,
                        need_aux=need_aux,
                        apply_vrank=apply_vrank,
                        use_vsearch=use_vsearch,
                    )
                elif kind == "root_belief":
                    bel_st += bs
                    l_np = empty_f32
                    v_np = empty_f32
                    bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                        model, batch, pk, dev, use_bf16, belief_hand_mode=hand_mode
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
                        leaf_mgn_w=eff_leaf_mgn_w,
                        score_scale=eff_score_scale,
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
    finally:
        if saved_strict is not None:
            model.strict_v20_inputs = saved_strict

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


def _expand_map_pool_for_split(map_pool: list[str] | None) -> list[str] | None:
    """Expand known map pool aliases (`25maps`, `10maps`, explicit map lists) for exact
    index-preserving rotation when splitting deals across dual ping-pong runners.
    Returns `None` if an unexpanded alias is present so caller falls back safely to 1 runner."""
    if not map_pool:
        return ["map0"]
    out: list[str] = []
    for raw in map_pool:
        low = raw.strip().lower()
        if not low:
            continue
        if low in ("25maps", "all25"):
            out.extend(list(arknova_rs.all_supported_map_names()))
        elif low in ("10maps", "all10", "all"):
            out.extend(list(arknova_rs.all_map_names()))
        elif low in ("18maps", "all18", "orig8", "exp7"):
            return None
        else:
            out.append(low)
    return out if out else ["map0"]


def _rotate_list(items: list[str] | None, offset: int) -> list[str] | None:
    if not items:
        return items
    r = int(offset) % len(items)
    return items[r:] + items[:r] if r else list(items)


def _resolve_cli_merge_and_batch_size(
    *,
    same_model: bool,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    same_forward_mode: bool,
    device_type: str,
    merge_arg: bool | None,
    max_batch_size_arg: int | None,
) -> tuple[bool, int]:
    """Resolve Wave-1 P1 CLI defaults for `merge_same_model` and `max_batch_size`.

    - Explicit `--merge-same-model` / `--no-merge-same-model` and `--max-batch-size` are ALWAYS honored.
    - When `merge_arg is None` (auto): enables `merge_same_model=True` for same-checkpoint A/B runs
      (`spec_a != spec_b` or differing forward mode) to double batch saturation; keeps exact A/A
      mirrors (`same_model and same_forward_mode and spec_a == spec_b`) unmerged by default so
      paired mirror rows preserve identical SIMD/TensorCore tile alignment on exact `0.0` logit ties.
    - When `max_batch_size_arg is None` (auto): defaults to `3072` on CUDA same-model merge, else `2048`.
    """
    is_exact_mirror = bool(same_model and same_forward_mode and (spec_a == spec_b))
    eff_merge = bool(same_model and not is_exact_mirror) if merge_arg is None else bool(merge_arg)
    eff_max_bs = (
        int(max_batch_size_arg)
        if max_batch_size_arg is not None
        else (3072 if (eff_merge and same_model and device_type == "cuda") else 2048)
    )
    return eff_merge, eff_max_bs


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
    a_leaf_mgn_w: float | None = None,
    b_leaf_mgn_w: float | None = None,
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
    preset_a: str | None = None,
    preset_b: str | None = None,
    pipeline_runners: int = 1,
    merge_same_model: bool = False,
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
    enc_v21_a = _is_arkos22_model(model_a)
    enc_v21_b = _is_arkos22_model(model_b)
    if enc_v21_a and preset_a and ("v7_turbo" in str(preset_a).lower() or "v7turbo" in str(preset_a).lower()):
        raise ValueError(f"preset_a='{preset_a}' is forbidden with Arkos22ESNet (enc_v21)")
    if enc_v21_b and preset_b and ("v7_turbo" in str(preset_b).lower() or "v7turbo" in str(preset_b).lower()):
        raise ValueError(f"preset_b='{preset_b}' is forbidden with Arkos22ESNet (enc_v21)")
    enc_a = int(getattr(model_a, "encoder_version", 18))
    enc_b = int(getattr(model_b, "encoder_version", 18))
    enc_v20_a = bool((not enc_v21_a) and getattr(model_a, "enc_v20", False))
    enc_v20_b = bool((not enc_v21_b) and getattr(model_b, "enc_v20", False))
    hist_a = bool(enc_v21_a or getattr(model_a, "use_v20_public_history", False))
    hist_b = bool(enc_v21_b or getattr(model_b, "use_v20_public_history", False))
    ms_a = int(getattr(model_a, "max_seats", sa.get("max_seats", 2)))
    ms_b = int(getattr(model_b, "max_seats", sb.get("max_seats", 2)))
    sa["max_seats"] = ms_a
    sb["max_seats"] = ms_b
    sa["enc_v21"] = enc_v21_a
    sb["enc_v21"] = enc_v21_b
    sa["enc_v20"] = enc_v20_a
    sb["enc_v20"] = enc_v20_b
    sa["collect_history"] = bool(sa.get("collect_history", False) or hist_a)
    sb["collect_history"] = bool(sb.get("collect_history", False) or hist_b)
    sa["v18_housing"] = bool(sa.get("v18_housing", enc_a >= 18) or enc_v20_a or enc_v21_a)
    sb["v18_housing"] = bool(sb.get("v18_housing", enc_b >= 18) or enc_v20_b or enc_v21_b)
    validate_macro_spec(sa, role="seat_a")
    validate_macro_spec(sb, role="seat_b")
    a_hand_mode = sa.get("belief_hand_mode", "off")
    b_hand_mode = sb.get("belief_hand_mode", "off")
    eff_a_leaf_mgn_w = float(sa.get("term_mgn_w", 0.15)) if a_leaf_mgn_w is None else float(a_leaf_mgn_w)
    eff_b_leaf_mgn_w = float(sb.get("term_mgn_w", 0.15)) if b_leaf_mgn_w is None else float(b_leaf_mgn_w)
    a_score_scale = float(sa.get("score_center_scale", score_scale))
    b_score_scale = float(sb.get("score_center_scale", score_scale))
    _assert_model_obs_contract(model_a, sa, role="seat_a")
    _assert_model_obs_contract(model_b, sb, role="seat_b")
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
    exp_a_maps = _expand_map_pool_for_split(map_pool) if (int(pipeline_runners) >= 2 and packed_active and int(n_deals) >= 2) else None
    exp_b_maps = _expand_map_pool_for_split(b_map_pool) if (exp_a_maps is not None and b_map_pool) else None
    use_dual_pipeline = (
        int(pipeline_runners) >= 2
        and packed_active
        and int(n_deals) >= 2
        and exp_a_maps is not None
        and (not b_map_pool or exp_b_maps is not None)
    )
    split_deals = int(n_deals) // 2 if use_dual_pipeline else int(n_deals)
    if use_dual_pipeline:
        assert exp_a_maps is not None
        games_0 = games[: split_deals * 2]
        games_1 = games[split_deals * 2 :]
        runner = arknova_rs.MacroH2HRunner(
            games_0,
            sa,
            sb,
            det_base_seed=int(seed_base) + 99991,
            num_threads=int(num_threads),
            max_batch_size=eff_bs,
            use_py_rng=False,
            map_pool=exp_a_maps,
            b_map_pool=exp_b_maps,
            max_seats=ms_a,
        )
        runner_1: Any = arknova_rs.MacroH2HRunner(
            games_1,
            sa,
            sb,
            det_base_seed=int(seed_base) + 99991,
            num_threads=int(num_threads),
            max_batch_size=eff_bs,
            use_py_rng=False,
            map_pool=_rotate_list(exp_a_maps, split_deals),
            b_map_pool=_rotate_list(exp_b_maps, split_deals) if exp_b_maps else None,
            max_seats=ms_a,
        )
    else:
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
        runner_1 = None

    a_priv_eff = bool(sa.get("kind") in ("macro", "gumbel") and not a_obs_value)
    b_priv_eff = bool(sb.get("kind") in ("macro", "gumbel") and not b_obs_value)
    can_merge_same = (
        bool(merge_same_model)
        and (model_b is model_a)
        and enc_b == enc_a
        and ms_b == ms_a
        and enc_v21_b == enc_v21_a
        and enc_v20_b == enc_v20_a
        and hist_b == hist_a
        and a_priv_eff == b_priv_eff
        and bool(b_obs_value) == bool(a_obs_value)
        and eff_b_leaf_mgn_w == eff_a_leaf_mgn_w
        and b_score_scale == a_score_scale
        and bool(b_need_aux) == bool(a_need_aux)
        and apply_vrank_b == apply_vrank_a
        and use_vsearch_b == use_vsearch_a
        and b_hand_mode == a_hand_mode
        and hasattr(runner, "set_merge_same_model")
    )
    if can_merge_same:
        runner.set_merge_same_model(True)
        if runner_1 is not None:
            runner_1.set_merge_same_model(True)

    saved_fb: list[tuple[Any, Any]] = []
    saved_strict: list[tuple[Any, bool]] = []
    seen_mdl_ids: set[int] = set()
    for mdl in (model_a, model_b):
        if id(mdl) in seen_mdl_ids:
            continue
        seen_mdl_ids.add(id(mdl))
        if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
            saved_fb.append((mdl, mdl.fixed_board_id))
            mdl.fixed_board_id = None
        if (bool(getattr(mdl, "enc_v20", False)) or bool(getattr(mdl, "use_v20_public_history", False))) and hasattr(
            mdl, "strict_v20_inputs"
        ):
            saved_strict.append((mdl, bool(mdl.strict_v20_inputs)))
            mdl.strict_v20_inputs = True

    buf_a: PinnedStagingBuffer | None = None
    buf_b: PinnedStagingBuffer | None = None
    buf_a1: PinnedStagingBuffer | None = None
    buf_b1: PinnedStagingBuffer | None = None
    v21_buf_a: PinnedV21SlabBuffer | None = None
    v21_buf_b: PinnedV21SlabBuffer | None = None
    v21_buf_a1: PinnedV21SlabBuffer | None = None
    v21_buf_b1: PinnedV21SlabBuffer | None = None
    if packed_active:
        a_priv_alloc = bool(sa.get("kind") in ("macro", "gumbel") and not a_obs_value)
        b_priv_alloc = bool(sb.get("kind") in ("macro", "gumbel") and not b_obs_value)
        a_hist_alloc = bool(sa["collect_history"])
        b_hist_alloc = bool(sb["collect_history"])
        init_opt_cap = max(65536, eff_bs * 64)
        pin_mem = dev.type == "cuda"
        same_buf_shape = (
            (not enc_v21_a)
            and (not enc_v21_b)
            and enc_b == enc_a
            and ms_b == ms_a
            and enc_v20_b == enc_v20_a
            and b_hist_alloc == a_hist_alloc
            and (b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc))
        )
        same_v21_buf_shape = (
            enc_v21_a
            and enc_v21_b
            and (b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc))
        )

        def _make_buf_pair() -> tuple[PinnedStagingBuffer | None, PinnedStagingBuffer | None]:
            ba = (
                None
                if enc_v21_a
                else PinnedStagingBuffer(
                    eff_bs,
                    encoder_version=enc_a,
                    max_seats=ms_a,
                    privileged=a_priv_alloc,
                    option_cap=init_opt_cap,
                    pin_memory=pin_mem,
                    enc_v20=enc_v20_a,
                    collect_history=a_hist_alloc,
                )
            )
            if enc_v21_b:
                bb: PinnedStagingBuffer | None = None
            elif same_buf_shape:
                bb = ba
            else:
                bb = PinnedStagingBuffer(
                    eff_bs,
                    encoder_version=enc_b,
                    max_seats=ms_b,
                    privileged=b_priv_alloc,
                    option_cap=init_opt_cap,
                    pin_memory=pin_mem,
                    enc_v20=enc_v20_b,
                    collect_history=b_hist_alloc,
                )
            return ba, bb

        def _make_v21_buf_pair() -> tuple[PinnedV21SlabBuffer | None, PinnedV21SlabBuffer | None]:
            va = (
                PinnedV21SlabBuffer(
                    eff_bs,
                    privileged=a_priv_alloc,
                    option_cap=init_opt_cap,
                    pin_memory=pin_mem,
                )
                if enc_v21_a
                else None
            )
            if not enc_v21_b:
                vb: PinnedV21SlabBuffer | None = None
            elif same_v21_buf_shape:
                vb = va
            else:
                vb = PinnedV21SlabBuffer(
                    eff_bs,
                    privileged=b_priv_alloc,
                    option_cap=init_opt_cap,
                    pin_memory=pin_mem,
                )
            return va, vb

        buf_a, buf_b = _make_buf_pair()
        v21_buf_a, v21_buf_b = _make_v21_buf_pair()
        if use_dual_pipeline:
            buf_a1, buf_b1 = _make_buf_pair()
            v21_buf_a1, v21_buf_b1 = _make_v21_buf_pair()
        _assert_model_obs_contract(model_a, sa, buf=buf_a, role="seat_a")
        _assert_model_obs_contract(model_b, sb, buf=buf_b, role="seat_b")

    cg_a: CudaGraphPolicyRunner | Arkos22GraphRunner | None = None
    cg_b: CudaGraphPolicyRunner | Arkos22GraphRunner | None = None
    if packed_active and cuda_graph:
        cg_a = (
            Arkos22GraphRunner(
                model_a,
                use_bf16=use_bf16,
                allow_rocm=allow_rocm,
                capture_value_graph=capture_value_graph,
            )
            if enc_v21_a
            else CudaGraphPolicyRunner(
                model_a,
                use_bf16=use_bf16,
                allow_rocm=allow_rocm,
                capture_value_graph=capture_value_graph,
            )
        )
        cg_b = (
            cg_a
            if (model_b is model_a)
            else (
                Arkos22GraphRunner(
                    model_b,
                    use_bf16=use_bf16,
                    allow_rocm=allow_rocm,
                    capture_value_graph=capture_value_graph,
                )
                if enc_v21_b
                else CudaGraphPolicyRunner(
                    model_b,
                    use_bf16=use_bf16,
                    allow_rocm=allow_rocm,
                    capture_value_graph=capture_value_graph,
                )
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

    def _fetch_v21_into(
        r_obj: Any,
        va: PinnedV21SlabBuffer | None,
        vb: PinnedV21SlabBuffer | None,
    ) -> tuple[tuple[int, str, dict[str, Any]] | None, int]:
        """Zero-copy `next_batch_into_v21` fetch into pinned `torch.Tensor` views with idempotent resize."""
        if (va is None and vb is None) or (not hasattr(r_obj, "next_batch_into_v21")):
            nxt_v21 = r_obj.next_batch_v21()
            if nxt_v21 is None:
                return None, 0
            return (int(nxt_v21[0]), str(nxt_v21[1]), nxt_v21[2]), 0
        first_v = va if va is not None else vb
        assert first_v is not None
        resizes_v = 0
        while True:
            second_v_dict = None if (vb is None or vb is first_v) else vb.rust_dict
            try:
                meta_v = r_obj.next_batch_into_v21(first_v.rust_dict, second_v_dict)
                break
            except BufferError as exc:
                msg = str(exc)
                if "option buffer overflow" in msg or "M=" in msg:
                    m_match = _OPT_OVERFLOW_RE.search(msg)
                    max_cap = max(
                        va.option_cap if va is not None else 0,
                        vb.option_cap if vb is not None else 0,
                    )
                    needed = int(m_match.group(1)) if m_match else (max_cap * 2)
                    if va is not None:
                        va.ensure_option_cap(needed)
                    if vb is not None and vb is not va:
                        vb.ensure_option_cap(needed)
                    resizes_v += 1
                elif "B=" in msg:
                    b_match = re.search(r"B=(\d+)", msg)
                    pk_match = re.search(r"pack_len=(\d+)", msg)
                    need_b = int(b_match.group(1)) if b_match else (first_v.batch_cap * 2)
                    need_pk = int(pk_match.group(1)) if pk_match else first_v.max_pack_len
                    if va is not None:
                        va.ensure_state_cap(need_b, need_pk)
                    if vb is not None and vb is not va:
                        vb.ensure_state_cap(need_b, need_pk)
                    resizes_v += 1
                else:
                    raise
        if meta_v is None:
            return None, resizes_v
        mid_v, kind_v, bs_v, tot_opts_v, pk_v, priv_v = meta_v
        target_v = va if (int(mid_v) == 0 and va is not None) else (vb if vb is not None else first_v)
        assert target_v is not None
        v21_batch = target_v.as_v21_batch(
            n=int(bs_v),
            m=int(tot_opts_v),
            pack_len=int(pk_v),
            include_priv=bool(priv_v),
            include_options=(str(kind_v) not in ("value", "root_belief")),
        )
        return (int(mid_v), str(kind_v), v21_batch), resizes_v

    try:
        if packed_active and use_dual_pipeline:
            assert runner_1 is not None
            runners_p = [runner, runner_1]
            bufs_p = [(buf_a, buf_b, v21_buf_a, v21_buf_b), (buf_a1, buf_b1, v21_buf_a1, v21_buf_b1)]

            def _fetch_packed_batch(
                r_obj: Any,
                ba: PinnedStagingBuffer | None,
                bb: PinnedStagingBuffer | None,
                va: PinnedV21SlabBuffer | None,
                vb: PinnedV21SlabBuffer | None,
            ) -> tuple[Any, int, float]:
                t_r0 = time.perf_counter()
                resizes_local = 0
                if enc_v21_a or enc_v21_b:
                    peek = r_obj.peek_next_batch()
                    if peek is None:
                        return None, 0, time.perf_counter() - t_r0
                    peek_mid = int(peek[0])
                    if (peek_mid == 0 and enc_v21_a) or (peek_mid == 1 and enc_v21_b):
                        nxt_v21, rsz_v = _fetch_v21_into(r_obj, va, vb)
                        if nxt_v21 is None:
                            return None, rsz_v, time.perf_counter() - t_r0
                        return ("v21", nxt_v21[0], nxt_v21[1], nxt_v21[2]), rsz_v, time.perf_counter() - t_r0
                first_buf = ba if ba is not None else bb
                assert first_buf is not None
                second_dict = None if (bb is None or bb is first_buf) else bb.rust_dict
                while True:
                    try:
                        meta = r_obj.next_batch_into(first_buf.rust_dict, second_dict)
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        if "option buffer overflow" not in msg and "M=" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        max_cap = max(
                            ba.option_cap if ba is not None else 0,
                            bb.option_cap if bb is not None else 0,
                        )
                        needed = int(m_match.group(1)) if m_match else (max_cap * 2)
                        if ba is not None:
                            ba.ensure_option_cap(needed)
                        if bb is not None and bb is not ba:
                            bb.ensure_option_cap(needed)
                        resizes_local += 1
                if meta is None:
                    return None, resizes_local, time.perf_counter() - t_r0
                return ("packed", meta), resizes_local, time.perf_counter() - t_r0

            def _submit_and_fetch_packed(
                r_obj: Any,
                ba: PinnedStagingBuffer | None,
                bb: PinnedStagingBuffer | None,
                va: PinnedV21SlabBuffer | None,
                vb: PinnedV21SlabBuffer | None,
                kind_prev: str,
                l_prev: np.ndarray,
                v_prev: np.ndarray,
                rt_prev: np.ndarray | None,
                rb_prev: np.ndarray | None,
                pr_prev: np.ndarray | None,
                bf_prev: np.ndarray | None,
                bh_prev: np.ndarray | None,
                s2_prev: np.ndarray | None,
                oi_prev: np.ndarray | None,
            ) -> tuple[Any, int, float]:
                t_r0 = time.perf_counter()
                if kind_prev == "root_belief":
                    if oi_prev is not None:
                        r_obj.submit_evals(
                            l_prev,
                            v_prev,
                            belief_final=bf_prev,
                            belief_hand=bh_prev,
                            s2_gap=s2_prev,
                            opp_intent=oi_prev,
                        )
                    else:
                        r_obj.submit_evals(
                            l_prev,
                            v_prev,
                            belief_final=bf_prev,
                            belief_hand=bh_prev,
                            s2_gap=s2_prev,
                        )
                elif rt_prev is not None or rb_prev is not None or pr_prev is not None:
                    r_obj.submit_evals(
                        l_prev,
                        v_prev,
                        aux_rem_turns=rt_prev,
                        aux_rem_breaks=rb_prev,
                        aux_proj_race=pr_prev,
                    )
                else:
                    r_obj.submit_evals(l_prev, v_prev)
                sub_dt = time.perf_counter() - t_r0
                meta, rsz, nxt_dt = _fetch_packed_batch(r_obj, ba, bb, va, vb)
                return meta, rsz, sub_dt + nxt_dt

            def _eval_packed_gpu(
                r_obj: Any, ba: PinnedStagingBuffer | None, bb: PinnedStagingBuffer | None, nxt_meta: Any
            ) -> tuple[
                str,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
            ]:
                nonlocal a_batches, b_batches, a_pol_st, a_val_st, a_pv_st, a_bel_st
                nonlocal b_pol_st, b_val_st, b_pv_st, b_bel_st, a_gpu_s, b_gpu_s
                mode_tag = nxt_meta[0]
                if mode_tag == "v21":
                    _, mid, kind, v21_batch = nxt_meta
                    bs = int(v21_batch["batch_size"])
                    tg0 = time.perf_counter()
                    if mid == 0:
                        if can_merge_same and hasattr(r_obj, "last_batch_side_counts"):
                            sc_a, sc_b = r_obj.last_batch_side_counts()
                        else:
                            sc_a, sc_b = bs, 0
                        a_batches += 1
                        es_cg_a = cg_a if isinstance(cg_a, Arkos22GraphRunner) else None
                        if kind == "policy":
                            a_pol_st += sc_a
                            b_pol_st += sc_b
                            l_np = _forward_v21_policy_only(model_a, v21_batch, dev, use_bf16, cg_runner=es_cg_a)
                            v_np = empty_f32
                        elif kind == "value":
                            a_val_st += sc_a
                            b_val_st += sc_b
                            l_np = empty_f32
                            sc_np = (
                                v21_batch["score_center"]
                                if "score_center" in v21_batch
                                else (
                                    r_obj.last_value_score_centers()
                                    if hasattr(r_obj, "last_value_score_centers")
                                    else 0.0
                                )
                            )
                            v_np, _, _, _ = _forward_v21_value_only(
                                model_a, v21_batch, dev, use_bf16,
                                obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                score_center=sc_np, score_scale=a_score_scale,
                                cg_runner=es_cg_a, use_vsearch=use_vsearch_a,
                            )
                        elif kind in ("policy_value", "policy_and_value"):
                            a_pv_st += sc_a
                            b_pv_st += sc_b
                            l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                model_a, v21_batch, dev, use_bf16,
                                obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                score_scale=a_score_scale, cg_runner=es_cg_a, use_vsearch=use_vsearch_a,
                            )
                        else:
                            raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=0): {kind!r}")
                        dt_gpu = time.perf_counter() - tg0
                        if can_merge_same and bs > 0:
                            a_gpu_s += dt_gpu * (sc_a / bs)
                            b_gpu_s += dt_gpu * (sc_b / bs)
                        else:
                            a_gpu_s += dt_gpu
                    else:
                        b_batches += 1
                        es_cg_b = cg_b if isinstance(cg_b, Arkos22GraphRunner) else None
                        if kind == "policy":
                            b_pol_st += bs
                            l_np = _forward_v21_policy_only(model_b, v21_batch, dev, use_bf16, cg_runner=es_cg_b)
                            v_np = empty_f32
                        elif kind == "value":
                            b_val_st += bs
                            l_np = empty_f32
                            sc_np = (
                                v21_batch["score_center"]
                                if "score_center" in v21_batch
                                else (
                                    r_obj.last_value_score_centers()
                                    if hasattr(r_obj, "last_value_score_centers")
                                    else 0.0
                                )
                            )
                            v_np, _, _, _ = _forward_v21_value_only(
                                model_b, v21_batch, dev, use_bf16,
                                obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                score_center=sc_np, score_scale=b_score_scale,
                                cg_runner=es_cg_b, use_vsearch=use_vsearch_b,
                            )
                        elif kind in ("policy_value", "policy_and_value"):
                            b_pv_st += bs
                            l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                model_b, v21_batch, dev, use_bf16,
                                obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                score_scale=b_score_scale, cg_runner=es_cg_b, use_vsearch=use_vsearch_b,
                            )
                        else:
                            raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=1): {kind!r}")
                        b_gpu_s += time.perf_counter() - tg0
                    return kind, l_np, v_np, None, None, None, None, None, None, None

                mid, kind, bs, tot_opts, pk, _priv_flag = nxt_meta[1]
                tg0 = time.perf_counter()
                rt_np = rb_np = pr_np = None
                bf_np = bh_np = s2_np = oi_np = None
                if mid == 0:
                    assert ba is not None
                    if can_merge_same and hasattr(r_obj, "last_batch_side_counts"):
                        sc_a, sc_b = r_obj.last_batch_side_counts()
                    else:
                        sc_a, sc_b = bs, 0
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += sc_a
                        b_pol_st += sc_b
                        l_np = _forward_packed_policy_only(
                            model_a, ba, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_a
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += sc_a
                        b_val_st += sc_b
                        l_np = empty_f32
                        sc_np = (
                            r_obj.last_value_score_centers()
                            if hasattr(r_obj, "last_value_score_centers")
                            else 0.0
                        )
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_a,
                            ba,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=a_score_scale,
                            need_aux=a_need_aux,
                            cg_runner=cg_a,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    elif kind == "root_belief":
                        a_bel_st += sc_a
                        b_bel_st += sc_b
                        l_np = empty_f32
                        v_np = empty_f32
                        hist_np = (
                            None
                            if ("pub_history" in ba.rust_dict)
                            else (
                                r_obj.last_root_belief_history()
                                if hasattr(r_obj, "last_root_belief_history")
                                else None
                            )
                        )
                        bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                            model_a,
                            ba,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            pub_history_np=hist_np,
                            belief_hand_mode=a_hand_mode,
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        a_pv_st += sc_a
                        b_pv_st += sc_b
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                            model_a,
                            ba,
                            bs,
                            tot_opts,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_scale=a_score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=0): {kind!r}")
                    dt_gpu = time.perf_counter() - tg0
                    if can_merge_same and bs > 0:
                        a_gpu_s += dt_gpu * (sc_a / bs)
                        b_gpu_s += dt_gpu * (sc_b / bs)
                    else:
                        a_gpu_s += dt_gpu
                else:
                    assert bb is not None
                    b_batches += 1
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_packed_policy_only(
                            model_b, bb, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_b
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        sc_np = (
                            r_obj.last_value_score_centers()
                            if hasattr(r_obj, "last_value_score_centers")
                            else 0.0
                        )
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_b,
                            bb,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=b_score_scale,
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
                            if ("pub_history" in bb.rust_dict)
                            else (
                                r_obj.last_root_belief_history()
                                if hasattr(r_obj, "last_root_belief_history")
                                else None
                            )
                        )
                        bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                            model_b,
                            bb,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            pub_history_np=hist_np,
                            belief_hand_mode=b_hand_mode,
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        b_pv_st += bs
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                            model_b,
                            bb,
                            bs,
                            tot_opts,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_scale=b_score_scale,
                            need_aux=b_need_aux,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=1): {kind!r}")
                    b_gpu_s += time.perf_counter() - tg0
                return kind, l_np, v_np, rt_np, rb_np, pr_np, bf_np, bh_np, s2_np, oi_np

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as rust_exec:
                futs: list[concurrent.futures.Future[Any] | None] = [
                    None,
                    rust_exec.submit(
                        _fetch_packed_batch,
                        runners_p[1],
                        bufs_p[1][0],
                        bufs_p[1][1],
                        bufs_p[1][2],
                        bufs_p[1][3],
                    ),
                ]
                meta0, rsz0, rdt0 = _fetch_packed_batch(
                    runners_p[0], bufs_p[0][0], bufs_p[0][1], bufs_p[0][2], bufs_p[0][3]
                )
                opt_resizes += rsz0
                rust_s += rdt0
                metas: list[Any] = [meta0, None]
                done_p = [meta0 is None, False]
                cur = 0
                while not (done_p[0] and done_p[1]):
                    if done_p[cur]:
                        cur = 1 - cur
                        if metas[cur] is None and futs[cur] is not None:
                            m_next, rsz_n, rdt_n = futs[cur].result()
                            futs[cur] = None
                            opt_resizes += rsz_n
                            rust_s += rdt_n
                            metas[cur] = m_next
                            if m_next is None:
                                done_p[cur] = True
                                continue
                    if metas[cur] is None:
                        assert futs[cur] is not None
                        m_next, rsz_n, rdt_n = futs[cur].result()
                        futs[cur] = None
                        opt_resizes += rsz_n
                        rust_s += rdt_n
                        metas[cur] = m_next
                        if m_next is None:
                            done_p[cur] = True
                            cur = 1 - cur
                            continue

                    # Main thread runs GPU forward on `cur` while background thread finishes `1 - cur` Rust step!
                    eval_pack = _eval_packed_gpu(
                        runners_p[cur], bufs_p[cur][0], bufs_p[cur][1], metas[cur]
                    )
                    metas[cur] = None
                    other = 1 - cur
                    if not done_p[other] and metas[other] is None and futs[other] is not None:
                        m_oth, rsz_o, rdt_o = futs[other].result()
                        futs[other] = None
                        opt_resizes += rsz_o
                        rust_s += rdt_o
                        metas[other] = m_oth
                        if m_oth is None:
                            done_p[other] = True

                    if done_p[other]:
                        # Only `cur` remains: step synchronously (no overlap partner left)
                        m_cur, rsz_c, rdt_c = _submit_and_fetch_packed(
                            runners_p[cur],
                            bufs_p[cur][0],
                            bufs_p[cur][1],
                            bufs_p[cur][2],
                            bufs_p[cur][3],
                            *eval_pack,
                        )
                        opt_resizes += rsz_c
                        rust_s += rdt_c
                        metas[cur] = m_cur
                        if m_cur is None:
                            done_p[cur] = True
                    else:
                        # Overlap `cur` Rust submit+encode on worker thread with `other` GPU forward on main thread!
                        futs[cur] = rust_exec.submit(
                            _submit_and_fetch_packed,
                            runners_p[cur],
                            bufs_p[cur][0],
                            bufs_p[cur][1],
                            bufs_p[cur][2],
                            bufs_p[cur][3],
                            *eval_pack,
                        )
                        cur = other
        elif packed_active:
            while True:
                tr0 = time.perf_counter()
                if enc_v21_a or enc_v21_b:
                    peek = runner.peek_next_batch()
                    if peek is None:
                        rust_s += time.perf_counter() - tr0
                        break
                    peek_mid = int(peek[0])
                    if (peek_mid == 0 and enc_v21_a) or (peek_mid == 1 and enc_v21_b):
                        nxt_v21, rsz_v = _fetch_v21_into(runner, v21_buf_a, v21_buf_b)
                        opt_resizes += rsz_v
                        rust_s += time.perf_counter() - tr0
                        if nxt_v21 is None:
                            break
                        mid, kind, v21_batch = nxt_v21
                        bs = int(v21_batch["batch_size"])
                        tg0 = time.perf_counter()
                        if mid == 0:
                            if can_merge_same and hasattr(runner, "last_batch_side_counts"):
                                sc_a, sc_b = runner.last_batch_side_counts()
                            else:
                                sc_a, sc_b = bs, 0
                            a_batches += 1
                            es_cg_a = cg_a if isinstance(cg_a, Arkos22GraphRunner) else None
                            if kind == "policy":
                                a_pol_st += sc_a
                                b_pol_st += sc_b
                                l_np = _forward_v21_policy_only(model_a, v21_batch, dev, use_bf16, cg_runner=es_cg_a)
                                v_np = empty_f32
                            elif kind == "value":
                                a_val_st += sc_a
                                b_val_st += sc_b
                                l_np = empty_f32
                                sc_np = (
                                    v21_batch["score_center"]
                                    if "score_center" in v21_batch
                                    else (
                                        runner.last_value_score_centers()
                                        if hasattr(runner, "last_value_score_centers")
                                        else 0.0
                                    )
                                )
                                v_np, _, _, _ = _forward_v21_value_only(
                                    model_a, v21_batch, dev, use_bf16,
                                    obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                    score_center=sc_np, score_scale=a_score_scale,
                                    cg_runner=es_cg_a, use_vsearch=use_vsearch_a,
                                )
                            elif kind in ("policy_value", "policy_and_value"):
                                a_pv_st += sc_a
                                b_pv_st += sc_b
                                l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                    model_a, v21_batch, dev, use_bf16,
                                    obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                    score_scale=a_score_scale, cg_runner=es_cg_a, use_vsearch=use_vsearch_a,
                                )
                            else:
                                raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=0): {kind!r}")
                            dt_gpu = time.perf_counter() - tg0
                            if can_merge_same and bs > 0:
                                a_gpu_s += dt_gpu * (sc_a / bs)
                                b_gpu_s += dt_gpu * (sc_b / bs)
                            else:
                                a_gpu_s += dt_gpu
                        else:
                            b_batches += 1
                            es_cg_b = cg_b if isinstance(cg_b, Arkos22GraphRunner) else None
                            if kind == "policy":
                                b_pol_st += bs
                                l_np = _forward_v21_policy_only(model_b, v21_batch, dev, use_bf16, cg_runner=es_cg_b)
                                v_np = empty_f32
                            elif kind == "value":
                                b_val_st += bs
                                l_np = empty_f32
                                sc_np = (
                                    v21_batch["score_center"]
                                    if "score_center" in v21_batch
                                    else (
                                        runner.last_value_score_centers()
                                        if hasattr(runner, "last_value_score_centers")
                                        else 0.0
                                    )
                                )
                                v_np, _, _, _ = _forward_v21_value_only(
                                    model_b, v21_batch, dev, use_bf16,
                                    obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                    score_center=sc_np, score_scale=b_score_scale,
                                    cg_runner=es_cg_b, use_vsearch=use_vsearch_b,
                                )
                            elif kind in ("policy_value", "policy_and_value"):
                                b_pv_st += bs
                                l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                    model_b, v21_batch, dev, use_bf16,
                                    obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                    score_scale=b_score_scale, cg_runner=es_cg_b, use_vsearch=use_vsearch_b,
                                )
                            else:
                                raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=1): {kind!r}")
                            b_gpu_s += time.perf_counter() - tg0
                        tr1 = time.perf_counter()
                        runner.submit_evals(l_np, v_np)
                        rust_s += time.perf_counter() - tr1
                        continue
                first_buf = buf_a if buf_a is not None else buf_b
                assert first_buf is not None
                second_dict = None if (buf_b is None or buf_b is first_buf) else buf_b.rust_dict
                while True:
                    try:
                        nxt_p = runner.next_batch_into(first_buf.rust_dict, second_dict)
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        if "option buffer overflow" not in msg and "M=" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        max_cap = max(
                            buf_a.option_cap if buf_a is not None else 0,
                            buf_b.option_cap if buf_b is not None else 0,
                        )
                        needed = int(m_match.group(1)) if m_match else (max_cap * 2)
                        if buf_a is not None:
                            buf_a.ensure_option_cap(needed)
                        if buf_b is not None and buf_b is not buf_a:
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
                    if can_merge_same and hasattr(runner, "last_batch_side_counts"):
                        sc_a, sc_b = runner.last_batch_side_counts()
                    else:
                        sc_a, sc_b = bs, 0
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += sc_a
                        b_pol_st += sc_b
                        l_np = _forward_packed_policy_only(
                            model_a, buf_a, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_a
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += sc_a
                        b_val_st += sc_b
                        l_np = empty_f32
                        sc_np = (
                            runner.last_value_score_centers()
                            if hasattr(runner, "last_value_score_centers")
                            else 0.0
                        )
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_a,
                            buf_a,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=a_score_scale,
                            need_aux=a_need_aux,
                            cg_runner=cg_a,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    elif kind == "root_belief":
                        a_bel_st += sc_a
                        b_bel_st += sc_b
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
                            model_a,
                            buf_a,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            pub_history_np=hist_np,
                            belief_hand_mode=a_hand_mode,
                        )
                    elif kind in ("policy_value", "policy_and_value"):
                        a_pv_st += sc_a
                        b_pv_st += sc_b
                        l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                            model_a,
                            buf_a,
                            bs,
                            tot_opts,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_scale=a_score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    else:
                        raise ValueError(f"Unknown MacroBatchKind in MacroH2HRunner (mid=0): {kind!r}")
                    dt_gpu = time.perf_counter() - tg0
                    if can_merge_same and bs > 0:
                        a_gpu_s += dt_gpu * (sc_a / bs)
                        b_gpu_s += dt_gpu * (sc_b / bs)
                    else:
                        a_gpu_s += dt_gpu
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
                        sc_np = (
                            runner.last_value_score_centers()
                            if hasattr(runner, "last_value_score_centers")
                            else 0.0
                        )
                        v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                            model_b,
                            buf_b,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=b_score_scale,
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
                            model_b,
                            buf_b,
                            bs,
                            pk,
                            dev,
                            use_bf16,
                            pub_history_np=hist_np,
                            belief_hand_mode=b_hand_mode,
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
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_scale=b_score_scale,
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
                if "fp16_slab" in batch:
                    bs = int(batch["batch_size"])
                    tg0 = time.perf_counter()
                    if mid == 0:
                        a_batches += 1
                        if kind == "policy":
                            a_pol_st += bs
                            l_np = _forward_v21_policy_only(model_a, batch, dev, use_bf16)
                            v_np = empty_f32
                        elif kind == "value":
                            a_val_st += bs
                            l_np = empty_f32
                            sc_np = batch.get("score_center", 0.0)
                            v_np, _, _, _ = _forward_v21_value_only(
                                model_a, batch, dev, use_bf16,
                                obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                score_center=sc_np, score_scale=a_score_scale,
                                use_vsearch=use_vsearch_a,
                            )
                        elif kind in ("policy_value", "policy_and_value"):
                            a_pv_st += bs
                            l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                model_a, batch, dev, use_bf16,
                                obs_only=a_obs_value, leaf_mgn_w=eff_a_leaf_mgn_w,
                                score_scale=a_score_scale, use_vsearch=use_vsearch_a,
                            )
                        else:
                            raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=0): {kind!r}")
                        a_gpu_s += time.perf_counter() - tg0
                    else:
                        b_batches += 1
                        if kind == "policy":
                            b_pol_st += bs
                            l_np = _forward_v21_policy_only(model_b, batch, dev, use_bf16)
                            v_np = empty_f32
                        elif kind == "value":
                            b_val_st += bs
                            l_np = empty_f32
                            sc_np = batch.get("score_center", 0.0)
                            v_np, _, _, _ = _forward_v21_value_only(
                                model_b, batch, dev, use_bf16,
                                obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                score_center=sc_np, score_scale=b_score_scale,
                                use_vsearch=use_vsearch_b,
                            )
                        elif kind in ("policy_value", "policy_and_value"):
                            b_pv_st += bs
                            l_np, v_np, _, _, _ = _forward_v21_policy_value(
                                model_b, batch, dev, use_bf16,
                                obs_only=b_obs_value, leaf_mgn_w=eff_b_leaf_mgn_w,
                                score_scale=b_score_scale, use_vsearch=use_vsearch_b,
                            )
                        else:
                            raise ValueError(f"Unsupported MacroBatchKind for Arkos22ESNet (mid=1): {kind!r}")
                        b_gpu_s += time.perf_counter() - tg0
                    tr1 = time.perf_counter()
                    runner.submit_evals(l_np, v_np)
                    rust_s += time.perf_counter() - tr1
                    continue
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
                        sc_np = batch.get("score_center", 0.0)
                        v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                            model_a,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=a_obs_value,
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=a_score_scale,
                            need_aux=a_need_aux,
                            apply_vrank=apply_vrank_a,
                            use_vsearch=use_vsearch_a,
                        )
                    elif kind == "root_belief":
                        a_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                            model_a, batch, pk, dev, use_bf16, belief_hand_mode=a_hand_mode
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
                            leaf_mgn_w=eff_a_leaf_mgn_w,
                            score_scale=a_score_scale,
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
                        sc_np = batch.get("score_center", 0.0)
                        v_np, rt_np, rb_np, pr_np = _forward_unpacked_value_only(
                            model_b,
                            batch,
                            pk,
                            dev,
                            use_bf16,
                            obs_only=b_obs_value,
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_center=sc_np,
                            score_scale=b_score_scale,
                            need_aux=b_need_aux,
                            apply_vrank=apply_vrank_b,
                            use_vsearch=use_vsearch_b,
                        )
                    elif kind == "root_belief":
                        b_bel_st += bs
                        l_np = empty_f32
                        v_np = empty_f32
                        bf_np, bh_np, s2_np, oi_np = _forward_unpacked_root_belief(
                            model_b, batch, pk, dev, use_bf16, belief_hand_mode=b_hand_mode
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
                            leaf_mgn_w=eff_b_leaf_mgn_w,
                            score_scale=b_score_scale,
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
        for mdl, st_flag in saved_strict:
            mdl.strict_v20_inputs = st_flag

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0

    if use_dual_pipeline:
        assert runner_1 is not None
        raw = list(runner.results()) + list(runner_1.results())
        tel = _merge_tel_dicts([runner.telemetry(), runner_1.telemetry()])
    else:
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
    nonfast_map_mgns: list[float] = []
    per_game_rows: list[dict[str, Any]] = []

    deal_wr: list[float] = []
    deal_mgn: list[float] = []
    deal_fast_mgn: list[float] = []
    deal_nonfast_mgn: list[float] = []
    deal_ef_a: list[float] = []
    deal_ef_opp: list[float] = []
    deal_def: list[float] = []

    for d in range(int(n_deals)):
        d_wr: list[float] = []
        d_mgn: list[float] = []
        d_ef_a: list[float] = []
        d_ef_opp: list[float] = []
        d_def: list[float] = []
        d_map: str | None = None
        for s_off in range(2):
            r = raw[d * 2 + s_off]
            a_seat = int(r["seat_a"])
            b_seat = 1 - a_seat
            mname = str(r.get("map_name", "map0"))
            d_map = mname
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
            else:
                nonfast_map_mgns.append(mgn_a)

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
                d_ef_a.append(ef_a)
                d_ef_opp.append(ef_b)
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
            dm = float(np.mean(d_mgn))
            deal_mgn.append(dm)
            if d_map in FAST_RUSH_MAPS:
                deal_fast_mgn.append(dm)
            else:
                deal_nonfast_mgn.append(dm)
            if len(d_def) == 2:
                deal_ef_a.append(float(np.mean(d_ef_a)))
                deal_ef_opp.append(float(np.mean(d_ef_opp)))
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
        return mu, se, t_st, _two_sided_p(t_st, df=int(arr.size) - 1)

    wr_mean, se_wr, t_wr, p_wr = _paired_stats(deal_wr, null_mean=0.5)
    mgn_mean, se_mgn, t_mgn, p_mgn = _paired_stats(deal_mgn, null_mean=0.0)
    fast_mean, se_fast, t_fast, p_fast = _paired_stats(deal_fast_mgn, null_mean=0.0)
    nonfast_mean, se_nonfast, t_nonfast, p_nonfast = _paired_stats(deal_nonfast_mgn, null_mean=0.0)
    ef_a_paired_mean, se_ef_a, _t_ef_a, _p_ef_a = _paired_stats(deal_ef_a, null_mean=0.0)
    ef_opp_paired_mean, se_ef_opp, _t_ef_opp, _p_ef_opp = _paired_stats(deal_ef_opp, null_mean=0.0)
    def_mean, se_def, t_def, p_def = _paired_stats(deal_def, null_mean=0.0)
    power_stats = compute_paired_power_stats(deal_mgn)

    a_tot_st = a_pol_st + a_val_st + a_pv_st + a_bel_st
    b_tot_st = b_pol_st + b_val_st + b_pv_st + b_bel_st
    compute_parity: dict[str, Any] = {
        "pol_states_a": a_pol_st,
        "pol_states_b": b_pol_st,
        "pol_states_ratio_ab": round(a_pol_st / b_pol_st, 3) if b_pol_st > 0 else None,
        "val_states_a": a_val_st,
        "val_states_b": b_val_st,
        "val_states_ratio_ab": round(a_val_st / b_val_st, 3) if b_val_st > 0 else None,
        "total_states_a": a_tot_st,
        "total_states_b": b_tot_st,
        "total_states_ratio_ab": round(a_tot_st / b_tot_st, 3) if b_tot_st > 0 else None,
        "gpu_time_ratio_ab": round(a_gpu_s / b_gpu_s, 3) if b_gpu_s > 1e-9 else None,
    }
    power_warnings: list[str] = []
    if len(deal_mgn) < 100:
        power_warnings.append(
            f"LOW POWER: paired deals={len(deal_mgn)} < 100 (80% MDE={power_stats['mde_80pct_vp']} VP; "
            "treat small VP/WR differences as inconclusive)."
        )
    elif power_stats["mde_80pct_vp"] is not None and float(power_stats["mde_80pct_vp"]) > 2.0:
        power_warnings.append(
            f"MODERATE/LOW POWER: paired deals={len(deal_mgn)} (SD={power_stats['paired_sd']} VP, "
            f"80% MDE={power_stats['mde_80pct_vp']} VP, power@+1VP={power_stats['power_at_1vp']*100:.1f}%, "
            f"power@+2VP={power_stats['power_at_2vp']*100:.1f}%); use --sprt for sequential expansion."
        )
    if len(deal_fast_mgn) < 30:
        power_warnings.append(
            f"LOW POWER (FastVP): paired fast_deals={len(deal_fast_mgn)} < 30 "
            "(FastVP SE is typically 3-5 VP; do not judge fast-map impact without exact Student-t SE/p!)."
        )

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
    v8_tel = {k: tel[k] for k in V8_TELEMETRY_KEYS if k in tel}
    side_b_tel = tel.get("side_b") or {}
    v5_tel_b = {k: side_b_tel[k] for k in V5_TELEMETRY_KEYS if k in side_b_tel}
    belief_tel_b = {k: side_b_tel[k] for k in BELIEF_TELEMETRY_KEYS if k in side_b_tel}
    v6_tel_b = {k: side_b_tel[k] for k in V6_TELEMETRY_KEYS if k in side_b_tel}
    v8_tel_b = {k: side_b_tel[k] for k in V8_TELEMETRY_KEYS if k in side_b_tel}

    deals_int = int(n_deals)
    seed_base_int = int(seed_base)
    seed_range = [seed_base_int, seed_base_int + deals_int - 1] if deals_int > 0 else []
    summary: dict[str, Any] = {
        "label": label,
        "preset_a": preset_a if preset_a is not None else str(sa.get("kind", "custom")),
        "preset_b": preset_b if preset_b is not None else str(sb.get("kind", "custom")),
        "seed_base": seed_base_int,
        "deals": deals_int,
        "n_deals": deals_int,
        "seed_range": seed_range,
        "apply_vrank_a": apply_vrank_a,
        "apply_vrank_b": apply_vrank_b,
        "use_vsearch_a": use_vsearch_a,
        "use_vsearch_b": use_vsearch_b,
        "value_head_a": (
            "obs"
            if a_obs_value
            else (
                _arkos22_value_head(use_vsearch_a)
                if enc_v21_a
                else (
                    "search"
                    if (
                        bool(getattr(model_a, "use_vsearch", False))
                        if use_vsearch_a is None
                        else bool(use_vsearch_a)
                    )
                    else "rl"
                )
            )
        ),
        "value_head_b": (
            "obs"
            if b_obs_value
            else (
                _arkos22_value_head(use_vsearch_b)
                if enc_v21_b
                else (
                    "search"
                    if (
                        bool(getattr(model_b, "use_vsearch", False))
                        if use_vsearch_b is None
                        else bool(use_vsearch_b)
                    )
                    else "rl"
                )
            )
        ),
        "n_players": 2,
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": round(float(np.mean(win_shares)) if win_shares else 0.0, 4),
        "paired_wr": round(wr_mean, 4),
        "se_wr": round(se_wr, 4),
        "t_wr": round(t_wr, 3),
        "p_wr": round(p_wr, 6),
        "paired_vp": round(mgn_mean, 3),
        "se_vp": round(se_mgn, 3),
        "t_vp": round(t_mgn, 3),
        "p_vp": round(p_mgn, 6),
        "paired_sd": power_stats["paired_sd"],
        "mde_80pct_vp": power_stats["mde_80pct_vp"],
        "power_at_1vp": power_stats["power_at_1vp"],
        "power_at_2vp": power_stats["power_at_2vp"],
        "power": power_stats,
        "p_value_method": "exact_student_t",
        "fast_maps_vp": round(fast_mean, 3) if deal_fast_mgn else (round(float(np.mean(fast_map_mgns)), 3) if fast_map_mgns else None),
        "se_fast_vp": round(se_fast, 3) if deal_fast_mgn else None,
        "t_fast_vp": round(t_fast, 3) if deal_fast_mgn else None,
        "p_fast_vp": round(p_fast, 6) if deal_fast_mgn else None,
        "fast_maps_deals": len(deal_fast_mgn),
        "fast_maps_games": len(fast_map_mgns),
        "nonfast_maps_vp": round(nonfast_mean, 3) if deal_nonfast_mgn else (round(float(np.mean(nonfast_map_mgns)), 3) if nonfast_map_mgns else None),
        "se_nonfast_vp": round(se_nonfast, 3) if deal_nonfast_mgn else None,
        "t_nonfast_vp": round(t_nonfast, 3) if deal_nonfast_mgn else None,
        "p_nonfast_vp": round(p_nonfast, 6) if deal_nonfast_mgn else None,
        "nonfast_maps_deals": len(deal_nonfast_mgn),
        "nonfast_maps_games": len(nonfast_map_mgns),
        "ef": {
            "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
            "ef_game_opp": round(float(np.mean(ef_opp_all)), 4) if ef_opp_all else None,
            "paired_ef_a": round(ef_a_paired_mean, 4) if deal_ef_a else None,
            "se_ef_a": round(se_ef_a, 4) if deal_ef_a else None,
            "paired_ef_opp": round(ef_opp_paired_mean, 4) if deal_ef_opp else None,
            "se_ef_opp": round(se_ef_opp, 4) if deal_ef_opp else None,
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
        "compute_parity": compute_parity,
        "power_warnings": power_warnings,
        "by_seat": by_seat,
        "by_map": by_map,
        "audit_a": agg_a,
        "audit_opp": agg_opp,
        "v5_telemetry": v5_tel,
        "belief_telemetry": belief_tel,
        "v6_telemetry": v6_tel,
        "v8_telemetry": v8_tel,
        "v5_telemetry_b": v5_tel_b,
        "belief_telemetry_b": belief_tel_b,
        "v6_telemetry_b": v6_tel_b,
        "v8_telemetry_b": v8_tel_b,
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
            "pol_states_ratio_ab": compute_parity["pol_states_ratio_ab"],
            "val_states_ratio_ab": compute_parity["val_states_ratio_ab"],
            "gpu_time_ratio_ab": compute_parity["gpu_time_ratio_ab"],
            "option_resizes": opt_resizes,
            "packed_active": packed_active,
            "merge_same_model": can_merge_same,
            "max_batch_size": eff_bs,
            "cg_a": cg_a.stats() if cg_a is not None else None,
            "cg_b": cg_b.stats() if (cg_b is not None and cg_b is not cg_a) else None,
        },
        "per_game": per_game_rows,
    }
    return summary


def _merge_tel_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for d in dicts:
        for k, v in d.items():
            if isinstance(v, dict):
                prev = out.get(k)
                if isinstance(prev, dict):
                    merged_sub = dict(prev)
                    for sk, sv in v.items():
                        if isinstance(sv, (tuple, list)) and isinstance(merged_sub.get(sk), (tuple, list)):
                            merged_sub[sk] = [int(a) + int(b) for a, b in zip(merged_sub[sk], sv)]
                        elif isinstance(sv, (int, float)) and isinstance(merged_sub.get(sk), (int, float)):
                            merged_sub[sk] = merged_sub[sk] + sv
                        elif isinstance(sv, dict) and isinstance(merged_sub.get(sk), dict):
                            merged_sub[sk] = _merge_tel_dicts([merged_sub[sk], sv])
                        else:
                            merged_sub[sk] = sv
                    out[k] = merged_sub
                else:
                    out[k] = _merge_tel_dicts([v])
            elif isinstance(v, list):
                prev = out.get(k)
                if isinstance(prev, list) and len(prev) == len(v) and all(isinstance(x, (int, float)) for x in v):
                    out[k] = [a + b for a, b in zip(prev, v)]
                else:
                    out[k] = list(v)
            elif isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
            else:
                out[k] = v
    return out


def merge_h2h_block_summaries(
    blocks: list[dict[str, Any]],
    *,
    label: str,
    sprt_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge disjoint contiguous H2H block summaries into one exact aggregated summary (`RT-65`)."""
    if not blocks:
        raise ValueError("merge_h2h_block_summaries requires at least 1 block")
    if len(blocks) == 1 and sprt_info is None:
        return dict(blocks[0])

    first = blocks[0]
    per_game_rows: list[dict[str, Any]] = []
    for blk in blocks:
        per_game_rows.extend(blk.get("per_game") or [])

    wins = sum(int(b["wins"]) for b in blocks)
    losses = sum(int(b["losses"]) for b in blocks)
    ties = sum(int(b["ties"]) for b in blocks)
    failed = sum(int(b["failed"]) for b in blocks)
    truncated = sum(int(b["truncated"]) for b in blocks)
    n_games = sum(int(b["n_games"]) for b in blocks)
    n_deals = sum(int(b["n_deals"]) for b in blocks)
    seed_base = int(first["seed_base"])
    seed_end = max(int(b["seed_range"][1]) for b in blocks if b.get("seed_range"))

    # Reconstruct exact per-deal paired metrics from per_game rows (grouped by deal seed)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    win_shares: list[float] = []
    fast_map_mgns: list[float] = []
    nonfast_map_mgns: list[float] = []
    ef_a_all: list[float] = []
    ef_opp_all: list[float] = []
    by_seat_acc: dict[int, dict[str, list[float]]] = {
        0: {"wr": [], "mgn": [], "ef_a": [], "def": []},
        1: {"wr": [], "mgn": [], "ef_a": [], "def": []},
    }
    by_map_acc: dict[str, dict[str, list[float]]] = {}
    for row in per_game_rows:
        if row.get("status") in ("failed", "truncated"):
            continue
        seed_i = int(row["seed"])
        by_seed.setdefault(seed_i, []).append(row)
        a_seat = int(row["seat_a"])
        mname = str(row["map"])
        winners_r = [int(x) for x in row["winners"]]
        ws = (1.0 if len(winners_r) == 1 else 0.5) if a_seat in winners_r else 0.0
        mgn_a = float(row["margin_a"])
        win_shares.append(ws)
        if mname in FAST_RUSH_MAPS:
            fast_map_mgns.append(mgn_a)
        else:
            nonfast_map_mgns.append(mgn_a)
        ef_a = row.get("ef_a")
        d_ef = row.get("delta_ef")
        if ef_a is not None and d_ef is not None:
            ef_a_all.append(float(ef_a))
            ef_opp_all.append(float(ef_a) - float(d_ef))
            by_seat_acc[a_seat]["ef_a"].append(float(ef_a))
            by_seat_acc[a_seat]["def"].append(float(d_ef))
        by_seat_acc[a_seat]["wr"].append(ws)
        by_seat_acc[a_seat]["mgn"].append(mgn_a)
        bm = by_map_acc.setdefault(mname, {"wr": [], "mgn": [], "ef_a": [], "def": []})
        bm["wr"].append(ws)
        bm["mgn"].append(mgn_a)
        if ef_a is not None and d_ef is not None:
            bm["ef_a"].append(float(ef_a))
            bm["def"].append(float(d_ef))

    deal_wr: list[float] = []
    deal_mgn: list[float] = []
    deal_fast_mgn: list[float] = []
    deal_nonfast_mgn: list[float] = []
    deal_ef_a: list[float] = []
    deal_ef_opp: list[float] = []
    deal_def: list[float] = []
    for seed_i in sorted(by_seed):
        rows_s = by_seed[seed_i]
        if len(rows_s) != 2:
            continue
        w_pair = []
        m_pair = []
        efa_pair = []
        efo_pair = []
        def_pair = []
        mname = str(rows_s[0]["map"])
        for r in rows_s:
            a_s = int(r["seat_a"])
            wr_r = [int(x) for x in r["winners"]]
            w_pair.append((1.0 if len(wr_r) == 1 else 0.5) if a_s in wr_r else 0.0)
            m_pair.append(float(r["margin_a"]))
            if r.get("ef_a") is not None and r.get("delta_ef") is not None:
                efa_pair.append(float(r["ef_a"]))
                efo_pair.append(float(r["ef_a"]) - float(r["delta_ef"]))
                def_pair.append(float(r["delta_ef"]))
        deal_wr.append(float(np.mean(w_pair)))
        dm = float(np.mean(m_pair))
        deal_mgn.append(dm)
        if mname in FAST_RUSH_MAPS:
            deal_fast_mgn.append(dm)
        else:
            deal_nonfast_mgn.append(dm)
        if len(def_pair) == 2:
            deal_ef_a.append(float(np.mean(efa_pair)))
            deal_ef_opp.append(float(np.mean(efo_pair)))
            deal_def.append(float(np.mean(def_pair)))

    def _pstats(vals: list[float], null_mean: float = 0.0) -> tuple[float, float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0, 1.0
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(arr.mean())
        if arr.size < 2:
            return mu, 0.0, 0.0, 1.0
        se = float(arr.std(ddof=1) / math.sqrt(arr.size))
        t_st = (mu - null_mean) / se if se > 1e-12 else 0.0
        return mu, se, t_st, _two_sided_p(t_st, df=int(arr.size) - 1)

    wr_mean, se_wr, t_wr, p_wr = _pstats(deal_wr, null_mean=0.5)
    mgn_mean, se_mgn, t_mgn, p_mgn = _pstats(deal_mgn, null_mean=0.0)
    fast_mean, se_fast, t_fast, p_fast = _pstats(deal_fast_mgn, null_mean=0.0)
    nonfast_mean, se_nonfast, t_nonfast, p_nonfast = _pstats(deal_nonfast_mgn, null_mean=0.0)
    ef_a_pm, se_ef_a, _, _ = _pstats(deal_ef_a, null_mean=0.0)
    ef_o_pm, se_ef_opp, _, _ = _pstats(deal_ef_opp, null_mean=0.0)
    def_mean, se_def, t_def, p_def = _pstats(deal_def, null_mean=0.0)
    power_stats = compute_paired_power_stats(deal_mgn)

    a_pol_st = sum(int(b["perf"]["a_pol_states"]) for b in blocks)
    b_pol_st = sum(int(b["perf"]["b_pol_states"]) for b in blocks)
    a_val_st = sum(int(b["perf"]["a_val_states"]) for b in blocks)
    b_val_st = sum(int(b["perf"]["b_val_states"]) for b in blocks)
    a_pv_st = sum(int(b["perf"]["a_pv_states"]) for b in blocks)
    b_pv_st = sum(int(b["perf"]["b_pv_states"]) for b in blocks)
    a_bel_st = sum(int(b["perf"]["a_bel_states"]) for b in blocks)
    b_bel_st = sum(int(b["perf"]["b_bel_states"]) for b in blocks)
    a_gpu_s = sum(float(b["perf"]["a_gpu_s"]) for b in blocks)
    b_gpu_s = sum(float(b["perf"]["b_gpu_s"]) for b in blocks)
    rust_s = sum(float(b["perf"]["rust_s"]) for b in blocks)
    elapsed_s = sum(float(b["perf"]["elapsed_s"]) for b in blocks)
    a_batches = sum(int(b["perf"]["a_batches"]) for b in blocks)
    b_batches = sum(int(b["perf"]["b_batches"]) for b in blocks)
    opt_resizes = sum(int(b["perf"]["option_resizes"]) for b in blocks)
    a_tot_st = a_pol_st + a_val_st + a_pv_st + a_bel_st
    b_tot_st = b_pol_st + b_val_st + b_pv_st + b_bel_st
    compute_parity = {
        "pol_states_a": a_pol_st,
        "pol_states_b": b_pol_st,
        "pol_states_ratio_ab": round(a_pol_st / b_pol_st, 3) if b_pol_st > 0 else None,
        "val_states_a": a_val_st,
        "val_states_b": b_val_st,
        "val_states_ratio_ab": round(a_val_st / b_val_st, 3) if b_val_st > 0 else None,
        "total_states_a": a_tot_st,
        "total_states_b": b_tot_st,
        "total_states_ratio_ab": round(a_tot_st / b_tot_st, 3) if b_tot_st > 0 else None,
        "gpu_time_ratio_ab": round(a_gpu_s / b_gpu_s, 3) if b_gpu_s > 1e-9 else None,
    }
    tel = _merge_tel_dicts([b.get("telemetry") or {} for b in blocks])
    v5_tel = {k: tel[k] for k in V5_TELEMETRY_KEYS if k in tel}
    belief_tel = {k: tel[k] for k in BELIEF_TELEMETRY_KEYS if k in tel}
    v6_tel = {k: tel[k] for k in V6_TELEMETRY_KEYS if k in tel}
    v8_tel = {k: tel[k] for k in V8_TELEMETRY_KEYS if k in tel}
    side_b_tel = tel.get("side_b") or {}
    v5_tel_b = {k: side_b_tel[k] for k in V5_TELEMETRY_KEYS if k in side_b_tel}
    belief_tel_b = {k: side_b_tel[k] for k in BELIEF_TELEMETRY_KEYS if k in side_b_tel}
    v6_tel_b = {k: side_b_tel[k] for k in V6_TELEMETRY_KEYS if k in side_b_tel}
    v8_tel_b = {k: side_b_tel[k] for k in V8_TELEMETRY_KEYS if k in side_b_tel}

    power_warnings: list[str] = []
    if len(deal_mgn) < 100:
        power_warnings.append(
            f"LOW POWER: paired deals={len(deal_mgn)} < 100 (80% MDE={power_stats['mde_80pct_vp']} VP)."
        )
    elif power_stats["mde_80pct_vp"] is not None and float(power_stats["mde_80pct_vp"]) > 2.0:
        power_warnings.append(
            f"MODERATE/LOW POWER: paired deals={len(deal_mgn)} (SD={power_stats['paired_sd']} VP, "
            f"80% MDE={power_stats['mde_80pct_vp']} VP, power@+1VP={power_stats['power_at_1vp']*100:.1f}%, "
            f"power@+2VP={power_stats['power_at_2vp']*100:.1f}%)."
        )
    if len(deal_fast_mgn) < 30:
        power_warnings.append(
            f"LOW POWER (FastVP): paired fast_deals={len(deal_fast_mgn)} < 30."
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

    merged: dict[str, Any] = {
        "label": label,
        "preset_a": first["preset_a"],
        "preset_b": first["preset_b"],
        "seed_base": seed_base,
        "deals": n_deals,
        "n_deals": n_deals,
        "seed_range": [seed_base, seed_end],
        "apply_vrank_a": first.get("apply_vrank_a"),
        "apply_vrank_b": first.get("apply_vrank_b"),
        "use_vsearch_a": first.get("use_vsearch_a"),
        "use_vsearch_b": first.get("use_vsearch_b"),
        "value_head_a": first.get("value_head_a"),
        "value_head_b": first.get("value_head_b"),
        "n_players": 2,
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": round(float(np.mean(win_shares)) if win_shares else 0.0, 4),
        "paired_wr": round(wr_mean, 4),
        "se_wr": round(se_wr, 4),
        "t_wr": round(t_wr, 3),
        "p_wr": round(p_wr, 6),
        "paired_vp": round(mgn_mean, 3),
        "se_vp": round(se_mgn, 3),
        "t_vp": round(t_mgn, 3),
        "p_vp": round(p_mgn, 6),
        "paired_sd": power_stats["paired_sd"],
        "mde_80pct_vp": power_stats["mde_80pct_vp"],
        "power_at_1vp": power_stats["power_at_1vp"],
        "power_at_2vp": power_stats["power_at_2vp"],
        "power": power_stats,
        "p_value_method": "exact_student_t",
        "fast_maps_vp": round(fast_mean, 3) if deal_fast_mgn else None,
        "se_fast_vp": round(se_fast, 3) if deal_fast_mgn else None,
        "t_fast_vp": round(t_fast, 3) if deal_fast_mgn else None,
        "p_fast_vp": round(p_fast, 6) if deal_fast_mgn else None,
        "fast_maps_deals": len(deal_fast_mgn),
        "fast_maps_games": len(fast_map_mgns),
        "nonfast_maps_vp": round(nonfast_mean, 3) if deal_nonfast_mgn else None,
        "se_nonfast_vp": round(se_nonfast, 3) if deal_nonfast_mgn else None,
        "t_nonfast_vp": round(t_nonfast, 3) if deal_nonfast_mgn else None,
        "p_nonfast_vp": round(p_nonfast, 6) if deal_nonfast_mgn else None,
        "nonfast_maps_deals": len(deal_nonfast_mgn),
        "nonfast_maps_games": len(nonfast_map_mgns),
        "ef": {
            "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
            "ef_game_opp": round(float(np.mean(ef_opp_all)), 4) if ef_opp_all else None,
            "paired_ef_a": round(ef_a_pm, 4) if deal_ef_a else None,
            "se_ef_a": round(se_ef_a, 4) if deal_ef_a else None,
            "paired_ef_opp": round(ef_o_pm, 4) if deal_ef_opp else None,
            "se_ef_opp": round(se_ef_opp, 4) if deal_ef_opp else None,
            "paired_delta_ef": round(def_mean, 4),
            "se_delta_ef": round(se_def, 4),
            "t_delta_ef": round(t_def, 3),
            "p_delta_ef": round(p_def, 6),
            "ef_ratio_a": first["ef"].get("ef_ratio_a"),
            "ef_ratio_opp": first["ef"].get("ef_ratio_opp"),
            "delta_ef_ratio": first["ef"].get("delta_ef_ratio"),
        },
        "compute_parity": compute_parity,
        "power_warnings": power_warnings,
        "by_seat": by_seat,
        "by_map": by_map,
        "audit_a": first.get("audit_a"),
        "audit_opp": first.get("audit_opp"),
        "v5_telemetry": v5_tel,
        "belief_telemetry": belief_tel,
        "v6_telemetry": v6_tel,
        "v8_telemetry": v8_tel,
        "v5_telemetry_b": v5_tel_b,
        "belief_telemetry_b": belief_tel_b,
        "v6_telemetry_b": v6_tel_b,
        "v8_telemetry_b": v8_tel_b,
        "telemetry": tel,
        "perf": {
            "elapsed_s": round(elapsed_s, 2),
            "s_per_game": round(elapsed_s / max(1, n_games), 2),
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
            "pol_states_ratio_ab": compute_parity["pol_states_ratio_ab"],
            "val_states_ratio_ab": compute_parity["val_states_ratio_ab"],
            "gpu_time_ratio_ab": compute_parity["gpu_time_ratio_ab"],
            "option_resizes": opt_resizes,
            "packed_active": bool(first["perf"].get("packed_active", True)),
            "cg_a": blocks[-1]["perf"].get("cg_a"),
            "cg_b": blocks[-1]["perf"].get("cg_b"),
        },
        "per_game": per_game_rows,
    }
    if sprt_info is not None:
        merged["sprt"] = sprt_info
    return merged


def run_macro_v5_sprt(
    label: str,
    model_a: Any,
    model_b: Any,
    device: torch.device | str,
    *,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    seed_base: int = 20284000,
    block_deals: int = 100,
    min_deals: int = 200,
    max_deals: int = 800,
    vp0: float = 0.0,
    vp1: float = 1.5,
    alpha: float = 0.05,
    beta: float = 0.05,
    allow_holdout_seed: bool = False,
    out_json: str = "",
    **h2h_kwargs: Any,
) -> dict[str, Any]:
    """Sequential deal-block Wald SPRT evaluation (`RT-65`):
    - Checks the entire `[seed_base, seed_base + max_deals - 1]` interval against sacred Holdout upfront.
    - Runs disjoint contiguous deal blocks of `block_deals`, evaluating paired-VP LLR after each block.
    - Early stops on `H1_ACCEPT` or `H0_REJECT` once `deals_done >= min_deals`, or caps at `max_deals`.
    """
    blk_d = max(1, int(block_deals))
    max_d = max(blk_d, int(max_deals))
    min_d = max(2, min(max_d, int(min_deals)))
    if not allow_holdout_seed:
        assert_non_holdout_seed(int(seed_base), max_d)

    blocks: list[dict[str, Any]] = []
    deal_mgns_all: list[float] = []
    history_rows: list[dict[str, Any]] = []
    done = 0
    decision = "INCONCLUSIVE_MAX_DEALS"
    last_sprt: dict[str, Any] = {}

    while done < max_d:
        cur_d = min(blk_d, max_d - done)
        cur_seed = int(seed_base) + done
        blk_idx = len(blocks) + 1
        blk_res = run_macro_v5_h2h(
            f"{label}_blk{blk_idx}",
            model_a,
            model_b,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_deals=cur_d,
            seed_base=cur_seed,
            **h2h_kwargs,
        )
        blocks.append(blk_res)
        # Extract per-deal paired VP margins from this block
        by_s: dict[int, list[float]] = {}
        for row in blk_res.get("per_game") or []:
            if row.get("status") in ("failed", "truncated"):
                continue
            by_s.setdefault(int(row["seed"]), []).append(float(row["margin_a"]))
        for s_id in sorted(by_s):
            if len(by_s[s_id]) == 2:
                deal_mgns_all.append(float(np.mean(by_s[s_id])))
        done += cur_d
        last_sprt = compute_paired_vp_sprt(
            deal_mgns_all,
            vp0=vp0,
            vp1=vp1,
            alpha=alpha,
            beta=beta,
            min_deals=min_d,
        )
        history_rows.append(
            {
                "block": blk_idx,
                "seed_range": [cur_seed, cur_seed + cur_d - 1],
                "deals_cum": last_sprt["deals"],
                "games_cum": last_sprt["games"],
                "mean_vp": last_sprt["mean_vp"],
                "se_vp": last_sprt["se_vp"],
                "p_vp": last_sprt["p_vp"],
                "llr": last_sprt["llr"],
                "decision": last_sprt["decision"],
            }
        )
        print(
            f"[SPRT {label} blk={blk_idx}] deals={last_sprt['deals']}/{max_d} "
            f"({last_sprt['games']}g) | VP={last_sprt['mean_vp']:+.2f}±{last_sprt['se_vp'] or 0.0:.2f} "
            f"(p={last_sprt['p_vp']:.4f}) | LLR={last_sprt['llr']:+.3f} "
            f"in [{last_sprt['bound_low']:+.3f}, {last_sprt['bound_high']:+.3f}] -> {last_sprt['decision']}",
            flush=True,
        )
        sprt_snapshot = {
            **last_sprt,
            "block_deals": blk_d,
            "max_deals": max_d,
            "blocks_run": len(blocks),
            "history": history_rows,
        }
        if last_sprt["decision"] in ("H1_ACCEPT", "H0_REJECT"):
            decision = str(last_sprt["decision"])
            sprt_snapshot["decision"] = decision
            merged = merge_h2h_block_summaries(blocks, label=label, sprt_info=sprt_snapshot)
            if out_json.strip():
                out_p = Path(out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(merged, indent=2, allow_nan=False), encoding="utf-8")
            return merged
        if out_json.strip():
            sprt_snapshot["decision"] = "RUNNING"
            partial = merge_h2h_block_summaries(blocks, label=label, sprt_info=sprt_snapshot)
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(partial, indent=2, allow_nan=False), encoding="utf-8")

    final_sprt = {
        **last_sprt,
        "block_deals": blk_d,
        "max_deals": max_d,
        "blocks_run": len(blocks),
        "decision": decision,
        "history": history_rows,
    }
    return merge_h2h_block_summaries(blocks, label=label, sprt_info=final_sprt)


def format_h2h_summary_report(res: dict[str, Any]) -> str:
    """Format full paired-SE/t/p + compute-parity + low-power summary report for H2H results."""
    ef = res["ef"]
    cp = res.get("compute_parity") or {}
    if res.get("fast_maps_vp") is not None:
        se_f = res.get("se_fast_vp")
        t_f = res.get("t_fast_vp")
        p_f = res.get("p_fast_vp")
        f_d = res.get("fast_maps_deals", 0)
        f_g = res.get("fast_maps_games", 0)
        fast_str = (
            f"FastVP={res['fast_maps_vp']:+.2f}±{se_f:.2f}(t={t_f:+.2f},p={p_f:.4f},{f_d}d/{f_g}g)"
            if se_f is not None
            else f"FastVP={res['fast_maps_vp']:+.2f}({f_g}g)"
        )
    else:
        fast_str = "FastVP=n/a"

    if res.get("nonfast_maps_vp") is not None:
        se_nf = res.get("se_nonfast_vp")
        t_nf = res.get("t_nonfast_vp")
        p_nf = res.get("p_nonfast_vp")
        nf_d = res.get("nonfast_maps_deals", 0)
        nf_g = res.get("nonfast_maps_games", 0)
        nonfast_str = (
            f"NonFastVP={res['nonfast_maps_vp']:+.2f}±{se_nf:.2f}(t={t_nf:+.2f},p={p_nf:.4f},{nf_d}d/{nf_g}g)"
            if se_nf is not None
            else f"NonFastVP={res['nonfast_maps_vp']:+.2f}({nf_g}g)"
        )
    else:
        nonfast_str = "NonFastVP=n/a"

    pol_r = cp.get("pol_states_ratio_ab")
    val_r = cp.get("val_states_ratio_ab")
    gpu_r = cp.get("gpu_time_ratio_ab")
    comp_str = (
        f"Compute(A/B): pol={f'{pol_r:.3f}x' if pol_r is not None else 'n/a'} "
        f"({cp.get('pol_states_a', 0)}/{cp.get('pol_states_b', 0)}), "
        f"val={f'{val_r:.3f}x' if val_r is not None else 'n/a'} "
        f"({cp.get('val_states_a', 0)}/{cp.get('val_states_b', 0)}), "
        f"gpu={f'{gpu_r:.3f}x' if gpu_r is not None else 'n/a'}"
    )
    bel_str = f" | belief={res['belief_telemetry']}" if res.get("belief_telemetry") else ""
    v6_str = f" | v6={res['v6_telemetry']}" if res.get("v6_telemetry") else ""
    v8_str = f" | v8={res['v8_telemetry']}" if res.get("v8_telemetry") else ""
    pwr = res.get("power") or {}
    mde_val = pwr.get("mde_80pct_vp")
    p1_val = pwr.get("power_at_1vp")
    pwr_str = (
        f" | Power(SD={pwr.get('paired_sd')}, MDE80={mde_val:.2f}VP, pwr@1VP={p1_val*100:.1f}%)"
        if (mde_val is not None and p1_val is not None)
        else ""
    )
    sprt = res.get("sprt")
    sprt_str = (
        f" | SPRT={sprt['decision']}(LLR={sprt['llr']:+.2f} in [{sprt['bound_low']:+.2f},{sprt['bound_high']:+.2f}], blks={sprt['blocks_run']})"
        if sprt
        else ""
    )
    t_wr = res.get("t_wr", 0.0)
    lines = [
        (
            f"[{res['label']}] {res['n_games']}g ({res['wins']}W-{res['losses']}L-{res['ties']}T, "
            f"fail={res['failed']}, trunc={res['truncated']}) | "
            f"WR={res['paired_wr']*100:.1f}%±{res['se_wr']*100:.1f}% (t={t_wr:+.2f}, p={res['p_wr']:.4f}) | "
            f"VP={res['paired_vp']:+.2f}±{res['se_vp']:.2f} (t={res['t_vp']:+.2f}, p={res['p_vp']:.4f}) | "
            f"{fast_str} | {nonfast_str} | "
            f"EF={ef['ef_game_a']} vs {ef['ef_game_opp']} "
            f"(dEF={ef['paired_delta_ef']:+.4f}±{ef['se_delta_ef']:.4f}, t={ef['t_delta_ef']:+.2f}, p={ef['p_delta_ef']:.4f}) | "
            f"{comp_str}{pwr_str}{sprt_str} | {res['perf']['s_per_game']:.2f}s/g | v5={res['v5_telemetry']}{bel_str}{v6_str}{v8_str}"
        )
    ]
    for w in res.get("power_warnings") or []:
        lines.append(f"[LOW-POWER WARNING] {w}")
    return "\n".join(lines)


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
        v18_housing=bool(enc_v >= 18 or getattr(model, "enc_v20", False)),
        max_seats=max_seats,
        privileged=True,
        use_public_info_v2=True,
        enc_v20=bool(getattr(model, "enc_v20", False)),
        collect_history=bool(getattr(model, "use_v20_public_history", False)),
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
            st_e = (
                model._run_policy_trunk(inp_e, mg_e, batch=tbatch_val)
                if getattr(model, "pol_v20_side", None) is not None
                else model._run_policy_trunk(inp_e, mg_e)
            )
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
            _ = (
                model._run_policy_trunk(inp_e, mg_e, batch=tbatch_val)
                if getattr(model, "pol_v20_side", None) is not None
                else model._run_policy_trunk(inp_e, mg_e)
            )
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
        description=(
            "MacroSearch v4.3-Clean Paired H2H Harness & Graph Micro-Benchmark "
            "(disproved v5 E1/E2b/E2c, M1.1/1.2/1.3, S2, OppIntent CLI flags archived)."
        )
    )
    ap.add_argument("--ckpt-a", type=str, required=True, help="Seat A checkpoint (e.g. ema_45b_multihead.pt)")
    ap.add_argument("--ckpt-b", type=str, default="", help="Seat B checkpoint (default: same as --ckpt-a)")
    _PRESET_CHOICES = [
        "greedy",
        "light",
        "e0",
        "v43",
        "v43_fast",
        "v43_titan",
        "v41_titan",
        "v9_fast",
        "v9_titan",
        "v10_light",
        "v10_fast",
        "v10_pro",
        "v10_apex",
        "m0b",
        "v7_turbo",
        "v7_turbo_fast",
        "v7_turbo_hq",
        "v8_macro_fast",
        "v8_macro_s2a",
        "v8_macro_online_med",
        "v8_macro_online_high",
        "v8_macro_titan",
    ]
    ap.add_argument("--preset-a", type=str, default="v43_fast", choices=_PRESET_CHOICES)
    ap.add_argument("--preset-b", type=str, default="greedy", choices=_PRESET_CHOICES)
    ap.add_argument("--label", type=str, default="", help="Optional matchup label override")
    # Seat A search & BeliefNet / Legacy-reproduction A/B flags
    _add_bool_pair(ap, "use-learned-belief", "Toggle learned root BeliefNet determinization on Seat A")
    ap.add_argument(
        "--belief-final-temp",
        type=float,
        default=None,
        help="Learned final-card belief INVERSE-temperature multiplier (larger = sharper: 0.80 > 0.50; <=0 disables) (Seat A)",
    )
    ap.add_argument(
        "--belief-final-min-turn",
        type=int,
        default=None,
        help="Min opp turns before final-card belief weighting (default: 13; pass 10 to reproduce legacy 18793/18796) (Seat A)",
    )
    ap.add_argument(
        "--belief-hand-beta",
        type=float,
        default=None,
        help="DEPRECATED legacy hidden-hand tag belief beta (default: 0.0; requires --belief-hand-mode legacy) (Seat A)",
    )
    ap.add_argument(
        "--belief-hand-mode",
        type=str,
        default=None,
        choices=["off", "legacy"],
        help="Hidden-hand belief sampling mode (Seat A): off (default) | legacy (DEPRECATED: pre-Clean 18793/18796 H2H only)",
    )
    _add_bool_pair(
        ap,
        "dynamic-score-center",
        "Toggle Dynamic Score Center (root_vp_lead vs unified c=0.0 on both terminal and non-terminal leaves) on Seat A",
    )
    _add_bool_pair(
        ap,
        "legacy-nonterm-score-center-zero",
        "Legacy A/B flag: force score_center=0.0 on non-terminal leaves even when dynamic_score_center=True (Seat A)",
    )
    ap.add_argument(
        "--legacy-soft-term-anchor-turns",
        "--soft-term-anchor-turns",
        dest="legacy_soft_term_anchor_turns",
        type=int,
        default=None,
        help="Terminal TD-anchor ramp turns (default: 2 in C*_Uniform; pass 0 to switch to exact tv terminal_anchor_mode=1) (Seat A)",
    )
    ap.add_argument(
        "--terminal-anchor-mode",
        type=int,
        default=None,
        choices=[0, 1, 2],
        help="Terminal anchor mode (0=TD ramp if soft>0 else v4.1 blend; 1=strict exact tv [0%% anchor]; 2=exact tv + no endgame anchors) (Seat A)",
    )
    ap.add_argument(
        "--exact-terminal-only",
        action="store_true",
        default=False,
        help="Force strict exact terminal value `tv` (sets terminal_anchor_mode=1, soft_term_anchor_turns=0) (Seat A)",
    )
    ap.add_argument(
        "--build-per-bucket",
        type=int,
        default=None,
        help="Max hex-placement candidates per ActBuild building category bucket (default: 1; >=2 compares multiple hex sites) (Seat A)",
    )
    ap.add_argument(
        "--me-next-cands",
        type=int,
        default=None,
        help="3-ply actor follow-up candidates (requires >=2 for 3-ply; 0 runs 2-ply; 1 warns and degenerates to 2-ply) (Seat A)",
    )
    ap.add_argument("--halving-first-worlds", type=int, default=None, help="Stage-0 sequential halving worlds (0 disables halving) (Seat A)")
    ap.add_argument("--opp-pikl-eta", type=float, default=None, help="piKL-Boltzmann opponent reply inverse temperature (Seat A)")
    ap.add_argument("--leaf-mgn-w", type=float, default=None, help="Leaf & terminal VP-margin blend weight (default: spec['term_mgn_w'] = 0.15) (Seat A)")
    ap.add_argument("--time-budget-ms", type=int, default=None, help="Stage-boundary time budget in ms (Seat A; use 0 for H2H)")
    ap.add_argument("--macro-pac-t-stop", type=float, default=None, help="Dimensionless paired-CRN PAC early-stop threshold (0.0=OFF) (Seat A)")
    ap.add_argument("--macro-pac-min-worlds", type=int, default=None, help="Minimum matched CRN worlds before PAC can stop (hard floor >=8) (Seat A)")
    ap.add_argument("--macro-pac-batch-worlds", type=int, default=None, help="Mini-batch world chunk size for PAC checking (Seat A)")
    ap.add_argument("--macro-low-roi-worlds", type=int, default=None, help="World cap for ActionDraft & DiscardFinal only (0=OFF, floor >=8) (Seat A)")
    ap.add_argument("--macro-late-boost-min-turn", type=int, default=None, help="Per-player turn threshold for late-game world boost (0=OFF) (Seat A)")
    ap.add_argument("--macro-late-boost-worlds", type=int, default=None, help="Extra Stage-1 worlds on high-leverage mid/late frames when turn_pp >= min_turn (Seat A)")
    ap.add_argument("--macro-selective-3ply", "--macro-selective-3ply-me-cands", dest="macro_selective_3ply", type=int, default=None, help="Selective 3-Ply actor follow-up cands (>=2 enables, 0 disables) (Seat A)")
    ap.add_argument("--macro-selective-3ply-min-turn", type=int, default=None, help="Per-player turn threshold for Selective 3-Ply (default 12) (Seat A)")
    ap.add_argument("--macro-selective-3ply-z", type=float, default=None, help="Dimensionless closeness |t_pure| < z threshold for Selective 3-Ply (Seat A)")
    ap.add_argument("--macro-selective-3ply-worlds", type=int, default=None, help="Stage-2 3-ply CRN world budget on top-2 finalists (Seat A)")
    # Seat B search & BeliefNet / Legacy-reproduction A/B flags
    _add_bool_pair(ap, "b-use-learned-belief", "Toggle learned root BeliefNet determinization on Seat B")
    ap.add_argument(
        "--b-belief-final-temp",
        type=float,
        default=None,
        help="Learned final-card belief INVERSE-temperature multiplier (larger = sharper: 0.80 > 0.50; <=0 disables) (Seat B)",
    )
    ap.add_argument(
        "--b-belief-final-min-turn",
        type=int,
        default=None,
        help="Min opp turns before final-card belief weighting (default: 13; pass 10 for legacy 18793/18796) (Seat B)",
    )
    ap.add_argument(
        "--b-belief-hand-beta",
        type=float,
        default=None,
        help="DEPRECATED legacy hidden-hand tag belief beta (default: 0.0; requires --b-belief-hand-mode legacy) (Seat B)",
    )
    ap.add_argument(
        "--b-belief-hand-mode",
        type=str,
        default=None,
        choices=["off", "legacy"],
        help="Hidden-hand belief sampling mode (Seat B): off (default) | legacy (DEPRECATED: pre-Clean 18793/18796 H2H only)",
    )
    _grp_b_dsc = ap.add_mutually_exclusive_group(required=False)
    _grp_b_dsc.add_argument(
        "--b-dynamic-score-center",
        dest="b_dynamic_score_center",
        action="store_true",
        default=None,
        help="Enable Dynamic Score Center (root_vp_lead) on Seat B",
    )
    _grp_b_dsc.add_argument(
        "--b-no-dynamic-score-center",
        "--no-b-dynamic-score-center",
        dest="b_dynamic_score_center",
        action="store_false",
        default=None,
        help="Disable Dynamic Score Center (force unified c=0.0 on both terminal and non-terminal leaves) on Seat B",
    )
    _add_bool_pair(
        ap,
        "b-legacy-nonterm-score-center-zero",
        "Legacy A/B flag: force score_center=0.0 on non-terminal leaves even when dynamic_score_center=True (Seat B)",
    )
    ap.add_argument(
        "--b-legacy-soft-term-anchor-turns",
        "--b-soft-term-anchor-turns",
        dest="b_legacy_soft_term_anchor_turns",
        type=int,
        default=None,
        help="Terminal TD-anchor ramp turns (default: 2 in C*_Uniform; pass 0 to switch to exact tv terminal_anchor_mode=1) (Seat B)",
    )
    ap.add_argument(
        "--b-terminal-anchor-mode",
        type=int,
        default=None,
        choices=[0, 1, 2],
        help="Terminal anchor mode (0=TD ramp if soft>0 else v4.1 blend; 1=strict exact tv [0%% anchor]; 2=exact tv + no endgame anchors) (Seat B)",
    )
    ap.add_argument(
        "--b-exact-terminal-only",
        action="store_true",
        default=False,
        help="Force strict exact terminal value `tv` (sets terminal_anchor_mode=1, soft_term_anchor_turns=0) (Seat B)",
    )
    ap.add_argument(
        "--b-build-per-bucket",
        type=int,
        default=None,
        help="Max hex-placement candidates per ActBuild building category bucket (default: 1; >=2 compares multiple hex sites) (Seat B)",
    )
    ap.add_argument(
        "--b-me-next-cands",
        type=int,
        default=None,
        help="3-ply actor follow-up candidates (requires >=2 for 3-ply; 0 runs 2-ply; 1 warns and degenerates to 2-ply) (Seat B)",
    )
    ap.add_argument("--b-halving-first-worlds", type=int, default=None, help="Stage-0 sequential halving worlds (0 disables halving) (Seat B)")
    ap.add_argument("--b-opp-pikl-eta", type=float, default=None, help="piKL-Boltzmann opponent reply inverse temperature (Seat B)")
    ap.add_argument("--b-leaf-mgn-w", type=float, default=None, help="Leaf & terminal VP-margin blend weight (default: spec['term_mgn_w'] = 0.15) (Seat B)")
    ap.add_argument("--b-time-budget-ms", type=int, default=None, help="Stage-boundary time budget in ms (Seat B; use 0 for H2H)")
    ap.add_argument("--b-macro-pac-t-stop", type=float, default=None, help="Dimensionless paired-CRN PAC early-stop threshold (0.0=OFF) (Seat B)")
    ap.add_argument("--b-macro-pac-min-worlds", type=int, default=None, help="Minimum matched CRN worlds before PAC can stop (hard floor >=8) (Seat B)")
    ap.add_argument("--b-macro-pac-batch-worlds", type=int, default=None, help="Mini-batch world chunk size for PAC checking (Seat B)")
    ap.add_argument("--b-macro-low-roi-worlds", type=int, default=None, help="World cap for ActionDraft & DiscardFinal only (0=OFF, floor >=8) (Seat B)")
    ap.add_argument("--b-macro-late-boost-min-turn", type=int, default=None, help="Per-player turn threshold for late-game world boost (0=OFF) (Seat B)")
    ap.add_argument("--b-macro-late-boost-worlds", type=int, default=None, help="Extra Stage-1 worlds on high-leverage mid/late frames when turn_pp >= min_turn (Seat B)")
    ap.add_argument("--b-macro-selective-3ply", "--b-macro-selective-3ply-me-cands", dest="b_macro_selective_3ply", type=int, default=None, help="Selective 3-Ply actor follow-up cands (>=2 enables, 0 disables) (Seat B)")
    ap.add_argument("--b-macro-selective-3ply-min-turn", type=int, default=None, help="Per-player turn threshold for Selective 3-Ply (default 12) (Seat B)")
    ap.add_argument("--b-macro-selective-3ply-z", type=float, default=None, help="Dimensionless closeness |t_pure| < z threshold for Selective 3-Ply (Seat B)")
    ap.add_argument("--b-macro-selective-3ply-worlds", type=int, default=None, help="Stage-2 3-ply CRN world budget on top-2 finalists (Seat B)")

    ap.add_argument("--n-deals", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20261300)
    # RT-65: Sequential Wald SPRT mode over disjoint deal blocks
    ap.add_argument("--sprt", action="store_true", default=False, help="Enable sequential Wald SPRT over disjoint deal blocks (RT-65)")
    ap.add_argument("--sprt-block-deals", type=int, default=100, help="Paired deals per sequential SPRT block (default: 100 = 200g)")
    ap.add_argument("--sprt-min-deals", type=int, default=200, help="Minimum paired deals before SPRT early stopping (default: 200 = 400g)")
    ap.add_argument("--sprt-max-deals", type=int, default=800, help="Maximum paired deals cap for SPRT (default: 800 = 1600g)")
    ap.add_argument("--sprt-vp0", type=float, default=0.0, help="SPRT null hypothesis mean paired VP (default: 0.0)")
    ap.add_argument("--sprt-vp1", type=float, default=1.5, help="SPRT alternative hypothesis mean paired VP (default: 1.5)")
    ap.add_argument("--sprt-alpha", type=float, default=0.05, help="SPRT Type-I error rate alpha (default: 0.05)")
    ap.add_argument("--sprt-beta", type=float, default=0.05, help="SPRT Type-II error rate beta (default: 0.05)")
    ap.add_argument("--maps", type=str, default="25maps", help="Comma-separated maps or preset (map0, 25maps)")
    ap.add_argument(
        "--a-obs-value",
        action="store_true",
        default=False,
        help=(
            "Use public V_obs instead of privileged V_world on Seat A search leaves (default: False; "
            "production/benchmark search leaves default to privileged V_world on determinized worlds; "
            "note per RT-62: prod ema_45b_multihead.pt V_obs was trained with pool_fraction=0.0 [sequential "
            "100.52%%/ECE=0.0143], while pre-commit simultaneous-frame queries exhibit a separate OOD shortcut)"
        ),
    )
    ap.add_argument(
        "--b-obs-value",
        action="store_true",
        default=False,
        help=(
            "Use public V_obs instead of privileged V_world on Seat B search leaves (default: False; "
            "production/benchmark search leaves default to privileged V_world on determinized worlds; "
            "see --a-obs-value note per RT-62)"
        ),
    )
    _add_bool_pair(ap, "apply-vrank-a", "Toggle vrank_mlp residual value refinement on Seat A")
    _add_bool_pair(ap, "apply-vrank-b", "Toggle vrank_mlp residual value refinement on Seat B")
    _add_bool_pair(
        ap,
        "use-vsearch-a",
        "Toggle V_search search-calibrated value head on Seat A (Arkos22 defaults to v_rl; True requires trained v_search)",
    )
    _add_bool_pair(
        ap,
        "use-vsearch-b",
        "Toggle V_search search-calibrated value head on Seat B (Arkos22 defaults to v_rl; True requires trained v_search)",
    )
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=0, help="Cap PyTorch CPU threads (>0)")
    ap.add_argument(
        "--max-batch-size",
        type=int,
        default=None,
        help="Max search batch size (default: auto 3072 on CUDA same-model merge, else 2048)",
    )
    ap.add_argument("--pipeline-runners", type=int, default=1, choices=[1, 2], help="Dual ping-pong Rust/GPU pipelining (2 hides Rust latency behind GPU)")
    _add_bool_pair(
        ap,
        "merge-same-model",
        "Coalesce mid=0/1 queues when both seats run the identical checkpoint & forward mode (default: auto ON when ckpt_b == ckpt_a)",
    )
    ap.add_argument("--fast-inference", action="store_true", default=False, help="Enable folded-table & Associative 2-GEMM HexGNN fast inference on eval models")
    ap.add_argument("--spec-a-json", type=str, default="", help="Optional JSON dict of extra MacroConfig overrides for Seat A")
    ap.add_argument("--spec-b-json", type=str, default="", help="Optional JSON dict of extra MacroConfig overrides for Seat B")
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
        total_check_deals = args.sprt_max_deals if args.sprt else args.n_deals
        assert_non_holdout_seed(args.seed_base, total_check_deals)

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
        model_a, _ = load_search_checkpoint(args.ckpt_a, device, use_ema=True)
        model_a.eval()
        if args.fast_inference and hasattr(model_a, "enable_fast_inference"):
            model_a.enable_fast_inference(use_bf16=use_bf16)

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
            model_b, _ = load_search_checkpoint(args.ckpt_b, device, use_ema=True)
            model_b.eval()
            if args.fast_inference and hasattr(model_b, "enable_fast_inference"):
                model_b.enable_fast_inference(use_bf16=use_bf16)
        else:
            model_b = model_a

        is_v21_a = _is_arkos22_model(model_a)
        is_v21_b = _is_arkos22_model(model_b)
        ms_a = int(getattr(model_a, "max_seats", 2))
        ms_b = int(getattr(model_b, "max_seats", 2))
        overrides_a = json.loads(args.spec_a_json) if args.spec_a_json.strip() else None
        overrides_b = json.loads(args.spec_b_json) if args.spec_b_json.strip() else None
        spec_a = build_v5_macro_spec(
            preset=args.preset_a,
            max_seats=ms_a,
            v18_housing=(int(getattr(model_a, "encoder_version", 18)) >= 18),
            enc_v20=bool((not is_v21_a) and getattr(model_a, "enc_v20", False)),
            enc_v21=is_v21_a,
            collect_history=bool(is_v21_a or getattr(model_a, "use_v20_public_history", False)),
            obs_value=args.a_obs_value,
            time_budget_ms=args.time_budget_ms,
            use_learned_belief=args.use_learned_belief,
            belief_final_temp=args.belief_final_temp,
            belief_final_min_turn=args.belief_final_min_turn,
            belief_hand_beta=args.belief_hand_beta,
            belief_hand_mode=args.belief_hand_mode,
            dynamic_score_center=args.dynamic_score_center,
            legacy_nonterm_score_center_zero=args.legacy_nonterm_score_center_zero,
            legacy_soft_term_anchor_turns=args.legacy_soft_term_anchor_turns,
            terminal_anchor_mode=args.terminal_anchor_mode,
            exact_terminal_only=args.exact_terminal_only,
            build_per_bucket=args.build_per_bucket,
            me_next_cands=args.me_next_cands,
            halving_first_worlds=args.halving_first_worlds,
            opp_pikl_eta=args.opp_pikl_eta,
            term_mgn_w=args.leaf_mgn_w,
            macro_pac_t_stop=args.macro_pac_t_stop,
            macro_pac_min_worlds=args.macro_pac_min_worlds,
            macro_pac_batch_worlds=args.macro_pac_batch_worlds,
            macro_low_roi_worlds=args.macro_low_roi_worlds,
            macro_late_boost_min_turn=args.macro_late_boost_min_turn,
            macro_late_boost_worlds=args.macro_late_boost_worlds,
            macro_selective_3ply_me_cands=args.macro_selective_3ply,
            macro_selective_3ply_min_turn=args.macro_selective_3ply_min_turn,
            macro_selective_3ply_z=args.macro_selective_3ply_z,
            macro_selective_3ply_worlds=args.macro_selective_3ply_worlds,
            overrides=overrides_a,
        )
        spec_b = build_v5_macro_spec(
            preset=args.preset_b,
            max_seats=ms_b,
            v18_housing=(int(getattr(model_b, "encoder_version", 18)) >= 18),
            enc_v20=bool((not is_v21_b) and getattr(model_b, "enc_v20", False)),
            enc_v21=is_v21_b,
            collect_history=bool(is_v21_b or getattr(model_b, "use_v20_public_history", False)),
            obs_value=args.b_obs_value,
            time_budget_ms=args.b_time_budget_ms,
            use_learned_belief=args.b_use_learned_belief,
            belief_final_temp=args.b_belief_final_temp,
            belief_final_min_turn=args.b_belief_final_min_turn,
            belief_hand_beta=args.b_belief_hand_beta,
            belief_hand_mode=args.b_belief_hand_mode,
            dynamic_score_center=args.b_dynamic_score_center,
            legacy_nonterm_score_center_zero=args.b_legacy_nonterm_score_center_zero,
            legacy_soft_term_anchor_turns=args.b_legacy_soft_term_anchor_turns,
            terminal_anchor_mode=args.b_terminal_anchor_mode,
            exact_terminal_only=args.b_exact_terminal_only,
            build_per_bucket=args.b_build_per_bucket,
            me_next_cands=args.b_me_next_cands,
            halving_first_worlds=args.b_halving_first_worlds,
            opp_pikl_eta=args.b_opp_pikl_eta,
            term_mgn_w=args.b_leaf_mgn_w,
            macro_pac_t_stop=args.b_macro_pac_t_stop,
            macro_pac_min_worlds=args.b_macro_pac_min_worlds,
            macro_pac_batch_worlds=args.b_macro_pac_batch_worlds,
            macro_low_roi_worlds=args.b_macro_low_roi_worlds,
            macro_late_boost_min_turn=args.b_macro_late_boost_min_turn,
            macro_late_boost_worlds=args.b_macro_late_boost_worlds,
            macro_selective_3ply_me_cands=args.b_macro_selective_3ply,
            macro_selective_3ply_min_turn=args.b_macro_selective_3ply_min_turn,
            macro_selective_3ply_z=args.b_macro_selective_3ply_z,
            macro_selective_3ply_worlds=args.b_macro_selective_3ply_worlds,
            overrides=overrides_b,
        )
        map_pool = [t.strip() for t in args.maps.split(",") if t.strip()]
        run_label = args.label.strip() or f"V5_{args.preset_a}_vs_{args.preset_b}"

        same_fwd_cli = (
            bool(args.a_obs_value) == bool(args.b_obs_value)
            and args.leaf_mgn_w == args.b_leaf_mgn_w
            and args.apply_vrank_a == args.apply_vrank_b
            and args.use_vsearch_a == args.use_vsearch_b
        )
        eff_merge_cli, eff_max_bs_cli = _resolve_cli_merge_and_batch_size(
            same_model=(model_b is model_a),
            spec_a=spec_a,
            spec_b=spec_b,
            same_forward_mode=same_fwd_cli,
            device_type=device.type,
            merge_arg=args.merge_same_model,
            max_batch_size_arg=args.max_batch_size,
        )
        common_h2h_kwargs: dict[str, Any] = {
            "num_threads": args.threads,
            "max_batch_size": eff_max_bs_cli,
            "a_obs_value": args.a_obs_value,
            "b_obs_value": args.b_obs_value,
            "a_leaf_mgn_w": args.leaf_mgn_w,
            "b_leaf_mgn_w": args.b_leaf_mgn_w,
            "map_pool": map_pool,
            "use_bf16": use_bf16,
            "use_packed_obs": (not args.unpacked),
            "cuda_graph": args.cuda_graph,
            "allow_rocm": args.allow_rocm,
            "capture_value_graph": (not args.no_value_graph),
            "apply_vrank_a": args.apply_vrank_a,
            "apply_vrank_b": args.apply_vrank_b,
            "use_vsearch_a": args.use_vsearch_a,
            "use_vsearch_b": args.use_vsearch_b,
            "preset_a": args.preset_a,
            "preset_b": args.preset_b,
            "pipeline_runners": args.pipeline_runners,
            "merge_same_model": eff_merge_cli,
        }
        if args.sprt:
            res = run_macro_v5_sprt(
                run_label,
                model_a,
                model_b,
                device,
                spec_a=spec_a,
                spec_b=spec_b,
                seed_base=args.seed_base,
                block_deals=args.sprt_block_deals,
                min_deals=args.sprt_min_deals,
                max_deals=args.sprt_max_deals,
                vp0=args.sprt_vp0,
                vp1=args.sprt_vp1,
                alpha=args.sprt_alpha,
                beta=args.sprt_beta,
                allow_holdout_seed=args.allow_holdout_seed,
                out_json=args.out_json,
                **common_h2h_kwargs,
            )
        else:
            res = run_macro_v5_h2h(
                run_label,
                model_a,
                model_b,
                device,
                spec_a=spec_a,
                spec_b=spec_b,
                n_deals=args.n_deals,
                seed_base=args.seed_base,
                **common_h2h_kwargs,
            )

    print(format_h2h_summary_report(res), flush=True)
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
