#!/usr/bin/env python3
"""Arkos 2.2 Universal (`V21U`, `max_seats=4`, 2P/3P/4P, Base/Marine, Draft/NoDraft, Peaceful, 25 Maps)
MacroSearch `v10` (2P) & `v10-MP` (3P/4P) Benchmark Harness & Single-Move Search Runner.

Hard Engineering & Statistical Guarantees (`AGENTS.md` + `#520-#524`):
  1. Strictly imports `arknova_rs` from `<_THIS_REPO>/py_ext` and asserts `__file__` isolation.
  2. Default `ARKNOVA_ORACLE_ROOT` points to `python-universal-audit-20261230` (honoring env override).
  3. Dual-generation support (`v21u` `FastArkNovaV21UFPNet` + `v18` `FastArkNovaPPONet` max_seats 2 or 4)
     with zero-copy pinned staging (`V21UPinnedIntoBuffer` via `next_batch_into_v21` and
     `PinnedStagingBuffer` via `next_batch_into`) + static-bucketed `Arkos22GraphRunner` / `CudaGraphPolicyRunner`.
  4. Strictly `@torch.inference_mode(False)` + `@torch.no_grad()` on all inference paths (prevents
     inference-tensor tainting across coexisting CUDA/HIP Graph runners).
  5. Honest 2P vs 3P/4P separation:
       - `n_players == 2`: Full `v10_{light,fast,pro,apex}` (`C*_Uniform`: `tam=0, soft=2, dsc=True`,
         `opp_pikl_eta=6.0`, `K=0`, `bpb=2/3`, `semantic_sub_strat=True`, `privileged=True`).
       - `n_players >= 3`: Honest 1-ply multi-world `v10_{light,fast,pro,apex}_mp` with round-normalized
         horizons (`3P: H=24/320/traj=12`, `4P: H=30/380/traj=16`), zero-leak `V_obs` (`privileged=False`),
         and hard 1-ply clamp (`opp_reply_cands=0, opp_pikl_eta=0.0, me_next_cands=0`).
  6. `v7_turbo` shortcuts are permanently banned. Sacred Holdout seeds (`[20261200..20261299]`,
     `[20262000..20264499]`) are refused unless `--allow-holdout-seed` is explicitly passed.
  7. Full `AGENTS.md §4` statistical disclosure: `All` + `Fast` + `NonFast`, exact two-sided Student-t
     p-values, `paired_sd`, exact non-central Student-t 80% `mde_80pct_vp`, `power_at_1vp`,
     `power_warnings`, `gpu_time_ratio`, Graph hit/fallback counts, and symmetric Side A/B telemetry.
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
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(__file__).resolve().parents[2]
_PY_EXT_DIR = Path(
    os.environ.get("ARKOS_RS_U22_PKG")
    or os.environ.get("ARKNOVA_RS_U22_PKG")
    or str(_THIS_REPO / "py_ext")
).resolve()
_DEFAULT_ORACLE_ROOT = (
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
    "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
    "research/python-universal-audit-20261230"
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

from python.ppo.buffers import (
    PinnedStagingBuffer,
    V21U_FP16_STATE_HEADER,
    V21U_INT_I16_HEADER,
    V21U_INT_MAP_DYN_BYTES,
    V21U_MAX_SEATS,
    V21U_N_SET_SLOTS_4P,
    V21U_OPT_I16_STRIDE,
    V21U_OPT_NUMBERS,
    V21U_OPT_U8_STRIDE,
    V21U_PRIV_FP16_STRIDE,
    V21U_PRIV_SLOTS,
    V21U_SET_EXTRA,
)
from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
from python.ppo.model_v21u_fp import (
    FastArkNovaV21UFPNet,
    is_v21u_fp_checkpoint,
    load_v21u_fp_checkpoint,
)
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
from python.search.cuda_graph_policy import CudaGraphPolicyRunner

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)

ALL_25: list[str] = [
    "map0", "plana", "plant1",
    "plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
    "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
    "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
]
MAPS_10: list[str] = [
    "map0", "plana", "plan1a", "plan2a", "plan3a",
    "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
]
MAPS_EXP7: list[str] = ["plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"]
FAST_RUSH_MAPS: frozenset[str] = frozenset({"plana", "map0", "plan3", "plan3a"})

UNPACKED_V18_POL_KEYS = (
    "scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
    "counts", "option_words", "option_cards", "option_numbers",
    "option_cell_ids", "option_cells", "option_slots", "option_build_cat", "owner",
)
UNPACKED_V18_VAL_KEYS = (
    "scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
    "priv_sets", "priv_positions", "priv_scalars",
)
UNPACKED_V18_OBS_KEYS = (
    "scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
)

# ---------------------------------------------------------------------------
# Certified MacroSearch Presets (C*_Uniform, ZERO v7_turbo shortcuts!)
# ---------------------------------------------------------------------------

V43_FAST_2P_BASE: dict[str, Any] = {
    "kind": "macro",
    "max_seats": 4,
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
    "semantic_sub_strat": False,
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
    "me_next_cands": 0,
    "verify_extra_worlds": 12,
    "verify_top_k": 3,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 16,
    "verify_stage3_t_thresh": 1.9,
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "legacy_nonterm_score_center_zero": False,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    "time_budget_ms": 0,
}

V43_LIGHT_2P_BASE: dict[str, Any] = {
    **V43_FAST_2P_BASE,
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

V43_TITAN_2P_BASE: dict[str, Any] = {
    **V43_FAST_2P_BASE,
    "num_worlds": 24,
    "horizon_turns": 16,
    "max_rollout_steps": 300,
    "max_cands": 8,
    "opening_worlds": 48,
    "opening_horizon_turns": 14,
    "opening_max_cands": 14,
    "endgame_worlds": 48,
    "halving_first_worlds": 0,
    "expand_turn_macros": 3,
    "me_next_cands": 2,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_extra_worlds": 40,
    "verify_stage3_worlds": 64,
}

# 2P Certified v10 family (K=0 + bpb=2/3 + semantic_sub_strat=True + C*_Uniform)
V10_LIGHT_2P: dict[str, Any] = {
    **V43_LIGHT_2P_BASE,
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

V10_FAST_2P: dict[str, Any] = {
    **V43_TITAN_2P_BASE,
    "build_per_bucket": 2,
    "num_worlds": 12,
    "opening_worlds": 20,
    "endgame_worlds": 24,
    "verify_extra_worlds": 18,
    "verify_stage3_worlds": 28,
    "semantic_sub_strat": True,
}

V10_PRO_2P: dict[str, Any] = {
    **V43_TITAN_2P_BASE,
    "build_per_bucket": 3,
    "num_worlds": 20,
    "opening_worlds": 36,
    "endgame_worlds": 40,
    "verify_extra_worlds": 32,
    "verify_stage3_worlds": 48,
    "semantic_sub_strat": True,
}

V10_APEX_2P: dict[str, Any] = {
    **V43_TITAN_2P_BASE,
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

# Round-normalized horizon profiles for 3P / 4P genuine 1-ply v10-MP
_MP_HORIZON_PROFILE: dict[tuple[int, bool], dict[str, int]] = {
    (3, False): {"horizon_turns": 24, "opening_horizon_turns": 20, "max_rollout_steps": 320, "traj_val_turn": 12},
    (3, True): {"horizon_turns": 18, "opening_horizon_turns": 16, "max_rollout_steps": 260, "traj_val_turn": 9},
    (4, False): {"horizon_turns": 30, "opening_horizon_turns": 24, "max_rollout_steps": 380, "traj_val_turn": 16},
    (4, True): {"horizon_turns": 22, "opening_horizon_turns": 20, "max_rollout_steps": 300, "traj_val_turn": 12},
}

VALID_PRESETS: tuple[str, ...] = (
    "greedy",
    "v43_light", "v43_fast", "v43", "v43_titan",
    "v43_light_mp", "v43_fast_mp", "v43_mp",
    "v10_light", "v10_fast", "v10_pro", "v10_apex",
    "v10_light_mp", "v10_fast_mp", "v10_pro_mp", "v10_apex_mp",
)


def is_v21u_model(model: Any) -> bool:
    return isinstance(model, FastArkNovaV21UFPNet) or int(getattr(model, "encoder_version", 18)) == 21


def load_u22_checkpoint(
    path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Auto-detect & load `FastArkNovaV21UFPNet` (`v21u_fp`) or `FastArkNovaPPONet` (`v18`)."""
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if is_v21u_fp_checkpoint(raw):
        return load_v21u_fp_checkpoint(path, device=device, use_ema=use_ema, strict_v21_inputs=True)
    return load_ppo_checkpoint(path, device, use_ema=use_ema)


def parse_map_arg(maps_arg: str) -> list[str]:
    s = maps_arg.strip().lower()
    if s in ("25maps", "all25", "all"):
        return list(ALL_25)
    if s == "10maps":
        return list(MAPS_10)
    if s == "exp7":
        return list(MAPS_EXP7)
    return [t.strip() for t in maps_arg.split(",") if t.strip()]


def assert_non_holdout_seed(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals)) - 1
    for r_lo, r_hi in SACRED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL: seed range [{lo}, {hi}] overlaps sacred holdout range [{r_lo}, {r_hi}]!"
            )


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
            "obs_only=True (`V_obs`) requested on model without obs_value_trunk "
            "(refusing silent fallback to privileged V_world!)"
        )


def validate_u22_spec(spec: dict[str, Any], *, n_players: int, role: str = "macro") -> dict[str, Any]:
    """Fail-closed validation against banned `v7_turbo` shortcuts and 3P/4P safety violations."""
    if spec.get("kind", "macro") != "macro":
        return spec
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
            f"[{role}] v7_turbo shortcut flags are permanently banned in Arkos 2.2 Universal!"
        )
    bpb = int(spec.get("build_per_bucket", 1))
    if bpb < 1:
        raise ValueError(f"[{role}] build_per_bucket must be >= 1 (got {bpb})")
    spec["build_per_bucket"] = bpb
    if int(n_players) >= 3:
        spec["opp_reply_cands"] = 0
        spec["opp_pikl_eta"] = 0.0
        spec["me_next_cands"] = 0
        spec["macro_selective_3ply_me_cands"] = 0
    elif int(spec.get("me_next_cands", 0)) == 1:
        warnings.warn(
            f"[{role}] me_next_cands=1 degenerates to 2-ply; use 0 for 2-ply or >= 2 for 3-ply.",
            UserWarning,
            stacklevel=2,
        )
    return spec


def build_u22_macro_spec(
    n_players: int,
    *,
    preset: str = "v10_fast",
    model: Any | None = None,
    enc_v21: bool | None = None,
    max_seats: int | None = None,
    obs_value: bool | None = None,
    allow_vworld_mp: bool = False,
    time_budget_ms: int = 0,
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool, str]:
    """Build exact `v10` (2P) or `v10-MP` (3P/4P) MacroSearch spec.

    Returns `(spec_dict, effective_obs_value, honest_algo_label)`.
    """
    np_int = int(n_players)
    if not (2 <= np_int <= 4):
        raise ValueError(f"n_players must be in 2..=4, got {np_int}")
    is_mp = np_int >= 3

    p = preset.strip().lower()
    if "v7_turbo" in p or "v7turbo" in p:
        raise ValueError(f"Preset {preset!r} is permanently banned in Arkos 2.2 Universal!")

    if enc_v21 is None:
        is_v21 = is_v21u_model(model) if model is not None else True
    else:
        is_v21 = bool(enc_v21)
    if max_seats is None:
        ms = int(getattr(model, "max_seats", 4)) if model is not None else 4
    else:
        ms = int(max_seats)
    if ms < np_int:
        raise ValueError(f"Model/spec max_seats={ms} < n_players={np_int}!")
    v18_h = True if is_v21 else bool(int(getattr(model, "encoder_version", 18)) >= 18)

    if p == "greedy":
        spec: dict[str, Any] = {
            "kind": "greedy",
            "max_seats": ms,
            "v18_housing": v18_h,
            "enc_v21": is_v21,
            "collect_history": is_v21,
            "use_packed_obs": True,
        }
        if overrides:
            spec.update(overrides)
        return spec, False, f"greedy ({np_int}P 0-Sim)"

    # Normalize aliases & auto-map 2P preset names to honest MP counterparts on 3P/4P
    alias_map = {"v43": "v43_fast", "v43_mp": "v43_fast_mp", "light": "v10_light"}
    p = alias_map.get(p, p)
    if is_mp and not p.endswith("_mp"):
        if p == "v43_titan":
            p = "v43_fast_mp"
        elif p in ("v43_light", "v43_fast", "v10_light", "v10_fast", "v10_pro", "v10_apex"):
            p = f"{p}_mp"

    base_table: dict[str, tuple[dict[str, Any], bool]] = {
        "v43_light": (V43_LIGHT_2P_BASE, True),
        "v43_light_mp": (V43_LIGHT_2P_BASE, True),
        "v43_fast": (V43_FAST_2P_BASE, False),
        "v43_fast_mp": (V43_FAST_2P_BASE, False),
        "v43_titan": (V43_TITAN_2P_BASE, False),
        "v10_light": (V10_LIGHT_2P, True),
        "v10_light_mp": (V10_LIGHT_2P, True),
        "v10_fast": (V10_FAST_2P, False),
        "v10_fast_mp": (V10_FAST_2P, False),
        "v10_pro": (V10_PRO_2P, False),
        "v10_pro_mp": (V10_PRO_2P, False),
        "v10_apex": (V10_APEX_2P, False),
        "v10_apex_mp": (V10_APEX_2P, False),
    }
    if p not in base_table:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {VALID_PRESETS}")

    base_cfg, is_light = base_table[p]
    spec = dict(base_cfg)

    if is_mp:
        spec.update(_MP_HORIZON_PROFILE[(np_int, is_light)])
        spec["opp_reply_cands"] = 0
        spec["opp_pikl_eta"] = 0.0
        spec["me_next_cands"] = 0
        spec["macro_selective_3ply_me_cands"] = 0

    # Zero-leak RT-84 policy: 3P/4P defaults strictly to V_obs (privileged=False)
    if is_mp:
        eff_obs = (not allow_vworld_mp) if obs_value is None else bool(obs_value)
        if not eff_obs and not allow_vworld_mp:
            raise ValueError(
                "3P/4P MacroSearch requires zero-leak V_obs (obs_value=True / privileged=False) per RT-84! "
                "Pass allow_vworld_mp=True only for explicit ablations on v21u."
            )
    else:
        eff_obs = False if obs_value is None else bool(obs_value)

    spec["max_seats"] = ms
    spec["v18_housing"] = v18_h
    spec["enc_v21"] = is_v21
    spec["collect_history"] = is_v21
    spec["privileged"] = not eff_obs
    spec["use_packed_obs"] = True
    if int(time_budget_ms) > 0:
        spec["time_budget_ms"] = int(time_budget_ms)
    if overrides:
        spec.update(overrides)
    validate_u22_spec(spec, n_players=np_int, role=f"preset={p}")

    if is_mp:
        v_tag = "V_obs" if eff_obs else "V_world(zero-priv)"
        algo_label = f"{p} ({np_int}P 1-ply {v_tag})"
    else:
        ply_tag = "3-ply" if int(spec.get("me_next_cands", 0)) >= 2 else "2-ply"
        v_tag = "V_obs" if eff_obs else "V_world"
        algo_label = f"{p} (2P {ply_tag} {v_tag})"
    return spec, eff_obs, algo_label


# ---------------------------------------------------------------------------
# Zero-Copy Pinned Staging Buffer for Rust `next_batch_into_v21`
# ---------------------------------------------------------------------------

class V21UPinnedIntoBuffer:
    """Caller-owned 1D contiguous pinned CPU staging buffer for Rust `next_batch_into_v21`.

    Writes tightly packed `(B, pack_len)` rows directly from Rayon into pinned host memory
    so `Arkos22GraphRunner` can issue async non-blocking DMA directly into static GPU slabs
    with ZERO extra CPU copy or per-step dict allocation!
    """

    def __init__(
        self,
        batch_cap: int,
        *,
        max_pack_len: int = V21U_N_SET_SLOTS_4P,
        option_cap: int | None = None,
        privileged: bool = True,
        pin_memory: bool = True,
    ) -> None:
        self.batch_cap = max(1, int(batch_cap))
        self.max_pack_len = max(1, min(V21U_N_SET_SLOTS_4P, int(max_pack_len)))
        self.option_cap = int(option_cap if option_cap is not None else max(65536, self.batch_cap * 64))
        self.privileged = bool(privileged)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self.pin_memory)

        self.fp16_u16 = _alloc(
            (self.batch_cap * (V21U_FP16_STATE_HEADER + self.max_pack_len * V21U_SET_EXTRA),),
            torch.uint16,
        )
        self.int_u8 = _alloc(
            (self.batch_cap * (V21U_INT_MAP_DYN_BYTES + self.max_pack_len),),
            torch.uint8,
        )
        self.int_i16 = _alloc(
            (self.batch_cap * (V21U_INT_I16_HEADER + self.max_pack_len),),
            torch.int16,
        )
        self.counts = _alloc((self.batch_cap,), torch.int32)
        if self.privileged:
            self.priv_sets: torch.Tensor | None = _alloc((self.batch_cap, V21U_PRIV_SLOTS), torch.int16)
            self.priv_fp16_u16: torch.Tensor | None = _alloc(
                (self.batch_cap, V21U_PRIV_FP16_STRIDE), torch.uint16
            )
        else:
            self.priv_sets = None
            self.priv_fp16_u16 = None
        self._alloc_options(self.option_cap)
        self._rebuild_rust_dict()

    def _alloc_options(self, cap: int) -> None:
        self.option_cap = int(cap)

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self.pin_memory)

        self.opt_fp16_u16 = _alloc((self.option_cap, V21U_OPT_NUMBERS), torch.uint16)
        self.opt_i16 = _alloc((self.option_cap, V21U_OPT_I16_STRIDE), torch.int16)
        self.opt_u8 = _alloc((self.option_cap, V21U_OPT_U8_STRIDE), torch.uint8)
        self.owner = _alloc((self.option_cap,), torch.int32)

    def _rebuild_rust_dict(self) -> None:
        d: dict[str, np.ndarray] = {
            "fp16_slab": self.fp16_u16.numpy(),
            "int_u8_slab": self.int_u8.numpy(),
            "int_i16_slab": self.int_i16.numpy(),
            "opt_fp16": self.opt_fp16_u16.numpy().reshape(-1),
            "opt_i16_slab": self.opt_i16.numpy().reshape(-1),
            "opt_u8_slab": self.opt_u8.numpy().reshape(-1),
            "counts": self.counts.numpy(),
            "owner": self.owner.numpy(),
        }
        if self.privileged and self.priv_sets is not None and self.priv_fp16_u16 is not None:
            d["priv_sets"] = self.priv_sets.numpy().reshape(-1)
            d["priv_fp16_slab"] = self.priv_fp16_u16.numpy().reshape(-1)
        self.rust_dict = d

    def ensure_option_cap(self, needed: int) -> None:
        if int(needed) <= self.option_cap:
            return
        new_cap = max(int(needed), int(self.option_cap * 1.4))
        new_cap = ((new_cap + 4095) // 4096) * 4096
        self._alloc_options(new_cap)
        self._rebuild_rust_dict()

    def slab_view(
        self,
        n: int,
        m: int,
        pack_len: int,
        *,
        include_priv: bool = False,
        include_options: bool = True,
    ) -> dict[str, Any]:
        """Zero-copy contiguous pinned tensor dict matching `Arkos22GraphRunner` & `FastArkNovaV21UFPNet`."""
        pk = max(1, int(pack_len))
        fp_w = V21U_FP16_STATE_HEADER + pk * V21U_SET_EXTRA
        u8_w = V21U_INT_MAP_DYN_BYTES + pk
        i16_w = V21U_INT_I16_HEADER + pk
        out: dict[str, Any] = {
            "encoder_version": 21,
            "batch_size": int(n),
            "pack_len": pk,
            "total_options": int(m) if include_options else 0,
            "fp16_slab": self.fp16_u16[: n * fp_w].view(torch.float16).view(n, fp_w),
            "int_slab": {
                "u8_slab": self.int_u8[: n * u8_w].view(n, u8_w),
                "i16_slab": self.int_i16[: n * i16_w].view(n, i16_w),
            },
        }
        if include_options:
            out["opt_slab"] = {
                "fp16": self.opt_fp16_u16[:m].view(torch.float16),
                "i16_slab": self.opt_i16[:m],
                "u8_slab": self.opt_u8[:m],
                "counts": self.counts[:n],
                "owner": self.owner[:m],
            }
        if include_priv and self.privileged and self.priv_sets is not None and self.priv_fp16_u16 is not None:
            out["priv_slab"] = {
                "priv_sets": self.priv_sets[:n],
                "priv_fp16_slab": self.priv_fp16_u16[:n].view(torch.float16),
            }
        return out


# ---------------------------------------------------------------------------
# GPU Coop Lock & Unified Leaf Blending
# ---------------------------------------------------------------------------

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

        lock_path = Path(
            os.environ.get("COOP_GPU_LOCK_PATH", str(_THIS_REPO / ".coop_locks" / "gpu_heavy.lock"))
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except ImportError:
        yield


def blend_leaf_value(
    vw: torch.Tensor,
    vm: torch.Tensor,
    *,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
) -> torch.Tensor:
    """Unified Arkos leaf value formula (strictly post-graph):
    `(1 - w) * clamp(vw, -1, 1) + w * tanh((vm - score_center) / score_scale)`.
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
                    f"score_center length mismatch: got {center_t.numel()} for vm shape {tuple(vm_f.shape)}"
                )
            center_t = center_t.reshape(vm_f.shape)
    return (1.0 - w_m) * vw_f.clamp(-1.0, 1.0) + w_m * torch.tanh((vm_f - center_t) / sc)


# ---------------------------------------------------------------------------
# Strict `@torch.inference_mode(False) + @torch.no_grad()` Forward Wrappers
# ---------------------------------------------------------------------------

def _v21_to_device(obj: Any, dev: torch.device, *, strip_priv: bool = False) -> Any:
    nb = dev.type == "cuda"
    if isinstance(obj, dict):
        return {
            k: _v21_to_device(v, dev, strip_priv=strip_priv)
            for k, v in obj.items()
            if not (strip_priv and k == "priv_slab")
        }
    if isinstance(obj, torch.Tensor):
        t = obj.view(torch.float16) if obj.dtype == torch.uint16 else obj
        return t.to(dev, non_blocking=nb)
    if isinstance(obj, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(obj))
        if t.dtype == torch.uint16:
            t = t.view(torch.float16)
        return t.to(dev, non_blocking=nb)
    return obj


def _v18_unpacked_to_tensors(
    batch: dict[str, Any], device: torch.device, keys: tuple[str, ...]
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


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v21_policy_only(
    model: Any,
    slab_batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    cg_runner: Arkos22GraphRunner | None = None,
) -> np.ndarray:
    if cg_runner is not None:
        res = cg_runner.forward_policy_only(slab_batch, device=dev)
        return np.ascontiguousarray(res["logp"].detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)
    tb = _v21_to_device(slab_batch, dev, strip_priv=True)
    pk = int(slab_batch["pack_len"]) if "pack_len" in slab_batch else None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        res = model.forward_policy_only(tb, pack_len=pk)
    return np.ascontiguousarray(res["logp"].detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v21_value_only(
    model: Any,
    slab_batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
    cg_runner: Arkos22GraphRunner | None = None,
) -> np.ndarray:
    if obs_only:
        _assert_has_obs_value(model, True)
    vhead = "obs" if obs_only else "rl"
    if cg_runner is not None:
        res = cg_runner.forward_value_only(slab_batch, value_head=vhead, device=dev)
    else:
        tb = _v21_to_device(slab_batch, dev, strip_priv=obs_only)
        pk = int(slab_batch["pack_len"]) if "pack_len" in slab_batch else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            res = model.forward_value_only(tb, pack_len=pk, value_head=vhead)
    v_comb = blend_leaf_value(
        res["v_win"], res["v_mgn"], leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
    )
    return np.ascontiguousarray(v_comb.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v21_policy_value(
    model: Any,
    slab_batch: dict[str, Any],
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
    cg_runner: Arkos22GraphRunner | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if obs_only:
        _assert_has_obs_value(model, True)
    vhead = "obs" if obs_only else "rl"
    if cg_runner is not None:
        res = cg_runner.forward_joint_pqv(slab_batch, value_head=vhead, device=dev)
    else:
        tb = _v21_to_device(slab_batch, dev, strip_priv=obs_only)
        pk = int(slab_batch["pack_len"]) if "pack_len" in slab_batch else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            res = model.forward_joint_pqv(tb, pack_len=pk, value_head=vhead)
    v_comb = blend_leaf_value(
        res["v_win"], res["v_mgn"], leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale
    )
    return (
        np.ascontiguousarray(res["logp"].detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(v_comb.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
    )


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v18_packed_policy_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    dev: torch.device,
    use_bf16: bool,
    *,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> np.ndarray:
    if cg_runner is not None:
        return cg_runner.forward_policy_only_numpy(buf, n, m, pack_len, dev)
    tbatch = buf.to_gpu(dev, n=n, m=m, pack_len=pack_len, include_priv=False, include_options=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(lp.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v18_packed_value_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    pack_len: int,
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> np.ndarray:
    _assert_has_obs_value(model, obs_only)
    if cg_runner is not None:
        if hasattr(cg_runner, "forward_value_from_pinned"):
            vw, vm, _, _ = cg_runner.forward_value_from_pinned(
                buf, n, pack_len, dev, obs_only=obs_only, clone_outputs=False
            )
        else:
            tbatch = buf.to_gpu(
                dev, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False
            )
            vw, vm, _, _ = cg_runner.forward_value_with_aux(
                tbatch, pack_len=pack_len, obs_only=obs_only, clone_outputs=False
            )
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale)
        return np.ascontiguousarray(v_leaf.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)
    tbatch = buf.to_gpu(dev, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=obs_only)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale)
    return np.ascontiguousarray(v_leaf.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v18_packed_policy_value(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    _assert_has_obs_value(model, obs_only)
    tbatch = buf.to_gpu(dev, n=n, m=m, pack_len=pack_len, include_priv=(not obs_only), include_options=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        if obs_only:
            lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
            vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=True)
        else:
            lp, vw, vm = model.forward_act(tbatch, pack_len=pack_len, need_value=True)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale)
    return (
        np.ascontiguousarray(lp.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(v_leaf.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
    )


@torch.inference_mode(False)
@torch.no_grad()
def _forward_v18_unpacked(
    model: Any,
    kind: str,
    batch: dict[str, Any],
    pack_len: int,
    dev: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_center: float | np.ndarray | torch.Tensor = 0.0,
    score_scale: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    empty = np.zeros(0, dtype=np.float32)
    if kind == "policy":
        tb = _v18_unpacked_to_tensors(batch, dev, UNPACKED_V18_POL_KEYS)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            lp, _, _ = model.forward_act(tb, pack_len=pack_len, need_value=False)
        return np.ascontiguousarray(lp.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32), empty
    _assert_has_obs_value(model, obs_only)
    if kind == "value":
        keys = UNPACKED_V18_OBS_KEYS if obs_only else UNPACKED_V18_VAL_KEYS
        tb = _v18_unpacked_to_tensors(batch, dev, keys)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            vw, vm = model.forward_value(tb, pack_len=pack_len, obs_only=obs_only)
            vl = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale)
        return empty, np.ascontiguousarray(vl.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32)
    keys = UNPACKED_V18_POL_KEYS if obs_only else (UNPACKED_V18_POL_KEYS + ("priv_sets", "priv_positions", "priv_scalars"))
    tb = _v18_unpacked_to_tensors(batch, dev, keys)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
        if obs_only:
            lp, _, _ = model.forward_act(tb, pack_len=pack_len, need_value=False)
            vw, vm = model.forward_value(tb, pack_len=pack_len, obs_only=True)
        else:
            lp, vw, vm = model.forward_act(tb, pack_len=pack_len, need_value=True)
        vl = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_center=score_center, score_scale=score_scale)
    return (
        np.ascontiguousarray(lp.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(vl.detach().float().reshape(-1).cpu().numpy(), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Exact Multi-Seat Hybrid Rank + Exact Student-t & Non-Central Power Stats
# ---------------------------------------------------------------------------

def hybrid_rank_outcomes_and_margins_py(
    scores: list[int],
    tiebreaks: list[int] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Exact Python mirror of `crate::ppo_env::hybrid_rank_outcomes_and_margins` (`2P/3P/4P`)."""
    n = len(scores)
    assert 2 <= n <= 4, f"Expected 2..=4 players, got {n}"
    tb = [0] * n if tiebreaks is None else [int(x) for x in tiebreaks]
    slot_table = {
        2: (1.0, -1.0),
        3: (1.0, -0.3, -0.7),
        4: (1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0),
    }[n]
    order = sorted(range(n), key=lambda s: (int(scores[s]), tb[s]), reverse=True)
    outcomes = [0.0] * n
    ranks = [0.0] * n
    i = 0
    while i < n:
        key_i = (int(scores[order[i]]), tb[order[i]])
        j = i + 1
        while j < n and (int(scores[order[j]]), tb[order[j]]) == key_i:
            j += 1
        avg_out = sum(slot_table[r] for r in range(i, j)) / float(j - i)
        avg_rnk = sum(float(r + 1) for r in range(i, j)) / float(j - i)
        for r in range(i, j):
            outcomes[order[r]] = avg_out
            ranks[order[r]] = avg_rnk
        i = j
    margins = [float(scores[s] - max(scores[o] for o in range(n) if o != s)) for s in range(n)]
    return outcomes, margins, ranks


def _betacf(a: float, b: float, x: float) -> float:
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
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(max(0.0, min(1.0, val)))


def _norm_ppf(p: float) -> float:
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
    p = float(p)
    if p <= 0.5:
        return 0.0
    if df <= 0:
        return _norm_ppf(p)
    target = 2.0 * (1.0 - p)
    lo = 0.0
    hi = max(4.0, _norm_ppf(p) * 2.0 + 2.0)
    while _student_t_two_sided_p(hi, df) > target and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_GL8_NODES = (
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
)
_GL8_WEIGHTS = (
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
)


def _noncentral_t_two_sided_power(df: int, t_crit: float, ncp: float) -> float:
    nu = int(df)
    tc = abs(float(t_crit))
    mu = abs(float(ncp))
    if nu <= 0:
        inv_s2 = 1.0 / math.sqrt(2.0)
        return float(min(1.0, max(0.0, 0.5 * math.erfc((tc - mu) * inv_s2) + 0.5 * math.erfc((tc + mu) * inv_s2))))
    if tc <= 0.0 or not math.isfinite(mu):
        return 1.0
    half_nu = 0.5 * float(nu)
    log_norm = math.log(2.0) + half_nu * math.log(half_nu) - math.lgamma(half_nu)
    mode = math.sqrt(float(nu - 1) / float(nu)) if nu > 1 else 0.0
    sigma_x = 1.0 / math.sqrt(2.0 * float(nu))
    x_lo = max(0.0, mode - 12.0 * sigma_x)
    x_hi = min(mode + 12.0 * sigma_x, (mu + 9.5) / tc)
    if x_hi <= x_lo:
        return 0.0
    x_star = mu / tc
    trans_w = 6.0 / tc
    cuts = [x_lo, x_hi]
    for pt in (x_star - trans_w, x_star, x_star + trans_w, mode):
        if x_lo < pt < x_hi:
            cuts.append(pt)
    cuts.sort()
    spans = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-14]
    inv_s2 = 1.0 / math.sqrt(2.0)
    nu_m1 = float(nu - 1)
    n_panels = 8
    total = 0.0
    for sa, sb in spans:
        pw = (sb - sa) / float(n_panels)
        hw = 0.5 * pw
        for p in range(n_panels):
            mid = sa + (p + 0.5) * pw
            acc = 0.0
            for node, weight in zip(_GL8_NODES, _GL8_WEIGHTS):
                x = mid + hw * node
                if x <= 0.0:
                    continue
                log_fx = log_norm + (nu_m1 * math.log(x) if nu > 1 else 0.0) - half_nu * x * x
                if log_fx < -700.0:
                    continue
                tcx = tc * x
                cond_p = 0.5 * math.erfc((tcx - mu) * inv_s2) + 0.5 * math.erfc((tcx + mu) * inv_s2)
                acc += weight * cond_p * math.exp(log_fx)
            total += hw * acc
    return float(max(0.0, min(1.0, total)))


def _noncentral_t_ncp_for_power(df: int, t_crit: float, target_power: float) -> float:
    tp = float(target_power)
    if tp <= 0.0 or tp <= _noncentral_t_two_sided_power(df, t_crit, 0.0):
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
    n_players: int = 2,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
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
        pwr1 = _noncentral_t_two_sided_power(df, t_crit, 1.0 / se)
        pwr2 = _noncentral_t_two_sided_power(df, t_crit, 2.0 / se)
    else:
        pwr1 = 1.0
        pwr2 = 1.0

    def _deals_needed(delta: float) -> int:
        if sd <= 1e-12:
            return 2
        est = max(2, int(math.ceil((((z_crit + z_beta) * sd) / delta) ** 2)))
        while est < 100000:
            tc_e = _student_t_quantile(1.0 - 0.5 * alpha, est - 1)
            if _noncentral_t_two_sided_power(est - 1, tc_e, delta / (sd / math.sqrt(float(est)))) >= target_power:
                return est
            est += 1
        return est

    d1 = _deals_needed(1.0)
    return {
        "paired_deals": n,
        "paired_sd": round(sd, 3),
        "se_vp": round(se, 3),
        "mde_80pct_vp": round(mde_80, 3),
        "power_at_1vp": round(pwr1, 4),
        "power_at_2vp": round(pwr2, 4),
        "deals_needed_80pct_1vp": d1,
        "games_needed_80pct_1vp": int(n_players) * d1,
    }


def _paired_student_stats(vals: list[float], null_val: float = 0.0) -> tuple[float, float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    mu = float(np.mean(vals))
    if n < 2:
        return mu, 0.0, 0.0, 1.0
    se = float(np.std(vals, ddof=1) / math.sqrt(n))
    if se <= 1e-12:
        if abs(mu - null_val) <= 1e-12:
            return mu, 0.0, 0.0, 1.0
        return mu, 0.0, float("inf") if mu > null_val else float("-inf"), 0.0
    t_stat = (mu - null_val) / se
    return mu, se, t_stat, _student_t_two_sided_p(t_stat, n - 1)


def _summarize_deal_bucket(
    deals: list[dict[str, Any]],
    *,
    n_players: int,
) -> dict[str, Any]:
    if not deals:
        return {"n_deals": 0, "n_games": 0}
    wrs = [d["wr"] for d in deals]
    hybs = [d["hyb"] for d in deals]
    rnks = [d["rnk"] for d in deals]
    vps = [d["vp_vs_avg"] for d in deals]
    mgns = [d["mgn_vs_best"] for d in deals]
    defs = [d["delta_ef"] for d in deals if d["delta_ef"] is not None]

    wr_m, se_wr, t_wr, p_wr = _paired_student_stats(wrs, null_val=1.0 / float(n_players))
    hyb_m, se_hyb, t_hyb, p_hyb = _paired_student_stats(hybs, null_val=0.0)
    rnk_m, se_rnk, _, _ = _paired_student_stats(rnks, null_val=0.5 * (n_players + 1))
    vp_m, se_vp, t_vp, p_vp = _paired_student_stats(vps, null_val=0.0)
    mgn_m, se_mgn, _, _ = _paired_student_stats(mgns, null_val=0.0)
    def_m, se_def, t_def, p_def = _paired_student_stats(defs, null_val=0.0)
    pwr = compute_paired_power_stats(vps, n_players=n_players)
    return {
        "n_deals": len(deals),
        "n_games": len(deals) * int(n_players),
        "paired_wr": round(wr_m, 4),
        "se_wr": round(se_wr, 4),
        "t_wr": round(t_wr, 3) if math.isfinite(t_wr) else None,
        "p_wr": round(p_wr, 6),
        "hybrid_outcome": round(hyb_m, 4),
        "se_hybrid": round(se_hyb, 4),
        "t_hybrid": round(t_hyb, 3) if math.isfinite(t_hyb) else None,
        "p_hybrid": round(p_hyb, 6),
        "avg_rank": round(rnk_m, 3),
        "se_rank": round(se_rnk, 3),
        "paired_vp": round(vp_m, 3),
        "se_vp": round(se_vp, 3),
        "t_vp": round(t_vp, 3) if math.isfinite(t_vp) else None,
        "p_vp": round(p_vp, 6),
        "paired_margin_vs_best": round(mgn_m, 3),
        "se_margin_vs_best": round(se_mgn, 3),
        "paired_delta_ef": round(def_m, 4) if defs else None,
        "se_delta_ef": round(se_def, 4) if defs else None,
        "t_delta_ef": round(t_def, 3) if (defs and math.isfinite(t_def)) else None,
        "p_delta_ef": round(p_def, 6) if defs else None,
        **{k: v for k, v in pwr.items() if k != "se_vp"},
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


# ---------------------------------------------------------------------------
# Fast Zero-Leak Public Root Winrate Estimator (`V_obs`, 2P/3P/4P)
# ---------------------------------------------------------------------------

@torch.inference_mode(False)
@torch.no_grad()
def estimate_root_vobs_winrate(
    model: Any,
    env: Any,
    device: torch.device | str = "cpu",
    *,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    cg_runner: Arkos22GraphRunner | None = None,
) -> dict[str, Any]:
    """Strictly public zero-leak `V_obs` root evaluator for 2P/3P/4P UIs (NEVER reads `priv_*`)."""
    _assert_has_obs_value(model, True)
    dev = torch.device(device)
    if is_v21u_model(model):
        batch = arknova_rs.encode_v21_batch_slabs(
            [env], privileged=False, pack_len=None, include_options=False
        )
        if cg_runner is not None:
            out = cg_runner.forward_obs_value(batch, device=dev)
        else:
            tb = _v21_to_device(batch, dev, strip_priv=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
                out = model.forward_obs_value(tb, pack_len=int(batch["pack_len"]))
        vw = out["v_win"].float()
        vm = out["v_mgn"].float()
    else:
        ms = int(getattr(model, "max_seats", 4))
        enc_v = int(getattr(model, "encoder_version", 18))
        batch = env.encode_v17(
            privileged=False, max_seats=ms, compact_option_cells=True,
            omit_option_effects=True, v18_housing=(enc_v >= 18),
        )
        tb = _v18_unpacked_to_tensors(batch, dev, UNPACKED_V18_OBS_KEYS)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")):
            vw, vm = model.forward_value(tb, pack_len=batch.get("pack_len"), obs_only=True)
    v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    vw_val = float(vw.detach().float().reshape(-1).mean().item())
    vm_val = float(vm.detach().float().reshape(-1).mean().item())
    vl_val = float(v_leaf.detach().float().reshape(-1).mean().item())
    return {
        "winrate_2p_equiv": float(0.5 * (max(-1.0, min(1.0, vw_val)) + 1.0)),
        "v_win_mean": vw_val,
        "v_mgn_mean": vm_val,
        "v_leaf_mean": vl_val,
        "source": "v_obs",
    }


# ---------------------------------------------------------------------------
# Single-Move Interactive Search Runner (`MacroSearcher`, 2P/3P/4P)
# ---------------------------------------------------------------------------

def run_single_macro_search(
    env: Any,
    model: Any,
    spec: dict[str, Any],
    device: torch.device | str,
    *,
    det_seed: int = 20390000,
    num_threads: int = 4,
    max_batch_size: int = 2048,
    obs_value: bool | None = None,
    leaf_mgn_w: float | None = None,
    score_scale: float | None = None,
    use_bf16: bool = True,
    use_packed_obs: bool = True,
    cg_runner: Any | None = None,
    buf: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one single-move `MacroSearcher` decision across `2P/3P/4P` (`v21u` or `v18`)."""
    dev = torch.device(device)
    is_v21 = is_v21u_model(model)
    n_p = int(env.n_players()) if hasattr(env, "n_players") else 2
    sa = dict(spec)
    ms = int(getattr(model, "max_seats", sa.get("max_seats", 4)))
    enc_v = int(getattr(model, "encoder_version", 21 if is_v21 else 18))
    eff_obs = (not bool(sa.get("privileged", n_p == 2))) if obs_value is None else bool(obs_value)
    if n_p >= 3 and not eff_obs and not is_v21:
        raise ValueError("v18 MacroSearcher requires obs_value=True (privileged=False) on n_players >= 3 (RT-84)!")
    if eff_obs:
        _assert_has_obs_value(model, True)
    sa["max_seats"] = ms
    sa["v18_housing"] = bool(is_v21 or enc_v >= 18)
    sa["enc_v21"] = is_v21
    sa["collect_history"] = bool(is_v21 or sa.get("collect_history", False))
    sa["privileged"] = not eff_obs
    sa["use_packed_obs"] = bool(use_packed_obs)
    validate_u22_spec(sa, n_players=n_p, role="single_macro_search")

    eff_mgn_w = float(sa.get("term_mgn_w", 0.15)) if leaf_mgn_w is None else float(leaf_mgn_w)
    eff_scale = float(sa.get("score_center_scale", 20.0)) if score_scale is None else float(score_scale)
    eff_bs = max(64, int(max_batch_size))

    if buf is None and use_packed_obs:
        if is_v21:
            buf = V21UPinnedIntoBuffer(
                eff_bs, privileged=(not eff_obs), option_cap=max(65536, eff_bs * 64), pin_memory=(dev.type == "cuda")
            )
        else:
            buf = PinnedStagingBuffer(
                eff_bs, encoder_version=enc_v, max_seats=ms, privileged=(not eff_obs),
                option_cap=max(65536, eff_bs * 64), pin_memory=(dev.type == "cuda"),
            )

    t0 = time.perf_counter()
    searcher = arknova_rs.MacroSearcher(
        env, sa, det_seed=int(det_seed), num_threads=int(num_threads), max_batch_size=eff_bs
    )
    empty_f32 = np.zeros(0, dtype=np.float32)
    gpu_s = rust_s = 0.0
    batches = pol_st = val_st = pv_st = opt_resizes = 0

    if is_v21 and use_packed_obs:
        assert isinstance(buf, V21UPinnedIntoBuffer)
        cg_v21 = cg_runner if isinstance(cg_runner, Arkos22GraphRunner) else None
        while not searcher.is_done():
            tr0 = time.perf_counter()
            while True:
                try:
                    nxt = searcher.next_batch_into_v21(buf.rust_dict)
                    break
                except BufferError as exc:
                    msg = str(exc)
                    if "option" not in msg.lower() and "M=" not in msg:
                        raise
                    m_match = _OPT_OVERFLOW_RE.search(msg)
                    needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                    buf.ensure_option_cap(needed)
                    opt_resizes += 1
            rust_s += time.perf_counter() - tr0
            if nxt is None:
                break
            kind, bs, tot_opts, pk, priv_flag = nxt
            batches += 1
            tg0 = time.perf_counter()
            if kind == "policy":
                pol_st += bs
                sv = buf.slab_view(bs, tot_opts, pk, include_priv=False, include_options=True)
                l_np = _forward_v21_policy_only(model, sv, dev, use_bf16, cg_runner=cg_v21)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                sc_np = searcher.last_value_score_centers()
                sv = buf.slab_view(bs, 0, pk, include_priv=(bool(priv_flag) and not eff_obs), include_options=False)
                v_np = _forward_v21_value_only(
                    model, sv, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=sc_np, score_scale=eff_scale, cg_runner=cg_v21,
                )
            else:
                pv_st += bs
                sv = buf.slab_view(bs, tot_opts, pk, include_priv=(bool(priv_flag) and not eff_obs), include_options=True)
                l_np, v_np = _forward_v21_policy_value(
                    model, sv, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=0.0, score_scale=eff_scale, cg_runner=cg_v21,
                )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1
    elif is_v21:
        cg_v21 = cg_runner if isinstance(cg_runner, Arkos22GraphRunner) else None
        while not searcher.is_done():
            tr0 = time.perf_counter()
            nxt_u = searcher.next_batch_v21()
            rust_s += time.perf_counter() - tr0
            if nxt_u is None:
                break
            kind, batch = nxt_u
            bs = int(batch["batch_size"])
            batches += 1
            tg0 = time.perf_counter()
            if kind == "policy":
                pol_st += bs
                l_np = _forward_v21_policy_only(model, batch, dev, use_bf16, cg_runner=cg_v21)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                sc_np = batch.get("score_center", searcher.last_value_score_centers())
                v_np = _forward_v21_value_only(
                    model, batch, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=sc_np, score_scale=eff_scale, cg_runner=cg_v21,
                )
            else:
                pv_st += bs
                l_np, v_np = _forward_v21_policy_value(
                    model, batch, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=0.0, score_scale=eff_scale, cg_runner=cg_v21,
                )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1
    elif use_packed_obs:
        assert isinstance(buf, PinnedStagingBuffer)
        cg_v18 = cg_runner if isinstance(cg_runner, CudaGraphPolicyRunner) else None
        while not searcher.is_done():
            tr0 = time.perf_counter()
            while True:
                try:
                    nxt = searcher.next_batch_into(buf.rust_dict)
                    break
                except BufferError as exc:
                    msg = str(exc)
                    if "option" not in msg.lower() and "M=" not in msg:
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
            if kind == "policy":
                pol_st += bs
                l_np = _forward_v18_packed_policy_only(model, buf, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg_v18)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                sc_np = searcher.last_value_score_centers()
                v_np = _forward_v18_packed_value_only(
                    model, buf, bs, pk, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=sc_np, score_scale=eff_scale, cg_runner=cg_v18,
                )
            else:
                pv_st += bs
                l_np, v_np = _forward_v18_packed_policy_value(
                    model, buf, bs, tot_opts, pk, dev, use_bf16, obs_only=eff_obs,
                    leaf_mgn_w=eff_mgn_w, score_center=0.0, score_scale=eff_scale,
                )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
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
            sc_np = batch.pop("score_center", 0.0) if kind == "value" else 0.0
            batches += 1
            tg0 = time.perf_counter()
            if kind == "policy":
                pol_st += bs
            elif kind == "value":
                val_st += bs
            else:
                pv_st += bs
            l_np, v_np = _forward_v18_unpacked(
                model, kind, batch, pk, dev, use_bf16, obs_only=eff_obs,
                leaf_mgn_w=eff_mgn_w, score_center=sc_np, score_scale=eff_scale,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1

    res = searcher.result()
    wall_s = time.perf_counter() - t0
    return res, {
        "wall_ms": round(wall_s * 1000.0, 2),
        "gpu_ms": round(gpu_s * 1000.0, 2),
        "rust_ms": round(rust_s * 1000.0, 2),
        "batches": batches,
        "pol_states": pol_st,
        "val_states": val_st,
        "pv_states": pv_st,
        "option_resizes": opt_resizes,
    }


# ---------------------------------------------------------------------------
# Universal Cyclic-Rotation Paired H2H Benchmark Runner (2P / 3P / 4P)
# ---------------------------------------------------------------------------

def _is_exact_mirror(
    *,
    same_model: bool,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    eff_obs_a: bool,
    eff_obs_b: bool,
    mgn_w_a: float,
    mgn_w_b: float,
    scale_a: float,
    scale_b: float,
    map_pool: list[str] | None,
    b_map_pool: list[str] | None,
) -> bool:
    """Return True iff Side A and Side B are a mathematically identical A/A mirror."""
    same_maps = (b_map_pool is None) or (b_map_pool == map_pool)
    return bool(
        same_model
        and (spec_a == spec_b)
        and (eff_obs_a == eff_obs_b)
        and abs(mgn_w_a - mgn_w_b) < 1e-6
        and abs(scale_a - scale_b) < 1e-6
        and same_maps
    )


def _merge_telemetry_dicts(
    acc: dict[str, Any] | None,
    cur: dict[str, Any],
) -> dict[str, Any]:
    """Accumulate `MacroH2HRunner.telemetry()` dicts across isolated mirror cohorts."""
    if acc is None:
        out: dict[str, Any] = {}
        for k, v in cur.items():
            if isinstance(v, dict):
                out[k] = {fk: list(fv) for fk, fv in v.items()}
            elif isinstance(v, list):
                out[k] = list(v)
            else:
                out[k] = v
        return out
    for k, v in cur.items():
        if k not in acc:
            if isinstance(v, dict):
                acc[k] = {fk: list(fv) for fk, fv in v.items()}
            elif isinstance(v, list):
                acc[k] = list(v)
            else:
                acc[k] = v
        elif isinstance(v, dict):
            dst = acc[k]
            for fk, fv in v.items():
                if fk not in dst:
                    dst[fk] = list(fv)
                else:
                    dst[fk] = [int(a) + int(b) for a, b in zip(dst[fk], fv)]
        elif isinstance(v, list):
            acc[k] = [int(a) + int(b) for a, b in zip(acc[k], v)]
        elif isinstance(v, (int, float)):
            acc[k] = acc[k] + v
    return acc


def _resolve_merge_and_cohort_mode(
    *,
    is_exact_mirror: bool,
    can_merge_base: bool,
    n_deals: int,
    merge_same_model: bool | None,
    mirror_cohort_isolation: bool | None,
) -> tuple[bool, bool]:
    """Resolve `(use_cohort_isolation, eff_merge_same_model)` for exact mirrors vs A/B runs.

    - Exact A/A mirrors (`is_exact_mirror=True`): default to per-rotation cohort isolation
      (`r = 0..n_players-1`, running `[(seed_base + d, r) for d in range(n_deals)]` per cohort
      with within-cohort coalescing when `n_deals > 1`) so EVERY cyclic rotation across 2P, 3P,
      and 4P executes bit-identical `(B, M, pk, b_pad, pk_pad, row_indices)` under BF16/WMMA +
      CUDA/HIP Graphs.
    - Non-mirror A/B runs (`is_exact_mirror=False`): single concurrent `MacroH2HRunner` with
      cross-side `merge_same_model=True` by default when Side A/B share a model (zero A/B slowdown).
    """
    use_cohort_isolation = (
        bool(is_exact_mirror) if mirror_cohort_isolation is None else bool(mirror_cohort_isolation and is_exact_mirror)
    )
    if use_cohort_isolation:
        eff_merge = bool(can_merge_base and (int(n_deals) > 1 or merge_same_model is not False))
    elif merge_same_model is None:
        eff_merge = bool(can_merge_base and not is_exact_mirror)
    else:
        eff_merge = bool(can_merge_base and merge_same_model)
    return use_cohort_isolation, eff_merge


def run_macro_u22_h2h(
    label: str,
    model_a: Any,
    model_b: Any,
    device: torch.device | str,
    *,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    n_players: int = 2,
    n_deals: int = 25,
    seed_base: int = 20390000,
    num_threads: int = 8,
    max_batch_size: int = 2048,
    a_obs_value: bool | None = None,
    b_obs_value: bool | None = None,
    a_leaf_mgn_w: float | None = None,
    b_leaf_mgn_w: float | None = None,
    score_scale: float | None = None,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
    ruleset: str = "marine",
    marine_draft: bool = True,
    peaceful: bool = False,
    promo_packs: str = "all",
    use_bf16: bool = True,
    use_packed_obs: bool = True,
    cuda_graph: bool = True,
    allow_rocm_graph: bool = False,
    merge_same_model: bool | None = None,
    mirror_cohort_isolation: bool | None = None,
    algo_label_a: str = "",
    algo_label_b: str = "",
) -> dict[str, Any]:
    """Multi-seat (`2P/3P/4P`) cyclic-rotation `MacroH2HRunner` evaluation with full `AGENTS.md §4` stats."""
    dev = torch.device(device)
    np_int = int(n_players)
    if not (2 <= np_int <= 4):
        raise ValueError(f"n_players must be 2..=4, got {np_int}")

    games: list[tuple[int, int]] = [
        (int(seed_base) + d, seat_a) for d in range(int(n_deals)) for seat_a in range(np_int)
    ]

    v21_a = is_v21u_model(model_a)
    v21_b = is_v21u_model(model_b)
    enc_a = int(getattr(model_a, "encoder_version", 21 if v21_a else 18))
    enc_b = int(getattr(model_b, "encoder_version", 21 if v21_b else 18))
    ms_a = int(getattr(model_a, "max_seats", spec_a.get("max_seats", 4)))
    ms_b = int(getattr(model_b, "max_seats", spec_b.get("max_seats", 4)))

    sa = dict(spec_a)
    sb = dict(spec_b)
    eff_obs_a = (not bool(sa.get("privileged", np_int == 2))) if a_obs_value is None else bool(a_obs_value)
    eff_obs_b = (not bool(sb.get("privileged", np_int == 2))) if b_obs_value is None else bool(b_obs_value)

    for sp, is_v21, enc_v, ms, obs_v, role in (
        (sa, v21_a, enc_a, ms_a, eff_obs_a, "side_a"),
        (sb, v21_b, enc_b, ms_b, eff_obs_b, "side_b"),
    ):
        if ms < np_int:
            raise ValueError(f"[{role}] model max_seats={ms} < n_players={np_int}")
        sp["max_seats"] = ms
        sp["v18_housing"] = bool(is_v21 or enc_v >= 18)
        sp["enc_v21"] = is_v21
        sp["collect_history"] = bool(is_v21 or sp.get("collect_history", False))
        if sp.get("kind") in ("macro", "gumbel"):
            sp["privileged"] = not obs_v
            if obs_v:
                _assert_has_obs_value(model_a if role == "side_a" else model_b, True)
        validate_u22_spec(sp, n_players=np_int, role=role)

    mgn_w_a = float(sa.get("term_mgn_w", 0.15)) if a_leaf_mgn_w is None else float(a_leaf_mgn_w)
    mgn_w_b = float(sb.get("term_mgn_w", 0.15)) if b_leaf_mgn_w is None else float(b_leaf_mgn_w)
    scale_a = float(sa.get("score_center_scale", 20.0)) if score_scale is None else float(score_scale)
    scale_b = float(sb.get("score_center_scale", 20.0)) if score_scale is None else float(score_scale)

    eff_bs = max(64, int(max_batch_size))
    same_model = model_a is model_b
    can_merge_base = (
        same_model
        and (v21_a == v21_b)
        and (enc_a == enc_b)
        and (ms_a == ms_b)
        and (eff_obs_a == eff_obs_b)
        and abs(mgn_w_a - mgn_w_b) < 1e-6
        and abs(scale_a - scale_b) < 1e-6
    )
    is_exact_mirror = _is_exact_mirror(
        same_model=same_model,
        spec_a=sa,
        spec_b=sb,
        eff_obs_a=eff_obs_a,
        eff_obs_b=eff_obs_b,
        mgn_w_a=mgn_w_a,
        mgn_w_b=mgn_w_b,
        scale_a=scale_a,
        scale_b=scale_b,
        map_pool=map_pool,
        b_map_pool=b_map_pool,
    )
    use_cohort_isolation, want_merge = _resolve_merge_and_cohort_mode(
        is_exact_mirror=is_exact_mirror,
        can_merge_base=can_merge_base,
        n_deals=int(n_deals),
        merge_same_model=merge_same_model,
        mirror_cohort_isolation=mirror_cohort_isolation,
    )
    cohort_specs: list[list[tuple[int, int]]] = (
        [[(int(seed_base) + d, r) for d in range(int(n_deals))] for r in range(np_int)]
        if use_cohort_isolation
        else [games]
    )

    saved_fb: list[tuple[Any, Any]] = []
    for mdl in (model_a, model_b):
        if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
            saved_fb.append((mdl, mdl.fixed_board_id))
            mdl.fixed_board_id = None

    pin_mem = dev.type == "cuda"
    init_opt_cap = max(65536, eff_bs * 64)
    buf_v21_a: V21UPinnedIntoBuffer | None = None
    buf_v21_b: V21UPinnedIntoBuffer | None = None
    buf_v18_a: PinnedStagingBuffer | None = None
    buf_v18_b: PinnedStagingBuffer | None = None

    if use_packed_obs:
        a_priv_alloc = bool(sa.get("kind") in ("macro", "gumbel") and not eff_obs_a)
        b_priv_alloc = bool(sb.get("kind") in ("macro", "gumbel") and not eff_obs_b)
        if v21_a:
            buf_v21_a = V21UPinnedIntoBuffer(
                eff_bs, privileged=(a_priv_alloc or (v21_b and b_priv_alloc)),
                option_cap=init_opt_cap, pin_memory=pin_mem,
            )
            buf_v21_b = buf_v21_a if v21_b else None
        elif v21_b:
            buf_v21_b = V21UPinnedIntoBuffer(
                eff_bs, privileged=b_priv_alloc, option_cap=init_opt_cap, pin_memory=pin_mem
            )
        if not v21_a:
            buf_v18_a = PinnedStagingBuffer(
                eff_bs, encoder_version=enc_a, max_seats=ms_a, privileged=a_priv_alloc,
                option_cap=init_opt_cap, pin_memory=pin_mem,
            )
        if not v21_b:
            if (
                buf_v18_a is not None
                and enc_b == enc_a
                and ms_b == ms_a
                and (b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc))
            ):
                buf_v18_b = buf_v18_a
            else:
                buf_v18_b = PinnedStagingBuffer(
                    eff_bs, encoder_version=enc_b, max_seats=ms_b, privileged=b_priv_alloc,
                    option_cap=init_opt_cap, pin_memory=pin_mem,
                )

    cg_a: Any | None = None
    cg_b: Any | None = None
    use_cg = bool(cuda_graph and dev.type == "cuda")
    if use_cg:
        if v21_a:
            cg_a = Arkos22GraphRunner(model_a, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)
        elif use_packed_obs:
            cg_a = CudaGraphPolicyRunner(model_a, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)
        if model_b is model_a:
            cg_b = cg_a
        elif v21_b:
            cg_b = Arkos22GraphRunner(model_b, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)
        elif use_packed_obs:
            cg_b = CudaGraphPolicyRunner(model_b, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    a_pol_st = a_val_st = a_pv_st = 0
    b_pol_st = b_val_st = b_pv_st = 0
    a_batches = b_batches = opt_resizes = 0
    a_gpu_s = b_gpu_s = rust_s = 0.0
    empty_f32 = np.zeros(0, dtype=np.float32)
    merged_active = False
    n_games = len(games)
    raw_ordered: list[dict[str, Any] | None] = [None] * n_games
    tel_acc: dict[str, Any] | None = None

    try:
        for cohort_idx, cohort_games in enumerate(cohort_specs):
            tr_init = time.perf_counter()
            runner = arknova_rs.MacroH2HRunner(
                cohort_games,
                sa,
                sb,
                det_base_seed=int(seed_base) + 99991,
                num_threads=int(num_threads),
                max_batch_size=eff_bs,
                use_py_rng=False,
                map_pool=map_pool,
                b_map_pool=b_map_pool,
                n_players=np_int,
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                promo_packs=str(promo_packs),
            )
            if want_merge:
                try:
                    runner.set_merge_same_model(True)
                    merged_active = True
                except ValueError:
                    pass
            rust_s += time.perf_counter() - tr_init

            while True:
                tr0 = time.perf_counter()
                peek = runner.peek_next_batch()
                if peek is None:
                    rust_s += time.perf_counter() - tr0
                    break
                mid_peek, _kind_peek, _priv_peek = peek
                is_v21_cur = bool(runner.model_enc_v21(mid_peek))

                if use_packed_obs and is_v21_cur:
                    assert buf_v21_a is not None or buf_v21_b is not None
                    b0 = buf_v21_a if buf_v21_a is not None else buf_v21_b
                    b1 = buf_v21_b if buf_v21_b is not None else buf_v21_a
                    assert b0 is not None and b1 is not None
                    while True:
                        try:
                            nxt_p = runner.next_batch_into_v21(b0.rust_dict, None if b1 is b0 else b1.rust_dict)
                            break
                        except BufferError as exc:
                            msg = str(exc)
                            if "option" not in msg.lower() and "M=" not in msg:
                                raise
                            m_match = _OPT_OVERFLOW_RE.search(msg)
                            needed = int(m_match.group(1)) if m_match else (max(b0.option_cap, b1.option_cap) * 2)
                            b0.ensure_option_cap(needed)
                            if b1 is not b0:
                                b1.ensure_option_cap(needed)
                            opt_resizes += 1
                    rust_s += time.perf_counter() - tr0
                    if nxt_p is None:
                        break
                    mid, kind, bs, tot_opts, pk, priv_flag = nxt_p
                    ca, cb = runner.last_batch_side_counts()
                    mdl = model_a if mid == 0 else model_b
                    cg = cg_a if mid == 0 else cg_b
                    obs_v = eff_obs_a if mid == 0 else eff_obs_b
                    mgn_w = mgn_w_a if mid == 0 else mgn_w_b
                    sc_s = scale_a if mid == 0 else scale_b
                    cur_buf = b0 if mid == 0 else b1
                    tg0 = time.perf_counter()
                    if kind == "policy":
                        sv = cur_buf.slab_view(bs, tot_opts, pk, include_priv=False, include_options=True)
                        l_np = _forward_v21_policy_only(mdl, sv, dev, use_bf16, cg_runner=cg)
                        v_np = empty_f32
                    elif kind == "value":
                        l_np = empty_f32
                        sc_np = runner.last_value_score_centers()
                        sv = cur_buf.slab_view(bs, 0, pk, include_priv=(bool(priv_flag) and not obs_v), include_options=False)
                        v_np = _forward_v21_value_only(
                            mdl, sv, dev, use_bf16, obs_only=obs_v,
                            leaf_mgn_w=mgn_w, score_center=sc_np, score_scale=sc_s, cg_runner=cg,
                        )
                    else:
                        sv = cur_buf.slab_view(bs, tot_opts, pk, include_priv=(bool(priv_flag) and not obs_v), include_options=True)
                        l_np, v_np = _forward_v21_policy_value(
                            mdl, sv, dev, use_bf16, obs_only=obs_v,
                            leaf_mgn_w=mgn_w, score_center=0.0, score_scale=sc_s, cg_runner=cg,
                        )
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    dt_g = time.perf_counter() - tg0
                elif use_packed_obs and not is_v21_cur:
                    assert buf_v18_a is not None or buf_v18_b is not None
                    b0 = buf_v18_a if buf_v18_a is not None else buf_v18_b
                    b1 = buf_v18_b if buf_v18_b is not None else buf_v18_a
                    assert b0 is not None and b1 is not None
                    while True:
                        try:
                            nxt_p = runner.next_batch_into(b0.rust_dict, None if b1 is b0 else b1.rust_dict)
                            break
                        except BufferError as exc:
                            msg = str(exc)
                            if "option" not in msg.lower() and "M=" not in msg:
                                raise
                            m_match = _OPT_OVERFLOW_RE.search(msg)
                            needed = int(m_match.group(1)) if m_match else (max(b0.option_cap, b1.option_cap) * 2)
                            b0.ensure_option_cap(needed)
                            if b1 is not b0:
                                b1.ensure_option_cap(needed)
                            opt_resizes += 1
                    rust_s += time.perf_counter() - tr0
                    if nxt_p is None:
                        break
                    mid, kind, bs, tot_opts, pk, _priv_flag = nxt_p
                    ca, cb = runner.last_batch_side_counts()
                    mdl = model_a if mid == 0 else model_b
                    cg = cg_a if mid == 0 else cg_b
                    obs_v = eff_obs_a if mid == 0 else eff_obs_b
                    mgn_w = mgn_w_a if mid == 0 else mgn_w_b
                    sc_s = scale_a if mid == 0 else scale_b
                    cur_buf = b0 if mid == 0 else b1
                    tg0 = time.perf_counter()
                    if kind == "policy":
                        l_np = _forward_v18_packed_policy_only(mdl, cur_buf, bs, tot_opts, pk, dev, use_bf16, cg_runner=cg)
                        v_np = empty_f32
                    elif kind == "value":
                        l_np = empty_f32
                        sc_np = runner.last_value_score_centers()
                        v_np = _forward_v18_packed_value_only(
                            mdl, cur_buf, bs, pk, dev, use_bf16, obs_only=obs_v,
                            leaf_mgn_w=mgn_w, score_center=sc_np, score_scale=sc_s, cg_runner=cg,
                        )
                    else:
                        l_np, v_np = _forward_v18_packed_policy_value(
                            mdl, cur_buf, bs, tot_opts, pk, dev, use_bf16, obs_only=obs_v,
                            leaf_mgn_w=mgn_w, score_center=0.0, score_scale=sc_s,
                        )
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    dt_g = time.perf_counter() - tg0
                else:
                    nxt_u = runner.next_batch()
                    rust_s += time.perf_counter() - tr0
                    if nxt_u is None:
                        break
                    mid, kind, batch = nxt_u
                    ca, cb = runner.last_batch_side_counts()
                    mdl = model_a if mid == 0 else model_b
                    cg = cg_a if mid == 0 else cg_b
                    obs_v = eff_obs_a if mid == 0 else eff_obs_b
                    mgn_w = mgn_w_a if mid == 0 else mgn_w_b
                    sc_s = scale_a if mid == 0 else scale_b
                    tg0 = time.perf_counter()
                    if is_v21_cur:
                        bs = int(batch["batch_size"])
                        if kind == "policy":
                            l_np = _forward_v21_policy_only(mdl, batch, dev, use_bf16, cg_runner=cg)
                            v_np = empty_f32
                        elif kind == "value":
                            l_np = empty_f32
                            sc_np = batch.get("score_center", runner.last_value_score_centers())
                            v_np = _forward_v21_value_only(
                                mdl, batch, dev, use_bf16, obs_only=obs_v,
                                leaf_mgn_w=mgn_w, score_center=sc_np, score_scale=sc_s, cg_runner=cg,
                            )
                        else:
                            l_np, v_np = _forward_v21_policy_value(
                                mdl, batch, dev, use_bf16, obs_only=obs_v,
                                leaf_mgn_w=mgn_w, score_center=0.0, score_scale=sc_s, cg_runner=cg,
                            )
                    else:
                        pk = int(batch.pop("pack_len"))
                        bs = int(batch["scalars"].shape[0])
                        sc_np = batch.pop("score_center", 0.0) if kind == "value" else 0.0
                        l_np, v_np = _forward_v18_unpacked(
                            mdl, kind, batch, pk, dev, use_bf16, obs_only=obs_v,
                            leaf_mgn_w=mgn_w, score_center=sc_np, score_scale=sc_s,
                        )
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    dt_g = time.perf_counter() - tg0

                # Accurate per-side accounting even under `merge_same_model=True`!
                tot_c = max(1, ca + cb)
                if ca > 0:
                    a_batches += 1
                    a_gpu_s += dt_g * (float(ca) / float(tot_c))
                    if kind == "policy":
                        a_pol_st += ca
                    elif kind == "value":
                        a_val_st += ca
                    else:
                        a_pv_st += ca
                if cb > 0:
                    b_batches += 1
                    b_gpu_s += dt_g * (float(cb) / float(tot_c))
                    if kind == "policy":
                        b_pol_st += cb
                    elif kind == "value":
                        b_val_st += cb
                    else:
                        b_pv_st += cb

                tr1 = time.perf_counter()
                runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1

            cohort_raw = runner.results()
            tel_acc = _merge_telemetry_dicts(tel_acc, runner.telemetry())
            if use_cohort_isolation:
                assert len(cohort_raw) == int(n_deals), (
                    f"Expected {n_deals} results in cohort {cohort_idx}, got {len(cohort_raw)}"
                )
                for d_idx, item in enumerate(cohort_raw):
                    raw_ordered[d_idx * np_int + cohort_idx] = item
            else:
                assert len(cohort_raw) == n_games, f"Expected {n_games} results, got {len(cohort_raw)}"
                for g_idx, item in enumerate(cohort_raw):
                    raw_ordered[g_idx] = item
    finally:
        for mdl, fb in saved_fb:
            mdl.fixed_board_id = fb

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0

    raw = [x for x in raw_ordered if x is not None]
    tel = tel_acc if tel_acc is not None else {}
    assert len(raw) == n_games, f"Expected {n_games} results, got {len(raw)}"

    wins = losses = ties = failed = truncated = 0
    win_shares: list[float] = []
    ef_a_all: list[float] = []
    ef_opp_all: list[float] = []
    audits_a: list[dict[str, Any]] = []
    audits_opp: list[dict[str, Any]] = []
    by_seat_acc: dict[int, dict[str, list[float]]] = {
        s: {"wr": [], "hyb": [], "rnk": [], "vp": [], "mgn": [], "ef_a": [], "def": []} for s in range(np_int)
    }
    by_map_acc: dict[str, dict[str, list[float]]] = {}
    per_game_rows: list[dict[str, Any]] = []
    deal_rows: list[dict[str, Any]] = []

    for d in range(int(n_deals)):
        d_wr: list[float] = []
        d_hyb: list[float] = []
        d_rnk: list[float] = []
        d_vp: list[float] = []
        d_mgn: list[float] = []
        d_def: list[float] = []
        deal_map = "map0"
        for s_off in range(np_int):
            r = raw[d * np_int + s_off]
            a_seat = int(r["seat_a"])
            scores = [int(x) for x in r["scores"][:np_int]]
            winners = [int(x) for x in r["winners"]]
            seats_info = r.get("seats") or []
            mname = str(r.get("map_name", "map0"))
            deal_map = mname
            if r.get("truncated", False):
                truncated += 1
                per_game_rows.append({"seed": int(r["seed"]), "seat_a": a_seat, "map": mname, "status": "truncated"})
                continue

            if a_seat in winners:
                if len(winners) == 1:
                    wins += 1
                    ws = 1.0
                else:
                    ties += 1
                    ws = 1.0 / float(len(winners))
            else:
                losses += 1
                ws = 0.0

            tbs = (
                [int(seats_info[i].get("projects_supported", 0)) for i in range(np_int)]
                if len(seats_info) >= np_int
                else [0] * np_int
            )
            py_outs, py_mgns, py_rnks = hybrid_rank_outcomes_and_margins_py(scores, tbs)
            if "outcomes" in r and "margins" in r and "ranks" in r:
                hyb_a = float(r["outcomes"][a_seat])
                mgn_a = float(r["margins"][a_seat])
                rnk_a = float(r["ranks"][a_seat])
                assert abs(hyb_a - py_outs[a_seat]) <= 1e-5, f"hybrid mismatch: {hyb_a} vs {py_outs[a_seat]}"
                assert abs(mgn_a - py_mgns[a_seat]) <= 1e-5, f"margin mismatch: {mgn_a} vs {py_mgns[a_seat]}"
            else:
                hyb_a, mgn_a, rnk_a = py_outs[a_seat], py_mgns[a_seat], py_rnks[a_seat]

            opp_avg_vp = sum(scores[j] for j in range(np_int) if j != a_seat) / float(np_int - 1)
            vp_vs_avg = float(scores[a_seat]) - opp_avg_vp

            win_shares.append(ws)
            d_wr.append(ws)
            d_hyb.append(hyb_a)
            d_rnk.append(rnk_a)
            d_vp.append(vp_vs_avg)
            d_mgn.append(mgn_a)

            ef_a = delta_ef = None
            if len(seats_info) >= np_int:
                aud_a = seats_info[a_seat]
                audits_a.append(aud_a)
                ef_a = (float(aud_a["score"]) + 114.0) / max(1.0, float(aud_a["turns"]))
                ef_a_all.append(ef_a)
                opp_efs = []
                for j in range(np_int):
                    if j != a_seat:
                        audits_opp.append(seats_info[j])
                        oef = (float(seats_info[j]["score"]) + 114.0) / max(1.0, float(seats_info[j]["turns"]))
                        opp_efs.append(oef)
                        ef_opp_all.append(oef)
                delta_ef = ef_a - float(np.mean(opp_efs))
                d_def.append(delta_ef)

            by_seat_acc[a_seat]["wr"].append(ws)
            by_seat_acc[a_seat]["hyb"].append(hyb_a)
            by_seat_acc[a_seat]["rnk"].append(rnk_a)
            by_seat_acc[a_seat]["vp"].append(vp_vs_avg)
            by_seat_acc[a_seat]["mgn"].append(mgn_a)
            if ef_a is not None and delta_ef is not None:
                by_seat_acc[a_seat]["ef_a"].append(ef_a)
                by_seat_acc[a_seat]["def"].append(delta_ef)

            bm = by_map_acc.setdefault(mname, {"wr": [], "hyb": [], "rnk": [], "vp": [], "mgn": [], "ef_a": [], "def": []})
            bm["wr"].append(ws)
            bm["hyb"].append(hyb_a)
            bm["rnk"].append(rnk_a)
            bm["vp"].append(vp_vs_avg)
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
                    "hyb_a": round(hyb_a, 4),
                    "rank_a": round(rnk_a, 2),
                    "vp_vs_avg_a": round(vp_vs_avg, 2),
                    "margin_a": round(mgn_a, 1),
                    "ef_a": round(ef_a, 4) if ef_a is not None else None,
                    "delta_ef": round(delta_ef, 4) if delta_ef is not None else None,
                }
            )

        if len(d_wr) == np_int:
            deal_rows.append(
                {
                    "seed": int(seed_base) + d,
                    "map": deal_map,
                    "is_fast": deal_map.lower() in FAST_RUSH_MAPS,
                    "wr": float(np.mean(d_wr)),
                    "hyb": float(np.mean(d_hyb)),
                    "rnk": float(np.mean(d_rnk)),
                    "vp_vs_avg": float(np.mean(d_vp)),
                    "mgn_vs_best": float(np.mean(d_mgn)),
                    "delta_ef": float(np.mean(d_def)) if len(d_def) == np_int else None,
                }
            )

    assert wins + losses + ties + failed + truncated == n_games

    all_stats = _summarize_deal_bucket(deal_rows, n_players=np_int)
    fast_deals = [dr for dr in deal_rows if dr["is_fast"]]
    nonfast_deals = [dr for dr in deal_rows if not dr["is_fast"]]
    fast_stats = _summarize_deal_bucket(fast_deals, n_players=np_int)
    nonfast_stats = _summarize_deal_bucket(nonfast_deals, n_players=np_int)

    power_warnings: list[str] = []
    if len(deal_rows) < 2:
        power_warnings.append(f"insufficient_paired_deals({len(deal_rows)} < 2)")
    else:
        pwr1 = all_stats.get("power_at_1vp")
        mde = all_stats.get("mde_80pct_vp")
        if pwr1 is not None and float(pwr1) < 0.80:
            power_warnings.append(
                f"underpowered_at_1vp(power={pwr1:.3f}<0.80, mde_80pct={mde:.2f}vp, "
                f"deals_needed={all_stats.get('deals_needed_80pct_1vp')})"
            )
    if truncated > 0:
        power_warnings.append(f"truncated_games({truncated})")

    agg_a = _aggregate_seat_audits(audits_a)
    agg_opp = _aggregate_seat_audits(audits_opp)
    ef_ratio_a = (
        (float(agg_a["avg_vp"]) + 114.0) / max(1e-9, float(agg_a["avg_turns"]))
        if agg_a is not None
        else None
    )
    ef_ratio_opp = (
        (float(agg_opp["avg_vp"]) + 114.0) / max(1e-9, float(agg_opp["avg_turns"]))
        if agg_opp is not None
        else None
    )

    tot_st_a = a_pol_st + a_val_st + a_pv_st
    tot_st_b = b_pol_st + b_val_st + b_pv_st
    gpu_time_ratio = round(a_gpu_s / b_gpu_s, 4) if b_gpu_s > 1e-9 else None
    states_ratio_ab = round(float(tot_st_a) / float(tot_st_b), 4) if tot_st_b > 0 else None

    by_seat = {
        str(s): {
            "games": len(v["wr"]),
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "hybrid_outcome": round(float(np.mean(v["hyb"])), 4) if v["hyb"] else 0.0,
            "avg_rank": round(float(np.mean(v["rnk"])), 3) if v["rnk"] else 0.0,
            "vp_vs_avg": round(float(np.mean(v["vp"])), 2) if v["vp"] else 0.0,
            "margin_vs_best": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for s, v in by_seat_acc.items()
    }
    by_map = {
        mn: {
            "games": len(v["wr"]),
            "is_fast": mn.lower() in FAST_RUSH_MAPS,
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "hybrid_outcome": round(float(np.mean(v["hyb"])), 4) if v["hyb"] else 0.0,
            "avg_rank": round(float(np.mean(v["rnk"])), 3) if v["rnk"] else 0.0,
            "vp_vs_avg": round(float(np.mean(v["vp"])), 2) if v["vp"] else 0.0,
            "margin_vs_best": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for mn, v in sorted(by_map_acc.items())
    }

    return {
        "label": label,
        "search_algo_a": algo_label_a or str(sa.get("kind", "macro")),
        "search_algo_b": algo_label_b or str(sb.get("kind", "macro")),
        "n_players": np_int,
        "ruleset": str(ruleset),
        "marine_draft": bool(marine_draft),
        "peaceful": bool(peaceful),
        "promo_packs": str(promo_packs),
        "seed_base": int(seed_base),
        "n_deals": int(n_deals),
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": round(float(np.mean(win_shares)) if win_shares else 0.0, 4),
        "paired_wr": all_stats.get("paired_wr", 0.0),
        "se_wr": all_stats.get("se_wr", 0.0),
        "t_wr": all_stats.get("t_wr"),
        "p_wr": all_stats.get("p_wr", 1.0),
        "hybrid_outcome": all_stats.get("hybrid_outcome", 0.0),
        "se_hybrid": all_stats.get("se_hybrid", 0.0),
        "t_hybrid": all_stats.get("t_hybrid"),
        "p_hybrid": all_stats.get("p_hybrid", 1.0),
        "avg_rank": all_stats.get("avg_rank", 0.0),
        "se_rank": all_stats.get("se_rank", 0.0),
        "paired_vp": all_stats.get("paired_vp", 0.0),
        "se_vp": all_stats.get("se_vp", 0.0),
        "t_vp": all_stats.get("t_vp"),
        "p_vp": all_stats.get("p_vp", 1.0),
        "paired_margin_vs_best": all_stats.get("paired_margin_vs_best", 0.0),
        "paired_sd": all_stats.get("paired_sd"),
        "mde_80pct_vp": all_stats.get("mde_80pct_vp"),
        "power_at_1vp": all_stats.get("power_at_1vp"),
        "power_at_2vp": all_stats.get("power_at_2vp"),
        "power_warnings": power_warnings,
        "by_bucket": {
            "all": all_stats,
            "fast": fast_stats,
            "nonfast": nonfast_stats,
        },
        "ef": {
            "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
            "ef_game_opp": round(float(np.mean(ef_opp_all)), 4) if ef_opp_all else None,
            "paired_delta_ef": all_stats.get("paired_delta_ef"),
            "se_delta_ef": all_stats.get("se_delta_ef"),
            "t_delta_ef": all_stats.get("t_delta_ef"),
            "p_delta_ef": all_stats.get("p_delta_ef"),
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
        "telemetry": tel,
        "compute_parity": {
            "gpu_time_ratio": gpu_time_ratio,
            "total_states_ratio_ab": states_ratio_ab,
            "merge_same_model": merged_active,
            "is_exact_mirror": is_exact_mirror,
            "mirror_cohort_isolation": use_cohort_isolation,
            "cohorts_run": len(cohort_specs),
        },
        "perf": {
            "elapsed_s": round(dt, 2),
            "s_per_game": round(dt / max(1, n_games), 2),
            "a_gpu_s": round(a_gpu_s, 3),
            "b_gpu_s": round(b_gpu_s, 3),
            "gpu_time_ratio": gpu_time_ratio,
            "rust_s": round(rust_s, 3),
            "a_batches": a_batches,
            "b_batches": b_batches,
            "a_pol_states": a_pol_st,
            "a_val_states": a_val_st,
            "a_pv_states": a_pv_st,
            "b_pol_states": b_pol_st,
            "b_val_states": b_val_st,
            "b_pv_states": b_pv_st,
            "option_resizes": opt_resizes,
            "packed_active": bool(use_packed_obs),
            "cg_a": cg_a.stats() if cg_a is not None else None,
            "cg_b": cg_b.stats() if (cg_b is not None and cg_b is not cg_a) else None,
        },
        "per_game": per_game_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Arkos 2.2 Universal MacroSearch v10 (2P) / v10-MP (3P/4P) Benchmark Harness."
    )
    ap.add_argument("--ckpt-a", type=str, required=True, help="Seat A checkpoint (v21u_fp or v18)")
    ap.add_argument("--ckpt-b", type=str, default="", help="Opponent seats checkpoint (default: same as --ckpt-a)")
    ap.add_argument("--n-players", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--preset-a", type=str, default="v10_fast", choices=list(VALID_PRESETS))
    ap.add_argument("--preset-b", type=str, default="greedy", choices=list(VALID_PRESETS))
    ap.add_argument("--n-deals", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20390000)
    ap.add_argument("--maps", type=str, default="25maps", help="map0 | 10maps | 25maps | exp7 | comma list")
    ap.add_argument("--b-maps", type=str, default="", help="Optional separate map pool for Side B")
    ap.add_argument("--ruleset", type=str, default="marine", choices=["marine", "base"])
    ap.add_argument("--no-marine-draft", action="store_true", default=False)
    ap.add_argument("--peaceful", action="store_true", default=False)
    ap.add_argument("--promo-packs", type=str, default="all")
    ap.add_argument("--a-obs-value", action="store_true", default=False, help="Force V_obs on Side A")
    ap.add_argument("--b-obs-value", action="store_true", default=False, help="Force V_obs on Side B")
    ap.add_argument("--allow-vworld-mp", action="store_true", default=False, help="Ablation-only: allow V_world in 3P/4P")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--unpacked", action="store_true", default=False)
    ap.add_argument("--no-cuda-graph", action="store_true", default=False)
    ap.add_argument("--allow-rocm-graph", action="store_true", default=False)
    mg_grp = ap.add_mutually_exclusive_group()
    mg_grp.add_argument(
        "--merge-same-model",
        dest="merge_same_model",
        action="store_true",
        default=None,
        help="Force cross-side batch merging when Side A/B share a model (default: auto)",
    )
    mg_grp.add_argument(
        "--no-merge-same-model",
        dest="merge_same_model",
        action="store_false",
        help="Disable cross-side batch merging (default: auto — enabled for same-model A/B, isolated on exact A/A mirrors)",
    )
    ap.add_argument(
        "--no-mirror-cohort-isolation",
        action="store_true",
        default=False,
        help="Disable per-rotation cohort isolation on exact A/A mirrors (debug/ablation only)",
    )
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--allow-holdout-seed", action="store_true", default=False)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if not args.allow_holdout_seed:
        assert_non_holdout_seed(args.seed_base, args.n_deals)

    dev_s = args.device.strip()
    if dev_s:
        device = torch.device(dev_s)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    map_pool = parse_map_arg(args.maps)
    b_map_pool = parse_map_arg(args.b_maps) if args.b_maps.strip() else None

    with coop_gpu_lock(
        f"run_macro_u22 {args.n_players}P {args.preset_a}_vs_{args.preset_b}",
        device=device,
        no_gpu_lock=args.no_gpu_lock,
    ):
        model_a, _ = load_u22_checkpoint(args.ckpt_a, device, use_ema=True)
        model_a.eval()
        if args.ckpt_b.strip() and Path(args.ckpt_b).resolve() != Path(args.ckpt_a).resolve():
            model_b, _ = load_u22_checkpoint(args.ckpt_b, device, use_ema=True)
            model_b.eval()
        else:
            model_b = model_a

        a_obs_arg: bool | None = True if args.a_obs_value else None
        b_obs_arg: bool | None = True if args.b_obs_value else None
        spec_a, eff_obs_a, algo_a = build_u22_macro_spec(
            args.n_players, preset=args.preset_a, model=model_a,
            obs_value=a_obs_arg, allow_vworld_mp=args.allow_vworld_mp,
        )
        spec_b, eff_obs_b, algo_b = build_u22_macro_spec(
            args.n_players, preset=args.preset_b, model=model_b,
            obs_value=b_obs_arg, allow_vworld_mp=args.allow_vworld_mp,
        )

        run_label = args.label.strip() or f"U22_{args.n_players}P_{args.preset_a}_vs_{args.preset_b}"
        res = run_macro_u22_h2h(
            run_label,
            model_a,
            model_b,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_players=args.n_players,
            n_deals=args.n_deals,
            seed_base=args.seed_base,
            num_threads=args.threads,
            max_batch_size=args.max_batch_size,
            a_obs_value=eff_obs_a,
            b_obs_value=eff_obs_b,
            map_pool=map_pool,
            b_map_pool=b_map_pool,
            ruleset=args.ruleset,
            marine_draft=(not args.no_marine_draft),
            peaceful=args.peaceful,
            promo_packs=args.promo_packs,
            use_bf16=use_bf16,
            use_packed_obs=(not args.unpacked),
            cuda_graph=(not args.no_cuda_graph),
            allow_rocm_graph=args.allow_rocm_graph,
            merge_same_model=args.merge_same_model,
            mirror_cohort_isolation=(False if args.no_mirror_cohort_isolation else None),
            algo_label_a=algo_a,
            algo_label_b=algo_b,
        )

    ef = res["ef"]
    fb = res["by_bucket"]["fast"]
    nfb = res["by_bucket"]["nonfast"]
    print(
        f"[{res['label']}] {res['search_algo_a']} vs {res['search_algo_b']} | "
        f"{res['n_games']}g ({res['wins']}W-{res['losses']}L-{res['ties']}T, trunc={res['truncated']}) | "
        f"WR={float(res['paired_wr'])*100:.2f}% (p={float(res['p_wr']):.4f}) | "
        f"Hyb={float(res['hybrid_outcome']):+.4f}±{float(res.get('se_hybrid') or 0.0):.4f} (p={float(res['p_hybrid']):.4f}) | "
        f"VP={float(res['paired_vp']):+.3f}±{float(res.get('se_vp') or 0.0):.3f} (p={float(res['p_vp']):.4f}, sd={res['paired_sd']}, "
        f"MDE80={res['mde_80pct_vp']}, pwr1={res['power_at_1vp']}) | "
        f"Fast={fb.get('paired_vp')}({fb.get('n_deals', 0)}d) NonFast={nfb.get('paired_vp')}({nfb.get('n_deals', 0)}d) | "
        f"EF={ef['ef_game_a']} vs {ef['ef_game_opp']} (dEF={ef['paired_delta_ef']}) | "
        f"gpu_ratio={res['perf']['gpu_time_ratio']} | {res['perf']['s_per_game']:.2f}s/g",
        flush=True,
    )
    if res["power_warnings"]:
        print(f"[POWER_WARN] {'; '.join(res['power_warnings'])}", flush=True)
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
