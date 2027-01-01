#!/usr/bin/env python3
"""Arkos 2.2 Search Harness, Evaluation Driver, & Regime A0/A1 PCR Shard Collector.

Supports:
  - Mode `h2h` (default): True-CRN H2H evaluation (`Axis A/B/C` presets vs `v43_fast`, `v43_titan`,
    `v7_turbo`, `greedy`, or mirror `A/A`) with full honest statistical disclosure & `--sprt`.
  - Mode `collect-pcr`: Regime A0 (`MacroPcrRunner`) & Regime A1 (`GumbelIsMctsRunner`) asymmetric
    PCR data collection writing canonical packed `exit_shards.py` mmap/compressed shards (`--out-shards`).
  - Native `enc_v21` 3-slab + `Arkos22ESNet` + `Arkos22GraphRunner` (`--cuda-graph --allow-rocm`)
    AND legacy/production `FastArkNovaPPONet` (`4.5B`, `2.0-5.5B` v18/v20) AND `--mock-cpu`.
  - Sacred Holdout hard-block (`[20261200..20261299]` & `[20262000..20264499]` rejected unless
    `--confirm-holdout-oneshot` is explicitly passed).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(__file__).resolve().parents[2]
_PY_EXT_DIR = (_THIS_REPO / "py_ext").resolve()
os.environ.setdefault("ARKNOVA_RS_ROOT", str(_THIS_REPO))
for _p in (str(_THIS_REPO), str(_PY_EXT_DIR)):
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

from python.ppo.exit_shards import UnifiedShardWriter
from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
from python.search.run_macro_v5 import (
    FAST_RUSH_MAPS,
    RESERVED_HOLDOUT_RANGES,
    _student_t_two_sided_p,
    build_v5_macro_spec as build_legacy_macro_spec,
    compute_paired_power_stats,
    compute_paired_vp_sprt,
)

configure_rocm_sdpa()

# ============================================================================
# Holdout Guard (AGENTS.md Section 2.4 — Hard-Blocked Unless One-Shot Confirmed)
# ============================================================================


def assert_non_holdout_seeds(
    seed_base: int,
    n_deals: int,
    *,
    confirm_holdout_oneshot: bool = False,
) -> None:
    """Hard-block Sacred Holdout ranges `[20261200..20261299]` and `[20262000..20264499]`."""
    lo = int(seed_base)
    hi = int(seed_base) + max(0, int(n_deals) - 1)
    for r_lo, r_hi in RESERVED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            if not confirm_holdout_oneshot:
                raise ValueError(
                    f"HOLDOUT VIOLATION: deal seed range [{lo}..{hi}] overlaps Sacred Holdout "
                    f"[{r_lo}..{r_hi}]. Refusing to run without explicit --confirm-holdout-oneshot!"
                )


def parse_map_pool_str(maps_arg: str) -> list[str]:
    s = (maps_arg or "").strip()
    if not s or s.lower() in ("all", "25maps", "all25"):
        return list(arknova_rs.all_supported_map_names())
    return [m.strip() for m in s.split(",") if m.strip()]


# ============================================================================
# Canonical Arkos 2.2 Search Presets (Axis A / B / C & Role A0 / A1)
# ============================================================================

V8_EQUAL_GPU_BASE: dict[str, Any] = {
    "kind": "v8",
    "max_seats": 2,
    "v18_housing": True,
    "enc_v20": False,
    "enc_v21": False,
    "collect_history": True,
    "num_worlds": 16,
    "opening_worlds": 24,
    "endgame_worlds": 24,
    "sims_per_world": 240,
    "virtual_loss_batch": 1,
    "virtual_loss_penalty": 1.0,
    "max_considered": 8,
    "opening_max_cands": 16,
    "action_draft_expand_all": True,
    "build_per_bucket": 2,
    "min_cand_prob": 0.005,
    "skip_trivial_frames": True,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "opening_skip_p1_thresh": 0.995,
    "add_gumbel_noise": False,
    "gumbel_scale": 1.0,
    "min_visits_per_phase": 2,
    "race_eps": 0.020,
    "race_t_stop": 2.5,
    "race_min_visits_per_world": 16,
    "c_visit": 25.0,
    "c_scale_me": 1.0,
    "q_rescale_floor": 0.15,
    "opp_pikl_eta": 5.0,
    "use_aq_prior": False,
    "aq_clip": 0.15,
    "endgame_vp_thresh": -18,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "term_mgn_w": 0.15,
    "use_leverage_budget": True,
    "h_roll_turns": 0,
    "h_roll_early_only_turn": 0,
    "h_roll_max_steps": 64,
    "enable_subtree_reuse": True,
    "time_budget_ms": 0,
    "beta_imp": 18.0,
    "se_floor": 0.025,
}

V8_ONLINE_MED_BASE: dict[str, Any] = {
    **V8_EQUAL_GPU_BASE,
    "num_worlds": 8,
    "opening_worlds": 12,
    "endgame_worlds": 12,
    "sims_per_world": 64,
    "virtual_loss_batch": 3,
    "race_min_visits_per_world": 8,
    "time_budget_ms": 1500,
}

V8_ONLINE_HIGH_BASE: dict[str, Any] = {
    **V8_EQUAL_GPU_BASE,
    "num_worlds": 16,
    "opening_worlds": 24,
    "endgame_worlds": 24,
    "sims_per_world": 180,
    "virtual_loss_batch": 4,
    "race_min_visits_per_world": 12,
    "time_budget_ms": 5000,
}

V8_TITAN_BASE: dict[str, Any] = {
    **V8_EQUAL_GPU_BASE,
    "num_worlds": 32,
    "opening_worlds": 40,
    "endgame_worlds": 40,
    "sims_per_world": 400,
    "max_considered": 10,
    "opening_max_cands": 20,
    "race_eps": 0.015,
    "race_t_stop": 2.8,
    "race_min_visits_per_world": 24,
}

V8_PCR_A1_FULL_BASE: dict[str, Any] = {
    **V8_EQUAL_GPU_BASE,
    "num_worlds": 16,
    "opening_worlds": 20,
    "endgame_worlds": 20,
    "sims_per_world": 192,
    "add_gumbel_noise": True,
    "gumbel_scale": 0.50,
    "race_t_stop": 2.5,
}

V8_PCR_A1_FAST_BASE: dict[str, Any] = {
    **V8_PCR_A1_FULL_BASE,
    "num_worlds": 4,
    "opening_worlds": 4,
    "endgame_worlds": 6,
    "sims_per_world": 16,
    "max_considered": 6,
    "opening_max_cands": 8,
    "gumbel_scale": 0.25,
    "race_t_stop": 0.0,
    "use_leverage_budget": False,
}

V8_SMOKE_BASE: dict[str, Any] = {
    **V8_EQUAL_GPU_BASE,
    "num_worlds": 2,
    "opening_worlds": 2,
    "endgame_worlds": 2,
    "sims_per_world": 4,
    "max_considered": 4,
    "opening_max_cands": 6,
    "min_visits_per_phase": 1,
    "race_t_stop": 0.0,
    "use_leverage_budget": False,
}

V8_PRESET_CHOICES = (
    "v8_equal_gpu",
    "v8_online_med",
    "v8_online_high",
    "v8_titan",
    "pcr_a1",
    "pcr_a0",
    "v8_smoke",
    "v43_fast",
    "v43_titan",
    "v7_turbo",
    "v7_turbo_fast",
    "greedy",
)


def build_v8_spec(
    preset: str,
    *,
    enc_v20: bool = False,
    enc_v21: bool = False,
    collect_history: bool = True,
    v18_housing: bool = True,
    h_roll_turns: int | None = None,
    h_roll_early_only_turn: int | None = None,
    build_per_bucket: int | None = None,
    setup_funnel: bool | None = None,
    use_aq_prior: bool | None = None,
    enable_subtree_reuse: bool | None = None,
    time_budget_ms: int | None = None,
    num_worlds: int | None = None,
    sims_per_world: int | None = None,
    virtual_loss_batch: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical spec dict for `GumbelIsMctsRunner` or `MacroPcrRunner`."""
    p = preset.strip().lower()
    if p == "v8_equal_gpu":
        spec = dict(V8_EQUAL_GPU_BASE)
    elif p == "v8_online_med":
        spec = dict(V8_ONLINE_MED_BASE)
    elif p == "v8_online_high":
        spec = dict(V8_ONLINE_HIGH_BASE)
    elif p == "v8_titan":
        spec = dict(V8_TITAN_BASE)
    elif p == "pcr_a1":
        spec = dict(V8_PCR_A1_FULL_BASE)
    elif p == "v8_smoke":
        spec = dict(V8_SMOKE_BASE)
    elif p == "pcr_a0":
        # Stage S1 empirically validated Teacher defaults (200d/400g SPRT on 2.0-5.5B):
        #   - S1-A ON:  build_per_bucket=2, max_cands=6 (+2.31 VP, p=0.0110, dEF=+0.0770, p=0.0172)
        #   - S1-B OFF: v6_setup_funnel=False (-0.20 VP, p=0.8298, Fast -3.14 VP on uncalibrated V^pi0; opt-in via --setup-funnel)
        spec = build_legacy_macro_spec(
            preset="v43_fast",
            enc_v20=enc_v20,
            collect_history=collect_history,
            v18_housing=v18_housing,
            build_per_bucket=2,
            v6_setup_funnel=False,
            v6_setup_stage1_cands=16,
            v6_expand_all_action_draft=True,
            force_expand_all_upgrades=False,
            overrides={"max_cands": 6},
        )
    elif p in ("v43_fast", "v43_titan", "v7_turbo", "v7_turbo_fast", "greedy"):
        spec = build_legacy_macro_spec(
            preset=p,
            enc_v20=enc_v20,
            collect_history=collect_history,
            v18_housing=v18_housing,
        )
    else:
        raise ValueError(f"Unknown preset '{preset}' (choices: {', '.join(V8_PRESET_CHOICES)})")

    spec["enc_v20"] = bool(enc_v20 and not enc_v21)
    if spec.get("kind") in ("v8", "greedy"):
        spec["enc_v21"] = bool(enc_v21)
    spec["v18_housing"] = bool(v18_housing or enc_v20 or enc_v21)
    spec["collect_history"] = bool(collect_history)

    if spec.get("kind") == "v8":
        if h_roll_turns is not None:
            spec["h_roll_turns"] = int(h_roll_turns)
        if h_roll_early_only_turn is not None:
            spec["h_roll_early_only_turn"] = int(h_roll_early_only_turn)
        if build_per_bucket is not None:
            spec["build_per_bucket"] = int(build_per_bucket)
        if use_aq_prior is not None:
            spec["use_aq_prior"] = bool(use_aq_prior)
        if enable_subtree_reuse is not None:
            spec["enable_subtree_reuse"] = bool(enable_subtree_reuse)
        if time_budget_ms is not None:
            spec["time_budget_ms"] = int(time_budget_ms)
        if num_worlds is not None:
            spec["num_worlds"] = int(num_worlds)
        if sims_per_world is not None:
            spec["sims_per_world"] = int(sims_per_world)
        if virtual_loss_batch is not None:
            spec["virtual_loss_batch"] = int(virtual_loss_batch)
    elif spec.get("kind") == "macro":
        if build_per_bucket is not None:
            spec["build_per_bucket"] = int(build_per_bucket)
        if setup_funnel is not None:
            spec["v6_setup_funnel"] = bool(setup_funnel)
        if time_budget_ms is not None:
            spec["time_budget_ms"] = int(time_budget_ms)
        if num_worlds is not None:
            spec["num_worlds"] = int(num_worlds)

    if overrides:
        spec.update(overrides)
    return spec


# ============================================================================
# Duck-Typed Model Adapter (`FastArkNovaPPONet`, `Arkos22ESNet`, & `MockCpuScorer`)
# ============================================================================


class MockCpuScorer:
    """Deterministic pure-CPU scorer supporting v18/v20 AND native enc_v21 3-slab dicts."""

    enc_v20: bool = False
    enc_v21: bool = False
    use_v20_public_history: bool = True
    v18_housing: bool = True
    max_seats: int = 2
    supports_aq: bool = True

    def __init__(
        self,
        *,
        enc_v20: bool = False,
        enc_v21: bool = False,
        emit_aq: bool = False,
    ) -> None:
        self.enc_v21 = bool(enc_v21)
        self.enc_v20 = bool(enc_v20 and not enc_v21)
        self.emit_aq = bool(emit_aq)

    def graph_stats(self) -> dict[str, Any] | None:
        return None

    def eval_batch(
        self, kind: str, batch: dict[str, Any]
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        is_v21 = "fp16_slab" in batch
        if is_v21:
            b = int(batch["batch_size"])
            oslab = batch.get("opt_slab")
            m = int(batch.get("total_options", 0)) if oslab is not None else 0
        else:
            b = int(batch["batch_size"]) if "batch_size" in batch else int(batch["scalars"].shape[0])
            m = (
                int(batch["total_options"])
                if "total_options" in batch
                else (int(batch["option_words"].shape[0]) if "option_words" in batch else 0)
            )
        logits = None
        values = None
        aq = None
        if kind in ("root_policy", "rollout_policy", "policy", "joint_leaf", "policy_value"):
            if m > 0:
                if is_v21:
                    oslab = batch["opt_slab"]
                    oi16 = np.asarray(oslab["i16_slab"], dtype=np.float32)
                    of16 = np.asarray(oslab["fp16"], dtype=np.float32)
                    logits = (0.01 * oi16[:, 0] - 0.005 * oi16[:, 1] + 0.02 * of16[:, 0]).astype(
                        np.float32, copy=False
                    )
                else:
                    ow = np.asarray(batch["option_words"], dtype=np.float32)
                    on = np.asarray(batch["option_numbers"], dtype=np.float32)
                    logits = (0.01 * ow[:, 0] - 0.005 * ow[:, 1] + 0.02 * on[:, 0]).astype(
                        np.float32, copy=False
                    )
            else:
                logits = np.zeros((0,), dtype=np.float32)
        if kind in ("joint_leaf", "rollout_leaf_value", "value", "policy_value"):
            if is_v21:
                fp = np.asarray(batch["fp16_slab"], dtype=np.float32)
                raw = 0.05 * fp[:, : min(4, fp.shape[1])].sum(axis=1)
            else:
                sc = np.asarray(batch["scalars"], dtype=np.float32)
                raw = 0.05 * sc[:, : min(4, sc.shape[1])].sum(axis=1)
            values = np.tanh(raw).astype(np.float32, copy=False)
        if kind == "joint_leaf" and self.emit_aq and m > 0:
            aq = np.zeros((m,), dtype=np.float32)
        return logits, values, aq


class TorchModelAdapter:
    """Unified evaluator for BOTH `Arkos22ESNet` (native `enc_v21` + HIP Graph) and `FastArkNovaPPONet` (+ CudaGraphPolicyRunner)."""

    @staticmethod
    def _create_es_graph_runner(
        model: torch.nn.Module,
        *,
        use_bf16: bool,
        allow_rocm: bool,
    ) -> Any:
        from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

        return Arkos22GraphRunner(
            model,
            use_bf16=use_bf16,
            allow_rocm=allow_rocm,
        )

    @staticmethod
    def _create_ppo_graph_runner(
        model: torch.nn.Module,
        *,
        use_bf16: bool,
        allow_rocm: bool,
        capture_value_graph: bool,
    ) -> Any:
        from python.search.cuda_graph_policy import CudaGraphPolicyRunner

        return CudaGraphPolicyRunner(
            model,
            use_bf16=use_bf16,
            allow_rocm=allow_rocm,
            capture_value_graph=capture_value_graph,
        )

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        *,
        bf16: bool = True,
        mgn_w: float = 0.15,
        use_vsearch: bool | None = None,
        use_cuda_graph: bool = False,
        allow_rocm: bool = False,
        capture_value_graph: bool = False,
        fast_inference: bool = False,
        value_head: str = "search",
    ) -> None:
        self.model = model
        self.device = device
        self.bf16 = bool(bf16 and device.type == "cuda")
        self.mgn_w = float(mgn_w)
        self.use_vsearch = use_vsearch
        self.value_head = str(value_head)
        self.capture_value_graph = bool(capture_value_graph)
        self._is_es_net = hasattr(model, "forward_joint_pqv")
        self.enc_v21 = bool(self._is_es_net or getattr(model, "encoder_version", 18) == 21)
        self.enc_v20 = bool((not self.enc_v21) and getattr(model, "enc_v20", False))
        self.use_v20_public_history = bool(
            self.enc_v21 or getattr(model, "use_v20_public_history", False)
        )
        self.v18_housing = bool(getattr(model, "v18_housing", True) or self.enc_v20 or self.enc_v21)
        self.max_seats = int(getattr(model, "max_seats", 2))
        self._es_graph_runner: Any = None
        self._ppo_graph_runner: Any = None

        if fast_inference and hasattr(model, "enable_fast_inference"):
            model.enable_fast_inference(use_bf16=self.bf16)

        if use_cuda_graph and device.type == "cuda":
            if self._is_es_net:
                self._es_graph_runner = self._create_es_graph_runner(
                    model,
                    use_bf16=self.bf16,
                    allow_rocm=allow_rocm,
                )
            else:
                self._ppo_graph_runner = self._create_ppo_graph_runner(
                    model,
                    use_bf16=self.bf16,
                    allow_rocm=allow_rocm,
                    capture_value_graph=self.capture_value_graph,
                )

    def graph_stats(self) -> dict[str, Any] | None:
        if self._es_graph_runner is not None:
            return dict(self._es_graph_runner.stats())
        if self._ppo_graph_runner is not None:
            return dict(self._ppo_graph_runner.stats())
        return None

    def _to_device_recursive(self, obj: Any) -> Any:
        nb = self.device.type == "cuda"
        if isinstance(obj, np.ndarray):
            return torch.from_numpy(obj).to(self.device, non_blocking=nb)
        if isinstance(obj, dict):
            return {k: self._to_device_recursive(v) for k, v in obj.items()}
        return obj

    def _ensure_packed_for_ppo(
        self, tb: dict[str, Any], pack_len: int | None
    ) -> tuple[dict[str, Any], int | None]:
        """Pack unpacked `MacroPcrRunner` batches on-device so `CudaGraphPolicyRunner` can capture/replay."""
        if "packed_card_ids" not in tb and "sets" in tb and hasattr(self.model, "_unpack_to_packed"):
            p_ids, p_ext, p_kind, p_opt_slots = self.model._unpack_to_packed(tb, pack_len)
            tb["packed_card_ids"] = p_ids
            tb["packed_set_extras"] = p_ext
            tb["packed_slot_kind"] = p_kind
            if p_opt_slots is not None:
                tb["option_packed_slots"] = p_opt_slots
            return tb, int(p_ids.shape[1])
        return tb, pack_len

    def _combine_value(
        self,
        v_win: torch.Tensor,
        v_mgn: torch.Tensor | None,
        score_center: torch.Tensor | None,
    ) -> torch.Tensor:
        # Exact parity with `run_macro_v5.py::blend_leaf_value`:
        # `v_mgn` from `FastArkNovaPPONet` is in raw VP units (`* 20.0`), so subtract
        # raw `score_center` FIRST and divide by `20.0` before `tanh`, clamping `v_win` to `[-1, 1]`.
        vw = v_win.float().view(-1).clamp(-1.0, 1.0)
        if v_mgn is None:
            return vw
        vm = v_mgn.float().view(-1)
        if score_center is not None and score_center.numel() == vw.numel():
            vm = vm - score_center.float().view(-1)
        return (1.0 - self.mgn_w) * vw + self.mgn_w * torch.tanh(vm / 20.0)

    @torch.no_grad()
    def eval_batch(
        self, kind: str, batch: dict[str, Any]
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        sc_raw = batch.get("score_center", None)
        sc = (
            torch.from_numpy(np.asarray(sc_raw, dtype=np.float32)).to(
                self.device, non_blocking=(self.device.type == "cuda")
            )
            if sc_raw is not None
            else None
        )

        # Path 1: Arkos22ESNet (native enc_v21 3-slab + optional Static HIP/CUDA Graph)
        if self._is_es_net:
            if self._es_graph_runner is not None:
                if kind in ("root_policy", "rollout_policy", "policy"):
                    res = self._es_graph_runner.forward_policy_only(batch, device=self.device)
                    return res["logp"].float().contiguous().cpu().numpy().reshape(-1), None, None
                if kind in ("joint_leaf", "policy_value"):
                    res = self._es_graph_runner.forward_joint_pqv(
                        batch, value_head=self.value_head, device=self.device
                    )
                    val = self._combine_value(res["v_win"], res.get("v_mgn"), sc)
                    aq_t = res.get("a_q_win")
                    aq_np = aq_t.float().contiguous().cpu().numpy().reshape(-1) if aq_t is not None else None
                    return (
                        res["logp"].float().contiguous().cpu().numpy().reshape(-1),
                        val.float().contiguous().cpu().numpy().reshape(-1),
                        aq_np,
                    )

            tb = self._to_device_recursive(batch)
            pack_len = int(batch["pack_len"]) if "pack_len" in batch else None
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self.bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                if kind in ("root_policy", "rollout_policy", "policy"):
                    res = self.model.forward_policy_only(tb, pack_len=pack_len)
                    return res["logp"].float().contiguous().cpu().numpy().reshape(-1), None, None
                if kind in ("joint_leaf", "policy_value"):
                    res = self.model.forward_joint_pqv(
                        tb, pack_len=pack_len, value_head=self.value_head
                    )
                    val = self._combine_value(res["v_win"], res.get("v_mgn"), sc)
                    aq_t = res.get("a_q_win")
                    aq_np = aq_t.float().contiguous().cpu().numpy().reshape(-1) if aq_t is not None else None
                    return (
                        res["logp"].float().contiguous().cpu().numpy().reshape(-1),
                        val.float().contiguous().cpu().numpy().reshape(-1),
                        aq_np,
                    )
                if kind in ("rollout_leaf_value", "value"):
                    res = self.model.forward_value_only(
                        tb, pack_len=pack_len, value_head=self.value_head
                    )
                    val = self._combine_value(res["v_win"], res.get("v_mgn"), sc)
                    return None, val.float().contiguous().cpu().numpy().reshape(-1), None
                raise ValueError(f"Unsupported batch kind '{kind}' for Arkos22ESNet")

        # Path 2: Legacy / Production FastArkNovaPPONet (CB-3 PolicyOnly vs JointLeaf vs ValueOnly)
        tb = self._to_device_recursive(batch)
        pack_len = int(batch["pack_len"]) if "pack_len" in batch else None
        if self._ppo_graph_runner is not None:
            tb, pack_len = self._ensure_packed_for_ppo(tb, pack_len)
            has_opts = ("owner" in tb) and (int(tb["owner"].numel()) > 0)
            if kind in ("root_policy", "rollout_policy", "policy"):
                if not has_opts:
                    return np.zeros((0,), dtype=np.float32), None, None
                logits = self._ppo_graph_runner.forward_policy_only(tb, pack_len=pack_len)
                return logits.float().contiguous().cpu().numpy().reshape(-1), None, None
            if kind in ("joint_leaf", "policy_value"):
                if has_opts:
                    logits_t = self._ppo_graph_runner.forward_policy_only(tb, pack_len=pack_len)
                    logits_np = logits_t.float().contiguous().cpu().numpy().reshape(-1)
                else:
                    logits_np = np.zeros((0,), dtype=np.float32)
                vw, vm, _aux_inc, _aux_bin = self._ppo_graph_runner.forward_value_with_aux(
                    tb,
                    pack_len=pack_len,
                    obs_only=False,
                    return_inc_aux=False,
                    return_aux_binary=False,
                    clone_outputs=True,
                    use_vsearch=self.use_vsearch,
                )
                val = self._combine_value(vw, vm, sc)
                return (
                    logits_np,
                    val.float().contiguous().cpu().numpy().reshape(-1),
                    None,
                )
            if kind in ("rollout_leaf_value", "value"):
                vw, vm, _aux_inc, _aux_bin = self._ppo_graph_runner.forward_value_with_aux(
                    tb,
                    pack_len=pack_len,
                    obs_only=False,
                    return_inc_aux=False,
                    return_aux_binary=False,
                    clone_outputs=True,
                    use_vsearch=self.use_vsearch,
                )
                val = self._combine_value(vw, vm, sc)
                return None, val.float().contiguous().cpu().numpy().reshape(-1), None
            raise ValueError(f"Unsupported batch kind '{kind}'")

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.bf16
            else contextlib.nullcontext()
        )
        with amp_ctx:
            if kind in ("root_policy", "rollout_policy", "policy"):
                logits, _, _ = self.model.forward_act(tb, pack_len=pack_len, need_value=False)
                return logits.float().contiguous().cpu().numpy().reshape(-1), None, None
            if kind in ("joint_leaf", "policy_value"):
                logits, vw, vm = self.model.forward_act(
                    tb, pack_len=pack_len, need_value=True, use_vsearch=self.use_vsearch
                )
                val = self._combine_value(vw, vm, sc)
                return (
                    logits.float().contiguous().cpu().numpy().reshape(-1),
                    val.float().contiguous().cpu().numpy().reshape(-1),
                    None,
                )
            if kind in ("rollout_leaf_value", "value"):
                vw, vm = self.model.forward_value(
                    tb, pack_len=pack_len, obs_only=False, use_vsearch=self.use_vsearch
                )
                val = self._combine_value(vw, vm, sc)
                return None, val.float().contiguous().cpu().numpy().reshape(-1), None
            raise ValueError(f"Unsupported batch kind '{kind}'")


def load_adapter(
    ckpt: str | None,
    device: torch.device,
    *,
    mock_cpu: bool = False,
    arch: str = "auto",
    enc_v20_override: bool | None = None,
    enc_v21_override: bool | None = None,
    bf16: bool = True,
    mgn_w: float = 0.15,
    use_vsearch: bool | None = None,
    use_cuda_graph: bool = False,
    allow_rocm: bool = False,
    capture_value_graph: bool = False,
    fast_inference: bool = False,
) -> MockCpuScorer | TorchModelAdapter:
    if mock_cpu:
        return MockCpuScorer(
            enc_v20=bool(enc_v20_override),
            enc_v21=bool(enc_v21_override),
        )
    if arch == "arkos22_init":
        from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet

        torch.manual_seed(20261225)
        model = Arkos22ESNet(Arkos22Config()).to(device)
        model.eval()
        return TorchModelAdapter(
            model,
            device,
            bf16=bf16,
            mgn_w=mgn_w,
            use_cuda_graph=use_cuda_graph,
            allow_rocm=allow_rocm,
            fast_inference=fast_inference,
        )
    if not ckpt:
        return MockCpuScorer(
            enc_v20=bool(enc_v20_override),
            enc_v21=bool(enc_v21_override),
        )
    raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and (raw.get("arch") == "arkos22_es" or "arkos22_cfg" in raw):
        from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet

        cfg_d = raw.get("arkos22_cfg") or raw.get("model_cfg") or {}
        cfg = Arkos22Config(**cfg_d) if isinstance(cfg_d, dict) else cfg_d
        model = Arkos22ESNet(cfg).to(device)
        sd = raw.get("ema_model") or raw.get("model") or raw
        model.load_state_dict(sd, strict=True)
        model.eval()
        return TorchModelAdapter(
            model,
            device,
            bf16=bf16,
            mgn_w=mgn_w,
            use_cuda_graph=use_cuda_graph,
            allow_rocm=allow_rocm,
            fast_inference=fast_inference,
        )
    model, _meta = load_ppo_checkpoint(ckpt, device=device)
    model.eval()
    return TorchModelAdapter(
        model,
        device,
        bf16=bf16,
        mgn_w=mgn_w,
        use_vsearch=use_vsearch,
        use_cuda_graph=use_cuda_graph,
        allow_rocm=allow_rocm,
        capture_value_graph=capture_value_graph,
        fast_inference=fast_inference,
    )


# ============================================================================
# Full Honest Statistical Summary (AGENTS.md Section 4.2)
# ============================================================================


def _block_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact paired statistics for a subset of games (All / Fast / NonFast)."""
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)

    seat0_wr: list[float] = []
    seat1_wr: list[float] = []
    seat0_vp: list[float] = []
    seat1_vp: list[float] = []
    deal_wr: list[float] = []
    deal_vp: list[float] = []
    truncated = 0

    for _seed, glist in sorted(by_seed.items()):
        wrs: list[float] = []
        vps: list[float] = []
        for g in glist:
            if g.get("truncated", False):
                truncated += 1
            sa = int(g["seat_a"])
            sb = 1 - sa
            scores = g["scores"]
            vp_diff = float(scores[sa] - scores[sb])
            out = g.get("outcomes")
            if out is not None:
                wr = 0.5 * (float(out[sa]) + 1.0)
            else:
                wr = 1.0 if vp_diff > 0 else (0.0 if vp_diff < 0 else 0.5)
            wrs.append(wr)
            vps.append(vp_diff)
            if sa == 0:
                seat0_wr.append(wr)
                seat0_vp.append(vp_diff)
            else:
                seat1_wr.append(wr)
                seat1_vp.append(vp_diff)
        deal_wr.append(float(np.mean(wrs)))
        deal_vp.append(float(np.mean(vps)))

    n_deals = len(deal_vp)
    n_games = len(rows)
    mean_wr = float(np.mean(deal_wr)) if n_deals else 0.5
    mean_vp = float(np.mean(deal_vp)) if n_deals else 0.0
    if n_deals >= 2:
        sd_wr = float(np.std(deal_wr, ddof=1))
        se_wr = sd_wr / math.sqrt(n_deals)
        t_wr = (mean_wr - 0.5) / se_wr if se_wr > 1e-12 else 0.0
        p_wr = _student_t_two_sided_p(t_wr, n_deals - 1)
        sd_vp = float(np.std(deal_vp, ddof=1))
        se_vp = sd_vp / math.sqrt(n_deals)
        t_vp = mean_vp / se_vp if se_vp > 1e-12 else 0.0
        p_vp = _student_t_two_sided_p(t_vp, n_deals - 1)
    else:
        t_wr, p_wr, t_vp, p_vp = 0.0, 1.0, 0.0, 1.0

    pwr = compute_paired_power_stats(deal_vp)
    power_warnings: list[str] = []
    if pwr["power_at_1vp"] is not None and pwr["power_at_1vp"] < 0.80:
        power_warnings.append(
            f"UNDERPOWERED_AT_1VP: power_at_1vp={pwr['power_at_1vp']:.3f} < 0.80 "
            f"(mde_80pct_vp={pwr['mde_80pct_vp']}, need ~{pwr['deals_needed_80pct_1vp']} paired deals)"
        )
    if truncated > 0:
        power_warnings.append(f"TRUNCATED_GAMES: {truncated}/{n_games}")

    return {
        "games": n_games,
        "paired_deals": n_deals,
        "truncated": truncated,
        "wr_pct": round(100.0 * mean_wr, 2),
        "mean_vp": round(mean_vp, 3),
        "t_wr": round(t_wr, 3),
        "p_wr": round(p_wr, 5),
        "t_vp": round(t_vp, 3),
        "p_vp": round(p_vp, 5),
        "seat0_wr_pct": round(100.0 * float(np.mean(seat0_wr)), 2) if seat0_wr else None,
        "seat1_wr_pct": round(100.0 * float(np.mean(seat1_wr)), 2) if seat1_wr else None,
        "seat0_vp": round(float(np.mean(seat0_vp)), 3) if seat0_vp else None,
        "seat1_vp": round(float(np.mean(seat1_vp)), 3) if seat1_vp else None,
        **pwr,
        "power_warnings": power_warnings,
    }


def summarize_h2h_results(
    results: list[dict[str, Any]],
    telemetry: dict[str, Any],
    *,
    gpu_time_s: tuple[float, float],
    wall_time_s: float,
    sprt_cfg: dict[str, Any] | None = None,
    graph_stats_a: dict[str, Any] | None = None,
    graph_stats_b: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build full disclosure JSON report covering All/Fast/NonFast + compute parity + SPRT."""
    fast_rows = [r for r in results if str(r.get("map_name", "")).lower() in FAST_RUSH_MAPS]
    nonfast_rows = [r for r in results if str(r.get("map_name", "")).lower() not in FAST_RUSH_MAPS]

    all_blk = _block_stats(results)
    fast_blk = _block_stats(fast_rows) if fast_rows else None
    nonfast_blk = _block_stats(nonfast_rows) if nonfast_rows else None

    sa = telemetry.get("side_a", {})
    sb = telemetry.get("side_b", {})

    def _side_nn_states(st: dict[str, Any]) -> int:
        v8_tot = (
            int(st.get("root_pol_states", 0))
            + int(st.get("joint_leaf_states", 0))
            + int(st.get("rollout_pol_states", 0))
            + int(st.get("rollout_val_states", 0))
        )
        if v8_tot > 0:
            return v8_tot
        # Fallback for MacroPcrRunner (`MacroSideTelemetry` keys): root + rollout steps + non-terminal leaves
        return (
            int(st.get("decisions", 0))
            + int(st.get("rollout_steps", 0))
            + max(0, int(st.get("total_leaves", 0)) - int(st.get("terminal_leaves", 0)))
        )

    nn_a = _side_nn_states(sa)
    nn_b = _side_nn_states(sb)
    gt_a, gt_b = float(gpu_time_s[0]), float(gpu_time_s[1])
    gpu_ratio = (gt_a / gt_b) if gt_b > 1e-9 else None
    nn_ratio = (nn_a / nn_b) if nn_b > 0 else None

    sprt_out = None
    if sprt_cfg is not None:
        by_seed: dict[int, list[float]] = {}
        for g in results:
            sa_i = int(g["seat_a"])
            by_seed.setdefault(int(g["seed"]), []).append(
                float(g["scores"][sa_i] - g["scores"][1 - sa_i])
            )
        deal_vps = [float(np.mean(v)) for _s, v in sorted(by_seed.items())]
        sprt_out = compute_paired_vp_sprt(
            deal_vps,
            vp0=float(sprt_cfg.get("vp0", 0.0)),
            vp1=float(sprt_cfg.get("vp1", 1.5)),
            alpha=float(sprt_cfg.get("alpha", 0.05)),
            beta=float(sprt_cfg.get("beta", 0.05)),
            min_deals=int(sprt_cfg.get("min_deals", 200)),
        )

    return {
        "all": all_blk,
        "fast": fast_blk,
        "nonfast": nonfast_blk,
        "sprt": sprt_out,
        "telemetry": telemetry,
        "compute_parity": {
            "wall_time_s": round(wall_time_s, 3),
            "gpu_time_s_a": round(gt_a, 4),
            "gpu_time_s_b": round(gt_b, 4),
            "gpu_time_ratio_a_over_b": round(gpu_ratio, 4) if gpu_ratio is not None else None,
            "total_nn_states_a": nn_a,
            "total_nn_states_b": nn_b,
            "nn_state_ratio_a_over_b": round(nn_ratio, 4) if nn_ratio is not None else None,
            "graph_stats_a": graph_stats_a,
            "graph_stats_b": graph_stats_b,
        },
    }


# ============================================================================
# Main Runner Loop (`GumbelIsMctsRunner` & `MacroPcrRunner`)
# ============================================================================


def _rotate_list(seq: list[str] | None, offset: int) -> list[str] | None:
    if not seq:
        return seq
    k = int(offset) % len(seq)
    return list(seq[k:]) + list(seq[:k])


def _split_games_by_deal(
    games: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    """Split `games` cleanly into 2 balanced halves preserving deal pairing & unique-seed order."""
    unique_seeds: list[int] = []
    seen: set[int] = set()
    for sd, _seat in games:
        s_i = int(sd)
        if s_i not in seen:
            seen.add(s_i)
            unique_seeds.append(s_i)
    split_deals = len(unique_seeds) // 2
    first_set = set(unique_seeds[:split_deals])
    games_0 = [g for g in games if int(g[0]) in first_set]
    games_1 = [g for g in games if int(g[0]) not in first_set]
    return games_0, games_1, split_deals


def run_match_chunk(
    games: list[tuple[int, int]],
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    adapter_a: MockCpuScorer | TorchModelAdapter,
    adapter_b: MockCpuScorer | TorchModelAdapter,
    *,
    det_base_seed: int = 20261225,
    num_threads: int = 8,
    max_batch_size: int = 2048,
    map_pool: list[str] | None = None,
    use_macro_pcr_runner: bool = False,
    record_unified: bool = False,
    unified_seat_mask: int = 3,
    unified_max_samples: int = 65536,
    pcr_enabled: bool = False,
    pcr_p_full_opening: float = 1.0,
    pcr_p_full_mid: float = 0.30,
    pcr_fast_spec: dict[str, Any] | None = None,
    merge_same_model: bool = False,
    pipeline_runners: int = 1,
    export_unified_batches: list[dict[str, Any]] | None = None,
    shard_writer: UnifiedShardWriter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[float, float]]:
    """Run one chunk of games on `GumbelIsMctsRunner` or `MacroPcrRunner` (with optional 2-runner overlap)."""
    runner_cls = arknova_rs.MacroPcrRunner if use_macro_pcr_runner else arknova_rs.GumbelIsMctsRunner

    def _make_runner(sub_games: list[tuple[int, int]], sub_maps: list[str] | None) -> Any:
        r = runner_cls(
            sub_games,
            spec_a,
            spec_b,
            det_base_seed=det_base_seed,
            num_threads=num_threads,
            max_batch_size=max_batch_size,
            use_py_rng=False,
            map_pool=sub_maps,
            record_unified=record_unified,
            unified_seat_mask=unified_seat_mask,
            unified_max_samples=unified_max_samples,
            pcr_enabled=pcr_enabled,
            pcr_p_full_opening=pcr_p_full_opening,
            pcr_p_full_mid=pcr_p_full_mid,
            pcr_fast_spec=pcr_fast_spec,
        )
        if merge_same_model:
            r.set_merge_same_model(True)
        return r

    gpu_t = [0.0, 0.0]
    adapters = (adapter_a, adapter_b)
    has_sinks = record_unified and (shard_writer is not None or export_unified_batches is not None)

    def _drain_into_sinks(r_obj: Any, limit: int | None) -> None:
        ub = r_obj.drain_unified_batch(limit)
        if int(ub["batch_size"]) <= 0:
            return
        if shard_writer is not None:
            shard_writer.append(ub, normalize=True)
        if export_unified_batches is not None:
            export_unified_batches.append(ub)

    def _eval_and_time(
        mid: int, kind: str, batch: dict[str, Any], sa_cnt: int, sb_cnt: int
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        t0 = time.perf_counter()
        logits, values, aq = adapters[mid].eval_batch(kind, batch)
        if isinstance(adapters[mid], TorchModelAdapter) and adapters[mid].device.type == "cuda":
            torch.cuda.synchronize(adapters[mid].device)
        dt = time.perf_counter() - t0
        tot_cnt = sa_cnt + sb_cnt
        if tot_cnt > 0:
            gpu_t[0] += dt * (sa_cnt / tot_cnt)
            gpu_t[1] += dt * (sb_cnt / tot_cnt)
        else:
            gpu_t[mid] += dt
        return logits, values, aq

    def _submit(
        r_obj: Any,
        logits: np.ndarray | None,
        values: np.ndarray | None,
        aq: np.ndarray | None,
    ) -> None:
        if use_macro_pcr_runner:
            r_obj.submit_evals(logits=logits, values=values)
        else:
            r_obj.submit_evals(logits=logits, values=values, aq=aq)

    games_0, games_1, split_deals = _split_games_by_deal(games)
    use_dual_pipeline = (int(pipeline_runners) >= 2) and bool(games_0) and bool(games_1)

    if not use_dual_pipeline:
        runner = _make_runner(games, map_pool)
        while not runner.is_done():
            nxt = runner.next_batch()
            if nxt is None:
                break
            mid, kind, batch = nxt
            sa_cnt, sb_cnt = runner.last_batch_side_counts()
            logits, values, aq = _eval_and_time(mid, kind, batch, sa_cnt, sb_cnt)
            _submit(runner, logits, values, aq)
            if has_sinks and runner.unified_sample_count() >= 4096:
                _drain_into_sinks(runner, 4096)

        if has_sinks:
            while runner.unified_sample_count() > 0:
                _drain_into_sinks(runner, 4096)

        return runner.results(), runner.telemetry(), (gpu_t[0], gpu_t[1])

    # Dual-runner CPU/GPU overlap: worker thread advances inactive runner (`submit_evals` + `next_batch`)
    # while main thread runs GPU `eval_batch` on the active runner; all shard sinks stay main-thread-only.
    runners = [
        _make_runner(games_0, map_pool),
        _make_runner(games_1, _rotate_list(map_pool, split_deals)),
    ]

    def _next_with_counts(r_obj: Any) -> tuple[Any, int, int]:
        nxt = r_obj.next_batch()
        if nxt is None:
            return None, 0, 0
        sa_c, sb_c = r_obj.last_batch_side_counts()
        return nxt, int(sa_c), int(sb_c)

    def _submit_and_next(
        r_obj: Any,
        logits: np.ndarray | None,
        values: np.ndarray | None,
        aq: np.ndarray | None,
    ) -> tuple[Any, int, int]:
        _submit(r_obj, logits, values, aq)
        if r_obj.is_done():
            return None, 0, 0
        return _next_with_counts(r_obj)

    done = [False, False]
    pending: list[Any] = [None, None]
    with ThreadPoolExecutor(max_workers=1) as pool:
        first_0 = _next_with_counts(runners[0])
        if first_0[0] is None:
            done[0] = True
        else:
            pending[0] = first_0
        pending[1] = pool.submit(_next_with_counts, runners[1])

        cur = 0
        while not (done[0] and done[1]):
            if done[cur]:
                cur = 1 - cur
                continue
            item = pending[cur]
            pending[cur] = None
            if hasattr(item, "result"):
                nxt, sa_cnt, sb_cnt = item.result()
            else:
                nxt, sa_cnt, sb_cnt = item
            if nxt is None:
                done[cur] = True
                cur = 1 - cur
                continue
            mid, kind, batch = nxt
            logits, values, aq = _eval_and_time(mid, kind, batch, sa_cnt, sb_cnt)
            # Drain on main thread strictly while `runners[cur]` is idle (not in worker thread).
            if has_sinks and runners[cur].unified_sample_count() >= 4096:
                _drain_into_sinks(runners[cur], 4096)
            pending[cur] = pool.submit(_submit_and_next, runners[cur], logits, values, aq)
            cur = 1 - cur

    if has_sinks:
        for r_obj in runners:
            while r_obj.unified_sample_count() > 0:
                _drain_into_sinks(r_obj, 4096)

    merged_results = list(runners[0].results()) + list(runners[1].results())
    t0_d = runners[0].telemetry()
    t1_d = runners[1].telemetry()
    merged_tel: dict[str, Any] = {"side_a": {}, "side_b": {}}
    _merge_side_tel(merged_tel["side_a"], t0_d.get("side_a", {}))
    _merge_side_tel(merged_tel["side_a"], t1_d.get("side_a", {}))
    _merge_side_tel(merged_tel["side_b"], t0_d.get("side_b", {}))
    _merge_side_tel(merged_tel["side_b"], t1_d.get("side_b", {}))
    return merged_results, merged_tel, (gpu_t[0], gpu_t[1])


def _merge_side_tel(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arkos 2.2 Search Evaluation & PCR Collector")
    ap.add_argument("--mode", type=str, default="h2h", choices=("h2h", "collect-pcr"))
    ap.add_argument("--preset", type=str, default="", help="Alias for --preset-a (and --preset-b in collect-pcr)")
    ap.add_argument("--preset-a", type=str, default="v8_equal_gpu", choices=V8_PRESET_CHOICES)
    ap.add_argument("--preset-b", type=str, default="v43_fast", choices=V8_PRESET_CHOICES)
    ap.add_argument("--ckpt", type=str, default="", help="Alias for --ckpt-a (used in collect-pcr / mirror)")
    ap.add_argument("--ckpt-a", type=str, default="")
    ap.add_argument("--ckpt-b", type=str, default="")
    ap.add_argument("--arch", type=str, default="auto", choices=("auto", "arkos22_init"))
    ap.add_argument("--mock-cpu", action="store_true", help="Deterministic pure-CPU mock scorer")
    ap.add_argument("--device", type=str, default="", choices=("", "cpu", "cuda"))
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--seed-base", type=int, default=20265000)
    ap.add_argument("--deals", type=int, default=25, help="Number of paired deals (2*deals games)")
    ap.add_argument("--games", type=int, default=0, help="Total games (overrides --deals = max(1, games // 2))")
    ap.add_argument("--chunk-deals", type=int, default=25)
    ap.add_argument("--det-seed", type=int, default=20261225)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-batch", "--max-batch-size", dest="max_batch", type=int, default=2048)
    ap.add_argument("--maps", type=str, default="", help="Comma-separated map pool or '25maps'")
    ap.add_argument("--h-roll", type=int, default=None, choices=(0, 2, 4))
    ap.add_argument("--h-roll-early-only-turn", type=int, default=None)
    ap.add_argument("--build-per-bucket", type=int, default=None)
    ap.add_argument("--setup-funnel", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--use-aq-prior", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--subtree-reuse", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--time-budget-ms", type=int, default=None)
    ap.add_argument("--worlds", type=int, default=None)
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--vl-batch", type=int, default=None)
    ap.add_argument("--pcr", action="store_true", help="Enable Asymmetric PCR + UnifiedSearchSample drain")
    ap.add_argument("--pcr-p-full-opening", type=float, default=1.0)
    ap.add_argument("--pcr-p-full-mid", type=float, default=0.30)
    ap.add_argument("--out-shards", type=str, default="", help="Directory for exit_shards.py mmap shards")
    ap.add_argument("--shard-format", type=str, default="mmap", choices=("mmap", "compressed"))
    ap.add_argument("--max-samples-per-shard", type=int, default=250_000)
    ap.add_argument("--generation", type=int, default=0)
    ap.add_argument("--export-unified-npz", type=str, default="")
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--allow-rocm", action="store_true")
    ap.add_argument("--capture-value-graph", action="store_true")
    ap.add_argument("--pipeline-runners", type=int, default=1)
    ap.add_argument("--merge-same-model", action="store_true")
    ap.add_argument("--fast-inference", action="store_true")
    ap.add_argument("--no-gpu-lock", action="store_true")
    ap.add_argument("--sprt", action="store_true")
    ap.add_argument("--sprt-vp0", type=float, default=0.0)
    ap.add_argument("--sprt-vp1", type=float, default=1.5)
    ap.add_argument("--sprt-min-deals", type=int, default=200)
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument(
        "--confirm-holdout-oneshot",
        action="store_true",
        help="Explicit one-shot confirmation required to touch Sacred Holdout seeds",
    )
    args = ap.parse_args(argv)

    preset_a = args.preset if args.preset else args.preset_a
    preset_b = preset_a if (args.mode == "collect-pcr" or (args.preset and args.preset_b == "v43_fast")) else args.preset_b
    ckpt_a = args.ckpt if args.ckpt else args.ckpt_a
    ckpt_b = args.ckpt_b if args.ckpt_b else ckpt_a
    n_deals = max(1, int(args.games) // 2) if int(args.games) > 0 else int(args.deals)
    pcr_on = bool(args.pcr or args.mode == "collect-pcr")

    assert_non_holdout_seeds(
        args.seed_base,
        n_deals,
        confirm_holdout_oneshot=args.confirm_holdout_oneshot,
    )

    if args.mock_cpu:
        dev_str = "cpu"
    elif args.device:
        dev_str = args.device
    else:
        dev_str = "cuda" if (args.mode == "collect-pcr" and torch.cuda.is_available()) else "cpu"
    device = torch.device(dev_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")

    enc_v21_mock = bool(args.mock_cpu and args.arch == "arkos22_init")
    adapter_a = load_adapter(
        ckpt_a,
        device,
        mock_cpu=args.mock_cpu,
        arch=args.arch,
        enc_v20_override=bool(args.mock_cpu and not enc_v21_mock and pcr_on),
        enc_v21_override=enc_v21_mock,
        bf16=not args.no_bf16,
        use_cuda_graph=args.cuda_graph,
        allow_rocm=args.allow_rocm,
        capture_value_graph=args.capture_value_graph,
        fast_inference=args.fast_inference,
    )
    same_ckpt = (
        args.merge_same_model
        or args.mode == "collect-pcr"
        or (args.mock_cpu and not ckpt_a and not args.ckpt_b)
        or (args.arch == "arkos22_init" and not args.ckpt_b)
        or (bool(ckpt_a) and ckpt_a == ckpt_b)
    )
    adapter_b = (
        adapter_a
        if same_ckpt
        else load_adapter(
            ckpt_b,
            device,
            mock_cpu=args.mock_cpu,
            arch=args.arch,
            bf16=not args.no_bf16,
            use_cuda_graph=args.cuda_graph,
            allow_rocm=args.allow_rocm,
            capture_value_graph=args.capture_value_graph,
            fast_inference=args.fast_inference,
        )
    )

    spec_a = build_v8_spec(
        preset_a,
        enc_v20=adapter_a.enc_v20,
        enc_v21=adapter_a.enc_v21,
        collect_history=adapter_a.use_v20_public_history,
        v18_housing=adapter_a.v18_housing,
        h_roll_turns=args.h_roll,
        h_roll_early_only_turn=args.h_roll_early_only_turn,
        build_per_bucket=args.build_per_bucket,
        setup_funnel=args.setup_funnel,
        use_aq_prior=args.use_aq_prior,
        enable_subtree_reuse=args.subtree_reuse,
        time_budget_ms=args.time_budget_ms,
        num_worlds=args.worlds,
        sims_per_world=args.sims,
        virtual_loss_batch=args.vl_batch,
    )
    spec_b = build_v8_spec(
        preset_b,
        enc_v20=adapter_b.enc_v20,
        enc_v21=adapter_b.enc_v21,
        collect_history=adapter_b.use_v20_public_history,
        v18_housing=adapter_b.v18_housing,
        h_roll_turns=args.h_roll if args.mode == "collect-pcr" else None,
        build_per_bucket=args.build_per_bucket if args.mode == "collect-pcr" else None,
        setup_funnel=args.setup_funnel if args.mode == "collect-pcr" else None,
        num_worlds=args.worlds if args.mode == "collect-pcr" else None,
        sims_per_world=args.sims if args.mode == "collect-pcr" else None,
    )

    use_macro_pcr_runner = spec_a.get("kind") != "v8" and spec_b.get("kind") != "v8"
    pcr_fast_spec = None
    if pcr_on:
        if use_macro_pcr_runner:
            pcr_fast_spec = build_v8_spec(
                "v7_turbo",
                enc_v20=adapter_a.enc_v20,
                collect_history=adapter_a.use_v20_public_history,
                v18_housing=adapter_a.v18_housing,
            )
        else:
            pcr_fast_spec = {
                **V8_PCR_A1_FAST_BASE,
                "enc_v20": adapter_a.enc_v20,
                "enc_v21": adapter_a.enc_v21,
                "collect_history": adapter_a.use_v20_public_history,
                "v18_housing": adapter_a.v18_housing,
            }

    map_pool = parse_map_pool_str(args.maps)
    shard_writer: UnifiedShardWriter | None = None
    if args.out_shards:
        enc_mode = "v21" if adapter_a.enc_v21 else "v20"
        shard_writer = UnifiedShardWriter(
            args.out_shards,
            encoder_mode=enc_mode,
            shard_format=args.shard_format,
            max_samples_per_shard=args.max_samples_per_shard,
            generation=args.generation,
        )

    gpu_lock_ctx: Any = contextlib.nullcontext()
    if device.type == "cuda" and not args.no_gpu_lock:
        from python.gpu_lock import gpu_heavy_lock

        gpu_lock_ctx = gpu_heavy_lock(f"run_v8_search:{args.mode}:{preset_a}_vs_{preset_b}")

    all_results: list[dict[str, Any]] = []
    agg_tel: dict[str, Any] = {"side_a": {}, "side_b": {}}
    tot_gpu = [0.0, 0.0]
    unified_batches: list[dict[str, Any]] | None = [] if args.export_unified_npz else None
    t_wall0 = time.perf_counter()

    with gpu_lock_ctx:
        done_deals = 0
        while done_deals < n_deals:
            cur_n = min(args.chunk_deals, n_deals - done_deals)
            games: list[tuple[int, int]] = []
            for di in range(done_deals, done_deals + cur_n):
                sd = args.seed_base + di
                games.append((sd, 0))
                games.append((sd, 1))
            res, tel, gt = run_match_chunk(
                games,
                spec_a,
                spec_b,
                adapter_a,
                adapter_b,
                det_base_seed=args.det_seed,
                num_threads=args.threads,
                max_batch_size=args.max_batch,
                map_pool=map_pool,
                use_macro_pcr_runner=use_macro_pcr_runner,
                record_unified=bool(pcr_on or args.out_shards or args.export_unified_npz),
                pcr_enabled=pcr_on,
                pcr_p_full_opening=args.pcr_p_full_opening,
                pcr_p_full_mid=args.pcr_p_full_mid,
                pcr_fast_spec=pcr_fast_spec,
                merge_same_model=same_ckpt,
                pipeline_runners=args.pipeline_runners,
                export_unified_batches=unified_batches,
                shard_writer=shard_writer,
            )
            all_results.extend(res)
            _merge_side_tel(agg_tel["side_a"], tel.get("side_a", {}))
            _merge_side_tel(agg_tel["side_b"], tel.get("side_b", {}))
            tot_gpu[0] += gt[0]
            tot_gpu[1] += gt[1]
            done_deals += cur_n
            if args.mode == "collect-pcr":
                dt_now = max(1e-6, time.perf_counter() - t_wall0)
                g_done = len(all_results)
                g_hr = (float(g_done) / dt_now) * 3600.0
                n_fail_c = sum(1 for r in all_results if not r.get("finished", True))
                n_trunc_c = sum(1 for r in all_results if bool(r.get("truncated", False)))
                g_st = adapter_a.graph_stats() or {}
                cg_fb_c = int(g_st.get("eager_fallbacks", g_st.get("fallbacks", 0)) or 0)
                sh_cnt = len(getattr(shard_writer, "written_shards", ())) if shard_writer is not None else 0
                sm_cnt = int(getattr(shard_writer, "_buf_samples", 0)) if shard_writer is not None else 0
                try:
                    _rss_p = Path("/proc/self/statm").read_text().split()
                    rss_gib = (int(_rss_p[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0**3) if len(_rss_p) >= 2 else 0.0
                except Exception:
                    rss_gib = 0.0
                eta_min = ((float(2 * n_deals - g_done) / max(1e-6, g_hr)) * 60.0) if g_done < 2 * n_deals else 0.0
                print(
                    f"[COLLECT-PCR] deals={done_deals}/{n_deals} games={g_done}/{2*n_deals} "
                    f"buf_samples={sm_cnt:,} flushed_shards={sh_cnt} rate={g_hr:.1f}g/hr ETA={eta_min:.1f}m "
                    f"fail={n_fail_c} trunc={n_trunc_c} cg_fb={cg_fb_c} RSS={rss_gib:.2f}GiB ({dt_now:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

            if args.sprt:
                by_s: dict[int, list[float]] = {}
                for g in all_results:
                    sa_i = int(g["seat_a"])
                    by_s.setdefault(int(g["seed"]), []).append(
                        float(g["scores"][sa_i] - g["scores"][1 - sa_i])
                    )
                dvps = [float(np.mean(v)) for _s, v in sorted(by_s.items())]
                sp = compute_paired_vp_sprt(
                    dvps,
                    vp0=args.sprt_vp0,
                    vp1=args.sprt_vp1,
                    min_deals=args.sprt_min_deals,
                )
                if sp.get("decision") in ("accept_h1", "accept_h0"):
                    break

    written_shards = [str(p) for p in shard_writer.close()] if shard_writer is not None else []
    wall_s = time.perf_counter() - t_wall0
    sprt_cfg = (
        {
            "vp0": args.sprt_vp0,
            "vp1": args.sprt_vp1,
            "min_deals": args.sprt_min_deals,
        }
        if args.sprt
        else None
    )
    summary = summarize_h2h_results(
        all_results,
        agg_tel,
        gpu_time_s=(tot_gpu[0], tot_gpu[1]),
        wall_time_s=wall_s,
        sprt_cfg=sprt_cfg,
        graph_stats_a=adapter_a.graph_stats(),
        graph_stats_b=adapter_b.graph_stats() if adapter_b is not adapter_a else None,
    )
    summary["config"] = {
        "mode": args.mode,
        "preset_a": preset_a,
        "preset_b": preset_b,
        "spec_a": spec_a,
        "spec_b": spec_b,
        "seed_base": args.seed_base,
        "deals_requested": n_deals,
        "mock_cpu": args.mock_cpu,
        "arch": args.arch,
        "device": str(device),
        "pcr": pcr_on,
        "cuda_graph": bool(args.cuda_graph),
        "allow_rocm": bool(args.allow_rocm),
        "capture_value_graph": bool(args.capture_value_graph),
        "pipeline_runners": int(args.pipeline_runners),
        "written_shards": written_shards,
    }

    if args.export_unified_npz and unified_batches:
        out_p = Path(args.export_unified_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if len(unified_batches) == 1:
            np.savez_compressed(
                out_p,
                **{k: v for k, v in unified_batches[0].items() if isinstance(v, np.ndarray)},
            )
        else:
            packed = {}
            for bi, ub in enumerate(unified_batches):
                for k, v in ub.items():
                    if isinstance(v, np.ndarray):
                        packed[f"b{bi}_{k}"] = v
            np.savez_compressed(out_p, **packed)
        summary["unified_batches_exported"] = len(unified_batches)

    if args.out_json:
        oj = Path(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
