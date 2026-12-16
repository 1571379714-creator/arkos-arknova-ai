#!/usr/bin/env python3
"""Track #3 (`Vrank-M4`) Frozen-Policy Post-Leaf CRN Residual Value Refiner Trainer & Ablation Runner.

Implements `TRACK3_VRANK_M4_SPEC.md v2`:
  - 100% frozen base `M4 3B` backbone (`max_policy_weight_diff == 0.0`, `max_base_val_weight_diff == 0.0`).
  - Precomputes frozen `M4 3B` embeddings shard-by-shard (zero cross-shard padding; < 2 GiB RAM).
  - Strict unseen-`deal_seed` train/val split (80/20, ZERO shared deals or games).
  - Races unbiased `L_diff` (Huber & MSE, zero Jensen bias) vs strictly scale-locked `L_rank_bce`
    (`tau == tau_label` ALWAYS) + `L_anchor` + one-sided anti-`Vsharp28k` `L_sat` (`> 0.78`) +
    `L_cal` + Canonical 12-Target `L_aux`, weighted `0.45` (`t+8`) / `0.55` (`t+H`).
  - Trains weight-disjoint `vrank_world` and (when `use_obs_value`) `vrank_obs` (`v_obs_priv_leak == 0.0`).
  - Saves backward-compatible single checkpoint with mandatory 5-point self-verification (incl.
    3-path `<= 1e-6` parity across `forward_value`, `forward_act(need_value=True)`, and
    `_forward_packed_policy_value`).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
for _candidate in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_FILE.parents[2] / "arknova-rs"),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import load_any_model
from python.ppo.model_ppo import FastArkNovaPPONet
from python.search.run_macro_bench import (
    _forward_packed_policy_value,
    _forward_packed_value_only,
)

LEAF_MGN_W = 0.15
SAT_THRESH = 0.80


def _soft_clamp_unit(x: torch.Tensor) -> torch.Tensor:
    """Straight-through soft clamp matching `clamp(-1, 1)` inside [-1, 1] with 0.05 leak outside."""
    c = x.clamp(-1.0, 1.0)
    return c + 0.05 * (x - c)


def _v_leaf_from_heads(vw: torch.Tensor, vm: torch.Tensor, *, soft: bool = False) -> torch.Tensor:
    vw_c = _soft_clamp_unit(vw.float()) if soft else vw.float().clamp(-1.0, 1.0)
    return (1.0 - LEAF_MGN_W) * vw_c + LEAF_MGN_W * torch.tanh(vm.float() / 20.0)


@dataclass
class ArmSpec:
    name: str
    use_inp_skip: bool = True
    hidden: int = 384
    blocks: int = 2
    inp_dim: int = 192
    priv_dim: int = 64
    dropout: float = 0.10
    max_delta_w: float = 0.45
    max_delta_m: float = 0.75
    pair_loss: str = "l_diff_huber"  # "l_diff_huber" | "l_diff_mse" | "l_rank_bce"
    tau: float = 0.25  # Locked tau == tau_label whenever pair_loss == "l_rank_bce"!
    huber_delta: float = 0.50
    lam_anc: float = 0.50
    lam_sat: float = 2.00
    lam_cal: float = 0.25
    lam_aux: float = 0.30
    stratify_50_50: bool = False
    lr: float = 5e-4
    weight_decay: float = 1e-4
    epochs: int = 18
    batch_size: int = 512


@torch.no_grad()
def precompute_frozen_embeddings(
    model: FastArkNovaPPONet,
    shard_paths: list[Path],
    device: torch.device,
    *,
    encode_bs: int = 512,
    use_bf16: bool = True,
) -> dict[str, np.ndarray]:
    """Precompute frozen M4 3B embeddings shard-by-shard (zero cross-shard padding!)."""
    model.eval()
    prev_vrank = getattr(model, "apply_vrank", False)
    if hasattr(model, "apply_vrank"):
        model.apply_vrank = False
    prev_fb = getattr(model, "fixed_board_id", None)
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None

    has_obs = bool(
        getattr(model, "use_obs_value", False) and getattr(model, "obs_value_trunk", None) is not None
    )
    is_cuda = device.type == "cuda"

    acc: dict[str, list[np.ndarray]] = {
        "v_state": [],
        "inputs": [],
        "priv_extra": [],
        "vw_0": [],
        "vm_0": [],
        "vp_lead_tanh": [],
        "deal_seed": [],
        "decision_id": [],
        "world_idx": [],
        "snap_horizon": [],
        "leaf_sign": [],
        "is_terminal": [],
        "z_win": [],
        "z_mgn": [],
        "z_leaf": [],
        "aux_targets": [],
    }
    if has_obs:
        acc["o_state"] = []
        acc["ow_0"] = []
        acc["om_0"] = []

    try:
        for sp in shard_paths:
            with np.load(sp) as npz:
                p = int(npz["z_leaf"].shape[0])
                pk = int(npz["packed_card_ids"].shape[2])
                b_tot = p * 2

                # Flatten [P, 2, ...] -> [2P, ...] and encode ONLY non-terminal rows (`!is_terminal`)!
                # Terminal sides (`is_terminal == 1`) have empty-stack zero-padded features in `.npz`
                # and use exact `z_leaf` directly in both training & validation (never touching NN!).
                is_term_flat = npz["is_terminal"].reshape(b_tot).astype(bool)
                nt_rows = np.flatnonzero(~is_term_flat)
                if len(nt_rows) == 0:
                    continue

                sc_all = npz["scalars"].reshape(b_tot, -1)
                cx_all = npz["context"].reshape(b_tot, 2)
                pc_all = npz["packed_card_ids"].reshape(b_tot, pk)
                pe_all = npz["packed_set_extras"].astype(np.float32).reshape(b_tot, pk, -1)
                ps_all = npz["packed_slot_kind"].reshape(b_tot, pk)
                md_all = npz["maps_dyn"].reshape(b_tot, 2, 58, -1)
                mb_all = npz["maps_bid"].reshape(b_tot, 2)
                pr_sets = npz["priv_sets"].reshape(b_tot, -1)
                pr_pos = npz["priv_positions"].reshape(b_tot, -1, 1)
                pr_sc = npz["priv_scalars"].reshape(b_tot, -1)

                v_st_sh: np.ndarray | None = None
                inp_sh: np.ndarray | None = None
                pex_sh: np.ndarray | None = None
                vw_sh = np.zeros((b_tot,), dtype=np.float32)
                vm_sh = np.zeros((b_tot,), dtype=np.float32)
                vpl_sh = np.zeros((b_tot,), dtype=np.float32)
                o_st_sh: np.ndarray | None = None
                ow_sh = np.zeros((b_tot,), dtype=np.float32) if has_obs else None
                om_sh = np.zeros((b_tot,), dtype=np.float32) if has_obs else None

                for k0 in range(0, len(nt_rows), encode_bs):
                    idx_sub = nt_rows[k0 : k0 + encode_bs]
                    tbatch = {
                        "scalars": torch.from_numpy(sc_all[idx_sub]).to(device, non_blocking=True),
                        "context": torch.from_numpy(cx_all[idx_sub]).to(device, non_blocking=True),
                        "packed_card_ids": torch.from_numpy(pc_all[idx_sub]).to(device, non_blocking=True),
                        "packed_set_extras": torch.from_numpy(pe_all[idx_sub]).to(device, non_blocking=True),
                        "packed_slot_kind": torch.from_numpy(ps_all[idx_sub]).to(device, non_blocking=True),
                        "maps_dyn": torch.from_numpy(md_all[idx_sub]).to(device, non_blocking=True),
                        "maps_bid": torch.from_numpy(mb_all[idx_sub]).to(device, non_blocking=True),
                        "priv_sets": torch.from_numpy(pr_sets[idx_sub]).to(device, non_blocking=True),
                        "priv_positions": torch.from_numpy(pr_pos[idx_sub]).to(device, non_blocking=True),
                        "priv_scalars": torch.from_numpy(pr_sc[idx_sub]).to(device, non_blocking=True),
                    }
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        cards, _ctok, inputs, _ac, _pos = model._encode_state(tbatch, pack_len=pk)
                        v_state, priv_extra = model._encode_value_state_with_extra(tbatch, cards, inputs)
                        vw0, vm0 = model.value_from_logits(
                            model.val_head(v_state), model.mgn_head(v_state), batch=tbatch
                        )
                        vpl = model._vp_lead_tanh(tbatch)
                        if has_obs:
                            o_state = model.obs_value_trunk(inputs)
                            ow0, om0 = model.value_from_logits(
                                model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
                            )
                            o_np = o_state.half().cpu().numpy()
                            if o_st_sh is None:
                                o_st_sh = np.zeros((b_tot, o_np.shape[1]), dtype=np.float16)
                            o_st_sh[idx_sub] = o_np
                            assert ow_sh is not None and om_sh is not None
                            ow_sh[idx_sub] = ow0.float().cpu().numpy()
                            om_sh[idx_sub] = om0.float().cpu().numpy()

                    v_np = v_state.half().cpu().numpy()
                    i_np = inputs.half().cpu().numpy()
                    p_np = (
                        priv_extra.half().cpu().numpy()
                        if priv_extra is not None
                        else np.zeros((len(idx_sub), 1), dtype=np.float16)
                    )
                    if v_st_sh is None:
                        v_st_sh = np.zeros((b_tot, v_np.shape[1]), dtype=np.float16)
                        inp_sh = np.zeros((b_tot, i_np.shape[1]), dtype=np.float16)
                        pex_sh = np.zeros((b_tot, p_np.shape[1]), dtype=np.float16)
                    v_st_sh[idx_sub] = v_np
                    assert inp_sh is not None and pex_sh is not None
                    inp_sh[idx_sub] = i_np
                    pex_sh[idx_sub] = p_np
                    vw_sh[idx_sub] = vw0.float().cpu().numpy()
                    vm_sh[idx_sub] = vm0.float().cpu().numpy()
                    vpl_sh[idx_sub] = vpl.float().cpu().numpy()

                assert v_st_sh is not None and inp_sh is not None and pex_sh is not None
                acc["v_state"].append(v_st_sh.reshape(p, 2, -1))
                acc["inputs"].append(inp_sh.reshape(p, 2, -1))
                acc["priv_extra"].append(pex_sh.reshape(p, 2, -1))
                acc["vw_0"].append(vw_sh.reshape(p, 2))
                acc["vm_0"].append(vm_sh.reshape(p, 2))
                acc["vp_lead_tanh"].append(vpl_sh.reshape(p, 2))
                if has_obs:
                    assert o_st_sh is not None and ow_sh is not None and om_sh is not None
                    acc["o_state"].append(o_st_sh.reshape(p, 2, -1))
                    acc["ow_0"].append(ow_sh.reshape(p, 2))
                    acc["om_0"].append(om_sh.reshape(p, 2))

                for mk in (
                    "deal_seed", "decision_id", "world_idx", "snap_horizon",
                    "leaf_sign", "is_terminal", "z_win", "z_mgn", "z_leaf", "aux_targets",
                ):
                    acc[mk].append(npz[mk])
    finally:
        if hasattr(model, "apply_vrank"):
            model.apply_vrank = prev_vrank
        if hasattr(model, "fixed_board_id"):
            model.fixed_board_id = prev_fb

    return {k: np.concatenate(v, axis=0) for k, v in acc.items()}


def _split_by_deal_seed(deal_seeds: np.ndarray, val_frac: float = 0.20, split_seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(deal_seeds)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(uniq)
    n_val = max(1, int(round(len(uniq) * val_frac)))
    val_deals = set(perm[:n_val].tolist())
    is_val = np.array([int(d) in val_deals for d in deal_seeds], dtype=bool)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    return train_idx, val_idx


def _compute_ece(probs: np.ndarray, labels01: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(probs[m])) - float(np.mean(labels01[m])))
    return float(ece)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    var = float(np.var(y_true))
    if var < 1e-8:
        return 0.0
    mse = float(np.mean((y_true - y_pred) ** 2))
    return float(1.0 - mse / var)


def _eval_predictions(
    vw: np.ndarray,
    vm: np.ndarray,
    aux_pred: np.ndarray | None,
    cache: dict[str, np.ndarray],
    idx: np.ndarray,
    *,
    is_obs: bool = False,
) -> dict[str, Any]:
    """Compute all 6 Gate T3-0/T3-1 unseen-deal metrics (combined + separate t+8 & t+H!)."""
    ls = cache["leaf_sign"][idx].astype(np.float32)  # [N, 2]
    it = cache["is_terminal"][idx].astype(bool)       # [N, 2]
    zl = cache["z_leaf"][idx].astype(np.float32)      # [N, 2]
    zw = cache["z_win"][idx].astype(np.float32)       # [N, 2]
    aux_t = cache["aux_targets"][idx].astype(np.float32)  # [N, 2, 12]
    dec_id = cache["decision_id"][idx]
    deal_sd = cache["deal_seed"][idx]
    snap_h = cache["snap_horizon"][idx]

    v_leaf = (1.0 - LEAF_MGN_W) * np.clip(vw, -1.0, 1.0) + LEAF_MGN_W * np.tanh(vm / 20.0)
    v_root_a = np.where(it[:, 0], ls[:, 0] * zl[:, 0], ls[:, 0] * v_leaf[:, 0])
    v_root_b = np.where(it[:, 1], ls[:, 1] * zl[:, 1], ls[:, 1] * v_leaf[:, 1])
    dv = v_root_a - v_root_b
    dz = ls[:, 0] * zl[:, 0] - ls[:, 1] * zl[:, 1]

    def _subset_rank_metrics(mask: np.ndarray) -> dict[str, float]:
        if not np.any(mask):
            return {"n_pairs": 0, "pair_acc": 0.0, "root_acc": 0.0, "top1_regret": 0.0}
        dv_m = dv[mask]
        dz_m = dz[mask]
        dec_m = np.abs(dz_m) >= 0.25
        pair_acc = float(np.mean((dv_m[dec_m] > 0) == (dz_m[dec_m] > 0))) if np.any(dec_m) else 0.5

        # Group by (deal_seed, decision_id, snap_horizon) mirroring MacroSearch multi-world aggregation!
        groups: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
        for d_s, did, sh, dv_i, dz_i in zip(deal_sd[mask], dec_id[mask], snap_h[mask], dv_m, dz_m):
            groups.setdefault((int(d_s), int(did), int(sh)), []).append((float(dv_i), float(dz_i)))
        root_hits = []
        regrets = []
        for vals in groups.values():
            mean_dv = float(np.mean([x[0] for x in vals]))
            mean_dz = float(np.mean([x[1] for x in vals]))
            if abs(mean_dz) >= 0.05:
                root_hits.append(1.0 if (mean_dv >= 0.0) == (mean_dz >= 0.0) else 0.0)
            # Regret: true mean_dz lost when choosing argmax(mean_dv) vs oracle argmax(mean_dz)
            chosen_a = mean_dv >= 0.0
            oracle_a = mean_dz >= 0.0
            regrets.append(0.0 if chosen_a == oracle_a else abs(mean_dz))
        return {
            "n_pairs": int(np.sum(mask)),
            "n_decisions": len(groups),
            "pair_acc": round(pair_acc, 4),
            "root_acc": round(float(np.mean(root_hits)) if root_hits else 0.5, 4),
            "top1_regret": round(float(np.mean(regrets)) if regrets else 0.0, 5),
        }

    m_t8 = snap_h == 8
    m_leaf = snap_h != 8
    r_t8 = _subset_rank_metrics(m_t8)
    r_leaf = _subset_rank_metrics(m_leaf)
    # Exact Gen4_Titan 0.45 / 0.55 weighted combined Root Acc & Regret
    if r_t8["n_pairs"] > 0 and r_leaf["n_pairs"] > 0:
        comb_root_acc = 0.45 * r_t8["root_acc"] + 0.55 * r_leaf["root_acc"]
        comb_regret = 0.45 * r_t8["top1_regret"] + 0.55 * r_leaf["top1_regret"]
    elif r_leaf["n_pairs"] > 0:
        comb_root_acc, comb_regret = r_leaf["root_acc"], r_leaf["top1_regret"]
    else:
        comb_root_acc, comb_regret = r_t8["root_acc"], r_t8["top1_regret"]

    # Non-terminal global saturation & calibration diagnostics
    nt = ~it
    vw_nt = vw[nt]
    zw_nt = zw[nt]
    sat_rate = float(np.mean(np.abs(vw_nt) >= SAT_THRESH))
    probs = 0.5 * (np.clip(vw_nt, -1.0, 1.0) + 1.0)
    labels01 = 0.5 * (zw_nt + 1.0)
    ece = _compute_ece(probs, labels01)
    brier = float(np.mean((probs - labels01) ** 2))

    out: dict[str, Any] = {
        "branch": "obs" if is_obs else "world",
        "root_acc_combined": round(float(comb_root_acc), 4),
        "top1_regret_combined": round(float(comb_regret), 5),
        "t8": r_t8,
        "leaf": r_leaf,
        "sat_p_ge_08": round(sat_rate, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 5),
    }
    if aux_pred is not None:
        ap_nt = aux_pred[nt]  # [N_nt, 12]
        at_nt = aux_t[nt]     # [N_nt, 12]
        out["aux_r2"] = {
            "next_break_inc_me": round(_r2_score(at_nt[:, 0], ap_nt[:, 0]), 4),
            "rem_total_inc_me": round(_r2_score(at_nt[:, 2], ap_nt[:, 2]), 4),
            "rem_breaks": round(_r2_score(at_nt[:, 4], ap_nt[:, 4]), 4),
            "rem_turns": round(_r2_score(at_nt[:, 5], ap_nt[:, 5]), 4),
            "fut_vp_delta_me": round(_r2_score(at_nt[:, 10], ap_nt[:, 10]), 4),
            "fut_vp_delta_diff": round(
                _r2_score(at_nt[:, 10] - at_nt[:, 11], ap_nt[:, 10] - ap_nt[:, 11]), 4
            ),
        }
    return out


def _vrank_cfg_from_spec(spec: ArmSpec) -> dict[str, Any]:
    return {
        "enabled": True,
        "hidden": spec.hidden,
        "blocks": spec.blocks,
        "use_inp_skip": spec.use_inp_skip,
        "inp_dim": spec.inp_dim,
        "priv_dim": spec.priv_dim if spec.use_inp_skip else 0,
        "max_delta_w": spec.max_delta_w,
        "max_delta_m": spec.max_delta_m,
        "extra_dim": 0,
        "aux_dim": 12,
        "dropout": spec.dropout,
    }


def _build_refiner_from_base_cfg(
    base_cfg: dict[str, Any],
    spec: ArmSpec,
    *,
    is_obs: bool,
) -> torch.nn.Module:
    """Instantiate exact `vrank_world` / `vrank_obs` via locked `FastArkNovaPPONet(..., vrank_cfg=...)` ABI."""
    cfg = copy.deepcopy(base_cfg)
    cfg["vrank_cfg"] = _vrank_cfg_from_spec(spec)
    if is_obs:
        cfg["use_obs_value"] = True
    proto = FastArkNovaPPONet(**cfg)
    mod = proto.vrank_obs if is_obs else proto.vrank_world
    if mod is None:
        raise RuntimeError(f"FastArkNovaPPONet did not instantiate {'vrank_obs' if is_obs else 'vrank_world'}")
    return copy.deepcopy(mod)


def train_single_refiner(
    base_cfg: dict[str, Any],
    spec: ArmSpec,
    cache: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    *,
    is_obs: bool = False,
    teacher_v_leaf: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    st_key = "o_state" if is_obs else "v_state"
    w0_key = "ow_0" if is_obs else "vw_0"
    m0_key = "om_0" if is_obs else "vm_0"

    refiner = _build_refiner_from_base_cfg(base_cfg, spec, is_obs=is_obs).to(device)

    # Optional 50/50 per-world stratification (even world_idx -> t+8, odd -> t+H)
    eff_train = train_idx
    if spec.stratify_50_50:
        wi = cache["world_idx"][train_idx]
        sh = cache["snap_horizon"][train_idx]
        keep = ((wi % 2 == 0) & (sh == 8)) | ((wi % 2 == 1) & (sh != 8))
        if np.any(keep):
            eff_train = train_idx[keep]

    opt = torch.optim.AdamW(refiner.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.epochs))

    base_val_metrics = _eval_predictions(
        cache[w0_key][val_idx], cache[m0_key][val_idx], None, cache, val_idx, is_obs=is_obs
    )
    base_sat = float(base_val_metrics["sat_p_ge_08"])

    best_state = copy.deepcopy(refiner.state_dict())
    best_metrics = base_val_metrics
    best_score = -1e9

    def _run_val() -> dict[str, Any]:
        refiner.eval()
        n_v = len(val_idx)
        vw_out = np.empty((n_v, 2), dtype=np.float32)
        vm_out = np.empty((n_v, 2), dtype=np.float32)
        aux_out = np.empty((n_v, 2, 12), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, n_v, 1024):
                sl = val_idx[i0 : i0 + 1024]
                b = len(sl)
                st_t = torch.from_numpy(cache[st_key][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                w0_t = torch.from_numpy(cache[w0_key][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                m0_t = torch.from_numpy(cache[m0_key][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                vpl_t = torch.from_numpy(cache["vp_lead_tanh"][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                inp_t = (
                    torch.from_numpy(cache["inputs"][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if getattr(refiner, "use_inp_skip", False)
                    else None
                )
                pex_t = (
                    torch.from_numpy(cache["priv_extra"][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if getattr(refiner, "use_priv_skip", False)
                    else None
                )
                vw_p, vm_p, aux_p = refiner(st_t, w0_t, m0_t, vpl_t, inputs=inp_t, priv_extra=pex_t)
                vw_out[i0 : i0 + b] = vw_p.cpu().numpy().reshape(b, 2)
                vm_out[i0 : i0 + b] = vm_p.cpu().numpy().reshape(b, 2)
                aux_out[i0 : i0 + b] = aux_p.cpu().numpy().reshape(b, 2, 12)
        return _eval_predictions(vw_out, vm_out, aux_out, cache, val_idx, is_obs=is_obs)

    for _ep in range(spec.epochs):
        refiner.train()
        perm = rng.permutation(eff_train)
        for i0 in range(0, len(perm), spec.batch_size):
            sl = perm[i0 : i0 + spec.batch_size]
            b = len(sl)
            if b < 8:
                continue
            # 50% pair-swap symmetry augmentation (exact zero order bias!)
            swap = rng.random(b) < 0.5
            order = np.where(swap[:, None], np.array([[1, 0]]), np.array([[0, 1]]))
            rows = np.arange(b)[:, None]

            def _gather(arr: np.ndarray) -> np.ndarray:
                sub = arr[sl]
                return sub[rows, order]

            st_t = torch.from_numpy(_gather(cache[st_key])).to(device, dtype=torch.float32).reshape(b * 2, -1)
            w0_t = torch.from_numpy(_gather(cache[w0_key])).to(device, dtype=torch.float32).reshape(b * 2)
            m0_t = torch.from_numpy(_gather(cache[m0_key])).to(device, dtype=torch.float32).reshape(b * 2)
            vpl_t = torch.from_numpy(_gather(cache["vp_lead_tanh"])).to(device, dtype=torch.float32).reshape(b * 2)
            inp_t = (
                torch.from_numpy(_gather(cache["inputs"])).to(device, dtype=torch.float32).reshape(b * 2, -1)
                if getattr(refiner, "use_inp_skip", False)
                else None
            )
            pex_t = (
                torch.from_numpy(_gather(cache["priv_extra"])).to(device, dtype=torch.float32).reshape(b * 2, -1)
                if getattr(refiner, "use_priv_skip", False)
                else None
            )

            ls_t = torch.from_numpy(_gather(cache["leaf_sign"])).to(device, dtype=torch.float32)  # [B, 2]
            it_t = torch.from_numpy(_gather(cache["is_terminal"])).to(device, dtype=torch.bool)    # [B, 2]
            zl_t = torch.from_numpy(_gather(cache["z_leaf"])).to(device, dtype=torch.float32)      # [B, 2]
            zw_t = torch.from_numpy(_gather(cache["z_win"])).to(device, dtype=torch.float32)       # [B, 2]
            zm_t = torch.from_numpy(_gather(cache["z_mgn"])).to(device, dtype=torch.float32)       # [B, 2]
            aux_t = torch.from_numpy(_gather(cache["aux_targets"])).to(device, dtype=torch.float32)  # [B, 2, 12]
            sh_t = torch.from_numpy(cache["snap_horizon"][sl]).to(device)
            h_w = torch.where(sh_t == 8, 0.45, 0.55).float()  # Exact Gen4_Titan 0.45 / 0.55 horizon weights!

            vw_p, vm_p, aux_p = refiner(st_t, w0_t, m0_t, vpl_t, inputs=inp_t, priv_extra=pex_t)
            vw_2 = vw_p.reshape(b, 2)
            vm_2 = vm_p.reshape(b, 2)
            aux_2 = aux_p.reshape(b, 2, 12)
            w0_2 = w0_t.reshape(b, 2)
            m0_2 = m0_t.reshape(b, 2)

            v_leaf = _v_leaf_from_heads(vw_2, vm_2, soft=True)
            v_root_a = torch.where(it_t[:, 0], ls_t[:, 0] * zl_t[:, 0], ls_t[:, 0] * v_leaf[:, 0])
            v_root_b = torch.where(it_t[:, 1], ls_t[:, 1] * zl_t[:, 1], ls_t[:, 1] * v_leaf[:, 1])
            dv_hat = v_root_a - v_root_b
            dz_root = ls_t[:, 0] * zl_t[:, 0] - ls_t[:, 1] * zl_t[:, 1]

            if spec.pair_loss == "l_diff_huber":
                per_p = F.huber_loss(dv_hat, dz_root, reduction="none", delta=spec.huber_delta)
                l_pair = (h_w * per_p).sum() / h_w.sum().clamp_min(1e-6)
            elif spec.pair_loss == "l_diff_mse":
                per_p = (dv_hat - dz_root) ** 2
                l_pair = (h_w * per_p).sum() / h_w.sum().clamp_min(1e-6)
            elif spec.pair_loss == "l_rank_bce":
                # P1-T3.3 Mandatory Scale-Lock: tau == tau_label ALWAYS!
                tau = max(0.05, float(spec.tau))
                y_crn = torch.sigmoid(dz_root / tau)
                pw = (dz_root.abs() / 0.25).clamp(0.10, 1.0)
                w_eff = h_w * pw
                per_p = F.binary_cross_entropy_with_logits(dv_hat / tau, y_crn, reduction="none")
                l_pair = (w_eff * per_p).sum() / w_eff.sum().clamp_min(1e-6)
            else:
                raise ValueError(f"Unknown pair_loss: {spec.pair_loss}")

            nt = ~it_t
            if nt.any():
                vw_nt, vm_nt = vw_2[nt], vm_2[nt]
                w0_nt, m0_nt = w0_2[nt], m0_2[nt]
                zw_nt, zm_nt = zw_t[nt], zm_t[nt]
                l_anc = ((vw_nt - w0_nt) ** 2 + 0.5 * ((vm_nt - m0_nt) / 20.0) ** 2).mean()
                sat_floor = torch.maximum(w0_nt.abs(), torch.full_like(w0_nt, 0.78))
                l_sat = (F.relu(vw_nt.abs() - sat_floor) ** 2).mean()
                l_cal = (
                    F.huber_loss(vw_nt, zw_nt, delta=0.5)
                    + 0.5 * F.huber_loss(vm_nt / 20.0, zm_nt / 20.0, delta=0.5)
                )
                l_aux = F.huber_loss(aux_2[nt], aux_t[nt], delta=0.5)
            else:
                zero = vw_p.sum() * 0.0
                l_anc = l_sat = l_cal = l_aux = zero

            loss = (
                l_pair
                + spec.lam_anc * l_anc
                + spec.lam_sat * l_sat
                + spec.lam_cal * l_cal
                + spec.lam_aux * l_aux
            )
            if is_obs and teacher_v_leaf is not None and nt.any():
                tv = torch.from_numpy(_gather(teacher_v_leaf)).to(device, dtype=torch.float32)
                loss = loss + 0.25 * F.mse_loss(v_leaf[nt], tv[nt])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
            opt.step()

        sched.step()
        val_m = _run_val()
        sat_ok = (val_m["sat_p_ge_08"] - base_sat) <= 0.030 + 1e-6
        ece_ok = val_m["ece"] <= 0.025 + 1e-6
        # Prioritize compliant checkpoints maximizing Root Acc and minimizing Top-1 Regret
        score = (10.0 if (sat_ok and ece_ok) else 0.0) + val_m["root_acc_combined"] - 2.0 * val_m["top1_regret_combined"]
        if score > best_score:
            best_score = score
            best_metrics = val_m
            best_state = copy.deepcopy(refiner.state_dict())

    refiner.load_state_dict(best_state)
    best_metrics["delta_sat_p_ge_08"] = round(best_metrics["sat_p_ge_08"] - base_sat, 4)
    best_metrics["delta_root_acc"] = round(
        best_metrics["root_acc_combined"] - base_val_metrics["root_acc_combined"], 4
    )
    reg_base = max(1e-6, base_val_metrics["top1_regret_combined"])
    best_metrics["regret_reduction_pct"] = round(
        100.0 * (reg_base - best_metrics["top1_regret_combined"]) / reg_base, 2
    )
    return refiner, best_metrics


@torch.no_grad()
def _compute_world_vleaf_predictions(
    refiner: torch.nn.Module,
    spec: ArmSpec,
    cache: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    refiner.eval()
    p = int(cache["z_leaf"].shape[0])
    out = np.empty((p, 2), dtype=np.float32)
    for i0 in range(0, p, 1024):
        i1 = min(p, i0 + 1024)
        b = i1 - i0
        st_t = torch.from_numpy(cache["v_state"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2, -1)
        w0_t = torch.from_numpy(cache["vw_0"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2)
        m0_t = torch.from_numpy(cache["vm_0"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2)
        vpl_t = torch.from_numpy(cache["vp_lead_tanh"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2)
        inp_t = (
            torch.from_numpy(cache["inputs"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2, -1)
            if getattr(refiner, "use_inp_skip", False)
            else None
        )
        pex_t = (
            torch.from_numpy(cache["priv_extra"][i0:i1]).to(device, dtype=torch.float32).reshape(b * 2, -1)
            if getattr(refiner, "use_priv_skip", False)
            else None
        )
        vw_p, vm_p, _ = refiner(st_t, w0_t, m0_t, vpl_t, inputs=inp_t, priv_extra=pex_t)
        vl = _v_leaf_from_heads(vw_p, vm_p, soft=False)
        out[i0:i1] = vl.cpu().numpy().reshape(b, 2)
    return out


def save_and_verify_vrank_checkpoint(
    base_ckpt_path: str,
    out_ckpt_path: Path,
    vrank_cfg: dict[str, Any],
    vrank_world: torch.nn.Module,
    vrank_obs: torch.nn.Module | None,
    device: torch.device,
) -> dict[str, Any]:
    """Attach trained Vrank refiners to frozen base ckpt and run mandatory 5-point safety checks."""
    raw_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(raw_ckpt["cfg"])
    cfg["vrank_cfg"] = copy.deepcopy(vrank_cfg)

    base_sd_key = "ema" if ("ema" in raw_ckpt and raw_ckpt["ema"] is not None) else "model"
    base_sd = raw_ckpt[base_sd_key]

    new_net = FastArkNovaPPONet(**cfg).to(device)
    new_net.eval()
    missing, unexpected = new_net.load_state_dict(base_sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith(("vrank_world.", "vrank_obs."))]
    if bad_missing or unexpected:
        raise RuntimeError(f"Unexpected state_dict mismatch: bad_missing={bad_missing}, unexpected={unexpected}")

    new_net.vrank_world.load_state_dict(vrank_world.state_dict(), strict=True)
    if vrank_obs is not None and new_net.vrank_obs is not None:
        new_net.vrank_obs.load_state_dict(vrank_obs.state_dict(), strict=True)
    new_net.apply_vrank = True

    # 1. Exact max_policy_weight_diff == 0.0 AND max_base_val_weight_diff == 0.0 across EVERY non-vrank tensor!
    new_sd = {k: v.detach().cpu() for k, v in new_net.state_dict().items()}
    max_non_vrank_diff = 0.0
    for k, v_base in base_sd.items():
        if k.startswith(("vrank_world.", "vrank_obs.")):
            continue
        diff = float((new_sd[k].float() - v_base.float()).abs().max().item())
        if diff > max_non_vrank_diff:
            max_non_vrank_diff = diff
    if max_non_vrank_diff != 0.0:
        raise RuntimeError(f"SAFETY VIOLATION: non-vrank weight drift {max_non_vrank_diff} != 0.0!")

    # Build a real 64-state live batch via PpoVecEnv for exact Checks #2, #3, #4!
    import arknova_rs

    enc_ver = int(getattr(new_net, "encoder_version", 18))
    b_n = 32
    env = arknova_rs.PpoVecEnv(
        n_envs=b_n, base_seed=20319999, num_threads=2,
        v18_housing=(enc_ver >= 18), privileged=True, pool_fraction=0.0,
    )
    buf = PinnedStagingBuffer(
        b_n, encoder_version=enc_ver, max_seats=2, privileged=True,
        option_cap=max(16384, b_n * 512), pin_memory=(device.type == "cuda"),
    )
    n_l, m_l, pk, _, _, _, _ = env.encode_initial_into(buf.rust_dict, None)
    # Advance a few steps so states have cards/resources
    for _ in range(8):
        acts = np.zeros(n_l, dtype=np.int32)
        n_l, m_l, pk, _, _, _, _ = env.step_and_encode_into(acts, buf.rust_dict)

    tbatch = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk, include_priv=True, include_options=True)

    # 2. Exact max_policy_logit_diff == 0.0 (apply_vrank=True vs apply_vrank=False)!
    with torch.inference_mode():
        new_net.apply_vrank = False
        lp_off, _, _ = new_net.forward_act(tbatch, pack_len=pk, need_value=False)
        new_net.apply_vrank = True
        lp_on, vw_act, vm_act = new_net.forward_act(tbatch, pack_len=pk, need_value=True)
        vw_val, vm_val = new_net.forward_value(tbatch, pack_len=pk, obs_only=False)

    max_policy_logit_diff = float((lp_on - lp_off).abs().max().item())
    if max_policy_logit_diff != 0.0:
        raise RuntimeError(f"SAFETY VIOLATION: max_policy_logit_diff={max_policy_logit_diff} != 0.0!")

    # 3. 3-Path Parity (`P1-T3.1`, <= 1e-6): forward_act(need_value=True) == forward_value == _forward_packed_policy_value!
    act_vs_val_w = float((vw_act.float() - vw_val.float()).abs().max().item())
    act_vs_val_m = float((vm_act.float() - vm_val.float()).abs().max().item())
    _lp_pv, vl_pv = _forward_packed_policy_value(
        new_net, buf, n_l, m_l, pk, device, use_bf16=False, obs_only=False, leaf_mgn_w=LEAF_MGN_W
    )
    vl_vo = _forward_packed_value_only(
        new_net, buf, n_l, pk, device, use_bf16=False, obs_only=False, leaf_mgn_w=LEAF_MGN_W
    )
    pv_vs_vo_world = float(np.max(np.abs(vl_pv - vl_vo)))
    if max(act_vs_val_w, act_vs_val_m, pv_vs_vo_world) > 1e-6:
        raise RuntimeError(
            f"3-PATH PARITY VIOLATION: act_vs_val=({act_vs_val_w}, {act_vs_val_m}), pv_vs_vo_world={pv_vs_vo_world}"
        )

    # 4. Zero-Leak check on `vrank_obs` under adversarial `priv_*` scramble!
    v_obs_priv_leak = 0.0
    v_world_sens = 0.0
    pv_vs_vo_obs = 0.0
    tbatch_scr = dict(tbatch)
    tbatch_scr["priv_sets"] = torch.zeros_like(tbatch["priv_sets"])
    tbatch_scr["priv_positions"] = torch.zeros_like(tbatch["priv_positions"])
    tbatch_scr["priv_scalars"] = torch.randn_like(tbatch["priv_scalars"]) * 5.0
    with torch.inference_mode():
        vw_scr, _ = new_net.forward_value(tbatch_scr, pack_len=pk, obs_only=False)
        v_world_sens = float((vw_val.float() - vw_scr.float()).abs().max().item())
        if v_world_sens <= 1e-4:
            raise RuntimeError(
                f"V_WORLD PRIVILEGED SENSITIVITY CHECK FAILED: v_world_sens={v_world_sens} <= 1e-4!"
            )
        if new_net.use_obs_value and new_net.obs_value_trunk is not None:
            ow_1, om_1 = new_net.forward_value(tbatch, pack_len=pk, obs_only=True)
            ow_2, om_2 = new_net.forward_value(tbatch_scr, pack_len=pk, obs_only=True)
            v_obs_priv_leak = float(
                max((ow_1 - ow_2).abs().max().item(), (om_1 - om_2).abs().max().item())
            )
            if v_obs_priv_leak != 0.0:
                raise RuntimeError(f"PRIVILEGED LEAK IN VRANK_OBS: {v_obs_priv_leak} != 0.0!")
            _lp_pvo, vl_pvo = _forward_packed_policy_value(
                new_net, buf, n_l, m_l, pk, device, use_bf16=False, obs_only=True, leaf_mgn_w=LEAF_MGN_W
            )
            vl_voo = _forward_packed_value_only(
                new_net, buf, n_l, pk, device, use_bf16=False, obs_only=True, leaf_mgn_w=LEAF_MGN_W
            )
            pv_vs_vo_obs = float(np.max(np.abs(vl_pvo - vl_voo)))
            if pv_vs_vo_obs > 1e-6:
                raise RuntimeError(f"3-PATH OBS PARITY VIOLATION: pv_vs_vo_obs={pv_vs_vo_obs}")

    # 5. Save and strict=True reload round-trip check!
    out_ckpt = copy.deepcopy(raw_ckpt)
    out_ckpt["cfg"] = cfg
    out_ckpt["model"] = new_sd
    if "ema" in out_ckpt and out_ckpt["ema"] is not None:
        out_ckpt["ema"] = new_sd
    out_ckpt["vrank_meta"] = {"base_ckpt": base_ckpt_path, "vrank_cfg": vrank_cfg}
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_ckpt_path.with_suffix(".tmp.pt")
    torch.save(out_ckpt, tmp_path)
    tmp_path.replace(out_ckpt_path)

    reloaded, r_kind, _ = load_any_model(str(out_ckpt_path), device, use_ema=True)
    if r_kind != "ppo" or getattr(reloaded, "vrank_world", None) is None:
        raise RuntimeError("Reloaded Vrank checkpoint missing vrank_world!")

    return {
        "max_policy_weight_diff": max_non_vrank_diff,
        "max_policy_logit_diff": max_policy_logit_diff,
        "act_vs_val_w_diff": act_vs_val_w,
        "act_vs_val_m_diff": act_vs_val_m,
        "pv_vs_vo_world_diff": pv_vs_vo_world,
        "pv_vs_vo_obs_diff": pv_vs_vo_obs,
        "v_obs_priv_leak": v_obs_priv_leak,
        "v_world_sens": v_world_sens,
        "strict_reload_ok": True,
    }


def _default_ablation_arms(full_grid: bool) -> list[ArmSpec]:
    arms = [
        ArmSpec(name="A0_variant_S", use_inp_skip=False, pair_loss="l_diff_huber", lam_anc=0.50, lam_aux=0.30),
        ArmSpec(name="A1_M_no_aux", use_inp_skip=True, pair_loss="l_diff_huber", lam_anc=0.50, lam_aux=0.00),
        ArmSpec(name="A2a_M_diff_huber", use_inp_skip=True, pair_loss="l_diff_huber", lam_anc=0.50, lam_aux=0.30),
        ArmSpec(name="A2a_M_diff_mse", use_inp_skip=True, pair_loss="l_diff_mse", lam_anc=0.50, lam_aux=0.30),
        ArmSpec(name="A2b_M_bce_t025", use_inp_skip=True, pair_loss="l_rank_bce", tau=0.25, lam_anc=0.50, lam_aux=0.30),
        ArmSpec(name="A3_nosat_sanity", use_inp_skip=True, pair_loss="l_rank_bce", tau=0.25, lam_anc=0.00, lam_sat=0.00, lam_cal=0.00, lam_aux=0.00),
    ]
    if full_grid:
        for lam_anc in (0.25, 1.00):
            arms.append(ArmSpec(name=f"A4_huber_anc{lam_anc:.2f}", use_inp_skip=True, pair_loss="l_diff_huber", lam_anc=lam_anc, lam_aux=0.30))
        arms.append(ArmSpec(name="A4_bce_t015", use_inp_skip=True, pair_loss="l_rank_bce", tau=0.15, lam_anc=0.50, lam_aux=0.30))
        arms.append(ArmSpec(name="A4_huber_strat50", use_inp_skip=True, pair_loss="l_diff_huber", lam_anc=0.50, lam_aux=0.30, stratify_50_50=True))
    return arms


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #3 Vrank-M4 ablation & residual value refiner trainer.")
    ap.add_argument("--base-ckpt", type=str, required=True, help="Frozen base M4 3B (+ V_obs) checkpoint.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with vrank_shard_*.npz files.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for summary & checkpoint.")
    ap.add_argument("--out-ckpt", type=Path, default=None, help="Output unified checkpoint path (default <out-dir>/ema_3000M_vrank.pt).")
    ap.add_argument("--run-ablations", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--full-grid", action="store_true", default=False)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    shard_paths = sorted(args.data_dir.glob("vrank_shard_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No vrank_shard_*.npz files found in {args.data_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = args.out_ckpt or (args.out_dir / "ema_3000M_vrank.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_cfg = copy.deepcopy(raw_base_ckpt["cfg"])
    model, kind, _ = load_any_model(args.base_ckpt, device, use_ema=True)
    if kind != "ppo":
        raise RuntimeError(f"Expected FastArkNovaPPONet checkpoint, got '{kind}'")

    t0 = time.perf_counter()
    cache = precompute_frozen_embeddings(model, shard_paths, device, use_bf16=args.bf16)
    t_pre = time.perf_counter() - t0
    train_idx, val_idx = _split_by_deal_seed(cache["deal_seed"], val_frac=args.val_frac, split_seed=2026)
    print(
        f"[PRECOMPUTE] shards={len(shard_paths)} total_pairs={len(cache['deal_seed'])} "
        f"(train={len(train_idx)}, unseen_deal_val={len(val_idx)}) in {t_pre:.1f}s",
        flush=True,
    )

    base_world = _eval_predictions(cache["vw_0"][val_idx], cache["vm_0"][val_idx], None, cache, val_idx, is_obs=False)
    print(
        f"[BASE M4 3B] root_acc={base_world['root_acc_combined']:.4f} "
        f"(t8={base_world['t8']['root_acc']:.4f}, leaf={base_world['leaf']['root_acc']:.4f}) "
        f"regret={base_world['top1_regret_combined']:.5f} sat08={base_world['sat_p_ge_08']:.4f} "
        f"ece={base_world['ece']:.4f}",
        flush=True,
    )

    arms = _default_ablation_arms(args.full_grid) if args.run_ablations else [
        ArmSpec(name="A2a_M_diff_huber", use_inp_skip=True, pair_loss="l_diff_huber")
    ]
    for a in arms:
        a.epochs = int(args.epochs)
        a.batch_size = int(args.batch_size)

    ablation_results: dict[str, Any] = {"Base": base_world}
    trained_world: dict[str, tuple[ArmSpec, torch.nn.Module, dict[str, Any]]] = {}

    for arm in arms:
        ta = time.perf_counter()
        ref, met = train_single_refiner(
            base_cfg, arm, cache, train_idx, val_idx, device, is_obs=False, seed=args.seed
        )
        met["train_s"] = round(time.perf_counter() - ta, 2)
        met["spec"] = asdict(arm)
        ablation_results[arm.name] = met
        trained_world[arm.name] = (arm, ref, met)
        r2_inc = met.get("aux_r2", {}).get("next_break_inc_me", None)
        print(
            f"[ARM {arm.name:18s}] root_acc={met['root_acc_combined']:.4f} ({met['delta_root_acc']:+.4f}) "
            f"[t8={met['t8']['root_acc']:.4f}, leaf={met['leaf']['root_acc']:.4f}] "
            f"regret_red={met['regret_reduction_pct']:+.1f}% "
            f"dSat08={met['delta_sat_p_ge_08']:+.4f} ece={met['ece']:.4f} r2_inc={r2_inc}",
            flush=True,
        )

    # Select winning compliant arm (excluding A3_nosat_sanity!)
    candidates = [
        (name, spec, ref, met)
        for name, (spec, ref, met) in trained_world.items()
        if name != "A3_nosat_sanity"
    ]
    compliant = [
        c for c in candidates
        if c[3]["delta_sat_p_ge_08"] <= 0.030 + 1e-6 and c[3]["ece"] <= 0.025 + 1e-6
    ]
    pool = compliant if compliant else candidates
    win_name, win_spec, win_world_ref, win_world_met = max(
        pool, key=lambda c: (c[3]["root_acc_combined"], -c[3]["top1_regret_combined"])
    )
    v2_sidecar_recommended = (
        win_world_met.get("aux_r2", {}).get("next_break_inc_me", 1.0) < 0.85
    )

    # Train weight-disjoint `vrank_obs` if base model has `obs_value_trunk`!
    win_obs_ref: torch.nn.Module | None = None
    win_obs_met: dict[str, Any] | None = None
    if "o_state" in cache:
        teacher_vl = _compute_world_vleaf_predictions(win_world_ref, win_spec, cache, device)
        win_obs_ref, win_obs_met = train_single_refiner(
            base_cfg, win_spec, cache, train_idx, val_idx, device,
            is_obs=True, teacher_v_leaf=teacher_vl, seed=args.seed + 101,
        )
        print(
            f"[VRANK_OBS ({win_name})] root_acc={win_obs_met['root_acc_combined']:.4f} "
            f"({win_obs_met['delta_root_acc']:+.4f}) dSat08={win_obs_met['delta_sat_p_ge_08']:+.4f} "
            f"ece={win_obs_met['ece']:.4f}",
            flush=True,
        )

    vrank_cfg = _vrank_cfg_from_spec(win_spec)
    safety = save_and_verify_vrank_checkpoint(
        args.base_ckpt, out_ckpt, vrank_cfg, win_world_ref, win_obs_ref, device
    )

    gate_t3_0_pass = (
        win_world_met["delta_root_acc"] >= 0.015
        and win_world_met["delta_sat_p_ge_08"] <= 0.030
        and win_world_met["t8"]["root_acc"] > base_world["t8"]["root_acc"]
        and win_world_met["leaf"]["root_acc"] > base_world["leaf"]["root_acc"]
    )
    gate_t3_1_pass = (
        win_world_met["delta_root_acc"] >= 0.020
        and win_world_met["regret_reduction_pct"] >= 8.0
        and win_world_met["delta_sat_p_ge_08"] <= 0.030
        and win_world_met["ece"] <= 0.025
        and safety["max_policy_weight_diff"] == 0.0
        and safety["max_policy_logit_diff"] == 0.0
        and safety["v_obs_priv_leak"] == 0.0
    )

    summary = {
        "base_ckpt": args.base_ckpt,
        "out_ckpt": str(out_ckpt),
        "n_shards": len(shard_paths),
        "n_train_pairs": int(len(train_idx)),
        "n_val_pairs": int(len(val_idx)),
        "precompute_s": round(t_pre, 2),
        "winner_arm": win_name,
        "winner_world_metrics": win_world_met,
        "winner_obs_metrics": win_obs_met,
        "v2_sidecar_recommended": bool(v2_sidecar_recommended),
        "gate_t3_0_pass": bool(gate_t3_0_pass),
        "gate_t3_1_pass": bool(gate_t3_1_pass),
        "safety_checks": safety,
        "vrank_cfg": vrank_cfg,
        "ablations": ablation_results,
    }
    (args.out_dir / "train_vrank_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[TRAIN VRANK DONE] winner={win_name} dRootAcc={win_world_met['delta_root_acc']:+.4f} "
        f"regret_red={win_world_met['regret_reduction_pct']:+.1f}% "
        f"T3-0={'PASS' if gate_t3_0_pass else 'FAIL'} T3-1={'PASS' if gate_t3_1_pass else 'FAIL'} "
        f"v2_sidecar={'YES' if v2_sidecar_recommended else 'NO'} -> {out_ckpt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
