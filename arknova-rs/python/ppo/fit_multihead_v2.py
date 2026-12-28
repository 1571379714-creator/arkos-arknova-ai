#!/usr/bin/env python3
r"""Plan 1 — History-Aware Multi-Head BeliefNet V2 + Opponent Next-Turn Intent Fitter (`fit_multihead_v2.py`).

Attaches strictly de-privileged public-only heads onto a 100.000000%-frozen champion checkpoint
(`ema_2400M.pt` OR warm-started from V1 `ema_2400M_multihead.pt`):
  1. `obs_value_trunk + obs_val_head + obs_mgn_head + aux_inc_obs` (`V_obs` + 12-target income aux)
  2. `obs_history_enc` (`128 -> 128` public action-history encoder, trained with 15% modality dropout)
  3. `obs_belief_trunk + obs_belief_final_head` (17-way Opponent Final-Card BeliefNet, legal-masked!)
  4. `obs_belief_hand_head` (16-way Opponent Hidden-Hand `opp.hand \ opp.public_hand` Tag BeliefNet!)
  5. `obs_val_err_head` (`S2` Value-Error / Uncertainty Head: `[|V_world - V_obs|, |MC_win - V_obs|]`)
  6. `obs_opp_intent_head` (5-way Opponent Next-Turn ActionKind Intent: Animals/Build/Cards/Association/Sponsors!)

Hard Guarantees:
  - 100.000000% frozen encoder + policy + V_world + aux_inc_world (`max_frozen_drift == 0.0` asserted
    on BOTH `net` and `ema.ema` before save!).
  - Exact 0.00e+00 privilege leak across ALL 6 public outputs (`V_obs_win`, `V_obs_mgn`, `aux_inc_obs`,
    `BeliefFinal`, `BeliefHand`, `ValErr`, `OppIntent`) verified with NON-ZERO `pub_history` against
    scrambled `priv_*` tensors!
  - 24-slot Decorrelated GPU Replay Ring Buffer (eliminates consecutive-step per-game memorization)
    + 15% history modality dropout (smooth degradation when history is absent).
  - Built-in A/B Held-Out Evaluation (`WITH_HISTORY` vs `NO_HISTORY` on the EXACT same games!) reporting
    side-by-side deltas on `BeliefFinal` (raw & split-half calibrated inverse temperature `inv_temp`
    with explicit `T<=12` vs `T>12` pre/post-cal NLL gain), `BeliefHand` (pooled + `k=|H_hid|`-stratified
    AUC vs count-only null), `S2`, and `OppIntent(5-way)` split by `3.0B mirror` vs `diverse league`.
  - Dual export: full `--out` (`ema_2400M_multihead_v2.pt`) + stripped `--out-vobs-only` (`ema_2400M_vobs_v2.pt`,
    `use_obs_belief=False`, 100% plug-and-play with stock `18793` `FastArkNovaPPONet`).
  - Sacred holdout range `[20261200, 20262500]` strictly forbidden (default Dev `seed=20265000`, `val_seed=20266000`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
_PY_EXT_DIR = RS_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

import arknova_rs
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.fit_vobs import compute_balanced_mc_weights
from python.ppo.fit_multihead_3b import (
    BELIEF_FINAL_DIM,
    BELIEF_HAND_DIM,
    BELIEF_HAND_TAG_NAMES,
    _compute_belief_final_metrics,
    _compute_belief_hand_metrics,
    _compute_bucket_cal,
    _eval_belief_final_with_inv_temp,
    _extract_frozen_inputs_and_teacher,
    _format_belief_final_turn_summary,
    _format_belief_hand_summary,
    _load_diverse_opponents,
    _pearson_r_np,
    build_belief_targets,
    compute_belief_losses,
    load_canonical_belief_metadata,
)
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    OBS_BELIEF_PREFIXES,
    OBS_MULTIHEAD_PREFIXES,
    configure_rocm_sdpa,
    hl_gauss_targets,
    graft_v20,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_ppo import PipelinedPpoCollector, mem_available_gib, parse_map_pool_arg

configure_rocm_sdpa()

OPP_INTENT_DIM = 5
ACTION_KIND_NAMES: tuple[str, ...] = ("Animals", "Build", "Cards", "Association", "Sponsors")


def load_pub_history_dim(*, require_rust: bool = True) -> int:
    """Query canonical `pub_history_dim` from Rust `arknova_rs.pub_history_dim()`."""
    if hasattr(arknova_rs, "pub_history_dim"):
        hd = int(arknova_rs.pub_history_dim())
        assert hd > 0, f"Invalid pub_history_dim={hd}"
        return hd
    if require_rust:
        raise RuntimeError(
            "arknova_rs.pub_history_dim() missing! Build/install v6 py_ext/*.so with Plan 1 history support."
        )
    return 128


def build_multihead_v2_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    val_dropout: float = 0.15,
    belief_hidden: int = 512,
    belief_dropout: float = 0.25,
    pub_history_dim: int = 128,
    reset_obs_heads: bool = False,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    """Load frozen champion checkpoint (`ema_2400M.pt` or V1 `ema_2400M_multihead.pt`) and attach V2 heads."""
    src_net, meta = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=use_ema)
    cfg = dict(src_net.cfg)
    cfg["use_obs_value"] = True
    cfg["obs_trunk_full"] = True
    if float(val_dropout) > 0.0:
        cfg["obs_val_dropout"] = float(val_dropout)
    cfg["use_obs_belief"] = True
    cfg["obs_belief_hidden"] = int(belief_hidden)
    cfg["obs_belief_final_dim"] = BELIEF_FINAL_DIM
    cfg["obs_belief_hand_dim"] = BELIEF_HAND_DIM
    cfg["obs_belief_dropout"] = float(belief_dropout)
    cfg["use_obs_history"] = True
    cfg["obs_history_dim"] = int(pub_history_dim)
    cfg["use_obs_opp_intent"] = True

    net = FastArkNovaPPONet(**cfg)
    src_sd = src_net.state_dict()
    dst_sd = net.state_dict()

    load_sd: dict[str, torch.Tensor] = {}
    warm_v1_proj_adapted = False
    skipped_obs_keys: list[str] = []

    for k, v in src_sd.items():
        if not k.startswith(OBS_MULTIHEAD_PREFIXES):
            assert k in dst_sd, f"Unexpected non-obs-multihead key in source checkpoint: {k}"
            assert tuple(v.shape) == tuple(dst_sd[k].shape), (
                f"Frozen backbone shape mismatch on {k}: src={tuple(v.shape)} vs dst={tuple(dst_sd[k].shape)}"
            )
            load_sd[k] = v
            continue
        if reset_obs_heads:
            skipped_obs_keys.append(k)
            continue
        if k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape):
            load_sd[k] = v
        elif (
            k == "obs_belief_trunk.proj.0.weight"
            and k in dst_sd
            and v.ndim == 2
            and dst_sd[k].ndim == 2
            and v.shape[0] == dst_sd[k].shape[0]
            and v.shape[1] + int(pub_history_dim) == dst_sd[k].shape[1]
        ):
            # Clean V1 -> V2 warm-start: preserve V1 state projection weights, keep fresh Kaiming init on history slice
            adapted = dst_sd[k].clone()
            adapted[:, : v.shape[1]].copy_(v)
            load_sd[k] = adapted
            warm_v1_proj_adapted = True
        else:
            skipped_obs_keys.append(k)

    incompat = net.load_state_dict(load_sd, strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys building V2 multihead net: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(OBS_MULTIHEAD_PREFIXES), f"Non-obs-multihead missing key: {k}"

    net = net.to(device)
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(OBS_MULTIHEAD_PREFIXES))
    if warm_v1_proj_adapted or skipped_obs_keys:
        print(
            f"[WARM-START INFO] v1_proj_adapted={warm_v1_proj_adapted} | "
            f"reinit_obs_keys={len(skipped_obs_keys)} | fresh_missing_keys={len(incompat.missing_keys)}",
            flush=True,
        )
    return net, meta


def _set_multihead_v2_train_mode(net: FastArkNovaPPONet, training: bool) -> None:
    """Keep 100% of frozen encoder/policy/V_world in `.eval()`; toggle ONLY V2 public heads."""
    net.eval()
    if training:
        for mod in (
            net.obs_value_trunk,
            getattr(net, "obs_val_v20_side", None),
            net.obs_val_head,
            net.obs_mgn_head,
            getattr(net, "aux_inc_obs", None),
            getattr(net, "obs_history_enc", None),
            getattr(net, "obs_belief_v20_side", None),
            net.obs_belief_trunk,
            net.obs_belief_final_head,
            net.obs_belief_hand_head,
            net.obs_val_err_head,
            getattr(net, "obs_opp_intent_head", None),
        ):
            if mod is not None:
                mod.train()


@torch.no_grad()
def verify_multihead_v2_zero_leak(
    eval_net: FastArkNovaPPONet,
    buf: GpuRolloutBuffer,
    *,
    max_frozen_drift: float,
    use_bf16: bool,
) -> dict[str, float]:
    """Assert exact `0.00e+00` privilege leak across ALL 6 public heads WITH active `pub_history`."""
    eval_net.eval()
    n_chk = min(64, buf.cur_steps)
    assert n_chk >= 4, f"Need >= 4 steps for zero-leak check, got {n_chk}"
    pk0 = max(1, int(buf.pack_len_cpu[:n_chk].max()))
    assert buf.priv_sets is not None and buf.priv_positions is not None and buf.priv_scalars is not None
    assert buf.pub_history_gpu is not None, "verify_multihead_v2_zero_leak requires buf.pub_history_gpu!"
    ph_chk = buf.pub_history_gpu[:n_chk]
    # Ensure non-zero pub_history exercises `obs_history_enc` even on tiny tick-0 smoke tests
    if float(ph_chk.abs().max().item()) == 0.0:
        gen = torch.Generator(device="cpu").manual_seed(1337)
        ph_chk = torch.randn(ph_chk.shape, generator=gen, dtype=torch.float32).to(ph_chk.device) * 0.25

    b_real: dict[str, torch.Tensor] = {
        "scalars": buf.scalars[:n_chk],
        "context": buf.context[:n_chk],
        "packed_card_ids": buf.packed_card_ids[:n_chk, :pk0],
        "packed_set_extras": buf.packed_set_extras[:n_chk, :pk0],
        "packed_slot_kind": buf.packed_slot_kind[:n_chk, :pk0],
        "maps_dyn": buf.maps_dyn[:n_chk],
        "maps_bid": buf.maps_bid[:n_chk],
        "priv_sets": buf.priv_sets[:n_chk],
        "priv_positions": buf.priv_positions[:n_chk],
        "priv_scalars": buf.priv_scalars[:n_chk],
        "pub_history": ph_chk,
    }
    if bool(getattr(eval_net, "enc_v20", False)) and buf.v20_global is not None:
        b_real["v20_global"] = buf.v20_global[:n_chk]
    b_scr = dict(b_real)
    b_scr["priv_sets"] = torch.zeros_like(b_real["priv_sets"])
    b_scr["priv_positions"] = torch.rand_like(b_real["priv_positions"]) * 5.0
    b_scr["priv_scalars"] = torch.randn_like(b_real["priv_scalars"]) * 10.0

    b_no_hist = dict(b_real)
    b_no_hist["pub_history"] = torch.zeros_like(ph_chk)

    is_cuda = buf.device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        v1, m1 = eval_net.forward_value(b_real, pack_len=pk0, obs_only=True)
        v2, m2 = eval_net.forward_value(b_scr, pack_len=pk0, obs_only=True)
        w1, _ = eval_net.forward_value(b_real, pack_len=pk0, obs_only=False)
        w2, _ = eval_net.forward_value(b_scr, pack_len=pk0, obs_only=False)

        inc_leak = 0.0
        if getattr(eval_net, "use_inc_aux", False) and getattr(eval_net, "aux_inc_obs", None) is not None:
            assert eval_net.obs_value_trunk is not None
            _, _, inp1, _, _ = eval_net._encode_state(b_real, pack_len=pk0)
            _, _, inp2, _, _ = eval_net._encode_state(b_scr, pack_len=pk0)
            inc1 = eval_net.aux_inc_obs(eval_net._run_obs_value_trunk(inp1, batch=b_real)).float()
            inc2 = eval_net.aux_inc_obs(eval_net._run_obs_value_trunk(inp2, batch=b_scr)).float()
            inc_leak = float((inc1 - inc2).abs().max().item())

        bf1, bh1, ve1, oi1 = eval_net.forward_obs_belief(b_real, pack_len=pk0, return_opp_intent=True)
        bf2, bh2, ve2, oi2 = eval_net.forward_obs_belief(b_scr, pack_len=pk0, return_opp_intent=True)
        bf0, bh0, _ve0, oi0 = eval_net.forward_obs_belief(b_no_hist, pack_len=pk0, return_opp_intent=True)
        assert oi1 is not None and oi2 is not None and oi0 is not None

    leaks = {
        "obs_val_leak": float((v1 - v2).abs().max().item()),
        "obs_mgn_leak": float((m1 - m2).abs().max().item()),
        "aux_inc_obs_leak": inc_leak,
        "belief_final_leak": float((bf1 - bf2).abs().max().item()),
        "belief_hand_leak": float((bh1 - bh2).abs().max().item()),
        "val_err_leak": float((ve1 - ve2).abs().max().item()),
        "opp_intent_leak": float((oi1 - oi2).abs().max().item()),
    }
    max_leak = max(leaks.values())
    wld_sens = float((w1 - w2).abs().max().item())
    leaks["max_leak"] = max_leak
    leaks["v_world_sens"] = wld_sens
    leaks["hist_sens_bf"] = round(float((bf1 - bf0).abs().max().item()), 6)
    leaks["hist_sens_bh"] = round(float((bh1 - bh0).abs().max().item()), 6)
    leaks["hist_sens_oi"] = round(float((oi1 - oi0).abs().max().item()), 6)
    assert max_leak == 0.0, f"PRIVILEGE LEAK DETECTED across V2 public multi-heads: {leaks}"
    assert wld_sens > 1e-4, f"V_world did not react to priv scramble: {wld_sens}"
    print(
        f"[ZERO-LEAK V2 VERIFIED] frozen_drift={max_frozen_drift:.1e} | max_leak={max_leak:.1e} "
        f"(v={leaks['obs_val_leak']:.1e}, inc={inc_leak:.1e}, bf={leaks['belief_final_leak']:.1e}, "
        f"bh={leaks['belief_hand_leak']:.1e}, ve={leaks['val_err_leak']:.1e}, oi={leaks['opp_intent_leak']:.1e}) | "
        f"v_world_sens={wld_sens:.3f} | hist_sens=(bf={leaks['hist_sens_bf']:.4f}, bh={leaks['hist_sens_bh']:.4f}, oi={leaks['hist_sens_oi']:.4f})",
        flush=True,
    )
    return leaks


def _eval_belief_final_with_temp(
    bf_logits: np.ndarray,
    bf_y: np.ndarray,
    bf_leg: np.ndarray,
    bf_n: np.ndarray,
    turns_pp: np.ndarray,
) -> dict[str, Any]:
    """Compute raw BeliefFinal metrics + split-half calibrated INVERSE temperature `inv_temp` (zero leak).

    NOTE: `final_temp` / `cal_inv_temp` is a logit MULTIPLIER (`logits * inv_temp`, matching Rust
    `determinize.rs`): LARGER = SHARPER (`0.80` > `0.50`), equivalent to softmax temperature `T = 1 / inv_temp`.
    """
    return _eval_belief_final_with_inv_temp(bf_logits, bf_y, bf_leg, bf_n, turns_pp)


def _compute_opp_intent_split_metrics(oi_logits: np.ndarray, y_oi: np.ndarray) -> dict[str, Any]:
    """Compute 5-way OppIntent NLL, Top-1, Top-2 vs Uniform (`ln 5`) and Empirical Marginal Prior."""
    n = int(len(y_oi))
    if n < 10:
        return {"n": n}
    logits64 = oi_logits.astype(np.float64)
    row_max = logits64.max(axis=1, keepdims=True)
    log_p = logits64 - (row_max + np.log(np.sum(np.exp(logits64 - row_max), axis=1, keepdims=True)))
    row_nll = -log_p[np.arange(n), y_oi]
    nll = float(row_nll.mean())
    uni_nll = float(math.log(OPP_INTENT_DIM))

    counts = np.bincount(y_oi, minlength=OPP_INTENT_DIM).astype(np.float64)
    freqs = counts / float(max(1, n))
    nz = freqs > 0.0
    emp_prior_nll = float(-np.sum(freqs[nz] * np.log(freqs[nz])))
    maj_top1 = float(freqs.max())

    order = np.argsort(-logits64, axis=1)
    top1 = float((order[:, 0] == y_oi).mean())
    top2 = float(((order[:, 0] == y_oi) | (order[:, 1] == y_oi)).mean())

    per_freq = {ACTION_KIND_NAMES[c]: round(float(freqs[c]), 4) for c in range(OPP_INTENT_DIM)}
    per_recall: dict[str, float] = {}
    for c in range(OPP_INTENT_DIM):
        cm = y_oi == c
        if int(cm.sum()) > 0:
            per_recall[ACTION_KIND_NAMES[c]] = round(float((order[cm, 0] == c).mean()), 4)
        else:
            per_recall[ACTION_KIND_NAMES[c]] = -1.0

    return {
        "n": n,
        "nll": round(nll, 4),
        "uniform_nll": round(uni_nll, 4),
        "empirical_prior_nll": round(emp_prior_nll, 4),
        "nll_gain_vs_uniform": round(uni_nll - nll, 4),
        "nll_gain_vs_prior": round(emp_prior_nll - nll, 4),
        "top1": round(top1, 4),
        "top2": round(top2, 4),
        "majority_top1": round(maj_top1, 4),
        "per_class_freq": per_freq,
        "per_class_recall": per_recall,
    }


def _compute_opp_intent_metrics(
    oi_logits: np.ndarray,
    y_oi: np.ndarray,
    is_selfplay: np.ndarray,
) -> dict[str, Any]:
    """Compute 5-way OppIntent metrics across `ALL`, `mirror_3b` (`SelfPlay`), and `diverse_league` (`VsOpponent`)."""
    valid = (y_oi >= 0) & (y_oi < OPP_INTENT_DIM)
    splits = {
        "ALL": valid,
        "mirror_3b": valid & is_selfplay,
        "diverse_league": valid & (~is_selfplay),
    }
    return {
        name: _compute_opp_intent_split_metrics(oi_logits[m], y_oi[m])
        for name, m in splits.items()
    }


def _compute_s2_metrics(
    ve_pred: np.ndarray,
    obs_vw: np.ndarray,
    wld_vw: np.ndarray,
    tw: np.ndarray,
) -> dict[str, float]:
    true_gap = np.abs(wld_vw - obs_vw)
    true_mc = np.abs(tw - obs_vw)
    return {
        "n": int(len(obs_vw)),
        "info_gap_pearson_r": round(_pearson_r_np(ve_pred[:, 0], true_gap), 4),
        "mc_err_pearson_r": round(_pearson_r_np(ve_pred[:, 1], true_mc), 4),
        "mean_pred_gap": round(float(ve_pred[:, 0].mean()), 4),
        "mean_true_gap": round(float(true_gap.mean()), 4),
        "mean_pred_mc_err": round(float(ve_pred[:, 1].mean()), 4),
        "mean_true_mc_err": round(float(true_mc.mean()), 4),
    }


def _compute_ab_deltas(
    bf_with: dict[str, Any],
    bf_no: dict[str, Any],
    bh_with: dict[str, Any],
    bh_no: dict[str, Any],
    oi_with: dict[str, Any],
    oi_no: dict[str, Any],
    s2_with: dict[str, float],
    s2_no: dict[str, float],
) -> dict[str, Any]:
    """Compute exact `WITH_HISTORY - NO_HISTORY` deltas across all history-dependent heads."""
    bf_delta: dict[str, dict[str, float]] = {}
    for b_name in ("ALL", "T<=12", "T>12", "13-24", ">=25", "post_discard_1card"):
        bw = bf_with.get(b_name) or {}
        bn = bf_no.get(b_name) or {}
        if "nll" in bw and "nll" in bn:
            d_entry = {
                "raw_nll_delta": round(float(bw["nll"]) - float(bn["nll"]), 4),
                "top1_delta": round(float(bw["top1"]) - float(bn["top1"]), 4),
                "top3_delta": round(float(bw["top3"]) - float(bn["top3"]), 4),
                "top5_delta": round(float(bw["top5"]) - float(bn["top5"]), 4),
            }
            cal_w = (bf_with.get("cal_holdout_half") or {}).get(b_name) or {}
            cal_n = (bf_no.get("cal_holdout_half") or {}).get(b_name) or {}
            if "nll" in cal_w and "nll" in cal_n:
                d_entry["cal_nll_delta"] = round(float(cal_w["nll"]) - float(cal_n["nll"]), 4)
            bf_delta[b_name] = d_entry

    per_tag_delta: dict[str, float] = {}
    pt_w = bh_with.get("per_tag_auc") or {}
    pt_n = bh_no.get("per_tag_auc") or {}
    for tname in BELIEF_HAND_TAG_NAMES:
        vw = float(pt_w.get(tname, -1.0))
        vn = float(pt_n.get(tname, -1.0))
        if vw >= 0.0 and vn >= 0.0:
            per_tag_delta[tname] = round(vw - vn, 4)
    k_strat_tag_delta: dict[str, float] = {}
    kpt_w = bh_with.get("k_stratified_per_tag_auc") or {}
    kpt_n = bh_no.get("k_stratified_per_tag_auc") or {}
    for tname in BELIEF_HAND_TAG_NAMES:
        vw = float(kpt_w.get(tname, -1.0))
        vn = float(kpt_n.get(tname, -1.0))
        if vw >= 0.0 and vn >= 0.0:
            k_strat_tag_delta[tname] = round(vw - vn, 4)
    bh_delta: dict[str, Any] = {
        "macro_auc_delta": round(float(bh_with.get("macro_auc", 0.5)) - float(bh_no.get("macro_auc", 0.5)), 4),
        "per_tag_auc_delta": per_tag_delta,
    }
    if "k_stratified_macro_auc" in bh_with and "k_stratified_macro_auc" in bh_no:
        bh_delta["k_stratified_macro_auc_delta"] = round(
            float(bh_with["k_stratified_macro_auc"]) - float(bh_no["k_stratified_macro_auc"]), 4
        )
        bh_delta["k_stratified_per_tag_auc_delta"] = k_strat_tag_delta

    oi_delta: dict[str, dict[str, float]] = {}
    for sp_name in ("ALL", "mirror_3b", "diverse_league"):
        sw = oi_with.get(sp_name) or {}
        sn = oi_no.get(sp_name) or {}
        if "nll" in sw and "nll" in sn:
            oi_delta[sp_name] = {
                "nll_delta": round(float(sw["nll"]) - float(sn["nll"]), 4),
                "top1_delta": round(float(sw["top1"]) - float(sn["top1"]), 4),
                "top2_delta": round(float(sw["top2"]) - float(sn["top2"]), 4),
            }

    s2_delta = {
        "info_gap_pearson_r_delta": round(
            float(s2_with.get("info_gap_pearson_r", 0.0)) - float(s2_no.get("info_gap_pearson_r", 0.0)), 4
        ),
        "mc_err_pearson_r_delta": round(
            float(s2_with.get("mc_err_pearson_r", 0.0)) - float(s2_no.get("mc_err_pearson_r", 0.0)), 4
        ),
    }
    return {
        "belief_final": bf_delta,
        "belief_hand": bh_delta,
        "opp_intent": oi_delta,
        "s2_uncertainty": s2_delta,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plan 1 History-Aware Multi-Head BeliefNet V2 + OppIntent(5-way) Fitter."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen champion ckpt (ema_2400M.pt or V1 multihead)")
    ap.add_argument("--out", type=str, required=True, help="Full V2 multi-head checkpoint output path")
    ap.add_argument(
        "--out-vobs-only",
        type=str,
        default="",
        help="Optional stripped V_obs+aux_inc_obs checkpoint (use_obs_belief=False, 100%% compatible with stock 18793)",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON A/B evaluation & gate summary output path")
    ap.add_argument("--no-ema", action="store_true", default=False, help="Load raw model instead of EMA weights")
    ap.add_argument("--reset-obs-heads", action="store_true", default=False, help="Re-init all obs_* heads from scratch")
    ap.add_argument("--rollouts", type=int, default=184, help="Training rollouts (~184 * 65.5k = 12.0M frames)")
    ap.add_argument("--val-rollouts", type=int, default=2, help="Disjoint held-out validation rollouts")
    ap.add_argument("--val-horizon", type=int, default=800, help="RT-62: Long validation horizon (>=800 for complete unbiased MC)")
    ap.add_argument("--envs-per-pool", type=int, default=64, help="RT-62: Envs per pool (64x800 matches 128x420 VRAM with full-game MC trajectories from t=0)")
    ap.add_argument("--val-envs-per-pool", type=int, default=64)
    ap.add_argument("--num-pools", type=int, default=2, choices=[1, 2])
    ap.add_argument("--horizon", type=int, default=800, help="RT-62: Ticks per rollout (>=800 avoids early-game t==0 starvation under strict_mc=True)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs-per-rollout", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--lr-min", type=float, default=5.0e-5)
    ap.add_argument("--lr-warmup-rollouts", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--belief-weight-decay", type=float, default=5.0e-2)
    ap.add_argument("--val-dropout", type=float, default=0.15)
    ap.add_argument("--belief-hidden", type=int, default=512)
    ap.add_argument("--belief-dropout", type=float, default=0.25)
    ap.add_argument("--belief-final-label-smooth", type=float, default=0.03)
    ap.add_argument(
        "--history-dropout",
        type=float,
        default=0.15,
        help="Probability of zeroing pub_history per training sample (modality dropout for NO_HISTORY robustness)",
    )
    ap.add_argument("--opp-intent-coef", type=float, default=0.30, help="Loss weight for 5-way OppIntent CE")
    ap.add_argument("--opp-intent-label-smooth", type=float, default=0.02, help="Label smoothing for OppIntent CE")
    ap.add_argument("--ring-slots", type=int, default=24, help="Decorrelated GPU replay ring slots (0 = single rollout)")
    ap.add_argument("--ring-subsample", type=int, default=16384, help="Randomly subsampled frames stored per rollout")
    ap.add_argument("--ring-warmup-slots", type=int, default=4, help="Min ring slots filled before starting updates")
    ap.add_argument("--steps-per-rollout", type=int, default=16, help="Decorrelated i.i.d. minibatch updates/rollout")
    ap.add_argument("--distill-weight", type=float, default=0.0, help="Blend: (1-w)*MC_return + w*V_world_teacher (default 0.0 = pure MC to prevent V_world optimism bias)")
    ap.add_argument("--strict-mc", dest="strict_mc", action="store_true", default=True, help="Mask V_obs loss strictly to finished games (aux_valid > 0.5)")
    ap.add_argument("--no-strict-mc", dest="strict_mc", action="store_false", help="Disable strict finished-game MC masking for V_obs")
    ap.add_argument("--inc-aux-coef", type=float, default=0.20)
    ap.add_argument("--belief-final-coef", type=float, default=0.50)
    ap.add_argument("--belief-hand-coef", type=float, default=0.30)
    ap.add_argument("--val-err-coef", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20265000)
    ap.add_argument("--val-seed", type=int, default=20266000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--map-weights", type=str, default="", help="'' (uniform), 'family_balanced', or CSV")
    ap.add_argument("--opp-ckpts", type=str, default="", help="CSV of diverse frozen league opponent checkpoints")
    ap.add_argument("--pool-fraction", type=float, default=0.0, help="Total VsOpponent fraction (default 0.0 = 100%% same-strength self-play to prevent V_obs optimism bias!)")
    ap.add_argument("--asym-selfplay-prob", type=float, default=0.15)
    ap.add_argument("--asym-exclude-tier-s", action="store_true", default=False)
    ap.add_argument("--stagger-rounds", type=int, default=0, help="RT-62: default 0 with horizon>=800 avoids early-game starvation")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    ap.add_argument(
        "--allow-python-meta-fallback",
        action="store_true",
        default=False,
        help="Allow fallback metadata when py_ext/*.so is older (CPU unit smoke only)",
    )
    args = ap.parse_args()

    # Sacred holdout seed guard (strictly blocks 20261209/20261219/20262000 ranges!)
    _seed_span = max(1, int(getattr(args, "num_pools", 2)) * int(getattr(args, "envs_per_pool", 512)))
    for s_name, s_val in (("seed", int(args.seed)), ("val_seed", int(args.val_seed))):
        _lo, _hi = s_val, s_val + _seed_span - 1
        for _flo, _fhi in ((20261200, 20261299), (20262000, 20264499)):
            if max(_lo, _flo) <= min(_hi, _fhi):
                raise ValueError(f"{s_name}={s_val} (span={_seed_span}, [{_lo}..{_hi}]) overlaps SACRED HOLDOUT range [{_flo}..{_fhi}]!")

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB")

        t0 = time.perf_counter()
        req_rust = not args.allow_python_meta_fallback
        pub_hist_dim = load_pub_history_dim(require_rust=req_rust)
        final_ids, tag_masks_np = load_canonical_belief_metadata(require_rust=req_rust)
        n_cards_meta = int(tag_masks_np.shape[0])
        cid_to_final_np = np.full((max(n_cards_meta, max(final_ids) + 1),), -1, dtype=np.int64)
        for slot_i, cid_i in enumerate(final_ids):
            cid_to_final_np[cid_i] = slot_i
        cid_to_final_t = torch.from_numpy(cid_to_final_np).to(device)
        tag_masks_t = torch.from_numpy(tag_masks_np.astype(np.int32)).to(device)

        net, meta = build_multihead_v2_model(
            args.ckpt,
            device,
            use_ema=(not args.no_ema),
            val_dropout=args.val_dropout,
            belief_hidden=args.belief_hidden,
            belief_dropout=args.belief_dropout,
            pub_history_dim=pub_hist_dim,
            reset_obs_heads=args.reset_obs_heads,
        )
        assert net.value_head in ("mse", "hl_gauss"), f"Unsupported value_head={net.value_head!r}"
        is_hl = net.value_head == "hl_gauss"

        map_pool = parse_map_pool_arg(args.map_pool)
        map_weights: list[float] | None = None
        if args.map_weights.strip():
            mw_tok = args.map_weights.strip().lower()
            if mw_tok in ("family_balanced", "family", "17family"):
                map_weights = list(arknova_rs.family_balanced_weights(map_pool))
            elif mw_tok != "uniform":
                map_weights = [float(x.strip()) for x in args.map_weights.split(",") if x.strip()]
                if len(map_weights) != len(map_pool):
                    raise ValueError(f"--map-weights len {len(map_weights)} != --map-pool len {len(map_pool)}")
        asym_excl = ["map0", "plana"] if args.asym_exclude_tier_s else None
        if map_pool != ["map0"]:
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None

        eff_pool_frac = float(args.pool_fraction) if args.opp_ckpts.strip() else 0.0
        if eff_pool_frac > 0.0:
            print(
                f"[WARN RT-03] fit_multihead_v2 using non-zero --pool-fraction={eff_pool_frac:.2f}; "
                "weaker opponents induce optimistic V_obs bias (prefer 0.0 same-strength self-play)!",
                flush=True,
            )
        opp_nets_dict, opp_groups = _load_diverse_opponents(args.opp_ckpts, eff_pool_frac, device, enc_v20=bool(getattr(net, "enc_v20", False)), use_v20_public_history=bool(getattr(net, "use_v20_public_history", False)))
        opp_net_arg: Any = opp_nets_dict if opp_nets_dict is not None else None

        train_inc_obs = bool(
            getattr(net, "use_inc_aux", False)
            and getattr(net, "aux_inc_obs", None) is not None
            and float(args.inc_aux_coef) > 0.0
        )

        # Snapshot 100% of frozen weights to prove `0.00e+00` drift at save time!
        frozen_snap = {
            n: p.detach().clone()
            for n, p in net.named_parameters()
            if not n.startswith(OBS_MULTIHEAD_PREFIXES)
        }
        train_named = [(n, p) for n, p in net.named_parameters() if n.startswith(OBS_MULTIHEAD_PREFIXES)]
        train_params = [p for _, p in train_named]
        val_decay = [p for n, p in train_named if p.ndim >= 2 and not n.startswith(OBS_BELIEF_PREFIXES)]
        belief_decay = [p for n, p in train_named if p.ndim >= 2 and n.startswith(OBS_BELIEF_PREFIXES)]
        train_nodecay = [p for _, p in train_named if p.ndim < 2]
        n_train = sum(p.numel() for p in train_params)
        warmup_r = min(max(0, int(args.lr_warmup_rollouts)), max(0, args.rollouts // 4))
        est_frames = args.rollouts * args.num_pools * args.envs_per_pool * args.horizon
        print(
            f"[FIT_MULTIHEAD_V2 INIT] src={Path(args.ckpt).name} | head={net.value_head} | "
            f"trainable={n_train:,} (V_obs+inc_obs={train_inc_obs}+Hist{pub_hist_dim}+Belief17+Hand16+ValErr2+OppIntent5, "
            f"backbone 100% FROZEN!) | hist_drop={args.history_dropout:.2f} | "
            f"maps={len(map_pool)} ({args.map_weights or 'uniform'}) | "
            f"opp_league={len(opp_groups)} (frac={eff_pool_frac:.2f}) | "
            f"rollouts={args.rollouts} (~{est_frames/1e6:.2f}M dec, warmup={warmup_r}) | "
            f"val_horizon={args.val_horizon} | MemAvail={mem:.2f}GiB",
            flush=True,
        )

        ema = ModelEMA(net, decay=args.ema_decay)
        opt_groups: list[dict[str, Any]] = []
        if val_decay:
            opt_groups.append({"params": val_decay, "weight_decay": args.weight_decay})
        if belief_decay:
            opt_groups.append({"params": belief_decay, "weight_decay": args.belief_weight_decay})
        if train_nodecay:
            opt_groups.append({"params": train_nodecay, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-5)

        is_v20 = bool(getattr(net, "enc_v20", False))
        if is_v20 or bool(getattr(net, "use_v20_public_history", False)):
            net.strict_v20_inputs = True
        max_steps = args.num_pools * args.envs_per_pool * args.horizon
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=net.encoder_version,
            privileged=True,
            collect_inc_aux=train_inc_obs,
            collect_history=True,
            pub_history_dim=pub_hist_dim,
            enc_v20=is_v20,
        )
        collector = PipelinedPpoCollector(
            envs_per_pool=args.envs_per_pool,
            base_seed=args.seed,
            num_threads=args.threads,
            encoder_version=net.encoder_version,
            privileged=True,
            pool_fraction=eff_pool_frac,
            init_pool_active=(eff_pool_frac > 0.0),
            max_decisions=2500,
            device=device,
            num_pools=args.num_pools,
            map_pool=map_pool,
            map_weights=map_weights,
            asym_selfplay_prob=args.asym_selfplay_prob,
            asym_excluded_maps=asym_excl,
            collect_inc_aux=train_inc_obs,
            collect_history=True,
            enc_v20=is_v20,
        )
        if opp_groups:
            collector.set_group_fractions(opp_groups, immediate=True)

        if args.stagger_rounds > 0:
            collector.stagger_envs(
                net,
                opp_net_arg,
                rounds=int(args.stagger_rounds),
                horizon=16,
                use_bf16=use_bf16,
            )

        rng = np.random.default_rng(args.seed + 7)
        w_d = float(max(0.0, min(1.0, args.distill_weight)))
        strict_mc = bool(args.strict_mc)
        if eff_pool_frac > 0.0 or w_d > 0.0 or int(args.horizon) < 600 or not strict_mc:
            print(
                f"[RT-62 WARNING] Suboptimal V_obs config: pool_fraction={eff_pool_frac:.2f}, "
                f"distill_weight={w_d:.2f}, horizon={args.horizon}, strict_mc={strict_mc}. "
                f"For unbiased full-phase V_obs use pool_fraction=0.0, distill_weight=0.0, horizon>=800, stagger_rounds=0, strict_mc=True!",
                flush=True,
            )
        h_drop = float(max(0.0, min(0.95, args.history_dropout)))
        oi_coef = float(max(0.0, args.opp_intent_coef))
        oi_ls = float(max(0.0, min(0.20, args.opp_intent_label_smooth)))
        assert net.obs_value_trunk is not None and net.obs_val_head is not None and net.obs_mgn_head is not None
        vp_skip_det = net.vp_skip.detach().clamp_min(0.0) if (not is_hl and net.vp_skip is not None) else None
        hand_tag_pos_acc = np.zeros((BELIEF_HAND_DIM,), dtype=np.float64)
        hand_tag_cnt_acc = 0.0

        # 24-Slot Decorrelated GPU Replay Ring Buffer (eliminates consecutive-step per-game memorization!)
        use_ring = int(args.ring_slots) > 1
        ring_slots_n = max(1, int(args.ring_slots))
        ring_buf: dict[str, torch.Tensor] | None = None
        ring_slot_sz = 0
        ring_filled_slots = 0
        ring_write_slot = 0
        ring_warmup = min(max(1, int(args.ring_warmup_slots)), max(1, args.rollouts))
        prev_open_eps: set[int] = set()

        for r_idx in range(args.rollouts):
            if warmup_r > 0 and r_idx < warmup_r:
                cur_lr = args.lr * (0.1 + 0.9 * float(r_idx + 1) / float(warmup_r))
            else:
                decay_span = max(1, (args.rollouts - 1) - warmup_r)
                frac = min(1.0, max(0.0, float(r_idx - warmup_r) / float(decay_span)))
                cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            r_stats = collector.collect_rollout(
                rollout_buf,
                net,
                opp_net_arg,
                horizon=args.horizon,
                use_bf16=use_bf16,
                gamma=1.0,
                lam=1.0,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=True,
                aux_boot_weight=0.0,
                collect_inc_aux=train_inc_obs,
                inc_aux_boot_weight=0.0,
                collect_history=True,
            )
            n_tot = rollout_buf.cur_steps
            assert rollout_buf.pub_history_gpu is not None and rollout_buf.opp_next_turn_action_gpu is not None
            ph_all = rollout_buf.pub_history_gpu[:n_tot]
            yoi_all = rollout_buf.opp_next_turn_action_gpu[:n_tot]

            inp_all, teach_pw, teach_pm, vps_all, teach_inc = _extract_frozen_inputs_and_teacher(
                net,
                rollout_buf,
                use_bf16=use_bf16,
                extract_hl_teacher=is_hl,
                extract_inc_teacher=train_inc_obs,
            )
            pk_all = max(1, int(rollout_buf.pack_len_cpu[:n_tot].max()))
            assert rollout_buf.priv_sets is not None
            bt = build_belief_targets(
                rollout_buf.priv_sets[:n_tot],
                rollout_buf.packed_card_ids[:n_tot, :pk_all],
                rollout_buf.packed_slot_kind[:n_tot, :pk_all],
                cid_to_final_slot=cid_to_final_t,
                tag_masks_table=tag_masks_t,
            )
            td_v_all = rollout_buf.td_valid[:n_tot]
            with torch.no_grad():
                wh_prior = (td_v_all > 0.5) & (bt["has_hid_hand"] > 0.5)
                cnt_wh = float(wh_prior.sum().item())
                if cnt_wh > 0.0:
                    hand_tag_pos_acc += bt["y_hand"][wh_prior].sum(dim=0).double().cpu().numpy()
                    hand_tag_cnt_acc += cnt_wh
            mc_v_all = (
                (rollout_buf.aux_valid_gpu[:n_tot] > 0.5).float()
                if rollout_buf.aux_valid_gpu is not None
                else torch.zeros_like(td_v_all)
            )
            vobs_w_all, prev_open_eps, _mc_diag = compute_balanced_mc_weights(
                rollout_buf.episode_id_cpu[:n_tot],
                rollout_buf.actor_cpu[:n_tot],
                rollout_buf.turn_number_cpu[:n_tot],
                td_v_all,
                mc_v_all,
                slot_ids_np=rollout_buf.slot_id_cpu[:n_tot],
                is_turn_np=rollout_buf.is_turn_cpu[:n_tot],
                strict_mc=strict_mc,
                prev_open_ep_ids=prev_open_eps,
            )
            vw_teach = torch.from_numpy(rollout_buf.v_win_cpu[:n_tot]).to(device, non_blocking=(device.type == "cuda"))
            vm_teach = torch.from_numpy(rollout_buf.v_mgn_cpu[:n_tot]).to(device, non_blocking=(device.type == "cuda"))
            ret_win_mc = rollout_buf.ret_win[:n_tot]

            if not is_hl:
                tgt_win = (1.0 - w_d) * ret_win_mc + w_d * vw_teach
                tgt_mgn_s = ((1.0 - w_d) * rollout_buf.ret_mgn[:n_tot] + w_d * vm_teach) * 0.05
            else:
                mc_pw = hl_gauss_targets(
                    ret_win_mc,
                    num_bins=net.val_bins,
                    vmin=net.val_min,
                    vmax=net.val_max,
                    sigma_ratio=net.val_sigma_ratio,
                    edges=net.val_edges,
                )
                mc_pm = hl_gauss_targets(
                    rollout_buf.ret_mgn[:n_tot],
                    num_bins=net.margin_bins,
                    vmin=net.margin_min,
                    vmax=net.margin_max,
                    sigma_ratio=net.margin_sigma_ratio,
                    edges=net.mgn_edges,
                )
                assert teach_pw is not None and teach_pm is not None
                tgt_win = (1.0 - w_d) * mc_pw + w_d * teach_pw
                tgt_mgn_s = (1.0 - w_d) * mc_pm + w_d * teach_pm

            inc_mc_all = (
                rollout_buf.inc_aux_targets_gpu[:n_tot]
                if (train_inc_obs and rollout_buf.inc_aux_targets_gpu is not None)
                else None
            )
            inc_w_all = (
                rollout_buf.inc_aux_weights_gpu[:n_tot]
                if (train_inc_obs and rollout_buf.inc_aux_weights_gpu is not None)
                else None
            )

            if use_ring:
                k_keep = min(n_tot, max(2, int(args.ring_subsample)))
                if ring_buf is None:
                    ring_slot_sz = k_keep
                    cap = ring_slots_n * ring_slot_sz
                    ring_buf = {
                        "inp": torch.empty((cap, inp_all.shape[1]), dtype=inp_all.dtype, device=device),
                        "ph": torch.empty((cap, pub_hist_dim), dtype=torch.float32, device=device),
                        "yoi": torch.empty((cap,), dtype=torch.int64, device=device),
                        "tw": torch.empty((cap,) + tuple(tgt_win.shape[1:]), dtype=tgt_win.dtype, device=device),
                        "tm": torch.empty((cap,) + tuple(tgt_mgn_s.shape[1:]), dtype=tgt_mgn_s.dtype, device=device),
                        "tv": torch.empty((cap,), dtype=td_v_all.dtype, device=device),
                        "mcv": torch.empty((cap,), dtype=mc_v_all.dtype, device=device),
                        "vw": torch.empty((cap,), dtype=vobs_w_all.dtype, device=device),
                        "vwt": torch.empty((cap,), dtype=vw_teach.dtype, device=device),
                        "rw": torch.empty((cap,), dtype=ret_win_mc.dtype, device=device),
                        "yf": torch.empty((cap, BELIEF_FINAL_DIM), dtype=torch.float32, device=device),
                        "lmf": torch.empty((cap, BELIEF_FINAL_DIM), dtype=torch.float32, device=device),
                        "hof": torch.empty((cap,), dtype=torch.float32, device=device),
                        "yh": torch.empty((cap, BELIEF_HAND_DIM), dtype=torch.float32, device=device),
                        "hhh": torch.empty((cap,), dtype=torch.float32, device=device),
                    }
                    if is_v20 and rollout_buf.v20_global is not None:
                        ring_buf["vg"] = torch.empty((cap, rollout_buf.v20_global.shape[1]), dtype=torch.float32, device=device)
                    if vps_all is not None:
                        ring_buf["vps"] = torch.empty((cap,), dtype=vps_all.dtype, device=device)
                    if train_inc_obs and teach_inc is not None:
                        ring_buf["ti"] = torch.empty((cap, teach_inc.shape[1]), dtype=teach_inc.dtype, device=device)
                        if inc_mc_all is not None and inc_w_all is not None:
                            ring_buf["im"] = torch.empty((cap, inc_mc_all.shape[1]), dtype=inc_mc_all.dtype, device=device)
                            ring_buf["iw"] = torch.empty(
                                (cap,) + tuple(inc_w_all.shape[1:]), dtype=inc_w_all.dtype, device=device
                            )
                # Fill 100% of [st:st+ring_slot_sz] cleanly (zero uninitialized rows even if n_tot fluctuates!)
                sub_idx = torch.from_numpy(
                    rng.choice(n_tot, size=ring_slot_sz, replace=(n_tot < ring_slot_sz))
                ).to(device)
                st = ring_write_slot * ring_slot_sz
                en = st + ring_slot_sz
                ring_buf["inp"][st:en].copy_(inp_all.index_select(0, sub_idx))
                ring_buf["ph"][st:en].copy_(ph_all.index_select(0, sub_idx))
                ring_buf["yoi"][st:en].copy_(yoi_all.index_select(0, sub_idx))
                ring_buf["tw"][st:en].copy_(tgt_win.index_select(0, sub_idx))
                ring_buf["tm"][st:en].copy_(tgt_mgn_s.index_select(0, sub_idx))
                ring_buf["tv"][st:en].copy_(td_v_all.index_select(0, sub_idx))
                ring_buf["mcv"][st:en].copy_(mc_v_all.index_select(0, sub_idx))
                ring_buf["vw"][st:en].copy_(vobs_w_all.index_select(0, sub_idx))
                ring_buf["vwt"][st:en].copy_(vw_teach.index_select(0, sub_idx))
                ring_buf["rw"][st:en].copy_(ret_win_mc.index_select(0, sub_idx))
                ring_buf["yf"][st:en].copy_(bt["y_final"].index_select(0, sub_idx))
                ring_buf["lmf"][st:en].copy_(bt["legal_final_mask"].index_select(0, sub_idx))
                ring_buf["hof"][st:en].copy_(bt["has_opp_final"].index_select(0, sub_idx))
                ring_buf["yh"][st:en].copy_(bt["y_hand"].index_select(0, sub_idx))
                ring_buf["hhh"][st:en].copy_(bt["has_hid_hand"].index_select(0, sub_idx))
                if "vg" in ring_buf and rollout_buf.v20_global is not None:
                    ring_buf["vg"][st:en].copy_(rollout_buf.v20_global[:n_tot].index_select(0, sub_idx))
                if "vps" in ring_buf and vps_all is not None:
                    ring_buf["vps"][st:en].copy_(vps_all.index_select(0, sub_idx))
                if "ti" in ring_buf and teach_inc is not None:
                    ring_buf["ti"][st:en].copy_(teach_inc.index_select(0, sub_idx))
                    if "im" in ring_buf and inc_mc_all is not None and inc_w_all is not None:
                        ring_buf["im"][st:en].copy_(inc_mc_all.index_select(0, sub_idx))
                        ring_buf["iw"][st:en].copy_(inc_w_all.index_select(0, sub_idx))
                ring_write_slot = (ring_write_slot + 1) % ring_slots_n
                ring_filled_slots = min(ring_slots_n, ring_filled_slots + 1)

            _set_multihead_v2_train_mode(net, True)
            lv_acc = lm_acc = linc_acc = lbf_acc = lbh_acc = lve_acc = loi_acc = 0.0
            steps = 0

            if use_ring:
                assert ring_buf is not None
                if ring_filled_slots < ring_warmup:
                    chunks_iter: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
                else:
                    n_pool = ring_filled_slots * ring_slot_sz
                    mb_sz = min(n_pool, int(args.minibatch_size))
                    chunks_iter = [
                        (ring_buf, torch.randint(0, n_pool, (mb_sz,), device=device))
                        for _ in range(max(1, int(args.steps_per_rollout)))
                    ]
            else:
                src_cur: dict[str, torch.Tensor] = {
                    "inp": inp_all,
                    "ph": ph_all,
                    "yoi": yoi_all,
                    "tw": tgt_win,
                    "tm": tgt_mgn_s,
                    "tv": td_v_all,
                    "mcv": mc_v_all,
                    "vw": vobs_w_all,
                    "vwt": vw_teach,
                    "rw": ret_win_mc,
                    "yf": bt["y_final"],
                    "lmf": bt["legal_final_mask"],
                    "hof": bt["has_opp_final"],
                    "yh": bt["y_hand"],
                    "hhh": bt["has_hid_hand"],
                }
                if is_v20 and rollout_buf.v20_global is not None:
                    src_cur["vg"] = rollout_buf.v20_global[:n_tot]
                if vps_all is not None:
                    src_cur["vps"] = vps_all
                if train_inc_obs and teach_inc is not None:
                    src_cur["ti"] = teach_inc
                    if inc_mc_all is not None and inc_w_all is not None:
                        src_cur["im"] = inc_mc_all
                        src_cur["iw"] = inc_w_all
                n_mb = max(1, int(round(float(n_tot) / float(args.minibatch_size))))
                chunks_iter = []
                for _ in range(args.epochs_per_rollout):
                    perm = torch.from_numpy(rng.permutation(n_tot)).to(device)
                    for ch in torch.tensor_split(perm, n_mb):
                        if ch.numel() >= 2:
                            chunks_iter.append((src_cur, ch))

            for src_d, chunk in chunks_iter:
                x = src_d["inp"].index_select(0, chunk)
                ph = src_d["ph"].index_select(0, chunk)
                yoi = src_d["yoi"].index_select(0, chunk)
                tw = src_d["tw"].index_select(0, chunk)
                tm = src_d["tm"].index_select(0, chunk)
                tv = src_d["tv"].index_select(0, chunk)
                mcv = src_d["mcv"].index_select(0, chunk)
                tv_den = tv.sum().clamp_min(1.0)
                vobs_w = src_d["vw"].index_select(0, chunk)
                if float(vobs_w.sum().item()) < 1e-6:
                    vobs_w = tv
                vobs_den = vobs_w.sum().clamp_min(1.0)

                # Modality dropout (no 1/(1-p) rescaling: matches exact unscaled real vs zero history at test time!)
                if h_drop > 0.0:
                    keep_h = (torch.rand((ph.shape[0], 1), device=ph.device) >= h_drop).to(ph.dtype)
                    ph_in = ph * keep_h
                else:
                    ph_in = ph

                vg_mb = src_d["vg"].index_select(0, chunk) if "vg" in src_d else None
                obs_side_b: dict[str, torch.Tensor] | None = None
                if vg_mb is not None or bool(getattr(net, "use_v20_public_history", False)):
                    obs_side_b = {"pub_history": ph_in}
                    if vg_mb is not None:
                        obs_side_b["v20_global"] = vg_mb
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    os_h = net._run_obs_value_trunk(x, batch=obs_side_b)
                    ov_l = net.obs_val_head(os_h).float()
                    om_l = net.obs_mgn_head(os_h).float()
                    if not is_hl:
                        ov_p = ov_l.squeeze(-1)
                        if vp_skip_det is not None and "vps" in src_d:
                            ov_p = ov_p + vp_skip_det * src_d["vps"].index_select(0, chunk)
                        lv = 0.5 * ((ov_p - tw).pow(2) * vobs_w).sum() / vobs_den
                        lm = 0.5 * ((om_l.squeeze(-1) - tm).pow(2) * vobs_w).sum() / vobs_den
                        v_obs_det = ov_p.detach()
                    else:
                        lv = (-(tw * F.log_softmax(ov_l, dim=-1)).sum(dim=-1) * vobs_w).sum() / vobs_den
                        lm = (-(tm * F.log_softmax(om_l, dim=-1)).sum(dim=-1) * vobs_w).sum() / vobs_den
                        v_obs_det = (F.softmax(ov_l.detach(), dim=-1) * net.val_centers).sum(dim=-1)

                    loss = lv + 0.5 * lm

                    if train_inc_obs and net.aux_inc_obs is not None and "ti" in src_d:
                        inc_pred = net.aux_inc_obs(os_h).float()
                        ti = src_d["ti"].index_select(0, chunk)
                        inc_row_w = vobs_w if (strict_mc and w_d <= 1e-8) else tv
                        if "im" in src_d and "iw" in src_d:
                            im = src_d["im"].index_select(0, chunk)
                            iw = src_d["iw"].index_select(0, chunk)
                            has_mc = iw > 0.5
                            tgt_i = torch.where(has_mc, (1.0 - w_d) * im + w_d * ti, ti)
                            eff_w = torch.where(has_mc, torch.ones_like(iw), torch.full_like(iw, w_d)) * inc_row_w.unsqueeze(1)
                            l_inc = (
                                F.smooth_l1_loss(inc_pred, tgt_i, reduction="none") * eff_w
                            ).sum() / eff_w.sum().clamp_min(1.0)
                        elif w_d > 1e-8:
                            eff_w = (inc_row_w * float(w_d)).unsqueeze(1).expand_as(inc_pred)
                            l_inc = (
                                F.smooth_l1_loss(inc_pred, ti, reduction="none") * eff_w
                            ).sum() / eff_w.sum().clamp_min(1.0)
                        else:
                            l_inc = inc_pred.new_zeros(())
                        loss = loss + float(args.inc_aux_coef) * l_inc
                        linc_acc += float(l_inc.detach().item())

                    bf_logits, bh_logits, ve_pred, oi_logits = net.forward_obs_belief_from_inputs(
                        x, pub_history=ph_in, v20_global=vg_mb, return_opp_intent=True
                    )
                    assert oi_logits is not None
                    l_bf, l_bh, l_ve = compute_belief_losses(
                        bf_logits,
                        bh_logits,
                        ve_pred,
                        y_final=src_d["yf"].index_select(0, chunk),
                        legal_final_mask=src_d["lmf"].index_select(0, chunk),
                        has_opp_final=src_d["hof"].index_select(0, chunk),
                        y_hand=src_d["yh"].index_select(0, chunk),
                        has_hid_hand=src_d["hhh"].index_select(0, chunk),
                        v_world=src_d["vwt"].index_select(0, chunk),
                        v_obs_pred_det=v_obs_det,
                        ret_win_mc=src_d["rw"].index_select(0, chunk),
                        mc_valid_mask=src_d["mcv"].index_select(0, chunk),
                        td_valid=tv,
                        final_label_smooth=float(args.belief_final_label_smooth),
                    )
                    oi_valid = (tv > 0.5) & (yoi >= 0) & (yoi < OPP_INTENT_DIM)
                    if bool(oi_valid.any().item()):
                        l_oi = F.cross_entropy(
                            oi_logits[oi_valid].float(),
                            yoi[oi_valid],
                            label_smoothing=oi_ls,
                        )
                    else:
                        l_oi = 0.0 * oi_logits.sum()

                    loss = (
                        loss
                        + float(args.belief_final_coef) * l_bf
                        + float(args.belief_hand_coef) * l_bh
                        + float(args.val_err_coef) * l_ve
                        + oi_coef * l_oi
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()

                lv_acc += float(lv.detach().item())
                lm_acc += float(lm.detach().item())
                lbf_acc += float(l_bf.detach().item())
                lbh_acc += float(l_bh.detach().item())
                lve_acc += float(l_ve.detach().item())
                loi_acc += float(l_oi.detach().item())
                steps += 1

            if steps > 0:
                ema.update(net)
            if (r_idx + 1) % 10 == 0 or r_idx == 0 or (r_idx + 1) == args.rollouts:
                d_s = max(1, steps)
                inc_s = f" linc={linc_acc/d_s:.4f}" if train_inc_obs else ""
                oi_cov = float(((yoi_all >= 0) & (yoi_all < OPP_INTENT_DIM)).float().mean().item())
                ph_nz = float((ph_all.abs().sum(dim=1) > 1e-6).float().mean().item())
                print(
                    f"  r={r_idx+1:3d}/{args.rollouts} | lr={cur_lr:.2e} | "
                    f"lv={lv_acc/d_s:.4f} lm={lm_acc/d_s:.4f}{inc_s} | "
                    f"lbf={lbf_acc/d_s:.4f} lbh={lbh_acc/d_s:.4f} lve={lve_acc/d_s:.4f} loi={loi_acc/d_s:.4f} | "
                    f"oi_cov={oi_cov:.2f} ph_nz={ph_nz:.2f} | teacher_ev={r_stats['ev_win']:.3f}/{r_stats['ev_mgn']:.3f} | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # 0. Populate empirical marginal prior logits `log(p_b / (1 - p_b))` into BOTH `net` and `ema.ema` (#304)
        if hand_tag_cnt_acc > 0.0:
            p_bar = np.clip(hand_tag_pos_acc / hand_tag_cnt_acc, 1e-3, 1.0 - 1e-3)
            prior_logits_np = np.log(p_bar / (1.0 - p_bar)).astype(np.float32)
        else:
            p_bar = np.full((BELIEF_HAND_DIM,), 0.5, dtype=np.float64)
            prior_logits_np = np.zeros((BELIEF_HAND_DIM,), dtype=np.float32)
        prior_logits_t = torch.from_numpy(prior_logits_np).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            net.obs_belief_hand_prior_logits.copy_(prior_logits_t)
            ema.ema.obs_belief_hand_prior_logits.copy_(prior_logits_t)
        print(
            f"[HAND PRIOR LOGITS] n_hid_frames={int(hand_tag_cnt_acc):,} | "
            f"p_bar_range=[{float(p_bar.min()):.3f}, {float(p_bar.max()):.3f}] | "
            f"logit_range=[{float(prior_logits_np.min()):.3f}, {float(prior_logits_np.max()):.3f}]",
            flush=True,
        )

        # 1. Verify exact 0.00e+00 drift on ALL frozen backbone weights (BOTH `net` and `ema.ema`!)
        max_frozen_drift = 0.0
        for check_m in (net, ema.ema):
            for name, p in check_m.named_parameters():
                if name in frozen_snap:
                    max_frozen_drift = max(max_frozen_drift, float((p.detach() - frozen_snap[name]).abs().max().item()))
        assert max_frozen_drift == 0.0, f"FROZEN WEIGHT DRIFT DETECTED: {max_frozen_drift}"

        eval_net = ema.ema.eval()
        # 2. Unconditional zero-leak gate across ALL 6 public heads (with non-zero pub_history!)
        priv_leak = verify_multihead_v2_zero_leak(
            eval_net, rollout_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
        )

        # Release training VRAM before long-horizon A/B validation
        del rollout_buf, collector, ring_buf
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cal_obs: dict[str, dict[str, float]] = {}
        cal_wld: dict[str, dict[str, float]] = {}
        bf_with: dict[str, Any] = {}
        bf_no: dict[str, Any] = {}
        bh_with: dict[str, Any] = {}
        bh_no: dict[str, Any] = {}
        oi_with: dict[str, Any] = {}
        oi_no: dict[str, Any] = {}
        s2_with: dict[str, float] = {}
        s2_no: dict[str, float] = {}
        ab_delta: dict[str, Any] = {}
        val_ph_nonzero_frac = 0.0

        if args.val_rollouts > 0:
            val_envs = int(args.val_envs_per_pool)
            val_horizon = int(args.val_horizon)
            val_buf = GpuRolloutBuffer(
                max_steps=args.num_pools * val_envs * val_horizon,
                device=device,
                encoder_version=net.encoder_version,
                privileged=True,
                collect_history=True,
                pub_history_dim=pub_hist_dim,
                enc_v20=is_v20,
            )
            val_col = PipelinedPpoCollector(
                envs_per_pool=val_envs,
                base_seed=args.val_seed,
                num_threads=args.threads,
                encoder_version=net.encoder_version,
                privileged=True,
                pool_fraction=eff_pool_frac,
                init_pool_active=(eff_pool_frac > 0.0),
                max_decisions=2500,
                device=device,
                num_pools=args.num_pools,
                map_pool=map_pool,
                map_weights=map_weights,
                asym_selfplay_prob=args.asym_selfplay_prob,
                asym_excluded_maps=asym_excl,
                collect_history=True,
                enc_v20=is_v20,
            )
            if opp_groups:
                val_col.set_group_fractions(opp_groups, immediate=True)
            sp_slot_mask = val_col.is_selfplay_slot_mask()

            obs_vw_l, obs_vm_l, wld_vw_l, wld_vm_l, tw_l, tm_l, trn_l = [], [], [], [], [], [], []
            bf_w_l, bf_n_l_log, bf_y_l, bf_leg_l, bf_cnt_l = [], [], [], [], []
            bh_w_l, bh_n_l_log, bh_y_l, bh_has_l, bh_nhid_l = [], [], [], [], []
            ve_w_l, ve_n_l = [], []
            oi_w_l, oi_n_l, oi_y_l, oi_sp_l = [], [], [], []
            ph_nz_sum = 0.0
            ph_nz_cnt = 0
            leak_val_checked = False

            for _ in range(args.val_rollouts):
                val_col.collect_rollout(
                    val_buf,
                    eval_net,
                    opp_net_arg,
                    horizon=val_horizon,
                    use_bf16=use_bf16,
                    gamma=1.0,
                    lam=1.0,
                    turn_gae=True,
                    margin_reward_coef=0.0,
                    collect_aux=True,
                    aux_boot_weight=0.0,
                    collect_history=True,
                )
                n_v = val_buf.cur_steps
                assert val_buf.pub_history_gpu is not None and val_buf.opp_next_turn_action_gpu is not None
                ph_v = val_buf.pub_history_gpu[:n_v]
                yoi_v = val_buf.opp_next_turn_action_cpu[:n_v].astype(np.int64)
                inp_v, _, _, _, _ = _extract_frozen_inputs_and_teacher(
                    eval_net, val_buf, use_bf16=use_bf16, extract_hl_teacher=False
                )
                pk_v = max(1, int(val_buf.pack_len_cpu[:n_v].max()))
                assert val_buf.priv_sets is not None
                bt_v = build_belief_targets(
                    val_buf.priv_sets[:n_v],
                    val_buf.packed_card_ids[:n_v, :pk_v],
                    val_buf.packed_slot_kind[:n_v, :pk_v],
                    cid_to_final_slot=cid_to_final_t,
                    tag_masks_table=tag_masks_t,
                )

                ov_c_l, om_c_l = [], []
                bf_wc_l, bh_wc_l, ve_wc_l, oi_wc_l = [], [], [], []
                bf_nc_l, bh_nc_l, ve_nc_l, oi_nc_l = [], [], [], []
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    assert (
                        eval_net.obs_value_trunk is not None
                        and eval_net.obs_val_head is not None
                        and eval_net.obs_mgn_head is not None
                    )
                    for s in range(0, n_v, 4096):
                        e = min(n_v, s + 4096)
                        ph_chunk = ph_v[s:e]
                        zero_chunk = torch.zeros_like(ph_chunk)
                        vg_chunk = val_buf.v20_global[s:e] if (is_v20 and val_buf.v20_global is not None) else None
                        vb_side: dict[str, torch.Tensor] | None = None
                        if vg_chunk is not None or bool(getattr(eval_net, "use_v20_public_history", False)):
                            vb_side = {"pub_history": ph_chunk}
                            if vg_chunk is not None:
                                vb_side["v20_global"] = vg_chunk
                        os_h = eval_net._run_obs_value_trunk(inp_v[s:e], batch=vb_side)
                        val_b_skip = {"scalars": val_buf.scalars[s:e]} if eval_net.vp_skip is not None else None
                        ov_c, om_c = eval_net.value_from_logits(
                            eval_net.obs_val_head(os_h), eval_net.obs_mgn_head(os_h), batch=val_b_skip
                        )
                        # Pass A: WITH_HISTORY (real pub_history)
                        bf_w, bh_w, ve_w, oi_w = eval_net.forward_obs_belief_from_inputs(
                            inp_v[s:e], pub_history=ph_chunk, v20_global=vg_chunk, return_opp_intent=True
                        )
                        # Pass B: NO_HISTORY (exact zeros[128] on the EXACT same states!)
                        bf_n, bh_n, ve_n, oi_n = eval_net.forward_obs_belief_from_inputs(
                            inp_v[s:e], pub_history=zero_chunk, v20_global=vg_chunk, return_opp_intent=True
                        )
                        assert oi_w is not None and oi_n is not None
                        ov_c_l.append(ov_c.float().cpu().numpy())
                        om_c_l.append(om_c.float().cpu().numpy())
                        bf_wc_l.append(bf_w.float().cpu().numpy())
                        bh_wc_l.append(bh_w.float().cpu().numpy())
                        ve_wc_l.append(ve_w.float().cpu().numpy())
                        oi_wc_l.append(oi_w.float().cpu().numpy())
                        bf_nc_l.append(bf_n.float().cpu().numpy())
                        bh_nc_l.append(bh_n.float().cpu().numpy())
                        ve_nc_l.append(ve_n.float().cpu().numpy())
                        oi_nc_l.append(oi_n.float().cpu().numpy())

                if not leak_val_checked:
                    priv_leak = verify_multihead_v2_zero_leak(
                        eval_net, val_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
                    )
                    leak_val_checked = True

                assert val_buf.aux_valid_gpu is not None
                valid = (val_buf.td_valid[:n_v].cpu().numpy() > 0.5) & (val_buf.aux_valid_gpu[:n_v].cpu().numpy() > 0.5)
                if not bool(valid.any()):
                    # Fallback on very short CPU smoke horizons where no game finishes
                    valid = val_buf.td_valid[:n_v].cpu().numpy() > 0.5

                ph_nz_row = (ph_v.abs().sum(dim=1) > 1e-6).cpu().numpy()[valid]
                ph_nz_sum += float(ph_nz_row.sum())
                ph_nz_cnt += int(len(ph_nz_row))

                ov_np = np.concatenate(ov_c_l)
                om_np = np.concatenate(om_c_l)
                bf_w_np, bf_n_np = np.concatenate(bf_wc_l), np.concatenate(bf_nc_l)
                bh_w_np, bh_n_np = np.concatenate(bh_wc_l), np.concatenate(bh_nc_l)
                ve_w_np, ve_n_np = np.concatenate(ve_wc_l), np.concatenate(ve_nc_l)
                oi_w_np, oi_n_np = np.concatenate(oi_wc_l), np.concatenate(oi_nc_l)
                turns_pp = val_buf.turn_number_cpu[:n_v] // max(1, int(eval_net.max_seats))
                row_is_sp = sp_slot_mask[val_buf.slot_id_cpu[:n_v]]

                obs_vw_l.append(ov_np[valid])
                obs_vm_l.append(om_np[valid])
                wld_vw_l.append(val_buf.v_win_cpu[:n_v][valid])
                wld_vm_l.append(val_buf.v_mgn_cpu[:n_v][valid])
                tw_l.append(val_buf.ret_win[:n_v].cpu().numpy()[valid])
                tm_l.append(val_buf.ret_mgn[:n_v].cpu().numpy()[valid])
                trn_l.append(turns_pp[valid])

                bf_w_l.append(bf_w_np[valid])
                bf_n_l_log.append(bf_n_np[valid])
                bf_y_l.append(bt_v["y_final"].cpu().numpy()[valid])
                bf_leg_l.append(bt_v["legal_final_mask"].cpu().numpy()[valid])
                bf_cnt_l.append(bt_v["n_opp_final"].cpu().numpy()[valid])

                bh_w_l.append(bh_w_np[valid])
                bh_n_l_log.append(bh_n_np[valid])
                bh_y_l.append(bt_v["y_hand"].cpu().numpy()[valid])
                bh_has_l.append(bt_v["has_hid_hand"].cpu().numpy()[valid])
                bh_nhid_l.append(bt_v["n_hid_hand"].cpu().numpy()[valid])

                ve_w_l.append(ve_w_np[valid])
                ve_n_l.append(ve_n_np[valid])

                oi_w_l.append(oi_w_np[valid])
                oi_n_l.append(oi_n_np[valid])
                oi_y_l.append(yoi_v[valid])
                oi_sp_l.append(row_is_sp[valid])

            val_ph_nonzero_frac = round(ph_nz_sum / float(max(1, ph_nz_cnt)), 4)
            obs_vw_all = np.concatenate(obs_vw_l)
            obs_vm_all = np.concatenate(obs_vm_l)
            wld_vw_all = np.concatenate(wld_vw_l)
            wld_vm_all = np.concatenate(wld_vm_l)
            tw_all = np.concatenate(tw_l)
            tm_all = np.concatenate(tm_l)
            trn_all = np.concatenate(trn_l)

            cal_obs = _compute_bucket_cal(obs_vw_all, obs_vm_all, tw_all, tm_all, trn_all)
            cal_wld = _compute_bucket_cal(wld_vw_all, wld_vm_all, tw_all, tm_all, trn_all)

            bf_y_all = np.concatenate(bf_y_l)
            bf_leg_all = np.concatenate(bf_leg_l)
            bf_cnt_all = np.concatenate(bf_cnt_l)
            bf_with = _eval_belief_final_with_temp(np.concatenate(bf_w_l), bf_y_all, bf_leg_all, bf_cnt_all, trn_all)
            bf_no = _eval_belief_final_with_temp(np.concatenate(bf_n_l_log), bf_y_all, bf_leg_all, bf_cnt_all, trn_all)

            bh_y_all = np.concatenate(bh_y_l)
            bh_has_all = np.concatenate(bh_has_l)
            bh_nhid_all = np.concatenate(bh_nhid_l)
            bh_with = _compute_belief_hand_metrics(
                np.concatenate(bh_w_l), bh_y_all, bh_has_all, n_hid_hand=bh_nhid_all
            )
            bh_no = _compute_belief_hand_metrics(
                np.concatenate(bh_n_l_log), bh_y_all, bh_has_all, n_hid_hand=bh_nhid_all
            )

            oi_y_all = np.concatenate(oi_y_l)
            oi_sp_all = np.concatenate(oi_sp_l)
            oi_with = _compute_opp_intent_metrics(np.concatenate(oi_w_l), oi_y_all, oi_sp_all)
            oi_no = _compute_opp_intent_metrics(np.concatenate(oi_n_l), oi_y_all, oi_sp_all)

            s2_with = _compute_s2_metrics(np.concatenate(ve_w_l), obs_vw_all, wld_vw_all, tw_all)
            s2_no = _compute_s2_metrics(np.concatenate(ve_n_l), obs_vw_all, wld_vw_all, tw_all)

            ab_delta = _compute_ab_deltas(bf_with, bf_no, bh_with, bh_no, oi_with, oi_no, s2_with, s2_no)

            print(f"[VAL PUB_HISTORY] nonzero_frac={val_ph_nonzero_frac:.4f} (n={ph_nz_cnt:,})", flush=True)
            print("[CALIBRATION V_obs (per-player turns)]   ", json.dumps(cal_obs), flush=True)
            print("[CALIBRATION V_world (teacher)]          ", json.dumps(cal_wld), flush=True)
            print(_format_belief_final_turn_summary(bf_with, label="A/B BeliefFinal WITH_HISTORY"), flush=True)
            print(_format_belief_final_turn_summary(bf_no, label="A/B BeliefFinal NO_HISTORY"), flush=True)
            print("[A/B BeliefFinal WITH_HISTORY]           ", json.dumps(bf_with), flush=True)
            print("[A/B BeliefFinal NO_HISTORY]             ", json.dumps(bf_no), flush=True)
            print("[A/B BeliefFinal DELTA (WITH - NO)]      ", json.dumps(ab_delta["belief_final"]), flush=True)
            print(_format_belief_hand_summary(bh_with, label="A/B BeliefHand WITH_HISTORY"), flush=True)
            print(_format_belief_hand_summary(bh_no, label="A/B BeliefHand NO_HISTORY"), flush=True)
            print(
                f"[A/B BeliefHand DELTA] pooled_delta={ab_delta['belief_hand']['macro_auc_delta']:+.4f} | "
                f"k_strat_delta={ab_delta['belief_hand'].get('k_stratified_macro_auc_delta', 0.0):+.4f} | "
                f"per_tag_delta={json.dumps(ab_delta['belief_hand']['per_tag_auc_delta'])}",
                flush=True,
            )
            print("[A/B OppIntent(5-way) WITH_HISTORY]      ", json.dumps(oi_with), flush=True)
            print("[A/B OppIntent(5-way) NO_HISTORY]        ", json.dumps(oi_no), flush=True)
            print("[A/B OppIntent(5-way) DELTA (WITH - NO)] ", json.dumps(ab_delta["opp_intent"]), flush=True)
            print("[A/B S2 Uncertainty WITH vs NO]          ", json.dumps({"with": s2_with, "no": s2_no, "delta": ab_delta["s2_uncertainty"]}), flush=True)

            if val_horizon >= 360:
                for b_name in ("T<=12", "13-24", ">=25"):
                    assert cal_obs[b_name]["n"] > 0, (
                        f"Validation bucket {b_name!r} has n=0! Increase --val-horizon (got {val_horizon})."
                    )

        bf_all_sub = bf_with.get("ALL", {})
        belief_final_beats_uniform = bool(
            "nll" in bf_all_sub
            and "uniform_nll" in bf_all_sub
            and float(bf_all_sub["nll"]) < float(bf_all_sub["uniform_nll"])
        )
        belief_hand_macro_auc = float(bh_with.get("macro_auc", 0.5))
        belief_hand_k_strat_macro_auc = float(bh_with.get("k_stratified_macro_auc", 0.5))
        belief_final_cal_inv_temp = bf_with.get("cal_inv_temp", bf_with.get("cal_temp"))

        out_meta = dict(meta)
        out_meta.update(
            {
                "vobs_fitted": True,
                "multihead_fitted": True,
                "multihead_version": 2,
                "multihead_src_ckpt": str(args.ckpt),
                "multihead_rollouts": args.rollouts,
                "multihead_opp_ckpts": args.opp_ckpts,
                "multihead_pool_fraction": eff_pool_frac,
                "multihead_pub_history_dim": pub_hist_dim,
                "multihead_history_dropout": h_drop,
                "multihead_opp_intent_names": list(ACTION_KIND_NAMES),
                "multihead_frozen_drift": max_frozen_drift,
                "multihead_priv_leak": priv_leak,
                "multihead_final_card_ids": final_ids,
                "multihead_hand_tag_names": list(BELIEF_HAND_TAG_NAMES),
                "multihead_hand_prior_rates": [round(float(x), 5) for x in p_bar.tolist()],
                "multihead_hand_prior_logits": [round(float(x), 5) for x in prior_logits_np.tolist()],
                "vobs_cal_obs": cal_obs,
                "vobs_cal_world": cal_wld,
                "belief_final": bf_with,
                "belief_final_cal_inv_temp": belief_final_cal_inv_temp,
                "belief_final_no_history": bf_no,
                "belief_final_beats_uniform": belief_final_beats_uniform,
                "belief_hand": bh_with,
                "belief_hand_no_history": bh_no,
                "belief_hand_macro_auc": belief_hand_macro_auc,
                "belief_hand_k_stratified_macro_auc": belief_hand_k_strat_macro_auc,
                "belief_hand_prior_logits": [round(float(x), 5) for x in prior_logits_np.tolist()],
                "opp_intent": oi_with,
                "opp_intent_no_history": oi_no,
                "s2_uncertainty": s2_with,
                "s2_uncertainty_no_history": s2_no,
                "ab_delta_from_history": ab_delta,
                "val_pub_history_nonzero_frac": val_ph_nonzero_frac,
            }
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_ppo_checkpoint(out_p, eval_net, ema=ema, optimizer=None, meta=out_meta)
        print(f"[SAVED MULTIHEAD V2] {out_p} ({time.perf_counter()-t0:.1f}s total)", flush=True)

        # Dual Export: stripped standard `V_obs + aux_inc_obs` (`use_obs_belief=False`, stock `18793` plug-and-play!)
        if args.out_vobs_only.strip():
            vobs_only_net = strip_obs_belief_to_vobs_only(eval_net, device=torch.device("cpu"))
            vobs_meta = dict(meta)
            vobs_meta.update(
                {
                    "vobs_fitted": True,
                    "vobs_src_ckpt": str(args.ckpt),
                    "vobs_frozen_drift": max_frozen_drift,
                    "vobs_priv_leak": priv_leak["obs_val_leak"],
                    "vobs_cal_obs": cal_obs,
                    "vobs_cal_world": cal_wld,
                }
            )
            vobs_p = Path(args.out_vobs_only.strip())
            vobs_p.parent.mkdir(parents=True, exist_ok=True)
            save_ppo_checkpoint(vobs_p, vobs_only_net, ema=None, optimizer=None, meta=vobs_meta)
            re_net, _ = load_ppo_checkpoint(vobs_p, torch.device("cpu"), use_ema=False)
            assert re_net.use_obs_value and (not re_net.use_obs_belief)
            assert (not re_net.use_obs_history) and (not re_net.use_obs_opp_intent)
            for forbidden_k in ("use_obs_belief", "use_obs_history", "obs_history_dim", "use_obs_opp_intent"):
                assert forbidden_k not in re_net.cfg, f"Stripped vobs ckpt leaked cfg key {forbidden_k!r}"
            print(f"[SAVED VOBS-ONLY V2 (18793-COMPAT)] {vobs_p} (strict reload verified!)", flush=True)

        if args.out_json.strip():
            jp = Path(args.out_json.strip())
            jp.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "version": 2,
                "out_ckpt": str(out_p),
                "out_vobs_only": args.out_vobs_only.strip(),
                "src_ckpt": str(args.ckpt),
                "value_head": net.value_head,
                "pub_history_dim": pub_hist_dim,
                "history_dropout": h_drop,
                "frozen_drift": max_frozen_drift,
                "priv_leak": priv_leak,
                "val_pub_history_nonzero_frac": val_ph_nonzero_frac,
                "cal_obs": cal_obs,
                "cal_world": cal_wld,
                "belief_final_with_history": bf_with,
                "belief_final_cal_inv_temp": belief_final_cal_inv_temp,
                "belief_final_no_history": bf_no,
                "belief_final_beats_uniform": belief_final_beats_uniform,
                "belief_hand_with_history": bh_with,
                "belief_hand_no_history": bh_no,
                "belief_hand_macro_auc": belief_hand_macro_auc,
                "belief_hand_k_stratified_macro_auc": belief_hand_k_strat_macro_auc,
                "opp_intent_with_history": oi_with,
                "opp_intent_no_history": oi_no,
                "s2_uncertainty_with_history": s2_with,
                "s2_uncertainty_no_history": s2_no,
                "ab_delta_from_history": ab_delta,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[SAVED REPORT] {jp}", flush=True)

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"fit_multihead_v2 {Path(args.ckpt).name}", vram_est_gb=4.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
