#!/usr/bin/env python3
"""Arkos 2.2 ReMix-ExIt Trainer (`train_remix_exit.py`).

Implements all four training phases of the Red-Team-approved Arkos 2.2 paradigm (CB-1, HR-2, HR-3):
  1. `--mode dagger`: Dense DAgger Pre-Warm (`40M-60M` dec, `75% 2.0-5.5B + 15% T_bu_20m + 10% 4.5B`,
     balanced Forward+Reverse KL preserving `ent ~ 0.41`, ZERO split-map conflict hack) for fresh
     `Arkos 2.2-ES` initialization before Gen-0 ExIt (CB-1).
  2. `--mode exit`: Phase B Full-Backbone End-to-End ExIt over sliding-window (`70/30`) compressed/mmap
     `UnifiedSearchSample` shards — KL-regularized Completed-Q `pi_imp` (`--w-pol-fast 0.25` Gen-0 vs
     `0.0` Gen-1+), `V_search` (`51-bin HL-Gauss` or scalar `mse`), `A_Q` centered strictly on `q_root`
     (`cand_q - q_root`, HR-3), `12 inc_aux`, and deal-disjoint `val_dq_gain` / `|d_ent|` / `V_search ECE`.
  3. `--mode ppo`: Phase C Critic-Only Warmup (`20M-30M` dec, `0.0` policy/enc drift) followed by
     Replay-Anchored On-Policy PPO + 2D-RGSC (`max_grad_norm=1.5..2.0`, decaying `Anchor-KL 0.03->0.005`,
     heterogeneous 7-opp anchors `{2.0-5.5B, 4.5B, 3.0B, T_bu_20m, P1-P3}`, `family_balanced -> uniform`,
     and `15%` ExIt replay co-training `V_search + A_Q + pi_imp` so `V_search` never reverts to `V^{pi_0}`).
  4. `--mode consolidate`: Phase D low-LR (`5e-6`, `2` epochs) `V_search + A_Q` consolidation with tight
     policy `Anchor-KL=0.05` and optional pure-MC zero-leak `V_obs_search` fitting.

Hard Invariants:
  - Sacred Holdout `[20261200..20261299]` & `[20262000..20264499]` hard-blocked on all train/dev seeds.
  - NO `--fused-adam` on ROCm/HIP; standard `AdamW(..., fused=False)` enforced.
  - Local RX 9070 defaults (`mb=2048`) keep VRAM `<= 12 GB` and WSL2 host RSS `<= 8-10 GiB` (HR-2).
  - Never modifies or breaks legacy `train_ppo.py` CLI.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
_PY_EXT_DIR = RS_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner
from python.ppo.exit_shards import (
    SlidingWindowShardSampler,
    assert_safe_seed,
    nest_v21_slab_batch,
    get_process_rss_bytes,
)
from python.ppo.fit_vobs import (
    WORD_ACTION_DRAFT,
    WORD_DISCARD_FINAL,
    WORD_SETUP_KEEP,
    _compute_bucket_cal,
    fit_vobs_from_search_shards,
)
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    configure_rocm_sdpa,
    encode,
    hl_gauss_ce_loss,
    hl_gauss_targets,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (
    MixedOpponentOrchestrator,
    PipelinedPpoCollector,
    _collect_model_health_stats,
    _summarize_audits,
    mem_available_gib,
    parse_map_pool_arg,
)

configure_rocm_sdpa()

WORD_UPGRADE = int(encode.WORD_INDEX.get("upgrade", 70))
WORD_UPGRADE_OR_WORKER = int(encode.WORD_INDEX.get("upgrade_or_worker", 141))
HIGH_LEVERAGE_WORDS: tuple[int, ...] = (
    WORD_ACTION_DRAFT,
    WORD_SETUP_KEEP,
    WORD_DISCARD_FINAL,
    WORD_UPGRADE,
    WORD_UPGRADE_OR_WORKER,
)

# Parameter prefixes belonging strictly to the on-policy PPO value critic (for Critic-Only Warmup!)
_CRITIC_RL_PREFIXES: tuple[str, ...] = (
    "value_trunk",
    "v_rl_",
    "val_head",
    "mgn_head",
    "priv_",
    "vp_skip",
    "aux_scalars",
    "aux_binary",
    "aux_inc_world",
)

# Prefixes that belong to the search-calibrated value head (preserved during PPO)
_CRITIC_SEARCH_PREFIXES: tuple[str, ...] = (
    "v_search_",
    "vsearch_",
    "a_q_",
)

# Detached public-only V_obs & Belief heads (frozen during Phase B/C/D; refitted cleanly in Phase D!)
_OBS_FROZEN_PREFIXES: tuple[str, ...] = (
    "obs_value_trunk",
    "obs_val_",
    "obs_mgn_",
    "obs_win_",
    "obs_phase_",
    "obs_in",
    "obs_blocks",
    "obs_out",
    "aux_inc_obs",
    "obs_belief_",
    "obs_history_",
    "obs_opp_intent_",
)


# Parameter prefixes belonging strictly to the value critic in Phase B optimizer grouping
_CRITIC_PHASE_B_PREFIXES: tuple[str, ...] = (
    "value_trunk",
    "val_in",
    "val_shared_blocks",
    "v_rl_",
    "v_search_",
    "vsearch_",
    "val_head",
    "mgn_head",
    "priv_",
    "vp_skip",
    "aux_scalars",
    "aux_binary",
    "aux_inc_world",
)


def _is_obs_or_belief_param(name: str) -> bool:
    return any(name.startswith(pref) or f".{pref}" in name for pref in _OBS_FROZEN_PREFIXES)


def _is_phase_b_critic_param(name: str) -> bool:
    return (not _is_obs_or_belief_param(name)) and any(
        name.startswith(pref) or f".{pref}" in name for pref in _CRITIC_PHASE_B_PREFIXES
    )


def assert_no_fused_adam_on_rocm(fused_adam: bool, device: torch.device) -> None:
    """Enforce AGENTS.md §2 ROCm rule: `--fused-adam` is strictly forbidden on ROCm/HIP."""
    if fused_adam and (getattr(torch.version, "hip", None) is not None or device.type != "cuda"):
        raise ValueError("`--fused-adam` is forbidden on ROCm/HIP and CPU! Use standard AdamW.")


def make_standard_adamw(
    params: Any,
    *,
    lr: float,
    weight_decay: float = 1.0e-4,
    eps: float = 1.0e-5,
) -> torch.optim.AdamW:
    """Construct standard non-fused AdamW safe on both ROCm (RX 9070) and CUDA (G4 Blackwell)."""
    return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay), eps=float(eps), fused=False)


def segment_sum(vals: torch.Tensor, owner: torch.Tensor, bsz: int) -> torch.Tensor:
    """Deterministic `fp32` segment sum via `index_add_` (MR-3 ROCm-safe)."""
    out = torch.zeros((bsz,), dtype=torch.float32, device=vals.device)
    if vals.numel() > 0:
        out.index_add_(0, owner.long(), vals.float())
    return out


def segment_log_softmax(logits: torch.Tensor, owner: torch.Tensor, bsz: int) -> torch.Tensor:
    """Deterministic `fp32` ragged segment log-softmax using `index_add_` (MR-3)."""
    x = logits.float()
    if x.numel() == 0:
        return x
    # Compute per-segment max cleanly without nondeterministic atomics
    seg_max = torch.full((bsz,), -1e9, dtype=torch.float32, device=x.device)
    with torch.no_grad():
        seg_max.scatter_reduce_(0, owner.long(), x.detach(), reduce="amax", include_self=True)
    shifted = (x - seg_max.index_select(0, owner.long())).clamp(min=-80.0, max=80.0)
    exp_x = torch.exp(shifted)
    seg_z = segment_sum(exp_x, owner, bsz).clamp_min(1e-30)
    return shifted - torch.log(seg_z).index_select(0, owner.long())


def segment_masked_log_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    owner: torch.Tensor,
    bsz: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic `fp32` masked ragged log-softmax over subset `mask > 0`."""
    x = logits.float()
    m = mask > 0
    m_f = m.float()
    if x.numel() == 0:
        return x, torch.zeros((bsz,), dtype=torch.float32, device=x.device)
    masked_x = torch.where(m, x, torch.full_like(x, -1e9))
    with torch.no_grad():
        seg_max = torch.full((bsz,), -1e9, dtype=torch.float32, device=x.device)
        seg_max.scatter_reduce_(0, owner.long(), masked_x.detach(), reduce="amax", include_self=True)
        cnt = segment_sum(m_f, owner, bsz)
    shifted = (x - seg_max.index_select(0, owner.long())).clamp(min=-80.0, max=80.0)
    exp_m = torch.exp(shifted) * m_f
    seg_z = segment_sum(exp_m, owner, bsz).clamp_min(1e-30)
    log_p = torch.where(m, shifted - torch.log(seg_z).index_select(0, owner.long()), torch.zeros_like(x))
    return log_p, cnt


@torch.no_grad()
def compute_completed_q_target(
    pi_prior: torch.Tensor,
    cand_q: torch.Tensor,
    cand_mask: torch.Tensor,
    owner: torch.Tensor,
    bsz: int,
    *,
    beta_imp: float = 16.0,
    was_searched: torch.Tensor | None = None,
    cand_se: torch.Tensor | None = None,
    se_floor: float = 0.025,
    logit_clamp: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact KL-regularized Completed-Q target `pi_imp` and root value `q_root = sum_C pi_imp * Q`.

    For searched states (`was_searched > 0` and `|C| >= 2`):
      - `V_base = sum_C (pi_prior * Q) / sum_C pi_prior`
      - `A_hat(a) = Q(a) - V_base` for `a in C`, and `0` for `a not in C` (Completed-Q completion)
      - Optional CRN SE damping matching `macro_search.rs`: if `cand_se > se_floor`, `A_hat *= se_floor / cand_se`
      - `pi_imp(a) proportional to pi_prior(a) * exp(clamp(beta_imp * A_hat(a), -12, 12))`
      - `q_root = sum_C (pi_imp * Q) / sum_C pi_imp`
    Automatically conserves probability mass inside/outside C, is NaN-safe, and bounds KL(pi_imp || pi_prior).
    """
    o = owner.long()
    pr = torch.nan_to_num(pi_prior.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    pr_sum = segment_sum(pr, o, bsz).clamp_min(1e-12)
    pr_norm = pr / pr_sum.index_select(0, o)

    raw_cq = cand_q.float()
    valid_cm = (cand_mask > 0) & torch.isfinite(raw_cq)
    cm = valid_cm.float()
    c_cnt = segment_sum(cm, o, bsz)
    cq = torch.nan_to_num(raw_cq, nan=0.0, posinf=0.0, neginf=0.0)

    wc = pr_norm * cm
    wc_sum = segment_sum(wc, o, bsz)
    q_wsum = segment_sum(wc * cq, o, bsz)
    q_usum = segment_sum(cm * cq, o, bsz)
    v_base = torch.where(wc_sum > 1e-12, q_wsum / wc_sum.clamp_min(1e-12), q_usum / c_cnt.clamp_min(1.0))

    adv = torch.where(valid_cm, cq - v_base.index_select(0, o), torch.zeros_like(cq))
    if cand_se is not None and float(se_floor) > 0.0:
        se = torch.nan_to_num(cand_se.float(), nan=0.0, posinf=0.0, neginf=0.0)
        sf = float(se_floor)
        damp = torch.where(se > sf, sf / se.clamp_min(sf), torch.ones_like(se))
        adv = adv * damp
    lc = float(max(1.0, logit_clamp))
    bonus = (float(max(0.0, beta_imp)) * adv).clamp(-lc, lc)
    log_u = torch.log(pr_norm.clamp_min(1e-12)) + bonus
    log_p_imp = segment_log_softmax(log_u, o, bsz)
    p_imp_raw = torch.exp(log_p_imp)

    is_multi = c_cnt >= 1.5
    if was_searched is not None:
        is_multi = is_multi & (was_searched > 0)
    use_imp = is_multi.index_select(0, o)
    pi_imp = torch.where(use_imp, p_imp_raw, pr_norm)

    # Compute exact Q_root = E_{a ~ pi_imp|_C}[Q(s,a)] for HR-3 A_Q centering
    pc = pi_imp * cm
    pc_sum = segment_sum(pc, o, bsz)
    q_root = torch.where(pc_sum > 1e-12, segment_sum(pc * cq, o, bsz) / pc_sum.clamp_min(1e-12), v_base)
    return pi_imp, q_root


@torch.no_grad()
def _apply_beta_imp_override(
    targets: dict[str, torch.Tensor],
    owner: torch.Tensor,
    bsz: int,
    *,
    beta_imp_override: float,
    anchor_logp: torch.Tensor | None = None,
    se_floor: float = 0.025,
) -> dict[str, torch.Tensor]:
    """Recompute Completed-Q `pi_imp` (and aligned `pi_prior`) at `beta_imp_override` using live `anchor_logp`."""
    if float(beta_imp_override) <= 0.0 or owner.numel() == 0 or "cand_q" not in targets or "cand_mask" not in targets:
        return targets
    pi_pri_eff = (
        torch.exp(anchor_logp.detach().float())
        if anchor_logp is not None
        else targets["pi_prior"].float()
    )
    pi_imp_eff, _ = compute_completed_q_target(
        pi_pri_eff,
        targets["cand_q"],
        targets["cand_mask"],
        owner,
        bsz,
        beta_imp=float(beta_imp_override),
        was_searched=targets.get("was_searched"),
        cand_se=targets.get("cand_se_crn"),
        se_floor=se_floor,
    )
    out = dict(targets)
    out["pi_prior"] = pi_pri_eff
    out["pi_imp"] = pi_imp_eff
    return out


def forward_unified(
    net: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    value_head: str = "search",
    compute_value: bool = True,
    use_bf16: bool = False,
) -> dict[str, torch.Tensor]:
    """Unified forward adapter supporting BOTH `Arkos22ESNet` (Gen 0..3) and `FastArkNovaPPONet` (G1 PoC)."""
    dev = next(net.parameters()).device
    is_cuda = dev.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        # Path 1: Arkos 2.2-ES native API (`forward_joint_pqv` / `forward_policy_only`)
        if hasattr(net, "forward_joint_pqv"):
            nbatch = nest_v21_slab_batch(batch)
            if compute_value:
                raw = net.forward_joint_pqv(nbatch, value_head=value_head)
            elif hasattr(net, "forward_policy_only"):
                raw = net.forward_policy_only(nbatch)
            else:
                raw = net.forward_joint_pqv(nbatch, value_head=value_head)
            out = dict(raw)
            if "logp" not in out and "pol_logits" in out:
                bsz = int(batch["counts"].shape[0])
                owner = out.get("owner", batch["owner"])
                out["owner"] = owner
                out["logp"] = segment_log_softmax(out["pol_logits"], owner, bsz)
            return out

        # Path 2: Legacy FastArkNovaPPONet (`2.0-5.5B` G1 PoC)
        if hasattr(net, "forward_train"):
            out = net.forward_train(batch, compute_obs_value=False, compute_value=compute_value)
            # If value_head == "search" and an optional vsearch head is attached, route it cleanly
            if compute_value and value_head == "search" and getattr(net, "use_vsearch", False):
                if hasattr(net, "vsearch_val_head") and net.vsearch_val_head is not None and "v_state" in out:
                    out["val_logits"] = net.vsearch_val_head(out["v_state"]).float()
                    out["mgn_logits"] = net.vsearch_mgn_head(out["v_state"]).float()
            return out

        raise TypeError(f"Unsupported model class {type(net).__name__}: expected forward_joint_pqv or forward_train")


def _extract_expected_win_pred(net: torch.nn.Module, out: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return scalar expected win prediction in `[-1, 1]` for both `mse` and `hl_gauss` heads."""
    if "val_pred" in out and getattr(net, "value_head", "mse") != "hl_gauss":
        return out["val_pred"].float()
    vl = out["val_logits"].float()
    if vl.ndim == 2 and vl.shape[-1] > 1:
        centers = getattr(net, "val_centers", None)
        if centers is None:
            centers = torch.linspace(-1.0, 1.0, vl.shape[-1], device=vl.device, dtype=torch.float32)
        return (F.softmax(vl, dim=-1) * centers.to(vl.device, dtype=torch.float32)).sum(dim=-1)
    return vl.squeeze(-1)


def compute_exit_loss(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    meta: dict[str, np.ndarray],
    *,
    net: torch.nn.Module,
    w_pol_fast: float = 0.0,
    w_confirm: float = 1.0,
    opening_weight: float = 2.0,
    val_coef: float = 0.5,
    mgn_coef: float = 0.25,
    aq_coef: float = 0.25,
    inc_aux_coef: float = 0.05,
    logit_z_coef: float = 0.0015,
    anchor_logp: torch.Tensor | None = None,
    anchor_kl_coef: float = 0.0,
    anchor_val_out: dict[str, torch.Tensor] | None = None,
    anchor_val_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Phase B End-to-End ReMix-ExIt Loss (CB-1 + HR-3 compliant).

    Components:
      1. Policy KL(`pi_imp` || `pi_theta`) on full-PCR frames (`w=1.0`), fast-PCR frames (`w=w_pol_fast`:
         `0.25` in Gen 0, `0.0` in Gen 1+), and confirmation frames (`w=w_confirm`), boosted by
         `opening_weight` on high-leverage opening/upgrade frames.
      2. `V_search` win & margin loss (`51-bin HL-Gauss` CE or scalar MSE) on ALL frames using realized
         `z_win_search` / `z_mgn_search`.
      3. `A_Q` advantage-Q SmoothL1 loss strictly against `cand_q - q_root` (`HR-3`), masked to
         full-PCR searched candidates (`cand_mask > 0 & was_full_pcr > 0`).
      4. `12 inc_aux` SmoothL1 loss + optional `Anchor-KL` + `logit_z` stabilization.
    """
    logp = out["logp"].float()
    owner = out["owner"].long()
    dev = logp.device
    bsz = int(targets["z_win_search"].shape[0])

    was_full = targets["was_full_pcr"].float() > 0.5
    was_searched = targets["was_searched"].float() > 0.5
    pi_imp = targets["pi_imp"].float().clamp_min(0.0)
    pi_prior = targets["pi_prior"].float().clamp_min(0.0)

    # Normalize target distributions per segment for numerical safety
    if logp.numel() > 0:
        opt_cnt = segment_sum(torch.ones_like(logp), owner, bsz)
        has_multi_opt = opt_cnt >= 1.5
        pi_imp_n = pi_imp / segment_sum(pi_imp, owner, bsz).clamp_min(1e-12).index_select(0, owner)
        pi_pri_n = pi_prior / segment_sum(pi_prior, owner, bsz).clamp_min(1e-12).index_select(0, owner)

        kl_imp_seg = segment_sum(
            pi_imp_n * (torch.log(pi_imp_n.clamp_min(1e-12)) - logp), owner, bsz
        ).clamp_min(0.0)
        kl_conf_seg = segment_sum(
            pi_pri_n * (torch.log(pi_pri_n.clamp_min(1e-12)) - logp), owner, bsz
        ).clamp_min(0.0)

        # Frame weights: full PCR -> 1.0; fast PCR -> w_pol_fast; confirmation -> w_confirm
        is_full_s = was_searched & was_full
        is_fast_s = was_searched & (~was_full)
        is_conf = ~was_searched

        base_w = torch.where(
            is_full_s,
            torch.ones((bsz,), dtype=torch.float32, device=dev),
            torch.where(
                is_fast_s,
                torch.full((bsz,), float(w_pol_fast), dtype=torch.float32, device=dev),
                torch.full((bsz,), float(w_confirm), dtype=torch.float32, device=dev),
            ),
        )
        base_w = base_w * has_multi_opt.float()

        # High-leverage opening/upgrade frame upweighting
        fw_src = meta.get("frame_word_id", meta.get("frame_kind"))
        if fw_src is not None and float(opening_weight) != 1.0:
            fw_np = np.asarray(fw_src, dtype=np.int32)
            is_hi = np.isin(fw_np, HIGH_LEVERAGE_WORDS)
            hi_mult = torch.from_numpy(
                np.where(is_hi, float(opening_weight), 1.0).astype(np.float32)
            ).to(dev)
            base_w = base_w * hi_mult

        seg_pol_loss = torch.where(was_searched, kl_imp_seg, kl_conf_seg)
        w_den = base_w.sum()
        if float(w_den.item()) > 1e-8:
            l_pol = (seg_pol_loss * base_w).sum() / w_den
        else:
            l_pol = torch.zeros((), dtype=torch.float32, device=dev)

        # Optional Anchor-KL (strictly on active policy-weighted frames when enabled)
        if anchor_logp is not None and float(anchor_kl_coef) > 0.0:
            p_anch = torch.exp(anchor_logp.detach().float())
            kl_anch_seg = segment_sum(p_anch * (anchor_logp.detach().float() - logp), owner, bsz).clamp_min(0.0)
            l_anch = (kl_anch_seg * has_multi_opt.float()).sum() / has_multi_opt.float().sum().clamp_min(1.0)
        else:
            l_anch = torch.zeros((), dtype=torch.float32, device=dev)

        # Logit-z stabilization
        if "logit_z" in out:
            l_z = out["logit_z"].float().mean()
        elif "logit_z_loss" in out:
            l_z = out["logit_z_loss"].float().mean()
        elif "pol_logits" in out:
            l_z = out["pol_logits"].float().pow(2).mean()
        else:
            l_z = torch.zeros((), dtype=torch.float32, device=dev)
    else:
        l_pol = torch.zeros((), dtype=torch.float32, device=dev)
        l_anch = torch.zeros((), dtype=torch.float32, device=dev)
        l_z = torch.zeros((), dtype=torch.float32, device=dev)

    # 2. V_search value & margin loss on PURE unbiased realized search outcomes `z_search` (ALL frames; ZERO q_root blend!)
    z_win = targets["z_win_search"].float()
    z_mgn = targets["z_mgn_search"].float()
    is_hl = getattr(net, "value_head", "mse") == "hl_gauss"
    l_anch_v = torch.zeros((), dtype=torch.float32, device=dev)
    if "val_logits" in out:
        vl = out["val_logits"].float()
        ml = out["mgn_logits"].float()
        if is_hl and vl.ndim == 2 and vl.shape[-1] > 1:
            l_val = hl_gauss_ce_loss(
                vl,
                z_win,
                vmin=net.val_min,
                vmax=net.val_max,
                sigma_ratio=net.val_sigma_ratio,
                edges=net.val_edges,
            ).mean()
            l_mgn = hl_gauss_ce_loss(
                ml,
                z_mgn,
                vmin=net.margin_min,
                vmax=net.margin_max,
                sigma_ratio=net.margin_sigma_ratio,
                edges=net.mgn_edges,
            ).mean()
            if (
                anchor_val_out is not None
                and float(anchor_val_coef) > 0.0
                and "val_logits" in anchor_val_out
            ):
                p_av = F.softmax(anchor_val_out["val_logits"].detach().float(), dim=-1)
                kl_av = (p_av * (torch.log(p_av.clamp_min(1e-12)) - F.log_softmax(vl, dim=-1))).sum(dim=-1).clamp_min(0.0).mean()
                kl_am = torch.zeros_like(kl_av)
                if "mgn_logits" in anchor_val_out and anchor_val_out["mgn_logits"].shape == ml.shape:
                    p_am = F.softmax(anchor_val_out["mgn_logits"].detach().float(), dim=-1)
                    kl_am = (p_am * (torch.log(p_am.clamp_min(1e-12)) - F.log_softmax(ml, dim=-1))).sum(dim=-1).clamp_min(0.0).mean()
                l_anch_v = kl_av + 0.5 * kl_am
        else:
            v_pred = out["val_pred"].float() if "val_pred" in out else vl.squeeze(-1)
            m_pred = out["mgn_pred_s"].float() if "mgn_pred_s" in out else ml.squeeze(-1)
            l_val = 0.5 * (v_pred - z_win).pow(2).mean()
            l_mgn = 0.5 * (m_pred - z_mgn * 0.05).pow(2).mean()
            if (
                anchor_val_out is not None
                and float(anchor_val_coef) > 0.0
                and ("val_pred" in anchor_val_out or "val_logits" in anchor_val_out)
            ):
                av_pred = (
                    anchor_val_out["val_pred"].float()
                    if "val_pred" in anchor_val_out
                    else anchor_val_out["val_logits"].float().squeeze(-1)
                ).detach()
                l_anch_v = 0.5 * (v_pred - av_pred).pow(2).mean()
                if "mgn_pred_s" in anchor_val_out or "mgn_logits" in anchor_val_out:
                    am_pred = (
                        anchor_val_out["mgn_pred_s"].float()
                        if "mgn_pred_s" in anchor_val_out
                        else anchor_val_out["mgn_logits"].float().squeeze(-1)
                    ).detach()
                    l_anch_v = l_anch_v + 0.25 * (m_pred - am_pred).pow(2).mean()
    else:
        l_val = torch.zeros((), dtype=torch.float32, device=dev)
        l_mgn = torch.zeros((), dtype=torch.float32, device=dev)

    # 3. HR-3 A_Q advantage-Q loss strictly centered on `q_root` (`cand_q - q_root`)!
    l_aq = torch.zeros((), dtype=torch.float32, device=dev)
    if "a_q_win" in out and "cand_mask" in targets and "cand_q" in targets and "q_root" in targets:
        aq_pred = out["a_q_win"].float()
        if aq_pred.numel() > 0:
            cm = (targets["cand_mask"] > 0) & was_full.index_select(0, owner)
            if bool(cm.any()):
                aq_tgt = targets["cand_q"].float() - targets["q_root"].float().index_select(0, owner)
                l_aq = F.smooth_l1_loss(aq_pred[cm], aq_tgt[cm], beta=0.10)

    # 4. 12 unbiased `inc_aux` targets
    l_inc = torch.zeros((), dtype=torch.float32, device=dev)
    if (
        float(inc_aux_coef) > 0.0
        and "aux_inc_world" in out
        and "inc_aux_12" in targets
        and "inc_aux_valid" in targets
    ):
        iv = targets["inc_aux_valid"].float()
        if float(iv.sum().item()) > 0.5:
            l_inc = (
                F.smooth_l1_loss(
                    out["aux_inc_world"].float(), targets["inc_aux_12"].float(), reduction="none"
                ).mean(dim=-1)
                * iv
            ).sum() / iv.sum().clamp_min(1.0)

    total = (
        l_pol
        + float(val_coef) * l_val
        + float(mgn_coef) * l_mgn
        + float(anchor_val_coef) * l_anch_v
        + float(aq_coef) * l_aq
        + float(inc_aux_coef) * l_inc
        + float(logit_z_coef) * l_z
        + float(anchor_kl_coef) * l_anch
    )
    info = {
        "loss_total": float(total.item()),
        "loss_pol": float(l_pol.item()),
        "loss_val": float(l_val.item()),
        "loss_mgn": float(l_mgn.item()),
        "loss_anch_v": float(l_anch_v.item()),
        "loss_aq": float(l_aq.item()),
        "loss_inc": float(l_inc.item()),
        "loss_anch": float(l_anch.item()),
    }
    return total, info


def compute_dagger_policy_loss(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    owner: torch.Tensor,
    bsz: int,
    *,
    alpha_rkl: float = 0.35,
    logit_z_coef: float = 0.0015,
    student_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CB-1 Balanced Forward + Reverse KL Dense DAgger Policy Loss.

    Mixes `(1 - alpha_rkl) * KL(pi_T || pi_S) + alpha_rkl * KL(pi_S || pi_T)` so the student matches
    teacher decisions WITHOUT Forward-KL entropy inflation (`M6-Pro` `0.42 -> 0.512` failure mode!).
    """
    o = owner.long()
    s_lp = student_logp.float()
    t_lp = teacher_logp.detach().float()
    p_t = torch.exp(t_lp)
    p_s = torch.exp(s_lp)

    fkl_seg = segment_sum(p_t * (t_lp - s_lp), o, bsz).clamp_min(0.0)
    rkl_seg = segment_sum(p_s * (s_lp - t_lp), o, bsz).clamp_min(0.0)
    ent_s = segment_sum(-(p_s * s_lp), o, bsz).mean()
    ent_t = segment_sum(-(p_t * t_lp), o, bsz).mean()

    alpha = float(max(0.0, min(1.0, alpha_rkl)))
    l_fkl = fkl_seg.mean()
    l_rkl = rkl_seg.mean()
    l_z = student_logits.float().pow(2).mean() if student_logits is not None else torch.zeros_like(l_fkl)
    loss = (1.0 - alpha) * l_fkl + alpha * l_rkl + float(logit_z_coef) * l_z
    info = {
        "loss_fkl": float(l_fkl.item()),
        "loss_rkl": float(l_rkl.item()),
        "ent_student": float(ent_s.item()),
        "ent_teacher": float(ent_t.item()),
        "abs_delta_ent": float(abs(float(ent_s.item()) - float(ent_t.item()))),
    }
    return loss, info


@torch.no_grad()
def evaluate_exit_validation(
    net: torch.nn.Module,
    sampler_val: SlidingWindowShardSampler,
    device: torch.device,
    *,
    use_bf16: bool = False,
    batch_size: int = 1024,
    max_batches: int = 32,
    strided: bool = True,
    max_samples: int = 36_000,
    anchor_net: torch.nn.Module | None = None,
    beta_imp_override: float = 0.0,
) -> dict[str, float]:
    """Deal-disjoint all-shard validation computing `val_dq_gain`, `val_kl_imp`, `val_ent`, `|d_ent|`,
    `val_cf`, `V_search ECE/Brier`, `val_v_std`, and `aq_mae` under the active target distribution."""
    was_train = net.training
    net.eval()

    dq_gains_t: list[np.ndarray] = []
    kl_imp_t: list[np.ndarray] = []
    ent_new_t: list[np.ndarray] = []
    ent_pri_t: list[np.ndarray] = []
    cf_hits: list[float] = []
    aq_errs: list[float] = []
    v_preds: list[np.ndarray] = []
    v_trues: list[np.ndarray] = []
    m_trues: list[np.ndarray] = []
    turns_l: list[np.ndarray] = []
    n_tot_samples = 0

    if strided:
        it = sampler_val.iter_strided(
            batch_size,
            max_samples=max_samples,
            device=device,
            include_priv=True,
            include_options=True,
        )
    else:
        it = sampler_val.iter_sequential(
            batch_size, device=device, include_priv=True, include_options=True
        )

    for b_idx, (batch, tgts, meta) in enumerate(it):
        if (not strided) and b_idx >= int(max_batches):
            break
        bsz = int(batch["counts"].shape[0])
        if bsz == 0:
            continue
        n_tot_samples += bsz
        out = forward_unified(net, batch, value_head="search", compute_value=True, use_bf16=use_bf16)
        logp = out["logp"].float()
        owner = out["owner"].long()

        # Align active policy target (`beta_imp_override` + live `anchor_net` `pi_prior`)
        if float(beta_imp_override) > 0.0:
            anch_lp = None
            if anchor_net is not None:
                anch_lp = forward_unified(
                    anchor_net, batch, value_head="search", compute_value=False, use_bf16=use_bf16
                )["logp"]
            tgts = _apply_beta_imp_override(
                tgts,
                owner,
                bsz,
                beta_imp_override=beta_imp_override,
                anchor_logp=anch_lp,
            )

        # Value calibration accumulators
        if "val_logits" in out:
            v_p = _extract_expected_win_pred(net, out).cpu().numpy()
            v_preds.append(v_p)
            v_trues.append(tgts["z_win_search"].float().cpu().numpy())
            m_trues.append(tgts["z_mgn_search"].float().cpu().numpy())
            turns_l.append(np.asarray(meta.get("turn_pp", np.zeros(bsz)), dtype=np.int32))

        # A_Q MAE on full-PCR candidates (HR-3 centered on q_root)
        if "a_q_win" in out and "cand_mask" in targets_or_empty(tgts):
            was_full_o = (tgts["was_full_pcr"].float() > 0.5).index_select(0, owner)
            cm = (tgts["cand_mask"] > 0) & was_full_o
            if bool(cm.any()):
                aq_tgt = tgts["cand_q"].float() - tgts["q_root"].float().index_select(0, owner)
                aq_errs.append(float((out["a_q_win"].float()[cm] - aq_tgt[cm]).abs().mean().item()))

        # Policy metrics: val_dq_gain, val_kl_imp, entropy, confirmation retention
        if logp.numel() > 0:
            opt_cnt = segment_sum(torch.ones_like(logp), owner, bsz)
            multi = opt_cnt >= 1.5
            p_new = torch.exp(logp)
            pr = tgts["pi_prior"].float().clamp_min(0.0)
            pr_n = pr / segment_sum(pr, owner, bsz).clamp_min(1e-12).index_select(0, owner)
            imp = tgts["pi_imp"].float().clamp_min(0.0)
            imp_n = imp / segment_sum(imp, owner, bsz).clamp_min(1e-12).index_select(0, owner)

            if bool(multi.any()):
                ent_n_seg = segment_sum(-(p_new * logp), owner, bsz)[multi]
                ent_p_seg = segment_sum(-(pr_n * torch.log(pr_n.clamp_min(1e-12))), owner, bsz)[multi]
                ent_new_t.append(ent_n_seg.cpu().numpy())
                ent_pri_t.append(ent_p_seg.cpu().numpy())

            cm_b = tgts["cand_mask"] > 0
            cm_f = cm_b.float()
            c_cnt = segment_sum(cm_f, owner, bsz)
            is_full_dq = (
                multi
                & (tgts["was_searched"].float() > 0.5)
                & (tgts["was_full_pcr"].float() > 0.5)
                & (c_cnt >= 1.5)
            )
            if bool(is_full_dq.any()):
                kl_seg = segment_sum(
                    imp_n * (torch.log(imp_n.clamp_min(1e-12)) - logp), owner, bsz
                ).clamp_min(0.0)
                kl_imp_t.append(kl_seg[is_full_dq].cpu().numpy())

                cq = torch.nan_to_num(tgts["cand_q"].float(), nan=0.0, posinf=0.0, neginf=0.0)
                p_c_sum = segment_sum(p_new * cm_f, owner, bsz).clamp_min(1e-12)
                pr_c_sum = segment_sum(pr_n * cm_f, owner, bsz).clamp_min(1e-12)
                q_new = segment_sum((p_new * cm_f) * cq, owner, bsz) / p_c_sum
                q_pri = segment_sum((pr_n * cm_f) * cq, owner, bsz) / pr_c_sum
                dq_gains_t.append((q_new - q_pri)[is_full_dq].cpu().numpy())

            # Confirmation argmax retention on non-searched multi-option frames
            ws_np = tgts["was_searched"].cpu().numpy() > 0
            cnts = batch["counts"].cpu().numpy()
            if bool(np.any((~ws_np) & (cnts >= 2))):
                lp_np = logp.cpu().numpy()
                pri_np = pr_n.cpu().numpy()
                off = 0
                for i in range(bsz):
                    c = int(cnts[i])
                    if c >= 2 and (not ws_np[i]):
                        cf_hits.append(
                            1.0
                            if int(np.argmax(lp_np[off : off + c])) == int(np.argmax(pri_np[off : off + c]))
                            else 0.0
                        )
                    off += c

    if was_train:
        net.train()

    ent_new_arr = np.concatenate(ent_new_t) if ent_new_t else np.zeros((0,), dtype=np.float32)
    ent_pri_arr = np.concatenate(ent_pri_t) if ent_pri_t else np.zeros((0,), dtype=np.float32)
    dq_arr = np.concatenate(dq_gains_t) if dq_gains_t else np.zeros((0,), dtype=np.float32)
    kl_arr = np.concatenate(kl_imp_t) if kl_imp_t else np.zeros((0,), dtype=np.float32)

    val_ent = float(np.mean(ent_new_arr)) if len(ent_new_arr) > 0 else 0.0
    val_ent_pri = float(np.mean(ent_pri_arr)) if len(ent_pri_arr) > 0 else 0.0
    res: dict[str, float] = {
        "n_val_samples": float(n_tot_samples),
        "n_val_pol": float(len(ent_new_arr)),
        "n_val_dq": float(len(dq_arr)),
        "val_dq_gain": round(float(np.mean(dq_arr)), 6) if len(dq_arr) > 0 else 0.0,
        "val_kl_imp": round(float(np.mean(kl_arr)), 6) if len(kl_arr) > 0 else 0.0,
        "val_ent": round(val_ent, 5),
        "val_ent_prior": round(val_ent_pri, 5),
        "abs_delta_ent": round(abs(val_ent - val_ent_pri), 5),
        "val_cf": round(float(np.mean(cf_hits)), 5) if cf_hits else 1.0,
        "val_aq_mae": round(float(np.mean(aq_errs)), 5) if aq_errs else 0.0,
        "val_vsearch_ece": 0.0,
        "val_vsearch_brier": 0.0,
        "val_v_std": 0.0,
        "val_v_bias": 0.0,
    }
    if v_preds:
        vp_all = np.concatenate(v_preds)
        vt_all = np.concatenate(v_trues)
        mt_all = np.concatenate(m_trues)
        tr_all = np.concatenate(turns_l)
        cal = _compute_bucket_cal(vp_all, np.zeros_like(vp_all), vt_all, mt_all, tr_all)
        res["val_vsearch_ece"] = float(cal["ALL"].get("ece", 0.0))
        res["val_vsearch_brier"] = float(cal["ALL"].get("brier", 0.0))
        res["val_v_std"] = round(float(np.std(vp_all)), 5)
        res["val_v_bias"] = round(float(np.mean(vp_all - vt_all)), 5)
    return res


def targets_or_empty(tgts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return tgts if tgts is not None else {}


def set_critic_only_requires_grad(net: torch.nn.Module, critic_only: bool) -> dict[str, torch.Tensor]:
    """Toggle Critic-Only Warmup mode (freezes ALL policy & encoder weights, returning snapshot for 0-drift check)."""
    frozen_snap: dict[str, torch.Tensor] = {}
    for name, p in net.named_parameters():
        if critic_only:
            is_critic = (not _is_obs_or_belief_param(name)) and any(
                name.startswith(pref) or f".{pref}" in name for pref in _CRITIC_RL_PREFIXES
            )
            p.requires_grad_(is_critic)
            if not is_critic:
                frozen_snap[name] = p.detach().clone()
        else:
            p.requires_grad_(not _is_obs_or_belief_param(name))
    return frozen_snap


def verify_zero_drift(net: torch.nn.Module, frozen_snap: dict[str, torch.Tensor]) -> float:
    """Assert `max|param - snap| == 0.0` on all frozen parameters."""
    max_d = 0.0
    named = dict(net.named_parameters())
    for name, snap in frozen_snap.items():
        d = float((named[name].detach() - snap).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


def linear_decay(start: float, end: float, frac: float) -> float:
    f = float(max(0.0, min(1.0, frac)))
    return float(start) + f * (float(end) - float(start))


def run_phase_b_exit(
    net: torch.nn.Module,
    current_shards: Sequence[str | Path],
    *,
    prev_shards: Sequence[str | Path] = (),
    current_weight: float = 0.70,
    device: torch.device = torch.device("cpu"),
    steps: int = 2000,
    minibatch_size: int = 2048,
    grad_accum: int = 1,
    lr: float = 1.5e-4,
    lr_min: float = 1.5e-5,
    warmup_steps: int = 0,
    weight_decay: float = 1.0e-4,
    adam_eps: float = 1.0e-5,
    max_grad_norm: float = 1.5,
    w_pol_fast: float = 0.0,
    w_confirm: float = 1.0,
    opening_weight: float = 2.0,
    val_coef: float = 0.5,
    mgn_coef: float = 0.25,
    anchor_val_coef: float = 0.0,
    val_lr_mult: float = 1.0,
    val_wd: float = -1.0,
    val_enc_grad_scale: float = -1.0,
    aq_coef: float = 0.25,
    inc_aux_coef: float = 0.05,
    logit_z_coef: float = 0.0015,
    anchor_net: torch.nn.Module | None = None,
    anchor_kl_coef: float = 0.0,
    full_pcr_frac: float = 0.0,
    mix_shards: int = 4,
    beta_imp_override: float = 0.0,
    val_every: int = 0,
    val_max_samples: int = 36_000,
    train_val_max_samples: int = 18_000,
    select_best_val: bool = False,
    ema_decay: float = 0.99,
    seed: int = 20351100,
    use_bf16: bool = False,
    log_every: int = 100,
) -> dict[str, Any]:
    """Phase B End-to-End Full-Backbone ExIt Trainer over sliding-window (`70/30`) search shards."""
    assert_safe_seed(seed, span=1, name="seed")
    net.to(device)
    if (getattr(net, "enc_v20", False) or getattr(net, "use_v20_public_history", False)) and hasattr(
        net, "strict_v20_inputs"
    ):
        net.strict_v20_inputs = True
    for name, p in net.named_parameters():
        p.requires_grad_(not _is_obs_or_belief_param(name))
    if anchor_net is not None:
        anchor_net.to(device).eval()
        for p in anchor_net.parameters():
            p.requires_grad_(False)

    # Snapshot EMA BEFORE temporarily overriding `val_enc_grad_scale` so saved EMA preserves native config
    ema = ModelEMA(net, decay=ema_decay)

    orig_val_enc_attr = getattr(net, "val_enc_grad_scale", None)
    orig_cfg_obj = getattr(net, "cfg", None)
    orig_cfg_val_enc = (
        getattr(orig_cfg_obj, "val_enc_grad_scale", None)
        if (orig_cfg_obj is not None and not isinstance(orig_cfg_obj, dict))
        else None
    )
    if float(val_enc_grad_scale) >= 0.0:
        if orig_val_enc_attr is not None:
            net.val_enc_grad_scale = float(val_enc_grad_scale)
        if orig_cfg_val_enc is not None:
            orig_cfg_obj.val_enc_grad_scale = float(val_enc_grad_scale)

    # Separate Policy/Encoder vs Critic parameter groups (controls critic LR & weight decay independently!)
    pol_params: list[torch.nn.Parameter] = []
    val_params: list[torch.nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if _is_phase_b_critic_param(name):
            val_params.append(p)
        else:
            pol_params.append(p)

    eff_val_wd = float(weight_decay) if float(val_wd) < 0.0 else float(val_wd)
    eff_val_lr_mult = float(max(0.0, val_lr_mult))
    param_groups: list[dict[str, Any]] = []
    if pol_params:
        param_groups.append(
            {
                "params": pol_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "_lr_mult": 1.0,
            }
        )
    if val_params:
        param_groups.append(
            {
                "params": val_params,
                "lr": float(lr) * eff_val_lr_mult,
                "weight_decay": eff_val_wd,
                "_lr_mult": eff_val_lr_mult,
            }
        )
    trainable_params = pol_params + val_params
    optimizer = make_standard_adamw(param_groups, lr=lr, weight_decay=weight_decay, eps=adam_eps)

    sampler_tr = SlidingWindowShardSampler(
        current_shards, prev_shards=prev_shards, current_weight=current_weight, split="train", seed=seed
    )
    sampler_val = SlidingWindowShardSampler(
        current_shards, prev_shards=(), current_weight=1.0, split="val", seed=seed + 1
    )
    sampler_tr_eval = (
        SlidingWindowShardSampler(
            current_shards, prev_shards=(), current_weight=1.0, split="train", seed=seed + 2
        )
        if int(val_every) > 0
        else None
    )

    eval_history: list[dict[str, Any]] = []
    n_steps = max(1, int(steps))
    n_accum = max(1, int(grad_accum))
    w_steps = max(0, min(int(warmup_steps), n_steps))
    need_anch_pol = (anchor_net is not None) and (
        float(anchor_kl_coef) > 0.0 or float(beta_imp_override) > 0.0
    )
    need_anch_val = (anchor_net is not None) and (float(anchor_val_coef) > 0.0)
    need_anch = need_anch_pol or need_anch_val

    try:
        pre_val = evaluate_exit_validation(
            net,
            sampler_val,
            device,
            use_bf16=use_bf16,
            strided=True,
            max_samples=val_max_samples,
            anchor_net=anchor_net,
            beta_imp_override=beta_imp_override,
        )
        if sampler_tr_eval is not None:
            pre_tr = evaluate_exit_validation(
                net,
                sampler_tr_eval,
                device,
                use_bf16=use_bf16,
                strided=True,
                max_samples=train_val_max_samples,
                anchor_net=anchor_net,
                beta_imp_override=beta_imp_override,
            )
            eval_history.append({"step": 0, "val": pre_val, "train": pre_tr})
            print(
                f"[EXIT-EVAL step=0/{n_steps}] "
                f"VAL: dq={pre_val['val_dq_gain']:+.6f} kl={pre_val['val_kl_imp']:.5f} "
                f"ent={pre_val['val_ent']:.4f}(|d|={pre_val['abs_delta_ent']:.4f}) cf={pre_val['val_cf']:.4f} "
                f"ece={pre_val['val_vsearch_ece']:.4f} brier={pre_val['val_vsearch_brier']:.4f} | "
                f"TR: dq={pre_tr['val_dq_gain']:+.6f} kl={pre_tr['val_kl_imp']:.5f} "
                f"ece={pre_tr['val_vsearch_ece']:.4f} brier={pre_tr['val_vsearch_brier']:.4f}",
                flush=True,
            )

        pre_kl = float(pre_val["val_kl_imp"])
        ece_cap = max(0.045, float(pre_val["val_vsearch_ece"]) + 0.008)
        ent_cap = 0.025

        best_strict_dq = -1e9
        best_strict_step = -1
        best_strict_val: dict[str, float] | None = None
        best_strict_sd: dict[str, torch.Tensor] | None = None

        best_kl_dq = -1e9
        best_kl_step = -1
        best_kl_val: dict[str, float] | None = None
        best_kl_sd: dict[str, torch.Tensor] | None = None

        def _maybe_record_best(cur_step: int, val_m: dict[str, float]) -> None:
            nonlocal best_strict_dq, best_strict_step, best_strict_val, best_strict_sd
            nonlocal best_kl_dq, best_kl_step, best_kl_val, best_kl_sd
            if not select_best_val:
                return
            dq_v = float(val_m["val_dq_gain"])
            kl_v = float(val_m["val_kl_imp"])
            de_v = float(val_m["abs_delta_ent"])
            ece_v = float(val_m["val_vsearch_ece"])
            kl_ok = (kl_v < pre_kl) if pre_kl > 0.0 else True
            if kl_ok and (de_v <= ent_cap) and (ece_v <= ece_cap):
                if dq_v > best_strict_dq:
                    best_strict_dq = dq_v
                    best_strict_step = int(cur_step)
                    best_strict_val = dict(val_m)
                    best_strict_sd = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
            if kl_ok and dq_v > best_kl_dq:
                best_kl_dq = dq_v
                best_kl_step = int(cur_step)
                best_kl_val = dict(val_m)
                best_kl_sd = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}

        loss_hist: list[dict[str, float]] = []
        net.train()
        for step in range(1, n_steps + 1):
            if w_steps > 0 and step <= w_steps:
                cur_lr = float(lr) * (float(step) / float(w_steps))
            else:
                cos_den = max(1, n_steps - w_steps)
                frac = float(step - w_steps - 1) / float(cos_den) if n_steps > w_steps else 1.0
                frac = float(max(0.0, min(1.0, frac)))
                cur_lr = float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("_lr_mult", 1.0))

            optimizer.zero_grad(set_to_none=True)
            acc_info: dict[str, float] = {}
            for _acc in range(n_accum):
                batch, tgts, meta, _src = sampler_tr.sample_minibatch(
                    minibatch_size,
                    device=device,
                    include_priv=True,
                    include_options=True,
                    full_pcr_frac=full_pcr_frac,
                    mix_shards=mix_shards,
                )
                anch_out = None
                anch_lp = None
                if need_anch:
                    with torch.no_grad():
                        anch_out = forward_unified(
                            anchor_net,
                            batch,
                            value_head="search",
                            compute_value=need_anch_val,
                            use_bf16=use_bf16,
                        )
                    anch_lp = anch_out.get("logp")

                if float(beta_imp_override) > 0.0:
                    tgts = _apply_beta_imp_override(
                        tgts,
                        batch["owner"],
                        int(batch["counts"].shape[0]),
                        beta_imp_override=beta_imp_override,
                        anchor_logp=anch_lp,
                    )

                out = forward_unified(net, batch, value_head="search", compute_value=True, use_bf16=use_bf16)
                loss_mb, info_mb = compute_exit_loss(
                    out,
                    tgts,
                    meta,
                    net=net,
                    w_pol_fast=w_pol_fast,
                    w_confirm=w_confirm,
                    opening_weight=opening_weight,
                    val_coef=val_coef,
                    mgn_coef=mgn_coef,
                    aq_coef=aq_coef,
                    inc_aux_coef=inc_aux_coef,
                    logit_z_coef=logit_z_coef,
                    anchor_logp=anch_lp if float(anchor_kl_coef) > 0.0 else None,
                    anchor_kl_coef=anchor_kl_coef,
                    anchor_val_out=anch_out if need_anch_val else None,
                    anchor_val_coef=anchor_val_coef,
                )
                (loss_mb / float(n_accum)).backward()
                for k_i, v_i in info_mb.items():
                    acc_info[k_i] = acc_info.get(k_i, 0.0) + float(v_i) / float(n_accum)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm)).item())
            optimizer.step()
            ema.update(net)
            acc_info["grad_norm"] = grad_norm
            acc_info["lr"] = cur_lr
            loss_hist.append(acc_info)

            if log_every > 0 and (step % log_every == 0 or step == n_steps):
                rss_gib = get_process_rss_bytes() / (1024.0**3)
                print(
                    f"[EXIT step={step}/{n_steps}] loss={acc_info['loss_total']:.4f} "
                    f"(pol={acc_info['loss_pol']:.4f} val={acc_info['loss_val']:.4f} "
                    f"av={acc_info.get('loss_anch_v', 0.0):.4f} aq={acc_info['loss_aq']:.4f}) "
                    f"gn={grad_norm:.3f} lr={cur_lr:.2e} RSS={rss_gib:.2f}GiB",
                    flush=True,
                )

            if int(val_every) > 0 and (step % int(val_every) == 0 or step == n_steps):
                cur_val = evaluate_exit_validation(
                    ema.ema,
                    sampler_val,
                    device,
                    use_bf16=use_bf16,
                    strided=True,
                    max_samples=val_max_samples,
                    anchor_net=anchor_net,
                    beta_imp_override=beta_imp_override,
                )
                cur_tr = (
                    evaluate_exit_validation(
                        ema.ema,
                        sampler_tr_eval,
                        device,
                        use_bf16=use_bf16,
                        strided=True,
                        max_samples=train_val_max_samples,
                        anchor_net=anchor_net,
                        beta_imp_override=beta_imp_override,
                    )
                    if sampler_tr_eval is not None
                    else {}
                )
                eval_history.append({"step": int(step), "val": cur_val, "train": cur_tr})
                _maybe_record_best(step, cur_val)
                print(
                    f"[EXIT-EVAL step={step}/{n_steps}] "
                    f"VAL: dq={cur_val['val_dq_gain']:+.6f} kl={cur_val['val_kl_imp']:.5f} "
                    f"ent={cur_val['val_ent']:.4f}(|d|={cur_val['abs_delta_ent']:.4f}) cf={cur_val['val_cf']:.4f} "
                    f"ece={cur_val['val_vsearch_ece']:.4f} brier={cur_val['val_vsearch_brier']:.4f} | "
                    f"TR: dq={cur_tr.get('val_dq_gain', 0.0):+.6f} kl={cur_tr.get('val_kl_imp', 0.0):.5f} "
                    f"ece={cur_tr.get('val_vsearch_ece', 0.0):.4f} brier={cur_tr.get('val_vsearch_brier', 0.0):.4f}",
                    flush=True,
                )

        if eval_history and int(eval_history[-1]["step"]) == n_steps:
            final_val = dict(eval_history[-1]["val"])
        else:
            final_val = evaluate_exit_validation(
                ema.ema,
                sampler_val,
                device,
                use_bf16=use_bf16,
                strided=True,
                max_samples=val_max_samples,
                anchor_net=anchor_net,
                beta_imp_override=beta_imp_override,
            )
            _maybe_record_best(n_steps, final_val)

        if select_best_val:
            if best_strict_sd is not None and best_strict_val is not None:
                ema.ema.load_state_dict({k: v.to(device) for k, v in best_strict_sd.items()}, strict=True)
                post_val = best_strict_val
                best_step = best_strict_step
                best_selection = "strict_eligible"
            elif best_kl_sd is not None and best_kl_val is not None:
                ema.ema.load_state_dict({k: v.to(device) for k, v in best_kl_sd.items()}, strict=True)
                post_val = best_kl_val
                best_step = best_kl_step
                best_selection = "kl_improved_fallback"
            else:
                post_val = final_val
                best_step = n_steps
                best_selection = "final_fallback"
            print(
                f"[EXIT-BEST] selected step={best_step}/{n_steps} ({best_selection}) "
                f"val_dq_gain={post_val['val_dq_gain']:+.6f} val_kl_imp={post_val['val_kl_imp']:.5f} "
                f"abs_delta_ent={post_val['abs_delta_ent']:.4f} val_vsearch_ece={post_val['val_vsearch_ece']:.4f}",
                flush=True,
            )
        else:
            post_val = final_val
            best_step = n_steps
            best_selection = "final"

        post_val_online = evaluate_exit_validation(
            net,
            sampler_val,
            device,
            use_bf16=use_bf16,
            strided=True,
            max_samples=val_max_samples,
            anchor_net=anchor_net,
            beta_imp_override=beta_imp_override,
        )
    finally:
        if float(val_enc_grad_scale) >= 0.0:
            if orig_val_enc_attr is not None:
                net.val_enc_grad_scale = orig_val_enc_attr
            if orig_cfg_val_enc is not None:
                orig_cfg_obj.val_enc_grad_scale = orig_cfg_val_enc
        sampler_tr.close()
        sampler_val.close()
        if sampler_tr_eval is not None:
            sampler_tr_eval.close()

    return {
        "pre_val": pre_val,
        "post_val": post_val,
        "final_val": final_val,
        "post_val_online": post_val_online,
        "best_step": int(best_step),
        "best_selection": best_selection,
        "eval_history": eval_history,
        "last_loss": loss_hist[-1] if loss_hist else {},
        "ema": ema,
    }


def run_dense_dagger_prewarm(
    student_net: torch.nn.Module,
    teacher_nets: Sequence[torch.nn.Module],
    teacher_weights: Sequence[float],
    *,
    device: torch.device = torch.device("cpu"),
    total_decisions: int = 50_000_000,
    envs_per_pool: int = 512,
    horizon: int = 32,
    minibatch_size: int = 2048,
    lr: float = 3.0e-4,
    lr_min: float = 3.0e-5,
    max_grad_norm: float = 1.5,
    alpha_rkl: float = 0.35,
    val_coef: float = 0.5,
    mgn_coef: float = 0.25,
    inc_aux_coef: float = 0.05,
    logit_z_coef: float = 0.0015,
    map_pool: list[str] | None = None,
    map_weights: list[float] | None = None,
    seed: int = 20352000,
    threads: int = 6,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """CB-1 Dense DAgger Pre-Warm (`40M-60M` dec) on heterogeneous teachers (`75% 2.0-5.5B / 15% T_bu / 10% 4.5B`).

    Zero split-map hack: selects one frozen teacher per rollout proportionally to `teacher_weights`,
    annealing teacher-action fraction `beta: 1.0 -> 0.0` (DAgger), and trains student with balanced
    Forward+Reverse KL (`alpha_rkl=0.35`) so entropy stays calibrated at `~0.41`.
    """
    assert_safe_seed(seed, span=max(1, 2 * int(envs_per_pool)), name="seed")
    if len(teacher_nets) == 0 or len(teacher_nets) != len(teacher_weights):
        raise ValueError("teacher_nets and teacher_weights must be non-empty and same length")
    w_arr = np.asarray(teacher_weights, dtype=np.float64)
    w_arr = w_arr / max(1e-12, float(w_arr.sum()))

    student_net.to(device)
    for t in teacher_nets:
        t.to(device).eval()
        for p in t.parameters():
            p.requires_grad_(False)

    optimizer = make_standard_adamw(student_net.parameters(), lr=lr, weight_decay=1.0e-4)
    ema = ModelEMA(student_net, decay=0.992)
    rng = np.random.default_rng(int(seed) + 17)

    enc_v = int(getattr(student_net, "encoder_version", 18))
    enc_v20 = bool(getattr(student_net, "enc_v20", False))
    use_hist = bool(getattr(student_net, "use_v20_public_history", False))
    use_inc = bool(getattr(student_net, "use_inc_aux", False))
    mp = map_pool if map_pool is not None else parse_map_pool_arg("25maps")

    buf = GpuRolloutBuffer(
        max_steps=2 * int(envs_per_pool) * int(horizon),
        device=device,
        encoder_version=enc_v,
        privileged=True,
        collect_inc_aux=use_inc,
        enc_v20=enc_v20,
        collect_history=use_hist,
    )
    col = PipelinedPpoCollector(
        envs_per_pool=int(envs_per_pool),
        base_seed=int(seed),
        num_threads=int(threads),
        encoder_version=enc_v,
        privileged=True,
        pool_fraction=0.0,
        init_pool_active=False,
        max_decisions=2500,
        device=device,
        num_pools=2,
        map_pool=mp,
        map_weights=map_weights,
        collect_inc_aux=use_inc,
        enc_v20=enc_v20,
        collect_history=use_hist,
    )

    decisions = 0
    updates = 0
    last_info: dict[str, float] = {}
    while decisions < int(total_decisions):
        prog = min(1.0, float(decisions) / float(max(1, int(total_decisions))))
        cur_lr = float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_idx = int(rng.choice(len(teacher_nets), p=w_arr))
        teacher = teacher_nets[t_idx]
        # DAgger schedule: first 45% teacher-driven, then anneal beta 1.0->0.0 to student-driven
        beta_dagger = 1.0 if prog < 0.45 else max(0.0, 1.0 - (prog - 0.45) / 0.35)
        actor_net = teacher if (rng.random() < beta_dagger) else student_net

        actor_net.eval()
        col.collect_rollout(
            buf,
            actor_net,
            None,
            horizon=int(horizon),
            use_bf16=use_bf16,
            gamma=0.999,
            lam=0.97,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=False,
            collect_inc_aux=use_inc,
            collect_history=use_hist,
        )
        n_tot = int(buf.cur_steps)
        if n_tot < 2:
            break
        decisions += n_tot
        student_net.train()
        perm_np = rng.permutation(n_tot)
        n_mb = max(1, int(round(float(n_tot) / float(minibatch_size))))
        chunks_np = [c for c in np.array_split(perm_np, n_mb) if len(c) >= 2]
        prep_meta = buf.prepare_epoch_minibatches(chunks_np)
        is_hl = getattr(student_net, "value_head", "mse") == "hl_gauss"

        for b0, b1, m0, m1, _mb_pk in prep_meta:
            mb, tgts, _ = buf.gather_prepared_minibatch(b0, b1, m0, m1, _mb_pk)
            bsz = int(b1 - b0)
            with torch.no_grad():
                t_out = forward_unified(teacher, mb, value_head="rl", compute_value=True, use_bf16=use_bf16)
                t_lp = t_out["logp"]
                t_v = _extract_expected_win_pred(teacher, t_out)
            ret_w = 0.5 * t_v + 0.5 * tgts["ret_win"].float()
            ret_m = tgts["ret_mgn"].float()

            optimizer.zero_grad(set_to_none=True)
            s_out = forward_unified(student_net, mb, value_head="rl", compute_value=True, use_bf16=use_bf16)
            l_pol, d_info = compute_dagger_policy_loss(
                s_out["logp"],
                t_lp,
                s_out["owner"],
                bsz,
                alpha_rkl=alpha_rkl,
                logit_z_coef=logit_z_coef,
                student_logits=s_out.get("pol_logits"),
            )
            if is_hl and s_out["val_logits"].ndim == 2 and s_out["val_logits"].shape[-1] > 1:
                l_v = hl_gauss_ce_loss(
                    s_out["val_logits"].float(),
                    ret_w,
                    num_bins=student_net.val_bins,
                    vmin=student_net.val_min,
                    vmax=student_net.val_max,
                    sigma_ratio=student_net.val_sigma_ratio,
                    edges=student_net.val_edges,
                ).mean()
                l_m = hl_gauss_ce_loss(
                    s_out["mgn_logits"].float(),
                    ret_m,
                    num_bins=student_net.margin_bins,
                    vmin=student_net.margin_min,
                    vmax=student_net.margin_max,
                    sigma_ratio=student_net.margin_sigma_ratio,
                    edges=student_net.mgn_edges,
                ).mean()
            else:
                vp = s_out["val_pred"].float() if "val_pred" in s_out else s_out["val_logits"].float().squeeze(-1)
                mp_ = s_out["mgn_pred_s"].float() if "mgn_pred_s" in s_out else s_out["mgn_logits"].float().squeeze(-1)
                l_v = 0.5 * (vp - ret_w).pow(2).mean()
                l_m = 0.5 * (mp_ - ret_m * 0.05).pow(2).mean()
            loss = l_pol + float(val_coef) * l_v + float(mgn_coef) * l_m
            if use_inc and "aux_inc_world" in s_out and "inc_aux_targets" in tgts and "inc_aux_weights" in tgts:
                itgt = tgts["inc_aux_targets"].float()
                iw = tgts["inc_aux_weights"].float()
                l_inc = (
                    F.smooth_l1_loss(s_out["aux_inc_world"].float(), itgt, reduction="none") * iw
                ).sum() / iw.sum().clamp_min(1.0)
                loss = loss + float(inc_aux_coef) * l_inc
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(student_net.parameters(), float(max_grad_norm)).item())
            optimizer.step()
            ema.update(student_net)
            last_info = dict(d_info, loss_v=float(l_v.item()), grad_norm=gn, decisions=float(decisions))
        updates += 1

    return {"decisions": decisions, "updates": updates, "last_info": last_info, "ema": ema}


def run_phase_c_hybrid_ppo(
    net: torch.nn.Module,
    exit_shards: Sequence[str | Path],
    *,
    prev_shards: Sequence[str | Path] = (),
    anchor_net: torch.nn.Module | None = None,
    device: torch.device = torch.device("cpu"),
    critic_warmup_decisions: int = 25_000_000,
    ppo_decisions: int = 350_000_000,
    envs_per_pool: int = 1024,
    horizon: int = 32,
    minibatch_size: int = 2048,
    lr_critic_warmup: float = 5.0e-5,
    lr: float = 1.5e-5,
    lr_min: float = 3.0e-6,
    max_grad_norm: float = 1.5,
    clip_eps: float = 0.2,
    dual_clip: float = 3.0,
    gamma: float = 0.999,
    lam: float = 0.985,
    ent_coef: float = 0.0011,
    logit_z_coef: float = 0.0015,
    inc_aux_coef: float = 0.05,
    anchor_kl_start: float = 0.03,
    anchor_kl_end: float = 0.005,
    exit_replay_frac: float = 0.15,
    w_pol_fast: float = 0.0,
    rgsc_restart_prob: float = 0.25,
    asym_selfplay_prob: float = 0.15,
    asym_exclude_tier_s: bool = True,
    map_pool: list[str] | None = None,
    map_weights: list[float] | None = None,
    ext_opp_nets: dict[int, torch.nn.Module] | None = None,
    ext_opp_groups: list[tuple[int, float]] | None = None,
    ext_opp_ckpts: Sequence[str] = (),
    ext_opp_fracs: Sequence[float] = (),
    rollout_cuda_graph: str = "off",
    stagger_rounds: int = 0,
    metrics_dir: str | Path | None = None,
    log_every: int = 10,
    save_every_m: float = 0.0,
    seed: int = 20351200,
    threads: int = 6,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Phase C: Critic-Only Warmup (`0.0` policy drift) + 15% ExIt-Replay-Anchored PPO / 2D-RGSC.

    Directly prevents both historical failure modes:
      - Step C1 aligns `V_rl` on-policy before unfreezing policy (eliminates `M6-Pro` critic shock).
      - Step C2 anchors policy with decaying `Anchor-KL (0.03 -> 0.005)` toward Phase-B `pi_ExIt`
        and co-trains `V_search + A_Q + pi_imp` on `15%` ExIt replay minibatches every update so
        `V_search` never reverts to `V^{pi_0}` (auditing `v_search_ece` before & after Phase C).
    Emits full `ci_redteam_gate.sh --audit-metrics`-compatible `config.json` + `metrics.jsonl`
    when `metrics_dir` is provided.
    """
    assert_safe_seed(seed, span=max(1, 2 * int(envs_per_pool)), name="seed")
    net.to(device)
    if (getattr(net, "enc_v20", False) or getattr(net, "use_v20_public_history", False)) and hasattr(
        net, "strict_v20_inputs"
    ):
        net.strict_v20_inputs = True
    if anchor_net is None:
        anchor_net = copy.deepcopy(net).to(device)
    anchor_net.to(device).eval()
    if (getattr(anchor_net, "enc_v20", False) or getattr(anchor_net, "use_v20_public_history", False)) and hasattr(
        anchor_net, "strict_v20_inputs"
    ):
        anchor_net.strict_v20_inputs = True
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    enc_v = int(getattr(net, "encoder_version", 18))
    enc_v20 = bool(getattr(net, "enc_v20", False))
    use_hist = bool(getattr(net, "use_v20_public_history", False))
    use_inc = bool(getattr(net, "use_inc_aux", False))
    is_hl = getattr(net, "value_head", "mse") == "hl_gauss"
    mp = map_pool if map_pool is not None else parse_map_pool_arg("25maps")
    asym_excl = ["map0", "plana"] if (asym_exclude_tier_s and float(asym_selfplay_prob) > 0.0) else None

    is_rocm_dev = bool(getattr(torch.version, "hip", None))
    use_rollout_cg = (
        device.type == "cuda"
        and hasattr(net, "forward_act")
        and (
            str(rollout_cuda_graph) == "on"
            or (str(rollout_cuda_graph) == "auto" and not is_rocm_dev)
        )
    )
    cg_b_buckets = tuple(sorted(set(CudaGraphRolloutRunner.DEFAULT_BATCH_BUCKETS) | {int(envs_per_pool)}))
    shared_cg_pool: Any | None = None
    shared_cg_stream: torch.cuda.Stream | None = None
    rollout_cg_runner: CudaGraphRolloutRunner | None = None
    if use_rollout_cg:
        shared_cg_pool, shared_cg_stream = CudaGraphRolloutRunner.create_shared_resources(device)
        rollout_cg_runner = CudaGraphRolloutRunner(
            net,
            batch_buckets=cg_b_buckets,
            use_bf16=use_bf16,
            graph_pool=shared_cg_pool,
            capture_stream=shared_cg_stream,
        )

    mixed_opp_orch: MixedOpponentOrchestrator | None = None
    active_opp_nets: dict[int, torch.nn.Module] | None = ext_opp_nets
    opp_cg_runners: dict[int, CudaGraphRolloutRunner | None] | None = None
    active_groups: list[tuple[int, float]] = list(ext_opp_groups or [])
    e_ckpts = [str(c).strip() for c in ext_opp_ckpts if str(c).strip()]
    if e_ckpts:
        e_fracs = [float(x) for x in ext_opp_fracs] if ext_opp_fracs else [0.08] * len(e_ckpts)
        if len(e_fracs) != len(e_ckpts):
            raise ValueError(f"ext_opp_fracs len {len(e_fracs)} != ext_opp_ckpts len {len(e_ckpts)}")
        mixed_opp_orch = MixedOpponentOrchestrator(
            pfsp_template=None,
            pfsp_frac=0.0,
            pfsp_start_decisions=1 << 60,
            ext_ckpt_paths=e_ckpts,
            ext_fracs=e_fracs,
            ext_start_decisions=0,
            ext_anneal_start_m=1e9,
            ext_anneal_end_m=1e9,
            ext_retire_wr=0.0,
            ext_retire_min_games=1000,
            encoder_version=enc_v,
            max_seats=int(getattr(net, "max_seats", 2)),
            device=device,
            use_cuda_graph=use_rollout_cg,
            use_bf16=use_bf16,
            cg_batch_buckets=cg_b_buckets,
            shared_cg_pool=shared_cg_pool,
            shared_cg_stream=shared_cg_stream,
            enc_v20=enc_v20,
            use_v20_public_history=use_hist,
        )
        active_opp_nets = mixed_opp_orch.opp_nets
        opp_cg_runners = mixed_opp_orch.opp_cg_runners if use_rollout_cg else None
        active_groups = mixed_opp_orch.compute_active_groups(0, 0)

    has_shards = len(list(exit_shards)) > 0
    sampler_tr = (
        SlidingWindowShardSampler(
            exit_shards, prev_shards=prev_shards, current_weight=0.70, split="train", seed=seed + 11
        )
        if has_shards
        else None
    )
    sampler_val = (
        SlidingWindowShardSampler(exit_shards, prev_shards=(), current_weight=1.0, split="val", seed=seed + 13)
        if has_shards
        else None
    )

    vsearch_ece_before = (
        evaluate_exit_validation(net, sampler_val, device, use_bf16=use_bf16)["val_vsearch_ece"]
        if sampler_val is not None
        else 0.0
    )

    pool_frac = float(sum(f for _, f in active_groups)) if active_groups else 0.0
    buf = GpuRolloutBuffer(
        max_steps=2 * int(envs_per_pool) * int(horizon),
        device=device,
        encoder_version=enc_v,
        privileged=True,
        pack_len_align=16,
        collect_inc_aux=use_inc,
        enc_v20=enc_v20,
        collect_v20=enc_v20,
        collect_history=use_hist,
    )
    col = PipelinedPpoCollector(
        envs_per_pool=int(envs_per_pool),
        base_seed=int(seed),
        num_threads=int(threads),
        encoder_version=enc_v,
        privileged=True,
        pool_fraction=pool_frac,
        init_pool_active=(pool_frac > 0.0),
        max_decisions=2500,
        device=device,
        num_pools=2,
        map_pool=mp,
        map_weights=map_weights,
        asym_selfplay_prob=float(asym_selfplay_prob) if len(mp) > 1 else 0.0,
        asym_excluded_maps=asym_excl,
        pack_len_align=16,
        collect_inc_aux=use_inc,
        enc_v20=enc_v20,
        collect_history=use_hist,
        rgsc_restart_prob=float(rgsc_restart_prob),
        rgsc_min_turn=12,
        rgsc_max_turn=30,
    )
    if active_groups:
        col.set_group_fractions(active_groups, immediate=True)

    metrics_f = None
    mdir_path: Path | None = None
    if metrics_dir is not None and str(metrics_dir).strip():
        mdir_path = Path(metrics_dir)
        mdir_path.mkdir(parents=True, exist_ok=True)
        cfg_dump = {
            "mode": "phase_c_hybrid_ppo",
            "seed": int(seed),
            "critic_warmup_decisions": int(critic_warmup_decisions),
            "ppo_decisions": int(ppo_decisions),
            "envs_per_pool": int(envs_per_pool),
            "horizon": int(horizon),
            "minibatch_size": int(minibatch_size),
            "lr_critic_warmup": float(lr_critic_warmup),
            "lr": float(lr),
            "lr_min": float(lr_min),
            "max_grad_norm": float(max_grad_norm),
            "ent_coef": float(ent_coef),
            "logit_z_coef": float(logit_z_coef),
            "inc_aux_coef": float(inc_aux_coef),
            "anchor_kl_start": float(anchor_kl_start),
            "anchor_kl_end": float(anchor_kl_end),
            "exit_replay_frac": float(exit_replay_frac),
            "w_pol_fast": float(w_pol_fast),
            "rgsc_restart_prob": float(rgsc_restart_prob),
            "asym_selfplay_prob": float(asym_selfplay_prob),
            "rollout_cuda_graph": bool(use_rollout_cg),
            "map_pool": list(mp),
            "ext_opp_ckpts": list(e_ckpts),
            "ext_opp_fracs": [float(f) for _, f in active_groups],
        }
        (mdir_path / "config.json").write_text(json.dumps(cfg_dump, indent=2), encoding="utf-8")
        metrics_f = (mdir_path / "metrics.jsonl").open("w", encoding="utf-8")

    rng = np.random.default_rng(int(seed) + 31)
    critic_warmup_drift = 0.0
    warmup_dec = 0
    ppo_dec = 0
    exit_replay_steps = 0
    last_anchor_kl = float(anchor_kl_start)
    total_nan_skips = 0
    total_trunc = 0
    update_idx = 0
    t_c0 = time.perf_counter()

    def _get_opp_cg_counts() -> tuple[int, int]:
        if mixed_opp_orch is not None:
            return mixed_opp_orch.opp_cg_stats()
        return 0, 0

    try:
        if int(stagger_rounds) > 0:
            stag_s = col.stagger_envs(
                net,
                active_opp_nets,
                rounds=int(stagger_rounds),
                horizon=16,
                use_bf16=use_bf16,
                rollout_graph_runner=rollout_cg_runner,
                opp_graph_runners=opp_cg_runners,
            )
            print(
                f"[PHASE-C STAGGER] R={stagger_rounds}x16 ({stag_s:.2f}s) | cg={use_rollout_cg} | "
                f"opp_groups={active_groups} | buf_vram={buf.vram_mb():.0f}MB",
                flush=True,
            )

        # ---- Step C1: Critic-Only Warmup (policy & encoder strictly frozen: 0.0 drift!) ----
        if int(critic_warmup_decisions) > 0:
            frozen_snap = set_critic_only_requires_grad(net, critic_only=True)
            critic_params = [p for p in net.parameters() if p.requires_grad]
            cw_upd = 0
            if critic_params:
                opt_cw = make_standard_adamw(critic_params, lr=lr_critic_warmup, weight_decay=1.0e-4)
                while warmup_dec < int(critic_warmup_decisions):
                    net.eval()
                    r_st = col.collect_rollout(
                        buf,
                        net,
                        active_opp_nets,
                        horizon=int(horizon),
                        use_bf16=use_bf16,
                        gamma=gamma,
                        lam=lam,
                        turn_gae=True,
                        margin_reward_coef=0.0,
                        collect_aux=False,
                        collect_inc_aux=use_inc,
                        collect_history=use_hist,
                        rollout_graph_runner=rollout_cg_runner,
                        opp_graph_runners=opp_cg_runners,
                    )
                    col.drain_audits()
                    n_tot = int(buf.cur_steps)
                    if n_tot < 2:
                        break
                    warmup_dec += n_tot
                    cw_upd += 1
                    net.train()
                    perm_np = rng.permutation(n_tot)
                    n_mb = max(1, int(round(float(n_tot) / float(minibatch_size))))
                    chunks_np = [c for c in np.array_split(perm_np, n_mb) if len(c) >= 2]
                    prep_meta = buf.prepare_epoch_minibatches(chunks_np)
                    lv_acc = lm_acc = 0.0
                    mb_cnt = 0
                    for b0, b1, m0, m1, mb_pk in prep_meta:
                        mb, tgts, _ = buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
                        opt_cw.zero_grad(set_to_none=True)
                        out = forward_unified(net, mb, value_head="rl", compute_value=True, use_bf16=use_bf16)
                        rw = tgts["ret_win"].float()
                        rm = tgts["ret_mgn"].float()
                        td_v = tgts["td_valid"].float()
                        td_den = td_v.sum().clamp_min(1.0)
                        if is_hl and out["val_logits"].ndim == 2 and out["val_logits"].shape[-1] > 1:
                            lv = hl_gauss_ce_loss(
                                out["val_logits"].float(),
                                rw,
                                vmin=net.val_min,
                                vmax=net.val_max,
                                sigma_ratio=net.val_sigma_ratio,
                                edges=net.val_edges,
                                mask=td_v,
                            )
                            lm = hl_gauss_ce_loss(
                                out["mgn_logits"].float(),
                                rm,
                                vmin=net.margin_min,
                                vmax=net.margin_max,
                                sigma_ratio=net.margin_sigma_ratio,
                                edges=net.mgn_edges,
                                mask=td_v,
                            )
                        else:
                            vp = out["val_pred"].float() if "val_pred" in out else out["val_logits"].float().squeeze(-1)
                            mp_ = out["mgn_pred_s"].float() if "mgn_pred_s" in out else out["mgn_logits"].float().squeeze(-1)
                            lv = 0.5 * ((vp - rw).pow(2) * td_v).sum() / td_den
                            lm = 0.5 * ((mp_ - rm * 0.05).pow(2) * td_v).sum() / td_den
                        cw_loss = 0.5 * lv + 0.25 * lm
                        if (
                            use_inc
                            and float(inc_aux_coef) > 0.0
                            and "aux_inc_world" in out
                            and "inc_aux_targets" in tgts
                            and "inc_aux_weights" in tgts
                        ):
                            itgt = tgts["inc_aux_targets"].float()
                            iw = tgts["inc_aux_weights"].float()
                            l_inc = (
                                F.smooth_l1_loss(out["aux_inc_world"].float(), itgt, reduction="none") * iw
                            ).sum() / iw.sum().clamp_min(1.0)
                            cw_loss = cw_loss + float(inc_aux_coef) * l_inc
                        cw_loss.backward()
                        gn_cw = float(torch.nn.utils.clip_grad_norm_(critic_params, float(max_grad_norm)).item())
                        if math.isfinite(float(cw_loss.item())) and math.isfinite(gn_cw):
                            opt_cw.step()
                            lv_acc += float(lv.item())
                            lm_acc += float(lm.item())
                            mb_cnt += 1
                        else:
                            opt_cw.zero_grad(set_to_none=True)
                            total_nan_skips += 1
                    if log_every > 0 and (cw_upd == 1 or cw_upd % log_every == 0 or warmup_dec >= int(critic_warmup_decisions)):
                        print(
                            f"[PHASE-C1 WARMUP upd={cw_upd}] dec={warmup_dec/1e6:.2f}/{critic_warmup_decisions/1e6:.2f}M "
                            f"lv={lv_acc/max(1,mb_cnt):.4f} lm={lm_acc/max(1,mb_cnt):.4f} "
                            f"ev={r_st['ev_win']:.3f}/{r_st['ev_mgn']:.3f} "
                            f"cg_fb={(rollout_cg_runner.eager_fallbacks if rollout_cg_runner else 0)}",
                            flush=True,
                        )
            critic_warmup_drift = verify_zero_drift(net, frozen_snap)
            assert critic_warmup_drift == 0.0, f"Critic warmup policy/enc drift={critic_warmup_drift}!"
            set_critic_only_requires_grad(net, critic_only=False)
            print(
                f"[PHASE-C1 DONE] warmup_dec={warmup_dec:,} frozen_drift={critic_warmup_drift:.1e} ({time.perf_counter()-t_c0:.1f}s)",
                flush=True,
            )

        # ---- Step C2: Replay-Anchored Hybrid PPO + 2D-RGSC ----
        for name, p in net.named_parameters():
            p.requires_grad_(not _is_obs_or_belief_param(name))
        trainable_params = [p for p in net.parameters() if p.requires_grad]
        optimizer = make_standard_adamw(trainable_params, lr=lr, weight_decay=1.0e-4)
        ema = ModelEMA(net, decay=0.992)
        audits_accum: list[dict[str, Any]] = []
        trunc_win = 0
        t_ppo0 = time.perf_counter()
        next_save_dec = int(save_every_m * 1e6) if float(save_every_m) > 0.0 else (1 << 60)

        while ppo_dec < int(ppo_decisions):
            t_u0 = time.perf_counter()
            if update_idx > 0 and update_idx % 20 == 0:
                mem_g = mem_available_gib()
                if mem_g < 4.0:
                    raise RuntimeError(f"Phase-C MemAvailable dropped below 4.0 GiB: {mem_g:.2f} GiB")

            prog = min(1.0, float(ppo_dec) / float(max(1, int(ppo_decisions))))
            cur_lr = float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * prog))
            cur_anch_coef = linear_decay(anchor_kl_start, anchor_kl_end, prog)
            last_anchor_kl = cur_anch_coef
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            net.eval()
            r_stats = col.collect_rollout(
                buf,
                net,
                active_opp_nets,
                horizon=int(horizon),
                use_bf16=use_bf16,
                gamma=gamma,
                lam=lam,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=False,
                collect_inc_aux=use_inc,
                collect_history=use_hist,
                rollout_graph_runner=rollout_cg_runner,
                opp_graph_runners=opp_cg_runners,
            )
            audits = col.drain_audits()
            if audits:
                audits_accum.extend(audits)
                if mixed_opp_orch is not None:
                    mixed_opp_orch.record_audits(audits, None, 0)
            n_tot = int(buf.cur_steps)
            if n_tot < 2:
                break
            ppo_dec += n_tot
            update_idx += 1
            trunc_win += int(r_stats.get("n_trunc", 0))
            total_trunc += int(r_stats.get("n_trunc", 0))

            net.train()
            perm_np = rng.permutation(n_tot)
            n_mb = max(1, int(round(float(n_tot) / float(minibatch_size))))
            chunks_np = [c for c in np.array_split(perm_np, n_mb) if len(c) >= 2]
            prep_meta = buf.prepare_epoch_minibatches(chunks_np)

            st_pg = st_val = st_mgn = st_ex = st_ent = st_kl = st_anch = st_clip = st_gn = 0.0
            n_step_ok = 0
            for b0, b1, m0, m1, mb_pk in prep_meta:
                mb, tgts, _ = buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
                bsz = int(b1 - b0)
                old_lp = tgts["old_logp"].float()
                chosen_flat = tgts["chosen_in_mb"].long()
                adv = tgts["adv"].float()
                adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
                rw = tgts["ret_win"].float()
                rm = tgts["ret_mgn"].float()
                td_v = tgts["td_valid"].float()
                td_den = td_v.sum().clamp_min(1.0)

                with torch.no_grad():
                    anch_lp = forward_unified(
                        anchor_net, mb, value_head="rl", compute_value=False, use_bf16=use_bf16
                    )["logp"]

                optimizer.zero_grad(set_to_none=True)
                out = forward_unified(net, mb, value_head="rl", compute_value=True, use_bf16=use_bf16)
                logp_all = out["logp"].float()
                owner = out["owner"].long()
                new_lp = logp_all.index_select(0, chosen_flat)
                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_obj = torch.minimum(surr1, surr2)
                if dual_clip > 1.0:
                    pg_obj = torch.where(adv < 0.0, torch.maximum(pg_obj, float(dual_clip) * adv), pg_obj)
                l_pg = -pg_obj.mean()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

                if "entropy" in out:
                    ent = out["entropy"].float().mean()
                else:
                    p_cur = torch.exp(logp_all)
                    ent = segment_sum(-(p_cur * logp_all), owner, bsz).mean()

                p_anch = torch.exp(anch_lp.float())
                l_anch = segment_sum(p_anch * (anch_lp.float() - logp_all), owner, bsz).clamp_min(0.0).mean()

                if is_hl and out["val_logits"].ndim == 2 and out["val_logits"].shape[-1] > 1:
                    lv = hl_gauss_ce_loss(
                        out["val_logits"].float(),
                        rw,
                        vmin=net.val_min,
                        vmax=net.val_max,
                        sigma_ratio=net.val_sigma_ratio,
                        edges=net.val_edges,
                        mask=td_v,
                    )
                    lm = hl_gauss_ce_loss(
                        out["mgn_logits"].float(),
                        rm,
                        vmin=net.margin_min,
                        vmax=net.margin_max,
                        sigma_ratio=net.margin_sigma_ratio,
                        edges=net.mgn_edges,
                        mask=td_v,
                    )
                else:
                    vp = out["val_pred"].float() if "val_pred" in out else out["val_logits"].float().squeeze(-1)
                    mp_ = out["mgn_pred_s"].float() if "mgn_pred_s" in out else out["mgn_logits"].float().squeeze(-1)
                    lv = 0.5 * ((vp - rw).pow(2) * td_v).sum() / td_den
                    lm = 0.5 * ((mp_ - rm * 0.05).pow(2) * td_v).sum() / td_den

                loss = l_pg - float(ent_coef) * ent + 0.5 * lv + 0.25 * lm + cur_anch_coef * l_anch
                if float(logit_z_coef) > 0.0:
                    if "logit_z_loss" in out:
                        loss = loss + float(logit_z_coef) * out["logit_z_loss"].float().mean()
                    elif "logit_z" in out:
                        loss = loss + float(logit_z_coef) * out["logit_z"].float().mean()
                if (
                    use_inc
                    and float(inc_aux_coef) > 0.0
                    and "aux_inc_world" in out
                    and "inc_aux_targets" in tgts
                    and "inc_aux_weights" in tgts
                ):
                    itgt = tgts["inc_aux_targets"].float()
                    iw = tgts["inc_aux_weights"].float()
                    l_inc = (
                        F.smooth_l1_loss(out["aux_inc_world"].float(), itgt, reduction="none") * iw
                    ).sum() / iw.sum().clamp_min(1.0)
                    loss = loss + float(inc_aux_coef) * l_inc

                # 15% ExIt Replay Co-Training (keeps V_search + A_Q + pi_imp calibrated during PPO!)
                l_ex_val = 0.0
                if sampler_tr is not None and float(exit_replay_frac) > 0.0:
                    ex_bsz = max(8, int(round(float(minibatch_size) * float(exit_replay_frac))))
                    ex_b, ex_t, ex_m, _ = sampler_tr.sample_minibatch(
                        ex_bsz, device=device, include_priv=True, include_options=True
                    )
                    ex_out = forward_unified(net, ex_b, value_head="search", compute_value=True, use_bf16=use_bf16)
                    l_ex, _ = compute_exit_loss(
                        ex_out, ex_t, ex_m, net=net, w_pol_fast=w_pol_fast, aq_coef=0.25
                    )
                    loss = loss + float(exit_replay_frac) * l_ex
                    l_ex_val = float(l_ex.detach().item())
                    exit_replay_steps += 1

                loss.backward()
                gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
                loss_f = float(loss.detach().item())
                gn_f = float(gn_t.detach().item())
                if not (math.isfinite(loss_f) and math.isfinite(gn_f)):
                    optimizer.zero_grad(set_to_none=True)
                    total_nan_skips += 1
                    continue
                optimizer.step()
                n_step_ok += 1
                st_pg += float(l_pg.detach().item())
                st_val += float(lv.detach().item())
                st_mgn += float(lm.detach().item())
                st_ex += l_ex_val
                st_ent += float(ent.detach().item())
                st_kl += float(approx_kl.item())
                st_anch += float(l_anch.detach().item())
                st_clip += float(clip_frac.item())
                st_gn += gn_f

            ema.update(net)

            is_final_upd = ppo_dec >= int(ppo_decisions)
            if (log_every > 0 and (update_idx == 1 or update_idx % log_every == 0 or is_final_upd)) or (
                metrics_f is not None and is_final_upd
            ):
                t_u1 = time.perf_counter()
                upd_decs = float(n_tot) / max(1e-6, t_u1 - t_u0)
                e2e_decs = float(ppo_dec) / max(1e-6, t_u1 - t_ppo0)
                aud_sum = _summarize_audits(audits_accum)
                audits_accum.clear()
                health = _collect_model_health_stats(net) if hasattr(net, "named_parameters") else {}
                opp_cg_h, opp_cg_f = _get_opp_cg_counts()
                rgsc_st = col.rgsc_stats()
                den_s = float(max(1, n_step_ok))
                row = {
                    "update": int(update_idx),
                    "decisions": int(ppo_dec),
                    "dec_s_upd": round(upd_decs, 1),
                    "dec_s_e2e": round(e2e_decs, 1),
                    "lr": cur_lr,
                    "anchor_kl_coef": round(cur_anch_coef, 5),
                    "loss_pol": round(st_pg / den_s, 5),
                    "loss_val": round(st_val / den_s, 4),
                    "loss_mgn": round(st_mgn / den_s, 4),
                    "loss_exit": round(st_ex / den_s, 4),
                    "ent": round(st_ent / den_s, 4),
                    "kl": round(st_kl / den_s, 5),
                    "anchor_kl": round(st_anch / den_s, 5),
                    "clip": round(st_clip / den_s, 4),
                    "grad_norm": round(st_gn / den_s, 4),
                    "nan_skips": int(total_nan_skips),
                    "ev_win": round(float(r_stats.get("ev_win", 0.0)), 4),
                    "ev_mgn": round(float(r_stats.get("ev_mgn", 0.0)), 4),
                    "n_trunc": int(trunc_win),
                    "cg_hits": int(rollout_cg_runner.graph_hits if rollout_cg_runner is not None else 0),
                    "cg_fb": int(rollout_cg_runner.eager_fallbacks if rollout_cg_runner is not None else 0),
                    "opp_cg_hits": int(opp_cg_h),
                    "opp_cg_fb": int(opp_cg_f),
                    "v20_pol_side_rms": round(float(health.get("v20_pol_side_rms", 0.0)), 6),
                    "v20_val_side_rms": round(float(health.get("v20_val_side_rms", 0.0)), 6),
                    "rgsc_prb_sz": int(rgsc_st.get("prb_len", 0)),
                    "rgsc_restarts": int(rgsc_st.get("restarts", 0)),
                    "opp_wr_groups": (mixed_opp_orch.group_wr_summary() if mixed_opp_orch is not None else {}),
                    "ef": round(
                        (float(aud_sum.get("avg_vp", 0.0)) + 114.0) / max(1.0, float(aud_sum.get("avg_turns", 30.0))),
                        3,
                    )
                    if aud_sum.get("games", 0) > 0
                    else 0.0,
                    "audit": aud_sum,
                }
                trunc_win = 0
                if metrics_f is not None:
                    metrics_f.write(json.dumps(row) + "\n")
                    metrics_f.flush()
                rss_gib = get_process_rss_bytes() / (1024.0**3)
                print(
                    f"[PHASE-C2 upd={update_idx}] dec={ppo_dec/1e6:.2f}/{ppo_decisions/1e6:.2f}M "
                    f"({e2e_decs/1e3:.1f}k dec/s) ent={row['ent']:.4f} kl={row['kl']:.5f} akl={row['anchor_kl']:.4f} "
                    f"gn={row['grad_norm']:.3f} lv={row['loss_val']:.4f} lex={row['loss_exit']:.4f} "
                    f"ev={row['ev_win']:.3f} cg_fb={row['cg_fb']}/{row['opp_cg_fb']} nan={total_nan_skips} "
                    f"EF={row['ef']:.2f} RSS={rss_gib:.2f}GiB",
                    flush=True,
                )

            if mdir_path is not None and ppo_dec >= next_save_dec:
                save_ppo_checkpoint(
                    mdir_path / "latest_phase_c.pt",
                    ema.ema,
                    ema=ema,
                    optimizer=None,
                    meta={"phase_c_decisions": int(ppo_dec), "phase_c_updates": int(update_idx)},
                )
                next_save_dec += int(float(save_every_m) * 1e6)

        vsearch_ece_after = (
            evaluate_exit_validation(ema.ema, sampler_val, device, use_bf16=use_bf16)["val_vsearch_ece"]
            if sampler_val is not None
            else 0.0
        )
    finally:
        if metrics_f is not None:
            metrics_f.close()
        if sampler_tr is not None:
            sampler_tr.close()
        if sampler_val is not None:
            sampler_val.close()

    opp_cg_h, opp_cg_f = _get_opp_cg_counts()
    return {
        "warmup_decisions": warmup_dec,
        "critic_warmup_drift": critic_warmup_drift,
        "ppo_decisions": ppo_dec,
        "ppo_updates": update_idx,
        "exit_replay_steps": exit_replay_steps,
        "final_anchor_kl_coef": last_anchor_kl,
        "nan_skips": int(total_nan_skips),
        "total_trunc": int(total_trunc),
        "cg_hits": int(rollout_cg_runner.graph_hits if rollout_cg_runner is not None else 0),
        "cg_fb": int(rollout_cg_runner.eager_fallbacks if rollout_cg_runner is not None else 0),
        "opp_cg_hits": int(opp_cg_h),
        "opp_cg_fb": int(opp_cg_f),
        "vsearch_ece_before": vsearch_ece_before,
        "vsearch_ece_after": vsearch_ece_after,
        "metrics_path": str(mdir_path / "metrics.jsonl") if mdir_path is not None else "",
        "ema": ema,
    }


def run_phase_d_consolidation(
    net: torch.nn.Module,
    current_shards: Sequence[str | Path],
    *,
    prev_shards: Sequence[str | Path] = (),
    device: torch.device = torch.device("cpu"),
    steps: int = 500,
    minibatch_size: int = 2048,
    grad_accum: int = 1,
    lr: float = 5.0e-6,
    warmup_steps: int = 50,
    adam_eps: float = 1.0e-4,
    anchor_kl_coef: float = 0.05,
    val_coef: float = 0.10,
    mgn_coef: float = 0.05,
    anchor_val_coef: float = 0.30,
    val_lr_mult: float = 0.15,
    val_wd: float = 1.0e-2,
    val_enc_grad_scale: float = -1.0,
    full_pcr_frac: float = 0.50,
    mix_shards: int = 4,
    beta_imp_override: float = 8.0,
    val_every: int = 50,
    select_best_val: bool = True,
    max_grad_norm: float = 1.5,
    seed: int = 20351300,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Phase D Low-LR Search-Value & Q Consolidation with tight policy Anchor-KL (`0.05`)."""
    anchor = copy.deepcopy(net).to(device).eval()
    return run_phase_b_exit(
        net,
        current_shards,
        prev_shards=prev_shards,
        current_weight=0.70,
        device=device,
        steps=steps,
        minibatch_size=minibatch_size,
        grad_accum=grad_accum,
        lr=lr,
        lr_min=lr * 0.2,
        warmup_steps=warmup_steps,
        adam_eps=adam_eps,
        max_grad_norm=max_grad_norm,
        w_pol_fast=0.0,
        val_coef=val_coef,
        mgn_coef=mgn_coef,
        anchor_val_coef=anchor_val_coef,
        val_lr_mult=val_lr_mult,
        val_wd=val_wd,
        val_enc_grad_scale=val_enc_grad_scale,
        anchor_net=anchor,
        anchor_kl_coef=anchor_kl_coef,
        full_pcr_frac=full_pcr_frac,
        mix_shards=mix_shards,
        beta_imp_override=beta_imp_override,
        val_every=val_every,
        select_best_val=select_best_val,
        seed=seed,
        use_bf16=use_bf16,
    )



def load_remix_checkpoint(
    path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load either an `Arkos22ESNet` checkpoint or a legacy `FastArkNovaPPONet` checkpoint."""
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and (raw.get("arch") == "arkos22_es" or "arkos22_cfg" in raw):
        from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet

        cfg_d = raw.get("arkos22_cfg") or raw.get("model_cfg") or {}
        cfg = Arkos22Config(**cfg_d) if isinstance(cfg_d, dict) else cfg_d
        net = Arkos22ESNet(cfg).to(device)
        sd = (raw.get("ema_model") if (use_ema and raw.get("ema_model")) else None) or raw.get("model") or raw
        net.load_state_dict(sd, strict=True)
        return net, dict(raw)
    return load_ppo_checkpoint(str(path), device, use_ema=use_ema)

def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 2.2 ReMix-ExIt Trainer (DAgger / ExIt / Hybrid PPO / Consolidate).")
    ap.add_argument("--mode", type=str, required=True, choices=["dagger", "exit", "ppo", "consolidate"])
    ap.add_argument("--init-from", type=str, required=True, help="Source checkpoint path")
    ap.add_argument("--out", type=str, required=True, help="Output checkpoint path")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON metrics report path")
    ap.add_argument("--shards", type=str, default="", help="CSV of current-gen shard paths/dirs")
    ap.add_argument("--prev-shards", type=str, default="", help="CSV of prev-gen shard paths/dirs (30%% sliding window)")
    ap.add_argument("--current-weight", type=float, default=0.70)
    ap.add_argument("--anchor-ckpt", type=str, default="", help="Optional anchor checkpoint for Anchor-KL")
    ap.add_argument("--teacher-ckpts", type=str, default="", help="CSV of frozen teachers for --mode dagger")
    ap.add_argument("--teacher-weights", type=str, default="0.75,0.15,0.10", help="CSV weights for --mode dagger")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--total-decisions", type=int, default=50_000_000)
    ap.add_argument("--critic-warmup-decisions", type=int, default=25_000_000)
    ap.add_argument("--envs-per-pool", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--minibatch-size", type=int, default=2048, help="Local RX 9070 default 2048; G4 Blackwell 4096")
    ap.add_argument("--grad-accum", type=int, default=1, help="Micro-batch gradient accumulation steps in Phase B/D")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=100, help="Linear LR warmup steps in Phase B/D")
    ap.add_argument("--adam-eps", type=float, default=1.0e-4, help="AdamW epsilon in Phase B/D (1e-4 prevents fresh-AdamW Hessian spikes)")
    ap.add_argument("--max-grad-norm", type=float, default=1.5)
    ap.add_argument("--full-pcr-frac", type=float, default=0.50, help="Stratified full_pcr & cc>=2 minibatch fraction in Phase B/D")
    ap.add_argument("--mix-shards", type=int, default=4, help="Number of distinct shards mixed per minibatch in Phase B/D")
    ap.add_argument("--beta-imp-override", type=float, default=8.0, help="Recompute Completed-Q pi_imp from live anchor_net prior at beta (>0; <=0 uses shard pi_imp)")
    ap.add_argument("--w-pol-fast", type=float, default=0.0, help="CB-1: 0.25 in Gen 0, 0.0 in Gen 1+")
    ap.add_argument("--w-confirm", type=float, default=1.0, help="Weight on non-searched confirmation frames in Phase B ExIt")
    ap.add_argument("--val-coef", type=float, default=0.10, help="Phase B/D pure-z win value loss coef (ZERO q_root blend)")
    ap.add_argument("--mgn-coef", type=float, default=0.05, help="Phase B/D pure-z margin value loss coef")
    ap.add_argument("--anchor-val-coef", type=float, default=0.30, help="Phase B/D anchor-value MSE/KL coef toward frozen anchor_net (ZERO q_root blend)")
    ap.add_argument("--val-lr-mult", type=float, default=0.15, help="Phase B/D critic parameter-group LR multiplier")
    ap.add_argument("--val-wd", type=float, default=1.0e-2, help="Phase B/D critic parameter-group weight decay (<0 uses base weight_decay)")
    ap.add_argument("--val-enc-grad-scale", type=float, default=-2.0, help="Critic->encoder grad scale in Phase B/D (-2=auto: 0.0 on FastArkNovaPPONet, native on Arkos22ESNet; -1=keep native; >=0=explicit)")
    ap.add_argument("--val-every", type=int, default=50, help="Evaluate strided TRAIN & VAL every N steps in Phase B/D (0=end only)")
    ap.add_argument("--val-max-samples", type=int, default=36000, help="Max strided validation samples across all shards")
    ap.add_argument("--no-select-best-val", action="store_true", default=False, help="Disable best-val EMA selection in Phase B/D")
    ap.add_argument("--alpha-rkl", type=float, default=0.35, help="CB-1 DAgger Reverse-KL balance")
    ap.add_argument("--anchor-kl-start", type=float, default=0.03)
    ap.add_argument("--anchor-kl-end", type=float, default=0.005)
    ap.add_argument("--exit-replay-frac", type=float, default=0.15)
    ap.add_argument("--rgsc-restart-prob", type=float, default=0.25)
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--map-weights", type=str, default="", help="'' (uniform) or 'family_balanced'")
    ap.add_argument("--ext-opp-ckpts", type=str, default="", help="Optional CSV of heterogeneous frozen external opponent ckpts for Phase C PPO")
    ap.add_argument("--ext-opp-fracs", type=str, default="", help="CSV of external opponent slot fractions matching --ext-opp-ckpts")
    ap.add_argument("--rollout-cuda-graph", type=str, default="off", choices=["auto", "on", "off"], help="Native CUDA/HIP Graph rollout runner in Phase C PPO")
    ap.add_argument("--stagger-rounds", type=int, default=16, help="Zero-bias R*16 env staggering before Phase C PPO (0=off)")
    ap.add_argument("--metrics-dir", type=str, default="", help="Directory for Phase C config.json + metrics.jsonl (defaults to parent of --out in --mode ppo)")
    ap.add_argument("--log-every", type=int, default=10, help="Log & flush metrics.jsonl every N PPO updates")
    ap.add_argument("--save-every-m", type=float, default=25.0, help="Save latest_phase_c.pt every N million decisions (0=off)")
    ap.add_argument("--seed", type=int, default=20351100)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--fused-adam", action="store_true", default=False, help="FORBIDDEN on ROCm/HIP")
    ap.add_argument("--fit-vobs-search", action="store_true", default=False, help="Run pure-MC V_obs_search after Phase D")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    device = torch.device(args.device)
    assert_no_fused_adam_on_rocm(args.fused_adam, device)
    assert_safe_seed(args.seed, span=max(1, 2 * int(args.envs_per_pool)), name="seed")
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    cur_shards = [s.strip() for s in args.shards.split(",") if s.strip()]
    prev_shards = [s.strip() for s in args.prev_shards.split(",") if s.strip()]

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB (WSL2 safety floor)")

        net, meta = load_remix_checkpoint(args.init_from, device, use_ema=True)
        anch_net = None
        if args.anchor_ckpt.strip():
            anch_net, _ = load_remix_checkpoint(args.anchor_ckpt, device, use_ema=True)

        mp = parse_map_pool_arg(args.map_pool)
        mw: list[float] | None = None
        if args.map_weights.strip().lower() in ("family_balanced", "family", "17family"):
            import arknova_rs

            mw = list(arknova_rs.family_balanced_weights(mp))

        eff_val_enc_grad_scale = (
            (0.0 if isinstance(net, FastArkNovaPPONet) else -1.0)
            if float(args.val_enc_grad_scale) < -1.5
            else float(args.val_enc_grad_scale)
        )

        if args.mode == "exit":
            eff_anch_net = anch_net
            eff_anch_kl = args.anchor_kl_start if anch_net is not None else 0.0
            if eff_anch_net is None and (float(args.anchor_val_coef) > 0.0 or float(args.beta_imp_override) > 0.0):
                eff_anch_net = copy.deepcopy(net).to(device).eval()
                for p in eff_anch_net.parameters():
                    p.requires_grad_(False)
            res = run_phase_b_exit(
                net,
                cur_shards,
                prev_shards=prev_shards,
                current_weight=args.current_weight,
                device=device,
                steps=args.steps,
                minibatch_size=args.minibatch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                lr_min=args.lr_min,
                warmup_steps=args.warmup_steps,
                adam_eps=args.adam_eps,
                max_grad_norm=args.max_grad_norm,
                w_pol_fast=args.w_pol_fast,
                w_confirm=args.w_confirm,
                val_coef=args.val_coef,
                mgn_coef=args.mgn_coef,
                anchor_val_coef=args.anchor_val_coef,
                val_lr_mult=args.val_lr_mult,
                val_wd=args.val_wd,
                val_enc_grad_scale=eff_val_enc_grad_scale,
                anchor_net=eff_anch_net,
                anchor_kl_coef=eff_anch_kl,
                full_pcr_frac=args.full_pcr_frac,
                mix_shards=args.mix_shards,
                beta_imp_override=args.beta_imp_override,
                val_every=args.val_every,
                val_max_samples=args.val_max_samples,
                select_best_val=(not args.no_select_best_val),
                seed=args.seed,
                use_bf16=use_bf16,
            )
        elif args.mode == "dagger":
            t_paths = [s.strip() for s in args.teacher_ckpts.split(",") if s.strip()]
            t_weights = [float(x.strip()) for x in args.teacher_weights.split(",") if x.strip()]
            teachers = [load_ppo_checkpoint(tp, device, use_ema=True)[0] for tp in t_paths]
            res = run_dense_dagger_prewarm(
                net,
                teachers,
                t_weights,
                device=device,
                total_decisions=args.total_decisions,
                envs_per_pool=args.envs_per_pool,
                horizon=args.horizon,
                minibatch_size=args.minibatch_size,
                lr=args.lr,
                lr_min=args.lr_min,
                max_grad_norm=args.max_grad_norm,
                alpha_rkl=args.alpha_rkl,
                map_pool=mp,
                map_weights=mw,
                seed=args.seed,
                threads=args.threads,
                use_bf16=use_bf16,
            )
        elif args.mode == "ppo":
            e_ckpts = [s.strip() for s in args.ext_opp_ckpts.split(",") if s.strip()]
            e_fracs = [float(x.strip()) for x in args.ext_opp_fracs.split(",") if x.strip()] if args.ext_opp_fracs.strip() else []
            eff_mdir = args.metrics_dir.strip() or str(Path(args.out).resolve().parent)
            res = run_phase_c_hybrid_ppo(
                net,
                cur_shards,
                prev_shards=prev_shards,
                anchor_net=anch_net,
                device=device,
                critic_warmup_decisions=args.critic_warmup_decisions,
                ppo_decisions=args.total_decisions,
                envs_per_pool=args.envs_per_pool,
                horizon=args.horizon,
                minibatch_size=args.minibatch_size,
                lr=args.lr,
                lr_min=args.lr_min,
                max_grad_norm=args.max_grad_norm,
                anchor_kl_start=args.anchor_kl_start,
                anchor_kl_end=args.anchor_kl_end,
                exit_replay_frac=args.exit_replay_frac,
                w_pol_fast=args.w_pol_fast,
                rgsc_restart_prob=args.rgsc_restart_prob,
                map_pool=mp,
                map_weights=mw,
                ext_opp_ckpts=e_ckpts,
                ext_opp_fracs=e_fracs,
                rollout_cuda_graph=args.rollout_cuda_graph,
                stagger_rounds=args.stagger_rounds,
                metrics_dir=eff_mdir,
                log_every=args.log_every,
                save_every_m=args.save_every_m,
                seed=args.seed,
                threads=args.threads,
                use_bf16=use_bf16,
            )
        else:
            res = run_phase_d_consolidation(
                net,
                cur_shards,
                prev_shards=prev_shards,
                device=device,
                steps=args.steps,
                minibatch_size=args.minibatch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                warmup_steps=min(int(args.warmup_steps), max(1, int(args.steps) // 4)),
                adam_eps=args.adam_eps,
                anchor_kl_coef=max(0.05, args.anchor_kl_start),
                val_coef=args.val_coef,
                mgn_coef=args.mgn_coef,
                anchor_val_coef=args.anchor_val_coef,
                val_lr_mult=args.val_lr_mult,
                val_wd=args.val_wd,
                val_enc_grad_scale=eff_val_enc_grad_scale,
                full_pcr_frac=args.full_pcr_frac,
                mix_shards=args.mix_shards,
                beta_imp_override=args.beta_imp_override,
                val_every=args.val_every,
                select_best_val=(not args.no_select_best_val),
                max_grad_norm=args.max_grad_norm,
                seed=args.seed,
                use_bf16=use_bf16,
            )
            if args.fit_vobs_search and cur_shards and getattr(res["ema"].ema, "obs_value_trunk", None) is not None:
                v_res = fit_vobs_from_search_shards(
                    res["ema"].ema,
                    cur_shards,
                    device,
                    minibatch_size=args.minibatch_size,
                    seed=args.seed + 50,
                    use_bf16=use_bf16,
                )
                res["ema"] = v_res["ema"]
                res["vobs_search"] = {k: v for k, v in v_res.items() if k != "ema"}

        out_meta = dict(meta)
        out_meta["remix_exit_mode"] = args.mode
        out_meta["remix_exit_src"] = str(args.init_from)
        out_meta["remix_exit_seed"] = int(args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_ppo_checkpoint(args.out, res["ema"].ema, ema=res["ema"], optimizer=None, meta=out_meta)
        if args.out_json.strip():
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            serializable = {k: v for k, v in res.items() if k != "ema"}
            Path(args.out_json).write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"train_remix_exit:{args.mode}", vram_est_gb=9.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
