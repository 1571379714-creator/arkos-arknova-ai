#!/usr/bin/env python3
"""Pure-CPU offline distillation trainer for Arkos-H2 `H2ValueNet` (`168 -> 96 -> 48 -> 2`).

Key mathematical guarantees (aligned with A22_EXPORT_SPEC_FOR_H2.md Appendix A.1 & valuenet.go):
  1. 100% Pure CPU (explicitly disables CUDA/ROCm visibility; standard AdamW with fused=False).
  2. Fail-closed zero-leakage & Sacred Holdout validation on both train and val NPZ inputs.
  3. Exact Tower-Property target split (fixing A-P0-1 & A-P0-4):
       - On-trajectory (`is_on_trajectory == 1`): y = 0.75 * V_obs + 0.25 * r_MC.
       - Unchosen sibling (`is_on_trajectory == 0`): mc_* == NaN verified; y = 1.0 * V_obs.
       - `PairRankLoss` on same `root_group_id` uses STRICTLY pure teacher `20*V_obs_win + 0.20*V_obs_mgn`.
  4. 15% blind-draw masking augmentation during training: masks k in {1,2,3} known hand cards to
     `cid = 0` (`E_unknown_draw`), increments `unknownDrawCount` (`scalars[32]`), and subtracts
     exact masked counts from `knownPlayableAnimals` (`scalars[91]`) and `knownHousedAnimals` (`scalars[92]`).
  5. Exact forward match with Appendix A.1 & Go `pkg/heuristicv2/valuenet.go`:
       - RMSNorm eps = 1e-5
       - HardSwish(z) = z * clamp(z+3, 0, 6) / 6
       - v_win  = (W_head[0] · h2 + b_head[0]) + max(0, vp_skip_w) * tanh(vp_lead / 20.0)
       - v_mgn  = 20.0 * (W_head[1] · h2 + b_head[1]) + mgn_skip_w * vp_lead
       - V_kernel = 20.0 * v_win + 0.20 * v_mgn
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Hard pure-CPU enforcement before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from schema import (
    CARD_ID_PAD,
    CARD_ID_UNKNOWN,
    DEFAULT_LAMBDA_MARGIN,
    DEFAULT_WIN_SCALE_VP,
    E_CARD_DIM,
    E_MAP_DIM,
    E_VARIANT_DIM,
    FRAME_ACTIVE_TURN,
    FRAME_POST_ACTION,
    FRAME_SETUP_KEEP,
    MODE_MASK_ALL_PHASE_B,
    MODE_MASK_PHASE_A,
    NUM_ACTIONS,
    NUM_CARD_SLOTS,
    NUM_MAPS,
    NUM_VARIANT_SLOTS,
    PHI_IDX_KNOWN_HOUSED,
    PHI_IDX_KNOWN_PLAYABLE,
    PHI_IDX_OPP_PRI_VP_DIFF,
    PHI_IDX_UNKNOWN_DRAW_CNT,
    RMS_NORM_EPS,
    VALUE_NET_HIDDEN1,
    VALUE_NET_HIDDEN2,
    VALUE_NET_INPUT_DIM,
    VALUE_NET_OUTPUT_DIM,
    validate_npz_dataset,
)


def _hard_swish(z: torch.Tensor) -> torch.Tensor:
    return z * torch.clamp(z + 3.0, 0.0, 6.0) * (1.0 / 6.0)


def _rms_norm(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    inv = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
    return u * inv * gamma


def _fake_quant_col_ste(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        max_abs = w.abs().amax(dim=0, keepdim=True)
        scale = torch.where(max_abs > 1e-8, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * torch.where(max_abs > 1e-8, scale, torch.zeros_like(scale))
    return w + (q - w).detach()


def _fake_quant_row_ste(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 1e-8, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * torch.where(max_abs > 1e-8, scale, torch.zeros_like(scale))
    return w + (q - w).detach()


def _quant_residual_mse(w: torch.Tensor, *, per_row: bool) -> torch.Tensor:
    with torch.no_grad():
        dim = 1 if per_row else 0
        max_abs = w.abs().amax(dim=dim, keepdim=True)
        scale = torch.where(max_abs > 1e-8, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * torch.where(max_abs > 1e-8, scale, torch.zeros_like(scale))
    return (w - q).pow(2).mean()


class H2ValueNet(nn.Module):
    """Bit-exact PyTorch counterpart of Appendix A.1 & Go `pkg/heuristicv2/valuenet.go:ValueNet`."""

    def __init__(
        self,
        dropout: float = 0.0,
        hidden1: int = VALUE_NET_HIDDEN1,
        hidden2: int = VALUE_NET_HIDDEN2,
    ) -> None:
        super().__init__()
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.e_variant = nn.Parameter(torch.empty(NUM_VARIANT_SLOTS, E_VARIANT_DIM))
        self.e_map = nn.Parameter(torch.empty(NUM_MAPS, E_MAP_DIM))
        self.e_hand_disp = nn.Parameter(torch.empty(NUM_CARD_SLOTS, E_CARD_DIM))
        self.e_zoo_proj = nn.Parameter(torch.empty(NUM_CARD_SLOTS, E_CARD_DIM))

        self.fc1 = nn.Linear(VALUE_NET_INPUT_DIM, self.hidden1)
        self.g1 = nn.Parameter(torch.ones(self.hidden1))

        self.fc2 = nn.Linear(self.hidden1, self.hidden2)
        self.g2 = nn.Parameter(torch.ones(self.hidden2))

        self.head = nn.Linear(self.hidden2, VALUE_NET_OUTPUT_DIM)
        self.vp_skip = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.mgn_skip = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
        self.dropout = float(dropout)
        self.use_qat = False

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.e_variant, mean=0.0, std=0.08)
        nn.init.normal_(self.e_map, mean=0.0, std=0.08)
        nn.init.normal_(self.e_hand_disp, mean=0.0, std=0.08)
        nn.init.normal_(self.e_zoo_proj, mean=0.0, std=0.08)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.ones_(self.g1)
        nn.init.kaiming_uniform_(self.fc2.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc2.bias)
        nn.init.ones_(self.g2)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.vp_skip.fill_(0.35)
            self.mgn_skip.fill_(0.50)

    def _pool_cards(
        self,
        cids: torch.Tensor,
        table: torch.Tensor,
        scale: float,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = cids != CARD_ID_PAD
        safe_c = torch.where(valid & (cids < NUM_CARD_SLOTS), cids, torch.zeros_like(cids))
        emb = F.embedding(safe_c, table)  # [B, L, 8]
        if weights is None:
            w = valid.float().unsqueeze(-1)
        else:
            w = (valid.float() * weights.float()).unsqueeze(-1)
        return (emb * w).sum(dim=1) * scale

    def forward(
        self,
        scalars: torch.Tensor,
        map_id: torch.Tensor,
        variant_ids: torch.Tensor,
        hand_cids: torch.Tensor,
        zoo_cids: torch.Tensor,
        disp_cids: torch.Tensor,
        disp_weights: torch.Tensor,
        proj_obj_cids: torch.Tensor,
        proj_obj_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_var = _fake_quant_col_ste(self.e_variant) if self.use_qat else self.e_variant
        e_mp = _fake_quant_col_ste(self.e_map) if self.use_qat else self.e_map
        e_hd = _fake_quant_col_ste(self.e_hand_disp) if self.use_qat else self.e_hand_disp
        e_zp = _fake_quant_col_ste(self.e_zoo_proj) if self.use_qat else self.e_zoo_proj
        w1 = _fake_quant_row_ste(self.fc1.weight) if self.use_qat else self.fc1.weight
        w2 = _fake_quant_row_ste(self.fc2.weight) if self.use_qat else self.fc2.weight

        # Variant embeddings [B, 10]
        v_clamped = variant_ids.long().clamp(0, 4)
        act_offsets = torch.arange(NUM_ACTIONS, device=scalars.device, dtype=torch.long) * 5
        var_slots = v_clamped + act_offsets.unsqueeze(0)  # [B, 5]
        var_feat = F.embedding(var_slots, e_var).reshape(scalars.shape[0], NUM_ACTIONS * E_VARIANT_DIM)

        # Map embeddings [B, 6]
        m_safe = torch.where(map_id.long() < NUM_MAPS, map_id.long(), torch.zeros_like(map_id, dtype=torch.long))
        map_feat = F.embedding(m_safe, e_mp)

        # 4 public card-set pools [B, 32]
        hand_feat = self._pool_cards(hand_cids.long(), e_hd, 0.25)
        disp_feat = self._pool_cards(disp_cids.long(), e_hd, 0.25, disp_weights)
        zoo_feat = self._pool_cards(zoo_cids.long(), e_zp, 0.125)
        proj_feat = self._pool_cards(proj_obj_cids.long(), e_zp, 0.25, proj_obj_weights)

        x = torch.cat([scalars.float(), var_feat, map_feat, hand_feat, disp_feat, zoo_feat, proj_feat], dim=-1)
        h1 = _hard_swish(_rms_norm(F.linear(x, w1, self.fc1.bias), self.g1))
        if self.training and self.dropout > 0.0:
            h1 = F.dropout(h1, p=self.dropout, training=True)
        h2 = _hard_swish(_rms_norm(F.linear(h1, w2, self.fc2.bias), self.g2))
        if self.training and self.dropout > 0.0:
            h2 = F.dropout(h2, p=self.dropout, training=True)
        raw = self.head(h2)
        raw_win = raw[:, 0]
        raw_mgn_scaled = raw[:, 1]

        vp_lead = scalars[:, PHI_IDX_OPP_PRI_VP_DIFF].float() * 50.0
        vp_skip_pos = torch.clamp(self.vp_skip, min=0.0)
        win = raw_win + vp_skip_pos * torch.tanh(vp_lead * 0.05)
        margin = 20.0 * raw_mgn_scaled + self.mgn_skip * vp_lead
        v_kernel = DEFAULT_WIN_SCALE_VP * win + DEFAULT_LAMBDA_MARGIN * margin
        return win, margin, v_kernel

    def quantization_reg_loss(self) -> torch.Tensor:
        return (
            _quant_residual_mse(self.e_variant, per_row=False)
            + _quant_residual_mse(self.e_map, per_row=False)
            + _quant_residual_mse(self.e_hand_disp, per_row=False)
            + _quant_residual_mse(self.e_zoo_proj, per_row=False)
            + _quant_residual_mse(self.fc1.weight, per_row=True)
            + _quant_residual_mse(self.fc2.weight, per_row=True)
        )

    @torch.no_grad()
    def clamp_quant_weights(self, max_w: float) -> None:
        if max_w <= 0.0:
            return
        self.e_variant.clamp_(-max_w, max_w)
        self.e_map.clamp_(-max_w, max_w)
        self.e_hand_disp.clamp_(-max_w, max_w)
        self.e_zoo_proj.clamp_(-max_w, max_w)
        self.fc1.weight.clamp_(-max_w, max_w)
        self.fc2.weight.clamp_(-max_w, max_w)

    @torch.no_grad()
    def export_numpy_params(self) -> dict[str, np.ndarray | float]:
        return {
            "e_variant": self.e_variant.detach().cpu().numpy().astype(np.float32),
            "e_map": self.e_map.detach().cpu().numpy().astype(np.float32),
            "e_hand_disp": self.e_hand_disp.detach().cpu().numpy().astype(np.float32),
            "e_zoo_proj": self.e_zoo_proj.detach().cpu().numpy().astype(np.float32),
            "w1": self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "g1": self.g1.detach().cpu().numpy().astype(np.float32),
            "w2": self.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
            "g2": self.g2.detach().cpu().numpy().astype(np.float32),
            "w3": self.head.weight.detach().cpu().numpy().astype(np.float32),
            "b3": self.head.bias.detach().cpu().numpy().astype(np.float32),
            "vp_skip": max(0.0, float(self.vp_skip.detach().cpu().item())),
            "mgn_skip": float(self.mgn_skip.detach().cpu().item()),
        }


def apply_blind_draw_masking(
    scalars: torch.Tensor,
    hand_cids: torch.Tensor,
    hand_playable: torch.Tensor,
    hand_housed: torch.Tensor,
    rng: np.random.Generator,
    prob: float = 0.15,
    eligible_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """15% blind-draw masking augmentation (STATIC_WASM_HEURISTIC_V2_PLAN.md §3.3 Inv.4).

    Masks k in {1, 2, 3} known hand cards to `cid = 0` (`E_unknown_draw`), increments
    `unknownDrawCount` (`scalars[32]`), and subtracts exact masked counts from
    `knownPlayableAnimals` (`scalars[91]`) and `knownHousedAnimals` (`scalars[92]`).
    When `eligible_mask` is passed (e.g. singleton rows `root_group_id < 0`), only eligible
    rows are masked so within-root sibling comparisons never suffer differential masking noise.
    """
    if prob <= 0.0:
        return scalars, hand_cids
    bsz = int(scalars.shape[0])
    sc_out = scalars.clone()
    hc_out = hand_cids.clone()
    hc_np = hc_out.numpy()
    hp_np = hand_playable.numpy()
    hh_np = hand_housed.numpy()
    sc_np = sc_out.numpy()

    draw = rng.random(bsz) < prob
    if eligible_mask is not None:
        draw = draw & eligible_mask
    sel = np.flatnonzero(draw)
    for idx in sel:
        known_slots = np.flatnonzero((hc_np[idx] > CARD_ID_UNKNOWN) & (hc_np[idx] != CARD_ID_PAD))
        n_known = int(known_slots.size)
        if n_known == 0:
            continue
        k = int(rng.integers(1, min(3, n_known) + 1))
        chosen = rng.choice(known_slots, size=k, replace=False)
        dp = float(hp_np[idx, chosen].sum())
        dh = float(hh_np[idx, chosen].sum())
        hc_np[idx, chosen] = CARD_ID_UNKNOWN
        sc_np[idx, PHI_IDX_UNKNOWN_DRAW_CNT] = min(4.0, sc_np[idx, PHI_IDX_UNKNOWN_DRAW_CNT] + k / 5.0)
        sc_np[idx, PHI_IDX_KNOWN_PLAYABLE] = max(0.0, sc_np[idx, PHI_IDX_KNOWN_PLAYABLE] - dp / 5.0)
        sc_np[idx, PHI_IDX_KNOWN_HOUSED] = max(0.0, sc_np[idx, PHI_IDX_KNOWN_HOUSED] - dh / 5.0)

    return torch.from_numpy(sc_np), torch.from_numpy(hc_np)


def compute_sibling_causal_losses(
    pred_w: torch.Tensor,
    pred_m: torch.Tensor,
    pred_vk: torch.Tensor,
    teacher_w: torch.Tensor,
    teacher_m: torch.Tensor,
    teacher_vk: torch.Tensor,
    root_group_id: torch.Tensor,
    min_gap_vp: float = 0.25,
    listnet_tau: float = 2.0,
    margin_primary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized within-root causal sibling losses (eliminates cross-game level confounding!).

    Within each `root_group_id >= 0`, all global/opponent constants (opp_map_id, opp_zoo, etc.)
    cancel identically, isolating the exact causal partial derivative of Arkos 2.2 (1.80B) V_obs.
    When `margin_primary=True` (Path B Causal-v5), non-saturating exact-VP `pred_m`/`teacher_m`
    drives `l_delta_m` (exact MSE), `l_listnet`, and `l_rank`!
    Returns: (l_delta_vk, l_delta_w, l_delta_m, l_listnet, l_rank).
    """
    zero = pred_vk.new_tensor(0.0)
    gids_np = root_group_id.numpy()
    valid_pos = np.flatnonzero(gids_np >= 0)
    if valid_pos.size < 2:
        return zero, zero, zero, zero, zero

    v_gids = gids_np[valid_pos]
    order = np.argsort(v_gids, kind="mergesort")
    sorted_pos = valid_pos[order]
    sorted_g = v_gids[order]

    changes = np.flatnonzero(np.diff(sorted_g) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [sorted_g.size]))
    sizes = ends - starts
    multi = np.flatnonzero(sizes >= 2)
    if multi.size == 0:
        return zero, zero, zero, zero, zero

    # Build ALL within-group pairs (ia, ib) + group-centered ListNet KL!
    ia_all: list[int] = []
    ib_all: list[int] = []
    ia_rk: list[int] = []
    ib_rk: list[int] = []
    max_k = int(sizes[multi].max())
    n_grp = int(multi.size)
    grp_idx = np.zeros((n_grp, max_k), dtype=np.int64)
    grp_mask = np.zeros((n_grp, max_k), dtype=np.bool_)

    rank_t_np = teacher_m.numpy() if margin_primary else teacher_vk.numpy()
    eff_min_gap = max(min_gap_vp, 0.35) if margin_primary else min_gap_vp
    for out_i, gi in enumerate(multi):
        s0, e0 = int(starts[gi]), int(ends[gi])
        grp = sorted_pos[s0:e0]
        k = int(grp.size)
        grp_idx[out_i, :k] = grp
        grp_mask[out_i, :k] = True
        for a in range(k):
            pa = int(grp[a])
            ta = float(rank_t_np[pa])
            for b in range(a + 1, k):
                pb = int(grp[b])
                ia_all.append(pa)
                ib_all.append(pb)
                if abs(ta - float(rank_t_np[pb])) >= eff_min_gap:
                    ia_rk.append(pa)
                    ib_rk.append(pb)

    ia_t = torch.tensor(ia_all, dtype=torch.long)
    ib_t = torch.tensor(ib_all, dtype=torch.long)

    dp_vk = (pred_vk[ia_t] - pred_vk[ib_t]) * 0.20  # / 5.0 VP scale
    dt_vk = (teacher_vk[ia_t] - teacher_vk[ib_t]) * 0.20
    l_delta_vk = F.mse_loss(dp_vk, dt_vk)

    dp_w = pred_w[ia_t] - pred_w[ib_t]
    dt_w = teacher_w[ia_t] - teacher_w[ib_t]
    l_delta_w = F.mse_loss(dp_w, dt_w)

    if margin_primary:
        dp_m = (pred_m[ia_t] - pred_m[ib_t]) * (1.0 / 6.0)  # exact MSE at ~1 std scale (std(dt_m)=6.6 VP)
        dt_m = (teacher_m[ia_t] - teacher_m[ib_t]) * (1.0 / 6.0)
        l_delta_m = F.mse_loss(dp_m, dt_m)
    else:
        dp_m = (pred_m[ia_t] - pred_m[ib_t]) * 0.05  # / 20.0 VP scale
        dt_m = (teacher_m[ia_t] - teacher_m[ib_t]) * 0.05
        l_delta_m = F.huber_loss(dp_m, dt_m, delta=1.5)

    # Vectorized masked ListNet KL(softmax(t/tau) || softmax(p/tau))
    g_idx_t = torch.from_numpy(grp_idx)
    g_msk_t = torch.from_numpy(grp_mask)
    eff_tau = 2.8 if margin_primary else float(listnet_tau)
    t_src = teacher_m if margin_primary else teacher_vk
    p_src = pred_m if margin_primary else pred_vk
    t_mat = t_src[g_idx_t] / eff_tau
    p_mat = p_src[g_idx_t] / eff_tau
    neg_inf = torch.tensor(-1e9, dtype=t_mat.dtype)
    t_mat = torch.where(g_msk_t, t_mat, neg_inf)
    p_mat = torch.where(g_msk_t, p_mat, neg_inf)
    t_logp = F.log_softmax(t_mat, dim=-1)
    t_prob = torch.where(g_msk_t, t_logp.exp(), torch.zeros_like(t_mat))
    p_logp = F.log_softmax(p_mat, dim=-1)
    kl_terms = torch.where(g_msk_t, t_prob * (t_logp - p_logp), torch.zeros_like(t_mat))
    l_listnet = kl_terms.sum(dim=-1).mean()

    if ia_rk:
        iar = torch.tensor(ia_rk, dtype=torch.long)
        ibr = torch.tensor(ib_rk, dtype=torch.long)
        dp_r = p_src[iar] - p_src[ibr]
        dt_r = t_src[iar] - t_src[ibr]
        sign = torch.sign(dt_r)
        r_scale = 0.35 if margin_primary else 0.50
        weight = torch.clamp(dt_r.abs() * r_scale, 0.25, 2.0)
        l_rank = (F.softplus(-sign * dp_r * r_scale) * weight).mean()
    else:
        l_rank = zero

    return l_delta_vk, l_delta_w, l_delta_m, l_listnet, l_rank


def compute_pair_rank_loss(
    pred_vk: torch.Tensor,
    teacher_vk: torch.Tensor,
    root_group_id: torch.Tensor,
    min_gap_vp: float = 0.25,
) -> torch.Tensor:
    """Backward-compatible helper returning only pairwise rank loss."""
    _, _, _, _, l_rank = compute_sibling_causal_losses(
        pred_vk, pred_vk, pred_vk, teacher_vk, teacher_vk, teacher_vk, root_group_id, min_gap_vp=min_gap_vp
    )
    return l_rank


def compute_ece_10bin(pred_win: np.ndarray, target_win: np.ndarray) -> float:
    """10-bin Expected Calibration Error on win probability p = clamp(0.5 * (v_win + 1), 0, 1)."""
    p = np.clip(0.5 * (pred_win + 1.0), 0.0, 1.0)
    y = np.clip(0.5 * (target_win + 1.0), 0.0, 1.0)
    n = len(p)
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == 9 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def compute_r2(pred: np.ndarray, target: np.ndarray) -> float:
    if len(target) < 2:
        return 0.0
    var = float(np.var(target))
    if var < 1e-12:
        return 0.0
    mse = float(np.mean((pred - target) ** 2))
    return float(1.0 - mse / var)


@torch.no_grad()
def evaluate_model(
    model: H2ValueNet,
    val_data: dict[str, np.ndarray],
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Evaluate R^2, ECE, VP MAE, and Sibling Pairwise Agreement globally, per mode, and per frame_type."""
    model.eval()
    n = int(val_data["phi_v2_scalars"].shape[0])
    pred_w = np.empty((n,), dtype=np.float32)
    pred_m = np.empty((n,), dtype=np.float32)
    pred_vk = np.empty((n,), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        w, m, vk = model(
            torch.from_numpy(np.asarray(val_data["phi_v2_scalars"][s:e], dtype=np.float32)),
            torch.from_numpy(np.asarray(val_data["map_id"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["variant_ids"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["hand_cids"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["zoo_cids"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["disp_cids"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["disp_weights"][s:e], dtype=np.float32)),
            torch.from_numpy(np.asarray(val_data["proj_obj_cids"][s:e], dtype=np.int64)),
            torch.from_numpy(np.asarray(val_data["proj_obj_weights"][s:e], dtype=np.float32)),
        )
        pred_w[s:e] = w.numpy()
        pred_m[s:e] = m.numpy()
        pred_vk[s:e] = vk.numpy()

    tw = np.asarray(val_data["v_obs_win"], dtype=np.float32)
    tm = np.asarray(val_data["v_obs_mgn"], dtype=np.float32)
    tvk = DEFAULT_WIN_SCALE_VP * tw + DEFAULT_LAMBDA_MARGIN * tm
    turns = np.asarray(val_data["phi_v2_scalars"][:, 8], dtype=np.float32) * 40.0
    ft = np.asarray(val_data["frame_type"], dtype=np.uint8)
    n_pl = np.asarray(val_data["n_players"], dtype=np.uint8)
    rs = np.asarray(val_data["ruleset"], dtype=np.uint8)
    on_traj = np.asarray(val_data["is_on_trajectory"], dtype=np.uint8)
    mc_w = np.asarray(val_data["mc_win"], dtype=np.float32)

    def _slice_metrics(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt < 2:
            return {"n": cnt}
        m_mc = mask & (on_traj == 1) & np.isfinite(mc_w)
        ece_mc = compute_ece_10bin(pred_w[m_mc], mc_w[m_mc]) if int(m_mc.sum()) >= 20 else compute_ece_10bin(pred_w[mask], tw[mask])
        return {
            "n": cnt,
            "r2_win": round(compute_r2(pred_w[mask], tw[mask]), 5),
            "r2_mgn": round(compute_r2(pred_m[mask], tm[mask]), 5),
            "ece_teacher": round(compute_ece_10bin(pred_w[mask], tw[mask]), 5),
            "ece_mc": round(ece_mc, 5),
            "win_mae": round(float(np.mean(np.abs(pred_w[mask] - tw[mask]))), 5),
            "mgn_mae_vp": round(float(np.mean(np.abs(pred_m[mask] - tm[mask]))), 4),
        }

    # Sibling pairwise ranking agreement, Top-1 accuracy, and exact within-root R^2_delta (both V_kernel and v_mgn!)
    gids = np.asarray(val_data["root_group_id"], dtype=np.int64)
    fin_v = np.asarray(val_data["phi_v2_scalars"][:, 10], dtype=np.float32) > 0.5
    v_idx = np.flatnonzero(gids >= 0)
    pair_ok = pair_tot = 0
    pair2_ok = pair2_tot = 0
    top1_ok = top1_tot = 0
    top1_mgn_ok = top1_mgn_tot = 0
    dp_all_list: list[float] = []
    dt_all_list: list[float] = []
    dpm_nt_list: list[float] = []
    dtm_nt_list: list[float] = []
    bvo_dp_list: list[float] = []
    bvo_dt_list: list[float] = []
    if len(v_idx) >= 2:
        order = v_idx[np.argsort(gids[v_idx], kind="mergesort")]
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and gids[order[j]] == gids[order[i]]:
                j += 1
            if j - i >= 2:
                grp = order[i:j]
                t_vals = tvk[grp]
                p_vals = pred_vk[grp]
                tm_vals = tm[grp]
                pm_vals = pred_m[grp]
                grp_nt = not bool(np.any(fin_v[grp]))
                best_i = int(np.argmax(t_vals))
                if float(np.max(t_vals) - np.min(t_vals)) >= 0.5:
                    top1_tot += 1
                    if int(np.argmax(p_vals)) == best_i:
                        top1_ok += 1
                if grp_nt and float(np.max(tm_vals) - np.min(tm_vals)) >= 0.5:
                    top1_mgn_tot += 1
                    if int(np.argmax(pm_vals)) == int(np.argmax(tm_vals)):
                        top1_mgn_ok += 1
                for k_i in range(len(grp)):
                    if k_i != best_i:
                        bvo_dt_list.append(float(t_vals[best_i] - t_vals[k_i]))
                        bvo_dp_list.append(float(p_vals[best_i] - p_vals[k_i]))
                for a in range(len(grp)):
                    for b in range(a + 1, len(grp)):
                        dt = float(t_vals[a] - t_vals[b])
                        dp = float(p_vals[a] - p_vals[b])
                        dt_all_list.append(dt)
                        dp_all_list.append(dp)
                        if grp_nt:
                            dtm_nt_list.append(float(tm_vals[a] - tm_vals[b]))
                            dpm_nt_list.append(float(pm_vals[a] - pm_vals[b]))
                        if abs(dt) >= 0.5:
                            pair_tot += 1
                            if dp * dt > 0.0:
                                pair_ok += 1
                            if abs(dt) >= 2.0:
                                pair2_tot += 1
                                if dp * dt > 0.0:
                                    pair2_ok += 1
            i = j

    r2_delta = corr_delta = mae_delta = std_ratio = bvo_mean_dp = bvo_mean_dt = None
    r2_delta_mgn_nt = mae_delta_mgn_nt = None
    if len(dt_all_list) >= 4:
        dp_a = np.asarray(dp_all_list, dtype=np.float64)
        dt_a = np.asarray(dt_all_list, dtype=np.float64)
        r2_delta = round(compute_r2(dp_a, dt_a), 5)
        if np.std(dp_a) > 1e-9 and np.std(dt_a) > 1e-9:
            corr_delta = round(float(np.corrcoef(dp_a, dt_a)[0, 1]), 5)
            std_ratio = round(float(np.std(dp_a) / np.std(dt_a)), 4)
        mae_delta = round(float(np.mean(np.abs(dp_a - dt_a))), 4)
        bvo_mean_dp = round(float(np.mean(bvo_dp_list)), 4)
        bvo_mean_dt = round(float(np.mean(bvo_dt_list)), 4)
    if len(dtm_nt_list) >= 4:
        dpm_a = np.asarray(dpm_nt_list, dtype=np.float64)
        dtm_a = np.asarray(dtm_nt_list, dtype=np.float64)
        r2_delta_mgn_nt = round(compute_r2(dpm_a, dtm_a), 5)
        mae_delta_mgn_nt = round(float(np.mean(np.abs(dpm_a - dtm_a))), 4)

    # Single-feature finite-difference VP gradients on post_action sample (causal sanity check #63)
    fd_grads: dict[str, float] = {}
    pa_idx = np.flatnonzero(ft == FRAME_POST_ACTION)
    if len(pa_idx) >= 32:
        sub_n = min(3000, len(pa_idx))
        step_s = max(1, len(pa_idx) // sub_n)
        s_idx = pa_idx[::step_s][:sub_n]
        sc0 = torch.from_numpy(np.asarray(val_data["phi_v2_scalars"][s_idx], dtype=np.float32))
        mid0 = torch.from_numpy(np.asarray(val_data["map_id"][s_idx], dtype=np.int64))
        vid0 = torch.from_numpy(np.asarray(val_data["variant_ids"][s_idx], dtype=np.int64))
        hc0 = torch.from_numpy(np.asarray(val_data["hand_cids"][s_idx], dtype=np.int64))
        zc0 = torch.from_numpy(np.asarray(val_data["zoo_cids"][s_idx], dtype=np.int64))
        dc0 = torch.from_numpy(np.asarray(val_data["disp_cids"][s_idx], dtype=np.int64))
        dw0 = torch.from_numpy(np.asarray(val_data["disp_weights"][s_idx], dtype=np.float32))
        pc0 = torch.from_numpy(np.asarray(val_data["proj_obj_cids"][s_idx], dtype=np.int64))
        pw0 = torch.from_numpy(np.asarray(val_data["proj_obj_weights"][s_idx], dtype=np.float32))
        _, _, base_vk = model(sc0, mid0, vid0, hc0, zc0, dc0, dw0, pc0, pw0)
        base_vk_np = base_vk.numpy()
        fd_specs = [
            ("Money_+1", 23, 1.0 / 60.0),
            ("X_+1", 24, 1.0 / 5.0),
            ("Income_+1", 25, 1.0 / 40.0),
            ("Workers_+1", 26, 1.0 / 4.0),
            ("AvailWork_+1", 27, 1.0 / 4.0),
            ("Partners_+1", 28, 1.0 / 4.0),
            ("Unis_+1", 29, 1.0 / 4.0),
            ("Supports_+1", 30, 1.0 / 5.0),
            ("EmptyEnc_+1", 57, 1.0 / 6.0),
            ("Kiosks_+1", 69, 1.0 / 5.0),
            ("Pavilions_+1", 70, 1.0 / 5.0),
            ("HandCnt_+1", 89, 1.0 / 8.0),
            ("PlayableHand_+1", 91, 1.0 / 5.0),
            ("HousedHand_+1", 92, 1.0 / 5.0),
            ("CanSupport_+1", 93, 1.0),
        ]
        for fname, col, delta_x in fd_specs:
            sc_p = sc0.clone()
            sc_p[:, col] = torch.clamp(sc_p[:, col] + delta_x, -4.0, 4.0)
            _, _, vk_p = model(sc_p, mid0, vid0, hc0, zc0, dc0, dw0, pc0, pw0)
            fd_grads[fname] = round(float(np.mean(vk_p.numpy() - base_vk_np)), 4)

    by_frame = {
        name: _slice_metrics(ft == f_id)
        for f_id, name in ((FRAME_POST_ACTION, "post_action"), (FRAME_SETUP_KEEP, "setup_keep"), (FRAME_ACTIVE_TURN, "active_turn"))
    }
    by_mode: dict[str, Any] = {}
    for p_cnt in (2, 3, 4):
        for r_val, r_name in ((1, "marine"), (0, "base")):
            m = (n_pl == p_cnt) & (rs == r_val)
            if int(m.sum()) >= 2:
                by_mode[f"{p_cnt}p_{r_name}"] = _slice_metrics(m)

    return {
        "all": _slice_metrics(np.ones((n,), dtype=bool)),
        "turns_ge_15": _slice_metrics(turns >= 15.0),
        "by_frame_type": by_frame,
        "by_mode": by_mode,
        "sibling_pair_acc": round(pair_ok / max(1, pair_tot), 5) if pair_tot > 0 else None,
        "sibling_pairs_eval": pair_tot,
        "sibling_pair_acc_ge2vp": round(pair2_ok / max(1, pair2_tot), 5) if pair2_tot > 0 else None,
        "sibling_pairs_ge2vp_eval": pair2_tot,
        "sibling_top1_acc": round(top1_ok / max(1, top1_tot), 5) if top1_tot > 0 else None,
        "sibling_groups_eval": top1_tot,
        "sibling_r2_delta": r2_delta,
        "sibling_r2_delta_mgn_nt": r2_delta_mgn_nt,
        "sibling_mae_delta_mgn_nt": mae_delta_mgn_nt,
        "sibling_top1_mgn_acc": round(top1_mgn_ok / max(1, top1_mgn_tot), 5) if top1_mgn_tot > 0 else None,
        "sibling_corr_delta": corr_delta,
        "sibling_mae_delta_vp": mae_delta,
        "sibling_std_ratio": std_ratio,
        "best_vs_other_mean_dp": bvo_mean_dp,
        "best_vs_other_mean_dt": bvo_mean_dt,
        "fd_gradients_vp": fd_grads,
    }


def load_npz_files(paths: list[Path]) -> dict[str, np.ndarray]:
    merged: dict[str, list[np.ndarray]] = {}
    for p in paths:
        with np.load(p, allow_pickle=False) as f:
            for k in f.files:
                merged.setdefault(k, []).append(f[k])
    return {k: np.concatenate(vs, axis=0) if len(vs) > 1 else vs[0] for k, vs in merged.items()}


def train_h2_valuenet(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    *,
    epochs: int = 12,
    batch_size: int = 1024,
    lr: float = 2e-3,
    lr_min: float = 5e-5,
    weight_decay: float = 1e-3,
    emb_weight_decay: float = 1e-2,
    e_map_weight_decay: float | None = None,
    emb_lr_mult: float = 0.6,
    dropout: float = 0.05,
    input_noise_std: float = 0.0,
    mc_blend: float = 0.0,
    mask_aug_prob: float = 0.15,
    global_coef: float = 0.35,
    delta_coef: float = 5.0,
    listnet_coef: float = 0.50,
    pair_rank_coef: float = 0.20,
    mgn_loss_coef: float = 0.35,
    deconfound_map: bool = False,
    map_span_coef: float = 0.0,
    zero_mean_card_emb: bool = False,
    ood_money_coef: float = 0.0,
    causal_grad_coef: float = 0.0,
    causal_v4_coef: float = 0.0,
    margin_first: bool = False,
    hidden1: int = VALUE_NET_HIDDEN1,
    hidden2: int = VALUE_NET_HIDDEN2,
    ema_decay: float = 0.995,
    max_weight_abs: float = 0.22,
    stage1_epochs: int = 0,
    grad_clip: float = 5.0,
    qat_epochs: int = 0,
    qat_reg_coef: float = 100.0,
    num_threads: int = 0,
    seed: int = 20261231,
    validate_inputs: bool = True,
) -> tuple[H2ValueNet, dict[str, Any]]:
    """Train H2ValueNet on pure CPU with Tower-Property, sibling-rank, EMA, and 15% blind-draw augmentation."""
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    if validate_inputs:
        tr_diag = validate_npz_dataset(train_data)
        va_diag = validate_npz_dataset(val_data)
    else:
        tr_diag = {"n_rows": int(train_data["phi_v2_scalars"].shape[0])}
        va_diag = {"n_rows": int(val_data["phi_v2_scalars"].shape[0])}

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = H2ValueNet(dropout=dropout, hidden1=hidden1, hidden2=hidden2)
    ema_model = H2ValueNet(dropout=0.0, hidden1=hidden1, hidden2=hidden2)
    ema_model.load_state_dict(model.state_dict())

    emb_params = [model.e_variant, model.e_hand_disp, model.e_zoo_proj]
    map_emb_params = [model.e_map]
    no_decay_params = [model.fc1.bias, model.g1, model.fc2.bias, model.g2, model.head.bias, model.vp_skip, model.mgn_skip]
    mlp_weight_params = [model.fc1.weight, model.fc2.weight, model.head.weight]
    if zero_mean_card_emb:
        with torch.no_grad():
            model.e_hand_disp[1:].sub_(model.e_hand_disp[1:].mean(dim=0, keepdim=True))
            model.e_zoo_proj[1:].sub_(model.e_zoo_proj[1:].mean(dim=0, keepdim=True))
            ema_model.load_state_dict(model.state_dict())
    # Training-only fixed-effects nuisance parameters absorbing asymmetric D1/D4 map-strength bias
    # per (n_players, ruleset) bucket [6 (2P_Base, 2P_Mar, 3P_Base, 3P_Mar, 4P_Base, 4P_Mar), NUM_MAPS]
    # in logit/tanh-addition space (win) and turn-decaying VP space (margin), centered by each bucket's
    # exact empirical map distribution p(map | np, ruleset) so Base (10 maps) & Marine (25 maps) both have
    # exact zero expected nuisance bias when dropped at inference!
    nuisance_map_w0 = nn.Parameter(torch.zeros(6, NUM_MAPS, dtype=torch.float32))
    nuisance_map_w1 = nn.Parameter(torch.zeros(6, NUM_MAPS, dtype=torch.float32))
    nuisance_map_m0 = nn.Parameter(torch.zeros(6, NUM_MAPS, dtype=torch.float32))
    nuisance_map_m1 = nn.Parameter(torch.zeros(6, NUM_MAPS, dtype=torch.float32))
    opt_groups: list[dict[str, Any]] = [
        {"params": mlp_weight_params, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": emb_params, "weight_decay": emb_weight_decay, "lr_mult": emb_lr_mult},
        {
            "params": map_emb_params,
            "weight_decay": emb_weight_decay if e_map_weight_decay is None else float(e_map_weight_decay),
            "lr_mult": emb_lr_mult,
        },
        {"params": no_decay_params, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if deconfound_map:
        opt_groups.append(
            {
                "params": [nuisance_map_w0, nuisance_map_w1, nuisance_map_m0, nuisance_map_m1],
                "weight_decay": 0.0,
                "lr_mult": 2.0,
            }
        )
    # Standard AdamW ONLY (fused=False strictly per AGENTS.md)
    optimizer = torch.optim.AdamW(opt_groups, lr=lr, fused=False)

    n_train = int(train_data["phi_v2_scalars"].shape[0])
    sc_tr = np.asarray(train_data["phi_v2_scalars"], dtype=np.float32)
    map_tr = np.asarray(train_data["map_id"], dtype=np.int64)
    var_tr = np.asarray(train_data["variant_ids"], dtype=np.int64)
    hc_tr = np.asarray(train_data["hand_cids"], dtype=np.int64)
    hp_tr = np.asarray(train_data["hand_playable"], dtype=np.uint8)
    hh_tr = np.asarray(train_data["hand_housed"], dtype=np.uint8)
    zc_tr = np.asarray(train_data["zoo_cids"], dtype=np.int64)
    dc_tr = np.asarray(train_data["disp_cids"], dtype=np.int64)
    dw_tr = np.asarray(train_data["disp_weights"], dtype=np.float32)
    pc_tr = np.asarray(train_data["proj_obj_cids"], dtype=np.int64)
    pw_tr = np.asarray(train_data["proj_obj_weights"], dtype=np.float32)

    vw_tr = np.asarray(train_data["v_obs_win"], dtype=np.float32)
    vm_tr = np.asarray(train_data["v_obs_mgn"], dtype=np.float32)
    mcw_tr = np.asarray(train_data["mc_win"], dtype=np.float32)
    mcm_tr = np.asarray(train_data["mc_mgn"], dtype=np.float32)
    on_tr = np.asarray(train_data["is_on_trajectory"], dtype=np.uint8)
    ft_tr = np.asarray(train_data["frame_type"], dtype=np.uint8)
    np_tr = np.clip(np.asarray(train_data["n_players"], dtype=np.int64) - 2, 0, 2)
    rs_tr = np.clip(np.asarray(train_data["ruleset"], dtype=np.int64), 0, 1)
    nprs_tr = np_tr * 2 + rs_tr
    map_prob_np = np.full((6, NUM_MAPS), 1.0 / float(NUM_MAPS), dtype=np.float32)
    for b_id in range(6):
        bm_mask = nprs_tr == b_id
        if np.any(bm_mask):
            cnts = np.bincount(np.clip(map_tr[bm_mask], 0, NUM_MAPS - 1), minlength=NUM_MAPS).astype(np.float64)
            map_prob_np[b_id] = (cnts / max(1.0, float(cnts.sum()))).astype(np.float32)
    map_prob_bm = torch.from_numpy(map_prob_np)
    gid_tr = np.asarray(train_data["root_group_id"], dtype=np.int64)

    # Unbiased Tower-Property targets (A-P0-4):
    #   on_traj == 1 -> (1 - mc_blend)*V_obs + mc_blend*r_MC
    #   on_traj == 0 -> 1.00*V_obs (never touch mc_win/mc_mgn which are NaN!)
    w_vobs = 1.0 - float(mc_blend)
    w_mc = float(mc_blend)
    tgt_win = np.where(on_tr == 1, w_vobs * vw_tr + w_mc * np.nan_to_num(mcw_tr, nan=0.0), vw_tr).astype(np.float32)
    tgt_mgn = np.where(on_tr == 1, w_vobs * vm_tr + w_mc * np.nan_to_num(mcm_tr, nan=0.0), vm_tr).astype(np.float32)
    teacher_vk = (DEFAULT_WIN_SCALE_VP * vw_tr + DEFAULT_LAMBDA_MARGIN * vm_tr).astype(np.float32)

    # Fast group-preserving block order:
    #   each unique root_group_id >= 0 stays together; singletons (-1) are grouped into chunks of 4
    #   so per-epoch block permutation over 663k rows takes <15 ms instead of iterating 300k Python arrays!
    pos_mask = gid_tr >= 0
    neg_idx = np.flatnonzero(~pos_mask)
    pos_idx = np.flatnonzero(pos_mask)
    group_starts: list[np.ndarray] = []
    if len(pos_idx) > 0:
        p_ord = pos_idx[np.argsort(gid_tr[pos_idx], kind="mergesort")]
        g_sorted = gid_tr[p_ord]
        splits = np.flatnonzero(np.diff(g_sorted) != 0) + 1
        pos_blocks = np.split(p_ord, splits)
    else:
        pos_blocks = []

    total_steps = max(1, epochs * max(1, math.ceil(n_train / batch_size)))
    step = 0
    t0 = time.perf_counter()
    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for ep in range(epochs):
        in_stage1 = bool(stage1_epochs > 0 and ep < stage1_epochs)
        in_qat = bool(qat_epochs > 0 and ep >= (epochs - qat_epochs))
        # Stage 1 -> Stage 2 transition: turn OFF dropout so within-root sibling diffs have 0 dropout noise!
        if stage1_epochs > 0 and ep == stage1_epochs:
            model.dropout = 0.0
            ema_model.load_state_dict(model.state_dict())
            # Reset best_score so Stage 2 causal checkpoint is selected strictly on Stage 2 causal metrics
            best_score = -1e9
        if in_qat and ep == (epochs - qat_epochs) and best_state is not None:
            model.load_state_dict(best_state)
            ema_model.load_state_dict(best_state)
            model.dropout = 0.0
        model.use_qat = in_qat
        model.train()
        # Shuffle singletons fresh each epoch and interleave with shuffled sibling groups
        cur_blocks = list(pos_blocks)
        if len(neg_idx) > 0:
            neg_perm = rng.permutation(neg_idx)
            n_chunks = max(1, len(neg_perm) // 4)
            cur_blocks.extend(np.array_split(neg_perm, n_chunks))
        perm_blocks = rng.permutation(len(cur_blocks))
        ep_order = np.concatenate([cur_blocks[bi] for bi in perm_blocks])
        loss_acc = lw_acc = lm_acc = lrk_acc = 0.0
        n_batches = 0

        for s in range(0, len(ep_order), batch_size):
            idx = ep_order[s : min(len(ep_order), s + batch_size)]
            if len(idx) < 2:
                continue
            frac = step / max(1, total_steps - 1)
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * frac))
            if in_qat:
                cur_lr = max(lr_min, min(cur_lr, 4e-4))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

            sc_b = torch.from_numpy(sc_tr[idx].copy())
            hc_b = torch.from_numpy(hc_tr[idx].copy())
            hp_b = torch.from_numpy(hp_tr[idx])
            hh_b = torch.from_numpy(hh_tr[idx])
            gid_b_np = gid_tr[idx]
            # Only apply blind-draw masking & input noise on singleton rows (gid < 0) so
            # within-root sibling differences never suffer differential masking corruption!
            singleton_mask = gid_b_np < 0
            sc_b, hc_b = apply_blind_draw_masking(
                sc_b, hc_b, hp_b, hh_b, rng, prob=mask_aug_prob, eligible_mask=singleton_mask
            )
            if input_noise_std > 0.0 and not in_qat and np.any(singleton_mask):
                noise = torch.randn_like(sc_b) * float(input_noise_std)
                noise[:, [0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 15, 72, 93, 95, 109, 112, 117]] = 0.0
                noise[~torch.from_numpy(singleton_mask)] = 0.0
                sc_b = torch.clamp(sc_b + noise, -4.0, 4.0)

            map_b = torch.from_numpy(map_tr[idx])
            var_b = torch.from_numpy(var_tr[idx])
            zc_b = torch.from_numpy(zc_tr[idx])
            dc_b = torch.from_numpy(dc_tr[idx])
            dw_b = torch.from_numpy(dw_tr[idx])
            pc_b = torch.from_numpy(pc_tr[idx])
            pw_b = torch.from_numpy(pw_tr[idx])

            pred_w, pred_m, pred_vk = model(sc_b, map_b, var_b, hc_b, zc_b, dc_b, dw_b, pc_b, pw_b)

            yw = torch.from_numpy(tgt_win[idx])
            ym = torch.from_numpy(tgt_mgn[idx])
            tw_pure = torch.from_numpy(vw_tr[idx])
            tm_pure = torch.from_numpy(vm_tr[idx])
            tvk = torch.from_numpy(teacher_vk[idx])
            gb = torch.from_numpy(gid_b_np)

            eff_g = 1.0 if in_stage1 else float(global_coef)
            eff_d = 0.25 if in_stage1 else float(delta_coef)
            eff_ln = 0.05 if in_stage1 else float(listnet_coef)
            eff_rk = 0.05 if in_stage1 else float(pair_rank_coef)

            if deconfound_map:
                nw0_c = nuisance_map_w0 - (nuisance_map_w0 * map_prob_bm).sum(dim=1, keepdim=True)
                nw1_c = nuisance_map_w1 - (nuisance_map_w1 * map_prob_bm).sum(dim=1, keepdim=True)
                nm0_c = nuisance_map_m0 - (nuisance_map_m0 * map_prob_bm).sum(dim=1, keepdim=True)
                nm1_c = nuisance_map_m1 - (nuisance_map_m1 * map_prob_bm).sum(dim=1, keepdim=True)
                m_safe_b = map_b.clamp(0, NUM_MAPS - 1)
                nprs_b = torch.from_numpy(nprs_tr[idx])
                rem_frac = torch.clamp(1.0 - (sc_b[:, 8] * 40.0) / 32.0, 0.0, 1.0)
                u_m = torch.tanh(nw0_c[nprs_b, m_safe_b] + nw1_c[nprs_b, m_safe_b] * rem_frac)
                p_c = torch.clamp(pred_w, -0.98, 0.98)
                pred_w_asym = (p_c + u_m) / (1.0 + p_c * u_m) + (pred_w - p_c)
                nm_off = nm0_c[nprs_b, m_safe_b] + nm1_c[nprs_b, m_safe_b] * rem_frac
                l_win = F.mse_loss(pred_w_asym, yw)
                l_mgn = F.huber_loss((pred_m + nm_off) / 20.0, ym / 20.0, delta=1.5)
            else:
                l_win = F.mse_loss(pred_w, yw)
                l_mgn = F.huber_loss(pred_m / 20.0, ym / 20.0, delta=1.5)
            if eff_d > 0.0 or eff_ln > 0.0 or eff_rk > 0.0:
                l_dvk, l_dw, l_dm, l_ln, l_rank = compute_sibling_causal_losses(
                    pred_w, pred_m, pred_vk, tw_pure, tm_pure, tvk, gb, margin_primary=margin_first
                )
            else:
                l_dvk = l_dw = l_dm = l_ln = l_rank = pred_w.new_tensor(0.0)

            if margin_first:
                # Path B Causal-v5: non-saturating exact-VP v_mgn is primary sibling-delta & ranking head,
                # while v_win retains clean calibrated global + auxiliary sibling alignment for UI WinPct!
                loss = (
                    eff_g * (l_win + float(mgn_loss_coef) * l_mgn)
                    + eff_d * (1.25 * l_dm + 0.35 * l_dw + 0.20 * l_dvk)
                    + eff_ln * l_ln
                    + eff_rk * l_rank
                )
            else:
                loss = (
                    eff_g * (l_win + float(mgn_loss_coef) * l_mgn)
                    + eff_d * (l_dvk + 2.0 * l_dw + 0.35 * l_dm)
                    + eff_ln * l_ln
                    + eff_rk * l_rank
                )

            # Non-terminal post_action mask inside current batch (never distort SetupKeep or Endgame!)
            ft_b_np = ft_tr[idx]
            nt_pa_pos = np.flatnonzero((ft_b_np == FRAME_POST_ACTION) & (sc_b[:, 10].numpy() < 0.5))

            # Causal-v3/v5 Regularizer A: Constant Map-Offset Suppression (keeps map interactions, kills 27 VP span!)
            if map_span_coef > 0.0 and (step % 4 == 0) and nt_pa_pos.size >= 8:
                mp_sel = torch.from_numpy(nt_pa_pos[: min(32, int(nt_pa_pos.size))])
                n_mp = int(mp_sel.numel())
                sc_mp = sc_b[mp_sel].repeat(NUM_MAPS, 1)
                map_mp = torch.arange(NUM_MAPS, dtype=torch.long).repeat_interleave(n_mp)
                w_mp, m_mp, vk_mp = model(
                    sc_mp,
                    map_mp,
                    var_b[mp_sel].repeat(NUM_MAPS, 1),
                    hc_b[mp_sel].repeat(NUM_MAPS, 1),
                    zc_b[mp_sel].repeat(NUM_MAPS, 1),
                    dc_b[mp_sel].repeat(NUM_MAPS, 1),
                    dw_b[mp_sel].repeat(NUM_MAPS, 1),
                    pc_b[mp_sel].repeat(NUM_MAPS, 1),
                    pw_b[mp_sel].repeat(NUM_MAPS, 1),
                )
                if margin_first:
                    mean_m_by_map = m_mp.view(NUM_MAPS, n_mp).mean(dim=1)
                    mean_w_by_map = (DEFAULT_WIN_SCALE_VP * w_mp).view(NUM_MAPS, n_mp).mean(dim=1)
                    l_map_span = ((mean_m_by_map - mean_m_by_map.mean()) ** 2).mean() + 0.35 * (
                        (mean_w_by_map - mean_w_by_map.mean()) ** 2
                    ).mean()
                else:
                    mean_by_map = vk_mp.view(NUM_MAPS, n_mp).mean(dim=1)
                    l_map_span = ((mean_by_map - mean_by_map.mean()) ** 2).mean()
                loss = loss + float(map_span_coef) * l_map_span

            # Causal-v3/v5 Regularizer B: OOD High-Money Saturation (kills Mon=150..357 hoarding loops!)
            # + Randomized-Map Midgame Money Guardrail (kills Map A -0.467 VP/coin distortion!)
            if ood_money_coef > 0.0 and not in_stage1 and nt_pa_pos.size >= 16:
                od_sel = torch.from_numpy(nt_pa_pos[: min(192, int(nt_pa_pos.size))])
                n_od = int(od_sel.numel())
                m_lo = torch.from_numpy(rng.uniform(55.0, 175.0, size=n_od).astype(np.float32))
                dm_hi = torch.from_numpy(rng.uniform(25.0, 75.0, size=n_od).astype(np.float32))
                m_hi = torch.clamp(m_lo + dm_hi, max=240.0)
                dm_hi_eff = torch.clamp(m_hi - m_lo, min=10.0)

                m_m1 = torch.from_numpy(rng.uniform(4.0, 32.0, size=n_od).astype(np.float32))
                dm_mid = torch.from_numpy(rng.uniform(12.0, 30.0, size=n_od).astype(np.float32))
                m_m2 = m_m1 + dm_mid

                # Mix original maps (50%) and random maps (50%) so no single map (Map A / Map 0 / Map 11) spikes!
                map_od = map_b[od_sel].clone()
                rand_m = torch.from_numpy(rng.integers(0, NUM_MAPS, size=n_od, dtype=np.int64))
                map_od[n_od // 2 :] = rand_m[n_od // 2 :]

                sc_od = sc_b[od_sel].repeat(4, 1).clone()
                sc_od[0:n_od, 23] = m_lo / 60.0
                sc_od[n_od : 2 * n_od, 23] = m_hi / 60.0
                sc_od[2 * n_od : 3 * n_od, 23] = m_m1 / 60.0
                sc_od[3 * n_od : 4 * n_od, 23] = m_m2 / 60.0
                _, m_od, vk_od = model(
                    sc_od,
                    map_od.repeat(4),
                    var_b[od_sel].repeat(4, 1),
                    hc_b[od_sel].repeat(4, 1),
                    zc_b[od_sel].repeat(4, 1),
                    dc_b[od_sel].repeat(4, 1),
                    dw_b[od_sel].repeat(4, 1),
                    pc_b[od_sel].repeat(4, 1),
                    pw_b[od_sel].repeat(4, 1),
                )
                v_od = m_od if margin_first else vk_od
                sl_hi = (v_od[n_od : 2 * n_od] - v_od[0:n_od]) / dm_hi_eff
                sl_mid = (v_od[3 * n_od : 4 * n_od] - v_od[2 * n_od : 3 * n_od]) / dm_mid
                early_mid_m = ((sc_b[od_sel, 8] * 40.0) <= 23.0).float()
                em_den = torch.clamp(early_mid_m.sum(), min=1.0)
                l_ood_m = (
                    (F.relu(sl_hi - 0.020) * 18.0).pow(2).mean()
                    + (F.relu(-0.005 - sl_hi) * 15.0).pow(2).mean()
                    + ((F.relu(sl_mid - 0.120) * 10.0).pow(2) * early_mid_m).sum() / em_den
                    + ((F.relu(0.020 - sl_mid) * 8.0).pow(2) * early_mid_m).sum() / em_den
                )
                loss = loss + float(ood_money_coef) * l_ood_m

            # Causal-v3/v4/v5 Regularizer C: Hybrid Mean-Band + Wide Pointwise Guardrail Analytical Jacobian
            # Strictly on non-terminal post_action rows so Early/Mid/Late curvature & SetupKeep stay 100% free!
            if (causal_grad_coef > 0.0 or causal_v4_coef > 0.0) and not in_stage1 and nt_pa_pos.size >= 16:
                jc_sel = torch.from_numpy(nt_pa_pos[: min(192, int(nt_pa_pos.size))])
                sc_j = sc_b[jc_sel].detach().clone().requires_grad_(True)
                _, m_j, vk_j = model(
                    sc_j, map_b[jc_sel], var_b[jc_sel], hc_b[jc_sel], zc_b[jc_sel],
                    dc_b[jc_sel], dw_b[jc_sel], pc_b[jc_sel], pw_b[jc_sel],
                )
                v_j = m_j if margin_first else vk_j
                g_sc = torch.autograd.grad(v_j.sum(), sc_j, create_graph=True)[0]
                if causal_grad_coef > 0.0:
                    if margin_first:
                        # Exact-VP v_mgn bands aligned to D1 Sib_1.80B v_obs_mgn OLS + #109 gates
                        jac_specs = (
                            (23, 1.0 / 60.0, 0.050, 0.095, -0.01,  0.160, 10.0),  # Money_+1
                            (24, 1.0 / 5.0,  0.52,  0.74,   0.15,  1.20,  2.0),   # X_+1
                            (27, 1.0 / 4.0, -0.05,  0.40,  -0.55,  1.10,  1.0),   # AvailWork_+1
                            (29, 1.0 / 4.0,  1.05,  2.35,  -0.40,  4.00,  1.4),   # Unis_+1
                            (70, 1.0 / 5.0, -0.70, -0.05,  -1.50,  0.15,  1.2),   # Pavilions_+1 <= 0
                            (89, 1.0 / 8.0,  0.12,  0.32,  -0.05,  0.55,  2.2),   # HandCnt_+1
                            (91, 1.0 / 5.0,  0.15,  0.48,  -0.10,  0.85,  1.0),   # Playable_+1
                            (92, 1.0 / 5.0,  0.15,  0.55,  -0.10,  1.00,  1.0),   # Housed_+1
                        )
                    else:
                        # (col, step_u, mean_lo, mean_hi, pw_lo, pw_hi, w_scale)
                        jac_specs = (
                            (23, 1.0 / 60.0, 0.055, 0.095, -0.01,  0.155, 10.0),  # Money_+1
                            (24, 1.0 / 5.0,  0.50,  0.74,   0.15,  1.05,  1.5),   # X_+1
                            (27, 1.0 / 4.0, -0.05,  0.30,  -0.45,  0.85,  1.2),   # AvailWork_+1
                            (29, 1.0 / 4.0,  0.95,  1.90,  -0.30,  3.20,  1.0),   # Unis_+1
                            (70, 1.0 / 5.0, -0.60, -0.05,  -1.20,  0.15,  1.2),   # Pavilions_+1 <= 0
                            (89, 1.0 / 8.0,  0.12,  0.32,  -0.05,  0.55,  1.5),   # HandCnt_+1 (with zero-mean E_hand_disp)
                            (91, 1.0 / 5.0,  0.12,  0.38,  -0.10,  0.70,  1.0),   # Playable_+1
                            (92, 1.0 / 5.0,  0.12,  0.40,  -0.10,  0.75,  1.0),   # Housed_+1
                        )
                    l_jac = pred_w.new_tensor(0.0)
                    mid_mon_mask = (sc_j[:, 23].detach() <= 0.85).float()
                    mid_mon_den = torch.clamp(mid_mon_mask.sum(), min=1.0)
                    for col, step_u, m_lo_v, m_hi_v, pw_lo_v, pw_hi_v, w_sc in jac_specs:
                        sl = g_sc[:, col] * float(step_u)
                        if col == 23:
                            m_sl = (sl * mid_mon_mask).sum() / mid_mon_den
                            pw_v = ((F.relu(sl - pw_hi_v) * w_sc).pow(2) + (F.relu(pw_lo_v - sl) * w_sc).pow(2))
                            l_pw = (pw_v * mid_mon_mask).sum() / mid_mon_den
                        else:
                            m_sl = sl.mean()
                            l_pw = ((F.relu(sl - pw_hi_v) * w_sc).pow(2) + (F.relu(pw_lo_v - sl) * w_sc).pow(2)).mean()
                        l_mean = (F.relu(m_sl - m_hi_v) * w_sc).pow(2) + (F.relu(m_lo_v - m_sl) * w_sc).pow(2)
                        l_jac = l_jac + (2.0 * l_mean + 0.5 * l_pw)
                    loss = loss + float(causal_grad_coef) * (l_jac / float(len(jac_specs)))

                # Causal-v4 Jacobian Terms (#92/#93): Hybrid mean-band + wide pointwise guardrails so
                # Action slots/effPower >= 0, Icons [73..88] >= 0, Round[16] <= 0.30 VP/break, FinalLeft[11] bounded
                # WITHOUT crushing state-dependent curvature or R2_delta_nt!
                if causal_v4_coef > 0.0:
                    l_v4_jac = pred_w.new_tensor(0.0)
                    # 1. Action-card slot/effPower monotonic non-negativity (all 5 actions -> single 5->1 strictly < 0!)
                    slot_eff_cols = (35, 36, 39, 40, 43, 44, 47, 48, 51, 52)
                    g_se = g_sc[:, slot_eff_cols]
                    l_se = (
                        0.40 * F.relu(0.0 - g_se).pow(2).mean()
                        + 0.15 * F.relu(g_se - 2.80).pow(2).mean()
                        + 2.00 * F.relu(0.20 - g_se.mean(dim=0)).pow(2).mean()
                    )
                    l_v4_jac = l_v4_jac + 1.2 * l_se

                    # 2. All 13 continent + animal icons [73..85] strictly non-negative on mean + wide pointwise floor
                    g_ic13 = g_sc[:, 73:86]
                    l_ic13 = (
                        0.25 * F.relu(-0.40 - g_ic13).pow(2).mean()
                        + 0.10 * F.relu(g_ic13 - 6.50).pow(2).mean()
                        + 2.50 * F.relu(0.25 - g_ic13.mean(dim=0)).pow(2).mean()
                    )
                    # Science/Water/Rock [86..88] strictly non-negative
                    g_swr = g_sc[:, 86:89]
                    l_swr = (
                        0.20 * F.relu(-0.20 - g_swr).pow(2).mean()
                        + 1.50 * F.relu(0.30 - g_swr.mean(dim=0)).pow(2).mean()
                    )
                    l_v4_jac = l_v4_jac + 1.0 * l_ic13 + 0.4 * l_swr

                    # 3. Round[16] cap (|dVK / (+1/6 break)| <= 0.25 VP => |mean(g16)| <= 1.20) + sparse FinalLeft[11]
                    l_round = (
                        0.25 * F.relu(g_sc[:, 16].abs() - 2.80).pow(2).mean()
                        + 2.50 * F.relu(g_sc[:, 16].mean().abs() - 1.20).pow(2)
                    )
                    l_fleft = F.relu(g_sc[:, 11].abs() - 1.80).pow(2).mean()
                    l_v4_jac = l_v4_jac + 0.40 * l_round + 0.20 * l_fleft
                    loss = loss + float(causal_v4_coef) * l_v4_jac

            # Causal-v4 Counterfactual Probes (#92/#93, step % 2 == 0):
            #   (a) Physical 5->1 action-card rotations (a: 5->1, others +1) capped <= +0.12 VP & >= -0.75 VP
            #   (b) Special Enclosures [65..68] (0->1) bounded in [+0.20, +1.50] dVK (kills sparse remAviary +9.19/+24.4!)
            #   (c) FinalTriggered [10] (0->1): strictly <= -0.15 when behind (VP_diff<0), bounded [-0.5, +0.9] ahead!
            if causal_v4_coef > 0.0 and not in_stage1 and (step % 2 == 0) and nt_pa_pos.size >= 16:
                n_cf = min(48, int(nt_pa_pos.size))
                cf_sel = torch.from_numpy(nt_pa_pos[:n_cf])
                sc_cf0 = sc_b[cf_sel].detach()
                map_cf0 = map_b[cf_sel]
                var_cf0 = var_b[cf_sel]
                hc_cf0 = hc_b[cf_sel]
                zc_cf0 = zc_b[cf_sel]
                dc_cf0 = dc_b[cf_sel]
                dw_cf0 = dw_b[cf_sel]
                pc_cf0 = pc_b[cf_sel]
                pw_cf0 = pw_b[cf_sel]

                # (b) Special enclosures [65..68] baseline (all 0) + 4 individual 0->1 flips + (c) FinalTriggered [10] 0->1
                sc_sp_base = sc_cf0.clone()
                sc_sp_base[:, 65:69] = 0.0
                sc_sp_base[:, 10] = 0.0
                sc_sp_list = [sc_sp_base]
                for k_sp in range(4):
                    s_k = sc_sp_base.clone()
                    s_k[:, 65 + k_sp] = 1.0
                    sc_sp_list.append(s_k)
                s_fin1 = sc_sp_base.clone()
                s_fin1[:, 10] = 1.0
                sc_sp_list.append(s_fin1)

                # (a) Physical 5->1 rotations across ALL 5 actions on first n_rot states
                n_rot = min(32, n_cf)
                sc_r0 = sc_cf0[:n_rot]
                # Preserve each card's effective-power offset relative to its slot (e.g. multiplier/variant offsets)
                slot_cols_5 = [35, 39, 43, 47, 51]
                eff_cols_5 = [36, 40, 44, 48, 52]
                cur_slots = torch.round(sc_r0[:, slot_cols_5] * 5.0).clamp(1.0, 5.0)
                eff_off = sc_r0[:, eff_cols_5] * 6.0 - cur_slots
                rot_pre_list = []
                rot_post_list = []
                for a_tgt in range(NUM_ACTIONS):
                    others = [o for o in range(NUM_ACTIONS) if o != a_tgt]
                    # Assign a random valid permutation of slots {1,2,3,4} to the other 4 actions, and 5 to a_tgt
                    perm4 = torch.from_numpy(
                        np.array([rng.permutation([1.0, 2.0, 3.0, 4.0]) for _ in range(n_rot)], dtype=np.float32)
                    )
                    s_pre = sc_r0.clone()
                    s_post = sc_r0.clone()
                    s_pre[:, slot_cols_5[a_tgt]] = 5.0 / 5.0
                    s_pre[:, eff_cols_5[a_tgt]] = torch.clamp((5.0 + eff_off[:, a_tgt]) / 6.0, -0.5, 1.5)
                    s_post[:, slot_cols_5[a_tgt]] = 1.0 / 5.0
                    s_post[:, eff_cols_5[a_tgt]] = torch.clamp((1.0 + eff_off[:, a_tgt]) / 6.0, -0.5, 1.5)
                    for oi, o_act in enumerate(others):
                        sl_o = perm4[:, oi]
                        s_pre[:, slot_cols_5[o_act]] = sl_o / 5.0
                        s_pre[:, eff_cols_5[o_act]] = torch.clamp((sl_o + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
                        s_post[:, slot_cols_5[o_act]] = (sl_o + 1.0) / 5.0
                        s_post[:, eff_cols_5[o_act]] = torch.clamp((sl_o + 1.0 + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
                    rot_pre_list.append(s_pre)
                    rot_post_list.append(s_post)

                # Single fused forward pass for all counterfactual probes!
                sc_cf_all = torch.cat(sc_sp_list + rot_pre_list + rot_post_list, dim=0)
                idx_sp = torch.arange(n_cf, dtype=torch.long).repeat(6)
                idx_rt = torch.arange(n_rot, dtype=torch.long).repeat(10)
                idx_cat = torch.cat([idx_sp, idx_rt], dim=0)
                _, m_cf_all, vk_cf_all = model(
                    sc_cf_all,
                    map_cf0[idx_cat],
                    var_cf0[idx_cat],
                    hc_cf0[idx_cat],
                    zc_cf0[idx_cat],
                    dc_cf0[idx_cat],
                    dw_cf0[idx_cat],
                    pc_cf0[idx_cat],
                    pw_cf0[idx_cat],
                )
                v_cf_all = m_cf_all if margin_first else vk_cf_all
                vk_sp_blk = v_cf_all[: 6 * n_cf].view(6, n_cf)
                vk_sp0 = vk_sp_blk[0]
                d_sp = vk_sp_blk[1:5] - vk_sp0.unsqueeze(0)  # [4, n_cf]
                l_spec_enc = (
                    (F.relu(d_sp - 1.40) * 2.5).pow(2).mean()
                    + (F.relu(0.20 - d_sp) * 2.5).pow(2).mean()
                )

                d_fin = vk_sp_blk[5] - vk_sp0  # [n_cf]
                behind_m = (sc_cf0[:, PHI_IDX_OPP_PRI_VP_DIFF] < -0.02).float()
                ahead_m = 1.0 - behind_m
                l_fin = (
                    ((F.relu(d_fin - (-0.10)) * 2.0).pow(2) * behind_m).sum() / torch.clamp(behind_m.sum(), min=1.0)
                    + ((F.relu(-3.5 - d_fin) * 0.8).pow(2) * behind_m).sum() / torch.clamp(behind_m.sum(), min=1.0)
                    + ((F.relu(d_fin - 1.40) * 1.5).pow(2) * ahead_m).sum() / torch.clamp(ahead_m.sum(), min=1.0)
                    + ((F.relu(-0.50 - d_fin) * 1.2).pow(2) * ahead_m).sum() / torch.clamp(ahead_m.sum(), min=1.0)
                )

                vk_rt_blk = v_cf_all[6 * n_cf :].view(10, n_rot)
                d_rot = vk_rt_blk[5:10] - vk_rt_blk[0:5]  # [5, n_rot]
                d_rot_mean = d_rot.mean(dim=1)  # [5]
                l_rot = (
                    (F.relu(d_rot_mean - 0.08) * 4.5).pow(2).mean()
                    + (F.relu(d_rot - 0.25) * 1.6).pow(2).mean()
                    + (F.relu(-1.10 - d_rot_mean) * 1.5).pow(2).mean()
                )

                loss = loss + float(causal_v4_coef) * (1.4 * l_spec_enc + 0.8 * l_fin + 1.0 * l_rot)

            if in_qat and qat_reg_coef > 0.0:
                loss = loss + float(qat_reg_coef) * model.quantization_reg_loss()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            if zero_mean_card_emb:
                with torch.no_grad():
                    model.e_hand_disp[1:].sub_(model.e_hand_disp[1:].mean(dim=0, keepdim=True))
                    model.e_zoo_proj[1:].sub_(model.e_zoo_proj[1:].mean(dim=0, keepdim=True))
            model.clamp_quant_weights(max_weight_abs)

            if ema_decay > 0.0 and not in_qat:
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

            loss_acc += float(loss.item())
            lw_acc += float(l_win.item())
            lm_acc += float(l_mgn.item())
            lrk_acc += float(l_rank.item())
            n_batches += 1
            step += 1

        model.use_qat = False
        eval_net = model if in_qat else (ema_model if (ema_decay > 0.0 and ep >= 2) else model)
        val_m = evaluate_model(eval_net, val_data)
        r2_all = float(val_m["all"].get("r2_win", -1.0))
        r2_t15 = float(val_m["turns_ge_15"].get("r2_win", -1.0))
        r2_mgn_t15 = float(val_m["turns_ge_15"].get("r2_mgn", -1.0))
        ece_mc = float(val_m["all"].get("ece_mc", 1.0))
        r2_delta = val_m.get("sibling_r2_delta")
        r2_delta_mgn = val_m.get("sibling_r2_delta_mgn_nt")
        top1_acc = val_m.get("sibling_top1_acc")
        top1_mgn = val_m.get("sibling_top1_mgn_acc")
        if margin_first and r2_delta_mgn is not None and top1_mgn is not None:
            cand_score = (10.0 if in_qat else 0.0) + 0.55 * float(r2_delta_mgn) + 0.30 * float(top1_mgn) + 0.15 * r2_mgn_t15 - 0.80 * max(0.0, ece_mc - 0.025)
        elif r2_delta is not None and top1_acc is not None:
            cand_score = (10.0 if in_qat else 0.0) + 0.55 * float(r2_delta) + 0.30 * float(top1_acc) + 0.15 * r2_t15 - 0.50 * max(0.0, ece_mc - 0.020)
        else:
            cand_score = (10.0 if in_qat else 0.0) + 0.5 * r2_all + 0.5 * r2_t15 - 0.5 * ece_mc
        if cand_score > best_score:
            best_score = cand_score
            best_state = {k: v.detach().clone() for k, v in eval_net.state_dict().items()}
        ep_row = {
            "epoch": ep + 1,
            "qat": in_qat,
            "loss": round(loss_acc / max(1, n_batches), 5),
            "l_win": round(lw_acc / max(1, n_batches), 5),
            "l_mgn": round(lm_acc / max(1, n_batches), 5),
            "l_rank": round(lrk_acc / max(1, n_batches), 5),
            "val_r2_win": val_m["all"].get("r2_win"),
            "val_r2_t15": val_m["turns_ge_15"].get("r2_win"),
            "val_r2_mgn": val_m["all"].get("r2_mgn"),
            "val_ece_mc": val_m["all"].get("ece_mc"),
            "val_r2_delta": r2_delta,
            "val_r2_delta_mgn_nt": r2_delta_mgn,
            "val_top1_acc": top1_acc,
            "val_top1_mgn_acc": top1_mgn,
            "val_pair_acc": val_m.get("sibling_pair_acc"),
        }
        history.append(ep_row)
        print(
            f"  [ep {ep+1:02d}/{epochs:02d}{' QAT' if in_qat else ''}] "
            f"loss={ep_row['loss']:.4f} R2_all={ep_row['val_r2_win']} R2_t15={ep_row['val_r2_t15']} "
            f"R2_d={r2_delta} R2_dm={r2_delta_mgn} top1m={top1_mgn} ECE={ep_row['val_ece_mc']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val = evaluate_model(model, val_data)
    gates = {
        "r2_win_all_ge_0_78": bool(final_val["all"].get("r2_win", 0.0) >= 0.78),
        "r2_win_t15_ge_0_85": bool(final_val["turns_ge_15"].get("r2_win", 0.0) >= 0.85),
        "ece_le_0_04": bool(final_val["all"].get("ece_mc", 1.0) <= 0.04),
    }
    report = {
        "train_diag": tr_diag,
        "val_diag": va_diag,
        "epochs": epochs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_val": final_val,
        "gates": gates,
        "history": history,
    }
    return model, report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU offline distillation for Arkos-H2 H2ValueNet.")
    ap.add_argument("--train-npz", nargs="+", required=True, help="One or more D1/D4 training NPZ files")
    ap.add_argument("--val-npz", nargs="+", required=True, help="One or more D1/D4 validation NPZ files")
    ap.add_argument("--out-ckpt", type=str, required=True, help="Output FP32 PyTorch checkpoint (.pt)")
    ap.add_argument("--out-report", type=str, default="", help="Optional JSON metrics report path")
    ap.add_argument("--phase", type=str, choices=["phase_a", "phase_b"], default="phase_a")
    ap.add_argument("--teacher-sha256", type=str, default="", help="Source Arkos 2.2 teacher .pt SHA256 hex")
    ap.add_argument("--provenance", type=str, default="arkos-2.2-distill", help="Provenance tag (<=160 UTF-8 bytes)")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-min", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--emb-weight-decay", type=float, default=1e-2)
    ap.add_argument("--e-map-weight-decay", type=float, default=None)
    ap.add_argument("--emb-lr-mult", type=float, default=0.6)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--input-noise-std", type=float, default=0.0)
    ap.add_argument("--mc-blend", type=float, default=0.0, help="MC weight on on-trajectory rows (0.0 = pure V_obs)")
    ap.add_argument("--mask-aug-prob", type=float, default=0.15)
    ap.add_argument("--global-coef", type=float, default=0.35)
    ap.add_argument("--delta-coef", type=float, default=5.0)
    ap.add_argument("--listnet-coef", type=float, default=0.50)
    ap.add_argument("--pair-rank-coef", type=float, default=0.20)
    ap.add_argument("--mgn-loss-coef", type=float, default=0.35)
    ap.add_argument("--deconfound-map", action="store_true")
    ap.add_argument("--map-span-coef", type=float, default=0.0)
    ap.add_argument("--zero-mean-card-emb", action="store_true")
    ap.add_argument("--ood-money-coef", type=float, default=0.0)
    ap.add_argument("--causal-grad-coef", type=float, default=0.0)
    ap.add_argument("--causal-v4-coef", type=float, default=0.0)
    ap.add_argument("--margin-first", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-weight-abs", type=float, default=0.22)
    ap.add_argument("--stage1-epochs", type=int, default=0, help="Warmup epochs with global loss + dropout before causal Stage 2 (dropout=0)")
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--qat-epochs", type=int, default=0, help="Optional final epochs with Int8 STE QAT")
    ap.add_argument("--qat-reg-coef", type=float, default=100.0, help="L2 Int8 grid pull during QAT epochs")
    ap.add_argument("--num-threads", type=int, default=0, help="PyTorch CPU intra-op threads (0=default)")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--require-gates", action="store_true", help="Exit non-zero if R^2/ECE gates fail")
    args = ap.parse_args()

    train_data = load_npz_files([Path(p) for p in args.train_npz])
    val_data = load_npz_files([Path(p) for p in args.val_npz])

    model, report = train_h2_valuenet(
        train_data,
        val_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        emb_weight_decay=args.emb_weight_decay,
        e_map_weight_decay=args.e_map_weight_decay,
        emb_lr_mult=args.emb_lr_mult,
        dropout=args.dropout,
        input_noise_std=args.input_noise_std,
        mc_blend=args.mc_blend,
        mask_aug_prob=args.mask_aug_prob,
        global_coef=args.global_coef,
        delta_coef=args.delta_coef,
        listnet_coef=args.listnet_coef,
        pair_rank_coef=args.pair_rank_coef,
        mgn_loss_coef=args.mgn_loss_coef,
        deconfound_map=args.deconfound_map,
        map_span_coef=args.map_span_coef,
        zero_mean_card_emb=args.zero_mean_card_emb,
        ood_money_coef=args.ood_money_coef,
        causal_grad_coef=args.causal_grad_coef,
        causal_v4_coef=args.causal_v4_coef,
        margin_first=args.margin_first,
        ema_decay=args.ema_decay,
        max_weight_abs=args.max_weight_abs,
        stage1_epochs=args.stage1_epochs,
        grad_clip=args.grad_clip,
        qat_epochs=args.qat_epochs,
        qat_reg_coef=args.qat_reg_coef,
        num_threads=args.num_threads,
        seed=args.seed,
    )

    mode_mask = MODE_MASK_PHASE_A if args.phase == "phase_a" else MODE_MASK_ALL_PHASE_B
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "h2_valuenet_v1",
            "mode_mask": mode_mask,
            "teacher_sha256": args.teacher_sha256,
            "provenance": args.provenance,
            "state_dict": model.state_dict(),
            "numpy_params": model.export_numpy_params(),
            "report": report,
        },
        str(out_p),
    )
    if args.out_report:
        rp = Path(args.out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[TRAIN_H2 DONE] ckpt={out_p} mode_mask=0x{mode_mask:03x} "
        f"R2_all={report['final_val']['all'].get('r2_win')} "
        f"R2_t15={report['final_val']['turns_ge_15'].get('r2_win')} "
        f"ECE={report['final_val']['all'].get('ece_mc')} "
        f"gates={report['gates']} ({report['elapsed_s']}s)"
    )
    if args.require_gates and not all(report["gates"].values()):
        raise SystemExit(f"Distillation acceptance gates failed: {report['gates']}")


if __name__ == "__main__":
    main()
