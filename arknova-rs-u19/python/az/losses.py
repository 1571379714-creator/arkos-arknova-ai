"""Phase 3 Gumbel AlphaZero Losses (HL-Gauss + PCR Policy CE + KataGo Aux) & LIVE Calibration Metrics."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from python.az.model_az import log_probabilities


def hl_gauss_targets(
    y: torch.Tensor,
    *,
    num_bins: int = 51,
    vmin: float = -50.0,
    vmax: float = 50.0,
    sigma_bins: float = 1.5,
) -> torch.Tensor:
    """Exact HL-Gauss histogram targets (Imani & White 2018 / Farebrother et al. ICML 2024).

    Maps scalar VP margin `y` (shape `[B]`) into a smooth probability distribution over `num_bins`
    bins spanning `[vmin, vmax]` via Gaussian CDF integration with `sigma = sigma_bins * bin_width`.
    """
    bin_width = (vmax - vmin) / float(num_bins - 1)
    sigma = sigma_bins * bin_width
    # Bin edges span [vmin - bw/2, vmax + bw/2] so bin centers lie exactly at linspace(vmin, vmax, num_bins)
    edges = torch.linspace(
        vmin - 0.5 * bin_width,
        vmax + 0.5 * bin_width,
        num_bins + 1,
        device=y.device,
        dtype=torch.float32,
    )
    y_clamped = y.float().clamp(vmin, vmax).unsqueeze(1)  # [B, 1]
    inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_clamped) * inv_sqrt2_sig))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs


def unpack_bits(mask: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Unpack `u8` bitmask `[B]` into float32 `[B, n_bits]` in {0.0, 1.0}."""
    shifts = torch.arange(n_bits, device=mask.device, dtype=torch.int64).unsqueeze(0)
    return ((mask.long().unsqueeze(1) >> shifts) & 1).float()


def compute_az_loss(
    outputs: dict[str, torch.Tensor],
    raw_batch: dict,
    device: torch.device,
    *,
    use_aux_heads: bool = False,
    pol_weight: float = 1.5,
    wdl_weight: float = 0.5,
    margin_weight: float = 0.25,
    aux_weight: float = 0.25,
    wdl_label_smoothing: float = 0.03,
    sigma_bins: float = 1.5,
    margin_min: float = -50.0,
    margin_max: float = 50.0,
    anchor_logp: torch.Tensor | None = None,
    kl_anchor_weight: float = 0.0,
    pol_state_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Gumbel AZ loss with PCR policy masking and zero reward shaping."""
    logits = outputs["logits"].float()
    owner = outputs["owner"]
    wdl_logits = outputs["wdl_logits"].float()
    margin_logits = outputs["margin_logits"].float()
    B = int(wdl_logits.shape[0])

    # 1. Policy Cross-Entropy: masked strictly to `is_full_search == 1` (& optional frame mask) decisions!
    logp = log_probabilities(logits, owner, B)
    target_pi = torch.from_numpy(raw_batch["improved_policy"]).to(device=device, dtype=torch.float32)
    is_full = torch.from_numpy(raw_batch["is_full_search"]).to(device=device, dtype=torch.float32)  # [B]
    eff_full = (is_full * pol_state_mask) if pol_state_mask is not None else is_full
    full_opt_mask = eff_full.index_select(0, owner)  # [M]
    n_full = eff_full.sum().clamp_min(1.0)
    pol_ce_per_opt = -(target_pi * logp) * full_opt_mask
    loss_pol = pol_ce_per_opt.sum() / n_full
    loss_kl_val = 0.0
    if anchor_logp is not None and kl_anchor_weight > 0.0:
        # Forward KL(pi_anchor || pi_theta) across ALL states in batch: preserves 286M rare-state & opening sharpness!
        p_anc = anchor_logp.exp()
        kl_per_opt = p_anc * (anchor_logp - logp)
        loss_kl = kl_per_opt.sum() / float(max(1, B))
        loss_kl_val = float(loss_kl.item())
    else:
        loss_kl = None
    # Policy entropy on full-search states (diagnostic only)
    with torch.no_grad():
        ent_per_opt = -(logp.exp() * logp) * full_opt_mask
        pol_entropy = float((ent_per_opt.sum() / n_full).item())
        tgt_ent = float((-(target_pi * target_pi.clamp_min(1e-8).log()) * full_opt_mask).sum().item() / n_full.item())

    # 2. WDL 3-way Cross-Entropy (`outcome_win in {-1, 0, +1}` -> class `{0, 1, 2}`)
    outcome_win = torch.from_numpy(raw_batch["outcome_win"]).to(device=device, dtype=torch.long)
    wdl_cls = (outcome_win + 1).clamp(0, 2)
    loss_wdl = F.cross_entropy(wdl_logits, wdl_cls, label_smoothing=wdl_label_smoothing)

    # 3. HL-Gauss 51-bin VP Margin Cross-Entropy
    vp_margin = torch.from_numpy(raw_batch["vp_margin"]).to(device=device, dtype=torch.float32)
    margin_tgt = hl_gauss_targets(
        vp_margin, num_bins=margin_logits.shape[-1], vmin=margin_min, vmax=margin_max, sigma_bins=sigma_bins
    )
    margin_logp = F.log_softmax(margin_logits, dim=-1)
    loss_margin = -(margin_tgt * margin_logp).sum(dim=-1).mean()

    total_loss = pol_weight * loss_pol + wdl_weight * loss_wdl + margin_weight * loss_margin
    if loss_kl is not None:
        total_loss = total_loss + kl_anchor_weight * loss_kl

    # Optional standalone de-privileged `V_obs` head loss (inputs detached, zero interference with main trunks!)
    loss_obs_wdl_val = 0.0
    if "obs_wdl_logits" in outputs and "obs_margin_logits" in outputs:
        obs_wdl_loss = F.cross_entropy(outputs["obs_wdl_logits"].float(), wdl_cls, label_smoothing=wdl_label_smoothing)
        obs_mgn_logp = F.log_softmax(outputs["obs_margin_logits"].float(), dim=-1)
        obs_mgn_loss = -(margin_tgt * obs_mgn_logp).sum(dim=-1).mean()
        total_loss = total_loss + wdl_weight * obs_wdl_loss + margin_weight * obs_mgn_loss
        loss_obs_wdl_val = float(obs_wdl_loss.item())

    stats = {
        "loss_total": float(total_loss.item()),
        "loss_pol": float(loss_pol.item()),
        "loss_wdl": float(loss_wdl.item()),
        "loss_margin": float(loss_margin.item()),
        "loss_aux": 0.0,
        "loss_obs_wdl": loss_obs_wdl_val,
        "loss_kl_anc": loss_kl_val,
        "pol_ent": pol_entropy,
        "tgt_ent": tgt_ent,
        "full_frac": float(is_full.mean().item()),
    }

    # 4. Optional KataGo Dense Auxiliary Heads (Step 3.2 single-variable ablation)
    if use_aux_heads and "aux_scalars" in outputs and "aux_binary" in outputs:
        my_vp = torch.from_numpy(raw_batch["my_final_vp"]).to(device=device, dtype=torch.float32) / 30.0
        opp_vp = torch.from_numpy(raw_batch["opp_final_vp"]).to(device=device, dtype=torch.float32) / 30.0
        my_cons = torch.from_numpy(raw_batch["my_final_cons"]).to(device=device, dtype=torch.float32) / 20.0
        opp_cons = torch.from_numpy(raw_batch["opp_final_cons"]).to(device=device, dtype=torch.float32) / 20.0
        t_rem = torch.from_numpy(raw_batch["turns_remaining"]).to(device=device, dtype=torch.float32) / 30.0
        aux_sc_tgt = torch.stack([my_vp, opp_vp, my_cons, opp_cons, t_rem], dim=1)
        loss_aux_sc = F.smooth_l1_loss(outputs["aux_scalars"].float(), aux_sc_tgt)

        my_upg = unpack_bits(torch.from_numpy(raw_batch["my_final_upgrades"]).to(device=device), 5)
        opp_upg = unpack_bits(torch.from_numpy(raw_batch["opp_final_upgrades"]).to(device=device), 5)
        my_bp = unpack_bits(torch.from_numpy(raw_batch["my_base_projects"]).to(device=device), 3)
        opp_bp = unpack_bits(torch.from_numpy(raw_batch["opp_base_projects"]).to(device=device), 3)
        aux_bin_tgt = torch.cat([my_upg, opp_upg, my_bp, opp_bp], dim=1)  # [B, 16]
        loss_aux_bin = F.binary_cross_entropy_with_logits(outputs["aux_binary"].float(), aux_bin_tgt)

        loss_aux = loss_aux_sc + loss_aux_bin
        total_loss = total_loss + aux_weight * loss_aux
        stats["loss_aux"] = float(loss_aux.item())
        stats["loss_total"] = float(total_loss.item())

    return total_loss, stats


def compute_calibration_buckets(
    win_prob: np.ndarray,
    pred_margin: np.ndarray | None,
    outcome_win: np.ndarray,
    vp_margin: np.ndarray,
    turn_number: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute LIVE turn-bucketed Brier Score, 10-bin ECE, and VP MAE (Iron Law #5)."""
    y_win = (outcome_win.astype(np.float32) + 1.0) * 0.5  # Loss=0.0, Draw=0.5, Win=1.0
    p = np.clip(win_prob.astype(np.float32), 0.0, 1.0)
    t = turn_number.astype(np.int32)
    m_true = vp_margin.astype(np.float32)

    buckets = {
        "T<=12": t <= 12,
        "T13-24": (t >= 13) & (t <= 24),
        "T>=25": t >= 25,
        "all": np.ones_like(t, dtype=bool),
    }
    res: dict[str, dict[str, float]] = {}
    for name, mask in buckets.items():
        cnt = int(mask.sum())
        if cnt == 0:
            res[name] = {"n": 0, "brier": float("nan"), "ece": float("nan"), "vp_mae": float("nan")}
            continue
        pm = p[mask]
        ym = y_win[mask]
        brier = float(np.mean((pm - ym) ** 2))
        # 10-bin Expected Calibration Error (ECE)
        ece = 0.0
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            in_b = (pm >= lo) & (pm < hi if b < 9 else pm <= hi)
            nb = int(in_b.sum())
            if nb > 0:
                ece += (nb / cnt) * abs(float(pm[in_b].mean()) - float(ym[in_b].mean()))
        vp_mae = float(np.mean(np.abs(pred_margin[mask] - m_true[mask]))) if pred_margin is not None else float("nan")
        res[name] = {"n": cnt, "brier": brier, "ece": float(ece), "vp_mae": vp_mae}
    return res
