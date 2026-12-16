"""Module 5: Frozen-Policy ICML 2024 HL-Gauss Distributional Calibrated Value Network.

Trains a dedicated public-observation value network V^{pi_286}(s) specifically calibrated
to `ema_286M.pt`'s actual play without touching `ema_286M.pt`'s policy weights (zero policy risk).

Outputs:
1. Calibrated win probability `P(win | s)` via BCE loss against exact terminal outcome `{0, 0.5, 1}`
2. 51-bin HL-Gauss distributional VP margin `E[my_vp - opp_vp | s]` over `[-50, +50]` (Farebrother et al., ICML 2024)
3. KataGo-style dense auxiliary heads (my final VP, opp final VP, remaining turns, final upgrade mask)
   to sharpen state representations from far fewer games.

At inference time, returns scalar value matching `fast_rollout.terminal_value`:
    V_cal(s) = (2 * P_win(s) - 1) + 0.08 * tanh(E_margin(s) / 15.0)
Strictly reads ONLY public state features (zero hidden-info leakage by construction!).
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import match as MATCH, model as M

N_BINS = 51
V_MIN = -50.0
V_MAX = 50.0


def hl_gauss_targets(values: torch.Tensor, *, n_bins: int = N_BINS, v_min: float = V_MIN, v_max: float = V_MAX, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Convert scalar targets `[B]` into ICML 2024 HL-Gauss histogram probabilities `[B, n_bins]`."""
    device = values.device
    edges = torch.linspace(v_min, v_max, n_bins + 1, device=device, dtype=torch.float32)
    bin_width = (v_max - v_min) / n_bins
    sigma = max(1e-4, sigma_ratio * bin_width)
    clamped = values.float().clamp(v_min, v_max).unsqueeze(1)  # [B, 1]
    inv_s = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - clamped) * inv_s))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=1, keepdim=True)


class CalibratedHLGaussValueNet(nn.Module):
    """Public-observation calibrated distributional value network warm-started from a policy checkpoint."""

    def __init__(
        self,
        net_cfg: dict[str, Any],
        *,
        n_bins: int = N_BINS,
        v_min: float = V_MIN,
        v_max: float = V_MAX,
        margin_weight: float = 0.08,
        margin_scale: float = 15.0,
    ):
        super().__init__()
        self.net_cfg = dict(net_cfg)
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.margin_weight = float(margin_weight)
        self.margin_scale = float(margin_scale)

        # Build an identical public backbone (encoder + trunk -> state_dim)
        # We only invoke `_encode_state` and `trunk` so priv_* is NEVER read!
        self.backbone = M.Net(**self.net_cfg)
        d = int(self.net_cfg.get("state_dim", 256))
        h = int(self.net_cfg.get("trunk_hidden", 512))

        self.head_mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, h),
            nn.SiLU(),
            nn.Linear(h, d),
            nn.SiLU(),
        )
        self.win_head = nn.Linear(d, 1)
        self.margin_bins = nn.Linear(d, self.n_bins)
        # KataGo dense auxiliary targets: [my_vp/30, opp_vp/30, rem_turns/20] + 5 upgrade logits
        self.aux_reg = nn.Linear(d, 3)
        self.aux_upg = nn.Linear(d, 5)

        centers = torch.linspace(v_min + 0.5 * (v_max - v_min) / n_bins, v_max - 0.5 * (v_max - v_min) / n_bins, n_bins)
        self.register_buffer("bin_centers", centers, persistent=True)

    @classmethod
    def from_policy_checkpoint(cls, checkpoint_path: str, device: str = "cpu") -> "CalibratedHLGaussValueNet":
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        net_cfg = dict(saved.get("net", {}))
        model = cls(net_cfg)
        model.backbone.load_state_dict(saved["model"], strict=True)
        return model.to(device)

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cuda") -> "CalibratedHLGaussValueNet":
        saved = torch.load(path, map_location=device, weights_only=True)
        model = cls(
            saved["net_cfg"],
            n_bins=saved.get("n_bins", N_BINS),
            v_min=saved.get("v_min", V_MIN),
            v_max=saved.get("v_max", V_MAX),
            margin_weight=saved.get("margin_weight", 0.08),
            margin_scale=saved.get("margin_scale", 15.0),
        ).to(device)
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        return model

    def save_checkpoint(self, path: str, meta: dict[str, Any] | None = None):
        payload = {
            "model": self.state_dict(),
            "net_cfg": self.net_cfg,
            "n_bins": self.n_bins,
            "v_min": self.v_min,
            "v_max": self.v_max,
            "margin_weight": self.margin_weight,
            "margin_scale": self.margin_scale,
            "meta": meta or {},
        }
        torch.save(payload, path)

    def forward_all(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Compute win_logit, margin_logits, expected_margin, scalar_value, and aux predictions."""
        _cards, _sets, inputs, _cells = self.backbone._encode_state(batch)
        state = self.backbone.trunk(inputs)
        feat = state + self.head_mlp(state)
        win_logit = self.win_head(feat).squeeze(-1)
        margin_logits = self.margin_bins(feat)
        margin_probs = F.softmax(margin_logits.float(), dim=-1)
        exp_margin = (margin_probs * self.bin_centers.float().unsqueeze(0)).sum(dim=-1)
        win_prob = torch.sigmoid(win_logit.float())
        scalar_val = (2.0 * win_prob - 1.0) + self.margin_weight * torch.tanh(exp_margin / self.margin_scale)
        return {
            "win_logit": win_logit,
            "win_prob": win_prob,
            "margin_logits": margin_logits,
            "exp_margin": exp_margin,
            "value": scalar_val,
            "aux_reg": self.aux_reg(feat),
            "aux_upg": self.aux_upg(feat),
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Drop-in `calibrated_value_fn(batch)` returning `[B]` float values in `[-1.08, +1.08]`."""
        return self.forward_all(batch)["value"]
