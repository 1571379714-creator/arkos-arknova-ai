#!/usr/bin/env python3
"""Offline Forensic Diagnostic & 5-Fold Deal-CV Micro-Ablation on Existing Track #3 C1 Shards.

Implements `#134` Step 2 / `#135` (< 5 min on A100, ZERO new data collection, ZERO epoch-max
selection bias):
  1. Stratifies C1 `.npz` shards into `vs_greedy` vs `mirror` (from `.meta.json` sub-batch
     `game_id` ranges) to measure `decisive_pair_frac`, continuous `Δz_mgn` signal density,
     and Base `M4 3B` accuracy on each regime.
  2. Computes empirical `K=2 vs K=2` split-half sign agreement AND within/between-decision ANOVA
     reliability (`rho_K`) + Sheppard Bayes-optimal sign-accuracy ceiling for `K=4, 8, 16` on
     both `dz_leaf` and continuous `dz_mgn` (all / `vs_greedy` / `mirror`).
  3. Runs strict **fixed-epoch 5-fold deal-level Cross-Validation** (ZERO val-max epoch selection!)
     scoring BOTH pooled OOF `pair_acc` & `root_acc` (`0.45*t8 + 0.55*leaf`) + `top1_regret` +
     `delta_sat_p_ge_08` + paired McNemar/bootstrap p-values across:
       - `Base_M4_3B`
       - `CompactPointwise_200K_zleaf` (`hidden=128, blocks=1, inp_dim=64, priv_dim=32, drop=0.25, wd=1e-2`)
       - `CompactPointwise_200K_cont_mgn` (same compact net + `0.5*L_diff(z_leaf) + 0.5*L_diff(Δtanh(z_mgn/20))`)
       - `T2_1_Pairwise_vstate_155K` (strictly antisymmetric `C(A,B) == -C(B,A)` comparator on `v_state`)
       - `T2_1_Pairwise_inp32_230K` (strictly antisymmetric comparator with compact `inputs->32` + `priv->16` skip)
  4. Emits crisp `diag_c1_offline_summary.json` (`allow_nan=False`) with exact GO/NO-GO flag
     (`Δpair_acc >= +0.015` AND `Δroot_acc >= +0.015` under fixed-epoch 5-fold deal CV -> triggers
     redesigned `100% mirror, K_pair=16, 500g` `C2-v2`).

Usage:
  python3 diag_c1_offline.py \
      --base-ckpt /content/opt_pipeline_runs/ckpts/ema_3000M_vobs_dev.pt \
      --data-dir /content/opt_pipeline_runs/track3_vrank/shards \
      --out-json /content/opt_pipeline_runs/track3_vrank/c1_diag/diag_c1_offline_summary.json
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
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_VRANK_DIR = _THIS_FILE.parent
for _candidate in (
    str(_VRANK_DIR),
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_FILE.parents[2] / "arknova-rs"),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

from python.ppo.eval_ladder import load_any_model
from train_vrank import (
    LEAF_MGN_W,
    SAT_THRESH,
    ArmSpec,
    _build_refiner_from_base_cfg,
    _compute_ece,
    _split_by_deal_seed,
    _v_leaf_from_heads,
    precompute_frozen_embeddings,
)


# ---------------------------------------------------------------------------
# Shard Metadata (`vs_greedy` vs `mirror`) & Bayes Ceiling Diagnostics
# ---------------------------------------------------------------------------


def _load_game_modes_for_shards(shard_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Return `(game_id_all [N], is_mirror_all [N] int8: 1=mirror, 0=vs_greedy, -1=unknown)`.

    Skips degenerate all-terminal shards identically to `train_vrank.precompute_frozen_embeddings`.
    """
    gid_parts: list[np.ndarray] = []
    mode_parts: list[np.ndarray] = []
    for sp in shard_paths:
        with np.load(sp) as npz:
            is_term_flat = npz["is_terminal"].reshape(-1).astype(bool)
            if not np.any(~is_term_flat):
                continue
            gids = npz["game_id"].astype(np.int32)
        gid_parts.append(gids)
        meta_path = sp.with_suffix(".meta.json")
        modes = np.full(gids.shape, -1, dtype=np.int8)
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            g_start = int(meta.get("game_range", [0, 0])[0])
            cur = g_start
            for sb in meta.get("sub_batches", []):
                n_g = int(sb.get("n_games", 0))
                m_str = str(sb.get("mode", ""))
                code = 1 if m_str == "mirror" else (0 if m_str == "vs_greedy" else -1)
                if code >= 0 and n_g > 0:
                    mask = (gids >= cur) & (gids < cur + n_g)
                    modes[mask] = code
                cur += n_g
        mode_parts.append(modes)
    if not gid_parts:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int8)
    return np.concatenate(gid_parts, axis=0), np.concatenate(mode_parts, axis=0)


def _safe_pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sx = float(np.std(xa))
    sy = float(np.std(ya))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    r = float(np.mean((xa - np.mean(xa)) * (ya - np.mean(ya))) / (sx * sy))
    return float(max(-1.0, min(1.0, r))) if math.isfinite(r) else 0.0


def _sheppard_bayes_acc(rho: float) -> float:
    """Bayes-optimal sign accuracy `P(sign(X) == sign(X + E))` for Gaussian SNR reliability `rho`."""
    r = max(0.0, min(1.0, float(rho)))
    return float(0.5 + math.asin(math.sqrt(r)) / math.pi)


def compute_regime_and_bayes_diagnostics(
    cache: dict[str, np.ndarray],
    mode_codes: np.ndarray,
) -> dict[str, Any]:
    """Compute exact `vs_greedy` vs `mirror` stats + `K=2 vs K=2` split-half & ANOVA Bayes ceiling."""
    ls = cache["leaf_sign"].astype(np.float32)  # [N, 2]
    it = cache["is_terminal"].astype(bool)       # [N, 2]
    zl = cache["z_leaf"].astype(np.float32)      # [N, 2]
    zm = cache["z_mgn"].astype(np.float32)       # [N, 2]
    vw0 = cache["vw_0"].astype(np.float32)       # [N, 2]
    vm0 = cache["vm_0"].astype(np.float32)       # [N, 2]
    deal_sd = cache["deal_seed"]
    dec_id = cache["decision_id"]
    snap_h = cache["snap_horizon"]
    w_idx = cache["world_idx"]

    dz_leaf = ls[:, 0] * zl[:, 0] - ls[:, 1] * zl[:, 1]
    dz_mgn_vp = ls[:, 0] * zm[:, 0] - ls[:, 1] * zm[:, 1]
    dz_mgn_tanh = ls[:, 0] * np.tanh(zm[:, 0] / 20.0) - ls[:, 1] * np.tanh(zm[:, 1] / 20.0)

    v_leaf0 = (1.0 - LEAF_MGN_W) * np.clip(vw0, -1.0, 1.0) + LEAF_MGN_W * np.tanh(vm0 / 20.0)
    dv0 = (
        np.where(it[:, 0], ls[:, 0] * zl[:, 0], ls[:, 0] * v_leaf0[:, 0])
        - np.where(it[:, 1], ls[:, 1] * zl[:, 1], ls[:, 1] * v_leaf0[:, 1])
    )

    def _analyze_subset(sub_mask: np.ndarray) -> dict[str, Any]:
        idx = np.flatnonzero(sub_mask)
        if len(idx) == 0:
            return {"n_pairs": 0}
        dz_s = dz_leaf[idx]
        dm_vp_s = dz_mgn_vp[idx]
        dm_t_s = dz_mgn_tanh[idx]
        dv0_s = dv0[idx]

        # Group by `(deal_seed, decision_id, snap_horizon)`
        groups: dict[tuple[int, int, int], list[tuple[int, float, float, float]]] = {}
        for pos, wi, dz_i, dm_i, dv_i in zip(idx, w_idx[idx], dz_s, dm_t_s, dv0_s):
            key = (int(deal_sd[pos]), int(dec_id[pos]), int(snap_h[pos]))
            groups.setdefault(key, []).append((int(wi), float(dz_i), float(dm_i), float(dv_i)))

        # Base M4 3B metrics on subset
        dec_m = np.abs(dz_s) >= 0.25
        base_pair_acc = float(np.mean((dv0_s[dec_m] > 0) == (dz_s[dec_m] > 0))) if np.any(dec_m) else 0.5
        root_hits = []
        regrets = []
        for vals in groups.values():
            mdz = float(np.mean([x[1] for x in vals]))
            mdv = float(np.mean([x[3] for x in vals]))
            if abs(mdz) >= 0.05:
                root_hits.append(1.0 if (mdv >= 0.0) == (mdz >= 0.0) else 0.0)
            regrets.append(0.0 if (mdv >= 0.0) == (mdz >= 0.0) else abs(mdz))

        # Exact K=2 vs K=2 split-half agreement across all 3 balanced partitions of 4-world groups
        # + ANOVA within/between variance reliability for BOTH `dz_leaf` and continuous `dz_mgn`!
        partitions = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
        k4_groups = 0
        sh_both_leaf: list[float] = []
        sh_one_leaf: list[float] = []
        sh_base_cross_leaf: list[float] = []
        sh_both_mgn: list[float] = []
        sh_one_mgn: list[float] = []
        sh_l1_vals: list[float] = []
        sh_l2_vals: list[float] = []
        sh_m1_vals: list[float] = []
        sh_m2_vals: list[float] = []
        within_vars_leaf: list[float] = []
        means_leaf: list[float] = []
        within_vars_mgn: list[float] = []
        means_mgn: list[float] = []

        for vals in groups.values():
            if len(vals) == 4:
                by_w = {v[0]: (v[1], v[2], v[3]) for v in vals}
                if len(by_w) == 4 and set(by_w.keys()) == {0, 1, 2, 3}:
                    k4_groups += 1
                    arr_l = np.array([by_w[w][0] for w in range(4)], dtype=np.float64)
                    arr_m = np.array([by_w[w][1] for w in range(4)], dtype=np.float64)
                    arr_v = np.array([by_w[w][2] for w in range(4)], dtype=np.float64)
                    within_vars_leaf.append(float(np.var(arr_l, ddof=1)))
                    means_leaf.append(float(np.mean(arr_l)))
                    within_vars_mgn.append(float(np.var(arr_m, ddof=1)))
                    means_mgn.append(float(np.mean(arr_m)))
                    def _sign_agree(x1: float, x2: float) -> float:
                        if x1 == 0.0:
                            return 0.5
                        return 1.0 if (x1 > 0.0) == (x2 > 0.0) else 0.0

                    for h1, h2 in partitions:
                        l1 = 0.5 * (arr_l[h1[0]] + arr_l[h1[1]])
                        l2 = 0.5 * (arr_l[h2[0]] + arr_l[h2[1]])
                        v1 = 0.5 * (arr_v[h1[0]] + arr_v[h1[1]])
                        sh_l1_vals.append(float(l1))
                        sh_l2_vals.append(float(l2))
                        if abs(l2) >= 0.05:
                            agree_l = _sign_agree(float(l1), float(l2))
                            sh_one_leaf.append(agree_l)
                            sh_base_cross_leaf.append(_sign_agree(float(v1), float(l2)))
                            if abs(l1) >= 0.05:
                                sh_both_leaf.append(agree_l)
                        m1 = 0.5 * (arr_m[h1[0]] + arr_m[h1[1]])
                        m2 = 0.5 * (arr_m[h2[0]] + arr_m[h2[1]])
                        sh_m1_vals.append(float(m1))
                        sh_m2_vals.append(float(m2))
                        if abs(m2) >= 0.05:
                            agree_m = _sign_agree(float(m1), float(m2))
                            sh_one_mgn.append(agree_m)
                            if abs(m1) >= 0.05:
                                sh_both_mgn.append(agree_m)

        def _anova_summary(w_vars: list[float], g_means: list[float]) -> dict[str, float]:
            if len(g_means) < 10:
                return {
                    "rho_k1": 0.0,
                    "rho_k2": 0.0,
                    "rho_k4": 0.0,
                    "rho_k8": 0.0,
                    "rho_k16": 0.0,
                    "sheppard_bayes_acc_k1": 0.5,
                    "sheppard_bayes_acc_k4": 0.5,
                    "sheppard_bayes_acc_k16": 0.5,
                }
            # Symmetrize over arbitrary move ordering `(A, B) <-> (B, A)` (`E[eps * mu] == 0`):
            # uncentered `E[g_mean^2] = mu_0^2 + Var(g_mean)` preserves slot-0 search-winner energy!
            s_w = float(np.mean(w_vars))
            s_tot_m = float(np.mean(np.square(g_means)))
            s_b = max(0.0, s_tot_m - s_w / 4.0)
            def _rho(k: int) -> float:
                den = s_b + s_w / float(k)
                return float(s_b / den) if den > 1e-12 else 0.0
            r1, r2, r4, r8, r16 = _rho(1), _rho(2), _rho(4), _rho(8), _rho(16)
            return {
                "var_between_signal": round(s_b, 5),
                "var_within_world": round(s_w, 5),
                "rho_k1": round(r1, 4),
                "rho_k2": round(r2, 4),
                "rho_k4": round(r4, 4),
                "rho_k8": round(r8, 4),
                "rho_k16": round(r16, 4),
                "sheppard_bayes_acc_k1": round(_sheppard_bayes_acc(r1), 4),
                "sheppard_bayes_acc_k2": round(_sheppard_bayes_acc(r2), 4),
                "sheppard_bayes_acc_k4": round(_sheppard_bayes_acc(r4), 4),
                "sheppard_bayes_acc_k8": round(_sheppard_bayes_acc(r8), 4),
                "sheppard_bayes_acc_k16": round(_sheppard_bayes_acc(r16), 4),
            }

        # Symmetrize `(x1, x2)` with `(-x1, -x2)` to eliminate `cand_a` slot-0 mean bias (`mu_0 > 0`)!
        sh_r2_leaf = max(
            0.0,
            _safe_pearson(sh_l1_vals + [-x for x in sh_l1_vals], sh_l2_vals + [-x for x in sh_l2_vals]),
        )
        sh_r2_mgn = max(
            0.0,
            _safe_pearson(sh_m1_vals + [-x for x in sh_m1_vals], sh_m2_vals + [-x for x in sh_m2_vals]),
        )
        sb_r4_leaf = (2.0 * sh_r2_leaf / (1.0 + sh_r2_leaf)) if sh_r2_leaf > 0.0 else 0.0
        sb_r4_mgn = (2.0 * sh_r2_mgn / (1.0 + sh_r2_mgn)) if sh_r2_mgn > 0.0 else 0.0

        return {
            "n_pairs": int(len(idx)),
            "n_decisions": int(len(groups)),
            "n_scored_decisions": int(len(root_hits)),
            "n_k4_complete_decisions": int(k4_groups),
            "decisive_pair_frac": round(float(np.mean(dec_m)), 4),
            "mgn_ge2vp_frac": round(float(np.mean(np.abs(dm_vp_s) >= 2.0)), 4),
            "mean_dz_leaf_slot0_bias": round(float(np.mean(dz_s)), 4),
            "mean_abs_dz_leaf": round(float(np.mean(np.abs(dz_s))), 4),
            "mean_abs_dz_mgn_vp": round(float(np.mean(np.abs(dm_vp_s))), 3),
            "base_pair_acc": round(base_pair_acc, 4),
            "base_root_acc": round(float(np.mean(root_hits)) if root_hits else 0.5, 4),
            "base_top1_regret": round(float(np.mean(regrets)) if regrets else 0.0, 5),
            "split_half_k2_vs_k2": {
                "leaf_agree_both_ge005": round(float(np.mean(sh_both_leaf)) if sh_both_leaf else 0.5, 4),
                "leaf_agree_one_ge005": round(float(np.mean(sh_one_leaf)) if sh_one_leaf else 0.5, 4),
                "base_cross_world_on_l2_ge005": round(float(np.mean(sh_base_cross_leaf)) if sh_base_cross_leaf else 0.5, 4),
                "leaf_n_both": int(len(sh_both_leaf)),
                "leaf_n_one": int(len(sh_one_leaf)),
                "leaf_corr_k2_k2": round(sh_r2_leaf, 4),
                "leaf_spearman_brown_bayes_k4": round(_sheppard_bayes_acc(sb_r4_leaf), 4),
                "mgn_agree_both_ge005": round(float(np.mean(sh_both_mgn)) if sh_both_mgn else 0.5, 4),
                "mgn_agree_one_ge005": round(float(np.mean(sh_one_mgn)) if sh_one_mgn else 0.5, 4),
                "mgn_n_both": int(len(sh_both_mgn)),
                "mgn_corr_k2_k2": round(sh_r2_mgn, 4),
                "mgn_spearman_brown_bayes_k4": round(_sheppard_bayes_acc(sb_r4_mgn), 4),
            },
            "anova_dz_leaf": _anova_summary(within_vars_leaf, means_leaf),
            "anova_dz_mgn_tanh": _anova_summary(within_vars_mgn, means_mgn),
        }

    all_m = np.ones(len(dz_leaf), dtype=bool)
    vg_m = mode_codes == 0
    mir_m = mode_codes == 1
    _tr80, va20 = _split_by_deal_seed(deal_sd, val_frac=0.20, split_seed=2026)
    va20_m = np.zeros(len(dz_leaf), dtype=bool)
    va20_m[va20] = True
    out: dict[str, Any] = {
        "all": _analyze_subset(all_m),
        "all_t8": _analyze_subset(snap_h == 8),
        "all_leaf": _analyze_subset(snap_h != 8),
        "unseen_deal_val_80_20": _analyze_subset(va20_m),
        "vs_greedy": _analyze_subset(vg_m),
        "mirror": _analyze_subset(mir_m),
        "mirror_t8": _analyze_subset(mir_m & (snap_h == 8)),
        "mirror_leaf": _analyze_subset(mir_m & (snap_h != 8)),
    }
    if np.any(vg_m) and np.any(mir_m):
        out["vs_greedy_pair_share"] = round(float(np.mean(vg_m)), 4)
        out["mirror_pair_share"] = round(float(np.mean(mir_m)), 4)
    return out


# ---------------------------------------------------------------------------
# T2-1 Strictly Antisymmetric Pairwise Comparator (`C(A, B) == -C(B, A)`)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class AntisymmetricPairwiseComparator(nn.Module):
    """T2-1 Compact (`~135K–230K` param) Zero-Init Antisymmetric Pairwise Comparator.

    Computes `C(A, B) = 0.5 * (f(A, B) - f(B, A))` so `C(A, B) == -C(B, A)` identically!
    Handles mixed `leaf_sign ∈ {+1, -1}` and mixed `is_terminal` safely:
      - Non-terminal side `s`: encodes `v_state_s` (+ optional compact `inputs`/`priv_extra` skip)
        alongside root-aligned base `(v_root_0_s, mgn_root_0_s, leaf_sign_s, is_term=0)`.
      - Terminal side `s`: masks `v_state_s`/`inputs`/`priv_extra` to `0.0` and passes exact
        known terminal `(z_leaf_root_s, z_mgn_root_s, is_term=1)` — 100% matching test-time
        `MacroSearch` information (zero label leakage on non-terminal leaves!).
    """

    def __init__(
        self,
        *,
        trunk_dim: int,
        state_in_dim: int = 0,
        priv_in_dim: int = 0,
        inp_proj_dim: int = 0,
        priv_proj_dim: int = 0,
        side_dim: int = 96,
        hidden: int = 256,
        dropout: float = 0.25,
        max_delta: float = 0.45,
    ) -> None:
        super().__init__()
        self.trunk_dim = int(trunk_dim)
        self.use_inp_skip = bool(state_in_dim > 0 and inp_proj_dim > 0)
        self.use_priv_skip = bool(priv_in_dim > 0 and priv_proj_dim > 0)
        self.side_dim = int(side_dim)
        self.max_delta = float(max_delta)

        self.inp_proj = nn.Linear(state_in_dim, inp_proj_dim) if self.use_inp_skip else None
        self.priv_proj = nn.Linear(priv_in_dim, priv_proj_dim) if self.use_priv_skip else None

        # Per-side scalar features: [v_root, mgn_root, leaf_sign, is_term, w0_root, vpl_root] (6 dims)
        side_in = self.trunk_dim + 6 + (inp_proj_dim if self.use_inp_skip else 0) + (
            priv_proj_dim if self.use_priv_skip else 0
        )
        self.side_enc = nn.Sequential(
            nn.Linear(side_in, self.side_dim),
            _RMSNorm(self.side_dim),
            nn.SiLU(),
        )

        # Pairwise features: [h_a - h_b, h_a + h_b, h_a * h_b, v_diff, m_diff]
        pair_in = 3 * self.side_dim + 2
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hidden),
            _RMSNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            _RMSNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.out_head = nn.Linear(hidden // 2, 2)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def _encode_side(
        self,
        v_state: torch.Tensor,
        v_root: torch.Tensor,
        mgn_root: torch.Tensor,
        leaf_sign: torch.Tensor,
        is_term: torch.Tensor,
        w0_root: torch.Tensor,
        vpl_root: torch.Tensor,
        inputs: torch.Tensor | None = None,
        priv_extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nt_f = (~is_term).to(v_state.dtype).unsqueeze(-1)
        parts: list[torch.Tensor] = [
            v_state * nt_f,
            torch.stack(
                [
                    v_root,
                    mgn_root,
                    leaf_sign,
                    is_term.to(v_state.dtype),
                    w0_root * nt_f.squeeze(-1),
                    vpl_root * nt_f.squeeze(-1),
                ],
                dim=-1,
            ),
        ]
        if self.use_inp_skip and self.inp_proj is not None:
            assert inputs is not None
            parts.append(self.inp_proj(inputs * nt_f))
        if self.use_priv_skip and self.priv_proj is not None:
            assert priv_extra is not None
            parts.append(self.priv_proj(priv_extra * nt_f))
        return self.side_enc(torch.cat(parts, dim=-1))

    def forward(
        self,
        st_2: torch.Tensor,        # [B, 2, D]
        w0_2: torch.Tensor,        # [B, 2]
        m0_2: torch.Tensor,        # [B, 2]
        vpl_2: torch.Tensor,       # [B, 2]
        ls_2: torch.Tensor,        # [B, 2]
        it_2: torch.Tensor,        # [B, 2] bool
        zl_2: torch.Tensor,        # [B, 2] (used ONLY where it_2 == True!)
        zm_2: torch.Tensor,        # [B, 2] (used ONLY where it_2 == True!)
        inp_2: torch.Tensor | None = None,
        pex_2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_leaf_0 = _v_leaf_from_heads(w0_2, m0_2, soft=False)
        mgn_0 = torch.tanh(m0_2 / 20.0)
        mgn_term = torch.tanh(zm_2 / 20.0)

        v_root_a = torch.where(it_2[:, 0], ls_2[:, 0] * zl_2[:, 0], ls_2[:, 0] * v_leaf_0[:, 0])
        v_root_b = torch.where(it_2[:, 1], ls_2[:, 1] * zl_2[:, 1], ls_2[:, 1] * v_leaf_0[:, 1])
        m_root_a = torch.where(it_2[:, 0], ls_2[:, 0] * mgn_term[:, 0], ls_2[:, 0] * mgn_0[:, 0])
        m_root_b = torch.where(it_2[:, 1], ls_2[:, 1] * mgn_term[:, 1], ls_2[:, 1] * mgn_0[:, 1])

        h_a = self._encode_side(
            st_2[:, 0], v_root_a, m_root_a, ls_2[:, 0], it_2[:, 0],
            ls_2[:, 0] * w0_2[:, 0], ls_2[:, 0] * vpl_2[:, 0],
            inputs=(inp_2[:, 0] if inp_2 is not None else None),
            priv_extra=(pex_2[:, 0] if pex_2 is not None else None),
        )
        h_b = self._encode_side(
            st_2[:, 1], v_root_b, m_root_b, ls_2[:, 1], it_2[:, 1],
            ls_2[:, 1] * w0_2[:, 1], ls_2[:, 1] * vpl_2[:, 1],
            inputs=(inp_2[:, 1] if inp_2 is not None else None),
            priv_extra=(pex_2[:, 1] if pex_2 is not None else None),
        )

        v_diff = (v_root_a - v_root_b).unsqueeze(-1)
        m_diff = (m_root_a - m_root_b).unsqueeze(-1)
        h_sum = h_a + h_b
        h_prod = h_a * h_b

        raw_ab = self.out_head(self.pair_mlp(torch.cat([h_a - h_b, h_sum, h_prod, v_diff, m_diff], dim=-1)))
        raw_ba = self.out_head(self.pair_mlp(torch.cat([h_b - h_a, h_sum, h_prod, -v_diff, -m_diff], dim=-1)))
        anti = 0.5 * (raw_ab - raw_ba)
        any_nt = (~(it_2[:, 0] & it_2[:, 1])).to(anti.dtype)
        delta_v = self.max_delta * torch.tanh(anti[:, 0]) * any_nt
        delta_m = self.max_delta * torch.tanh(anti[:, 1]) * any_nt
        return v_diff.squeeze(-1) + delta_v, m_diff.squeeze(-1) + delta_m, torch.stack([delta_v, delta_m], dim=-1)


# ---------------------------------------------------------------------------
# Strict 5-Fold Deal-Level CV Evaluation & Paired Significance Tests
# ---------------------------------------------------------------------------


def _make_deal_folds(deal_seeds: np.ndarray, n_folds: int = 5, seed: int = 2026) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = np.unique(deal_seeds)
    eff_folds = max(2, min(int(n_folds), len(uniq)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    buckets = np.array_split(perm, eff_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(eff_folds):
        val_set = set(buckets[k].tolist())
        is_val = np.array([int(d) in val_set for d in deal_seeds], dtype=bool)
        folds.append((np.flatnonzero(~is_val), np.flatnonzero(is_val)))
    return folds


def _mcnemar_two_sided_p(base_ok: np.ndarray, cand_ok: np.ndarray) -> tuple[int, int, float]:
    """Exact asymptotic continuity-corrected two-sided McNemar p-value on paired binary outcomes."""
    b_only = int(np.sum(base_ok & (~cand_ok)))
    c_only = int(np.sum((~base_ok) & cand_ok))
    n = b_only + c_only
    if n == 0:
        return c_only, b_only, 1.0
    z = max(0.0, abs(c_only - b_only) - 1.0) / math.sqrt(float(n))
    p = math.erfc(z / math.sqrt(2.0))
    return c_only, b_only, float(p)


def _score_oof_dv(
    dv: np.ndarray,
    cache: dict[str, np.ndarray],
    *,
    mask: np.ndarray | None = None,
    vw_oof: np.ndarray | None = None,
    base_dv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact pooled OOF `pair_acc`, `root_acc` (`0.45*t8 + 0.55*leaf`), `regret`, and McNemar p."""
    n = len(dv)
    m = np.ones(n, dtype=bool) if mask is None else mask
    ls = cache["leaf_sign"].astype(np.float32)
    it = cache["is_terminal"].astype(bool)
    zl = cache["z_leaf"].astype(np.float32)
    zw = cache["z_win"].astype(np.float32)
    deal_sd = cache["deal_seed"]
    dec_id = cache["decision_id"]
    snap_h = cache["snap_horizon"]
    dz = ls[:, 0] * zl[:, 0] - ls[:, 1] * zl[:, 1]

    def _subset(sub_m: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        if not np.any(sub_m):
            return {"n_pairs": 0, "n_scored_decisions": 0, "pair_acc": 0.5, "root_acc": 0.5, "top1_regret": 0.0}, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
        dv_s = dv[sub_m]
        dz_s = dz[sub_m]
        dec_m = np.abs(dz_s) >= 0.25
        pair_ok = (dv_s[dec_m] > 0) == (dz_s[dec_m] > 0)
        pair_acc = float(np.mean(pair_ok)) if len(pair_ok) > 0 else 0.5

        groups: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
        for d_s, did, sh, dv_i, dz_i in zip(deal_sd[sub_m], dec_id[sub_m], snap_h[sub_m], dv_s, dz_s):
            groups.setdefault((int(d_s), int(did), int(sh)), []).append((float(dv_i), float(dz_i)))
        root_ok_list: list[bool] = []
        regrets: list[float] = []
        for k in sorted(groups.keys()):
            vals = groups[k]
            mdv = float(np.mean([x[0] for x in vals]))
            mdz = float(np.mean([x[1] for x in vals]))
            ok = (mdv >= 0.0) == (mdz >= 0.0)
            if abs(mdz) >= 0.05:
                root_ok_list.append(ok)
            regrets.append(0.0 if ok else abs(mdz))
        root_ok = np.array(root_ok_list, dtype=bool)
        return (
            {
                "n_pairs": int(np.sum(sub_m)),
                "n_decisive_pairs": int(len(pair_ok)),
                "n_decisions": int(len(groups)),
                "n_scored_decisions": int(len(root_ok)),
                "pair_acc": round(pair_acc, 4),
                "root_acc": round(float(np.mean(root_ok)) if len(root_ok) > 0 else 0.5, 4),
                "top1_regret": round(float(np.mean(regrets)) if regrets else 0.0, 5),
            },
            pair_ok,
            root_ok,
        )

    r_t8, p_ok_t8, r_ok_t8 = _subset(m & (snap_h == 8))
    r_lf, p_ok_lf, r_ok_lf = _subset(m & (snap_h != 8))
    if r_t8["n_pairs"] > 0 and r_lf["n_pairs"] > 0:
        comb_pair_acc = 0.45 * r_t8["pair_acc"] + 0.55 * r_lf["pair_acc"]
        comb_root_acc = 0.45 * r_t8["root_acc"] + 0.55 * r_lf["root_acc"]
        comb_regret = 0.45 * r_t8["top1_regret"] + 0.55 * r_lf["top1_regret"]
    elif r_lf["n_pairs"] > 0:
        comb_pair_acc, comb_root_acc, comb_regret = r_lf["pair_acc"], r_lf["root_acc"], r_lf["top1_regret"]
    else:
        comb_pair_acc, comb_root_acc, comb_regret = r_t8["pair_acc"], r_t8["root_acc"], r_t8["top1_regret"]

    out: dict[str, Any] = {
        "pair_acc_combined": round(float(comb_pair_acc), 4),
        "root_acc_combined": round(float(comb_root_acc), 4),
        "top1_regret_combined": round(float(comb_regret), 5),
        "t8": r_t8,
        "leaf": r_lf,
    }

    if vw_oof is not None:
        nt = (~it) & m[:, None]
        if np.any(nt):
            vw_nt = vw_oof[nt]
            zw_nt = zw[nt]
            probs = 0.5 * (np.clip(vw_nt, -1.0, 1.0) + 1.0)
            labels01 = 0.5 * (zw_nt + 1.0)
            out["sat_p_ge_08"] = round(float(np.mean(np.abs(vw_nt) >= SAT_THRESH)), 4)
            out["ece"] = round(_compute_ece(probs, labels01), 4)
            out["brier"] = round(float(np.mean((probs - labels01) ** 2)), 5)
        else:
            out["sat_p_ge_08"] = 0.0
            out["ece"] = 0.0
            out["brier"] = 0.0

    if base_dv is not None:
        _, bp_t8, br_t8 = _subset_with_dv(base_dv, dz, deal_sd, dec_id, snap_h, m & (snap_h == 8))
        _, bp_lf, br_lf = _subset_with_dv(base_dv, dz, deal_sd, dec_id, snap_h, m & (snap_h != 8))
        p_wins, p_losses, p_pval = _mcnemar_two_sided_p(
            np.concatenate([bp_t8, bp_lf]), np.concatenate([p_ok_t8, p_ok_lf])
        )
        r_wins, r_losses, r_pval = _mcnemar_two_sided_p(
            np.concatenate([br_t8, br_lf]), np.concatenate([r_ok_t8, r_ok_lf])
        )
        out["mcnemar_pair"] = {"cand_only": p_wins, "base_only": p_losses, "p_two_sided": round(p_pval, 5)}
        out["mcnemar_root"] = {"cand_only": r_wins, "base_only": r_losses, "p_two_sided": round(r_pval, 5)}
    return out


def _subset_with_dv(
    dv: np.ndarray,
    dz: np.ndarray,
    deal_sd: np.ndarray,
    dec_id: np.ndarray,
    snap_h: np.ndarray,
    sub_m: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    if not np.any(sub_m):
        return 0, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    dv_s = dv[sub_m]
    dz_s = dz[sub_m]
    dec_m = np.abs(dz_s) >= 0.25
    pair_ok = (dv_s[dec_m] > 0) == (dz_s[dec_m] > 0)
    groups: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    for d_s, did, sh, dv_i, dz_i in zip(deal_sd[sub_m], dec_id[sub_m], snap_h[sub_m], dv_s, dz_s):
        groups.setdefault((int(d_s), int(did), int(sh)), []).append((float(dv_i), float(dz_i)))
    root_ok = np.array(
        [
            (float(np.mean([x[0] for x in groups[k]])) >= 0.0)
            == (float(np.mean([x[1] for x in groups[k]])) >= 0.0)
            for k in sorted(groups.keys())
            if abs(float(np.mean([x[1] for x in groups[k]]))) >= 0.05
        ],
        dtype=bool,
    )
    return int(len(pair_ok)), pair_ok, root_ok


# ---------------------------------------------------------------------------
# Fixed-Epoch 5-Fold CV Trainers (ZERO Val-Max Selection!)
# ---------------------------------------------------------------------------


def run_cv_pointwise(
    name: str,
    base_cfg: dict[str, Any],
    spec: ArmSpec,
    cache: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    cont_mgn_weight: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Train compact pointwise refiner strictly for fixed `spec.epochs` across all 5 deal folds."""
    n = len(cache["deal_seed"])
    oof_dv = np.zeros((n,), dtype=np.float32)
    oof_dm = np.zeros((n,), dtype=np.float32)
    oof_vw = np.zeros((n, 2), dtype=np.float32)
    n_params = 0
    t0 = time.perf_counter()

    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        torch.manual_seed(seed + f_idx * 17)
        rng = np.random.default_rng(seed + f_idx * 17)
        refiner = _build_refiner_from_base_cfg(base_cfg, spec, is_obs=False).to(device)
        if f_idx == 0:
            n_params = sum(p.numel() for p in refiner.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(refiner.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.epochs))
        use_inp = bool(getattr(refiner, "use_inp_skip", False))
        use_priv = bool(getattr(refiner, "use_priv_skip", False))

        for _ep in range(spec.epochs):
            refiner.train()
            perm = rng.permutation(tr_idx)
            for i0 in range(0, len(perm), spec.batch_size):
                sl = perm[i0 : i0 + spec.batch_size]
                b = len(sl)
                if b < 8:
                    continue
                swap = rng.random(b) < 0.5
                order = np.where(swap[:, None], np.array([[1, 0]]), np.array([[0, 1]]))
                rows = np.arange(b)[:, None]

                def _g(arr: np.ndarray) -> np.ndarray:
                    return arr[sl][rows, order]

                st_t = torch.from_numpy(_g(cache["v_state"])).to(device, dtype=torch.float32).reshape(b * 2, -1)
                w0_t = torch.from_numpy(_g(cache["vw_0"])).to(device, dtype=torch.float32).reshape(b * 2)
                m0_t = torch.from_numpy(_g(cache["vm_0"])).to(device, dtype=torch.float32).reshape(b * 2)
                vpl_t = torch.from_numpy(_g(cache["vp_lead_tanh"])).to(device, dtype=torch.float32).reshape(b * 2)
                inp_t = (
                    torch.from_numpy(_g(cache["inputs"])).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if use_inp
                    else None
                )
                pex_t = (
                    torch.from_numpy(_g(cache["priv_extra"])).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if use_priv
                    else None
                )

                ls_t = torch.from_numpy(_g(cache["leaf_sign"])).to(device, dtype=torch.float32)
                it_t = torch.from_numpy(_g(cache["is_terminal"])).to(device, dtype=torch.bool)
                zl_t = torch.from_numpy(_g(cache["z_leaf"])).to(device, dtype=torch.float32)
                zw_t = torch.from_numpy(_g(cache["z_win"])).to(device, dtype=torch.float32)
                zm_t = torch.from_numpy(_g(cache["z_mgn"])).to(device, dtype=torch.float32)
                aux_t = torch.from_numpy(_g(cache["aux_targets"])).to(device, dtype=torch.float32)
                sh_t = torch.from_numpy(cache["snap_horizon"][sl]).to(device)
                h_w = torch.where(sh_t == 8, 0.45, 0.55).float()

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

                per_leaf = F.huber_loss(dv_hat, dz_root, reduction="none", delta=spec.huber_delta)
                l_leaf = (h_w * per_leaf).sum() / h_w.sum().clamp_min(1e-6)

                if cont_mgn_weight > 0.0:
                    m_pred = torch.tanh(vm_2 / 20.0)
                    m_targ = torch.tanh(zm_t / 20.0)
                    m_root_a = torch.where(it_t[:, 0], ls_t[:, 0] * m_targ[:, 0], ls_t[:, 0] * m_pred[:, 0])
                    m_root_b = torch.where(it_t[:, 1], ls_t[:, 1] * m_targ[:, 1], ls_t[:, 1] * m_pred[:, 1])
                    dm_hat = m_root_a - m_root_b
                    dm_root = ls_t[:, 0] * m_targ[:, 0] - ls_t[:, 1] * m_targ[:, 1]
                    per_mgn = F.huber_loss(dm_hat, dm_root, reduction="none", delta=spec.huber_delta)
                    l_mgn = (h_w * per_mgn).sum() / h_w.sum().clamp_min(1e-6)
                    l_pair = (1.0 - cont_mgn_weight) * l_leaf + cont_mgn_weight * l_mgn
                else:
                    l_pair = l_leaf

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
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
                opt.step()
            sched.step()

        # STRICTLY evaluate FINAL fixed epoch (zero epoch-max selection bias!)
        refiner.eval()
        with torch.no_grad():
            for i0 in range(0, len(va_idx), 1024):
                sl = va_idx[i0 : i0 + 1024]
                b = len(sl)
                st_t = torch.from_numpy(cache["v_state"][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                w0_t = torch.from_numpy(cache["vw_0"][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                m0_t = torch.from_numpy(cache["vm_0"][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                vpl_t = torch.from_numpy(cache["vp_lead_tanh"][sl]).to(device, dtype=torch.float32).reshape(b * 2)
                inp_t = (
                    torch.from_numpy(cache["inputs"][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if use_inp
                    else None
                )
                pex_t = (
                    torch.from_numpy(cache["priv_extra"][sl]).to(device, dtype=torch.float32).reshape(b * 2, -1)
                    if use_priv
                    else None
                )
                vw_p, vm_p, _ = refiner(st_t, w0_t, m0_t, vpl_t, inputs=inp_t, priv_extra=pex_t)
                vw_2 = vw_p.cpu().numpy().reshape(b, 2)
                vm_2 = vm_p.cpu().numpy().reshape(b, 2)
                vm_t2 = np.tanh(vm_2 / 20.0)
                vl_2 = (1.0 - LEAF_MGN_W) * np.clip(vw_2, -1.0, 1.0) + LEAF_MGN_W * vm_t2
                ls_s = cache["leaf_sign"][sl].astype(np.float32)
                it_s = cache["is_terminal"][sl].astype(bool)
                zl_s = cache["z_leaf"][sl].astype(np.float32)
                zm_t = np.tanh(cache["z_mgn"][sl].astype(np.float32) / 20.0)
                oof_vw[sl] = vw_2
                oof_dv[sl] = (
                    np.where(it_s[:, 0], ls_s[:, 0] * zl_s[:, 0], ls_s[:, 0] * vl_2[:, 0])
                    - np.where(it_s[:, 1], ls_s[:, 1] * zl_s[:, 1], ls_s[:, 1] * vl_2[:, 1])
                )
                oof_dm[sl] = (
                    np.where(it_s[:, 0], ls_s[:, 0] * zm_t[:, 0], ls_s[:, 0] * vm_t2[:, 0])
                    - np.where(it_s[:, 1], ls_s[:, 1] * zm_t[:, 1], ls_s[:, 1] * vm_t2[:, 1])
                )
    return oof_dv, oof_dm, oof_vw, int(n_params), round(time.perf_counter() - t0, 2)


def run_cv_pairwise_comparator(
    name: str,
    cache: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    inp_proj_dim: int = 0,
    priv_proj_dim: int = 0,
    side_dim: int = 96,
    hidden: int = 256,
    dropout: float = 0.25,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Train T2-1 strictly antisymmetric pairwise comparator across 5 deal folds (fixed epoch)."""
    n = len(cache["deal_seed"])
    oof_dv = np.zeros((n,), dtype=np.float32)
    oof_dm = np.zeros((n,), dtype=np.float32)
    trunk_dim = int(cache["v_state"].shape[2])
    state_in_dim = int(cache["inputs"].shape[2])
    priv_in_dim = int(cache["priv_extra"].shape[2])
    n_params = 0
    max_antisym_err = 0.0
    t0 = time.perf_counter()

    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        torch.manual_seed(seed + f_idx * 29)
        rng = np.random.default_rng(seed + f_idx * 29)
        comp = AntisymmetricPairwiseComparator(
            trunk_dim=trunk_dim,
            state_in_dim=state_in_dim,
            priv_in_dim=priv_in_dim,
            inp_proj_dim=inp_proj_dim,
            priv_proj_dim=priv_proj_dim,
            side_dim=side_dim,
            hidden=hidden,
            dropout=dropout,
            max_delta=0.45,
        ).to(device)
        if f_idx == 0:
            n_params = sum(p.numel() for p in comp.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(comp.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        for _ep in range(epochs):
            comp.train()
            perm = rng.permutation(tr_idx)
            for i0 in range(0, len(perm), batch_size):
                sl = perm[i0 : i0 + batch_size]
                b = len(sl)
                if b < 8:
                    continue
                swap = rng.random(b) < 0.5
                order = np.where(swap[:, None], np.array([[1, 0]]), np.array([[0, 1]]))
                rows = np.arange(b)[:, None]

                def _g(arr: np.ndarray) -> np.ndarray:
                    return arr[sl][rows, order]

                st_2 = torch.from_numpy(_g(cache["v_state"])).to(device, dtype=torch.float32)
                w0_2 = torch.from_numpy(_g(cache["vw_0"])).to(device, dtype=torch.float32)
                m0_2 = torch.from_numpy(_g(cache["vm_0"])).to(device, dtype=torch.float32)
                vpl_2 = torch.from_numpy(_g(cache["vp_lead_tanh"])).to(device, dtype=torch.float32)
                ls_2 = torch.from_numpy(_g(cache["leaf_sign"])).to(device, dtype=torch.float32)
                it_2 = torch.from_numpy(_g(cache["is_terminal"])).to(device, dtype=torch.bool)
                zl_2 = torch.from_numpy(_g(cache["z_leaf"])).to(device, dtype=torch.float32)
                zm_2 = torch.from_numpy(_g(cache["z_mgn"])).to(device, dtype=torch.float32)
                inp_2 = (
                    torch.from_numpy(_g(cache["inputs"])).to(device, dtype=torch.float32)
                    if comp.use_inp_skip
                    else None
                )
                pex_2 = (
                    torch.from_numpy(_g(cache["priv_extra"])).to(device, dtype=torch.float32)
                    if comp.use_priv_skip
                    else None
                )
                sh_t = torch.from_numpy(cache["snap_horizon"][sl]).to(device)
                h_w = torch.where(sh_t == 8, 0.45, 0.55).float()

                dv_hat, dm_hat, delta_both = comp(
                    st_2, w0_2, m0_2, vpl_2, ls_2, it_2, zl_2, zm_2, inp_2=inp_2, pex_2=pex_2
                )
                dz_root = ls_2[:, 0] * zl_2[:, 0] - ls_2[:, 1] * zl_2[:, 1]
                dm_root = (
                    ls_2[:, 0] * torch.tanh(zm_2[:, 0] / 20.0)
                    - ls_2[:, 1] * torch.tanh(zm_2[:, 1] / 20.0)
                )

                l_leaf = (h_w * F.huber_loss(dv_hat, dz_root, reduction="none", delta=0.5)).sum() / h_w.sum().clamp_min(1e-6)
                l_mgn = (h_w * F.huber_loss(dm_hat, dm_root, reduction="none", delta=0.5)).sum() / h_w.sum().clamp_min(1e-6)
                l_reg = (delta_both ** 2).mean()
                loss = 0.5 * l_leaf + 0.5 * l_mgn + 0.15 * l_reg

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(comp.parameters(), 2.0)
                opt.step()
            sched.step()

        comp.eval()
        with torch.no_grad():
            for i0 in range(0, len(va_idx), 1024):
                sl = va_idx[i0 : i0 + 1024]
                st_2 = torch.from_numpy(cache["v_state"][sl]).to(device, dtype=torch.float32)
                w0_2 = torch.from_numpy(cache["vw_0"][sl]).to(device, dtype=torch.float32)
                m0_2 = torch.from_numpy(cache["vm_0"][sl]).to(device, dtype=torch.float32)
                vpl_2 = torch.from_numpy(cache["vp_lead_tanh"][sl]).to(device, dtype=torch.float32)
                ls_2 = torch.from_numpy(cache["leaf_sign"][sl]).to(device, dtype=torch.float32)
                it_2 = torch.from_numpy(cache["is_terminal"][sl]).to(device, dtype=torch.bool)
                zl_2 = torch.from_numpy(cache["z_leaf"][sl]).to(device, dtype=torch.float32)
                zm_2 = torch.from_numpy(cache["z_mgn"][sl]).to(device, dtype=torch.float32)
                inp_2 = (
                    torch.from_numpy(cache["inputs"][sl]).to(device, dtype=torch.float32)
                    if comp.use_inp_skip
                    else None
                )
                pex_2 = (
                    torch.from_numpy(cache["priv_extra"][sl]).to(device, dtype=torch.float32)
                    if comp.use_priv_skip
                    else None
                )
                dv_ab, dm_ab, _ = comp(st_2, w0_2, m0_2, vpl_2, ls_2, it_2, zl_2, zm_2, inp_2=inp_2, pex_2=pex_2)
                oof_dv[sl] = dv_ab.cpu().numpy()
                oof_dm[sl] = dm_ab.cpu().numpy()

                # Exact antisymmetry runtime check on first validation chunk of fold 0
                if f_idx == 0 and i0 == 0:
                    rev = torch.tensor([1, 0], device=device)
                    dv_ba, dm_ba, _ = comp(
                        st_2[:, rev], w0_2[:, rev], m0_2[:, rev], vpl_2[:, rev],
                        ls_2[:, rev], it_2[:, rev], zl_2[:, rev], zm_2[:, rev],
                        inp_2=(inp_2[:, rev] if inp_2 is not None else None),
                        pex_2=(pex_2[:, rev] if pex_2 is not None else None),
                    )
                    err = max(
                        float((dv_ab + dv_ba).abs().max().item()),
                        float((dm_ab + dm_ba).abs().max().item()),
                    )
                    max_antisym_err = max(max_antisym_err, err)
                    assert err <= 1e-5, f"Antisymmetry violation on {name}: max|C(A,B)+C(B,A)|={err}"

    return oof_dv, oof_dm, int(n_params), round(time.perf_counter() - t0, 2), float(max_antisym_err)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline C1 forensic diagnostic & 5-fold deal-CV micro-ablation.")
    ap.add_argument("--base-ckpt", type=str, required=True, help="Frozen base M4 3B (+ V_obs) checkpoint.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/content/opt_pipeline_runs/track3_vrank/shards"),
        help="Directory with existing C1 vrank_shard_*.npz files.",
    )
    ap.add_argument("--out-json", type=Path, required=True, help="Output JSON report path.")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12, help="Fixed epoch count per fold (zero val-max selection!).")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    shard_paths = sorted(args.data_dir.glob("vrank_shard_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No vrank_shard_*.npz files found in {args.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_cfg = copy.deepcopy(raw_base_ckpt["cfg"])
    model, kind, _ = load_any_model(args.base_ckpt, device, use_ema=True)
    if kind != "ppo":
        raise RuntimeError(f"Expected FastArkNovaPPONet checkpoint, got '{kind}'")

    t_all = time.perf_counter()
    cache = precompute_frozen_embeddings(model, shard_paths, device, use_bf16=args.bf16)
    t_pre = time.perf_counter() - t_all
    _gids, mode_codes = _load_game_modes_for_shards(shard_paths)
    assert len(mode_codes) == len(cache["deal_seed"])

    # 1. Regime (`vs_greedy` vs `mirror`) + K=2 vs K=2 Split-Half & ANOVA Bayes Ceiling
    regime_diag = compute_regime_and_bayes_diagnostics(cache, mode_codes)
    print(
        f"[C1 REGIME] all={regime_diag['all']['n_pairs']} (dec={100*regime_diag['all']['decisive_pair_frac']:.1f}%, "
        f"k2_agree={regime_diag['all']['split_half_k2_vs_k2']['leaf_agree_both_ge005']:.4f}, "
        f"k2_base={regime_diag['all']['split_half_k2_vs_k2']['base_cross_world_on_l2_ge005']:.4f}, "
        f"bayes_k4={regime_diag['all']['anova_dz_leaf']['sheppard_bayes_acc_k4']:.4f}, "
        f"bayes_k16={regime_diag['all']['anova_dz_leaf']['sheppard_bayes_acc_k16']:.4f}) | "
        f"vs_greedy={regime_diag['vs_greedy'].get('n_pairs', 0)} "
        f"(dec={100*regime_diag['vs_greedy'].get('decisive_pair_frac', 0.0):.1f}%) | "
        f"mirror={regime_diag['mirror'].get('n_pairs', 0)} "
        f"(dec={100*regime_diag['mirror'].get('decisive_pair_frac', 0.0):.1f}%)",
        flush=True,
    )

    # 2. Strict Fixed-Epoch 5-Fold Deal-Level CV
    folds = _make_deal_folds(cache["deal_seed"], n_folds=int(args.n_folds), seed=2026)
    n_total = len(cache["deal_seed"])
    fold_masks = []
    for _tr_i, va_i in folds:
        fm = np.zeros(n_total, dtype=bool)
        fm[va_i] = True
        fold_masks.append(fm)

    ls = cache["leaf_sign"].astype(np.float32)
    it = cache["is_terminal"].astype(bool)
    zl = cache["z_leaf"].astype(np.float32)
    zm_t = np.tanh(cache["z_mgn"].astype(np.float32) / 20.0)
    vw0 = cache["vw_0"].astype(np.float32)
    vm0 = cache["vm_0"].astype(np.float32)
    vm0_t = np.tanh(vm0 / 20.0)
    vl0 = (1.0 - LEAF_MGN_W) * np.clip(vw0, -1.0, 1.0) + LEAF_MGN_W * vm0_t
    base_dv = (
        np.where(it[:, 0], ls[:, 0] * zl[:, 0], ls[:, 0] * vl0[:, 0])
        - np.where(it[:, 1], ls[:, 1] * zl[:, 1], ls[:, 1] * vl0[:, 1])
    )
    base_dm = (
        np.where(it[:, 0], ls[:, 0] * zm_t[:, 0], ls[:, 0] * vm0_t[:, 0])
        - np.where(it[:, 1], ls[:, 1] * zm_t[:, 1], ls[:, 1] * vm0_t[:, 1])
    )
    mir_mask = mode_codes == 1

    base_all = _score_oof_dv(base_dv, cache, vw_oof=vw0)
    base_dm_diag = _score_oof_dv(base_dm, cache)
    base_mir = _score_oof_dv(base_dv, cache, mask=mir_mask, vw_oof=vw0) if np.any(mir_mask) else {}
    base_fold_scores = [_score_oof_dv(base_dv, cache, mask=fm) for fm in fold_masks]
    base_sat = float(base_all["sat_p_ge_08"])
    base_reg = max(1e-6, float(base_all["top1_regret_combined"]))
    print(
        f"[5-FOLD OOF BASE] pair_acc={base_all['pair_acc_combined']:.4f} "
        f"root_acc={base_all['root_acc_combined']:.4f} regret={base_all['top1_regret_combined']:.5f} "
        f"sat08={base_sat:.4f} | mgn_only_root={base_dm_diag['root_acc_combined']:.4f} | "
        f"mirror_root={base_mir.get('root_acc_combined', 0.0):.4f}",
        flush=True,
    )

    cv_results: dict[str, Any] = {
        "Base_M4_3B": {
            "all": base_all,
            "mirror": base_mir,
            "mgn_head_diag": {
                "pair_acc_combined": base_dm_diag["pair_acc_combined"],
                "root_acc_combined": base_dm_diag["root_acc_combined"],
                "top1_regret_combined": base_dm_diag["top1_regret_combined"],
            },
        }
    }

    # Compact Pointwise Specs (~255K params vs C1's 1.40M!)
    compact_base = ArmSpec(
        name="CompactPointwise_200K_zleaf",
        use_inp_skip=True,
        hidden=128,
        blocks=1,
        inp_dim=64,
        priv_dim=32,
        dropout=0.25,
        lam_anc=0.50,
        lam_sat=2.00,
        lam_cal=0.25,
        lam_aux=0.30,
        lr=5e-4,
        weight_decay=1e-2,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
    )
    compact_mgn = copy.deepcopy(compact_base)
    compact_mgn.name = "CompactPointwise_200K_cont_mgn"

    def _record_arm(
        arm_name: str,
        oof_dv: np.ndarray,
        oof_dm: np.ndarray,
        oof_vw: np.ndarray | None,
        n_params: int,
        train_s: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m_all = _score_oof_dv(oof_dv, cache, vw_oof=oof_vw, base_dv=base_dv)
        m_dm = _score_oof_dv(oof_dm, cache, base_dv=base_dv)
        m_mir = (
            _score_oof_dv(oof_dv, cache, mask=mir_mask, vw_oof=oof_vw, base_dv=base_dv)
            if np.any(mir_mask)
            else {}
        )
        fold_dp: list[float] = []
        fold_dr: list[float] = []
        for fi, fm in enumerate(fold_masks):
            mf = _score_oof_dv(oof_dv, cache, mask=fm)
            fold_dp.append(round(mf["pair_acc_combined"] - base_fold_scores[fi]["pair_acc_combined"], 4))
            fold_dr.append(round(mf["root_acc_combined"] - base_fold_scores[fi]["root_acc_combined"], 4))

        d_pair = round(m_all["pair_acc_combined"] - base_all["pair_acc_combined"], 4)
        d_root = round(m_all["root_acc_combined"] - base_all["root_acc_combined"], 4)
        reg_red = round(100.0 * (base_reg - m_all["top1_regret_combined"]) / base_reg, 2)
        d_sat = round(m_all["sat_p_ge_08"] - base_sat, 4) if "sat_p_ge_08" in m_all else 0.0
        rec: dict[str, Any] = {
            "n_params": n_params,
            "train_s": train_s,
            "delta_pair_acc": d_pair,
            "delta_root_acc": d_root,
            "regret_reduction_pct": reg_red,
            "delta_sat_p_ge_08": d_sat,
            "fold_delta_pair_acc": fold_dp,
            "fold_delta_root_acc": fold_dr,
            "folds_positive_root": int(sum(1 for x in fold_dr if x > 0.0)),
            "mgn_head_diag": {
                "pair_acc_combined": m_dm["pair_acc_combined"],
                "root_acc_combined": m_dm["root_acc_combined"],
                "delta_root_vs_base_dv": round(m_dm["root_acc_combined"] - base_all["root_acc_combined"], 4),
                "top1_regret_combined": m_dm["top1_regret_combined"],
            },
            "all": m_all,
            "mirror": m_mir,
        }
        if extra:
            rec.update(extra)
        cv_results[arm_name] = rec
        mir_dr = (
            round(m_mir["root_acc_combined"] - base_mir["root_acc_combined"], 4)
            if m_mir and base_mir
            else 0.0
        )
        print(
            f"[5-FOLD OOF {arm_name:30s}] params={n_params/1e3:5.1f}K | "
            f"pair={m_all['pair_acc_combined']:.4f} ({d_pair:+.4f}, p={m_all['mcnemar_pair']['p_two_sided']:.4f}) | "
            f"root={m_all['root_acc_combined']:.4f} ({d_root:+.4f}, p={m_all['mcnemar_root']['p_two_sided']:.4f}) | "
            f"folds+={rec['folds_positive_root']}/{len(folds)} regret_red={reg_red:+.1f}% "
            f"dSat={d_sat:+.4f} mir_dRoot={mir_dr:+.4f} mgn_root={m_dm['root_acc_combined']:.4f} ({train_s:.1f}s)",
            flush=True,
        )
        return rec

    for sp_arm, mgn_w in ((compact_base, 0.0), (compact_mgn, 0.5)):
        dv_o, dm_o, vw_o, n_p, dt = run_cv_pointwise(
            sp_arm.name, base_cfg, sp_arm, cache, folds, device, cont_mgn_weight=mgn_w, seed=args.seed
        )
        _record_arm(sp_arm.name, dv_o, dm_o, vw_o, n_p, dt, extra={"cont_mgn_weight": mgn_w})

    # T2-1 Antisymmetric Pairwise Comparators (`~155K` v_state-only & `~230K` with compact inp/priv skip)
    for cname, idim, pdim in (
        ("T2_1_Pairwise_vstate_155K", 0, 0),
        ("T2_1_Pairwise_inp32_230K", 32, 16),
    ):
        dv_o, dm_o, n_p, dt, anti_err = run_cv_pairwise_comparator(
            cname,
            cache,
            folds,
            device,
            inp_proj_dim=idim,
            priv_proj_dim=pdim,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            seed=args.seed,
        )
        _record_arm(cname, dv_o, dm_o, None, n_p, dt, extra={"max_antisym_err": anti_err})

    # Exact `#135` GO / NO-GO gate: `>= +1.5%` on BOTH `pair_acc` & `root_acc` under fixed-epoch 5-fold deal CV!
    arm_names = [k for k in cv_results if k != "Base_M4_3B"]
    compliant_arms = [k for k in arm_names if cv_results[k]["delta_sat_p_ge_08"] <= 0.030]
    pool_arms = compliant_arms if compliant_arms else arm_names
    best_arm = max(
        pool_arms,
        key=lambda k: (
            min(cv_results[k]["delta_pair_acc"], cv_results[k]["delta_root_acc"]),
            cv_results[k]["regret_reduction_pct"],
        ),
    )
    best_rec = cv_results[best_arm]
    c2_v2_go = bool(
        best_rec["delta_pair_acc"] >= 0.015
        and best_rec["delta_root_acc"] >= 0.015
        and best_rec["delta_sat_p_ge_08"] <= 0.030
    )

    summary = {
        "base_ckpt": args.base_ckpt,
        "data_dir": str(args.data_dir),
        "n_shards": len(shard_paths),
        "total_pairs": int(len(cache["deal_seed"])),
        "n_unique_deals": int(len(np.unique(cache["deal_seed"]))),
        "n_folds": len(folds),
        "fixed_epochs": int(args.epochs),
        "precompute_s": round(t_pre, 2),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "regime_and_bayes_diagnostics": regime_diag,
        "cv_results": cv_results,
        "best_arm": best_arm,
        "best_delta_pair_acc": best_rec["delta_pair_acc"],
        "best_delta_root_acc": best_rec["delta_root_acc"],
        "best_regret_reduction_pct": best_rec["regret_reduction_pct"],
        "go_criteria": "delta_pair_acc >= +0.015 AND delta_root_acc >= +0.015 AND delta_sat <= +0.030 (fixed-epoch 5-fold deal CV)",
        "c2_v2_go": c2_v2_go,
        "recommendation": (
            "GO: Collect redesigned 100% mirror, K_pair=16, 500g C2-v2 batch & train winning architecture!"
            if c2_v2_go
            else "NO-GO: Offline headroom < +1.5% on BOTH pair_acc & root_acc under fixed-epoch deal CV — keep remaining A100 hours on T1-B2 & Track #4!"
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[DIAG C1 DONE] best={best_arm} dPair={best_rec['delta_pair_acc']:+.4f} "
        f"dRoot={best_rec['delta_root_acc']:+.4f} regret_red={best_rec['regret_reduction_pct']:+.1f}% "
        f"C2_v2_GO={'YES' if c2_v2_go else 'NO'} -> {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
