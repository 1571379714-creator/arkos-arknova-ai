#!/usr/bin/env python3
"""Track #4 (`M4-Free5`) Upgrade-Frame-Only Unbiased ExIt Policy Distiller.

Implements `TRACK4_FREE5_SEARCH_SPEC.md §3.4` (absorbing every Sprint 4B lesson):
  - Strictly `w = 1.0` UNBIASED sampling across 100% of Upgrade / UpgradeOrWorker frames
    (ZERO override upsampling!).
  - Strict 80/20 unseen-`deal_seed` train/val split shared across BOTH upgrade and anchor shards
    (ZERO shared deals/games; fixed-epoch evaluation, ZERO epoch-max val selection!).
  - Races strictly `w = 1.0` unbiased arms:
      * `U1_DirectEV_b001` (`beta_kl = 0.01`, Forward KL)
      * `U1_DirectEV_b002` (`beta_kl = 0.02`, Forward KL)
      * `U2_QSoftmax_t004` (`tau = 0.04`)
      * `U2_QSoftmax_t006` (`tau = 0.06`)
    across `Scope A (Pol-Head Only)` and optional `--include-scope-b` (`Pol-Head + 0.2x Encoder`).
  - Mandatory non-upgrade anchor regularization (`--anchor-mode mmd_k3|kl|sym_kl`) on EVERY step.
  - 100% frozen value trunks/heads (`max_value_weight_diff == 0.0`) AND frozen `action_cat` /
    `build_cat` (`max_build_cat_diff == 0.0`).
  - Enforces ALL hard offline `G-E1` Go gates before emitting promoted checkpoint:
      * `val_dq_gain >= +0.005` AND deal-clustered paired `t >= 3.0, p < 0.005`
      * `val_cf >= 96.0%` (confirmation retention)
      * `kl_non_upgrade <= 0.003`, `act_build_agree >= 99.0%`, `turn_agree >= 98.5%`
      * `max_value_weight_diff == 0.0`, `max_build_cat_diff == 0.0`

Usage:
  python3 distill_upgrade_exit.py \
      --base-ckpt /content/research_opt/runs/m4_free5_p2/ema_final.pt \
      --data-dir /content/research_opt/free5_exit_data \
      --out-dir /content/research_opt/runs/m4_free5_exit \
      --anchor-mode mmd_k3
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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

from python.ppo.eval_ladder import load_any_model

PACKED_SLOT_KIND_PAD_2P = 8

# Strictly frozen value/critic/aux prefixes (`max_value_weight_diff == 0.0` verified on disk!)
FROZEN_VALUE_PREFIXES: tuple[str, ...] = (
    "value_trunk.",
    "val_head.",
    "mgn_head.",
    "obs_value_trunk.",
    "obs_val_head.",
    "obs_mgn_head.",
    "priv_kind.",
    "priv_position.",
    "priv_norm.",
    "aux_inc_",
    "aux_scalars.",
    "aux_binary.",
    "vrank_world.",
    "vrank_obs.",
    "style_film_val.",
    "style_film_obs.",
    "vp_skip",
)

# Strictly frozen discrete category heads (`max_build_cat_diff == 0.0` verified!)
FROZEN_CAT_PREFIXES: tuple[str, ...] = (
    "action_cat.",
    "build_cat.",
)

# Scope A: policy trunk & option scoring head ONLY (0.0 encoder drift -> bit-identical V_world/V_obs!)
SCOPE_A_PREFIXES: tuple[str, ...] = (
    "policy_trunk.",
    "pol_state_proj.",
    "pol_opt_proj.",
    "pol_state_gate.",
    "pol_opt_gate.",
    "pol_tail.",
)

# Scope B secondary group (0.2x LR): shared state + option feature encoder
SCOPE_B_ENC_PREFIXES: tuple[str, ...] = (
    "card_id.",
    "card_printed.",
    "card_context.",
    "word.",
    "set_kind.",
    "set_blocks.",
    "attn_blocks.",
    "global_token",
    "map_cell.",
    "map_cell_pos",
    "map_seat.",
    "hex_gnn.",
    "input_norm.",
    "opt_dense.",
    "opt_w0.",
    "opt_warg.",
    "opt_card.",
    "opt_cell_id.",
)

# Hard Offline G-E1 Gate Thresholds (`TRACK4_FREE5_SEARCH_SPEC.md §4.2`)
GATE_MIN_VAL_DQ_GAIN = 0.005
GATE_MIN_PAIRED_T = 3.0
GATE_MAX_PAIRED_P = 0.005
GATE_MIN_VAL_CF = 0.960
GATE_MAX_KL_NON_UPG = 0.003
GATE_MIN_ACT_BUILD_AGREE = 0.990
GATE_MIN_TURN_AGREE = 0.985


@dataclass
class DistillArm:
    name: str
    loss_kind: str  # "direct_ev" | "q_softmax"
    scope: str = "A"  # "A" (pol-head only) | "B" (pol-head + 0.2x encoder)
    beta_kl: float = 0.02
    tau: float = 0.04
    lam_anc: float = 2.0
    lr: float = 1e-4
    enc_lr_mult: float = 0.2
    weight_decay: float = 1e-2
    epochs: int = 10
    batch_size: int = 256
    grad_clip: float = 1.0


def _normal_two_sided_p(t_val: float) -> float:
    if not math.isfinite(t_val):
        return 1.0
    return float(math.erfc(abs(float(t_val)) / math.sqrt(2.0)))


def _paired_t_and_p(diffs: np.ndarray) -> tuple[float, float]:
    x = np.asarray(diffs, dtype=np.float64)
    n = int(x.size)
    if n < 2:
        return 0.0, 1.0
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    if std <= 1e-12:
        if abs(mean) <= 1e-12:
            return 0.0, 1.0
        return (1e6 if mean > 0.0 else -1e6), 0.0
    t_val = mean / (std / math.sqrt(n))
    return float(t_val), _normal_two_sided_p(t_val)


def _deal_clustered_t_and_p(diffs: np.ndarray, deal_seeds: np.ndarray) -> tuple[float, float, int]:
    """Cluster per-row diffs by `deal_seed` so correlated seats/turns within one deal never inflate t."""
    by_deal: dict[int, list[float]] = {}
    for d, ds in zip(diffs.tolist(), deal_seeds.tolist()):
        by_deal.setdefault(int(ds), []).append(float(d))
    if len(by_deal) < 2:
        return 0.0, 1.0, len(by_deal)
    deal_means = np.asarray([sum(v) / len(v) for v in by_deal.values()], dtype=np.float64)
    t_val, p_val = _paired_t_and_p(deal_means)
    return t_val, p_val, int(deal_means.size)


def _split_deals_80_20(all_deals: np.ndarray, split_seed: int, val_frac: float = 0.20) -> tuple[set[int], set[int]]:
    uniq = sorted({int(x) for x in all_deals.tolist()})
    if len(uniq) < 5:
        raise ValueError(f"Need >= 5 distinct deal_seeds for 80/20 split, got {len(uniq)}")

    def _key(ds: int) -> str:
        return hashlib.sha256(f"{split_seed}:{ds}".encode("utf-8")).hexdigest()

    ordered = sorted(uniq, key=_key)
    n_val = max(1, int(round(len(ordered) * float(val_frac))))
    val_deals = set(ordered[:n_val])
    train_deals = set(ordered[n_val:])
    assert len(train_deals & val_deals) == 0, "Deal split leaked across train/val!"
    return train_deals, val_deals


class PackedRaggedDataset:
    """In-memory packed `v18` ragged-option dataset supporting exact minibatch collation."""

    def __init__(self, shards: list[dict[str, np.ndarray]], *, is_upgrade: bool):
        self.is_upgrade = bool(is_upgrade)
        if not shards:
            raise ValueError("Cannot construct dataset from empty shard list!")
        max_pk = max(int(s["packed_card_ids"].shape[1]) for s in shards)
        se_dim = int(shards[0]["packed_set_extras"].shape[2])

        def _pad_pk_i16(arr: np.ndarray) -> np.ndarray:
            if arr.shape[1] == max_pk:
                return arr
            out = np.zeros((arr.shape[0], max_pk), dtype=np.int16)
            out[:, : arr.shape[1]] = arr
            return out

        def _pad_pk_f32(arr: np.ndarray) -> np.ndarray:
            if arr.shape[1] == max_pk:
                return arr
            out = np.zeros((arr.shape[0], max_pk, se_dim), dtype=np.float32)
            out[:, : arr.shape[1], :] = arr
            return out

        def _pad_pk_u8(arr: np.ndarray) -> np.ndarray:
            if arr.shape[1] == max_pk:
                return arr
            out = np.full((arr.shape[0], max_pk), PACKED_SLOT_KIND_PAD_2P, dtype=np.uint8)
            out[:, : arr.shape[1]] = arr
            return out

        self.max_pk = max_pk
        self.scalars = np.concatenate([s["scalars"] for s in shards], axis=0)
        self.context = np.concatenate([s["context"] for s in shards], axis=0)
        self.packed_card_ids = np.concatenate([_pad_pk_i16(s["packed_card_ids"]) for s in shards], axis=0)
        self.packed_set_extras = np.concatenate([_pad_pk_f32(s["packed_set_extras"]) for s in shards], axis=0)
        self.packed_slot_kind = np.concatenate([_pad_pk_u8(s["packed_slot_kind"]) for s in shards], axis=0)
        self.maps_dyn = np.concatenate([s["maps_dyn"] for s in shards], axis=0)
        self.maps_bid = np.concatenate([s["maps_bid"] for s in shards], axis=0)
        self.counts = np.concatenate([s["counts"].astype(np.int32) for s in shards], axis=0)
        self.option_words = np.concatenate([s["option_words"] for s in shards], axis=0)
        self.option_cards = np.concatenate([s["option_cards"] for s in shards], axis=0)
        self.option_numbers = np.concatenate([s["option_numbers"] for s in shards], axis=0)
        self.option_cell_ids = np.concatenate([s["option_cell_ids"] for s in shards], axis=0)
        self.option_packed_slots = np.concatenate([s["option_packed_slots"] for s in shards], axis=0)
        self.option_build_cat = np.concatenate([s["option_build_cat"] for s in shards], axis=0)
        self.deal_seed = np.concatenate([s["deal_seed"].astype(np.int64) for s in shards], axis=0)
        self.game_id = np.concatenate([s["game_id"].astype(np.int32) for s in shards], axis=0)
        self.seat = np.concatenate([s["seat"].astype(np.uint8) for s in shards], axis=0)
        self.turn_number = np.concatenate([s["turn_number"].astype(np.int16) for s in shards], axis=0)

        self.n_rows = int(self.counts.shape[0])
        self.offsets = np.zeros(self.n_rows + 1, dtype=np.int64)
        np.cumsum(self.counts, out=self.offsets[1:])
        assert int(self.offsets[-1]) == int(self.option_words.shape[0]), "Ragged offset mismatch!"

        if self.is_upgrade:
            self.frame_kind = np.concatenate([s["frame_kind"].astype(np.uint8) for s in shards], axis=0)
            self.upgrade_count = np.concatenate([s["upgrade_count"].astype(np.uint8) for s in shards], axis=0)
            self.n_opts = np.concatenate([s["n_opts"].astype(np.uint8) for s in shards], axis=0)
            self.pi_0 = np.concatenate([s["pi_0"].astype(np.float32) for s in shards], axis=0)
            self.q_mean = np.concatenate([s["q_mean"].astype(np.float32) for s in shards], axis=0)
            self.q_se_vs_best = np.concatenate([s["q_se_vs_best"].astype(np.float32) for s in shards], axis=0)
            self.k_worlds = np.concatenate([s["k_worlds"].astype(np.uint16) for s in shards], axis=0)
            self.chosen_idx = np.concatenate([s["chosen_idx"].astype(np.uint8) for s in shards], axis=0)
            self.greedy_idx = np.concatenate([s["greedy_idx"].astype(np.uint8) for s in shards], axis=0)
        else:
            self.logp_0 = np.concatenate([s["logp_0"].astype(np.float32) for s in shards], axis=0)
            self.frame_kind_str = np.concatenate([s["frame_kind"].astype("U24") for s in shards], axis=0)
            assert int(self.logp_0.shape[0]) == int(self.offsets[-1]), "Anchor logp_0 length mismatch!"

    def collate_to_gpu(self, row_idx: np.ndarray, device: torch.device) -> tuple[dict[str, torch.Tensor], int]:
        idx = np.asarray(row_idx, dtype=np.int64)
        b = int(idx.shape[0])
        cnts = self.counts[idx]
        m_tot = int(cnts.sum())

        # Trim batch `pack_len` to exact tightest active slot count across this minibatch
        p_ids_np = self.packed_card_ids[idx]
        active_cols = np.any(p_ids_np > 0, axis=0)
        pk = int(np.max(np.nonzero(active_cols)[0]) + 1) if np.any(active_cols) else 1

        # Build ragged gather indices & re-indexed owner [0..b-1]
        opt_idx = np.empty(m_tot, dtype=np.int64)
        owner = np.empty(m_tot, dtype=np.int32)
        pos = 0
        for bi in range(b):
            ri = int(idx[bi])
            s0 = int(self.offsets[ri])
            c = int(cnts[bi])
            opt_idx[pos : pos + c] = np.arange(s0, s0 + c, dtype=np.int64)
            owner[pos : pos + c] = bi
            pos += c

        nb = device.type == "cuda"
        batch: dict[str, torch.Tensor] = {
            "scalars": torch.from_numpy(np.ascontiguousarray(self.scalars[idx])).to(device, non_blocking=nb),
            "context": torch.from_numpy(np.ascontiguousarray(self.context[idx])).to(device, non_blocking=nb),
            "packed_card_ids": torch.from_numpy(np.ascontiguousarray(p_ids_np[:, :pk])).to(device, non_blocking=nb),
            "packed_set_extras": torch.from_numpy(
                np.ascontiguousarray(self.packed_set_extras[idx, :pk, :])
            ).to(device, non_blocking=nb),
            "packed_slot_kind": torch.from_numpy(
                np.ascontiguousarray(self.packed_slot_kind[idx, :pk])
            ).to(device, non_blocking=nb),
            "maps_dyn": torch.from_numpy(np.ascontiguousarray(self.maps_dyn[idx])).to(device, non_blocking=nb),
            "maps_bid": torch.from_numpy(np.ascontiguousarray(self.maps_bid[idx])).to(device, non_blocking=nb),
            "option_words": torch.from_numpy(np.ascontiguousarray(self.option_words[opt_idx])).to(
                device, non_blocking=nb
            ),
            "option_cards": torch.from_numpy(np.ascontiguousarray(self.option_cards[opt_idx])).to(
                device, non_blocking=nb
            ),
            "option_numbers": torch.from_numpy(np.ascontiguousarray(self.option_numbers[opt_idx])).to(
                device, non_blocking=nb
            ),
            "option_cell_ids": torch.from_numpy(np.ascontiguousarray(self.option_cell_ids[opt_idx])).to(
                device, non_blocking=nb
            ),
            "option_packed_slots": torch.from_numpy(
                np.ascontiguousarray(self.option_packed_slots[opt_idx])
            ).to(device, non_blocking=nb),
            "option_build_cat": torch.from_numpy(np.ascontiguousarray(self.option_build_cat[opt_idx])).to(
                device, non_blocking=nb
            ),
            "counts": torch.from_numpy(np.ascontiguousarray(cnts)).to(device, non_blocking=nb),
            "owner": torch.from_numpy(owner).to(device, non_blocking=nb),
        }
        if self.is_upgrade:
            batch["n_opts"] = torch.from_numpy(np.ascontiguousarray(self.n_opts[idx])).to(device, non_blocking=nb)
            batch["pi_0"] = torch.from_numpy(np.ascontiguousarray(self.pi_0[idx])).to(device, non_blocking=nb)
            batch["q_mean"] = torch.from_numpy(np.ascontiguousarray(self.q_mean[idx])).to(device, non_blocking=nb)
        else:
            batch["logp_0"] = torch.from_numpy(np.ascontiguousarray(self.logp_0[opt_idx])).to(
                device, non_blocking=nb
            )
        return batch, pk


def _load_shards(data_dir: Path, pattern: str, *, is_upgrade: bool) -> PackedRaggedDataset:
    paths = sorted(data_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matching '{pattern}' under {data_dir}")
    loaded: list[dict[str, np.ndarray]] = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            keys = list(z.files)
            for k in keys:
                if k.startswith("priv_"):
                    raise RuntimeError(f"ZERO-LEAK VIOLATION: '{p.name}' contains privileged key '{k}'!")
            d = {k: z[k] for k in keys if k != "pack_len"}
            if not is_upgrade:
                fks = d["frame_kind"].astype("U24")
                if np.any((fks == "upgrade") | (fks == "upgrade_or_worker")):
                    raise RuntimeError(f"Anchor shard '{p.name}' contains upgrade frames!")
            loaded.append(d)
    return PackedRaggedDataset(loaded, is_upgrade=is_upgrade)


def _scatter_upgrade_logp(
    logp_flat: torch.Tensor, counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter ragged upgrade log-probs `[M]` into padded `[B, 6]` + boolean mask `[B, 6]`."""
    b = int(counts.shape[0])
    dev = logp_flat.device
    lp_f = logp_flat.float()
    c_l = counts.long()
    offsets = torch.cumsum(c_l, dim=0) - c_l
    cols = torch.arange(6, device=dev, dtype=torch.long).unsqueeze(0)
    valid = cols < c_l.unsqueeze(1)
    gather_idx = (offsets.unsqueeze(1) + cols).clamp_max(max(0, int(lp_f.shape[0]) - 1))
    lp_pad = torch.where(valid, lp_f.index_select(0, gather_idx.reshape(-1)).view(b, 6), torch.zeros(1, device=dev))
    return lp_pad, valid


def _upgrade_loss(
    lp_pad: torch.Tensor,
    valid: torch.Tensor,
    pi_0_raw: torch.Tensor,
    q_mean: torch.Tensor,
    arm: DistillArm,
) -> torch.Tensor:
    vf = valid.float()
    pi_0 = (pi_0_raw.float() * vf)
    pi_0 = pi_0 / pi_0.sum(dim=1, keepdim=True).clamp_min(1e-8)
    pi_theta = torch.exp(lp_pad.clamp(-20.0, 0.0)) * vf

    if arm.loss_kind == "direct_ev":
        q_bar_0 = (pi_0 * q_mean.float()).sum(dim=1, keepdim=True)
        ev_gain = (pi_theta * (q_mean.float() - q_bar_0) * vf).sum(dim=1)
        kl_fwd = (pi_0 * (torch.log(pi_0.clamp_min(1e-8)) - lp_pad) * vf).sum(dim=1)
        return (-ev_gain + float(arm.beta_kl) * kl_fwd).mean()
    if arm.loss_kind == "q_softmax":
        scaled = torch.where(valid, q_mean.float() / float(arm.tau), torch.full_like(q_mean.float(), -1e9))
        p_star = F.softmax(scaled, dim=1) * vf
        kl_q = (p_star * (torch.log(p_star.clamp_min(1e-8)) - lp_pad) * vf).sum(dim=1)
        return kl_q.mean()
    raise ValueError(f"Unknown arm.loss_kind={arm.loss_kind!r}")


def _anchor_loss(
    logp_theta: torch.Tensor,
    logp_0: torch.Tensor,
    owner: torch.Tensor,
    batch_size: int,
    anchor_mode: str,
) -> torch.Tensor:
    lp = logp_theta.float()
    lp0 = logp_0.float()
    pi0 = torch.exp(lp0.clamp(-20.0, 0.0))
    if anchor_mode == "mmd_k3":
        # Pointwise non-negative exact Schulman k3 divergence under pi_0 (mean == D_KL(pi_0 || pi_theta))
        delta = (lp - lp0).clamp(-15.0, 15.0)
        per_opt = pi0 * (torch.exp(delta) - 1.0 - delta)
    elif anchor_mode == "kl":
        per_opt = pi0 * (lp0 - lp)
    elif anchor_mode == "sym_kl":
        pi = torch.exp(lp.clamp(-20.0, 0.0))
        per_opt = 0.5 * (pi0 * (lp0 - lp) + pi * (lp - lp0))
    else:
        raise ValueError(f"Unknown anchor_mode={anchor_mode!r}")
    per_row = torch.zeros(batch_size, device=lp.device, dtype=torch.float32)
    per_row.index_add_(0, owner.long(), per_opt)
    return per_row.mean()


def _configure_trainable_params(
    model: torch.nn.Module, arm: DistillArm
) -> tuple[list[dict[str, Any]], set[str]]:
    """Freeze value/category heads 100%; unfreeze strictly Scope A or Scope B parameter groups."""
    pol_params: list[torch.nn.Parameter] = []
    enc_params: list[torch.nn.Parameter] = []
    trainable_names: set[str] = set()

    for name, p in model.named_parameters():
        is_val = any(name.startswith(pref) for pref in FROZEN_VALUE_PREFIXES)
        is_cat = any(name.startswith(pref) for pref in FROZEN_CAT_PREFIXES)
        if is_val or is_cat:
            p.requires_grad_(False)
            continue
        if any(name.startswith(pref) for pref in SCOPE_A_PREFIXES):
            p.requires_grad_(True)
            pol_params.append(p)
            trainable_names.add(name)
        elif arm.scope == "B" and any(name.startswith(pref) for pref in SCOPE_B_ENC_PREFIXES):
            p.requires_grad_(True)
            enc_params.append(p)
            trainable_names.add(name)
        else:
            p.requires_grad_(False)

    if not pol_params:
        raise RuntimeError("No Scope-A policy parameters matched! Check model_ppo.py parameter names.")
    groups: list[dict[str, Any]] = [{"params": pol_params, "lr": float(arm.lr)}]
    if enc_params:
        groups.append({"params": enc_params, "lr": float(arm.lr) * float(arm.enc_lr_mult)})
    return groups, trainable_names


def _verify_frozen_weight_diffs(
    base_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
    trainable_names: set[str],
) -> dict[str, float]:
    max_val_diff = 0.0
    max_build_cat_diff = 0.0
    max_action_cat_diff = 0.0
    max_other_frozen_diff = 0.0
    for k, bv in base_sd.items():
        if k not in new_sd:
            continue
        nv = new_sd[k]
        if not torch.is_floating_point(bv):
            continue
        diff = float((bv.float().cpu() - nv.float().cpu()).abs().max().item())
        if any(k.startswith(pref) for pref in FROZEN_VALUE_PREFIXES):
            max_val_diff = max(max_val_diff, diff)
        elif k.startswith("build_cat."):
            max_build_cat_diff = max(max_build_cat_diff, diff)
        elif k.startswith("action_cat."):
            max_action_cat_diff = max(max_action_cat_diff, diff)
        elif k not in trainable_names:
            max_other_frozen_diff = max(max_other_frozen_diff, diff)
    return {
        "max_value_weight_diff": max_val_diff,
        "max_build_cat_diff": max_build_cat_diff,
        "max_action_cat_diff": max_action_cat_diff,
        "max_other_frozen_diff": max_other_frozen_diff,
    }


@torch.no_grad()
def evaluate_model(
    model: Any,
    base_model: Any,
    upg_ds: PackedRaggedDataset,
    upg_idx: np.ndarray,
    anc_ds: PackedRaggedDataset,
    anc_idx: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 512,
    use_bf16: bool = True,
) -> dict[str, Any]:
    model.eval()
    base_model.eval()
    is_cuda = device.type == "cuda"

    # 1. Unseen-deal Upgrade-Frame metrics
    n_u = int(upg_idx.shape[0])
    dq_greedy_arr = np.empty(n_u, dtype=np.float64)
    dq_soft_arr = np.empty(n_u, dtype=np.float64)
    ent_base_arr = np.empty(n_u, dtype=np.float64)
    ent_new_arr = np.empty(n_u, dtype=np.float64)
    cf_tot = cf_hit = 0
    ov_tot = ov_hit = 0
    exact_search_hit_base = exact_search_hit_new = 0
    for start in range(0, n_u, batch_size):
        sl = upg_idx[start : start + batch_size]
        b = int(sl.shape[0])
        tbatch, pk = upg_ds.collate_to_gpu(sl, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            lp_new, _, _ = model.forward_act(tbatch, pack_len=pk, need_value=False)
            lp_old, _, _ = base_model.forward_act(tbatch, pack_len=pk, need_value=False)
        lp_n_pad, valid = _scatter_upgrade_logp(lp_new, tbatch["counts"])
        lp_o_pad, _ = _scatter_upgrade_logp(lp_old, tbatch["counts"])
        vf = valid.float()
        pi_n = torch.exp(lp_n_pad.clamp(-20.0, 0.0)) * vf
        pi_n = pi_n / pi_n.sum(dim=1, keepdim=True).clamp_min(1e-8)
        pi_o = torch.exp(lp_o_pad.clamp(-20.0, 0.0)) * vf
        pi_o = pi_o / pi_o.sum(dim=1, keepdim=True).clamp_min(1e-8)

        masked_n = torch.where(valid, lp_n_pad, torch.full_like(lp_n_pad, -1e9))
        masked_o = torch.where(valid, lp_o_pad, torch.full_like(lp_o_pad, -1e9))
        arg_n = masked_n.argmax(dim=1).cpu().numpy()
        arg_o = masked_o.argmax(dim=1).cpu().numpy()

        q_np = upg_ds.q_mean[sl]
        rows = np.arange(b)
        dq_greedy_arr[start : start + b] = q_np[rows, arg_n] - q_np[rows, arg_o]
        q_t = tbatch["q_mean"].float()
        dq_soft_arr[start : start + b] = ((pi_n - pi_o) * q_t * vf).sum(dim=1).cpu().numpy()
        ent_new_arr[start : start + b] = (-(pi_n * lp_n_pad * vf).sum(dim=1)).cpu().numpy()
        ent_base_arr[start : start + b] = (-(pi_o * lp_o_pad * vf).sum(dim=1)).cpu().numpy()

        chosen = upg_ds.chosen_idx[sl]
        for i in range(b):
            if int(arg_o[i]) == int(chosen[i]):
                cf_tot += 1
                if int(arg_n[i]) == int(arg_o[i]):
                    cf_hit += 1
                exact_search_hit_base += 1
            else:
                ov_tot += 1
                if int(arg_n[i]) == int(chosen[i]):
                    ov_hit += 1
            if int(arg_n[i]) == int(chosen[i]):
                exact_search_hit_new += 1

    val_deals = upg_ds.deal_seed[upg_idx]
    t_deal, p_deal, n_val_deals = _deal_clustered_t_and_p(dq_greedy_arr, val_deals)
    t_row, p_row = _paired_t_and_p(dq_greedy_arr)

    # 2. Unseen-deal Non-Upgrade Anchor drift metrics
    n_a = int(anc_idx.shape[0])
    kl_sum = 0.0
    all_agree = 0
    ab_tot = ab_agree = 0
    turn_tot = turn_agree = 0
    v_obs_abs_sum = 0.0
    has_obs = bool(
        getattr(model, "use_obs_value", False) and getattr(model, "obs_value_trunk", None) is not None
    )
    for start in range(0, n_a, batch_size):
        sl = anc_idx[start : start + batch_size]
        b = int(sl.shape[0])
        tbatch, pk = anc_ds.collate_to_gpu(sl, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            lp_new, _, _ = model.forward_act(tbatch, pack_len=pk, need_value=False)
            if has_obs:
                ow_new, _ = model.forward_value(tbatch, pack_len=pk, obs_only=True)
                ow_old, _ = base_model.forward_value(tbatch, pack_len=pk, obs_only=True)
                v_obs_abs_sum += float((ow_new.float() - ow_old.float()).abs().sum().item())

        lp_n_f = lp_new.float()
        lp_0_f = tbatch["logp_0"].float()
        pi_0_f = torch.exp(lp_0_f.clamp(-20.0, 0.0))
        kl_sum += float((pi_0_f * (lp_0_f - lp_n_f)).sum().item())

        cnts_np = anc_ds.counts[sl]
        fks_np = anc_ds.frame_kind_str[sl]
        lpn_np = lp_n_f.cpu().numpy()
        lp0_np = lp_0_f.cpu().numpy()
        off = 0
        for i in range(b):
            c = int(cnts_np[i])
            a_new = int(np.argmax(lpn_np[off : off + c]))
            a_old = int(np.argmax(lp0_np[off : off + c]))
            off += c
            same = int(a_new == a_old)
            all_agree += same
            fk = str(fks_np[i])
            if fk == "act_build":
                ab_tot += 1
                ab_agree += same
            elif fk == "turn":
                turn_tot += 1
                turn_agree += same

    return {
        "n_val_upg": n_u,
        "n_val_deals": n_val_deals,
        "n_val_anc": n_a,
        "val_dq_gain": round(float(np.mean(dq_greedy_arr)), 6),
        "val_ev_gain_soft": round(float(np.mean(dq_soft_arr)), 6),
        "paired_t_deal": round(t_deal, 4),
        "paired_p_deal": float(f"{p_deal:.6g}"),
        "paired_t_row": round(t_row, 4),
        "paired_p_row": float(f"{p_row:.6g}"),
        "val_cf": round(cf_hit / max(1, cf_tot), 5),
        "val_cf_n": cf_tot,
        "val_ov_capture": round(ov_hit / max(1, ov_tot), 5),
        "val_ov_n": ov_tot,
        "val_search_acc_base": round(exact_search_hit_base / max(1, n_u), 5),
        "val_search_acc_new": round(exact_search_hit_new / max(1, n_u), 5),
        "val_ent_base": round(float(np.mean(ent_base_arr)), 5),
        "val_ent_new": round(float(np.mean(ent_new_arr)), 5),
        "kl_non_upgrade": round(kl_sum / max(1, n_a), 6),
        "all_non_upgrade_agree": round(all_agree / max(1, n_a), 5),
        "act_build_agree": round(ab_agree / max(1, ab_tot), 5) if ab_tot > 0 else 1.0,
        "act_build_n": ab_tot,
        "turn_agree": round(turn_agree / max(1, turn_tot), 5) if turn_tot > 0 else 1.0,
        "turn_n": turn_tot,
        "val_anchor_vobs_mae": round(v_obs_abs_sum / max(1, n_a), 7) if has_obs else 0.0,
    }


def train_single_arm(
    base_model: Any,
    base_sd: dict[str, torch.Tensor],
    arm: DistillArm,
    upg_ds: PackedRaggedDataset,
    train_upg_idx: np.ndarray,
    val_upg_idx: np.ndarray,
    anc_ds: PackedRaggedDataset,
    train_anc_idx: np.ndarray,
    val_anc_idx: np.ndarray,
    device: torch.device,
    *,
    anchor_mode: str,
    use_bf16: bool,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    model = copy.deepcopy(base_model).to(device)
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    param_groups, trainable_names = _configure_trainable_params(model, arm)
    opt = torch.optim.AdamW(param_groups, weight_decay=float(arm.weight_decay))

    is_cuda = device.type == "cuda"
    n_u = int(train_upg_idx.shape[0])
    n_a = int(train_anc_idx.shape[0])
    bs = max(16, int(arm.batch_size))
    steps_per_epoch = max(1, (n_u + bs - 1) // bs)
    total_steps = steps_per_epoch * int(arm.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=float(arm.lr) * 0.1)

    t0 = time.perf_counter()
    last_upg_loss = 0.0
    last_anc_loss = 0.0
    for _ep in range(int(arm.epochs)):
        model.train()
        u_perm = rng.permutation(train_upg_idx)
        a_perm = rng.permutation(train_anc_idx)
        a_cursor = 0
        for s0 in range(0, n_u, bs):
            u_sl = u_perm[s0 : s0 + bs]
            b_u = int(u_sl.shape[0])
            if a_cursor + b_u > n_a:
                a_perm = rng.permutation(train_anc_idx)
                a_cursor = 0
            a_sl = a_perm[a_cursor : a_cursor + b_u]
            a_cursor += b_u

            u_batch, u_pk = upg_ds.collate_to_gpu(u_sl, device)
            a_batch, a_pk = anc_ds.collate_to_gpu(a_sl, device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                lp_u, _, _ = model.forward_act(u_batch, pack_len=u_pk, need_value=False)
                lp_a, _, _ = model.forward_act(a_batch, pack_len=a_pk, need_value=False)
            lp_u_pad, valid = _scatter_upgrade_logp(lp_u, u_batch["counts"])
            loss_u = _upgrade_loss(lp_u_pad, valid, u_batch["pi_0"], u_batch["q_mean"], arm)
            loss_a = _anchor_loss(lp_a, a_batch["logp_0"], a_batch["owner"], int(a_sl.shape[0]), anchor_mode)
            loss = loss_u + float(arm.lam_anc) * loss_a
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in arm '{arm.name}': u={loss_u.item()}, a={loss_a.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], max_norm=float(arm.grad_clip)
            )
            opt.step()
            sched.step()
            last_upg_loss = float(loss_u.item())
            last_anc_loss = float(loss_a.item())

    # Fixed-epoch evaluation (ZERO epoch-max selection bias!)
    metrics = evaluate_model(
        model, base_model, upg_ds, val_upg_idx, anc_ds, val_anc_idx, device, use_bf16=use_bf16
    )
    weight_diffs = _verify_frozen_weight_diffs(base_sd, model.state_dict(), trainable_names)
    metrics.update(weight_diffs)
    metrics["train_s"] = round(time.perf_counter() - t0, 2)
    metrics["final_train_upg_loss"] = round(last_upg_loss, 6)
    metrics["final_train_anc_loss"] = round(last_anc_loss, 6)
    metrics["n_trainable_tensors"] = len(trainable_names)

    # Hard compliance & G-E1 gate check
    metrics["safety_compliant"] = bool(
        metrics["val_cf"] >= GATE_MIN_VAL_CF - 1e-9
        and metrics["kl_non_upgrade"] <= GATE_MAX_KL_NON_UPG + 1e-9
        and metrics["act_build_agree"] >= GATE_MIN_ACT_BUILD_AGREE - 1e-9
        and metrics["turn_agree"] >= GATE_MIN_TURN_AGREE - 1e-9
        and metrics["max_value_weight_diff"] == 0.0
        and metrics["max_build_cat_diff"] == 0.0
        and metrics["max_action_cat_diff"] == 0.0
        and metrics["max_other_frozen_diff"] == 0.0
        and (arm.scope == "A" or metrics["val_anchor_vobs_mae"] <= 0.005)
    )
    metrics["gate_g_e1_pass"] = bool(
        metrics["safety_compliant"]
        and metrics["val_dq_gain"] >= GATE_MIN_VAL_DQ_GAIN
        and metrics["paired_t_deal"] >= GATE_MIN_PAIRED_T
        and metrics["paired_p_deal"] < GATE_MAX_PAIRED_P
    )
    return model, metrics


def _default_arms(include_scope_b: bool, epochs: int, batch_size: int) -> list[DistillArm]:
    arms = [
        DistillArm(
            name="U1_DirectEV_b001",
            loss_kind="direct_ev",
            scope="A",
            beta_kl=0.01,
            lam_anc=2.0,
            lr=1e-4,
            epochs=epochs,
            batch_size=batch_size,
        ),
        DistillArm(
            name="U1_DirectEV_b002",
            loss_kind="direct_ev",
            scope="A",
            beta_kl=0.02,
            lam_anc=2.0,
            lr=1e-4,
            epochs=epochs,
            batch_size=batch_size,
        ),
        DistillArm(
            name="U2_QSoftmax_t004",
            loss_kind="q_softmax",
            scope="A",
            tau=0.04,
            lam_anc=2.0,
            lr=1e-4,
            epochs=epochs,
            batch_size=batch_size,
        ),
        DistillArm(
            name="U2_QSoftmax_t006",
            loss_kind="q_softmax",
            scope="A",
            tau=0.06,
            lam_anc=2.0,
            lr=1e-4,
            epochs=epochs,
            batch_size=batch_size,
        ),
    ]
    if include_scope_b:
        arms.extend(
            [
                DistillArm(
                    name="U1_DirectEV_b002_ScopeB",
                    loss_kind="direct_ev",
                    scope="B",
                    beta_kl=0.02,
                    lam_anc=5.0,
                    lr=1e-4,
                    enc_lr_mult=0.2,
                    epochs=epochs,
                    batch_size=batch_size,
                ),
                DistillArm(
                    name="U2_QSoftmax_t004_ScopeB",
                    loss_kind="q_softmax",
                    scope="B",
                    tau=0.04,
                    lam_anc=5.0,
                    lr=1e-4,
                    enc_lr_mult=0.2,
                    epochs=epochs,
                    batch_size=batch_size,
                ),
            ]
        )
    return arms


def _save_and_verify_ckpt(
    base_ckpt_path: str,
    out_ckpt_path: Path,
    winner_model: Any,
    winner_arm: DistillArm,
    winner_metrics: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    raw_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    new_sd = {k: v.detach().cpu() for k, v in winner_model.state_dict().items()}
    out_ckpt = copy.deepcopy(raw_ckpt)
    out_ckpt["model"] = new_sd
    if "ema" in out_ckpt and out_ckpt["ema"] is not None:
        out_ckpt["ema"] = new_sd
    out_ckpt["upgrade_exit_meta"] = {
        "base_ckpt": str(base_ckpt_path),
        "winner_arm": asdict(winner_arm),
        "val_metrics": winner_metrics,
    }
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_ckpt_path.with_suffix(".tmp.pt")
    torch.save(out_ckpt, tmp_path)
    tmp_path.replace(out_ckpt_path)

    reloaded, r_kind, _ = load_any_model(str(out_ckpt_path), device, use_ema=True)
    if r_kind != "ppo":
        raise RuntimeError(f"Reloaded checkpoint kind mismatch: {r_kind!r}")
    re_sd = reloaded.state_dict()
    max_reload_diff = max(
        float((new_sd[k].float() - re_sd[k].float().cpu()).abs().max().item())
        for k in new_sd
        if k in re_sd and torch.is_floating_point(new_sd[k])
    )
    if max_reload_diff > 1e-6:
        raise RuntimeError(f"Checkpoint reload weight mismatch: {max_reload_diff}")
    return {"strict_reload_ok": True, "max_reload_diff": max_reload_diff}


def main() -> None:
    ap = argparse.ArgumentParser(description="Unbiased Upgrade-Frame-Only ExIt Distiller (M4-Free5).")
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--anchor-mode", type=str, default="mmd_k3", choices=("mmd_k3", "kl", "sym_kl"))
    ap.add_argument("--include-scope-b", action="store_true", default=False)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20350001)
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--save-even-if-fail", action="store_true", default=False)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, kind, _ = load_any_model(args.base_ckpt, device, use_ema=True)
    if kind != "ppo":
        raise RuntimeError(f"Expected FastArkNovaPPONet ('ppo'), got '{kind}'")
    if getattr(base_model, "forbid_upgrade_actions", ()) or getattr(base_model, "forbid_uow_upgrade_at_1w", False):
        raise RuntimeError("REFUSAL: base checkpoint carries non-empty static upgrade forbid masks!")
    if hasattr(base_model, "fixed_board_id"):
        base_model.fixed_board_id = None
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    upg_ds = _load_shards(args.data_dir, "upgrade_exit_shard_*.npz", is_upgrade=True)
    anc_ds = _load_shards(args.data_dir, "anchor_shard_*.npz", is_upgrade=False)

    all_deals = np.unique(np.concatenate([upg_ds.deal_seed, anc_ds.deal_seed]))
    train_deals, val_deals = _split_deals_80_20(all_deals, split_seed=args.seed, val_frac=args.val_frac)

    train_upg_idx = np.nonzero(np.isin(upg_ds.deal_seed, list(train_deals)))[0]
    val_upg_idx = np.nonzero(np.isin(upg_ds.deal_seed, list(val_deals)))[0]
    train_anc_idx = np.nonzero(np.isin(anc_ds.deal_seed, list(train_deals)))[0]
    val_anc_idx = np.nonzero(np.isin(anc_ds.deal_seed, list(val_deals)))[0]
    if min(len(train_upg_idx), len(val_upg_idx), len(train_anc_idx), len(val_anc_idx)) == 0:
        raise RuntimeError(
            f"Empty split partition: train_upg={len(train_upg_idx)}, val_upg={len(val_upg_idx)}, "
            f"train_anc={len(train_anc_idx)}, val_anc={len(val_anc_idx)}"
        )

    print(
        f"[DISTILL UPGRADE EXIT] deals={len(all_deals)} (train={len(train_deals)}, val={len(val_deals)}) | "
        f"upg=(train={len(train_upg_idx):,}, val={len(val_upg_idx):,}) | "
        f"anc=(train={len(train_anc_idx):,}, val={len(val_anc_idx):,}) | anchor_mode={args.anchor_mode}",
        flush=True,
    )

    arms = _default_arms(args.include_scope_b, epochs=args.epochs, batch_size=args.batch_size)
    arm_results: dict[str, Any] = {}
    trained: list[tuple[DistillArm, Any, dict[str, Any]]] = []
    for idx_a, arm in enumerate(arms):
        mdl, met = train_single_arm(
            base_model,
            base_sd,
            arm,
            upg_ds,
            train_upg_idx,
            val_upg_idx,
            anc_ds,
            train_anc_idx,
            val_anc_idx,
            device,
            anchor_mode=args.anchor_mode,
            use_bf16=(not args.no_bf16),
            seed=args.seed + 1000 * (idx_a + 1),
        )
        arm_results[arm.name] = {"arm": asdict(arm), "metrics": met}
        trained.append((arm, mdl, met))
        print(
            f"[ARM {arm.name:24s}] dQ={met['val_dq_gain']:+.5f} (t_deal={met['paired_t_deal']:+.2f}, "
            f"p={met['paired_p_deal']:.4g}) | cf={100 * met['val_cf']:.2f}% "
            f"ov_cap={100 * met['val_ov_capture']:.1f}% | KL_anc={met['kl_non_upgrade']:.5f} "
            f"ab={100 * met['act_build_agree']:.2f}% turn={100 * met['turn_agree']:.2f}% | "
            f"G-E1={'PASS' if met['gate_g_e1_pass'] else 'FAIL'}",
            flush=True,
        )

    compliant = [item for item in trained if item[2]["safety_compliant"]]
    pool = compliant if compliant else trained
    win_arm, win_model, win_met = max(
        pool, key=lambda it: (it[2]["val_dq_gain"], it[2]["val_ev_gain_soft"])
    )

    out_ckpt_path = args.out_dir / f"m4_free5_exit_{win_arm.name}.pt"
    saved_ckpt: str | None = None
    reload_info: dict[str, Any] | None = None
    if win_met["gate_g_e1_pass"] or args.save_even_if_fail:
        reload_info = _save_and_verify_ckpt(
            args.base_ckpt, out_ckpt_path, win_model, win_arm, win_met, device
        )
        saved_ckpt = str(out_ckpt_path)

    summary = {
        "base_ckpt": str(args.base_ckpt),
        "data_dir": str(args.data_dir),
        "anchor_mode": args.anchor_mode,
        "split_seed": int(args.seed),
        "n_deals_train": len(train_deals),
        "n_deals_val": len(val_deals),
        "n_upg_train": int(len(train_upg_idx)),
        "n_upg_val": int(len(val_upg_idx)),
        "n_anc_train": int(len(train_anc_idx)),
        "n_anc_val": int(len(val_anc_idx)),
        "gates": {
            "min_val_dq_gain": GATE_MIN_VAL_DQ_GAIN,
            "min_paired_t_deal": GATE_MIN_PAIRED_T,
            "max_paired_p_deal": GATE_MAX_PAIRED_P,
            "min_val_cf": GATE_MIN_VAL_CF,
            "max_kl_non_upgrade": GATE_MAX_KL_NON_UPG,
            "min_act_build_agree": GATE_MIN_ACT_BUILD_AGREE,
            "min_turn_agree": GATE_MIN_TURN_AGREE,
        },
        "winner_arm": win_arm.name,
        "winner_metrics": win_met,
        "gate_g_e1_pass": bool(win_met["gate_g_e1_pass"]),
        "saved_ckpt": saved_ckpt,
        "reload_verify": reload_info,
        "arms": arm_results,
    }
    (args.out_dir / "distill_upgrade_exit_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[DISTILL DONE] winner={win_arm.name} dQ={win_met['val_dq_gain']:+.5f} "
        f"t_deal={win_met['paired_t_deal']:+.2f} cf={100 * win_met['val_cf']:.2f}% "
        f"G-E1={'PASS -> ' + str(saved_ckpt) if win_met['gate_g_e1_pass'] else 'FAIL (no ckpt promoted)'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
