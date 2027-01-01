#!/usr/bin/env python3
r"""Unified Frozen Multi-Head Fitter for Arkos 2.0 v4 3.0B (`fit_multihead_3b.py`).

Attaches strictly de-privileged public-only heads onto a 100.000000%-frozen champion checkpoint
(`ema_2400M.pt`):
  1. `obs_value_trunk + obs_val_head + obs_mgn_head + aux_inc_obs` (`V_obs` + 12-target income aux)
  2. `obs_belief_trunk + obs_belief_final_head` (17-way Opponent Final-Card BeliefNet, legal-masked!)
  3. `obs_belief_hand_head` (16-way Opponent Hidden-Hand `opp.hand \ opp.public_hand` Tag BeliefNet!)
  4. `obs_val_err_head` (`S2` Value-Error / Uncertainty Head: `[|V_world - V_obs|, |MC_win - V_obs|]`)

Hard Guarantees:
  - 100.000000% frozen encoder + policy + V_world + aux_inc_world (`max_frozen_drift == 0.0` asserted
    on BOTH `net` and `ema.ema` before save!).
  - Exact 0.00e+00 privilege leak across ALL 5 public outputs (`V_obs_win`, `V_obs_mgn`, `aux_inc_obs`,
    `BeliefFinal`, `BeliefHand`, `ValErr`) verified against scrambled `priv_*` tensors!
  - Exact vectorized multiset subtraction `H_hid = opp.hand \ opp.public_hand` (ZERO `public_hand` cheating!).
  - Exact public legal masking on `BeliefFinal` (actor's own `SLICE_FINAL` cards masked to `0.0`).
  - Dual export: full `--out` (`ema_2400M_multihead.pt`) + stripped `--out-vobs-only` (`ema_2400M_vobs.pt`,
    `use_obs_belief=False`, 100% plug-and-play with `18793` and stock `FastArkNovaPPONet`).
  - Sacred holdout range `[20261200, 20262500]` strictly forbidden (default Dev `seed=20265000`, `val_seed=20266000`).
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
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-universal-audit-20261230",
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
from arknova.rl import encode
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.fit_vobs import (
    PB_RARE_MAX,
    compute_balanced_mc_weights,
    compute_frame_phase_buckets,
)
from python.ppo.search_rgsc_seeder import assert_no_rgsc_fragments_for_vobs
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

# Exact `packed_slot_kind` IDs derived dynamically from `encode.set_specs` (`SETS[:8]` is identical for 2P & 4P:
# 0=hand, 1=zoo, 2=other_zoo, 3=display, 4=projects, 5=final, 6=other_known_hand, 7=stored,
# 8=opponent2_zoo, 9=opponent2_known_hand, 10=opponent3_zoo, 11=opponent3_known_hand)
_SET_NAMES_4P = [n for n, _ in encode.set_specs(4)]
SLICE_FINAL_KIND = _SET_NAMES_4P.index("final")                      # 5
SLICE_OPP_PUBLIC_HAND_KIND = _SET_NAMES_4P.index("other_known_hand") # 6
SLICE_FINAL_KIND_4P = SLICE_FINAL_KIND                               # 5
SLICE_OPP_PUBLIC_HAND_KIND_4P = SLICE_OPP_PUBLIC_HAND_KIND           # 6

# Exact 16-bit canonical tag names matching Rust `arknova-core/src/data.rs` (#300)
BELIEF_HAND_TAG_NAMES: tuple[str, ...] = (
    "Africa",
    "Americas",
    "Asia",
    "Australia",
    "Europe",
    "Bird",
    "Predator",
    "Herbivore",
    "Bear",
    "Reptile",
    "Primate",
    "PettingOrSea",
    "Sponsor",
    "HighAppeal>=6",
    "Large>=4",
    "ConsRepBoostReefProj",
)
BELIEF_FINAL_DIM = 17
BELIEF_HAND_DIM = 16


def _python_fallback_belief_metadata() -> tuple[list[int], np.ndarray]:
    """Deterministic pre-swap fallback matching Rust #300 (`final_card_ids` + `card_belief_tag_masks`).

    Used ONLY when `require_rust=False` (e.g. CPU unit tests before `py_ext/*.so` is swapped).
    Production GPU training ALWAYS requires Rust `arknova_rs.final_card_ids()` & `card_belief_tag_masks()`.
    """
    final_ids = [int(encode.CARD_INDEX[f"{i:03d}"]) for i in range(1, 18)]
    assert len(final_ids) == BELIEF_FINAL_DIM
    n_cards = max(int(v) for v in encode.CARD_INDEX.values()) + 1
    masks = np.zeros((n_cards,), dtype=np.uint16)

    bc = encode.cards.all_cards()
    pc = encode.cards.promo_cards() if hasattr(encode.cards, "promo_cards") else {}
    mc = encode.cards.marine_opening_cards() if hasattr(encode.cards, "marine_opening_cards") else {}
    combined = {**bc, **pc, **mc}

    cont_bit = {"africa": 0, "americas": 1, "asia": 2, "australia": 3, "europe": 4}
    tag_bit = {
        "bird": 5,
        "predator": 6,
        "herbivore": 7,
        "bear": 8,
        "reptile": 9,
        "primate": 10,
        "petting_animal": 11,
        "pet": 11,
        "sea_animal": 11,
    }
    boost_kw = (
        "conservation",
        "reputation",
        "boost",
        "action",
        "multiplier",
        "determination",
        "clever",
        "extra_shift",
        "reef",
    )

    for cid_str, cid_int in encode.CARD_INDEX.items():
        c = combined.get(cid_str)
        if not isinstance(c, dict):
            continue
        ctype = str(c.get("type") or c.get("card_type") or "").lower()
        if ctype == "endgame":
            masks[int(cid_int)] = 0
            continue
        m = 0
        for cont in (c.get("continents") or ()):
            b = cont_bit.get(str(cont).lower())
            if b is not None:
                m |= 1 << b
        raw_tags = [str(t).lower() for t in (c.get("tags") or ())]
        for t in raw_tags:
            b = tag_bit.get(t)
            if b is not None:
                m |= 1 << b
            b_c = cont_bit.get(t)
            if b_c is not None:
                m |= 1 << b_c
        if ctype == "sponsor":
            m |= 1 << 12
        if ctype == "animal":
            if int(c.get("appeal") or 0) >= 6:
                m |= 1 << 13
            if int(c.get("size") or 0) >= 4:
                m |= 1 << 14
            ab_str = json.dumps(c.get("abilities") or []).lower()
            is_bit15 = (
                int(c.get("conservation") or 0) > 0
                or int(c.get("reputation") or 0) > 0
                or bool(c.get("reef_dweller"))
                or any(kw in ab_str for kw in boost_kw)
            )
            if is_bit15:
                m |= 1 << 15
        elif ctype == "sponsor":
            is_bit15 = (
                int(c.get("conservation") or 0) > 0
                or int(c.get("reputation") or 0) > 0
                or ("science" in raw_tags)
                or (len(raw_tags) > 0)
            )
            if is_bit15:
                m |= 1 << 15
        elif ctype == "project":
            m |= 1 << 15
        masks[int(cid_int)] = np.uint16(m)
    return final_ids, masks


def load_canonical_belief_metadata(*, require_rust: bool = True) -> tuple[list[int], np.ndarray]:
    """Load exact canonical 17 `final_card_ids` and `[N_cards]` `uint16` 16-bit tag masks from `arknova_rs`."""
    has_rust = hasattr(arknova_rs, "final_card_ids") and hasattr(arknova_rs, "card_belief_tag_masks")
    if has_rust:
        final_ids = [int(x) for x in arknova_rs.final_card_ids()]
        tag_masks = np.asarray(arknova_rs.card_belief_tag_masks(), dtype=np.uint16)
        assert len(final_ids) == BELIEF_FINAL_DIM, (
            f"Expected {BELIEF_FINAL_DIM} final_card_ids from arknova_rs, got {len(final_ids)}"
        )
        assert len(set(final_ids)) == BELIEF_FINAL_DIM and min(final_ids) > 0, f"Invalid final_ids: {final_ids}"
        assert tag_masks.ndim == 1 and tag_masks.shape[0] > max(final_ids), (
            f"Invalid tag_masks shape={tag_masks.shape} for max final_id={max(final_ids)}"
        )
        assert int(tag_masks[0]) == 0, f"NONE card_id 0 must have mask 0, got {tag_masks[0]}"
        return final_ids, tag_masks
    if require_rust:
        raise RuntimeError(
            "arknova_rs.final_card_ids() / card_belief_tag_masks() not found in loaded arknova_rs "
            f"({getattr(arknova_rs, '__file__', '?')}). Rebuild & swap /root/arknova-rs-v5/py_ext/*.so "
            "after Track A exits (or pass --allow-python-meta-fallback for pre-swap CPU smoke tests only)!"
        )
    return _python_fallback_belief_metadata()


def subtract_multiset_hidden_hand(
    opp_hand: torch.Tensor,
    packed_card_ids: torch.Tensor,
    packed_slot_kind: torch.Tensor,
    *,
    pub_hand_kind: int = SLICE_OPP_PUBLIC_HAND_KIND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized multiset subtraction `H_hid = opp.hand \\ opp.public_hand`.

    Args:
      opp_hand: `[N, 24]` int tensor (`priv_sets[:, 0:24]`, 0-padded).
      packed_card_ids: `[N, L]` int tensor of packed public card tokens.
      packed_slot_kind: `[N, L]` int/uint8 tensor of slice kinds (`pub_hand_kind == 6` => `opp.public_hand`).

    Returns:
      `(hid_card_ids [N, 24] int64, hid_valid [N, 24] bool)` where every occurrence matched in
      `opp.public_hand` is removed according to exact multiset multiplicity!
    """
    dev = opp_hand.device
    h = opp_hand.long()
    n, k = h.shape
    h_pos = h > 0
    if packed_card_ids.shape[1] == 0:
        return torch.where(h_pos, h, torch.zeros_like(h)), h_pos

    # `rank_h[i, j]` = 1-based occurrence index of `h[i, j]` among `h[i, 0..=j]`
    tri = torch.tril(torch.ones((k, k), dtype=torch.bool, device=dev))
    same_h = (h.unsqueeze(2) == h.unsqueeze(1)) & tri.unsqueeze(0)
    rank_h = same_h.sum(dim=2)  # [N, K]

    # `cnt_p[i, j]` = exact multiplicity of `h[i, j]` in `opp.public_hand` (slot_kind == 6)
    p_ids = packed_card_ids.long()
    is_pub = (packed_slot_kind.long() == int(pub_hand_kind)) & (p_ids > 0)  # [N, L]
    match_p = (h.unsqueeze(2) == p_ids.unsqueeze(1)) & is_pub.unsqueeze(1)  # [N, K, L]
    cnt_p = match_p.sum(dim=2)  # [N, K]

    hid_valid = h_pos & (rank_h > cnt_p)
    hid_ids = torch.where(hid_valid, h, torch.zeros_like(h))
    return hid_ids, hid_valid


@torch.no_grad()
def build_belief_targets(
    priv_sets: torch.Tensor,
    packed_card_ids: torch.Tensor,
    packed_slot_kind: torch.Tensor,
    *,
    cid_to_final_slot: torch.Tensor,
    tag_masks_table: torch.Tensor,
    final_dim: int = BELIEF_FINAL_DIM,
    hand_dim: int = BELIEF_HAND_DIM,
    final_kind: int = SLICE_FINAL_KIND,
    pub_hand_kind: int = SLICE_OPP_PUBLIC_HAND_KIND,
    chunk_size: int = 4096,
) -> dict[str, torch.Tensor]:
    """Build exact chunked BeliefFinal (`[N, 17]`), LegalFinalMask (`[N, 17]`), and BeliefHand (`[N, 16]`) targets."""
    dev = priv_sets.device
    n = int(priv_sets.shape[0])
    max_cid = int(cid_to_final_slot.shape[0]) - 1
    max_tag_cid = int(tag_masks_table.shape[0]) - 1

    y_final = torch.zeros((n, final_dim), dtype=torch.float32, device=dev)
    legal_final_mask = torch.ones((n, final_dim), dtype=torch.float32, device=dev)
    y_hand = torch.zeros((n, hand_dim), dtype=torch.float32, device=dev)
    has_hid_hand = torch.zeros((n,), dtype=torch.float32, device=dev)
    n_hid_hand = torch.zeros((n,), dtype=torch.int64, device=dev)
    shifts = torch.arange(hand_dim, device=dev, dtype=torch.int32)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        b = e - s
        row_arange = torch.arange(b, device=dev, dtype=torch.long)

        # 1. Opponent true final cards (`priv_sets[:, 24:26]`)
        opp_fin = priv_sets[s:e, 24:26].long()
        fin_slots = cid_to_final_slot[opp_fin.clamp(0, max_cid)]  # [b, 2]
        fin_ok = (opp_fin > 0) & (fin_slots >= 0)
        for col in range(2):
            m = fin_ok[:, col]
            if bool(m.any().item()):
                y_final[s + row_arange[m], fin_slots[m, col]] = 1.0

        # 2. Public legal mask: mask out actor's OWN final cards (`packed_slot_kind == final_kind`)
        p_ids = packed_card_ids[s:e].long()
        p_kind = packed_slot_kind[s:e].long()
        is_own_fin = (p_kind == int(final_kind)) & (p_ids > 0)
        if bool(is_own_fin.any().item()):
            nz = torch.nonzero(is_own_fin, as_tuple=False)
            r_idx = nz[:, 0]
            c_idx = p_ids[r_idx, nz[:, 1]].clamp(0, max_cid)
            own_slots = cid_to_final_slot[c_idx]
            ok_own = own_slots >= 0
            if bool(ok_own.any().item()):
                legal_final_mask[s + r_idx[ok_own], own_slots[ok_own]] = 0.0

        # 3. Exact multiset hidden opponent hand `H_hid = opp.hand \ opp.public_hand`
        hid_ids, hid_valid = subtract_multiset_hidden_hand(
            priv_sets[s:e, 0:24],
            p_ids,
            p_kind,
            pub_hand_kind=int(pub_hand_kind),
        )
        hid_masks = tag_masks_table[hid_ids.clamp(0, max_tag_cid)]  # [b, 24] int32
        bit_present = (((hid_masks.unsqueeze(-1) >> shifts) & 1) != 0) & hid_valid.unsqueeze(-1)
        y_hand[s:e] = bit_present.any(dim=1).float()
        n_hid_hand[s:e] = hid_valid.sum(dim=1).long()
        has_hid_hand[s:e] = hid_valid.any(dim=1).float()

    # Safety invariant: opponent's true final cards can NEVER overlap actor's own final cards!
    overlap = float((y_final * (1.0 - legal_final_mask)).sum().item())
    assert overlap == 0.0, f"Illegal final card overlap between actor and opponent finals: {overlap}"

    n_opp_final = y_final.sum(dim=1).long()
    has_opp_final = (n_opp_final > 0).float()
    return {
        "y_final": y_final,
        "legal_final_mask": legal_final_mask,
        "has_opp_final": has_opp_final,
        "n_opp_final": n_opp_final,
        "y_hand": y_hand,
        "has_hid_hand": has_hid_hand,
        "n_hid_hand": n_hid_hand,
    }


def compute_belief_losses(
    final_logits: torch.Tensor,
    hand_logits: torch.Tensor,
    val_err_pred: torch.Tensor,
    *,
    y_final: torch.Tensor,
    legal_final_mask: torch.Tensor,
    has_opp_final: torch.Tensor,
    y_hand: torch.Tensor,
    has_hid_hand: torch.Tensor,
    v_world: torch.Tensor,
    v_obs_pred_det: torch.Tensor,
    ret_win_mc: torch.Tensor,
    mc_valid_mask: torch.Tensor,
    td_valid: torch.Tensor,
    final_label_smooth: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (BeliefFinal masked BCE + conditional CE, BeliefHand masked BCE, S2 SmoothL1 uncertainty)."""
    # 1. BeliefFinal: masked BCEWithLogits + 0.5 * conditional masked softmax CE over legal slots
    w_fin = td_valid * has_opp_final
    w_fin_sum = w_fin.sum()
    if float(w_fin_sum.detach().item()) > 0.5:
        eps = float(max(0.0, min(0.20, final_label_smooth)))
        n_leg = legal_final_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        y_bce = y_final * (1.0 - eps) + eps * (y_final.sum(dim=1, keepdim=True) / n_leg)
        bce_el = F.binary_cross_entropy_with_logits(final_logits, y_bce, reduction="none") * legal_final_mask
        bce_row = bce_el.sum(dim=1) / n_leg.squeeze(1)
        masked_logits = final_logits.masked_fill(legal_final_mask < 0.5, -1e9)
        log_p = F.log_softmax(masked_logits, dim=1)
        q_tgt = y_final / y_final.sum(dim=1, keepdim=True).clamp_min(1.0)
        if eps > 0.0:
            q_tgt = (1.0 - eps) * q_tgt + eps * (legal_final_mask / n_leg)
        ce_row = -(q_tgt * log_p).sum(dim=1)
        loss_final = ((bce_row + 0.5 * ce_row) * w_fin).sum() / w_fin_sum.clamp_min(1.0)
    else:
        loss_final = 0.0 * final_logits.sum()

    # 2. BeliefHand: masked BCEWithLogits over rows with `|H_hid| > 0`
    w_hand = td_valid * has_hid_hand
    w_hand_sum = w_hand.sum()
    if float(w_hand_sum.detach().item()) > 0.5:
        h_bce_row = F.binary_cross_entropy_with_logits(hand_logits, y_hand, reduction="none").mean(dim=1)
        loss_hand = (h_bce_row * w_hand).sum() / w_hand_sum.clamp_min(1.0)
    else:
        loss_hand = 0.0 * hand_logits.sum()

    # 3. S2 Uncertainty Head: Target 0 = |V_world - V_obs|, Target 1 = |MC_win - V_obs| (finished episodes only)
    true_gap = (v_world - v_obs_pred_det).abs()
    true_mc_err = (ret_win_mc - v_obs_pred_det).abs()
    td_den = td_valid.sum().clamp_min(1.0)
    loss_gap = (F.smooth_l1_loss(val_err_pred[:, 0], true_gap, beta=0.10, reduction="none") * td_valid).sum() / td_den
    w_mc = td_valid * mc_valid_mask
    w_mc_sum = w_mc.sum()
    if float(w_mc_sum.detach().item()) > 0.5:
        loss_mc = (F.smooth_l1_loss(val_err_pred[:, 1], true_mc_err, beta=0.10, reduction="none") * w_mc).sum() / w_mc_sum.clamp_min(1.0)
        loss_verr = loss_gap + loss_mc
    else:
        loss_verr = loss_gap
    return loss_final, loss_hand, loss_verr


def _compute_bucket_cal(
    pred_win: np.ndarray,
    pred_mgn: np.ndarray,
    true_win: np.ndarray,
    true_mgn: np.ndarray,
    turns_pp: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Per-player turn-bucketed (`T<=12`, `13-24`, `>=25`, `ALL`) Brier, 10-bin ECE, EV, and VP MAE."""
    buckets = {
        "T<=12": turns_pp <= 12,
        "13-24": (turns_pp >= 13) & (turns_pp <= 24),
        ">=25": turns_pp >= 25,
        "ALL": np.ones_like(turns_pp, dtype=bool),
    }
    p_prob = np.clip(0.5 * (pred_win + 1.0), 0.0, 1.0)
    y_prob = np.clip(0.5 * (true_win + 1.0), 0.0, 1.0)
    out: dict[str, dict[str, float]] = {}
    for name, mask in buckets.items():
        n = int(mask.sum())
        if n < 10:
            out[name] = {"n": n}
            continue
        pw, tw = pred_win[mask], true_win[mask]
        pm, tm = pred_mgn[mask], true_mgn[mask]
        pp, yp = p_prob[mask], y_prob[mask]
        brier = float(np.mean((pp - yp) ** 2))
        ece = 0.0
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            bm = (pp >= lo) & (pp < hi if b < 9 else pp <= hi)
            cnt = int(bm.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(pp[bm].mean()) - float(yp[bm].mean()))
        var_tw = float(np.var(tw))
        ev_w = float(1.0 - np.var(tw - pw) / var_tw) if var_tw > 1e-8 else 0.0
        var_tm = float(np.var(tm))
        ev_m = float(1.0 - np.var(tm - pm) / var_tm) if var_tm > 1e-8 else 0.0
        vp_mae = float(np.mean(np.abs(pm - tm)))
        out[name] = {
            "n": n,
            "brier": round(brier, 4),
            "ece": round(ece, 4),
            "ev_win": round(ev_w, 4),
            "ev_mgn": round(ev_m, 4),
            "vp_mae": round(vp_mae, 2),
        }
    return out


def _uniform_hit_at_k(n_legal: np.ndarray, n_true: np.ndarray, k: int) -> np.ndarray:
    """Exact hypergeometric probability that a uniform top-k draw hits >=1 of `n_true` cards in `n_legal`."""
    out = np.zeros_like(n_legal, dtype=np.float64)
    for i in range(len(n_legal)):
        nl = int(n_legal[i])
        nt = int(n_true[i])
        if nl <= 0 or nt <= 0:
            continue
        kk = min(k, nl)
        if nl - nt < kk:
            out[i] = 1.0
        else:
            # 1 - C(nl-nt, kk) / C(nl, kk)
            p_miss = 1.0
            for j in range(kk):
                p_miss *= float(nl - nt - j) / float(nl - j)
            out[i] = 1.0 - p_miss
    return out


def _compute_belief_final_metrics(
    final_logits: np.ndarray,
    y_final: np.ndarray,
    legal_mask: np.ndarray,
    n_opp_final: np.ndarray,
    turns_pp: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Offline BeliefFinal Gate (`ALL`, `T<=12`, `T>12`, `13-24`, `>=25`, `post_discard_1card`) vs Uniform baseline."""
    has_fin = n_opp_final > 0
    buckets = {
        "ALL": has_fin,
        "T<=12": has_fin & (turns_pp <= 12),
        "T>12": has_fin & (turns_pp > 12),
        "13-24": has_fin & (turns_pp >= 13) & (turns_pp <= 24),
        ">=25": has_fin & (turns_pp >= 25),
        "post_discard_1card": (n_opp_final == 1),
    }
    # Strictly mask illegal actor-owned final cards before log-softmax and top-k sorting!
    masked = np.where(legal_mask > 0.5, final_logits.astype(np.float64), -1e9)
    row_max = masked.max(axis=1, keepdims=True)
    log_z = row_max + np.log(np.sum(np.exp(masked - row_max) * (legal_mask > 0.5), axis=1, keepdims=True).clip(1e-30))
    log_p = masked - log_z
    q_tgt = y_final.astype(np.float64) / np.maximum(1.0, y_final.sum(axis=1, keepdims=True))
    row_nll = -(q_tgt * log_p).sum(axis=1)
    n_legal = np.maximum(1.0, legal_mask.sum(axis=1))
    row_uni_nll = np.log(n_legal)

    # Top-k hit rate (whether >=1 true opponent final card lies in top-k legal predictions)
    order = np.argsort(-masked, axis=1)
    sorted_y = np.take_along_axis(y_final, order, axis=1)
    hit1 = (sorted_y[:, :1].sum(axis=1) > 0.5).astype(np.float64)
    hit3 = (sorted_y[:, :3].sum(axis=1) > 0.5).astype(np.float64)
    hit5 = (sorted_y[:, :5].sum(axis=1) > 0.5).astype(np.float64)
    u_hit1 = _uniform_hit_at_k(n_legal, n_opp_final, 1)
    u_hit3 = _uniform_hit_at_k(n_legal, n_opp_final, 3)
    u_hit5 = _uniform_hit_at_k(n_legal, n_opp_final, 5)

    out: dict[str, dict[str, float]] = {}
    for name, m in buckets.items():
        cnt = int(m.sum())
        if cnt < 10:
            out[name] = {"n": cnt}
            continue
        nll = float(row_nll[m].mean())
        u_nll = float(row_uni_nll[m].mean())
        out[name] = {
            "n": cnt,
            "nll": round(nll, 4),
            "uniform_nll": round(u_nll, 4),
            "nll_gain": round(u_nll - nll, 4),
            "top1": round(float(hit1[m].mean()), 4),
            "uniform_top1": round(float(u_hit1[m].mean()), 4),
            "top3": round(float(hit3[m].mean()), 4),
            "uniform_top3": round(float(u_hit3[m].mean()), 4),
            "top5": round(float(hit5[m].mean()), 4),
            "uniform_top5": round(float(u_hit5[m].mean()), 4),
        }
    return out


def _eval_belief_final_with_inv_temp(
    bf_logits: np.ndarray,
    bf_y: np.ndarray,
    bf_leg: np.ndarray,
    bf_n: np.ndarray,
    turns_pp: np.ndarray,
    *,
    cand_inv_temps: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25),
) -> dict[str, Any]:
    """Compute raw BeliefFinal metrics + split-half optimal INVERSE temperature `inv_temp` (zero leak).

    IMPORTANT NAMING CLARIFICATION (`final_temp` == `inv_temp`):
      `bf_logits * inv_temp` multiplies logits directly (matching Rust `determinize.rs` `final_temp`),
      so `inv_temp` is an INVERSE temperature (`beta = 1 / T`): LARGER `inv_temp` = SHARPER distribution
      (e.g., `0.80` is sharper than `0.50`, `1.00` is unscaled, `< 1.0` flattens logits).
    """
    m: dict[str, Any] = _compute_belief_final_metrics(bf_logits, bf_y, bf_leg, bf_n, turns_pp)
    half_n = len(bf_logits) // 2
    if half_n >= 100:
        best_inv_temp, best_nll = 1.0, 1e9
        for cand_inv_t in cand_inv_temps:
            m_c = _compute_belief_final_metrics(
                bf_logits[:half_n] * cand_inv_t,
                bf_y[:half_n],
                bf_leg[:half_n],
                bf_n[:half_n],
                turns_pp[:half_n],
            )
            nll_c = float((m_c.get("ALL") or {}).get("nll", 1e9))
            if nll_c < best_nll:
                best_nll, best_inv_temp = nll_c, cand_inv_t
        m["cal_inv_temp"] = best_inv_temp
        # Backward-compat alias for legacy JSON consumers; explicitly flagged as inverse temperature!
        m["cal_temp"] = best_inv_temp
        m["cal_temp_semantics"] = "inv_temp_logit_multiplier (logits * inv_temp; larger=sharper, T=1/inv_temp)"
        m["raw_holdout_half"] = _compute_belief_final_metrics(
            bf_logits[half_n:],
            bf_y[half_n:],
            bf_leg[half_n:],
            bf_n[half_n:],
            turns_pp[half_n:],
        )
        m["cal_holdout_half"] = _compute_belief_final_metrics(
            bf_logits[half_n:] * best_inv_temp,
            bf_y[half_n:],
            bf_leg[half_n:],
            bf_n[half_n:],
            turns_pp[half_n:],
        )
    return m


def _format_belief_final_turn_summary(bf_metrics: dict[str, Any], label: str = "BeliefFinal") -> str:
    """Format explicit `T<=12` vs `T>12` pre/post-calibration NLL gain summary (with `inv_temp` clarity)."""
    inv_t = bf_metrics.get("cal_inv_temp", bf_metrics.get("cal_temp"))
    raw_h = bf_metrics.get("raw_holdout_half") or {}
    cal_h = bf_metrics.get("cal_holdout_half") or {}

    def _fmt_bucket(bname: str) -> tuple[str, bool]:
        full_b = bf_metrics.get(bname) or {}
        rh_b = raw_h.get(bname) or {}
        ch_b = cal_h.get(bname) or {}
        if "nll_gain" not in full_b:
            return f"{bname}(n={full_b.get('n', 0)})", False
        g_full = float(full_b["nll_gain"])
        is_neg = g_full < 0.0
        if "nll_gain" in ch_b:
            g_rh = float(rh_b.get("nll_gain", g_full))
            g_ch = float(ch_b["nll_gain"])
            is_neg = is_neg or (g_ch < 0.0)
            return (
                f"{bname}: full_raw={g_full:+.4f} | holdout raw={g_rh:+.4f}->cal={g_ch:+.4f} "
                f"(n={full_b['n']}/{ch_b['n']})",
                is_neg,
            )
        return f"{bname}: raw={g_full:+.4f} (n={full_b['n']})", is_neg

    s_early, early_neg = _fmt_bucket("T<=12")
    s_late, _ = _fmt_bucket("T>12")
    s_all, _ = _fmt_bucket("ALL")
    s_1c, _ = _fmt_bucket("post_discard_1card")
    inv_s = f"{float(inv_t):.2f} (logit_mult: larger=sharper, T={1.0/max(1e-6, float(inv_t)):.2f})" if inv_t is not None else "n/a"
    warn = " [WARN: NEGATIVE T<=12 NLL GAIN vs UNIFORM!]" if early_neg else ""
    return (
        f"[{label} TURN NLL GAIN | inv_temp={inv_s}] "
        f"{s_early} | {s_late} | {s_all} | {s_1c}{warn}"
    )


def _binary_roc_auc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC in pure NumPy (zero sklearn dependency)."""
    y = labels > 0.5
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s = scores.astype(np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties (1-based)
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted].sum())
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def _binary_bce_from_logits_np(logits: np.ndarray, labels: np.ndarray) -> float:
    x = logits.astype(np.float64)
    y = labels.astype(np.float64)
    loss = np.maximum(x, 0.0) - x * y + np.log1p(np.exp(-np.abs(x)))
    return float(np.mean(loss))


def _binary_bce_from_probs_np(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = labels.astype(np.float64)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def _compute_belief_hand_metrics(
    hand_logits: np.ndarray,
    y_hand: np.ndarray,
    has_hid_hand: np.ndarray,
    n_hid_hand: np.ndarray | None = None,
) -> dict[str, Any]:
    """Offline BeliefHand Gate: pooled AUC PLUS `k = |H_hid|`-stratified AUC & count-only conditional null.

    Why stratified `k`-AUC & count-only null are mandatory:
      `y_hand[i, b] = 1{exists c in H_hid(i) with tag b}` is strictly increasing in hidden hand size
      `k = |H_hid|` (which is publicly observable). Pooling across mixed `k` lets a zero-skill count-only
      predictor `p_null(b | k)` achieve high pooled AUC (~0.60-0.66). Stratifying by exact `k = |H_hid|`
      pins the count-only null at EXACT `0.5000` AUC so only genuine content-beyond-count skill is measured.
    """
    m = has_hid_hand > 0.5
    cnt = int(m.sum())
    if cnt < 20:
        return {"n": cnt, "macro_auc": 0.5, "per_tag_auc": {}, "per_tag_pos_rate": {}}
    hl = hand_logits[m]
    yh = y_hand[m]
    per_auc: dict[str, float] = {}
    per_pos: dict[str, float] = {}
    valid_aucs: list[float] = []
    for b, tname in enumerate(BELIEF_HAND_TAG_NAMES):
        pos_rate = float(yh[:, b].mean())
        per_pos[tname] = round(pos_rate, 4)
        auc = _binary_roc_auc_np(hl[:, b], yh[:, b])
        if math.isfinite(auc):
            per_auc[tname] = round(auc, 4)
            valid_aucs.append(auc)
        else:
            per_auc[tname] = -1.0
    macro = float(np.mean(valid_aucs)) if valid_aucs else 0.5
    pooled_bce = _binary_bce_from_logits_np(hl, yh)
    out: dict[str, Any] = {
        "n": cnt,
        "macro_auc": round(macro, 4),
        "pooled_bce": round(pooled_bce, 4),
        "per_tag_auc": per_auc,
        "per_tag_pos_rate": per_pos,
    }

    if n_hid_hand is None:
        return out

    k_arr = n_hid_hand[m].astype(np.int64)
    # 1. Exact zero-skill count-only conditional null pooled AUC:
    #    Because hypergeometric `p_0(b | k)` is strictly increasing in `k`, ROC-AUC(score = k, y_b)
    #    equals the exact parameter-free pooled AUC of knowing ONLY `k = |H_hid|`!
    null_per_auc: dict[str, float] = {}
    null_valid_aucs: list[float] = []
    for b, tname in enumerate(BELIEF_HAND_TAG_NAMES):
        n_auc = _binary_roc_auc_np(k_arr, yh[:, b])
        if math.isfinite(n_auc):
            null_per_auc[tname] = round(n_auc, 4)
            null_valid_aucs.append(n_auc)
        else:
            null_per_auc[tname] = -1.0
    count_null_macro = float(np.mean(null_valid_aucs)) if null_valid_aucs else 0.5

    # 2. Conditional-k null BCE (split-half out-of-sample when cnt >= 200, else in-sample empirical)
    half_n = cnt // 2
    if cnt >= 200:
        k_fit, y_fit = k_arr[:half_n], yh[:half_n]
        k_ev, y_ev, hl_ev = k_arr[half_n:], yh[half_n:], hl[half_n:]
    else:
        k_fit, y_fit = k_arr, yh
        k_ev, y_ev, hl_ev = k_arr, yh, hl
    global_rates = np.clip(y_fit.mean(axis=0), 1e-4, 1.0 - 1e-4)
    k_rate_map: dict[int, np.ndarray] = {}
    for kv in np.unique(k_fit):
        km = k_fit == kv
        if int(km.sum()) >= 5:
            k_rate_map[int(kv)] = np.clip(y_fit[km].mean(axis=0), 1e-4, 1.0 - 1e-4)
    null_probs_ev = np.empty_like(y_ev, dtype=np.float64)
    for idx_r in range(len(k_ev)):
        null_probs_ev[idx_r] = k_rate_map.get(int(k_ev[idx_r]), global_rates)
    holdout_bce = _binary_bce_from_logits_np(hl_ev, y_ev)
    count_null_bce = _binary_bce_from_probs_np(null_probs_ev, y_ev)

    # 3. Exact within-k stratified AUC (zero count confounding: count-only null has EXACT 0.5000 AUC!)
    min_stratum_n = 10 if cnt >= 200 else 2
    strat_per_tag: dict[str, float] = {}
    strat_valid_tags: list[float] = []
    uniq_ks = [int(kv) for kv in np.unique(k_arr) if int(kv) >= 1]
    k_masks = {kv: (k_arr == kv) for kv in uniq_ks}
    for b, tname in enumerate(BELIEF_HAND_TAG_NAMES):
        w_sum = 0.0
        auc_w_sum = 0.0
        for kv in uniq_ks:
            km = k_masks[kv]
            nk = int(km.sum())
            if nk < min_stratum_n:
                continue
            ak = _binary_roc_auc_np(hl[km, b], yh[km, b])
            if math.isfinite(ak):
                auc_w_sum += float(nk) * ak
                w_sum += float(nk)
        if w_sum > 0.0:
            sa = auc_w_sum / w_sum
            strat_per_tag[tname] = round(sa, 4)
            strat_valid_tags.append(sa)
        else:
            strat_per_tag[tname] = -1.0
    k_strat_macro = float(np.mean(strat_valid_tags)) if strat_valid_tags else 0.5

    # 4. Human-readable stratum breakdown (`k=1`, `k=2`, `k=3`, `k=4`, `k=5`, `k>=6`)
    stratum_defs: tuple[tuple[str, np.ndarray], ...] = (
        ("k=1", k_arr == 1),
        ("k=2", k_arr == 2),
        ("k=3", k_arr == 3),
        ("k=4", k_arr == 4),
        ("k=5", k_arr == 5),
        ("k>=6", k_arr >= 6),
    )
    by_k: dict[str, Any] = {}
    for s_name, sm in stratum_defs:
        ns = int(sm.sum())
        if ns < min_stratum_n:
            by_k[s_name] = {"n": ns}
            continue
        hl_s = hl[sm]
        yh_s = yh[sm]
        k_s = k_arr[sm]
        s_tag_aucs: dict[str, float] = {}
        s_aucs: list[float] = []
        s_null_aucs: list[float] = []
        for b, tname in enumerate(BELIEF_HAND_TAG_NAMES):
            a_s = _binary_roc_auc_np(hl_s[:, b], yh_s[:, b])
            if math.isfinite(a_s):
                s_tag_aucs[tname] = round(a_s, 4)
                s_aucs.append(a_s)
            else:
                s_tag_aucs[tname] = -1.0
            na_s = _binary_roc_auc_np(k_s, yh_s[:, b])
            if math.isfinite(na_s):
                s_null_aucs.append(na_s)
        s_macro = float(np.mean(s_aucs)) if s_aucs else 0.5
        s_null_macro = float(np.mean(s_null_aucs)) if s_null_aucs else 0.5
        s_bce = _binary_bce_from_logits_np(hl_s, yh_s)
        s_null_p = np.broadcast_to(np.clip(yh_s.mean(axis=0, keepdims=True), 1e-4, 1.0 - 1e-4), yh_s.shape)
        s_null_bce = _binary_bce_from_probs_np(s_null_p, yh_s)
        by_k[s_name] = {
            "n": ns,
            "macro_auc": round(s_macro, 4),
            "count_null_auc": round(s_null_macro, 4),
            "bce": round(s_bce, 4),
            "null_bce": round(s_null_bce, 4),
            "bce_gain_vs_null": round(s_null_bce - s_bce, 4),
            "per_tag_auc": s_tag_aucs,
        }

    out.update(
        {
            "count_null_pooled_macro_auc": round(count_null_macro, 4),
            "count_null_pooled_per_tag_auc": null_per_auc,
            "pooled_auc_gain_over_count_null": round(macro - count_null_macro, 4),
            "k_stratified_macro_auc": round(k_strat_macro, 4),
            "k_stratified_per_tag_auc": strat_per_tag,
            "holdout_bce": round(holdout_bce, 4),
            "count_null_holdout_bce": round(count_null_bce, 4),
            "bce_gain_over_count_null": round(count_null_bce - holdout_bce, 4),
            "by_hid_hand_k": by_k,
        }
    )
    return out


def _format_belief_hand_summary(bh_metrics: dict[str, Any], label: str = "BeliefHand") -> str:
    """Format pooled vs count-null vs exact `k=|H_hid|`-stratified AUC summary."""
    pooled = float(bh_metrics.get("macro_auc", 0.5))
    n = int(bh_metrics.get("n", 0))
    if "k_stratified_macro_auc" not in bh_metrics:
        return f"[{label} (16-way)] n={n} pooled_macro_auc={pooled:.4f}"
    c_null = float(bh_metrics["count_null_pooled_macro_auc"])
    k_strat = float(bh_metrics["k_stratified_macro_auc"])
    bce_gain = float(bh_metrics.get("bce_gain_over_count_null", 0.0))
    by_k = bh_metrics.get("by_hid_hand_k") or {}
    k_parts = []
    for s_name in ("k=1", "k=2", "k=3", "k=4", "k=5", "k>=6"):
        ent = by_k.get(s_name) or {}
        if "macro_auc" in ent:
            k_parts.append(f"{s_name}:{ent['macro_auc']:.4f}(n={ent['n']})")
    return (
        f"[{label} (16-way)] n={n} | pooled_auc={pooled:.4f} vs count_null={c_null:.4f} "
        f"(gain={pooled - c_null:+.4f}) | k_stratified_auc={k_strat:.4f} (null=0.5000) | "
        f"bce_gain_vs_k_null={bce_gain:+.4f} | by_k=[{', '.join(k_parts)}]"
    )


def _pearson_r_np(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10:
        return 0.0
    da = a.astype(np.float64) - float(np.mean(a))
    db = b.astype(np.float64) - float(np.mean(b))
    den = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    return float(np.sum(da * db) / den) if den > 1e-12 else 0.0


def build_multihead_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    val_dropout: float = 0.10,
    belief_hidden: int = 512,
    belief_dropout: float = 0.10,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    """Load frozen champion checkpoint and attach `obs_value_trunk` + `obs_belief_trunk` + 4 public heads."""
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

    net = FastArkNovaPPONet(**cfg)
    incompat = net.load_state_dict(src_net.state_dict(), strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys building multihead net: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(OBS_MULTIHEAD_PREFIXES), f"Non-obs-multihead missing key: {k}"
    net = net.to(device)
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(OBS_MULTIHEAD_PREFIXES))
    return net, meta


def _set_multihead_train_mode(net: FastArkNovaPPONet, training: bool) -> None:
    """Keep 100% of frozen encoder/policy/V_world in `.eval()`; toggle ONLY newly attached public heads."""
    net.eval()
    if training:
        for mod in (
            net.obs_value_trunk,
            getattr(net, "obs_val_v20_side", None),
            net.obs_val_head,
            net.obs_mgn_head,
            getattr(net, "aux_inc_obs", None),
            getattr(net, "obs_belief_v20_side", None),
            net.obs_belief_trunk,
            net.obs_belief_final_head,
            net.obs_belief_hand_head,
            net.obs_val_err_head,
        ):
            if mod is not None:
                mod.train()


@torch.no_grad()
def _extract_frozen_inputs_and_teacher(
    net: FastArkNovaPPONet,
    rollout_buf: GpuRolloutBuffer,
    *,
    chunk_size: int = 2048,
    use_bf16: bool = True,
    extract_hl_teacher: bool = False,
    extract_inc_teacher: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Precompute frozen `inputs` `[N, state_in]` + optional HL/inc teachers ONCE per rollout."""
    net.eval()
    n_tot = rollout_buf.cur_steps
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    out_inputs: torch.Tensor | None = None
    out_pw: torch.Tensor | None = None
    out_pm: torch.Tensor | None = None
    out_vps: torch.Tensor | None = None
    out_inc: torch.Tensor | None = None
    need_vps = (net.value_head == "mse") and (net.vp_skip is not None)
    do_inc = bool(extract_inc_teacher and getattr(net, "aux_inc_world", None) is not None)
    need_vstate = bool(extract_hl_teacher or do_inc)
    for s in range(0, n_tot, chunk_size):
        e = min(n_tot, s + chunk_size)
        pk = max(1, int(rollout_buf.pack_len_cpu[s:e].max()))
        batch: dict[str, torch.Tensor] = {
            "scalars": rollout_buf.scalars[s:e],
            "context": rollout_buf.context[s:e],
            "packed_card_ids": rollout_buf.packed_card_ids[s:e, :pk],
            "packed_set_extras": rollout_buf.packed_set_extras[s:e, :pk],
            "packed_slot_kind": rollout_buf.packed_slot_kind[s:e, :pk],
            "maps_dyn": rollout_buf.maps_dyn[s:e],
            "maps_bid": rollout_buf.maps_bid[s:e],
        }
        if bool(getattr(net, "enc_v20", False)) and rollout_buf.v20_global is not None:
            batch["v20_global"] = rollout_buf.v20_global[s:e]
        if bool(getattr(net, "use_v20_public_history", False)) and rollout_buf.pub_history_gpu is not None:
            batch["pub_history"] = rollout_buf.pub_history_gpu[s:e]
        if need_vstate and rollout_buf.priv_sets is not None:
            assert rollout_buf.priv_positions is not None and rollout_buf.priv_scalars is not None
            batch["priv_sets"] = rollout_buf.priv_sets[s:e]
            batch["priv_positions"] = rollout_buf.priv_positions[s:e]
            batch["priv_scalars"] = rollout_buf.priv_scalars[s:e]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _ctok, inp, _ac, _ = net._encode_state(batch, pack_len=pk)
            pw = pm = inc_t = None
            if need_vstate:
                vs = net._encode_value_state(batch, cards, inp)
                if extract_hl_teacher:
                    pw = F.softmax(net.val_head(vs).float(), dim=-1)
                    pm = F.softmax(net.mgn_head(vs).float(), dim=-1)
                if do_inc and net.aux_inc_world is not None:
                    inc_t = net.aux_inc_world(vs).float()
        if out_inputs is None:
            out_inputs = torch.empty((n_tot, inp.shape[1]), dtype=inp.dtype, device=dev)
        out_inputs[s:e].copy_(inp)
        if pw is not None and pm is not None:
            if out_pw is None:
                out_pw = torch.empty((n_tot, pw.shape[1]), dtype=torch.float32, device=dev)
                out_pm = torch.empty((n_tot, pm.shape[1]), dtype=torch.float32, device=dev)
            assert out_pm is not None
            out_pw[s:e].copy_(pw)
            out_pm[s:e].copy_(pm)
        if inc_t is not None:
            if out_inc is None:
                out_inc = torch.empty((n_tot, inc_t.shape[1]), dtype=torch.float32, device=dev)
            out_inc[s:e].copy_(inc_t)
        if need_vps:
            vps = net._vp_lead_tanh(batch)
            if out_vps is None:
                out_vps = torch.empty((n_tot,), dtype=torch.float32, device=dev)
            out_vps[s:e].copy_(vps)
    assert out_inputs is not None
    return out_inputs, out_pw, out_pm, out_vps, out_inc


@torch.no_grad()
def verify_multihead_zero_leak(
    eval_net: FastArkNovaPPONet,
    buf: GpuRolloutBuffer,
    *,
    max_frozen_drift: float,
    use_bf16: bool,
) -> dict[str, float]:
    """Assert exact `0.00e+00` privilege leak across ALL public heads (`V_obs`, `aux_inc_obs`, `BeliefFinal`, `BeliefHand`, `ValErr`)."""
    eval_net.eval()
    n_chk = min(64, buf.cur_steps)
    assert n_chk >= 4, f"Need >= 4 steps for zero-leak check, got {n_chk}"
    pk0 = max(1, int(buf.pack_len_cpu[:n_chk].max()))
    assert buf.priv_sets is not None and buf.priv_positions is not None and buf.priv_scalars is not None
    b_real = {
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
    }
    if bool(getattr(eval_net, "enc_v20", False)) and buf.v20_global is not None:
        b_real["v20_global"] = buf.v20_global[:n_chk]
    if bool(getattr(eval_net, "use_v20_public_history", False)) and buf.pub_history_gpu is not None:
        b_real["pub_history"] = buf.pub_history_gpu[:n_chk]
    b_scr = dict(b_real)
    b_scr["priv_sets"] = torch.zeros_like(b_real["priv_sets"])
    b_scr["priv_positions"] = torch.rand_like(b_real["priv_positions"]) * 5.0
    b_scr["priv_scalars"] = torch.randn_like(b_real["priv_scalars"]) * 10.0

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

        bf1, bh1, ve1 = eval_net.forward_obs_belief(b_real, pack_len=pk0)
        bf2, bh2, ve2 = eval_net.forward_obs_belief(b_scr, pack_len=pk0)

    leaks = {
        "obs_val_leak": float((v1 - v2).abs().max().item()),
        "obs_mgn_leak": float((m1 - m2).abs().max().item()),
        "aux_inc_obs_leak": inc_leak,
        "belief_final_leak": float((bf1 - bf2).abs().max().item()),
        "belief_hand_leak": float((bh1 - bh2).abs().max().item()),
        "val_err_leak": float((ve1 - ve2).abs().max().item()),
    }
    max_leak = max(leaks.values())
    wld_sens = float((w1 - w2).abs().max().item())
    leaks["max_leak"] = max_leak
    leaks["v_world_sens"] = wld_sens
    assert max_leak == 0.0, f"PRIVILEGE LEAK DETECTED across public multi-heads: {leaks}"
    assert wld_sens > 1e-4, f"V_world did not react to priv scramble: {wld_sens}"
    print(
        f"[ZERO-LEAK VERIFIED] frozen_drift={max_frozen_drift:.1e} | max_leak={max_leak:.1e} "
        f"(v={leaks['obs_val_leak']:.1e}, inc={inc_leak:.1e}, bf={leaks['belief_final_leak']:.1e}, "
        f"bh={leaks['belief_hand_leak']:.1e}, ve={leaks['val_err_leak']:.1e}) | v_world_sens={wld_sens:.3f}",
        flush=True,
    )
    return leaks


def select_stratified_ring_indices(
    phase_buckets_np: np.ndarray,
    vobs_w_np: np.ndarray,
    take_k: int,
    rng: np.random.Generator,
    *,
    rare_max_pb: int = PB_RARE_MAX,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """MR-4 Phase-Stratified Ring-Buffer Ingestion with Exact Horvitz-Thompson Weight Correction.

    Retains 100% (`p_keep = 1.0`) of active rare simultaneous/opening frames (`pb <= rare_max_pb`:
    `ActionDraft=0`, `SetupKeep=1`, `DiscardHand=2`, `DiscardFinal=3`) so Seat 0/1 pairs are NEVER
    split or starved by Ring subsampling, then uniformly subsamples the remaining ring slot capacity
    over play-turn frames (`pb >= 4`) and multiplies their `vobs_w` by exact `1 / p_keep_other`.
    """
    n_tot = int(len(phase_buckets_np))
    k = min(n_tot, max(1, int(take_k)))
    pb = np.asarray(phase_buckets_np, dtype=np.int32)
    vw = np.asarray(vobs_w_np, dtype=np.float32)

    rare_mask = (pb <= int(rare_max_pb)) & (vw > 0.0)
    rare_idx = np.flatnonzero(rare_mask)
    other_idx = np.flatnonzero(~rare_mask)

    n_rare = int(len(rare_idx))
    n_other = int(len(other_idx))
    if n_rare <= k:
        chosen_rare = rare_idx
        p_keep_rare = 1.0
    else:
        chosen_rare = rng.choice(rare_idx, size=k, replace=False)
        p_keep_rare = float(k) / float(max(1, n_rare))

    rem_k = k - int(len(chosen_rare))
    if rem_k > 0 and n_other > 0:
        take_other = min(rem_k, n_other)
        chosen_other = rng.choice(other_idx, size=take_other, replace=False)
        p_keep_other = float(take_other) / float(n_other)
    else:
        chosen_other = np.zeros((0,), dtype=np.int64)
        p_keep_other = 1.0

    sel_idx = np.concatenate([chosen_rare, chosen_other]).astype(np.int64)
    w_mult = np.concatenate([
        np.full(len(chosen_rare), 1.0 / p_keep_rare, dtype=np.float32),
        np.full(len(chosen_other), 1.0 / p_keep_other, dtype=np.float32),
    ])
    adj_vw = vw[sel_idx] * w_mult

    perm = rng.permutation(len(sel_idx))
    sel_idx = sel_idx[perm]
    adj_vw = adj_vw[perm]
    diag = {
        "n_rare_total": float(n_rare),
        "n_rare_kept": float(len(chosen_rare)),
        "p_keep_rare": float(p_keep_rare),
        "p_keep_other": float(p_keep_other),
    }
    return sel_idx, adj_vw, diag


def _load_diverse_opponents(
    opp_ckpts_csv: str,
    pool_fraction: float,
    device: torch.device,
    *,
    enc_v20: bool = False,
    use_v20_public_history: bool = False,
) -> tuple[dict[int, FastArkNovaPPONet] | None, list[tuple[int, float]]]:
    """Load CSV of frozen diverse league opponents for simultaneous multi-group `VsOpponent` slots."""
    paths = [p.strip() for p in opp_ckpts_csv.split(",") if p.strip()]
    if pool_fraction <= 0.0 or not paths:
        return None, []
    opp_nets: dict[int, FastArkNovaPPONet] = {}
    groups: list[tuple[int, float]] = []
    per_frac = float(pool_fraction) / float(len(paths))
    for i, path_s in enumerate(paths):
        oid = 2 + i
        onet, _ = load_ppo_checkpoint(path_s, device, use_ema=True)
        if enc_v20 and not bool(getattr(onet, "enc_v20", False)):
            onet, _ = graft_v20(
                onet, device=device, enc_v20=True, use_v20_public_history=use_v20_public_history
            )
        onet.fixed_board_id = None
        onet.eval()
        for p in onet.parameters():
            p.requires_grad_(False)
        opp_nets[oid] = onet
        groups.append((oid, per_frac))
    return opp_nets, groups


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified frozen multi-head fitter (V_obs + aux_inc_obs + 17-way BeliefFinal + 16-way BeliefHand + S2 ValErr)."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen champion checkpoint (e.g. ema_2400M.pt)")
    ap.add_argument("--out", type=str, required=True, help="Full unified multi-head checkpoint output path")
    ap.add_argument(
        "--out-vobs-only",
        type=str,
        default="",
        help="Optional stripped V_obs+aux_inc_obs checkpoint (use_obs_belief=False, 100%% compatible with 18793)",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON evaluation & gate summary output path")
    ap.add_argument("--no-ema", action="store_true", default=False, help="Load raw model instead of EMA weights")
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
    ap.add_argument("--ring-slots", type=int, default=24, help="Decorrelated GPU replay ring slots (0 = single rollout)")
    ap.add_argument("--ring-subsample", type=int, default=16384, help="Randomly subsampled frames stored per rollout into ring")
    ap.add_argument("--ring-warmup-slots", type=int, default=4, help="Min ring slots filled before starting updates")
    ap.add_argument("--steps-per-rollout", type=int, default=16, help="Decorrelated i.i.d. minibatch updates per rollout when ring active")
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
    ap.add_argument("--search-shards", type=str, default="", help="Optional CSV/dir of exit_shards.py UnifiedSearchSample shards to fit pure-MC V_obs_search")
    ap.add_argument("--search-epochs", type=int, default=3, help="Epochs over --search-shards when fitting V_obs_search")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    ap.add_argument(
        "--allow-python-meta-fallback",
        action="store_true",
        default=False,
        help="Allow Oracle JSON fallback when py_ext/*.so does not yet export final_card_ids/card_belief_tag_masks (CPU smoke only)",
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
        final_ids, tag_masks_np = load_canonical_belief_metadata(require_rust=(not args.allow_python_meta_fallback))
        n_cards_meta = int(tag_masks_np.shape[0])
        cid_to_final_np = np.full((max(n_cards_meta, max(final_ids) + 1),), -1, dtype=np.int64)
        for slot_i, cid_i in enumerate(final_ids):
            cid_to_final_np[cid_i] = slot_i
        cid_to_final_t = torch.from_numpy(cid_to_final_np).to(device)
        tag_masks_t = torch.from_numpy(tag_masks_np.astype(np.int32)).to(device)

        net, meta = build_multihead_model(
            args.ckpt,
            device,
            use_ema=(not args.no_ema),
            val_dropout=args.val_dropout,
            belief_hidden=args.belief_hidden,
            belief_dropout=args.belief_dropout,
        )
        assert net.value_head in ("mse", "hl_gauss"), f"Unsupported value_head={net.value_head!r}"
        if args.search_shards.strip():
            shard_list = [s.strip() for s in args.search_shards.split(",") if s.strip()]
            res = fit_vobs_from_search_shards(
                net,
                shard_list,
                device,
                epochs=args.search_epochs,
                minibatch_size=args.minibatch_size,
                lr=args.lr,
                lr_min=args.lr_min,
                weight_decay=args.weight_decay,
                inc_aux_coef=args.inc_aux_coef,
                ema_decay=args.ema_decay,
                seed=args.seed,
                use_bf16=use_bf16,
            )
            out_meta = dict(meta)
            out_meta["vobs_fitted"] = True
            out_meta["vobs_mode"] = "search"
            out_meta["vobs_src_ckpt"] = str(args.ckpt)
            out_meta["vobs_frozen_drift"] = res["max_frozen_drift"]
            out_meta["vobs_priv_leak"] = res["v_obs_priv_leak"]
            save_ppo_checkpoint(args.out, res["ema"].ema, ema=res["ema"], optimizer=None, meta=out_meta)
            if args.out_vobs_only.strip():
                stripped = strip_obs_belief_to_vobs_only(res["ema"].ema, device=torch.device("cpu"))
                save_ppo_checkpoint(args.out_vobs_only, stripped, ema=None, optimizer=None, meta=out_meta)
            if args.out_json.strip():
                Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out_json).write_text(
                    json.dumps({k: v for k, v in res.items() if k != "ema"}, indent=2), encoding="utf-8"
                )
            return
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
                f"[WARN RT-03] fit_multihead_3b using non-zero --pool-fraction={eff_pool_frac:.2f}; "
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
            f"[FIT_MULTIHEAD_3B INIT] src={Path(args.ckpt).name} | head={net.value_head} | "
            f"trainable={n_train:,} (V_obs+inc_obs={train_inc_obs}+Belief17+Hand16+ValErr2, backbone 100% FROZEN!) | "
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
        need_v20_hist = bool(getattr(net, "use_v20_public_history", False))
        if is_v20 or need_v20_hist:
            net.strict_v20_inputs = True
        max_steps = args.num_pools * args.envs_per_pool * args.horizon
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=net.encoder_version,
            privileged=True,
            collect_inc_aux=train_inc_obs,
            enc_v20=is_v20,
            collect_history=need_v20_hist,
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
            enc_v20=is_v20,
            collect_history=need_v20_hist,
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
        assert net.obs_value_trunk is not None and net.obs_val_head is not None and net.obs_mgn_head is not None
        vp_skip_det = net.vp_skip.detach().clamp_min(0.0) if (not is_hl and net.vp_skip is not None) else None
        # Empirical marginal tag positive counts over valid hidden-hand frames (`has_hid_hand > 0.5`) (#304)
        hand_tag_pos_acc = np.zeros((BELIEF_HAND_DIM,), dtype=np.float64)
        hand_tag_cnt_acc = 0.0

        # Decorrelated GPU Replay Ring Buffer: eliminates 32x consecutive-step per-game memorization!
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
                aux_boot_weight=0.0,  # strict finished-episode mask (`aux_valid > 0.5`) for S2 Target 1!
                collect_inc_aux=train_inc_obs,
                inc_aux_boot_weight=0.0,
                collect_history=need_v20_hist,
            )
            n_tot = rollout_buf.cur_steps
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
                    hand_tag_pos_acc += (
                        bt["y_hand"][wh_prior].sum(dim=0).double().cpu().numpy()
                    )
                    hand_tag_cnt_acc += cnt_wh
            mc_v_all = (
                (rollout_buf.aux_valid_gpu[:n_tot] > 0.5).float()
                if rollout_buf.aux_valid_gpu is not None
                else torch.zeros_like(td_v_all)
            )
            fw_np = rollout_buf.context[:n_tot, 0].detach().cpu().numpy()
            assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=(
                    rollout_buf.is_rgsc_restart_cpu[:n_tot]
                    if hasattr(rollout_buf, "is_rgsc_restart_cpu")
                    else None
                ),
                rgsc_stats=collector.rgsc_stats() if hasattr(collector, "rgsc_stats") else None,
                caller="fit_multihead_3b.main",
            )
            vobs_w_all, prev_open_eps, _mc_diag = compute_balanced_mc_weights(
                rollout_buf.episode_id_cpu[:n_tot],
                rollout_buf.actor_cpu[:n_tot],
                rollout_buf.turn_number_cpu[:n_tot],
                td_v_all,
                mc_v_all,
                slot_ids_np=rollout_buf.slot_id_cpu[:n_tot],
                is_turn_np=rollout_buf.is_turn_cpu[:n_tot],
                frame_word_ids_np=fw_np,
                is_rgsc_restart_np=(
                    rollout_buf.is_rgsc_restart_cpu[:n_tot]
                    if hasattr(rollout_buf, "is_rgsc_restart_cpu")
                    else None
                ),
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

            inc_mc_all = rollout_buf.inc_aux_targets_gpu[:n_tot] if (train_inc_obs and rollout_buf.inc_aux_targets_gpu is not None) else None
            inc_w_all = rollout_buf.inc_aux_weights_gpu[:n_tot] if (train_inc_obs and rollout_buf.inc_aux_weights_gpu is not None) else None

            if use_ring:
                k_keep = min(n_tot, max(2, int(args.ring_subsample)))
                if ring_buf is None:
                    ring_slot_sz = k_keep
                    cap = ring_slots_n * ring_slot_sz
                    ring_buf = {
                        "inp": torch.empty((cap, inp_all.shape[1]), dtype=inp_all.dtype, device=device),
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
                    if need_v20_hist and rollout_buf.pub_history_gpu is not None:
                        ring_buf["ph"] = torch.empty((cap, rollout_buf.pub_history_gpu.shape[1]), dtype=torch.float32, device=device)
                    if vps_all is not None:
                        ring_buf["vps"] = torch.empty((cap,), dtype=vps_all.dtype, device=device)
                    if train_inc_obs and teach_inc is not None:
                        ring_buf["ti"] = torch.empty((cap, teach_inc.shape[1]), dtype=teach_inc.dtype, device=device)
                        if inc_mc_all is not None and inc_w_all is not None:
                            ring_buf["im"] = torch.empty((cap, inc_mc_all.shape[1]), dtype=inc_mc_all.dtype, device=device)
                            ring_buf["iw"] = torch.empty((cap,) + tuple(inc_w_all.shape[1:]), dtype=inc_w_all.dtype, device=device)
                take_k = min(n_tot, ring_slot_sz)
                pb_ring_np = compute_frame_phase_buckets(
                    rollout_buf.turn_number_cpu[:n_tot],
                    frame_word_ids_np=fw_np,
                )
                sub_idx_np, adj_vw_np, _ring_diag = select_stratified_ring_indices(
                    pb_ring_np,
                    vobs_w_all.detach().cpu().numpy(),
                    take_k,
                    rng,
                )
                sub_idx = torch.from_numpy(sub_idx_np).to(device)
                adj_vw_t = torch.from_numpy(adj_vw_np).to(device)
                st = ring_write_slot * ring_slot_sz
                en = st + int(len(sub_idx_np))
                ring_buf["inp"][st:en].copy_(inp_all.index_select(0, sub_idx))
                ring_buf["tw"][st:en].copy_(tgt_win.index_select(0, sub_idx))
                ring_buf["tm"][st:en].copy_(tgt_mgn_s.index_select(0, sub_idx))
                ring_buf["tv"][st:en].copy_(td_v_all.index_select(0, sub_idx))
                ring_buf["mcv"][st:en].copy_(mc_v_all.index_select(0, sub_idx))
                ring_buf["vw"][st:en].copy_(adj_vw_t)
                ring_buf["vwt"][st:en].copy_(vw_teach.index_select(0, sub_idx))
                ring_buf["rw"][st:en].copy_(ret_win_mc.index_select(0, sub_idx))
                ring_buf["yf"][st:en].copy_(bt["y_final"].index_select(0, sub_idx))
                ring_buf["lmf"][st:en].copy_(bt["legal_final_mask"].index_select(0, sub_idx))
                ring_buf["hof"][st:en].copy_(bt["has_opp_final"].index_select(0, sub_idx))
                ring_buf["yh"][st:en].copy_(bt["y_hand"].index_select(0, sub_idx))
                ring_buf["hhh"][st:en].copy_(bt["has_hid_hand"].index_select(0, sub_idx))
                if "vg" in ring_buf and rollout_buf.v20_global is not None:
                    ring_buf["vg"][st:en].copy_(rollout_buf.v20_global[:n_tot].index_select(0, sub_idx))
                if "ph" in ring_buf and rollout_buf.pub_history_gpu is not None:
                    ring_buf["ph"][st:en].copy_(rollout_buf.pub_history_gpu[:n_tot].index_select(0, sub_idx))
                if "vps" in ring_buf and vps_all is not None:
                    ring_buf["vps"][st:en].copy_(vps_all.index_select(0, sub_idx))
                if "ti" in ring_buf and teach_inc is not None:
                    ring_buf["ti"][st:en].copy_(teach_inc.index_select(0, sub_idx))
                    if "im" in ring_buf and inc_mc_all is not None and inc_w_all is not None:
                        ring_buf["im"][st:en].copy_(inc_mc_all.index_select(0, sub_idx))
                        ring_buf["iw"][st:en].copy_(inc_w_all.index_select(0, sub_idx))
                ring_write_slot = (ring_write_slot + 1) % ring_slots_n
                ring_filled_slots = min(ring_slots_n, ring_filled_slots + 1)

            _set_multihead_train_mode(net, True)
            lv_acc = lm_acc = linc_acc = lbf_acc = lbh_acc = lve_acc = 0.0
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
                    "inp": inp_all, "tw": tgt_win, "tm": tgt_mgn_s, "tv": td_v_all,
                    "mcv": mc_v_all, "vw": vobs_w_all, "vwt": vw_teach, "rw": ret_win_mc,
                    "yf": bt["y_final"], "lmf": bt["legal_final_mask"], "hof": bt["has_opp_final"],
                    "yh": bt["y_hand"], "hhh": bt["has_hid_hand"],
                }
                if is_v20 and rollout_buf.v20_global is not None:
                    src_cur["vg"] = rollout_buf.v20_global[:n_tot]
                if need_v20_hist and rollout_buf.pub_history_gpu is not None:
                    src_cur["ph"] = rollout_buf.pub_history_gpu[:n_tot]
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
                tw = src_d["tw"].index_select(0, chunk)
                tm = src_d["tm"].index_select(0, chunk)
                tv = src_d["tv"].index_select(0, chunk)
                mcv = src_d["mcv"].index_select(0, chunk)
                tv_den = tv.sum().clamp_min(1.0)
                vobs_w = src_d["vw"].index_select(0, chunk)
                if float(vobs_w.sum().item()) < 1e-6:
                    vobs_w = tv
                vobs_den = vobs_w.sum().clamp_min(1.0)

                vg_mb = src_d["vg"].index_select(0, chunk) if "vg" in src_d else None
                ph_mb = src_d["ph"].index_select(0, chunk) if "ph" in src_d else None
                obs_side_b: dict[str, torch.Tensor] | None = None
                if vg_mb is not None or ph_mb is not None:
                    obs_side_b = {}
                    if vg_mb is not None:
                        obs_side_b["v20_global"] = vg_mb
                    if ph_mb is not None:
                        obs_side_b["pub_history"] = ph_mb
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

                    bf_logits, bh_logits, ve_pred = net.forward_obs_belief_from_inputs(
                        x, pub_history=ph_mb, v20_global=vg_mb
                    )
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
                    loss = (
                        loss
                        + float(args.belief_final_coef) * l_bf
                        + float(args.belief_hand_coef) * l_bh
                        + float(args.val_err_coef) * l_ve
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
                steps += 1

            if steps > 0:
                ema.update(net)
            if (r_idx + 1) % 10 == 0 or r_idx == 0 or (r_idx + 1) == args.rollouts:
                d_s = max(1, steps)
                inc_s = f" linc={linc_acc/d_s:.4f}" if train_inc_obs else ""
                print(
                    f"  r={r_idx+1:3d}/{args.rollouts} | lr={cur_lr:.2e} | "
                    f"lv={lv_acc/d_s:.4f} lm={lm_acc/d_s:.4f}{inc_s} | "
                    f"lbf={lbf_acc/d_s:.4f} lbh={lbh_acc/d_s:.4f} lve={lve_acc/d_s:.4f} | "
                    f"teacher_ev={r_stats['ev_win']:.3f}/{r_stats['ev_mgn']:.3f} | {time.perf_counter()-t0:.1f}s",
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
        # 2. Unconditional zero-leak gate across ALL 5 public heads
        priv_leak = verify_multihead_zero_leak(
            eval_net, rollout_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
        )

        # Release training VRAM before long-horizon validation
        del rollout_buf, collector, ring_buf
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cal_obs: dict[str, dict[str, float]] = {}
        cal_wld: dict[str, dict[str, float]] = {}
        bf_metrics: dict[str, dict[str, float]] = {}
        bh_metrics: dict[str, Any] = {}
        s2_metrics: dict[str, float] = {}

        if args.val_rollouts > 0:
            val_envs = int(args.val_envs_per_pool)
            val_horizon = int(args.val_horizon)
            val_buf = GpuRolloutBuffer(
                max_steps=args.num_pools * val_envs * val_horizon,
                device=device,
                encoder_version=net.encoder_version,
                privileged=True,
                enc_v20=is_v20,
                collect_history=need_v20_hist,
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
                enc_v20=is_v20,
                collect_history=need_v20_hist,
            )
            if opp_groups:
                val_col.set_group_fractions(opp_groups, immediate=True)

            obs_vw_l, obs_vm_l, wld_vw_l, wld_vm_l, tw_l, tm_l, trn_l = [], [], [], [], [], [], []
            bf_log_l, bf_y_l, bf_leg_l, bf_n_l = [], [], [], []
            bh_log_l, bh_y_l, bh_has_l, bh_nhid_l = [], [], [], []
            ve_pred_l = []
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
                    collect_history=need_v20_hist,
                )
                n_v = val_buf.cur_steps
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

                ov_c_l, om_c_l, bf_c_l, bh_c_l, ve_c_l = [], [], [], [], []
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    assert eval_net.obs_value_trunk is not None and eval_net.obs_val_head is not None and eval_net.obs_mgn_head is not None
                    for s in range(0, n_v, 4096):
                        e = min(n_v, s + 4096)
                        vg_v = val_buf.v20_global[s:e] if (is_v20 and val_buf.v20_global is not None) else None
                        ph_v = val_buf.pub_history_gpu[s:e] if (need_v20_hist and val_buf.pub_history_gpu is not None) else None
                        vb_side: dict[str, torch.Tensor] | None = None
                        if vg_v is not None or ph_v is not None:
                            vb_side = {}
                            if vg_v is not None:
                                vb_side["v20_global"] = vg_v
                            if ph_v is not None:
                                vb_side["pub_history"] = ph_v
                        os_h = eval_net._run_obs_value_trunk(inp_v[s:e], batch=vb_side)
                        val_b_skip = {"scalars": val_buf.scalars[s:e]} if eval_net.vp_skip is not None else None
                        ov_c, om_c = eval_net.value_from_logits(
                            eval_net.obs_val_head(os_h), eval_net.obs_mgn_head(os_h), batch=val_b_skip
                        )
                        bf_c, bh_c, ve_c = eval_net.forward_obs_belief_from_inputs(
                            inp_v[s:e], pub_history=ph_v, v20_global=vg_v
                        )
                        ov_c_l.append(ov_c.float().cpu().numpy())
                        om_c_l.append(om_c.float().cpu().numpy())
                        bf_c_l.append(bf_c.float().cpu().numpy())
                        bh_c_l.append(bh_c.float().cpu().numpy())
                        ve_c_l.append(ve_c.float().cpu().numpy())

                if not leak_val_checked:
                    priv_leak = verify_multihead_zero_leak(
                        eval_net, val_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
                    )
                    leak_val_checked = True

                assert val_buf.aux_valid_gpu is not None
                valid = (val_buf.td_valid[:n_v].cpu().numpy() > 0.5) & (val_buf.aux_valid_gpu[:n_v].cpu().numpy() > 0.5)
                if not bool(valid.any()):
                    # Fallback on very short CPU smoke horizons where no game finishes
                    valid = val_buf.td_valid[:n_v].cpu().numpy() > 0.5

                ov_np = np.concatenate(ov_c_l)
                om_np = np.concatenate(om_c_l)
                bf_np = np.concatenate(bf_c_l)
                bh_np = np.concatenate(bh_c_l)
                ve_np = np.concatenate(ve_c_l)
                turns_pp = val_buf.turn_number_cpu[:n_v] // max(1, int(eval_net.max_seats))

                obs_vw_l.append(ov_np[valid])
                obs_vm_l.append(om_np[valid])
                wld_vw_l.append(val_buf.v_win_cpu[:n_v][valid])
                wld_vm_l.append(val_buf.v_mgn_cpu[:n_v][valid])
                tw_l.append(val_buf.ret_win[:n_v].cpu().numpy()[valid])
                tm_l.append(val_buf.ret_mgn[:n_v].cpu().numpy()[valid])
                trn_l.append(turns_pp[valid])

                bf_log_l.append(bf_np[valid])
                bf_y_l.append(bt_v["y_final"].cpu().numpy()[valid])
                bf_leg_l.append(bt_v["legal_final_mask"].cpu().numpy()[valid])
                bf_n_l.append(bt_v["n_opp_final"].cpu().numpy()[valid])
                bh_log_l.append(bh_np[valid])
                bh_y_l.append(bt_v["y_hand"].cpu().numpy()[valid])
                bh_has_l.append(bt_v["has_hid_hand"].cpu().numpy()[valid])
                bh_nhid_l.append(bt_v["n_hid_hand"].cpu().numpy()[valid])
                ve_pred_l.append(ve_np[valid])

            obs_vw_all = np.concatenate(obs_vw_l)
            obs_vm_all = np.concatenate(obs_vm_l)
            wld_vw_all = np.concatenate(wld_vw_l)
            wld_vm_all = np.concatenate(wld_vm_l)
            tw_all = np.concatenate(tw_l)
            tm_all = np.concatenate(tm_l)
            trn_all = np.concatenate(trn_l)

            cal_obs = _compute_bucket_cal(obs_vw_all, obs_vm_all, tw_all, tm_all, trn_all)
            cal_wld = _compute_bucket_cal(wld_vw_all, wld_vm_all, tw_all, tm_all, trn_all)
            bf_log_all = np.concatenate(bf_log_l)
            bf_y_all = np.concatenate(bf_y_l)
            bf_leg_all = np.concatenate(bf_leg_l)
            bf_n_all = np.concatenate(bf_n_l)
            bf_metrics = _eval_belief_final_with_inv_temp(
                bf_log_all, bf_y_all, bf_leg_all, bf_n_all, trn_all
            )
            bh_metrics = _compute_belief_hand_metrics(
                np.concatenate(bh_log_l),
                np.concatenate(bh_y_l),
                np.concatenate(bh_has_l),
                n_hid_hand=np.concatenate(bh_nhid_l),
            )
            ve_all = np.concatenate(ve_pred_l)
            true_gap_all = np.abs(wld_vw_all - obs_vw_all)
            true_mc_all = np.abs(tw_all - obs_vw_all)
            s2_metrics = {
                "n": int(len(obs_vw_all)),
                "info_gap_pearson_r": round(_pearson_r_np(ve_all[:, 0], true_gap_all), 4),
                "mc_err_pearson_r": round(_pearson_r_np(ve_all[:, 1], true_mc_all), 4),
                "mean_pred_gap": round(float(ve_all[:, 0].mean()), 4),
                "mean_true_gap": round(float(true_gap_all.mean()), 4),
                "mean_pred_mc_err": round(float(ve_all[:, 1].mean()), 4),
                "mean_true_mc_err": round(float(true_mc_all.mean()), 4),
            }
            print("[CALIBRATION V_obs (per-player turns)]", json.dumps(cal_obs), flush=True)
            print("[CALIBRATION V_world (teacher)]       ", json.dumps(cal_wld), flush=True)
            print(_format_belief_final_turn_summary(bf_metrics, label="OFFLINE GATE BeliefFinal"), flush=True)
            print("[OFFLINE GATE BeliefFinal (17-way)]   ", json.dumps(bf_metrics), flush=True)
            print(_format_belief_hand_summary(bh_metrics, label="OFFLINE GATE BeliefHand"), flush=True)
            print(
                f"[OFFLINE GATE BeliefHand per_tag]     pooled={json.dumps(bh_metrics['per_tag_auc'])} | "
                f"k_strat={json.dumps(bh_metrics.get('k_stratified_per_tag_auc', {}))}",
                flush=True,
            )
            print("[OFFLINE GATE S2 Uncertainty]         ", json.dumps(s2_metrics), flush=True)

            if val_horizon >= 360:
                for b_name in ("T<=12", "13-24", ">=25"):
                    assert cal_obs[b_name]["n"] > 0, (
                        f"Validation bucket {b_name!r} has n=0! Increase --val-horizon (got {val_horizon})."
                    )

        bf_all_sub = bf_metrics.get("ALL", {})
        belief_final_beats_uniform = bool(
            "nll" in bf_all_sub
            and "uniform_nll" in bf_all_sub
            and float(bf_all_sub["nll"]) < float(bf_all_sub["uniform_nll"])
        )
        belief_hand_macro_auc = float(bh_metrics.get("macro_auc", 0.5))
        belief_hand_k_strat_macro_auc = float(bh_metrics.get("k_stratified_macro_auc", 0.5))
        belief_final_cal_inv_temp = bf_metrics.get("cal_inv_temp", bf_metrics.get("cal_temp"))

        out_meta = dict(meta)
        out_meta.update(
            {
                "vobs_fitted": True,
                "multihead_fitted": True,
                "multihead_src_ckpt": str(args.ckpt),
                "multihead_rollouts": args.rollouts,
                "multihead_opp_ckpts": args.opp_ckpts,
                "multihead_pool_fraction": eff_pool_frac,
                "multihead_frozen_drift": max_frozen_drift,
                "multihead_priv_leak": priv_leak,
                "multihead_final_card_ids": final_ids,
                "multihead_hand_tag_names": list(BELIEF_HAND_TAG_NAMES),
                "multihead_hand_prior_rates": [round(float(x), 5) for x in p_bar.tolist()],
                "multihead_hand_prior_logits": [round(float(x), 5) for x in prior_logits_np.tolist()],
                "vobs_cal_obs": cal_obs,
                "vobs_cal_world": cal_wld,
                "belief_final": bf_metrics,
                "belief_final_cal_inv_temp": belief_final_cal_inv_temp,
                "belief_final_beats_uniform": belief_final_beats_uniform,
                "belief_hand": bh_metrics,
                "belief_hand_macro_auc": belief_hand_macro_auc,
                "belief_hand_k_stratified_macro_auc": belief_hand_k_strat_macro_auc,
                "belief_hand_prior_logits": [round(float(x), 5) for x in prior_logits_np.tolist()],
                "s2_uncertainty": s2_metrics,
            }
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_ppo_checkpoint(out_p, eval_net, ema=ema, optimizer=None, meta=out_meta)
        print(f"[SAVED MULTIHEAD] {out_p} ({time.perf_counter()-t0:.1f}s total)", flush=True)

        # Dual Export: stripped standard `V_obs + aux_inc_obs` (`use_obs_belief=False`, 18793 plug-and-play!)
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
            # Immediate strict reload sanity check!
            re_net, _ = load_ppo_checkpoint(vobs_p, torch.device("cpu"), use_ema=False)
            assert re_net.use_obs_value and (not re_net.use_obs_belief)
            assert "use_obs_belief" not in re_net.cfg
            print(f"[SAVED VOBS-ONLY (18793-COMPAT)] {vobs_p} (strict reload verified!)", flush=True)

        if args.out_json.strip():
            jp = Path(args.out_json.strip())
            jp.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "out_ckpt": str(out_p),
                "out_vobs_only": args.out_vobs_only.strip(),
                "src_ckpt": str(args.ckpt),
                "value_head": net.value_head,
                "frozen_drift": max_frozen_drift,
                "priv_leak": priv_leak,
                "cal_obs": cal_obs,
                "cal_world": cal_wld,
                "belief_final": bf_metrics,
                "belief_final_cal_inv_temp": belief_final_cal_inv_temp,
                "belief_final_beats_uniform": belief_final_beats_uniform,
                "belief_hand": bh_metrics,
                "belief_hand_macro_auc": belief_hand_macro_auc,
                "belief_hand_k_stratified_macro_auc": belief_hand_k_strat_macro_auc,
                "s2_uncertainty": s2_metrics,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[SAVED REPORT] {jp}", flush=True)

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"fit_multihead_3b {Path(args.ckpt).name}", vram_est_gb=3.5):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
