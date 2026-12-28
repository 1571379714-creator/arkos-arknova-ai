#!/usr/bin/env python3
r"""Plan 2 — Online Strategic-Frame Macro-ExIt + Interleaved Turn-stratified TTL=1 RGSC PPO (`train_strategic_exit.py`).

Uses ultra-fast `M0b` (`MacroSearch-Micro`: K=4, H=4, 1-ply, 0 verify -> 72.5% WR / +12.97 VP vs 3.0B
Greedy in 0.41s/g on L4!) as an online Expert Iteration teacher strictly over strategic frames
(`Turn | Upgrade | UpgradeOrWorker | SetupKeep | ActionDraft`).

Strict Sprint 4B Guardrails:
  1. Unbiased `w = 1.0` weighting across ALL strategic frames (searched confirmed, searched override,
     AND skipped high-confidence `was_searched == 0` confirmation frames — NEVER upweight overrides!).
  2. C-way CRN-Centered Q-Softmax ONLY over searched candidates `C` (`cand_mask == 1`):
       p_teach(c) = softmax((Q(c) - mean_C(Q)) / tau_q)
       L_q = KL(p_teach || p_theta|_C)
     + Bernoulli-KL probability-mass conservation `mass_coef * KL_bern(sum_C prior || sum_C p_theta)`
     so probability mass NEVER leaks into unsearched moves!
  3. Confirmation frames (`was_searched == 0` or `|C| < 2`): `KL(prior_prob || p_theta)` at `w = 1.0`.
  4. Global `anchor_kl` (`0.015`) vs frozen `3.0B` anchor on ALL strategic frames + non-strategic head
     lock (`build_cat`, `opt_cell_id`, `V_world` frozen `0.00e+00` drift during ExIt!) + optional
     `non_strategic_kl` pin on `act_build / discard_hand / take_card` frames!
  5. 100% deal-disjoint (`deal_seed`) 90/10 train/val split monitoring `val_dq_gain`, `val_cf`, `val_ent`,
     and `val_non_strat_kl`.
  6. Interleaved short `Turn-stratified TTL=1 RGSC` PPO polish (`4M-8M` frames on `PpoVecEnv`) keeping `act_build /
     discard_hand / take_card` and `V_world` sharp & calibrated.
  7. Auto-saves `best_exit.pt` ONLY if `val_dq_gain > 0` AND 0-sim H2H beats `3.0B` base (`wr > 0.50`).
  8. Sacred holdout range `[20261200, 20262500]` strictly forbidden.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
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
from arknova.rl import encode
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer, PinnedStagingBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    OBS_MULTIHEAD_PREFIXES,
    VRANK_PREFIXES,
    VSEARCH_PREFIXES,
    configure_rocm_sdpa,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import PipelinedPpoCollector, mem_available_gib, parse_map_pool_arg, ppo_update
from python.ppo.train_sibling_vrank import assert_non_holdout_seed_range, split_by_deal_seed
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_root_belief,
    _forward_packed_value_only,
    build_v5_macro_spec,
    run_macro_v5_h2h,
)

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
STRATEGIC_FRAME_NAMES: tuple[str, ...] = (
    "turn",
    "upgrade",
    "upgrade_or_worker",
    "setup_keep",
    "action_draft",
)
STRATEGIC_FRAME_WORD_IDS: frozenset[int] = frozenset(
    int(encode.WORD_INDEX[k]) for k in STRATEGIC_FRAME_NAMES if k in encode.WORD_INDEX
)
# Modules strictly frozen during supervised ExIt steps (unfrozen for Turn-stratified TTL=1 RGSC PPO polish!)
_EXIT_FROZEN_PREFIXES: tuple[str, ...] = (
    "value_trunk",
    "val_head",
    "mgn_head",
    "vp_skip",
    "priv_",
    "aux_",
    "build_cat",
    "opt_cell_id",
) + OBS_MULTIHEAD_PREFIXES + VRANK_PREFIXES + VSEARCH_PREFIXES


def build_m0b_spec(
    *,
    max_seats: int = 2,
    v18_housing: bool = True,
    search_k: int = 4,
    search_h: int = 4,
    frame_scope: int = 1,
    search_p1_thresh: float = 0.96,
    max_cands: int = 4,
) -> dict[str, Any]:
    """Construct Gate-0-winning `M0b` (`MacroSearch-Micro`: K=4, H=4, 1-ply, 0 verify) spec."""
    return build_v5_macro_spec(
        preset="e0",
        max_seats=int(max_seats),
        v18_housing=bool(v18_housing),
        obs_value=False,
        overrides={
            "num_worlds": int(search_k),
            "horizon_turns": int(search_h),
            "opening_worlds": int(search_k),
            "opening_horizon_turns": int(search_h),
            "endgame_worlds": max(int(search_k), 8),
            "endgame_horizon_turns": max(int(search_h), 12),
            "max_cands": int(max_cands),
            "opening_max_cands": max(int(max_cands), 6),
            "frame_scope": int(frame_scope),
            "skip_p1_thresh": float(search_p1_thresh),
            "turn_skip_p1_thresh": float(search_p1_thresh),
            "endgame_skip_p1_thresh": min(0.992, float(search_p1_thresh) + 0.02),
            "halving_first_worlds": 0,
            "expand_turn_macros": 0,
            "opp_reply_cands": 0,
            "me_next_cands": 0,
            "traj_val_turn": 0,
            "traj_val_weight": 0.0,
            "verify_extra_worlds": 0,
            "verify_stage3_worlds": 0,
            "time_budget_ms": 0,
        },
    )


class RaggedPolicyDataset:
    """Compact CPU-resident CSR ragged dataset for ExIt strategic frames or non-strategic anchor frames."""

    def __init__(self, data: dict[str, np.ndarray], pack_len: int):
        self.data = data
        self.pack_len = max(1, int(pack_len))
        self.counts = np.asarray(data["counts"], dtype=np.int32)
        self.n_samples = int(self.counts.shape[0])
        self.n_options = int(self.counts.sum())
        self.opt_offsets = np.cumsum(self.counts, dtype=np.int64) - self.counts
        self.anchor_logp: np.ndarray | None = None

    def gather_minibatch(
        self, idx_np: np.ndarray, device: torch.device
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        """Gather a ragged minibatch to `device` using CPU `np.repeat` (zero HIP `repeat_interleave` bug!)."""
        idx = np.asarray(idx_np, dtype=np.int64)
        b_mb = int(idx.shape[0])
        mb_counts = self.counts[idx]
        mb_offsets = self.opt_offsets[idx]
        mb_m = int(mb_counts.sum())
        mb_owner_np = np.repeat(np.arange(b_mb, dtype=np.int64), mb_counts)
        mb_starts = np.cumsum(mb_counts, dtype=np.int64) - mb_counts
        flat_opt_idx = np.arange(mb_m, dtype=np.int64) + (mb_offsets - mb_starts)[mb_owner_np]

        nb = device.type == "cuda"

        def _t(arr: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            t = torch.from_numpy(arr)
            return t.to(device=device, dtype=dtype, non_blocking=nb) if dtype is not None else t.to(device=device, non_blocking=nb)

        d = self.data
        batch: dict[str, torch.Tensor] = {
            "scalars": _t(d["scalars"][idx]),
            "context": _t(d["context"][idx]),
            "packed_card_ids": _t(d["packed_card_ids"][idx]),
            "packed_set_extras": _t(d["packed_set_extras"][idx]),
            "packed_slot_kind": _t(d["packed_slot_kind"][idx]),
            "maps_dyn": _t(d["maps_dyn"][idx]),
            "maps_bid": _t(d["maps_bid"][idx]),
            "option_words": _t(d["option_words"][flat_opt_idx]),
            "option_cards": _t(d["option_cards"][flat_opt_idx]),
            "option_numbers": _t(d["option_numbers"][flat_opt_idx]),
            "option_cell_ids": _t(d["option_cell_ids"][flat_opt_idx]),
            "option_packed_slots": _t(d["option_packed_slots"][flat_opt_idx]),
            "option_build_cat": _t(d["option_build_cat"][flat_opt_idx]),
            "counts": _t(mb_counts, torch.int32),
            "owner": _t(mb_owner_np, torch.long),
        }
        targets: dict[str, torch.Tensor] = {}
        for k, dt in (
            ("cand_q", torch.float32),
            ("cand_mask", torch.uint8),
            ("prior_prob", torch.float32),
        ):
            if k in d:
                targets[k] = _t(d[k][flat_opt_idx], dt)
        for k, dt in (
            ("chosen_idx", torch.long),
            ("greedy_idx", torch.long),
            ("was_searched", torch.uint8),
            ("was_override", torch.uint8),
            ("frame_kind", torch.uint8),
            ("turn_pp", torch.int32),
        ):
            if k in d:
                targets[k] = _t(d[k][idx], dt)
        if self.anchor_logp is not None:
            targets["anchor_logp"] = _t(self.anchor_logp[flat_opt_idx], torch.float32)
        return batch, targets, self.pack_len


def _concat_exit_chunks(chunks: list[dict[str, Any]], max_seats: int) -> RaggedPolicyDataset:
    """Pad variable `pack_len` across drained chunks and build a unified `RaggedPolicyDataset`."""
    n_set_slices = len(encode.set_slices(max_seats))
    max_pk = max(max(1, int(c["pack_len"])) for c in chunks)
    padded_ids, padded_ext, padded_knd = [], [], []
    for c in chunks:
        pk_c = int(c["packed_card_ids"].shape[1])
        b_c = int(c["batch_size"])
        if pk_c < max_pk:
            pad_n = max_pk - pk_c
            padded_ids.append(np.pad(c["packed_card_ids"], ((0, 0), (0, pad_n)), constant_values=0))
            padded_ext.append(np.pad(c["packed_set_extras"], ((0, 0), (0, pad_n), (0, 0)), constant_values=0.0))
            padded_knd.append(
                np.pad(c["packed_slot_kind"], ((0, 0), (0, pad_n)), constant_values=np.uint8(n_set_slices))
            )
        else:
            padded_ids.append(c["packed_card_ids"])
            padded_ext.append(c["packed_set_extras"])
            padded_knd.append(c["packed_slot_kind"])
        assert b_c == int(c["scalars"].shape[0])

    flat_keys = (
        "scalars", "context", "maps_dyn", "maps_bid", "counts",
        "option_words", "option_cards", "option_numbers",
        "option_cell_ids", "option_packed_slots", "option_build_cat",
        "cand_q", "cand_mask", "prior_prob",
        "chosen_idx", "greedy_idx", "was_searched", "was_override",
        "frame_kind", "turn_pp", "outcome_win", "outcome_mgn",
        "game_id", "deal_seed", "actor", "model_id",
    )
    merged: dict[str, np.ndarray] = {
        "packed_card_ids": np.concatenate(padded_ids, axis=0),
        "packed_set_extras": np.concatenate(padded_ext, axis=0),
        "packed_slot_kind": np.concatenate(padded_knd, axis=0),
    }
    for k in flat_keys:
        if k in chunks[0]:
            merged[k] = np.concatenate([np.asarray(c[k]) for c in chunks], axis=0)
    return RaggedPolicyDataset(merged, pack_len=max_pk)


def _forward_policy_logp(
    model: FastArkNovaPPONet, batch: dict[str, torch.Tensor], pack_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ragged per-option `logp [M]` and `owner [M]` (skips `value_trunk`, MoE-safe!)."""
    cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = model._encode_state_full(
        batch, pack_len=pack_len
    )
    state = model._run_policy_trunk(inputs, moe_gates)
    logp, owner, _ = model._score_options(
        batch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
    )
    return logp.float(), owner


@torch.no_grad()
def precompute_anchor_logp(
    anchor_net: FastArkNovaPPONet,
    ds: RaggedPolicyDataset,
    device: torch.device,
    *,
    use_bf16: bool,
    chunk_size: int = 512,
) -> None:
    """Precompute frozen `3.0B` anchor log-probabilities `[M]` across every option in `ds`."""
    anchor_net.eval()
    is_cuda = device.type == "cuda"
    out = np.empty((ds.n_options,), dtype=np.float32)
    pos = 0
    for s in range(0, ds.n_samples, chunk_size):
        e = min(ds.n_samples, s + chunk_size)
        idx = np.arange(s, e, dtype=np.int64)
        batch, _, pk = ds.gather_minibatch(idx, device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logp, _ = _forward_policy_logp(anchor_net, batch, pk)
        lp_np = logp.cpu().numpy()
        out[pos : pos + len(lp_np)] = lp_np
        pos += len(lp_np)
    assert pos == ds.n_options
    ds.anchor_logp = out


@torch.no_grad()
def collect_exit_games(
    ema_net: FastArkNovaPPONet,
    device: torch.device,
    *,
    spec: dict[str, Any],
    n_games: int,
    batch_games: int,
    seed_base: int,
    map_pool: list[str],
    num_threads: int,
    max_batch_size: int,
    exit_buf_cap: int,
    use_bf16: bool,
    cuda_graph: bool,
    allow_rocm: bool = False,
) -> tuple[RaggedPolicyDataset, dict[str, Any]]:
    """Collect both-sided `M0b` strategic-frame ExIt samples via `MacroH2HRunner(..., record_exit=True)`."""
    ema_net.eval()
    saved_fb = ema_net.fixed_board_id
    if map_pool != ["map0"]:
        ema_net.fixed_board_id = None

    n_deals_tot = max(1, (int(n_games) + 1) // 2)
    deals_per_chunk = max(1, int(batch_games) // 2)
    eff_bs = max(64, int(max_batch_size))
    pin_mem = device.type == "cuda"
    buf = PinnedStagingBuffer(
        eff_bs,
        encoder_version=ema_net.encoder_version,
        max_seats=ema_net.max_seats,
        privileged=True,
        option_cap=max(65536, eff_bs * 64),
        pin_memory=pin_mem,
    )
    cg: CudaGraphPolicyRunner | None = (
        CudaGraphPolicyRunner(ema_net, use_bf16=use_bf16, allow_rocm=allow_rocm, capture_value_graph=True)
        if (cuda_graph and device.type == "cuda")
        else None
    )

    chunks: list[dict[str, Any]] = []
    total_games_done = 0
    total_samples = 0
    empty_f32 = np.zeros(0, dtype=np.float32)
    t0 = time.perf_counter()

    try:
        for d0 in range(0, n_deals_tot, deals_per_chunk):
            d1 = min(n_deals_tot, d0 + deals_per_chunk)
            games: list[tuple[int, int]] = []
            for d in range(d0, d1):
                s = int(seed_base) + d
                games.append((s, 0))
                if len(games) < int(n_games) - total_games_done:
                    games.append((s, 1))
            if not games:
                break

            runner = arknova_rs.MacroH2HRunner(
                games,
                spec,
                spec,
                det_base_seed=int(seed_base) + 55117 + d0 * 19,
                num_threads=int(num_threads),
                max_batch_size=eff_bs,
                use_py_rng=False,
                map_pool=map_pool,
                max_seats=ema_net.max_seats,
                record_exit=True,
                exit_seat_mask=3,
                exit_max_samples=int(exit_buf_cap),
                record_sibling_leaves=False,
            )
            while True:
                while True:
                    try:
                        nxt = runner.next_batch_into(buf.rust_dict, None)
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                        buf.ensure_option_cap(needed)
                if nxt is None:
                    break
                _mid, kind, bs, tot_opts, pk, _priv = nxt
                rt_np = rb_np = pr_np = bf_np = bh_np = s2_np = oi_np = None
                if kind == "policy":
                    l_np = _forward_packed_policy_only(ema_net, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg)
                    v_np = empty_f32
                elif kind == "value":
                    l_np = empty_f32
                    v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                        ema_net, buf, bs, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0, cg_runner=cg
                    )
                elif kind == "root_belief":
                    l_np = empty_f32
                    v_np = empty_f32
                    ph_np = runner.last_root_belief_history() if hasattr(runner, "last_root_belief_history") else None
                    bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                        ema_net, buf, bs, pk, device, use_bf16, pub_history_np=ph_np
                    )
                else:
                    l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                        ema_net, buf, bs, tot_opts, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0
                    )
                runner.submit_evals(
                    l_np, v_np,
                    aux_rem_turns=rt_np, aux_rem_breaks=rb_np, aux_proj_race=pr_np,
                    belief_final=bf_np, belief_hand=bh_np, s2_gap=s2_np, opp_intent=oi_np,
                )

            raw = runner.drain_exit_batch()
            b_c = int(raw["batch_size"])
            game_off = total_games_done
            total_games_done += len(games)
            if b_c > 0:
                raw["game_id"] = np.asarray(raw["game_id"], dtype=np.int32) + np.int32(game_off)
                # Verify strict strategic-only frame invariant & zero priv_* keys!
                for forbidden in ("priv_sets", "priv_positions", "priv_scalars"):
                    assert forbidden not in raw, f"ExIt batch leaked privileged key {forbidden!r}"
                ctx0 = np.asarray(raw["context"], dtype=np.int16)[:, 0]
                for wid in np.unique(ctx0).tolist():
                    assert int(wid) in STRATEGIC_FRAME_WORD_IDS, (
                        f"Non-strategic frame word_id={wid} leaked into ExIt batch!"
                    )
                chunks.append(raw)
                total_samples += b_c
    finally:
        ema_net.fixed_board_id = saved_fb

    if not chunks:
        raise RuntimeError("No ExIt samples collected! Check M0b spec or increase --games-per-iter.")

    ds = _concat_exit_chunks(chunks, max_seats=ema_net.max_seats)
    ws = ds.data["was_searched"]
    wo = ds.data["was_override"]
    stats = {
        "games": total_games_done,
        "samples": ds.n_samples,
        "unique_deals": int(len(np.unique(ds.data["deal_seed"]))),
        "searched_frac": round(float((ws > 0).mean()), 4),
        "skipped_confirm_frac": round(float((ws == 0).mean()), 4),
        "override_frac_of_all": round(float((wo > 0).mean()), 4),
        "collect_s": round(time.perf_counter() - t0, 2),
    }
    return ds, stats


@torch.no_grad()
def collect_non_strategic_anchor_dataset(
    anchor_net: FastArkNovaPPONet,
    device: torch.device,
    *,
    seed: int,
    map_pool: list[str],
    num_threads: int,
    use_bf16: bool,
    envs: int = 16,
    horizon: int = 48,
) -> tuple[RaggedPolicyDataset | None, RaggedPolicyDataset | None]:
    """Harvest a compact non-strategic (`act_build/discard_hand/take_card`) anchor dataset split 50/50."""
    anchor_net.eval()
    buf = GpuRolloutBuffer(
        max_steps=int(envs) * int(horizon),
        device=device,
        encoder_version=anchor_net.encoder_version,
        max_seats=anchor_net.max_seats,
        privileged=bool(anchor_net.privileged),
    )
    col = PipelinedPpoCollector(
        envs_per_pool=int(envs),
        base_seed=int(seed),
        num_threads=int(num_threads),
        encoder_version=anchor_net.encoder_version,
        privileged=bool(anchor_net.privileged),
        pool_fraction=0.0,
        init_pool_active=False,
        max_decisions=2500,
        device=device,
        num_pools=1,
        map_pool=map_pool,
    )
    col.collect_rollout(
        buf,
        anchor_net,
        None,
        horizon=int(horizon),
        use_bf16=use_bf16,
        gamma=1.0,
        lam=1.0,
        turn_gae=True,
        margin_reward_coef=0.0,
        collect_aux=False,
    )
    n = buf.cur_steps
    if n < 4:
        return None, None
    ctx0 = buf.context[:n, 0].cpu().numpy()
    cnts = buf.counts_cpu[:n]
    is_non_strat = np.array(
        [(int(w) not in STRATEGIC_FRAME_WORD_IDS) and (int(c) > 1) for w, c in zip(ctx0, cnts)],
        dtype=np.bool_,
    )
    ns_idx = np.flatnonzero(is_non_strat)
    if len(ns_idx) < 8:
        return None, None

    pk = max(1, int(buf.pack_len_cpu[ns_idx].max()))

    def _build_sub(sub_i: np.ndarray) -> RaggedPolicyDataset:
        sub_c = buf.counts_cpu[sub_i]
        sub_off = buf.opt_offset_cpu[sub_i]
        m_sub = int(sub_c.sum())
        owner_sub = np.repeat(np.arange(len(sub_i), dtype=np.int64), sub_c)
        starts_sub = np.cumsum(sub_c, dtype=np.int64) - sub_c
        flat_o = np.arange(m_sub, dtype=np.int64) + (sub_off - starts_sub)[owner_sub]
        idx_t = torch.from_numpy(sub_i).to(device, dtype=torch.long)
        opt_t = torch.from_numpy(flat_o).to(device, dtype=torch.long)
        data = {
            "scalars": buf.scalars.index_select(0, idx_t).cpu().numpy(),
            "context": buf.context.index_select(0, idx_t).cpu().numpy(),
            "packed_card_ids": buf.packed_card_ids[:, :pk].index_select(0, idx_t).cpu().numpy(),
            "packed_set_extras": buf.packed_set_extras[:, :pk].index_select(0, idx_t).float().cpu().numpy(),
            "packed_slot_kind": buf.packed_slot_kind[:, :pk].index_select(0, idx_t).cpu().numpy(),
            "maps_dyn": buf.maps_dyn.index_select(0, idx_t).cpu().numpy(),
            "maps_bid": buf.maps_bid.index_select(0, idx_t).cpu().numpy(),
            "counts": sub_c.astype(np.int32),
            "option_words": buf.option_words.index_select(0, opt_t).cpu().numpy(),
            "option_cards": buf.option_cards.index_select(0, opt_t).cpu().numpy(),
            "option_numbers": buf.option_numbers.index_select(0, opt_t).cpu().numpy(),
            "option_cell_ids": buf.option_cell_ids.index_select(0, opt_t).cpu().numpy(),
            "option_packed_slots": buf.option_packed_slots.index_select(0, opt_t).cpu().numpy(),
            "option_build_cat": buf.option_build_cat.index_select(0, opt_t).cpu().numpy(),
        }
        ds_sub = RaggedPolicyDataset(data, pack_len=pk)
        precompute_anchor_logp(anchor_net, ds_sub, device, use_bf16=use_bf16)
        return ds_sub

    # Split strictly by slot_id so train & val non-strategic frames come from disjoint games
    slots_ns = buf.slot_id_cpu[ns_idx]
    half_slot = max(1, int(envs) // 2)
    tr_ns = ns_idx[slots_ns < half_slot]
    va_ns = ns_idx[slots_ns >= half_slot]
    if len(tr_ns) < 4 or len(va_ns) < 4:
        mid = len(ns_idx) // 2
        tr_ns, va_ns = ns_idx[:mid], ns_idx[mid:]
    return _build_sub(tr_ns), _build_sub(va_ns)


def _segment_masked_log_softmax(
    logits: torch.Tensor, mask: torch.Tensor, owner: torch.Tensor, bsz: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-segment `log_softmax` strictly over `mask == True` entries (zero grad through max-shift)."""
    m_f = mask.to(logits.dtype)
    masked_l = torch.where(mask, logits, torch.full_like(logits, -1e9))
    with torch.no_grad():
        seg_max = torch.full((bsz,), -1e9, dtype=logits.dtype, device=logits.device)
        seg_max.scatter_reduce_(0, owner, masked_l.detach(), reduce="amax", include_self=True)
        cnt = torch.zeros((bsz,), dtype=logits.dtype, device=logits.device)
        cnt.scatter_add_(0, owner, m_f)
    shifted = (logits - seg_max.index_select(0, owner)).clamp(min=-80.0, max=80.0)
    exp_m = torch.exp(shifted) * m_f
    seg_sum = torch.zeros((bsz,), dtype=logits.dtype, device=logits.device)
    seg_sum.scatter_add_(0, owner, exp_m)
    log_z = seg_max + torch.log(seg_sum.clamp_min(1e-30))
    log_p_m = torch.where(mask, logits - log_z.index_select(0, owner), torch.zeros_like(logits))
    return log_p_m, cnt


def compute_exit_loss(
    logp_full: torch.Tensor,
    owner: torch.Tensor,
    targets: dict[str, torch.Tensor],
    *,
    bsz: int,
    tau_q: float,
    mass_coef: float,
    anchor_kl_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sprint 4B unbiased `w=1.0` C-way CRN-centered Q-softmax + mass conservation + confirmation + anchor KL."""
    dev = logp_full.device
    cand_mask = targets["cand_mask"] > 0
    cand_q_raw = torch.nan_to_num(targets["cand_q"], nan=0.0, posinf=0.0, neginf=0.0)
    prior_prob = targets["prior_prob"].clamp_min(0.0)
    anchor_logp = targets["anchor_logp"]
    was_searched = targets["was_searched"] > 0

    # 1. C-way teacher distribution `p_teach = softmax((Q(c) - mean_C(Q)) / tau_q)` strictly over `cand_mask`
    with torch.no_grad():
        c_f = cand_mask.float()
        c_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        c_cnt.scatter_add_(0, owner, c_f)
        q_sum = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        q_sum.scatter_add_(0, owner, cand_q_raw * c_f)
        q_mean = q_sum / c_cnt.clamp_min(1.0)
        q_scaled = (cand_q_raw - q_mean.index_select(0, owner)) / max(1e-4, float(tau_q))
        log_p_teach, _ = _segment_masked_log_softmax(q_scaled, cand_mask, owner, bsz)
        p_teach = torch.where(cand_mask, torch.exp(log_p_teach), torch.zeros_like(log_p_teach))
        is_searched_multi = was_searched & (c_cnt >= 1.5)

    # 2. Conditional student log-softmax strictly over searched subset C: `KL(p_teach || p_theta|_C)`
    log_p_theta_c, _ = _segment_masked_log_softmax(logp_full, cand_mask, owner, bsz)
    kl_q_seg = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    kl_q_seg.scatter_add_(0, owner, p_teach * (log_p_teach - log_p_theta_c))

    # 3. Probability-mass conservation `KL_bern(sum_C prior || sum_C p_theta)` so mass doesn't leak outside C
    p_full = torch.exp(logp_full)
    mass_theta = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    mass_theta.scatter_add_(0, owner, p_full * cand_mask.float())
    mass_theta = mass_theta.clamp(1e-6, 1.0 - 1e-6)
    with torch.no_grad():
        mass_ref = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        mass_ref.scatter_add_(0, owner, prior_prob * cand_mask.float())
        mass_ref = mass_ref.clamp(1e-6, 1.0 - 1e-6)
        h_ref = -(mass_ref * torch.log(mass_ref) + (1.0 - mass_ref) * torch.log(1.0 - mass_ref))
    bce_mass = -(mass_ref * torch.log(mass_theta) + (1.0 - mass_ref) * torch.log(1.0 - mass_theta))
    kl_mass_seg = (bce_mass - h_ref).clamp_min(0.0)

    # 4. Skipped high-confidence confirmation frames (`was_searched == 0` or `|C| < 2`): `KL(prior || p_theta)`
    with torch.no_grad():
        pr_sum = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        pr_sum.scatter_add_(0, owner, prior_prob)
        prior_norm = prior_prob / pr_sum.clamp_min(1e-12).index_select(0, owner)
    kl_conf_seg = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    kl_conf_seg.scatter_add_(
        0, owner, prior_norm * (torch.log(prior_norm.clamp_min(1e-12)) - logp_full)
    )
    kl_conf_seg = kl_conf_seg.clamp_min(0.0)

    # 5. UNBIASED `w = 1.0` average across ALL strategic frames (ZERO override upweighting!)
    l_strat_seg = torch.where(is_searched_multi, kl_q_seg + float(mass_coef) * kl_mass_seg, kl_conf_seg)
    l_strat = l_strat_seg.mean()

    # 6. Global anchor KL vs frozen `3.0B` anchor on ALL strategic frames
    with torch.no_grad():
        p_anch = torch.exp(anchor_logp)
    kl_anch_seg = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    kl_anch_seg.scatter_add_(0, owner, p_anch * (anchor_logp - logp_full))
    l_anch = kl_anch_seg.clamp_min(0.0).mean()

    total_loss = l_strat + float(anchor_kl_coef) * l_anch
    with torch.no_grad():
        sm_f = is_searched_multi.float()
        cf_f = (~is_searched_multi).float()
        info = {
            "l_q": float((kl_q_seg * sm_f).sum().item() / sm_f.sum().clamp_min(1.0).item()),
            "l_mass": float((kl_mass_seg * sm_f).sum().item() / sm_f.sum().clamp_min(1.0).item()),
            "l_conf": float((kl_conf_seg * cf_f).sum().item() / cf_f.sum().clamp_min(1.0).item()),
            "l_anch": float(l_anch.item()),
        }
    return total_loss, info


@torch.no_grad()
def evaluate_non_strategic_kl(
    eval_net: FastArkNovaPPONet,
    ns_ds: RaggedPolicyDataset | None,
    device: torch.device,
    *,
    use_bf16: bool,
) -> float:
    """Measure exact `KL(p_anchor || p_theta)` on held-out non-strategic (`act_build/discard/take`) frames."""
    if ns_ds is None or ns_ds.n_samples == 0:
        return 0.0
    eval_net.eval()
    is_cuda = device.type == "cuda"
    kl_sum = 0.0
    n_tot = 0
    for s in range(0, ns_ds.n_samples, 256):
        e = min(ns_ds.n_samples, s + 256)
        idx = np.arange(s, e, dtype=np.int64)
        batch, tgts, pk = ns_ds.gather_minibatch(idx, device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logp, owner = _forward_policy_logp(eval_net, batch, pk)
        anch_lp = tgts["anchor_logp"]
        p_anch = torch.exp(anch_lp)
        kl_seg = torch.zeros((e - s,), dtype=torch.float32, device=device)
        kl_seg.scatter_add_(0, owner, p_anch * (anch_lp - logp))
        kl_sum += float(kl_seg.clamp_min(0.0).sum().item())
        n_tot += e - s
    return round(kl_sum / float(max(1, n_tot)), 6)


@torch.no_grad()
def evaluate_exit_val(
    eval_net: FastArkNovaPPONet,
    ds: RaggedPolicyDataset,
    val_idx: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool,
    ns_val_ds: RaggedPolicyDataset | None = None,
) -> dict[str, float]:
    """Compute leak-free deal-disjoint validation metrics: `val_dq_gain`, `val_cf`, `val_ent`, `val_non_strat_kl`."""
    eval_net.eval()
    is_cuda = device.type == "cuda"
    dq_gains_c: list[float] = []
    dq_gains_full: list[float] = []
    in_c_hits: list[float] = []
    cf_hits: list[float] = []
    ovr_hits: list[float] = []
    ent_new_l: list[float] = []
    ent_base_l: list[float] = []
    anch_kl_l: list[float] = []

    for s in range(0, len(val_idx), 256):
        ch = val_idx[s : s + 256]
        batch, tgts, pk = ds.gather_minibatch(ch, device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logp, _owner = _forward_policy_logp(eval_net, batch, pk)
        lp_np = logp.cpu().numpy()
        anch_np = tgts["anchor_logp"].cpu().numpy()
        cq_np = tgts["cand_q"].cpu().numpy()
        cm_np = tgts["cand_mask"].cpu().numpy() > 0
        ws_np = tgts["was_searched"].cpu().numpy() > 0
        wo_np = tgts["was_override"].cpu().numpy() > 0
        chosen_np = tgts["chosen_idx"].cpu().numpy()
        greedy_np = tgts["greedy_idx"].cpu().numpy()
        cnts_np = batch["counts"].cpu().numpy()

        off = 0
        for i in range(len(ch)):
            c = int(cnts_np[i])
            lp_i = lp_np[off : off + c]
            al_i = anch_np[off : off + c]
            cq_i = cq_np[off : off + c]
            cm_i = cm_np[off : off + c]
            off += c

            p_i = np.exp(lp_i)
            pa_i = np.exp(al_i)
            ent_new_l.append(float(-(p_i * lp_i).sum()))
            ent_base_l.append(float(-(pa_i * al_i).sum()))
            anch_kl_l.append(float(max(0.0, (pa_i * (al_i - lp_i)).sum())))

            am_new = int(np.argmax(lp_i))
            g_idx = int(greedy_np[i])
            ch_idx = int(chosen_np[i])

            # Confirmation retention: all skipped (`was_searched==0`) + searched confirmed (`was_override==0`)
            if (not ws_np[i]) or (not wo_np[i]):
                cf_hits.append(1.0 if am_new == g_idx else 0.0)
            if ws_np[i] and wo_np[i]:
                ovr_hits.append(1.0 if am_new == ch_idx else 0.0)

            # Exact search Q gain on searched multi-candidate val frames!
            if ws_np[i] and int(cm_i.sum()) >= 2:
                c_pos = np.flatnonzero(cm_i)
                best_new_c = int(c_pos[int(np.argmax(lp_i[c_pos]))])
                best_base_c = int(c_pos[int(np.argmax(al_i[c_pos]))])
                q_new_c = float(cq_i[best_new_c])
                q_base_c = float(cq_i[best_base_c])
                if math.isfinite(q_new_c) and math.isfinite(q_base_c):
                    dq_gains_c.append(q_new_c - q_base_c)
                    in_c = bool(cm_i[am_new])
                    in_c_hits.append(1.0 if in_c else 0.0)
                    q_full = float(cq_i[am_new]) if in_c else (float(cq_i[g_idx]) if cm_i[g_idx] else q_base_c)
                    dq_gains_full.append(q_full - q_base_c)

    ns_kl = evaluate_non_strategic_kl(eval_net, ns_val_ds, device, use_bf16=use_bf16)
    return {
        "val_n": int(len(val_idx)),
        "val_n_searched": int(len(dq_gains_c)),
        "val_dq_gain": round(float(np.mean(dq_gains_c)) if dq_gains_c else 0.0, 6),
        "val_dq_gain_full": round(float(np.mean(dq_gains_full)) if dq_gains_full else 0.0, 6),
        "val_in_c_rate": round(float(np.mean(in_c_hits)) if in_c_hits else 1.0, 5),
        "val_cf": round(float(np.mean(cf_hits)) if cf_hits else 1.0, 5),
        "val_override_adopt": round(float(np.mean(ovr_hits)) if ovr_hits else 0.0, 5),
        "val_ent": round(float(np.mean(ent_new_l)) if ent_new_l else 0.0, 5),
        "val_ent_base": round(float(np.mean(ent_base_l)) if ent_base_l else 0.0, 5),
        "val_anchor_kl": round(float(np.mean(anch_kl_l)) if anch_kl_l else 0.0, 6),
        "val_non_strat_kl": ns_kl,
    }


def _set_exit_trainable(net: FastArkNovaPPONet, *, exit_only: bool) -> list[torch.nn.Parameter]:
    """Toggle trainable parameters: ExIt freezes `build_cat/opt_cell_id/V_world/obs_*/vrank_*`; PPO polish unfreezes policy+V_world."""
    params: list[torch.nn.Parameter] = []
    for name, p in net.named_parameters():
        if exit_only:
            req = not name.startswith(_EXIT_FROZEN_PREFIXES)
        else:
            req = not name.startswith(OBS_MULTIHEAD_PREFIXES + VRANK_PREFIXES + VSEARCH_PREFIXES)
        p.requires_grad_(req)
        if req:
            params.append(p)
    return params


def run_crn_rgsc_ppo_polish(
    net: FastArkNovaPPONet,
    ema: ModelEMA,
    anchor_net: FastArkNovaPPONet,
    device: torch.device,
    *,
    rollouts: int,
    envs_per_pool: int,
    num_pools: int,
    horizon: int,
    lr: float,
    anchor_kl_coef: float,
    rgsc_restart_prob: float,
    map_pool: list[str],
    map_weights: list[float] | None,
    seed: int,
    num_threads: int,
    minibatch_size: int,
    use_bf16: bool,
) -> dict[str, Any]:
    """Short `Turn-stratified TTL=1 RGSC` PPO polish keeping `act_build / discard_hand / take_card` & `V_world` calibrated."""
    if int(rollouts) <= 0:
        return {"rollouts": 0, "decisions": 0}
    t0 = time.perf_counter()
    ppo_params = _set_exit_trainable(net, exit_only=False)
    decay_p = [p for p in ppo_params if p.ndim >= 2]
    nodecay_p = [p for p in ppo_params if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 1e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=float(lr),
        eps=1e-5,
    )
    max_steps = int(num_pools) * int(envs_per_pool) * int(horizon)
    rbuf = GpuRolloutBuffer(
        max_steps=max_steps,
        device=device,
        encoder_version=net.encoder_version,
        max_seats=net.max_seats,
        privileged=net.privileged,
        collect_inc_aux=bool(net.use_inc_aux),
    )
    col = PipelinedPpoCollector(
        envs_per_pool=int(envs_per_pool),
        base_seed=int(seed),
        num_threads=int(num_threads),
        encoder_version=net.encoder_version,
        privileged=net.privileged,
        pool_fraction=0.0,
        init_pool_active=False,
        max_decisions=2500,
        device=device,
        num_pools=int(num_pools),
        map_pool=map_pool,
        map_weights=map_weights,
        collect_inc_aux=bool(net.use_inc_aux),
        rgsc_restart_prob=float(rgsc_restart_prob),
        rgsc_min_turn=12,
        rgsc_max_turn=30,
    )
    rng = np.random.default_rng(int(seed) + 77)
    tot_dec = 0
    last_ev_win = 0.0
    last_kl = 0.0
    for _r in range(int(rollouts)):
        rs = col.collect_rollout(
            rbuf,
            net,
            None,
            horizon=int(horizon),
            use_bf16=use_bf16,
            gamma=0.995,
            lam=0.95,
            turn_gae=True,
            margin_reward_coef=0.05,
            collect_aux=bool(net.use_aux_heads),
            collect_inc_aux=bool(net.use_inc_aux),
        )
        tot_dec += int(rs["n_decisions"])
        last_ev_win = float(rs["ev_win"])
        us = ppo_update(
            net,
            optimizer,
            rbuf,
            rng,
            epochs=2,
            minibatch_size=int(minibatch_size),
            surrogate="spo",
            clip_eps=0.18,
            dual_clip=3.0,
            target_kl=0.015,
            ent_coef=0.005,
            build_ent_scale=0.15,
            upgrade_ent_mult=1.0,
            val_coef=0.5,
            mgn_coef=0.25,
            obs_val_coef=0.0,
            aux_coef=0.05 if net.use_aux_heads else 0.0,
            max_grad_norm=0.5,
            use_bf16=use_bf16,
            inc_aux_world_coef=0.15 if net.use_inc_aux else 0.0,
            anchor_net=anchor_net,
            anchor_kl_coef=float(anchor_kl_coef),
            clutch_turn_weighting=True,
        )
        last_kl = float(us.get("approx_kl", 0.0))
        ema.update(net)

    del rbuf, col, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "rollouts": int(rollouts),
        "decisions": tot_dec,
        "last_ev_win": round(last_ev_win, 4),
        "last_kl": round(last_kl, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plan 2 Online Strategic-Frame Macro-ExIt (`M0b`) + Interleaved Turn-stratified TTL=1 RGSC PPO."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Starting & frozen anchor champion checkpoint (e.g. ema_2400M.pt)")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory for iter checkpoints & best_exit.pt")
    ap.add_argument("--out-json", type=str, default="", help="JSON summary report path (defaults to <out-dir>/exit_report.json)")
    ap.add_argument("--no-ema", action="store_true", default=False)
    # Outer loop & M0b ExIt collection
    ap.add_argument("--iters", type=int, default=4, help="Outer ExIt iterations")
    ap.add_argument("--games-per-iter", type=int, default=1200, help="Both-sided M0b games collected per iteration")
    ap.add_argument("--batch-games", type=int, default=128, help="Concurrent games per MacroH2HRunner chunk")
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--exit-buf-cap", type=int, default=65536)
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--map-weights", type=str, default="")
    ap.add_argument("--search-k", type=int, default=4, help="M0b num_worlds")
    ap.add_argument("--search-h", type=int, default=4, help="M0b horizon_turns")
    ap.add_argument("--frame-scope", type=int, default=1, help="M0b playout frame_scope (0=strategic, 1=Gate-0 M0b)")
    ap.add_argument("--search-p1-thresh", type=float, default=0.96, help="M0b skip_p1_thresh")
    ap.add_argument("--search-max-cands", type=int, default=4)
    # Sprint 4B ExIt supervised loss
    ap.add_argument("--tau-q", type=float, default=0.04, help="CRN-centered Q-softmax temperature")
    ap.add_argument("--mass-coef", type=float, default=0.25, help="Probability-mass conservation KL weight")
    ap.add_argument("--anchor-kl-coef", type=float, default=0.015, help="Global anchor KL weight vs frozen 3.0B")
    ap.add_argument("--non-strategic-kl-coef", type=float, default=0.25, help="Non-strategic (act_build/discard) KL pin weight")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--exit-epochs", type=int, default=2)
    ap.add_argument("--exit-lr", type=float, default=2.0e-5)
    ap.add_argument("--minibatch-size", type=int, default=256)
    ap.add_argument("--ema-decay", type=float, default=0.90)
    # Interleaved Turn-stratified TTL=1 RGSC PPO polish
    ap.add_argument("--ppo-polish-rollouts", type=int, default=80, help="Short Turn-stratified TTL=1 RGSC PPO rollouts/iter (0 to skip)")
    ap.add_argument("--ppo-envs-per-pool", type=int, default=1024)
    ap.add_argument("--ppo-num-pools", type=int, default=2, choices=[1, 2])
    ap.add_argument("--ppo-horizon", type=int, default=32)
    ap.add_argument("--ppo-lr", type=float, default=1.5e-5)
    ap.add_argument("--ppo-minibatch-size", type=int, default=2048)
    ap.add_argument("--rgsc-restart-prob", type=float, default=0.15)
    # Evaluation
    ap.add_argument("--eval-0sim-games", type=int, default=1000, help="0-sim greedy H2H games vs 3.0B base (0 to skip)")
    ap.add_argument("--eval-search-games", type=int, default=100, help="Search-vs-Search H2H games vs 3.0B base (0 to skip)")
    ap.add_argument("--eval-search-preset", type=str, default="m0b", help="'m0b' or any build_v5_macro_spec preset ('e0')")
    # Runtime
    ap.add_argument("--cuda-graph", action="store_true", default=False)
    ap.add_argument("--allow-rocm", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20265000)
    ap.add_argument("--eval-seed", type=int, default=20266000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    span_train = max(1, int(args.iters) * max(1000, int(args.games_per_iter)))
    assert_non_holdout_seed_range("seed", args.seed, span_train)
    assert_non_holdout_seed_range("eval_seed", args.eval_seed, max(1000, int(args.eval_0sim_games) + int(args.eval_search_games)))

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json.strip()) if args.out_json.strip() else (out_dir / "exit_report.json")

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB")
        t0 = time.perf_counter()

        anchor_net, meta = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
        anchor_net.eval()
        for p in anchor_net.parameters():
            p.requires_grad_(False)

        net = copy.deepcopy(anchor_net)
        map_pool = parse_map_pool_arg(args.map_pool)
        map_weights: list[float] | None = None
        if args.map_weights.strip():
            mw_tok = args.map_weights.strip().lower()
            if mw_tok in ("family_balanced", "family", "17family"):
                map_weights = list(arknova_rs.family_balanced_weights(map_pool))
            elif mw_tok != "uniform":
                map_weights = [float(x.strip()) for x in args.map_weights.split(",") if x.strip()]
        if map_pool != ["map0"]:
            anchor_net.fixed_board_id = None
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None

        ema = ModelEMA(net, decay=args.ema_decay)
        m0b_spec = build_m0b_spec(
            max_seats=net.max_seats,
            v18_housing=(net.encoder_version >= 18),
            search_k=args.search_k,
            search_h=args.search_h,
            frame_scope=args.frame_scope,
            search_p1_thresh=args.search_p1_thresh,
            max_cands=args.search_max_cands,
        )
        greedy_spec = build_v5_macro_spec(
            preset="greedy", max_seats=net.max_seats, v18_housing=(net.encoder_version >= 18)
        )
        eval_search_spec = (
            m0b_spec
            if args.eval_search_preset.strip().lower() == "m0b"
            else build_v5_macro_spec(
                preset=args.eval_search_preset,
                max_seats=net.max_seats,
                v18_housing=(net.encoder_version >= 18),
                obs_value=False,
                overrides={"time_budget_ms": 0},
            )
        )

        # Harvest non-strategic anchor frames ONCE (act_build / discard_hand / take_card)
        ns_train_ds, ns_val_ds = collect_non_strategic_anchor_dataset(
            anchor_net,
            device,
            seed=args.seed + 900001,
            map_pool=map_pool,
            num_threads=args.threads,
            use_bf16=use_bf16,
            envs=16 if device.type == "cuda" else 4,
            horizon=48 if device.type == "cuda" else 32,
        )
        print(
            f"[TRAIN_STRATEGIC_EXIT INIT] src={Path(args.ckpt).name} | iters={args.iters} | "
            f"games/iter={args.games_per_iter} (M0b K={args.search_k}, H={args.search_h}, scope={args.frame_scope}) | "
            f"tau_q={args.tau_q} mass={args.mass_coef} anch_kl={args.anchor_kl_coef} ns_kl={args.non_strategic_kl_coef} | "
            f"ns_anchor=(tr={ns_train_ds.n_samples if ns_train_ds else 0}, va={ns_val_ds.n_samples if ns_val_ds else 0}) | "
            f"ppo_polish={args.ppo_polish_rollouts}r | MemAvail={mem:.2f}GiB",
            flush=True,
        )

        iter_reports: list[dict[str, Any]] = []
        best_ckpt_path = ""
        best_0sim_wr = 0.50
        best_val_dq = 0.0
        rng = np.random.default_rng(args.seed + 505)

        for it in range(1, int(args.iters) + 1):
            it_t0 = time.perf_counter()
            it_seed = int(args.seed) + (it - 1) * max(2000, int(args.games_per_iter))
            print(f"\n=== [EXIT ITER {it}/{args.iters}] Collecting {args.games_per_iter} M0b games (seed={it_seed}) ===", flush=True)

            # A. Collect both-sided M0b strategic samples
            ds, col_stats = collect_exit_games(
                ema.ema,
                device,
                spec=m0b_spec,
                n_games=args.games_per_iter,
                batch_games=args.batch_games,
                seed_base=it_seed,
                map_pool=map_pool,
                num_threads=args.threads,
                max_batch_size=args.max_batch_size,
                exit_buf_cap=args.exit_buf_cap,
                use_bf16=use_bf16,
                cuda_graph=args.cuda_graph,
                allow_rocm=args.allow_rocm,
            )
            precompute_anchor_logp(anchor_net, ds, device, use_bf16=use_bf16)

            # B. 100% deal-disjoint 90/10 split
            tr_idx, va_idx = split_by_deal_seed(
                ds.data["deal_seed"], ds.data["game_id"], val_frac=args.val_frac, seed=it_seed + 131
            )
            pre_val = evaluate_exit_val(ema.ema, ds, va_idx, device, use_bf16=use_bf16, ns_val_ds=ns_val_ds)
            print(
                f"  [COLLECTED] {json.dumps(col_stats)} | split=(tr={len(tr_idx):,}, va={len(va_idx):,}) | "
                f"pre_val_dq={pre_val['val_dq_gain']:+.5f} pre_cf={pre_val['val_cf']:.4f}",
                flush=True,
            )

            # C. Sprint 4B Guardrailed ExIt Supervised Epochs (freeze non-strategic & value heads!)
            exit_params = _set_exit_trainable(net, exit_only=True)
            exit_frozen_snap = {
                n: p.detach().clone()
                for n, p in net.named_parameters()
                if n.startswith(_EXIT_FROZEN_PREFIXES)
            }
            decay_p = [p for p in exit_params if p.ndim >= 2]
            nodecay_p = [p for p in exit_params if p.ndim < 2]
            exit_opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 1e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=float(args.exit_lr),
                eps=1e-5,
            )

            mb_sz = max(2, min(len(tr_idx), int(args.minibatch_size)))
            lq_acc = lm_acc = lc_acc = la_acc = lns_acc = 0.0
            n_upd = 0
            for _ep in range(int(args.exit_epochs)):
                net.train()
                # Keep frozen value/obs/build modules strictly in eval()
                for mod_name in ("value_trunk", "val_head", "mgn_head", "obs_value_trunk", "obs_belief_trunk", "vrank_mlp", "build_cat"):
                    m = getattr(net, mod_name, None)
                    if m is not None:
                        m.eval()
                perm = rng.permutation(tr_idx)
                for s in range(0, len(perm), mb_sz):
                    ch = perm[s : s + mb_sz]
                    if len(ch) < 2:
                        continue
                    batch, tgts, pk = ds.gather_minibatch(ch, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logp, owner = _forward_policy_logp(net, batch, pk)
                        loss, linfo = compute_exit_loss(
                            logp,
                            owner,
                            tgts,
                            bsz=len(ch),
                            tau_q=args.tau_q,
                            mass_coef=args.mass_coef,
                            anchor_kl_coef=args.anchor_kl_coef,
                        )
                        l_ns_val = 0.0
                        if (
                            float(args.non_strategic_kl_coef) > 0.0
                            and ns_train_ds is not None
                            and ns_train_ds.n_samples >= 2
                        ):
                            ns_k = min(ns_train_ds.n_samples, max(8, mb_sz // 4))
                            ns_ch = rng.choice(ns_train_ds.n_samples, size=ns_k, replace=False)
                            ns_b, ns_t, ns_pk = ns_train_ds.gather_minibatch(ns_ch, device)
                            ns_lp, ns_own = _forward_policy_logp(net, ns_b, ns_pk)
                            ns_anch = ns_t["anchor_logp"]
                            p_ns_a = torch.exp(ns_anch)
                            kl_ns_seg = torch.zeros((ns_k,), dtype=torch.float32, device=device)
                            kl_ns_seg.scatter_add_(0, ns_own, p_ns_a * (ns_anch - ns_lp))
                            l_ns = kl_ns_seg.clamp_min(0.0).mean()
                            loss = loss + float(args.non_strategic_kl_coef) * l_ns
                            l_ns_val = float(l_ns.detach().item())

                    exit_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(exit_params, 1.0)
                    exit_opt.step()
                    ema.update(net)

                    lq_acc += linfo["l_q"]
                    lm_acc += linfo["l_mass"]
                    lc_acc += linfo["l_conf"]
                    la_acc += linfo["l_anch"]
                    lns_acc += l_ns_val
                    n_upd += 1

            # Assert exact 0.00e+00 drift on `build_cat / opt_cell_id / V_world / obs_* / vrank_*` during ExIt!
            exit_frozen_drift = 0.0
            for name, p in net.named_parameters():
                if name in exit_frozen_snap:
                    exit_frozen_drift = max(exit_frozen_drift, float((p.detach() - exit_frozen_snap[name]).abs().max().item()))
            assert exit_frozen_drift == 0.0, f"ExIt mutated frozen non-strategic/value weights: {exit_frozen_drift}"

            post_exit_val = evaluate_exit_val(ema.ema, ds, va_idx, device, use_bf16=use_bf16, ns_val_ds=ns_val_ds)
            print(
                f"  [POST-EXIT] steps={n_upd} | lq={lq_acc/max(1,n_upd):.4f} lmass={lm_acc/max(1,n_upd):.4f} "
                f"lconf={lc_acc/max(1,n_upd):.4f} lanch={la_acc/max(1,n_upd):.4f} lns={lns_acc/max(1,n_upd):.4f} | "
                f"val_dq_gain={post_exit_val['val_dq_gain']:+.5f} val_cf={post_exit_val['val_cf']:.4f} "
                f"val_ent={post_exit_val['val_ent']:.4f} val_ns_kl={post_exit_val['val_non_strat_kl']:.5f} "
                f"(frozen_non_strat_drift={exit_frozen_drift:.1e})",
                flush=True,
            )

            # Release ExIt optimizer before PPO polish
            del exit_opt, exit_frozen_snap
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # D. Interleaved short Turn-stratified TTL=1 RGSC PPO polish
            ppo_stats = run_crn_rgsc_ppo_polish(
                net,
                ema,
                anchor_net,
                device,
                rollouts=args.ppo_polish_rollouts,
                envs_per_pool=args.ppo_envs_per_pool,
                num_pools=args.ppo_num_pools,
                horizon=args.ppo_horizon,
                lr=args.ppo_lr,
                anchor_kl_coef=args.anchor_kl_coef,
                rgsc_restart_prob=args.rgsc_restart_prob,
                map_pool=map_pool,
                map_weights=map_weights,
                seed=it_seed + 500000,
                num_threads=args.threads,
                minibatch_size=args.ppo_minibatch_size,
                use_bf16=use_bf16,
            )
            final_val = (
                evaluate_exit_val(ema.ema, ds, va_idx, device, use_bf16=use_bf16, ns_val_ds=ns_val_ds)
                if args.ppo_polish_rollouts > 0
                else post_exit_val
            )
            del ds

            # E. Evaluation: 0-sim H2H vs 3.0B base + Search-vs-Search H2H vs 3.0B base
            eval_0sim: dict[str, Any] | None = None
            eval_0sim_wr = 0.5
            eval_0sim_vp = 0.0
            if int(args.eval_0sim_games) > 0:
                n_d0 = max(1, int(args.eval_0sim_games) // 2)
                eval_0sim = run_macro_v5_h2h(
                    f"exit_it{it}_0sim_vs_base",
                    ema.ema,
                    anchor_net,
                    device,
                    spec_a=greedy_spec,
                    spec_b=greedy_spec,
                    n_deals=n_d0,
                    seed_base=int(args.eval_seed),
                    num_threads=args.threads,
                    max_batch_size=args.max_batch_size,
                    map_pool=map_pool,
                    use_bf16=use_bf16,
                    cuda_graph=args.cuda_graph,
                    allow_rocm=args.allow_rocm,
                )
                eval_0sim_wr = float(eval_0sim.get("paired_wr", 0.5))
                eval_0sim_vp = float(eval_0sim.get("paired_vp", 0.0))
                print(
                    f"  [EVAL 0-SIM ({2*n_d0}g vs 3.0B)] WR={eval_0sim_wr:.4f}±{eval_0sim.get('se_wr',0):.4f} | "
                    f"VP={eval_0sim_vp:+.2f}±{eval_0sim.get('se_vp',0):.2f} (p={eval_0sim.get('p_vp',1):.4f})",
                    flush=True,
                )
                eval_0sim = {k: v for k, v in eval_0sim.items() if k != "per_game"}

            eval_search: dict[str, Any] | None = None
            eval_search_wr = 0.5
            eval_search_vp = 0.0
            if int(args.eval_search_games) > 0:
                n_ds = max(1, int(args.eval_search_games) // 2)
                eval_search = run_macro_v5_h2h(
                    f"exit_it{it}_search_vs_base",
                    ema.ema,
                    anchor_net,
                    device,
                    spec_a=eval_search_spec,
                    spec_b=eval_search_spec,
                    n_deals=n_ds,
                    seed_base=int(args.eval_seed) + 10000,
                    num_threads=args.threads,
                    max_batch_size=args.max_batch_size,
                    map_pool=map_pool,
                    use_bf16=use_bf16,
                    cuda_graph=args.cuda_graph,
                    allow_rocm=args.allow_rocm,
                )
                eval_search_wr = float(eval_search.get("paired_wr", 0.5))
                eval_search_vp = float(eval_search.get("paired_vp", 0.0))
                print(
                    f"  [EVAL SEARCH ({args.eval_search_preset}, {2*n_ds}g vs 3.0B)] "
                    f"WR={eval_search_wr:.4f}±{eval_search.get('se_wr',0):.4f} | "
                    f"VP={eval_search_vp:+.2f}±{eval_search.get('se_vp',0):.2f} (p={eval_search.get('p_vp',1):.4f})",
                    flush=True,
                )
                eval_search = {k: v for k, v in eval_search.items() if k != "per_game"}

            # F. Save iter checkpoint & conditionally promote `best_exit.pt`
            it_meta = dict(meta)
            it_meta.update(
                {
                    "exit_iter": it,
                    "exit_src_ckpt": str(args.ckpt),
                    "exit_val": final_val,
                    "exit_ppo_polish": ppo_stats,
                    "exit_eval_0sim_wr": eval_0sim_wr,
                    "exit_eval_0sim_vp": eval_0sim_vp,
                    "exit_eval_search_wr": eval_search_wr,
                    "exit_eval_search_vp": eval_search_vp,
                }
            )
            it_ckpt = out_dir / f"iter_{it:02d}.pt"
            save_ppo_checkpoint(it_ckpt, ema.ema, ema=ema, optimizer=None, meta=it_meta)

            qualifies_dq = float(final_val["val_dq_gain"]) > 0.0
            qualifies_0sim = (int(args.eval_0sim_games) == 0) or (eval_0sim_wr > 0.50)
            improved = (
                (eval_0sim_wr > best_0sim_wr)
                if int(args.eval_0sim_games) > 0
                else (float(final_val["val_dq_gain"]) > best_val_dq)
            )
            saved_best = bool(qualifies_dq and qualifies_0sim and improved)
            if saved_best:
                best_0sim_wr = eval_0sim_wr
                best_val_dq = float(final_val["val_dq_gain"])
                best_p = out_dir / "best_exit.pt"
                save_ppo_checkpoint(best_p, ema.ema, ema=ema, optimizer=None, meta=it_meta)
                best_ckpt_path = str(best_p)
                print(
                    f"  [NEW BEST SAVED] {best_p} (val_dq_gain={best_val_dq:+.5f}, 0sim_wr={eval_0sim_wr:.4f})",
                    flush=True,
                )

            rec = {
                "iter": it,
                "ckpt": str(it_ckpt),
                "collect": col_stats,
                "exit_frozen_non_strat_drift": exit_frozen_drift,
                "pre_val": pre_val,
                "post_exit_val": post_exit_val,
                "ppo_polish": ppo_stats,
                "val_dq_gain": final_val["val_dq_gain"],
                "val_dq_gain_full": final_val["val_dq_gain_full"],
                "val_in_c_rate": final_val["val_in_c_rate"],
                "val_cf": final_val["val_cf"],
                "val_override_adopt": final_val["val_override_adopt"],
                "val_ent": final_val["val_ent"],
                "val_non_strat_kl": final_val["val_non_strat_kl"],
                "eval_0sim_wr": eval_0sim_wr,
                "eval_0sim_vp": eval_0sim_vp,
                "eval_search_wr": eval_search_wr,
                "eval_search_vp": eval_search_vp,
                "eval_0sim": eval_0sim,
                "eval_search": eval_search,
                "saved_best": saved_best,
                "iter_elapsed_s": round(time.perf_counter() - it_t0, 2),
            }
            iter_reports.append(rec)

            # Crash-safe incremental JSON flush after every iteration
            report = {
                "src_ckpt": str(args.ckpt),
                "out_dir": str(out_dir),
                "best_ckpt": best_ckpt_path,
                "iters": iter_reports,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(f"[TRAIN_STRATEGIC_EXIT DONE] best_ckpt={best_ckpt_path or '(none qualified)'} | report={out_json}", flush=True)

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"train_strategic_exit {Path(args.ckpt).name}", vram_est_gb=5.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
