#!/usr/bin/env python3
"""Track #3 (`Vrank-M4`) Sharded Dual-Horizon Post-Leaf CRN Data Collector.

Collects statistically unbiased Paired-CRN sibling snapshots (`t+8` 45% TD anchor + `t+H` 55% leaf)
via `arknova_rs.PostLeafCollectorRunner` + `PostLeafContinuationRunner` (zero value bootstrapping,
fresh `K_pair=4` CRN worlds via `constrained_determinize_v2_with_belief`, Canonical 12-Target aux
schema shared identically with Track #4).

Strictly enforces disjoint training seeds (`seed_base >= 20310000`), sharded `.npz` checkpointing
every `--shard-games` games (default 250) with `--resume`, and unconditional per-shard integrity
assertions (zero NaN/Inf, exact post-final-break zeroing when `rem_breaks == 0`).

Usage:
  # Stage C1 Pilot (500 games = 350 Light-Titan vs Greedy + 150 mirror, ~1.6-2.2h L4 / ~60m A100)
  python3 collect_vrank_data.py --ckpt /ema_3000M.pt --out-dir /content/research_opt/vrank_data/c1 --stage c1 --terminal-anchor-mode 1

  # Stage C2 Full (+1,500 games -> 2,000 games total, resuming cleanly over C1 shards)
  python3 collect_vrank_data.py --ckpt /ema_3000M.pt --out-dir /content/research_opt/vrank_data/full --stage c2 --terminal-anchor-mode 1 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
for _candidate in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_FILE.parents[2] / "arknova-rs"),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import load_any_model
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_bench import (
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_value_only,
)

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

# Sacred Holdout & Dev seeds that Track #3 data collection MUST NEVER touch!
FORBIDDEN_SEED_RANGES = (
    (20261209, 20261209 + 2000),
    (20261219, 20261219 + 2000),
    (20261300, 20261300 + 2000),
    (20262000, 20262000 + 2000),
)

ALL_10_MAPS = [
    "map0", "plana", "plan1a", "plan2a", "plan3a",
    "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
]


def _assert_disjoint_seeds(seed_base: int, n_games: int) -> None:
    lo, hi = int(seed_base), int(seed_base) + int(n_games)
    for flo, fhi in FORBIDDEN_SEED_RANGES:
        if lo < fhi and hi > flo:
            raise ValueError(
                f"SEED CONTAMINATION REFUSAL: collection range [{lo}, {hi}) overlaps "
                f"forbidden Dev/Holdout range [{flo}, {fhi})! Use seed_base >= 20310000."
            )


def _parse_maps(raw: str) -> list[str]:
    s = raw.strip().lower()
    if s in ("10maps", "all10", "all"):
        return list(ALL_10_MAPS)
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _light_titan_spec(terminal_anchor_mode: int, v18_housing: bool = True) -> dict[str, Any]:
    """Track #3 `Light-Titan-v42` collector preset (`5.0x` fewer NN/dec than Gen4_Titan)."""
    return {
        "kind": "macro",
        "v18_housing": bool(v18_housing),
        "privileged": True,
        "num_worlds": 8,
        "horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 6,
        "opening_worlds": 12,
        "opening_horizon_turns": 14,
        "opening_max_cands": 8,
        "endgame_vp_thresh": -22,
        "endgame_worlds": 12,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.90,
        "endgame_skip_p1_thresh": 0.985,
        "turn_skip_p1_thresh": 0.95,
        "min_cand_prob": 0.015,
        "frame_scope": 1,
        "prior_weight": 0.008,
        "term_mgn_w": 0.15,
        "expand_turn_macros": 2,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.70,
        "me_next_cands": 0,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "verify_extra_worlds": 0,
        "verify_stage3_worlds": 0,
        "terminal_anchor_mode": int(terminal_anchor_mode),
        "use_public_info_v2": True,
    }


def _ragged_argmax(logp_np: np.ndarray, counts_np: np.ndarray) -> np.ndarray:
    b = int(counts_np.shape[0])
    out = np.empty(b, dtype=np.int32)
    off = 0
    for i in range(b):
        c = int(counts_np[i])
        out[i] = int(np.argmax(logp_np[off : off + c]))
        off += c
    return out


def _validate_and_save_shard(
    encoded: dict[str, Any],
    out_npz: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    num_pairs = int(encoded["num_pairs"])
    if num_pairs == 0:
        raise RuntimeError(f"Shard {out_npz.name} produced 0 valid pairs!")

    for key in ("scalars", "packed_set_extras", "priv_positions", "priv_scalars", "z_leaf", "aux_targets"):
        arr = encoded[key]
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in shard {out_npz.name} key='{key}'!")

    aux = encoded["aux_targets"]  # [P, 2, 12]
    is_term = encoded["is_terminal"]  # [P, 2] uint8
    non_term_mask = is_term == 0
    rem_breaks_zero = (aux[:, :, 4] == 0.0) & non_term_mask
    if np.any(rem_breaks_zero):
        max_post_break_inc = float(np.max(np.abs(aux[rem_breaks_zero][:, :4])))
        if max_post_break_inc != 0.0:
            raise RuntimeError(
                f"Post-final-break zeroing invariant violated: max |inc|={max_post_break_inc} when rem_breaks==0!"
            )

    # Compute root-aligned delta_z_root diagnostic
    leaf_sign = encoded["leaf_sign"].astype(np.float32)  # [P, 2]
    z_leaf = encoded["z_leaf"].astype(np.float32)  # [P, 2]
    delta_z_root = leaf_sign[:, 0] * z_leaf[:, 0] - leaf_sign[:, 1] * z_leaf[:, 1]
    decisive_frac = float(np.mean(np.abs(delta_z_root) >= 0.25))
    snap_h = encoded["snap_horizon"]
    n_mid = int(np.sum(snap_h == 8))
    n_leaf = int(num_pairs - n_mid)

    # Compact float16 for packed_set_extras (halves disk with < 1e-4 precision error)
    save_dict = {
        "scalars": encoded["scalars"].astype(np.float32, copy=False),
        "context": encoded["context"].astype(np.int16, copy=False),
        "packed_card_ids": encoded["packed_card_ids"].astype(np.int16, copy=False),
        "packed_set_extras": encoded["packed_set_extras"].astype(np.float16),
        "packed_slot_kind": encoded["packed_slot_kind"].astype(np.uint8, copy=False),
        "maps_dyn": encoded["maps_dyn"].astype(np.uint8, copy=False),
        "maps_bid": encoded["maps_bid"].astype(np.int16, copy=False),
        "priv_sets": encoded["priv_sets"].astype(np.int16, copy=False),
        "priv_positions": encoded["priv_positions"].astype(np.float32, copy=False),
        "priv_scalars": encoded["priv_scalars"].astype(np.float32, copy=False),
        "game_id": encoded["game_id"].astype(np.int32, copy=False),
        "deal_seed": encoded["deal_seed"].astype(np.uint64, copy=False),
        "decision_id": encoded["decision_id"].astype(np.int32, copy=False),
        "world_idx": encoded["world_idx"].astype(np.uint8, copy=False),
        "snap_horizon": snap_h.astype(np.uint8, copy=False),
        "root_turn": encoded["root_turn"].astype(np.uint16, copy=False),
        "frame_id": encoded["frame_id"].astype(np.uint8, copy=False),
        "map_ids": encoded["map_ids"].astype(np.uint8, copy=False),
        "leaf_sign": encoded["leaf_sign"].astype(np.int8, copy=False),
        "is_terminal": is_term.astype(np.uint8, copy=False),
        "z_win": encoded["z_win"].astype(np.int8, copy=False),
        "z_mgn": encoded["z_mgn"].astype(np.int16, copy=False),
        "z_leaf": z_leaf,
        "aux_targets": aux.astype(np.float32, copy=False),
    }
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **save_dict)
    tmp_npz.replace(out_npz)

    shard_stats = {
        **meta,
        "npz_file": out_npz.name,
        "npz_bytes": int(out_npz.stat().st_size),
        "num_pairs": num_pairs,
        "pack_len": int(encoded["pack_len"]),
        "n_pairs_t8": n_mid,
        "n_pairs_leaf": n_leaf,
        "decisive_pair_frac": round(decisive_frac, 4),
        "mean_abs_delta_z": round(float(np.mean(np.abs(delta_z_root))), 4),
        "post_final_break_leaves": int(np.sum(rem_breaks_zero)),
        "post_final_break_zero_verified": True,
    }
    meta_path = out_npz.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(shard_stats, indent=2, allow_nan=False), encoding="utf-8")
    return shard_stats


def _run_collector_batch(
    model: Any,
    games: list[tuple[int, int]],
    map_pool: list[str],
    b_map_pool: list[str] | None,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    *,
    capture_both_seats: bool,
    args: argparse.Namespace,
    device: torch.device,
    buf_search: PinnedStagingBuffer,
    buf_cont: PinnedStagingBuffer,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    collector = arknova_rs.PostLeafCollectorRunner(
        games,
        spec_a,
        spec_b,
        capture_delta_q_thresh=float(args.capture_delta_q_thresh),
        capture_t_thresh=float(args.capture_t_thresh),
        capture_sample_prob=float(args.capture_sample_prob),
        capture_max_per_game=int(args.capture_max_per_game),
        capture_both_seats=bool(capture_both_seats),
        det_base_seed=int(games[0][0]) + 777771,
        num_threads=int(args.num_threads),
        max_batch_size=int(args.max_batch_size),
        use_py_rng=False,
        map_pool=map_pool,
        b_map_pool=b_map_pool,
    )

    empty_f32 = np.zeros(0, dtype=np.float32)
    t_p0 = time.perf_counter()
    search_batches = 0
    search_states = 0
    while True:
        while True:
            try:
                nxt = collector.next_batch_into(buf_search.rust_dict, None)
                break
            except BufferError as exc:
                msg = str(exc)
                if "option buffer overflow" not in msg:
                    raise
                m_match = _OPT_OVERFLOW_RE.search(msg)
                needed = int(m_match.group(1)) if m_match else (buf_search.option_cap * 2)
                buf_search.ensure_option_cap(needed)
        if nxt is None:
            break
        _mid, kind, bs, tot_opts, pk, _priv = nxt
        search_batches += 1
        search_states += int(bs)
        if kind == "policy":
            l_np = _forward_packed_policy_only(
                model, buf_search, bs, tot_opts, pk, device, args.bf16, cg_runner=cg_runner
            )
            v_np = empty_f32
        elif kind == "value":
            l_np = empty_f32
            v_np = _forward_packed_value_only(
                model, buf_search, bs, pk, device, args.bf16, obs_only=False, leaf_mgn_w=0.15
            )
        else:
            l_np, v_np = _forward_packed_policy_value(
                model, buf_search, bs, tot_opts, pk, device, args.bf16, obs_only=False, leaf_mgn_w=0.15
            )
        collector.submit_evals(l_np, v_np)
    t_search = time.perf_counter() - t_p0

    t_p1 = time.perf_counter()
    cont = collector.take_continuation_runner(
        k_pair=int(args.k_pair),
        mid_horizon_turns=8,
        max_steps_p1=300,
        max_steps_p2=1000,
        max_batch_size=int(args.max_batch_size),
        num_threads=int(args.num_threads),
        v18_housing=bool(getattr(model, "encoder_version", 18) >= 18),
        term_mgn_w=0.15,
        belief_final_beta=0.0,
    )
    cont_batches = 0
    cont_states = 0
    while True:
        while True:
            try:
                nxt_c = cont.next_batch_into(buf_cont.rust_dict)
                break
            except BufferError as exc:
                msg = str(exc)
                if "option buffer overflow" not in msg:
                    raise
                m_match = _OPT_OVERFLOW_RE.search(msg)
                needed = int(m_match.group(1)) if m_match else (buf_cont.option_cap * 2)
                buf_cont.ensure_option_cap(needed)
        if nxt_c is None:
            break
        bs, tot_opts, pk = nxt_c
        cont_batches += 1
        cont_states += int(bs)
        l_np = _forward_packed_policy_only(
            model, buf_cont, bs, tot_opts, pk, device, args.bf16, cg_runner=cg_runner
        )
        counts_np = buf_cont.rust_dict["counts"][:bs]
        acts_np = _ragged_argmax(l_np, counts_np)
        cont.submit_actions(acts_np)

    cont_stats = cont.stats()
    encoded = cont.drain_encoded_pairs()
    t_cont = time.perf_counter() - t_p1

    timing = {
        "n_games": len(games),
        "search_s": round(t_search, 2),
        "cont_s": round(t_cont, 2),
        "search_avg_bs": round(search_states / max(1, search_batches), 1),
        "cont_avg_bs": round(cont_states / max(1, cont_batches), 1),
        "cont_stats": cont_stats,
    }
    return encoded, timing


def _concat_encoded(parts: list[dict[str, Any]]) -> dict[str, Any]:
    if len(parts) == 1:
        return parts[0]
    max_pk = max(int(p["pack_len"]) for p in parts)

    def _pad_l(arr: np.ndarray, pad_val: int | float) -> np.ndarray:
        cur = arr.shape[2]
        if cur == max_pk:
            return arr
        pad_width = [(0, 0), (0, 0), (0, max_pk - cur)] + [(0, 0)] * (arr.ndim - 3)
        return np.pad(arr, pad_width, mode="constant", constant_values=pad_val)

    out: dict[str, Any] = {
        "num_pairs": sum(int(p["num_pairs"]) for p in parts),
        "pack_len": max_pk,
    }
    for k in parts[0]:
        if k in ("num_pairs", "pack_len"):
            continue
        if k == "packed_card_ids":
            out[k] = np.concatenate([_pad_l(p[k], 0) for p in parts], axis=0)
        elif k == "packed_set_extras":
            out[k] = np.concatenate([_pad_l(p[k], 0.0) for p in parts], axis=0)
        elif k == "packed_slot_kind":
            # Exact `v17.rs:123` `PACKED_SLOT_KIND_PAD = 8` sentinel (n_set_slices for 2p)!
            out[k] = np.concatenate([_pad_l(p[k], 8) for p in parts], axis=0)
        else:
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #3 Vrank-M4 dual-horizon post-leaf data collector.")
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen base M4 3B checkpoint path.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz shards.")
    ap.add_argument("--stage", type=str, default="c1", choices=("c1", "c2", "custom"))
    ap.add_argument("--n-games", type=int, default=0, help="Override total games (used with --stage custom).")
    ap.add_argument("--mirror-frac", type=float, default=-1.0, help="Fraction of Light-Titan mirror games.")
    ap.add_argument("--asym-map-frac", type=float, default=0.20, help="Fraction of asymmetric-map games.")
    ap.add_argument("--seed-base", type=int, default=20310000, help="Disjoint deal seed base (>=20310000).")
    ap.add_argument("--shard-games", type=int, default=250, help="Games per saved .npz shard.")
    ap.add_argument("--parallel-games", type=int, default=160, help="Concurrent games per Rust batch (128-192 keeps avg_bs>=1024).")
    ap.add_argument("--k-pair", type=int, default=4, help="Fresh CRN worlds per captured close decision.")
    ap.add_argument("--terminal-anchor-mode", type=int, default=1, choices=(0, 1))
    ap.add_argument("--capture-delta-q-thresh", type=float, default=0.14)
    ap.add_argument("--capture-t-thresh", type=float, default=2.5)
    ap.add_argument("--capture-sample-prob", type=float, default=0.25)
    ap.add_argument("--capture-max-per-game", type=int, default=16)
    ap.add_argument("--map-pool", type=str, default="10maps")
    ap.add_argument("--num-threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    ap.add_argument("--resume", action="store_true", default=False)
    args = ap.parse_args()

    if args.stage == "c1":
        total_games = args.n_games if args.n_games > 0 else 500
        mirror_frac = args.mirror_frac if args.mirror_frac >= 0.0 else 0.30
    elif args.stage == "c2":
        total_games = args.n_games if args.n_games > 0 else 2000
        mirror_frac = args.mirror_frac if args.mirror_frac >= 0.0 else 0.40
    else:
        total_games = max(1, args.n_games)
        mirror_frac = args.mirror_frac if args.mirror_frac >= 0.0 else 0.35

    _assert_disjoint_seeds(args.seed_base, total_games)
    maps = _parse_maps(args.map_pool)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind, _ = load_any_model(args.ckpt, device, use_ema=True)
    if kind != "ppo":
        raise RuntimeError(f"Expected FastArkNovaPPONet ('ppo') checkpoint, got kind='{kind}'")
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    if hasattr(model, "apply_vrank"):
        model.apply_vrank = False  # Collect strictly under unmodified frozen base M4 3B!

    cg_runner: CudaGraphPolicyRunner | None = (
        CudaGraphPolicyRunner(model, use_bf16=bool(args.bf16)) if args.cuda_graph_policy else None
    )

    enc_ver = int(getattr(model, "encoder_version", 18))
    pin_mem = device.type == "cuda"
    eff_bs = max(64, int(args.max_batch_size))
    buf_search = PinnedStagingBuffer(
        eff_bs, encoder_version=enc_ver, max_seats=2, privileged=True,
        option_cap=max(65536, eff_bs * 64), pin_memory=pin_mem,
    )
    buf_cont = PinnedStagingBuffer(
        eff_bs, encoder_version=enc_ver, max_seats=2, privileged=False,
        option_cap=max(65536, eff_bs * 64), pin_memory=pin_mem,
    )

    spec_lt = _light_titan_spec(args.terminal_anchor_mode, v18_housing=(enc_ver >= 18))
    spec_greedy = {"kind": "greedy", "v18_housing": bool(enc_ver >= 18)}
    n_shards = (total_games + args.shard_games - 1) // args.shard_games

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_all = time.perf_counter()
    shard_summaries: list[dict[str, Any]] = []

    for s_idx in range(n_shards):
        out_npz = args.out_dir / f"vrank_shard_{s_idx:04d}.npz"
        meta_path = out_npz.with_suffix(".meta.json")
        if args.resume and out_npz.is_file() and meta_path.is_file():
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            shard_summaries.append(prev)
            print(f"[RESUME] Skipping completed shard {out_npz.name} ({prev['num_pairs']} pairs)", flush=True)
            continue

        g_start = s_idx * args.shard_games
        g_end = min(total_games, g_start + args.shard_games)
        n_shard_g = g_end - g_start
        n_mirror = int(round(n_shard_g * mirror_frac))
        n_vs_greedy = n_shard_g - n_mirror

        parts: list[dict[str, Any]] = []
        timings: list[dict[str, Any]] = []
        sub_jobs: list[tuple[str, list[tuple[int, int]], dict[str, Any], bool, list[str] | None]] = []

        # Build game lists (each game gets a unique deal seed; seat alternates 0/1 cleanly)
        cur_g = g_start
        for mode_tag, count, sb_spec, cap_both in (
            ("vs_greedy", n_vs_greedy, spec_greedy, False),
            ("mirror", n_mirror, spec_lt, True),
        ):
            if count <= 0:
                continue
            n_asym = int(round(count * float(args.asym_map_frac))) if len(maps) > 1 else 0
            n_sym = count - n_asym
            for sub_cnt, b_maps in ((n_sym, None), (n_asym, maps[1:] + maps[:1])):
                rem = sub_cnt
                while rem > 0:
                    chunk = min(rem, int(args.parallel_games))
                    chunk_games = [(int(args.seed_base) + cur_g + k, (cur_g + k) % 2) for k in range(chunk)]
                    sub_jobs.append((mode_tag, chunk_games, sb_spec, cap_both, b_maps))
                    cur_g += chunk
                    rem -= chunk

        t_shard = time.perf_counter()
        game_id_offset = g_start
        for mode_tag, chunk_games, sb_spec, cap_both, b_maps in sub_jobs:
            enc_part, timing = _run_collector_batch(
                model, chunk_games, maps, b_maps, spec_lt, sb_spec,
                capture_both_seats=cap_both, args=args, device=device,
                buf_search=buf_search, buf_cont=buf_cont, cg_runner=cg_runner,
            )
            timing["mode"] = mode_tag
            timings.append(timing)
            if int(enc_part["num_pairs"]) > 0:
                enc_part["game_id"] = enc_part["game_id"].astype(np.int32) + np.int32(game_id_offset)
                parts.append(enc_part)
            game_id_offset += len(chunk_games)

        if not parts:
            raise RuntimeError(
                f"Shard {s_idx:04d} ({n_shard_g} games) produced 0 valid post-leaf pairs!"
            )
        merged = _concat_encoded(parts)
        tot_worlds = sum(int(t["cont_stats"]["worlds_spawned"]) for t in timings)
        tot_trunc = sum(int(t["cont_stats"]["truncated_worlds"]) for t in timings)
        tot_sub_mis = sum(int(t["cont_stats"]["sub_opt_mismatch"]) for t in timings)
        shard_meta = {
            "shard_idx": s_idx,
            "game_range": [g_start, g_end],
            "seed_range": [int(args.seed_base) + g_start, int(args.seed_base) + g_end],
            "terminal_anchor_mode": int(args.terminal_anchor_mode),
            "k_pair": int(args.k_pair),
            "elapsed_s": round(time.perf_counter() - t_shard, 2),
            "worlds_spawned": tot_worlds,
            "truncated_worlds": tot_trunc,
            "trunc_world_rate": round(tot_trunc / max(1, tot_worlds), 5),
            "sub_opt_mismatch": tot_sub_mis,
            "sub_batches": timings,
        }
        st = _validate_and_save_shard(merged, out_npz, shard_meta)
        shard_summaries.append(st)
        print(
            f"[SHARD {s_idx:04d}] games={n_shard_g} pairs={st['num_pairs']} "
            f"(t8={st['n_pairs_t8']}, leaf={st['n_pairs_leaf']}) "
            f"decisive={100*st['decisive_pair_frac']:.1f}% trunc={tot_trunc}/{tot_worlds} "
            f"sub_mis={tot_sub_mis} size={st['npz_bytes']/1e6:.1f}MB elapsed={st['elapsed_s']}s",
            flush=True,
        )

    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    )
    tot_pairs = sum(int(s["num_pairs"]) for s in shard_summaries)
    tot_t8 = sum(int(s["n_pairs_t8"]) for s in shard_summaries)
    tot_leaf = sum(int(s["n_pairs_leaf"]) for s in shard_summaries)
    tot_worlds = sum(int(s["worlds_spawned"]) for s in shard_summaries)
    tot_trunc = sum(int(s["truncated_worlds"]) for s in shard_summaries)
    tot_sub_mis = sum(int(s["sub_opt_mismatch"]) for s in shard_summaries)
    summary = {
        "stage": args.stage,
        "ckpt": args.ckpt,
        "terminal_anchor_mode": int(args.terminal_anchor_mode),
        "total_games": total_games,
        "total_shards": len(shard_summaries),
        "total_pairs": tot_pairs,
        "total_pairs_t8": tot_t8,
        "total_pairs_leaf": tot_leaf,
        "total_worlds_spawned": tot_worlds,
        "total_truncated_worlds": tot_trunc,
        "trunc_world_rate": round(tot_trunc / max(1, tot_worlds), 5),
        "sub_opt_mismatch": tot_sub_mis,
        "mean_decisive_pair_frac": round(
            float(np.mean([s["decisive_pair_frac"] for s in shard_summaries])) if shard_summaries else 0.0, 4
        ),
        "total_npz_mb": round(sum(s["npz_bytes"] for s in shard_summaries) / 1e6, 2),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_gib": peak_vram_gib,
        "cuda_graph_policy": bool(cg_runner is not None),
        "cuda_graph_stats": cg_runner.stats() if cg_runner is not None else None,
        "shards": shard_summaries,
    }
    (args.out_dir / "collect_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[COLLECT DONE] stage={args.stage} games={total_games} pairs={tot_pairs} "
        f"({summary['total_npz_mb']} MB) trunc_rate={100*summary['trunc_world_rate']:.3f}% "
        f"sub_mis={tot_sub_mis} peak_vram={peak_vram_gib:.3f}GiB elapsed={summary['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
