#!/usr/bin/env python3
"""Phase 2 Gates P2-G2 & P2-G3: Rust Exact Endgame Solver (`RustEndgameBot`)
  1. Single-game end-to-end latency benchmark (Gate: < 1.0s/game vs Python 22.8s/game)
  2. N=100 symmetric paired-deal evaluation (200 games) vs Greedy `ema_286M.pt`
     with win rate, paired VP margin +/- SE, 95% CI, t-stat, and two-sided p-value.
  Strictly acquires `.coop_locks/gpu_heavy.lock` per RESOURCE_COOP.md §3.3.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path("/root/arknova-rs")
CKPT_PATH = ORACLE_ROOT / "experiments/cloud_phase0_v17_20261203/ema_286M.pt"

sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from arknova.rl import match as rl_match, model as M
from python.gpu_lock import gpu_heavy_lock


def configure_rocm():
    if getattr(torch.version, "hip", None) and hasattr(torch.backends, "cuda"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def run_runner(runner, net, device: torch.device, use_bf16: bool):
    """Drive an `arknova_rs.EndgameMatchRunner` to completion using batched PyTorch inference."""
    is_cuda = device.type == "cuda"
    policy_batches = 0
    value_batches = 0
    total_evals = 0
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        kind, batch = nxt
        pack_len = int(batch.pop("pack_len"))
        b_size = int(batch["scalars"].shape[0])
        total_evals += b_size
        if kind == "policy":
            policy_batches += 1
            p_keys = ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
                      "option_words", "option_cards", "option_numbers", "option_cell_ids",
                      "option_slots", "counts", "owner")
            tbatch = M.to_tensors(
                batch, device, non_blocking=is_cuda, pin_memory=(is_cuda and b_size >= 64),
                with_owner=False, keys=p_keys
            )
            with torch.inference_mode():
                if use_bf16 and is_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, _, _, _ = net.forward_with_aux(
                            tbatch, need_value=False, pack_len=pack_len, branchless_build=True
                        )
                else:
                    logits, _, _, _ = net.forward_with_aux(
                        tbatch, need_value=False, pack_len=pack_len, branchless_build=True
                    )
            out_np = logits.float().cpu().numpy()
        else:
            value_batches += 1
            # Value-only fast path: skip option tensors completely!
            v_keys = ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
                      "priv_sets", "priv_positions", "priv_scalars")
            tbatch = M.to_tensors(batch, device, non_blocking=is_cuda, pin_memory=(is_cuda and b_size >= 64), with_owner=False, keys=v_keys)
            with torch.inference_mode():
                if use_bf16 and is_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vals = net.forward_value(tbatch, pack_len=pack_len)
                else:
                    vals = net.forward_value(tbatch, pack_len=pack_len)
            out_np = vals.reshape(-1).float().cpu().numpy()
        runner.submit_results(np.ascontiguousarray(out_np, dtype=np.float32))
    return runner.results(), policy_batches, value_batches, total_evals


def two_sided_p_normal(t_stat: float) -> float:
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--n-latency-games", type=int, default=10)
    ap.add_argument("--n-deals", type=int, default=100)
    ap.add_argument("--dets", type=int, default=6)
    ap.add_argument("--beam-width", type=int, default=3)
    ap.add_argument("--max-turn-depth", type=int, default=2)
    ap.add_argument("--vp-thresh", type=int, default=-18)
    ap.add_argument("--seed-base", type=int, default=20261205)
    args = ap.parse_args()

    configure_rocm()
    load1, load5, load15 = os.getloadavg()
    mem_avail_kb = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_kb = int(line.split()[1])
            break
    print(f"[RESOURCE] loadavg=({load1:.2f}, {load5:.2f}, {load15:.2f}) | MemAvailable={mem_avail_kb / (1024*1024):.2f} GiB")

    device = torch.device(args.device)
    lock_cm = (
        gpu_heavy_lock("Phase 2 M2.2 RustEndgameBot latency & N=100 paired-deal eval", vram_est_gb=2.5)
        if device.type == "cuda"
        else None
    )

    def _run_all():
        net, _ = rl_match.load(str(CKPT_PATH), device)
        net.eval()

        # Warmup 1 game (compiles ROCm kernels)
        w_runner = arknova_rs.EndgameMatchRunner(
            [(999999, 0)],
            det_base_seed=12345,
            vp_thresh=args.vp_thresh,
            dets=args.dets,
            beam_width=args.beam_width,
            max_turn_depth=args.max_turn_depth,
            use_py_rng=False,
        )
        run_runner(w_runner, net, device, args.bf16)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # 1. Gate P2-G2: Single-game sequential wall-clock latency (apples-to-apples vs Python 22.8s/game)
        latencies = []
        eg_calls_lat = []
        for i in range(args.n_latency_games):
            r = arknova_rs.EndgameMatchRunner(
                [(args.seed_base + 5000 + i, i % 2)],
                det_base_seed=777000 + i,
                vp_thresh=args.vp_thresh,
                dets=args.dets,
                beam_width=args.beam_width,
                max_turn_depth=args.max_turn_depth,
                use_py_rng=False,
            )
            t0 = time.perf_counter()
            res, pb, vb, ev = run_runner(r, net, device, args.bf16)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            latencies.append(dt)
            eg_calls_lat.append(res[0]["endgame_calls"])

        lat_sorted = sorted(latencies)
        mean_lat = sum(latencies) / len(latencies)
        med_lat = lat_sorted[len(lat_sorted) // 2]
        p95_lat = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
        print(
            f"\n=== GATE P2-G2 SINGLE-GAME LATENCY ({args.n_latency_games} sequential games) ===\n"
            f"Mean: {mean_lat:.3f}s/game | Median: {med_lat:.3f}s | P95: {p95_lat:.3f}s  [Gate < 1.000s/game]\n"
            f"Avg endgame calls/game: {sum(eg_calls_lat) / len(eg_calls_lat):.2f} | Speedup vs Python 22.8s: {22.8 / mean_lat:.1f}x"
        )

        # 2. Gate P2-G3: N=100 symmetric paired deals (200 games concurrently batched!)
        games = []
        for d in range(args.n_deals):
            s = args.seed_base + d
            games.append((s, 0))  # RustEndgameBot = Seat 0, Greedy = Seat 1
            games.append((s, 1))  # RustEndgameBot = Seat 1, Greedy = Seat 0

        t0 = time.perf_counter()
        runner = arknova_rs.EndgameMatchRunner(
            games,
            det_base_seed=20261127,
            vp_thresh=args.vp_thresh,
            dets=args.dets,
            beam_width=args.beam_width,
            max_turn_depth=args.max_turn_depth,
            use_py_rng=False,
        )
        results, pb, vb, ev = run_runner(runner, net, device, args.bf16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        wins = losses = ties = 0
        eg_margins = []
        paired_margins = []
        paired_scores = []
        tot_calls = 0
        tot_overrides = 0

        for d in range(args.n_deals):
            r0 = results[2 * d]      # eg = seat 0
            r1 = results[2 * d + 1]  # eg = seat 1
            deal_m = 0.0
            deal_s = 0.0
            for r, eg_seat in ((r0, 0), (r1, 1)):
                opp_seat = 1 - eg_seat
                m = r["scores"][eg_seat] - r["scores"][opp_seat]
                eg_margins.append(m)
                deal_m += 0.5 * m
                tot_calls += r["endgame_calls"]
                tot_overrides += r["overrides"]
                w = r["winners"]
                if eg_seat in w and len(w) == 1:
                    wins += 1
                    deal_s += 0.5
                elif len(w) > 1:
                    ties += 1
                    deal_s += 0.25
                else:
                    losses += 1
            paired_margins.append(deal_m)
            paired_scores.append(deal_s)

        n_games = 2 * args.n_deals
        wr = (wins + 0.5 * ties) / n_games
        mean_pm = float(np.mean(paired_margins))
        se_pm = float(np.std(paired_margins, ddof=1) / math.sqrt(args.n_deals))
        t_pm = mean_pm / max(se_pm, 1e-9)
        p_pm = two_sided_p_normal(t_pm)

        mean_ps = float(np.mean(paired_scores))
        se_ps = float(np.std(paired_scores, ddof=1) / math.sqrt(args.n_deals))
        t_ps = (mean_ps - 0.5) / max(se_ps, 1e-9)
        p_ps = two_sided_p_normal(t_ps)

        print(f"\n=== GATE P2-G3 PAIRED-DEAL EVAL (N={args.n_deals} deals = {n_games} games) ===")
        print(f"Elapsed          : {dt:.2f}s ({dt / n_games:.3f}s/game batched, {ev:,} NN evals, {pb} pol + {vb} val batches)")
        print(f"Record (EG vs GR): {wins}W - {losses}L - {ties}T => WinRate = {wr*100:.2f}% (95% CI [{(mean_ps - 1.96*se_ps)*100:.1f}%, {(mean_ps + 1.96*se_ps)*100:.1f}%], p={p_ps:.4f})")
        print(f"Paired VP margin : {mean_pm:+.2f} +/- {se_pm:.2f} VP (95% CI [{mean_pm - 1.96*se_pm:+.2f}, {mean_pm + 1.96*se_pm:+.2f}], t={t_pm:+.2f}, p={p_pm:.4f})")
        print(f"Endgame stats    : {tot_calls / n_games:.2f} calls/game, {tot_overrides / n_games:.2f} overrides/game")

    if lock_cm is not None:
        with lock_cm:
            _run_all()
    else:
        _run_all()


if __name__ == "__main__":
    main()
