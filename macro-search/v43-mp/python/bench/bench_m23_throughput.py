#!/usr/bin/env python3
"""Phase 2 Gate P2-G5: Multi-core `GumbelBatchPool` + RX 9070 bf16 Throughput & Amdahl Benchmark.

Scans B in {256, 512, 768, 1024} (Gate target: >= 35,000 evals/s) with full Amdahl breakdown:
  - Rust collect_batch (rayon v17 encode)
  - H2D transfer
  - GPU forward (bf16, branchless_build=True, explicit pack_len, ROCm math SDPA)
  - D2H transfer
  - Rust submit_evals (rayon Gumbel MCTS tree step)
Also tests optional 2-slot pipelined overlap (2 pools alternating CPU/GPU) & verifies self-play sample recording.
Strictly acquires `.coop_locks/gpu_heavy.lock` per RESOURCE_COOP.md §3.3.
"""
from __future__ import annotations

import argparse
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


def fast_to_tensors(batch: dict, device: torch.device, pin: bool = True) -> dict:
    """Fast H2D conversion exploiting Rust's precomputed `owner` and compact `option_cell_ids`."""
    int_keys = {
        "context", "sets", "option_words", "option_cards", "option_slots",
        "option_cell_ids", "priv_sets", "counts", "owner", "maps_bid",
    }
    nb = device.type == "cuda"
    use_pin = pin and nb
    out = {}
    for k, arr in batch.items():
        if k == "pack_len":
            continue
        t = torch.from_numpy(arr)
        if k == "maps_dyn":
            pass  # already uint8
        elif k in int_keys:
            if t.dtype != torch.int64:
                t = t.to(torch.int64)
        else:
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
        if use_pin:
            t = t.pin_memory()
        out[k] = t.to(device, non_blocking=nb)
    return out


def bench_single_pool(
    net,
    device: torch.device,
    batch_size: int,
    num_threads: int,
    warmup: int,
    steps: int,
    use_bf16: bool,
    use_privileged: bool,
    pin_mem: bool,
):
    is_cuda = device.type == "cuda"
    pool = arknova_rs.GumbelBatchPool(
        n_envs=batch_size,
        base_seed=20261205 + batch_size,
        num_threads=num_threads,
        use_privileged_value=use_privileged,
        record_samples=False,
    )

    def _one_step(measure: bool):
        t0 = time.perf_counter()
        batch = pool.collect_batch()
        t1 = time.perf_counter()
        pack_len = int(batch.pop("pack_len"))
        m_opts = int(batch["option_words"].shape[0])
        tbatch = fast_to_tensors(batch, device, pin=pin_mem)
        if measure and is_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.inference_mode():
            if use_bf16 and is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, vals, _ = net.forward_with_aux(
                        tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                    )
            else:
                logits, _, vals, _ = net.forward_with_aux(
                    tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                )
        if measure and is_cuda:
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        logits_np = np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
        vals_np = np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32)
        t4 = time.perf_counter()
        pool.submit_evals(logits_np, vals_np)
        t5 = time.perf_counter()
        return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, m_opts)

    for _ in range(warmup):
        _one_step(False)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    st_before = pool.stats()
    # 1. End-to-end wall-clock (un-synchronized per-stage for true peak throughput!)
    tw0 = time.perf_counter()
    tot_m = 0
    for _ in range(steps):
        batch = pool.collect_batch()
        pack_len = int(batch.pop("pack_len"))
        tot_m += int(batch["option_words"].shape[0])
        tbatch = fast_to_tensors(batch, device, pin=pin_mem)
        with torch.inference_mode():
            if use_bf16 and is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, vals, _ = net.forward_with_aux(
                        tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                    )
            else:
                logits, _, vals, _ = net.forward_with_aux(
                    tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                )
        logits_np = np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
        vals_np = np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32)
        pool.submit_evals(logits_np, vals_np)
    if is_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - tw0
    st_after = pool.stats()
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if is_cuda else 0.0

    # 2. Amdahl stage breakdown (20 synced steps)
    acc = [0.0, 0.0, 0.0, 0.0, 0.0]
    n_prof = min(20, steps)
    for _ in range(n_prof):
        dt_c, dt_h, dt_g, dt_d, dt_s, _ = _one_step(True)
        acc[0] += dt_c
        acc[1] += dt_h
        acc[2] += dt_g
        acc[3] += dt_d
        acc[4] += dt_s
    tot_prof = sum(acc)

    evals = st_after["total_evals"] - st_before["total_evals"]
    decs = st_after["total_decisions"] - st_before["total_decisions"]
    games = st_after["total_games"] - st_before["total_games"]
    evals_s = evals / wall
    print(
        f"B={batch_size:4d} (T={num_threads:2d}) | {evals_s:8,.0f} evals/s | "
        f"{decs/wall:7,.1f} dec/s | {games/(wall/60):5.1f} g/min | avgM={tot_m/steps:6.0f} | "
        f"VRAM={peak_vram_gb:.2f}GB | "
        f"Amdahl[enc={100*acc[0]/tot_prof:4.1f}%, h2d={100*acc[1]/tot_prof:4.1f}%, "
        f"gpu={100*acc[2]/tot_prof:4.1f}%, d2h={100*acc[3]/tot_prof:4.1f}%, "
        f"step={100*acc[4]/tot_prof:4.1f}%]"
    )
    return evals_s, peak_vram_gb


def bench_double_buffered(
    net,
    device: torch.device,
    batch_size: int,
    num_threads: int,
    warmup: int,
    steps: int,
    use_bf16: bool,
    use_privileged: bool,
    pin_mem: bool,
):
    """Overlap Rust CPU (pool[1-i] submit+collect) with RX 9070 GPU forward (pool[i])!"""
    is_cuda = device.type == "cuda"
    pools = [
        arknova_rs.GumbelBatchPool(
            n_envs=batch_size,
            base_seed=30261205 + batch_size * 10 + p,
            num_threads=num_threads,
            use_privileged_value=use_privileged,
            record_samples=False,
        )
        for p in range(2)
    ]

    def _launch_gpu(batch_dict):
        pack_len = int(batch_dict.pop("pack_len"))
        tbatch = fast_to_tensors(batch_dict, device, pin=pin_mem)
        with torch.inference_mode():
            if use_bf16 and is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, vals, _ = net.forward_with_aux(
                        tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                    )
            else:
                logits, _, vals, _ = net.forward_with_aux(
                    tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                )
        return logits, vals

    # Prime both pools
    batches = [pools[0].collect_batch(), pools[1].collect_batch()]
    # Warmup
    cur_gpu = _launch_gpu(batches[0])
    cur_idx = 0
    for _ in range(warmup):
        nxt_idx = 1 - cur_idx
        nxt_gpu = _launch_gpu(batches[nxt_idx])
        l_np = np.ascontiguousarray(cur_gpu[0].float().cpu().numpy(), dtype=np.float32)
        v_np = np.ascontiguousarray(cur_gpu[1].reshape(-1).float().cpu().numpy(), dtype=np.float32)
        pools[cur_idx].submit_evals(l_np, v_np)
        batches[cur_idx] = pools[cur_idx].collect_batch()
        cur_gpu = nxt_gpu
        cur_idx = nxt_idx

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    ev_before = sum(p.stats()["total_evals"] for p in pools)
    dec_before = sum(p.stats()["total_decisions"] for p in pools)
    g_before = sum(p.stats()["total_games"] for p in pools)

    t0 = time.perf_counter()
    for _ in range(steps):
        nxt_idx = 1 - cur_idx
        # 1. Queue next pool's GPU forward asynchronously BEFORE syncing current pool!
        nxt_gpu = _launch_gpu(batches[nxt_idx])
        # 2. Fetch current pool's completed GPU results (fast!) & run Rust submit+collect while GPU runs nxt_idx!
        l_np = np.ascontiguousarray(cur_gpu[0].float().cpu().numpy(), dtype=np.float32)
        v_np = np.ascontiguousarray(cur_gpu[1].reshape(-1).float().cpu().numpy(), dtype=np.float32)
        pools[cur_idx].submit_evals(l_np, v_np)
        batches[cur_idx] = pools[cur_idx].collect_batch()
        cur_gpu = nxt_gpu
        cur_idx = nxt_idx

    # Drain final in-flight GPU result
    l_np = np.ascontiguousarray(cur_gpu[0].float().cpu().numpy(), dtype=np.float32)
    v_np = np.ascontiguousarray(cur_gpu[1].reshape(-1).float().cpu().numpy(), dtype=np.float32)
    pools[cur_idx].submit_evals(l_np, v_np)
    if is_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    ev_after = sum(p.stats()["total_evals"] for p in pools)
    dec_after = sum(p.stats()["total_decisions"] for p in pools)
    g_after = sum(p.stats()["total_games"] for p in pools)
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if is_cuda else 0.0
    evals_s = (ev_after - ev_before) / wall
    print(
        f"2x-PIPE B={batch_size:4d} (T={num_threads:2d}) | {evals_s:8,.0f} evals/s | "
        f"{(dec_after-dec_before)/wall:7,.1f} dec/s | {(g_after-g_before)/(wall/60):5.1f} g/min | "
        f"VRAM={peak_vram_gb:.2f}GB"
    )
    return evals_s, peak_vram_gb


def verify_sample_recording(net, device: torch.device, use_bf16: bool):
    """Sanity-check Phase-3 self-play sample recording & target consistency."""
    is_cuda = device.type == "cuda"
    pool = arknova_rs.GumbelBatchPool(
        n_envs=64,
        base_seed=99999,
        num_threads=8,
        full_sims_strategic=16,
        fast_sims_strategic=4,
        sub_sims=4,
        use_privileged_value=False,
        record_samples=True,
    )
    while pool.stats()["total_games"] < 4:
        batch = pool.collect_batch()
        pack_len = int(batch.pop("pack_len"))
        tbatch = fast_to_tensors(batch, device, pin=True)
        with torch.inference_mode():
            if use_bf16 and is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, vals, _ = net.forward_with_aux(
                        tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                    )
            else:
                logits, _, vals, _ = net.forward_with_aux(
                    tbatch, need_value=True, pack_len=pack_len, branchless_build=True
                )
        pool.submit_evals(
            np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32),
        )
    s = pool.drain_encoded_samples(privileged=False)
    assert s is not None, "expected drained samples after >= 4 completed games"
    n = int(s["scalars"].shape[0])
    counts = s["counts"]
    pol = s["improved_policy"]
    assert pol.shape[0] == int(counts.sum())
    assert np.all(np.isfinite(pol))
    off = 0
    for c in counts:
        p_sum = float(pol[off : off + c].sum())
        assert abs(p_sum - 1.0) < 1e-4, f"improved_policy sum={p_sum} != 1.0"
        off += int(c)
    assert set(np.unique(s["outcome_win"]).tolist()).issubset({-1, 0, 1})
    print(
        f"[SAMPLES OK] Drained {n:,} self-play samples from {pool.stats()['total_games']} games | "
        f"full_search={100*float(s['is_full_search'].mean()):.1f}% | "
        f"vp_margin range=[{int(s['vp_margin'].min())}, {int(s['vp_margin'].max())}] | "
        f"policy_sum=1.0000 exact!"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--batches", type=str, default="256,512,768,1024")
    ap.add_argument("--privileged", action="store_true", default=False)
    args = ap.parse_args()

    configure_rocm()
    load1, load5, load15 = os.getloadavg()
    mem_avail_kb = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_kb = int(line.split()[1])
            break
    print(
        f"[RESOURCE] loadavg=({load1:.2f}, {load5:.2f}, {load15:.2f}) | "
        f"MemAvailable={mem_avail_kb / (1024*1024):.2f} GiB | threads={args.threads}"
    )

    device = torch.device(args.device)
    batch_sizes = [int(x) for x in args.batches.split(",") if x.strip()]

    lock_cm = (
        gpu_heavy_lock("Phase 2 M2.3 GumbelBatchPool throughput benchmark", vram_est_gb=3.0)
        if device.type == "cuda"
        else None
    )

    def _run():
        net, _ = rl_match.load(str(CKPT_PATH), device)
        net.eval()
        print("\n=== GATE P2-G5 SINGLE-POOL THROUGHPUT SCAN (bf16, branchless_build=True) ===")
        best_single = 0.0
        for bs in batch_sizes:
            ev_s, _ = bench_single_pool(
                net, device, bs, args.threads, args.warmup, args.steps, args.bf16, args.privileged, True
            )
            best_single = max(best_single, ev_s)

        print("\n=== GATE P2-G5 DOUBLE-BUFFERED CPU/GPU OVERLAP SCAN ===")
        best_pipe = 0.0
        for bs in [512, 768, 1024]:
            if bs in batch_sizes or bs == 512:
                ev_s, _ = bench_double_buffered(
                    net, device, bs, args.threads, args.warmup, args.steps, args.bf16, args.privileged, True
                )
                best_pipe = max(best_pipe, ev_s)

        print(
            f"\n=== GATE P2-G5 SUMMARY ===\n"
            f"Best single-pool : {best_single:,.0f} evals/s\n"
            f"Best 2x-pipelined: {best_pipe:,.0f} evals/s\n"
            f"Gate P2-G5 Target: >= 35,000 evals/s -> {'PASS' if max(best_single, best_pipe) >= 35000 else 'NEEDS OPTIMIZATION'}"
        )
        verify_sample_recording(net, device, args.bf16)

    if lock_cm is not None:
        with lock_cm:
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
