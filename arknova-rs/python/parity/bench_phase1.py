#!/usr/bin/env python3
"""Phase 1 Exit Gates G1 + G3 (Python cross-check) + G5 (throughput & clone latency)."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))
sys.path.insert(0, str(RS_ROOT / "py_ext"))

import arknova_rs
from arknova import engine as G


def check_g1_oracle_sha():
    res = subprocess.run(
        ["/root/arknova-ppo/venv/bin/python", str(RS_ROOT / "scripts/check_oracle_sha.py")],
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)


def check_g3_determinize_python():
    """Python-side cross-check of 6-zone determinization invariants across game phases."""
    t0 = time.perf_counter()
    checked = 0
    for seed in range(20):
        env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True)
        rng = random.Random(seed * 997 + 7)
        for step in range(180):
            if env.is_over():
                break
            if step in (0, 2, 6, 8, 40, 100, 160):
                actor = env.to_move()
                orig = json.loads(env.snapshot_json())
                d1 = env.determinize(actor, 424242 + step)
                d2 = env.determinize(actor, 424242 + step)
                s1 = json.loads(d1.snapshot_json())
                s2 = json.loads(d2.snapshot_json())
                # Deterministic given same seed
                assert s1 == s2, f"Non-deterministic determinize at seed={seed} step={step}"
                # Actor's own visible state (hand, final_cards, zoo, money, appeal, cons, rep) preserved!
                assert s1["players"][actor] == orig["players"][actor], (
                    f"Actor state altered at seed={seed} step={step}"
                )
                # Multiset of all cards across deck + hands + tucked + pouches + display + discard + zoo preserved!
                def zoo_card_multiset(snap):
                    cards = list(snap["deck"]) + list(snap["discard"])
                    cards += [c for c in snap["display"] if c is not None]
                    for pl in snap["players"]:
                        cards += pl["hand"] + pl["zoo_cards"] + pl["tucked"]
                        for v in pl["marine_pouches"].values():
                            cards += v
                    return sorted(cards)

                assert zoo_card_multiset(s1) == zoo_card_multiset(orig), (
                    f"Zoo card multiset mismatch at seed={seed} step={step}"
                )
                def final_card_multiset(snap):
                    cards = list(snap["final_deck"]) + list(snap["final_discard"])
                    for pl in snap["players"]:
                        cards += pl["final_cards"]
                    return sorted(cards)

                assert final_card_multiset(s1) == final_card_multiset(orig), (
                    f"Final card multiset mismatch at seed={seed} step={step}"
                )
                # Opponent public_hand subset preserved in opponent hand!
                opp = 1 - actor
                opp_hand = list(s1["players"][opp]["hand"])
                for pc in orig["players"][opp]["public_hand"]:
                    if pc in orig["players"][opp]["hand"]:
                        assert pc in opp_hand, f"Lost opp public_hand card {pc}"
                # Rollout from determinized world completes legally without crash
                cur = d1
                for _ in range(15):
                    if cur.is_over():
                        break
                    ks = cur.legal_keys_json()
                    cur.step_by_key_json(ks[0])
                checked += 1
            ks = env.legal_keys_json()
            env.step_by_key_json(rng.choice(ks))
    dt = time.perf_counter() - t0
    print(f"[G3 DETERMINIZE PY OK] {checked} phase checkpoints across 20 games verified in {dt:.2f}s")


def check_g5_benchmarks():
    # Resource guardrail per RESOURCE_COOP.md §3.3: check loadavg before benchmarking
    load1, load5, load15 = os.getloadavg()
    mem_avail_kb = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_kb = int(line.split()[1])
            break
    print(
        f"[RESOURCE] loadavg=({load1:.2f}, {load5:.2f}, {load15:.2f}) | "
        f"MemAvailable={mem_avail_kb / (1024 * 1024):.2f} GiB"
    )
    if load1 >= 6.0:
        print(f"[WARN] 1-min loadavg {load1:.2f} >= 6.0; results may be noisier (waiting 5s...)")
        time.sleep(5)
        load1, load5, load15 = os.getloadavg()
        print(f"[RESOURCE RECHECK] loadavg=({load1:.2f}, {load5:.2f}, {load15:.2f})")

    # 1. Rust single-core release throughput (Fast RNG, production self-play mode)
    # Warmup
    arknova_rs.bench_rollout(10, 0, False)
    dec_fast, games_fast, dt_fast = arknova_rs.bench_rollout(200, 1000, False)
    rs_dec_per_sec = dec_fast / dt_fast

    # Also measure Rust with PyMt19937 RNG (Parity mode)
    dec_py_rng, games_py_rng, dt_py_rng = arknova_rs.bench_rollout(100, 2000, True)
    rs_py_rng_dps = dec_py_rng / dt_py_rng

    # 2. Rust midgame clone latency
    ns_per_clone, state_bytes = arknova_rs.bench_clone(42, 150, 200_000)
    us_per_clone = ns_per_clone / 1000.0

    # 3. Same-machine Python Oracle baseline (10 full games, single-core)
    t0 = time.perf_counter()
    py_decs = 0
    py_rng = random.Random(12345)
    for g in range(10):
        st = G.new_game(
            n_players=2,
            seed=1000 + g,
            map_name="map0",
            marine_preview=True,
            marine_draft=True,
            peaceful=False,
            promo_packs=("arcade", "dice-tower-2024"),
        )
        while not st.over:
            opts = G.legal_options(st)
            G.step_trusted(st, py_rng.choice(opts))
            py_decs += 1
    py_dt = time.perf_counter() - t0
    py_dps = py_decs / py_dt

    speedup = rs_dec_per_sec / py_dps
    print(f"\n=== PHASE 1 GATE G5 BENCHMARK (same machine, single-core) ===")
    print(f"Rust fast-RNG rollout : {dec_fast:,} decs in {dt_fast:.3f}s ({games_fast} games) => {rs_dec_per_sec:,.0f} dec/s  [Gate >= 50,000]")
    print(f"Rust PyMt-RNG rollout : {dec_py_rng:,} decs in {dt_py_rng:.3f}s ({games_py_rng} games) => {rs_py_rng_dps:,.0f} dec/s")
    print(f"Python Oracle rollout : {py_decs:,} decs in {py_dt:.3f}s (10 games)  => {py_dps:,.0f} dec/s")
    print(f"Speedup vs Python     : {speedup:.1f}x")
    print(f"Rust midgame clone    : {us_per_clone:.3f} us/clone ({ns_per_clone:.1f} ns) [Gate < 5.0 us] | sizeof(GameState) = {state_bytes} B")


if __name__ == "__main__":
    check_g1_oracle_sha()
    check_g3_determinize_python()
    check_g5_benchmarks()
