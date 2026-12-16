#!/usr/bin/env python3
"""Step-by-step Parity harness between frozen Python Oracle and arknova-rs.

Phase 0 provides:
  --self-check : Verify Oracle SHA256 + canonical option keys + full-field state snapshots
                 over N full 2p Marine + Draft + Promo + map0 games.
  --rng-check  : Verify arknova_rs.rng_probe bit-exact compatibility with CPython 3.12 random.Random.

Phase 1 (M1.2+) plugs Rust ParityEnv into --mode parity for 1,000-game step-by-step comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time

RS_ROOT = Path(__file__).resolve().parents[2]
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
sys.path.insert(0, str(RS_ROOT / "scripts"))
sys.path.insert(0, str(RS_ROOT / "python"))
sys.path.insert(0, str(ORACLE_ROOT))

from check_oracle_sha import verify_oracle
from parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot


def run_self_check(games: int, base_seed: int, max_steps: int = 2500) -> None:
    from arknova import cards, engine as G

    verify_oracle(ORACLE_ROOT)
    promo_packs = cards.parse_promo_packs("all")
    frame_counts: Counter[str] = Counter()
    verb_counts: Counter[str] = Counter()
    total_steps = 0
    finished = 0
    t0 = time.perf_counter()

    for gi in range(games):
        seed = base_seed + gi
        st = G.new_game(
            2,
            seed=seed,
            map_name="map0",
            marine_preview=True,
            marine_draft=True,
            peaceful=False,
            promo_packs=promo_packs,
        )
        st.log = None
        st.cache_options = True
        chooser = random.Random(seed ^ 0x9E3779B9)

        # Verify initial snapshot JSON round-trip
        snap0 = extract_state_snapshot(st)
        roundtrip0 = json.loads(json.dumps(snap0, separators=(",", ":")))
        assert diff_snapshots(snap0, roundtrip0) == [], f"JSON round-trip mismatch at seed={seed} init"

        for step in range(max_steps):
            if st.over:
                finished += 1
                break
            top_kind = st.stack[-1].kind
            frame_counts[top_kind] += 1
            opts = G.legal_options(st)
            assert opts, f"Empty legal_options at seed={seed} step={step} kind={top_kind}"
            ckeys = canonical_option_keys(opts)
            for opt in opts:
                verb_counts[str(opt.key[0])] += 1

            idx = chooser.randrange(len(opts))
            G.step_trusted(st, opts[idx])
            total_steps += 1

            # Verify post-step snapshot JSON round-trip every 25 steps and at terminal
            if step % 25 == 0 or st.over:
                snap = extract_state_snapshot(st)
                rt = json.loads(json.dumps(snap, separators=(",", ":")))
                d = diff_snapshots(snap, rt)
                assert not d, f"Snapshot round-trip diff at seed={seed} step={step}: {d}"

        if st.over:
            snap_end = extract_state_snapshot(st)
            assert snap_end["over"] is True and snap_end["scores"] is not None

    dt = time.perf_counter() - t0
    print(
        f"[SELF-CHECK OK] games={games} finished={finished}/{games} "
        f"total_steps={total_steps} ({total_steps / max(dt, 1e-6):.0f} steps/s, {dt:.2f}s)"
    )
    print(f"  distinct frame.kind observed ({len(frame_counts)}): {sorted(frame_counts.keys())}")
    print(f"  distinct option verbs observed ({len(verb_counts)}): {sorted(verb_counts.keys())}")


def run_rng_check() -> None:
    import arknova_rs

    verify_oracle(ORACLE_ROOT)
    seeds = [0, 1, 7, 42, 123456789, 20261205, (1 << 31) - 1, (1 << 32), (1 << 63) - 1, (1 << 64) - 1]
    t0 = time.perf_counter()
    total_checks = 0
    for seed in seeds:
        py = random.Random(seed)
        py_u32 = [py.getrandbits(32) for _ in range(10000)]
        py_rb = [py.randrange(n) for n in ([1, 2, 3, 5, 7, 8, 13, 16, 31, 32, 50] * 100)]
        py_shufs = []
        for n in (0, 1, 2, 3, 6, 10, 20, 58, 299):
            arr = list(range(n))
            py.shuffle(arr)
            py_shufs.append(arr)
        py_choices = [py.choice(list(range(n))) for n in range(1, 33)]

        rs_u32, rs_rb, rs_shufs, rs_choices = arknova_rs.rng_probe(seed)
        assert rs_u32 == py_u32, f"u32 mismatch for seed={seed}"
        assert rs_rb == py_rb, f"randrange mismatch for seed={seed}"
        assert rs_shufs == py_shufs, f"shuffle mismatch for seed={seed}"
        assert rs_choices == py_choices, f"choice mismatch for seed={seed}"
        total_checks += len(py_u32) + len(py_rb) + len(py_shufs) + len(py_choices)

    dt = time.perf_counter() - t0
    print(f"[RNG PARITY OK] {len(seeds)} seeds, {total_checks:,} operations 100.00% bit-exact ({dt:.3f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ark Nova Rust <-> Python Parity Harness")
    ap.add_argument("--self-check", action="store_true", help="Validate Oracle SHA + snapshot/key contract on Python Oracle")
    ap.add_argument("--rng-check", action="store_true", help="Validate Rust PyMt19937 bit-exact parity vs CPython 3.12")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=20261205)
    args = ap.parse_args()

    if not args.self_check and not args.rng_check:
        ap.error("Specify --self-check and/or --rng-check")
    if args.self_check:
        run_self_check(args.games, args.base_seed)
    if args.rng_check:
        run_rng_check()


if __name__ == "__main__":
    main()
