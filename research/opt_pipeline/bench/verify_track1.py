#!/usr/bin/env python3
"""Track #1 A100 Build, Parity & Dev `20261300` Benchmark Suite (`verify_track1.py`).

Runs standalone on Colab A100 (`runtimes/arknova-a100-spec-2`, session `opt-pipeline`)
after Track #1 (`MacroSearch v4.2` + Public-Info v2 + Packed-Obs) is staged into `/content/research_opt`.

Hard Guardrails Enforced:
  - Strictly READ-ONLY on `/ema_3000M.pt`, `/content/arknova-rs`, `/content/oracle`.
  - Prepends `/root/.cargo/bin` to `PATH` for non-interactive shells (#27).
  - `CARGO_BUILD_JOBS=6` and `<= 6` CPU threads everywhere; VRAM `<= 16 GiB`.
  - Wheel installed STRICTLY to `/content/research_opt/pylibs` via `pip install --no-deps --target`
    (NEVER global site-packages, NEVER `--force-reinstall`), verified via `arknova_rs.__file__`.
  - NEVER imports `arknova_rs` in parent process before build/install; all parity & search gates
    run in fresh subprocesses with `PYTHONPATH=/content/research_opt/pylibs:/content/research_opt:/content/oracle`.
  - Dev seed `20261300` ONLY — refuses reserved holdout seeds `20261209`, `20261219`, `20262000`.
  - Pre/post `plan6a` health & `nvidia-smi` verification.

Gates:
  T1-0: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`,
        `maturin build --release`, isolated install to `/content/research_opt/pylibs`, and
        90/90 Asymmetric All-Pairs + 10/10 Mirror Frozen Oracle Parity (`max_obs_diff == 0.0`).
  T1-1: Missing Baseline — `M4 3B` 10-map `v4.1 Gen4_Titan` vs `M4 3B Greedy` on Dev `20261300`
        (`n_deals >= 25`, default 30 = 60g, `fail=0, trunc=0`).
  T1-2: Dev `20261300` A/B + Packed Speedup Gate (`<= 0.80x`):
        (a) `v4.2 mode=1 (skip_anchor_when_over) + pub_v2 + packed` vs `Greedy` (exact apples-to-apples speedup vs T1-1)
        (b) `v4.2 mode=1 + pub_v2 + packed` vs `v4.1` paired H2H (default 50 deals = 100g, 10-map)
        (c) `v4.2 mode=2 (endgame_no_anchor) + pub_v2 + packed` vs `v4.1` paired H2H (default 50 deals = 100g, 10-map)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
ORACLE_ROOT = Path(os.environ.get("ARKNOVA_ORACLE_ROOT", "/content/oracle"))
PYLIBS_ROOT = RS_ROOT / "pylibs"
RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")

# Exact Gen4_Titan champion preset (`export_v41/results/stage5d_holdout_jobs.json:6-48`)
GEN4_TITAN_BASE: dict[str, Any] = {
    "kind": "macro",
    "num_worlds": 24,
    "horizon_turns": 16,
    "max_rollout_steps": 300,
    "max_cands": 8,
    "opening_worlds": 48,
    "opening_horizon_turns": 14,
    "opening_max_cands": 14,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 48,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 3,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.7,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 2,
    "me_next_p_thresh": 0.8,
    "me_max_w": 0.75,
    "verify_extra_worlds": 40,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 64,
    "verify_stage3_t_thresh": 1.9,
}


def _check_plan6a() -> str:
    try:
        out = subprocess.check_output(["pgrep", "-af", "train_ppo|run_plan6a"], text=True, stderr=subprocess.DEVNULL)
        lines = [ln for ln in out.strip().splitlines() if "verify_track1" not in ln]
        return " | ".join(lines) if lines else "<none>"
    except Exception:
        return "<none>"


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "<unavailable>"


def _build_env(*, threads: int = 6) -> dict[str, str]:
    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    cur_path = env.get("PATH", "")
    if cargo_bin not in cur_path.split(":"):
        env["PATH"] = f"{cargo_bin}:{cur_path}" if cur_path else cargo_bin
    env["CARGO_BUILD_JOBS"] = str(min(6, max(1, int(threads))))
    env["RAYON_NUM_THREADS"] = str(min(6, max(1, int(threads))))
    env["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    env["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path | None = None) -> str:
    print(f"\n[CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or RS_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    lines = proc.stdout.splitlines()
    if proc.returncode != 0:
        tail = "\n".join(lines[-50:])
        print(f"[FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- OUTPUT TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Command failed ({desc}, rc={proc.returncode})")
    print(f"[OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _find_run_macro_bench(override: str) -> Path:
    if override:
        p = Path(override)
        assert p.is_file(), f"--run-macro-bench not found: {p}"
        return p
    candidates = [
        RS_ROOT / "python/bench/run_macro_bench.py",
        RS_ROOT / "python/eval/run_macro_bench.py",
        RS_ROOT / "python/search/run_macro_bench.py",
        RS_ROOT / "python/ppo/run_macro_bench.py",
        RS_ROOT / "run_macro_bench.py",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate Track #1 run_macro_bench.py in {[str(x) for x in candidates]}")


# Child-mode 1: 90/90 Asymmetric All-Pairs + 10/10 Mirror Frozen Oracle Parity
def _run_parity_child(workers: int, seed_base: int, out_json: Path) -> None:
    for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import random
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import numpy as np
    import arknova_rs
    from arknova.rl import encode as E

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL: arknova_rs loaded from {so_path}, expected under {PYLIBS_ROOT}!"
    )
    assert hasattr(arknova_rs, "MacroH2HRunner"), "Built arknova_rs missing MacroH2HRunner!"
    oracle_use_cython = bool(getattr(E, "USE_CYTHON", False))
    print(f"[PARITY-CHILD] Verified isolated arknova_rs={so_path} | oracle_use_cython={oracle_use_cython}", flush=True)

    pairs: list[tuple[str, str, int]] = []
    idx = 0
    for m0 in ALL_10_MAPS:
        for m1 in ALL_10_MAPS:
            pairs.append((m0, m1, seed_base + idx * 37))
            idx += 1
    assert len(pairs) == 100

    t0 = time.perf_counter()
    tot_steps = 0
    tot_obs = 0
    worst_diff = 0.0
    asym_done = 0
    mirror_done = 0
    tot_cdiv = {"display_mark": 0, "target_opt": 0}
    with ProcessPoolExecutor(max_workers=min(6, max(1, workers))) as ex:
        futs = {ex.submit(_verify_one_pair_worker, m0, m1, s): (m0, m1) for (m0, m1, s) in pairs}
        for fut in as_completed(futs):
            res = fut.result()
            tot_steps += res["steps"]
            tot_obs += res["obs_checks"]
            worst_diff = max(worst_diff, res["max_obs_diff"])
            tot_cdiv["display_mark"] += res["cdiv_adj"]["display_mark"]
            tot_cdiv["target_opt"] += res["cdiv_adj"]["target_opt"]
            if res["m0"] == res["m1"]:
                mirror_done += 1
            else:
                asym_done += 1

    dt = time.perf_counter() - t0
    assert asym_done == 90 and mirror_done == 10, f"Incomplete parity: asym={asym_done}/90 mirror={mirror_done}/10"
    assert worst_diff == 0.0, f"Oracle obs parity drift: max_obs_diff={worst_diff}"
    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "oracle_use_cython": oracle_use_cython,
        "cython_cdiv_adjustments": tot_cdiv,
        "asym_pairs_passed": asym_done,
        "mirror_maps_passed": mirror_done,
        "total_steps": tot_steps,
        "total_obs_checks": tot_obs,
        "max_obs_diff": worst_diff,
        "elapsed_s": round(dt, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[PARITY ALL PASS] 90/90 asym + 10/10 mirror | steps={tot_steps:,} | obs_chk={tot_obs:,} | "
        f"max_obs_diff={worst_diff:.2e} | use_cython={oracle_use_cython} cdiv_adj={tot_cdiv} | {dt:.1f}s",
        flush=True,
    )


def _compare_obs_exact_cdiv(
    py_st,
    py_opts,
    py_keys,
    rs_env,
    rs_keys,
    context: str,
    privileged: bool,
    compact_cells: bool,
    cdiv_counts: dict[str, int],
) -> float:
    """Bit-exact 15-key v17 parity check matching `_encode_cy.pyx` (`cdivision=True`) with zero tolerance.

    When `/content/oracle` runs pure Python (`not E.USE_CYTHON`), converts ONLY the two proven
    `_encode_cy.pyx` C-signed-modulo sites (`display_marks` at `_encode_cy.pyx:553` and `target` at
    `_encode_cy.pyx:202,219`) to exact `_encode_cy.pyx` values BEFORE enforcing `max_abs_diff == 0.0`.
    """
    import numpy as np
    from arknova.rl import encode as E
    from python.parity.check_10map_parity import OBS_KEYS_ALL

    py_by_key = {k: o for k, o in zip(py_keys, py_opts)}
    aligned_py_opts = [py_by_key[k] for k in rs_keys]
    py_obs = E.observe(
        py_st,
        aligned_py_opts,
        lookahead=False,
        privileged=privileged,
        compact_maps=True,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
    )
    py_batch = E.collate([py_obs])
    rs_batch = rs_env.encode_v17(
        privileged=privileged,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
        v18_housing=False,
    )

    if not getattr(E, "USE_CYTHON", False):
        me_idx = int(py_st.stack[-1].player)
        # Site 1: `_encode_cy.pyx:553` <-> `v17.rs:1482` (`display_marks` relative owner)
        dmarks = py_st.display_marks
        at = int(E.SET_SLICES["display"].start)
        for card_id in py_st.display[:6]:
            if card_id is not None:
                owner = dmarks.get(card_id)
                if (
                    owner is not None
                    and me_idx < int(owner)
                    and int(py_batch["sets"][0, at]) == int(E.CARD_INDEX[card_id])
                ):
                    py_val = np.float32((me_idx - int(owner)) % py_st.n)
                    cy_val = np.float32(-((int(owner) - me_idx) % py_st.n))
                    assert py_batch["set_extras"][0, at, 3] == py_val, (
                        f"{context}: unexpected pure-py display_mark set_extras={py_batch['set_extras'][0, at, 3]!r} != {py_val!r}"
                    )
                    py_batch["set_extras"][0, at, 3] = cy_val
                    cdiv_counts["display_mark"] += 1
                at += 1
        # Site 2: `_encode_cy.pyx:202,219` <-> `v17.rs:1144-1146` (`target` option rel-seat)
        for i, opt in enumerate(aligned_py_opts):
            if opt.key[0] == "target":
                q = int(opt.key[1])
                if me_idx < q:
                    py_val = np.float32((((me_idx - q) % py_st.n) + 1) / 5.0)
                    cy_val = np.float32(((-((q - me_idx) % py_st.n)) + 1) / 5.0)
                    assert py_batch["option_numbers"][i, 0] == py_val, (
                        f"{context}: unexpected pure-py target option_numbers={py_batch['option_numbers'][i, 0]!r} != {py_val!r}"
                    )
                    py_batch["option_numbers"][i, 0] = cy_val
                    cdiv_counts["target_opt"] += 1

    worst = 0.0
    for k in OBS_KEYS_ALL:
        pa = np.asarray(py_batch[k])
        ra = np.asarray(rs_batch[k])
        assert pa.shape == ra.shape, f"{context} key={k}: shape py={pa.shape} != rs={ra.shape}"
        assert pa.dtype == ra.dtype, f"{context} key={k}: dtype py={pa.dtype} != rs={ra.dtype}"
        diff = float(np.max(np.abs(pa.astype(np.float64) - ra.astype(np.float64)))) if pa.size else 0.0
        if diff > worst:
            worst = diff
        if diff != 0.0:
            idx = tuple(int(x) for x in np.unravel_index(np.argmax(np.abs(pa.astype(np.float64) - ra.astype(np.float64))), pa.shape))
            raise AssertionError(
                f"{context} (frame={py_st.stack[-1].kind}, priv={privileged}) key={k} max_abs_diff={diff} at idx={idx}: "
                f"py={pa[idx]!r} rs={ra[idx]!r}"
            )
    if compact_cells:
        pc = np.sort(np.asarray(py_batch["option_cell_ids"]), axis=1)
        rc = np.sort(np.asarray(rs_batch["option_cell_ids"]), axis=1)
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cell_ids mismatch"
    else:
        pc = np.asarray(py_batch["option_cells"])
        rc = np.asarray(rs_batch["option_cells"])
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cells mismatch"
    expected_pack = max(1, int((np.asarray(py_batch["sets"]) > 0).sum(axis=1).max()))
    assert int(rs_batch["pack_len"]) == expected_pack, f"{context}: pack_len rs={rs_batch['pack_len']} != {expected_pack}"
    return worst


def _verify_one_pair_worker(m0: str, m1: str, seed: int) -> dict[str, Any]:
    for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import random
    import arknova_rs
    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL in parity worker: {so_path}"
    )
    from arknova import engine as G
    from arknova.rl.endgame import projected_final_vps as py_proj_vp
    from python.parity.check_10map_parity import choose_option
    from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot

    py_st = G.new_game(
        n_players=2,
        seed=seed,
        map_name=m0,
        seat_maps=(m0, m1),
        marine_preview=True,
        marine_draft=True,
        peaceful=False,
        promo_packs=("arcade", "dice-tower-2024"),
    )
    rs_env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True, map_name=m0, seat_maps=(m0, m1))
    chooser = random.Random(seed * 65537 + 1337)
    steps = 0
    obs_checks = 0
    max_obs_diff = 0.0
    cdiv_adj = {"display_mark": 0, "target_opt": 0}

    while steps < 3500:
        ctx = f"{m0}_vs_{m1} seed={seed} step={steps}"
        assert py_st.over == rs_env.is_over(), f"{ctx}: over mismatch"
        diffs = diff_snapshots(extract_state_snapshot(py_st), json.loads(rs_env.snapshot_json()))
        if diffs:
            raise AssertionError(f"{ctx}: snapshot diffs: {diffs[:10]}")
        if py_st.over:
            assert list(py_st.scores) == list(rs_env.scores()), f"{ctx}: scores mismatch"
            assert list(G.winners(py_st)) == list(rs_env.winners()), f"{ctx}: winners mismatch"
            return {
                "m0": m0,
                "m1": m1,
                "steps": steps,
                "obs_checks": obs_checks,
                "max_obs_diff": max_obs_diff,
                "cdiv_adj": cdiv_adj,
            }
        assert G.to_move(py_st) == rs_env.to_move(), f"{ctx}: to_move mismatch"
        py_opts = G.legal_options(py_st)
        py_keys = canonical_option_keys(py_opts)
        rs_keys = rs_env.legal_keys_json()
        if set(py_keys) != set(rs_keys) or len(py_keys) != len(rs_keys):
            raise AssertionError(f"{ctx}: legal_options mismatch py={len(py_keys)} rs={len(rs_keys)}")
        assert py_proj_vp(py_st) == list(rs_env.projected_final_vps()), f"{ctx}: projected_final_vps mismatch"

        top_kind = py_st.stack[-1].kind
        if (steps % 12 == 0) or top_kind in ("sell", "token_break_order", "action_draft", "setup_keep"):
            priv = (steps % 2 == 1)
            compact = (steps % 3 == 0)
            d = _compare_obs_exact_cdiv(py_st, py_opts, py_keys, rs_env, rs_keys, ctx, priv, compact, cdiv_adj)
            max_obs_diff = max(max_obs_diff, d)
            obs_checks += 1
        idx = choose_option(py_opts, py_keys, chooser)
        G.step(py_st, py_opts[idx])
        rs_env.step_by_key_json(py_keys[idx])
        steps += 1
    raise AssertionError(f"{m0}_vs_{m1} seed={seed}: did not finish within 3500 steps!")


# Child-mode 2: Run MacroH2H jobs via Track #1's staged `run_macro_bench.py`
def _run_bench_child(jobs_json: Path, out_json: Path, bench_script: Path) -> None:
    for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import importlib.util
    import torch
    import arknova_rs

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL: arknova_rs loaded from {so_path}, expected under {PYLIBS_ROOT}!"
    )

    spec = importlib.util.spec_from_file_location("track1_run_macro_bench", str(bench_script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Prevent any hardcoded env override inside run_macro_bench from redirecting away from /content/research_opt
    spec.loader.exec_module(mod)
    os.environ["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    os.environ["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    # Re-assert isolated arknova_rs AFTER exec_module in case run_macro_bench mutated sys.path or reloaded!
    post_so = Path(sys.modules["arknova_rs"].__file__).resolve().as_posix()
    assert post_so.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL post-exec_module: sys.modules['arknova_rs']={post_so}, expected under {PYLIBS_ROOT}!"
    )
    if hasattr(mod, "arknova_rs"):
        mod_so = Path(mod.arknova_rs.__file__).resolve().as_posix()
        assert mod_so.startswith(PYLIBS_ROOT.resolve().as_posix()), (
            f"ISOLATION FAIL post-exec_module: mod.arknova_rs={mod_so}, expected under {PYLIBS_ROOT}!"
        )

    from python.ppo.eval_ladder import load_any_model

    jobs = json.loads(jobs_json.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache: dict[str, tuple[Any, str, Any]] = {}

    def get_m(path: str):
        if path not in cache:
            m, k, enc = load_any_model(path, device, use_ema=True)
            if hasattr(m, "fixed_board_id"):
                m.fixed_board_id = None
            cache[path] = (m, k, enc)
        return cache[path]

    out: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for j in jobs:
        name = j["name"]
        seed_b = int(j.get("seed_base", 20261300))
        assert seed_b not in RESERVED_SEEDS, f"Refusing reserved holdout seed {seed_b}!"
        ma, ka, _ = get_m(j["ckpt_a"])
        mb, kb, _ = get_m(j["ckpt_b"])
        kw = {k: v for k, v in j.items() if k not in ("name", "ckpt_a", "ckpt_b")}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = mod.run_macro_h2h(name, ma, ka, mb, kb, device, **kw)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res["peak_vram_gb"] = round(peak_gb, 3)
        res["arknova_rs_file"] = so_path
        assert int(res.get("failed", 0)) == 0 and int(res.get("truncated", 0)) == 0, (
            f"GATE FAIL on {name}: failed={res.get('failed')} truncated={res.get('truncated')}"
        )
        assert peak_gb <= 16.0, f"VRAM guardrail exceeded on {name}: {peak_gb:.2f} GiB > 16 GiB"
        out[name] = res
        out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


def gate_t1_0_build_and_parity(out_dir: Path, threads: int, skip_build: bool, skip_parity: bool) -> dict[str, Any]:
    print("\n================ GATE T1-0: BUILD, TESTS, CLIPPY, ISOLATED WHEEL & 90/90 PARITY ================", flush=True)
    env = _build_env(threads=threads)
    report: dict[str, Any] = {}

    if not skip_build:
        test_out = _run_cmd(["cargo", "test", "--workspace", "--", "--nocapture"], desc="T1-0a cargo test --workspace", env=env)
        passed_tests = [ln.strip() for ln in test_out.splitlines() if ln.strip().startswith("test ") and ln.strip().endswith("... ok")]
        report["cargo_test_passed_count"] = len(passed_tests)
        report["zero_leak_tests_seen"] = [
            ln for ln in passed_tests
            if any(k in ln.lower() for k in ("leak", "pouch", "reshuffle", "final", "public", "determinize", "anchor"))
        ]

        _run_cmd(
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
            desc="T1-0b cargo clippy --workspace --all-targets -- -D warnings",
            env=env,
        )
        report["cargo_clippy"] = "PASS (0 warnings)"

        wheels_dir = out_dir / "wheels"
        if wheels_dir.exists():
            shutil.rmtree(wheels_dir)
        wheels_dir.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [
                "maturin", "build", "--release",
                "--manifest-path", str(RS_ROOT / "crates/arknova-py/Cargo.toml"),
                "--out", str(wheels_dir),
            ],
            desc="T1-0c maturin build --release",
            env=env,
        )
        whls = sorted(wheels_dir.glob("arknova_rs-*.whl"), key=lambda p: p.stat().st_mtime)
        assert whls, f"No arknova_rs wheel found in {wheels_dir}"
        whl = whls[-1]

        # Strict isolation: wipe /content/research_opt/pylibs and install ONLY via --no-deps --target (NEVER global / --force-reinstall)
        if PYLIBS_ROOT.exists():
            shutil.rmtree(PYLIBS_ROOT)
        PYLIBS_ROOT.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(PYLIBS_ROOT), str(whl)],
            desc=f"T1-0d isolated pip install --target {PYLIBS_ROOT}",
            env=env,
        )
        report["wheel"] = str(whl)
        report["pylibs"] = str(PYLIBS_ROOT)

    if not skip_parity:
        parity_json = out_dir / "parity_90x10.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-parity",
                "--threads", str(threads),
                "--_internal-out", str(parity_json),
            ],
            desc="T1-0e 90/90 asymmetric + 10/10 mirror Frozen Oracle parity",
            env=env,
        )
        report["parity_90x10"] = json.loads(parity_json.read_text(encoding="utf-8"))

    print("[GATE T1-0 ALL PASS]", json.dumps(report, indent=2), flush=True)
    return report


def _make_titan_spec(*, terminal_anchor_mode: int, use_public_info_v2: bool, use_packed_obs: bool) -> dict[str, Any]:
    s = dict(GEN4_TITAN_BASE)
    s["terminal_anchor_mode"] = int(terminal_anchor_mode)
    s["use_public_info_v2"] = bool(use_public_info_v2)
    s["use_packed_obs"] = bool(use_packed_obs)
    return s


def gate_t1_1_and_2_dev_bench(
    ckpt_path: str,
    out_dir: Path,
    threads: int,
    gate1_deals: int,
    gate2_deals: int,
    dev_seed: int,
    bench_script: Path,
    only: str,
) -> dict[str, Any]:
    print("\n================ GATES T1-1 & T1-2: M4 3B 10-MAP BASELINE & v4.2 DEV A/B ================", flush=True)
    assert gate1_deals >= 25, f"Pitfall #6 guard: gate1_deals={gate1_deals} < 25!"
    assert gate2_deals >= 25, f"Pitfall #6 guard: gate2_deals={gate2_deals} < 25!"
    assert dev_seed not in RESERVED_SEEDS, f"Refusing reserved holdout seed {dev_seed}!"

    v41_spec = _make_titan_spec(terminal_anchor_mode=0, use_public_info_v2=False, use_packed_obs=False)
    v42_m1_spec = _make_titan_spec(terminal_anchor_mode=1, use_public_info_v2=True, use_packed_obs=True)
    v42_m2_spec = _make_titan_spec(terminal_anchor_mode=2, use_public_info_v2=True, use_packed_obs=True)
    greedy_spec = {"kind": "greedy"}

    all_jobs = [
        {
            "name": "G1_M4_3B_10map_v41_Titan_vs_Greedy",
            "ckpt_a": ckpt_path,
            "ckpt_b": ckpt_path,
            "spec_a": v41_spec,
            "spec_b": greedy_spec,
            "n_deals": gate1_deals,
            "seed_base": dev_seed,
            "num_threads": threads,
            "max_batch_size": 2048,
            "a_obs_value": False,  # 100% Zero-Leak determinized-world V_world per V3 §2.2
            "b_obs_value": False,
            "map_pool": list(ALL_10_MAPS),
        },
        {
            "name": "G2a_M4_3B_10map_v42_m1_Titan_vs_Greedy",
            "ckpt_a": ckpt_path,
            "ckpt_b": ckpt_path,
            "spec_a": v42_m1_spec,
            "spec_b": greedy_spec,
            "n_deals": gate1_deals,
            "seed_base": dev_seed,
            "num_threads": threads,
            "max_batch_size": 2048,
            "a_obs_value": False,
            "b_obs_value": False,
            "map_pool": list(ALL_10_MAPS),
        },
        {
            "name": "G2b_M4_3B_10map_v42_m1_pubv2_packed_vs_v41",
            "ckpt_a": ckpt_path,
            "ckpt_b": ckpt_path,
            "spec_a": v42_m1_spec,
            "spec_b": v41_spec,
            "n_deals": gate2_deals,
            "seed_base": dev_seed,
            "num_threads": threads,
            "max_batch_size": 2048,
            "a_obs_value": False,
            "b_obs_value": False,
            "map_pool": list(ALL_10_MAPS),
        },
        {
            "name": "G2c_M4_3B_10map_v42_m2_pubv2_packed_vs_v41",
            "ckpt_a": ckpt_path,
            "ckpt_b": ckpt_path,
            "spec_a": v42_m2_spec,
            "spec_b": v41_spec,
            "n_deals": gate2_deals,
            "seed_base": dev_seed,
            "num_threads": threads,
            "max_batch_size": 2048,
            "a_obs_value": False,
            "b_obs_value": False,
            "map_pool": list(ALL_10_MAPS),
        },
    ]

    if only == "gate1":
        jobs = all_jobs[:1]
    elif only == "speed":
        jobs = all_jobs[:2]
    elif only == "gate2":
        jobs = all_jobs[1:]
    else:
        jobs = all_jobs

    jobs_json = out_dir / "track1_dev_jobs.json"
    bench_out = out_dir / "track1_dev_results.json"
    jobs_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    env = _build_env(threads=threads)
    _run_cmd(
        [
            sys.executable, str(Path(__file__).resolve()),
            "--_internal-bench",
            "--_internal-jobs", str(jobs_json),
            "--_internal-out", str(bench_out),
            "--run-macro-bench", str(bench_script),
        ],
        desc=f"T1-1/T1-2 Dev 20261300 MacroH2H bench ({len(jobs)} jobs, T={threads})",
        env=env,
    )

    res = json.loads(bench_out.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {"jobs": res}
    if "G1_M4_3B_10map_v41_Titan_vs_Greedy" in res and "G2a_M4_3B_10map_v42_m1_Titan_vs_Greedy" in res:
        r41 = res["G1_M4_3B_10map_v41_Titan_vs_Greedy"]
        r42 = res["G2a_M4_3B_10map_v42_m1_Titan_vs_Greedy"]
        spg_ratio = round(float(r42["s_per_game"]) / max(1e-6, float(r41["s_per_game"])), 3)
        ms_ratio = round(float(r42["a_ms_per_dec"]) / max(1e-6, float(r41["a_ms_per_dec"])), 3)
        summary["packed_speedup_gate"] = {
            "v41_s_per_game": r41["s_per_game"],
            "v42_s_per_game": r42["s_per_game"],
            "s_per_game_ratio": spg_ratio,
            "v41_ms_per_dec": r41["a_ms_per_dec"],
            "v42_ms_per_dec": r42["a_ms_per_dec"],
            "ms_per_dec_ratio": ms_ratio,
            "target_le_080_pass": bool(spg_ratio <= 0.80 or ms_ratio <= 0.80),
        }
        print("[PACKED SPEEDUP GATE]", json.dumps(summary["packed_speedup_gate"], indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #1 A100 Build, Parity & Dev 20261300 Benchmark Suite.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/track1_verify")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gate1-deals", type=int, default=30, help="Paired deals for v4.1/v4.2 vs Greedy (30=60g, >=25)")
    ap.add_argument("--gate2-deals", type=int, default=50, help="Paired deals for v4.2 vs v4.1 H2H (50=100g, >=25)")
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--run-macro-bench", type=str, default="", help="Optional explicit path to Track #1 run_macro_bench.py")
    ap.add_argument("--skip-build", action="store_true", default=False)
    ap.add_argument("--skip-parity", action="store_true", default=False)
    ap.add_argument("--skip-bench", action="store_true", default=False)
    ap.add_argument("--only", type=str, default="all", choices=["all", "gate1", "speed", "gate2"])
    # Internal child-process entrypoints (ensures clean isolated arknova_rs import after wheel build)
    ap.add_argument("--_internal-parity", action="store_true", default=False)
    ap.add_argument("--_internal-bench", action="store_true", default=False)
    ap.add_argument("--_internal-jobs", type=str, default="")
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    if args._internal_parity:
        _run_parity_child(args.threads, 20307000, Path(args._internal_out))
        return
    if args._internal_bench:
        _run_bench_child(Path(args._internal_jobs), Path(args._internal_out), Path(args.run_macro_bench))
        return

    assert 1 <= args.threads <= 6, f"Guardrail violation: threads={args.threads} > 6!"
    assert args.dev_seed not in RESERVED_SEEDS, f"Refusing reserved holdout seed {args.dev_seed}!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_p6a = _check_plan6a()
    pre_smi = _nvidia_smi()
    print(f"[PRE-CHECK] plan6a={pre_p6a}\n[PRE-CHECK] nvidia-smi={pre_smi} | loadavg={os.getloadavg()}", flush=True)

    summary: dict[str, Any] = {
        "ckpt": args.ckpt,
        "threads": args.threads,
        "dev_seed": args.dev_seed,
        "pre_plan6a": pre_p6a,
        "pre_nvidia_smi": pre_smi,
    }
    t0 = time.perf_counter()
    summary["gate_t1_0"] = gate_t1_0_build_and_parity(out_dir, args.threads, args.skip_build, args.skip_parity)
    if not args.skip_bench:
        bench_script = _find_run_macro_bench(args.run_macro_bench)
        summary["run_macro_bench"] = str(bench_script)
        summary["gate_t1_1_2"] = gate_t1_1_and_2_dev_bench(
            args.ckpt, out_dir, args.threads, args.gate1_deals, args.gate2_deals, args.dev_seed, bench_script, args.only
        )

    post_p6a = _check_plan6a()
    post_smi = _nvidia_smi()
    summary["post_plan6a"] = post_p6a
    summary["post_nvidia_smi"] = post_smi
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)

    out_json = out_dir / "verify_track1_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[POST-CHECK] plan6a={post_p6a}\n[POST-CHECK] nvidia-smi={post_smi} | loadavg={os.getloadavg()}", flush=True)
    print(f"[VERIFY TRACK 1 DONE] saved {out_json} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
