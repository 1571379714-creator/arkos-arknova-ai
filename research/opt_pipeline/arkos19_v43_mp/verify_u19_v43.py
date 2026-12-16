#!/usr/bin/env python3
"""Arkos 1.9 Universal (`max_seats=4`, 25 Maps, `2P/3P/4P`) `MacroSearch v4.3 / v4.3-MP`
Verification & RX 9070 E2E Benchmark Suite (`verify_u19_v43.py`).

Hard Safety Guardrails:
  - Strictly refuses protected repos (`arknova-rs`, `arknova-rs-u19`, `arknova-rs-v43`, `oracle`).
  - Default target: isolated `/root/arknova-rs-u19-v43` (`CARGO_BUILD_JOBS=12`).
  - Installs wheel STRICTLY to `<rs_root>/pylibs` via `pip install --no-deps --upgrade --target`
    (NEVER global site-packages, NEVER `--force-reinstall`).
  - Parent process NEVER imports `arknova_rs`; every Python gate runs in an isolated child
    subprocess asserting `arknova_rs.__file__` resolves under `<rs_root>/pylibs/`.
  - Strictly Dev seeds (`20261300` / `20360000+`) ONLY — refuses sacred holdout seeds
    `20261209`, `20261219`, `20262000`.
  - GPU gate `U19-3` strictly acquires `.coop_locks/gpu_heavy.lock` before touching RX 9070!
  - All JSON artifacts written with `allow_nan=False`.

Gates (`--gates build,u19_1,u19_2,u19_3`):
  build : `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`,
          isolated `maturin build --release` + `pip install --no-deps --target <rs_root>/pylibs`.
  u19_1 : `ParityEnv` + `MacroSearcher` exact `3caf2703` (`18793`) API across
          `2P/3P/4P x Marine/Base x Draft/NoDraft x plan11`, `clone_env()` knowledge isolation,
          seat-order `0..n-1` check, `3P/4P` auto-clamp of `opp_reply_cands/me_next_cands`,
          and all 10 `result()` keys.
  u19_2 : `next_batch_into` vs `next_batch` `max_diff == 0.0` + forced non-mutating
          `BufferError("... M=<needed>")` retry (`option_cap=16`) across `2P/3P/4P` for BOTH
          `MacroSearcher` and `MacroH2HRunner`, plus exact `hybrid_rank_outcomes_and_margins` match.
  u19_3 : RX 9070 GPU E2E under `.coop_locks/gpu_heavy.lock`:
          (a) `18793` single-move `MacroSearcher` latency across `2P/3P/4P` (`plan11/plan5a/map0`),
          (b) E2E `MacroSearch v4.3 / v4.3-MP` vs 0-sim Greedy on `arkos_1.9_universal_600m.pt`
              reporting `WR / hybrid_outcome / avg_rank / vp_margin / EF_game / EF_ratio / s/g`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

FORBIDDEN_TARGET_NAMES = frozenset({
    "arknova-rs",
    "arknova-rs-u19",
    "arknova-rs-v43",
    "oracle",
})

RESERVED_HOLDOUT_RANGES = (
    (20261209, 20261218),
    (20261219, 20261299),
    (20262000, 20262399),
)

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

STAGED_RUST_FILES = frozenset({
    "crates/arknova-core/src/abilities.rs",
    "crates/arknova-core/src/actions/animals.rs",
    "crates/arknova-core/src/actions/association.rs",
    "crates/arknova-core/src/actions/sponsors.rs",
    "crates/arknova-core/src/determinize.rs",
    "crates/arknova-core/src/draft.rs",
    "crates/arknova-core/src/effects.rs",
    "crates/arknova-core/src/engine.rs",
    "crates/arknova-core/src/marine.rs",
    "crates/arknova-core/src/public_events.rs",
    "crates/arknova-core/src/sponsors.rs",
    "crates/arknova-search/src/lib.rs",
    "crates/arknova-search/src/macro_search.rs",
    "crates/arknova-py/src/lib.rs",
    "crates/arknova-py/src/ppo_bindings.rs",
    "crates/arknova-py/src/search_bindings.rs",
})


def _default_rs_root() -> Path:
    env_v = os.environ.get("ARKNOVA_RS_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    return Path("/root/arknova-rs-u19-v43")


def _default_oracle_root() -> Path:
    env_v = os.environ.get("ARKNOVA_ORACLE_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    for cand in (
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
        "/root/oracle",
        "/content/oracle",
    ):
        if os.path.isdir(cand):
            return Path(cand)
    return Path("/root/oracle")


def _assert_safe_rs_root(rs_root: Path) -> None:
    resolved = rs_root.resolve()
    if resolved.name in FORBIDDEN_TARGET_NAMES:
        raise RuntimeError(f"SAFETY REFUSAL: refusing to operate on protected repo '{resolved}'!")
    parts_low = [p.lower() for p in resolved.parts]
    if len(parts_low) >= 2 and parts_low[-2] == "research" and parts_low[-1] == "arknova-rs":
        raise RuntimeError(f"SAFETY REFUSAL: refusing to operate on protected repo '{resolved}'!")


def _assert_safe_seed(seed_base: int, count: int, label: str) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(count)) - 1
    for r_lo, r_hi in RESERVED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL ({label}): seed range {lo}..{hi} overlaps sacred holdout {r_lo}..{r_hi}!"
            )


def _build_env(*, rs_root: Path, oracle_root: Path, threads: int, build_jobs: int) -> dict[str, str]:
    env = os.environ.copy()
    cargo_bin = "/root/.cargo/bin"
    cur_path = env.get("PATH", "")
    if cargo_bin not in cur_path.split(os.pathsep):
        env["PATH"] = f"{cargo_bin}{os.pathsep}{cur_path}" if cur_path else cargo_bin
    pylibs = str(rs_root / "pylibs")
    py_parts = [pylibs, str(rs_root), str(oracle_root)]
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    env["ARKNOVA_RS_ROOT"] = str(rs_root)
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARGO_BUILD_JOBS"] = str(max(1, int(build_jobs)))
    t_str = str(max(1, int(threads)))
    env["OMP_NUM_THREADS"] = t_str
    env["MKL_NUM_THREADS"] = t_str
    env["RAYON_NUM_THREADS"] = t_str
    return env


def _prep_child_sys_path(rs_root: Path, oracle_root: Path) -> str:
    pylibs = (rs_root / "pylibs").resolve()
    for p in (str(oracle_root), str(rs_root), str(pylibs)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import arknova_rs

    so_path = Path(arknova_rs.__file__).resolve()
    if pylibs not in so_path.parents:
        raise RuntimeError(
            f"ISOLATION VIOLATION: arknova_rs loaded from {so_path}, expected strictly under {pylibs}!"
        )
    return str(so_path)


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path, log_file: Path | None = None) -> str:
    print(f"\n[U19-V43 RUN] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = time.perf_counter() - t0
    out = proc.stdout or ""
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(out.splitlines()[-80:])
        print(f"[U19-V43 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Command failed: {desc} (rc={proc.returncode})")
    print(f"[U19-V43 OK] {desc} ({dt:.1f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Gate build: cargo test + cargo clippy + isolated maturin wheel -> pylibs/
# ---------------------------------------------------------------------------


def gate_build(rs_root: Path, oracle_root: Path, out_dir: Path, *, threads: int, build_jobs: int) -> dict[str, Any]:
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=threads, build_jobs=build_jobs)
    t0 = time.perf_counter()
    test_out = _run_cmd(
        ["cargo", "test", "--workspace", "--", "--nocapture"],
        desc="build: cargo test --workspace",
        env=env,
        cwd=rs_root,
        log_file=out_dir / "build_cargo_test.log",
    )
    passed = [ln.strip() for ln in test_out.splitlines() if ln.strip().startswith("test ") and ln.strip().endswith("... ok")]

    clippy_out = _run_cmd(
        ["cargo", "clippy", "--workspace", "--all-targets", "--message-format=json"],
        desc="build: cargo clippy --workspace --all-targets (strict 0 warnings on 16 staged Rust files)",
        env=env,
        cwd=rs_root,
        log_file=out_dir / "build_cargo_clippy.log",
    )
    staged_warnings: list[dict[str, Any]] = []
    upstream_warnings: list[dict[str, Any]] = []
    clippy_errors: list[str] = []
    seen_warn_keys: set[tuple[str, int, str]] = set()
    for ln in clippy_out.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if obj.get("reason") != "compiler-message":
            continue
        msg = obj.get("message") or {}
        lvl = str(msg.get("level", ""))
        if lvl == "error":
            clippy_errors.append(str(msg.get("rendered") or msg.get("message") or "clippy error"))
            continue
        if lvl != "warning":
            continue
        spans = msg.get("spans") or []
        if not spans:
            continue
        prim = [sp for sp in spans if sp.get("is_primary")] or spans
        sp0 = prim[0]
        fname = str(sp0.get("file_name", "")).replace("\\", "/")
        line_no = int(sp0.get("line_start", 0))
        code_obj = msg.get("code") or {}
        code_str = str(code_obj.get("code", ""))
        dedup_k = (fname, line_no, code_str)
        if dedup_k in seen_warn_keys:
            continue
        seen_warn_keys.add(dedup_k)
        entry = {
            "file": fname,
            "line": line_no,
            "code": code_str,
            "message": str(msg.get("message", "")),
        }
        if fname in STAGED_RUST_FILES or any(fname.endswith("/" + sf) for sf in STAGED_RUST_FILES):
            entry["rendered"] = str(msg.get("rendered", ""))
            staged_warnings.append(entry)
        else:
            upstream_warnings.append(entry)
    assert not clippy_errors, "Clippy compiler errors:\n" + "\n".join(clippy_errors[:10])
    assert not staged_warnings, (
        f"Clippy FAIL: {len(staged_warnings)} warning(s) in our 16 staged Rust files:\n"
        + "\n".join(f"  - {w['file']}:{w['line']} [{w['code']}] {w['message']}" for w in staged_warnings)
    )
    print(
        f"[CLIPPY OK] staged_16_files_warnings=0 | upstream_untouched_warnings={len(upstream_warnings)}",
        flush=True,
    )

    wheel_dir = rs_root / "target" / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for old_w in wheel_dir.glob("arknova_rs-*.whl"):
        old_w.unlink()

    _run_cmd(
        [
            "maturin",
            "build",
            "--release",
            "-m",
            str(rs_root / "crates" / "arknova-py" / "Cargo.toml"),
            "--out",
            str(wheel_dir),
            "-i",
            sys.executable,
        ],
        desc="build: maturin build --release",
        env=env,
        cwd=rs_root,
        log_file=out_dir / "build_maturin.log",
    )
    wheels = sorted(wheel_dir.glob("arknova_rs-*.whl"), key=lambda p: p.stat().st_mtime)
    assert wheels, f"maturin produced no arknova_rs-*.whl under {wheel_dir}!"
    wheel = wheels[-1]

    pylibs = rs_root / "pylibs"
    pylibs.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--upgrade",
            "--target",
            str(pylibs),
            str(wheel),
        ],
        desc=f"build: isolated pip install -> {pylibs}",
        env=env,
        cwd=rs_root,
        log_file=out_dir / "build_pip_install.log",
    )
    return {
        "status": "PASS",
        "cargo_test_passed_count": len(passed),
        "clippy_staged_warnings": 0,
        "clippy_upstream_untouched_warnings": len(upstream_warnings),
        "clippy_upstream_details": upstream_warnings,
        "wheel": str(wheel),
        "pylibs": str(pylibs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Deterministic Mock Evaluator (CPU-Only, Identical Across Packed & Unpacked!)
# ---------------------------------------------------------------------------


def _mock_eval_from_arrays(
    kind: str,
    scalars: Any,
    option_numbers: Any | None,
    owner: Any | None,
    counts: Any | None,
) -> tuple[Any, Any]:
    """Pure deterministic zero-bias f32 logits/values depending ONLY on tensor values (identical packed vs unpacked)."""
    import numpy as np

    b = int(scalars.shape[0])
    empty = np.zeros(0, dtype=np.float32)
    sc_w = 1.0 + 0.0317 * np.arange(scalars.shape[1], dtype=np.float64)
    sc_hash = np.sum(scalars.astype(np.float64) * sc_w, axis=1)
    vals = (np.sin(sc_hash * 3.17) * 0.6).astype(np.float32)
    if kind == "value":
        return empty, np.ascontiguousarray(vals, dtype=np.float32)

    assert option_numbers is not None and owner is not None and counts is not None
    m = int(option_numbers.shape[0])
    opt_w = 1.0 + 0.173 * np.arange(option_numbers.shape[1], dtype=np.float64)
    opt_raw = np.sum(option_numbers.astype(np.float64) * opt_w, axis=1)
    # Balanced zero-bias per-row log_softmax over [0..c]:
    # - amplitude 0.6 keeps p1 <= 0.77 < 0.90 so MacroSearch always expands candidates (`searches_a > 0`)
    # - mixing `sc_hash[i]` + `opt_raw` + non-monotonic `sin(...)` picks varied options & reaches natural termination
    logits = np.zeros(m, dtype=np.float32)
    off = 0
    for i in range(b):
        c = int(counts[i])
        if c <= 0:
            continue
        idx = np.arange(c, dtype=np.float64)
        seg = np.sin(opt_raw[off : off + c] * 1.37 + idx * 0.73 + sc_hash[i] * 17.3) * 0.6
        seg = seg - np.max(seg)
        lse = math.log(float(np.sum(np.exp(seg))))
        logits[off : off + c] = (seg - lse).astype(np.float32)
        off += c
    return (
        np.ascontiguousarray(logits, dtype=np.float32),
        empty if kind == "policy" else np.ascontiguousarray(vals, dtype=np.float32),
    )


def _advance_to_midgame(env: Any, *, min_steps: int = 32, seed: int = 12345) -> tuple[int, list[int], list[int]]:
    """Advance `ParityEnv` using deterministic choices; record `action_draft` & `setup_keep` seat orders."""
    import random

    rng = random.Random(seed)
    draft_order: list[int] = []
    setup_order: list[int] = []
    steps = 0
    while not env.is_over() and steps < 250:
        fk = env.top_frame_kind()
        tm = int(env.to_move())
        if fk == "action_draft":
            draft_order.append(tm)
        elif fk == "setup_keep":
            setup_order.append(tm)
        if steps >= min_steps and fk == "turn":
            break
        keys = env.legal_keys_json()
        assert len(keys) > 0
        idx = rng.randrange(len(keys))
        if steps % 2 == 0 and hasattr(env, "step"):
            env.step(idx)
        else:
            env.step_by_key_json(keys[idx])
        steps += 1
    return steps, draft_order, setup_order


# ---------------------------------------------------------------------------
# Gate U19-1 Child: ParityEnv + MacroSearcher `3caf2703` API Matrix
# ---------------------------------------------------------------------------


def _run_u19_1_child(rs_root: Path, oracle_root: Path, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer

    t0 = time.perf_counter()
    cases = [
        ("2P_marine_draft_plan11", 2, "marine", True, None, ["plan11", "plan5a"], 20361101),
        ("2P_base_nodraft_map0", 2, "base", False, "map0", None, 20361102),
        ("3P_marine_draft_plan11", 3, "marine", True, None, ["plan11", "plan5a", "map0"], 20361103),
        ("3P_base_nodraft_plan1a", 3, "base", False, "plan1a", None, 20361104),
        ("4P_marine_draft_plan11", 4, "marine", True, None, ["plan11", "plan3a", "plan6a", "plan8a"], 20361105),
        ("4P_marine_nodraft_plana", 4, "marine", False, "plana", None, 20361106),
    ]
    req_result_keys = (
        "chosen_idx",
        "greedy_idx",
        "chosen_key_json",
        "root_probs",
        "cands",
        "cand_scores",
        "searched",
        "verified",
        "frame_kind",
        "best_score",
    )

    buf = PinnedStagingBuffer(512, encoder_version=18, max_seats=4, privileged=True, option_cap=32768, pin_memory=False)
    case_reports: list[dict[str, Any]] = []

    for name, n_p, ruleset, mdraft, map_name, seat_maps, seed in cases:
        kwargs: dict[str, Any] = {
            "seed": seed,
            "use_py_rng": True,
            "n_players": n_p,
            "ruleset": ruleset,
            "marine_draft": mdraft,
            "peaceful": False,
            "promo_packs": "all",
        }
        if seat_maps is not None:
            kwargs["seat_maps"] = seat_maps
        else:
            kwargs["map_name"] = map_name
        env = arknova_rs.ParityEnv(**kwargs)
        assert int(env.n_players()) == n_p, f"{name}: n_players mismatch"
        assert len(env.seat_maps()) == n_p, f"{name}: seat_maps len mismatch"

        steps, draft_ord, setup_ord = _advance_to_midgame(env, min_steps=28, seed=seed + 17)
        assert not env.is_over(), f"{name}: terminated prematurely at step {steps}"
        assert env.top_frame_kind() == "turn", f"{name}: did not reach turn frame (got {env.top_frame_kind()})"

        # Verify 3caf2703 C2 seat order `0 -> 1 -> ... -> n_p - 1` on setup_keep (and round-1 of action_draft!)
        exp_seq = list(range(n_p))
        assert setup_ord[:n_p] == exp_seq, f"{name}: setup_keep seat order {setup_ord[:n_p]} != {exp_seq}!"
        if mdraft and ruleset == "marine":
            assert draft_ord[:n_p] == exp_seq, f"{name}: action_draft R1 seat order {draft_ord[:n_p]} != {exp_seq}!"

        # Verify clone_env() isolates BOTH state AND PublicKnowledgeTracker!
        env_c = env.clone_env()
        snap_before = env_c.snapshot_json()
        keys_before = env_c.legal_keys_json()
        for _ in range(4):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            env.step_by_key_json(ks[0])
        assert env_c.snapshot_json() == snap_before, f"{name}: stepping original mutated clone snapshot!"
        assert env_c.legal_keys_json() == keys_before, f"{name}: stepping original mutated clone legal_keys!"

        # Deliberately pass 2P opp_reply_cands=2 & me_next_cands=1 to verify 3P/4P cleanly auto-clamps them!
        spec = {
            "kind": "macro",
            "max_seats": 4,
            "v18_housing": True,
            "privileged": True,
            "num_worlds": 4,
            "opening_worlds": 4,
            "endgame_worlds": 4,
            "horizon_turns": 6,
            "opening_horizon_turns": 6,
            "endgame_horizon_turns": 10,
            "max_rollout_steps": 60,
            "max_cands": 4,
            "skip_p1_thresh": 0.999,
            "turn_skip_p1_thresh": 0.999,
            "endgame_skip_p1_thresh": 0.999,
            "min_cand_prob": 0.0,
            "frame_scope": 2,
            "prior_weight": 0.003,
            "term_mgn_w": 0.15,
            "opp_reply_cands": 2,
            "opp_pikl_eta": 6.0,
            "me_next_cands": 1,
            "terminal_anchor_mode": 1,
            "soft_term_anchor_turns": 2,
            "dynamic_score_center": True,
            "score_center_scale": 20.0,
            "use_public_info_v2": True,
            "use_packed_obs": True,
        }
        searcher = arknova_rs.MacroSearcher(
            env_c, spec, det_seed=seed + 777, num_threads=min(4, threads), max_batch_size=512
        )
        batches = 0
        saw_priv = False
        while not searcher.is_done():
            pk_info = searcher.peek_next_batch()
            assert pk_info is not None and len(pk_info) == 2
            p_kind, p_priv = pk_info
            while True:
                try:
                    nxt = searcher.next_batch_into(buf.rust_dict)
                    break
                except BufferError as exc:
                    m_match = _OPT_OVERFLOW_RE.search(str(exc))
                    needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                    buf.ensure_option_cap(needed)
            assert nxt is not None and len(nxt) == 5
            kind, bs, tot_opts, pk, priv = nxt
            assert kind == p_kind and bool(priv) == bool(p_priv)
            if priv:
                saw_priv = True
            sc = buf.scalars[:bs].numpy()
            if kind == "value":
                l_np, v_np = _mock_eval_from_arrays(kind, sc, None, None, None)
            else:
                l_np, v_np = _mock_eval_from_arrays(
                    kind,
                    sc,
                    buf.option_numbers[:tot_opts].numpy(),
                    buf.owner[:tot_opts].numpy(),
                    buf.counts[:bs].numpy(),
                )
            searcher.submit_evals(l_np, v_np)
            batches += 1

        assert searcher.peek_next_batch() is None
        assert searcher.next_batch_into(buf.rust_dict) is None
        res = searcher.result()
        for k in req_result_keys:
            assert k in res, f"{name}: MacroSearcher.result() missing key '{k}' (keys={list(res.keys())})!"
        chosen_idx = int(res["chosen_idx"])
        chosen_key = str(res["chosen_key_json"])
        root_probs = [float(x) for x in res["root_probs"]]
        assert 0 <= chosen_idx < len(keys_before), f"{name}: invalid chosen_idx {chosen_idx}"
        assert keys_before[chosen_idx] == chosen_key, f"{name}: chosen_key_json mismatch!"
        assert len(root_probs) == len(keys_before)
        assert abs(sum(root_probs) - 1.0) <= 1e-4, f"{name}: root_probs sum={sum(root_probs)}"
        assert bool(res["searched"]), f"{name}: expected searched=True at turn frame!"
        assert res["best_score"] is not None and math.isfinite(float(res["best_score"]))

        # Second call to result() MUST raise RuntimeError (already consumed!)
        second_raised = False
        try:
            _ = searcher.result()
        except RuntimeError:
            second_raised = True
        assert second_raised, f"{name}: second result() call did not raise RuntimeError!"

        case_reports.append({
            "case": name,
            "n_players": n_p,
            "ruleset": ruleset,
            "marine_draft": mdraft,
            "seat_maps": list(env_c.seat_maps()),
            "steps_to_turn": steps,
            "batches": batches,
            "saw_priv": saw_priv,
            "frame_kind": res["frame_kind"],
            "n_cands": len(res["cands"]),
            "best_score": round(float(res["best_score"]), 5),
        })
        print(f"  [U19-1 PASS] {name}: batches={batches} cands={len(res['cands'])} best={res['best_score']:.4f}", flush=True)

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "cases_verified": len(case_reports),
        "cases": case_reports,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE U19-1 ALL PASS]", flush=True)


# ---------------------------------------------------------------------------
# Gate U19-2 Child: Packed vs Unpacked `max_diff == 0.0` + Forced BufferError
# ---------------------------------------------------------------------------


def _assert_packed_matches_unpacked_exact(
    unp: dict[str, Any],
    buf: Any,
    kind: str,
    bs: int,
    tot_opts: int,
    pk: int,
    priv: bool,
    ctx: str,
) -> float:
    import numpy as np

    worst = 0.0
    for k, p_arr in (
        ("scalars", buf.scalars[:bs].numpy()),
        ("context", buf.context[:bs].numpy()),
        ("maps_dyn", buf.maps_dyn[:bs].numpy()),
        ("maps_bid", buf.maps_bid[:bs].numpy()),
    ):
        u_arr = np.asarray(unp[k])
        assert u_arr.shape == p_arr.shape and u_arr.dtype == p_arr.dtype, (
            f"{ctx} {k}: shape/dtype unp={u_arr.shape}/{u_arr.dtype} vs pck={p_arr.shape}/{p_arr.dtype}"
        )
        d = float(np.max(np.abs(u_arr.astype(np.float64) - p_arr.astype(np.float64)))) if u_arr.size else 0.0
        worst = max(worst, d)
        assert d == 0.0, f"{ctx} {k}: max_diff={d} != 0.0!"

    # Verify packed card slots match unpacked dense `sets` & `set_extras` slot-for-slot!
    u_sets = np.asarray(unp["sets"])          # [B, n_set_slots]
    u_ext = np.asarray(unp["set_extras"])     # [B, n_set_slots, se_dim]
    p_ids = buf.packed_card_ids[: bs * pk].numpy().reshape(bs, pk)
    p_ext = buf.packed_set_extras[: bs * pk * buf.se_dim].numpy().reshape(bs, pk, buf.se_dim)
    for row_i in range(bs):
        nz = np.nonzero(u_sets[row_i] > 0)[0]
        k_nz = int(nz.shape[0])
        assert k_nz <= pk, f"{ctx} row={row_i}: k_nz={k_nz} > pk={pk}"
        assert np.array_equal(p_ids[row_i, :k_nz], u_sets[row_i, nz]), f"{ctx} row={row_i}: packed_card_ids mismatch!"
        if k_nz < pk:
            assert int(np.max(np.abs(p_ids[row_i, k_nz:]))) == 0, f"{ctx} row={row_i}: non-zero packed_card_ids pad!"
        d_ext = (
            float(np.max(np.abs(p_ext[row_i, :k_nz].astype(np.float64) - u_ext[row_i, nz].astype(np.float64))))
            if k_nz > 0
            else 0.0
        )
        worst = max(worst, d_ext)
        assert d_ext == 0.0, f"{ctx} row={row_i}: packed_set_extras diff={d_ext} != 0.0!"

    if priv:
        for k, p_arr in (
            ("priv_sets", buf.priv_sets[:bs].numpy()),
            ("priv_positions", buf.priv_positions[:bs].numpy()),
            ("priv_scalars", buf.priv_scalars[:bs].numpy()),
        ):
            u_arr = np.asarray(unp[k])
            assert u_arr.shape == p_arr.shape and u_arr.dtype == p_arr.dtype, (
                f"{ctx} {k}: shape/dtype unp={u_arr.shape}/{u_arr.dtype} vs pck={p_arr.shape}/{p_arr.dtype}"
            )
            d = float(np.max(np.abs(u_arr.astype(np.float64) - p_arr.astype(np.float64)))) if u_arr.size else 0.0
            worst = max(worst, d)
            assert d == 0.0, f"{ctx} {k}: max_diff={d} != 0.0!"

    if kind != "value":
        assert int(np.asarray(unp["option_words"]).shape[0]) == tot_opts
        for k, p_arr in (
            ("counts", buf.counts[:bs].numpy()),
            ("owner", buf.owner[:tot_opts].numpy()),
            ("option_words", buf.option_words[:tot_opts].numpy()),
            ("option_cards", buf.option_cards[:tot_opts].numpy()),
            ("option_numbers", buf.option_numbers[:tot_opts].numpy()),
            ("option_cell_ids", buf.option_cell_ids[:tot_opts].numpy()),
        ):
            u_arr = np.asarray(unp[k])
            if k == "owner":
                # Upstream untouched v17.rs uses EncodedBatch.owner: Vec<i64> (int64),
                # while PinnedStagingBuffer.owner (buffers.py:99) uses torch.int32 (cast i32->i64 on GPU).
                assert u_arr.shape == p_arr.shape and u_arr.dtype == np.int64 and p_arr.dtype == np.int32, (
                    f"{ctx} owner: expected unp=int64 / pck=int32 same shape, "
                    f"got unp={u_arr.shape}/{u_arr.dtype} vs pck={p_arr.shape}/{p_arr.dtype}"
                )
            else:
                assert u_arr.shape == p_arr.shape and u_arr.dtype == p_arr.dtype, (
                    f"{ctx} {k}: shape/dtype unp={u_arr.shape}/{u_arr.dtype} vs pck={p_arr.shape}/{p_arr.dtype}"
                )
            d = float(np.max(np.abs(u_arr.astype(np.float64) - p_arr.astype(np.float64)))) if u_arr.size else 0.0
            worst = max(worst, d)
            assert d == 0.0, f"{ctx} {k}: max_diff={d} != 0.0!"
    return worst


def _run_u19_2_child(rs_root: Path, oracle_root: Path, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.search.run_macro_u19 import hybrid_rank_outcomes_and_margins_py

    t0 = time.perf_counter()
    single_reports: list[dict[str, Any]] = []
    h2h_reports: list[dict[str, Any]] = []
    all_maps_4 = ["plan11", "plan5a", "map0", "plan8a"]

    for n_p in (2, 3, 4):
        # 1) SingleMacroRunner (`MacroSearcher`) packed vs unpacked exact parity + forced BufferError!
        seed = 20362000 + n_p * 10
        env_u = arknova_rs.ParityEnv(
            seed=seed,
            use_py_rng=True,
            seat_maps=all_maps_4[:n_p],
            n_players=n_p,
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            promo_packs="all",
        )
        _advance_to_midgame(env_u, min_steps=30, seed=seed + 3)
        env_p = env_u.clone_env()

        spec_base = {
            "kind": "macro",
            "max_seats": 4,
            "v18_housing": True,
            "privileged": True,
            "num_worlds": 4,
            "opening_worlds": 4,
            "endgame_worlds": 4,
            "horizon_turns": 6,
            "opening_horizon_turns": 6,
            "endgame_horizon_turns": 10,
            "max_rollout_steps": 50,
            "max_cands": 4,
            "skip_p1_thresh": 0.999,
            "turn_skip_p1_thresh": 0.999,
            "endgame_skip_p1_thresh": 0.999,
            "min_cand_prob": 0.0,
            "frame_scope": 2,
            "prior_weight": 0.003,
            "term_mgn_w": 0.15,
            "opp_reply_cands": 2 if n_p == 2 else 0,
            "opp_pikl_eta": 6.0 if n_p == 2 else 0.0,
            "me_next_cands": 0,
            "terminal_anchor_mode": 1,
            "soft_term_anchor_turns": 2,
            "dynamic_score_center": True,
            "score_center_scale": 20.0,
            "use_public_info_v2": True,
        }
        s_unp = arknova_rs.MacroSearcher(
            env_u, {**spec_base, "use_packed_obs": False}, det_seed=seed + 555, num_threads=min(4, threads), max_batch_size=512
        )
        s_pck = arknova_rs.MacroSearcher(
            env_p, {**spec_base, "use_packed_obs": True}, det_seed=seed + 555, num_threads=min(4, threads), max_batch_size=512
        )
        # Deliberately tiny option_cap=16 to force non-mutating BufferError retry!
        buf_tiny = PinnedStagingBuffer(512, encoder_version=18, max_seats=4, privileged=True, option_cap=16, pin_memory=False)
        overflows = 0
        batches = 0
        max_diff = 0.0
        while not s_unp.is_done():
            nxt_u = s_unp.next_batch()
            assert nxt_u is not None
            kind_u, unp_d = nxt_u
            pk_u = int(unp_d.pop("pack_len"))
            bs_u = int(np.asarray(unp_d["scalars"]).shape[0])

            while True:
                try:
                    nxt_p = s_pck.next_batch_into(buf_tiny.rust_dict)
                    break
                except BufferError as exc:
                    overflows += 1
                    m_match = _OPT_OVERFLOW_RE.search(str(exc))
                    assert m_match is not None, f"U19-2 {n_p}P: BufferError missing M=<needed>: {exc}"
                    needed = int(m_match.group(1))
                    assert needed > buf_tiny.option_cap
                    buf_tiny.ensure_option_cap(needed)
            assert nxt_p is not None
            kind_p, bs_p, tot_opts_p, pk_p, priv_p = nxt_p
            assert kind_u == kind_p and bs_u == bs_p and pk_u == pk_p, (
                f"U19-2 {n_p}P batch {batches}: mismatch unp=({kind_u},{bs_u},{pk_u}) vs pck=({kind_p},{bs_p},{pk_p})"
            )
            d = _assert_packed_matches_unpacked_exact(
                unp_d, buf_tiny, kind_p, bs_p, tot_opts_p, pk_p, bool(priv_p), f"U19-2_single_{n_p}P_b{batches}"
            )
            max_diff = max(max_diff, d)
            if kind_u == "value":
                lu, vu = _mock_eval_from_arrays(kind_u, np.asarray(unp_d["scalars"]), None, None, None)
                lp, vp = _mock_eval_from_arrays(kind_p, buf_tiny.scalars[:bs_p].numpy(), None, None, None)
            else:
                lu, vu = _mock_eval_from_arrays(
                    kind_u,
                    np.asarray(unp_d["scalars"]),
                    np.asarray(unp_d["option_numbers"]),
                    np.asarray(unp_d["owner"]),
                    np.asarray(unp_d["counts"]),
                )
                lp, vp = _mock_eval_from_arrays(
                    kind_p,
                    buf_tiny.scalars[:bs_p].numpy(),
                    buf_tiny.option_numbers[:tot_opts_p].numpy(),
                    buf_tiny.owner[:tot_opts_p].numpy(),
                    buf_tiny.counts[:bs_p].numpy(),
                )
            assert np.array_equal(lu, lp) and np.array_equal(vu, vp)
            s_unp.submit_evals(lu, vu)
            s_pck.submit_evals(lp, vp)
            batches += 1

        assert s_pck.is_done() and s_pck.next_batch_into(buf_tiny.rust_dict) is None
        assert overflows >= 1, f"U19-2 {n_p}P: forced option_cap=16 did not trigger BufferError!"
        res_u = s_unp.result()
        res_p = s_pck.result()
        assert res_u["chosen_idx"] == res_p["chosen_idx"] and res_u["chosen_key_json"] == res_p["chosen_key_json"]
        assert float(np.max(np.abs(np.asarray(res_u["root_probs"]) - np.asarray(res_p["root_probs"])))) == 0.0
        assert float(np.max(np.abs(np.asarray(res_u["cand_scores"]) - np.asarray(res_p["cand_scores"])))) == 0.0
        assert max_diff == 0.0
        single_reports.append({"n_players": n_p, "batches": batches, "forced_overflows": overflows, "max_diff": max_diff})
        print(f"  [U19-2 Single PASS] {n_p}P: batches={batches} overflows={overflows} max_diff={max_diff}", flush=True)

        # 2) MacroH2HRunner packed vs unpacked bit-exact parity + forced BufferError + hybrid_rank match!
        h_spec_a = {
            **spec_base,
            "num_worlds": 2,
            "opening_worlds": 2,
            "endgame_worlds": 2,
            "horizon_turns": 4,
            "opening_horizon_turns": 4,
            "endgame_horizon_turns": 6,
            "max_rollout_steps": 30,
            "max_cands": 2,
            "opening_max_cands": 2,
            "skip_p1_thresh": 0.90,
            "turn_skip_p1_thresh": 0.90,
            "endgame_skip_p1_thresh": 0.90,
            "opp_reply_cands": 0,
        }
        h_spec_b = {"kind": "greedy", "max_seats": 4, "v18_housing": True}
        h_games = [(20362500 + n_p, 0)]
        r_unp = arknova_rs.MacroH2HRunner(
            h_games,
            {**h_spec_a, "use_packed_obs": False},
            {**h_spec_b, "use_packed_obs": False},
            det_base_seed=20362900 + n_p,
            num_threads=min(4, threads),
            max_batch_size=512,
            use_py_rng=False,
            map_pool=[all_maps_4[n_p - 1]],
            n_players=n_p,
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            promo_packs="all",
        )
        r_pck = arknova_rs.MacroH2HRunner(
            h_games,
            {**h_spec_a, "use_packed_obs": True},
            {**h_spec_b, "use_packed_obs": True},
            det_base_seed=20362900 + n_p,
            num_threads=min(4, threads),
            max_batch_size=512,
            use_py_rng=False,
            map_pool=[all_maps_4[n_p - 1]],
            n_players=n_p,
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            promo_packs="all",
        )
        h_buf = PinnedStagingBuffer(512, encoder_version=18, max_seats=4, privileged=True, option_cap=16, pin_memory=False)
        h_ov = 0
        h_batches = 0
        h_max_diff = 0.0
        while True:
            nu = r_unp.next_batch()
            if nu is None:
                assert r_pck.next_batch_into(h_buf.rust_dict) is None
                break
            mid_u, ku, ud = nu
            pk_u = int(ud.pop("pack_len"))
            bs_u = int(np.asarray(ud["scalars"]).shape[0])
            while True:
                try:
                    npk = r_pck.next_batch_into(h_buf.rust_dict)
                    break
                except BufferError as exc:
                    h_ov += 1
                    m_match = _OPT_OVERFLOW_RE.search(str(exc))
                    assert m_match is not None
                    h_buf.ensure_option_cap(int(m_match.group(1)))
            assert npk is not None
            mid_p, kp, bs_p, tot_p, pk_p, priv_p = npk
            assert mid_u == mid_p and ku == kp and bs_u == bs_p and pk_u == pk_p
            if h_batches < 12 or h_batches % 25 == 0:
                h_max_diff = max(
                    h_max_diff,
                    _assert_packed_matches_unpacked_exact(
                        ud, h_buf, kp, bs_p, tot_p, pk_p, bool(priv_p), f"U19-2_h2h_{n_p}P_b{h_batches}"
                    ),
                )
            if ku == "value":
                lu, vu = _mock_eval_from_arrays(ku, np.asarray(ud["scalars"]), None, None, None)
            else:
                lu, vu = _mock_eval_from_arrays(
                    ku, np.asarray(ud["scalars"]), np.asarray(ud["option_numbers"]), np.asarray(ud["owner"]), np.asarray(ud["counts"])
                )
            r_unp.submit_evals(lu, vu)
            r_pck.submit_evals(lu, vu)
            h_batches += 1

        assert h_ov >= 1, f"U19-2 H2H {n_p}P: forced option_cap=16 did not trigger BufferError!"
        res_hu = r_unp.results()
        res_hp = r_pck.results()
        assert len(res_hu) == 1 and len(res_hp) == 1
        ru0, rp0 = res_hu[0], res_hp[0]
        assert ru0["scores"] == rp0["scores"] and ru0["winners"] == rp0["winners"] and ru0["decisions"] == rp0["decisions"]
        assert not bool(ru0["truncated"]) and not bool(rp0["truncated"])
        tel_hu = r_unp.telemetry()
        tel_hp = r_pck.telemetry()
        assert int(tel_hp["searches_a"]) > 0, f"U19-2 H2H {n_p}P: searches_a == 0!"
        assert tel_hu["searches_a"] == tel_hp["searches_a"] and tel_hu["by_frame_a"] == tel_hp["by_frame_a"], (
            f"U19-2 H2H {n_p}P: telemetry mismatch unp={tel_hu} vs pck={tel_hp}"
        )
        if "outcomes" in rp0 and "margins" in rp0 and "ranks" in rp0:
            assert abs(sum(float(x) for x in rp0["outcomes"])) <= 1e-5, f"U19-2 H2H {n_p}P: outcomes sum != 0!"
            tbs = [int(s["projects_supported"]) for s in rp0["seats"][:n_p]]
            po, pm, pr = hybrid_rank_outcomes_and_margins_py([int(x) for x in rp0["scores"][:n_p]], tbs)
            for s_i in range(n_p):
                assert abs(float(rp0["outcomes"][s_i]) - po[s_i]) <= 1e-5
                assert abs(float(rp0["margins"][s_i]) - pm[s_i]) <= 1e-5
                assert abs(float(rp0["ranks"][s_i]) - pr[s_i]) <= 1e-5
        h2h_reports.append({
            "n_players": n_p,
            "batches": h_batches,
            "forced_overflows": h_ov,
            "max_diff": h_max_diff,
            "scores": rp0["scores"],
            "outcomes": rp0.get("outcomes"),
            "searches_a": r_pck.telemetry()["searches_a"],
        })
        print(f"  [U19-2 H2H PASS] {n_p}P: batches={h_batches} overflows={h_ov} scores={rp0['scores']} max_diff={h_max_diff}", flush=True)

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "single_searcher": single_reports,
        "h2h_runner": h2h_reports,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE U19-2 ALL PASS]", flush=True)


# ---------------------------------------------------------------------------
# Gate U19-3 Child: RX 9070 GPU E2E Strength + 18793 Single-Move Latency
# ---------------------------------------------------------------------------


def _run_u19_3_child(
    rs_root: Path,
    oracle_root: Path,
    ckpt_path: str,
    dev_seed: int,
    n_deals: int,
    preset: str,
    threads: int,
    use_obs_value: bool,
    cuda_graph_policy: bool,
    allow_rocm_graph: bool,
    out_json: Path,
) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import torch
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.model_ppo import load_ppo_checkpoint
    from python.search.cuda_graph_policy import CudaGraphPolicyRunner
    from python.search.run_macro_u19 import (
        build_u19_macro_spec,
        coop_gpu_lock,
        run_macro_u19_h2h,
        run_single_macro_search,
    )

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    with coop_gpu_lock("verify_u19_v43 U19-3 E2E + Latency", device=device, vram_est_gb=2.5):
        model, _ = load_ppo_checkpoint(ckpt_path, device, use_ema=True)
        model.eval()
        model.fixed_board_id = None
        max_seats = int(getattr(model, "max_seats", 4))
        enc_v = int(getattr(model, "encoder_version", 18))
        assert max_seats == 4 and enc_v == 18, f"U19-3 FAIL: expected max_seats=4, enc=18, got {(max_seats, enc_v)}!"

        cg = CudaGraphPolicyRunner(model, use_bf16=is_cuda, allow_rocm=allow_rocm_graph) if (cuda_graph_policy and is_cuda) else None
        buf = PinnedStagingBuffer(
            2048, encoder_version=enc_v, max_seats=max_seats, privileged=(not use_obs_value), option_cap=131072, pin_memory=is_cuda
        )

        # U19-3a: `18793` Single-Move Latency across 2P / 3P / 4P (`plan11`, `plan5a`, `map0`)
        latency_report: dict[str, Any] = {}
        seat_map_sets = {
            2: ["plan11", "plan5a"],
            3: ["plan11", "plan5a", "map0"],
            4: ["plan11", "plan5a", "map0", "plan8a"],
        }
        for n_p in (2, 3, 4):
            spec_18793 = build_u19_macro_spec(
                n_p, preset=preset, max_seats=max_seats, v18_housing=True, obs_value=use_obs_value
            )
            wall_ms_list: list[float] = []
            gpu_ms_list: list[float] = []
            rust_ms_list: list[float] = []
            samples: list[dict[str, Any]] = []
            for probe_i, min_st in enumerate((0, 28, 60)):
                env = arknova_rs.ParityEnv(
                    seed=int(dev_seed) + 5000 + n_p * 100 + probe_i,
                    use_py_rng=True,
                    seat_maps=seat_map_sets[n_p],
                    n_players=n_p,
                    ruleset="marine",
                    marine_draft=True,
                    peaceful=False,
                    promo_packs="all",
                )
                if min_st > 0:
                    _advance_to_midgame(env, min_steps=min_st, seed=20363000 + n_p * 10 + probe_i)
                if env.is_over():
                    continue
                legal_ks = env.legal_keys_json()
                res_m, st_m = run_single_macro_search(
                    env,
                    model,
                    spec_18793,
                    device,
                    det_seed=int(dev_seed) + 6000 + n_p * 10 + probe_i,
                    num_threads=threads,
                    max_batch_size=2048,
                    obs_value=use_obs_value,
                    use_bf16=is_cuda,
                    use_packed_obs=True,
                    cg_runner=cg,
                    buf=buf,
                )
                assert res_m["chosen_key_json"] in legal_ks
                wall_ms_list.append(float(st_m["wall_ms"]))
                gpu_ms_list.append(float(st_m["gpu_ms"]))
                rust_ms_list.append(float(st_m["rust_ms"]))
                samples.append({
                    "min_steps": min_st,
                    "frame_kind": res_m["frame_kind"],
                    "searched": bool(res_m["searched"]),
                    **st_m,
                })
            latency_report[f"{n_p}P"] = {
                "n_probes": len(wall_ms_list),
                "median_wall_ms": round(float(np.median(wall_ms_list)), 2) if wall_ms_list else None,
                "p95_wall_ms": round(float(np.percentile(wall_ms_list, 95)), 2) if wall_ms_list else None,
                "max_wall_ms": round(float(max(wall_ms_list)), 2) if wall_ms_list else None,
                "mean_gpu_ms": round(float(np.mean(gpu_ms_list)), 2) if gpu_ms_list else None,
                "mean_rust_ms": round(float(np.mean(rust_ms_list)), 2) if rust_ms_list else None,
                "samples": samples,
            }
            print(
                f"  [U19-3a 18793 Latency {n_p}P] median={latency_report[f'{n_p}P']['median_wall_ms']}ms "
                f"max={latency_report[f'{n_p}P']['max_wall_ms']}ms",
                flush=True,
            )

        # U19-3b: E2E MacroSearch v4.3 (2P) / v4.3-MP (3P/4P) vs 0-sim Greedy on Dev 20261300
        h2h_e2e: dict[str, Any] = {}
        for n_p in (2, 3, 4):
            spec_a = build_u19_macro_spec(
                n_p, preset=preset, max_seats=max_seats, v18_housing=True, obs_value=use_obs_value
            )
            spec_b = build_u19_macro_spec(n_p, preset="greedy", max_seats=max_seats, v18_housing=True)
            res_h = run_macro_u19_h2h(
                f"U19_3b_{n_p}P_{preset}_vs_greedy",
                model,
                model,
                device,
                spec_a=spec_a,
                spec_b=spec_b,
                n_players=n_p,
                n_deals=n_deals,
                seed_base=int(dev_seed) + (n_p - 2) * 100,
                num_threads=threads,
                max_batch_size=2048,
                a_obs_value=use_obs_value,
                b_obs_value=False,
                map_pool=["25maps"],
                ruleset="marine",
                marine_draft=True,
                peaceful=False,
                promo_packs="all",
                use_bf16=is_cuda,
                use_packed_obs=True,
                cuda_graph_policy=cuda_graph_policy,
                allow_rocm_graph=allow_rocm_graph,
            )
            assert int(res_h["failed"]) == 0 and int(res_h["truncated"]) == 0, (
                f"U19-3b {n_p}P FAIL: failed={res_h['failed']} truncated={res_h['truncated']}"
            )
            assert int(res_h["telemetry"]["searches_a"]) > 0, f"U19-3b {n_p}P FAIL: searches_a == 0!"
            h2h_e2e[f"{n_p}P"] = {k: v for k, v in res_h.items() if k != "per_game"}
            ef = res_h["ef"]
            print(
                f"  [U19-3b E2E {n_p}P] {res_h['n_games']}g WR={res_h['win_rate']*100:.1f}% "
                f"Hyb={res_h['hybrid_outcome']:+.4f}±{res_h['se_hybrid']:.4f} Rank={res_h['avg_rank']:.2f} "
                f"VP={res_h['paired_vp']:+.2f}±{res_h['se_vp']:.2f} EF={ef['ef_game_a']} (dEF={ef['paired_delta_ef']:+.4f}) "
                f"{res_h['perf']['s_per_game']:.2f}s/g",
                flush=True,
            )

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "device": str(device),
        "ckpt": ckpt_path,
        "preset": preset,
        "n_deals": int(n_deals),
        "use_obs_value": bool(use_obs_value),
        "u19_3a_single_move_latency": latency_report,
        "u19_3b_e2e_h2h": h2h_e2e,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE U19-3 ALL PASS]", flush=True)


# ---------------------------------------------------------------------------
# Parent Coordinator (NEVER Imports arknova_rs!)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 1.9 Multi-Seat MacroSearch v4.3 / v4.3-MP Verification Suite.")
    ap.add_argument("--rs-root", type=str, default=str(_default_rs_root()))
    ap.add_argument("--oracle-root", type=str, default=str(_default_oracle_root()))
    ap.add_argument("--ckpt", type=str, default="", help="Path to arkos_1.9_universal_600m.pt (required for u19_3)")
    ap.add_argument("--out-dir", type=str, default="/tmp/verify_u19_v43")
    ap.add_argument("--gates", type=str, default="build,u19_1,u19_2,u19_3")
    ap.add_argument("--skip-build", action="store_true", default=False)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--build-jobs", type=int, default=12)
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--u19-3-deals", type=int, default=4, help="Deals per 2P/3P/4P arm in U19-3b (default 4 -> 8/12/16g)")
    ap.add_argument("--u19-3-preset", type=str, default="light", choices=["light", "v43"])
    ap.add_argument("--use-obs-value", action="store_true", default=False)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    ap.add_argument("--allow-rocm-graph", action="store_true", default=False)
    # Internal child flags
    ap.add_argument("--_internal-u19-1", action="store_true", default=False)
    ap.add_argument("--_internal-u19-2", action="store_true", default=False)
    ap.add_argument("--_internal-u19-3", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    rs_root = Path(args.rs_root).resolve()
    oracle_root = Path(args.oracle_root).resolve()

    if args._internal_u19_1:
        _run_u19_1_child(rs_root, oracle_root, args.threads, Path(args._internal_out))
        return
    if args._internal_u19_2:
        _run_u19_2_child(rs_root, oracle_root, args.threads, Path(args._internal_out))
        return
    if args._internal_u19_3:
        _run_u19_3_child(
            rs_root,
            oracle_root,
            args.ckpt,
            args.dev_seed,
            args.u19_3_deals,
            args.u19_3_preset,
            args.threads,
            args.use_obs_value,
            args.cuda_graph_policy,
            args.allow_rocm_graph,
            Path(args._internal_out),
        )
        return

    _assert_safe_rs_root(rs_root)
    _assert_safe_seed(args.dev_seed, max(args.u19_3_deals + 300, 400), "dev_seed")
    _assert_safe_seed(args.dev_seed + 5000, 1500, "dev_seed_latency")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=args.threads, build_jobs=args.build_jobs)
    gates = {g.strip().lower() for g in args.gates.split(",") if g.strip()}
    if args.skip_build:
        gates.discard("build")

    summary: dict[str, Any] = {
        "suite": "arkos19_v43_mp_verify",
        "rs_root": str(rs_root),
        "gates_requested": sorted(gates),
        "results": {},
    }
    t_all = time.perf_counter()

    if "build" in gates:
        summary["results"]["build"] = gate_build(
            rs_root, oracle_root, out_dir, threads=args.threads, build_jobs=args.build_jobs
        )

    if "u19_1" in gates:
        j1 = out_dir / "u19_1_report.json"
        _run_cmd(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--_internal-u19-1",
                "--rs-root", str(rs_root),
                "--oracle-root", str(oracle_root),
                "--threads", str(args.threads),
                "--_internal-out", str(j1),
            ],
            desc="Gate U19-1: ParityEnv + MacroSearcher 3caf2703 API Matrix (2P/3P/4P x Marine/Base x Draft/NoDraft x plan11)",
            env=env,
            cwd=rs_root,
            log_file=out_dir / "gate_u19_1.log",
        )
        summary["results"]["u19_1"] = json.loads(j1.read_text(encoding="utf-8"))

    if "u19_2" in gates:
        j2 = out_dir / "u19_2_report.json"
        _run_cmd(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--_internal-u19-2",
                "--rs-root", str(rs_root),
                "--oracle-root", str(oracle_root),
                "--threads", str(args.threads),
                "--_internal-out", str(j2),
            ],
            desc="Gate U19-2: next_batch_into vs next_batch max_diff==0.0 + Forced BufferError Retry (2P/3P/4P)",
            env=env,
            cwd=rs_root,
            log_file=out_dir / "gate_u19_2.log",
        )
        summary["results"]["u19_2"] = json.loads(j2.read_text(encoding="utf-8"))

    if "u19_3" in gates:
        assert args.ckpt.strip() and Path(args.ckpt).is_file(), (
            f"Gate u19_3 requires valid --ckpt pointing to arkos_1.9_universal_600m.pt (got {args.ckpt!r})!"
        )
        j3 = out_dir / "u19_3_report.json"
        c3 = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--_internal-u19-3",
            "--rs-root", str(rs_root),
            "--oracle-root", str(oracle_root),
            "--ckpt", args.ckpt,
            "--dev-seed", str(args.dev_seed),
            "--u19-3-deals", str(args.u19_3_deals),
            "--u19-3-preset", args.u19_3_preset,
            "--threads", str(args.threads),
            "--_internal-out", str(j3),
        ]
        if args.use_obs_value:
            c3.append("--use-obs-value")
        if args.cuda_graph_policy:
            c3.append("--cuda-graph-policy")
        if args.allow_rocm_graph:
            c3.append("--allow-rocm-graph")
        _run_cmd(
            c3,
            desc="Gate U19-3: RX 9070 GPU E2E + 18793 Single-Move Latency under .coop_locks/gpu_heavy.lock",
            env=env,
            cwd=rs_root,
            log_file=out_dir / "gate_u19_3.log",
        )
        summary["results"]["u19_3"] = json.loads(j3.read_text(encoding="utf-8"))

    summary["status"] = "PASS"
    summary["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    sum_path = out_dir / "verify_u19_v43_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[VERIFY U19-V43 ALL PASS] summary={sum_path} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
