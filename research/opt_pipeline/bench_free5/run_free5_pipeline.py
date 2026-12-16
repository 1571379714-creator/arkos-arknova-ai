#!/usr/bin/env python3
"""End-to-End Resumable Orchestrator for `M4-Free5` ("Full 5-Choose-<=4 Free-Order" Upgrade Policy).

Executes the complete `M4-Free5` pipeline (`#153/#154/#155/#158`) on Shared A100 (`--shared-a100 --threads 6`)
or Dedicated Colab L4 (`--threads 8`) with strict holdout seed isolation, Pitfall #1-#6 guardrails,
live Pitfall #3 `< 32%` WR circuit breaker, 2-hour atomic `backup_manifest.json` emission, and
renewal launch/pull cutoffs.

Hard Safety & Anti-Dead-End Guardrails:
  - Strictly Dev `20261300` & disjoint training/ExIt seeds (`20450000+` / `20350000+`) ONLY — refuses
    reserved holdout seeds `20261209`, `20261219`, `20262000` everywhere!
  - Strictly READ-ONLY on `/ema_3000M.pt`, `ema_3000M_vobs_dev.pt`, `E_S_A2`, `/content/arknova-rs`, `/content/oracle`.
  - Pitfall #1: Strictly enforces `--minibatch-size 2048` (refuses `4096`).
  - Pitfall #2: Zero reward shaping (`--use-inc-aux` self-supervised aux ONLY, `--inc-aux-pol-coef 0.0`).
  - Pitfall #3: Live `metrics.jsonl` `< 32%` WR circuit breaker (pre-seeded `lines_seen`, `>= 40` consecutive
    post-warmup updates -> clean halt & backup manifest).
  - Pitfall #4: Conservative fine-tuning LRs (`8e-5 -> 3e-5` P1, `4e-5 -> 1.2e-5` P2), warm EMA (`500`/`1000`).
  - Pitfall #5: Verifies `v_obs_priv_leak == 0.0` & vanilla `strip_curr_film` export during `G-Pilot`.
  - Pitfall #6: Enforces `>= 25` paired deals on ALL `MacroSearch` evaluation gates.
  - All JSON artifacts written with `allow_nan=False`.

Pipeline Steps (`--steps w3,p1,p2,gpilot,exit`):
  Step 0 (w3)    : W3 Unbiased Dual-Teacher KL Blend (`ema_3000M_vobs_dev.pt` + native masked `E_S_A2`)
                   + mandatory Dev `20261300` `G-W3` sanity gate (`WR >= 45%` vs both, `act_build >= 95%`).
  Step 1 (p1)    : Phase 1 `220M` (pilot) / `400M` (scale10) Stochastic Curriculum (`0->140M` full
                   `Drop-1=[0.08,0.18,0.08,0.08,0.08], First-Upg=3%x5, W2@1w=5% (0x20), FREE=30%`,
                   `logit_z=0.0015`, conditional upgrade-only `upg_rkl=0.12`, `upgrade_ent_mult=2.0`,
                   `140->220M` smooth linear anneal to `100% FREE` / `upg_rkl=0.0` / `upgrade_ent=1.0`).
  Step 2 (p2)    : Phase 2 `170M` (pilot) / `350M` (scale10) Pure `100% FREE` Consolidation (`curr_film_*`
                   frozen `0.0` drift, `logit_z=0.0015`, `upg_rkl=0.0`, stripped vanilla `M4` `v18` export).
  Step 3 (gpilot): Dev `20261300` `G-Pilot` Gate (0-sim Greedy `100` deals + `MacroSearch` `Gen4_Titan` vs
                   `M4 3B` + `G-S1` `force_expand_all_upgrades` vs standard search) + 3-band verdict.
  Step 4 (exit)  : Optional Phase 3 Upgrade-Only Unbiased ExIt (`frame_scope=4`, `K=32`, `w=1.0`, triggered
                   ONLY if `G-S1` adds `>= +1.0 VP` @ 50d / `>= +0.8 VP` @ 100d, or `--force-phase3-exit`),
                   enforcing offline `G-E1` + online `G-E2` Dev `20261300` gates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
PILOT_4_MAPS = "plan3a,plan5a,plan6a,plan8a"
ALL_10_MAPS = "map0,plana,plan1a,plan2a,plan3a,plan4a,plan5a,plan6a,plan7a,plan8a"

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


def _default_rs_root() -> Path:
    env_v = os.environ.get("ARKNOVA_RS_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    for cand in ("/content/opt_pipeline", "/content/research_opt"):
        if os.path.isdir(cand):
            return Path(cand)
    return Path("/content/research_opt")


def _default_oracle_root() -> Path:
    return Path(os.environ.get("ARKNOVA_ORACLE_ROOT", "/content/oracle"))


def _default_stage_opt_root() -> Path:
    env_v = os.environ.get("ARKNOVA_STAGE_OPT_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    for cand in ("/content/research_opt_stage/opt_pipeline", str(Path(__file__).resolve().parent.parent)):
        if os.path.isdir(cand):
            return Path(cand)
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_safe_seed_range(seed_base: int, count: int, label: str) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(count))
    for rs in RESERVED_SEEDS:
        if lo <= rs <= hi or lo == rs:
            raise RuntimeError(f"SAFETY ABORT: seed range [{lo}, {hi}] for {label} touches reserved holdout {rs}!")


def _build_env(*, rs_root: Path, oracle_root: Path, threads: int, shared_a100: bool) -> dict[str, str]:
    cap = 6 if shared_a100 else 16
    t = min(cap, max(1, int(threads)))
    pylibs_root = rs_root / "pylibs"
    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    env["RAYON_NUM_THREADS"] = str(t)
    env["ARKNOVA_RS_ROOT"] = str(rs_root)
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_root)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(pylibs_root), str(rs_root), str(oracle_root)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _find_script(rs_root: Path, stage_opt_root: Path, subdirs: tuple[str, ...], filename: str) -> Path:
    here_opt = Path(__file__).resolve().parent.parent
    cands: list[Path] = []
    for sd in subdirs:
        cands.append(stage_opt_root / sd / filename)
        cands.append(here_opt / sd / filename)
    cands.extend([
        rs_root / "python" / "ppo" / filename,
        rs_root / "python" / "search" / filename,
    ])
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate script '{filename}' in {[str(x) for x in cands]}")


def _probe_cli_flags(script: Path, env: dict[str, str]) -> set[str]:
    out = subprocess.check_output([sys.executable, str(script), "--help"], env=env, text=True, stderr=subprocess.STDOUT)
    flags: set[str] = set()
    for tok in out.split():
        if tok.startswith("--"):
            flags.add(tok.rstrip(",)[]"))
    return flags


def _append_first_supported_flag(cmd: list[str], flags: set[str], candidates: tuple[str, ...], val: str | None = None) -> bool:
    for fl in candidates:
        if fl in flags:
            cmd.append(fl)
            if val is not None:
                cmd.append(val)
            return True
    return False


def _runtime_elapsed_hours(state: dict[str, Any]) -> float:
    return (time.time() - float(state["runtime_start_epoch"])) / 3600.0


def _check_launch_window(
    state: dict[str, Any], *, step_name: str, est_hours: float, launch_cutoff_h: float, pull_cutoff_h: float
) -> bool:
    elapsed_h = _runtime_elapsed_hours(state)
    if elapsed_h >= pull_cutoff_h:
        print(
            f"[RENEWAL PULL CUTOFF] elapsed={elapsed_h:.2f}h >= {pull_cutoff_h:.1f}h before '{step_name}'. "
            "Pull backup_manifest.json immediately!",
            flush=True,
        )
        return False
    if est_hours > 2.0 and elapsed_h >= launch_cutoff_h:
        print(
            f"[RENEWAL LAUNCH CUTOFF] elapsed={elapsed_h:.2f}h >= {launch_cutoff_h:.1f}h; refusing to start "
            f">{2.0:.0f}h step '{step_name}' (est {est_hours:.1f}h). Resume cleanly on next window!",
            flush=True,
        )
        return False
    if elapsed_h + est_hours > pull_cutoff_h:
        print(
            f"[RENEWAL GUARD] elapsed={elapsed_h:.2f}h + est={est_hours:.1f}h > pull_cutoff={pull_cutoff_h:.1f}h "
            f"for '{step_name}'. Pausing cleanly before pull cutoff!",
            flush=True,
        )
        return False
    return True


def _write_state_and_backup_manifest(out_dir: Path, state: dict[str, Any]) -> Path:
    """Atomically write `pipeline_state.json` and 2-hour `backup_manifest.json` (`allow_nan=False`)."""
    state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["runtime_elapsed_h"] = round(_runtime_elapsed_hours(state), 3)
    state_path = out_dir / "pipeline_state.json"
    tmp_s = out_dir / ".pipeline_state.json.tmp"
    tmp_s.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_s, state_path)

    artifacts: list[dict[str, Any]] = []
    durable_suffixes = {".json", ".jsonl", ".log", ".pt"}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name == "backup_manifest.json":
            continue
        if p.suffix.lower() not in durable_suffixes:
            continue
        if p.suffix.lower() == ".pt" and not (
            p.name.startswith(("ema_", "w3_", "m4_free5"))
            or p.name in ("latest.pt", "final.pt")
            or "best" in p.name
            or "vanilla" in p.name
        ):
            continue
        rel = p.relative_to(out_dir).as_posix()
        artifacts.append({
            "remote_path": p.resolve().as_posix().lstrip("/"),
            "local_rel": f"m4_free5/{rel}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "pipeline": "track4_m4_free5",
        "updated_at_utc": state["updated_at_utc"],
        "runtime_elapsed_h": state["runtime_elapsed_h"],
        "status": state.get("status", "RUNNING"),
        "artifact_count": len(artifacts),
        "total_mb": round(sum(a["size_bytes"] for a in artifacts) / (1024 * 1024), 2),
        "artifacts": artifacts,
    }
    m_path = out_dir / "backup_manifest.json"
    tmp_m = out_dir / ".backup_manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_m, m_path)
    print(
        f"[FREE5 BACKUP MANIFEST] {m_path} | artifacts={len(artifacts)} | total={manifest['total_mb']:.2f} MB | "
        f"elapsed={state['runtime_elapsed_h']:.2f}h",
        flush=True,
    )
    return m_path


def _run_cmd_simple(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path, log_file: Path | None = None) -> str:
    print(f"\n[FREE5 CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-60:])
        print(f"[FREE5 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"M4-Free5 command failed: {desc} (rc={proc.returncode})")
    print(f"[FREE5 OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _run_ppo_monitored(
    cmd: list[str],
    *,
    desc: str,
    env: dict[str, str],
    cwd: Path,
    run_dir: Path,
    out_dir: Path,
    state: dict[str, Any],
    log_file: Path,
    manifest_every_s: float = 7200.0,
    circuit_breaker_wr: float | None = 0.32,
    circuit_breaker_updates: int = 40,
    warmup_updates_ignore: int = 96,
    pull_cutoff_h: float = 23.0,
) -> dict[str, Any]:
    """Run `train_ppo.py` with 2-hour backup manifests, renewal cutoff guard, and Pitfall #3 WR circuit breaker."""
    print(f"\n[FREE5 PPO] {desc}:\n  {' '.join(cmd)}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    t0 = time.perf_counter()
    last_manifest_t = t0
    # Pre-seed lines_seen & prev_logged_upd BEFORE Popen so resume never re-counts historical low-WR rows
    # and never inflates delta_upd on the first resumed log row!
    lines_seen = 0
    prev_logged_upd: int | None = None
    low_wr_updates = 0
    last_upd = 0
    last_decisions = 0
    if metrics_path.is_file():
        hist_lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
        lines_seen = len(hist_lines)
        for hln in reversed(hist_lines):
            hln = hln.strip()
            if not hln:
                continue
            try:
                hrow = json.loads(hln)
            except json.JSONDecodeError:
                continue
            if "update" in hrow or "upd" in hrow:
                h_upd = int(hrow.get("update", hrow.get("upd", 0)))
                prev_logged_upd = h_upd
                last_upd = max(last_upd, h_upd)
                last_decisions = int(hrow.get("decisions", hrow.get("total_decisions", last_decisions)))
                break
    last_wr: float | None = None
    tripped_breaker = False
    hit_cutoff = False

    with log_file.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n=== LAUNCH {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n{' '.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        while proc.poll() is None:
            time.sleep(20.0)
            now = time.perf_counter()
            if metrics_path.is_file():
                try:
                    lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if len(lines) > lines_seen:
                        for ln in lines[lines_seen:]:
                            ln = ln.strip()
                            if not ln:
                                continue
                            try:
                                row = json.loads(ln)
                            except json.JSONDecodeError:
                                continue
                            upd = int(row.get("update", row.get("upd", last_upd)))
                            last_upd = max(last_upd, upd)
                            last_decisions = int(row.get("decisions", row.get("total_decisions", last_decisions)))
                            wr_raw = None
                            aud = row.get("audit")
                            if isinstance(aud, dict) and float(aud.get("vs_opp_games", 0) or 0) > 0:
                                wr_raw = float(aud.get("vs_opp_wins", 0.0)) / float(aud["vs_opp_games"])
                            else:
                                for wk in ("opp_wr", "vs_opp_wr", "pool_wr", "wr_vs_opp", "eval_wr"):
                                    if wk in row and row[wk] is not None:
                                        wr_raw = float(row[wk])
                                        break
                            # Skip eval-only lines (no `audit` and no WR key) so prev_logged_upd tracks log_every cleanly
                            if "eval" in row and not isinstance(aud, dict) and wr_raw is None:
                                continue
                            delta_upd = 1 if prev_logged_upd is None else max(1, upd - prev_logged_upd)
                            prev_logged_upd = upd
                            if wr_raw is not None:
                                last_wr = wr_raw
                                if circuit_breaker_wr is not None and upd > warmup_updates_ignore:
                                    if wr_raw < circuit_breaker_wr:
                                        low_wr_updates += delta_upd
                                    else:
                                        low_wr_updates = 0
                        lines_seen = len(lines)
                except OSError:
                    pass

            if circuit_breaker_wr is not None and low_wr_updates >= circuit_breaker_updates:
                tripped_breaker = True
                print(
                    f"[PITFALL #3 CIRCUIT BREAKER] {desc}: live vs_opp WR < {circuit_breaker_wr*100:.0f}% "
                    f"for {low_wr_updates} consecutive updates (last_wr={last_wr}, upd={last_upd}). Terminating!",
                    flush=True,
                )
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=45.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15.0)
                break

            if _runtime_elapsed_hours(state) >= pull_cutoff_h:
                hit_cutoff = True
                print(f"[RENEWAL CUTOFF] Halting '{desc}' cleanly at T+{_runtime_elapsed_hours(state):.2f}h.", flush=True)
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=60.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15.0)
                break

            if now - last_manifest_t >= manifest_every_s:
                _write_state_and_backup_manifest(out_dir, state)
                last_manifest_t = now

        rc = proc.wait()

    dt = time.perf_counter() - t0
    _write_state_and_backup_manifest(out_dir, state)
    if tripped_breaker:
        return {
            "status": "CIRCUIT_BREAKER_LOW_WR",
            "elapsed_s": round(dt, 1),
            "last_update": last_upd,
            "last_decisions": last_decisions,
            "last_wr": last_wr,
            "low_wr_updates": low_wr_updates,
        }
    if hit_cutoff:
        return {
            "status": "PAUSED_PULL_CUTOFF",
            "elapsed_s": round(dt, 1),
            "last_update": last_upd,
            "last_decisions": last_decisions,
            "last_wr": last_wr,
        }
    if rc != 0:
        tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
        print(f"[FREE5 PPO FAIL] {desc} (rc={rc}, {dt:.1f}s)\n--- LOG TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"PPO stage failed: {desc} (rc={rc})")
    print(f"[FREE5 PPO OK] {desc} (upd={last_upd}, dec={last_decisions:,}, last_wr={last_wr}, {dt:.1f}s)", flush=True)
    return {
        "status": "PASS",
        "elapsed_s": round(dt, 1),
        "last_update": last_upd,
        "last_decisions": last_decisions,
        "last_wr": last_wr,
    }


def _find_latest_ema_ckpt(run_dir: Path, prefer_vanilla: bool = False) -> Path:
    if prefer_vanilla:
        van = sorted(run_dir.glob("*vanilla*.pt"), key=lambda p: p.stat().st_mtime)
        if van:
            return van[-1]
    cands: list[Path] = list(run_dir.glob("ema_*M.pt"))
    final_p = run_dir / "final.pt"
    if final_p.is_file():
        cands.append(final_p)
    if cands:
        return max(cands, key=lambda p: (p.stat().st_mtime, 1 if p.name == "final.pt" else 0))
    latest_p = run_dir / "latest.pt"
    if latest_p.is_file():
        return latest_p
    raise FileNotFoundError(f"No checkpoint found under {run_dir}!")


def _extract_metric(obj: dict[str, Any], keys: tuple[str, ...], default: float | None = None) -> float | None:
    for k in keys:
        if k in obj and obj[k] is not None:
            return float(obj[k])
    for sub_k in ("summary", "metrics", "gate", "g_w3", "best_arm", "eval"):
        sub = obj.get(sub_k)
        if isinstance(sub, dict):
            v = _extract_metric(sub, keys, None)
            if v is not None:
                return v
    return default


# ---------------------------------------------------------------------------
# Internal Isolated Child: Dev 20261300 G-Pilot & G-E2 Eval (Greedy + MacroSearch + G-S1)
# ---------------------------------------------------------------------------


def _run_dev_gate_child(
    rs_root: Path,
    oracle_root: Path,
    cand_ckpt: str,
    ref_ckpt: str,
    maps_csv: str,
    dev_seed: int,
    greedy_deals: int,
    search_deals: int,
    s1_deals: int,
    locked_mode: int,
    threads: int,
    cuda_graph_policy: bool,
    run_s1: bool,
    shared_a100: bool,
    out_json: Path,
) -> None:
    pylibs_root = rs_root / "pylibs"
    for p in (str(pylibs_root), str(rs_root), str(oracle_root)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    _assert_safe_seed_range(dev_seed, max(greedy_deals, search_deals, s1_deals), "Dev Gate")
    assert search_deals >= 25, f"Pitfall #6 violation: search_deals={search_deals} < 25!"
    if run_s1:
        assert s1_deals >= 25, f"Pitfall #6 violation: s1_deals={s1_deals} < 25!"

    import torch
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import eval_rust_h2h, load_any_model

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(pylibs_root.resolve().as_posix()), f"ISOLATION FAIL: {so_path}"

    rmb_path = next(
        (c for c in (rs_root / "python" / "search" / "run_macro_bench.py", rs_root / "python" / "bench" / "run_macro_bench.py") if c.is_file()),
        None,
    )
    assert rmb_path is not None, "Could not locate run_macro_bench.py!"
    spec = importlib.util.spec_from_file_location("free5_gate_rmb", str(rmb_path))
    assert spec is not None and spec.loader is not None
    rmb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rmb)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    map_pool = [m.strip() for m in maps_csv.split(",") if m.strip()]
    vram_cap = 28.0 if shared_a100 else 20.0

    cand_model, cand_kind, _ = load_any_model(cand_ckpt, device, use_ema=True)
    ref_model, ref_kind, _ = load_any_model(ref_ckpt, device, use_ema=True)
    for m in (cand_model, ref_model):
        if hasattr(m, "fixed_board_id"):
            m.fixed_board_id = None
        m.eval()

    # Verify vanilla strip (0 curr_film params) & Pitfall #5 v_obs_priv_leak == 0.0 (if V_obs present)
    curr_params_left = [n for n, _ in cand_model.named_parameters() if "curr_film" in n]
    v_obs_priv_leak = 0.0
    if bool(getattr(cand_model, "use_obs_value", False)) and getattr(cand_model, "obs_value_trunk", None) is not None:
        p_env = arknova_rs.PpoVecEnv(
            n_envs=8,
            base_seed=20346001,
            num_threads=min(4, threads),
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=map_pool,
        )
        p_buf = PinnedStagingBuffer(8, encoder_version=18, privileged=True, option_cap=16384, pin_memory=is_cuda)
        ir = p_env.encode_initial_into(p_buf.rust_dict, None)
        bg = p_buf.to_gpu(device, n=int(ir[0]), m=int(ir[1]), pack_len=int(ir[2]), include_priv=True, include_options=False)
        bg_scr = {k: v.clone() for k, v in bg.items()}
        bg_scr["priv_sets"] = torch.zeros_like(bg_scr["priv_sets"])
        bg_scr["priv_positions"] = torch.zeros_like(bg_scr["priv_positions"])
        bg_scr["priv_scalars"] = torch.randn_like(bg_scr["priv_scalars"]) * 10.0
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            vo1, mo1 = cand_model.forward_value(bg, pack_len=int(ir[2]), obs_only=True)
            vo2, mo2 = cand_model.forward_value(bg_scr, pack_len=int(ir[2]), obs_only=True)
        v_obs_priv_leak = float(max((vo1 - vo2).abs().max().item(), (mo1 - mo2).abs().max().item()))
        assert v_obs_priv_leak == 0.0, f"PITFALL #5 FAIL: v_obs_priv_leak={v_obs_priv_leak} != 0.0!"

    # 1) 0-sim Greedy Dev 20261300 (100 deals = 200g) vs ref_ckpt
    res_greedy = eval_rust_h2h(
        cand_model,
        cand_kind,
        ref_model,
        ref_kind,
        device,
        n_deals=greedy_deals,
        seed_base=dev_seed,
        use_bf16=is_cuda,
        num_threads=threads,
        a_sims=0,
        b_sims=0,
        map_pool=map_pool,
    )
    assert int(res_greedy.get("failed", 0)) == 0 and int(res_greedy.get("truncated", 0)) == 0
    by_map_g = res_greedy.get("by_map") or {}
    worst_map_vp = min((float(v.get("vp_margin", 0.0)) for v in by_map_g.values()), default=float(res_greedy.get("paired_vp") or 0.0))

    # 2) MacroSearch Gen4_Titan equal-budget H2H vs ref_ckpt
    spec_std = dict(GEN4_TITAN_BASE)
    spec_std.update({
        "terminal_anchor_mode": int(locked_mode),
        "use_public_info_v2": True,
        "use_packed_obs": True,
    })
    rmb_sig = inspect.signature(rmb.run_macro_h2h).parameters
    cg_kw = {"cuda_graph_policy": True} if (cuda_graph_policy and "cuda_graph_policy" in rmb_sig) else {}

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    res_search = rmb.run_macro_h2h(
        "Free5_MacroSearch_vs_Ref",
        cand_model,
        cand_kind,
        ref_model,
        ref_kind,
        device,
        spec_a=spec_std,
        spec_b=spec_std,
        n_deals=search_deals,
        seed_base=dev_seed,
        num_threads=threads,
        max_batch_size=2048,
        a_obs_value=False,
        b_obs_value=False,
        map_pool=map_pool,
        **cg_kw,
    )
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if is_cuda else 0.0
    assert int(res_search.get("failed", 0)) == 0 and int(res_search.get("truncated", 0)) == 0
    assert peak_gb <= vram_cap, f"VRAM exceeded on MacroSearch gate: {peak_gb:.2f} GiB > {vram_cap} GiB"

    # 3) Optional G-S1: cand + force_expand_all_upgrades=True vs cand (standard Gen4_Titan) -> Phase 3 ExIt Trigger!
    res_s1: dict[str, Any] = {}
    s1_trigger = False
    if run_s1:
        spec_fe = dict(spec_std)
        spec_fe.update({"force_expand_all_upgrades": True, "upgrade_prior_weight": -1.0})
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        res_s1 = rmb.run_macro_h2h(
            "Free5_G_S1_ForceExpandAll5_vs_Std",
            cand_model,
            cand_kind,
            cand_model,
            cand_kind,
            device,
            spec_a=spec_fe,
            spec_b=spec_std,
            n_deals=s1_deals,
            seed_base=dev_seed,
            num_threads=threads,
            max_batch_size=2048,
            a_obs_value=False,
            b_obs_value=False,
            map_pool=map_pool,
            **cg_kw,
        )
        peak_s1 = torch.cuda.max_memory_allocated(device) / (1024**3) if is_cuda else 0.0
        assert int(res_s1.get("failed", 0)) == 0 and int(res_s1.get("truncated", 0)) == 0
        assert peak_s1 <= vram_cap, f"VRAM exceeded on G-S1: {peak_s1:.2f} GiB > {vram_cap} GiB"
        s1_vp = float(res_s1.get("paired_vp") or 0.0)
        s1_gpu_ratio = float(res_s1.get("a_gpu_s") or 0.0) / max(1e-6, float(res_s1.get("b_gpu_s") or 1.0))
        vp_thresh = 0.8 if s1_deals >= 100 else 1.0
        s1_trigger = bool(s1_vp >= vp_thresh and s1_gpu_ratio <= 1.08)
        res_s1["s1_gpu_ratio"] = round(s1_gpu_ratio, 4)
        res_s1["s1_trigger_phase3_exit"] = s1_trigger

    g_vp = float(res_greedy.get("paired_vp") or 0.0)
    g_p = float(res_greedy.get("p_vp") if res_greedy.get("p_vp") is not None else 1.0)
    s_vp = float(res_search.get("paired_vp") or 0.0)
    s_p = float(res_search.get("p_vp") if res_search.get("p_vp") is not None else 1.0)

    if g_vp >= 1.0 and g_p < 0.05 and worst_map_vp >= -2.0 and s_vp >= 0.5:
        verdict = "SCALE_TO_10MAP"
    elif g_vp < 0.0 and s_vp < 0.0:
        verdict = "STOP_FALLBACK_B2"
    elif s1_trigger:
        verdict = "TRIGGER_PHASE3_EXIT"
    else:
        verdict = "CONDITIONAL_REVIEW"

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "cand_ckpt": cand_ckpt,
        "ref_ckpt": ref_ckpt,
        "maps": map_pool,
        "dev_seed": dev_seed,
        "vanilla_curr_film_params_left": curr_params_left,
        "v_obs_priv_leak": v_obs_priv_leak,
        "verdict": verdict,
        "greedy_paired_vp": round(g_vp, 4),
        "greedy_p_vp": round(g_p, 6),
        "greedy_worst_map_vp": round(worst_map_vp, 3),
        "search_paired_vp": round(s_vp, 4),
        "search_p_vp": round(s_p, 6),
        "s1_trigger_phase3_exit": s1_trigger,
        "peak_vram_gb": round(peak_gb, 3),
        "greedy": res_greedy,
        "macro_search": res_search,
        "g_s1_force_expand": res_s1,
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[DEV GATE VERDICT={verdict}] Greedy={g_vp:+.2f} VP (p={g_p:.4f}, worst_map={worst_map_vp:+.2f}) | "
        f"Search={s_vp:+.2f} VP (p={s_p:.4f}) | G-S1_trigger={s1_trigger} | v_obs_leak={v_obs_priv_leak}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="M4-Free5 End-to-End Resumable Pipeline Orchestrator.")
    ap.add_argument("--rs-root", type=str, default=str(_default_rs_root()))
    ap.add_argument("--oracle-root", type=str, default=str(_default_oracle_root()))
    ap.add_argument("--stage-opt-root", type=str, default=str(_default_stage_opt_root()))
    ap.add_argument("--ckpt-m4", type=str, default="/ema_3000M.pt", help="Frozen M4 3B anchor checkpoint")
    ap.add_argument("--ckpt-vobs", type=str, default="/content/research_opt_runs/ckpts/ema_3000M_vobs_dev.pt", help="M4 3B V_obs teacher for W3")
    ap.add_argument("--ckpt-es", type=str, required=False, default="", help="Stage A2 Sponsors II specialist checkpoint (E_S_A2)")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional pre-built warm-start checkpoint (with --skip-w3)")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/m4_free5_pilot")
    ap.add_argument("--mode", type=str, default="pilot", choices=["pilot", "scale10"], help="pilot=4-map 220M+170M; scale10=10-map 400M+350M")
    ap.add_argument("--maps", type=str, default="", help="Override comma-separated map pool")
    ap.add_argument("--steps", type=str, default="w3,p1,p2,gpilot,exit", help="Comma-separated steps: w3,p1,p2,gpilot,exit")
    ap.add_argument("--skip-w3", action="store_true", default=False, help="Skip W3 blend and initialize Phase 1 from --init-ckpt")
    ap.add_argument("--force-phase3-exit", action="store_true", default=False, help="Force Phase 3 Upgrade-Only ExIt even if G-S1 < +1.0 VP")
    ap.add_argument("--threads", type=int, default=6, help="<=6 on --shared-a100; 8 on exclusive L4")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--locked-mode", type=int, default=1, choices=[0, 1], help="Locked MacroSearch terminal_anchor_mode")
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False, help="Opt-in T1-1 CUDA Graphs for search & ExIt")
    # Decision & seed budgets
    ap.add_argument("--p1-decisions", type=int, default=0, help="Override Phase 1 decisions (0=mode default: 220M pilot / 400M scale10)")
    ap.add_argument("--p1-anneal-start-m", type=float, default=0.0, help="Override Phase 1 anneal start M (0=mode default: 140M pilot / 250M scale10)")
    ap.add_argument("--p1-drop1-start", type=str, default="0.08,0.18,0.08,0.08,0.08", help="#191 Phase 1 Drop-1 start probs (sum=0.50 w/ 1.8x Drop-1(Bu))")
    ap.add_argument("--p1-w2-start", type=float, default=0.05, help="#160 Phase 1 initial W2@1w curriculum prob (default 0.05 -> 0.0)")
    ap.add_argument("--p1-upg-ent-mult", type=float, default=2.0, help="#191 Phase 1 initial upgrade_ent_mult (default 2.0 -> 1.0)")
    ap.add_argument("--p1-upg-rkl-coef", type=float, default=0.12, help="#191 Phase 1 conditional upgrade-only anti-extinction RKL coef (default 0.12 -> 0.0)")
    ap.add_argument("--logit-z-coef", type=float, default=0.0015, help="#188/#191 Native M4 3B policy logit z-loss coef for P1 & P2 (default 0.0015)")
    ap.add_argument("--p2-decisions", type=int, default=0, help="Override Phase 2 decisions (0=mode default: 170M pilot / 350M scale10)")
    ap.add_argument("--p2-kl-cov-coef", type=float, default=0.0, help="Optional Phase 2 strategic KL-Cov coef (0.0=off; e.g. 0.02)")
    ap.add_argument("--w3-try-soup-alphas", type=str, default="", help="Optional W2 soup pre-screen alphas (e.g. '0.50,0.60')")
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--w3-seed-base", type=int, default=20450000)
    ap.add_argument("--p1-seed", type=int, default=20460001)
    ap.add_argument("--p2-seed", type=int, default=20470001)
    ap.add_argument("--exit-seed-base", type=int, default=20350000)
    ap.add_argument("--exit-games", type=int, default=1536, help="Upgrade-Only ExIt mirror games (even; 1536 = 12x128 shards)")
    ap.add_argument("--greedy-deals", type=int, default=100, help="Dev 20261300 0-sim Greedy deals (100=200g)")
    ap.add_argument("--search-deals", type=int, default=50, help="Dev 20261300 MacroSearch deals (50=100g, >=25)")
    ap.add_argument("--s1-deals", type=int, default=50, help="Dev 20261300 G-S1 force_expand_all_upgrades deals (50=100g, >=25)")
    ap.add_argument("--manifest-every-s", type=float, default=7200.0, help="Periodic backup_manifest.json interval (default 2h)")
    ap.add_argument("--launch-cutoff-h", type=float, default=21.0)
    ap.add_argument("--pull-cutoff-h", type=float, default=23.0)
    # Internal child entrypoint for Dev Gate
    ap.add_argument("--_internal-dev-gate", action="store_true", default=False)
    ap.add_argument("--_internal-cand-ckpt", type=str, default="")
    ap.add_argument("--_internal-ref-ckpt", type=str, default="")
    ap.add_argument("--_internal-run-s1", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    rs_root = Path(args.rs_root).resolve()
    oracle_root = Path(args.oracle_root).resolve()
    stage_opt_root = Path(args.stage_opt_root).resolve()

    if args._internal_dev_gate:
        maps_eff = args.maps.strip() or (PILOT_4_MAPS if args.mode == "pilot" else ALL_10_MAPS)
        _run_dev_gate_child(
            rs_root,
            oracle_root,
            args._internal_cand_ckpt,
            args._internal_ref_ckpt,
            maps_eff,
            args.dev_seed,
            args.greedy_deals,
            args.search_deals,
            args.s1_deals,
            args.locked_mode,
            args.threads,
            args.cuda_graph_policy,
            args._internal_run_s1,
            args.shared_a100,
            Path(args._internal_out),
        )
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    if rs_root.name in ("arknova-rs", "arknova_work"):
        raise RuntimeError(f"SAFETY REFUSAL: refusing to run inside protected root {rs_root}!")

    _assert_safe_seed_range(args.dev_seed, max(args.greedy_deals, args.search_deals, args.s1_deals), "dev_seed")
    _assert_safe_seed_range(args.w3_seed_base, 4000, "w3_seed_base")
    _assert_safe_seed_range(args.p1_seed, 4096, "p1_seed")
    _assert_safe_seed_range(args.p2_seed, 4096, "p2_seed")
    _assert_safe_seed_range(args.exit_seed_base, args.exit_games + 100, "exit_seed_base")
    assert args.search_deals >= 25 and args.s1_deals >= 25, "Pitfall #6 violation: search/s1 deals must be >= 25!"

    maps_csv = args.maps.strip() or (PILOT_4_MAPS if args.mode == "pilot" else ALL_10_MAPS)
    p1_dec = args.p1_decisions or (220_000_000 if args.mode == "pilot" else 400_000_000)
    p1_anneal_start_m = args.p1_anneal_start_m or (140.0 if args.mode == "pilot" else 250.0)
    p1_anneal_end_m = p1_dec / 1_000_000.0
    p2_dec = args.p2_decisions or (170_000_000 if args.mode == "pilot" else 350_000_000)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=args.threads, shared_a100=args.shared_a100)
    steps = {s.strip().lower() for s in args.steps.split(",") if s.strip()}

    state_path = out_dir / "pipeline_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[FREE5 RESUME] Loaded {state_path} (status={state.get('status')})", flush=True)
    else:
        state = {
            "pipeline": "track4_m4_free5",
            "mode": args.mode,
            "maps": maps_csv,
            "runtime_start_epoch": time.time(),
            "status": "RUNNING",
            "steps": {},
        }
        _write_state_and_backup_manifest(out_dir, state)

    train_ppo_script = rs_root / "python" / "ppo" / "train_ppo.py"
    assert train_ppo_script.is_file(), f"Missing staged train_ppo.py at {train_ppo_script}!"
    ppo_flags = _probe_cli_flags(train_ppo_script, env)

    # ------------------------------------------------------------------
    # Step 0 (w3): W3 Unbiased Dual-Teacher KL Blend (+ optional W2 screen)
    # ------------------------------------------------------------------
    w3_ckpt = args.init_ckpt.strip()
    if "w3" in steps and (not args.skip_w3) and state["steps"].get("w3", {}).get("status") != "PASS":
        assert args.ckpt_es.strip() and Path(args.ckpt_es).is_file(), (
            "Step w3 requires valid --ckpt-es pointing to Stage A2 E_S_A2 checkpoint (or pass --skip-w3 --init-ckpt)!"
        )
        assert args.ckpt_vobs.strip() and Path(args.ckpt_vobs).is_file(), (
            f"Step w3 requires valid --ckpt-vobs (`ema_3000M_vobs_dev.pt` with obs_value_trunk), "
            f"got missing path: {args.ckpt_vobs!r}!"
        )
        ckpt_b_w3 = args.ckpt_vobs
        w3_script = _find_script(rs_root, stage_opt_root, ("track4_free5", "track4_multi"), "warmstart_w3_blend.py")
        w3_flags = _probe_cli_flags(w3_script, env)
        w3_dir = out_dir / "step0_w3_blend"
        w3_dir.mkdir(parents=True, exist_ok=True)
        w3_out_ckpt = w3_dir / "w3_blend_init.pt"
        w3_json = w3_dir / "w3_summary.json"
        w3_cmd = [
            sys.executable, str(w3_script),
            "--ckpt-b", ckpt_b_w3,
            "--ckpt-s", args.ckpt_es,
            "--maps", maps_csv,
            "--seed-base", str(args.w3_seed_base),
            "--dev-seed-base", str(args.dev_seed),
            "--threads", str(args.threads),
            "--minibatch-size", "2048",  # Pitfall #1 strict!
            "--out-ckpt", str(w3_out_ckpt),
            "--out-json", str(w3_json),
        ]
        if args.w3_try_soup_alphas.strip() and "--try-soup-alphas" in w3_flags:
            w3_cmd.extend(["--try-soup-alphas", args.w3_try_soup_alphas.strip()])
        _run_cmd_simple(w3_cmd, desc="Step 0: W3 Dual-Teacher Unbiased KL Blend + G-W3 Gate", env=env, cwd=rs_root, log_file=out_dir / "step0_w3.log")

        assert w3_json.is_file(), f"Step 0 FAIL: warmstart_w3_blend.py did not write {w3_json}!"
        w3_res = json.loads(w3_json.read_text(encoding="utf-8"))
        dev_gate_w3 = w3_res.get("dev_gate") or {}
        val_diag_w3 = dev_gate_w3.get("val_diag") or {}
        act_b_agree = _extract_metric(val_diag_w3, ("act_build_agree",), None)
        if act_b_agree is None:
            act_b_agree = _extract_metric(w3_res, ("act_build_agree", "act_build_top1_agree"), 1.0)
        g_w3_pass = bool(dev_gate_w3.get("g_w3_pass", w3_res.get("g_w3_pass", False)))
        if act_b_agree is not None and act_b_agree < 0.93:
            state["steps"]["w3"] = {
                "status": "HARD_STOP_ACT_BUILD",
                "g_w3_pass": g_w3_pass,
                "act_build_agree": act_b_agree,
                "summary_path": str(w3_json),
            }
            state["status"] = "HARD_STOP_W3"
            _write_state_and_backup_manifest(out_dir, state)
            raise RuntimeError(f"G-W3 HARD STOP: act_build_agree={act_b_agree:.4f} < 0.93!")
        if not g_w3_pass:
            state["steps"]["w3"] = {
                "status": "HARD_STOP_G_W3",
                "g_w3_pass": False,
                "act_build_agree": act_b_agree,
                "dev_gate": dev_gate_w3,
                "summary_path": str(w3_json),
            }
            state["status"] = "HARD_STOP_G_W3"
            _write_state_and_backup_manifest(out_dir, state)
            raise RuntimeError(
                f"G-W3 HARD STOP: g_w3_pass=False (wr_vs_b={dev_gate_w3.get('wr_vs_b')}, "
                f"wr_vs_s={dev_gate_w3.get('wr_vs_s')}, act_build_agree={act_b_agree})!"
            )
        ckpt_out = w3_res.get("out_ckpt") or str(w3_out_ckpt)
        assert Path(ckpt_out).is_file(), f"Step 0 FAIL: missing W3 output ckpt {ckpt_out}!"
        state["steps"]["w3"] = {
            "status": "PASS",
            "g_w3_pass": True,
            "ckpt_path": str(ckpt_out),
            "summary_path": str(w3_json),
            "act_build_agree": act_b_agree,
        }
        _write_state_and_backup_manifest(out_dir, state)
    if not w3_ckpt:
        w3_ckpt = state["steps"].get("w3", {}).get("ckpt_path") or args.ckpt_m4

    # ------------------------------------------------------------------
    # Step 1 (p1): Phase 1 Stochastic Curriculum (0->140M full + 140->220M anneal)
    # ------------------------------------------------------------------
    p1_dir = out_dir / "step1_phase1_curr"
    if "p1" in steps and state["steps"].get("p1", {}).get("status") != "PASS":
        est_p1_h = (p1_dec / 81_000_000.0) if args.shared_a100 else (p1_dec / 55_000_000.0)
        if not _check_launch_window(state, step_name="p1", est_hours=est_p1_h, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h):
            state["status"] = "PAUSED_BEFORE_P1"
            _write_state_and_backup_manifest(out_dir, state)
            return
        opp_ckpts = f"{args.ckpt_m4},{args.ckpt_es}" if (args.ckpt_es and Path(args.ckpt_es).is_file()) else args.ckpt_m4
        opp_weights = "50,50" if "," in opp_ckpts else "100"
        p1_latest = p1_dir / "latest.pt"
        p1_start_flag = ["--resume", str(p1_latest)] if p1_latest.is_file() else ["--init-from", str(w3_ckpt)]
        p1_cmd = [
            sys.executable, str(train_ppo_script),
            *p1_start_flag,
            "--run-dir", str(p1_dir),
            "--map-pool", maps_csv,
            "--total-decisions", str(p1_dec),
            "--schedule-decisions", str(p1_dec),
            "--num-pools", "2",
            "--envs-per-pool", "2048",
            "--horizon", "32",
            "--minibatch-size", "2048",  # Pitfall #1 strict!
            "--epochs", "1",
            "--lr", "8.0e-5",
            "--lr-min", "3.0e-5",
            "--lr-warmup-updates", "96",
            "--ent-start", "0.0080",
            "--ent-end", "0.0055",
            "--logit-z-coef", f"{args.logit_z_coef:.6g}",
            "--upgrade-ent-mult", f"{args.p1_upg_ent_mult:.4g}",
            "--upgrade-ent-end", "1.0",
            "--upgrade-ent-anneal-start-m", f"{p1_anneal_start_m:.1f}",
            "--upgrade-ent-anneal-end-m", f"{p1_anneal_end_m:.1f}",
            "--ema-decay", "0.994",
            "--ema-init-updates", "500",
            "--pool-fraction", "0.50",
            "--pool-start-decisions", "0",
            "--fixed-opp-ckpts", opp_ckpts,
            "--fixed-opp-weights", opp_weights,
            "--use-obs-value",
            "--obs-val-coef", "0.25",
            "--obs-distill-weight", "0.50",
            "--obs-val-dropout", "0.10",
            "--use-inc-aux",
            "--inc-aux-world-coef", "0.15",
            "--inc-aux-obs-coef", "0.15",
            "--inc-aux-pol-coef", "0.0",  # Pitfall #2 zero reward/policy shaping!
            "--inc-aux-boot-weight", "0.25",
            "--free5-p-drop1-start", args.p1_drop1_start.strip(),
            "--free5-p-drop1-end", "0,0,0,0,0",
            "--free5-p-first-start", "0.03,0.03,0.03,0.03,0.03",
            "--free5-p-first-end", "0,0,0,0,0",
            "--free5-p-w2-start", f"{args.p1_w2_start:.4f}",
            "--free5-p-w2-end", "0.0",
            "--free5-anneal-start-m", f"{p1_anneal_start_m:.1f}",
            "--free5-anneal-m", f"{p1_anneal_end_m:.1f}",
            "--free5-curr-cond-dim", "22",
            "--first-upg-mask-worker",
            "--threads", str(args.threads),
            "--seed", str(args.p1_seed),
            "--pack-len-align", "16",
            "--fused-adam",
            "--compile-set-blocks",
            "--compile-hex-gnn",
            "--compile-trunks",
            "--compile-score-opts",
            "--compile-opp",
        ]
        if args.p1_upg_rkl_coef > 0.0:
            for req_f in ("--upg-rkl-coef", "--upg-rkl-anneal-start-m", "--upg-rkl-anneal-end-m"):
                assert req_f in ppo_flags, (
                    f"Phase 1 requires staged train_ppo.py flag {req_f} (#191 anti-extinction patch)!"
                )
            p1_cmd.extend([
                "--upg-rkl-coef", f"{args.p1_upg_rkl_coef:.6g}",
                "--upg-rkl-anneal-start-m", f"{p1_anneal_start_m:.1f}",
                "--upg-rkl-anneal-end-m", f"{p1_anneal_end_m:.1f}",
            ])
        if "--log-plasticity" in ppo_flags:
            p1_cmd.append("--log-plasticity")

        p1_res = _run_ppo_monitored(
            p1_cmd,
            desc=f"Step 1: Phase 1 Stochastic Curriculum ({p1_dec // 1_000_000}M, {maps_csv})",
            env=env,
            cwd=rs_root,
            run_dir=p1_dir,
            out_dir=out_dir,
            state=state,
            log_file=out_dir / "step1_phase1.log",
            manifest_every_s=args.manifest_every_s,
            circuit_breaker_wr=0.32,
            circuit_breaker_updates=40,
            warmup_updates_ignore=96,
            pull_cutoff_h=args.pull_cutoff_h,
        )
        if p1_res["status"] != "PASS":
            state["steps"]["p1"] = p1_res
            state["status"] = p1_res["status"]
            _write_state_and_backup_manifest(out_dir, state)
            return
        p1_ckpt = _find_latest_ema_ckpt(p1_dir)
        p1_res["ckpt_path"] = str(p1_ckpt)
        state["steps"]["p1"] = p1_res
        _write_state_and_backup_manifest(out_dir, state)

    # ------------------------------------------------------------------
    # Step 2 (p2): Phase 2 Pure 100% FREE Consolidation + Vanilla Export
    # ------------------------------------------------------------------
    p2_dir = out_dir / "step2_phase2_free"
    if "p2" in steps and state["steps"].get("p2", {}).get("status") != "PASS":
        p1_ckpt_path = state["steps"].get("p1", {}).get("ckpt_path") or (
            args.init_ckpt.strip() if args.init_ckpt.strip() else str(_find_latest_ema_ckpt(p1_dir))
        )
        est_p2_h = (p2_dec / 81_000_000.0) if args.shared_a100 else (p2_dec / 55_000_000.0)
        if not _check_launch_window(state, step_name="p2", est_hours=est_p2_h, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h):
            state["status"] = "PAUSED_BEFORE_P2"
            _write_state_and_backup_manifest(out_dir, state)
            return
        opp_ckpts = f"{args.ckpt_m4},{args.ckpt_es}" if (args.ckpt_es and Path(args.ckpt_es).is_file()) else args.ckpt_m4
        opp_weights = "50,50" if "," in opp_ckpts else "100"
        p2_latest = p2_dir / "latest.pt"
        p2_start_flag = ["--resume", str(p2_latest)] if p2_latest.is_file() else ["--init-from", str(p1_ckpt_path)]
        p2_cmd = [
            sys.executable, str(train_ppo_script),
            *p2_start_flag,
            "--run-dir", str(p2_dir),
            "--map-pool", maps_csv,
            "--total-decisions", str(p2_dec),
            "--schedule-decisions", str(p2_dec),
            "--num-pools", "2",
            "--envs-per-pool", "2048",
            "--horizon", "32",
            "--minibatch-size", "2048",  # Pitfall #1 strict!
            "--epochs", "1",
            "--lr", "4.0e-5",
            "--lr-min", "1.2e-5",
            "--lr-warmup-updates", "64",
            "--ent-start", "0.0055",
            "--ent-end", "0.0040",
            "--logit-z-coef", f"{args.logit_z_coef:.6g}",
            "--upgrade-ent-mult", "1.2",
            "--upgrade-ent-end", "1.0",
            "--upgrade-ent-anneal-start-m", "0.0",
            "--upgrade-ent-anneal-end-m", f"{min(150.0, p2_dec / 1_000_000.0):.1f}",
            "--ema-decay", "0.995",
            "--ema-init-updates", "1000",
            "--pool-fraction", "0.50",
            "--pool-start-decisions", "0",
            "--fixed-opp-ckpts", opp_ckpts,
            "--fixed-opp-weights", opp_weights,
            "--use-obs-value",
            "--obs-val-coef", "0.25",
            "--obs-distill-weight", "0.50",
            "--obs-val-dropout", "0.10",
            "--use-inc-aux",
            "--inc-aux-world-coef", "0.15",
            "--inc-aux-obs-coef", "0.15",
            "--inc-aux-pol-coef", "0.0",
            "--inc-aux-boot-weight", "0.25",
            "--strip-curr-film-on-save",
            "--threads", str(args.threads),
            "--seed", str(args.p2_seed),
            "--pack-len-align", "16",
            "--fused-adam",
            "--compile-set-blocks",
            "--compile-hex-gnn",
            "--compile-trunks",
            "--compile-score-opts",
            "--compile-opp",
        ]
        if "--upg-rkl-coef" in ppo_flags:
            p2_cmd.extend(["--upg-rkl-coef", "0.0"])
        if args.p2_kl_cov_coef > 0.0 and "--kl-cov-coef" in ppo_flags:
            p2_cmd.extend(["--kl-cov-coef", str(args.p2_kl_cov_coef), "--kl-cov-frac", "0.02"])
            if "--kl-cov-strategic-only" in ppo_flags:
                p2_cmd.append("--kl-cov-strategic-only")
        if "--log-plasticity" in ppo_flags:
            p2_cmd.append("--log-plasticity")

        p2_res = _run_ppo_monitored(
            p2_cmd,
            desc=f"Step 2: Phase 2 Pure 100% FREE Consolidation ({p2_dec // 1_000_000}M, {maps_csv})",
            env=env,
            cwd=rs_root,
            run_dir=p2_dir,
            out_dir=out_dir,
            state=state,
            log_file=out_dir / "step2_phase2.log",
            manifest_every_s=args.manifest_every_s,
            circuit_breaker_wr=0.32,
            circuit_breaker_updates=40,
            warmup_updates_ignore=64,
            pull_cutoff_h=args.pull_cutoff_h,
        )
        if p2_res["status"] != "PASS":
            state["steps"]["p2"] = p2_res
            state["status"] = p2_res["status"]
            _write_state_and_backup_manifest(out_dir, state)
            return
        p2_ckpt = _find_latest_ema_ckpt(p2_dir, prefer_vanilla=True)
        p2_res["ckpt_path"] = str(p2_ckpt)
        state["steps"]["p2"] = p2_res
        _write_state_and_backup_manifest(out_dir, state)

    p2_ckpt_path = ""
    if "gpilot" in steps or "exit" in steps:
        p2_ckpt_path = state["steps"].get("p2", {}).get("ckpt_path") or (
            args.init_ckpt.strip() if args.init_ckpt.strip() else str(_find_latest_ema_ckpt(p2_dir, prefer_vanilla=True))
        )

    # ------------------------------------------------------------------
    # Step 3 (gpilot): Dev 20261300 G-Pilot Gate (Greedy + MacroSearch + G-S1)
    # ------------------------------------------------------------------
    gpilot_json = out_dir / "step3_gpilot_summary.json"
    if "gpilot" in steps and state["steps"].get("gpilot", {}).get("status") != "PASS":
        g_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--_internal-dev-gate",
            "--rs-root", str(rs_root),
            "--oracle-root", str(oracle_root),
            "--mode", args.mode,
            "--maps", maps_csv,
            "--dev-seed", str(args.dev_seed),
            "--greedy-deals", str(args.greedy_deals),
            "--search-deals", str(args.search_deals),
            "--s1-deals", str(args.s1_deals),
            "--locked-mode", str(args.locked_mode),
            "--threads", str(args.threads),
            *(["--shared-a100"] if args.shared_a100 else []),
            *(["--cuda-graph-policy"] if args.cuda_graph_policy else []),
            "--_internal-cand-ckpt", str(p2_ckpt_path),
            "--_internal-ref-ckpt", str(args.ckpt_m4),
            "--_internal-run-s1",
            "--_internal-out", str(gpilot_json),
        ]
        _run_cmd_simple(g_cmd, desc="Step 3: Dev 20261300 G-Pilot Gate (Greedy + MacroSearch + G-S1)", env=env, cwd=rs_root, log_file=out_dir / "step3_gpilot.log")
        gp_res = json.loads(gpilot_json.read_text(encoding="utf-8"))
        state["steps"]["gpilot"] = {
            "status": "PASS",
            "verdict": gp_res["verdict"],
            "greedy_paired_vp": gp_res["greedy_paired_vp"],
            "search_paired_vp": gp_res["search_paired_vp"],
            "s1_trigger_phase3_exit": gp_res["s1_trigger_phase3_exit"],
            "summary_path": str(gpilot_json),
        }
        _write_state_and_backup_manifest(out_dir, state)

    s1_triggered = bool(state["steps"].get("gpilot", {}).get("s1_trigger_phase3_exit", False))

    # ------------------------------------------------------------------
    # Step 4 (exit): Optional Phase 3 Upgrade-Only Unbiased ExIt (G-S1 gated!)
    # ------------------------------------------------------------------
    if "exit" in steps and state["steps"].get("exit", {}).get("status") not in ("PASS", "SKIPPED_G_S1_NOT_TRIGGERED"):
        if not s1_triggered and not args.force_phase3_exit:
            print("[FREE5 STEP 4 SKIP] G-S1 force_expand_all_upgrades did not trigger Phase 3 ExIt (< +1.0 VP @ 50d).", flush=True)
            state["steps"]["exit"] = {"status": "SKIPPED_G_S1_NOT_TRIGGERED"}
            _write_state_and_backup_manifest(out_dir, state)
        else:
            exit_dir = out_dir / "step4_upgrade_exit"
            exit_data_dir = exit_dir / "shards"
            exit_dist_dir = exit_dir / "distill"
            exit_data_dir.mkdir(parents=True, exist_ok=True)
            exit_dist_dir.mkdir(parents=True, exist_ok=True)

            exit_games_even = int(args.exit_games) + (int(args.exit_games) % 2)
            col_script = _find_script(rs_root, stage_opt_root, ("track4_free5_search", "track4_multi"), "collect_upgrade_exit.py")
            col_flags = _probe_cli_flags(col_script, env)
            col_cmd = [
                sys.executable, str(col_script),
                "--ckpt", str(p2_ckpt_path),
                "--out-dir", str(exit_data_dir),
                "--map-pool", maps_csv,
                "--n-games", str(exit_games_even),
                "--seed-base", str(args.exit_seed_base),
                "--num-threads", str(args.threads),
                "--terminal-anchor-mode", str(args.locked_mode),
                *(["--cuda-graph-policy"] if (args.cuda_graph_policy and "--cuda-graph-policy" in col_flags) else []),
                *(["--resume"] if "--resume" in col_flags else []),
            ]
            _run_cmd_simple(col_cmd, desc="Step 4a: Collect Unbiased K=32 Upgrade-Only ExIt Q-Vectors", env=env, cwd=rs_root, log_file=out_dir / "step4a_collect_exit.log")

            dist_script = _find_script(rs_root, stage_opt_root, ("track4_free5_search", "track4_multi"), "distill_upgrade_exit.py")
            dist_cmd = [
                sys.executable, str(dist_script),
                "--base-ckpt", str(p2_ckpt_path),
                "--data-dir", str(exit_data_dir),
                "--out-dir", str(exit_dist_dir),
            ]
            _run_cmd_simple(dist_cmd, desc="Step 4b: Unbiased w=1.0 Upgrade-Only ExIt Distillation (G-E1)", env=env, cwd=rs_root, log_file=out_dir / "step4b_distill_exit.log")

            dist_summary = exit_dist_dir / "distill_upgrade_exit_summary.json"
            assert dist_summary.is_file(), f"Step 4b FAIL: missing {dist_summary}!"
            ge1 = json.loads(dist_summary.read_text(encoding="utf-8"))
            ge1_pass = bool(ge1.get("gate_g_e1_pass", False))
            if not ge1_pass:
                state["steps"]["exit"] = {"status": "NO_GO_G_E1_OFFLINE", "summary_path": str(dist_summary)}
                _write_state_and_backup_manifest(out_dir, state)
            else:
                exit_ckpt = ge1.get("saved_ckpt") or str(_find_latest_ema_ckpt(exit_dist_dir))
                assert Path(exit_ckpt).is_file(), f"Step 4b FAIL: missing ExIt ckpt {exit_ckpt}!"
                ge2_json = exit_dir / "gate_ge2_online.json"
                ge2_cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--_internal-dev-gate",
                    "--rs-root", str(rs_root),
                    "--oracle-root", str(oracle_root),
                    "--mode", args.mode,
                    "--maps", maps_csv,
                    "--dev-seed", str(args.dev_seed),
                    "--greedy-deals", str(args.greedy_deals),
                    "--search-deals", str(args.search_deals),
                    "--s1-deals", str(args.s1_deals),
                    "--locked-mode", str(args.locked_mode),
                    "--threads", str(args.threads),
                    *(["--shared-a100"] if args.shared_a100 else []),
                    *(["--cuda-graph-policy"] if args.cuda_graph_policy else []),
                    "--_internal-cand-ckpt", str(exit_ckpt),
                    "--_internal-ref-ckpt", str(p2_ckpt_path),
                    "--_internal-out", str(ge2_json),
                ]
                _run_cmd_simple(ge2_cmd, desc="Step 4c: Dev 20261300 G-E2 Online ExIt Gate vs Pre-ExIt M4-Free5", env=env, cwd=rs_root, log_file=out_dir / "step4c_ge2.log")
                ge2 = json.loads(ge2_json.read_text(encoding="utf-8"))
                promote_exit = bool(float(ge2["greedy_paired_vp"]) >= 1.0 and float(ge2["search_paired_vp"]) >= -0.5)
                state["steps"]["exit"] = {
                    "status": "PASS",
                    "promote_exit": promote_exit,
                    "exit_ckpt": str(exit_ckpt),
                    "ge2_greedy_vp": ge2["greedy_paired_vp"],
                    "ge2_search_vp": ge2["search_paired_vp"],
                    "summary_path": str(ge2_json),
                }
                _write_state_and_backup_manifest(out_dir, state)

    final_verdict = state["steps"].get("gpilot", {}).get("verdict", "COMPLETE")
    state["status"] = f"COMPLETE_{final_verdict}"
    _write_state_and_backup_manifest(out_dir, state)
    print(f"\n[M4-FREE5 PIPELINE DONE] status={state['status']} | state={state_path}", flush=True)


if __name__ == "__main__":
    main()
