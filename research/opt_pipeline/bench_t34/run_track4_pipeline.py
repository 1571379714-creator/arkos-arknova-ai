#!/usr/bin/env python3
"""Dedicated Colab L4 Day 2 End-to-End Orchestrator for Track #4 (`W2@1w` Probe -> Stage A1 -> Placement -> Stage A2 -> Hard Oracle Gate).

Executes the complete Day 2 Track #4 4-map pilot pipeline on Dedicated Colab L4 (`24 GiB`, `--threads 8`)
or fallback Shared A100 (`--shared-a100 --threads 6`) with strict seed isolation, Pitfall #1-#4 enforcement,
live Pitfall #3 `< 32%` WR circuit breaker, 2-hour backup manifest emission (`backup_manifest.json`), and
`T+21h` launch / `T+23h` pull cutoffs.

Hard Safety & Anti-Dead-End Guardrails:
  - Strictly Dev `20261300` & training seeds `20400000+` ONLY — refuses reserved holdout seeds
    `20261209`, `20261219`, `20262000` everywhere!
  - Strictly READ-ONLY on `/ema_3000M.pt`, uploaded ladder rungs, `/content/arknova-rs`, `/content/oracle`.
  - Pitfall #1: Strictly enforces `--minibatch-size 2048` (refuses `4096`!).
  - Pitfall #2: Zero reward shaping (`--use-inc-aux` self-supervised aux ONLY, `--inc-aux-pol-coef 0.0`).
  - Pitfall #3: Live `metrics.jsonl` circuit breaker during Stage A2: if live `vs_opp` WR stays `< 32%`
    for `>= 40` updates, cleanly terminates and steps down one ladder rung (or halts if at `500M` floor).
  - Pitfall #4: Conservative fine-tuning LRs (`1.0e-4 -> 3.0e-5` A1; `6.0e-5 -> 1.5e-5` A2).
  - `latest.pt` maps to a fixed `local_rel` per stage inside `backup_manifest.json` so 2-hour pulls overwrite
    atomically without duplicating 168 MB optimizer files!

Pipeline Steps:
  Step 0 (w2)       : `W2@1w` Tier 1 Forced-Candidate Probe (`plan2a,plan6a`, 50 deals/map, ~0.9h L4).
  Step 1 (a1)       : 4-Map Stage A1 Mirror (`plan3a,plan5a,plan6a,plan8a`, `350M`, `--forbid-upgrade-actions build`,
                      `--pool-fraction 0.0`, online `V_obs` + `--use-inc-aux`, ~5.8h L4).
  Step 2 (placement): Dev `20261300` Placement Eval (40 deals = 80g, 4 pilot maps) of `E_S_A1` vs `M4` ladder
                      (`500M, 1000M, 2000M, 3000M`) -> auto-selects highest rung where `WR >= 40%`!
  Step 3 (a2)       : 4-Map Stage A2 Ladder (`350M`, `--pool-fraction 0.50`, `--opp-ladder-ckpts`, `--compile-opp`,
                      live Pitfall #3 `< 32%` WR circuit breaker, ~6.6h L4) + masked & unmasked Dev exit telemetry.
  Step 4 (oracle)   : Hard Dev `20261300` Split-Det Oracle Gate (`OpeningDetEvalRunner`, `K_sel=8 / K_eval=8 + true`
                      + companion full Step-0 H2H + 80g `v4.2` search check, ~1.4h L4).
                      Enforces exact 3-band verdict:
                        HARD_STOP        : `delta_vp_port < +0.5 VP` OR standalone `E_S` WR < 40%
                        CONDITIONAL_PIVOT: `+0.5 <= delta_vp_port < +1.5 VP`
                        GO_TO_STAGE_B    : `delta_vp_port >= +1.5 VP` AND `p < 0.05` (plus `spon_win_frac >= 20%`,
                                           unmasked `up_sponsors >= 70%`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
ORACLE_ROOT = Path(os.environ.get("ARKNOVA_ORACLE_ROOT", "/content/oracle"))
PYLIBS_ROOT = RS_ROOT / "pylibs"
STAGE_OPT_ROOT = Path(os.environ.get("ARKNOVA_STAGE_OPT_ROOT", "/content/research_opt_stage/opt_pipeline"))

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
PILOT_4_MAPS = "plan3a,plan5a,plan6a,plan8a"
W2_PROBE_MAPS = "plan2a,plan6a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_safe_seed(seed: int, label: str) -> None:
    if int(seed) in RESERVED_SEEDS:
        raise RuntimeError(f"SAFETY ABORT: refusing reserved holdout seed {seed} for {label}!")


def _build_env(*, threads: int, shared_a100: bool) -> dict[str, str]:
    cap = 6 if shared_a100 else 16
    t = min(cap, max(1, int(threads)))
    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    env["RAYON_NUM_THREADS"] = str(t)
    env["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    env["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _find_track4_script(filename: str) -> Path:
    candidates = [
        STAGE_OPT_ROOT / "track4_multi" / filename,
        Path(__file__).resolve().parent.parent / "track4_multi" / filename,
        RS_ROOT / "python" / "ppo" / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate Track #4 script '{filename}' in {[str(x) for x in candidates]}")


def _probe_cli_flags(script: Path, env: dict[str, str]) -> set[str]:
    out = subprocess.check_output([sys.executable, str(script), "--help"], env=env, text=True, stderr=subprocess.STDOUT)
    flags: set[str] = set()
    for tok in out.split():
        if tok.startswith("--"):
            flags.add(tok.rstrip(",)[]"))
    return flags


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
            f">{2.0:.0f}h step '{step_name}' (est {est_hours:.1f}h). Resume cleanly on next L4 window!",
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
    """Atomically write `pipeline_state.json` and 2-hour `backup_manifest.json` (fixed `latest.pt` paths)."""
    state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["runtime_elapsed_h"] = round(_runtime_elapsed_hours(state), 3)
    state_path = out_dir / "pipeline_state.json"
    tmp_s = out_dir / ".pipeline_state.json.tmp"
    tmp_s.write_text(json.dumps(state, indent=2), encoding="utf-8")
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
        # Only pull durable milestones (ema_*M.pt, final.pt, latest.pt) — skip ephemeral pool snapshots if any
        if p.suffix.lower() == ".pt" and not (
            p.name.startswith("ema_") or p.name in ("latest.pt", "final.pt") or "best" in p.name
        ):
            continue
        rel = p.relative_to(out_dir).as_posix()
        artifacts.append({
            "remote_path": p.resolve().as_posix().lstrip("/"),
            "local_rel": f"track4_day2/{rel}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "pipeline": "track4_day2_m4_spon2",
        "updated_at_utc": state["updated_at_utc"],
        "runtime_elapsed_h": state["runtime_elapsed_h"],
        "status": state.get("status", "RUNNING"),
        "artifact_count": len(artifacts),
        "total_mb": round(sum(a["size_bytes"] for a in artifacts) / (1024 * 1024), 2),
        "artifacts": artifacts,
    }
    m_path = out_dir / "backup_manifest.json"
    tmp_m = out_dir / ".backup_manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, m_path)
    print(
        f"[BACKUP MANIFEST] {m_path} | artifacts={len(artifacts)} | total={manifest['total_mb']:.2f} MB | "
        f"elapsed={state['runtime_elapsed_h']:.2f}h",
        flush=True,
    )
    return m_path


def _run_cmd_simple(cmd: list[str], *, desc: str, env: dict[str, str], log_file: Path | None = None) -> str:
    print(f"\n[TRACK4 CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(RS_ROOT),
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
        print(f"[TRACK4 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Track #4 command failed: {desc} (rc={proc.returncode})")
    print(f"[TRACK4 OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _run_ppo_monitored(
    cmd: list[str],
    *,
    desc: str,
    env: dict[str, str],
    run_dir: Path,
    out_dir: Path,
    state: dict[str, Any],
    log_file: Path,
    manifest_every_s: float = 1800.0,
    circuit_breaker_wr: float | None = None,
    circuit_breaker_updates: int = 40,
    warmup_updates_ignore: int = 64,
    pull_cutoff_h: float = 23.0,
) -> dict[str, Any]:
    """Run `train_ppo.py` with periodic backup_manifest updates, renewal cutoff guard, and Pitfall #3 WR circuit breaker."""
    print(f"\n[TRACK4 PPO] {desc}:\n  {' '.join(cmd)}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    t0 = time.perf_counter()
    last_manifest_t = t0
    # Pre-seed lines_seen BEFORE spawning proc so retry/resume NEVER re-reads historical low-WR rows!
    lines_seen = (
        len(metrics_path.read_text(encoding="utf-8", errors="replace").splitlines())
        if metrics_path.is_file()
        else 0
    )
    low_wr_updates = 0
    last_upd = 0
    last_wr: float | None = None
    terminated_reason = ""

    with log_file.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n=== START {desc} @ {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(RS_ROOT),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            while True:
                rc = proc.poll()
                # Read any newly appended metrics.jsonl rows
                if metrics_path.is_file():
                    rows = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if len(rows) > lines_seen:
                        for raw_line in rows[lines_seen:]:
                            raw_line = raw_line.strip()
                            if not raw_line:
                                continue
                            try:
                                rec = json.loads(raw_line)
                            except json.JSONDecodeError:
                                continue
                            # Reset external counter cleanly whenever train_ppo.py internally demotes or promotes!
                            if rec.get("ladder_demote") or rec.get("promoted"):
                                low_wr_updates = 0
                                continue
                            upd = int(rec.get("update", last_upd))
                            du = max(1, upd - last_upd) if last_upd > 0 else 5
                            last_upd = upd
                            aud = rec.get("audit") or {}
                            g = int(aud.get("vs_opp_games", 0))
                            w = float(aud.get("vs_opp_wins", 0.0))
                            if circuit_breaker_wr is not None and upd > warmup_updates_ignore and g >= 10:
                                wr = w / g
                                last_wr = wr
                                if wr < circuit_breaker_wr:
                                    low_wr_updates += du
                                else:
                                    low_wr_updates = 0
                                if low_wr_updates >= circuit_breaker_updates:
                                    terminated_reason = (
                                        f"CIRCUIT_BREAKER_WR<{circuit_breaker_wr*100:.0f}%_"
                                        f"FOR_{low_wr_updates}_UPDS(last_wr={wr*100:.1f}%)"
                                    )
                        lines_seen = len(rows)

                if terminated_reason and rc is None:
                    print(f"[PITFALL #3 CIRCUIT BREAKER] {terminated_reason} -> sending SIGTERM to PID {proc.pid}", flush=True)
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=60.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break

                # Hard T+23h renewal cutoff protection: cleanly SIGTERM so latest.pt can be pulled!
                if rc is None and _runtime_elapsed_hours(state) >= (pull_cutoff_h - 0.15):
                    terminated_reason = "RENEWAL_PULL_CUTOFF"
                    print(f"[RENEWAL CUTOFF] Approaching T+{pull_cutoff_h:.1f}h -> clean SIGTERM to PID {proc.pid}", flush=True)
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=60.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break

                if rc is not None:
                    break

                now = time.perf_counter()
                if now - last_manifest_t >= manifest_every_s:
                    _write_state_and_backup_manifest(out_dir, state)
                    last_manifest_t = now
                time.sleep(20.0)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    dt = time.perf_counter() - t0
    rc = proc.returncode
    if not terminated_reason and rc != 0:
        tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-50:])
        print(f"[TRACK4 PPO FAIL] {desc} (rc={rc}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"PPO run failed: {desc} (rc={rc})")

    return {
        "returncode": rc,
        "terminated_reason": terminated_reason,
        "last_update": last_upd,
        "last_vs_opp_wr": None if last_wr is None else round(last_wr, 4),
        "elapsed_s": round(dt, 1),
    }


def _find_best_stage_ckpt(run_dir: Path, target_m: int) -> Path:
    exact = run_dir / f"ema_{target_m}M.pt"
    if exact.is_file():
        return exact
    emas = sorted(run_dir.glob("ema_*M.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if emas:
        return emas[0]
    for fallback in ("final.pt", "latest.pt"):
        p = run_dir / fallback
        if p.is_file():
            return p
    raise FileNotFoundError(f"No checkpoint found in {run_dir}!")


def _extract_metric(obj: dict[str, Any], keys: tuple[str, ...], default: float | None = None) -> float | None:
    for k in keys:
        if k in obj and obj[k] is not None:
            return float(obj[k])
    for sub_k in ("summary", "oracle_gate", "eval_split", "k_eval", "true_deal", "metrics", "overall", "results"):
        sub = obj.get(sub_k)
        if isinstance(sub, dict):
            v = _extract_metric(sub, keys, None)
            if v is not None:
                return v
    return default


def _build_ppo_base_cmd(
    train_script: Path,
    train_flags: set[str],
    *,
    run_dir: Path,
    init_from: str,
    resume_from: str,
    map_pool: str,
    total_decisions: int,
    milestones_m: str,
    lr: float,
    lr_min: float,
    warmup_updates: int,
    ent_start: float,
    ent_end: float,
    ema_decay: float,
    ema_init_updates: int,
    pool_fraction: float,
    threads: int,
    seed: int,
    dev_seed: int,
    minibatch_size: int = 2048,
    epochs: int = 1,
    opp_ladder_ckpts: list[str] | None = None,
    compile_opp: bool = False,
) -> list[str]:
    # Hard Pitfall #1 guard: NEVER allow minibatch_size=4096!
    assert minibatch_size == 2048, f"PITFALL #1 VIOLATION: minibatch_size={minibatch_size} != 2048!"
    _assert_safe_seed(seed, "ppo_train_seed")
    _assert_safe_seed(dev_seed, "ppo_dev_seed")

    cmd = [
        sys.executable, str(train_script),
        "--run-dir", str(run_dir),
        "--seed", str(seed),
        "--threads", str(threads),
        "--map-pool", map_pool,
        "--num-pools", "2",
        "--envs-per-pool", "2048",
        "--horizon", "32",
        "--minibatch-size", str(minibatch_size),
        "--epochs", str(epochs),
        "--total-decisions", str(total_decisions),
        "--schedule-decisions", str(total_decisions),
        "--lr", str(lr),
        "--lr-min", str(lr_min),
        "--lr-warmup-updates", str(warmup_updates),
        "--ent-start", str(ent_start),
        "--ent-end", str(ent_end),
        "--ema-decay", str(ema_decay),
        "--ema-init-updates", str(ema_init_updates),
        "--pool-fraction", str(pool_fraction),
        "--use-obs-value",
        "--obs-val-coef", "0.25",
        "--obs-distill-weight", "0.50",
        "--obs-val-dropout", "0.10",
        "--save-milestones-m", milestones_m,
        "--dev-seed-base", str(dev_seed),
        "--fused-adam",
        "--compile-set-blocks",
        "--compile-hex-gnn",
        "--compile-trunks",
        "--compile-score-opts",
        "--pack-len-align", "16",
    ]
    if resume_from:
        cmd.extend(["--resume", resume_from])
    else:
        cmd.extend(["--init-from", init_from])

    # Track #4 dual-side mask & realized 12-target income/potential aux (ZERO reward shaping!)
    if "--forbid-upgrade-actions" in train_flags:
        cmd.extend(["--forbid-upgrade-actions", "build"])
    else:
        raise RuntimeError("Staged train_ppo.py missing required --forbid-upgrade-actions flag!")

    if "--use-inc-aux" in train_flags:
        cmd.append("--use-inc-aux")
    else:
        raise RuntimeError("Staged train_ppo.py missing required --use-inc-aux flag!")

    for fl, val in (
        ("--inc-aux-world-coef", "0.15"),
        ("--inc-aux-obs-coef", "0.15"),
        ("--inc-aux-pol-coef", "0.0"),
        ("--inc-aux-boot-weight", "0.25"),
        ("--inc-aux-boot-warmup-m", "2.0"),
    ):
        if fl in train_flags:
            cmd.extend([fl, val])

    if opp_ladder_ckpts:
        cmd.extend([
            "--opp-ladder-ckpts", ",".join(opp_ladder_ckpts),
            "--opp-ladder-promote-wr", "0.50",
            "--opp-ladder-eval-every-m", "50",
            "--opp-ladder-eval-deals", "50",
        ])
        if len(opp_ladder_ckpts) == 3:
            cmd.extend(["--opp-ladder-final-weights", "10,20,70"])
        elif len(opp_ladder_ckpts) == 4:
            cmd.extend(["--opp-ladder-final-weights", "5,10,15,70"])
        if compile_opp and "--compile-opp" in train_flags:
            cmd.append("--compile-opp")
        for fl, val in (
            ("--opp-ladder-demote-wr", "0.32"),
            ("--opp-ladder-demote-updates", "40"),
            ("--opp-ladder-demote-min-games", "60"),
        ):
            if fl in train_flags:
                cmd.extend([fl, val])

    return cmd


def _parse_eval_ladder_entry(ev_json: dict[str, Any], rung_key: str) -> tuple[float, float, dict[str, Any]]:
    """Extract (win_rate, paired_vp, entry) from eval_ladder.py JSON output."""
    if rung_key in ev_json and isinstance(ev_json[rung_key], dict):
        e = ev_json[rung_key]
    elif "rungs" in ev_json and isinstance(ev_json["rungs"], dict) and rung_key in ev_json["rungs"]:
        e = ev_json["rungs"][rung_key]
    else:
        # Take first dict entry containing win_rate
        e = next(
            (v for v in ev_json.values() if isinstance(v, dict) and ("win_rate" in v or "wr" in v)),
            ev_json,
        )
    wr = float(e.get("win_rate", e.get("wr", 0.0)))
    if wr > 1.0:
        wr /= 100.0
    vp = float(e.get("paired_vp", e.get("avg_vp_diff", e.get("vp_diff", 0.0))))
    return wr, vp, e


def main() -> None:
    ap = argparse.ArgumentParser(description="Dedicated L4 Day 2 Track #4 End-to-End Orchestrator.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt", help="Read-only base M4 3B checkpoint (E_B)")
    ap.add_argument(
        "--ladder-dir",
        type=str,
        default="/content/research_opt_runs/ladder",
        help="Directory holding uploaded M4 ladder rungs (ema_500M/1000M/2000M.pt)",
    )
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/track4_day2")
    ap.add_argument("--threads", type=int, default=8, help="8 on exclusive L4; <=6 on --shared-a100")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--maps", type=str, default=PILOT_4_MAPS)
    ap.add_argument("--w2-maps", type=str, default=W2_PROBE_MAPS)
    ap.add_argument("--w2-deals-per-map", type=int, default=50)
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--train-seed-base", type=int, default=20400001)
    ap.add_argument("--a1-decisions", type=int, default=350_000_000)
    ap.add_argument("--a2-decisions", type=int, default=350_000_000)
    ap.add_argument("--placement-deals", type=int, default=40, help="Paired deals for Stage A1 placement eval")
    ap.add_argument("--oracle-deals", type=int, default=100, help="Paired deals for Dev 20261300 Split-Det Oracle Gate")
    ap.add_argument(
        "--terminal-anchor-mode",
        type=int,
        default=1,
        choices=[0, 1],
        help="Locked MacroSearch v4.2 terminal_anchor_mode from Day 1 G2d (passed to probe_w2_1w & eval_oracle_gate if supported)",
    )
    ap.add_argument(
        "--skip-oracle-search-crosscheck",
        action="store_true",
        default=False,
        help="Skip 80g MacroSearch v4.2 search survival cross-check inside Step 4 Oracle Gate",
    )
    ap.add_argument("--steps", type=str, default="w2,a1,placement,a2,oracle", help="Comma-separated steps to run")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--runtime-start-epoch", type=float, default=0.0)
    ap.add_argument("--launch-cutoff-h", type=float, default=21.0)
    ap.add_argument("--pull-cutoff-h", type=float, default=23.0)
    ap.add_argument(
        "--cuda-graph-policy",
        action="store_true",
        default=False,
        help="Opt-in T1-1 Static-Bucketed CUDA Graphs for probe_w2_1w & eval_oracle_gate (default OFF)",
    )
    args = ap.parse_args()

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    _assert_safe_seed(args.dev_seed, "dev_seed")
    _assert_safe_seed(args.train_seed_base, "train_seed_base")
    assert args.train_seed_base >= 20400000, "Track #4 training seeds must be >= 20400000!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "pipeline_state.json"
    if args.resume and state_path.is_file():
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[TRACK4 RESUME] Loaded {state_path} (elapsed={_runtime_elapsed_hours(state):.2f}h)", flush=True)
    else:
        state = {
            "pipeline": "track4_day2_m4_spon2",
            "runtime_start_epoch": args.runtime_start_epoch if args.runtime_start_epoch > 0 else time.time(),
            "ckpt": args.ckpt,
            "maps": args.maps,
            "dev_seed": args.dev_seed,
            "train_seed_base": args.train_seed_base,
            "threads": args.threads,
            "shared_a100": args.shared_a100,
            "steps": {},
            "status": "RUNNING",
        }

    env = _build_env(threads=args.threads, shared_a100=args.shared_a100)
    steps_req = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    train_script = RS_ROOT / "python" / "ppo" / "train_ppo.py"
    eval_ladder_script = RS_ROOT / "python" / "ppo" / "eval_ladder.py"
    assert train_script.is_file() and eval_ladder_script.is_file(), "Staged python/ppo/ scripts missing!"

    # ---- STEP 0: W2@1w Tier 1 Forced-Candidate Probe (~0.9h L4) ----
    if "w2" in steps_req and state["steps"].get("w2", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="W2@1w Probe", est_hours=1.0, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        w2_script = _find_track4_script("probe_w2_1w.py")
        w2_flags = _probe_cli_flags(w2_script, env)
        w2_dir = out_dir / "step0_w2_probe"
        w2_dir.mkdir(parents=True, exist_ok=True)
        w2_json = w2_dir / "w2_probe_summary.json"
        w2_cmd = [sys.executable, str(w2_script), "--ckpt", args.ckpt]
        for aliases, val in (
            (("--out-json", "--out"), str(w2_json)),
            (("--out-dir",), str(w2_dir)),
            (("--maps", "--map-pool"), args.w2_maps),
            (("--deals-per-map", "--n-deals", "--deals"), str(args.w2_deals_per_map)),
            (("--seed-base", "--dev-seed", "--seed"), str(args.dev_seed)),
            (("--threads", "--num-threads"), str(args.threads)),
            (("--terminal-anchor-mode",), str(args.terminal_anchor_mode)),
        ):
            for fl in aliases:
                if fl in w2_flags:
                    w2_cmd.extend([fl, val])
                    break
        if args.cuda_graph_policy and "--cuda-graph-policy" in w2_flags:
            w2_cmd.append("--cuda-graph-policy")
        _run_cmd_simple(w2_cmd, desc="Step 0: W2@1w Tier 1 Probe (plan2a,plan6a)", env=env, log_file=out_dir / "step0_w2_probe.log")
        if not w2_json.is_file():
            js = sorted(w2_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
            w2_json = js[0] if js else w2_json
        w2_res = json.loads(w2_json.read_text(encoding="utf-8")) if w2_json.is_file() else {}
        state["steps"]["w2"] = {"status": "PASS", "summary_path": str(w2_json), "summary": w2_res}
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 1: 4-Map Stage A1 Mirror (350M, ~5.8h L4) ----
    a1_dir = out_dir / "stage_a1_mirror"
    if "a1" in steps_req and state["steps"].get("a1", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="Stage A1 350M Mirror", est_hours=6.0, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        train_flags = _probe_cli_flags(train_script, env)
        a1_resume = str(a1_dir / "latest.pt") if (args.resume and (a1_dir / "latest.pt").is_file()) else ""
        a1_m = int(round(args.a1_decisions / 1e6))
        a1_cmd = _build_ppo_base_cmd(
            train_script,
            train_flags,
            run_dir=a1_dir,
            init_from=args.ckpt,
            resume_from=a1_resume,
            map_pool=args.maps,
            total_decisions=args.a1_decisions,
            milestones_m=f"100,200,300,{a1_m}",
            lr=1.0e-4,
            lr_min=3.0e-5,
            warmup_updates=96,
            ent_start=0.0085,
            ent_end=0.0055,
            ema_decay=0.994,
            ema_init_updates=500,
            pool_fraction=0.0,
            threads=args.threads,
            seed=args.train_seed_base,
            dev_seed=args.dev_seed,
            minibatch_size=2048,
            epochs=1,
        )
        res_a1 = _run_ppo_monitored(
            a1_cmd,
            desc=f"Step 1: Stage A1 4-Map Mirror ({a1_m}M, forbid=build, pool=0.0)",
            env=env,
            run_dir=a1_dir,
            out_dir=out_dir,
            state=state,
            log_file=out_dir / "step1_stage_a1.log",
            pull_cutoff_h=args.pull_cutoff_h,
        )
        if res_a1["terminated_reason"] == "RENEWAL_PULL_CUTOFF":
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        a1_best = _find_best_stage_ckpt(a1_dir, a1_m)
        state["a1_best_ckpt"] = str(a1_best)
        state["steps"]["a1"] = {"status": "PASS", "best_ckpt": str(a1_best), **res_a1}
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 2: Placement Eval vs M4 Ladder (select highest rung with WR >= 40%) ----
    ladder_dir = Path(args.ladder_dir)
    all_rungs: list[tuple[str, Path]] = [
        ("500M", ladder_dir / "ema_500M.pt"),
        ("1000M", ladder_dir / "ema_1000M.pt"),
        ("2000M", ladder_dir / "ema_2000M.pt"),
        ("3000M", Path(args.ckpt)),
    ]
    avail_rungs = [(lbl, p) for (lbl, p) in all_rungs if p.is_file()]
    assert avail_rungs, f"No M4 ladder checkpoints found in {ladder_dir} or {args.ckpt}!"

    if "placement" in steps_req and state["steps"].get("placement", {}).get("status") != "PASS":
        a1_best_s = state.get("a1_best_ckpt") or str(_find_best_stage_ckpt(a1_dir, int(round(args.a1_decisions / 1e6))))
        place_dir = out_dir / "step2_placement"
        place_dir.mkdir(parents=True, exist_ok=True)
        place_results: list[dict[str, Any]] = []
        start_idx = 0
        for idx, (lbl, rp) in enumerate(avail_rungs):
            out_j = place_dir / f"place_vs_{lbl}.json"
            ev_cmd = [
                sys.executable, str(eval_ladder_script),
                "--ckpt", a1_best_s,
                "--rungs", str(rp),
                "--deals", str(args.placement_deals),
                "--seed-base", str(args.dev_seed),
                "--map-pool", args.maps,
                "--threads", str(args.threads),
                "--out-json", str(out_j),
            ]
            _run_cmd_simple(ev_cmd, desc=f"Step 2: Placement eval E_S_A1 vs M4 {lbl}", env=env, log_file=place_dir / f"vs_{lbl}.log")
            ev_data = json.loads(out_j.read_text(encoding="utf-8"))
            wr, vp, _ = _parse_eval_ladder_entry(ev_data, str(rp))
            place_results.append({"rung": lbl, "ckpt": str(rp), "wr": round(wr, 4), "paired_vp": round(vp, 3)})
            if wr >= 0.40:
                start_idx = idx
            print(f"[PLACEMENT] E_S_A1 vs M4 {lbl}: WR={wr*100:.1f}% | paired_VP={vp:+.2f}", flush=True)

        selected_ladder = [str(p) for _, p in avail_rungs[start_idx:]]
        selected_labels = [lbl for lbl, _ in avail_rungs[start_idx:]]
        state["a2_selected_ladder"] = selected_ladder
        state["a2_selected_labels"] = selected_labels
        state["steps"]["placement"] = {
            "status": "PASS",
            "results": place_results,
            "selected_start_rung": selected_labels[0],
            "selected_ladder": selected_ladder,
        }
        print(f"[PLACEMENT SELECTED] Stage A2 ladder = {selected_labels} (highest rung with WR >= 40%)", flush=True)
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 3: 4-Map Stage A2 Ladder (350M, ~6.6h L4, Pitfall #3 <32% WR Circuit Breaker) ----
    a2_dir = out_dir / "stage_a2_ladder"
    if "a2" in steps_req and state["steps"].get("a2", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="Stage A2 350M Ladder", est_hours=6.8, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        train_flags = _probe_cli_flags(train_script, env)
        a1_best_s = state.get("a1_best_ckpt") or str(_find_best_stage_ckpt(a1_dir, int(round(args.a1_decisions / 1e6))))
        ladder_ckpts: list[str] = list(state.get("a2_selected_ladder") or [str(p) for _, p in avail_rungs])
        a2_m = int(round(args.a2_decisions / 1e6))

        # Allow up to 2 automatic step-downs if Pitfall #3 (<32% WR for >=40 updates) triggers!
        step_down_events: list[dict[str, Any]] = []
        a2_res: dict[str, Any] = {}
        for attempt in range(3):
            a2_resume = str(a2_dir / "latest.pt") if ((args.resume or attempt > 0) and (a2_dir / "latest.pt").is_file()) else ""
            a2_cmd = _build_ppo_base_cmd(
                train_script,
                train_flags,
                run_dir=a2_dir,
                init_from=a1_best_s,
                resume_from=a2_resume,
                map_pool=args.maps,
                total_decisions=args.a2_decisions,
                milestones_m=f"100,200,300,{a2_m}",
                lr=6.0e-5,
                lr_min=1.5e-5,
                warmup_updates=64,
                ent_start=0.0055,
                ent_end=0.0040,
                ema_decay=0.995,
                ema_init_updates=1000,
                pool_fraction=0.50,
                threads=args.threads,
                seed=args.train_seed_base + 10000 + attempt,
                dev_seed=args.dev_seed,
                minibatch_size=2048,
                epochs=1,
                opp_ladder_ckpts=ladder_ckpts,
                compile_opp=True,
            )
            a2_res = _run_ppo_monitored(
                a2_cmd,
                desc=f"Step 3 (try {attempt+1}): Stage A2 4-Map Ladder ({a2_m}M, rungs={[Path(x).stem for x in ladder_ckpts]})",
                env=env,
                run_dir=a2_dir,
                out_dir=out_dir,
                state=state,
                log_file=out_dir / f"step3_stage_a2_try{attempt+1}.log",
                circuit_breaker_wr=0.32,
                # > train_ppo.py internal --opp-ladder-demote-updates=40 so internal demote handles ladder_idx>0 cleanly!
                circuit_breaker_updates=55,
                warmup_updates_ignore=64,
                pull_cutoff_h=args.pull_cutoff_h,
            )
            if a2_res["terminated_reason"] == "RENEWAL_PULL_CUTOFF":
                state["status"] = "PAUSED_FOR_RENEWAL"
                _write_state_and_backup_manifest(out_dir, state)
                return
            if a2_res["terminated_reason"].startswith("CIRCUIT_BREAKER"):
                step_down_events.append({
                    "attempt": attempt + 1,
                    "reason": a2_res["terminated_reason"],
                    "previous_start": ladder_ckpts[0],
                })
                # Step down one rung in full `avail_rungs` if a weaker boss exists
                cur_first = ladder_ckpts[0]
                full_paths = [str(p) for _, p in avail_rungs]
                pos = full_paths.index(cur_first) if cur_first in full_paths else 0
                if pos > 0 and attempt < 2:
                    ladder_ckpts = full_paths[pos - 1 :]
                    print(
                        f"[PITFALL #3 STEP-DOWN] Stepping down ladder start to {Path(ladder_ckpts[0]).stem} and resuming!",
                        flush=True,
                    )
                    continue
                state["steps"]["a2"] = {
                    "status": "CIRCUIT_BREAKER_HALT",
                    "step_down_events": step_down_events,
                    **a2_res,
                }
                state["status"] = "HALTED_PITFALL3_CIRCUIT_BREAKER"
                _write_state_and_backup_manifest(out_dir, state)
                print("[TRACK4 HALT] Pitfall #3 circuit breaker tripped at lowest available rung; halting cleanly.", flush=True)
                return
            break

        a2_best = _find_best_stage_ckpt(a2_dir, a2_m)
        state["a2_best_ckpt"] = str(a2_best)

        # Mandatory Stage A2 Exit Telemetry: Masked AND Unmasked vs M4 3B on Dev 20261300!
        exit_dir = out_dir / "step3_exit_telemetry"
        exit_dir.mkdir(parents=True, exist_ok=True)
        exit_masked_j = exit_dir / "exit_masked_vs_3b.json"
        exit_unmasked_j = exit_dir / "exit_unmasked_vs_3b.json"
        for label, out_j, extra in (
            ("masked", exit_masked_j, []),
            ("unmasked", exit_unmasked_j, ["--a-override-forbid-upgrades", "none"]),
        ):
            _run_cmd_simple(
                [
                    sys.executable, str(eval_ladder_script),
                    "--ckpt", str(a2_best),
                    "--rungs", args.ckpt,
                    "--deals", "50",
                    "--seed-base", str(args.dev_seed),
                    "--map-pool", args.maps,
                    "--threads", str(args.threads),
                    "--out-json", str(out_j),
                    *extra,
                ],
                desc=f"Step 3 Exit Telemetry ({label} E_S_A2 vs M4 3B)",
                env=env,
                log_file=exit_dir / f"exit_{label}.log",
            )
        m_wr, m_vp, m_e = _parse_eval_ladder_entry(json.loads(exit_masked_j.read_text(encoding="utf-8")), args.ckpt)
        u_wr, u_vp, u_e = _parse_eval_ladder_entry(json.loads(exit_unmasked_j.read_text(encoding="utf-8")), args.ckpt)
        unmasked_spon2 = float(
            (u_e.get("audit") or {}).get("up_sponsors", (u_e.get("a_audit") or {}).get("up_sponsors", 0.0))
        )
        state["steps"]["a2"] = {
            "status": "PASS",
            "best_ckpt": str(a2_best),
            "step_down_events": step_down_events,
            "exit_masked": {"wr": round(m_wr, 4), "paired_vp": round(m_vp, 3), "json": str(exit_masked_j)},
            "exit_unmasked": {
                "wr": round(u_wr, 4),
                "paired_vp": round(u_vp, 3),
                "up_sponsors": round(unmasked_spon2, 4),
                "json": str(exit_unmasked_j),
            },
            **a2_res,
        }
        print(
            f"[STAGE A2 EXIT] masked vs 3B: WR={m_wr*100:.1f}% ({m_vp:+.2f} VP) | "
            f"unmasked vs 3B: WR={u_wr*100:.1f}% ({u_vp:+.2f} VP), unmasked up_sponsors={unmasked_spon2*100:.1f}%",
            flush=True,
        )
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 4: Hard Dev 20261300 Split-Det Oracle Gate (~1.4h L4) ----
    if "oracle" in steps_req and state["steps"].get("oracle", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="Hard Dev Oracle Gate", est_hours=1.6, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        a2_best_s = state.get("a2_best_ckpt") or str(_find_best_stage_ckpt(a2_dir, int(round(args.a2_decisions / 1e6))))
        oracle_script = _find_track4_script("eval_oracle_gate.py")
        oracle_flags = _probe_cli_flags(oracle_script, env)
        oracle_dir = out_dir / "step4_oracle_gate"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        oracle_json = oracle_dir / "oracle_gate_summary.json"
        o_cmd = [sys.executable, str(oracle_script)]
        for aliases, val in (
            (("--ckpt-b", "--eb-ckpt", "--base-ckpt"), args.ckpt),
            (("--ckpt-s", "--es-ckpt", "--spon-ckpt"), a2_best_s),
            (("--maps", "--map-pool"), args.maps),
            (("--n-deals", "--deals"), str(args.oracle_deals)),
            (("--seed-base", "--dev-seed", "--seed"), str(args.dev_seed)),
            (("--k-sel", "--k-det"), "8"),
            (("--k-eval",), "8"),
            (("--threads", "--num-threads"), str(args.threads)),
            (("--terminal-anchor-mode",), str(args.terminal_anchor_mode)),
            (("--out-json", "--out"), str(oracle_json)),
            (("--out-dir",), str(oracle_dir)),
        ):
            for fl in aliases:
                if fl in oracle_flags:
                    o_cmd.extend([fl, val])
                    break
        if (not args.skip_oracle_search_crosscheck) and ("--run-search-crosscheck" in oracle_flags):
            o_cmd.append("--run-search-crosscheck")
        if args.cuda_graph_policy and "--cuda-graph-policy" in oracle_flags:
            o_cmd.append("--cuda-graph-policy")
        _run_cmd_simple(o_cmd, desc="Step 4: Hard Dev 20261300 Split-Det Oracle Gate", env=env, log_file=out_dir / "step4_oracle_gate.log")
        if not oracle_json.is_file():
            js = sorted(oracle_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
            assert js, f"Step 4 FAIL: eval_oracle_gate.py produced no JSON under {oracle_dir}!"
            oracle_json = js[0]
        o_res = json.loads(oracle_json.read_text(encoding="utf-8"))

        # Apply exact 3-band Hard Verdict (TRACK4_MULTI_ARCHETYPE_SPEC.md §2.3)
        delta_vp_port = _extract_metric(
            o_res, ("delta_vp_port", "eval_delta_vp_port", "portfolio_gain_vp", "k_eval_delta_vp"), 0.0
        )
        p_val = _extract_metric(o_res, ("p_value", "eval_p_value", "paired_p", "k_eval_p"), 1.0)
        true_vp = _extract_metric(o_res, ("true_deal_delta_vp", "true_delta_vp_port", "true_vp_gain"), 0.0)
        spon_win_frac = _extract_metric(o_res, ("spon_win_frac", "es_strong_win_frac", "spon_selected_frac"), 0.0)
        standalone_wr = _extract_metric(
            o_res,
            ("standalone_es_wr", "step0_es_wr"),
            state.get("steps", {}).get("a2", {}).get("exit_masked", {}).get("wr", 0.5),
        )
        unmasked_spon2 = float(
            _extract_metric(
                o_res,
                ("unmasked_up_sponsors",),
                state.get("steps", {}).get("a2", {}).get("exit_unmasked", {}).get("up_sponsors", 1.0),
            )
            or 0.0
        )
        assert delta_vp_port is not None and p_val is not None and standalone_wr is not None

        if delta_vp_port < 0.5 or standalone_wr < 0.40:
            verdict = "HARD_STOP"
        elif (
            delta_vp_port >= 1.5
            and p_val < 0.05
            and (true_vp is None or true_vp > 0.0)
            and (spon_win_frac is None or spon_win_frac >= 0.20)
            and unmasked_spon2 >= 0.70
        ):
            verdict = "GO_TO_STAGE_B"
        else:
            verdict = "CONDITIONAL_PIVOT"

        state["steps"]["oracle"] = {
            "status": "PASS",
            "verdict": verdict,
            "delta_vp_port": round(delta_vp_port, 4),
            "p_value": round(p_val, 6),
            "true_deal_delta_vp": None if true_vp is None else round(true_vp, 4),
            "spon_win_frac": None if spon_win_frac is None else round(spon_win_frac, 4),
            "standalone_es_wr": round(standalone_wr, 4),
            "unmasked_up_sponsors": round(unmasked_spon2, 4),
            "summary_path": str(oracle_json),
        }
        state["status"] = f"COMPLETE_{verdict}"
        _write_state_and_backup_manifest(out_dir, state)
        print(
            f"\n[TRACK4 DAY 2 ORACLE GATE COMPLETE] VERDICT={verdict} | "
            f"delta_VP_port={delta_vp_port:+.2f} (p={p_val:.4f}) | true_deal={true_vp} | "
            f"standalone_WR={standalone_wr*100:.1f}% | unmasked_SponII={unmasked_spon2*100:.1f}%",
            flush=True,
        )
        return

    state["status"] = "COMPLETE"
    _write_state_and_backup_manifest(out_dir, state)
    print(f"[TRACK4 PIPELINE COMPLETE] state saved to {state_path}", flush=True)


if __name__ == "__main__":
    main()
