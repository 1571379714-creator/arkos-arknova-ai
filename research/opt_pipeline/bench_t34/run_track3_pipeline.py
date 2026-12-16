#!/usr/bin/env python3
"""Dedicated Colab L4 Day 1 End-to-End Orchestrator for Track #3 (`G2d` Lock -> `Vrank-M4` Pilot -> Full -> Dev Gate).

Executes the complete Day 1 Track #3 pipeline on Dedicated Colab L4 (`24 GiB`, `--threads 8`) or
fallback Shared A100 (`--shared-a100 --threads 6`) with strict seed isolation, resumable state,
2-hour backup manifest emission (`backup_manifest.json`), and `T+21h` launch / `T+23h` pull cutoffs.

Hard Guardrails:
  - Strictly Dev `20261300` & collection seeds `20310000+` ONLY — refuses reserved holdout seeds
    `20261209`, `20261219`, `20262000` everywhere!
  - Strictly READ-ONLY on `/ema_3000M.pt`, `/content/arknova-rs`, `/content/oracle`.
  - Runs in isolated `PYTHONPATH=/content/research_opt/pylibs:/content/research_opt:/content/oracle`,
    `ARKNOVA_COOP_LOCK_DIR=/tmp/coop_locks_opt`, verifying `arknova_rs.__file__` under `pylibs/`.
  - Pitfall #6 guard: all search evaluation gates enforce `n_deals >= 25`.
  - NEVER launches a `> 2h` step past `T+21h00m`; freezes `backup_manifest.json` before `T+23h00m`.

Pipeline Steps:
  Step 0 (g2d)  : `G2d` (`mode=0 + pub_v2 + packed` vs `v4.1`, 50 deals = 100g Dev `20261300`, ~2.1h L4).
                  Auto-applies `#72` lock rule:
                    `WR >= 52.5% AND paired_vp >= +1.5` -> lock `terminal_anchor_mode=0`
                    else                                -> lock `terminal_anchor_mode=1`
  Step 1 (c1)   : `C1 Pilot` (`500g`, 2x250g shards, locked mode, seeds `20310000+`, ~2.0h L4) + offline
                  pilot gate (`delta_root_acc >= +1.5%`, `delta_sat_p08 <= +3.0%`, logs `aux_next_break_inc_me R²`).
                  Early-stops cleanly on FAIL to avoid wasting +6.0h on C2!
  Step 2 (c2)   : `C2 Full` (`+1,500g`, 6x250g shards -> 2,000g total, ~6.0h L4), updating `backup_manifest.json`
                  after every completed 250g shard.
  Step 3 (train): `train_vrank.py` full training & `L_diff` vs `L_rank_bce` offline ablation (<0.5h L4),
                  enforcing `ΔP(|V|>=0.8) <= +3.0%`, `max_policy_weight_diff == 0.0`, `v_obs_priv_leak == 0.0`.
  Step 4 (eval) : Dev `20261300` 100g (50 paired deals) `Gen4_Titan` Gate (`Vrank-M4` vs unmodified `M4 3B`,
                  ~2.1h L4): Hard GO criterion `paired_vp >= +2.0 VP AND p < 0.05`, latency `<= 1.03x`, `fail=0, trunc=0`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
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
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")

# Exact Gen4_Titan champion preset (`verify_track1.py:48-90`)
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wilson_ci95(wins: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, wins / n))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _two_sided_normal_p(t_val: float) -> float:
    return float(math.erfc(abs(t_val) / math.sqrt(2.0)))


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


def _find_track3_script(filename: str) -> Path:
    candidates = [
        STAGE_OPT_ROOT / "track3_vrank" / filename,
        Path(__file__).resolve().parent.parent / "track3_vrank" / filename,
        RS_ROOT / "python" / "vrank" / filename,
        RS_ROOT / "python" / "search" / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate Track #3 script '{filename}' in {[str(x) for x in candidates]}")


def _find_run_macro_bench() -> Path:
    candidates = [
        RS_ROOT / "python" / "search" / "run_macro_bench.py",
        RS_ROOT / "python" / "bench" / "run_macro_bench.py",
        RS_ROOT / "python" / "eval" / "run_macro_bench.py",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate run_macro_bench.py in {[str(x) for x in candidates]}")


def _probe_cli_flags(script: Path, env: dict[str, str]) -> set[str]:
    out = subprocess.check_output([sys.executable, str(script), "--help"], env=env, text=True, stderr=subprocess.STDOUT)
    flags: set[str] = set()
    for tok in out.split():
        if tok.startswith("--"):
            flags.add(tok.rstrip(",)[]"))
    return flags


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str], log_file: Path | None = None) -> str:
    print(f"\n[TRACK3 CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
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
        print(f"[TRACK3 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Track #3 step failed: {desc} (rc={proc.returncode})")
    print(f"[TRACK3 OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _runtime_elapsed_hours(state: dict[str, Any]) -> float:
    return (time.time() - float(state["runtime_start_epoch"])) / 3600.0


def _check_launch_window(state: dict[str, Any], *, step_name: str, est_hours: float, launch_cutoff_h: float, pull_cutoff_h: float) -> bool:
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
            f"for '{step_name}'. Pausing cleanly before cutoff so backup pull completes safely!",
            flush=True,
        )
        return False
    return True


def _write_state_and_backup_manifest(out_dir: Path, state: dict[str, Any]) -> Path:
    """Atomically persist `pipeline_state.json` and 2-hour `backup_manifest.json` (compatible with bootstrap pull)."""
    state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["runtime_elapsed_h"] = round(_runtime_elapsed_hours(state), 3)
    state_path = out_dir / "pipeline_state.json"
    tmp_s = out_dir / ".pipeline_state.json.tmp"
    tmp_s.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_s, state_path)

    artifacts: list[dict[str, Any]] = []
    # Collect all durable JSONs, logs, completed .npz shards, and trained .pt checkpoints under out_dir
    durable_suffixes = {".json", ".log", ".jsonl", ".npz", ".pt"}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name == "backup_manifest.json":
            continue
        if p.suffix.lower() not in durable_suffixes:
            continue
        rel = p.relative_to(out_dir).as_posix()
        artifacts.append({
            "remote_path": p.resolve().as_posix().lstrip("/"),
            "local_rel": f"track3_day1/{rel}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "pipeline": "track3_day1_vrank_m4",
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


# ---------------------------------------------------------------------------
# Internal Child: Step 0 G2d (`mode=0 + pub_v2 + packed` vs `v4.1`, 100g Dev 20261300)
# ---------------------------------------------------------------------------


def _run_g2d_child(
    ckpt_path: str,
    deals: int,
    dev_seed: int,
    threads: int,
    out_json: Path,
    shared_a100: bool,
    cuda_graph_policy: bool = False,
) -> None:
    for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import inspect
    import torch
    import arknova_rs

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL: arknova_rs loaded from {so_path}, expected under {PYLIBS_ROOT}!"
    )
    _assert_safe_seed(dev_seed, "G2d")
    assert deals >= 25, f"Pitfall #6 violation: G2d deals={deals} < 25!"

    bench_script = _find_run_macro_bench()
    spec = importlib.util.spec_from_file_location("t3_g2d_run_macro_bench", str(bench_script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    post_so = Path(sys.modules["arknova_rs"].__file__).resolve().as_posix()
    assert post_so.startswith(PYLIBS_ROOT.resolve().as_posix()), f"ISOLATION FAIL post-exec_module: {post_so}"

    from python.ppo.eval_ladder import load_any_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None

    spec_a = dict(GEN4_TITAN_BASE)
    spec_a.update({"terminal_anchor_mode": 0, "use_public_info_v2": True, "use_packed_obs": True})
    spec_b = dict(GEN4_TITAN_BASE)
    spec_b.update({"terminal_anchor_mode": 0, "use_public_info_v2": False, "use_packed_obs": False})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    h2h_kw: dict[str, Any] = {
        "spec_a": spec_a,
        "spec_b": spec_b,
        "n_deals": deals,
        "seed_base": dev_seed,
        "num_threads": threads,
        "max_batch_size": 2048,
        "a_obs_value": False,
        "b_obs_value": False,
        "map_pool": list(ALL_10_MAPS),
    }
    if cuda_graph_policy:
        sig_params = inspect.signature(mod.run_macro_h2h).parameters
        for kw_name in ("cuda_graph_policy", "use_cuda_graph_policy", "use_cuda_graphs"):
            if kw_name in sig_params:
                h2h_kw[kw_name] = True
                break
    res = mod.run_macro_h2h(
        "G2d_M4_3B_10map_v42_m0_pubv2_packed_vs_v41",
        model,
        kind,
        model,
        kind,
        device,
        **h2h_kw,
    )
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    vram_cap = 28.0 if shared_a100 else 20.0
    assert int(res.get("failed", 0)) == 0 and int(res.get("truncated", 0)) == 0, (
        f"G2d FAIL: failed={res.get('failed')} truncated={res.get('truncated')}"
    )
    assert peak_gb <= vram_cap, f"G2d VRAM guardrail exceeded: {peak_gb:.2f} GiB > {vram_cap} GiB"

    # Compute exact Iron Law #5 stats & apply `#72` lock rule
    n_games = int(res.get("n_games", res.get("games", deals * 2)))
    wr = float(res.get("win_rate", res.get("wr", 0.5)))
    if "wr_ci95_lo" in res and "wr_ci95_hi" in res:
        ci_lo, ci_hi = float(res["wr_ci95_lo"]), float(res["wr_ci95_hi"])
    else:
        ci_lo, ci_hi = _wilson_ci95(wr * n_games, n_games)
    paired_vp = float(res.get("paired_vp", res.get("avg_vp_diff", 0.0)))
    paired_se = float(res.get("se_vp", res.get("paired_se", res.get("vp_diff_se", 0.0))))
    t_stat = float(res.get("t_vp", res.get("paired_t", paired_vp / paired_se if paired_se > 1e-9 else 0.0)))
    p_val = float(res.get("p_vp", res.get("p_value", res.get("paired_p", _two_sided_normal_p(t_stat)))))

    # `#72` Red-Team-2 Lock Rule: WR >= 52.5% AND paired_vp >= +1.5 -> lock mode=0; else lock mode=1!
    locked_mode = 0 if (wr >= 0.525 and paired_vp >= 1.5) else 1
    out_payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "peak_vram_gb": round(peak_gb, 3),
        "wr": round(wr, 5),
        "wr_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "paired_vp": round(paired_vp, 4),
        "paired_se": round(paired_se, 4),
        "paired_t": round(t_stat, 4),
        "paired_p": round(p_val, 6),
        "has_per_game_margins": bool("per_game_margins" in res and len(res["per_game_margins"]) == n_games),
        "lock_rule": "#72 (WR >= 52.5% AND paired_vp >= +1.5 -> mode=0, else mode=1)",
        "locked_terminal_anchor_mode": locked_mode,
        "raw_result": res,
    }
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[STEP 0 G2d DONE] WR={wr*100:.2f}% [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%] | "
        f"paired_VP={paired_vp:+.2f} ± {paired_se:.2f} (t={t_stat:+.2f}, p={p_val:.4f}) | "
        f"LOCKED terminal_anchor_mode={locked_mode}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Helpers to Read Offline / Online Metrics Cleanly Across Flexible JSON Layouts
# ---------------------------------------------------------------------------


def _extract_metric(obj: dict[str, Any], keys: tuple[str, ...], default: float | None = None) -> float | None:
    for k in keys:
        if k in obj and obj[k] is not None:
            return float(obj[k])
    for sub_k in ("best_arm", "best", "winner", "summary", "metrics", "offline_metrics", "gate"):
        sub = obj.get(sub_k)
        if isinstance(sub, dict):
            v = _extract_metric(sub, keys, None)
            if v is not None:
                return v
    return default


def _build_collect_cmd(
    script: Path,
    flags: set[str],
    *,
    ckpt: str,
    out_dir: Path,
    stage: str,
    cumulative_games: int,
    shard_games: int,
    seed_base: int,
    locked_mode: int,
    threads: int,
    k_pair: int,
    cuda_graph_policy: bool = False,
) -> list[str]:
    cmd = [
        sys.executable, str(script),
        "--ckpt", ckpt,
        "--out-dir", str(out_dir),
        "--stage", stage,
        "--n-games", str(cumulative_games),
        "--shard-games", str(shard_games),
        "--seed-base", str(seed_base),
        "--terminal-anchor-mode", str(locked_mode),
        "--k-pair", str(k_pair),
        "--num-threads", str(threads),
        "--resume",
    ]
    if "--map-pool" in flags:
        cmd.extend(["--map-pool", "10maps"])
    if cuda_graph_policy and "--cuda-graph-policy" in flags:
        cmd.append("--cuda-graph-policy")
    return cmd


def _build_train_vrank_cmd(
    script: Path,
    flags: set[str],
    *,
    ckpt: str,
    vobs_ckpt: str,
    data_dir: Path,
    out_dir: Path,
    pilot: bool,
) -> list[str]:
    # Prefer M4 3B + V_obs checkpoint (frozen_drift==0.0) so train_vrank trains BOTH vrank_world & vrank_obs!
    base = vobs_ckpt if (vobs_ckpt and Path(vobs_ckpt).is_file()) else ckpt
    cmd = [
        sys.executable, str(script),
        "--base-ckpt", base,
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
    ]
    if "--run-ablations" in flags:
        cmd.append("--run-ablations")
    if not pilot and "--full-grid" in flags:
        cmd.append("--full-grid")
    return cmd


def _build_eval_vrank_cmd(
    script: Path,
    flags: set[str],
    *,
    base_ckpt: str,
    vrank_ckpt: str,
    out_json: Path,
    dev_seed: int,
    deals: int,
    locked_mode: int,
    threads: int,
    run_vobs_sanity: bool = True,
    cuda_graph_policy: bool = False,
) -> list[str]:
    cmd = [
        sys.executable, str(script),
        "--vrank-ckpt", vrank_ckpt,
        "--out-json", str(out_json),
        "--seed-base", str(dev_seed),
        "--n-deals", str(deals),
        "--terminal-anchor-mode", str(locked_mode),
        "--map-pool", "10maps",
        "--num-threads", str(threads),
    ]
    if base_ckpt and "--base-ckpt" in flags:
        cmd.extend(["--base-ckpt", base_ckpt])
    if run_vobs_sanity and "--run-vobs-sanity" in flags:
        cmd.append("--run-vobs-sanity")
    if cuda_graph_policy and "--cuda-graph-policy" in flags:
        cmd.append("--cuda-graph-policy")
    return cmd


def _find_json_summary(search_dir: Path, preferred_names: tuple[str, ...]) -> Path:
    for name in preferred_names:
        p = search_dir / name
        if p.is_file():
            return p
    cands = sorted(search_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No JSON summary emitted under {search_dir}!")
    return cands[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Dedicated L4 Day 1 Track #3 End-to-End Orchestrator.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt", help="Read-only base M4 3B checkpoint")
    ap.add_argument(
        "--vobs-ckpt",
        type=str,
        default="/content/research_opt_runs/ckpts/ema_3000M_vobs_dev.pt",
        help="Track #2 Dev V_obs checkpoint (read-only)",
    )
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/track3_day1")
    ap.add_argument("--threads", type=int, default=8, help="8 on exclusive L4; <=6 on --shared-a100")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--collect-seed-base", type=int, default=20310000)
    ap.add_argument("--g2d-deals", type=int, default=50, help="G2d paired deals (50 = 100g, >= 25)")
    ap.add_argument("--eval-deals", type=int, default=50, help="Dev Vrank Gen4_Titan paired deals (50 = 100g, >= 25)")
    ap.add_argument("--c1-games", type=int, default=500, help="C1 pilot total games")
    ap.add_argument("--c2-games", type=int, default=1500, help="C2 additional games (250g/shard)")
    ap.add_argument("--shard-games", type=int, default=250, help="Games per C1/C2 shard")
    ap.add_argument("--k-pair", type=int, default=4, help="Fresh CRN worlds per captured close decision")
    ap.add_argument("--override-locked-mode", type=int, default=-1, choices=[-1, 0, 1], help="Skip G2d & force mode")
    ap.add_argument("--steps", type=str, default="g2d,c1,c2,train,eval", help="Comma-separated steps to run")
    ap.add_argument("--resume", action="store_true", default=False, help="Resume from existing pipeline_state.json")
    ap.add_argument("--allow-c1-fail", action="store_true", default=False, help="Continue C2 even if C1 pilot fails")
    ap.add_argument("--runtime-start-epoch", type=float, default=0.0, help="Unix epoch when Colab L4 VM booted")
    ap.add_argument("--launch-cutoff-h", type=float, default=21.0, help="Refuse launching >2h stages past T+21h")
    ap.add_argument("--pull-cutoff-h", type=float, default=23.0, help="Hard pull cutoff T+23h")
    ap.add_argument(
        "--cuda-graph-policy",
        action="store_true",
        default=False,
        help="Opt-in T1-1 Static-Bucketed CUDA Graphs on _encode_state + policy_trunk (default OFF)",
    )
    # Internal subprocess mode for Step 0 G2d
    ap.add_argument("--_internal-g2d", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    if args._internal_g2d:
        _run_g2d_child(
            args.ckpt,
            args.g2d_deals,
            args.dev_seed,
            args.threads,
            Path(args._internal_out),
            args.shared_a100,
            cuda_graph_policy=args.cuda_graph_policy,
        )
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    _assert_safe_seed(args.dev_seed, "dev_seed")
    _assert_safe_seed(args.collect_seed_base, "collect_seed_base")
    assert args.g2d_deals >= 25 and args.eval_deals >= 25, "Pitfall #6 violation: deals < 25!"
    assert args.collect_seed_base >= 20300000, "Collection seeds must be >= 20300000 (disjoint from Dev/Holdout)!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "pipeline_state.json"
    if args.resume and state_path.is_file():
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[TRACK3 RESUME] Loaded {state_path} (elapsed={_runtime_elapsed_hours(state):.2f}h)", flush=True)
    else:
        state = {
            "pipeline": "track3_day1_vrank_m4",
            "runtime_start_epoch": args.runtime_start_epoch if args.runtime_start_epoch > 0 else time.time(),
            "ckpt": args.ckpt,
            "vobs_ckpt": args.vobs_ckpt,
            "dev_seed": args.dev_seed,
            "collect_seed_base": args.collect_seed_base,
            "threads": args.threads,
            "shared_a100": args.shared_a100,
            "locked_terminal_anchor_mode": None if args.override_locked_mode < 0 else int(args.override_locked_mode),
            "completed_shards": [],
            "steps": {},
            "status": "RUNNING",
        }
    if args.override_locked_mode >= 0:
        state["locked_terminal_anchor_mode"] = int(args.override_locked_mode)

    env = _build_env(threads=args.threads, shared_a100=args.shared_a100)
    steps_req = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # ---- STEP 0: G2d Lock Rule ----
    if "g2d" in steps_req and state["steps"].get("g2d", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="G2d", est_hours=2.2, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        g2d_json = out_dir / "g2d_summary.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-g2d",
                "--ckpt", args.ckpt,
                "--g2d-deals", str(args.g2d_deals),
                "--dev-seed", str(args.dev_seed),
                "--threads", str(args.threads),
                *(["--shared-a100"] if args.shared_a100 else []),
                *(["--cuda-graph-policy"] if args.cuda_graph_policy else []),
                "--_internal-out", str(g2d_json),
            ],
            desc="Step 0: G2d (mode=0 + pub_v2 + packed vs v4.1, Dev 20261300)",
            env=env,
            log_file=out_dir / "step0_g2d.log",
        )
        g2d_res = json.loads(g2d_json.read_text(encoding="utf-8"))
        state["locked_terminal_anchor_mode"] = int(g2d_res["locked_terminal_anchor_mode"])
        state["steps"]["g2d"] = {
            "status": "PASS",
            "wr": g2d_res["wr"],
            "wr_ci95": g2d_res["wr_ci95"],
            "paired_vp": g2d_res["paired_vp"],
            "paired_se": g2d_res["paired_se"],
            "paired_p": g2d_res["paired_p"],
            "locked_terminal_anchor_mode": state["locked_terminal_anchor_mode"],
            "summary_path": str(g2d_json),
        }
        _write_state_and_backup_manifest(out_dir, state)

    locked_mode = state.get("locked_terminal_anchor_mode")
    if locked_mode is None:
        locked_mode = 1
        state["locked_terminal_anchor_mode"] = locked_mode
        print("[TRACK3 WARN] No G2d result found; defaulting locked_terminal_anchor_mode=1.", flush=True)

    # ---- STEP 1: C1 Pilot (500g) + Offline Pilot Gate ----
    if "c1" in steps_req and state["steps"].get("c1", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="C1 Pilot", est_hours=2.1, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        collect_script = _find_track3_script("collect_vrank_data.py")
        collect_flags = _probe_cli_flags(collect_script, env)
        n_c1_shards = max(1, math.ceil(args.c1_games / args.shard_games))
        for s_idx in range(n_c1_shards):
            cum_games = min(args.c1_games, (s_idx + 1) * args.shard_games)
            tag = f"c1_shard_{s_idx:02d}"
            if tag in state["completed_shards"] and (shards_dir / f"vrank_shard_{s_idx:04d}.npz").is_file():
                continue
            cmd = _build_collect_cmd(
                collect_script,
                collect_flags,
                ckpt=args.ckpt,
                out_dir=shards_dir,
                stage="c1",
                cumulative_games=cum_games,
                shard_games=args.shard_games,
                seed_base=args.collect_seed_base,
                locked_mode=locked_mode,
                threads=args.threads,
                k_pair=args.k_pair,
                cuda_graph_policy=args.cuda_graph_policy,
            )
            _run_cmd(
                cmd,
                desc=f"Step 1 ({tag}): collect cumulative {cum_games}g/{args.c1_games}g (mode={locked_mode})",
                env=env,
                log_file=out_dir / f"{tag}.log",
            )
            if tag not in state["completed_shards"]:
                state["completed_shards"].append(tag)
            _write_state_and_backup_manifest(out_dir, state)

        # Offline C1 Pilot Gate
        train_script = _find_track3_script("train_vrank.py")
        train_flags = _probe_cli_flags(train_script, env)
        c1_train_dir = out_dir / "c1_pilot_train"
        c1_train_dir.mkdir(parents=True, exist_ok=True)
        t_cmd = _build_train_vrank_cmd(
            train_script,
            train_flags,
            ckpt=args.ckpt,
            vobs_ckpt=args.vobs_ckpt,
            data_dir=shards_dir,
            out_dir=c1_train_dir,
            pilot=True,
        )
        _run_cmd(t_cmd, desc="Step 1b: C1 Pilot Offline Gate (train_vrank.py)", env=env, log_file=out_dir / "step1_c1_pilot_train.log")
        c1_sum_path = _find_json_summary(c1_train_dir, ("train_vrank_summary.json", "pilot_summary.json", "summary.json"))
        c1_sum = json.loads(c1_sum_path.read_text(encoding="utf-8"))
        wm = c1_sum.get("winner_world_metrics") if isinstance(c1_sum.get("winner_world_metrics"), dict) else c1_sum

        delta_root_acc = _extract_metric(
            wm, ("delta_root_acc", "root_acc_gain", "val_delta_root_acc"), 0.0
        )
        delta_sat = _extract_metric(
            wm, ("delta_sat_p_ge_08", "delta_sat_p08", "delta_p_sat_08"), 0.0
        )
        aux_r2_d = wm.get("aux_r2") if isinstance(wm.get("aux_r2"), dict) else {}
        aux_inc_r2 = (
            float(aux_r2_d["next_break_inc_me"])
            if "next_break_inc_me" in aux_r2_d and aux_r2_d["next_break_inc_me"] is not None
            else _extract_metric(c1_sum, ("aux_next_break_inc_me_r2", "next_break_inc_me_r2"), None)
        )
        assert delta_root_acc is not None and delta_sat is not None
        if "gate_t3_0_pass" in c1_sum:
            c1_pass = bool(c1_sum["gate_t3_0_pass"])
        else:
            c1_pass = (delta_root_acc >= 0.015) and (delta_sat <= 0.030)
        v2_sidecar_triggered = bool(
            c1_sum.get("v2_sidecar_recommended", (aux_inc_r2 is not None) and (aux_inc_r2 < 0.85))
        )

        state["steps"]["c1"] = {
            "status": "PASS" if c1_pass else "FAIL_EARLY_STOP",
            "delta_root_acc": round(delta_root_acc, 5),
            "delta_sat_p08": round(delta_sat, 5),
            "aux_next_break_inc_me_r2": None if aux_inc_r2 is None else round(aux_inc_r2, 4),
            "v2_sidecar_triggered": v2_sidecar_triggered,
            "summary_path": str(c1_sum_path),
        }
        print(
            f"[STEP 1 C1 PILOT GATE] {'PASS' if c1_pass else 'FAIL'} | "
            f"delta_root_acc={delta_root_acc*100:+.2f}% (need >=+1.50%) | "
            f"delta_sat_p08={delta_sat*100:+.2f}% (need <=+3.00%) | "
            f"aux_next_break_inc_me_R2={aux_inc_r2} (v2_trigger={v2_sidecar_triggered})",
            flush=True,
        )
        if not c1_pass and not args.allow_c1_fail:
            state["status"] = "STOPPED_AT_C1_PILOT"
            _write_state_and_backup_manifest(out_dir, state)
            print("[TRACK3 EARLY STOP] C1 Pilot failed threshold; halting cleanly before C2 Full.", flush=True)
            return
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 2: C2 Full (+1,500g, sharded 250g/shard) ----
    if "c2" in steps_req and state["steps"].get("c2", {}).get("status") != "PASS":
        collect_script = _find_track3_script("collect_vrank_data.py")
        collect_flags = _probe_cli_flags(collect_script, env)
        c1_shard_offset = max(1, math.ceil(args.c1_games / args.shard_games))
        n_c2_shards = max(1, math.ceil(args.c2_games / args.shard_games))
        total_target_games = args.c1_games + args.c2_games
        for k in range(n_c2_shards):
            s_idx = c1_shard_offset + k
            cum_games = min(total_target_games, args.c1_games + (k + 1) * args.shard_games)
            tag = f"c2_shard_{s_idx:02d}"
            if tag in state["completed_shards"] and (shards_dir / f"vrank_shard_{s_idx:04d}.npz").is_file():
                continue
            if not _check_launch_window(
                state, step_name=tag, est_hours=1.1, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
            ):
                state["status"] = "PAUSED_FOR_RENEWAL"
                _write_state_and_backup_manifest(out_dir, state)
                return
            cmd = _build_collect_cmd(
                collect_script,
                collect_flags,
                ckpt=args.ckpt,
                out_dir=shards_dir,
                stage="c2",
                cumulative_games=cum_games,
                shard_games=args.shard_games,
                seed_base=args.collect_seed_base,
                locked_mode=locked_mode,
                threads=args.threads,
                k_pair=args.k_pair,
                cuda_graph_policy=args.cuda_graph_policy,
            )
            _run_cmd(
                cmd,
                desc=f"Step 2 ({tag}): collect cumulative {cum_games}g/{total_target_games}g (mode={locked_mode})",
                env=env,
                log_file=out_dir / f"{tag}.log",
            )
            if tag not in state["completed_shards"]:
                state["completed_shards"].append(tag)
            _write_state_and_backup_manifest(out_dir, state)
        state["steps"]["c2"] = {"status": "PASS", "total_shards_completed": len(state["completed_shards"])}
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 3: Full Vrank Training & L_diff vs L_rank_bce Ablation ----
    if "train" in steps_req and state["steps"].get("train", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="train_vrank", est_hours=0.8, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        train_script = _find_track3_script("train_vrank.py")
        train_flags = _probe_cli_flags(train_script, env)
        full_train_dir = out_dir / "vrank_full_train"
        full_train_dir.mkdir(parents=True, exist_ok=True)
        t_cmd = _build_train_vrank_cmd(
            train_script,
            train_flags,
            ckpt=args.ckpt,
            vobs_ckpt=args.vobs_ckpt,
            data_dir=shards_dir,
            out_dir=full_train_dir,
            pilot=False,
        )
        _run_cmd(t_cmd, desc="Step 3: Full train_vrank.py (L_diff vs L_rank_bce ablation)", env=env, log_file=out_dir / "step3_train_vrank.log")
        tr_sum_path = _find_json_summary(full_train_dir, ("train_vrank_summary.json", "ablation_summary.json", "summary.json"))
        tr_sum = json.loads(tr_sum_path.read_text(encoding="utf-8"))

        # Locate winning trained Vrank checkpoint
        best_ckpt = str(tr_sum.get("out_ckpt") or tr_sum.get("best_ckpt") or tr_sum.get("output_ckpt") or "")
        if not best_ckpt or not Path(best_ckpt).is_file():
            pts = sorted(full_train_dir.glob("*vrank*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            if not pts:
                pts = sorted(full_train_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            assert pts, f"Step 3 FAIL: train_vrank.py emitted no .pt checkpoint under {full_train_dir}!"
            best_ckpt = str(pts[0])

        safety_d = tr_sum.get("safety_checks") if isinstance(tr_sum.get("safety_checks"), dict) else tr_sum
        wm_full = tr_sum.get("winner_world_metrics") if isinstance(tr_sum.get("winner_world_metrics"), dict) else tr_sum
        pol_drift = _extract_metric(safety_d, ("max_policy_weight_diff",), 0.0)
        vobs_leak = _extract_metric(safety_d, ("v_obs_priv_leak",), 0.0)
        assert pol_drift == 0.0, f"Step 3 SAFETY FAIL: max_policy_weight_diff={pol_drift} != 0.0!"
        assert vobs_leak == 0.0, f"Step 3 SAFETY FAIL: v_obs_priv_leak={vobs_leak} != 0.0!"

        state["best_vrank_ckpt"] = best_ckpt
        state["steps"]["train"] = {
            "status": "PASS",
            "winner_arm": tr_sum.get("winner_arm"),
            "gate_t3_1_pass": tr_sum.get("gate_t3_1_pass"),
            "best_vrank_ckpt": best_ckpt,
            "summary_path": str(tr_sum_path),
            "delta_root_acc": _extract_metric(wm_full, ("delta_root_acc", "root_acc_gain"), None),
            "delta_sat_p_ge_08": _extract_metric(wm_full, ("delta_sat_p_ge_08", "delta_sat_p08"), None),
            "max_policy_weight_diff": pol_drift,
            "v_obs_priv_leak": vobs_leak,
        }
        _write_state_and_backup_manifest(out_dir, state)

    # ---- STEP 4: Dev 20261300 100g Gen4_Titan Online Gate ----
    if "eval" in steps_req and state["steps"].get("eval", {}).get("status") != "PASS":
        if not _check_launch_window(
            state, step_name="Dev 100g Gen4_Titan Gate", est_hours=2.2, launch_cutoff_h=args.launch_cutoff_h, pull_cutoff_h=args.pull_cutoff_h
        ):
            state["status"] = "PAUSED_FOR_RENEWAL"
            _write_state_and_backup_manifest(out_dir, state)
            return
        vrank_ckpt = state.get("best_vrank_ckpt", "")
        assert vrank_ckpt and Path(vrank_ckpt).is_file(), f"Step 4 FAIL: missing best_vrank_ckpt={vrank_ckpt!r}!"
        eval_script = _find_track3_script("eval_vrank.py")
        eval_flags = _probe_cli_flags(eval_script, env)
        eval_dir = out_dir / "dev_eval_100g"
        eval_dir.mkdir(parents=True, exist_ok=True)
        ev_sum_path = eval_dir / "eval_vrank_summary.json"
        # Use single-checkpoint toggle (apply_vrank_a=True vs apply_vrank_b=False) when vrank_ckpt includes V_obs
        e_cmd = _build_eval_vrank_cmd(
            eval_script,
            eval_flags,
            base_ckpt="",
            vrank_ckpt=vrank_ckpt,
            out_json=ev_sum_path,
            dev_seed=args.dev_seed,
            deals=args.eval_deals,
            locked_mode=locked_mode,
            threads=args.threads,
            run_vobs_sanity=True,
            cuda_graph_policy=args.cuda_graph_policy,
        )
        _run_cmd(e_cmd, desc="Step 4: Dev 20261300 100g Gen4_Titan Gate (eval_vrank.py)", env=env, log_file=out_dir / "step4_eval_vrank.log")
        ev_sum = json.loads(ev_sum_path.read_text(encoding="utf-8"))
        wh2h = ev_sum.get("world_h2h") if isinstance(ev_sum.get("world_h2h"), dict) else ev_sum

        paired_vp = _extract_metric(wh2h, ("paired_vp", "vp_margin", "avg_vp_diff"), 0.0)
        paired_p = _extract_metric(wh2h, ("p_vp", "p_value", "paired_p", "p"), 1.0)
        lat_ratio = _extract_metric(wh2h, ("gpu_latency_ratio_a_over_b", "latency_ratio", "s_per_game_ratio"), 1.0)
        failed = int(_extract_metric(wh2h, ("failed",), 0.0) or 0)
        trunc = int(_extract_metric(wh2h, ("truncated",), 0.0) or 0)
        assert paired_vp is not None and paired_p is not None and lat_ratio is not None

        go_pass = (failed == 0) and (trunc == 0) and (paired_vp >= 2.0) and (paired_p < 0.05) and (lat_ratio <= 1.03)
        verdict = "GO_HOLDOUT_ELIGIBLE" if go_pass else "HARD_STOP_NO_SHIP"
        state["steps"]["eval"] = {
            "status": "PASS",
            "verdict": verdict,
            "paired_vp": round(paired_vp, 4),
            "paired_p": round(paired_p, 6),
            "latency_ratio": round(lat_ratio, 4),
            "failed": failed,
            "truncated": trunc,
            "summary_path": str(ev_sum_path),
        }
        state["status"] = f"COMPLETE_{verdict}"
        _write_state_and_backup_manifest(out_dir, state)
        print(
            f"\n[TRACK3 DAY 1 COMPLETE] verdict={verdict} | paired_VP={paired_vp:+.2f} (p={paired_p:.4f}) | "
            f"latency_ratio={lat_ratio:.3f}x | fail={failed}, trunc={trunc}",
            flush=True,
        )
        return

    state["status"] = "COMPLETE"
    _write_state_and_backup_manifest(out_dir, state)
    print(f"[TRACK3 PIPELINE COMPLETE] state saved to {state_path}", flush=True)


if __name__ == "__main__":
    main()
