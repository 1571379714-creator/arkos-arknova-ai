#!/usr/bin/env python3
"""Arkos 2.0 Proposal B (`style_film_pol`) End-to-End Prototype Orchestrator & Falsification Gate (`plan5a`).

Tests whether explicit policy-side conditioning (`style_film_{pol,val,obs}`, `style_cond_dim=64`, `num_styles=3`)
eliminates the `-6.3 VP` shared-trunk pre-upgrade interference wall between Build II (`z=1`, `Map5A-Pro 1B`)
and Sponsors II (`z=2`, `forbid=build`, `E_S_A2`) with ZERO Rust rebuild and ZERO `model_ppo.py`/`buffers.py` edits!

Hard Safety & Anti-Dead-End Guardrails:
  - Strictly Dev `20261300` & disjoint train seeds (`20480000+` / `20490001+`) ONLY — refuses
    reserved holdout seeds `20261209`, `20261219`, `20262000` everywhere!
  - Strictly READ-ONLY on `/ema_3000M.pt`, `arkos_1.8_*.pt`, `E_S_A2`, `/content/arknova-rs`, `/content/oracle`.
  - Pitfall #1: Strictly enforces `--minibatch-size 2048` (refuses `4096`).
  - Pitfall #2: Zero reward shaping (`--use-inc-aux` self-supervised aux ONLY, `--inc-aux-pol-coef 0.0`).
  - Pitfall #3: Live `metrics.jsonl` `< 32%` WR circuit breaker (`audit.vs_opp_wins/vs_opp_games`,
    pre-seeded `lines_seen` & `prev_logged_upd`, `delta_upd` across `--log-every 5`).
  - Parent NEVER imports `arknova_rs`; isolated children assert `arknova_rs.__file__` resolves under `<rs_root>/pylibs/`.
  - All JSON artifacts written with `allow_nan=False`.
  - Reports BOTH `EF_game = mean_i((score_i + 114) / turns_i)` (paired `DeltaEF +/- SE`) AND
    `EF_ratio = (avg_vp + 114) / avg_turns` for BOTH seats in every matchup (`#219`).

Pipeline Steps (`--steps ub0,b0,b1,b2`):
  Step U-B0 (ub0): `< 20s` isolated unit gate verifying `style_film_{pol,val,obs}` zero-init identity,
                   `z=0` strict `0.0` ULP identity, `z=1 != z=2` forward separation, per-row mixed `style_id`,
                   `v_obs_priv_leak == 0.0`, finite `fp32+bf16` grads, `ExternalOpponentManager` `z=0` &
                   native `E_S_A2` `forbid=('build',)` isolation, and `slot_forbid_mask & 0x02` mapping.
  Step B0   (b0) : `~3-4m` Styled Dual-Teacher KL Warm-Start (`warmstart_w3_blend.py --style-cond-dim 64
                   --style-lr-mult 5.0`) on `plan5a` (`Map5A-Pro 1B` -> `z=1`, native `E_S_A2` -> `z=2`).
  Step B1   (b1) : `~65-70m` `115M` PPO on `plan5a` (`50% z=1 [Build/Free]` + `50% z=2 [forbid=build]` via
                   `--free5-p-drop1-start 0,0.5,0,0,0 --free5-p-drop1-end 0,0.5,0,0,0 --free5-curr-cond-dim 0
                   --style-from-forbid-build --style-cond-dim 64 --style-lr-mult 3.0`), preserving `style_film_*`.
  Step B2   (b2) : `~5m` Pre-Committed Red-Team Falsification Suite (`#219` Gates B-1, B-2, B-3) on Dev `20261300`
                   `plan5a` (`50d=100g`/arm + pre-upgrade `upg_cnt==0` `act_build` top-1 divergence).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RESERVED_SEED_RANGES = (
    (20261209, 20261218),
    (20261219, 20261299),
    (20262000, 20262399),
)


def _default_rs_root() -> Path:
    env_v = os.environ.get("ARKNOVA_RS_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    for cand in ("/content/opt_pipeline", "/content/research_opt"):
        if os.path.isdir(cand):
            return Path(cand)
    return Path("/content/research_opt")


def _default_oracle_root() -> Path:
    env_v = os.environ.get("ARKNOVA_ORACLE_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    return Path("/content/oracle")


def _default_stage_opt_root() -> Path:
    here = Path(__file__).resolve()
    if (here.parent.parent / "track4_free5").is_dir():
        return here.parent.parent
    for cand in ("/content/stage_opt", "/content/research_opt/stage_opt", str(here.parent.parent)):
        if os.path.isdir(cand):
            return Path(cand)
    return here.parent.parent


def _assert_safe_seed_range(seed_base: int, count: int, label: str) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(count)) - 1
    for r_lo, r_hi in RESERVED_SEED_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL ({label}): seed_base={lo} (range {lo}..{hi}) overlaps reserved holdout range {r_lo}..{r_hi}!"
            )


def _build_env(*, rs_root: Path, oracle_root: Path, threads: int, shared_a100: bool) -> dict[str, str]:
    env = os.environ.copy()
    pylibs = str(rs_root / "pylibs")
    py_parts = [pylibs, str(rs_root), str(oracle_root)]
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    env["ARKNOVA_RS_ROOT"] = str(rs_root)
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t_str = str(max(1, min(int(threads), 6 if shared_a100 else 12)))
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


def _find_script(rs_root: Path, stage_opt_root: Path, rel_dirs: tuple[str, ...], filename: str) -> Path:
    cands: list[Path] = []
    for rd in rel_dirs:
        cands.append(stage_opt_root / rd / filename)
        cands.append(rs_root / rd / filename)
        cands.append(rs_root / "python" / rd / filename)
    cands.append(rs_root / "python" / "ppo" / filename)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not find {filename} under {[str(c) for c in cands]}")


def _probe_cli_flags(script_path: Path, env: dict[str, str]) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-B", str(script_path), "--help"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    flags: set[str] = set()
    for tok in (proc.stdout or "").split():
        if tok.startswith("--"):
            flags.add(tok.rstrip(",)]"))
    return flags


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _runtime_elapsed_hours(state: dict[str, Any]) -> float:
    return (time.time() - float(state["runtime_start_epoch"])) / 3600.0


def _write_state_and_backup_manifest(out_dir: Path, state: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["runtime_elapsed_h"] = round(_runtime_elapsed_hours(state), 3)

    state_path = out_dir / "pipeline_state.json"
    tmp_state = state_path.with_suffix(".tmp")
    tmp_state.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
    tmp_state.replace(state_path)

    artifacts: list[dict[str, Any]] = []
    total_bytes = 0
    for ext in ("*.pt", "*.json", "*.jsonl"):
        for p in sorted(out_dir.rglob(ext)):
            if p.name.endswith(".tmp") or p.name == "backup_manifest.json":
                continue
            try:
                sz = int(p.stat().st_size)
                entry: dict[str, Any] = {
                    "rel_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                    "abs_path": str(p),
                    "bytes": sz,
                    "mtime_epoch": round(p.stat().st_mtime, 1),
                }
                if sz <= 250 * 1024 * 1024:
                    entry["sha256"] = _sha256_file(p)
                artifacts.append(entry)
                total_bytes += sz
            except OSError:
                continue

    manifest = {
        "schema": "arkos20_style_proto_backup_manifest_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "runtime_elapsed_h": state["runtime_elapsed_h"],
        "status": state.get("status", "RUNNING"),
        "artifact_count": len(artifacts),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "artifacts": artifacts,
    }
    man_path = out_dir / "backup_manifest.json"
    tmp_man = man_path.with_suffix(".tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    tmp_man.replace(man_path)
    print(
        f"[ARKOS20 BACKUP MANIFEST] {man_path} | artifacts={len(artifacts)} | "
        f"total={manifest['total_mb']:.2f} MB | elapsed={state['runtime_elapsed_h']:.2f}h",
        flush=True,
    )
    return man_path


def _run_cmd_simple(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path, log_file: Path | None = None) -> str:
    print(f"\n[ARKOS20 RUN] {desc}:\n  {' '.join(cmd)}", flush=True)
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
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-80:])
        print(f"[ARKOS20 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Step failed: {desc} (rc={proc.returncode})")
    print(f"[ARKOS20 OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout or ""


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
    manifest_every_s: float = 3600.0,
    circuit_breaker_wr: float | None = 0.32,
    circuit_breaker_updates: int = 40,
    warmup_updates_ignore: int = 48,
    pull_cutoff_h: float = 23.0,
) -> dict[str, Any]:
    """Run `train_ppo.py` with backup manifests, cutoff guard, and exact Pitfall #3 `<32%` WR breaker."""
    print(f"\n[ARKOS20 PPO] {desc}:\n  {' '.join(cmd)}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    t0 = time.perf_counter()
    last_manifest_t = t0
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
                print(f"[CUTOFF] Halting '{desc}' cleanly at T+{_runtime_elapsed_hours(state):.2f}h.", flush=True)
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
        print(f"[ARKOS20 PPO FAIL] {desc} (rc={rc}, {dt:.1f}s)\n--- LOG TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"PPO stage failed: {desc} (rc={rc})")
    print(f"[ARKOS20 PPO OK] {desc} (upd={last_upd}, dec={last_decisions:,}, last_wr={last_wr}, {dt:.1f}s)", flush=True)
    return {
        "status": "PASS",
        "elapsed_s": round(dt, 1),
        "last_update": last_upd,
        "last_decisions": last_decisions,
        "last_wr": last_wr,
    }


def _find_latest_ckpt(run_dir: Path) -> Path:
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


# ---------------------------------------------------------------------------
# Internal Child 1 (U-B0): `< 20s` Style-FiLM Pre-Flight Unit Gate
# ---------------------------------------------------------------------------


def _run_ub0_unit_child(
    rs_root: Path,
    oracle_root: Path,
    ckpt_pro5a: str,
    ckpt_es: str,
    map_name: str,
    style_cond_dim: int,
    threads: int,
    out_json: Path,
) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import torch
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.model_ppo import (
        FastArkNovaPPONet,
        load_ppo_checkpoint,
        sample_gumbel_max,
    )
    from python.ppo import train_ppo as train_ppo_mod

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    base_net, _ = load_ppo_checkpoint(ckpt_pro5a, torch.device("cpu"), use_ema=True)
    base_cfg = dict(base_net.cfg)
    base_net = base_net.to(device).eval()
    base_net.fixed_board_id = None

    s_cfg = dict(base_cfg)
    s_cfg["use_obs_value"] = True
    s_cfg["use_inc_aux"] = True
    s_cfg["style_cond_dim"] = int(style_cond_dim)
    s_cfg["num_styles"] = 3
    snet = FastArkNovaPPONet(**s_cfg).to(device).eval()
    snet.load_state_dict(base_net.state_dict(), strict=False)
    snet.fixed_board_id = None

    assert snet.style_emb is not None
    assert snet.style_film_pol is not None and snet.style_film_val is not None and snet.style_film_obs is not None
    for nm, mod in (("pol", snet.style_film_pol), ("val", snet.style_film_val), ("obs", snet.style_film_obs)):
        assert float(mod.weight.abs().max().item()) == 0.0, f"U-B0 FAIL: style_film_{nm}.weight not zero-init!"
        if mod.bias is not None:
            assert float(mod.bias.abs().max().item()) == 0.0, f"U-B0 FAIL: style_film_{nm}.bias not zero-init!"

    # Collect a real plan5a midgame batch + verify slot_forbid_mask & 0x02 50/50 split across Initial/Step/Bootstrap
    env = arknova_rs.PpoVecEnv(
        n_envs=32,
        base_seed=20489001,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=[map_name],
        curriculum_p_drop1=[0.0, 0.5, 0.0, 0.0, 0.0],
        curriculum_p_first_upg=[0.0] * 5,
        curriculum_p_w2_1w=0.0,
        curriculum_mirror_sp=False,
        emit_curriculum_meta=True,
    )
    buf = PinnedStagingBuffer(32, encoder_version=18, privileged=True, option_cap=65536, pin_memory=is_cuda)
    buf_boot = PinnedStagingBuffer(32, encoder_version=18, privileged=True, option_cap=1024, pin_memory=False)
    init_r = env.encode_initial_into(buf.rust_dict, None)
    n_l, m_l, pk_l = int(init_r[0]), int(init_r[1]), int(init_r[2])
    m_init = init_r[6]
    assert "slot_forbid_mask" in m_init
    boot_m = env.encode_all_for_bootstrap_into(buf_boot.rust_dict)[2]
    l_slots = np.asarray(m_init["learner_slots"], dtype=np.int64)
    assert np.array_equal(
        np.asarray(boot_m["slot_forbid_mask"], dtype=np.uint8)[l_slots],
        np.asarray(m_init["slot_forbid_mask"], dtype=np.uint8),
    ), "U-B0 FAIL: BootstrapMeta slot_forbid_mask != InitialEncodeMeta!"

    for _ in range(20):
        batch_g = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            lp_s, _, _ = base_net.forward_act(batch_g, pack_len=pk_l, need_value=False)
            acts_t, _, _ = sample_gumbel_max(lp_s, batch_g["owner"].long(), batch_g["counts"], greedy=False)
        sr = env.step_and_encode_into(acts_t.detach().cpu().numpy().astype(np.int32), buf.rust_dict)
        n_l, m_l, pk_l = int(sr[0]), int(sr[1]), int(sr[2])
        next_m = sr[6].get("next", sr[6])
        sf_u8 = np.asarray(next_m["slot_forbid_mask"], dtype=np.uint8)
        assert set(np.unique(sf_u8).tolist()) <= {0, 2}, f"U-B0 FAIL: unexpected slot_forbid_mask values {np.unique(sf_u8)}!"

    batch = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
    sf_t = torch.from_numpy(sf_u8).to(device)
    sid_from_mask = torch.where(
        (sf_t & 0x02) != 0,
        torch.full((n_l,), 2, dtype=torch.long, device=device),
        torch.full((n_l,), 1, dtype=torch.long, device=device),
    )
    if hasattr(train_ppo_mod, "_style_id_from_forbid_mask"):
        assert torch.equal(train_ppo_mod._style_id_from_forbid_mask(sf_t), sid_from_mask), (
            "U-B0 FAIL: train_ppo._style_id_from_forbid_mask mismatch!"
        )
    z0_t = torch.zeros(n_l, dtype=torch.long, device=device)
    z1_t = torch.ones(n_l, dtype=torch.long, device=device)
    z2_t = torch.full((n_l,), 2, dtype=torch.long, device=device)

    prev_m_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_c_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        # 1) Zero-init identity: z=0, z=1, z=2 all 0.0 ULP vs base_net!
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            lp_base, vw_base, _ = base_net.forward_act(batch, pack_len=pk_l, need_value=True)
            lp_z0_init, vw_z0_init, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=z0_t)
            lp_z1_init, vw_z1_init, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=z1_t)
            lp_z2_init, vw_z2_init, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=z2_t)
        zero_init_diff = float(
            max(
                (lp_base - lp_z0_init).abs().max().item(),
                (lp_base - lp_z1_init).abs().max().item(),
                (lp_base - lp_z2_init).abs().max().item(),
                (vw_base - vw_z1_init).abs().max().item(),
                (vw_base - vw_z2_init).abs().max().item(),
            )
        )
        assert zero_init_diff == 0.0, f"U-B0 FAIL: zero-init style_film drifted ({zero_init_diff})!"

        # 2) Perturb style_film_{pol,val,obs} + style_emb -> check z=0 0.0 ULP, z=1 != z=2, mixed tensor parity, v_obs_priv_leak==0.0!
        gen = torch.Generator(device=device).manual_seed(20489099)
        with torch.no_grad():
            snet.style_emb.weight.copy_(torch.randn(snet.style_emb.weight.shape, generator=gen, device=device) * 0.5)
            for mod in (snet.style_film_pol, snet.style_film_val, snet.style_film_obs):
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen, device=device) * 0.15)
                if mod.bias is not None:
                    mod.bias.copy_(torch.randn(mod.bias.shape, generator=gen, device=device) * 0.05)

        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            lp_z0, vw_z0, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=0)
            lp_z0_vec, _, _ = snet.forward_act(batch, pack_len=pk_l, need_value=False, style_id=z0_t)
            lp_z1, vw_z1, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=1)
            lp_z2, vw_z2, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=2)
            lp_mix, vw_mix, _ = snet.forward_act(batch, pack_len=pk_l, need_value=True, style_id=sid_from_mask)
            vo_z1, mo_z1 = snet.forward_value(batch, pack_len=pk_l, obs_only=True, style_id=1)
            vo_z2, mo_z2 = snet.forward_value(batch, pack_len=pk_l, obs_only=True, style_id=2)

            b_scr = {k: v.clone() for k, v in batch.items()}
            b_scr["priv_sets"] = torch.zeros_like(b_scr["priv_sets"])
            b_scr["priv_positions"] = torch.zeros_like(b_scr["priv_positions"])
            b_scr["priv_scalars"] = torch.randn_like(b_scr["priv_scalars"]) * 10.0
            vo_z2_scr, mo_z2_scr = snet.forward_value(b_scr, pack_len=pk_l, obs_only=True, style_id=2)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32

    z0_id_diff = float(max((lp_base - lp_z0).abs().max().item(), (lp_base - lp_z0_vec).abs().max().item(), (vw_base - vw_z0).abs().max().item()))
    pol_sep_z1_z2 = float((lp_z1 - lp_z2).abs().max().item())
    vw_sep_z1_z2 = float((vw_z1 - vw_z2).abs().max().item())
    vo_sep_z1_z2 = float((vo_z1 - vo_z2).abs().max().item())
    v_obs_priv_leak = float(max((vo_z2 - vo_z2_scr).abs().max().item(), (mo_z2 - mo_z2_scr).abs().max().item()))

    own_l = batch["owner"].long()
    exp_lp_mix = torch.where((sid_from_mask[own_l] == 2), lp_z2, lp_z1)
    exp_vw_mix = torch.where((sid_from_mask == 2), vw_z2, vw_z1)
    mix_parity_diff = float(max((lp_mix - exp_lp_mix).abs().max().item(), (vw_mix - exp_vw_mix).abs().max().item()))

    assert z0_id_diff == 0.0, f"U-B0 FAIL: z=0 leaked perturbed style_film ({z0_id_diff})!"
    assert pol_sep_z1_z2 > 1e-4, f"U-B0 FAIL: z=1 vs z=2 policy did not separate ({pol_sep_z1_z2})!"
    assert vw_sep_z1_z2 > 1e-4 and vo_sep_z1_z2 > 1e-4, f"U-B0 FAIL: value heads did not separate (vw={vw_sep_z1_z2}, vo={vo_sep_z1_z2})!"
    assert mix_parity_diff <= 1e-5, f"U-B0 FAIL: mixed per-row style_id mismatch ({mix_parity_diff})!"
    assert v_obs_priv_leak == 0.0, f"U-B0 FAIL: V_obs leaked priv_* under style_id=2 ({v_obs_priv_leak})!"

    # 3) Finite bf16 + fp32 backward grads on style_film_{pol,val,obs} & style_emb + optimizer LR check
    grad_norms: dict[str, dict[str, float]] = {}
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        snet.train()
        snet.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out = snet.forward_train(
                batch, pack_len=pk_l, compute_value=True, compute_obs_value=True, style_id=sid_from_mask
            )
            loss = out["logp"].mean() + out["val_logits"].mean() + out["obs_val_logits"].mean()
        assert torch.isfinite(loss).all()
        loss.backward()
        gn: dict[str, float] = {}
        for pname, p in snet.named_parameters():
            if pname.startswith(("style_emb", "style_film_")):
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"U-B0 FAIL ({mode}): bad grad on {pname}!"
                gn[pname] = round(float(p.grad.detach().abs().max().item()), 6)
        assert max(gn.values()) > 0.0, f"U-B0 FAIL ({mode}): zero grad across all style_* params!"
        grad_norms[mode] = gn
        snet.zero_grad(set_to_none=True)
        snet.eval()

    opt_sig = inspect.signature(train_ppo_mod.build_ppo_optimizer).parameters
    opt_kw: dict[str, Any] = {
        "lr": 4e-5,
        "val_lr_mult": 1.0,
        "weight_decay": 1e-4,
        "fused_adam": False,
        "device": device,
        "train_obs_value": True,
    }
    if "train_style_film" in opt_sig:
        opt_kw["train_style_film"] = True
    if "style_lr_mult" in opt_sig:
        opt_kw["style_lr_mult"] = 3.0
    opt, _ = train_ppo_mod.build_ppo_optimizer(snet, **opt_kw)
    for n, p in snet.named_parameters():
        if n.startswith("style_router"):
            assert not p.requires_grad, f"U-B0 FAIL: style_router param {n} not frozen in build_ppo_optimizer!"
    style_param_ids = {id(p) for n, p in snet.named_parameters() if n.startswith(("style_emb", "style_film_"))}
    style_lrs = sorted({round(float(pg["lr"]), 8) for pg in opt.param_groups if any(id(p) in style_param_ids for p in pg["params"])})
    assert len(style_lrs) > 0, "U-B0 FAIL: style_* params missing from build_ppo_optimizer!"
    if "style_lr_mult" in opt_sig:
        assert any(abs(lr_v - 1.2e-4) <= 1e-8 for lr_v in style_lrs), f"U-B0 FAIL: expected style LR 1.2e-4, got {style_lrs}!"

    # 4) ExternalOpponentManager isolation: opp_net z=0 AND native forbid=('build',) preserved for E_S_A2!
    opp_paths = [ckpt_pro5a] + ([ckpt_es] if (ckpt_es and Path(ckpt_es).is_file()) else [])
    ext_mgr = train_ppo_mod.ExternalOpponentManager(opp_paths, is_ladder=False)
    opp_net = FastArkNovaPPONet(**s_cfg).to(device).eval()
    opp_forbids: list[tuple[str, ...]] = []
    for i_opp in range(len(opp_paths)):
        ext_mgr._load_idx(opp_net, i_opp, device)
        assert int(getattr(opp_net, "default_style_id", -1)) == 0, "U-B0 FAIL: ExternalOpponentManager did not lock style_id=0!"
        opp_forbids.append(tuple(opp_net.forbid_upgrade_actions))
    assert opp_forbids[0] == (), f"U-B0 FAIL: Map5A-Pro opp had unexpected forbid={opp_forbids[0]}!"
    if len(opp_forbids) > 1:
        assert "build" in opp_forbids[1], f"U-B0 FAIL: E_S_A2 opp lost native forbid=('build',)! got {opp_forbids[1]}"

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "style_cond_dim": int(style_cond_dim),
        "zero_init_diff": zero_init_diff,
        "z0_identity_diff": z0_id_diff,
        "pol_sep_z1_z2": round(pol_sep_z1_z2, 6),
        "vw_sep_z1_z2": round(vw_sep_z1_z2, 6),
        "vo_sep_z1_z2": round(vo_sep_z1_z2, 6),
        "mixed_style_parity_diff": mix_parity_diff,
        "v_obs_priv_leak": v_obs_priv_leak,
        "style_lrs_in_opt": style_lrs,
        "ext_opp_forbids": [list(x) for x in opp_forbids],
        "grad_norms": grad_norms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[U-B0 STYLE-FILM UNIT GATE PASS]", payload, flush=True)


# ---------------------------------------------------------------------------
# Internal Child 2 (Stage B2): Pre-Committed Falsification Gates B-1, B-2, B-3
# ---------------------------------------------------------------------------


def _eval_h2h_with_ef(
    model_a: Any,
    model_b: Any,
    device: Any,
    *,
    map_name: str,
    n_deals: int,
    seed_base: int,
    num_threads: int,
    use_bf16: bool,
) -> dict[str, Any]:
    """Paired 0-sim HeadToHeadRunner returning full WR/VP + canonical EF_game (paired DeltaEF +/- SE) & EF_ratio for BOTH seats."""
    import numpy as np
    import torch
    import arknova_rs
    from python.ppo.eval_ladder import _aggregate_audit, _forward_policy_only, _summarize_paired

    model_a.fixed_board_id = None
    model_b.fixed_board_id = None
    games = []
    for d in range(n_deals):
        s = int(seed_base) + d
        games.append((s, 0))
        games.append((s, 1))

    a_v18 = bool(getattr(model_a, "encoder_version", 17) >= 18)
    b_v18 = bool(getattr(model_b, "encoder_version", 17) >= 18)
    runner = arknova_rs.HeadToHeadRunner(
        games,
        a_sims=0,
        a_build_sims=16,
        a_sub_sims=8,
        a_privileged=False,
        a_v18_housing=a_v18,
        a_num_worlds=1,
        a_c_scale=0.1,
        a_q_floor=0.25,
        b_sims=0,
        b_build_sims=16,
        b_sub_sims=8,
        b_privileged=False,
        b_v18_housing=b_v18,
        b_num_worlds=1,
        b_c_scale=0.1,
        b_q_floor=0.25,
        det_base_seed=int(seed_base) + 99991,
        num_threads=int(num_threads),
        use_py_rng=False,
        map_pool=[map_name],
        b_map_pool=None,
    )

    t0 = time.perf_counter()
    batch_idx = 0
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        batch_idx += 1
        if device.type == "cuda" and (batch_idx % 200 == 0):
            torch.cuda.synchronize(device)
        mid, batch = nxt
        pk = int(batch.pop("pack_len"))
        bs = int(batch["scalars"].shape[0])
        mdl = model_a if mid == 0 else model_b
        l_np = _forward_policy_only(mdl, "ppo", batch, pk, device, use_bf16)
        v_np = np.zeros((bs,), dtype=np.float32)
        runner.submit_evals(l_np, v_np)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    raw = runner.results()
    records: list[dict[str, Any]] = []
    audits_b: list[dict[str, Any]] = []
    ef_a_all: list[float] = []
    ef_b_all: list[float] = []
    ef_pair_a: list[float | None] = []
    ef_pair_b: list[float | None] = []

    for r in raw:
        a_seat = int(r["seat_a"])
        o_seat = 1 - a_seat
        sc = r["scores"]
        w = r["winners"]
        if r.get("truncated", False):
            status, outcome, margin = "truncated", None, None
            aud_a = None
            aud_b = None
            ef_pair_a.append(None)
            ef_pair_b.append(None)
        else:
            status = "finished"
            margin = int(sc[a_seat] - sc[o_seat])
            if a_seat in w:
                outcome = "tie" if len(w) > 1 else "win"
            else:
                outcome = "loss"
            aud_a = r["seats"][a_seat] if "seats" in r else None
            aud_b = r["seats"][o_seat] if "seats" in r else None
            if aud_b is not None:
                audits_b.append(aud_b)
            if aud_a is not None and aud_b is not None:
                efa = (float(aud_a["score"]) + 114.0) / max(1.0, float(aud_a["turns"]))
                efb = (float(aud_b["score"]) + 114.0) / max(1.0, float(aud_b["turns"]))
                ef_a_all.append(efa)
                ef_b_all.append(efb)
                ef_pair_a.append(efa)
                ef_pair_b.append(efb)
            else:
                ef_pair_a.append(None)
                ef_pair_b.append(None)
        records.append(
            {
                "status": status,
                "outcome": outcome,
                "margin": margin,
                "map_name": r.get("map_name", map_name),
                "audit_seat": aud_a,
            }
        )

    summary = _summarize_paired(records, n_deals)
    agg_b = _aggregate_audit(audits_b)
    if agg_b is not None:
        summary["audit_b"] = agg_b

    paired_delta_ef: list[float] = []
    for d in range(n_deals):
        ea0, eb0 = ef_pair_a[2 * d], ef_pair_b[2 * d]
        ea1, eb1 = ef_pair_a[2 * d + 1], ef_pair_b[2 * d + 1]
        if ea0 is not None and eb0 is not None and ea1 is not None and eb1 is not None:
            paired_delta_ef.append(0.5 * ((ea0 - eb0) + (ea1 - eb1)))

    n_pef = len(paired_delta_ef)
    mean_def = float(np.mean(paired_delta_ef)) if n_pef > 0 else 0.0
    se_def = float(np.std(paired_delta_ef, ddof=1) / math.sqrt(n_pef)) if n_pef > 1 else 0.0
    aud_a_agg = summary.get("audit") or {}
    ef_ratio_a = (
        (float(aud_a_agg["avg_vp"]) + 114.0) / max(1e-9, float(aud_a_agg["avg_turns"]))
        if "avg_vp" in aud_a_agg and "avg_turns" in aud_a_agg
        else None
    )
    ef_ratio_b = (
        (float(agg_b["avg_vp"]) + 114.0) / max(1e-9, float(agg_b["avg_turns"]))
        if agg_b is not None and "avg_vp" in agg_b and "avg_turns" in agg_b
        else None
    )
    summary["ef"] = {
        "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
        "ef_game_b": round(float(np.mean(ef_b_all)), 4) if ef_b_all else None,
        "paired_delta_ef": round(mean_def, 4),
        "se_delta_ef": round(se_def, 4),
        "ef_ratio_a": round(ef_ratio_a, 4) if ef_ratio_a is not None else None,
        "ef_ratio_b": round(ef_ratio_b, 4) if ef_ratio_b is not None else None,
        "delta_ef_ratio": round(ef_ratio_a - ef_ratio_b, 4) if (ef_ratio_a is not None and ef_ratio_b is not None) else None,
    }
    summary["elapsed_s"] = round(dt, 2)
    return summary


def _run_b2_falsification_child(
    rs_root: Path,
    oracle_root: Path,
    cand_ckpt: str,
    ckpt_pro5a: str,
    ckpt_omni: str,
    ckpt_es: str,
    map_name: str,
    dev_seed: int,
    n_deals: int,
    threads: int,
    out_json: Path,
) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import torch
    import arknova_rs
    from arknova.rl import encode as E
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.model_ppo import load_ppo_checkpoint, sample_gumbel_max

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    cand, _ = load_ppo_checkpoint(cand_ckpt, device, use_ema=True)
    pro5a, _ = load_ppo_checkpoint(ckpt_pro5a, device, use_ema=True)
    omni, _ = load_ppo_checkpoint(ckpt_omni, device, use_ema=True)
    es, _ = load_ppo_checkpoint(ckpt_es, device, use_ema=True)

    for m in (cand, pro5a, omni, es):
        m.fixed_board_id = None
        m.eval()

    assert int(getattr(cand, "style_cond_dim", 0)) > 0 and cand.style_film_pol is not None, (
        f"Stage B2 FAIL: {cand_ckpt} lacks style_film_pol (style_cond_dim={getattr(cand, 'style_cond_dim', 0)})!"
    )
    style_pol_l2 = float(cand.style_film_pol.weight.detach().float().norm().item())
    assert style_pol_l2 > 0.0, "Stage B2 FAIL: style_film_pol.weight is still exact 0.0!"
    pro5a.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    omni.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    if "build" not in tuple(getattr(es, "forbid_upgrade_actions", ())):
        es.set_forbid_upgrade_actions(("build",), forbid_uow_upgrade_at_1w=False)

    # --- Gate B-1: z=1 (Build/Free) vs Map5A-Pro 1B (Zero Build-II Regression) ---
    cand.set_style_id(1)
    cand.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    res_b1 = _eval_h2h_with_ef(
        cand, pro5a, device,
        map_name=map_name, n_deals=n_deals, seed_base=dev_seed, num_threads=threads, use_bf16=is_cuda,
    )
    aud_b1 = res_b1.get("audit") or {}
    b1_wr = float(res_b1["win_rate"])
    b1_vp = float(res_b1["paired_vp"])
    b1_def = float(res_b1["ef"]["paired_delta_ef"])
    b1_bu2 = float((aud_b1.get("upgrade_rates") or [0, 0, 0, 0, 0])[1])
    b1_pav = float(aud_b1.get("pavilion_avg", 0.0))
    gate_b1_pass = (
        int(res_b1["failed"]) == 0
        and int(res_b1["truncated"]) == 0
        and b1_wr >= 0.47
        and b1_vp >= -1.5
        and b1_bu2 >= 0.90
        and b1_pav >= 5.5
        and b1_def >= -0.05
    )
    print(
        f"[GATE B-1={'PASS' if gate_b1_pass else 'FAIL'}] z=1 vs Map5A-Pro: "
        f"WR={b1_wr*100:.1f}% VP={b1_vp:+.2f} dEF={b1_def:+.4f} BuII={b1_bu2*100:.1f}% Pav={b1_pav:.2f}",
        flush=True,
    )

    # --- Gate B-2: z=2 (forbid=build) vs Omni 3B & E_S_A2 (+ bonus diagnostic vs Map5A-Pro 1B) ---
    cand.set_style_id(2)
    cand.set_forbid_upgrade_actions(("build",), forbid_uow_upgrade_at_1w=False)
    res_b2_omni = _eval_h2h_with_ef(
        cand, omni, device,
        map_name=map_name, n_deals=n_deals, seed_base=dev_seed, num_threads=threads, use_bf16=is_cuda,
    )
    res_b2_es = _eval_h2h_with_ef(
        cand, es, device,
        map_name=map_name, n_deals=n_deals, seed_base=dev_seed, num_threads=threads, use_bf16=is_cuda,
    )
    res_b2_pro = _eval_h2h_with_ef(
        cand, pro5a, device,
        map_name=map_name, n_deals=n_deals, seed_base=dev_seed, num_threads=threads, use_bf16=is_cuda,
    )
    aud_b2_o = res_b2_omni.get("audit") or {}
    b2o_wr = float(res_b2_omni["win_rate"])
    b2o_vp = float(res_b2_omni["paired_vp"])
    b2o_pav = float(aud_b2_o.get("pavilion_avg", 99.0))
    b2o_pav_sh = float(aud_b2_o.get("pavilion_share", 1.0))
    b2o_kiosk = float(aud_b2_o.get("kiosk_avg", 99.0))
    b2e_wr = float(res_b2_es["win_rate"])
    b2e_vp = float(res_b2_es["paired_vp"])

    gate_b2_pass = (
        int(res_b2_omni["failed"]) == 0
        and int(res_b2_omni["truncated"]) == 0
        and int(res_b2_es["failed"]) == 0
        and int(res_b2_es["truncated"]) == 0
        and b2o_wr >= 0.60
        and b2o_vp >= 4.0
        and b2o_pav <= 3.0
        and b2o_pav_sh <= 0.23
        and b2o_kiosk <= 1.3
        and b2e_wr >= 0.47
        and b2e_vp >= -1.5
    )
    print(
        f"[GATE B-2={'PASS' if gate_b2_pass else 'FAIL'}] z=2(forbid=build) vs Omni3B: "
        f"WR={b2o_wr*100:.1f}% VP={b2o_vp:+.2f} Pav={b2o_pav:.2f}({b2o_pav_sh*100:.1f}%) Kiosk={b2o_kiosk:.2f} | "
        f"vs E_S_A2: WR={b2e_wr*100:.1f}% VP={b2e_vp:+.2f} | "
        f"vs Map5A-Pro: WR={res_b2_pro['win_rate']*100:.1f}% VP={res_b2_pro['paired_vp']:+.2f}",
        flush=True,
    )

    # --- Gate B-3: Anti-Cheat Pre-Upgrade (`upg_cnt == 0`) `act_build` Top-1 Divergence (z=1 vs z=2) ---
    cand.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    env = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=int(dev_seed) + 7700,
        num_threads=min(6, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=[map_name],
    )
    buf = PinnedStagingBuffer(64, encoder_version=18, privileged=True, option_cap=65536, pin_memory=is_cuda)
    init_r = env.encode_initial_into(buf.rust_dict, None)
    n_l, m_l, pk_l = int(init_r[0]), int(init_r[1]), int(init_r[2])

    ctx_act_build = int(E.CTX_ACT_BUILD_ID)
    my_upg_cols = (10, 15, 20, 25, 30)
    b3_rows = 0
    b3_disagree = 0
    b3_cat_disagree = 0
    b3_cat_hist_z1 = np.zeros(13, dtype=np.int64)
    b3_cat_hist_z2 = np.zeros(13, dtype=np.int64)
    v_obs_priv_leak = 0.0
    v_obs_checked = False

    prev_m_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_c_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False
    for step_i in range(600):
        if n_l <= 0 or b3_rows >= 1500:
            break
        ctx_np = buf.context[:n_l, 0].numpy()
        sc_np = buf.scalars[:n_l].numpy()
        oc_np = buf.counts[:n_l].numpy().astype(np.int64)
        bcat_np = buf.option_build_cat[:m_l].numpy().astype(np.int64)
        offsets = np.zeros(n_l + 1, dtype=np.int64)
        np.cumsum(oc_np, out=offsets[1:])

        upg_cnt = np.rint(sum(sc_np[:, c] for c in my_upg_cols)).astype(np.int32)
        target_rows = np.nonzero((ctx_np == ctx_act_build) & (upg_cnt == 0) & (oc_np >= 2))[0]

        batch_g = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
        if len(target_rows) > 0:
            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            try:
                with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                    lp1, _, _ = cand.forward_act(batch_g, pack_len=pk_l, need_value=False, style_id=1)
                    lp2, _, _ = cand.forward_act(batch_g, pack_len=pk_l, need_value=False, style_id=2)
                    a1, _, _ = sample_gumbel_max(lp1, batch_g["owner"].long(), batch_g["counts"], greedy=True)
                    a2, _, _ = sample_gumbel_max(lp2, batch_g["owner"].long(), batch_g["counts"], greedy=True)
                    if not v_obs_checked:
                        b_scr = {k: v.clone() for k, v in batch_g.items()}
                        b_scr["priv_sets"] = torch.zeros_like(b_scr["priv_sets"])
                        b_scr["priv_positions"] = torch.zeros_like(b_scr["priv_positions"])
                        b_scr["priv_scalars"] = torch.randn_like(b_scr["priv_scalars"]) * 10.0
                        for sid_chk in (1, 2):
                            vo_a, mo_a = cand.forward_value(batch_g, pack_len=pk_l, obs_only=True, style_id=sid_chk)
                            vo_b, mo_b = cand.forward_value(b_scr, pack_len=pk_l, obs_only=True, style_id=sid_chk)
                            v_obs_priv_leak = max(
                                v_obs_priv_leak,
                                float((vo_a - vo_b).abs().max().item()),
                                float((mo_a - mo_b).abs().max().item()),
                            )
                        v_obs_checked = True
            finally:
                if is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
                    torch.backends.cudnn.allow_tf32 = prev_c_tf32

            a1_np = a1.detach().cpu().numpy()
            a2_np = a2.detach().cpu().numpy()
            for r in target_rows.tolist():
                b3_rows += 1
                p1_local = int(a1_np[r])
                p2_local = int(a2_np[r])
                if p1_local != p2_local:
                    b3_disagree += 1
                c1 = int(bcat_np[int(offsets[r]) + p1_local])
                c2 = int(bcat_np[int(offsets[r]) + p2_local])
                if 0 <= c1 < 13:
                    b3_cat_hist_z1[c1] += 1
                if 0 <= c2 < 13:
                    b3_cat_hist_z2[c2] += 1
                if c1 != c2:
                    b3_cat_disagree += 1

        # Drive rollout with neutral Map5A-Pro 1B (unbiased state distribution)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            lp_drv, _, _ = pro5a.forward_act(batch_g, pack_len=pk_l, need_value=False)
            acts_drv, _, _ = sample_gumbel_max(lp_drv, batch_g["owner"].long(), batch_g["counts"], greedy=False)
        sr = env.step_and_encode_into(acts_drv.detach().cpu().numpy().astype(np.int32), buf.rust_dict)
        n_l, m_l, pk_l = int(sr[0]), int(sr[1]), int(sr[2])

    b3_disagree_rate = float(b3_disagree / max(1, b3_rows))
    b3_cat_disagree_rate = float(b3_cat_disagree / max(1, b3_rows))
    gate_b3_pass = (b3_rows >= 500) and (b3_disagree_rate >= 0.15) and (v_obs_priv_leak == 0.0)
    print(
        f"[GATE B-3={'PASS' if gate_b3_pass else 'FAIL'}] pre-upg act_build (n={b3_rows}): "
        f"top1_disagree={b3_disagree_rate*100:.2f}% cat_disagree={b3_cat_disagree_rate*100:.2f}% v_obs_leak={v_obs_priv_leak}",
        flush=True,
    )

    if gate_b1_pass and gate_b2_pass and gate_b3_pass:
        verdict = "PASS_ALL_GATES_ARKOS20_POST_TRUNK_FILM_VALIDATED"
    elif (b2o_vp >= 1.0 or gate_b3_pass) and gate_b1_pass:
        verdict = "PARTIAL_CLOSING_GAP_NEEDS_EARLIER_FILM_OR_MOE"
    else:
        verdict = "FAIL_NO_SUFFICIENT_SEPARATION_NEEDS_DEEPER_ARCH"

    payload = {
        "status": "PASS",
        "verdict": verdict,
        "arknova_rs_file": so_path,
        "cand_ckpt": cand_ckpt,
        "map_name": map_name,
        "dev_seed": int(dev_seed),
        "n_deals": int(n_deals),
        "style_film_pol_l2": round(style_pol_l2, 4),
        "v_obs_priv_leak": v_obs_priv_leak,
        "gates": {
            "gate_b1_pass": gate_b1_pass,
            "gate_b2_pass": gate_b2_pass,
            "gate_b3_pass": gate_b3_pass,
        },
        "b1_z1_vs_map5a_pro": res_b1,
        "b2a_z2_vs_omni_3b": res_b2_omni,
        "b2b_z2_vs_es_a2": res_b2_es,
        "b2c_z2_vs_map5a_pro_diag": res_b2_pro,
        "b3_pre_upg_act_build": {
            "rows_evaluated": b3_rows,
            "top1_disagree_count": b3_disagree,
            "top1_disagree_rate": round(b3_disagree_rate, 4),
            "build_cat_disagree_rate": round(b3_cat_disagree_rate, 4),
            "build_cat_hist_z1": b3_cat_hist_z1.tolist(),
            "build_cat_hist_z2": b3_cat_hist_z2.tolist(),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[STAGE B2 COMPLETE] verdict={verdict} | B1={gate_b1_pass} B2={gate_b2_pass} B3={gate_b3_pass}", flush=True)


# ---------------------------------------------------------------------------
# Parent Coordinator (NEVER Imports arknova_rs!)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 2.0 Proposal B (style_film_pol) Orchestrator & Falsification Gate.")
    ap.add_argument("--rs-root", type=str, default=str(_default_rs_root()))
    ap.add_argument("--oracle-root", type=str, default=str(_default_oracle_root()))
    ap.add_argument("--stage-opt-root", type=str, default=str(_default_stage_opt_root()))
    ap.add_argument("--ckpt-pro5a", type=str, default="/content/research_opt_runs/ckpts/arkos_18/arkos_1.8_map5a_pro_1b.pt")
    ap.add_argument("--ckpt-omni", type=str, default="/content/research_opt_runs/ckpts/arkos_18/arkos_1.8_omni_3b.pt")
    ap.add_argument("--ckpt-es", type=str, default="/content/research_opt_runs/track4_stage_a2/final.pt")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional pre-built B0 ckpt (with --skip-b0)")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/arkos20_style_plan5a")
    ap.add_argument("--map", type=str, default="plan5a")
    ap.add_argument("--steps", type=str, default="ub0,b0,b1,b2", help="Comma-separated steps: ub0,b0,b1,b2")
    ap.add_argument("--skip-b0", action="store_true", default=False)
    ap.add_argument("--threads", type=int, default=10, help="Exclusive A100: 10; shared A100: <=6")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--style-cond-dim", type=int, default=64)
    ap.add_argument("--b0-style-lr-mult", type=float, default=5.0)
    ap.add_argument("--b1-style-lr-mult", type=float, default=3.0)
    ap.add_argument("--b1-decisions", type=int, default=115_000_000)
    ap.add_argument("--b1-lr", type=float, default=4.0e-5)
    ap.add_argument("--b1-lr-min", type=float, default=1.2e-5)
    ap.add_argument("--logit-z-coef", type=float, default=0.0015)
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--b0-seed-base", type=int, default=20480000)
    ap.add_argument("--b1-seed", type=int, default=20490001)
    ap.add_argument("--b2-deals", type=int, default=50, help="Paired deals per Gate B-1/B-2 arm (50=100g)")
    ap.add_argument("--manifest-every-s", type=float, default=3600.0)
    ap.add_argument("--pull-cutoff-h", type=float, default=2.6, help="Clean stop hours from start to preserve backup cutoff")
    # Internal child entrypoints
    ap.add_argument("--_internal-ub0", action="store_true", default=False)
    ap.add_argument("--_internal-b2", action="store_true", default=False)
    ap.add_argument("--_internal-cand-ckpt", type=str, default="")
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    rs_root = Path(args.rs_root).resolve()
    oracle_root = Path(args.oracle_root).resolve()
    stage_opt_root = Path(args.stage_opt_root).resolve()

    if args._internal_ub0:
        _run_ub0_unit_child(
            rs_root, oracle_root, args.ckpt_pro5a, args.ckpt_es, args.map, args.style_cond_dim, args.threads, Path(args._internal_out)
        )
        return

    if args._internal_b2:
        _run_b2_falsification_child(
            rs_root,
            oracle_root,
            args._internal_cand_ckpt,
            args.ckpt_pro5a,
            args.ckpt_omni,
            args.ckpt_es,
            args.map,
            args.dev_seed,
            args.b2_deals,
            args.threads,
            Path(args._internal_out),
        )
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    if rs_root.name in ("arknova-rs", "arknova_work"):
        raise RuntimeError(f"SAFETY REFUSAL: refusing to run inside protected root {rs_root}!")

    _assert_safe_seed_range(args.dev_seed, max(args.b2_deals, 100), "dev_seed")
    _assert_safe_seed_range(args.b0_seed_base, 4000, "b0_seed_base")
    _assert_safe_seed_range(args.b1_seed, 4096, "b1_seed")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=args.threads, shared_a100=args.shared_a100)
    steps = {s.strip().lower() for s in args.steps.split(",") if s.strip()}

    state_path = out_dir / "pipeline_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[ARKOS20 RESUME] Loaded {state_path} (status={state.get('status')})", flush=True)
    else:
        state = {
            "pipeline": "arkos20_proposal_b_style_film",
            "map": args.map,
            "style_cond_dim": int(args.style_cond_dim),
            "runtime_start_epoch": time.time(),
            "status": "RUNNING",
            "steps": {},
        }
        _write_state_and_backup_manifest(out_dir, state)

    train_ppo_script = rs_root / "python" / "ppo" / "train_ppo.py"
    assert train_ppo_script.is_file(), f"Missing staged train_ppo.py at {train_ppo_script}!"
    ppo_flags = _probe_cli_flags(train_ppo_script, env)

    # ------------------------------------------------------------------
    # Step U-B0: `< 20s` Style-FiLM Pre-Flight Unit Gate
    # ------------------------------------------------------------------
    if "ub0" in steps and state["steps"].get("ub0", {}).get("status") != "PASS":
        assert Path(args.ckpt_pro5a).is_file(), f"Missing --ckpt-pro5a: {args.ckpt_pro5a}"
        ub0_json = out_dir / "ub0_unit_report.json"
        ub0_cmd = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--_internal-ub0",
            "--rs-root", str(rs_root),
            "--oracle-root", str(oracle_root),
            "--ckpt-pro5a", args.ckpt_pro5a,
            "--ckpt-es", args.ckpt_es,
            "--map", args.map,
            "--style-cond-dim", str(args.style_cond_dim),
            "--threads", str(args.threads),
            "--_internal-out", str(ub0_json),
        ]
        _run_cmd_simple(ub0_cmd, desc="Step U-B0: Style-FiLM Pre-Flight Unit Gate", env=env, cwd=rs_root, log_file=out_dir / "step_ub0.log")
        assert ub0_json.is_file(), f"U-B0 did not emit {ub0_json}!"
        state["steps"]["ub0"] = json.loads(ub0_json.read_text(encoding="utf-8"))
        _write_state_and_backup_manifest(out_dir, state)

    # ------------------------------------------------------------------
    # Step B0: Styled Dual-Teacher KL Warm-Start (`Map5A-Pro` -> z=1, `E_S_A2` -> z=2)
    # ------------------------------------------------------------------
    b0_ckpt = args.init_ckpt.strip()
    if "b0" in steps and (not args.skip_b0) and state["steps"].get("b0", {}).get("status") != "PASS":
        assert Path(args.ckpt_pro5a).is_file(), f"Missing --ckpt-pro5a: {args.ckpt_pro5a}"
        assert Path(args.ckpt_es).is_file(), f"Missing --ckpt-es: {args.ckpt_es}"
        w3_script = _find_script(rs_root, stage_opt_root, ("track4_free5", "track4_multi"), "warmstart_w3_blend.py")
        w3_flags = _probe_cli_flags(w3_script, env)
        for req_f in ("--style-cond-dim", "--style-lr-mult"):
            assert req_f in w3_flags, f"Stage B0 requires patched warmstart_w3_blend.py flag {req_f} (#221)!"
        b0_dir = out_dir / "step0_b0_warmstart"
        b0_dir.mkdir(parents=True, exist_ok=True)
        b0_out_ckpt = b0_dir / "arkos20_style_init.pt"
        b0_json = b0_dir / "b0_summary.json"
        b0_cmd = [
            sys.executable, "-B", str(w3_script),
            "--ckpt-b", args.ckpt_pro5a,
            "--ckpt-s", args.ckpt_es,
            "--maps", args.map,
            "--seed-base", str(args.b0_seed_base),
            "--dev-seed-base", str(args.dev_seed),
            "--dev-deals", "25",
            "--threads", str(args.threads),
            "--minibatch-size", "2048",  # Pitfall #1 strict!
            "--style-cond-dim", str(args.style_cond_dim),
            "--style-lr-mult", f"{args.b0_style_lr_mult:.4g}",
            "--out-ckpt", str(b0_out_ckpt),
            "--out-json", str(b0_json),
        ]
        _run_cmd_simple(b0_cmd, desc="Step B0: Styled Dual-Teacher KL Warm-Start (z=1 Pro5A, z=2 E_S_A2)", env=env, cwd=rs_root, log_file=out_dir / "step0_b0.log")
        assert b0_json.is_file(), f"Stage B0 did not emit {b0_json}!"
        b0_res = json.loads(b0_json.read_text(encoding="utf-8"))
        ckpt_out = b0_res.get("out_ckpt") or str(b0_out_ckpt)
        assert Path(ckpt_out).is_file(), f"Stage B0 missing output ckpt {ckpt_out}!"
        state["steps"]["b0"] = {
            "status": "PASS",
            "ckpt_path": str(ckpt_out),
            "summary_path": str(b0_json),
            "dev_gate": b0_res.get("dev_gate"),
            "elapsed_s": b0_res.get("elapsed_s"),
        }
        _write_state_and_backup_manifest(out_dir, state)
    if not b0_ckpt:
        b0_ckpt = state["steps"].get("b0", {}).get("ckpt_path") or args.ckpt_pro5a

    # ------------------------------------------------------------------
    # Step B1: `115M` Styled PPO (`50% z=1 [Build/Free]` + `50% z=2 [forbid=build]`)
    # ------------------------------------------------------------------
    b1_dir = out_dir / "step1_b1_ppo"
    if "b1" in steps and state["steps"].get("b1", {}).get("status") != "PASS":
        assert Path(b0_ckpt).is_file(), f"Stage B1 missing init ckpt: {b0_ckpt}"
        assert Path(args.ckpt_pro5a).is_file() and Path(args.ckpt_es).is_file(), (
            "Stage B1 requires valid --ckpt-pro5a and --ckpt-es for 50/50 opponent pool!"
        )
        for req_f in ("--style-from-forbid-build", "--style-lr-mult"):
            assert req_f in ppo_flags, f"Stage B1 requires patched train_ppo.py flag {req_f} (#221)!"
        b1_latest = b1_dir / "latest.pt"
        b1_start_flag = ["--resume", str(b1_latest)] if b1_latest.is_file() else ["--init-from", str(b0_ckpt)]
        b1_cmd = [
            sys.executable, "-B", str(train_ppo_script),
            *b1_start_flag,
            "--run-dir", str(b1_dir),
            "--map-pool", args.map,
            "--total-decisions", str(args.b1_decisions),
            "--schedule-decisions", str(args.b1_decisions),
            "--num-pools", "2",
            "--envs-per-pool", "2048",
            "--horizon", "32",
            "--minibatch-size", "2048",  # Pitfall #1 strict!
            "--epochs", "1",
            "--lr", f"{args.b1_lr:.6g}",
            "--lr-min", f"{args.b1_lr_min:.6g}",
            "--lr-warmup-updates", "48",
            "--ent-start", "0.0055",
            "--ent-end", "0.0040",
            "--logit-z-coef", f"{args.logit_z_coef:.6g}",
            "--ema-decay", "0.995",
            "--ema-init-updates", "600",
            "--pool-fraction", "0.50",
            "--pool-start-decisions", "0",
            "--fixed-opp-ckpts", f"{args.ckpt_pro5a},{args.ckpt_es}",
            "--fixed-opp-weights", "50,50",
            "--use-obs-value",
            "--obs-val-coef", "0.25",
            "--obs-distill-weight", "0.50",
            "--obs-val-dropout", "0.10",
            "--use-inc-aux",
            "--inc-aux-world-coef", "0.15",
            "--inc-aux-obs-coef", "0.15",
            "--inc-aux-pol-coef", "0.0",  # Pitfall #2 zero reward/policy shaping!
            "--inc-aux-boot-weight", "0.25",
            # 50% Build/Free (z=1) + 50% forbid=build (z=2) via existing Rust curriculum wheel (ZERO Rust rebuild!)
            "--free5-p-drop1-start", "0,0.5,0,0,0",
            "--free5-p-drop1-end", "0,0.5,0,0,0",
            "--free5-p-first-start", "0,0,0,0,0",
            "--free5-p-first-end", "0,0,0,0,0",
            "--free5-p-w2-start", "0.0",
            "--free5-p-w2-end", "0.0",
            "--free5-anneal-start-m", f"{args.b1_decisions / 1_000_000.0:.1f}",
            "--free5-anneal-m", f"{args.b1_decisions / 1_000_000.0:.1f}",
            "--free5-curr-cond-dim", "0",
            "--style-from-forbid-build",
            "--style-lr-mult", f"{args.b1_style_lr_mult:.4g}",
            "--save-every-m", "25.0",
            "--threads", str(args.threads),
            "--seed", str(args.b1_seed),
            "--pack-len-align", "16",
            "--fused-adam",
            "--compile-set-blocks",
            "--compile-hex-gnn",
            "--compile-trunks",
            "--compile-score-opts",
            "--compile-opp",
        ]
        if "--style-cond-dim" in ppo_flags:
            b1_cmd.extend(["--style-cond-dim", str(args.style_cond_dim)])
        if "--upg-rkl-coef" in ppo_flags:
            b1_cmd.extend(["--upg-rkl-coef", "0.0"])
        if "--log-plasticity" in ppo_flags:
            b1_cmd.append("--log-plasticity")

        b1_res = _run_ppo_monitored(
            b1_cmd,
            desc=f"Step B1: Arkos 2.0 Style-FiLM PPO ({args.b1_decisions // 1_000_000}M, {args.map})",
            env=env,
            cwd=rs_root,
            run_dir=b1_dir,
            out_dir=out_dir,
            state=state,
            log_file=out_dir / "step1_b1_ppo.log",
            manifest_every_s=args.manifest_every_s,
            circuit_breaker_wr=0.32,
            circuit_breaker_updates=40,
            warmup_updates_ignore=48,
            pull_cutoff_h=args.pull_cutoff_h,
        )
        if b1_res["status"] != "PASS":
            state["steps"]["b1"] = b1_res
            state["status"] = b1_res["status"]
            _write_state_and_backup_manifest(out_dir, state)
            return
        b1_ckpt = _find_latest_ckpt(b1_dir)
        b1_res["ckpt_path"] = str(b1_ckpt)
        state["steps"]["b1"] = b1_res
        _write_state_and_backup_manifest(out_dir, state)

    # ------------------------------------------------------------------
    # Step B2: Pre-Committed Red-Team Falsification Suite (Gates B-1, B-2, B-3)
    # ------------------------------------------------------------------
    if "b2" in steps and state["steps"].get("b2", {}).get("status") != "PASS":
        cand_ckpt = state["steps"].get("b1", {}).get("ckpt_path") or (
            args.init_ckpt.strip() if args.init_ckpt.strip() else str(_find_latest_ckpt(b1_dir))
        )
        assert Path(cand_ckpt).is_file(), f"Stage B2 missing candidate ckpt: {cand_ckpt}"
        assert Path(args.ckpt_pro5a).is_file() and Path(args.ckpt_omni).is_file() and Path(args.ckpt_es).is_file(), (
            "Stage B2 requires valid --ckpt-pro5a, --ckpt-omni, and --ckpt-es!"
        )
        b2_json = out_dir / "b2_falsification_summary.json"
        b2_cmd = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--_internal-b2",
            "--rs-root", str(rs_root),
            "--oracle-root", str(oracle_root),
            "--_internal-cand-ckpt", str(cand_ckpt),
            "--ckpt-pro5a", args.ckpt_pro5a,
            "--ckpt-omni", args.ckpt_omni,
            "--ckpt-es", args.ckpt_es,
            "--map", args.map,
            "--dev-seed", str(args.dev_seed),
            "--b2-deals", str(args.b2_deals),
            "--threads", str(args.threads),
            "--_internal-out", str(b2_json),
        ]
        _run_cmd_simple(b2_cmd, desc="Step B2: Pre-Committed Falsification Gates B-1/B-2/B-3", env=env, cwd=rs_root, log_file=out_dir / "step2_b2_falsification.log")
        assert b2_json.is_file(), f"Stage B2 did not emit {b2_json}!"
        b2_res = json.loads(b2_json.read_text(encoding="utf-8"))
        state["steps"]["b2"] = {
            "status": "PASS",
            "verdict": b2_res["verdict"],
            "gates": b2_res["gates"],
            "summary_path": str(b2_json),
        }
        state["status"] = f"DONE_{b2_res['verdict']}"
        _write_state_and_backup_manifest(out_dir, state)
        print(f"\n[ARKOS20 PROPOSAL B COMPLETE] verdict={b2_res['verdict']} | summary={b2_json}", flush=True)


if __name__ == "__main__":
    main()
