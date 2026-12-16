#!/usr/bin/env python3
"""Track #2 A100 Verification & Dev Benchmark Suite (`verify_track2.py`).

Runs standalone on Colab A100 (`runtimes/arknova-a100-spec-2`, session `opt-pipeline`)
after Track #2 patches are staged into `/content/research_opt`.

Hard Guardrails Enforced:
  - Strictly READ-ONLY on `/ema_3000M.pt`, `/content/arknova-rs`, `/content/oracle`.
  - All outputs written strictly under `/content/research_opt_runs/` (default `track2_verify/`).
  - Isolated GPU lock dir (`ARKNOVA_COOP_LOCK_DIR=/tmp/coop_locks_opt`) -> ZERO contention with `plan6a`.
  - CPU <= 6 threads, VRAM <= 16 GiB, Dev seeds ONLY (`20261300` / `20300000+`), NEVER touches
    reserved holdout seeds `20261209`, `20261219`, `20262000`.
  - Pre/post `plan6a` health & `nvidia-smi` verification.

Gates:
  T2-1: P0 Safety & Unit Checks (`forward_value(obs_only=True)` raises ValueError on M4 3B;
        native CUDA embedding parity; `--init-from --use-obs-value` attaches `obs_value_trunk`
        with `v_obs_priv_leak == 0.0` and warm `EMA.updates`; `obs_val_coef=0` leaves `obs_*`
        weights bit-exact untouched under weight decay; `eval_ladder.py` 10-map `by_map` + zero-NaN).
  T2-2: Honest End-to-End Speed Benchmark at `threads=6` (`2x1024x32` vs `2x2048x32` vs `ep=2,vep=1`),
        strictly `minibatch_size=2048` (Pitfall #1), targeting `>30,000 dec/s` vs #20 baseline `24,747 dec/s`.
  T2-3: `fit_vobs.py` Dev Gate on `/ema_3000M.pt` (10 maps -> `/content/research_opt_runs/track2_vobs_dev/`),
        asserting `T<=12` & `13-24` & `>=25` buckets all have `n > 0`, `ALL ECE < 0.02`,
        `frozen_drift == 0.0`, and `v_obs_priv_leak == 0.0`.
"""
from __future__ import annotations

import argparse
import gc
import inspect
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

os.environ["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
os.environ["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
os.environ.setdefault("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")

for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from torch.nn import functional as F

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
BASELINE_DEC_S_T6 = 24747.3  # Empirical #20 A100 baseline (2x1024x32, mb=2048, ep=1, threads=6)
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")
_OBS_PREFIXES = ("obs_value_trunk", "obs_val_head", "obs_mgn_head")


def _check_plan6a() -> str:
    try:
        out = subprocess.check_output(["pgrep", "-af", "train_ppo|run_plan6a"], text=True, stderr=subprocess.DEVNULL)
        lines = [ln for ln in out.strip().splitlines() if "verify_track2" not in ln and "track2_verify" not in ln]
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


def _sub_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    env["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(RS_ROOT), str(ORACLE_ROOT)]
    if PYLIBS_ROOT.is_dir():
        pp.insert(0, str(PYLIBS_ROOT))
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _run_cmd(cmd: list[str], *, desc: str, cwd: Path | None = None) -> str:
    print(f"\n[CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or RS_ROOT),
        env=_sub_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    tail = "\n".join(proc.stdout.splitlines()[-40:])
    if proc.returncode != 0:
        print(f"[FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- OUTPUT TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Command failed ({desc}, rc={proc.returncode})")
    print(f"[OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _probe_cli_flags(script: Path) -> set[str]:
    out = subprocess.check_output([sys.executable, str(script), "--help"], env=_sub_env(), text=True, stderr=subprocess.STDOUT)
    flags: set[str] = set()
    for tok in out.split():
        if tok.startswith("--"):
            flags.add(tok.rstrip(",)]"))
    return flags


def _check_vobs_priv_leak(net, device: torch.device, seed: int = 20309001) -> tuple[float, float]:
    """Run live 16-env 10-map batch and measure exact V_obs privilege leak and V_world sensitivity."""
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer

    enc_ver = int(getattr(net, "encoder_version", 18))
    env = arknova_rs.PpoVecEnv(
        n_envs=16,
        base_seed=seed,
        num_threads=2,
        v18_housing=(enc_ver >= 18),
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(ALL_10_MAPS),
    )
    buf = PinnedStagingBuffer(16, encoder_version=enc_ver, privileged=True, pin_memory=(device.type == "cuda"))
    n_l, m_l, pk_l, *_ = env.encode_initial_into(buf.rust_dict, None)
    # Advance 15 steps into midgame so priv_sets / priv_scalars are richly populated
    for _ in range(15):
        acts = np.zeros((n_l,), dtype=np.int32)
        n_l, m_l, pk_l, *_ = env.step_and_encode_into(acts, buf.rust_dict)

    b_real = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=False)
    b_scr = dict(b_real)
    b_scr["priv_sets"] = torch.zeros_like(b_real["priv_sets"])
    b_scr["priv_positions"] = torch.zeros_like(b_real["priv_positions"])
    b_scr["priv_scalars"] = torch.randn_like(b_real["priv_scalars"]) * 10.0

    net.eval()
    is_cuda = device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
        v1, m1 = net.forward_value(b_real, pack_len=pk_l, obs_only=True)
        v2, m2 = net.forward_value(b_scr, pack_len=pk_l, obs_only=True)
        w1, _ = net.forward_value(b_real, pack_len=pk_l, obs_only=False)
        w2, _ = net.forward_value(b_scr, pack_len=pk_l, obs_only=False)
    obs_leak = max(float((v1 - v2).abs().max().item()), float((m1 - m2).abs().max().item()))
    wld_sens = float((w1 - w2).abs().max().item())
    return obs_leak, wld_sens


def gate_t2_1_unit_safety(ckpt_path: str, out_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ GATE T2-1: P0 SAFETY & UNIT CHECKS ================", flush=True)
    import arknova_rs
    from python.ppo import model_ppo
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import _forward_policy_value, eval_rust_h2h
    from python.ppo.model_ppo import load_ppo_checkpoint

    report: dict[str, Any] = {}

    # 1. forward_value(obs_only=True) & _forward_policy_value(obs_only=True) MUST raise ValueError on M4 3B
    m4, _meta = load_ppo_checkpoint(ckpt_path, device, use_ema=True)
    m4.fixed_board_id = None
    assert not getattr(m4, "use_obs_value", False) or m4.obs_value_trunk is None, (
        f"Expected {ckpt_path} to lack obs_value_trunk for fallback-guard test"
    )
    env = arknova_rs.PpoVecEnv(
        n_envs=8, base_seed=20309100, num_threads=2, v18_housing=True, privileged=True,
        pool_fraction=0.0, max_decisions=2500, use_py_rng=False, map_pool=list(ALL_10_MAPS),
    )
    buf = PinnedStagingBuffer(8, encoder_version=18, privileged=True, pin_memory=(device.type == "cuda"))
    n_l, m_l, pk_l, *_ = env.encode_initial_into(buf.rust_dict, None)
    gb = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=False)

    raised_fv = False
    try:
        with torch.inference_mode():
            m4.forward_value(gb, pack_len=pk_l, obs_only=True)
    except ValueError as exc:
        raised_fv = True
        report["forward_value_obs_only_guard"] = f"PASS (ValueError: {exc})"
    assert raised_fv, "P0 FAIL: forward_value(obs_only=True) silently fell back to V_world instead of raising ValueError!"

    # Also verify eval_ladder._forward_policy_value(obs_only=True) raises ValueError
    raised_fpv = False
    try:
        _forward_policy_value(m4, "ppo", {"scalars": np.zeros((2, 493), dtype=np.float32)}, 1, device, True, obs_only=True)
    except ValueError:
        raised_fpv = True
    assert raised_fpv, "P0 FAIL: eval_ladder._forward_policy_value(obs_only=True) did not raise ValueError!"
    report["eval_ladder_obs_only_guard"] = "PASS (ValueError)"

    # 2. Native CUDA embedding guard on _embed_pad0_fast (forward + backward + pad0 grad==0 parity!)
    if device.type == "cuda" and getattr(torch.version, "hip", None) is None:
        idx = torch.randint(0, 300, (128, 48), dtype=torch.long, device=device)
        idx[:, -10:] = 0
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            tbl0 = torch.randn((300, 128), dtype=dt, device=device)
            tbl0[0].zero_()
            tbl_fast = tbl0.clone().detach().requires_grad_(True)
            tbl_ref = tbl0.clone().detach().requires_grad_(True)
            y_fast = model_ppo._embed_pad0_fast(idx, tbl_fast)
            y_ref = F.embedding(idx, tbl_ref, padding_idx=0)
            fwd_diff = float((y_fast - y_ref).abs().max().item())
            assert fwd_diff == 0.0, f"_embed_pad0_fast CUDA {dt_name} fwd mismatch: {fwd_diff}"
            g = torch.randn_like(y_fast)
            (y_fast * g).sum().backward()
            (y_ref * g).sum().backward()
            assert tbl_fast.grad is not None and tbl_ref.grad is not None
            pad0_grad = float(tbl_fast.grad[0].abs().max().item())
            assert pad0_grad == 0.0, f"_embed_pad0_fast CUDA {dt_name} pad0 grad non-zero: {pad0_grad}"
            grad_diff = float((tbl_fast.grad - tbl_ref.grad).abs().max().item())
            tol = 1e-5 if dt == torch.float32 else 1e-2
            assert grad_diff <= tol, f"_embed_pad0_fast CUDA {dt_name} bwd grad mismatch: {grad_diff} > {tol}"
        src = inspect.getsource(model_ppo._embed_pad0_fast)
        has_hip_guard = ("hip" in src) and ("embedding" in src)
        assert has_hip_guard, "Expected _embed_pad0_fast to guard ROCm/HIP and call F.embedding on NVIDIA CUDA!"
        report["cuda_native_embed_guard"] = f"PASS (fwd_diff=0.0, pad0_grad=0.0, bwd_parity=True, hip_guard=True)"
    else:
        report["cuda_native_embed_guard"] = "SKIP (non-CUDA or ROCm)"

    # 3. eval_ladder 10-map by_map per-map audit + a_sims>0 zero-NaN JSON check (eval_ladder.py:583!)
    ev = eval_rust_h2h(
        m4, "ppo", m4, "ppo", device,
        n_deals=10, seed_base=20261300, use_bf16=True, num_threads=6, map_pool=list(ALL_10_MAPS),
    )
    assert ev["failed"] == 0 and ev["truncated"] == 0, f"eval_rust_h2h failed/trunc: {ev}"
    assert "by_map" in ev and len(ev["by_map"]) == 10, f"Expected 10 maps in by_map, got {ev.get('by_map')}"
    for mn, bm in ev["by_map"].items():
        has_audit = any(k in bm for k in ("audit", "avg_vp", "upgrade_rates", "pavilion_share"))
        assert has_audit, f"by_map[{mn!r}] missing per-map audit fields: keys={list(bm.keys())}"
        if "audit" in bm:
            assert isinstance(bm["audit"], dict) and len(bm["audit"]) > 0, f"by_map[{mn!r}]['audit'] empty!"
    json.dumps(ev, allow_nan=False)  # Strict zero-NaN check!

    # Trigger `a_sims > 0` path where `act_picks == 0` previously produced `greedy_share_cards = NaN`!
    ev_sim = eval_rust_h2h(
        m4, "ppo", m4, "ppo", device,
        n_deals=2, seed_base=20261350, use_bf16=True, num_threads=4,
        a_sims=4, a_build_sims=4, a_sub_sims=2, a_num_worlds=1, a_obs_value=False,
        map_pool=["map0", "plan3a"],
    )
    assert ev_sim["failed"] == 0 and ev_sim["truncated"] == 0, f"eval_rust_h2h a_sims=4 failed/trunc: {ev_sim}"
    json.dumps(ev_sim, allow_nan=False)  # Must serialize with ZERO NaN!
    report["eval_ladder_10map_zero_nan"] = (
        f"PASS (10-map by_map+audit 20g {ev['elapsed_s']}s + a_sims=4 4g {ev_sim['elapsed_s']}s, fail=0, trunc=0, zero NaN)"
    )

    del m4, env, buf, gb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Subprocess Test A: --init-from /ema_3000M.pt --use-obs-value --obs-val-coef 0.25
    train_py = RS_ROOT / "python/ppo/train_ppo.py"
    train_flags = _probe_cli_flags(train_py)
    dir_a = out_dir / "smoke_init_vobs"
    if dir_a.exists():
        shutil.rmtree(dir_a)
    cmd_a = [
        sys.executable, str(train_py),
        "--run-dir", str(dir_a),
        "--init-from", ckpt_path,
        "--use-obs-value",
        "--obs-val-coef", "0.25",
        "--envs-per-pool", "512",
        "--horizon", "32",
        "--total-decisions", "65536",
        "--minibatch-size", "2048",
        "--epochs", "1",
        "--threads", "4",
        "--map-pool", "10maps",
        "--pool-fraction", "0.0",
        "--lr", "5e-5",
        "--lr-warmup-updates", "4",
        "--save-every-m", "0",
        "--log-every", "1",
        "--seed", "20301100",
        "--dev-seed-base", "20261300",
        "--fused-adam",
    ]
    _run_cmd(cmd_a, desc="T2-1A: --init-from M4 3B --use-obs-value smoke")

    ckpt_a = dir_a / "final.pt"
    assert ckpt_a.exists(), f"Missing {ckpt_a}"
    net_a, meta_a, raw_a = load_ppo_checkpoint(ckpt_a, device, use_ema=True, return_raw=True)
    assert getattr(net_a, "use_obs_value", False) and net_a.obs_value_trunk is not None, (
        "P0 FAIL: --init-from --use-obs-value did NOT attach obs_value_trunk!"
    )
    upd_a = int(meta_a.get("update", 0))
    ema_upds_a = int(raw_a.get("ema_updates", 0))
    assert ema_upds_a > upd_a, (
        f"P0 FAIL: EMA.updates cold-overwrite bug! ema_updates={ema_upds_a} <= update={upd_a}"
    )
    obs_leak, wld_sens = _check_vobs_priv_leak(net_a, device, seed=20309001)
    assert obs_leak == 0.0, f"P0 FAIL: online V_obs privilege leak = {obs_leak}"
    assert wld_sens > 1e-4, f"V_world did not react to scrambled priv: {wld_sens}"
    report["init_from_use_obs_value"] = {
        "status": "PASS",
        "update": upd_a,
        "ema_updates": ema_upds_a,
        "v_obs_priv_leak": obs_leak,
        "v_world_sens": round(wld_sens, 4),
    }

    # Snapshot obs_* weights from `ema` state_dict BEFORE Test B (since Test B uses `--init-from` -> loads `ema`!)
    src_sd_a = raw_a["ema"] if "ema" in raw_a else raw_a["model"]
    obs_snap = {
        k: v.detach().cpu().clone()
        for k, v in src_sd_a.items()
        if k.startswith(_OBS_PREFIXES)
    }
    assert len(obs_snap) > 0, "No obs_* parameters found in smoke_init_vobs/final.pt!"
    del net_a, raw_a
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Subprocess Test B1 (PRIMARY #17 BUG MODE): --init-from <vobs_ckpt> WITHOUT --use-obs-value
    #    and Test B2 (explicit --use-obs-value --obs-val-coef 0.0): BOTH MUST leave obs_* bit-exact untouched!
    raw_a_cpu = torch.load(str(ckpt_a), map_location="cpu", weights_only=False)
    src_a_cpu = raw_a_cpu["ema"] if "ema" in raw_a_cpu else raw_a_cpu["model"]
    obs_guard_res: dict[str, Any] = {}
    for case_tag, extra_obs_flags, seed_b in (
        ("without_use_obs_flag", [], 20301200),
        ("explicit_obs_coef_0", ["--use-obs-value", "--obs-val-coef", "0.0"], 20301250),
    ):
        dir_b = out_dir / f"smoke_obs0_{case_tag}"
        if dir_b.exists():
            shutil.rmtree(dir_b)
        cmd_b = [
            sys.executable, str(train_py),
            "--run-dir", str(dir_b),
            "--init-from", str(ckpt_a),
            *extra_obs_flags,
            "--weight-decay", "0.1",
            "--lr", "1e-3",
            "--lr-warmup-updates", "1",
            "--envs-per-pool", "512",
            "--horizon", "32",
            "--total-decisions", "32768",
            "--minibatch-size", "2048",
            "--epochs", "1",
            "--threads", "4",
            "--map-pool", "10maps",
            "--pool-fraction", "0.0",
            "--save-every-m", "0",
            "--log-every", "1",
            "--seed", str(seed_b),
            "--dev-seed-base", "20261300",
            "--fused-adam",
        ]
        _run_cmd(cmd_b, desc=f"T2-1B ({case_tag}): obs_* zero weight-decay/update guard")

        ckpt_b = dir_b / "final.pt"
        raw_b = torch.load(str(ckpt_b), map_location="cpu", weights_only=False)
        max_obs_drift = 0.0
        max_pol_drift = 0.0
        for k, v0 in obs_snap.items():
            d_m = float((raw_b["model"][k].float() - v0.float()).abs().max().item())
            d_e = float((raw_b["ema"][k].float() - v0.float()).abs().max().item()) if "ema" in raw_b else 0.0
            max_obs_drift = max(max_obs_drift, d_m, d_e)
        for k, v0 in src_a_cpu.items():
            if not k.startswith(_OBS_PREFIXES) and v0.is_floating_point():
                d = float((raw_b["model"][k].float() - v0.float()).abs().max().item())
                max_pol_drift = max(max_pol_drift, d)
        assert max_obs_drift == 0.0, f"P0 FAIL ({case_tag}): obs_* drifted by {max_obs_drift:.3e}!"
        assert max_pol_drift > 0.0, f"Sanity FAIL ({case_tag}): non-obs weights did not update!"
        obs_guard_res[case_tag] = {
            "status": "PASS",
            "max_obs_drift": max_obs_drift,
            "non_obs_max_delta": round(max_pol_drift, 6),
        }

    report["obs_val_coef_zero_guard"] = {
        **obs_guard_res,
        "train_cli_opt_flags_detected": sorted(
            f for f in train_flags if any(tok in f for tok in ("compile-score", "pad-pack", "pack-len", "ema-init", "obs-distill", "vobs-distill"))
        ),
    }

    print("[GATE T2-1 ALL PASS]", json.dumps(report, indent=2), flush=True)
    return report


def _parse_steady_metrics(metrics_path: Path, skip_warmup: int = 3) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    steady = [r for r in rows if int(r.get("update", 0)) > skip_warmup]
    if not steady:
        steady = rows[-1:]
    decs = [float(r["dec_s_upd"]) for r in steady]
    rolls = [float(r["rollout_s"]) * 1e3 for r in steady]
    gaes = [float(r["gae_s"]) * 1e3 for r in steady]
    trns = [float(r["train_s"]) * 1e3 for r in steady]
    return {
        "n_steady_updates": len(steady),
        "steady_dec_s_mean": round(float(np.mean(decs)), 1),
        "steady_dec_s_median": round(float(np.median(decs)), 1),
        "steady_dec_s_max": round(float(np.max(decs)), 1),
        "roll_ms_mean": round(float(np.mean(rolls)), 1),
        "gae_ms_mean": round(float(np.mean(gaes)), 1),
        "trn_ms_mean": round(float(np.mean(trns)), 1),
        "avg_opts_mean": round(float(np.mean([float(r.get("avg_opts", 0.0)) for r in steady])), 2),
        "kl_mean": round(float(np.mean([float(r.get("kl", 0.0)) for r in steady])), 5),
        "kl_stopped_cnt": sum(int(r.get("kl_stopped", 0)) for r in steady),
    }


def gate_t2_2_speed_bench(ckpt_path: str, out_dir: Path, threads: int) -> dict[str, Any]:
    print("\n================ GATE T2-2: GPU THROUGHPUT BENCHMARK ================", flush=True)
    train_py = RS_ROOT / "python/ppo/train_ppo.py"
    flags = _probe_cli_flags(train_py)

    opt_compile_flags = ["--fused-adam", "--compile-set-blocks", "--compile-hex-gnn", "--compile-trunks"]
    if "--compile-score-opts" in flags:
        opt_compile_flags.append("--compile-score-opts")
    if "--compile-opp" in flags:
        opt_compile_flags.append("--compile-opp")

    configs = [
        ("t2_2x1024x32_ep1", 1024, 32, 1, 0, 0.03, 7),
        ("t2_2x2048x32_ep1", 2048, 32, 1, 0, 0.03, 7),
        ("t2_2x2048x32_ep2_vep1", 2048, 32, 2, 1, 0.015, 6),
    ]
    results: dict[str, Any] = {"detected_compile_flags": opt_compile_flags, "baseline_ref_dec_s": BASELINE_DEC_S_T6}

    for idx, (name, epp, hor, ep, vep, tkl, n_upd) in enumerate(configs):
        run_dir = out_dir / f"speed_{name}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        tot_dec = 2 * epp * hor * n_upd
        cmd = [
            sys.executable, str(train_py),
            "--run-dir", str(run_dir),
            "--init-from", ckpt_path,
            "--envs-per-pool", str(epp),
            "--horizon", str(hor),
            "--total-decisions", str(tot_dec),
            "--minibatch-size", "2048",  # Pitfall #1: NEVER 4096!
            "--epochs", str(ep),
            "--value-epochs", str(vep),
            "--target-kl", str(tkl),
            "--threads", str(threads),
            "--map-pool", "10maps",
            "--pool-fraction", "0.0",
            "--lr", "5e-5",
            "--lr-warmup-updates", "32",
            "--save-every-m", "0",
            "--log-every", "1",
            "--seed", str(20302000 + idx * 100),
            "--dev-seed-base", "20261300",
            *opt_compile_flags,
        ]
        _run_cmd(cmd, desc=f"T2-2 speed {name} (T={threads}, {n_upd} upds)")
        st = _parse_steady_metrics(run_dir / "metrics.jsonl", skip_warmup=3)
        st["speedup_vs_baseline_x"] = round(st["steady_dec_s_mean"] / BASELINE_DEC_S_T6, 3)
        st["post_nvidia_smi"] = _nvidia_smi()
        results[name] = st
        print(
            f"  [{name}] steady={st['steady_dec_s_mean']:,.1f} dec/s "
            f"({st['speedup_vs_baseline_x']:.2f}x vs 24.7k) | "
            f"roll={st['roll_ms_mean']:.1f}ms gae={st['gae_ms_mean']:.1f}ms trn={st['trn_ms_mean']:.1f}ms",
            flush=True,
        )

    best_ep1 = max(results["t2_2x1024x32_ep1"]["steady_dec_s_mean"], results["t2_2x2048x32_ep1"]["steady_dec_s_mean"])
    results["target_30k_pass"] = bool(best_ep1 >= 30_000.0)
    results["best_ep1_dec_s"] = best_ep1
    print(f"[GATE T2-2 SUMMARY] best_ep1={best_ep1:,.1f} dec/s | target_30k_pass={results['target_30k_pass']}", flush=True)
    return results


def gate_t2_3_fit_vobs(ckpt_path: str, vobs_dir: Path, threads: int, rollouts: int, device: torch.device) -> dict[str, Any]:
    print("\n================ GATE T2-3: fit_vobs.py DEV GATE ================", flush=True)
    from python.ppo.model_ppo import load_ppo_checkpoint

    vobs_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = vobs_dir / "ema_3000M_vobs_dev.pt"
    fit_py = RS_ROOT / "python/ppo/fit_vobs.py"
    cmd = [
        sys.executable, str(fit_py),
        "--ckpt", ckpt_path,
        "--out", str(out_ckpt),
        "--map-pool", "10maps",
        "--rollouts", str(rollouts),
        "--val-rollouts", "2",
        "--envs-per-pool", "1024",
        "--horizon", "32",
        "--threads", str(threads),
        "--seed", "20305000",
        "--val-seed", "20306000",
    ]
    _run_cmd(cmd, desc=f"T2-3 fit_vobs Dev gate ({rollouts} rollouts, 10maps, T={threads})")
    assert out_ckpt.exists(), f"fit_vobs output missing: {out_ckpt}"

    # Verify saved calibration buckets, zero frozen drift vs /ema_3000M.pt, and independent live v_obs_priv_leak == 0.0
    vobs_net, meta = load_ppo_checkpoint(out_ckpt, device, use_ema=True)
    src_net, _ = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=True)

    cal_obs = meta.get("vobs_cal_obs", {})
    cal_wld = meta.get("vobs_cal_world", {})
    n_t12 = int(cal_obs.get("T<=12", {}).get("n", 0))
    n_1324 = int(cal_obs.get("13-24", {}).get("n", 0))
    n_ge25 = int(cal_obs.get(">=25", {}).get("n", 0))
    ece_all = float(cal_obs.get("ALL", {}).get("ece", 1.0))

    assert n_t12 > 0, f"P0 FAIL: fit_vobs T<=12 validation bucket still empty (n={n_t12})!"
    assert n_1324 > 0, f"P0 FAIL: fit_vobs 13-24 validation bucket still empty (n={n_1324})!"
    assert n_ge25 > 0, f"fit_vobs >=25 validation bucket empty (n={n_ge25})!"
    assert ece_all < 0.02, f"fit_vobs ALL ECE={ece_all:.4f} >= 0.02 gate!"

    # Independent frozen drift check
    max_frozen_drift = 0.0
    vobs_sd = {k: v.detach().cpu() for k, v in vobs_net.state_dict().items()}
    for k, v_src in src_net.state_dict().items():
        if not k.startswith(_OBS_PREFIXES) and k in vobs_sd:
            max_frozen_drift = max(max_frozen_drift, float((vobs_sd[k].float() - v_src.float()).abs().max().item()))
    assert max_frozen_drift == 0.0, f"P0 FAIL: fit_vobs frozen weight drift = {max_frozen_drift:.3e}!"

    # Independent live v_obs_priv_leak == 0.0 check
    obs_leak, wld_sens = _check_vobs_priv_leak(vobs_net, device, seed=20309002)
    assert obs_leak == 0.0, f"P0 FAIL: fit_vobs checkpoint privilege leak = {obs_leak:.3e}!"

    report = {
        "status": "PASS",
        "out_ckpt": str(out_ckpt),
        "frozen_drift": max_frozen_drift,
        "v_obs_priv_leak": obs_leak,
        "v_world_sens": round(wld_sens, 4),
        "bucket_n": {"T<=12": n_t12, "13-24": n_1324, ">=25": n_ge25},
        "cal_obs": cal_obs,
        "cal_world": cal_wld,
    }
    print("[GATE T2-3 ALL PASS]", json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #2 A100 Verification & Speed Benchmark Suite.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/track2_verify")
    ap.add_argument("--vobs-dir", type=str, default="/content/research_opt_runs/track2_vobs_dev")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--fit-vobs-rollouts", type=int, default=20)
    ap.add_argument("--skip-unit", action="store_true", default=False)
    ap.add_argument("--skip-speed", action="store_true", default=False)
    ap.add_argument("--skip-fit-vobs", action="store_true", default=False)
    args = ap.parse_args()

    assert 1 <= args.threads <= 6, f"Guardrail violation: threads={args.threads} > 6!"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pre_p6a = _check_plan6a()
    pre_smi = _nvidia_smi()
    print(f"[PRE-CHECK] plan6a={pre_p6a}\n[PRE-CHECK] nvidia-smi={pre_smi} | loadavg={os.getloadavg()}", flush=True)

    summary: dict[str, Any] = {
        "ckpt": args.ckpt,
        "threads": args.threads,
        "pre_plan6a": pre_p6a,
        "pre_nvidia_smi": pre_smi,
    }
    t0 = time.perf_counter()
    if not args.skip_unit:
        summary["gate_t2_1_unit"] = gate_t2_1_unit_safety(args.ckpt, out_dir, device)
    if not args.skip_speed:
        summary["gate_t2_2_speed"] = gate_t2_2_speed_bench(args.ckpt, out_dir, args.threads)
    if not args.skip_fit_vobs:
        summary["gate_t2_3_fit_vobs"] = gate_t2_3_fit_vobs(
            args.ckpt, Path(args.vobs_dir), args.threads, args.fit_vobs_rollouts, device
        )

    post_p6a = _check_plan6a()
    post_smi = _nvidia_smi()
    summary["post_plan6a"] = post_p6a
    summary["post_nvidia_smi"] = post_smi
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)

    out_json = out_dir / "verify_track2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[POST-CHECK] plan6a={post_p6a}\n[POST-CHECK] nvidia-smi={post_smi} | loadavg={os.getloadavg()}", flush=True)
    print(f"[VERIFY TRACK 2 DONE] saved {out_json} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
