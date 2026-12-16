#!/usr/bin/env python3
"""Track #2 100M Dev `20261300` A/B Runner (`ab_track2_epochs.py`).

Controlled single-variable A/B starting from `/ema_3000M.pt` (10-map mirror, 50% selfplay +
50% frozen M4 3B mirror -> 50% WR sweet spot, ZERO `plana` crush games per Pitfall #3,
conservative fine-tuning LR per Pitfall #4, strict `minibatch_size=2048` per Pitfall #1):
  - Arm A (Control)  : `--epochs 1` + online `V_obs` (`--use-obs-value --obs-val-coef 0.25`)
  - Arm B (Treatment): `--epochs 2 --value-epochs 1 --target-kl 0.015` + online `V_obs`

Evaluates both arms (and direct B vs A H2H) on Dev `20261300` 10-map mirror (`n_deals=100` = 200g,
`fail=0, trunc=0`), plus online `V_obs` calibration & `v_obs_priv_leak == 0.0` check on disjoint
val seed `20306000`. Reports ELO/GPU-hour, VP/GPU-hour, and full Iron Law #5 metrics.
NEVER touches reserved holdout seeds `20261209`, `20261219`, `20262000`.
"""
from __future__ import annotations

import argparse
import gc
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

os.environ["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
os.environ["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
os.environ.setdefault("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")

for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")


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


def _probe_cli_flags(script: Path) -> set[str]:
    out = subprocess.check_output([sys.executable, str(script), "--help"], env=_sub_env(), text=True, stderr=subprocess.STDOUT)
    return {tok.rstrip(",)]") for tok in out.split() if tok.startswith("--")}


def _wr_to_elo(wr: float) -> float:
    w = min(0.999, max(0.001, float(wr)))
    return 400.0 * math.log10(w / (1.0 - w))


def _check_plan6a() -> str:
    try:
        out = subprocess.check_output(["pgrep", "-af", "train_ppo|run_plan6a"], text=True, stderr=subprocess.DEVNULL)
        lines = [ln for ln in out.strip().splitlines() if "ab_track2_epochs" not in ln]
        return " | ".join(lines) if lines else "<none>"
    except Exception:
        return "<none>"


def _run_arm(
    arm_name: str,
    run_dir: Path,
    *,
    ckpt: str,
    total_decisions: int,
    envs_per_pool: int,
    horizon: int,
    threads: int,
    epochs: int,
    value_epochs: int,
    target_kl: float,
    seed: int,
    dev_seed: int,
    extra_flags: list[str],
) -> dict[str, Any]:
    train_py = RS_ROOT / "python/ppo/train_ppo.py"
    run_dir.mkdir(parents=True, exist_ok=True)
    tot_m = total_decisions / 1e6
    milestones = ",".join(str(m) for m in (25, 50, 100) if m < tot_m)
    cmd = [
        sys.executable, str(train_py),
        "--run-dir", str(run_dir),
        "--init-from", ckpt,
        "--use-obs-value",
        "--obs-val-coef", "0.25",
        "--envs-per-pool", str(envs_per_pool),
        "--horizon", str(horizon),
        "--minibatch-size", "2048",   # Pitfall #1 hard guard!
        "--epochs", str(epochs),
        "--value-epochs", str(value_epochs),
        "--target-kl", str(target_kl),
        "--threads", str(threads),
        "--map-pool", "10maps",
        "--fixed-opp-ckpts", ckpt,    # 50% mirror selfplay + 50% mirror vs frozen M4 3B (Pitfall #3 safe!)
        "--pool-fraction", "0.50",
        "--lr", "7.5e-5",             # Pitfall #4 conservative fine-tuning LR
        "--lr-min", "2.0e-5",
        "--lr-warmup-updates", "64",
        "--ent-start", "0.0060",
        "--ent-end", "0.0045",
        "--ema-decay", "0.994",
        "--total-decisions", str(total_decisions),
        "--schedule-decisions", str(total_decisions),
        "--save-every-m", "0",
        "--log-every", "10",
        "--seed", str(seed),
        "--dev-seed-base", str(dev_seed),
        *extra_flags,
    ]
    if milestones:
        cmd.extend(["--save-milestones-m", milestones])

    print(f"\n[ARM {arm_name}] Launching ({total_decisions/1e6:.1f}M dec, ep={epochs}, vep={value_epochs}, kl={target_kl}):\n  {' '.join(cmd)}", flush=True)
    log_path = run_dir / "train.log"
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(RS_ROOT), env=_sub_env(), stdout=lf, stderr=subprocess.STDOUT, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-35:])
        raise RuntimeError(f"Arm {arm_name} failed (rc={proc.returncode}):\n{tail}")

    rows = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    steady = [r for r in rows if int(r.get("update", 0)) >= 20] or rows
    final_dec = int(rows[-1]["decisions"]) if rows else total_decisions
    return {
        "arm": arm_name,
        "run_dir": str(run_dir),
        "final_ckpt": str(run_dir / "final.pt"),
        "decisions": final_dec,
        "wall_s": round(wall_s, 1),
        "gpu_hours": round(wall_s / 3600.0, 4),
        "avg_e2e_dec_s": round(final_dec / max(1e-6, wall_s), 1),
        "steady_dec_s": round(float(np.mean([float(r["dec_s_win"]) for r in steady])), 1),
        "steady_kl": round(float(np.mean([float(r["kl"]) for r in steady])), 5),
        "kl_stop_rate": round(float(np.mean([int(r.get("kl_stopped", 0)) for r in steady])), 4),
    }


def _eval_vobs_cal_and_leak(ckpt_path: str, device: torch.device, threads: int, val_seed: int) -> dict[str, Any]:
    from python.ppo.buffers import GpuRolloutBuffer
    from python.ppo.fit_vobs import _compute_bucket_cal, _extract_frozen_inputs
    from python.ppo.model_ppo import load_ppo_checkpoint
    from python.ppo.train_ppo import PipelinedPpoCollector

    net, _ = load_ppo_checkpoint(ckpt_path, device, use_ema=True)
    net.fixed_board_id = None
    net.eval()
    assert getattr(net, "use_obs_value", False) and net.obs_value_trunk is not None, f"{ckpt_path} missing obs_value_trunk!"

    val_envs, val_horizon = 64, 420
    val_buf = GpuRolloutBuffer(max_steps=2 * val_envs * val_horizon, device=device, encoder_version=net.encoder_version, privileged=True)
    val_col = PipelinedPpoCollector(
        envs_per_pool=val_envs, base_seed=val_seed, num_threads=threads,
        encoder_version=net.encoder_version, privileged=True, pool_fraction=0.0,
        max_decisions=2500, device=device, num_pools=2, map_pool=list(ALL_10_MAPS),
    )
    val_col.collect_rollout(
        val_buf, net, None, horizon=val_horizon, use_bf16=(device.type == "cuda"),
        gamma=1.0, lam=1.0, turn_gae=True, margin_reward_coef=0.0, collect_aux=True, aux_boot_weight=0.0,
    )
    n_v = val_buf.cur_steps
    inp_v = _extract_frozen_inputs(net, val_buf, use_bf16=(device.type == "cuda"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        os_h = net.obs_value_trunk(inp_v)
        ov, om = net.value_from_logits(net.obs_val_head(os_h), net.obs_mgn_head(os_h))

    # Strict zero-leak check
    pk0 = max(1, int(val_buf.pack_len_cpu[:64].max()))
    b_real = {
        "scalars": val_buf.scalars[:64], "context": val_buf.context[:64],
        "packed_card_ids": val_buf.packed_card_ids[:64, :pk0],
        "packed_set_extras": val_buf.packed_set_extras[:64, :pk0],
        "packed_slot_kind": val_buf.packed_slot_kind[:64, :pk0],
        "maps_dyn": val_buf.maps_dyn[:64], "maps_bid": val_buf.maps_bid[:64],
        "priv_sets": val_buf.priv_sets[:64], "priv_positions": val_buf.priv_positions[:64],
        "priv_scalars": val_buf.priv_scalars[:64],
    }
    b_scr = dict(b_real)
    b_scr["priv_sets"] = torch.zeros_like(b_real["priv_sets"])
    b_scr["priv_scalars"] = torch.randn_like(b_real["priv_scalars"]) * 10.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        v1, m1 = net.forward_value(b_real, pack_len=pk0, obs_only=True)
        v2, m2 = net.forward_value(b_scr, pack_len=pk0, obs_only=True)
    obs_leak = max(float((v1 - v2).abs().max().item()), float((m1 - m2).abs().max().item()))
    assert obs_leak == 0.0, f"V_obs privilege leak detected: {obs_leak}"

    valid = (val_buf.td_valid[:n_v].cpu().numpy() > 0.5) & (val_buf.aux_valid_gpu[:n_v].cpu().numpy() > 0.5)
    cal = _compute_bucket_cal(
        ov.float().cpu().numpy()[valid], om.float().cpu().numpy()[valid],
        val_buf.ret_win[:n_v].cpu().numpy()[valid], val_buf.ret_mgn[:n_v].cpu().numpy()[valid],
        val_buf.turn_number_cpu[:n_v][valid],
    )
    assert int(cal.get("T<=12", {}).get("n", 0)) > 0, f"V_obs val bucket T<=12 empty: {cal}"
    assert int(cal.get("13-24", {}).get("n", 0)) > 0, f"V_obs val bucket 13-24 empty: {cal}"
    assert int(cal.get(">=25", {}).get("n", 0)) > 0, f"V_obs val bucket >=25 empty: {cal}"
    del net, val_buf, val_col, inp_v
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"v_obs_priv_leak": obs_leak, "cal_obs": cal}


def main() -> None:
    ap = argparse.ArgumentParser(description="100M Dev 20261300 A/B: epochs=1 vs epochs=2/value_epochs=1 + online V_obs.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/ab_track2_epochs")
    ap.add_argument("--total-decisions", type=int, default=100_000_000)
    ap.add_argument("--envs-per-pool", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-deals", type=int, default=100, help="Paired deals on Dev 20261300 (100=200g)")
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--skip-train", action="store_true", default=False)
    args = ap.parse_args()

    assert 1 <= args.threads <= 6, f"Guardrail violation: threads={args.threads} > 6!"
    assert args.dev_seed not in RESERVED_SEEDS, f"Refusing reserved holdout seed {args.dev_seed}!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_py = RS_ROOT / "python/ppo/train_ppo.py"
    flags = _probe_cli_flags(train_py)
    extra_flags = ["--fused-adam", "--compile-set-blocks", "--compile-hex-gnn", "--compile-trunks"]
    for opt_f in ("--compile-score-opts", "--compile-opp"):
        if opt_f in flags:
            extra_flags.append(opt_f)

    print(f"[PRE-CHECK] plan6a={_check_plan6a()} | extra_flags={extra_flags}", flush=True)

    dir_a = out_dir / "arm_a_ep1"
    dir_b = out_dir / "arm_b_ep2_vep1_kl015"
    if not args.skip_train:
        arm_a_info = _run_arm(
            "A_ep1", dir_a, ckpt=args.ckpt, total_decisions=args.total_decisions,
            envs_per_pool=args.envs_per_pool, horizon=args.horizon, threads=args.threads,
            epochs=1, value_epochs=0, target_kl=0.03, seed=20303000, dev_seed=args.dev_seed,
            extra_flags=extra_flags,
        )
        arm_b_info = _run_arm(
            "B_ep2_vep1", dir_b, ckpt=args.ckpt, total_decisions=args.total_decisions,
            envs_per_pool=args.envs_per_pool, horizon=args.horizon, threads=args.threads,
            epochs=2, value_epochs=1, target_kl=0.015, seed=20303000, dev_seed=args.dev_seed,
            extra_flags=extra_flags,
        )
    else:
        arm_a_info = {"arm": "A_ep1", "final_ckpt": str(dir_a / "final.pt"), "gpu_hours": 1.0}
        arm_b_info = {"arm": "B_ep2_vep1", "final_ckpt": str(dir_b / "final.pt"), "gpu_hours": 1.0}

    # Dev 20261300 Paired Evaluation (10-map mirror, fail=0, trunc=0)
    from python.ppo.eval_ladder import eval_rust_h2h, format_eval_line, load_any_model

    m_base, k_base, _ = load_any_model(args.ckpt, device, use_ema=True)
    m_a, k_a, _ = load_any_model(arm_a_info["final_ckpt"], device, use_ema=True)
    m_b, k_b, _ = load_any_model(arm_b_info["final_ckpt"], device, use_ema=True)

    ev_a_vs_base = eval_rust_h2h(
        m_a, k_a, m_base, k_base, device,
        n_deals=args.eval_deals, seed_base=args.dev_seed, use_bf16=True,
        num_threads=args.threads, map_pool=list(ALL_10_MAPS),
    )
    ev_b_vs_base = eval_rust_h2h(
        m_b, k_b, m_base, k_base, device,
        n_deals=args.eval_deals, seed_base=args.dev_seed, use_bf16=True,
        num_threads=args.threads, map_pool=list(ALL_10_MAPS),
    )
    ev_b_vs_a = eval_rust_h2h(
        m_b, k_b, m_a, k_a, device,
        n_deals=args.eval_deals, seed_base=args.dev_seed, use_bf16=True,
        num_threads=args.threads, map_pool=list(ALL_10_MAPS),
    )

    for lbl, ev in (("A_ep1 vs M4_3B", ev_a_vs_base), ("B_ep2_vep1 vs M4_3B", ev_b_vs_base), ("B_ep2_vep1 vs A_ep1", ev_b_vs_a)):
        assert ev["failed"] == 0 and ev["truncated"] == 0, f"Eval failed/trunc on {lbl}: {ev}"
        print(format_eval_line(lbl, ev), flush=True)

    del m_base, m_a, m_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vobs_a = _eval_vobs_cal_and_leak(arm_a_info["final_ckpt"], device, args.threads, val_seed=20306100)
    vobs_b = _eval_vobs_cal_and_leak(arm_b_info["final_ckpt"], device, args.threads, val_seed=20306100)

    elo_a = _wr_to_elo(ev_a_vs_base["win_rate"])
    elo_b = _wr_to_elo(ev_b_vs_base["win_rate"])
    elo_b_vs_a = _wr_to_elo(ev_b_vs_a["win_rate"])
    gh_a = max(1e-4, float(arm_a_info["gpu_hours"]))
    gh_b = max(1e-4, float(arm_b_info["gpu_hours"]))

    summary = {
        "dev_seed": args.dev_seed,
        "total_decisions": args.total_decisions,
        "arm_a": {
            **arm_a_info,
            "vs_base": ev_a_vs_base,
            "elo_vs_base": round(elo_a, 1),
            "elo_per_gpu_hour": round(elo_a / gh_a, 1),
            "vp_per_gpu_hour": round(float(ev_a_vs_base["paired_vp"]) / gh_a, 2),
            "vobs": vobs_a,
        },
        "arm_b": {
            **arm_b_info,
            "vs_base": ev_b_vs_base,
            "elo_vs_base": round(elo_b, 1),
            "elo_per_gpu_hour": round(elo_b / gh_b, 1),
            "vp_per_gpu_hour": round(float(ev_b_vs_base["paired_vp"]) / gh_b, 2),
            "vobs": vobs_b,
        },
        "direct_b_vs_a": {
            **ev_b_vs_a,
            "elo_b_vs_a": round(elo_b_vs_a, 1),
        },
        "post_plan6a": _check_plan6a(),
    }
    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"\n[AB TRACK2 DONE] A(ep1): {elo_a:+.1f} ELO ({elo_a/gh_a:+.1f} ELO/GPU-h) | "
        f"B(ep2/vep1): {elo_b:+.1f} ELO ({elo_b/gh_b:+.1f} ELO/GPU-h) | "
        f"Direct B vs A: {ev_b_vs_a['win_rate']*100:.1f}% ({ev_b_vs_a['paired_vp']:+.2f} VP, p={ev_b_vs_a['p_vp']:.4f}) -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
