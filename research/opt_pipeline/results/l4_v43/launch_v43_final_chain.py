#!/usr/bin/env python3
"""Detached 2-arm auto-chained final MacroSearch v4.3 sequence on Colab L4 (opt-l4-v43)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ8 = timezone(timedelta(hours=8))
RUNS = Path("/content/opt_l4_v43_runs")
STATUS_PATH = RUNS / "v43_final_chain_status.json"
LOG_PATH = RUNS / "v43_final_chain.log"

ARM1_CFG = RUNS / "arm1_v43_t12_t14_dev20261300_cfg.json"
ARM1_OUT = RUNS / "arm1_v43_t12_t14_dev20261300.json"
ARM2_CFG = RUNS / "arm2_v43_holdout20261209_vs_v41_cfg.json"
ARM2_OUT = RUNS / "arm2_v43_holdout20261209_vs_v41.json"

ALL_10_MAPS = ["map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a"]

GEN4_TITAN_BASE = {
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

SPEC_V42_G2D_M1 = {
    **GEN4_TITAN_BASE,
    "terminal_anchor_mode": 1,
    "use_public_info_v2": True,
    "use_packed_obs": True,
}
SPEC_V43_T12_T14 = {
    **SPEC_V42_G2D_M1,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "opp_pikl_eta": 6.0,
}
SPEC_V43_T14_SOLO = {
    **SPEC_V42_G2D_M1,
    "opp_pikl_eta": 6.0,
}
SPEC_V41_PACKED = {
    **GEN4_TITAN_BASE,
    "terminal_anchor_mode": 0,
    "use_public_info_v2": False,
    "use_packed_obs": True,
}

COMMON_JOB = {
    "ckpt_a": "/ema_3000M.pt",
    "ckpt_b": "/ema_3000M.pt",
    "n_deals": 50,
    "num_threads": 10,
    "max_batch_size": 2048,
    "a_obs_value": False,
    "b_obs_value": False,
    "use_packed_obs": True,
    "cuda_graph_policy": True,
    "map_pool": ALL_10_MAPS,
}

env = dict(os.environ)
env["PYTHONPATH"] = "/content/opt_l4_v43/pylibs:/content/opt_l4_v43:/content/opt_l4_oracle"
env["ARKNOVA_RS_ROOT"] = "/content/opt_l4_v43"
env["ARKNOVA_ORACLE_ROOT"] = "/content/opt_l4_oracle"
env["ARKNOVA_COOP_LOCK_DIR"] = "/tmp/coop_locks_l4"
env["RAYON_NUM_THREADS"] = "10"
env["PYTHONUNBUFFERED"] = "1"


def now_utc8() -> str:
    return datetime.now(TZ8).isoformat()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sample_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def run_arm(arm_tag: str, cfg_path: Path, out_path: Path, lf, status: dict) -> tuple[int, float, int]:
    cmd = [
        sys.executable,
        "/content/opt_l4_v43/python/search/run_macro_bench.py",
        str(cfg_path),
        str(out_path),
        "--cuda-graph-policy",
    ]
    lf.write(f"\n[{now_utc8()}] === START {arm_tag} ===\nCMD: {' '.join(cmd)}\n")
    lf.flush()
    stop_evt = threading.Event()
    peak = {"mib": 0}

    def _poll():
        while not stop_evt.is_set():
            m = sample_vram_mib()
            if m > peak["mib"]:
                peak["mib"] = m
            stop_evt.wait(5.0)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd="/content/opt_l4_v43", env=env, stdout=lf, stderr=subprocess.STDOUT)
    status["current_arm"] = arm_tag
    status["current_child_pid"] = proc.pid
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
    rc = proc.wait()
    dt = time.time() - t0
    stop_evt.set()
    th.join(timeout=2.0)
    lf.write(f"[{now_utc8()}] === END {arm_tag} rc={rc} elapsed_s={dt:.1f} peak_vram_mib={peak['mib']} ===\n")
    lf.flush()
    return rc, dt, peak["mib"]


def main() -> None:
    t_all = time.time()
    status: dict = {
        "state": "RUNNING",
        "wrapper_pid": os.getpid(),
        "started_utc8": now_utc8(),
        "current_arm": "init",
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")

    with LOG_PATH.open("w", encoding="utf-8") as lf:
        # Verify strict pylibs isolation before launching anything
        chk = subprocess.run(
            [
                sys.executable,
                "-c",
                "import arknova_rs; print(arknova_rs.__file__); "
                "assert arknova_rs.__file__.startswith('/content/opt_l4_v43/pylibs/')",
            ],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        lf.write(f"[{now_utc8()}] Isolated arknova_rs verified: {chk.stdout.strip()}\n")
        lf.flush()

        # ---------------- ARM 1: t12+t14 vs G2d-m1 on Dev 20261300 ----------------
        arm1_name = "Arm1_v43_t12_t14_vs_G2d_m1_dev20261300"
        arm1_jobs = [{
            "name": arm1_name,
            **COMMON_JOB,
            "seed_base": 20261300,
            "spec_a": SPEC_V43_T12_T14,
            "spec_b": SPEC_V42_G2D_M1,
        }]
        ARM1_CFG.write_text(json.dumps(arm1_jobs, indent=2), encoding="utf-8")
        if ARM1_OUT.exists():
            ARM1_OUT.unlink()

        rc1, dt1, peak1 = run_arm("arm1", ARM1_CFG, ARM1_OUT, lf, status)
        if rc1 != 0 or not ARM1_OUT.is_file():
            status.update({"state": "FAILED_ARM1", "arm1_rc": rc1, "finished_utc8": now_utc8()})
            STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return

        arm1_data = json.loads(ARM1_OUT.read_text(encoding="utf-8"))
        r1 = arm1_data[arm1_name]
        p_vp = float(r1["paired_vp"])
        wr = float(r1["win_rate"])
        gpu_ratio = float(r1["a_gpu_s"]) / max(1e-6, float(r1["b_gpu_s"]))
        fail1 = int(r1["failed"])
        trunc1 = int(r1["truncated"])

        promote_combo = (
            p_vp >= 0.50
            and wr >= 0.51
            and gpu_ratio <= 1.02
            and fail1 == 0
            and trunc1 == 0
        )
        winner_tag = "v43_t12_t14" if promote_combo else "v43_t14_solo"
        winner_spec = SPEC_V43_T12_T14 if promote_combo else SPEC_V43_T14_SOLO

        promotion = {
            "rule": "paired_vp >= +0.50 AND win_rate >= 0.51 AND gpu_ratio <= 1.02 AND fail == 0 AND trunc == 0",
            "arm1_paired_vp": round(p_vp, 4),
            "arm1_win_rate": round(wr, 4),
            "arm1_gpu_ratio": round(gpu_ratio, 4),
            "arm1_failed": fail1,
            "arm1_truncated": trunc1,
            "promote_t12_t14": promote_combo,
            "winner_tag": winner_tag,
        }
        status["arm1"] = {
            "name": arm1_name,
            "out_path": str(ARM1_OUT),
            "sha256": sha256_file(ARM1_OUT),
            "elapsed_s": round(dt1, 1),
            "peak_vram_mib": peak1,
            "finished_utc8": now_utc8(),
        }
        status["promotion"] = promotion
        STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
        lf.write(f"[{now_utc8()}] PROMOTION DECISION: {json.dumps(promotion)}\n")
        lf.flush()

        # ---------------- ARM 2: Winner vs v4.1 packed on Sacred Holdout 20261209 ----------------
        now_dt = datetime.now(TZ8)
        cutoff_start = datetime(2026, 12, 14, 23, 25, 0, tzinfo=TZ8)
        if now_dt > cutoff_start:
            lf.write(f"[{now_utc8()}] ABORT ARM2: past 23:25 UTC+8 safe start cutoff!\n")
            status.update({"state": "STOPPED_BEFORE_ARM2_CUTOFF", "finished_utc8": now_utc8()})
            STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return

        arm2_name = f"Arm2_{winner_tag}_vs_v41_holdout20261209"
        arm2_jobs = [{
            "name": arm2_name,
            **COMMON_JOB,
            "seed_base": 20261209,
            "spec_a": winner_spec,
            "spec_b": SPEC_V41_PACKED,
        }]
        ARM2_CFG.write_text(json.dumps(arm2_jobs, indent=2), encoding="utf-8")
        if ARM2_OUT.exists():
            ARM2_OUT.unlink()

        rc2, dt2, peak2 = run_arm("arm2", ARM2_CFG, ARM2_OUT, lf, status)
        if rc2 != 0 or not ARM2_OUT.is_file():
            status.update({"state": "FAILED_ARM2", "arm2_rc": rc2, "finished_utc8": now_utc8()})
            STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return

        status["arm2"] = {
            "name": arm2_name,
            "winner_tag": winner_tag,
            "out_path": str(ARM2_OUT),
            "sha256": sha256_file(ARM2_OUT),
            "elapsed_s": round(dt2, 1),
            "peak_vram_mib": peak2,
            "finished_utc8": now_utc8(),
        }
        status.update({
            "state": "DONE",
            "current_arm": "done",
            "current_child_pid": None,
            "total_elapsed_s": round(time.time() - t_all, 1),
            "finished_utc8": now_utc8(),
        })
        STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
        lf.write(f"[{now_utc8()}] ALL 2 ARMS COMPLETE (total {status['total_elapsed_s']}s).\n")
        lf.flush()


if __name__ == "__main__":
    main()
