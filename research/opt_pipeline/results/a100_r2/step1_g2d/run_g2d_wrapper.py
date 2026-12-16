
import json, os, subprocess, sys, time
from pathlib import Path

out_dir = Path("/content/opt_pipeline_runs/step1_g2d")
status_path = out_dir / "run_g2d_status.json"
log_path = out_dir / "run_g2d_orchestrator.log"

env = dict(os.environ)
env["PATH"] = "/root/.cargo/bin:" + env.get("PATH", "")
env["CARGO_BUILD_JOBS"] = "6"
env["RAYON_NUM_THREADS"] = "6"
env["ARKNOVA_RS_ROOT"] = "/content/opt_pipeline"
env["ARKNOVA_ORACLE_ROOT"] = "/content/opt_pipeline_oracle"
env["ARKNOVA_STAGE_OPT_ROOT"] = "/content/opt_pipeline_runs/staging"
env["ARKNOVA_COOP_LOCK_DIR"] = "/tmp/coop_locks_opt"
env["ARKNOVA_OPT_COOP_LOCK_DIR"] = "/tmp/coop_locks"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable, "-u",
    "/content/opt_pipeline_runs/staging/bench_t34/run_track3_pipeline.py",
    "--ckpt", "/ema_3000M.pt",
    "--out-dir", "/content/opt_pipeline_runs/step1_g2d",
    "--threads", "6",
    "--shared-a100",
    "--dev-seed", "20261300",
    "--g2d-deals", "50",
    "--steps", "g2d",
    "--cuda-graph-policy",
]

t0 = time.time()
status_path.write_text(json.dumps({
    "state": "running",
    "wrapper_pid": os.getpid(),
    "start_ts": t0,
    "cmd": cmd,
}, indent=2))

with log_path.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    status_path.write_text(json.dumps({
        "state": "running",
        "wrapper_pid": os.getpid(),
        "child_pid": proc.pid,
        "start_ts": t0,
        "cmd": cmd,
    }, indent=2))
    rc = proc.wait()

dt = round(time.time() - t0, 2)
status_path.write_text(json.dumps({
    "state": "done" if rc == 0 else "failed",
    "returncode": rc,
    "wrapper_pid": os.getpid(),
    "child_pid": proc.pid,
    "start_ts": t0,
    "elapsed_s": dt,
    "cmd": cmd,
}, indent=2))
