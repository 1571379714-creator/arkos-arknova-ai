
import json, os, subprocess, sys, time
from pathlib import Path

out_dir = Path("/content/opt_pipeline_runs/track4_4map_pilot")
status_path = out_dir / "run_track4_status.json"
log_path = out_dir / "run_track4_orchestrator.log"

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
    "/content/opt_pipeline_runs/staging/bench_t34/run_track4_pipeline.py",
    "--ckpt", "/ema_3000M.pt",
    "--ladder-dir", "/content/opt_pipeline_runs/ckpts",
    "--out-dir", "/content/opt_pipeline_runs/track4_4map_pilot",
    "--threads", "6",
    "--shared-a100",
    "--maps", "plan3a,plan5a,plan6a,plan8a",
    "--w2-maps", "plan2a,plan6a",
    "--w2-deals-per-map", "50",
    "--dev-seed", "20261300",
    "--train-seed-base", "20400001",
    "--a1-decisions", "350000000",
    "--a2-decisions", "350000000",
    "--placement-deals", "40",
    "--oracle-deals", "100",
    "--terminal-anchor-mode", "1",
    "--steps", "w2,a1,placement,a2,oracle",
    "--cuda-graph-policy",
    "--runtime-start-epoch", "1797196382.7",
    "--launch-cutoff-h", "19.5",
    "--pull-cutoff-h", "21.0",
]

t0 = time.time()
status_path.write_text(json.dumps({"state": "running", "wrapper_pid": os.getpid(), "start_ts": t0, "cmd": cmd}, indent=2))
with log_path.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    status_path.write_text(json.dumps({"state": "running", "wrapper_pid": os.getpid(), "child_pid": proc.pid, "start_ts": t0, "cmd": cmd}, indent=2))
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
