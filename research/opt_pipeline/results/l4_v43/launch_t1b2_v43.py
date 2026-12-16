#!/usr/bin/env python3
import json, os, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

TZ8 = timezone(timedelta(hours=8))
out_dir = Path("/content/opt_l4_v43_runs/t1b2_v43")
log_path = out_dir / "t1b2_v43.log"
status_path = out_dir / "runner_status.json"

env = dict(os.environ)
env["PYTHONPATH"] = "/content/opt_l4_v43/pylibs:/content/opt_l4_v43:/content/opt_l4_oracle"
env["ARKNOVA_RS_ROOT"] = "/content/opt_l4_v43"
env["ARKNOVA_ORACLE_ROOT"] = "/content/opt_l4_oracle"
env["ARKNOVA_COOP_LOCK_DIR"] = "/tmp/coop_locks_l4"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    "/content/opt_l4_v43_runs/staging/bench_t34/verify_tier1_plugins.py",
    "--ckpt", "/ema_3000M.pt",
    "--gates", "t1b2",
    "--arms", "t12,t13,t14",
    "--b2-deals", "50",
    "--dev-seed", "20261300",
    "--locked-mode", "1",
    "--g2d-ref-se", "1.48",
    "--cuda-graph-policy",
    "--threads", "10",
    "--out-dir", str(out_dir),
]

t0 = time.time()
st = {
    "state": "RUNNING",
    "wrapper_pid": os.getpid(),
    "cmd": cmd,
    "started_utc8": datetime.now(TZ8).isoformat(),
    "started_epoch": t0,
}
status_path.write_text(json.dumps(st, indent=2), encoding="utf-8")

with log_path.open("w", encoding="utf-8") as lf:
    lf.write(f"[WRAPPER] started_utc8={st['started_utc8']} pid={os.getpid()}\n")
    lf.write(f"[WRAPPER] cmd={' '.join(cmd)}\n")
    lf.flush()
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    st["child_pid"] = proc.pid
    status_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
    rc = proc.wait()
    dt = time.time() - t0
    lf.write(f"\n[WRAPPER] finished_utc8={datetime.now(TZ8).isoformat()} rc={rc} elapsed_s={dt:.1f}\n")
    lf.flush()

st.update({
    "state": "DONE" if rc == 0 else "FAILED",
    "returncode": rc,
    "finished_utc8": datetime.now(TZ8).isoformat(),
    "elapsed_s": round(dt, 1),
})
status_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
