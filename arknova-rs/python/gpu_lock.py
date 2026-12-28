"""Resource cooperation GPU heavy-job mutex lock (`RESOURCE_COOP.md` §3.3)."""
from __future__ import annotations

import atexit
import fcntl
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

LOCK_DIR = Path(
    os.environ.get(
        "ARKNOVA_COOP_LOCK_DIR",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/.coop_locks",
    )
)
LOCK_FILE = LOCK_DIR / "gpu_heavy.lock"
STATUS_FILE = LOCK_DIR / "status.json"


@contextmanager
def gpu_heavy_lock(
    desc: str,
    vram_est_gb: float = 3.0,
    owner: str = "workflow_b_arknova_rs",
    wait_timeout_s: float = 60.0,
    poll_interval_s: float = 2.0,
):
    """Acquire non-blocking exclusive flock on `.coop_locks/gpu_heavy.lock`, polling up to `wait_timeout_s`."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o666)
    deadline = time.monotonic() + wait_timeout_s
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                holder = ""
                if STATUS_FILE.exists():
                    try:
                        holder = STATUS_FILE.read_text(encoding="utf-8").strip()
                    except OSError:
                        holder = "<unreadable>"
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"GPU heavy lock held past {wait_timeout_s}s timeout. Current holder: {holder}"
                    )
                print(f"[GPU_LOCK] Waiting for gpu_heavy.lock ({holder})...", flush=True)
                time.sleep(poll_interval_s)

        info = {
            "owner": owner,
            "pid": os.getpid(),
            "vram_est_gb": round(float(vram_est_gb), 2),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "desc": desc,
        }
        my_pid = os.getpid()

        def _cleanup_status_file() -> None:
            try:
                if STATUS_FILE.exists():
                    raw = STATUS_FILE.read_text(encoding="utf-8")
                    try:
                        parsed_pid = json.loads(raw).get("pid")
                    except (ValueError, AttributeError):
                        parsed_pid = None
                    if parsed_pid == my_pid:
                        STATUS_FILE.unlink()
            except OSError:
                pass

        try:
            STATUS_FILE.write_text(json.dumps(info, indent=2), encoding="utf-8")
        except OSError:
            pass
        atexit.register(_cleanup_status_file)

        prev_handlers: dict[int, object] = {}
        if threading.current_thread() is threading.main_thread():
            def _sig_handler(signum, frame):  # type: ignore[no-untyped-def]
                _cleanup_status_file()
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                prev = prev_handlers.get(signum)
                if callable(prev):
                    prev(signum, frame)
                elif signum == signal.SIGINT:
                    raise KeyboardInterrupt()
                else:
                    raise SystemExit(128 + int(signum))

            for _sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    prev_handlers[_sig] = signal.getsignal(_sig)
                    signal.signal(_sig, _sig_handler)
                except (ValueError, OSError):
                    pass

        print(f"[GPU_LOCK] Acquired {LOCK_FILE} ({desc}, vram~{vram_est_gb:.1f} GB)", flush=True)
        yield info
    finally:
        if acquired:
            for _sig, _prev in prev_handlers.items():
                try:
                    signal.signal(_sig, _prev)  # type: ignore[arg-type]
                except (ValueError, OSError):
                    pass
            try:
                atexit.unregister(_cleanup_status_file)
            except Exception:
                pass
            _cleanup_status_file()
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            print(f"[GPU_LOCK] Released {LOCK_FILE}", flush=True)
        os.close(fd)
