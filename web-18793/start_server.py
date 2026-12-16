"""Start or inspect the isolated Python 8787 copy server on 127.0.0.1:18793."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORK_DIR.parent.parent
EXE_PATH = WORK_DIR / "bin" / "arknova-python-8787-copy.exe"
WEB_DIR = WORK_DIR / "web_build"
ASSETS_DIR = PROJECT_ROOT / "assets-local"
SAVES_DIR = WORK_DIR / "saves"
LOGS_DIR = WORK_DIR / "logs"
PPO_LIVE_DIR = PROJECT_ROOT / "work" / "ppo-u180-live-20261105"
PY_PYTHON = Path(r"F:\OpenAI\Documents\Codex\.venvs\arkppo\Scripts\python.exe")
PY_WORKER = WORK_DIR / "runtime" / "tools" / "py_room_worker.py"
PID_FILE = LOGS_DIR / "server.pid"
DEPLOY_FILE = LOGS_DIR / "deployment.json"
OUT_LOG = LOGS_DIR / "server.out.log"
ERR_LOG = LOGS_DIR / "server.err.log"


def _health(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


class _MIB_TCPROW_OWNER_PID(ctypes.Structure):
    _fields_ = [
        ("dwState", wintypes.DWORD),
        ("dwLocalAddr", wintypes.DWORD),
        ("dwLocalPort", wintypes.DWORD),
        ("dwRemoteAddr", wintypes.DWORD),
        ("dwRemotePort", wintypes.DWORD),
        ("dwOwningPid", wintypes.DWORD),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def _owner_pid_on_port(host: str, port: int) -> int | None:
    iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)
    size = wintypes.DWORD(0)
    # AF_INET=2, TCP_TABLE_OWNER_PID_LISTENER=3 (or ALL=5)
    iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False, 2, 5, 0)
    if size.value <= 0:
        return None
    buf = (ctypes.c_ubyte * size.value)()
    rc = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, 2, 5, 0)
    if rc != 0:
        return None
    num = wintypes.DWORD.from_buffer(buf, 0).value
    target_ip = socket.inet_aton(host)
    row_size = ctypes.sizeof(_MIB_TCPROW_OWNER_PID)
    for idx in range(num):
        offset = 4 + idx * row_size
        row = _MIB_TCPROW_OWNER_PID.from_buffer(buf, offset)
        if row.dwState != 2:  # MIB_TCP_STATE_LISTEN
            continue
        if socket.ntohs(row.dwLocalPort & 0xFFFF) != port:
            continue
        row_ip = struct.pack("<I", row.dwLocalAddr)
        if row_ip in (target_ip, b"\x00\x00\x00\x00"):
            return int(row.dwOwningPid)
    return None


def _process_exe(pid: int) -> str:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _iter_processes() -> list[tuple[int, int, str]]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if snap in (-1, 0, wintypes.HANDLE(-1).value):
        return []
    out: list[tuple[int, int, str]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            out.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), entry.szExeFile))
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snap)
    return out


def _kill_pid(pid: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
    if not handle:
        return
    try:
        kernel32.TerminateProcess(handle, 1)
    finally:
        kernel32.CloseHandle(handle)


def _stop_server() -> int:
    resolved_exe = EXE_PATH.resolve()
    targets: list[int] = []
    if PID_FILE.is_file():
        txt = PID_FILE.read_text(encoding="ascii", errors="ignore").strip()
        if txt.isdigit():
            pid = int(txt)
            exe = _process_exe(pid)
            if exe and Path(exe).resolve() == resolved_exe:
                targets.append(pid)
    procs = _iter_processes()
    for pid, _ppid, name in procs:
        if name.lower() == EXE_PATH.name.lower() and pid not in targets:
            exe = _process_exe(pid)
            if exe and Path(exe).resolve() == resolved_exe:
                targets.append(pid)
    if not targets:
        print("未发现运行中的 python-8787-copy-20261117 服务进程。")
        PID_FILE.unlink(missing_ok=True)
        return 0
    children_by_parent: dict[int, list[int]] = {}
    for pid, ppid, _name in procs:
        children_by_parent.setdefault(ppid, []).append(pid)
    for pid in targets:
        for child_pid in children_by_parent.get(pid, []):
            _kill_pid(child_pid)
        _kill_pid(pid)
        print(f"已停止进程 PID={pid}")
    PID_FILE.unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18793)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()

    if args.stop:
        return _stop_server()

    for req in (EXE_PATH, WEB_DIR / "index.html", PY_PYTHON, PY_WORKER, PPO_LIVE_DIR / "routes.json"):
        if not req.is_file():
            raise SystemExit(f"缺少必要依赖文件: {req}")

    SAVES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    addr = f"{args.host}:{args.port}"
    health_url = f"http://{addr}/api/health"
    play_url = f"http://{addr}/play"

    owner = _owner_pid_on_port(args.host, args.port)
    if owner is not None:
        exe = _process_exe(owner)
        if Path(exe).resolve() == EXE_PATH.resolve():
            h = _health(health_url)
            if h and h.get("ok"):
                print(f"服务已在运行: PID={owner} URL={play_url} defaultEngine={h.get('defaultEngine')} pythonWorkerReady={h.get('pythonWorkerReady')}")
                return 0
        raise SystemExit(f"端口 {addr} 已被其他进程占用: PID={owner} ({exe})")

    cmd = [
        str(EXE_PATH),
        "-addr", addr,
        "-web", str(WEB_DIR),
        "-saves", str(SAVES_DIR),
        "-assets", str(ASSETS_DIR),
        "-bot", "legacy-full",
        "-ppo-live", str(PPO_LIVE_DIR),
        "-default-engine", "python",
        "-py-python", str(PY_PYTHON),
        "-py-worker", str(PY_WORKER),
        "-resume-bots",
    ]
    out_f = OUT_LOG.open("ab")
    err_f = ERR_LOG.open("ab")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORK_DIR),
        stdin=subprocess.DEVNULL,
        stdout=out_f,
        stderr=err_f,
        creationflags=flags,
        close_fds=True,
    )
    out_f.close()
    err_f.close()

    PID_FILE.write_text(f"{proc.pid}\n", encoding="ascii")

    health = None
    for _ in range(40):
        time.sleep(0.25)
        if proc.poll() is not None:
            err_tail = ERR_LOG.read_text(encoding="utf-8", errors="replace")[-1500:] if ERR_LOG.exists() else ""
            raise SystemExit(f"服务启动失败退出 (code={proc.returncode}):\n{err_tail}")
        h = _health(health_url)
        if h and h.get("ok") and h.get("pythonWorkerReady") and h.get("defaultEngine") == "python":
            health = h
            break

    if health is None:
        proc.terminate()
        raise SystemExit(f"服务在超时内未通过健康检查: {health_url}")

    sha = hashlib.sha256(EXE_PATH.read_bytes()).hexdigest().upper()
    deploy = {
        "pid": proc.pid,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exe": str(EXE_PATH),
        "sha256": sha,
        "engine": "python",
        "defaultEngine": health["defaultEngine"],
        "pythonWorkerReady": health["pythonWorkerReady"],
        "saves": str(SAVES_DIR),
        "url": play_url,
        "healthUrl": health_url,
    }
    DEPLOY_FILE.write_text(json.dumps(deploy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"启动成功: PID={proc.pid} URL={play_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
