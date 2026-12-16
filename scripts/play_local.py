"""Cross-platform local launcher for Ark Nova Web UI with Arkos 1.8 / 1.9 Universal neural AI.

Removes all Windows-only / WSL-only / ROCm-only hardcoded paths:
  1. Downloads & SHA256-verifies Arkos 1.9 Universal (and/or Arkos 1.8) from GitHub Releases.
  2. Optionally builds (--build) the Rust PyO3 module, Go local backend (with 18793 overlay),
     and SvelteKit frontend automatically.
  3. Starts the local-only server on 127.0.0.1:<port> (remote multiplayer is permanently disabled).

Usage:
  python scripts/play_local.py --model 1.9-universal --device auto --port 18793 --build
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arkos_bot_api.models import default_models_dir, ensure_model


def _find_rs_ext(v43_dir: Path) -> Path | None:
    for d in (v43_dir / "pylibs", v43_dir / "py_pkg", v43_dir / "target" / "release"):
        if d.is_dir():
            for pat in ("arknova_rs*.so", "arknova_rs*.pyd", "arknova_rs*.dylib"):
                hits = list(d.glob(pat))
                if hits:
                    return hits[0]
    return None


def _build_rust_ext(v43_dir: Path) -> Path:
    print(f"[build] Building Rust MacroSearch v4.3-MP extension in {v43_dir} ...")
    subprocess.run(["cargo", "build", "--release", "-p", "arknova-py"], cwd=v43_dir, check=True)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR") or (v43_dir / "target")) / "release"
    pylibs = v43_dir / "pylibs"
    pylibs.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system().lower()
    if sys_name == "windows":
        src = target_dir / "arknova_rs.dll"
        dst = pylibs / "arknova_rs.pyd"
    elif sys_name == "darwin":
        src = target_dir / "libarknova_rs.dylib"
        dst = pylibs / "arknova_rs.so"
    else:
        src = target_dir / "libarknova_rs.so"
        dst = pylibs / "arknova_rs.so"
    if not src.is_file():
        raise FileNotFoundError(f"Expected compiled cdylib not found: {src}")
    shutil.copy2(src, dst)
    print(f"[build] Installed {dst}")
    return dst


def _build_go_backend(web18793: Path) -> Path:
    go_dir = web18793 / "go-backend"
    ov_dir = web18793 / "overlay_src"
    bin_dir = web18793 / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "arknova-local.exe" if platform.system().lower() == "windows" else "arknova-local"
    out_bin = bin_dir / exe_name

    # Generate portable relative overlay.json pointing to this machine's checkout!
    mapping = {
        str((go_dir / "cmd" / "arknova" / "main.go").resolve()): str((ov_dir / "cmd_arknova_main.go").resolve()),
        str((go_dir / "internal" / "server" / "server.go").resolve()): str((ov_dir / "server_server.go").resolve()),
        str((go_dir / "internal" / "server" / "options.go").resolve()): str((ov_dir / "server_options.go").resolve()),
        str((go_dir / "internal" / "server" / "command_preview.go").resolve()): str((ov_dir / "server_command_preview.go").resolve()),
        str((go_dir / "internal" / "server" / "undo.go").resolve()): str((ov_dir / "server_undo.go").resolve()),
        str((go_dir / "internal" / "server" / "training.go").resolve()): str((ov_dir / "server_training.go").resolve()),
        str((go_dir / "internal" / "server" / "match_statistics.go").resolve()): str((ov_dir / "server_match_statistics.go").resolve()),
    }
    portable_overlay = bin_dir / "overlay.local.json"
    portable_overlay.write_text(json.dumps({"Replace": mapping}, indent=2), encoding="utf-8")

    print(f"[build] Compiling local Go server -> {out_bin} ...")
    subprocess.run(
        ["go", "build", "-trimpath", f"-overlay={portable_overlay}", "-o", str(out_bin), "./cmd/arknova"],
        cwd=go_dir,
        check=True,
    )
    return out_bin


def _build_frontend(web18793: Path) -> Path:
    web_src = web18793 / "web_src"
    build_dir = web18793 / "web_build"
    # Link/copy Ender-Wiggin icons & card assets from web-wasm/static if web_src/static is empty
    wasm_static = REPO_ROOT / "web-wasm" / "static"
    dst_static = web_src / "static"
    for sub in ("reference-cards", "reference-materials"):
        if (wasm_static / sub).is_dir() and not (dst_static / sub).exists():
            shutil.copytree(wasm_static / sub, dst_static / sub)

    npm = "npm.cmd" if platform.system().lower() == "windows" else "npm"
    print(f"[build] Installing & building SvelteKit frontend in {web_src} ...")
    subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=web_src, check=True)
    env = dict(os.environ)
    env["ARK_LIVE_BUILD"] = "1"
    env["ARK_BUILD_DIR"] = str(build_dir.resolve())
    subprocess.run([npm, "run", "build"], cwd=web_src, env=env, check=True)
    return build_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command local Ark Nova Web UI launcher (Arkos 1.8 / 1.9 Universal).")
    ap.add_argument("--model", default="1.9-universal", help="Primary model alias or .pt path (default: 1.9-universal)")
    ap.add_argument("--also-18", action="store_true", help="Also download Arkos 1.8 Omni 3B & Map0 3B")
    ap.add_argument("--models-dir", default=None, help="Directory for model weights (default: ./models)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--port", type=int, default=18793, help="Local HTTP port (bound strictly to 127.0.0.1)")
    ap.add_argument("--build", action="store_true", help="Automatically build Rust, Go, and SvelteKit if missing")
    ap.add_argument("--no-download", action="store_true", help="Do not auto-download missing model checkpoints")
    args = ap.parse_args()

    models_dir = Path(args.models_dir).expanduser().resolve() if args.models_dir else default_models_dir()
    ckpt_19 = ensure_model(args.model, models_dir=models_dir, auto_download=(not args.no_download))
    print(f"[ok] Primary checkpoint ready: {ckpt_19}")
    if args.also_18:
        for m in ("1.8-omni-3b", "1.8-map0-3b"):
            p = ensure_model(m, models_dir=models_dir, auto_download=(not args.no_download))
            print(f"[ok] Arkos 1.8 checkpoint ready: {p}")

    v43_dir = REPO_ROOT / "macro-search" / "v43-mp"
    rs_ext = _find_rs_ext(v43_dir)
    if rs_ext is None:
        if args.build:
            rs_ext = _build_rust_ext(v43_dir)
        else:
            raise SystemExit(
                f"Rust extension `arknova_rs` not built yet in {v43_dir}.\n"
                f"Re-run with `--build`, or run:\n"
                f"  cd {v43_dir} && cargo build --release -p arknova-py"
            )
    print(f"[ok] Rust MacroSearch extension: {rs_ext}")

    web18793 = REPO_ROOT / "web-18793"
    exe_name = "arknova-local.exe" if platform.system().lower() == "windows" else "arknova-local"
    go_bin = web18793 / "bin" / exe_name
    if not go_bin.is_file():
        if args.build:
            go_bin = _build_go_backend(web18793)
        else:
            raise SystemExit(f"Local Go server binary not built ({go_bin}). Re-run with `--build`.")

    web_build = web18793 / "web_build"
    if not (web_build / "index.html").is_file():
        if args.build:
            web_build = _build_frontend(web18793)
        else:
            raise SystemExit(f"Frontend static build missing ({web_build}). Re-run with `--build`.")

    saves_dir = web18793 / "saves"
    saves_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = REPO_ROOT / "oracle" / "python-marine-draft"
    py_worker = web18793 / "runtime" / "tools" / "py_room_worker.py"

    env = dict(os.environ)
    env["ARKNOVA_NATIVE_WORKER"] = "1"
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_dir.resolve())
    env["ARKNOVA_ARKOS19_DIR"] = str((models_dir / "arkos-1.9").resolve())
    env["ARKNOVA_ARKOS18_DIR"] = str((models_dir / "arkos-1.8").resolve())
    env["ARKNOVA_RS_U19_V43_ROOT"] = str(v43_dir.resolve())
    env["ARKNOVA_RS_U19_V43_PKG"] = str(rs_ext.parent.resolve())
    env["ARKNOVA_RS_V41_PKG"] = str(rs_ext.parent.resolve())
    if args.device != "auto":
        env["ARKNOVA_FORCE_DEVICE"] = args.device
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(oracle_dir.resolve()) + (os.pathsep + existing_pp if existing_pp else "")

    cmd = [
        str(go_bin),
        "-addr", f"127.0.0.1:{args.port}",
        "-web", str(web_build.resolve()),
        "-saves", str(saves_dir.resolve()),
        "-bot", "legacy-full",
        "-default-engine", "python",
        "-py-python", sys.executable,
        "-py-worker", str(py_worker.resolve()),
    ]
    print(f"\n[launch] Ark Nova Local Web UI (Arkos 1.8 / 1.9 Universal) -> http://127.0.0.1:{args.port}/play")
    print("[launch] Press Ctrl+C to stop.\n")
    try:
        subprocess.run(cmd, cwd=web18793, env=env, check=True)
    except KeyboardInterrupt:
        print("\n[stop] Server stopped.")


if __name__ == "__main__":
    main()
