"""Cross-platform local launcher for Ark Nova Web UI with Arkos 2.2 (1.80B) & Arkos 2.2 Universal (600M).

Removes all Windows-only / WSL-only / ROCm-only hardcoded paths:
  1. Downloads & SHA256-verifies Arkos 2.2 (1.80B flagship, 2P Marine Draft all 25 maps)
     and Arkos 2.2 Universal (600M, 3P/4P & Base/Non-Draft/Peaceful) from GitHub Releases.
  2. Optionally builds (--build) the Rust PyO3 extensions (`arknova-rs` for 2.2 and `arknova-rs-u22`
     for 2.2 Universal), Go local backend (with portable overlay.local.json), and SvelteKit frontend automatically.
  3. Starts the local-only server on 127.0.0.1:<port> (remote multiplayer is permanently disabled).

Usage:
  python scripts/play_local.py --device auto --port 18793 --build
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


def _find_rs_ext(crate_dir: Path) -> Path | None:
    for d in (crate_dir / "py_ext", crate_dir / "pylibs", crate_dir / "py_pkg", crate_dir / "target" / "release"):
        if d.is_dir():
            for pat in ("arknova_rs*.so", "arknova_rs*.pyd", "arknova_rs*.dylib"):
                hits = list(d.glob(pat))
                if hits:
                    return hits[0]
    return None


def _build_rust_ext(crate_dir: Path, install_subdir: str) -> Path:
    print(f"[build] Building Rust PyO3 extension in {crate_dir} ...")
    subprocess.run(["cargo", "build", "--release", "-p", "arknova-py"], cwd=crate_dir, check=True)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR") or (crate_dir / "target")) / "release"
    dst_dir = crate_dir / install_subdir
    dst_dir.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system().lower()
    if sys_name == "windows":
        src = target_dir / "arknova_rs.dll"
        dst = dst_dir / "arknova_rs.pyd"
    elif sys_name == "darwin":
        src = target_dir / "libarknova_rs.dylib"
        dst = dst_dir / "arknova_rs.so"
    else:
        src = target_dir / "libarknova_rs.so"
        dst = dst_dir / "arknova_rs.so"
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

    mapping = {
        str((go_dir / "cmd" / "arknova" / "main.go").resolve()): str((ov_dir / "cmd_arknova_main.go").resolve()),
        str((go_dir / "internal" / "server" / "server.go").resolve()): str((ov_dir / "server_server.go").resolve()),
        str((go_dir / "internal" / "server" / "options.go").resolve()): str((ov_dir / "server_options.go").resolve()),
        str((go_dir / "internal" / "server" / "command_preview.go").resolve()): str((ov_dir / "server_command_preview.go").resolve()),
        str((go_dir / "internal" / "server" / "journal.go").resolve()): str((ov_dir / "server_journal.go").resolve()),
        str((go_dir / "internal" / "server" / "undo.go").resolve()): str((ov_dir / "server_undo.go").resolve()),
        str((go_dir / "internal" / "server" / "training.go").resolve()): str((ov_dir / "server_training.go").resolve()),
        str((go_dir / "internal" / "server" / "match_statistics.go").resolve()): str((ov_dir / "server_match_statistics.go").resolve()),
        str((go_dir / "internal" / "server" / "selfplay.go").resolve()): str((ov_dir / "server_selfplay.go").resolve()),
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
    wasm_static = REPO_ROOT / "web-wasm" / "static"
    dst_static = web_src / "static"
    for sub in ("reference-cards", "reference-materials", "card-images"):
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
    ap = argparse.ArgumentParser(
        description="One-command local Ark Nova Web UI launcher (Arkos 2.2 1.80B + Arkos 2.2 Universal 600M)."
    )
    ap.add_argument("--model", default="2.2", help="Primary 2P Marine Draft model alias or .pt path (default: 2.2)")
    ap.add_argument(
        "--no-universal",
        "--no-19",
        dest="no_universal",
        action="store_true",
        help="Skip downloading/building Arkos 2.2 Universal (3P/4P & Base/Non-Draft/Peaceful)",
    )
    ap.add_argument("--models-dir", default=None, help="Directory for model weights (default: ./models)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--port", type=int, default=18793, help="Local HTTP port (bound strictly to 127.0.0.1)")
    ap.add_argument("--build", action="store_true", help="Automatically build Rust, Go, and SvelteKit if missing")
    ap.add_argument("--no-download", action="store_true", help="Do not auto-download missing model checkpoints")
    args = ap.parse_args()

    models_dir = Path(args.models_dir).expanduser().resolve() if args.models_dir else default_models_dir()
    ckpt_primary = ensure_model(args.model, models_dir=models_dir, auto_download=(not args.no_download))
    print(f"[ok] Primary 2P Marine Draft checkpoint ready: {ckpt_primary}")
    ckpt_u22: Path | None = None
    if not args.no_universal:
        ckpt_u22 = ensure_model("2.2-universal", models_dir=models_dir, auto_download=(not args.no_download))
        print(f"[ok] Arkos 2.2 Universal 600M checkpoint ready: {ckpt_u22}")

    v20_dir = REPO_ROOT / "arknova-rs"
    rs_v20 = _find_rs_ext(v20_dir)
    if rs_v20 is None:
        if args.build:
            rs_v20 = _build_rust_ext(v20_dir, "py_ext")
        else:
            raise SystemExit(
                f"Rust Arkos 2.2 extension `arknova_rs` not built yet in {v20_dir}.\n"
                f"Re-run with `--build`, or run:\n"
                f"  cd {v20_dir} && cargo build --release -p arknova-py"
            )
    print(f"[ok] Rust Arkos 2.2 extension: {rs_v20}")

    u22_dir = REPO_ROOT / "arknova-rs-u22"
    rs_u22 = _find_rs_ext(u22_dir)
    if not args.no_universal:
        if rs_u22 is None:
            if args.build:
                rs_u22 = _build_rust_ext(u22_dir, "py_ext")
            else:
                raise SystemExit(
                    f"Rust Arkos 2.2 Universal extension `arknova_rs` not built yet in {u22_dir}.\n"
                    f"Re-run with `--build` (or pass `--no-universal` if you only play 2P Marine Draft with Arkos 2.2)."
                )
        print(f"[ok] Rust Arkos 2.2 Universal extension: {rs_u22}")

    v19_dir = REPO_ROOT / "macro-search" / "v43-mp"
    rs_v19 = _find_rs_ext(v19_dir)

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
    runtime_dir = web18793 / "runtime"
    py_worker = runtime_dir / "tools" / "py_room_worker.py"

    env = dict(os.environ)
    env["ARKNOVA_NATIVE_WORKER"] = "1"
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_dir.resolve())
    env["ARKNOVA_ARKOS22_DIR"] = str((models_dir / "arkos-2.2").resolve())
    env["ARKNOVA_ARKOS20_DIR"] = str((models_dir / "arkos-2.0").resolve())
    env["ARKNOVA_ARKOS20_CKPT"] = str(ckpt_primary.resolve())
    if ckpt_u22 is not None:
        env["ARKNOVA_U22_CKPT"] = str(ckpt_u22.resolve())
    env["ARKNOVA_ARKOS19_DIR"] = str((models_dir / "arkos-1.9").resolve())
    env["ARKNOVA_RS_V20_ROOT"] = str(v20_dir.resolve())
    env["ARKNOVA_RS_V20_PKG"] = str(rs_v20.parent.resolve())
    env["ARKNOVA_RS_U22_ROOT"] = str(u22_dir.resolve())
    if rs_u22 is not None:
        env["ARKNOVA_RS_U22_PKG"] = str(rs_u22.parent.resolve())
    env["ARKNOVA_RS_U19_V43_ROOT"] = str(v19_dir.resolve())
    if rs_v19 is not None:
        env["ARKNOVA_RS_U19_V43_PKG"] = str(rs_v19.parent.resolve())
    if args.device != "auto":
        env["ARKNOVA_FORCE_DEVICE"] = args.device
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(runtime_dir.resolve()), str(oracle_dir.resolve())] + ([existing_pp] if existing_pp else [])
    )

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
    print(f"\n[launch] Ark Nova Local Web UI (Arkos 2.2 1.80B + Arkos 2.2 Universal 600M) -> http://127.0.0.1:{args.port}/play")
    print("[launch] Press Ctrl+C to stop.\n")
    try:
        subprocess.run(cmd, cwd=web18793, env=env, check=True)
    except KeyboardInterrupt:
        print("\n[stop] Server stopped.")


if __name__ == "__main__":
    main()
