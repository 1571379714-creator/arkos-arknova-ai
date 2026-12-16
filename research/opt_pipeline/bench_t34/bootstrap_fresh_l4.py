#!/usr/bin/env python3
"""Zero-Assumption Fresh Colab L4 Cold-Start Packager, Chunked Uploader, Remote Bootstrapper & Backup Puller.

Handles the complete lifecycle of running Track #3 (`Vrank-M4`) + Track #4 (`M4-SponII` -> Oracle Gate -> Stage B)
on a brand-new empty Colab L4 (24 GiB, exclusive GPU+CPU) or fallback shared A100 without assuming ANY pre-installed
`/content/arknova-rs`, `/content/oracle`, or `/ema_3000M.pt`.

Hard Safety & Protocol Guardrails:
  1. Strictly READ-ONLY on local `python-marine-draft-20261114/arknova`, `arknova-rs`, and `runs/` archives.
  2. Refuses writing into `/content/arknova-rs`, `/content/arknova_work`, `/content/oracle` (except fresh extract
     when `/content/oracle` is empty), or overwriting an existing `/ema_3000M.pt`.
  3. Colab HTTP PUT chunk limit: strictly `<= 32 MiB` raw bytes per chunk (`~42.7 MiB` base64 JSON < 50 MB limit),
     with `"chunk": 1, 2, ..., -1` on the final piece and 1-level-per-request directory creation (`{"type":"directory"}`).
  4. Proxy token TTL guard: tracks token age and warns/auto-refreshes at `<= 50 min` (`--token-refresh-cmd`).
  5. Wheel installation strictly isolated to `/content/research_opt/pylibs` via `pip install --no-deps --target`
     (NEVER global site-packages, NEVER `--force-reinstall`), with `PATH="/root/.cargo/bin:$PATH"`.
  6. Local NTFS `F:\\` free-space guardrail: refuses packing or pulling backups if free space `< 10.0 GiB`.

Subcommands:
  pack               Create compact tarballs (`oracle_arknova.tar.gz`, `arknova_rs_base.tar.gz`,
                     `opt_pipeline_code.tar.gz`) + verified `bundle_manifest.json` (supports `--dry-run`).
  upload             Upload tarballs & selected `M4` ladder checkpoints via 32 MB raw chunked Colab HTTP PUT.
  remote-setup       Run ON Colab VM: verify SHA256s, extract repos, patch `gpu_lock.py`, run stagers,
                     compile `arknova_rs` wheel (`CARGO_BUILD_JOBS=8` on exclusive L4), install to `pylibs`,
                     and verify isolated import + Track #3/#4 PyO3 symbols.
  emit-remote-setup  Print a ready-to-paste Jupyter cell snippet that invokes `remote-setup` on Colab.
  pull               Pull remote `backup_manifest.json` or explicit files via HTTP GET (`Range` resume + atomic
                     replace for `latest.pt`) while enforcing local `>= 10.0 GiB` free space.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
OPT_PIPELINE_ROOT = SCRIPT_DIR.parent

# Canonical local read-only asset roots (Windows NTFS verified)
DEFAULT_ORACLE_SRC = Path(
    r"F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an"
    r"\outputs\arknova-training\research\python-marine-draft-20261114\arknova"
)
DEFAULT_ARKNOVA_RS_SRC = Path(
    r"F:\OpenAI\Documents\Codex\2026-10-07\referenced-chatgpt-conversation-this-is-an"
    r"\outputs\arknova-training\research\arknova-rs"
)
DEFAULT_NTFS_RUNS = DEFAULT_ARKNOVA_RS_SRC / "runs"
DEFAULT_STAGE_OUT = OPT_PIPELINE_ROOT / "results" / "l4_bundle_staging"

# Hard safety limits
MAX_RAW_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB raw -> ~42.7 MiB base64 JSON (< 50 MB Colab HTTP PUT ceiling)
TOKEN_MAX_AGE_SECONDS = 50 * 60         # 50 minutes (Colab proxy token TTL is ~60 min)
MIN_LOCAL_FREE_GB = 10.0                # Hard F:\ free-space floor
FORBIDDEN_REMOTE_PREFIXES = (
    "content/arknova-rs",
    "content/arknova_work",
)

# Verified local M4 10-map ladder & V_obs inventory (SHA256 12-hex verified against NTFS)
CHECKPOINT_CATALOG: dict[str, dict[str, Any]] = {
    "ema_3000M": {
        "rel_runs": "r2_m4_10map_3b/ema_3000M.pt",
        "expected_sha12": "1788a797c32c",
        "remote_rel": "content/research_opt_runs/ckpts/ema_3000M.pt",
        "symlink_root": "/ema_3000M.pt",
        "role": "Base Anchor (E_B, M4 3B)",
    },
    "ema_3000M_vobs_dev": {
        "abs_override": str(OPT_PIPELINE_ROOT / "results" / "track2" / "ema_3000M_vobs_dev.pt"),
        "expected_sha12": "fdc551ee9f6f",
        "remote_rel": "content/research_opt_runs/ckpts/ema_3000M_vobs_dev.pt",
        "role": "Track #2 Dev V_obs (val_horizon=420, ALL ECE=1.73%)",
    },
    "ema_3000M_vobs": {
        "rel_runs": "r2_m4_10map_3b/ema_3000M_vobs.pt",
        "expected_sha12": "6c2cc000b735",
        "remote_rel": "content/research_opt_runs/ckpts/ema_3000M_vobs.pt",
        "role": "Original Base V_obs (2.6M fit)",
    },
    "ema_500M": {
        "rel_runs": "r2_m4_10map_1b/ema_500M.pt",
        "expected_sha12": "0a95c5728c68",
        "remote_rel": "content/research_opt_runs/ladder/ema_500M.pt",
        "role": "Stage A2 Ladder Rung 1 (500M)",
    },
    "ema_1000M": {
        "rel_runs": "r2_m4_10map_1b/ema_1000M.pt",
        "expected_sha12": "89dc486fd357",
        "remote_rel": "content/research_opt_runs/ladder/ema_1000M.pt",
        "role": "Stage A2 Ladder Rung 2 (1000M)",
    },
    "ema_1500M": {
        "rel_runs": "r2_m4_10map_3b/ema_1500M.pt",
        "expected_sha12": "8233f53f49ae",
        "remote_rel": "content/research_opt_runs/ladder/ema_1500M.pt",
        "role": "Stage A2 Ladder Rung 3 (1500M)",
    },
    "ema_2000M": {
        "rel_runs": "r2_m4_10map_3b/ema_2000M.pt",
        "expected_sha12": "15b8e1955c30",
        "remote_rel": "content/research_opt_runs/ladder/ema_2000M.pt",
        "role": "Stage A2 Ladder Rung 4 (2000M)",
    },
    "ema_2500M": {
        "rel_runs": "r2_m4_10map_3b/ema_2500M.pt",
        "expected_sha12": "223ea28f015f",
        "remote_rel": "content/research_opt_runs/ladder/ema_2500M.pt",
        "role": "Stage A2 Ladder Rung 5 (2500M)",
    },
}

CKPT_PRESETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "day1": ("ema_3000M", "ema_3000M_vobs_dev"),
    "day2": ("ema_3000M", "ema_3000M_vobs_dev", "ema_500M", "ema_1000M", "ema_2000M"),
    "day2_full": ("ema_3000M", "ema_3000M_vobs_dev", "ema_500M", "ema_1000M", "ema_1500M", "ema_2000M", "ema_2500M"),
    "all": tuple(CHECKPOINT_CATALOG.keys()),
}

OPT_CODE_SUBDIRS: tuple[str, ...] = (
    "track1_v42",
    "track2_train",
    "track3_4_rust",
    "track3_4_ppo",
    "track3_vrank",
    "track4_multi",
    "bench_t34",
    "bench",
)

IGNORED_DIR_NAMES = frozenset({
    "__pycache__",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    "target",
    "runs",
    "experiments",
    "wheels",
    "models",
    ".backups",
    ".track1_backup",
    "results",
})
IGNORED_SUFFIXES = frozenset({".pyc", ".pyo", ".pyd", ".so"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_local_disk_free_gb(path: Path, min_gb: float = MIN_LOCAL_FREE_GB) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024**3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"DISK GUARDRAIL ABORT: '{probe}' has only {free_gb:.2f} GiB free (< {min_gb:.2f} GiB floor)!"
        )
    return free_gb


def _is_ignored_rel(rel: Path, *, allow_so: bool = False) -> bool:
    for part in rel.parts[:-1]:
        if part in IGNORED_DIR_NAMES:
            return True
    name = rel.name
    if name in IGNORED_DIR_NAMES:
        return True
    if not allow_so and rel.suffix in IGNORED_SUFFIXES:
        return True
    if allow_so and rel.suffix in (".pyc", ".pyo", ".pyd"):
        return True
    return False


def _collect_oracle_files(oracle_arknova_dir: Path) -> list[tuple[Path, str]]:
    if not (oracle_arknova_dir / "engine.py").is_file() or not (oracle_arknova_dir / "rl" / "encode.py").is_file():
        raise FileNotFoundError(
            f"Oracle directory '{oracle_arknova_dir}' missing engine.py or rl/encode.py! "
            "Pass --oracle-src pointing to .../python-marine-draft-20261114/arknova."
        )
    oracle_data_dir = oracle_arknova_dir.parent / "data"
    if not oracle_data_dir.is_dir() or not (oracle_data_dir / "cards.json").is_file():
        raise FileNotFoundError(
            f"Oracle sibling data directory '{oracle_data_dir}' missing or incomplete (no cards.json)! "
            "Required by arknova-core data.rs under ARKNOVA_ORACLE_ROOT/data."
        )
    out: list[tuple[Path, str]] = []
    for p in sorted(oracle_arknova_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(oracle_arknova_dir)
        if _is_ignored_rel(rel, allow_so=False):
            continue
        out.append((p, f"arknova/{rel.as_posix()}"))
    for p in sorted(oracle_data_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(oracle_data_dir)
        if _is_ignored_rel(rel, allow_so=False):
            continue
        out.append((p, f"data/{rel.as_posix()}"))
    return out


def _collect_arknova_rs_base_files(rs_src: Path) -> list[tuple[Path, str]]:
    for req in ("Cargo.toml", "Cargo.lock", "crates", "python"):
        if not (rs_src / req).exists():
            raise FileNotFoundError(f"Base arknova-rs source '{rs_src}' missing required entry '{req}'!")
    out: list[tuple[Path, str]] = [
        (rs_src / "Cargo.toml", "Cargo.toml"),
        (rs_src / "Cargo.lock", "Cargo.lock"),
    ]
    for sub in ("crates", "python"):
        base = rs_src / sub
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(rs_src)
            if _is_ignored_rel(rel, allow_so=False):
                continue
            out.append((p, rel.as_posix()))
    return out


def _collect_opt_code_files(opt_root: Path) -> tuple[list[tuple[Path, str]], list[str]]:
    out: list[tuple[Path, str]] = []
    present_dirs: list[str] = []
    for sub in OPT_CODE_SUBDIRS:
        d = opt_root / sub
        if not d.is_dir():
            continue
        present_dirs.append(sub)
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(opt_root)
            if _is_ignored_rel(rel, allow_so=False):
                continue
            out.append((p, rel.as_posix()))
    return out, present_dirs


def _write_deterministic_tar_gz(entries: list[tuple[Path, str]], dst: Path) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp_{os.getpid()}")
    raw_bytes = 0
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for src, arcname in entries:
            st = src.stat()
            raw_bytes += st.st_size
            ti = tarfile.TarInfo(name=arcname)
            ti.size = st.st_size
            ti.mtime = int(st.st_mtime)
            ti.mode = 0o755 if src.suffix in (".sh", ".py") else 0o644
            with src.open("rb") as fh:
                tf.addfile(ti, fh)
    os.replace(tmp, dst)
    gz_bytes = dst.stat().st_size
    return {
        "local_path": str(dst),
        "file_count": len(entries),
        "raw_bytes": raw_bytes,
        "gz_bytes": gz_bytes,
        "gz_mb": round(gz_bytes / (1024 * 1024), 3),
        "sha256": sha256_file(dst),
        "chunks_32mb": max(1, (gz_bytes + MAX_RAW_CHUNK_BYTES - 1) // MAX_RAW_CHUNK_BYTES),
    }


def _resolve_checkpoints(runs_dir: Path, preset: str, *, verify_sha: bool) -> dict[str, dict[str, Any]]:
    names = CKPT_PRESETS[preset]
    resolved: dict[str, dict[str, Any]] = {}
    for name in names:
        meta = CHECKPOINT_CATALOG[name]
        if "abs_override" in meta:
            p = Path(meta["abs_override"])
        else:
            p = runs_dir / meta["rel_runs"]
        if not p.is_file():
            raise FileNotFoundError(f"Required checkpoint '{name}' missing at '{p}'")
        sz = p.stat().st_size
        entry: dict[str, Any] = {
            "name": name,
            "local_path": str(p),
            "remote_rel": meta["remote_rel"],
            "role": meta["role"],
            "size_bytes": sz,
            "size_mb": round(sz / (1024 * 1024), 2),
            "chunks_32mb": max(1, (sz + MAX_RAW_CHUNK_BYTES - 1) // MAX_RAW_CHUNK_BYTES),
            "expected_sha12": meta["expected_sha12"],
        }
        if "symlink_root" in meta:
            entry["symlink_root"] = meta["symlink_root"]
        if verify_sha:
            h = sha256_file(p)
            entry["sha256"] = h
            if meta["expected_sha12"] and not h.startswith(meta["expected_sha12"]):
                raise RuntimeError(
                    f"Checkpoint SHA256 mismatch on '{name}' ({p}): got {h[:12]}, expected {meta['expected_sha12']}!"
                )
        resolved[name] = entry
    return resolved


def cmd_pack(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    oracle_src = Path(args.oracle_src).resolve()
    rs_src = Path(args.arknova_rs_src).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    opt_root = Path(args.opt_root).resolve()

    free_gb = check_local_disk_free_gb(out_dir, min_gb=args.min_free_gb)
    oracle_entries = _collect_oracle_files(oracle_src)
    rs_entries = _collect_arknova_rs_base_files(rs_src)
    opt_entries, present_dirs = _collect_opt_code_files(opt_root)

    oracle_raw_mb = sum(p.stat().st_size for p, _ in oracle_entries) / (1024 * 1024)
    rs_raw_mb = sum(p.stat().st_size for p, _ in rs_entries) / (1024 * 1024)
    opt_raw_mb = sum(p.stat().st_size for p, _ in opt_entries) / (1024 * 1024)

    # Anti-bloat sanity guard (prevents accidentally packing target/ or runs/)
    if oracle_raw_mb > 20.0:
        raise RuntimeError(f"Oracle bundle unexpectedly large ({oracle_raw_mb:.1f} MB > 20 MB); check exclusions!")
    if rs_raw_mb > 15.0:
        raise RuntimeError(f"arknova-rs base unexpectedly large ({rs_raw_mb:.1f} MB > 15 MB); check exclusions!")
    if opt_raw_mb > 25.0:
        raise RuntimeError(f"opt_pipeline code unexpectedly large ({opt_raw_mb:.1f} MB > 25 MB); check exclusions!")

    ckpts = _resolve_checkpoints(runs_dir, args.ckpt_set, verify_sha=not args.skip_ckpt_sha)

    opt_arcnames = {arc for _, arc in opt_entries}
    tier1_expected = (
        "track3_4_rust/files/python/search/cuda_graph_policy.py",
        "bench_t34/verify_tier1_plugins.py",
    )
    tier1_missing = [x for x in tier1_expected if x not in opt_arcnames]
    tier1_bundled = len(tier1_missing) == 0

    print(
        f"[PACK] disk_free={free_gb:.2f} GiB | preset={args.ckpt_set} ({len(ckpts)} ckpts) | dry_run={args.dry_run}\n"
        f"  oracle_arknova : {len(oracle_entries):4d} files | {oracle_raw_mb:6.2f} MB raw\n"
        f"  arknova_rs_base: {len(rs_entries):4d} files | {rs_raw_mb:6.2f} MB raw\n"
        f"  opt_pipeline   : {len(opt_entries):4d} files | {opt_raw_mb:6.2f} MB raw | dirs={present_dirs} | "
        f"tier1_plugins_bundled={tier1_bundled}"
        + (f" (missing={tier1_missing})" if tier1_missing else "")
    )
    for k, c in ckpts.items():
        sha_disp = c.get("sha256", c["expected_sha12"])[:12]
        print(
            f"  ckpt {k:18s}: {c['size_mb']:6.2f} MB | {c['chunks_32mb']}x32MB chunks | sha={sha_disp} | -> {c['remote_rel']}"
        )

    if args.dry_run:
        print("[PACK DRY-RUN PASS] Verified all sources, exclusions, disk floor, and checkpoints without writing.")
        return

    tarballs = {
        "oracle_arknova": {
            **_write_deterministic_tar_gz(oracle_entries, out_dir / "oracle_arknova.tar.gz"),
            "remote_rel": "content/research_opt_stage/bundles/oracle_arknova.tar.gz",
            "extract_to": "/content/oracle",
        },
        "arknova_rs_base": {
            **_write_deterministic_tar_gz(rs_entries, out_dir / "arknova_rs_base.tar.gz"),
            "remote_rel": "content/research_opt_stage/bundles/arknova_rs_base.tar.gz",
            "extract_to": "/content/research_opt",
        },
        "opt_pipeline_code": {
            **_write_deterministic_tar_gz(opt_entries, out_dir / "opt_pipeline_code.tar.gz"),
            "remote_rel": "content/research_opt_stage/bundles/opt_pipeline_code.tar.gz",
            "extract_to": "/content/research_opt_stage/opt_pipeline",
            "present_dirs": present_dirs,
            "tier1_plugins_bundled": tier1_bundled,
            "tier1_plugins_missing": tier1_missing,
        },
    }
    manifest = {
        "schema_version": 1,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_raw_chunk_bytes": MAX_RAW_CHUNK_BYTES,
        "ckpt_set": args.ckpt_set,
        "tarballs": tarballs,
        "checkpoints": ckpts,
    }
    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PACK OK] Wrote 3 tarballs + {manifest_path}")
    for name, info in tarballs.items():
        print(f"  {name:18s}: {info['gz_mb']:6.3f} MB gz ({info['chunks_32mb']} chunk) sha={info['sha256'][:12]}")


# ---------------------------------------------------------------------------
# Colab Proxy HTTP Client (Strict <= 32 MiB Raw Chunks + <= 50 min Token Refresh)
# ---------------------------------------------------------------------------


def _normalize_remote_rel(remote_rel: str) -> str:
    rel = remote_rel.strip().lstrip("/")
    if not rel or ".." in rel.split("/"):
        raise ValueError(f"Invalid remote path: {remote_rel!r}")
    for bad in FORBIDDEN_REMOTE_PREFIXES:
        if rel == bad or rel.startswith(bad + "/"):
            raise RuntimeError(f"SAFETY REFUSAL: refusing remote write to protected path '/{rel}'!")
    return rel


class ColabProxyClient:
    """HTTP client for Colab runtime proxy with strict 32 MiB raw chunking & <=50 min token TTL enforcement."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        token_refresh_cmd: str = "",
        max_chunk_bytes: int = MAX_RAW_CHUNK_BYTES,
        token_max_age_s: int = TOKEN_MAX_AGE_SECONDS,
        timeout_s: float = 180.0,
    ) -> None:
        if max_chunk_bytes <= 0 or max_chunk_bytes > MAX_RAW_CHUNK_BYTES:
            raise ValueError(f"max_chunk_bytes={max_chunk_bytes} must be in (0, {MAX_RAW_CHUNK_BYTES}]!")
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.token_refresh_cmd = token_refresh_cmd.strip()
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.token_max_age_s = int(token_max_age_s)
        self.timeout_s = float(timeout_s)
        self.token_issued_mono = time.monotonic()
        self._created_dirs: set[str] = set()

    def ensure_fresh_token(self, *, force: bool = False) -> None:
        age = time.monotonic() - self.token_issued_mono
        if not force and age < self.token_max_age_s:
            return
        if not self.token_refresh_cmd:
            if force:
                raise RuntimeError(
                    f"Colab proxy token rejected/expired (age={age/60:.1f}m) and no --token-refresh-cmd provided! "
                    "Call get_runtime() for a fresh token and resume."
                )
            raise RuntimeError(
                f"Colab proxy token age {age/60:.1f}m >= {self.token_max_age_s/60:.0f}m TTL guard! "
                "Supply --token-refresh-cmd or refresh via get_runtime()."
            )
        print(f"[TOKEN] Refreshing Colab proxy token (age={age/60:.1f}m)...", flush=True)
        out = subprocess.check_output(self.token_refresh_cmd, shell=True, text=True).strip()
        try:
            obj = json.loads(out)
            if isinstance(obj, dict):
                if obj.get("url"):
                    self.base_url = str(obj["url"]).rstrip("/")
                self.token = str(obj["token"]).strip()
            else:
                self.token = out
        except json.JSONDecodeError:
            self.token = out
        if not self.token:
            raise RuntimeError("Token refresh command returned empty token!")
        self.token_issued_mono = time.monotonic()

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
    ) -> tuple[int, bytes, dict[str, str]]:
        self.ensure_fresh_token(force=False)
        url = f"{self.base_url}/{path.lstrip('/')}"
        for attempt in range(2):
            req_headers = {"X-Colab-Runtime-Proxy-Token": self.token}
            if headers:
                req_headers.update(headers)
            req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = resp.read()
                    resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    return resp.status, body, resp_hdrs
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404) and not allow_404 and attempt == 0 and self.token_refresh_cmd:
                    self.ensure_fresh_token(force=True)
                    continue
                if exc.code == 404 and allow_404:
                    return 404, exc.read(), {}
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {err_body}") from exc
        raise RuntimeError(f"Unreachable retry state on {method} {url}")

    def ensure_dir(self, remote_dir: str) -> None:
        """Create remote directories strictly 1 level per request (`PUT /api/contents/{dir}`)."""
        norm = _normalize_remote_rel(remote_dir)
        parts = [p for p in norm.split("/") if p]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            if cur in self._created_dirs:
                continue
            payload = json.dumps({"type": "directory"}).encode("utf-8")
            quoted = urllib.parse.quote(cur, safe="/")
            try:
                self._request(
                    "PUT",
                    f"api/contents/{quoted}",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
            except RuntimeError as exc:
                # Existing directory may return 409/400 depending on Jupyter server build; verify via GET.
                st, _, _ = self._request("GET", f"api/contents/{quoted}?content=0", allow_404=True)
                if st != 200:
                    raise exc
            self._created_dirs.add(cur)

    def upload_file(self, local_path: Path, remote_rel: str) -> dict[str, Any]:
        """Upload a local file via <=32 MiB raw chunked base64 JSON PUT (`chunk=1,2,...,-1`)."""
        norm = _normalize_remote_rel(remote_rel)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file to upload not found: {local_path}")
        parent = "/".join(norm.split("/")[:-1])
        if parent:
            self.ensure_dir(parent)

        size = local_path.stat().st_size
        quoted = urllib.parse.quote(norm, safe="/")
        t0 = time.perf_counter()

        if size <= self.max_chunk_bytes:
            raw = local_path.read_bytes()
            body = json.dumps({
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(raw).decode("ascii"),
            }).encode("utf-8")
            self._request("PUT", f"api/contents/{quoted}", data=body, headers={"Content-Type": "application/json"})
            n_chunks = 1
        else:
            n_chunks = (size + self.max_chunk_bytes - 1) // self.max_chunk_bytes
            with local_path.open("rb") as fh:
                for idx in range(1, n_chunks + 1):
                    raw = fh.read(self.max_chunk_bytes)
                    if not raw:
                        break
                    chunk_num = -1 if idx == n_chunks else idx
                    body = json.dumps({
                        "type": "file",
                        "format": "base64",
                        "chunk": chunk_num,
                        "content": base64.b64encode(raw).decode("ascii"),
                    }).encode("utf-8")
                    self._request(
                        "PUT",
                        f"api/contents/{quoted}",
                        data=body,
                        headers={"Content-Type": "application/json"},
                    )
        dt = time.perf_counter() - t0
        mb = size / (1024 * 1024)
        print(
            f"[UPLOAD OK] {local_path.name} ({mb:.2f} MB, {n_chunks} chunk{'s' if n_chunks != 1 else ''}) "
            f"-> /{norm} ({dt:.1f}s, {mb / max(dt, 1e-3):.1f} MB/s)",
            flush=True,
        )
        return {"remote_rel": norm, "size_bytes": size, "chunks": n_chunks, "elapsed_s": round(dt, 2)}

    def download_file(
        self,
        remote_rel: str,
        local_path: Path,
        *,
        min_free_gb: float = MIN_LOCAL_FREE_GB,
        expected_sha256: str = "",
        chunk_read_bytes: int = 8 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Download a remote file via GET /files/{path} with Range resume and atomic os.replace."""
        norm = remote_rel.strip().lstrip("/")
        check_local_disk_free_gb(local_path.parent, min_gb=min_free_gb)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = local_path.with_name(f".{local_path.name}.part")
        quoted = urllib.parse.quote(norm, safe="/")
        url = f"{self.base_url}/files/{quoted}"

        t0 = time.perf_counter()
        offset = part_path.stat().st_size if part_path.is_file() else 0
        for attempt in range(4):
            self.ensure_fresh_token(force=False)
            headers = {"X-Colab-Runtime-Proxy-Token": self.token}
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = resp.status
                    mode = "ab" if (offset > 0 and status == 206) else "wb"
                    if mode == "wb":
                        offset = 0
                    with part_path.open(mode) as out_fh:
                        while True:
                            buf = resp.read(chunk_read_bytes)
                            if not buf:
                                break
                            out_fh.write(buf)
                            offset += len(buf)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part_path.is_file():
                    break
                if exc.code in (401, 403, 404) and attempt == 0 and self.token_refresh_cmd:
                    self.ensure_fresh_token(force=True)
                    continue
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Download failed (HTTP {exc.code}) for /{norm}") from exc
            except Exception as exc:
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Download failed for /{norm}: {exc}") from exc

        got_sha = sha256_file(part_path)
        if expected_sha256 and got_sha != expected_sha256:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch on downloaded /{norm}: got {got_sha}, expected {expected_sha256}")
        os.replace(part_path, local_path)
        dt = time.perf_counter() - t0
        sz = local_path.stat().st_size
        print(
            f"[PULL OK] /{norm} -> {local_path} ({sz / (1024 * 1024):.2f} MB, sha={got_sha[:12]}, {dt:.1f}s)",
            flush=True,
        )
        return {"remote_rel": norm, "local_path": str(local_path), "size_bytes": sz, "sha256": got_sha}


def _load_token_args(args: argparse.Namespace) -> tuple[str, str]:
    url = args.url.strip()
    token = args.token.strip()
    if args.token_file:
        data = json.loads(Path(args.token_file).read_text(encoding="utf-8"))
        url = url or str(data.get("url", "")).strip()
        token = token or str(data.get("token", "")).strip()
    if not url or not token:
        raise ValueError("Both --url and --token (or --token-file JSON with url/token) are required.")
    return url, token


def cmd_upload(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}. Run `pack` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url, token = _load_token_args(args)
    client = ColabProxyClient(
        url,
        token,
        token_refresh_cmd=args.token_refresh_cmd,
        max_chunk_bytes=int(args.chunk_mb * 1024 * 1024),
    )

    # 1. Upload manifest + bootstrap script itself so Colab VM can run `remote-setup` cleanly
    client.upload_file(manifest_path, "content/research_opt_stage/bundles/bundle_manifest.json")
    client.upload_file(Path(__file__).resolve(), "content/research_opt_stage/bootstrap_fresh_l4.py")

    # 2. Upload base tarballs
    if not args.ckpts_only:
        for name, info in manifest["tarballs"].items():
            client.upload_file(Path(info["local_path"]), info["remote_rel"])

    # 3. Upload checkpoints
    if not args.code_only:
        ckpts: dict[str, dict[str, Any]] = manifest.get("checkpoints", {})
        for name, info in ckpts.items():
            client.upload_file(Path(info["local_path"]), info["remote_rel"])

    # 4. Optional resumable optimizer checkpoint (`latest.pt`) for cross-day renewal
    for extra in args.extra_upload:
        if "=" not in extra:
            raise ValueError(f"--extra-upload must be LOCAL_PATH=REMOTE_REL, got: {extra!r}")
        lp, rp = extra.split("=", 1)
        client.upload_file(Path(lp).resolve(), rp)

    print("[UPLOAD ALL COMPLETE] Ready to run `remote-setup` on Colab VM.")


def cmd_pull(args: argparse.Namespace) -> None:
    url, token = _load_token_args(args)
    client = ColabProxyClient(url, token, token_refresh_cmd=args.token_refresh_cmd)
    local_root = Path(args.local_root).resolve()
    check_local_disk_free_gb(local_root, min_gb=args.min_free_gb)

    pulled: list[dict[str, Any]] = []
    if args.manifest_remote:
        tmp_manifest = local_root / "_remote_backup_manifest.json"
        client.download_file(args.manifest_remote, tmp_manifest, min_free_gb=args.min_free_gb)
        manifest = json.loads(tmp_manifest.read_text(encoding="utf-8"))
        items = manifest.get("artifacts", [])
        print(f"[PULL] Remote backup manifest lists {len(items)} artifact(s).", flush=True)
        for item in items:
            rpath = str(item["remote_path"]).lstrip("/")
            rel_dst = str(item["local_rel"]).lstrip("/\\")
            dst = local_root / rel_dst
            want_sha = str(item.get("sha256", ""))
            if dst.is_file() and want_sha and sha256_file(dst) == want_sha:
                print(f"[PULL SKIP-IDENTICAL] {rel_dst} (sha={want_sha[:12]})", flush=True)
                continue
            pulled.append(
                client.download_file(rpath, dst, min_free_gb=args.min_free_gb, expected_sha256=want_sha)
            )

    for pair in args.file:
        if "=" not in pair:
            raise ValueError(f"--file must be REMOTE_REL=LOCAL_REL, got: {pair!r}")
        rpath, lrel = pair.split("=", 1)
        dst = Path(lrel) if Path(lrel).is_absolute() else (local_root / lrel)
        pulled.append(client.download_file(rpath, dst, min_free_gb=args.min_free_gb))

    free_after = check_local_disk_free_gb(local_root, min_gb=args.min_free_gb)
    print(f"[PULL COMPLETE] downloaded={len(pulled)} | local_free={free_after:.2f} GiB")


# ---------------------------------------------------------------------------
# Remote Colab L4 / Shared A100 Cold-Start Setup
# ---------------------------------------------------------------------------


def _patch_gpu_lock_isolated(rs_root: Path) -> None:
    lock_py = rs_root / "python" / "gpu_lock.py"
    if not lock_py.is_file():
        raise FileNotFoundError(f"Expected gpu_lock.py at {lock_py}")
    txt = lock_py.read_text(encoding="utf-8")
    patched = txt
    # Redirect default dir to /tmp/coop_locks_opt and lock file to opt_session2.lock (zero plan6a contention)
    patched = patched.replace(
        '"/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/.coop_locks"',
        '"/tmp/coop_locks_opt"',
    )
    patched = patched.replace('LOCK_FILE = LOCK_DIR / "gpu_heavy.lock"', 'LOCK_FILE = LOCK_DIR / "opt_session2.lock"')
    patched = patched.replace('STATUS_FILE = LOCK_DIR / "status.json"', 'STATUS_FILE = LOCK_DIR / "opt_session2_status.json"')
    if patched == txt and "opt_session2.lock" not in txt:
        raise RuntimeError(f"Failed to patch gpu_lock.py cleanly at {lock_py}; inspect file contents!")
    lock_py.write_text(patched, encoding="utf-8")
    print(f"[REMOTE] Isolated gpu_lock.py verified -> opt_session2.lock ({lock_py})", flush=True)


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_resolved = dst_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            target = (dst_resolved / m.name).resolve()
            if not str(target).startswith(str(dst_resolved)):
                raise RuntimeError(f"Path traversal blocked in tarball {tar_path}: {m.name}")
        tf.extractall(dst_resolved)


def _run_remote_cmd(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path | None = None) -> str:
    print(f"\n[REMOTE CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-50:])
        print(f"[REMOTE FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Remote command failed: {desc} (rc={proc.returncode})")
    print(f"[REMOTE OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _find_stager(stage_opt_root: Path, subdir: str, candidates: tuple[str, ...]) -> Path | None:
    d = stage_opt_root / subdir
    if not d.is_dir():
        return None
    for name in candidates:
        p = d / name
        if p.is_file():
            return p
    found = sorted(d.glob("stage_*.py"))
    return found[0] if found else None


def cmd_remote_setup(args: argparse.Namespace) -> None:
    rs_root = Path(args.rs_root).resolve()
    oracle_root = Path(args.oracle_root).resolve()
    runs_root = Path(args.runs_root).resolve()
    stage_root = Path(args.stage_root).resolve()
    pylibs_root = rs_root / "pylibs"

    # Hard safety check: NEVER mutate /content/arknova-rs or /content/arknova_work
    if rs_root.name in ("arknova-rs", "arknova_work"):
        raise RuntimeError(f"SAFETY REFUSAL: refusing to bootstrap into protected directory {rs_root}!")
    if args.shared_a100 and args.build_jobs > 6:
        raise RuntimeError(f"SAFETY REFUSAL: shared A100 build_jobs={args.build_jobs} > 6!")

    bundles_dir = stage_root / "bundles"
    manifest_path = Path(args.manifest).resolve() if args.manifest else (bundles_dir / "bundle_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing remote bundle_manifest.json at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Create clean directories
    for d in (oracle_root, rs_root, pylibs_root, runs_root, Path("/tmp/coop_locks"), Path("/tmp/coop_locks_opt")):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    env["CARGO_BUILD_JOBS"] = str(int(args.build_jobs))
    env["RAYON_NUM_THREADS"] = str(int(args.build_jobs))
    env["ARKNOVA_RS_ROOT"] = str(rs_root)
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_root)
    env["ARKNOVA_COOP_LOCK_DIR"] = "/tmp/coop_locks_opt"

    # Print VM telemetry
    for label, cmd in (
        ("GPU", ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"]),
        ("Python", [sys.executable, "--version"]),
        ("Disk", ["df", "-h", "/content"]),
    ):
        try:
            out = subprocess.check_output(cmd, env=env, text=True).strip()
            print(f"[REMOTE VM {label}] {out}", flush=True)
        except Exception as exc:
            print(f"[REMOTE VM {label}] <unavailable: {exc}>", flush=True)

    # 2. Verify SHA256s of uploaded tarballs & checkpoints
    for name, info in manifest["tarballs"].items():
        tp = Path("/" + str(info["remote_rel"]).lstrip("/"))
        if not tp.is_file():
            raise FileNotFoundError(f"Missing uploaded tarball '{name}' at {tp}")
        got = sha256_file(tp)
        if got != info["sha256"]:
            raise RuntimeError(f"Tarball SHA256 mismatch for {name}: got {got} != {info['sha256']}")
        print(f"[REMOTE SHA OK] {name} ({got[:12]})", flush=True)

    for name, info in manifest.get("checkpoints", {}).items():
        cp = Path("/" + str(info["remote_rel"]).lstrip("/"))
        if not cp.is_file():
            print(f"[REMOTE WARN] Checkpoint '{name}' not present at {cp} (skipped if --code-only).", flush=True)
            continue
        want = info.get("sha256") or info.get("expected_sha12", "")
        got = sha256_file(cp)
        if want and not got.startswith(want[:12]):
            raise RuntimeError(f"Checkpoint SHA256 mismatch for {name} ({cp}): got {got[:12]} != {want[:12]}")
        print(f"[REMOTE SHA OK] ckpt {name} ({got[:12]}) -> {cp}", flush=True)
        sym = info.get("symlink_root")
        if sym:
            sym_p = Path(sym)
            if not sym_p.exists() and not sym_p.is_symlink():
                sym_p.symlink_to(cp)
                print(f"[REMOTE SYMLINK] {sym_p} -> {cp}", flush=True)

    # 3. Extract base repos cleanly (never clobber existing /content/oracle if already valid)
    if not ((oracle_root / "arknova" / "engine.py").is_file() and (oracle_root / "data" / "cards.json").is_file()):
        _safe_extract_tar(Path("/" + manifest["tarballs"]["oracle_arknova"]["remote_rel"]), oracle_root)
        assert (oracle_root / "arknova" / "engine.py").is_file(), "Oracle extract failed (missing arknova/engine.py)!"
        assert (oracle_root / "data" / "cards.json").is_file(), "Oracle extract failed (missing data/cards.json)!"
        print(f"[REMOTE] Extracted Frozen Python Oracle (arknova/ + data/) -> {oracle_root}", flush=True)
    else:
        print(f"[REMOTE] Preserving existing Frozen Python Oracle at {oracle_root}", flush=True)

    if not args.skip_extract_base:
        _safe_extract_tar(Path("/" + manifest["tarballs"]["arknova_rs_base"]["remote_rel"]), rs_root)
        assert (rs_root / "Cargo.toml").is_file(), "Base arknova-rs extract failed!"
        print(f"[REMOTE] Extracted base arknova-rs -> {rs_root}", flush=True)

    stage_opt_root = stage_root / "opt_pipeline"
    _safe_extract_tar(Path("/" + manifest["tarballs"]["opt_pipeline_code"]["remote_rel"]), stage_opt_root)
    print(f"[REMOTE] Extracted opt_pipeline code -> {stage_opt_root}", flush=True)

    # 4. Patch gpu_lock.py for strict lock isolation
    _patch_gpu_lock_isolated(rs_root)

    # 5. Stage tracks in exact dependency order: Track #2 -> Track #1 -> Track #3/#4 PPO -> Track #3/#4 Rust
    stage_plan = [
        ("track2_train", ("stage_track2.py",), ["--target", str(rs_root), "--force"]),
        ("track1_v42", ("stage_track1.py",), ["--target", str(rs_root)]),
        ("track3_4_ppo", ("stage_track3_4_ppo.py", "stage_ppo.py"), ["--target", str(rs_root)]),
        ("track3_4_rust", ("stage_track3_4_rust.py", "stage_rust.py"), ["--target", str(rs_root)]),
    ]
    for sub, names, extra_flags in stage_plan:
        if args.tracks == "t1t2" and sub.startswith("track3_4"):
            continue
        stager = _find_stager(stage_opt_root, sub, names)
        if stager is None:
            if sub.startswith("track3_4"):
                raise FileNotFoundError(f"Missing required stager under {stage_opt_root / sub}!")
            continue
        # Only pass --force if supported by the stager CLI
        help_txt = subprocess.check_output([sys.executable, str(stager), "--help"], env=env, text=True)
        flags = [f for f in extra_flags if (not f.startswith("--") or f in help_txt)]
        _run_remote_cmd([sys.executable, str(stager), *flags], desc=f"Stage {sub} ({stager.name})", env=env)

    # 6. Verify cargo/rustc/maturin toolchain & build isolated wheel into /content/research_opt/pylibs
    if not args.skip_build:
        if shutil.which("cargo", path=env["PATH"]) is None:
            raise RuntimeError(
                "cargo not found on PATH (checked /root/.cargo/bin)! Install rustup first:\n"
                "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
            )
        if shutil.which("maturin", path=env["PATH"]) is None:
            tools_dir = stage_root / "build_tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            _run_remote_cmd(
                [sys.executable, "-m", "pip", "install", "--target", str(tools_dir), "maturin"],
                desc="Install isolated maturin build tool",
                env=env,
            )
            env["PATH"] = f"{tools_dir / 'bin'}:{env['PATH']}"
            env["PYTHONPATH"] = f"{tools_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")

        wheels_dir = runs_root / "wheels"
        if wheels_dir.exists():
            shutil.rmtree(wheels_dir)
        wheels_dir.mkdir(parents=True, exist_ok=True)

        _run_remote_cmd(
            [
                "maturin", "build", "--release",
                "--manifest-path", str(rs_root / "crates" / "arknova-py" / "Cargo.toml"),
                "--out", str(wheels_dir),
            ],
            desc=f"maturin build --release (CARGO_BUILD_JOBS={args.build_jobs})",
            env=env,
            cwd=rs_root,
        )
        whls = sorted(wheels_dir.glob("arknova_rs-*.whl"), key=lambda p: p.stat().st_mtime)
        if not whls:
            raise RuntimeError(f"No arknova_rs wheel built under {wheels_dir}!")
        whl = whls[-1]

        # Strict isolation: NEVER global pip, NEVER --force-reinstall!
        if pylibs_root.exists():
            shutil.rmtree(pylibs_root)
        pylibs_root.mkdir(parents=True, exist_ok=True)
        _run_remote_cmd(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pylibs_root), str(whl)],
            desc=f"Isolated pip install --no-deps --target {pylibs_root}",
            env=env,
        )

    # 7. Fresh-subprocess import & Track #3/#4 PyO3 ABI smoke verification
    env_verify = dict(env)
    env_verify["PYTHONPATH"] = f"{pylibs_root}:{rs_root}:{oracle_root}"
    req_syms = (
        ["MacroH2HRunner", "PpoVecEnv", "ParityEnv"]
        if args.tracks == "t1t2"
        else [
            "MacroH2HRunner",
            "PpoVecEnv",
            "ParityEnv",
            "OpeningDetEvalRunner",
            "PostLeafCollectorRunner",
            "PostLeafContinuationRunner",
        ]
    )
    check_tier1 = (
        "from python.search.cuda_graph_policy import CudaGraphPolicyRunner; "
        "from python.ppo.model_ppo import compute_mmd_k3_kl, compute_kl_cov_loss, "
        "compute_parseval_penalty, compute_plasticity_diagnostics; "
        if (args.tracks != "t1t2" and (rs_root / "python" / "search" / "cuda_graph_policy.py").is_file())
        else ""
    )
    if args.tracks != "t1t2":
        for req_f in (
            rs_root / "python" / "search" / "cuda_graph_policy.py",
            stage_opt_root / "bench_t34" / "verify_tier1_plugins.py",
        ):
            if not req_f.is_file():
                raise FileNotFoundError(f"Tier-1 plugin artifact missing after remote-setup staging: {req_f}")
    check_code = (
        "import pathlib, arknova_rs; "
        f"{check_tier1}"
        "p = pathlib.Path(arknova_rs.__file__).resolve().as_posix(); "
        f"assert p.startswith({pylibs_root.resolve().as_posix()!r}), f'ISOLATION FAIL: {{p}}'; "
        f"missing = [s for s in {req_syms!r} if not hasattr(arknova_rs, s)]; "
        "assert not missing, f'MISSING PYO3 SYMBOLS: {missing}'; "
        "print('[REMOTE VERIFY PASS]', p, 'symbols_ok=', len("
        f"{req_syms!r}"
        "), 'cuda_graph_policy=', bool("
        f"{bool(check_tier1)!r}"
        "))"
    )
    _run_remote_cmd([sys.executable, "-c", check_code], desc="Verify isolated arknova_rs & PyO3 symbols", env=env_verify)
    print(f"[REMOTE BOOTSTRAP COMPLETE] rs_root={rs_root} pylibs={pylibs_root} stage={stage_opt_root}", flush=True)


def cmd_emit_remote_setup(args: argparse.Namespace) -> None:
    extra = '    "--shared-a100",\n' if args.shared_a100 else ""
    snippet = (
        "# Paste into Colab L4 session `opt-pipeline` after `bootstrap_fresh_l4.py upload` completes:\n"
        "import os, subprocess, sys\n"
        'os.environ["PATH"] = "/root/.cargo/bin:" + os.environ.get("PATH", "")\n'
        'os.environ["ARKNOVA_COOP_LOCK_DIR"] = "/tmp/coop_locks_opt"\n'
        "cmd = [\n"
        '    sys.executable, "/content/research_opt_stage/bootstrap_fresh_l4.py",\n'
        '    "remote-setup",\n'
        f'    "--build-jobs", "{args.build_jobs}",\n'
        f"{extra}"
        "]\n"
        'print("Running:", " ".join(cmd), flush=True)\n'
        "subprocess.run(cmd, check=True)\n"
    )
    print(snippet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fresh Colab L4 Cold-Start Packager, Uploader & Bootstrapper.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack local read-only repos & opt_pipeline code into compact tarballs.")
    p_pack.add_argument("--oracle-src", type=str, default=str(DEFAULT_ORACLE_SRC))
    p_pack.add_argument("--arknova-rs-src", type=str, default=str(DEFAULT_ARKNOVA_RS_SRC))
    p_pack.add_argument("--runs-dir", type=str, default=str(DEFAULT_NTFS_RUNS))
    p_pack.add_argument("--opt-root", type=str, default=str(OPT_PIPELINE_ROOT))
    p_pack.add_argument("--out-dir", type=str, default=str(DEFAULT_STAGE_OUT))
    p_pack.add_argument("--ckpt-set", type=str, default="day2", choices=sorted(CKPT_PRESETS.keys()))
    p_pack.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB)
    p_pack.add_argument("--skip-ckpt-sha", action="store_true", default=False)
    p_pack.add_argument("--dry-run", action="store_true", default=False)
    p_pack.set_defaults(func=cmd_pack)

    p_up = sub.add_parser("upload", help="Upload packed tarballs & checkpoints via <=32 MiB raw chunked HTTP PUT.")
    p_up.add_argument("--manifest", type=str, default=str(DEFAULT_STAGE_OUT / "bundle_manifest.json"))
    p_up.add_argument("--url", type=str, default="")
    p_up.add_argument("--token", type=str, default="")
    p_up.add_argument("--token-file", type=str, default="", help="JSON file with {'url': ..., 'token': ...}")
    p_up.add_argument("--token-refresh-cmd", type=str, default="", help="Command printing fresh token or JSON")
    p_up.add_argument("--chunk-mb", type=float, default=32.0, help="Raw chunk size in MiB (<= 32.0)")
    p_up.add_argument("--code-only", action="store_true", default=False)
    p_up.add_argument("--ckpts-only", action="store_true", default=False)
    p_up.add_argument("--extra-upload", action="append", default=[], help="Extra LOCAL_PATH=REMOTE_REL upload")
    p_up.set_defaults(func=cmd_upload)

    p_rem = sub.add_parser("remote-setup", help="Run ON Colab VM to extract, stage Tracks #1-#4, and build pylibs wheel.")
    p_rem.add_argument("--rs-root", type=str, default="/content/research_opt")
    p_rem.add_argument("--oracle-root", type=str, default="/content/oracle")
    p_rem.add_argument("--runs-root", type=str, default="/content/research_opt_runs")
    p_rem.add_argument("--stage-root", type=str, default="/content/research_opt_stage")
    p_rem.add_argument("--manifest", type=str, default="")
    p_rem.add_argument("--build-jobs", type=int, default=8, help="CARGO_BUILD_JOBS (8 on exclusive L4, <=6 shared A100)")
    p_rem.add_argument("--shared-a100", action="store_true", default=False)
    p_rem.add_argument("--tracks", type=str, default="all", choices=["all", "t1t2"])
    p_rem.add_argument("--skip-extract-base", action="store_true", default=False)
    p_rem.add_argument("--skip-build", action="store_true", default=False)
    p_rem.set_defaults(func=cmd_remote_setup)

    p_emit = sub.add_parser("emit-remote-setup", help="Emit a copy-pasteable Colab execution snippet.")
    p_emit.add_argument("--build-jobs", type=int, default=8)
    p_emit.add_argument("--shared-a100", action="store_true", default=False)
    p_emit.set_defaults(func=cmd_emit_remote_setup)

    p_pull = sub.add_parser("pull", help="Pull remote backup manifest / files with Range resume & 10 GiB disk floor.")
    p_pull.add_argument("--url", type=str, default="")
    p_pull.add_argument("--token", type=str, default="")
    p_pull.add_argument("--token-file", type=str, default="")
    p_pull.add_argument("--token-refresh-cmd", type=str, default="")
    p_pull.add_argument("--manifest-remote", type=str, default="", help="Remote path to backup_manifest.json")
    p_pull.add_argument("--file", action="append", default=[], help="Explicit REMOTE_REL=LOCAL_REL pair")
    p_pull.add_argument("--local-root", type=str, default=str(OPT_PIPELINE_ROOT / "results"))
    p_pull.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB)
    p_pull.set_defaults(func=cmd_pull)

    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
