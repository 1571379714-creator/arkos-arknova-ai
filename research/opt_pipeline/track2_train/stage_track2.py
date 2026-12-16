#!/usr/bin/env python3
"""Self-contained staging & rollback script for Track #2 (`python/ppo/` GPU acceleration & P0 safety).

Applies the 5 Track #2 files cleanly to `/content/research_opt` (or `--target`), backing up
originals on first apply, verifying SHA256 integrity, compiling bytecode (`py_compile`), and
asserting zero unintended modification to untouched neighbor files (`gae.py`, `gpu_lock.py`, `Cargo.toml`).

Usage on A100:
    python3 stage_track2.py --target /content/research_opt --dry-run
    python3 stage_track2.py --target /content/research_opt
    python3 stage_track2.py --target /content/research_opt --verify-only
    python3 stage_track2.py --target /content/research_opt --rollback
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import shutil
import sys
import time
from pathlib import Path

# Track #2 file scope (strictly `python/ppo/*.py` only — NEVER touches Rust crates or `run_macro_bench.py`)
TRACK2_REL_FILES: tuple[str, ...] = (
    "python/ppo/model_ppo.py",
    "python/ppo/buffers.py",
    "python/ppo/train_ppo.py",
    "python/ppo/fit_vobs.py",
    "python/ppo/eval_ladder.py",
)

# Verified `#27` `/content/research_opt` pre-flight baseline SHA256 hashes
EXPECTED_BASELINE_SHA256: dict[str, str] = {
    "python/ppo/buffers.py": "3ca580e60d3ba6cc5f2d758db392f88b2659d7a6267b8727de9a1d67624dc579",
    "python/ppo/eval_ladder.py": "19e3c61c2969f9c1e88ec1b76967ff0312e6a39955ed16a6851961b0c92510b6",
    "python/ppo/fit_vobs.py": "1f773826b969c45ebcd520880de66d8e1f091f952090e950e548a8ec9fc6200c",
    "python/ppo/model_ppo.py": "42726dd9dac8fbc034bdc4c23484ac35e0068184f3c65e26be488a80d33df3ef",
    "python/ppo/train_ppo.py": "154860130cc7f952431dc268bec22039d33e353bfd471c77965d8d081420f3d1",
}

UNTOUCHED_SENTINELS: tuple[str, ...] = (
    "python/gpu_lock.py",
    "python/ppo/gae.py",
    "Cargo.toml",
)

FORBIDDEN_TARGETS: frozenset[str] = frozenset({
    "/content/arknova-rs",
    "/content/oracle",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.track2_tmp_{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def guard_target(target: Path) -> None:
    resolved = str(target.resolve()).rstrip("/\\")
    if resolved in FORBIDDEN_TARGETS:
        raise RuntimeError(f"SAFETY ABORT: refusing to stage Track #2 into protected directory {resolved!r}!")
    if not target.is_dir():
        raise FileNotFoundError(f"Target directory does not exist: {target}")
    if not (target / "python" / "ppo").is_dir():
        raise FileNotFoundError(f"Target does not look like an arknova-rs checkout (missing python/ppo): {target}")


def verify_staged_sources(files_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in TRACK2_REL_FILES:
        src = files_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing Track #2 staged source file: {src}")
        hashes[rel] = sha256_file(src)
    return hashes


def do_verify_only(target: Path, files_dir: Path) -> None:
    src_hashes = verify_staged_sources(files_dir)
    all_ok = True
    for rel in TRACK2_REL_FILES:
        dst = target / rel
        if not dst.is_file():
            print(f"[MISS] {rel}: missing in {target}")
            all_ok = False
            continue
        dst_h = sha256_file(dst)
        if dst_h == src_hashes[rel]:
            print(f"[MATCH] {rel}: {dst_h[:16]}...")
        elif dst_h == EXPECTED_BASELINE_SHA256.get(rel):
            print(f"[BASELINE] {rel}: still original baseline ({dst_h[:16]}...)")
            all_ok = False
        else:
            print(f"[DIFF] {rel}: target={dst_h[:16]}... != staged={src_hashes[rel][:16]}...")
            all_ok = False
    if not all_ok:
        sys.exit(1)
    print("[VERIFY-ONLY PASS] All 5 Track #2 files match staged SHA256 hashes.")


def do_rollback(target: Path, backup_dir: Path, dry_run: bool) -> None:
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot rollback: missing backup manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_hashes: dict[str, str] = manifest.get("original_sha256", {})
    for rel in TRACK2_REL_FILES:
        b_file = backup_dir / rel
        dst = target / rel
        if not b_file.is_file():
            raise FileNotFoundError(f"Missing backup file for rollback: {b_file}")
        b_hash = sha256_file(b_file)
        if rel in orig_hashes and b_hash != orig_hashes[rel]:
            raise RuntimeError(f"Backup integrity failure for {rel}: {b_hash} != {orig_hashes[rel]}")
        if dry_run:
            print(f"[DRY-RUN ROLLBACK] {b_file} -> {dst} ({b_hash[:16]}...)")
        else:
            atomic_copy(b_file, dst)
            assert sha256_file(dst) == b_hash, f"Rollback SHA256 verification failed on {dst}"
            py_compile.compile(str(dst), doraise=True)
            print(f"[RESTORED] {rel} ({b_hash[:16]}...)")
    print("[ROLLBACK COMPLETE]" if not dry_run else "[DRY-RUN ROLLBACK OK]")


def do_stage(target: Path, files_dir: Path, backup_dir: Path, *, dry_run: bool, force: bool) -> None:
    src_hashes = verify_staged_sources(files_dir)

    # Snapshot untouched sentinels before staging to assert 0 unintended diffs after staging
    sentinel_before: dict[str, str] = {}
    for rel in UNTOUCHED_SENTINELS:
        p = target / rel
        if p.is_file():
            sentinel_before[rel] = sha256_file(p)

    # Pre-flight baseline check on all 5 target files
    target_before: dict[str, str] = {}
    for rel in TRACK2_REL_FILES:
        dst = target / rel
        if not dst.is_file():
            raise FileNotFoundError(f"Expected target file missing: {dst}")
        h_cur = sha256_file(dst)
        target_before[rel] = h_cur
        h_base = EXPECTED_BASELINE_SHA256[rel]
        h_src = src_hashes[rel]
        if h_cur == h_base:
            status = "BASELINE"
        elif h_cur == h_src:
            status = "ALREADY_STAGED"
        else:
            status = "MODIFIED_UNKNOWN"
            if not force:
                raise RuntimeError(
                    f"Target file {dst} has unexpected SHA256 {h_cur} "
                    f"(expected baseline {h_base} or staged {h_src}). Pass --force to override."
                )
        print(f"[PRE-CHECK] {rel}: {status} (cur={h_cur[:12]} -> staged={h_src[:12]})")

    if dry_run:
        print(f"[DRY-RUN] Would back up originals to {backup_dir} and stage {len(TRACK2_REL_FILES)} files into {target}.")
        return

    # Back up originals ONCE (never clobber an existing original backup on idempotent re-run!)
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        for rel in TRACK2_REL_FILES:
            atomic_copy(target / rel, backup_dir / rel)
        manifest = {
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "target": str(target.resolve()),
            "original_sha256": target_before,
            "staged_sha256": src_hashes,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[BACKUP] Saved original 5 files + manifest to {backup_dir}")
    else:
        print(f"[BACKUP] Preserving existing original backup at {backup_dir}")

    # Atomically stage all 5 files and verify SHA256 + py_compile
    for rel in TRACK2_REL_FILES:
        src = files_dir / rel
        dst = target / rel
        atomic_copy(src, dst)
        h_after = sha256_file(dst)
        if h_after != src_hashes[rel]:
            raise RuntimeError(f"Post-copy SHA256 mismatch on {dst}: {h_after} != {src_hashes[rel]}")
        py_compile.compile(str(dst), doraise=True)
        print(f"[STAGED + COMPILED] {rel} ({h_after[:16]}...)")

    # Assert zero unintended modifications to untouched sentinel files
    for rel, h_pre in sentinel_before.items():
        h_post = sha256_file(target / rel)
        if h_post != h_pre:
            raise RuntimeError(f"Untouched sentinel file changed unexpectedly: {rel} ({h_pre} -> {h_post})")

    print(
        f"[TRACK2 STAGE PASS] All {len(TRACK2_REL_FILES)} files staged, SHA256-verified, py_compile PASS; "
        f"{len(sentinel_before)} sentinel files verified untouched."
    )


def main() -> None:
    default_files = Path(__file__).resolve().parent / "files"
    ap = argparse.ArgumentParser(description="Stage or rollback Track #2 (`python/ppo/`) files in `/content/research_opt`.")
    ap.add_argument("--target", type=str, default="/content/research_opt", help="Target arknova-rs clone root")
    ap.add_argument("--files-dir", type=str, default=str(default_files), help="Directory containing staged python/ppo/*.py")
    ap.add_argument("--backup-dir", type=str, default="", help="Backup dir (default: <target>/.backups/track2_orig)")
    ap.add_argument("--verify-only", action="store_true", default=False, help="Only verify SHA256 match against target")
    ap.add_argument("--rollback", action="store_true", default=False, help="Restore original files from backup-dir")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Show planned operations without writing")
    ap.add_argument("--force", action="store_true", default=False, help="Allow staging even if target differs from #27 baseline")
    args = ap.parse_args()

    target = Path(args.target)
    files_dir = Path(args.files_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir.strip() else (target / ".backups" / "track2_orig")

    guard_target(target)
    if args.verify_only:
        do_verify_only(target, files_dir)
    elif args.rollback:
        do_rollback(target, backup_dir, dry_run=args.dry_run)
    else:
        do_stage(target, files_dir, backup_dir, dry_run=args.dry_run, force=args.force)


if __name__ == "__main__":
    main()
