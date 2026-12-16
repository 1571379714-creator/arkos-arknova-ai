#!/usr/bin/env python3
"""Self-contained staging & rollback script for Track #3 & Track #4 Rust + Search Harness layer.

Stacks cleanly ON TOP of Track #1 (`stage_track1.py`) inside `--target` (default `/content/research_opt`),
backing up originals into `<target>/.track3_4_rust_backup/` (idempotently preserving the initial backup)
and enforcing zero SHA256 drift on all untouched guardrail files (`Cargo.toml`, `v17.rs`, `state.rs`,
`python/ppo/*.py`).

Usage:
  python3 stage_track3_4_rust.py --target /content/research_opt
  python3 stage_track3_4_rust.py --target /content/research_opt --dry-run
  python3 stage_track3_4_rust.py --target /content/research_opt --verify-only
  python3 stage_track3_4_rust.py --target /content/research_opt --restore
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
FILES_DIR = SCRIPT_DIR / "files"

# Files that Track #3/#4 Rust layer MUST NEVER touch (verified before & after staging!)
UNTOUCHED_GUARDRAILS = (
    "Cargo.toml",
    "crates/arknova-encode/src/v17.rs",
    "crates/arknova-encode/src/lib.rs",
    "crates/arknova-core/src/state.rs",
    "crates/arknova-search/src/eval_match.rs",
    "python/ppo/buffers.py",
    "python/ppo/eval_ladder.py",
    "python/ppo/fit_vobs.py",
    "python/ppo/gae.py",
    "python/ppo/model_ppo.py",
    "python/ppo/train_ppo.py",
)

# Track #1 prerequisites that MUST already be staged in `--target` before stacking Track #3/#4 Rust
TRACK1_PREREQS = (
    "crates/arknova-core/src/determinize.rs",
    "crates/arknova-core/src/public_events.rs",
    "crates/arknova-search/src/macro_search.rs",
)

# Expected critical files staged by `track3_4_rust` (incl. Tier-1 T1-1 `cuda_graph_policy.py`)
REQUIRED_STAGED_FILES = (
    "crates/arknova-core/src/engine.rs",
    "crates/arknova-core/src/public_events.rs",
    "crates/arknova-py/src/lib.rs",
    "crates/arknova-py/src/ppo_bindings.rs",
    "crates/arknova-py/src/search_bindings.rs",
    "crates/arknova-search/src/lib.rs",
    "crates/arknova-search/src/macro_search.rs",
    "crates/arknova-search/src/opening_det_eval.rs",
    "crates/arknova-search/src/post_leaf.rs",
    "crates/arknova-search/src/ppo_env.rs",
    "python/search/cuda_graph_policy.py",
    "python/search/run_macro_bench.py",
)

FORBIDDEN_TARGET_NAMES = frozenset({"arknova-rs", "oracle"})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_staged_files() -> list[Path]:
    if not FILES_DIR.is_dir():
        raise FileNotFoundError(f"Missing Track #3/#4 Rust files directory: {FILES_DIR}")
    rels = sorted(
        p.relative_to(FILES_DIR)
        for p in FILES_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    if not rels:
        raise RuntimeError(f"No files found under {FILES_DIR}")
    posix_set = {r.as_posix() for r in rels}
    missing = [req for req in REQUIRED_STAGED_FILES if req not in posix_set]
    if missing:
        raise RuntimeError(f"Missing required staged file(s) under {FILES_DIR}: {missing}")
    for rel in rels:
        posix = rel.as_posix()
        if posix in UNTOUCHED_GUARDRAILS or posix.startswith("python/ppo/"):
            raise RuntimeError(f"OWNERSHIP VIOLATION: track3_4_rust must never stage '{posix}'!")
    return rels


def assert_safe_target(target: Path, *, check_prereqs: bool = True) -> None:
    resolved = target.resolve()
    if resolved.name in FORBIDDEN_TARGET_NAMES:
        raise ValueError(
            f"SAFETY REFUSAL: refusing to write into read-only repo '{resolved}'! "
            "Use an isolated copy such as /content/research_opt."
        )
    if not (resolved / "Cargo.toml").is_file() or not (resolved / "crates").is_dir():
        raise ValueError(f"Target '{resolved}' does not look like an arknova-rs workspace copy.")
    if check_prereqs:
        for rel in TRACK1_PREREQS:
            if not (resolved / rel).is_file():
                raise RuntimeError(
                    f"Missing Track #1 prerequisite '{rel}' in {resolved}. "
                    "Run stage_track1.py BEFORE stage_track3_4_rust.py!"
                )
        det_txt = (resolved / "crates/arknova-core/src/determinize.rs").read_text(encoding="utf-8")
        if "constrained_determinize_v2_with_belief" not in det_txt:
            raise RuntimeError(
                "Track #1 determinize.rs (Public-Info v2) not found in target! "
                "Run stage_track1.py BEFORE stage_track3_4_rust.py."
            )


def snapshot_guardrails(target: Path) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for rel in UNTOUCHED_GUARDRAILS:
        p = target / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def do_stage(target: Path, *, dry_run: bool) -> None:
    assert_safe_target(target, check_prereqs=True)
    rels = collect_staged_files()
    pre_guard = snapshot_guardrails(target)

    backup_dir = target / ".track3_4_rust_backup"
    manifest_path = backup_dir / "manifest.json"
    existing_manifest: dict = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    created_new: list[str] = list(existing_manifest.get("created_new", []))
    backed_up: dict[str, str] = dict(existing_manifest.get("backed_up_sha256", {}))
    staged_sha: dict[str, str] = {}

    print(f"[TRACK3_4_RUST STAGE] source={FILES_DIR} -> target={target} ({len(rels)} files, dry_run={dry_run})")
    for rel in rels:
        posix = rel.as_posix()
        src = FILES_DIR / rel
        dst = target / rel
        src_sha = sha256_file(src)
        staged_sha[posix] = src_sha
        existed = dst.is_file()
        dst_sha = sha256_file(dst) if existed else None
        status = "NEW" if not existed else ("UNCHANGED" if dst_sha == src_sha else "UPDATE")
        print(f"  [{status:9s}] {posix} ({src_sha[:12]})")
        if dry_run:
            continue
        if existed:
            bpath = backup_dir / rel
            if not bpath.is_file() and posix not in created_new:
                bpath.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bpath)
                backed_up[posix] = dst_sha or ""
        else:
            if posix not in created_new and posix not in backed_up:
                created_new.append(posix)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    if dry_run:
        print("[DRY-RUN OK] No files were modified.")
        return

    post_guard = snapshot_guardrails(target)
    if pre_guard != post_guard:
        diffs = [k for k in UNTOUCHED_GUARDRAILS if pre_guard[k] != post_guard[k]]
        raise RuntimeError(f"GUARDRAIL VIOLATION: untouched files changed: {diffs}")

    for rel in rels:
        posix = rel.as_posix()
        got = sha256_file(target / rel)
        if got != staged_sha[posix]:
            raise RuntimeError(f"Post-copy SHA256 mismatch on {posix}: {got} != {staged_sha[posix]}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "track": "track3_4_rust",
        "files_staged": [r.as_posix() for r in rels],
        "staged_sha256": staged_sha,
        "backed_up_sha256": backed_up,
        "created_new": sorted(set(created_new)),
        "guardrails_sha256": post_guard,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[TRACK3_4_RUST STAGE OK] staged={len(rels)} backed_up={len(backed_up)} "
        f"new={len(manifest['created_new'])} untouched_guardrails={len(post_guard)} (0 drift)."
    )


def do_verify(target: Path) -> None:
    assert_safe_target(target, check_prereqs=True)
    rels = collect_staged_files()
    mismatches: list[str] = []
    for rel in rels:
        src = FILES_DIR / rel
        dst = target / rel
        if not dst.is_file() or sha256_file(dst) != sha256_file(src):
            mismatches.append(rel.as_posix())
    if mismatches:
        raise RuntimeError(f"Track #3/#4 Rust verify failed on {len(mismatches)} file(s): {mismatches}")
    print(f"[TRACK3_4_RUST VERIFY OK] All {len(rels)} staged files match SHA256 in {target}.")


def do_restore(target: Path) -> None:
    assert_safe_target(target, check_prereqs=False)
    backup_dir = target / ".track3_4_rust_backup"
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No Track #3/#4 Rust backup manifest found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    removed = 0
    for posix in manifest.get("backed_up_sha256", {}):
        bpath = backup_dir / posix
        dst = target / posix
        if bpath.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bpath, dst)
            restored += 1
    for posix in manifest.get("created_new", []):
        dst = target / posix
        if dst.is_file():
            dst.unlink()
            removed += 1
    print(
        f"[TRACK3_4_RUST RESTORE OK] restored={restored} prior files, removed={removed} new files."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage or restore Track #3/#4 Rust + search files.")
    ap.add_argument("--target", type=Path, default=Path("/content/research_opt"))
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--verify-only", action="store_true", default=False)
    ap.add_argument("--restore", action="store_true", default=False)
    args = ap.parse_args()

    if args.restore:
        do_restore(args.target)
    elif args.verify_only:
        do_verify(args.target)
    else:
        do_stage(args.target, dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
