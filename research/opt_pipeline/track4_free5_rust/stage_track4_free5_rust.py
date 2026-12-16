#!/usr/bin/env python3
"""Self-contained staging & rollback script for Track #4 (`M4-Free5`) Rust + Search Harness layer.

Stacks cleanly ON TOP of `track1_v42` (`stage_track1.py`) + `track3_4_rust`
(`stage_track3_4_rust.py`) inside `--target` (default `/content/research_opt`),
verifying exact baseline SHA256s of all 7 overwritten files before staging, backing up originals
into `<target>/.track4_free5_rust_backup/` (idempotently preserving the initial backup), and
enforcing zero SHA256 drift on all untouched guardrail files (`Cargo.toml`, `v17.rs`, `state.rs`,
`engine.rs`, `determinize.rs`, `public_events.rs`, `post_leaf.rs`, `python/ppo/*.py`).

Usage:
  python3 stage_track4_free5_rust.py --target /content/research_opt
  python3 stage_track4_free5_rust.py --target /content/research_opt --dry-run
  python3 stage_track4_free5_rust.py --target /content/research_opt --verify-only
  python3 stage_track4_free5_rust.py --target /content/research_opt --restore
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

# Files that `track4_free5_rust` MUST NEVER touch (verified before & after staging!)
UNTOUCHED_GUARDRAILS = (
    "Cargo.toml",
    "crates/arknova-encode/src/v17.rs",
    "crates/arknova-encode/src/lib.rs",
    "crates/arknova-core/src/state.rs",
    "crates/arknova-core/src/engine.rs",
    "crates/arknova-core/src/determinize.rs",
    "crates/arknova-core/src/public_events.rs",
    "crates/arknova-search/src/post_leaf.rs",
    "crates/arknova-search/src/opening_det_eval.rs",
    "python/search/cuda_graph_policy.py",
    "python/ppo/buffers.py",
    "python/ppo/eval_ladder.py",
    "python/ppo/fit_vobs.py",
    "python/ppo/gae.py",
    "python/ppo/model_ppo.py",
    "python/ppo/train_ppo.py",
)

# Prerequisites from `track1_v42` + `track3_4_rust` that MUST already be staged in `--target`
STACK_PREREQS = (
    "crates/arknova-core/src/determinize.rs",
    "crates/arknova-core/src/public_events.rs",
    "crates/arknova-search/src/post_leaf.rs",
    "crates/arknova-search/src/opening_det_eval.rs",
    "python/search/cuda_graph_policy.py",
)

# Exact baseline SHA256s (upstream `eval_match.rs` + `track3_4_rust` files) expected in `--target`
# prior to stacking `track4_free5_rust`. Idempotent re-runs accept the already-staged SHA256 too.
EXPECTED_BASELINE_SHA256: dict[str, str] = {
    "crates/arknova-search/src/eval_match.rs": (
        "3a7c029739c640b6291317c2b96ae7c158052614c4b3f3ca512120c29d56bb3e"
    ),
    "crates/arknova-search/src/ppo_env.rs": (
        "a37dee46285b8f1d3863e17297030212a5110b5f6db28e9671cb4509e6516939"
    ),
    "crates/arknova-search/src/macro_search.rs": (
        "77011ef4492bbf6855e5579a0a65cddf71f0f2a349b9941636a632cf3f036ad6"
    ),
    "crates/arknova-search/src/lib.rs": (
        "dea4d6f66b78969d459f38f65e1ac3df562efe3ceb7c0596573cca95b1d1fc0a"
    ),
    "crates/arknova-py/src/ppo_bindings.rs": (
        "ba7c4e9db31c2938e26393b7564ab769203445de1c5f7f657f8dad091740b4b0"
    ),
    "crates/arknova-py/src/search_bindings.rs": (
        "3b40a6cc8013441c30bc5b68c6ec90416d053ce5dae2d455b72e803c24688739"
    ),
    "python/search/run_macro_bench.py": (
        "8c96ca544bd006b8ce19c538cac459626839af7fce96084762ff5e8678d0d129"
    ),
}

REQUIRED_STAGED_FILES = tuple(sorted(EXPECTED_BASELINE_SHA256.keys()))

FORBIDDEN_TARGET_NAMES = frozenset({"arknova-rs", "oracle"})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_staged_files() -> list[Path]:
    if not FILES_DIR.is_dir():
        raise FileNotFoundError(f"Missing Track #4 M4-Free5 Rust files directory: {FILES_DIR}")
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
    unexpected = sorted(posix_set - set(REQUIRED_STAGED_FILES))
    if unexpected:
        raise RuntimeError(f"Unexpected extra file(s) under {FILES_DIR}: {unexpected}")
    for rel in rels:
        posix = rel.as_posix()
        if posix in UNTOUCHED_GUARDRAILS or posix.startswith("python/ppo/"):
            raise RuntimeError(f"OWNERSHIP VIOLATION: track4_free5_rust must never stage '{posix}'!")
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
        for rel in STACK_PREREQS:
            if not (resolved / rel).is_file():
                raise RuntimeError(
                    f"Missing stacked prerequisite '{rel}' in {resolved}. "
                    "Run stage_track1.py AND stage_track3_4_rust.py BEFORE stage_track4_free5_rust.py!"
                )
        det_txt = (resolved / "crates/arknova-core/src/determinize.rs").read_text(encoding="utf-8")
        if "constrained_determinize_v2_with_belief" not in det_txt:
            raise RuntimeError(
                "Track #1 determinize.rs (Public-Info v2) not found in target! "
                "Run stage_track1.py AND stage_track3_4_rust.py BEFORE stage_track4_free5_rust.py."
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

    # Strict baseline SHA256 verification before mutating ANY file!
    baseline_errors: list[str] = []
    src_shas: dict[str, str] = {}
    dst_shas: dict[str, str] = {}
    for rel in rels:
        posix = rel.as_posix()
        src = FILES_DIR / rel
        dst = target / rel
        src_sha = sha256_file(src)
        src_shas[posix] = src_sha
        if not dst.is_file():
            baseline_errors.append(f"{posix}: missing in target (expected baseline {EXPECTED_BASELINE_SHA256[posix][:12]})")
            continue
        dst_sha = sha256_file(dst)
        dst_shas[posix] = dst_sha
        exp_base = EXPECTED_BASELINE_SHA256[posix]
        if dst_sha != exp_base and dst_sha != src_sha:
            baseline_errors.append(
                f"{posix}: target sha {dst_sha[:12]} != baseline {exp_base[:12]} (and != staged {src_sha[:12]})"
            )
    if baseline_errors:
        raise RuntimeError(
            "BASELINE SHA256 MISMATCH (ensure stage_track1.py + stage_track3_4_rust.py were applied cleanly):\n  - "
            + "\n  - ".join(baseline_errors)
        )

    backup_dir = target / ".track4_free5_rust_backup"
    manifest_path = backup_dir / "manifest.json"
    existing_manifest: dict = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    backed_up: dict[str, str] = dict(existing_manifest.get("backed_up_sha256", {}))

    print(
        f"[TRACK4_FREE5_RUST STAGE] source={FILES_DIR} -> target={target} "
        f"({len(rels)} files, dry_run={dry_run})"
    )
    for rel in rels:
        posix = rel.as_posix()
        src = FILES_DIR / rel
        dst = target / rel
        src_sha = src_shas[posix]
        dst_sha = dst_shas[posix]
        status = "UNCHANGED" if dst_sha == src_sha else "UPDATE"
        print(f"  [{status:9s}] {posix} (base={EXPECTED_BASELINE_SHA256[posix][:12]} -> {src_sha[:12]})")
        if dry_run:
            continue
        bpath = backup_dir / rel
        if not bpath.is_file():
            bpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, bpath)
            backed_up[posix] = dst_sha
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    if dry_run:
        print("[DRY-RUN OK] Baseline SHA256s verified; no files were modified.")
        return

    post_guard = snapshot_guardrails(target)
    if pre_guard != post_guard:
        diffs = [k for k in UNTOUCHED_GUARDRAILS if pre_guard[k] != post_guard[k]]
        raise RuntimeError(f"GUARDRAIL VIOLATION: untouched files changed: {diffs}")

    for rel in rels:
        posix = rel.as_posix()
        got = sha256_file(target / rel)
        if got != src_shas[posix]:
            raise RuntimeError(f"Post-copy SHA256 mismatch on {posix}: {got} != {src_shas[posix]}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "track": "track4_free5_rust",
        "files_staged": [r.as_posix() for r in rels],
        "expected_baseline_sha256": dict(EXPECTED_BASELINE_SHA256),
        "staged_sha256": src_shas,
        "backed_up_sha256": backed_up,
        "guardrails_sha256": post_guard,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[TRACK4_FREE5_RUST STAGE OK] staged={len(rels)} backed_up={len(backed_up)} "
        f"untouched_guardrails={len(post_guard)} (0 drift)."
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
        raise RuntimeError(
            f"Track #4 M4-Free5 Rust verify failed on {len(mismatches)} file(s): {mismatches}"
        )
    print(f"[TRACK4_FREE5_RUST VERIFY OK] All {len(rels)} staged files match SHA256 in {target}.")


def do_restore(target: Path) -> None:
    assert_safe_target(target, check_prereqs=False)
    backup_dir = target / ".track4_free5_rust_backup"
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No Track #4 M4-Free5 Rust backup manifest found at {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    for posix, exp_sha in manifest.get("backed_up_sha256", {}).items():
        bpath = backup_dir / posix
        dst = target / posix
        if not bpath.is_file():
            raise FileNotFoundError(f"Missing backup file {bpath} during restore!")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bpath, dst)
        got = sha256_file(dst)
        if exp_sha and got != exp_sha:
            raise RuntimeError(f"Post-restore SHA256 mismatch on {posix}: {got} != {exp_sha}")
        restored += 1
    print(
        f"[TRACK4_FREE5_RUST RESTORE OK] restored={restored} files cleanly to pre-stage baseline."
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage or restore Track #4 (M4-Free5) Rust + search files."
    )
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
