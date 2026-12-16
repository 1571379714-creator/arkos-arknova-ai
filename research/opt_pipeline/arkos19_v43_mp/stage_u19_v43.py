#!/usr/bin/env python3
"""Self-contained staging, verification & rollback script for `Arkos 1.9 Universal` (`u19`)
Multi-Seat (`2P/3P/4P`) `MacroSearch v4.3 / v4.3-MP` (`arkos19_v43_mp`).

Stacks cleanly onto an isolated copy of `/root/arknova-rs-u19` (`dd34911`) at `--target`
(default `/root/arknova-rs-u19-v43`), hard-refusing protected repositories (`arknova-rs`,
`arknova-rs-u19`, `arknova-rs-v43`, `oracle`), verifying exact `u19` baseline SHA256s of all
15 overwritten Rust files + 3 newly created files (18 total), backing up originals into
`<target>/.arkos19_v43_mp_backup/` (idempotently preserving the initial backup), and
enforcing zero SHA256 drift on all untouched guardrail files (`Cargo.toml`, `state.rs`,
`v17.rs`, `ppo_env.rs`, `eval_match.rs`, `python/ppo/*.py`).

Usage:
  python3 stage_u19_v43.py --target /root/arknova-rs-u19-v43
  python3 stage_u19_v43.py --target /root/arknova-rs-u19-v43 --dry-run
  python3 stage_u19_v43.py --target /root/arknova-rs-u19-v43 --verify-only
  python3 stage_u19_v43.py --target /root/arknova-rs-u19-v43 --restore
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

FORBIDDEN_TARGET_NAMES = frozenset({
    "arknova-rs",
    "arknova-rs-u19",
    "arknova-rs-v43",
    "oracle",
})

# Files that `arkos19_v43_mp` MUST NEVER modify (verified before & after staging!)
UNTOUCHED_GUARDRAILS = (
    "Cargo.toml",
    "crates/arknova-encode/src/v17.rs",
    "crates/arknova-encode/src/lib.rs",
    "crates/arknova-core/src/state.rs",
    "crates/arknova-search/src/ppo_env.rs",
    "crates/arknova-search/src/eval_match.rs",
    "python/gpu_lock.py",
    "python/ppo/buffers.py",
    "python/ppo/eval_ladder.py",
    "python/ppo/fit_vobs.py",
    "python/ppo/gae.py",
    "python/ppo/model_ppo.py",
    "python/ppo/train_ppo.py",
)

# Exact `u19` (`dd34911`) SHA256 checks on critical untouched guardrails
EXPECTED_GUARDRAIL_SHA256: dict[str, str] = {
    "crates/arknova-core/src/state.rs": (
        "b12e9abab036e55976b9b2c4368d4e928f20e73f61c3d0c6d2491a9f0dd0fefa"
    ),
    "crates/arknova-search/src/ppo_env.rs": (
        "bab166949e77f44cbb2387ab884b9ebdfa969e9aa52d047554f6ce8de3662ba0"
    ),
    "python/ppo/buffers.py": (
        "a1edbd124667f0c06ad1220fb988c05e59a66d8c23578674e7950d5aa0acb766"
    ),
}

# Exact 18 staged files (`16` Rust + `2` Python):
#   - `str` value = exact expected `u19` (`dd34911`) baseline SHA256 before staging
#   - `None` value = newly created file (must not pre-exist in clean `u19` copy)
EXPECTED_U19_BASELINE_SHA256: dict[str, str | None] = {
    "crates/arknova-core/src/abilities.rs": (
        "167d1e91c9b7024280e2ba5b435af4f649df426d2508226b2c5e346fef460644"
    ),
    "crates/arknova-core/src/actions/animals.rs": (
        "22004bb5b4fdad2d7ea3b6bcbb2076575cfdcbd24c8f769adaf6f3b5ba5c3da9"
    ),
    "crates/arknova-core/src/actions/association.rs": (
        "b1e016502f5469776a84ab0126b2edb494b060c0b065cce83fe3a7f35fcd4a4e"
    ),
    "crates/arknova-core/src/actions/sponsors.rs": (
        "5a4d62e7ba45c9e81dc60a053ef7c62734f1248636019eadfd08ac9ad241d21b"
    ),
    "crates/arknova-core/src/determinize.rs": (
        "1a87952a620ede6cb15b41c7c44fa65372131c45b43305e6284da6a726ea4c0b"
    ),
    "crates/arknova-core/src/draft.rs": (
        "8ae49f868f112b8fad8bc5255d50c888d6468eca6f8a99fab8e4252a871e94a8"
    ),
    "crates/arknova-core/src/effects.rs": (
        "593ef8cd9b1d007a83c41924c91a427b55a9b272a367df5ebf2a23c87571289f"
    ),
    "crates/arknova-core/src/engine.rs": (
        "30942de45e69e16f26d579958eb15d2b868d96a8c765422a6ab295d4f4c120d9"
    ),
    "crates/arknova-core/src/marine.rs": (
        "2457e04adf6b2f3e51b4df6157e156c7ed78222e93c05ba74b1059868ad67304"
    ),
    "crates/arknova-core/src/public_events.rs": (
        "b138b8e503f402665a168695ed1322dd7c8dbc08d0919ab40c5444e8d0063a21"
    ),
    "crates/arknova-core/src/sponsors.rs": (
        "913faacc540ffe23fd707148bc27986ee451529e1188865004f7da5977653e93"
    ),
    "crates/arknova-search/src/lib.rs": (
        "c336b8de2d0cd1487c466d7f754a7ac1ab790a00696a71a6237380922bf0598e"
    ),
    "crates/arknova-search/src/macro_search.rs": None,
    "crates/arknova-py/src/lib.rs": (
        "60b0eaab0efa6b3a538c50ccb76cd721eb3659af3625b3b420e93431883281c9"
    ),
    "crates/arknova-py/src/ppo_bindings.rs": (
        "bb7635072eb6f200b632a9767383b9c4028738ae1f91ed1ad070c71e3ff56378"
    ),
    "crates/arknova-py/src/search_bindings.rs": (
        "4a9cae3cd98767af8e822d37e1f5bb4fb4f230515fb8ca326122f717e95c3d45"
    ),
    "python/search/cuda_graph_policy.py": None,
    "python/search/run_macro_u19.py": None,
}

REQUIRED_STAGED_FILES = tuple(sorted(EXPECTED_U19_BASELINE_SHA256.keys()))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_staged_files() -> list[Path]:
    if not FILES_DIR.is_dir():
        raise FileNotFoundError(f"Missing arkos19_v43_mp files directory: {FILES_DIR}")
    rels = sorted(
        p.relative_to(FILES_DIR)
        for p in FILES_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    if not rels:
        raise RuntimeError(f"No staged files found under {FILES_DIR}")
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
            raise RuntimeError(f"OWNERSHIP VIOLATION: arkos19_v43_mp must never stage '{posix}'!")
    return rels


def assert_safe_target(target: Path) -> None:
    resolved = target.resolve()
    if resolved.name in FORBIDDEN_TARGET_NAMES:
        raise ValueError(
            f"SAFETY REFUSAL: refusing to write into protected repo '{resolved}'! "
            "Use an isolated copy such as /root/arknova-rs-u19-v43."
        )
    parts_low = [p.lower() for p in resolved.parts]
    if len(parts_low) >= 2 and parts_low[-2] == "research" and parts_low[-1] == "arknova-rs":
        raise ValueError(f"SAFETY REFUSAL: refusing to write into protected repo '{resolved}'!")
    if not (resolved / "Cargo.toml").is_file() or not (resolved / "crates").is_dir():
        raise ValueError(f"Target '{resolved}' does not look like an arknova-rs workspace copy.")
    for rel, exp_sha in EXPECTED_GUARDRAIL_SHA256.items():
        p = resolved / rel
        if not p.is_file():
            raise RuntimeError(f"Target '{resolved}' missing required u19 guardrail file '{rel}'!")
        got = sha256_file(p)
        if got != exp_sha:
            raise RuntimeError(
                f"Target '{resolved}' is not clean u19 (dd34911): {rel} sha {got[:12]} != expected {exp_sha[:12]}!"
            )


def snapshot_guardrails(target: Path) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for rel in UNTOUCHED_GUARDRAILS:
        p = target / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def do_stage(target: Path, *, dry_run: bool, force: bool) -> None:
    assert_safe_target(target)
    rels = collect_staged_files()
    pre_guard = snapshot_guardrails(target)

    backup_dir = target / ".arkos19_v43_mp_backup"
    manifest_path = backup_dir / "manifest.json"
    existing_manifest: dict = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    backed_up: dict[str, str] = dict(existing_manifest.get("backed_up_sha256", {}))
    created_files: set[str] = set(existing_manifest.get("created_files", []))

    baseline_errors: list[str] = []
    src_shas: dict[str, str] = {}
    dst_shas: dict[str, str | None] = {}
    for rel in rels:
        posix = rel.as_posix()
        src = FILES_DIR / rel
        dst = target / rel
        src_sha = sha256_file(src)
        src_shas[posix] = src_sha
        exp_base = EXPECTED_U19_BASELINE_SHA256[posix]
        if exp_base is None:
            dst_sha = sha256_file(dst) if dst.is_file() else None
            dst_shas[posix] = dst_sha
            if dst_sha is not None and dst_sha != src_sha and (not force):
                baseline_errors.append(
                    f"{posix}: unexpected pre-existing file sha {dst_sha[:12]} != staged {src_sha[:12]} (pass --force to update)"
                )
        else:
            if not dst.is_file():
                baseline_errors.append(f"{posix}: missing in target (expected u19 baseline {exp_base[:12]})")
                dst_shas[posix] = None
                continue
            dst_sha = sha256_file(dst)
            dst_shas[posix] = dst_sha
            already_backed = posix in backed_up and (backup_dir / rel).is_file()
            if dst_sha != exp_base and dst_sha != src_sha and (not (force and already_backed)):
                baseline_errors.append(
                    f"{posix}: target sha {dst_sha[:12]} != u19 baseline {exp_base[:12]} (and != staged {src_sha[:12]})"
                )
    if baseline_errors:
        raise RuntimeError(
            "BASELINE SHA256 MISMATCH (ensure target is a clean copy of /root/arknova-rs-u19 @ dd34911):\n  - "
            + "\n  - ".join(baseline_errors)
        )

    print(
        f"[ARKOS19_V43_MP STAGE] source={FILES_DIR} -> target={target} "
        f"({len(rels)} files, dry_run={dry_run}, force={force})"
    )
    for rel in rels:
        posix = rel.as_posix()
        src = FILES_DIR / rel
        dst = target / rel
        src_sha = src_shas[posix]
        dst_sha = dst_shas[posix]
        exp_base = EXPECTED_U19_BASELINE_SHA256[posix]
        if dst_sha is None:
            status = "CREATE"
        elif dst_sha == src_sha:
            status = "UNCHANGED"
        else:
            status = "UPDATE"
        base_lbl = "NEW" if exp_base is None else exp_base[:12]
        print(f"  [{status:9s}] {posix} (base={base_lbl} -> {src_sha[:12]})")
        if dry_run:
            continue
        if exp_base is None:
            if dst_sha is None:
                created_files.add(posix)
        else:
            bpath = backup_dir / rel
            if not bpath.is_file():
                bpath.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bpath)
                backed_up[posix] = str(dst_sha)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    if dry_run:
        print("[DRY-RUN OK] All u19 baseline & guardrail SHA256s verified; no files were modified.")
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
        "track": "arkos19_v43_mp",
        "files_staged": [r.as_posix() for r in rels],
        "expected_u19_baseline_sha256": dict(EXPECTED_U19_BASELINE_SHA256),
        "staged_sha256": src_shas,
        "backed_up_sha256": backed_up,
        "created_files": sorted(created_files),
        "guardrails_sha256": post_guard,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[ARKOS19_V43_MP STAGE OK] staged={len(rels)} backed_up={len(backed_up)} "
        f"created={len(created_files)} untouched_guardrails={len(post_guard)} (0 drift)."
    )


def do_verify(target: Path) -> None:
    assert_safe_target(target)
    rels = collect_staged_files()
    mismatches: list[str] = []
    for rel in rels:
        src = FILES_DIR / rel
        dst = target / rel
        if not dst.is_file() or sha256_file(dst) != sha256_file(src):
            mismatches.append(rel.as_posix())
    if mismatches:
        raise RuntimeError(
            f"arkos19_v43_mp verify failed on {len(mismatches)} file(s): {mismatches}"
        )
    print(f"[ARKOS19_V43_MP VERIFY OK] All {len(rels)} staged files + untouched guardrails match SHA256 in {target}.")


def do_restore(target: Path) -> None:
    assert_safe_target(target)
    backup_dir = target / ".arkos19_v43_mp_backup"
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No arkos19_v43_mp backup manifest found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    for posix, orig_sha in sorted(manifest.get("backed_up_sha256", {}).items()):
        bpath = backup_dir / posix
        dst = target / posix
        if not bpath.is_file():
            raise FileNotFoundError(f"Missing backup file {bpath} for {posix}")
        shutil.copy2(bpath, dst)
        got = sha256_file(dst)
        if got != orig_sha:
            raise RuntimeError(f"Restore SHA256 mismatch on {posix}: {got} != {orig_sha}")
        restored += 1
    removed = 0
    for posix in manifest.get("created_files", []):
        dst = target / posix
        if dst.is_file():
            dst.unlink()
            removed += 1
    print(f"[ARKOS19_V43_MP RESTORE OK] Restored {restored} u19 file(s) and removed {removed} created file(s) in {target}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage/verify/restore Arkos 1.9 Multi-Seat MacroSearch v4.3/v4.3-MP.")
    ap.add_argument("--target", type=Path, default=Path("/root/arknova-rs-u19-v43"))
    ap.add_argument("--dry-run", action="store_true", help="Verify baselines & guardrails without writing")
    ap.add_argument("--verify-only", action="store_true", help="Verify staged files match SHA256")
    ap.add_argument("--restore", action="store_true", help="Restore backed-up u19 originals & remove new files")
    ap.add_argument("--force", action="store_true", help="Allow re-staging updated files when backup already exists")
    args = ap.parse_args()

    if sum(bool(x) for x in (args.dry_run, args.verify_only, args.restore)) > 1:
        print("Error: --dry-run, --verify-only, and --restore are mutually exclusive.", file=sys.stderr)
        sys.exit(2)

    if args.restore:
        do_restore(args.target)
    elif args.verify_only:
        do_verify(args.target)
    else:
        do_stage(args.target, dry_run=args.dry_run, force=args.force)


if __name__ == "__main__":
    main()
