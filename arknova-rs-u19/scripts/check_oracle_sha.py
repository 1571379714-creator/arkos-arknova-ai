#!/usr/bin/env python3
"""Verify the frozen Python Rule Engine + Data + v17 Encoder Oracle has zero drift.

Per RESOURCE_COOP.md §2, `arknova/*.py`, `arknova/actions/*.py`, `data/*.json`, and
`arknova/rl/encode.py` are strictly frozen read-only (while Workflow A may edit search
helpers under `arknova/rl/`).
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

EXPECTED_COMBINED_SHA256 = "2ed3b93d7907f18f59b82b103d55ae07f59078824e9cd18e93dd7edc4080e32d"
DEFAULT_ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)


def oracle_files(root: Path) -> list[Path]:
    return sorted(
        [
            *(root / "arknova").glob("*.py"),
            *(root / "arknova" / "actions").glob("*.py"),
            root / "arknova" / "rl" / "encode.py",
            *(root / "data").glob("*.json"),
        ]
    )


def compute_combined_sha256(root: Path) -> tuple[str, int]:
    files = oracle_files(root)
    h = hashlib.sha256()
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    return h.hexdigest(), len(files)


def verify_oracle(root: Path = DEFAULT_ORACLE_ROOT, quiet: bool = False) -> str:
    if not root.is_dir():
        raise FileNotFoundError(f"Oracle directory not found: {root}")
    actual, n_files = compute_combined_sha256(root)
    if actual != EXPECTED_COMBINED_SHA256:
        raise RuntimeError(
            f"Frozen Python Oracle SHA256 mismatch!\n"
            f"  root     : {root}\n"
            f"  files    : {n_files}\n"
            f"  expected : {EXPECTED_COMBINED_SHA256}\n"
            f"  actual   : {actual}"
        )
    if not quiet:
        print(f"[ORACLE OK] {n_files} frozen files verified: {actual}")
    return actual


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ORACLE_ROOT
    verify_oracle(root)
