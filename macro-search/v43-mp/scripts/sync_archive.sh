#!/usr/bin/env bash
# Mirror clean source tree from WSL2 ext4 (/root/arknova-rs) to Windows NTFS research archive.
# Never touches python-marine-draft-20261114, target/, or build artifacts.
set -euo pipefail
source /root/arknova-rs/scripts/env.sh
mkdir -p "${ARKNOVA_ARCHIVE_ROOT}"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete \
    --exclude '.git/' \
    --exclude 'target/' \
    --exclude 'runs/' \
    --exclude '__pycache__/' \
    --exclude '*.so' \
    --exclude '*.pyc' \
    --exclude '.pytest_cache/' \
    "${ARKNOVA_RS_ROOT}/" "${ARKNOVA_ARCHIVE_ROOT}/"
else
  # Fallback using git archive + untracked copy via tar
  rm -rf "${ARKNOVA_ARCHIVE_ROOT:?}"/*
  (cd "${ARKNOVA_RS_ROOT}" && tar --exclude='.git' --exclude='target' --exclude='runs' --exclude='__pycache__' --exclude='*.so' --exclude='*.pyc' -cf - .) | (cd "${ARKNOVA_ARCHIVE_ROOT}" && tar -xf -)
fi
echo "[ARCHIVE OK] Synced ${ARKNOVA_RS_ROOT} -> ${ARKNOVA_ARCHIVE_ROOT}"
