#!/usr/bin/env bash
# Unified environment for arknova-rs development, parity tests, and ROCm GPU runs.
export ARKNOVA_RS_ROOT="/root/arknova-rs"
export ARKNOVA_TRAINING_ROOT="/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training"
export ARKNOVA_ORACLE_ROOT="${ARKNOVA_TRAINING_ROOT}/research/python-marine-draft-20261114"
export ARKNOVA_ARCHIVE_ROOT="${ARKNOVA_TRAINING_ROOT}/research/arknova-rs"
export ARKNOVA_COOP_LOCK_DIR="${ARKNOVA_TRAINING_ROOT}/.coop_locks"
export CARGO_TARGET_DIR="/root/cargo-target/arknova-rs"
export CARGO_BUILD_JOBS=12
export ARKNOVA_FASTFORWARD=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PATH="/root/.cargo/bin:${PATH}"

if [ -f "${ARKNOVA_TRAINING_ROOT}/research/ppo-v1/rocm-env.sh" ]; then
  # shellcheck disable=SC1091
  source "${ARKNOVA_TRAINING_ROOT}/research/ppo-v1/rocm-env.sh"
fi
