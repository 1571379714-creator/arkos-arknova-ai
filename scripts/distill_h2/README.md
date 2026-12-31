# `scripts/distill_h2` — Arkos 2.2 → Arkos-H2 Pure-CPU Offline Distillation Pipeline

Pure-CPU offline training, Int8 quantization, and empirical prior compilation pipeline producing embedded binary assets for `web-18793/go-backend/pkg/heuristicv2/assets/` (100% locked to `f:\ark nova ai\A22_EXPORT_SPEC_FOR_H2.md` Appendix A & `pkg/heuristicv2/{types,canonical,valuenet,priors}.go`):

- `weights_22.bin`: **exact `28,216 B`** (`256 B` header magic `H2WT0001` + `27,960 B` Int8/FP32 payload, `~18.5 KB gz`, `RMSNorm eps=1e-5`)
- `priors_22.bin`: **exact `12,188 B`** (`128 B` header magic `H2PR0001` + `12,060 B` fixed-point T1–T4 payload, `~5.8 KB gz`)
- Total embedded footprint: **`40,404 B` raw (`39.46 KB` / `~24.3 KB` gzip)**, zero external downloads, zero GPU usage.

## Hard Invariants Enforced by `schema.py`
1. **Pure CPU Only**: `CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `HSA_ENABLE_DXG_DETECTION=0`, `AdamW(..., fused=False)`.
2. **Strict Arkos 2.2 Provenance**: Only accepts D1–D6 exports matching `f:\ark nova ai\A22_EXPORT_SPEC_FOR_H2.md`.
3. **Fail-Closed Zero-Leak & Holdout Guards**: Rejects any key containing `v_world`, `priv_`, `deck_order`, `opp_hand`, `opp_final`; rejects Sacred Holdout seeds `[20261200..20261299]`, `[20262000..20264499]`, legacy `<= 20399999`, or reserved Go dev `20475000..20479999`.
4. **Tower-Property & Sibling Isolation**: Verifies `is_on_trajectory == 0` siblings have `mc_win = mc_mgn = NaN` (trained on `1.0 * V_obs` + teacher-only `PairRankLoss`); on-trajectory rows use `0.75 * V_obs + 0.25 * r_MC`.
5. **9-Bit Compound ModeMask Gating**: Phase A (`0x001`) strictly enables `2P Marine+Draft (Standard)` only — Peaceful states require `(baseBit | 0x100)`, cleanly gating Peaceful/Base/No-Draft/3P/4P to `H2-Mech`; Phase B (`0x1FF`) enables all `2P–4P` standard + peaceful modes; `1P` solo always returns `0`.

## Running Synthetic End-to-End Verification (Pure CPU, WSL2)
```bash
LD_LIBRARY_PATH="/root/arknova-ppo/rocdxg/opt/rocm/lib:/root/arknova-ppo/runtime/opt/rocm-7.2.1/lib:/root/arknova-ppo/runtime/opt/rocm-7.2.1/lib/roctracer" \
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" HSA_ENABLE_DXG_DETECTION=0 \
  /root/arknova-ppo/venv/bin/python /mnt/c/Temp/arkos-arknova-ai-sync/scripts/distill_h2/verify_synthetic_e2e.py
```

## Phase A (`1.80B` D1–D3) Distillation Commands
```bash
export LD_LIBRARY_PATH="/root/arknova-ppo/rocdxg/opt/rocm/lib:/root/arknova-ppo/runtime/opt/rocm-7.2.1/lib:/root/arknova-ppo/runtime/opt/rocm-7.2.1/lib/roctracer"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" HSA_ENABLE_DXG_DETECTION=0
PY=/root/arknova-ppo/venv/bin/python
EXP="/mnt/f/ark nova ai/exports/h2_phase_a_180b"
DST="/mnt/c/Temp/arkos-arknova-ai-sync/web-18793/go-backend/pkg/heuristicv2/assets"

$PY train_h2_valuenet.py \
  --train-npz "$EXP/a22_180b_vobs_frames_2p_train.npz" \
  --val-npz "$EXP/a22_180b_vobs_frames_2p_val.npz" \
  --phase phase_a --teacher-sha256 e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e \
  --provenance "arkos-2.2-1.80b-phase-a" --require-gates \
  --out-ckpt "$EXP/h2_phase_a_fp32.pt" --out-report "$EXP/h2_phase_a_report.json"

$PY quantize_export.py \
  --ckpt "$EXP/h2_phase_a_fp32.pt" --val-npz "$EXP/a22_180b_vobs_frames_2p_val.npz" \
  --out "$DST/weights_22.bin"

$PY build_priors_22.py \
  --priors-json "$EXP/a22_180b_priors_2p.json" \
  --weights-bin "$DST/weights_22.bin" --frames-npz "$EXP/a22_180b_vobs_frames_2p_val.npz" \
  --out "$DST/priors_22.bin"
```

## Phase B (`2.2 Universal` D4–D6) Distillation Commands
Run the same 3 commands with `--phase phase_b` (`ModeMask = 0x1FF`), `a22_u22_vobs_frames_allmodes_{train,val}.npz`, `a22_u22_priors_allmodes.json`, and finalized `ema_600M_vobs_v2_clean.pt`'s SHA256.
