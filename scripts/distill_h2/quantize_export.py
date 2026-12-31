#!/usr/bin/env python3
"""Quantize FP32 `H2ValueNet` checkpoint -> exact `28,216 B` Int8 `weights_22.bin` (`H2WT0001`).

Locked to A22_EXPORT_SPEC_FOR_H2.md Appendix A.1 & `pkg/heuristicv2/valuenet.go`:
  - Exact binary size == 28,216 B (`256 B` header + `27,960 B` payload)
  - Optional calibration-aware exact GPTQ (Frantar et al. ICLR 2023) on `W1[96,168]` & `W2[48,96]`
    + closed-form Nagel Bias Correction on FP32 `b1`/`b2` + closed-form FP32 DualHead (`w3, b3`) least-squares
    matching (when `--calib-npz` is provided; drops Int8 `max|d_win|` ~8-10x on correlated PhiV2 features!).
  - SHA256 round-trip unpack integrity
  - Quantization fidelity gate on held-out validation NPZ: `max|d_win| < 0.01`
  - Reports raw & gzip footprint
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from schema import (
    CARD_ID_PAD,
    CARD_ID_UNKNOWN,
    MODE_MASK_BOOTSTRAP,
    NUM_ACTIONS,
    NUM_CARD_SLOTS,
    NUM_MAPS,
    PHI_IDX_OPP_PRI_VP_DIFF,
    PHI_SCALAR_DIM,
    RMS_NORM_EPS,
    VALUE_NET_INPUT_DIM,
    WEIGHTS_BINARY_SIZE,
    eval_weights_numpy,
    pack_weights_22,
    quantize_per_col_int8,
    unpack_weights_22,
)
from train_h2_valuenet import load_npz_files


def _build_input_x(params: dict[str, np.ndarray | float], batch: dict[str, np.ndarray]) -> np.ndarray:
    sc = np.asarray(batch["phi_v2_scalars"], dtype=np.float32)
    n = int(sc.shape[0])
    x = np.zeros((n, VALUE_NET_INPUT_DIM), dtype=np.float32)
    x[:, :PHI_SCALAR_DIM] = sc
    var_ids = np.clip(np.asarray(batch["variant_ids"], dtype=np.int64), 0, 4)
    e_var = np.asarray(params["e_variant"], dtype=np.float32)
    for a in range(NUM_ACTIONS):
        x[:, 120 + a * 2 : 120 + (a + 1) * 2] = e_var[a * 5 + var_ids[:, a]]
    raw_mid = np.asarray(batch["map_id"], dtype=np.int64)
    mid = np.where(raw_mid < NUM_MAPS, raw_mid, 0)
    x[:, 130:136] = np.asarray(params["e_map"], dtype=np.float32)[mid]

    e_hd = np.asarray(params["e_hand_disp"], dtype=np.float32)
    e_zp = np.asarray(params["e_zoo_proj"], dtype=np.float32)

    def _pool(cids: np.ndarray, table: np.ndarray, scale: float, weights: np.ndarray | None = None) -> np.ndarray:
        c = np.asarray(cids, dtype=np.int64)
        valid = c != CARD_ID_PAD
        safe = np.where(valid & (c < NUM_CARD_SLOTS), c, CARD_ID_UNKNOWN)
        emb = table[safe]
        if weights is None:
            w = valid.astype(np.float32)[..., None]
        else:
            w = (valid.astype(np.float32) * np.asarray(weights, dtype=np.float32))[..., None]
        return (emb * w).sum(axis=1, dtype=np.float32) * np.float32(scale)

    x[:, 136:144] = _pool(batch["hand_cids"], e_hd, 0.25)
    x[:, 144:152] = _pool(batch["disp_cids"], e_hd, 0.25, batch["disp_weights"])
    x[:, 152:160] = _pool(batch["zoo_cids"], e_zp, 0.125)
    x[:, 160:168] = _pool(batch["proj_obj_cids"], e_zp, 0.25, batch["proj_obj_weights"])
    return x


def _rms_hard_swish(u: np.ndarray, g: np.ndarray) -> np.ndarray:
    sq = np.sum(u * u, axis=-1, keepdims=True, dtype=np.float32)
    inv = (1.0 / np.sqrt(sq.astype(np.float64) * (1.0 / float(u.shape[-1])) + RMS_NORM_EPS)).astype(np.float32)
    z = u * inv * g[None, :]
    return z * np.clip(z + np.float32(3.0), np.float32(0.0), np.float32(6.0)) * np.float32(1.0 / 6.0)


def _gptq_per_row_int8(
    W: np.ndarray,
    X: np.ndarray,
    *,
    damp: float = 1e-2,
    alphas: tuple[float, ...] = (0.99, 1.00, 1.02, 1.04, 1.06),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact actorder per-row Int8 GPTQ minimizing ||(W_q - W) X_c^T||_F^2 with per-row scale search."""
    W_f = np.asarray(W, dtype=np.float64)
    X_c = np.asarray(X, dtype=np.float64)
    X_c = X_c - X_c.mean(axis=0, keepdims=True)
    n, d = X_c.shape
    H = (X_c.T @ X_c) / max(1, n)
    diag = np.diag(H)
    perm = np.argsort(-diag)
    inv_perm = np.argsort(perm)

    H_p = H[np.ix_(perm, perm)]
    mean_diag = float(np.mean(np.diag(H_p)))
    H_p[np.arange(d), np.arange(d)] += max(1e-6, damp * mean_diag)
    H_inv = np.linalg.inv(H_p)
    L_inv = np.linalg.cholesky(H_inv).T  # upper triangular

    W_p_base = W_f[:, perm]
    out_dim = W_f.shape[0]
    max_abs = np.max(np.abs(W_f), axis=1)

    best_err = np.full((out_dim,), np.inf, dtype=np.float64)
    best_Q = np.zeros((out_dim, d), dtype=np.int8)
    best_scales = np.zeros((out_dim,), dtype=np.float32)

    for alpha in alphas:
        scales = np.where(max_abs > 1e-8, (max_abs * alpha) / 127.0, 1.0)
        W_p = W_p_base.copy()
        Q_p = np.zeros((out_dim, d), dtype=np.int8)
        for j in range(d):
            w_col = W_p[:, j]
            q_int = np.clip(np.rint(w_col / scales), -127.0, 127.0)
            Q_p[:, j] = q_int.astype(np.int8)
            w_q = q_int * scales
            err = (w_col - w_q) / L_inv[j, j]
            if j + 1 < d:
                W_p[:, j + 1 :] -= err[:, None] * L_inv[j, j + 1 :][None, :]
        Q_cand = Q_p[:, inv_perm]
        sc_f32 = np.where(max_abs > 1e-8, scales, 0.0).astype(np.float32)
        dW = (Q_cand.astype(np.float64) * sc_f32[:, None].astype(np.float64)) - W_f
        # Exact Hessian-weighted row error: diag(dW @ H @ dW^T)
        row_err = np.sum((dW @ H) * dW, axis=1)
        better = row_err < best_err
        best_err[better] = row_err[better]
        best_Q[better] = Q_cand[better]
        best_scales[better] = sc_f32[better]

    deq = (best_Q.astype(np.float32) * best_scales[:, None]).astype(np.float32)
    return best_Q, best_scales, deq


def calibrate_gptq_params(
    params: dict[str, np.ndarray | float],
    calib_data: dict[str, np.ndarray],
    *,
    max_calib_rows: int = 131072,
) -> tuple[dict[str, np.ndarray | float], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Calibration-aware GPTQ + Nagel Bias Correction + FP32 Head Least-Squares matching.

    Strictly fits to the FP32 teacher model's own intermediate activations & outputs on `calib_data`
    (never looks at validation data or labels).
    """
    n_tot = int(calib_data["phi_v2_scalars"].shape[0])
    if n_tot > max_calib_rows:
        step = max(1, n_tot // max_calib_rows)
        cb = {k: v[::step][:max_calib_rows] for k, v in calib_data.items()}
    else:
        cb = calib_data

    p_out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in params.items()}
    prequant: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Per-column Int8 embeddings
    for ek in ("e_variant", "e_map", "e_hand_disp", "e_zoo_proj"):
        q, sc = quantize_per_col_int8(params[ek])
        prequant[ek] = (q, sc)
        p_out[ek] = (q.astype(np.float32) * sc[None, :]).astype(np.float32)

    # 2. Layer 1 GPTQ + closed-form FP32 Bias Correction
    x_fp = _build_input_x(params, cb)
    x_q = _build_input_x(p_out, cb)
    u1_fp = x_fp @ np.asarray(params["w1"], dtype=np.float32).T + np.asarray(params["b1"], dtype=np.float32)[None, :]
    q1, s1, w1_deq = _gptq_per_row_int8(np.asarray(params["w1"], dtype=np.float32), x_q, damp=1e-3)
    prequant["w1"] = (q1, s1)
    p_out["w1"] = w1_deq
    u1_q_raw = x_q @ w1_deq.T + np.asarray(params["b1"], dtype=np.float32)[None, :]
    p_out["b1"] = (np.asarray(params["b1"], dtype=np.float32) + np.mean(u1_fp - u1_q_raw, axis=0)).astype(np.float32)

    # 3. Layer 2 GPTQ + closed-form FP32 Bias Correction
    g1 = np.asarray(params["g1"], dtype=np.float32)
    h1_fp = _rms_hard_swish(u1_fp, g1)
    h1_q = _rms_hard_swish(x_q @ w1_deq.T + p_out["b1"][None, :], g1)
    u2_fp = h1_fp @ np.asarray(params["w2"], dtype=np.float32).T + np.asarray(params["b2"], dtype=np.float32)[None, :]
    q2, s2, w2_deq = _gptq_per_row_int8(np.asarray(params["w2"], dtype=np.float32), h1_q, damp=1e-3)
    prequant["w2"] = (q2, s2)
    p_out["w2"] = w2_deq
    u2_q_raw = h1_q @ w2_deq.T + np.asarray(params["b2"], dtype=np.float32)[None, :]
    p_out["b2"] = (np.asarray(params["b2"], dtype=np.float32) + np.mean(u2_fp - u2_q_raw, axis=0)).astype(np.float32)

    # 4. Closed-form FP32 DualHead (w3, b3) ridge match to FP32 outputs strictly on `calib_data`
    g2 = np.asarray(params["g2"], dtype=np.float32)
    h2_q = _rms_hard_swish(h1_q @ w2_deq.T + p_out["b2"][None, :], g2)
    fw_cb, fm_cb, _ = eval_weights_numpy({"mode_mask": 1}, params, cb)
    vp_lead = np.asarray(cb["phi_v2_scalars"][:, PHI_IDX_OPP_PRI_VP_DIFF], dtype=np.float32) * np.float32(50.0)
    vp_skip_pos = max(0.0, float(params["vp_skip"]))
    mgn_skip = float(params["mgn_skip"])
    tgt_w = fw_cb - vp_skip_pos * np.tanh((vp_lead * np.float32(0.05)).astype(np.float64)).astype(np.float32)
    tgt_ms = (fm_cb - mgn_skip * vp_lead) / np.float32(20.0)

    H2_aug = np.hstack([h2_q.astype(np.float64), np.ones((h2_q.shape[0], 1), dtype=np.float64)])
    A = H2_aug.T @ H2_aug + 1e-3 * np.eye(H2_aug.shape[1])
    sol_w = np.linalg.solve(A, H2_aug.T @ tgt_w.astype(np.float64))
    sol_m = np.linalg.solve(A, H2_aug.T @ tgt_ms.astype(np.float64))
    p_out["w3"] = np.stack([sol_w[:-1], sol_m[:-1]], axis=0).astype(np.float32)
    p_out["b3"] = np.array([sol_w[-1], sol_m[-1]], dtype=np.float32)
    return p_out, prequant


def export_quantized_weights(
    ckpt_payload: dict[str, Any],
    out_path: Path,
    *,
    val_data: dict[str, np.ndarray] | None = None,
    calib_data: dict[str, np.ndarray] | None = None,
    mode_mask_override: int | None = None,
    max_allowed_delta_win: float = 0.01,
) -> dict[str, Any]:
    fp32_params = ckpt_payload["numpy_params"]
    mode_mask = int(ckpt_payload["mode_mask"]) if mode_mask_override is None else int(mode_mask_override)
    teacher_sha = str(ckpt_payload.get("teacher_sha256", ""))
    base_prov = str(ckpt_payload.get("provenance", "arkos-2.2-distill"))
    rep = ckpt_payload.get("report", {})
    all_val = rep.get("final_val", {}).get("all", {})
    val_r2_win = float(all_val.get("r2_win", 0.0))
    val_ece_win = float(all_val.get("ece_mc", 0.0))

    quant_method = "rtn"
    if calib_data is not None and mode_mask != 0:
        pack_params, prequant = calibrate_gptq_params(fp32_params, calib_data)
        quant_method = "gptq_bc_headls"
    else:
        pack_params, prequant = fp32_params, None

    prelim_blob = pack_weights_22(
        mode_mask=mode_mask,
        params=pack_params,
        teacher_sha256_hex=teacher_sha,
        provenance=base_prov,
        prequant=prequant,
    )
    q_hdr, q_params = unpack_weights_22(prelim_blob)

    max_d_win = 0.0
    p99_d_win = 0.0
    max_d_mgn = 0.0
    mean_d_win = 0.0
    if val_data is not None and mode_mask != 0:
        fp32_hdr = {"mode_mask": mode_mask}
        fw, fm, _ = eval_weights_numpy(fp32_hdr, fp32_params, val_data)
        qw, qm, _ = eval_weights_numpy(q_hdr, q_params, val_data)
        dw = np.abs(qw - fw)
        max_d_win = float(np.max(dw))
        p99_d_win = float(np.percentile(dw, 99))
        mean_d_win = float(np.mean(dw))
        max_d_mgn = float(np.max(np.abs(qm - fm)))
        if max_d_win >= max_allowed_delta_win:
            raise RuntimeError(
                f"INT8 QUANTIZATION GATE FAILED: max|d_win|={max_d_win:.6f} >= {max_allowed_delta_win}"
            )

    rich_prov = f"{base_prov}|r2={val_r2_win:.4f}|ece={val_ece_win:.4f}|qd={max_d_win:.5f}"[:160]
    final_blob = pack_weights_22(
        mode_mask=mode_mask,
        params=pack_params,
        teacher_sha256_hex=teacher_sha,
        provenance=rich_prov,
        prequant=prequant,
    )
    assert len(final_blob) == WEIGHTS_BINARY_SIZE
    ver_hdr, _ = unpack_weights_22(final_blob)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(final_blob)
    gz_len = len(gzip.compress(final_blob, compresslevel=9))
    return {
        "out_path": str(out_path),
        "quant_method": quant_method,
        "raw_bytes": len(final_blob),
        "gzip_bytes": gz_len,
        "mode_mask": f"0x{mode_mask:03x}",
        "provenance": ver_hdr["provenance"],
        "file_sha256": ver_hdr["file_sha256"],
        "payload_sha256": ver_hdr["payload_sha256"],
        "quant_max_delta_win": round(max_d_win, 6),
        "quant_p99_delta_win": round(p99_d_win, 6),
        "quant_mean_delta_win": round(mean_d_win, 6),
        "quant_max_delta_mgn_vp": round(max_d_mgn, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Int8 quantized weights_22.bin (28,216 B, H2WT0001).")
    ap.add_argument("--ckpt", type=str, default="", help="FP32 checkpoint from train_h2_valuenet.py")
    ap.add_argument("--calib-npz", nargs="*", default=[], help="Optional train NPZ for exact GPTQ + Bias Correction")
    ap.add_argument("--val-npz", nargs="*", default=[], help="Optional validation NPZ for Int8 delta gate")
    ap.add_argument("--out", type=str, required=True, help="Output path for weights_22.bin")
    ap.add_argument("--mode-mask", type=lambda s: int(s, 0), default=None, help="Optional ModeMask override (e.g. 0x001 or 0x1FF)")
    ap.add_argument("--max-delta-win", type=float, default=0.01)
    ap.add_argument("--bootstrap-empty", action="store_true", help="Emit valid ModeMask=0 bootstrap weights_22.bin")
    ap.add_argument("--provenance", type=str, default="bootstrap-disabled-h2-mech")
    args = ap.parse_args()

    out_p = Path(args.out)
    if args.bootstrap_empty:
        blob = pack_weights_22(mode_mask=MODE_MASK_BOOTSTRAP, params=None, provenance=args.provenance)
        unpack_weights_22(blob)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(blob)
        print(f"[QUANTIZE BOOTSTRAP] wrote {out_p} ({len(blob)} B, mode_mask=0x000)")
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required unless --bootstrap-empty is specified")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    calib_data = load_npz_files([Path(p) for p in args.calib_npz]) if args.calib_npz else None
    val_data = load_npz_files([Path(p) for p in args.val_npz]) if args.val_npz else None
    summary = export_quantized_weights(
        ckpt,
        out_p,
        val_data=val_data,
        calib_data=calib_data,
        mode_mask_override=args.mode_mask,
        max_allowed_delta_win=args.max_delta_win,
    )
    print("[QUANTIZE_EXPORT DONE]", json.dumps(summary))


if __name__ == "__main__":
    main()
