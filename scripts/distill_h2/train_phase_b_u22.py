#!/usr/bin/env python3
"""Phase B Final Distillation Pipeline: Arkos 2.2 Universal 600M (all 8 modes, ModeMask=0x1FF).

Pure CPU ONLY. Trains 18-epoch Causal-v5 Margin-First H2ValueNet on the winning D4 + D1 mix
(2,680,735 rows: 1,065K 2P / 703K 3P / 912K 4P) with empirical-frequency-centered [6, 25]
(n_players x ruleset) asymmetric map deconfounding, exports:
  - out_phase_b_u22/h2_phase_b_fp32.pt
  - out_phase_b_u22/weights_22.bin        (28,216 B, H2WT0001, ModeMask=0x1FF, GPTQ+Nagel Int8)
  - out_phase_b_u22/priors_22.bin         (12,188 B, H2PR0001, ModeMask=0x1FF, D5 + 48/48 frozen-opp T4)
  - out_phase_b_u22/d6_eval_ref.json      (512 D6 golden parity states)
  - out_phase_b_u22/d3_eval_ref.json      (256 D3 golden parity states)
  - out_phase_b_u22/priors_phase_b_sanity.json
  - out_phase_b_u22/distill_phase_b_report.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from build_priors_22 import build_priors_from_json
from export_d3_ref import build_d3_eval_ref, summarize_priors_sanity
from phase_b_audit import full_phase_b_audit, merge_d4_and_d1
from quantize_export import export_quantized_weights
from schema import (
    MODE_MASK_ALL_PHASE_B,
    PRIORS_BINARY_SIZE,
    WEIGHTS_BINARY_SIZE,
    eval_weights_numpy,
    unpack_priors_22,
    unpack_weights_22,
)
from train_h2_valuenet import load_npz_files, train_h2_valuenet, validate_npz_dataset

EXP_B = (
    Path(r"f:\ark nova ai\exports\h2_phase_b_u22")
    if os.name == "nt"
    else Path("/mnt/f/ark nova ai/exports/h2_phase_b_u22")
)
EXP_A = (
    Path(r"f:\ark nova ai\exports\h2_phase_a_180b")
    if os.name == "nt"
    else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
)
OUT_B = Path(__file__).resolve().parent / "out_phase_b_u22"
TEACHER_SHA256 = "893b8c8617faba773ff6e42b24013c35d92f643c2e6276fa48f0d35f9a82e60e"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mask_terminal_groups(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(d)
    gid = d["root_group_id"].copy()
    gid[d["phi_v2_scalars"][:, 10] > 0.5] = -1
    out["root_group_id"] = gid
    return out


def eval_gptq_fidelity(
    fp32_params: dict[str, Any],
    w_bytes: bytes,
    data: dict[str, np.ndarray],
) -> dict[str, float]:
    hdr, qp = unpack_weights_22(w_bytes)
    fw, fm, fvk = eval_weights_numpy({"mode_mask": MODE_MASK_ALL_PHASE_B}, fp32_params, data)
    qw, qm, qvk = eval_weights_numpy(hdr, qp, data)
    dw = np.abs(qw - fw)
    dm = np.abs(qm - fm)
    dvk = np.abs(qvk - fvk)
    return {
        "max_dw": round(float(dw.max()), 6),
        "p99_dw": round(float(np.percentile(dw, 99)), 6),
        "mean_dw": round(float(dw.mean()), 6),
        "max_dmgn": round(float(dm.max()), 4),
        "p99_dmgn": round(float(np.percentile(dm, 99)), 4),
        "mean_dmgn": round(float(dm.mean()), 4),
        "max_dvk": round(float(dvk.max()), 4),
        "mean_dvk": round(float(dvk.mean()), 4),
    }


def main() -> None:
    t_start = time.perf_counter()
    OUT_B.mkdir(parents=True, exist_ok=True)
    assert not torch.cuda.is_available(), "MUST RUN ON PURE CPU ONLY!"

    print("[PHASE B FINAL] Loading & validating D4 + D1 datasets (pure CPU)...", flush=True)
    d4_tr = load_npz_files([EXP_B / "a22_u22_vobs_frames_allmodes_train.npz"])
    d4_va = load_npz_files([EXP_B / "a22_u22_vobs_frames_allmodes_val.npz"])
    d1_tr = load_npz_files([EXP_A / "a22_180b_vobs_frames_2p_train.npz"])
    d1_va = load_npz_files([EXP_A / "a22_180b_vobs_frames_2p_val.npz"])

    diag_d4_tr = validate_npz_dataset(d4_tr)
    diag_d4_va = validate_npz_dataset(d4_va)
    diag_d1_tr = validate_npz_dataset(d1_tr)
    diag_d1_va = validate_npz_dataset(d1_va)

    d4_d1_tr = merge_d4_and_d1(d4_tr, d1_tr)
    tr_nt = mask_terminal_groups(d4_d1_tr)
    print(
        f"[DATA] D4-Train={diag_d4_tr['n_rows']:,} + D1-Train={diag_d1_tr['n_rows']:,} "
        f"= {len(tr_nt['n_players']):,} rows | D4-Val={diag_d4_va['n_rows']:,} | D1-Val={diag_d1_va['n_rows']:,}",
        flush=True,
    )

    print("\n[STAGE 1/4] Training 18-epoch PhaseB_V5_FINAL (Causal-v5 Margin-First, [6,25] deconfound_map)...", flush=True)
    model, train_rep = train_h2_valuenet(
        tr_nt,
        d4_va,
        validate_inputs=False,
        num_threads=14,
        epochs=18,
        stage1_epochs=4,
        batch_size=2048,
        lr=2.5e-3,
        lr_min=3e-5,
        weight_decay=1.0e-3,
        emb_weight_decay=1.0e-2,
        e_map_weight_decay=0.05,
        emb_lr_mult=0.7,
        dropout=0.08,
        input_noise_std=0.0,
        mc_blend=0.0,
        mask_aug_prob=0.15,
        global_coef=0.55,
        delta_coef=4.5,
        listnet_coef=0.55,
        pair_rank_coef=0.22,
        mgn_loss_coef=0.80,
        deconfound_map=True,
        map_span_coef=0.10,
        zero_mean_card_emb=True,
        ood_money_coef=0.80,
        causal_grad_coef=0.35,
        causal_v4_coef=0.50,
        margin_first=True,
        ema_decay=0.996,
        max_weight_abs=0.22,
        grad_clip=5.0,
        seed=20261231,
    )

    ckpt_path = OUT_B / "h2_phase_b_fp32.pt"
    ckpt = {
        "arch": "h2_valuenet_v1",
        "mode_mask": MODE_MASK_ALL_PHASE_B,
        "teacher_sha256": TEACHER_SHA256,
        "provenance": "arkos-2.2-u22-phase-b-causal-v5-mgn",
        "state_dict": model.state_dict(),
        "numpy_params": model.export_numpy_params(),
        "report": train_rep,
    }
    torch.save(ckpt, str(ckpt_path))
    print(f"[CKPT] Saved FP32 checkpoint -> {ckpt_path}", flush=True)

    print("\n[STAGE 2/4] Exact GPTQ + Nagel Bias Correction + HeadLS -> weights_22.bin (ModeMask=0x1FF)...", flush=True)
    weights_path = OUT_B / "weights_22.bin"
    w_sum = export_quantized_weights(
        ckpt,
        weights_path,
        val_data=d4_va,
        calib_data=d4_d1_tr,
        mode_mask_override=MODE_MASK_ALL_PHASE_B,
        max_allowed_delta_win=0.01,
    )
    w_bytes = weights_path.read_bytes()
    assert len(w_bytes) == WEIGHTS_BINARY_SIZE, f"Unexpected weights size {len(w_bytes)}"

    gptq_d4 = eval_gptq_fidelity(ckpt["numpy_params"], w_bytes, d4_va)
    gptq_d1 = eval_gptq_fidelity(ckpt["numpy_params"], w_bytes, d1_va)
    print(f"  [GPTQ D4-Val] {gptq_d4}", flush=True)
    print(f"  [GPTQ D1-Val] {gptq_d1}", flush=True)
    assert gptq_d4["max_dw"] < 0.01 and gptq_d1["max_dw"] < 0.01, "GPTQ max|d_win| >= 0.01!"
    assert gptq_d4["mean_dmgn"] < 0.05 and gptq_d1["mean_dmgn"] < 0.05, "GPTQ mean|d_mgn| >= 0.05!"

    print("\n[STAGE 3/4] Full 8-mode + D1-Val + 4-mode Counterfactual Audit on Int8 weights_22.bin...", flush=True)
    audit = full_phase_b_audit("phase_b_v5_final_d4_plus_d1", w_bytes, d4_va, d1_va)

    print("\n[STAGE 4/4] Compiling priors_22.bin (ModeMask=0x1FF, D5 + 48/48 frozen-opp T4) & D6/D3 parity refs...", flush=True)
    priors_json_path = EXP_B / "a22_u22_priors_allmodes.json"
    priors_raw_json = json.loads(priors_json_path.read_text(encoding="utf-8"))
    priors_bytes, p_sum = build_priors_from_json(
        priors_raw_json,
        weights_bin_bytes=w_bytes,
        frames_npz=d4_tr,
        mode_mask_override=MODE_MASK_ALL_PHASE_B,
    )
    assert len(priors_bytes) == PRIORS_BINARY_SIZE, f"Unexpected priors size {len(priors_bytes)}"
    priors_path = OUT_B / "priors_22.bin"
    priors_path.write_bytes(priors_bytes)

    p_hdr, p_tabs = unpack_priors_22(priors_bytes)
    t4_arr = p_tabs["tempo"]  # [6, 8, 6]
    assert np.all(np.isfinite(t4_arr)), "Non-finite T4 entries!"
    mode_names_6 = ("2p_marine", "2p_base", "3p_marine", "3p_base", "4p_marine", "4p_base")
    t4_delta_opp = {
        mode_names_6[m]: [round(float(t4_arr[m, b, 5]), 3) for b in range(8)]
        for m in range(6)
    }
    base_rep_nonzero = int(np.sum(np.any(np.abs(p_tabs["base_reprints"]) > 1e-6, axis=1)))
    pair_syn = p_tabs["draft_pair_syn"]
    pair_sym_err = float(np.max(np.abs(pair_syn - pair_syn.T)))
    priors_sanity = summarize_priors_sanity(priors_path, priors_json_path)
    priors_sanity["t4_delta_opp_vp_48"] = t4_delta_opp
    priors_sanity["frozen_opp_calibrated_buckets"] = p_sum["frozen_opp_calibrated_buckets"]
    priors_sanity["base_reprints_nonzero_18"] = base_rep_nonzero
    priors_sanity["draft_pair_syn_max_asym"] = pair_sym_err
    (OUT_B / "priors_phase_b_sanity.json").write_text(json.dumps(priors_sanity, indent=2), encoding="utf-8")

    d6_ref_path = OUT_B / "d6_eval_ref.json"
    d3_ref_path = OUT_B / "d3_eval_ref.json"
    d6_sum = build_d3_eval_ref(EXP_B / "a22_u22_parity_golden_512.jsonl", ckpt_path, weights_path, d6_ref_path)
    d3_sum = build_d3_eval_ref(EXP_A / "a22_180b_parity_golden_256.jsonl", ckpt_path, weights_path, d3_ref_path)
    print(f"  [D6 REF 512] {d6_sum}", flush=True)
    print(f"  [D3 REF 256] {d3_sum}", flush=True)

    # Load Stage A A/B summary if available
    ab_path = OUT_B / "ab_datamix_report.json"
    ab_summary = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.exists() else None

    full_report = {
        "phase": "phase_b_u22_allmodes_causal_v5_margin_first",
        "mode_mask": f"0x{MODE_MASK_ALL_PHASE_B:03x}",
        "teacher_sha256": TEACHER_SHA256,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "datasets": {
            "d4_train_rows": diag_d4_tr["n_rows"],
            "d1_train_rows": diag_d1_tr["n_rows"],
            "merged_train_rows": len(tr_nt["n_players"]),
            "d4_val_rows": diag_d4_va["n_rows"],
            "d1_val_rows": diag_d1_va["n_rows"],
        },
        "artifacts": {
            "weights_22_bin": {
                "path": str(weights_path),
                "raw_bytes": len(w_bytes),
                "gzip_bytes": len(gzip.compress(w_bytes, compresslevel=9)),
                "mode_mask": w_sum["mode_mask"],
                "file_sha256": w_sum["file_sha256"],
                "payload_sha256": w_sum["payload_sha256"],
                "provenance": w_sum["provenance"],
            },
            "priors_22_bin": {
                "path": str(priors_path),
                "raw_bytes": len(priors_bytes),
                "gzip_bytes": len(gzip.compress(priors_bytes, compresslevel=9)),
                "mode_mask": p_sum["mode_mask"],
                "file_sha256": p_sum["file_sha256"],
                "payload_sha256": p_sum["payload_sha256"],
                "cards_populated": p_sum["cards_populated"],
                "base_reprints_nonzero_18": base_rep_nonzero,
                "frozen_opp_calibrated_buckets": p_sum["frozen_opp_calibrated_buckets"],
                "draft_pair_syn_max_asym": pair_sym_err,
            },
            "d6_eval_ref_json": {
                "path": str(d6_ref_path),
                "file_sha256": sha256_file(d6_ref_path),
                "summary": d6_sum,
            },
            "d3_eval_ref_json": {
                "path": str(d3_ref_path),
                "file_sha256": sha256_file(d3_ref_path),
                "summary": d3_sum,
            },
        },
        "gptq_fidelity": {"d4_val": gptq_d4, "d1_val": gptq_d1},
        "audit_int8": audit,
        "t4_delta_opp_vp_48": t4_delta_opp,
        "train_history": train_rep["history"],
        "stage_a_datamix_ab_10ep_present": ab_summary is not None,
    }
    report_path = OUT_B / "distill_phase_b_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("\n================ PHASE B FINAL SUMMARY ================", flush=True)
    for k in ("d4_all", "2p_marine_std", "2p_base", "2p_peaceful", "3p_marine", "3p_base", "4p_marine", "4p_base", "all_marine", "all_base", "all_peaceful"):
        m = audit["d4_by_mode"][k]
        print(
            f"  {k:15s}: n={m['n']:6d} | R2_dm={m.get('r2_delta_mgn_nt')} MAE_dm={m.get('mae_delta_mgn_nt')} "
            f"| ft0_pol={m.get('ft0_argmax_policy')} ft0_tm={m.get('ft0_argmax_tm')} "
            f"| sk_pol={m.get('sk_argmax_policy')} | ECE={m.get('ece_mc')} | R2_m_t15={m.get('r2_mgn_t15')}",
            flush=True,
        )
    d1m = audit["d1_180b_2p_val"]
    print(
        f"  {'D1_180B_2P_Val':15s}: n={d1m['n']:6d} | R2_dm={d1m.get('r2_delta_mgn_nt')} MAE_dm={d1m.get('mae_delta_mgn_nt')} "
        f"| ft0_pol={d1m.get('ft0_argmax_policy')} ft0_tm={d1m.get('ft0_argmax_tm')} "
        f"| sk_pol={d1m.get('sk_argmax_policy')} | ECE={d1m.get('ece_mc')} | R2_m_t15={d1m.get('r2_mgn_t15')}",
        flush=True,
    )
    print("\n  --- 4-Mode Counterfactuals (Int8 v_mgn) ---", flush=True)
    for mk in ("2p_marine", "2p_base", "3p_marine", "4p_marine"):
        c = audit["counterfactuals_4modes"][mk]
        phys_max = max(v["phys_5to1"] for v in c["action_slots_5to1"].values())
        sng_max = max(v["single_5to1"] for v in c["action_slots_5to1"].values())
        sp_vals = [v["mean"] for v in c["special_enclosures_0to1"].values()]
        print(
            f"  CF {mk:10s}: span={c['mgn_map_span_vp']}/{c['win_map_span_vp']} mon10_40={c['mon_10_40']} mon80={c['mon_80_180']} "
            f"FD(M={c['fds_mgn']['Money']},X={c['fds_mgn']['X']},U={c['fds_mgn']['Unis']},P={c['fds_mgn']['Pavilions']},H={c['fds_mgn']['HandCnt']}) "
            f"sng_max={sng_max} phys_max={phys_max} sp=[{min(sp_vals):.2f},{max(sp_vals):.2f}] "
            f"ic+={c['icons_pos_count']}/16(min={c['icons_min_16']}) finB={c['final_trig_10_behind']} rd={c['round_16_per_break']}",
            flush=True,
        )
    print("\n  --- T4 Frozen-Opp DeltaOppVP (48/48) ---", flush=True)
    for mk in mode_names_6:
        print(f"  T4 {mk:10s}: {t4_delta_opp[mk]}", flush=True)
    print(f"\n[DONE] weights_22.bin SHA={w_sum['file_sha256']} | priors_22.bin SHA={p_sum['file_sha256']}", flush=True)
    print(f"[DONE] Total elapsed: {time.perf_counter() - t_start:.1f}s -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
