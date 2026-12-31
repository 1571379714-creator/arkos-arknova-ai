#!/usr/bin/env python3
"""Train final Phase A Causal-v3 model (20 ep), run full #70 audit + 1-ply Goodhart check, and promote to out_phase_a_180b."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from quantize_export import export_quantized_weights
from schema import (
    DEFAULT_LAMBDA_MARGIN,
    DEFAULT_WIN_SCALE_VP,
    MODE_MASK_PHASE_A,
    eval_weights_numpy,
    unpack_weights_22,
)
from sweep_causal_v3 import audit_int8_candidate
from train_h2_valuenet import load_npz_files, train_h2_valuenet

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"


def main() -> None:
    tr = load_npz_files([EXP / "a22_180b_vobs_frames_2p_train.npz"])
    val = load_npz_files([EXP / "a22_180b_vobs_frames_2p_val.npz"])

    tr_nt = dict(tr)
    gid_nt = tr["root_group_id"].copy()
    gid_nt[tr["phi_v2_scalars"][:, 10] > 0.5] = -1
    tr_nt["root_group_id"] = gid_nt

    print("================ V3_FINAL (20 epochs, logit-space turn-decaying map deconfound + hybrid causal Jacobian) ================", flush=True)
    model, rep = train_h2_valuenet(
        tr_nt,
        val,
        validate_inputs=False,
        num_threads=14,
        epochs=20,
        stage1_epochs=5,
        batch_size=1024,
        lr=2.0e-3,
        lr_min=4e-5,
        weight_decay=1.2e-3,
        emb_weight_decay=1.2e-2,
        e_map_weight_decay=0.05,
        emb_lr_mult=0.7,
        dropout=0.10,
        input_noise_std=0.0,
        mc_blend=0.0,
        mask_aug_prob=0.15,
        global_coef=0.48,
        delta_coef=3.8,
        listnet_coef=0.50,
        pair_rank_coef=0.20,
        mgn_loss_coef=0.35,
        deconfound_map=True,
        map_span_coef=0.06,
        zero_mean_card_emb=True,
        ood_money_coef=0.75,
        causal_grad_coef=0.35,
        ema_decay=0.995,
        max_weight_abs=0.22,
        grad_clip=5.0,
        seed=6010,
    )
    ckpt = {
        "arch": "h2_valuenet_v1",
        "mode_mask": MODE_MASK_PHASE_A,
        "teacher_sha256": "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
        "provenance": "arkos-2.2-1.80b-phase-a-causal-v3",
        "state_dict": model.state_dict(),
        "numpy_params": model.export_numpy_params(),
        "report": rep,
    }
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "w.bin"
        w_sum = export_quantized_weights(ckpt, wp, val_data=val, calib_data=tr, max_allowed_delta_win=0.01)
        res = audit_int8_candidate("V3_FINAL", wp.read_bytes(), val)
        res["gptq_max_dw"] = w_sum["quant_max_delta_win"]
        res["gptq_p99_dw"] = w_sum["quant_p99_delta_win"]
    print("\n[V3_FINAL AUDIT]", json.dumps(res, indent=2), flush=True)

    # Compare against saved sweep winner (V3_1_logit_bal) and pick the strictly best passing model!
    cand_p = OUT / "h2_phase_a_fp32_v3_cand.pt"
    if cand_p.is_file():
        cand_ckpt = torch.load(str(cand_p), map_location="cpu", weights_only=False)
        with tempfile.TemporaryDirectory() as td:
            wp_c = Path(td) / "wc.bin"
            wc_sum = export_quantized_weights(cand_ckpt, wp_c, val_data=val, calib_data=tr, max_allowed_delta_win=0.01)
            res_c = audit_int8_candidate("V3_SWEEP_BEST", wp_c.read_bytes(), val)
            res_c["gptq_max_dw"] = wc_sum["quant_max_delta_win"]
            res_c["gptq_p99_dw"] = wc_sum["quant_p99_delta_win"]

        def _passes(r: dict) -> bool:
            return (
                r["gptq_max_dw"] < 0.01
                and r["ece_mc"] <= 0.04
                and r["map_span_vp"] <= 3.0
                and r["mon_80_180"] < 0.04
                and r["mon_60_120"] < 0.04
                and 0.04 <= r["fds"]["Money"] <= 0.11
                and 0.10 <= r["fds"]["HandCnt"] <= 0.38
                and 0.45 <= r["fds"]["X"] <= 0.80
                and r["fds"]["Unis"] > 0.80
                and r["fds"]["Pavilions"] <= 0.0
                and r["sk_argmax_180b"] >= 0.82
            )

        def _rank(r: dict) -> float:
            return (
                (10.0 if _passes(r) else 0.0)
                + (5.0 if r["r2_delta_nt"] >= 0.40 else 0.0)
                + 3.0 * r["r2_delta_nt"]
                + 1.0 * r["ft0_argmax_180b"]
                + 0.5 * r["sk_argmax_180b"]
                + 0.5 * r["r2_win_t15_wm"]
                - 1.5 * r["ece_mc"]
                - 0.05 * r["map_span_vp"]
            )

        if _rank(res_c) > _rank(res):
            print("[SELECT] Sweep winner beat V3_FINAL; selecting V3_SWEEP_BEST!", flush=True)
            ckpt, rep, res = cand_ckpt, cand_ckpt["report"], res_c
        else:
            print("[SELECT] V3_FINAL won cleanly!", flush=True)

    # Also verify exact real action-category calibration & per-phase argmax bias on Int8 V3_FINAL!
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "w.bin"
        export_quantized_weights(ckpt, wp, val_data=val, calib_data=tr, max_allowed_delta_win=0.01)
        hdr, params = unpack_weights_22(wp.read_bytes())
    qw, qm, qvk = eval_weights_numpy(hdr, params, val)
    tvk = DEFAULT_WIN_SCALE_VP * val["v_obs_win"].astype(np.float32) + DEFAULT_LAMBDA_MARGIN * val["v_obs_mgn"].astype(np.float32)
    sc = val["phi_v2_scalars"].astype(np.float32)
    fin = sc[:, 10] > 0.5
    ft = val["frame_type"].astype(np.int32)
    gid = val["root_group_id"].astype(np.int64)
    z_cnt = np.sum(val["zoo_cids"] != 65535, axis=1).astype(np.float32)

    v_idx = np.flatnonzero(gid >= 0)
    ord_i = v_idx[np.argsort(gid[v_idx], kind="mergesort")]
    sg = gid[ord_i]
    ch = np.flatnonzero(np.diff(sg) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [sg.size]))
    c4_p, t_p = [], []
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        grp = ord_i[s0:e0]
        if int(ft[grp[0]]) != 0 or np.any(fin[grp]):
            continue
        c4_p.append(int(grp[int(np.argmax(qvk[grp]))]))
        t_p.append(int(grp[int(np.argmax(tvk[grp]))]))
    c4_p = np.asarray(c4_p)
    t_p = np.asarray(t_p)
    turns_g = sc[t_p, 8] * 40.0
    print("\n=== V3_FINAL PHASE-BY-PHASE ARGMAX BIAS (V3 - V_obs_opt) ===")
    for pname, lo, hi in [("Early T<=10", 0, 10.5), ("Mid T=11..22", 10.5, 22.5), ("Late T>=23", 22.5, 99.0)]:
        m = (turns_g >= lo) & (turns_g < hi)
        print(
            f"  {pname:13s} (n={m.sum():4d}) acc={100*np.mean(c4_p[m]==t_p[m]):5.1f}% | "
            f"dApp={np.mean((sc[c4_p[m],17]-sc[t_p[m],17])*100):+.2f} "
            f"dMon={np.mean((sc[c4_p[m],23]-sc[t_p[m],23])*60):+.2f} "
            f"dX={np.mean((sc[c4_p[m],24]-sc[t_p[m],24])*5):+.3f} "
            f"dZ={np.mean(z_cnt[c4_p[m]]-z_cnt[t_p[m]]):+.3f} "
            f"dUni={np.mean((sc[c4_p[m],29]-sc[t_p[m],29])*4):+.3f} "
            f"dAW={np.mean((sc[c4_p[m],27]-sc[t_p[m],27])*4):+.3f} "
            f"dHand={np.mean((sc[c4_p[m],89]-sc[t_p[m],89])*8):+.3f}"
        )

    # Save as new production checkpoint h2_phase_a_fp32.pt if all hard #70 gates pass!
    assert res["gptq_max_dw"] < 0.01, f"GPTQ failed: {res['gptq_max_dw']}"
    assert res["ece_mc"] <= 0.04, f"ECE failed: {res['ece_mc']}"
    assert res["map_span_vp"] <= 3.0, f"Map span too large: {res['map_span_vp']}"
    assert res["mon_60_120"] < 0.04 and res["mon_80_180"] < 0.04 and res["mon_120_240"] < 0.04, f"OOD money failed: {res}"
    assert res["fds"]["Unis"] > 0.80, f"FD_Unis failed: {res['fds']}"
    assert 0.04 <= res["fds"]["Money"] <= 0.11, f"FD_Money failed: {res['fds']}"
    assert 0.10 <= res["fds"]["HandCnt"] <= 0.38, f"FD_HandCnt failed: {res['fds']}"
    assert 0.45 <= res["fds"]["X"] <= 0.80, f"FD_X failed: {res['fds']}"
    assert res["fds"]["Pavilions"] <= 0.0, f"FD_Pavilions failed: {res['fds']}"
    assert res["sk_argmax_180b"] >= 0.82, f"SetupKeep failed: {res['sk_argmax_180b']}"
    assert res["r2_delta_nt"] >= 0.395, f"R2_delta_nt too low: {res['r2_delta_nt']}"

    # Back up C4 baseline once before overwriting if not already backed up
    c4_bak = OUT / "h2_phase_a_fp32_c4_backup.pt"
    if not c4_bak.is_file() and (OUT / "h2_phase_a_fp32.pt").is_file():
        c4_bak.write_bytes((OUT / "h2_phase_a_fp32.pt").read_bytes())

    torch.save(ckpt, str(OUT / "h2_phase_a_fp32.pt"))
    (OUT / "train_phase_a_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (OUT / "v3_causal_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n[PROMOTED] Saved Causal-v3 winner to out_phase_a_180b/h2_phase_a_fp32.pt!", flush=True)

    # Immediately run full Phase A export pipeline (weights_22.bin, priors_22.bin, d3_eval_ref.json, distill_phase_a_report.json)
    import run_phase_a_export
    run_phase_a_export.main()


if __name__ == "__main__":
    main()
