#!/usr/bin/env python3
"""Causal-v3 ablation sweep targeting #70 off-manifold distortions (pure CPU):
- Deconfound asymmetric D1 E_map (fixed-effects nuisance + map-mean variance suppression)
- Zero-mean card embeddings (E_hand_disp[1:], E_zoo_proj[1:]) breaking HandCnt gauge drift
- OOD High-Money saturation (Mon 55..240 <= 0.02 VP/coin, midgame Mon 5..60 in [0.045, 0.105])
- Analytical Jacobian causal band aligned strictly to D1_train Sib_1.80B slopes
"""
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
from train_h2_valuenet import compute_ece_10bin, compute_r2, load_npz_files, train_h2_valuenet

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"
PAD = 65535


def audit_int8_candidate(name: str, w_bytes: bytes, val: dict[str, np.ndarray]) -> dict:
    hdr, params = unpack_weights_22(w_bytes)
    qw, qm, qvk = eval_weights_numpy(hdr, params, val)
    tw = val["v_obs_win"].astype(np.float32)
    tm = val["v_obs_mgn"].astype(np.float32)
    tvk = DEFAULT_WIN_SCALE_VP * tw + DEFAULT_LAMBDA_MARGIN * tm
    sc = val["phi_v2_scalars"].astype(np.float32)
    fin = sc[:, 10] > 0.5
    turns = sc[:, 8] * 40.0
    ft = val["frame_type"].astype(np.int32)
    on = val["is_on_trajectory"] == 1
    mcw = val["mc_win"].astype(np.float32)
    gid = val["root_group_id"].astype(np.int64)

    # 1. Causal sibling metrics
    v_idx = np.flatnonzero(gid >= 0)
    ord_i = v_idx[np.argsort(gid[v_idx], kind="mergesort")]
    sg = gid[ord_i]
    ch = np.flatnonzero(np.diff(sg) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [sg.size]))
    ia_l, ib_l = [], []
    ft0_g = ft0_t = ft0_on = ft0_on_g = 0
    sk_g = sk_t = sk_on = sk_on_g = 0
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        grp = ord_i[s0:e0]
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                ia_l.append(int(grp[a]))
                ib_l.append(int(grp[b]))
        ic = int(grp[int(np.argmax(qvk[grp]))])
        it = int(grp[int(np.argmax(tvk[grp]))])
        on_m = np.flatnonzero(on[grp])
        if int(ft[grp[0]]) == 0 and not np.any(fin[grp]):
            ft0_g += 1
            ft0_t += int(ic == it)
            if len(on_m) == 1:
                ft0_on_g += 1
                ft0_on += int(ic == int(grp[int(on_m[0])]))
        elif int(ft[grp[0]]) == 1:
            sk_g += 1
            sk_t += int(ic == it)
            if len(on_m) == 1:
                sk_on_g += 1
                sk_on += int(ic == int(grp[int(on_m[0])]))

    ia = np.asarray(ia_l, dtype=np.int64)
    ib = np.asarray(ib_l, dtype=np.int64)
    dt = tvk[ia] - tvk[ib]
    dp = qvk[ia] - qvk[ib]
    nt = (~fin[ia]) & (~fin[ib])
    ft0_nt = nt & (ft[ia] == 0)
    ft1 = ft[ia] == 1
    ge2 = nt & (np.abs(dt) >= 2.0)

    # Within-map centered R2
    mv_v = val["map_id"].astype(np.int64)
    tw_wm = tw.copy()
    qw_wm = qw.copy()
    for m_id in range(25):
        mm = mv_v == m_id
        if mm.sum() >= 2:
            tw_wm[mm] -= float(tw[mm].mean())
            qw_wm[mm] -= float(qw[mm].mean())

    # 2. Map sweep, Money curve (incl. Map A Mon=34->4 & OOD Mon=60..240), and FDs on 400 midgame states + 3000 post_action states
    mid_idx = np.where((ft == 0) & (~fin) & (turns >= 8.0) & (turns <= 20.0))[0]
    rng = np.random.default_rng(42)
    pick = rng.choice(mid_idx, size=400, replace=False)
    keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base = {k: val[k][pick].copy() for k in keys}
    _, _, vk_b = eval_weights_numpy(hdr, params, base)

    # Map sweep
    mvks = []
    for m in range(25):
        d = {k: v.copy() for k, v in base.items()}
        d["map_id"][:] = m
        _, _, vk_m = eval_weights_numpy(hdr, params, d)
        mvks.append(float(vk_m.mean()))
    mvks = np.asarray(mvks)
    map_span = float(mvks.max() - mvks.min())
    map_a_rel = float(mvks[1] - mvks.mean())
    map_0_rel = float(mvks[0] - mvks.mean())
    map_11_rel = float(mvks[21] - mvks.mean())

    # Money slopes (Original maps & Map A)
    def mon_slope(m1: float, m2: float, force_map: int | None = None) -> float:
        d1 = {k: v.copy() for k, v in base.items()}
        d2 = {k: v.copy() for k, v in base.items()}
        if force_map is not None:
            d1["map_id"][:] = force_map
            d2["map_id"][:] = force_map
        d1["phi_v2_scalars"][:, 23] = m1 / 60.0
        d2["phi_v2_scalars"][:, 23] = m2 / 60.0
        _, _, v1 = eval_weights_numpy(hdr, params, d1)
        _, _, v2 = eval_weights_numpy(hdr, params, d2)
        return float((v2 - v1).mean() / (m2 - m1))

    ms_10_40 = mon_slope(10.0, 40.0)
    ms_mapA_4_34 = mon_slope(4.0, 34.0, force_map=1)
    ms_60_120 = mon_slope(60.0, 120.0)
    ms_80_180 = mon_slope(80.0, 180.0)
    ms_120_240 = mon_slope(120.0, 240.0)

    # Worst-case Map A T7..15 App<=25 spend-30-coins (34->4)
    em_idx = np.where((ft == 0) & (~fin) & (turns >= 7.0) & (turns <= 15.0) & (sc[:, 17] * 100.0 <= 25.0))[0]
    pick_em = rng.choice(em_idx, size=min(400, len(em_idx)), replace=False)
    d_m34 = {k: val[k][pick_em].copy() for k in keys}
    d_m34["map_id"][:] = 1
    d_m04 = {k: v.copy() for k, v in d_m34.items()}
    d_m34["phi_v2_scalars"][:, 23] = 34.0 / 60.0
    d_m04["phi_v2_scalars"][:, 23] = 4.0 / 60.0
    _, _, v_m34 = eval_weights_numpy(hdr, params, d_m34)
    _, _, v_m04 = eval_weights_numpy(hdr, params, d_m04)
    mapA_sp30 = v_m04 - v_m34

    # Single-feature FDs on 3000 post_action rows (matching evaluate_model & #63/#70)
    pa_idx = np.flatnonzero(ft == 0)
    sub_n = min(3000, len(pa_idx))
    step_s = max(1, len(pa_idx) // sub_n)
    s_pa = pa_idx[::step_s][:sub_n]
    base_pa = {k: val[k][s_pa].copy() for k in keys}
    _, _, vk_pa = eval_weights_numpy(hdr, params, base_pa)
    fds = {}
    for nm, col, step in [
        ("Money", 23, 1 / 60.0), ("X", 24, 1 / 5.0), ("AvailWork", 27, 1 / 4.0),
        ("Unis", 29, 1 / 4.0), ("Kiosks", 69, 1 / 5.0), ("Pavilions", 70, 1 / 5.0),
        ("HandCnt", 89, 1 / 8.0), ("Playable", 91, 1 / 5.0), ("Housed", 92, 1 / 5.0),
    ]:
        d = {k: v.copy() for k, v in base_pa.items()}
        d["phi_v2_scalars"][:, col] = np.clip(d["phi_v2_scalars"][:, col] + step, -4.0, 4.0)
        _, _, v1 = eval_weights_numpy(hdr, params, d)
        fds[nm] = round(float((v1 - vk_pa).mean()), 4)

    # Map A seed=20475640-style test: Play 2 Animals (+13 App, +4 Inc, -30 Mon, -2 Hand/Play/Housed, +2 Cont, +2 Anim) vs Take X (+1 X)
    d_p2 = {k: v.copy() for k, v in base.items()}
    d_p2["map_id"][:] = 1
    d_p2["phi_v2_scalars"][:, 23] = 34.0 / 60.0
    _, _, _ = eval_weights_numpy(hdr, params, d_p2)
    d_tx = {k: v.copy() for k, v in d_p2.items()}
    d_tx["phi_v2_scalars"][:, 24] = np.minimum(1.0, d_tx["phi_v2_scalars"][:, 24] + 1.0 / 5.0)
    d_p2["phi_v2_scalars"][:, 17] += 13.0 / 100.0
    d_p2["phi_v2_scalars"][:, 19] += 13.0 / 50.0
    d_p2["phi_v2_scalars"][:, 95] += 13.0 / 50.0
    d_p2["phi_v2_scalars"][:, 96] += 13.0 / 50.0
    d_p2["phi_v2_scalars"][:, 23] = 4.0 / 60.0
    d_p2["phi_v2_scalars"][:, 25] += 4.0 / 40.0
    d_p2["phi_v2_scalars"][:, 89] = np.maximum(0.0, d_p2["phi_v2_scalars"][:, 89] - 2.0 / 8.0)
    d_p2["phi_v2_scalars"][:, 91] = np.maximum(0.0, d_p2["phi_v2_scalars"][:, 91] - 2.0 / 5.0)
    d_p2["phi_v2_scalars"][:, 92] = np.maximum(0.0, d_p2["phi_v2_scalars"][:, 92] - 2.0 / 5.0)
    d_p2["phi_v2_scalars"][:, 73] += 2.0 / 5.0
    d_p2["phi_v2_scalars"][:, 78] += 2.0 / 5.0
    _, _, vk_p2 = eval_weights_numpy(hdr, params, d_p2)
    _, _, vk_tx = eval_weights_numpy(hdr, params, d_tx)
    mapA_play2_vs_x = float((vk_p2 - vk_tx).mean())

    res = {
        "name": name,
        "r2_win_all": round(compute_r2(qw, tw), 5),
        "r2_win_t15": round(compute_r2(qw[turns >= 15.0], tw[turns >= 15.0]), 5),
        "r2_win_wm": round(compute_r2(qw_wm, tw_wm), 5),
        "r2_win_t15_wm": round(compute_r2(qw_wm[turns >= 15.0], tw_wm[turns >= 15.0]), 5),
        "r2_mgn_t15": round(compute_r2(qm[turns >= 15.0], tm[turns >= 15.0]), 5),
        "ece_mc": round(compute_ece_10bin(qw[on], mcw[on]), 5),
        "r2_delta_nt": round(compute_r2(dp[nt], dt[nt]), 5),
        "r2_delta_ft0_nt": round(compute_r2(dp[ft0_nt], dt[ft0_nt]), 5),
        "r2_delta_ft1_sk": round(compute_r2(dp[ft1], dt[ft1]), 5),
        "pair_acc_ge2vp": round(float(np.mean((dp[ge2] > 0) == (dt[ge2] > 0))), 5),
        "ft0_argmax_vobs": round(ft0_t / max(1, ft0_g), 5),
        "ft0_argmax_180b": round(ft0_on / max(1, ft0_on_g), 5),
        "sk_argmax_180b": round(sk_on / max(1, sk_on_g), 5),
        "map_span_vp": round(map_span, 3),
        "map_a_rel_vp": round(map_a_rel, 3),
        "map_0_rel_vp": round(map_0_rel, 3),
        "map_11_rel_vp": round(map_11_rel, 3),
        "mon_10_40": round(ms_10_40, 4),
        "mon_mapA_4_34": round(ms_mapA_4_34, 4),
        "mapA_spend30_mean_vp": round(float(mapA_sp30.mean()), 3),
        "mapA_spend30_min_vp": round(float(mapA_sp30.min()), 3),
        "mon_60_120": round(ms_60_120, 4),
        "mon_80_180": round(ms_80_180, 4),
        "mon_120_240": round(ms_120_240, 4),
        "mapA_play2_vs_x_vp": round(mapA_play2_vs_x, 3),
        "fds": fds,
    }
    return res


def main() -> None:
    tr = load_npz_files([EXP / "a22_180b_vobs_frames_2p_train.npz"])
    val = load_npz_files([EXP / "a22_180b_vobs_frames_2p_val.npz"])

    # Baseline C4 audit first for exact apples-to-apples comparison!
    c4_res = audit_int8_candidate("C4_baseline", (OUT / "weights_22.bin").read_bytes(), val)
    print("\n[BASELINE C4]", json.dumps(c4_res), flush=True)

    # Mask final_trig==1 from root_group_id in train copy (exact C4 non-terminal sibling setup)
    tr_nt = dict(tr)
    gid_nt = tr["root_group_id"].copy()
    gid_nt[tr["phi_v2_scalars"][:, 10] > 0.5] = -1
    tr_nt["root_group_id"] = gid_nt

    configs = [
        (
            "V3_1_logit_bal",
            dict(
                epochs=18, stage1_epochs=4, batch_size=1024, lr=2.2e-3, lr_min=8e-5,
                weight_decay=2.5e-3, emb_weight_decay=2e-2, e_map_weight_decay=0.15, emb_lr_mult=0.8,
                dropout=0.10, input_noise_std=0.0, mc_blend=0.0, mask_aug_prob=0.15,
                global_coef=0.45, delta_coef=4.5, listnet_coef=0.55, pair_rank_coef=0.20,
                mgn_loss_coef=0.35, deconfound_map=True, map_span_coef=0.15,
                zero_mean_card_emb=True, ood_money_coef=1.0, causal_grad_coef=0.50,
                ema_decay=0.995, max_weight_abs=0.22, grad_clip=5.0, seed=6001,
            ),
        ),
        (
            "V3_2_high_delta",
            dict(
                epochs=18, stage1_epochs=4, batch_size=1024, lr=2.2e-3, lr_min=8e-5,
                weight_decay=2.0e-3, emb_weight_decay=1.5e-2, e_map_weight_decay=0.12, emb_lr_mult=0.8,
                dropout=0.10, input_noise_std=0.0, mc_blend=0.0, mask_aug_prob=0.15,
                global_coef=0.40, delta_coef=5.0, listnet_coef=0.55, pair_rank_coef=0.22,
                mgn_loss_coef=0.35, deconfound_map=True, map_span_coef=0.10,
                zero_mean_card_emb=True, ood_money_coef=0.80, causal_grad_coef=0.35,
                ema_decay=0.995, max_weight_abs=0.22, grad_clip=5.0, seed=6002,
            ),
        ),
        (
            "V3_3_tight_fd",
            dict(
                epochs=18, stage1_epochs=4, batch_size=1024, lr=2.2e-3, lr_min=8e-5,
                weight_decay=2.5e-3, emb_weight_decay=2e-2, e_map_weight_decay=0.20, emb_lr_mult=0.8,
                dropout=0.10, input_noise_std=0.0, mc_blend=0.0, mask_aug_prob=0.15,
                global_coef=0.38, delta_coef=4.8, listnet_coef=0.55, pair_rank_coef=0.20,
                mgn_loss_coef=0.35, deconfound_map=True, map_span_coef=0.20,
                zero_mean_card_emb=True, ood_money_coef=1.50, causal_grad_coef=0.80,
                ema_decay=0.995, max_weight_abs=0.22, grad_clip=5.0, seed=6003,
            ),
        ),
    ]

    best_score = -1e9
    best_ckpt = None
    best_res = None
    all_results = []

    for name, cfg in configs:
        print(f"\n================ {name} ================", flush=True)
        model, rep = train_h2_valuenet(tr_nt, val, validate_inputs=False, num_threads=14, **cfg)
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
            w_sum = export_quantized_weights(ckpt, wp, val_data=val, calib_data=tr, max_allowed_delta_win=0.05)
            res = audit_int8_candidate(name, wp.read_bytes(), val)
            res["gptq_max_dw"] = w_sum["quant_max_delta_win"]
            res["gptq_p99_dw"] = w_sum["quant_p99_delta_win"]
        all_results.append(res)
        print(f"[RESULT {name}]", json.dumps(res), flush=True)

        # Joint #70 scorecard requiring ALL hard gates
        ok = (
            res["gptq_max_dw"] < 0.01
            and res["ece_mc"] <= 0.04
            and res["r2_delta_nt"] >= 0.40
            and res["sk_argmax_180b"] >= 0.82
            and res["map_span_vp"] <= 3.0
            and res["mon_80_180"] < 0.04
            and res["mon_60_120"] < 0.04
            and 0.04 <= res["fds"]["Money"] <= 0.11
            and 0.10 <= res["fds"]["HandCnt"] <= 0.38
            and 0.45 <= res["fds"]["X"] <= 0.80
            and res["fds"]["Unis"] > 0.80
            and res["fds"]["Pavilions"] <= 0.0
        )
        sc_val = (
            (10.0 if ok else 0.0)
            + 3.0 * res["r2_delta_nt"]
            + 1.0 * res["ft0_argmax_180b"]
            + 0.5 * res["sk_argmax_180b"]
            + 0.5 * res["r2_win_t15_wm"]
            - 2.0 * res["ece_mc"]
            - 0.05 * res["map_span_vp"]
        )
        if sc_val > best_score:
            best_score = sc_val
            best_ckpt = ckpt
            best_res = res

    (OUT / "v3_sweep_summary.json").write_text(
        json.dumps({"baseline_c4": c4_res, "candidates": all_results, "best": best_res}, indent=2),
        encoding="utf-8",
    )
    if best_ckpt is not None:
        out_pt = OUT / "h2_phase_a_fp32_v3_cand.pt"
        torch.save(best_ckpt, str(out_pt))
        print("\n[BEST V3 SAVED]", out_pt, json.dumps(best_res), flush=True)


if __name__ == "__main__":
    main()
