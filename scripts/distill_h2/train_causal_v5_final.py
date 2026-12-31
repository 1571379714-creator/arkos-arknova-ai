#!/usr/bin/env python3
"""Train Phase A Path B Causal-v5 (Margin-First Non-Saturating, locked 28,216 B H2WT0001, pure CPU).

Makes non-saturating `v_mgn` (exact VP units) the primary sibling-delta & ranking head for Path B
bounded residual fusion (`H2-Mech + clamp(alpha * Delta_2.2, -C, +C)`), while keeping `v_win`
cleanly calibrated (`ECE_mc <= 0.03`) for honest UI `WinPct` display and enforcing ALL Causal-v4
counterfactual safety gates directly on `v_mgn`!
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
    ACTION_NAMES_5,
    DEFAULT_LAMBDA_MARGIN,
    DEFAULT_WIN_SCALE_VP,
    MODE_MASK_PHASE_A,
    eval_weights_numpy,
    unpack_weights_22,
)
from train_h2_valuenet import compute_ece_10bin, compute_r2, load_npz_files, train_h2_valuenet

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"


def audit_margin_first_v5(name: str, w_bytes: bytes, val: dict[str, np.ndarray]) -> dict:
    """Comprehensive Int8 audit directly on `v_mgn` (Path B residual signal) + `v_win` (UI calibration)."""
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

    # 1. Within-root sibling metrics (BOTH v_mgn primary AND v_kernel secondary!)
    v_idx = np.flatnonzero(gid >= 0)
    ord_i = v_idx[np.argsort(gid[v_idx], kind="mergesort")]
    sg = gid[ord_i]
    ch = np.flatnonzero(np.diff(sg) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [sg.size]))
    ia_l, ib_l = [], []
    ft0_g = ft0_tm_ok = ft0_mgn_on = ft0_on_g = 0
    sk_g = sk_tm_ok = sk_mgn_on = sk_on_g = 0
    ft0_vk_on = sk_vk_on = 0
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        grp = ord_i[s0:e0]
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                ia_l.append(int(grp[a]))
                ib_l.append(int(grp[b]))
        ic_m = int(grp[int(np.argmax(qm[grp]))])
        it_m = int(grp[int(np.argmax(tm[grp]))])
        ic_vk = int(grp[int(np.argmax(qvk[grp]))])
        on_m = np.flatnonzero(on[grp])
        if int(ft[grp[0]]) == 0 and not np.any(fin[grp]):
            ft0_g += 1
            ft0_tm_ok += int(ic_m == it_m)
            if len(on_m) == 1:
                ion = int(grp[int(on_m[0])])
                ft0_on_g += 1
                ft0_mgn_on += int(ic_m == ion)
                ft0_vk_on += int(ic_vk == ion)
        elif int(ft[grp[0]]) == 1:
            sk_g += 1
            sk_tm_ok += int(ic_m == it_m)
            if len(on_m) == 1:
                ion = int(grp[int(on_m[0])])
                sk_on_g += 1
                sk_mgn_on += int(ic_m == ion)
                sk_vk_on += int(ic_vk == ion)

    ia = np.asarray(ia_l, dtype=np.int64)
    ib = np.asarray(ib_l, dtype=np.int64)
    dtm = tm[ia] - tm[ib]
    dpm = qm[ia] - qm[ib]
    dt_vk = tvk[ia] - tvk[ib]
    dp_vk = qvk[ia] - qvk[ib]
    nt = (~fin[ia]) & (~fin[ib])
    ft0_nt = nt & (ft[ia] == 0)
    ft1 = ft[ia] == 1
    ge2_m = nt & (np.abs(dtm) >= 2.0)
    ge3_m = nt & (np.abs(dtm) >= 3.0)

    # Within-map centered R2 for win and mgn
    mv_v = val["map_id"].astype(np.int64)
    tw_wm, qw_wm = tw.copy(), qw.copy()
    tm_wm, qm_wm = tm.copy(), qm.copy()
    for m_id in range(25):
        mm = mv_v == m_id
        if mm.sum() >= 2:
            tw_wm[mm] -= float(tw[mm].mean())
            qw_wm[mm] -= float(qw[mm].mean())
            tm_wm[mm] -= float(tm[mm].mean())
            qm_wm[mm] -= float(qm[mm].mean())

    # 2. Map sweep (BOTH v_mgn AND 20*v_win), Money curve, FDs, and #92/#93 counterfactuals directly on v_mgn!
    mid_idx = np.where((ft == 0) & (~fin) & (turns >= 8.0) & (turns <= 20.0))[0]
    rng = np.random.default_rng(42)
    pick_mid = rng.choice(mid_idx, size=min(400, len(mid_idx)), replace=False)
    keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base_mid = {k: val[k][pick_mid].copy() for k in keys}

    mm_by_map = []
    mw_by_map = []
    for m_id in range(25):
        dm = {k: v.copy() for k, v in base_mid.items()}
        dm["map_id"][:] = m_id
        wm_o, mm_o, _ = eval_weights_numpy(hdr, params, dm)
        mm_by_map.append(float(mm_o.mean()))
        mw_by_map.append(float((DEFAULT_WIN_SCALE_VP * wm_o).mean()))
    mm_arr = np.asarray(mm_by_map)
    mw_arr = np.asarray(mw_by_map)

    def _mslope_mgn(m1: float, m2: float, fmap: int | None = None) -> float:
        d1 = {k: v.copy() for k, v in base_mid.items()}
        d2 = {k: v.copy() for k, v in base_mid.items()}
        if fmap is not None:
            d1["map_id"][:] = fmap
            d2["map_id"][:] = fmap
        d1["phi_v2_scalars"][:, 23] = m1 / 60.0
        d2["phi_v2_scalars"][:, 23] = m2 / 60.0
        _, v1, _ = eval_weights_numpy(hdr, params, d1)
        _, v2, _ = eval_weights_numpy(hdr, params, d2)
        return round(float((v2 - v1).mean() / (m2 - m1)), 4)

    # Full post_action 3000-state FDs on v_mgn
    pa_idx = np.flatnonzero(ft == 0)
    sub_n = min(3000, len(pa_idx))
    step_s = max(1, len(pa_idx) // sub_n)
    s_pa = pa_idx[::step_s][:sub_n]
    base_pa = {k: val[k][s_pa].copy() for k in keys}
    _, m_pa0, _ = eval_weights_numpy(hdr, params, base_pa)
    fds_mgn = {}
    for nm, col, step in [
        ("Money", 23, 1.0 / 60.0), ("X", 24, 1.0 / 5.0), ("Income", 25, 1.0 / 40.0),
        ("Workers", 26, 1.0 / 4.0), ("AvailWork", 27, 1.0 / 4.0), ("Partners", 28, 1.0 / 4.0),
        ("Unis", 29, 1.0 / 4.0), ("Supports", 30, 1.0 / 5.0), ("Kiosks", 69, 1.0 / 5.0),
        ("Pavilions", 70, 1.0 / 5.0), ("HandCnt", 89, 1.0 / 8.0),
        ("Playable", 91, 1.0 / 5.0), ("Housed", 92, 1.0 / 5.0),
    ]:
        df = {k: v.copy() for k, v in base_pa.items()}
        df["phi_v2_scalars"][:, col] = np.clip(df["phi_v2_scalars"][:, col] + step, -4.0, 4.0)
        _, mf, _ = eval_weights_numpy(hdr, params, df)
        fds_mgn[nm] = round(float((mf - m_pa0).mean()), 4)

    # 3. #92/#93 Counterfactuals measured DIRECTLY on v_mgn (400 non-terminal turns 5..32 states)
    cf_idx = np.where((ft == 0) & (~fin) & (turns >= 5.0) & (turns <= 32.0))[0]
    rng_cf = np.random.default_rng(9204)
    pick_cf = rng_cf.choice(cf_idx, size=min(400, len(cf_idx)), replace=False)
    base_cf = {k: val[k][pick_cf].copy() for k in keys}
    _, m_cf0, _ = eval_weights_numpy(hdr, params, base_cf)

    slot_cols = [35, 39, 43, 47, 51]
    eff_cols = [36, 40, 44, 48, 52]
    cur_slots = np.clip(np.rint(base_cf["phi_v2_scalars"][:, slot_cols] * 5.0), 1.0, 5.0)
    eff_off = base_cf["phi_v2_scalars"][:, eff_cols] * 6.0 - cur_slots
    slots_mgn = {}
    for a in range(5):
        d5 = {k: v.copy() for k, v in base_cf.items()}
        d1 = {k: v.copy() for k, v in base_cf.items()}
        d5["phi_v2_scalars"][:, slot_cols[a]] = 5.0 / 5.0
        d5["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        d1["phi_v2_scalars"][:, slot_cols[a]] = 1.0 / 5.0
        d1["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        _, v5, _ = eval_weights_numpy(hdr, params, d5)
        _, v1, _ = eval_weights_numpy(hdr, params, d1)
        s_5to1 = v1 - v5

        others = [o for o in range(5) if o != a]
        perm4 = np.array([rng_cf.permutation([1.0, 2.0, 3.0, 4.0]) for _ in range(len(pick_cf))], dtype=np.float32)
        dp_pre = {k: v.copy() for k, v in base_cf.items()}
        dp_post = {k: v.copy() for k, v in base_cf.items()}
        dp_pre["phi_v2_scalars"][:, slot_cols[a]] = 5.0 / 5.0
        dp_pre["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        dp_post["phi_v2_scalars"][:, slot_cols[a]] = 1.0 / 5.0
        dp_post["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        for oi, o_act in enumerate(others):
            sl_o = perm4[:, oi]
            dp_pre["phi_v2_scalars"][:, slot_cols[o_act]] = sl_o / 5.0
            dp_pre["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
            dp_post["phi_v2_scalars"][:, slot_cols[o_act]] = (sl_o + 1.0) / 5.0
            dp_post["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + 1.0 + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
        _, vpre, _ = eval_weights_numpy(hdr, params, dp_pre)
        _, vpost, _ = eval_weights_numpy(hdr, params, dp_post)
        p_5to1 = vpost - vpre
        slots_mgn[ACTION_NAMES_5[a]] = {
            "single_5to1_mean_vp": round(float(s_5to1.mean()), 4),
            "single_5to1_max_vp": round(float(s_5to1.max()), 4),
            "phys_5to1_mean_vp": round(float(p_5to1.mean()), 4),
            "phys_5to1_p95_vp": round(float(np.percentile(p_5to1, 95)), 4),
        }

    d_sp0 = {k: v.copy() for k, v in base_cf.items()}
    d_sp0["phi_v2_scalars"][:, 65:69] = 0.0
    _, m_sp0, _ = eval_weights_numpy(hdr, params, d_sp0)
    spec_enc_mgn = {}
    for nm, col in [("remPetting_65", 65), ("remReptile_66", 66), ("remAviary_67", 67), ("remAqTunnel_68", 68)]:
        d_sp1 = {k: v.copy() for k, v in d_sp0.items()}
        d_sp1["phi_v2_scalars"][:, col] = 1.0
        _, m_sp1, _ = eval_weights_numpy(hdr, params, d_sp1)
        dv = m_sp1 - m_sp0
        spec_enc_mgn[nm] = {
            "mean_vp": round(float(dv.mean()), 4),
            "min_vp": round(float(dv.min()), 4),
            "max_vp": round(float(dv.max()), 4),
        }

    icon_specs = [
        ("africa_73", 73, 1.0 / 5.0), ("americas_74", 74, 1.0 / 5.0), ("asia_75", 75, 1.0 / 5.0),
        ("australia_76", 76, 1.0 / 5.0), ("europe_77", 77, 1.0 / 5.0),
        ("bird_78", 78, 1.0 / 5.0), ("predator_79", 79, 1.0 / 5.0), ("herbivore_80", 80, 1.0 / 5.0),
        ("primate_81", 81, 1.0 / 5.0), ("reptile_82", 82, 1.0 / 5.0), ("bear_83", 83, 1.0 / 5.0),
        ("petting_84", 84, 1.0 / 5.0), ("sea_animal_85", 85, 1.0 / 5.0),
        ("science_86", 86, 1.0 / 6.0), ("water_87", 87, 1.0 / 5.0), ("rock_88", 88, 1.0 / 5.0),
    ]
    icons_mgn = {}
    for nm, col, step in icon_specs:
        d_ic = {k: v.copy() for k, v in base_cf.items()}
        d_ic["phi_v2_scalars"][:, col] = np.clip(d_ic["phi_v2_scalars"][:, col] + step, -4.0, 4.0)
        _, m_ic, _ = eval_weights_numpy(hdr, params, d_ic)
        dv1 = float((m_ic - m_cf0).mean())
        icons_mgn[nm] = {"dmgn_per_1icon": round(dv1, 4), "dmgn_per_unit": round(dv1 / step, 4)}

    d_f0 = {k: v.copy() for k, v in base_cf.items()}
    d_f0["phi_v2_scalars"][:, 10] = 0.0
    d_f1 = {k: v.copy() for k, v in d_f0.items()}
    d_f1["phi_v2_scalars"][:, 10] = 1.0
    _, mf0, _ = eval_weights_numpy(hdr, params, d_f0)
    _, mf1, _ = eval_weights_numpy(hdr, params, d_f1)
    dfin = mf1 - mf0
    vp_diff = base_cf["phi_v2_scalars"][:, 95] * 50.0
    m_beh = vp_diff < -1.0
    m_ahd = vp_diff > 1.0
    d_rd = {k: v.copy() for k, v in base_cf.items()}
    d_rd["phi_v2_scalars"][:, 16] += 1.0 / 6.0
    _, mrd, _ = eval_weights_numpy(hdr, params, d_rd)
    drd = mrd - m_cf0

    clock_mgn = {
        "final_trig_10_all_mean_vp": round(float(dfin.mean()), 4),
        "final_trig_10_behind_mean_vp": round(float(dfin[m_beh].mean()), 4) if m_beh.any() else None,
        "final_trig_10_behind_max_vp": round(float(dfin[m_beh].max()), 4) if m_beh.any() else None,
        "final_trig_10_ahead_mean_vp": round(float(dfin[m_ahd].mean()), 4) if m_ahd.any() else None,
        "round_16_per_break_vp": round(float(drd.mean()), 4),
        "round_16_per_unit_vp": round(float(drd.mean() * 6.0), 4),
    }

    return {
        "name": name,
        "r2_delta_mgn_nt": round(compute_r2(dpm[nt], dtm[nt]), 5),
        "mae_delta_mgn_nt_vp": round(float(np.mean(np.abs(dpm[nt] - dtm[nt]))), 4),
        "corr_delta_mgn_nt": round(float(np.corrcoef(dpm[nt], dtm[nt])[0, 1]), 5),
        "std_ratio_mgn_nt": round(float(np.std(dpm[nt]) / np.std(dtm[nt])), 4),
        "r2_delta_mgn_ft0_nt": round(compute_r2(dpm[ft0_nt], dtm[ft0_nt]), 5),
        "r2_delta_mgn_ft1_sk": round(compute_r2(dpm[ft1], dtm[ft1]), 5),
        "pair_acc_mgn_ge2vp": round(float(np.mean((dpm[ge2_m] > 0) == (dtm[ge2_m] > 0))), 5),
        "pair_acc_mgn_ge3vp": round(float(np.mean((dpm[ge3_m] > 0) == (dtm[ge3_m] > 0))), 5),
        "ft0_argmax_tm": round(ft0_tm_ok / max(1, ft0_g), 5),
        "ft0_argmax_180b_mgn": round(ft0_mgn_on / max(1, ft0_on_g), 5),
        "ft0_argmax_180b_vk": round(ft0_vk_on / max(1, ft0_on_g), 5),
        "sk_argmax_tm": round(sk_tm_ok / max(1, sk_g), 5),
        "sk_argmax_180b_mgn": round(sk_mgn_on / max(1, sk_on_g), 5),
        "sk_argmax_180b_vk": round(sk_vk_on / max(1, sk_on_g), 5),
        "r2_delta_vk_nt": round(compute_r2(dp_vk[nt], dt_vk[nt]), 5),
        "r2_mgn_all": round(compute_r2(qm, tm), 5),
        "r2_mgn_t15": round(compute_r2(qm[turns >= 15.0], tm[turns >= 15.0]), 5),
        "r2_mgn_t15_wm": round(compute_r2(qm_wm[turns >= 15.0], tm_wm[turns >= 15.0]), 5),
        "r2_win_all": round(compute_r2(qw, tw), 5),
        "r2_win_t15": round(compute_r2(qw[turns >= 15.0], tw[turns >= 15.0]), 5),
        "r2_win_t15_wm": round(compute_r2(qw_wm[turns >= 15.0], tw_wm[turns >= 15.0]), 5),
        "ece_mc": round(compute_ece_10bin(qw[on], mcw[on]), 5),
        "mgn_map_span_vp": round(float(mm_arr.max() - mm_arr.min()), 3),
        "mgn_map_a_rel_vp": round(float(mm_arr[1] - mm_arr.mean()), 3),
        "mgn_map_11_rel_vp": round(float(mm_arr[21] - mm_arr.mean()), 3),
        "win_map_span_vp": round(float(mw_arr.max() - mw_arr.min()), 3),
        "mgn_mon_10_40": _mslope_mgn(10.0, 40.0),
        "mgn_mon_mapA_4_34": _mslope_mgn(4.0, 34.0, fmap=1),
        "mgn_mon_60_120": _mslope_mgn(60.0, 120.0),
        "mgn_mon_80_180": _mslope_mgn(80.0, 180.0),
        "mgn_mon_120_240": _mslope_mgn(120.0, 240.0),
        "fds_mgn": fds_mgn,
        "counterfactuals_mgn": {
            "action_slots_5to1": slots_mgn,
            "special_enclosures_0to1": spec_enc_mgn,
            "icons_73_88": icons_mgn,
            "global_clock": clock_mgn,
        },
    }


def main() -> None:
    tr = load_npz_files([EXP / "a22_180b_vobs_frames_2p_train.npz"])
    val = load_npz_files([EXP / "a22_180b_vobs_frames_2p_val.npz"])

    tr_nt = dict(tr)
    gid_nt = tr["root_group_id"].copy()
    gid_nt[tr["phi_v2_scalars"][:, 10] > 0.5] = -1
    tr_nt["root_group_id"] = gid_nt

    print(
        "================ V5_FINAL (22 epochs, Margin-First Non-Saturating Path B, locked 28,216 B H2WT0001) ================",
        flush=True,
    )
    model, rep = train_h2_valuenet(
        tr_nt,
        val,
        validate_inputs=False,
        num_threads=14,
        epochs=22,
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
        global_coef=0.55,
        delta_coef=4.5,
        listnet_coef=0.55,
        pair_rank_coef=0.22,
        mgn_loss_coef=0.80,
        deconfound_map=True,
        map_span_coef=0.08,
        zero_mean_card_emb=True,
        ood_money_coef=0.80,
        causal_grad_coef=0.35,
        causal_v4_coef=0.45,
        margin_first=True,
        ema_decay=0.995,
        max_weight_abs=0.22,
        grad_clip=5.0,
        seed=8010,
    )
    ckpt = {
        "arch": "h2_valuenet_v1",
        "mode_mask": MODE_MASK_PHASE_A,
        "teacher_sha256": "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
        "provenance": "arkos-2.2-1.80b-phase-a-causal-v5-mgn",
        "state_dict": model.state_dict(),
        "numpy_params": model.export_numpy_params(),
        "report": rep,
    }
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "w.bin"
        w_sum = export_quantized_weights(ckpt, wp, val_data=val, calib_data=tr, max_allowed_delta_win=0.01)
        w_bytes = wp.read_bytes()
        res = audit_margin_first_v5("V5_FINAL", w_bytes, val)
        res["gptq_max_dw"] = w_sum["quant_max_delta_win"]
        res["gptq_p99_dw"] = w_sum["quant_p99_delta_win"]
        res["gptq_max_dmgn_vp"] = w_sum["quant_max_delta_mgn_vp"]
    print("\n[V5_FINAL MARGIN-FIRST AUDIT]", json.dumps(res, indent=2), flush=True)

    # Hard #109 gates (fail-closed before promotion!)
    assert res["gptq_max_dw"] < 0.01, f"GPTQ max_dw failed: {res['gptq_max_dw']}"
    assert res["ece_mc"] <= 0.03, f"ECE_mc > 0.03: {res['ece_mc']}"
    assert res["sk_argmax_180b_mgn"] >= 0.83, f"SetupKeep < 83%: {res['sk_argmax_180b_mgn']}"
    assert res["r2_delta_mgn_nt"] >= 0.40, f"R2_delta_mgn_nt < 0.40: {res['r2_delta_mgn_nt']}"
    assert res["mgn_map_span_vp"] <= 1.0, f"v_mgn map_span > 1.0: {res['mgn_map_span_vp']}"
    assert res["win_map_span_vp"] <= 1.2, f"v_win map_span > 1.2: {res['win_map_span_vp']}"
    assert res["mgn_mon_80_180"] < 0.03 and res["mgn_mon_60_120"] < 0.03, f"OOD money failed: {res}"
    assert 0.04 <= res["fds_mgn"]["Money"] <= 0.115, f"FD_Money failed: {res['fds_mgn']}"
    assert 0.10 <= res["fds_mgn"]["HandCnt"] <= 0.38, f"FD_HandCnt failed: {res['fds_mgn']}"
    assert res["fds_mgn"]["Unis"] > 0.80, f"FD_Unis failed: {res['fds_mgn']}"
    assert res["fds_mgn"]["Pavilions"] <= 0.0, f"FD_Pavilions failed: {res['fds_mgn']}"
    cf = res["counterfactuals_mgn"]
    for aname, rec in cf["action_slots_5to1"].items():
        assert rec["single_5to1_mean_vp"] <= 0.0, f"Single 5->1 positive for {aname}: {rec}"
        assert rec["phys_5to1_mean_vp"] <= 0.25, f"Phys 5->1 too high for {aname}: {rec}"
    for sname, rec in cf["special_enclosures_0to1"].items():
        assert 0.0 <= rec["mean_vp"] <= 2.0, f"Spec enc {sname} out of [0, 2]: {rec}"
    for iname, rec in cf["icons_73_88"].items():
        assert rec["dmgn_per_1icon"] >= -0.005, f"Icon {iname} negative: {rec}"
    assert cf["global_clock"]["final_trig_10_behind_mean_vp"] <= 0.0, f"FinalTrig behind > 0: {cf['global_clock']}"
    assert abs(cf["global_clock"]["round_16_per_break_vp"]) <= 0.40, f"Round[16] > 0.40: {cf['global_clock']}"

    # Preserve Causal-v4 backup before promoting Causal-v5!
    v4_bak = OUT / "h2_phase_a_fp32_v4_backup.pt"
    if not v4_bak.is_file() and (OUT / "h2_phase_a_fp32.pt").is_file():
        v4_bak.write_bytes((OUT / "h2_phase_a_fp32.pt").read_bytes())

    torch.save(ckpt, str(OUT / "h2_phase_a_fp32.pt"))
    (OUT / "train_phase_a_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (OUT / "v5_causal_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n[PROMOTED] Saved Causal-v5 (Margin-First) winner to out_phase_a_180b/h2_phase_a_fp32.pt!", flush=True)

    import run_phase_a_export
    run_phase_a_export.main()


if __name__ == "__main__":
    main()
