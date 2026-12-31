#!/usr/bin/env python3
"""Train Phase A Causal-v4 model (pure CPU) addressing ALL 4 verified #92/#93 confounders:
  1. Action-card slots [35..54]: monotonic slot/effPower >= 0, single 5->1 strictly < 0, physical 5->1 <= +0.20 dVK.
  2. Special Enclosures [65..68]: remPetting/remReptile/remAviary/remAqTunnel 0->1 bounded in [0.0, +2.0] dVK.
  3. Icons [73..88] (esp. animal categories [78..85]): strictly non-negative marginal value.
  4. Global clock confounders: FinalTriggered[10] <= 0 when behind & small overall; Round[16] |dVK/break| <= 0.40.
Preserves all Causal-v3 invariants (map_span <= 1.0 VP, OOD Money < 0.03, FD bands, ECE <= 0.04, GPTQ < 0.01).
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
from sweep_causal_v3 import audit_int8_candidate
from train_h2_valuenet import load_npz_files, train_h2_valuenet

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"


def audit_causal_v4_counterfactuals(w_bytes: bytes, val: dict[str, np.ndarray]) -> dict:
    """Comprehensive #92/#93 counterfactual audit on 400 non-terminal post_action val states."""
    hdr, params = unpack_weights_22(w_bytes)
    sc = val["phi_v2_scalars"].astype(np.float32)
    ft = val["frame_type"].astype(np.int32)
    fin = sc[:, 10] > 0.5
    turns = sc[:, 8] * 40.0
    pa_idx = np.where((ft == 0) & (~fin) & (turns >= 5.0) & (turns <= 32.0))[0]
    rng = np.random.default_rng(9204)
    pick = rng.choice(pa_idx, size=min(400, len(pa_idx)), replace=False)
    keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base = {k: val[k][pick].copy() for k in keys}
    _, _, vk_base = eval_weights_numpy(hdr, params, base)

    # 1. Action-Card Slots: single-card 5->1 slide AND physical 5->1 rotation (a: 5->1, others +1)
    slot_cols = [35, 39, 43, 47, 51]
    eff_cols = [36, 40, 44, 48, 52]
    cur_slots = np.clip(np.rint(base["phi_v2_scalars"][:, slot_cols] * 5.0), 1.0, 5.0)
    eff_off = base["phi_v2_scalars"][:, eff_cols] * 6.0 - cur_slots
    action_slots_audit = {}
    for a in range(5):
        # Single-card 5->1 slide (holding other 4 cards fixed)
        d_s5 = {k: v.copy() for k, v in base.items()}
        d_s1 = {k: v.copy() for k, v in base.items()}
        d_s5["phi_v2_scalars"][:, slot_cols[a]] = 5.0 / 5.0
        d_s5["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        d_s1["phi_v2_scalars"][:, slot_cols[a]] = 1.0 / 5.0
        d_s1["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        _, _, v5 = eval_weights_numpy(hdr, params, d_s5)
        _, _, v1 = eval_weights_numpy(hdr, params, d_s1)
        single_5to1 = v1 - v5

        # Physical 5->1 rotation (a: 5->1, other 4 cards +1 slot)
        others = [o for o in range(5) if o != a]
        perm4 = np.array([rng.permutation([1.0, 2.0, 3.0, 4.0]) for _ in range(len(pick))], dtype=np.float32)
        d_pre = {k: v.copy() for k, v in base.items()}
        d_post = {k: v.copy() for k, v in base.items()}
        d_pre["phi_v2_scalars"][:, slot_cols[a]] = 5.0 / 5.0
        d_pre["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        d_post["phi_v2_scalars"][:, slot_cols[a]] = 1.0 / 5.0
        d_post["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        for oi, o_act in enumerate(others):
            sl_o = perm4[:, oi]
            d_pre["phi_v2_scalars"][:, slot_cols[o_act]] = sl_o / 5.0
            d_pre["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
            d_post["phi_v2_scalars"][:, slot_cols[o_act]] = (sl_o + 1.0) / 5.0
            d_post["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + 1.0 + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
        _, _, vpre = eval_weights_numpy(hdr, params, d_pre)
        _, _, vpost = eval_weights_numpy(hdr, params, d_post)
        phys_5to1 = vpost - vpre
        action_slots_audit[ACTION_NAMES_5[a]] = {
            "single_5to1_mean_vp": round(float(single_5to1.mean()), 4),
            "single_5to1_max_vp": round(float(single_5to1.max()), 4),
            "phys_5to1_mean_vp": round(float(phys_5to1.mean()), 4),
            "phys_5to1_p95_vp": round(float(np.percentile(phys_5to1, 95)), 4),
            "phys_5to1_max_vp": round(float(phys_5to1.max()), 4),
        }

    # 2. Special Enclosures [65..68] (0 -> 1.0 full unit)
    sp_names = [
        ("remPetting_65", 65),
        ("remReptile_66", 66),
        ("remAviary_67", 67),
        ("remAqTunnel_68", 68),
    ]
    d_sp0 = {k: v.copy() for k, v in base.items()}
    d_sp0["phi_v2_scalars"][:, 65:69] = 0.0
    _, _, v_sp0 = eval_weights_numpy(hdr, params, d_sp0)
    spec_enc_audit = {}
    for nm, col in sp_names:
        d_sp1 = {k: v.copy() for k, v in d_sp0.items()}
        d_sp1["phi_v2_scalars"][:, col] = 1.0
        _, _, v_sp1 = eval_weights_numpy(hdr, params, d_sp1)
        dv = v_sp1 - v_sp0
        spec_enc_audit[nm] = {
            "mean_vp": round(float(dv.mean()), 4),
            "min_vp": round(float(dv.min()), 4),
            "p95_vp": round(float(np.percentile(dv, 95)), 4),
            "max_vp": round(float(dv.max()), 4),
        }

    # 3. Icons [73..88] (+1 icon step, reported BOTH per +1 icon and per +1.0 scalar unit)
    icon_specs = [
        ("africa_73", 73, 1.0 / 5.0), ("americas_74", 74, 1.0 / 5.0), ("asia_75", 75, 1.0 / 5.0),
        ("australia_76", 76, 1.0 / 5.0), ("europe_77", 77, 1.0 / 5.0),
        ("bird_78", 78, 1.0 / 5.0), ("predator_79", 79, 1.0 / 5.0), ("herbivore_80", 80, 1.0 / 5.0),
        ("primate_81", 81, 1.0 / 5.0), ("reptile_82", 82, 1.0 / 5.0), ("bear_83", 83, 1.0 / 5.0),
        ("petting_84", 84, 1.0 / 5.0), ("sea_animal_85", 85, 1.0 / 5.0),
        ("science_86", 86, 1.0 / 6.0), ("water_87", 87, 1.0 / 5.0), ("rock_88", 88, 1.0 / 5.0),
    ]
    icons_audit = {}
    for nm, col, step in icon_specs:
        d_ic = {k: v.copy() for k, v in base.items()}
        d_ic["phi_v2_scalars"][:, col] = np.clip(d_ic["phi_v2_scalars"][:, col] + step, -4.0, 4.0)
        _, _, v_ic = eval_weights_numpy(hdr, params, d_ic)
        dv1 = float((v_ic - vk_base).mean())
        icons_audit[nm] = {
            "dvk_per_1icon": round(dv1, 4),
            "dvk_per_unit": round(dv1 / step, 4),
        }

    # 4. Global Clock Confounders: FinalTriggered[10] (0->1), FinalLeft[11] (+0.25), Round[16] (+1/6 break)
    d_f0 = {k: v.copy() for k, v in base.items()}
    d_f0["phi_v2_scalars"][:, 10] = 0.0
    d_f1 = {k: v.copy() for k, v in d_f0.items()}
    d_f1["phi_v2_scalars"][:, 10] = 1.0
    _, _, vf0 = eval_weights_numpy(hdr, params, d_f0)
    _, _, vf1 = eval_weights_numpy(hdr, params, d_f1)
    dfin = vf1 - vf0
    vp_diff = base["phi_v2_scalars"][:, 95] * 50.0
    m_beh = vp_diff < -1.0
    m_ahd = vp_diff > 1.0

    d_fl = {k: v.copy() for k, v in base.items()}
    d_fl["phi_v2_scalars"][:, 11] += 0.25
    _, _, vfl = eval_weights_numpy(hdr, params, d_fl)

    d_rd = {k: v.copy() for k, v in base.items()}
    d_rd["phi_v2_scalars"][:, 16] += 1.0 / 6.0
    _, _, vrd = eval_weights_numpy(hdr, params, d_rd)
    drd = vrd - vk_base

    clock_audit = {
        "final_trig_10_all_mean_vp": round(float(dfin.mean()), 4),
        "final_trig_10_behind_mean_vp": round(float(dfin[m_beh].mean()), 4) if m_beh.any() else None,
        "final_trig_10_behind_max_vp": round(float(dfin[m_beh].max()), 4) if m_beh.any() else None,
        "final_trig_10_ahead_mean_vp": round(float(dfin[m_ahd].mean()), 4) if m_ahd.any() else None,
        "final_left_11_plus025_vp": round(float((vfl - vk_base).mean()), 4),
        "round_16_per_break_vp": round(float(drd.mean()), 4),
        "round_16_per_unit_vp": round(float(drd.mean() * 6.0), 4),
    }

    return {
        "action_slots_5to1": action_slots_audit,
        "special_enclosures_0to1": spec_enc_audit,
        "icons_73_88": icons_audit,
        "global_clock": clock_audit,
    }


def main() -> None:
    tr = load_npz_files([EXP / "a22_180b_vobs_frames_2p_train.npz"])
    val = load_npz_files([EXP / "a22_180b_vobs_frames_2p_val.npz"])

    # Baseline V3 audit on #92 counterfactuals for exact before/after table!
    v3_cf = audit_causal_v4_counterfactuals((OUT / "weights_22.bin").read_bytes(), val)
    print("\n[BEFORE Causal-v3 dd9c46d3 #92 AUDIT]", json.dumps(v3_cf, indent=2), flush=True)

    tr_nt = dict(tr)
    gid_nt = tr["root_group_id"].copy()
    gid_nt[tr["phi_v2_scalars"][:, 10] > 0.5] = -1
    tr_nt["root_group_id"] = gid_nt

    print(
        "\n================ V4_FINAL (20 epochs, Causal-v3 + #92/#93 slots/spec-enc/icons/clock counterfactuals) ================",
        flush=True,
    )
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
        global_coef=0.50,
        delta_coef=4.2,
        listnet_coef=0.50,
        pair_rank_coef=0.20,
        mgn_loss_coef=0.35,
        deconfound_map=True,
        map_span_coef=0.06,
        zero_mean_card_emb=True,
        ood_money_coef=0.75,
        causal_grad_coef=0.35,
        causal_v4_coef=0.50,
        ema_decay=0.995,
        max_weight_abs=0.22,
        grad_clip=5.0,
        seed=7002,
    )
    ckpt = {
        "arch": "h2_valuenet_v1",
        "mode_mask": MODE_MASK_PHASE_A,
        "teacher_sha256": "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
        "provenance": "arkos-2.2-1.80b-phase-a-causal-v4",
        "state_dict": model.state_dict(),
        "numpy_params": model.export_numpy_params(),
        "report": rep,
    }
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "w.bin"
        w_sum = export_quantized_weights(ckpt, wp, val_data=val, calib_data=tr, max_allowed_delta_win=0.01)
        w_bytes = wp.read_bytes()
        res = audit_int8_candidate("V4_FINAL", w_bytes, val)
        res["gptq_max_dw"] = w_sum["quant_max_delta_win"]
        res["gptq_p99_dw"] = w_sum["quant_p99_delta_win"]
        cf_res = audit_causal_v4_counterfactuals(w_bytes, val)
        hdr, params = unpack_weights_22(w_bytes)
    res["causal_v4_counterfactuals"] = cf_res
    print("\n[V4_FINAL AUDIT]", json.dumps(res, indent=2), flush=True)

    # Phase-by-phase Goodhart check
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
    p_l, t_l = [], []
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        grp = ord_i[s0:e0]
        if int(ft[grp[0]]) != 0 or np.any(fin[grp]):
            continue
        p_l.append(int(grp[int(np.argmax(qvk[grp]))]))
        t_l.append(int(grp[int(np.argmax(tvk[grp]))]))
    p_a = np.asarray(p_l)
    t_a = np.asarray(t_l)
    turns_g = sc[t_a, 8] * 40.0
    print("\n=== V4_FINAL PHASE-BY-PHASE ARGMAX BIAS (V4 - V_obs_opt) ===")
    for pname, lo, hi in [("Early T<=10", 0, 10.5), ("Mid T=11..22", 10.5, 22.5), ("Late T>=23", 22.5, 99.0)]:
        m = (turns_g >= lo) & (turns_g < hi)
        print(
            f"  {pname:13s} (n={m.sum():4d}) acc={100*np.mean(p_a[m]==t_a[m]):5.1f}% | "
            f"dApp={np.mean((sc[p_a[m],17]-sc[t_a[m],17])*100):+.2f} "
            f"dMon={np.mean((sc[p_a[m],23]-sc[t_a[m],23])*60):+.2f} "
            f"dX={np.mean((sc[p_a[m],24]-sc[t_a[m],24])*5):+.3f} "
            f"dZ={np.mean(z_cnt[p_a[m]]-z_cnt[t_a[m]]):+.3f} "
            f"dUni={np.mean((sc[p_a[m],29]-sc[t_a[m],29])*4):+.3f} "
            f"dAW={np.mean((sc[p_a[m],27]-sc[t_a[m],27])*4):+.3f} "
            f"dHand={np.mean((sc[p_a[m],89]-sc[t_a[m],89])*8):+.3f}"
        )

    # Hard #93 gate checks (fail-closed before promotion!)
    assert res["gptq_max_dw"] < 0.01, f"GPTQ failed: {res['gptq_max_dw']}"
    assert res["ece_mc"] <= 0.04, f"ECE failed: {res['ece_mc']}"
    assert res["map_span_vp"] <= 1.0, f"Map span > 1.0: {res['map_span_vp']}"
    assert res["mon_80_180"] < 0.03 and res["mon_60_120"] < 0.03, f"OOD money failed: {res}"
    assert res["fds"]["Unis"] > 0.80, f"FD_Unis failed: {res['fds']}"
    assert 0.04 <= res["fds"]["Money"] <= 0.11, f"FD_Money failed: {res['fds']}"
    assert 0.10 <= res["fds"]["HandCnt"] <= 0.38, f"FD_HandCnt failed: {res['fds']}"
    assert 0.45 <= res["fds"]["X"] <= 0.80, f"FD_X failed: {res['fds']}"
    assert res["fds"]["Pavilions"] <= 0.0, f"FD_Pavilions failed: {res['fds']}"
    assert res["sk_argmax_180b"] >= 0.82, f"SetupKeep failed: {res['sk_argmax_180b']}"
    assert res["r2_delta_nt"] >= 0.38, f"R2_delta_nt < 0.38: {res['r2_delta_nt']}"

    for aname, rec in cf_res["action_slots_5to1"].items():
        assert rec["single_5to1_mean_vp"] <= 0.0, f"Single 5->1 positive for {aname}: {rec}"
        assert rec["phys_5to1_mean_vp"] <= 0.20, f"Physical 5->1 > +0.20 for {aname}: {rec}"
    for sname, rec in cf_res["special_enclosures_0to1"].items():
        assert 0.0 <= rec["mean_vp"] <= 2.0, f"Special enclosure {sname} out of [0, 2]: {rec}"
    for iname, rec in cf_res["icons_73_88"].items():
        assert rec["dvk_per_1icon"] >= -0.005, f"Icon {iname} negative: {rec}"
    assert cf_res["global_clock"]["final_trig_10_behind_mean_vp"] <= 0.0, f"FinalTriggered behind > 0: {cf_res['global_clock']}"
    assert abs(cf_res["global_clock"]["round_16_per_break_vp"]) <= 0.40, f"Round[16] per break > 0.40: {cf_res['global_clock']}"

    # Back up Causal-v3 checkpoint before promoting Causal-v4
    v3_bak = OUT / "h2_phase_a_fp32_v3_backup.pt"
    if not v3_bak.is_file() and (OUT / "h2_phase_a_fp32.pt").is_file():
        v3_bak.write_bytes((OUT / "h2_phase_a_fp32.pt").read_bytes())

    torch.save(ckpt, str(OUT / "h2_phase_a_fp32.pt"))
    (OUT / "train_phase_a_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (OUT / "v4_causal_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n[PROMOTED] Saved Causal-v4 winner to out_phase_a_180b/h2_phase_a_fp32.pt!", flush=True)

    import run_phase_a_export
    run_phase_a_export.main()


if __name__ == "__main__":
    main()
