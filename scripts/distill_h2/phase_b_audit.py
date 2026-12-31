#!/usr/bin/env python3
"""Reusable Phase B (8-mode Universal, ModeMask=0x1FF) Int8 evaluator & 4-mode counterfactual auditor."""
from __future__ import annotations

import os
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np

from schema import (
    ACTION_NAMES_5,
    DEFAULT_LAMBDA_MARGIN,
    DEFAULT_WIN_SCALE_VP,
    eval_weights_numpy,
    unpack_weights_22,
)
from train_h2_valuenet import compute_ece_10bin, compute_r2


def merge_d4_and_d1(d4: dict[str, np.ndarray], d1: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Safely concatenate D4-Train (all modes) and D1-Train (1.80B 2P Mar+Draft) with disjoint root_group_id."""
    max_gid = int(np.max(d4["root_group_id"]))
    offset = max_gid + 1000
    d1_gid = d1["root_group_id"].astype(np.int64).copy()
    d1_gid = np.where(d1_gid >= 0, d1_gid + offset, -1)
    merged: dict[str, np.ndarray] = {}
    for k in d4.keys():
        if k == "root_group_id":
            merged[k] = np.concatenate([d4[k].astype(np.int64), d1_gid], axis=0)
        else:
            merged[k] = np.concatenate([d4[k], d1[k].astype(d4[k].dtype, copy=False)], axis=0)
    return merged


def _eval_slice_sibling_and_global(
    qw: np.ndarray,
    qm: np.ndarray,
    qvk: np.ndarray,
    data: dict[str, np.ndarray],
    row_mask: np.ndarray,
) -> dict[str, Any]:
    n = int(row_mask.sum())
    if n < 10:
        return {"n": n}

    tw = data["v_obs_win"].astype(np.float32)
    tm = data["v_obs_mgn"].astype(np.float32)
    sc = data["phi_v2_scalars"].astype(np.float32)
    turns = sc[:, 8] * 40.0
    fin = sc[:, 10] > 0.5
    ft = data["frame_type"].astype(np.int32)
    on = data["is_on_trajectory"] == 1
    mcw = data["mc_win"].astype(np.float32)
    gid = data["root_group_id"].astype(np.int64)
    mv = data["map_id"].astype(np.int64)

    m_on = row_mask & on & np.isfinite(mcw)
    m_t15 = row_mask & (turns >= 15.0)

    # Within-map centered R2
    tm_s = tm[row_mask].copy()
    qm_s = qm[row_mask].copy()
    tw_s = tw[row_mask].copy()
    qw_s = qw[row_mask].copy()
    mv_s = mv[row_mask]
    for m_id in range(25):
        mm = mv_s == m_id
        if mm.sum() >= 2:
            tm_s[mm] -= float(tm_s[mm].mean())
            qm_s[mm] -= float(qm_s[mm].mean())
            tw_s[mm] -= float(tw_s[mm].mean())
            qw_s[mm] -= float(qw_s[mm].mean())

    # Sibling delta & argmax metrics strictly inside row_mask
    v_idx = np.flatnonzero(row_mask & (gid >= 0))
    ia_l, ib_l = [], []
    ft0_g = ft0_tm = ft0_on = ft0_on_g = 0
    sk_g = sk_tm = sk_on = sk_on_g = 0
    if len(v_idx) >= 2:
        ord_i = v_idx[np.argsort(gid[v_idx], kind="mergesort")]
        sg = gid[ord_i]
        ch = np.flatnonzero(np.diff(sg) != 0) + 1
        starts = np.concatenate(([0], ch))
        ends = np.concatenate((ch, [sg.size]))
        for s0, e0 in zip(starts, ends):
            if e0 - s0 < 2:
                continue
            grp = ord_i[s0:e0]
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    ia_l.append(int(grp[a]))
                    ib_l.append(int(grp[b]))
            ic = int(grp[int(np.argmax(qm[grp]))])
            it = int(grp[int(np.argmax(tm[grp]))])
            on_m = np.flatnonzero(on[grp])
            if int(ft[grp[0]]) == 0 and not np.any(fin[grp]):
                ft0_g += 1
                ft0_tm += int(ic == it)
                if len(on_m) == 1:
                    ft0_on_g += 1
                    ft0_on += int(ic == int(grp[int(on_m[0])]))
            elif int(ft[grp[0]]) == 1:
                sk_g += 1
                sk_tm += int(ic == it)
                if len(on_m) == 1:
                    sk_on_g += 1
                    sk_on += int(ic == int(grp[int(on_m[0])]))

    out: dict[str, Any] = {
        "n": n,
        "r2_win_all": round(compute_r2(qw[row_mask], tw[row_mask]), 5),
        "r2_win_wm": round(compute_r2(qw_s, tw_s), 5),
        "r2_mgn_all": round(compute_r2(qm[row_mask], tm[row_mask]), 5),
        "r2_mgn_wm": round(compute_r2(qm_s, tm_s), 5),
        "r2_mgn_t15": round(compute_r2(qm[m_t15], tm[m_t15]), 5) if m_t15.sum() >= 10 else None,
        "r2_win_t15": round(compute_r2(qw[m_t15], tw[m_t15]), 5) if m_t15.sum() >= 10 else None,
        "ece_mc": round(compute_ece_10bin(qw[m_on], mcw[m_on]), 5) if m_on.sum() >= 20 else None,
    }
    if len(ia_l) >= 4:
        ia = np.asarray(ia_l, dtype=np.int64)
        ib = np.asarray(ib_l, dtype=np.int64)
        dtm = tm[ia] - tm[ib]
        dpm = qm[ia] - qm[ib]
        nt = (~fin[ia]) & (~fin[ib])
        ft0_nt = nt & (ft[ia] == 0)
        ft1 = ft[ia] == 1
        ge3 = nt & (np.abs(dtm) >= 3.0)
        out.update(
            {
                "n_pairs_nt": int(nt.sum()),
                "r2_delta_mgn_nt": round(compute_r2(dpm[nt], dtm[nt]), 5) if nt.sum() >= 4 else None,
                "mae_delta_mgn_nt": round(float(np.mean(np.abs(dpm[nt] - dtm[nt]))), 4) if nt.sum() >= 4 else None,
                "r2_delta_mgn_ft0_nt": round(compute_r2(dpm[ft0_nt], dtm[ft0_nt]), 5) if ft0_nt.sum() >= 4 else None,
                "r2_delta_mgn_ft1_sk": round(compute_r2(dpm[ft1], dtm[ft1]), 5) if ft1.sum() >= 4 else None,
                "pair_acc_mgn_ge3vp": round(float(np.mean((dpm[ge3] > 0) == (dtm[ge3] > 0))), 5) if ge3.sum() >= 4 else None,
                "ft0_groups": ft0_g,
                "ft0_argmax_tm": round(ft0_tm / max(1, ft0_g), 5) if ft0_g > 0 else None,
                "ft0_argmax_policy": round(ft0_on / max(1, ft0_on_g), 5) if ft0_on_g > 0 else None,
                "sk_groups": sk_g,
                "sk_argmax_tm": round(sk_tm / max(1, sk_g), 5) if sk_g > 0 else None,
                "sk_argmax_policy": round(sk_on / max(1, sk_on_g), 5) if sk_on_g > 0 else None,
            }
        )
    return out


def audit_counterfactuals_on_slice(
    hdr: dict[str, Any],
    params: dict[str, Any],
    data: dict[str, np.ndarray],
    row_mask: np.ndarray,
    *,
    n_sample: int = 300,
    seed: int = 9204,
) -> dict[str, Any]:
    """Run ALL #92/#93/#70 counterfactual safety checks directly on `v_mgn` (and `v_win` map span) for a mode slice."""
    sc = data["phi_v2_scalars"].astype(np.float32)
    ft = data["frame_type"].astype(np.int32)
    fin = sc[:, 10] > 0.5
    turns = sc[:, 8] * 40.0
    cand = np.flatnonzero(row_mask & (ft == 0) & (~fin) & (turns >= 5.0) & (turns <= 32.0))
    if len(cand) < 20:
        cand = np.flatnonzero(row_mask & (ft == 0) & (~fin))
    rng = np.random.default_rng(seed)
    pick = rng.choice(cand, size=min(n_sample, len(cand)), replace=False)
    keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base = {k: data[k][pick].copy() for k in keys}
    _, m0, _ = eval_weights_numpy(hdr, params, base)

    # 1. Map span (both v_mgn and 20*v_win)
    mm_by_map, mw_by_map = [], []
    for m_id in range(25):
        dm = {k: v.copy() for k, v in base.items()}
        dm["map_id"][:] = m_id
        wo, mo, _ = eval_weights_numpy(hdr, params, dm)
        mm_by_map.append(float(mo.mean()))
        mw_by_map.append(float((DEFAULT_WIN_SCALE_VP * wo).mean()))
    mm_arr = np.asarray(mm_by_map)
    mw_arr = np.asarray(mw_by_map)

    # 2. Money curve (10->40, 60->120, 80->180, 120->240) & core FDs
    def _mslope(m1: float, m2: float) -> float:
        d1 = {k: v.copy() for k, v in base.items()}
        d2 = {k: v.copy() for k, v in base.items()}
        d1["phi_v2_scalars"][:, 23] = m1 / 60.0
        d2["phi_v2_scalars"][:, 23] = m2 / 60.0
        _, v1, _ = eval_weights_numpy(hdr, params, d1)
        _, v2, _ = eval_weights_numpy(hdr, params, d2)
        return round(float((v2 - v1).mean() / (m2 - m1)), 4)

    fds = {}
    for nm, col, st in [
        ("Money", 23, 1 / 60.0), ("X", 24, 1 / 5.0), ("Unis", 29, 1 / 4.0),
        ("Pavilions", 70, 1 / 5.0), ("HandCnt", 89, 1 / 8.0),
    ]:
        df = {k: v.copy() for k, v in base.items()}
        df["phi_v2_scalars"][:, col] = np.clip(df["phi_v2_scalars"][:, col] + st, -4.0, 4.0)
        _, mf, _ = eval_weights_numpy(hdr, params, df)
        fds[nm] = round(float((mf - m0).mean()), 4)

    # 3. Action slots single 5->1 & physical 5->1
    slot_cols = [35, 39, 43, 47, 51]
    eff_cols = [36, 40, 44, 48, 52]
    cur_slots = np.clip(np.rint(base["phi_v2_scalars"][:, slot_cols] * 5.0), 1.0, 5.0)
    eff_off = base["phi_v2_scalars"][:, eff_cols] * 6.0 - cur_slots
    slots = {}
    for a in range(5):
        d5 = {k: v.copy() for k, v in base.items()}
        d1 = {k: v.copy() for k, v in base.items()}
        d5["phi_v2_scalars"][:, slot_cols[a]] = 1.0
        d5["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        d1["phi_v2_scalars"][:, slot_cols[a]] = 0.2
        d1["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        _, v5, _ = eval_weights_numpy(hdr, params, d5)
        _, v1, _ = eval_weights_numpy(hdr, params, d1)

        others = [o for o in range(5) if o != a]
        perm4 = np.array([rng.permutation([1.0, 2.0, 3.0, 4.0]) for _ in range(len(pick))], dtype=np.float32)
        dp_pre = {k: v.copy() for k, v in base.items()}
        dp_post = {k: v.copy() for k, v in base.items()}
        dp_pre["phi_v2_scalars"][:, slot_cols[a]] = 1.0
        dp_pre["phi_v2_scalars"][:, eff_cols[a]] = np.clip((5.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        dp_post["phi_v2_scalars"][:, slot_cols[a]] = 0.2
        dp_post["phi_v2_scalars"][:, eff_cols[a]] = np.clip((1.0 + eff_off[:, a]) / 6.0, -0.5, 1.5)
        for oi, o_act in enumerate(others):
            sl_o = perm4[:, oi]
            dp_pre["phi_v2_scalars"][:, slot_cols[o_act]] = sl_o / 5.0
            dp_pre["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
            dp_post["phi_v2_scalars"][:, slot_cols[o_act]] = (sl_o + 1.0) / 5.0
            dp_post["phi_v2_scalars"][:, eff_cols[o_act]] = np.clip((sl_o + 1.0 + eff_off[:, o_act]) / 6.0, -0.5, 1.5)
        _, vpre, _ = eval_weights_numpy(hdr, params, dp_pre)
        _, vpost, _ = eval_weights_numpy(hdr, params, dp_post)
        slots[ACTION_NAMES_5[a]] = {
            "single_5to1": round(float((v1 - v5).mean()), 3),
            "phys_5to1": round(float((vpost - vpre).mean()), 3),
        }

    # 4. Special enclosures [65..68] (0 -> 1)
    d_sp0 = {k: v.copy() for k, v in base.items()}
    d_sp0["phi_v2_scalars"][:, 65:69] = 0.0
    _, m_sp0, _ = eval_weights_numpy(hdr, params, d_sp0)
    spec_enc = {}
    for nm, col in [("remPetting_65", 65), ("remReptile_66", 66), ("remAviary_67", 67), ("remAqTunnel_68", 68)]:
        d_sp1 = {k: v.copy() for k, v in d_sp0.items()}
        d_sp1["phi_v2_scalars"][:, col] = 1.0
        _, m_sp1, _ = eval_weights_numpy(hdr, params, d_sp1)
        dv = m_sp1 - m_sp0
        spec_enc[nm] = {"mean": round(float(dv.mean()), 3), "max": round(float(dv.max()), 3)}

    # 5. All 16 icons [73..88]
    icon_names = [
        ("africa_73", 73, 0.2), ("americas_74", 74, 0.2), ("asia_75", 75, 0.2), ("australia_76", 76, 0.2), ("europe_77", 77, 0.2),
        ("bird_78", 78, 0.2), ("predator_79", 79, 0.2), ("herbivore_80", 80, 0.2), ("primate_81", 81, 0.2),
        ("reptile_82", 82, 0.2), ("bear_83", 83, 0.2), ("petting_84", 84, 0.2), ("sea_animal_85", 85, 0.2),
        ("science_86", 86, 1.0 / 6.0), ("water_87", 87, 0.2), ("rock_88", 88, 0.2),
    ]
    icons = {}
    for nm, col, st in icon_names:
        di = {k: v.copy() for k, v in base.items()}
        di["phi_v2_scalars"][:, col] = np.clip(di["phi_v2_scalars"][:, col] + st, -4.0, 4.0)
        _, mi, _ = eval_weights_numpy(hdr, params, di)
        icons[nm] = round(float((mi - m0).mean()), 4)

    # 6. Global clock: FinalTriggered[10] (behind/ahead/all) & Round[16] (+1/6 break)
    d_f0 = {k: v.copy() for k, v in base.items()}
    d_f0["phi_v2_scalars"][:, 10] = 0.0
    d_f1 = {k: v.copy() for k, v in d_f0.items()}
    d_f1["phi_v2_scalars"][:, 10] = 1.0
    _, mf0, _ = eval_weights_numpy(hdr, params, d_f0)
    _, mf1, _ = eval_weights_numpy(hdr, params, d_f1)
    dfin = mf1 - mf0
    vp_diff = base["phi_v2_scalars"][:, 95] * 50.0
    m_beh = vp_diff < -1.0
    m_ahd = vp_diff > 1.0
    d_rd = {k: v.copy() for k, v in base.items()}
    d_rd["phi_v2_scalars"][:, 16] += 1.0 / 6.0
    _, mrd, _ = eval_weights_numpy(hdr, params, d_rd)

    return {
        "n_sample": int(len(pick)),
        "mgn_map_span_vp": round(float(mm_arr.max() - mm_arr.min()), 3),
        "win_map_span_vp": round(float(mw_arr.max() - mw_arr.min()), 3),
        "mon_10_40": _mslope(10.0, 40.0),
        "mon_60_120": _mslope(60.0, 120.0),
        "mon_80_180": _mslope(80.0, 180.0),
        "mon_120_240": _mslope(120.0, 240.0),
        "fds_mgn": fds,
        "action_slots_5to1": slots,
        "special_enclosures_0to1": spec_enc,
        "icons_min_16": round(float(min(icons.values())), 4),
        "icons_pos_count": int(sum(1 for v in icons.values() if v >= 0.0)),
        "icons_73_88": icons,
        "final_trig_10_behind": round(float(dfin[m_beh].mean()), 3) if m_beh.any() else None,
        "final_trig_10_ahead": round(float(dfin[m_ahd].mean()), 3) if m_ahd.any() else None,
        "final_trig_10_all": round(float(dfin.mean()), 3),
        "round_16_per_break": round(float((mrd - m0).mean()), 4),
    }


def full_phase_b_audit(
    name: str,
    w_bytes: bytes,
    d4_val: dict[str, np.ndarray],
    d1_val: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Complete per-mode Phase B evaluation on D4-Val (all 8 modes) + D1-Val (1.80B 2P) + 4-mode counterfactuals."""
    hdr, params = unpack_weights_22(w_bytes)
    qw4, qm4, qvk4 = eval_weights_numpy(hdr, params, d4_val)
    qw1, qm1, qvk1 = eval_weights_numpy(hdr, params, d1_val)

    np4 = d4_val["n_players"]
    rs4 = d4_val["ruleset"]
    pf4 = d4_val["peaceful"]
    all4 = np.ones((len(np4),), dtype=bool)

    slices = {
        "d4_all": all4,
        "2p_marine_std": (np4 == 2) & (rs4 == 1) & (pf4 == 0),
        "2p_base": (np4 == 2) & (rs4 == 0),
        "2p_peaceful": (np4 == 2) & (pf4 == 1),
        "3p_marine": (np4 == 3) & (rs4 == 1),
        "3p_base": (np4 == 3) & (rs4 == 0),
        "4p_marine": (np4 == 4) & (rs4 == 1),
        "4p_base": (np4 == 4) & (rs4 == 0),
        "all_2p": (np4 == 2),
        "all_3p": (np4 == 3),
        "all_4p": (np4 == 4),
        "all_marine": (rs4 == 1),
        "all_base": (rs4 == 0),
        "all_peaceful": (pf4 == 1),
    }
    by_mode = {
        k: _eval_slice_sibling_and_global(qw4, qm4, qvk4, d4_val, m)
        for k, m in slices.items()
    }
    d1_bench = _eval_slice_sibling_and_global(
        qw1, qm1, qvk1, d1_val, np.ones((len(d1_val["n_players"]),), dtype=bool)
    )

    cf_modes = {
        "2p_marine": audit_counterfactuals_on_slice(hdr, params, d4_val, (np4 == 2) & (rs4 == 1)),
        "2p_base": audit_counterfactuals_on_slice(hdr, params, d4_val, (np4 == 2) & (rs4 == 0)),
        "3p_marine": audit_counterfactuals_on_slice(hdr, params, d4_val, (np4 == 3) & (rs4 == 1)),
        "4p_marine": audit_counterfactuals_on_slice(hdr, params, d4_val, (np4 == 4) & (rs4 == 1)),
    }
    return {
        "name": name,
        "d4_by_mode": by_mode,
        "d1_180b_2p_val": d1_bench,
        "counterfactuals_4modes": cf_modes,
    }
