#!/usr/bin/env python3
"""X-ray of C4 (7c470b1e) explaining #70 findings:
1. D1_train & D1_val map_id frequency + mean teacher VK per map.
2. C4 map_id sweep on fixed midgame states (verify 27.2 VP span & Map A Money slope!).
3. C4 Money diminishing-returns curve from Money=0..240 (and specifically on Map A vs Map 11).
4. E_hand_disp / E_zoo_proj mean gauge offset vs s[89] HandCnt slope.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np

from schema import DEFAULT_LAMBDA_MARGIN, DEFAULT_WIN_SCALE_VP, MAP_GO_NAMES_25, eval_weights_numpy, unpack_weights_22
from train_h2_valuenet import load_npz_files

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"


def main() -> None:
    tr = load_npz_files([EXP / "a22_180b_vobs_frames_2p_train.npz"])
    val = load_npz_files([EXP / "a22_180b_vobs_frames_2p_val.npz"])
    hdr, params = unpack_weights_22((OUT / "weights_22.bin").read_bytes())

    # 1. Map distribution & teacher VK in D1_train
    tr_tvk = DEFAULT_WIN_SCALE_VP * tr["v_obs_win"].astype(np.float32) + DEFAULT_LAMBDA_MARGIN * tr["v_obs_mgn"].astype(np.float32)
    tr_mid = tr["map_id"]
    print("=== 1. D1_TRAIN MAP_ID DISTRIBUTION & MEAN TEACHER VK & C4 MAP SWEEP ===")
    # Pick 500 clean midgame val states for map sweep
    s = val["phi_v2_scalars"].astype(np.float32)
    mid_idx = np.where((val["frame_type"] == 0) & (s[:, 10] < 0.5) & (s[:, 8] * 40 >= 8) & (s[:, 8] * 40 <= 20))[0]
    rng = np.random.default_rng(42)
    pick = rng.choice(mid_idx, size=400, replace=False)
    keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base = {k: val[k][pick].copy() for k in keys}
    map_vks = []
    map_mon_slopes = []
    for m in range(25):
        d = {k: v.copy() for k, v in base.items()}
        d["map_id"][:] = m
        _, _, vk0 = eval_weights_numpy(hdr, params, d)
        d2 = {k: v.copy() for k, v in d.items()}
        d2["phi_v2_scalars"][:, 23] = np.clip(d2["phi_v2_scalars"][:, 23] + 10.0 / 60.0, -4.0, 4.0)
        _, _, vk1 = eval_weights_numpy(hdr, params, d2)
        map_vks.append(float(vk0.mean()))
        map_mon_slopes.append(float((vk1 - vk0).mean() / 10.0))
    map_vks = np.asarray(map_vks)
    mean_mvk = float(map_vks.mean())
    e_map_norms = np.linalg.norm(params["e_map"], axis=1)
    for m in range(25):
        cnt = int((tr_mid == m).sum())
        mtvk = float(tr_tvk[tr_mid == m].mean()) if cnt > 0 else float("nan")
        print(
            f"  id={m:2d} ({MAP_GO_NAMES_25[m]:3s}): train_n={cnt:6d} | mean_tvk={mtvk:+6.2f} | "
            f"C4_sweep_rel={map_vks[m]-mean_mvk:+6.2f} VP | ||e_map||={e_map_norms[m]:.3f} | dVK/dMon(+10)={map_mon_slopes[m]:+.3f}"
        )
    print(f"  => Map sweep span: {map_vks.max() - map_vks.min():.2f} VP (min={map_vks.min()-mean_mvk:+.2f}, max={map_vks.max()-mean_mvk:+.2f})")

    # 2. Money curve across Money = 0, 10, 20, 30, 45, 60, 90, 120, 180, 240
    print("\n=== 2. C4 MONEY MARGINAL CURVE (mean across 400 midgame states, original maps & forced Map A) ===")
    m_levels = [0, 10, 20, 30, 45, 60, 90, 120, 180, 240]
    for label, force_map in [("Original Maps", None), ("Forced Map A (id=1)", 1), ("Forced Map 11 (id=21)", 21)]:
        vals = []
        for mv in m_levels:
            d = {k: v.copy() for k, v in base.items()}
            if force_map is not None:
                d["map_id"][:] = force_map
            d["phi_v2_scalars"][:, 23] = mv / 60.0
            _, _, vk = eval_weights_numpy(hdr, params, d)
            vals.append(float(vk.mean()))
        slopes = [(vals[i+1] - vals[i]) / (m_levels[i+1] - m_levels[i]) for i in range(len(m_levels) - 1)]
        s_str = " | ".join(f"{m_levels[i]}->{m_levels[i+1]}:{slopes[i]:+.3f}" for i in range(len(slopes)))
        print(f"  {label:22s}: {s_str}")

    # 3. Check E_hand_disp and E_zoo_proj mean norms
    eh = params["e_hand_disp"][1:]
    ez = params["e_zoo_proj"][1:]
    print(f"\n=== 3. CARD EMBEDDING MEAN GAUGE ===")
    print(f"  E_hand_disp[1:]: ||mean||={np.linalg.norm(eh.mean(0)):.4f}, mean(||row||)={np.linalg.norm(eh, axis=1).mean():.4f}")
    print(f"  E_zoo_proj[1:] : ||mean||={np.linalg.norm(ez.mean(0)):.4f}, mean(||row||)={np.linalg.norm(ez, axis=1).mean():.4f}")
    # Measure VK shift of adding 1 average hand card (E_hand_disp mean) vs +1 HandCnt scalar!
    d_avgcard = {k: v.copy() for k, v in base.items()}
    # Check FD of s[89] alone vs adding cid=278/average card
    d_hc = {k: v.copy() for k, v in base.items()}
    d_hc["phi_v2_scalars"][:, 89] += 1.0 / 8.0
    _, _, vk_b = eval_weights_numpy(hdr, params, base)
    _, _, vk_hc = eval_weights_numpy(hdr, params, d_hc)
    print(f"  FD s[89] (+1 HandCnt only): {(vk_hc - vk_b).mean():+.4f} VP")

    # Test adding 1 median hand card (without changing s[89])
    med_cid = int(np.median(val["hand_cids"][(val["hand_cids"] > 0) & (val["hand_cids"] != 65535)]))
    d_cid = {k: v.copy() for k, v in base.items()}
    for i in range(len(pick)):
        emp = np.where(d_cid["hand_cids"][i] == 65535)[0]
        if len(emp) > 0:
            d_cid["hand_cids"][i, emp[0]] = med_cid
    _, _, vk_cid = eval_weights_numpy(hdr, params, d_cid)
    print(f"  FD +1 HandCID (cid={med_cid} only, s[89] fixed): {(vk_cid - vk_b).mean():+.4f} VP")

    # Also check Money/X/HandCnt/Unis/AvailWork/Playable/Housed FD on base
    print("\n=== 4. C4 SINGLE-SCALAR FD (400 midgame states) ===")
    for nm, col, step in [
        ("Appeal_+1", 17, 1/100), ("CP_+1", 18, 1/40), ("VP_me_+1", 19, 1/50), ("VP_diff_+1", 95, 1/50),
        ("Rep_+1", 21, 1/15), ("Money_+1", 23, 1/60), ("X_+1", 24, 1/5), ("Income_+1", 25, 1/40),
        ("AvailWork_+1", 27, 1/4), ("Partners_+1", 28, 1/4), ("Unis_+1", 29, 1/4),
        ("Supports_+1", 30, 1/5), ("Kiosks_+1", 69, 1/5), ("Pavilions_+1", 70, 1/5),
        ("HandCnt_+1", 89, 1/8), ("Playable_+1", 91, 1/5), ("Housed_+1", 92, 1/5),
    ]:
        d = {k: v.copy() for k, v in base.items()}
        d["phi_v2_scalars"][:, col] = np.clip(d["phi_v2_scalars"][:, col] + step, -4.0, 4.0)
        _, _, v1 = eval_weights_numpy(hdr, params, d)
        print(f"  {nm:15s}: {(v1 - vk_b).mean():+.4f} VP")


if __name__ == "__main__":
    main()
