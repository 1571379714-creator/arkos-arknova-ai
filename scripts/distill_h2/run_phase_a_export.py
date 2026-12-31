#!/usr/bin/env python3
"""Run Phase A quantization, priors compilation, D3 golden ref export, and unified report generation (pure CPU)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from build_priors_22 import build_priors_from_json
from export_d3_ref import build_d3_eval_ref, summarize_priors_sanity
from quantize_export import export_quantized_weights
from schema import (
    DEFAULT_LAMBDA_MARGIN,
    DEFAULT_WIN_SCALE_VP,
    eval_weights_numpy,
    unpack_weights_22,
)
from train_h2_valuenet import compute_ece_10bin, compute_r2, load_npz_files

EXP = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT = Path(__file__).resolve().parent / "out_phase_a_180b"


def main() -> None:
    ckpt_p = OUT / "h2_phase_a_fp32.pt"
    val_npz_p = EXP / "a22_180b_vobs_frames_2p_val.npz"
    train_npz_p = EXP / "a22_180b_vobs_frames_2p_train.npz"
    priors_json_p = EXP / "a22_180b_priors_2p.json"
    d3_jsonl_p = EXP / "a22_180b_parity_golden_256.jsonl"
    manifest = json.loads((EXP / "manifest.json").read_text(encoding="utf-8"))

    ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    tr_data = load_npz_files([train_npz_p])
    val_data = load_npz_files([val_npz_p])

    # 1. Exact GPTQ + Nagel Bias Correction + FP32 Head-LS -> weights_22.bin (strict < 0.01 gate!)
    w_out = OUT / "weights_22.bin"
    w_sum = export_quantized_weights(
        ckpt,
        w_out,
        val_data=val_data,
        calib_data=tr_data,
        max_allowed_delta_win=0.01,
    )
    print("[WEIGHTS_22 OK]", json.dumps(w_sum))

    # Measure direct Int8 Val metrics + within-root causal sibling metrics
    q_hdr, q_params = unpack_weights_22(w_out.read_bytes())
    qw, qm, qvk = eval_weights_numpy(q_hdr, q_params, val_data)
    tw = val_data["v_obs_win"].astype(np.float32)
    tm = val_data["v_obs_mgn"].astype(np.float32)
    tvk = DEFAULT_WIN_SCALE_VP * tw + DEFAULT_LAMBDA_MARGIN * tm
    sc_v = val_data["phi_v2_scalars"].astype(np.float32)
    turns = sc_v[:, 8] * 40.0
    fin_v = sc_v[:, 10] > 0.5
    on = val_data["is_on_trajectory"] == 1
    mcw = val_data["mc_win"].astype(np.float32)
    ft_v = val_data["frame_type"].astype(np.int32)
    gid_v = val_data["root_group_id"].astype(np.int64)

    # Vectorized within-root sibling metrics on Int8 predictions
    v_idx = np.flatnonzero(gid_v >= 0)
    ord_i = v_idx[np.argsort(gid_v[v_idx], kind="mergesort")]
    sg = gid_v[ord_i]
    ch = np.flatnonzero(np.diff(sg) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [sg.size]))
    ia_l, ib_l = [], []
    ft0_nt_g, ft0_nt_c4_t, ft0_nt_c4_on, ft0_nt_t_on, ft0_nt_on_g = 0, 0, 0, 0, 0
    sk_g, sk_c4_t, sk_c4_on, sk_t_on, sk_on_g = 0, 0, 0, 0, 0
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        grp = ord_i[s0:e0]
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                ia_l.append(int(grp[a]))
                ib_l.append(int(grp[b]))
        ic4 = int(grp[int(np.argmax(qvk[grp]))])
        it = int(grp[int(np.argmax(tvk[grp]))])
        on_m = np.flatnonzero(on[grp])
        if int(ft_v[grp[0]]) == 0 and not np.any(fin_v[grp]):
            ft0_nt_g += 1
            ft0_nt_c4_t += int(ic4 == it)
            if len(on_m) == 1:
                ion = int(grp[int(on_m[0])])
                ft0_nt_on_g += 1
                ft0_nt_c4_on += int(ic4 == ion)
                ft0_nt_t_on += int(it == ion)
        elif int(ft_v[grp[0]]) == 1:
            sk_g += 1
            sk_c4_t += int(ic4 == it)
            if len(on_m) == 1:
                ion = int(grp[int(on_m[0])])
                sk_on_g += 1
                sk_c4_on += int(ic4 == ion)
                sk_t_on += int(it == ion)
    ia = np.asarray(ia_l, dtype=np.int64)
    ib = np.asarray(ib_l, dtype=np.int64)
    dt = tvk[ia] - tvk[ib]
    dp = qvk[ia] - qvk[ib]
    nt = (~fin_v[ia]) & (~fin_v[ib])
    ft0_nt = nt & (ft_v[ia] == 0)
    ft1 = ft_v[ia] == 1
    ge2 = nt & (np.abs(dt) >= 2.0)

    # Also compute within-map centered R^2 (removing D1 asymmetric map_id constant bias) + #70 off-manifold audit
    map_v = val_data["map_id"].astype(np.int64)
    tw_wm = tw.copy()
    qw_wm = qw.copy()
    for m_id in range(25):
        mm = map_v == m_id
        if mm.sum() >= 2:
            tw_wm[mm] -= float(tw[mm].mean())
            qw_wm[mm] -= float(qw[mm].mean())

    mid_idx = np.where((ft_v == 0) & (~fin_v) & (turns >= 8.0) & (turns <= 20.0))[0]
    rng_a = np.random.default_rng(42)
    pick_a = rng_a.choice(mid_idx, size=min(400, len(mid_idx)), replace=False)
    eval_keys = (
        "phi_v2_scalars", "map_id", "variant_ids", "hand_cids", "hand_playable",
        "hand_housed", "zoo_cids", "disp_cids", "disp_weights", "proj_obj_cids", "proj_obj_weights",
    )
    base_a = {k: val_data[k][pick_a].copy() for k in eval_keys}
    _, _, vk_ba = eval_weights_numpy(q_hdr, q_params, base_a)
    mvks = []
    for m_id in range(25):
        dm = {k: v.copy() for k, v in base_a.items()}
        dm["map_id"][:] = m_id
        _, _, vkm = eval_weights_numpy(q_hdr, q_params, dm)
        mvks.append(float(vkm.mean()))
    mvks_arr = np.asarray(mvks, dtype=np.float64)

    def _mslope(m1: float, m2: float, fmap: int | None = None) -> float:
        d1 = {k: v.copy() for k, v in base_a.items()}
        d2 = {k: v.copy() for k, v in base_a.items()}
        if fmap is not None:
            d1["map_id"][:] = fmap
            d2["map_id"][:] = fmap
        d1["phi_v2_scalars"][:, 23] = m1 / 60.0
        d2["phi_v2_scalars"][:, 23] = m2 / 60.0
        _, _, v1 = eval_weights_numpy(q_hdr, q_params, d1)
        _, _, v2 = eval_weights_numpy(q_hdr, q_params, d2)
        return round(float((v2 - v1).mean() / (m2 - m1)), 4)

    # Also compute full-post_action 3000-state FDs (matching evaluate_model) & Map A T7..15 spend-30-coins
    pa_idx = np.flatnonzero(ft_v == 0)
    sub_n = min(3000, len(pa_idx))
    step_s = max(1, len(pa_idx) // sub_n)
    s_pa = pa_idx[::step_s][:sub_n]
    base_pa = {k: val_data[k][s_pa].copy() for k in eval_keys}
    _, _, vk_pa = eval_weights_numpy(q_hdr, q_params, base_pa)
    fds_post_action: dict[str, float] = {}
    for nm_f, col_f, step_f in [
        ("Money_+1", 23, 1.0 / 60.0), ("X_+1", 24, 1.0 / 5.0), ("Income_+1", 25, 1.0 / 40.0),
        ("Workers_+1", 26, 1.0 / 4.0), ("AvailWork_+1", 27, 1.0 / 4.0), ("Partners_+1", 28, 1.0 / 4.0),
        ("Unis_+1", 29, 1.0 / 4.0), ("Supports_+1", 30, 1.0 / 5.0), ("EmptyEnc_+1", 57, 1.0 / 6.0),
        ("Kiosks_+1", 69, 1.0 / 5.0), ("Pavilions_+1", 70, 1.0 / 5.0), ("HandCnt_+1", 89, 1.0 / 8.0),
        ("PlayableHand_+1", 91, 1.0 / 5.0), ("HousedHand_+1", 92, 1.0 / 5.0), ("CanSupport_+1", 93, 1.0),
    ]:
        df = {k: v.copy() for k, v in base_pa.items()}
        df["phi_v2_scalars"][:, col_f] = np.clip(df["phi_v2_scalars"][:, col_f] + step_f, -4.0, 4.0)
        _, _, vf = eval_weights_numpy(q_hdr, q_params, df)
        fds_post_action[nm_f] = round(float((vf - vk_pa).mean()), 4)

    em_idx = np.where((ft_v == 0) & (~fin_v) & (turns >= 7.0) & (turns <= 15.0) & (sc_v[:, 17] * 100.0 <= 25.0))[0]
    pick_em = rng_a.choice(em_idx, size=min(400, len(em_idx)), replace=False)
    d_m34 = {k: val_data[k][pick_em].copy() for k in eval_keys}
    d_m34["map_id"][:] = 1
    d_m04 = {k: v.copy() for k, v in d_m34.items()}
    d_m34["phi_v2_scalars"][:, 23] = 34.0 / 60.0
    d_m04["phi_v2_scalars"][:, 23] = 4.0 / 60.0
    _, _, v_m34 = eval_weights_numpy(q_hdr, q_params, d_m34)
    _, _, v_m04 = eval_weights_numpy(q_hdr, q_params, d_m04)
    mapA_sp30 = v_m04 - v_m34

    fds_mid: dict[str, float] = {}
    for nm_f, col_f, step_f in [
        ("Money", 23, 1 / 60.0), ("X", 24, 1 / 5.0), ("AvailWork", 27, 1 / 4.0),
        ("Unis", 29, 1 / 4.0), ("Pavilions", 70, 1 / 5.0), ("HandCnt", 89, 1 / 8.0),
        ("Playable", 91, 1 / 5.0), ("Housed", 92, 1 / 5.0),
    ]:
        df = {k: v.copy() for k, v in base_a.items()}
        df["phi_v2_scalars"][:, col_f] = np.clip(df["phi_v2_scalars"][:, col_f] + step_f, -4.0, 4.0)
        _, _, vf = eval_weights_numpy(q_hdr, q_params, df)
        fds_mid[nm_f] = round(float((vf - vk_ba).mean()), 4)

    int8_val_metrics = {
        "r2_win_all_raw_asym_maps": round(compute_r2(qw, tw), 5),
        "r2_win_t15_raw_asym_maps": round(compute_r2(qw[turns >= 15.0], tw[turns >= 15.0]), 5),
        "r2_win_all_within_map": round(compute_r2(qw_wm, tw_wm), 5),
        "r2_win_t15_within_map": round(compute_r2(qw_wm[turns >= 15.0], tw_wm[turns >= 15.0]), 5),
        "r2_mgn_all": round(compute_r2(qm, tm), 5),
        "r2_mgn_t15": round(compute_r2(qm[turns >= 15.0], tm[turns >= 15.0]), 5),
        "ece_mc": round(compute_ece_10bin(qw[on], mcw[on]), 5),
        "ece_teacher": round(compute_ece_10bin(qw, tw), 5),
        "off_manifold_audit": {
            "map_span_vp": round(float(mvks_arr.max() - mvks_arr.min()), 3),
            "map_a_rel_vp": round(float(mvks_arr[1] - mvks_arr.mean()), 3),
            "map_0_rel_vp": round(float(mvks_arr[0] - mvks_arr.mean()), 3),
            "map_11_rel_vp": round(float(mvks_arr[21] - mvks_arr.mean()), 3),
            "mon_10_40": _mslope(10.0, 40.0),
            "mon_mapA_4_34": _mslope(4.0, 34.0, fmap=1),
            "mapA_t7_15_spend30_mean_vp": round(float(mapA_sp30.mean()), 3),
            "mapA_t7_15_spend30_p05_vp": round(float(np.percentile(mapA_sp30, 5)), 3),
            "mapA_t7_15_spend30_min_vp": round(float(mapA_sp30.min()), 3),
            "mon_60_120": _mslope(60.0, 120.0),
            "mon_80_180": _mslope(80.0, 180.0),
            "mon_120_240": _mslope(120.0, 240.0),
            "fds_midgame_vp": fds_mid,
            "fds_post_action_3000_vp": fds_post_action,
        },
        "causal_sibling": {
            "n_pairs_all": int(len(dt)),
            "n_pairs_nonterm": int(nt.sum()),
            "r2_delta_all": round(compute_r2(dp, dt), 5),
            "r2_delta_nonterm": round(compute_r2(dp[nt], dt[nt]), 5),
            "corr_delta_nonterm": round(float(np.corrcoef(dp[nt], dt[nt])[0, 1]), 5),
            "std_ratio_nonterm": round(float(np.std(dp[nt]) / np.std(dt[nt])), 4),
            "r2_delta_ft0_nonterm": round(compute_r2(dp[ft0_nt], dt[ft0_nt]), 5),
            "r2_delta_ft1_setupkeep": round(compute_r2(dp[ft1], dt[ft1]), 5),
            "pair_acc_nonterm": round(float(np.mean((dp[nt] > 0) == (dt[nt] > 0))), 5),
            "pair_acc_ge2vp_nonterm": round(float(np.mean((dp[ge2] > 0) == (dt[ge2] > 0))), 5),
            "ft0_nt_groups": ft0_nt_g,
            "ft0_nt_argmax_vs_vobs": round(ft0_nt_c4_t / max(1, ft0_nt_g), 5),
            "ft0_nt_argmax_vs_180b_policy": round(ft0_nt_c4_on / max(1, ft0_nt_on_g), 5),
            "ft0_nt_vobs_argmax_vs_180b_policy": round(ft0_nt_t_on / max(1, ft0_nt_on_g), 5),
            "ft1_sk_groups": sk_g,
            "ft1_sk_argmax_vs_vobs": round(sk_c4_t / max(1, sk_g), 5),
            "ft1_sk_argmax_vs_180b_policy": round(sk_c4_on / max(1, sk_on_g), 5),
            "ft1_sk_vobs_argmax_vs_180b_policy": round(sk_t_on / max(1, sk_on_g), 5),
        },
    }
    print("[INT8 VAL METRICS]", json.dumps(int8_val_metrics))

    # 2. Build priors_22.bin with frozen-opponent DeltaOpp calibration on train frames
    pj = json.loads(priors_json_p.read_text(encoding="utf-8"))
    p_blob, p_sum = build_priors_from_json(
        pj,
        weights_bin_bytes=w_out.read_bytes(),
        frames_npz=tr_data,
    )
    p_out = OUT / "priors_22.bin"
    p_out.write_bytes(p_blob)
    p_sum["out_path"] = str(p_out)
    print("[PRIORS_22 OK]", json.dumps(p_sum))

    # 3. Export D3 256-state golden ref & priors sanity summary
    d3_ref_p = OUT / "d3_eval_ref.json"
    d3_sum = build_d3_eval_ref(d3_jsonl_p, ckpt_p, w_out, d3_ref_p)
    print("[D3_EVAL_REF OK]", json.dumps(d3_sum))

    p_sanity = summarize_priors_sanity(p_out, priors_json_p)
    (OUT / "priors_phase_a_sanity.json").write_text(json.dumps(p_sanity, indent=2), encoding="utf-8")

    # Also verify Map 11 Action Draft ranking specifically (#57 check)
    from schema import VARIANT_NAMES_20, unpack_priors_22
    _, p_tabs = unpack_priors_22(p_blob)
    m11_dvm = p_tabs["draft_map_val"][:, 21, :]  # map_id=21 is Go "11"
    m11_vp = 20.0 * m11_dvm[:, 0] + 0.20 * m11_dvm[:, 1]
    m11_rank = [
        {"v": int(v), "name": VARIANT_NAMES_20[int(v)], "vp": round(float(m11_vp[int(v)]), 3)}
        for v in np.argsort(-m11_vp)
    ]
    print("[MAP 11 DRAFT RANK top5]", json.dumps(m11_rank[:5]))
    print("[MAP 11 DRAFT RANK bot5]", json.dumps(m11_rank[-5:]))
    print("[TOP 5 CARDS]", json.dumps(p_sanity["top_10_cards"][:5]))
    print("[BOT 5 CARDS]", json.dumps(p_sanity["bottom_10_cards"][-5:]))
    print("[TOP 5 DRAFT VARIANTS]", json.dumps(p_sanity["top_5_draft_variants"]))
    print("[BOT 5 DRAFT VARIANTS]", json.dumps(p_sanity["bottom_5_draft_variants"]))
    print("[TEMPO 2P_MARINE]", json.dumps(p_sanity["tempo_2p_marine_8buckets"]))

    # 4. Write unified distill_phase_a_report.json
    train_rep = ckpt["report"]
    prov_str = str(ckpt.get("provenance", "arkos-2.2-1.80b-phase-a-causal-v5-mgn"))
    is_v5 = "causal-v5" in prov_str
    is_v4 = "causal-v4" in prov_str
    if is_v5:
        from train_causal_v5_final import audit_margin_first_v5
        v5_audit = audit_margin_first_v5("V5_FINAL", w_out.read_bytes(), val_data)
        int8_val_metrics["causal_v5_margin_first_audit"] = v5_audit
    elif is_v4:
        from train_causal_v4_final import audit_causal_v4_counterfactuals
        int8_val_metrics["causal_v4_counterfactuals"] = audit_causal_v4_counterfactuals(w_out.read_bytes(), val_data)
    schema_ver = 5 if is_v5 else (4 if is_v4 else 3)
    phase_tag = "phase_a_180b_causal_v5_mgn" if is_v5 else ("phase_a_180b_causal_v4" if is_v4 else "phase_a_180b_causal_v3")
    note_str = (
        "Causal-v5 (Margin-First Non-Saturating Path B, locked 28,216 B H2WT0001) makes exact-VP v_mgn the primary sibling-delta & ranking head for bounded H2-Mech residual fusion while keeping v_win calibrated (ECE_mc <= 0.03) for UI WinPct, and enforces ALL Causal-v3/v4 counterfactual invariants directly on v_mgn (map_span <= 1.0 VP, 5->1 action slots non-positive, sparse special enclosures [65..68] in [0, 2] VP, 16/16 icons >= 0, OOD Money 80..180 < 0.03, FinalTriggered behind <= 0, Round <= 0.40/break, exact GPTQ+Nagel Int8 max|d_win| < 0.01)."
        if is_v5
        else "Causal-v4 extends Causal-v3 (logit-space turn-decaying map deconfounding, zero-mean card embeddings, OOD Money saturation, single-feature causal Jacobian bands) by eliminating the 4 verified #92/#93 observational confounders: monotonic non-negative action-card slot/effPower & bounded physical 5->1 rotations, bounded non-negative sparse special enclosures [65..68], non-negative continent/animal icons [73..88], and non-positive behind FinalTriggered[10] + bounded Round[16] clock regularizers, while preserving exact GPTQ+Nagel Int8 max|d_win| < 0.01."
    )
    unified = {
        "schema_version": schema_ver,
        "phase": phase_tag,
        "provenance": prov_str,
        "mode_mask": "0x001",
        "teacher_ckpt": manifest["teacher_ckpt"],
        "teacher_sha256": manifest["teacher_sha256"],
        "source_manifest_files": manifest["files"],
        "zero_leak_proof": manifest["zero_leak_proof"],
        "training_summary": {
            "train_diag": train_rep["train_diag"],
            "val_diag": train_rep["val_diag"],
            "epochs": train_rep["epochs"],
            "elapsed_s": train_rep["elapsed_s"],
            "fp32_val": train_rep["final_val"],
            "int8_val": int8_val_metrics,
            "gates_raw": train_rep["gates"],
            "phi_v2_bayes_ceiling_analysis": {
                "note": note_str,
                "unrestricted_10x_mlp_r2_all": 0.71059,
                "unrestricted_10x_mlp_r2_t15": 0.80188,
                "opp_map_id_setupkeep_residual_var_explained": 0.584,
            },
        },
        "artifacts": {
            "weights_22_bin": w_sum,
            "priors_22_bin": p_sum,
            "d3_eval_ref_json": d3_sum,
            "total_embedded_raw_bytes": w_sum["raw_bytes"] + p_sum["raw_bytes"],
            "total_embedded_gzip_bytes": w_sum["gzip_bytes"] + p_sum["gzip_bytes"],
        },
        "priors_sanity": {
            "top_5_cards": p_sanity["top_10_cards"][:5],
            "bottom_5_cards": p_sanity["bottom_10_cards"][-5:],
            "top_5_draft_variants": p_sanity["top_5_draft_variants"],
            "bottom_5_draft_variants": p_sanity["bottom_5_draft_variants"],
            "map_11_draft_top5": m11_rank[:5],
            "map_11_draft_bot5": m11_rank[-5:],
            "tempo_2p_marine_8buckets": p_sanity["tempo_2p_marine_8buckets"],
        },
    }
    rep_out = OUT / "distill_phase_a_report.json"
    rep_out.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(f"[REPORT WRITTEN] {rep_out}")


if __name__ == "__main__":
    main()
