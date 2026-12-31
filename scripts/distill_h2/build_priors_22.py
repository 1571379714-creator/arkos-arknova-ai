#!/usr/bin/env python3
"""Build Arkos 2.2 empirical priors binary `priors_22.bin` (`12,188 B`, magic `H2PR0001`) from D2/D5 JSON.

Locked to A22_EXPORT_SPEC_FOR_H2.md Appendix A.2 & `pkg/heuristicv2/priors.go`:
  - Hierarchical Laplace / Empirical-Bayes shrinkage on:
      T1_cards[300][12] + T1_base_reprints[18][8]
      T2_draft_20x25[20][25][2] + symmetric T2_pair_20x20[20][20] + T2_mp_delta[20][2]
      T3_maps_25[25][24]
      T4_tempo_curves[6][8][6] (`[2P_Mar, 2P_Base, 3P_Mar, 3P_Base, 4P_Mar, 4P_Base]` × 8 turn buckets)
  - Exact zero-`synth_turn` Layer-2 zero-sum drift calibration (`DeltaOppVP`):
      when `--weights-bin` and `--frames-npz` are provided, pairs consecutive on-trajectory
      `frame_type == 0` states `(s_1^(t), s_1^(t+1))` of the same `(deal_seed, viewer_seat)`,
      synthesizes `Phi_frozen_opp` (me at t+1, opponents frozen at t with recomputed relative diffs),
      and measures exact `mean(V_kernel(Phi_frozen_opp) - V_kernel(s_1^(t)))` per `(mode_idx 0..5, turn_bucket 0..7)`!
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

from schema import (
    BASE_REPRINT_IDS_18,
    FRAME_POST_ACTION,
    MODE_MASK_ALL_PHASE_B,
    MODE_MASK_BOOTSTRAP,
    MODE_MASK_PHASE_A,
    NUM_ACTIONS,
    NUM_ACTION_VARIANTS,
    NUM_BASE_REPRINTS,
    NUM_CARD_SLOTS,
    NUM_MAPS,
    NUM_TEMPO_BUCKETS,
    NUM_TEMPO_MODES,
    PRIORS_BINARY_SIZE,
    assert_clean_seeds,
    eval_weights_numpy,
    pack_priors_22,
    tempo_mode_index,
    turn_bucket_for,
    unpack_priors_22,
    unpack_weights_22,
)
from train_h2_valuenet import load_npz_files


def _shrink_rate(k: float, n: float, prior_p: float, n0: float = 20.0) -> float:
    return float((k + n0 * prior_p) / max(1e-9, n + n0))


def _shrink_delta(
    sum_pos: float, n_pos: float, sum_neg: float, n_neg: float, n0: float = 50.0, prior: float = 0.0
) -> float:
    if n_pos <= 0.0 or n_neg <= 0.0:
        return float(prior)
    raw = (sum_pos / n_pos) - (sum_neg / n_neg)
    n_eff = (n_pos * n_neg) / max(1e-9, n_pos + n_neg)
    return float((n_eff * raw + n0 * prior) / (n_eff + n0))


def _extract_card_row_12(
    entry: dict[str, Any],
    *,
    base_entry: dict[str, Any] | None = None,
    mp_entry: dict[str, Any] | None = None,
) -> np.ndarray:
    """Convert raw D2/D5 T1 counts into 12-col human-unit CardPrior row matching priors.go:43-56:
    [keep_rate, keep_vobs_delta, play_early, play_mid, play_late, win_delta, mgn_delta_vp,
     mean_play_turn, snap_rate, base_win_delta, mp_win_delta, mp_mgn_delta_vp].
    """
    n_dealt = float(entry.get("dealt_setup", 0))
    n_kept = float(entry.get("kept_setup", 0))
    keep_rate = _shrink_rate(n_kept, n_dealt, 0.50, n0=25.0)
    # Use Empirical-Bayes shrunk mean(V_obs | kept) toward 0.0 rather than kept-minus-discarded,
    # eliminating the selection collider inversion on 98-100%-kept S-tier cards (#57).
    keep_vobs_d = float(entry.get("keep_vobs_sum_kept", 0.0)) / (n_kept + 40.0)

    play_e = _shrink_rate(float(entry.get("played_early", 0)), float(entry.get("seen_early", 0)), 0.30, n0=20.0)
    play_m = _shrink_rate(float(entry.get("played_mid", 0)), float(entry.get("seen_mid", 0)), 0.35, n0=20.0)
    play_l = _shrink_rate(float(entry.get("played_late", 0)), float(entry.get("seen_late", 0)), 0.25, n0=20.0)

    n_pl = float(entry.get("played_total", 0))
    n_un = float(entry.get("seen_not_played", 0))
    win_d = _shrink_delta(
        float(entry.get("win_sum_played", 0.0)), n_pl,
        float(entry.get("win_sum_unplayed", 0.0)), n_un,
        n0=50.0,
    )
    mgn_d = _shrink_delta(
        float(entry.get("mgn_sum_played", 0.0)), n_pl,
        float(entry.get("mgn_sum_unplayed", 0.0)), n_un,
        n0=50.0,
    )
    mean_turn = float((float(entry.get("play_turn_sum", 0.0)) + 15.0 * 18.0) / (n_pl + 15.0))
    snap_rate = _shrink_rate(
        float(entry.get("snapped_display", 0)),
        float(entry.get("seen_display", 0)),
        0.12,
        n0=30.0,
    )

    base_win_d = win_d
    if base_entry is not None:
        base_win_d = _shrink_delta(
            float(base_entry.get("win_sum_played", 0.0)), float(base_entry.get("played_total", 0)),
            float(base_entry.get("win_sum_unplayed", 0.0)), float(base_entry.get("seen_not_played", 0)),
            n0=60.0, prior=win_d,
        )

    mp_win_d = 0.0
    mp_mgn_d = 0.0
    if mp_entry is not None:
        mp_win = _shrink_delta(
            float(mp_entry.get("win_sum_played", 0.0)), float(mp_entry.get("played_total", 0)),
            float(mp_entry.get("win_sum_unplayed", 0.0)), float(mp_entry.get("seen_not_played", 0)),
            n0=60.0, prior=win_d,
        )
        mp_mgn = _shrink_delta(
            float(mp_entry.get("mgn_sum_played", 0.0)), float(mp_entry.get("played_total", 0)),
            float(mp_entry.get("mgn_sum_unplayed", 0.0)), float(mp_entry.get("seen_not_played", 0)),
            n0=60.0, prior=mgn_d,
        )
        mp_win_d = mp_win - win_d
        mp_mgn_d = mp_mgn - mgn_d

    return np.array(
        [
            keep_rate, keep_vobs_d, play_e, play_m, play_l,
            win_d, mgn_d, mean_turn, snap_rate,
            base_win_d, mp_win_d, mp_mgn_d,
        ],
        dtype=np.float64,
    )


def _calibrate_frozen_opp_delta_opp(
    weights_raw: bytes,
    frames: dict[str, np.ndarray],
) -> dict[tuple[int, int], float]:
    """Zero-`synth_turn` Layer-2 drift calibration over consecutive same-game `frame_type==0` turns.

    Pairs `(s_1^(t), s_1^(t+1))` of the same `(deal_seed, viewer_seat)`, builds `Phi_frozen_opp`
    (me at t+1, opp/clock frozen at t, recomputed relative diffs), and averages
    `V_kernel(Phi_frozen_opp) - V_kernel(s_1^(t))` per `(mode_idx 0..5, turn_bucket 0..7)`.
    """
    hdr, params = unpack_weights_22(weights_raw)
    if hdr["mode_mask"] == 0 or "viewer_seat" not in frames:
        return {}

    ft = np.asarray(frames["frame_type"], dtype=np.uint8)
    on = np.asarray(frames["is_on_trajectory"], dtype=np.uint8)
    idxs = np.flatnonzero((ft == FRAME_POST_ACTION) & (on == 1))
    if len(idxs) < 4:
        return {}

    seeds = np.asarray(frames["deal_seed"][idxs], dtype=np.int64)
    seats = np.asarray(frames["viewer_seat"][idxs], dtype=np.int64)
    turns = np.rint(np.asarray(frames["phi_v2_scalars"][idxs, 8], dtype=np.float64) * 40.0).astype(np.int64)

    order = np.lexsort((turns, seats, seeds))
    s_idx = idxs[order]
    s_seed = seeds[order]
    s_seat = seats[order]
    s_turn = turns[order]

    same = (s_seed[1:] == s_seed[:-1]) & (s_seat[1:] == s_seat[:-1]) & (s_turn[1:] == s_turn[:-1] + 1)
    pair_pos = np.flatnonzero(same)
    if len(pair_pos) == 0:
        return {}

    i0 = s_idx[pair_pos]
    i1 = s_idx[pair_pos + 1]

    b0 = {
        k: frames[k][i0]
        for k in (
            "phi_v2_scalars", "map_id", "variant_ids",
            "hand_cids", "zoo_cids", "disp_cids", "disp_weights",
            "proj_obj_cids", "proj_obj_weights",
        )
    }
    sc_f = np.asarray(frames["phi_v2_scalars"][i0], dtype=np.float32).copy()
    sc_1 = np.asarray(frames["phi_v2_scalars"][i1], dtype=np.float32)

    # Replace me's turn counter & me's Groups B/C/D/E [17..95) with i1
    sc_f[:, 8] = sc_1[:, 8]
    sc_f[:, 17:95] = sc_1[:, 17:95]
    # Recompute relative diffs against frozen opp_pri ([95..98))
    me_vp = sc_f[:, 19] * 50.0
    pri_vp = sc_f[:, 98] * 50.0
    sc_f[:, 95] = np.clip((me_vp - pri_vp) / 50.0, -4.0, 4.0)
    sc_f[:, 96] = np.clip((sc_f[:, 17] * 100.0 - sc_f[:, 99] * 100.0) / 50.0, -4.0, 4.0)
    sc_f[:, 97] = np.clip((sc_f[:, 18] * 40.0 - sc_f[:, 100] * 40.0) / 20.0, -4.0, 4.0)
    is_mp = sc_f[:, 112] > 0.5
    if np.any(is_mp):
        dvp_me = sc_1[is_mp, 19] - frames["phi_v2_scalars"][i0[is_mp], 19].astype(np.float32)
        sc_f[is_mp, 113] = np.clip(sc_f[is_mp, 113] + dvp_me, -4.0, 4.0)
        sc_f[is_mp, 114] = np.clip(sc_f[is_mp, 114] + dvp_me, -4.0, 4.0)

    bf = {
        "phi_v2_scalars": sc_f,
        "map_id": frames["map_id"][i0],
        "variant_ids": frames["variant_ids"][i0],
        "hand_cids": frames["hand_cids"][i1],
        "zoo_cids": frames["zoo_cids"][i1],
        "disp_cids": frames["disp_cids"][i0],
        "disp_weights": frames["disp_weights"][i0],
        "proj_obj_cids": frames["proj_obj_cids"][i1],
        "proj_obj_weights": frames["proj_obj_weights"][i1],
    }

    _, _, vk0 = eval_weights_numpy(hdr, params, b0)
    _, _, vkf = eval_weights_numpy(hdr, params, bf)
    delta = (vkf - vk0).astype(np.float64)

    n_pl = np.asarray(frames["n_players"][i0], dtype=np.int64)
    rs = np.asarray(frames["ruleset"][i0], dtype=np.int64)
    t0_vals = s_turn[pair_pos]

    out: dict[tuple[int, int], float] = {}
    for p_cnt in (2, 3, 4):
        for r_val in (1, 0):
            m_idx = tempo_mode_index(p_cnt, bool(r_val == 1))
            m_mode = (n_pl == p_cnt) & (rs == r_val)
            if not np.any(m_mode):
                continue
            d_mode = delta[m_mode]
            t_mode = t0_vals[m_mode]
            mode_mean = float(np.clip(np.mean(d_mode), 1.0, 10.0))
            b_ids = np.array([turn_bucket_for(int(tv)) for tv in t_mode], dtype=np.int64)
            for b in range(NUM_TEMPO_BUCKETS):
                m_b = b_ids == b
                cnt = int(m_b.sum())
                if cnt > 0:
                    val = (float(d_mode[m_b].sum()) + 25.0 * mode_mean) / (cnt + 25.0)
                    out[(m_idx, b)] = float(np.clip(val, 1.0, 10.0))
    return out


def build_priors_from_json(
    priors_json: dict[str, Any],
    *,
    weights_bin_bytes: bytes | None = None,
    frames_npz: dict[str, np.ndarray] | None = None,
    mode_mask_override: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    sr = priors_json.get("seed_range")
    if isinstance(sr, list) and len(sr) == 2:
        assert_clean_seeds(np.array([int(sr[0]), int(sr[1])], dtype=np.int64))

    phase = str(priors_json.get("phase", "phase_a_180b"))
    default_mask = MODE_MASK_ALL_PHASE_B if ("phase_b" in phase.lower() or "u22" in phase.lower()) else MODE_MASK_PHASE_A
    mode_mask = default_mask if mode_mask_override is None else int(mode_mask_override)
    teacher_sha = str(priors_json.get("teacher_sha256", ""))
    provenance = f"arkos-2.2-{phase}"[:48]

    # --- T1: 300 Cards [300, 12] + 18 Base Reprints [18, 8] ---
    t1_sec = priors_json.get("T1_cards", {})
    mar_2p = t1_sec.get("marine_2p", {})
    base_2p = t1_sec.get("base_2p", {})
    mar_mp = t1_sec.get("marine_mp", {})

    cards_t1 = np.zeros((NUM_CARD_SLOTS, 12), dtype=np.float64)
    seen_rows = []
    for cid_str, entry in mar_2p.items():
        idx = int(entry.get("card_idx", 0))
        if 1 <= idx < NUM_CARD_SLOTS:
            row = _extract_card_row_12(
                entry,
                base_entry=base_2p.get(cid_str),
                mp_entry=mar_mp.get(cid_str),
            )
            cards_t1[idx] = row
            seen_rows.append(row)
    if seen_rows:
        cards_t1[0] = np.mean(np.stack(seen_rows, axis=0), axis=0)

    base_reprints = np.zeros((NUM_BASE_REPRINTS, 8), dtype=np.float64)
    for r_idx, cid_str in enumerate(BASE_REPRINT_IDS_18):
        if cid_str in base_2p:
            base_reprints[r_idx] = _extract_card_row_12(base_2p[cid_str])[:8]
        elif cid_str in mar_2p:
            base_reprints[r_idx] = _extract_card_row_12(mar_2p[cid_str])[:8]

    # --- T2: DraftMapVal[20,25,2], DraftPairSyn[20,20], DraftMPDelta[20,2] ---
    # Fix #57 map-baseline Simpson/shrinkage inversion:
    # 1. Compute each map's empirical win/margin baseline across all 20 variants and center every (v, m)
    #    cell BEFORE Empirical-Bayes shrinkage.
    # 2. Blend map-centered empirical win delta with Arkos 2.2's revealed R1 pick-rate preference
    #    (picked_r1 / offered_r1 - 1/3) to de-attenuate self-play policy selection bias.
    t2_sec = priors_json.get("T2_action_draft", {})
    by_vm = t2_sec.get("by_variant_map_2p", [])
    draft_map_val = np.zeros((NUM_ACTION_VARIANTS, NUM_MAPS, 2), dtype=np.float64)
    var_marg_w = np.zeros((NUM_ACTION_VARIANTS,), dtype=np.float64)
    var_marg_m = np.zeros((NUM_ACTION_VARIANTS,), dtype=np.float64)
    var_marg_r1 = np.full((NUM_ACTION_VARIANTS,), 1.0 / 3.0, dtype=np.float64)

    map_tot_n = np.zeros((NUM_MAPS,), dtype=np.float64)
    map_tot_w = np.zeros((NUM_MAPS,), dtype=np.float64)
    map_tot_m = np.zeros((NUM_MAPS,), dtype=np.float64)
    for v in range(min(NUM_ACTION_VARIANTS, len(by_vm))):
        for m in range(min(NUM_MAPS, len(by_vm[v]))):
            cell = by_vm[v][m]
            cn = float(cell.get("drafted_final", 0))
            map_tot_n[m] += cn
            map_tot_w[m] += float(cell.get("win_sum", 0.0))
            map_tot_m[m] += float(cell.get("mgn_sum", 0.0))
    map_base_w = np.where(map_tot_n > 0, map_tot_w / np.maximum(1.0, map_tot_n), 0.0)
    map_base_m = np.where(map_tot_n > 0, map_tot_m / np.maximum(1.0, map_tot_n), 0.0)

    for v in range(min(NUM_ACTION_VARIANTS, len(by_vm))):
        tot_n = 0.0
        tot_wc = 0.0
        tot_mc = 0.0
        tot_off = 0.0
        tot_pick = 0.0
        for m in range(min(NUM_MAPS, len(by_vm[v]))):
            cell = by_vm[v][m]
            cn = float(cell.get("drafted_final", 0))
            tot_n += cn
            tot_wc += float(cell.get("win_sum", 0.0)) - cn * map_base_w[m]
            tot_mc += float(cell.get("mgn_sum", 0.0)) - cn * map_base_m[m]
            tot_off += float(cell.get("offered_r1", 0))
            tot_pick += float(cell.get("picked_r1", 0))
        var_marg_w[v] = (tot_wc / tot_n) if tot_n > 0 else 0.0
        var_marg_m[v] = (tot_mc / tot_n) if tot_n > 0 else 0.0
        var_marg_r1[v] = (tot_pick + 20.0 * (1.0 / 3.0)) / (tot_off + 20.0) if tot_off > 0 else (1.0 / 3.0)

        for m in range(min(NUM_MAPS, len(by_vm[v]))):
            cell = by_vm[v][m]
            cn = float(cell.get("drafted_final", 0))
            if cn > 0:
                cw_c = (float(cell.get("win_sum", 0.0)) / cn) - map_base_w[m]
                cm_c = (float(cell.get("mgn_sum", 0.0)) / cn) - map_base_m[m]
                shrunk_w = (cn * cw_c + 200.0 * var_marg_w[v]) / (cn + 200.0)
                shrunk_m = (cn * cm_c + 200.0 * var_marg_m[v]) / (cn + 200.0)
            else:
                shrunk_w = var_marg_w[v]
                shrunk_m = var_marg_m[v]

            off_vm = float(cell.get("offered_r1", 0))
            pick_vm = float(cell.get("picked_r1", 0))
            r1_vm = (pick_vm + 80.0 * var_marg_r1[v]) / (off_vm + 80.0) if off_vm > 0 else var_marg_r1[v]
            # Revealed Arkos 2.2 R1 pick preference (centered at neutral 1/3, scaled to +-0.08 win_delta = +-1.6 VP)
            r1_win_signal = 0.12 * (r1_vm - (1.0 / 3.0))
            draft_map_val[v, m, 0] = 0.50 * shrunk_w + 0.50 * r1_win_signal
            draft_map_val[v, m, 1] = shrunk_m

    pair_raw = t2_sec.get("pair_synergy_20x20", [])
    draft_pair_syn = np.zeros((NUM_ACTION_VARIANTS, NUM_ACTION_VARIANTS), dtype=np.float64)
    for v1 in range(min(NUM_ACTION_VARIANTS, len(pair_raw))):
        for v2 in range(min(NUM_ACTION_VARIANTS, len(pair_raw[v1]))):
            if v1 == v2:
                continue
            c = pair_raw[v1][v2]
            cn = float(c.get("n", 0))
            if cn > 0:
                pw = float(c.get("win_sum", 0.0)) / cn
                excess_w = pw - 0.5 * (var_marg_w[v1] + var_marg_w[v2])
                draft_pair_syn[v1, v2] = (cn * excess_w) / (cn + 120.0)
    # Enforce exact symmetry and zero diagonal
    draft_pair_syn = 0.5 * (draft_pair_syn + draft_pair_syn.T)
    np.fill_diagonal(draft_pair_syn, 0.0)

    mp_raw = t2_sec.get("by_variant_mp_delta", [])
    draft_mp_delta = np.zeros((NUM_ACTION_VARIANTS, 2), dtype=np.float64)
    for v in range(min(NUM_ACTION_VARIANTS, len(mp_raw))):
        c = mp_raw[v]
        cn = float(c.get("drafted_final", 0))
        if cn > 0:
            mw = float(c.get("win_sum", 0.0)) / cn
            mm = float(c.get("mgn_sum", 0.0)) / cn
            draft_mp_delta[v, 0] = (cn * (mw - var_marg_w[v])) / (cn + 150.0)
            draft_mp_delta[v, 1] = (cn * (mm - var_marg_m[v])) / (cn + 150.0)

    # --- T3: 25 Maps [25, 24] ---
    maps_t3 = np.zeros((NUM_MAPS, 24), dtype=np.float64)
    for entry in priors_json.get("T3_maps_25", []):
        mid = int(entry.get("map_id", -1))
        if not (0 <= mid < NUM_MAPS):
            continue
        by_nr = entry.get("by_np_ruleset", {})
        rec2 = by_nr.get("2p_marine") or next(iter(by_nr.values()), None)
        if not rec2:
            continue
        rec3 = by_nr.get("3p_marine") or rec2
        rec4 = by_nr.get("4p_marine") or rec3

        g2 = max(1.0, float(rec2.get("games", 1)))
        g3 = max(1.0, float(rec3.get("games", 1)))
        g4 = max(1.0, float(rec4.get("games", 1)))

        u1 = np.asarray(rec2.get("first_upgrade_counts", [1] * NUM_ACTIONS), dtype=np.float64) + 1.0
        u2 = np.asarray(rec2.get("second_upgrade_counts", [1] * NUM_ACTIONS), dtype=np.float64) + 1.0
        u1 /= u1.sum()
        u2 /= u2.sum()

        ut_s = rec2.get("upgrade_turn_sums", [10.0, 18.0, 26.0])
        ut_c = rec2.get("upgrade_turn_counts", [1, 1, 1])
        med_ut = [float(ut_s[k]) / max(1.0, float(ut_c[k])) for k in range(3)]

        wk_s = rec2.get("worker_unlock_turn_sums", [10.0, 20.0])
        wk_c = rec2.get("worker_unlock_counts", [1, 1])
        med_wk = [float(wk_s[k]) / max(1.0, float(wk_c[k])) for k in range(2)]

        full_cov = float(rec2.get("full_cover_count", 0)) / g2
        turns_2p = float(rec2.get("turn_sum", 30.0 * g2)) / g2
        turns_3p = float(rec3.get("turn_sum", 26.0 * g3)) / g3
        turns_4p = float(rec4.get("turn_sum", 24.0 * g4)) / g4
        vp_2p = float(rec2.get("win_vp_sum", 18.0 * g2)) / g2
        vp_3p = float(rec3.get("win_vp_sum", 16.0 * g3)) / g3
        vp_4p = float(rec4.get("win_vp_sum", 14.0 * g4)) / g4
        brk_2p = float(rec2.get("break_sum", 4.8 * g2)) / g2
        brk_mp = 0.5 * (float(rec3.get("break_sum", 4.5 * g3)) / g3 + float(rec4.get("break_sum", 4.2 * g4)) / g4)

        maps_t3[mid] = np.concatenate(
            [u1, u2, med_ut, med_wk, [full_cov, turns_2p, turns_3p, turns_4p, vp_2p, vp_3p, vp_4p, brk_2p, brk_mp]]
        )

    # --- T4: Tempo [6 modes][8 turn buckets][6 cols] ---
    # Modes: 0=2p_marine, 1=2p_base, 2=3p_marine, 3=3p_base, 4=4p_marine, 5=4p_base
    # Cols: [dv_money, dv_income, dv_x, rem_breaks, rem_turns, delta_opp_1turn_vp]
    tempo_t4 = np.zeros((NUM_TEMPO_MODES, NUM_TEMPO_BUCKETS, 6), dtype=np.float64)
    t4_modes = priors_json.get("T4_tempo_curves", {}).get("by_mode", {})
    frozen_opp_map = (
        _calibrate_frozen_opp_delta_opp(weights_bin_bytes, frames_npz)
        if (weights_bin_bytes is not None and frames_npz is not None)
        else {}
    )

    mode_names_6 = ("2p_marine", "2p_base", "3p_marine", "3p_base", "4p_marine", "4p_base")
    for m_idx, m_name in enumerate(mode_names_6):
        base_turns = 30.0 if m_idx < 2 else (26.0 if m_idx < 4 else 24.0)
        m_obj = t4_modes.get(m_name) or t4_modes.get("2p_marine")
        src_b = m_obj.get("buckets_8", []) if m_obj else []
        for b in range(NUM_TEMPO_BUCKETS):
            frac = min(1.0, (b * 5.0) / base_turns)
            if b < len(src_b):
                rec = src_b[b]
                dv_m = float(rec.get("dv_mgn_per_money", 0.40 * (1.0 - 0.5 * frac)))
                dv_i = float(rec.get("dv_mgn_per_income", max(0.3, (base_turns - b * 5.0) / 6.0 * 0.35)))
                dv_x = float(rec.get("dv_mgn_per_x", 1.25))
                rem_b = float(rec.get("mean_rem_breaks", max(0.2, (base_turns - b * 5.0) / 6.0)))
                rem_t = float(rec.get("mean_rem_turns", max(1.0, base_turns - b * 5.0)))
                pace = float(rec.get("mean_1turn_vp_pace", rec.get("delta_opp_1turn_vp", 3.0 + 2.5 * frac)))
            else:
                rem_t = max(1.0, base_turns * (1.0 - frac))
                rem_b = rem_t / 6.0
                dv_m = 0.40 * (1.0 - 0.5 * frac)
                dv_i = rem_b * 0.35
                dv_x = 1.25
                pace = 3.0 + 2.5 * frac
            delta_opp = frozen_opp_map.get((m_idx, b), pace)
            tempo_t4[m_idx, b] = [
                dv_m,
                dv_i,
                dv_x,
                max(0.0, rem_b),
                max(0.5, rem_t),
                float(np.clip(delta_opp, 0.5, 12.0)),
            ]

    blob = pack_priors_22(
        mode_mask=mode_mask,
        tables={
            "cards": cards_t1,
            "base_reprints": base_reprints,
            "draft_map_val": draft_map_val,
            "draft_pair_syn": draft_pair_syn,
            "draft_mp_delta": draft_mp_delta,
            "maps": maps_t3,
            "tempo": tempo_t4,
        },
        teacher_sha256_hex=teacher_sha,
        provenance=provenance,
    )
    assert len(blob) == PRIORS_BINARY_SIZE
    ver_hdr, _ = unpack_priors_22(blob)
    summary = {
        "raw_bytes": len(blob),
        "gzip_bytes": len(gzip.compress(blob, compresslevel=9)),
        "mode_mask": f"0x{mode_mask:03x}",
        "file_sha256": ver_hdr["file_sha256"],
        "payload_sha256": ver_hdr["payload_sha256"],
        "cards_populated": len(seen_rows),
        "frozen_opp_calibrated_buckets": len(frozen_opp_map),
    }
    return blob, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Arkos 2.2 empirical priors_22.bin (12,188 B, H2PR0001).")
    ap.add_argument("--priors-json", type=str, default="", help="D2 or D5 JSON from Arkos 2.2 line")
    ap.add_argument("--weights-bin", type=str, default="", help="Optional weights_22.bin for frozen-opp DeltaOpp calibration")
    ap.add_argument("--frames-npz", nargs="*", default=[], help="Optional D1/D4 NPZ for frozen-opp DeltaOpp calibration")
    ap.add_argument("--out", type=str, required=True, help="Output path for priors_22.bin")
    ap.add_argument("--mode-mask", type=lambda s: int(s, 0), default=None, help="Optional ModeMask override (e.g. 0x001 or 0x1FF)")
    ap.add_argument("--bootstrap-empty", action="store_true", help="Emit valid ModeMask=0 bootstrap priors_22.bin")
    ap.add_argument("--provenance", type=str, default="bootstrap-disabled-h2-mech")
    args = ap.parse_args()

    out_p = Path(args.out)
    if args.bootstrap_empty:
        blob = pack_priors_22(mode_mask=MODE_MASK_BOOTSTRAP, tables=None, provenance=args.provenance)
        unpack_priors_22(blob)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(blob)
        print(f"[PRIORS BOOTSTRAP] wrote {out_p} ({len(blob)} B, mode_mask=0x000)")
        return

    if not args.priors_json:
        raise ValueError("--priors-json is required unless --bootstrap-empty is specified")
    raw_json = json.loads(Path(args.priors_json).read_text(encoding="utf-8"))
    w_bytes = Path(args.weights_bin).read_bytes() if args.weights_bin else None
    frames = load_npz_files([Path(p) for p in args.frames_npz]) if args.frames_npz else None
    blob, summary = build_priors_from_json(
        raw_json,
        weights_bin_bytes=w_bytes,
        frames_npz=frames,
        mode_mask_override=args.mode_mask,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)
    summary["out_path"] = str(out_p)
    print("[BUILD_PRIORS_22 DONE]", json.dumps(summary))


if __name__ == "__main__":
    main()
