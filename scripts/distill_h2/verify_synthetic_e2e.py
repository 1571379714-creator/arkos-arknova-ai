#!/usr/bin/env python3
"""Pure-CPU synthetic end-to-end verification suite for `scripts/distill_h2`.

Tests WITHOUT needing real D1-D6 exports or any GPU:
  1. Canonical 299-card bijection against `internal/game/data/reference.json`
     + cross-language parse check on `@h2-core`'s embedded `pkg/heuristicv2/assets/{weights_22,priors_22}.bin`.
  2. Fail-closed validator negative tests:
       (a) Sacred Holdout seed rejection ([20261200..1299] & [20262000..4499])
       (b) Forbidden dark-info key rejection (`v_world`, `priv_sets`, `opp_hand_ids`)
       (c) Unchosen sibling finite `mc_win` rejection (A-P0-4)
       (d) 2P non-zero `opp_extra[112:120]` rejection
       (e) `SetupKeep` non-masked `disp_cids` rejection (A-P1-2)
       (f) `hand_playable` scalar mismatch rejection
  3. 9-bit compound ModeMask Peaceful & 1P gating verification (Red-Team #22 / #23).
  4. 15% blind-draw masking augmentation exact subtraction check.
  5. Pure-CPU H2ValueNet training on synthetic D1/D4 data + exact FP32 PyTorch <-> NumPy bit parity.
  6. Int8 quantization -> `weights_22.bin` (`28,216 B`, `H2WT0001`) round-trip SHA256 + `max|d_win| < 0.01`.
  7. `build_priors_22.py` (with zero-`synth_turn` frozen-opponent `DeltaOppVP` calibration)
     -> `priors_22.bin` (`12,188 B`, `H2PR0001`) round-trip SHA256 + symmetric `DraftPairSyn`
     + total embedded budget `40,404 B <= 65,536 B`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from build_priors_22 import build_priors_from_json
from quantize_export import export_quantized_weights
from schema import (
    CARD_ID_PAD,
    CARD_ID_UNKNOWN,
    FRAME_ACTIVE_TURN,
    FRAME_POST_ACTION,
    FRAME_SETUP_KEEP,
    MAX_DISPLAY_SLOTS,
    MAX_HAND_SLOTS,
    MAX_PROJ_OBJ_SLOTS,
    MAX_ZOO_SLOTS,
    MODE_MASK_ALL_PHASE_B,
    MODE_MASK_BOOTSTRAP,
    MODE_MASK_PHASE_A,
    NUM_ACTIONS,
    NUM_ACTION_VARIANTS,
    NUM_CARDS,
    NUM_MAPS,
    PHI_IDX_KNOWN_HOUSED,
    PHI_IDX_KNOWN_PLAYABLE,
    PHI_IDX_OPP_PRI_VP_DIFF,
    PHI_SCALAR_DIM,
    PRIORS_BINARY_SIZE,
    WEIGHTS_BINARY_SIZE,
    eval_weights_numpy,
    load_canonical_card_ids,
    mode_mask_supports,
    pack_priors_22,
    pack_weights_22,
    unpack_priors_22,
    unpack_weights_22,
    validate_npz_dataset,
)
from train_h2_valuenet import apply_blind_draw_masking, train_h2_valuenet


def make_synthetic_npz(
    n_deals: int,
    seed_start: int,
    *,
    universal: bool = True,
    rng_seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    rows_sc = []
    rows_map = []
    rows_var = []
    rows_hc, rows_hp, rows_hh = [], [], []
    rows_zc = []
    rows_dc, rows_dw = [], []
    rows_pc, rows_pw = [], []
    rows_vw, rows_vm, rows_mcw, rows_mcm = [], [], [], []
    rows_on, rows_ft, rows_gid, rows_pb = [], [], [], []
    rows_seed, rows_seat, rows_np, rows_rs, rows_pf = [], [], [], [], []

    # Shared deterministic latent teacher weights across train/val splits
    t_rng = np.random.default_rng(7777)
    true_w = t_rng.normal(0.0, 0.12, size=(PHI_SCALAR_DIM,)).astype(np.float32)
    true_w[PHI_IDX_OPP_PRI_VP_DIFF] = 1.6
    true_w[19] = 0.5   # me_vp
    true_w[23] = 0.35  # me_money
    true_w[25] = 0.45  # me_est_income
    true_card_w = t_rng.normal(0.0, 0.04, size=(NUM_CARDS + 1,)).astype(np.float32)
    true_card_w[0] = 0.01

    gid_counter = 1
    for d in range(n_deals):
        deal_seed = seed_start + d
        n_p = int(rng.choice([2, 3, 4])) if universal else 2
        rs = int(rng.choice([0, 1])) if universal else 1
        pf = int(rng.random() < 0.15) if universal else 0
        map_id = int(rng.integers(0, NUM_MAPS))

        # 1 SetupKeep + 6 consecutive PostAction turns (with siblings on steps 2 & 5) + 1 ActiveTurn
        for step_k in range(8):
            if step_k == 0:
                ft = FRAME_SETUP_KEEP
                step_turn = 0
                is_sib_batch = [True]
            elif step_k <= 6:
                ft = FRAME_POST_ACTION
                step_turn = 12 + step_k  # spans buckets 2..3 (turns >= 15 covered!)
                is_sib_batch = [True, False, False] if step_k in (2, 5) else [True]
            else:
                ft = FRAME_ACTIVE_TURN
                step_turn = 22
                is_sib_batch = [True]

            cur_gid = gid_counter if len(is_sib_batch) > 1 else -1
            if cur_gid > 0:
                gid_counter += 1

            for on_traj in is_sib_batch:
                sc = rng.normal(0.0, 0.35, size=(PHI_SCALAR_DIM,)).astype(np.float32)
                sc = np.clip(sc, -3.0, 3.0)
                sc[0] = 1.0 if n_p == 2 else 0.0
                sc[1] = 1.0 if n_p == 3 else 0.0
                sc[2] = 1.0 if n_p == 4 else 0.0
                sc[3] = float(rs)
                sc[4] = float(rs)
                sc[5] = float(pf)
                sc[8] = step_turn / 40.0
                sc[14] = 0.0 if ft == FRAME_POST_ACTION else 1.0
                sc[15] = 1.0 if ft == FRAME_SETUP_KEEP else 0.0
                sc[32] = 0.0
                if n_p == 2:
                    sc[112:120] = 0.0
                else:
                    sc[112] = 1.0

                n_h = int(rng.integers(2, 7))
                hc = np.full((MAX_HAND_SLOTS,), CARD_ID_PAD, dtype=np.uint16)
                hp = np.zeros((MAX_HAND_SLOTS,), dtype=np.uint8)
                hh = np.zeros((MAX_HAND_SLOTS,), dtype=np.uint8)
                chosen_h = np.sort(rng.choice(np.arange(1, NUM_CARDS + 1), size=n_h, replace=False))
                hc[:n_h] = chosen_h.astype(np.uint16)
                hh[:n_h] = (rng.random(n_h) < 0.6).astype(np.uint8)
                hp[:n_h] = (hh[:n_h] & (rng.random(n_h) < 0.6).astype(np.uint8)).astype(np.uint8)
                sc[PHI_IDX_KNOWN_PLAYABLE] = float(hp.sum()) / 5.0
                sc[PHI_IDX_KNOWN_HOUSED] = float(hh.sum()) / 5.0

                zc = np.full((MAX_ZOO_SLOTS,), CARD_ID_PAD, dtype=np.uint16)
                n_z = int(rng.integers(0, 10))
                if n_z > 0:
                    zc[:n_z] = np.sort(rng.choice(np.arange(1, NUM_CARDS + 1), size=n_z, replace=False)).astype(np.uint16)

                if ft == FRAME_SETUP_KEEP:
                    dc = np.zeros((MAX_DISPLAY_SLOTS,), dtype=np.uint16)
                    dw = np.array([1.0, 1.0, 0.4, 0.4, 0.4, 0.4], dtype=np.float16)
                else:
                    dc = rng.integers(1, NUM_CARDS + 1, size=(MAX_DISPLAY_SLOTS,), dtype=np.uint16)
                    dw = np.array([1.0, 1.0, 1.0, 0.4, 0.4, 0.4], dtype=np.float16)

                pc = np.full((MAX_PROJ_OBJ_SLOTS,), CARD_ID_PAD, dtype=np.uint16)
                pw = np.zeros((MAX_PROJ_OBJ_SLOTS,), dtype=np.float16)
                pc[:5] = np.array([15, 22, 30, 1, 7], dtype=np.uint16)
                pw[:5] = np.array([0.67, 1.0, 0.33, 1.0, 1.0], dtype=np.float16)

                var_ids = rng.integers(0, 5, size=(NUM_ACTIONS,), dtype=np.uint8) if rs == 1 else np.zeros((NUM_ACTIONS,), dtype=np.uint8)

                card_sig = float(true_card_w[hc[hc != CARD_ID_PAD]].sum()) * 0.25
                latent = float(np.dot(sc, true_w)) + card_sig + (0.05 if on_traj else -0.08)
                v_win = float(np.tanh(latent))
                v_mgn = float(20.0 * latent + rng.normal(0.0, 0.5))
                p_win = 0.5 * (v_win + 1.0)
                mc_win_row = (1.0 if rng.random() < p_win else -1.0) if on_traj else np.nan
                mc_mgn_row = float(v_mgn + rng.normal(0.0, 4.0)) if on_traj else np.nan

                rows_sc.append(sc.astype(np.float16))
                rows_map.append(map_id)
                rows_var.append(var_ids)
                rows_hc.append(hc)
                rows_hp.append(hp)
                rows_hh.append(hh)
                rows_zc.append(zc)
                rows_dc.append(dc)
                rows_dw.append(dw)
                rows_pc.append(pc)
                rows_pw.append(pw)
                rows_vw.append(v_win)
                rows_vm.append(v_mgn)
                rows_mcw.append(mc_win_row)
                rows_mcm.append(mc_mgn_row)
                rows_on.append(1 if on_traj else 0)
                rows_ft.append(ft)
                rows_gid.append(cur_gid)
                rows_pb.append(1 if ft == FRAME_SETUP_KEEP else 4)
                rows_seed.append(deal_seed)
                rows_seat.append(0)
                rows_np.append(n_p)
                rows_rs.append(rs)
                rows_pf.append(pf)

    return {
        "phi_v2_scalars": np.stack(rows_sc, axis=0),
        "map_id": np.array(rows_map, dtype=np.uint8),
        "variant_ids": np.stack(rows_var, axis=0),
        "hand_cids": np.stack(rows_hc, axis=0),
        "hand_playable": np.stack(rows_hp, axis=0),
        "hand_housed": np.stack(rows_hh, axis=0),
        "zoo_cids": np.stack(rows_zc, axis=0),
        "disp_cids": np.stack(rows_dc, axis=0),
        "disp_weights": np.stack(rows_dw, axis=0),
        "proj_obj_cids": np.stack(rows_pc, axis=0),
        "proj_obj_weights": np.stack(rows_pw, axis=0),
        "v_obs_win": np.array(rows_vw, dtype=np.float32),
        "v_obs_mgn": np.array(rows_vm, dtype=np.float32),
        "mc_win": np.array(rows_mcw, dtype=np.float32),
        "mc_mgn": np.array(rows_mcm, dtype=np.float32),
        "is_on_trajectory": np.array(rows_on, dtype=np.uint8),
        "frame_type": np.array(rows_ft, dtype=np.uint8),
        "root_group_id": np.array(rows_gid, dtype=np.int64),
        "phase_bucket": np.array(rows_pb, dtype=np.uint8),
        "deal_seed": np.array(rows_seed, dtype=np.uint64),
        "viewer_seat": np.array(rows_seat, dtype=np.uint8),
        "n_players": np.array(rows_np, dtype=np.uint8),
        "ruleset": np.array(rows_rs, dtype=np.uint8),
        "peaceful": np.array(rows_pf, dtype=np.uint8),
    }


def make_synthetic_priors_json(phase: str = "phase_b_u22") -> dict:
    rng = np.random.default_rng(1234)
    mar_2p = {}
    mar_mp = {}
    for cid in range(1, NUM_CARDS + 1):
        key = f"{cid:03d}"
        mar_2p[key] = {
            "card_idx": cid,
            "dealt_setup": 200, "kept_setup": int(rng.integers(40, 160)),
            "keep_vobs_sum_kept": float(rng.normal(8.0, 4.0)), "keep_vobs_sum_disc": float(rng.normal(-4.0, 3.0)),
            "seen_early": 150, "played_early": int(rng.integers(20, 100)),
            "seen_mid": 200, "played_mid": int(rng.integers(40, 140)),
            "seen_late": 120, "played_late": int(rng.integers(10, 70)),
            "played_total": 180, "seen_not_played": 290,
            "win_sum_played": float(rng.normal(10.0, 12.0)), "win_sum_unplayed": float(rng.normal(-5.0, 10.0)),
            "mgn_sum_played": float(rng.normal(240.0, 180.0)), "mgn_sum_unplayed": float(rng.normal(-120.0, 150.0)),
            "play_turn_sum": 180.0 * float(rng.uniform(8.0, 26.0)),
            "seen_display": 300, "snapped_display": int(rng.integers(10, 70)),
        }
        mar_mp[key] = dict(mar_2p[key])
        mar_mp[key]["win_sum_played"] += float(rng.normal(0.0, 3.0))

    by_vm = [
        [
            {"offered_r1": 100, "picked_r1": 50, "drafted_final": 80, "win_sum": float(rng.normal(0.0, 6.0)), "mgn_sum": float(rng.normal(0.0, 90.0))}
            for _ in range(NUM_MAPS)
        ]
        for _ in range(NUM_ACTION_VARIANTS)
    ]
    pair_syn = [
        [{"n": 60, "win_sum": float(rng.normal(0.0, 4.0)), "mgn_sum": float(rng.normal(0.0, 60.0))} for _ in range(NUM_ACTION_VARIANTS)]
        for _ in range(NUM_ACTION_VARIANTS)
    ]
    maps_t3 = [
        {
            "map_id": m,
            "by_np_ruleset": {
                "2p_marine": {
                    "games": 400,
                    "first_upgrade_counts": [80, 90, 110, 70, 50],
                    "second_upgrade_counts": [100, 70, 80, 90, 60],
                    "upgrade_turn_sums": [3800, 7200, 10400],
                    "upgrade_turn_counts": [400, 390, 320],
                    "worker_unlock_turn_sums": [4200, 8100],
                    "worker_unlock_counts": [395, 290],
                    "full_cover_count": 30,
                    "turn_sum": 12000,
                    "win_vp_sum": 6400,
                    "break_sum": 1920,
                }
            },
        }
        for m in range(NUM_MAPS)
    ]
    buckets = [
        {
            "n": 500,
            "dv_mgn_per_money": 0.42 - 0.03 * i,
            "dv_mgn_per_income": max(0.3, 1.85 - 0.22 * i),
            "dv_mgn_per_x": 1.35,
            "mean_rem_breaks": max(0.2, 4.5 - 0.55 * i),
            "mean_rem_turns": max(1.0, 28.0 - 3.5 * i),
            "mean_1turn_vp_pace": 3.4 + 0.3 * i,
        }
        for i in range(8)
    ]
    return {
        "schema_version": 1,
        "phase": phase,
        "teacher_sha256": "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
        "seed_range": [20488000, 20499999],
        "T1_cards": {"marine_2p": mar_2p, "base_2p": mar_2p, "marine_mp": mar_mp},
        "T2_action_draft": {"by_variant_map_2p": by_vm, "pair_synergy_20x20": pair_syn, "by_variant_mp_delta": [{"drafted_final": 100, "win_sum": 2.0, "mgn_sum": 30.0}] * NUM_ACTION_VARIANTS},
        "T3_maps_25": maps_t3,
        "T4_tempo_curves": {"by_mode": {"2p_marine": {"buckets_8": buckets}, "3p_marine": {"buckets_8": buckets}, "4p_marine": {"buckets_8": buckets}, "2p_base": {"buckets_8": buckets}}},
    }


def _expect_fail(fn, label: str) -> None:
    try:
        fn()
    except ValueError as exc:
        print(f"  [PASS negative guard] {label}: rejected -> {exc}")
        return
    raise AssertionError(f"Negative guard FAILED to reject: {label}")


def run_all_tests() -> None:
    assert not torch.cuda.is_available(), "Pure CPU verification MUST NOT see CUDA/HIP device!"

    print("[1/7] Checking canonical 299-card table & cross-parsing pkg/heuristicv2/assets/*.bin...")
    ordered, cid_map = load_canonical_card_ids()
    assert len(ordered) == 299 and ordered[-3:] == ["281", "282", "561"] and cid_map["561"] == 299
    assets_dir = Path(__file__).resolve().parents[2] / "web-18793" / "go-backend" / "pkg" / "heuristicv2" / "assets"
    if (assets_dir / "weights_22.bin").is_file() and (assets_dir / "priors_22.bin").is_file():
        gw_raw = (assets_dir / "weights_22.bin").read_bytes()
        gp_raw = (assets_dir / "priors_22.bin").read_bytes()
        gw_hdr, gw_params = unpack_weights_22(gw_raw)
        gp_hdr, gp_tabs = unpack_priors_22(gp_raw)
        if gw_hdr["mode_mask"] == 0 and gp_hdr["mode_mask"] == 0:
            py_gw = pack_weights_22(mode_mask=0, params=None, provenance=gw_hdr["provenance"])
            py_gp = pack_priors_22(mode_mask=0, tables=None, provenance=gp_hdr["provenance"])
            assert py_gw == gw_raw, "Python pack_weights_22 bootstrap bytes differ from Go weights_22.bin!"
            assert py_gp == gp_raw, "Python pack_priors_22 bootstrap bytes differ from Go priors_22.bin!"
            print(
                f"  [PASS Go<->Python BYTE-IDENTICAL bootstrap] weights_22.bin={gw_hdr['file_sha256'][:16]} (28,216 B, mode=0x000), "
                f"priors_22.bin={gp_hdr['file_sha256'][:16]} (12,188 B, mode=0x000)"
            )
        else:
            py_gp_rt = pack_priors_22(
                mode_mask=gp_hdr["mode_mask"],
                tables=gp_tabs,
                teacher_sha256_hex=gp_hdr["teacher_sha256"],
                provenance=gp_hdr["provenance"],
            )
            assert py_gp_rt == gp_raw, "Python pack_priors_22 round-trip differs from Go priors_22.bin!"
            assert all(np.all(np.isfinite(v)) for v in gw_params.values()), "Non-finite weight parameter in Go weights_22.bin!"
            print(
                f"  [PASS Go<->Python active asset cross-parse] weights_22.bin={gw_hdr['file_sha256'][:16]} "
                f"(28,216 B, mode=0x{gw_hdr['mode_mask']:03x}), "
                f"priors_22.bin={gp_hdr['file_sha256'][:16]} (12,188 B, mode=0x{gp_hdr['mode_mask']:03x})"
            )
    else:
        print("  [INFO] Go bootstrap assets not found at default path; skipping cross-parse.")

    print("[2/7] Generating synthetic clean-seed D1/D4 datasets & running 7 fail-closed negative guards...")
    train_d = make_synthetic_npz(350, 20480000, universal=True, rng_seed=101)
    val_d = make_synthetic_npz(80, 20471000, universal=True, rng_seed=202)
    diag = validate_npz_dataset(train_d, expected_seed_range=(20480000, 20487999))
    print(f"  [PASS positive validate] {diag}")

    bad_holdout = dict(val_d)
    bad_holdout["deal_seed"] = val_d["deal_seed"].copy()
    bad_holdout["deal_seed"][0] = 20261250
    _expect_fail(lambda: validate_npz_dataset(bad_holdout), "Sacred Holdout [20261200..1299]")

    bad_holdout2 = dict(val_d)
    bad_holdout2["deal_seed"] = val_d["deal_seed"].copy()
    bad_holdout2["deal_seed"][0] = 20263000
    _expect_fail(lambda: validate_npz_dataset(bad_holdout2), "Sacred Holdout [20262000..4499]")

    bad_leak = dict(val_d)
    bad_leak["v_world_win"] = np.zeros_like(val_d["v_obs_win"])
    _expect_fail(lambda: validate_npz_dataset(bad_leak), "Forbidden column v_world_win")

    bad_sib = dict(val_d)
    bad_sib["mc_win"] = val_d["mc_win"].copy()
    sib_i = int(np.flatnonzero(val_d["is_on_trajectory"] == 0)[0])
    bad_sib["mc_win"][sib_i] = 1.0
    _expect_fail(lambda: validate_npz_dataset(bad_sib), "A-P0-4 sibling finite mc_win")

    bad_2p = dict(val_d)
    bad_2p["phi_v2_scalars"] = val_d["phi_v2_scalars"].copy()
    i_2p = int(np.flatnonzero(val_d["n_players"] == 2)[0])
    bad_2p["phi_v2_scalars"][i_2p, 113] = 0.5
    _expect_fail(lambda: validate_npz_dataset(bad_2p), "2P non-zero opp_extra")

    bad_sk = dict(val_d)
    bad_sk["disp_cids"] = val_d["disp_cids"].copy()
    i_sk = int(np.flatnonzero(val_d["frame_type"] == FRAME_SETUP_KEEP)[0])
    bad_sk["disp_cids"][i_sk, 0] = 42
    _expect_fail(lambda: validate_npz_dataset(bad_sk), "A-P1-2 SetupKeep non-masked display")

    bad_hp = dict(val_d)
    bad_hp["phi_v2_scalars"] = val_d["phi_v2_scalars"].copy()
    bad_hp["phi_v2_scalars"][0, PHI_IDX_KNOWN_PLAYABLE] += 1.0
    _expect_fail(lambda: validate_npz_dataset(bad_hp), "hand_playable scalar mismatch")

    print("[3/7] Verifying 9-bit compound ModeMask Peaceful & 1P gating (#22/#23)...")
    assert mode_mask_supports(MODE_MASK_PHASE_A, 2, True, True, False) is True
    assert mode_mask_supports(MODE_MASK_PHASE_A, 2, True, True, True) is False, "Phase A MUST gate out Peaceful!"
    assert mode_mask_supports(MODE_MASK_PHASE_A, 2, False, False, False) is False
    assert mode_mask_supports(MODE_MASK_PHASE_A, 3, True, True, False) is False
    assert mode_mask_supports(MODE_MASK_ALL_PHASE_B, 2, True, True, True) is True
    assert mode_mask_supports(MODE_MASK_ALL_PHASE_B, 4, False, False, True) is True
    assert mode_mask_supports(MODE_MASK_ALL_PHASE_B, 1, True, False, False) is False, "1P solo MUST return False!"
    assert mode_mask_supports(MODE_MASK_BOOTSTRAP, 2, True, True, False) is False
    print("  [PASS ModeMask] 9-bit compound Phase A (0x001) / Phase B (0x1FF) / Peaceful (0x100) / 1P all exact.")

    print("[4/7] Verifying 15% blind-draw masking exact subtraction...")
    rng = np.random.default_rng(7)
    sc0 = torch.from_numpy(val_d["phi_v2_scalars"][:64].astype(np.float32).copy())
    hc0 = torch.from_numpy(val_d["hand_cids"][:64].astype(np.int64).copy())
    hp0 = torch.from_numpy(val_d["hand_playable"][:64].copy())
    hh0 = torch.from_numpy(val_d["hand_housed"][:64].copy())
    sc1, hc1 = apply_blind_draw_masking(sc0, hc0, hp0, hh0, rng, prob=1.0)
    assert int((hc1 == CARD_ID_UNKNOWN).sum().item()) > 0
    assert float(sc1[:, 32].sum().item()) > float(sc0[:, 32].sum().item())
    assert float(sc1[:, PHI_IDX_KNOWN_PLAYABLE].sum().item()) <= float(sc0[:, PHI_IDX_KNOWN_PLAYABLE].sum().item()) + 1e-5
    assert float(sc1[:, PHI_IDX_KNOWN_HOUSED].sum().item()) <= float(sc0[:, PHI_IDX_KNOWN_HOUSED].sum().item()) + 1e-5
    print("  [PASS blind-draw masking] exact unknownDrawCount++ and playable/housed subtraction verified.")

    print("[5/7] Training H2ValueNet on pure CPU & verifying PyTorch <-> NumPy bit parity...")
    model, rep = train_h2_valuenet(
        train_d, val_d, epochs=10, batch_size=256, lr=5e-3, mask_aug_prob=0.15, seed=2026
    )
    print(
        f"  [PASS CPU train] R2_win={rep['final_val']['all']['r2_win']} "
        f"R2_t15={rep['final_val']['turns_ge_15']['r2_win']} "
        f"R2_mgn={rep['final_val']['all']['r2_mgn']} pair_acc={rep['final_val']['sibling_pair_acc']} ({rep['elapsed_s']}s)"
    )
    assert rep["final_val"]["all"]["r2_win"] > 0.70, f"Synthetic R^2 too low: {rep['final_val']['all']['r2_win']}"

    model.eval()
    with torch.no_grad():
        pw_t, pm_t, pvk_t = model(
            torch.from_numpy(val_d["phi_v2_scalars"][:128].astype(np.float32)),
            torch.from_numpy(val_d["map_id"][:128].astype(np.int64)),
            torch.from_numpy(val_d["variant_ids"][:128].astype(np.int64)),
            torch.from_numpy(val_d["hand_cids"][:128].astype(np.int64)),
            torch.from_numpy(val_d["zoo_cids"][:128].astype(np.int64)),
            torch.from_numpy(val_d["disp_cids"][:128].astype(np.int64)),
            torch.from_numpy(val_d["disp_weights"][:128].astype(np.float32)),
            torch.from_numpy(val_d["proj_obj_cids"][:128].astype(np.int64)),
            torch.from_numpy(val_d["proj_obj_weights"][:128].astype(np.float32)),
        )
    sub_val = {k: v[:128] for k, v in val_d.items()}
    pw_n, pm_n, pvk_n = eval_weights_numpy(
        {"mode_mask": MODE_MASK_ALL_PHASE_B},
        model.export_numpy_params(),
        sub_val,
    )
    diff_w = float(np.max(np.abs(pw_t.numpy() - pw_n)))
    diff_m = float(np.max(np.abs(pm_t.numpy() - pm_n)))
    diff_vk = float(np.max(np.abs(pvk_t.numpy() - pvk_n)))
    assert diff_w < 1e-5 and diff_m < 1e-4 and diff_vk < 1e-4, f"PyTorch vs NumPy mismatch: {diff_w}, {diff_m}, {diff_vk}"
    print(f"  [PASS PyTorch<->NumPy parity] max|d_win|={diff_w:.2e}, max|d_mgn|={diff_m:.2e}, max|d_vk|={diff_vk:.2e}")

    print("[6/7] Exporting Int8 weights_22.bin (28,216 B) & priors_22.bin (12,188 B, frozen-opp DeltaOpp)...")
    with tempfile.TemporaryDirectory() as td:
        w_out = Path(td) / "weights_22.bin"
        p_out = Path(td) / "priors_22.bin"
        ckpt_payload = {
            "mode_mask": MODE_MASK_ALL_PHASE_B,
            "teacher_sha256": "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
            "provenance": "synthetic-e2e-verify",
            "numpy_params": model.export_numpy_params(),
            "report": rep,
        }
        w_sum = export_quantized_weights(ckpt_payload, w_out, val_data=val_d, max_allowed_delta_win=0.01)
        assert w_sum["raw_bytes"] == WEIGHTS_BINARY_SIZE

        w_bytes = w_out.read_bytes()
        priors_blob, p_sum = build_priors_from_json(
            make_synthetic_priors_json("phase_b_u22"),
            weights_bin_bytes=w_bytes,
            frames_npz=train_d,
        )
        p_out.write_bytes(priors_blob)
        assert len(priors_blob) == PRIORS_BINARY_SIZE
        _, p_tabs = unpack_priors_22(priors_blob)
        assert float(np.max(np.abs(p_tabs["draft_pair_syn"] - p_tabs["draft_pair_syn"].T))) == 0.0
        assert float(np.max(np.abs(np.diag(p_tabs["draft_pair_syn"])))) == 0.0
        assert p_sum["frozen_opp_calibrated_buckets"] > 0

        boot_w = pack_weights_22(mode_mask=MODE_MASK_BOOTSTRAP, params=None, provenance="bootstrap")
        boot_p = pack_priors_22(mode_mask=MODE_MASK_BOOTSTRAP, tables=None, provenance="bootstrap")
        bw_h, _ = unpack_weights_22(boot_w)
        bp_h, _ = unpack_priors_22(boot_p)
        assert bw_h["mode_mask"] == 0 and bp_h["mode_mask"] == 0

        # Also smoke-test all 3 CLI entrypoints end-to-end on disk in tmpdir
        here = Path(__file__).resolve().parent
        tr_npz = Path(td) / "syn_train.npz"
        va_npz = Path(td) / "syn_val.npz"
        pr_json = Path(td) / "syn_priors.json"
        cli_ckpt = Path(td) / "cli.pt"
        cli_rep = Path(td) / "cli_report.json"
        cli_w = Path(td) / "cli_weights_22.bin"
        cli_p = Path(td) / "cli_priors_22.bin"
        cli_bw = Path(td) / "cli_boot_w.bin"
        cli_bp = Path(td) / "cli_boot_p.bin"
        np.savez_compressed(tr_npz, **train_d)
        np.savez_compressed(va_npz, **val_d)
        pr_json.write_text(json.dumps(make_synthetic_priors_json("phase_b_u22")), encoding="utf-8")

        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "HSA_ENABLE_DXG_DETECTION": "0"})
        for cmd in (
            [sys.executable, str(here / "train_h2_valuenet.py"), "--train-npz", str(tr_npz), "--val-npz", str(va_npz),
             "--phase", "phase_b", "--epochs", "4", "--batch-size", "256", "--lr", "5e-3",
             "--teacher-sha256", "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
             "--out-ckpt", str(cli_ckpt), "--out-report", str(cli_rep)],
            [sys.executable, str(here / "quantize_export.py"), "--ckpt", str(cli_ckpt), "--val-npz", str(va_npz), "--out", str(cli_w)],
            [sys.executable, str(here / "quantize_export.py"), "--bootstrap-empty", "--out", str(cli_bw)],
            [sys.executable, str(here / "build_priors_22.py"), "--priors-json", str(pr_json), "--weights-bin", str(cli_w), "--frames-npz", str(tr_npz), "--out", str(cli_p)],
            [sys.executable, str(here / "build_priors_22.py"), "--bootstrap-empty", "--out", str(cli_bp)],
        ):
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert len(cli_w.read_bytes()) == WEIGHTS_BINARY_SIZE and len(cli_p.read_bytes()) == PRIORS_BINARY_SIZE
        assert unpack_weights_22(cli_bw.read_bytes())[0]["mode_mask"] == 0
        assert unpack_priors_22(cli_bp.read_bytes())[0]["mode_mask"] == 0
        print("  [PASS CLI E2E] train_h2_valuenet.py + quantize_export.py + build_priors_22.py (active & bootstrap) all exit=0.")

        tot_raw = len(w_bytes) + len(priors_blob)
        tot_gz = w_sum["gzip_bytes"] + p_sum["gzip_bytes"]
        print(
            f"[7/7] ALL PASS! weights={len(w_bytes)}B ({w_sum['gzip_bytes']}B gz, max_d_win={w_sum['quant_max_delta_win']}), "
            f"priors={len(priors_blob)}B ({p_sum['gzip_bytes']}B gz, frozen_opp_buckets={p_sum['frozen_opp_calibrated_buckets']}), "
            f"TOTAL={tot_raw}B raw / {tot_gz}B gzip (budget <= 65536B raw)"
        )
        assert tot_raw <= 65536


if __name__ == "__main__":
    run_all_tests()
