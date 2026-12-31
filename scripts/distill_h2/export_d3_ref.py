#!/usr/bin/env python3
"""Generate D3/D6 golden evaluation reference JSON (`d3_eval_ref.json`) and priors sanity summary.

Allows Go (`pkg/heuristicv2/parity_d3_test.go`) to verify exact bit-level parity between:
  - Python FP32 `H2ValueNet`
  - Python Int8 dequantized `weights_22.bin` (`eval_weights_numpy`)
  - Go `ParseValueNet` + `ValueNet.Eval` on all 256 states of `D3`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np
import torch

from schema import (
    ACTION_NAMES_5,
    MAP_GO_NAMES_25,
    MAP_RUST_NAMES_25,
    VARIANT_NAMES_20,
    eval_weights_numpy,
    load_canonical_card_ids,
    unpack_priors_22,
    unpack_weights_22,
)
from train_h2_valuenet import compute_r2


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_d3_eval_ref(
    d3_jsonl: Path,
    ckpt_pt: Path,
    weights_bin: Path,
    out_json: Path,
) -> dict[str, Any]:
    raw_lines = [ln for ln in d3_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in raw_lines]
    n = len(rows)

    batch = {
        "phi_v2_scalars": np.array([r["expected_inputs"]["phi_v2_scalars"] for r in rows], dtype=np.float32),
        "map_id": np.array([r["expected_inputs"]["map_id"] for r in rows], dtype=np.uint8),
        "variant_ids": np.array([r["expected_inputs"]["variant_ids"] for r in rows], dtype=np.uint8),
        "hand_cids": np.array([r["expected_inputs"]["hand_cids"] for r in rows], dtype=np.uint16),
        "zoo_cids": np.array([r["expected_inputs"]["zoo_cids"] for r in rows], dtype=np.uint16),
        "disp_cids": np.array([r["expected_inputs"]["disp_cids"] for r in rows], dtype=np.uint16),
        "disp_weights": np.array([r["expected_inputs"]["disp_weights"] for r in rows], dtype=np.float32),
        "proj_obj_cids": np.array([r["expected_inputs"]["proj_obj_cids"] for r in rows], dtype=np.uint16),
        "proj_obj_weights": np.array([r["expected_inputs"]["proj_obj_weights"] for r in rows], dtype=np.float32),
    }

    ckpt = torch.load(str(ckpt_pt), map_location="cpu", weights_only=False)
    fp32_params = ckpt["numpy_params"]
    w_raw = weights_bin.read_bytes()
    q_hdr, q_params = unpack_weights_22(w_raw)

    fw, fm, fvk = eval_weights_numpy({"mode_mask": q_hdr["mode_mask"]}, fp32_params, batch)
    qw, qm, qvk = eval_weights_numpy(q_hdr, q_params, batch)

    tw = np.array([float(r["teacher_v_obs"]["v_obs_win"]) for r in rows], dtype=np.float32)
    tm = np.array([float(r["teacher_v_obs"]["v_obs_mgn"]) for r in rows], dtype=np.float32)

    samples = []
    for i, r in enumerate(rows):
        samples.append(
            {
                "sample_id": int(r["sample_id"]),
                "deal_seed": int(r["deal_seed"]),
                "viewer": int(r["viewer"]),
                "frame_type": int(r["frame_type"]),
                "teacher_v_obs_win": float(tw[i]),
                "teacher_v_obs_mgn": float(tm[i]),
                "fp32_win": float(fw[i]),
                "fp32_mgn": float(fm[i]),
                "fp32_v_kernel": float(fvk[i]),
                "int8_win": float(qw[i]),
                "int8_mgn": float(qm[i]),
                "int8_v_kernel": float(qvk[i]),
            }
        )

    summary = {
        "n_states": n,
        "mode_mask": int(q_hdr["mode_mask"]),
        "weights_sha256": q_hdr["file_sha256"],
        "weights_payload_sha256": q_hdr["payload_sha256"],
        "d3_jsonl_sha256": sha256_bytes(d3_jsonl.read_bytes()),
        "max_d_win_int8_vs_fp32": round(float(np.max(np.abs(qw - fw))), 6),
        "max_d_mgn_int8_vs_fp32": round(float(np.max(np.abs(qm - fm))), 5),
        "max_d_vk_int8_vs_fp32": round(float(np.max(np.abs(qvk - fvk))), 5),
        "r2_win_int8_vs_teacher": round(compute_r2(qw, tw), 5),
        "r2_mgn_int8_vs_teacher": round(compute_r2(qm, tm), 5),
        "win_mae_int8_vs_teacher": round(float(np.mean(np.abs(qw - tw))), 5),
        "mgn_mae_int8_vs_teacher": round(float(np.mean(np.abs(qm - tm))), 4),
    }

    payload = {"schema_version": 1, "summary": summary, "samples": samples}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary


def summarize_priors_sanity(priors_bin: Path, priors_json: Path) -> dict[str, Any]:
    raw = priors_bin.read_bytes()
    hdr, tabs = unpack_priors_22(raw)
    ordered_ids, _ = load_canonical_card_ids()
    pj = json.loads(priors_json.read_text(encoding="utf-8"))
    mar2 = pj.get("T1_cards", {}).get("marine_2p", {})

    # Top/bottom cards by win_delta_played among zoo cards with played_total >= 50
    cards = tabs["cards"]  # [300, 12]
    scored_cards = []
    for idx in range(1, 300):
        cid = ordered_ids[idx - 1]
        rec = mar2.get(cid, {})
        pl = int(rec.get("played_total", 0))
        if pl >= 50:
            scored_cards.append(
                {
                    "card_id": cid,
                    "idx": idx,
                    "played": pl,
                    "keep_rate": round(float(cards[idx, 0]), 3),
                    "keep_vobs_d": round(float(cards[idx, 1]), 4),
                    "win_delta": round(float(cards[idx, 5]), 4),
                    "mgn_delta_vp": round(float(cards[idx, 6]), 2),
                    "mean_turn": round(float(cards[idx, 7]), 1),
                    "snap_rate": round(float(cards[idx, 8]), 3),
                }
            )
    scored_cards.sort(key=lambda r: r["win_delta"], reverse=True)

    # Top/bottom Action Draft variants averaged across 25 maps
    dvm = tabs["draft_map_val"]  # [20, 25, 2]
    var_rows = []
    for v in range(20):
        mean_w = float(np.mean(dvm[v, :, 0]))
        mean_m = float(np.mean(dvm[v, :, 1]))
        var_rows.append(
            {
                "variant": VARIANT_NAMES_20[v],
                "mean_win_delta": round(mean_w, 4),
                "mean_mgn_delta_vp": round(mean_m, 2),
                "best_map": MAP_GO_NAMES_25[int(np.argmax(dvm[v, :, 0]))],
                "worst_map": MAP_GO_NAMES_25[int(np.argmin(dvm[v, :, 0]))],
            }
        )
    var_rows.sort(key=lambda r: r["mean_win_delta"], reverse=True)

    # Sample 25-map first-upgrade top pick & avg turns
    maps = tabs["maps"]  # [25, 24]
    map_rows = []
    for m in range(25):
        u1 = maps[m, 0:5]
        u2 = maps[m, 5:10]
        map_rows.append(
            {
                "map_id": m,
                "go": MAP_GO_NAMES_25[m],
                "rust": MAP_RUST_NAMES_25[m],
                "top_upg1": f"{ACTION_NAMES_5[int(np.argmax(u1))]}({float(np.max(u1)):.2f})",
                "top_upg2": f"{ACTION_NAMES_5[int(np.argmax(u2))]}({float(np.max(u2)):.2f})",
                "turns_2p": round(float(maps[m, 16]), 1),
                "win_vp_2p": round(float(maps[m, 19]), 1),
                "full_cover": round(float(maps[m, 15]), 3),
            }
        )

    # T4 2p_marine 8-bucket tempo & DeltaOpp curve
    t4_2p = tabs["tempo"][0]  # [8, 6]
    tempo_rows = [
        {
            "bucket": b,
            "dv_money": round(float(t4_2p[b, 0]), 3),
            "dv_income": round(float(t4_2p[b, 1]), 3),
            "dv_x": round(float(t4_2p[b, 2]), 3),
            "rem_breaks": round(float(t4_2p[b, 3]), 2),
            "rem_turns": round(float(t4_2p[b, 4]), 2),
            "delta_opp_vp": round(float(t4_2p[b, 5]), 2),
        }
        for b in range(8)
    ]

    return {
        "priors_sha256": hdr["file_sha256"],
        "mode_mask": f"0x{hdr['mode_mask']:03x}",
        "active_zoo_cards_ge50": len(scored_cards),
        "top_10_cards": scored_cards[:10],
        "bottom_10_cards": scored_cards[-10:],
        "top_5_draft_variants": var_rows[:5],
        "bottom_5_draft_variants": var_rows[-5:],
        "maps_25_summary": map_rows,
        "tempo_2p_marine_8buckets": tempo_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export D3/D6 golden eval reference JSON & priors sanity report.")
    ap.add_argument("--d3-jsonl", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--weights-bin", type=str, required=True)
    ap.add_argument("--priors-bin", type=str, required=True)
    ap.add_argument("--priors-json", type=str, required=True)
    ap.add_argument("--out-ref", type=str, required=True)
    ap.add_argument("--out-priors-sanity", type=str, default="")
    args = ap.parse_args()

    d3_sum = build_d3_eval_ref(
        Path(args.d3_jsonl),
        Path(args.ckpt),
        Path(args.weights_bin),
        Path(args.out_ref),
    )
    print("[D3_EVAL_REF DONE]", json.dumps(d3_sum))
    p_sanity = summarize_priors_sanity(Path(args.priors_bin), Path(args.priors_json))
    if args.out_priors_sanity:
        Path(args.out_priors_sanity).write_text(json.dumps(p_sanity, indent=2), encoding="utf-8")
    print("[PRIORS_SANITY top5 cards]", json.dumps(p_sanity["top_10_cards"][:5]))
    print("[PRIORS_SANITY bottom5 cards]", json.dumps(p_sanity["bottom_10_cards"][-5:]))
    print("[PRIORS_SANITY top5 variants]", json.dumps(p_sanity["top_5_draft_variants"]))
    print("[PRIORS_SANITY tempo_2p_marine]", json.dumps(p_sanity["tempo_2p_marine_8buckets"]))


if __name__ == "__main__":
    main()
