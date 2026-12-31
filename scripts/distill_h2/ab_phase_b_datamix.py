#!/usr/bin/env python3
"""Phase B Stage A: Clean 10-epoch head-to-head Data-Mix A/B (Pure D4 2.02M vs D4+D1 2.68M, pure CPU)."""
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

from phase_b_audit import full_phase_b_audit, merge_d4_and_d1
from quantize_export import export_quantized_weights
from schema import MODE_MASK_ALL_PHASE_B, eval_weights_numpy, unpack_weights_22
from train_h2_valuenet import load_npz_files, train_h2_valuenet

EXP_B = Path(r"f:\ark nova ai\exports\h2_phase_b_u22") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_b_u22")
EXP_A = Path(r"f:\ark nova ai\exports\h2_phase_a_180b") if os.name == "nt" else Path("/mnt/f/ark nova ai/exports/h2_phase_a_180b")
OUT_B = Path(__file__).resolve().parent / "out_phase_b_u22"


def mask_terminal_groups(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(d)
    gid = d["root_group_id"].copy()
    gid[d["phi_v2_scalars"][:, 10] > 0.5] = -1
    out["root_group_id"] = gid
    return out


def run_candidate(
    name: str,
    tr_data: dict[str, np.ndarray],
    d4_val: dict[str, np.ndarray],
    d1_val: dict[str, np.ndarray],
    *,
    seed: int,
) -> tuple[dict, dict]:
    tr_nt = mask_terminal_groups(tr_data)
    print(f"\n================ {name} (rows={len(tr_nt['n_players']):,}) ================", flush=True)
    model, rep = train_h2_valuenet(
        tr_nt,
        d4_val,
        validate_inputs=False,
        num_threads=14,
        epochs=10,
        stage1_epochs=3,
        batch_size=2048,
        lr=2.5e-3,
        lr_min=8e-5,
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
        ema_decay=0.994,
        max_weight_abs=0.22,
        grad_clip=5.0,
        seed=seed,
    )
    ckpt = {
        "arch": "h2_valuenet_v1",
        "mode_mask": MODE_MASK_ALL_PHASE_B,
        "teacher_sha256": "893b8c8617faba773ff6e42b24013c35d92f643c2e6276fa48f0d35f9a82e60e",
        "provenance": f"arkos-2.2-u22-phase-b-ab-{name}",
        "state_dict": model.state_dict(),
        "numpy_params": model.export_numpy_params(),
        "report": rep,
    }
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "w.bin"
        w_sum = export_quantized_weights(
            ckpt, wp, val_data=d4_val, calib_data=tr_data, max_allowed_delta_win=0.05
        )
        w_bytes = wp.read_bytes()
        # Exact Int8 vs FP32 mean/p99/max |d_mgn| on D4-Val
        hdr, qp = unpack_weights_22(w_bytes)
        fw, fm, _ = eval_weights_numpy({"mode_mask": MODE_MASK_ALL_PHASE_B}, ckpt["numpy_params"], d4_val)
        qw, qm, _ = eval_weights_numpy(hdr, qp, d4_val)
        dm = np.abs(qm - fm)
        audit = full_phase_b_audit(name, w_bytes, d4_val, d1_val)
        audit["gptq"] = {
            "max_dw": w_sum["quant_max_delta_win"],
            "p99_dw": w_sum["quant_p99_delta_win"],
            "mean_dw": w_sum["quant_mean_delta_win"],
            "max_dmgn": round(float(dm.max()), 4),
            "p99_dmgn": round(float(np.percentile(dm, 99)), 4),
            "mean_dmgn": round(float(dm.mean()), 4),
        }
    return ckpt, audit


def main() -> None:
    OUT_B.mkdir(parents=True, exist_ok=True)
    d4_tr = load_npz_files([EXP_B / "a22_u22_vobs_frames_allmodes_train.npz"])
    d4_va = load_npz_files([EXP_B / "a22_u22_vobs_frames_allmodes_val.npz"])
    d1_tr = load_npz_files([EXP_A / "a22_180b_vobs_frames_2p_train.npz"])
    d1_va = load_npz_files([EXP_A / "a22_180b_vobs_frames_2p_val.npz"])

    d4_d1_tr = merge_d4_and_d1(d4_tr, d1_tr)
    print(f"[DATA] Pure D4={len(d4_tr['n_players']):,} rows | D4+D1={len(d4_d1_tr['n_players']):,} rows", flush=True)

    _, res_d4 = run_candidate("pure_d4", d4_tr, d4_va, d1_va, seed=9001)
    _, res_mix = run_candidate("d4_plus_d1", d4_d1_tr, d4_va, d1_va, seed=9001)

    summary = {"pure_d4": res_d4, "d4_plus_d1": res_mix}
    (OUT_B / "ab_datamix_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ DATA-MIX A/B SUMMARY ================", flush=True)
    for k in ("d4_all", "2p_marine_std", "2p_base", "2p_peaceful", "3p_marine", "3p_base", "4p_marine", "4p_base"):
        a = res_d4["d4_by_mode"][k]
        b = res_mix["d4_by_mode"][k]
        print(
            f"  {k:15s} | PureD4: R2_dm={a.get('r2_delta_mgn_nt')} ft0={a.get('ft0_argmax_policy')} sk={a.get('sk_argmax_policy')} ECE={a.get('ece_mc')} "
            f"| D4+D1: R2_dm={b.get('r2_delta_mgn_nt')} ft0={b.get('ft0_argmax_policy')} sk={b.get('sk_argmax_policy')} ECE={b.get('ece_mc')}",
            flush=True,
        )
    a1 = res_d4["d1_180b_2p_val"]
    b1 = res_mix["d1_180b_2p_val"]
    print(
        f"  {'D1_180B_2P_Val':15s} | PureD4: R2_dm={a1.get('r2_delta_mgn_nt')} ft0={a1.get('ft0_argmax_policy')} sk={a1.get('sk_argmax_policy')} ECE={a1.get('ece_mc')} "
        f"| D4+D1: R2_dm={b1.get('r2_delta_mgn_nt')} ft0={b1.get('ft0_argmax_policy')} sk={b1.get('sk_argmax_policy')} ECE={b1.get('ece_mc')}",
        flush=True,
    )
    print("  GPTQ PureD4:", res_d4["gptq"], "| GPTQ D4+D1:", res_mix["gptq"], flush=True)
    for m_k in ("2p_marine", "2p_base", "3p_marine", "4p_marine"):
        ca = res_d4["counterfactuals_4modes"][m_k]
        cb = res_mix["counterfactuals_4modes"][m_k]
        print(
            f"  CF {m_k:10s} | PureD4: span={ca['mgn_map_span_vp']}/{ca['win_map_span_vp']} mon80={ca['mon_80_180']} ic+={ca['icons_pos_count']}/16 finB={ca['final_trig_10_behind']} rd={ca['round_16_per_break']} "
            f"| D4+D1: span={cb['mgn_map_span_vp']}/{cb['win_map_span_vp']} mon80={cb['mon_80_180']} ic+={cb['icons_pos_count']}/16 finB={cb['final_trig_10_behind']} rd={cb['round_16_per_break']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
