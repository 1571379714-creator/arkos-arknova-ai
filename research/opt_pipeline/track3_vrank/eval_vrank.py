#!/usr/bin/env python3
"""Track #3 (`Vrank-M4`) Online Search Gate Evaluator (Gate T3-2 Dev & One-Shot Gate T3-3 Holdout).

Runs single-checkpoint A/B (`apply_vrank_a=True` vs `apply_vrank_b=False`) under `MacroSearch v4.2
Gen4_Titan` (`use_packed_obs=True`, `use_public_info_v2=True`) with zero duplicate GPU memory,
optional 20-deal `Vrank_obs` sanity check, close-game `|VP| <= 5` diagnostics (`#72`), and strict
Iron Law #5 Go/No-Go reporting (`Paired VP >= +2.0`, `p < 0.05`, `fail=0, trunc=0`, GPU latency
ratio `<= 1.03x`).

Sacred Holdout protection: refuses `seed_base` in `{20261209, 20261219, 20262000}` unless
`--allow-holdout` is explicitly passed!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

_THIS_FILE = Path(__file__).resolve()
for _candidate in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_FILE.parents[2] / "arknova-rs"),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

from python.ppo.eval_ladder import load_any_model
from python.search.run_macro_bench import run_macro_h2h

SACRED_HOLDOUT_SEEDS = frozenset({20261209, 20261219, 20262000})
ALL_10_MAPS = [
    "map0", "plana", "plan1a", "plan2a", "plan3a",
    "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
]


def _gen4_titan_v42_spec(terminal_anchor_mode: int, v18_housing: bool = True) -> dict[str, Any]:
    """Exact `MacroSearch v4.2 Gen4_Titan` champion preset verbatim from `verify_track1.py:48-90`."""
    return {
        "kind": "macro",
        "v18_housing": bool(v18_housing),
        "privileged": True,
        "num_worlds": 24,
        "horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_worlds": 48,
        "opening_horizon_turns": 14,
        "opening_max_cands": 14,
        "endgame_vp_thresh": -22,
        "endgame_worlds": 48,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.975,
        "turn_skip_p1_thresh": 0.988,
        "endgame_skip_p1_thresh": 0.992,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "endgame_proj_blend": 0.0,
        "halving_first_worlds": 0,
        "rollout_temp": 0.0,
        "term_mgn_w": 0.15,
        "belief_final_beta": 0.0,
        "expand_turn_macros": 3,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.7,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "me_next_cands": 2,
        "me_next_p_thresh": 0.8,
        "me_max_w": 0.75,
        "verify_extra_worlds": 40,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 2.2,
        "verify_stage3_worlds": 64,
        "verify_stage3_t_thresh": 1.9,
        "terminal_anchor_mode": int(terminal_anchor_mode),
        "use_public_info_v2": True,
    }


def _close_game_diagnostics(per_game_margins: list[list[Any]]) -> dict[str, Any]:
    if not per_game_margins:
        return {}
    close = [g for g in per_game_margins if g[5] != "truncated" and abs(int(g[3]) - int(g[4])) <= 5]
    blow = [g for g in per_game_margins if g[5] != "truncated" and abs(int(g[3]) - int(g[4])) >= 15]
    cw = sum(1 for g in close if g[5] == "win")
    cl = sum(1 for g in close if g[5] == "loss")
    ct = sum(1 for g in close if g[5] == "tie")
    bw = sum(1 for g in blow if g[5] == "win")
    bl = sum(1 for g in blow if g[5] == "loss")
    return {
        "close_le5_games": len(close),
        "close_le5_wlt": [cw, cl, ct],
        "close_le5_wr": round((cw + 0.5 * ct) / max(1, len(close)), 4),
        "blowout_ge15_games": len(blow),
        "blowout_ge15_wl": [bw, bl],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #3 Vrank-M4 online search Gate T3-2 / T3-3 evaluator.")
    ap.add_argument("--vrank-ckpt", type=str, required=True, help="Unified Vrank-M4 checkpoint.")
    ap.add_argument("--base-ckpt", type=str, default=None, help="Optional separate base M4 3B checkpoint (default: single-ckpt toggle).")
    ap.add_argument("--out-json", type=Path, required=True, help="Output JSON report path.")
    ap.add_argument("--seed-base", type=int, default=20261300)
    ap.add_argument("--n-deals", type=int, default=50, help="Paired deals (50 deals = 100g).")
    ap.add_argument("--terminal-anchor-mode", type=int, default=1, choices=(0, 1))
    ap.add_argument("--map-pool", type=str, default="10maps")
    ap.add_argument("--num-threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--run-vobs-sanity", action="store_true", default=False)
    ap.add_argument("--vobs-deals", type=int, default=20)
    ap.add_argument("--allow-holdout", action="store_true", default=False)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    args = ap.parse_args()

    if args.seed_base in SACRED_HOLDOUT_SEEDS and not args.allow_holdout:
        raise ValueError(
            f"SACRED HOLDOUT GUARD: seed_base={args.seed_base} is a Holdout seed! "
            "Pass --allow-holdout ONLY for the single-shot Gate T3-3 promotion check after Gate T3-2 PASS."
        )

    maps = ALL_10_MAPS if args.map_pool.strip().lower() in ("10maps", "all10", "all") else [
        m.strip() for m in args.map_pool.split(",") if m.strip()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, kind_a, _ = load_any_model(args.vrank_ckpt, device, use_ema=True)
    if args.base_ckpt:
        model_b, kind_b, _ = load_any_model(args.base_ckpt, device, use_ema=True)
        apply_b: bool | None = None
    else:
        model_b, kind_b = model_a, kind_a
        apply_b = False

    enc_ver = int(getattr(model_a, "encoder_version", 18))
    spec = _gen4_titan_v42_spec(args.terminal_anchor_mode, v18_housing=(enc_ver >= 18))

    res_world = run_macro_h2h(
        f"Vrank-M4_vs_Base_m{args.terminal_anchor_mode}_seed{args.seed_base}",
        model_a, kind_a, model_b, kind_b, device,
        spec_a=spec, spec_b=spec,
        n_deals=int(args.n_deals),
        seed_base=int(args.seed_base),
        num_threads=int(args.num_threads),
        max_batch_size=int(args.max_batch_size),
        a_obs_value=False, b_obs_value=False,
        map_pool=maps,
        use_packed_obs=True,
        use_bf16=bool(args.bf16),
        apply_vrank_a=True,
        apply_vrank_b=apply_b,
        cuda_graph_policy=bool(args.cuda_graph_policy),
    )
    res_world["close_game_diag"] = _close_game_diagnostics(res_world.get("per_game_margins", []))
    gpu_lat_ratio = round(
        float(res_world.get("a_gpu_s", 0.0)) / max(1e-6, float(res_world.get("b_gpu_s", 1.0))), 4
    )
    res_world["gpu_latency_ratio_a_over_b"] = gpu_lat_ratio

    p_val = float(res_world.get("p_vp", res_world.get("p_value", 1.0)))
    vp_mean = float(res_world.get("paired_vp", 0.0))
    trunc_cnt = int(res_world.get("truncated", 0))
    fail_cnt = int(res_world.get("failed", 0))

    gate_t3_2_pass = (
        vp_mean >= 2.0
        and p_val < 0.05
        and trunc_cnt == 0
        and fail_cnt == 0
        and gpu_lat_ratio <= 1.03
    )
    gate_t3_3_pass = (
        vp_mean > 1.5
        and p_val < 0.05
        and trunc_cnt == 0
        and fail_cnt == 0
    )

    out: dict[str, Any] = {
        "vrank_ckpt": args.vrank_ckpt,
        "base_ckpt": args.base_ckpt or f"{args.vrank_ckpt} (apply_vrank=False)",
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "terminal_anchor_mode": int(args.terminal_anchor_mode),
        "cuda_graph_policy": bool(args.cuda_graph_policy),
        "world_h2h": res_world,
        "gate_t3_2_pass": bool(gate_t3_2_pass),
        "gate_t3_3_pass": bool(gate_t3_3_pass),
    }

    if args.run_vobs_sanity and getattr(model_a, "use_obs_value", False):
        res_obs = run_macro_h2h(
            f"VrankObs_vs_BaseObs_m{args.terminal_anchor_mode}_seed{args.seed_base}",
            model_a, kind_a, model_b, kind_b, device,
            spec_a=spec, spec_b=spec,
            n_deals=int(args.vobs_deals),
            seed_base=int(args.seed_base),
            num_threads=int(args.num_threads),
            max_batch_size=int(args.max_batch_size),
            a_obs_value=True, b_obs_value=True,
            map_pool=maps,
            use_packed_obs=True,
            use_bf16=bool(args.bf16),
            apply_vrank_a=True,
            apply_vrank_b=apply_b,
            cuda_graph_policy=bool(args.cuda_graph_policy),
        )
        res_obs["close_game_diag"] = _close_game_diagnostics(res_obs.get("per_game_margins", []))
        out["vobs_sanity"] = res_obs

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[EVAL VRANK] VP={vp_mean:+.2f} p={p_val:.4f} gpu_ratio={gpu_lat_ratio:.3f}x "
        f"trunc={trunc_cnt} fail={fail_cnt} "
        f"T3-2={'PASS' if gate_t3_2_pass else 'FAIL'} -> {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
