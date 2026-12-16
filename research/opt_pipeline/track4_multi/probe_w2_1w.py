#!/usr/bin/env python3
"""Track #4 Tier 1 Forced-Candidate `W2@1w` Probe (`probe_w2_1w.py`).

Tests whether taking the 2nd worker (`ActionKey::Worker`) instead of an action upgrade at
`Frame::UpgradeOrWorker` with `workers == 1` has genuine search-backed upside on `plan2a` / `plan6a`
WITHOUT any training, using `MacroSearch v4.2` (`force_uow_worker_probe=True`, `K_worlds=16`,
`horizon_turns=16`, 0-bit Zero-Leak `use_public_info_v2=True`, zero-copy packed inference).

Tier 2 Trigger Rule (`TRACK4_MULTI_ARCHETYPE_SPEC.md` §1.4):
  - `delta_q = worker_q - best_upgrade_q` is in `v_leaf ∈ [-1, +1]` units (~16 VP per 1.0 v_leaf,
    so `+0.031 ≈ +0.5 VP`, `+0.062 ≈ +1.0 VP`, `-0.125 ≈ -2.0 VP`).
  - Recommend Tier 2 100M `--forbid-uow-upgrade-at-1w` pilot ONLY if:
      `frac(delta_q > +0.031) >= 15%` OR `mean(delta_q) > -0.125`.

Safety Guardrails:
  - Strictly Dev `20261300+` seeds ONLY — refuses reserved holdout seeds `20261209/20261219/20262000`.
  - Respects isolated `/content/research_opt/pylibs` `PYTHONPATH` without hijacking `sys.path[0]`.
  - JSON emitted strictly with `allow_nan=False`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
for _cand in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_REPO),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

from python.ppo.eval_ladder import load_any_model
from python.search.run_macro_bench import run_macro_h2h

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
RESERVED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (20261209, 20261219),  # legacy holdout 20261209
    (20261219, 20261300),  # legacy holdout 20261219 (strictly < Dev 20261300)
    (20262000, 20262400),  # blind holdout 20262000 (400-deal reserved block)
)
MAP_SEED_STRIDE = 200
EST_VP_PER_VLEAF = 16.0  # Calibration factor: 1.0 v_leaf (~50% WR swing) ≈ 16 VP margin
THRESH_VP05_Q = 0.5 / EST_VP_PER_VLEAF   # +0.03125
THRESH_VP10_Q = 1.0 / EST_VP_PER_VLEAF   # +0.06250
THRESH_MEAN_M2VP_Q = -2.0 / EST_VP_PER_VLEAF  # -0.12500


def _assert_safe_seed(
    seed_base: int,
    deals_per_map: int,
    n_maps: int = 1,
    map_stride: int = MAP_SEED_STRIDE,
) -> None:
    dpm = max(1, int(deals_per_map))
    stride = max(int(map_stride), dpm)
    for m_idx in range(max(1, int(n_maps))):
        m_lo = int(seed_base) + m_idx * stride
        m_hi = m_lo + dpm
        for r_lo, r_hi in RESERVED_SEED_RANGES:
            if not (m_hi <= r_lo or m_lo >= r_hi):
                raise RuntimeError(
                    f"SAFETY ABORT: map_idx={m_idx} seed slice [{m_lo}, {m_hi}) overlaps "
                    f"reserved holdout range [{r_lo}, {r_hi})!"
                )


def _summarize_probes(probes: list[dict[str, Any]]) -> dict[str, Any]:
    if not probes:
        return {
            "count": 0,
            "mean_delta_q": 0.0,
            "se_delta_q": 0.0,
            "median_delta_q": 0.0,
            "p75_delta_q": 0.0,
            "p90_delta_q": 0.0,
            "max_delta_q": 0.0,
            "mean_est_delta_vp": 0.0,
            "frac_delta_q_pos": 0.0,
            "frac_delta_q_gt_vp05": 0.0,
            "frac_delta_q_gt_vp10": 0.0,
            "worker_override_count": 0,
            "mean_worker_prior": 0.0,
            "mean_best_upgrade_prior": 0.0,
            "mean_turn": 0.0,
        }
    dq = np.array([float(p["delta_q"]) for p in probes], dtype=np.float64)
    wp = np.array([float(p["worker_prior"]) for p in probes], dtype=np.float64)
    up = np.array([float(p["best_upgrade_prior"]) for p in probes], dtype=np.float64)
    tn = np.array([float(p["turn"]) for p in probes], dtype=np.float64)
    n = int(dq.size)
    mean_dq = float(np.mean(dq))
    se_dq = float(np.std(dq, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "count": n,
        "mean_delta_q": round(mean_dq, 5),
        "se_delta_q": round(se_dq, 5),
        "median_delta_q": round(float(np.median(dq)), 5),
        "p75_delta_q": round(float(np.percentile(dq, 75)), 5),
        "p90_delta_q": round(float(np.percentile(dq, 90)), 5),
        "max_delta_q": round(float(np.max(dq)), 5),
        "mean_est_delta_vp": round(mean_dq * EST_VP_PER_VLEAF, 3),
        "frac_delta_q_pos": round(float(np.mean(dq > 0.0)), 4),
        "frac_delta_q_gt_vp05": round(float(np.mean(dq > THRESH_VP05_Q)), 4),
        "frac_delta_q_gt_vp10": round(float(np.mean(dq > THRESH_VP10_Q)), 4),
        "worker_override_count": int(np.sum(dq > 0.0)),
        "mean_worker_prior": round(float(np.mean(wp)), 5),
        "mean_best_upgrade_prior": round(float(np.mean(up)), 5),
        "mean_turn": round(float(np.mean(tn)), 2),
    }


def _build_probe_spec(
    *,
    k_worlds: int,
    horizon_turns: int,
    probe_mode: str,
    terminal_anchor_mode: int = 0,
) -> dict[str, Any]:
    """Build MacroConfig dict with `force_uow_worker_probe=True` and packed Zero-Leak v2."""
    base: dict[str, Any] = {
        "kind": "macro",
        "num_worlds": int(k_worlds),
        "horizon_turns": int(horizon_turns),
        "max_rollout_steps": 240,
        "max_cands": 4,
        "opening_worlds": min(8, int(k_worlds)),
        "opening_horizon_turns": 12,
        "opening_max_cands": 4,
        "endgame_vp_thresh": -22,
        "endgame_worlds": min(8, int(k_worlds)),
        "endgame_horizon_turns": 99,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "endgame_proj_blend": 0.0,
        "halving_first_worlds": 0,
        "rollout_temp": 0.0,
        "term_mgn_w": 0.15,
        "belief_final_beta": 0.0,
        "expand_turn_macros": 2,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.70,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "me_next_cands": 0,
        "me_next_p_thresh": 0.80,
        "me_max_w": 0.75,
        "verify_extra_worlds": 0,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 2.2,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 1.9,
        "terminal_anchor_mode": int(terminal_anchor_mode),
        "use_public_info_v2": True,
        "use_packed_obs": True,
        "force_uow_worker_probe": True,
    }
    if probe_mode == "uow_only":
        # Fast targeted mode: only search forced `W2@1w` frames (+ openings), greedy elsewhere!
        base["skip_p1_thresh"] = 0.0
        base["turn_skip_p1_thresh"] = 0.0
        base["endgame_skip_p1_thresh"] = 0.0
        base["expand_turn_macros"] = 0
        base["opp_reply_cands"] = 0
        base["opening_worlds"] = 2
        base["opening_max_cands"] = 2
    else:
        base["skip_p1_thresh"] = 0.975
        base["turn_skip_p1_thresh"] = 0.988
        base["endgame_skip_p1_thresh"] = 0.992
    return base


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #4 Tier 1 Forced-Candidate W2@1w Probe.")
    ap.add_argument("--ckpt", type=str, required=True, help="Checkpoint path (e.g. /ema_3000M.pt)")
    ap.add_argument("--maps", type=str, default="plan2a,plan6a", help="Comma-separated maps to probe")
    ap.add_argument("--deals-per-map", type=int, default=50, help="Paired deals per map (50 => 100g/map)")
    ap.add_argument("--seed-base", type=int, default=20261300, help="Dev seed base (NEVER reserved holdout!)")
    ap.add_argument("--k-worlds", type=int, default=16, help="Paired-CRN determinizations per W2@1w probe")
    ap.add_argument("--horizon-turns", type=int, default=16, help="Rollout horizon turns per probe branch")
    ap.add_argument("--probe-mode", type=str, default="macro", choices=["macro", "uow_only"])
    ap.add_argument("--terminal-anchor-mode", type=int, default=0, choices=[0, 1, 2], help="MacroSearch terminal_anchor_mode (match locked G2d mode)")
    ap.add_argument("--obs-value", type=str, default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument(
        "--cuda-graph-policy",
        action="store_true",
        default=False,
        help="Opt-in T1-1 static-bucketed CUDA Graphs for PolicyOnly inference (~1.5x speedup; default OFF).",
    )
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    assert maps, "Must provide at least one map in --maps!"
    map_stride = max(MAP_SEED_STRIDE, int(args.deals_per_map))
    _assert_safe_seed(args.seed_base, args.deals_per_map, len(maps), map_stride=map_stride)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    model, kind, _ = load_any_model(args.ckpt, device, use_ema=True)
    model.eval()
    has_obs = bool(getattr(model, "use_obs_value", False) and getattr(model, "obs_value_trunk", None) is not None)
    if args.obs_value == "on":
        use_obs_val = True
    elif args.obs_value == "off":
        use_obs_val = False
    else:
        use_obs_val = has_obs

    spec_a = _build_probe_spec(
        k_worlds=args.k_worlds,
        horizon_turns=args.horizon_turns,
        probe_mode=args.probe_mode,
        terminal_anchor_mode=args.terminal_anchor_mode,
    )
    spec_b = {"kind": "greedy", "use_packed_obs": True}

    t0 = time.perf_counter()
    all_probes: list[dict[str, Any]] = []
    by_map_h2h: dict[str, Any] = {}
    by_map_probes: dict[str, Any] = {}

    for m_idx, m_name in enumerate(maps):
        m_seed = int(args.seed_base) + m_idx * map_stride
        print(
            f"\n[W2@1w PROBE] map={m_name} | deals={args.deals_per_map} ({2*args.deals_per_map}g) | "
            f"seed_base={m_seed} | mode={args.probe_mode} | K={args.k_worlds} H={args.horizon_turns} "
            f"| obs_val={use_obs_val} | cuda_graph={bool(args.cuda_graph_policy)}",
            flush=True,
        )
        res = run_macro_h2h(
            f"W2_probe_{m_name}",
            model,
            kind,
            model,
            kind,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_deals=args.deals_per_map,
            seed_base=m_seed,
            num_threads=args.threads,
            max_batch_size=args.max_batch_size,
            a_obs_value=use_obs_val,
            b_obs_value=False,
            map_pool=[m_name],
            use_packed_obs=True,
            use_bf16=use_bf16,
            cuda_graph_policy=bool(args.cuda_graph_policy),
        )
        probes_m = list((res.get("telemetry") or {}).get("uow_1w_probes") or [])
        all_probes.extend(probes_m)
        by_map_probes[m_name] = _summarize_probes(probes_m)
        by_map_h2h[m_name] = {
            "games": res.get("n_games", 2 * args.deals_per_map),
            "win_rate": res.get("win_rate"),
            "paired_vp": res.get("paired_vp"),
            "failed": res.get("failed", 0),
            "truncated": res.get("truncated", 0),
            "elapsed_s": res.get("elapsed_s"),
        }
        print(f"  [W2@1w {m_name}] {by_map_probes[m_name]}", flush=True)

    overall = _summarize_probes(all_probes)
    by_upg_kind: dict[str, list[dict[str, Any]]] = {}
    for p in all_probes:
        by_upg_kind.setdefault(str(p.get("best_upgrade_kind", "unknown")), []).append(p)
    by_upg_summary = {k: _summarize_probes(v) for k, v in sorted(by_upg_kind.items())}

    tier2_triggered = bool(
        overall["count"] >= 20
        and (
            overall["frac_delta_q_gt_vp05"] >= 0.15
            or overall["mean_delta_q"] > THRESH_MEAN_M2VP_Q
        )
    )
    verdict = "TRIGGER_TIER2_100M_PILOT" if tier2_triggered else "SKIP_TIER2_STAY_WITH_UPGRADES"
    elapsed_s = round(time.perf_counter() - t0, 2)

    out_payload: dict[str, Any] = {
        "probe": "w2_1w_tier1",
        "ckpt": str(args.ckpt),
        "maps": maps,
        "deals_per_map": int(args.deals_per_map),
        "seed_base": int(args.seed_base),
        "map_seed_stride": int(map_stride),
        "cuda_graph_policy": bool(args.cuda_graph_policy),
        "probe_mode": args.probe_mode,
        "terminal_anchor_mode": int(args.terminal_anchor_mode),
        "k_worlds": int(args.k_worlds),
        "horizon_turns": int(args.horizon_turns),
        "use_obs_value": bool(use_obs_val),
        "est_vp_per_vleaf": EST_VP_PER_VLEAF,
        "verdict": verdict,
        "tier2_triggered": tier2_triggered,
        "overall": overall,
        "by_map": by_map_probes,
        "by_best_upgrade_kind": by_upg_summary,
        "h2h_sanity": by_map_h2h,
        "elapsed_s": elapsed_s,
        "probes": all_probes,
    }

    out_path: Path | None = None
    if args.out_json.strip():
        out_path = Path(args.out_json)
    elif args.out_dir.strip():
        out_path = Path(args.out_dir) / "w2_probe_summary.json"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_payload, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\n[W2@1w SAVED] {out_path}", flush=True)

    print(
        f"[W2@1w SUMMARY] n_probes={overall['count']} | mean_dQ={overall['mean_delta_q']:+.4f} "
        f"(~{overall['mean_est_delta_vp']:+.2f} VP) | >+0.5VP={overall['frac_delta_q_gt_vp05']*100:.1f}% | "
        f">+1.0VP={overall['frac_delta_q_gt_vp10']*100:.1f}% | overrides={overall['worker_override_count']} | "
        f"VERDICT={verdict} ({elapsed_s:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
