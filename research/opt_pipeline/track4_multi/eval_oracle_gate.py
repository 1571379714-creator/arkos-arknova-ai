#!/usr/bin/env python3
"""Track #4 Hard Dev `20261300` Split-Determinization Oracle Gate (`eval_oracle_gate.py`).

Implements the exact leak-free Split-Determinization Paired-CRN Portfolio Gate from
`TRACK4_MULTI_ARCHETYPE_SPEC.md` §2:
  1. Primary Split-Det Portfolio Gate (`OpeningDetEvalRunner`, `mode="setup_keep"`,
     `split_sel_eval=True`, `include_true_deal=True`, `k_det=8` -> `K_sel=8` + `K_eval=8` + `true`):
       - Advances `ActionDraft` (and Seat 0 `SetupKeep` for Seat 1) with neutral `E_B` (`model_id=0`).
       - Selects `a*(d, s) = E_S` strictly on `split_tag==0` (`K_sel`) iff `ΔEV_sel > +1.0 VP`.
       - Scores portfolio `{E_B, E_S}` vs `E_B` strictly on DISJOINT `split_tag==1` (`K_eval`)
         AND `split_tag==2` (true un-determinized deal `d`), reporting deal-clustered `ΔVP ± SE (t, p)`
         and `WR [95% CI]` with ZERO winner's curse / hindsight draw leakage.
  2. Companion Full Step-0 Standalone H2H (`mode="full_step0"`, `k_det=0`, `include_true_deal=True`):
       - Transparently measures `ActionDraft`-inclusive `E_S` vs `E_B` standalone WR & paired VP.
  3. Unmasked `E_S` Retention Check (`set_forbid_upgrade_actions(())`):
       - Verifies `E_S` organically retains `>= 70%` `Sponsors II` without the mask (no Sprint 4A snap-back).
  4. Optional `MacroSearch v4.2` Survival Cross-Check (`--run-search-crosscheck`, `80g` on top 20
     `E_S`-selected + top 20 `E_B`-selected deals) confirming portfolio gain survives search.

Hard 3-Band Verdict (`TRACK4_MULTI_ARCHETYPE_SPEC.md` §2.3):
  - `GO_TO_STAGE_B`    : `delta_vp_port >= +1.5 VP` (`p < 0.05` on `K_eval`, `true_deal_delta_vp > 0`),
                         `spon_win_frac >= 0.20` (`ΔEV_sel > +2.5 VP`), `standalone_es_wr >= 0.40`,
                         and `unmasked_up_sponsors >= 0.70`.
  - `HARD_STOP`        : `delta_vp_port < +0.5 VP` OR `standalone_es_wr < 0.40`.
  - `CONDITIONAL_PIVOT`: otherwise (`+0.5 <= delta_vp_port < +1.5 VP` or secondary gate miss).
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
    str(Path(__file__).resolve().parent),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import arknova_rs
from arknova.rl import encode
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import load_any_model
from python.ppo.model_ppo import sample_gumbel_max
from python.ppo.train_ppo import parse_map_pool_arg

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
WORD_ACTION_DRAFT = int(encode.WORD_INDEX.get("action_draft", -1))


def _assert_safe_seed(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals))
    for rs in RESERVED_SEEDS:
        if lo <= rs <= hi or lo == rs:
            raise RuntimeError(f"SAFETY ABORT: seed range [{lo}, {hi}] touches reserved holdout seed {rs}!")


def _two_sided_p(t_stat: float) -> float:
    return float(math.erfc(abs(float(t_stat)) / math.sqrt(2.0)))


def _wilson_ci95(wins: float, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = max(0.0, min(1.0, float(wins) / float(n)))
    z = 1.959963984540054
    z2 = z * z
    den = 1.0 + z2 / n
    cen = (p + z2 / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / den
    return [round(max(0.0, cen - rad), 4), round(min(1.0, cen + rad), 4)]


def _paired_deal_stats(deal_vals: list[float]) -> dict[str, float]:
    n = len(deal_vals)
    if n == 0:
        return {"n_deals": 0, "mean": 0.0, "se": 0.0, "t": 0.0, "p": 1.0}
    arr = np.asarray(deal_vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if n > 1:
        se = float(np.std(arr, ddof=1) / math.sqrt(n))
        t_val = (mean / se) if se > 1e-12 else (0.0 if abs(mean) < 1e-12 else math.copysign(99.0, mean))
    else:
        se = 0.0
        t_val = 0.0
    return {
        "n_deals": n,
        "mean": round(mean, 4),
        "se": round(se, 4),
        "t": round(t_val, 3),
        "p": round(_two_sided_p(t_val), 6),
    }


def run_opening_det_batched(
    runner: Any,
    models_by_id: dict[int, Any],
    device: torch.device,
    *,
    encoder_version: int = 18,
    max_batch_size: int = 2048,
    use_bf16: bool = True,
    style_by_model_id: dict[int, int] | None = None,
    neutral_action_draft: bool = False,
    cuda_graph_policy: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run `OpeningDetEvalRunner` at full packed GPU batching (`PolicyOnly`, zero `priv_*`)."""
    is_cuda = device.type == "cuda"
    cg_runners_by_id: dict[int, Any] = {}
    if bool(cuda_graph_policy) and is_cuda:
        from python.search.cuda_graph_policy import CudaGraphPolicyRunner

        wrapped_by_obj: dict[int, Any] = {}
        for mid_k, mdl_k in models_by_id.items():
            oid = id(mdl_k)
            if oid not in wrapped_by_obj:
                wrapped_by_obj[oid] = CudaGraphPolicyRunner(mdl_k, use_bf16=use_bf16)
            cg_runners_by_id[mid_k] = wrapped_by_obj[oid]
    pbuf = PinnedStagingBuffer(
        max(64, int(max_batch_size)),
        encoder_version=encoder_version,
        max_seats=2,
        privileged=False,
        option_cap=max(65536, int(max_batch_size) * 64),
        pin_memory=is_cuda,
    )
    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    tot_decisions = 0
    tot_batches = 0
    gpu_s = 0.0

    while not runner.is_done():
        peek = runner.peek_next_batch()
        if peek is None:
            break
        _mid_p, req_b, req_m = int(peek[0]), int(peek[1]), int(peek[2])
        if req_b > pbuf.batch_cap:
            pbuf = PinnedStagingBuffer(
                max(pbuf.batch_cap * 2, req_b),
                encoder_version=encoder_version,
                max_seats=2,
                privileged=False,
                option_cap=max(pbuf.option_cap, req_m * 2),
                pin_memory=is_cuda,
            )
        pbuf.ensure_option_cap(req_m)
        info = runner.next_batch_into(pbuf.rust_dict)
        if info is None:
            break
        mid, b_n, b_m, b_pk = int(info[0]), int(info[1]), int(info[2]), int(info[3])
        mdl = models_by_id[mid]
        sid = None if style_by_model_id is None else style_by_model_id.get(mid)

        tg0 = time.perf_counter()
        tbatch = pbuf.to_gpu(device, n=b_n, m=b_m, pack_len=b_pk, include_priv=False, include_options=True)
        sid_eff: int | torch.Tensor | None = None
        if sid is not None and hasattr(mdl, "style_cond_dim") and getattr(mdl, "style_cond_dim", 0) > 0:
            if neutral_action_draft and WORD_ACTION_DRAFT >= 0:
                sid_t = torch.full((b_n,), int(sid), dtype=torch.long, device=device)
                is_ad = tbatch["context"][:, 0].long() == WORD_ACTION_DRAFT
                sid_eff = torch.where(is_ad, torch.zeros_like(sid_t), sid_t)
            else:
                sid_eff = int(sid)

        if mid in cg_runners_by_id:
            # Keep CudaGraphPolicyRunner outside an outer inference_mode() so static
            # bucket tensors created lazily in _get_or_create_bucket are normal tensors.
            cgr = cg_runners_by_id[mid]
            logp = cgr.forward_policy_only(tbatch, pack_len=b_pk, style_id=sid_eff)
            with torch.inference_mode():
                acts, _, _ = sample_gumbel_max(logp, tbatch["owner"].long(), tbatch["counts"], greedy=True)
        else:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                if sid_eff is not None:
                    logp, _, _ = mdl.forward_act(tbatch, pack_len=b_pk, need_value=False, style_id=sid_eff)
                else:
                    logp, _, _ = mdl.forward_act(tbatch, pack_len=b_pk, need_value=False)
                acts, _, _ = sample_gumbel_max(logp, tbatch["owner"].long(), tbatch["counts"], greedy=True)
        acts_np = acts.detach().cpu().numpy().astype(np.int32, copy=False)
        gpu_s += time.perf_counter() - tg0

        runner.submit_actions(acts_np)
        tot_decisions += b_n
        tot_batches += 1

    if is_cuda:
        torch.cuda.synchronize(device)
    dt = max(1e-6, time.perf_counter() - t0)
    rows = runner.results()
    perf = {
        "n_games": len(rows),
        "total_decisions": int(tot_decisions),
        "total_batches": int(tot_batches),
        "avg_batch_size": round(tot_decisions / max(1, tot_batches), 1),
        "elapsed_s": round(dt, 2),
        "gpu_s": round(gpu_s, 2),
        "dec_per_s": round(tot_decisions / dt, 1),
        "truncated": sum(1 for r in rows if bool(r.get("truncated", False))),
    }
    if cg_runners_by_id:
        perf["cuda_graph_stats"] = {
            str(mid_k): cgr.stats() for mid_k, cgr in cg_runners_by_id.items() if hasattr(cgr, "stats")
        }
    return rows, perf


def analyze_split_det_rows(
    rows: list[dict[str, Any]],
    *,
    select_thresh_vp: float = 1.0,
    strong_win_thresh_vp: float = 2.5,
    k_sel_limit: int | None = None,
    k_eval_limit: int | None = None,
) -> dict[str, Any]:
    """Compute leak-free split-determinization portfolio gain (select on tag=0, score on tag=1 & tag=2)."""
    # Group paired (arm=0 E_B, arm=1 E_S) by (deal_seed, seat, split_tag, world_idx)
    paired: dict[tuple[int, int, int, int], dict[int, dict[str, Any]]] = {}
    seat_map: dict[tuple[int, int], str] = {}
    for r in rows:
        ds = int(r["deal_seed"])
        st = int(r["seat"])
        tag = int(r["split_tag"])
        wi = int(r["world_idx"])
        arm = int(r["arm"])
        paired.setdefault((ds, st, tag, wi), {})[arm] = r
        seat_map[(ds, st)] = str(r.get("map_name", "map0"))

    all_seats = sorted(seat_map.keys())
    all_deals = sorted({ds for ds, _ in all_seats})

    # Step 1: Selection strictly on `split_tag == 0` (`K_sel`)
    sel_choice: dict[tuple[int, int], int] = {}  # 0 => E_B, 1 => E_S
    sel_delta_ev: dict[tuple[int, int], float] = {}
    sel_records: list[dict[str, Any]] = []

    for ds, st in all_seats:
        worlds_sel = sorted(
            wi for (d, s, tag, wi), a_map in paired.items()
            if d == ds and s == st and tag == 0 and 0 in a_map and 1 in a_map
        )
        if k_sel_limit is not None:
            worlds_sel = worlds_sel[: int(k_sel_limit)]
        diffs = [
            float(paired[(ds, st, 0, wi)][1]["vp_margin"]) - float(paired[(ds, st, 0, wi)][0]["vp_margin"])
            for wi in worlds_sel
        ]
        ev_sel = float(np.mean(diffs)) if diffs else 0.0
        se_sel = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
        pick = 1 if ev_sel > float(select_thresh_vp) else 0
        sel_choice[(ds, st)] = pick
        sel_delta_ev[(ds, st)] = ev_sel
        sel_records.append({
            "deal_seed": ds,
            "seat": st,
            "map_name": seat_map[(ds, st)],
            "k_sel": len(diffs),
            "delta_ev_sel": round(ev_sel, 3),
            "se_sel": round(se_sel, 3),
            "selected_arm": pick,
        })

    n_seats = max(1, len(all_seats))
    spon_selected_frac = float(sum(sel_choice.values())) / float(n_seats)
    spon_strong_win_frac = float(
        sum(1 for v in sel_delta_ev.values() if v > float(strong_win_thresh_vp))
    ) / float(n_seats)

    # Step 2: Score strictly on DISJOINT `split_tag == 1` (`K_eval`) AND `split_tag == 2` (`true deal`)
    def _score_split(target_tag: int, world_limit: int | None) -> dict[str, Any]:
        deal_gains_port: list[float] = []
        deal_gains_es: list[float] = []
        port_wins = 0.0
        port_games = 0
        es_wins = 0.0
        es_games = 0
        eb_wins = 0.0
        eb_games = 0
        by_map_gains: dict[str, list[float]] = {}
        by_map_sel: dict[str, list[int]] = {}
        by_map_es_gains: dict[str, list[float]] = {}

        for ds in all_deals:
            seat_gains_p: list[float] = []
            seat_gains_s: list[float] = []
            m_name = ""
            for st in (0, 1):
                if (ds, st) not in sel_choice:
                    continue
                m_name = seat_map[(ds, st)]
                pick = sel_choice[(ds, st)]
                ws = sorted(
                    wi for (d, s, tag, wi), a_map in paired.items()
                    if d == ds and s == st and tag == target_tag and 0 in a_map and 1 in a_map
                )
                if world_limit is not None:
                    ws = ws[: int(world_limit)]
                if not ws:
                    continue
                g_p = []
                g_s = []
                for wi in ws:
                    r0 = paired[(ds, st, target_tag, wi)][0]
                    r1 = paired[(ds, st, target_tag, wi)][1]
                    rp = r1 if pick == 1 else r0
                    g_p.append(float(rp["vp_margin"]) - float(r0["vp_margin"]))
                    g_s.append(float(r1["vp_margin"]) - float(r0["vp_margin"]))

                    port_wins += 0.5 * (float(rp["winner"]) + 1.0)
                    port_games += 1
                    es_wins += 0.5 * (float(r1["winner"]) + 1.0)
                    es_games += 1
                    eb_wins += 0.5 * (float(r0["winner"]) + 1.0)
                    eb_games += 1

                sp_mean = float(np.mean(g_p))
                ss_mean = float(np.mean(g_s))
                seat_gains_p.append(sp_mean)
                seat_gains_s.append(ss_mean)
                by_map_sel.setdefault(m_name, []).append(pick)
            if seat_gains_p:
                dg_p = float(np.mean(seat_gains_p))
                dg_s = float(np.mean(seat_gains_s))
                deal_gains_port.append(dg_p)
                deal_gains_es.append(dg_s)
                by_map_gains.setdefault(m_name, []).append(dg_p)
                by_map_es_gains.setdefault(m_name, []).append(dg_s)

        st_port = _paired_deal_stats(deal_gains_port)
        st_es = _paired_deal_stats(deal_gains_es)
        by_map: dict[str, Any] = {}
        for mn in sorted(by_map_gains.keys()):
            ms = _paired_deal_stats(by_map_gains[mn])
            es_ms = _paired_deal_stats(by_map_es_gains[mn])
            sel_l = by_map_sel.get(mn, [])
            by_map[mn] = {
                "n_deals": ms["n_deals"],
                "spon_selected_frac": round(float(np.mean(sel_l)), 4) if sel_l else 0.0,
                "delta_vp_port": ms["mean"],
                "se_port": ms["se"],
                "p_port": ms["p"],
                "always_es_delta_vp": es_ms["mean"],
            }
        return {
            "n_deals": st_port["n_deals"],
            "n_eval_games": port_games,
            "delta_vp_port": st_port["mean"],
            "se_vp_port": st_port["se"],
            "t_stat": st_port["t"],
            "p_value": st_port["p"],
            "port_wr_vs_eb": round(port_wins / max(1, port_games), 4),
            "port_wr_ci95": _wilson_ci95(port_wins, port_games),
            "eb_mirror_wr_sanity": round(eb_wins / max(1, eb_games), 4),
            "always_es_delta_vp": st_es["mean"],
            "always_es_se": st_es["se"],
            "always_es_wr_vs_eb": round(es_wins / max(1, es_games), 4),
            "always_es_wr_ci95": _wilson_ci95(es_wins, es_games),
            "by_map": by_map,
        }

    eval_split = _score_split(1, k_eval_limit)
    true_split = _score_split(2, None)

    return {
        "n_opening_seats": len(all_seats),
        "select_thresh_vp": float(select_thresh_vp),
        "strong_win_thresh_vp": float(strong_win_thresh_vp),
        "spon_selected_frac": round(spon_selected_frac, 4),
        "spon_win_frac": round(spon_strong_win_frac, 4),
        "k_eval": eval_split,
        "true_deal": true_split,
        "selection_records": sel_records,
    }


def _summarize_full_step0_h2h(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize companion full Step-0 (`ActionDraft`-inclusive) `E_S` (arm=1) vs `E_B` (opp_arm=0)."""
    es_rows = [r for r in rows if int(r["arm"]) == 1 and int(r["split_tag"]) == 2]
    by_deal: dict[int, list[dict[str, Any]]] = {}
    by_map_rows: dict[str, list[dict[str, Any]]] = {}
    wins = 0.0
    n_fin = 0
    trunc = 0
    upg_spon = 0
    upg_build = 0

    for r in es_rows:
        if bool(r.get("truncated", False)):
            trunc += 1
            continue
        n_fin += 1
        wins += 0.5 * (float(r["winner"]) + 1.0)
        mask = int(r.get("upgrades_mask_me", 0))
        if (mask >> 4) & 1:
            upg_spon += 1
        if (mask >> 1) & 1:
            upg_build += 1
        by_deal.setdefault(int(r["deal_seed"]), []).append(r)
        by_map_rows.setdefault(str(r.get("map_name", "map0")), []).append(r)

    deal_margins = [float(np.mean([float(x["vp_margin"]) for x in rs])) for rs in by_deal.values() if rs]
    st = _paired_deal_stats(deal_margins)
    by_map: dict[str, Any] = {}
    for mn, rs in sorted(by_map_rows.items()):
        w_m = sum(0.5 * (float(x["winner"]) + 1.0) for x in rs)
        vp_m = float(np.mean([float(x["vp_margin"]) for x in rs]))
        sp_m = float(np.mean([1.0 if ((int(x.get("upgrades_mask_me", 0)) >> 4) & 1) else 0.0 for x in rs]))
        bu_m = float(np.mean([1.0 if ((int(x.get("upgrades_mask_me", 0)) >> 1) & 1) else 0.0 for x in rs]))
        by_map[mn] = {
            "games": len(rs),
            "wr": round(w_m / max(1, len(rs)), 4),
            "vp_margin": round(vp_m, 2),
            "up_sponsors": round(sp_m, 4),
            "up_build": round(bu_m, 4),
        }
    return {
        "n_games": len(es_rows),
        "finished": n_fin,
        "truncated": trunc,
        "win_rate": round(wins / max(1, n_fin), 4),
        "wr_ci95": _wilson_ci95(wins, n_fin),
        "paired_vp": st["mean"],
        "se_vp": st["se"],
        "t_stat": st["t"],
        "p_value": st["p"],
        "up_sponsors": round(upg_spon / max(1, n_fin), 4),
        "up_build": round(upg_build / max(1, n_fin), 4),
        "by_map": by_map,
    }


def _run_search_survival_crosscheck(
    model_b: Any,
    kind_b: str,
    model_s: Any,
    kind_s: str,
    sel_records: list[dict[str, Any]],
    device: torch.device,
    *,
    deals_per_arm: int,
    threads: int,
    max_batch_size: int,
    use_bf16: bool,
    terminal_anchor_mode: int = 0,
) -> dict[str, Any]:
    """Run optional `MacroSearch v4.2` (`K=24` fast mode) cross-check on top `E_S`-selected & `E_B`-selected deals,
    batched per `(bucket, map_name)` inside `MacroH2HRunner` (zero serial `n_deals=1` stalls!)."""
    from python.search.run_macro_bench import (
        _OPT_OVERFLOW_RE,
        _forward_packed_policy_only,
        _forward_packed_policy_value,
        _forward_packed_value_only,
    )

    by_deal: dict[int, tuple[str, float]] = {}
    for rec in sel_records:
        ds = int(rec["deal_seed"])
        mn = str(rec["map_name"])
        v = float(rec["delta_ev_sel"])
        if ds not in by_deal:
            by_deal[ds] = (mn, v)
        else:
            by_deal[ds] = (mn, 0.5 * (by_deal[ds][1] + v))

    ranked = sorted(by_deal.items(), key=lambda kv: kv[1][1], reverse=True)
    top_s = ranked[: int(deals_per_arm)]
    top_b = list(reversed(ranked[-int(deals_per_arm) :]))

    use_obs_b = bool(getattr(model_b, "use_obs_value", False) and getattr(model_b, "obs_value_trunk", None) is not None)
    use_obs_s = bool(getattr(model_s, "use_obs_value", False) and getattr(model_s, "obs_value_trunk", None) is not None)
    base_spec: dict[str, Any] = {
        "kind": "macro",
        "num_worlds": 24,
        "horizon_turns": 16,
        "max_rollout_steps": 240,
        "max_cands": 5,
        "opening_worlds": 24,
        "opening_horizon_turns": 14,
        "opening_max_cands": 6,
        "endgame_vp_thresh": -22,
        "endgame_worlds": 24,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.975,
        "turn_skip_p1_thresh": 0.988,
        "endgame_skip_p1_thresh": 0.992,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "term_mgn_w": 0.15,
        "expand_turn_macros": 2,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.70,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "terminal_anchor_mode": int(terminal_anchor_mode),
        "use_public_info_v2": True,
        "use_packed_obs": True,
        "v18_housing": True,
    }
    sa = dict(base_spec, privileged=(not use_obs_s))
    sb = dict(base_spec, privileged=(not use_obs_b))
    is_cuda = device.type == "cuda"
    eff_bs = max(64, int(max_batch_size))
    buf_a = PinnedStagingBuffer(
        eff_bs, encoder_version=18, max_seats=2, privileged=(not use_obs_s),
        option_cap=max(65536, eff_bs * 64), pin_memory=is_cuda,
    )
    buf_b = (
        buf_a
        if (use_obs_s == use_obs_b or (use_obs_b and not use_obs_s))
        else PinnedStagingBuffer(
            eff_bs, encoder_version=18, max_seats=2, privileged=(not use_obs_b),
            option_cap=max(65536, eff_bs * 64), pin_memory=is_cuda,
        )
    )
    empty_f32 = np.zeros(0, dtype=np.float32)

    out: dict[str, Any] = {}
    for b_idx, (bucket_name, items) in enumerate((("top_es_deals", top_s), ("top_eb_deals", top_b))):
        by_map: dict[str, list[int]] = {}
        for ds, (mn, _ev) in items:
            by_map.setdefault(mn, []).append(int(ds))

        deal_margins_map: dict[int, list[float]] = {}
        wins = 0.0
        n_g = 0
        trunc = 0
        for m_idx, (mn, seeds_m) in enumerate(sorted(by_map.items())):
            games = [(ds, s) for ds in seeds_m for s in (0, 1)]
            runner = arknova_rs.MacroH2HRunner(
                games,
                sa,
                sb,
                det_base_seed=20340000 + b_idx * 10000 + m_idx * 97,
                num_threads=int(threads),
                max_batch_size=eff_bs,
                use_py_rng=False,
                map_pool=[mn],
                b_map_pool=None,
            )
            while True:
                while True:
                    try:
                        nxt = runner.next_batch_into(buf_a.rust_dict, None if buf_b is buf_a else buf_b.rust_dict)
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        if "option buffer overflow" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (max(buf_a.option_cap, buf_b.option_cap) * 2)
                        buf_a.ensure_option_cap(needed)
                        if buf_b is not buf_a:
                            buf_b.ensure_option_cap(needed)
                if nxt is None:
                    break
                mid, kind_s_b, b_n, b_m, b_pk, _priv = nxt
                mdl = model_s if mid == 0 else model_b
                use_obs = use_obs_s if mid == 0 else use_obs_b
                b_use = buf_a if mid == 0 else buf_b
                if kind_s_b == "policy":
                    lp = _forward_packed_policy_only(mdl, b_use, b_n, b_m, b_pk, device, use_bf16)
                    runner.submit_evals(lp, empty_f32)
                elif kind_s_b == "value":
                    vv = _forward_packed_value_only(mdl, b_use, b_n, b_pk, device, use_bf16, obs_only=use_obs)
                    runner.submit_evals(empty_f32, vv)
                else:
                    lp, vv = _forward_packed_policy_value(mdl, b_use, b_n, b_m, b_pk, device, use_bf16, obs_only=use_obs)
                    runner.submit_evals(lp, vv)
            for r in runner.results():
                if bool(r.get("truncated", False)):
                    trunc += 1
                    continue
                a_seat = int(r["seat_a"])
                sc = r["scores"]
                margin = float(sc[a_seat] - sc[1 - a_seat])
                deal_margins_map.setdefault(int(r["seed"]), []).append(margin)
                ws = r["winners"]
                if a_seat in ws:
                    wins += 0.5 if len(ws) > 1 else 1.0
                n_g += 1

        margins = [float(np.mean(v)) for v in deal_margins_map.values() if v]
        st = _paired_deal_stats(margins)
        out[bucket_name] = {
            "n_deals": len(margins),
            "n_games": n_g,
            "truncated": trunc,
            "es_vs_eb_wr": round(wins / max(1, n_g), 4),
            "es_vs_eb_paired_vp": st["mean"],
            "se_vp": st["se"],
            "p_value": st["p"],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #4 Hard Dev Split-Determinization Oracle Gate.")
    ap.add_argument("--ckpt-b", type=str, required=True, help="Base Build II specialist E_B (e.g. /ema_3000M.pt)")
    ap.add_argument("--ckpt-s", type=str, required=True, help="Sponsors II specialist E_S (e.g. ema_350M.pt)")
    ap.add_argument("--maps", type=str, default="plan3a,plan5a,plan6a,plan8a")
    ap.add_argument("--n-deals", type=int, default=100, help="Paired deals (100 deals => 200 opening seats)")
    ap.add_argument("--seed-base", type=int, default=20261300)
    ap.add_argument("--det-base-seed", type=int, default=20320000)
    ap.add_argument("--k-sel", type=int, default=8, help="Selection determinizations per opening seat")
    ap.add_argument("--k-eval", type=int, default=8, help="Disjoint eval determinizations per opening seat")
    ap.add_argument("--select-thresh-vp", type=float, default=1.0)
    ap.add_argument("--strong-win-thresh-vp", type=float, default=2.5)
    ap.add_argument("--skip-step0-h2h", action="store_true", default=False)
    ap.add_argument("--skip-unmasked-check", action="store_true", default=False)
    ap.add_argument("--run-search-crosscheck", action="store_true", default=False)
    ap.add_argument("--search-deals-per-arm", type=int, default=20)
    ap.add_argument("--terminal-anchor-mode", type=int, default=0, choices=[0, 1, 2], help="MacroSearch terminal_anchor_mode for search crosscheck")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False, help="Tier-1 T1-1 opt-in static-bucketed CUDA Graph policy encoder (default OFF)")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    _assert_safe_seed(args.seed_base, args.n_deals)
    map_pool = parse_map_pool_arg(args.maps)
    deal_seeds = [int(args.seed_base) + d for d in range(int(args.n_deals))]
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    t_all = time.perf_counter()
    model_b, kind_b, _ = load_any_model(args.ckpt_b, device, use_ema=True)
    model_s, kind_s, _ = load_any_model(args.ckpt_s, device, use_ema=True)
    model_b.eval()
    model_s.eval()
    for mdl in (model_b, model_s):
        if hasattr(mdl, "fixed_board_id") and (len(map_pool) > 1 or map_pool[0] != "map0"):
            mdl.fixed_board_id = None

    k_det = max(int(args.k_sel), int(args.k_eval))
    print(
        f"[ORACLE GATE] Running Split-Det SetupKeep | deals={len(deal_seeds)} ({2*len(deal_seeds)} seats) | "
        f"maps={map_pool} | K_sel={args.k_sel}, K_eval={args.k_eval}, +true",
        flush=True,
    )
    runner_split = arknova_rs.OpeningDetEvalRunner(
        deal_seeds=deal_seeds,
        map_pool=map_pool,
        k_det=k_det,
        split_sel_eval=True,
        include_true_deal=True,
        det_base_seed=int(args.det_base_seed),
        v18_housing=True,
        num_threads=int(args.threads),
        max_batch_size=int(args.max_batch_size),
        mode="setup_keep",
        seats=[0, 1],
        opp_arms=[0],
        use_py_rng=False,
    )
    rows_split, perf_split = run_opening_det_batched(
        runner_split,
        {0: model_b, 1: model_s},
        device,
        max_batch_size=args.max_batch_size,
        use_bf16=use_bf16,
        cuda_graph_policy=args.cuda_graph_policy,
    )
    assert perf_split["truncated"] == 0, f"Oracle Gate FAIL: {perf_split['truncated']} truncated games in Split-Det!"
    split_summary = analyze_split_det_rows(
        rows_split,
        select_thresh_vp=args.select_thresh_vp,
        strong_win_thresh_vp=args.strong_win_thresh_vp,
        k_sel_limit=args.k_sel,
        k_eval_limit=args.k_eval,
    )

    # Companion Full Step-0 Standalone H2H (`ActionDraft`-inclusive `E_S` vs `E_B`)
    step0_h2h: dict[str, Any] = {}
    perf_step0: dict[str, Any] = {}
    if not args.skip_step0_h2h:
        print(f"[ORACLE GATE] Running Companion Full Step-0 H2H ({len(deal_seeds)} deals = {2*len(deal_seeds)}g)...", flush=True)
        runner_s0 = arknova_rs.OpeningDetEvalRunner(
            deal_seeds=deal_seeds,
            map_pool=map_pool,
            k_det=0,
            split_sel_eval=False,
            include_true_deal=True,
            det_base_seed=int(args.det_base_seed) + 100000,
            v18_housing=True,
            num_threads=int(args.threads),
            max_batch_size=int(args.max_batch_size),
            mode="full_step0",
            seats=[0, 1],
            opp_arms=[0],
            use_py_rng=False,
        )
        rows_s0, perf_step0 = run_opening_det_batched(
            runner_s0,
            {0: model_b, 1: model_s},
            device,
            max_batch_size=args.max_batch_size,
            use_bf16=use_bf16,
            cuda_graph_policy=args.cuda_graph_policy,
        )
        step0_h2h = _summarize_full_step0_h2h(rows_s0)

    # Unmasked `E_S` Retention Check (`set_forbid_upgrade_actions(())`, checking `up_sponsors >= 70%`)
    unmasked_check: dict[str, Any] = {}
    if not args.skip_unmasked_check and hasattr(model_s, "set_forbid_upgrade_actions"):
        orig_forbid = tuple(getattr(model_s, "forbid_upgrade_actions", ()))
        orig_uow = bool(getattr(model_s, "forbid_uow_upgrade_at_1w", False))
        try:
            model_s.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
            unm_deals = deal_seeds[: min(50, len(deal_seeds))]
            print(f"[ORACLE GATE] Running Unmasked E_S Retention Check ({len(unm_deals)} deals)...", flush=True)
            runner_unm = arknova_rs.OpeningDetEvalRunner(
                deal_seeds=unm_deals,
                map_pool=map_pool,
                k_det=0,
                split_sel_eval=False,
                include_true_deal=True,
                det_base_seed=int(args.det_base_seed) + 200000,
                v18_housing=True,
                num_threads=int(args.threads),
                max_batch_size=int(args.max_batch_size),
                mode="full_step0",
                seats=[0, 1],
                opp_arms=[0],
                use_py_rng=False,
            )
            rows_unm, _ = run_opening_det_batched(
                runner_unm,
                {0: model_b, 1: model_s},
                device,
                max_batch_size=args.max_batch_size,
                use_bf16=use_bf16,
                cuda_graph_policy=args.cuda_graph_policy,
            )
            unmasked_check = _summarize_full_step0_h2h(rows_unm)
        finally:
            model_s.set_forbid_upgrade_actions(orig_forbid, forbid_uow_upgrade_at_1w=orig_uow)

    # Optional MacroSearch v4.2 survival cross-check
    search_xcheck: dict[str, Any] = {}
    if args.run_search_crosscheck:
        print(f"[ORACLE GATE] Running MacroSearch v4.2 Survival Cross-Check ({2*args.search_deals_per_arm} deals)...", flush=True)
        search_xcheck = _run_search_survival_crosscheck(
            model_b,
            kind_b,
            model_s,
            kind_s,
            split_summary["selection_records"],
            device,
            deals_per_arm=args.search_deals_per_arm,
            threads=args.threads,
            max_batch_size=args.max_batch_size,
            use_bf16=use_bf16,
            terminal_anchor_mode=args.terminal_anchor_mode,
        )

    # Hard 3-Band Verdict (`TRACK4_MULTI_ARCHETYPE_SPEC.md` §2.3)
    delta_vp_port = float(split_summary["k_eval"]["delta_vp_port"])
    p_value = float(split_summary["k_eval"]["p_value"])
    true_deal_delta_vp = float(split_summary["true_deal"]["delta_vp_port"])
    spon_win_frac = float(split_summary["spon_win_frac"])
    standalone_es_wr = float(
        step0_h2h.get("win_rate", split_summary["k_eval"]["always_es_wr_vs_eb"])
    )
    unmasked_up_sponsors = float(unmasked_check.get("up_sponsors", 1.0))

    if delta_vp_port < 0.5 or standalone_es_wr < 0.40:
        verdict = "HARD_STOP"
    elif (
        delta_vp_port >= 1.5
        and p_value < 0.05
        and true_deal_delta_vp > 0.0
        and spon_win_frac >= 0.20
        and unmasked_up_sponsors >= 0.70
    ):
        verdict = "GO_TO_STAGE_B"
    else:
        verdict = "CONDITIONAL_PIVOT"

    elapsed_s = round(time.perf_counter() - t_all, 2)
    payload: dict[str, Any] = {
        "gate": "track4_split_det_oracle",
        "ckpt_b": str(args.ckpt_b),
        "ckpt_s": str(args.ckpt_s),
        "maps": map_pool,
        "n_deals": len(deal_seeds),
        "seed_base": int(args.seed_base),
        "k_sel": int(args.k_sel),
        "k_eval": int(args.k_eval),
        "cuda_graph_policy": bool(args.cuda_graph_policy),
        "terminal_anchor_mode": int(args.terminal_anchor_mode),
        # Canonical top-level metrics read directly by `bench_t34/run_track4_pipeline.py`
        "verdict": verdict,
        "delta_vp_port": round(delta_vp_port, 4),
        "p_value": round(p_value, 6),
        "true_deal_delta_vp": round(true_deal_delta_vp, 4),
        "spon_win_frac": round(spon_win_frac, 4),
        "spon_selected_frac": float(split_summary["spon_selected_frac"]),
        "standalone_es_wr": round(standalone_es_wr, 4),
        "step0_es_vp": float(step0_h2h.get("paired_vp", 0.0)),
        "unmasked_up_sponsors": round(unmasked_up_sponsors, 4),
        "oracle_gate": {
            k: v for k, v in split_summary.items() if k != "selection_records"
        },
        "companion_step0_h2h": step0_h2h,
        "unmasked_es_retention": unmasked_check,
        "search_survival_crosscheck": search_xcheck,
        "perf_split_det": perf_split,
        "perf_step0": perf_step0,
        "elapsed_s": elapsed_s,
    }

    out_path: Path | None = None
    if args.out_json.strip():
        out_path = Path(args.out_json)
    elif args.out_dir.strip():
        out_path = Path(args.out_dir) / "oracle_gate_summary.json"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\n[ORACLE GATE SAVED] {out_path}", flush=True)

    print(
        f"[ORACLE GATE VERDICT={verdict}] K_eval dVP_port={delta_vp_port:+.2f}±{split_summary['k_eval']['se_vp_port']:.2f} "
        f"(p={p_value:.4f}) | true_deal={true_deal_delta_vp:+.2f} VP | sel_S={split_summary['spon_selected_frac']*100:.1f}% "
        f"| strong_S={spon_win_frac*100:.1f}% | Step0 E_S WR={standalone_es_wr*100:.1f}% "
        f"| unmasked SponII={unmasked_up_sponsors*100:.1f}% | {perf_split['dec_per_s']:,.0f} dec/s ({elapsed_s:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
