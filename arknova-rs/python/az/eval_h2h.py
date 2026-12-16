"""Phase 3 Paired-Deal Head-to-Head Evaluator & Behavioral Health Audit (`N >= 100` deals).

Supports:
  1. `eval_vs_greedy_anchor`: `ArkNovaAZNet` (Greedy or Gumbel MCTS) vs `ema_286M.pt` (Greedy)
     via pure-Rust `HeadToHeadRunner` (200 concurrent games).
  2. `eval_vs_endgame_anchor`: `ArkNovaAZNet` (Greedy) vs `RustEndgameBot(ema_286M.pt)`
     via `EndgameMatchRunner.next_batch_dual()` (200 concurrent games).
  3. `eval_az_vs_az`: Direct head-to-head between two `ArkNovaAZNet` checkpoints (e.g. Step 3.2 vs 3.1).
  4. `eval_live_calibration`: LIVE turn-bucketed (`T<=12 / 13-24 / >=25`) Brier / ECE / VP MAE.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path("/root/arknova-rs")
ANCHOR_CKPT = ORACLE_ROOT / "experiments/cloud_phase0_v17_20261203/ema_286M.pt"

if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from arknova.rl import match as rl_match, model as M
from python.az.losses import compute_calibration_buckets
from python.az.model_az import AZ_POL_KEYS, AZ_TRAIN_KEYS, ArkNovaAZNet, az_to_tensors, configure_rocm_sdpa

configure_rocm_sdpa()

ANCHOR_POL_KEYS = (
    "scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
    "option_words", "option_cards", "option_numbers", "option_cell_ids",
    "option_slots", "counts", "owner",
)
ANCHOR_VAL_KEYS = (
    "scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid",
    "priv_sets", "priv_positions", "priv_scalars",
)


def _two_sided_p(t_stat: float) -> float:
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def _summarize_paired_results(results: list[dict], n_deals: int, seat_key: str, flip_seat: bool = False) -> dict:
    """Compute exact symmetric paired-deal stats (`N` deals = `2N` games) + behavioral audit."""
    wins = losses = ties = 0
    paired_margins = []
    paired_scores = []

    # Behavioral audit accumulators for Model A
    enc_totals = np.zeros(5, dtype=np.float64)
    pav_tot = kiosk_tot = spec_tot = 0.0
    upg_totals = np.zeros(5, dtype=np.float64)
    anim_tot = spon_tot = proj_tot = turns_tot = vp_tot = 0.0
    has_audit = "seats" in results[0]

    for d in range(n_deals):
        deal_m = 0.0
        deal_s = 0.0
        for g_off in (0, 1):
            r = results[2 * d + g_off]
            raw_s = r[seat_key]
            a_seat = (1 - int(raw_s)) if flip_seat else int(raw_s)
            o_seat = 1 - a_seat
            m = float(r["scores"][a_seat] - r["scores"][o_seat])
            deal_m += 0.5 * m
            w = r["winners"]
            if a_seat in w and len(w) == 1:
                wins += 1
                deal_s += 0.5
            elif len(w) > 1:
                ties += 1
                deal_s += 0.25
            else:
                losses += 1

            if has_audit:
                st = r["seats"][a_seat]
                enc_totals += np.asarray(st["enclosure_sizes"], dtype=np.float64)
                pav_tot += st["pavilion_cnt"]
                kiosk_tot += st["kiosk_cnt"]
                spec_tot += st["special_bldg_cnt"]
                mask = int(st["upgrades_mask"])
                for bit in range(5):
                    if (mask >> bit) & 1:
                        upg_totals[bit] += 1.0
                anim_tot += st["animals_played"]
                spon_tot += st["sponsors_played"]
                proj_tot += st["projects_supported"]
                turns_tot += st["turns"]
                vp_tot += st["score"]

        paired_margins.append(deal_m)
        paired_scores.append(deal_s)

    n_games = 2 * n_deals
    wr = (wins + 0.5 * ties) / n_games
    mean_pm = float(np.mean(paired_margins))
    se_pm = float(np.std(paired_margins, ddof=1) / math.sqrt(n_deals)) if n_deals > 1 else 0.0
    t_pm = mean_pm / max(se_pm, 1e-9)
    p_pm = _two_sided_p(t_pm)

    mean_ps = float(np.mean(paired_scores))
    se_ps = float(np.std(paired_scores, ddof=1) / math.sqrt(n_deals)) if n_deals > 1 else 0.0
    t_ps = (mean_ps - 0.5) / max(se_ps, 1e-9)
    p_ps = _two_sided_p(t_ps)

    summary = {
        "n_deals": n_deals,
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wr,
        "wr_ci95_lo": mean_ps - 1.96 * se_ps,
        "wr_ci95_hi": mean_ps + 1.96 * se_ps,
        "p_wr": p_ps,
        "paired_vp": mean_pm,
        "se_vp": se_pm,
        "vp_ci95_lo": mean_pm - 1.96 * se_pm,
        "vp_ci95_hi": mean_pm + 1.96 * se_pm,
        "t_vp": t_pm,
        "p_vp": p_pm,
    }
    if has_audit:
        total_bldgs = max(1.0, float(enc_totals.sum()) + pav_tot + kiosk_tot + spec_tot)
        summary["audit"] = {
            "avg_vp": vp_tot / n_games,
            "avg_turns": turns_tot / n_games,
            "enc_sizes_avg": [round(float(x / n_games), 2) for x in enc_totals],
            "pavilion_avg": round(pav_tot / n_games, 2),
            "kiosk_avg": round(kiosk_tot / n_games, 2),
            "special_avg": round(spec_tot / n_games, 2),
            "pavilion_share": round(pav_tot / total_bldgs, 3),
            "upgrade_rates": [round(float(x / n_games), 3) for x in upg_totals],
            "animals_avg": round(anim_tot / n_games, 2),
            "sponsors_avg": round(spon_tot / n_games, 2),
            "projects_avg": round(proj_tot / n_games, 2),
        }
    return summary


def _forward_model(model, batch: dict, pack_len: int, device: torch.device, use_bf16: bool, need_value: bool):
    is_cuda = device.type == "cuda"
    b_size = int(batch["scalars"].shape[0])
    use_pin = is_cuda and b_size >= 64
    if isinstance(model, ArkNovaAZNet):
        use_keys = AZ_TRAIN_KEYS if (need_value and getattr(model, "use_world_value", False)) else AZ_POL_KEYS
        tbatch = az_to_tensors(batch, device, pin=use_pin, keys=use_keys)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                logits, vals = model.forward_search(tbatch, pack_len=pack_len, need_value=need_value)
        l_np = np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
        v_np = (
            np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32)
            if vals is not None
            else np.zeros((b_size,), dtype=np.float32)
        )
        return l_np, v_np
    else:
        # Frozen `ema_286M.pt` PPO Net
        keys = ANCHOR_POL_KEYS if not need_value else tuple(batch.keys())
        tbatch = M.to_tensors(batch, device, non_blocking=is_cuda, pin_memory=use_pin, with_owner=False, keys=keys)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                logits, _, vals, _ = model.forward_with_aux(
                    tbatch, need_value=need_value, pack_len=pack_len, branchless_build=True
                )
        l_np = np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
        v_np = (
            np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32)
            if vals is not None
            else np.zeros((b_size,), dtype=np.float32)
        )
        return l_np, v_np


def eval_head_to_head(
    model_a,
    model_b,
    device: torch.device,
    *,
    n_deals: int = 100,
    a_sims: int = 0,
    a_build_sims: int = 16,
    a_sub_sims: int = 8,
    a_num_worlds: int = 1,
    a_c_scale: float = 0.1,
    a_q_floor: float = 0.25,
    b_sims: int = 0,
    b_build_sims: int = 16,
    b_sub_sims: int = 8,
    b_num_worlds: int = 1,
    b_c_scale: float = 0.1,
    b_q_floor: float = 0.25,
    seed_base: int = 20261205,
    use_bf16: bool = True,
    num_threads: int = 12,
) -> dict:
    """Run `n_deals` symmetric paired deals (2 * n_deals games) between `model_a` and `model_b`."""
    games = []
    for d in range(n_deals):
        s = seed_base + d
        games.append((s, 0))
        games.append((s, 1))
    a_v18 = isinstance(model_a, ArkNovaAZNet) and model_a.encoder_version >= 18
    b_v18 = isinstance(model_b, ArkNovaAZNet) and model_b.encoder_version >= 18
    a_priv = bool(a_sims > 0 and getattr(model_a, "privileged", False))
    b_priv = bool(b_sims > 0 and getattr(model_b, "privileged", False))
    runner = arknova_rs.HeadToHeadRunner(
        games,
        a_sims=a_sims,
        a_build_sims=a_build_sims,
        a_sub_sims=a_sub_sims,
        a_privileged=a_priv,
        a_v18_housing=a_v18,
        a_num_worlds=a_num_worlds,
        a_c_scale=a_c_scale,
        a_q_floor=a_q_floor,
        b_sims=b_sims,
        b_build_sims=b_build_sims,
        b_sub_sims=b_sub_sims,
        b_privileged=b_priv,
        b_v18_housing=b_v18,
        b_num_worlds=b_num_worlds,
        b_c_scale=b_c_scale,
        b_q_floor=b_q_floor,
        det_base_seed=seed_base + 99991,
        num_threads=num_threads,
        use_py_rng=False,
    )
    t0 = time.perf_counter()
    evals_a = evals_b = 0
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        mid, batch = nxt
        pk = int(batch.pop("pack_len"))
        bs = int(batch["scalars"].shape[0])
        if mid == 0:
            evals_a += bs
            l_np, v_np = _forward_model(model_a, batch, pk, device, use_bf16, need_value=(a_sims > 0))
        else:
            evals_b += bs
            l_np, v_np = _forward_model(model_b, batch, pk, device, use_bf16, need_value=(b_sims > 0))
        runner.submit_evals(l_np, v_np)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    summary = _summarize_paired_results(runner.results(), n_deals, seat_key="seat_a", flip_seat=False)
    summary["elapsed_s"] = round(dt, 2)
    summary["evals_a"] = evals_a
    summary["evals_b"] = evals_b
    return summary


def eval_vs_endgame_anchor(
    az_net: ArkNovaAZNet,
    anchor_net,
    device: torch.device,
    *,
    n_deals: int = 100,
    seed_base: int = 20261205,
    use_bf16: bool = True,
    challenger_sims: int = 0,
    challenger_build_sims: int = 24,
    challenger_sub_sims: int = 12,
    challenger_num_worlds: int = 1,
    challenger_c_scale: float = 0.1,
    challenger_q_floor: float = 0.25,
) -> dict:
    """Run `n_deals` symmetric paired deals pitting `az_net` (Greedy or Gumbel) vs `RustEndgameBot(ema_286M.pt)`."""
    is_cuda = device.type == "cuda"
    games = []
    for d in range(n_deals):
        s = seed_base + d
        games.append((s, 1))  # Endgame = seat 1, AZ = seat 0
        games.append((s, 0))  # Endgame = seat 0, AZ = seat 1
    c_priv = bool(
        challenger_sims > 0
        and (getattr(az_net, "use_world_value", False) or getattr(az_net, "privileged", False))
    )
    runner = arknova_rs.EndgameMatchRunner(
        games,
        det_base_seed=20261127,
        use_py_rng=False,
        challenger_v18_housing=(az_net.encoder_version >= 18),
        challenger_sims=challenger_sims,
        challenger_build_sims=challenger_build_sims,
        challenger_sub_sims=challenger_sub_sims,
        challenger_privileged=c_priv,
        challenger_num_worlds=challenger_num_worlds,
        challenger_c_scale=challenger_c_scale,
        challenger_q_floor=challenger_q_floor,
    )
    t0 = time.perf_counter()
    batch_idx = 0
    while True:
        nxt = runner.next_batch_dual()
        if nxt is None:
            break
        batch_idx += 1
        if is_cuda and (batch_idx % 150 == 0):
            torch.cuda.synchronize(device)
        mid, kind, batch = nxt
        pk = int(batch.pop("pack_len"))
        bs = int(batch["scalars"].shape[0])
        if mid == 0:
            if kind == "policy_value":
                l_np, v_np = _forward_model(az_net, batch, pk, device, use_bf16, need_value=True)
                runner.submit_gumbel_results(l_np, v_np)
            else:
                l_np, _ = _forward_model(az_net, batch, pk, device, use_bf16, need_value=False)
                runner.submit_results(l_np)
        elif kind == "policy":
            l_np, _ = _forward_model(anchor_net, batch, pk, device, use_bf16, need_value=False)
            runner.submit_results(l_np)
        else:
            # Chunk large ValueOnly batches (up to 4k+ leaves across 200 endgame solvers) to cap VRAM < 250 MB!
            chunk_sz = 256
            if bs <= chunk_sz:
                tbatch = M.to_tensors(
                    batch, device, non_blocking=is_cuda, pin_memory=(is_cuda and bs >= 64),
                    with_owner=False, keys=ANCHOR_VAL_KEYS,
                )
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    vals = anchor_net.forward_value(tbatch, pack_len=pk)
                out_v = np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32)
            else:
                out_v = np.empty((bs,), dtype=np.float32)
                for s_i in range(0, bs, chunk_sz):
                    e_i = min(s_i + chunk_sz, bs)
                    sub = {k: batch[k][s_i:e_i] for k in ANCHOR_VAL_KEYS if k in batch}
                    sub_pk = max(1, int((sub["sets"] > 0).sum(axis=1).max()))
                    tb_s = M.to_tensors(
                        sub, device, non_blocking=is_cuda, pin_memory=is_cuda,
                        with_owner=False, keys=ANCHOR_VAL_KEYS,
                    )
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        v_s = anchor_net.forward_value(tb_s, pack_len=sub_pk)
                    out_v[s_i:e_i] = v_s.reshape(-1).float().cpu().numpy()
            runner.submit_results(out_v)
    if is_cuda:
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    # flip_seat=True because `endgame_seat` is the opponent (`1 - az_seat`)
    summary = _summarize_paired_results(runner.results(), n_deals, seat_key="endgame_seat", flip_seat=True)
    summary["elapsed_s"] = round(dt, 2)
    return summary


@torch.inference_mode()
def eval_live_calibration(
    az_net: ArkNovaAZNet,
    recent_batch: dict,
    device: torch.device,
    *,
    use_bf16: bool = True,
    chunk_size: int = 512,
    obs_only: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute LIVE out-of-sample turn-bucketed Brier / ECE / VP MAE (`obs_only=True` uses strictly de-privileged V_obs)."""
    is_cuda = device.type == "cuda"
    N = int(recent_batch["scalars"].shape[0])
    use_priv = (not obs_only) and getattr(az_net, "use_world_value", False) and ("priv_sets" in recent_batch)
    v_keys = (
        ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "priv_sets", "priv_positions", "priv_scalars")
        if use_priv
        else ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid")
    )
    win_probs = np.empty(N, dtype=np.float32)
    pred_margins = np.empty(N, dtype=np.float32)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        sub = {k: recent_batch[k][s:e] for k in v_keys}
        pk = max(1, int((sub["sets"] > 0).sum(axis=1).max()))
        tb = az_to_tensors(sub, device, pin=(is_cuda and (e - s) >= 64), keys=v_keys)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            wdl_logits, margin_logits = az_net.forward_value_heads(tb, pack_len=pk, obs_only=obs_only)
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        # Expected score probability in [0, 1]: P(Win) + 0.5 * P(Draw)
        p_win = (wdl_p[:, 2] + 0.5 * wdl_p[:, 1]).cpu().numpy()
        m_p = F.softmax(margin_logits.float(), dim=-1)
        e_m = (m_p * az_net.margin_centers.to(m_p.dtype)).sum(dim=-1).cpu().numpy()
        win_probs[s:e] = p_win
        pred_margins[s:e] = e_m

    return compute_calibration_buckets(
        win_probs,
        pred_margins,
        recent_batch["outcome_win"],
        recent_batch["vp_margin"],
        recent_batch["turn_number"],
    )


def format_h2h_line(label: str, s: dict) -> str:
    line = (
        f"[{label}] {s['wins']}W-{s['losses']}L-{s['ties']}T "
        f"WR={s['win_rate']*100:.1f}% (95% CI [{s['wr_ci95_lo']*100:.1f}%, {s['wr_ci95_hi']*100:.1f}%], p={s['p_wr']:.4f}) | "
        f"VP={s['paired_vp']:+.2f}+/-{s['se_vp']:.2f} (t={s['t_vp']:+.2f}, p={s['p_vp']:.4f}) | {s['elapsed_s']:.1f}s"
    )
    if "audit" in s:
        a = s["audit"]
        line += (
            f"\n    Audit: VP={a['avg_vp']:.1f} Turns={a['avg_turns']:.1f} "
            f"Enc1..5={a['enc_sizes_avg']} Pav={a['pavilion_avg']}({a['pavilion_share']*100:.0f}%) "
            f"Kiosk={a['kiosk_avg']} Spec={a['special_avg']} Upg={a['upgrade_rates']} "
            f"Anim={a['animals_avg']} Spon={a['sponsors_avg']} Proj={a['projects_avg']}"
        )
    return line


def load_anchor_net(device: torch.device):
    net, _ = rl_match.load(str(ANCHOR_CKPT), device)
    net.eval()
    return net
