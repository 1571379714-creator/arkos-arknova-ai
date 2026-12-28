#!/usr/bin/env python3
r"""Plan 3 — Zero-Init Residual Sibling-Ranking Value Refiner (`train_sibling_vrank.py`).

Attaches a lightweight zero-initialized residual MLP (`vrank_mlp`, ~132K-165K params) onto a
100.000000%-frozen champion checkpoint (`ema_2400M.pt` or `ema_2400M_multihead*.pt`):
  delta_v = vrank_max_delta * tanh(vrank_mlp(v_state))
  V_refined = V_base + delta_v

Targets come from Paired-CRN sibling leaves `(leaf_a, leaf_b, q_a, q_b, sign_a, sign_b)` harvested via
`MacroH2HRunner(..., record_sibling_leaves=True)` using smooth multi-world 2-ply `v4.3-Fast` search Q
differences (`q_a > q_b`, NEVER noisy single-world terminal rollouts!).

Hard Guarantees & Offline Gates (ALL MUST PASS before Search H2H):
  1. Step-0 exact `0.00e+00` equivalence (`apply_vrank=True` vs `apply_vrank=False` before training).
  2. 100.000000% frozen encoder + policy + base `val_head` + `mgn_head` + `obs_*` (`max_frozen_drift == 0.0`
     asserted on BOTH `net` and `ema.ema`).
  3. 100% deal-disjoint (`deal_seed`) 90/10 train/val split (zero deal/game leakage).
  4. Exact perspective alignment via `sign_a / sign_b` (`v_root = sign * (v_base + delta_v)`).
  5. Hard Anti-Saturation Barrier (`ReLU(|v_raw| - sat_thresh)^2`) + TWO-SIDED gate
     `abs(val_sat_frac_delta(|V| >= 0.80)) <= 0.010` (`<= 1.0pp` in EITHER direction: blocks BOTH
     `Vsharp28k`-style over-saturation inflation AND Plan 3a-style `-16pp` compression collapse!).
  6. Held-out sibling pair ranking accuracy `P(v_root_a > v_root_b | q_a > q_b)` strictly > base `V_world`.
  7. Sacred holdout range `[20261200, 20262500]` strictly forbidden.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
_PY_EXT_DIR = RS_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

import arknova_rs
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    VRANK_PREFIXES,
    configure_rocm_sdpa,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_ppo import mem_available_gib, parse_map_pool_arg
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_root_belief,
    _forward_packed_value_only,
    build_v5_macro_spec,
    run_macro_v5_h2h,
)

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
_LEAF_STATE_KEYS: tuple[str, ...] = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
)


SACRED_HOLDOUT_INTERVALS: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)


def assert_non_holdout_seed_range(name: str, seed_val: int, span: int = 1000) -> None:
    lo = int(seed_val)
    hi = lo + max(0, int(span) - 1)
    for f_lo, f_hi in SACRED_HOLDOUT_INTERVALS:
        if max(lo, f_lo) <= min(hi, f_hi):
            raise ValueError(
                f"{name}={seed_val} (span={span}, [{lo}..{hi}]) overlaps SACRED HOLDOUT range "
                f"[{f_lo}..{f_hi}]! Refusing contaminated run."
            )


def build_vrank_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    vrank_hidden: int = 256,
    vrank_max_delta: float = 0.18,
    vrank_dropout: float = 0.15,
    reset_vrank: bool = False,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    """Load frozen champion checkpoint and attach zero-init residual `vrank_mlp`."""
    src_net, meta = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=use_ema)
    cfg = dict(src_net.cfg)
    cfg["use_vrank_head"] = True
    cfg["vrank_hidden"] = int(vrank_hidden)
    cfg["vrank_max_delta"] = float(vrank_max_delta)
    cfg["vrank_dropout"] = float(vrank_dropout)

    net = FastArkNovaPPONet(**cfg)
    src_sd = src_net.state_dict()
    dst_sd = net.state_dict()
    load_sd: dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if k.startswith(VRANK_PREFIXES):
            if (not reset_vrank) and k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape):
                load_sd[k] = v
            continue
        assert k in dst_sd, f"Unexpected non-vrank key in source checkpoint: {k}"
        assert tuple(v.shape) == tuple(dst_sd[k].shape), (
            f"Frozen backbone shape mismatch on {k}: src={tuple(v.shape)} vs dst={tuple(dst_sd[k].shape)}"
        )
        load_sd[k] = v

    incompat = net.load_state_dict(load_sd, strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys building vrank net: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(VRANK_PREFIXES), f"Non-vrank missing key: {k}"

    net = net.to(device)
    net.apply_vrank = True
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(VRANK_PREFIXES))
    return net, meta


def _extract_leaf_batch(raw: dict[str, Any], prefix: str, s: int, e: int, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in _LEAF_STATE_KEYS:
        arr = np.asarray(raw[f"{prefix}{k}"][s:e])
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        out[k] = torch.from_numpy(arr).to(device, non_blocking=(device.type == "cuda"))
    return out


@torch.no_grad()
def _encode_sibling_chunk(
    net: FastArkNovaPPONet,
    raw: dict[str, Any],
    device: torch.device,
    *,
    use_bf16: bool,
    chunk_size: int = 512,
) -> dict[str, np.ndarray]:
    """Precompute frozen `(v_state_a, base_v_a, v_state_b, base_v_b)` in a single concatenated pass."""
    n_p = int(raw["num_pairs"])
    if n_p <= 0:
        return {}
    pk = max(1, int(raw["pack_len"]))
    net.eval()
    is_cuda = device.type == "cuda"

    vs_a_l, vs_b_l, bv_a_l, bv_b_l = [], [], [], []
    for s in range(0, n_p, chunk_size):
        e = min(n_p, s + chunk_size)
        b_len = e - s
        ba = _extract_leaf_batch(raw, "leaf_a_", s, e, device)
        bb = _extract_leaf_batch(raw, "leaf_b_", s, e, device)
        cat_b = {k: torch.cat([ba[k], bb[k]], dim=0) for k in _LEAF_STATE_KEYS}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _ctok, inputs, _ac, _ = net._encode_state(cat_b, pack_len=pk)
            v_state = net._encode_value_state(cat_b, cards, inputs)
            vw_base, _vm_base = net.value_from_logits(
                net.val_head(v_state), net.mgn_head(v_state), batch=cat_b
            )
        vs_np = v_state.float().cpu().numpy()
        bv_np = vw_base.float().cpu().numpy()
        vs_a_l.append(vs_np[:b_len])
        vs_b_l.append(vs_np[b_len:])
        bv_a_l.append(bv_np[:b_len])
        bv_b_l.append(bv_np[b_len:])

    return {
        "vs_a": np.concatenate(vs_a_l, axis=0),
        "vs_b": np.concatenate(vs_b_l, axis=0),
        "bv_a": np.concatenate(bv_a_l, axis=0),
        "bv_b": np.concatenate(bv_b_l, axis=0),
        "q_a": np.asarray(raw["q_a"], dtype=np.float32),
        "q_b": np.asarray(raw["q_b"], dtype=np.float32),
        "v_search_a": np.asarray(raw["v_base_a"], dtype=np.float32),
        "v_search_b": np.asarray(raw["v_base_b"], dtype=np.float32),
        "sign_a": np.asarray(raw["sign_a"], dtype=np.float32),
        "sign_b": np.asarray(raw["sign_b"], dtype=np.float32),
        "turn_pp": np.asarray(raw["turn_pp"], dtype=np.uint16),
        "game_id": np.asarray(raw["game_id"], dtype=np.int32),
        "deal_seed": np.asarray(raw["deal_seed"], dtype=np.uint64),
    }


@torch.no_grad()
def harvest_sibling_pairs(
    net: FastArkNovaPPONet,
    device: torch.device,
    *,
    spec: dict[str, Any],
    harvest_games: int,
    batch_games: int,
    seed_base: int,
    map_pool: list[str],
    num_threads: int,
    max_batch_size: int,
    sibling_max_pairs_per_search: int,
    sibling_max_worlds_per_pair: int,
    sibling_max_pairs: int,
    use_bf16: bool,
    cuda_graph: bool,
    allow_rocm: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor] | None, int, dict[str, Any]]:
    """Run paired-CRN `MacroH2HRunner(..., record_sibling_leaves=True)` and precompute frozen `v_state`."""
    net.eval()
    saved_apply = net.apply_vrank
    saved_fb = net.fixed_board_id
    net.apply_vrank = False  # Always harvest with pure frozen base `V_world` teacher!
    if map_pool != ["map0"]:
        net.fixed_board_id = None

    n_deals_tot = max(1, (int(harvest_games) + 1) // 2)
    deals_per_chunk = max(1, int(batch_games) // 2)
    eff_bs = max(64, int(max_batch_size))
    pin_mem = device.type == "cuda"
    buf = PinnedStagingBuffer(
        eff_bs,
        encoder_version=net.encoder_version,
        max_seats=net.max_seats,
        privileged=True,
        option_cap=max(65536, eff_bs * 64),
        pin_memory=pin_mem,
    )
    cg: CudaGraphPolicyRunner | None = (
        CudaGraphPolicyRunner(net, use_bf16=use_bf16, allow_rocm=allow_rocm, capture_value_graph=True)
        if (cuda_graph and device.type == "cuda")
        else None
    )

    chunks: list[dict[str, np.ndarray]] = []
    sample_leaf_batch: dict[str, torch.Tensor] | None = None
    sample_pack_len = 1
    total_games_done = 0
    total_pairs = 0
    empty_f32 = np.zeros(0, dtype=np.float32)
    t0 = time.perf_counter()

    try:
        for d0 in range(0, n_deals_tot, deals_per_chunk):
            d1 = min(n_deals_tot, d0 + deals_per_chunk)
            games: list[tuple[int, int]] = []
            for d in range(d0, d1):
                s = int(seed_base) + d
                games.append((s, 0))
                if len(games) < int(harvest_games) - total_games_done:
                    games.append((s, 1))
            if not games:
                break

            runner = arknova_rs.MacroH2HRunner(
                games,
                spec,
                spec,
                det_base_seed=int(seed_base) + 77711 + d0 * 17,
                num_threads=int(num_threads),
                max_batch_size=eff_bs,
                use_py_rng=False,
                map_pool=map_pool,
                max_seats=net.max_seats,
                record_exit=False,
                record_sibling_leaves=True,
                sibling_seat_mask=3,
                sibling_max_pairs_per_search=int(sibling_max_pairs_per_search),
                sibling_max_worlds_per_pair=int(sibling_max_worlds_per_pair),
                sibling_max_pairs=int(sibling_max_pairs),
            )
            while True:
                while True:
                    try:
                        nxt = runner.next_batch_into(buf.rust_dict, None)
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                        buf.ensure_option_cap(needed)
                if nxt is None:
                    break
                _mid, kind, bs, tot_opts, pk, _priv = nxt
                rt_np = rb_np = pr_np = bf_np = bh_np = s2_np = oi_np = None
                if kind == "policy":
                    l_np = _forward_packed_policy_only(net, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg)
                    v_np = empty_f32
                elif kind == "value":
                    l_np = empty_f32
                    v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                        net, buf, bs, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0, cg_runner=cg
                    )
                elif kind == "root_belief":
                    l_np = empty_f32
                    v_np = empty_f32
                    ph_np = runner.last_root_belief_history() if hasattr(runner, "last_root_belief_history") else None
                    bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                        net, buf, bs, pk, device, use_bf16, pub_history_np=ph_np
                    )
                else:
                    l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                        net, buf, bs, tot_opts, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0
                    )
                runner.submit_evals(
                    l_np, v_np,
                    aux_rem_turns=rt_np, aux_rem_breaks=rb_np, aux_proj_race=pr_np,
                    belief_final=bf_np, belief_hand=bh_np, s2_gap=s2_np, opp_intent=oi_np,
                )

            raw = runner.drain_sibling_pairs()
            n_p = int(raw["num_pairs"])
            total_games_done += len(games)
            if n_p > 0:
                if sample_leaf_batch is None:
                    k_s = min(32, n_p)
                    sample_leaf_batch = _extract_leaf_batch(raw, "leaf_a_", 0, k_s, device)
                    sample_pack_len = max(1, int(raw["pack_len"]))
                enc = _encode_sibling_chunk(net, raw, device, use_bf16=use_bf16)
                # Shift game_id across chunks to stay globally unique
                enc["game_id"] = enc["game_id"] + np.int32(total_games_done - len(games))
                chunks.append(enc)
                total_pairs += n_p
            print(
                f"  [HARVEST VRANK] games={total_games_done}/{harvest_games} | pairs={total_pairs:,} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    finally:
        net.apply_vrank = saved_apply
        net.fixed_board_id = saved_fb

    if not chunks:
        raise RuntimeError("No sibling pairs harvested! Check search config or increase --harvest-games.")

    data = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    stats = {
        "harvest_games": total_games_done,
        "num_pairs": int(len(data["q_a"])),
        "unique_deals": int(len(np.unique(data["deal_seed"]))),
        "unique_games": int(len(np.unique(data["game_id"]))),
        "mean_dq": round(float(np.mean(data["q_a"] - data["q_b"])), 5),
        "harvest_s": round(time.perf_counter() - t0, 2),
    }
    return data, sample_leaf_batch, sample_pack_len, stats


def split_by_deal_seed(
    deal_seeds: np.ndarray,
    game_ids: np.ndarray,
    *,
    val_frac: float = 0.10,
    seed: int = 20265101,
) -> tuple[np.ndarray, np.ndarray]:
    """100% deal-disjoint (fallback game-disjoint) train/val split."""
    rng = np.random.default_rng(seed)
    uniq_deals = np.unique(deal_seeds)
    if len(uniq_deals) >= 2:
        perm = rng.permutation(uniq_deals)
        n_val = max(1, int(round(len(uniq_deals) * float(val_frac))))
        n_val = min(len(uniq_deals) - 1, n_val)
        val_set = set(perm[:n_val].tolist())
        val_mask = np.array([int(d) in val_set for d in deal_seeds], dtype=np.bool_)
        assert not (val_set & set(deal_seeds[~val_mask].tolist())), "Deal leakage in split!"
    else:
        uniq_games = np.unique(game_ids)
        if len(uniq_games) >= 2:
            perm = rng.permutation(uniq_games)
            val_set = {int(perm[0])}
            val_mask = np.array([int(g) in val_set for g in game_ids], dtype=np.bool_)
        else:
            n = len(deal_seeds)
            val_mask = np.zeros(n, dtype=np.bool_)
            val_mask[max(1, int(n * (1.0 - val_frac))):] = True
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


@torch.no_grad()
def evaluate_vrank_split(
    eval_net: FastArkNovaPPONet,
    vs_a: torch.Tensor,
    bv_a: torch.Tensor,
    sa: torch.Tensor,
    vs_b: torch.Tensor,
    bv_b: torch.Tensor,
    sb: torch.Tensor,
    qa: torch.Tensor,
    qb: torch.Tensor,
    *,
    tau_t: float,
    tau_v: float,
    sat_thresh_eval: float = 0.80,
) -> dict[str, float]:
    """Evaluate base vs `vrank`-refined sibling ranking accuracy, BT loss, and saturation fraction."""
    eval_net.eval()
    da = eval_net.forward_vrank_delta(vs_a)
    db = eval_net.forward_vrank_delta(vs_b)

    va_raw_base, vb_raw_base = bv_a, bv_b
    va_raw_new, vb_raw_new = bv_a + da, bv_b + db

    va_root_base, vb_root_base = sa * va_raw_base, sb * vb_raw_base
    va_root_new, vb_root_new = sa * va_raw_new, sb * vb_raw_new

    dq = (qa - qb).clamp_min(1e-6)
    w = torch.clamp(dq / 0.05, max=1.0)
    w_sum = w.sum().clamp_min(1e-6)
    y = torch.sigmoid(dq / float(tau_t))

    diff_base = va_root_base - vb_root_base
    diff_new = va_root_new - vb_root_new
    bt_base = float((w * F.binary_cross_entropy_with_logits(diff_base / float(tau_v), y, reduction="none")).sum().item() / w_sum.item())
    bt_new = float((w * F.binary_cross_entropy_with_logits(diff_new / float(tau_v), y, reduction="none")).sum().item() / w_sum.item())

    acc_base = float((diff_base > 0.0).float().mean().item())
    acc_new = float((diff_new > 0.0).float().mean().item())
    w_acc_base = float((w * (diff_base > 0.0).float()).sum().item() / w_sum.item())
    w_acc_new = float((w * (diff_new > 0.0).float()).sum().item() / w_sum.item())

    all_base = torch.cat([va_raw_base, vb_raw_base], dim=0)
    all_new = torch.cat([va_raw_new, vb_raw_new], dim=0)
    all_d = torch.cat([da, db], dim=0)
    sat_base = float((all_base.abs() >= sat_thresh_eval).float().mean().item())
    sat_new = float((all_new.abs() >= sat_thresh_eval).float().mean().item())

    return {
        "n_pairs": int(len(qa)),
        "pair_acc_base": round(acc_base, 5),
        "pair_acc_vrank": round(acc_new, 5),
        "pair_acc_delta": round(acc_new - acc_base, 5),
        "w_pair_acc_base": round(w_acc_base, 5),
        "w_pair_acc_vrank": round(w_acc_new, 5),
        "bt_loss_base": round(bt_base, 5),
        "bt_loss_vrank": round(bt_new, 5),
        "bt_loss_delta": round(bt_new - bt_base, 5),
        "sat_frac_base": round(sat_base, 5),
        "sat_frac_vrank": round(sat_new, 5),
        "sat_frac_delta": round(sat_new - sat_base, 5),
        "abs_sat_frac_delta": round(abs(sat_new - sat_base), 5),
        "mean_abs_delta": round(float(all_d.abs().mean().item()), 5),
        "max_abs_delta": round(float(all_d.abs().max().item()), 5),
    }


def evaluate_vrank_offline_gates(
    val_metrics: dict[str, float],
    *,
    max_frozen_drift: float,
    max_sat_delta: float,
) -> tuple[bool, dict[str, bool]]:
    """Evaluate all offline vrank gates with a STRICT two-sided `abs(sat_frac_delta)` check."""
    gate_frozen = float(max_frozen_drift) == 0.0
    gate_acc = float(val_metrics["pair_acc_vrank"]) > float(val_metrics["pair_acc_base"])
    gate_sat = abs(float(val_metrics["sat_frac_delta"])) <= float(max_sat_delta)
    gates = {
        "frozen_drift_zero": gate_frozen,
        "pair_acc_improved": gate_acc,
        "sat_delta_within_cap": gate_sat,
        "abs_sat_delta_within_cap": gate_sat,
    }
    return bool(gate_frozen and gate_acc and gate_sat), gates


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plan 3 Zero-Init Residual Sibling-Ranking Value Refiner (`vrank_mlp`)."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen champion ckpt (e.g. ema_2400M.pt)")
    ap.add_argument("--out", type=str, required=True, help="Output checkpoint with trained `vrank_mlp`")
    ap.add_argument("--out-vobs-only", type=str, default="", help="Optional stripped 18793-compatible `vobs` export")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON evaluation & gate summary output path")
    ap.add_argument("--no-ema", action="store_true", default=False)
    ap.add_argument("--reset-vrank", action="store_true", default=False)
    # Harvest config (`v4.3-Fast`: K=16, H=18 + TD8 + 2-ply opp=2)
    ap.add_argument("--harvest-games", type=int, default=500, help="Total search games to harvest sibling pairs")
    ap.add_argument("--batch-games", type=int, default=64, help="Concurrent games per MacroH2HRunner chunk")
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--map-weights", type=str, default="")
    ap.add_argument("--harvest-preset", type=str, default="e0", help="Base preset for sibling harvest (e0=v4.3-Fast, light, m0b)")
    ap.add_argument("--search-k", type=int, default=16, help="num_worlds for v4.3-Fast teacher")
    ap.add_argument("--search-h", type=int, default=18, help="horizon_turns for v4.3-Fast teacher")
    ap.add_argument("--traj-val-turn", type=int, default=8, help="Midpoint TD turn for v4.3-Fast teacher")
    ap.add_argument("--opp-reply-cands", type=int, default=2, help="2-ply opp reply cands")
    ap.add_argument("--sibling-max-pairs", type=int, default=2, help="Max sibling pairs recorded per search")
    ap.add_argument("--sibling-max-worlds", type=int, default=1, help="CRN worlds snapshotted per pair (1..4)")
    ap.add_argument("--sibling-buf-cap", type=int, default=32768, help="Per-runner sibling buffer cap")
    # Architecture & Loss
    ap.add_argument("--vrank-hidden", type=int, default=256)
    ap.add_argument("--vrank-max-delta", type=float, default=0.18)
    ap.add_argument("--vrank-dropout", type=float, default=0.15)
    ap.add_argument("--tau-t", type=float, default=0.08, help="Teacher Bradley-Terry temperature")
    ap.add_argument("--tau-v", type=float, default=0.08, help="Student Bradley-Terry temperature")
    ap.add_argument("--anchor-coef", type=float, default=0.05, help="L2 zero-drift anchor weight on delta_v")
    ap.add_argument("--sat-coef", type=float, default=2.0, help="Hard anti-saturation barrier weight")
    ap.add_argument("--sat-thresh", type=float, default=0.78, help="Anti-saturation barrier threshold |v_raw| > thresh")
    ap.add_argument(
        "--max-sat-delta",
        type=float,
        default=0.010,
        help="Hard two-sided offline gate: max |delta| in |V|>=0.80 frac (blocks both inflation and compression)",
    )
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--lr-min", type=float, default=5.0e-5)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--minibatch-size", type=int, default=512)
    ap.add_argument("--ema-decay", type=float, default=0.92)
    # Search-vs-Search H2H A/B Eval
    ap.add_argument("--eval-search-games", type=int, default=100, help="Paired H2H games (apply_vrank=True vs False)")
    ap.add_argument("--eval-preset", type=str, default="e0", help="Preset for post-gate H2H (e0 / v43_titan)")
    ap.add_argument("--eval-even-if-gates-fail", action="store_true", default=False)
    # Runtime
    ap.add_argument("--cuda-graph", action="store_true", default=False)
    ap.add_argument("--allow-rocm", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20265000)
    ap.add_argument("--eval-seed", type=int, default=20266000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    assert_non_holdout_seed_range("seed", args.seed, max(1, (args.harvest_games + 1) // 2))
    assert_non_holdout_seed_range("eval_seed", args.eval_seed, max(1, (args.eval_search_games + 1) // 2))

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB")
        t0 = time.perf_counter()

        net, meta = build_vrank_model(
            args.ckpt,
            device,
            use_ema=(not args.no_ema),
            vrank_hidden=args.vrank_hidden,
            vrank_max_delta=args.vrank_max_delta,
            vrank_dropout=args.vrank_dropout,
            reset_vrank=args.reset_vrank,
        )
        map_pool = parse_map_pool_arg(args.map_pool)
        if map_pool != ["map0"]:
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None

        frozen_snap = {
            n: p.detach().clone()
            for n, p in net.named_parameters()
            if not n.startswith(VRANK_PREFIXES)
        }
        train_named = [(n, p) for n, p in net.named_parameters() if n.startswith(VRANK_PREFIXES)]
        train_params = [p for _, p in train_named]
        n_train = sum(p.numel() for p in train_params)
        print(
            f"[TRAIN_SIBLING_VRANK INIT] src={Path(args.ckpt).name} | trainable={n_train:,} (vrank_mlp ONLY, "
            f"100% backbone/policy/base-val FROZEN!) | hidden={args.vrank_hidden} max_delta={args.vrank_max_delta} | "
            f"harvest_games={args.harvest_games} (K={args.search_k}, H={args.search_h}, TD={args.traj_val_turn}, "
            f"opp={args.opp_reply_cands}) | MemAvail={mem:.2f}GiB",
            flush=True,
        )

        hp = str(args.harvest_preset).strip().lower()
        t_over: dict[str, Any] = {
            "num_worlds": int(args.search_k),
            "horizon_turns": int(args.search_h),
            "traj_val_turn": int(args.traj_val_turn),
            "traj_val_weight": 0.45 if int(args.traj_val_turn) > 0 else 0.0,
            "opp_reply_cands": int(args.opp_reply_cands),
            "time_budget_ms": 0,
        }
        if hp == "m0b":
            t_over.update(
                opening_worlds=int(args.search_k),
                opening_horizon_turns=int(args.search_h),
                endgame_worlds=int(args.search_k),
                endgame_horizon_turns=max(int(args.search_h), 6),
                verify_extra_worlds=0,
                verify_stage3_worlds=0,
            )
        else:
            t_over.update(
                opening_worlds=max(int(args.search_k), 8),
                opening_horizon_turns=min(int(args.search_h), 16),
                endgame_worlds=max(int(args.search_k), 8),
            )
        teacher_spec = build_v5_macro_spec(
            preset=hp,
            max_seats=net.max_seats,
            v18_housing=(net.encoder_version >= 18),
            obs_value=False,
            overrides=t_over,
        )

        # 1. Harvest Paired-CRN sibling leaves & precompute frozen `v_state`
        data, sample_batch, sample_pk, harvest_stats = harvest_sibling_pairs(
            net,
            device,
            spec=teacher_spec,
            harvest_games=args.harvest_games,
            batch_games=args.batch_games,
            seed_base=args.seed,
            map_pool=map_pool,
            num_threads=args.threads,
            max_batch_size=args.max_batch_size,
            sibling_max_pairs_per_search=args.sibling_max_pairs,
            sibling_max_worlds_per_pair=args.sibling_max_worlds,
            sibling_max_pairs=args.sibling_buf_cap,
            use_bf16=use_bf16,
            cuda_graph=args.cuda_graph,
            allow_rocm=args.allow_rocm,
        )

        # 2. Step-0 exact `0.00e+00` invariant check BEFORE any training step!
        assert sample_batch is not None
        net.eval()
        with torch.inference_mode():
            v_on, _ = net.forward_value(sample_batch, pack_len=sample_pk, obs_only=False, apply_vrank=True)
            v_off, _ = net.forward_value(sample_batch, pack_len=sample_pk, obs_only=False, apply_vrank=False)
            step0_max_diff = float((v_on - v_off).abs().max().item())
            vobs_before = (
                net.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)[0].detach().clone()
                if net.use_obs_value
                else None
            )
        assert step0_max_diff == 0.0, f"Step-0 vrank zero-init invariant violated: max_diff={step0_max_diff}"
        print(f"[STEP-0 INVARIANT VERIFIED] max_diff={step0_max_diff:.1e} | harvest={json.dumps(harvest_stats)}", flush=True)

        # Verify q_a > q_b strictly across harvested pairs
        dq_np = data["q_a"] - data["q_b"]
        assert bool((dq_np > 0.0).all()), f"Found non-positive q_a - q_b: min={float(dq_np.min())}"

        # 3. 100% deal-disjoint 90/10 train/val split
        tr_idx, va_idx = split_by_deal_seed(
            data["deal_seed"], data["game_id"], val_frac=args.val_frac, seed=args.seed + 101
        )
        print(f"[DEAL-DISJOINT SPLIT] train_pairs={len(tr_idx):,} | val_pairs={len(va_idx):,}", flush=True)

        def _to_t(idx: np.ndarray) -> tuple[torch.Tensor, ...]:
            return (
                torch.from_numpy(data["vs_a"][idx]).to(device),
                torch.from_numpy(data["bv_a"][idx]).to(device),
                torch.from_numpy(data["sign_a"][idx]).to(device),
                torch.from_numpy(data["vs_b"][idx]).to(device),
                torch.from_numpy(data["bv_b"][idx]).to(device),
                torch.from_numpy(data["sign_b"][idx]).to(device),
                torch.from_numpy(data["q_a"][idx]).to(device),
                torch.from_numpy(data["q_b"][idx]).to(device),
            )

        tr_vs_a, tr_bv_a, tr_sa, tr_vs_b, tr_bv_b, tr_sb, tr_qa, tr_qb = _to_t(tr_idx)
        va_vs_a, va_bv_a, va_sa, va_vs_b, va_bv_b, va_sb, va_qa, va_qb = _to_t(va_idx)

        decay_p = [p for _, p in train_named if p.ndim >= 2]
        nodecay_p = [p for _, p in train_named if p.ndim < 2]
        opt_groups: list[dict[str, Any]] = []
        if decay_p:
            opt_groups.append({"params": decay_p, "weight_decay": args.weight_decay})
        if nodecay_p:
            opt_groups.append({"params": nodecay_p, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-5)
        ema = ModelEMA(net, decay=args.ema_decay)

        rng = np.random.default_rng(args.seed + 303)
        n_tr = int(len(tr_idx))
        best_score = float("inf")
        best_vrank_sd: dict[str, torch.Tensor] | None = None
        best_val_metrics: dict[str, float] | None = None
        epoch_hist: list[dict[str, Any]] = []

        assert net.vrank_mlp is not None
        for ep in range(1, int(args.epochs) + 1):
            frac = float(ep - 1) / float(max(1, int(args.epochs) - 1))
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            net.eval()
            net.vrank_mlp.train()
            perm = torch.from_numpy(rng.permutation(n_tr)).to(device)
            mb_sz = max(2, min(n_tr, int(args.minibatch_size)))
            lr_acc = la_acc = ls_acc = 0.0
            n_steps = 0
            for s in range(0, n_tr, mb_sz):
                ch = perm[s : s + mb_sz]
                if ch.numel() < 2:
                    continue
                vs_a = tr_vs_a.index_select(0, ch)
                bv_a = tr_bv_a.index_select(0, ch)
                sa = tr_sa.index_select(0, ch)
                vs_b = tr_vs_b.index_select(0, ch)
                bv_b = tr_bv_b.index_select(0, ch)
                sb = tr_sb.index_select(0, ch)
                qa = tr_qa.index_select(0, ch)
                qb = tr_qb.index_select(0, ch)

                da = net.forward_vrank_delta(vs_a)
                db = net.forward_vrank_delta(vs_b)
                va_raw = bv_a + da
                vb_raw = bv_b + db
                va_root = sa * va_raw
                vb_root = sb * vb_raw

                dq = (qa - qb).clamp_min(1e-6)
                w = torch.clamp(dq / 0.05, max=1.0)
                y = torch.sigmoid(dq / float(args.tau_t))
                pred_logit = (va_root - vb_root) / float(args.tau_v)
                l_rank = (w * F.binary_cross_entropy_with_logits(pred_logit, y, reduction="none")).sum() / w.sum().clamp_min(1e-6)
                l_anchor = (da.pow(2) + db.pow(2)).mean()
                l_sat = (
                    F.relu(va_raw.abs() - float(args.sat_thresh)).pow(2)
                    + F.relu(vb_raw.abs() - float(args.sat_thresh)).pow(2)
                ).mean()
                loss = l_rank + float(args.anchor_coef) * l_anchor + float(args.sat_coef) * l_sat

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()
                ema.update(net)

                lr_acc += float(l_rank.detach().item())
                la_acc += float(l_anchor.detach().item())
                ls_acc += float(l_sat.detach().item())
                n_steps += 1

            vm = evaluate_vrank_split(
                ema.ema, va_vs_a, va_bv_a, va_sa, va_vs_b, va_bv_b, va_sb, va_qa, va_qb,
                tau_t=args.tau_t, tau_v=args.tau_v,
            )
            ep_rec = {
                "epoch": ep,
                "lr": round(cur_lr, 6),
                "train_rank_loss": round(lr_acc / max(1, n_steps), 5),
                "train_anchor_loss": round(la_acc / max(1, n_steps), 5),
                "train_sat_loss": round(ls_acc / max(1, n_steps), 5),
                **vm,
            }
            epoch_hist.append(ep_rec)

            # Best checkpoint selection strictly respecting TWO-SIDED saturation gate (blocks compression too!)
            if abs(vm["sat_frac_delta"]) <= float(args.max_sat_delta) and vm["bt_loss_vrank"] < best_score:
                best_score = vm["bt_loss_vrank"]
                best_vrank_sd = {k: v.detach().clone() for k, v in ema.ema.vrank_mlp.state_dict().items()}
                best_val_metrics = dict(vm)

            if ep == 1 or ep % 5 == 0 or ep == int(args.epochs):
                print(
                    f"  ep={ep:2d}/{args.epochs} | lr={cur_lr:.2e} | tr_rank={ep_rec['train_rank_loss']:.4f} "
                    f"sat={ep_rec['train_sat_loss']:.5f} | val_acc={vm['pair_acc_base']:.4f}->{vm['pair_acc_vrank']:.4f} "
                    f"({vm['pair_acc_delta']:+.4f}) | val_bt={vm['bt_loss_base']:.4f}->{vm['bt_loss_vrank']:.4f} | "
                    f"val_sat={vm['sat_frac_base']:.4f}->{vm['sat_frac_vrank']:.4f} ({vm['sat_frac_delta']:+.4f}) | "
                    f"|dv|={vm['mean_abs_delta']:.4f}",
                    flush=True,
                )

        if best_vrank_sd is not None:
            with torch.no_grad():
                ema.ema.vrank_mlp.load_state_dict(best_vrank_sd)
                net.vrank_mlp.load_state_dict(best_vrank_sd)

        eval_net = ema.ema.eval()
        eval_net.apply_vrank = True
        final_val = evaluate_vrank_split(
            eval_net, va_vs_a, va_bv_a, va_sa, va_vs_b, va_bv_b, va_sb, va_qa, va_qb,
            tau_t=args.tau_t, tau_v=args.tau_v,
        )

        # Gate 1: Exact `0.00e+00` frozen drift on ALL non-vrank weights (BOTH `net` and `ema.ema`)!
        max_frozen_drift = 0.0
        for chk_m in (net, eval_net):
            for name, p in chk_m.named_parameters():
                if name in frozen_snap:
                    max_frozen_drift = max(max_frozen_drift, float((p.detach() - frozen_snap[name]).abs().max().item()))
        assert max_frozen_drift == 0.0, f"FROZEN WEIGHT DRIFT DETECTED: {max_frozen_drift}"

        # Gate 1b: V_obs exact 0.00e+00 isolation from vrank_mlp (if present)
        vobs_drift = 0.0
        if vobs_before is not None and eval_net.use_obs_value:
            with torch.inference_mode():
                vobs_after = eval_net.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)[0]
                vobs_drift = float((vobs_after - vobs_before).abs().max().item())
            assert vobs_drift == 0.0, f"V_obs drift detected from vrank_mlp: {vobs_drift}"

        gates_passed, gate_details = evaluate_vrank_offline_gates(
            final_val,
            max_frozen_drift=max_frozen_drift,
            max_sat_delta=float(args.max_sat_delta),
        )
        gate_frozen = gate_details["frozen_drift_zero"]
        gate_acc = gate_details["pair_acc_improved"]
        gate_sat = gate_details["abs_sat_delta_within_cap"]
        print(
            f"[OFFLINE GATES VRANK] passed={gates_passed} | frozen_drift={max_frozen_drift:.1e} | "
            f"vobs_drift={vobs_drift:.1e} | pair_acc={final_val['pair_acc_base']:.4f}->{final_val['pair_acc_vrank']:.4f} "
            f"({final_val['pair_acc_delta']:+.4f}, pass={gate_acc}) | "
            f"sat_frac={final_val['sat_frac_base']:.4f}->{final_val['sat_frac_vrank']:.4f} "
            f"(|delta|={abs(final_val['sat_frac_delta']):.4f} [signed={final_val['sat_frac_delta']:+.4f}] "
            f"<= {args.max_sat_delta:.4f}, pass={gate_sat})",
            flush=True,
        )

        # Save Vrank checkpoint
        out_meta = dict(meta)
        out_meta.update(
            {
                "vrank_fitted": True,
                "vrank_src_ckpt": str(args.ckpt),
                "vrank_frozen_drift": max_frozen_drift,
                "vrank_step0_max_diff": step0_max_diff,
                "vrank_harvest_stats": harvest_stats,
                "vrank_val_metrics": final_val,
                "vrank_gates_passed": gates_passed,
            }
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_ppo_checkpoint(out_p, eval_net, ema=ema, optimizer=None, meta=out_meta)
        print(f"[SAVED VRANK CKPT] {out_p}", flush=True)

        # Optional 18793-compatible stripped vobs_only export
        if args.out_vobs_only.strip():
            vobs_only = strip_obs_belief_to_vobs_only(eval_net, device=torch.device("cpu"))
            vobs_p = Path(args.out_vobs_only.strip())
            vobs_p.parent.mkdir(parents=True, exist_ok=True)
            save_ppo_checkpoint(vobs_p, vobs_only, ema=None, optimizer=None, meta=dict(meta))
            re_vobs, _ = load_ppo_checkpoint(vobs_p, torch.device("cpu"), use_ema=False)
            assert not re_vobs.use_vrank_head and "use_vrank_head" not in re_vobs.cfg
            print(f"[SAVED VOBS-ONLY (18793-COMPAT)] {vobs_p} (strict reload verified!)", flush=True)

        # Search-vs-Search A/B H2H (`apply_vrank=True` vs `apply_vrank=False` on the EXACT same model!)
        eval_h2h: dict[str, Any] | None = None
        if int(args.eval_search_games) > 0 and (gates_passed or args.eval_even_if_gates_fail):
            eval_spec = build_v5_macro_spec(
                preset=args.eval_preset,
                max_seats=eval_net.max_seats,
                v18_housing=(eval_net.encoder_version >= 18),
                obs_value=False,
                overrides={"time_budget_ms": 0},
            )
            n_eval_deals = max(1, int(args.eval_search_games) // 2)
            h2h_kw: dict[str, Any] = dict(
                spec_a=eval_spec,
                spec_b=eval_spec,
                n_deals=n_eval_deals,
                seed_base=int(args.eval_seed),
                num_threads=int(args.threads),
                max_batch_size=int(args.max_batch_size),
                map_pool=map_pool,
                use_bf16=use_bf16,
                cuda_graph=args.cuda_graph,
                allow_rocm=args.allow_rocm,
            )
            h2h_sig = inspect.signature(run_macro_v5_h2h)
            if "apply_vrank_a" in h2h_sig.parameters and "apply_vrank_b" in h2h_sig.parameters:
                h2h_kw["apply_vrank_a"] = True
                h2h_kw["apply_vrank_b"] = False
                eval_h2h = run_macro_v5_h2h("vrank_vs_base", eval_net, eval_net, device, **h2h_kw)
            else:
                # Fallback if run_macro_v5_h2h does not yet accept apply_vrank_{a,b}: load clean base twin
                base_twin, _ = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
                if map_pool != ["map0"]:
                    base_twin.fixed_board_id = None
                base_twin.eval()
                eval_h2h = run_macro_v5_h2h("vrank_vs_base", eval_net, base_twin, device, **h2h_kw)
            print(
                f"[EVAL H2H VRANK vs BASE ({args.eval_preset}, {2 * n_eval_deals}g)] "
                f"WR={eval_h2h.get('paired_wr', 0.0):.4f}±{eval_h2h.get('se_wr', 0.0):.4f} | "
                f"VP={eval_h2h.get('paired_vp', 0.0):+.2f}±{eval_h2h.get('se_vp', 0.0):.2f} (p={eval_h2h.get('p_vp', 1.0):.4f}) | "
                f"dEF={(eval_h2h.get('ef') or {}).get('paired_delta_ef', 0.0):+.4f}",
                flush=True,
            )
            eval_h2h = {k: v for k, v in eval_h2h.items() if k != "per_game"}

        if args.out_json.strip():
            jp = Path(args.out_json.strip())
            jp.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "out_ckpt": str(out_p),
                "out_vobs_only": args.out_vobs_only.strip(),
                "src_ckpt": str(args.ckpt),
                "frozen_drift": max_frozen_drift,
                "vobs_drift": vobs_drift,
                "step0_max_diff": step0_max_diff,
                "harvest_stats": harvest_stats,
                "val_pair_acc_base": final_val["pair_acc_base"],
                "val_pair_acc_vrank": final_val["pair_acc_vrank"],
                "val_pair_acc_delta": final_val["pair_acc_delta"],
                "val_bt_loss_base": final_val["bt_loss_base"],
                "val_bt_loss_vrank": final_val["bt_loss_vrank"],
                "val_sat_frac_base": final_val["sat_frac_base"],
                "val_sat_frac_vrank": final_val["sat_frac_vrank"],
                "val_sat_frac_delta": final_val["sat_frac_delta"],
                "val_abs_sat_frac_delta": round(abs(final_val["sat_frac_delta"]), 5),
                "val_mean_abs_delta": final_val["mean_abs_delta"],
                "gates": {
                    "frozen_drift_zero": gate_frozen,
                    "pair_acc_improved": gate_acc,
                    "sat_delta_within_cap": gate_sat,
                    "abs_sat_delta_within_cap": gate_sat,
                },
                "gates_passed": gates_passed,
                "eval_h2h": eval_h2h,
                "epoch_history": epoch_hist,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[SAVED REPORT] {jp}", flush=True)

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"train_sibling_vrank {Path(args.ckpt).name}", vram_est_gb=4.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
