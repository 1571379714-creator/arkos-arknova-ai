#!/usr/bin/env python3
"""Arkos 1.9 Universal (`max_seats=4`, 25 Maps, `2P/3P/4P`, `Marine/Base`, `Draft/NoDraft`)
MacroSearch `v4.3 / v4.3-MP` Harness & Single-Move Search Runner (`python/search/run_macro_u19.py`).

Exact Technical Contract (`#232`):
  - Unified Leaf/Terminal Value (`2P / 3P / 4P`):
      `leaf_v = 0.85 * clamp(vw, -1.0, 1.0) + 0.15 * tanh((vm - score_center) / score_scale)`
      (for non-terminal leaf queries `score_center = 0.0, score_scale = 20.0`, matching
      `Arkos 1.9`'s MSE `val_head` = `hybrid_rank_outcomes_and_margins` and `mgn_head` =
      `score[s] - max_{j != s} score[j]` in real VP!).
  - `n_players == 2`: Full `MacroSearch v4.3` (`terminal_anchor_mode=1`, `soft_term_anchor_turns=2`,
    `dynamic_score_center=True`, `score_center_scale=20.0`, 2-ply `opp_reply_cands=2`,
    `opp_pikl_eta=6.0`, `top_two_racing=False`, `use_public_info_v2=True`, `use_packed_obs=True`).
  - `n_players >= 3`: Clean 1-ply multi-world `v4.3-MP` (`opp_reply_cands=0`, `me_next_cands=0`,
    `opp_pikl_eta=0.0`, preserving `terminal_anchor_mode=1`, `soft_term_anchor_turns=2`,
    `dynamic_score_center=True`, `use_public_info_v2=True`, `use_packed_obs=True`).
  - Zero-copy `PinnedStagingBuffer(max_seats=max_seats)` + `ensure_option_cap` retry on
    non-mutating `BufferError("... M=<needed>")`.
  - Reports deal-paired `win_rate`, `hybrid_outcome`, `avg_rank`, `vp_margin`, canonical
    `EF_game = mean_i((score_i + 114) / turns_i)` (paired `DeltaEF +/- SE`) AND
    `EF_ratio = (avg_vp + 114) / avg_turns`, plus per-seat and per-map breakdowns.
  - Acquires `.coop_locks/gpu_heavy.lock` (via `python.gpu_lock.gpu_heavy_lock`) on GPU CLI runs.
"""
from __future__ import annotations

import argparse
import contextlib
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

_THIS_REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("ARKNOVA_RS_ROOT", str(_THIS_REPO))
for _cand in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.cuda_graph_policy import CudaGraphPolicyRunner

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

RESERVED_HOLDOUT_RANGES = (
    (20261209, 20261218),
    (20261219, 20261299),
    (20262000, 20262399),
)

UNPACKED_POL_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "counts",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_cells",
    "option_slots",
    "option_build_cat",
    "owner",
)

UNPACKED_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
)

UNPACKED_OBS_VAL_STATE_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
)

V43_2P_BASE: dict[str, Any] = {
    "kind": "macro",
    "num_worlds": 16,
    "horizon_turns": 18,
    "max_rollout_steps": 260,
    "max_cands": 4,
    "opening_worlds": 24,
    "opening_horizon_turns": 16,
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
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 6,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.70,
    "opp_pikl_eta": 6.0,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 0,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_extra_worlds": 12,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 16,
    "verify_stage3_t_thresh": 1.9,
    "terminal_anchor_mode": 1,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "top_two_racing": False,
    "use_public_info_v2": True,
    "use_packed_obs": True,
}

V43_MP_BASE: dict[str, Any] = {
    **V43_2P_BASE,
    "opp_reply_cands": 0,
    "opp_pikl_eta": 0.0,
    "me_next_cands": 0,
}

V43_LIGHT_2P: dict[str, Any] = {
    **V43_2P_BASE,
    "num_worlds": 8,
    "opening_worlds": 10,
    "endgame_worlds": 12,
    "horizon_turns": 14,
    "opening_horizon_turns": 12,
    "max_rollout_steps": 220,
    "halving_first_worlds": 4,
    "verify_extra_worlds": 6,
    "verify_stage3_worlds": 0,
}

V43_LIGHT_MP: dict[str, Any] = {
    **V43_LIGHT_2P,
    "opp_reply_cands": 0,
    "opp_pikl_eta": 0.0,
    "me_next_cands": 0,
}


def build_u19_macro_spec(
    n_players: int,
    *,
    preset: str = "v43",
    max_seats: int = 4,
    v18_housing: bool = True,
    obs_value: bool = False,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact `v4.3` (2P) or `v4.3-MP` (3P/4P) MacroSearch spec for `Arkos 1.9 Universal`."""
    if not (2 <= int(n_players) <= 4):
        raise ValueError(f"n_players must be in 2..=4, got {n_players}")
    is_mp = int(n_players) >= 3
    if preset == "light":
        spec = dict(V43_LIGHT_MP if is_mp else V43_LIGHT_2P)
    elif preset == "greedy":
        spec = {"kind": "greedy", "use_packed_obs": True}
    else:
        spec = dict(V43_MP_BASE if is_mp else V43_2P_BASE)
    spec["max_seats"] = int(max_seats)
    spec["v18_housing"] = bool(v18_housing)
    if spec.get("kind") in ("macro", "gumbel"):
        spec["privileged"] = not bool(obs_value)
    if overrides:
        spec.update(overrides)
    if is_mp and spec.get("kind") == "macro":
        spec["opp_reply_cands"] = 0
        spec["me_next_cands"] = 0
    return spec


def assert_non_holdout_seed(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals)) - 1
    for r_lo, r_hi in RESERVED_HOLDOUT_RANGES:
        if lo <= r_hi and hi >= r_lo:
            raise ValueError(
                f"SAFETY REFUSAL: seed range {lo}..{hi} overlaps sacred holdout range {r_lo}..{r_hi}!"
            )


@contextlib.contextmanager
def coop_gpu_lock(desc: str, *, device: torch.device, vram_est_gb: float = 2.5):
    """Acquire `.coop_locks/gpu_heavy.lock` via `python.gpu_lock.gpu_heavy_lock` when running on GPU."""
    if device.type != "cuda":
        yield
        return
    try:
        from python.gpu_lock import gpu_heavy_lock

        with gpu_heavy_lock(desc, vram_est_gb=vram_est_gb):
            yield
            return
    except ImportError:
        pass
    # Fallback flock on workspace `.coop_locks/gpu_heavy.lock` (Linux / WSL2)
    try:
        import fcntl

        lock_path = Path(os.environ.get("COOP_GPU_LOCK_PATH", str(_THIS_REPO / ".coop_locks" / "gpu_heavy.lock")))
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except ImportError:
        yield


def _assert_has_obs_value(model: Any, obs_only: bool) -> None:
    if not obs_only:
        return
    if (
        (not getattr(model, "use_obs_value", False))
        or getattr(model, "obs_value_trunk", None) is None
        or getattr(model, "obs_val_head", None) is None
        or getattr(model, "obs_mgn_head", None) is None
    ):
        raise ValueError(
            "obs_only=True requested on FastArkNovaPPONet without obs_value_trunk "
            "(refusing silent fallback to privileged V_world(priv=0)!)"
        )


def blend_leaf_value(
    vw: torch.Tensor,
    vm: torch.Tensor,
    *,
    leaf_mgn_w: float = 0.15,
    score_center: float = 0.0,
    score_scale: float = 20.0,
) -> torch.Tensor:
    """Exact unified Arkos 1.9 leaf value formula (`#232`):
    `0.85 * clamp(vw, -1, 1) + 0.15 * tanh((vm - score_center) / score_scale)`.
    """
    w_m = float(leaf_mgn_w)
    sc = max(1.0, float(score_scale))
    return (1.0 - w_m) * vw.float().clamp(-1.0, 1.0) + w_m * torch.tanh((vm.float() - float(score_center)) / sc)


def hybrid_rank_outcomes_and_margins_py(
    scores: list[int],
    tiebreaks: list[int] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Exact Python mirror of `crate::ppo_env::hybrid_rank_outcomes_and_margins` (`2P/3P/4P`).

    Returns `(outcomes, margins, ranks)`:
      - `outcomes`: zero-sum hybrid rank outcomes (`2P:[+1,-1]`, `3P:[+1,-0.3,-0.7]`,
        `4P:[+1,-1/15,-5/15,-9/15]`, tie-averaged by `(score, tiebreak)`).
      - `margins`: `score[s] - max_{j != s} score[j]`.
      - `ranks`: 1-indexed tie-averaged placement (`1.0 .. n`).
    """
    n = len(scores)
    assert 2 <= n <= 4, f"Expected 2..=4 players, got {n}"
    tb = [0] * n if tiebreaks is None else [int(x) for x in tiebreaks]
    slot_table = {
        2: (1.0, -1.0),
        3: (1.0, -0.3, -0.7),
        4: (1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0),
    }[n]
    order = sorted(range(n), key=lambda s: (int(scores[s]), tb[s]), reverse=True)
    outcomes = [0.0] * n
    ranks = [0.0] * n
    i = 0
    while i < n:
        key_i = (int(scores[order[i]]), tb[order[i]])
        j = i + 1
        while j < n and (int(scores[order[j]]), tb[order[j]]) == key_i:
            j += 1
        avg_out = sum(slot_table[r] for r in range(i, j)) / float(j - i)
        avg_rnk = sum(float(r + 1) for r in range(i, j)) / float(j - i)
        for r in range(i, j):
            outcomes[order[r]] = avg_out
            ranks[order[r]] = avg_rnk
        i = j
    margins = [
        float(scores[s] - max(scores[o] for o in range(n) if o != s))
        for s in range(n)
    ]
    return outcomes, margins, ranks


def _two_sided_p(t_stat: float) -> float:
    return float(math.erfc(abs(float(t_stat)) / math.sqrt(2.0)))


def _unpacked_to_tensors(
    batch: dict[str, Any],
    device: torch.device,
    keys: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        if k not in batch or batch[k] is None:
            continue
        arr = batch[k]
        if isinstance(arr, torch.Tensor):
            out[k] = arr.to(device, non_blocking=nb)
        else:
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=nb)
    return out


def _forward_unpacked_policy_only(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    tbatch = _unpacked_to_tensors(batch, device, UNPACKED_POL_KEYS)
    is_cuda = device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_unpacked_value_only(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
) -> np.ndarray:
    _assert_has_obs_value(model, obs_only)
    keys = UNPACKED_OBS_VAL_STATE_KEYS if obs_only else UNPACKED_VAL_STATE_KEYS
    tbatch = _unpacked_to_tensors(batch, device, keys)
    is_cuda = device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=obs_only)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_unpacked_policy_value(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    _assert_has_obs_value(model, obs_only)
    keys = UNPACKED_POL_KEYS if obs_only else (UNPACKED_POL_KEYS + ("priv_sets", "priv_positions", "priv_scalars"))
    tbatch = _unpacked_to_tensors(batch, device, keys)
    is_cuda = device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        lp, vw, vm = model.forward_act(tbatch, pack_len=pack_len, need_value=True, obs_only=obs_only)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    return (
        np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32),
    )


def _forward_packed_policy_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    cg_runner: CudaGraphPolicyRunner | None = None,
) -> np.ndarray:
    if cg_runner is not None:
        return cg_runner.forward_policy_only_numpy(buf, n, m, pack_len, device)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(device, n=n, m=m, pack_len=pack_len, include_priv=False, include_options=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        lp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_packed_value_only(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
) -> np.ndarray:
    _assert_has_obs_value(model, obs_only)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(device, n=n, m=0, pack_len=pack_len, include_priv=(not obs_only), include_options=False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=obs_only)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)


def _forward_packed_policy_value(
    model: Any,
    buf: PinnedStagingBuffer,
    n: int,
    m: int,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    _assert_has_obs_value(model, obs_only)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(device, n=n, m=m, pack_len=pack_len, include_priv=(not obs_only), include_options=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        lp, vw, vm = model.forward_act(tbatch, pack_len=pack_len, need_value=True, obs_only=obs_only)
        v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale)
    return (
        np.ascontiguousarray(lp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32),
    )


def _aggregate_seat_audits(audits: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not audits:
        return None
    n = len(audits)
    enc = np.zeros(5, dtype=np.float64)
    upg = np.zeros(5, dtype=np.float64)
    pav = kiosk = spec = anim = spon = proj = turns = vp = 0.0
    for a in audits:
        if "enclosure_sizes" in a:
            enc += np.asarray(a["enclosure_sizes"], dtype=np.float64)
        pav += float(a.get("pavilion_cnt", 0))
        kiosk += float(a.get("kiosk_cnt", 0))
        spec += float(a.get("special_bldg_cnt", 0))
        umask = int(a.get("upgrades_mask", 0)) & 0x1F
        for bit in range(5):
            if (umask >> bit) & 1:
                upg[bit] += 1.0
        anim += float(a.get("animals_played", 0))
        spon += float(a.get("sponsors_played", 0))
        proj += float(a.get("projects_supported", 0))
        turns += float(a.get("turns", 0))
        vp += float(a.get("score", 0))
    tot_b = max(1.0, float(enc.sum()) + pav + kiosk + spec)
    return {
        "n_seats": n,
        "avg_vp": round(vp / n, 2),
        "avg_turns": round(turns / n, 2),
        "enc_sizes_avg": [round(float(x / n), 2) for x in enc],
        "pavilion_avg": round(pav / n, 2),
        "pavilion_share": round(pav / tot_b, 3),
        "kiosk_avg": round(kiosk / n, 2),
        "special_avg": round(spec / n, 2),
        "upgrade_rates": [round(float(x / n), 3) for x in upg],
        "up_sponsors": round(float(upg[4] / n), 3),
        "animals_avg": round(anim / n, 2),
        "sponsors_avg": round(spon / n, 2),
        "projects_avg": round(proj / n, 2),
    }


def run_single_macro_search(
    env: Any,
    model: Any,
    spec: dict[str, Any],
    device: torch.device,
    *,
    det_seed: int = 20261300,
    num_threads: int = 8,
    max_batch_size: int = 2048,
    obs_value: bool = False,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    use_bf16: bool = True,
    use_packed_obs: bool = True,
    cg_runner: CudaGraphPolicyRunner | None = None,
    buf: PinnedStagingBuffer | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one single-move `MacroSearcher` decision (exact `18793` frontend loop!) and return `(result, stats)`."""
    sa = dict(spec)
    enc_v = int(getattr(model, "encoder_version", 18))
    max_seats = int(getattr(model, "max_seats", sa.get("max_seats", 4)))
    sa.setdefault("max_seats", max_seats)
    sa.setdefault("v18_housing", bool(enc_v >= 18))
    sa["privileged"] = not bool(obs_value)
    if obs_value:
        _assert_has_obs_value(model, True)
    sa["use_packed_obs"] = bool(use_packed_obs)

    eff_bs = max(64, int(max_batch_size))
    if buf is None and use_packed_obs:
        buf = PinnedStagingBuffer(
            eff_bs,
            encoder_version=enc_v,
            max_seats=max_seats,
            privileged=(not obs_value),
            option_cap=max(65536, eff_bs * 64),
            pin_memory=(device.type == "cuda"),
        )

    t0 = time.perf_counter()
    searcher = arknova_rs.MacroSearcher(
        env,
        sa,
        det_seed=int(det_seed),
        num_threads=int(num_threads),
        max_batch_size=eff_bs,
    )
    empty_f32 = np.zeros(0, dtype=np.float32)
    gpu_s = rust_s = 0.0
    batches = pol_st = val_st = pv_st = opt_resizes = 0

    if use_packed_obs:
        assert buf is not None
        while not searcher.is_done():
            tr0 = time.perf_counter()
            while True:
                try:
                    nxt = searcher.next_batch_into(buf.rust_dict)
                    break
                except BufferError as exc:
                    msg = str(exc)
                    if "option buffer overflow" not in msg and "M=" not in msg:
                        raise
                    m_match = _OPT_OVERFLOW_RE.search(msg)
                    needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                    buf.ensure_option_cap(needed)
                    opt_resizes += 1
            rust_s += time.perf_counter() - tr0
            if nxt is None:
                break
            kind, bs, tot_opts, pk, _priv = nxt
            batches += 1
            tg0 = time.perf_counter()
            if kind == "policy":
                pol_st += bs
                l_np = _forward_packed_policy_only(model, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg_runner)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                v_np = _forward_packed_value_only(
                    model, buf, bs, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale
                )
            else:
                pv_st += bs
                l_np, v_np = _forward_packed_policy_value(
                    model, buf, bs, tot_opts, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1
    else:
        while not searcher.is_done():
            tr0 = time.perf_counter()
            nxt_u = searcher.next_batch()
            rust_s += time.perf_counter() - tr0
            if nxt_u is None:
                break
            kind, batch = nxt_u
            pk = int(batch.pop("pack_len"))
            bs = int(batch["scalars"].shape[0])
            batches += 1
            tg0 = time.perf_counter()
            if kind == "policy":
                pol_st += bs
                l_np = _forward_unpacked_policy_only(model, batch, pk, device, use_bf16)
                v_np = empty_f32
            elif kind == "value":
                val_st += bs
                l_np = empty_f32
                v_np = _forward_unpacked_value_only(
                    model, batch, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale
                )
            else:
                pv_st += bs
                l_np, v_np = _forward_unpacked_policy_value(
                    model, batch, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w, score_scale=score_scale
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            gpu_s += time.perf_counter() - tg0
            tr1 = time.perf_counter()
            searcher.submit_evals(l_np, v_np)
            rust_s += time.perf_counter() - tr1

    res = searcher.result()
    wall_s = time.perf_counter() - t0
    stats = {
        "wall_ms": round(wall_s * 1000.0, 2),
        "gpu_ms": round(gpu_s * 1000.0, 2),
        "rust_ms": round(rust_s * 1000.0, 2),
        "batches": batches,
        "pol_states": pol_st,
        "val_states": val_st,
        "pv_states": pv_st,
        "option_resizes": opt_resizes,
    }
    return res, stats


def run_macro_u19_h2h(
    label: str,
    model_a: Any,
    model_b: Any,
    device: torch.device,
    *,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    n_players: int = 2,
    n_deals: int = 25,
    seed_base: int = 20261300,
    num_threads: int = 8,
    max_batch_size: int = 2048,
    a_obs_value: bool = False,
    b_obs_value: bool = False,
    a_leaf_mgn_w: float = 0.15,
    b_leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
    ruleset: str = "marine",
    marine_draft: bool = True,
    peaceful: bool = False,
    promo_packs: str = "all",
    use_bf16: bool = True,
    use_packed_obs: bool | None = None,
    cuda_graph_policy: bool = False,
    allow_rocm_graph: bool = False,
) -> dict[str, Any]:
    """Multi-seat (`2P / 3P / 4P`) seat-rotated `MacroH2HRunner` evaluation with full hybrid-rank & EF telemetry."""
    np_int = int(n_players)
    assert 2 <= np_int <= 4, f"n_players must be 2..=4, got {np_int}"
    games: list[tuple[int, int]] = []
    for d in range(int(n_deals)):
        s = int(seed_base) + d
        for seat_a in range(np_int):
            games.append((s, seat_a))

    sa = dict(spec_a)
    sb = dict(spec_b)
    enc_a = int(getattr(model_a, "encoder_version", 18))
    enc_b = int(getattr(model_b, "encoder_version", 18))
    ms_a = int(getattr(model_a, "max_seats", sa.get("max_seats", 4)))
    ms_b = int(getattr(model_b, "max_seats", sb.get("max_seats", 4)))
    sa.setdefault("max_seats", ms_a)
    sb.setdefault("max_seats", ms_b)
    sa.setdefault("v18_housing", bool(enc_a >= 18))
    sb.setdefault("v18_housing", bool(enc_b >= 18))
    if sa.get("kind") in ("macro", "gumbel"):
        sa["privileged"] = not bool(a_obs_value)
        if a_obs_value:
            _assert_has_obs_value(model_a, True)
    if sb.get("kind") in ("macro", "gumbel"):
        sb["privileged"] = not bool(b_obs_value)
        if b_obs_value:
            _assert_has_obs_value(model_b, True)
    if np_int >= 3:
        for sp in (sa, sb):
            if sp.get("kind") == "macro":
                sp["opp_reply_cands"] = 0
                sp["me_next_cands"] = 0

    if use_packed_obs is None:
        packed_active = bool(sa.get("use_packed_obs", True) or sb.get("use_packed_obs", True))
    else:
        packed_active = bool(use_packed_obs)

    eff_bs = max(64, int(max_batch_size))
    runner_kwargs: dict[str, Any] = {
        "det_base_seed": int(seed_base) + 99991,
        "num_threads": int(num_threads),
        "max_batch_size": eff_bs,
        "use_py_rng": False,
        "map_pool": map_pool,
        "b_map_pool": b_map_pool,
        "n_players": np_int,
        "ruleset": str(ruleset),
        "marine_draft": bool(marine_draft),
        "peaceful": bool(peaceful),
        "promo_packs": str(promo_packs),
    }
    runner = arknova_rs.MacroH2HRunner(games, sa, sb, **runner_kwargs)

    saved_fb: list[tuple[Any, Any]] = []
    for mdl in (model_a, model_b):
        if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
            saved_fb.append((mdl, mdl.fixed_board_id))
            mdl.fixed_board_id = None

    buf_a: PinnedStagingBuffer | None = None
    buf_b: PinnedStagingBuffer | None = None
    if packed_active:
        a_priv_alloc = bool(sa.get("kind") in ("macro", "gumbel") and not a_obs_value)
        b_priv_alloc = bool(sb.get("kind") in ("macro", "gumbel") and not b_obs_value)
        init_opt_cap = max(65536, eff_bs * 64)
        pin_mem = device.type == "cuda"
        buf_a = PinnedStagingBuffer(
            eff_bs,
            encoder_version=enc_a,
            max_seats=ms_a,
            privileged=a_priv_alloc,
            option_cap=init_opt_cap,
            pin_memory=pin_mem,
        )
        if enc_b == enc_a and ms_b == ms_a and (b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc)):
            buf_b = buf_a
        else:
            buf_b = PinnedStagingBuffer(
                eff_bs,
                encoder_version=enc_b,
                max_seats=ms_b,
                privileged=b_priv_alloc,
                option_cap=init_opt_cap,
                pin_memory=pin_mem,
            )

    cg_a: CudaGraphPolicyRunner | None = None
    cg_b: CudaGraphPolicyRunner | None = None
    if packed_active and cuda_graph_policy:
        cg_a = CudaGraphPolicyRunner(model_a, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)
        cg_b = cg_a if (model_b is model_a) else CudaGraphPolicyRunner(model_b, use_bf16=use_bf16, allow_rocm=allow_rocm_graph)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    a_pol_st = a_val_st = a_pv_st = 0
    b_pol_st = b_val_st = b_pv_st = 0
    a_batches = b_batches = opt_resizes = 0
    a_gpu_s = b_gpu_s = rust_s = 0.0
    empty_f32 = np.zeros(0, dtype=np.float32)

    try:
        if packed_active:
            assert buf_a is not None and buf_b is not None
            while True:
                tr0 = time.perf_counter()
                while True:
                    try:
                        nxt_p = runner.next_batch_into(
                            buf_a.rust_dict,
                            None if buf_b is buf_a else buf_b.rust_dict,
                        )
                        break
                    except BufferError as exc:
                        msg = str(exc)
                        if "option buffer overflow" not in msg and "M=" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (max(buf_a.option_cap, buf_b.option_cap) * 2)
                        buf_a.ensure_option_cap(needed)
                        if buf_b is not buf_a:
                            buf_b.ensure_option_cap(needed)
                        opt_resizes += 1
                rust_s += time.perf_counter() - tr0
                if nxt_p is None:
                    break
                mid, kind, bs, tot_opts, pk, _priv_flag = nxt_p
                tg0 = time.perf_counter()
                if mid == 0:
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_packed_policy_only(model_a, buf_a, bs, tot_opts, pk, device, use_bf16, cg_runner=cg_a)
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_packed_value_only(
                            model_a, buf_a, bs, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w, score_scale=score_scale
                        )
                    else:
                        a_pv_st += bs
                        l_np, v_np = _forward_packed_policy_value(
                            model_a, buf_a, bs, tot_opts, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w, score_scale=score_scale
                        )
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_packed_policy_only(model_b, buf_b, bs, tot_opts, pk, device, use_bf16, cg_runner=cg_b)
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_packed_value_only(
                            model_b, buf_b, bs, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w, score_scale=score_scale
                        )
                    else:
                        b_pv_st += bs
                        l_np, v_np = _forward_packed_policy_value(
                            model_b, buf_b, bs, tot_opts, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w, score_scale=score_scale
                        )
                    b_gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
        else:
            while True:
                tr0 = time.perf_counter()
                nxt = runner.next_batch()
                rust_s += time.perf_counter() - tr0
                if nxt is None:
                    break
                mid, kind, batch = nxt
                pk = int(batch.pop("pack_len"))
                bs = int(batch["scalars"].shape[0])
                tg0 = time.perf_counter()
                if mid == 0:
                    a_batches += 1
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_unpacked_policy_only(model_a, batch, pk, device, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_unpacked_value_only(
                            model_a, batch, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w, score_scale=score_scale
                        )
                    else:
                        a_pv_st += bs
                        l_np, v_np = _forward_unpacked_policy_value(
                            model_a, batch, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w, score_scale=score_scale
                        )
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_unpacked_policy_only(model_b, batch, pk, device, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_unpacked_value_only(
                            model_b, batch, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w, score_scale=score_scale
                        )
                    else:
                        b_pv_st += bs
                        l_np, v_np = _forward_unpacked_policy_value(
                            model_b, batch, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w, score_scale=score_scale
                        )
                    b_gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
    finally:
        for mdl, fb in saved_fb:
            mdl.fixed_board_id = fb

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    raw = runner.results()
    tel = runner.telemetry()
    n_games = len(games)
    assert len(raw) == n_games, f"Expected {n_games} results, got {len(raw)}"

    wins = losses = ties = failed = truncated = 0
    win_shares: list[float] = []
    hyb_all: list[float] = []
    rnk_all: list[float] = []
    mgn_all: list[float] = []
    ef_a_all: list[float] = []
    ef_opp_all: list[float] = []
    audits_a: list[dict[str, Any]] = []
    audits_opp: list[dict[str, Any]] = []

    by_seat_acc: dict[int, dict[str, list[float]]] = {
        s: {"wr": [], "hyb": [], "rnk": [], "mgn": [], "ef_a": [], "def": []} for s in range(np_int)
    }
    by_map_acc: dict[str, dict[str, list[float]]] = {}
    per_game_rows: list[dict[str, Any]] = []

    deal_wr: list[float] = []
    deal_hyb: list[float] = []
    deal_rnk: list[float] = []
    deal_mgn: list[float] = []
    deal_def: list[float] = []

    for d in range(int(n_deals)):
        d_wr: list[float] = []
        d_hyb: list[float] = []
        d_rnk: list[float] = []
        d_mgn: list[float] = []
        d_def: list[float] = []
        for s_off in range(np_int):
            r = raw[d * np_int + s_off]
            a_seat = int(r["seat_a"])
            scores = [int(x) for x in r["scores"][:np_int]]
            winners = [int(x) for x in r["winners"]]
            seats_info = r.get("seats") or []
            mname = str(r.get("map_name", "map0"))
            if r.get("truncated", False):
                truncated += 1
                per_game_rows.append({"seed": int(r["seed"]), "seat_a": a_seat, "map": mname, "status": "truncated"})
                continue

            if a_seat in winners:
                if len(winners) == 1:
                    wins += 1
                    ws = 1.0
                else:
                    ties += 1
                    ws = 1.0 / float(len(winners))
            else:
                losses += 1
                ws = 0.0

            # Exact Rust `hybrid_rank_outcomes_and_margins` (cross-checked against Python mirror!)
            tbs = [int(seats_info[i].get("projects_supported", 0)) for i in range(np_int)] if len(seats_info) >= np_int else [0] * np_int
            py_outs, py_mgns, py_rnks = hybrid_rank_outcomes_and_margins_py(scores, tbs)
            if "outcomes" in r and "margins" in r and "ranks" in r:
                hyb_a = float(r["outcomes"][a_seat])
                mgn_a = float(r["margins"][a_seat])
                rnk_a = float(r["ranks"][a_seat])
                assert abs(hyb_a - py_outs[a_seat]) <= 1e-5, (
                    f"hybrid_rank outcome mismatch: rust={hyb_a} vs py={py_outs[a_seat]} (scores={scores}, tb={tbs})"
                )
                assert abs(mgn_a - py_mgns[a_seat]) <= 1e-5, (
                    f"margin mismatch: rust={mgn_a} vs py={py_mgns[a_seat]}"
                )
            else:
                hyb_a = py_outs[a_seat]
                rnk_a = py_rnks[a_seat]
                mgn_a = py_mgns[a_seat]

            win_shares.append(ws)
            hyb_all.append(hyb_a)
            rnk_all.append(rnk_a)
            mgn_all.append(mgn_a)
            d_wr.append(ws)
            d_hyb.append(hyb_a)
            d_rnk.append(rnk_a)
            d_mgn.append(mgn_a)

            ef_a = ef_opp_mean = delta_ef = None
            if len(seats_info) >= np_int:
                aud_a = seats_info[a_seat]
                audits_a.append(aud_a)
                ef_a = (float(aud_a["score"]) + 114.0) / max(1.0, float(aud_a["turns"]))
                ef_a_all.append(ef_a)
                opp_efs = []
                for j in range(np_int):
                    if j != a_seat:
                        audits_opp.append(seats_info[j])
                        oef = (float(seats_info[j]["score"]) + 114.0) / max(1.0, float(seats_info[j]["turns"]))
                        opp_efs.append(oef)
                        ef_opp_all.append(oef)
                ef_opp_mean = float(np.mean(opp_efs))
                delta_ef = ef_a - ef_opp_mean
                d_def.append(delta_ef)

            by_seat_acc[a_seat]["wr"].append(ws)
            by_seat_acc[a_seat]["hyb"].append(hyb_a)
            by_seat_acc[a_seat]["rnk"].append(rnk_a)
            by_seat_acc[a_seat]["mgn"].append(mgn_a)
            if ef_a is not None and delta_ef is not None:
                by_seat_acc[a_seat]["ef_a"].append(ef_a)
                by_seat_acc[a_seat]["def"].append(delta_ef)

            bm = by_map_acc.setdefault(mname, {"wr": [], "hyb": [], "rnk": [], "mgn": [], "ef_a": [], "def": []})
            bm["wr"].append(ws)
            bm["hyb"].append(hyb_a)
            bm["rnk"].append(rnk_a)
            bm["mgn"].append(mgn_a)
            if ef_a is not None and delta_ef is not None:
                bm["ef_a"].append(ef_a)
                bm["def"].append(delta_ef)

            per_game_rows.append(
                {
                    "seed": int(r["seed"]),
                    "seat_a": a_seat,
                    "map": mname,
                    "scores": scores,
                    "winners": winners,
                    "hyb_a": round(hyb_a, 4),
                    "rank_a": round(rnk_a, 2),
                    "margin_a": round(mgn_a, 1),
                    "ef_a": round(ef_a, 4) if ef_a is not None else None,
                    "delta_ef": round(delta_ef, 4) if delta_ef is not None else None,
                }
            )

        if len(d_wr) == np_int:
            deal_wr.append(float(np.mean(d_wr)))
            deal_hyb.append(float(np.mean(d_hyb)))
            deal_rnk.append(float(np.mean(d_rnk)))
            deal_mgn.append(float(np.mean(d_mgn)))
            if len(d_def) == np_int:
                deal_def.append(float(np.mean(d_def)))

    assert wins + losses + ties + failed + truncated == n_games

    def _paired_stats(vals: list[float], null_val: float = 0.0) -> tuple[float, float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0, 1.0
        mu = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        t = (mu - null_val) / max(se, 1e-9) if len(vals) > 1 else 0.0
        return mu, se, t, _two_sided_p(t)

    wr_mean, se_wr, t_wr, p_wr = _paired_stats(deal_wr, null_val=(1.0 / float(np_int)))
    hyb_mean, se_hyb, t_hyb, p_hyb = _paired_stats(deal_hyb, null_val=0.0)
    rnk_mean, se_rnk, _, _ = _paired_stats(deal_rnk, null_val=(0.5 * (np_int + 1)))
    mgn_mean, se_mgn, t_mgn, p_mgn = _paired_stats(deal_mgn, null_val=0.0)
    def_mean, se_def, t_def, p_def = _paired_stats(deal_def, null_val=0.0)

    agg_a = _aggregate_seat_audits(audits_a)
    agg_opp = _aggregate_seat_audits(audits_opp)
    ef_ratio_a = (
        (float(agg_a["avg_vp"]) + 114.0) / max(1e-9, float(agg_a["avg_turns"]))
        if agg_a is not None
        else None
    )
    ef_ratio_opp = (
        (float(agg_opp["avg_vp"]) + 114.0) / max(1e-9, float(agg_opp["avg_turns"]))
        if agg_opp is not None
        else None
    )

    by_seat = {
        str(s): {
            "games": len(v["wr"]),
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "hybrid_outcome": round(float(np.mean(v["hyb"])), 4) if v["hyb"] else 0.0,
            "avg_rank": round(float(np.mean(v["rnk"])), 3) if v["rnk"] else 0.0,
            "vp_margin": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for s, v in by_seat_acc.items()
    }
    by_map = {
        mn: {
            "games": len(v["wr"]),
            "win_rate": round(float(np.mean(v["wr"])), 4) if v["wr"] else 0.0,
            "hybrid_outcome": round(float(np.mean(v["hyb"])), 4) if v["hyb"] else 0.0,
            "avg_rank": round(float(np.mean(v["rnk"])), 3) if v["rnk"] else 0.0,
            "vp_margin": round(float(np.mean(v["mgn"])), 2) if v["mgn"] else 0.0,
            "ef_game_a": round(float(np.mean(v["ef_a"])), 4) if v["ef_a"] else None,
            "delta_ef": round(float(np.mean(v["def"])), 4) if v["def"] else None,
        }
        for mn, v in sorted(by_map_acc.items())
    }

    summary: dict[str, Any] = {
        "label": label,
        "n_players": np_int,
        "ruleset": str(ruleset),
        "marine_draft": bool(marine_draft),
        "peaceful": bool(peaceful),
        "promo_packs": str(promo_packs),
        "n_deals": int(n_deals),
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": round(float(np.mean(win_shares)) if win_shares else 0.0, 4),
        "paired_wr": round(wr_mean, 4),
        "se_wr": round(se_wr, 4),
        "p_wr": round(p_wr, 6),
        "hybrid_outcome": round(hyb_mean, 4),
        "se_hybrid": round(se_hyb, 4),
        "t_hybrid": round(t_hyb, 3),
        "p_hybrid": round(p_hyb, 6),
        "avg_rank": round(rnk_mean, 3),
        "se_rank": round(se_rnk, 3),
        "paired_vp": round(mgn_mean, 3),
        "se_vp": round(se_mgn, 3),
        "t_vp": round(t_mgn, 3),
        "p_vp": round(p_mgn, 6),
        "ef": {
            "ef_game_a": round(float(np.mean(ef_a_all)), 4) if ef_a_all else None,
            "ef_game_opp": round(float(np.mean(ef_opp_all)), 4) if ef_opp_all else None,
            "paired_delta_ef": round(def_mean, 4),
            "se_delta_ef": round(se_def, 4),
            "t_delta_ef": round(t_def, 3),
            "p_delta_ef": round(p_def, 6),
            "ef_ratio_a": round(ef_ratio_a, 4) if ef_ratio_a is not None else None,
            "ef_ratio_opp": round(ef_ratio_opp, 4) if ef_ratio_opp is not None else None,
            "delta_ef_ratio": round(ef_ratio_a - ef_ratio_opp, 4) if (ef_ratio_a is not None and ef_ratio_opp is not None) else None,
        },
        "by_seat": by_seat,
        "by_map": by_map,
        "audit_a": agg_a,
        "audit_opp": agg_opp,
        "telemetry": tel,
        "perf": {
            "elapsed_s": round(dt, 2),
            "s_per_game": round(dt / max(1, n_games), 2),
            "a_gpu_s": round(a_gpu_s, 2),
            "b_gpu_s": round(b_gpu_s, 2),
            "rust_s": round(rust_s, 2),
            "a_batches": a_batches,
            "b_batches": b_batches,
            "a_pol_states": a_pol_st,
            "a_val_states": a_val_st,
            "a_pv_states": a_pv_st,
            "b_pol_states": b_pol_st,
            "b_val_states": b_val_st,
            "b_pv_states": b_pv_st,
            "option_resizes": opt_resizes,
            "packed_active": packed_active,
            "cg_a": cg_a.stats() if cg_a is not None else None,
            "cg_b": cg_b.stats() if (cg_b is not None and cg_b is not cg_a) else None,
        },
        "per_game": per_game_rows,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 1.9 Universal MacroSearch v4.3 / v4.3-MP Benchmark Harness.")
    ap.add_argument("--ckpt-a", type=str, required=True, help="Seat A checkpoint (e.g. arkos_1.9_universal_600m.pt)")
    ap.add_argument("--ckpt-b", type=str, default="", help="Opponent seats checkpoint (default: same as --ckpt-a)")
    ap.add_argument("--n-players", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--preset-a", type=str, default="v43", choices=["v43", "light", "greedy"])
    ap.add_argument("--preset-b", type=str, default="greedy", choices=["v43", "light", "greedy"])
    ap.add_argument("--n-deals", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20261300)
    ap.add_argument("--maps", type=str, default="25maps", help="Comma-separated maps or preset (map0, 10maps, 25maps)")
    ap.add_argument("--ruleset", type=str, default="marine", choices=["marine", "base"])
    ap.add_argument("--no-marine-draft", action="store_true", default=False)
    ap.add_argument("--peaceful", action="store_true", default=False)
    ap.add_argument("--promo-packs", type=str, default="all")
    ap.add_argument("--a-obs-value", action="store_true", default=False)
    ap.add_argument("--b-obs-value", action="store_true", default=False)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--unpacked", action="store_true", default=False)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    ap.add_argument("--allow-rocm-graph", action="store_true", default=False)
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--allow-holdout-seed", action="store_true", default=False)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if not args.allow_holdout_seed:
        assert_non_holdout_seed(args.seed_base, args.n_deals)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    map_pool = [t.strip() for t in args.maps.split(",") if t.strip()]

    with coop_gpu_lock(f"run_macro_u19 {args.n_players}P {args.preset_a}_vs_{args.preset_b}", device=device):
        model_a, _ = load_ppo_checkpoint(args.ckpt_a, device, use_ema=True)
        model_a.eval()
        if args.ckpt_b.strip() and Path(args.ckpt_b).resolve() != Path(args.ckpt_a).resolve():
            model_b, _ = load_ppo_checkpoint(args.ckpt_b, device, use_ema=True)
            model_b.eval()
        else:
            model_b = model_a

        ms_a = int(getattr(model_a, "max_seats", 4))
        ms_b = int(getattr(model_b, "max_seats", 4))
        spec_a = build_u19_macro_spec(
            args.n_players, preset=args.preset_a, max_seats=ms_a, v18_housing=(int(getattr(model_a, "encoder_version", 18)) >= 18), obs_value=args.a_obs_value
        )
        spec_b = build_u19_macro_spec(
            args.n_players, preset=args.preset_b, max_seats=ms_b, v18_housing=(int(getattr(model_b, "encoder_version", 18)) >= 18), obs_value=args.b_obs_value
        )

        res = run_macro_u19_h2h(
            f"U19_{args.n_players}P_{args.preset_a}_vs_{args.preset_b}",
            model_a,
            model_b,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_players=args.n_players,
            n_deals=args.n_deals,
            seed_base=args.seed_base,
            num_threads=args.threads,
            max_batch_size=args.max_batch_size,
            a_obs_value=args.a_obs_value,
            b_obs_value=args.b_obs_value,
            map_pool=map_pool,
            ruleset=args.ruleset,
            marine_draft=(not args.no_marine_draft),
            peaceful=args.peaceful,
            promo_packs=args.promo_packs,
            use_bf16=use_bf16,
            use_packed_obs=(not args.unpacked),
            cuda_graph_policy=args.cuda_graph_policy,
            allow_rocm_graph=args.allow_rocm_graph,
        )

    ef = res["ef"]
    print(
        f"[{res['label']}] {res['n_games']}g ({res['wins']}W-{res['losses']}L-{res['ties']}T, fail={res['failed']}, trunc={res['truncated']}) | "
        f"WR={res['win_rate']*100:.1f}% | Hyb={res['hybrid_outcome']:+.4f}±{res['se_hybrid']:.4f} (p={res['p_hybrid']:.4f}) | "
        f"Rank={res['avg_rank']:.2f} | VP={res['paired_vp']:+.2f}±{res['se_vp']:.2f} | "
        f"EF={ef['ef_game_a']} vs {ef['ef_game_opp']} (dEF={ef['paired_delta_ef']:+.4f}±{ef['se_delta_ef']:.4f}) | "
        f"{res['perf']['s_per_game']:.2f}s/g",
        flush=True,
    )
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
