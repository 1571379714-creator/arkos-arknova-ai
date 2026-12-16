#!/usr/bin/env python3
"""MacroSearch v4.2 Head-to-Head Benchmark Harness (`python/search/run_macro_bench.py`).

Supports BOTH:
  - Zero-copy packed inference (`use_packed_obs=True`) via `PinnedStagingBuffer` +
    `MacroH2HRunner.next_batch_into(...)` (eliminating per-batch `pin_memory()`, unpacked
    dense `sets`/`set_extras` allocations, and GPU `_unpack_to_packed` argsorts!).
  - Legacy unpacked inference (`use_packed_obs=False`) via `MacroH2HRunner.next_batch(...)`
    for apples-to-apples `v4.1` baseline benchmarking.

Exact Packed Buffer Contract (`run_macro_bench.py` <-> `buffers.py` <-> `model_ppo.py`):
  - State keys written in-place by Rust `encode_batch_packed_into`:
      `scalars` (f32, [B, 429]), `context` (i16, [B, 2]),
      `packed_card_ids` (i16, 1D prefix [B*pk] -> view(B, pk)),
      `packed_set_extras` (f32, 1D prefix [B*pk*se_dim] -> view(B, pk, se_dim); se_dim=9 v18 / 4 v17),
      `packed_slot_kind` (u8, 1D prefix [B*pk] -> view(B, pk)),
      `maps_dyn` (u8, [B, 2, 58, cell_dim]; cell_dim=13 v18 / 11 v17),
      `maps_bid` (i16, [B, 2]).
  - Privileged keys (ONLY when `privileged=True` on `value` / `policy_value`):
      `priv_sets` (i16, [B, 38]), `priv_positions` (f32, [B, 38, 1]), `priv_scalars` (f32, [B, 21]).
  - Option keys (ONLY when `kind != "value"`, skipped completely for `ValueOnly`):
      `counts` (i32, [B]), `option_words` (i16, [M, 3]), `option_cards` (i16, [M, 5]),
      `option_numbers` (f32, [M, 15]), `option_cell_ids` (u8, [M, 5]),
      `option_packed_slots` (i16, [M, 5]), `option_build_cat` (u8, [M]), `owner` (i32, [M]).

Safety & Isolation:
  - NEVER overrides `ARKNOVA_RS_ROOT` / `ARKNOVA_ORACLE_ROOT` or prepends ahead of isolated
    `PYTHONPATH` / `/content/research_opt/pylibs`.
  - P0-SAFETY: Hard-raises `ValueError` whenever `obs_only=True` is requested on a model
    lacking `obs_value_trunk` (never silently falls back to `V_world(priv=0)`!).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Respect pre-configured environment / isolated PYTHONPATH without hijacking sys.path[0]
_THIS_REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("ARKNOVA_RS_ROOT", str(_THIS_REPO))
for _candidate in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import (
    UNPACKED_POL_KEYS,
    _UNPACKED_VAL_KEYS,
    _forward_policy_only,
    _forward_policy_value,
    _summarize_paired,
    _to_tensors_pol,
    format_eval_line,
    load_any_model,
)
from python.search.cuda_graph_policy import CudaGraphPolicyRunner

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")


def _assert_has_obs_value(model: Any, obs_only: bool) -> None:
    """P0-SAFETY guard: refuse silent fallback to privileged V_world(priv=0) when obs_only=True."""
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


def _blend_leaf_value(vw: torch.Tensor, vm: torch.Tensor, leaf_mgn_w: float) -> torch.Tensor:
    w_m = float(leaf_mgn_w)
    return (1.0 - w_m) * vw.float().clamp(-1.0, 1.0) + w_m * torch.tanh(vm.float() / 20.0)


def forward_value_only(
    model: Any,
    batch: dict[str, Any],
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_w: float = 0.15,
) -> np.ndarray:
    """Legacy unpacked value-only forward for `FastArkNovaPPONet` (with P0-SAFETY obs_only guard)."""
    _assert_has_obs_value(model, obs_only)
    is_cuda = device.type == "cuda"
    keys = UNPACKED_POL_KEYS if obs_only else _UNPACKED_VAL_KEYS
    val_keys = tuple(k for k in keys if not k.startswith("option_") and k not in ("counts", "owner"))
    tbatch = _to_tensors_pol(batch, device, keys=val_keys)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=obs_only)
        v_leaf = _blend_leaf_value(vw, vm, leaf_mgn_w)
    return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)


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
    tbatch = buf.to_gpu(
        device,
        n=n,
        m=m,
        pack_len=pack_len,
        include_priv=False,
        include_options=True,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        logp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
    return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)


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
) -> np.ndarray:
    _assert_has_obs_value(model, obs_only)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(
        device,
        n=n,
        m=0,
        pack_len=pack_len,
        include_priv=(not obs_only),
        include_options=False,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        vw, vm = model.forward_value(tbatch, pack_len=pack_len, obs_only=obs_only)
        v_leaf = _blend_leaf_value(vw, vm, leaf_mgn_w)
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
) -> tuple[np.ndarray, np.ndarray]:
    _assert_has_obs_value(model, obs_only)
    is_cuda = device.type == "cuda"
    tbatch = buf.to_gpu(
        device,
        n=n,
        m=m,
        pack_len=pack_len,
        include_priv=(not obs_only),
        include_options=True,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        cards, card_tok, inputs, actor_cells, p_opt_slots = model._encode_state(tbatch, pack_len=pack_len)
        state = model.policy_trunk(inputs)
        logp, _, _ = model._score_options(
            tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
        )
        # P1-T3.1: Route through single canonical `model._apply_value_heads` so Vrank refiners
        # are NEVER silently bypassed on PolicyAndValue batches!
        if hasattr(model, "_apply_value_heads"):
            vw, vm, _ = model._apply_value_heads(tbatch, cards, inputs, obs_only=obs_only)
        elif obs_only:
            o_state = model.obs_value_trunk(inputs)
            vw, vm = model.value_from_logits(
                model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
            )
        else:
            v_state = model._encode_value_state(tbatch, cards, inputs)
            vw, vm = model.value_from_logits(
                model.val_head(v_state), model.mgn_head(v_state), batch=tbatch
            )
        v_leaf = _blend_leaf_value(vw, vm, leaf_mgn_w)
    return (
        np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32),
    )


def _set_vrank_toggle(model: Any, flag: bool | None) -> None:
    if flag is not None and hasattr(model, "apply_vrank"):
        model.apply_vrank = bool(flag)


def run_macro_h2h(
    label: str,
    model_a: Any,
    kind_a: str,
    model_b: Any,
    kind_b: str,
    device: torch.device,
    *,
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    n_deals: int = 100,
    seed_base: int = 20261300,
    num_threads: int = 6,
    max_batch_size: int = 2048,
    a_obs_value: bool = False,
    b_obs_value: bool = False,
    a_leaf_mgn_w: float = 0.15,
    b_leaf_mgn_w: float = 0.15,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
    use_packed_obs: bool | None = None,
    use_bf16: bool = True,
    apply_vrank_a: bool | None = None,
    apply_vrank_b: bool | None = None,
    cuda_graph_policy: bool = False,
) -> dict[str, Any]:
    """Run paired MacroSearch / Gumbel / Greedy Head-to-Head evaluation (2 * n_deals games)."""
    games = [(int(seed_base) + d, s) for d in range(int(n_deals)) for s in (0, 1)]
    sa = dict(spec_a)
    sb = dict(spec_b)
    enc_a = int(getattr(model_a, "encoder_version", 17))
    enc_b = int(getattr(model_b, "encoder_version", 17))
    sa.setdefault("v18_housing", bool(enc_a >= 18))
    sb.setdefault("v18_housing", bool(enc_b >= 18))
    if sa.get("kind") in ("macro", "gumbel"):
        sa["privileged"] = not a_obs_value
        if a_obs_value:
            _assert_has_obs_value(model_a, True)
    if sb.get("kind") in ("macro", "gumbel"):
        sb["privileged"] = not b_obs_value
        if b_obs_value:
            _assert_has_obs_value(model_b, True)

    if use_packed_obs is None:
        packed_requested = bool(sa.get("use_packed_obs", False) or sb.get("use_packed_obs", False))
    else:
        packed_requested = bool(use_packed_obs)
    packed_active = packed_requested and (kind_a == "ppo") and (kind_b == "ppo")

    eff_max_bs = max(64, int(max_batch_size))
    runner = arknova_rs.MacroH2HRunner(
        games,
        sa,
        sb,
        det_base_seed=int(seed_base) + 99991,
        num_threads=int(num_threads),
        max_batch_size=eff_max_bs,
        use_py_rng=False,
        map_pool=map_pool,
        b_map_pool=b_map_pool,
    )

    need_dynamic_board = bool(b_map_pool) or (
        bool(map_pool) and (len(map_pool) > 1 or map_pool[0].lower() != "map0")
    )
    saved_fb: list[tuple[Any, Any]] = []
    if need_dynamic_board:
        for mdl in (model_a, model_b):
            if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
                saved_fb.append((mdl, mdl.fixed_board_id))
                mdl.fixed_board_id = None

    saved_vrank: list[tuple[Any, bool]] = []
    seen_ids: set[int] = set()
    for mdl in (model_a, model_b):
        if id(mdl) not in seen_ids and hasattr(mdl, "apply_vrank"):
            seen_ids.add(id(mdl))
            saved_vrank.append((mdl, bool(mdl.apply_vrank)))

    buf_a: PinnedStagingBuffer | None = None
    buf_b: PinnedStagingBuffer | None = None
    if packed_active:
        a_priv_alloc = bool(sa.get("kind") in ("macro", "gumbel") and not a_obs_value)
        b_priv_alloc = bool(sb.get("kind") in ("macro", "gumbel") and not b_obs_value)
        init_opt_cap = max(65536, eff_max_bs * 64)
        pin_mem = device.type == "cuda"
        buf_a = PinnedStagingBuffer(
            eff_max_bs,
            encoder_version=enc_a,
            max_seats=2,
            privileged=a_priv_alloc,
            option_cap=init_opt_cap,
            pin_memory=pin_mem,
        )
        if enc_b == enc_a and (b_priv_alloc == a_priv_alloc or (not b_priv_alloc and a_priv_alloc)):
            buf_b = buf_a
        else:
            buf_b = PinnedStagingBuffer(
                eff_max_bs,
                encoder_version=enc_b,
                max_seats=2,
                privileged=b_priv_alloc,
                option_cap=init_opt_cap,
                pin_memory=pin_mem,
            )

    cg_a: CudaGraphPolicyRunner | None = None
    cg_b: CudaGraphPolicyRunner | None = None
    if packed_active and cuda_graph_policy:
        cg_a = CudaGraphPolicyRunner(model_a, use_bf16=use_bf16)
        cg_b = cg_a if (model_b is model_a) else CudaGraphPolicyRunner(model_b, use_bf16=use_bf16)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    a_pol_st = a_val_st = a_pv_st = 0
    b_pol_st = b_val_st = b_pv_st = 0
    a_batches = b_batches = 0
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
                        if "option buffer overflow" not in msg:
                            raise
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (max(buf_a.option_cap, buf_b.option_cap) * 2)
                        buf_a.ensure_option_cap(needed)
                        if buf_b is not buf_a:
                            buf_b.ensure_option_cap(needed)
                rust_s += time.perf_counter() - tr0
                if nxt_p is None:
                    break
                mid, kind, bs, tot_opts, pk, _priv_flag = nxt_p
                tg0 = time.perf_counter()
                if mid == 0:
                    a_batches += 1
                    _set_vrank_toggle(model_a, apply_vrank_a)
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_packed_policy_only(
                            model_a, buf_a, bs, tot_opts, pk, device, use_bf16, cg_runner=cg_a
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_packed_value_only(
                            model_a, buf_a, bs, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w
                        )
                    else:
                        a_pv_st += bs
                        l_np, v_np = _forward_packed_policy_value(
                            model_a, buf_a, bs, tot_opts, pk, device, use_bf16,
                            obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w,
                        )
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    _set_vrank_toggle(model_b, apply_vrank_b)
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_packed_policy_only(
                            model_b, buf_b, bs, tot_opts, pk, device, use_bf16, cg_runner=cg_b
                        )
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np = _forward_packed_value_only(
                            model_b, buf_b, bs, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w
                        )
                    else:
                        b_pv_st += bs
                        l_np, v_np = _forward_packed_policy_value(
                            model_b, buf_b, bs, tot_opts, pk, device, use_bf16,
                            obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w,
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
                    _set_vrank_toggle(model_a, apply_vrank_a)
                    if kind == "policy":
                        a_pol_st += bs
                        l_np = _forward_policy_only(model_a, kind_a, batch, pk, device, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        a_val_st += bs
                        l_np = empty_f32
                        v_np = forward_value_only(
                            model_a, batch, pk, device, use_bf16, obs_only=a_obs_value, leaf_mgn_w=a_leaf_mgn_w
                        )
                    else:
                        a_pv_st += bs
                        l_np, v_np = _forward_policy_value(
                            model_a, kind_a, batch, pk, device, use_bf16,
                            obs_only=a_obs_value, leaf_mgn_weight=a_leaf_mgn_w,
                        )
                    a_gpu_s += time.perf_counter() - tg0
                else:
                    b_batches += 1
                    _set_vrank_toggle(model_b, apply_vrank_b)
                    if kind == "policy":
                        b_pol_st += bs
                        l_np = _forward_policy_only(model_b, kind_b, batch, pk, device, use_bf16)
                        v_np = empty_f32
                    elif kind == "value":
                        b_val_st += bs
                        l_np = empty_f32
                        v_np = forward_value_only(
                            model_b, batch, pk, device, use_bf16, obs_only=b_obs_value, leaf_mgn_w=b_leaf_mgn_w
                        )
                    else:
                        b_pv_st += bs
                        l_np, v_np = _forward_policy_value(
                            model_b, kind_b, batch, pk, device, use_bf16,
                            obs_only=b_obs_value, leaf_mgn_weight=b_leaf_mgn_w,
                        )
                    b_gpu_s += time.perf_counter() - tg0
                tr1 = time.perf_counter()
                runner.submit_evals(l_np, v_np)
                rust_s += time.perf_counter() - tr1
    finally:
        for mdl, fb in saved_fb:
            mdl.fixed_board_id = fb
        for mdl, vr in saved_vrank:
            mdl.apply_vrank = vr

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    raw = runner.results()
    tel = runner.telemetry()

    records: list[dict[str, Any]] = []
    per_game_margins: list[list[Any]] = []
    for r in raw:
        a_seat = int(r["seat_a"])
        o_seat = 1 - a_seat
        sc = r["scores"]
        w = r["winners"]
        if r.get("truncated", False):
            status, outcome, margin = "truncated", None, None
        else:
            status = "finished"
            margin = int(sc[a_seat] - sc[o_seat])
            outcome = ("tie" if len(w) > 1 else "win") if a_seat in w else "loss"
        records.append(
            {
                "status": status,
                "outcome": outcome,
                "margin": margin,
                "map_name": r.get("map_name", "map0"),
                "audit_seat": r["seats"][a_seat],
            }
        )
        per_game_margins.append(
            [
                int(r["seed"]),
                a_seat,
                str(r.get("map_name", "map0")),
                int(sc[a_seat]),
                int(sc[o_seat]),
                outcome or "truncated",
            ]
        )
    s = _summarize_paired(records, int(n_deals))
    s["per_game_margins"] = per_game_margins
    map_names_seen = sorted({rec["map_name"] for rec in records})
    if len(map_names_seen) > 1:
        by_map: dict[str, dict[str, Any]] = {}
        for mn in map_names_seen:
            sub = [rec for rec in records if rec["map_name"] == mn]
            fin = [rec for rec in sub if rec["status"] == "finished"]
            w_cnt = sum(1 for rec in fin if rec["outcome"] == "win")
            l_cnt = sum(1 for rec in fin if rec["outcome"] == "loss")
            t_cnt = sum(1 for rec in fin if rec["outcome"] == "tie")
            wr = (w_cnt + 0.5 * t_cnt) / max(1, len(fin))
            vp_m = float(np.mean([rec["margin"] for rec in fin])) if fin else 0.0
            by_map[mn] = {
                "games": len(fin),
                "wins": w_cnt,
                "losses": l_cnt,
                "ties": t_cnt,
                "win_rate": round(wr, 4),
                "vp_margin": round(vp_m, 2),
            }
        s["by_map"] = by_map

    a_tot = a_pol_st + a_val_st + a_pv_st
    b_tot = b_pol_st + b_val_st + b_pv_st
    a_decs = max(1, int(tel["decisions_a"]))
    s["elapsed_s"] = round(dt, 2)
    s["s_per_game"] = round(dt / (2 * int(n_deals)), 4)
    s["a_ms_per_dec"] = round(1000.0 * (a_gpu_s + rust_s * (a_tot / max(1, a_tot + b_tot))) / a_decs, 3)
    s["a_nn_fwd_per_dec"] = round(a_tot / a_decs, 2)
    s["a_pol_states"] = a_pol_st
    s["a_val_states"] = a_val_st
    s["a_pv_states"] = a_pv_st
    s["a_avg_bs"] = round(a_tot / max(1, a_batches), 1)
    s["a_gpu_s"] = round(a_gpu_s, 2)
    s["b_gpu_s"] = round(b_gpu_s, 2)
    s["rust_s"] = round(rust_s, 2)
    s["use_packed_obs"] = packed_active
    s["cuda_graph_policy"] = bool(cg_a is not None)
    if cg_a is not None:
        s["cuda_graph_stats_a"] = cg_a.stats()
    s["terminal_anchor_mode_a"] = int(sa.get("terminal_anchor_mode", 0))
    s["use_public_info_v2_a"] = bool(sa.get("use_public_info_v2", False))
    s["force_expand_all_upgrades_a"] = bool(sa.get("force_expand_all_upgrades", False))
    s["upgrade_prior_weight_a"] = float(sa.get("upgrade_prior_weight", -1.0))
    first_upg_names = ("animals", "build", "cards", "association", "sponsors")
    first_upg_counts = {name: 0 for name in first_upg_names}
    first_upg_counts["none"] = 0
    for rec in records:
        fut = int(rec["audit_seat"].get("first_upg_taken", 255))
        if 0 <= fut < 5:
            first_upg_counts[first_upg_names[fut]] += 1
        else:
            first_upg_counts["none"] += 1
    s["first_upg_counts_a"] = first_upg_counts
    s["telemetry"] = {
        "decisions_a": int(tel["decisions_a"]),
        "searches_a": int(tel["searches_a"]),
        "verified_a": int(tel.get("verified_a", 0)),
        "overrides_a": int(tel["overrides_a"]),
        "terminal_leaf_pct": round(100.0 * tel["terminal_leaves_a"] / max(1, tel["total_leaves_a"]), 1),
        "avg_rollout_steps": round(tel["rollout_steps_a"] / max(1, tel["total_leaves_a"]), 1),
        "by_frame_a": tel["by_frame_a"],
    }
    if "upgrade_switch_counts" in tel:
        s["telemetry"]["upgrade_switch_counts"] = [int(x) for x in tel["upgrade_switch_counts"]]
    if tel.get("uow_1w_probes"):
        s["telemetry"]["uow_1w_probes"] = tel["uow_1w_probes"]
    s["apply_vrank_a"] = apply_vrank_a
    s["apply_vrank_b"] = apply_vrank_b
    s["backend"] = label
    print(format_eval_line(label, s), flush=True)
    t = s["telemetry"]
    print(
        f"    Perf: {dt:.1f}s ({s['s_per_game']:.3f}s/g) | packed={packed_active} | "
        f"cg={s['cuda_graph_policy']} | A={s['a_ms_per_dec']:.2f}ms/dec | "
        f"A_NN/dec={s['a_nn_fwd_per_dec']:.1f} (pol={a_pol_st:,} val={a_val_st:,} bs={s['a_avg_bs']}) | "
        f"GPU_A={a_gpu_s:.1f}s Rust={rust_s:.1f}s",
        flush=True,
    )
    print(
        f"    Search: searched={t['searches_a']}/{t['decisions_a']} "
        f"({100 * t['searches_a'] / max(1, t['decisions_a']):.1f}%) | "
        f"overrides={t['overrides_a']} ({100 * t['overrides_a'] / max(1, t['searches_a']):.1f}%) | "
        f"term_leaves={t['terminal_leaf_pct']}% | avg_roll_steps={t['avg_rollout_steps']}",
        flush=True,
    )
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MacroSearch Head-to-Head Benchmark Harness.")
    ap.add_argument("cfg_path", type=str)
    ap.add_argument("out_path", type=str)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    ap.add_argument("--force-expand-all-upgrades", action="store_true", default=False)
    ap.add_argument("--upgrade-prior-weight", type=float, default=None)
    cli_args = ap.parse_args()
    cfg_path, out_path = cli_args.cfg_path, cli_args.out_path
    jobs = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache: dict[str, tuple[Any, str, Any]] = {}

    def get_m(path: str):
        if path not in cache:
            m, k, enc = load_any_model(path, device, use_ema=True)
            cache[path] = (m, k, enc)
        return cache[path]

    out = json.loads(Path(out_path).read_text(encoding="utf-8")) if Path(out_path).exists() else {}
    for j in jobs:
        ma, ka, _ = get_m(j["ckpt_a"])
        mb, kb, _ = get_m(j["ckpt_b"])
        kw = {k: v for k, v in j.items() if k not in ("name", "ckpt_a", "ckpt_b")}
        if cli_args.cuda_graph_policy:
            kw.setdefault("cuda_graph_policy", True)
        if cli_args.force_expand_all_upgrades or cli_args.upgrade_prior_weight is not None:
            sa_ovr = dict(kw.get("spec_a", {}))
            if sa_ovr.get("kind") == "macro":
                if cli_args.force_expand_all_upgrades:
                    sa_ovr.setdefault("force_expand_all_upgrades", True)
                if cli_args.upgrade_prior_weight is not None:
                    sa_ovr.setdefault("upgrade_prior_weight", float(cli_args.upgrade_prior_weight))
            kw["spec_a"] = sa_ovr
        out[j["name"]] = run_macro_h2h(j["name"], ma, ka, mb, kb, device, **kw)
        Path(out_path).write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
