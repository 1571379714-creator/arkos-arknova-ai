#!/usr/bin/env python3
"""Track #4 M4-Free5 W3 Unbiased Dual-Teacher Warm-Start KL Blend (`warmstart_w3_blend.py`).

Creates a dual-fluent, balanced `M4-Free5` starting checkpoint in ~10-12 min on A100 by blending:
  - `T_B`: `ema_3000M_vobs_dev.pt` (unmasked `M4 3B` + fitted `obs_value_trunk`, Build II mastery)
  - `T_S`: Stage A2 `E_S_A2/ema_350M.pt` (**strictly native masked `forbid=("build",)`**, Sponsors II mastery)

Key Safety & Anti-Dead-End Guarantees (`#154`/`#155` `[M4-FREE5-SPEC-APPROVED]`):
  1. **Zero OOD Build-II Reversion (`#152` P0 #1)**: `T_S` (`E_S_A2`) is ALWAYS collected under its native
     `forbid=("build",)` mask (`P(Build)=0.0`), and forward KL is computed via `compute_masked_safe_forward_kl`
     (`torch.where(valid_t & (pi_t > 0), pi_t * (lt_safe - ls_safe), 0.0)`), so masked options contribute
     exact `0.0` with zero `-1e30`/`-inf` NaN while `T_B`'s 50% share teaches `Build > 0`.
  2. **Exact `V_obs` Supervision**: requires `T_B` to have `obs_value_trunk` (`ema_3000M_vobs_dev.pt`),
     refusing raw `ema_3000M.pt` unless `--allow-vworld-vobs-fallback` is explicitly passed.
  3. **Pitfall #1 & #11 Safe**: strictly `minibatch_size=2048` and strictly `w=1.0` unweighted forward KL
     across all decisions (ZERO 4x-8x upgrade-frame upsampling that broke `act_build` in Sprint 4B!).
  4. **Zero-Leakage & Seed Isolation**: training collection seeds strictly `>= 20400000` (disjoint from
     Dev `20261300` & Holdout `20261209/20261219/20262000`); mandatory `G-W3` Dev `20261300` gate verifies
     `WR >= 45%` vs BOTH `T_B` and `T_S`, `act_build` agreement `>= 95%`, and `up_sponsors in [15%, 85%]`.
  5. **Optional 2-Min W2 Linear Soup Pre-Screen (`--try-soup-alphas`)**: tests `alpha*T_B + (1-alpha)*T_S`
     on Dev `20261300` first; adopts ONLY if it passes `>= 48%` vs BOTH teachers + `act_build >= 95%`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

_THIS_REPO = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
for _cand in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_REPO),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import arknova_rs
from arknova.rl import encode
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import eval_rust_h2h
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    _INC_AUX_PREFIXES,
    compute_masked_safe_forward_kl,
    configure_rocm_sdpa,
    load_ppo_checkpoint,
    sample_gumbel_max,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (
    _OBS_ONLY_PREFIXES,
    _VAL_PREFIXES,
    attach_track4_heads,
    parse_map_pool_arg,
)

configure_rocm_sdpa()
if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

RESERVED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (20261209, 20261219),
    (20261219, 20261300),
    (20262000, 20262400),
)
DEV_SEED_LO = 20261300
DEV_SEED_HI = 20261999


def _assert_safe_train_seed(seed_base: int) -> None:
    lo = int(seed_base)
    if lo < 20400000:
        raise RuntimeError(
            f"SAFETY ABORT: W3 collection seed_base={lo} must be >= 20400000 "
            "(strictly disjoint from Dev 20261300 and Holdout 20261209/20261219/20262000)!"
        )
    for r_lo, r_hi in RESERVED_SEED_RANGES:
        if r_lo <= lo < r_hi:
            raise RuntimeError(f"SAFETY ABORT: seed_base={lo} overlaps reserved range [{r_lo}, {r_hi})!")


def _assert_safe_dev_seed(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals))
    for r_lo, r_hi in RESERVED_SEED_RANGES:
        if not (hi <= r_lo or lo >= r_hi):
            raise RuntimeError(f"SAFETY ABORT: Dev seed slice [{lo}, {hi}) overlaps reserved [{r_lo}, {r_hi})!")


def _ensure_student_base(
    model_b: FastArkNovaPPONet,
    model_s: FastArkNovaPPONet,
    device: torch.device,
    *,
    style_cond_dim: int = 0,
) -> FastArkNovaPPONet:
    """Create unmasked vanilla (or Style FiLM when `style_cond_dim > 0`) student initialized from `T_B`,
    copying `T_S`'s warmed `aux_inc_*` heads if present so Phase 1 starts fully calibrated."""
    want_inc_aux = bool(getattr(model_s, "use_inc_aux", False))
    student, _ = attach_track4_heads(
        copy.deepcopy(model_b).cpu(),
        device,
        use_obs_value=True,
        use_inc_aux=want_inc_aux,
        style_cond_dim=int(style_cond_dim),
        curr_cond_dim=0,
        forbid_upgrade_actions=(),
        forbid_uow_upgrade_at_1w=False,
        fixed_board_id=None,
    )
    if want_inc_aux:
        s_sd = model_s.state_dict()
        dst_sd = student.state_dict()
        copied = 0
        with torch.no_grad():
            for k, dst_t in dst_sd.items():
                if k.startswith(_INC_AUX_PREFIXES) and k in s_sd and s_sd[k].shape == dst_t.shape:
                    dst_t.copy_(s_sd[k].to(device=dst_t.device, dtype=dst_t.dtype))
                    copied += 1
        if copied > 0:
            print(f"[W3 INIT] Copied {copied} warmed aux_inc_* tensors from T_S into student.", flush=True)
    student.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    student.fixed_board_id = None
    student.cfg["fixed_board_id"] = None
    return student


@torch.no_grad()
def build_linear_weight_soup(
    model_b: FastArkNovaPPONet,
    model_s: FastArkNovaPPONet,
    alpha: float,
    device: torch.device,
) -> FastArkNovaPPONet:
    """Build unmasked W2 linear model soup `alpha * T_B + (1 - alpha) * T_S` over shared tensors."""
    a = float(alpha)
    soup = _ensure_student_base(model_b, model_s, device)
    sd_b = model_b.state_dict()
    sd_s = model_s.state_dict()
    for name, p in soup.named_parameters():
        if name.startswith(_INC_AUX_PREFIXES):
            continue  # Keep T_S's trained aux_inc_* intact
        if name in sd_b and name in sd_s and sd_b[name].shape == p.shape and sd_s[name].shape == p.shape:
            tb = sd_b[name].to(device=p.device, dtype=torch.float32)
            ts = sd_s[name].to(device=p.device, dtype=torch.float32)
            p.copy_((a * tb + (1.0 - a) * ts).to(p.dtype))
    soup.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    soup.eval()
    return soup


@torch.no_grad()
def _teacher_forward_targets(
    teacher: FastArkNovaPPONet,
    tbatch: dict[str, torch.Tensor],
    pack_len: int,
    *,
    use_bf16: bool,
    allow_vworld_vobs_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single shared `_encode_state` forward returning `(logp_T, vw_T, vm_T, ovw_T, ovm_T)` in fp32."""
    is_cuda = tbatch["scalars"].device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        cards, card_tok, inputs, actor_cells, p_opt_slots = teacher._encode_state(tbatch, pack_len=pack_len)
        state = teacher.policy_trunk(inputs)
        logp, _, _ = teacher._score_options(
            tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
        )
        vw, vm, _ = teacher._apply_value_heads(tbatch, cards, inputs, obs_only=False)
        if teacher.use_obs_value and teacher.obs_value_trunk is not None:
            ovw, ovm, _ = teacher._apply_value_heads(tbatch, cards, inputs, obs_only=True)
        else:
            if not allow_vworld_vobs_fallback:
                raise ValueError(
                    "Teacher lacks `obs_value_trunk` (use `ema_3000M_vobs_dev.pt` or pass --allow-vworld-vobs-fallback)!"
                )
            ovw, ovm = vw, vm
    return logp.float(), vw.float(), vm.float(), ovw.float(), ovm.float()


def _call_env_with_resize(fn, l_buf: PinnedStagingBuffer, o_buf: PinnedStagingBuffer | None):
    while True:
        try:
            return fn()
        except BufferError:
            l_buf.ensure_option_cap(int(l_buf.option_cap * 1.5) + 4096)
            if o_buf is not None:
                o_buf.ensure_option_cap(int(o_buf.option_cap * 1.5) + 4096)


def _save_shard_chunks(path: Path, chunks: list[dict[str, np.ndarray]]) -> int:
    """Concatenate compact CPU step chunks into one `.npz` shard (padded to shard max `pack_len`)."""
    n_tot = sum(int(c["scalars"].shape[0]) for c in chunks)
    if n_tot == 0:
        return 0
    max_pk = max(int(c["packed_card_ids"].shape[1]) for c in chunks)
    se_dim = int(chunks[0]["packed_set_extras"].shape[2])
    n_sl = len(encode.set_slices(2))

    p_ids = np.zeros((n_tot, max_pk), dtype=np.int16)
    p_ext = np.zeros((n_tot, max_pk, se_dim), dtype=np.float16)
    p_knd = np.full((n_tot, max_pk), n_sl, dtype=np.uint8)
    pos = 0
    for c in chunks:
        n = int(c["scalars"].shape[0])
        pk = int(c["packed_card_ids"].shape[1])
        p_ids[pos : pos + n, :pk] = c["packed_card_ids"]
        p_ext[pos : pos + n, :pk] = c["packed_set_extras"]
        p_knd[pos : pos + n, :pk] = c["packed_slot_kind"]
        pos += n

    arrs: dict[str, np.ndarray] = {
        "scalars": np.concatenate([c["scalars"] for c in chunks], axis=0),
        "context": np.concatenate([c["context"] for c in chunks], axis=0),
        "packed_card_ids": p_ids,
        "packed_set_extras": p_ext,
        "packed_slot_kind": p_knd,
        "maps_dyn": np.concatenate([c["maps_dyn"] for c in chunks], axis=0),
        "maps_bid": np.concatenate([c["maps_bid"] for c in chunks], axis=0),
        "priv_sets": np.concatenate([c["priv_sets"] for c in chunks], axis=0),
        "priv_positions": np.concatenate([c["priv_positions"] for c in chunks], axis=0),
        "priv_scalars": np.concatenate([c["priv_scalars"] for c in chunks], axis=0),
        "counts": np.concatenate([c["counts"] for c in chunks], axis=0),
        "option_words": np.concatenate([c["option_words"] for c in chunks], axis=0),
        "option_cards": np.concatenate([c["option_cards"] for c in chunks], axis=0),
        "option_numbers": np.concatenate([c["option_numbers"] for c in chunks], axis=0),
        "option_cell_ids": np.concatenate([c["option_cell_ids"] for c in chunks], axis=0),
        "option_packed_slots": np.concatenate([c["option_packed_slots"] for c in chunks], axis=0),
        "option_build_cat": np.concatenate([c["option_build_cat"] for c in chunks], axis=0),
        "teacher_logp": np.concatenate([c["teacher_logp"] for c in chunks], axis=0),
        "teacher_vw": np.concatenate([c["teacher_vw"] for c in chunks], axis=0),
        "teacher_vm": np.concatenate([c["teacher_vm"] for c in chunks], axis=0),
        "teacher_ovw": np.concatenate([c["teacher_ovw"] for c in chunks], axis=0),
        "teacher_ovm": np.concatenate([c["teacher_ovm"] for c in chunks], axis=0),
        "teacher_id": np.concatenate([c["teacher_id"] for c in chunks], axis=0),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return n_tot


@torch.no_grad()
def collect_dual_teacher_shards(
    model_b: FastArkNovaPPONet,
    model_s: FastArkNovaPPONet,
    *,
    map_pool: list[str],
    target_decisions_per_teacher: int,
    shard_dir: Path,
    seed_base: int,
    n_envs: int,
    num_threads: int,
    device: torch.device,
    use_bf16: bool,
    allow_vworld_vobs_fallback: bool = False,
    shard_rows: int = 90000,
    collect_greedy: bool = False,
) -> tuple[list[Path], dict[str, Any]]:
    """Collect balanced 50/50 interleaved shards from `T_B` (50% mirror + 50% vs `T_S`) and
    native-masked `T_S` (50% mirror + 50% vs `T_B`) using packed `PpoVecEnv` (`privileged=True`)."""
    is_cuda = device.type == "cuda"
    enc_ver = int(getattr(model_b, "encoder_version", 18))
    env_b = arknova_rs.PpoVecEnv(
        n_envs=int(n_envs),
        base_seed=int(seed_base),
        num_threads=int(num_threads),
        v18_housing=(enc_ver >= 18),
        privileged=True,
        pool_fraction=0.50,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=map_pool,
    )
    env_s = arknova_rs.PpoVecEnv(
        n_envs=int(n_envs),
        base_seed=int(seed_base) + 500003,
        num_threads=int(num_threads),
        v18_housing=(enc_ver >= 18),
        privileged=True,
        pool_fraction=0.50,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=map_pool,
    )
    l_buf_b = PinnedStagingBuffer(int(n_envs), encoder_version=enc_ver, privileged=True, pin_memory=is_cuda)
    o_buf_b = PinnedStagingBuffer(
        int(n_envs), encoder_version=enc_ver, privileged=False, option_cap=max(4096, int(n_envs) * 24), pin_memory=is_cuda
    )
    state_b = _call_env_with_resize(lambda: env_b.encode_initial_into(l_buf_b.rust_dict, o_buf_b.rust_dict), l_buf_b, o_buf_b)
    l_buf_s = PinnedStagingBuffer(int(n_envs), encoder_version=enc_ver, privileged=True, pin_memory=is_cuda)
    o_buf_s = PinnedStagingBuffer(
        int(n_envs), encoder_version=enc_ver, privileged=False, option_cap=max(4096, int(n_envs) * 24), pin_memory=is_cuda
    )
    state_s = _call_env_with_resize(lambda: env_s.encode_initial_into(l_buf_s.rust_dict, o_buf_s.rust_dict), l_buf_s, o_buf_s)

    streams = [
        {
            "tid": 0,
            "env": env_b,
            "learner": model_b,
            "opp": model_s,
            "lb": l_buf_b,
            "ob": o_buf_b,
            "state": state_b,
            "decs": 0,
        },
        {
            "tid": 1,
            "env": env_s,
            "learner": model_s,
            "opp": model_b,
            "lb": l_buf_s,
            "ob": o_buf_s,
            "state": state_s,
            "decs": 0,
        },
    ]

    t0 = time.perf_counter()
    shard_paths: list[Path] = []
    buf_chunks: list[dict[str, np.ndarray]] = []
    buf_rows = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf_chunks, buf_rows, shard_idx
        if not buf_chunks:
            return
        sp = shard_dir / f"w3_shard_{shard_idx:03d}.npz"
        _save_shard_chunks(sp, buf_chunks)
        shard_paths.append(sp)
        shard_idx += 1
        buf_chunks = []
        buf_rows = 0

    while streams[0]["decs"] < target_decisions_per_teacher or streams[1]["decs"] < target_decisions_per_teacher:
        for st in streams:
            if st["decs"] >= target_decisions_per_teacher:
                continue
            n_l, m_l, pk_l, n_o, m_o, pk_o, _meta = st["state"]
            lb: PinnedStagingBuffer = st["lb"]
            ob: PinnedStagingBuffer = st["ob"]
            act_l_np = np.empty((0,), dtype=np.int32)
            act_o_np = np.empty((0,), dtype=np.int32)

            if n_l > 0:
                tbatch = lb.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
                logp_t, vw_t, vm_t, ovw_t, ovm_t = _teacher_forward_targets(
                    st["learner"],
                    tbatch,
                    pk_l,
                    use_bf16=use_bf16,
                    allow_vworld_vobs_fallback=allow_vworld_vobs_fallback,
                )
                acts_l, _, _ = sample_gumbel_max(
                    logp_t, tbatch["owner"].long(), tbatch["counts"], greedy=bool(collect_greedy)
                )
                act_l_np = acts_l.detach().cpu().numpy().astype(np.int32, copy=False)

                pk = max(1, int(pk_l))
                assert lb.priv_sets is not None and lb.priv_positions is not None and lb.priv_scalars is not None
                chunk: dict[str, np.ndarray] = {
                    "scalars": lb.scalars[:n_l].numpy().copy(),
                    "context": lb.context[:n_l].numpy().copy(),
                    "packed_card_ids": lb.packed_card_ids[: n_l * pk].view(n_l, pk).numpy().copy(),
                    "packed_set_extras": lb.packed_set_extras[: n_l * pk * lb.se_dim]
                    .view(n_l, pk, lb.se_dim)
                    .numpy()
                    .astype(np.float16, copy=True),
                    "packed_slot_kind": lb.packed_slot_kind[: n_l * pk].view(n_l, pk).numpy().copy(),
                    "maps_dyn": lb.maps_dyn[:n_l].numpy().copy(),
                    "maps_bid": lb.maps_bid[:n_l].numpy().copy(),
                    "priv_sets": lb.priv_sets[:n_l].numpy().copy(),
                    "priv_positions": lb.priv_positions[:n_l].numpy().copy(),
                    "priv_scalars": lb.priv_scalars[:n_l].numpy().copy(),
                    "counts": lb.counts[:n_l].numpy().copy(),
                    "option_words": lb.option_words[:m_l].numpy().copy(),
                    "option_cards": lb.option_cards[:m_l].numpy().copy(),
                    "option_numbers": lb.option_numbers[:m_l].numpy().copy(),
                    "option_cell_ids": lb.option_cell_ids[:m_l].numpy().copy(),
                    "option_packed_slots": lb.option_packed_slots[:m_l].numpy().copy(),
                    "option_build_cat": lb.option_build_cat[:m_l].numpy().copy(),
                    "teacher_logp": logp_t.detach().cpu().numpy().astype(np.float32, copy=False),
                    "teacher_vw": vw_t.detach().cpu().numpy().astype(np.float32, copy=False),
                    "teacher_vm": vm_t.detach().cpu().numpy().astype(np.float32, copy=False),
                    "teacher_ovw": ovw_t.detach().cpu().numpy().astype(np.float32, copy=False),
                    "teacher_ovm": ovm_t.detach().cpu().numpy().astype(np.float32, copy=False),
                    "teacher_id": np.full((n_l,), int(st["tid"]), dtype=np.uint8),
                }
                buf_chunks.append(chunk)
                buf_rows += int(n_l)
                st["decs"] += int(n_l)

            if n_o > 0:
                obatch = ob.to_gpu(device, n=n_o, m=m_o, pack_len=pk_o, include_priv=False, include_options=True)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    logp_o, _, _ = st["opp"].forward_act(obatch, pack_len=pk_o, need_value=False)
                    acts_o, _, _ = sample_gumbel_max(
                        logp_o, obatch["owner"].long(), obatch["counts"], greedy=bool(collect_greedy)
                    )
                act_o_np = acts_o.detach().cpu().numpy().astype(np.int32, copy=False)

            step_res = _call_env_with_resize(
                lambda env=st["env"], al=act_l_np, ao=act_o_np, lb_=lb, ob_=ob: env.step_and_encode_dual_into(
                    al, ao, lb_.rust_dict, ob_.rust_dict
                ),
                lb,
                ob,
            )
            nxt_n_l, nxt_m_l, nxt_pk_l, nxt_n_o, nxt_m_o, nxt_pk_o, step_meta = step_res
            st["state"] = (
                int(nxt_n_l),
                int(nxt_m_l),
                int(nxt_pk_l),
                int(nxt_n_o),
                int(nxt_m_o),
                int(nxt_pk_o),
                step_meta["next"],
            )
            if buf_rows >= shard_rows:
                _flush()

    _flush()
    dt = max(1e-6, time.perf_counter() - t0)
    tot_decs = int(streams[0]["decs"] + streams[1]["decs"])
    stats = {
        "n_shards": len(shard_paths),
        "decs_b": int(streams[0]["decs"]),
        "decs_s": int(streams[1]["decs"]),
        "total_decs": tot_decs,
        "elapsed_s": round(dt, 2),
        "dec_per_s": round(tot_decs / dt, 1),
    }
    return shard_paths, stats


def _load_shard_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    c = d["counts"].astype(np.int64, copy=False)
    d["_offsets"] = np.cumsum(c, dtype=np.int64) - c
    return d


def _gather_w3_minibatch(
    shard: dict[str, np.ndarray],
    idx_np: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Gather compact ragged option minibatch on CPU NumPy (ZERO GPU `repeat_interleave`!)."""
    idx = np.asarray(idx_np, dtype=np.int64)
    b = int(idx.shape[0])
    sel_c = shard["counts"][idx].astype(np.int64, copy=False)
    sel_o = shard["_offsets"][idx]
    m = int(sel_c.sum())
    owner_np = np.repeat(np.arange(b, dtype=np.int64), sel_c)
    mb_starts = np.cumsum(sel_c, dtype=np.int64) - sel_c
    opt_idx = np.arange(m, dtype=np.int64) + (sel_o - mb_starts)[owner_np]

    p_ids = shard["packed_card_ids"][idx]
    nz_cols = np.flatnonzero((p_ids > 0).any(axis=0)) if b > 0 else np.empty((0,), dtype=np.int64)
    pk = max(1, int(nz_cols[-1]) + 1) if nz_cols.size > 0 else 1

    nb = device.type == "cuda"

    def _to(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype).to(device, non_blocking=nb)

    batch: dict[str, torch.Tensor] = {
        "scalars": _to(shard["scalars"][idx], torch.float32),
        "context": _to(shard["context"][idx], torch.long),
        "packed_card_ids": _to(p_ids[:, :pk], torch.long),
        "packed_set_extras": _to(shard["packed_set_extras"][idx, :pk].astype(np.float32), torch.float32),
        "packed_slot_kind": _to(shard["packed_slot_kind"][idx, :pk], torch.long),
        "maps_dyn": _to(shard["maps_dyn"][idx], torch.uint8),
        "maps_bid": _to(shard["maps_bid"][idx], torch.long),
        "priv_sets": _to(shard["priv_sets"][idx], torch.long),
        "priv_positions": _to(shard["priv_positions"][idx], torch.float32),
        "priv_scalars": _to(shard["priv_scalars"][idx], torch.float32),
        "counts": _to(sel_c, torch.int32),
        "owner": _to(owner_np, torch.long),
        "option_words": _to(shard["option_words"][opt_idx], torch.long),
        "option_cards": _to(shard["option_cards"][opt_idx], torch.long),
        "option_numbers": _to(shard["option_numbers"][opt_idx], torch.float32),
        "option_cell_ids": _to(shard["option_cell_ids"][opt_idx], torch.long),
        "option_packed_slots": _to(shard["option_packed_slots"][opt_idx], torch.long),
        "option_build_cat": _to(shard["option_build_cat"][opt_idx], torch.long),
    }
    tgts: dict[str, torch.Tensor] = {
        "teacher_logp": _to(shard["teacher_logp"][opt_idx], torch.float32),
        "teacher_vw": _to(shard["teacher_vw"][idx], torch.float32),
        "teacher_vm": _to(shard["teacher_vm"][idx], torch.float32),
        "teacher_ovw": _to(shard["teacher_ovw"][idx], torch.float32),
        "teacher_ovm": _to(shard["teacher_ovm"][idx], torch.float32),
        "teacher_id": _to(shard["teacher_id"][idx], torch.uint8),
    }
    return batch, tgts, pk


@torch.no_grad()
def evaluate_act_build_agreement(
    student: FastArkNovaPPONet,
    val_shard: dict[str, np.ndarray],
    device: torch.device,
    *,
    minibatch_size: int = 2048,
    use_bf16: bool = True,
    use_style_cond: bool = False,
) -> dict[str, float]:
    """Measure student vs `T_B` top-1 action agreement on `act_build` and overall `T_B` / `T_S` KL."""
    student.eval()
    is_cuda = device.type == "cuda"
    n = int(val_shard["scalars"].shape[0])
    ctx_build_id = int(encode.CTX_ACT_BUILD_ID)

    b_agree = 0
    b_tot = 0
    kl_b_sum = 0.0
    kl_b_n = 0
    kl_s_sum = 0.0
    kl_s_n = 0

    for s0 in range(0, n, minibatch_size):
        s1 = min(n, s0 + minibatch_size)
        if s1 - s0 < 2:
            continue
        idx = np.arange(s0, s1, dtype=np.int64)
        batch, tgts, pk = _gather_w3_minibatch(val_shard, idx, device)
        b_sz = s1 - s0
        tid = tgts["teacher_id"]
        sid = torch.where(tid == 0, 1, 2) if use_style_cond else None
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logp_s, _, _ = student.forward_act(batch, pack_len=pk, need_value=False, style_id=sid)
        owner = batch["owner"].long()
        counts = batch["counts"]
        is_b = tid == 0
        is_s = tid == 1
        if is_b.any():
            nb_r = int(is_b.sum().item())
            kl_b_sum += float(
                compute_masked_safe_forward_kl(logp_s, tgts["teacher_logp"], owner, b_sz, row_mask=is_b).item()
            ) * nb_r
            kl_b_n += nb_r
            is_build = is_b & (batch["context"][:, 0].long() == ctx_build_id)
            if is_build.any():
                a_s, _, _ = sample_gumbel_max(logp_s, owner, counts, greedy=True)
                a_t, _, _ = sample_gumbel_max(tgts["teacher_logp"], owner, counts, greedy=True)
                b_agree += int(((a_s == a_t) & is_build).sum().item())
                b_tot += int(is_build.sum().item())
        if is_s.any():
            ns_r = int(is_s.sum().item())
            kl_s_sum += float(
                compute_masked_safe_forward_kl(logp_s, tgts["teacher_logp"], owner, b_sz, row_mask=is_s).item()
            ) * ns_r
            kl_s_n += ns_r

    return {
        "val_kl_b": round(kl_b_sum / max(1, kl_b_n), 5),
        "val_kl_s": round(kl_s_sum / max(1, kl_s_n), 5),
        "act_build_agree": round(float(b_agree) / float(max(1, b_tot)), 4) if b_tot > 0 else 1.0,
        "act_build_rows": int(b_tot),
    }


def _run_dev_gate(
    cand_model: FastArkNovaPPONet,
    model_b: FastArkNovaPPONet,
    model_s: FastArkNovaPPONet,
    *,
    map_pool: list[str],
    dev_deals: int,
    dev_seed_base: int,
    num_threads: int,
    device: torch.device,
    use_bf16: bool,
    val_diag: dict[str, float],
    min_wr: float = 0.45,
    use_style_cond: bool = False,
) -> dict[str, Any]:
    cand_model.eval()
    try:
        if use_style_cond:
            cand_model.set_style_id(1)
            cand_model.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
        ev_b = eval_rust_h2h(
            cand_model,
            "ppo",
            model_b,
            "ppo",
            device,
            n_deals=dev_deals,
            seed_base=dev_seed_base,
            use_bf16=use_bf16,
            num_threads=num_threads,
            map_pool=map_pool,
        )
        if use_style_cond:
            cand_model.set_style_id(2)
            cand_model.set_forbid_upgrade_actions(("build",), forbid_uow_upgrade_at_1w=False)
        ev_s = eval_rust_h2h(
            cand_model,
            "ppo",
            model_s,
            "ppo",
            device,
            n_deals=dev_deals,
            seed_base=dev_seed_base,
            use_bf16=use_bf16,
            num_threads=num_threads,
            map_pool=map_pool,
        )
    finally:
        if use_style_cond:
            cand_model.set_style_id(0)
            cand_model.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    up_sp_b = float((ev_b.get("audit") or {}).get("up_sponsors", 0.0))
    up_sp_s = float((ev_s.get("audit") or {}).get("up_sponsors", 0.0))
    up_sp = 0.5 * (up_sp_b + up_sp_s)
    wr_b = float(ev_b["win_rate"])
    wr_s = float(ev_s["win_rate"])
    ab_agree = float(val_diag.get("act_build_agree", 1.0))
    sp_ok = (up_sp_s >= 0.50) if use_style_cond else (0.15 <= up_sp <= 0.85)
    ab_floor = 0.90 if use_style_cond else 0.95
    passed = bool(
        wr_b >= min_wr
        and wr_s >= min_wr
        and ab_agree >= ab_floor
        and sp_ok
        and int(ev_b.get("failed", 0)) == 0
        and int(ev_b.get("truncated", 0)) == 0
        and int(ev_s.get("failed", 0)) == 0
        and int(ev_s.get("truncated", 0)) == 0
    )
    return {
        "g_w3_pass": passed,
        "wr_vs_b": round(wr_b, 4),
        "vp_vs_b": round(float(ev_b["paired_vp"] or 0.0), 3),
        "wr_vs_s": round(wr_s, 4),
        "vp_vs_s": round(float(ev_s["paired_vp"] or 0.0), 3),
        "up_sponsors_mean": round(up_sp, 4),
        "audit_vs_b": ev_b.get("audit", {}),
        "audit_vs_s": ev_s.get("audit", {}),
        "val_diag": val_diag,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #4 M4-Free5 W3 Unbiased Dual-Teacher Warm-Start KL Blend.")
    ap.add_argument("--ckpt-b", type=str, required=True, help="Unmasked Build II teacher (`ema_3000M_vobs_dev.pt`)")
    ap.add_argument("--ckpt-s", type=str, required=True, help="Stage A2 Sponsors II teacher (`E_S_A2/ema_350M.pt`, native masked)")
    ap.add_argument("--maps", type=str, default="plan3a,plan5a,plan6a,plan8a", help="Comma-separated map pool or '10maps'")
    ap.add_argument("--games-per-teacher", type=int, default=1000, help="Target games per teacher (~358 dec/g -> 358k decs each)")
    ap.add_argument("--seed-base", type=int, default=20450000, help="Fresh training collection seed (>= 20400000)")
    ap.add_argument("--n-envs", type=int, default=256, help="Concurrent PpoVecEnv slots per teacher collector")
    ap.add_argument("--threads", type=int, default=6, help="Rayon threads per PpoVecEnv")
    ap.add_argument("--epochs", type=int, default=4, help="KL blend epochs (default 4)")
    ap.add_argument("--minibatch-size", type=int, default=2048, help="Pitfall #1: strictly 2048")
    ap.add_argument("--lr", type=float, default=1.5e-4, help="Initial AdamW LR")
    ap.add_argument("--lr-min", type=float, default=3.0e-5, help="Cosine final AdamW LR")
    ap.add_argument("--style-cond-dim", type=int, default=0, help="Arkos 2.0 Proposal B Style FiLM dim (0=vanilla unconditioned, 64=z=1 Build / z=2 SponII)")
    ap.add_argument("--style-lr-mult", type=float, default=5.0, help="LR multiplier for freshly zero-init style_emb/style_film_* when --style-cond-dim > 0")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-coef", type=float, default=0.25, help="V_world MSE weight")
    ap.add_argument("--obs-val-coef", type=float, default=0.25, help="V_obs MSE weight")
    ap.add_argument("--mgn-coef", type=float, default=0.10, help="Margin MSE weight (scaled /20)")
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--fused-adam", action="store_true", default=False)
    ap.add_argument("--allow-vworld-vobs-fallback", action="store_true", default=False, help="Allow V_world fallback if ckpt-b lacks obs_value_trunk (NOT recommended)")
    ap.add_argument("--try-soup-alphas", type=str, default="", help="Optional 2-min W2 soup pre-screen CSV (e.g. '0.50,0.60')")
    ap.add_argument("--dev-seed-base", type=int, default=20261300)
    ap.add_argument("--dev-deals", type=int, default=40, help="Paired Dev deals per G-W3 check (40=80g)")
    ap.add_argument("--skip-dev-gate", action="store_true", default=False)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--collect-greedy", action="store_true", default=False, help="Use greedy teacher rollouts instead of stochastic sampling")
    ap.add_argument("--keep-shards", action="store_true", default=False)
    ap.add_argument("--out-ckpt", type=str, required=True, help="Output warm-started M4-Free5 checkpoint path")
    ap.add_argument("--out-json", type=str, default="", help="Output summary JSON path (allow_nan=False)")
    args = ap.parse_args()

    _assert_safe_train_seed(args.seed_base)
    if not args.skip_dev_gate:
        _assert_safe_dev_seed(args.dev_seed_base, args.dev_deals)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 19)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    is_cuda = device.type == "cuda"
    map_pool = parse_map_pool_arg(args.maps)
    fixed_bid = None if (len(map_pool) > 1 or map_pool[0].lower() != "map0") else 26

    t_all = time.perf_counter()
    model_b, _ = load_ppo_checkpoint(args.ckpt_b, device, use_ema=True)
    model_s, _ = load_ppo_checkpoint(args.ckpt_s, device, use_ema=True)

    # P0 #1 Guards (`#152`): verify `T_B` has `obs_value_trunk` AND `T_S` stays strictly native masked!
    if (not args.allow_vworld_vobs_fallback) and ((not model_b.use_obs_value) or model_b.obs_value_trunk is None):
        raise ValueError(
            f"--ckpt-b {args.ckpt_b} lacks `obs_value_trunk`! Pass `ema_3000M_vobs_dev.pt` "
            "(or explicitly pass --allow-vworld-vobs-fallback)."
        )
    model_b.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    if "build" not in tuple(getattr(model_s, "forbid_upgrade_actions", ())):
        print("[W3 WARN] --ckpt-s did not declare forbid=('build',); locking native forbid=('build',)!", flush=True)
        model_s.set_forbid_upgrade_actions(("build",), forbid_uow_upgrade_at_1w=False)
    for m in (model_b, model_s):
        m.fixed_board_id = fixed_bid
        m.cfg["fixed_board_id"] = fixed_bid
        if hasattr(m, "set_style_id"):
            m.set_style_id(0)
        if hasattr(m, "apply_vrank"):
            m.apply_vrank = False
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tempfile.mkdtemp(prefix="w3_shards_", dir=str(out_ckpt.parent))) if not args.keep_shards else (out_ckpt.parent / "w3_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Collect compact 50/50 interleaved dual-teacher shards (also powers val act_build check!)
        target_decs_each = max(4096, int(args.games_per_teacher) * 358)
        eff_shard_rows = min(90000, max(4096, target_decs_each // 4))
        print(
            f"[W3 COLLECT] Collecting ~{target_decs_each:,} decs/teacher across {map_pool} "
            f"(T_B=unmasked, T_S=native forbid={list(model_s.forbid_upgrade_actions)})...",
            flush=True,
        )
        shard_paths, col_stats = collect_dual_teacher_shards(
            model_b,
            model_s,
            map_pool=map_pool,
            target_decisions_per_teacher=target_decs_each,
            shard_dir=shard_dir,
            seed_base=args.seed_base,
            n_envs=args.n_envs,
            num_threads=args.threads,
            device=device,
            use_bf16=use_bf16,
            allow_vworld_vobs_fallback=args.allow_vworld_vobs_fallback,
            shard_rows=eff_shard_rows,
            collect_greedy=args.collect_greedy,
        )
        print(f"[W3 COLLECT DONE] {col_stats}", flush=True)
        assert shard_paths, "No W3 shards collected!"

        # Hold out final shard strictly for offline KL & act_build agreement check
        if len(shard_paths) >= 2:
            val_shard = _load_shard_dict(shard_paths[-1])
            train_shard_paths = shard_paths[:-1]
            single_shard_train_cap = -1
        else:
            val_shard = _load_shard_dict(shard_paths[0])
            n_all = int(val_shard["scalars"].shape[0])
            single_shard_train_cap = max(2, int(n_all * 0.9))
            train_shard_paths = shard_paths

        # Step 2: Optional 2-min W2 linear soup pre-screen
        soup_results: list[dict[str, Any]] = []
        if args.try_soup_alphas.strip() and not args.skip_dev_gate:
            alphas = [float(x.strip()) for x in args.try_soup_alphas.split(",") if x.strip()]
            for alpha in alphas:
                soup = build_linear_weight_soup(model_b, model_s, alpha, device)
                v_diag = evaluate_act_build_agreement(soup, val_shard, device, minibatch_size=args.minibatch_size, use_bf16=use_bf16)
                g_res = _run_dev_gate(
                    soup,
                    model_b,
                    model_s,
                    map_pool=map_pool,
                    dev_deals=min(25, args.dev_deals),
                    dev_seed_base=args.dev_seed_base,
                    num_threads=args.threads,
                    device=device,
                    use_bf16=use_bf16,
                    val_diag=v_diag,
                    min_wr=0.48,
                )
                g_res["alpha"] = alpha
                soup_results.append(g_res)
                print(
                    f"[W2 SOUP alpha={alpha:.2f}] pass={g_res['g_w3_pass']} "
                    f"wr_B={g_res['wr_vs_b']*100:.1f}% wr_S={g_res['wr_vs_s']*100:.1f}% "
                    f"SponII={g_res['up_sponsors_mean']*100:.1f}% act_build={v_diag['act_build_agree']*100:.1f}%",
                    flush=True,
                )
                if g_res["g_w3_pass"]:
                    ema_soup = ModelEMA(soup, decay=0.99, init_updates=100)
                    save_ppo_checkpoint(
                        out_ckpt,
                        soup,
                        ema=ema_soup,
                        optimizer=None,
                        meta={"warmstart_mode": "w2_soup", "alpha": alpha, "total_decisions": 0},
                    )
                    payload = {
                        "mode": "w2_soup",
                        "selected_alpha": alpha,
                        "out_ckpt": str(out_ckpt),
                        "collect_stats": col_stats,
                        "soup_results": soup_results,
                        "dev_gate": g_res,
                        "elapsed_s": round(time.perf_counter() - t_all, 2),
                    }
                    if args.out_json.strip():
                        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                        Path(args.out_json).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
                    print(f"[W2 SOUP ACCEPTED] Saved {out_ckpt}", flush=True)
                    return

        # Step 3: Primary W3 Unbiased Dual-Teacher KL Blend (w=1.0, masked-safe KL, split obs_only grad-clip!)
        use_style_cond = int(args.style_cond_dim) > 0
        student = _ensure_student_base(model_b, model_s, device, style_cond_dim=int(args.style_cond_dim))
        student.train()
        pol_enc_params: list[torch.nn.Parameter] = []
        val_only_params: list[torch.nn.Parameter] = []
        obs_only_params: list[torch.nn.Parameter] = []
        style_opt_params: list[torch.nn.Parameter] = []
        main_opt_params: list[torch.nn.Parameter] = []
        for pname, p in student.named_parameters():
            if pname.startswith(_INC_AUX_PREFIXES) or pname.startswith("style_router"):
                p.requires_grad_(False)  # Preserve warmed aux_inc_* & unused style_router with 0.0 weight-decay drift!
                continue
            p.requires_grad_(True)
            if use_style_cond and pname.startswith(("style_emb", "style_film_")):
                style_opt_params.append(p)
            else:
                main_opt_params.append(p)
            if pname.startswith(_OBS_ONLY_PREFIXES):
                obs_only_params.append(p)
            elif pname.startswith(_VAL_PREFIXES):
                val_only_params.append(p)
            else:
                pol_enc_params.append(p)

        is_rocm = bool(getattr(torch.version, "hip", None))
        use_fused = bool(args.fused_adam) and is_cuda and (not is_rocm)
        adam_kw: dict[str, Any] = dict(lr=args.lr, eps=1e-5, weight_decay=args.weight_decay)
        if use_fused:
            adam_kw["fused"] = True
        if use_style_cond and style_opt_params and abs(float(args.style_lr_mult) - 1.0) >= 1e-9:
            opt_params: Any = [
                {"params": main_opt_params, "lr": args.lr, "lr_mult": 1.0},
                {"params": style_opt_params, "lr": args.lr * float(args.style_lr_mult), "lr_mult": float(args.style_lr_mult)},
            ]
        else:
            opt_params = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(opt_params, **adam_kw)
        ema = ModelEMA(student, decay=0.99, init_updates=0)

        # Estimate total grad steps for clean cosine LR schedule
        total_train_rows = 0
        for sp in train_shard_paths:
            with np.load(sp) as z:
                nr_sp = int(z["scalars"].shape[0])
                total_train_rows += min(nr_sp, single_shard_train_cap) if single_shard_train_cap > 0 else nr_sp
        steps_per_ep = max(1, total_train_rows // int(args.minibatch_size))
        total_steps = max(1, steps_per_ep * int(args.epochs))

        grad_step = 0
        ep_logs: list[dict[str, Any]] = []
        for ep in range(int(args.epochs)):
            student.train()
            t_ep0 = time.perf_counter()
            order_shards = list(train_shard_paths)
            rng.shuffle(order_shards)
            kl_acc = vw_acc = ovw_acc = 0.0
            nb_ep = 0

            for sp in order_shards:
                sd = _load_shard_dict(sp)
                n_r = int(sd["scalars"].shape[0])
                if single_shard_train_cap > 0:
                    n_r = min(n_r, single_shard_train_cap)
                perm = rng.permutation(n_r)
                for s0 in range(0, n_r, int(args.minibatch_size)):
                    s1 = min(n_r, s0 + int(args.minibatch_size))
                    if s1 - s0 < 2:
                        continue
                    frac = min(1.0, float(grad_step) / float(total_steps))
                    cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

                    batch, tgts, pk = _gather_w3_minibatch(sd, perm[s0:s1], device)
                    b_sz = s1 - s0
                    sid_mb = torch.where(tgts["teacher_id"] == 0, 1, 2) if use_style_cond else None
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        out = student.forward_train(
                            batch,
                            pack_len=pk,
                            compute_obs_value=True,
                            compute_value=True,
                            style_id=sid_mb,
                        )
                        loss_kl = compute_masked_safe_forward_kl(
                            out["logp"], tgts["teacher_logp"], batch["owner"].long(), b_sz
                        )
                        if student.value_head == "mse":
                            loss_vw = F.mse_loss(out["val_pred"].float(), tgts["teacher_vw"])
                            loss_vm = F.mse_loss(out["mgn_pred_s"].float(), tgts["teacher_vm"] * 0.05)
                            loss_ovw = F.mse_loss(out["obs_val_pred"].float(), tgts["teacher_ovw"])
                            loss_ovm = F.mse_loss(out["obs_mgn_pred_s"].float(), tgts["teacher_ovm"] * 0.05)
                        else:
                            vw_p, vm_p = student.value_from_logits(out["val_logits"], out["mgn_logits"], batch=batch)
                            ovw_p, ovm_p = student.value_from_logits(
                                out["obs_val_logits"], out["obs_mgn_logits"], batch=batch
                            )
                            loss_vw = F.mse_loss(vw_p.float(), tgts["teacher_vw"])
                            loss_vm = F.mse_loss(vm_p.float() * 0.05, tgts["teacher_vm"] * 0.05)
                            loss_ovw = F.mse_loss(ovw_p.float(), tgts["teacher_ovw"])
                            loss_ovm = F.mse_loss(ovm_p.float() * 0.05, tgts["teacher_ovm"] * 0.05)
                        loss = (
                            loss_kl
                            + float(args.val_coef) * loss_vw
                            + float(args.mgn_coef) * loss_vm
                            + float(args.obs_val_coef) * loss_ovw
                            + float(args.mgn_coef) * loss_ovm
                        )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite W3 loss at ep={ep} step={grad_step}: {float(loss.item())}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol_enc_params, args.max_grad_norm)
                    if val_only_params:
                        torch.nn.utils.clip_grad_norm_(val_only_params, args.max_grad_norm)
                    if obs_only_params:
                        torch.nn.utils.clip_grad_norm_(obs_only_params, args.max_grad_norm)
                    optimizer.step()
                    ema.update(student)
                    grad_step += 1
                    nb_ep += 1
                    kl_acc += float(loss_kl.item())
                    vw_acc += float(loss_vw.item())
                    ovw_acc += float(loss_ovw.item())

            v_diag = evaluate_act_build_agreement(
                ema.ema, val_shard, device, minibatch_size=args.minibatch_size, use_bf16=use_bf16, use_style_cond=use_style_cond
            )
            ep_rec = {
                "epoch": ep + 1,
                "steps": grad_step,
                "train_kl": round(kl_acc / max(1, nb_ep), 5),
                "train_vw_mse": round(vw_acc / max(1, nb_ep), 5),
                "train_ovw_mse": round(ovw_acc / max(1, nb_ep), 5),
                **v_diag,
                "elapsed_s": round(time.perf_counter() - t_ep0, 2),
            }
            ep_logs.append(ep_rec)
            print(
                f"[W3 EP {ep+1}/{args.epochs}] kl={ep_rec['train_kl']:.4f} vw={ep_rec['train_vw_mse']:.4f} "
                f"ovw={ep_rec['train_ovw_mse']:.4f} | val_kl_B={ep_rec['val_kl_b']:.4f} "
                f"val_kl_S={ep_rec['val_kl_s']:.4f} act_build={ep_rec['act_build_agree']*100:.2f}% ({ep_rec['elapsed_s']:.1f}s)",
                flush=True,
            )

        # Save warm-started M4-Free5 init checkpoint (unmasked vanilla v18!)
        save_ppo_checkpoint(
            out_ckpt,
            student,
            ema=ema,
            optimizer=None,
            meta={
                "warmstart_mode": ("w3_style_kl_blend" if use_style_cond else "w3_kl_blend"),
                "style_cond_dim": int(args.style_cond_dim),
                "ckpt_b": str(args.ckpt_b),
                "ckpt_s": str(args.ckpt_s),
                "maps": map_pool,
                "epochs": int(args.epochs),
                "grad_steps": int(grad_step),
                "total_decisions": 0,
            },
        )
        print(f"[W3 SAVED] {out_ckpt}", flush=True)

        dev_gate: dict[str, Any] = {}
        if not args.skip_dev_gate:
            print(f"[G-W3 DEV GATE] Evaluating {args.dev_deals} deals ({2*args.dev_deals}g) vs T_B & T_S...", flush=True)
            dev_gate = _run_dev_gate(
                ema.ema,
                model_b,
                model_s,
                map_pool=map_pool,
                dev_deals=args.dev_deals,
                dev_seed_base=args.dev_seed_base,
                num_threads=args.threads,
                device=device,
                use_bf16=use_bf16,
                val_diag=ep_logs[-1] if ep_logs else {},
                min_wr=0.45,
                use_style_cond=use_style_cond,
            )
            print(
                f"[G-W3 VERDICT={'PASS' if dev_gate['g_w3_pass'] else 'FAIL'}] "
                f"vs_B={dev_gate['wr_vs_b']*100:.1f}% ({dev_gate['vp_vs_b']:+.2f} VP) | "
                f"vs_S={dev_gate['wr_vs_s']*100:.1f}% ({dev_gate['vp_vs_s']:+.2f} VP) | "
                f"SponII={dev_gate['up_sponsors_mean']*100:.1f}% | "
                f"act_build={dev_gate['val_diag'].get('act_build_agree', 1.0)*100:.2f}%",
                flush=True,
            )

        payload = {
            "mode": "w3_kl_blend",
            "ckpt_b": str(args.ckpt_b),
            "ckpt_s": str(args.ckpt_s),
            "out_ckpt": str(out_ckpt),
            "maps": map_pool,
            "collect_stats": col_stats,
            "soup_results": soup_results,
            "epochs": ep_logs,
            "dev_gate": dev_gate,
            "g_w3_pass": bool(dev_gate.get("g_w3_pass", True)),
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        }
        if args.out_json.strip():
            out_j = Path(args.out_json)
            out_j.parent.mkdir(parents=True, exist_ok=True)
            out_j.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            print(f"[W3 SUMMARY SAVED] {out_j}", flush=True)
    finally:
        if (not args.keep_shards) and shard_dir.exists():
            shutil.rmtree(shard_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
