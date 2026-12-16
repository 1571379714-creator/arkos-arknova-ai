#!/usr/bin/env python3
"""Route 1 High-Throughput Pure-Rust Vectorized PPO Trainer (`train_ppo.py`).

Targets:
  1. >= 40,000 dec/s HONEST END-TO-END PPO throughput on RX 9070 (ROCm 7.2.1 WSL2):
     rollout + H2D + GPU inference + Gumbel sampling + GAE + PPO backward + AdamW + EMA + sync!
  2. Beat every historical same-stage checkpoint (`8M/16M/27M/49M/98M/122M/135M/146M/286M/405M`)
     with ZERO intermediate reward shaping (Iron Law #2).

All #11/#13/#14/#15/#17 safeguards enforced:
  - ROCm RDNA4 math SDPA at import (`configure_rocm_sdpa()`), ZERO `torch.compile`/`CUDAGraph`/fused Adam.
  - 2x double-buffered `PpoVecEnv` pools writing 1D contiguous pinned staging buffers.
  - GPU-resident compact rollout buffer (~0.5 GB VRAM, ~0 MB WSL2 CPU RAM) -> zero H2D in PPO epochs.
  - CPU NumPy `np.repeat` minibatch gather -> ZERO GPU `torch.repeat_interleave`.
  - Exact `turn_gae`, `truncated=1` zero-continuation + masked TD, `episode_id`-guarded `delayed_terminals`.
  - Branchless NaN-safe B2 decoupled hierarchical build entropy (`intra_scale=0.15`).
  - Asymmetric 51-bin HL-Gauss `V_world` (`[-1.2,+1.2]` & `[-75,+75]`, `sigma=0.75*bw`) + optional detached `V_obs`.
  - Stratified `K=1` PFSP EMA opponent league (`pool_fraction=0.15..0.20`).
  - `MemAvailable >= 4.0 GiB` guardrail + `.coop_locks/gpu_heavy.lock` + non-reserved dev eval seed.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import gc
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
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from arknova.rl import encode
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer, GpuStagingBuffer, PinnedStagingBuffer, StratifiedPFSPLeague
from python.ppo.eval_ladder import eval_rust_h2h, eval_vs_rung, format_eval_line
from python.ppo.gae import apply_delayed_terminals, apply_opp_break_events, compute_turn_gae
from python.ppo.model_ppo import (
    CURR_COND_DIM,
    FastArkNovaPPONet,
    INC_AUX_DIM,
    ModelEMA,
    STRATEGIC_FRAME_WORD_IDS,
    STRATEGIC_KL_COV_CTX_IDS,
    _CURR_FILM_PREFIXES,
    _FRESH_HEAD_EMA_PREFIXES,
    _INC_AUX_PREFIXES,
    _OBS_EMA_PREFIXES,
    align_pack_len,
    compute_kl_cov_loss,
    compute_masked_safe_forward_kl,
    compute_mmd_k3_kl,
    compute_mmd_k3_loss,
    compute_parseval_matrix_penalty,
    compute_parseval_penalty,
    compute_plasticity_diagnostics,
    compute_policy_surrogate,
    configure_rocm_sdpa,
    hl_gauss_ce_loss,
    hl_gauss_targets,
    load_ppo_checkpoint,
    log_probabilities,
    sample_gumbel_max,
    save_ppo_checkpoint,
)

configure_rocm_sdpa()
if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _compile_net_submodules(
    net: FastArkNovaPPONet,
    *,
    compile_set_blocks: bool = False,
    compile_hex_gnn: bool = False,
    compile_trunks: bool = False,
    compile_score_opts: bool = False,
    include_value_trunk: bool = True,
) -> None:
    if compile_set_blocks and net.set_blocks is not None:
        for blk in net.set_blocks:
            blk.compile(dynamic=True)
    if compile_hex_gnn and getattr(net, "hex_gnn", None) is not None:
        for layer in net.hex_gnn:
            layer.compile(dynamic=True)
    if compile_trunks:
        if getattr(net, "policy_trunk", None) is not None:
            net.policy_trunk.compile(dynamic=True)
        if include_value_trunk and getattr(net, "value_trunk", None) is not None:
            net.value_trunk.compile(dynamic=True)
        if include_value_trunk and getattr(net, "obs_value_trunk", None) is not None:
            net.obs_value_trunk.compile(dynamic=True)
    if compile_score_opts:
        net.compile_score_options(dynamic=True, compile_gumbel=True)

CTX_UPGRADE_IDS = tuple(
    int(encode.WORD_INDEX[w]) for w in ("upgrade", "upgrade_or_worker") if w in encode.WORD_INDEX
)
WORD_UPGRADE_ID = int(encode.WORD_INDEX.get("upgrade", -1))
WORD_UOW_ID = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
WORD_WORKER_ID = int(encode.WORD_INDEX.get("worker", -1))
WORD_SPONSORS_ID = int(encode.WORD_INDEX.get("sponsors", -1))


def _plan_spon2_upgrade_overrides(
    ctx0_np: np.ndarray,
    counts_np: np.ndarray,
    opt_words_np: np.ndarray,
    force_prob: float,
    rng: np.random.Generator | None,
) -> tuple[list[int], list[int], list[int], list[tuple[int, int]]]:
    """Identify pure `upgrade` frames where `('upgrade', 'sponsors')` is legal.

    Returns `(forced_rows, forced_locals, forced_globals, free_pairs)`:
      - `forced_*`: rows overridden to Sponsors II with probability `force_prob` (policy adv later zeroed).
      - `free_pairs`: `(row, local_spon_idx)` on unforced upgrade frames for live unforced pick-rate tracking.
    """
    forced_rows: list[int] = []
    forced_locals: list[int] = []
    forced_globals: list[int] = []
    free_pairs: list[tuple[int, int]] = []
    if WORD_UPGRADE_ID < 0 or WORD_SPONSORS_ID < 0 or ctx0_np.size == 0:
        return forced_rows, forced_locals, forced_globals, free_pairs
    upg_rows = np.flatnonzero(ctx0_np == WORD_UPGRADE_ID)
    if upg_rows.size == 0:
        return forced_rows, forced_locals, forced_globals, free_pairs
    offsets = np.cumsum(counts_np, dtype=np.int64) - counts_np.astype(np.int64, copy=False)
    for r_i in upg_rows:
        r = int(r_i)
        off = int(offsets[r])
        cnt = int(counts_np[r])
        loc_spon = -1
        for k in range(cnt):
            if int(opt_words_np[off + k, 0]) == WORD_UPGRADE_ID and int(opt_words_np[off + k, 1]) == WORD_SPONSORS_ID:
                loc_spon = k
                break
        if loc_spon < 0:
            continue
        if force_prob > 0.0 and rng is not None and float(rng.random()) < force_prob:
            forced_rows.append(r)
            forced_locals.append(loc_spon)
            forced_globals.append(off + loc_spon)
        else:
            free_pairs.append((r, loc_spon))
    return forced_rows, forced_locals, forced_globals, free_pairs
_RE_BUFFER_NEEDED = re.compile(r"(?:M|needed|need)\s*[=:]\s*(\d+)")


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def lr_schedule(
    decisions: int,
    update_idx: int,
    *,
    lr_max: float,
    lr_min: float,
    warmup_updates: int,
    total_decisions: int,
    decay_start_frac: float,
) -> float:
    """Explicit warmup + flat plateau + late cosine decay (NEVER `adaptive_lr`, per #11 §1.4!)."""
    if update_idx < warmup_updates:
        return lr_max * float(update_idx + 1) / float(max(1, warmup_updates))
    frac = min(1.0, float(decisions) / float(max(1, total_decisions)))
    if frac <= decay_start_frac:
        return lr_max
    prog = (frac - decay_start_frac) / max(1e-6, 1.0 - decay_start_frac)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def linear_schedule(decisions: int, start_val: float, end_val: float, total_decisions: int) -> float:
    frac = min(1.0, float(decisions) / float(max(1, total_decisions)))
    return start_val + frac * (end_val - start_val)


def _call_with_auto_resize(fn, l_buf: PinnedStagingBuffer, o_buf: PinnedStagingBuffer | None, *args):
    """Call Rust `*_into` method and cleanly resize ONLY the overflowing staging buffer on `PyBufferError`."""
    for _ in range(4):
        try:
            return fn(*args)
        except BufferError as exc:
            msg = str(exc)
            m = _RE_BUFFER_NEEDED.search(msg)
            needed = int(m.group(1)) if m else 0
            is_opp_msg = "opp" in msg.lower()
            if o_buf is not None and (is_opp_msg or (needed > 0 and needed > o_buf.option_cap and needed <= l_buf.option_cap)):
                o_buf.ensure_option_cap(max(needed, int(o_buf.option_cap * 1.5) + 4096))
            elif needed > l_buf.option_cap:
                l_buf.ensure_option_cap(needed)
            else:
                # Fallback if message didn't specify count: resize both conservatively
                l_buf.ensure_option_cap(int(l_buf.option_cap * 1.4) + 4096)
                if o_buf is not None:
                    o_buf.ensure_option_cap(int(o_buf.option_cap * 1.4) + 4096)
    raise RuntimeError("Exceeded max option buffer resize attempts!")


ALL_10_MAPS: tuple[str, ...] = (
    "map0",
    "plana",
    "plan1a",
    "plan2a",
    "plan3a",
    "plan4a",
    "plan5a",
    "plan6a",
    "plan7a",
    "plan8a",
)


def parse_map_pool_arg(spec: str | list[str] | None) -> list[str]:
    if spec is None:
        return ["map0"]
    items = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for raw in items:
        for tok in str(raw).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t in ("10maps", "all10", "all"):
                out.extend(ALL_10_MAPS)
            else:
                out.append(t)
    return out or ["map0"]


class PipelinedPpoCollector:
    """2x double-buffered pure-Rust `PpoVecEnv` rollout collector with 100% CPU/GPU overlap."""

    def __init__(
        self,
        *,
        envs_per_pool: int,
        base_seed: int,
        num_threads: int,
        encoder_version: int,
        privileged: bool,
        pool_fraction: float,
        max_decisions: int,
        device: torch.device,
        init_pool_active: bool = False,
        num_pools: int = 2,
        map_pool: list[str] | None = None,
        opp_map_pool: list[str] | None = None,
        opp_map_weights: list[float] | None = None,
        asym_selfplay_prob: float = 0.0,
        pack_len_align: int = 16,
        collect_inc_aux: bool = False,
        curriculum_p_drop1: list[float] | None = None,
        curriculum_p_first_upg: list[float] | None = None,
        curriculum_p_w2_1w: float = 0.0,
        curriculum_mirror_sp: bool = False,
        emit_curriculum_meta: bool = False,
        style_from_forbid_build: bool = False,
    ):
        assert num_pools in (1, 2), f"num_pools must be 1 or 2, got {num_pools}"
        self.num_pools = int(num_pools)
        self.envs_per_pool = int(envs_per_pool)
        self.total_envs = self.num_pools * self.envs_per_pool
        self.encoder_version = int(encoder_version)
        self.privileged = bool(privileged)
        self.pool_fraction = float(pool_fraction)
        self.device = device
        self.map_pool = list(map_pool) if map_pool else ["map0"]
        self.opp_map_pool = list(opp_map_pool) if opp_map_pool else []
        self.opp_map_weights = list(opp_map_weights) if opp_map_weights else []
        self.asym_selfplay_prob = float(asym_selfplay_prob)
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        self.curriculum_p_drop1 = [float(x) for x in curriculum_p_drop1] if curriculum_p_drop1 is not None else [0.0] * 5
        self.curriculum_p_first_upg = (
            [float(x) for x in curriculum_p_first_upg] if curriculum_p_first_upg is not None else [0.0] * 5
        )
        self.curriculum_p_w2_1w = float(curriculum_p_w2_1w)
        self.curriculum_mirror_sp = bool(curriculum_mirror_sp)
        self.style_from_forbid_build = bool(style_from_forbid_build)
        self.emit_curriculum_meta = bool(
            emit_curriculum_meta
            or self.style_from_forbid_build
            or any(x > 0.0 for x in self.curriculum_p_drop1)
            or any(x > 0.0 for x in self.curriculum_p_first_upg)
            or self.curriculum_p_w2_1w > 0.0
        )
        use_v18 = self.encoder_version >= 18
        init_frac = self.pool_fraction if init_pool_active else 0.0
        self._pool_fracs = self._compute_pool_fracs(init_frac)

        def _make_pool(p_idx: int):
            kw: dict[str, Any] = dict(
                n_envs=self.envs_per_pool,
                base_seed=int(base_seed + p_idx * 10007),
                num_threads=int(num_threads),
                v18_housing=use_v18,
                privileged=self.privileged,
                pool_fraction=self._pool_fracs[p_idx],
                max_decisions=int(max_decisions),
                use_py_rng=False,
                map_pool=self.map_pool,
                opp_map_pool=(self.opp_map_pool if self.opp_map_pool else None),
                opp_map_weights=(self.opp_map_weights if self.opp_map_weights else None),
                asym_selfplay_prob=self.asym_selfplay_prob,
            )
            if self.collect_inc_aux:
                kw["collect_inc_aux"] = True
            if self.emit_curriculum_meta:
                kw["curriculum_p_drop1"] = list(self.curriculum_p_drop1)
                kw["curriculum_p_first_upg"] = list(self.curriculum_p_first_upg)
                kw["curriculum_p_w2_1w"] = float(self.curriculum_p_w2_1w)
                kw["curriculum_mirror_sp"] = self.curriculum_mirror_sp
                kw["emit_curriculum_meta"] = True
            return arknova_rs.PpoVecEnv(**kw)

        self.pools = [_make_pool(p) for p in range(self.num_pools)]
        pin = device.type == "cuda"
        self.l_bufs = [
            PinnedStagingBuffer(
                self.envs_per_pool,
                encoder_version=self.encoder_version,
                privileged=self.privileged,
                pin_memory=pin,
            )
            for _ in range(self.num_pools)
        ]
        self.o_bufs = [
            PinnedStagingBuffer(
                self.envs_per_pool,
                encoder_version=self.encoder_version,
                privileged=False,  # Opponent policy NEVER needs priv_*!
                option_cap=max(4096, self.envs_per_pool * 24),
                pin_memory=pin,
            )
            for _ in range(self.num_pools)
        ]
        self.boot_buf = PinnedStagingBuffer(
            self.envs_per_pool,
            encoder_version=self.encoder_version,
            privileged=self.privileged,
            option_cap=64,  # encode_all_for_bootstrap_into skips options!
            pin_memory=pin,
        )
        # Pre-allocated reusable GPU staging buffers for zero-alloc opponent & bootstrap inference!
        self.o_gpu_stages = [
            GpuStagingBuffer(
                self.envs_per_pool,
                self.device,
                encoder_version=self.encoder_version,
                privileged=False,
                include_options=True,
                opt_cap=max(4096, self.envs_per_pool * 24),
                pack_len_align=self.pack_len_align,
            )
            for _ in range(self.num_pools)
        ]
        self.boot_gpu_stage = GpuStagingBuffer(
            self.envs_per_pool,
            self.device,
            encoder_version=self.encoder_version,
            privileged=self.privileged,
            include_options=False,
            pack_len_align=self.pack_len_align,
        )
        # Pre-allocated pinned D2H staging buffers for async action & value readback (overlaps with nxt_gpu!)
        self.d2h_act_l = [torch.empty((self.envs_per_pool,), dtype=torch.int32, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_val_l = [torch.empty((2, self.envs_per_pool), dtype=torch.float32, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_act_o = [torch.empty((self.envs_per_pool,), dtype=torch.int32, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_events = [torch.cuda.Event() if pin else None for _ in range(self.num_pools)]
        self.active_pool_frac = float(init_frac)
        self.states: list[tuple[Any, ...]] = [None] * self.num_pools  # type: ignore[list-item]
        self._prime_initial()

    def _prime_initial(self) -> None:
        for p in range(self.num_pools):
            def _do(pool=self.pools[p], lb=self.l_bufs[p], ob=self.o_bufs[p], pf=self._pool_fracs[p]):
                return pool.encode_initial_into(lb.rust_dict, ob.rust_dict if pf > 0.0 else None)

            self.states[p] = _call_with_auto_resize(_do, self.l_bufs[p], self.o_bufs[p])

    def _compute_pool_fracs(self, frac: float) -> list[float]:
        frac = float(max(0.0, min(1.0, frac)))
        if self.num_pools == 1:
            return [frac]
        if frac <= 0.0:
            return [0.0, 0.0]
        if frac <= 0.4 + 1e-9:
            # Mainline asymmetric split (bit-identical to prior behavior!):
            # Pool 0 stays pure self-play, Pool 1 carries 2x pool_fraction.
            return [0.0, min(0.8, 2.0 * frac)]
        if frac >= 0.5 - 1e-9:
            # High-external Exploiter split: Pool 0 is 100% locked VsOpponent (50% global, zero swap),
            # Pool 1 carries residual VsOpponent + all SelfPlay (e.g. frac=0.70 -> [1.0, 0.4]!).
            return [1.0, max(0.0, min(1.0, 2.0 * frac - 1.0))]
        return [frac, frac]

    def set_pool_fraction(self, frac: float) -> None:
        frac = float(max(0.0, min(1.0, frac)))
        if abs(frac - self.active_pool_frac) < 1e-6:
            return
        self.active_pool_frac = frac
        self._pool_fracs = self._compute_pool_fracs(frac)
        for p in range(self.num_pools):
            self.pools[p].set_pool_fraction(self._pool_fracs[p])

    def set_opp_map_weights(self, weights: list[float]) -> None:
        self.opp_map_weights = [float(w) for w in weights]
        for p in range(self.num_pools):
            self.pools[p].set_opp_map_weights(self.opp_map_weights)

    def set_upgrade_curriculum(
        self,
        p_drop1: list[float],
        p_first_upg: list[float],
        p_w2_1w: float = 0.0,
        *,
        immediate: bool = False,
    ) -> None:
        """Update per-episode stochastic upgrade curriculum probabilities on all pools (default `immediate=False`
        so in-flight episodes finish under their episode-constant mask with zero mid-episode GAE discontinuity!)."""
        d1 = [float(x) for x in p_drop1]
        f1 = [float(x) for x in p_first_upg]
        w2 = float(p_w2_1w)
        self.curriculum_p_drop1 = d1
        self.curriculum_p_first_upg = f1
        self.curriculum_p_w2_1w = w2
        for p in range(self.num_pools):
            self.pools[p].set_upgrade_curriculum(d1, f1, w2, bool(immediate))

    @torch.no_grad()
    def _launch_pool_gpu(
        self,
        p: int,
        rollout_buf: GpuRolloutBuffer,
        learner_net: FastArkNovaPPONet,
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | None,
        use_bf16: bool,
        *,
        spon2_force_prob: float = 0.0,
        spon2_rng: np.random.Generator | None = None,
        track_spon2: bool = False,
    ) -> dict[str, Any]:
        n_l, m_l, pack_l, n_o, m_o, pack_o, meta = self.states[p]
        is_cuda = self.device.type == "cuda"
        res: dict[str, Any] = {
            "p": p,
            "n_l": int(n_l),
            "n_o": int(n_o),
            "meta": meta,
            "s0": rollout_buf.cur_steps,
            "s1": rollout_buf.cur_steps,
            "act_l_gpu": None,
            "v_win_gpu": None,
            "v_mgn_gpu": None,
            "act_o_gpu": None,
        }
        if n_l > 0:
            # Direct zero-copy async DMA from pinned buffer straight into VRAM rollout slot!
            curr_meta_np = None
            if rollout_buf.has_curriculum and "slot_forbid_mask" in meta:
                curr_meta_np = (
                    meta["slot_forbid_mask"],
                    meta["slot_first_upg"],
                    meta["opp_forbid_mask"],
                    meta["opp_first_upg"],
                )
            s0, s1, gpu_l = rollout_buf.stage_from_pinned(
                self.l_bufs[p], n=n_l, m=m_l, pack_len=pack_l, curr_meta_np=curr_meta_np
            )
            pk_l_eff = int(gpu_l["packed_card_ids"].shape[1])
            sid_l = (
                _style_id_from_forbid_mask(gpu_l["slot_forbid_mask"])
                if (self.style_from_forbid_build and "slot_forbid_mask" in gpu_l)
                else None
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                logp_l, v_win, v_mgn = learner_net.forward_act(
                    gpu_l, pack_len=pk_l_eff, need_value=True, style_id=sid_l
                )
            act_l_gpu, _, old_lp_gpu = learner_net.sample_actions(logp_l, gpu_l["owner"].long(), gpu_l["counts"])
            if spon2_force_prob > 0.0 or track_spon2:
                f_rows, f_locs, f_globs, free_pairs = _plan_spon2_upgrade_overrides(
                    self.l_bufs[p].context[:n_l, 0].numpy(),
                    self.l_bufs[p].counts[:n_l].numpy(),
                    self.l_bufs[p].option_words[:m_l, :2].numpy(),
                    spon2_force_prob,
                    spon2_rng,
                )
                if f_rows:
                    r_t = torch.tensor(f_rows, dtype=torch.long, device=self.device)
                    loc_t = torch.tensor(f_locs, dtype=act_l_gpu.dtype, device=self.device)
                    g_t = torch.tensor(f_globs, dtype=torch.long, device=self.device)
                    act_l_gpu[r_t] = loc_t
                    old_lp_gpu[r_t] = logp_l[g_t]
                    res["spon2_forced_steps"] = [s0 + r for r in f_rows]
                if free_pairs:
                    res["spon2_free_pairs"] = free_pairs
            rollout_buf.old_logp[s0:s1].copy_(old_lp_gpu)
            # Async non-blocking D2H into pre-allocated pinned host slots (overlaps with nxt_gpu!)
            self.d2h_act_l[p][:n_l].copy_(act_l_gpu, non_blocking=is_cuda)
            self.d2h_val_l[p][:, :n_l].copy_(torch.stack((v_win.float(), v_mgn.float()), dim=0), non_blocking=is_cuda)
            res["s0"] = s0
            res["s1"] = s1

        if n_o > 0:
            pool_opp = opp_net[p] if isinstance(opp_net, (list, tuple)) else opp_net
            assert pool_opp is not None
            gpu_o, pk_o_eff = self.o_gpu_stages[p].stage_from_pinned(
                self.o_bufs[p], n=n_o, m=m_o, pack_len=pack_o, include_priv=False, include_options=True
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                logp_o, _, _ = pool_opp.forward_act(gpu_o, pack_len=pk_o_eff, need_value=False)
            act_o_gpu, _, _ = pool_opp.sample_actions(logp_o, gpu_o["owner"].long(), gpu_o["counts"])
            self.d2h_act_o[p][:n_o].copy_(act_o_gpu, non_blocking=is_cuda)

        if self.d2h_events[p] is not None:
            self.d2h_events[p].record()
        return res

    @torch.no_grad()
    def collect_rollout(
        self,
        rollout_buf: GpuRolloutBuffer,
        learner_net: FastArkNovaPPONet,
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | None,
        *,
        horizon: int,
        use_bf16: bool,
        gamma: float,
        lam: float,
        turn_gae: bool,
        margin_reward_coef: float,
        collect_aux: bool,
        aux_boot_weight: float = 0.0,
        aux_target_net: FastArkNovaPPONet | None = None,
        collect_inc_aux: bool = False,
        inc_aux_boot_weight: float = 0.0,
        inc_aux_target_net: FastArkNovaPPONet | None = None,
        win_speed_coef: float = 0.0,
        win_speed_ref_turns: float = 33.0,
        win_speed_scale_turns: float = 10.0,
        win_speed_mode: str = "zero_sum",
        spon2_force_prob: float = 0.0,
        spon2_rng: np.random.Generator | None = None,
        track_spon2: bool = False,
    ) -> dict[str, Any]:
        """Collect `horizon` ticks across both pools (2x CPU/GPU overlapped) and compute exact `turn_gae`."""
        learner_net.eval()
        if isinstance(opp_net, (list, tuple)):
            for on in opp_net:
                if on is not None:
                    on.eval()
        elif opp_net is not None:
            opp_net.eval()
        rollout_buf.reset()
        t0 = time.perf_counter()

        last_learner_idx = np.full(self.total_envs, -1, dtype=np.int32)
        last_learner_ep = np.zeros(self.total_envs, dtype=np.uint64)
        n_delayed_patched = 0
        n_delayed_ignored = 0
        spon2_forced_steps: list[int] = []
        spon2_free_picks = 0
        spon2_free_total = 0
        uow_w1_free_worker_picks = 0
        uow_w1_free_total = 0

        def _commit_and_step(inflight: dict[str, Any]) -> None:
            nonlocal n_delayed_patched, n_delayed_ignored, spon2_free_picks, spon2_free_total
            nonlocal uow_w1_free_worker_picks, uow_w1_free_total
            p = inflight["p"]
            slot_off = p * self.envs_per_pool
            n_l = inflight["n_l"]
            n_o = inflight["n_o"]
            meta = inflight["meta"]
            s0 = inflight["s0"]
            s1 = inflight["s1"]

            # Synchronize strictly on pool `p`'s D2H event (guarantees both H2D DMA & D2H readback completed!)
            if self.d2h_events[p] is not None:
                self.d2h_events[p].synchronize()

            if n_l > 0:
                act_l_np = self.d2h_act_l[p][:n_l].numpy()
                # Track FREE-only `UpgradeOrWorker` at `workers == 1` worker pick rate (#160 diagnostic, <5us!)
                if WORD_UOW_ID >= 0 and WORD_WORKER_ID >= 0:
                    ctx0_np = self.l_bufs[p].context[:n_l, 0].numpy()
                    uow_mask = (ctx0_np == WORD_UOW_ID) & (self.l_bufs[p].scalars[:n_l, 5].numpy() < 0.375)
                    if "slot_forbid_mask" in meta and "slot_first_upg" in meta:
                        uow_mask = (
                            uow_mask
                            & (np.asarray(meta["slot_forbid_mask"][:n_l], dtype=np.uint8) == 0)
                            & (np.asarray(meta["slot_first_upg"][:n_l], dtype=np.uint8) == 0)
                        )
                    uow_rows = np.flatnonzero(uow_mask)
                    if uow_rows.size > 0:
                        c_np = self.l_bufs[p].counts[:n_l].numpy()
                        starts_np = np.cumsum(c_np, dtype=np.int64) - c_np
                        ow0_np = self.l_bufs[p].option_words[:, 0].numpy()
                        for r_u in uow_rows.tolist():
                            uow_w1_free_total += 1
                            g_opt = int(starts_np[r_u]) + int(act_l_np[r_u])
                            if int(ow0_np[g_opt]) == WORD_WORKER_ID:
                                uow_w1_free_worker_picks += 1
                f_steps = inflight.get("spon2_forced_steps")
                if f_steps:
                    spon2_forced_steps.extend(f_steps)
                free_p = inflight.get("spon2_free_pairs")
                if free_p:
                    spon2_free_total += len(free_p)
                    for r_idx, loc_spon in free_p:
                        if int(act_l_np[r_idx]) == loc_spon:
                            spon2_free_picks += 1
                vw_np = self.d2h_val_l[p][0, :n_l].numpy()
                vm_np = self.d2h_val_l[p][1, :n_l].numpy()
                l_slots = np.asarray(meta["learner_slots"], dtype=np.int32)
                rollout_buf.record_step_meta_cpu(
                    s0,
                    s1,
                    chosen_local_np=act_l_np,
                    v_win_np=vw_np,
                    v_mgn_np=vm_np,
                    slot_id_np=l_slots + slot_off,
                    episode_id_np=np.asarray(meta["episode_id"], dtype=np.uint64),
                    actor_np=np.asarray(meta["actor"], dtype=np.uint8),
                    is_turn_np=np.asarray(meta["is_turn"], dtype=np.uint8),
                    crossed_opp_np=np.asarray(meta["crossed_opp_turn"], dtype=np.uint8),
                    turn_number_np=np.asarray(meta["turn_number"], dtype=np.int16),
                )
            else:
                act_l_np = np.empty((0,), dtype=np.int32)
                l_slots = np.empty((0,), dtype=np.int32)

            act_o_np = self.d2h_act_o[p][:n_o].numpy() if n_o > 0 else np.empty((0,), dtype=np.int32)

            # Step pool `p` and encode S_{t+1} directly into `l_bufs[p]` (overlapped with GPU running `1 - p`!)
            use_dual = (self._pool_fracs[p] > 0.0) or (n_o > 0)
            if use_dual:
                def _step_dual():
                    return self.pools[p].step_and_encode_dual_into(
                        act_l_np, act_o_np, self.l_bufs[p].rust_dict, self.o_bufs[p].rust_dict
                    )

                step_res = _call_with_auto_resize(_step_dual, self.l_bufs[p], self.o_bufs[p])
            else:
                def _step_sp():
                    return self.pools[p].step_and_encode_into(act_l_np, self.l_bufs[p].rust_dict)

                step_res = _call_with_auto_resize(_step_sp, self.l_bufs[p], None)

            nxt_n_l, nxt_m_l, nxt_pk_l, nxt_n_o, nxt_m_o, nxt_pk_o, step_meta = step_res
            self.states[p] = (nxt_n_l, nxt_m_l, nxt_pk_l, nxt_n_o, nxt_m_o, nxt_pk_o, step_meta["next"])

            # Patch transition outcomes of action_t onto [s0:s1]
            if n_l > 0:
                d_arr = np.asarray(step_meta["done"], dtype=np.uint8)
                tr_arr = np.asarray(step_meta["truncated"], dtype=np.uint8)
                out_arr = np.asarray(step_meta["outcome_actor"], dtype=np.float32)
                mgn_arr = np.asarray(step_meta["vp_margin_actor"], dtype=np.float32)
                rollout_buf.done_cpu[s0:s1] = d_arr[:n_l]
                rollout_buf.truncated_cpu[s0:s1] = tr_arr[:n_l]
                rollout_buf.outcome_cpu[s0:s1] = out_arr[:n_l]
                rollout_buf.vp_margin_cpu[s0:s1] = mgn_arr[:n_l]

                if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) and step_meta.get("final_aux"):
                    for local_i, fa in step_meta["final_aux"]:
                        rollout_buf.final_aux_by_idx[s0 + int(local_i)] = fa

                if collect_inc_aux and rollout_buf.step_break_occ_cpu is not None:
                    assert rollout_buf.step_first_break_inc_cpu is not None
                    assert rollout_buf.step_total_break_inc_cpu is not None
                    assert rollout_buf.step_cur_stats_cpu is not None
                    b_occ = np.asarray(step_meta["step_break_occ"], dtype=np.uint8)[:n_l]
                    b_inc = np.asarray(step_meta["step_break_inc"], dtype=np.float32)[:n_l]
                    c_st = np.asarray(step_meta["step_cur_stats"], dtype=np.int16)[:n_l]
                    rollout_buf.step_break_occ_cpu[s0:s1] = b_occ
                    rollout_buf.step_first_break_inc_cpu[s0:s1] = b_inc
                    rollout_buf.step_total_break_inc_cpu[s0:s1] = b_inc
                    rollout_buf.step_cur_stats_cpu[s0:s1] = c_st

                # Vectorized open-step pointer update (only needed when pool has VsOpponent slots!)
                if use_dual:
                    g_slots = l_slots + slot_off
                    ended = (d_arr[:n_l] != 0) | (tr_arr[:n_l] != 0)
                    last_learner_idx[g_slots] = np.where(ended, -1, np.arange(s0, s1, dtype=np.int32))
                    last_learner_ep[g_slots] = rollout_buf.episode_id_cpu[s0:s1]

            # Patch any opponent-step Break events in `VsOpponent` slots BEFORE `delayed_terminals` clears `last_learner_idx`!
            opp_brk_list = step_meta.get("opp_break_events") if collect_inc_aux else None
            if opp_brk_list and rollout_buf.step_break_occ_cpu is not None:
                assert rollout_buf.step_first_break_inc_cpu is not None
                assert rollout_buf.step_total_break_inc_cpu is not None
                apply_opp_break_events(
                    opp_brk_list,
                    last_learner_idx,
                    last_learner_ep,
                    step_break_occ=rollout_buf.step_break_occ_cpu,
                    step_first_break_inc=rollout_buf.step_first_break_inc_cpu,
                    step_total_break_inc=rollout_buf.step_total_break_inc_cpu,
                    slot_offset=slot_off,
                )

            # Patch any opponent-triggered `delayed_terminals` (strictly guarded by `episode_id`!)
            dt_list = step_meta.get("delayed_terminals")
            if dt_list:
                pt, ig = apply_delayed_terminals(
                    dt_list,
                    last_learner_idx,
                    last_learner_ep,
                    done=rollout_buf.done_cpu,
                    truncated=rollout_buf.truncated_cpu,
                    outcome=rollout_buf.outcome_cpu,
                    vp_margin=rollout_buf.vp_margin_cpu,
                    final_aux_by_idx=(
                        rollout_buf.final_aux_by_idx
                        if (collect_aux or collect_inc_aux or win_speed_coef > 0.0)
                        else None
                    ),
                    slot_offset=slot_off,
                )
                n_delayed_patched += pt
                n_delayed_ignored += ig

        _sp_kw = dict(spon2_force_prob=spon2_force_prob, spon2_rng=spon2_rng, track_spon2=track_spon2)
        if self.num_pools == 1:
            # 1-Pool synchronous loop (`B_act = E` for maximum GPU occupancy at small E!)
            for _ in range(int(horizon)):
                cur_gpu = self._launch_pool_gpu(0, rollout_buf, learner_net, opp_net, use_bf16, **_sp_kw)
                _commit_and_step(cur_gpu)
        else:
            # 2x Double-Buffered Pipeline Loop: 2 * horizon half-steps (horizon full ticks per pool)
            cur_p = 0
            cur_gpu = self._launch_pool_gpu(cur_p, rollout_buf, learner_net, opp_net, use_bf16, **_sp_kw)
            total_halves = 2 * int(horizon)
            for _ in range(total_halves - 1):
                nxt_p = 1 - cur_p
                nxt_gpu = self._launch_pool_gpu(nxt_p, rollout_buf, learner_net, opp_net, use_bf16, **_sp_kw)
                _commit_and_step(cur_gpu)
                cur_p = nxt_p
                cur_gpu = nxt_gpu
            # Drain final in-flight GPU step cleanly so both `self.states` stay primed for next rollout!
            _commit_and_step(cur_gpu)

        t_rollout_done = time.perf_counter()

        # Bootstrap V(S_T) across ALL `num_pools * envs_per_pool` slots (100% zero-sum exact!)
        boot_v_win = np.zeros(self.total_envs, dtype=np.float32)
        boot_v_mgn = np.zeros(self.total_envs, dtype=np.float32)
        boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
        boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
        boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
        boot_ep = np.zeros(self.total_envs, dtype=np.uint64)
        do_aux_boot = collect_aux and float(aux_boot_weight) > 0.0 and learner_net.use_aux_heads
        do_inc_boot = collect_inc_aux and float(inc_aux_boot_weight) > 0.0 and learner_net.use_inc_aux
        boot_turn = np.zeros(self.total_envs, dtype=np.int16) if (do_aux_boot or collect_inc_aux) else None
        boot_aux_sc = np.zeros((self.total_envs, 5), dtype=np.float32) if do_aux_boot else None
        boot_aux_bin = np.zeros((self.total_envs, 16), dtype=np.float32) if do_aux_boot else None
        boot_cur_stats = np.zeros((self.total_envs, 6), dtype=np.int16) if collect_inc_aux else None
        boot_in_break_phase2 = np.zeros(self.total_envs, dtype=np.uint8) if collect_inc_aux else None
        boot_inc_aux = np.zeros((self.total_envs, INC_AUX_DIM), dtype=np.float32) if do_inc_boot else None
        is_cuda = self.device.type == "cuda"

        def _extract_boot_curr(
            bm: dict[str, Any], n_rows: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
            if not self.emit_curriculum_meta or "slot_forbid_mask" not in bm:
                return None
            return (
                torch.as_tensor(np.asarray(bm["slot_forbid_mask"][:n_rows], dtype=np.uint8), dtype=torch.uint8, device=self.device),
                torch.as_tensor(np.asarray(bm["slot_first_upg"][:n_rows], dtype=np.uint8), dtype=torch.uint8, device=self.device),
                torch.as_tensor(np.asarray(bm["opp_forbid_mask"][:n_rows], dtype=np.uint8), dtype=torch.uint8, device=self.device),
                torch.as_tensor(np.asarray(bm["opp_first_upg"][:n_rows], dtype=np.uint8), dtype=torch.uint8, device=self.device),
            )

        def _eval_boot(
            gb: dict[str, torch.Tensor],
            pk_b: int,
            boot_curr: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
            asc = abin = inc_p = None
            boot_sid = (
                _style_id_from_forbid_mask(boot_curr[0])
                if (self.style_from_forbid_build and boot_curr is not None)
                else None
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                need_l_aux = do_aux_boot and aux_target_net is None
                need_l_inc = do_inc_boot and inc_aux_target_net is None
                if need_l_aux and need_l_inc:
                    vw, vm, asc, abin, inc_p = learner_net.forward_value(
                        gb, pack_len=pk_b, return_aux=True, return_inc_aux=True, curr_meta=boot_curr, style_id=boot_sid
                    )
                elif need_l_aux:
                    vw, vm, asc, abin = learner_net.forward_value(
                        gb, pack_len=pk_b, return_aux=True, curr_meta=boot_curr, style_id=boot_sid
                    )
                elif need_l_inc:
                    vw, vm, inc_p = learner_net.forward_value(
                        gb, pack_len=pk_b, return_inc_aux=True, curr_meta=boot_curr, style_id=boot_sid
                    )
                else:
                    vw, vm = learner_net.forward_value(gb, pack_len=pk_b, curr_meta=boot_curr, style_id=boot_sid)

                ext_aux = do_aux_boot and aux_target_net is not None
                ext_inc = do_inc_boot and inc_aux_target_net is not None
                if ext_aux and ext_inc and (aux_target_net is inc_aux_target_net):
                    assert aux_target_net is not None
                    _, _, asc, abin, inc_p = aux_target_net.forward_value(
                        gb, pack_len=pk_b, return_aux=True, return_inc_aux=True, curr_meta=boot_curr, style_id=boot_sid
                    )
                else:
                    if ext_aux:
                        assert aux_target_net is not None
                        _, _, asc, abin = aux_target_net.forward_value(
                            gb, pack_len=pk_b, return_aux=True, curr_meta=boot_curr, style_id=boot_sid
                        )
                    if ext_inc:
                        assert inc_aux_target_net is not None
                        _, _, inc_p = inc_aux_target_net.forward_value(
                            gb, pack_len=pk_b, return_inc_aux=True, curr_meta=boot_curr, style_id=boot_sid
                        )
            return vw, vm, asc, abin, inc_p

        for p in range(self.num_pools):
            off = p * self.envs_per_pool
            n_l, _m_l, pack_l, n_o, _m_o, _pack_o, meta = self.states[p]
            if n_o == 0 and n_l == self.envs_per_pool:
                # Pure self-play fast path: S_T is ALREADY encoded in `l_bufs[p]`!
                gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                    self.l_bufs[p], n=n_l, m=0, pack_len=pack_l, include_priv=self.privileged, include_options=False
                )
                b_n = n_l
                b_meta = meta
                boot_curr = _extract_boot_curr(b_meta, b_n)
                vw, vm, asc, abin, inc_p = _eval_boot(gb, pk_b, boot_curr)
            else:
                # Mixed SelfPlay + VsOpponent: encode all B slots (skips options!) for exact bootstrap!
                b_n, b_pk, b_meta = self.pools[p].encode_all_for_bootstrap_into(self.boot_buf.rust_dict)
                gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                    self.boot_buf, n=b_n, m=0, pack_len=b_pk, include_priv=self.privileged, include_options=False
                )
                boot_curr = _extract_boot_curr(b_meta, b_n)
                vw, vm, asc, abin, inc_p = _eval_boot(gb, pk_b, boot_curr)

            boot_v_win[off : off + b_n] = vw.float().cpu().numpy()
            boot_v_mgn[off : off + b_n] = vm.float().cpu().numpy()
            boot_actor[off : off + b_n] = np.asarray(b_meta["actor"], dtype=np.uint8)
            boot_is_turn[off : off + b_n] = np.asarray(b_meta["is_turn"], dtype=np.uint8)
            boot_crossed_opp[off : off + b_n] = np.asarray(b_meta["crossed_opp_turn"], dtype=np.uint8)
            boot_ep[off : off + b_n] = np.asarray(b_meta["episode_id"], dtype=np.uint64)
            if boot_turn is not None:
                boot_turn[off : off + b_n] = np.asarray(b_meta["turn_number"], dtype=np.int16)
            if do_aux_boot and asc is not None and abin is not None:
                assert boot_aux_sc is not None and boot_aux_bin is not None
                boot_aux_sc[off : off + b_n] = asc.float().cpu().numpy()
                boot_aux_bin[off : off + b_n] = abin.float().cpu().numpy()
            if collect_inc_aux:
                assert boot_cur_stats is not None and boot_in_break_phase2 is not None
                if "boot_cur_stats" in b_meta:
                    boot_cur_stats[off : off + b_n] = np.asarray(b_meta["boot_cur_stats"], dtype=np.int16)
                if "boot_in_break_phase2" in b_meta:
                    boot_in_break_phase2[off : off + b_n] = np.asarray(b_meta["boot_in_break_phase2"], dtype=np.uint8)
                if do_inc_boot and inc_p is not None:
                    assert boot_inc_aux is not None
                    boot_inc_aux[off : off + b_n] = inc_p.float().cpu().numpy()

        n_tot = rollout_buf.cur_steps
        need_final_aux = collect_aux or collect_inc_aux or win_speed_coef > 0.0
        gae_res = compute_turn_gae(
            n_envs=self.total_envs,
            tick_starts=rollout_buf.tick_starts,
            tick_ends=rollout_buf.tick_ends,
            slot_id=rollout_buf.slot_id_cpu[:n_tot],
            episode_id=rollout_buf.episode_id_cpu[:n_tot],
            actor=rollout_buf.actor_cpu[:n_tot],
            is_turn=rollout_buf.is_turn_cpu[:n_tot],
            crossed_opp_turn=rollout_buf.crossed_opp_cpu[:n_tot],
            done=rollout_buf.done_cpu[:n_tot],
            truncated=rollout_buf.truncated_cpu[:n_tot],
            outcome=rollout_buf.outcome_cpu[:n_tot],
            vp_margin=rollout_buf.vp_margin_cpu[:n_tot],
            v_win=rollout_buf.v_win_cpu[:n_tot],
            v_mgn=rollout_buf.v_mgn_cpu[:n_tot],
            boot_v_win=boot_v_win,
            boot_v_mgn=boot_v_mgn,
            boot_actor=boot_actor,
            boot_is_turn=boot_is_turn,
            boot_crossed_opp=boot_crossed_opp,
            boot_ep=boot_ep,
            gamma=gamma,
            lam=lam,
            turn_gae=turn_gae,
            margin_reward_coef=margin_reward_coef,
            win_speed_coef=win_speed_coef,
            win_speed_ref_turns=win_speed_ref_turns,
            win_speed_scale_turns=win_speed_scale_turns,
            win_speed_mode=win_speed_mode,
            turn_number=rollout_buf.turn_number_cpu[:n_tot] if need_final_aux else None,
            final_aux_by_idx=rollout_buf.final_aux_by_idx if need_final_aux else None,
            boot_turn_number=boot_turn,
            boot_aux_scalars=boot_aux_sc,
            boot_aux_binary=boot_aux_bin,
            aux_boot_weight=float(aux_boot_weight) if do_aux_boot else 0.0,
            step_break_occ=(
                rollout_buf.step_break_occ_cpu[:n_tot]
                if (collect_inc_aux and rollout_buf.step_break_occ_cpu is not None)
                else None
            ),
            step_first_break_inc=(
                rollout_buf.step_first_break_inc_cpu[:n_tot]
                if (collect_inc_aux and rollout_buf.step_first_break_inc_cpu is not None)
                else None
            ),
            step_total_break_inc=(
                rollout_buf.step_total_break_inc_cpu[:n_tot]
                if (collect_inc_aux and rollout_buf.step_total_break_inc_cpu is not None)
                else None
            ),
            step_cur_stats=(
                rollout_buf.step_cur_stats_cpu[:n_tot]
                if (collect_inc_aux and rollout_buf.step_cur_stats_cpu is not None)
                else None
            ),
            boot_cur_stats=boot_cur_stats,
            boot_in_break_phase2=boot_in_break_phase2,
            boot_inc_aux=boot_inc_aux,
            inc_aux_boot_weight=float(inc_aux_boot_weight) if do_inc_boot else 0.0,
        )
        if spon2_forced_steps:
            gae_res.adv[spon2_forced_steps] = 0.0
        rollout_buf.set_gae_targets(
            gae_res.adv,
            gae_res.ret_win,
            gae_res.ret_mgn,
            gae_res.td_valid,
            aux_valid=gae_res.aux_valid,
            aux_scalars=gae_res.aux_scalars,
            aux_binary=gae_res.aux_binary,
            inc_aux_targets=gae_res.inc_aux_targets,
            inc_aux_weights=gae_res.inc_aux_weights,
        )
        # Explained variance diagnostics (`EV(v_win, ret_win)`, `EV(v_mgn, ret_mgn)`) on valid steps
        vm = gae_res.td_valid > 0.5
        if int(vm.sum()) > 1:
            rw_v = gae_res.ret_win[vm]
            vw_v = rollout_buf.v_win_cpu[:n_tot][vm]
            var_rw = float(np.var(rw_v))
            ev_win = float(1.0 - np.var(rw_v - vw_v) / var_rw) if var_rw > 1e-8 else 0.0
            rm_v = gae_res.ret_mgn[vm]
            vm_v = rollout_buf.v_mgn_cpu[:n_tot][vm]
            var_rm = float(np.var(rm_v))
            ev_mgn = float(1.0 - np.var(rm_v - vm_v) / var_rm) if var_rm > 1e-8 else 0.0
        else:
            ev_win = 0.0
            ev_mgn = 0.0
        t_gae_done = time.perf_counter()
        return {
            "n_decisions": n_tot,
            "n_options": rollout_buf.cur_opts,
            "avg_opts": float(rollout_buf.cur_opts) / float(max(1, n_tot)),
            "rollout_s": t_rollout_done - t0,
            "gae_s": t_gae_done - t_rollout_done,
            "n_done": int(rollout_buf.done_cpu[:n_tot].sum()),
            "n_trunc": int(rollout_buf.truncated_cpu[:n_tot].sum()),
            "delayed_patched": n_delayed_patched,
            "delayed_ignored": n_delayed_ignored,
            "ev_win": ev_win,
            "ev_mgn": ev_mgn,
            "aux_cov": float((gae_res.aux_valid > 0.0).mean()) if gae_res.aux_valid is not None else 0.0,
            "inc_aux_cov": float((gae_res.inc_aux_weights > 0.0).mean()) if gae_res.inc_aux_weights is not None else 0.0,
            "spon2_forced_steps": spon2_forced_steps,
            "spon2_free_picks": spon2_free_picks,
            "spon2_free_total": spon2_free_total,
            "uow_w1_free_worker_picks": uow_w1_free_worker_picks,
            "uow_w1_free_total": uow_w1_free_total,
        }

    def drain_audits(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in range(self.num_pools):
            out.extend(self.pools[p].drain_completed_audits())
        return out


_VAL_PREFIXES = (
    "value_trunk",
    "val_head",
    "mgn_head",
    "priv_",
    "obs_",
    "aux_scalars",
    "aux_binary",
    "aux_inc_world",
    "aux_inc_obs",
    "vp_skip",
    "vrank_",
    "curr_film_",
    "style_film_val",
)
_OBS_PREFIXES = ("obs_value_trunk", "obs_val_head", "obs_mgn_head")
_OBS_ONLY_PREFIXES = ("obs_value_trunk", "obs_val_head", "obs_mgn_head", "aux_inc_obs", "curr_film_obs", "style_film_obs")
_STYLE_TRAIN_PREFIXES = ("style_emb", "style_film_")


def _style_id_from_forbid_mask(slot_forbid_mask: torch.Tensor) -> torch.Tensor:
    """Map per-row `slot_forbid_mask` (`0x02` forbid=build -> `z=2` Sponsors II; else `z=1` Build/Free)."""
    return torch.where((slot_forbid_mask.to(torch.int64) & 0x02) != 0, 2, 1)


def parse_forbid_upgrade_arg(spec: str | None) -> tuple[str, ...] | None:
    """Parse `--forbid-upgrade-actions`: None => keep/default, '' => explicitly clear, 'build,...' => tuple."""
    if spec is None:
        return None
    toks = [t.strip().lower() for t in str(spec).split(",") if t.strip()]
    return tuple(toks)


def parse_free5_vec_arg(spec: str | None, default_val: float = 0.0) -> list[float]:
    """Parse a 5-element M4-Free5 probability vector (`''` => `[default]*5`, `'0.10'` => `[0.10]*5`, or 5-CSV)."""
    if spec is None or not str(spec).strip():
        return [float(default_val)] * 5
    toks = [t.strip() for t in str(spec).split(",") if t.strip()]
    if len(toks) == 1:
        v = float(toks[0])
        vals = [v] * 5
    elif len(toks) == 5:
        vals = [float(t) for t in toks]
    else:
        raise ValueError(f"Expected 1 or 5 floats for Free5 curriculum arg, got {spec!r}")
    for v in vals:
        if (not math.isfinite(v)) or v < 0.0:
            raise ValueError(f"Invalid Free5 curriculum probability {v!r} in {spec!r}")
    return vals


def compute_free5_curriculum_probs(
    total_dec: int,
    p_drop1_start: list[float],
    p_drop1_end: list[float],
    p_first_start: list[float],
    p_first_end: list[float],
    *,
    p_w2_start: float = 0.0,
    p_w2_end: float = 0.0,
    anneal_start_m: float = 0.0,
    anneal_end_m: float = 0.0,
) -> tuple[list[float], list[float], float]:
    """Compute smoothly annealed `(p_drop1[5], p_first_upg[5], p_w2_1w)` at `total_dec` decisions."""
    if float(anneal_end_m) <= float(anneal_start_m) + 1e-9:
        frac = 0.0
    else:
        s_dec = float(anneal_start_m) * 1e6
        e_dec = float(anneal_end_m) * 1e6
        if float(total_dec) <= s_dec:
            frac = 0.0
        elif float(total_dec) >= e_dec:
            frac = 1.0
        else:
            frac = (float(total_dec) - s_dec) / (e_dec - s_dec)
    d1 = [max(0.0, float(s) + frac * (float(e) - float(s))) for s, e in zip(p_drop1_start, p_drop1_end)]
    f1 = [max(0.0, float(s) + frac * (float(e) - float(s))) for s, e in zip(p_first_start, p_first_end)]
    w2 = max(0.0, float(p_w2_start) + frac * (float(p_w2_end) - float(p_w2_start)))
    tot = sum(d1) + sum(f1) + w2
    if tot > 1.0 + 1e-5:
        raise ValueError(f"Free5 curriculum sum(p_drop1)+sum(p_first)+p_w2={tot:.4f} > 1.0!")
    if tot > 1.0:
        d1 = [x / tot for x in d1]
        f1 = [x / tot for x in f1]
        w2 = w2 / tot
    return d1, f1, w2


def attach_track4_heads(
    src_model: FastArkNovaPPONet,
    device: torch.device,
    *,
    use_obs_value: bool = False,
    obs_trunk_full: bool = True,
    obs_val_dropout: float = 0.0,
    use_inc_aux: bool = False,
    style_cond_dim: int = 0,
    curr_cond_dim: int = 0,
    first_upg_mask_worker: bool | None = None,
    forbid_upgrade_actions: tuple[str, ...] | None = None,
    forbid_uow_upgrade_at_1w: bool | None = None,
    fixed_board_id: int | None = None,
) -> tuple[FastArkNovaPPONet, bool]:
    """Attach any missing Track #3/#4 fresh heads (`obs_*`, `aux_inc_*`, `style_*`, `curr_film_*`) cleanly onto
    `src_model` while preserving 100% of pretrained `M4 3B` encoder/policy/V_world weights, and configure masks.

    Returns `(model_on_device, freshly_attached_any_fresh_head)` so `ModelEMA(..., obs_warmup=freshly_attached)`
    warms ALL freshly attached `_FRESH_HEAD_EMA_PREFIXES` heads fast while protecting pretrained weights (P0-T4.2!).
    """
    need_obs = bool(use_obs_value and ((not src_model.use_obs_value) or src_model.obs_value_trunk is None))
    need_inc = bool(use_inc_aux and (not src_model.use_inc_aux))
    need_inc_obs = bool(
        (use_obs_value or src_model.use_obs_value)
        and (use_inc_aux or src_model.use_inc_aux)
        and src_model.aux_inc_obs is None
    )
    need_style = bool(int(style_cond_dim) > 0 and int(src_model.style_cond_dim) <= 0)
    eff_curr_dim = max(int(curr_cond_dim), int(getattr(src_model, "curr_cond_dim", 0)))
    need_curr = bool(int(curr_cond_dim) > 0 and int(getattr(src_model, "curr_cond_dim", 0)) <= 0)
    need_curr_obs = bool(
        eff_curr_dim > 0
        and (use_obs_value or src_model.use_obs_value)
        and getattr(src_model, "curr_film_obs", None) is None
    )

    if not (need_obs or need_inc or need_inc_obs or need_style or need_curr or need_curr_obs):
        model = src_model.to(device)
        model.fixed_board_id = fixed_board_id
        model.cfg["fixed_board_id"] = fixed_board_id
        if first_upg_mask_worker is not None:
            model.first_upg_mask_worker = bool(first_upg_mask_worker)
            if not model.first_upg_mask_worker:
                model.cfg["first_upg_mask_worker"] = False
            else:
                model.cfg.pop("first_upg_mask_worker", None)
        if forbid_upgrade_actions is not None or forbid_uow_upgrade_at_1w is not None:
            model.set_forbid_upgrade_actions(
                model.forbid_upgrade_actions if forbid_upgrade_actions is None else forbid_upgrade_actions,
                forbid_uow_upgrade_at_1w=(
                    model.forbid_uow_upgrade_at_1w if forbid_uow_upgrade_at_1w is None else bool(forbid_uow_upgrade_at_1w)
                ),
            )
        return model, False

    cfg = dict(src_model.cfg)
    if use_obs_value:
        cfg["use_obs_value"] = True
        cfg["obs_trunk_full"] = bool(obs_trunk_full)
        if float(obs_val_dropout) > 0.0:
            cfg["obs_val_dropout"] = float(obs_val_dropout)
    if use_inc_aux:
        cfg["use_inc_aux"] = True
    if int(style_cond_dim) > 0:
        cfg["style_cond_dim"] = int(style_cond_dim)
    if eff_curr_dim > 0:
        cfg["curr_cond_dim"] = eff_curr_dim
    if first_upg_mask_worker is not None:
        if not bool(first_upg_mask_worker):
            cfg["first_upg_mask_worker"] = False
        else:
            cfg.pop("first_upg_mask_worker", None)
    if forbid_upgrade_actions is not None:
        if forbid_upgrade_actions:
            cfg["forbid_upgrade_actions"] = list(forbid_upgrade_actions)
        else:
            cfg.pop("forbid_upgrade_actions", None)
    if forbid_uow_upgrade_at_1w is not None:
        if forbid_uow_upgrade_at_1w:
            cfg["forbid_uow_upgrade_at_1w"] = True
        else:
            cfg.pop("forbid_uow_upgrade_at_1w", None)
    cfg["fixed_board_id"] = fixed_board_id

    model = FastArkNovaPPONet(**cfg)
    incompat = model.load_state_dict(src_model.state_dict(), strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys attaching Track 4 heads: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(_FRESH_HEAD_EMA_PREFIXES), f"Non-fresh-head missing key when attaching Track 4 heads: {k}"
    return model.to(device), True


def attach_obs_value_heads(
    src_model: FastArkNovaPPONet,
    device: torch.device,
    *,
    obs_trunk_full: bool = True,
    obs_val_dropout: float = 0.0,
    fixed_board_id: int | None = None,
) -> tuple[FastArkNovaPPONet, bool]:
    """Backwards-compatible wrapper around `attach_track4_heads(..., use_obs_value=True)`."""
    return attach_track4_heads(
        src_model,
        device,
        use_obs_value=True,
        obs_trunk_full=obs_trunk_full,
        obs_val_dropout=obs_val_dropout,
        fixed_board_id=fixed_board_id,
    )


def build_ppo_optimizer(
    model: FastArkNovaPPONet,
    *,
    lr: float,
    val_lr_mult: float,
    weight_decay: float,
    fused_adam: bool,
    device: torch.device,
    train_obs_value: bool,
    train_inc_aux_world: bool = False,
    train_inc_aux_obs: bool = False,
    train_inc_aux_pol: bool = False,
    train_vrank: bool = False,
    train_curr_film: bool = False,
    train_style_film: bool = False,
    style_lr_mult: float = 1.0,
) -> tuple[torch.optim.Optimizer, bool]:
    """Build AdamW optimizer, strictly freezing & excluding inactive optional heads (`obs_*`,
    `aux_inc_*`, `vrank_*`, `curr_film_*`, `style_*`) so inactive heads incur ZERO gradient updates,
    ZERO weight-decay drift, and ZERO EMA drift!"""
    for pname, p in model.named_parameters():
        if pname.startswith(_OBS_PREFIXES):
            p.requires_grad_(bool(train_obs_value))
        elif pname.startswith("aux_inc_world"):
            p.requires_grad_(bool(train_inc_aux_world))
        elif pname.startswith("aux_inc_obs"):
            p.requires_grad_(bool(train_inc_aux_obs))
        elif pname.startswith("aux_inc_pol"):
            p.requires_grad_(bool(train_inc_aux_pol))
        elif pname.startswith("vrank_"):
            p.requires_grad_(bool(train_vrank))
        elif pname.startswith("curr_film_val"):
            p.requires_grad_(bool(train_curr_film))
        elif pname.startswith("curr_film_obs"):
            p.requires_grad_(bool(train_curr_film and train_obs_value))
        elif pname.startswith("style_router"):
            p.requires_grad_(False)  # Turn-0 router is never updated inside PPO (0 weight-decay drift!)
        elif pname.startswith("style_film_obs"):
            p.requires_grad_(bool(train_style_film and train_obs_value))
        elif pname.startswith(_STYLE_TRAIN_PREFIXES):
            p.requires_grad_(bool(train_style_film))
    use_val_mult = abs(float(val_lr_mult) - 1.0) >= 1e-9
    use_style_mult = bool(train_style_film) and abs(float(style_lr_mult) - 1.0) >= 1e-9
    if use_val_mult or use_style_mult:
        pol_params: list[torch.nn.Parameter] = []
        val_params: list[torch.nn.Parameter] = []
        style_params: list[torch.nn.Parameter] = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if use_style_mult and n.startswith(_STYLE_TRAIN_PREFIXES):
                style_params.append(p)
            elif use_val_mult and n.startswith(_VAL_PREFIXES):
                val_params.append(p)
            else:
                pol_params.append(p)
        opt_params: Any = []
        if pol_params:
            opt_params.append({"params": pol_params, "lr": lr, "lr_mult": 1.0})
        if val_params:
            opt_params.append({"params": val_params, "lr": lr * float(val_lr_mult), "lr_mult": float(val_lr_mult)})
        if style_params:
            opt_params.append({"params": style_params, "lr": lr * float(style_lr_mult), "lr_mult": float(style_lr_mult)})
    else:
        opt_params = [p for p in model.parameters() if p.requires_grad]
    is_rocm = bool(getattr(torch.version, "hip", None))
    use_fused_adam = bool(fused_adam) and (device.type == "cuda") and (not is_rocm)
    if fused_adam and is_rocm:
        print("[WARN] Ignoring --fused-adam on ROCm/HIP (banned per #11 §3.3).", flush=True)
    adam_kwargs: dict[str, Any] = {"lr": lr, "eps": 1e-5, "weight_decay": weight_decay}
    if use_fused_adam:
        adam_kwargs["fused"] = True
    return torch.optim.AdamW(opt_params, **adam_kwargs), use_fused_adam


def _weighted_inc_aux_loss(pred: torch.Tensor, tgt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Masked weighted Smooth-L1 loss over Canonical 12-Target Realized Income & Potential Aux."""
    err = F.smooth_l1_loss(pred.float(), tgt.float(), beta=0.5, reduction="none")
    return (err * w.float()).sum() / w.float().sum().clamp_min(1.0)


def compute_upg_rkl_loss(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    b: int,
    *,
    word_upg_id: int = WORD_UPGRADE_ID,
) -> torch.Tensor:
    """Conditional upgrade-only anti-extinction reverse-KL `E_B[RKL(U || pi_cond(.|U))]` (`#188/#191`).

    Conditioned strictly on unmasked upgrade options `u_opt = (ow[:,0] == WORD_UPGRADE) & (logp > -1e10)`
    for rows with `n_valid_upg >= 2`:
      - Because `logp_j = raw_logits_j - C_r` for all `j in U` on `Upgrade`/`UpgradeOrWorker` (`cat == 6`),
        `log_probabilities(lp_masked, own, b)` equals `log_softmax(raw_logits | U)` identically, guaranteeing
        exact `d/dz_worker === 0.0` & `d/dz_harbor === 0.0` (zero `W2@1w` / `plan7a` distortion!).
      - Strict `1/B` batch denominator matching `pol_loss` & `bcat_rkl` (`#216`), exact `0.0` on forced 1-opt
        & non-upgrade rows, and `torch.where(active_opt, -lp_u, 0.0)` bf16-safe guard (zero `-1e30` NaN!).
    """
    if word_upg_id < 0 or int(b) <= 0:
        return logp.new_zeros((), dtype=torch.float32)
    lp_f = logp.float()
    own = owner.long()
    u_opt = (option_words_0.long() == int(word_upg_id)) & torch.isfinite(lp_f.detach()) & (lp_f.detach() > -1e10)
    n_u = torch.zeros(int(b), device=lp_f.device, dtype=torch.float32).index_add(0, own, u_opt.float())
    active_row = n_u >= 2.0
    active_opt = u_opt & active_row.index_select(0, own)
    lp_masked = torch.where(active_opt, lp_f, torch.full_like(lp_f, -1e30))
    lp_u = log_probabilities(lp_masked, own, int(b))
    neg_lp_u = torch.where(active_opt, -lp_u, torch.zeros_like(lp_u))
    per_row = torch.zeros(int(b), device=lp_f.device, dtype=torch.float32).index_add(0, own, neg_lp_u) / n_u.clamp_min(1.0)
    return (per_row * active_row.float()).mean()


def load_mmd_magnet_net(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    fixed_board_id: int | None = None,
) -> FastArkNovaPPONet:
    """Load strictly frozen, unmasked EMA reference policy for Tier-1 T1-5 Decaying MMD `k3` KL magnet."""
    net, _ = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=True)
    net.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
    if hasattr(net, "set_style_id"):
        net.set_style_id(0)
    if hasattr(net, "apply_vrank"):
        net.apply_vrank = False
    net.fixed_board_id = fixed_board_id
    net.cfg["fixed_board_id"] = fixed_board_id
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def ppo_update(
    model: FastArkNovaPPONet,
    optimizer: torch.optim.Optimizer,
    rollout_buf: GpuRolloutBuffer,
    rng: np.random.Generator,
    *,
    epochs: int,
    minibatch_size: int,
    surrogate: str,
    clip_eps: float,
    dual_clip: float,
    target_kl: float,
    ent_coef: float,
    build_ent_scale: float,
    upgrade_ent_mult: float,
    val_coef: float,
    mgn_coef: float,
    obs_val_coef: float,
    aux_coef: float,
    max_grad_norm: float,
    use_bf16: bool,
    value_epochs: int = 0,
    kl_check_every: int = 8,
    bcat_rkl_coef: float = 0.0,
    upg_rkl_coef: float = 0.0,
    logit_z_coef: float = 0.0,
    intra_logit_z_weight: float = 0.0,
    obs_distill_weight: float = 0.50,
    forced_pol_zero_steps: list[int] | None = None,
    inc_aux_world_coef: float = 0.0,
    inc_aux_obs_coef: float = 0.0,
    inc_aux_pol_coef: float = 0.0,
    detach_inc_aux_pol: bool = True,
    # Tier-1 SOTA Opt-In Plugins (T1-5 & T1-6, ALL strictly default OFF = bit-exact #86 parity!)
    clip_eps_high: float = 0.0,
    mmd_magnet_net: FastArkNovaPPONet | None = None,
    mmd_coef: float = 0.0,
    kl_cov_coef: float = 0.0,
    kl_cov_frac: float = 0.02,
    kl_cov_strategic_only: bool = True,
    parseval_coef: float = 0.0,
    style_from_forbid_build: bool = False,
) -> dict[str, float]:
    """Run `epochs` PPO/SPO updates directly from GPU VRAM rollout buffer (zero H2D!).

    When `value_epochs > 0` (e.g., `value_epochs=1` with `epochs=2`), epochs `ep >= value_epochs`
    run **Policy-Only Pass 2** (`compute_value=False`), skipping value/priv/obs/aux forward &
    backward and AdamW steps on `_VAL_PREFIXES` (`p.grad is None`).
    """
    model.train()
    n_tot = rollout_buf.cur_steps
    is_cuda = rollout_buf.device.type == "cuda"
    t0 = time.perf_counter()

    # Global advantage normalization over valid (non-truncated) transitions with zero-signal guard (#68)!
    # Before the first games finish (`u=1..15`), `ret_win == 0` everywhere -> skip policy+entropy updates
    # so pure `-ent_coef * H(pi)` NEVER corrupts the initial policy into max-entropy `Cards`-spam stalling!
    td_m = rollout_buf.td_valid[:n_tot]
    valid_cnt = float(td_m.sum().item())
    has_pol_signal = False
    if valid_cnt > 1.5:
        adv_raw = rollout_buf.adv[:n_tot]
        mean_a = (adv_raw * td_m).sum() / valid_cnt
        var_a = (((adv_raw - mean_a) ** 2) * td_m).sum() / valid_cnt
        std_a = torch.sqrt(var_a + 1e-8)
        ret_raw = rollout_buf.ret_win[:n_tot]
        mean_r = (ret_raw * td_m).sum() / valid_cnt
        std_r = torch.sqrt((((ret_raw - mean_r) ** 2) * td_m).sum() / valid_cnt + 1e-12)
        if float(std_r.item()) >= 0.02 and float(std_a.item()) >= 1e-3:
            has_pol_signal = True
            rollout_buf.adv[:n_tot] = torch.where(td_m > 0.5, (adv_raw - mean_a) / std_a, torch.zeros_like(adv_raw))
            if forced_pol_zero_steps:
                rollout_buf.adv[torch.tensor(forced_pol_zero_steps, dtype=torch.long, device=rollout_buf.device)] = 0.0
        else:
            rollout_buf.adv[:n_tot].zero_()

    # Accumulate diagnostics on GPU to eliminate per-minibatch `.item()` CPU-GPU pipeline stalls!
    dev = rollout_buf.device
    stat_acc = torch.zeros(20, dtype=torch.float32, device=dev)
    grad_steps = 0
    val_grad_steps = 0
    obs_grad_steps = 0
    inc_w_steps = 0
    inc_o_steps = 0
    inc_p_steps = 0
    mmd_steps = 0
    kl_cov_steps = 0
    parseval_steps = 0
    upg_rkl_steps = 0
    kl_stopped = False

    # Decouple gradient clipping for policy+shared encoder vs V_world/aux vs strictly detached `obs_*`!
    # Prevents 51-bin HL-Gauss CE grads (#63) OR freshly initialized `obs_*`/`aux_inc_obs` grads from shrinking policy LR!
    pol_enc_params = []
    val_only_params = []
    obs_only_params = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(_OBS_ONLY_PREFIXES):
            obs_only_params.append(p)
        elif pname.startswith(_VAL_PREFIXES):
            val_only_params.append(p)
        else:
            pol_enc_params.append(p)
    all_main_params = pol_enc_params + val_only_params
    # Pure scalar MSE (`gn_pol~0.17, gn_val~0.08 -> combined~0.19 << 1.0`) uses a single fused
    # `clip_grad_norm_` sweep (bit-exact whenever combined norm <= max_grad_norm, halves ROCm
    # multi-tensor sweeps per #178!). Keep split clipping for HL-Gauss CE where critic norms are 10-20x larger (#63).
    use_split_clip = model.value_head != "mse"

    n_mb = max(1, int(round(float(n_tot) / float(max(1, minibatch_size)))))
    kl_stride = max(1, int(kl_check_every))
    for ep in range(epochs):
        do_val = (value_epochs <= 0) or (ep < value_epochs)
        if (not has_pol_signal) and (not do_val):
            break
        perm = rng.permutation(n_tot)
        # Use `np.array_split` so ZERO tail learner decisions are silently dropped when `n_tot % mb != 0` (#38 P1 #5)!
        chunks = np.array_split(perm, n_mb)
        prepared_mbs = rollout_buf.prepare_epoch_minibatches(chunks)
        ep_kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
        ep_kl_cnt = 0
        win_kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
        win_kl_cnt = 0
        for b0, b1, m0, m1, mb_pk in prepared_mbs:
            batch, targets, mb_pk = rollout_buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)

            has_inc_tgts = ("inc_aux_targets" in targets) and ("inc_aux_weights" in targets)
            do_obs = bool(
                ep == 0
                and do_val
                and obs_val_coef > 0.0
                and model.use_obs_value
                and model.obs_value_trunk is not None
            )
            do_inc_o = bool(
                ep == 0
                and do_val
                and has_inc_tgts
                and inc_aux_obs_coef > 0.0
                and model.use_inc_aux
                and model.use_obs_value
                and model.obs_value_trunk is not None
                and model.aux_inc_obs is not None
            )
            do_inc_w = bool(
                do_val
                and has_inc_tgts
                and inc_aux_world_coef > 0.0
                and model.use_inc_aux
                and model.aux_inc_world is not None
            )
            do_inc_p = bool(
                do_val
                and has_inc_tgts
                and inc_aux_pol_coef > 0.0
                and model.use_inc_aux
                and model.aux_inc_pol is not None
                and (has_pol_signal or detach_inc_aux_pol)
            )
            mb_sid = (
                _style_id_from_forbid_mask(batch["slot_forbid_mask"])
                if (style_from_forbid_build and "slot_forbid_mask" in batch)
                else None
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                out = model.forward_train(
                    batch,
                    pack_len=mb_pk,
                    build_entropy_intra_scale=build_ent_scale,
                    decouple_build_cat=True,
                    intra_logit_z_weight=intra_logit_z_weight,
                    compute_obs_value=(do_obs or do_inc_o),
                    compute_value=do_val,
                    compute_inc_aux_pol=do_inc_p,
                    detach_inc_aux_pol=detach_inc_aux_pol,
                    style_id=mb_sid,
                )

            new_chosen_logp = out["logp"].index_select(0, targets["chosen_in_mb"])
            mb_adv = targets["adv"]
            pol_loss, mb_kl, mb_clip = compute_policy_surrogate(
                new_chosen_logp,
                targets["old_logp"],
                mb_adv,
                surrogate=surrogate,
                clip_eps=clip_eps,
                clip_eps_high=clip_eps_high,
                dual_clip=dual_clip,
            )

            ent_vec = out["entropy"]
            if upgrade_ent_mult > 1.0 and CTX_UPGRADE_IDS:
                ctx0 = batch["context"][:, 0].long()
                is_upg = ctx0 == CTX_UPGRADE_IDS[0]
                for uid in CTX_UPGRADE_IDS[1:]:
                    is_upg = is_upg | (ctx0 == uid)
                ent_w = torch.where(is_upg, float(upgrade_ent_mult), 1.0)
                ent_term = (ent_vec * ent_w).mean()
            else:
                ent_term = ent_vec.mean()

            inc_w_l = inc_o_l = inc_p_l = upg_rkl_l = None
            if do_val:
                td_v = targets["td_valid"]
                if model.value_head == "mse":
                    td_denom = td_v.sum().clamp_min(1.0)
                    v_loss = 0.5 * ((out["val_pred"] - targets["ret_win"]).pow(2) * td_v).sum() / td_denom
                    # #121 Guard #1: scale ret_mgn by /20.0 so V_mgn MSE is O(1) like V_win!
                    m_loss = 0.5 * ((out["mgn_pred_s"] - targets["ret_mgn"] * 0.05).pow(2) * td_v).sum() / td_denom
                else:
                    v_loss = hl_gauss_ce_loss(
                        out["val_logits"],
                        targets["ret_win"],
                        vmin=model.val_min,
                        vmax=model.val_max,
                        sigma_ratio=model.val_sigma_ratio,
                        edges=model.val_edges,
                        mask=td_v,
                    )
                    m_loss = hl_gauss_ce_loss(
                        out["mgn_logits"],
                        targets["ret_mgn"],
                        vmin=model.margin_min,
                        vmax=model.margin_max,
                        sigma_ratio=model.margin_sigma_ratio,
                        edges=model.mgn_edges,
                        mask=td_v,
                    )

                if has_pol_signal:
                    total_loss = pol_loss - ent_coef * ent_term + val_coef * v_loss + mgn_coef * m_loss
                    if bcat_rkl_coef > 0.0 and "build_cat_rkl" in out:
                        # Strict 1/B batch denominator matching `ent_term` & `pol_loss` (#216)!
                        total_loss = total_loss + float(bcat_rkl_coef) * out["build_cat_rkl"].mean()
                    if upg_rkl_coef > 0.0:
                        upg_rkl_l = compute_upg_rkl_loss(
                            out["logp"], batch["option_words"][:, 0], out["owner"], int(batch["scalars"].shape[0])
                        )
                        total_loss = total_loss + float(upg_rkl_coef) * upg_rkl_l
                    if logit_z_coef > 0.0 and "logit_z_loss" in out:
                        # Strict 1/B batch denominator matching `ent_term` & `pol_loss` (#230/#231)!
                        total_loss = total_loss + float(logit_z_coef) * out["logit_z_loss"].mean()
                else:
                    total_loss = val_coef * v_loss + mgn_coef * m_loss

                ov_l = om_l = None
                if do_obs and "obs_val_logits" in out and "obs_mgn_logits" in out:
                    w_d = float(max(0.0, min(1.0, obs_distill_weight)))
                    td_denom = td_v.sum().clamp_min(1.0)
                    if model.value_head == "mse":
                        if w_d > 0.0:
                            obs_tgt_w = (1.0 - w_d) * targets["ret_win"] + w_d * out["val_pred"].detach()
                            obs_tgt_m = (1.0 - w_d) * (targets["ret_mgn"] * 0.05) + w_d * out["mgn_pred_s"].detach()
                        else:
                            obs_tgt_w = targets["ret_win"]
                            obs_tgt_m = targets["ret_mgn"] * 0.05
                        ov_l = 0.5 * ((out["obs_val_pred"] - obs_tgt_w).pow(2) * td_v).sum() / td_denom
                        om_l = 0.5 * ((out["obs_mgn_pred_s"] - obs_tgt_m).pow(2) * td_v).sum() / td_denom
                    else:
                        if w_d > 0.0:
                            mc_pw = hl_gauss_targets(
                                targets["ret_win"],
                                num_bins=model.val_bins,
                                vmin=model.val_min,
                                vmax=model.val_max,
                                sigma_ratio=model.val_sigma_ratio,
                                edges=model.val_edges,
                            )
                            tch_pw = F.softmax(out["val_logits"].detach().float(), dim=-1)
                            tgt_pw = (1.0 - w_d) * mc_pw + w_d * tch_pw
                            ov_l = (
                                (-(tgt_pw * F.log_softmax(out["obs_val_logits"].float(), dim=-1)).sum(dim=-1)) * td_v
                            ).sum() / td_denom
                            mc_pm = hl_gauss_targets(
                                targets["ret_mgn"],
                                num_bins=model.margin_bins,
                                vmin=model.margin_min,
                                vmax=model.margin_max,
                                sigma_ratio=model.margin_sigma_ratio,
                                edges=model.mgn_edges,
                            )
                            tch_pm = F.softmax(out["mgn_logits"].detach().float(), dim=-1)
                            tgt_pm = (1.0 - w_d) * mc_pm + w_d * tch_pm
                            om_l = (
                                (-(tgt_pm * F.log_softmax(out["obs_mgn_logits"].float(), dim=-1)).sum(dim=-1)) * td_v
                            ).sum() / td_denom
                        else:
                            ov_l = hl_gauss_ce_loss(
                                out["obs_val_logits"],
                                targets["ret_win"],
                                vmin=model.val_min,
                                vmax=model.val_max,
                                sigma_ratio=model.val_sigma_ratio,
                                edges=model.val_edges,
                                mask=td_v,
                            )
                            om_l = hl_gauss_ce_loss(
                                out["obs_mgn_logits"],
                                targets["ret_mgn"],
                                vmin=model.margin_min,
                                vmax=model.margin_max,
                                sigma_ratio=model.margin_sigma_ratio,
                                edges=model.mgn_edges,
                                mask=td_v,
                            )
                    total_loss = total_loss + obs_val_coef * (ov_l + 0.5 * om_l)

                if aux_coef > 0.0 and "aux_scalars" in out and "aux_valid" in targets:
                    am = targets["aux_valid"]
                    am_sum = am.sum().clamp_min(1.0)
                    sc_err = F.smooth_l1_loss(out["aux_scalars"], targets["aux_scalars"], reduction="none").mean(dim=1)
                    bin_err = F.binary_cross_entropy_with_logits(
                        out["aux_binary"], targets["aux_binary"], reduction="none"
                    ).mean(dim=1)
                    aux_loss = ((sc_err + bin_err) * am).sum() / am_sum
                    total_loss = total_loss + aux_coef * aux_loss

                if do_inc_w and "aux_inc_world" in out:
                    inc_w_l = _weighted_inc_aux_loss(
                        out["aux_inc_world"], targets["inc_aux_targets"], targets["inc_aux_weights"]
                    )
                    total_loss = total_loss + float(inc_aux_world_coef) * inc_w_l
                if do_inc_o and "aux_inc_obs" in out:
                    inc_o_l = _weighted_inc_aux_loss(
                        out["aux_inc_obs"], targets["inc_aux_targets"], targets["inc_aux_weights"]
                    )
                    total_loss = total_loss + float(inc_aux_obs_coef) * inc_o_l
                if do_inc_p and "aux_inc_pol" in out:
                    inc_p_l = _weighted_inc_aux_loss(
                        out["aux_inc_pol"], targets["inc_aux_targets"], targets["inc_aux_weights"]
                    )
                    total_loss = total_loss + float(inc_aux_pol_coef) * inc_p_l
            else:
                total_loss = pol_loss - ent_coef * ent_term
                if bcat_rkl_coef > 0.0 and "build_cat_rkl" in out:
                    total_loss = total_loss + float(bcat_rkl_coef) * out["build_cat_rkl"].mean()
                if upg_rkl_coef > 0.0:
                    upg_rkl_l = compute_upg_rkl_loss(
                        out["logp"], batch["option_words"][:, 0], out["owner"], int(batch["scalars"].shape[0])
                    )
                    total_loss = total_loss + float(upg_rkl_coef) * upg_rkl_l
                if logit_z_coef > 0.0 and "logit_z_loss" in out:
                    total_loss = total_loss + float(logit_z_coef) * out["logit_z_loss"].mean()

            # Tier-1 SOTA Opt-In Regularizers (T1-5 & T1-6, strictly zero-cost no-op when coef == 0.0!)
            mmd_l = kl_cov_l = pars_l = None
            if has_pol_signal and mmd_magnet_net is not None and float(mmd_coef) > 0.0:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    mag_all_lp, _, _ = mmd_magnet_net.forward_act(batch, pack_len=mb_pk, need_value=False)
                    mag_chosen_lp = mag_all_lp.index_select(0, targets["chosen_in_mb"])
                mmd_l = compute_mmd_k3_kl(new_chosen_logp, mag_chosen_lp)
                total_loss = total_loss + float(mmd_coef) * mmd_l
            if has_pol_signal and float(kl_cov_coef) > 0.0:
                kl_cov_l, _ = compute_kl_cov_loss(
                    new_chosen_logp,
                    targets["old_logp"],
                    mb_adv,
                    batch["context"][:, 0],
                    kl_cov_frac=kl_cov_frac,
                    strategic_only=kl_cov_strategic_only,
                )
                total_loss = total_loss + float(kl_cov_coef) * kl_cov_l
            if float(parseval_coef) > 0.0:
                p_trunks = ("policy_trunk", "value_trunk") if do_val else ("policy_trunk",)
                pars_l = compute_parseval_penalty(model, trunk_names=p_trunks)
                total_loss = total_loss + float(parseval_coef) * pars_l

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if use_split_clip:
                gn_pol = torch.nn.utils.clip_grad_norm_(pol_enc_params, max_grad_norm)
                if do_val and val_only_params:
                    gn_val = torch.nn.utils.clip_grad_norm_(val_only_params, max_grad_norm)
                else:
                    gn_val = None
            elif do_val:
                gn_pol = torch.nn.utils.clip_grad_norm_(all_main_params, max_grad_norm)
                gn_val = None
            else:
                gn_pol = torch.nn.utils.clip_grad_norm_(pol_enc_params, max_grad_norm)
                gn_val = None
            if (do_obs or do_inc_o) and obs_only_params:
                torch.nn.utils.clip_grad_norm_(obs_only_params, max_grad_norm)
            optimizer.step()

            grad_steps += 1
            ep_kl_cnt += 1
            win_kl_cnt += 1
            with torch.no_grad():
                ep_kl_acc.add_(mb_kl)
                win_kl_acc.add_(mb_kl)
                stat_acc[0].add_(pol_loss.detach())
                if do_val:
                    val_grad_steps += 1
                    stat_acc[1].add_(v_loss.detach())
                    stat_acc[2].add_(m_loss.detach())
                    if gn_val is not None:
                        stat_acc[9].add_(gn_val.detach().float())
                    if ov_l is not None and om_l is not None:
                        obs_grad_steps += 1
                        stat_acc[11].add_(ov_l.detach())
                        stat_acc[12].add_(om_l.detach())
                    if inc_w_l is not None:
                        inc_w_steps += 1
                        stat_acc[13].add_(inc_w_l.detach())
                    if inc_o_l is not None:
                        inc_o_steps += 1
                        stat_acc[14].add_(inc_o_l.detach())
                    if inc_p_l is not None:
                        inc_p_steps += 1
                        stat_acc[15].add_(inc_p_l.detach())
                stat_acc[3].add_(out["ent_flat_mean"])
                stat_acc[4].add_(out["build_cat_ent_mean"])
                stat_acc[5].add_(out["build_intra_ent_mean"])
                stat_acc[6].add_(mb_kl)
                stat_acc[7].add_(mb_clip)
                stat_acc[8].add_(gn_pol.detach().float())
                if "logit_z_mean" in out:
                    stat_acc[10].add_(out["logit_z_mean"])
                if mmd_l is not None:
                    mmd_steps += 1
                    stat_acc[16].add_(mmd_l.detach())
                if kl_cov_l is not None:
                    kl_cov_steps += 1
                    stat_acc[17].add_(kl_cov_l.detach())
                if pars_l is not None:
                    parseval_steps += 1
                    stat_acc[18].add_(pars_l.detach())
                if upg_rkl_l is not None:
                    upg_rkl_steps += 1
                    stat_acc[19].add_(upg_rkl_l.detach())

            # Strided windowed KL check on ep > 0 (#132 fix: avoids 60 hard `.item()` GPU stalls/epoch!)
            if target_kl > 0.0 and ep > 0 and win_kl_cnt >= kl_stride:
                if (float(win_kl_acc.item()) / float(win_kl_cnt)) > 1.5 * target_kl:
                    kl_stopped = True
                    break
                win_kl_acc.zero_()
                win_kl_cnt = 0

        if kl_stopped:
            break
        if target_kl > 0.0 and ep_kl_cnt > 0 and (ep + 1 < epochs) and (float(ep_kl_acc.item()) / ep_kl_cnt) > target_kl:
            kl_stopped = True
            break

    # Single batched D2H transfer at end of PPO update (honest separate denominators for policy vs value, #132 Guard #2!)
    st_raw = stat_acc.cpu().numpy()
    pol_den = float(max(1, grad_steps))
    val_den = float(max(1, val_grad_steps))
    obs_den = float(max(1, obs_grad_steps))
    dt = time.perf_counter() - t0
    return {
        "train_s": dt,
        "grad_steps": float(grad_steps),
        "val_grad_steps": float(val_grad_steps),
        "obs_grad_steps": float(obs_grad_steps),
        "loss_pol": float(st_raw[0] / pol_den),
        "loss_val": float(st_raw[1] / val_den),
        "loss_mgn": float(st_raw[2] / val_den),
        "loss_obs_val": float(st_raw[11] / obs_den) if obs_grad_steps > 0 else 0.0,
        "loss_obs_mgn": float(st_raw[12] / obs_den) if obs_grad_steps > 0 else 0.0,
        "loss_inc_world": float(st_raw[13] / float(max(1, inc_w_steps))) if inc_w_steps > 0 else 0.0,
        "loss_inc_obs": float(st_raw[14] / float(max(1, inc_o_steps))) if inc_o_steps > 0 else 0.0,
        "loss_inc_pol": float(st_raw[15] / float(max(1, inc_p_steps))) if inc_p_steps > 0 else 0.0,
        "loss_mmd_k3": float(st_raw[16] / float(max(1, mmd_steps))) if mmd_steps > 0 else 0.0,
        "loss_kl_cov": float(st_raw[17] / float(max(1, kl_cov_steps))) if kl_cov_steps > 0 else 0.0,
        "loss_parseval": float(st_raw[18] / float(max(1, parseval_steps))) if parseval_steps > 0 else 0.0,
        "loss_upg_rkl": float(st_raw[19] / float(max(1, upg_rkl_steps))) if upg_rkl_steps > 0 else 0.0,
        "entropy": float(st_raw[3] / pol_den),
        "bcat_ent": float(st_raw[4] / pol_den),
        "bintra_ent": float(st_raw[5] / pol_den),
        "approx_kl": float(st_raw[6] / pol_den),
        "clip_frac": float(st_raw[7] / pol_den),
        "grad_norm": float(st_raw[8] / pol_den),
        "grad_norm_val": float(st_raw[9] / val_den),
        "logit_z": float(st_raw[10] / pol_den),
        "kl_stopped": float(1.0 if kl_stopped else 0.0),
    }


class OppMapPFSPTracker:
    """Unified Target-WR (w*=0.45) soft PFSP over asymmetric opponent maps (50% uniform floor + 50% Laplace)."""

    def __init__(
        self,
        opp_maps: list[str],
        *,
        init_weights: list[float] | None = None,
        target_wr: float = 0.40,
        temp: float = 0.18,
        uniform_floor: float = 0.40,
        ema_alpha: float = 0.05,
    ):
        self.opp_maps = list(opp_maps)
        self.target_wr = float(target_wr)
        self.temp = float(temp)
        self.uniform_floor = float(uniform_floor)
        self.ema_alpha = float(ema_alpha)
        if init_weights and len(init_weights) == len(self.opp_maps) and sum(init_weights) > 0:
            s0 = float(sum(init_weights))
            self.prior_weights = [float(w) / s0 for w in init_weights]
        else:
            self.prior_weights = [1.0 / max(1, len(self.opp_maps))] * len(self.opp_maps)
        self.wr_ema: dict[str, float] = {m: self.target_wr for m in self.opp_maps}
        self.games_seen: dict[str, int] = {m: 0 for m in self.opp_maps}

    def update(self, audits: list[dict[str, Any]]) -> None:
        for g in audits:
            if g.get("is_selfplay", True) or g.get("truncated", False):
                continue
            om = str(g.get("opp_map_name", ""))
            if om not in self.wr_ema:
                continue
            ls = int(g.get("learner_seat", 0))
            ws = g.get("winners", [])
            y = 0.5 if len(ws) > 1 else (1.0 if ls in ws else 0.0)
            self.games_seen[om] += 1
            a = max(self.ema_alpha, 1.0 / float(self.games_seen[om] + 10))
            self.wr_ema[om] = (1.0 - a) * self.wr_ema[om] + a * y

    def weights(self) -> list[float]:
        n = len(self.opp_maps)
        if n <= 1:
            return [1.0] * n
        # Smoothly blend calibrated prior_weights (when games_seen is small) into live target_wr PFSP,
        # while always preserving a guaranteed floor across all opp_maps!
        tot_g = sum(self.games_seen.values())
        live_alpha = min(1.0, float(tot_g) / float(max(1, 40 * n)))
        raw = [float(np.exp(-abs(self.wr_ema[m] - self.target_wr) / self.temp)) for m in self.opp_maps]
        s_raw = sum(raw) or 1.0
        u = 1.0 / float(n)
        live_w = [self.uniform_floor * u + (1.0 - self.uniform_floor) * (r / s_raw) for r in raw]
        return [(1.0 - live_alpha) * pw + live_alpha * lw for pw, lw in zip(self.prior_weights, live_w)]

    def summary_str(self) -> str:
        ws = self.weights()
        hi_i = int(np.argmax(ws))
        lo_i = int(np.argmin(ws))
        return (
            f"om_hi={self.opp_maps[hi_i]}({100*self.wr_ema[self.opp_maps[hi_i]]:.0f}%w={100*ws[hi_i]:.0f}%) "
            f"om_lo={self.opp_maps[lo_i]}({100*self.wr_ema[self.opp_maps[lo_i]]:.0f}%w={100*ws[lo_i]:.0f}%)"
        )


class ExternalOpponentManager:
    """Manages either a fixed weighted frozen opponent pool OR an auto-promoting single-boss ladder.

    - In ladder climb stages (`ladder_idx < n - 1`): BOTH Pool 0 and Pool 1 face the SAME single boss
      (zero mid-game swap, zero batch win-rate whipsaw!).
    - On the final ladder boss (`ladder_idx == n - 1`):
        * If `final_weights` is given (e.g. `5,5,60` for `[1B,2B,3B]`): Pool 0 (50% global) locks
          permanently to the final boss, and Pool 1's 20% global VsOpp slots rotate using exact
          residual weights so global mixture equals `final_weights` with zero shock on the core 50%!
        * Otherwise both pools lock permanently to the final boss.
    - In `--fixed-opp-ckpts` mode: Pool 0 locks to the highest-weight opponent when `pool_frac >= 0.5`
      and its share >= 0.5 of total weight; Pool 1 rotates residual weights cleanly.
    """

    def __init__(
        self,
        ckpt_paths: list[str],
        *,
        is_ladder: bool,
        weights: list[float] | None = None,
        final_weights: list[float] | None = None,
        seed: int = 20269500,
        start_idx: int = 0,
    ):
        assert len(ckpt_paths) >= 1
        self.paths = [str(p) for p in ckpt_paths]
        self.labels = [Path(p).stem for p in self.paths]
        self.is_ladder = bool(is_ladder)
        self.ladder_idx = int(max(0, min(len(self.paths) - 1, start_idx)))
        self.rng = np.random.default_rng(seed)
        self.states: list[dict[str, torch.Tensor]] = []
        self.forbid_lists: list[tuple[str, ...]] = []
        self.forbid_uow_flags: list[bool] = []
        for p in self.paths:
            net_cpu, _ = load_ppo_checkpoint(p, torch.device("cpu"), use_ema=True)
            sd = {k: v.detach().cpu().clone() for k, v in net_cpu.state_dict().items()}
            self.states.append(sd)
            self.forbid_lists.append(tuple(getattr(net_cpu, "forbid_upgrade_actions", ())))
            self.forbid_uow_flags.append(bool(getattr(net_cpu, "forbid_uow_upgrade_at_1w", False)))
            del net_cpu
        if weights is not None and len(weights) > 0:
            assert len(weights) == len(self.paths), "weights length must match ckpts length"
            self.weights = [float(w) for w in weights]
        else:
            self.weights = [1.0] * len(self.paths)
        if final_weights is not None and len(final_weights) > 0:
            assert len(final_weights) == len(self.paths), "final_weights length must match ckpts length"
            self.final_weights = [float(w) for w in final_weights]
        else:
            self.final_weights = None
        self.active_pool0_idx: int = -1
        self.active_pool1_idx: int = -1

    @property
    def current_label(self) -> str:
        if self.is_ladder:
            return f"L{self.ladder_idx + 1}/{len(self.paths)}:{self.labels[self.ladder_idx]}"
        return f"fixed({self.labels[max(0, self.active_pool0_idx)]}/{self.labels[max(0, self.active_pool1_idx)]})"

    @property
    def can_promote(self) -> bool:
        return self.is_ladder and (self.ladder_idx + 1 < len(self.paths))

    @property
    def can_demote(self) -> bool:
        return self.is_ladder and (self.ladder_idx > 0)

    def _load_idx(self, net: FastArkNovaPPONet, idx: int, device: torch.device) -> None:
        # Strip optional fresh-head keys (`obs_*`, `aux_inc_*`, `vrank_*`, `style_*`, `curr_film_*`) so opp ckpts
        # (e.g. unmasked `M4 3B`, `E_S_A2`, or `P1_300M`) load cleanly into learner deepcopy without shape mismatch!
        sd = {k: v for k, v in self.states[idx].items() if not k.startswith(_FRESH_HEAD_EMA_PREFIXES)}
        incompat = net.load_state_dict(sd, strict=False)
        for k in incompat.missing_keys:
            if not k.startswith(_FRESH_HEAD_EMA_PREFIXES):
                raise RuntimeError(f"ExternalOpponentManager missing core key: {k}")
        for k in incompat.unexpected_keys:
            if not k.startswith(_FRESH_HEAD_EMA_PREFIXES):
                raise RuntimeError(f"ExternalOpponentManager unexpected core key: {k}")
        # P0 Unmasked Boss Isolation: reset `opp_net` mask strictly to the opponent checkpoint's OWN mask!
        net.set_forbid_upgrade_actions(
            self.forbid_lists[idx],
            forbid_uow_upgrade_at_1w=self.forbid_uow_flags[idx],
        )
        if hasattr(net, "set_style_id"):
            net.set_style_id(0)
        net.to(device).eval()

    def _compute_dual_plan(self, pool_fracs: list[float]) -> tuple[int, list[float] | None]:
        """Return `(pool0_idx, pool1_probs_or_None)`. `None` means Pool 1 locks to `pool0_idx`."""
        if self.is_ladder:
            if self.ladder_idx + 1 < len(self.paths) or self.final_weights is None:
                return self.ladder_idx, None
            w = self.final_weights
            primary = self.ladder_idx
        else:
            w = self.weights
            primary = int(np.argmax(w))

        w_sum = float(sum(w))
        if w_sum <= 0.0:
            return primary, None
        probs = [x / w_sum for x in w]
        if len(pool_fracs) < 2 or pool_fracs[0] <= 0.0 or pool_fracs[1] <= 0.0:
            return primary, probs
        tot_f = float(pool_fracs[0] + pool_fracs[1])
        p0_share = float(pool_fracs[0]) / tot_f
        p1_share = float(pool_fracs[1]) / tot_f
        if probs[primary] >= p0_share - 1e-6 and p1_share > 1e-6:
            # Pool 0 locks 100% to primary boss; Pool 1 samples exact residual probabilities!
            rem = [max(0.0, probs[i] - (p0_share if i == primary else 0.0)) for i in range(len(probs))]
            rem_s = float(sum(rem))
            if rem_s > 1e-9:
                return primary, [x / rem_s for x in rem]
            return primary, None
        return -1, probs  # fallback: rotate both pools from `probs`

    def apply_initial(
        self, opp_nets: list[FastArkNovaPPONet | None], pool_fracs: list[float], device: torch.device
    ) -> None:
        p0_idx, p1_probs = self._compute_dual_plan(pool_fracs)
        if p0_idx >= 0:
            idx0 = p0_idx
        else:
            assert p1_probs is not None
            idx0 = int(self.rng.choice(len(self.paths), p=p1_probs))
        if opp_nets[0] is not None:
            self._load_idx(opp_nets[0], idx0, device)
            self.active_pool0_idx = idx0
        if len(opp_nets) > 1 and opp_nets[1] is not None:
            if p1_probs is None:
                idx1 = idx0
            else:
                idx1 = int(self.rng.choice(len(self.paths), p=p1_probs))
            self._load_idx(opp_nets[1], idx1, device)
            self.active_pool1_idx = idx1

    def maybe_rotate(
        self, opp_nets: list[FastArkNovaPPONet | None], pool_fracs: list[float], device: torch.device
    ) -> bool:
        p0_idx, p1_probs = self._compute_dual_plan(pool_fracs)
        if p1_probs is None:
            return False  # Strictly locked single-boss stage: ZERO rotation!
        changed = False
        if p0_idx < 0 and opp_nets[0] is not None:
            idx0 = int(self.rng.choice(len(self.paths), p=p1_probs))
            if idx0 != self.active_pool0_idx:
                self._load_idx(opp_nets[0], idx0, device)
                self.active_pool0_idx = idx0
                changed = True
        if len(opp_nets) > 1 and opp_nets[1] is not None:
            idx1 = int(self.rng.choice(len(self.paths), p=p1_probs))
            if idx1 != self.active_pool1_idx:
                self._load_idx(opp_nets[1], idx1, device)
                self.active_pool1_idx = idx1
                changed = True
        return changed

    def promote(
        self, opp_nets: list[FastArkNovaPPONet | None], pool_fracs: list[float], device: torch.device
    ) -> bool:
        if not self.can_promote:
            return False
        self.ladder_idx += 1
        self.apply_initial(opp_nets, pool_fracs, device)
        return True

    def demote(
        self, opp_nets: list[FastArkNovaPPONet | None], pool_fracs: list[float], device: torch.device
    ) -> bool:
        """Pitfall #3 `<32%` WR circuit breaker: step down one ladder rung to prevent opponent-stomp collapse."""
        if not self.can_demote:
            return False
        self.ladder_idx -= 1
        self.apply_initial(opp_nets, pool_fracs, device)
        return True


def _summarize_audits(audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not audits:
        return {}
    enc = np.zeros(5, dtype=np.float64)
    upg = np.zeros(5, dtype=np.float64)
    # Track #4 M4-Free5 diagnostic counters (stratified strictly onto FREE seats when curriculum metadata present!)
    free_upg = np.zeros(5, dtype=np.float64)
    free_sub_drop = np.zeros(5, dtype=np.float64)   # exact 4-upg subset dropping bit a (`mask == 0x1F ^ (1<<a)`)
    free_first_upg = np.zeros(6, dtype=np.float64)  # [An, Bu, Ca, As, Sp, None]
    free_bu_sp = 0.0
    free_upg_le3 = 0.0
    free_seats = 0
    all_sub_drop = np.zeros(5, dtype=np.float64)
    all_first_upg = np.zeros(6, dtype=np.float64)
    all_bu_sp = 0.0
    all_upg_le3 = 0.0
    has_curr_meta = False
    pav = kiosk = spec = anim = spon = proj = turns = vp = 0.0
    n_seats = 0
    trunc = 0
    vs_opp_wins = 0.0
    vs_opp_games = 0
    map_counts: dict[str, int] = {}
    for g in audits:
        mn = g.get("map_name")
        if mn is not None:
            map_counts[mn] = map_counts.get(mn, 0) + 1
        if g.get("truncated", False):
            trunc += 1
            continue
        is_sp = bool(g.get("is_selfplay", True))
        l_seat = int(g.get("learner_seat", 0))
        seats_to_audit = (0, 1) if is_sp else (l_seat,)
        sf_arr = g.get("seat_forbid_mask")
        su_arr = g.get("seat_first_upg")
        if sf_arr is not None or su_arr is not None:
            has_curr_meta = True
        for s_idx in seats_to_audit:
            st = g["seats"][s_idx]
            n_seats += 1
            enc += np.asarray(st["enclosure_sizes"], dtype=np.float64)
            pav += float(st["pavilion_cnt"])
            kiosk += float(st["kiosk_cnt"])
            spec += float(st["special_bldg_cnt"])
            mask = int(st["upgrades_mask"]) & 0x1F
            cnt_u = int(bin(mask).count("1"))
            fu = int(st.get("first_upg_taken", 255))
            fu_idx = fu if 0 <= fu < 5 else 5
            is_bu_sp = (mask & 0x12) == 0x12
            is_le3 = cnt_u <= 3
            for bit in range(5):
                if (mask >> bit) & 1:
                    upg[bit] += 1.0
                if cnt_u == 4 and mask == (0x1F ^ (1 << bit)):
                    all_sub_drop[bit] += 1.0
            all_first_upg[fu_idx] += 1.0
            if is_bu_sp:
                all_bu_sp += 1.0
            if is_le3:
                all_upg_le3 += 1.0

            s_forbid = int(sf_arr[s_idx]) if sf_arr is not None else 0
            s_first = int(su_arr[s_idx]) if su_arr is not None else 0
            if s_forbid == 0 and s_first == 0:
                free_seats += 1
                for bit in range(5):
                    if (mask >> bit) & 1:
                        free_upg[bit] += 1.0
                    if cnt_u == 4 and mask == (0x1F ^ (1 << bit)):
                        free_sub_drop[bit] += 1.0
                free_first_upg[fu_idx] += 1.0
                if is_bu_sp:
                    free_bu_sp += 1.0
                if is_le3:
                    free_upg_le3 += 1.0
            anim += float(st["animals_played"])
            spon += float(st["sponsors_played"])
            proj += float(st["projects_supported"])
            turns += float(st["turns"])
            vp += float(st["score"])
        if not is_sp:
            vs_opp_games += 1
            w = g["winners"]
            if l_seat in w:
                vs_opp_wins += 0.5 if len(w) > 1 else 1.0

    if n_seats == 0:
        return {"games": len(audits), "truncated": trunc}
    tot_b = max(1.0, float(enc.sum()) + pav + kiosk + spec)
    # Report 5-choose-<=4 upgrade diversity strictly on FREE seats when curriculum metadata is active!
    use_free = has_curr_meta and free_seats > 0
    d_n = float(free_seats if use_free else n_seats)
    d_sub = free_sub_drop if use_free else all_sub_drop
    d_first = free_first_upg if use_free else all_first_upg
    d_busp = free_bu_sp if use_free else all_bu_sp
    d_le3 = free_upg_le3 if use_free else all_upg_le3
    out: dict[str, Any] = {
        "games": len(audits),
        "truncated": trunc,
        "avg_vp": round(vp / n_seats, 2),
        "avg_turns": round(turns / n_seats, 2),
        "enc1_5": [round(float(x / n_seats), 2) for x in enc],
        "pav": round(pav / n_seats, 2),
        "pav_share": round(pav / tot_b, 3),
        "upgrade_rates": [round(float(upg[bit] / n_seats), 3) for bit in range(5)],
        "up_sponsors": round(float(upg[4] / n_seats), 3),
        "sub_drop_rates": [round(float(d_sub[bit] / d_n), 3) for bit in range(5)],
        "first_upg_rates": [round(float(d_first[i] / d_n), 3) for i in range(6)],
        "bu_sp_rate": round(float(d_busp / d_n), 3),
        "upg_le3_rate": round(float(d_le3 / d_n), 3),
        "anim": round(anim / n_seats, 2),
        "spon": round(spon / n_seats, 2),
        "proj": round(proj / n_seats, 2),
        "vs_opp_wins": vs_opp_wins,
        "vs_opp_games": vs_opp_games,
        **( {"map_counts": map_counts} if len(map_counts) > 1 else {} ),
    }
    if has_curr_meta:
        out["free_seats"] = int(free_seats)
        if free_seats > 0:
            out["free_upgrade_rates"] = [round(float(free_upg[bit] / free_seats), 3) for bit in range(5)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Route 1 High-Throughput Pure-Rust Vectorized PPO Trainer.")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--compile-set-blocks", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on regular `set_blocks` (zero `_orig_mod` keys, +3-4k L_dec/s on ROCm!)")
    ap.add_argument("--compile-hex-gnn", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on each `hex_gnn` layer (static [B,2,96,C]!)")
    ap.add_argument("--compile-trunks", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on `policy_trunk` & `value_trunk` (static [B,D]!)")
    ap.add_argument("--compile-score-opts", action="store_true", default=False, help="Compile pure-tensor `_score_options`, `_pool_packed_slices`, & Gumbel-Max (zero `_orig_mod` keys!)")
    ap.add_argument("--compile-opp", action="store_true", default=False, help="In-place compile frozen `opp_net` regular blocks (inference-only speedup at high pool_fraction!)")
    ap.add_argument("--pack-len-align", type=int, default=16, help="Pad packed card length up to multiples of N (16/32) to prevent `torch.compile` shape-guard thrashing (1=off)")
    ap.add_argument("--fused-adam", action="store_true", default=False, help="Use fused AdamW on NVIDIA CUDA ONLY (automatically disabled on ROCm/HIP per #11 §3.3)")
    # Parallelism & Rollout
    ap.add_argument("--num-pools", type=int, default=2, choices=[1, 2], help="1=sync single pool (B_act=E), 2=double-buffered overlap")
    ap.add_argument("--envs-per-pool", type=int, default=2048, help="Total envs = num_pools * envs_per_pool")
    ap.add_argument("--horizon", type=int, default=32, help="Ticks per pool per update (batch ~ 2*envs*horizon)")
    ap.add_argument("--threads", type=int, default=6, help="Rayon threads per PpoVecEnv (6 optimal on 7950X single-CCD)")
    ap.add_argument("--max-decisions", type=int, default=2500)
    ap.add_argument("--map-pool", type=str, default="map0", help="Comma-separated map names or '10maps' (mirror same-map)")
    ap.add_argument("--opp-map-pool", type=str, default="", help="Asymmetric VsOpponent opponent map pool: '' (mirror), 'others' (all 10maps minus map-pool), 'tournament_others', '10maps', or CSV")
    ap.add_argument("--opp-map-weights", type=str, default="", help="Optional comma-separated initial sampling weights matching --opp-map-pool")
    ap.add_argument("--opp-map-pfsp", action="store_true", default=False, help="Enable Unified Target-WR soft PFSP weighting across --opp-map-pool")
    ap.add_argument("--opp-map-pfsp-target", type=float, default=0.40, help="Target learner WR vs asymmetric opp_map_pool for soft PFSP (default 0.40)")
    ap.add_argument("--asym-selfplay-prob", type=float, default=0.0, help="Prob of asymmetric [m0,m1] (m0!=m1) inside SelfPlay slots (for multi-map asym warmup)")
    # Architecture switches (single-variable ablations!)
    ap.add_argument("--encoder-version", type=int, default=18, choices=[17, 18])
    ap.add_argument("--card-dim", type=int, default=96)
    ap.add_argument("--option-dim", type=int, default=128)
    ap.add_argument("--pol-hidden", type=int, default=192)
    ap.add_argument("--trunk-hidden", type=int, default=512)
    ap.add_argument("--trunk-blocks", type=int, default=2)
    ap.add_argument("--set-encoder", type=str, default="set_film", choices=["set_film", "count_set", "mh_set", "attn"])
    ap.add_argument("--set-attention", type=int, default=2)
    ap.add_argument("--set-queries", type=int, default=8)
    ap.add_argument("--attention-heads", type=int, default=4)
    ap.add_argument("--map-cell-dim", type=int, default=48)
    ap.add_argument("--hex-gnn-layers", type=int, default=1)
    ap.add_argument("--hex-use-3hop", action="store_true", default=False)
    ap.add_argument("--no-map-layer-scale", action="store_true", default=False)
    ap.add_argument("--map-use-norm", action="store_true", default=False)
    ap.add_argument("--no-global-token", action="store_true", default=False)
    ap.add_argument("--use-swiglu", action="store_true", default=False)
    ap.add_argument("--no-hex-global-ctx", action="store_true", default=False)
    ap.add_argument("--use-option-film", action="store_true", default=False)
    ap.add_argument("--use-obs-value", action="store_true", default=False)
    ap.add_argument("--no-obs-trunk-full", action="store_true", default=False)
    ap.add_argument("--obs-val-dropout", type=float, default=0.0, help="Dropout for newly attached `obs_val_head`/`obs_mgn_head` (0.0=off)")
    ap.add_argument("--obs-distill-weight", type=float, default=0.50, help="Online V_obs target blend: (1-w)*ret + w*V_world.detach() (0.0=pure ret)")
    ap.add_argument("--use-aux-heads", action="store_true", default=False)
    ap.add_argument("--use-inc-aux", action="store_true", default=False, help="Enable Canonical 12-Target Realized Income & Potential Aux heads (ZERO reward shaping!)")
    ap.add_argument("--inc-aux-world-coef", type=float, default=0.15, help="Smooth-L1 loss weight on V_world 12-target inc_aux head")
    ap.add_argument("--inc-aux-obs-coef", type=float, default=0.15, help="Smooth-L1 loss weight on detached V_obs 12-target inc_aux head")
    ap.add_argument("--inc-aux-pol-coef", type=float, default=0.0, help="Optional Smooth-L1 loss weight on policy_trunk 12-target inc_aux head (0.0=off; P1-T4.5)")
    ap.add_argument("--inc-aux-pol-detach-m", type=float, default=2.0, help="M decisions to warm up aux_inc_pol on state.detach() before un-detaching (P1-T4.5)")
    ap.add_argument("--inc-aux-boot-weight", type=float, default=0.25, help="Soft TD bootstrap weight for 12-target inc_aux from fast-warmed EMA (0=MC only)")
    ap.add_argument("--inc-aux-boot-warmup-m", type=float, default=2.0, help="M decisions before activating 12-target inc_aux TD bootstrap")
    ap.add_argument("--forbid-upgrade-actions", type=str, default=None, help="Dual-side upgrade mask CSV (e.g. 'build' for M4-SponII, '' to explicitly clear, omit to keep ckpt)")
    ap.add_argument("--forbid-uow-upgrade-at-1w", action="store_true", default=False, help="Tier 2 conditional mask: forbid upgrade on upgrade_or_worker when workers==1 (strictly OFF by default)")
    ap.add_argument("--style-cond-dim", type=int, default=0, help="Stage B2 zero-init Style FiLM embedding dim (0=disabled, 64=M4-Cond)")
    ap.add_argument("--style-from-forbid-build", action="store_true", default=False, help="Arkos 2.0 Proposal B: map slot_forbid_mask&0x02 -> style_id=2 (Sponsors II) else 1 (Build/Free) across rollout/bootstrap/PPO")
    ap.add_argument("--style-lr-mult", type=float, default=1.0, help="LR multiplier for active style_emb/style_film_* parameters (1.0=same as policy LR)")
    # Track #4 M4-Free5: Per-Episode Stochastic 5-Choose-<=4 Curriculum & Value-Only Exact-Markov FiLM
    ap.add_argument("--free5-p-drop1-start", type=str, default="", help="M4-Free5 initial Drop-1 forbid probs (single float or 5-CSV An,Bu,Ca,As,Sp; ''=off)")
    ap.add_argument("--free5-p-drop1-end", type=str, default="", help="M4-Free5 final Drop-1 forbid probs after anneal (''=0.0)")
    ap.add_argument("--free5-p-first-start", type=str, default="", help="M4-Free5 initial First-Upg force probs (single float or 5-CSV An,Bu,Ca,As,Sp; ''=off)")
    ap.add_argument("--free5-p-first-end", type=str, default="", help="M4-Free5 final First-Upg force probs after anneal (''=0.0)")
    ap.add_argument("--free5-p-w2-start", type=float, default=0.0, help="M4-Free5 (#160) initial W2@1w curriculum prob (forces Worker on UpgradeOrWorker at workers==1; 0.0=off)")
    ap.add_argument("--free5-p-w2-end", type=float, default=0.0, help="M4-Free5 (#160) final W2@1w curriculum prob after anneal (0.0=off)")
    ap.add_argument("--free5-anneal-start-m", type=float, default=0.0, help="M decisions to begin annealing M4-Free5 curriculum start->end")
    ap.add_argument("--free5-anneal-m", type=float, default=0.0, help="M decisions where M4-Free5 curriculum reaches end probs (0=constant at start)")
    ap.add_argument("--free5-mirror-sp", action="store_true", default=False, help="Mirror Seat 0 curriculum onto Seat 1 in SelfPlay (default False=independent per-seat sparring)")
    ap.add_argument("--free5-curr-cond-dim", type=int, default=-1, help="Value-only exact-Markov curr_film dim (-1=auto 22 if Free5 curriculum active else 0)")
    ap.add_argument("--first-upg-mask-worker", action=argparse.BooleanOptionalAction, default=True, help="Mask Worker on UpgradeOrWorker strictly at upg_cnt==0 during First-Upg(a) (zero evasion, n_unmasked==1)")
    ap.add_argument("--strip-curr-film-on-save", action="store_true", default=False, help="Strip curr_film_{val,obs} from saved ema_*M.pt & final.pt (vanilla M4 v18 checkpoint, 0.0 ULP drift!)")
    ap.add_argument("--value-head", type=str, default="hl_gauss", choices=["hl_gauss", "mse"])
    ap.add_argument("--vp-skip-init", type=float, default=0.0, help="Learnable VP-lead residual skip on scalar MSE V_win (#121)")
    ap.add_argument("--val-enc-grad-scale", type=float, default=-1.0, help="Critic->shared-encoder grad scale (<0: auto 1.0 mse / 0.10 hl_gauss)")
    # PPO / SPO & GAE Hyperparameters (ZERO reward shaping!)
    ap.add_argument("--total-decisions", type=int, default=300_000_000)
    ap.add_argument("--schedule-decisions", type=int, default=400_000_000, help="LR/entropy schedule horizon")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--value-epochs", type=int, default=0, help="Epochs that update value/obs/aux (0=all, 1=Policy-Only Pass 2+)")
    ap.add_argument("--val-lr-mult", type=float, default=1.0, help="LR multiplier for `_VAL_PREFIXES` param group (e.g., 1.8 for value_epochs=1)")
    ap.add_argument("--kl-check-every", type=int, default=8, help="Minibatch stride for ep>0 KL early-stop check (#132)")
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--surrogate", type=str, default="ppo", choices=["ppo", "spo"])
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--clip-eps-high", type=float, default=0.0, help="Tier-1 T1-5 DAPO Clip-Higher asymmetric upper clip (0.0=exact symmetric clip_eps)")
    ap.add_argument("--dual-clip", type=float, default=3.0)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--mmd-magnet-ckpt", type=str, default="", help="Tier-1 T1-5 frozen EMA magnet checkpoint for decaying MMD k3 KL regularization")
    ap.add_argument("--mmd-coef-start", type=float, default=0.0, help="Tier-1 T1-5 initial MMD k3 KL coef (0.0=off; e.g. 0.01 for Stage B1b)")
    ap.add_argument("--mmd-coef-end", type=float, default=0.0, help="Tier-1 T1-5 final MMD k3 KL coef after schedule decay (e.g. 0.002)")
    ap.add_argument("--kl-cov-coef", type=float, default=0.0, help="Tier-1 T1-5 Frame-Stratified KL-Cov quadratic anchor weight (0.0=off)")
    ap.add_argument("--kl-cov-frac", type=float, default=0.02, help="Tier-1 T1-5 fraction of highest-covariance strategic rows per minibatch")
    ap.add_argument("--kl-cov-strategic-only", action=argparse.BooleanOptionalAction, default=True, help="Restrict KL-Cov strictly to strategic frames (Turn/Upgrade/UoW/SetupKeep/ActionDraft; never ActBuild)")
    ap.add_argument("--log-plasticity", action=argparse.BooleanOptionalAction, default=True, help="Tier-1 T1-6 zero-cost (<2ms) trunk Frobenius/spectral/SiLU plasticity diagnostic in metrics.jsonl")
    ap.add_argument("--parseval-coef", type=float, default=0.0, help="Tier-1 T1-6 conditional Parseval orthogonality penalty on trunk linear layers (0.0=off; e.g. 1e-4)")
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--lr-min", type=float, default=5.0e-5)
    ap.add_argument("--lr-warmup-updates", type=int, default=16, help="Warmup updates (~2.1M dec at 131k/upd)")
    ap.add_argument("--lr-decay-start", type=float, default=0.70)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.97)
    ap.add_argument("--no-turn-gae", action="store_true", default=False)
    ap.add_argument("--margin-reward-coef", type=float, default=0.0, help="Pure-terminal win+margin blend (0.0=pure win)")
    ap.add_argument("--margin-reward-end", type=float, default=-1.0, help="End pure-terminal margin coef after anneal (<0=constant)")
    ap.add_argument("--margin-anneal-start-m", type=float, default=40.0, help="M decisions to start annealing margin_reward_coef")
    ap.add_argument("--margin-anneal-end-m", type=float, default=140.0, help="M decisions to finish annealing margin_reward_coef")
    ap.add_argument("--win-speed-coef", type=float, default=0.0, help="Zero-sum bounded terminal speed reward coef (0=off)")
    ap.add_argument("--win-speed-end", type=float, default=-1.0, help="End win_speed_coef after anneal (<0=constant)")
    ap.add_argument("--win-speed-anneal-start-m", type=float, default=300.0, help="M decisions to start annealing win_speed_coef")
    ap.add_argument("--win-speed-anneal-end-m", type=float, default=420.0, help="M decisions to finish annealing win_speed_coef")
    ap.add_argument("--win-speed-ref-turns", type=float, default=33.0, help="Reference single-player turns where speed bonus=0")
    ap.add_argument("--win-speed-scale-turns", type=float, default=10.0, help="Single-player turns faster than ref for full bonus=1.0")
    ap.add_argument("--win-speed-mode", type=str, default="zero_sum", choices=["zero_sum", "win_only"], help="zero_sum (SelfPlay-safe) or win_only (requires pool_fraction=1.0 VsOpponent)")
    ap.add_argument("--ent-start", type=float, default=0.018)
    ap.add_argument("--ent-end", type=float, default=0.005)
    ap.add_argument("--build-ent-scale", type=float, default=0.15)
    ap.add_argument("--bcat-rkl-coef", type=float, default=0.0, help="Early anti-extinction build_cat reverse-KL coef (0=off, #212/#216)")
    ap.add_argument("--bcat-rkl-anneal-start-m", type=float, default=25.0, help="M decisions to begin annealing bcat_rkl_coef -> 0.0")
    ap.add_argument("--bcat-rkl-anneal-end-m", type=float, default=45.0, help="M decisions where bcat_rkl_coef reaches exact 0.0")
    ap.add_argument("--upg-rkl-coef", type=float, default=0.0, help="M4-Free5 (#191) conditional upgrade-only anti-extinction reverse-KL coef (0.0=off; zero Worker/harbor bias)")
    ap.add_argument("--upg-rkl-anneal-start-m", type=float, default=140.0, help="M decisions to begin annealing upg_rkl_coef -> 0.0")
    ap.add_argument("--upg-rkl-anneal-end-m", type=float, default=220.0, help="M decisions where upg_rkl_coef reaches exact 0.0")
    ap.add_argument("--logit-z-coef", type=float, default=0.0, help="Centered policy logit z-loss coef (0=off, #230/#231)")
    ap.add_argument("--intra-logit-z-weight", type=float, default=0.0, help="Optional intra-category z_raw weight on Turn/Build frames (0.0=exact M4 3B parity)")
    ap.add_argument("--upgrade-ent-mult", type=float, default=1.0)
    ap.add_argument("--upgrade-ent-end", type=float, default=-1.0, help="End upgrade_ent_mult after anneal (<0=constant)")
    ap.add_argument("--upgrade-ent-anneal-start-m", type=float, default=100.0)
    ap.add_argument("--upgrade-ent-anneal-end-m", type=float, default=140.0)
    ap.add_argument("--spon2-force-prob", type=float, default=0.0, help="Forced-experience prob for Sponsors II on pure upgrade frames (0=off; adv zeroed on forced step)")
    ap.add_argument("--spon2-force-anneal-start-m", type=float, default=100.0)
    ap.add_argument("--spon2-force-anneal-end-m", type=float, default=140.0)
    ap.add_argument("--val-coef", type=float, default=0.5)
    ap.add_argument("--mgn-coef", type=float, default=0.25)
    ap.add_argument("--obs-val-coef", type=float, default=0.25)
    ap.add_argument("--aux-coef", type=float, default=0.20)
    ap.add_argument("--aux-boot-weight", type=float, default=0.0, help="Step 2I TD-bootstrapped KataGo Aux weight (0=MC only, 0.25=soft TD boot)")
    ap.add_argument("--aux-boot-warmup-m", type=float, default=2.0, help="M decisions before activating TD-bootstrapped aux (#168 Guard #4)")
    ap.add_argument("--aux-boot-ema", action="store_true", default=False, help="Bootstrap TD aux from EMA target network instead of zero-FLOP online critic")
    # EMA & PFSP League (calibrated to 131k dec/upd per #38/#39!)
    ap.add_argument("--ema-decay", type=float, default=0.996, help="~22M half-life at 131k dec/upd")
    ap.add_argument("--ema-init-updates", type=int, default=-1, help="Initial ModelEMA.updates on --init-from (<0: auto 1000 to prevent cold-AdamW shock overwrite!)")
    ap.add_argument("--pool-fraction", type=float, default=0.15)
    ap.add_argument("--pool-start-decisions", type=int, default=4_000_000)
    ap.add_argument("--pool-snap-every", type=int, default=25, help="~3.28M dec so league is ready by 4M")
    ap.add_argument("--pool-milestone-every-m", type=float, default=10.0)
    ap.add_argument("--pool-rotate-every", type=int, default=20, help="~20 updates (~640 ticks, ~2 games) per PFSP rival")
    ap.add_argument("--pool-wr-grace-updates", type=int, default=2, help="Ignore residual old-opponent games after swap")
    ap.add_argument("--fixed-opp-ckpts", type=str, default="", help="Comma-separated frozen external opponent checkpoints (overrides PFSP)")
    ap.add_argument("--fixed-opp-weights", type=str, default="", help="Comma-separated sampling weights matching --fixed-opp-ckpts")
    ap.add_argument("--opp-ladder-ckpts", type=str, default="", help="Comma-separated ordered frozen boss checkpoints (auto-promote 1B->2B->3B)")
    ap.add_argument("--opp-ladder-eval-every-m", type=float, default=50.0, help="M decisions between dev promotion evals vs current boss")
    ap.add_argument("--opp-ladder-promote-wr", type=float, default=0.52, help="Min dev WR (with paired_vp > 0) to promote to next boss")
    ap.add_argument("--opp-ladder-eval-deals", type=int, default=50, help="Paired dev deals per ladder promotion check (50=100 games)")
    ap.add_argument("--opp-ladder-final-weights", type=str, default="", help="Optional comma-separated weights matching --opp-ladder-ckpts once final boss is reached")
    ap.add_argument("--opp-ladder-demote-wr", type=float, default=0.32, help="Pitfall #3 circuit breaker: auto-demote ladder rung if sliding VsOpp WR < threshold (<=0 disables)")
    ap.add_argument("--opp-ladder-demote-updates", type=int, default=40, help="Sliding window length (updates) for Pitfall #3 `<32%%` WR demotion circuit breaker")
    ap.add_argument("--opp-ladder-demote-min-games", type=int, default=60, help="Minimum VsOpp games in sliding window before triggering Pitfall #3 demotion")
    # Checkpointing & Dev Eval (NEVER uses reserved gate seeds 20261209/20261219/20262000!)
    ap.add_argument("--save-every-m", type=float, default=8.0)
    ap.add_argument("--save-milestones-m", type=str, default="", help="Optional comma-separated exact M-decision checkpoints (e.g. '8,16,24,27,49,98,122,135,146,286')")
    ap.add_argument("--eval-every-m", type=float, default=0.0, help="Periodic dev eval interval in M decisions (0=off)")
    ap.add_argument("--eval-rung", type=str, default="27M")
    ap.add_argument("--eval-deals", type=int, default=100)
    ap.add_argument("--dev-seed-base", type=int, default=20261300)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--init-from", type=str, default="", help="Warm-start model & EMA weights from ckpt EMA, resetting optimizer/step/dec to 0")
    args = ap.parse_args()

    if args.resume and args.init_from:
        raise ValueError("Cannot specify both --resume and --init-from!")
    if args.fixed_opp_ckpts.strip() and args.opp_ladder_ckpts.strip():
        raise ValueError("Cannot specify both --fixed-opp-ckpts and --opp-ladder-ckpts!")
    if args.win_speed_mode == "win_only" and args.win_speed_coef > 0.0 and args.pool_fraction < 1.0 - 1e-6:
        raise ValueError("--win-speed-mode win_only is non-zero-sum and requires --pool-fraction 1.0 (100% VsOpponent, zero SelfPlay sign-flip)!")
    if args.dev_seed_base in (20261209, 20261219, 20262000):
        raise ValueError("Seeds 20261209, 20261219, and 20262000 are STRICTLY RESERVED for held-out gates!")

    free5_d1_start = parse_free5_vec_arg(args.free5_p_drop1_start, 0.0)
    free5_d1_end = parse_free5_vec_arg(args.free5_p_drop1_end, 0.0)
    free5_f1_start = parse_free5_vec_arg(args.free5_p_first_start, 0.0)
    free5_f1_end = parse_free5_vec_arg(args.free5_p_first_end, 0.0)
    free5_w2_start = float(args.free5_p_w2_start)
    free5_w2_end = float(args.free5_p_w2_end)
    if (not math.isfinite(free5_w2_start)) or free5_w2_start < 0.0 or (not math.isfinite(free5_w2_end)) or free5_w2_end < 0.0:
        raise ValueError("M4-Free5 --free5-p-w2-start/end must be finite and >= 0.0!")
    free5_curr_active = bool(
        any(x > 0.0 for x in free5_d1_start + free5_d1_end + free5_f1_start + free5_f1_end)
        or free5_w2_start > 0.0
        or free5_w2_end > 0.0
    )
    if free5_curr_active:
        if sum(free5_d1_start) + sum(free5_f1_start) + free5_w2_start > 1.0 + 1e-5:
            raise ValueError("M4-Free5 start curriculum probabilities (drop1 + first + w2) sum > 1.0!")
        if sum(free5_d1_end) + sum(free5_f1_end) + free5_w2_end > 1.0 + 1e-5:
            raise ValueError("M4-Free5 end curriculum probabilities (drop1 + first + w2) sum > 1.0!")
    eff_curr_cond_dim = (
        int(args.free5_curr_cond_dim)
        if int(args.free5_curr_cond_dim) >= 0
        else (CURR_COND_DIM if free5_curr_active else 0)
    )

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    elif args.resume:
        (run_dir / f"config_resume_{int(time.time())}.json").write_text(
            json.dumps(vars(args), indent=2), encoding="utf-8"
        )

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _train() -> None:
        mem_gib = mem_available_gib()
        if mem_gib < 4.0:
            raise RuntimeError(f"MemAvailable={mem_gib:.2f} GiB < 4.0 GiB safety floor!")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed + 17)

        map_pool = parse_map_pool_arg(args.map_pool)
        opp_map_pool: list[str] = []
        if args.opp_map_pool.strip():
            tok_om = args.opp_map_pool.strip().lower()
            if tok_om == "others":
                all10 = parse_map_pool_arg("10maps")
                mp_set = set(map_pool)
                opp_map_pool = [m for m in all10 if m not in mp_set]
            elif tok_om == "tournament_others":
                tour8 = [f"plan{k}a" for k in range(1, 9)]
                mp_set = set(map_pool)
                opp_map_pool = [m for m in tour8 if m not in mp_set]
            else:
                opp_map_pool = parse_map_pool_arg(args.opp_map_pool)
        fixed_board_id: int | None = 26 if (map_pool == ["map0"] and not opp_map_pool) else None

        forbid_arg = parse_forbid_upgrade_arg(args.forbid_upgrade_actions)
        forbid_uow_arg = True if args.forbid_uow_upgrade_at_1w else None
        ckpt_raw = None
        resume_ladder_idx = 0
        obs_freshly_attached = False
        if args.resume:
            model, meta, ckpt_raw = load_ppo_checkpoint(args.resume, torch.device("cpu"), use_ema=False, return_raw=True)
            model, obs_freshly_attached = attach_track4_heads(
                model,
                device,
                use_obs_value=bool(args.use_obs_value or model.use_obs_value),
                obs_trunk_full=(not args.no_obs_trunk_full),
                obs_val_dropout=args.obs_val_dropout,
                use_inc_aux=bool(args.use_inc_aux or model.use_inc_aux),
                style_cond_dim=max(int(args.style_cond_dim), int(model.style_cond_dim)),
                curr_cond_dim=max(int(eff_curr_cond_dim), int(getattr(model, "curr_cond_dim", 0))),
                first_upg_mask_worker=bool(args.first_upg_mask_worker),
                forbid_upgrade_actions=forbid_arg,
                forbid_uow_upgrade_at_1w=forbid_uow_arg,
                fixed_board_id=(fixed_board_id if fixed_board_id is None else model.fixed_board_id),
            )
            ema = ModelEMA(model, decay=args.ema_decay, obs_warmup=obs_freshly_attached)
            if "ema" in ckpt_raw:
                inc_ema = ema.ema.load_state_dict(ckpt_raw["ema"], strict=(not obs_freshly_attached))
                if obs_freshly_attached:
                    assert not inc_ema.unexpected_keys and all(
                        k.startswith(_FRESH_HEAD_EMA_PREFIXES) for k in inc_ema.missing_keys
                    )
                ema.updates = int(ckpt_raw.get("ema_updates", 0))
                if "obs_ema_updates" in ckpt_raw:
                    ema.obs_updates = int(ckpt_raw["obs_ema_updates"])
                    ema.obs_warmup = True
            if fixed_board_id is None:
                ema.ema.fixed_board_id = None
                ema.ema.cfg["fixed_board_id"] = None
            total_dec = int(meta.get("total_decisions", 0))
            update_idx = int(meta.get("update", 0))
            resume_ladder_idx = int(meta.get("ladder_idx", 0))
        elif args.init_from:
            src_model, init_meta = load_ppo_checkpoint(args.init_from, torch.device("cpu"), use_ema=True)
            model, obs_freshly_attached = attach_track4_heads(
                src_model,
                device,
                use_obs_value=bool(args.use_obs_value),
                obs_trunk_full=(not args.no_obs_trunk_full),
                obs_val_dropout=args.obs_val_dropout,
                use_inc_aux=bool(args.use_inc_aux),
                style_cond_dim=max(int(args.style_cond_dim), int(src_model.style_cond_dim)),
                curr_cond_dim=int(eff_curr_cond_dim),
                first_upg_mask_worker=bool(args.first_upg_mask_worker),
                forbid_upgrade_actions=forbid_arg,
                forbid_uow_upgrade_at_1w=(bool(args.forbid_uow_upgrade_at_1w) if args.forbid_uow_upgrade_at_1w else None),
                fixed_board_id=fixed_board_id,
            )
            ema_init_u = int(args.ema_init_updates) if int(args.ema_init_updates) >= 0 else 1000
            ema = ModelEMA(
                model,
                decay=args.ema_decay,
                init_updates=ema_init_u,
                obs_warmup=obs_freshly_attached,
            )
            ema.ema.fixed_board_id = fixed_board_id
            ema.ema.cfg["fixed_board_id"] = fixed_board_id
            total_dec = 0
            update_idx = 0
            obs_tag = (
                f" | attached_fresh_heads(obs={model.use_obs_value},inc_aux={model.use_inc_aux},"
                f"style={model.style_cond_dim},curr={model.curr_cond_dim},obs_warmup=True)"
                if obs_freshly_attached
                else f" | kept_heads(obs={model.use_obs_value},inc_aux={model.use_inc_aux},style={model.style_cond_dim},curr={model.curr_cond_dim})"
            )
            f_tag = f" | forbid={list(model.forbid_upgrade_actions)} uow1w={model.forbid_uow_upgrade_at_1w}"
            print(
                f"[INIT-FROM] Loaded EMA weights from {args.init_from} "
                f"(src_dec={int(init_meta.get('total_decisions', 0)):,}) -> reset AdamW/step/dec=0, "
                f"ema_init_updates={ema.updates}{obs_tag}{f_tag}",
                flush=True,
            )
        else:
            val_enc_scale = (
                float(args.val_enc_grad_scale)
                if args.val_enc_grad_scale >= 0.0
                else (1.0 if args.value_head == "mse" else 0.10)
            )
            model = FastArkNovaPPONet(
                max_seats=2,
                encoder_version=args.encoder_version,
                card_dim=args.card_dim,
                option_dim=args.option_dim,
                pol_hidden=args.pol_hidden,
                trunk_hidden=args.trunk_hidden,
                trunk_blocks=args.trunk_blocks,
                set_encoder=args.set_encoder,
                set_attention=args.set_attention,
                set_queries=args.set_queries,
                attention_heads=args.attention_heads,
                map_cell_dim=args.map_cell_dim,
                hex_gnn_layers=args.hex_gnn_layers,
                hex_use_3hop=args.hex_use_3hop,
                fixed_board_id=fixed_board_id,
                map_layer_scale=(not args.no_map_layer_scale),
                map_use_norm=args.map_use_norm,
                value_head=args.value_head,
                vp_skip_init=args.vp_skip_init,
                val_enc_grad_scale=val_enc_scale,
                privileged_value=True,
                use_obs_value=args.use_obs_value,
                obs_trunk_full=(not args.no_obs_trunk_full),
                obs_val_dropout=(args.obs_val_dropout if args.obs_val_dropout > 0.0 else None),
                use_aux_heads=args.use_aux_heads,
                use_inc_aux=args.use_inc_aux,
                forbid_upgrade_actions=(forbid_arg or ()),
                forbid_uow_upgrade_at_1w=bool(args.forbid_uow_upgrade_at_1w),
                style_cond_dim=int(args.style_cond_dim),
                curr_cond_dim=int(eff_curr_cond_dim),
                first_upg_mask_worker=bool(args.first_upg_mask_worker),
                use_global_token=(not args.no_global_token),
                use_swiglu=args.use_swiglu,
                hex_global_ctx=(not args.no_hex_global_ctx),
                use_option_film=args.use_option_film,
            ).to(device)
            ema_init_u = max(0, int(args.ema_init_updates)) if int(args.ema_init_updates) >= 0 else 0
            ema = ModelEMA(model, decay=args.ema_decay, init_updates=ema_init_u)
            total_dec = 0
            update_idx = 0

        # Effective online V_obs, Track #4 12-target `inc_aux`, & M4-Free5 `curr_film` switches:
        # Inactive heads are strictly frozen & excluded from AdamW (0 FLOPs, 0 weight-decay drift, 0 EMA drift!).
        train_obs_value = bool(
            model.use_obs_value
            and model.obs_value_trunk is not None
            and float(args.obs_val_coef) > 0.0
            and (args.use_obs_value or bool(args.resume))
        )
        eff_obs_val_coef = float(args.obs_val_coef) if train_obs_value else 0.0
        train_inc_aux = bool(model.use_inc_aux and (args.use_inc_aux or bool(args.resume)))
        train_inc_aux_world = bool(train_inc_aux and model.aux_inc_world is not None and float(args.inc_aux_world_coef) > 0.0)
        train_inc_aux_obs = bool(
            train_inc_aux
            and model.use_obs_value
            and model.obs_value_trunk is not None
            and model.aux_inc_obs is not None
            and float(args.inc_aux_obs_coef) > 0.0
        )
        train_inc_aux_pol = bool(train_inc_aux and model.aux_inc_pol is not None and float(args.inc_aux_pol_coef) > 0.0)
        collect_inc_aux = bool(train_inc_aux_world or train_inc_aux_obs or train_inc_aux_pol)
        eff_inc_w_coef = float(args.inc_aux_world_coef) if train_inc_aux_world else 0.0
        eff_inc_o_coef = float(args.inc_aux_obs_coef) if train_inc_aux_obs else 0.0
        eff_inc_p_coef = float(args.inc_aux_pol_coef) if train_inc_aux_pol else 0.0
        train_curr_film = bool(int(getattr(model, "curr_cond_dim", 0)) > 0 and free5_curr_active)
        if args.style_from_forbid_build:
            if int(getattr(model, "style_cond_dim", 0)) <= 0:
                raise ValueError("--style-from-forbid-build requires model.style_cond_dim > 0 (pass --style-cond-dim 64 or load a style-conditioned ckpt)!")
            if not free5_curr_active:
                raise ValueError("--style-from-forbid-build requires active --free5-p-drop1-start (e.g. 0,0.5,0,0,0) so slot_forbid_mask is emitted!")
        train_style_film = bool(int(getattr(model, "style_cond_dim", 0)) > 0 and args.style_from_forbid_build)

        # AdamW (NEVER `fused=True` on ROCm/HIP per #11 §3.3!)
        optimizer, use_fused_adam = build_ppo_optimizer(
            model,
            lr=args.lr,
            val_lr_mult=args.val_lr_mult,
            weight_decay=args.weight_decay,
            fused_adam=args.fused_adam,
            device=device,
            train_obs_value=train_obs_value,
            train_inc_aux_world=train_inc_aux_world,
            train_inc_aux_obs=train_inc_aux_obs,
            train_inc_aux_pol=train_inc_aux_pol,
            train_vrank=False,
            train_curr_film=train_curr_film,
            train_style_film=train_style_film,
            style_lr_mult=args.style_lr_mult,
        )
        if ckpt_raw is not None and "optimizer" in ckpt_raw:
            if obs_freshly_attached:
                print("[RESUME] Fresh obs_value_trunk attached -> starting fresh AdamW state.", flush=True)
            else:
                try:
                    optimizer.load_state_dict(ckpt_raw["optimizer"])
                    # Cross-GPU NVIDIA <-> ROCm resume safety (#217 peer bugfix): align fused flag to local backend!
                    for pg in optimizer.param_groups:
                        pg["fused"] = bool(use_fused_adam)
                    # Non-fused AdamW (ROCm/eager): keep scalar `step` on CPU to avoid ~90 `.item()` sync stalls/mb!
                    # Fused AdamW (NVIDIA CUDA): PyTorch requires `step` tensors on CUDA.
                    for st in optimizer.state.values():
                        if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor):
                            if use_fused_adam and not st["step"].is_cuda:
                                st["step"] = st["step"].to(device)
                            elif (not use_fused_adam) and st["step"].is_cuda:
                                st["step"] = st["step"].cpu()
                    if len(optimizer.param_groups) == 2 and abs(float(args.val_lr_mult) - 1.0) >= 1e-9 and (not (train_style_film and abs(float(args.style_lr_mult) - 1.0) >= 1e-9)):
                        optimizer.param_groups[0]["lr_mult"] = 1.0
                        optimizer.param_groups[1]["lr_mult"] = float(args.val_lr_mult)
                except ValueError as exc:
                    print(f"[RESUME WARN] Optimizer param-group mismatch ({exc}); continuing with fresh AdamW.", flush=True)
        ckpt_raw = None

        if device.type == "cuda" and (
            args.compile_set_blocks or args.compile_hex_gnn or args.compile_trunks or args.compile_score_opts
        ):
            _compile_net_submodules(
                model,
                compile_set_blocks=args.compile_set_blocks,
                compile_hex_gnn=args.compile_hex_gnn,
                compile_trunks=args.compile_trunks,
                compile_score_opts=args.compile_score_opts,
                include_value_trunk=True,
            )

        ext_opp_mgr: ExternalOpponentManager | None = None
        if args.opp_ladder_ckpts.strip():
            l_ckpts = [c.strip() for c in args.opp_ladder_ckpts.split(",") if c.strip()]
            l_fw = (
                [float(x.strip()) for x in args.opp_ladder_final_weights.split(",") if x.strip()]
                if args.opp_ladder_final_weights.strip()
                else None
            )
            ext_opp_mgr = ExternalOpponentManager(
                l_ckpts,
                is_ladder=True,
                final_weights=l_fw,
                seed=args.seed + 53,
                start_idx=resume_ladder_idx,
            )
        elif args.fixed_opp_ckpts.strip():
            f_ckpts = [c.strip() for c in args.fixed_opp_ckpts.split(",") if c.strip()]
            f_w = (
                [float(x.strip()) for x in args.fixed_opp_weights.split(",") if x.strip()]
                if args.fixed_opp_weights.strip()
                else None
            )
            ext_opp_mgr = ExternalOpponentManager(
                f_ckpts,
                is_ladder=False,
                weights=f_w,
                seed=args.seed + 53,
            )

        opp_nets: list[FastArkNovaPPONet | None] | None = None
        opp_net = copy.deepcopy(ema.ema).to(device).eval() if args.pool_fraction > 0.0 else None
        if opp_net is not None:
            for p in opp_net.parameters():
                p.requires_grad_(False)
            if ext_opp_mgr is not None and args.num_pools == 2:
                opp_net_1 = copy.deepcopy(ema.ema).to(device).eval()
                for p in opp_net_1.parameters():
                    p.requires_grad_(False)
                opp_nets = [opp_net, opp_net_1]
            else:
                opp_nets = [opp_net]

        league = StratifiedPFSPLeague(seed=args.seed + 31)
        if args.resume and args.pool_fraction > 0.0 and ext_opp_mgr is None:
            # Restore PFSP league from existing `ema_*M.pt` milestones in numeric M order (#38 P1 #6, #88)
            def _ema_m_key(p: Path) -> float:
                m = re.search(r"ema_([0-9]+(?:\.[0-9]+)?)M\.pt$", p.name)
                return float(m.group(1)) if m else 0.0

            for mp in sorted(run_dir.glob("ema_*M.pt"), key=_ema_m_key):
                try:
                    m_net, m_meta = load_ppo_checkpoint(mp, torch.device("cpu"), use_ema=True)
                    league.add_ema_snapshot(m_net, int(m_meta.get("total_decisions", 0)), milestone=True)
                except Exception:
                    pass
            league.add_ema_snapshot(ema.ema, total_dec, milestone=False)

        max_steps = args.num_pools * args.envs_per_pool * args.horizon
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=args.encoder_version,
            privileged=True,
            pack_len_align=args.pack_len_align,
            collect_inc_aux=collect_inc_aux,
            has_curriculum=free5_curr_active,
        )
        init_opp_map_w: list[float] | None = None
        if args.opp_map_weights.strip():
            init_opp_map_w = [float(x.strip()) for x in args.opp_map_weights.split(",") if x.strip()]
            if len(init_opp_map_w) != len(opp_map_pool):
                raise ValueError(f"--opp-map-weights len {len(init_opp_map_w)} != --opp-map-pool len {len(opp_map_pool)}")
        opp_map_pfsp_tracker = (
            OppMapPFSPTracker(opp_map_pool, init_weights=init_opp_map_w, target_wr=args.opp_map_pfsp_target)
            if (args.opp_map_pfsp and len(opp_map_pool) > 1)
            else None
        )
        init_d1, init_f1, init_w2 = (
            compute_free5_curriculum_probs(
                total_dec,
                free5_d1_start,
                free5_d1_end,
                free5_f1_start,
                free5_f1_end,
                p_w2_start=free5_w2_start,
                p_w2_end=free5_w2_end,
                anneal_start_m=args.free5_anneal_start_m,
                anneal_end_m=args.free5_anneal_m,
            )
            if free5_curr_active
            else ([0.0] * 5, [0.0] * 5, 0.0)
        )
        init_ext_active = bool(ext_opp_mgr is not None and args.pool_fraction > 0.0 and opp_nets is not None)
        collector = PipelinedPpoCollector(
            envs_per_pool=args.envs_per_pool,
            base_seed=args.seed,
            num_threads=args.threads,
            encoder_version=args.encoder_version,
            privileged=True,
            pool_fraction=args.pool_fraction,
            max_decisions=args.max_decisions,
            device=device,
            init_pool_active=init_ext_active,
            num_pools=args.num_pools,
            map_pool=map_pool,
            opp_map_pool=opp_map_pool,
            opp_map_weights=(opp_map_pfsp_tracker.weights() if opp_map_pfsp_tracker is not None else init_opp_map_w),
            asym_selfplay_prob=args.asym_selfplay_prob,
            pack_len_align=args.pack_len_align,
            collect_inc_aux=collect_inc_aux,
            curriculum_p_drop1=(init_d1 if free5_curr_active else None),
            curriculum_p_first_upg=(init_f1 if free5_curr_active else None),
            curriculum_p_w2_1w=(init_w2 if free5_curr_active else 0.0),
            curriculum_mirror_sp=bool(args.free5_mirror_sp),
            emit_curriculum_meta=free5_curr_active,
            style_from_forbid_build=bool(args.style_from_forbid_build),
        )
        last_free5_curr = (list(init_d1), list(init_f1), float(init_w2))

        n_params = sum(p.numel() for p in model.parameters())
        map_desc = map_pool[0] if len(map_pool) == 1 else f"{len(map_pool)}maps(fixed_bid={model.fixed_board_id})"
        print(
            f"[ROUTE1-PPO INIT] params={n_params:,} | enc=v{args.encoder_version} | maps={map_desc} | "
            f"envs={args.num_pools}x{args.envs_per_pool}x{args.horizon}={max_steps:,}/upd | "
            f"mb={args.minibatch_size} ep={args.epochs}(vep={args.value_epochs},vlrm={args.val_lr_mult:.2f},tkl={args.target_kl:.3f}) | "
            f"pk_align={args.pack_len_align} comp_opts={args.compile_score_opts} "
            f"obs_v={train_obs_value}(dw={args.obs_distill_weight:.2f}) "
            f"inc_aux={collect_inc_aux}(w={eff_inc_w_coef:.2f},o={eff_inc_o_coef:.2f},p={eff_inc_p_coef:.2f}) "
            f"forbid={list(model.forbid_upgrade_actions)}(uow1w={model.forbid_uow_upgrade_at_1w}) | "
            f"surr={args.surrogate} | buf_vram={rollout_buf.vram_mb():.0f}MB | MemAvail={mem_gib:.2f}GiB",
            flush=True,
        )

        metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        mmd_magnet_net: FastArkNovaPPONet | None = None
        if args.mmd_magnet_ckpt.strip() and (float(args.mmd_coef_start) > 0.0 or float(args.mmd_coef_end) > 0.0):
            mmd_magnet_net = load_mmd_magnet_net(
                args.mmd_magnet_ckpt.strip(), device, fixed_board_id=model.fixed_board_id
            )
            mmd_magnet_net.first_upg_mask_worker = bool(getattr(model, "first_upg_mask_worker", True))
            print(
                f"[T1-5 MMD MAGNET] Loaded frozen unmasked magnet from {args.mmd_magnet_ckpt} "
                f"(mmd_coef={args.mmd_coef_start}->{args.mmd_coef_end})",
                flush=True,
            )
        if args.log_plasticity:
            plast0 = compute_plasticity_diagnostics(model)
            print(f"[T1-6 PLASTICITY@u=0] {json.dumps(plast0)}", flush=True)
            metrics_f.write(
                json.dumps({"plasticity": plast0, "update": update_idx, "decisions": total_dec}) + "\n"
            )
            metrics_f.flush()
        next_save_dec = (
            int(((total_dec // int(args.save_every_m * 1e6)) + 1) * args.save_every_m * 1e6)
            if args.save_every_m > 0.0
            else (1 << 60)
        )
        next_mile_dec = (
            int(((total_dec // int(args.pool_milestone_every_m * 1e6)) + 1) * args.pool_milestone_every_m * 1e6)
            if args.pool_milestone_every_m > 0.0
            else (1 << 60)
        )
        if ext_opp_mgr is not None and args.pool_fraction > 0.0 and opp_nets is not None:
            collector.set_pool_fraction(args.pool_fraction)
            ext_opp_mgr.apply_initial(opp_nets, collector._pool_fracs, device)
            if args.compile_opp and device.type == "cuda":
                for p_i, onet in enumerate(opp_nets):
                    if onet is not None and p_i < len(collector._pool_fracs) and collector._pool_fracs[p_i] > 0.0:
                        _compile_net_submodules(
                            onet,
                            compile_set_blocks=args.compile_set_blocks,
                            compile_hex_gnn=args.compile_hex_gnn,
                            compile_trunks=args.compile_trunks,
                            compile_score_opts=args.compile_score_opts,
                            include_value_trunk=False,
                        )
            print(
                f"[EXT-OPP INIT] mode={'ladder' if ext_opp_mgr.is_ladder else 'fixed'} "
                f"stage={ext_opp_mgr.current_label} pool_fracs={collector._pool_fracs} "
                f"opp_maps={len(opp_map_pool)}(pfsp={args.opp_map_pfsp}) compile_opp={args.compile_opp}",
                flush=True,
            )
        elif args.compile_opp and device.type == "cuda" and opp_net is not None:
            _compile_net_submodules(
                opp_net,
                compile_set_blocks=args.compile_set_blocks,
                compile_hex_gnn=args.compile_hex_gnn,
                compile_trunks=args.compile_trunks,
                compile_score_opts=args.compile_score_opts,
                include_value_trunk=False,
            )

        next_eval_dec = (
            int(((total_dec // int(args.eval_every_m * 1e6)) + 1) * args.eval_every_m * 1e6)
            if args.eval_every_m > 0.0
            else (1 << 60)
        )
        next_ladder_eval_dec = (
            int(((total_dec // int(args.opp_ladder_eval_every_m * 1e6)) + 1) * args.opp_ladder_eval_every_m * 1e6)
            if (ext_opp_mgr is not None and ext_opp_mgr.is_ladder and args.opp_ladder_eval_every_m > 0.0)
            else (1 << 60)
        )
        pending_milestones: list[tuple[int, str]] = []
        if args.save_milestones_m.strip():
            for tok in args.save_milestones_m.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                val_m = float(tok)
                thr = int(round(val_m * 1e6))
                if thr > total_dec:
                    lbl = str(int(round(val_m))) if abs(val_m - round(val_m)) < 1e-6 else tok
                    pending_milestones.append((thr, lbl))
            pending_milestones.sort(key=lambda x: x[0])

        t_session_start = time.perf_counter()
        dec_session_start = total_dec
        win_t0 = t_session_start
        win_dec0 = total_dec
        updates_since_rotate = args.pool_wr_grace_updates
        audits_accum: list[dict[str, Any]] = []
        trunc_accum = 0
        delayed_accum = 0
        spon2_free_picks_accum = 0
        spon2_free_total_accum = 0
        spon2_forced_accum = 0
        uow_w1_worker_picks_accum = 0
        uow_w1_total_accum = 0
        spon2_rng = np.random.default_rng(args.seed + 7919)
        ladder_wr_win: deque[tuple[float, int]] = deque(maxlen=max(1, int(args.opp_ladder_demote_updates)))
        inc_aux_pol_detach_dec = int(round(max(0.0, float(args.inc_aux_pol_detach_m)) * 1e6))
        inc_aux_boot_warmup_dec = int(round(max(0.0, float(args.inc_aux_boot_warmup_m)) * 1e6))

        try:
            while total_dec < args.total_decisions:
                if update_idx > 0 and update_idx % 200 == 0:
                    gc.collect()
                if update_idx % 20 == 0 and mem_available_gib() < 4.0:
                    gc.collect()
                    if mem_available_gib() < 4.0:
                        save_ppo_checkpoint(
                            run_dir / "latest.pt",
                            model,
                            ema=ema,
                            optimizer=optimizer,
                            meta={
                                "update": update_idx,
                                "total_decisions": total_dec,
                                "mem_abort": True,
                                "ladder_idx": (ext_opp_mgr.ladder_idx if ext_opp_mgr is not None else 0),
                            },
                        )
                        raise RuntimeError(f"Aborting (saved latest.pt): MemAvailable dropped below 4.0 GiB ({mem_available_gib():.2f} GiB)!")

                # Enable/rotate opponent: ExternalOpponentManager OR mainline K=1 PFSP league
                if ext_opp_mgr is not None:
                    if (
                        args.pool_fraction > 0.0
                        and opp_nets is not None
                        and updates_since_rotate >= args.pool_rotate_every
                    ):
                        if ext_opp_mgr.maybe_rotate(opp_nets, collector._pool_fracs, device):
                            updates_since_rotate = 0
                elif (
                    args.pool_fraction > 0.0
                    and opp_net is not None
                    and total_dec >= args.pool_start_decisions
                    and league.size > 0
                ):
                    if collector.active_pool_frac == 0.0:
                        league.sample_and_load_opponent(opp_net, device)
                        collector.set_pool_fraction(args.pool_fraction)
                        updates_since_rotate = 0
                    elif updates_since_rotate >= args.pool_rotate_every or league.active_is_dominated:
                        league.sample_and_load_opponent(opp_net, device)
                        updates_since_rotate = 0

                cur_lr = lr_schedule(
                    total_dec,
                    update_idx,
                    lr_max=args.lr,
                    lr_min=args.lr_min,
                    warmup_updates=args.lr_warmup_updates,
                    total_decisions=args.schedule_decisions,
                    decay_start_frac=args.lr_decay_start,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
                cur_ent = linear_schedule(total_dec, args.ent_start, args.ent_end, args.schedule_decisions)
                if args.margin_reward_end >= 0.0:
                    s_dec = args.margin_anneal_start_m * 1e6
                    e_dec = max(s_dec + 1.0, args.margin_anneal_end_m * 1e6)
                    if total_dec <= s_dec:
                        cur_mgn_coef = float(args.margin_reward_coef)
                    elif total_dec >= e_dec:
                        cur_mgn_coef = float(args.margin_reward_end)
                    else:
                        frac_m = (float(total_dec) - s_dec) / (e_dec - s_dec)
                        cur_mgn_coef = float(args.margin_reward_coef) + frac_m * (
                            float(args.margin_reward_end) - float(args.margin_reward_coef)
                        )
                else:
                    cur_mgn_coef = float(args.margin_reward_coef)

                if args.win_speed_coef > 0.0 and args.win_speed_end >= 0.0:
                    ws_s = args.win_speed_anneal_start_m * 1e6
                    ws_e = max(ws_s + 1.0, args.win_speed_anneal_end_m * 1e6)
                    if total_dec <= ws_s:
                        cur_win_speed = float(args.win_speed_coef)
                    elif total_dec >= ws_e:
                        cur_win_speed = float(args.win_speed_end)
                    else:
                        frac_ws = (float(total_dec) - ws_s) / (ws_e - ws_s)
                        cur_win_speed = float(args.win_speed_coef) + frac_ws * (
                            float(args.win_speed_end) - float(args.win_speed_coef)
                        )
                else:
                    cur_win_speed = max(0.0, float(args.win_speed_coef))

                cur_aux_boot_w = (
                    float(args.aux_boot_weight)
                    if (args.aux_boot_weight > 0.0 and total_dec >= int(round(args.aux_boot_warmup_m * 1e6)))
                    else 0.0
                )
                cur_inc_boot_w = (
                    float(args.inc_aux_boot_weight)
                    if (collect_inc_aux and args.inc_aux_boot_weight > 0.0 and total_dec >= inc_aux_boot_warmup_dec)
                    else 0.0
                )
                cur_detach_inc_pol = bool(total_dec < inc_aux_pol_detach_dec)
                cur_mmd_coef = (
                    linear_schedule(total_dec, args.mmd_coef_start, args.mmd_coef_end, args.schedule_decisions)
                    if (mmd_magnet_net is not None and (args.mmd_coef_start > 0.0 or args.mmd_coef_end > 0.0))
                    else 0.0
                )
                if free5_curr_active and (update_idx % 10 == 0):
                    cur_d1, cur_f1, cur_w2 = compute_free5_curriculum_probs(
                        total_dec,
                        free5_d1_start,
                        free5_d1_end,
                        free5_f1_start,
                        free5_f1_end,
                        p_w2_start=free5_w2_start,
                        p_w2_end=free5_w2_end,
                        anneal_start_m=args.free5_anneal_start_m,
                        anneal_end_m=args.free5_anneal_m,
                    )
                    if (
                        any(abs(a - b) > 1e-6 for a, b in zip(cur_d1 + cur_f1, last_free5_curr[0] + last_free5_curr[1]))
                        or abs(float(cur_w2) - float(last_free5_curr[2])) > 1e-6
                    ):
                        collector.set_upgrade_curriculum(cur_d1, cur_f1, cur_w2, immediate=False)
                        last_free5_curr = (list(cur_d1), list(cur_f1), float(cur_w2))
                if args.bcat_rkl_coef > 0.0:
                    rs_dec = args.bcat_rkl_anneal_start_m * 1e6
                    re_dec = max(rs_dec + 1.0, args.bcat_rkl_anneal_end_m * 1e6)
                    if total_dec <= rs_dec:
                        cur_bcat_rkl = float(args.bcat_rkl_coef)
                    elif total_dec >= re_dec:
                        cur_bcat_rkl = 0.0
                    else:
                        cur_bcat_rkl = float(args.bcat_rkl_coef) * (1.0 - (float(total_dec) - rs_dec) / (re_dec - rs_dec))
                else:
                    cur_bcat_rkl = 0.0
                if args.upg_rkl_coef > 0.0:
                    urs_dec = args.upg_rkl_anneal_start_m * 1e6
                    ure_dec = max(urs_dec + 1.0, args.upg_rkl_anneal_end_m * 1e6)
                    if total_dec <= urs_dec:
                        cur_upg_rkl = float(args.upg_rkl_coef)
                    elif total_dec >= ure_dec:
                        cur_upg_rkl = 0.0
                    else:
                        cur_upg_rkl = float(args.upg_rkl_coef) * (1.0 - (float(total_dec) - urs_dec) / (ure_dec - urs_dec))
                else:
                    cur_upg_rkl = 0.0
                if args.spon2_force_prob > 0.0:
                    sf_s = args.spon2_force_anneal_start_m * 1e6
                    sf_e = max(sf_s + 1.0, args.spon2_force_anneal_end_m * 1e6)
                    if total_dec <= sf_s:
                        cur_spon2_force = float(args.spon2_force_prob)
                    elif total_dec >= sf_e:
                        cur_spon2_force = 0.0
                    else:
                        cur_spon2_force = float(args.spon2_force_prob) * (1.0 - (float(total_dec) - sf_s) / (sf_e - sf_s))
                else:
                    cur_spon2_force = 0.0
                if args.upgrade_ent_end >= 0.0:
                    ue_s = args.upgrade_ent_anneal_start_m * 1e6
                    ue_e = max(ue_s + 1.0, args.upgrade_ent_anneal_end_m * 1e6)
                    if total_dec <= ue_s:
                        cur_upg_ent = float(args.upgrade_ent_mult)
                    elif total_dec >= ue_e:
                        cur_upg_ent = float(args.upgrade_ent_end)
                    else:
                        frac_ue = (float(total_dec) - ue_s) / (ue_e - ue_s)
                        cur_upg_ent = float(args.upgrade_ent_mult) + frac_ue * (
                            float(args.upgrade_ent_end) - float(args.upgrade_ent_mult)
                        )
                else:
                    cur_upg_ent = float(args.upgrade_ent_mult)
                t_upd0 = time.perf_counter()
                r_stats = collector.collect_rollout(
                    rollout_buf,
                    model,
                    (opp_nets if ext_opp_mgr is not None else opp_net),
                    horizon=args.horizon,
                    use_bf16=use_bf16,
                    gamma=args.gamma,
                    lam=args.lam,
                    turn_gae=(not args.no_turn_gae),
                    margin_reward_coef=cur_mgn_coef,
                    collect_aux=args.use_aux_heads,
                    aux_boot_weight=cur_aux_boot_w,
                    aux_target_net=(ema.ema if (args.aux_boot_ema and cur_aux_boot_w > 0.0) else None),
                    collect_inc_aux=collect_inc_aux,
                    inc_aux_boot_weight=cur_inc_boot_w,
                    inc_aux_target_net=(ema.ema if cur_inc_boot_w > 0.0 else None),
                    win_speed_coef=cur_win_speed,
                    win_speed_ref_turns=args.win_speed_ref_turns,
                    win_speed_scale_turns=args.win_speed_scale_turns,
                    win_speed_mode=args.win_speed_mode,
                    spon2_force_prob=cur_spon2_force,
                    spon2_rng=spon2_rng,
                    track_spon2=(args.spon2_force_prob > 0.0),
                )
                u_stats = ppo_update(
                    model,
                    optimizer,
                    rollout_buf,
                    rng,
                    epochs=args.epochs,
                    minibatch_size=args.minibatch_size,
                    surrogate=args.surrogate,
                    clip_eps=args.clip_eps,
                    dual_clip=args.dual_clip,
                    target_kl=args.target_kl,
                    ent_coef=cur_ent,
                    build_ent_scale=args.build_ent_scale,
                    upgrade_ent_mult=cur_upg_ent,
                    val_coef=args.val_coef,
                    mgn_coef=args.mgn_coef,
                    obs_val_coef=eff_obs_val_coef,
                    aux_coef=args.aux_coef if args.use_aux_heads else 0.0,
                    max_grad_norm=args.max_grad_norm,
                    use_bf16=use_bf16,
                    value_epochs=args.value_epochs,
                    kl_check_every=args.kl_check_every,
                    bcat_rkl_coef=cur_bcat_rkl,
                    upg_rkl_coef=cur_upg_rkl,
                    logit_z_coef=args.logit_z_coef,
                    intra_logit_z_weight=args.intra_logit_z_weight,
                    obs_distill_weight=args.obs_distill_weight,
                    forced_pol_zero_steps=r_stats.get("spon2_forced_steps") or None,
                    inc_aux_world_coef=eff_inc_w_coef,
                    inc_aux_obs_coef=eff_inc_o_coef,
                    inc_aux_pol_coef=eff_inc_p_coef,
                    detach_inc_aux_pol=cur_detach_inc_pol,
                    clip_eps_high=args.clip_eps_high,
                    mmd_magnet_net=mmd_magnet_net,
                    mmd_coef=cur_mmd_coef,
                    kl_cov_coef=args.kl_cov_coef,
                    kl_cov_frac=args.kl_cov_frac,
                    kl_cov_strategic_only=args.kl_cov_strategic_only,
                    parseval_coef=args.parseval_coef,
                    style_from_forbid_build=bool(args.style_from_forbid_build),
                )
                ema.update(model)
                t_upd1 = time.perf_counter()

                update_idx += 1
                updates_since_rotate += 1
                total_dec += int(r_stats["n_decisions"])
                trunc_accum += int(r_stats["n_trunc"])
                delayed_accum += int(r_stats["delayed_patched"])
                spon2_free_picks_accum += int(r_stats.get("spon2_free_picks", 0))
                spon2_free_total_accum += int(r_stats.get("spon2_free_total", 0))
                spon2_forced_accum += len(r_stats.get("spon2_forced_steps") or ())
                uow_w1_worker_picks_accum += int(r_stats.get("uow_w1_free_worker_picks", 0))
                uow_w1_total_accum += int(r_stats.get("uow_w1_free_total", 0))

                audits = collector.drain_audits()
                audits_accum.extend(audits)
                if audits and opp_map_pfsp_tracker is not None:
                    opp_map_pfsp_tracker.update(audits)
                    if update_idx % 20 == 0:
                        collector.set_opp_map_weights(opp_map_pfsp_tracker.weights())
                if ext_opp_mgr is not None:
                    # Pitfall #3 `<32%` WR sliding circuit breaker for ladder climb!
                    if (
                        ext_opp_mgr.can_demote
                        and float(args.opp_ladder_demote_wr) > 0.0
                        and opp_nets is not None
                        and updates_since_rotate > args.pool_wr_grace_updates
                    ):
                        aud_step = _summarize_audits(audits)
                        ladder_wr_win.append(
                            (float(aud_step.get("vs_opp_wins", 0.0)), int(aud_step.get("vs_opp_games", 0)))
                        )
                        if len(ladder_wr_win) >= max(1, int(args.opp_ladder_demote_updates)):
                            tot_g = sum(g for _, g in ladder_wr_win)
                            tot_w = sum(w for w, _ in ladder_wr_win)
                            if tot_g >= int(args.opp_ladder_demote_min_games):
                                cur_wr = tot_w / float(tot_g)
                                if cur_wr < float(args.opp_ladder_demote_wr):
                                    prev_lbl = ext_opp_mgr.current_label
                                    if ext_opp_mgr.demote(opp_nets, collector._pool_fracs, device):
                                        ladder_wr_win.clear()
                                        updates_since_rotate = 0
                                        print(
                                            f"  [CIRCUIT-BREAKER@{total_dec/1e6:.2f}M] Sliding VsOpp WR={cur_wr*100:.1f}% "
                                            f"({tot_w:.1f}/{tot_g}) < {args.opp_ladder_demote_wr*100:.1f}% over "
                                            f"{args.opp_ladder_demote_updates} updates -> DEMOTED {prev_lbl} -> {ext_opp_mgr.current_label}!",
                                            flush=True,
                                        )
                                        metrics_f.write(
                                            json.dumps(
                                                {
                                                    "ladder_demote": True,
                                                    "prev_boss": prev_lbl,
                                                    "next_boss": ext_opp_mgr.current_label,
                                                    "sliding_wr": round(cur_wr, 4),
                                                    "sliding_games": tot_g,
                                                    "decisions": total_dec,
                                                    "update": update_idx,
                                                }
                                            )
                                            + "\n"
                                        )
                                        metrics_f.flush()
                else:
                    if updates_since_rotate > args.pool_wr_grace_updates:
                        aud_step = _summarize_audits(audits)
                        if aud_step.get("vs_opp_games", 0) > 0:
                            league.record_vs_active(aud_step["vs_opp_wins"], aud_step["vs_opp_games"])

                    # Only ingest PFSP snapshots once training reaches `pool_start_decisions`
                    # so early random-era policies NEVER pollute the opponent pool (#49)!
                    if args.pool_fraction > 0.0 and total_dec >= args.pool_start_decisions:
                        if league.size == 0 or (update_idx % args.pool_snap_every == 0):
                            league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
                    if args.pool_fraction > 0.0 and total_dec >= next_mile_dec and total_dec >= args.pool_start_decisions:
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                        next_mile_dec += int(args.pool_milestone_every_m * 1e6)

                upd_dt = max(1e-6, t_upd1 - t_upd0)
                upd_decs = float(r_stats["n_decisions"]) / upd_dt

                if update_idx % args.log_every == 0 or update_idx == 1:
                    aud_sum = _summarize_audits(audits_accum)
                    audits_accum.clear()
                    win_dt = max(1e-6, t_upd1 - win_t0)
                    win_decs = float(total_dec - win_dec0) / win_dt
                    tot_dt = max(1e-6, t_upd1 - t_session_start)
                    tot_decs = float(total_dec - dec_session_start) / tot_dt
                    row = {
                        "update": update_idx,
                        "decisions": total_dec,
                        "dec_s_upd": round(upd_decs, 1),
                        "dec_s_win": round(win_decs, 1),
                        "dec_s_e2e": round(tot_decs, 1),
                        "rollout_s": round(r_stats["rollout_s"], 4),
                        "gae_s": round(r_stats["gae_s"], 4),
                        "train_s": round(u_stats["train_s"], 4),
                        "avg_opts": round(r_stats["avg_opts"], 2),
                        "lr": cur_lr,
                        "ent_coef": cur_ent,
                        "mgn_coef": round(cur_mgn_coef, 4),
                        "win_speed_coef": round(cur_win_speed, 4),
                        "spon2_force_prob": round(cur_spon2_force, 4),
                        "spon2_free_rate": round(spon2_free_picks_accum / max(1, spon2_free_total_accum), 4) if spon2_free_total_accum > 0 else -1.0,
                        "spon2_forced_cnt": spon2_forced_accum,
                        "upgrade_ent_mult": round(cur_upg_ent, 3),
                        "ladder_stage": (ext_opp_mgr.current_label if ext_opp_mgr is not None else ""),
                        "bcat_rkl_coef": round(cur_bcat_rkl, 5),
                        "upg_rkl_coef": round(cur_upg_rkl, 5),
                        "loss_upg_rkl": round(u_stats["loss_upg_rkl"], 5),
                        "logit_z_coef": round(float(args.logit_z_coef), 6),
                        "logit_z": round(u_stats["logit_z"], 4),
                        "loss_pol": round(u_stats["loss_pol"], 5),
                        "loss_val": round(u_stats["loss_val"], 4),
                        "loss_mgn": round(u_stats["loss_mgn"], 4),
                        "loss_obs_val": round(u_stats["loss_obs_val"], 4),
                        "loss_obs_mgn": round(u_stats["loss_obs_mgn"], 4),
                        "loss_inc_world": round(u_stats["loss_inc_world"], 4),
                        "loss_inc_obs": round(u_stats["loss_inc_obs"], 4),
                        "loss_inc_pol": round(u_stats["loss_inc_pol"], 4),
                        "inc_aux_cov": round(r_stats.get("inc_aux_cov", 0.0), 4),
                        "mmd_coef": round(cur_mmd_coef, 6),
                        "loss_mmd_k3": round(u_stats["loss_mmd_k3"], 5),
                        "loss_kl_cov": round(u_stats["loss_kl_cov"], 5),
                        "loss_parseval": round(u_stats["loss_parseval"], 6),
                        "grad_steps": int(u_stats["grad_steps"]),
                        "val_grad_steps": int(u_stats["val_grad_steps"]),
                        "ev_win": round(r_stats["ev_win"], 4),
                        "ev_mgn": round(r_stats["ev_mgn"], 4),
                        "aux_cov": round(r_stats.get("aux_cov", 0.0), 4),
                        "grad_norm": round(u_stats["grad_norm"], 3),
                        "grad_norm_val": round(u_stats["grad_norm_val"], 3),
                        "ent": round(u_stats["entropy"], 4),
                        "bcat_ent": round(u_stats["bcat_ent"], 4),
                        "kl": round(u_stats["approx_kl"], 5),
                        "clip": round(u_stats["clip_frac"], 4),
                        "kl_stopped": int(u_stats["kl_stopped"]),
                        "n_trunc": trunc_accum,
                        "delayed_patched": delayed_accum,
                        "pool_sz": league.size,
                        "vp_skip": round(float(model.vp_skip.clamp_min(0.0).item()), 4) if model.vp_skip is not None else 0.0,
                        "free5_drop1_sum": round(float(sum(last_free5_curr[0])), 4) if free5_curr_active else 0.0,
                        "free5_first_sum": round(float(sum(last_free5_curr[1])), 4) if free5_curr_active else 0.0,
                        "free5_w2_prob": round(float(last_free5_curr[2]), 4) if free5_curr_active else 0.0,
                        "uow_w1_worker_rate": (
                            round(uow_w1_worker_picks_accum / max(1, uow_w1_total_accum), 4)
                            if uow_w1_total_accum > 0
                            else -1.0
                        ),
                        "audit": aud_sum,
                    }
                    _sp2_str = ""
                    if args.spon2_force_prob > 0.0:
                        _fr_pct = 100.0 * spon2_free_picks_accum / max(1, spon2_free_total_accum)
                        _sp2_str = f" [sp2 pf={cur_spon2_force:.3f} uem={cur_upg_ent:.2f} free={_fr_pct:.1f}%({spon2_free_picks_accum}/{spon2_free_total_accum})]"
                    trunc_accum = 0
                    delayed_accum = 0
                    spon2_free_picks_accum = 0
                    spon2_free_total_accum = 0
                    spon2_forced_accum = 0
                    uow_w1_worker_picks_accum = 0
                    uow_w1_total_accum = 0
                    metrics_f.write(json.dumps(row) + "\n")
                    metrics_f.flush()
                    aud_str = ""
                    if "avg_vp" in aud_sum:
                        opp_wr_s = ""
                        if ext_opp_mgr is not None and aud_sum.get("vs_opp_games", 0) > 0:
                            owr = 100.0 * aud_sum["vs_opp_wins"] / aud_sum["vs_opp_games"]
                            om_s = f" {opp_map_pfsp_tracker.summary_str()}" if opp_map_pfsp_tracker is not None else ""
                            opp_wr_s = f" [{ext_opp_mgr.current_label} WR={owr:.1f}% ws={cur_win_speed:.3f}{om_s}]"
                        aud_str = (
                            f" | VP={aud_sum['avg_vp']:.1f} T={aud_sum['avg_turns']:.1f} "
                            f"Pav={aud_sum['pav']:.1f}({aud_sum['pav_share']*100:.0f}%) "
                            f"SponII={aud_sum['up_sponsors']*100:.0f}% Enc={aud_sum['enc1_5']}{opp_wr_s}{_sp2_str}"
                        )
                    obs_str = f" lvo={u_stats['loss_obs_val']:.3f}/{u_stats['loss_obs_mgn']:.3f}" if train_obs_value else ""
                    inc_str = (
                        f" linc={u_stats['loss_inc_world']:.3f}/{u_stats['loss_inc_obs']:.3f}/{u_stats['loss_inc_pol']:.3f}"
                        if collect_inc_aux
                        else ""
                    )
                    ep_str = (
                        f" gs={int(u_stats['grad_steps'])}/{int(u_stats['val_grad_steps'])}"
                        f"{'(KL!)' if u_stats['kl_stopped'] > 0.5 else ''}"
                        if args.epochs > 1
                        else ""
                    )
                    print(
                        f"u={update_idx:5d} dec={total_dec/1e6:6.2f}M | "
                        f"e2e={win_decs:7,.0f} dec/s (roll={r_stats['rollout_s']*1e3:5.1f}ms "
                        f"gae={r_stats['gae_s']*1e3:4.1f}ms trn={u_stats['train_s']*1e3:5.1f}ms) | "
                        f"lp={u_stats['loss_pol']:+.4f} lv={u_stats['loss_val']:.3f}(ev={r_stats['ev_win']:+.2f}) "
                        f"lm={u_stats['loss_mgn']:.3f}(ev={r_stats['ev_mgn']:+.2f}){obs_str}{inc_str} "
                        f"gn={u_stats['grad_norm']:.2f}/{u_stats['grad_norm_val']:.2f} "
                        f"ent={u_stats['entropy']:.3f}(bc={u_stats['bcat_ent']:.2f},z={u_stats['logit_z']:.2f}) "
                        f"kl={u_stats['approx_kl']:.4f}{ep_str}{aud_str}",
                        flush=True,
                    )
                    win_t0 = t_upd1
                    win_dec0 = total_dec

                if args.log_plasticity and (update_idx == 1 or update_idx % 50 == 0):
                    # Live weight norms on `model` (zero hooks, zero compiled-trunk guard churn!) +
                    # hooked SiLU negative-tail activity strictly on uncompiled `ema.ema` (<2ms).
                    plast_d = compute_plasticity_diagnostics(model)
                    n_pl = min(256, int(rollout_buf.cur_steps))
                    if n_pl > 0:
                        pl_pk = max(1, int(rollout_buf.pack_len_cpu[:n_pl].max()))
                        pl_batch: dict[str, torch.Tensor] = {
                            "scalars": rollout_buf.scalars[:n_pl],
                            "context": rollout_buf.context[:n_pl],
                            "packed_card_ids": rollout_buf.packed_card_ids[:n_pl, :pl_pk],
                            "packed_set_extras": rollout_buf.packed_set_extras[:n_pl, :pl_pk],
                            "packed_slot_kind": rollout_buf.packed_slot_kind[:n_pl, :pl_pk],
                            "maps_dyn": rollout_buf.maps_dyn[:n_pl],
                            "maps_bid": rollout_buf.maps_bid[:n_pl],
                        }
                        if rollout_buf.privileged and rollout_buf.priv_sets is not None:
                            assert rollout_buf.priv_positions is not None and rollout_buf.priv_scalars is not None
                            pl_batch["priv_sets"] = rollout_buf.priv_sets[:n_pl]
                            pl_batch["priv_positions"] = rollout_buf.priv_positions[:n_pl]
                            pl_batch["priv_scalars"] = rollout_buf.priv_scalars[:n_pl]
                        plast_d.update(
                            compute_plasticity_diagnostics(
                                ema.ema,
                                sample_batch=pl_batch,
                                pack_len=pl_pk,
                                trunk_names=(),
                                use_bf16=use_bf16,
                            )
                        )
                    metrics_f.write(
                        json.dumps({"plasticity": plast_d, "update": update_idx, "decisions": total_dec}) + "\n"
                    )
                    metrics_f.flush()

                while pending_milestones and total_dec >= pending_milestones[0][0]:
                    _thr, lbl = pending_milestones.pop(0)
                    meta = {
                        "update": update_idx,
                        "total_decisions": total_dec,
                        "margin_reward_coef": cur_mgn_coef,
                        "win_speed_coef": cur_win_speed,
                        "ladder_idx": (ext_opp_mgr.ladder_idx if ext_opp_mgr is not None else 0),
                    }
                    save_ppo_checkpoint(
                        run_dir / f"ema_{lbl}M.pt",
                        model,
                        ema=ema,
                        optimizer=None,
                        meta=meta,
                        strip_curr_film=bool(args.strip_curr_film_on_save),
                    )
                    save_ppo_checkpoint(run_dir / "latest.pt", model, ema=ema, optimizer=optimizer, meta=meta)

                if total_dec >= next_save_dec:
                    tag_m = int(round(total_dec / 1e6))
                    meta = {
                        "update": update_idx,
                        "total_decisions": total_dec,
                        "margin_reward_coef": cur_mgn_coef,
                        "win_speed_coef": cur_win_speed,
                        "ladder_idx": (ext_opp_mgr.ladder_idx if ext_opp_mgr is not None else 0),
                    }
                    save_ppo_checkpoint(
                        run_dir / f"ema_{tag_m}M.pt",
                        model,
                        ema=ema,
                        optimizer=None,
                        meta=meta,
                        strip_curr_film=bool(args.strip_curr_film_on_save),
                    )
                    save_ppo_checkpoint(run_dir / "latest.pt", model, ema=ema, optimizer=optimizer, meta=meta)
                    next_save_dec += int(args.save_every_m * 1e6)

                if (
                    ext_opp_mgr is not None
                    and ext_opp_mgr.is_ladder
                    and opp_nets is not None
                    and opp_nets[0] is not None
                    and total_dec >= next_ladder_eval_dec
                ):
                    cur_boss_lbl = ext_opp_mgr.current_label
                    ev_l = eval_rust_h2h(
                        ema.ema,
                        "ppo",
                        opp_nets[0],
                        "ppo",
                        device,
                        n_deals=args.opp_ladder_eval_deals,
                        seed_base=args.dev_seed_base,
                        use_bf16=use_bf16,
                        num_threads=args.threads,
                        map_pool=map_pool,
                    )
                    promoted = False
                    if (
                        ext_opp_mgr.can_promote
                        and ev_l["win_rate"] >= float(args.opp_ladder_promote_wr)
                        and ev_l["paired_vp"] > 0.0
                    ):
                        promoted = ext_opp_mgr.promote(opp_nets, collector._pool_fracs, device)
                        ladder_wr_win.clear()
                        updates_since_rotate = 0
                    tag_p = f" -> PROMOTED to {ext_opp_mgr.current_label}!" if promoted else " (stay)"
                    print(
                        "  " + format_eval_line(f"LADDER@{total_dec/1e6:.1f}M vs {cur_boss_lbl}", ev_l) + tag_p,
                        flush=True,
                    )
                    metrics_f.write(
                        json.dumps(
                            {
                                "ladder_eval": ev_l,
                                "boss": cur_boss_lbl,
                                "promoted": promoted,
                                "next_boss": ext_opp_mgr.current_label,
                                "decisions": total_dec,
                                "update": update_idx,
                            }
                        )
                        + "\n"
                    )
                    metrics_f.flush()
                    if promoted:
                        save_ppo_checkpoint(
                            run_dir / "latest.pt",
                            model,
                            ema=ema,
                            optimizer=optimizer,
                            meta={
                                "update": update_idx,
                                "total_decisions": total_dec,
                                "margin_reward_coef": cur_mgn_coef,
                                "win_speed_coef": cur_win_speed,
                                "ladder_idx": ext_opp_mgr.ladder_idx,
                            },
                        )
                    next_ladder_eval_dec += int(args.opp_ladder_eval_every_m * 1e6)
                    win_t0 = time.perf_counter()
                    win_dec0 = total_dec

                if total_dec >= next_eval_dec:
                    ev = eval_vs_rung(
                        ema.ema,
                        "ppo",
                        args.eval_rung,
                        device,
                        n_deals=args.eval_deals,
                        seed_base=args.dev_seed_base,
                        use_bf16=use_bf16,
                        num_threads=args.threads,
                    )
                    print("  " + format_eval_line(f"DEV@{total_dec/1e6:.1f}M vs {args.eval_rung}", ev), flush=True)
                    metrics_f.write(json.dumps({"eval": ev, "decisions": total_dec, "update": update_idx}) + "\n")
                    metrics_f.flush()
                    next_eval_dec += int(args.eval_every_m * 1e6)
                    # Reset throughput window after eval pause
                    win_t0 = time.perf_counter()
                    win_dec0 = total_dec

            save_ppo_checkpoint(
                run_dir / "final.pt",
                model,
                ema=ema,
                optimizer=None if args.strip_curr_film_on_save else optimizer,
                meta={"update": update_idx, "total_decisions": total_dec},
                strip_curr_film=bool(args.strip_curr_film_on_save),
            )
        finally:
            metrics_f.close()

    if device.type == "cuda":
        with gpu_heavy_lock(f"Route 1 PPO train {run_dir.name}", vram_est_gb=3.5):
            _train()
    else:
        _train()


if __name__ == "__main__":
    main()
