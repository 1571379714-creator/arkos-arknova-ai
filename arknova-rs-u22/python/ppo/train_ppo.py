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
import copy
import gc
import inspect
import json
import math
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-universal-audit-20261230",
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
from arknova.rl import encode
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import (
    GpuRolloutBuffer,
    GpuStagingBuffer,
    PinnedStagingBuffer,
    StratifiedPFSPLeague,
    V21UGpuRolloutBuffer,
)
from python.ppo.eval_ladder import eval_rust_h2h, eval_vs_rung, format_eval_line
from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner
from python.ppo.gae import (
    apply_delayed_terminals,
    apply_opp_break_events,
    compute_turn_gae,
    compute_turn_gae_multiseat,
)
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    INC_AUX_DIM,
    ModelEMA,
    align_pack_len,
    apply_w2_1w_mask_to_logp,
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
WORD_WORKER_ID = int(encode.WORD_INDEX.get("worker", -1))


def compute_upg_rkl_loss(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    b: int,
    *,
    word_upg_id: int = WORD_UPGRADE_ID,
) -> torch.Tensor:
    """Conditional upgrade-only anti-extinction reverse-KL `E_B[RKL(U || pi_cond(.|U))]`.

    Algebraically guarantees `d/dz_worker === 0.0` & `d/dz_harbor === 0.0` on UpgradeOrWorker frames.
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
WORD_UPGRADE_ID = int(encode.WORD_INDEX.get("upgrade", -1))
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
            elif t in ("25maps", "all25"):
                out.extend(arknova_rs.all_supported_map_names())
            elif t == "orig8":
                out.extend([f"plan{i}" for i in range(1, 9)])
            elif t == "exp7":
                out.extend(["plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"])
            elif t == "all18":
                out.extend(list(ALL_10_MAPS) + [f"plan{i}" for i in range(1, 9)])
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
        map_weights: list[float] | None = None,
        opp_map_pool: list[str] | None = None,
        opp_map_weights: list[float] | None = None,
        asym_selfplay_prob: float = 0.0,
        pack_len_align: int = 16,
        collect_inc_aux: bool = False,
        max_seats: int = 2,
        player_count_probs: list[float] | None = None,
        ruleset_probs: list[float] | None = None,
        promo_probs: list[float] | None = None,
    ):
        assert num_pools in (1, 2), f"num_pools must be 1 or 2, got {num_pools}"
        self.num_pools = int(num_pools)
        self.envs_per_pool = int(envs_per_pool)
        self.total_envs = self.num_pools * self.envs_per_pool
        self.encoder_version = int(encoder_version)
        self.max_seats = int(max_seats)
        self.privileged = bool(privileged)
        self.pool_fraction = float(pool_fraction)
        self.device = device
        self.map_pool = list(map_pool) if map_pool else ["map0"]
        self.map_weights = list(map_weights) if map_weights else []
        self.opp_map_pool = list(opp_map_pool) if opp_map_pool else []
        self.opp_map_weights = list(opp_map_weights) if opp_map_weights else []
        self.asym_selfplay_prob = float(asym_selfplay_prob)
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        use_v18 = self.encoder_version >= 18
        init_frac = self.pool_fraction if init_pool_active else 0.0
        self._pool_fracs = self._compute_pool_fracs(init_frac)

        self.pools = [
            arknova_rs.PpoVecEnv(
                n_envs=self.envs_per_pool,
                base_seed=int(base_seed + p * 10007),
                num_threads=int(num_threads),
                v18_housing=use_v18,
                privileged=self.privileged,
                pool_fraction=self._pool_fracs[p],
                max_decisions=int(max_decisions),
                use_py_rng=False,
                map_pool=self.map_pool,
                opp_map_pool=(self.opp_map_pool if self.opp_map_pool else None),
                opp_map_weights=(self.opp_map_weights if self.opp_map_weights else None),
                asym_selfplay_prob=self.asym_selfplay_prob,
                map_weights=(self.map_weights if self.map_weights else None),
                collect_inc_aux=self.collect_inc_aux,
                max_seats=self.max_seats,
                player_count_probs=player_count_probs,
                ruleset_probs=ruleset_probs,
                promo_probs=promo_probs,
            )
            for p in range(self.num_pools)
        ]
        pin = device.type == "cuda"
        self.l_bufs = [
            PinnedStagingBuffer(
                self.envs_per_pool,
                encoder_version=self.encoder_version,
                max_seats=self.max_seats,
                privileged=self.privileged,
                pin_memory=pin,
            )
            for _ in range(self.num_pools)
        ]
        self.o_bufs = [
            PinnedStagingBuffer(
                self.envs_per_pool,
                encoder_version=self.encoder_version,
                max_seats=self.max_seats,
                privileged=False,  # Opponent policy NEVER needs priv_*!
                option_cap=max(4096, self.envs_per_pool * 24),
                pin_memory=pin,
            )
            for _ in range(self.num_pools)
        ]
        boot_cap = self.envs_per_pool * (4 if self.max_seats > 2 else 1)
        self.boot_buf = PinnedStagingBuffer(
            boot_cap,
            encoder_version=self.encoder_version,
            max_seats=self.max_seats,
            privileged=self.privileged,
            option_cap=64,  # bootstrap encoders skip options!
            pin_memory=pin,
        )
        # Pre-allocated reusable GPU staging buffers for zero-alloc opponent & bootstrap inference!
        self.o_gpu_stages = [
            GpuStagingBuffer(
                self.envs_per_pool,
                self.device,
                encoder_version=self.encoder_version,
                max_seats=self.max_seats,
                privileged=False,
                include_options=True,
                opt_cap=max(4096, self.envs_per_pool * 24),
                pack_len_align=self.pack_len_align,
            )
            for _ in range(self.num_pools)
        ]
        self.boot_gpu_stage = GpuStagingBuffer(
            boot_cap,
            self.device,
            encoder_version=self.encoder_version,
            max_seats=self.max_seats,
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
        rollout_graph_runner: CudaGraphRolloutRunner | None = None,
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | None = None,
        w2_1w_prob: float = 0.0,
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
            s0, s1, gpu_l = rollout_buf.stage_from_pinned(
                self.l_bufs[p], n=n_l, m=m_l, pack_len=pack_l
            )
            pk_l_eff = int(gpu_l["packed_card_ids"].shape[1])
            if rollout_graph_runner is not None:
                with torch.no_grad():
                    logp_l, v_win, v_mgn = rollout_graph_runner.forward_act(
                        gpu_l, pack_len=pk_l_eff, need_value=True
                    )
            else:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    logp_l, v_win, v_mgn = learner_net.forward_act(gpu_l, pack_len=pk_l_eff, need_value=True)
            if rollout_buf.w2_1w_mask is not None:
                if w2_1w_prob > 0.0:
                    eps_np = np.asarray(meta["episode_id"], dtype=np.uint64)[:n_l]
                    thr = int(round(max(0.0, min(1.0, float(w2_1w_prob))) * 10000.0))
                    # Deterministic per-episode subset so W2@1w stays consistent across the episode!
                    w2_np = (((eps_np * np.uint64(2654435761)) % np.uint64(10000)) < np.uint64(thr)).astype(np.uint8)
                    w2_t = torch.from_numpy(w2_np).to(self.device, non_blocking=is_cuda)
                    rollout_buf.w2_1w_mask[s0:s1].copy_(w2_t)
                    if bool(w2_np.any()):
                        logp_l = apply_w2_1w_mask_to_logp(
                            logp_l,
                            gpu_l["option_words"][:, 0],
                            gpu_l["owner"],
                            gpu_l["scalars"],
                            w2_t,
                            word_upg_id=WORD_UPGRADE_ID,
                            word_worker_id=WORD_WORKER_ID,
                        )
                else:
                    rollout_buf.w2_1w_mask[s0:s1].zero_()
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
            opp_cg = opp_graph_runners[p] if (opp_graph_runners is not None and p < len(opp_graph_runners)) else None
            if opp_cg is not None:
                with torch.no_grad():
                    logp_o, _, _ = opp_cg.forward_act(gpu_o, pack_len=pk_o_eff, need_value=False)
            else:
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
        win_speed_coef: float = 0.0,
        win_speed_ref_turns: float = 33.0,
        win_speed_scale_turns: float = 10.0,
        win_speed_mode: str = "zero_sum",
        spon2_force_prob: float = 0.0,
        spon2_rng: np.random.Generator | None = None,
        track_spon2: bool = False,
        collect_inc_aux: bool = False,
        inc_aux_boot_weight: float = 0.0,
        inc_aux_target_net: FastArkNovaPPONet | None = None,
        rollout_graph_runner: CudaGraphRolloutRunner | None = None,
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | None = None,
        w2_1w_prob: float = 0.0,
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

        def _commit_and_step(inflight: dict[str, Any]) -> None:
            nonlocal n_delayed_patched, n_delayed_ignored, spon2_free_picks, spon2_free_total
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
                    n_players_np=np.asarray(meta["n_players"], dtype=np.uint8) if "n_players" in meta else None,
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
                if "outcome_all" in step_meta:
                    rollout_buf.outcome_all_cpu[s0:s1] = np.asarray(step_meta["outcome_all"], dtype=np.float32)[:n_l]
                    rollout_buf.vp_margin_all_cpu[s0:s1] = np.asarray(step_meta["vp_margin_all"], dtype=np.float32)[:n_l]

                if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) and step_meta.get("final_aux"):
                    for local_i, fa in step_meta["final_aux"]:
                        rollout_buf.final_aux_by_idx[s0 + int(local_i)] = fa
                if (
                    collect_inc_aux
                    and rollout_buf.step_break_occ_cpu is not None
                    and "step_break_occ" in step_meta
                ):
                    assert (
                        rollout_buf.step_first_break_inc_cpu is not None
                        and rollout_buf.step_total_break_inc_cpu is not None
                        and rollout_buf.step_cur_stats_cpu is not None
                    )
                    sbo = np.asarray(step_meta["step_break_occ"], dtype=np.uint8)[:n_l]
                    sbi = np.asarray(step_meta["step_break_inc"], dtype=np.float32)[:n_l]
                    scs = np.asarray(step_meta["step_cur_stats"], dtype=np.int16)[:n_l]
                    rollout_buf.step_break_occ_cpu[s0:s1] = sbo
                    rollout_buf.step_first_break_inc_cpu[s0:s1] = sbi
                    rollout_buf.step_total_break_inc_cpu[s0:s1] = sbi
                    rollout_buf.step_cur_stats_cpu[s0:s1] = scs

                # Vectorized open-step pointer update (only needed when pool has VsOpponent slots!)
                if use_dual:
                    g_slots = l_slots + slot_off
                    ended = (d_arr[:n_l] != 0) | (tr_arr[:n_l] != 0)
                    last_learner_idx[g_slots] = np.where(ended, -1, np.arange(s0, s1, dtype=np.int32))
                    last_learner_ep[g_slots] = rollout_buf.episode_id_cpu[s0:s1]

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
                    final_aux_by_idx=rollout_buf.final_aux_by_idx if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) else None,
                    slot_offset=slot_off,
                )
                n_delayed_patched += pt
                n_delayed_ignored += ig
            ob_list = step_meta.get("opp_break_events")
            if (
                collect_inc_aux
                and ob_list
                and rollout_buf.step_break_occ_cpu is not None
                and rollout_buf.step_first_break_inc_cpu is not None
                and rollout_buf.step_total_break_inc_cpu is not None
            ):
                apply_opp_break_events(
                    ob_list,
                    last_learner_idx,
                    last_learner_ep,
                    step_break_occ=rollout_buf.step_break_occ_cpu,
                    step_first_break_inc=rollout_buf.step_first_break_inc_cpu,
                    step_total_break_inc=rollout_buf.step_total_break_inc_cpu,
                    slot_offset=slot_off,
                )

        # Ensure eval() during rollout (required by CudaGraphRolloutRunner & disables dropout cleanly)
        learner_net.eval()
        _sp_kw = dict(
            spon2_force_prob=spon2_force_prob,
            spon2_rng=spon2_rng,
            track_spon2=track_spon2,
            rollout_graph_runner=rollout_graph_runner,
            opp_graph_runners=opp_graph_runners,
            w2_1w_prob=w2_1w_prob,
        )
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

        is_cuda = self.device.type == "cuda"
        n_tot = rollout_buf.cur_steps
        if self.max_seats > 2:
            # Exact per-seat multi-seat bootstrap for Universal 2P/3P/4P (ZERO sign-flip bias!)
            # Real acting-state bootstrap ONLY (`encode_all_for_bootstrap_into`, 1 row/env, ZERO `synth_turn` OOD!)
            boot_v_win_seat = np.zeros((self.total_envs, 4), dtype=np.float32)
            boot_v_mgn_seat = np.zeros((self.total_envs, 4), dtype=np.float32)
            boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
            boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
            boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
            boot_ep = np.zeros(self.total_envs, dtype=np.uint64)
            for p in range(self.num_pools):
                off = p * self.envs_per_pool
                b_rows, b_pk, b_meta = self.pools[p].encode_all_for_bootstrap_into(self.boot_buf.rust_dict)
                gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                    self.boot_buf, n=b_rows, m=0, pack_len=b_pk, include_priv=self.privileged, include_options=False
                )
                vw_list = []
                vm_list = []
                chunk = 1024
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    for c0 in range(0, b_rows, chunk):
                        c1 = min(b_rows, c0 + chunk)
                        sub = {k: v[c0:c1] for k, v in gb.items()}
                        vw_c, vm_c = learner_net.forward_value(sub, pack_len=pk_b)
                        vw_list.append(vw_c.float().cpu().numpy())
                        vm_list.append(vm_c.float().cpu().numpy())
                vw_all = np.concatenate(vw_list, axis=0) if vw_list else np.empty((0,), dtype=np.float32)
                vm_all = np.concatenate(vm_list, axis=0) if vm_list else np.empty((0,), dtype=np.float32)
                b_act_p = np.asarray(b_meta["actor"], dtype=np.uint8)
                n_e = int(b_act_p.shape[0])
                slots_loc = np.arange(n_e, dtype=np.intp) + off
                boot_v_win_seat[slots_loc, b_act_p.astype(np.intp)] = vw_all
                boot_v_mgn_seat[slots_loc, b_act_p.astype(np.intp)] = vm_all
                boot_actor[off : off + n_e] = b_act_p
                boot_is_turn[off : off + n_e] = np.asarray(b_meta["is_turn"], dtype=np.uint8)
                boot_crossed_opp[off : off + n_e] = np.asarray(b_meta["crossed_opp_turn"], dtype=np.uint8)
                boot_ep[off : off + n_e] = np.asarray(b_meta["episode_id"], dtype=np.uint64)

            gae_res = compute_turn_gae_multiseat(
                n_envs=self.total_envs,
                tick_starts=rollout_buf.tick_starts,
                tick_ends=rollout_buf.tick_ends,
                slot_id=rollout_buf.slot_id_cpu[:n_tot],
                episode_id=rollout_buf.episode_id_cpu[:n_tot],
                actor=rollout_buf.actor_cpu[:n_tot],
                n_players=rollout_buf.n_players_cpu[:n_tot],
                is_turn=rollout_buf.is_turn_cpu[:n_tot],
                crossed_opp_turn=rollout_buf.crossed_opp_cpu[:n_tot],
                done=rollout_buf.done_cpu[:n_tot],
                truncated=rollout_buf.truncated_cpu[:n_tot],
                outcome=rollout_buf.outcome_cpu[:n_tot],
                vp_margin=rollout_buf.vp_margin_cpu[:n_tot],
                outcome_all=rollout_buf.outcome_all_cpu[:n_tot],
                vp_margin_all=rollout_buf.vp_margin_all_cpu[:n_tot],
                v_win=rollout_buf.v_win_cpu[:n_tot],
                v_mgn=rollout_buf.v_mgn_cpu[:n_tot],
                boot_v_win_seat=boot_v_win_seat,
                boot_v_mgn_seat=boot_v_mgn_seat,
                boot_actor=boot_actor,
                boot_is_turn=boot_is_turn,
                boot_crossed_opp=boot_crossed_opp,
                boot_ep=boot_ep,
                gamma=gamma,
                lam=lam,
                turn_gae=turn_gae,
                margin_reward_coef=margin_reward_coef,
                turn_number=rollout_buf.turn_number_cpu[:n_tot] if collect_aux else None,
                final_aux_by_idx=rollout_buf.final_aux_by_idx if collect_aux else None,
            )
        else:
            # Bootstrap V(S_T) across ALL `num_pools * envs_per_pool` slots (100% zero-sum exact!)
            boot_v_win = np.zeros(self.total_envs, dtype=np.float32)
            boot_v_mgn = np.zeros(self.total_envs, dtype=np.float32)
            boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
            boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
            boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
            boot_ep = np.zeros(self.total_envs, dtype=np.uint64)
            do_aux_boot = collect_aux and float(aux_boot_weight) > 0.0 and learner_net.use_aux_heads
            do_inc_boot = collect_inc_aux and float(inc_aux_boot_weight) > 0.0 and learner_net.use_inc_aux
            need_boot_turn = do_aux_boot or do_inc_boot
            boot_turn = np.zeros(self.total_envs, dtype=np.int16) if need_boot_turn else None
            boot_aux_sc = np.zeros((self.total_envs, 5), dtype=np.float32) if do_aux_boot else None
            boot_aux_bin = np.zeros((self.total_envs, 16), dtype=np.float32) if do_aux_boot else None
            boot_inc_aux = np.zeros((self.total_envs, INC_AUX_DIM), dtype=np.float32) if do_inc_boot else None
            boot_cur_stats = np.zeros((self.total_envs, 6), dtype=np.int16) if do_inc_boot else None
            boot_in_break_p2 = np.zeros(self.total_envs, dtype=np.uint8) if do_inc_boot else None

            for p in range(self.num_pools):
                off = p * self.envs_per_pool
                n_l, _m_l, pack_l, n_o, _m_o, _pack_o, meta = self.states[p]
                if n_o == 0 and n_l == self.envs_per_pool:
                    b_n, b_meta = n_l, meta
                    gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                        self.l_bufs[p], n=n_l, m=0, pack_len=pack_l, include_priv=self.privileged, include_options=False
                    )
                else:
                    b_n, b_pk, b_meta = self.pools[p].encode_all_for_bootstrap_into(self.boot_buf.rust_dict)
                    gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                        self.boot_buf, n=b_n, m=0, pack_len=b_pk, include_priv=self.privileged, include_options=False
                    )
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    need_learner_aux = do_aux_boot and aux_target_net is None
                    need_learner_inc = do_inc_boot and inc_aux_target_net is None
                    if need_learner_aux and need_learner_inc:
                        vw, vm, asc, abin, ainc = learner_net.forward_value(
                            gb, pack_len=pk_b, return_aux=True, return_inc_aux=True
                        )
                    elif need_learner_aux:
                        vw, vm, asc, abin = learner_net.forward_value(gb, pack_len=pk_b, return_aux=True)
                        ainc = None
                    elif need_learner_inc:
                        vw, vm, ainc = learner_net.forward_value(gb, pack_len=pk_b, return_inc_aux=True)
                        asc = abin = None
                    else:
                        vw, vm = learner_net.forward_value(gb, pack_len=pk_b)
                        asc = abin = ainc = None
                    if do_aux_boot and aux_target_net is not None:
                        _, _, asc, abin = aux_target_net.forward_value(gb, pack_len=pk_b, return_aux=True)
                    if do_inc_boot and inc_aux_target_net is not None:
                        _, _, ainc = inc_aux_target_net.forward_value(gb, pack_len=pk_b, return_inc_aux=True)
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
                if do_inc_boot and ainc is not None:
                    assert boot_inc_aux is not None and boot_cur_stats is not None and boot_in_break_p2 is not None
                    boot_inc_aux[off : off + b_n] = ainc.float().cpu().numpy()
                    boot_cur_stats[off : off + b_n] = np.asarray(b_meta["boot_cur_stats"], dtype=np.int16)
                    boot_in_break_p2[off : off + b_n] = np.asarray(b_meta["boot_in_break_phase2"], dtype=np.uint8)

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
                turn_number=rollout_buf.turn_number_cpu[:n_tot] if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) else None,
                final_aux_by_idx=rollout_buf.final_aux_by_idx if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) else None,
                boot_turn_number=boot_turn,
                boot_aux_scalars=boot_aux_sc,
                boot_aux_binary=boot_aux_bin,
                aux_boot_weight=float(aux_boot_weight) if do_aux_boot else 0.0,
                step_break_occ=(rollout_buf.step_break_occ_cpu[:n_tot] if (collect_inc_aux and rollout_buf.step_break_occ_cpu is not None) else None),
                step_first_break_inc=(rollout_buf.step_first_break_inc_cpu[:n_tot] if (collect_inc_aux and rollout_buf.step_first_break_inc_cpu is not None) else None),
                step_total_break_inc=(rollout_buf.step_total_break_inc_cpu[:n_tot] if (collect_inc_aux and rollout_buf.step_total_break_inc_cpu is not None) else None),
                step_cur_stats=(rollout_buf.step_cur_stats_cpu[:n_tot] if (collect_inc_aux and rollout_buf.step_cur_stats_cpu is not None) else None),
                boot_cur_stats=boot_cur_stats,
                boot_in_break_phase2=boot_in_break_p2,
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
            "spon2_forced_steps": spon2_forced_steps,
            "spon2_free_picks": spon2_free_picks,
            "spon2_free_total": spon2_free_total,
        }

    def drain_audits(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in range(self.num_pools):
            out.extend(self.pools[p].drain_completed_audits())
        return out


_VAL_PREFIXES = ("value_trunk", "val_head", "mgn_head", "priv_", "obs_", "aux_", "vp_skip")
_OBS_PREFIXES = ("obs_value_trunk", "obs_val_head", "obs_mgn_head", "aux_inc_obs")


def attach_obs_value_heads(
    src_model: FastArkNovaPPONet,
    device: torch.device,
    *,
    obs_trunk_full: bool = True,
    obs_val_dropout: float = 0.0,
    fixed_board_id: int | None = None,
) -> tuple[FastArkNovaPPONet, bool]:
    """Ensure `src_model` has a detached `obs_value_trunk + obs_val_head + obs_mgn_head`.

    If absent (e.g. `/ema_3000M.pt` loaded via `--init-from`), constructs a compatible network with
    100% identical pretrained encoder/policy/V_world weights and freshly initialized `obs_*` heads.
    Returns `(model_on_device, freshly_attached)`.
    """
    if src_model.use_obs_value and src_model.obs_value_trunk is not None:
        model = src_model.to(device)
        model.fixed_board_id = fixed_board_id
        model.cfg["fixed_board_id"] = fixed_board_id
        return model, False
    cfg = dict(src_model.cfg)
    cfg["use_obs_value"] = True
    cfg["obs_trunk_full"] = bool(obs_trunk_full)
    cfg["fixed_board_id"] = fixed_board_id
    if float(obs_val_dropout) > 0.0:
        cfg["obs_val_dropout"] = float(obs_val_dropout)
    model = FastArkNovaPPONet(**cfg)
    incompat = model.load_state_dict(src_model.state_dict(), strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys attaching obs_value: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(_OBS_PREFIXES), f"Non-obs missing key when attaching obs_value: {k}"
    return model.to(device), True


def build_ppo_optimizer(
    model: FastArkNovaPPONet,
    *,
    lr: float,
    val_lr_mult: float,
    weight_decay: float,
    fused_adam: bool,
    device: torch.device,
    train_obs_value: bool,
    train_inc_aux_pol: bool = False,
) -> tuple[torch.optim.Optimizer, bool]:
    """Build AdamW optimizer, strictly freezing & excluding unused `obs_*` / `aux_inc_pol` params!"""
    for pname, p in model.named_parameters():
        if pname.startswith(_OBS_PREFIXES):
            p.requires_grad_(bool(train_obs_value))
        elif pname.startswith("aux_inc_pol"):
            p.requires_grad_(bool(train_inc_aux_pol))
    if abs(float(val_lr_mult) - 1.0) >= 1e-9:
        pol_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(_VAL_PREFIXES)]
        val_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(_VAL_PREFIXES)]
        opt_params: Any = [
            {"params": pol_params, "lr": lr, "lr_mult": 1.0},
            {"params": val_params, "lr": lr * float(val_lr_mult), "lr_mult": float(val_lr_mult)},
        ]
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
    logit_z_coef: float = 0.0,
    intra_logit_z_weight: float = 0.0,
    obs_distill_weight: float = 0.50,
    forced_pol_zero_steps: list[int] | None = None,
    upg_rkl_coef: float = 0.0,
    moe_balance_coef: float = 0.0,
    inc_aux_world_coef: float = 0.0,
    inc_aux_obs_coef: float = 0.0,
    inc_aux_pol_coef: float = 0.0,
) -> dict[str, Any]:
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
    stat_acc = torch.zeros(17, dtype=torch.float32, device=dev)
    moe_usage_acc = (
        torch.zeros(model.moe_experts, dtype=torch.float32, device=dev)
        if getattr(model, "use_policy_moe", False)
        else None
    )
    grad_steps = 0
    val_grad_steps = 0
    obs_grad_steps = 0
    kl_stopped = False

    # Decouple gradient clipping for policy+shared encoder vs V_world/aux vs strictly detached `obs_*`!
    # Prevents 51-bin HL-Gauss CE grads (#63) OR freshly initialized `obs_*` grads from shrinking policy LR!
    pol_enc_params = []
    val_only_params = []
    obs_only_params = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(_OBS_PREFIXES):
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

            do_obs = bool(
                ep == 0
                and do_val
                and obs_val_coef > 0.0
                and model.use_obs_value
                and model.obs_value_trunk is not None
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                out = model.forward_train(
                    batch,
                    pack_len=mb_pk,
                    build_entropy_intra_scale=build_ent_scale,
                    decouple_build_cat=True,
                    intra_logit_z_weight=intra_logit_z_weight,
                    compute_obs_value=do_obs,
                    compute_value=do_val,
                )

            mb_logp = out["logp"]
            if "w2_1w_mask" in batch:
                mb_logp = apply_w2_1w_mask_to_logp(
                    mb_logp,
                    batch["option_words"][:, 0],
                    out["owner"],
                    batch["scalars"],
                    batch["w2_1w_mask"],
                    word_upg_id=WORD_UPGRADE_ID,
                    word_worker_id=WORD_WORKER_ID,
                )
            new_chosen_logp = mb_logp.index_select(0, targets["chosen_in_mb"])
            mb_adv = targets["adv"]
            pol_loss, mb_kl, mb_clip = compute_policy_surrogate(
                new_chosen_logp,
                targets["old_logp"],
                mb_adv,
                surrogate=surrogate,
                clip_eps=clip_eps,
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
                    if logit_z_coef > 0.0 and "logit_z_loss" in out:
                        # Strict 1/B batch denominator matching `ent_term` & `pol_loss` (#230/#231)!
                        total_loss = total_loss + float(logit_z_coef) * out["logit_z_loss"].mean()
                    if upg_rkl_coef > 0.0:
                        mb_upg_rkl = compute_upg_rkl_loss(
                            mb_logp, batch["option_words"][:, 0], out["owner"], int(batch["scalars"].shape[0])
                        )
                        total_loss = total_loss + float(upg_rkl_coef) * mb_upg_rkl
                    else:
                        mb_upg_rkl = None
                    if moe_balance_coef > 0.0 and "moe_bal_loss" in out:
                        mb_moe_bal = out["moe_bal_loss"]
                        total_loss = total_loss + float(moe_balance_coef) * mb_moe_bal
                    else:
                        mb_moe_bal = out.get("moe_bal_loss")
                else:
                    total_loss = val_coef * v_loss + mgn_coef * m_loss
                    mb_upg_rkl = None
                    mb_moe_bal = out.get("moe_bal_loss")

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

                mb_inc_loss = None
                if "inc_aux_targets" in targets and "inc_aux_weights" in targets:
                    itgt = targets["inc_aux_targets"]
                    iwt = targets["inc_aux_weights"]
                    iwt_sum = iwt.sum().clamp_min(1.0)
                    if inc_aux_world_coef > 0.0 and "aux_inc_world" in out:
                        iw_l = (F.smooth_l1_loss(out["aux_inc_world"], itgt, reduction="none") * iwt).sum() / iwt_sum
                        total_loss = total_loss + float(inc_aux_world_coef) * iw_l
                        mb_inc_loss = iw_l
                    if do_obs and inc_aux_obs_coef > 0.0 and "aux_inc_obs" in out:
                        io_l = (F.smooth_l1_loss(out["aux_inc_obs"], itgt, reduction="none") * iwt).sum() / iwt_sum
                        total_loss = total_loss + float(inc_aux_obs_coef) * io_l
                    if has_pol_signal and inc_aux_pol_coef > 0.0 and "aux_inc_pol" in out:
                        ip_l = (F.smooth_l1_loss(out["aux_inc_pol"], itgt, reduction="none") * iwt).sum() / iwt_sum
                        total_loss = total_loss + float(inc_aux_pol_coef) * ip_l
            else:
                total_loss = pol_loss - ent_coef * ent_term
                if bcat_rkl_coef > 0.0 and "build_cat_rkl" in out:
                    total_loss = total_loss + float(bcat_rkl_coef) * out["build_cat_rkl"].mean()
                if logit_z_coef > 0.0 and "logit_z_loss" in out:
                    total_loss = total_loss + float(logit_z_coef) * out["logit_z_loss"].mean()
                if upg_rkl_coef > 0.0:
                    mb_upg_rkl = compute_upg_rkl_loss(
                        mb_logp, batch["option_words"][:, 0], out["owner"], int(batch["scalars"].shape[0])
                    )
                    total_loss = total_loss + float(upg_rkl_coef) * mb_upg_rkl
                else:
                    mb_upg_rkl = None
                if moe_balance_coef > 0.0 and "moe_bal_loss" in out:
                    mb_moe_bal = out["moe_bal_loss"]
                    total_loss = total_loss + float(moe_balance_coef) * mb_moe_bal
                else:
                    mb_moe_bal = out.get("moe_bal_loss")
                mb_inc_loss = None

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
            if do_obs and obs_only_params:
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
                stat_acc[3].add_(out["ent_flat_mean"])
                stat_acc[4].add_(out["build_cat_ent_mean"])
                stat_acc[5].add_(out["build_intra_ent_mean"])
                stat_acc[6].add_(mb_kl)
                stat_acc[7].add_(mb_clip)
                stat_acc[8].add_(gn_pol.detach().float())
                if "logit_z_mean" in out:
                    stat_acc[10].add_(out["logit_z_mean"])
                if mb_upg_rkl is not None:
                    stat_acc[13].add_(mb_upg_rkl.detach())
                if mb_moe_bal is not None:
                    stat_acc[14].add_(mb_moe_bal.detach())
                if mb_inc_loss is not None:
                    stat_acc[15].add_(mb_inc_loss.detach())
                if moe_usage_acc is not None and "moe_usage" in out:
                    moe_usage_acc.add_(out["moe_usage"])
                if "moe_row_ent" in out:
                    stat_acc[16].add_(out["moe_row_ent"])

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
        "entropy": float(st_raw[3] / pol_den),
        "bcat_ent": float(st_raw[4] / pol_den),
        "bintra_ent": float(st_raw[5] / pol_den),
        "approx_kl": float(st_raw[6] / pol_den),
        "loss_upg_rkl": float(st_raw[13] / pol_den),
        "loss_moe_bal": float(st_raw[14] / pol_den),
        "loss_inc_aux": float(st_raw[15] / val_den),
        "moe_row_ent": float(st_raw[16] / pol_den),
        "moe_usage": [round(float(x / pol_den), 4) for x in moe_usage_acc.cpu().tolist()] if moe_usage_acc is not None else [],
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
        for p in self.paths:
            net_cpu, _ = load_ppo_checkpoint(p, torch.device("cpu"), use_ema=True)
            sd = {k: v.detach().cpu().clone() for k, v in net_cpu.state_dict().items()}
            self.states.append(sd)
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

    def _load_idx(self, net: FastArkNovaPPONet, idx: int, device: torch.device) -> None:
        # Strip unused `obs_*` keys so opp ckpts with different `obs_hid` shapes never hit shape mismatches!
        sd = {k: v for k, v in self.states[idx].items() if not k.startswith(_OBS_PREFIXES)}
        incompat = net.load_state_dict(sd, strict=False)
        for k in incompat.missing_keys:
            if not k.startswith(_OBS_PREFIXES):
                raise RuntimeError(f"ExternalOpponentManager missing non-obs key: {k}")
        for k in incompat.unexpected_keys:
            if not k.startswith(_OBS_PREFIXES):
                raise RuntimeError(f"ExternalOpponentManager unexpected non-obs key: {k}")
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


def _summarize_audits(audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not audits:
        return {}
    enc = np.zeros(5, dtype=np.float64)
    upg = np.zeros(5, dtype=np.float64)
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
        n_p_g = len(g["seats"])
        l_seat = min(int(g.get("learner_seat", 0)), n_p_g - 1)
        seats_to_audit = tuple(range(n_p_g)) if is_sp else (l_seat,)
        for s_idx in seats_to_audit:
            st = g["seats"][s_idx]
            n_seats += 1
            enc += np.asarray(st["enclosure_sizes"], dtype=np.float64)
            pav += float(st["pavilion_cnt"])
            kiosk += float(st["kiosk_cnt"])
            spec += float(st["special_bldg_cnt"])
            mask = int(st["upgrades_mask"])
            for bit in range(5):
                if (mask >> bit) & 1:
                    upg[bit] += 1.0
            anim += float(st["animals_played"])
            spon += float(st["sponsors_played"])
            proj += float(st["projects_supported"])
            turns += float(st["turns"])
            vp += float(st["score"])
        if not is_sp:
            vs_opp_games += 1
            if n_p_g > 2 and "outcome_learner" in g:
                # Zero-sum hybrid rank score in [-0.7, +1.0] mapped to equal-skill=0.50 for PFSP!
                vs_opp_wins += max(0.0, min(1.0, 0.5 + 0.5 * float(g["outcome_learner"])))
            else:
                w = g["winners"]
                if l_seat in w:
                    vs_opp_wins += (1.0 / len(w)) if len(w) > 1 else 1.0

    if n_seats == 0:
        return {"games": len(audits), "truncated": trunc}
    tot_b = max(1.0, float(enc.sum()) + pav + kiosk + spec)
    return {
        "games": len(audits),
        "truncated": trunc,
        "avg_vp": round(vp / n_seats, 2),
        "avg_turns": round(turns / n_seats, 2),
        "ef": round((vp / n_seats + 114.0) / max(turns / n_seats, 1e-6), 4),
        "enc1_5": [round(float(x / n_seats), 2) for x in enc],
        "pav": round(pav / n_seats, 2),
        "pav_share": round(pav / tot_b, 3),
        "upgrade_rates": [round(float(upg[bit] / n_seats), 3) for bit in range(5)],
        "up_sponsors": round(float(upg[4] / n_seats), 3),
        "anim": round(anim / n_seats, 2),
        "spon": round(spon / n_seats, 2),
        "proj": round(proj / n_seats, 2),
        "vs_opp_wins": vs_opp_wins,
        "vs_opp_games": vs_opp_games,
        **( {"map_counts": map_counts} if len(map_counts) > 1 else {} ),
    }


# ---------------------------------------------------------------------------
# Arkos 2.2 Universal (`v21u_fp`, `max_seats=4`) Native 3-Slab PPO Pipeline
# ---------------------------------------------------------------------------
SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)


def assert_safe_training_seed(seed: int, *, span: int = 1, name: str = "seed") -> None:
    lo = int(seed)
    hi = lo + max(1, int(span)) - 1
    for flo, fhi in SACRED_HOLDOUT_RANGES:
        if max(lo, flo) <= min(hi, fhi):
            raise ValueError(
                f"{name}={seed} (span={span}, [{lo}..{hi}]) overlaps SACRED HOLDOUT range [{flo}..{fhi}]!"
            )


def _to_device_nested_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    nb = device.type == "cuda"
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = _to_device_nested_batch(v, device)
        elif isinstance(v, torch.Tensor):
            t = v.view(torch.float16) if v.dtype == torch.uint16 else v
            out[k] = t.to(device, non_blocking=nb)
        elif isinstance(v, np.ndarray):
            arr = np.ascontiguousarray(v)
            if arr.dtype == np.uint16 and k in ("fp16_slab", "fp16", "priv_fp16_slab"):
                arr = arr.view(np.float16)
            out[k] = torch.from_numpy(arr).to(device, non_blocking=nb)
        else:
            out[k] = v
    return out


def compute_ragged_kl_div(
    logp_new: torch.Tensor,
    logp_ref: torch.Tensor,
    owner: torch.Tensor,
    b_size: int,
) -> torch.Tensor:
    """Exact ragged KL(pi_new || pi_ref) = mean_b sum_{a in b} exp(logp_new_a) * (logp_new_a - logp_ref_a)."""
    lp_n = logp_new.float()
    lp_r = logp_ref.float()
    p_n = torch.exp(lp_n.clamp(min=-30.0, max=0.0))
    terms = p_n * (lp_n - lp_r)
    per_row = torch.zeros(int(b_size), dtype=torch.float32, device=lp_n.device).index_add(0, owner.long(), terms)
    return per_row.mean()


def build_arkos22_rollout_graph_runner(
    model: Any,
    *,
    device: torch.device,
    use_bf16: bool,
    mode: str = "auto",
    capture_value_graph: bool = True,
) -> tuple[Any | None, bool]:
    """Instantiate `Arkos22GraphRunner` loudly (NEVER silent-swallow!) honoring `on|auto|off` & ROCm opt-in."""
    is_rocm_dev = bool(getattr(torch.version, "hip", None))
    mode_l = str(mode or "auto").strip().lower()
    want_cg = (device.type == "cuda") and (
        mode_l == "on" or (mode_l == "auto" and not is_rocm_dev)
    )
    allow_rocm_cg = bool(mode_l == "on" and is_rocm_dev)
    if not want_cg:
        print(
            f"[A22U ROLLOUT CUDA-GRAPH] OFF (device={device.type}, rollout_cuda_graph={mode_l}, is_rocm={is_rocm_dev})",
            flush=True,
        )
        return None, allow_rocm_cg
    try:
        from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

        runner = Arkos22GraphRunner(
            model,
            use_bf16=use_bf16,
            allow_rocm=allow_rocm_cg,
            capture_value_graph=bool(capture_value_graph),
        )
        print(
            f"[A22U ROLLOUT CUDA-GRAPH] ACTIVE (backend={'hip_graph' if is_rocm_dev else 'cuda_graph'}, "
            f"allow_rocm={allow_rocm_cg}, bf16={use_bf16}, capture_value_graph={bool(capture_value_graph)})",
            flush=True,
        )
        return runner, allow_rocm_cg
    except Exception as exc:
        print(
            f"[A22U ROLLOUT CUDA-GRAPH ERROR] Failed to initialize Arkos22GraphRunner "
            f"(mode={mode_l}, is_rocm={is_rocm_dev}): {type(exc).__name__}: {exc}",
            flush=True,
        )
        if mode_l == "on":
            raise
        return None, allow_rocm_cg


def build_three_gen_opp_pool(
    device: torch.device,
    *,
    bf16: bool,
    fast_inference: bool = True,
    use_cuda_graph: bool = False,
    allow_rocm: bool = False,
) -> Any:
    from python.ppo.three_gen_opponents import ThreeGenOpponentPool

    sig = inspect.signature(ThreeGenOpponentPool.__init__).parameters
    kwargs: dict[str, Any] = {"device": device, "bf16": bool(bf16)}
    if "fast_inference" in sig:
        kwargs["fast_inference"] = bool(fast_inference)
    if "use_cuda_graph" in sig:
        kwargs["use_cuda_graph"] = bool(use_cuda_graph)
    if "allow_rocm" in sig:
        kwargs["allow_rocm"] = bool(allow_rocm)
    return ThreeGenOpponentPool(**kwargs)


def read_graph_runner_stats(runner: Any | None) -> tuple[int, int]:
    if runner is None:
        return 0, 0
    if hasattr(runner, "stats"):
        st = runner.stats()
        return int(st.get("hits", st.get("graph_hits", 0))), int(st.get("fallbacks", st.get("eager_fallbacks", 0)))
    return int(getattr(runner, "graph_hits", 0)), int(getattr(runner, "eager_fallbacks", 0))


def read_opp_pool_graph_stats(opp_pool: Any | None) -> tuple[int, int]:
    if opp_pool is None or not hasattr(opp_pool, "graph_stats"):
        return 0, 0
    st = opp_pool.graph_stats()
    return int(st.get("hits", st.get("graph_hits", 0))), int(st.get("fallbacks", st.get("eager_fallbacks", 0)))


def export_league_meta(league: StratifiedPFSPLeague) -> list[dict[str, Any]]:
    return [
        {
            "snap_id": int(s.snap_id),
            "decisions": int(s.decisions),
            "is_milestone": bool(s.is_milestone),
            "pinned": bool(getattr(s, "pinned", False)),
            "ewma_wr": float(s.ewma_wr),
            "games_played": int(s.games_played),
        }
        for s in league._all_snaps()
    ]


def restore_league_meta(league: StratifiedPFSPLeague, meta_list: list[dict[str, Any]] | None) -> int:
    if not meta_list:
        return 0
    by_dec = {int(m.get("decisions", -1)): m for m in meta_list if isinstance(m, dict)}
    restored = 0
    for s in league._all_snaps():
        m = by_dec.get(int(s.decisions))
        if m is not None:
            s.ewma_wr = float(m.get("ewma_wr", s.ewma_wr))
            s.games_played = int(m.get("games_played", s.games_played))
            if bool(m.get("pinned", False)):
                s.pinned = True
            restored += 1
    return restored


def refresh_v21_pfsp_opponent(
    opp_pool: Any,
    league: StratifiedPFSPLeague,
    device: torch.device,
) -> Any | None:
    """Sample a PFSP snapshot into `opp_id=1` and rebuild `fast_inference` cache & CUDA/HIP graph cleanly."""
    if opp_pool is None or league.size <= 0:
        return None
    if hasattr(opp_pool, "opponents") and 1 in opp_pool.opponents:
        spec = opp_pool.opponents[1]
        if hasattr(spec.model, "disable_fast_inference"):
            spec.model.disable_fast_inference()
        elif hasattr(spec.model, "_fast_infer_cache"):
            spec.model._fast_infer_cache = None
        chosen = league.sample_and_load_opponent(spec.model, device)
        opp_pool.refresh_opponent_weights(1, src=None)
        return chosen
    return None


class PipelinedV21UPpoCollector:
    """Universal (`max_seats=4`, `2P/3P/4P` x `Base/Marine/Draft/Peaceful`) native `enc_v21u` 3-slab collector.

    Uses `PpoVecEnv(enc_v21=True, max_seats=4, ...)` with:
      - `encode_initial_v21` / `step_and_encode_v21` / `encode_multiseat_bootstrap_v21`
      - Exact multi-seat `compute_turn_gae_multiseat` (zero sign-flip bias across 2P/3P/4P!)
      - `ThreeGenOpponentPool` (`v18` 4P + `v21u` 4P opponents) + optional `Arkos22GraphRunner`
      - True 2-pool async ping-pong overlap (`ThreadPoolExecutor`)
    """

    def __init__(
        self,
        *,
        envs_per_pool: int,
        base_seed: int,
        num_threads: int,
        privileged: bool = True,
        pool_fraction: float = 0.0,
        max_decisions: int = 2500,
        device: torch.device,
        init_pool_active: bool = False,
        num_pools: int = 2,
        map_pool: list[str] | None = None,
        map_weights: list[float] | None = None,
        asym_selfplay_prob: float = 0.0,
        asym_excluded_maps: list[str] | None = None,
        pack_len_align: int = 16,
        collect_inc_aux: bool = False,
        max_seats: int = 4,
        player_count_probs: list[float] | None = None,
        ruleset_probs: list[float] | None = None,
        promo_probs: list[float] | None = None,
        rgsc_restart_prob: float = 0.0,
        rgsc_min_turn: int = 12,
        rgsc_max_turn: int = 30,
        rgsc_max_buf: int = 16384,
        rgsc_selfplay_only: bool = True,
        randomize_simultaneous_order: bool = True,
        async_overlap: bool = True,
    ) -> None:
        assert num_pools in (1, 2), f"num_pools must be 1 or 2, got {num_pools}"
        self.num_pools = int(num_pools)
        self.envs_per_pool = int(envs_per_pool)
        self.total_envs = self.num_pools * self.envs_per_pool
        self.max_seats = int(max_seats)
        self.privileged = bool(privileged)
        self.pool_fraction = float(pool_fraction)
        self.device = device
        self.map_pool = list(map_pool) if map_pool else ["map0"]
        self.map_weights = list(map_weights) if map_weights else []
        self.asym_selfplay_prob = float(asym_selfplay_prob)
        self.asym_excluded_maps = list(asym_excluded_maps) if asym_excluded_maps else []
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        self.player_count_probs = list(player_count_probs) if player_count_probs else None
        self.ruleset_probs = list(ruleset_probs) if ruleset_probs else None
        self.promo_probs = list(promo_probs) if promo_probs else None
        self.rgsc_restart_prob = float(rgsc_restart_prob)
        self.rgsc_min_turn = int(rgsc_min_turn)
        self.rgsc_max_turn = int(rgsc_max_turn)
        self.rgsc_max_buf = max(1, int(rgsc_max_buf))
        self.rgsc_selfplay_only = bool(rgsc_selfplay_only)
        self.randomize_simultaneous_order = bool(randomize_simultaneous_order)
        self.async_overlap = bool(async_overlap and self.num_pools >= 2)
        self._step_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="v21u_pool_step")
            if self.async_overlap
            else None
        )
        if self.device.type == "cuda":
            self._pin_act_l: list[torch.Tensor] = [
                torch.empty((self.envs_per_pool,), dtype=torch.int32, pin_memory=True)
                for _ in range(self.num_pools)
            ]
            self._pin_val_l: list[torch.Tensor] = [
                torch.empty((2, self.envs_per_pool), dtype=torch.float32, pin_memory=True)
                for _ in range(self.num_pools)
            ]
            self._d2h_events: list[Any] = [torch.cuda.Event() for _ in range(self.num_pools)]
        else:
            self._pin_act_l = []
            self._pin_val_l = []
            self._d2h_events = []
        init_frac = self.pool_fraction if init_pool_active else 0.0
        self.active_pool_frac = float(init_frac)
        self._pool_fracs = [init_frac for _ in range(self.num_pools)]
        self._active_group_fracs: list[tuple[int, float]] = []
        self._active_group_counts: list[tuple[int, int]] = []
        rgsc_buf_pp = max(1, self.rgsc_max_buf // max(1, self.num_pools))

        def _make_v21u_pool(p_idx: int) -> Any:
            return arknova_rs.PpoVecEnv(
                n_envs=self.envs_per_pool,
                base_seed=int(base_seed + p_idx * 10007),
                num_threads=int(num_threads),
                v18_housing=True,
                privileged=self.privileged,
                pool_fraction=self._pool_fracs[p_idx],
                max_decisions=int(max_decisions),
                use_py_rng=False,
                map_pool=self.map_pool,
                map_weights=(self.map_weights if self.map_weights else None),
                asym_selfplay_prob=self.asym_selfplay_prob,
                asym_excluded_maps=(self.asym_excluded_maps if self.asym_excluded_maps else None),
                collect_inc_aux=self.collect_inc_aux,
                max_seats=self.max_seats,
                player_count_probs=self.player_count_probs,
                ruleset_probs=self.ruleset_probs,
                promo_probs=self.promo_probs,
                rgsc_restart_prob=self.rgsc_restart_prob,
                rgsc_min_turn=self.rgsc_min_turn,
                rgsc_max_turn=self.rgsc_max_turn,
                rgsc_max_buf=rgsc_buf_pp,
                rgsc_selfplay_only=self.rgsc_selfplay_only,
                randomize_simultaneous_order=self.randomize_simultaneous_order,
                collect_history=True,
                enc_v21=True,
            )

        self.pools = [_make_v21u_pool(p) for p in range(self.num_pools)]
        self._has_rgsc = bool(self.pools and hasattr(self.pools[0], "rgsc_stats"))
        self.states: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] = [None] * self.num_pools  # type: ignore[list-item]
        self._prime_initial()

    def _prime_initial(self) -> None:
        for p in range(self.num_pools):
            self.states[p] = self.pools[p].encode_initial_v21()

    def close(self) -> None:
        ex = getattr(self, "_step_executor", None)
        if ex is not None:
            self._step_executor = None
            ex.shutdown(wait=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def sync_opp_pool(self, opp_pool: Any) -> None:
        if opp_pool is not None and hasattr(opp_pool, "sync_env_encoder_versions"):
            for pool in self.pools:
                opp_pool.sync_env_encoder_versions(pool)

    def _quantize_group_counts(self, cleaned: list[tuple[int, float]]) -> list[tuple[int, int]]:
        n_envs = int(self.envs_per_pool)
        out: list[tuple[int, int]] = []
        tot_opp = 0
        for oid, f in cleaned:
            n_g = int(round(float(n_envs) * float(f)))
            if n_g == 0 and f > 0.0:
                n_g = 1
            if tot_opp + n_g > n_envs:
                n_g = max(0, n_envs - tot_opp)
            if n_g > 0:
                out.append((int(oid), int(n_g)))
                tot_opp += n_g
        return out

    def set_group_fractions(self, groups: list[tuple[int, float]], immediate: bool = False) -> None:
        cleaned = [(int(oid), float(max(0.0, min(1.0, f)))) for oid, f in groups if float(f) > 1e-9]
        q_counts = self._quantize_group_counts(cleaned)
        if (not immediate) and q_counts == self._active_group_counts and bool(self._active_group_fracs) == bool(cleaned):
            return
        self._active_group_fracs = list(cleaned)
        self._active_group_counts = q_counts
        tot = min(1.0, sum(f for _, f in cleaned))
        self.active_pool_frac = tot
        self._pool_fracs = [tot for _ in range(self.num_pools)]
        for pool in self.pools:
            pool.set_group_fractions(cleaned, immediate=immediate)
        if immediate:
            self._prime_initial()

    def set_pool_fraction(self, frac: float) -> None:
        f = float(max(0.0, min(1.0, frac)))
        self._active_group_fracs = []
        self._active_group_counts = []
        self.active_pool_frac = f
        self._pool_fracs = [f for _ in range(self.num_pools)]
        for pool in self.pools:
            pool.set_pool_fraction(f)

    def set_opp_snap_id(self, opp_id: int, snap_id: int) -> None:
        for pool in self.pools:
            if hasattr(pool, "set_opp_snap_id"):
                pool.set_opp_snap_id(int(opp_id), int(snap_id))

    def set_asym_selfplay_prob(self, prob: float) -> None:
        self.asym_selfplay_prob = float(max(0.0, min(1.0, prob)))
        for pool in self.pools:
            if hasattr(pool, "set_asym_selfplay_prob"):
                pool.set_asym_selfplay_prob(self.asym_selfplay_prob)

    def set_rgsc_restart_prob(self, prob: float) -> None:
        self.rgsc_restart_prob = float(prob)
        for pool in self.pools:
            if hasattr(pool, "set_rgsc_restart_prob"):
                pool.set_rgsc_restart_prob(self.rgsc_restart_prob)

    def drain_audits(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pool in self.pools:
            out.extend(pool.drain_completed_audits())
        return out

    def rgsc_stats(self) -> dict[str, Any]:
        if not self._has_rgsc:
            return {"enabled": False, "restart_prob": 0.0, "restarts": 0, "search_rgsc_restarts": 0}
        prb_len = pushed = popped = det_skipped = restarts = turn0_resets = 0
        rst_turn_num = 0.0
        for pool in self.pools:
            st = pool.rgsc_stats()
            rs = int(st.get("restarts", 0))
            prb_len += int(st.get("prb_len", 0))
            pushed += int(st.get("pushed", 0))
            popped += int(st.get("popped", 0))
            det_skipped += int(st.get("det_skipped_rng", 0))
            restarts += rs
            turn0_resets += int(st.get("turn0_resets", 0))
            rst_turn_num += float(st.get("mean_restart_turn", 0.0)) * float(rs)
        return {
            "enabled": bool(self.rgsc_restart_prob > 0.0),
            "restart_prob": float(self.rgsc_restart_prob),
            "prb_len": prb_len,
            "pushed": pushed,
            "popped": popped,
            "det_skipped_rng": det_skipped,
            "restarts": restarts,
            "turn0_resets": turn0_resets,
            "mean_restart_turn": (rst_turn_num / float(restarts)) if restarts > 0 else 0.0,
            "search_rgsc_restarts": 0,
        }

    @staticmethod
    def _eval_learner_act_v21(
        learner_net: Any,
        gpu_view: dict[str, Any],
        *,
        use_bf16: bool,
        device: torch.device,
        rollout_graph_runner: Any | None = None,
        value_head: str = "rl",
        need_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        is_cuda = device.type == "cuda"
        pk = int(gpu_view.get("pack_len", 1))
        if rollout_graph_runner is not None:
            if need_value and "priv_slab" in gpu_view and hasattr(rollout_graph_runner, "forward_joint_pqv"):
                out = rollout_graph_runner.forward_joint_pqv(gpu_view, value_head=value_head, device=device)
                return out["logp"].float(), out["v_win"].float(), out["v_mgn"].float()
            if hasattr(rollout_graph_runner, "forward_policy_only"):
                out = rollout_graph_runner.forward_policy_only(gpu_view, device=device)
                return out["logp"].float(), None, None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            if need_value and "priv_slab" in gpu_view:
                out = learner_net.forward_joint_pqv(gpu_view, pack_len=pk, value_head=value_head)
                return out["logp"].float(), out["v_win"].float(), out["v_mgn"].float()
            out = learner_net.forward_policy_only(gpu_view, pack_len=pk)
            return out["logp"].float(), None, None

    @staticmethod
    def _rust_step_pool(
        pool: Any,
        vw_rgsc: np.ndarray | None,
        act_l: np.ndarray,
        act_o: np.ndarray,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        if vw_rgsc is not None:
            pool.record_v_world(vw_rgsc)
        return pool.step_and_encode_v21(act_l, act_o)

    @torch.inference_mode(False)
    @torch.no_grad()
    def stagger_envs(
        self,
        learner_net: Any,
        opp_pool: Any | None = None,
        *,
        rounds: int = 16,
        horizon: int = 16,
        use_bf16: bool = True,
        rollout_graph_runner: Any | None = None,
    ) -> float:
        r_cnt = int(rounds)
        h_cnt = int(horizon)
        if r_cnt <= 0 or h_cnt <= 0:
            return 0.0
        t0 = time.perf_counter()
        learner_net.eval()
        use_async = bool(self.async_overlap and self._step_executor is not None and self.num_pools >= 2)
        try:
            for r in range(r_cnt):
                pending: list[Future[Any] | None] = [None] * self.num_pools
                try:
                    for _ in range(h_cnt):
                        for p in range(self.num_pools):
                            if pending[p] is not None:
                                nxt_l, nxt_o, smeta = pending[p].result()
                                pending[p] = None
                                self.states[p] = (nxt_l, nxt_o, smeta["next"])
                            l_slab, opp_groups, _meta = self.states[p]
                            n_l = int(l_slab.get("batch_size", 0))
                            if n_l > 0:
                                gpu_v = _to_device_nested_batch(l_slab, self.device)
                                logp_l, _, _ = self._eval_learner_act_v21(
                                    learner_net,
                                    gpu_v,
                                    use_bf16=use_bf16,
                                    device=self.device,
                                    rollout_graph_runner=rollout_graph_runner,
                                    need_value=False,
                                )
                                own_l = gpu_v["opt_slab"]["owner"].long()
                                cnt_l = gpu_v["opt_slab"]["counts"].long()
                                act_l_gpu, _, _ = sample_gumbel_max(logp_l, own_l, cnt_l)
                                act_l_np = act_l_gpu.cpu().numpy().astype(np.int32, copy=True)
                            else:
                                act_l_np = np.empty((0,), dtype=np.int32)
                            if opp_groups and opp_pool is not None:
                                act_o_np = np.ascontiguousarray(
                                    opp_pool.infer_opp_groups(opp_groups, deterministic=False), dtype=np.int32
                                )
                            else:
                                act_o_np = np.empty((0,), dtype=np.int32)
                            if use_async and self._step_executor is not None:
                                pending[p] = self._step_executor.submit(
                                    self._rust_step_pool, self.pools[p], None, act_l_np, act_o_np
                                )
                            else:
                                nxt_l, nxt_o, smeta = self.pools[p].step_and_encode_v21(act_l_np, act_o_np)
                                self.states[p] = (nxt_l, nxt_o, smeta["next"])
                    for p in range(self.num_pools):
                        if pending[p] is not None:
                            nxt_l, nxt_o, smeta = pending[p].result()
                            pending[p] = None
                            self.states[p] = (nxt_l, nxt_o, smeta["next"])
                except Exception:
                    for p in range(self.num_pools):
                        if pending[p] is not None:
                            try:
                                pending[p].result()
                            except Exception:
                                pass
                            pending[p] = None
                    raise
                stratum_slots = [i for i in range(self.envs_per_pool) if (i % r_cnt) == r]
                if stratum_slots:
                    for pool in self.pools:
                        pool.reset_slots(stratum_slots)
                    self._prime_initial()
        finally:
            for pool in self.pools:
                pool.reset_stats()
            self._prime_initial()
        return time.perf_counter() - t0

    @torch.inference_mode(False)
    @torch.no_grad()
    def collect_rollout(
        self,
        rollout_buf: V21UGpuRolloutBuffer,
        learner_net: Any,
        opp_pool: Any | None = None,
        *,
        horizon: int = 32,
        use_bf16: bool = True,
        gamma: float = 0.999,
        lam: float = 0.97,
        turn_gae: bool = True,
        margin_reward_coef: float = 0.0,
        collect_aux: bool = True,
        aux_boot_weight: float = 0.0,
        aux_target_net: Any | None = None,
        collect_inc_aux: bool = False,
        inc_aux_boot_weight: float = 0.0,
        inc_aux_target_net: Any | None = None,
        rollout_graph_runner: Any | None = None,
        value_head: str = "rl",
    ) -> dict[str, Any]:
        del aux_boot_weight, aux_target_net, inc_aux_boot_weight, inc_aux_target_net
        learner_net.eval()
        rollout_buf.reset()
        t0 = time.perf_counter()
        is_cuda = self.device.type == "cuda"
        use_async = bool(self.async_overlap and self._step_executor is not None and self.num_pools >= 2)
        last_learner_idx = np.full(self.total_envs, -1, dtype=np.int32)
        last_learner_ep = np.zeros(self.total_envs, dtype=np.uint64)
        n_delayed_patched = 0
        n_delayed_ignored = 0

        def _infer_pool_step(p: int) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray, np.ndarray]:
            slot_off = p * self.envs_per_pool
            l_slab, opp_groups, meta = self.states[p]
            n_l = int(l_slab.get("batch_size", 0))
            use_pin = bool(is_cuda and self._pin_act_l and n_l <= int(self._pin_act_l[p].shape[0]))
            act_l_np: np.ndarray
            vw_np: np.ndarray | None = None
            vm_np: np.ndarray | None = None
            if n_l > 0:
                s0, s1, gpu_v = rollout_buf.stage_v21_slab(l_slab)
                logp_l, v_win, v_mgn = self._eval_learner_act_v21(
                    learner_net,
                    gpu_v,
                    use_bf16=use_bf16,
                    device=self.device,
                    rollout_graph_runner=rollout_graph_runner,
                    value_head=value_head,
                    need_value=True,
                )
                assert v_win is not None and v_mgn is not None
                act_l_gpu, _, old_lp_gpu = sample_gumbel_max(logp_l, gpu_v["owner"].long(), gpu_v["counts"].long())
                rollout_buf.old_logp[s0:s1].copy_(old_lp_gpu)
                if use_pin:
                    self._pin_act_l[p][:n_l].copy_(act_l_gpu, non_blocking=True)
                    self._pin_val_l[p][0, :n_l].copy_(v_win.float(), non_blocking=True)
                    self._pin_val_l[p][1, :n_l].copy_(v_mgn.float(), non_blocking=True)
                    self._d2h_events[p].record()
                else:
                    act_l_np = act_l_gpu.cpu().numpy().astype(np.int32, copy=True)
                    vw_np = v_win.float().cpu().numpy().copy()
                    vm_np = v_mgn.float().cpu().numpy().copy()
                l_slots = np.asarray(meta["learner_slots"], dtype=np.int32)
            else:
                s0 = s1 = rollout_buf.cur_steps
                act_l_np = np.empty((0,), dtype=np.int32)
                l_slots = np.empty((0,), dtype=np.int32)

            if opp_groups and opp_pool is not None:
                act_o_np = np.ascontiguousarray(
                    opp_pool.infer_opp_groups(opp_groups, deterministic=False), dtype=np.int32
                )
            else:
                act_o_np = np.empty((0,), dtype=np.int32)

            vw_rgsc: np.ndarray | None = None
            if n_l > 0:
                if use_pin:
                    self._d2h_events[p].synchronize()
                    act_l_np = self._pin_act_l[p][:n_l].numpy().copy()
                    vw_np = self._pin_val_l[p][0, :n_l].numpy().copy()
                    vm_np = self._pin_val_l[p][1, :n_l].numpy().copy()
                assert vw_np is not None and vm_np is not None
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
                    n_players_np=(
                        np.asarray(meta["n_players"], dtype=np.uint8) if "n_players" in meta else None
                    ),
                    is_rgsc_restart_np=(
                        np.asarray(meta["is_rgsc_restart"], dtype=np.uint8)
                        if "is_rgsc_restart" in meta
                        else None
                    ),
                )
                if self._has_rgsc and self.rgsc_restart_prob > 0.0 and hasattr(self.pools[p], "record_v_world"):
                    vw_rgsc = np.ascontiguousarray(vw_np, dtype=np.float32)

            ctx = {
                "p": p,
                "slot_off": slot_off,
                "n_l": n_l,
                "s0": s0,
                "s1": s1,
                "l_slots": l_slots,
                "had_opp": bool(opp_groups),
            }
            return ctx, vw_rgsc, act_l_np, act_o_np

        def _commit_pool_step(
            ctx: dict[str, Any],
            step_res: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]],
        ) -> None:
            nonlocal n_delayed_patched, n_delayed_ignored
            p = int(ctx["p"])
            slot_off = int(ctx["slot_off"])
            n_l = int(ctx["n_l"])
            s0 = int(ctx["s0"])
            s1 = int(ctx["s1"])
            l_slots = ctx["l_slots"]
            had_opp = bool(ctx["had_opp"])

            nxt_l, nxt_o, step_meta = step_res
            self.states[p] = (nxt_l, nxt_o, step_meta["next"])

            if n_l > 0:
                d_arr = np.asarray(step_meta["done"], dtype=np.uint8)
                tr_arr = np.asarray(step_meta["truncated"], dtype=np.uint8)
                rollout_buf.done_cpu[s0:s1] = d_arr[:n_l]
                rollout_buf.truncated_cpu[s0:s1] = tr_arr[:n_l]
                rollout_buf.outcome_cpu[s0:s1] = np.asarray(step_meta["outcome_actor"], dtype=np.float32)[:n_l]
                rollout_buf.vp_margin_cpu[s0:s1] = np.asarray(step_meta["vp_margin_actor"], dtype=np.float32)[:n_l]
                if "outcome_all" in step_meta:
                    rollout_buf.outcome_all_cpu[s0:s1] = np.asarray(step_meta["outcome_all"], dtype=np.float32)[:n_l]
                    rollout_buf.vp_margin_all_cpu[s0:s1] = np.asarray(step_meta["vp_margin_all"], dtype=np.float32)[:n_l]
                if (collect_aux or collect_inc_aux) and step_meta.get("final_aux"):
                    for local_i, fa in step_meta["final_aux"]:
                        rollout_buf.final_aux_by_idx[s0 + int(local_i)] = fa
                if (
                    self._pool_fracs[p] > 0.0
                    or had_opp
                    or (hasattr(self.pools[p], "has_vs_opponent_slots") and self.pools[p].has_vs_opponent_slots())
                ):
                    g_slots = l_slots + slot_off
                    ended = (d_arr[:n_l] != 0) | (tr_arr[:n_l] != 0)
                    last_learner_idx[g_slots] = np.where(ended, -1, np.arange(s0, s1, dtype=np.int32))
                    last_learner_ep[g_slots] = rollout_buf.episode_id_cpu[s0:s1]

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
                    final_aux_by_idx=rollout_buf.final_aux_by_idx if (collect_aux or collect_inc_aux) else None,
                    slot_offset=slot_off,
                )
                n_delayed_patched += pt
                n_delayed_ignored += ig

        if use_async and self._step_executor is not None:
            pending: list[tuple[Future[Any], dict[str, Any]] | None] = [None] * self.num_pools
            try:
                for _ in range(int(horizon)):
                    for p in range(self.num_pools):
                        if pending[p] is not None:
                            fut_prev, ctx_prev = pending[p]
                            pending[p] = None
                            _commit_pool_step(ctx_prev, fut_prev.result())
                        ctx, vw_rgsc, act_l_np, act_o_np = _infer_pool_step(p)
                        fut = self._step_executor.submit(
                            self._rust_step_pool, self.pools[p], vw_rgsc, act_l_np, act_o_np
                        )
                        pending[p] = (fut, ctx)
                for p in range(self.num_pools):
                    if pending[p] is not None:
                        fut_prev, ctx_prev = pending[p]
                        pending[p] = None
                        _commit_pool_step(ctx_prev, fut_prev.result())
            except Exception:
                for p in range(self.num_pools):
                    if pending[p] is not None:
                        try:
                            pending[p][0].result()
                        except Exception:
                            pass
                        pending[p] = None
                raise
        else:
            for _ in range(int(horizon)):
                for p in range(self.num_pools):
                    ctx, vw_rgsc, act_l_np, act_o_np = _infer_pool_step(p)
                    step_res = self._rust_step_pool(self.pools[p], vw_rgsc, act_l_np, act_o_np)
                    _commit_pool_step(ctx, step_res)

        t_rollout_done = time.perf_counter()

        # Real acting-state bootstrap ONLY (`encode_all_for_bootstrap_v21`, 1 row/env, ZERO `synth_turn` OOD!)
        boot_v_win_seat = np.zeros((self.total_envs, 4), dtype=np.float32)
        boot_v_mgn_seat = np.zeros((self.total_envs, 4), dtype=np.float32)
        boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
        boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
        boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
        boot_ep = np.zeros(self.total_envs, dtype=np.uint64)

        boot_futs: list[Future[Any]] | None = (
            [self._step_executor.submit(self.pools[p].encode_all_for_bootstrap_v21) for p in range(self.num_pools)]
            if (use_async and self._step_executor is not None)
            else None
        )
        chunk_sz = 1024
        for p in range(self.num_pools):
            off = p * self.envs_per_pool
            b_slab, b_meta = (
                boot_futs[p].result() if boot_futs is not None else self.pools[p].encode_all_for_bootstrap_v21()
            )
            b_rows = int(b_slab.get("batch_size", 0))
            b_act_p = np.asarray(b_meta["actor"], dtype=np.uint8)
            n_e = int(b_meta.get("n_envs", b_act_p.shape[0]))
            boot_actor[off : off + n_e] = b_act_p
            boot_is_turn[off : off + n_e] = np.asarray(b_meta["is_turn"], dtype=np.uint8)
            boot_crossed_opp[off : off + n_e] = np.asarray(b_meta["crossed_opp_turn"], dtype=np.uint8)
            boot_ep[off : off + n_e] = np.asarray(b_meta["episode_id"], dtype=np.uint64)
            if b_rows > 0:
                gb = _to_device_nested_batch(b_slab, self.device)
                pk_b = int(gb.get("pack_len", 1))
                vw_parts: list[np.ndarray] = []
                vm_parts: list[np.ndarray] = []
                with torch.no_grad():
                    for c0 in range(0, b_rows, chunk_sz):
                        c1 = min(b_rows, c0 + chunk_sz)
                        sub: dict[str, Any] = {
                            "encoder_version": 21,
                            "batch_size": c1 - c0,
                            "pack_len": pk_b,
                            "fp16_slab": gb["fp16_slab"][c0:c1],
                            "int_slab": {
                                "u8_slab": gb["int_slab"]["u8_slab"][c0:c1],
                                "i16_slab": gb["int_slab"]["i16_slab"][c0:c1],
                            },
                        }
                        if "priv_slab" in gb and isinstance(gb["priv_slab"], dict):
                            sub["priv_slab"] = {
                                "priv_sets": gb["priv_slab"]["priv_sets"][c0:c1],
                                "priv_fp16_slab": gb["priv_slab"]["priv_fp16_slab"][c0:c1],
                            }
                        if (
                            rollout_graph_runner is not None
                            and bool(getattr(rollout_graph_runner, "capture_value_graph", False))
                            and hasattr(rollout_graph_runner, "forward_value_only")
                        ):
                            vout = rollout_graph_runner.forward_value_only(
                                sub, value_head=value_head, device=self.device
                            )
                        else:
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                                vout = learner_net.forward_value_only(sub, pack_len=pk_b, value_head=value_head)
                        vw_parts.append(vout["v_win"].float().cpu().numpy())
                        vm_parts.append(vout["v_mgn"].float().cpu().numpy())
                vw_all = np.concatenate(vw_parts, axis=0)
                vm_all = np.concatenate(vm_parts, axis=0)
                slots_loc = np.arange(n_e, dtype=np.intp) + off
                boot_v_win_seat[slots_loc, b_act_p.astype(np.intp)] = vw_all
                boot_v_mgn_seat[slots_loc, b_act_p.astype(np.intp)] = vm_all

        n_tot = rollout_buf.cur_steps
        gae_res = compute_turn_gae_multiseat(
            n_envs=self.total_envs,
            tick_starts=rollout_buf.tick_starts,
            tick_ends=rollout_buf.tick_ends,
            slot_id=rollout_buf.slot_id_cpu[:n_tot],
            episode_id=rollout_buf.episode_id_cpu[:n_tot],
            actor=rollout_buf.actor_cpu[:n_tot],
            n_players=rollout_buf.n_players_cpu[:n_tot],
            is_turn=rollout_buf.is_turn_cpu[:n_tot],
            crossed_opp_turn=rollout_buf.crossed_opp_cpu[:n_tot],
            done=rollout_buf.done_cpu[:n_tot],
            truncated=rollout_buf.truncated_cpu[:n_tot],
            outcome=rollout_buf.outcome_cpu[:n_tot],
            vp_margin=rollout_buf.vp_margin_cpu[:n_tot],
            outcome_all=rollout_buf.outcome_all_cpu[:n_tot],
            vp_margin_all=rollout_buf.vp_margin_all_cpu[:n_tot],
            v_win=rollout_buf.v_win_cpu[:n_tot],
            v_mgn=rollout_buf.v_mgn_cpu[:n_tot],
            boot_v_win_seat=boot_v_win_seat,
            boot_v_mgn_seat=boot_v_mgn_seat,
            boot_actor=boot_actor,
            boot_is_turn=boot_is_turn,
            boot_crossed_opp=boot_crossed_opp,
            boot_ep=boot_ep,
            gamma=gamma,
            lam=lam,
            turn_gae=turn_gae,
            margin_reward_coef=margin_reward_coef,
            turn_number=rollout_buf.turn_number_cpu[:n_tot] if collect_aux else None,
            final_aux_by_idx=rollout_buf.final_aux_by_idx if collect_aux else None,
        )
        rollout_buf.set_gae_targets(
            gae_res.adv,
            gae_res.ret_win,
            gae_res.ret_mgn,
            gae_res.td_valid,
            aux_valid=gae_res.aux_valid,
            aux_scalars=gae_res.aux_scalars,
            aux_binary=gae_res.aux_binary,
            inc_aux_targets=None,
            inc_aux_weights=None,
        )
        vm = gae_res.td_valid > 0.5
        td_valid_frac = float(vm.mean()) if n_tot > 0 else 0.0
        v_mean_by_np: dict[str, dict[str, float]] = {}
        if int(vm.sum()) > 1:
            rw_v = gae_res.ret_win[vm]
            vw_v = rollout_buf.v_win_cpu[:n_tot][vm]
            var_rw = float(np.var(rw_v))
            ev_win = float(1.0 - np.var(rw_v - vw_v) / var_rw) if var_rw > 1e-8 else 0.0
            rm_v = gae_res.ret_mgn[vm]
            vm_v = rollout_buf.v_mgn_cpu[:n_tot][vm]
            var_rm = float(np.var(rm_v))
            ev_mgn = float(1.0 - np.var(rm_v - vm_v) / var_rm) if var_rm > 1e-8 else 0.0
            val_sat_frac = float((np.abs(vw_v) >= 0.80).mean())
            np_all = rollout_buf.n_players_cpu[:n_tot]
            vw_all_step = rollout_buf.v_win_cpu[:n_tot]
            vm_all_step = rollout_buf.v_mgn_cpu[:n_tot]
            for k_np in (2, 3, 4):
                mk = vm & (np_all == k_np)
                if mk.any():
                    v_mean_by_np[f"{k_np}P"] = {
                        "v_win": round(float(vw_all_step[mk].mean()), 4),
                        "v_mgn": round(float(vm_all_step[mk].mean()), 2),
                        "ret_win": round(float(gae_res.ret_win[mk].mean()), 4),
                        "ret_mgn": round(float(gae_res.ret_mgn[mk].mean()), 2),
                    }
        else:
            ev_win = ev_mgn = val_sat_frac = 0.0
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
            "td_valid_frac": td_valid_frac,
            "ev_win": ev_win,
            "ev_mgn": ev_mgn,
            "val_sat_frac": val_sat_frac,
            "v_mean_by_np": v_mean_by_np,
            "aux_cov": float((gae_res.aux_valid > 0.0).mean()) if gae_res.aux_valid is not None else 0.0,
        }


PipelinedV21PpoCollector = PipelinedV21UPpoCollector


class V21UMixedOpponentScheduler:
    """Coexisting Stratified PFSP (`opp_id=1`, incl. pinned 1.80B anchor) + Annealed External Opponents (`opp_id>=2`)."""

    def __init__(
        self,
        *,
        pfsp_frac: float,
        pfsp_start_decisions: int,
        ext_labels: list[str],
        ext_fracs: list[float],
        ext_start_decisions: int,
        ext_anneal_start_m: float = 0.0,
        ext_anneal_end_m: float = 0.0,
        ext_retire_wr: float = 0.0,
        ext_retire_min_games: int = 200,
    ) -> None:
        if len(ext_labels) != len(ext_fracs):
            raise ValueError(f"ext_labels len {len(ext_labels)} != ext_fracs len {len(ext_fracs)}")
        self.pfsp_frac = float(max(0.0, pfsp_frac))
        self.pfsp_start_decisions = int(max(0, pfsp_start_decisions))
        self.ext_start_decisions = int(max(0, ext_start_decisions))
        self.ext_anneal_start_m = float(ext_anneal_start_m)
        self.ext_anneal_end_m = float(ext_anneal_end_m)
        self.ext_retire_wr = float(ext_retire_wr)
        self.ext_retire_min_games = int(max(1, ext_retire_min_games))

        self.has_pfsp: bool = self.pfsp_frac > 0.0
        self.group_labels: dict[int, str] = {}
        self.ext_base_fracs: dict[int, float] = {}
        self.ext_retired: dict[int, bool] = {}
        self.wr_windows: dict[int, deque[float]] = {}
        self.total_games: dict[int, int] = {}
        self.total_wins: dict[int, float] = {}

        if self.has_pfsp:
            self.group_labels[1] = "pfsp"
            self.wr_windows[1] = deque(maxlen=400)
            self.total_games[1] = 0
            self.total_wins[1] = 0.0

        for idx, (raw_lbl, frac) in enumerate(zip(ext_labels, ext_fracs)):
            oid = 2 + idx
            lbl = str(raw_lbl)
            if lbl in self.group_labels.values():
                lbl = f"{lbl}#{oid}"
            self.group_labels[oid] = lbl
            self.ext_base_fracs[oid] = float(max(0.0, frac))
            self.ext_retired[oid] = False
            self.wr_windows[oid] = deque(maxlen=400)
            self.total_games[oid] = 0
            self.total_wins[oid] = 0.0

    def _ext_anneal_mult(self, total_dec: int) -> float:
        if self.ext_anneal_end_m <= self.ext_anneal_start_m:
            return 1.0
        s_dec = self.ext_anneal_start_m * 1e6
        e_dec = self.ext_anneal_end_m * 1e6
        if float(total_dec) <= s_dec:
            return 1.0
        if float(total_dec) >= e_dec:
            return 0.0
        return max(0.0, 1.0 - (float(total_dec) - s_dec) / (e_dec - s_dec))

    def compute_active_groups(self, total_dec: int, league_size: int) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        if self.has_pfsp and self.pfsp_frac > 0.0 and total_dec >= self.pfsp_start_decisions and league_size > 0:
            out.append((1, self.pfsp_frac))
        if total_dec >= self.ext_start_decisions:
            mult = self._ext_anneal_mult(total_dec)
            if mult > 1e-6:
                for oid, base_f in self.ext_base_fracs.items():
                    if self.ext_retired.get(oid, False):
                        continue
                    eff_f = base_f * mult
                    if eff_f >= 0.005:
                        out.append((oid, eff_f))
        return out

    def record_audits(
        self,
        audits: list[dict[str, Any]],
        league: StratifiedPFSPLeague | None,
        pfsp_rot_gen: int,
        gen_to_snap: dict[int, int] | None = None,
    ) -> list[str]:
        pfsp_by_snap: dict[int, list[float]] = {}
        pfsp_active_wins = 0.0
        pfsp_active_games = 0
        retired_msgs: list[str] = []
        for g in audits:
            if g.get("is_selfplay", True) or g.get("truncated", False) or g.get("is_rgsc_restart", False):
                continue
            oid = int(g.get("opp_id", 0))
            if oid not in self.wr_windows:
                continue
            n_p_g = len(g.get("seats", ()))
            ls = int(g.get("learner_seat", 0))
            if n_p_g > 2 and "outcome_learner" in g:
                # Zero-sum hybrid rank score mapped so equal-skill == 0.50!
                y = max(0.0, min(1.0, 0.5 + 0.5 * float(g["outcome_learner"])))
            else:
                w = g.get("winners", [])
                y = (1.0 / float(len(w))) if (ls in w and len(w) > 0) else 0.0
            self.wr_windows[oid].append(y)
            self.total_games[oid] += 1
            self.total_wins[oid] = float(self.total_wins.get(oid, 0.0)) + y
            if oid == 1:
                gid = int(g.get("opp_snap_id", 0))
                if gen_to_snap is not None and gid in gen_to_snap:
                    sid = int(gen_to_snap[gid])
                    acc = pfsp_by_snap.get(sid)
                    if acc is None:
                        pfsp_by_snap[sid] = [y, 1.0]
                    else:
                        acc[0] += y
                        acc[1] += 1.0
                elif gid == int(pfsp_rot_gen) and pfsp_rot_gen > 0:
                    pfsp_active_wins += y
                    pfsp_active_games += 1
            elif oid >= 2 and self.ext_retire_wr > 0.0 and not self.ext_retired.get(oid, False):
                if (
                    self.total_games[oid] >= self.ext_retire_min_games
                    and len(self.wr_windows[oid]) >= min(400, self.ext_retire_min_games)
                ):
                    r_wr = float(sum(self.wr_windows[oid])) / float(len(self.wr_windows[oid]))
                    if r_wr >= self.ext_retire_wr:
                        self.ext_retired[oid] = True
                        retired_msgs.append(
                            f"[A22U EXT-OPP RETIRED] opp_id={oid} ({self.group_labels[oid]}) "
                            f"rolling_wr={r_wr:.3f} >= {self.ext_retire_wr:.3f} over {len(self.wr_windows[oid])}g"
                        )
        if league is not None:
            for sid, (sw, sg) in pfsp_by_snap.items():
                league.record_vs_snap(sid, sw, int(sg))
            if pfsp_active_games > 0:
                league.record_vs_active(pfsp_active_wins, pfsp_active_games)
        return retired_msgs

    def group_wr_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for oid, dq in self.wr_windows.items():
            lbl = self.group_labels[oid]
            wr = float(sum(dq)) / float(len(dq)) if dq else -1.0
            tot_g = int(self.total_games[oid])
            tot_w = float(self.total_wins.get(oid, 0.0))
            cum_wr = (tot_w / float(tot_g)) if tot_g > 0 else -1.0
            out[lbl] = {
                "opp_id": oid,
                "wr": round(wr, 4),
                "win_g": len(dq),
                "cum_wr": round(cum_wr, 4),
                "tot_w": round(tot_w, 1),
                "tot_g": tot_g,
                "retired": bool(self.ext_retired.get(oid, False)),
            }
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "ext_retired": {str(k): bool(v) for k, v in self.ext_retired.items()},
            "total_games": {str(k): int(v) for k, v in self.total_games.items()},
            "total_wins": {str(k): float(v) for k, v in self.total_wins.items()},
        }

    def load_state_dict(self, sd: dict[str, Any] | None) -> None:
        if not sd or not isinstance(sd, dict):
            return
        for k, v in (sd.get("ext_retired") or {}).items():
            oid = int(k)
            if oid in self.ext_retired:
                self.ext_retired[oid] = bool(v)
        for k, v in (sd.get("total_games") or {}).items():
            oid = int(k)
            if oid in self.total_games:
                self.total_games[oid] = int(v)
        for k, v in (sd.get("total_wins") or {}).items():
            oid = int(k)
            if oid in self.total_games:
                self.total_wins[oid] = float(v)


def _summarize_universal_audits_by_np(audits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_np: dict[int, list[dict[str, Any]]] = {}
    for g in audits:
        np_g = len(g.get("seats", ()))
        if np_g in (2, 3, 4):
            by_np.setdefault(np_g, []).append(g)
    out: dict[str, dict[str, Any]] = {}
    for np_g, lst in sorted(by_np.items()):
        s = _summarize_audits(lst)
        out[f"{np_g}P"] = {
            "games": int(s.get("games", 0)),
            "trunc": int(s.get("truncated", 0)),
            "avg_vp": float(s.get("avg_vp", 0.0)),
            "avg_turns": float(s.get("avg_turns", 0.0)),
            "ef": float(s.get("ef", 0.0)),
        }
    return out


def ppo_update_v21u(
    model: Any,
    optimizer: torch.optim.Optimizer,
    rollout_buf: V21UGpuRolloutBuffer,
    rng: np.random.Generator,
    *,
    epochs: int = 1,
    minibatch_size: int = 4096,
    surrogate: str = "ppo",
    clip_eps: float = 0.2,
    dual_clip: float = 3.0,
    target_kl: float = 0.03,
    ent_coef: float = 0.012,
    val_coef: float = 0.50,
    mgn_coef: float = 0.25,
    aux_coef: float = 0.02,
    logit_z_coef: float = 0.0015,
    build_ent_scale: float = 0.15,
    intra_logit_z_weight: float = 0.05,
    decouple_uow_ent: bool = True,
    max_grad_norm: float = 1.5,
    use_bf16: bool = True,
    value_epochs: int = 0,
    kl_check_every: int = 8,
    anchor_net: Any | None = None,
    anchor_kl_coef: float = 0.0,
) -> dict[str, Any]:
    """Native `FastArkNovaV21UFPNet` (`enc_v21u`, `max_seats=4`) PPO update on `V21UGpuRolloutBuffer`."""
    from python.ppo.model_v21u_fp import V21U_FP_VAL_RL_PREFIXES

    model.train()
    n_tot = int(rollout_buf.cur_steps)
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    t0 = time.perf_counter()

    td_m = rollout_buf.td_valid[:n_tot]
    td_sum = td_m.sum()
    td_denom = td_sum.clamp_min(1.0)
    adv_raw = rollout_buf.adv[:n_tot]
    mean_a = (adv_raw * td_m).sum() / td_denom
    std_a = torch.sqrt((((adv_raw - mean_a) ** 2) * td_m).sum() / td_denom + 1e-8)
    ret_raw = rollout_buf.ret_win[:n_tot]
    mean_r = (ret_raw * td_m).sum() / td_denom
    std_r = torch.sqrt((((ret_raw - mean_r) ** 2) * td_m).sum() / td_denom + 1e-12)
    valid_cnt, std_r_val, std_a_val = torch.stack((td_sum, std_r, std_a)).cpu().tolist()
    has_pol_signal = False
    if valid_cnt > 1.5 and std_r_val >= 0.02 and std_a_val >= 1e-3:
        has_pol_signal = True
        rollout_buf.adv[:n_tot] = torch.where(td_m > 0.5, (adv_raw - mean_a) / std_a, torch.zeros_like(adv_raw))
    elif valid_cnt > 1.5:
        rollout_buf.adv[:n_tot].zero_()

    pol_enc_params: list[torch.Tensor] = []
    val_only_params: list[torch.Tensor] = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(V21U_FP_VAL_RL_PREFIXES):
            val_only_params.append(p)
        else:
            pol_enc_params.append(p)
    all_main_params = pol_enc_params + val_only_params

    theta_0: list[torch.Tensor] | None = None
    if float(target_kl) > 0.0 and has_pol_signal and all_main_params:
        with torch.no_grad():
            theta_0 = [p.detach().clone() for p in all_main_params]

    stat_acc = torch.zeros(14, dtype=torch.float32, device=dev)
    max_raw_logit_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    zero_scalar = torch.zeros((), dtype=torch.float32, device=dev)
    inf_scalar = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
    grad_steps = 0
    val_grad_steps = 0
    nan_skips = 0
    kl_stopped = False
    kl_abort = False
    kl_max_win = 0.0

    n_mb = max(1, int(round(float(n_tot) / float(max(1, minibatch_size)))))
    kl_stride = max(1, int(kl_check_every))
    for ep in range(int(epochs)):
        do_val = (int(value_epochs) <= 0) or (ep < int(value_epochs))
        if (not has_pol_signal) and (not do_val):
            break
        perm = rng.permutation(n_tot)
        chunks = np.array_split(perm, n_mb)
        prepared_mbs = rollout_buf.prepare_epoch_minibatches(chunks)
        ep_kl_sum = 0.0
        ep_kl_cnt = 0
        win_kl_sum = 0.0
        win_kl_cnt = 0

        for b0, b1, m0, m1, mb_pk in prepared_mbs:
            batch, targets, mb_pk = rollout_buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
            b_sz = int(b1 - b0)
            td_v = targets["td_valid"].float()

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                out = model.forward_train_v21(
                    batch,
                    pack_len=mb_pk,
                    build_entropy_intra_scale=float(build_ent_scale),
                    decouple_build_cat=True,
                    intra_logit_z_weight=float(intra_logit_z_weight),
                    decouple_uow_ent=bool(decouple_uow_ent),
                    compute_obs_value=False,
                    compute_value=bool(do_val),
                )

            mb_logp = out["logp"].float()
            own = out["owner"].long()
            new_chosen_logp = mb_logp.index_select(0, targets["chosen_in_mb"])
            pol_loss, mb_kl, mb_clip = compute_policy_surrogate(
                new_chosen_logp,
                targets["old_logp"],
                targets["adv"],
                surrogate=surrogate,
                clip_eps=clip_eps,
                dual_clip=dual_clip,
            )
            ent_mean = out["entropy"].float().mean()
            lz_loss = out["logit_z_loss"].float().mean() if "logit_z_loss" in out else zero_scalar
            lz_mean = out["logit_z_mean"].float() if "logit_z_mean" in out else lz_loss.detach()
            mb_anchor_kl = zero_scalar

            total_loss = zero_scalar
            if has_pol_signal:
                total_loss = total_loss + pol_loss - float(ent_coef) * ent_mean
                if float(logit_z_coef) > 0.0:
                    total_loss = total_loss + float(logit_z_coef) * lz_loss
                if anchor_net is not None and float(anchor_kl_coef) > 0.0:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        anc_logp = anchor_net.forward_policy_only(batch, pack_len=mb_pk)["logp"]
                    mb_anchor_kl = compute_ragged_kl_div(mb_logp, anc_logp.detach(), own, b_sz)
                    total_loss = total_loss + float(anchor_kl_coef) * mb_anchor_kl

            v_loss = zero_scalar
            m_loss = zero_scalar
            mb_val_sat = zero_scalar
            mb_aux_loss = zero_scalar
            if do_val:
                v_loss, m_loss = model.vrl_value_loss(
                    out, targets["ret_win"].float(), targets["ret_mgn"].float(), mask=td_v
                )
                total_loss = total_loss + float(val_coef) * v_loss + float(mgn_coef) * m_loss
                with torch.no_grad():
                    vw_p = out["v_win"].detach().float()
                    mb_val_sat = ((vw_p.abs() >= 0.80).float() * td_v).sum() / td_v.sum().clamp_min(1.0)
                if float(aux_coef) > 0.0 and "aux_valid" in targets and out.get("aux_binary") is not None:
                    am = targets["aux_valid"].float()
                    am_sum = am.sum().clamp_min(1.0)
                    abin = F.binary_cross_entropy_with_logits(
                        out["aux_binary"].float(), targets["aux_binary"].float(), reduction="none"
                    ).mean(dim=1)
                    mb_aux_loss = (abin * am).sum() / am_sum
                    total_loss = total_loss + float(aux_coef) * mb_aux_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            gn_pol = (
                torch.nn.utils.clip_grad_norm_(pol_enc_params, float(max_grad_norm))
                if pol_enc_params
                else zero_scalar
            )
            gn_val = (
                torch.nn.utils.clip_grad_norm_(val_only_params, float(max_grad_norm))
                if (do_val and val_only_params)
                else zero_scalar
            )

            fin_ok = torch.isfinite(total_loss.detach().float() + gn_pol.detach().float() + gn_val.detach().float())
            chk_kl = float(torch.where(fin_ok, mb_kl.detach().float(), inf_scalar).item())
            if not math.isfinite(chk_kl):
                optimizer.zero_grad(set_to_none=True)
                nan_skips += 1
                continue
            if float(target_kl) > 0.0 and has_pol_signal and theta_0 is not None and chk_kl > 4.0 * float(target_kl):
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    torch._foreach_copy_(all_main_params, theta_0)
                    for st in optimizer.state.values():
                        if isinstance(st, dict) and isinstance(st.get("exp_avg"), torch.Tensor):
                            st["exp_avg"].zero_()
                kl_max_win = max(kl_max_win, chk_kl)
                kl_abort = True
                kl_stopped = True
                break

            optimizer.step()
            grad_steps += 1
            if do_val:
                val_grad_steps += 1
            ep_kl_sum += chk_kl
            ep_kl_cnt += 1
            win_kl_sum += chk_kl
            win_kl_cnt += 1
            with torch.no_grad():
                stat_acc[0].add_(pol_loss.detach())
                stat_acc[1].add_(v_loss.detach())
                stat_acc[2].add_(m_loss.detach())
                stat_acc[3].add_(ent_mean.detach())
                stat_acc[4].add_(mb_kl.detach())
                stat_acc[5].add_(mb_clip.detach())
                stat_acc[6].add_(gn_pol.detach().float())
                stat_acc[7].add_(gn_val.detach().float())
                stat_acc[8].add_(lz_mean.detach())
                stat_acc[9].add_(mb_anchor_kl.detach())
                stat_acc[10].add_(mb_val_sat.detach())
                stat_acc[11].add_(mb_aux_loss.detach())
                st_t = out.get("state")
                if st_t is not None:
                    stat_acc[12].add_(st_t.detach().float().pow(2).mean().sqrt())
                rl_t = out.get("raw_logits")
                if rl_t is not None and rl_t.numel() > 0:
                    max_raw_logit_gpu = torch.maximum(max_raw_logit_gpu, rl_t.detach().float().abs().max())

            if float(target_kl) > 0.0 and has_pol_signal and win_kl_cnt >= kl_stride:
                win_kl = win_kl_sum / float(win_kl_cnt)
                kl_max_win = max(kl_max_win, win_kl)
                if win_kl > 1.5 * float(target_kl):
                    kl_stopped = True
                    break
                win_kl_sum = 0.0
                win_kl_cnt = 0

        if kl_stopped:
            break
        if (
            float(target_kl) > 0.0
            and has_pol_signal
            and ep_kl_cnt > 0
            and (ep + 1 < int(epochs))
            and (ep_kl_sum / float(ep_kl_cnt)) > float(target_kl)
        ):
            kl_stopped = True
            break

    st_raw = stat_acc.cpu().numpy()
    pol_den = float(max(1, grad_steps))
    val_den = float(max(1, val_grad_steps))
    ret_d: dict[str, Any] = {
        "train_s": time.perf_counter() - t0,
        "grad_steps": float(grad_steps),
        "val_grad_steps": float(val_grad_steps),
        "nan_skips": float(nan_skips),
        "loss_pol": float(st_raw[0] / pol_den),
        "loss_val": float(st_raw[1] / val_den),
        "loss_mgn": float(st_raw[2] / val_den),
        "entropy": float(st_raw[3] / pol_den),
        "approx_kl": float(st_raw[4] / pol_den),
        "kl_max_win": float(max(kl_max_win, st_raw[4] / pol_den)),
        "clip_frac": float(st_raw[5] / pol_den),
        "grad_norm": float(st_raw[6] / pol_den),
        "grad_norm_val": float(st_raw[7] / val_den),
        "logit_z": float(st_raw[8] / pol_den),
        "anchor_kl": float(st_raw[9] / pol_den),
        "val_sat_frac": float(st_raw[10] / val_den) if val_grad_steps > 0 else 0.0,
        "loss_aux": float(st_raw[11] / val_den),
        "state_rms": float(st_raw[12] / pol_den),
        "max_raw_logit": float(max_raw_logit_gpu.item()),
        "kl_stopped": float(1.0 if kl_stopped else 0.0),
        "kl_abort": float(1.0 if kl_abort else 0.0),
    }
    if hasattr(model, "v21_health_stats"):
        ret_d.update(model.v21_health_stats())
    return ret_d


def run_arkos22u_ppo_main(
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    run_dir: Path,
) -> None:
    """End-to-end Universal (`2P/3P/4P` x `Base/Marine/Draft/Peaceful` x `25 Maps`) `v21u_fp` PPO loop."""
    from python.ppo.graft_22_to_22u import graft_22_to_22u
    from python.ppo.model_v21u_fp import (
        V21U_FP_SIDE_PREFIXES,
        build_v21u_fp_optimizer,
        is_v21u_fp_checkpoint,
        load_v21u_fp_checkpoint,
        save_v21u_fp_checkpoint,
        set_v21u_backbone_frozen,
    )

    if bool(getattr(args, "fused_adam", False)):
        print("[A22U WARN] Ignoring --fused-adam (standard AdamW fused=False strictly enforced).", flush=True)

    rgsc_prob = float(getattr(args, "rgsc_restart_prob", 0.0))
    if rgsc_prob < 0.0 or rgsc_prob > 0.25 + 1e-9:
        raise ValueError(f"--rgsc-restart-prob must lie in [0.0, 0.25], got {rgsc_prob}")

    assert_safe_training_seed(int(args.seed), span=max(1, int(args.num_pools) * int(args.envs_per_pool)), name="seed")
    assert_safe_training_seed(int(args.dev_seed_base), span=64, name="dev_seed_base")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed) + 17)

    map_pool = parse_map_pool_arg(args.map_pool)
    init_map_w: list[float] = []
    if args.map_weights.strip():
        mw_tok = args.map_weights.strip().lower()
        if mw_tok in ("family_balanced", "family", "17family"):
            init_map_w = list(arknova_rs.family_balanced_weights(map_pool))
        else:
            init_map_w = [float(x.strip()) for x in args.map_weights.split(",") if x.strip()]
            if len(init_map_w) != len(map_pool):
                raise ValueError(f"--map-weights len {len(init_map_w)} != --map-pool len {len(map_pool)}")

    pc_probs = (
        [float(x.strip()) for x in args.player_count_probs.split(",") if x.strip()]
        if args.player_count_probs.strip()
        else None
    )
    rs_probs = (
        [float(x.strip()) for x in args.ruleset_probs.split(",") if x.strip()]
        if args.ruleset_probs.strip()
        else None
    )
    pr_probs = (
        [float(x.strip()) for x in args.promo_probs.split(",") if x.strip()]
        if args.promo_probs.strip()
        else None
    )

    _u22_ema_fast_pfx = tuple(f"{pfx}." for pfx in V21U_FP_SIDE_PREFIXES)
    native_vgs = float(args.val_enc_grad_scale) if float(args.val_enc_grad_scale) >= 0.0 else 0.50

    ckpt_raw: dict[str, Any] | None = None
    resume_meta: dict[str, Any] = {}
    total_dec = 0
    update_idx = 0

    if args.resume:
        model, meta, ckpt_raw = load_v21u_fp_checkpoint(
            args.resume, device, use_ema=False, strict_v21_inputs=True, return_raw=True
        )
        resume_meta = dict(meta)
        model.val_enc_grad_scale = native_vgs
        model.fixed_board_id = None
        model.base_ppo_cfg["fixed_board_id"] = None
        model.cfg["fixed_board_id"] = None
        ema = ModelEMA(model, decay=float(args.ema_decay), extra_fast_prefixes=_u22_ema_fast_pfx)
        ema_sd = ckpt_raw.get("ema_model") if ckpt_raw.get("ema_model") is not None else ckpt_raw.get("ema")
        if ema_sd is not None:
            ema.ema.load_state_dict(ema_sd, strict=True)
            ema.updates = int(ckpt_raw.get("ema_updates", 0))
            if "ema_slice_updates" in ckpt_raw:
                ema.slice_updates = int(ckpt_raw["ema_slice_updates"])
        ema.ema.fixed_board_id = None
        total_dec = int(meta.get("total_decisions", 0))
        update_idx = int(meta.get("update", 0))
    elif args.init_from:
        if is_v21u_fp_checkpoint(args.init_from):
            model, init_meta = load_v21u_fp_checkpoint(
                args.init_from, device, use_ema=True, strict_v21_inputs=True
            )
            init_tag = "LOAD-V21UFP"
        else:
            model, init_meta = graft_22_to_22u(
                args.init_from, None, use_ema=True, refresh_oracle_tables=False
            )
            model = model.to(device)
            init_tag = "GRAFT-2P-TO-4P"
        model.ban_upgrade_word_id = -1
        model.ban_upgrade_card = ""
        model.val_enc_grad_scale = native_vgs
        model.fixed_board_id = None
        model.base_ppo_cfg["fixed_board_id"] = None
        model.cfg["fixed_board_id"] = None
        ema_init_u = int(args.ema_init_updates) if int(args.ema_init_updates) >= 0 else 1000
        ema = ModelEMA(
            model,
            decay=float(args.ema_decay),
            init_updates=ema_init_u,
            extra_fast_prefixes=_u22_ema_fast_pfx,
        )
        ema.ema.fixed_board_id = None
        if not bool(getattr(args, "no_refresh_static_tables", False)):
            ref_m = model.refresh_static_tables_from_oracle()
            ema.ema.refresh_static_tables_from_oracle()
            print(
                f"[V21U-FP STATIC-TABLES REFRESH] cards={ref_m['card_rows_changed']} "
                f"| boards={ref_m['board_rows_changed']} | v19={ref_m.get('v19_rows_changed', 0)} "
                f"| oracle={ref_m['oracle_encode_file']}",
                flush=True,
            )
        print(
            f"[V21U-FP {init_tag}] Loaded {args.init_from} "
            f"(src_dec={int(init_meta.get('total_decisions', 0)):,}) -> reset dec=0, vgs={native_vgs:.3f}, "
            f"new_lr={float(args.new_param_lr_mult):.2f}x, hex_lr={float(args.hex_lr_mult):.2f}x",
            flush=True,
        )
    else:
        raise ValueError(
            "--arch v21u_fp requires --init-from <v21u_fp or 2p v21_fp checkpoint> (or --resume <v21u_fp checkpoint>)!"
        )

    freeze_cutoff_dec = int(round(max(0.0, float(args.freeze_backbone_m)) * 1e6))
    backbone_frozen = bool(freeze_cutoff_dec > 0 and total_dec < freeze_cutoff_dec)
    unfreeze_update_idx = int(resume_meta.get("unfreeze_update_idx", update_idx if not backbone_frozen else 0))

    optimizer, use_fused_adam = build_v21u_fp_optimizer(
        model,
        lr=float(args.lr),
        new_param_lr_mult=float(args.new_param_lr_mult),
        hex_lr_mult=float(args.hex_lr_mult),
        val_lr_mult=float(args.val_lr_mult),
        weight_decay=float(args.weight_decay),
        freeze_backbone=backbone_frozen,
        device=device,
    )
    assert not use_fused_adam, "Standard AdamW (fused=False) must be enforced!"
    if ckpt_raw is not None and "optimizer" in ckpt_raw:
        try:
            target_pg_meta = [
                (
                    float(pg.get("lr_mult", 1.0)),
                    float(pg.get("weight_decay", 0.0)),
                    pg.get("role"),
                    pg.get("group_tag"),
                )
                for pg in optimizer.param_groups
            ]
            optimizer.load_state_dict(ckpt_raw["optimizer"])
            for pg, (tgt_mult, tgt_wd, tgt_role, tgt_tag) in zip(optimizer.param_groups, target_pg_meta):
                pg["fused"] = False
                pg["lr_mult"] = tgt_mult
                pg["weight_decay"] = tgt_wd
                if tgt_role is not None:
                    pg["role"] = tgt_role
                if tgt_tag is not None:
                    pg["group_tag"] = tgt_tag
            for st in optimizer.state.values():
                if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor) and st["step"].is_cuda:
                    st["step"] = st["step"].cpu()
        except ValueError as exc:
            print(f"[A22U RESUME WARN] Optimizer state mismatch ({exc}); starting fresh AdamW.", flush=True)
    ckpt_raw = None

    anchor_net: Any | None = None
    if args.anchor_ckpt.strip() and float(args.anchor_kl_start) > 0.0:
        if is_v21u_fp_checkpoint(args.anchor_ckpt.strip()):
            anchor_net, _ = load_v21u_fp_checkpoint(args.anchor_ckpt.strip(), device, use_ema=True)
        else:
            anchor_net, _ = graft_22_to_22u(args.anchor_ckpt.strip(), None, use_ema=True)
            anchor_net = anchor_net.to(device)
        anchor_net.eval()
        for p in anchor_net.parameters():
            p.requires_grad_(False)

    rollout_cg_runner, allow_rocm_cg = build_arkos22_rollout_graph_runner(
        model,
        device=device,
        use_bf16=use_bf16,
        mode=str(args.rollout_cuda_graph),
        capture_value_graph=True,
    )

    e_ckpts = [c.strip() for c in args.ext_opp_ckpts.split(",") if c.strip()] if args.ext_opp_ckpts.strip() else []
    e_fracs = (
        [float(x.strip()) for x in args.ext_opp_fracs.split(",") if x.strip()]
        if args.ext_opp_fracs.strip()
        else [0.10] * len(e_ckpts)
    )
    if len(e_fracs) != len(e_ckpts):
        raise ValueError(f"--ext-opp-fracs len {len(e_fracs)} != --ext-opp-ckpts len {len(e_ckpts)}")

    e_labels: list[str] = []
    seen_e_lbls: set[str] = {"pfsp"}
    for idx_lbl, cp in enumerate(e_ckpts, start=2):
        lbl = Path(cp).stem
        if lbl in seen_e_lbls:
            lbl = f"{Path(cp).parent.name}/{lbl}"
        if lbl in seen_e_lbls:
            lbl = f"{lbl}#{idx_lbl}"
        seen_e_lbls.add(lbl)
        e_labels.append(lbl)

    use_pfsp = float(args.pool_fraction) > 0.0
    opp_sched: V21UMixedOpponentScheduler | None = None
    opp_pool: Any | None = None
    if use_pfsp or e_ckpts:
        opp_sched = V21UMixedOpponentScheduler(
            pfsp_frac=float(args.pool_fraction),
            pfsp_start_decisions=int(args.pool_start_decisions),
            ext_labels=e_labels,
            ext_fracs=e_fracs,
            ext_start_decisions=int(args.ext_opp_start_decisions),
            ext_anneal_start_m=float(args.ext_opp_anneal_start_m),
            ext_anneal_end_m=float(args.ext_opp_anneal_end_m),
            ext_retire_wr=float(args.ext_opp_retire_wr),
            ext_retire_min_games=int(args.ext_opp_retire_min_games),
        )
        if resume_meta.get("mixed_opp_state") is not None:
            opp_sched.load_state_dict(resume_meta.get("mixed_opp_state"))
        opp_pool = build_three_gen_opp_pool(
            device,
            bf16=use_bf16,
            fast_inference=True,
            use_cuda_graph=(rollout_cg_runner is not None),
            allow_rocm=allow_rocm_cg,
        )
        if use_pfsp:
            pfsp_shell = copy.deepcopy(ema.ema).to(device).eval()
            for p in pfsp_shell.parameters():
                p.requires_grad_(False)
            opp_pool.register_model(1, pfsp_shell, name="pfsp_v21u", expected_version=21)
        for idx_e, c_path in enumerate(e_ckpts, start=2):
            opp_pool.register_opponent(idx_e, c_path, use_ema=True)

    league = StratifiedPFSPLeague(seed=int(args.seed) + 31)
    if args.anchor_pfsp_ckpt.strip() and use_pfsp:
        anc_p = args.anchor_pfsp_ckpt.strip()
        if is_v21u_fp_checkpoint(anc_p):
            anc_cpu, anc_meta = load_v21u_fp_checkpoint(anc_p, torch.device("cpu"), use_ema=True)
        else:
            anc_cpu, anc_meta = graft_22_to_22u(anc_p, None, use_ema=True)
        sid_anc = league.add_ema_snapshot(anc_cpu, int(anc_meta.get("total_decisions", 0)), milestone=True, pinned=True)
        del anc_cpu
        print(f"[A22U PINNED PFSP ANCHOR] Pinned {anc_p} as snap_id={sid_anc} (never evicted).", flush=True)
    elif bool(getattr(args, "pin_init_pfsp_anchor", False)) and use_pfsp and not args.resume:
        sid_anc = league.add_ema_snapshot(ema.ema, 0, milestone=True, pinned=True)
        print(f"[A22U PINNED PFSP ANCHOR] Pinned initial grafted EMA as snap_id={sid_anc} (never evicted).", flush=True)

    if args.resume and use_pfsp:
        def _u22_ema_m_key(p: Path) -> float:
            m = re.search(r"ema_([0-9]+(?:\.[0-9]+)?)M\.pt$", p.name)
            return float(m.group(1)) if m else 0.0

        for mp in sorted(run_dir.glob("ema_*M.pt"), key=_u22_ema_m_key):
            try:
                m_net, m_meta = load_v21u_fp_checkpoint(mp, torch.device("cpu"), use_ema=True)
                league.add_ema_snapshot(m_net, int(m_meta.get("total_decisions", 0)), milestone=True)
            except Exception:
                pass
        league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
        n_restored = restore_league_meta(league, resume_meta.get("league_state"))
        if n_restored > 0:
            print(f"[A22U RESUME] Restored PFSP WR metadata for {n_restored}/{league.size} snapshots.", flush=True)
    elif use_pfsp and league.size == 0 and total_dec >= int(args.pool_start_decisions):
        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)

    effective_env_seed = (
        int(args.seed) ^ ((int(update_idx) * 0x9E37_79B9) & 0xFFFF_FFFF)
        if (args.resume and update_idx > 0)
        else int(args.seed)
    )
    init_asym_prob = (
        float(args.asym_selfplay_prob)
        if float(total_dec) >= float(args.asym_start_m) * 1e6
        else 0.0
    )
    init_groups = opp_sched.compute_active_groups(total_dec, league.size) if opp_sched is not None else []
    pfsp_rot_gen = 0
    pfsp_gen_to_snap: dict[int, int] = {}
    updates_since_rotate = 0

    max_steps = int(args.num_pools) * int(args.envs_per_pool) * int(args.horizon)
    rollout_buf = V21UGpuRolloutBuffer(
        max_steps=max_steps,
        device=device,
        privileged=True,
        pack_len_align=int(args.pack_len_align),
        collect_inc_aux=False,
    )
    collector = PipelinedV21UPpoCollector(
        envs_per_pool=int(args.envs_per_pool),
        base_seed=effective_env_seed,
        num_threads=int(args.threads),
        privileged=True,
        pool_fraction=float(args.pool_fraction),
        max_decisions=int(args.max_decisions),
        device=device,
        init_pool_active=bool(init_groups),
        num_pools=int(args.num_pools),
        map_pool=map_pool,
        map_weights=init_map_w,
        asym_selfplay_prob=init_asym_prob,
        asym_excluded_maps=(["map0", "plana"] if args.asym_exclude_tier_s else None),
        pack_len_align=int(args.pack_len_align),
        collect_inc_aux=False,
        max_seats=4,
        player_count_probs=pc_probs,
        ruleset_probs=rs_probs,
        promo_probs=pr_probs,
        rgsc_restart_prob=rgsc_prob,
        rgsc_min_turn=int(args.rgsc_min_turn),
        rgsc_max_turn=int(args.rgsc_max_turn),
        rgsc_max_buf=int(args.rgsc_max_buf),
        rgsc_selfplay_only=(not bool(args.no_rgsc_selfplay_only)),
        randomize_simultaneous_order=bool(args.randomize_simultaneous_order),
        async_overlap=(not bool(args.no_async_overlap)),
    )
    if opp_pool is not None:
        collector.sync_opp_pool(opp_pool)
        if any(oid == 1 for oid, _ in init_groups):
            _ch0 = refresh_v21_pfsp_opponent(opp_pool, league, device)
            if _ch0 is not None:
                pfsp_rot_gen += 1
                pfsp_gen_to_snap[pfsp_rot_gen] = int(_ch0.snap_id)
                collector.set_opp_snap_id(1, pfsp_rot_gen)
        if init_groups:
            collector.set_group_fractions(init_groups, immediate=True)

    if int(args.stagger_rounds) > 0 and int(args.stagger_horizon) > 0:
        stag_s = collector.stagger_envs(
            model,
            opp_pool,
            rounds=int(args.stagger_rounds),
            horizon=int(args.stagger_horizon),
            use_bf16=use_bf16,
            rollout_graph_runner=rollout_cg_runner,
        )
        print(f"[A22U STAGGER] R={args.stagger_rounds}x{args.stagger_horizon} ({stag_s:.2f}s)", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    n_train_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[ARKOS22U-PPO INIT] arch=v21u_fp params={n_params:,} (trainable={n_train_now:,}, freeze_m={args.freeze_backbone_m:.1f}) | "
        f"max_seats=4 maps={len(map_pool)} pc={pc_probs} rs={rs_probs} pr={pr_probs} | "
        f"envs={args.num_pools}x{args.envs_per_pool}x{args.horizon}={max_steps:,}/upd | "
        f"mb={args.minibatch_size} ep={args.epochs} lr={args.lr:.2e} new_mult={args.new_param_lr_mult:.1f}x hex={args.hex_lr_mult:.2f}x | "
        f"pfsp={args.pool_fraction:.2f}@{args.pool_start_decisions/1e6:.0f}M(sz={league.size}) ext={sum(e_fracs):.2f}({len(e_ckpts)}) "
        f"rgsc={rgsc_prob:.2f} fused=False",
        flush=True,
    )

    pending_milestones: list[tuple[int, str]] = []
    if args.save_milestones_m.strip():
        for tok in args.save_milestones_m.split(","):
            tok = tok.strip()
            if not tok:
                continue
            vm = float(tok)
            thr = int(round(vm * 1e6))
            if thr > total_dec:
                lbl = str(int(round(vm))) if abs(vm - round(vm)) < 1e-6 else tok
                pending_milestones.append((thr, lbl))
        pending_milestones.sort(key=lambda x: x[0])

    next_save_dec = (
        int(((total_dec // int(args.save_every_m * 1e6)) + 1) * args.save_every_m * 1e6)
        if float(args.save_every_m) > 0.0
        else (1 << 60)
    )
    _mile_step = max(1, int(round(float(args.pool_milestone_every_m) * 1e6)))
    _mile_base = max(int(total_dec), int(args.pool_start_decisions))
    next_mile_dec = ((_mile_base // _mile_step) + 1) * _mile_step

    metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    t_sess0 = time.perf_counter()
    dec_sess0 = total_dec
    audits_accum: list[dict[str, Any]] = []
    asym_activated = init_asym_prob > 0.0
    delayed_patched_accum = 0
    delayed_ignored_accum = 0

    try:
        while total_dec < int(args.total_decisions):
            if update_idx > 0 and update_idx % 200 == 0:
                gc.collect()

            if backbone_frozen and total_dec >= freeze_cutoff_dec:
                n_unfr = set_v21u_backbone_frozen(model, freeze_backbone=False)
                backbone_frozen = False
                unfreeze_update_idx = int(update_idx)
                print(
                    f"[A22U PHASE-1 UNFREEZE] Unfroze full backbone cleanly @ u={update_idx} ({total_dec/1e6:.2f}M dec, "
                    f"{n_unfr} trainable tensors) with {int(args.lr_warmup_updates)}-upd LR warmup!",
                    flush=True,
                )

            if (
                (not asym_activated)
                and float(args.asym_selfplay_prob) > 0.0
                and float(total_dec) >= float(args.asym_start_m) * 1e6
            ):
                collector.set_asym_selfplay_prob(float(args.asym_selfplay_prob))
                asym_activated = True
                print(f"[A22U ASYM-SP ACTIVE] dec={total_dec/1e6:.2f}M prob={float(args.asym_selfplay_prob):.2f}", flush=True)

            if opp_sched is not None and opp_pool is not None:
                if use_pfsp and total_dec >= int(args.pool_start_decisions) and league.size == 0:
                    league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                active_groups = opp_sched.compute_active_groups(total_dec, league.size)
                pfsp_is_active = any(oid == 1 for oid, _ in active_groups)
                if pfsp_is_active:
                    if (
                        pfsp_rot_gen == 0
                        or updates_since_rotate >= int(args.pool_rotate_every)
                        or league.active_is_dominated
                    ):
                        _ch = refresh_v21_pfsp_opponent(opp_pool, league, device)
                        if _ch is not None:
                            pfsp_rot_gen += 1
                            pfsp_gen_to_snap[pfsp_rot_gen] = int(_ch.snap_id)
                            collector.set_opp_snap_id(1, pfsp_rot_gen)
                        updates_since_rotate = 0
                collector.set_group_fractions(active_groups, immediate=False)

            eff_upd_for_warmup = int(update_idx) if backbone_frozen else max(0, int(update_idx) - unfreeze_update_idx)
            cur_lr = lr_schedule(
                total_dec,
                eff_upd_for_warmup,
                lr_max=float(args.lr),
                lr_min=float(args.lr_min),
                warmup_updates=int(args.lr_warmup_updates),
                total_decisions=int(args.schedule_decisions),
                decay_start_frac=float(args.lr_decay_start),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

            cur_ent = linear_schedule(total_dec, float(args.ent_start), float(args.ent_end), int(args.schedule_decisions))
            cur_anchor_kl = (
                float(args.anchor_kl_start) * max(0.0, 1.0 - float(total_dec) / max(1.0, float(args.anchor_kl_end_m) * 1e6))
                if (anchor_net is not None and float(args.anchor_kl_start) > 0.0 and float(args.anchor_kl_end_m) > 0.0)
                else 0.0
            )

            t_u0 = time.perf_counter()
            r_stats = collector.collect_rollout(
                rollout_buf,
                model,
                opp_pool,
                horizon=int(args.horizon),
                use_bf16=use_bf16,
                gamma=float(args.gamma),
                lam=float(args.lam),
                turn_gae=(not bool(args.no_turn_gae)),
                margin_reward_coef=float(args.margin_reward_coef),
                collect_aux=bool(args.use_aux_heads),
                collect_inc_aux=False,
                rollout_graph_runner=rollout_cg_runner,
                value_head="rl",
            )
            u_stats = ppo_update_v21u(
                model,
                optimizer,
                rollout_buf,
                rng,
                epochs=int(args.epochs),
                minibatch_size=int(args.minibatch_size),
                surrogate=str(args.surrogate),
                clip_eps=float(args.clip_eps),
                dual_clip=float(args.dual_clip),
                target_kl=float(args.target_kl),
                ent_coef=cur_ent,
                val_coef=float(args.val_coef),
                mgn_coef=float(args.mgn_coef),
                aux_coef=float(args.aux_coef) if bool(args.use_aux_heads) else 0.0,
                logit_z_coef=float(args.logit_z_coef),
                build_ent_scale=float(args.build_ent_scale),
                intra_logit_z_weight=float(args.intra_logit_z_weight),
                decouple_uow_ent=bool(args.decouple_uow_ent),
                max_grad_norm=float(args.max_grad_norm),
                use_bf16=use_bf16,
                value_epochs=int(args.value_epochs),
                kl_check_every=int(args.kl_check_every),
                anchor_net=(anchor_net if cur_anchor_kl > 0.0 else None),
                anchor_kl_coef=cur_anchor_kl,
            )
            if u_stats.get("kl_abort", 0.0) <= 0.5:
                ema.update(model)
            t_u1 = time.perf_counter()

            update_idx += 1
            updates_since_rotate += 1
            total_dec += int(r_stats["n_decisions"])
            delayed_patched_accum += int(r_stats.get("delayed_patched", 0))
            delayed_ignored_accum += int(r_stats.get("delayed_ignored", 0))
            audits_step = collector.drain_audits()
            audits_accum.extend(audits_step)

            if opp_sched is not None:
                retire_msgs = opp_sched.record_audits(
                    audits_step, league, pfsp_rot_gen, gen_to_snap=pfsp_gen_to_snap
                )
                for rm in retire_msgs:
                    print(rm, flush=True)
                if use_pfsp and total_dec >= int(args.pool_start_decisions):
                    if league.size == 0 or (update_idx % int(args.pool_snap_every) == 0):
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
                    if total_dec >= next_mile_dec:
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                        next_mile_dec += _mile_step

            if update_idx % int(args.log_every) == 0 or update_idx == 1 or total_dec >= int(args.total_decisions):
                aud_sum = _summarize_audits(audits_accum)
                aud_by_np = _summarize_universal_audits_by_np(audits_accum)
                audits_accum.clear()
                rgsc_st = collector.rgsc_stats()
                cg_hits, cg_fb = read_graph_runner_stats(rollout_cg_runner)
                opp_cg_hits, opp_cg_fb = read_opp_pool_graph_stats(opp_pool)
                tot_decs = float(total_dec - dec_sess0) / max(1e-6, t_u1 - t_sess0)
                pfsp_snap_id = int(league.active_snap.snap_id) if league.active_snap is not None else 0
                pfsp_active_wr = round(float(league.active_snap.ewma_wr), 4) if league.active_snap is not None else -1.0
                row = {
                    "update": update_idx,
                    "decisions": total_dec,
                    "arch": "v21u_fp",
                    "backbone_frozen": int(backbone_frozen),
                    "dec_s_upd": round(float(r_stats["n_decisions"]) / max(1e-6, t_u1 - t_u0), 1),
                    "dec_s_e2e": round(tot_decs, 1),
                    "rollout_s": round(float(r_stats["rollout_s"]), 4),
                    "gae_s": round(float(r_stats["gae_s"]), 4),
                    "train_s": round(float(u_stats["train_s"]), 4),
                    "lr": cur_lr,
                    "ent_coef": cur_ent,
                    "loss_pol": round(float(u_stats["loss_pol"]), 5),
                    "loss_val": round(float(u_stats["loss_val"]), 4),
                    "loss_mgn": round(float(u_stats["loss_mgn"]), 4),
                    "loss_aux": round(float(u_stats.get("loss_aux", 0.0)), 4),
                    "td_valid_frac": round(float(r_stats.get("td_valid_frac", 1.0)), 4),
                    "ev_win": round(float(r_stats["ev_win"]), 4),
                    "ev_mgn": round(float(r_stats["ev_mgn"]), 4),
                    "val_sat_frac": round(float(u_stats["val_sat_frac"]), 4),
                    "v_mean_by_np": r_stats.get("v_mean_by_np", {}),
                    "state_rms": round(float(u_stats.get("state_rms", 0.0)), 4),
                    "max_raw_logit": round(float(u_stats.get("max_raw_logit", 0.0)), 4),
                    "grad_norm": round(float(u_stats["grad_norm"]), 3),
                    "grad_norm_val": round(float(u_stats["grad_norm_val"]), 3),
                    "ent": round(float(u_stats["entropy"]), 4),
                    "kl": round(float(u_stats["approx_kl"]), 5),
                    "kl_max_win": round(float(u_stats["kl_max_win"]), 5),
                    "clip": round(float(u_stats["clip_frac"]), 4),
                    "logit_z": round(float(u_stats["logit_z"]), 4),
                    "anchor_kl": round(float(u_stats["anchor_kl"]), 5),
                    "delayed_patched": int(delayed_patched_accum),
                    "delayed_ignored": int(delayed_ignored_accum),
                    "pfsp_snap_id": pfsp_snap_id,
                    "pfsp_size": int(league.size),
                    "pfsp_active_wr": pfsp_active_wr,
                    "opp_group_wr": (opp_sched.group_wr_summary() if opp_sched is not None else {}),
                    "nan_skips": int(u_stats["nan_skips"]),
                    "kl_stopped": int(u_stats["kl_stopped"]),
                    "kl_abort": int(u_stats["kl_abort"]),
                    "cg_hits": cg_hits,
                    "cg_fb": cg_fb,
                    "opp_cg_hits": opp_cg_hits,
                    "opp_cg_fb": opp_cg_fb,
                    "rgsc_restarts": int(rgsc_st.get("restarts", 0)),
                    "u4p_pol_side_rms": round(float(u_stats.get("u4p_pol_side_rms", 0.0)), 6),
                    "u4p_val_side_rms": round(float(u_stats.get("u4p_val_side_rms", 0.0)), 6),
                    "v21_pol_side_rms": round(float(u_stats.get("v21_pol_side_rms", 0.0)), 6),
                    "v21_val_side_rms": round(float(u_stats.get("v21_val_side_rms", 0.0)), 6),
                    "audit": aud_sum,
                    "audit_by_np": aud_by_np,
                }
                delayed_patched_accum = 0
                delayed_ignored_accum = 0
                metrics_f.write(json.dumps(row) + "\n")
                metrics_f.flush()
                np_str = " ".join(
                    f"{k}:{v['games']}g({v['avg_vp']:+.1f}vp)" for k, v in aud_by_np.items() if v.get("games", 0) > 0
                )
                vnp_map = r_stats.get("v_mean_by_np", {})
                vnp_str = " ".join(
                    f"{k}:{vnp_map[k]['v_win']:+.2f}/{vnp_map[k]['v_mgn']:+.1f}"
                    for k in ("2P", "3P", "4P") if k in vnp_map
                )
                print(
                    f"[A22U u={update_idx:4d} dec={total_dec/1e6:6.2f}M{' FRZ' if backbone_frozen else ''}] "
                    f"e2e={tot_decs:7,.0f}/s | pol={u_stats['loss_pol']:+.4f} v={u_stats['loss_val']:.3f} "
                    f"m={u_stats['loss_mgn']:.3f} evV={r_stats['ev_win']:+.3f} td={r_stats.get('td_valid_frac', 1.0):.3f} "
                    f"ent={u_stats['entropy']:.3f} kl={u_stats['approx_kl']:.4f} "
                    f"gn={u_stats['grad_norm']:.2f}/{u_stats['grad_norm_val']:.2f} "
                    f"u4p=p{row['u4p_pol_side_rms']:.4f}/v{row['u4p_val_side_rms']:.4f} "
                    f"cg={cg_hits}/{cg_fb} opp_cg={opp_cg_hits}/{opp_cg_fb}"
                    + (f" | Vm={vnp_str}" if vnp_str else "")
                    + (f" | {np_str}" if np_str else ""),
                    flush=True,
                )

            save_meta: dict[str, Any] = {
                "update": update_idx,
                "total_decisions": total_dec,
                "backbone_frozen": bool(backbone_frozen),
                "unfreeze_update_idx": int(unfreeze_update_idx),
                "league_state": export_league_meta(league),
            }
            if opp_sched is not None:
                save_meta["mixed_opp_state"] = opp_sched.state_dict()
            while pending_milestones and total_dec >= pending_milestones[0][0]:
                _thr, _lbl = pending_milestones.pop(0)
                save_v21u_fp_checkpoint(run_dir / f"ema_{_lbl}M.pt", model, ema_model=ema, optimizer=None, extra=save_meta)
                save_v21u_fp_checkpoint(run_dir / "latest.pt", model, ema_model=ema, optimizer=optimizer, extra=save_meta)
            if total_dec >= next_save_dec:
                save_v21u_fp_checkpoint(run_dir / "latest.pt", model, ema_model=ema, optimizer=optimizer, extra=save_meta)
                next_save_dec += int(args.save_every_m * 1e6)

        final_meta: dict[str, Any] = {
            "update": update_idx,
            "total_decisions": total_dec,
            "backbone_frozen": bool(backbone_frozen),
            "unfreeze_update_idx": int(unfreeze_update_idx),
            "league_state": export_league_meta(league),
        }
        if opp_sched is not None:
            final_meta["mixed_opp_state"] = opp_sched.state_dict()
        save_v21u_fp_checkpoint(run_dir / "final.pt", model, ema_model=ema, optimizer=optimizer, extra=final_meta)
        save_v21u_fp_checkpoint(run_dir / "latest.pt", model, ema_model=ema, optimizer=optimizer, extra=final_meta)
    finally:
        metrics_f.close()
        collector.close()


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
    ap.add_argument("--map-pool", type=str, default="map0", help="Comma-separated map names, '10maps', '25maps', 'orig8', 'exp7', or 'all18'")
    ap.add_argument("--max-seats", type=int, default=0, help="0=infer from model/2, 2=2P legacy, 4=Universal 2P/3P/4P")
    ap.add_argument("--player-count-probs", type=str, default="", help="CSV of 3 probs [2P,3P,4P], e.g. '0.40,0.30,0.30'")
    ap.add_argument("--ruleset-probs", type=str, default="", help="CSV of 4 probs [Marine+Draft,Marine+NoDraft,Base,Peaceful], e.g. '0.55,0.15,0.20,0.10'")
    ap.add_argument("--promo-probs", type=str, default="", help="CSV of 4 probs [none,arcade,dice,all], e.g. '0.25,0.15,0.15,0.45'")
    ap.add_argument("--freeze-backbone-m", type=float, default=0.0, help="Freeze deep pretrained backbone for first X M decisions (only train 4P boundary adapters + value/obs/aux heads)")
    ap.add_argument("--anchor-pfsp-ckpt", type=str, default="", help="Optional permanent frozen anchor checkpoint seeded into PFSP league (e.g. grafted 1.8 Omni 3B)")
    ap.add_argument("--map-weights", type=str, default="", help="Optional learner map sampling weights: '' (uniform), 'family_balanced' (17-family equal mass), or CSV matching --map-pool")
    ap.add_argument("--use-v19-map-features", action="store_true", default=False, help="Enable v19 17-family decoupled map features (replaces isolated 25-dim one-hot)")
    ap.add_argument("--m5-base", action="store_true", default=False, help="Arkos 2.0 M5-Base preset (~28M: count_set, hex_gnn 64x3, trunk 1024x4, state 384, v19, Policy MoE K=4 r=32, inc_aux)")
    ap.add_argument("--m5-large", action="store_true", default=False, help="Arkos 2.0 M5-Large preset (~42M: count_set q=16, hex_gnn 64x3, trunk 1280x4, state 448, v19, Policy MoE K=4 r=48, CrossEntityBridge, inc_aux)")
    ap.add_argument("--use-cross-entity", action="store_true", default=False, help="Enable bidirectional 21-token CrossEntityBridge (Cards <-> Map <-> Context)")
    ap.add_argument("--cross-entity-dim", type=int, default=192)
    ap.add_argument("--cross-entity-layers", type=int, default=2)
    ap.add_argument("--use-policy-moe", action="store_true", default=False, help="Enable implicit label-free Policy MoE upstream in hex_gnn (actor_cells) + policy_trunk _ResBlock")
    ap.add_argument("--moe-experts", type=int, default=4, help="Number of implicit Policy MoE experts")
    ap.add_argument("--moe-rank", type=int, default=32, help="Per-expert LoRA rank in policy_trunk _MoEResBlock")
    ap.add_argument("--moe-split-ffn", action="store_true", default=False, help="True 50/50 Shared + Full-Scale 4-Expert Fused MoE-FFN + State FiLM in policy_trunk")
    ap.add_argument("--moe-balance-coef", type=float, default=0.01, help="Anti-collapse Switch/MoE load-balancing regularizer coef (0=off)")
    ap.add_argument("--use-inc-aux", action="store_true", default=False, help="Enable Track #4 12 unbiased ongoing-income/development auxiliary heads (zero reward shaping)")
    ap.add_argument("--inc-aux-world-coef", type=float, default=0.25)
    ap.add_argument("--inc-aux-obs-coef", type=float, default=0.25)
    ap.add_argument("--inc-aux-pol-coef", type=float, default=0.0)
    ap.add_argument("--inc-aux-boot-weight", type=float, default=0.25)
    ap.add_argument("--inc-aux-boot-warmup-m", type=float, default=20.0)
    ap.add_argument("--upg-rkl-coef", type=float, default=0.0, help="Upgrade-only conditional reverse-KL anti-extinction coef (exact d/dz_worker===0)")
    ap.add_argument("--upg-rkl-anneal-start-m", type=float, default=0.0)
    ap.add_argument("--upg-rkl-anneal-end-m", type=float, default=300.0)
    ap.add_argument("--w2-1w-prob", type=float, default=0.0, help="Light W2@1w curriculum prob (e.g. 0.05 -> 0.0 anneal; 0=off)")
    ap.add_argument("--w2-1w-anneal-end-m", type=float, default=200.0)
    ap.add_argument("--rollout-cuda-graph", type=str, default="auto", choices=["auto", "on", "off"], help="Native CUDAGraph rollout accelerator (auto=on for NVIDIA CUDA, off for ROCm)")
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
    ap.add_argument("--dual-clip", type=float, default=3.0)
    ap.add_argument("--target-kl", type=float, default=0.03)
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
    # Arkos 2.2 Universal (`v21u_fp`) switches
    ap.add_argument("--arch", type=str, default="v18", choices=["v18", "v21u_fp"], help="Model/trainer architecture (`v18` legacy or `v21u_fp` Universal 2.2)")
    ap.add_argument("--new-param-lr-mult", type=float, default=3.5, help="LR multiplier for newly grafted 4P boundary/u4p_side params in `v21u_fp`")
    ap.add_argument("--hex-lr-mult", type=float, default=0.5, help="LR multiplier for spatial HexGNN layers in `v21u_fp`")
    ap.add_argument("--pin-init-pfsp-anchor", action="store_true", default=False, help="Permanently pin initial grafted EMA in PFSP league (never evicted)")
    ap.add_argument("--ext-opp-ckpts", type=str, default="", help="CSV external frozen opponent checkpoints (`v18` 4P or `v21u`) for `ThreeGenOpponentPool`")
    ap.add_argument("--ext-opp-fracs", type=str, default="", help="CSV slot fractions matching --ext-opp-ckpts")
    ap.add_argument("--ext-opp-start-decisions", type=int, default=0)
    ap.add_argument("--ext-opp-anneal-start-m", type=float, default=0.0)
    ap.add_argument("--ext-opp-anneal-end-m", type=float, default=0.0)
    ap.add_argument("--ext-opp-retire-wr", type=float, default=0.0)
    ap.add_argument("--ext-opp-retire-min-games", type=int, default=200)
    ap.add_argument("--rgsc-restart-prob", type=float, default=0.0, help="SelfPlay RGSC restart probability (<=0.25)")
    ap.add_argument("--rgsc-min-turn", type=int, default=12)
    ap.add_argument("--rgsc-max-turn", type=int, default=30)
    ap.add_argument("--rgsc-max-buf", type=int, default=16384)
    ap.add_argument("--no-rgsc-selfplay-only", action="store_true", default=False)
    ap.add_argument("--asym-exclude-tier-s", action="store_true", default=False)
    ap.add_argument("--asym-start-m", type=float, default=0.0)
    ap.add_argument("--stagger-rounds", type=int, default=0)
    ap.add_argument("--stagger-horizon", type=int, default=16)
    ap.add_argument("--no-async-overlap", action="store_true", default=False)
    ap.add_argument("--no-refresh-static-tables", action="store_true", default=False)
    ap.add_argument("--anchor-ckpt", type=str, default="", help="Optional frozen anchor checkpoint for KL regularization")
    ap.add_argument("--anchor-kl-start", type=float, default=0.0)
    ap.add_argument("--anchor-kl-end-m", type=float, default=0.0)
    ap.add_argument("--decouple-uow-ent", dest="decouple_uow_ent", action="store_true", default=True)
    ap.add_argument("--no-decouple-uow-ent", dest="decouple_uow_ent", action="store_false")
    ap.add_argument("--randomize-simultaneous-order", dest="randomize_simultaneous_order", action="store_true", default=True)
    ap.add_argument("--no-randomize-simultaneous-order", dest="randomize_simultaneous_order", action="store_false")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()
    if args.m5_base:
        # Apply Arkos 2.0 M5-Base preset defaults (CLI explicit flags override preset!)
        argv_set = set(sys.argv[1:])
        def _set_if_absent(flag: str, attr: str, val: Any) -> None:
            if flag not in argv_set:
                setattr(args, attr, val)
        _set_if_absent("--card-dim", "card_dim", 128)
        _set_if_absent("--set-encoder", "set_encoder", "count_set")
        _set_if_absent("--set-attention", "set_attention", 1)
        _set_if_absent("--set-queries", "set_queries", 16)
        _set_if_absent("--attention-heads", "attention_heads", 4)
        _set_if_absent("--map-cell-dim", "map_cell_dim", 64)
        _set_if_absent("--hex-gnn-layers", "hex_gnn_layers", 3)
        _set_if_absent("--trunk-hidden", "trunk_hidden", 1024)
        _set_if_absent("--trunk-blocks", "trunk_blocks", 4)
        _set_if_absent("--state-dim", "state_dim", 384)
        _set_if_absent("--option-dim", "option_dim", 192)
        _set_if_absent("--pol-hidden", "pol_hidden", 256)
        args.hex_use_3hop = True
        args.use_aux_heads = True
        args.use_v19_map_features = True
        args.use_policy_moe = True
        args.use_inc_aux = True
    if args.m5_large:
        # Apply Arkos 2.0 M5-Large preset defaults (~42M; CLI explicit flags override preset!)
        argv_set = set(sys.argv[1:])
        def _set_if_absent_l(flag: str, attr: str, val: Any) -> None:
            if flag not in argv_set:
                setattr(args, attr, val)
        _set_if_absent_l("--card-dim", "card_dim", 128)
        _set_if_absent_l("--set-encoder", "set_encoder", "count_set")
        _set_if_absent_l("--set-attention", "set_attention", 1)
        _set_if_absent_l("--set-queries", "set_queries", 16)
        _set_if_absent_l("--attention-heads", "attention_heads", 4)
        _set_if_absent_l("--map-cell-dim", "map_cell_dim", 64)
        _set_if_absent_l("--hex-gnn-layers", "hex_gnn_layers", 3)
        _set_if_absent_l("--trunk-hidden", "trunk_hidden", 1280)
        _set_if_absent_l("--trunk-blocks", "trunk_blocks", 4)
        _set_if_absent_l("--state-dim", "state_dim", 448)
        _set_if_absent_l("--option-dim", "option_dim", 192)
        _set_if_absent_l("--pol-hidden", "pol_hidden", 256)
        _set_if_absent_l("--moe-rank", "moe_rank", 256)
        args.hex_use_3hop = True
        args.use_aux_heads = True
        args.use_v19_map_features = True
        args.use_policy_moe = True
        args.moe_split_ffn = True
        args.use_inc_aux = True
        args.use_cross_entity = True

    if args.resume and args.init_from:
        raise ValueError("Cannot specify both --resume and --init-from!")
    if args.fixed_opp_ckpts.strip() and args.opp_ladder_ckpts.strip():
        raise ValueError("Cannot specify both --fixed-opp-ckpts and --opp-ladder-ckpts!")
    if args.win_speed_mode == "win_only" and args.win_speed_coef > 0.0 and args.pool_fraction < 1.0 - 1e-6:
        raise ValueError("--win-speed-mode win_only is non-zero-sum and requires --pool-fraction 1.0 (100% VsOpponent, zero SelfPlay sign-flip)!")
    if args.dev_seed_base in (20261209, 20261219, 20262000):
        raise ValueError("Seeds 20261209, 20261219, and 20262000 are STRICTLY RESERVED for held-out gates!")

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

    if str(getattr(args, "arch", "v18")) == "v21u_fp":
        if device.type == "cuda" and not bool(args.no_gpu_lock):
            with gpu_heavy_lock(f"Arkos 2.2U PPO train {run_dir.name}", vram_est_gb=6.0):
                run_arkos22u_ppo_main(args, device, use_bf16, run_dir)
        else:
            run_arkos22u_ppo_main(args, device, use_bf16, run_dir)
        return

    def _train() -> None:
        mem_gib = mem_available_gib()
        if mem_gib < 4.0:
            raise RuntimeError(f"MemAvailable={mem_gib:.2f} GiB < 4.0 GiB safety floor!")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed + 17)

        map_pool = parse_map_pool_arg(args.map_pool)
        init_map_w: list[float] = []
        if args.map_weights.strip():
            mw_tok = args.map_weights.strip().lower()
            if mw_tok in ("family_balanced", "family", "17family"):
                init_map_w = list(arknova_rs.family_balanced_weights(map_pool))
            else:
                init_map_w = [float(x.strip()) for x in args.map_weights.split(",") if x.strip()]
                if len(init_map_w) != len(map_pool):
                    raise ValueError(f"--map-weights len {len(init_map_w)} != --map-pool len {len(map_pool)}")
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

        ckpt_raw = None
        resume_ladder_idx = 0
        obs_freshly_attached = False
        if args.resume:
            model, meta, ckpt_raw = load_ppo_checkpoint(args.resume, torch.device("cpu"), use_ema=False, return_raw=True)
            if args.use_obs_value and (not model.use_obs_value or model.obs_value_trunk is None):
                model, obs_freshly_attached = attach_obs_value_heads(
                    model,
                    device,
                    obs_trunk_full=(not args.no_obs_trunk_full),
                    obs_val_dropout=args.obs_val_dropout,
                    fixed_board_id=fixed_board_id,
                )
            else:
                model = model.to(device)
                if fixed_board_id is None:
                    model.fixed_board_id = None
                    model.cfg["fixed_board_id"] = None
            ema = ModelEMA(model, decay=args.ema_decay, obs_warmup=obs_freshly_attached)
            if "ema" in ckpt_raw:
                inc_ema = ema.ema.load_state_dict(ckpt_raw["ema"], strict=(not obs_freshly_attached))
                if obs_freshly_attached:
                    assert not inc_ema.unexpected_keys and all(
                        k.startswith(_OBS_PREFIXES) for k in inc_ema.missing_keys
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
            if args.use_obs_value:
                model, obs_freshly_attached = attach_obs_value_heads(
                    src_model,
                    device,
                    obs_trunk_full=(not args.no_obs_trunk_full),
                    obs_val_dropout=args.obs_val_dropout,
                    fixed_board_id=fixed_board_id,
                )
            else:
                model = src_model.to(device)
                model.fixed_board_id = fixed_board_id
                model.cfg["fixed_board_id"] = fixed_board_id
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
                f" | attached_fresh_obs_value(dropout={args.obs_val_dropout:.2f},obs_warmup=True)"
                if obs_freshly_attached
                else (f" | kept_obs_value={model.use_obs_value}")
            )
            print(
                f"[INIT-FROM] Loaded EMA weights from {args.init_from} "
                f"(src_dec={int(init_meta.get('total_decisions', 0)):,}) -> reset AdamW/step/dec=0, "
                f"ema_init_updates={ema.updates}{obs_tag}",
                flush=True,
            )
        else:
            val_enc_scale = (
                float(args.val_enc_grad_scale)
                if args.val_enc_grad_scale >= 0.0
                else (1.0 if args.value_head == "mse" else 0.10)
            )
            model = FastArkNovaPPONet(
                max_seats=(int(args.max_seats) if int(args.max_seats) in (2, 4) else 2),
                assume_full_seats=(int(args.max_seats) != 4),
                encoder_version=args.encoder_version,
                card_dim=args.card_dim,
                state_dim=args.state_dim,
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
                use_global_token=(not args.no_global_token),
                use_swiglu=args.use_swiglu,
                hex_global_ctx=(not args.no_hex_global_ctx),
                use_option_film=args.use_option_film,
                use_v19_map_features=bool(args.use_v19_map_features),
                use_policy_moe=bool(args.use_policy_moe),
                moe_experts=int(args.moe_experts),
                moe_rank=int(args.moe_rank),
                moe_split_ffn=bool(args.moe_split_ffn),
                use_inc_aux=bool(args.use_inc_aux),
                use_cross_entity=bool(args.use_cross_entity),
                cross_entity_dim=int(args.cross_entity_dim),
                cross_entity_layers=int(args.cross_entity_layers),
            ).to(device)
            ema_init_u = max(0, int(args.ema_init_updates)) if int(args.ema_init_updates) >= 0 else 0
            ema = ModelEMA(model, decay=args.ema_decay, init_updates=ema_init_u)
            total_dec = 0
            update_idx = 0

        # Effective online V_obs training switch:
        #   - Active only when model has `obs_value_trunk`, `obs_val_coef > 0`, AND (`--use-obs-value` or resuming a V_obs run).
        #   - When inactive, `obs_*` params are frozen & excluded from AdamW (0 FLOPs, 0 weight-decay drift!).
        train_obs_value = bool(
            model.use_obs_value
            and model.obs_value_trunk is not None
            and float(args.obs_val_coef) > 0.0
            and (args.use_obs_value or bool(args.resume))
        )
        eff_obs_val_coef = float(args.obs_val_coef) if train_obs_value else 0.0

        # AdamW (NEVER `fused=True` on ROCm/HIP per #11 §3.3!)
        optimizer, use_fused_adam = build_ppo_optimizer(
            model,
            lr=args.lr,
            val_lr_mult=args.val_lr_mult,
            weight_decay=args.weight_decay,
            fused_adam=args.fused_adam,
            device=device,
            train_obs_value=train_obs_value,
            train_inc_aux_pol=bool(model.use_inc_aux and args.inc_aux_pol_coef > 0.0),
        )
        if ckpt_raw is not None and "optimizer" in ckpt_raw:
            if obs_freshly_attached:
                print("[RESUME] Fresh obs_value_trunk attached -> starting fresh AdamW state.", flush=True)
            else:
                try:
                    optimizer.load_state_dict(ckpt_raw["optimizer"])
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
                    if len(optimizer.param_groups) == 2 and abs(float(args.val_lr_mult) - 1.0) >= 1e-9:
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
        if args.anchor_pfsp_ckpt.strip() and args.pool_fraction > 0.0 and ext_opp_mgr is None:
            anc_net, anc_meta = load_ppo_checkpoint(args.anchor_pfsp_ckpt.strip(), torch.device("cpu"), use_ema=True)
            league.add_ema_snapshot(anc_net, int(anc_meta.get("total_decisions", 0)), milestone=True)
            print(f"[PFSP-ANCHOR] Seeded permanent anchor snapshot from {args.anchor_pfsp_ckpt.strip()}", flush=True)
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
        eff_collect_inc_aux = bool(
            model.use_inc_aux
            and (args.inc_aux_world_coef > 0.0 or args.inc_aux_obs_coef > 0.0 or args.inc_aux_pol_coef > 0.0)
        )
        eff_has_w2_1w = bool(args.w2_1w_prob > 0.0)
        eff_max_seats = int(model.max_seats)
        pc_probs = [float(x.strip()) for x in args.player_count_probs.split(",") if x.strip()] if args.player_count_probs.strip() else None
        rs_probs = [float(x.strip()) for x in args.ruleset_probs.split(",") if x.strip()] if args.ruleset_probs.strip() else None
        pr_probs = [float(x.strip()) for x in args.promo_probs.split(",") if x.strip()] if args.promo_probs.strip() else None
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=args.encoder_version,
            max_seats=eff_max_seats,
            privileged=True,
            l_store=(144 if eff_max_seats > 2 else 96),
            pack_len_align=args.pack_len_align,
            collect_inc_aux=eff_collect_inc_aux,
            has_w2_1w=eff_has_w2_1w,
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
            map_weights=init_map_w,
            opp_map_pool=opp_map_pool,
            opp_map_weights=(opp_map_pfsp_tracker.weights() if opp_map_pfsp_tracker is not None else init_opp_map_w),
            asym_selfplay_prob=args.asym_selfplay_prob,
            pack_len_align=args.pack_len_align,
            collect_inc_aux=eff_collect_inc_aux,
            max_seats=eff_max_seats,
            player_count_probs=pc_probs,
            ruleset_probs=rs_probs,
            promo_probs=pr_probs,
        )
        _ADAPTER_PREFIXES = (
            "set_kind",
            "map_seat",
            "input_norm",
            "policy_trunk.0",
            "value_trunk.0",
            "val_head",
            "mgn_head",
            "obs_value_trunk",
            "obs_val_head",
            "obs_mgn_head",
            "aux_scalars",
            "aux_binary",
        )
        backbone_frozen = False
        freeze_cutoff_dec = int(round(max(0.0, float(args.freeze_backbone_m)) * 1e6))
        if freeze_cutoff_dec > 0 and total_dec < freeze_cutoff_dec:
            n_tr_p = 0
            for pname, p_param in model.named_parameters():
                keep = pname.startswith(_ADAPTER_PREFIXES) and (train_obs_value or not pname.startswith(_OBS_PREFIXES))
                p_param.requires_grad_(keep)
                if keep:
                    n_tr_p += p_param.numel()
            backbone_frozen = True
            print(f"[WARM-START] Froze deep backbone until {args.freeze_backbone_m:.1f}M dec (trainable adapter+value params={n_tr_p:,})", flush=True)
        is_rocm_dev = bool(getattr(torch.version, "hip", None))
        use_rollout_cg = (
            device.type == "cuda"
            and (
                args.rollout_cuda_graph == "on"
                or (args.rollout_cuda_graph == "auto" and not is_rocm_dev)
            )
            and not (args.compile_set_blocks or args.compile_hex_gnn or args.compile_trunks)
        )
        cg_b_buckets = tuple(sorted({128, 256, 512, 1024, 1536, 2048, int(args.envs_per_pool)}))
        rollout_cg_runner: CudaGraphRolloutRunner | None = (
            CudaGraphRolloutRunner(model, batch_buckets=cg_b_buckets, use_bf16=use_bf16)
            if use_rollout_cg
            else None
        )
        opp_cg_runners: list[CudaGraphRolloutRunner | None] | None = None
        if use_rollout_cg and (opp_nets is not None or opp_net is not None):
            olist = opp_nets if ext_opp_mgr is not None else ([opp_net] if opp_net is not None else [])
            opp_cg_runners = [
                (CudaGraphRolloutRunner(on, batch_buckets=cg_b_buckets, use_bf16=use_bf16) if on is not None else None)
                for on in olist
            ]

        n_params = sum(p.numel() for p in model.parameters())
        map_desc = map_pool[0] if len(map_pool) == 1 else f"{len(map_pool)}maps(fixed_bid={model.fixed_board_id})"
        print(
            f"[ROUTE1-PPO INIT] params={n_params:,} | enc=v{args.encoder_version} | maps={map_desc} | "
            f"envs={args.num_pools}x{args.envs_per_pool}x{args.horizon}={max_steps:,}/upd | "
            f"mb={args.minibatch_size} ep={args.epochs}(vep={args.value_epochs},vlrm={args.val_lr_mult:.2f},tkl={args.target_kl:.3f}) | "
            f"pk_align={args.pack_len_align} comp_opts={args.compile_score_opts} obs_v={train_obs_value}(dw={args.obs_distill_weight:.2f}) | "
            f"surr={args.surrogate} | buf_vram={rollout_buf.vram_mb():.0f}MB | MemAvail={mem_gib:.2f}GiB",
            flush=True,
        )

        metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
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
        spon2_rng = np.random.default_rng(args.seed + 7919)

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

                if backbone_frozen and total_dec >= freeze_cutoff_dec:
                    for pname, p_param in model.named_parameters():
                        if pname.startswith(_OBS_PREFIXES):
                            p_param.requires_grad_(bool(train_obs_value))
                        elif pname.startswith("aux_inc_pol"):
                            p_param.requires_grad_(bool(model.use_inc_aux and args.inc_aux_pol_coef > 0.0))
                        else:
                            p_param.requires_grad_(True)
                    backbone_frozen = False
                    print(f"[WARM-START] Unfroze full backbone cleanly at {total_dec/1e6:.2f}M dec!", flush=True)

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
                if args.upg_rkl_coef > 0.0:
                    ur_s = args.upg_rkl_anneal_start_m * 1e6
                    ur_e = max(ur_s + 1.0, args.upg_rkl_anneal_end_m * 1e6)
                    if total_dec <= ur_s:
                        cur_upg_rkl = float(args.upg_rkl_coef)
                    elif total_dec >= ur_e:
                        cur_upg_rkl = 0.0
                    else:
                        cur_upg_rkl = float(args.upg_rkl_coef) * (1.0 - (float(total_dec) - ur_s) / (ur_e - ur_s))
                else:
                    cur_upg_rkl = 0.0
                if args.w2_1w_prob > 0.0:
                    w2_e = max(1.0, args.w2_1w_anneal_end_m * 1e6)
                    cur_w2_1w = float(args.w2_1w_prob) * max(0.0, 1.0 - float(total_dec) / w2_e)
                else:
                    cur_w2_1w = 0.0
                cur_inc_boot_w = (
                    float(args.inc_aux_boot_weight)
                    if (eff_collect_inc_aux and args.inc_aux_boot_weight > 0.0 and total_dec >= int(round(args.inc_aux_boot_warmup_m * 1e6)))
                    else 0.0
                )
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
                    win_speed_coef=cur_win_speed,
                    win_speed_ref_turns=args.win_speed_ref_turns,
                    win_speed_scale_turns=args.win_speed_scale_turns,
                    win_speed_mode=args.win_speed_mode,
                    spon2_force_prob=cur_spon2_force,
                    spon2_rng=spon2_rng,
                    track_spon2=(args.spon2_force_prob > 0.0),
                    collect_inc_aux=eff_collect_inc_aux,
                    inc_aux_boot_weight=cur_inc_boot_w,
                    inc_aux_target_net=(ema.ema if cur_inc_boot_w > 0.0 else None),
                    rollout_graph_runner=rollout_cg_runner,
                    opp_graph_runners=opp_cg_runners,
                    w2_1w_prob=cur_w2_1w,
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
                    logit_z_coef=args.logit_z_coef,
                    intra_logit_z_weight=args.intra_logit_z_weight,
                    obs_distill_weight=args.obs_distill_weight,
                    forced_pol_zero_steps=r_stats.get("spon2_forced_steps") or None,
                    upg_rkl_coef=cur_upg_rkl,
                    moe_balance_coef=(float(args.moe_balance_coef) if model.use_policy_moe else 0.0),
                    inc_aux_world_coef=(float(args.inc_aux_world_coef) if eff_collect_inc_aux else 0.0),
                    inc_aux_obs_coef=(float(args.inc_aux_obs_coef) if (eff_collect_inc_aux and train_obs_value) else 0.0),
                    inc_aux_pol_coef=(float(args.inc_aux_pol_coef) if eff_collect_inc_aux else 0.0),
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

                audits = collector.drain_audits()
                audits_accum.extend(audits)
                if audits and opp_map_pfsp_tracker is not None:
                    opp_map_pfsp_tracker.update(audits)
                    if update_idx % 20 == 0:
                        collector.set_opp_map_weights(opp_map_pfsp_tracker.weights())
                if ext_opp_mgr is None:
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
                        "logit_z_coef": round(float(args.logit_z_coef), 6),
                        "logit_z": round(u_stats["logit_z"], 4),
                        "loss_pol": round(u_stats["loss_pol"], 5),
                        "loss_val": round(u_stats["loss_val"], 4),
                        "loss_mgn": round(u_stats["loss_mgn"], 4),
                        "loss_obs_val": round(u_stats["loss_obs_val"], 4),
                        "loss_obs_mgn": round(u_stats["loss_obs_mgn"], 4),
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
                        "upg_rkl_coef": round(cur_upg_rkl, 5),
                        "loss_upg_rkl": round(float(u_stats.get("loss_upg_rkl", 0.0)), 5),
                        "loss_moe_bal": round(float(u_stats.get("loss_moe_bal", 0.0)), 5),
                        "loss_inc_aux": round(float(u_stats.get("loss_inc_aux", 0.0)), 5),
                        "moe_usage": u_stats.get("moe_usage", []),
                        "moe_row_ent": round(float(u_stats.get("moe_row_ent", 0.0)), 4),
                        "w2_1w_prob": round(cur_w2_1w, 4),
                        "cg_hits": (rollout_cg_runner.graph_hits if rollout_cg_runner is not None else 0),
                        "cg_fb": (rollout_cg_runner.eager_fallbacks if rollout_cg_runner is not None else 0),
                        "ef": round((float(aud_sum.get("avg_vp", 0.0)) + 114.0) / max(1.0, float(aud_sum.get("avg_turns", 30.0))), 3) if aud_sum.get("games", 0) > 0 else 0.0,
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
                            f" | VP={aud_sum['avg_vp']:.1f} T={aud_sum['avg_turns']:.1f} EF={aud_sum.get('ef', (aud_sum['avg_vp']+114.0)/max(aud_sum['avg_turns'],1e-6)):.2f} "
                            f"Pav={aud_sum['pav']:.1f}({aud_sum['pav_share']*100:.0f}%) "
                            f"SponII={aud_sum['up_sponsors']*100:.0f}% Enc={aud_sum['enc1_5']}{opp_wr_s}{_sp2_str}"
                        )
                    obs_str = f" lvo={u_stats['loss_obs_val']:.3f}/{u_stats['loss_obs_mgn']:.3f}" if train_obs_value else ""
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
                        f"lm={u_stats['loss_mgn']:.3f}(ev={r_stats['ev_mgn']:+.2f}){obs_str} "
                        f"gn={u_stats['grad_norm']:.2f}/{u_stats['grad_norm_val']:.2f} "
                        f"ent={u_stats['entropy']:.3f}(bc={u_stats['bcat_ent']:.2f},z={u_stats['logit_z']:.2f}) "
                        f"kl={u_stats['approx_kl']:.4f}{ep_str}{aud_str}",
                        flush=True,
                    )
                    win_t0 = t_upd1
                    win_dec0 = total_dec

                while pending_milestones and total_dec >= pending_milestones[0][0]:
                    _thr, lbl = pending_milestones.pop(0)
                    meta = {
                        "update": update_idx,
                        "total_decisions": total_dec,
                        "margin_reward_coef": cur_mgn_coef,
                        "win_speed_coef": cur_win_speed,
                        "ladder_idx": (ext_opp_mgr.ladder_idx if ext_opp_mgr is not None else 0),
                    }
                    save_ppo_checkpoint(run_dir / f"ema_{lbl}M.pt", model, ema=ema, optimizer=None, meta=meta)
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
                    save_ppo_checkpoint(run_dir / f"ema_{tag_m}M.pt", model, ema=ema, optimizer=None, meta=meta)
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
                optimizer=optimizer,
                meta={"update": update_idx, "total_decisions": total_dec},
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
