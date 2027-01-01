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
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import gc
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
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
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
    V21GpuRolloutBuffer,
    slice_v21_slab_to_legacy_batch,
)
from python.ppo.search_rgsc_seeder import (
    SearchRgscSeedPool,
    assert_valid_combined_rgsc_probs,
    assert_valid_search_rgsc_prob,
)
from python.ppo.eval_ladder import eval_rust_h2h, eval_vs_rung, format_eval_line
from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner
from python.ppo.gae import apply_delayed_terminals, apply_opp_break_events, compute_turn_gae
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    INC_AUX_DIM,
    ModelEMA,
    V20_SIDE_HIDDEN,
    V20_SIDE_PREFIXES,
    align_pack_len,
    apply_upg_explore_mask_to_logp,
    apply_w2_1w_mask_to_logp,
    compute_policy_surrogate,
    configure_rocm_sdpa,
    graft_hl_gauss_critic,
    graft_option_film,
    graft_v20,
    slice_v20_batch_to_v18,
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
    compile_cross_entity: bool = False,
    compile_trunks: bool = False,
    compile_score_opts: bool = False,
    include_value_trunk: bool = True,
) -> None:
    if any((compile_set_blocks, compile_hex_gnn, compile_cross_entity, compile_trunks, compile_score_opts)):
        d_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if d_cfg is not None:
            if hasattr(d_cfg, "recompile_limit"):
                d_cfg.recompile_limit = max(int(d_cfg.recompile_limit), 64)
            if hasattr(d_cfg, "accumulated_recompile_limit"):
                d_cfg.accumulated_recompile_limit = max(int(d_cfg.accumulated_recompile_limit), 256)
    if compile_set_blocks and net.set_blocks is not None:
        for blk in net.set_blocks:
            blk.compile(dynamic=True)
    if compile_hex_gnn and getattr(net, "hex_gnn", None) is not None:
        for layer in net.hex_gnn:
            layer.compile(dynamic=True)
    if compile_cross_entity:
        if getattr(net, "cross_entity", None) is not None:
            net.cross_entity.compile(dynamic=True)
        if getattr(net, "hex_film_mlp", None) is not None:
            net.hex_film_mlp.compile(dynamic=True)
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
CTX_CLUTCH_HIGH_IDS = tuple(
    int(encode.WORD_INDEX[w])
    for w in ("setup_keep", "action_draft", "upgrade", "upgrade_or_worker")
    if w in encode.WORD_INDEX
)
CTX_TURN_ID = int(encode.WORD_INDEX.get("turn", -1))


def compute_clutch_turn_weights(
    ctx0: torch.Tensor,
    turn_number: torch.Tensor | None = None,
    scalars: torch.Tensor | None = None,
    *,
    max_seats: int = 2,
    high_turn_thresh: int = 25,
    w_high: float = 1.60,
    w_turn: float = 1.25,
    w_sub: float = 0.85,
    w_min: float = 0.85,
    w_max: float = 1.80,
) -> torch.Tensor:
    """Compute per-frame Clutch-Turn policy weights strictly in `[w_min, w_max]` with exact `mean == 1.0`.

    Tiers (zero reward shaping — policy surrogate loss weighting ONLY):
      - High (`1.60`): `SetupKeep` / `ActionDraft` / `Upgrade` / `UpgradeOrWorker`, OR endgame
        (per-player turn `turn_number // max(1, max_seats) >= high_turn_thresh`, i.e. combined
        2P `turn_number >= 50` for T25+, or `final_turns` crossing active in scalars).
      - Mid  (`1.25`): primary `Turn` frames not already in High.
      - Base (`0.85`): routine sub-steps.

    Normalizes via mean-ratio + affine simplex projection `w = 1 + alpha * (u - 1)` so EVERY
    minibatch composition strictly satisfies BOTH `w_i in [w_min, w_max]` AND `mean(w_i) == 1.0`
    while preserving monotonic tier order `w(High) >= w(Turn) >= w(Sub)`.
    """
    ctx_l = ctx0.long()
    is_high = torch.zeros_like(ctx_l, dtype=torch.bool)
    for cid in CTX_CLUTCH_HIGH_IDS:
        is_high = is_high | (ctx_l == cid)
    if turn_number is not None:
        # `PpoVecEnv` / `rollout_buf.turn_number_cpu` stores combined total turns (`p0+p1`, ~0..66 in 2P);
        # convert to per-player turns before comparing against `high_turn_thresh` (`25` => combined >= 50!).
        per_player_turn = torch.div(
            turn_number.to(device=ctx_l.device, dtype=torch.int32),
            max(1, int(max_seats)),
            rounding_mode="floor",
        )
        is_high = is_high | (per_player_turn >= int(high_turn_thresh))
    if scalars is not None and scalars.ndim == 2:
        final_turns_idx = int(max_seats) * int(encode._PLAYER_SCALAR_WIDTH) + int(max_seats) + 3
        if scalars.shape[1] > final_turns_idx:
            is_high = is_high | (scalars[:, final_turns_idx] > 0.5)

    is_turn = (ctx_l == CTX_TURN_ID) & (~is_high) if CTX_TURN_ID >= 0 else torch.zeros_like(is_high)
    raw = torch.where(
        is_high,
        torch.full(ctx_l.shape, float(w_high), dtype=torch.float32, device=ctx_l.device),
        torch.where(
            is_turn,
            torch.full(ctx_l.shape, float(w_turn), dtype=torch.float32, device=ctx_l.device),
            torch.full(ctx_l.shape, float(w_sub), dtype=torch.float32, device=ctx_l.device),
        ),
    )
    if raw.numel() == 0:
        return raw
    u = raw / raw.mean().clamp_min(1e-8)
    delta = u - 1.0
    d_min = delta.min()
    d_max = delta.max()
    one = delta.new_ones(())
    alpha_lo = torch.where(d_min < 0.0, (1.0 - float(w_min)) / (-d_min).clamp_min(1e-12), one)
    alpha_hi = torch.where(d_max > 0.0, (float(w_max) - 1.0) / d_max.clamp_min(1e-12), one)
    alpha = torch.minimum(one, torch.minimum(alpha_lo, alpha_hi)).clamp(0.0, 1.0)
    w = 1.0 + alpha * delta
    return torch.where((raw.max() - raw.min()) <= 1e-6, torch.ones_like(raw), w)


def compute_hl_critic_warmup_schedule(
    total_dec: int,
    *,
    warmup_m: float,
    ramp_m: float,
    target_val_enc_grad_scale: float,
    init_pol_lr_mult: float = 0.0,
) -> tuple[float, float, bool]:
    """Schedule `(val_enc_grad_scale, pol_lr_scale, freeze_policy)` for freshly grafted HL-Gauss critic.

    - `total_dec < warmup_m * 1e6`: pure Critic warmup (`val_enc_grad_scale = 0.0`,
      `pol_lr_scale = init_pol_lr_mult`, `freeze_policy = (init_pol_lr_mult <= 0.0)`).
    - `warmup_m * 1e6 <= total_dec < (warmup_m + ramp_m) * 1e6`: smooth linear ramp to
      `(target_val_enc_grad_scale, 1.0, False)`.
    - `total_dec >= (warmup_m + ramp_m) * 1e6`: steady state `(target_val_enc_grad_scale, 1.0, False)`.
    """
    w_dec = max(0.0, float(warmup_m) * 1e6)
    r_dec = max(0.0, float(ramp_m) * 1e6)
    tgt_g = max(0.0, float(target_val_enc_grad_scale))
    p0 = max(0.0, min(1.0, float(init_pol_lr_mult)))
    d = float(max(0, int(total_dec)))
    if w_dec <= 0.0:
        return tgt_g, 1.0, False
    if d < w_dec:
        return 0.0, p0, (p0 <= 0.0)
    if r_dec <= 0.0 or d >= w_dec + r_dec:
        return tgt_g, 1.0, False
    frac = max(0.0, min(1.0, (d - w_dec) / r_dec))
    eff_g = tgt_g * frac
    eff_p = p0 + (1.0 - p0) * frac
    return eff_g, eff_p, (eff_p <= 0.0)
WORD_UPGRADE_ID = int(encode.WORD_INDEX.get("upgrade", -1))
WORD_WORKER_ID = int(encode.WORD_INDEX.get("worker", -1))
WORD_UOW_ID = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
WORD_SPONSORS_ID = int(encode.WORD_INDEX.get("sponsors", -1))
WORD_BUILD_ID = int(encode.WORD_INDEX.get("build", -1))
WORD_ANIMALS_ID = int(encode.WORD_INDEX.get("animals", -1))
WORD_CARDS_ID = int(encode.WORD_INDEX.get("cards", -1))
WORD_ASSOC_ID = int(encode.WORD_INDEX.get("association", -1))
PLAN11_BOARD_ID = int(encode.board_id("plan11", marine=True))
PLAN13_BOARD_ID = int(encode.board_id("plan13", marine=True))
PLAN14_BOARD_ID = int(encode.board_id("plan14", marine=True))
_BOARD_NAME_TO_ID: dict[str, int] = {
    "plan11": PLAN11_BOARD_ID,
    "plan13": PLAN13_BOARD_ID,
    "plan14": PLAN14_BOARD_ID,
}
# Exact ActionKind bit order (`ids.rs:54`): 0=Animals, 1=Build, 2=Cards, 3=Association, 4=Sponsors
BRANCH_CARD_KEYS: tuple[str, str, str, str, str] = ("an", "bu", "ca", "as", "sp")
BRANCH_CARD_WORD_IDS: tuple[int, int, int, int, int] = (
    WORD_ANIMALS_ID,
    WORD_BUILD_ID,
    WORD_CARDS_ID,
    WORD_ASSOC_ID,
    WORD_SPONSORS_ID,
)
BRANCH_DEFAULT_EMA: tuple[float, float, float, float, float] = (0.95, 0.50, 0.95, 0.85, 0.50)


def compute_upg_rkl_loss(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    b: int,
    *,
    word_upg_id: int = WORD_UPGRADE_ID,
    q_weighted: bool = False,
) -> torch.Tensor:
    """Conditional upgrade-only anti-extinction reverse-KL `E_B[w_s * RKL(U || pi_cond(.|U))]`.

    Algebraically guarantees `d/dz_worker === 0.0` & `d/dz_harbor === 0.0` on UpgradeOrWorker frames.
    When `q_weighted=True`, weights each frame by `q(s).detach() = P(Upgrade | s)` so low-q frames
    never experience an exploded `coef/q` roulette tax.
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
    if q_weighted:
        p_u = torch.where(u_opt, lp_f.detach().exp(), torch.zeros_like(lp_f))
        q_w = torch.zeros(int(b), device=lp_f.device, dtype=torch.float32).index_add(0, own, p_u).clamp(0.0, 1.0)
        return (per_row * q_w * active_row.float()).mean()
    return (per_row * active_row.float()).mean()


def update_branch_pi_state_5way(
    *,
    emas: list[float],
    lams: list[float],
    buf_cnts: list[float],
    buf_n4u: int,
    buf_usum: float,
    buf_n: int,
    taus: tuple[float, float, float, float, float],
    ema_alpha: float,
    eta_up: float,
    eta_down: float,
    lam_max: float,
    coma_guard_usum: float,
    pi_enabled: bool,
) -> tuple[list[float], list[float], bool, bool]:
    """Update 5-card conditional 4u-share EMA & Damped PI Primal-Dual multipliers with hard coma guard (`#89`).

    Card order matches `ActionKind` (`0:An, 1:Bu, 2:Ca, 3:As, 4:Sp`).
    - Denominator `buf_n4u = sum(umask.bit_count() >= 4)` guarantees `sum_{k=0..4} f_k|4u >= 4.00 >> sum(taus) = 1.10`.
    - Integrates unlagged batch error `tau_k - f_k|4u` (`eta_up=0.10, eta_down=0.35, lam_max=1.5`).
    - Hard coma guard (`u_sum_batch < coma_guard_usum`): decays all 5 `lam[k] *= 0.90` and signals `coma_active=True`
      so caller zeroes ALL 5 active gains (including `k_p` proportional terms!).
    """
    if int(buf_n) < 50:
        return list(emas), list(lams), False, False
    u_sum_batch = float(buf_usum) / float(buf_n)
    if u_sum_batch < float(coma_guard_usum):
        return list(emas), [x * 0.90 for x in lams], True, True
    if int(buf_n4u) < 25:
        return list(emas), list(lams), False, False
    a_b = float(max(0.01, min(1.0, ema_alpha)))
    l_max = float(max(0.0, lam_max))
    new_emas = list(emas)
    new_lams = list(lams)
    denom = float(buf_n4u)
    for k in range(5):
        f_k = float(buf_cnts[k]) / denom
        new_emas[k] = (1.0 - a_b) * new_emas[k] + a_b * f_k
        if pi_enabled and float(eta_up) > 0.0 and float(taus[k]) > 0.0:
            err = float(taus[k]) - f_k
            step = (float(eta_up) if err > 0.0 else float(eta_down)) * err
            new_lams[k] = float(max(0.0, min(l_max, new_lams[k] + step)))
    return new_emas, new_lams, False, True


def compute_branch_pi_gains_5way(
    *,
    total_dec: int,
    branch_coef: float,
    anneal_start_m: float,
    anneal_end_m: float,
    emas: list[float],
    lams: list[float],
    taus: tuple[float, float, float, float, float],
    eta_up: float,
    kp: float,
    lam_max: float,
    coma_active: bool,
) -> tuple[float, tuple[float, float, float, float, float]]:
    """Compute effective `(coef, (u_an, u_bu, u_ca, u_as, u_sp))` for 5-way `L_branch_5way` (`#89`)."""
    zeros5 = (0.0, 0.0, 0.0, 0.0, 0.0)
    if float(branch_coef) <= 0.0 or coma_active:
        return 0.0, zeros5
    br_s = max(0.0, float(anneal_start_m) * 1e6)
    br_e = max(br_s + 1.0, float(anneal_end_m) * 1e6)
    if float(total_dec) <= br_s:
        br_anneal = 1.0
    elif float(total_dec) >= br_e:
        br_anneal = 0.0
    else:
        br_anneal = max(0.0, 1.0 - (float(total_dec) - br_s) / (br_e - br_s))
    if br_anneal <= 0.0:
        return 0.0, zeros5
    if float(eta_up) > 0.0:
        l_max = float(max(0.0, lam_max))
        us = tuple(
            br_anneal * float(max(0.0, min(l_max, lams[k] + float(kp) * (float(taus[k]) - emas[k]))))
            if float(taus[k]) > 0.0
            else 0.0
            for k in range(5)
        )
        eff_coef = 1.0 if any(u > 0.0 for u in us) else 0.0
        return eff_coef, us  # type: ignore[return-value]
    # Pure-P fallback when `--branch-lam-eta 0.0`
    us = tuple(max(0.0, float(taus[k]) - emas[k]) if float(taus[k]) > 0.0 else 0.0 for k in range(5))
    return float(branch_coef) * br_anneal, us  # type: ignore[return-value]


def update_branch_pi_state(
    *,
    ema_bu: float,
    ema_sp: float,
    lam_bu: float,
    lam_sp: float,
    buf_bu: float,
    buf_sp: float,
    buf_bu_or_sp: int,
    buf_usum: float,
    buf_n: int,
    tau_bu: float,
    tau_sp: float,
    ema_alpha: float,
    eta_up: float,
    eta_down: float,
    lam_max: float,
    coma_guard_usum: float,
    pi_enabled: bool,
) -> tuple[float, float, float, float, bool, bool]:
    """Backward-compatible 2-card wrapper around `update_branch_pi_state_5way`."""
    em, lm, coma, ok = update_branch_pi_state_5way(
        emas=[1.0, ema_bu, 1.0, 1.0, ema_sp],
        lams=[0.0, lam_bu, 0.0, 0.0, lam_sp],
        buf_cnts=[float(buf_bu_or_sp), buf_bu, float(buf_bu_or_sp), float(buf_bu_or_sp), buf_sp],
        buf_n4u=buf_bu_or_sp,
        buf_usum=buf_usum,
        buf_n=buf_n,
        taus=(0.0, tau_bu, 0.0, 0.0, tau_sp),
        ema_alpha=ema_alpha,
        eta_up=eta_up,
        eta_down=eta_down,
        lam_max=lam_max,
        coma_guard_usum=coma_guard_usum,
        pi_enabled=pi_enabled,
    )
    return em[1], em[4], lm[1], lm[4], coma, ok


def compute_branch_pi_gains(
    *,
    total_dec: int,
    branch_coef: float,
    anneal_start_m: float,
    anneal_end_m: float,
    ema_bu: float,
    ema_sp: float,
    lam_bu: float,
    lam_sp: float,
    tau_bu: float,
    tau_sp: float,
    eta_up: float,
    kp: float,
    lam_max: float,
    coma_active: bool,
) -> tuple[float, float, float]:
    """Backward-compatible 2-card wrapper around `compute_branch_pi_gains_5way`."""
    eff_c, us = compute_branch_pi_gains_5way(
        total_dec=total_dec,
        branch_coef=branch_coef,
        anneal_start_m=anneal_start_m,
        anneal_end_m=anneal_end_m,
        emas=[1.0, ema_bu, 1.0, 1.0, ema_sp],
        lams=[0.0, lam_bu, 0.0, 0.0, lam_sp],
        taus=(0.0, tau_bu, 0.0, 0.0, tau_sp),
        eta_up=eta_up,
        kp=kp,
        lam_max=lam_max,
        coma_active=coma_active,
    )
    return eff_c, us[1], us[4]


def compute_branch_floor_loss(
    logp: torch.Tensor,
    option_words: torch.Tensor,
    owner: torch.Tensor,
    maps_bid_me: torch.Tensor,
    b: int,
    *,
    delta_bu: float = 0.0,
    delta_sp: float = 0.0,
    deltas: tuple[float, float, float, float, float] | list[float] | None = None,
    coef: float,
    phi_log_coef: float = 0.20,
    plan11_bid: int = PLAN11_BOARD_ID,
) -> torch.Tensor:
    """5-Card Symmetric, Anti-Free-Fall, `1/B`-Normalized Upgrade Anti-Extinction Floor (`L_branch_5way`, `#89/#90/#91`).

    Mathematical Guarantees (zero edits to `model_ppo.py` — uses `logp` only):
      - Symmetric across ALL 5 action cards `k in {0:An, 1:Bu, 2:Ca, 3:As, 4:Sp}` with ZERO blind spots across
        all `5! = 120` upgrade orders (works identically when `Sp=100%` early leaves `{Bu, As}` or `{Ca, Bu}`!).
      - Exact `0.0` loss whenever all `u_k <= 0` (exact `0.0000` at JDansp human meta `(98, 56, 81, 46, 90)`!).
      - For each active `k` (`u_k > 0`) on non-`plan11` unmasked rows with `has_k & (n_u >= 2)` (let `R_k = U - {k}`):
        `ell_k = 0.5 * scale * q_U * u_k * (1 - r_k) * (r_k + phi_log) * (-lp_k + sum_{j in R_k} q_r(j) * lp_j)`
        with `scale = 1.0` at `n_u == 2` and `0.25` at `n_u >= 3`, detached `q_U = P(U | s)`, detached `r_k = p_k / (p_k + p_R)`,
        and overflow-safe detached conditional softmax `q_r(j) = p_j / p_R` over `R_k`.
      - Exact Universal Anti-Free-Fall Invariant: downward push on every `j in R_k` has exact coefficient
        `0.5 * scale * u_k * P(j) * (r_k + phi_log) -> 0` linearly as `P(j) -> 0` (impossible to free-fall `p ~ 0`
        options!), while non-vanishing `phi_log = 0.20` guarantees upward rescue even from `r_k -> 0` extinction!
      - Exact `log Z` cancellation, `sum(dz) === 0.0` (zero `logit_z` drift), and `c_Worker === 0.0` on EVERY frame!
      - Strictly excludes `w2_1w`-masked (`lp <= -1e10`) options and `plan11` (`maps_bid_me == plan11_bid`).
    """
    u_vec = (
        [max(0.0, float(x)) for x in deltas]
        if deltas is not None
        else [0.0, max(0.0, float(delta_bu)), 0.0, 0.0, max(0.0, float(delta_sp))]
    )
    if float(coef) <= 0.0 or int(b) <= 0 or WORD_UPGRADE_ID < 0 or not any(u > 0.0 for u in u_vec):
        return logp.new_zeros((), dtype=torch.float32)

    lp_f = logp.float()
    dev = lp_f.device
    own = owner.long()
    w0 = option_words[:, 0].long()
    w1 = option_words[:, 1].long()

    valid_opt = torch.isfinite(lp_f.detach()) & (lp_f.detach() > -1e10)
    u_opt = (w0 == WORD_UPGRADE_ID) & valid_opt
    n_u = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, u_opt.float())
    non11 = maps_bid_me.long() != int(plan11_bid)
    scale = torch.where(n_u < 2.5, 1.0, 0.25)

    p_u_opt = torch.where(u_opt, lp_f.detach().exp(), torch.zeros_like(lp_f))
    q_u = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, p_u_opt).clamp(0.0, 1.0)

    phi_l = float(max(0.0, phi_log_coef))
    tot_ell = torch.zeros(int(b), device=dev, dtype=torch.float32)

    for k in range(5):
        u_k = u_vec[k]
        wid = BRANCH_CARD_WORD_IDS[k]
        if u_k <= 0.0 or wid < 0:
            continue
        is_k = u_opt & (w1 == wid)
        is_rk = u_opt & (~is_k)
        has_k = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, is_k.float()) >= 0.5
        has_rk = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, is_rk.float()) >= 0.5
        mask_k = non11 & has_k & has_rk
        z_k = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(
            0, own, torch.where(is_k, lp_f, torch.zeros_like(lp_f))
        )
        with torch.no_grad():
            top_rk = torch.full((int(b),), -1e30, device=dev, dtype=torch.float32).scatter_reduce(
                0, own, torch.where(is_rk, lp_f.detach(), torch.full_like(lp_f, -1e30)), "amax"
            )
            top_rk_safe = torch.where(has_rk, top_rk, torch.zeros_like(top_rk))
            exp_rk = torch.where(
                is_rk,
                (lp_f.detach() - top_rk_safe.index_select(0, own)).clamp(-60.0, 0.0).exp(),
                torch.zeros_like(lp_f),
            )
            sum_rk = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, exp_rk)
            lse_rk_det = top_rk_safe + sum_rk.clamp_min(1e-12).log()
            q_r = exp_rk / sum_rk.clamp_min(1e-12).index_select(0, own)
            r_k = torch.sigmoid(torch.where(mask_k, z_k.detach() - lse_rk_det, torch.zeros_like(z_k)))
            g_k = (1.0 - r_k) * (r_k + phi_l)
        q_lp_rk = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(
            0, own, torch.where(is_rk, q_r * lp_f, torch.zeros_like(lp_f))
        )
        tot_ell = tot_ell + torch.where(mask_k, 0.5 * scale * q_u * float(u_k) * g_k * (-z_k + q_lp_rk), torch.zeros_like(z_k))

    return float(coef) * tot_ell.sum() / float(b)


def update_uow_floor_pi_state(
    *,
    ema_uow: float,
    lam_uow: float,
    buf_upg: int,
    buf_wrk: int,
    tau_uow: float,
    ema_alpha: float,
    eta_up: float,
    eta_down: float,
    lam_max: float,
    enabled: bool,
) -> tuple[float, float, bool]:
    """Update directly controlled `f_uow_upg = uow_upgrade / (uow_upgrade + uow_worker)` PI state (`#63/#64/#65`).

    Returns `(ema_uow, lam_uow, consumed_buffer)`.
    - Waits until `buf_upg + buf_wrk >= 100` so noisy early ticks never destabilize the integrator.
    - Integrates unlagged batch error `tau_uow - f_batch` (`eta_up=0.10, eta_down=0.35, lam_max=1.5`).
    """
    tot = int(buf_upg) + int(buf_wrk)
    if tot < 100:
        return ema_uow, lam_uow, False
    f_batch = float(buf_upg) / float(tot)
    a_u = float(max(0.01, min(1.0, ema_alpha)))
    ema_uow = (1.0 - a_u) * ema_uow + a_u * f_batch
    if enabled and float(tau_uow) > 0.0 and float(eta_up) > 0.0:
        l_max = float(max(0.0, lam_max))
        err = float(tau_uow) - f_batch
        step = (float(eta_up) if err > 0.0 else float(eta_down)) * err
        lam_uow = float(max(0.0, min(l_max, lam_uow + step)))
    return ema_uow, lam_uow, True


def compute_uow_floor_gain(
    *,
    total_dec: int,
    tau_uow: float,
    anneal_start_m: float,
    anneal_end_m: float,
    ema_uow: float,
    lam_uow: float,
    kp: float,
    lam_max: float,
) -> float:
    """Compute effective `u_4u` gain for `compute_uow_floor_loss` (`200M -> 350M -> 0.0` linear anneal)."""
    if float(tau_uow) <= 0.0:
        return 0.0
    s_dec = max(0.0, float(anneal_start_m) * 1e6)
    e_dec = max(s_dec + 1.0, float(anneal_end_m) * 1e6)
    if float(total_dec) <= s_dec:
        anneal = 1.0
    elif float(total_dec) >= e_dec:
        anneal = 0.0
    else:
        anneal = max(0.0, 1.0 - (float(total_dec) - s_dec) / (e_dec - s_dec))
    if anneal <= 0.0:
        return 0.0
    l_max = float(max(0.0, lam_max))
    return anneal * float(max(0.0, min(l_max, lam_uow + float(kp) * (float(tau_uow) - ema_uow))))


def compute_uow_floor_loss(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    ctx0: torch.Tensor,
    b: int,
    *,
    u_gain: float,
    phi_log_coef: float = 0.25,
) -> torch.Tensor:
    """Exact upgrade-neutral `logp`-only 2-CP Upgrade floor (`L_uow_floor`, `#61/#62/#63/#64/#65`).

    Mathematical Guarantees (zero edits to `model_ppo.py`):
      - Applies on ALL maps (incl. `plan11`) on unmasked `2-CP UOW` rows (`ctx0 == WORD_UOW_ID`, `n_u >= 1`, `n_wrk == 1`).
      - Strictly filters `valid_opt = isfinite(lp) & lp > -1e10` on BOTH `u_opt` & `wrk_opt` -> exact `0.0` on `w2_1w` rows!
      - Non-vanishing coma-proof gradient envelope: `g_w(q_bar) = (1 - q_bar) * (q_bar + phi_log)` (`0.25` at `q=0`, peaks `0.391`
        at `q=0.375`, `0.0` at `q=1`).
      - Normalized by `|U| / (|U| + 1)`: `L` cancels identically (`-1 + 1 = 0`), `sum(dz) === 0.0` (zero `logit_z` drift),
        `Delta(log Z_U - z_W) === +1.000` invariant across `|U| in {1..5}`, and `Delta(z_u1 - z_u2) === 0.000` (100% orthogonal
        to `L_branch` & `#19`!).
      - Normalized by `1/B` (`mb`-invariant).
    """
    if float(u_gain) <= 0.0 or int(b) <= 0 or WORD_UPGRADE_ID < 0 or WORD_WORKER_ID < 0 or WORD_UOW_ID < 0:
        return logp.new_zeros((), dtype=torch.float32)

    lp_f = logp.float()
    dev = lp_f.device
    own = owner.long()
    w0 = option_words_0.long()

    valid_opt = torch.isfinite(lp_f.detach()) & (lp_f.detach() > -1e10)
    u_opt = (w0 == WORD_UPGRADE_ID) & valid_opt
    wrk_opt = (w0 == WORD_WORKER_ID) & valid_opt

    n_u = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, u_opt.float())
    n_wrk = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, wrk_opt.float())
    is_uow = (ctx0.long() == WORD_UOW_ID) & (n_u >= 1.0) & (n_wrk >= 0.5) & (n_wrk < 1.5)

    p_u = torch.where(u_opt, lp_f.detach().exp(), torch.zeros_like(lp_f))
    q_bar = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(0, own, p_u).clamp(0.0, 1.0)
    g_w = (1.0 - q_bar) * (q_bar + float(max(0.0, phi_log_coef)))

    sum_lp_u = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(
        0, own, torch.where(u_opt, lp_f, torch.zeros_like(lp_f))
    )
    lp_w = torch.zeros(int(b), device=dev, dtype=torch.float32).index_add(
        0, own, torch.where(wrk_opt, lp_f, torch.zeros_like(lp_f))
    )
    norm_k = n_u / (n_u + 1.0)
    ell_row = norm_k * float(u_gain) * g_w * (-(sum_lp_u / n_u.clamp_min(1.0)) + lp_w)
    ell = torch.where(is_uow, ell_row, torch.zeros_like(ell_row))
    return ell.sum() / float(b)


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
def _plan_build2_upgrade_overrides(
    counts_np: np.ndarray,
    opt_words_np: np.ndarray,
    ep_ids_np: np.ndarray,
    actors_np: np.ndarray,
    force_prob: float,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int, bool]]]:
    """Zero-sync per-episode+seat Build II skill-injection planner (strictly 2-CP `Worker`-safe, #118/#120!).

    Covers BOTH `Frame::UpgradeAction` AND `Frame::UpgradeOrWorker` with ZERO mid-pipeline GPU sync:
      - Uses deterministic per-(episode_id, actor) hash (`h < thresh`) on CPU metadata to split
        `('upgrade', 'build')` rows into `forced_triples` and `free_cands`.
      - `forced_triples`: list of `(r, loc, g)` applied asynchronously on GPU via `torch.where` gated on
        `gpu_l["option_words"][picked_l_gpu[r], 0] == WORD_UPGRADE_ID` (never overrides `Worker` or
        `w2_1w`-masked rows!). Because `loc` is strictly an upgrade option, checking `int(act_l_np[r]) == loc`
        post-D2H in `_commit_and_step` is an exact biconditional for whether the override fired.
      - `free_cands`: list of `(r, loc, s_off, is_pure)` evaluated post-D2H in `_commit_and_step` using the
        still-untouched CPU `option_words[s_off + chosen_loc, 0] == WORD_UPGRADE_ID` (100% bit-exact!).
    """
    forced_triples: list[tuple[int, int, int]] = []
    free_cands: list[tuple[int, int, int, bool]] = []
    if WORD_UPGRADE_ID < 0 or WORD_BUILD_ID < 0 or counts_np.size == 0 or opt_words_np.shape[0] == 0:
        return forced_triples, free_cands
    # Fast vectorized scan for options that are `('upgrade', 'build')`
    b_mask = (opt_words_np[:, 0] == WORD_UPGRADE_ID) & (opt_words_np[:, 1] == WORD_BUILD_ID)
    if not b_mask.any():
        return forced_triples, free_cands
    b_globs = np.flatnonzero(b_mask)
    ends = np.cumsum(counts_np, dtype=np.int64)
    starts = ends - counts_np.astype(np.int64, copy=False)
    cand_rows = np.searchsorted(ends, b_globs, side="right")

    thresh = int(round(max(0.0, min(1.0, float(force_prob))) * 65536.0))
    for r_i, g_i in zip(cand_rows, b_globs):
        r = int(r_i)
        g = int(g_i)
        s = int(starts[r])
        e = int(ends[r])
        loc = g - s
        ep = int(ep_ids_np[r])
        ac = int(actors_np[r])
        h = (((ep * 6364136223846793005 + ac * 1442695040888963407) & 0xFFFFFFFFFFFFFFFF) >> 32) & 0xFFFF
        if thresh > 0 and h < thresh:
            forced_triples.append((r, loc, g))
        else:
            is_pure = not bool((opt_words_np[s:e, 0] != WORD_UPGRADE_ID).any())
            free_cands.append((r, loc, s, is_pure))
    return forced_triples, free_cands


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


def piecewise_ent_schedule(
    decisions: int,
    start_val: float,
    mid_val: float,
    end_val: float,
    mid_decisions: int,
    total_decisions: int,
) -> float:
    """Two-segment smooth cosine/piecewise entropy schedule (falls back to linear when `mid_val < 0`)."""
    if mid_val < 0.0 or mid_decisions <= 0 or mid_decisions >= total_decisions:
        return linear_schedule(decisions, start_val, end_val, total_decisions)
    if decisions <= mid_decisions:
        prog = min(1.0, max(0.0, float(decisions) / float(max(1, mid_decisions))))
        return mid_val + 0.5 * (start_val - mid_val) * (1.0 + math.cos(math.pi * prog))
    prog = min(1.0, max(0.0, float(decisions - mid_decisions) / float(max(1, total_decisions - mid_decisions))))
    return end_val + 0.5 * (mid_val - end_val) * (1.0 + math.cos(math.pi * prog))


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


def _apply_opp_turn_events(
    opp_turn_events: list[dict[str, Any]],
    last_learner_idx: np.ndarray,
    last_learner_ep: np.ndarray,
    *,
    actor_cpu: np.ndarray,
    opp_turn_after: np.ndarray,
    slot_offset: int = 0,
) -> tuple[int, int]:
    """Record the FIRST opponent `Frame::Turn` following learner's open step in `VsOpponent` slots.

    Must run BEFORE `apply_delayed_terminals` clears `last_learner_idx[slot] = -1`!
    Only writes when `opp_turn_after[idx] == -1`, preserving any earlier forced opponent Turn
    or earlier opponent Turn so `opp_turn_after[idx]` always stores the immediate next opponent Turn.
    """
    patched = 0
    ignored = 0
    for ev in opp_turn_events:
        slot = int(ev["slot_id"]) + slot_offset
        ep = int(ev["episode_id"])
        idx = int(last_learner_idx[slot])
        if idx < 0 or int(last_learner_ep[slot]) != ep:
            ignored += 1
            continue
        if "actor" in ev and int(ev["actor"]) == int(actor_cpu[idx]):
            ignored += 1
            continue
        if int(opp_turn_after[idx]) == -1:
            opp_turn_after[idx] = np.int8(int(ev["action_kind"]))
            patched += 1
    return patched, ignored


def _default_search_rgsc_watermark(pool_len: int, buf_cap_per_pool: int) -> int:
    """Compute per-pool low-watermark for Search-RGSC auto-refill.

    Targets `max(512, pool_len // 4)` (e.g. `512` for a 2,000-seed pool with 4,096/pool Rust
    capacity -> `512 + 2,000 = 2,512 <= 4,096`, zero drops), clamped to
    `<= min(pool_len // 2, buf_cap_per_pool // 2)` so small pools or custom caps maintain
    >= 50% hysteresis without thrashing every update.
    """
    n = int(pool_len)
    if n <= 1:
        return 1
    target = max(512, n // 4)
    cap_upper = max(1, min(n // 2, max(1, int(buf_cap_per_pool)) // 2))
    return max(1, min(target, cap_upper))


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
        asym_excluded_maps: list[str] | None = None,
        pack_len_align: int = 16,
        collect_inc_aux: bool = False,
        rgsc_restart_prob: float = 0.0,
        rgsc_min_turn: int = 12,
        rgsc_max_turn: int = 30,
        rgsc_max_buf: int = 16384,
        rgsc_selfplay_only: bool = True,
        search_rgsc_prob: float = 0.0,
        search_rgsc_min_turn: int = 10,
        search_rgsc_max_turn: int = 28,
        search_rgsc_max_buf: int = 8192,
        collect_history: bool = False,
        enc_v20: bool = False,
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
        self.map_weights = list(map_weights) if map_weights else []
        self.opp_map_pool = list(opp_map_pool) if opp_map_pool else []
        self.opp_map_weights = list(opp_map_weights) if opp_map_weights else []
        self.asym_selfplay_prob = float(asym_selfplay_prob)
        self.asym_excluded_maps = list(asym_excluded_maps) if asym_excluded_maps else []
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        self.rgsc_restart_prob = float(rgsc_restart_prob)
        self.rgsc_min_turn = int(rgsc_min_turn)
        self.rgsc_max_turn = int(rgsc_max_turn)
        self.rgsc_max_buf = max(1, int(rgsc_max_buf))
        self.rgsc_selfplay_only = bool(rgsc_selfplay_only)
        self.search_rgsc_prob = assert_valid_search_rgsc_prob(float(search_rgsc_prob))
        self.search_rgsc_min_turn = int(search_rgsc_min_turn)
        self.search_rgsc_max_turn = int(search_rgsc_max_turn)
        self.search_rgsc_max_buf = max(1, int(search_rgsc_max_buf))
        self.collect_history = bool(collect_history)
        self.enc_v20 = bool(enc_v20)
        rgsc_buf_per_pool = max(1, self.rgsc_max_buf // max(1, self.num_pools))
        search_rgsc_buf_per_pool = max(1, self.search_rgsc_max_buf // max(1, self.num_pools))
        self._search_rgsc_buf_per_pool: int = int(search_rgsc_buf_per_pool)
        self.search_rgsc_refills: int = 0
        self._search_rgsc_pool_refills: list[int] = [0] * self.num_pools
        self.search_rgsc_refill_pushed: int = 0
        use_v18 = (self.encoder_version >= 18) or self.enc_v20
        init_frac = self.pool_fraction if init_pool_active else 0.0
        self._pool_fracs = self._compute_pool_fracs(init_frac)
        self._active_group_fracs: list[tuple[int, float]] = []
        self._active_group_counts: list[list[tuple[int, int]]] = []
        self._active_per_pool_groups: list[list[tuple[int, float]]] = []

        def _make_pool(p_idx: int) -> Any:
            base_kw = dict(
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
                map_weights=(self.map_weights if self.map_weights else None),
                collect_inc_aux=self.collect_inc_aux,
                asym_excluded_maps=(self.asym_excluded_maps if self.asym_excluded_maps else None),
            )
            rgsc_kw = dict(
                rgsc_restart_prob=self.rgsc_restart_prob,
                rgsc_min_turn=self.rgsc_min_turn,
                rgsc_max_turn=self.rgsc_max_turn,
                rgsc_max_buf=rgsc_buf_per_pool,
            )
            hist_kw = dict(collect_history=self.collect_history)
            v20_kw = dict(rgsc_selfplay_only=self.rgsc_selfplay_only, enc_v20=self.enc_v20)
            srgsc_kw = dict(
                search_rgsc_prob=self.search_rgsc_prob,
                search_rgsc_min_turn=self.search_rgsc_min_turn,
                search_rgsc_max_turn=self.search_rgsc_max_turn,
                search_rgsc_max_buf=search_rgsc_buf_per_pool,
            )
            try:
                return arknova_rs.PpoVecEnv(**base_kw, **rgsc_kw, **hist_kw, **v20_kw, **srgsc_kw)
            except TypeError:
                if self.search_rgsc_prob > 0.0:
                    raise
                try:
                    return arknova_rs.PpoVecEnv(**base_kw, **rgsc_kw, **hist_kw, **v20_kw)
                except TypeError:
                    if self.enc_v20:
                        raise
                    try:
                        return arknova_rs.PpoVecEnv(**base_kw, **rgsc_kw, **hist_kw)
                    except TypeError:
                        if self.collect_history:
                            raise
                        try:
                            return arknova_rs.PpoVecEnv(**base_kw, **rgsc_kw)
                        except TypeError:
                            if self.rgsc_restart_prob > 0.0:
                                raise
                            return arknova_rs.PpoVecEnv(**base_kw)

        self.pools = [_make_pool(p) for p in range(self.num_pools)]
        self._has_rgsc = bool(self.pools and hasattr(self.pools[0], "record_v_world") and hasattr(self.pools[0], "rgsc_stats"))
        pin = device.type == "cuda"
        self.l_bufs = [
            PinnedStagingBuffer(
                self.envs_per_pool,
                encoder_version=self.encoder_version,
                privileged=self.privileged,
                pin_memory=pin,
                enc_v20=self.enc_v20,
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
                enc_v20=self.enc_v20,
            )
            for _ in range(self.num_pools)
        ]
        self.boot_buf = PinnedStagingBuffer(
            self.envs_per_pool,
            encoder_version=self.encoder_version,
            privileged=self.privileged,
            option_cap=64,  # encode_all_for_bootstrap_into skips options!
            pin_memory=pin,
            enc_v20=self.enc_v20,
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
                enc_v20=self.enc_v20,
                collect_history=self.collect_history,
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
            enc_v20=self.enc_v20,
            collect_history=self.collect_history,
        )
        # Pre-allocated pinned D2H/H2D staging buffers for async action, value & mask transfers!
        self.d2h_act_l = [torch.empty((self.envs_per_pool,), dtype=torch.int32, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_val_l = [torch.empty((2, self.envs_per_pool), dtype=torch.float32, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_act_o = [torch.empty((self.envs_per_pool,), dtype=torch.int32, pin_memory=pin) for _ in range(self.num_pools)]
        self.w2_pin = [torch.empty((self.envs_per_pool,), dtype=torch.uint8, pin_memory=pin) for _ in range(self.num_pools)]
        self.b2_pin = [torch.empty((self.envs_per_pool, 3), dtype=torch.int64, pin_memory=pin) for _ in range(self.num_pools)]
        self.d2h_events = [torch.cuda.Event() if pin else None for _ in range(self.num_pools)]
        self.active_pool_frac = float(init_frac)
        self.states: list[tuple[Any, ...]] = [None] * self.num_pools  # type: ignore[list-item]
        self._prime_initial()

    def _prime_initial(self) -> None:
        for p in range(self.num_pools):
            need_o = (self._pool_fracs[p] > 0.0) or self.pools[p].has_vs_opponent_slots()
            def _do(pool=self.pools[p], lb=self.l_bufs[p], ob=self.o_bufs[p], no=need_o):
                return pool.encode_initial_into(lb.rust_dict, ob.rust_dict if no else None)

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
        if abs(frac - self.active_pool_frac) < 1e-6 and not self._active_group_fracs:
            return
        self._active_group_fracs = []
        self._active_group_counts = []
        self.active_pool_frac = frac
        self._pool_fracs = self._compute_pool_fracs(frac)
        for p in range(self.num_pools):
            self.pools[p].set_pool_fraction(self._pool_fracs[p])

    def _quantize_group_counts(self, cleaned: list[tuple[int, float]]) -> list[tuple[int, int]]:
        """Match Rust `compute_group_modes` integer slot allocation per pool so sub-slot anneal jitter is a no-op."""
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
        """Configure simultaneous multi-group `VsOpponent` fractions across pools.

        When `num_pools == 2`, `len(groups) == 2`, and `max(2*f0, 2*f1) <= 0.85`, pins one group to
        each pool at `2x` fraction (`Pool 0 -> [(oid0, 2*f0)]`, `Pool 1 -> [(oid1, 2*f1)]`): preserves
        exact global `(f0, f1)` opponent mix while halving opponent GPU launches and doubling batch size!
        Falls back cleanly to symmetric cloning across pools otherwise.
        """
        cleaned = [(int(oid), float(max(0.0, min(1.0, f)))) for oid, f in groups if float(f) > 1e-9]
        if (
            self.num_pools == 2
            and len(cleaned) == 2
            and max(2.0 * cleaned[0][1], 2.0 * cleaned[1][1]) <= 0.85 + 1e-9
        ):
            per_pool_groups: list[list[tuple[int, float]]] = [
                [(cleaned[0][0], min(1.0, 2.0 * cleaned[0][1]))],
                [(cleaned[1][0], min(1.0, 2.0 * cleaned[1][1]))],
            ]
        else:
            per_pool_groups = [list(cleaned) for _ in range(self.num_pools)]
        q_counts = [self._quantize_group_counts(pg) for pg in per_pool_groups]
        if (not immediate) and q_counts == self._active_group_counts and bool(self._active_group_fracs) == bool(cleaned):
            return
        self._active_group_fracs = list(cleaned)
        self._active_group_counts = q_counts
        self._active_per_pool_groups = [list(pg) for pg in per_pool_groups]
        tot = min(1.0, sum(f for _, f in cleaned))
        self.active_pool_frac = tot
        self._pool_fracs = [min(1.0, sum(f for _, f in pg)) for pg in per_pool_groups]
        for p in range(self.num_pools):
            self.pools[p].set_group_fractions(per_pool_groups[p], immediate=immediate)
        if immediate:
            self._prime_initial()

    def set_opp_snap_id(self, opp_id: int, snap_id: int) -> None:
        for p in range(self.num_pools):
            self.pools[p].set_opp_snap_id(int(opp_id), int(snap_id))

    def set_asym_selfplay_prob(self, prob: float) -> None:
        self.asym_selfplay_prob = float(max(0.0, min(1.0, prob)))
        for p in range(self.num_pools):
            self.pools[p].set_asym_selfplay_prob(self.asym_selfplay_prob)

    def set_opp_map_weights(self, weights: list[float]) -> None:
        self.opp_map_weights = [float(w) for w in weights]
        for p in range(self.num_pools):
            self.pools[p].set_opp_map_weights(self.opp_map_weights)

    def is_selfplay_slot_mask(self) -> np.ndarray:
        """Return `bool[total_envs]` mask: True for `SelfPlay` slots, False for `VsOpponent` slots.

        Mirrors Rust `compute_group_modes` / `compute_pool_modes` using exact `f32::round()`
        (round-half-away-from-zero) semantics so `.5` ties match Rust 1:1.
        """
        def _rust_round_usize(n: int, frac: float) -> int:
            v = float(np.float32(n) * np.float32(max(0.0, min(1.0, frac))))
            return int(math.floor(v + 0.5))

        mask = np.zeros(self.total_envs, dtype=np.bool_)
        n_envs = int(self.envs_per_pool)
        for p in range(self.num_pools):
            if self._active_per_pool_groups and p < len(self._active_per_pool_groups):
                n_opp = 0
                for _, f in self._active_per_pool_groups[p]:
                    fc = max(0.0, min(1.0, float(f)))
                    if fc <= 0.0:
                        continue
                    n_g = _rust_round_usize(n_envs, fc)
                    if n_g == 0 and fc > 0.0:
                        n_g = 1
                    if n_opp + n_g > n_envs:
                        n_g = max(0, n_envs - n_opp)
                    n_opp += n_g
            else:
                n_opp = _rust_round_usize(n_envs, float(self._pool_fracs[p]))
            n_opp = max(0, min(n_envs, n_opp))
            n_sp = n_envs - n_opp
            base = p * n_envs
            mask[base : base + n_sp] = True
        return mask

    @torch.no_grad()
    def _run_opp_forward(
        self,
        p: int,
        n_o: int,
        m_o: int,
        pack_o: int,
        meta: dict[str, Any],
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | dict[int, FastArkNovaPPONet] | None,
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | dict[int, CudaGraphRolloutRunner | None] | None,
        use_bf16: bool,
    ) -> None:
        is_cuda = self.device.type == "cuda"
        gpu_o, pk_o_eff = self.o_gpu_stages[p].stage_from_pinned(
            self.o_bufs[p],
            n=n_o,
            m=m_o,
            pack_len=pack_o,
            include_priv=False,
            include_options=True,
            v20_global_np=meta.get("opp_v20_global"),
            pub_history_np=meta.get("opp_pub_history"),
        )
        if isinstance(opp_net, dict):
            opp_groups = meta.get("opp_groups") or []
            for oid, n0, n1, m0, m1 in opp_groups:
                if n1 <= n0:
                    continue
                g_net = opp_net.get(int(oid))
                assert g_net is not None, f"Missing opp_net for opp_id={oid}"
                sub_gpu: dict[str, torch.Tensor] = {
                    "scalars": gpu_o["scalars"][n0:n1],
                    "context": gpu_o["context"][n0:n1],
                    "packed_card_ids": gpu_o["packed_card_ids"][n0:n1],
                    "packed_set_extras": gpu_o["packed_set_extras"][n0:n1],
                    "packed_slot_kind": gpu_o["packed_slot_kind"][n0:n1],
                    "maps_dyn": gpu_o["maps_dyn"][n0:n1],
                    "maps_bid": gpu_o["maps_bid"][n0:n1],
                    "counts": gpu_o["counts"][n0:n1],
                    "option_words": gpu_o["option_words"][m0:m1],
                    "option_cards": gpu_o["option_cards"][m0:m1],
                    "option_numbers": gpu_o["option_numbers"][m0:m1],
                    "option_cell_ids": gpu_o["option_cell_ids"][m0:m1],
                    "option_packed_slots": gpu_o["option_packed_slots"][m0:m1],
                    "option_build_cat": gpu_o["option_build_cat"][m0:m1],
                    "owner": gpu_o["owner"][m0:m1],
                }
                if "v20_global" in gpu_o:
                    sub_gpu["v20_global"] = gpu_o["v20_global"][n0:n1]
                if "pub_history" in gpu_o:
                    sub_gpu["pub_history"] = gpu_o["pub_history"][n0:n1]
                g_cg = opp_graph_runners.get(int(oid)) if isinstance(opp_graph_runners, dict) else None
                if g_cg is not None:
                    with torch.no_grad():
                        logp_g, _, _ = g_cg.forward_act(sub_gpu, pack_len=pk_o_eff, need_value=False)
                else:
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        sub_in = slice_v20_batch_to_v18(sub_gpu) if (not getattr(g_net, "enc_v20", False) and "v20_global" in sub_gpu) else sub_gpu
                        logp_g, _, _ = g_net.forward_act(sub_in, pack_len=pk_o_eff, need_value=False)
                act_g, _, _ = g_net.sample_actions(logp_g, sub_gpu["owner"].long(), sub_gpu["counts"])
                self.d2h_act_o[p][n0:n1].copy_(act_g, non_blocking=is_cuda)
            return

        pool_opp = opp_net[p] if isinstance(opp_net, (list, tuple)) else opp_net
        assert pool_opp is not None
        # Fix P0-B: single PFSP runner (`len==1`) serves ALL pools (Pool 1 carries 100% VsOpp when frac<=0.4!)
        if isinstance(opp_graph_runners, (list, tuple)):
            if p < len(opp_graph_runners):
                opp_cg = opp_graph_runners[p]
            elif len(opp_graph_runners) == 1:
                opp_cg = opp_graph_runners[0]
            else:
                opp_cg = None
        elif isinstance(opp_graph_runners, dict):
            opp_cg = opp_graph_runners.get(1)
        else:
            opp_cg = None
        if opp_cg is not None:
            with torch.no_grad():
                logp_o, _, _ = opp_cg.forward_act(gpu_o, pack_len=pk_o_eff, need_value=False)
        else:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                opp_in = slice_v20_batch_to_v18(gpu_o) if (not getattr(pool_opp, "enc_v20", False) and "v20_global" in gpu_o) else gpu_o
                logp_o, _, _ = pool_opp.forward_act(opp_in, pack_len=pk_o_eff, need_value=False)
        act_o_gpu, _, _ = pool_opp.sample_actions(logp_o, gpu_o["owner"].long(), gpu_o["counts"])
        self.d2h_act_o[p][:n_o].copy_(act_o_gpu, non_blocking=is_cuda)

    @torch.no_grad()
    def stagger_envs(
        self,
        learner_net: FastArkNovaPPONet,
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | dict[int, FastArkNovaPPONet] | None = None,
        *,
        rounds: int = 16,
        horizon: int = 16,
        use_bf16: bool = True,
        rollout_graph_runner: CudaGraphRolloutRunner | None = None,
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | dict[int, CudaGraphRolloutRunner | None] | None = None,
    ) -> float:
        """Zero-bias R=16x16 stratified environment staggering (eliminates start/resume sync wave!).

        Steps all pools for `rounds * horizon` ticks (`256` ticks ~ 1 full game) using live policies,
        resetting stratum `r` (`slot_id % rounds == r`) at the end of round `r`. Leaves slots at
        exact uniform ages `{0, horizon, 2*horizon, ..., (rounds-1)*horizon}` with zero residual
        stats/audits and zero bias (every game started cleanly from t=0 under the live policy).
        """
        r_cnt = int(rounds)
        h_cnt = int(horizon)
        if r_cnt <= 0 or h_cnt <= 0:
            return 0.0
        t0 = time.perf_counter()
        learner_net.eval()
        if isinstance(opp_net, dict):
            for on in opp_net.values():
                if on is not None:
                    on.eval()
        elif isinstance(opp_net, (list, tuple)):
            for on in opp_net:
                if on is not None:
                    on.eval()
        elif opp_net is not None:
            opp_net.eval()

        is_cuda = self.device.type == "cuda"
        tmp_l_stage = GpuStagingBuffer(
            self.envs_per_pool,
            self.device,
            encoder_version=self.encoder_version,
            privileged=self.privileged,
            include_options=True,
            opt_cap=max(4096, self.envs_per_pool * 24),
            pack_len_align=self.pack_len_align,
            enc_v20=self.enc_v20,
            collect_history=self.collect_history,
        )
        try:
            for r in range(r_cnt):
                for _ in range(h_cnt):
                    for p in range(self.num_pools):
                        n_l, m_l, pack_l, n_o, m_o, pack_o, meta = self.states[p]
                        if n_l > 0:
                            gpu_l, pk_l_eff = tmp_l_stage.stage_from_pinned(
                                self.l_bufs[p], n=n_l, m=m_l, pack_len=pack_l,
                                include_priv=self.privileged, include_options=True,
                                v20_global_np=meta.get("v20_global"),
                                pub_history_np=meta.get("pub_history"),
                            )
                            if rollout_graph_runner is not None:
                                logp_l, _, _ = rollout_graph_runner.forward_act(
                                    gpu_l, pack_len=pk_l_eff, need_value=False
                                )
                            else:
                                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                                    logp_l, _, _ = learner_net.forward_act(gpu_l, pack_len=pk_l_eff, need_value=False)
                            act_l_gpu, _, _ = learner_net.sample_actions(logp_l, gpu_l["owner"].long(), gpu_l["counts"])
                            self.d2h_act_l[p][:n_l].copy_(act_l_gpu, non_blocking=is_cuda)
                        if n_o > 0:
                            self._run_opp_forward(p, n_o, m_o, pack_o, meta, opp_net, opp_graph_runners, use_bf16)
                        if self.d2h_events[p] is not None:
                            self.d2h_events[p].record()
                            self.d2h_events[p].synchronize()
                        act_l_np = self.d2h_act_l[p][:n_l].numpy() if n_l > 0 else np.empty((0,), dtype=np.int32)
                        act_o_np = self.d2h_act_o[p][:n_o].numpy() if n_o > 0 else np.empty((0,), dtype=np.int32)
                        use_dual = (self._pool_fracs[p] > 0.0) or (n_o > 0) or self.pools[p].has_vs_opponent_slots()
                        if use_dual:
                            def _sd(pool=self.pools[p], lb=self.l_bufs[p], ob=self.o_bufs[p], al=act_l_np, ao=act_o_np):
                                return pool.step_and_encode_dual_into(al, ao, lb.rust_dict, ob.rust_dict)
                            sres = _call_with_auto_resize(_sd, self.l_bufs[p], self.o_bufs[p])
                        else:
                            def _ss(pool=self.pools[p], lb=self.l_bufs[p], al=act_l_np):
                                return pool.step_and_encode_into(al, lb.rust_dict)
                            sres = _call_with_auto_resize(_ss, self.l_bufs[p], None)
                        nxt_n_l, nxt_m_l, nxt_pk_l, nxt_n_o, nxt_m_o, nxt_pk_o, smeta = sres
                        self.states[p] = (nxt_n_l, nxt_m_l, nxt_pk_l, nxt_n_o, nxt_m_o, nxt_pk_o, smeta["next"])

                # Reset stratum `r` cleanly at end of round `r` (so final ages are exact `{0, h, ..., (R-1)*h}`!)
                stratum_slots = [i for i in range(self.envs_per_pool) if (i % r_cnt) == r]
                if stratum_slots:
                    for p in range(self.num_pools):
                        self.pools[p].reset_slots(stratum_slots)
                    self._prime_initial()
        finally:
            del tmp_l_stage
            for p in range(self.num_pools):
                self.pools[p].reset_stats()
            self._prime_initial()
        return time.perf_counter() - t0

    @torch.no_grad()
    def _launch_pool_gpu(
        self,
        p: int,
        rollout_buf: GpuRolloutBuffer,
        learner_net: FastArkNovaPPONet,
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | dict[int, FastArkNovaPPONet] | None,
        use_bf16: bool,
        *,
        spon2_force_prob: float = 0.0,
        spon2_rng: np.random.Generator | None = None,
        track_spon2: bool = False,
        rollout_graph_runner: CudaGraphRolloutRunner | None = None,
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | dict[int, CudaGraphRolloutRunner | None] | None = None,
        w2_1w_prob: float = 0.0,
        upg_explore_prob: float = 0.0,
        build2_force_prob: float = 0.0,
        track_build2: bool = False,
        uow_acc: torch.Tensor | None = None,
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
                self.l_bufs[p],
                n=n_l,
                m=m_l,
                pack_len=pack_l,
                v20_global_np=meta.get("v20_global"),
                pub_history_np=meta.get("pub_history"),
            )
            pk_l_eff = int(gpu_l["packed_card_ids"].shape[1])
            if hasattr(learner_net, "set_step_context"):
                learner_net.set_step_context(meta["episode_id"][:n_l])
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
                    # Deterministic per-episode subset; copy via pinned staging for async H2D (fixes P1-E)!
                    w2_np = (((eps_np * np.uint64(2654435761)) % np.uint64(10000)) < np.uint64(thr)).astype(np.uint8)
                    self.w2_pin[p][:n_l].copy_(torch.from_numpy(w2_np))
                    w2_t = self.w2_pin[p][:n_l].to(self.device, non_blocking=is_cuda)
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
            if rollout_buf.upg_explore_pick is not None:
                if upg_explore_prob > 0.0:
                    u_on = torch.rand((n_l,), device=self.device) < float(upg_explore_prob)
                    u_pick = torch.where(
                        u_on,
                        torch.randint(1, 61, (n_l,), dtype=torch.uint8, device=self.device),
                        torch.zeros((n_l,), dtype=torch.uint8, device=self.device),
                    )
                    rollout_buf.upg_explore_pick[s0:s1].copy_(u_pick)
                    logp_l = apply_upg_explore_mask_to_logp(
                        logp_l,
                        gpu_l["option_words"][:, 0],
                        gpu_l["owner"],
                        gpu_l["counts"],
                        gpu_l["context"][:, 0],
                        u_pick,
                        word_upg_id=WORD_UPGRADE_ID,
                    )
                else:
                    rollout_buf.upg_explore_pick[s0:s1].zero_()
            act_l_gpu, picked_l_gpu, old_lp_gpu = learner_net.sample_actions(logp_l, gpu_l["owner"].long(), gpu_l["counts"])
            if uow_acc is not None and WORD_UOW_ID >= 0 and WORD_WORKER_ID >= 0 and WORD_UPGRADE_ID >= 0:
                is_uow_r = gpu_l["context"][:, 0].long() == WORD_UOW_ID
                chosen_w0 = gpu_l["option_words"].index_select(0, picked_l_gpu)[:, 0].long()
                uow_acc[0].add_((is_uow_r & (chosen_w0 == WORD_WORKER_ID)).to(torch.int64).sum())
                uow_acc[1].add_((is_uow_r & (chosen_w0 == WORD_UPGRADE_ID)).to(torch.int64).sum())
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
            if build2_force_prob > 0.0 or track_build2:
                bf_triples, bfree_cands = _plan_build2_upgrade_overrides(
                    self.l_bufs[p].counts[:n_l].numpy(),
                    self.l_bufs[p].option_words[:m_l, :2].numpy(),
                    np.asarray(meta["episode_id"], dtype=np.uint64),
                    np.asarray(meta["actor"], dtype=np.uint8),
                    build2_force_prob,
                )
                if bf_triples:
                    k_bf = len(bf_triples)
                    b2_np = self.b2_pin[p].numpy()[:k_bf]
                    for i_bf, (r_bf, loc_bf, g_bf) in enumerate(bf_triples):
                        b2_np[i_bf, 0] = r_bf
                        b2_np[i_bf, 1] = loc_bf
                        b2_np[i_bf, 2] = g_bf
                    ov_t = self.b2_pin[p][:k_bf].to(self.device, non_blocking=is_cuda)
                    br_t = ov_t[:, 0]
                    bloc_t = ov_t[:, 1].to(act_l_gpu.dtype)
                    bg_t = ov_t[:, 2]
                    # Strictly 2-CP Worker-safe & w2_1w-safe purely on GPU (ZERO .tolist() sync!)
                    do_ov = (
                        gpu_l["option_words"].index_select(0, picked_l_gpu.index_select(0, br_t))[:, 0].long()
                        == WORD_UPGRADE_ID
                    )
                    act_l_gpu.index_put_((br_t,), torch.where(do_ov, bloc_t, act_l_gpu.index_select(0, br_t)))
                    old_lp_gpu.index_put_((br_t,), torch.where(do_ov, logp_l.index_select(0, bg_t), old_lp_gpu.index_select(0, br_t)))
                    res["build2_forced_cands"] = [(s0 + r_bf, r_bf, loc_bf) for r_bf, loc_bf, _g_bf in bf_triples]
                if bfree_cands:
                    res["build2_free_cands"] = bfree_cands
            rollout_buf.old_logp[s0:s1].copy_(old_lp_gpu)
            # Async non-blocking D2H into pre-allocated pinned host slots (overlaps with nxt_gpu!)
            self.d2h_act_l[p][:n_l].copy_(act_l_gpu, non_blocking=is_cuda)
            self.d2h_val_l[p][:, :n_l].copy_(torch.stack((v_win.float(), v_mgn.float()), dim=0), non_blocking=is_cuda)
            res["s0"] = s0
            res["s1"] = s1

        if n_o > 0:
            self._run_opp_forward(p, n_o, m_o, pack_o, meta, opp_net, opp_graph_runners, use_bf16)

        if self.d2h_events[p] is not None:
            self.d2h_events[p].record()
        return res

    @torch.no_grad()
    def collect_rollout(
        self,
        rollout_buf: GpuRolloutBuffer,
        learner_net: FastArkNovaPPONet,
        opp_net: FastArkNovaPPONet | list[FastArkNovaPPONet | None] | dict[int, FastArkNovaPPONet] | None,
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
        opp_graph_runners: list[CudaGraphRolloutRunner | None] | dict[int, CudaGraphRolloutRunner | None] | None = None,
        w2_1w_prob: float = 0.0,
        upg_explore_prob: float = 0.0,
        build2_force_prob: float = 0.0,
        track_build2: bool = False,
        collect_history: bool = False,
    ) -> dict[str, Any]:
        """Collect `horizon` ticks across both pools (2x CPU/GPU overlapped) and compute exact `turn_gae`."""
        learner_net.eval()
        if isinstance(opp_net, dict):
            for on in opp_net.values():
                if on is not None:
                    on.eval()
        elif isinstance(opp_net, (list, tuple)):
            for on in opp_net:
                if on is not None:
                    on.eval()
        elif opp_net is not None:
            opp_net.eval()
        if collect_history and not self.collect_history:
            raise ValueError("collect_rollout(collect_history=True) requires PipelinedPpoCollector(collect_history=True)")
        if collect_history and not rollout_buf.collect_history:
            raise ValueError("collect_rollout(collect_history=True) requires GpuRolloutBuffer(collect_history=True)")
        rollout_buf.reset()
        t0 = time.perf_counter()
        uow_acc = torch.zeros(2, dtype=torch.int64, device=self.device)

        last_learner_idx = np.full(self.total_envs, -1, dtype=np.int32)
        last_learner_ep = np.zeros(self.total_envs, dtype=np.uint64)
        n_delayed_patched = 0
        n_delayed_ignored = 0
        spon2_forced_steps: list[int] = []
        spon2_free_picks = 0
        spon2_free_total = 0
        build2_forced_steps: list[int] = []
        build2_free_picks = 0
        build2_free_total = 0

        def _commit_and_step(inflight: dict[str, Any]) -> None:
            nonlocal n_delayed_patched, n_delayed_ignored, spon2_free_picks, spon2_free_total, build2_free_picks, build2_free_total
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
                bf_cands = inflight.get("build2_forced_cands")
                if bf_cands:
                    for step_i, r_idx, loc_b2 in bf_cands:
                        if int(act_l_np[r_idx]) == loc_b2:
                            build2_forced_steps.append(step_i)
                bfree_c = inflight.get("build2_free_cands")
                if bfree_c:
                    ow_cpu = self.l_bufs[p].option_words
                    for r_idx, loc_b2, s_off, is_pure in bfree_c:
                        chosen_loc = int(act_l_np[r_idx])
                        if is_pure or int(ow_cpu[s_off + chosen_loc, 0]) == WORD_UPGRADE_ID:
                            build2_free_total += 1
                            if chosen_loc == loc_b2:
                                build2_free_picks += 1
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
                    is_rgsc_restart_np=(
                        np.asarray(meta["is_rgsc_restart"], dtype=np.uint8)
                        if "is_rgsc_restart" in meta
                        else None
                    ),
                )
            else:
                act_l_np = np.empty((0,), dtype=np.int32)
                l_slots = np.empty((0,), dtype=np.int32)

            if self._has_rgsc and self.rgsc_restart_prob > 0.0 and n_l > 0:
                self.pools[p].record_v_world(np.ascontiguousarray(vw_np, dtype=np.float32))

            act_o_np = self.d2h_act_o[p][:n_o].numpy() if n_o > 0 else np.empty((0,), dtype=np.int32)

            # Step pool `p` and encode S_{t+1} directly into `l_bufs[p]` (overlapped with GPU running `1 - p`!)
            use_dual = (self._pool_fracs[p] > 0.0) or (n_o > 0) or self.pools[p].has_vs_opponent_slots()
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
                if (
                    collect_history
                    and rollout_buf.step_pub_history_cpu is not None
                    and "step_pub_history" in step_meta
                ):
                    assert (
                        rollout_buf.step_turn_action_cpu is not None
                        and rollout_buf.opp_turn_after_cpu is not None
                    )
                    sph = np.asarray(step_meta["step_pub_history"], dtype=np.float32)[:n_l]
                    sta = np.asarray(step_meta["step_turn_action"], dtype=np.int8)[:n_l]
                    sfot = np.asarray(step_meta["step_forced_opp_turn"], dtype=np.int8)[:n_l]
                    rollout_buf.step_pub_history_cpu[s0:s1] = sph
                    rollout_buf.step_turn_action_cpu[s0:s1] = sta
                    rollout_buf.opp_turn_after_cpu[s0:s1] = sfot

                # Vectorized open-step pointer update (only needed when pool has VsOpponent slots!)
                if use_dual:
                    g_slots = l_slots + slot_off
                    ended = (d_arr[:n_l] != 0) | (tr_arr[:n_l] != 0)
                    last_learner_idx[g_slots] = np.where(ended, -1, np.arange(s0, s1, dtype=np.int32))
                    last_learner_ep[g_slots] = rollout_buf.episode_id_cpu[s0:s1]

            # Fix P1-B: patch `opp_break_events` BEFORE `apply_delayed_terminals` clears `last_learner_idx[slot] = -1`!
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
            # Patch `opp_turn_events` BEFORE `apply_delayed_terminals` clears `last_learner_idx[slot] = -1`!
            ot_list = step_meta.get("opp_turn_events")
            if collect_history and ot_list and rollout_buf.opp_turn_after_cpu is not None:
                _apply_opp_turn_events(
                    ot_list,
                    last_learner_idx,
                    last_learner_ep,
                    actor_cpu=rollout_buf.actor_cpu,
                    opp_turn_after=rollout_buf.opp_turn_after_cpu,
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
                    final_aux_by_idx=rollout_buf.final_aux_by_idx if (collect_aux or collect_inc_aux or win_speed_coef > 0.0) else None,
                    slot_offset=slot_off,
                )
                n_delayed_patched += pt
                n_delayed_ignored += ig

        # Ensure eval() during rollout (required by CudaGraphRolloutRunner & disables dropout cleanly)
        learner_net.eval()
        _sp_kw = dict(
            spon2_force_prob=spon2_force_prob,
            spon2_rng=spon2_rng,
            track_spon2=track_spon2,
            rollout_graph_runner=rollout_graph_runner,
            opp_graph_runners=opp_graph_runners,
            w2_1w_prob=w2_1w_prob,
            upg_explore_prob=upg_explore_prob,
            build2_force_prob=build2_force_prob,
            track_build2=track_build2,
            uow_acc=uow_acc,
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

        # Bootstrap V(S_T) across ALL `num_pools * envs_per_pool` slots (100% zero-sum exact!)
        boot_v_win = np.zeros(self.total_envs, dtype=np.float32)
        boot_v_mgn = np.zeros(self.total_envs, dtype=np.float32)
        boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
        boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
        boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
        boot_ep = np.zeros(self.total_envs, dtype=np.uint64)
        do_aux_boot = collect_aux and float(aux_boot_weight) > 0.0 and learner_net.use_aux_heads
        has_aux_sc = bool(getattr(learner_net, "aux_scalars", None) is not None)
        has_aux_bin = bool(getattr(learner_net, "aux_binary", None) is not None)
        do_aux_boot = do_aux_boot and (has_aux_sc or has_aux_bin)
        do_inc_boot = collect_inc_aux and float(inc_aux_boot_weight) > 0.0 and learner_net.use_inc_aux
        need_boot_turn = do_aux_boot or do_inc_boot
        boot_turn = np.zeros(self.total_envs, dtype=np.int16) if need_boot_turn else None
        boot_aux_sc = np.zeros((self.total_envs, 5), dtype=np.float32) if (do_aux_boot and has_aux_sc) else None
        boot_aux_bin = np.zeros((self.total_envs, 16), dtype=np.float32) if (do_aux_boot and has_aux_bin) else None
        boot_inc_aux = np.zeros((self.total_envs, INC_AUX_DIM), dtype=np.float32) if do_inc_boot else None
        boot_cur_stats = np.zeros((self.total_envs, 6), dtype=np.int16) if do_inc_boot else None
        boot_in_break_p2 = np.zeros(self.total_envs, dtype=np.uint8) if do_inc_boot else None
        is_cuda = self.device.type == "cuda"

        for p in range(self.num_pools):
            off = p * self.envs_per_pool
            n_l, _m_l, pack_l, n_o, _m_o, _pack_o, meta = self.states[p]
            if n_o == 0 and n_l == self.envs_per_pool:
                b_n, b_meta = n_l, meta
                gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                    self.l_bufs[p],
                    n=n_l,
                    m=0,
                    pack_len=pack_l,
                    include_priv=self.privileged,
                    include_options=False,
                    v20_global_np=b_meta.get("v20_global"),
                    pub_history_np=b_meta.get("pub_history"),
                )
            else:
                b_n, b_pk, b_meta = self.pools[p].encode_all_for_bootstrap_into(self.boot_buf.rust_dict)
                gb, pk_b = self.boot_gpu_stage.stage_from_pinned(
                    self.boot_buf,
                    n=b_n,
                    m=0,
                    pack_len=b_pk,
                    include_priv=self.privileged,
                    include_options=False,
                    v20_global_np=b_meta.get("v20_global"),
                    pub_history_np=b_meta.get("pub_history"),
                )
            if hasattr(learner_net, "set_bootstrap_context") and "episode_id" in b_meta:
                learner_net.set_bootstrap_context(b_meta["episode_id"][:b_n])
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
            if do_aux_boot:
                if asc is not None and boot_aux_sc is not None:
                    boot_aux_sc[off : off + b_n] = asc.float().cpu().numpy()
                if abin is not None and boot_aux_bin is not None:
                    boot_aux_bin[off : off + b_n] = abin.float().cpu().numpy()
            if do_inc_boot and ainc is not None:
                assert boot_inc_aux is not None and boot_cur_stats is not None and boot_in_break_p2 is not None
                boot_inc_aux[off : off + b_n] = ainc.float().cpu().numpy()
                boot_cur_stats[off : off + b_n] = np.asarray(b_meta["boot_cur_stats"], dtype=np.int16)
                boot_in_break_p2[off : off + b_n] = np.asarray(b_meta["boot_in_break_phase2"], dtype=np.uint8)

        n_tot = rollout_buf.cur_steps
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
        all_forced_steps = spon2_forced_steps + build2_forced_steps
        if all_forced_steps:
            gae_res.adv[all_forced_steps] = 0.0
        pub_hist_arg: np.ndarray | None = None
        opp_next_turn_arg: np.ndarray | None = None
        if (
            collect_history
            and rollout_buf.step_pub_history_cpu is not None
            and rollout_buf.step_turn_action_cpu is not None
            and rollout_buf.opp_turn_after_cpu is not None
            and rollout_buf.opp_next_turn_action_cpu is not None
        ):
            pub_hist_arg = rollout_buf.step_pub_history_cpu[:n_tot]
            opp_nt = np.asarray(
                arknova_rs.compute_opp_next_turn_targets(
                    rollout_buf.slot_id_cpu[:n_tot],
                    rollout_buf.episode_id_cpu[:n_tot],
                    rollout_buf.actor_cpu[:n_tot],
                    rollout_buf.done_cpu[:n_tot],
                    rollout_buf.truncated_cpu[:n_tot],
                    rollout_buf.step_turn_action_cpu[:n_tot],
                    rollout_buf.opp_turn_after_cpu[:n_tot],
                ),
                dtype=np.int8,
            )
            rollout_buf.opp_next_turn_action_cpu[:n_tot] = opp_nt
            opp_next_turn_arg = opp_nt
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
            pub_history=pub_hist_arg,
            opp_next_turn_action=opp_next_turn_arg,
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
            val_sat_frac = float((np.abs(vw_v) >= 0.80).mean())
        else:
            ev_win = 0.0
            ev_mgn = 0.0
            val_sat_frac = 0.0
        t_gae_done = time.perf_counter()
        uow_counts = uow_acc.cpu().tolist()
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
            "val_sat_frac": val_sat_frac,
            "aux_cov": float((gae_res.aux_valid > 0.0).mean()) if gae_res.aux_valid is not None else 0.0,
            "uow_worker": int(uow_counts[0]),
            "uow_upgrade": int(uow_counts[1]),
            "spon2_forced_steps": spon2_forced_steps,
            "spon2_free_picks": spon2_free_picks,
            "spon2_free_total": spon2_free_total,
            "build2_forced_steps": build2_forced_steps,
            "build2_free_picks": build2_free_picks,
            "build2_free_total": build2_free_total,
            "all_forced_steps": all_forced_steps,
        }

    def drain_audits(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in range(self.num_pools):
            out.extend(self.pools[p].drain_completed_audits())
        return out

    def set_rgsc_restart_prob(self, prob: float) -> None:
        self.rgsc_restart_prob = float(prob)
        if self._has_rgsc:
            for pool in self.pools:
                pool.set_rgsc_restart_prob(self.rgsc_restart_prob)

    def set_search_rgsc_prob(self, prob: float) -> None:
        self.search_rgsc_prob = assert_valid_search_rgsc_prob(float(prob))
        for pool in self.pools:
            if hasattr(pool, "set_search_rgsc_prob"):
                pool.set_search_rgsc_prob(self.search_rgsc_prob)
            elif self.search_rgsc_prob > 0.0:
                raise RuntimeError("PpoVecEnv does not expose set_search_rgsc_prob() in this .so build!")

    def inject_search_rgsc_pool(
        self,
        seed_pool: SearchRgscSeedPool,
        *,
        prob: float | None = None,
        max_seeds: int | None = None,
        base_seed: int | None = None,
    ) -> int:
        eff_prob = self.search_rgsc_prob if prob is None else assert_valid_search_rgsc_prob(float(prob))
        self.search_rgsc_prob = eff_prob
        cap_pp = max(1, int(self._search_rgsc_buf_per_pool))
        per_pool_max = (
            min(cap_pp, max(1, int(max_seeds) // max(1, self.num_pools)))
            if max_seeds is not None
            else min(len(seed_pool), cap_pp)
        )
        pushed = 0
        for p_idx, pool in enumerate(self.pools):
            shuf = (
                ((int(base_seed) + p_idx * 1009) & 0x7FFF_FFFF_FFFF_FFFF)
                if base_seed is not None
                else None
            )
            pushed += int(
                seed_pool.inject_into_ppo_env(
                    pool,
                    prob=eff_prob,
                    max_seeds=per_pool_max,
                    shuffle_seed=shuf,
                )
            )
        return pushed

    def refill_search_rgsc_if_low(
        self,
        seed_pool: SearchRgscSeedPool | None,
        *,
        prob: float | None = None,
        watermark: int | None = None,
        base_seed: int = 0,
    ) -> tuple[int, int]:
        """Per-pool low-watermark auto-refill preventing TTL=1 Search-RGSC buffer starvation.

        Strictly gated on `eff_prob > 0.0` and non-empty `seed_pool` (`0.00e+00` zero-touch no-op
        whenever `search_rgsc_prob == 0.0` or `seed_pool is None`).
        """
        eff_prob = self.search_rgsc_prob if prob is None else assert_valid_search_rgsc_prob(float(prob))
        if seed_pool is None or eff_prob <= 0.0 or len(seed_pool) == 0 or not self._has_rgsc:
            return 0, 0
        pool_n = len(seed_pool)
        cap_pp = max(1, int(self._search_rgsc_buf_per_pool))
        if watermark is None:
            eff_wm = _default_search_rgsc_watermark(pool_n, cap_pp)
        else:
            eff_wm = max(1, min(int(watermark), pool_n, cap_pp))
        per_pool_max = min(pool_n, cap_pp)
        refills_now = 0
        pushed_now = 0
        for p_idx, pool in enumerate(self.pools):
            st = pool.rgsc_stats()
            cur_len = int(st.get("search_rgsc_buf_len", 0))
            if cur_len < eff_wm:
                refill_idx = self._search_rgsc_pool_refills[p_idx] + 1
                refill_seed = (int(base_seed) + p_idx * 1009 + refill_idx * 10007) & 0x7FFF_FFFF_FFFF_FFFF
                n_p = int(
                    seed_pool.inject_into_ppo_env(
                        pool,
                        prob=eff_prob,
                        max_seeds=per_pool_max,
                        shuffle_seed=refill_seed,
                    )
                )
                if n_p <= 0:
                    raise RuntimeError(
                        f"Search-RGSC auto-refill pushed 0 seeds into pool {p_idx} "
                        f"(cur_len={cur_len}, watermark={eff_wm}, pool_n={pool_n})!"
                    )
                self._search_rgsc_pool_refills[p_idx] = refill_idx
                self.search_rgsc_refills += 1
                self.search_rgsc_refill_pushed += n_p
                refills_now += 1
                pushed_now += n_p
        return refills_now, pushed_now

    def rgsc_stats(self) -> dict[str, Any]:
        if not self._has_rgsc:
            return {
                "enabled": False,
                "restart_prob": 0.0,
                "prb_len": 0,
                "pushed": 0,
                "popped": 0,
                "det_skipped_rng": 0,
                "restarts": 0,
                "turn0_resets": 0,
                "mean_restart_turn": 0.0,
                "mean_prb_priority": 0.0,
                "turn0_t10_games": 0,
                "turn0_t10_appeal_mean": 0.0,
                "turn0_t10_cons_mean": 0.0,
                "search_rgsc_prob": float(self.search_rgsc_prob),
                "search_rgsc_buf_len": 0,
                "search_rgsc_pushed": 0,
                "search_rgsc_restarts": 0,
                "search_rgsc_refills": int(self.search_rgsc_refills),
            }
        prb_len = pushed = popped = det_skipped = restarts = turn0_resets = t10_games = 0
        srgsc_buf_len = srgsc_pushed = srgsc_restarts = 0
        rst_turn_num = 0.0
        prio_num = 0.0
        t10_ap_num = 0.0
        t10_co_num = 0.0
        for pool in self.pools:
            st = pool.rgsc_stats()
            pl = int(st.get("prb_len", 0))
            rs = int(st.get("restarts", 0))
            tg = int(st.get("turn0_t10_games", 0))
            prb_len += pl
            pushed += int(st.get("pushed", 0))
            popped += int(st.get("popped", 0))
            det_skipped += int(st.get("det_skipped_rng", 0))
            restarts += rs
            turn0_resets += int(st.get("turn0_resets", 0))
            rst_turn_num += float(st.get("mean_restart_turn", 0.0)) * float(rs)
            prio_num += float(st.get("mean_prb_priority", 0.0)) * float(pl)
            t10_games += tg
            t10_ap_num += float(st.get("turn0_t10_appeal_mean", 0.0)) * float(tg)
            t10_co_num += float(st.get("turn0_t10_cons_mean", 0.0)) * float(tg)
            srgsc_buf_len += int(st.get("search_rgsc_buf_len", 0))
            srgsc_pushed += int(st.get("search_rgsc_pushed", 0))
            srgsc_restarts += int(st.get("search_rgsc_restarts", 0))
        return {
            "enabled": bool(self.rgsc_restart_prob > 0.0 or self.search_rgsc_prob > 0.0),
            "restart_prob": float(self.rgsc_restart_prob),
            "prb_len": prb_len,
            "pushed": pushed,
            "popped": popped,
            "det_skipped_rng": det_skipped,
            "restarts": restarts,
            "turn0_resets": turn0_resets,
            "mean_restart_turn": (rst_turn_num / float(restarts)) if restarts > 0 else 0.0,
            "mean_prb_priority": (prio_num / float(prb_len)) if prb_len > 0 else 0.0,
            "turn0_t10_games": t10_games,
            "turn0_t10_appeal_mean": (t10_ap_num / float(t10_games)) if t10_games > 0 else 0.0,
            "turn0_t10_cons_mean": (t10_co_num / float(t10_games)) if t10_games > 0 else 0.0,
            "search_rgsc_prob": float(self.search_rgsc_prob),
            "search_rgsc_buf_len": srgsc_buf_len,
            "search_rgsc_pushed": srgsc_pushed,
            "search_rgsc_restarts": srgsc_restarts,
            "search_rgsc_refills": int(self.search_rgsc_refills),
        }


_VAL_PREFIXES = ("value_trunk", "val_head", "mgn_head", "priv_", "obs_", "aux_", "vp_skip")
_OBS_PREFIXES = ("obs_value_trunk", "obs_val_v20_side", "obs_val_head", "obs_mgn_head", "aux_inc_obs")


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


_NO_DECAY_PARAM_TOKENS = ("map_pool_pos_bias", "slot_pos", "map_cell_pos")


def _is_no_decay_param(name: str, p: torch.Tensor) -> bool:
    return (p.ndim < 2) or any(tok in name for tok in _NO_DECAY_PARAM_TOKENS)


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
    split_pol_val: bool = False,
    v20_lr_mult: float = 1.0,
) -> tuple[torch.optim.Optimizer, bool]:
    """Build AdamW optimizer with explicit `decay` / `no_decay` splitting (`ndim < 2` + positional priors)."""
    for pname, p in model.named_parameters():
        if pname.startswith(_OBS_PREFIXES):
            p.requires_grad_(bool(train_obs_value))
        elif pname.startswith("aux_inc_pol"):
            p.requires_grad_(bool(train_inc_aux_pol))

    wd = float(weight_decay)
    v20_m = float(v20_lr_mult)
    split_v20 = abs(v20_m - 1.0) >= 1e-9
    opt_params: list[dict[str, Any]] = []
    if abs(float(val_lr_mult) - 1.0) >= 1e-9 or bool(split_pol_val) or split_v20:
        pol_d, pol_nd, val_d, val_nd = [], [], [], []
        v20p_d, v20p_nd, v20v_d, v20v_nd = [], [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_val = n.startswith(_VAL_PREFIXES)
            is_nd = _is_no_decay_param(n, p)
            if split_v20 and n.startswith(("pol_v20_side.", "value_trunk_v20_side.")):
                if is_val:
                    (v20v_nd if is_nd else v20v_d).append(p)
                else:
                    (v20p_nd if is_nd else v20p_d).append(p)
            elif is_val:
                (val_nd if is_nd else val_d).append(p)
            else:
                (pol_nd if is_nd else pol_d).append(p)
        if pol_d:
            opt_params.append({"params": pol_d, "lr": lr, "lr_mult": 1.0, "role": "pol", "weight_decay": wd})
        if pol_nd:
            opt_params.append({"params": pol_nd, "lr": lr, "lr_mult": 1.0, "role": "pol", "weight_decay": 0.0})
        if val_d:
            opt_params.append({"params": val_d, "lr": lr * float(val_lr_mult), "lr_mult": float(val_lr_mult), "role": "val", "weight_decay": wd})
        if val_nd:
            opt_params.append({"params": val_nd, "lr": lr * float(val_lr_mult), "lr_mult": float(val_lr_mult), "role": "val", "weight_decay": 0.0})
        if v20p_d:
            opt_params.append({"params": v20p_d, "lr": lr * v20_m, "lr_mult": v20_m, "role": "v20_pol", "weight_decay": wd})
        if v20p_nd:
            opt_params.append({"params": v20p_nd, "lr": lr * v20_m, "lr_mult": v20_m, "role": "v20_pol", "weight_decay": 0.0})
        if v20v_d:
            opt_params.append({"params": v20v_d, "lr": lr * float(val_lr_mult) * v20_m, "lr_mult": float(val_lr_mult) * v20_m, "role": "v20_val", "weight_decay": wd})
        if v20v_nd:
            opt_params.append({"params": v20v_nd, "lr": lr * float(val_lr_mult) * v20_m, "lr_mult": float(val_lr_mult) * v20_m, "role": "v20_val", "weight_decay": 0.0})
    else:
        dec_p, nodec_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (nodec_p if _is_no_decay_param(n, p) else dec_p).append(p)
        if dec_p:
            opt_params.append({"params": dec_p, "lr": lr, "lr_mult": 1.0, "weight_decay": wd})
        if nodec_p:
            opt_params.append({"params": nodec_p, "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0})

    is_rocm = bool(getattr(torch.version, "hip", None))
    use_fused_adam = bool(fused_adam) and (device.type == "cuda") and (not is_rocm)
    if fused_adam and is_rocm:
        print("[WARN] Ignoring --fused-adam on ROCm/HIP (banned per #11 §3.3).", flush=True)
    adam_kwargs: dict[str, Any] = {"lr": lr, "eps": 1e-5, "weight_decay": wd}
    if use_fused_adam:
        adam_kwargs["fused"] = True
    return torch.optim.AdamW(opt_params, **adam_kwargs), use_fused_adam


def _per_group_inc_aux_loss(
    pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group normalized SmoothL1 across the 3 semantic `inc_aux` blocks:
    cols `0:2` (next break, `2/12`), `2:5` (rem breaks, `3/12`), `5:12` (end deltas, `7/12`).
    Eliminates the 6x pre-warmup gradient spike on cols `0:2` when cols `2:12` are zero-weighted (P2-B).
    """
    err = F.smooth_l1_loss(pred, target, reduction="none")
    loss_tot = pred.new_zeros((), dtype=torch.float32)
    l_next = pred.new_zeros((), dtype=torch.float32)
    l_rem = pred.new_zeros((), dtype=torch.float32)
    for c0, c1 in ((0, 2), (2, 5), (5, 12)):
        w_g = weight[:, c0:c1]
        w_sum = w_g.sum()
        has_g = (w_sum > 0.5).float()
        g_mean = (err[:, c0:c1] * w_g).sum() / w_sum.clamp_min(1.0)
        loss_tot = loss_tot + has_g * (float(c1 - c0) / 12.0) * g_mean
        if c0 == 0:
            l_next = has_g * g_mean
        else:
            l_rem = l_rem + has_g * (float(c1 - c0) / 10.0) * g_mean
    return loss_tot, l_next, l_rem


@torch.no_grad()
def _collect_model_health_stats(model: FastArkNovaPPONet) -> dict[str, float]:
    """Lightweight O(params) structural health metrics (hex_gamma, ce_gamma, film_w_rms, map_norm_rms)."""
    hex_g: list[torch.Tensor] = []
    ce_g: list[torch.Tensor] = []
    film_g: list[torch.Tensor] = []
    map_n: list[torch.Tensor] = []
    opt_film_s_rms = 0.0
    opt_film_o_rms = 0.0
    opt_film_s_max = 0.0
    opt_film_o_max = 0.0
    v20_pol_w: list[torch.Tensor] = []
    v20_val_w: list[torch.Tensor] = []
    v20_pol_proj_w: list[torch.Tensor] = []
    v20_val_proj_w: list[torch.Tensor] = []
    v20_pol_norm_w: list[torch.Tensor] = []
    v20_val_norm_w: list[torch.Tensor] = []
    v20_pol_max = 0.0
    v20_val_max = 0.0
    v20_cc_rms = 0.0
    v20_mc_rms = 0.0
    v20_od_rms = 0.0
    has_opt_film = bool(getattr(model, "use_option_film", False))
    has_v20 = bool(getattr(model, "enc_v20", False)) or bool(getattr(model, "use_v20_public_history", False))
    for name, p in model.named_parameters():
        if name.startswith("hex_gnn.") and name.endswith(".gamma"):
            hex_g.append(p.detach().float().pow(2).mean())
        elif name.startswith("cross_entity.") and (".ls1" in name or ".ls2" in name or "cell_ls" in name):
            ce_g.append(p.detach().float().pow(2).mean())
        elif name == "hex_film_mlp.2.weight" or ("hex_state_film" in name and name.endswith(".weight")):
            film_g.append(p.detach().float().pow(2).mean())
        elif name == "map_out_norm.weight":
            map_n.append(p.detach().float().pow(2).mean())
        elif has_opt_film and name == "pol_state_gate.weight":
            pf = p.detach().float()
            opt_film_s_rms = float(pf.pow(2).mean().sqrt().item())
            opt_film_s_max = float(pf.abs().max().item())
        elif has_opt_film and name == "pol_opt_gate.weight":
            pf = p.detach().float()
            opt_film_o_rms = float(pf.pow(2).mean().sqrt().item())
            opt_film_o_max = float(pf.abs().max().item())
        elif has_v20 and name.startswith("pol_v20_side.") and name.endswith(".weight"):
            pf = p.detach().float()
            # RT-80: separate 1D _RMSNorm.weight (unit-init 1.0, which blinded the old RMS at ~0.577)
            # from 2D linear projections, and track the zero-init output projection (`pol_v20_side.3.weight`)
            # directly in `v20_pol_side_rms` so Step-0 starts cleanly at 0.0.
            if p.ndim >= 2:
                v20_pol_proj_w.append(pf.pow(2).mean())
                if name.endswith(".3.weight") or (
                    getattr(model, "pol_v20_side", None) is not None
                    and p is model.pol_v20_side[-1].weight
                ):
                    v20_pol_w.append(pf.pow(2).mean())
                    v20_pol_max = max(v20_pol_max, float(pf.abs().max().item()))
            else:
                v20_pol_norm_w.append(pf.pow(2).mean())
        elif has_v20 and name.startswith("value_trunk_v20_side.") and name.endswith(".weight"):
            pf = p.detach().float()
            if p.ndim >= 2:
                v20_val_proj_w.append(pf.pow(2).mean())
                if name.endswith(".3.weight") or (
                    getattr(model, "value_trunk_v20_side", None) is not None
                    and p is model.value_trunk_v20_side[-1].weight
                ):
                    v20_val_w.append(pf.pow(2).mean())
                    v20_val_max = max(v20_val_max, float(pf.abs().max().item()))
            else:
                v20_val_norm_w.append(pf.pow(2).mean())
        elif has_v20 and name == "card_context.weight" and p.shape[1] > 9:
            v20_cc_rms = float(p.detach().float()[:, 9:].pow(2).mean().sqrt().item())
        elif has_v20 and name == "map_cell.weight" and p.shape[1] >= 21:
            v20_mc_rms = float(p.detach().float()[:, 13:21].pow(2).mean().sqrt().item())
        elif has_v20 and name == "opt_dense.weight" and getattr(model, "_opt_num_dim", 15) > 15:
            v20_od_rms = float(p.detach().float()[:, 15 : int(model._opt_num_dim)].pow(2).mean().sqrt().item())
    out: dict[str, float] = {}
    out["hex_gamma_rms"] = float(torch.stack(hex_g).mean().sqrt().item()) if hex_g else 0.0
    out["ce_gamma_rms"] = float(torch.stack(ce_g).mean().sqrt().item()) if ce_g else 0.0
    out["film_w_rms"] = float(torch.stack(film_g).mean().sqrt().item()) if film_g else 0.0
    out["map_norm_rms"] = float(torch.stack(map_n).mean().sqrt().item()) if map_n else 0.0
    out["opt_film_s_rms"] = opt_film_s_rms
    out["opt_film_o_rms"] = opt_film_o_rms
    out["opt_film_s_max"] = opt_film_s_max
    out["opt_film_o_max"] = opt_film_o_max
    out["v20_pol_side_rms"] = float(torch.stack(v20_pol_w).mean().sqrt().item()) if v20_pol_w else 0.0
    out["v20_pol_side_max"] = v20_pol_max
    out["v20_pol_proj_rms"] = float(torch.stack(v20_pol_proj_w).mean().sqrt().item()) if v20_pol_proj_w else 0.0
    out["v20_pol_norm_rms"] = float(torch.stack(v20_pol_norm_w).mean().sqrt().item()) if v20_pol_norm_w else 0.0
    out["v20_val_side_rms"] = float(torch.stack(v20_val_w).mean().sqrt().item()) if v20_val_w else 0.0
    out["v20_val_side_max"] = v20_val_max
    out["v20_val_proj_rms"] = float(torch.stack(v20_val_proj_w).mean().sqrt().item()) if v20_val_proj_w else 0.0
    out["v20_val_norm_rms"] = float(torch.stack(v20_val_norm_w).mean().sqrt().item()) if v20_val_norm_w else 0.0
    out["v20_cc_rms"] = v20_cc_rms
    out["v20_mc_rms"] = v20_mc_rms
    out["v20_od_rms"] = v20_od_rms
    return out


def compute_ragged_kl_div(
    logp_p: torch.Tensor,
    logp_q: torch.Tensor,
    owner: torch.Tensor,
    batch_size: int,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact NaN-proof mean KL divergence `E_s[ sum_{a in A(s)} p(a) * (log p(a) - log q(a)) ]` over ragged options.

    Safely zeros out entries where `p(a) <= 1e-12` (e.g. masked/banned `-1e30` or `-inf` teacher options)
    so `0 * (-inf)` can never produce `NaN`. Optional boolean/float `row_mask` restricts the mean to active rows.
    """
    lp_p = logp_p.float()
    lp_q = logp_q.float()
    p_p = lp_p.exp()
    safe_diff = torch.where(p_p > 1e-12, lp_p - lp_q, torch.zeros_like(lp_p))
    kl_opt = torch.where(p_p > 1e-12, p_p * safe_diff, torch.zeros_like(lp_p))
    kl_row = torch.zeros((int(batch_size),), dtype=torch.float32, device=lp_p.device)
    kl_row.index_add_(0, owner, kl_opt)
    if row_mask is not None:
        m = row_mask.to(dtype=torch.float32, device=kl_row.device)
        return (kl_row * m).sum() / m.sum().clamp_min(1.0)
    return kl_row.mean()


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
    upg_rkl_q_weighted: bool = False,
    branch_coef: float = 0.0,
    branch_delta_bu: float = 0.0,
    branch_delta_sp: float = 0.0,
    branch_deltas: tuple[float, float, float, float, float] | list[float] | None = None,
    branch_phi_log: float = 0.20,
    uow_floor_u: float = 0.0,
    uow_floor_phi_log: float = 0.25,
    decouple_uow_ent_override: bool | None = None,
    w2_1w_active: bool = False,
    upg_explore_active: bool = False,
    moe_balance_coef: float = 0.0,
    inc_aux_world_coef: float = 0.0,
    inc_aux_obs_coef: float = 0.0,
    inc_aux_pol_coef: float = 0.0,
    anchor_net: FastArkNovaPPONet | None = None,
    anchor_kl_coef: float = 0.0,
    anchor_kl_exclude_upgrade: bool = False,
    clutch_turn_weighting: bool = False,
    clutch_high_turn: int = 25,
    freeze_policy: bool = False,
    v20_slice_lr_mult: float = 1.0,
) -> dict[str, Any]:
    """Run `epochs` PPO/SPO updates directly from GPU VRAM rollout buffer (zero H2D!).

    Includes Arkos 2.0 v3 stability guards:
      - Always-on split gradient clipping (`gn_pol` vs `gn_val`, P1-C).
      - Single-epoch windowed `target_kl` soft stop (full-epoch break, zero shared-encoder drift).
      - Single-`.item()` Layer-1 finite skip + Layer-3 catastrophic KL abort (`> 4*target_kl`)
        restoring `theta_0` and zeroing AdamW `exp_avg` (preserving `exp_avg_sq`).
      - Per-group `iwt` normalization for `inc_aux` (P2-B) & decoupled `aux_binary` (`use_aux_scalars=False`).
      - Zeroed-mask kernel bypass + masked-row entropy/`logit_z` zeroing (P1-E).
    """
    model.train()
    n_tot = rollout_buf.cur_steps
    is_cuda = rollout_buf.device.type == "cuda"
    t0 = time.perf_counter()

    # Global advantage normalization over valid (non-truncated) transitions with zero-signal guard (#68)!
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

    # Accumulate diagnostics on GPU (`24` scalars: adds `val_sat_frac` at idx 23 for #267 Vsharp28k guard!)
    eff_pol_active = bool(has_pol_signal and (not freeze_policy))
    dev = rollout_buf.device
    stat_acc = torch.zeros(24, dtype=torch.float32, device=dev)
    turn_gpu: torch.Tensor | None = (
        torch.from_numpy(rollout_buf.turn_number_cpu[:n_tot]).to(dev, dtype=torch.int16)
        if bool(clutch_turn_weighting)
        else None
    )
    last_inputs_sample: torch.Tensor | None = None
    last_v20_sample: dict[str, torch.Tensor] | None = None
    moe_usage_acc = (
        torch.zeros(model.moe_experts, dtype=torch.float32, device=dev)
        if getattr(model, "use_policy_moe", False)
        else None
    )
    grad_steps = 0
    val_grad_steps = 0
    obs_grad_steps = 0
    nan_skips = 0
    kl_stopped = False
    kl_abort = False
    kl_max_win = 0.0

    # Always decouple policy+shared encoder vs V_world/aux vs strictly detached `obs_*` (fixes P1-C)!
    pol_enc_params: list[torch.Tensor] = []
    val_only_params: list[torch.Tensor] = []
    obs_only_params: list[torch.Tensor] = []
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
    use_split_clip = True

    # Pre-rollout snapshot for Layer-3 catastrophic KL rollback (`~115 MB` GPU for 29.6M Dense, `<0.2 ms`)
    theta_0: list[torch.Tensor] | None = None
    if target_kl > 0.0 and eff_pol_active and all_main_params:
        with torch.no_grad():
            theta_0 = [p.detach().clone() for p in all_main_params]

    n_mb = max(1, int(round(float(n_tot) / float(max(1, minibatch_size)))))
    kl_stride = max(1, int(kl_check_every))
    for ep in range(epochs):
        do_val = (value_epochs <= 0) or (ep < value_epochs)
        if (not eff_pol_active) and (not do_val):
            break
        perm = rng.permutation(n_tot)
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
                    decouple_uow_ent=decouple_uow_ent_override,
                    compute_obs_value=do_obs,
                    compute_value=do_val,
                )

            mb_logp = out["logp"]
            b_sz = int(batch["scalars"].shape[0])
            masked_1opt_row: torch.Tensor | None = None
            if w2_1w_active and "w2_1w_mask" in batch:
                w2_m = batch["w2_1w_mask"].bool()
                own_l = out["owner"].long()
                w0_l = batch["option_words"][:, 0].long()
                n_u_w2 = torch.zeros(b_sz, device=dev, dtype=torch.int32).index_add(0, own_l, (w0_l == WORD_UPGRADE_ID).to(torch.int32))
                n_w_w2 = torch.zeros(b_sz, device=dev, dtype=torch.int32).index_add(0, own_l, (w0_l == WORD_WORKER_ID).to(torch.int32))
                w2_act = w2_m & (n_u_w2 > 0) & (n_w_w2 > 0) & (batch["scalars"][:, 5] < 0.375)
                masked_1opt_row = w2_act
                mb_logp = apply_w2_1w_mask_to_logp(
                    mb_logp,
                    batch["option_words"][:, 0],
                    out["owner"],
                    batch["scalars"],
                    batch["w2_1w_mask"],
                    word_upg_id=WORD_UPGRADE_ID,
                    word_worker_id=WORD_WORKER_ID,
                )
            if upg_explore_active and "upg_explore_pick" in batch:
                pick_m = batch["upg_explore_pick"].long() > 0
                own_l = out["owner"].long()
                w0_l = batch["option_words"][:, 0].long()
                n_u_ex = torch.zeros(b_sz, device=dev, dtype=torch.int64).index_add(0, own_l, (w0_l == WORD_UPGRADE_ID).to(torch.int64))
                ex_act = pick_m & (batch["context"][:, 0].long() == WORD_UPGRADE_ID) & (n_u_ex >= 2) & (n_u_ex == batch["counts"].long())
                masked_1opt_row = ex_act if masked_1opt_row is None else (masked_1opt_row | ex_act)
                mb_logp = apply_upg_explore_mask_to_logp(
                    mb_logp,
                    batch["option_words"][:, 0],
                    out["owner"],
                    batch["counts"],
                    batch["context"][:, 0],
                    batch["upg_explore_pick"],
                    word_upg_id=WORD_UPGRADE_ID,
                )
            new_chosen_logp = mb_logp.index_select(0, targets["chosen_in_mb"])
            mb_adv = targets["adv"]
            mb_clutch_w: torch.Tensor | None = None
            if clutch_turn_weighting:
                mb_turn = (
                    turn_gpu.index_select(0, rollout_buf._ep_idx_gpu[b0:b1])
                    if turn_gpu is not None
                    else None
                )
                mb_clutch_w = compute_clutch_turn_weights(
                    batch["context"][:, 0],
                    mb_turn,
                    batch["scalars"],
                    max_seats=model.max_seats,
                    high_turn_thresh=clutch_high_turn,
                )
            pol_loss, mb_kl, mb_clip = compute_policy_surrogate(
                new_chosen_logp,
                targets["old_logp"],
                mb_adv,
                surrogate=surrogate,
                clip_eps=clip_eps,
                dual_clip=dual_clip,
                sample_weights=mb_clutch_w,
            )

            # Fix P1-E: zero entropy & logit_z gradients on forced 1-option masked rows!
            ent_vec = out["entropy"]
            if masked_1opt_row is not None:
                unmasked_f = (~masked_1opt_row).float()
                ent_vec = ent_vec * unmasked_f
            else:
                unmasked_f = None
            if upgrade_ent_mult > 1.0 and CTX_UPGRADE_IDS:
                ctx0 = batch["context"][:, 0].long()
                is_upg = ctx0 == CTX_UPGRADE_IDS[0]
                for uid in CTX_UPGRADE_IDS[1:]:
                    is_upg = is_upg | (ctx0 == uid)
                ent_w = torch.where(is_upg, float(upgrade_ent_mult), 1.0)
                ent_term = (ent_vec * ent_w).mean()
            else:
                ent_term = ent_vec.mean()

            mb_upg_rkl = None
            mb_branch_loss = None
            mb_uow_floor_loss = None
            mb_anchor_kl = None
            mb_moe_bal = out.get("moe_bal_loss")
            mb_inc_loss = None
            mb_inc_next = None
            mb_inc_rem = None
            ov_l = om_l = None

            def _add_pol_regs(loss_in: torch.Tensor) -> torch.Tensor:
                nonlocal mb_upg_rkl, mb_branch_loss, mb_uow_floor_loss, mb_anchor_kl, mb_moe_bal
                if bcat_rkl_coef > 0.0 and "build_cat_rkl" in out:
                    loss_in = loss_in + float(bcat_rkl_coef) * out["build_cat_rkl"].mean()
                if logit_z_coef > 0.0 and "logit_z_loss" in out:
                    lz_v = out["logit_z_loss"]
                    if unmasked_f is not None and lz_v.ndim == 1 and lz_v.shape[0] == b_sz:
                        lz_v = lz_v * unmasked_f
                    loss_in = loss_in + float(logit_z_coef) * lz_v.mean()
                if upg_rkl_coef > 0.0:
                    mb_upg_rkl = compute_upg_rkl_loss(
                        mb_logp,
                        batch["option_words"][:, 0],
                        out["owner"],
                        b_sz,
                        q_weighted=upg_rkl_q_weighted,
                    )
                    loss_in = loss_in + float(upg_rkl_coef) * mb_upg_rkl
                _br_active = (
                    any(float(x) > 0.0 for x in branch_deltas)
                    if branch_deltas is not None
                    else (branch_delta_bu > 0.0 or branch_delta_sp > 0.0)
                )
                if branch_coef > 0.0 and _br_active:
                    mb_branch_loss = compute_branch_floor_loss(
                        mb_logp,
                        batch["option_words"],
                        out["owner"],
                        batch["maps_bid"][:, 0],
                        b_sz,
                        delta_bu=branch_delta_bu,
                        delta_sp=branch_delta_sp,
                        deltas=branch_deltas,
                        coef=branch_coef,
                        phi_log_coef=branch_phi_log,
                    )
                    loss_in = loss_in + mb_branch_loss
                if uow_floor_u > 0.0:
                    mb_uow_floor_loss = compute_uow_floor_loss(
                        mb_logp,
                        batch["option_words"][:, 0],
                        out["owner"],
                        batch["context"][:, 0],
                        b_sz,
                        u_gain=uow_floor_u,
                        phi_log_coef=uow_floor_phi_log,
                    )
                    loss_in = loss_in + mb_uow_floor_loss
                if moe_balance_coef > 0.0 and "moe_bal_loss" in out:
                    mb_moe_bal = out["moe_bal_loss"]
                    loss_in = loss_in + float(moe_balance_coef) * mb_moe_bal
                if anchor_net is not None and anchor_kl_coef > 0.0:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        anc_in = slice_v20_batch_to_v18(batch) if (not getattr(anchor_net, "enc_v20", False) and "v20_global" in batch) else batch
                        anc_logp, _, _ = anchor_net.forward_act(anc_in, pack_len=mb_pk, need_value=False)
                    anc_row_mask = None
                    if anchor_kl_exclude_upgrade and CTX_UPGRADE_IDS:
                        ctx0_anc = batch["context"][:, 0].long()
                        is_upg_anc = ctx0_anc == CTX_UPGRADE_IDS[0]
                        for uid in CTX_UPGRADE_IDS[1:]:
                            is_upg_anc = is_upg_anc | (ctx0_anc == uid)
                        anc_row_mask = ~is_upg_anc
                    mb_anchor_kl = compute_ragged_kl_div(
                        out["logp"], anc_logp.detach(), out["owner"], b_sz, row_mask=anc_row_mask
                    )
                    loss_in = loss_in + float(anchor_kl_coef) * mb_anchor_kl
                return loss_in

            if do_val:
                td_v = targets["td_valid"]
                if model.value_head == "mse":
                    td_denom = td_v.sum().clamp_min(1.0)
                    v_loss = 0.5 * ((out["val_pred"] - targets["ret_win"]).pow(2) * td_v).sum() / td_denom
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

                with torch.no_grad():
                    if model.value_head == "mse":
                        v_win_sat_t = out["val_pred"].detach().float()
                    else:
                        v_win_sat_t = (torch.softmax(out["val_logits"].detach().float(), dim=-1) * model.val_centers).sum(dim=-1)
                    mb_val_sat = ((v_win_sat_t.abs() >= 0.80).float() * td_v).sum() / td_v.sum().clamp_min(1.0)
                if eff_pol_active:
                    total_loss = _add_pol_regs(pol_loss - ent_coef * ent_term + val_coef * v_loss + mgn_coef * m_loss)
                else:
                    total_loss = val_coef * v_loss + mgn_coef * m_loss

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

                # Decouple `aux_scalars` vs `aux_binary` independently (`#22` §3)!
                if aux_coef > 0.0 and "aux_valid" in targets:
                    has_asc = ("aux_scalars" in out) and (out["aux_scalars"] is not None)
                    has_abin = ("aux_binary" in out) and (out["aux_binary"] is not None)
                    if has_asc or has_abin:
                        am = targets["aux_valid"]
                        am_sum = am.sum().clamp_min(1.0)
                        aux_per_row = torch.zeros_like(am)
                        if has_asc:
                            aux_per_row = aux_per_row + F.smooth_l1_loss(
                                out["aux_scalars"], targets["aux_scalars"], reduction="none"
                            ).mean(dim=1)
                        if has_abin:
                            aux_per_row = aux_per_row + F.binary_cross_entropy_with_logits(
                                out["aux_binary"], targets["aux_binary"], reduction="none"
                            ).mean(dim=1)
                        aux_loss = (aux_per_row * am).sum() / am_sum
                        total_loss = total_loss + aux_coef * aux_loss

                if "inc_aux_targets" in targets and "inc_aux_weights" in targets:
                    itgt = targets["inc_aux_targets"]
                    iwt = targets["inc_aux_weights"]
                    if inc_aux_world_coef > 0.0 and "aux_inc_world" in out and out["aux_inc_world"] is not None:
                        iw_l, iw_next, iw_rem = _per_group_inc_aux_loss(out["aux_inc_world"], itgt, iwt)
                        total_loss = total_loss + float(inc_aux_world_coef) * iw_l
                        mb_inc_loss = iw_l
                        mb_inc_next = iw_next
                        mb_inc_rem = iw_rem
                    if do_obs and inc_aux_obs_coef > 0.0 and "aux_inc_obs" in out and out["aux_inc_obs"] is not None:
                        io_l, _, _ = _per_group_inc_aux_loss(out["aux_inc_obs"], itgt, iwt)
                        total_loss = total_loss + float(inc_aux_obs_coef) * io_l
                    if eff_pol_active and inc_aux_pol_coef > 0.0 and "aux_inc_pol" in out and out["aux_inc_pol"] is not None:
                        ip_l, _, _ = _per_group_inc_aux_loss(out["aux_inc_pol"], itgt, iwt)
                        total_loss = total_loss + float(inc_aux_pol_coef) * ip_l
            else:
                mb_val_sat = None
                total_loss = _add_pol_regs(pol_loss - ent_coef * ent_term)

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if freeze_policy:
                gn_pol = total_loss.new_zeros((), dtype=torch.float32)
                if do_val and val_only_params:
                    gn_val = torch.nn.utils.clip_grad_norm_(val_only_params, max_grad_norm)
                else:
                    gn_val = None
            elif use_split_clip:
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

            # Combined Layer-1 finite guard + Layer-3 catastrophic KL check in ONE `.item()` sync!
            gn_v_term = gn_val.detach().float() if gn_val is not None else total_loss.new_zeros((), dtype=torch.float32)
            fin_ok = torch.isfinite(total_loss.detach().float() + gn_pol.detach().float() + gn_v_term)
            chk_kl = float(
                torch.where(fin_ok, mb_kl.detach().float(), total_loss.new_full((), float("inf"), dtype=torch.float32)).item()
            )
            if not math.isfinite(chk_kl):
                optimizer.zero_grad(set_to_none=True)
                nan_skips += 1
                continue
            if target_kl > 0.0 and eff_pol_active and theta_0 is not None and chk_kl > 4.0 * target_kl:
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    torch._foreach_copy_(all_main_params, theta_0)
                    # Reset AdamW 1st moment `exp_avg` ONLY (preserve `exp_avg_sq` preconditioner!)
                    for st in optimizer.state.values():
                        if isinstance(st, dict) and isinstance(st.get("exp_avg"), torch.Tensor):
                            st["exp_avg"].zero_()
                kl_max_win = max(kl_max_win, chk_kl)
                kl_abort = True
                kl_stopped = True
                break

            _do_v20_slice = float(v20_slice_lr_mult) > 1.0 + 1e-9 and bool(getattr(model, "enc_v20", False))
            _od_end = int(getattr(model, "_opt_num_dim", 34))
            if _do_v20_slice:
                _prev_cc = model.card_context.weight.data[:, 9:18].clone()
                _prev_mc = model.map_cell.weight.data[:, 13:21].clone()
                _prev_od = model.opt_dense.weight.data[:, 15:_od_end].clone()

            optimizer.step()

            if _do_v20_slice:
                _sk = float(v20_slice_lr_mult) - 1.0
                with torch.no_grad():
                    model.card_context.weight.data[:, 9:18].add_(model.card_context.weight.data[:, 9:18] - _prev_cc, alpha=_sk)
                    model.map_cell.weight.data[:, 13:21].add_(model.map_cell.weight.data[:, 13:21] - _prev_mc, alpha=_sk)
                    model.opt_dense.weight.data[:, 15:_od_end].add_(model.opt_dense.weight.data[:, 15:_od_end] - _prev_od, alpha=_sk)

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
                    if mb_val_sat is not None:
                        stat_acc[23].add_(mb_val_sat.detach().float())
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
                if mb_branch_loss is not None:
                    stat_acc[17].add_(mb_branch_loss.detach())
                if mb_uow_floor_loss is not None:
                    stat_acc[21].add_(mb_uow_floor_loss.detach())
                if mb_anchor_kl is not None:
                    stat_acc[22].add_(mb_anchor_kl.detach())
                if mb_inc_next is not None:
                    stat_acc[18].add_(mb_inc_next.detach())
                if mb_inc_rem is not None:
                    stat_acc[19].add_(mb_inc_rem.detach())
                if "state_rms" in out and out["state_rms"] is not None:
                    stat_acc[20].add_(out["state_rms"].detach().float())
                elif "inputs_detached" in out and out["inputs_detached"] is not None:
                    last_inputs_sample = out["inputs_detached"][:64]
                    if getattr(model, "pol_v20_side", None) is not None:
                        _v20_s: dict[str, torch.Tensor] = {}
                        if "v20_global" in batch:
                            _v20_s["v20_global"] = batch["v20_global"][:64].detach()
                        if "pub_history" in batch:
                            _v20_s["pub_history"] = batch["pub_history"][:64].detach()
                        last_v20_sample = _v20_s

            # Fix P0-3: Single-epoch windowed soft KL early-stop (`ep > 0` gate REMOVED; breaks entire epoch!)
            if target_kl > 0.0 and eff_pol_active and win_kl_cnt >= kl_stride:
                win_kl = float(win_kl_acc.item()) / float(win_kl_cnt)
                kl_max_win = max(kl_max_win, win_kl)
                if win_kl > 1.5 * target_kl:
                    kl_stopped = True
                    break
                win_kl_acc.zero_()
                win_kl_cnt = 0

        if kl_stopped:
            break
        if target_kl > 0.0 and eff_pol_active and ep_kl_cnt > 0 and (ep + 1 < epochs) and (float(ep_kl_acc.item()) / ep_kl_cnt) > target_kl:
            kl_stopped = True
            break

    st_raw = stat_acc.cpu().numpy()
    pol_den = float(max(1, grad_steps))
    val_den = float(max(1, val_grad_steps))
    obs_den = float(max(1, obs_grad_steps))
    health = _collect_model_health_stats(model)
    measured_state_rms = float(st_raw[20] / pol_den)
    trunk_res_rms = 0.0
    if measured_state_rms <= 0.0 and last_inputs_sample is not None:
        with torch.no_grad():
            if not getattr(model, "use_policy_moe", False):
                trunk_param = next(model.policy_trunk.parameters(), None)
                x_probe = (
                    last_inputs_sample.to(dtype=trunk_param.dtype)
                    if trunk_param is not None
                    else last_inputs_sample.float()
                )
                st_probe = model._run_policy_trunk(x_probe, None, batch=last_v20_sample)
                measured_state_rms = float(st_probe.float().pow(2).mean().sqrt().item())
                if isinstance(model.policy_trunk, torch.nn.Sequential) and len(model.policy_trunk) >= 4:
                    h_res = model.policy_trunk[0](x_probe)
                    if getattr(model, "pol_v20_side", None) is not None:
                        side_in = model._build_v20_side_input(last_v20_sample, x_probe.shape[0], x_probe.device, x_probe.dtype)
                        h_res = h_res + model.pol_v20_side(side_in).to(x_probe.dtype)
                    for _layer in model.policy_trunk[1:-3]:
                        h_res = _layer(h_res)
                    trunk_res_rms = float(h_res.float().pow(2).mean().sqrt().item())
            else:
                measured_state_rms = float(last_inputs_sample.float().pow(2).mean().sqrt().item())
    dt = time.perf_counter() - t0
    return {
        "train_s": dt,
        "grad_steps": float(grad_steps),
        "val_grad_steps": float(val_grad_steps),
        "obs_grad_steps": float(obs_grad_steps),
        "nan_skips": float(nan_skips),
        "loss_pol": float(st_raw[0] / pol_den),
        "loss_val": float(st_raw[1] / val_den),
        "loss_mgn": float(st_raw[2] / val_den),
        "val_sat_frac": float(st_raw[23] / val_den) if val_grad_steps > 0 else 0.0,
        "loss_obs_val": float(st_raw[11] / obs_den) if obs_grad_steps > 0 else 0.0,
        "loss_obs_mgn": float(st_raw[12] / obs_den) if obs_grad_steps > 0 else 0.0,
        "entropy": float(st_raw[3] / pol_den),
        "bcat_ent": float(st_raw[4] / pol_den),
        "bintra_ent": float(st_raw[5] / pol_den),
        "approx_kl": float(st_raw[6] / pol_den),
        "kl_max_win": float(max(kl_max_win, st_raw[6] / pol_den)),
        "loss_upg_rkl": float(st_raw[13] / pol_den),
        "loss_branch": float(st_raw[17] / pol_den),
        "loss_uow_floor": float(st_raw[21] / pol_den),
        "anchor_kl": float(st_raw[22] / pol_den),
        "loss_moe_bal": float(st_raw[14] / pol_den),
        "loss_inc_aux": float(st_raw[15] / val_den),
        "loss_inc_next": float(st_raw[18] / val_den),
        "loss_inc_rem": float(st_raw[19] / val_den),
        "state_rms": measured_state_rms,
        "trunk_res_rms": trunk_res_rms,
        "hex_gamma_rms": health["hex_gamma_rms"],
        "ce_gamma_rms": health["ce_gamma_rms"],
        "film_w_rms": health["film_w_rms"],
        "map_norm_rms": health["map_norm_rms"],
        "opt_film_s_rms": health["opt_film_s_rms"],
        "opt_film_o_rms": health["opt_film_o_rms"],
        "opt_film_s_max": health["opt_film_s_max"],
        "opt_film_o_max": health["opt_film_o_max"],
        "v20_pol_side_rms": health["v20_pol_side_rms"],
        "v20_pol_side_max": health["v20_pol_side_max"],
        "v20_val_side_rms": health["v20_val_side_rms"],
        "v20_val_side_max": health["v20_val_side_max"],
        "v20_cc_rms": health["v20_cc_rms"],
        "v20_mc_rms": health["v20_mc_rms"],
        "v20_od_rms": health["v20_od_rms"],
        "moe_row_ent": float(st_raw[16] / pol_den),
        "moe_usage": [round(float(x / pol_den), 4) for x in moe_usage_acc.cpu().tolist()] if moe_usage_acc is not None else [],
        "clip_frac": float(st_raw[7] / pol_den),
        "grad_norm": float(st_raw[8] / pol_den),
        "grad_norm_val": float(st_raw[9] / val_den),
        "logit_z": float(st_raw[10] / pol_den),
        "kl_stopped": float(1.0 if kl_stopped else 0.0),
        "kl_abort": float(1.0 if kl_abort else 0.0),
    }


# ============================================================================
# Arkos 2.2-ES (`--arch arkos22_es`, Native `enc_v21` 3-Slab) PPO Trainer
# ============================================================================

ARKOS22_ARCH_PRESETS: dict[str, dict[str, int]] = {
    "base": {
        "hex_layers": 2,
        "pol_blocks": 3,
        "pol_hidden": 1024,
        "pol_inner": 768,
        "val_hidden": 640,
        "val_inner": 480,
        "obs_hidden": 640,
        "obs_inner": 480,
    },
    "wide_trunk": {
        "hex_layers": 2,
        "pol_blocks": 4,
        "pol_hidden": 1280,
        "pol_inner": 960,
        "val_hidden": 768,
        "val_inner": 576,
        "obs_hidden": 768,
        "obs_inner": 576,
    },
    "deep_hex": {
        "hex_layers": 3,
        "pol_blocks": 4,
        "pol_hidden": 1280,
        "pol_inner": 960,
        "val_hidden": 768,
        "val_inner": 576,
        "obs_hidden": 768,
        "obs_inner": 576,
    },
}

# Exact Arkos 2.2-ES parameter ownership splits:
# - RL critic & shared privileged value trunk (active during Critic-Only Warmup + PPO)
# - Search-calibrated V_search & isolated V_obs heads (strictly frozen during on-policy PPO!)
ARKOS22_VAL_RL_ONLY_PREFIXES: tuple[str, ...] = (
    "val_in",
    "val_shared_blocks",
    "v_rl_",
    "priv_",
    "aux_inc_world",
    "aux_binary",
)
ARKOS22_FROZEN_IN_PPO_PREFIXES: tuple[str, ...] = (
    "v_search_",
    "obs_",
    "aux_inc_obs",
)


def _is_arkos22_val_rl_param(name: str) -> bool:
    return name.startswith(ARKOS22_VAL_RL_ONLY_PREFIXES)


def _is_arkos22_frozen_ppo_param(name: str) -> bool:
    return name.startswith(ARKOS22_FROZEN_IN_PPO_PREFIXES)


def _is_v21_fp_model(model: Any) -> bool:
    return str(getattr(model, "arch_name", "")) == "v21_fp" or (
        hasattr(model, "v21_fp_cfg") and int(getattr(model, "encoder_version", 18)) == 21
    )


def _is_v21_val_rl_param(model: Any, name: str) -> bool:
    if _is_v21_fp_model(model):
        from python.ppo.model_v21_fp import is_v21_fp_val_rl_param

        return is_v21_fp_val_rl_param(name)
    return _is_arkos22_val_rl_param(name)


def _is_v21_frozen_ppo_param(model: Any, name: str) -> bool:
    if _is_v21_fp_model(model):
        from python.ppo.model_v21_fp import is_v21_fp_frozen_ppo_param

        return is_v21_fp_frozen_ppo_param(name)
    return _is_arkos22_frozen_ppo_param(name)


def _get_v21_val_enc_grad_scale(model: Any) -> float:
    cfg = getattr(model, "cfg", None)
    if isinstance(cfg, dict):
        return float(getattr(model, "val_enc_grad_scale", cfg.get("val_enc_grad_scale", 0.50)))
    return float(getattr(cfg, "val_enc_grad_scale", 0.08))


def _set_v21_val_enc_grad_scale(model: Any, value: float) -> None:
    v = float(value)
    cfg = getattr(model, "cfg", None)
    if isinstance(cfg, dict):
        model.val_enc_grad_scale = v
        cfg["val_enc_grad_scale"] = v
        base_cfg = getattr(model, "base_ppo_cfg", None)
        if isinstance(base_cfg, dict):
            base_cfg["val_enc_grad_scale"] = v
    elif cfg is not None:
        cfg.val_enc_grad_scale = v


def _get_v21_arch_name(model: Any) -> str:
    return "v21_fp" if _is_v21_fp_model(model) else "arkos22_es"


def _get_v21_arch_preset(model: Any) -> str:
    if _is_v21_fp_model(model):
        return str(getattr(model, "arch_preset", f"v21_fp_eb{int(getattr(model, 'extra_pol_blocks', 0))}"))
    return _infer_arkos22_preset_name(model.cfg)


def _get_v21_vrl_head_type(model: Any) -> str:
    if _is_v21_fp_model(model):
        return str(getattr(model, "vrl_head_type", "mse"))
    return str(getattr(model.cfg, "vrl_head_type", "hl_gauss"))


def _infer_arkos22_preset_name(cfg: Any) -> str:
    cfg_d = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    for preset_name, dims in ARKOS22_ARCH_PRESETS.items():
        if all(int(cfg_d.get(k, -1)) == int(v) for k, v in dims.items()):
            return preset_name
    return "custom"


def build_arkos22_es_model(
    preset: str = "wide_trunk",
    *,
    val_enc_grad_scale: float = 0.08,
    strict_v21_inputs: bool = True,
    vrl_head_type: str = "hl_gauss",
) -> Any:
    """Build native `Arkos22ESNet` from preset (`base` / `wide_trunk` / `deep_hex`)."""
    from python.ppo import model_arkos22 as m22

    p_key = str(preset).strip().lower()
    if p_key not in ARKOS22_ARCH_PRESETS:
        raise ValueError(f"Unknown Arkos 2.2 preset={preset!r}; expected one of {tuple(ARKOS22_ARCH_PRESETS)}")
    vrl_ht = str(vrl_head_type).strip().lower()
    if vrl_ht not in ("hl_gauss", "mse"):
        raise ValueError(f"Unknown Arkos 2.2 vrl_head_type={vrl_head_type!r}; expected 'hl_gauss' or 'mse'")
    if hasattr(m22, "arkos22_config_from_preset"):
        cfg = m22.arkos22_config_from_preset(
            p_key,
            val_enc_grad_scale=float(val_enc_grad_scale),
            strict_v21_inputs=bool(strict_v21_inputs),
            vrl_head_type=vrl_ht,
        )
    elif hasattr(m22.Arkos22Config, "from_preset"):
        cfg = m22.Arkos22Config.from_preset(
            p_key,
            val_enc_grad_scale=float(val_enc_grad_scale),
            strict_v21_inputs=bool(strict_v21_inputs),
            vrl_head_type=vrl_ht,
        )
    else:
        cfg = m22.Arkos22Config(
            **ARKOS22_ARCH_PRESETS[p_key],
            val_enc_grad_scale=float(val_enc_grad_scale),
            strict_v21_inputs=bool(strict_v21_inputs),
            vrl_head_type=vrl_ht,
        )
    return m22.Arkos22ESNet(cfg)


_ARKOS22_VRL_HEAD_PREFIXES: tuple[str, ...] = ("v_rl_win_head.", "v_rl_mgn_head.")


def load_arkos22_init_from_ckpt(
    path: str | Path,
    device: torch.device,
    *,
    target_vrl_head_type: str = "hl_gauss",
    val_enc_grad_scale: float = 0.08,
    use_ema: bool = True,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Load an `Arkos22ESNet` `--init-from` checkpoint with strict fail-closed `v_rl` head migration.

    - If source `vrl_head_type == target_vrl_head_type`: exact `strict=True` load (0.00e+00 change).
    - If migrating (`hl_gauss <-> mse`): strictly skips ONLY `v_rl_win_head.*` / `v_rl_mgn_head.*`
      so the target `v_rl` head starts cleanly small-initialized, while asserting 100% exact key
      & shape parity on EVERY other encoder/policy/aux/obs/v_search/critic-trunk tensor!
    """
    from python.ppo import model_arkos22 as m22

    tgt_ht = str(target_vrl_head_type).strip().lower()
    if tgt_ht not in ("hl_gauss", "mse"):
        raise ValueError(f"Unsupported target_vrl_head_type={target_vrl_head_type!r}; expected 'hl_gauss' or 'mse'")

    src_model, init_meta = load_arkos22_train_ckpt(path, torch.device("cpu"), use_ema=use_ema)
    src_ht = str(getattr(src_model.cfg, "vrl_head_type", "hl_gauss")).strip().lower()
    if src_ht == tgt_ht:
        src_model.cfg.val_enc_grad_scale = float(val_enc_grad_scale)
        return src_model.to(device), init_meta, []

    cfg_d = src_model.cfg.to_dict()
    cfg_d["vrl_head_type"] = tgt_ht
    cfg_d["val_enc_grad_scale"] = float(val_enc_grad_scale)
    cfg_d["strict_v21_inputs"] = True
    dst_model = m22.Arkos22ESNet(m22.Arkos22Config.from_dict(cfg_d))

    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    expected_skip = sorted(k for k in dst_sd.keys() if k.startswith(_ARKOS22_VRL_HEAD_PREFIXES))
    if not expected_skip:
        raise RuntimeError("Arkos22ESNet v_rl head migration found no v_rl_{win,mgn}_head.* keys to re-init!")

    filtered_sd: dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if k.startswith(_ARKOS22_VRL_HEAD_PREFIXES):
            continue
        if k not in dst_sd:
            raise ValueError(f"Strict Arkos22 v_rl migration failed: unexpected non-v_rl key {k!r} in {path}")
        if tuple(v.shape) != tuple(dst_sd[k].shape):
            raise ValueError(
                f"Strict Arkos22 v_rl migration failed: shape mismatch on non-v_rl key {k!r}: "
                f"src={tuple(v.shape)} vs dst={tuple(dst_sd[k].shape)}"
            )
        filtered_sd[k] = v

    missing, unexpected = dst_model.load_state_dict(filtered_sd, strict=False)
    if sorted(missing) != expected_skip or len(unexpected) != 0:
        raise ValueError(
            f"Strict Arkos22 v_rl migration key audit failed: missing={sorted(missing)}, "
            f"expected_skip={expected_skip}, unexpected={unexpected}"
        )
    return dst_model.to(device), init_meta, expected_skip


def save_arkos22_train_ckpt(
    path: str | Path,
    model: Any,
    *,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Save canonical `Arkos22ESNet` or `FastArkNovaV21FPNet` checkpoint."""
    from python.ppo import model_arkos22 as m22

    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    extra_meta = dict(meta or {})
    if _is_v21_fp_model(model):
        from python.ppo.model_v21_fp import save_v21_fp_checkpoint

        extra_meta.setdefault("arch_preset", _get_v21_arch_preset(model))
        if ema is not None and hasattr(ema, "slice_updates"):
            extra_meta["ema_slice_updates"] = int(getattr(ema, "slice_updates", 0))
        save_v21_fp_checkpoint(
            out_p,
            model,
            ema_model=ema,
            optimizer=optimizer,
            extra=extra_meta,
        )
        return
    preset_lbl = extra_meta.setdefault("arch_preset", _infer_arkos22_preset_name(model.cfg))
    if hasattr(m22, "save_arkos22_checkpoint"):
        m22.save_arkos22_checkpoint(
            out_p,
            model,
            ema_model=ema,
            optimizer=optimizer,
            extra=extra_meta,
        )
        return
    payload: dict[str, Any] = {
        "arch": "arkos22_es",
        "arch_preset": str(preset_lbl),
        "encoder_version": int(getattr(model, "encoder_version", 21)),
        "strict_v21_inputs": bool(getattr(model, "strict_v21_inputs", True)),
        "cfg": model.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": extra_meta,
    }
    if ema is not None:
        ema_mod = ema.ema if hasattr(ema, "ema") else ema
        payload["ema"] = {k: v.detach().cpu() for k, v in ema_mod.state_dict().items()}
        payload["ema_updates"] = int(getattr(ema, "updates", 0))
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    torch.save(payload, tmp_p)
    tmp_p.replace(out_p)


def load_arkos22_train_ckpt(
    path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    return_raw: bool = False,
) -> Any:
    """Load canonical `FastArkNovaV21FPNet` (`arch='v21_fp'`) or `Arkos22ESNet` (`arch='arkos22_es'`) checkpoint."""
    from python.ppo import model_arkos22 as m22
    from python.ppo.model_v21_fp import is_v21_fp_checkpoint, load_v21_fp_checkpoint

    if is_v21_fp_checkpoint(path):
        return load_v21_fp_checkpoint(
            path,
            device=device,
            use_ema=use_ema,
            strict_v21_inputs=True,
            return_raw=return_raw,
        )
    if hasattr(m22, "load_arkos22_checkpoint"):
        return m22.load_arkos22_checkpoint(
            path,
            device=device,
            use_ema=use_ema,
            strict_v21_inputs=True,
            return_raw=return_raw,
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if str(ckpt.get("arch", "")) != "arkos22_es" and "v_rl_win_head.net.0.weight" not in ckpt.get("model", {}):
        raise ValueError(f"Checkpoint {path} is not an Arkos22ESNet (`arch='arkos22_es'`) checkpoint!")
    cfg_d = dict(ckpt.get("cfg", {}))
    valid_fields = set(m22.Arkos22Config.__dataclass_fields__.keys())
    cfg = m22.Arkos22Config(**{k: v for k, v in cfg_d.items() if k in valid_fields})
    cfg.strict_v21_inputs = True
    model = m22.Arkos22ESNet(cfg)
    state_key = "ema" if (use_ema and "ema" in ckpt) else "model"
    model.load_state_dict(ckpt[state_key], strict=True)
    model = model.to(device)
    meta = dict(ckpt.get("meta", {}))
    if "arch_preset" not in meta:
        meta["arch_preset"] = str(ckpt.get("arch_preset", _infer_arkos22_preset_name(cfg)))
    if return_raw:
        return model, meta, ckpt
    return model, meta


def set_arkos22_critic_warmup_mode(
    model: Any,
    critic_only: bool,
    *,
    native_vgs: float = 0.08,
) -> None:
    """Toggle strict Critic-Only Warmup on `Arkos22ESNet` or `FastArkNovaV21FPNet`.

    - `critic_only=True`: freezes ALL encoder/policy/option/`v_search_*`/`obs_*` params and sets
      `val_enc_grad_scale = 0.0` so ONLY `V_rl` updates (`0.00e+00` policy/encoder drift!).
    - `critic_only=False`: restores `val_enc_grad_scale = native_vgs` and unfreezes
      encoder/policy/option/`V_rl` while keeping `v_search_*` & `obs_*` frozen during PPO.
    """
    if critic_only:
        _set_v21_val_enc_grad_scale(model, 0.0)
        for pname, p in model.named_parameters():
            p.requires_grad_(_is_v21_val_rl_param(model, pname))
    else:
        _set_v21_val_enc_grad_scale(model, float(native_vgs))
        for pname, p in model.named_parameters():
            p.requires_grad_(not _is_v21_frozen_ppo_param(model, pname))


def snapshot_arkos22_frozen_params(model: Any) -> dict[str, torch.Tensor]:
    """Snapshot all non-`V_rl` params (`requires_grad=False` during warmup) for exact 0.00e+00 drift verification."""
    return {
        pname: p.detach().clone()
        for pname, p in model.named_parameters()
        if not _is_v21_val_rl_param(model, pname)
    }


def verify_arkos22_zero_frozen_drift(model: Any, snap: dict[str, torch.Tensor]) -> float:
    """Assert exact `0.00e+00` max abs drift across all snapshotted policy/encoder/frozen parameters."""
    max_diff = 0.0
    for pname, p in model.named_parameters():
        ref = snap.get(pname)
        if ref is None:
            continue
        diff = float((p.detach() - ref.to(p.device)).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    if max_diff != 0.0:
        raise RuntimeError(
            f"CRITIC-ONLY WARMUP VIOLATION: frozen policy/encoder params drifted by max_diff={max_diff:.3e} != 0.0!"
        )
    return max_diff


def build_arkos22_ppo_optimizer(
    model: Any,
    *,
    lr: float,
    val_lr_mult: float = 1.0,
    weight_decay: float = 1.0e-4,
    fused_adam: bool = False,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, bool]:
    """Build standard non-ROCm-fused AdamW for `Arkos22ESNet` with clean `pol` vs `val` role splits."""
    is_rocm = bool(getattr(torch.version, "hip", None))
    if fused_adam and (is_rocm or device.type != "cuda"):
        raise ValueError("`--fused-adam` is forbidden on ROCm/HIP and CPU! Use standard AdamW (fused=False).")
    use_fused_adam = bool(fused_adam) and (device.type == "cuda") and (not is_rocm)

    pol_d: list[torch.Tensor] = []
    pol_nd: list[torch.Tensor] = []
    val_d: list[torch.Tensor] = []
    val_nd: list[torch.Tensor] = []
    for pname, p in model.named_parameters():
        if _is_arkos22_frozen_ppo_param(pname):
            p.requires_grad_(False)
            continue
        is_nd = _is_no_decay_param(pname, p)
        if _is_arkos22_val_rl_param(pname):
            (val_nd if is_nd else val_d).append(p)
        else:
            (pol_nd if is_nd else pol_d).append(p)

    wd = float(weight_decay)
    vlrm = float(val_lr_mult)
    opt_params: list[dict[str, Any]] = []
    if pol_d:
        opt_params.append({"params": pol_d, "lr": float(lr), "lr_mult": 1.0, "role": "pol", "weight_decay": wd})
    if pol_nd:
        opt_params.append({"params": pol_nd, "lr": float(lr), "lr_mult": 1.0, "role": "pol", "weight_decay": 0.0})
    if val_d:
        opt_params.append({"params": val_d, "lr": float(lr) * vlrm, "lr_mult": vlrm, "role": "val", "weight_decay": wd})
    if val_nd:
        opt_params.append({"params": val_nd, "lr": float(lr) * vlrm, "lr_mult": vlrm, "role": "val", "weight_decay": 0.0})

    adam_kw: dict[str, Any] = {"lr": float(lr), "eps": 1e-5, "weight_decay": wd, "fused": bool(use_fused_adam)}
    return torch.optim.AdamW(opt_params, **adam_kw), use_fused_adam


_WORD_UOW_ID = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
_WORD_UPGRADE_ID = int(encode.WORD_INDEX.get("upgrade", -1))
_WORD_WORKER_ID = int(encode.WORD_INDEX.get("worker", -1))
_ACTION_WORD_TO_IDX_CPU: dict[int, int] = {
    int(encode.WORD_INDEX[w]): idx
    for idx, w in enumerate(("animals", "build", "cards", "association", "sponsors"))
    if w in encode.WORD_INDEX
}


def compute_arkos22_policy_metrics(
    logp: torch.Tensor,
    raw_logits: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
    b_sz: int,
    *,
    batch: dict[str, Any] | None = None,
    model: Any | None = None,
    state: torch.Tensor | None = None,
    build_ent_scale: float = 0.15,
    decouple_build_cat: bool = True,
    intra_logit_z_weight: float = 0.05,
    decouple_uow_ent: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Route-1 B2 parity per-row entropy `[B]`, hierarchical `logit_z_loss`, and `logit_z_mean`.

    Fixes the Gate P1-v1 unfreeze collapse (Bug #1):
    - Replaces unnormalized `(LSE(raw - mean) - log K)^2` with exact shift-invariant variance
      `0.5 * Var(logits) * (K >= 2)` (identical to `FastArkNovaPPONet._score_options_train_core`).
    - When `batch` is provided, computes exact 13-bucket `act_build` hierarchical entropy
      `h_build = h_cat + build_ent_scale * h_intra` (`decouple_build_cat=True`), exact
      zero-worker-bias `h_uow = h_bin + q_u.detach() * h_u_cond` on `upgrade_or_worker` frames
      (`decouple_uow_ent=True`), and exact `z_build` / `z_cat` + `intra_logit_z_weight * z_raw`
      (using `model.build_cat(state)` & `model.action_cat(state)` when passed).
    - Preserves full 5-arg backward compatibility when `batch is None`.
    """
    dev = logp.device
    b = int(b_sz)
    own = owner.long()
    lp_f = logp.float()
    raw_f = raw_logits.float()
    opt_cnt_raw = counts.float()
    opt_cnt = opt_cnt_raw.clamp_min(1.0)

    probs = lp_f.exp()
    ent_opt = torch.where(probs > 1e-12, -probs * lp_f, torch.zeros_like(lp_f))
    ent_flat = torch.zeros((b,), dtype=torch.float32, device=dev)
    if ent_opt.numel() > 0:
        ent_flat.index_add_(0, own, ent_opt)
    ent_flat = ent_flat.clamp_min(0.0)

    # Exact shift-invariant `0.5 * Var(raw_logits)` with gradient `(r_j - r_mean) / K` and `0.0` on K < 2
    raw_sum = torch.zeros((b,), dtype=torch.float32, device=dev)
    if raw_f.numel() > 0:
        raw_sum.index_add_(0, own, raw_f)
    raw_mean = raw_sum / opt_cnt
    r_diff = raw_f - raw_mean.index_select(0, own)
    r_sq_sum = torch.zeros((b,), dtype=torch.float32, device=dev)
    if r_diff.numel() > 0:
        r_sq_sum.index_add_(0, own, r_diff * r_diff)
    z_raw = (0.5 * r_sq_sum / opt_cnt) * (opt_cnt_raw >= 2.0).float()

    if batch is None:
        return ent_flat, z_raw.mean(), z_raw.detach().mean()

    # Unpack `ctx0`, `ow`, `b_cat` cleanly from either slab-packed (`pub_slab`/`opt_slab`) or unpacked batch
    if "pub_slab" in batch and batch["pub_slab"] is not None:
        ctx0 = batch["pub_slab"]["i16_slab"][:, 0].long()
    else:
        ctx0 = batch["context"][:, 0].long()
    if "opt_slab" in batch and batch["opt_slab"] is not None:
        oslab = batch["opt_slab"]
        ow = oslab["i16_slab"][:, 0:3].long()
        b_cat = oslab["u8_slab"][:, 5].long().clamp(0, 12)
    else:
        ow = batch["option_words"].long()
        b_cat = batch["option_build_cat"].long().clamp(0, 12)

    is_build_dec = ctx0 == encode.CTX_ACT_BUILD_ID

    # --- 13-bucket `act_build` hierarchical entropy (`h_build`) & `z_build` ---
    b_group = own * 13 + b_cat
    b_intra = log_probabilities(raw_f, b_group, b * 13)
    b_present = torch.zeros((b * 13,), dtype=torch.bool, device=dev)
    if b_group.numel() > 0:
        b_present.index_fill_(0, b_group, True)
    b_pres_2d = b_present.view(b, 13)
    b_pres_f = b_pres_2d.float()
    b_legal_cnt_raw = b_pres_f.sum(dim=1)
    b_legal_cnt = b_legal_cnt_raw.clamp_min(1.0)

    has_cat_heads = (
        model is not None
        and state is not None
        and hasattr(model, "build_cat")
        and hasattr(model, "action_cat")
    )
    if has_cat_heads:
        _b_p0 = next(model.build_cat.parameters(), None)
        st_b = state.to(dtype=_b_p0.dtype) if _b_p0 is not None else state.float()
        b_cat_raw = model.build_cat(st_b).float()
        b_cat_logp = F.log_softmax(b_cat_raw.masked_fill(~b_pres_2d, -1e30), dim=1)
        safe_b_cat_logp = torch.where(b_pres_2d, b_cat_logp, torch.zeros_like(b_cat_logp))
        b_p_cat = torch.where(b_pres_2d, safe_b_cat_logp.exp(), torch.zeros_like(safe_b_cat_logp))
        h_cat = -(b_p_cat * safe_b_cat_logp).sum(dim=1).clamp_min(0.0)

        b_safe = torch.where(b_pres_2d, b_cat_raw, torch.zeros_like(b_cat_raw))
        b_mean = b_safe.sum(dim=1, keepdim=True) / b_legal_cnt.unsqueeze(1)
        b_diff = torch.where(b_pres_2d, b_safe - b_mean, torch.zeros_like(b_safe))
        z_build = (0.5 * (b_diff * b_diff).sum(dim=1) / b_legal_cnt) * (b_legal_cnt_raw >= 2.0).float()
    else:
        b_p_flat = torch.zeros((b * 13,), dtype=torch.float32, device=dev)
        if probs.numel() > 0:
            b_p_flat.index_add_(0, b_group, probs)
        b_p_cat = b_p_flat.view(b, 13)
        b_p_safe = torch.where(b_pres_2d, b_p_cat, torch.ones_like(b_p_cat)).clamp_min(1e-12)
        h_cat = -torch.where(b_pres_2d, b_p_cat * b_p_safe.log(), torch.zeros_like(b_p_cat)).sum(dim=1).clamp_min(0.0)
        z_build = torch.zeros((b,), dtype=torch.float32, device=dev)

    b_intra_p = b_intra.exp()
    b_intra_ent_opt = torch.where(b_intra_p > 1e-12, -b_intra_p * b_intra, torch.zeros_like(b_intra))
    h_intra_grp = torch.zeros((b * 13,), dtype=torch.float32, device=dev)
    if b_group.numel() > 0:
        h_intra_grp.index_add_(0, b_group, b_intra_ent_opt)
    h_intra_grp = h_intra_grp.view(b, 13).clamp_min(0.0)
    p_w = b_p_cat.detach() if decouple_build_cat else b_p_cat
    h_intra = (p_w * h_intra_grp).sum(dim=1)
    h_build = h_cat + float(build_ent_scale) * h_intra

    # --- 7-way Turn category `z_cat` + Route-1 B2 `intra_logit_z_weight * z_raw` ---
    w0, w1 = ow[:, 0], ow[:, 1]
    if has_cat_heads:
        is_act = w0 == encode.ACT_WORD_ID
        is_xtok = w0 == encode.XTOKEN_WORD_ID
        if hasattr(model, "_word_to_act_idx"):
            w2a = model._word_to_act_idx
            act_raw = w2a[w1.clamp(0, w2a.shape[0] - 1)]
        else:
            act_raw = torch.full_like(w1, 5)
            for wid, aidx in _ACTION_WORD_TO_IDX_CPU.items():
                act_raw = torch.where(w1 == wid, torch.full_like(act_raw, aidx), act_raw)
        has_act = act_raw < 5
        act_idx = act_raw.clamp_max(4)
        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = own * 7 + cat
        cat_present = torch.zeros((b * 7,), dtype=torch.bool, device=dev)
        if group_id.numel() > 0:
            cat_present.index_fill_(0, group_id, True)
        cat_pres_2d = cat_present.view(b, 7)
        c_pres_f = cat_pres_2d.float()
        c_legal_cnt_raw = c_pres_f.sum(dim=1)
        c_legal_cnt = c_legal_cnt_raw.clamp_min(1.0)

        _c_p0 = next(model.action_cat.parameters(), None)
        st_c = state.to(dtype=_c_p0.dtype) if _c_p0 is not None else state.float()
        cat_raw = model.action_cat(st_c).float()
        c_safe = torch.where(cat_pres_2d, cat_raw, torch.zeros_like(cat_raw))
        c_mean = c_safe.sum(dim=1, keepdim=True) / c_legal_cnt.unsqueeze(1)
        c_diff = torch.where(cat_pres_2d, c_safe - c_mean, torch.zeros_like(c_safe))
        z_cat = (0.5 * (c_diff * c_diff).sum(dim=1) / c_legal_cnt) * (c_legal_cnt_raw >= 2.0).float()

        if float(intra_logit_z_weight) > 0.0:
            w_iz = float(intra_logit_z_weight)
            z_build = z_build + w_iz * z_raw
            z_cat = z_cat + w_iz * z_raw * (c_legal_cnt_raw >= 2.0).float()

        z_non_build = torch.where(c_legal_cnt_raw >= 2.0, z_cat, z_raw)
        logit_z_row = torch.where(is_build_dec, z_build, z_non_build)
    else:
        w_iz = float(intra_logit_z_weight) if float(intra_logit_z_weight) > 0.0 else 1.0
        logit_z_row = torch.where(is_build_dec, w_iz * z_raw, z_raw)

    # --- Exact zero-worker-bias `h_uow` on `upgrade_or_worker` frames ---
    if decouple_uow_ent and _WORD_UOW_ID >= 0 and _WORD_UPGRADE_ID >= 0 and _WORD_WORKER_ID >= 0:
        is_upg_opt = w0 == _WORD_UPGRADE_ID
        is_wrk_opt = w0 == _WORD_WORKER_ID
        n_upg = torch.zeros((b,), dtype=torch.int64, device=dev)
        n_wrk = torch.zeros((b,), dtype=torch.int64, device=dev)
        if w0.numel() > 0:
            n_upg.index_add_(0, own, is_upg_opt.to(torch.int64))
            n_wrk.index_add_(0, own, is_wrk_opt.to(torch.int64))
        is_uow_dec = (ctx0 == _WORD_UOW_ID) & (n_upg >= 1) & (n_wrk >= 1)
        q_u = torch.zeros((b,), dtype=torch.float32, device=dev)
        if probs.numel() > 0:
            q_u.index_add_(0, own, torch.where(is_upg_opt, probs, torch.zeros_like(probs)))
        q_safe = torch.where(is_uow_dec, q_u, torch.full_like(q_u, 0.5)).clamp(1e-7, 1.0 - 1e-7)
        h_bin = -(q_safe * q_safe.log() + (1.0 - q_safe) * (1.0 - q_safe).log())
        u_logits = torch.where(is_upg_opt, raw_f, torch.full_like(raw_f, -1e30))
        u_logp = log_probabilities(u_logits, own, b)
        u_logp_safe = torch.where(is_upg_opt, u_logp, torch.zeros_like(u_logp))
        u_p = torch.where(is_upg_opt, u_logp_safe.exp(), torch.zeros_like(u_logp_safe))
        u_ent_opt = torch.where(is_upg_opt & (u_p > 1e-12), -u_p * u_logp_safe, torch.zeros_like(u_logp_safe))
        h_u_cond = torch.zeros((b,), dtype=torch.float32, device=dev)
        if u_ent_opt.numel() > 0:
            h_u_cond.index_add_(0, own, u_ent_opt)
        h_uow = h_bin + q_u.detach() * h_u_cond
        ent_row = torch.where(is_build_dec, h_build, torch.where(is_uow_dec, h_uow, ent_flat))
    else:
        ent_row = torch.where(is_build_dec, h_build, ent_flat)

    return ent_row, logit_z_row.mean(), logit_z_row.detach().mean()


def compute_arkos22_lr_and_vgs(
    *,
    total_dec: int,
    update_idx: int,
    in_critic_warmup: bool,
    had_critic_warmup: bool,
    pol_unfreeze_update_idx: int,
    pol_unfreeze_dec: int,
    lr_max: float,
    lr_min: float,
    warmup_updates: int,
    schedule_decisions: int,
    decay_start_frac: float,
    native_vgs: float,
    vgs_ramp_m: float = 5.0,
    init_pol_lr_mult: float = 1.0,
    init_pol_warmup_m: float = 0.0,
) -> tuple[float, float, float]:
    """Compute `(val_base_lr, pol_lr, eff_val_enc_grad_scale)` for `Arkos22ESNet` PPO (Bug #2 fix).

    - During Critic-Only Warmup (`in_critic_warmup=True`): `pol_lr == 0.0`, `eff_vgs == 0.0`,
      while `val_base_lr` follows standard `lr_schedule(total_dec, update_idx, ...)`.
    - Post-unfreeze: re-arms `warmup_updates` from `pol_unfreeze_update_idx` so cold `step=0`
      policy AdamW ramps gently from `lr_max / max(1, warmup_updates) -> lr_max`, decays smoothly
      over the post-unfreeze leg `schedule_decisions - pol_unfreeze_dec`, optionally applies
      `init_pol_lr_mult -> 1.0` over `init_pol_warmup_m`, and ramps `val_enc_grad_scale` linearly
      `0.0 -> native_vgs` over `vgs_ramp_m` M post-unfreeze decisions when `had_critic_warmup=True`.
    """
    val_base_lr = lr_schedule(
        int(total_dec),
        int(update_idx),
        lr_max=float(lr_max),
        lr_min=float(lr_min),
        warmup_updates=int(warmup_updates),
        total_decisions=int(schedule_decisions),
        decay_start_frac=float(decay_start_frac),
    )
    if in_critic_warmup:
        return val_base_lr, 0.0, 0.0

    pol_upd = max(0, int(update_idx) - int(pol_unfreeze_update_idx))
    ppo_leg_dec = max(0, int(total_dec) - int(pol_unfreeze_dec))
    ppo_leg_sched = max(1, int(schedule_decisions) - int(pol_unfreeze_dec))
    pol_lr = lr_schedule(
        ppo_leg_dec,
        pol_upd,
        lr_max=float(lr_max),
        lr_min=float(lr_min),
        warmup_updates=int(warmup_updates),
        total_decisions=ppo_leg_sched,
        decay_start_frac=float(decay_start_frac),
    )
    p0 = max(0.0, min(1.0, float(init_pol_lr_mult)))
    if float(init_pol_warmup_m) > 0.0 and p0 < 1.0:
        p_frac = max(0.0, min(1.0, float(ppo_leg_dec) / (float(init_pol_warmup_m) * 1e6)))
        pol_lr *= p0 + (1.0 - p0) * p_frac

    tgt_vgs = max(0.0, float(native_vgs))
    if had_critic_warmup and float(vgs_ramp_m) > 0.0:
        v_frac = max(0.0, min(1.0, float(ppo_leg_dec) / (float(vgs_ramp_m) * 1e6)))
        eff_vgs = tgt_vgs * v_frac
    else:
        eff_vgs = tgt_vgs
    return val_base_lr, pol_lr, eff_vgs


def ppo_update_v21(
    model: Any,
    optimizer: torch.optim.Optimizer,
    rollout_buf: V21GpuRolloutBuffer,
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
    inc_aux_world_coef: float = 0.05,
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
    freeze_policy: bool = False,
    clutch_turn_weighting: bool = False,
    clutch_high_turn: int = 25,
    v21_slice_lr_mult: float = 1.0,
    v21_hex_lr_mult: float = 0.35,
) -> dict[str, Any]:
    """Native `Arkos22ESNet` / `FastArkNovaV21FPNet` (`enc_v21`, `value_head='rl'`) PPO/Critic-Warmup update on `V21GpuRolloutBuffer`."""
    model.train()
    is_v21_fp = _is_v21_fp_model(model)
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

    eff_pol_active = bool(has_pol_signal and (not freeze_policy))
    pol_enc_params: list[torch.Tensor] = []
    val_only_params: list[torch.Tensor] = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_v21_val_rl_param(model, pname):
            val_only_params.append(p)
        else:
            pol_enc_params.append(p)
    all_main_params = pol_enc_params + val_only_params

    theta_0: list[torch.Tensor] | None = None
    if float(target_kl) > 0.0 and eff_pol_active and all_main_params:
        with torch.no_grad():
            theta_0 = [p.detach().clone() for p in all_main_params]

    stat_acc = torch.zeros(16, dtype=torch.float32, device=dev)
    max_raw_logit_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    max_card_tok_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    zero_scalar = torch.zeros((), dtype=torch.float32, device=dev)
    inf_scalar = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
    turn_gpu: torch.Tensor | None = (
        torch.from_numpy(rollout_buf.turn_number_cpu[:n_tot]).to(dev, dtype=torch.int16, non_blocking=is_cuda)
        if clutch_turn_weighting
        else None
    )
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
        if (not eff_pol_active) and (not do_val):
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
                if freeze_policy:
                    out = model.forward_value_only(batch, pack_len=mb_pk, value_head="rl")
                elif is_v21_fp and hasattr(model, "forward_train_v21"):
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
                elif do_val:
                    out = model.forward_joint_pqv(batch, pack_len=mb_pk, value_head="rl")
                else:
                    out = model.forward_policy_only(batch, pack_len=mb_pk)

            pol_loss = zero_scalar
            mb_kl = zero_scalar
            mb_clip = zero_scalar
            ent_mean = zero_scalar
            lz_loss = zero_scalar
            lz_mean = zero_scalar
            mb_anchor_kl = zero_scalar
            total_loss = zero_scalar

            if not freeze_policy:
                mb_logp = out["logp"].float()
                own = out["owner"].long()
                new_chosen_logp = mb_logp.index_select(0, targets["chosen_in_mb"])
                mb_clutch_w: torch.Tensor | None = None
                if clutch_turn_weighting:
                    mb_turn = (
                        turn_gpu.index_select(0, rollout_buf._ep_idx_gpu[b0:b1])
                        if turn_gpu is not None
                        else None
                    )
                    mb_scalars = batch["fp16_slab"][:, :493].float() if "fp16_slab" in batch else None
                    mb_clutch_w = compute_clutch_turn_weights(
                        batch["context"][:, 0],
                        mb_turn,
                        mb_scalars,
                        max_seats=int(getattr(model, "max_seats", 2)),
                        high_turn_thresh=int(clutch_high_turn),
                    )
                pol_loss, mb_kl, mb_clip = compute_policy_surrogate(
                    new_chosen_logp,
                    targets["old_logp"],
                    targets["adv"],
                    surrogate=surrogate,
                    clip_eps=clip_eps,
                    dual_clip=dual_clip,
                    sample_weights=mb_clutch_w,
                )
                if "entropy" in out and "logit_z_loss" in out:
                    ent_row = out["entropy"].float()
                    lz_loss = out["logit_z_loss"].float().mean()
                    lz_mean = out["logit_z_mean"].float() if "logit_z_mean" in out else lz_loss.detach()
                else:
                    ent_row, lz_loss, lz_mean = compute_arkos22_policy_metrics(
                        mb_logp,
                        out["raw_logits"],
                        own,
                        batch["counts"],
                        b_sz,
                        batch=batch,
                        model=model,
                        state=out.get("state"),
                        build_ent_scale=float(build_ent_scale),
                        decouple_build_cat=True,
                        intra_logit_z_weight=float(intra_logit_z_weight),
                        decouple_uow_ent=bool(decouple_uow_ent),
                    )
                ent_mean = ent_row.mean()
                if eff_pol_active:
                    total_loss = total_loss + pol_loss - float(ent_coef) * ent_mean
                    if float(logit_z_coef) > 0.0:
                        total_loss = total_loss + float(logit_z_coef) * lz_loss
                    if anchor_net is not None and float(anchor_kl_coef) > 0.0:
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                            if hasattr(anchor_net, "forward_policy_only"):
                                anc_logp = anchor_net.forward_policy_only(batch, pack_len=mb_pk)["logp"]
                            else:
                                anc_in = slice_v21_slab_to_legacy_batch(
                                    batch,
                                    enc_v20=bool(getattr(anchor_net, "enc_v20", False)),
                                    collect_history=bool(getattr(anchor_net, "use_v20_public_history", False)),
                                    include_priv=False,
                                )
                                anc_logp, _, _ = anchor_net.forward_act(anc_in, pack_len=mb_pk, need_value=False)
                        mb_anchor_kl = compute_ragged_kl_div(mb_logp, anc_logp.detach(), own, b_sz)
                        total_loss = total_loss + float(anchor_kl_coef) * mb_anchor_kl

            v_loss = zero_scalar
            m_loss = zero_scalar
            mb_val_sat = zero_scalar
            mb_aux_loss = zero_scalar
            mb_inc_loss = zero_scalar

            if do_val:
                if hasattr(model, "vrl_value_loss"):
                    v_loss, m_loss = model.vrl_value_loss(
                        out,
                        targets["ret_win"].float(),
                        targets["ret_mgn"].float(),
                        mask=td_v,
                    )
                else:
                    v_loss, m_loss = model.hl_gauss_loss(
                        out["val_logits"],
                        targets["ret_win"].float(),
                        out["mgn_logits"],
                        targets["ret_mgn"].float(),
                        mask=td_v,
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
                if (
                    float(inc_aux_world_coef) > 0.0
                    and "inc_aux_targets" in targets
                    and "inc_aux_weights" in targets
                    and out.get("aux_inc_world") is not None
                ):
                    mb_inc_loss, _, _ = _per_group_inc_aux_loss(
                        out["aux_inc_world"].float(), targets["inc_aux_targets"], targets["inc_aux_weights"]
                    )
                    total_loss = total_loss + float(inc_aux_world_coef) * mb_inc_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if freeze_policy or not pol_enc_params:
                gn_pol = zero_scalar
            else:
                gn_pol = torch.nn.utils.clip_grad_norm_(pol_enc_params, float(max_grad_norm))
            if do_val and val_only_params:
                gn_val = torch.nn.utils.clip_grad_norm_(val_only_params, float(max_grad_norm))
            else:
                gn_val = zero_scalar

            # Single coalesced Layer-1 NaN skip & Layer-3 catastrophic 4*target_kl rollback check
            fin_ok = torch.isfinite(total_loss.detach().float() + gn_pol.detach().float() + gn_val.detach().float())
            chk_kl = float(torch.where(fin_ok, mb_kl.detach().float(), inf_scalar).item())
            if not math.isfinite(chk_kl):
                optimizer.zero_grad(set_to_none=True)
                nan_skips += 1
                continue
            if float(target_kl) > 0.0 and eff_pol_active and theta_0 is not None and chk_kl > 4.0 * float(target_kl):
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

            do_v21_slice_boost = (
                (not freeze_policy)
                and hasattr(model, "snapshot_v21_slices")
                and hasattr(model, "apply_v21_slice_lr_boost")
                and (
                    abs(float(v21_slice_lr_mult) - 1.0) > 1e-6
                    or (float(v21_hex_lr_mult) > 1e-9 and abs(float(v21_slice_lr_mult) - float(v21_hex_lr_mult)) > 1e-6)
                )
            )
            prev_v21_slices = model.snapshot_v21_slices() if do_v21_slice_boost else None
            optimizer.step()
            if prev_v21_slices is not None:
                model.apply_v21_slice_lr_boost(
                    prev_v21_slices,
                    slice_lr_mult=float(v21_slice_lr_mult),
                    hex_lr_mult=float(v21_hex_lr_mult),
                )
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
                stat_acc[12].add_(mb_inc_loss.detach())
                st_t = out.get("state")
                if st_t is not None:
                    stat_acc[13].add_(st_t.detach().float().pow(2).mean().sqrt())
                rl_t = out.get("raw_logits")
                if rl_t is not None and rl_t.numel() > 0:
                    max_raw_logit_gpu = torch.maximum(max_raw_logit_gpu, rl_t.detach().float().abs().max())
                ct_t = out.get("card_tok")
                if ct_t is not None and ct_t.numel() > 0:
                    max_card_tok_gpu = torch.maximum(max_card_tok_gpu, ct_t.detach().float().abs().max())

            if float(target_kl) > 0.0 and eff_pol_active and win_kl_cnt >= kl_stride:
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
            and eff_pol_active
            and ep_kl_cnt > 0
            and (ep + 1 < int(epochs))
            and (ep_kl_sum / float(ep_kl_cnt)) > float(target_kl)
        ):
            kl_stopped = True
            break

    st_raw = stat_acc.cpu().numpy()
    max_rl_val = float(max_raw_logit_gpu.item())
    max_ct_val = float(max_card_tok_gpu.item())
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
        "loss_inc_aux": float(st_raw[12] / val_den),
        "state_rms": float(st_raw[13] / pol_den),
        "max_raw_logit": max_rl_val,
        "max_card_tok": max_ct_val,
        "kl_stopped": float(1.0 if kl_stopped else 0.0),
        "kl_abort": float(1.0 if kl_abort else 0.0),
    }
    if hasattr(model, "v21_health_stats"):
        ret_d.update(model.v21_health_stats())
    return ret_d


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


class _FallbackThreeGenOppAdapter:
    """Pure-PyTorch 3-generation (`v21`/`v20`/`v18`) opponent dispatcher used when `three_gen_opponents.py` is absent."""

    def __init__(self, device: torch.device, *, use_bf16: bool = True) -> None:
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self._opps: dict[int, tuple[Any, int]] = {}

    @staticmethod
    def _infer_enc_ver(model: Any) -> int:
        if hasattr(model, "forward_policy_only") or int(getattr(model, "encoder_version", 18)) == 21:
            return 21
        if bool(getattr(model, "enc_v20", False)):
            return 20
        return 18

    def register_model(self, opp_id: int, model: Any) -> int:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        ev = self._infer_enc_ver(model)
        self._opps[int(opp_id)] = (model, ev)
        return ev

    def register_opponent(self, opp_id: int, ckpt_path: str | Path, *, use_ema: bool = True) -> int:
        from python.ppo.model_v21_fp import is_v21_fp_checkpoint

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if is_v21_fp_checkpoint(raw) or str(raw.get("arch", "")) == "arkos22_es" or "v_rl_win_head.net.0.weight" in raw.get("model", {}):
            mdl, _ = load_arkos22_train_ckpt(ckpt_path, self.device, use_ema=use_ema)
        else:
            mdl, _ = load_ppo_checkpoint(ckpt_path, self.device, use_ema=use_ema)
        return self.register_model(opp_id, mdl)

    def sync_env_encoder_versions(self, vec_env: Any) -> None:
        if not hasattr(vec_env, "set_opp_encoder_version"):
            return
        for oid, (_mdl, ev) in self._opps.items():
            vec_env.set_opp_encoder_version(int(oid), int(ev))

    @torch.no_grad()
    def infer_opp_groups(
        self,
        opp_groups_list: list[dict[str, Any]],
        *,
        deterministic: bool = False,
    ) -> np.ndarray:
        total_o = sum(int(g.get("n_states", 0)) for g in opp_groups_list)
        if total_o <= 0:
            return np.empty((0,), dtype=np.int32)
        out_acts = np.zeros((total_o,), dtype=np.int32)
        cursor = 0
        is_cuda = self.device.type == "cuda"
        for grp in opp_groups_list:
            n_st = int(grp.get("n_states", 0))
            if n_st <= 0:
                continue
            oid = int(grp["opp_id"])
            entry = self._opps.get(oid)
            if entry is None:
                raise KeyError(f"Missing registered opponent model for opp_id={oid}")
            mdl, ev = entry
            gb = _to_device_nested_batch(grp["batch"], self.device)
            pk = int(gb.get("pack_len", 1))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)):
                if ev == 21:
                    pout = mdl.forward_policy_only(gb, pack_len=pk)
                    logp = pout["logp"].float()
                    owner = pout["owner"].long()
                    counts = gb["opt_slab"]["counts"].long() if "opt_slab" in gb else gb["counts"].long()
                else:
                    if "fp16_slab" in gb:
                        gb = slice_v21_slab_to_legacy_batch(
                            gb,
                            enc_v20=(ev == 20),
                            collect_history=bool(getattr(mdl, "use_v20_public_history", False)),
                            include_priv=False,
                        )
                    elif (not getattr(mdl, "enc_v20", False)) and "v20_global" in gb:
                        gb = slice_v20_batch_to_v18(gb)
                    logp, _, _ = mdl.forward_act(gb, pack_len=pk, need_value=False)
                    owner = gb["owner"].long()
                    counts = gb["counts"].long()
            act_gpu, _, _ = sample_gumbel_max(logp, owner, counts, greedy=deterministic)
            out_acts[cursor : cursor + n_st] = act_gpu.cpu().numpy().astype(np.int32, copy=False)
            cursor += n_st
        return out_acts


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
            f"[A22 ROLLOUT CUDA-GRAPH] OFF (device={device.type}, rollout_cuda_graph={mode_l}, is_rocm={is_rocm_dev})",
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
            f"[A22 ROLLOUT CUDA-GRAPH] ACTIVE (backend={'hip_graph' if is_rocm_dev else 'cuda_graph'}, "
            f"allow_rocm={allow_rocm_cg}, bf16={use_bf16}, capture_value_graph={bool(capture_value_graph)})",
            flush=True,
        )
        return runner, allow_rocm_cg
    except Exception as exc:
        print(
            f"[A22 ROLLOUT CUDA-GRAPH ERROR] Failed to initialize Arkos22GraphRunner "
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
    """Construct `ThreeGenOpponentPool` passing exact fast-inference & CUDA/HIP Graph kwargs when supported."""
    from python.ppo.three_gen_opponents import ThreeGenOpponentPool

    sig = inspect.signature(ThreeGenOpponentPool.__init__).parameters
    kwargs: dict[str, Any] = {"device": device, "bf16": bool(bf16)}
    if "fast_inference" in sig:
        kwargs["fast_inference"] = bool(fast_inference)
    if "use_cuda_graph" in sig:
        kwargs["use_cuda_graph"] = bool(use_cuda_graph)
    elif use_cuda_graph and device.type == "cuda":
        print(
            "[A22 OPP-POOL WARN] ThreeGenOpponentPool does not yet accept use_cuda_graph; running eager opponents.",
            flush=True,
        )
    if "allow_rocm" in sig:
        kwargs["allow_rocm"] = bool(allow_rocm)
    return ThreeGenOpponentPool(**kwargs)


def read_graph_runner_stats(runner: Any | None) -> tuple[int, int]:
    """Return `(hits, fallbacks)` from `Arkos22GraphRunner` (or compatible runner)."""
    if runner is None:
        return 0, 0
    if hasattr(runner, "stats"):
        st = runner.stats()
        return int(st.get("hits", st.get("graph_hits", 0))), int(st.get("fallbacks", st.get("eager_fallbacks", 0)))
    return int(getattr(runner, "graph_hits", 0)), int(getattr(runner, "eager_fallbacks", 0))


def read_opp_pool_graph_stats(opp_pool: Any | None) -> tuple[int, int]:
    """Return `(opp_cg_hits, opp_cg_fb)` from `ThreeGenOpponentPool.graph_stats()`."""
    if opp_pool is None or not hasattr(opp_pool, "graph_stats"):
        return 0, 0
    st = opp_pool.graph_stats()
    return int(st.get("hits", st.get("graph_hits", 0))), int(st.get("fallbacks", st.get("eager_fallbacks", 0)))


class PipelinedV21PpoCollector:
    """Native `enc_v21` 3-slab Rust `PpoVecEnv` collector for `Arkos22ESNet` PPO & DAgger training.

    Binds directly to `PpoVecEnv(enc_v21=True, ...)`'s `encode_initial_v21` / `step_and_encode_v21` /
    `encode_all_for_bootstrap_v21` API, `ThreeGenOpponentPool` (v21/v20/v18 opponents), optional
    `Arkos22GraphRunner`, true 2-pool async ping-pong overlap (`0.00e+00` bit-identical to sync),
    and `SearchRgscSeedPool` injection.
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
        collect_inc_aux: bool = True,
        rgsc_restart_prob: float = 0.0,
        rgsc_min_turn: int = 12,
        rgsc_max_turn: int = 30,
        rgsc_max_buf: int = 16384,
        rgsc_selfplay_only: bool = True,
        search_rgsc_prob: float = 0.0,
        search_rgsc_min_turn: int = 10,
        search_rgsc_max_turn: int = 28,
        search_rgsc_max_buf: int = 8192,
        async_overlap: bool = True,
    ) -> None:
        assert num_pools in (1, 2), f"num_pools must be 1 or 2, got {num_pools}"
        self.num_pools = int(num_pools)
        self.envs_per_pool = int(envs_per_pool)
        self.total_envs = self.num_pools * self.envs_per_pool
        self.privileged = bool(privileged)
        self.pool_fraction = float(pool_fraction)
        self.device = device
        self.map_pool = list(map_pool) if map_pool else ["map0"]
        self.map_weights = list(map_weights) if map_weights else []
        self.asym_selfplay_prob = float(asym_selfplay_prob)
        self.asym_excluded_maps = list(asym_excluded_maps) if asym_excluded_maps else []
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        self.rgsc_restart_prob = float(rgsc_restart_prob)
        self.rgsc_min_turn = int(rgsc_min_turn)
        self.rgsc_max_turn = int(rgsc_max_turn)
        self.rgsc_max_buf = max(1, int(rgsc_max_buf))
        self.rgsc_selfplay_only = bool(rgsc_selfplay_only)
        self.search_rgsc_prob = assert_valid_search_rgsc_prob(float(search_rgsc_prob))
        self.search_rgsc_min_turn = int(search_rgsc_min_turn)
        self.search_rgsc_max_turn = int(search_rgsc_max_turn)
        self.search_rgsc_max_buf = max(1, int(search_rgsc_max_buf))
        self.async_overlap = bool(async_overlap and self.num_pools >= 2)
        self._step_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="v21_pool_step")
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
        srgsc_buf_pp = max(1, self.search_rgsc_max_buf // max(1, self.num_pools))
        self._search_rgsc_buf_per_pool: int = int(srgsc_buf_pp)
        self.search_rgsc_refills: int = 0
        self._search_rgsc_pool_refills: list[int] = [0] * self.num_pools
        self.search_rgsc_refill_pushed: int = 0

        def _make_v21_pool(p_idx: int) -> Any:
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
                rgsc_restart_prob=self.rgsc_restart_prob,
                rgsc_min_turn=self.rgsc_min_turn,
                rgsc_max_turn=self.rgsc_max_turn,
                rgsc_max_buf=rgsc_buf_pp,
                rgsc_selfplay_only=self.rgsc_selfplay_only,
                collect_history=True,
                enc_v20=False,
                enc_v21=True,
                search_rgsc_prob=self.search_rgsc_prob,
                search_rgsc_min_turn=self.search_rgsc_min_turn,
                search_rgsc_max_turn=self.search_rgsc_max_turn,
                search_rgsc_max_buf=srgsc_buf_pp,
            )

        self.pools = [_make_v21_pool(p) for p in range(self.num_pools)]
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
        """Mirror Rust `compute_group_modes` integer slot counts so sub-slot anneal jitter is a no-op."""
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

    def set_search_rgsc_prob(self, prob: float) -> None:
        self.search_rgsc_prob = assert_valid_search_rgsc_prob(float(prob))
        for pool in self.pools:
            if hasattr(pool, "set_search_rgsc_prob"):
                pool.set_search_rgsc_prob(self.search_rgsc_prob)

    def inject_search_rgsc_pool(
        self,
        seed_pool: SearchRgscSeedPool,
        *,
        prob: float | None = None,
        max_seeds: int | None = None,
        base_seed: int | None = None,
    ) -> int:
        eff_prob = self.search_rgsc_prob if prob is None else assert_valid_search_rgsc_prob(float(prob))
        self.search_rgsc_prob = eff_prob
        cap_pp = max(1, int(self._search_rgsc_buf_per_pool))
        per_pool_max = (
            min(cap_pp, max(1, int(max_seeds) // max(1, self.num_pools)))
            if max_seeds is not None
            else min(len(seed_pool), cap_pp)
        )
        pushed = 0
        for p_idx, pool in enumerate(self.pools):
            shuf = (
                ((int(base_seed) + p_idx * 1009) & 0x7FFF_FFFF_FFFF_FFFF)
                if base_seed is not None
                else None
            )
            pushed += int(
                seed_pool.inject_into_ppo_env(
                    pool,
                    prob=eff_prob,
                    max_seeds=per_pool_max,
                    shuffle_seed=shuf,
                )
            )
        return pushed

    def refill_search_rgsc_if_low(
        self,
        seed_pool: SearchRgscSeedPool | None,
        *,
        prob: float | None = None,
        watermark: int | None = None,
        base_seed: int = 0,
    ) -> tuple[int, int]:
        """Per-pool low-watermark auto-refill preventing TTL=1 Search-RGSC buffer starvation.

        Strictly gated on `eff_prob > 0.0` and non-empty `seed_pool` (`0.00e+00` zero-touch no-op
        whenever `search_rgsc_prob == 0.0` or `seed_pool is None`).
        """
        eff_prob = self.search_rgsc_prob if prob is None else assert_valid_search_rgsc_prob(float(prob))
        if seed_pool is None or eff_prob <= 0.0 or len(seed_pool) == 0 or not self._has_rgsc:
            return 0, 0
        pool_n = len(seed_pool)
        cap_pp = max(1, int(self._search_rgsc_buf_per_pool))
        if watermark is None:
            eff_wm = _default_search_rgsc_watermark(pool_n, cap_pp)
        else:
            eff_wm = max(1, min(int(watermark), pool_n, cap_pp))
        per_pool_max = min(pool_n, cap_pp)
        refills_now = 0
        pushed_now = 0
        for p_idx, pool in enumerate(self.pools):
            st = pool.rgsc_stats()
            cur_len = int(st.get("search_rgsc_buf_len", 0))
            if cur_len < eff_wm:
                refill_idx = self._search_rgsc_pool_refills[p_idx] + 1
                refill_seed = (int(base_seed) + p_idx * 1009 + refill_idx * 10007) & 0x7FFF_FFFF_FFFF_FFFF
                n_p = int(
                    seed_pool.inject_into_ppo_env(
                        pool,
                        prob=eff_prob,
                        max_seeds=per_pool_max,
                        shuffle_seed=refill_seed,
                    )
                )
                if n_p <= 0:
                    raise RuntimeError(
                        f"Search-RGSC auto-refill pushed 0 seeds into pool {p_idx} "
                        f"(cur_len={cur_len}, watermark={eff_wm}, pool_n={pool_n})!"
                    )
                self._search_rgsc_pool_refills[p_idx] = refill_idx
                self.search_rgsc_refills += 1
                self.search_rgsc_refill_pushed += n_p
                refills_now += 1
                pushed_now += n_p
        return refills_now, pushed_now

    def drain_audits(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pool in self.pools:
            out.extend(pool.drain_completed_audits())
        return out

    def rgsc_stats(self) -> dict[str, Any]:
        if not self._has_rgsc:
            return {
                "enabled": False,
                "restart_prob": 0.0,
                "restarts": 0,
                "search_rgsc_prob": float(self.search_rgsc_prob),
                "search_rgsc_buf_len": 0,
                "search_rgsc_pushed": 0,
                "search_rgsc_restarts": 0,
                "search_rgsc_refills": int(self.search_rgsc_refills),
            }
        prb_len = pushed = popped = det_skipped = restarts = turn0_resets = 0
        srgsc_buf = srgsc_pushed = srgsc_restarts = 0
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
            srgsc_buf += int(st.get("search_rgsc_buf_len", 0))
            srgsc_pushed += int(st.get("search_rgsc_pushed", 0))
            srgsc_restarts += int(st.get("search_rgsc_restarts", 0))
        return {
            "enabled": bool(self.rgsc_restart_prob > 0.0 or self.search_rgsc_prob > 0.0),
            "restart_prob": float(self.rgsc_restart_prob),
            "prb_len": prb_len,
            "pushed": pushed,
            "popped": popped,
            "det_skipped_rng": det_skipped,
            "restarts": restarts,
            "turn0_resets": turn0_resets,
            "mean_restart_turn": (rst_turn_num / float(restarts)) if restarts > 0 else 0.0,
            "search_rgsc_prob": float(self.search_rgsc_prob),
            "search_rgsc_buf_len": srgsc_buf,
            "search_rgsc_pushed": srgsc_pushed,
            "search_rgsc_restarts": srgsc_restarts,
            "search_rgsc_refills": int(self.search_rgsc_refills),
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
            if hasattr(rollout_graph_runner, "forward_rollout_v21"):
                out = rollout_graph_runner.forward_rollout_v21(
                    gpu_view,
                    pack_len=pk,
                    value_head=value_head,
                    need_value=need_value,
                    device=device,
                )
                if isinstance(out, dict):
                    return (
                        out["logp"].float(),
                        (out["v_win"].float() if out.get("v_win") is not None else None),
                        (out["v_mgn"].float() if out.get("v_mgn") is not None else None),
                    )
                return out
            if need_value and "priv_slab" in gpu_view and hasattr(rollout_graph_runner, "forward_joint_pqv"):
                out = rollout_graph_runner.forward_joint_pqv(gpu_view, value_head=value_head, device=device)
                return out["logp"].float(), out["v_win"].float(), out["v_mgn"].float()
            if hasattr(rollout_graph_runner, "forward_policy_only"):
                out = rollout_graph_runner.forward_policy_only(gpu_view, device=device)
                return out["logp"].float(), None, None
            if hasattr(rollout_graph_runner, "forward_act"):
                return rollout_graph_runner.forward_act(gpu_view, pack_len=pk, need_value=need_value)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            if hasattr(learner_net, "forward_act_v21"):
                return learner_net.forward_act_v21(gpu_view, pack_len=pk, need_value=need_value, value_head=value_head)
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
                            l_slab, opp_groups, meta = self.states[p]
                            n_l = int(l_slab.get("batch_size", 0))
                            if n_l > 0:
                                gpu_v = _to_device_nested_batch(l_slab, self.device)
                                if hasattr(learner_net, "set_step_context") and "episode_id" in meta:
                                    learner_net.set_step_context(meta["episode_id"][:n_l])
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

    @torch.no_grad()
    def collect_rollout(
        self,
        rollout_buf: V21GpuRolloutBuffer,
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
        collect_inc_aux: bool = True,
        inc_aux_boot_weight: float = 0.0,
        inc_aux_target_net: Any | None = None,
        rollout_graph_runner: Any | None = None,
        value_head: str = "rl",
    ) -> dict[str, Any]:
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
                if hasattr(learner_net, "set_step_context") and "episode_id" in meta:
                    learner_net.set_step_context(meta["episode_id"][:n_l])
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
                if (collect_aux or collect_inc_aux) and step_meta.get("final_aux"):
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
                if (
                    self._pool_fracs[p] > 0.0
                    or had_opp
                    or (hasattr(self.pools[p], "has_vs_opponent_slots") and self.pools[p].has_vs_opponent_slots())
                ):
                    g_slots = l_slots + slot_off
                    ended = (d_arr[:n_l] != 0) | (tr_arr[:n_l] != 0)
                    last_learner_idx[g_slots] = np.where(ended, -1, np.arange(s0, s1, dtype=np.int32))
                    last_learner_ep[g_slots] = rollout_buf.episode_id_cpu[s0:s1]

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

        # Bootstrap V(S_T) across all pools (overlapping Rust encode on pool 1 with GPU eval on pool 0)
        boot_v_win = np.zeros(self.total_envs, dtype=np.float32)
        boot_v_mgn = np.zeros(self.total_envs, dtype=np.float32)
        boot_actor = np.zeros(self.total_envs, dtype=np.uint8)
        boot_is_turn = np.zeros(self.total_envs, dtype=np.uint8)
        boot_crossed_opp = np.zeros(self.total_envs, dtype=np.uint8)
        boot_ep = np.zeros(self.total_envs, dtype=np.uint64)
        do_aux_boot = bool(collect_aux and float(aux_boot_weight) > 0.0)
        do_inc_boot = bool(collect_inc_aux and float(inc_aux_boot_weight) > 0.0)
        need_boot_turn = do_aux_boot or do_inc_boot
        boot_turn = np.zeros(self.total_envs, dtype=np.int16) if need_boot_turn else None
        boot_aux_bin = np.zeros((self.total_envs, 16), dtype=np.float32) if do_aux_boot else None
        boot_inc_aux = np.zeros((self.total_envs, INC_AUX_DIM), dtype=np.float32) if do_inc_boot else None
        boot_cur_stats = np.zeros((self.total_envs, 6), dtype=np.int16) if do_inc_boot else None
        boot_in_break_p2 = np.zeros(self.total_envs, dtype=np.uint8) if do_inc_boot else None
        use_boot_cg = bool(
            rollout_graph_runner is not None
            and (not do_aux_boot)
            and (not do_inc_boot)
            and bool(getattr(rollout_graph_runner, "capture_value_graph", False))
            and hasattr(rollout_graph_runner, "forward_value_only")
            and not hasattr(learner_net, "forward_value_v21")
        )

        boot_futs: list[Future[Any]] | None = (
            [self._step_executor.submit(self.pools[p].encode_all_for_bootstrap_v21) for p in range(self.num_pools)]
            if (use_async and self._step_executor is not None)
            else None
        )
        for p in range(self.num_pools):
            off = p * self.envs_per_pool
            b_slab, b_meta = (
                boot_futs[p].result() if boot_futs is not None else self.pools[p].encode_all_for_bootstrap_v21()
            )
            b_n = int(b_slab.get("batch_size", self.envs_per_pool))
            gb = _to_device_nested_batch(b_slab, self.device)
            pk_b = int(gb.get("pack_len", 1))
            if hasattr(learner_net, "set_bootstrap_context") and "episode_id" in b_meta:
                learner_net.set_bootstrap_context(b_meta["episode_id"][:b_n])
            if use_boot_cg:
                vout = rollout_graph_runner.forward_value_only(gb, value_head=value_head, device=self.device)
                abin = None
                ainc = None
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    if hasattr(learner_net, "forward_value_v21"):
                        vout = learner_net.forward_value_v21(gb, pack_len=pk_b, value_head=value_head)
                    else:
                        vout = learner_net.forward_value_only(gb, pack_len=pk_b, value_head=value_head)
                    abin = vout.get("aux_binary")
                    ainc = vout.get("aux_inc_world")
                    if (
                        do_aux_boot
                        and do_inc_boot
                        and aux_target_net is not None
                        and inc_aux_target_net is aux_target_net
                    ):
                        tgt_vout = aux_target_net.forward_value_only(gb, pack_len=pk_b, value_head=value_head)
                        abin = tgt_vout.get("aux_binary")
                        ainc = tgt_vout.get("aux_inc_world")
                    else:
                        if do_aux_boot and aux_target_net is not None:
                            abin = aux_target_net.forward_value_only(gb, pack_len=pk_b, value_head=value_head).get("aux_binary")
                        if do_inc_boot and inc_aux_target_net is not None:
                            ainc = inc_aux_target_net.forward_value_only(gb, pack_len=pk_b, value_head=value_head).get("aux_inc_world")
            boot_v_win[off : off + b_n] = vout["v_win"].float().cpu().numpy()
            boot_v_mgn[off : off + b_n] = vout["v_mgn"].float().cpu().numpy()
            boot_actor[off : off + b_n] = np.asarray(b_meta["actor"], dtype=np.uint8)
            boot_is_turn[off : off + b_n] = np.asarray(b_meta["is_turn"], dtype=np.uint8)
            boot_crossed_opp[off : off + b_n] = np.asarray(b_meta["crossed_opp_turn"], dtype=np.uint8)
            boot_ep[off : off + b_n] = np.asarray(b_meta["episode_id"], dtype=np.uint64)
            if boot_turn is not None:
                boot_turn[off : off + b_n] = np.asarray(b_meta["turn_number"], dtype=np.int16)
            if do_aux_boot and abin is not None and boot_aux_bin is not None:
                # Arkos22ESNet.aux_binary returns raw logits; convert to probabilities in (0, 1) for gae.py!
                boot_aux_bin[off : off + b_n] = torch.sigmoid(abin.float()).cpu().numpy()
            if do_inc_boot and ainc is not None:
                assert boot_inc_aux is not None and boot_cur_stats is not None and boot_in_break_p2 is not None
                boot_inc_aux[off : off + b_n] = ainc.float().cpu().numpy()
                boot_cur_stats[off : off + b_n] = np.asarray(b_meta["boot_cur_stats"], dtype=np.int16)
                boot_in_break_p2[off : off + b_n] = np.asarray(b_meta["boot_in_break_phase2"], dtype=np.uint8)

        n_tot = rollout_buf.cur_steps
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
            turn_number=rollout_buf.turn_number_cpu[:n_tot] if (collect_aux or collect_inc_aux) else None,
            final_aux_by_idx=rollout_buf.final_aux_by_idx if (collect_aux or collect_inc_aux) else None,
            boot_turn_number=boot_turn,
            boot_aux_scalars=None,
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
            val_sat_frac = float((np.abs(vw_v) >= 0.80).mean())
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
            "ev_win": ev_win,
            "ev_mgn": ev_mgn,
            "val_sat_frac": val_sat_frac,
            "aux_cov": float((gae_res.aux_valid > 0.0).mean()) if gae_res.aux_valid is not None else 0.0,
        }


class V21MixedOpponentScheduler:
    """Coexisting Stratified PFSP (`opp_id=1`) + Annealed External Opponents (`opp_id>=2`) for `ThreeGenOpponentPool`.

    Route-1 parity contract:
      - `opp_id=1` is ALWAYS reserved for `StratifiedPFSPLeague` (NEVER overwritten by external opponents!).
      - `opp_id=2,3,...` hold heterogeneous frozen opponents (`v21`/`v20`/`v18`) with independent
        `ext_start_decisions`, linear anneal (`ext_anneal_start_m -> ext_anneal_end_m`), and optional
        WR-gated auto-retirement (`ext_retire_wr`, `ext_retire_min_games`).
      - Records exact per-group rolling & cumulative WR plus exact `opp_snap_id` attribution into `league`.
    """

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
            ls = int(g.get("learner_seat", 0))
            w = g.get("winners", [])
            y = 0.5 if len(w) > 1 else (1.0 if ls in w else 0.0)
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
                            f"[A22 EXT-OPP RETIRED] opp_id={oid} ({self.group_labels[oid]}) "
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
    if hasattr(opp_pool, "_opps") and 1 in opp_pool._opps:
        mdl, _ = opp_pool._opps[1]
        if hasattr(mdl, "disable_fast_inference"):
            mdl.disable_fast_inference()
        chosen = league.sample_and_load_opponent(mdl, device)
        mdl.eval()
        return chosen
    return None


def run_arkos22_ppo_main(
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    run_dir: Path,
) -> None:
    """End-to-end native `enc_v21` (`arkos22_es` or `v21_fp`) PPO loop with Critic-Only Warmup, 3-gen opp pool & Search-RGSC."""
    _, search_rgsc_prob = assert_valid_combined_rgsc_probs(
        float(args.rgsc_restart_prob), float(args.search_rgsc_prob), max_total=0.35
    )
    is_v21_fp_arch = str(getattr(args, "arch", "arkos22_es")) == "v21_fp"
    default_vgs = 0.50 if is_v21_fp_arch else 0.08
    native_vgs = float(args.val_enc_grad_scale) if float(args.val_enc_grad_scale) >= 0.0 else default_vgs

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

    _v21_ema_fast_pfx: tuple[str, ...] = ()
    _v21_ema_fast_slices: tuple[tuple[str, tuple[slice, ...]], ...] = ()
    if is_v21_fp_arch:
        from python.ppo.model_ppo import MAP_DYN_V20, OPT_NUMBERS_V20, SET_EXTRA_V20
        from python.ppo.model_v21_fp import (
            V21_FP_SIDE_PREFIXES,
            V21_MAP_DYN,
            V21_OPT_NUMBERS,
            V21_SET_EXTRA,
            build_v21_fp_optimizer,
            graft_v21_fp_from_checkpoint,
            is_v21_fp_checkpoint,
            load_v21_fp_checkpoint,
        )

        _v21_ema_fast_pfx = tuple(f"{pfx}." for pfx in V21_FP_SIDE_PREFIXES)
        _v21_ema_fast_slices = (
            ("card_context.weight", (slice(None), slice(SET_EXTRA_V20, V21_SET_EXTRA))),
            ("map_cell.weight", (slice(None), slice(MAP_DYN_V20, V21_MAP_DYN))),
            ("opt_dense.weight", (slice(None), slice(OPT_NUMBERS_V20, V21_OPT_NUMBERS))),
        )

    need_dynamic_board = len(map_pool) > 1 or (len(map_pool) == 1 and map_pool[0].lower() != "map0")

    def _ensure_v21_fp_board_mode(net_obj: Any) -> None:
        if need_dynamic_board and hasattr(net_obj, "fixed_board_id"):
            net_obj.fixed_board_id = None
            if isinstance(getattr(net_obj, "cfg", None), dict):
                net_obj.cfg["fixed_board_id"] = None
            if isinstance(getattr(net_obj, "base_ppo_cfg", None), dict):
                net_obj.base_ppo_cfg["fixed_board_id"] = None

    ckpt_raw: dict[str, Any] | None = None
    resume_meta: dict[str, Any] = {}
    total_dec = 0
    update_idx = 0
    if args.resume:
        model, meta, ckpt_raw = load_arkos22_train_ckpt(args.resume, device, use_ema=False, return_raw=True)
        if is_v21_fp_arch and not _is_v21_fp_model(model):
            raise ValueError(f"--arch v21_fp --resume {args.resume} loaded non-v21_fp checkpoint ({type(model).__name__})!")
        if (not is_v21_fp_arch) and _is_v21_fp_model(model):
            raise ValueError(f"--arch arkos22_es --resume {args.resume} loaded a v21_fp checkpoint; pass --arch v21_fp!")
        if any(a == "--vrl-head-type" or a.startswith("--vrl-head-type=") for a in sys.argv):
            req_vrl_ht = str(getattr(args, "vrl_head_type", "hl_gauss")).strip().lower()
            ckpt_vrl_ht = _get_v21_vrl_head_type(model).strip().lower()
            if req_vrl_ht != ckpt_vrl_ht:
                raise ValueError(
                    f"--resume checkpoint {args.resume} has vrl_head_type={ckpt_vrl_ht!r}, "
                    f"conflicting with explicit --vrl-head-type={req_vrl_ht!r}"
                )
        resume_meta = dict(meta)
        _set_v21_val_enc_grad_scale(model, native_vgs)
        if _is_v21_fp_model(model):
            _ensure_v21_fp_board_mode(model)
        ema = ModelEMA(
            model,
            decay=float(args.ema_decay),
            extra_fast_prefixes=_v21_ema_fast_pfx,
            extra_fast_slices=_v21_ema_fast_slices,
        )
        ema_sd = ckpt_raw.get("ema_model") if ckpt_raw.get("ema_model") is not None else ckpt_raw.get("ema")
        if ema_sd is not None:
            ema.ema.load_state_dict(ema_sd, strict=True)
            ema.updates = int(ckpt_raw.get("ema_updates", 0))
            if "ema_slice_updates" in ckpt_raw:
                ema.slice_updates = int(ckpt_raw["ema_slice_updates"])
            elif "ema_slice_updates" in resume_meta:
                ema.slice_updates = int(resume_meta["ema_slice_updates"])
        if _is_v21_fp_model(ema.ema):
            _ensure_v21_fp_board_mode(ema.ema)
        total_dec = int(meta.get("total_decisions", 0))
        update_idx = int(meta.get("update", 0))
    elif args.init_from:
        if is_v21_fp_arch:
            if is_v21_fp_checkpoint(args.init_from):
                model, init_meta = load_v21_fp_checkpoint(
                    args.init_from, device, use_ema=True, strict_v21_inputs=True
                )
                init_tag = "LOAD-V21FP"
            else:
                model, init_meta = graft_v21_fp_from_checkpoint(
                    args.init_from,
                    device,
                    use_ema=True,
                    extra_pol_blocks=int(getattr(args, "extra_pol_blocks", 0)),
                    strict_v21_inputs=True,
                )
                init_tag = "GRAFT-FROM-V20"
            model.ban_upgrade_word_id = -1
            model.ban_upgrade_card = ""
            _set_v21_val_enc_grad_scale(model, native_vgs)
            _ensure_v21_fp_board_mode(model)
            ema_init_u = int(args.ema_init_updates) if int(args.ema_init_updates) >= 0 else 1000
            ema = ModelEMA(
                model,
                decay=float(args.ema_decay),
                init_updates=ema_init_u,
                extra_fast_prefixes=_v21_ema_fast_pfx,
                extra_fast_slices=_v21_ema_fast_slices,
            )
            _ensure_v21_fp_board_mode(ema.ema)
            if not bool(getattr(args, "no_refresh_static_tables", False)):
                ref_m = model.refresh_static_tables_from_oracle()
                ema.ema.refresh_static_tables_from_oracle()
                print(
                    f"[V21-FP STATIC-TABLES REFRESH] cards={ref_m['changed_card_ids']} "
                    f"({ref_m['card_elems_changed']} elems) | boards={ref_m['changed_boards']} "
                    f"({ref_m['board_elems_changed']} elems) | oracle={ref_m['oracle_encode_file']}",
                    flush=True,
                )
            print(
                f"[V21-FP {init_tag}] Loaded {args.init_from} (preset={_get_v21_arch_preset(model)}, "
                f"extra_pol_blocks={int(model.extra_pol_blocks)}, vrl_head=mse, "
                f"src_dec={int(init_meta.get('total_decisions', 0)):,}) -> reset dec=0, vgs={native_vgs:.3f}, "
                f"side_lr={float(args.v21_side_lr_mult):.1f}x, slice_lr={float(args.v21_slice_lr_mult):.1f}x, "
                f"hex_lr={float(args.v21_hex_lr_mult):.2f}x",
                flush=True,
            )
        else:
            target_vrl_ht = str(getattr(args, "vrl_head_type", "hl_gauss")).strip().lower()
            model, init_meta, skipped_vrl_keys = load_arkos22_init_from_ckpt(
                args.init_from,
                device,
                target_vrl_head_type=target_vrl_ht,
                val_enc_grad_scale=native_vgs,
                use_ema=True,
            )
            ema_init_u = int(args.ema_init_updates) if int(args.ema_init_updates) >= 0 else 1000
            ema = ModelEMA(model, decay=float(args.ema_decay), init_updates=ema_init_u)
            if skipped_vrl_keys:
                src_ht = str(init_meta.get("vrl_head_type", "hl_gauss"))
                print(
                    f"[A22 INIT-FROM MIGRATE] Loaded {args.init_from} (preset={init_meta.get('arch_preset', 'unknown')}, "
                    f"src_dec={int(init_meta.get('total_decisions', 0)):,}): migrated v_rl head {src_ht} -> {target_vrl_ht} "
                    f"(exact-loaded {len(model.state_dict()) - len(skipped_vrl_keys)}/{len(model.state_dict())} keys, "
                    f"cleanly re-initialized {len(skipped_vrl_keys)} v_rl_{{win,mgn}}_head.* keys) -> reset dec=0, vgs={native_vgs:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[A22 INIT-FROM] Loaded {args.init_from} (preset={init_meta.get('arch_preset', 'unknown')}, "
                    f"vrl_head={model.cfg.vrl_head_type}, src_dec={int(init_meta.get('total_decisions', 0)):,}) "
                    f"-> reset dec=0, vgs={native_vgs:.3f}",
                    flush=True,
                )
    else:
        if is_v21_fp_arch:
            raise ValueError(
                "--arch v21_fp requires --init-from <v20_checkpoint> (or --resume <v21_fp_checkpoint>); "
                "FastArkNovaV21FPNet is a zero-init function-preserving graft of a v20 base!"
            )
        model = build_arkos22_es_model(
            args.arch_preset,
            val_enc_grad_scale=native_vgs,
            strict_v21_inputs=True,
            vrl_head_type=str(getattr(args, "vrl_head_type", "hl_gauss")),
        ).to(device)
        ema_init_u = max(0, int(args.ema_init_updates)) if int(args.ema_init_updates) >= 0 else 0
        ema = ModelEMA(model, decay=float(args.ema_decay), init_updates=ema_init_u)

    if _is_v21_fp_model(model):
        from python.ppo.model_v21_fp import build_v21_fp_optimizer as _build_v21_opt

        optimizer, use_fused_adam = _build_v21_opt(
            model,
            lr=float(args.lr),
            v21_side_lr_mult=float(getattr(args, "v21_side_lr_mult", 15.0)),
            hex_lr_mult=float(getattr(args, "v21_hex_lr_mult", 0.35)),
            val_lr_mult=float(args.val_lr_mult),
            weight_decay=float(args.weight_decay),
            fused_adam=bool(args.fused_adam),
            device=device,
        )
    else:
        optimizer, use_fused_adam = build_arkos22_ppo_optimizer(
            model,
            lr=float(args.lr),
            val_lr_mult=float(args.val_lr_mult),
            weight_decay=float(args.weight_decay),
            fused_adam=bool(args.fused_adam),
            device=device,
        )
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
                pg["fused"] = bool(use_fused_adam)
                pg["lr_mult"] = tgt_mult
                pg["weight_decay"] = tgt_wd
                if tgt_role is not None:
                    pg["role"] = tgt_role
                if tgt_tag is not None:
                    pg["group_tag"] = tgt_tag
            for st in optimizer.state.values():
                if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor):
                    if use_fused_adam and not st["step"].is_cuda:
                        st["step"] = st["step"].to(device)
                    elif (not use_fused_adam) and st["step"].is_cuda:
                        st["step"] = st["step"].cpu()
        except ValueError as exc:
            print(f"[A22 RESUME WARN] Optimizer state mismatch ({exc}); starting fresh AdamW.", flush=True)
    ckpt_raw = None

    anchor_net: Any | None = None
    if args.anchor_ckpt.strip() and float(args.anchor_kl_start) > 0.0:
        try:
            anchor_net, _ = load_arkos22_train_ckpt(args.anchor_ckpt.strip(), device, use_ema=True)
        except Exception:
            if is_v21_fp_arch:
                from python.ppo.model_v21_fp import graft_v21_fp_from_checkpoint as _graft_anc

                anchor_net, _ = _graft_anc(
                    args.anchor_ckpt.strip(), device, use_ema=True, extra_pol_blocks=0, strict_v21_inputs=True
                )
                _ensure_v21_fp_board_mode(anchor_net)
            else:
                anchor_net, _ = load_ppo_checkpoint(args.anchor_ckpt.strip(), device, use_ema=True)
        anchor_net.eval()
        for p in anchor_net.parameters():
            p.requires_grad_(False)

    # Learner Rollout CUDA/HIP Graph (initialized BEFORE opponent pool so opponent graphs mirror policy cleanly)
    rollout_cg_runner, allow_rocm_cg = build_arkos22_rollout_graph_runner(
        model,
        device=device,
        use_bf16=use_bf16,
        mode=str(args.rollout_cuda_graph),
        capture_value_graph=True,
    )

    # Coexisting Stratified PFSP (`opp_id=1`) + 3-Generation External Opponents (`opp_id>=2`)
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
    v21_opp_sched: V21MixedOpponentScheduler | None = None
    opp_pool: Any | None = None
    if use_pfsp or e_ckpts:
        v21_opp_sched = V21MixedOpponentScheduler(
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
            v21_opp_sched.load_state_dict(resume_meta.get("mixed_opp_state"))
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
            opp_pool.register_model(1, pfsp_shell, name="pfsp_v21", expected_version=21)
        for idx_e, c_path in enumerate(e_ckpts, start=2):
            opp_pool.register_opponent(idx_e, c_path, use_ema=True)

    league = StratifiedPFSPLeague(seed=int(args.seed) + 31)
    if args.resume and use_pfsp:
        def _a22_ema_m_key(p: Path) -> float:
            m = re.search(r"ema_([0-9]+(?:\.[0-9]+)?)M\.pt$", p.name)
            return float(m.group(1)) if m else 0.0

        for mp in sorted(run_dir.glob("ema_*M.pt"), key=_a22_ema_m_key):
            try:
                m_net, m_meta = load_arkos22_train_ckpt(mp, torch.device("cpu"), use_ema=True)
                league.add_ema_snapshot(m_net, int(m_meta.get("total_decisions", 0)), milestone=True)
            except Exception:
                pass
        league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
        n_restored = restore_league_meta(league, resume_meta.get("league_state"))
        if n_restored > 0:
            print(f"[A22 RESUME] Restored PFSP WR metadata for {n_restored}/{league.size} snapshots.", flush=True)
    elif use_pfsp and total_dec >= int(args.pool_start_decisions):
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
    init_groups = v21_opp_sched.compute_active_groups(total_dec, league.size) if v21_opp_sched is not None else []
    pfsp_rot_gen = 0
    pfsp_gen_to_snap: dict[int, int] = {}
    updates_since_rotate = 0

    max_steps = int(args.num_pools) * int(args.envs_per_pool) * int(args.horizon)
    rollout_buf = V21GpuRolloutBuffer(
        max_steps=max_steps,
        device=device,
        privileged=True,
        pack_len_align=int(args.pack_len_align),
        collect_inc_aux=True,
    )
    collector = PipelinedV21PpoCollector(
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
        collect_inc_aux=True,
        rgsc_restart_prob=float(args.rgsc_restart_prob),
        rgsc_min_turn=int(args.rgsc_min_turn),
        rgsc_max_turn=int(args.rgsc_max_turn),
        rgsc_max_buf=int(args.rgsc_max_buf),
        rgsc_selfplay_only=(not bool(args.no_rgsc_selfplay_only)),
        search_rgsc_prob=search_rgsc_prob,
        search_rgsc_min_turn=int(args.search_rgsc_min_turn),
        search_rgsc_max_turn=int(args.search_rgsc_max_turn),
        search_rgsc_max_buf=int(args.search_rgsc_max_buf),
        async_overlap=(not bool(getattr(args, "no_async_overlap", False))),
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

    # Optional clean Search-RGSC seed injection (rejects v7_turbo fail-closed!)
    search_rgsc_pool: SearchRgscSeedPool | None = None
    if args.search_rgsc_seeds.strip():
        search_rgsc_pool = SearchRgscSeedPool.load_jsonl(
            args.search_rgsc_seeds.strip(),
            min_turn=int(args.search_rgsc_min_turn),
            max_turn=int(args.search_rgsc_max_turn),
        )
        n_pushed = collector.inject_search_rgsc_pool(
            search_rgsc_pool,
            prob=search_rgsc_prob,
            base_seed=effective_env_seed,
        )
        print(
            f"[SEARCH-RGSC INIT] Loaded {len(search_rgsc_pool)} clean seeds from {args.search_rgsc_seeds.strip()} "
            f"-> pushed {n_pushed} across {collector.num_pools} pools (prob={search_rgsc_prob:.3f})",
            flush=True,
        )

    if int(args.stagger_rounds) > 0 and int(args.stagger_horizon) > 0:
        stag_s = collector.stagger_envs(
            model,
            opp_pool,
            rounds=int(args.stagger_rounds),
            horizon=int(args.stagger_horizon),
            use_bf16=use_bf16,
            rollout_graph_runner=rollout_cg_runner,
        )
        print(f"[A22 STAGGER] R={args.stagger_rounds}x{args.stagger_horizon} ({stag_s:.2f}s)", flush=True)
        if search_rgsc_pool is not None and search_rgsc_prob > 0.0:
            _rf_cnt, _rf_push = collector.refill_search_rgsc_if_low(
                search_rgsc_pool,
                prob=search_rgsc_prob,
                base_seed=effective_env_seed,
            )
            if _rf_cnt > 0:
                print(
                    f"[SEARCH-RGSC REFILL post-stagger] refills=+{_rf_cnt} (total={collector.search_rgsc_refills}) "
                    f"pushed=+{_rf_push}",
                    flush=True,
                )

    warmup_dec_target = max(0, int(args.critic_warmup_decisions))
    in_critic_warmup = bool(warmup_dec_target > 0 and total_dec < warmup_dec_target)
    pol_has_adam_state = any(
        (p in optimizer.state and len(optimizer.state[p]) > 0)
        for pg in optimizer.param_groups
        if pg.get("role") == "pol"
        for p in pg["params"]
    )
    had_critic_warmup = bool(
        warmup_dec_target > 0
        or bool(args.init_from)
        or bool(resume_meta.get("had_critic_warmup", False))
    )
    if args.resume and ("pol_unfreeze_update_idx" in resume_meta) and pol_has_adam_state:
        pol_unfreeze_update_idx = int(resume_meta["pol_unfreeze_update_idx"])
        pol_unfreeze_dec = int(resume_meta.get("pol_unfreeze_dec", 0))
    else:
        # Fresh run, --init-from, OR resuming a critic-only / optimizer-less checkpoint (e.g. ema_20M.pt):
        # re-arm post-unfreeze policy warmup & vgs ramp cleanly from current (update_idx, total_dec)!
        pol_unfreeze_update_idx = int(update_idx)
        pol_unfreeze_dec = int(total_dec)
    vgs_ramp_m = max(0.0, float(args.hl_critic_ramp_m))
    frozen_snap: dict[str, torch.Tensor] | None = None
    if in_critic_warmup:
        set_arkos22_critic_warmup_mode(model, True, native_vgs=native_vgs)
        frozen_snap = snapshot_arkos22_frozen_params(model)
        print(
            f"[A22 CRITIC WARMUP] Active for 0 -> {warmup_dec_target/1e6:.1f}M dec "
            f"(pol_lr=0.0, val_enc_grad_scale=0.0, strict 0.00e+00 drift guard)",
            flush=True,
        )
    else:
        init_vgs = 0.0 if (had_critic_warmup and vgs_ramp_m > 0.0 and total_dec <= pol_unfreeze_dec) else native_vgs
        set_arkos22_critic_warmup_mode(model, False, native_vgs=init_vgs)
        if args.resume and not pol_has_adam_state:
            print(
                f"[A22 POST-WARMUP REARM] Cold policy AdamW detected on --resume @ u={update_idx} ({total_dec/1e6:.2f}M) -> "
                f"armed {int(args.lr_warmup_updates)}-upd pol_lr warmup (start={float(args.lr)/max(1,int(args.lr_warmup_updates)):.2e}) "
                f"& {vgs_ramp_m:.1f}M vgs ramp (0->{native_vgs:.3f})",
                flush=True,
            )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[ARKOS22-PPO INIT] arch={_get_v21_arch_name(model)} preset={_get_v21_arch_preset(model)} vrl_head={_get_v21_vrl_head_type(model)} params={n_params:,} | "
        f"enc=v21 | maps={len(map_pool)} | envs={args.num_pools}x{args.envs_per_pool}x{args.horizon}={max_steps:,}/upd | "
        f"mb={args.minibatch_size} ep={args.epochs} lam={args.lam:.3f} gclip={args.max_grad_norm:.2f} vgs={native_vgs:.3f} "
        f"pfsp={args.pool_fraction:.2f}@{args.pool_start_decisions/1e6:.0f}M ext={sum(e_fracs):.2f}({len(e_ckpts)}) "
        f"anneal={args.ext_opp_anneal_start_m:.0f}->{args.ext_opp_anneal_end_m:.0f}M "
        f"aux_b={args.aux_boot_weight:.2f}/{args.inc_aux_boot_weight:.2f} asym={args.asym_selfplay_prob:.2f} "
        f"clutch={int(bool(args.clutch_turn_weighting))} anchor_kl={args.anchor_kl_start:.4f} "
        f"rgsc={args.rgsc_restart_prob:.2f} s_rgsc={search_rgsc_prob:.2f} fused={use_fused_adam}",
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
    metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    t_sess0 = time.perf_counter()
    dec_sess0 = total_dec
    audits_accum: list[dict[str, Any]] = []
    asym_activated = init_asym_prob > 0.0
    delayed_patched_accum = 0
    delayed_ignored_accum = 0
    _mile_step = max(1, int(round(float(args.pool_milestone_every_m) * 1e6)))
    _mile_base = max(int(total_dec), int(args.pool_start_decisions))
    next_mile_dec = ((_mile_base // _mile_step) + 1) * _mile_step

    try:
        while total_dec < int(args.total_decisions):
            if in_critic_warmup and total_dec >= warmup_dec_target:
                if frozen_snap is not None:
                    verify_arkos22_zero_frozen_drift(model, frozen_snap)
                    frozen_snap = None
                pol_unfreeze_update_idx = int(update_idx)
                pol_unfreeze_dec = int(total_dec)
                had_critic_warmup = True
                set_arkos22_critic_warmup_mode(model, False, native_vgs=(0.0 if vgs_ramp_m > 0.0 else native_vgs))
                in_critic_warmup = False
                print(
                    f"[A22 CRITIC WARMUP DONE] Verified 0.00e+00 policy/encoder drift @ u={update_idx} ({total_dec/1e6:.2f}M) -> "
                    f"unfroze policy w/ {int(args.lr_warmup_updates)}-upd pol_lr warmup "
                    f"(start={float(args.lr)/max(1,int(args.lr_warmup_updates)):.2e} -> {float(args.lr):.2e}) & "
                    f"vgs ramp 0->{native_vgs:.3f} over {vgs_ramp_m:.1f}M dec",
                    flush=True,
                )

            if (
                (not asym_activated)
                and float(args.asym_selfplay_prob) > 0.0
                and float(total_dec) >= float(args.asym_start_m) * 1e6
            ):
                collector.set_asym_selfplay_prob(float(args.asym_selfplay_prob))
                asym_activated = True
                print(
                    f"[A22 ASYM-SP ACTIVE] dec={total_dec/1e6:.2f}M prob={float(args.asym_selfplay_prob):.2f} "
                    f"excluded={['map0', 'plana'] if args.asym_exclude_tier_s else []}",
                    flush=True,
                )

            if v21_opp_sched is not None and opp_pool is not None:
                if use_pfsp and total_dec >= int(args.pool_start_decisions) and league.size == 0:
                    league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                active_groups = v21_opp_sched.compute_active_groups(total_dec, league.size)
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

            val_base_lr, pol_lr, eff_vgs = compute_arkos22_lr_and_vgs(
                total_dec=total_dec,
                update_idx=update_idx,
                in_critic_warmup=in_critic_warmup,
                had_critic_warmup=had_critic_warmup,
                pol_unfreeze_update_idx=pol_unfreeze_update_idx,
                pol_unfreeze_dec=pol_unfreeze_dec,
                lr_max=float(args.lr),
                lr_min=float(args.lr_min),
                warmup_updates=int(args.lr_warmup_updates),
                schedule_decisions=int(args.schedule_decisions),
                decay_start_frac=float(args.lr_decay_start),
                native_vgs=native_vgs,
                vgs_ramp_m=vgs_ramp_m,
                init_pol_lr_mult=float(args.init_pol_lr_mult),
                init_pol_warmup_m=float(args.init_pol_warmup_m),
            )
            _set_v21_val_enc_grad_scale(model, float(eff_vgs))
            for pg in optimizer.param_groups:
                if pg.get("role") == "pol":
                    pg["lr"] = 0.0 if in_critic_warmup else (float(pol_lr) * float(pg.get("lr_mult", 1.0)))
                else:
                    pg["lr"] = float(val_base_lr) * float(pg.get("lr_mult", 1.0))

            cur_ent = piecewise_ent_schedule(
                total_dec,
                float(args.ent_start),
                float(args.ent_mid),
                float(args.ent_end),
                int(round(float(args.ent_mid_m) * 1e6)),
                int(args.schedule_decisions),
            )
            cur_anchor_kl = (
                float(args.anchor_kl_start) * max(0.0, 1.0 - float(total_dec) / max(1.0, float(args.anchor_kl_end_m) * 1e6))
                if (anchor_net is not None and float(args.anchor_kl_start) > 0.0 and float(args.anchor_kl_end_m) > 0.0)
                else 0.0
            )
            cur_aux_boot_w = (
                float(args.aux_boot_weight)
                if (float(args.aux_boot_weight) > 0.0 and total_dec >= int(round(float(args.aux_boot_warmup_m) * 1e6)))
                else 0.0
            )
            cur_inc_boot_w = (
                float(args.inc_aux_boot_weight)
                if (float(args.inc_aux_boot_weight) > 0.0 and total_dec >= int(round(float(args.inc_aux_boot_warmup_m) * 1e6)))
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
                aux_boot_weight=cur_aux_boot_w,
                aux_target_net=(ema.ema if (args.aux_boot_ema and cur_aux_boot_w > 0.0) else None),
                collect_inc_aux=True,
                inc_aux_boot_weight=cur_inc_boot_w,
                inc_aux_target_net=(ema.ema if cur_inc_boot_w > 0.0 else None),
                rollout_graph_runner=rollout_cg_runner,
                value_head="rl",
            )
            u_stats = ppo_update_v21(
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
                inc_aux_world_coef=float(args.inc_aux_world_coef),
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
                freeze_policy=in_critic_warmup,
                clutch_turn_weighting=bool(args.clutch_turn_weighting),
                clutch_high_turn=int(args.clutch_high_turn),
                v21_slice_lr_mult=float(getattr(args, "v21_slice_lr_mult", 1.0)) if _is_v21_fp_model(model) else 1.0,
                v21_hex_lr_mult=float(getattr(args, "v21_hex_lr_mult", 0.35)),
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

            if v21_opp_sched is not None:
                retire_msgs = v21_opp_sched.record_audits(
                    audits_step, league, pfsp_rot_gen, gen_to_snap=pfsp_gen_to_snap
                )
                for rm in retire_msgs:
                    print(rm, flush=True)
                if (not in_critic_warmup) and use_pfsp and total_dec >= int(args.pool_start_decisions):
                    if league.size == 0 or (update_idx % int(args.pool_snap_every) == 0):
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
                    if total_dec >= next_mile_dec:
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                        next_mile_dec += _mile_step

            if search_rgsc_pool is not None and search_rgsc_prob > 0.0:
                _rf_cnt, _rf_push = collector.refill_search_rgsc_if_low(
                    search_rgsc_pool,
                    prob=search_rgsc_prob,
                    base_seed=effective_env_seed,
                )
                if _rf_cnt > 0:
                    print(
                        f"[SEARCH-RGSC REFILL u={update_idx} dec={total_dec/1e6:.2f}M] "
                        f"refills=+{_rf_cnt} (total={collector.search_rgsc_refills}) pushed=+{_rf_push}",
                        flush=True,
                    )

            if update_idx % int(args.log_every) == 0 or update_idx == 1 or total_dec >= int(args.total_decisions):
                aud_sum = _summarize_audits(audits_accum)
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
                    "arch": _get_v21_arch_name(model),
                    "arch_preset": _get_v21_arch_preset(model),
                    "vrl_head_type": _get_v21_vrl_head_type(model),
                    "critic_warmup": int(in_critic_warmup),
                    "async_overlap": int(collector.async_overlap),
                    "dec_s_upd": round(float(r_stats["n_decisions"]) / max(1e-6, t_u1 - t_u0), 1),
                    "dec_s_e2e": round(tot_decs, 1),
                    "rollout_s": round(float(r_stats["rollout_s"]), 4),
                    "gae_s": round(float(r_stats["gae_s"]), 4),
                    "train_s": round(float(u_stats["train_s"]), 4),
                    "lr": pol_lr,
                    "lr_val": val_base_lr,
                    "ent_coef": cur_ent,
                    "loss_pol": round(float(u_stats["loss_pol"]), 5),
                    "loss_val": round(float(u_stats["loss_val"]), 4),
                    "loss_mgn": round(float(u_stats["loss_mgn"]), 4),
                    "loss_aux": round(float(u_stats.get("loss_aux", 0.0)), 4),
                    "loss_inc_aux": round(float(u_stats.get("loss_inc_aux", 0.0)), 4),
                    "ev_win": round(float(r_stats["ev_win"]), 4),
                    "ev_mgn": round(float(r_stats["ev_mgn"]), 4),
                    "val_sat_frac": round(float(u_stats["val_sat_frac"]), 4),
                    "val_enc_grad_scale": round(float(_get_v21_val_enc_grad_scale(model)), 4),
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
                    "aux_boot_w": round(float(cur_aux_boot_w), 4),
                    "inc_boot_w": round(float(cur_inc_boot_w), 4),
                    "asym_prob": round(float(collector.asym_selfplay_prob), 4),
                    "clutch_w": int(bool(args.clutch_turn_weighting)),
                    "delayed_patched": int(delayed_patched_accum),
                    "delayed_ignored": int(delayed_ignored_accum),
                    "pfsp_snap_id": pfsp_snap_id,
                    "pfsp_size": int(league.size),
                    "pfsp_active_wr": pfsp_active_wr,
                    "opp_group_wr": (v21_opp_sched.group_wr_summary() if v21_opp_sched is not None else {}),
                    "nan_skips": int(u_stats["nan_skips"]),
                    "kl_stopped": int(u_stats["kl_stopped"]),
                    "kl_abort": int(u_stats["kl_abort"]),
                    "cg_hits": cg_hits,
                    "cg_fb": cg_fb,
                    "opp_cg_hits": opp_cg_hits,
                    "opp_cg_fb": opp_cg_fb,
                    "rgsc_restarts": int(rgsc_st.get("restarts", 0)),
                    "search_rgsc_restarts": int(rgsc_st.get("search_rgsc_restarts", 0)),
                    "search_rgsc_buf_len": int(rgsc_st.get("search_rgsc_buf_len", 0)),
                    "search_rgsc_refills": int(rgsc_st.get("search_rgsc_refills", 0)),
                    "audit": aud_sum,
                }
                if _is_v21_fp_model(model):
                    for _hk in (
                        "v21_pol_side_rms",
                        "v21_val_side_rms",
                        "v21_cc_rms",
                        "v21_mc_rms",
                        "v21_od_rms",
                        "v21_extra_blocks_rms",
                    ):
                        row[_hk] = round(float(u_stats.get(_hk, 0.0)), 6)
                delayed_patched_accum = 0
                delayed_ignored_accum = 0
                metrics_f.write(json.dumps(row) + "\n")
                metrics_f.flush()
                _v21_str = (
                    f" v21=p{row['v21_pol_side_rms']:.4f}/v{row['v21_val_side_rms']:.4f}"
                    if _is_v21_fp_model(model)
                    else ""
                )
                _srgsc_str = (
                    f"(buf={rgsc_st.get('search_rgsc_buf_len',0)},rf={rgsc_st.get('search_rgsc_refills',0)})"
                    if search_rgsc_prob > 0.0
                    else ""
                )
                print(
                    f"[A22 u={update_idx:4d} dec={total_dec/1e6:6.2f}M{' WARM' if in_critic_warmup else ''}] "
                    f"e2e={tot_decs:7,.0f}/s | pol={u_stats['loss_pol']:+.4f} v={u_stats['loss_val']:.3f} "
                    f"m={u_stats['loss_mgn']:.3f} evV={r_stats['ev_win']:+.3f} ent={u_stats['entropy']:.3f} "
                    f"kl={u_stats['approx_kl']:.4f} gn={u_stats['grad_norm']:.2f}/{u_stats['grad_norm_val']:.2f} "
                    f"maxL={u_stats.get('max_raw_logit', 0.0):.2f} pfsp=s{pfsp_snap_id}({league.size}) "
                    f"dt={row['delayed_patched']}/{row['delayed_ignored']} "
                    f"cg={cg_hits}/{cg_fb} opp_cg={opp_cg_hits}/{opp_cg_fb} "
                    f"rgsc={rgsc_st.get('restarts',0)}+{rgsc_st.get('search_rgsc_restarts',0)}{_srgsc_str}{_v21_str}",
                    flush=True,
                )

            save_meta: dict[str, Any] = {
                "update": update_idx,
                "total_decisions": total_dec,
                "arch_preset": _get_v21_arch_preset(model),
                "pol_unfreeze_update_idx": int(pol_unfreeze_update_idx),
                "pol_unfreeze_dec": int(pol_unfreeze_dec),
                "had_critic_warmup": bool(had_critic_warmup),
                "league_state": export_league_meta(league),
            }
            if v21_opp_sched is not None:
                save_meta["mixed_opp_state"] = v21_opp_sched.state_dict()
            while pending_milestones and total_dec >= pending_milestones[0][0]:
                _thr, _lbl = pending_milestones.pop(0)
                save_arkos22_train_ckpt(run_dir / f"ema_{_lbl}M.pt", model, ema=ema, optimizer=None, meta=save_meta)
                save_arkos22_train_ckpt(run_dir / "latest.pt", model, ema=ema, optimizer=optimizer, meta=save_meta)
            if total_dec >= next_save_dec:
                save_arkos22_train_ckpt(run_dir / "latest.pt", model, ema=ema, optimizer=optimizer, meta=save_meta)
                next_save_dec += int(args.save_every_m * 1e6)

        final_meta: dict[str, Any] = {
            "update": update_idx,
            "total_decisions": total_dec,
            "arch_preset": _get_v21_arch_preset(model),
            "pol_unfreeze_update_idx": int(pol_unfreeze_update_idx),
            "pol_unfreeze_dec": int(pol_unfreeze_dec),
            "had_critic_warmup": bool(had_critic_warmup),
            "league_state": export_league_meta(league),
        }
        if v21_opp_sched is not None:
            final_meta["mixed_opp_state"] = v21_opp_sched.state_dict()
        save_arkos22_train_ckpt(
            run_dir / "final.pt",
            model,
            ema=ema,
            optimizer=optimizer,
            meta=final_meta,
        )
        save_arkos22_train_ckpt(
            run_dir / "latest.pt",
            model,
            ema=ema,
            optimizer=optimizer,
            meta=final_meta,
        )
    finally:
        metrics_f.close()
        collector.close()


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
            if g.get("is_selfplay", True) or g.get("truncated", False) or g.get("is_rgsc_restart", False):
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
        self.template_nets: list[FastArkNovaPPONet] = []
        self.arch_sigs: list[str] = []
        for p in self.paths:
            net_cpu, _ = load_ppo_checkpoint(p, torch.device("cpu"), use_ema=True)
            net_cpu.eval()
            for param in net_cpu.parameters():
                param.requires_grad_(False)
            sd = {k: v.detach().cpu().clone() for k, v in net_cpu.state_dict().items()}
            self.states.append(sd)
            self.template_nets.append(net_cpu)
            # Signature of non-obs architecture cfg (strip `fixed_board_id` so multi-map shells share cleanly!)
            sig_cfg = {
                k: v
                for k, v in net_cpu.cfg.items()
                if not str(k).startswith("obs_") and k not in ("use_obs_value", "fixed_board_id")
            }
            self.arch_sigs.append(json.dumps(sig_cfg, sort_keys=True))
        self.uniform_arch: bool = len(set(self.arch_sigs)) == 1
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

    def validate_compatibility(self, encoder_version: int, max_seats: int) -> None:
        for p, tnet in zip(self.paths, self.template_nets):
            if int(tnet.encoder_version) != int(encoder_version):
                raise ValueError(
                    f"External opponent {p} encoder_version={tnet.encoder_version} != learner {encoder_version}"
                )
            if int(tnet.max_seats) != int(max_seats):
                raise ValueError(
                    f"External opponent {p} max_seats={tnet.max_seats} != learner {max_seats}"
                )

    def build_pool_nets(self, num_pools: int, device: torch.device) -> list[FastArkNovaPPONet | None]:
        """Build opponent network shells matching the external checkpoint's own architecture (supports cross-arch sparring!)."""
        if not self.uniform_arch:
            raise ValueError(
                "ExternalOpponentManager with mixed architectures across multiple checkpoints is not yet supported "
                "with static CUDAGraph pools; pass checkpoints sharing one architecture (e.g. all M4 or all M5)."
            )
        nets: list[FastArkNovaPPONet | None] = []
        for _ in range(max(1, int(num_pools))):
            n = copy.deepcopy(self.template_nets[0]).to(device).eval()
            n.fixed_board_id = None
            n.cfg["fixed_board_id"] = None
            for param in n.parameters():
                param.requires_grad_(False)
            nets.append(n)
        return nets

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
        if len(pool_fracs) < 2:
            return -1, probs
        if pool_fracs[0] <= 0.0 or pool_fracs[1] <= 0.0:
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


def export_league_meta(league: StratifiedPFSPLeague) -> dict[str, Any]:
    """Export lightweight PFSP snapshot metadata ONLY (zero weight tensors in `latest.pt`!)."""
    snaps = []
    for s in league._all_snaps():
        snaps.append(
            {
                "snap_id": int(s.snap_id),
                "decisions": int(s.decisions),
                "is_milestone": bool(s.is_milestone),
                "ewma_wr": round(float(s.ewma_wr), 6),
                "games_played": int(s.games_played),
            }
        )
    return {
        "next_id": int(league._next_id),
        "active_snap_id": int(league.active_snap.snap_id) if league.active_snap is not None else 0,
        "snapshots": snaps,
    }


def restore_league_meta(league: StratifiedPFSPLeague, saved: dict[str, Any] | None) -> int:
    """Restore persisted PFSP `ewma_wr` / `games_played` onto reloaded milestone snapshots."""
    if not saved or not isinstance(saved, dict):
        return 0
    saved_snaps = saved.get("snapshots") or []
    if not saved_snaps:
        return 0
    restored = 0
    for s in league._all_snaps():
        best = None
        best_diff = 1 << 60
        for row in saved_snaps:
            if bool(row.get("is_milestone", False)) != bool(s.is_milestone):
                continue
            diff = abs(int(row.get("decisions", -1)) - int(s.decisions))
            if diff < best_diff and diff <= 2_000_000:
                best_diff = diff
                best = row
        if best is not None:
            s.ewma_wr = float(best.get("ewma_wr", 0.5))
            s.games_played = int(best.get("games_played", 0))
            restored += 1
    league._next_id = max(int(league._next_id), int(saved.get("next_id", 1)))
    return restored


class MixedOpponentOrchestrator:
    """Coexisting Stratified PFSP (`opp_id=1`) + Heterogeneous External Opponents (`opp_id=2,3,...`).

    - Uses Rust grouped CSR `VsOpponent { learner_seat, opp_id, opp_snap_id }` for zero mid-game
      arch swaps, zero PFSP WR contamination, symmetric Pool 0/1 pipeline timing, and exact
      per-group WR telemetry.
    - Forces `fixed_board_id = None` on all multi-map opponent shells (`#13` Bug #4).
    - Shares ONE global `(graph_pool, capture_stream)` across learner + PFSP + all external runners.
    - Supports independent start gates (`pool_start_decisions` vs `ext_opp_start_decisions`),
      linear external anneal, and WR-based auto-retirement (`ext_opp_retire_wr`).
    """

    def __init__(
        self,
        *,
        pfsp_template: FastArkNovaPPONet | None,
        pfsp_frac: float,
        pfsp_start_decisions: int,
        ext_ckpt_paths: list[str],
        ext_fracs: list[float],
        ext_start_decisions: int,
        ext_anneal_start_m: float,
        ext_anneal_end_m: float,
        ext_retire_wr: float,
        ext_retire_min_games: int,
        encoder_version: int,
        max_seats: int,
        device: torch.device,
        use_cuda_graph: bool,
        use_bf16: bool,
        cg_batch_buckets: tuple[int, ...],
        shared_cg_pool: Any | None = None,
        shared_cg_stream: torch.cuda.Stream | None = None,
        enc_v20: bool = False,
        use_v20_public_history: bool = False,
    ):
        assert len(ext_ckpt_paths) == len(ext_fracs), "ext_ckpt_paths and ext_fracs must have equal length"
        self.device = device
        self.pfsp_frac = float(max(0.0, pfsp_frac))
        self.pfsp_start_decisions = int(max(0, pfsp_start_decisions))
        self.ext_start_decisions = int(max(0, ext_start_decisions))
        self.ext_anneal_start_m = float(ext_anneal_start_m)
        self.ext_anneal_end_m = float(ext_anneal_end_m)
        self.ext_retire_wr = float(ext_retire_wr)
        self.ext_retire_min_games = int(max(1, ext_retire_min_games))

        self.opp_nets: dict[int, FastArkNovaPPONet] = {}
        self.opp_cg_runners: dict[int, CudaGraphRolloutRunner | None] = {}
        self.group_labels: dict[int, str] = {}
        self.ext_base_fracs: dict[int, float] = {}
        self.ext_retired: dict[int, bool] = {}
        self.wr_windows: dict[int, deque[float]] = {}
        self.total_games: dict[int, int] = {}
        self.total_wins: dict[int, float] = {}

        if pfsp_template is not None and self.pfsp_frac > 0.0:
            pnet = copy.deepcopy(pfsp_template).to(device).eval()
            pnet.fixed_board_id = None
            pnet.cfg["fixed_board_id"] = None
            for p in pnet.parameters():
                p.requires_grad_(False)
            self.opp_nets[1] = pnet
            self.group_labels[1] = "pfsp"
            self.wr_windows[1] = deque(maxlen=400)
            self.total_games[1] = 0
            self.total_wins[1] = 0.0
            self.opp_cg_runners[1] = (
                CudaGraphRolloutRunner(
                    pnet,
                    batch_buckets=cg_batch_buckets,
                    use_bf16=use_bf16,
                    graph_pool=shared_cg_pool,
                    capture_stream=shared_cg_stream,
                )
                if use_cuda_graph
                else None
            )

        for idx, (path, frac) in enumerate(zip(ext_ckpt_paths, ext_fracs)):
            oid = 2 + idx
            net, _ = load_ppo_checkpoint(path, device, use_ema=True)
            if int(net.encoder_version) != int(encoder_version):
                raise ValueError(f"External opponent {path} encoder_version={net.encoder_version} != {encoder_version}")
            if int(net.max_seats) != int(max_seats):
                raise ValueError(f"External opponent {path} max_seats={net.max_seats} != {max_seats}")
            if (enc_v20 or use_v20_public_history) and (
                bool(getattr(net, "enc_v20", False)) != bool(enc_v20)
                or bool(getattr(net, "use_v20_public_history", False)) != bool(use_v20_public_history)
            ):
                # Exact 0.00e+00 Step-0 parity zero-init v20 wrapper so legacy v18 champions
                # serve natively as heterogeneous external opponents inside v20+pub_history runs!
                net, _ = graft_v20(
                    net,
                    device,
                    enc_v20=bool(enc_v20),
                    use_v20_public_history=bool(use_v20_public_history),
                )
            if enc_v20 or use_v20_public_history:
                net.strict_v20_inputs = True
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.opp_nets[oid] = net
            raw_lbl = Path(path).stem
            if raw_lbl in self.group_labels.values():
                raw_lbl = f"{Path(path).parent.name}/{raw_lbl}"
            if raw_lbl in self.group_labels.values():
                raw_lbl = f"{raw_lbl}#{oid}"
            self.group_labels[oid] = raw_lbl
            self.ext_base_fracs[oid] = float(max(0.0, frac))
            self.ext_retired[oid] = False
            self.wr_windows[oid] = deque(maxlen=400)
            self.total_games[oid] = 0
            self.total_wins[oid] = 0.0
            self.opp_cg_runners[oid] = (
                CudaGraphRolloutRunner(
                    net,
                    batch_buckets=cg_batch_buckets,
                    use_bf16=use_bf16,
                    graph_pool=shared_cg_pool,
                    capture_stream=shared_cg_stream,
                )
                if use_cuda_graph
                else None
            )

    @property
    def pfsp_net(self) -> FastArkNovaPPONet | None:
        return self.opp_nets.get(1)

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
        if 1 in self.opp_nets and self.pfsp_frac > 0.0 and total_dec >= self.pfsp_start_decisions and league_size > 0:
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
        """Update per-group rolling WR & exact per-snapshot PFSP league stats (survives rotations!)."""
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
            ls = int(g.get("learner_seat", 0))
            w = g.get("winners", [])
            y = 0.5 if len(w) > 1 else (1.0 if ls in w else 0.0)
            self.wr_windows[oid].append(y)
            self.total_games[oid] += 1
            tw_map = getattr(self, "total_wins", None)
            if tw_map is None:
                tw_map = {}
                self.total_wins = tw_map
            tw_map[oid] = float(tw_map.get(oid, 0.0)) + y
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
                            f"[EXT-OPP RETIRED] opp_id={oid} ({self.group_labels[oid]}) rolling_wr={r_wr:.3f} >= {self.ext_retire_wr:.3f} over {len(self.wr_windows[oid])}g"
                        )
        if league is not None:
            for sid, (sw, sg) in pfsp_by_snap.items():
                league.record_vs_snap(sid, sw, int(sg))
            if pfsp_active_games > 0:
                league.record_vs_active(pfsp_active_wins, pfsp_active_games)
        return retired_msgs

    def opp_cg_stats(self) -> tuple[int, int]:
        hits = fb = 0
        seen: set[int] = set()
        for cg in self.opp_cg_runners.values():
            if cg is not None and id(cg) not in seen:
                seen.add(id(cg))
                hits += int(cg.graph_hits)
                fb += int(cg.eager_fallbacks)
        return hits, fb

    def group_wr_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for oid, dq in self.wr_windows.items():
            lbl = self.group_labels[oid]
            wr = float(sum(dq)) / float(len(dq)) if dq else -1.0
            tot_g = int(self.total_games[oid])
            tw_map = getattr(self, "total_wins", None) or {}
            tot_w = float(tw_map.get(oid, 0.0))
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
            "total_wins": {str(k): float(v) for k, v in (getattr(self, "total_wins", None) or {}).items()},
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
        tw_map = getattr(self, "total_wins", None)
        if tw_map is None:
            tw_map = {}
            self.total_wins = tw_map
        for k, v in (sd.get("total_wins") or {}).items():
            oid = int(k)
            if oid in self.total_games:
                tw_map[oid] = float(v)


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
    opp_group_stats: dict[int, list[float]] = {}
    map_counts: dict[str, int] = {}
    # Non-plan11 vs plan11 upgrade + #19 pav-share breakdown
    n_non11 = 0
    upg_non11 = np.zeros(5, dtype=np.float64)
    upg_sum_non11 = 0.0
    n_4u_non11 = 0
    arch_skip = np.zeros(5, dtype=np.float64)
    n_p11 = 0
    bu2_p11 = sp2_p11 = upg_sum_p11 = 0.0
    n_p13 = 0
    bu2_p13 = sp2_p13 = 0.0
    n_p14 = 0
    bu2_p14 = sp2_p14 = 0.0
    pav_sh_bu2_sum = pav_sh_sp2_sum = 0.0
    n_bu2_only = n_sp2_only = 0
    t10_ap_sum = t10_co_sum = 0.0
    t10_n_seats = 0
    rgsc_rst_games = 0
    rgsc_rst_turn_sum = 0.0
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
        is_rgsc_g = bool(g.get("is_rgsc_restart", False))
        if is_rgsc_g:
            rgsc_rst_games += 1
            rgsc_rst_turn_sum += float(g.get("rgsc_start_turn", 0))
        else:
            t10_ap_arr = g.get("t10_appeal")
            t10_co_arr = g.get("t10_cons")
            if t10_ap_arr is not None and t10_co_arr is not None:
                for s_idx in seats_to_audit:
                    ap_v = float(t10_ap_arr[s_idx])
                    co_v = float(t10_co_arr[s_idx])
                    if ap_v >= 0.0 and co_v >= 0.0:
                        t10_ap_sum += ap_v
                        t10_co_sum += co_v
                        t10_n_seats += 1
        for s_idx in seats_to_audit:
            st = g["seats"][s_idx]
            n_seats += 1
            enc_s = np.asarray(st["enclosure_sizes"], dtype=np.float64)
            enc += enc_s
            pav_s = float(st["pavilion_cnt"])
            kio_s = float(st["kiosk_cnt"])
            spc_s = float(st["special_bldg_cnt"])
            pav += pav_s
            kiosk += kio_s
            spec += spc_s
            mask = int(st["upgrades_mask"])
            u_cnt = 0
            for bit in range(5):
                if (mask >> bit) & 1:
                    upg[bit] += 1.0
                    u_cnt += 1
            has_bu2 = bool((mask >> 1) & 1)
            has_sp2 = bool((mask >> 4) & 1)
            seat_map = str(g.get("map_name", "")) if s_idx == l_seat else str(g.get("opp_map_name", g.get("map_name", "")))
            seat_bid = _BOARD_NAME_TO_ID.get(seat_map, -1)
            if seat_bid == PLAN11_BOARD_ID:
                n_p11 += 1
                bu2_p11 += float(has_bu2)
                sp2_p11 += float(has_sp2)
                upg_sum_p11 += float(u_cnt)
            else:
                n_non11 += 1
                for bit in range(5):
                    if (mask >> bit) & 1:
                        upg_non11[bit] += 1.0
                upg_sum_non11 += float(u_cnt)
                if u_cnt == 4:
                    n_4u_non11 += 1
                    for bit in range(5):
                        if not ((mask >> bit) & 1):
                            arch_skip[bit] += 1.0
                if seat_bid == PLAN13_BOARD_ID:
                    n_p13 += 1
                    bu2_p13 += float(has_bu2)
                    sp2_p13 += float(has_sp2)
                elif seat_bid == PLAN14_BOARD_ID:
                    n_p14 += 1
                    bu2_p14 += float(has_bu2)
                    sp2_p14 += float(has_sp2)
                tot_bs = max(1.0, float(enc_s.sum()) + pav_s + kio_s + spc_s)
                if has_bu2 and not has_sp2:
                    pav_sh_bu2_sum += pav_s / tot_bs
                    n_bu2_only += 1
                elif has_sp2 and not has_bu2:
                    pav_sh_sp2_sum += pav_s / tot_bs
                    n_sp2_only += 1
            anim += float(st["animals_played"])
            spon += float(st["sponsors_played"])
            proj += float(st["projects_supported"])
            turns += float(st["turns"])
            vp += float(st["score"])
        if (not is_sp) and (not is_rgsc_g):
            vs_opp_games += 1
            w = g["winners"]
            y = 0.5 if len(w) > 1 else (1.0 if l_seat in w else 0.0)
            vs_opp_wins += y
            oid = int(g.get("opp_id", 1))
            if oid not in opp_group_stats:
                opp_group_stats[oid] = [0.0, 0.0]
            opp_group_stats[oid][0] += y
            opp_group_stats[oid][1] += 1.0

    if n_seats == 0:
        return {"games": len(audits), "truncated": trunc}
    tot_b = max(1.0, float(enc.sum()) + pav + kiosk + spec)
    out: dict[str, Any] = {
        "games": len(audits),
        "truncated": trunc,
        "avg_vp": round(vp / n_seats, 2),
        "avg_turns": round(turns / n_seats, 2),
        "ef": round((vp / n_seats + 114.0) / max(turns / n_seats, 1e-6), 4),
        "enc1_5": [round(float(x / n_seats), 2) for x in enc],
        "pav": round(pav / n_seats, 2),
        "pav_share": round(pav / tot_b, 3),
        "upgrade_rates": [round(float(upg[bit] / n_seats), 3) for bit in range(5)],
        "up_build": round(float(upg[1] / n_seats), 3),
        "up_sponsors": round(float(upg[4] / n_seats), 3),
        "upg_sum": round(float(upg.sum() / n_seats), 3),
        "n_non11": n_non11,
        "an2_non11": round(float(upg_non11[0]) / max(1, n_non11), 4),
        "bu2_non11": round(float(upg_non11[1]) / max(1, n_non11), 4),
        "ca2_non11": round(float(upg_non11[2]) / max(1, n_non11), 4),
        "as2_non11": round(float(upg_non11[3]) / max(1, n_non11), 4),
        "sp2_non11": round(float(upg_non11[4]) / max(1, n_non11), 4),
        "upg_sum_non11": round(upg_sum_non11 / max(1, n_non11), 3),
        "n_4u_non11": n_4u_non11,
        "arch_skip_an": round(float(arch_skip[0]) / max(1, n_4u_non11), 4) if n_4u_non11 > 0 else -1.0,
        "arch_skip_bu": round(float(arch_skip[1]) / max(1, n_4u_non11), 4) if n_4u_non11 > 0 else -1.0,
        "arch_skip_ca": round(float(arch_skip[2]) / max(1, n_4u_non11), 4) if n_4u_non11 > 0 else -1.0,
        "arch_skip_as": round(float(arch_skip[3]) / max(1, n_4u_non11), 4) if n_4u_non11 > 0 else -1.0,
        "arch_skip_sp": round(float(arch_skip[4]) / max(1, n_4u_non11), 4) if n_4u_non11 > 0 else -1.0,
        "n_p11": n_p11,
        "bu2_p11": round(bu2_p11 / max(1, n_p11), 4) if n_p11 > 0 else -1.0,
        "sp2_p11": round(sp2_p11 / max(1, n_p11), 4) if n_p11 > 0 else -1.0,
        "upg_sum_p11": round(upg_sum_p11 / max(1, n_p11), 3) if n_p11 > 0 else -1.0,
        "n_p13": n_p13,
        "bu2_p13": round(bu2_p13 / max(1, n_p13), 4) if n_p13 > 0 else -1.0,
        "sp2_p13": round(sp2_p13 / max(1, n_p13), 4) if n_p13 > 0 else -1.0,
        "n_p14": n_p14,
        "bu2_p14": round(bu2_p14 / max(1, n_p14), 4) if n_p14 > 0 else -1.0,
        "sp2_p14": round(sp2_p14 / max(1, n_p14), 4) if n_p14 > 0 else -1.0,
        "pav_share_bu2": round(pav_sh_bu2_sum / n_bu2_only, 4) if n_bu2_only > 0 else -1.0,
        "pav_share_sp2": round(pav_sh_sp2_sum / n_sp2_only, 4) if n_sp2_only > 0 else -1.0,
        "t10_appeal": round(t10_ap_sum / t10_n_seats, 3) if t10_n_seats > 0 else -1.0,
        "t10_cons": round(t10_co_sum / t10_n_seats, 3) if t10_n_seats > 0 else -1.0,
        "t10_n_seats": t10_n_seats,
        "rgsc_restart_games": rgsc_rst_games,
        "rgsc_start_t_audit": round(rgsc_rst_turn_sum / rgsc_rst_games, 2) if rgsc_rst_games > 0 else 0.0,
        "anim": round(anim / n_seats, 2),
        "spon": round(spon / n_seats, 2),
        "proj": round(proj / n_seats, 2),
        "vs_opp_wins": vs_opp_wins,
        "vs_opp_games": vs_opp_games,
        "opp_group_stats": {
            str(k): {"wins": round(v[0], 2), "games": int(v[1])} for k, v in sorted(opp_group_stats.items())
        },
        **({"map_counts": map_counts} if len(map_counts) > 1 else {}),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Route 1 High-Throughput Pure-Rust Vectorized PPO Trainer.")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--compile-set-blocks", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on regular `set_blocks` (zero `_orig_mod` keys, +3-4k L_dec/s on ROCm!)")
    ap.add_argument("--compile-hex-gnn", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on each `hex_gnn` layer (static [B,2,96,C]!)")
    ap.add_argument("--compile-cross-entity", action="store_true", default=False, help="In-place `torch.compile(dynamic=True)` on `cross_entity` (CE-V2 static [B,25,192]) & `hex_film_mlp` (#118/#119)")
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
    ap.add_argument("--map-weights", type=str, default="", help="Optional learner map sampling weights: '' (uniform), 'family_balanced' (17-family equal mass), or CSV matching --map-pool")
    ap.add_argument("--use-v19-map-features", action="store_true", default=False, help="Enable v19 17-family decoupled map features (replaces isolated 25-dim one-hot)")
    ap.add_argument("--m5-base", action="store_true", default=False, help="Arkos 2.0 M5-Base preset (~28M: count_set, hex_gnn 64x3, trunk 1024x4, state 384, v19, Policy MoE K=4 r=32, inc_aux)")
    ap.add_argument("--m5-large", action="store_true", default=False, help="Arkos 2.0 M5-Large preset (~42M: count_set q=16, hex_gnn 64x3, trunk 1280x4, state 448, v19, Policy MoE K=4 r=48, CrossEntityBridge, inc_aux)")
    ap.add_argument("--m5-v3-wide", action="store_true", default=False, help="Arkos 2.0 v3 M5-v3-Wide Dense preset (29.62M: 1280x4 pol / 768x3 val, CountSetV3 16m+8c, HexGNN pure-rings + HexStateFiLM + map_out_norm, CE-V2 25tok, decoupled aux_binary + inc_aux, H_uow)")
    ap.add_argument("--m5-v4-20m", action="store_true", default=False, help="Arkos 2.0 v4 M5-v4-20M Dense preset (20.03M: 1024x4 pol / 640x3 val, CountSetV3 12m+4c, HexGNN 64x2 3-hop pure-rings + HexStateFiLM + map_out_norm + v19, no CE/MoE, decoupled aux_binary + inc_aux, H_uow; +75%% faster than M5-v3-Wide)")
    ap.add_argument("--m6-pro", action="store_true", default=False, help="Arkos 2.1 M6-Pro Dense preset (32.99M: 1280x4 pol / 896x3 val, state=448, card=160, CountSetV3 14m+6c, HexGNN 80x3 3-hop pure-rings + HexStateFiLM + OptionFiLM + 51-bin HL-Gauss (val_enc_grad_scale=0.10), no CE/MoE, 0d3da9a reg recipe)")
    ap.add_argument("--m6-pro-ce-lite", action="store_true", default=False, help="Arkos 2.1 M6-Pro + CE-V2-Lite preset (~33.6M: M6-Pro plus 1-layer 192d CrossEntityBridgeV2 without back_attn)")
    ap.add_argument("--ban-upgrade-card", type=str, default="", choices=["", "none", "build", "sponsors", "association", "cards", "animals"], help="Hard branchless mask banning 1 upgrade card (propagates to model, EMA, PFSP snapshots, and saved meta; n_keep>=1 safe)")
    ap.add_argument("--use-cross-entity", action="store_true", default=False, help="Enable CrossEntityBridge (Cards <-> Map <-> Context)")
    ap.add_argument("--cross-entity-version", type=int, default=1, choices=[1, 2], help="1=legacy 13/21-tok, 2=v3 25-tok 8-sector RBF + post-proj RMSNorm")
    ap.add_argument("--cross-entity-dim", type=int, default=192)
    ap.add_argument("--cross-entity-layers", type=int, default=2)
    ap.add_argument("--no-cross-entity-back-attn", action="store_true", default=False, help="Disable backward actor_cells cross-attn in CE-V2 (rely on HexStateFiLM)")
    ap.add_argument("--cross-entity-back-attn", action="store_true", default=False, help="Explicitly enable CE-V2 backward actor_cells cross-attn (overrides --m5-v3-wide)")
    ap.add_argument("--use-policy-moe", action="store_true", default=False, help="Enable implicit label-free Policy MoE upstream in hex_gnn (actor_cells) + policy_trunk _ResBlock")
    ap.add_argument("--moe-experts", type=int, default=4, help="Number of implicit Policy MoE experts")
    ap.add_argument("--moe-rank", type=int, default=32, help="Per-expert LoRA rank in policy_trunk _MoEResBlock")
    ap.add_argument("--moe-split-ffn", action="store_true", default=False, help="True 50/50 Shared + Full-Scale 4-Expert Fused MoE-FFN + State FiLM in policy_trunk")
    ap.add_argument("--moe-balance-coef", type=float, default=0.01, help="Anti-collapse Switch/MoE load-balancing regularizer coef (0=off)")
    ap.add_argument("--use-inc-aux", action="store_true", default=False, help="Enable Track #4 12 unbiased ongoing-income/development auxiliary heads (zero reward shaping)")
    ap.add_argument("--no-inc-aux-pol", action="store_true", default=False, help="Omit aux_inc_pol head & forward (v3 default when inc_aux_pol_coef=0)")
    ap.add_argument("--no-aux-scalars", action="store_true", default=False, help="Omit redundant aux_scalars head while keeping decoupled aux_binary (v3 default)")
    ap.add_argument("--inc-aux-world-coef", type=float, default=0.25)
    ap.add_argument("--inc-aux-obs-coef", type=float, default=0.25)
    ap.add_argument("--inc-aux-pol-coef", type=float, default=0.0)
    ap.add_argument("--inc-aux-boot-weight", type=float, default=0.25)
    ap.add_argument("--inc-aux-boot-warmup-m", type=float, default=20.0)
    ap.add_argument("--upg-rkl-coef", type=float, default=0.0, help="Upgrade-only conditional reverse-KL anti-extinction coef (exact d/dz_worker===0)")
    ap.add_argument("--upg-rkl-q-weighted", action="store_true", default=False, help="Weight upg_rkl per-row by q(s).detach() to prevent low-q roulette tax")
    ap.add_argument("--upg-rkl-anneal-start-m", type=float, default=0.0)
    ap.add_argument("--upg-rkl-anneal-end-m", type=float, default=300.0)
    ap.add_argument("--branch-coef", type=float, default=0.0, help="Two-branch full-rollout-EMA upgrade anti-extinction floor L_branch coef (v3: 0.60)")
    ap.add_argument("--branch-tau-an", type=float, default=0.20, help="Conditional 4u non-plan11 Animals II floor for L_branch_5way (#89)")
    ap.add_argument("--branch-tau-bu", type=float, default=0.25, help="Conditional 4u non-plan11 Build II floor for L_branch_5way (#89)")
    ap.add_argument("--branch-tau-ca", type=float, default=0.20, help="Conditional 4u non-plan11 Cards II floor for L_branch_5way (#89)")
    ap.add_argument("--branch-tau-as", type=float, default=0.25, help="Conditional 4u non-plan11 Association II floor for L_branch_5way (#89)")
    ap.add_argument("--branch-tau-sp", type=float, default=0.20, help="Conditional 4u non-plan11 Sponsors II floor for L_branch_5way (#89)")
    ap.add_argument("--branch-anneal-start-m", type=float, default=300.0)
    ap.add_argument("--branch-anneal-end-m", type=float, default=450.0)
    ap.add_argument("--branch-ema-alpha", type=float, default=0.15)
    ap.add_argument("--branch-lam-eta", type=float, default=0.10, help="PI Primal-Dual upward step size eta_up (>0 enables PI mode; 0=legacy pure-P)")
    ap.add_argument("--branch-lam-eta-down", type=float, default=0.35, help="PI Primal-Dual downward unwind step size eta_down when satisfied")
    ap.add_argument("--branch-kp", type=float, default=0.60, help="PI proportional damping gain k_p")
    ap.add_argument("--branch-lam-max", type=float, default=1.5, help="PI multiplier & active gain ceiling lambda_max")
    ap.add_argument("--branch-phi-log", type=float, default=0.20, help="Non-vanishing barrier phi_log in L_branch_5way (#91)")
    ap.add_argument("--branch-coma-guard-usum", type=float, default=3.45, help="Hard coma guard: zero u_j and decay lam*=0.90 if non-plan11 U_sum < threshold")
    ap.add_argument("--uow-floor-tau", type=float, default=0.0, help="2-CP UOW upgrade share floor tau_uow (e.g. 0.70 -> caps 2CPw<=30%%; 0=off; set 0.70 by --m5-v3-wide)")
    ap.add_argument("--uow-floor-eta", type=float, default=0.10, help="L_uow_floor PI upward step size eta_up")
    ap.add_argument("--uow-floor-eta-down", type=float, default=0.35, help="L_uow_floor PI downward unwind step size eta_down")
    ap.add_argument("--uow-floor-kp", type=float, default=0.60, help="L_uow_floor PI proportional damping gain k_p")
    ap.add_argument("--uow-floor-lam-max", type=float, default=1.5, help="L_uow_floor PI multiplier & active gain ceiling lambda_max")
    ap.add_argument("--uow-floor-phi-log", type=float, default=0.25, help="L_uow_floor coma-proof non-vanishing gradient barrier phi_log")
    ap.add_argument("--uow-floor-ema-alpha", type=float, default=0.15, help="L_uow_floor EMA smoothing alpha")
    ap.add_argument("--uow-floor-anneal-start-m", type=float, default=200.0, help="M decisions to start linear anneal of L_uow_floor -> 0")
    ap.add_argument("--uow-floor-anneal-end-m", type=float, default=350.0, help="M decisions to finish linear anneal of L_uow_floor -> 0")
    ap.add_argument("--decouple-uow-ent-start-m", type=float, default=0.0, help="Optional M decisions to delay H_uow activation (0=immediate when --decouple-uow-ent)")
    ap.add_argument("--w2-1w-prob", type=float, default=0.0, help="Light W2@1w curriculum prob (e.g. 0.03 -> 0.0 anneal; 0=off)")
    ap.add_argument("--w2-1w-start-m", type=float, default=0.0, help="Optional M decisions to delay W2@1w start (e.g. 100.0 -> off in 0..100M)")
    ap.add_argument("--w2-1w-anneal-start-m", type=float, default=0.0, help="M decisions to hold w2_1w_prob flat before linear anneal -> 0")
    ap.add_argument("--w2-1w-anneal-end-m", type=float, default=200.0)
    ap.add_argument("--upg-explore-prob", type=float, default=0.0, help="Symmetric stateless pure-upgrade keep-alive mask prob (strictly excludes 2-CP UpgradeOrWorker; 0=off)")
    ap.add_argument("--upg-explore-anneal-start-m", type=float, default=0.0, help="Decisions (M) to start annealing --upg-explore-prob -> 0")
    ap.add_argument("--upg-explore-anneal-end-m", type=float, default=0.0, help="Decisions (M) to finish annealing --upg-explore-prob -> 0 (<=start means constant)")
    ap.add_argument("--rollout-cuda-graph", type=str, default="auto", choices=["auto", "on", "off"], help="Native CUDAGraph rollout accelerator (auto=on for NVIDIA CUDA, off for ROCm)")
    ap.add_argument("--opp-map-pool", type=str, default="", help="Asymmetric VsOpponent opponent map pool: '' (mirror), 'others' (all 10maps minus map-pool), 'tournament_others', '10maps', or CSV")
    ap.add_argument("--opp-map-weights", type=str, default="", help="Optional comma-separated initial sampling weights matching --opp-map-pool")
    ap.add_argument("--opp-map-pfsp", action="store_true", default=False, help="Enable Unified Target-WR soft PFSP weighting across --opp-map-pool")
    ap.add_argument("--opp-map-pfsp-target", type=float, default=0.40, help="Target learner WR vs asymmetric opp_map_pool for soft PFSP (default 0.40)")
    ap.add_argument("--asym-selfplay-prob", type=float, default=0.0, help="Prob of asymmetric [m0,m1] (m0!=m1) inside SelfPlay slots")
    ap.add_argument("--asym-exclude-tier-s", action="store_true", default=False, help="Keep Tier-S map0/plana 100%% mirror forever when asym_selfplay_prob > 0")
    ap.add_argument("--asym-start-m", type=float, default=0.0, help="M decisions before activating asym_selfplay_prob (e.g. 300.0)")
    # Architecture switches (single-variable ablations!)
    ap.add_argument("--encoder-version", type=int, default=18, choices=[17, 18])
    ap.add_argument("--card-dim", type=int, default=96)
    ap.add_argument("--state-dim", type=int, default=256, help="Policy trunk output state_dim (fixes P0-A!)")
    ap.add_argument("--option-dim", type=int, default=128)
    ap.add_argument("--pol-hidden", type=int, default=192)
    ap.add_argument("--trunk-hidden", type=int, default=512)
    ap.add_argument("--trunk-blocks", type=int, default=2)
    ap.add_argument("--val-trunk-hidden", type=int, default=0, help="Decoupled value/obs trunk hidden dim (0=inherit trunk_hidden; v3: 768)")
    ap.add_argument("--val-trunk-blocks", type=int, default=0, help="Decoupled value/obs trunk blocks (0=inherit trunk_blocks; v3: 3)")
    ap.add_argument("--set-encoder", type=str, default="set_film", choices=["set_film", "count_set", "mh_set", "attn"])
    ap.add_argument("--set-attention", type=int, default=2)
    ap.add_argument("--set-queries", type=int, default=8)
    ap.add_argument("--set-count-queries", type=int, default=-1, help="Count slots k_c in CountSetV3 (<0: legacy set_queries//2; v3: 8 with set_queries=24)")
    ap.add_argument("--count-set-q-bias-init", type=float, default=0.0, help="Initial bias for count query slots (v3: -1.5)")
    ap.add_argument("--syn-mix-mult", type=int, default=2, help="syn_mix hidden multiplier in CountSet (legacy: 2, v3: 4)")
    ap.add_argument("--attention-heads", type=int, default=4)
    ap.add_argument("--map-cell-dim", type=int, default=48)
    ap.add_argument("--hex-gnn-layers", type=int, default=1)
    ap.add_argument("--hex-use-3hop", action="store_true", default=False)
    ap.add_argument("--hex-pure-rings", action="store_true", default=False, help="Pure BFS shortest-path 1/2/3-hop rings in HexGNN (v3)")
    ap.add_argument("--no-map-layer-scale", action="store_true", default=False)
    ap.add_argument("--map-use-norm", action="store_true", default=False)
    ap.add_argument("--map-out-norm", action="store_true", default=False, help="Post-HexGNN RMSNorm(map_cell_dim) (v3)")
    ap.add_argument("--use-hex-state-film", action="store_true", default=False, help="Seat-0 bounded HexStateFiLM conditioning inside HexGNN (v3)")
    ap.add_argument("--decouple-uow-ent", action="store_true", default=False, help="Hierarchical zero-bias H_uow entropy on UpgradeOrWorker frames (v3)")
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
    ap.add_argument("--ent-mid", type=float, default=-1.0, help="Optional mid-schedule entropy target (>=0 enables 2-segment smooth cosine schedule)")
    ap.add_argument("--ent-mid-m", type=float, default=1200.0, help="M decisions for --ent-mid knee")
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
    ap.add_argument("--build2-force-prob", type=float, default=0.0, help="Per-episode+seat prob of forcing Build II on 1st upgrade (2-CP Worker-safe, policy adv zeroed on forced step; 0=off)")
    ap.add_argument("--build2-force-anneal-start-m", type=float, default=120.0)
    ap.add_argument("--build2-force-anneal-end-m", type=float, default=180.0)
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
    ap.add_argument("--fixed-opp-ckpts", type=str, default="", help="Comma-separated frozen external opponent checkpoints (legacy exclusive mode)")
    ap.add_argument("--fixed-opp-weights", type=str, default="", help="Comma-separated sampling weights matching --fixed-opp-ckpts")
    ap.add_argument("--ext-opp-ckpts", type=str, default="", help="Comma-separated frozen external opponent ckpts coexisting WITH PFSP via Rust grouped CSR (v3)")
    ap.add_argument("--ext-opp-fracs", type=str, default="", help="Comma-separated global slot fractions matching --ext-opp-ckpts (e.g. '0.10')")
    ap.add_argument("--ext-opp-start-decisions", type=int, default=400_000_000, help="Decisions before activating --ext-opp-ckpts")
    ap.add_argument("--ext-opp-anneal-start-m", type=float, default=1200.0, help="M decisions to begin annealing external opponent fracs -> 0")
    ap.add_argument("--ext-opp-anneal-end-m", type=float, default=1800.0, help="M decisions where external opponent fracs reach 0 (<=start keeps constant)")
    ap.add_argument("--ext-opp-retire-wr", type=float, default=0.0, help="Auto-retire an external opponent once rolling WR >= this threshold (0=off)")
    ap.add_argument("--ext-opp-retire-min-games", type=int, default=200, help="Min games before WR-gated auto-retire can trigger")
    ap.add_argument("--stagger-rounds", type=int, default=16, help="Zero-bias env staggering rounds on start/resume (0=off; v3: 16)")
    ap.add_argument("--stagger-horizon", type=int, default=16, help="Ticks per stagger round (16x16=256 ticks ~ 1 full game)")
    ap.add_argument("--auto-stop-on-coma", action="store_true", default=False, help="Abort cleanly if upg_sum < 3.40 for 20 logged windows after 50M")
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
    ap.add_argument("--dev-seed-base", type=int, default=20265000)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--init-from", type=str, default="", help="Warm-start model & EMA weights from ckpt EMA, resetting optimizer/step/dec to 0")
    ap.add_argument("--anchor-ckpt", type=str, default="", help="Optional frozen reference checkpoint for decaying reverse-KL anchor during warm-start PPO")
    ap.add_argument("--anchor-kl-start", type=float, default=0.0, help="Initial reverse-KL anchor coefficient (0=off)")
    ap.add_argument("--anchor-kl-end-m", type=float, default=150.0, help="M decisions to linearly anneal anchor KL coefficient to 0")
    ap.add_argument("--anchor-kl-exclude-upgrade", action="store_true", default=False, help="Exclude UpgradeAction/UpgradeOrWorker rows from reverse-KL anchor so low-prob upgrade branches are not zero-forced")
    ap.add_argument("--init-pol-lr-mult", type=float, default=1.0, help="Initial policy LR multiplier during warm-start critic alignment (e.g. 0.2)")
    ap.add_argument("--init-pol-warmup-m", type=float, default=0.0, help="M decisions to linearly ramp policy LR multiplier from init-pol-lr-mult to 1.0")
    # Arkos 2.1 TOP-2 upgrades (all default OFF -> 0.00e+00 identical to M5-v4-20M!)
    ap.add_argument("--enc-v20", action="store_true", default=False, help="Enable v20 Rust encoder (SET_EXTRA=18, MAP_DYN=21, OPT_NUMBERS=27, V20_GLOBAL=70)")
    ap.add_argument("--graft-v20", action="store_true", default=False, help="Zero-init graft v20 representation channels & parallel side-adapters onto --init-from legacy v18/v19 checkpoint (exact 0.00e+00 Step-0 parity)")
    ap.add_argument("--use-v20-public-history", action="store_true", default=False, help="Feed 128d PublicHistoryTracker into v20 side-adapters (auto-enables collect_history=True & enc_v20=True)")
    ap.add_argument("--v20-side-hidden", type=int, default=V20_SIDE_HIDDEN, help="Hidden width of parallel pol_v20_side & value_trunk_v20_side adapters (default: 192; e.g. 384 or 512)")
    ap.add_argument("--v20-lr-mult", type=float, default=1.0, help="Differential LR multiplier for newly grafted pol_v20_side & value_trunk_v20_side modules")
    ap.add_argument("--v20-slice-lr-mult", type=float, default=1.0, help="Differential AdamW step multiplier for zero-padded v20 input suffix slices (card_context/map_cell/opt_dense)")
    ap.add_argument("--no-rgsc-selfplay-only", action="store_true", default=False, help="Allow Turn-stratified TTL=1 RGSC midgame restarts on VsOpponent slots too (legacy behavior; default restricts RGSC restarts to SelfPlay slots only)")
    ap.add_argument("--graft-option-film", action="store_true", default=False, help="Zero-init graft use_option_film=True (+130K) onto --init-from checkpoint (exact whitelist check)")
    ap.add_argument("--clutch-turn-weighting", action="store_true", default=False, help="Enable Clutch-Turn key-frame policy surrogate weighting (w in [0.85, 1.80], exact mean==1.0)")
    ap.add_argument("--clutch-high-turn", type=int, default=25, help="Turn threshold for Clutch-Turn endgame high-weight tier")
    ap.add_argument("--graft-hl-gauss", action="store_true", default=False, help="Cleanly graft 51-bin HL-Gauss val_head/mgn_head onto --init-from MSE checkpoint (strict whitelist)")
    ap.add_argument("--hl-critic-warmup-m", type=float, default=0.0, help="M decisions of pure Critic warmup (val_enc_grad_scale=0.0, pol_lr=0.0) before smooth ramp")
    ap.add_argument("--hl-critic-ramp-m", type=float, default=5.0, help="M decisions to linearly ramp val_enc_grad_scale and pol_lr after --hl-critic-warmup-m")
    ap.add_argument("--allow-zero-hl-warmup", action="store_true", default=False, help="Explicitly allow --hl-critic-warmup-m 0.0 with --graft-hl-gauss (unsafe cold-start critic!)")
    ap.add_argument("--rgsc-restart-prob", type=float, default=0.0, help="Turn-stratified TTL=1 RGSC mid/endgame restart probability (0.0=OFF, recommended=0.30; single-trajectory, no paired CRN)")
    ap.add_argument("--rgsc-min-turn", type=int, default=12, help="Turn-stratified TTL=1 RGSC buffer minimum per-player turns_taken (inclusive)")
    ap.add_argument("--rgsc-max-turn", type=int, default=30, help="Turn-stratified TTL=1 RGSC buffer maximum per-player turns_taken (inclusive)")
    ap.add_argument("--rgsc-max-buf", type=int, default=16384, help="Turn-stratified TTL=1 RGSC total fixed-capacity buffer size across pools")
    # Arkos 2.2-ES (`enc_v21`), `v21_fp` zero-init graft & Search-RGSC opt-in switches (default preserves legacy `ppo` 100%)
    ap.add_argument("--arch", type=str, default="ppo", choices=["ppo", "arkos22_es", "v21_fp"], help="Model architecture: legacy 'ppo' (FastArkNovaPPONet), native 'arkos22_es' (Arkos22ESNet + enc_v21), or 'v21_fp' (zero-init FP expansion of v20w512 to enc_v21)")
    ap.add_argument("--arch-preset", type=str, default="wide_trunk", choices=list(ARKOS22_ARCH_PRESETS.keys()), help="Arkos 2.2-ES capacity preset ('base'=28.6M, 'wide_trunk'=41.4M, 'deep_hex'=41.4M)")
    ap.add_argument("--vrl-head-type", type=str, default="hl_gauss", choices=["hl_gauss", "mse"], help="Arkos 2.2-ES v_rl critic head type: 'hl_gauss' (51-bin default) or 'mse' (Route-1 1B scalar tanh/VP*0.05 MSE; v_search stays HL-Gauss)")
    ap.add_argument("--v21-side-lr-mult", type=float, default=15.0, help="Differential LR multiplier for v21_fp zero-init side adapters & extra_pol_blocks (default: 15.0)")
    ap.add_argument("--v21-slice-lr-mult", type=float, default=6.0, help="Differential post-step LR multiplier for v21_fp widened input suffix slices (card_context/map_cell/opt_dense; default: 6.0)")
    ap.add_argument("--v21-hex-lr-mult", type=float, default=0.35, help="LR dampener for hex_spatial params in v21_fp to curb KL_hex_intra drift (default: 0.35)")
    ap.add_argument("--extra-pol-blocks", type=int, default=0, help="Optional zero-init extra policy residual blocks appended to v21_fp policy_trunk (default: 0)")
    ap.add_argument("--no-refresh-static-tables", action="store_true", default=False, help="Skip refreshing v21_fp card_features/board_table buffers from active Python Oracle on --init-from (default: refresh ON)")
    ap.add_argument("--enc-v21", action="store_true", default=False, help="Enable native enc_v21 3-slab encoder (auto-enabled when --arch arkos22_es)")
    ap.add_argument("--critic-warmup-decisions", type=int, default=0, help="Strict Critic-Only Warmup decisions for Arkos 2.2-ES (pol_lr=0, val_enc_grad_scale=0.0, verified 0.00e+00 drift)")
    ap.add_argument("--search-rgsc-prob", type=float, default=0.0, help="Clean Search-RGSC midgame restart probability in [0.0, 0.35] (0.0=exact no-op; v7_turbo rejected fail-closed)")
    ap.add_argument("--search-rgsc-seeds", type=str, default="", help="Optional path to clean Search-RGSC JSONL/JSONL.GZ trajectory seed file")
    ap.add_argument("--search-rgsc-min-turn", type=int, default=10, help="Search-RGSC minimum per-player target turn (inclusive)")
    ap.add_argument("--search-rgsc-max-turn", type=int, default=28, help="Search-RGSC maximum per-player target turn (inclusive)")
    ap.add_argument("--search-rgsc-max-buf", type=int, default=8192, help="Search-RGSC total fixed-capacity stratified seed buffer size across pools")
    ap.add_argument("--no-async-overlap", action="store_true", default=False, help="Disable 2-pool async Rust/GPU ping-pong overlap in PipelinedV21PpoCollector")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False, help="Skip .coop_locks/gpu_heavy.lock (e.g. dedicated cloud GPU)")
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
    if args.m5_v3_wide:
        # Apply locked Arkos 2.0 v3 M5-v3-Wide Dense preset (29.62M; explicit CLI flags override, incl. `--flag=val`!)
        argv_set = {a.split("=", 1)[0] for a in sys.argv[1:] if a.startswith("--")}
        def _set_v3(flag: str, attr: str, val: Any) -> None:
            if flag not in argv_set:
                setattr(args, attr, val)
        _set_v3("--card-dim", "card_dim", 128)
        _set_v3("--set-encoder", "set_encoder", "count_set")
        _set_v3("--set-attention", "set_attention", 1)
        _set_v3("--set-queries", "set_queries", 24)
        _set_v3("--set-count-queries", "set_count_queries", 8)
        _set_v3("--count-set-q-bias-init", "count_set_q_bias_init", -1.5)
        _set_v3("--syn-mix-mult", "syn_mix_mult", 4)
        _set_v3("--attention-heads", "attention_heads", 4)
        _set_v3("--map-cell-dim", "map_cell_dim", 64)
        _set_v3("--hex-gnn-layers", "hex_gnn_layers", 3)
        _set_v3("--trunk-hidden", "trunk_hidden", 1280)
        _set_v3("--trunk-blocks", "trunk_blocks", 4)
        _set_v3("--state-dim", "state_dim", 448)
        _set_v3("--val-trunk-hidden", "val_trunk_hidden", 768)
        _set_v3("--val-trunk-blocks", "val_trunk_blocks", 3)
        _set_v3("--option-dim", "option_dim", 192)
        _set_v3("--pol-hidden", "pol_hidden", 256)
        _set_v3("--value-head", "value_head", "mse")
        _set_v3("--val-enc-grad-scale", "val_enc_grad_scale", 0.50)
        _set_v3("--cross-entity-version", "cross_entity_version", 2)
        _set_v3("--cross-entity-dim", "cross_entity_dim", 192)
        _set_v3("--cross-entity-layers", "cross_entity_layers", 2)
        _set_v3("--logit-z-coef", "logit_z_coef", 0.0015)
        _set_v3("--intra-logit-z-weight", "intra_logit_z_weight", 0.25)
        _set_v3("--aux-coef", "aux_coef", 0.10)
        _set_v3("--aux-boot-weight", "aux_boot_weight", 0.25)
        _set_v3("--inc-aux-world-coef", "inc_aux_world_coef", 0.20)
        _set_v3("--obs-val-coef", "obs_val_coef", 0.0)
        _set_v3("--inc-aux-obs-coef", "inc_aux_obs_coef", 0.0)
        _set_v3("--uow-floor-tau", "uow_floor_tau", 0.70)
        args.hex_use_3hop = True
        args.hex_pure_rings = True
        args.no_map_layer_scale = True
        if "--map-use-norm" not in argv_set:
            args.map_use_norm = False
        args.map_out_norm = True
        args.use_hex_state_film = True
        args.use_cross_entity = True
        if not args.cross_entity_back_attn:
            args.no_cross_entity_back_attn = True
        args.use_v19_map_features = True
        args.use_policy_moe = False
        args.use_aux_heads = True
        args.no_aux_scalars = True
        args.use_inc_aux = True
        args.no_inc_aux_pol = True
        args.decouple_uow_ent = True

    if args.m5_v4_20m:
        # Apply locked Arkos 2.0 v4 M5-v4-20M Dense preset (20.03M; explicit CLI flags override, incl. `--flag=val`!)
        argv_set = {a.split("=", 1)[0] for a in sys.argv[1:] if a.startswith("--")}
        def _set_v4(flag: str, attr: str, val: Any) -> None:
            if flag not in argv_set:
                setattr(args, attr, val)
        _set_v4("--card-dim", "card_dim", 128)
        _set_v4("--set-encoder", "set_encoder", "count_set")
        _set_v4("--set-attention", "set_attention", 1)
        _set_v4("--set-queries", "set_queries", 16)
        _set_v4("--set-count-queries", "set_count_queries", 4)
        _set_v4("--count-set-q-bias-init", "count_set_q_bias_init", -1.5)
        _set_v4("--syn-mix-mult", "syn_mix_mult", 4)
        _set_v4("--attention-heads", "attention_heads", 4)
        _set_v4("--map-cell-dim", "map_cell_dim", 64)
        _set_v4("--hex-gnn-layers", "hex_gnn_layers", 2)
        _set_v4("--trunk-hidden", "trunk_hidden", 1024)
        _set_v4("--trunk-blocks", "trunk_blocks", 4)
        _set_v4("--state-dim", "state_dim", 384)
        _set_v4("--val-trunk-hidden", "val_trunk_hidden", 640)
        _set_v4("--val-trunk-blocks", "val_trunk_blocks", 3)
        _set_v4("--option-dim", "option_dim", 192)
        _set_v4("--pol-hidden", "pol_hidden", 256)
        _set_v4("--value-head", "value_head", "hl_gauss" if args.graft_hl_gauss else "mse")
        _set_v4("--val-enc-grad-scale", "val_enc_grad_scale", 0.10 if args.graft_hl_gauss else 0.50)
        _set_v4("--logit-z-coef", "logit_z_coef", 0.0015)
        _set_v4("--intra-logit-z-weight", "intra_logit_z_weight", 0.05)
        _set_v4("--aux-coef", "aux_coef", 0.02)
        _set_v4("--aux-boot-weight", "aux_boot_weight", 0.25)
        _set_v4("--inc-aux-world-coef", "inc_aux_world_coef", 0.05)
        _set_v4("--obs-val-coef", "obs_val_coef", 0.0)
        _set_v4("--inc-aux-obs-coef", "inc_aux_obs_coef", 0.0)
        _set_v4("--uow-floor-tau", "uow_floor_tau", 0.0)
        args.hex_use_3hop = True
        args.hex_pure_rings = True
        args.no_map_layer_scale = True
        if "--map-use-norm" not in argv_set:
            args.map_use_norm = False
        args.map_out_norm = True
        args.use_hex_state_film = True
        args.use_cross_entity = False
        args.use_v19_map_features = True
        args.use_policy_moe = False
        args.use_aux_heads = True
        args.no_aux_scalars = True
        args.use_inc_aux = True
        args.no_inc_aux_pol = True
        args.decouple_uow_ent = True

    if args.m6_pro and args.m6_pro_ce_lite:
        raise ValueError("Cannot specify both --m6-pro and --m6-pro-ce-lite!")
    if args.m6_pro or args.m6_pro_ce_lite:
        # Apply locked Arkos 2.1 M6-Pro Dense preset (32.99M noCE / ~33.6M CE-V2-Lite; explicit CLI flags override!)
        argv_set = {a.split("=", 1)[0] for a in sys.argv[1:] if a.startswith("--")}
        def _set_m6(flag: str, attr: str, val: Any) -> None:
            if flag not in argv_set:
                setattr(args, attr, val)
        _set_m6("--card-dim", "card_dim", 160)
        _set_m6("--set-encoder", "set_encoder", "count_set")
        _set_m6("--set-attention", "set_attention", 1)
        _set_m6("--set-queries", "set_queries", 20)
        _set_m6("--set-count-queries", "set_count_queries", 6)
        _set_m6("--count-set-q-bias-init", "count_set_q_bias_init", -1.5)
        _set_m6("--syn-mix-mult", "syn_mix_mult", 4)
        _set_m6("--attention-heads", "attention_heads", 4)
        _set_m6("--map-cell-dim", "map_cell_dim", 80)
        _set_m6("--hex-gnn-layers", "hex_gnn_layers", 3)
        _set_m6("--trunk-hidden", "trunk_hidden", 1280)
        _set_m6("--trunk-blocks", "trunk_blocks", 4)
        _set_m6("--state-dim", "state_dim", 448)
        _set_m6("--val-trunk-hidden", "val_trunk_hidden", 896)
        _set_m6("--val-trunk-blocks", "val_trunk_blocks", 3)
        _set_m6("--option-dim", "option_dim", 256)
        _set_m6("--pol-hidden", "pol_hidden", 320)
        _set_m6("--value-head", "value_head", "hl_gauss")
        _set_m6("--val-enc-grad-scale", "val_enc_grad_scale", 0.10)
        _set_m6("--logit-z-coef", "logit_z_coef", 0.0015)
        _set_m6("--intra-logit-z-weight", "intra_logit_z_weight", 0.05)
        _set_m6("--aux-coef", "aux_coef", 0.02)
        _set_m6("--aux-boot-weight", "aux_boot_weight", 0.25)
        _set_m6("--inc-aux-world-coef", "inc_aux_world_coef", 0.05)
        _set_m6("--obs-val-coef", "obs_val_coef", 0.0)
        _set_m6("--uow-floor-tau", "uow_floor_tau", 0.0)
        args.hex_use_3hop = True
        args.hex_pure_rings = True
        args.no_map_layer_scale = True
        if "--map-use-norm" not in argv_set:
            args.map_use_norm = False
        args.map_out_norm = True
        args.use_hex_state_film = True
        args.use_option_film = True
        if args.m6_pro_ce_lite:
            _set_m6("--cross-entity-version", "cross_entity_version", 2)
            _set_m6("--cross-entity-dim", "cross_entity_dim", 192)
            _set_m6("--cross-entity-layers", "cross_entity_layers", 1)
            args.use_cross_entity = True
            if not args.cross_entity_back_attn:
                args.no_cross_entity_back_attn = True
        else:
            args.use_cross_entity = False
        args.use_v19_map_features = True
        args.use_policy_moe = False
        args.use_aux_heads = True
        args.no_aux_scalars = True
        args.use_inc_aux = True
        args.no_inc_aux_pol = True
        args.decouple_uow_ent = True

    if args.resume and args.init_from:
        raise ValueError("Cannot specify both --resume and --init-from!")
    if args.fixed_opp_ckpts.strip() and args.opp_ladder_ckpts.strip():
        raise ValueError("Cannot specify both --fixed-opp-ckpts and --opp-ladder-ckpts!")
    if args.ext_opp_ckpts.strip() and (args.fixed_opp_ckpts.strip() or args.opp_ladder_ckpts.strip()):
        raise ValueError("Cannot combine --ext-opp-ckpts (coexisting mode) with legacy --fixed-opp-ckpts / --opp-ladder-ckpts!")
    if args.win_speed_mode == "win_only" and args.win_speed_coef > 0.0 and args.pool_fraction < 1.0 - 1e-6:
        raise ValueError("--win-speed-mode win_only is non-zero-sum and requires --pool-fraction 1.0 (100% VsOpponent, zero SelfPlay sign-flip)!")
    _dev_span = max(1, int(args.eval_deals), int(args.opp_ladder_eval_deals))
    _train_span = max(1, int(args.num_pools) * int(args.envs_per_pool))
    for _s_name, _s_lo, _s_span in (
        ("--seed", int(args.seed), _train_span),
        ("--dev-seed-base", int(args.dev_seed_base), _dev_span),
    ):
        _s_hi = _s_lo + _s_span - 1
        for _f_lo, _f_hi in ((20261200, 20261299), (20262000, 20264499)):
            if max(_s_lo, _f_lo) <= min(_s_hi, _f_hi):
                raise ValueError(
                    f"{_s_name}={_s_lo} (span={_s_span}, [{_s_lo}..{_s_hi}]) overlaps SACRED HOLDOUT range "
                    f"[{_f_lo}..{_f_hi}]! Refusing contaminated run."
                )

    if float(getattr(args, "obs_val_coef", 0.0)) <= 0.0 and float(getattr(args, "inc_aux_obs_coef", 0.0)) > 0.0:
        print(f"[INFO] Zeroing dead --inc-aux-obs-coef={args.inc_aux_obs_coef} because --obs-val-coef={args.obs_val_coef} <= 0 (RT-13)")
        args.inc_aux_obs_coef = 0.0

    assert_valid_combined_rgsc_probs(
        float(args.rgsc_restart_prob), float(args.search_rgsc_prob), max_total=0.35
    )
    if args.arch in ("arkos22_es", "v21_fp"):
        args.enc_v21 = True
        argv_a22 = {a.split("=", 1)[0] for a in sys.argv[1:] if a.startswith("--")}
        if "--intra-logit-z-weight" not in argv_a22:
            args.intra_logit_z_weight = 0.05
        args.decouple_uow_ent = True
        if args.arch == "v21_fp":
            if "--vrl-head-type" in argv_a22 and str(args.vrl_head_type).strip().lower() != "mse":
                raise ValueError("--arch v21_fp enforces scalar MSE v_rl (refusing --vrl-head-type != mse)!")
            args.vrl_head_type = "mse"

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

    if args.arch in ("arkos22_es", "v21_fp"):
        def _run_a22() -> None:
            run_arkos22_ppo_main(args, device, use_bf16, run_dir)

        if device.type == "cuda" and not bool(args.no_gpu_lock):
            with gpu_heavy_lock(f"Arkos22 PPO train {run_dir.name}", vram_est_gb=6.0):
                _run_a22()
        else:
            _run_a22()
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
        resume_league_state: dict[str, Any] | None = None
        resume_mixed_opp_state: dict[str, Any] | None = None
        resume_branch_ema: dict[str, float] | None = None
        resume_branch_lam: dict[str, float] | None = None
        resume_uow_floor: dict[str, float] | None = None
        obs_freshly_attached = False
        hl_auto_freeze_pol = False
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
            _res_fast_pfx: tuple[str, ...] = ()
            _res_fast_slices: tuple[tuple[str, tuple[slice, ...]], ...] = ()
            if bool(getattr(model, "enc_v20", False)):
                _res_fast_pfx = tuple(f"{pfx}." for pfx in V20_SIDE_PREFIXES)
                _res_fast_slices = (
                    ("card_context.weight", (slice(None), slice(9, int(model._set_extra_dim)))),
                    ("map_cell.weight", (slice(None), slice(13, int(model._dyn_cell_dim)))),
                    ("opt_dense.weight", (slice(None), slice(15, int(model._opt_num_dim)))),
                )
            ema = ModelEMA(
                model,
                decay=args.ema_decay,
                obs_warmup=obs_freshly_attached,
                extra_fast_prefixes=_res_fast_pfx,
                extra_fast_slices=_res_fast_slices,
            )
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
                if "ema_slice_updates" in ckpt_raw:
                    ema.slice_updates = int(ckpt_raw["ema_slice_updates"])
            if fixed_board_id is None:
                ema.ema.fixed_board_id = None
                ema.ema.cfg["fixed_board_id"] = None
            total_dec = int(meta.get("total_decisions", 0))
            update_idx = int(meta.get("update", 0))
            resume_ladder_idx = int(meta.get("ladder_idx", 0))
            resume_league_state = meta.get("league_state")
            resume_mixed_opp_state = meta.get("mixed_opp_state")
            resume_branch_ema = meta.get("branch_ema")
            resume_branch_lam = meta.get("branch_lam")
            resume_uow_floor = meta.get("uow_floor")
        elif args.init_from:
            src_model, init_meta = load_ppo_checkpoint(args.init_from, torch.device("cpu"), use_ema=True)
            # Clear any probe ban mask when warm-starting a Free5 student!
            src_model.ban_upgrade_word_id = -1
            src_model.ban_upgrade_card = ""
            v20_grafted = False
            opt_film_grafted = False
            hl_critic_grafted = False
            if args.graft_v20:
                src_model, v20_grafted = graft_v20(
                    src_model,
                    enc_v20=True,
                    use_v20_public_history=bool(args.use_v20_public_history),
                    v20_side_hidden=int(args.v20_side_hidden),
                )
            if args.graft_option_film:
                src_model, opt_film_grafted = graft_option_film(src_model)
            if args.graft_hl_gauss:
                hl_tgt_gs = float(args.val_enc_grad_scale) if float(args.val_enc_grad_scale) >= 0.0 else 0.10
                src_model, hl_critic_grafted = graft_hl_gauss_critic(
                    src_model,
                    val_bins=int(getattr(src_model, "val_bins", 51)),
                    margin_bins=int(getattr(src_model, "margin_bins", 51)),
                    val_sigma_ratio=float(getattr(src_model, "val_sigma_ratio", 0.75)),
                    margin_sigma_ratio=float(getattr(src_model, "margin_sigma_ratio", 0.75)),
                    val_enc_grad_scale=hl_tgt_gs,
                )
                if hl_critic_grafted and float(args.hl_critic_warmup_m) <= 0.0 and (not bool(args.allow_zero_hl_warmup)):
                    args.hl_critic_warmup_m = 10.0
                    hl_auto_freeze_pol = True
                    print(
                        f"[GRAFT-HL GUARD] Freshly grafted 51-bin HL-Gauss critic with --hl-critic-warmup-m=0.0! "
                        f"Auto-setting --hl-critic-warmup-m=10.0 (+ramp={args.hl_critic_ramp_m:.1f}M, freeze_policy=True) "
                        f"to prevent cold-critic GAE policy corruption (pass --allow-zero-hl-warmup to override).",
                        flush=True,
                    )
            elif float(args.val_enc_grad_scale) >= 0.0:
                src_model.val_enc_grad_scale = float(args.val_enc_grad_scale)
                src_model.cfg["val_enc_grad_scale"] = float(args.val_enc_grad_scale)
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
            ema_fast_pfx: tuple[str, ...] = ()
            ema_fast_slices: tuple[tuple[str, tuple[slice, ...]], ...] = ()
            if v20_grafted or bool(getattr(model, "enc_v20", False)):
                ema_fast_pfx = ema_fast_pfx + tuple(f"{pfx}." for pfx in V20_SIDE_PREFIXES)
                if bool(getattr(model, "enc_v20", False)):
                    ema_fast_slices = (
                        ("card_context.weight", (slice(None), slice(9, int(model._set_extra_dim)))),
                        ("map_cell.weight", (slice(None), slice(13, int(model._dyn_cell_dim)))),
                        ("opt_dense.weight", (slice(None), slice(15, int(model._opt_num_dim)))),
                    )
            if hl_critic_grafted:
                ema_fast_pfx = ema_fast_pfx + ("val_head.", "mgn_head.")
            if opt_film_grafted:
                ema_fast_pfx = ema_fast_pfx + ("pol_state_gate.", "pol_opt_gate.", "pol_opt_gate_norm.")
            ema_init_u = int(args.ema_init_updates) if int(args.ema_init_updates) >= 0 else 1000
            ema = ModelEMA(
                model,
                decay=args.ema_decay,
                init_updates=ema_init_u,
                obs_warmup=obs_freshly_attached,
                extra_fast_prefixes=ema_fast_pfx,
                extra_fast_slices=ema_fast_slices,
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
            graft_tags = []
            if v20_grafted:
                graft_tags.append(
                    f"graft_v20(hist={bool(getattr(model, 'use_v20_public_history', False))},side={int(getattr(model, 'v20_side_hidden', V20_SIDE_HIDDEN))})"
                )
            if opt_film_grafted:
                graft_tags.append("graft_option_film(zero_init=True)")
            if hl_critic_grafted:
                graft_tags.append(
                    f"graft_hl_gauss(51bin,tgt_gs={model.val_enc_grad_scale:.2f},warm={args.hl_critic_warmup_m:.1f}M+{args.hl_critic_ramp_m:.1f}M)"
                )
            g_str = (" | " + " + ".join(graft_tags)) if graft_tags else ""
            print(
                f"[INIT-FROM] Loaded EMA weights from {args.init_from} "
                f"(src_dec={int(init_meta.get('total_decisions', 0)):,}) -> reset AdamW/step/dec=0, "
                f"ema_init_updates={ema.updates}{obs_tag}{g_str}",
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
                state_dim=args.state_dim,
                option_dim=args.option_dim,
                pol_hidden=args.pol_hidden,
                trunk_hidden=args.trunk_hidden,
                trunk_blocks=args.trunk_blocks,
                val_trunk_hidden=(int(args.val_trunk_hidden) if int(args.val_trunk_hidden) > 0 else None),
                val_trunk_blocks=(int(args.val_trunk_blocks) if int(args.val_trunk_blocks) > 0 else None),
                set_encoder=args.set_encoder,
                set_attention=args.set_attention,
                set_queries=args.set_queries,
                set_count_queries=(int(args.set_count_queries) if int(args.set_count_queries) >= 0 else None),
                count_set_q_bias_init=float(args.count_set_q_bias_init),
                syn_mix_mult=int(args.syn_mix_mult),
                attention_heads=args.attention_heads,
                map_cell_dim=args.map_cell_dim,
                hex_gnn_layers=args.hex_gnn_layers,
                hex_use_3hop=args.hex_use_3hop,
                hex_pure_rings=bool(args.hex_pure_rings),
                fixed_board_id=fixed_board_id,
                map_layer_scale=(not args.no_map_layer_scale),
                map_use_norm=args.map_use_norm,
                map_out_norm=bool(args.map_out_norm),
                use_hex_state_film=bool(args.use_hex_state_film),
                value_head=args.value_head,
                vp_skip_init=args.vp_skip_init,
                val_enc_grad_scale=val_enc_scale,
                privileged_value=True,
                use_obs_value=args.use_obs_value,
                obs_trunk_full=(not args.no_obs_trunk_full),
                obs_val_dropout=(args.obs_val_dropout if args.obs_val_dropout > 0.0 else None),
                use_aux_heads=args.use_aux_heads,
                use_aux_scalars=(not args.no_aux_scalars),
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
                use_inc_aux_pol=(not args.no_inc_aux_pol),
                use_cross_entity=bool(args.use_cross_entity),
                cross_entity_version=int(args.cross_entity_version),
                cross_entity_dim=int(args.cross_entity_dim),
                cross_entity_layers=int(args.cross_entity_layers),
                cross_entity_back_attn=(bool(args.cross_entity_back_attn) or (not args.no_cross_entity_back_attn)),
                decouple_uow_ent=bool(args.decouple_uow_ent),
                enc_v20=bool(args.enc_v20 or args.use_v20_public_history),
                use_v20_public_history=bool(args.use_v20_public_history),
                v20_side_hidden=int(args.v20_side_hidden),
            ).to(device)
            ema_init_u = max(0, int(args.ema_init_updates)) if int(args.ema_init_updates) >= 0 else 0
            ema = ModelEMA(model, decay=args.ema_decay, init_updates=ema_init_u)
            total_dec = 0
            update_idx = 0

        # Apply optional hard branchless upgrade ban (`--ban-upgrade-card`) to model & EMA.
        # Must happen BEFORE `_compile_net_submodules`, `CudaGraphRolloutRunner`, and PFSP `copy.deepcopy(ema.ema)`!
        ban_card_arg = str(getattr(args, "ban_upgrade_card", "") or "").strip().lower()
        if ban_card_arg == "none":
            model.ban_upgrade_word_id = -1
            model.ban_upgrade_card = ""
            ema.ema.ban_upgrade_word_id = -1
            ema.ema.ban_upgrade_card = ""
        elif ban_card_arg:
            ban_wid = int(encode.WORD_INDEX.get(ban_card_arg, -1))
            if ban_wid < 0:
                raise ValueError(f"Unknown --ban-upgrade-card={ban_card_arg!r}")
            model.ban_upgrade_word_id = ban_wid
            model.ban_upgrade_card = ban_card_arg
            ema.ema.ban_upgrade_word_id = ban_wid
            ema.ema.ban_upgrade_card = ban_card_arg
        elif args.resume:
            # Preserve checkpoint's saved ban on EMA too (loaded onto `model` by `load_ppo_checkpoint`).
            ema.ema.ban_upgrade_word_id = int(getattr(model, "ban_upgrade_word_id", -1))
            ema.ema.ban_upgrade_card = str(getattr(model, "ban_upgrade_card", ""))
        if int(getattr(model, "ban_upgrade_word_id", -1)) >= 0:
            print(
                f"[BAN-UPGRADE] Active hard mask: card={model.ban_upgrade_card!r} "
                f"(word_id={model.ban_upgrade_word_id}) -> propagated to model, EMA, and PFSP snapshots!",
                flush=True,
            )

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

        target_val_enc_grad_scale = float(model.val_enc_grad_scale)
        # AdamW (NEVER `fused=True` on ROCm/HIP per #11 §3.3!)
        need_split_pol_val = bool(
            (float(args.init_pol_warmup_m) > 0.0 and abs(float(args.init_pol_lr_mult) - 1.0) >= 1e-6)
            or float(args.hl_critic_warmup_m) > 0.0
        )
        optimizer, use_fused_adam = build_ppo_optimizer(
            model,
            lr=args.lr,
            val_lr_mult=args.val_lr_mult,
            weight_decay=args.weight_decay,
            fused_adam=args.fused_adam,
            device=device,
            train_obs_value=train_obs_value,
            train_inc_aux_pol=bool(model.use_inc_aux and args.inc_aux_pol_coef > 0.0),
            split_pol_val=need_split_pol_val,
            v20_lr_mult=float(args.v20_lr_mult),
        )
        anchor_net: FastArkNovaPPONet | None = None
        if args.anchor_ckpt.strip() and float(args.anchor_kl_start) > 0.0:
            anchor_net, _anc_meta = load_ppo_checkpoint(args.anchor_ckpt.strip(), device, use_ema=True)
            if fixed_board_id is None:
                anchor_net.fixed_board_id = None
                anchor_net.cfg["fixed_board_id"] = None
                assert anchor_net.fixed_board_id is None and anchor_net.cfg.get("fixed_board_id") is None
            anchor_net.eval()
            for _p in anchor_net.parameters():
                _p.requires_grad_(False)
            print(
                f"[ANCHOR-KL] Loaded frozen anchor {args.anchor_ckpt.strip()} "
                f"(kl={args.anchor_kl_start:.4f} -> 0 @ {args.anchor_kl_end_m:.1f}M, fixed_bid={anchor_net.fixed_board_id})",
                flush=True,
            )
        if ckpt_raw is not None and "optimizer" in ckpt_raw:
            if obs_freshly_attached:
                print("[RESUME] Fresh obs_value_trunk attached -> starting fresh AdamW state.", flush=True)
            else:
                try:
                    target_pg_meta = [
                        (float(pg.get("lr_mult", 1.0)), float(pg.get("weight_decay", 0.0)))
                        for pg in optimizer.param_groups
                    ]
                    optimizer.load_state_dict(ckpt_raw["optimizer"])
                    for pg, (tgt_mult, tgt_wd) in zip(optimizer.param_groups, target_pg_meta):
                        pg["fused"] = bool(use_fused_adam)
                        pg["lr_mult"] = tgt_mult
                        pg["weight_decay"] = tgt_wd
                    # Non-fused AdamW (ROCm/eager): keep scalar `step` on CPU to avoid ~90 `.item()` sync stalls/mb!
                    # Fused AdamW (NVIDIA CUDA): PyTorch requires `step` tensors on CUDA.
                    for st in optimizer.state.values():
                        if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor):
                            if use_fused_adam and not st["step"].is_cuda:
                                st["step"] = st["step"].to(device)
                            elif (not use_fused_adam) and st["step"].is_cuda:
                                st["step"] = st["step"].cpu()
                except ValueError as exc:
                    print(f"[RESUME WARN] Optimizer param-group mismatch ({exc}); continuing with fresh AdamW.", flush=True)
        ckpt_raw = None

        any_submod_compile = bool(
            args.compile_set_blocks
            or args.compile_hex_gnn
            or args.compile_cross_entity
            or args.compile_trunks
        )
        if device.type == "cuda" and (any_submod_compile or args.compile_score_opts):
            _compile_net_submodules(
                model,
                compile_set_blocks=args.compile_set_blocks,
                compile_hex_gnn=args.compile_hex_gnn,
                compile_cross_entity=args.compile_cross_entity,
                compile_trunks=args.compile_trunks,
                compile_score_opts=args.compile_score_opts,
                include_value_trunk=True,
            )

        is_rocm_dev = bool(getattr(torch.version, "hip", None))
        has_force_eager = hasattr(getattr(torch, "compiler", None), "set_stance")
        use_rollout_cg = (
            device.type == "cuda"
            and (
                args.rollout_cuda_graph == "on"
                or (args.rollout_cuda_graph == "auto" and not is_rocm_dev)
            )
            and (has_force_eager or not any_submod_compile)
        )
        cg_b_buckets = tuple(
            sorted(set(CudaGraphRolloutRunner.DEFAULT_BATCH_BUCKETS) | {int(args.envs_per_pool)})
        )
        shared_cg_pool: Any | None = None
        shared_cg_stream: torch.cuda.Stream | None = None
        if use_rollout_cg:
            shared_cg_pool, shared_cg_stream = CudaGraphRolloutRunner.create_shared_resources(device)

        ext_opp_mgr: ExternalOpponentManager | None = None
        mixed_opp_orch: MixedOpponentOrchestrator | None = None
        if args.ext_opp_ckpts.strip():
            e_ckpts = [c.strip() for c in args.ext_opp_ckpts.split(",") if c.strip()]
            e_fracs = (
                [float(x.strip()) for x in args.ext_opp_fracs.split(",") if x.strip()]
                if args.ext_opp_fracs.strip()
                else [0.10] * len(e_ckpts)
            )
            if len(e_fracs) != len(e_ckpts):
                raise ValueError(f"--ext-opp-fracs len {len(e_fracs)} != --ext-opp-ckpts len {len(e_ckpts)}")
            mixed_opp_orch = MixedOpponentOrchestrator(
                pfsp_template=(ema.ema if args.pool_fraction > 0.0 else None),
                pfsp_frac=args.pool_fraction,
                pfsp_start_decisions=args.pool_start_decisions,
                ext_ckpt_paths=e_ckpts,
                ext_fracs=e_fracs,
                ext_start_decisions=args.ext_opp_start_decisions,
                ext_anneal_start_m=args.ext_opp_anneal_start_m,
                ext_anneal_end_m=args.ext_opp_anneal_end_m,
                ext_retire_wr=args.ext_opp_retire_wr,
                ext_retire_min_games=args.ext_opp_retire_min_games,
                encoder_version=args.encoder_version,
                max_seats=model.max_seats,
                device=device,
                use_cuda_graph=use_rollout_cg,
                use_bf16=use_bf16,
                cg_batch_buckets=cg_b_buckets,
                shared_cg_pool=shared_cg_pool,
                shared_cg_stream=shared_cg_stream,
                enc_v20=bool(getattr(model, "enc_v20", False)),
                use_v20_public_history=bool(getattr(model, "use_v20_public_history", False)),
            )
            if resume_mixed_opp_state is not None:
                mixed_opp_orch.load_state_dict(resume_mixed_opp_state)
        elif args.opp_ladder_ckpts.strip():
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
        opp_net: FastArkNovaPPONet | None = None
        if mixed_opp_orch is not None:
            opp_net = mixed_opp_orch.pfsp_net
        elif args.pool_fraction > 0.0:
            if ext_opp_mgr is not None:
                ext_opp_mgr.validate_compatibility(args.encoder_version, model.max_seats)
                opp_nets = ext_opp_mgr.build_pool_nets(args.num_pools, device)
                opp_net = opp_nets[0]
            else:
                opp_net = copy.deepcopy(ema.ema).to(device).eval()
                opp_net.fixed_board_id = fixed_board_id
                opp_net.cfg["fixed_board_id"] = fixed_board_id
                for p in opp_net.parameters():
                    p.requires_grad_(False)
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
            n_restored = restore_league_meta(league, resume_league_state)
            if n_restored > 0:
                print(f"[RESUME] Restored PFSP WR metadata for {n_restored}/{league.size} snapshots.", flush=True)

        max_steps = args.num_pools * args.envs_per_pool * args.horizon
        eff_collect_inc_aux = bool(
            model.use_inc_aux
            and (args.inc_aux_world_coef > 0.0 or args.inc_aux_obs_coef > 0.0 or args.inc_aux_pol_coef > 0.0)
        )
        eff_has_w2_1w = bool(args.w2_1w_prob > 0.0)
        eff_has_upg_explore = bool(args.upg_explore_prob > 0.0)
        eff_enc_v20 = bool(
            args.enc_v20
            or args.graft_v20
            or args.use_v20_public_history
            or getattr(model, "enc_v20", False)
        )
        eff_collect_history = bool(
            args.use_v20_public_history or getattr(model, "use_v20_public_history", False)
        )
        if (eff_enc_v20 or eff_collect_history) and hasattr(model, "strict_v20_inputs"):
            model.strict_v20_inputs = True
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=args.encoder_version,
            privileged=True,
            pack_len_align=args.pack_len_align,
            collect_inc_aux=eff_collect_inc_aux,
            has_w2_1w=eff_has_w2_1w,
            has_upg_explore=eff_has_upg_explore,
            collect_history=eff_collect_history,
            enc_v20=eff_enc_v20,
            collect_v20=eff_enc_v20,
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
        # Fix P1-A: respect `--pool-start-decisions` even for legacy `ext_opp_mgr`!
        init_ext_active = bool(
            ext_opp_mgr is not None
            and args.pool_fraction > 0.0
            and opp_nets is not None
            and total_dec >= args.pool_start_decisions
        )
        # Fix Resume Seed Replay Trap (`#13` Q2): salt `base_seed` with `update_idx` on `--resume`!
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
        asym_excl_maps = ["map0", "plana"] if args.asym_exclude_tier_s else None
        collector = PipelinedPpoCollector(
            envs_per_pool=args.envs_per_pool,
            base_seed=effective_env_seed,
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
            asym_selfplay_prob=init_asym_prob,
            asym_excluded_maps=asym_excl_maps,
            pack_len_align=args.pack_len_align,
            collect_inc_aux=eff_collect_inc_aux,
            rgsc_restart_prob=float(args.rgsc_restart_prob),
            rgsc_min_turn=int(args.rgsc_min_turn),
            rgsc_max_turn=int(args.rgsc_max_turn),
            rgsc_max_buf=int(args.rgsc_max_buf),
            rgsc_selfplay_only=(not bool(args.no_rgsc_selfplay_only)),
            search_rgsc_prob=float(args.search_rgsc_prob),
            search_rgsc_min_turn=int(args.search_rgsc_min_turn),
            search_rgsc_max_turn=int(args.search_rgsc_max_turn),
            search_rgsc_max_buf=int(args.search_rgsc_max_buf),
            collect_history=eff_collect_history,
            enc_v20=eff_enc_v20,
        )
        legacy_search_rgsc_pool: SearchRgscSeedPool | None = None
        legacy_search_rgsc_prob = float(args.search_rgsc_prob)
        if args.search_rgsc_seeds.strip():
            legacy_search_rgsc_pool = SearchRgscSeedPool.load_jsonl(
                args.search_rgsc_seeds.strip(),
                min_turn=int(args.search_rgsc_min_turn),
                max_turn=int(args.search_rgsc_max_turn),
            )
            _s_pushed = collector.inject_search_rgsc_pool(
                legacy_search_rgsc_pool,
                prob=legacy_search_rgsc_prob,
                base_seed=effective_env_seed,
            )
            print(
                f"[SEARCH-RGSC INIT] Loaded {len(legacy_search_rgsc_pool)} clean seeds -> pushed {_s_pushed} "
                f"(prob={legacy_search_rgsc_prob:.3f})",
                flush=True,
            )
        rollout_cg_runner: CudaGraphRolloutRunner | None = (
            CudaGraphRolloutRunner(
                model,
                batch_buckets=cg_b_buckets,
                use_bf16=use_bf16,
                graph_pool=shared_cg_pool,
                capture_stream=shared_cg_stream,
            )
            if use_rollout_cg
            else None
        )
        opp_cg_runners: list[CudaGraphRolloutRunner | None] | dict[int, CudaGraphRolloutRunner | None] | None = None
        if mixed_opp_orch is not None:
            opp_cg_runners = mixed_opp_orch.opp_cg_runners if use_rollout_cg else None
        elif use_rollout_cg and (opp_nets is not None or opp_net is not None):
            olist = opp_nets if ext_opp_mgr is not None else ([opp_net] if opp_net is not None else [])
            opp_cg_runners = [
                (
                    CudaGraphRolloutRunner(
                        on,
                        batch_buckets=cg_b_buckets,
                        use_bf16=use_bf16,
                        graph_pool=shared_cg_pool,
                        capture_stream=shared_cg_stream,
                    )
                    if on is not None
                    else None
                )
                for on in olist
            ]

        n_params = sum(p.numel() for p in model.parameters())
        map_desc = map_pool[0] if len(map_pool) == 1 else f"{len(map_pool)}maps(fixed_bid={model.fixed_board_id})"
        enc_tag = f"v20(hist={eff_collect_history})" if eff_enc_v20 else f"v{args.encoder_version}"
        print(
            f"[ROUTE1-PPO INIT] params={n_params:,} | enc={enc_tag} | maps={map_desc} | "
            f"envs={args.num_pools}x{args.envs_per_pool}x{args.horizon}={max_steps:,}/upd | "
            f"mb={args.minibatch_size} ep={args.epochs}(vep={args.value_epochs},vlrm={args.val_lr_mult:.2f},tkl={args.target_kl:.3f}) | "
            f"pk_align={args.pack_len_align} comp_opts={args.compile_score_opts} cg={use_rollout_cg} obs_v={train_obs_value}(dw={args.obs_distill_weight:.2f}) | "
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
        pfsp_rot_gen = 0
        pfsp_gen_to_snap: dict[int, int] = {}

        def _bind_pfsp_gen(chosen_snap: Any) -> None:
            nonlocal pfsp_rot_gen
            pfsp_rot_gen += 1
            if chosen_snap is not None:
                pfsp_gen_to_snap[pfsp_rot_gen] = int(chosen_snap.snap_id)
                if len(pfsp_gen_to_snap) > 64:
                    oldest_g = min(pfsp_gen_to_snap.keys())
                    pfsp_gen_to_snap.pop(oldest_g, None)
            collector.set_opp_snap_id(1, pfsp_rot_gen)

        if mixed_opp_orch is not None:
            init_groups = mixed_opp_orch.compute_active_groups(total_dec, league.size)
            if mixed_opp_orch.pfsp_net is not None and league.size > 0 and any(oid == 1 for oid, _ in init_groups):
                _chosen0 = league.sample_and_load_opponent(mixed_opp_orch.pfsp_net, device)
                _bind_pfsp_gen(_chosen0)
            if init_groups:
                collector.set_group_fractions(init_groups, immediate=True)
            if args.compile_opp and device.type == "cuda":
                for onet in mixed_opp_orch.opp_nets.values():
                    _compile_net_submodules(
                        onet,
                        compile_set_blocks=args.compile_set_blocks,
                        compile_hex_gnn=args.compile_hex_gnn,
                        compile_cross_entity=args.compile_cross_entity,
                        compile_trunks=args.compile_trunks,
                        compile_score_opts=args.compile_score_opts,
                        include_value_trunk=False,
                    )
            print(
                f"[MIXED-OPP INIT] groups={mixed_opp_orch.group_labels} active_now={init_groups} "
                f"pool_fracs={collector._pool_fracs} compile_opp={args.compile_opp} "
                f"pfsp_start={args.pool_start_decisions/1e6:.0f}M ext_start={args.ext_opp_start_decisions/1e6:.0f}M "
                f"retire_wr={args.ext_opp_retire_wr:.2f}",
                flush=True,
            )
        elif init_ext_active and ext_opp_mgr is not None and opp_nets is not None:
            collector.set_pool_fraction(args.pool_fraction)
            ext_opp_mgr.apply_initial(opp_nets, collector._pool_fracs, device)
            if args.compile_opp and device.type == "cuda":
                for p_i, onet in enumerate(opp_nets):
                    if onet is not None and p_i < len(collector._pool_fracs) and collector._pool_fracs[p_i] > 0.0:
                        _compile_net_submodules(
                            onet,
                            compile_set_blocks=args.compile_set_blocks,
                            compile_hex_gnn=args.compile_hex_gnn,
                            compile_cross_entity=args.compile_cross_entity,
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
                compile_cross_entity=args.compile_cross_entity,
                compile_trunks=args.compile_trunks,
                compile_score_opts=args.compile_score_opts,
                include_value_trunk=False,
            )

        # Zero-bias R=16x16 env staggering on start/resume (eliminates 80-update synchronization wave!)
        if args.stagger_rounds > 0:
            active_opp_for_stagger = (
                mixed_opp_orch.opp_nets
                if mixed_opp_orch is not None
                else (opp_nets if ext_opp_mgr is not None else opp_net)
            )
            stag_s = collector.stagger_envs(
                model,
                active_opp_for_stagger,
                rounds=int(args.stagger_rounds),
                horizon=int(args.stagger_horizon),
                use_bf16=use_bf16,
                rollout_graph_runner=rollout_cg_runner,
                opp_graph_runners=opp_cg_runners,
            )
            print(
                f"[STAGGER INIT] R={args.stagger_rounds}x{args.stagger_horizon}={args.stagger_rounds*args.stagger_horizon} ticks "
                f"env_seed={effective_env_seed} ({stag_s:.2f}s, stats/audits reset cleanly)",
                flush=True,
            )
            if legacy_search_rgsc_pool is not None and legacy_search_rgsc_prob > 0.0:
                _l_rf_cnt, _l_rf_push = collector.refill_search_rgsc_if_low(
                    legacy_search_rgsc_pool,
                    prob=legacy_search_rgsc_prob,
                    base_seed=effective_env_seed,
                )
                if _l_rf_cnt > 0:
                    print(
                        f"[SEARCH-RGSC REFILL post-stagger] refills=+{_l_rf_cnt} (total={collector.search_rgsc_refills}) "
                        f"pushed=+{_l_rf_push}",
                        flush=True,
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
        uow_wrk_accum = 0
        uow_upg_accum = 0
        spon2_free_picks_accum = 0
        spon2_free_total_accum = 0
        spon2_forced_accum = 0
        build2_free_picks_accum = 0
        build2_free_total_accum = 0
        build2_forced_accum = 0
        spon2_rng = np.random.default_rng(args.seed + 7919)

        # 5-card conditional 4u non-plan11 EMA + Damped PI Primal-Dual state (`L_branch_5way`, #89; backward-compat resume!)
        branch_taus_5: tuple[float, float, float, float, float] = (
            float(args.branch_tau_an),
            float(args.branch_tau_bu),
            float(args.branch_tau_ca),
            float(args.branch_tau_as),
            float(args.branch_tau_sp),
        )
        branch_emas = [
            float((resume_branch_ema or {}).get(f"f_{BRANCH_CARD_KEYS[k]}", BRANCH_DEFAULT_EMA[k]))
            for k in range(5)
        ]
        branch_lams = [
            float((resume_branch_lam or {}).get(BRANCH_CARD_KEYS[k], 0.0))
            for k in range(5)
        ]
        branch_coma_active = False
        branch_non11_buf_cnts = [0.0, 0.0, 0.0, 0.0, 0.0]
        branch_non11_buf_n4u = 0
        branch_non11_buf_usum = 0.0
        branch_non11_buf_n = 0
        # 2-CP UOW upgrade-floor PI state (`#62` Guard #1: init `ema = 1.0`, NEVER `0.50` -> 0.0 loss during warmup!)
        uow_floor_ema = float((resume_uow_floor or {}).get("ema", 1.0))
        uow_floor_lam = float((resume_uow_floor or {}).get("lam", 0.0))
        uow_floor_buf_upg = 0
        uow_floor_buf_wrk = 0

        # Stability & kill-switch trackers
        lr_recovery_left = 0
        kl_abort_win: deque[int] = deque(maxlen=20)
        high_z_streak = 0
        high_rms_streak = 0
        low_upg_streak = 0
        opp_cg_warned = False
        asym_activated = init_asym_prob > 0.0

        def _build_save_meta(**extra: Any) -> dict[str, Any]:
            m: dict[str, Any] = {
                "update": update_idx,
                "total_decisions": total_dec,
                "margin_reward_coef": cur_mgn_coef,
                "win_speed_coef": cur_win_speed,
                "ladder_idx": (ext_opp_mgr.ladder_idx if ext_opp_mgr is not None else 0),
                "branch_ema": {f"f_{BRANCH_CARD_KEYS[k]}": round(branch_emas[k], 6) for k in range(5)},
                "branch_lam": {BRANCH_CARD_KEYS[k]: round(branch_lams[k], 6) for k in range(5)},
                "uow_floor": {"ema": round(uow_floor_ema, 6), "lam": round(uow_floor_lam, 6)},
                "league_state": export_league_meta(league),
            }
            if mixed_opp_orch is not None:
                m["mixed_opp_state"] = mixed_opp_orch.state_dict()
            m.update(extra)
            return m

        def _get_opp_cg_counts() -> tuple[int, int]:
            if mixed_opp_orch is not None:
                return mixed_opp_orch.opp_cg_stats()
            if isinstance(opp_cg_runners, (list, tuple)):
                h = fb = 0
                seen: set[int] = set()
                for r in opp_cg_runners:
                    if r is not None and id(r) not in seen:
                        seen.add(id(r))
                        h += int(r.graph_hits)
                        fb += int(r.eager_fallbacks)
                return h, fb
            return 0, 0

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
                            meta=_build_save_meta(mem_abort=True),
                        )
                        raise RuntimeError(f"Aborting (saved latest.pt): MemAvailable dropped below 4.0 GiB ({mem_available_gib():.2f} GiB)!")

                # Delayed Tier-Stratified `asym_selfplay_prob` activation (e.g. 0.0 -> 0.15 at 300M!)
                if (not asym_activated) and args.asym_selfplay_prob > 0.0 and float(total_dec) >= float(args.asym_start_m) * 1e6:
                    collector.set_asym_selfplay_prob(float(args.asym_selfplay_prob))
                    asym_activated = True
                    print(
                        f"[ASYM-SP ACTIVE] dec={total_dec/1e6:.2f}M prob={args.asym_selfplay_prob:.2f} "
                        f"excluded={asym_excl_maps or []}",
                        flush=True,
                    )

                # Enable/rotate opponents: Coexisting MixedOpponentOrchestrator OR legacy ExternalOpponentManager OR pure PFSP
                if mixed_opp_orch is not None:
                    active_groups = mixed_opp_orch.compute_active_groups(total_dec, league.size)
                    pfsp_is_active = any(oid == 1 for oid, _ in active_groups)
                    if pfsp_is_active and mixed_opp_orch.pfsp_net is not None:
                        if pfsp_rot_gen == 0 or updates_since_rotate >= args.pool_rotate_every or league.active_is_dominated:
                            _ch = league.sample_and_load_opponent(mixed_opp_orch.pfsp_net, device)
                            _bind_pfsp_gen(_ch)
                            updates_since_rotate = 0
                    collector.set_group_fractions(active_groups, immediate=False)
                elif ext_opp_mgr is not None:
                    if args.pool_fraction > 0.0 and opp_nets is not None and total_dec >= args.pool_start_decisions:
                        if collector.active_pool_frac == 0.0:
                            collector.set_pool_fraction(args.pool_fraction)
                            ext_opp_mgr.apply_initial(opp_nets, collector._pool_fracs, device)
                            updates_since_rotate = 0
                        elif updates_since_rotate >= args.pool_rotate_every:
                            if ext_opp_mgr.maybe_rotate(opp_nets, collector._pool_fracs, device):
                                updates_since_rotate = 0
                elif (
                    args.pool_fraction > 0.0
                    and opp_net is not None
                    and total_dec >= args.pool_start_decisions
                    and league.size > 0
                ):
                    if collector.active_pool_frac == 0.0:
                        _ch = league.sample_and_load_opponent(opp_net, device)
                        _bind_pfsp_gen(_ch)
                        collector.set_pool_fraction(args.pool_fraction)
                        updates_since_rotate = 0
                    elif updates_since_rotate >= args.pool_rotate_every or league.active_is_dominated:
                        _ch = league.sample_and_load_opponent(opp_net, device)
                        _bind_pfsp_gen(_ch)
                        updates_since_rotate = 0

                cur_lr_base = lr_schedule(
                    total_dec,
                    update_idx,
                    lr_max=args.lr,
                    lr_min=args.lr_min,
                    warmup_updates=args.lr_warmup_updates,
                    total_decisions=args.schedule_decisions,
                    decay_start_frac=args.lr_decay_start,
                )
                cur_lr = cur_lr_base * (0.5 if lr_recovery_left > 0 else 1.0)
                if lr_recovery_left > 0:
                    lr_recovery_left -= 1
                pol_warm_scale = 1.0
                cur_freeze_policy = False
                if float(args.hl_critic_warmup_m) > 0.0:
                    hl_p0 = 0.0 if hl_auto_freeze_pol else (float(args.init_pol_lr_mult) if float(args.init_pol_lr_mult) < 1.0 else 0.0)
                    eff_val_gs, hl_pol_scale, cur_freeze_policy = compute_hl_critic_warmup_schedule(
                        total_dec,
                        warmup_m=float(args.hl_critic_warmup_m),
                        ramp_m=float(args.hl_critic_ramp_m),
                        target_val_enc_grad_scale=target_val_enc_grad_scale,
                        init_pol_lr_mult=hl_p0,
                    )
                    model.val_enc_grad_scale = float(eff_val_gs)
                    pol_warm_scale = float(hl_pol_scale)
                elif float(args.init_pol_warmup_m) > 0.0 and float(args.init_pol_lr_mult) < 1.0:
                    _pf = min(1.0, max(0.0, float(total_dec) / (float(args.init_pol_warmup_m) * 1e6)))
                    pol_warm_scale = float(args.init_pol_lr_mult) + (1.0 - float(args.init_pol_lr_mult)) * _pf
                for pg in optimizer.param_groups:
                    _role_mult = pol_warm_scale if pg.get("role") == "pol" else 1.0
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0)) * _role_mult
                cur_ent = piecewise_ent_schedule(
                    total_dec,
                    args.ent_start,
                    args.ent_mid,
                    args.ent_end,
                    int(round(args.ent_mid_m * 1e6)),
                    args.schedule_decisions,
                )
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
                if args.build2_force_prob > 0.0:
                    bf_s = args.build2_force_anneal_start_m * 1e6
                    bf_e = max(bf_s + 1.0, args.build2_force_anneal_end_m * 1e6)
                    if total_dec <= bf_s:
                        cur_build2_force = float(args.build2_force_prob)
                    elif total_dec >= bf_e:
                        cur_build2_force = 0.0
                    else:
                        cur_build2_force = float(args.build2_force_prob) * (1.0 - (float(total_dec) - bf_s) / (bf_e - bf_s))
                else:
                    cur_build2_force = 0.0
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
                cur_branch_coef, cur_branch_us = compute_branch_pi_gains_5way(
                    total_dec=total_dec,
                    branch_coef=float(args.branch_coef),
                    anneal_start_m=float(args.branch_anneal_start_m),
                    anneal_end_m=float(args.branch_anneal_end_m),
                    emas=branch_emas,
                    lams=branch_lams,
                    taus=branch_taus_5,
                    eta_up=float(args.branch_lam_eta),
                    kp=float(args.branch_kp),
                    lam_max=float(args.branch_lam_max),
                    coma_active=branch_coma_active,
                )
                cur_uow_floor_u = compute_uow_floor_gain(
                    total_dec=total_dec,
                    tau_uow=float(args.uow_floor_tau),
                    anneal_start_m=float(args.uow_floor_anneal_start_m),
                    anneal_end_m=float(args.uow_floor_anneal_end_m),
                    ema_uow=uow_floor_ema,
                    lam_uow=uow_floor_lam,
                    kp=float(args.uow_floor_kp),
                    lam_max=float(args.uow_floor_lam_max),
                )
                cur_decouple_uow_override: bool | None = (
                    (bool(model.decouple_uow_ent) and float(total_dec) >= float(args.decouple_uow_ent_start_m) * 1e6)
                    if float(args.decouple_uow_ent_start_m) > 0.0
                    else None
                )
                if args.w2_1w_prob > 0.0 and float(total_dec) >= float(args.w2_1w_start_m) * 1e6:
                    w2_s = max(float(args.w2_1w_start_m) * 1e6, float(args.w2_1w_anneal_start_m) * 1e6)
                    w2_e = max(w2_s + 1.0, float(args.w2_1w_anneal_end_m) * 1e6)
                    if float(total_dec) <= w2_s:
                        cur_w2_1w = float(args.w2_1w_prob)
                    elif float(total_dec) >= w2_e:
                        cur_w2_1w = 0.0
                    else:
                        cur_w2_1w = float(args.w2_1w_prob) * (1.0 - (float(total_dec) - w2_s) / (w2_e - w2_s))
                else:
                    cur_w2_1w = 0.0
                if args.upg_explore_prob > 0.0:
                    ue_s = float(args.upg_explore_anneal_start_m) * 1e6
                    ue_e = float(args.upg_explore_anneal_end_m) * 1e6
                    if ue_e <= ue_s or float(total_dec) <= ue_s:
                        cur_upg_explore = float(args.upg_explore_prob)
                    elif float(total_dec) >= ue_e:
                        cur_upg_explore = 0.0
                    else:
                        cur_upg_explore = float(args.upg_explore_prob) * (1.0 - (float(total_dec) - ue_s) / (ue_e - ue_s))
                else:
                    cur_upg_explore = 0.0
                cur_inc_boot_w = (
                    float(args.inc_aux_boot_weight)
                    if (eff_collect_inc_aux and args.inc_aux_boot_weight > 0.0 and total_dec >= int(round(args.inc_aux_boot_warmup_m * 1e6)))
                    else 0.0
                )
                active_opp_dispatch = (
                    mixed_opp_orch.opp_nets
                    if mixed_opp_orch is not None
                    else (opp_nets if ext_opp_mgr is not None else opp_net)
                )
                t_upd0 = time.perf_counter()
                r_stats = collector.collect_rollout(
                    rollout_buf,
                    model,
                    active_opp_dispatch,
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
                    upg_explore_prob=cur_upg_explore,
                    build2_force_prob=cur_build2_force,
                    track_build2=(args.build2_force_prob > 0.0),
                    collect_history=eff_collect_history,
                )
                cur_anchor_kl_coef = (
                    float(args.anchor_kl_start) * max(0.0, 1.0 - float(total_dec) / max(1.0, float(args.anchor_kl_end_m) * 1e6))
                    if (
                        anchor_net is not None
                        and float(args.anchor_kl_start) > 0.0
                        and float(args.anchor_kl_end_m) > 0.0
                        and float(total_dec) < float(args.anchor_kl_end_m) * 1e6
                    )
                    else 0.0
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
                    forced_pol_zero_steps=r_stats.get("all_forced_steps") or None,
                    upg_rkl_coef=cur_upg_rkl,
                    upg_rkl_q_weighted=bool(args.upg_rkl_q_weighted),
                    branch_coef=cur_branch_coef,
                    branch_deltas=cur_branch_us,
                    branch_phi_log=float(args.branch_phi_log),
                    uow_floor_u=cur_uow_floor_u,
                    uow_floor_phi_log=float(args.uow_floor_phi_log),
                    decouple_uow_ent_override=cur_decouple_uow_override,
                    w2_1w_active=(cur_w2_1w > 0.0),
                    upg_explore_active=(cur_upg_explore > 0.0),
                    moe_balance_coef=(float(args.moe_balance_coef) if model.use_policy_moe else 0.0),
                    inc_aux_world_coef=(float(args.inc_aux_world_coef) if eff_collect_inc_aux else 0.0),
                    inc_aux_obs_coef=(float(args.inc_aux_obs_coef) if (eff_collect_inc_aux and train_obs_value) else 0.0),
                    inc_aux_pol_coef=(float(args.inc_aux_pol_coef) if eff_collect_inc_aux else 0.0),
                    anchor_net=(anchor_net if cur_anchor_kl_coef > 0.0 else None),
                    anchor_kl_coef=cur_anchor_kl_coef,
                    anchor_kl_exclude_upgrade=bool(args.anchor_kl_exclude_upgrade),
                    clutch_turn_weighting=bool(args.clutch_turn_weighting),
                    clutch_high_turn=int(args.clutch_high_turn),
                    v20_slice_lr_mult=float(args.v20_slice_lr_mult),
                    freeze_policy=bool(cur_freeze_policy),
                )
                is_kl_abort = u_stats.get("kl_abort", 0.0) > 0.5
                if is_kl_abort:
                    kl_abort_win.append(1)
                    lr_recovery_left = 4
                    print(
                        f"[KL-ABORT] u={update_idx+1} dec={total_dec/1e6:.2f}M kl_max={u_stats['kl_max_win']:.4f} "
                        f"-> rolled back theta_0, zeroed exp_avg, skipped EMA, 0.5x LR for 4 updates!",
                        flush=True,
                    )
                else:
                    kl_abort_win.append(0)
                    ema.update(model)
                t_upd1 = time.perf_counter()

                update_idx += 1
                updates_since_rotate += 1
                total_dec += int(r_stats["n_decisions"])
                trunc_accum += int(r_stats["n_trunc"])
                delayed_accum += int(r_stats["delayed_patched"])
                _u_wrk_step = int(r_stats.get("uow_worker", 0))
                _u_upg_step = int(r_stats.get("uow_upgrade", 0))
                uow_wrk_accum += _u_wrk_step
                uow_upg_accum += _u_upg_step
                uow_floor_buf_wrk += _u_wrk_step
                uow_floor_buf_upg += _u_upg_step
                uow_floor_ema, uow_floor_lam, _uow_consumed = update_uow_floor_pi_state(
                    ema_uow=uow_floor_ema,
                    lam_uow=uow_floor_lam,
                    buf_upg=uow_floor_buf_upg,
                    buf_wrk=uow_floor_buf_wrk,
                    tau_uow=float(args.uow_floor_tau),
                    ema_alpha=float(args.uow_floor_ema_alpha),
                    eta_up=float(args.uow_floor_eta),
                    eta_down=float(args.uow_floor_eta_down),
                    lam_max=float(args.uow_floor_lam_max),
                    enabled=(float(args.uow_floor_tau) > 0.0),
                )
                if _uow_consumed:
                    uow_floor_buf_upg = uow_floor_buf_wrk = 0
                spon2_free_picks_accum += int(r_stats.get("spon2_free_picks", 0))
                spon2_free_total_accum += int(r_stats.get("spon2_free_total", 0))
                spon2_forced_accum += len(r_stats.get("spon2_forced_steps") or ())
                build2_free_picks_accum += int(r_stats.get("build2_free_picks", 0))
                build2_free_total_accum += int(r_stats.get("build2_free_total", 0))
                build2_forced_accum += len(r_stats.get("build2_forced_steps") or ())

                audits = collector.drain_audits()
                audits_accum.extend(audits)
                if audits:
                    # Update 5-card conditional 4u non-plan11 EMA & Damped PI Primal-Dual (`L_branch_5way`, #89)
                    for g in audits:
                        if g.get("truncated", False):
                            continue
                        is_sp_g = bool(g.get("is_selfplay", True))
                        l_s = int(g.get("learner_seat", 0))
                        for s_i in ((0, 1) if is_sp_g else (l_s,)):
                            s_map = str(g.get("map_name", "")) if s_i == l_s else str(g.get("opp_map_name", g.get("map_name", "")))
                            if s_map == "plan11":
                                continue
                            umask = int(g["seats"][s_i]["upgrades_mask"])
                            uc = umask.bit_count()
                            branch_non11_buf_usum += float(uc)
                            branch_non11_buf_n += 1
                            if uc >= 4:
                                branch_non11_buf_n4u += 1
                                for k in range(5):
                                    branch_non11_buf_cnts[k] += float((umask >> k) & 1)
                    if branch_non11_buf_n >= 50:
                        (
                            branch_emas,
                            branch_lams,
                            branch_coma_active,
                            consumed_buf,
                        ) = update_branch_pi_state_5way(
                            emas=branch_emas,
                            lams=branch_lams,
                            buf_cnts=branch_non11_buf_cnts,
                            buf_n4u=branch_non11_buf_n4u,
                            buf_usum=branch_non11_buf_usum,
                            buf_n=branch_non11_buf_n,
                            taus=branch_taus_5,
                            ema_alpha=float(args.branch_ema_alpha),
                            eta_up=float(args.branch_lam_eta),
                            eta_down=float(args.branch_lam_eta_down),
                            lam_max=float(args.branch_lam_max),
                            coma_guard_usum=float(args.branch_coma_guard_usum),
                            pi_enabled=(float(args.branch_coef) > 0.0),
                        )
                        if consumed_buf:
                            branch_non11_buf_cnts = [0.0, 0.0, 0.0, 0.0, 0.0]
                            branch_non11_buf_n4u = branch_non11_buf_n = 0
                            branch_non11_buf_usum = 0.0

                if audits and opp_map_pfsp_tracker is not None:
                    opp_map_pfsp_tracker.update(audits)
                    if update_idx % 20 == 0:
                        collector.set_opp_map_weights(opp_map_pfsp_tracker.weights())

                if mixed_opp_orch is not None:
                    retire_msgs = mixed_opp_orch.record_audits(
                        audits, league, pfsp_rot_gen, gen_to_snap=pfsp_gen_to_snap
                    )
                    for rm in retire_msgs:
                        print(rm, flush=True)
                    if args.pool_fraction > 0.0 and total_dec >= args.pool_start_decisions:
                        if league.size == 0 or (update_idx % args.pool_snap_every == 0):
                            league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
                    if args.pool_fraction > 0.0 and total_dec >= next_mile_dec and total_dec >= args.pool_start_decisions:
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                        next_mile_dec += int(args.pool_milestone_every_m * 1e6)
                elif ext_opp_mgr is None:
                    # Exact per-snapshot attribution via `pfsp_gen_to_snap` (zero cross-snap leak AND zero dropped rotation-straddler games!)
                    pfsp_by_snap: dict[int, list[float]] = {}
                    for g in audits:
                        if g.get("is_selfplay", True) or g.get("truncated", False) or g.get("is_rgsc_restart", False):
                            continue
                        if int(g.get("opp_id", 1)) == 1:
                            gid = int(g.get("opp_snap_id", 0))
                            sid = pfsp_gen_to_snap.get(gid)
                            if sid is not None:
                                ls = int(g.get("learner_seat", 0))
                                ws = g.get("winners", [])
                                y = 0.5 if len(ws) > 1 else (1.0 if ls in ws else 0.0)
                                acc = pfsp_by_snap.get(sid)
                                if acc is None:
                                    pfsp_by_snap[sid] = [y, 1.0]
                                else:
                                    acc[0] += y
                                    acc[1] += 1.0
                    for sid, (sw, sg) in pfsp_by_snap.items():
                        league.record_vs_snap(sid, sw, int(sg))
                    if args.pool_fraction > 0.0 and total_dec >= args.pool_start_decisions:
                        if league.size == 0 or (update_idx % args.pool_snap_every == 0):
                            league.add_ema_snapshot(ema.ema, total_dec, milestone=False)
                    if args.pool_fraction > 0.0 and total_dec >= next_mile_dec and total_dec >= args.pool_start_decisions:
                        league.add_ema_snapshot(ema.ema, total_dec, milestone=True)
                        next_mile_dec += int(args.pool_milestone_every_m * 1e6)

                # Automated Hard Kill-Switches (`#11` §5)
                if u_stats.get("logit_z", 0.0) > 8.0:
                    high_z_streak += 1
                else:
                    high_z_streak = 0
                eff_state_rms = max(float(u_stats.get("state_rms", 0.0)), float(u_stats.get("trunk_res_rms", 0.0)))
                if eff_state_rms > 15.0:
                    high_rms_streak += 1
                else:
                    high_rms_streak = 0
                hard_abort_reason = ""
                if sum(kl_abort_win) >= 3:
                    hard_abort_reason = f"kl_abort triggered {sum(kl_abort_win)} times in last 20 updates"
                elif int(u_stats.get("nan_skips", 0)) >= 8:
                    hard_abort_reason = f"nan_skips={int(u_stats['nan_skips'])} >= 8 in one update"
                elif high_z_streak >= 10:
                    hard_abort_reason = f"logit_z={u_stats['logit_z']:.2f} > 8.0 for 10 consecutive updates"
                elif high_rms_streak >= 10:
                    hard_abort_reason = f"state_rms={u_stats['state_rms']:.2f}/trunk_res={u_stats.get('trunk_res_rms', 0.0):.2f} > 15.0 for 10 consecutive updates"
                if hard_abort_reason:
                    save_ppo_checkpoint(
                        run_dir / "emergency_abort.pt",
                        model,
                        ema=ema,
                        optimizer=optimizer,
                        meta=_build_save_meta(hard_abort_reason=hard_abort_reason),
                    )
                    raise RuntimeError(f"[KILL-SWITCH ABORT] {hard_abort_reason} (saved emergency_abort.pt)")

                opp_cg_h, opp_cg_f = _get_opp_cg_counts()
                if (
                    (not opp_cg_warned)
                    and use_rollout_cg
                    and update_idx >= 5
                    and (opp_cg_h + opp_cg_f) >= 20
                    and opp_cg_f > 0.05 * (opp_cg_h + opp_cg_f)
                ):
                    print(
                        f"[WARN OPP-CG] High opponent CUDAGraph fallback rate: hits={opp_cg_h} fb={opp_cg_f}!",
                        flush=True,
                    )
                    opp_cg_warned = True

                upd_dt = max(1e-6, t_upd1 - t_upd0)
                upd_decs = float(r_stats["n_decisions"]) / upd_dt

                if legacy_search_rgsc_pool is not None and legacy_search_rgsc_prob > 0.0:
                    _l_rf_cnt, _l_rf_push = collector.refill_search_rgsc_if_low(
                        legacy_search_rgsc_pool,
                        prob=legacy_search_rgsc_prob,
                        base_seed=effective_env_seed,
                    )
                    if _l_rf_cnt > 0:
                        print(
                            f"[SEARCH-RGSC REFILL u={update_idx} dec={total_dec/1e6:.2f}M] "
                            f"refills=+{_l_rf_cnt} (total={collector.search_rgsc_refills}) pushed=+{_l_rf_push}",
                            flush=True,
                        )

                if update_idx % args.log_every == 0 or update_idx == 1:
                    aud_sum = _summarize_audits(audits_accum)
                    audits_accum.clear()
                    if total_dec >= 50_000_000 and aud_sum.get("n_non11", 0) >= 20:
                        if float(aud_sum.get("upg_sum_non11", 4.0)) < 3.40:
                            low_upg_streak += 1
                            if low_upg_streak >= 20:
                                msg_coma = f"[COMA ALERT] upg_sum_non11={aud_sum['upg_sum_non11']:.2f} < 3.40 for 20 windows at {total_dec/1e6:.1f}M!"
                                print(msg_coma, flush=True)
                                if args.auto_stop_on_coma:
                                    save_ppo_checkpoint(
                                        run_dir / "emergency_abort.pt",
                                        model,
                                        ema=ema,
                                        optimizer=optimizer,
                                        meta=_build_save_meta(hard_abort_reason=msg_coma),
                                    )
                                    raise RuntimeError(msg_coma)
                        else:
                            low_upg_streak = 0

                    win_dt = max(1e-6, t_upd1 - win_t0)
                    win_decs = float(total_dec - win_dec0) / win_dt
                    tot_dt = max(1e-6, t_upd1 - t_session_start)
                    tot_decs = float(total_dec - dec_session_start) / tot_dt
                    uow_tot = uow_wrk_accum + uow_upg_accum
                    uow_wrk_pct = round(100.0 * uow_wrk_accum / uow_tot, 2) if uow_tot > 0 else -1.0
                    rgsc_st = collector.rgsc_stats()
                    _t10_ap = float(aud_sum.get("t10_appeal", -1.0))
                    _t10_co = float(aud_sum.get("t10_cons", -1.0))
                    if _t10_ap < 0.0 and int(rgsc_st.get("turn0_t10_games", 0)) > 0:
                        _t10_ap = round(float(rgsc_st["turn0_t10_appeal_mean"]), 3)
                        _t10_co = round(float(rgsc_st["turn0_t10_cons_mean"]), 3)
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
                        "margin_reward_coef": round(cur_mgn_coef, 4),
                        "mgn_coef": round(float(args.mgn_coef), 4),
                        "win_speed_coef": round(cur_win_speed, 4),
                        "spon2_force_prob": round(cur_spon2_force, 4),
                        "spon2_free_rate": round(spon2_free_picks_accum / max(1, spon2_free_total_accum), 4) if spon2_free_total_accum > 0 else -1.0,
                        "spon2_forced_cnt": spon2_forced_accum,
                        "build2_force_prob": round(cur_build2_force, 4),
                        "build2_free_rate": round(build2_free_picks_accum / max(1, build2_free_total_accum), 4) if build2_free_total_accum > 0 else -1.0,
                        "build2_forced_cnt": build2_forced_accum,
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
                        "nan_skips": int(u_stats.get("nan_skips", 0)),
                        "ev_win": round(r_stats["ev_win"], 4),
                        "ev_mgn": round(r_stats["ev_mgn"], 4),
                        "val_sat_frac": round(float(u_stats.get("val_sat_frac", r_stats.get("val_sat_frac", 0.0))), 4),
                        "val_sat_rollout": round(float(r_stats.get("val_sat_frac", 0.0)), 4),
                        "val_enc_grad_scale": round(float(model.val_enc_grad_scale), 4),
                        "aux_cov": round(r_stats.get("aux_cov", 0.0), 4),
                        "grad_norm": round(u_stats["grad_norm"], 3),
                        "grad_norm_val": round(u_stats["grad_norm_val"], 3),
                        "ent": round(u_stats["entropy"], 4),
                        "bcat_ent": round(u_stats["bcat_ent"], 4),
                        "kl": round(u_stats["approx_kl"], 5),
                        "kl_max_win": round(float(u_stats.get("kl_max_win", 0.0)), 5),
                        "clip": round(u_stats["clip_frac"], 4),
                        "kl_stopped": int(u_stats["kl_stopped"]),
                        "kl_abort": int(u_stats.get("kl_abort", 0)),
                        "state_rms": round(float(u_stats.get("state_rms", 0.0)), 4),
                        "trunk_res_rms": round(float(u_stats.get("trunk_res_rms", 0.0)), 4),
                        "hex_gamma_rms": round(float(u_stats.get("hex_gamma_rms", 0.0)), 4),
                        "ce_gamma_rms": round(float(u_stats.get("ce_gamma_rms", 0.0)), 4),
                        "film_w_rms": round(float(u_stats.get("film_w_rms", 0.0)), 6),
                        "map_norm_rms": round(float(u_stats.get("map_norm_rms", 0.0)), 4),
                        "opt_film_s_rms": round(float(u_stats.get("opt_film_s_rms", 0.0)), 6),
                        "opt_film_o_rms": round(float(u_stats.get("opt_film_o_rms", 0.0)), 6),
                        "opt_film_s_max": round(float(u_stats.get("opt_film_s_max", 0.0)), 6),
                        "opt_film_o_max": round(float(u_stats.get("opt_film_o_max", 0.0)), 6),
                        "v20_pol_side_rms": round(float(u_stats.get("v20_pol_side_rms", 0.0)), 6),
                        "v20_pol_side_max": round(float(u_stats.get("v20_pol_side_max", 0.0)), 6),
                        "v20_val_side_rms": round(float(u_stats.get("v20_val_side_rms", 0.0)), 6),
                        "v20_val_side_max": round(float(u_stats.get("v20_val_side_max", 0.0)), 6),
                        "v20_cc_rms": round(float(u_stats.get("v20_cc_rms", 0.0)), 6),
                        "v20_mc_rms": round(float(u_stats.get("v20_mc_rms", 0.0)), 6),
                        "v20_od_rms": round(float(u_stats.get("v20_od_rms", 0.0)), 6),
                        "anchor_kl": round(float(u_stats.get("anchor_kl", 0.0)), 5),
                        "anchor_kl_coef": round(float(cur_anchor_kl_coef), 5),
                        "uow_worker": uow_wrk_accum,
                        "uow_upgrade": uow_upg_accum,
                        "uow_wrk_pct": uow_wrk_pct,
                        "branch_coef": round(cur_branch_coef, 4),
                        "branch_ema_an": round(branch_emas[0], 4),
                        "branch_ema_bu": round(branch_emas[1], 4),
                        "branch_ema_ca": round(branch_emas[2], 4),
                        "branch_ema_as": round(branch_emas[3], 4),
                        "branch_ema_sp": round(branch_emas[4], 4),
                        "branch_lam_an": round(branch_lams[0], 4),
                        "branch_lam_bu": round(branch_lams[1], 4),
                        "branch_lam_ca": round(branch_lams[2], 4),
                        "branch_lam_as": round(branch_lams[3], 4),
                        "branch_lam_sp": round(branch_lams[4], 4),
                        "branch_u_an": round(cur_branch_us[0], 4),
                        "branch_u_bu": round(cur_branch_us[1], 4),
                        "branch_u_ca": round(cur_branch_us[2], 4),
                        "branch_u_as": round(cur_branch_us[3], 4),
                        "branch_u_sp": round(cur_branch_us[4], 4),
                        "branch_coma_guard": int(branch_coma_active),
                        "loss_branch": round(float(u_stats.get("loss_branch", 0.0)), 5),
                        "uow_floor_ema": round(uow_floor_ema, 4),
                        "uow_floor_lam": round(uow_floor_lam, 4),
                        "uow_floor_u": round(cur_uow_floor_u, 4),
                        "loss_uow_floor": round(float(u_stats.get("loss_uow_floor", 0.0)), 5),
                        "n_trunc": trunc_accum,
                        "delayed_patched": delayed_accum,
                        "pool_sz": league.size,
                        "vp_skip": round(float(model.vp_skip.clamp_min(0.0).item()), 4) if model.vp_skip is not None else 0.0,
                        "upg_rkl_coef": round(cur_upg_rkl, 5),
                        "loss_upg_rkl": round(float(u_stats.get("loss_upg_rkl", 0.0)), 5),
                        "loss_moe_bal": round(float(u_stats.get("loss_moe_bal", 0.0)), 5),
                        "loss_inc_aux": round(float(u_stats.get("loss_inc_aux", 0.0)), 5),
                        "loss_inc_next": round(float(u_stats.get("loss_inc_next", 0.0)), 5),
                        "loss_inc_rem": round(float(u_stats.get("loss_inc_rem", 0.0)), 5),
                        "moe_usage": u_stats.get("moe_usage", []),
                        "moe_row_ent": round(float(u_stats.get("moe_row_ent", 0.0)), 4),
                        "w2_1w_prob": round(cur_w2_1w, 4),
                        "upg_explore_prob": round(cur_upg_explore, 4),
                        "cg_hits": (rollout_cg_runner.graph_hits if rollout_cg_runner is not None else 0),
                        "cg_fb": (rollout_cg_runner.eager_fallbacks if rollout_cg_runner is not None else 0),
                        "opp_cg_hits": opp_cg_h,
                        "opp_cg_fb": opp_cg_f,
                        "opp_wr_groups": (mixed_opp_orch.group_wr_summary() if mixed_opp_orch is not None else {}),
                        "rgsc_prb_sz": int(rgsc_st.get("prb_len", 0)),
                        "rgsc_restarts": int(rgsc_st.get("restarts", 0)),
                        "search_rgsc_restarts": int(rgsc_st.get("search_rgsc_restarts", 0)),
                        "search_rgsc_buf_len": int(rgsc_st.get("search_rgsc_buf_len", 0)),
                        "search_rgsc_refills": int(rgsc_st.get("search_rgsc_refills", 0)),
                        "rgsc_start_t": round(float(rgsc_st.get("mean_restart_turn", 0.0)), 2),
                        "rgsc_pushed": int(rgsc_st.get("pushed", 0)),
                        "rgsc_popped": int(rgsc_st.get("popped", 0)),
                        "rgsc_det_skipped_rng": int(rgsc_st.get("det_skipped_rng", 0)),
                        "t10_appeal": _t10_ap,
                        "t10_cons": _t10_co,
                        "ef": round((float(aud_sum.get("avg_vp", 0.0)) + 114.0) / max(1.0, float(aud_sum.get("avg_turns", 30.0))), 3) if aud_sum.get("games", 0) > 0 else 0.0,
                        "audit": aud_sum,
                    }
                    _sp2_str = ""
                    if args.spon2_force_prob > 0.0:
                        _fr_pct = 100.0 * spon2_free_picks_accum / max(1, spon2_free_total_accum)
                        _sp2_str = f" [sp2 pf={cur_spon2_force:.3f} uem={cur_upg_ent:.2f} free={_fr_pct:.1f}%({spon2_free_picks_accum}/{spon2_free_total_accum})]"
                    if args.build2_force_prob > 0.0:
                        _b2_pct = 100.0 * build2_free_picks_accum / max(1, build2_free_total_accum)
                        _sp2_str += f" [b2 pf={cur_build2_force:.3f} free={_b2_pct:.1f}%({build2_free_picks_accum}/{build2_free_total_accum}) fcnt={build2_forced_accum}]"
                    trunc_accum = 0
                    delayed_accum = 0
                    uow_wrk_accum = 0
                    uow_upg_accum = 0
                    spon2_free_picks_accum = 0
                    spon2_free_total_accum = 0
                    spon2_forced_accum = 0
                    build2_free_picks_accum = 0
                    build2_free_total_accum = 0
                    build2_forced_accum = 0
                    metrics_f.write(json.dumps(row) + "\n")
                    metrics_f.flush()
                    aud_str = ""
                    if "avg_vp" in aud_sum:
                        opp_wr_s = ""
                        if mixed_opp_orch is not None:
                            parts = []
                            for lbl, st_g in mixed_opp_orch.group_wr_summary().items():
                                if st_g["win_g"] > 0:
                                    c_s = f"/c{100.0*st_g['cum_wr']:.1f}%" if st_g.get("cum_wr", -1.0) >= 0.0 else ""
                                    parts.append(f"{lbl}=r{100.0*st_g['wr']:.1f}%{c_s}({st_g['tot_g']}){'*' if st_g['retired'] else ''}")
                            if parts:
                                opp_wr_s = " [" + " ".join(parts) + "]"
                        elif ext_opp_mgr is not None and aud_sum.get("vs_opp_games", 0) > 0:
                            owr = 100.0 * aud_sum["vs_opp_wins"] / aud_sum["vs_opp_games"]
                            om_s = f" {opp_map_pfsp_tracker.summary_str()}" if opp_map_pfsp_tracker is not None else ""
                            opp_wr_s = f" [{ext_opp_mgr.current_label} WR={owr:.1f}% ws={cur_win_speed:.3f}{om_s}]"
                        uow_s = f" 2CPw={uow_wrk_pct:.0f}%" if uow_wrk_pct >= 0.0 else ""
                        lam_s = f" lam={branch_lams[1]:.2f}/{branch_lams[3]:.2f}/{branch_lams[4]:.2f}" if float(args.branch_coef) > 0.0 else ""
                        if float(args.uow_floor_tau) > 0.0:
                            lam_s += f" u4={uow_floor_lam:.2f}"
                        aud_str = (
                            f" | VP={aud_sum['avg_vp']:.1f} T={aud_sum['avg_turns']:.1f} EF={aud_sum.get('ef', (aud_sum['avg_vp']+114.0)/max(aud_sum['avg_turns'],1e-6)):.2f} "
                            f"Pav={aud_sum['pav']:.1f}({aud_sum['pav_share']*100:.0f}%) "
                            f"Bu2/Sp2={aud_sum.get('bu2_non11',0)*100:.0f}/{aud_sum.get('sp2_non11',0)*100:.0f}%(U={aud_sum.get('upg_sum_non11',0):.2f}){uow_s}{lam_s} "
                            f"Enc={aud_sum['enc1_5']}{opp_wr_s}{_sp2_str}"
                        )
                    obs_str = f" lvo={u_stats['loss_obs_val']:.3f}/{u_stats['loss_obs_mgn']:.3f}" if train_obs_value else ""
                    sat_str = f" sat={100.0*float(u_stats.get('val_sat_frac', 0.0)):.1f}%"
                    rgsc_str = (
                        f" [rgsc prb={rgsc_st['prb_len']} rst={rgsc_st['restarts']} st={rgsc_st['mean_restart_turn']:.1f} t10={_t10_ap:.1f}/{_t10_co:.1f}]"
                        if (args.rgsc_restart_prob > 0.0 or rgsc_st.get("restarts", 0) > 0)
                        else ""
                    )
                    kl_tag = "(ABORT!)" if u_stats.get("kl_abort", 0.0) > 0.5 else ("(KL!)" if u_stats["kl_stopped"] > 0.5 else "")
                    ep_str = (
                        f" gs={int(u_stats['grad_steps'])}/{int(u_stats['val_grad_steps'])}{kl_tag}"
                        if (args.epochs > 1 or kl_tag)
                        else ""
                    )
                    akl_str = (
                        f" akl={float(u_stats.get('anchor_kl', 0.0)):.4f}(c={cur_anchor_kl_coef:.3f})"
                        if (cur_anchor_kl_coef > 0.0 or float(u_stats.get("anchor_kl", 0.0)) > 0.0)
                        else ""
                    )
                    of_str = (
                        f" of={float(u_stats.get('opt_film_s_rms', 0.0)):.3f}/{float(u_stats.get('opt_film_o_rms', 0.0)):.3f}"
                        if bool(getattr(model, "use_option_film", False))
                        else ""
                    )
                    print(
                        f"u={update_idx:5d} dec={total_dec/1e6:6.2f}M | "
                        f"e2e={win_decs:7,.0f} dec/s (roll={r_stats['rollout_s']*1e3:5.1f}ms "
                        f"gae={r_stats['gae_s']*1e3:4.1f}ms trn={u_stats['train_s']*1e3:5.1f}ms) | "
                        f"lp={u_stats['loss_pol']:+.4f} lv={u_stats['loss_val']:.3f}(ev={r_stats['ev_win']:+.2f}) "
                        f"lm={u_stats['loss_mgn']:.3f}(ev={r_stats['ev_mgn']:+.2f}){obs_str}{sat_str} "
                        f"gn={u_stats['grad_norm']:.2f}/{u_stats['grad_norm_val']:.2f} "
                        f"ent={u_stats['entropy']:.3f}(bc={u_stats['bcat_ent']:.2f},z={u_stats['logit_z']:.2f}) "
                        f"kl={u_stats['approx_kl']:.4f}{akl_str}{of_str}{ep_str}{rgsc_str}{aud_str}",
                        flush=True,
                    )
                    win_t0 = t_upd1
                    win_dec0 = total_dec

                while pending_milestones and total_dec >= pending_milestones[0][0]:
                    _thr, lbl = pending_milestones.pop(0)
                    meta = _build_save_meta()
                    save_ppo_checkpoint(run_dir / f"ema_{lbl}M.pt", model, ema=ema, optimizer=None, meta=meta)
                    save_ppo_checkpoint(run_dir / "latest.pt", model, ema=ema, optimizer=optimizer, meta=meta)

                if total_dec >= next_save_dec:
                    tag_m = int(round(total_dec / 1e6))
                    meta = _build_save_meta()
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
                            meta=_build_save_meta(),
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
                meta=_build_save_meta(),
            )
        finally:
            metrics_f.close()

    if device.type == "cuda" and not bool(args.no_gpu_lock):
        with gpu_heavy_lock(f"Route 1 PPO train {run_dir.name}", vram_est_gb=3.5):
            _train()
    else:
        _train()


if __name__ == "__main__":
    main()
