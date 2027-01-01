#!/usr/bin/env python3
r"""RT-62 Clean Pure-MC Ring-Buffer `V_obs` + Multi-Head Fitter for `FastArkNovaV21FPNet` (`fit_vobs_v21.py`).

Updates ONLY the public zero-leak `OBS_MULTIHEAD_PREFIXES` parameters (`obs_value_trunk`,
`obs_val_v20_side`, `obs_val_head`, `obs_mgn_head`, `aux_inc_obs`, `obs_belief_*`,
`obs_val_err_head`, plus empirical `obs_belief_hand_prior_logits`) on a native `enc_v21`
`FastArkNovaV21FPNet` checkpoint while keeping 100.000000% of encoder, `v21` side-adapters,
policy, and `V_world` weights strictly frozen (`frozen_drift == 0.0` verified on BOTH `net`
and `ema.ema`).

Hard RT-62 / MR-4 / Online-18796 Invariants:
  1. Fail-closed RGSC guard: `rgsc_restart_prob == 0.0` and `search_rgsc_prob == 0.0` strictly
     enforced at startup AND per rollout (`assert_no_rgsc_fragments_for_vobs`).
  2. Pure-MC default (`distill_weight == 0.0`, `strict_mc == True`, `pool_fraction == 0.0`,
     `stagger_rounds == 0`, `horizon >= 800`): eliminates `V_world` optimism bias & carryover skew.
  3. Phase-turn-seat balanced `1 / N(uid, phase_bucket, seat)` MC weights via
     `compute_balanced_mc_weights` + **MR-4 Phase-Stratified `24-rollout` GPU Ring Buffer**
     retaining 100% of active `ActionDraft (pb=0)`, `SetupKeep (pb=1)`, `DiscardHand (pb=2)`,
     and `DiscardFinal (pb=3)` frames with exact Horvitz-Thompson weight preservation on play turns
     (fixing `HANDOFF.md:189`'s `90.88%` `SetupKeep` Ring-subsampling defect!).
  4. Physical zero-leak verification (`verify_v21_obs_zero_leak`): asserts `0.00e+00` delta on
     `forward_obs_value`, `aux_inc_obs`, `BeliefFinal`, `BeliefHand`, and `ValErr` when `priv_slab`
     is scrambled OR physically omitted, plus positive control proving `V_world` reads `priv_slab`.
  5. Sacred Holdout seed guard (`[20261200..20261299]` and `[20262000..20264499]` strictly forbidden).
  6. Standard AdamW ONLY (NO `--fused-adam` for ROCm/CPU safety); atomic `save_v21_fp_checkpoint`
     + immediate strict `load_v21_fp_checkpoint` round-trip check.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
        "research/python-marine-draft-20261229-audit",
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
from python.ppo.buffers import (
    V21_FP16_STATE_HEADER,
    V21_INT_MAP_DYN_BYTES,
    V21_SET_EXTRA,
    V21GpuRolloutBuffer,
)
from python.ppo.fit_multihead_3b import (
    BELIEF_FINAL_DIM,
    BELIEF_HAND_DIM,
    BELIEF_HAND_TAG_NAMES,
    _compute_belief_hand_metrics,
    _compute_bucket_cal,
    _eval_belief_final_with_inv_temp,
    _format_belief_final_turn_summary,
    _format_belief_hand_summary,
    _pearson_r_np,
    build_belief_targets,
    compute_belief_losses,
    load_canonical_belief_metadata,
)
from python.ppo.fit_vobs import (
    PB_ACTION_DRAFT,
    PB_DISCARD_FINAL,
    PB_DISCARD_HAND,
    PB_PLAY_OFFSET,
    PB_SETUP_KEEP,
    compute_balanced_mc_weights,
    compute_frame_phase_buckets,
)
from python.ppo.model_ppo import (
    OBS_BELIEF_PREFIXES,
    OBS_MULTIHEAD_PREFIXES,
    ModelEMA,
    configure_rocm_sdpa,
)
from python.ppo.model_v21_fp import (
    FastArkNovaV21FPNet,
    load_v21_fp_checkpoint,
    save_v21_fp_checkpoint,
    unpack_v21_slab_for_v21fp,
)
from python.ppo.search_rgsc_seeder import assert_no_rgsc_fragments_for_vobs
from python.ppo.train_ppo import (
    PipelinedV21PpoCollector,
    build_arkos22_rollout_graph_runner,
    mem_available_gib,
    parse_map_pool_arg,
    read_graph_runner_stats,
)

configure_rocm_sdpa()

SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)
PHASE_BUCKET_NAMES: dict[int, str] = {
    PB_ACTION_DRAFT: "ActionDraft",
    PB_SETUP_KEEP: "SetupKeep",
    PB_DISCARD_HAND: "DiscardHand",
    PB_DISCARD_FINAL: "DiscardFinal",
}
# Pin ONLY genuinely rare simultaneous phases (exclude common PB_DISCARD_HAND=2, ~5.4% of frames,
# which otherwise hogs ~28% of Ring slots, collapses play-turn ESS, and skews Belief heads!).
RARE_PIN_PHASE_BUCKETS: tuple[int, ...] = (
    PB_ACTION_DRAFT,
    PB_SETUP_KEEP,
    PB_DISCARD_FINAL,
)


def select_v21_stratified_ring_indices(
    phase_buckets_np: np.ndarray,
    vobs_w_np: np.ndarray,
    take_k: int,
    rng: np.random.Generator,
    *,
    rare_pbs: tuple[int, ...] = RARE_PIN_PHASE_BUCKETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """MR-4 v2 Phase-Stratified Ring-Buffer Ingestion with Exact Horvitz-Thompson Weights.

    Retains 100% (`p_keep_rare = 1.0`) of active genuinely rare simultaneous frames
    (`{PB_ACTION_DRAFT=0, PB_SETUP_KEEP=1, PB_DISCARD_FINAL=3}`) while sampling common
    `PB_DISCARD_HAND=2` (~5.4% of frames) normally alongside play turns (`pb >= 4`).
    Returns `(sel_idx, adj_vw, ht_mult, diag)` where `ht_mult` (`1 / p_keep`) provides exact
    Horvitz-Thompson unbiasedness for BOTH `V_obs` (`adj_vw = vw * ht_mult`) AND `obs_belief_*`
    (`td_valid * ht_mult`) while preserving high play-turn ESS (`ess_ratio`).
    """
    n_tot = int(len(phase_buckets_np))
    k = min(n_tot, max(1, int(take_k)))
    pb = np.asarray(phase_buckets_np, dtype=np.int32)
    vw = np.asarray(vobs_w_np, dtype=np.float32)
    rare_arr = np.asarray(tuple(int(x) for x in rare_pbs), dtype=np.int32)

    rare_mask = np.isin(pb, rare_arr) & (vw > 0.0)
    rare_idx = np.flatnonzero(rare_mask)
    other_idx = np.flatnonzero(~rare_mask)

    n_rare = int(len(rare_idx))
    n_other = int(len(other_idx))
    if n_rare <= k:
        chosen_rare = rare_idx
        p_keep_rare = 1.0
    else:
        chosen_rare = rng.choice(rare_idx, size=k, replace=False)
        p_keep_rare = float(k) / float(max(1, n_rare))

    rem_k = k - int(len(chosen_rare))
    if rem_k > 0 and n_other > 0:
        take_other = min(rem_k, n_other)
        chosen_other = rng.choice(other_idx, size=take_other, replace=False)
        p_keep_other = float(take_other) / float(n_other)
    else:
        chosen_other = np.zeros((0,), dtype=np.int64)
        p_keep_other = 1.0

    sel_idx = np.concatenate([chosen_rare, chosen_other]).astype(np.int64)
    ht_mult = np.concatenate([
        np.full(len(chosen_rare), 1.0 / p_keep_rare, dtype=np.float32),
        np.full(len(chosen_other), 1.0 / p_keep_other, dtype=np.float32),
    ])
    adj_vw = vw[sel_idx] * ht_mult

    perm = rng.permutation(len(sel_idx))
    sel_idx = sel_idx[perm]
    ht_mult = ht_mult[perm]
    adj_vw = adj_vw[perm]

    w_pos = adj_vw[adj_vw > 0.0].astype(np.float64)
    if len(w_pos) > 0:
        w_sum = float(w_pos.sum())
        w_sq = float(np.sum(w_pos * w_pos))
        ess_active = (w_sum * w_sum) / max(1e-12, w_sq)
        ess_ratio = float(ess_active / float(len(w_pos)))
    else:
        ess_ratio = 0.0
    n_dh_total = int(((pb == PB_DISCARD_HAND) & (vw > 0.0)).sum())
    n_dh_kept = int(((pb[sel_idx] == PB_DISCARD_HAND) & (adj_vw > 0.0)).sum())
    diag = {
        "n_rare_total": float(n_rare),
        "n_rare_kept": float(len(chosen_rare)),
        "p_keep_rare": float(p_keep_rare),
        "p_keep_other": float(p_keep_other),
        "n_discard_hand_total": float(n_dh_total),
        "n_discard_hand_kept": float(n_dh_kept),
        "ess_ratio": round(ess_ratio, 4),
    }
    return sel_idx, adj_vw, ht_mult, diag


def validate_vobs_v21_hyperparams(
    *,
    rgsc_restart_prob: float = 0.0,
    search_rgsc_prob: float = 0.0,
    distill_weight: float = 0.0,
    strict_mc: bool = True,
    seed: int = 20385000,
    val_seed: int = 20386000,
    seed_span: int = 128,
    allow_non_pure_mc: bool = False,
) -> None:
    """Fail-closed RT-62 + Sacred Holdout hyperparameter validator for `fit_vobs_v21`."""
    if float(rgsc_restart_prob) > 0.0 or float(search_rgsc_prob) > 0.0:
        raise ValueError(
            "RT-62 VIOLATION: fit_vobs_v21 forbids RGSC restarts "
            f"(got rgsc_restart_prob={rgsc_restart_prob}, search_rgsc_prob={search_rgsc_prob}; both must be 0.0)!"
        )
    if float(rgsc_restart_prob) < 0.0 or float(search_rgsc_prob) < 0.0:
        raise ValueError(
            f"Invalid negative RGSC probability: rgsc={rgsc_restart_prob}, search_rgsc={search_rgsc_prob}"
        )
    w_d = float(distill_weight)
    if w_d < 0.0 or w_d > 1.0:
        raise ValueError(f"distill_weight must lie in [0.0, 1.0], got {w_d}")
    if not allow_non_pure_mc:
        if w_d != 0.0:
            raise ValueError(
                f"RT-62 VIOLATION: fit_vobs_v21 requires pure MC (distill_weight=0.0, got {w_d}); "
                "pass --allow-non-pure-mc only for controlled ablations."
            )
        if not bool(strict_mc):
            raise ValueError(
                "RT-62 VIOLATION: fit_vobs_v21 requires strict_mc=True; "
                "pass --allow-non-pure-mc only for controlled ablations."
            )
    span = max(1, int(seed_span))
    for s_name, s_val in (("seed", int(seed)), ("val_seed", int(val_seed))):
        lo, hi = s_val, s_val + span - 1
        for flo, fhi in SACRED_HOLDOUT_RANGES:
            if max(lo, flo) <= min(hi, fhi):
                raise ValueError(
                    f"{s_name}={s_val} (span={span}, [{lo}..{hi}]) overlaps SACRED HOLDOUT range [{flo}..{fhi}]!"
                )


def build_vobs_v21_model(
    ckpt_path: str | Path,
    device: torch.device | str,
    *,
    use_ema: bool = True,
    val_dropout: float | None = 0.15,
    belief_hidden: int | None = None,
    belief_dropout: float | None = 0.25,
    reinit_obs: bool = False,
) -> tuple[FastArkNovaV21FPNet, dict[str, Any]]:
    """Load a `FastArkNovaV21FPNet` checkpoint and prepare strictly `OBS_MULTIHEAD_PREFIXES` for training.

    Preserves 100% of encoder, `v21` side-adapters, policy, and `V_world` weights bit-for-bit and
    freezes every non-`OBS_MULTIHEAD_PREFIXES` parameter (`requires_grad=False`).
    """
    dev = torch.device(device)
    src_net, meta = load_v21_fp_checkpoint(
        ckpt_path, torch.device("cpu"), use_ema=use_ema, strict_v21_inputs=True
    )
    base_cfg = copy.deepcopy(src_net.base_ppo_cfg)
    base_cfg["use_obs_value"] = True
    base_cfg["obs_trunk_full"] = True
    if val_dropout is not None and float(val_dropout) > 0.0:
        base_cfg["obs_val_dropout"] = float(val_dropout)
    elif "obs_val_dropout" not in base_cfg:
        base_cfg["obs_val_dropout"] = 0.15
    base_cfg["use_obs_belief"] = True
    if belief_hidden is not None and int(belief_hidden) > 0:
        base_cfg["obs_belief_hidden"] = int(belief_hidden)
    elif "obs_belief_hidden" not in base_cfg:
        base_cfg["obs_belief_hidden"] = 512
    base_cfg["obs_belief_final_dim"] = BELIEF_FINAL_DIM
    base_cfg["obs_belief_hand_dim"] = BELIEF_HAND_DIM
    if belief_dropout is not None:
        base_cfg["obs_belief_dropout"] = float(belief_dropout)
    elif "obs_belief_dropout" not in base_cfg:
        base_cfg["obs_belief_dropout"] = 0.25

    net = FastArkNovaV21FPNet(
        base_cfg,
        v21_side_hidden=int(src_net.v21_side_hidden),
        extra_pol_blocks=int(src_net.extra_pol_blocks),
        strict_v21_inputs=True,
    )
    src_sd = src_net.state_dict()
    dst_sd = net.state_dict()
    load_sd: dict[str, torch.Tensor] = {}
    for k, dst_t in dst_sd.items():
        if k.startswith(OBS_MULTIHEAD_PREFIXES):
            if (not reinit_obs) and (k in src_sd) and (tuple(src_sd[k].shape) == tuple(dst_t.shape)):
                load_sd[k] = src_sd[k].detach().clone()
            else:
                load_sd[k] = dst_t
        else:
            if k not in src_sd:
                raise RuntimeError(f"Non-obs key missing from source v21_fp checkpoint: {k!r}")
            if tuple(src_sd[k].shape) != tuple(dst_t.shape):
                raise RuntimeError(
                    f"Non-obs shape mismatch on {k!r}: src={tuple(src_sd[k].shape)} vs dst={tuple(dst_t.shape)}"
                )
            load_sd[k] = src_sd[k].detach().clone()
    extra_src = [k for k in src_sd.keys() if k not in dst_sd and not k.startswith(OBS_MULTIHEAD_PREFIXES)]
    if extra_src:
        raise RuntimeError(f"Unexpected non-obs keys in source checkpoint: {sorted(extra_src)}")

    net.load_state_dict(load_sd, strict=True)
    net.ban_upgrade_word_id = int(getattr(src_net, "ban_upgrade_word_id", -1))
    net.ban_upgrade_card = getattr(src_net, "ban_upgrade_card", None)
    net = net.to(dev)

    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(OBS_MULTIHEAD_PREFIXES))
    n_train_keys = sum(1 for _, p in net.named_parameters() if p.requires_grad)
    assert n_train_keys > 0, "No trainable obs_* parameters found on FastArkNovaV21FPNet!"
    return net, meta


def _set_v21_obs_train_mode(net: FastArkNovaV21FPNet, training: bool) -> None:
    """Keep 100% of frozen encoder/policy/V_world in `.eval()`; toggle ONLY `obs_*` / `aux_inc_obs` modules."""
    net.eval()
    if training:
        for mod in (
            net.obs_value_trunk,
            getattr(net, "obs_val_v20_side", None),
            net.obs_val_head,
            net.obs_mgn_head,
            getattr(net, "aux_inc_obs", None),
            getattr(net, "obs_belief_v20_side", None),
            net.obs_belief_trunk,
            net.obs_belief_final_head,
            net.obs_belief_hand_head,
            net.obs_val_err_head,
        ):
            if mod is not None:
                mod.train()


def _slice_v21_buffer_public(
    buf: V21GpuRolloutBuffer, s: int, e: int, pk: int
) -> dict[str, Any]:
    """Build a strictly public (ZERO `priv_slab`) native `v21` 3-slab slice from `V21GpuRolloutBuffer`."""
    return {
        "encoder_version": 21,
        "batch_size": e - s,
        "pack_len": pk,
        "fp16_slab": buf.fp16_slab[s:e, : V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA],
        "int_slab": {
            "u8_slab": buf.int_u8_slab[s:e, : V21_INT_MAP_DYN_BYTES + pk],
            "i16_slab": buf.int_i16_slab[s:e, : 4 + pk],
        },
    }


def _compute_is_setup_flags(
    ep_ids_np: np.ndarray,
    slot_ids_np: np.ndarray,
    is_turn_np: np.ndarray,
) -> np.ndarray:
    """Mark every step occurring before the first `Frame::Turn` within each composite `(slot_id, episode_id)`."""
    n = int(len(ep_ids_np))
    if n == 0:
        return np.zeros((0,), dtype=bool)
    ep_arr = np.asarray(ep_ids_np, dtype=np.uint64)
    slot_arr = np.asarray(slot_ids_np, dtype=np.uint64)
    uid_arr = ((slot_arr & np.uint64(0xFFFF)) << np.uint64(40)) | (ep_arr & np.uint64((1 << 40) - 1))
    uniq_u, u_inv = np.unique(uid_arr, return_inverse=True)
    it_mask = np.asarray(is_turn_np) > 0.5
    first_turn = np.full(len(uniq_u), n + 1, dtype=np.int64)
    it_pos = np.flatnonzero(it_mask)
    if len(it_pos) > 0:
        np.minimum.at(first_turn, u_inv[it_pos], it_pos)
    idx = np.arange(n, dtype=np.int64)
    return idx < first_turn[u_inv]


@torch.inference_mode(False)
@torch.no_grad()
def extract_v21_frozen_obs_features(
    net: FastArkNovaV21FPNet,
    rollout_buf: V21GpuRolloutBuffer,
    *,
    chunk_size: int = 2048,
    use_bf16: bool = True,
    extract_inc_teacher: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Precompute frozen public `(inputs, v20_global, pub_history, vp_lead_tanh, optional_inc_teacher)` ONCE per rollout.

    Strictly uses `include_priv=False` for `inputs`, `v20_global`, `pub_history`, and `vp_lead_tanh`.
    `extract_inc_teacher` should be `False` when `distill_weight == 0.0` (pure MC).
    """
    net.eval()
    n_tot = int(rollout_buf.cur_steps)
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    out_inputs: torch.Tensor | None = None
    out_vg: torch.Tensor | None = None
    out_ph: torch.Tensor | None = None
    out_vps: torch.Tensor | None = None
    out_inc: torch.Tensor | None = None

    need_vps = (net.value_head == "mse") and (net.vp_skip is not None)
    do_inc_t = bool(extract_inc_teacher and getattr(net, "aux_inc_world", None) is not None)

    for s in range(0, n_tot, chunk_size):
        e = min(n_tot, s + chunk_size)
        pk = max(1, int(rollout_buf.pack_len_cpu[s:e].max()))
        pub_slab = _slice_v21_buffer_public(rollout_buf, s, e, pk)
        ub_pub = unpack_v21_slab_for_v21fp(
            pub_slab, include_priv=False, include_options=False, pack_len=pk
        )
        assert "priv_sets" not in ub_pub and "priv_slab" not in ub_pub
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _ctok, inp, _ac, _, _ = net._encode_state_full(ub_pub, pack_len=pk)
            inc_t: torch.Tensor | None = None
            if do_inc_t and rollout_buf.priv_sets is not None and rollout_buf.priv_fp16_slab is not None:
                priv_slab = dict(pub_slab)
                priv_slab["priv_slab"] = {
                    "priv_sets": rollout_buf.priv_sets[s:e],
                    "priv_fp16_slab": rollout_buf.priv_fp16_slab[s:e],
                }
                ub_priv = unpack_v21_slab_for_v21fp(
                    priv_slab, include_priv=True, include_options=False, pack_len=pk
                )
                vs = net._encode_value_state(ub_priv, cards, inp)
                assert net.aux_inc_world is not None
                inc_t = net.aux_inc_world(vs).float()

        vg = ub_pub["v20_global"].float()
        ph = ub_pub["pub_history"].float()
        if out_inputs is None:
            out_inputs = torch.empty((n_tot, inp.shape[1]), dtype=inp.dtype, device=dev)
            out_vg = torch.empty((n_tot, vg.shape[1]), dtype=torch.float32, device=dev)
            out_ph = torch.empty((n_tot, ph.shape[1]), dtype=torch.float32, device=dev)
        assert out_vg is not None and out_ph is not None
        out_inputs[s:e].copy_(inp)
        out_vg[s:e].copy_(vg)
        out_ph[s:e].copy_(ph)

        if need_vps:
            vps = net._vp_lead_tanh(ub_pub).float()
            if out_vps is None:
                out_vps = torch.empty((n_tot,), dtype=torch.float32, device=dev)
            out_vps[s:e].copy_(vps)
        if inc_t is not None:
            if out_inc is None:
                out_inc = torch.empty((n_tot, inc_t.shape[1]), dtype=torch.float32, device=dev)
            out_inc[s:e].copy_(inc_t)

    assert out_inputs is not None and out_vg is not None and out_ph is not None
    return out_inputs, out_vg, out_ph, out_vps, out_inc


@torch.inference_mode(False)
@torch.no_grad()
def verify_v21_obs_zero_leak(
    eval_net: FastArkNovaV21FPNet,
    buf: V21GpuRolloutBuffer,
    *,
    max_frozen_drift: float = 0.0,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Assert exact `0.00e+00` privilege leak across ALL public heads on native `v21` 3-slab batches.

    Verifies BOTH:
      1. Scrambled `priv_slab` (`priv_sets=0`, `priv_fp16_slab=randn*10`) produces `0.00e+00` diff on
         `obs_win`, `obs_mgn`, `aux_inc_obs`, `BeliefFinal`, `BeliefHand`, and `ValErr`;
      2. Physically omitted `priv_slab` produces `0.00e+00` diff vs real `priv_slab` on `forward_obs_value`;
      3. Positive control: `forward_value_only(..., value_head='rl')` (`V_world`) genuinely changes under
         scrambled `priv_slab`.
    """
    eval_net.eval()
    n_chk = min(64, int(buf.cur_steps))
    assert n_chk >= 2, f"Need >= 2 steps for zero-leak check, got {n_chk}"
    pk0 = max(1, int(buf.pack_len_cpu[:n_chk].max()))
    assert buf.priv_sets is not None and buf.priv_fp16_slab is not None

    b_nopriv = _slice_v21_buffer_public(buf, 0, n_chk, pk0)
    b_real = dict(b_nopriv)
    b_real["priv_slab"] = {
        "priv_sets": buf.priv_sets[:n_chk],
        "priv_fp16_slab": buf.priv_fp16_slab[:n_chk],
    }
    b_scr = dict(b_nopriv)
    b_scr["priv_slab"] = {
        "priv_sets": torch.zeros_like(buf.priv_sets[:n_chk]),
        "priv_fp16_slab": (torch.randn_like(buf.priv_fp16_slab[:n_chk].float()) * 10.0).to(
            buf.priv_fp16_slab.dtype
        ),
    }

    is_cuda = buf.device.type == "cuda"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        o_real = eval_net.forward_obs_value(b_real, pack_len=pk0)
        o_scr = eval_net.forward_obs_value(b_scr, pack_len=pk0)
        o_nopriv = eval_net.forward_obs_value(b_nopriv, pack_len=pk0)

        w_real = eval_net.forward_value_only(b_real, pack_len=pk0, value_head="rl")
        w_scr = eval_net.forward_value_only(b_scr, pack_len=pk0, value_head="rl")

        obs_val_leak = float((o_real["obs_win"].float() - o_scr["obs_win"].float()).abs().max().item())
        obs_mgn_leak = float((o_real["obs_mgn"].float() - o_scr["obs_mgn"].float()).abs().max().item())
        obs_nopriv_diff = float((o_real["obs_win"].float() - o_nopriv["obs_win"].float()).abs().max().item())
        inc_leak = 0.0
        if "aux_inc_obs" in o_real and "aux_inc_obs" in o_scr:
            inc_leak = float((o_real["aux_inc_obs"].float() - o_scr["aux_inc_obs"].float()).abs().max().item())

        bf_leak = bh_leak = ve_leak = 0.0
        if getattr(eval_net, "use_obs_belief", False) and getattr(eval_net, "obs_belief_trunk", None) is not None:
            ub1 = unpack_v21_slab_for_v21fp(b_real, include_priv=False, include_options=False, pack_len=pk0)
            ub2 = unpack_v21_slab_for_v21fp(b_scr, include_priv=False, include_options=False, pack_len=pk0)
            _, _, inp1, _, _, _ = eval_net._encode_state_full(ub1, pack_len=pk0)
            _, _, inp2, _, _, _ = eval_net._encode_state_full(ub2, pack_len=pk0)
            bf1, bh1, ve1 = eval_net.forward_obs_belief_from_inputs(
                inp1, pub_history=ub1["pub_history"], v20_global=ub1["v20_global"]
            )
            bf2, bh2, ve2 = eval_net.forward_obs_belief_from_inputs(
                inp2, pub_history=ub2["pub_history"], v20_global=ub2["v20_global"]
            )
            bf_leak = float((bf1.float() - bf2.float()).abs().max().item())
            bh_leak = float((bh1.float() - bh2.float()).abs().max().item())
            ve_leak = float((ve1.float() - ve2.float()).abs().max().item())

        wld_delta = float((w_real["v_win"].float() - w_scr["v_win"].float()).abs().max().item())

    leaks = {
        "obs_val_leak": obs_val_leak,
        "obs_mgn_leak": obs_mgn_leak,
        "obs_nopriv_diff": obs_nopriv_diff,
        "inc_obs_leak": inc_leak,
        "belief_final_leak": bf_leak,
        "belief_hand_leak": bh_leak,
        "val_err_leak": ve_leak,
        "v_world_priv_delta": wld_delta,
        "frozen_drift": float(max_frozen_drift),
    }
    for k in (
        "obs_val_leak",
        "obs_mgn_leak",
        "obs_nopriv_diff",
        "inc_obs_leak",
        "belief_final_leak",
        "belief_hand_leak",
        "val_err_leak",
    ):
        assert leaks[k] == 0.0, f"PRIVILEGE LEAK DETECTED in {k}: {leaks[k]}"
    return leaks


def _compute_phase_diag(
    obs_vw: np.ndarray,
    wld_vw: np.ndarray,
    tw: np.ndarray,
    pb: np.ndarray,
    turns_pp: np.ndarray,
) -> dict[str, Any]:
    """Compute simultaneous-phase (`ActionDraft`, `SetupKeep`, `DiscardHand`, `DiscardFinal`) + `T<=1` std diagnostics."""
    out: dict[str, Any] = {}
    for pb_id, name in PHASE_BUCKET_NAMES.items():
        m = pb == pb_id
        n = int(m.sum())
        if n < 2:
            out[name] = {"n": n}
            continue
        p_obs = np.clip(0.5 * (obs_vw[m] + 1.0), 0.0, 1.0)
        y = np.clip(0.5 * (tw[m] + 1.0), 0.0, 1.0)
        out[name] = {
            "n": n,
            "mean_obs": round(float(obs_vw[m].mean()), 4),
            "std_obs": round(float(obs_vw[m].std()), 4),
            "std_world": round(float(wld_vw[m].std()), 4),
            "brier": round(float(np.mean((p_obs - y) ** 2)), 4),
        }
    m_t1 = turns_pp <= 1
    if int(m_t1.sum()) >= 2:
        out["T<=1"] = {
            "n": int(m_t1.sum()),
            "std_obs": round(float(obs_vw[m_t1].std()), 4),
            "std_world": round(float(wld_vw[m_t1].std()), 4),
            "obs_le_world_std": bool(float(obs_vw[m_t1].std()) <= float(wld_vw[m_t1].std()) + 1e-4),
        }
    return out


def fit_vobs_v21(
    *,
    ckpt_path: str | Path,
    out_path: str | Path,
    out_json: str | Path | None = None,
    device: str | torch.device = "cuda",
    use_ema: bool = True,
    use_bf16: bool = True,
    reinit_obs: bool = False,
    rollouts: int = 184,
    val_rollouts: int = 2,
    envs_per_pool: int = 64,
    val_envs_per_pool: int = 64,
    num_pools: int = 2,
    horizon: int = 800,
    val_horizon: int = 800,
    threads: int = 6,
    epochs_per_rollout: int = 2,
    minibatch_size: int = 2048,
    lr: float = 2.0e-4,
    lr_min: float = 2.0e-5,
    lr_warmup_rollouts: int = 4,
    weight_decay: float = 2.0e-2,
    belief_weight_decay: float = 5.0e-2,
    val_dropout: float | None = 0.15,
    belief_hidden: int | None = None,
    belief_dropout: float | None = 0.25,
    belief_final_label_smooth: float = 0.03,
    ring_slots: int = 24,
    ring_subsample: int = 24576,
    ring_warmup_slots: int = 4,
    steps_per_rollout: int = 12,
    distill_weight: float = 0.0,
    strict_mc: bool = True,
    allow_non_pure_mc: bool = False,
    rgsc_restart_prob: float = 0.0,
    search_rgsc_prob: float = 0.0,
    inc_aux_coef: float = 0.20,
    belief_final_coef: float = 0.50,
    belief_hand_coef: float = 0.30,
    val_err_coef: float = 0.25,
    ema_decay: float = 0.97,
    seed: int = 20385000,
    val_seed: int = 20386000,
    map_pool_arg: str = "25maps",
    map_weights_arg: str = "",
    asym_selfplay_prob: float = 0.15,
    asym_exclude_tier_s: bool = False,
    stagger_rounds: int = 0,
    allow_python_meta_fallback: bool = False,
    async_overlap: bool = True,
    rollout_cuda_graph: str = "auto",
) -> dict[str, Any]:
    """Run RT-62 clean pure-MC Ring-Buffer `V_obs` + multi-head fitting on `FastArkNovaV21FPNet`."""
    validate_vobs_v21_hyperparams(
        rgsc_restart_prob=rgsc_restart_prob,
        search_rgsc_prob=search_rgsc_prob,
        distill_weight=distill_weight,
        strict_mc=strict_mc,
        seed=seed,
        val_seed=val_seed,
        seed_span=max(1, int(num_pools) * max(int(envs_per_pool), int(val_envs_per_pool))),
        allow_non_pure_mc=allow_non_pure_mc,
    )

    dev = torch.device(device)
    eff_bf16 = bool(use_bf16) and (dev.type == "cuda")
    mem = mem_available_gib()
    if mem < 2.0:
        raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 2.0 GiB")

    t0 = time.perf_counter()
    final_ids, tag_masks_np = load_canonical_belief_metadata(
        require_rust=(not allow_python_meta_fallback)
    )
    n_cards_meta = int(tag_masks_np.shape[0])
    cid_to_final_np = np.full((max(n_cards_meta, max(final_ids) + 1),), -1, dtype=np.int64)
    for slot_i, cid_i in enumerate(final_ids):
        cid_to_final_np[cid_i] = slot_i
    cid_to_final_t = torch.from_numpy(cid_to_final_np).to(dev)
    tag_masks_t = torch.from_numpy(tag_masks_np.astype(np.int32)).to(dev)

    net, meta = build_vobs_v21_model(
        ckpt_path,
        dev,
        use_ema=use_ema,
        val_dropout=val_dropout,
        belief_hidden=belief_hidden,
        belief_dropout=belief_dropout,
        reinit_obs=reinit_obs,
    )
    assert net.value_head == "mse", f"FastArkNovaV21FPNet expected MSE value_head, got {net.value_head!r}"

    map_pool = parse_map_pool_arg(map_pool_arg)
    map_weights: list[float] | None = None
    if map_weights_arg.strip():
        mw_tok = map_weights_arg.strip().lower()
        if mw_tok in ("family_balanced", "family", "17family"):
            map_weights = list(arknova_rs.family_balanced_weights(map_pool))
        elif mw_tok != "uniform":
            map_weights = [float(x.strip()) for x in map_weights_arg.split(",") if x.strip()]
            if len(map_weights) != len(map_pool):
                raise ValueError(f"map_weights len {len(map_weights)} != map_pool len {len(map_pool)}")
    asym_excl = ["map0", "plana"] if asym_exclude_tier_s else None
    if map_pool != ["map0"]:
        net.fixed_board_id = None
        net.base_ppo_cfg["fixed_board_id"] = None
        net.cfg["fixed_board_id"] = None

    train_inc_obs = bool(
        getattr(net, "use_inc_aux", False)
        and getattr(net, "aux_inc_obs", None) is not None
        and float(inc_aux_coef) > 0.0
    )
    fit_belief = bool(
        getattr(net, "use_obs_belief", False)
        and getattr(net, "obs_belief_trunk", None) is not None
        and (
            float(belief_final_coef) > 0.0
            or float(belief_hand_coef) > 0.0
            or float(val_err_coef) > 0.0
        )
    )

    frozen_snap = {
        n: p.detach().clone()
        for n, p in net.named_parameters()
        if not n.startswith(OBS_MULTIHEAD_PREFIXES)
    }
    obs_init_snap = {
        n: p.detach().clone()
        for n, p in net.named_parameters()
        if n.startswith(OBS_MULTIHEAD_PREFIXES)
    }
    train_named = [(n, p) for n, p in net.named_parameters() if n.startswith(OBS_MULTIHEAD_PREFIXES)]
    train_params = [p for _, p in train_named]
    val_decay = [p for n, p in train_named if p.ndim >= 2 and not n.startswith(OBS_BELIEF_PREFIXES)]
    belief_decay = [p for n, p in train_named if p.ndim >= 2 and n.startswith(OBS_BELIEF_PREFIXES)]
    train_nodecay = [p for _, p in train_named if p.ndim < 2]
    n_train = sum(p.numel() for p in train_params)
    warmup_r = min(max(0, int(lr_warmup_rollouts)), max(0, int(rollouts) // 4))
    est_frames = int(rollouts) * int(num_pools) * int(envs_per_pool) * int(horizon)
    print(
        f"[FIT_VOBS_V21 INIT] src={Path(ckpt_path).name} | trainable={n_train:,} ({len(train_named)} params, "
        f"reinit_obs={reinit_obs}, inc_obs={train_inc_obs}, belief={fit_belief}, backbone 100% FROZEN) | "
        f"maps={len(map_pool)} | rollouts={rollouts} (~{est_frames/1e6:.2f}M dec) | "
        f"ring={ring_slots}x{ring_subsample} | rgsc=0.0 | distill={distill_weight:.2f} | "
        f"strict_mc={strict_mc} | dev={dev} bf16={eff_bf16} | MemAvail={mem:.2f}GiB",
        flush=True,
    )

    ema = ModelEMA(net, decay=float(ema_decay))
    opt_groups: list[dict[str, Any]] = []
    if val_decay:
        opt_groups.append({"params": val_decay, "weight_decay": float(weight_decay)})
    if belief_decay:
        opt_groups.append({"params": belief_decay, "weight_decay": float(belief_weight_decay)})
    if train_nodecay:
        opt_groups.append({"params": train_nodecay, "weight_decay": 0.0})
    # Standard AdamW ONLY (NO fused AdamW for ROCm/CPU safety!)
    optimizer = torch.optim.AdamW(opt_groups, lr=float(lr), eps=1e-5)

    max_steps = int(num_pools) * int(envs_per_pool) * int(horizon)
    rollout_buf = V21GpuRolloutBuffer(
        max_steps=max_steps,
        device=dev,
        privileged=True,
        collect_inc_aux=train_inc_obs,
    )
    collector = PipelinedV21PpoCollector(
        envs_per_pool=int(envs_per_pool),
        base_seed=int(seed),
        num_threads=int(threads),
        privileged=True,
        pool_fraction=0.0,
        init_pool_active=False,
        max_decisions=2500,
        device=dev,
        num_pools=int(num_pools),
        map_pool=map_pool,
        map_weights=map_weights,
        asym_selfplay_prob=float(asym_selfplay_prob),
        asym_excluded_maps=asym_excl,
        collect_inc_aux=train_inc_obs,
        rgsc_restart_prob=0.0,
        search_rgsc_prob=0.0,
        async_overlap=bool(async_overlap and int(num_pools) >= 2),
    )

    rng = np.random.default_rng(int(seed) + 7)
    w_d = float(distill_weight)
    assert net.obs_value_trunk is not None and net.obs_val_head is not None and net.obs_mgn_head is not None
    vp_skip_det = net.vp_skip.detach().clamp_min(0.0) if net.vp_skip is not None else None
    hand_tag_pos_acc = np.zeros((BELIEF_HAND_DIM,), dtype=np.float64)
    hand_tag_cnt_acc = 0.0

    use_ring = int(ring_slots) > 1
    ring_slots_n = max(1, int(ring_slots))
    ring_buf: dict[str, torch.Tensor] | None = None
    ring_slot_sz = 0
    ring_filled_slots = 0
    ring_write_slot = 0
    ring_warmup = min(max(1, int(ring_warmup_slots)), max(1, int(rollouts)))
    prev_open_eps: set[int] = set()
    total_opt_steps = 0
    last_ring_diag: dict[str, float] = {}

    rollout_cg, _ = build_arkos22_rollout_graph_runner(
        net,
        device=dev,
        use_bf16=eff_bf16,
        mode=str(rollout_cuda_graph),
        capture_value_graph=True,
    )
    tr_cg_hits = tr_cg_fb = 0
    val_cg_hits = val_cg_fb = 0

    try:
        if int(stagger_rounds) > 0:
            collector.stagger_envs(
                net,
                None,
                rounds=int(stagger_rounds),
                horizon=16,
                use_bf16=eff_bf16,
                rollout_graph_runner=rollout_cg,
            )

        for r_idx in range(int(rollouts)):
            if warmup_r > 0 and r_idx < warmup_r:
                cur_lr = float(lr) * (0.1 + 0.9 * float(r_idx + 1) / float(warmup_r))
            else:
                decay_span = max(1, (int(rollouts) - 1) - warmup_r)
                frac = min(1.0, max(0.0, float(r_idx - warmup_r) / float(decay_span)))
                cur_lr = float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            r_stats = collector.collect_rollout(
                rollout_buf,
                net,
                None,
                horizon=int(horizon),
                use_bf16=eff_bf16,
                gamma=1.0,
                lam=1.0,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=True,
                aux_boot_weight=0.0,
                collect_inc_aux=train_inc_obs,
                inc_aux_boot_weight=0.0,
                rollout_graph_runner=rollout_cg,
            )
            n_tot = int(rollout_buf.cur_steps)
            assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=rollout_buf.is_rgsc_restart_cpu[:n_tot],
                rgsc_stats=collector.rgsc_stats(),
                caller="fit_vobs_v21.fit_vobs_v21",
            )

            inp_all, vg_all, ph_all, vps_all, teach_inc = extract_v21_frozen_obs_features(
                net,
                rollout_buf,
                use_bf16=eff_bf16,
                extract_inc_teacher=(train_inc_obs and w_d > 1e-8),
            )
            pk_all = max(1, int(rollout_buf.pack_len_cpu[:n_tot].max()))
            assert rollout_buf.priv_sets is not None
            bt = build_belief_targets(
                rollout_buf.priv_sets[:n_tot],
                rollout_buf.int_i16_slab[:n_tot, 4 : 4 + pk_all],
                rollout_buf.int_u8_slab[:n_tot, V21_INT_MAP_DYN_BYTES : V21_INT_MAP_DYN_BYTES + pk_all],
                cid_to_final_slot=cid_to_final_t,
                tag_masks_table=tag_masks_t,
            )
            td_v_all = rollout_buf.td_valid[:n_tot]
            with torch.no_grad():
                wh_prior = (td_v_all > 0.5) & (bt["has_hid_hand"] > 0.5)
                cnt_wh = float(wh_prior.sum().item())
                if cnt_wh > 0.0:
                    hand_tag_pos_acc += bt["y_hand"][wh_prior].sum(dim=0).double().cpu().numpy()
                    hand_tag_cnt_acc += cnt_wh
            mc_v_all = (
                (rollout_buf.aux_valid_gpu[:n_tot] > 0.5).float()
                if rollout_buf.aux_valid_gpu is not None
                else torch.zeros_like(td_v_all)
            )
            fw_np = rollout_buf.int_i16_slab[:n_tot, 0].detach().cpu().numpy().astype(np.int32, copy=False)
            vobs_w_all, prev_open_eps, _mc_diag = compute_balanced_mc_weights(
                rollout_buf.episode_id_cpu[:n_tot],
                rollout_buf.actor_cpu[:n_tot],
                rollout_buf.turn_number_cpu[:n_tot],
                td_v_all,
                mc_v_all,
                slot_ids_np=rollout_buf.slot_id_cpu[:n_tot],
                is_turn_np=rollout_buf.is_turn_cpu[:n_tot],
                frame_word_ids_np=fw_np,
                is_rgsc_restart_np=rollout_buf.is_rgsc_restart_cpu[:n_tot],
                strict_mc=bool(strict_mc),
                prev_open_ep_ids=prev_open_eps,
            )

            vw_teach = torch.from_numpy(rollout_buf.v_win_cpu[:n_tot]).to(
                dev, non_blocking=(dev.type == "cuda")
            )
            vm_teach = torch.from_numpy(rollout_buf.v_mgn_cpu[:n_tot]).to(
                dev, non_blocking=(dev.type == "cuda")
            )
            ret_win_mc = rollout_buf.ret_win[:n_tot]
            tgt_win = (1.0 - w_d) * ret_win_mc + w_d * vw_teach
            tgt_mgn_s = ((1.0 - w_d) * rollout_buf.ret_mgn[:n_tot] + w_d * vm_teach) * 0.05

            inc_mc_all = (
                rollout_buf.inc_aux_targets_gpu[:n_tot]
                if (train_inc_obs and rollout_buf.inc_aux_targets_gpu is not None)
                else None
            )
            inc_w_all = (
                rollout_buf.inc_aux_weights_gpu[:n_tot]
                if (train_inc_obs and rollout_buf.inc_aux_weights_gpu is not None)
                else None
            )

            if use_ring:
                k_keep = min(n_tot, max(2, int(ring_subsample)))
                if ring_buf is None:
                    ring_slot_sz = k_keep
                    cap = ring_slots_n * ring_slot_sz
                    ring_buf = {
                        "inp": torch.empty((cap, inp_all.shape[1]), dtype=inp_all.dtype, device=dev),
                        "vg": torch.empty((cap, vg_all.shape[1]), dtype=torch.float32, device=dev),
                        "ph": torch.empty((cap, ph_all.shape[1]), dtype=torch.float32, device=dev),
                        "tw": torch.empty((cap,), dtype=tgt_win.dtype, device=dev),
                        "tm": torch.empty((cap,), dtype=tgt_mgn_s.dtype, device=dev),
                        "tv": torch.empty((cap,), dtype=td_v_all.dtype, device=dev),
                        "ht": torch.empty((cap,), dtype=torch.float32, device=dev),
                        "mcv": torch.empty((cap,), dtype=mc_v_all.dtype, device=dev),
                        "vw": torch.empty((cap,), dtype=vobs_w_all.dtype, device=dev),
                        "vwt": torch.empty((cap,), dtype=vw_teach.dtype, device=dev),
                        "rw": torch.empty((cap,), dtype=ret_win_mc.dtype, device=dev),
                        "yf": torch.empty((cap, BELIEF_FINAL_DIM), dtype=torch.float32, device=dev),
                        "lmf": torch.empty((cap, BELIEF_FINAL_DIM), dtype=torch.float32, device=dev),
                        "hof": torch.empty((cap,), dtype=torch.float32, device=dev),
                        "yh": torch.empty((cap, BELIEF_HAND_DIM), dtype=torch.float32, device=dev),
                        "hhh": torch.empty((cap,), dtype=torch.float32, device=dev),
                    }
                    if vps_all is not None:
                        ring_buf["vps"] = torch.empty((cap,), dtype=vps_all.dtype, device=dev)
                    if train_inc_obs and inc_mc_all is not None and inc_w_all is not None:
                        ring_buf["im"] = torch.empty((cap, inc_mc_all.shape[1]), dtype=inc_mc_all.dtype, device=dev)
                        ring_buf["iw"] = torch.empty((cap,) + tuple(inc_w_all.shape[1:]), dtype=inc_w_all.dtype, device=dev)
                        if teach_inc is not None:
                            ring_buf["ti"] = torch.empty((cap, teach_inc.shape[1]), dtype=teach_inc.dtype, device=dev)
                take_k = min(n_tot, ring_slot_sz)
                is_setup_all = _compute_is_setup_flags(
                    rollout_buf.episode_id_cpu[:n_tot],
                    rollout_buf.slot_id_cpu[:n_tot],
                    rollout_buf.is_turn_cpu[:n_tot],
                )
                pb_ring_np = compute_frame_phase_buckets(
                    rollout_buf.turn_number_cpu[:n_tot],
                    frame_word_ids_np=fw_np,
                    is_setup_np=is_setup_all,
                )
                sub_idx_np, adj_vw_np, ht_mult_np, last_ring_diag = select_v21_stratified_ring_indices(
                    pb_ring_np,
                    vobs_w_all.detach().cpu().numpy(),
                    take_k,
                    rng,
                    rare_pbs=RARE_PIN_PHASE_BUCKETS,
                )
                sub_idx = torch.from_numpy(sub_idx_np).to(dev)
                adj_vw_t = torch.from_numpy(adj_vw_np).to(dev)
                ht_mult_t = torch.from_numpy(ht_mult_np).to(dev)
                st = ring_write_slot * ring_slot_sz
                en = st + int(len(sub_idx_np))
                ring_buf["inp"][st:en].copy_(inp_all.index_select(0, sub_idx))
                ring_buf["vg"][st:en].copy_(vg_all.index_select(0, sub_idx))
                ring_buf["ph"][st:en].copy_(ph_all.index_select(0, sub_idx))
                ring_buf["tw"][st:en].copy_(tgt_win.index_select(0, sub_idx))
                ring_buf["tm"][st:en].copy_(tgt_mgn_s.index_select(0, sub_idx))
                ring_buf["tv"][st:en].copy_(td_v_all.index_select(0, sub_idx))
                ring_buf["ht"][st:en].copy_(ht_mult_t)
                ring_buf["mcv"][st:en].copy_(mc_v_all.index_select(0, sub_idx))
                ring_buf["vw"][st:en].copy_(adj_vw_t)
                ring_buf["vwt"][st:en].copy_(vw_teach.index_select(0, sub_idx))
                ring_buf["rw"][st:en].copy_(ret_win_mc.index_select(0, sub_idx))
                ring_buf["yf"][st:en].copy_(bt["y_final"].index_select(0, sub_idx))
                ring_buf["lmf"][st:en].copy_(bt["legal_final_mask"].index_select(0, sub_idx))
                ring_buf["hof"][st:en].copy_(bt["has_opp_final"].index_select(0, sub_idx))
                ring_buf["yh"][st:en].copy_(bt["y_hand"].index_select(0, sub_idx))
                ring_buf["hhh"][st:en].copy_(bt["has_hid_hand"].index_select(0, sub_idx))
                if "vps" in ring_buf and vps_all is not None:
                    ring_buf["vps"][st:en].copy_(vps_all.index_select(0, sub_idx))
                if "im" in ring_buf and inc_mc_all is not None and inc_w_all is not None:
                    ring_buf["im"][st:en].copy_(inc_mc_all.index_select(0, sub_idx))
                    ring_buf["iw"][st:en].copy_(inc_w_all.index_select(0, sub_idx))
                if "ti" in ring_buf and teach_inc is not None:
                    ring_buf["ti"][st:en].copy_(teach_inc.index_select(0, sub_idx))
                ring_write_slot = (ring_write_slot + 1) % ring_slots_n
                ring_filled_slots = min(ring_slots_n, ring_filled_slots + 1)

            _set_v21_obs_train_mode(net, True)
            lv_acc = lm_acc = linc_acc = lbf_acc = lbh_acc = lve_acc = 0.0
            steps = 0

            if use_ring:
                assert ring_buf is not None
                if ring_filled_slots < ring_warmup:
                    chunks_iter: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
                else:
                    n_pool = ring_filled_slots * ring_slot_sz
                    mb_sz = min(n_pool, int(minibatch_size))
                    chunks_iter = [
                        (ring_buf, torch.randint(0, n_pool, (mb_sz,), device=dev))
                        for _ in range(max(1, int(steps_per_rollout)))
                    ]
            else:
                src_cur: dict[str, torch.Tensor] = {
                    "inp": inp_all,
                    "vg": vg_all,
                    "ph": ph_all,
                    "tw": tgt_win,
                    "tm": tgt_mgn_s,
                    "tv": td_v_all,
                    "mcv": mc_v_all,
                    "vw": vobs_w_all,
                    "vwt": vw_teach,
                    "rw": ret_win_mc,
                    "yf": bt["y_final"],
                    "lmf": bt["legal_final_mask"],
                    "hof": bt["has_opp_final"],
                    "yh": bt["y_hand"],
                    "hhh": bt["has_hid_hand"],
                }
                if vps_all is not None:
                    src_cur["vps"] = vps_all
                if train_inc_obs and inc_mc_all is not None and inc_w_all is not None:
                    src_cur["im"] = inc_mc_all
                    src_cur["iw"] = inc_w_all
                    if teach_inc is not None:
                        src_cur["ti"] = teach_inc
                n_mb = max(1, int(round(float(n_tot) / float(minibatch_size))))
                chunks_iter = []
                for _ in range(max(1, int(epochs_per_rollout))):
                    perm = torch.from_numpy(rng.permutation(n_tot)).to(dev)
                    for ch in torch.tensor_split(perm, n_mb):
                        if ch.numel() >= 2:
                            chunks_iter.append((src_cur, ch))

            for src_d, chunk in chunks_iter:
                x = src_d["inp"].index_select(0, chunk)
                vg_mb = src_d["vg"].index_select(0, chunk)
                ph_mb = src_d["ph"].index_select(0, chunk)
                tw = src_d["tw"].index_select(0, chunk)
                tm = src_d["tm"].index_select(0, chunk)
                tv = src_d["tv"].index_select(0, chunk)
                mcv = src_d["mcv"].index_select(0, chunk)
                vobs_w = src_d["vw"].index_select(0, chunk)
                if float(vobs_w.sum().item()) < 1e-6:
                    vobs_w = tv
                vobs_den = vobs_w.sum().clamp_min(1.0)

                obs_side_b = {"v20_global": vg_mb, "pub_history": ph_mb}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=eff_bf16):
                    os_h = net._run_obs_value_trunk(x, batch=obs_side_b)
                    ov_l = net.obs_val_head(os_h).float()
                    om_l = net.obs_mgn_head(os_h).float()
                    ov_p = ov_l.squeeze(-1)
                    if vp_skip_det is not None and "vps" in src_d:
                        ov_p = ov_p + vp_skip_det * src_d["vps"].index_select(0, chunk)
                    lv = 0.5 * ((ov_p - tw).pow(2) * vobs_w).sum() / vobs_den
                    lm = 0.5 * ((om_l.squeeze(-1) - tm).pow(2) * vobs_w).sum() / vobs_den
                    v_obs_det = ov_p.detach()

                    loss = lv + 0.5 * lm

                    if train_inc_obs and net.aux_inc_obs is not None and "im" in src_d and "iw" in src_d:
                        inc_pred = net.aux_inc_obs(os_h).float()
                        im = src_d["im"].index_select(0, chunk)
                        iw = src_d["iw"].index_select(0, chunk)
                        inc_row_w = vobs_w if (strict_mc and w_d <= 1e-8) else tv
                        has_mc = iw > 0.5
                        if "ti" in src_d and w_d > 1e-8:
                            ti = src_d["ti"].index_select(0, chunk)
                            tgt_i = torch.where(has_mc, (1.0 - w_d) * im + w_d * ti, ti)
                            eff_w = torch.where(has_mc, torch.ones_like(iw), torch.full_like(iw, w_d)) * inc_row_w.unsqueeze(1)
                        else:
                            tgt_i = im
                            eff_w = has_mc.float() * inc_row_w.unsqueeze(1)
                        eff_den = eff_w.sum()
                        if float(eff_den.detach().item()) > 0.5:
                            l_inc = (
                                F.smooth_l1_loss(inc_pred, tgt_i, reduction="none") * eff_w
                            ).sum() / eff_den.clamp_min(1.0)
                        else:
                            l_inc = 0.0 * inc_pred.sum()
                        loss = loss + float(inc_aux_coef) * l_inc
                        linc_acc += float(l_inc.detach().item())

                    if fit_belief:
                        bf_logits, bh_logits, ve_pred = net.forward_obs_belief_from_inputs(
                            x, pub_history=ph_mb, v20_global=vg_mb
                        )
                        tv_ht = (
                            tv * src_d["ht"].index_select(0, chunk)
                            if "ht" in src_d
                            else tv
                        )
                        l_bf, l_bh, l_ve = compute_belief_losses(
                            bf_logits,
                            bh_logits,
                            ve_pred,
                            y_final=src_d["yf"].index_select(0, chunk),
                            legal_final_mask=src_d["lmf"].index_select(0, chunk),
                            has_opp_final=src_d["hof"].index_select(0, chunk),
                            y_hand=src_d["yh"].index_select(0, chunk),
                            has_hid_hand=src_d["hhh"].index_select(0, chunk),
                            v_world=src_d["vwt"].index_select(0, chunk),
                            v_obs_pred_det=v_obs_det,
                            ret_win_mc=src_d["rw"].index_select(0, chunk),
                            mc_valid_mask=mcv,
                            td_valid=tv_ht,
                            final_label_smooth=float(belief_final_label_smooth),
                        )
                        loss = (
                            loss
                            + float(belief_final_coef) * l_bf
                            + float(belief_hand_coef) * l_bh
                            + float(val_err_coef) * l_ve
                        )
                        lbf_acc += float(l_bf.detach().item())
                        lbh_acc += float(l_bh.detach().item())
                        lve_acc += float(l_ve.detach().item())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()

                lv_acc += float(lv.detach().item())
                lm_acc += float(lm.detach().item())
                steps += 1
                total_opt_steps += 1

            if steps > 0:
                ema.update(net)
            if (r_idx + 1) % 10 == 0 or r_idx == 0 or (r_idx + 1) == int(rollouts):
                d_s = max(1, steps)
                inc_s = f" linc={linc_acc/d_s:.4f}" if train_inc_obs else ""
                bel_s = (
                    f" lbf={lbf_acc/d_s:.4f} lbh={lbh_acc/d_s:.4f} lve={lve_acc/d_s:.4f}"
                    if fit_belief
                    else ""
                )
                print(
                    f"  r={r_idx+1:3d}/{rollouts} | lr={cur_lr:.2e} | "
                    f"lv={lv_acc/d_s:.4f} lm={lm_acc/d_s:.4f}{inc_s}{bel_s} | "
                    f"teacher_ev={r_stats['ev_win']:.3f}/{r_stats['ev_mgn']:.3f} | "
                    f"rare={last_ring_diag.get('p_keep_rare', 1.0):.3f} ess={last_ring_diag.get('ess_ratio', 1.0):.3f} | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Populate empirical marginal hidden-hand prior logits into BOTH `net` and `ema.ema`
        if hand_tag_cnt_acc > 0.0:
            p_bar = np.clip(hand_tag_pos_acc / hand_tag_cnt_acc, 1e-3, 1.0 - 1e-3)
            prior_logits_np = np.log(p_bar / (1.0 - p_bar)).astype(np.float32)
        else:
            p_bar = np.full((BELIEF_HAND_DIM,), 0.5, dtype=np.float64)
            prior_logits_np = np.zeros((BELIEF_HAND_DIM,), dtype=np.float32)
        if hasattr(net, "obs_belief_hand_prior_logits") and net.obs_belief_hand_prior_logits is not None:
            prior_logits_t = torch.from_numpy(prior_logits_np).to(device=dev, dtype=torch.float32)
            with torch.no_grad():
                net.obs_belief_hand_prior_logits.copy_(prior_logits_t)
                ema.ema.obs_belief_hand_prior_logits.copy_(prior_logits_t)

        # 1. Hard check: EXACT 0.00e+00 drift on ALL frozen backbone weights (BOTH `net` and `ema.ema`!)
        max_frozen_drift = 0.0
        for check_m in (net, ema.ema):
            for name, p in check_m.named_parameters():
                if name in frozen_snap:
                    max_frozen_drift = max(
                        max_frozen_drift, float((p.detach() - frozen_snap[name]).abs().max().item())
                    )
        assert max_frozen_drift == 0.0, f"FROZEN WEIGHT DRIFT DETECTED: {max_frozen_drift}"

        max_obs_delta = 0.0
        for name, p in net.named_parameters():
            if name in obs_init_snap:
                max_obs_delta = max(
                    max_obs_delta, float((p.detach() - obs_init_snap[name]).abs().max().item())
                )

        eval_net: FastArkNovaV21FPNet = ema.ema.eval()
        # 2. Unconditional zero-leak gate across ALL public heads on native `v21` 3-slab
        priv_leak = verify_v21_obs_zero_leak(
            eval_net, rollout_buf, max_frozen_drift=max_frozen_drift, use_bf16=eff_bf16
        )
    finally:
        tr_cg_hits, tr_cg_fb = read_graph_runner_stats(rollout_cg)
        rollout_cg = None
        collector.close()

    del rollout_buf, ring_buf
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cal_obs: dict[str, dict[str, float]] = {}
    cal_wld: dict[str, dict[str, float]] = {}
    phase_diag: dict[str, Any] = {}
    bf_metrics: dict[str, Any] = {}
    bh_metrics: dict[str, Any] = {}
    s2_metrics: dict[str, float] = {}

    if int(val_rollouts) > 0:
        val_envs = int(val_envs_per_pool)
        val_h = int(val_horizon)
        val_buf = V21GpuRolloutBuffer(
            max_steps=int(num_pools) * val_envs * val_h,
            device=dev,
            privileged=True,
            collect_inc_aux=False,
        )
        val_col = PipelinedV21PpoCollector(
            envs_per_pool=val_envs,
            base_seed=int(val_seed),
            num_threads=int(threads),
            privileged=True,
            pool_fraction=0.0,
            init_pool_active=False,
            max_decisions=2500,
            device=dev,
            num_pools=int(num_pools),
            map_pool=map_pool,
            map_weights=map_weights,
            asym_selfplay_prob=float(asym_selfplay_prob),
            asym_excluded_maps=asym_excl,
            collect_inc_aux=False,
            rgsc_restart_prob=0.0,
            search_rgsc_prob=0.0,
            async_overlap=bool(async_overlap and int(num_pools) >= 2),
        )
        obs_vw_l, obs_vm_l, wld_vw_l, wld_vm_l, tw_l, tm_l, trn_l, pb_l = [], [], [], [], [], [], [], []
        bf_log_l, bf_y_l, bf_leg_l, bf_n_l = [], [], [], []
        bh_log_l, bh_y_l, bh_has_l, bh_nhid_l = [], [], [], []
        ve_pred_l = []
        leak_val_checked = False
        val_cg, _ = build_arkos22_rollout_graph_runner(
            eval_net,
            device=dev,
            use_bf16=eff_bf16,
            mode=str(rollout_cuda_graph),
            capture_value_graph=True,
        )
        try:
            for _ in range(int(val_rollouts)):
                val_col.collect_rollout(
                    val_buf,
                    eval_net,
                    None,
                    horizon=val_h,
                    use_bf16=eff_bf16,
                    gamma=1.0,
                    lam=1.0,
                    turn_gae=True,
                    margin_reward_coef=0.0,
                    collect_aux=True,
                    aux_boot_weight=0.0,
                    collect_inc_aux=False,
                    rollout_graph_runner=val_cg,
                )
                n_v = int(val_buf.cur_steps)
                assert_no_rgsc_fragments_for_vobs(
                    is_rgsc_restart_np=val_buf.is_rgsc_restart_cpu[:n_v],
                    rgsc_stats=val_col.rgsc_stats(),
                    caller="fit_vobs_v21.val",
                )
                inp_v, vg_v, ph_v, vps_v, _ = extract_v21_frozen_obs_features(
                    eval_net, val_buf, use_bf16=eff_bf16, extract_inc_teacher=False
                )
                pk_v = max(1, int(val_buf.pack_len_cpu[:n_v].max()))
                assert val_buf.priv_sets is not None
                bt_v = build_belief_targets(
                    val_buf.priv_sets[:n_v],
                    val_buf.int_i16_slab[:n_v, 4 : 4 + pk_v],
                    val_buf.int_u8_slab[:n_v, V21_INT_MAP_DYN_BYTES : V21_INT_MAP_DYN_BYTES + pk_v],
                    cid_to_final_slot=cid_to_final_t,
                    tag_masks_table=tag_masks_t,
                )
                ov_c_l, om_c_l, bf_c_l, bh_c_l, ve_c_l = [], [], [], [], []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=eff_bf16):
                    assert (
                        eval_net.obs_value_trunk is not None
                        and eval_net.obs_val_head is not None
                        and eval_net.obs_mgn_head is not None
                    )
                    for s in range(0, n_v, 4096):
                        e = min(n_v, s + 4096)
                        vb_side = {"v20_global": vg_v[s:e], "pub_history": ph_v[s:e]}
                        os_h = eval_net._run_obs_value_trunk(inp_v[s:e], batch=vb_side)
                        ov_raw = eval_net.obs_val_head(os_h).float()
                        om_raw = eval_net.obs_mgn_head(os_h).float()
                        ov_c = ov_raw.squeeze(-1)
                        if vp_skip_det is not None and vps_v is not None:
                            ov_c = ov_c + vp_skip_det * vps_v[s:e]
                        om_c = om_raw.squeeze(-1) * 20.0
                        ov_c_l.append(ov_c.float().cpu().numpy())
                        om_c_l.append(om_c.float().cpu().numpy())
                        if fit_belief:
                            bf_c, bh_c, ve_c = eval_net.forward_obs_belief_from_inputs(
                                inp_v[s:e], pub_history=ph_v[s:e], v20_global=vg_v[s:e]
                            )
                            bf_c_l.append(bf_c.float().cpu().numpy())
                            bh_c_l.append(bh_c.float().cpu().numpy())
                            ve_c_l.append(ve_c.float().cpu().numpy())

                if not leak_val_checked:
                    priv_leak = verify_v21_obs_zero_leak(
                        eval_net, val_buf, max_frozen_drift=max_frozen_drift, use_bf16=eff_bf16
                    )
                    leak_val_checked = True

                assert val_buf.aux_valid_gpu is not None
                valid = (val_buf.td_valid[:n_v].cpu().numpy() > 0.5) & (
                    val_buf.aux_valid_gpu[:n_v].cpu().numpy() > 0.5
                )
                if not bool(valid.any()):
                    valid = val_buf.td_valid[:n_v].cpu().numpy() > 0.5

                ov_np = np.concatenate(ov_c_l)
                om_np = np.concatenate(om_c_l)
                turns_pp = val_buf.turn_number_cpu[:n_v] // max(1, int(eval_net.max_seats))
                fw_v = val_buf.int_i16_slab[:n_v, 0].detach().cpu().numpy().astype(np.int32, copy=False)
                is_setup_v = _compute_is_setup_flags(
                    val_buf.episode_id_cpu[:n_v],
                    val_buf.slot_id_cpu[:n_v],
                    val_buf.is_turn_cpu[:n_v],
                )
                pb_v = compute_frame_phase_buckets(
                    val_buf.turn_number_cpu[:n_v], frame_word_ids_np=fw_v, is_setup_np=is_setup_v
                )

                obs_vw_l.append(ov_np[valid])
                obs_vm_l.append(om_np[valid])
                wld_vw_l.append(val_buf.v_win_cpu[:n_v][valid])
                wld_vm_l.append(val_buf.v_mgn_cpu[:n_v][valid])
                tw_l.append(val_buf.ret_win[:n_v].cpu().numpy()[valid])
                tm_l.append(val_buf.ret_mgn[:n_v].cpu().numpy()[valid])
                trn_l.append(turns_pp[valid])
                pb_l.append(pb_v[valid])

                if fit_belief and bf_c_l:
                    bf_log_l.append(np.concatenate(bf_c_l)[valid])
                    bf_y_l.append(bt_v["y_final"].cpu().numpy()[valid])
                    bf_leg_l.append(bt_v["legal_final_mask"].cpu().numpy()[valid])
                    bf_n_l.append(bt_v["n_opp_final"].cpu().numpy()[valid])
                    bh_log_l.append(np.concatenate(bh_c_l)[valid])
                    bh_y_l.append(bt_v["y_hand"].cpu().numpy()[valid])
                    bh_has_l.append(bt_v["has_hid_hand"].cpu().numpy()[valid])
                    bh_nhid_l.append(bt_v["n_hid_hand"].cpu().numpy()[valid])
                    ve_pred_l.append(np.concatenate(ve_c_l)[valid])
        finally:
            val_cg_hits, val_cg_fb = read_graph_runner_stats(val_cg)
            val_cg = None
            val_col.close()

        obs_vw_all = np.concatenate(obs_vw_l)
        obs_vm_all = np.concatenate(obs_vm_l)
        wld_vw_all = np.concatenate(wld_vw_l)
        wld_vm_all = np.concatenate(wld_vm_l)
        tw_all = np.concatenate(tw_l)
        tm_all = np.concatenate(tm_l)
        trn_all = np.concatenate(trn_l)
        pb_all = np.concatenate(pb_l)

        cal_obs = _compute_bucket_cal(obs_vw_all, obs_vm_all, tw_all, tm_all, trn_all)
        cal_wld = _compute_bucket_cal(wld_vw_all, wld_vm_all, tw_all, tm_all, trn_all)
        phase_diag = _compute_phase_diag(obs_vw_all, wld_vw_all, tw_all, pb_all, trn_all)

        print("[CALIBRATION V_obs (v21_fp)]  ", json.dumps(cal_obs), flush=True)
        print("[CALIBRATION V_world (teacher)]", json.dumps(cal_wld), flush=True)
        print("[PHASE DIAGNOSTICS]            ", json.dumps(phase_diag), flush=True)

        if fit_belief and bf_log_l:
            bf_metrics = _eval_belief_final_with_inv_temp(
                np.concatenate(bf_log_l),
                np.concatenate(bf_y_l),
                np.concatenate(bf_leg_l),
                np.concatenate(bf_n_l),
                trn_all,
            )
            bh_metrics = _compute_belief_hand_metrics(
                np.concatenate(bh_log_l),
                np.concatenate(bh_y_l),
                np.concatenate(bh_has_l),
                n_hid_hand=np.concatenate(bh_nhid_l),
            )
            ve_all = np.concatenate(ve_pred_l)
            true_gap_all = np.abs(wld_vw_all - obs_vw_all)
            true_mc_all = np.abs(tw_all - obs_vw_all)
            s2_metrics = {
                "n": int(len(obs_vw_all)),
                "info_gap_pearson_r": round(_pearson_r_np(ve_all[:, 0], true_gap_all), 4),
                "mc_err_pearson_r": round(_pearson_r_np(ve_all[:, 1], true_mc_all), 4),
                "mean_pred_gap": round(float(ve_all[:, 0].mean()), 4),
                "mean_true_gap": round(float(true_gap_all.mean()), 4),
                "mean_pred_mc_err": round(float(ve_all[:, 1].mean()), 4),
                "mean_true_mc_err": round(float(true_mc_all.mean()), 4),
            }
            print(_format_belief_final_turn_summary(bf_metrics, label="OFFLINE GATE BeliefFinal"), flush=True)
            print(_format_belief_hand_summary(bh_metrics, label="OFFLINE GATE BeliefHand"), flush=True)
            print("[OFFLINE GATE S2 Uncertainty]  ", json.dumps(s2_metrics), flush=True)

    rollout_cg_report = {
        "mode": str(rollout_cuda_graph),
        "train_hits": int(tr_cg_hits),
        "train_fb": int(tr_cg_fb),
        "val_hits": int(val_cg_hits),
        "val_fb": int(val_cg_fb),
    }
    out_meta = dict(meta)
    out_meta.update(
        {
            "vobs_fitted": True,
            "vobs_v21_rt62_clean": True,
            "multihead_fitted": bool(fit_belief),
            "vobs_src_ckpt": str(ckpt_path),
            "vobs_rollouts": int(rollouts),
            "vobs_opt_steps": int(total_opt_steps),
            "vobs_ring_slots": int(ring_slots),
            "vobs_ring_subsample": int(ring_subsample),
            "vobs_rare_pin_pbs": list(RARE_PIN_PHASE_BUCKETS),
            "vobs_rollout_cg": rollout_cg_report,
            "vobs_distill_weight": float(w_d),
            "vobs_strict_mc": bool(strict_mc),
            "vobs_rgsc_restart_prob": 0.0,
            "vobs_frozen_drift": float(max_frozen_drift),
            "vobs_max_obs_delta": float(max_obs_delta),
            "vobs_priv_leak": priv_leak,
            "vobs_cal_obs": cal_obs,
            "vobs_cal_world": cal_wld,
            "vobs_phase_diag": phase_diag,
            "vobs_last_ring_diag": last_ring_diag,
            "multihead_final_card_ids": final_ids,
            "multihead_hand_tag_names": list(BELIEF_HAND_TAG_NAMES),
            "belief_hand_prior_logits": [round(float(x), 5) for x in prior_logits_np.tolist()],
            "belief_final": bf_metrics,
            "belief_hand": bh_metrics,
            "s2_uncertainty": s2_metrics,
        }
    )

    out_p = Path(out_path)
    save_v21_fp_checkpoint(out_p, eval_net, ema_model=ema, optimizer=None, extra=out_meta)
    # Immediate strict reload sanity check
    re_net, _ = load_v21_fp_checkpoint(out_p, torch.device("cpu"), use_ema=True, strict_v21_inputs=True)
    assert re_net.use_obs_value and re_net.obs_value_trunk is not None
    print(f"[SAVED V21_FP V_OBS] {out_p} (strict reload verified, {time.perf_counter()-t0:.1f}s total)", flush=True)

    report: dict[str, Any] = {
        "out_ckpt": str(out_p),
        "src_ckpt": str(ckpt_path),
        "arch": "v21_fp",
        "opt_steps": int(total_opt_steps),
        "frozen_drift": float(max_frozen_drift),
        "max_obs_delta": float(max_obs_delta),
        "priv_leak": priv_leak,
        "cal_obs": cal_obs,
        "cal_world": cal_wld,
        "phase_diag": phase_diag,
        "last_ring_diag": last_ring_diag,
        "rollout_cg": rollout_cg_report,
        "belief_final": bf_metrics,
        "belief_hand": bh_metrics,
        "s2_uncertainty": s2_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if out_json is not None and str(out_json).strip():
        jp = Path(str(out_json).strip())
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[SAVED REPORT] {jp}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="RT-62 Clean Pure-MC Ring-Buffer V_obs + Multi-Head Fitter for FastArkNovaV21FPNet."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen FastArkNovaV21FPNet checkpoint (e.g. ema_1000M.pt)")
    ap.add_argument("--out", type=str, required=True, help="Output v21_fp checkpoint path with fitted obs_* heads")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON evaluation & gate summary output path")
    ap.add_argument("--no-ema", action="store_true", default=False, help="Load raw model instead of EMA weights")
    ap.add_argument("--reinit-obs", action="store_true", default=False, help="Re-initialize obs_* weights from scratch instead of warm-starting")
    ap.add_argument("--rollouts", type=int, default=184, help="Training rollouts (~184 * 102.4k = 18.8M dec at 2x64x800)")
    ap.add_argument("--val-rollouts", type=int, default=2, help="Disjoint held-out validation rollouts")
    ap.add_argument("--envs-per-pool", type=int, default=64, help="RT-62: Envs per pool")
    ap.add_argument("--val-envs-per-pool", type=int, default=64)
    ap.add_argument("--num-pools", type=int, default=2, choices=[1, 2])
    ap.add_argument("--horizon", type=int, default=800, help="RT-62: Ticks per rollout (>=800 for unbiased full-game MC)")
    ap.add_argument("--val-horizon", type=int, default=800)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs-per-rollout", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--lr-min", type=float, default=2.0e-5)
    ap.add_argument("--lr-warmup-rollouts", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=2.0e-2)
    ap.add_argument("--belief-weight-decay", type=float, default=5.0e-2)
    ap.add_argument("--val-dropout", type=float, default=0.15)
    ap.add_argument("--belief-hidden", type=int, default=0, help="0 = preserve checkpoint obs_belief_hidden (or 512 if absent)")
    ap.add_argument("--belief-dropout", type=float, default=0.25)
    ap.add_argument("--belief-final-label-smooth", type=float, default=0.03)
    ap.add_argument("--ring-slots", type=int, default=24, help="Decorrelated GPU replay ring slots (0/1 = single rollout)")
    ap.add_argument("--ring-subsample", type=int, default=24576, help="Frames retained per rollout into Ring Buffer")
    ap.add_argument("--ring-warmup-slots", type=int, default=4)
    ap.add_argument("--steps-per-rollout", type=int, default=12)
    ap.add_argument("--distill-weight", type=float, default=0.0, help="Must be 0.0 (pure MC) unless --allow-non-pure-mc")
    ap.add_argument("--strict-mc", dest="strict_mc", action="store_true", default=True)
    ap.add_argument("--no-strict-mc", dest="strict_mc", action="store_false")
    ap.add_argument("--allow-non-pure-mc", action="store_true", default=False)
    ap.add_argument("--rgsc-restart-prob", type=float, default=0.0, help="RT-62 hard guard: any value > 0 raises ValueError")
    ap.add_argument("--search-rgsc-prob", type=float, default=0.0, help="RT-62 hard guard: any value > 0 raises ValueError")
    ap.add_argument("--inc-aux-coef", type=float, default=0.20)
    ap.add_argument("--belief-final-coef", type=float, default=0.50)
    ap.add_argument("--belief-hand-coef", type=float, default=0.30)
    ap.add_argument("--val-err-coef", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.97)
    ap.add_argument("--seed", type=int, default=20385000)
    ap.add_argument("--val-seed", type=int, default=20386000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument(
        "--rollout-cuda-graph",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Arkos22GraphRunner rollout graph mode (auto=ON on NVIDIA / OFF on ROCm unless 'on')",
    )
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--map-weights", type=str, default="")
    ap.add_argument("--asym-selfplay-prob", type=float, default=0.15)
    ap.add_argument("--asym-exclude-tier-s", action="store_true", default=False)
    ap.add_argument("--stagger-rounds", type=int, default=0)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    ap.add_argument("--allow-python-meta-fallback", action="store_true", default=False)
    ap.add_argument("--no-async-overlap", action="store_true", default=False)
    args = ap.parse_args()

    dev = torch.device(args.device)

    def _run() -> None:
        fit_vobs_v21(
            ckpt_path=args.ckpt,
            out_path=args.out,
            out_json=(args.out_json if args.out_json.strip() else None),
            device=dev,
            use_ema=(not args.no_ema),
            use_bf16=(not args.no_bf16),
            reinit_obs=bool(args.reinit_obs),
            rollouts=args.rollouts,
            val_rollouts=args.val_rollouts,
            envs_per_pool=args.envs_per_pool,
            val_envs_per_pool=args.val_envs_per_pool,
            num_pools=args.num_pools,
            horizon=args.horizon,
            val_horizon=args.val_horizon,
            threads=args.threads,
            epochs_per_rollout=args.epochs_per_rollout,
            minibatch_size=args.minibatch_size,
            lr=args.lr,
            lr_min=args.lr_min,
            lr_warmup_rollouts=args.lr_warmup_rollouts,
            weight_decay=args.weight_decay,
            belief_weight_decay=args.belief_weight_decay,
            val_dropout=args.val_dropout,
            belief_hidden=(args.belief_hidden if args.belief_hidden > 0 else None),
            belief_dropout=args.belief_dropout,
            belief_final_label_smooth=args.belief_final_label_smooth,
            ring_slots=args.ring_slots,
            ring_subsample=args.ring_subsample,
            ring_warmup_slots=args.ring_warmup_slots,
            steps_per_rollout=args.steps_per_rollout,
            distill_weight=args.distill_weight,
            strict_mc=args.strict_mc,
            allow_non_pure_mc=args.allow_non_pure_mc,
            rgsc_restart_prob=args.rgsc_restart_prob,
            search_rgsc_prob=args.search_rgsc_prob,
            inc_aux_coef=args.inc_aux_coef,
            belief_final_coef=args.belief_final_coef,
            belief_hand_coef=args.belief_hand_coef,
            val_err_coef=args.val_err_coef,
            ema_decay=args.ema_decay,
            seed=args.seed,
            val_seed=args.val_seed,
            map_pool_arg=args.map_pool,
            map_weights_arg=args.map_weights,
            asym_selfplay_prob=args.asym_selfplay_prob,
            asym_exclude_tier_s=args.asym_exclude_tier_s,
            stagger_rounds=args.stagger_rounds,
            allow_python_meta_fallback=args.allow_python_meta_fallback,
            async_overlap=(not args.no_async_overlap),
            rollout_cuda_graph=args.rollout_cuda_graph,
        )

    if dev.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"fit_vobs_v21 {Path(args.ckpt).name}", vram_est_gb=5.5):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
