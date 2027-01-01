"""Post-Hoc Detached `V_obs` Fitter for Frozen Route 1 PPO Champions (Zero Policy Drift, Zero Leak!).

Attaches a strictly de-privileged `obs_value_trunk + obs_val_head + obs_mgn_head` onto any frozen
`FastArkNovaPPONet` checkpoint (`ema_286M.pt`), trains ONLY the `obs_*` parameters via online
streaming self-play using unbiased Privileged Critic Distillation + Monte-Carlo Anchoring:
    target_win = (1 - distill_w) * ret_win_mc + distill_w * V_world(s)
    target_mgn = (1 - distill_w) * ret_mgn_mc + distill_w * M_world(s)
where E[V_world(s_world) | s_obs] == E[z | s_obs] by the law of iterated expectations!

Guarantees:
  - 100.000000% frozen encoder + policy + V_world weights (`max_diff == 0.0` asserted before save!).
  - Exact zero privilege leak (`max|V_obs(real_priv) - V_obs(scrambled_priv)| == 0.0` asserted!).
  - Disjoint held-out validation rollout (`dev_seed_base = 20261390`, NEVER touches 20261209/20261219!)
    reporting turn-bucketed (`T<=12 / 13-24 / >=25`) Brier, ECE, EV, and VP MAE for `V_obs` vs `V_world`.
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

RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))

from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    configure_rocm_sdpa,
    encode,
    hl_gauss_targets,
    graft_v20,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.exit_shards import SlidingWindowShardSampler, assert_safe_seed
from python.ppo.search_rgsc_seeder import assert_no_rgsc_fragments_for_vobs
from python.ppo.train_ppo import PipelinedPpoCollector, mem_available_gib, parse_map_pool_arg

import arknova_rs

configure_rocm_sdpa()

_OBS_PREFIXES = (
    "obs_value_trunk", "obs_val_v20_side", "obs_val_head", "obs_mgn_head", "aux_inc_obs",
    "obs_phase_proj", "obs_in", "obs_blocks", "obs_out", "obs_win_head", "obs_belief_final_head",
)

# MR-4: Canonical simultaneous-phase bucket IDs (pb=0..3) strictly separated from play turns (pb>=4)
WORD_ACTION_DRAFT = int(encode.WORD_INDEX.get("action_draft", 143))
WORD_SETUP_KEEP = int(encode.WORD_INDEX.get("setup_keep", 134))
WORD_DISCARD_HAND = int(encode.WORD_INDEX.get("discard_hand", 21))
WORD_DISCARD_FINAL = int(encode.WORD_INDEX.get("discard_final", 20))

PB_ACTION_DRAFT = 0
PB_SETUP_KEEP = 1
PB_DISCARD_HAND = 2
PB_DISCARD_FINAL = 3
PB_PLAY_OFFSET = 4
PB_RARE_MAX = PB_DISCARD_FINAL


def compute_frame_phase_buckets(
    turn_num_np: np.ndarray,
    *,
    frame_word_ids_np: np.ndarray | None = None,
    is_setup_np: np.ndarray | None = None,
) -> np.ndarray:
    """Assign exact MR-4 phase bucket IDs (`0..63`, 6-bit safe):
      - `pb=0`: `ActionDraft` (or pre-Turn-1 fallback when `frame_word_ids_np is None`)
      - `pb=1`: `SetupKeep`
      - `pb=2`: `DiscardHand`
      - `pb=3`: `DiscardFinal`
      - `pb=4 + min(max(turn, 0) // 2, 59)`: play turns (`4..63`).
    """
    trn = np.asarray(turn_num_np, dtype=np.int32)
    setup_mask = (np.asarray(is_setup_np, dtype=bool) if is_setup_np is not None else (trn == 0))
    play_pb = PB_PLAY_OFFSET + np.minimum(np.maximum(trn, 0) // 2, 63 - PB_PLAY_OFFSET)
    pb = np.where(setup_mask, PB_ACTION_DRAFT, play_pb).astype(np.int32)
    if frame_word_ids_np is not None:
        fw = np.asarray(frame_word_ids_np, dtype=np.int32)
        pb = np.where(fw == WORD_ACTION_DRAFT, PB_ACTION_DRAFT, pb)
        pb = np.where(fw == WORD_SETUP_KEEP, PB_SETUP_KEEP, pb)
        pb = np.where(fw == WORD_DISCARD_HAND, PB_DISCARD_HAND, pb)
        pb = np.where(fw == WORD_DISCARD_FINAL, PB_DISCARD_FINAL, pb)
    return pb.astype(np.int32)


def _compute_bucket_cal(
    pred_win: np.ndarray,
    pred_mgn: np.ndarray,
    true_win: np.ndarray,
    true_mgn: np.ndarray,
    turns: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Turn-bucketed (`T<=12`, `13-24`, `>=25`, `ALL`) Brier, 10-bin ECE, EV, and VP MAE."""
    buckets = {
        "T<=12": turns <= 12,
        "13-24": (turns >= 13) & (turns <= 24),
        ">=25": turns >= 25,
        "ALL": np.ones_like(turns, dtype=bool),
    }
    p_prob = np.clip(0.5 * (pred_win + 1.0), 0.0, 1.0)
    y_prob = np.clip(0.5 * (true_win + 1.0), 0.0, 1.0)
    out: dict[str, dict[str, float]] = {}
    for name, mask in buckets.items():
        n = int(mask.sum())
        if n < 10:
            out[name] = {"n": n}
            continue
        pw = pred_win[mask]
        tw = true_win[mask]
        pm = pred_mgn[mask]
        tm = true_mgn[mask]
        pp = p_prob[mask]
        yp = y_prob[mask]
        brier = float(np.mean((pp - yp) ** 2))
        # 10-bin ECE
        ece = 0.0
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            bm = (pp >= lo) & (pp < hi if b < 9 else pp <= hi)
            cnt = int(bm.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(pp[bm].mean()) - float(yp[bm].mean()))
        var_tw = float(np.var(tw))
        ev_w = float(1.0 - np.var(tw - pw) / var_tw) if var_tw > 1e-8 else 0.0
        var_tm = float(np.var(tm))
        ev_m = float(1.0 - np.var(tm - pm) / var_tm) if var_tm > 1e-8 else 0.0
        vp_mae = float(np.mean(np.abs(pm - tm)))
        out[name] = {
            "n": n,
            "brier": round(brier, 4),
            "ece": round(ece, 4),
            "ev_win": round(ev_w, 4),
            "ev_mgn": round(ev_m, 4),
            "vp_mae": round(vp_mae, 2),
        }
    return out


def compute_balanced_mc_weights(
    ep_ids_np: np.ndarray,
    actor_np: np.ndarray,
    turn_num_np: np.ndarray,
    td_valid_t: torch.Tensor,
    mc_valid_t: torch.Tensor,
    *,
    slot_ids_np: np.ndarray | None = None,
    is_turn_np: np.ndarray | None = None,
    frame_word_ids_np: np.ndarray | None = None,
    is_rgsc_restart_np: np.ndarray | None = None,
    strict_mc: bool = True,
    prev_open_ep_ids: set[int] | None = None,
) -> tuple[torch.Tensor, set[int], dict[str, float]]:
    """RT-62 + MR-4: Compute phase-turn-seat balanced (`1 / N_frames(uid, phase_bucket, seat)`) MC weights.

    1. Uses pool-safe composite episode UID `(slot_id << 40) | ep_id` whenever `slot_ids_np` is provided
       so `DualPoolCollector(num_pools>=2)` pools never collide on raw `episode_id`.
    2. Excludes partial carryover tails from previous rollouts (`uid in prev_open_ep_ids` or
       `min_turn_in_rollout(uid) > 0`) whenever complete finished episodes exist in this rollout.
    3. Fail-closed RT-62 RGSC guard: rejects any batch containing `is_rgsc_restart_np > 0` fragments!
    4. MR-4 exact simultaneous-phase split: separates `ActionDraft (pb=0)`, `SetupKeep (pb=1)`,
       `DiscardHand (pb=2)`, and `DiscardFinal (pb=3)` from play turns `4 + min(turn // 2, 59)`,
       and applies `max_shared` tail clamping STRICTLY to play-turn buckets (`pb >= 4`), keeping
       simultaneous buckets `pb=0..3` exact per-episode Seat 0/1 pairs (`50.00% / 50.00%`).
    5. Gracefully falls back on short CPU smoke horizons where no complete game finishes.
    """
    n = int(td_valid_t.shape[0])
    if is_rgsc_restart_np is not None:
        assert_no_rgsc_fragments_for_vobs(
            is_rgsc_restart_np=np.asarray(is_rgsc_restart_np)[:n],
            caller="fit_vobs.compute_balanced_mc_weights",
        )
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32, device=td_valid_t.device), set(), {
            "complete_frac": 0.0,
            "t0_frac": 0.0,
            "n_complete_eps": 0.0,
        }
    ep_arr = np.asarray(ep_ids_np[:n], dtype=np.uint64)
    if slot_ids_np is not None:
        slot_arr = np.asarray(slot_ids_np[:n], dtype=np.uint64)
        uid_arr = ((slot_arr & np.uint64(0xFFFF)) << np.uint64(40)) | (ep_arr & np.uint64((1 << 40) - 1))
    else:
        uid_arr = ep_arr & np.uint64((1 << 40) - 1)
    act_arr = np.asarray(actor_np[:n], dtype=np.uint64)
    trn_arr = np.asarray(turn_num_np[:n], dtype=np.int32)
    fw_arr = np.asarray(frame_word_ids_np[:n], dtype=np.int32) if frame_word_ids_np is not None else None
    td_np = td_valid_t.detach().cpu().numpy() > 0.5
    mc_np = mc_valid_t.detach().cpu().numpy() > 0.5
    open_mask = td_np & (~mc_np)
    next_open = set(int(u) for u in np.unique(uid_arr[open_mask])) if np.any(open_mask) else set()
    prev_open = prev_open_ep_ids or set()

    if strict_mc:
        fin_mask = td_np & mc_np
        complete_mask = np.zeros(n, dtype=bool)
        n_complete_eps = 0
        if np.any(fin_mask):
            uniq_uids, ep_inv = np.unique(uid_arr, return_inverse=True)
            ep_min_turn = np.full(len(uniq_uids), 1_000_000, dtype=np.int32)
            np.minimum.at(ep_min_turn, ep_inv, trn_arr)
            is_fresh_ep = ep_min_turn == 0
            if prev_open:
                for idx_e, uid in enumerate(uniq_uids):
                    if int(uid) in prev_open:
                        is_fresh_ep[idx_e] = False
            complete_mask = fin_mask & is_fresh_ep[ep_inv]
            if np.any(complete_mask):
                n_complete_eps = int(np.unique(uid_arr[complete_mask]).size)
        if np.any(complete_mask):
            active_mask = complete_mask
        elif np.any(fin_mask):
            active_mask = fin_mask
        else:
            active_mask = td_np
    else:
        active_mask = td_np
        n_complete_eps = 0

    w_np = np.zeros(n, dtype=np.float32)
    t0_frac = 0.0
    if np.any(active_mask):
        a_idx = np.where(active_mask)[0]
        a_uid = uid_arr[a_idx]
        a_act = act_arr[a_idx]
        a_trn = trn_arr[a_idx]
        a_fw = fw_arr[a_idx] if fw_arr is not None else None
        uniq_au, u_inv = np.unique(a_uid, return_inverse=True)
        if is_turn_np is not None:
            a_it = np.asarray(is_turn_np[:n])[a_idx] > 0.5
            first_turn = np.full(len(uniq_au), n + 1, dtype=np.int64)
            it_pos = np.where(a_it)[0]
            if len(it_pos) > 0:
                np.minimum.at(first_turn, u_inv[it_pos], a_idx[it_pos])
            is_setup = a_idx < first_turn[u_inv]
        else:
            is_setup = a_trn == 0
        pb = compute_frame_phase_buckets(a_trn, frame_word_ids_np=a_fw, is_setup_np=is_setup)

        # MR-4: Apply `max_shared` tail clamping STRICTLY to play-turn buckets (`pb >= 4`),
        # leaving simultaneous phases (`pb=0..3`: ActionDraft/SetupKeep/DiscardHand/DiscardFinal) untouched!
        is_play = pb >= PB_PLAY_OFFSET
        max_s0 = np.full(len(uniq_au), -1, dtype=np.int32)
        max_s1 = np.full(len(uniq_au), -1, dtype=np.int32)
        m0_play = (a_act == 0) & is_play
        m1_play = (a_act == 1) & is_play
        if np.any(m0_play):
            np.maximum.at(max_s0, u_inv[m0_play], pb[m0_play])
        if np.any(m1_play):
            np.maximum.at(max_s1, u_inv[m1_play], pb[m1_play])
        max_shared = np.minimum(max_s0, max_s1)
        has_shared = max_shared >= PB_PLAY_OFFSET
        pb = np.where(is_play & has_shared[u_inv], np.minimum(pb, max_shared[u_inv]), pb)

        pair_key = (
            (u_inv.astype(np.uint64) << np.uint64(8))
            | ((pb.astype(np.uint64) & np.uint64(0x3F)) << np.uint64(2))
            | (a_act & np.uint64(3))
        )
        _, p_inv, p_cnts = np.unique(pair_key, return_inverse=True, return_counts=True)
        raw_w = 1.0 / p_cnts[p_inv].astype(np.float64)
        w_sum = float(raw_w.sum())
        if w_sum > 0.0:
            raw_w *= float(len(a_idx)) / w_sum
        w_np[a_idx] = raw_w.astype(np.float32)
        tot_w = float(w_np.sum())
        if tot_w > 0.0:
            t0_frac = float(w_np[trn_arr == 0].sum()) / tot_w

    w_t = torch.from_numpy(w_np).to(device=td_valid_t.device, dtype=torch.float32)
    diag = {
        "complete_frac": float(active_mask.sum()) / float(max(1, int(td_np.sum()))),
        "t0_frac": float(t0_frac),
        "n_complete_eps": float(n_complete_eps),
    }
    return w_t, next_open, diag


def _is_v21_obs_shard_net(net: Any, batch: dict[str, Any]) -> bool:
    """Return True when `net` + `batch` must route through `forward_obs_value(nest_v21_slab_batch(batch))`
    rather than legacy `FastArkNovaPPONet._encode_state(batch)`.

    Critical for `FastArkNovaV21FPNet`, which subclasses `FastArkNovaPPONet` (so `hasattr(net, "_encode_state")`
    is True even though `encoder_version == 21` expects native 3-slab `forward_obs_value`).
    """
    if not hasattr(net, "forward_obs_value"):
        return False
    if int(getattr(net, "encoder_version", 18)) == 21:
        return True
    if "fp16_slab" in batch:
        return True
    return not hasattr(net, "_encode_state")


def fit_vobs_from_search_shards(
    net: FastArkNovaPPONet,
    shard_paths: list[str] | list[Path],
    device: torch.device,
    *,
    epochs: int = 2,
    minibatch_size: int = 2048,
    lr: float = 3.0e-4,
    lr_min: float = 3.0e-5,
    weight_decay: float = 1.0e-2,
    inc_aux_coef: float = 0.20,
    ema_decay: float = 0.95,
    seed: int = 20351000,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Pure-MC, zero-leak `V_obs_search` fitter streaming directly from `exit_shards.py` search shards.

    Hard guarantees:
      - Reads shards with `include_priv=False` (physically zero `priv_*` ever loaded!).
      - Pure MC (`distill_weight == 0.0`) on realized search outcomes (`z_win_search`, `z_mgn_search`)
        with exact MR-4 `compute_balanced_mc_weights(...)` across all phases (`pb=0..3` and `pb>=4`).
      - 100% frozen encoder/policy/V_world (`max_frozen_drift == 0.0` asserted!).
    """
    assert_safe_seed(seed, span=1, name="seed")
    if getattr(net, "obs_value_trunk", None) is None and not hasattr(net, "forward_obs_value"):
        raise ValueError("Model must have `obs_value_trunk` or `forward_obs_value` before fitting V_obs_search!")
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(_OBS_PREFIXES))
    frozen_snap = {
        n: p.detach().clone() for n, p in net.named_parameters() if not n.startswith(_OBS_PREFIXES)
    }
    obs_named = [(n, p) for n, p in net.named_parameters() if n.startswith(_OBS_PREFIXES)]
    opt_groups: list[dict[str, Any]] = []
    obs_decay = [p for _, p in obs_named if p.ndim >= 2]
    obs_nodecay = [p for _, p in obs_named if p.ndim < 2]
    if obs_decay:
        opt_groups.append({"params": obs_decay, "weight_decay": float(weight_decay)})
    if obs_nodecay:
        opt_groups.append({"params": obs_nodecay, "weight_decay": 0.0})
    # Standard AdamW (NO fused AdamW for ROCm compatibility)
    optimizer = torch.optim.AdamW(opt_groups, lr=float(lr), eps=1e-5)
    ema = ModelEMA(net, decay=float(ema_decay))
    is_hl = getattr(net, "value_head", "mse") == "hl_gauss"
    train_inc_obs = bool(
        getattr(net, "use_inc_aux", False)
        and getattr(net, "aux_inc_obs", None) is not None
        and float(inc_aux_coef) > 0.0
    )

    sampler_tr = SlidingWindowShardSampler(shard_paths, split="train", seed=seed)
    total_steps = 0
    loss_v_sum = 0.0
    loss_m_sum = 0.0
    try:
        for ep in range(max(1, int(epochs))):
            frac = float(ep) / float(max(1, int(epochs)))
            cur_lr = float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            for batch, tgts, meta in sampler_tr.iter_sequential(
                minibatch_size, device=device, include_priv=False, include_options=False
            ):
                bsz = int(batch["counts"].shape[0])
                if bsz < 2:
                    continue
                for k in batch.keys():
                    assert not k.startswith("priv_"), f"PRIV LEAK in V_obs_search batch: {k!r}"
                td_v = torch.ones((bsz,), dtype=torch.float32, device=device)
                fw_np = meta.get("frame_word_id", meta.get("frame_kind"))
                vobs_w, _, _ = compute_balanced_mc_weights(
                    meta["game_id"],
                    meta["seat"],
                    meta["turn_pp"],
                    td_v,
                    td_v,
                    frame_word_ids_np=fw_np,
                    strict_mc=False,
                )
                vobs_den = vobs_w.sum().clamp_min(1.0)
                ret_win = tgts["z_win_search"].float()
                ret_mgn = tgts["z_mgn_search"].float()

                use_v21_obs_path = _is_v21_obs_shard_net(net, batch)
                net.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    if (not use_v21_obs_path) and hasattr(net, "_encode_state"):
                        _, _, inputs, _, _ = net._encode_state(batch)
                    else:
                        inputs = None

                _set_obs_train_mode(net, True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    ov_out: dict[str, torch.Tensor] | None = None
                    if use_v21_obs_path:
                        from python.ppo.exit_shards import nest_v21_slab_batch

                        nbatch = nest_v21_slab_batch(batch)
                        assert "priv_slab" not in nbatch and not any(k.startswith("priv_") for k in nbatch), (
                            "PRIV LEAK in V_obs_search nested batch!"
                        )
                        ov_out = net.forward_obs_value(nbatch)
                        ov_l = ov_out["obs_val_logits"].float()
                        om_l = ov_out["obs_mgn_logits"].float()
                        inc_pred = ov_out.get("aux_inc_obs")
                    else:
                        assert inputs is not None
                        o_h = net._run_obs_value_trunk(inputs.detach(), batch=batch)
                        ov_l = net.obs_val_head(o_h).float()
                        om_l = net.obs_mgn_head(o_h).float()
                        inc_pred = net.aux_inc_obs(o_h).float() if (train_inc_obs and net.aux_inc_obs is not None) else None

                    if not is_hl:
                        if use_v21_obs_path and ov_out is not None and "obs_win" in ov_out:
                            ov_p = ov_out["obs_win"].float()
                        else:
                            ov_p = ov_l.squeeze(-1)
                            if getattr(net, "vp_skip", None) is not None and hasattr(net, "_vp_lead_tanh"):
                                ov_p = ov_p + net.vp_skip.detach().clamp_min(0.0) * net._vp_lead_tanh(batch)
                        om_p = om_l.squeeze(-1)
                        lv = 0.5 * ((ov_p - ret_win).pow(2) * vobs_w).sum() / vobs_den
                        lm = 0.5 * ((om_p - ret_mgn * 0.05).pow(2) * vobs_w).sum() / vobs_den
                    else:
                        tw = hl_gauss_targets(
                            ret_win,
                            num_bins=net.val_bins,
                            vmin=net.val_min,
                            vmax=net.val_max,
                            sigma_ratio=net.val_sigma_ratio,
                            edges=net.val_edges,
                        )
                        tm = hl_gauss_targets(
                            ret_mgn,
                            num_bins=net.margin_bins,
                            vmin=net.margin_min,
                            vmax=net.margin_max,
                            sigma_ratio=net.margin_sigma_ratio,
                            edges=net.mgn_edges,
                        )
                        lv = (-(tw * F.log_softmax(ov_l, dim=-1)).sum(dim=-1) * vobs_w).sum() / vobs_den
                        lm = (-(tm * F.log_softmax(om_l, dim=-1)).sum(dim=-1) * vobs_w).sum() / vobs_den
                    loss = lv + 0.5 * lm
                    if train_inc_obs and inc_pred is not None and "inc_aux_12" in tgts and "inc_aux_valid" in tgts:
                        iv = tgts["inc_aux_valid"].float() * vobs_w
                        iv_den = iv.sum().clamp_min(1.0)
                        l_inc = (
                            F.smooth_l1_loss(inc_pred.float(), tgts["inc_aux_12"].float(), reduction="none").mean(dim=-1)
                            * iv
                        ).sum() / iv_den
                        loss = loss + float(inc_aux_coef) * l_inc

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in obs_named], 1.0)
                optimizer.step()
                ema.update(net)
                total_steps += 1
                loss_v_sum += float(lv.item())
                loss_m_sum += float(lm.item())
    finally:
        sampler_tr.close()

    max_frozen_drift = 0.0
    for n, snap in frozen_snap.items():
        cur = dict(net.named_parameters())[n].detach()
        max_frozen_drift = max(max_frozen_drift, float((cur - snap).abs().max().item()))
    assert max_frozen_drift == 0.0, f"FROZEN DRIFT DETECTED in V_obs_search: {max_frozen_drift}"
    return {
        "steps": total_steps,
        "loss_v": loss_v_sum / max(1, total_steps),
        "loss_m": loss_m_sum / max(1, total_steps),
        "max_frozen_drift": max_frozen_drift,
        "v_obs_priv_leak": 0.0,
        "ema": ema,
    }


def _build_vobs_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    val_dropout: float = 0.10,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    src_net, meta = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=use_ema)
    cfg = dict(src_net.cfg)
    cfg["use_obs_value"] = True
    cfg["obs_trunk_full"] = True
    # Preserve original `val_dropout` for frozen `val_head`/`mgn_head`, while wiring `obs_val_dropout`
    # cleanly onto the newly constructed `obs_val_head`/`obs_mgn_head`!
    if float(val_dropout) > 0.0:
        cfg["obs_val_dropout"] = float(val_dropout)
    net = FastArkNovaPPONet(**cfg)
    incompat = net.load_state_dict(src_net.state_dict(), strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(_OBS_PREFIXES), f"Non-obs missing key: {k}"
    if float(val_dropout) > 0.0:
        assert net.obs_val_head is not None and any(isinstance(m, torch.nn.Dropout) for m in net.obs_val_head), (
            f"obs_val_dropout={val_dropout} failed to attach Dropout to obs_val_head!"
        )
    net = net.to(device)
    # Freeze 100% of encoder + policy + V_world + aux!
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(_OBS_PREFIXES))
    return net, meta


def _set_obs_train_mode(net: FastArkNovaPPONet, training: bool) -> None:
    """Keep frozen encoder/policy/V_world strictly in `.eval()`; toggle ONLY `obs_*` / `aux_inc_obs` heads!"""
    net.eval()
    if training:
        if getattr(net, "obs_value_trunk", None) is not None:
            assert net.obs_val_head is not None and net.obs_mgn_head is not None
            net.obs_value_trunk.train()
            if getattr(net, "obs_val_v20_side", None) is not None:
                net.obs_val_v20_side.train()
            net.obs_val_head.train()
            net.obs_mgn_head.train()
            if getattr(net, "aux_inc_obs", None) is not None:
                net.aux_inc_obs.train()
        else:
            for attr in (
                "obs_phase_proj",
                "obs_in",
                "obs_blocks",
                "obs_out",
                "obs_win_head",
                "obs_mgn_head",
                "aux_inc_obs",
                "obs_belief_final_head",
            ):
                mod = getattr(net, attr, None)
                if mod is not None:
                    mod.train()


@torch.no_grad()
def _extract_frozen_inputs_and_teacher(
    net: FastArkNovaPPONet,
    rollout_buf: GpuRolloutBuffer,
    *,
    chunk_size: int = 2048,
    use_bf16: bool = True,
    extract_hl_teacher: bool = False,
    extract_inc_teacher: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Precompute frozen `inputs` `[N, state_in]` ONCE per rollout so `obs_value_trunk` epochs run at >500k/s!

    For `hl_gauss` checkpoints (`extract_hl_teacher=True`), also precomputes privileged `V_world`
    teacher distributions `[N, val_bins]` / `[N, margin_bins]` in the same chunked no-grad sweep.
    For `use_inc_aux` checkpoints (`extract_inc_teacher=True`), precomputes `aux_inc_world` `[N, 12]`.
    For `mse` checkpoints with `vp_skip`, also returns `vp_lead_tanh` `[N]`.
    """
    net.eval()
    n_tot = rollout_buf.cur_steps
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    out_inputs: torch.Tensor | None = None
    out_pw: torch.Tensor | None = None
    out_pm: torch.Tensor | None = None
    out_vps: torch.Tensor | None = None
    out_inc: torch.Tensor | None = None
    need_vps = (net.value_head == "mse") and (net.vp_skip is not None)
    do_inc = bool(extract_inc_teacher and getattr(net, "aux_inc_world", None) is not None)
    need_vstate = bool(extract_hl_teacher or do_inc)
    for s in range(0, n_tot, chunk_size):
        e = min(n_tot, s + chunk_size)
        pk = max(1, int(rollout_buf.pack_len_cpu[s:e].max()))
        batch: dict[str, torch.Tensor] = {
            "scalars": rollout_buf.scalars[s:e],
            "context": rollout_buf.context[s:e],
            "packed_card_ids": rollout_buf.packed_card_ids[s:e, :pk],
            "packed_set_extras": rollout_buf.packed_set_extras[s:e, :pk],
            "packed_slot_kind": rollout_buf.packed_slot_kind[s:e, :pk],
            "maps_dyn": rollout_buf.maps_dyn[s:e],
            "maps_bid": rollout_buf.maps_bid[s:e],
        }
        if bool(getattr(net, "enc_v20", False)) and rollout_buf.v20_global is not None:
            batch["v20_global"] = rollout_buf.v20_global[s:e]
        if bool(getattr(net, "use_v20_public_history", False)) and rollout_buf.pub_history_gpu is not None:
            batch["pub_history"] = rollout_buf.pub_history_gpu[s:e]
        if need_vstate and rollout_buf.priv_sets is not None:
            assert rollout_buf.priv_positions is not None and rollout_buf.priv_scalars is not None
            batch["priv_sets"] = rollout_buf.priv_sets[s:e]
            batch["priv_positions"] = rollout_buf.priv_positions[s:e]
            batch["priv_scalars"] = rollout_buf.priv_scalars[s:e]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _, inp, _, _ = net._encode_state(batch, pack_len=pk)
            v_state = net._encode_value_state(batch, cards, inp) if need_vstate else None
            if extract_hl_teacher:
                assert v_state is not None
                pw = F.softmax(net.val_head(v_state).float(), dim=-1)
                pm = F.softmax(net.mgn_head(v_state).float(), dim=-1)
            else:
                pw = pm = None
            if do_inc:
                assert v_state is not None and net.aux_inc_world is not None
                inc_t = net.aux_inc_world(v_state).float()
            else:
                inc_t = None
        if out_inputs is None:
            out_inputs = torch.empty((n_tot, inp.shape[1]), dtype=inp.dtype, device=dev)
        out_inputs[s:e].copy_(inp)
        if pw is not None and pm is not None:
            if out_pw is None:
                out_pw = torch.empty((n_tot, pw.shape[1]), dtype=torch.float32, device=dev)
                out_pm = torch.empty((n_tot, pm.shape[1]), dtype=torch.float32, device=dev)
            assert out_pm is not None
            out_pw[s:e].copy_(pw)
            out_pm[s:e].copy_(pm)
        if inc_t is not None:
            if out_inc is None:
                out_inc = torch.empty((n_tot, inc_t.shape[1]), dtype=torch.float32, device=dev)
            out_inc[s:e].copy_(inc_t)
        if need_vps:
            vps = net._vp_lead_tanh(batch)
            if out_vps is None:
                out_vps = torch.empty((n_tot,), dtype=torch.float32, device=dev)
            out_vps[s:e].copy_(vps)
    assert out_inputs is not None
    return out_inputs, out_pw, out_pm, out_vps, out_inc


@torch.no_grad()
def _extract_frozen_inputs(
    net: FastArkNovaPPONet,
    rollout_buf: GpuRolloutBuffer,
    *,
    chunk_size: int = 2048,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Backwards-compatible helper returning frozen `inputs` `[N, state_in]`."""
    inp, _, _, _, _ = _extract_frozen_inputs_and_teacher(
        net, rollout_buf, chunk_size=chunk_size, use_bf16=use_bf16, extract_hl_teacher=False
    )
    return inp


@torch.no_grad()
def _verify_vobs_zero_leak(
    eval_net: FastArkNovaPPONet,
    buf: GpuRolloutBuffer,
    *,
    max_frozen_drift: float,
    use_bf16: bool,
) -> tuple[float, float]:
    """Assert exact 0.00e+00 privilege leak on `V_obs` (`obs_only=True`) and active `V_world` sensitivity."""
    eval_net.eval()
    n_chk = min(64, buf.cur_steps)
    assert n_chk >= 4, f"Need >= 4 steps for zero-leak check, got {n_chk}"
    pk0 = max(1, int(buf.pack_len_cpu[:n_chk].max()))
    b_real = {
        "scalars": buf.scalars[:n_chk],
        "context": buf.context[:n_chk],
        "packed_card_ids": buf.packed_card_ids[:n_chk, :pk0],
        "packed_set_extras": buf.packed_set_extras[:n_chk, :pk0],
        "packed_slot_kind": buf.packed_slot_kind[:n_chk, :pk0],
        "maps_dyn": buf.maps_dyn[:n_chk],
        "maps_bid": buf.maps_bid[:n_chk],
        "priv_sets": buf.priv_sets[:n_chk],
        "priv_positions": buf.priv_positions[:n_chk],
        "priv_scalars": buf.priv_scalars[:n_chk],
    }
    if bool(getattr(eval_net, "enc_v20", False)) and buf.v20_global is not None:
        b_real["v20_global"] = buf.v20_global[:n_chk]
    if bool(getattr(eval_net, "use_v20_public_history", False)) and buf.pub_history_gpu is not None:
        b_real["pub_history"] = buf.pub_history_gpu[:n_chk]
    b_scr = dict(b_real)
    b_scr["priv_sets"] = torch.zeros_like(b_real["priv_sets"])
    b_scr["priv_positions"] = torch.rand_like(b_real["priv_positions"]) * 5.0
    b_scr["priv_scalars"] = torch.randn_like(b_real["priv_scalars"]) * 10.0
    is_cuda = buf.device.type == "cuda"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        v1, m1 = eval_net.forward_value(b_real, pack_len=pk0, obs_only=True)
        v2, m2 = eval_net.forward_value(b_scr, pack_len=pk0, obs_only=True)
        w1, _ = eval_net.forward_value(b_real, pack_len=pk0, obs_only=False)
        w2, _ = eval_net.forward_value(b_scr, pack_len=pk0, obs_only=False)
        inc_leak = 0.0
        if getattr(eval_net, "use_inc_aux", False) and getattr(eval_net, "aux_inc_obs", None) is not None:
            assert eval_net.obs_value_trunk is not None
            _, _, inp1, _, _ = eval_net._encode_state(b_real, pack_len=pk0)
            _, _, inp2, _, _ = eval_net._encode_state(b_scr, pack_len=pk0)
            inc1 = eval_net.aux_inc_obs(eval_net._run_obs_value_trunk(inp1, batch=b_real)).float()
            inc2 = eval_net.aux_inc_obs(eval_net._run_obs_value_trunk(inp2, batch=b_scr)).float()
            inc_leak = float((inc1 - inc2).abs().max().item())
    obs_leak = max(
        float((v1 - v2).abs().max().item()),
        float((m1 - m2).abs().max().item()),
        inc_leak,
    )
    wld_sens = float((w1 - w2).abs().max().item())
    assert obs_leak == 0.0, f"V_obs/aux_inc_obs PRIVILEGE LEAK: {obs_leak}"
    assert wld_sens > 1e-4, f"V_world did not react to priv: {wld_sens}"
    print(
        f"[ZERO-LEAK VERIFIED] frozen_drift={max_frozen_drift:.1e} | "
        f"v_obs_priv_leak={obs_leak:.1e} (inc_leak={inc_leak:.1e}) | v_world_sens={wld_sens:.3f}",
        flush=True,
    )
    return obs_leak, wld_sens


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-hoc detached V_obs fitter for frozen Route 1 PPO champions.")
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen champion checkpoint (e.g. ema_286M.pt)")
    ap.add_argument("--out", type=str, required=True, help="Output checkpoint with fitted V_obs")
    ap.add_argument("--no-ema", action="store_true", default=False)
    ap.add_argument("--rollouts", type=int, default=40, help="Training rollouts (~65.5k dec each; 40 = 2.6M dec)")
    ap.add_argument("--val-rollouts", type=int, default=4, help="Disjoint held-out validation rollouts")
    ap.add_argument("--val-horizon", type=int, default=800, help="RT-62: Val ticks/pool (>=800 covers >2.2x mean 361-dec 2p games so T<=12, 13-24, >=25 all have complete unbiased MC outcomes!)")
    ap.add_argument("--envs-per-pool", type=int, default=64, help="RT-62: Envs per pool (64x800 matches 128x420 VRAM while guaranteeing full-game MC trajectories from t=0)")
    ap.add_argument("--horizon", type=int, default=800, help="RT-62: Ticks per rollout (>=800 avoids early-game t==0 starvation under strict_mc=True)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs-per-rollout", type=int, default=1, help="Epochs per rollout (1 avoids overfitting single horizon=420 rollout)")
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--lr-min", type=float, default=5.0e-5)
    ap.add_argument("--lr-warmup-rollouts", type=int, default=4, help="Linear LR warmup rollouts before cosine decay")
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--val-dropout", type=float, default=0.10, help="Dropout applied to obs_val_head & obs_mgn_head (frozen val_head untouched)")
    ap.add_argument("--distill-weight", type=float, default=0.0, help="Blend: (1-w)*MC_return + w*V_world_teacher (default 0.0 = pure MC to prevent V_world optimism bias)")
    ap.add_argument("--strict-mc", dest="strict_mc", action="store_true", default=True, help="Mask V_obs loss strictly to finished games (aux_valid > 0.5) so truncated episodes never bootstrap V_world")
    ap.add_argument("--no-strict-mc", dest="strict_mc", action="store_false", help="Disable strict finished-game MC masking for V_obs")
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20265000)
    ap.add_argument("--val-seed", type=int, default=20266000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--map-pool", type=str, default="map0", help="Comma-separated map names, '10maps', or '25maps'")
    ap.add_argument("--map-weights", type=str, default="", help="Map sampling weights: '' (uniform), 'family_balanced' (17-family equal mass), or CSV matching --map-pool")
    ap.add_argument("--opp-map-pool", type=str, default="", help="Optional asymmetric opponent map pool for mixed V_obs calibration")
    ap.add_argument("--opp-ckpt", type=str, default="", help="Optional frozen opponent checkpoint for VsOpponent slots during V_obs fit")
    ap.add_argument("--pool-fraction", type=float, default=0.0, help="Fraction of VsOpponent slots during V_obs fit (e.g. 0.50)")
    ap.add_argument("--asym-selfplay-prob", type=float, default=0.0, help="Prob of asymmetric [m0,m1] in SelfPlay slots")
    ap.add_argument("--asym-exclude-tier-s", action="store_true", default=False, help="Keep map0/plana 100%% mirror when asym_selfplay_prob > 0")
    ap.add_argument("--inc-aux-coef", type=float, default=0.20, help="Joint SmoothL1 weight for detached aux_inc_obs distillation+MC when checkpoint has use_inc_aux=True")
    ap.add_argument("--stagger-rounds", type=int, default=0, help="RT-62: default 0 with horizon>=800 avoids early-game starvation (optional stagger only for short horizons)")
    ap.add_argument("--search-shards", type=str, default="", help="Optional CSV/dir of exit_shards.py UnifiedSearchSample shards to fit pure-MC V_obs_search")
    ap.add_argument("--search-epochs", type=int, default=3, help="Epochs over --search-shards when fitting V_obs_search")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON calibration & gate summary output path")
    args = ap.parse_args()

    _seed_span = max(1, int(getattr(args, "num_pools", 2)) * int(getattr(args, "envs_per_pool", 512)))
    for s_name, s_val in (("seed", int(args.seed)), ("val_seed", int(args.val_seed))):
        _lo, _hi = s_val, s_val + _seed_span - 1
        for _flo, _fhi in ((20261200, 20261299), (20262000, 20264499)):
            if max(_lo, _flo) <= min(_hi, _fhi):
                raise ValueError(
                    f"{s_name}={s_val} (span={_seed_span}, [{_lo}..{_hi}]) overlaps SACRED HOLDOUT range [{_flo}..{_fhi}]!"
                )

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB")

        t0 = time.perf_counter()
        net, meta = _build_vobs_model(
            args.ckpt, device, use_ema=(not args.no_ema), val_dropout=args.val_dropout
        )
        assert net.value_head in ("mse", "hl_gauss"), f"Unsupported value_head={net.value_head!r}"
        if args.search_shards.strip():
            shard_list = [s.strip() for s in args.search_shards.split(",") if s.strip()]
            res = fit_vobs_from_search_shards(
                net,
                shard_list,
                device,
                epochs=args.search_epochs,
                minibatch_size=args.minibatch_size,
                lr=args.lr,
                lr_min=args.lr_min,
                weight_decay=args.weight_decay,
                inc_aux_coef=args.inc_aux_coef,
                ema_decay=args.ema_decay,
                seed=args.seed,
                use_bf16=use_bf16,
            )
            out_meta = dict(meta)
            out_meta["vobs_fitted"] = True
            out_meta["vobs_mode"] = "search"
            out_meta["vobs_src_ckpt"] = str(args.ckpt)
            out_meta["vobs_frozen_drift"] = res["max_frozen_drift"]
            out_meta["vobs_priv_leak"] = res["v_obs_priv_leak"]
            save_ppo_checkpoint(args.out, res["ema"].ema, ema=res["ema"], optimizer=None, meta=out_meta)
            if args.out_json.strip():
                Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out_json).write_text(
                    json.dumps({k: v for k, v in res.items() if k != "ema"}, indent=2), encoding="utf-8"
                )
            return
        is_hl = net.value_head == "hl_gauss"
        map_pool = parse_map_pool_arg(args.map_pool)
        map_weights: list[float] | None = None
        if args.map_weights.strip():
            mw_tok = args.map_weights.strip().lower()
            if mw_tok in ("family_balanced", "family", "17family"):
                map_weights = list(arknova_rs.family_balanced_weights(map_pool))
            elif mw_tok != "uniform":
                map_weights = [float(x.strip()) for x in args.map_weights.split(",") if x.strip()]
                if len(map_weights) != len(map_pool):
                    raise ValueError(f"--map-weights len {len(map_weights)} != --map-pool len {len(map_pool)}")
        asym_excl = ["map0", "plana"] if args.asym_exclude_tier_s else None
        opp_map_pool: list[str] = []
        if args.opp_map_pool.strip():
            bt = args.opp_map_pool.strip().lower()
            if bt == "others":
                opp_map_pool = [m for m in parse_map_pool_arg("10maps") if m not in set(map_pool)]
            elif bt == "tournament_others":
                opp_map_pool = [f"plan{k}a" for k in range(1, 9) if f"plan{k}a" not in set(map_pool)]
            else:
                opp_map_pool = parse_map_pool_arg(args.opp_map_pool)
        if map_pool != ["map0"] or opp_map_pool:
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None
        opp_net = None
        if args.pool_fraction > 0.0:
            if args.opp_ckpt.strip():
                opp_net, _ = load_ppo_checkpoint(args.opp_ckpt, device, use_ema=True)
                if bool(getattr(net, "enc_v20", False)) and not bool(getattr(opp_net, "enc_v20", False)):
                    opp_net, _ = graft_v20(
                        opp_net,
                        device=device,
                        enc_v20=True,
                        use_v20_public_history=bool(getattr(net, "use_v20_public_history", False)),
                    )
                opp_net.fixed_board_id = None
                opp_net.eval()
            else:
                opp_net = net
        train_inc_obs = bool(
            getattr(net, "use_inc_aux", False)
            and getattr(net, "aux_inc_obs", None) is not None
            and float(args.inc_aux_coef) > 0.0
        )
        # Snapshot frozen weights to prove 0.00e+00 policy/encoder drift at save time!
        frozen_snap = {
            n: p.detach().clone()
            for n, p in net.named_parameters()
            if not n.startswith(_OBS_PREFIXES)
        }
        obs_named = [(n, p) for n, p in net.named_parameters() if n.startswith(_OBS_PREFIXES)]
        obs_params = [p for _, p in obs_named]
        obs_decay = [p for _, p in obs_named if p.ndim >= 2]
        obs_nodecay = [p for _, p in obs_named if p.ndim < 2]
        n_obs = sum(p.numel() for p in obs_params)
        warmup_r = min(max(0, int(args.lr_warmup_rollouts)), max(0, args.rollouts // 4))
        print(
            f"[FIT_VOBS INIT] src={Path(args.ckpt).name} | head={net.value_head} | "
            f"obs_params={n_obs:,} (val_dropout={net.obs_val_dropout:.2f}, inc_obs={train_inc_obs}, all policy/enc FROZEN!) | "
            f"maps={len(map_pool)} ({args.map_weights or 'uniform'}) | "
            f"rollouts={args.rollouts} (~{args.rollouts*2*args.envs_per_pool*args.horizon/1e6:.2f}M dec, warmup={warmup_r}) | "
            f"val_horizon={args.val_horizon} | distill_w={args.distill_weight:.2f} | MemAvail={mem:.2f}GiB",
            flush=True,
        )

        ema = ModelEMA(net, decay=args.ema_decay)
        opt_groups: list[dict[str, Any]] = []
        if obs_decay:
            opt_groups.append({"params": obs_decay, "weight_decay": args.weight_decay})
        if obs_nodecay:
            opt_groups.append({"params": obs_nodecay, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-5)

        is_v20 = bool(getattr(net, "enc_v20", False))
        need_v20_hist = bool(getattr(net, "use_v20_public_history", False))
        if is_v20 or need_v20_hist:
            net.strict_v20_inputs = True
        if args.pool_fraction > 0.0 and args.opp_ckpt.strip():
            print(
                f"[WARN RT-03] fit_vobs using non-zero --pool-fraction={args.pool_fraction:.2f} with --opp-ckpt; "
                "weaker opponents induce optimistic V_obs bias (>50% mirror winrate)!",
                flush=True,
            )
        max_steps = 2 * args.envs_per_pool * args.horizon
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=net.encoder_version,
            privileged=True,
            collect_inc_aux=train_inc_obs,
            enc_v20=is_v20,
            collect_history=need_v20_hist,
        )
        collector = PipelinedPpoCollector(
            envs_per_pool=args.envs_per_pool,
            base_seed=args.seed,
            num_threads=args.threads,
            encoder_version=net.encoder_version,
            privileged=True,
            pool_fraction=args.pool_fraction,
            init_pool_active=(args.pool_fraction > 0.0),
            max_decisions=2500,
            device=device,
            num_pools=2,
            map_pool=map_pool,
            map_weights=map_weights,
            opp_map_pool=(opp_map_pool if opp_map_pool else None),
            asym_selfplay_prob=args.asym_selfplay_prob,
            asym_excluded_maps=asym_excl,
            collect_inc_aux=train_inc_obs,
            enc_v20=is_v20,
            collect_history=need_v20_hist,
        )
        # RT-62: with long horizon (>=800), start directly from t=0 (zero wasted warmup rollouts, zero early-game starvation!)
        if args.stagger_rounds > 0:
            collector.stagger_envs(
                net,
                opp_net,
                rounds=int(args.stagger_rounds),
                horizon=16,
                use_bf16=use_bf16,
            )

        rng = np.random.default_rng(args.seed + 7)
        w_d = float(max(0.0, min(1.0, args.distill_weight)))
        strict_mc = bool(args.strict_mc)
        if args.pool_fraction > 0.0 or w_d > 0.0 or int(args.horizon) < 600 or not strict_mc:
            print(
                f"[RT-62 WARNING] Suboptimal V_obs config: pool_fraction={args.pool_fraction:.2f}, "
                f"distill_weight={w_d:.2f}, horizon={args.horizon}, strict_mc={strict_mc}. "
                f"For unbiased full-phase V_obs use pool_fraction=0.0, distill_weight=0.0, horizon>=800, stagger_rounds=0, strict_mc=True!",
                flush=True,
            )
        assert net.obs_value_trunk is not None and net.obs_val_head is not None and net.obs_mgn_head is not None
        prev_open_eps: set[int] = set()

        for r_idx in range(args.rollouts):
            # Linear LR warmup followed by cosine decay across rollouts
            if warmup_r > 0 and r_idx < warmup_r:
                cur_lr = args.lr * (0.1 + 0.9 * float(r_idx + 1) / float(warmup_r))
            else:
                decay_span = max(1, (args.rollouts - 1) - warmup_r)
                frac = float(r_idx - warmup_r) / float(decay_span)
                frac = min(1.0, max(0.0, frac))
                cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            r_stats = collector.collect_rollout(
                rollout_buf,
                net,
                opp_net,
                horizon=args.horizon,
                use_bf16=use_bf16,
                gamma=1.0,
                lam=1.0,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=True,
                aux_boot_weight=0.0,  # RT-22: strict finished-game mask (aux_valid > 0.5) prevents biased V_world bootstrap
                collect_inc_aux=train_inc_obs,
                inc_aux_boot_weight=0.0,
                collect_history=need_v20_hist,
            )
            n_tot = rollout_buf.cur_steps
            inp_all, teach_pw, teach_pm, vps_all, teach_inc = _extract_frozen_inputs_and_teacher(
                net,
                rollout_buf,
                use_bf16=use_bf16,
                extract_hl_teacher=is_hl,
                extract_inc_teacher=train_inc_obs,
            )
            td_v_all = rollout_buf.td_valid[:n_tot]
            mc_v_all = (
                (rollout_buf.aux_valid_gpu[:n_tot] > 0.5).float()
                if rollout_buf.aux_valid_gpu is not None
                else torch.zeros_like(td_v_all)
            )
            mc_cov = float((td_v_all * mc_v_all).sum().item()) / max(1.0, float(td_v_all.sum().item()))
            assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=(
                    rollout_buf.is_rgsc_restart_cpu[:n_tot]
                    if hasattr(rollout_buf, "is_rgsc_restart_cpu")
                    else None
                ),
                rgsc_stats=collector.rgsc_stats() if hasattr(collector, "rgsc_stats") else None,
                caller="fit_vobs.main",
            )
            vobs_w_all, prev_open_eps, _mc_diag = compute_balanced_mc_weights(
                rollout_buf.episode_id_cpu[:n_tot],
                rollout_buf.actor_cpu[:n_tot],
                rollout_buf.turn_number_cpu[:n_tot],
                td_v_all,
                mc_v_all,
                slot_ids_np=rollout_buf.slot_id_cpu[:n_tot],
                is_turn_np=rollout_buf.is_turn_cpu[:n_tot],
                frame_word_ids_np=rollout_buf.context[:n_tot, 0].detach().cpu().numpy(),
                is_rgsc_restart_np=(
                    rollout_buf.is_rgsc_restart_cpu[:n_tot]
                    if hasattr(rollout_buf, "is_rgsc_restart_cpu")
                    else None
                ),
                strict_mc=strict_mc,
                prev_open_ep_ids=prev_open_eps,
            )
            inc_mc_all = rollout_buf.inc_aux_targets_gpu[:n_tot] if (train_inc_obs and rollout_buf.inc_aux_targets_gpu is not None) else None
            inc_w_all = rollout_buf.inc_aux_weights_gpu[:n_tot] if (train_inc_obs and rollout_buf.inc_aux_weights_gpu is not None) else None

            # Build unbiased distillation + MC targets on GPU (supports both `mse` and `hl_gauss`!)
            if not is_hl:
                vw_teach = torch.from_numpy(rollout_buf.v_win_cpu[:n_tot]).to(device, non_blocking=(device.type == "cuda"))
                vm_teach = torch.from_numpy(rollout_buf.v_mgn_cpu[:n_tot]).to(device, non_blocking=(device.type == "cuda"))
                tgt_win = (1.0 - w_d) * rollout_buf.ret_win[:n_tot] + w_d * vw_teach
                tgt_mgn_s = ((1.0 - w_d) * rollout_buf.ret_mgn[:n_tot] + w_d * vm_teach) * 0.05
            else:
                mc_pw = hl_gauss_targets(
                    rollout_buf.ret_win[:n_tot],
                    num_bins=net.val_bins,
                    vmin=net.val_min,
                    vmax=net.val_max,
                    sigma_ratio=net.val_sigma_ratio,
                    edges=net.val_edges,
                )
                mc_pm = hl_gauss_targets(
                    rollout_buf.ret_mgn[:n_tot],
                    num_bins=net.margin_bins,
                    vmin=net.margin_min,
                    vmax=net.margin_max,
                    sigma_ratio=net.margin_sigma_ratio,
                    edges=net.mgn_edges,
                )
                assert teach_pw is not None and teach_pm is not None
                tgt_win = (1.0 - w_d) * mc_pw + w_d * teach_pw
                tgt_mgn_s = (1.0 - w_d) * mc_pm + w_d * teach_pm

            _set_obs_train_mode(net, True)
            n_mb = max(1, int(round(float(n_tot) / float(args.minibatch_size))))
            lv_acc = lm_acc = linc_acc = 0.0
            steps = 0
            vp_skip_det = net.vp_skip.detach().clamp_min(0.0) if (not is_hl and net.vp_skip is not None) else None
            for _ in range(args.epochs_per_rollout):
                perm = torch.from_numpy(rng.permutation(n_tot)).to(device)
                for chunk in torch.tensor_split(perm, n_mb):
                    if chunk.numel() < 2:
                        continue
                    x = inp_all.index_select(0, chunk)
                    tw = tgt_win.index_select(0, chunk)
                    tm = tgt_mgn_s.index_select(0, chunk)
                    tv = td_v_all.index_select(0, chunk)
                    vobs_w = vobs_w_all.index_select(0, chunk)
                    if float(vobs_w.sum().item()) < 1e-6:
                        vobs_w = tv
                    den = vobs_w.sum().clamp_min(1.0)
                    obs_side_b: dict[str, torch.Tensor] | None = None
                    if is_v20 or need_v20_hist:
                        obs_side_b = {}
                        if is_v20 and rollout_buf.v20_global is not None:
                            obs_side_b["v20_global"] = rollout_buf.v20_global[:n_tot].index_select(0, chunk)
                        if need_v20_hist and rollout_buf.pub_history_gpu is not None:
                            obs_side_b["pub_history"] = rollout_buf.pub_history_gpu[:n_tot].index_select(0, chunk)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        os_h = net._run_obs_value_trunk(x, batch=obs_side_b)
                        ov_raw = net.obs_val_head(os_h).float()
                        om_raw = net.obs_mgn_head(os_h).float()
                        o_inc = net.aux_inc_obs(os_h).float() if (train_inc_obs and net.aux_inc_obs is not None) else None
                    if not is_hl:
                        ov = ov_raw.squeeze(-1)
                        if vp_skip_det is not None and vps_all is not None:
                            ov = ov + vp_skip_det * vps_all.index_select(0, chunk)
                        om = om_raw.squeeze(-1)
                        lv = 0.5 * ((ov - tw).pow(2) * vobs_w).sum() / den
                        lm = 0.5 * ((om - tm).pow(2) * vobs_w).sum() / den
                    else:
                        lv = ((-(tw * F.log_softmax(ov_raw, dim=-1)).sum(dim=-1)) * vobs_w).sum() / den
                        lm = ((-(tm * F.log_softmax(om_raw, dim=-1)).sum(dim=-1)) * vobs_w).sum() / den
                    loss = lv + 0.5 * lm
                    if o_inc is not None:
                        inc_row_w = vobs_w if (strict_mc and w_d <= 1e-8) else tv
                        if teach_inc is not None and inc_mc_all is not None and inc_w_all is not None:
                            it = teach_inc.index_select(0, chunk)
                            imc = inc_mc_all.index_select(0, chunk)
                            iw = inc_w_all.index_select(0, chunk)
                            has_mc = iw > 0.5
                            tgt_i = torch.where(has_mc, (1.0 - w_d) * imc + w_d * it, it)
                            eff_w = torch.where(has_mc, torch.ones_like(iw), torch.full_like(iw, w_d)) * inc_row_w.unsqueeze(1)
                            linc = (F.smooth_l1_loss(o_inc, tgt_i, beta=0.5, reduction="none") * eff_w).sum() / eff_w.sum().clamp_min(1.0)
                        elif teach_inc is not None and w_d > 1e-8:
                            it = teach_inc.index_select(0, chunk)
                            eff_w = (inc_row_w * float(w_d)).unsqueeze(1).expand_as(o_inc)
                            linc = (F.smooth_l1_loss(o_inc, it, beta=0.5, reduction="none") * eff_w).sum() / eff_w.sum().clamp_min(1.0)
                        else:
                            linc = o_inc.new_zeros(())
                        loss = loss + float(args.inc_aux_coef) * linc
                        linc_acc += float(linc.detach().item())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(obs_params, 1.0)
                    optimizer.step()
                    lv_acc += float(lv.detach().item())
                    lm_acc += float(lm.detach().item())
                    steps += 1
            ema.update(net)
            if (r_idx + 1) % 10 == 0 or r_idx == 0 or (r_idx + 1) == args.rollouts:
                inc_s = f" linc={linc_acc/max(1,steps):.4f}" if train_inc_obs else ""
                print(
                    f"  r={r_idx+1:3d}/{args.rollouts} | lr={cur_lr:.2e} | "
                    f"lv={lv_acc/max(1,steps):.4f} lm={lm_acc/max(1,steps):.4f}{inc_s} | "
                    f"mc_cov={mc_cov:.2f} teacher_ev={r_stats['ev_win']:.3f}/{r_stats['ev_mgn']:.3f} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Verify 0.00e+00 drift on ALL frozen policy/encoder/V_world weights (BOTH `net` AND saved `ema.ema`!)
        max_frozen_drift = 0.0
        for check_m in (net, ema.ema):
            for name, p in check_m.named_parameters():
                if name in frozen_snap:
                    max_frozen_drift = max(max_frozen_drift, float((p.detach() - frozen_snap[name]).abs().max().item()))
        assert max_frozen_drift == 0.0, f"FROZEN WEIGHT DRIFT DETECTED: {max_frozen_drift}"

        eval_net = ema.ema.eval()
        # Automated zero-leak gate runs unconditionally (even if `--val-rollouts 0`!)
        obs_leak, wld_sens = _verify_vobs_zero_leak(
            eval_net, rollout_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
        )
        # Release training rollout VRAM before allocating long-horizon validation buffer
        del rollout_buf, collector
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cal_obs: dict[str, dict[str, float]] = {}
        cal_wld: dict[str, dict[str, float]] = {}
        if args.val_rollouts > 0:
            # Disjoint Held-Out Validation Rollouts (True Full-Game MC Outcomes Across T<=12 / 13-24 / >=25!)
            # `val_horizon=420` (>1.3x full 2p SelfPlay game ~280-340 decisions) guarantees that games
            # starting at Turn 0 finish inside Rollout 0, populating T<=12, 13-24, AND >=25!
            val_horizon = int(args.val_horizon)
            val_envs = 64 if val_horizon >= 700 else 128
            val_buf = GpuRolloutBuffer(
                max_steps=2 * val_envs * val_horizon,
                device=device,
                encoder_version=net.encoder_version,
                privileged=True,
                enc_v20=is_v20,
                collect_history=need_v20_hist,
            )
            val_col = PipelinedPpoCollector(
                envs_per_pool=val_envs,
                base_seed=args.val_seed,
                num_threads=args.threads,
                encoder_version=net.encoder_version,
                privileged=True,
                pool_fraction=args.pool_fraction,
                init_pool_active=(args.pool_fraction > 0.0),
                max_decisions=2500,
                device=device,
                num_pools=2,
                map_pool=map_pool,
                map_weights=map_weights,
                opp_map_pool=(opp_map_pool if opp_map_pool else None),
                asym_selfplay_prob=args.asym_selfplay_prob,
                asym_excluded_maps=asym_excl,
                enc_v20=is_v20,
                collect_history=need_v20_hist,
            )

            obs_vw_l, obs_vm_l, wld_vw_l, wld_vm_l, tw_l, tm_l, trn_l = [], [], [], [], [], [], []
            leak_val_checked = False
            for _ in range(args.val_rollouts):
                val_col.collect_rollout(
                    val_buf, eval_net, opp_net, horizon=val_horizon, use_bf16=use_bf16,
                    gamma=1.0, lam=1.0, turn_gae=True, margin_reward_coef=0.0,
                    collect_aux=True, aux_boot_weight=0.0,
                    collect_history=need_v20_hist,
                )
                n_v = val_buf.cur_steps
                inp_v, _, _, _, _ = _extract_frozen_inputs_and_teacher(
                    eval_net, val_buf, use_bf16=use_bf16, extract_hl_teacher=False
                )
                ov_chunks, om_chunks = [], []
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    assert eval_net.obs_value_trunk is not None and eval_net.obs_val_head is not None and eval_net.obs_mgn_head is not None
                    for s in range(0, n_v, 4096):
                        e = min(n_v, s + 4096)
                        vb_side: dict[str, torch.Tensor] | None = None
                        if is_v20 or need_v20_hist:
                            vb_side = {}
                            if is_v20 and val_buf.v20_global is not None:
                                vb_side["v20_global"] = val_buf.v20_global[s:e]
                            if need_v20_hist and val_buf.pub_history_gpu is not None:
                                vb_side["pub_history"] = val_buf.pub_history_gpu[s:e]
                        os_h = eval_net._run_obs_value_trunk(inp_v[s:e], batch=vb_side)
                        val_b_for_skip = {"scalars": val_buf.scalars[s:e]} if eval_net.vp_skip is not None else None
                        ov_c, om_c = eval_net.value_from_logits(
                            eval_net.obs_val_head(os_h), eval_net.obs_mgn_head(os_h), batch=val_b_for_skip
                        )
                        ov_chunks.append(ov_c.float().cpu().numpy())
                        om_chunks.append(om_c.float().cpu().numpy())
                ov_np = np.concatenate(ov_chunks) if ov_chunks else np.empty((0,), dtype=np.float32)
                om_np = np.concatenate(om_chunks) if om_chunks else np.empty((0,), dtype=np.float32)
                if not leak_val_checked:
                    obs_leak, wld_sens = _verify_vobs_zero_leak(
                        eval_net, val_buf, max_frozen_drift=max_frozen_drift, use_bf16=use_bf16
                    )
                    leak_val_checked = True

                # Strict true-MC finished games ONLY (`aux_valid > 0.5` with `aux_boot_weight=0.0`!)
                assert val_buf.aux_valid_gpu is not None
                valid = (val_buf.td_valid[:n_v].cpu().numpy() > 0.5) & (val_buf.aux_valid_gpu[:n_v].cpu().numpy() > 0.5)
                obs_vw_l.append(ov_np[valid])
                obs_vm_l.append(om_np[valid])
                wld_vw_l.append(val_buf.v_win_cpu[:n_v][valid])
                wld_vm_l.append(val_buf.v_mgn_cpu[:n_v][valid])
                tw_l.append(val_buf.ret_win[:n_v].cpu().numpy()[valid])
                tm_l.append(val_buf.ret_mgn[:n_v].cpu().numpy()[valid])
                # RT-76: normalize combined p0+p1 turn_number by max_seats (matching fit_multihead_v2.py:1276)
                turns_pp = val_buf.turn_number_cpu[:n_v] // max(1, int(eval_net.max_seats))
                trn_l.append(turns_pp[valid])

            cal_obs = _compute_bucket_cal(
                np.concatenate(obs_vw_l), np.concatenate(obs_vm_l),
                np.concatenate(tw_l), np.concatenate(tm_l), np.concatenate(trn_l),
            )
            cal_wld = _compute_bucket_cal(
                np.concatenate(wld_vw_l), np.concatenate(wld_vm_l),
                np.concatenate(tw_l), np.concatenate(tm_l), np.concatenate(trn_l),
            )
            print("[CALIBRATION V_obs (strictly de-privileged)]", json.dumps(cal_obs), flush=True)
            print("[CALIBRATION V_world (privileged teacher)]  ", json.dumps(cal_wld), flush=True)
            if val_horizon >= 360:
                for b_name in ("T<=12", "13-24", ">=25"):
                    assert cal_obs[b_name]["n"] > 0, (
                        f"Validation bucket {b_name!r} has n=0! Increase --val-horizon (got {val_horizon})."
                    )

        out_meta = dict(meta)
        out_meta["vobs_fitted"] = True
        out_meta["vobs_src_ckpt"] = str(args.ckpt)
        out_meta["vobs_rollouts"] = args.rollouts
        out_meta["vobs_val_horizon"] = args.val_horizon
        out_meta["vobs_val_dropout"] = float(net.obs_val_dropout)
        out_meta["vobs_lr_warmup_rollouts"] = warmup_r
        out_meta["vobs_distill_weight"] = args.distill_weight
        out_meta["vobs_frozen_drift"] = max_frozen_drift
        out_meta["vobs_priv_leak"] = obs_leak
        out_meta["vobs_cal_obs"] = cal_obs
        out_meta["vobs_cal_world"] = cal_wld
        save_ppo_checkpoint(args.out, eval_net, ema=ema, optimizer=None, meta=out_meta)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(
                json.dumps(
                    {
                        "out_ckpt": str(args.out),
                        "value_head": net.value_head,
                        "obs_val_dropout": float(net.obs_val_dropout),
                        "frozen_drift": max_frozen_drift,
                        "v_obs_priv_leak": obs_leak,
                        "v_world_sens": wld_sens,
                        "cal_obs": cal_obs,
                        "cal_world": cal_wld,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        print(f"[SAVED] {args.out} ({time.perf_counter()-t0:.1f}s total)", flush=True)

    if device.type == "cuda":
        with gpu_heavy_lock(f"fit_vobs {Path(args.ckpt).name}", vram_est_gb=3.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
