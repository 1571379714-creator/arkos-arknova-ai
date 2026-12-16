#!/usr/bin/env python3
"""Track #4 Stage B Unification Trainer: Option B2 (`M4-Cond`) vs Option B1 (`M4-Flex`) (`train_stage_b.py`).

Implements `TRACK4_MULTI_ARCHETYPE_SPEC.md` §3.2 cleanly on top of `collect_stage_b_labels.py` `.npz` shards:
  - `--mode b2` (`M4-Cond`, run FIRST ~25 min):
      * Attaches zero-init 1-bit Style FiLM (`style_cond_dim=64, num_styles=3`) + `32k` Turn-0 Router
        (`style_router`) cleanly onto `M4 3B` (`z=0` verified bit-exact `0.0` drift!).
      * Trains `z=1` strictly on `E_B` trajectories and `z=2` strictly on `E_S` trajectories
        (excluding `ActionDraft` so `ActionDraft` remains strictly neutral `z=0`!), plus `style_router`
        BCE strictly on `SetupKeep` frames.
      * Provides `eval_b2_turn0_policy_only_routing(...)`: zero-bias Turn-0 dual-archetype selector
        using pure full-game Greedy `PolicyOnly` rollouts to exact `state.over == true` (ZERO `V_leaf`!)
        via `OpeningDetEvalRunner`.
  - `--mode b1` (`M4-Flex`, run SECOND):
      * `B1a`: Single unconditioned `M4 3B` architecture (`0` new inputs, `forbid_upgrade_actions=()`),
        strictly unweighted `w = 1.0` forward KL + `0.25` `V_obs` MSE distillation across Zone 1
        (incl. `ActionDraft` + `SetupKeep` + `Animals-1st` + Upgrade fork) AND Zone 2 (post-fork).
      * Pitfall #11 Guard: ZERO frame-level upsampling; masked `E_S` options (`logp <= -1e20`) safely
        zeroed in `p_T * (logp_T - logp_S)` so `0 * (-1e30)` NEVER produces `NaN`!
      * Logs held-out validation metrics: `val_kl_B`, `val_kl_S`, `val_ent`, `val_cf`,
        `val_cond_upg_acc_B`, `val_cond_upg_acc_S`, plus `val_router_acc` (for `b2`).
      * `B1b`: Emits (and with `--launch-b1b`, executes) the exact zero-forcing free PPO command
        (`--forbid-upgrade-actions ""`, `50% SP + 25% E_B + 25% E_S`, `mb=2048`, `lr=5e-5 -> 1.5e-5`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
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
    str(Path(__file__).resolve().parent),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import arknova_rs
from arknova.rl import encode
from python.ppo.eval_ladder import load_any_model
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    _STYLE_PREFIXES,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import attach_track4_heads, parse_map_pool_arg

from eval_oracle_gate import _paired_deal_stats, _wilson_ci95, run_opening_det_batched

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
WORD_UPGRADE = int(encode.WORD_INDEX.get("upgrade", -1))
WORD_BUILD = int(encode.WORD_INDEX.get("build", -1))
WORD_SPONSORS = int(encode.WORD_INDEX.get("sponsors", -1))


def _load_shard_list(data_dir: Path) -> list[Path]:
    shards = sorted((data_dir / "shards").glob("*.npz")) if (data_dir / "shards").is_dir() else []
    if not shards:
        shards = sorted(data_dir.glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No Stage B .npz shards found under {data_dir}!")
    return shards


def _build_minibatch_from_shard(
    shard: dict[str, np.ndarray],
    row_indices: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Gather exact ragged option minibatch on CPU NumPy and transfer to GPU (zero `repeat_interleave`)."""
    idx = np.asarray(row_indices, dtype=np.int64)
    b = int(idx.size)
    counts_all = shard["counts"].astype(np.int64, copy=False)
    offsets_all = shard["_offsets"]
    sel_counts = counts_all[idx]
    sel_offsets = offsets_all[idx]
    m = int(sel_counts.sum())

    # Vectorized ragged option index construction on CPU NumPy
    opt_idx = np.empty(m, dtype=np.int64)
    owner_np = np.repeat(np.arange(b, dtype=np.int64), sel_counts)
    pos = 0
    for c, o in zip(sel_counts.tolist(), sel_offsets.tolist()):
        opt_idx[pos : pos + c] = np.arange(o, o + c, dtype=np.int64)
        pos += c

    p_ids = shard["packed_card_ids"][idx]
    non_empty = p_ids > 0
    pk = max(1, int(non_empty.sum(axis=1).max())) if b > 0 else 1
    pk = min(pk, int(p_ids.shape[1]))

    def _t(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype).to(device, non_blocking=(device.type == "cuda"))

    batch: dict[str, torch.Tensor] = {
        "scalars": _t(shard["scalars"][idx], torch.float32),
        "context": _t(shard["context"][idx], torch.long),
        "packed_card_ids": _t(p_ids[:, :pk], torch.long),
        "packed_set_extras": _t(shard["packed_set_extras"][idx, :pk].astype(np.float32), torch.float32),
        "packed_slot_kind": _t(shard["packed_slot_kind"][idx, :pk], torch.long),
        "maps_dyn": _t(shard["maps_dyn"][idx], torch.uint8),
        "maps_bid": _t(shard["maps_bid"][idx], torch.long),
        "counts": _t(sel_counts, torch.int32),
        "owner": _t(owner_np, torch.long),
        "option_words": _t(shard["option_words"][opt_idx], torch.long),
        "option_cards": _t(shard["option_cards"][opt_idx], torch.long),
        "option_numbers": _t(shard["option_numbers"][opt_idx], torch.float32),
        "option_cell_ids": _t(shard["option_cell_ids"][opt_idx], torch.long),
        "option_packed_slots": _t(shard["option_packed_slots"][opt_idx], torch.long),
        "option_build_cat": _t(shard["option_build_cat"][opt_idx], torch.long),
    }
    targets: dict[str, torch.Tensor] = {
        "teacher_logp": _t(shard["teacher_logp"][opt_idx], torch.float32),
        "teacher_obs_vwin": _t(shard["teacher_obs_vwin"][idx], torch.float32),
        "teacher_obs_vmgn": _t(shard["teacher_obs_vmgn"][idx], torch.float32),
        "has_obs_val": _t(shard["has_obs_val"][idx], torch.float32),
        "label": _t(shard["label"][idx], torch.long),
        "zone_id": _t(shard["zone_id"][idx], torch.uint8),
        "is_action_draft": _t(shard["is_action_draft"][idx], torch.uint8),
        "is_setup_keep": _t(shard["is_setup_keep"][idx], torch.uint8),
        "is_upgrade_frame": _t(shard["is_upgrade_frame"][idx], torch.uint8),
    }
    return batch, targets, pk


def _load_shard_np(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    counts = d["counts"].astype(np.int64, copy=False)
    offsets = np.zeros(counts.shape[0], dtype=np.int64)
    if counts.shape[0] > 1:
        np.cumsum(counts[:-1], out=offsets[1:])
    d["_offsets"] = offsets
    return d


def _forward_kl_per_row(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    owner: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Exact unweighted forward `KL(pi_T || pi_S)` per decision row, immune to masked `logp <= -1e20` NaN!"""
    t_lp = teacher_logp.float()
    s_lp = student_logp.float()
    # Guard against masked teacher options (`-1e30`): clamp probability threshold so `0 * (-1e30)` NEVER becomes NaN!
    valid_t = t_lp > -1e10
    p_t = torch.where(valid_t, torch.exp(t_lp.clamp_min(-80.0)), torch.zeros_like(t_lp))
    # Renormalize strictly over valid teacher support to eliminate tiny fp16/bf16 rounding drift
    p_sum = torch.zeros(batch_size, device=t_lp.device, dtype=torch.float32).index_add(0, owner, p_t)
    p_t = p_t / p_sum.index_select(0, owner).clamp_min(1e-8)
    kl_opt = torch.where(p_t > 1e-12, p_t * (t_lp.clamp_min(-80.0) - s_lp.clamp_min(-80.0)), torch.zeros_like(t_lp))
    return torch.zeros(batch_size, device=t_lp.device, dtype=torch.float32).index_add(0, owner, kl_opt).clamp_min(0.0)


@torch.inference_mode()
def evaluate_stage_b_val(
    model: FastArkNovaPPONet,
    val_shards: list[Path],
    device: torch.device,
    *,
    mode: str,
    batch_size: int = 1024,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Compute held-out Stage B validation telemetry (`val_kl_B/S`, `val_ent`, `val_cf`, `val_cond_upg_acc`, router acc)."""
    model.eval()
    is_cuda = device.type == "cuda"
    kl_b_sum = kl_b_cnt = 0.0
    kl_s_sum = kl_s_cnt = 0.0
    ent_sum = ent_cnt = 0.0
    cf_b_match = cf_b_tot = 0.0
    upg_b_ok = upg_b_tot = 0.0
    upg_s_ok = upg_s_tot = 0.0
    rtr_ok = rtr_tot = 0.0

    for sp in val_shards:
        sh = _load_shard_np(sp)
        n_rows = int(sh["scalars"].shape[0])
        if mode == "b2":
            valid_idx = np.nonzero(sh["is_action_draft"] == 0)[0]
        else:
            valid_idx = np.arange(n_rows, dtype=np.int64)
        for s0 in range(0, int(valid_idx.size), int(batch_size)):
            sub_idx = valid_idx[s0 : s0 + int(batch_size)]
            if sub_idx.size == 0:
                continue
            batch, tgt, pk = _build_minibatch_from_shard(sh, sub_idx, device)
            b = int(sub_idx.size)
            sid = tgt["label"] if mode == "b2" else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                out = model.forward_train(
                    batch,
                    pack_len=pk,
                    compute_obs_value=False,
                    compute_value=False,
                    style_id=sid,
                )
            kl_row = _forward_kl_per_row(out["logp"], tgt["teacher_logp"], batch["owner"], b)
            is_b = tgt["label"] == 1
            is_s = tgt["label"] == 2
            if bool(is_b.any()):
                kl_b_sum += float(kl_row[is_b].sum().item())
                kl_b_cnt += float(is_b.sum().item())
            if bool(is_s.any()):
                kl_s_sum += float(kl_row[is_s].sum().item())
                kl_s_cnt += float(is_s.sum().item())
            ent_sum += float(out["entropy"].float().sum().item())
            ent_cnt += float(b)

            # Top-1 confirmation (`val_cf` on E_B states) & conditional upgrade accuracy (`val_cond_upg_acc`)
            s_lp_cpu = out["logp"].float().cpu().numpy()
            t_lp_cpu = tgt["teacher_logp"].float().cpu().numpy()
            cnt_cpu = batch["counts"].cpu().numpy()
            ow_cpu = batch["option_words"].cpu().numpy()
            lbl_cpu = tgt["label"].cpu().numpy()
            upg_cpu = tgt["is_upgrade_frame"].cpu().numpy()
            off = 0
            for i in range(b):
                c = int(cnt_cpu[i])
                sl_s = s_lp_cpu[off : off + c]
                sl_t = t_lp_cpu[off : off + c]
                pick_s = int(np.argmax(sl_s))
                pick_t = int(np.argmax(sl_t))
                if lbl_cpu[i] == 1:
                    cf_b_tot += 1.0
                    if pick_s == pick_t:
                        cf_b_match += 1.0
                if upg_cpu[i] == 1:
                    row_ow = ow_cpu[off : off + c]
                    has_bu = bool(((row_ow[:, 0] == WORD_UPGRADE) & (row_ow[:, 1] == WORD_BUILD)).any())
                    has_sp = bool(((row_ow[:, 0] == WORD_UPGRADE) & (row_ow[:, 1] == WORD_SPONSORS)).any())
                    if has_bu and has_sp:
                        w0, w1 = int(row_ow[pick_s, 0]), int(row_ow[pick_s, 1])
                        if lbl_cpu[i] == 1:
                            upg_b_tot += 1.0
                            if w0 == WORD_UPGRADE and w1 == WORD_BUILD:
                                upg_b_ok += 1.0
                        elif lbl_cpu[i] == 2:
                            upg_s_tot += 1.0
                            if w0 == WORD_UPGRADE and w1 == WORD_SPONSORS:
                                upg_s_ok += 1.0
                off += c

            if mode == "b2" and model.style_router is not None:
                sk_mask = tgt["is_setup_keep"] == 1
                if bool(sk_mask.any()):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                        r_logits = model.predict_style_router(batch, pack_len=pk)
                    pred_s = (r_logits[sk_mask] > 0.0).long()
                    true_s = (tgt["label"][sk_mask] == 2).long()
                    rtr_ok += float((pred_s == true_s).sum().item())
                    rtr_tot += float(sk_mask.sum().item())

    out_m: dict[str, float] = {
        "val_kl_B": round(kl_b_sum / max(1.0, kl_b_cnt), 5),
        "val_kl_S": round(kl_s_sum / max(1.0, kl_s_cnt), 5),
        "val_kl_avg": round(0.5 * (kl_b_sum / max(1.0, kl_b_cnt) + kl_s_sum / max(1.0, kl_s_cnt)), 5),
        "val_ent": round(ent_sum / max(1.0, ent_cnt), 4),
        "val_cf": round(cf_b_match / max(1.0, cf_b_tot), 4),
        "val_cond_upg_acc_B": round(upg_b_ok / max(1.0, upg_b_tot), 4),
        "val_cond_upg_acc_S": round(upg_s_ok / max(1.0, upg_s_tot), 4),
    }
    if mode == "b2":
        out_m["val_router_acc"] = round(rtr_ok / max(1.0, rtr_tot), 4)
        out_m["val_router_n"] = float(rtr_tot)
    return out_m


def eval_b2_turn0_policy_only_routing(
    model_cond: FastArkNovaPPONet,
    model_base: FastArkNovaPPONet,
    device: torch.device,
    *,
    deal_seeds: list[int],
    map_pool: list[str],
    k_det: int = 16,
    select_thresh_vp: float = 1.0,
    det_base_seed: int = 20330000,
    threads: int = 6,
    max_batch_size: int = 2048,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """`P1-T4.4` Zero-Cross-Head-Bias `B2 M4-Cond` Turn-0 Dual-Archetype Routing Eval!

    Runs pure full-game Greedy `PolicyOnly` rollouts to exact `state.over == true` (ZERO `V_leaf` calls!)
    over `K=16` Paired-CRN worlds via `OpeningDetEvalRunner`, selecting `z* = 2` (`Sponsors II`) iff
    `mean(VP_margin(z=2) - VP_margin(z=1)) > select_thresh_vp`, and scores `z*` vs frozen `M4 3B` on the
    true un-determinized deals (`split_tag == 2`).
    """
    for rs in RESERVED_SEEDS:
        if rs in deal_seeds:
            raise RuntimeError(f"SAFETY ABORT: eval_b2_turn0_policy_only_routing received reserved seed {rs}!")

    model_cond.eval()
    model_base.eval()
    runner = arknova_rs.OpeningDetEvalRunner(
        deal_seeds=[int(s) for s in deal_seeds],
        map_pool=list(map_pool),
        k_det=int(k_det),
        split_sel_eval=False,
        include_true_deal=True,
        det_base_seed=int(det_base_seed),
        v18_housing=True,
        num_threads=int(threads),
        max_batch_size=int(max_batch_size),
        mode="setup_keep",
        seats=[0, 1],
        opp_arms=[2],  # Opponent is frozen `M4 3B` (`model_id=2`)!
        use_py_rng=False,
    )
    # `model_id=0`: `M4-Cond (z=1)` (with `neutral_action_draft=True` forcing exact `z=0` on ActionDraft!),
    # `model_id=1`: `M4-Cond (z=2)`, `model_id=2`: frozen `M4 3B`
    rows, perf = run_opening_det_batched(
        runner,
        {0: model_cond, 1: model_cond, 2: model_base},
        device,
        max_batch_size=max_batch_size,
        use_bf16=use_bf16,
        style_by_model_id={0: 1, 1: 2},
        neutral_action_draft=True,
    )

    paired: dict[tuple[int, int, int, int], dict[int, dict[str, Any]]] = {}
    seats_seen: set[tuple[int, int]] = set()
    for r in rows:
        key = (int(r["deal_seed"]), int(r["seat"]), int(r["split_tag"]), int(r["world_idx"]))
        paired.setdefault(key, {})[int(r["arm"])] = r
        seats_seen.add((int(r["deal_seed"]), int(r["seat"])))

    # Select z* strictly from `split_tag == 0` (`K` Paired-CRN `PolicyOnly` worlds)
    chosen_z: dict[tuple[int, int], int] = {}
    for ds, st in sorted(seats_seen):
        diffs = [
            float(amap[1]["vp_margin"]) - float(amap[0]["vp_margin"])
            for (d, s, tag, _wi), amap in paired.items()
            if d == ds and s == st and tag == 0 and 0 in amap and 1 in amap
        ]
        ev = float(np.mean(diffs)) if diffs else 0.0
        chosen_z[(ds, st)] = 1 if ev > float(select_thresh_vp) else 0

    # Score chosen z* strictly on true un-determinized deals (`split_tag == 2`, `world_idx == -1`)
    deal_margins: list[float] = []
    wins = 0.0
    n_games = 0
    spon_picked = 0
    for ds in sorted({d for d, _ in seats_seen}):
        sm: list[float] = []
        for st in (0, 1):
            amap = paired.get((ds, st, 2, -1))
            if not amap or 0 not in amap or 1 not in amap:
                continue
            arm = chosen_z.get((ds, st), 0)
            spon_picked += arm
            rec = amap[arm]
            sm.append(float(rec["vp_margin"]))
            wins += 0.5 * (float(rec["winner"]) + 1.0)
            n_games += 1
        if sm:
            deal_margins.append(float(np.mean(sm)))

    st_true = _paired_deal_stats(deal_margins)
    return {
        "n_deals": len(deal_margins),
        "n_games": n_games,
        "k_det": int(k_det),
        "select_thresh_vp": float(select_thresh_vp),
        "spon_routed_frac": round(spon_picked / max(1, n_games), 4),
        "wr_vs_base": round(wins / max(1, n_games), 4),
        "wr_ci95": _wilson_ci95(wins, n_games),
        "paired_vp_vs_base": st_true["mean"],
        "se_vp": st_true["se"],
        "t_stat": st_true["t"],
        "p_value": st_true["p"],
        "perf": perf,
    }


def build_stage_b1b_ppo_cmd(
    *,
    b1a_ckpt: Path,
    ckpt_b: str,
    ckpt_s: str,
    run_dir: Path,
    maps: str,
    total_decisions: int = 300_000_000,
    seed: int = 20480001,
    dev_seed: int = 20261300,
    threads: int = 8,
    # Tier-1 T1-5 Opt-In Anti-Collapse Regularizers (strictly default OFF = 0.0!)
    mmd_coef_start: float = 0.0,
    mmd_coef_end: float = 0.0,
    kl_cov_coef: float = 0.0,
    kl_cov_frac: float = 0.02,
    clip_eps_high: float = 0.0,
) -> list[str]:
    """Build the exact Stage B1b zero-forcing free PPO command (`TRACK4_MULTI_ARCHETYPE_SPEC.md` §3.2)
    with optional Tier-1 T1-5 Decaying MMD `k3` Magnet (`--mmd-magnet-ckpt <b1a_ckpt>`), strategic-frame
    `KL-Cov`, and `DAPO Clip-Higher`."""
    train_script = _THIS_REPO / "python" / "ppo" / "train_ppo.py"
    cmd = [
        sys.executable, str(train_script),
        "--run-dir", str(run_dir),
        "--init-from", str(b1a_ckpt),
        "--forbid-upgrade-actions", "",
        "--map-pool", maps,
        "--seed", str(seed),
        "--dev-seed-base", str(dev_seed),
        "--threads", str(threads),
        "--num-pools", "2",
        "--envs-per-pool", "2048",
        "--horizon", "32",
        "--minibatch-size", "2048",
        "--epochs", "1",
        "--total-decisions", str(total_decisions),
        "--schedule-decisions", str(total_decisions),
        "--lr", "5.0e-5",
        "--lr-min", "1.5e-5",
        "--lr-warmup-updates", "64",
        "--ent-start", "0.0055",
        "--ent-end", "0.0040",
        "--ema-decay", "0.995",
        "--ema-init-updates", "1000",
        "--pool-fraction", "0.50",
        "--fixed-opp-ckpts", f"{ckpt_b},{ckpt_s}",
        "--fixed-opp-weights", "50,50",
        "--use-obs-value",
        "--obs-val-coef", "0.25",
        "--obs-distill-weight", "0.50",
        "--use-inc-aux",
        "--inc-aux-world-coef", "0.15",
        "--inc-aux-obs-coef", "0.15",
        "--inc-aux-pol-coef", "0.0",
        "--save-milestones-m", "50,100,150,200,250,300",
        "--fused-adam",
        "--compile-set-blocks",
        "--compile-hex-gnn",
        "--compile-trunks",
        "--compile-score-opts",
        "--compile-opp",
        "--pack-len-align", "16",
    ]
    if float(mmd_coef_start) > 0.0 or float(mmd_coef_end) > 0.0:
        cmd.extend([
            "--mmd-magnet-ckpt", str(b1a_ckpt),
            "--mmd-coef-start", str(float(mmd_coef_start)),
            "--mmd-coef-end", str(float(mmd_coef_end)),
        ])
    if float(kl_cov_coef) > 0.0:
        cmd.extend([
            "--kl-cov-coef", str(float(kl_cov_coef)),
            "--kl-cov-frac", str(float(kl_cov_frac)),
            "--kl-cov-strategic-only",
        ])
    if float(clip_eps_high) > 0.0:
        cmd.extend(["--clip-eps-high", str(float(clip_eps_high))])
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #4 Stage B Unification Trainer (Option B2 M4-Cond vs Option B1 M4-Flex).")
    ap.add_argument("--mode", type=str, required=True, choices=["b2", "b1"], help="b2=M4-Cond (Style FiLM+Router), b1=M4-Flex (KL+B1b PPO)")
    ap.add_argument("--init-from", type=str, required=True, help="Base checkpoint (e.g. /ema_3000M.pt or M4 3B vobs ckpt)")
    ap.add_argument("--train-dir", type=str, required=True, help="Stage B training shards directory from collect_stage_b_labels.py")
    ap.add_argument("--val-dir", type=str, default="", help="Optional held-out Dev 20261300 validation shards directory")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & metrics")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--style-lr-mult", type=float, default=5.0, help="LR multiplier for freshly zero-init style_* params in mode=b2")
    ap.add_argument("--freeze-backbone-b2", action="store_true", default=False, help="In mode=b2, freeze pretrained backbone and train style_* + obs_* only")
    ap.add_argument("--style-cond-dim", type=int, default=64, help="Style FiLM dim for mode=b2")
    ap.add_argument("--obs-val-coef", type=float, default=0.25, help="Weight on V_obs MSE distillation target")
    ap.add_argument("--router-coef", type=float, default=1.0, help="Weight on Turn-0 SetupKeep style_router BCE (mode=b2)")
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=20470001)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    # Optional B2 Turn-0 PolicyOnly routing eval & B1b PPO launcher
    ap.add_argument("--eval-b2-routing", action="store_true", default=False, help="Run pure PolicyOnly Turn-0 routing eval after mode=b2")
    ap.add_argument("--eval-maps", type=str, default="plan3a,plan5a,plan6a,plan8a")
    ap.add_argument("--eval-deals", type=int, default=50)
    ap.add_argument("--eval-seed-base", type=int, default=20261300)
    ap.add_argument("--eval-k-det", type=int, default=16)
    ap.add_argument("--ckpt-b", type=str, default="", help="Frozen E_B path for B1b PPO command / B2 eval")
    ap.add_argument("--ckpt-s", type=str, default="", help="Frozen E_S path for B1b PPO command")
    ap.add_argument("--launch-b1b", action="store_true", default=False, help="Execute Stage B1b zero-forcing free PPO after B1a finishes")
    ap.add_argument("--b1b-decisions", type=int, default=300_000_000)
    ap.add_argument("--b1b-mmd-coef-start", type=float, default=0.0, help="Tier-1 T1-5 MMD k3 magnet start coef for Stage B1b (0.0=off; e.g. 0.01)")
    ap.add_argument("--b1b-mmd-coef-end", type=float, default=0.0, help="Tier-1 T1-5 MMD k3 magnet end coef for Stage B1b (0.0=off; e.g. 0.002)")
    ap.add_argument("--b1b-kl-cov-coef", type=float, default=0.0, help="Tier-1 T1-5 strategic-frame KL-Cov coef for Stage B1b (0.0=off)")
    ap.add_argument("--b1b-kl-cov-frac", type=float, default=0.02, help="Tier-1 T1-5 strategic-frame KL-Cov top fraction for Stage B1b")
    ap.add_argument("--b1b-clip-eps-high", type=float, default=0.0, help="Tier-1 T1-5 DAPO Clip-Higher upper clip for Stage B1b (0.0=symmetric)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    is_cuda = device.type == "cuda"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 31)

    train_shards = _load_shard_list(Path(args.train_dir))
    val_shards = _load_shard_list(Path(args.val_dir)) if args.val_dir.strip() else []

    src_model, init_meta = load_ppo_checkpoint(args.init_from, torch.device("cpu"), use_ema=True)
    model, freshly_attached = attach_track4_heads(
        src_model,
        device,
        use_obs_value=True,
        obs_trunk_full=True,
        use_inc_aux=bool(getattr(src_model, "use_inc_aux", False)),
        style_cond_dim=(int(args.style_cond_dim) if args.mode == "b2" else 0),
        forbid_upgrade_actions=(),  # Strictly unmasked for BOTH M4-Cond and M4-Flex!
        forbid_uow_upgrade_at_1w=False,
        fixed_board_id=None,
    )
    assert model.forbid_upgrade_actions == (), "Stage B model MUST be unmasked!"
    if args.mode == "b2":
        assert model.style_cond_dim > 0 and model.style_router is not None, "B2 failed to attach Style FiLM + Router!"

    # Optimizer parameter groups (protect pretrained backbone, accelerate freshly zero-init style_* heads!)
    style_params: list[torch.nn.Parameter] = []
    base_params: list[torch.nn.Parameter] = []
    for pname, p in model.named_parameters():
        if pname.startswith("vrank_"):
            p.requires_grad_(False)
            continue
        if pname.startswith(_STYLE_PREFIXES):
            p.requires_grad_(True)
            style_params.append(p)
        elif args.mode == "b2" and args.freeze_backbone_b2 and not pname.startswith(("obs_",)):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            base_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if base_params:
        param_groups.append({"params": base_params, "lr": float(args.lr)})
    if style_params:
        param_groups.append({"params": style_params, "lr": float(args.lr) * float(args.style_lr_mult)})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(args.weight_decay), eps=1e-5)
    ema = ModelEMA(model, decay=float(args.ema_decay), init_updates=100, obs_warmup=freshly_attached)

    print(
        f"[STAGE B INIT] mode={args.mode} | init={args.init_from} | train_shards={len(train_shards)} | "
        f"val_shards={len(val_shards)} | style_dim={model.style_cond_dim} | freeze_bb={args.freeze_backbone_b2} | "
        f"trainable_base={sum(p.numel() for p in base_params):,} style={sum(p.numel() for p in style_params):,}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_kl = float("inf")
    best_ckpt_path = out_dir / f"stage_b_{args.mode}_best.pt"
    t_start = time.perf_counter()

    for ep in range(1, int(args.epochs) + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_kl_sum = ep_vobs_sum = ep_rtr_sum = 0.0
        ep_steps = ep_vobs_steps = ep_rtr_steps = 0
        ep_rows = 0

        # Cosine LR decay across epochs
        lr_scale = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(max(1, args.epochs))))
        for pg_i, pg in enumerate(optimizer.param_groups):
            base_lr_pg = float(args.lr) if (pg_i == 0 and base_params) else (float(args.lr) * float(args.style_lr_mult))
            pg["lr"] = base_lr_pg * lr_scale

        shard_order = rng.permutation(len(train_shards))
        for si in shard_order.tolist():
            sh = _load_shard_np(train_shards[si])
            n_rows = int(sh["scalars"].shape[0])
            if args.mode == "b2":
                # B2 keeps neutral `z=0` during ActionDraft and conditions z in {1, 2} strictly from SetupKeep onward!
                pool_idx = np.nonzero(sh["is_action_draft"] == 0)[0]
            else:
                pool_idx = np.arange(n_rows, dtype=np.int64)
            rng.shuffle(pool_idx)

            for s0 in range(0, int(pool_idx.size), int(args.batch_size)):
                mb_idx = pool_idx[s0 : s0 + int(args.batch_size)]
                if mb_idx.size < 4:
                    continue
                batch, tgt, pk = _build_minibatch_from_shard(sh, mb_idx, device)
                b = int(mb_idx.size)
                sid = tgt["label"] if args.mode == "b2" else None
                need_vobs = bool(
                    args.obs_val_coef > 0.0
                    and model.use_obs_value
                    and model.obs_value_trunk is not None
                    and model.obs_val_head is not None
                    and model.obs_mgn_head is not None
                    and float(tgt["has_obs_val"].sum().item()) > 0.5
                )

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    # Stage B shards are strictly de-privileged (zero `priv_*`): pass `compute_value=False`
                    # and evaluate detached `obs_value_trunk` directly on `out["_enc_inputs"]` so BOTH
                    # `mse` AND `hl_gauss` checkpoints distill `V_obs` without touching `priv_*`!
                    out = model.forward_train(
                        batch,
                        pack_len=pk,
                        compute_obs_value=False,
                        compute_value=False,
                        return_encoded=need_vobs,
                        style_id=sid,
                    )
                    kl_vec = _forward_kl_per_row(out["logp"], tgt["teacher_logp"], batch["owner"], b)
                    # Strict unweighted `w = 1.0` forward KL (Pitfall #11: ZERO frame-level upsampling!)
                    loss_kl = kl_vec.mean()
                    loss = loss_kl

                    loss_vobs = None
                    if need_vobs:
                        assert (
                            model.obs_value_trunk is not None
                            and model.obs_val_head is not None
                            and model.obs_mgn_head is not None
                        )
                        o_state = model._apply_style_film(model.obs_value_trunk(out["_enc_inputs"]), "obs", sid)
                        ov_pred, om_pred = model.value_from_logits(
                            model.obs_val_head(o_state),
                            model.obs_mgn_head(o_state),
                            batch=batch,
                        )
                        om = tgt["has_obs_val"]
                        om_den = om.sum().clamp_min(1.0)
                        lw = 0.5 * ((ov_pred - tgt["teacher_obs_vwin"]).pow(2) * om).sum() / om_den
                        lm = 0.5 * (((om_pred - tgt["teacher_obs_vmgn"]) * 0.05).pow(2) * om).sum() / om_den
                        loss_vobs = lw + 0.5 * lm
                        loss = loss + float(args.obs_val_coef) * loss_vobs

                    loss_rtr = None
                    if args.mode == "b2" and model.style_router is not None and float(args.router_coef) > 0.0:
                        sk_mask = tgt["is_setup_keep"] == 1
                        if bool(sk_mask.any()):
                            r_logits = model.predict_style_router(batch, pack_len=pk)
                            r_tgt = (tgt["label"][sk_mask] == 2).float()
                            loss_rtr = F.binary_cross_entropy_with_logits(r_logits[sk_mask], r_tgt)
                            loss = loss + float(args.router_coef) * loss_rtr

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], float(args.max_grad_norm)
                )
                optimizer.step()
                ema.update(model)

                ep_kl_sum += float(loss_kl.detach().item())
                ep_steps += 1
                ep_rows += b
                if loss_vobs is not None:
                    ep_vobs_sum += float(loss_vobs.detach().item())
                    ep_vobs_steps += 1
                if loss_rtr is not None:
                    ep_rtr_sum += float(loss_rtr.detach().item())
                    ep_rtr_steps += 1

        val_m = (
            evaluate_stage_b_val(
                ema.ema, val_shards, device, mode=args.mode, batch_size=args.batch_size, use_bf16=use_bf16
            )
            if val_shards
            else {}
        )
        ep_dt = round(time.perf_counter() - ep_t0, 2)
        rec = {
            "epoch": ep,
            "rows": ep_rows,
            "steps": ep_steps,
            "train_kl": round(ep_kl_sum / max(1, ep_steps), 5),
            "train_vobs": round(ep_vobs_sum / max(1, ep_vobs_steps), 5) if ep_vobs_steps > 0 else 0.0,
            "train_router_bce": round(ep_rtr_sum / max(1, ep_rtr_steps), 5) if ep_rtr_steps > 0 else 0.0,
            "elapsed_s": ep_dt,
            **val_m,
        }
        history.append(rec)
        print(f"[STAGE B {args.mode.upper()} ep={ep}/{args.epochs}] {json.dumps(rec)}", flush=True)

        score_kl = float(val_m.get("val_kl_avg", rec["train_kl"]))
        if score_kl < best_val_kl:
            best_val_kl = score_kl
            save_ppo_checkpoint(
                best_ckpt_path,
                model,
                ema=ema,
                optimizer=None,
                meta={
                    "stage": f"track4_stage_b_{args.mode}",
                    "epoch": ep,
                    "best_kl": round(best_val_kl, 5),
                    "total_decisions": int(init_meta.get("total_decisions", 0)),
                },
            )

    final_ckpt_path = out_dir / f"stage_b_{args.mode}_final.pt"
    save_ppo_checkpoint(
        final_ckpt_path,
        model,
        ema=ema,
        optimizer=None,
        meta={
            "stage": f"track4_stage_b_{args.mode}",
            "epoch": int(args.epochs),
            "total_decisions": int(init_meta.get("total_decisions", 0)),
        },
    )

    routing_eval: dict[str, Any] = {}
    if args.mode == "b2" and args.eval_b2_routing:
        base_path = args.ckpt_b.strip() or args.init_from
        base_net, _, _ = load_any_model(base_path, device, use_ema=True)
        best_cond, _ = load_ppo_checkpoint(best_ckpt_path, device, use_ema=True)
        ev_maps = parse_map_pool_arg(args.eval_maps)
        ev_seeds = [int(args.eval_seed_base) + d for d in range(int(args.eval_deals))]
        print(
            f"[STAGE B2 ROUTING EVAL] Pure PolicyOnly Turn-0 routing (K={args.eval_k_det}) on "
            f"{len(ev_seeds)} Dev deals ({ev_maps})...",
            flush=True,
        )
        routing_eval = eval_b2_turn0_policy_only_routing(
            best_cond,
            base_net,
            device,
            deal_seeds=ev_seeds,
            map_pool=ev_maps,
            k_det=args.eval_k_det,
            threads=args.threads,
            use_bf16=use_bf16,
        )
        print(f"[STAGE B2 ROUTING RESULT] {json.dumps(routing_eval)}", flush=True)

    b1b_cmd: list[str] = []
    if args.mode == "b1" and args.ckpt_b.strip() and args.ckpt_s.strip():
        b1b_dir = out_dir / "stage_b1b_free_ppo"
        b1b_cmd = build_stage_b1b_ppo_cmd(
            b1a_ckpt=best_ckpt_path,
            ckpt_b=args.ckpt_b,
            ckpt_s=args.ckpt_s,
            run_dir=b1b_dir,
            maps=args.eval_maps,
            total_decisions=args.b1b_decisions,
            threads=args.threads,
            mmd_coef_start=args.b1b_mmd_coef_start,
            mmd_coef_end=args.b1b_mmd_coef_end,
            kl_cov_coef=args.b1b_kl_cov_coef,
            kl_cov_frac=args.b1b_kl_cov_frac,
            clip_eps_high=args.b1b_clip_eps_high,
        )
        print(f"\n[STAGE B1b FREE PPO CMD]\n  {' '.join(b1b_cmd)}", flush=True)
        if args.launch_b1b:
            subprocess.run(b1b_cmd, check=True)

    summary = {
        "stage": f"track4_stage_b_{args.mode}",
        "mode": args.mode,
        "init_from": str(args.init_from),
        "best_ckpt": str(best_ckpt_path),
        "final_ckpt": str(final_ckpt_path),
        "best_kl": round(best_val_kl, 5),
        "history": history,
        "b2_policy_only_routing_eval": routing_eval,
        "b1b_ppo_cmd": b1b_cmd,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    summary_path = out_dir / f"stage_b_{args.mode}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[STAGE B COMPLETE] saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
