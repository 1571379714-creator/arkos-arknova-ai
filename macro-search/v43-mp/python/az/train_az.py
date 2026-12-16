#!/usr/bin/env python3
"""Phase 3 Single-GPU Time-Sliced Macro-Aware Gumbel AlphaZero Trainer (`train_az.py`).

Features:
  - 2x-Pipelined `GumbelBatchPool` (constant B=512 x 2 = 1,024 concurrent envs, ~45k-55k evals/s)
  - Pure-Rust compact ring `ReplayBuffer` (~5.5 KB/sample -> 350k samples ~1.9 GB RAM)
  - De-privileged HL-Gauss `ArkNovaAZNet` + EMA shadow weights + AdamW cosine schedule + bf16 autocast
  - Strict single-variable ablation toggles: `--use-aux-heads`, `--encoder-version 17|18`, `--turn-sims 64|96`
  - LIVE out-of-sample turn-bucketed (`T<=12 / 13-24 / >=25`) Brier / ECE / VP MAE
  - Periodic `N=100` symmetric paired-deal eval vs `ema_286M.pt` (Greedy & optional Endgame)
  - Polite chunk-level `.coop_locks/gpu_heavy.lock` + `/proc/meminfo` RAM guardrail (`RESOURCE_COOP.md`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path("/root/arknova-rs")
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from python.az.eval_h2h import (
    eval_head_to_head,
    eval_live_calibration,
    eval_vs_endgame_anchor,
    format_h2h_line,
    load_anchor_net,
)
from python.az.losses import compute_az_loss
from python.az.model_az import (
    AZ_POL_KEYS,
    AZ_TRAIN_KEYS,
    ArkNovaAZNet,
    ModelEMA,
    az_to_tensors,
    configure_rocm_sdpa,
    load_az_checkpoint,
    load_ema286_backbone,
    save_az_checkpoint,
)
from python.gpu_lock import gpu_heavy_lock

configure_rocm_sdpa()


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr * float(pg.get("lr_mult", 1.0))


def cosine_lr(step: int, warmup: int, max_steps: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, max_steps - warmup)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


class PipelinedSelfPlay:
    """2x double-buffered `GumbelBatchPool` overlapping Rust CPU tree-step+encode with RX 9070 GPU."""

    def __init__(
        self,
        *,
        batch_size: int,
        base_seed: int,
        num_threads: int,
        turn_sims: int,
        fast_sims: int,
        build_sims: int,
        sub_sims: int,
        fast_sub_sims: int,
        full_search_prob: float,
        sub_search_prob_mult: float = 1.0,
        keep_fast_prob: float = 0.10,
        v18_housing: bool = False,
        use_world_value: bool = False,
        max_considered_actions: int = 8,
        c_visit: float = 50.0,
        c_scale: float = 0.1,
        q_rescale_floor: float = 0.25,
        full_gumbel_scale: float = 1.0,
        fast_gumbel_scale: float = 0.25,
        num_worlds: int = 1,
    ):
        self.batch_size = batch_size
        self.use_world_value = bool(use_world_value)
        self.pools = [
            arknova_rs.GumbelBatchPool(
                n_envs=batch_size,
                base_seed=base_seed + p * 7919,
                num_threads=num_threads,
                full_sims_strategic=turn_sims,
                fast_sims_strategic=fast_sims,
                full_sims_build=build_sims,
                sub_sims=sub_sims,
                fast_sims_sub=fast_sub_sims,
                full_search_prob=full_search_prob,
                sub_search_prob_mult=sub_search_prob_mult,
                max_considered_actions=max_considered_actions,
                c_visit=c_visit,
                c_scale=c_scale,
                q_rescale_floor=q_rescale_floor,
                full_gumbel_scale=full_gumbel_scale,
                fast_gumbel_scale=fast_gumbel_scale,
                use_privileged_value=use_world_value,
                num_worlds=num_worlds,
                record_samples=True,
                keep_fast_prob=keep_fast_prob,
                v18_housing=v18_housing,
            )
            for p in range(2)
        ]
        self.batches = [self.pools[0].collect_batch(), self.pools[1].collect_batch()]
        self.cur_idx = 0

    def _launch_gpu(self, net: ArkNovaAZNet, batch_dict: dict, device: torch.device, use_bf16: bool):
        pk = int(batch_dict.pop("pack_len"))
        keys = AZ_TRAIN_KEYS if self.use_world_value else AZ_POL_KEYS
        tbatch = az_to_tensors(batch_dict, device, pin=(device.type == "cuda"), keys=keys)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                logits, vals = net.forward_search(tbatch, pack_len=pk, need_value=True)
        return logits, vals

    def step_chunk(
        self,
        net: ArkNovaAZNet,
        replay: arknova_rs.ReplayBuffer,
        device: torch.device,
        *,
        target_new_samples: int,
        max_batches: int,
        use_bf16: bool,
    ) -> dict[str, float]:
        """Run pipelined self-play until `>= target_new_samples` completed-game samples enter `replay`."""
        net.eval()
        t0 = time.perf_counter()
        ev0 = sum(p.stats()["total_evals"] for p in self.pools)
        g0 = sum(p.stats()["total_games"] for p in self.pools)
        added = 0
        n_batches = 0

        cur_gpu = self._launch_gpu(net, self.batches[self.cur_idx], device, use_bf16)
        while added < target_new_samples and n_batches < max_batches:
            nxt_idx = 1 - self.cur_idx
            nxt_gpu = self._launch_gpu(net, self.batches[nxt_idx], device, use_bf16)
            l_np = np.ascontiguousarray(cur_gpu[0].float().cpu().numpy(), dtype=np.float32)
            v_np = np.ascontiguousarray(cur_gpu[1].reshape(-1).float().cpu().numpy(), dtype=np.float32)
            self.pools[self.cur_idx].submit_evals(l_np, v_np)
            added += replay.push_from_pool(self.pools[self.cur_idx])
            self.batches[self.cur_idx] = self.pools[self.cur_idx].collect_batch()
            cur_gpu = nxt_gpu
            self.cur_idx = nxt_idx
            n_batches += 1
            if n_batches % 150 == 0 and device.type == "cuda":
                torch.cuda.synchronize(device)
            if n_batches % 500 == 0:
                dt_now = max(1e-6, time.perf_counter() - t0)
                ev_now = sum(p.stats()["total_evals"] for p in self.pools) - ev0
                g_now = sum(p.stats()["total_games"] for p in self.pools) - g0
                print(
                    f"    [sp progress] batches={n_batches} ev={ev_now:,} ({ev_now/dt_now:,.0f} ev/s) "
                    f"games={g_now} added={added:,}/{target_new_samples:,}",
                    flush=True,
                )

        # Drain final in-flight batch cleanly so both `self.batches` stay primed!
        l_np = np.ascontiguousarray(cur_gpu[0].float().cpu().numpy(), dtype=np.float32)
        v_np = np.ascontiguousarray(cur_gpu[1].reshape(-1).float().cpu().numpy(), dtype=np.float32)
        self.pools[self.cur_idx].submit_evals(l_np, v_np)
        added += replay.push_from_pool(self.pools[self.cur_idx])
        self.batches[self.cur_idx] = self.pools[self.cur_idx].collect_batch()
        self.cur_idx = 1 - self.cur_idx
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        dt = max(1e-6, time.perf_counter() - t0)
        ev1 = sum(p.stats()["total_evals"] for p in self.pools)
        g1 = sum(p.stats()["total_games"] for p in self.pools)
        return {
            "sp_s": dt,
            "sp_evals": ev1 - ev0,
            "sp_evals_s": (ev1 - ev0) / dt,
            "sp_games": g1 - g0,
            "sp_added": added,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bf16", action="store_true", default=True)
    # Single-variable ablation switches
    ap.add_argument("--use-aux-heads", action="store_true", default=False)
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--encoder-version", type=int, default=17, choices=[17, 18])
    ap.add_argument("--turn-sims", type=int, default=64)
    ap.add_argument("--fast-sims", type=int, default=12)
    ap.add_argument("--build-sims", type=int, default=24)
    ap.add_argument("--sub-sims", type=int, default=12)
    ap.add_argument("--fast-sub-sims", type=int, default=8)
    ap.add_argument("--full-search-prob", type=float, default=0.20)
    ap.add_argument("--sub-search-prob-mult", type=float, default=1.0, help="Multiplier on full_search_prob for non-strategic/non-build sub-frames")
    ap.add_argument("--kl-anchor-weight", type=float, default=0.0, help="Forward KL(ema_286M || pi_theta) anchor weight to prevent forgetting & turn entropy drift")
    ap.add_argument("--skip-draft-pol-loss", action="store_true", default=False, help="Skip noisy Turn-0 action_draft/setup_keep Gumbel policy loss (preserve 286M openings)")
    ap.add_argument("--keep-fast-prob", type=float, default=0.10)
    ap.add_argument("--use-world-value", action="store_true", default=False)
    ap.add_argument("--backbone-style", type=str, default="silu_ln", choices=["silu_ln", "relu_v17"])
    ap.add_argument("--val-dropout", type=float, default=0.0)
    ap.add_argument("--obs-trunk-full", action="store_true", default=False, help="Warm-start full de-privileged obs_value_trunk from ema_286M value_trunk[:state_in]")
    ap.add_argument("--wdl-label-smoothing", type=float, default=0.05)
    ap.add_argument("--init-from-ema286", type=str, default="", help="Optional path to ema_286M.pt for backbone init")
    ap.add_argument("--freeze-policy-samples", type=int, default=0, help="Warmup HL-Gauss value heads with policy frozen for N samples")
    ap.add_argument("--margin-range", type=float, default=60.0)
    ap.add_argument("--max-considered-actions", type=int, default=8)
    ap.add_argument("--q-rescale-floor", type=float, default=0.25)
    ap.add_argument("--full-gumbel-scale", type=float, default=1.0)
    ap.add_argument("--fast-gumbel-scale", type=float, default=0.25)
    ap.add_argument("--num-worlds", type=int, default=1, help="Synchronized zero-leak parallel worlds per full search")
    ap.add_argument("--c-visit", type=float, default=50.0)
    ap.add_argument("--c-scale", type=float, default=0.1)
    # Compute & batching budget
    ap.add_argument("--sp-batch", type=int, default=512, help="Per-pool envs (2x-pipelined = 2*sp-batch)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--replay-cap", type=int, default=220000)
    ap.add_argument("--min-replay", type=int, default=32768)
    ap.add_argument("--chunk-samples", type=int, default=8192)
    ap.add_argument("--train-batch", type=int, default=512)
    ap.add_argument("--replay-ratio", type=float, default=1.2, help="Target sample reuse ratio on kept states")
    ap.add_argument("--max-samples", type=int, default=1_000_000, help="Stop after N kept self-play samples")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Optional wall-clock cap (0 = disabled)")
    # Optimization
    ap.add_argument("--lr-max", type=float, default=6e-4)
    ap.add_argument("--lr-min", type=float, default=1e-4)
    ap.add_argument("--val-lr-mult", type=float, default=0.35, help="Separate LR multiplier for new HL-Gauss heads")
    ap.add_argument("--val-trunk-lr-mult", type=float, default=0.15, help="Ultra-gentle LR mult for pretrained value_trunk in Phase B")
    ap.add_argument("--phase-a-lr", type=float, default=3e-4, help="LR for fresh HL-Gauss heads during Phase-A warmup")
    ap.add_argument("--pol-weight", type=float, default=2.5)
    ap.add_argument("--wdl-weight", type=float, default=0.4)
    ap.add_argument("--margin-weight", type=float, default=0.2)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--pol-weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    # Evaluation & Checkpointing
    ap.add_argument("--eval-every-samples", type=int, default=100_000)
    ap.add_argument("--eval-deals", type=int, default=100)
    ap.add_argument("--eval-gumbel-sims", type=int, default=0, help="Also eval AZ with Gumbel sims if > 0")
    ap.add_argument("--eval-endgame", action="store_true", default=False)
    ap.add_argument("--eval-endgame-wr-thresh", type=float, default=0.45)
    ap.add_argument("--sp-use-online", action="store_true", default=False, help="Use latest online weights (not lagging EMA) for self-play")
    ap.add_argument("--reset-optim", action="store_true", default=False, help="Reset optimizer & LR step when resuming into an extended phase")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"

    def _make_optimizer(m: ArkNovaAZNet) -> torch.optim.Optimizer:
        is_pretrained_bb = bool(args.init_from_ema286) or (bool(args.resume) and m.backbone_style == "relu_v17")
        obs_full = bool(m.cfg.get("obs_trunk_full", False)) and is_pretrained_bb
        val_trunk_prefixes = (
            ("value_trunk.", "priv_kind.", "priv_position.", "priv_norm.", "obs_value_trunk.")
            if obs_full
            else ("value_trunk.", "priv_kind.", "priv_position.", "priv_norm.")
        )
        new_head_prefixes = (
            ("wdl_head.", "margin_head.", "obs_wdl_head.", "obs_margin_head.", "aux_scalars.", "aux_binary.")
            if obs_full
            else ("wdl_head.", "margin_head.", "obs_value_trunk.", "obs_wdl_head.", "obs_margin_head.", "aux_scalars.", "aux_binary.")
        )
        pol_params, val_trunk_params, new_head_params = [], [], []
        for name, p in m.named_parameters():
            if any(name.startswith(pref) for pref in new_head_prefixes):
                new_head_params.append(p)
            elif any(name.startswith(pref) for pref in val_trunk_prefixes):
                val_trunk_params.append(p)
            else:
                pol_params.append(p)
        vt_mult = args.val_trunk_lr_mult if is_pretrained_bb else args.val_lr_mult
        print(
            f"[OPT GROUPS] pretrained={is_pretrained_bb} obs_full={obs_full} | "
            f"pol={sum(p.numel() for p in pol_params):,} @ {args.lr_max:.1e} | "
            f"vt={sum(p.numel() for p in val_trunk_params):,} @ {args.lr_max*vt_mult:.1e} | "
            f"heads={sum(p.numel() for p in new_head_params):,} @ {args.lr_max*args.val_lr_mult:.1e}",
            flush=True,
        )
        return torch.optim.AdamW(
            [
                {"params": pol_params, "lr": args.lr_max, "lr_mult": 1.0, "weight_decay": args.pol_weight_decay},
                {"params": val_trunk_params, "lr": args.lr_max * vt_mult, "lr_mult": vt_mult, "weight_decay": args.weight_decay},
                {"params": new_head_params, "lr": args.lr_max * args.val_lr_mult, "lr_mult": args.val_lr_mult, "weight_decay": args.weight_decay},
            ]
        )

    # Build or resume network
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model = ArkNovaAZNet(**ckpt["cfg"]).to(device)
        if args.reset_optim and "ema" in ckpt:
            model.load_state_dict(ckpt["ema"])
            ema = ModelEMA(model, decay=args.ema_decay)
            ema.ema.load_state_dict(ckpt["ema"])
            ema.updates = int(ckpt.get("ema_updates", 0))
            print("[RESUME] Initialized BOTH online & EMA weights from smooth ckpt['ema']!", flush=True)
        else:
            model.load_state_dict(ckpt["model"])
            ema = ModelEMA(model, decay=args.ema_decay)
            if "ema" in ckpt:
                ema.ema.load_state_dict(ckpt["ema"])
                ema.updates = int(ckpt.get("ema_updates", 0))
        optimizer = _make_optimizer(model)
        if "optimizer" in ckpt and not args.reset_optim:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except ValueError:
                print("[RESUME] Optimizer param group layout changed; starting fresh AdamW state.")
        meta = ckpt.get("meta", {})
        grad_step = 0 if args.reset_optim else int(meta.get("grad_step", 0))
        total_samples_prev = int(meta.get("total_samples", 0))
        print(f"[RESUME] Loaded {args.resume} at grad_step={grad_step} (reset_optim={args.reset_optim}), total_samples={total_samples_prev}")
    else:
        m_range = float(args.margin_range)
        m_bins = int(round(m_range)) + 1
        model = ArkNovaAZNet(
            use_aux_heads=args.use_aux_heads,
            encoder_version=args.encoder_version,
            use_world_value=args.use_world_value,
            backbone_style=args.backbone_style,
            val_dropout=args.val_dropout,
            obs_trunk_full=args.obs_trunk_full,
            margin_bins=m_bins,
            margin_min=-m_range,
            margin_max=m_range,
        ).to(device)
        if args.init_from_ema286:
            info = load_ema286_backbone(model, args.init_from_ema286, load_value_trunk=args.use_world_value)
            print(f"[INIT BACKBONE] Loaded ema_286M backbone from {args.init_from_ema286}: {info}", flush=True)
        ema = ModelEMA(model, decay=args.ema_decay)
        optimizer = _make_optimizer(model)
        grad_step = 0
        total_samples_prev = 0

    use_v18 = model.encoder_version >= 18
    use_wv = bool(getattr(model, "use_world_value", False))
    tr_keys = AZ_TRAIN_KEYS if use_wv else AZ_POL_KEYS
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[AZ INIT] params={n_params:,} | aux={model.use_aux_heads} | enc=v{model.encoder_version} | "
        f"sims={args.turn_sims}/{args.fast_sims} build={args.build_sims} sub={args.sub_sims}/{args.fast_sub_sims} | "
        f"lr={args.lr_max} val_mult={args.val_lr_mult} pol_w={args.pol_weight} rr={args.replay_ratio} | "
        f"MemAvail={mem_available_gib():.2f} GiB"
    )

    # Load frozen anchor `ema_286M.pt` on CPU (moved to GPU only during eval to save VRAM!)
    anchor_net = load_anchor_net(device if args.kl_anchor_weight > 0.0 else torch.device("cpu"))
    from arknova.rl import encode as _enc_mod
    _DRAFT_CTX_IDS = (_enc_mod.WORD_INDEX["action_draft"], _enc_mod.WORD_INDEX["setup_keep"])
    _ANC_POL_KEYS = ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "option_words", "option_cards", "option_slots", "option_numbers", "option_cell_ids", "owner")

    replay = arknova_rs.ReplayBuffer(capacity=args.replay_cap, num_threads=args.threads)
    sp = PipelinedSelfPlay(
        batch_size=args.sp_batch,
        base_seed=args.seed * 100003 + 17,
        num_threads=args.threads,
        turn_sims=args.turn_sims,
        fast_sims=args.fast_sims,
        build_sims=args.build_sims,
        sub_sims=args.sub_sims,
        fast_sub_sims=args.fast_sub_sims,
        full_search_prob=args.full_search_prob,
        sub_search_prob_mult=args.sub_search_prob_mult,
        keep_fast_prob=args.keep_fast_prob,
        v18_housing=use_v18,
        use_world_value=use_wv,
        max_considered_actions=args.max_considered_actions,
        c_visit=args.c_visit,
        c_scale=args.c_scale,
        q_rescale_floor=args.q_rescale_floor,
        full_gumbel_scale=args.full_gumbel_scale,
        fast_gumbel_scale=args.fast_gumbel_scale,
        num_worlds=args.num_worlds,
    )

    rem_samples = max(1, args.max_samples - total_samples_prev)
    est_max_grad_steps = int(rem_samples * args.replay_ratio / args.train_batch)
    t_start = time.perf_counter()
    next_eval_samples = total_samples_prev + args.eval_every_samples
    best_score = (-1.0, -9999.0)
    best_gumbel_score = (-1.0, -9999.0)
    best_combo_score = (-1.0, -9999.0)
    cycle = 0
    sample_rng_seed = args.seed * 999983 + 1
    in_phase_a = args.freeze_policy_samples > 0 and total_samples_prev < args.freeze_policy_samples
    phase_b_step = 0

    while True:
        cycle += 1
        cur_samples = total_samples_prev + replay.total_pushed()
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        if cur_samples >= args.max_samples:
            print(f"[DONE] Reached max_samples={cur_samples:,} >= {args.max_samples:,}")
            break
        if args.max_minutes > 0 and elapsed_min >= args.max_minutes:
            print(f"[DONE] Reached max_minutes={elapsed_min:.1f} >= {args.max_minutes:.1f}")
            break

        mem_gib = mem_available_gib()
        if mem_gib < 3.0:
            print(f"[WARN] MemAvailable={mem_gib:.2f} GiB < 3.0 GiB! Saving checkpoint & pausing cleanly.")
            break

        lock_desc = (
            f"Phase3 AZ ({run_dir.name}) cycle={cycle} samples={cur_samples:,}/{args.max_samples:,} "
            f"aux={args.use_aux_heads} v{args.encoder_version}"
        )
        lock_cm = gpu_heavy_lock(lock_desc, vram_est_gb=3.5) if is_cuda else None

        def _run_cycle():
            nonlocal grad_step, next_eval_samples, best_score, best_gumbel_score, best_combo_score, sample_rng_seed, optimizer, in_phase_a, phase_b_step

            # 1. Self-play chunk (online weights for fast flywheel or EMA for low variance)
            sp_net = model if args.sp_use_online else ema.ema
            need_sp = max(args.chunk_samples, args.min_replay - len(replay)) if len(replay) < args.min_replay else args.chunk_samples
            sp_info = sp.step_chunk(
                sp_net,
                replay,
                device,
                target_new_samples=need_sp,
                max_batches=12000,
                use_bf16=args.bf16,
            )
            cur_tot = total_samples_prev + replay.total_pushed()

            # 2. LIVE out-of-sample calibration BEFORE training on newly added games!
            cal_metrics = None
            cal_world = None
            if sp_info["sp_added"] >= 512 and (cycle == 1 or cycle % 5 == 0 or cur_tot >= next_eval_samples):
                recent = replay.encode_recent(min(4096, sp_info["sp_added"]), privileged=use_wv, v18_housing=use_v18)
                cal_metrics = eval_live_calibration(ema.ema, recent, device, use_bf16=args.bf16, obs_only=True)
                cal_world = eval_live_calibration(ema.ema, recent, device, use_bf16=args.bf16, obs_only=False) if use_wv else None

            # 3. Training steps (maintaining replay_ratio = 2.0..3.0x)
            n_grad = max(1, int(round(sp_info["sp_added"] * args.replay_ratio / args.train_batch)))
            if len(replay) < args.min_replay:
                n_grad = 0

            model.train()
            t_tr0 = time.perf_counter()
            loss_acc: dict[str, float] = {}
            freeze_pol = args.freeze_policy_samples > 0 and cur_tot < args.freeze_policy_samples
            if in_phase_a and not freeze_pol:
                # Clean Phase A -> Phase B transition: save Phase-A checkpoint & reset AdamW cleanly!
                save_az_checkpoint(
                    run_dir / "phase_a.pt",
                    model,
                    ema,
                    optimizer,
                    {"grad_step": grad_step, "total_samples": cur_tot},
                )
                optimizer = _make_optimizer(model)
                in_phase_a = False
                phase_b_step = 0
                print(
                    f"[PHASE A -> B] Saved phase_a.pt at samples={cur_tot:,}; reset AdamW cleanly for Phase B "
                    f"(pol_lr={args.lr_max}, vt_lr={args.lr_max*args.val_trunk_lr_mult:.1e}, head_lr={args.lr_max*args.val_lr_mult:.1e})!",
                    flush=True,
                )
            for _ in range(n_grad):
                if freeze_pol:
                    # Phase A: train ONLY fresh HL-Gauss heads (group 2); freeze pretrained encoder, policy, AND value_trunk!
                    optimizer.param_groups[0]["lr"] = 0.0
                    optimizer.param_groups[1]["lr"] = 0.0
                    optimizer.param_groups[2]["lr"] = args.phase_a_lr
                else:
                    lr = cosine_lr(phase_b_step, args.warmup_steps, est_max_grad_steps, args.lr_max, args.lr_min)
                    set_lr(optimizer, lr)
                    phase_b_step += 1
                sample_rng_seed += 1
                raw_b = replay.sample_batch(args.train_batch, sample_rng_seed, privileged=use_wv, v18_housing=use_v18)
                pk = int(raw_b.pop("pack_len"))
                tb = az_to_tensors(raw_b, device, pin=is_cuda, keys=tr_keys)

                optimizer.zero_grad(set_to_none=True)
                anc_lp = None
                if (not freeze_pol) and args.kl_anchor_weight > 0.0:
                    from python.az.model_az import log_probabilities as _logp_fn
                    from arknova.rl import model as _anc_M
                    b17 = {k: raw_b[k] for k in _ANC_POL_KEYS}
                    if use_v18:
                        b17["maps_dyn"] = np.ascontiguousarray(raw_b["maps_dyn"][:, :, :, :11])
                        b17["set_extras"] = np.ascontiguousarray(raw_b["set_extras"][:, :, :4])
                    tb_anc = _anc_M.to_tensors(b17, device, non_blocking=is_cuda, pin_memory=False, with_owner=True, keys=_ANC_POL_KEYS)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(args.bf16 and is_cuda)):
                        al, _, _, _ = anchor_net.forward_with_aux(tb_anc, need_value=False, pack_len=pk, branchless_build=True)
                    anc_lp = _logp_fn(al.float(), tb_anc["owner"], int(raw_b["scalars"].shape[0])).detach()
                pol_sm = None
                if args.skip_draft_pol_loss:
                    ctx0_np = raw_b["context"][:, 0]
                    keep_m = (ctx0_np != _DRAFT_CTX_IDS[0]) & (ctx0_np != _DRAFT_CTX_IDS[1])
                    pol_sm = torch.from_numpy(keep_m.astype(np.float32)).to(device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(args.bf16 and is_cuda)):
                    outs = model.forward_train(tb, pack_len=pk)
                    loss, st = compute_az_loss(
                        outs,
                        raw_b,
                        device,
                        use_aux_heads=model.use_aux_heads,
                        pol_weight=(0.0 if freeze_pol else args.pol_weight),
                        wdl_weight=args.wdl_weight,
                        margin_weight=args.margin_weight,
                        aux_weight=args.aux_weight,
                        wdl_label_smoothing=args.wdl_label_smoothing,
                        margin_min=model.margin_min,
                        margin_max=model.margin_max,
                        anchor_logp=anc_lp,
                        kl_anchor_weight=(0.0 if freeze_pol else args.kl_anchor_weight),
                        pol_state_mask=pol_sm,
                    )
                assert torch.isfinite(loss), f"Non-finite loss at grad_step={grad_step}: {st}"
                loss.backward()
                g_act = float(model.action_cat[-1].weight.grad.norm().item()) if model.action_cat[-1].weight.grad is not None else 0.0
                g_pol = float(model.policy[-1].weight.grad.norm().item()) if model.policy[-1].weight.grad is not None else 0.0
                g_wdl = float(model.wdl_head[-1].weight.grad.norm().item()) if model.wdl_head[-1].weight.grad is not None else 0.0
                st["g_act"] = g_act
                st["g_pol"] = g_pol
                st["g_wdl"] = g_wdl
                if freeze_pol:
                    for g_idx in (0, 1):
                        for p_f in optimizer.param_groups[g_idx]["params"]:
                            p_f.grad = None
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)
                grad_step += 1
                for k, v in st.items():
                    loss_acc[k] = loss_acc.get(k, 0.0) + v

            if is_cuda:
                torch.cuda.synchronize(device)
            t_tr = time.perf_counter() - t_tr0
            if n_grad > 0:
                for k in loss_acc:
                    loss_acc[k] /= n_grad

            rec = {
                "cycle": cycle,
                "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "total_samples": cur_tot,
                "replay_len": len(replay),
                "grad_step": grad_step,
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "sp_evals_s": round(sp_info["sp_evals_s"], 0),
                "sp_games": sp_info["sp_games"],
                "sp_added": sp_info["sp_added"],
                "tr_steps": n_grad,
                "tr_s": round(t_tr, 2),
                "mem_avail_gib": round(mem_available_gib(), 2),
                "losses": {k: round(v, 4) for k, v in loss_acc.items()},
            }
            if cal_metrics is not None:
                rec["live_cal"] = cal_metrics
            if cal_world is not None:
                rec["live_cal_world"] = cal_world

            print(
                f"[C{cycle:03d} | {rec['elapsed_min']:5.1f}m] samples={cur_tot:9,d} buf={len(replay):6,d} "
                f"gstep={grad_step:6,d} | sp={sp_info['sp_evals_s']:6,.0f} ev/s (+{sp_info['sp_added']:5d}, {sp_info['sp_games']:3d}g) | "
                f"tr={n_grad:3d}st/{t_tr:.1f}s "
                f"pol={loss_acc.get('loss_pol',0):.3f} wdl={loss_acc.get('loss_wdl',0):.3f} "
                f"mgn={loss_acc.get('loss_margin',0):.3f} aux={loss_acc.get('loss_aux',0):.3f} "
                f"ent={loss_acc.get('pol_ent',0):.2f}->{loss_acc.get('tgt_ent',0):.2f} "
                f"g(p/a/v)={loss_acc.get('g_pol',0):.2f}/{loss_acc.get('g_act',0):.2f}/{loss_acc.get('g_wdl',0):.2f} | "
                f"mem={rec['mem_avail_gib']:.1f}G",
                flush=True,
            )
            if cal_metrics is not None:
                c12 = cal_metrics["T<=12"]
                c24 = cal_metrics["T13-24"]
                c25 = cal_metrics["T>=25"]
                print(
                    f"    LIVE V_obs  | T<=12: brier={c12['brier']:.4f} ece={c12['ece']:.3f} mae={c12['vp_mae']:.1f} | "
                    f"T13-24: brier={c24['brier']:.4f} ece={c24['ece']:.3f} mae={c24['vp_mae']:.1f} | "
                    f"T>=25: brier={c25['brier']:.4f} ece={c25['ece']:.3f} mae={c25['vp_mae']:.1f}",
                    flush=True,
                )
                if cal_world is not None:
                    w12, w24, w25 = cal_world["T<=12"], cal_world["T13-24"], cal_world["T>=25"]
                    print(
                        f"    LIVE V_wrld | T<=12: brier={w12['brier']:.4f} ece={w12['ece']:.3f} mae={w12['vp_mae']:.1f} | "
                        f"T13-24: brier={w24['brier']:.4f} ece={w24['ece']:.3f} mae={w24['vp_mae']:.1f} | "
                        f"T>=25: brier={w25['brier']:.4f} ece={w25['ece']:.3f} mae={w25['vp_mae']:.1f}",
                        flush=True,
                    )

            # 4. Periodic N=100 symmetric paired-deal eval vs `ema_286M.pt`!
            if cur_tot >= next_eval_samples or cur_tot >= args.max_samples:
                next_eval_samples = cur_tot + args.eval_every_samples
                anchor_net.to(device)
                eval_gr = eval_head_to_head(
                    ema.ema,
                    anchor_net,
                    device,
                    n_deals=args.eval_deals,
                    a_sims=0,
                    b_sims=0,
                    use_bf16=args.bf16,
                    num_threads=args.threads,
                )
                print(format_h2h_line("EVAL AZ(Greedy) vs ema_286M(Greedy)", eval_gr), flush=True)
                rec["eval_greedy_vs_ema286"] = eval_gr

                if args.eval_gumbel_sims > 0:
                    eval_gm = eval_head_to_head(
                        ema.ema,
                        anchor_net,
                        device,
                        n_deals=args.eval_deals,
                        a_sims=args.eval_gumbel_sims,
                        a_build_sims=min(24, args.eval_gumbel_sims),
                        a_sub_sims=min(12, args.eval_gumbel_sims),
                        b_sims=0,
                        use_bf16=args.bf16,
                        num_threads=args.threads,
                    )
                    print(
                        format_h2h_line(f"EVAL AZ(Gumbel-{args.eval_gumbel_sims}) vs ema_286M(Greedy)", eval_gm),
                        flush=True,
                    )
                    rec["eval_gumbel_vs_ema286"] = eval_gm

                if is_cuda:
                    torch.cuda.empty_cache()
                if args.eval_endgame or eval_gr["win_rate"] >= args.eval_endgame_wr_thresh:
                    eval_eg = eval_vs_endgame_anchor(
                        ema.ema, anchor_net, device, n_deals=args.eval_deals, use_bf16=args.bf16
                    )
                    print(format_h2h_line("EVAL AZ(Greedy) vs RustEndgame(ema_286M)", eval_eg), flush=True)
                    rec["eval_greedy_vs_endgame286"] = eval_eg

                if args.kl_anchor_weight <= 0.0:
                    anchor_net.to("cpu")
                if is_cuda:
                    torch.cuda.empty_cache()

                meta_save = {
                    "grad_step": grad_step,
                    "total_samples": cur_tot,
                    "wr_greedy": eval_gr["win_rate"],
                    "vp_greedy": eval_gr["paired_vp"],
                }
                save_az_checkpoint(run_dir / "latest.pt", model, ema, optimizer, meta_save)
                cur_sc = (eval_gr["win_rate"], eval_gr["paired_vp"])
                if cur_sc > best_score:
                    best_score = cur_sc
                    save_az_checkpoint(run_dir / "best.pt", model, ema, optimizer, meta_save)
                if "eval_gumbel_vs_ema286" in rec:
                    egm = rec["eval_gumbel_vs_ema286"]
                    gm_sc = (egm["win_rate"], egm["paired_vp"])
                    if gm_sc > best_gumbel_score:
                        best_gumbel_score = gm_sc
                        meta_gm = {**meta_save, "wr_gumbel": egm["win_rate"], "vp_gumbel": egm["paired_vp"]}
                        save_az_checkpoint(run_dir / "best_gumbel.pt", model, ema, optimizer, meta_gm)
                    combo_sc = (0.5 * eval_gr["win_rate"] + 0.5 * egm["win_rate"], 0.5 * eval_gr["paired_vp"] + 0.5 * egm["paired_vp"])
                    if combo_sc > best_combo_score:
                        best_combo_score = combo_sc
                        meta_cb = {**meta_save, "wr_gumbel": egm["win_rate"], "vp_gumbel": egm["paired_vp"], "combo_wr": combo_sc[0]}
                        save_az_checkpoint(run_dir / "best_combo.pt", model, ema, optimizer, meta_cb)

            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if lock_cm is not None:
            with lock_cm:
                _run_cycle()
        else:
            _run_cycle()

    # Final checkpoint save
    save_az_checkpoint(
        run_dir / "final.pt",
        model,
        ema,
        optimizer,
        {"grad_step": grad_step, "total_samples": total_samples_prev + replay.total_pushed(), "best_wr": best_score[0], "best_vp": best_score[1]},
    )
    print(f"[FINISHED] Saved {run_dir / 'final.pt'} | best_wr_vs_ema286={best_score[0]*100:.2f}% best_vp={best_score[1]:+.2f}")


if __name__ == "__main__":
    main()
