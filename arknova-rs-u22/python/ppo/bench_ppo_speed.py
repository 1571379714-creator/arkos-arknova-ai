#!/usr/bin/env python3
"""M0 GPU Submodule Microbenchmark & Honest End-to-End PPO Throughput Auditor (`>= 40,000 dec/s`).

Modes:
  1. `--mode micro`: Measures exact `us/dec` on RX 9070 (bf16, ROCm math SDPA) for EVERY submodule
     of `FastArkNovaPPONet` (`card_embed`, `attn_blocks`, `pool_slices`, `encode_maps`, `policy_trunk`,
     `value_trunk`, `score_options`, `Gumbel sample`, `forward_train + backward + AdamW.step`),
     scanning `B_act in {512, 1024, 2048}` and `B_mb in {2048, 4096, 8192}`.
  2. `--mode e2e`: Runs the EXACT production `PipelinedPpoCollector + GpuRolloutBuffer + turn_gae +
     ppo_update + ModelEMA` loop against live `arknova_rs.PpoVecEnv` and reports HONEST end-to-end
     wall-clock `total_learner_decisions / total_wall_seconds` (target: `>= 40,000 dec/s`!).

Always enforces `.coop_locks/gpu_heavy.lock` and `MemAvailable >= 4.0 GiB`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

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

from arknova.rl import encode
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    compute_policy_surrogate,
    configure_rocm_sdpa,
    hl_gauss_ce_loss,
    sample_gumbel_max,
)
from python.ppo.train_ppo import PipelinedPpoCollector, mem_available_gib, ppo_update

configure_rocm_sdpa()


def _make_synthetic_packed_batch(
    b: int, avg_m: int, pack_len: int, device: torch.device, *, v18: bool = True
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    rng = np.random.default_rng(12345 + b)
    counts_np = rng.integers(max(2, avg_m - 6), avg_m + 7, size=b, dtype=np.int32)
    m = int(counts_np.sum())
    owner_np = np.repeat(np.arange(b, dtype=np.int32), counts_np)
    se_dim = 9 if v18 else 4
    cell_dim = 13 if v18 else 11

    # Realistic occupancy: ~75% of pack_len filled per row
    p_ids = torch.randint(1, 299, (b, pack_len), dtype=torch.int16, device=device)
    p_kind = torch.randint(0, 8, (b, pack_len), dtype=torch.uint8, device=device)
    tail = max(1, pack_len // 5)
    p_ids[:, -tail:] = 0
    p_kind[:, -tail:] = 8

    ctx = torch.zeros((b, 2), dtype=torch.int16, device=device)
    ctx[::5, 0] = encode.CTX_ACT_BUILD_ID
    ctx[1::5, 0] = encode.WORD_INDEX["turn"]

    opt_cells = torch.full((m, 5), encode.N_CELLS, dtype=torch.uint8, device=device)
    opt_cells[:, 0] = torch.randint(0, encode.N_CELLS, (m,), dtype=torch.uint8, device=device)
    opt_cells[::3, 1] = torch.randint(0, encode.N_CELLS, ((m + 2) // 3,), dtype=torch.uint8, device=device)

    batch = {
        "scalars": torch.randn((b, 493), dtype=torch.float32, device=device),
        "context": ctx,
        "packed_card_ids": p_ids,
        "packed_set_extras": torch.randn((b, pack_len, se_dim), dtype=torch.float16, device=device),
        "packed_slot_kind": p_kind,
        "maps_dyn": torch.randint(0, 4, (b, 2, encode.N_CELLS, cell_dim), dtype=torch.uint8, device=device),
        "maps_bid": torch.full((b, 2), 26, dtype=torch.int16, device=device),
        "priv_sets": torch.randint(0, 299, (b, 38), dtype=torch.int16, device=device),
        "priv_positions": torch.rand((b, 38, 1), dtype=torch.float32, device=device),
        "priv_scalars": torch.randn((b, 21), dtype=torch.float32, device=device),
        "option_words": torch.randint(0, 200, (m, 3), dtype=torch.int16, device=device),
        "option_cards": torch.randint(0, 299, (m, 5), dtype=torch.int16, device=device),
        "option_numbers": torch.randn((m, 15), dtype=torch.float32, device=device),
        "option_cell_ids": opt_cells,
        "option_packed_slots": torch.randint(0, pack_len + 1, (m, 5), dtype=torch.int16, device=device),
        "option_build_cat": torch.randint(0, 13, (m,), dtype=torch.uint8, device=device),
        "counts": torch.from_numpy(counts_np).to(device),
        "owner": torch.from_numpy(owner_np).to(device),
    }
    starts = np.cumsum(counts_np, dtype=np.int64) - counts_np
    chosen = torch.from_numpy(starts + (counts_np // 2)).to(device=device, dtype=torch.long)
    return batch, chosen


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_microbench(
    device: torch.device,
    *,
    avg_m: int = 13,
    pack_len: int = 48,
    iters: int = 40,
    warmup: int = 10,
    use_bf16: bool = True,
    use_obs_value: bool = False,
) -> None:
    is_cuda = device.type == "cuda"
    model = FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        privileged_value=True,
        use_obs_value=use_obs_value,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== M0 SUBMODULE MICROBENCH (params={n_params:,}, avg_m={avg_m}, pack_len={pack_len}, bf16={use_bf16}) ===",
        flush=True,
    )

    # 1. Rollout inference scan (forward_act + Gumbel-Max sample)
    model.eval()
    print("\n--- Rollout Inference (`forward_act(need_value=True)` + GPU Gumbel-Max) ---")
    best_roll_us = 1e9
    for b in (512, 1024, 2048):
        batch, _ = _make_synthetic_packed_batch(b, avg_m, pack_len, device)
        for _ in range(warmup):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                lp, vw, vm = model.forward_act(batch, pack_len=pack_len, need_value=True)
                sample_gumbel_max(lp, batch["owner"].long(), batch["counts"])
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                lp, vw, vm = model.forward_act(batch, pack_len=pack_len, need_value=True)
                sample_gumbel_max(lp, batch["owner"].long(), batch["counts"])
        _sync(device)
        dt = (time.perf_counter() - t0) / iters
        us_dec = (dt * 1e6) / b
        best_roll_us = min(best_roll_us, us_dec)
        print(f"  B_act={b:4d}: {dt*1e3:6.2f} ms/batch | {us_dec:5.2f} us/dec | {b/dt:9,.0f} dec/s", flush=True)

    # 2. Submodule breakdown at B=4096 (forward only, bf16)
    print("\n--- Forward Submodule Breakdown at B=4096 (bf16) ---")
    b_sub = 4096
    batch, chosen = _make_synthetic_packed_batch(b_sub, avg_m, pack_len, device)

    def _time_fn(name: str, fn) -> float:
        for _ in range(5):
            fn()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(25):
            fn()
        _sync(device)
        dt = (time.perf_counter() - t0) / 25
        us = (dt * 1e6) / b_sub
        print(f"  {name:24s}: {dt*1e3:6.2f} ms | {us:5.2f} us/dec", flush=True)
        return us

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        ad = torch.bfloat16 if (use_bf16 and is_cuda) else torch.float32
        cards = (model.card_id.weight.to(ad) + model.card_printed(model.card_features.to(ad)).to(ad)) * model._card_nonzero_mask.to(ad)
        p_ids = batch["packed_card_ids"].long()
        p_ext = batch["packed_set_extras"].to(ad)
        p_kind = batch["packed_slot_kind"].long()
        present = p_ids > 0
        pres_f = present.unsqueeze(-1).to(ad)
        tok = (torch.nn.functional.embedding(p_ids, cards) + model.card_context(p_ext).to(ad) + torch.nn.functional.embedding(p_kind, model.set_kind.weight.to(ad))) * pres_f

        def _set_enc():
            if model.set_blocks is not None:
                x = tok
                for blk in model.set_blocks:
                    x, _ = blk(x, present)
                return x * pres_f
            x0 = torch.cat([model.global_token.to(ad).expand(b_sub, -1, -1), tok], dim=1)
            valid_k = torch.cat([torch.ones((b_sub, 1), dtype=torch.bool, device=device), present], dim=1)
            for blk in model.attn_blocks:
                x0 = blk(x0, valid_k)
            return x0[:, 1:] * pres_f

        card_tok = _set_enc()
        _time_fn(f"1. set_enc ({model.set_encoder})", _set_enc)
        _time_fn("2. pool_packed_slices", lambda: model._pool_packed_slices(card_tok, p_kind))
        _time_fn(f"3. encode_maps ({model.hex_gnn_layers}L MixHop)", lambda: model._encode_maps(batch))
        cards2, ctok2, inputs, acells, pslots = model._encode_state(batch, pack_len=pack_len)
        _time_fn("4. policy_trunk", lambda: model.policy_trunk(inputs))
        _time_fn("5. value_trunk+HLGauss", lambda: model.val_head(model._encode_value_state(batch, cards2, inputs)))
        state = model.policy_trunk(inputs)
        _time_fn(
            "6. score_options+B2ent",
            lambda: model._score_options(batch, cards2, ctok2, state, acells, pslots, return_entropy=True),
        )

    # 3. Full PPO Training Step Scan (forward_train + HL-Gauss + B2 ent + backward + clip_grad + AdamW)
    print("\n--- Full PPO Training Pass (fwd + bwd + clip_grad + AdamW) ---")
    model.train()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for b_mb in (2048, 4096, 8192):
        batch, chosen = _make_synthetic_packed_batch(b_mb, avg_m, pack_len, device)
        old_lp = torch.full((b_mb,), -1.5, dtype=torch.float32, device=device)
        adv = torch.randn((b_mb,), dtype=torch.float32, device=device)
        ret_w = torch.empty((b_mb,), dtype=torch.float32, device=device).uniform_(-1.0, 1.0)
        ret_m = torch.empty((b_mb,), dtype=torch.float32, device=device).uniform_(-40.0, 40.0)
        td_v = torch.ones((b_mb,), dtype=torch.float32, device=device)

        def _train_step():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                out = model.forward_train(batch, pack_len=pack_len, compute_obs_value=use_obs_value)
            pol_l, _, _ = compute_policy_surrogate(out["logp"].index_select(0, chosen), old_lp, adv)
            vl = hl_gauss_ce_loss(out["val_logits"], ret_w, vmin=-1.2, vmax=1.2, edges=model.val_edges, mask=td_v)
            ml = hl_gauss_ce_loss(out["mgn_logits"], ret_m, vmin=-75.0, vmax=75.0, edges=model.mgn_edges, mask=td_v)
            loss = pol_l - 0.015 * out["entropy"].mean() + 0.5 * vl + 0.25 * ml
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        for _ in range(warmup):
            _train_step()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _train_step()
        _sync(device)
        dt = (time.perf_counter() - t0) / iters
        trn_us = (dt * 1e6) / b_mb
        est_e1 = 1e6 / (best_roll_us + trn_us + 0.5)
        est_e2 = 1e6 / (best_roll_us + 2.0 * trn_us + 0.5)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if is_cuda else 0.0
        print(
            f"  B_mb={b_mb:4d}: {dt*1e3:6.2f} ms/mb | {trn_us:5.2f} us/dec ({b_mb/dt:8,.0f} trn/s) | "
            f"Est E2E E=1: {est_e1:7,.0f} dec/s | E=2: {est_e2:7,.0f} dec/s | VRAM={peak_gb:.2f}GB",
            flush=True,
        )


def run_e2e_bench(
    device: torch.device,
    *,
    envs_per_pool: int,
    horizon: int,
    threads: int,
    epochs: int,
    minibatch_size: int,
    pool_fraction: float,
    warmup_updates: int,
    meas_updates: int,
    use_bf16: bool,
) -> None:
    is_cuda = device.type == "cuda"
    model = FastArkNovaPPONet(max_seats=2, encoder_version=18, privileged_value=True).to(device)
    ema = ModelEMA(model, decay=0.999)
    opp_net = FastArkNovaPPONet(max_seats=2, encoder_version=18, privileged_value=True).to(device).eval() if pool_fraction > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-4)
    rng = np.random.default_rng(777)

    max_steps = 2 * envs_per_pool * horizon
    rollout_buf = GpuRolloutBuffer(max_steps=max_steps, device=device, encoder_version=18, privileged=True)
    collector = PipelinedPpoCollector(
        envs_per_pool=envs_per_pool,
        base_seed=202612090,
        num_threads=threads,
        encoder_version=18,
        privileged=True,
        pool_fraction=pool_fraction,
        max_decisions=2500,
        device=device,
        init_pool_active=(pool_fraction > 0.0),
    )

    def _one_update():
        r = collector.collect_rollout(
            rollout_buf,
            model,
            opp_net,
            horizon=horizon,
            use_bf16=use_bf16,
            gamma=0.999,
            lam=0.97,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=False,
        )
        u = ppo_update(
            model,
            optimizer,
            rollout_buf,
            rng,
            epochs=epochs,
            minibatch_size=minibatch_size,
            surrogate="ppo",
            clip_eps=0.2,
            dual_clip=3.0,
            target_kl=0.0,
            ent_coef=0.015,
            build_ent_scale=0.15,
            upgrade_ent_mult=1.0,
            val_coef=0.5,
            mgn_coef=0.25,
            obs_val_coef=0.0,
            aux_coef=0.0,
            max_grad_norm=0.5,
            use_bf16=use_bf16,
        )
        ema.update(model)
        collector.drain_audits()
        return r, u

    print(
        f"\n=== M0 HONEST END-TO-END PPO BENCH (envs={2*envs_per_pool}x{horizon}={max_steps:,}, "
        f"T={threads}, ep={epochs}, mb={minibatch_size}, pool={pool_fraction}, buf={rollout_buf.vram_mb():.0f}MB) ===",
        flush=True,
    )
    for _ in range(warmup_updates):
        _one_update()
    _sync(device)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    tot_dec = 0
    tot_roll = tot_gae = tot_trn = 0.0
    t_wall0 = time.perf_counter()
    for _ in range(meas_updates):
        r, u = _one_update()
        tot_dec += int(r["n_decisions"])
        tot_roll += r["rollout_s"]
        tot_gae += r["gae_s"]
        tot_trn += u["train_s"]
    _sync(device)
    t_wall = time.perf_counter() - t_wall0
    e2e_decs = tot_dec / max(1e-6, t_wall)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if is_cuda else 0.0
    roll_us = (tot_roll * 1e6) / max(1, tot_dec)
    gae_us = (tot_gae * 1e6) / max(1, tot_dec)
    trn_us = (tot_trn * 1e6) / max(1, tot_dec)
    tot_us = (t_wall * 1e6) / max(1, tot_dec)
    other_us = max(0.0, tot_us - roll_us - gae_us - trn_us)

    status = "PASS (>= 40,000 dec/s)" if e2e_decs >= 40_000.0 else "NEEDS OPTIMIZATION (< 40,000 dec/s)"
    print(
        f"  Learner Decisions : {tot_dec:,} across {meas_updates} updates in {t_wall:.2f}s\n"
        f"  HONEST END-TO-END : {e2e_decs:,.0f} dec/s ({tot_us:.2f} us/dec) -> {status}\n"
        f"  Amdahl Breakdown  : rollout={roll_us:.2f}us | gae={gae_us:.2f}us | train={trn_us:.2f}us | ema/other={other_us:.2f}us\n"
        f"  Resources         : Peak VRAM={peak_gb:.2f} GB | MemAvailable={mem_available_gib():.2f} GiB",
        flush=True,
    )


def run_opt_ab(device: torch.device, *, b: int = 4096, avg_m: int = 13, pack_len: int = 48) -> None:
    """Measure exact fwd + bwd `us/dec` of candidate RX 9070 optimizations for Maps, Set-Attn & AdamW."""
    import math
    from torch import nn
    from torch.nn import functional as F

    is_cuda = device.type == "cuda"
    print(f"\n=== M0 RX 9070 OPTIMIZATION A/B (B={b}, avg_m={avg_m}, L={pack_len}, bf16) ===", flush=True)

    def _bench_fb(name: str, mod: nn.Module, fn, iters: int = 20, warmup: int = 5):
        mod.to(device).train()
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-4, eps=1e-5)
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                y = fn(mod)
            loss = y.float().square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                fn(mod)
        _sync(device)
        fwd_us = ((time.perf_counter() - t0) / iters) * 1e6 / b

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                y = fn(mod)
            loss = y.float().square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
        _sync(device)
        fb_us = ((time.perf_counter() - t0) / iters) * 1e6 / b
        print(f"  {name:36s}: fwd={fwd_us:5.2f} us/dec | fwd+bwd={fb_us:5.2f} us/dec", flush=True)

    # --- A. Map Encoder Candidates (HexGNN) ---
    dyn_u8 = torch.randint(0, 4, (b, 2, 58, 13), dtype=torch.uint8, device=device)
    bids = torch.full((b, 2), 26, dtype=torch.long, device=device)
    board_tbl = torch.from_numpy(encode.board_table()).to(device)
    adj = torch.from_numpy(encode.hex_adjacency()).to(device)
    eye = torch.eye(58, device=device, dtype=adj.dtype)
    adj2 = (adj @ adj).clamp(max=1.0)
    adj_mix = torch.cat([eye, adj, adj2], dim=0)  # [174, 58]

    class _HexBF16_2D(nn.Module):
        def __init__(self, d: int = 48, layers: int = 3, mixhop: bool = False, fixed_map0: bool = False):
            super().__init__()
            self.d = d
            self.mixhop = mixhop
            self.fixed_map0 = fixed_map0
            self.map_cell = nn.Linear(13 + 56, d)
            self.pos = nn.Parameter(torch.zeros(58, d))
            self.seat = nn.Embedding(2, d)
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            if mixhop:
                self.w_mix = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(layers)])
            else:
                self.w_both = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(layers)])

        def forward(self, dyn, b_ids):
            w = self.map_cell.weight
            ad = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else w.dtype
            dyn_f = dyn.to(ad)
            if self.fixed_map0:
                bp26 = (F.linear(board_tbl[26].to(ad), w[:, 13:].to(ad), self.map_cell.bias.to(ad)) + self.pos.to(ad))
                h = F.silu(F.linear(dyn_f, w[:, :13].to(ad)) + bp26.view(1, 1, 58, self.d) + self.seat.weight.to(ad).view(1, 2, 1, self.d))
            else:
                bp = (F.linear(board_tbl.to(ad), w[:, 13:].to(ad), self.map_cell.bias.to(ad)) + self.pos.to(ad).unsqueeze(0)).reshape(51, -1)
                lh = F.embedding(b_ids.reshape(-1), bp).view(dyn.shape[0], 2, 58, self.d)
                h = F.silu(F.linear(dyn_f, w[:, :13].to(ad)) + lh + self.seat.weight.to(ad).view(1, 2, 1, self.d))
            bs = dyn.shape[0]
            if self.mixhop:
                am = adj_mix.to(h.dtype)
                for w_m, nm in zip(self.w_mix, self.norms):
                    # Single giant 2D GEMM: [B*2*D, 58] @ [58, 174] -> [B, 2, 58, 3*D]!
                    ht = h.transpose(2, 3).reshape(bs * 2 * self.d, 58)
                    m3 = F.linear(ht, am).view(bs, 2, self.d, 3, 58).permute(0, 1, 4, 3, 2).reshape(bs, 2, 58, 3 * self.d)
                    h = h + F.silu(nm(w_m(m3)))
            else:
                a_m = adj.to(h.dtype)
                for w_b, nm in zip(self.w_both, self.norms):
                    ys, yn = w_b(h).chunk(2, dim=-1)
                    # Single giant 2D GEMM for neighbor aggregation!
                    yn_t = yn.transpose(2, 3).reshape(bs * 2 * self.d, 58)
                    neigh = F.linear(yn_t, a_m).view(bs, 2, self.d, 58).transpose(2, 3)
                    h = h + F.silu(nm(ys + neigh))
            return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)

    class _HexBF16_NoLN(nn.Module):
        """RMSNorm (zero mean-sub) + 2L MixHop (4-hop receptive field) + fused 2D GEMM."""
        def __init__(self, d: int = 64, layers: int = 2):
            super().__init__()
            self.d = d
            self.map_cell = nn.Linear(13 + 56, d)
            self.pos = nn.Parameter(torch.zeros(58, d))
            self.seat = nn.Embedding(2, d)
            self.w_mix = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(layers)])
            self.rms_w = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(layers)])

        def forward(self, dyn, b_ids):
            w = self.map_cell.weight
            ad = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else w.dtype
            dyn_f = dyn.to(ad)
            bp = (F.linear(board_tbl.to(ad), w[:, 13:].to(ad), self.map_cell.bias.to(ad)) + self.pos.to(ad).unsqueeze(0)).reshape(51, -1)
            lh = F.embedding(b_ids.reshape(-1), bp).view(dyn.shape[0], 2, 58, self.d)
            h = F.silu(F.linear(dyn_f, w[:, :13].to(ad)) + lh + self.seat.weight.to(ad).view(1, 2, 1, self.d))
            bs = dyn.shape[0]
            am = adj_mix.to(h.dtype)
            for w_m, rw in zip(self.w_mix, self.rms_w):
                ht = h.transpose(2, 3).reshape(bs * 2 * self.d, 58)
                m3 = F.linear(ht, am).view(bs, 2, self.d, 3, 58).permute(0, 1, 4, 3, 2).reshape(bs, 2, 58, 3 * self.d)
                h = h + F.silu(F.rms_norm(w_m(m3), (self.d,), rw))
            return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)

    print("\n--- A. HexGNN Map Encoder Candidates ---")
    _bench_fb("HexGNN 3L d=48 bf16+2D-GEMM", _HexBF16_2D(48, 3, False, False), lambda m: m(dyn_u8, bids))
    _bench_fb("HexGNN 3L d=48 bf16+2D+map0fast", _HexBF16_2D(48, 3, False, True), lambda m: m(dyn_u8, bids))
    _bench_fb("MixHop 2L d=48 (4-hop) bf16", _HexBF16_2D(48, 2, True, False), lambda m: m(dyn_u8, bids))
    _bench_fb("MixHop 2L d=64 (4-hop) RMSNorm", _HexBF16_NoLN(64, 2), lambda m: m(dyn_u8, bids))
    _bench_fb("MixHop 2L d=48 map0fast", _HexBF16_2D(48, 2, True, True), lambda m: m(dyn_u8, bids))

    # --- B. Card Set Encoder Candidates ---
    x_in = torch.randn((b, pack_len, 96), dtype=torch.bfloat16, device=device)
    present = torch.ones((b, pack_len), dtype=torch.bool, device=device)
    present[:, -8:] = False

    class _ISAB(nn.Module):
        """Set Transformer Induced Set Attention Block (Lee et al. ICML 2019), O(L*K) linear time."""
        def __init__(self, d: int = 96, h: int = 4, k: int = 8, layers: int = 2):
            super().__init__()
            self.d, self.h, self.dh, self.k = d, h, d // h, k
            self.scale = 1.0 / math.sqrt(self.dh)
            self.induce = nn.Parameter(torch.randn(1, k, d) * 0.02)
            self.layers = nn.ModuleList()
            for _ in range(layers):
                self.layers.append(nn.ModuleDict({
                    "nx1": nn.LayerNorm(d), "nz1": nn.LayerNorm(d),
                    "q1": nn.Linear(d, d), "kv1": nn.Linear(d, 2 * d), "o1": nn.Linear(d, d),
                    "nz2": nn.LayerNorm(d), "q2": nn.Linear(d, d), "kv2": nn.Linear(d, 2 * d), "o2": nn.Linear(d, d),
                    "nx2": nn.LayerNorm(d), "ff1": nn.Linear(d, 2 * d), "ff2": nn.Linear(2 * d, d),
                }))

        def forward(self, x, pres):
            bs, l_len, d = x.shape
            z = self.induce.to(x.dtype).expand(bs, -1, -1)
            for lyr in self.layers:
                # Step 1: Latents Z[K] attend to Cards X[L]
                q = lyr["q1"](lyr["nz1"](z)).view(bs, self.k, self.h, self.dh).transpose(1, 2)
                kv = lyr["kv1"](lyr["nx1"](x)).view(bs, l_len, 2, self.h, self.dh)
                k1, v1 = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
                sc = torch.matmul(q, k1.transpose(-2, -1)) * self.scale
                sc = sc.masked_fill(~pres[:, None, None, :], -1e4)
                z = z + lyr["o1"](torch.matmul(F.softmax(sc, dim=-1).to(v1.dtype), v1).transpose(1, 2).reshape(bs, self.k, d))
                # Step 2: Cards X[L] attend to Latents Z[K]
                q2 = lyr["q2"](lyr["nx1"](x)).view(bs, l_len, self.h, self.dh).transpose(1, 2)
                kv2 = lyr["kv2"](lyr["nz2"](z)).view(bs, self.k, 2, self.h, self.dh)
                k2, v2 = kv2[:, :, 0].transpose(1, 2), kv2[:, :, 1].transpose(1, 2)
                sc2 = torch.matmul(q2, k2.transpose(-2, -1)) * self.scale
                x = x + lyr["o2"](torch.matmul(F.softmax(sc2, dim=-1).to(v2.dtype), v2).transpose(1, 2).reshape(bs, l_len, d))
                x = x + lyr["ff2"](F.silu(lyr["ff1"](lyr["nx2"](x))))
            return x, z.mean(dim=1)

    class _MultiQuerySetFiLM(nn.Module):
        """Multi-Query Attention-Pooling + FiLM-Modulated Residual Set Mixer, O(L*K) pure 2D GEMMs!"""
        def __init__(self, d: int = 96, k: int = 12, layers: int = 2):
            super().__init__()
            self.d, self.k = d, k
            self.layers = nn.ModuleList()
            for _ in range(layers):
                self.layers.append(nn.ModuleDict({
                    "n1": nn.LayerNorm(d),
                    "q_score": nn.Linear(d, k),
                    "v_proj": nn.Linear(d, d),
                    "ctx_mlp": nn.Sequential(nn.Linear(k * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d)),
                    "ff1": nn.Linear(d, 2 * d),
                    "ff2": nn.Linear(2 * d, d),
                }))

        def forward(self, x, pres):
            bs, l_len, d = x.shape
            syn = None
            for lyr in self.layers:
                h = lyr["n1"](x)
                sc = lyr["q_score"](h).masked_fill(~pres.unsqueeze(-1), -1e4)  # [B, L, K]
                w = F.softmax(sc, dim=1).to(h.dtype)  # [B, L, K]
                v = lyr["v_proj"](h)
                syn = torch.bmm(w.transpose(1, 2), v)  # [B, K, D]
                gb = lyr["ctx_mlp"](syn.reshape(bs, self.k * d))  # [B, 2*D]
                gamma, beta = gb.chunk(2, dim=-1)
                h_mod = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
                x = x + lyr["ff2"](F.silu(lyr["ff1"](h_mod)))
            return x, syn.mean(dim=1)

    print("\n--- B. Card Set Encoder Candidates ---")
    _bench_fb("ISAB 2L d=96 h=4 K=8", _ISAB(96, 4, 8, 2), lambda m: m(x_in, present)[0])
    _bench_fb("MultiQuery Set-FiLM 2L d=96 K=12", _MultiQuerySetFiLM(96, 12, 2), lambda m: m(x_in, present)[0])
    _bench_fb("MultiQuery Set-FiLM 3L d=96 K=12", _MultiQuerySetFiLM(96, 12, 3), lambda m: m(x_in, present)[0])
    _bench_fb("MultiQuery Set-FiLM 2L d=128 K=12", _MultiQuerySetFiLM(128, 12, 2), lambda m: m(torch.randn((b, pack_len, 128), dtype=torch.bfloat16, device=device), present)[0])

    # --- C. Exact Breakdown of Full Train Step (fwd vs bwd vs clip vs AdamW) ---
    print("\n--- C. Current Model Training Step Phase Split (B=4096) ---")
    model = FastArkNovaPPONet(max_seats=2, encoder_version=18, privileged_value=True).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5)
    batch, chosen = _make_synthetic_packed_batch(b, avg_m, pack_len, device)
    old_lp = torch.full((b,), -1.5, device=device)
    adv = torch.randn((b,), device=device)
    rw = torch.empty((b,), device=device).uniform_(-1, 1)
    rm = torch.empty((b,), device=device).uniform_(-40, 40)
    td = torch.ones((b,), device=device)
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            out = model.forward_train(batch, pack_len=pack_len)
        l = compute_policy_surrogate(out["logp"].index_select(0, chosen), old_lp, adv)[0] - 0.015 * out["entropy"].mean() + 0.5 * hl_gauss_ce_loss(out["val_logits"], rw, vmin=-1.2, vmax=1.2, edges=model.val_edges, mask=td) + 0.25 * hl_gauss_ce_loss(out["mgn_logits"], rm, vmin=-75, vmax=75, edges=model.mgn_edges, mask=td)
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
    _sync(device)
    tf = tb = tc = ta = 0.0
    for _ in range(10):
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            out = model.forward_train(batch, pack_len=pack_len)
        l = compute_policy_surrogate(out["logp"].index_select(0, chosen), old_lp, adv)[0] - 0.015 * out["entropy"].mean() + 0.5 * hl_gauss_ce_loss(out["val_logits"], rw, vmin=-1.2, vmax=1.2, edges=model.val_edges, mask=td) + 0.25 * hl_gauss_ce_loss(out["mgn_logits"], rm, vmin=-75, vmax=75, edges=model.mgn_edges, mask=td)
        _sync(device); t1 = time.perf_counter()
        opt.zero_grad(set_to_none=True); l.backward()
        _sync(device); t2 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        _sync(device); t3 = time.perf_counter()
        opt.step()
        _sync(device); t4 = time.perf_counter()
        tf += t1 - t0; tb += t2 - t1; tc += t3 - t2; ta += t4 - t3
    scale = 1e6 / (10 * b)
    print(f"  fwd={tf*scale:.2f}us | bwd={tb*scale:.2f}us | clip={tc*scale:.2f}us | adamw={ta*scale:.2f}us | tot={(tf+tb+tc+ta)*scale:.2f}us", flush=True)


def run_bwd_xray(device: torch.device, *, b: int = 4096, avg_m: int = 13, pack_len: int = 48) -> None:
    """Exact per-submodule forward + backward X-ray on RX 9070 (bf16) to pinpoint the 62us backward spike."""
    from torch import nn
    from torch.nn import functional as F

    is_cuda = device.type == "cuda"
    print(f"\n=== RX 9070 BACKWARD X-RAY (B={b}, avg_m={avg_m}, L={pack_len}, bf16) ===", flush=True)

    def _xray(name: str, fn_build, iters: int = 12, warmup: int = 3):
        fn_fwd = fn_build()
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                y = fn_fwd()
            y.float().square().mean().backward()
        _sync(device)
        t_f = t_b = 0.0
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                y = fn_fwd()
            loss = y.float().square().mean()
            _sync(device); t1 = time.perf_counter()
            loss.backward()
            _sync(device); t2 = time.perf_counter()
            t_f += t1 - t0
            t_b += t2 - t1
        sc = 1e6 / (iters * b)
        print(f"  {name:38s}: fwd={t_f*sc:5.2f}us | bwd={t_b*sc:6.2f}us | tot={(t_f+t_b)*sc:6.2f}us", flush=True)

    # 1. Primitive Norm & Conv1d vs Linear backward tests on [B*2, 48, 58] / [B, 48, 96]
    print("\n--- 1. Primitive Op Backward X-Ray (ROCm 7.2.1 bf16) ---")
    def _mk_rmsnorm():
        w = nn.Parameter(torch.ones(96, device=device))
        x = torch.randn((b, pack_len, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        return lambda: F.rms_norm(x, (96,), w.to(x.dtype), 1e-5)

    def _mk_layernorm():
        ln = nn.LayerNorm(96).to(device)
        x = torch.randn((b, pack_len, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        return lambda: ln(x)

    def _mk_groupnorm():
        w = nn.Parameter(torch.ones(48, device=device))
        bi = nn.Parameter(torch.zeros(48, device=device))
        x = torch.randn((b * 2, 48, 58), dtype=torch.bfloat16, device=device, requires_grad=True)
        return lambda: F.group_norm(x, 1, w.to(x.dtype), bi.to(x.dtype), 1e-5)

    def _mk_conv1d():
        c = nn.Conv1d(144, 48, kernel_size=1).to(device)
        x = torch.randn((b * 2, 144, 58), dtype=torch.bfloat16, device=device, requires_grad=True)
        return lambda: c(x)

    def _mk_linear_map():
        l = nn.Linear(144, 48).to(device)
        x = torch.randn((b * 2, 58, 144), dtype=torch.bfloat16, device=device, requires_grad=True)
        return lambda: l(x)

    def _mk_bmm_map():
        w = nn.Parameter(torch.randn(48, 144, device=device) * 0.05)
        x = torch.randn((b * 2, 144, 58), dtype=torch.bfloat16, device=device, requires_grad=True)
        # [48, 144] @ [B*2, 144, 58] via einsum / matmul!
        return lambda: torch.matmul(w.to(x.dtype), x)

    _xray("F.rms_norm [B, 48, 96] bf16", _mk_rmsnorm)
    _xray("nn.LayerNorm [B, 48, 96] bf16", _mk_layernorm)
    _xray("F.group_norm [B*2, 48, 58] bf16", _mk_groupnorm)
    _xray("nn.Conv1d(144->48, k=1) [B*2,58]", _mk_conv1d)
    _xray("nn.Linear(144->48) [B*2,58,144]", _mk_linear_map)
    _xray("matmul(W[48,144], X[B*2,144,58])", _mk_bmm_map)

    # 2. Submodule-by-Submodule Backward X-Ray of FastArkNovaPPONet v2
    print("\n--- 2. FastArkNovaPPONet v2 Submodule Backward X-Ray ---")
    model = FastArkNovaPPONet(max_seats=2, encoder_version=18, privileged_value=True).to(device).train()
    batch, chosen = _make_synthetic_packed_batch(b, avg_m, pack_len, device)

    def _mk_set_enc():
        def _f():
            ad = torch.bfloat16 if is_cuda else torch.float32
            cards = (model.card_id.weight.to(ad) + model.card_printed(model.card_features.to(ad)).to(ad)) * model._card_nonzero_mask.to(ad)
            p_ids = batch["packed_card_ids"].long()
            p_ext = batch["packed_set_extras"].to(ad)
            p_kind = batch["packed_slot_kind"].long()
            pres = p_ids > 0
            pf = pres.unsqueeze(-1).to(ad)
            x = (F.embedding(p_ids, cards) + model.card_context(p_ext).to(ad) + F.embedding(p_kind, model.set_kind.weight.to(ad))) * pf
            for blk in model.set_blocks:
                x, _ = blk(x, pres, pf)
            return x
        return _f

    def _mk_pool():
        x = torch.randn((b, pack_len, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        pk = batch["packed_slot_kind"].long()
        return lambda: model._pool_packed_slices(x, pk)

    def _mk_maps():
        return lambda: model._encode_maps(batch)[0]

    def _mk_trunks():
        inp = torch.randn((b, model._state_in), dtype=torch.bfloat16, device=device, requires_grad=True)
        cards = torch.randn((300, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        def _f():
            s = model.policy_trunk(inp)
            vs = model._encode_value_state(batch, cards, inp)
            return s.sum() + model.val_head(vs).sum() + model.mgn_head(vs).sum()
        return _f

    def _mk_score_opts():
        cards = torch.randn((300, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        ctok = torch.randn((b, pack_len, 96), dtype=torch.bfloat16, device=device, requires_grad=True)
        st = torch.randn((b, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
        ac = torch.randn((b, 58, 48), dtype=torch.bfloat16, device=device, requires_grad=True)
        def _f():
            lp, _, ei = model._score_options(batch, cards, ctok, st, ac, None, return_entropy=True)
            return lp.index_select(0, chosen).sum() + ei["entropy"].sum()
        return _f

    _xray("A. card_embed + SetFiLM (2L,K=12)", _mk_set_enc)
    _xray("B. pool_packed_slices (scatter_max)", _mk_pool)
    _xray("C. encode_maps (Conv1d+GN MixHop)", _mk_maps)
    _xray("D. policy_trunk + value_trunk+HLG", _mk_trunks)
    _xray("E. score_options + B2_entropy", _mk_score_opts)

    # 3. Ultra-Fast Map Alternatives (MLP over flat cells / 1L MixHop / Linear-only 2L MixHop)
    print("\n--- 3. Ultra-Fast Map & Option Candidates ---")
    dyn_u8 = batch["maps_dyn"]
    board_tbl = model.board_table
    adj1 = model.hex_adj
    adj2 = model.hex_adj2

    class _FastMapV3(nn.Module):
        """Pure-Linear 1-Layer or 2-Layer Multi-Hop Spatial-Channel Map Net (ZERO Conv1d, ZERO GroupNorm!)."""
        def __init__(self, d: int = 48, layers: int = 1, use_gn: bool = False):
            super().__init__()
            self.d = d
            self.map_cell = nn.Linear(13 + 56, d)
            self.pos = nn.Parameter(torch.zeros(58, d))
            self.seat = nn.Embedding(2, d)
            self.layers = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(layers)])
            self.glob = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(layers)])
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)]) if use_gn else None

        def forward(self, dyn, b_ids):
            ad = torch.bfloat16 if is_cuda else torch.float32
            w = self.map_cell.weight
            bp26 = F.linear(board_tbl[26].to(ad), w[:, 13:].to(ad), self.map_cell.bias.to(ad)) + self.pos.to(ad)
            h = F.silu(F.linear(dyn.to(ad), w[:, :13].to(ad)) + bp26.view(1, 1, 58, self.d) + self.seat.weight.to(ad).view(1, 2, 1, self.d))
            # h: [B*2, 58, D] -> contiguous along D!
            bs = dyn.shape[0]
            h3 = h.view(bs * 2, 58, self.d)
            a1 = adj1.to(ad)
            a2 = adj2.to(ad)
            for idx, (w_m, w_g) in enumerate(zip(self.layers, self.glob)):
                # [58, 58] @ [B*2, 58, D] via matmul (stays [B*2, 58, D] contiguous, ZERO transpose!)
                h1 = torch.matmul(a1, h3)
                h2 = torch.matmul(a2, h3)
                msg = w_m(torch.cat([h3, h1, h2], dim=-1)) + w_g(h3.mean(dim=1, keepdim=True))
                if self.norms is not None:
                    msg = self.norms[idx](msg)
                h3 = h3 + F.silu(msg)
            h4 = h3.view(bs, 2, 58, self.d)
            return torch.cat([h4.mean(dim=2), h4.amax(dim=2)], dim=-1), h4[:, 0]

    class _FlatSpatialMap(nn.Module):
        """2-Layer Spatial-Factorized Hex Net: 1-hop/2-hop + Dense 58->58 Spatial Mix + Channel MLP (no cell LN!)."""
        def __init__(self, d: int = 32):
            super().__init__()
            self.d = d
            self.map_cell = nn.Linear(13 + 56, d)
            self.pos = nn.Parameter(torch.zeros(58, d))
            self.seat = nn.Embedding(2, d)
            self.w1 = nn.Linear(3 * d, d)
            self.g1 = nn.Linear(d, d, bias=False)

        def forward(self, dyn, b_ids):
            ad = torch.bfloat16 if is_cuda else torch.float32
            w = self.map_cell.weight
            bp26 = F.linear(board_tbl[26].to(ad), w[:, 13:].to(ad), self.map_cell.bias.to(ad)) + self.pos.to(ad)
            h = F.silu(F.linear(dyn.to(ad), w[:, :13].to(ad)) + bp26.view(1, 1, 58, self.d) + self.seat.weight.to(ad).view(1, 2, 1, self.d))
            bs = dyn.shape[0]
            h3 = h.view(bs * 2, 58, self.d)
            h1 = torch.matmul(adj1.to(ad), h3)
            h2 = torch.matmul(adj2.to(ad), h3)
            h3 = h3 + F.silu(self.w1(torch.cat([h3, h1, h2], dim=-1)) + self.g1(h3.mean(dim=1, keepdim=True)))
            h4 = h3.view(bs, 2, 58, self.d)
            return torch.cat([h4.mean(dim=2), h4.amax(dim=2)], dim=-1), h4[:, 0]

    m1_noln = _FastMapV3(48, layers=1, use_gn=False).to(device)
    m2_noln = _FastMapV3(48, layers=2, use_gn=False).to(device)
    m2_ln = _FastMapV3(48, layers=2, use_gn=True).to(device)
    m1_d32 = _FlatSpatialMap(32).to(device)
    _xray("Map 1L MixHop(I,A,A2+glob) d=48 noLN", lambda: (lambda: m1_noln(dyn_u8, batch["maps_bid"])[0]))
    _xray("Map 2L MixHop(I,A,A2+glob) d=48 noLN", lambda: (lambda: m2_noln(dyn_u8, batch["maps_bid"])[0]))
    _xray("Map 2L MixHop(I,A,A2+glob) d=48 +LN", lambda: (lambda: m2_ln(dyn_u8, batch["maps_bid"])[0]))
    _xray("Map 1L MixHop(I,A,A2+glob) d=32 noLN", lambda: (lambda: m1_d32(dyn_u8, batch["maps_bid"])[0]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="micro", choices=["micro", "e2e", "both", "opt_ab", "bwd_xray"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--envs-per-pool", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--pool-fraction", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--use-obs-value", action="store_true", default=False)
    args = ap.parse_args()

    mem_gib = mem_available_gib()
    load1, load5, load15 = os.getloadavg()
    print(f"[RESOURCE] loadavg=({load1:.2f},{load5:.2f},{load15:.2f}) | MemAvailable={mem_gib:.2f} GiB", flush=True)
    if mem_gib < 4.0:
        raise RuntimeError(f"MemAvailable={mem_gib:.2f} GiB < 4.0 GiB!")

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _run():
        if args.mode == "opt_ab":
            run_opt_ab(device)
            return
        if args.mode == "bwd_xray":
            run_bwd_xray(device)
            return
        if args.mode in ("micro", "both"):
            run_microbench(device, use_bf16=use_bf16, use_obs_value=args.use_obs_value)
        if args.mode in ("e2e", "both"):
            run_e2e_bench(
                device,
                envs_per_pool=args.envs_per_pool,
                horizon=args.horizon,
                threads=args.threads,
                epochs=args.epochs,
                minibatch_size=args.minibatch_size,
                pool_fraction=args.pool_fraction,
                warmup_updates=args.warmup,
                meas_updates=args.updates,
                use_bf16=use_bf16,
            )

    if device.type == "cuda":
        with gpu_heavy_lock(f"M0 bench_ppo_speed ({args.mode})", vram_est_gb=3.5):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
