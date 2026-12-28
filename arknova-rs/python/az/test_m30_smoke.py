#!/usr/bin/env python3
"""M3.0 Unit & Integration Smoke Suite for Phase 3 Gumbel AlphaZero stack."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path("/root/arknova-rs")
sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from python.az.eval_h2h import (
    eval_head_to_head,
    eval_live_calibration,
    eval_vs_endgame_anchor,
    format_h2h_line,
    load_anchor_net,
)
from python.az.losses import compute_az_loss, hl_gauss_targets
from python.az.model_az import (
    AZ_POL_KEYS,
    ArkNovaAZNet,
    ModelEMA,
    az_to_tensors,
    configure_rocm_sdpa,
    load_az_checkpoint,
    save_az_checkpoint,
)
from python.gpu_lock import gpu_heavy_lock

configure_rocm_sdpa()


def test_hl_gauss_math():
    ys = torch.tensor([-40.0, -15.0, 0.0, 12.5, 35.0])
    probs = hl_gauss_targets(ys, num_bins=51, vmin=-50.0, vmax=50.0, sigma_bins=1.5)
    assert probs.shape == (5, 51)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
    centers = torch.linspace(-50.0, 50.0, 51)
    means = (probs * centers).sum(dim=-1)
    max_err = float((means - ys).abs().max().item())
    assert max_err < 0.05, f"HL-Gauss mean error too large: {max_err}"
    print(f"[TEST 1 OK] HL-Gauss targets sum=1.0 exact, max mean reconstruction err={max_err:.4f} VP")


def test_deprivileged_and_grad(device: torch.device):
    # Create small pool, collect 16 games -> push into ReplayBuffer -> test both aux=False and aux=True
    pool = arknova_rs.GumbelBatchPool(
        n_envs=32,
        base_seed=777,
        num_threads=8,
        full_sims_strategic=8,
        fast_sims_strategic=2,
        full_sims_build=6,
        sub_sims=4,
        fast_sims_sub=2,
        record_samples=True,
    )
    replay = arknova_rs.ReplayBuffer(capacity=50_000, num_threads=8)
    for _ in range(4000):
        b = pool.collect_batch()
        m = int(b["option_words"].shape[0])
        bs = int(b["scalars"].shape[0])
        pool.submit_evals(np.zeros(m, dtype=np.float32), np.zeros(bs, dtype=np.float32))
        replay.push_from_pool(pool)
        if len(replay) >= 1024:
            break
    assert len(replay) >= 512, f"Expected >= 512 samples in replay, got {len(replay)}"
    full_ratio = replay.total_full_pushed() / max(1, replay.total_pushed())
    print(f"[TEST 2 OK] Rust ReplayBuffer len={len(replay)} (full_search={full_ratio*100:.1f}%, target ~70% with keep_fast=0.10)")
    assert 0.55 < full_ratio < 0.90, f"Unexpected full_search ratio: {full_ratio}"

    raw = replay.sample_batch(256, seed=12345, privileged=False)
    pk = int(raw.pop("pack_len"))
    tb = az_to_tensors(raw, device, pin=(device.type == "cuda"), keys=AZ_POL_KEYS)

    for use_aux in (False, True):
        net = ArkNovaAZNet(use_aux_heads=use_aux, encoder_version=17).to(device)
        assert not net.privileged
        for pname, _ in net.named_parameters():
            assert "priv" not in pname, f"Found privileged parameter {pname}!"
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outs = net.forward_train(tb, pack_len=pk)
            loss, st = compute_az_loss(outs, raw, device, use_aux_heads=use_aux)
        assert torch.isfinite(loss), f"Non-finite loss aux={use_aux}: {st}"
        loss.backward()
        g_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        assert torch.isfinite(g_norm), f"Non-finite grad norm aux={use_aux}"
        opt.step()

        # Verify forward_search (inference) and LIVE calibration
        net.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            l_inf, v_inf = net.forward_search(tb, pack_len=pk, need_value=True)
        assert torch.isfinite(l_inf).all() and torch.isfinite(v_inf).all()
        assert float(v_inf.abs().max().item()) <= 1.0001
        cal = eval_live_calibration(net, raw, device, use_bf16=True)
        print(
            f"[TEST 3 OK] ArkNovaAZNet(aux={str(use_aux):5s}) params={sum(p.numel() for p in net.parameters()):,} | "
            f"loss={st['loss_total']:.3f} (pol={st['loss_pol']:.3f} wdl={st['loss_wdl']:.3f} mgn={st['loss_margin']:.3f} aux={st['loss_aux']:.3f}) | "
            f"grad_norm={float(g_norm):.2f} | cal_all_brier={cal['all']['brier']:.4f}"
        )

    # Test save / load checkpoint roundtrip
    tmp_ckpt = Path("/tmp/test_az_ckpt.pt")
    ema = ModelEMA(net)
    ema.update(net)
    save_az_checkpoint(tmp_ckpt, net, ema, meta={"step": 1})
    net2, meta2 = load_az_checkpoint(tmp_ckpt, device, use_ema=True)
    assert meta2["step"] == 1
    with torch.inference_mode():
        l1, v1 = ema.ema.forward_search(tb, pack_len=pk)
        l2, v2 = net2.forward_search(tb, pack_len=pk)
    ld = float((l1 - l2).abs().max().item())
    vd = float((v1 - v2).abs().max().item())
    assert ld < 1e-5 and vd < 1e-5, f"Checkpoint diff: ld={ld}, vd={vd}"
    tmp_ckpt.unlink()
    print(f"[TEST 4 OK] Checkpoint save/load EMA roundtrip exact (ld={ld:.2e}, vd={vd:.2e})!")
    return net2


def test_h2h_and_endgame_eval(az_net: ArkNovaAZNet, device: torch.device):
    anchor = load_anchor_net(device)
    s_gr = eval_head_to_head(az_net, anchor, device, n_deals=10, a_sims=0, b_sims=0, num_threads=8)
    print("[TEST 5a OK]", format_h2h_line("Smoke AZ(Greedy) vs ema_286M(Greedy) N=10", s_gr))

    s_gm = eval_head_to_head(az_net, anchor, device, n_deals=4, a_sims=8, a_build_sims=8, a_sub_sims=4, b_sims=0, num_threads=8)
    print("[TEST 5b OK]", format_h2h_line("Smoke AZ(Gumbel-8) vs ema_286M(Greedy) N=4", s_gm))

    s_eg = eval_vs_endgame_anchor(az_net, anchor, device, n_deals=5)
    print("[TEST 5c OK]", format_h2h_line("Smoke AZ(Greedy) vs RustEndgame(ema_286M) N=5", s_eg))


def main():
    test_hl_gauss_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with gpu_heavy_lock("Phase 3 M3.0 smoke tests", vram_est_gb=2.5):
        net = test_deprivileged_and_grad(device)
        test_h2h_and_endgame_eval(net, device)
    print("\n=== ALL M3.0 UNIT & INTEGRATION SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()
