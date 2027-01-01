#!/usr/bin/env python3
"""CPU-Only Unit & E2E Test Suite for Arkos 2.1 TOP-2 Upgrades (`CRN-RGSC` + `use_option_film` + `Clutch-Turn` + `51-bin HL-Gauss`).

Compatible with `python3 -m unittest -v`, `python3 tests/test_arkos21_top2.py`, and `pytest -v`.

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`device="cpu"`, `<= 2` CPU threads), ZERO GPU usage.
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v5/py_ext` (NEVER `/root/arknova-ppo/venv`).
  - Uses real `M5-v4-20M` checkpoint `/root/arknova-rs/runs/arkos20_v4_20m_stage2_v2_local/ema_600M.pt`.
  - NEVER touches sacred holdout seeds (`20261209`, `20261219`, `20262000`).
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Guarantee zero GPU allocation / zero ROCm context creation during CPU tests
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

V5_ROOT = Path("/root/arknova-rs-v5").resolve()
PY_EXT_DIR = (V5_ROOT / "py_ext").resolve()
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
CKPT_PATH = Path("/root/arknova-rs/runs/arkos20_v4_20m_stage2_v2_local/ema_600M.pt")

for _p in (str(ORACLE_ROOT), str(V5_ROOT), str(PY_EXT_DIR)):
    if os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import numpy as np
import torch

torch.set_num_threads(2)

import arknova_rs
from arknova.rl import encode
from python.ppo import model_ppo, train_ppo
from python.ppo.buffers import GpuRolloutBuffer, PinnedStagingBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    HL_GAUSS_GRAFT_HEAD_PREFIXES,
    ModelEMA,
    OPTION_FILM_GRAFT_KEYS,
    compute_policy_surrogate,
    graft_hl_gauss_critic,
    graft_option_film,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (
    CTX_CLUTCH_HIGH_IDS,
    CTX_TURN_ID,
    PipelinedPpoCollector,
    _OBS_PREFIXES,
    _VAL_PREFIXES,
    build_ppo_optimizer,
    compute_clutch_turn_weights,
    compute_hl_critic_warmup_schedule,
    ppo_update,
)

# Dev-only test seeds (strictly disjoint from sacred holdout seeds 20261209/20261219/20262000!)
DEV_SEED_BASE = 20261300
SACRED_SEEDS = (20261209, 20261219, 20262000)
PPO_BASE_KW: dict[str, Any] = dict(
    surrogate="ppo",
    clip_eps=0.2,
    dual_clip=3.0,
    target_kl=0.0,
    ent_coef=0.0025,
    build_ent_scale=0.15,
    upgrade_ent_mult=1.0,
    val_coef=0.5,
    mgn_coef=0.25,
    obs_val_coef=0.0,
    aux_coef=0.0,
    max_grad_norm=0.5,
    use_bf16=False,
)


def _encode_sample_batch_cpu(
    n_envs: int = 8,
    seed: int = DEV_SEED_BASE + 7,
    map_pool: list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    """Encode a real v18 packed batch from isolated Rust `PpoVecEnv` on CPU."""
    env = arknova_rs.PpoVecEnv(
        n_envs=n_envs,
        base_seed=seed,
        num_threads=2,
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=map_pool or ["map0", "plan13", "plan14", "plana"],
    )
    buf = PinnedStagingBuffer(n_envs, encoder_version=18, privileged=True, pin_memory=False)
    n_l, m_l, pk_l, _n_o, _m_o, _pk_o, _meta = env.encode_initial_into(buf.rust_dict, None)
    assert n_l == n_envs and m_l > 0 and pk_l > 0
    batch = buf.to_gpu(torch.device("cpu"), n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
    batch = {k: v.clone() for k, v in batch.items()}
    return batch, int(pk_l)


def _collect_small_cpu_rollout(
    model: FastArkNovaPPONet,
    *,
    n_envs: int = 8,
    horizon: int = 12,
    seed: int = DEV_SEED_BASE + 19,
    rgsc_restart_prob: float = 0.0,
    rgsc_min_turn: int = 12,
    rgsc_max_turn: int = 30,
    rgsc_max_buf: int = 128,
) -> tuple[PipelinedPpoCollector, GpuRolloutBuffer, dict[str, Any]]:
    dev = torch.device("cpu")
    collector = PipelinedPpoCollector(
        envs_per_pool=n_envs,
        base_seed=seed,
        num_threads=2,
        encoder_version=18,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        device=dev,
        num_pools=1,
        map_pool=["map0", "plan13", "plan14", "plana"],
        pack_len_align=16,
        collect_inc_aux=bool(model.use_inc_aux),
        rgsc_restart_prob=rgsc_restart_prob,
        rgsc_min_turn=rgsc_min_turn,
        rgsc_max_turn=rgsc_max_turn,
        rgsc_max_buf=rgsc_max_buf,
    )
    rb = GpuRolloutBuffer(
        max_steps=n_envs * horizon,
        device=dev,
        encoder_version=18,
        privileged=True,
        pack_len_align=16,
        collect_inc_aux=bool(model.use_inc_aux),
    )
    r_stats = collector.collect_rollout(
        rb,
        model,
        None,
        horizon=horizon,
        gamma=0.999,
        lam=0.97,
        turn_gae=True,
        margin_reward_coef=0.0,
        use_bf16=False,
        collect_aux=bool(model.use_aux_heads),
        collect_inc_aux=bool(model.use_inc_aux),
    )
    return collector, rb, r_stats


class TestArkos21Top2(unittest.TestCase):
    _base_model_cache: FastArkNovaPPONet | None = None

    @classmethod
    def _load_base_600m(cls) -> FastArkNovaPPONet:
        if cls._base_model_cache is None:
            assert CKPT_PATH.is_file(), f"Missing real M5-v4-20M checkpoint: {CKPT_PATH}"
            net, _meta = load_ppo_checkpoint(CKPT_PATH, torch.device("cpu"), use_ema=True)
            net.eval()
            cls._base_model_cache = net
        return copy.deepcopy(cls._base_model_cache)

    def test_01_isolation_and_v5_script_syntax(self) -> None:
        """(1) Isolated `.so` + workspace path binding + PoC script holdout guard & bash syntax."""
        so_path = Path(arknova_rs.__file__).resolve()
        self.assertTrue(
            str(so_path).startswith(str(PY_EXT_DIR)),
            f"arknova_rs must load from {PY_EXT_DIR}, got {so_path}",
        )
        self.assertTrue(str(Path(model_ppo.__file__).resolve()).startswith(str(V5_ROOT)))
        self.assertTrue(str(Path(train_ppo.__file__).resolve()).startswith(str(V5_ROOT)))
        self.assertTrue(CKPT_PATH.is_file(), f"Expected real ema_600M.pt at {CKPT_PATH}")

        # Verify MacroSearch v5.0 module still imports cleanly without regression
        from python.search.run_macro_v5 import build_v5_macro_spec
        spec = build_v5_macro_spec(preset="e2c", max_seats=2)
        self.assertEqual(spec["time_budget_ms"], 0)

        # Verify run_top2_poc_local.sh syntax & sacred holdout seed rejection
        poc_sh = V5_ROOT / "scripts" / "run_top2_poc_local.sh"
        self.assertTrue(poc_sh.is_file())
        chk = subprocess.run(["bash", "-n", str(poc_sh)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, f"bash -n failed: {chk.stderr}")
        for sacred in SACRED_SEEDS:
            env = dict(os.environ, SEED_BASE=str(sacred))
            rej = subprocess.run(["bash", str(poc_sh)], env=env, capture_output=True, text=True)
            self.assertEqual(rej.returncode, 2, f"Sacred holdout seed {sacred} must fail with code 2, got {rej.returncode}")

    def test_02_option_film_zero_init_graft_and_grad(self) -> None:
        """(2) `use_option_film` zero-init graft on real `ema_600M.pt`: Step-0 <= 1e-6 + non-zero finite grad."""
        src = self._load_base_600m()
        self.assertFalse(src.use_option_film)
        self.assertIsNone(src.pol_state_gate)
        self.assertIsNone(src.pol_opt_gate)

        n_src = sum(p.numel() for p in src.parameters())
        grafted, did_graft = graft_option_film(src)
        self.assertTrue(did_graft)
        self.assertTrue(grafted.use_option_film)
        self.assertTrue(bool(grafted.cfg["use_option_film"]))
        self.assertIsNotNone(grafted.pol_state_gate)
        self.assertIsNotNone(grafted.pol_opt_gate)
        assert grafted.pol_opt_gate is not None and grafted.pol_state_gate is not None

        # Exact parameter count delta check
        expected_added = sum(
            p.numel() for n, p in grafted.named_parameters() if n in OPTION_FILM_GRAFT_KEYS
        )
        n_graft = sum(p.numel() for p in grafted.parameters())
        self.assertEqual(n_graft - n_src, expected_added)
        self.assertEqual(float(grafted.pol_opt_gate.weight.abs().max().item()), 0.0)
        self.assertGreater(float(grafted.pol_state_gate.weight.abs().max().item()), 0.0)

        # Idempotent re-graft check
        grafted2, did_graft2 = graft_option_film(grafted)
        self.assertFalse(did_graft2)
        self.assertIs(grafted2, grafted)

        # Step-0 forward exact parity on real encoded states
        batch, pk_eff = _encode_sample_batch_cpu(n_envs=8, seed=DEV_SEED_BASE + 11)
        src.eval()
        grafted.eval()
        with torch.no_grad():
            lp_src, vw_src, vm_src = src.forward_act(batch, pack_len=pk_eff, need_value=True)
            lp_grf, vw_grf, vm_grf = grafted.forward_act(batch, pack_len=pk_eff, need_value=True)
        max_lp_diff = float((lp_src - lp_grf).abs().max().item())
        max_vw_diff = float((vw_src - vw_grf).abs().max().item())
        max_vm_diff = float((vm_src - vm_grf).abs().max().item())
        self.assertLessEqual(max_lp_diff, 1e-6, f"Step-0 logp drift={max_lp_diff:.3e} > 1e-6")
        self.assertLessEqual(max_vw_diff, 1e-6, f"Step-0 v_win drift={max_vw_diff:.3e} > 1e-6")
        self.assertLessEqual(max_vm_diff, 1e-6, f"Step-0 v_mgn drift={max_vm_diff:.3e} > 1e-6")

        # Step-0 backward: pol_opt_gate gets non-zero finite gradient; after 1 step BOTH gates get non-zero finite grad!
        grafted.train()
        opt = torch.optim.AdamW(grafted.parameters(), lr=1e-3)
        out0 = grafted.forward_train(batch, pack_len=pk_eff, compute_value=False)
        w_dummy = torch.linspace(-1.0, 1.0, out0["logp"].shape[0], dtype=torch.float32)
        loss0 = (out0["logp"] * w_dummy).mean()
        opt.zero_grad(set_to_none=True)
        loss0.backward()
        self.assertIsNotNone(grafted.pol_opt_gate.weight.grad)
        g_opt0 = grafted.pol_opt_gate.weight.grad
        self.assertTrue(bool(torch.isfinite(g_opt0).all().item()))
        self.assertGreater(float(g_opt0.abs().max().item()), 1e-8)

        opt.step()
        out1 = grafted.forward_train(batch, pack_len=pk_eff, compute_value=False)
        loss1 = (out1["logp"] * w_dummy).mean()
        opt.zero_grad(set_to_none=True)
        loss1.backward()
        for name, p in (
            ("pol_opt_gate.weight", grafted.pol_opt_gate.weight),
            ("pol_state_gate.weight", grafted.pol_state_gate.weight),
            ("pol_state_gate.bias", grafted.pol_state_gate.bias),
        ):
            self.assertIsNotNone(p.grad, f"{name} grad missing on step 1")
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"{name} grad non-finite")
            self.assertGreater(float(p.grad.abs().max().item()), 1e-8, f"{name} grad vanished")

        # Save/load strict=True roundtrip
        with tempfile.TemporaryDirectory() as td:
            p_ckpt = Path(td) / "grafted_film.pt"
            grafted.eval()
            save_ppo_checkpoint(p_ckpt, grafted, meta={"test": "option_film"})
            reloaded, _ = load_ppo_checkpoint(p_ckpt, torch.device("cpu"), use_ema=False)
            self.assertTrue(reloaded.use_option_film)
            with torch.no_grad():
                lp_rel, _, _ = reloaded.forward_act(batch, pack_len=pk_eff, need_value=False)
                lp_cur, _, _ = grafted.forward_act(batch, pack_len=pk_eff, need_value=False)
            self.assertLessEqual(float((lp_rel - lp_cur).abs().max().item()), 1e-6)

    def test_03_clutch_turn_weights_and_zero_drift_off(self) -> None:
        """(3) `Clutch-Turn`: `w in [0.85, 1.80]`, exact `mean==1.0`, tier order, and OFF `0.00e+00` equivalence."""
        sub_ctx = int(encode.WORD_INDEX["act_build"])
        self.assertNotIn(sub_ctx, CTX_CLUTCH_HIGH_IDS)
        self.assertNotEqual(sub_ctx, CTX_TURN_ID)
        self.assertGreaterEqual(len(CTX_CLUTCH_HIGH_IDS), 4)
        self.assertGreaterEqual(CTX_TURN_ID, 0)

        # Mixed realistic 2P minibatch: `turns` is combined total_turn_number (`p0+p1`, ~0..66 in 2P)!
        # Verify per-player conversion (`turn // 2 >= 25`, i.e., combined >= 50):
        #   - row 4: Turn @ combined 30 (per-player T15) -> stays Turn (NOT High!)
        #   - row 5: Turn @ combined 52 (per-player T26) -> promoted to High!
        #   - row 6: Sub  @ combined 16 (per-player T8)  -> Sub
        #   - row 7: Sub  @ combined 30 (per-player T15) -> stays Sub (NOT High!)
        #   - row 8: Sub  @ combined 49 (per-player T24) -> stays Sub (boundary check!)
        #   - row 9: Sub  @ combined 50 (per-player T25) -> promoted to High (boundary check!)
        #   - row 10: Sub @ combined 58 (per-player T29) -> promoted to High!
        #   - row 11: Sub @ combined 36 (per-player T18) + final_turns=1 -> promoted to High!
        high_c0, high_c1, high_c2, high_c3 = CTX_CLUTCH_HIGH_IDS[:4]
        ctx0 = torch.tensor(
            [high_c0, high_c1, high_c2, high_c3, CTX_TURN_ID, CTX_TURN_ID, sub_ctx, sub_ctx, sub_ctx, sub_ctx, sub_ctx, sub_ctx],
            dtype=torch.long,
        )
        turns = torch.tensor([0, 0, 20, 30, 30, 52, 16, 30, 49, 50, 58, 36], dtype=torch.int16)
        n_sc = 2 * int(encode._PLAYER_SCALAR_WIDTH) + 10
        scalars = torch.zeros((ctx0.shape[0], n_sc), dtype=torch.float32)
        final_idx = 2 * int(encode._PLAYER_SCALAR_WIDTH) + 2 + 3
        scalars[11, final_idx] = 1.0

        w = compute_clutch_turn_weights(ctx0, turns, scalars, max_seats=2, high_turn_thresh=25)
        self.assertGreaterEqual(float(w.min().item()), 0.85 - 1e-6)
        self.assertLessEqual(float(w.max().item()), 1.80 + 1e-6)
        self.assertAlmostEqual(float(w.mean().item()), 1.0, places=6)
        # Strict tier ordering: High (0,1,2,3,5,9,10,11) > Turn (4) > Sub (6,7,8)
        w_high_v = float(w[0].item())
        w_turn_v = float(w[4].item())
        w_sub_v = float(w[6].item())
        self.assertGreater(w_high_v, w_turn_v)
        self.assertGreater(w_turn_v, w_sub_v)
        for hi in (1, 2, 3, 5, 9, 10, 11):
            self.assertAlmostEqual(float(w[hi].item()), w_high_v, places=6)
        for si in (7, 8):
            self.assertAlmostEqual(float(w[si].item()), w_sub_v, places=6)

        # Adversarial extreme skew compositions MUST STILL strictly satisfy [0.85, 1.80] & mean == 1.0
        for n_hi, n_sub in ((1, 99), (99, 1), (100, 0), (0, 100), (50, 50)):
            c_ext = torch.tensor([high_c0] * n_hi + [sub_ctx] * n_sub, dtype=torch.long)
            t_ext = torch.full((n_hi + n_sub,), 5, dtype=torch.int16)
            w_ext = compute_clutch_turn_weights(c_ext, t_ext)
            self.assertGreaterEqual(float(w_ext.min().item()), 0.85 - 1e-6, f"skew ({n_hi},{n_sub}) min={w_ext.min()}")
            self.assertLessEqual(float(w_ext.max().item()), 1.80 + 1e-6, f"skew ({n_hi},{n_sub}) max={w_ext.max()}")
            self.assertAlmostEqual(float(w_ext.mean().item()), 1.0, places=6)

        # `sample_weights=None` exact 0.00e+00 equivalence against unweighted PPO formula
        torch.manual_seed(123)
        new_lp = torch.randn(64) * 0.2 - 1.5
        old_lp = new_lp + torch.randn(64) * 0.05
        adv = torch.randn(64)
        loss_off, kl_off, clip_off = compute_policy_surrogate(new_lp, old_lp, adv, sample_weights=None)
        log_r = (new_lp.float() - old_lp.float()).clamp(-20.0, 20.0)
        r = log_r.exp()
        s = torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv)
        s = torch.where(adv < 0.0, torch.maximum(s, 3.0 * adv), s)
        self.assertEqual(float((loss_off - (-s.mean())).abs().item()), 0.0)

        # Full `ppo_update` OFF bit-exact parity vs ON divergence check on real CPU rollout
        m_a = self._load_base_600m()
        m_b = copy.deepcopy(m_a)
        m_c = copy.deepcopy(m_a)
        _col, rb, _rs = _collect_small_cpu_rollout(m_a, n_envs=8, horizon=12, seed=DEV_SEED_BASE + 23)
        # Ensure non-trivial adv signal & mixed turns for deterministic PPO test
        rb.adv[: rb.cur_steps].copy_(torch.linspace(-1.5, 1.5, rb.cur_steps))
        rb.ret_win[: rb.cur_steps].copy_(torch.linspace(-0.9, 0.9, rb.cur_steps))
        rb.turn_number_cpu[: rb.cur_steps] = np.linspace(0, 60, rb.cur_steps, dtype=np.int16)

        rb_b = copy.deepcopy(rb)
        rb_c = copy.deepcopy(rb)
        opt_a, _ = build_ppo_optimizer(m_a, lr=5e-5, val_lr_mult=1.0, weight_decay=0.0, fused_adam=False, device=torch.device("cpu"), train_obs_value=False)
        opt_b, _ = build_ppo_optimizer(m_b, lr=5e-5, val_lr_mult=1.0, weight_decay=0.0, fused_adam=False, device=torch.device("cpu"), train_obs_value=False)
        opt_c, _ = build_ppo_optimizer(m_c, lr=5e-5, val_lr_mult=1.0, weight_decay=0.0, fused_adam=False, device=torch.device("cpu"), train_obs_value=False)

        u_a = ppo_update(m_a, opt_a, rb, np.random.default_rng(77), epochs=1, minibatch_size=48, **PPO_BASE_KW, clutch_turn_weighting=False)
        u_b = ppo_update(m_b, opt_b, rb_b, np.random.default_rng(77), epochs=1, minibatch_size=48, **PPO_BASE_KW, clutch_turn_weighting=False)
        u_c = ppo_update(m_c, opt_c, rb_c, np.random.default_rng(77), epochs=1, minibatch_size=48, **PPO_BASE_KW, clutch_turn_weighting=True)

        self.assertEqual(u_a["loss_pol"], u_b["loss_pol"])
        max_ab = max(float((pa - pb).abs().max().item()) for pa, pb in zip(m_a.parameters(), m_b.parameters()))
        self.assertEqual(max_ab, 0.0, "clutch_turn_weighting=False must be bit-identical")
        self.assertTrue(math.isfinite(u_c["loss_pol"]))
        self.assertEqual(int(u_c["nan_skips"]), 0)
        self.assertNotAlmostEqual(u_a["loss_pol"], u_c["loss_pol"], places=6)

    def test_04_hl_gauss_graft_warmup_zero_enc_grad_and_val_sat_frac(self) -> None:
        """(4) `51-bin HL-Gauss` graft on real `ema_600M.pt`: warmup shared-encoder grad === 0.00e+00 & `val_sat_frac`."""
        src = self._load_base_600m()
        self.assertEqual(src.value_head, "mse")

        hl_net, did_graft = graft_hl_gauss_critic(src, val_bins=51, margin_bins=51, val_enc_grad_scale=0.10)
        self.assertTrue(did_graft)
        self.assertEqual(hl_net.value_head, "hl_gauss")
        self.assertEqual(hl_net.val_bins, 51)
        self.assertEqual(hl_net.margin_bins, 51)
        self.assertAlmostEqual(hl_net.val_enc_grad_scale, 0.10, places=6)
        self.assertIsNone(hl_net.vp_skip)

        # Policy Step-0 outputs remain bit-identical after HL-Gauss critic graft!
        batch, pk_eff = _encode_sample_batch_cpu(n_envs=8, seed=DEV_SEED_BASE + 31)
        src.eval()
        hl_net.eval()
        with torch.no_grad():
            lp_src, _, _ = src.forward_act(batch, pack_len=pk_eff, need_value=False)
            lp_hl, vw_hl, vm_hl = hl_net.forward_act(batch, pack_len=pk_eff, need_value=True)
        self.assertLessEqual(float((lp_src - lp_hl).abs().max().item()), 1e-6)
        self.assertTrue(bool(torch.isfinite(vw_hl).all().item()))
        self.assertTrue(bool(torch.isfinite(vm_hl).all().item()))

        # Schedule curve check: Phase 1 (0..10M), Phase 2 (10..15M), Phase 3 (>=15M)
        gs0, pl0, frz0 = compute_hl_critic_warmup_schedule(0, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0)
        self.assertEqual((gs0, pl0, frz0), (0.0, 0.0, True))
        gs1, pl1, frz1 = compute_hl_critic_warmup_schedule(9_999_999, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0)
        self.assertEqual((gs1, pl1, frz1), (0.0, 0.0, True))
        gs2, pl2, frz2 = compute_hl_critic_warmup_schedule(12_500_000, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0)
        self.assertAlmostEqual(gs2, 0.05, places=6)
        self.assertAlmostEqual(pl2, 0.50, places=6)
        self.assertFalse(frz2)
        gs3, pl3, frz3 = compute_hl_critic_warmup_schedule(15_000_000, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0)
        self.assertAlmostEqual(gs3, 0.10, places=6)
        self.assertAlmostEqual(pl3, 1.0, places=6)
        self.assertFalse(frz3)

        # Direct backward check: during warmup (`val_enc_grad_scale == 0.0`), critic loss puts EXACT 0.00e+00 grad on shared encoder!
        hl_net.val_enc_grad_scale = 0.0
        hl_net.train()
        hl_net.zero_grad(set_to_none=True)
        out_w = hl_net.forward_train(batch, pack_len=pk_eff, compute_value=True)
        v_loss_probe = model_ppo.hl_gauss_ce_loss(
            out_w["val_logits"],
            torch.linspace(-0.8, 0.8, batch["scalars"].shape[0]),
            vmin=hl_net.val_min,
            vmax=hl_net.val_max,
            sigma_ratio=hl_net.val_sigma_ratio,
            edges=hl_net.val_edges,
        )
        m_loss_probe = model_ppo.hl_gauss_ce_loss(
            out_w["mgn_logits"],
            torch.linspace(-20.0, 20.0, batch["scalars"].shape[0]),
            vmin=hl_net.margin_min,
            vmax=hl_net.margin_max,
            sigma_ratio=hl_net.margin_sigma_ratio,
            edges=hl_net.mgn_edges,
        )
        (v_loss_probe + m_loss_probe).backward()
        val_head_grad_max = 0.0
        for name, p in hl_net.named_parameters():
            is_val = name.startswith(_VAL_PREFIXES)
            is_obs = name.startswith(_OBS_PREFIXES)
            if (not is_val) and (not is_obs):
                g_max = 0.0 if p.grad is None else float(p.grad.abs().max().item())
                self.assertEqual(g_max, 0.0, f"Shared encoder/policy param {name} leaked grad={g_max} during HL warmup!")
            elif name.startswith(("val_head.", "mgn_head.")):
                self.assertIsNotNone(p.grad)
                val_head_grad_max = max(val_head_grad_max, float(p.grad.abs().max().item()))
        self.assertGreater(val_head_grad_max, 1e-6)

        # Full `ppo_update` during warmup (`val_enc_grad_scale=0.0`, `freeze_policy=True`, `pol lr=0.0`)
        _col, rb, r_stats = _collect_small_cpu_rollout(hl_net, n_envs=8, horizon=12, seed=DEV_SEED_BASE + 37)
        rb.adv[: rb.cur_steps].copy_(torch.linspace(-1.0, 1.0, rb.cur_steps))
        rb.ret_win[: rb.cur_steps].copy_(torch.linspace(-0.9, 0.9, rb.cur_steps))
        self.assertGreaterEqual(r_stats["val_sat_frac"], 0.0)
        self.assertLessEqual(r_stats["val_sat_frac"], 1.0)

        opt, _ = build_ppo_optimizer(
            hl_net,
            lr=1e-4,
            val_lr_mult=2.0,
            weight_decay=1e-4,
            fused_adam=False,
            device=torch.device("cpu"),
            train_obs_value=False,
            split_pol_val=True,
        )
        for pg in opt.param_groups:
            if pg.get("role") == "pol":
                pg["lr"] = 0.0

        pol_enc_snap = {
            n: p.detach().clone()
            for n, p in hl_net.named_parameters()
            if (not n.startswith(_VAL_PREFIXES)) and (not n.startswith(_OBS_PREFIXES))
        }
        vh_snap = {
            n: p.detach().clone()
            for n, p in hl_net.named_parameters()
            if n.startswith(("val_head.", "mgn_head."))
        }
        u_warm = ppo_update(
            hl_net,
            opt,
            rb,
            np.random.default_rng(101),
            epochs=1,
            minibatch_size=48,
            **PPO_BASE_KW,
            freeze_policy=True,
        )
        self.assertEqual(int(u_warm["nan_skips"]), 0)
        self.assertGreater(float(u_warm["grad_norm_val"]), 0.0)
        self.assertEqual(float(u_warm["grad_norm"]), 0.0)
        self.assertGreaterEqual(float(u_warm["val_sat_frac"]), 0.0)
        self.assertLessEqual(float(u_warm["val_sat_frac"]), 1.0)
        for n, p0 in pol_enc_snap.items():
            diff = float((hl_net.state_dict()[n] - p0).abs().max().item())
            self.assertEqual(diff, 0.0, f"Pol/encoder param {n} drifted by {diff} during HL warmup!")
        vh_moved = max(float((hl_net.state_dict()[n] - p0).abs().max().item()) for n, p0 in vh_snap.items())
        self.assertGreater(vh_moved, 1e-6, "HL-Gauss val_head/mgn_head did not update during warmup!")

        # Verify `val_sat_frac` accurately detects saturation (`|v_win| >= 0.80`) when logits are pushed to extreme bin!
        with torch.no_grad():
            hl_net.val_head[-1].weight.zero_()
            hl_net.val_head[-1].bias.fill_(-20.0)
            hl_net.val_head[-1].bias[-1] = 20.0  # puts ~100% probability mass at bin +1.2 -> |v_win| >= 0.80!
        u_sat = ppo_update(
            hl_net,
            opt,
            rb,
            np.random.default_rng(102),
            epochs=1,
            minibatch_size=48,
            **PPO_BASE_KW,
            freeze_policy=True,
        )
        self.assertGreaterEqual(float(u_sat["val_sat_frac"]), 0.99, f"Expected saturated val_sat_frac ~1.0, got {u_sat['val_sat_frac']}")

        # Verify ModelEMA `extra_fast_prefixes` warms up grafted heads cleanly without disturbing pretrained trunk
        ema = ModelEMA(hl_net, decay=0.996, init_updates=1000, extra_fast_prefixes=("val_head.", "mgn_head."))
        self.assertGreater(len(ema._ema_obs_idx), 0)
        ema.update(hl_net)
        self.assertEqual(ema.obs_updates, 1)

    def test_05_crn_rgsc_e2e_rollout_and_ppo_update(self) -> None:
        """(5) `CRN-RGSC` E2E CPU rollout + PPO update: `prob=0.0` parity, det filter, `TTL=1`, re-det, restarts > 0."""
        # 5a. `rgsc_restart_prob=0.0` MUST be bit-identical (`0.00e+00`) to default
        env_def = arknova_rs.PpoVecEnv(
            n_envs=4,
            base_seed=DEV_SEED_BASE + 51,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0", "plan13"],
        )
        env_z = arknova_rs.PpoVecEnv(
            n_envs=4,
            base_seed=DEV_SEED_BASE + 51,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0", "plan13"],
            rgsc_restart_prob=0.0,
            rgsc_min_turn=12,
            rgsc_max_turn=30,
            rgsc_max_buf=128,
        )
        b_def = PinnedStagingBuffer(4, encoder_version=18, privileged=True, pin_memory=False)
        b_z = PinnedStagingBuffer(4, encoder_version=18, privileged=True, pin_memory=False)
        r0 = env_def.encode_initial_into(b_def.rust_dict, None)
        r1 = env_z.encode_initial_into(b_z.rust_dict, None)
        self.assertEqual(r0[:3], r1[:3])
        self.assertEqual(float((b_def.scalars[:4] - b_z.scalars[:4]).abs().max().item()), 0.0)
        for t in range(25):
            acts = np.zeros(4, dtype=np.int32)
            # Even if record_v_world is called when prob==0.0, must be no-op (return 0)
            pushed_z = env_z.record_v_world(np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32))
            self.assertEqual(int(pushed_z), 0)
            s0 = env_def.step_and_encode_into(acts, b_def.rust_dict)
            s1 = env_z.step_and_encode_into(acts, b_z.rust_dict)
            self.assertEqual(s0[:3], s1[:3])
            self.assertEqual(float((b_def.scalars[:4] - b_z.scalars[:4]).abs().max().item()), 0.0)
            self.assertEqual(float((b_def.priv_scalars[:4] - b_z.priv_scalars[:4]).abs().max().item()), 0.0)
        st_z = env_z.rgsc_stats()
        self.assertFalse(bool(st_z["enabled"]))
        self.assertEqual(int(st_z["restarts"]), 0)
        self.assertEqual(int(st_z["prb_len"]), 0)

        # 5b. Multi-game CPU loop using real per-player `rgsc_min_turn=12, rgsc_max_turn=30` (#293 fix!):
        # Verifies: early turns (< T12 per-player) never push, late mid/endgame turns (T12..T30 per-player,
        # i.e. combined 24..60+) push & restart cleanly, deterministic filter works, TTL=1 holds, and T10 Turn-0 tracks!
        n_e = 8
        env_rg = arknova_rs.PpoVecEnv(
            n_envs=n_e,
            base_seed=DEV_SEED_BASE + 71,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0", "plan13", "plan14", "plana"],
            rgsc_restart_prob=0.50,
            rgsc_min_turn=12,
            rgsc_max_turn=30,
            rgsc_max_buf=256,
        )
        buf_rg = PinnedStagingBuffer(n_e, encoder_version=18, privileged=True, pin_memory=False)
        n_l, _m_l, _pk_l, _, _, _, meta = env_rg.encode_initial_into(buf_rg.rust_dict, None)
        rng_np = np.random.default_rng(DEV_SEED_BASE + 73)
        saw_restart_slot = False
        restarted_snap_ok = False
        max_restarted_actor_turn = 0
        early_turn_checked = False
        audits_collected: list[dict[str, Any]] = []
        for tick in range(2500):
            vw = rng_np.uniform(-0.7, 0.7, size=n_l).astype(np.float32)
            env_rg.record_v_world(vw)
            # While every env is still strictly below per-player T12 (combined < 22), PRB MUST stay empty!
            if tick == 45:
                st_early = env_rg.rgsc_stats()
                max_actor_t = max(
                    json.loads(env_rg.slot_snapshot_json(si))["players"][
                        int(json.loads(env_rg.slot_snapshot_json(si))["stack_top"]["player"])
                    ]["turns_taken"]
                    for si in range(n_e)
                )
                if max_actor_t < 12:
                    self.assertEqual(int(st_early["pushed"]), 0, f"PRB pushed below per-player T12! max_actor_t={max_actor_t} st={st_early}")
                    early_turn_checked = True
            cnts = buf_rg.counts[:n_l].numpy()
            acts = (rng_np.integers(0, 1 << 20, size=n_l) % np.maximum(1, cnts)).astype(np.int32)
            n_l, _m_l, _pk_l, _, _, _, smeta = env_rg.step_and_encode_into(acts, buf_rg.rust_dict)
            nxt = smeta["next"]
            if "is_rgsc_restart" in nxt:
                is_rst_arr = np.asarray(nxt["is_rgsc_restart"], dtype=np.uint8)
                if bool(is_rst_arr.any()):
                    saw_restart_slot = True
                    for si in range(n_e):
                        if env_rg.slot_is_rgsc_restart(si):
                            snap = json.loads(env_rg.slot_snapshot_json(si))
                            self.assertIn("display", snap)
                            self.assertIn("deck", snap)
                            self.assertIn("players", snap)
                            me_si = int(snap["stack_top"]["player"])
                            at_si = int(snap["players"][me_si]["turns_taken"])
                            self.assertGreaterEqual(at_si, 12, f"Restarted actor turn {at_si} < rgsc_min_turn=12!")
                            max_restarted_actor_turn = max(max_restarted_actor_turn, at_si)
                            restarted_snap_ok = True
            audits_collected.extend(env_rg.drain_completed_audits())
            st_cur = env_rg.rgsc_stats()
            if (
                int(st_cur["restarts"]) >= 4
                and int(st_cur["turn0_t10_games"]) >= 2
                and restarted_snap_ok
                and max_restarted_actor_turn >= 16
            ):
                break

        st_rg = env_rg.rgsc_stats()
        self.assertTrue(bool(st_rg["enabled"]))
        self.assertTrue(early_turn_checked, "Failed to verify zero PRB admission below per-player T12")
        self.assertGreater(int(st_rg["pushed"]), 0, f"PRB never pushed: {st_rg}")
        self.assertGreater(int(st_rg["det_skipped_rng"]), 0, f"Deterministic filter never skipped stochastic steps: {st_rg}")
        self.assertGreater(int(st_rg["restarts"]), 0, f"CRN-RGSC never restarted: {st_rg}")
        self.assertGreaterEqual(int(st_rg["popped"]), int(st_rg["restarts"]))
        # TTL=1 invariant: every pop deletes the entry permanently, so prb_len <= pushed - popped
        self.assertLessEqual(int(st_rg["prb_len"]), int(st_rg["pushed"]) - int(st_rg["popped"]))
        self.assertGreaterEqual(float(st_rg["mean_restart_turn"]), 12.0)
        self.assertGreaterEqual(
            max_restarted_actor_turn,
            16,
            f"Expected late-game per-player turn >= 16 restarts (old 2x bug capped at T15!), got max={max_restarted_actor_turn}",
        )
        self.assertTrue(saw_restart_slot and restarted_snap_ok)
        # Verify Turn-0 opening audit fields exist
        t0_audits = [g for g in audits_collected if not bool(g.get("is_rgsc_restart", False))]
        if t0_audits:
            self.assertIn("t10_appeal", t0_audits[0])
            self.assertIn("t10_cons", t0_audits[0])
            self.assertIn("rgsc_start_turn", t0_audits[0])

        # Verify re-determinization: two independent envs receiving the exact same pre-restart state
        # keep identical public fields while reshuffling hidden zones (opp hand / opp final / deck tail)!
        e1 = arknova_rs.PpoVecEnv(
            n_envs=1, base_seed=DEV_SEED_BASE + 91, num_threads=1, v18_housing=True, privileged=True,
            pool_fraction=0.0, max_decisions=2500, use_py_rng=False, map_pool=["map0"],
            rgsc_restart_prob=1.0, rgsc_min_turn=2, rgsc_max_turn=30, rgsc_max_buf=64,
        )
        def _public_and_actor_view(snap: dict[str, Any]) -> dict[str, Any]:
            me = int(snap["stack_top"]["player"])
            return {
                "display": snap["display"],
                "discard": snap["discard"],
                "base_projects": snap["base_projects"],
                "break_pos": snap["break_pos"],
                "current": snap["current"],
                "donations": snap["donations"],
                "projects": snap["projects"],
                "stack_top": snap["stack_top"],
                "partner_zoos_available": snap["partner_zoos_available"],
                "universities_available": snap["universities_available"],
                "me_hand": snap["players"][me]["hand"],
                "me_final": snap["players"][me]["final_cards"],
                "players_pub": [
                    {
                        "money": pl["money"],
                        "appeal": pl["appeal"],
                        "conservation": pl["conservation"],
                        "reputation": pl["reputation"],
                        "turns_taken": pl["turns_taken"],
                        "slots": pl["slots"],
                        "upgraded": pl["upgraded"],
                        "zoo_cards": pl["zoo_cards"],
                        "buildings": pl["buildings"],
                        "public_hand": pl["public_hand"],
                        "hand_len": len(pl["hand"]),
                        "final_len": len(pl["final_cards"]),
                    }
                    for pl in snap["players"]
                ],
            }

        def _hidden_view(snap: dict[str, Any]) -> dict[str, Any]:
            opp = 1 - int(snap["stack_top"]["player"])
            return {
                "deck": snap["deck"],
                "final_deck": snap["final_deck"],
                "opp_hand": snap["players"][opp]["hand"],
                "opp_final": snap["players"][opp]["final_cards"],
            }

        b1 = PinnedStagingBuffer(1, encoder_version=18, privileged=True, pin_memory=False)
        e1.encode_initial_into(b1.rust_dict, None)
        snaps_by_sig: dict[str, dict[str, Any]] = {}
        re_det_verified = False
        for step_i in range(2500):
            pre_snap = json.loads(e1.slot_snapshot_json(0))
            sig = json.dumps(_public_and_actor_view(pre_snap), sort_keys=True)
            snaps_by_sig[sig] = pre_snap
            e1.record_v_world(np.array([0.8 if (step_i % 2 == 0) else -0.8], dtype=np.float32))
            cnt0 = int(b1.counts[0].item())
            act0 = np.array([step_i % max(1, cnt0)], dtype=np.int32)
            e1.step_and_encode_into(act0, b1.rust_dict)
            if e1.slot_is_rgsc_restart(0):
                post_snap = json.loads(e1.slot_snapshot_json(0))
                post_sig = json.dumps(_public_and_actor_view(post_snap), sort_keys=True)
                if post_sig in snaps_by_sig:
                    orig = snaps_by_sig[post_sig]
                    self.assertEqual(
                        _public_and_actor_view(post_snap),
                        _public_and_actor_view(orig),
                        "Re-determinization MUST preserve all public + actor-owned zones!",
                    )
                    self.assertNotEqual(
                        _hidden_view(post_snap),
                        _hidden_view(orig),
                        "Re-determinization MUST reshuffle hidden zones (deck/final_deck/opp_hand/opp_final)!",
                    )
                    re_det_verified = True
                    break
        self.assertTrue(re_det_verified, "Failed to verify public-identical & hidden-reshuffled re-determinization on RGSC restart!")

        # 5c. Full `PipelinedPpoCollector` + `ppo_update` CPU E2E with real `ema_600M.pt` & `CRN-RGSC` ON!
        model = self._load_base_600m()
        opt, _ = build_ppo_optimizer(
            model, lr=3e-5, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=torch.device("cpu"), train_obs_value=False
        )
        collector, rb, r_stats = _collect_small_cpu_rollout(
            model,
            n_envs=4,
            horizon=64,
            seed=DEV_SEED_BASE + 101,
            rgsc_restart_prob=0.50,
            rgsc_min_turn=4,
            rgsc_max_turn=30,
            rgsc_max_buf=128,
        )
        # Collect a couple rollouts if needed so at least one real neural-policy game finishes and restarts
        for _ in range(8):
            if collector.rgsc_stats()["restarts"] > 0:
                break
            r_stats = collector.collect_rollout(
                rb, model, None, horizon=64, gamma=0.999, lam=0.97, turn_gae=True, margin_reward_coef=0.0, use_bf16=False,
                collect_aux=bool(model.use_aux_heads), collect_inc_aux=bool(model.use_inc_aux),
            )
        u_stats = ppo_update(
            model,
            opt,
            rb,
            np.random.default_rng(202),
            epochs=1,
            minibatch_size=64,
            **PPO_BASE_KW,
            clutch_turn_weighting=False,
        )
        self.assertEqual(int(u_stats["nan_skips"]), 0)
        self.assertTrue(math.isfinite(float(u_stats["loss_pol"])))
        self.assertTrue(math.isfinite(float(u_stats["loss_val"])))
        self.assertGreaterEqual(float(u_stats["val_sat_frac"]), 0.0)
        self.assertLessEqual(float(u_stats["val_sat_frac"]), 1.0)
        col_rg = collector.rgsc_stats()
        self.assertGreater(int(col_rg["pushed"]), 0, f"Collector RGSC pushed=0: {col_rg}")
        self.assertGreater(int(col_rg["restarts"]), 0, f"Collector RGSC restarts=0: {col_rg}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
