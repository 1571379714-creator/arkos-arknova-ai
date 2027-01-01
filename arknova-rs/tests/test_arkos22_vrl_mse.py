"""Bidirectional Pure-CPU Regression Suite for Arkos 2.2 `vrl_head_type="mse"` (Exp-C / Route Y).

Strictly PURE CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).

Forward Tests:
  1. Scalar MSE `v_rl` contract: `_ScalarValueHead` shapes, explicit FP32 output, `|v_win| <= 1.0`
     (`tanh`), `mgn_pred_s === v_mgn * 0.05` (`0.00e+00`), `BF16` vs `FP32` parity, `Arkos22GraphRunner`
     parity (`0.00e+00`), `v_search_*` / `obs_*` remain 51-bin `_HLGaussHead`, and `vrl_value_loss`
     matches `Route-1 1B` scalar MSE (`0.5 * MSE` with `td_valid` mask and `ret_mgn * 0.05`) to `<= 1e-6`.
  2. Real Rust `enc_v21` + `V21GpuRolloutBuffer` Critic-Only Warmup (`0.00e+00` frozen drift on all
     encoder/policy/`v_search_*`/`obs_*` keys while `v_rl_*` updates cleanly) + unfrozen `ppo_update_v21`
     with `--hl-critic-ramp-m` (finite loss/grads, `0` NaN, `v_search_*`/`obs_*` `0.00e+00` frozen).
  3. Strict fail-closed `--init-from` migration (`hl_gauss -> mse`) on BOTH synthetic checkpoint AND
     real read-only `S1_pure55b/distill_ema.pt` (if present): exact `0.00e+00` parity on all non-`v_rl`
     keys & policy logits, clean small-init on the 8 `v_rl_{win,mgn}_head.*` keys, and fail-closed
     `ValueError` if any non-`v_rl` key is missing or shape-mismatched.
  4. Checkpoint save/load roundtrip (including header-less auto-detect fallback), `eval_ladder.load_any_model`,
     `three_gen_opponents.load_any_generation_model`, `run_macro_v5.load_search_checkpoint`, `use_vsearch=None`
     routing to MSE `v_rl` (`0.00e+00`), `use_vsearch=True` still failing closed on untrained `v_search`,
     and live pure-CPU `run_single_macro_search`.

Reverse Tests:
  5. Default `vrl_head_type="hl_gauss"` remains 100% unchanged (`_HLGaussHead`, `vrl_value_loss == hl_gauss_loss`
     to `0.00e+00`), and invalid `vrl_head_type` values fail closed with `ValueError`.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT = (REPO_ROOT / "py_ext").resolve()
for _p in (str(REPO_ROOT), str(PY_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_TEST_THREADS = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "2")))

import numpy as np
import torch

torch.set_num_threads(max(1, _TEST_THREADS))

import arknova_rs

from python.ppo import eval_ladder
from python.ppo.buffers import V21GpuRolloutBuffer
from python.ppo.model_arkos22 import (
    Arkos22Config,
    Arkos22ESNet,
    _HLGaussHead,
    _ScalarValueHead,
    arkos22_config_from_preset,
    load_arkos22_checkpoint,
    save_arkos22_checkpoint,
)
from python.ppo.three_gen_opponents import load_any_generation_model
from python.ppo.train_ppo import (
    build_arkos22_es_model,
    build_arkos22_ppo_optimizer,
    compute_arkos22_lr_and_vgs,
    load_arkos22_init_from_ckpt,
    ppo_update_v21,
    save_arkos22_train_ckpt,
    set_arkos22_critic_warmup_mode,
    snapshot_arkos22_frozen_params,
    verify_arkos22_zero_frozen_drift,
)
from python.search import run_macro_v5 as rmv5
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

S1_PURE55B_PT = REPO_ROOT / "runs/a22_p1_expB_pure55b/stage1_dagger_50m/distill_ema.pt"


def _to_t(obj):
    if isinstance(obj, dict):
        return {k: _to_t(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    return obj


def _make_real_envs(seed: int = 20370501, n: int = 4) -> list[arknova_rs.ParityEnv]:
    envs: list[arknova_rs.ParityEnv] = []
    for i in range(n):
        env = arknova_rs.ParityEnv(seed=seed + i, use_py_rng=False, map_name="plana")
        for s in range(10 + 4 * i):
            if env.is_over():
                break
            k = len(env.legal_keys_json())
            if k <= 0:
                break
            env.step(s % k)
        if not env.is_over():
            envs.append(env)
    assert len(envs) == n
    return envs


def _build_real_v21_buffer(envs: list[arknova_rs.ParityEnv], model: Arkos22ESNet) -> V21GpuRolloutBuffer:
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)
    b = int(sb["batch_size"])
    m = int(sb["total_options"])
    pk = int(sb["pack_len"])
    buf = V21GpuRolloutBuffer(
        max_steps=b,
        device=torch.device("cpu"),
        privileged=True,
        l_store=max(pk, 64),
        opt_cap=max(m, 256),
        collect_inc_aux=True,
    )
    s0, s1, view = buf.stage_v21_slab(sb)
    assert s0 == 0 and s1 == b
    model.eval()
    with torch.no_grad():
        out = model.forward_joint_pqv(view, pack_len=int(view["pack_len"]), value_head="rl")
    counts = np.asarray(sb["opt_slab"]["counts"], dtype=np.int32)
    starts = np.cumsum(counts, dtype=np.int64) - counts
    chosen_local = np.zeros(b, dtype=np.int32)
    old_lp = out["logp"].detach().float().cpu().numpy()[starts + chosen_local].astype(np.float32)

    buf.old_logp[:b].copy_(torch.from_numpy(old_lp))
    buf.chosen_local_cpu[:b] = chosen_local
    buf.v_win_cpu[:b] = out["v_win"].detach().float().cpu().numpy().astype(np.float32)
    buf.v_mgn_cpu[:b] = out["v_mgn"].detach().float().cpu().numpy().astype(np.float32)
    buf.set_gae_targets(
        adv=np.linspace(-0.7, 0.7, b, dtype=np.float32),
        ret_win=np.linspace(-0.85, 0.85, b, dtype=np.float32),
        ret_mgn=np.linspace(-24.0, 24.0, b, dtype=np.float32),
        td_valid=np.ones(b, dtype=np.float32),
    )
    return buf


class TestArkos22VrlMse(unittest.TestCase):
    def setUp(self) -> None:
        self.dev = torch.device("cpu")
        self.envs = _make_real_envs()
        self.sb = arknova_rs.encode_v21_batch_slabs(self.envs, privileged=True, include_options=True)

    def test_1_mse_head_contract_bf16_graph_and_route1_loss_parity(self) -> None:
        for preset in ("base", "wide_trunk"):
            torch.manual_seed(2026)
            m = build_arkos22_es_model(preset, val_enc_grad_scale=0.0, vrl_head_type="mse").eval()
            self.assertEqual(m.vrl_head_type, "mse")
            self.assertEqual(m.cfg.vrl_head_type, "mse")
            self.assertEqual(m.value_head, "hl_gauss")  # v_search & obs remain HL-Gauss
            self.assertIsInstance(m.v_rl_win_head, _ScalarValueHead)
            self.assertIsInstance(m.v_rl_mgn_head, _ScalarValueHead)
            self.assertIsInstance(m.v_search_win_head, _HLGaussHead)
            self.assertIsInstance(m.v_search_mgn_head, _HLGaussHead)
            self.assertIsInstance(m.obs_win_head, _HLGaussHead)
            self.assertIsInstance(m.obs_mgn_head, _HLGaussHead)

            # Perturb scalar heads to realistic non-zero magnitudes
            with torch.no_grad():
                m.v_rl_win_head.net[-1].weight.mul_(12.0)
                m.v_rl_win_head.net[-1].bias.fill_(0.25)
                m.v_rl_mgn_head.net[-1].weight.mul_(12.0)
                m.v_rl_mgn_head.net[-1].bias.fill_(-0.35)

            tb = _to_t(self.sb)
            pk = int(self.sb["pack_len"])
            b = int(self.sb["batch_size"])
            with torch.no_grad():
                vo = m.forward_value_only(tb, pack_len=pk, value_head="rl")
                jnt = m.forward_joint_pqv(tb, pack_len=pk, value_head="rl")
            self.assertEqual(tuple(vo["v_win"].shape), (b,))
            self.assertEqual(tuple(vo["v_mgn"].shape), (b,))
            self.assertEqual(tuple(vo["val_logits"].shape), (b, 1))
            self.assertEqual(tuple(vo["mgn_logits"].shape), (b, 1))
            self.assertEqual(tuple(vo["v_win_std"].shape), (b,))
            self.assertLessEqual(float(vo["v_win"].abs().max().item()), 1.0)
            self.assertEqual(float((vo["v_win"] - jnt["v_win"]).abs().max().item()), 0.0)
            self.assertEqual(float((vo["mgn_pred_s"] - vo["v_mgn"] * 0.05).abs().max().item()), 0.0)
            self.assertLess(float((vo["mgn_pred_s"] - vo["mgn_logits"].squeeze(-1)).abs().max().item()), 1e-6)

            # Graph runner exact parity on CPU
            cg = Arkos22GraphRunner(m, use_bf16=False, allow_rocm=False, capture_value_graph=True)
            cg_j = cg.forward_joint_pqv(self.sb, value_head="rl", device=self.dev)
            cg_v = cg.forward_value_only(self.sb, value_head="rl", device=self.dev)
            self.assertEqual(float((cg_j["v_win"] - jnt["v_win"]).abs().max().item()), 0.0)
            self.assertEqual(float((cg_v["v_mgn"] - vo["v_mgn"]).abs().max().item()), 0.0)

            # BF16 vs FP32 parity (explicit FP32 output layer keeps scalar MSE clean!)
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                vo_bf = m.forward_value_only(tb, pack_len=pk, value_head="rl")
            self.assertLessEqual(float(vo_bf["v_win"].abs().max().item()), 1.0)
            self.assertLess(float((vo_bf["v_win"] - vo["v_win"]).abs().max().item()), 0.05)
            self.assertLess(float((vo_bf["v_mgn"] - vo["v_mgn"]).abs().max().item()), 1.0)

            # Route-1 1B exact 1:1 scalar MSE loss parity (including td_valid mask & * 0.05 margin scaling)
            ret_w = torch.tensor([0.8, -0.5, 0.2, -0.9], dtype=torch.float32)
            ret_m = torch.tensor([18.0, -12.0, 5.0, -25.0], dtype=torch.float32)
            td_v = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32)
            lw, lm = m.vrl_value_loss(jnt, ret_w, ret_m, mask=td_v)
            denom = td_v.sum().clamp_min(1.0)
            ref_lw = 0.5 * ((jnt["val_pred"].float() - ret_w).pow(2) * td_v).sum() / denom
            ref_lm = 0.5 * ((jnt["mgn_pred_s"].float() - ret_m * 0.05).pow(2) * td_v).sum() / denom
            self.assertLess(float((lw - ref_lw).abs().item()), 1e-6)
            self.assertLess(float((lm - ref_lm).abs().item()), 1e-6)

    def test_2_critic_warmup_zero_drift_and_ppo_update_v21_mse(self) -> None:
        torch.manual_seed(707)
        m = build_arkos22_es_model("base", val_enc_grad_scale=0.15, vrl_head_type="mse").to(self.dev)
        buf = _build_real_v21_buffer(self.envs, m)
        opt, _ = build_arkos22_ppo_optimizer(m, lr=2.5e-6, val_lr_mult=1.0, fused_adam=False, device=self.dev)

        # Phase A: Strict Critic-Only Warmup (0.00e+00 drift on policy/encoder/v_search/obs)
        set_arkos22_critic_warmup_mode(m, True, native_vgs=0.15)
        snap = snapshot_arkos22_frozen_params(m)
        vrl_w_before = m.v_rl_win_head.net[-1].weight.detach().clone()
        vrl_m_before = m.v_rl_mgn_head.net[-1].weight.detach().clone()

        m.train()
        rng = np.random.default_rng(77)
        st_cw = ppo_update_v21(
            m,
            opt,
            buf,
            rng,
            minibatch_size=4,
            epochs=1,
            clip_eps=0.2,
            val_coef=0.50,
            mgn_coef=0.25,
            ent_coef=0.0012,
            max_grad_norm=1.5,
            target_kl=0.03,
            use_bf16=False,
            freeze_policy=True,
        )
        self.assertEqual(verify_arkos22_zero_frozen_drift(m, snap), 0.0)
        self.assertEqual(st_cw["nan_skips"], 0)
        self.assertTrue(np.isfinite(st_cw["loss_val"]) and np.isfinite(st_cw["loss_mgn"]))
        self.assertGreater(float((m.v_rl_win_head.net[-1].weight - vrl_w_before).abs().max().item()), 0.0)
        self.assertGreater(float((m.v_rl_mgn_head.net[-1].weight - vrl_m_before).abs().max().item()), 0.0)

        # Phase B: Unfreeze PPO + hl_critic_ramp_m helper sanity (zero div-by-zero; v_search & obs stay 0.0 frozen!)
        for ramp_m in (0.0, 5.0):
            vlr, plr, eff_vgs = compute_arkos22_lr_and_vgs(
                total_dec=22_500_000,
                update_idx=230,
                in_critic_warmup=False,
                had_critic_warmup=True,
                pol_unfreeze_update_idx=204,
                pol_unfreeze_dec=20_000_000,
                lr_max=2.5e-6,
                lr_min=8.0e-7,
                warmup_updates=64,
                schedule_decisions=320_000_000,
                decay_start_frac=0.50,
                native_vgs=0.15,
                vgs_ramp_m=ramp_m,
            )
            self.assertGreater(vlr, 0.0)
            self.assertGreater(plr, 0.0)
            self.assertAlmostEqual(eff_vgs, 0.15 if ramp_m == 0.0 else 0.075, places=6)

        set_arkos22_critic_warmup_mode(m, False, native_vgs=0.15)
        vs_before = m.v_search_win_head.net[-1].weight.detach().clone()
        obs_before = m.obs_win_head.net[-1].weight.detach().clone()
        pol_before = m.pol_tail[-1].weight.detach().clone()
        st_ppo = ppo_update_v21(
            m,
            opt,
            buf,
            rng,
            minibatch_size=4,
            epochs=1,
            clip_eps=0.2,
            val_coef=0.50,
            mgn_coef=0.25,
            ent_coef=0.0012,
            logit_z_coef=0.0015,
            intra_logit_z_weight=0.05,
            max_grad_norm=1.5,
            target_kl=0.03,
            use_bf16=False,
            freeze_policy=False,
        )
        self.assertEqual(st_ppo["nan_skips"], 0)
        self.assertTrue(np.isfinite(st_ppo["loss_pol"]) and np.isfinite(st_ppo["loss_val"]))
        self.assertEqual(float((m.v_search_win_head.net[-1].weight - vs_before).abs().max().item()), 0.0)
        self.assertEqual(float((m.obs_win_head.net[-1].weight - obs_before).abs().max().item()), 0.0)
        self.assertGreater(float((m.pol_tail[-1].weight - pol_before).abs().max().item()), 0.0)

    def test_3_strict_init_from_migration_and_fail_closed(self) -> None:
        tb = _to_t(self.sb)
        pk = int(self.sb["pack_len"])

        # 3a. Synthetic HL-Gauss -> MSE migration
        torch.manual_seed(909)
        src = build_arkos22_es_model("base", val_enc_grad_scale=0.08, vrl_head_type="hl_gauss").eval()
        with tempfile.TemporaryDirectory() as td:
            p_src = Path(td) / "src_hlg.pt"
            save_arkos22_checkpoint(p_src, src)
            dst, _meta, skipped = load_arkos22_init_from_ckpt(
                p_src, self.dev, target_vrl_head_type="mse", val_enc_grad_scale=0.10, use_ema=True
            )
            dst.eval()
            self.assertEqual(dst.vrl_head_type, "mse")
            self.assertAlmostEqual(dst.cfg.val_enc_grad_scale, 0.10, places=6)
            self.assertEqual(len(skipped), 8)
            for k in skipped:
                self.assertTrue(k.startswith(("v_rl_win_head.", "v_rl_mgn_head.")))
            # 100% of non-v_rl_head keys bit-exact 0.00e+00!
            src_sd, dst_sd = src.state_dict(), dst.state_dict()
            for k, v in dst_sd.items():
                if k in skipped:
                    continue
                self.assertEqual(float((v - src_sd[k]).abs().max().item()), 0.0, msg=f"Mismatch on key {k}")
            with torch.no_grad():
                lp_s = src.forward_policy_only(tb, pack_len=pk)["logp"]
                lp_d = dst.forward_policy_only(tb, pack_len=pk)["logp"]
                vo_d = dst.forward_value_only(tb, pack_len=pk, value_head="rl")
            self.assertEqual(float((lp_s - lp_d).abs().max().item()), 0.0)
            self.assertLess(float(vo_d["v_win"].abs().max().item()), 0.15)
            self.assertEqual(float(dst.v_rl_win_head.net[-1].bias.abs().max().item()), 0.0)

            # Fail-closed on corrupted/missing non-v_rl key!
            raw = torch.load(str(p_src), map_location="cpu", weights_only=False)
            raw["model"]["pol_in.weight"] = raw["model"]["pol_in.weight"][:, :4]
            p_bad = Path(td) / "bad_shape.pt"
            torch.save(raw, str(p_bad))
            with self.assertRaises((ValueError, RuntimeError)):
                load_arkos22_init_from_ckpt(
                    p_bad, self.dev, target_vrl_head_type="mse", val_enc_grad_scale=0.0, use_ema=False
                )

        # 3b. Real read-only S1_pure55b/distill_ema.pt migration (if present on disk!)
        if S1_PURE55B_PT.exists():
            src_real, _ = load_arkos22_checkpoint(S1_PURE55B_PT, self.dev, use_ema=True)
            src_real.eval()
            dst_real, _meta, skipped_r = load_arkos22_init_from_ckpt(
                S1_PURE55B_PT, self.dev, target_vrl_head_type="mse", val_enc_grad_scale=0.0, use_ema=True
            )
            dst_real.eval()
            self.assertEqual(len(skipped_r), 8)
            with torch.no_grad():
                lp_r0 = src_real.forward_policy_only(tb, pack_len=pk)["logp"]
                lp_r1 = dst_real.forward_policy_only(tb, pack_len=pk)["logp"]
            self.assertEqual(float((lp_r0 - lp_r1).abs().max().item()), 0.0)

    def test_4_save_load_eval_ladder_three_gen_and_run_macro_v5(self) -> None:
        torch.manual_seed(1111)
        m = build_arkos22_es_model("base", val_enc_grad_scale=0.0, vrl_head_type="mse").eval()
        with torch.no_grad():
            m.v_rl_win_head.net[-1].weight.mul_(10.0)
            m.v_rl_win_head.net[-1].bias.fill_(0.1)
            m.v_rl_mgn_head.net[-1].weight.mul_(10.0)
            m.v_rl_mgn_head.net[-1].bias.fill_(-0.2)
        tb = _to_t(self.sb)
        pk = int(self.sb["pack_len"])
        with torch.no_grad():
            ref = m.forward_joint_pqv(tb, pack_len=pk, value_head="rl")

        with tempfile.TemporaryDirectory() as td:
            p_ckpt = Path(td) / "mse_ckpt.pt"
            save_arkos22_train_ckpt(p_ckpt, m, meta={"total_decisions": 1234})

            # Canonical loader
            m1, meta1 = load_arkos22_checkpoint(p_ckpt, self.dev, use_ema=True)
            self.assertEqual(m1.vrl_head_type, "mse")
            self.assertEqual(meta1["vrl_head_type"], "mse")

            # Auto-detect fallback when vrl_head_type omitted from header & cfg
            raw = torch.load(str(p_ckpt), map_location="cpu", weights_only=False)
            raw.pop("vrl_head_type", None)
            raw["cfg"].pop("vrl_head_type", None)
            p_nodet = Path(td) / "mse_autodet.pt"
            torch.save(raw, str(p_nodet))
            m_auto, meta_auto = load_arkos22_checkpoint(p_nodet, self.dev, use_ema=True)
            self.assertEqual(m_auto.vrl_head_type, "mse")
            self.assertEqual(meta_auto["vrl_head_type"], "mse")

            # eval_ladder.load_any_model & three_gen_opponents & run_macro_v5.load_search_checkpoint
            m_el, kind_el, _ = eval_ladder.load_any_model(p_ckpt, self.dev, use_ema=True)
            self.assertEqual(kind_el, "arkos22")
            self.assertEqual(m_el.vrl_head_type, "mse")

            m_3g, ver_3g, _ = load_any_generation_model(p_ckpt, self.dev, use_ema=True)
            self.assertEqual(ver_3g, 21)
            self.assertEqual(m_3g.vrl_head_type, "mse")

            m_rm, _ = rmv5.load_search_checkpoint(p_ckpt, self.dev, use_ema=True)
            self.assertEqual(m_rm.vrl_head_type, "mse")

            ref_sd = m.state_dict()
            for name_chk, m_chk, tol in (
                ("canonical", m1, 0.0),
                ("autodetect", m_auto, 0.0),
                ("eval_ladder", m_el, 0.0),
                ("three_gen", m_3g, 5e-6),  # requires_grad_(False) allows 1-ULP CPU kernel dispatch (x20 for v_mgn)
                ("run_macro_v5", m_rm, 0.0),
            ):
                chk_sd = m_chk.state_dict()
                wdiff = max(float((chk_sd[k] - ref_sd[k]).abs().max().item()) for k in ref_sd)
                self.assertEqual(wdiff, 0.0, f"{name_chk} weight mismatch")
                m_chk.eval()
                with torch.no_grad():
                    o = m_chk.forward_joint_pqv(tb, pack_len=pk, value_head="rl")
                self.assertLessEqual(float((o["logp"] - ref["logp"]).abs().max().item()), tol, name_chk)
                self.assertLessEqual(float((o["v_win"] - ref["v_win"]).abs().max().item()), tol, name_chk)
                self.assertLessEqual(float((o["v_mgn"] - ref["v_mgn"]).abs().max().item()), tol, name_chk)

            # run_macro_v5 default routes to MSE v_rl (0.00e+00), explicit use_vsearch=True still fails closed!
            v_def, _, _, _ = rmv5._forward_v21_value_only(m_rm, self.sb, self.dev, False, use_vsearch=None)
            v_ref = (
                rmv5.blend_leaf_value(ref["v_win"], ref["v_mgn"], leaf_mgn_w=0.15, score_center=0.0, score_scale=20.0)
                .cpu()
                .numpy()
                .reshape(-1)
            )
            self.assertEqual(float(np.abs(v_def - v_ref).max()), 0.0)
            with self.assertRaises(ValueError):
                rmv5._assert_has_vsearch(m_rm, True)

            # Live single search on MSE checkpoint
            sp = rmv5.build_v5_macro_spec(
                preset="v8_macro_fast",
                enc_v21=True,
                enc_v20=False,
                collect_history=True,
                overrides={
                    "num_worlds": 2,
                    "opening_worlds": 2,
                    "endgame_worlds": 2,
                    "horizon_turns": 2,
                    "opening_horizon_turns": 2,
                    "endgame_horizon_turns": 2,
                    "max_rollout_steps": 24,
                    "verify_extra_worlds": 0,
                    "verify_stage3_worlds": 0,
                    "halving_first_worlds": 0,
                    "macro_pac_t_stop": 0.0,
                    "macro_low_roi_worlds": 0,
                    "macro_late_boost_worlds": 0,
                    "macro_selective_3ply_me_cands": 0,
                    "max_cands": 2,
                    "opening_max_cands": 2,
                    "time_budget_ms": 0,
                },
            )
            sr, _stats = rmv5.run_single_macro_search(
                self.envs[0], m_rm, sp, self.dev, det_seed=20370590, num_threads=1, use_bf16=False, use_vsearch=None
            )
            self.assertIn("chosen_idx", sr)

    def test_5_reverse_default_hl_gauss_unchanged_and_invalid_rejected(self) -> None:
        torch.manual_seed(55)
        cfg_def = arkos22_config_from_preset("base")
        self.assertEqual(cfg_def.vrl_head_type, "hl_gauss")
        m_def = Arkos22ESNet(cfg_def).eval()
        self.assertIsInstance(m_def.v_rl_win_head, _HLGaussHead)
        self.assertIsInstance(m_def.v_rl_mgn_head, _HLGaussHead)

        tb = _to_t(self.sb)
        pk = int(self.sb["pack_len"])
        with torch.no_grad():
            jnt = m_def.forward_joint_pqv(tb, pack_len=pk, value_head="rl")
        rw = torch.linspace(-0.8, 0.8, int(self.sb["batch_size"]))
        rm = torch.linspace(-20.0, 20.0, int(self.sb["batch_size"]))
        td = torch.ones_like(rw)
        l1_w, l1_m = m_def.vrl_value_loss(jnt, rw, rm, mask=td)
        l2_w, l2_m = m_def.hl_gauss_loss(jnt["val_logits"], rw, jnt["mgn_logits"], rm, mask=td)
        self.assertEqual(float((l1_w - l2_w).abs().item()), 0.0)
        self.assertEqual(float((l1_m - l2_m).abs().item()), 0.0)

        with self.assertRaises(ValueError):
            Arkos22Config(vrl_head_type="unknown_head")
        with self.assertRaises(ValueError):
            build_arkos22_es_model("base", vrl_head_type="categorical")


if __name__ == "__main__":
    unittest.main(verbosity=2)
