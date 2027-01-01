"""Bidirectional Pure-CPU Regression Tests for Arkos 2.2 `v_search` Default Routing & Fail-Closed Guard.

Strictly PURE CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).

Verifies the Stage-4 fix intercepted in #199 §3 / #200:
  - Positive (Default Routing & Fail-Closed Protection):
    1. `_arkos22_value_head(None) == "rl"`, `_arkos22_value_head(False) == "rl"`,
       `_arkos22_value_head(True) == "search"`.
    2. `_forward_v21_value_only` & `_forward_v21_policy_value` with `use_vsearch=None` or `False`
       route strictly to `value_head="rl"` (`0.00e+00` parity with direct `model.forward_*(..., value_head="rl")`)
       across eager and `Arkos22GraphRunner` paths.
    3. Explicit `use_vsearch=True` on ANY untrained `Arkos22ESNet` (fresh `base`, `wide_trunk`,
       `small_policy_init=False`, degenerate zero head, explicit `v_search_trained=False`, AND real
       read-only `distill_ema.pt` / `ema_120M.pt` if present) fails closed with `ValueError` in
       `_assert_has_vsearch`, `_forward_v21_value_only`, `_forward_v21_policy_value`,
       `run_single_macro_search`, and `run_macro_v5_h2h` (both Seat A and Seat B).
  - Reverse (No False Positives & Legacy Backward Compatibility):
    4. Legitimately fitted `v_search` heads pass cleanly with `use_vsearch=True` and match
       `value_head="search"` to `0.00e+00` (distinct from `value_head="rl"`):
         - Full trained weights (copied from trained `v_rl_*` scale),
         - Real 1-step AdamW `hl_gauss_loss` update at `lr=3e-5`,
         - Head-only linear calibration (frozen `v_search_block`),
         - Checkpoint metadata roundtrip `extra={"v_search_trained": True}` via `load_search_checkpoint`.
    5. Version-counter invalidation: mutating a previously verified `v_search` head to zeros
       immediately invalidates the O(1) cache and raises `ValueError`.
    6. Live pure-CPU `run_macro_v5_h2h` (untrained `Arkos22ESNet` with default `use_vsearch_a=None`)
       succeeds cleanly and records `"value_head_a": "rl"`; live `run_single_macro_search` with
       fitted `v_search` and `use_vsearch=True` succeeds cleanly.
    7. Frozen `4.5B` (`FastArkNovaPPONet`, if present) keeps untouched legacy `_assert_has_vsearch` semantics.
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

torch_threads = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "2")))

import numpy as np
import torch

torch.set_num_threads(max(1, torch_threads))

import arknova_rs

from python.ppo.model_arkos22 import (
    Arkos22Config,
    Arkos22ESNet,
    arkos22_config_from_preset,
    save_arkos22_checkpoint,
)
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
from python.search import run_macro_v5 as rmv5

DISTILL_EMA_PT = REPO_ROOT / "runs/a22_p1_gate_wide_trunk_v3/stage1_dagger_50m/distill_ema.pt"
EMA_120M_PT = REPO_ROOT / "runs/a22_p1_gate_wide_trunk_v3/stage2_ppo_320m/ema_120M.pt"
CKPT_45B_V18 = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")


def _make_real_envs(seed: int = 20369501) -> list[arknova_rs.ParityEnv]:
    envs = []
    for offset, steps in ((0, 14), (1, 22)):
        env = arknova_rs.ParityEnv(seed=seed + offset, use_py_rng=False, map_name="plana")
        for s in range(steps):
            if env.is_over():
                break
            n_opt = len(env.legal_keys_json())
            if n_opt <= 0:
                break
            env.step(s % n_opt)
        if not env.is_over():
            envs.append(env)
    assert len(envs) == 2
    return envs


def _fit_vsearch_weights_realistic(model: Arkos22ESNet, *, touch_block: bool = True) -> None:
    """Populate realistic trained-scale `v_search` weights distinct from `v_rl`."""
    g = torch.Generator().manual_seed(12345)
    with torch.no_grad():
        if touch_block:
            model.v_search_block.ls.copy_(0.25 + 0.04 * torch.randn(model.v_search_block.ls.shape, generator=g))
            model.v_search_out[2].weight.copy_(
                1.0 + 0.03 * torch.randn(model.v_search_out[2].weight.shape, generator=g)
            )
        model.v_search_win_head.net[-1].weight.copy_(
            0.028 * torch.randn(model.v_search_win_head.net[-1].weight.shape, generator=g)
        )
        model.v_search_win_head.net[-1].bias.copy_(
            0.012 * torch.randn(model.v_search_win_head.net[-1].bias.shape, generator=g)
        )
        model.v_search_mgn_head.net[-1].weight.copy_(
            0.026 * torch.randn(model.v_search_mgn_head.net[-1].weight.shape, generator=g)
        )
        model.v_search_mgn_head.net[-1].bias.copy_(
            0.008 * torch.randn(model.v_search_mgn_head.net[-1].bias.shape, generator=g)
        )


def _tiny_smoke_v21_spec() -> dict:
    return rmv5.build_v5_macro_spec(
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


class TestArkos22VSearchGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.dev = torch.device("cpu")
        self.envs = _make_real_envs()
        self.sb = arknova_rs.encode_v21_batch_slabs(self.envs, privileged=True, include_options=True)
        self.sc_vec = np.array([3.5, -5.0], dtype=np.float32)

    def test_1_default_routing_uses_rl_with_exact_parity(self) -> None:
        self.assertEqual(rmv5._arkos22_value_head(None), "rl")
        self.assertEqual(rmv5._arkos22_value_head(False), "rl")
        self.assertEqual(rmv5._arkos22_value_head(True), "search")

        for preset in ("base", "wide_trunk"):
            torch.manual_seed(2026)
            m = Arkos22ESNet(arkos22_config_from_preset(preset)).eval()
            # Perturb v_rl so it is distinctly non-zero relative to untrained v_search
            with torch.no_grad():
                m.v_rl_win_head.net[-1].weight.mul_(7.0)
                m.v_rl_win_head.net[-1].bias.fill_(0.015)
            cg = Arkos22GraphRunner(m, use_bf16=False, allow_rocm=False, capture_value_graph=True)

            tb = rmv5._v21_to_device(self.sb, self.dev, strip_priv=False)
            pk = int(self.sb["pack_len"])
            with torch.no_grad():
                ref_vo = m.forward_value_only(tb, pack_len=pk, value_head="rl")
                ref_v = (
                    rmv5.blend_leaf_value(
                        ref_vo["v_win"].float(),
                        ref_vo["v_mgn"].float(),
                        leaf_mgn_w=0.15,
                        score_center=self.sc_vec,
                        score_scale=20.0,
                    )
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
                ref_j = m.forward_joint_pqv(tb, pack_len=pk, value_head="rl")
                ref_lp = ref_j["logp"].float().cpu().numpy().reshape(-1)
                ref_jv = (
                    rmv5.blend_leaf_value(
                        ref_j["v_win"].float(),
                        ref_j["v_mgn"].float(),
                        leaf_mgn_w=0.15,
                        score_center=0.0,
                        score_scale=20.0,
                    )
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

            for flag in (None, False):
                self.assertIs(rmv5._assert_has_vsearch(m, flag), flag)
                for runner in (None, cg):
                    v_got, _, _, _ = rmv5._forward_v21_value_only(
                        m,
                        self.sb,
                        self.dev,
                        False,
                        obs_only=False,
                        score_center=self.sc_vec,
                        cg_runner=runner,
                        use_vsearch=flag,
                    )
                    self.assertEqual(float(np.abs(v_got - ref_v).max()), 0.0)
                    lp_got, jv_got, _, _, _ = rmv5._forward_v21_policy_value(
                        m,
                        self.sb,
                        self.dev,
                        False,
                        obs_only=False,
                        cg_runner=runner,
                        use_vsearch=flag,
                    )
                    self.assertEqual(float(np.abs(lp_got - ref_lp).max()), 0.0)
                    self.assertEqual(float(np.abs(jv_got - ref_jv).max()), 0.0)

    def test_2_untrained_vsearch_fails_closed_everywhere(self) -> None:
        configs = [
            ("fresh_base", arkos22_config_from_preset("base")),
            ("fresh_wide_trunk", arkos22_config_from_preset("wide_trunk")),
            ("fresh_no_small_init", Arkos22Config(small_policy_init=False)),
        ]
        sp = _tiny_smoke_v21_spec()
        for label, cfg in configs:
            torch.manual_seed(77)
            m = Arkos22ESNet(cfg).eval()
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    rmv5._assert_has_vsearch(m, True)
                with self.assertRaises(ValueError):
                    rmv5._forward_v21_value_only(
                        m, self.sb, self.dev, False, obs_only=False, use_vsearch=True
                    )
                with self.assertRaises(ValueError):
                    rmv5._forward_v21_policy_value(
                        m, self.sb, self.dev, False, obs_only=False, use_vsearch=True
                    )
                with self.assertRaises(ValueError):
                    rmv5.run_single_macro_search(
                        self.envs[0], m, sp, self.dev, det_seed=20369550, num_threads=1, use_bf16=False, use_vsearch=True
                    )
                with self.assertRaises(ValueError):
                    rmv5.run_macro_v5_h2h(
                        "guard_a",
                        m,
                        m,
                        self.dev,
                        spec_a=sp,
                        spec_b=sp,
                        n_deals=1,
                        seed_base=20369560,
                        num_threads=1,
                        map_pool=["plana"],
                        use_bf16=False,
                        use_vsearch_a=True,
                        use_vsearch_b=None,
                    )
                with self.assertRaises(ValueError):
                    rmv5.run_macro_v5_h2h(
                        "guard_b",
                        m,
                        m,
                        self.dev,
                        spec_a=sp,
                        spec_b=sp,
                        n_deals=1,
                        seed_base=20369560,
                        num_threads=1,
                        map_pool=["plana"],
                        use_bf16=False,
                        use_vsearch_a=None,
                        use_vsearch_b=True,
                    )

        # Degenerate zero-weight v_search head MUST fail closed even if v_search_trained=True
        m_zero = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
        with torch.no_grad():
            m_zero.v_search_win_head.net[-1].weight.zero_()
            m_zero.v_search_win_head.net[-1].bias.zero_()
        m_zero.v_search_trained = True
        with self.assertRaises(ValueError):
            rmv5._assert_has_vsearch(m_zero, True)

        # Explicit metadata v_search_trained=False MUST fail closed even if weights look trained
        m_flag_false = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
        _fit_vsearch_weights_realistic(m_flag_false)
        with tempfile.TemporaryDirectory() as td:
            p_false = Path(td) / "vsearch_false.pt"
            save_arkos22_checkpoint(p_false, m_flag_false, extra={"v_search_trained": False})
            loaded_false, _meta = rmv5.load_search_checkpoint(p_false, self.dev, use_ema=True)
            self.assertIs(getattr(loaded_false, "v_search_trained", None), False)
            with self.assertRaises(ValueError):
                rmv5._assert_has_vsearch(loaded_false, True)

    def test_3_real_stage1_stage2_checkpoints_guard_and_rl_default(self) -> None:
        """Read-only check on real Gate P1-v3 checkpoints if present on disk."""
        for ckpt_p in (DISTILL_EMA_PT, EMA_120M_PT):
            if not ckpt_p.exists():
                continue
            with self.subTest(ckpt=ckpt_p.name):
                m, _meta = rmv5.load_search_checkpoint(ckpt_p, self.dev, use_ema=True)
                m.eval()
                # Explicit use_vsearch=True MUST fail closed on untrained v_search
                with self.assertRaises(ValueError):
                    rmv5._assert_has_vsearch(m, True)
                with self.assertRaises(ValueError):
                    rmv5._forward_v21_value_only(m, self.sb, self.dev, False, use_vsearch=True)
                # Default use_vsearch=None and False MUST succeed and match v_rl exactly
                v_none, _, _, _ = rmv5._forward_v21_value_only(m, self.sb, self.dev, False, use_vsearch=None)
                v_false, _, _, _ = rmv5._forward_v21_value_only(m, self.sb, self.dev, False, use_vsearch=False)
                self.assertEqual(float(np.abs(v_none - v_false).max()), 0.0)
                self.assertTrue(np.all(np.isfinite(v_none)))

    def test_4_trained_vsearch_passes_without_false_positive_and_cache_invalidates(self) -> None:
        # 4a. Full realistic trained weights
        torch.manual_seed(303)
        m = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
        _fit_vsearch_weights_realistic(m, touch_block=True)
        cg = Arkos22GraphRunner(m, use_bf16=False, allow_rocm=False, capture_value_graph=True)

        self.assertIs(rmv5._assert_has_vsearch(m, True), True)
        tb = rmv5._v21_to_device(self.sb, self.dev, strip_priv=False)
        pk = int(self.sb["pack_len"])
        with torch.no_grad():
            ref_vs = m.forward_value_only(tb, pack_len=pk, value_head="search")
            ref_vs_v = (
                rmv5.blend_leaf_value(
                    ref_vs["v_win"].float(),
                    ref_vs["v_mgn"].float(),
                    leaf_mgn_w=0.15,
                    score_center=self.sc_vec,
                    score_scale=20.0,
                )
                .cpu()
                .numpy()
                .reshape(-1)
            )
            ref_j = m.forward_joint_pqv(tb, pack_len=pk, value_head="search")
            ref_j_v = (
                rmv5.blend_leaf_value(
                    ref_j["v_win"].float(),
                    ref_j["v_mgn"].float(),
                    leaf_mgn_w=0.15,
                    score_center=0.0,
                    score_scale=20.0,
                )
                .cpu()
                .numpy()
                .reshape(-1)
            )

        for runner in (None, cg):
            v_s, _, _, _ = rmv5._forward_v21_value_only(
                m, self.sb, self.dev, False, score_center=self.sc_vec, cg_runner=runner, use_vsearch=True
            )
            v_r, _, _, _ = rmv5._forward_v21_value_only(
                m, self.sb, self.dev, False, score_center=self.sc_vec, cg_runner=runner, use_vsearch=None
            )
            self.assertEqual(float(np.abs(v_s - ref_vs_v).max()), 0.0)
            self.assertGreater(float(np.abs(v_s - v_r).max()), 1e-4)

            _lp, jv_s, _, _, _ = rmv5._forward_v21_policy_value(
                m, self.sb, self.dev, False, cg_runner=runner, use_vsearch=True
            )
            self.assertEqual(float(np.abs(jv_s - ref_j_v).max()), 0.0)

        # Cache invalidation: zeroing weights in-place MUST immediately trigger ValueError!
        with torch.no_grad():
            m.v_search_win_head.net[-1].weight.zero_()
        with self.assertRaises(ValueError):
            rmv5._forward_v21_value_only(m, self.sb, self.dev, False, use_vsearch=True)

        # 4b. Head-only fitted v_search (frozen v_search_block ls=0.25 & RMSNorm=1.0) MUST NOT false-positive
        m_ho = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
        _fit_vsearch_weights_realistic(m_ho, touch_block=False)
        self.assertIs(rmv5._assert_has_vsearch(m_ho, True), True)

        # 4c. Real 1-step AdamW HL-Gauss ExIt update from fresh small_policy_init MUST pass cleanly
        torch.manual_seed(99)
        m_step = Arkos22ESNet(arkos22_config_from_preset("base"))
        with self.assertRaises(ValueError):
            rmv5._assert_has_vsearch(m_step, True)
        params = [p for n, p in m_step.named_parameters() if n.startswith("v_search_")]
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
        h_val = torch.randn(32, m_step.cfg.val_hidden)
        vo = m_step.run_value_head_from_shared(h_val, value_head="search")
        lw, lm = m_step.hl_gauss_loss(
            vo["val_logits"],
            torch.linspace(-0.8, 0.8, 32),
            vo["mgn_logits"],
            torch.linspace(-25.0, 25.0, 32),
        )
        opt.zero_grad()
        (lw + lm).backward()
        opt.step()
        m_step.eval()
        self.assertIs(rmv5._assert_has_vsearch(m_step, True), True)

        # 4d. Checkpoint roundtrip with explicit extra={"v_search_trained": True}
        with tempfile.TemporaryDirectory() as td:
            p_true = Path(td) / "vsearch_true.pt"
            save_arkos22_checkpoint(p_true, m_step, extra={"v_search_trained": True})
            loaded_true, _meta = rmv5.load_search_checkpoint(p_true, self.dev, use_ema=True)
            self.assertIs(getattr(loaded_true, "v_search_trained", None), True)
            self.assertIs(rmv5._assert_has_vsearch(loaded_true, True), True)

    def test_5_live_search_and_h2h_and_legacy_reverse_compat(self) -> None:
        sp = _tiny_smoke_v21_spec()
        torch.manual_seed(404)
        m = Arkos22ESNet(arkos22_config_from_preset("base")).eval()

        # Live H2H with UNTRAINED v_search & default use_vsearch=None MUST succeed using value_head="rl"!
        h2h = rmv5.run_macro_v5_h2h(
            "smoke_v21_default_rl",
            m,
            m,
            self.dev,
            spec_a=sp,
            spec_b=sp,
            n_deals=1,
            seed_base=20369580,
            num_threads=1,
            map_pool=["plana"],
            use_bf16=False,
            use_vsearch_a=None,
            use_vsearch_b=None,
        )
        self.assertEqual(h2h["failed"], 0)
        self.assertEqual(h2h["n_games"], 2)
        self.assertIsNone(h2h["use_vsearch_a"])
        self.assertEqual(h2h["value_head_a"], "rl")
        self.assertEqual(h2h["value_head_b"], "rl")

        # Live single search with fitted v_search & use_vsearch=True MUST succeed cleanly!
        _fit_vsearch_weights_realistic(m, touch_block=True)
        sr, _stats = rmv5.run_single_macro_search(
            self.envs[0], m, sp, self.dev, det_seed=20369581, num_threads=1, use_bf16=False, use_vsearch=True
        )
        self.assertIn("chosen_idx", sr)

        # Reverse compatibility: frozen 4.5B FastArkNovaPPONet keeps untouched legacy guard
        if CKPT_45B_V18.exists():
            m45, _ = rmv5.load_search_checkpoint(CKPT_45B_V18, self.dev, use_ema=True)
            self.assertFalse(rmv5._is_arkos22_model(m45))
            self.assertIsNone(rmv5._assert_has_vsearch(m45, None))
            self.assertIs(rmv5._assert_has_vsearch(m45, False), False)
            with self.assertRaises(ValueError):
                rmv5._assert_has_vsearch(m45, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
