#!/usr/bin/env python3
"""Pure-CPU Bidirectional Regression Test Suite for V7-Turbo Search & 2-Runner Pipeline.

Verifies:
  1. Forward: `v7_turbo`, `v7_turbo_fast`, `v7_turbo_hq` presets bind all 13 new Rust
     `MacroConfig` fields cleanly and run end-to-end with a real checkpoint (`ema_600M.pt`).
  2. Forward: True-CRN mirror A/A (`v7_turbo` vs `v7_turbo`) achieves exact `paired_vp == 0.0`.
  3. Forward: Dual-runner ping-pong pipelining (`pipeline_runners=2`) produces bit-exact
     identical per-game maps, scores, paired VP, and telemetry as `pipeline_runners=1`
     even on a non-multiple-of-25 deal count (`n_deals=6` on `25maps`, `split=3`).
  4. Forward: `_expand_map_pool_for_split` matches Rust `parse_map_pool` map order.
  5. Reverse (no regression): `v43_fast` and all legacy presets keep all 13 new fields
     OFF/default and produce bit-exact identical outputs when new keys are omitted vs
     explicitly set to defaults.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (REPO_ROOT / "py_ext").resolve()
for _p in (str(REPO_ROOT), str(PY_EXT_DIR)):
    if os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import torch

torch.set_num_threads(2)

import arknova_rs
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.run_macro_v5 import (
    _expand_map_pool_for_split,
    _rotate_list,
    assert_isolated_arknova_rs,
    build_v5_macro_spec,
    run_macro_v5_h2h,
)

CKPT_PATH = Path("/root/arknova-rs/runs/arkos20_v4_20m_stage2_v2_local/ema_600M.pt")
CPU = torch.device("cpu")

NEW_V7_KEYS_DEFAULTS = {
    "rollout_skip_trivial_frames": False,
    "sub_horizon_turns": 0,
    "sub_num_worlds": 0,
    "sub_opp_reply_cands": -1,
    "endgame_opp_reply_cands": -1,
    "sub_skip_p1_thresh": 0.0,
    "discard_skip_p1_thresh": 0.0,
    "cand_min_ratio": 0.0,
    "cand_cum_prob": 0.0,
    "screen_horizon_turns": 0,
    "screen_worlds": 0,
    "screen_top_k": 2,
    "screen_t_stop": 0.0,
    "race_eps": 0.0,
}

_CACHED_MODEL = None


def _get_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        assert CKPT_PATH.is_file(), f"Missing real checkpoint: {CKPT_PATH}"
        net, _meta = load_ppo_checkpoint(CKPT_PATH, CPU, use_ema=True)
        net.eval()
        _CACHED_MODEL = net
    return _CACHED_MODEL


class TestV7TurboBidirectional(unittest.TestCase):
    def test_01_isolated_so_and_presets_contract(self):
        so = assert_isolated_arknova_rs()
        self.assertEqual(so.parent, PY_EXT_DIR)

        # Forward: all 3 v7_turbo presets build cleanly with expected flags
        for preset in ("v7_turbo", "v7_turbo_fast", "v7_turbo_hq"):
            sp = build_v5_macro_spec(preset=preset)
            self.assertEqual(sp["kind"], "macro")
            self.assertTrue(sp["rollout_skip_trivial_frames"])
            self.assertEqual(sp["frame_scope"], 2)
            self.assertEqual(sp["opp_reply_cands"], 2)
            self.assertGreater(sp["sub_horizon_turns"], 0)
            self.assertGreater(sp["race_eps"], 0.0)
            self.assertGreater(sp["cand_cum_prob"], 0.0)
            self.assertEqual(sp["screen_horizon_turns"], 0)
            # Validate Rust PyO3 accepts the spec without error
            runner = arknova_rs.MacroH2HRunner(
                [(20287001, 0)],
                sp,
                sp,
                det_base_seed=20287001,
                num_threads=1,
                max_batch_size=64,
                use_py_rng=False,
                map_pool=["map0"],
                max_seats=2,
            )
            self.assertIsNotNone(runner)

        # Reverse: existing production presets do NOT enable any v7_turbo options
        for legacy in ("v43_fast", "v43_titan", "e0", "light", "m0b", "greedy"):
            sp = build_v5_macro_spec(preset=legacy)
            for k, default_v in NEW_V7_KEYS_DEFAULTS.items():
                self.assertEqual(
                    sp.get(k, default_v),
                    default_v,
                    f"Legacy preset {legacy!r} mutated default for {k!r}: {sp.get(k)!r}",
                )

    def test_02_map_pool_expansion_matches_rust(self):
        exp25 = _expand_map_pool_for_split(["25maps"])
        self.assertIsNotNone(exp25)
        self.assertEqual(len(exp25), 25)
        exp10 = _expand_map_pool_for_split(["10maps"])
        self.assertIsNotNone(exp10)
        self.assertEqual(len(exp10), 10)
        self.assertEqual(_rotate_list(["a", "b", "c"], 1), ["b", "c", "a"])
        self.assertEqual(_rotate_list(["a", "b", "c"], 4), ["b", "c", "a"])
        # Unexpanded aliases return None -> graceful fallback to single runner
        self.assertIsNone(_expand_map_pool_for_split(["orig8"]))

    def test_03_pipeline_2_vs_1_bit_exact_and_mirror_aa_zero(self):
        model = _get_model()

        class _RowInvariantWrapper:
            """Evaluates each batch item at B=1 using the REAL checkpoint so CPU BLAS GEMM
            tiling never varies with batch size B (isolates pure algorithmic/pipelining parity)."""

            def __init__(self, m):
                self._m = m
                self.encoder_version = getattr(m, "encoder_version", 18)
                self.enc_v20 = getattr(m, "enc_v20", False)
                self.use_v20_public_history = getattr(m, "use_v20_public_history", False)
                self.max_seats = getattr(m, "max_seats", 2)

            def forward_act(self, tbatch, pack_len=None, need_value=False):
                bsz = int(tbatch["scalars"].shape[0])
                counts = tbatch["counts"]
                lps = []
                off = 0
                with torch.inference_mode():
                    for i in range(bsz):
                        c = int(counts[i].item())
                        s0, s1 = off, off + c
                        off = s1
                        sub = {}
                        for k, v in tbatch.items():
                            if k == "counts":
                                sub[k] = v[i : i + 1]
                            elif k == "owner":
                                sub[k] = torch.zeros((c,), dtype=v.dtype)
                            elif k.startswith("option_"):
                                sub[k] = v[s0:s1]
                            else:
                                sub[k] = v[i : i + 1]
                        lp_i, _, _ = self._m.forward_act(sub, pack_len=pack_len, need_value=False)
                        lps.append(lp_i.reshape(-1))
                return torch.cat(lps, dim=0), None, None

            def forward_value(self, tbatch, pack_len=None, obs_only=False, **kw):
                bsz = int(tbatch["scalars"].shape[0])
                vws, vms = [], []
                with torch.inference_mode():
                    for i in range(bsz):
                        sub = {k: v[i : i + 1] for k, v in tbatch.items()}
                        vw_i, vm_i = self._m.forward_value(sub, pack_len=pack_len, obs_only=obs_only)
                        vws.append(vw_i)
                        vms.append(vm_i)
                return torch.cat(vws, dim=0), torch.cat(vms, dim=0)

        w_model = _RowInvariantWrapper(model)
        # Lightweight real v7_turbo spec exercising ALL 13 new Rust features on real checkpoint
        turbo_small = dict(build_v5_macro_spec(preset="v7_turbo"))
        turbo_small.update(
            frame_scope=1,
            opp_reply_cands=0,
            num_worlds=2,
            opening_worlds=2,
            endgame_worlds=2,
            horizon_turns=3,
            opening_horizon_turns=3,
            sub_horizon_turns=1,
            sub_num_worlds=2,
            screen_horizon_turns=1,
            screen_worlds=2,
            screen_top_k=2,
            screen_t_stop=1.8,
            max_cands=4,
            opening_max_cands=4,
            skip_p1_thresh=0.55,
            turn_skip_p1_thresh=0.55,
            endgame_skip_p1_thresh=0.55,
            endgame_horizon_turns=3,
            v5_exact_post_crossing=False,
            sub_skip_p1_thresh=0.45,
            discard_skip_p1_thresh=0.45,
            race_max_worlds=2,
        )

        # n_deals=3 on 25maps -> split=1 + 2 (odd & non-multiple of 25!), exercises map rotation + pipelining
        res1 = run_macro_v5_h2h(
            "v7_pipe1",
            w_model,
            w_model,
            CPU,
            spec_a=turbo_small,
            spec_b=turbo_small,
            n_deals=3,
            seed_base=20287010,
            map_pool=["25maps"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=1,
        )
        res2 = run_macro_v5_h2h(
            "v7_pipe2",
            w_model,
            w_model,
            CPU,
            spec_a=turbo_small,
            spec_b=turbo_small,
            n_deals=3,
            seed_base=20287010,
            map_pool=["25maps"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=2,
        )

        # 1) Mirror A/A exact CRN symmetry: paired_vp == 0.000
        self.assertEqual(res1["n_games"], 6)
        self.assertEqual(res1["failed"], 0)
        self.assertEqual(res1["truncated"], 0)
        self.assertAlmostEqual(res1["paired_vp"], 0.0, places=9)
        self.assertAlmostEqual(res1["paired_wr"], 0.5, places=9)
        self.assertAlmostEqual(res2["paired_vp"], 0.0, places=9)

        # 2) pipeline_runners=2 is BIT-EXACT identical to pipeline_runners=1 on every game!
        self.assertEqual(len(res1["per_game"]), len(res2["per_game"]))
        for g1, g2 in zip(res1["per_game"], res2["per_game"]):
            self.assertEqual(g1["seed"], g2["seed"])
            self.assertEqual(g1["map"], g2["map"])
            self.assertEqual(g1["seat_a"], g2["seat_a"])
            self.assertEqual(g1["scores"], g2["scores"])
            self.assertEqual(g1["margin_a"], g2["margin_a"])
        self.assertEqual(res1["perf"]["a_pol_states"], res2["perf"]["a_pol_states"])
        self.assertEqual(res1["perf"]["a_val_states"], res2["perf"]["a_val_states"])
        self.assertEqual(res1["perf"]["b_pol_states"], res2["perf"]["b_pol_states"])
        self.assertEqual(res1["perf"]["b_val_states"], res2["perf"]["b_val_states"])

    def test_04_reverse_v43_legacy_exact_parity_when_new_keys_off(self):
        model = _get_model()
        base = dict(build_v5_macro_spec(preset="v43_fast"))
        base.update(
            num_worlds=2,
            opening_worlds=2,
            endgame_worlds=2,
            horizon_turns=3,
            opening_horizon_turns=3,
            verify_extra_worlds=0,
            verify_stage3_worlds=0,
            skip_p1_thresh=0.65,
            max_cands=3,
            opening_max_cands=3,
        )
        for k in NEW_V7_KEYS_DEFAULTS:
            base.pop(k, None)
        explicit_off = dict(base)
        explicit_off.update(NEW_V7_KEYS_DEFAULTS)

        r_omit = run_macro_v5_h2h(
            "legacy_omit",
            model,
            model,
            CPU,
            spec_a=base,
            spec_b=base,
            n_deals=2,
            seed_base=20287030,
            map_pool=["map0", "plan11"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=1,
        )
        r_off = run_macro_v5_h2h(
            "legacy_off",
            model,
            model,
            CPU,
            spec_a=explicit_off,
            spec_b=explicit_off,
            n_deals=2,
            seed_base=20287030,
            map_pool=["map0", "plan11"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=1,
        )
        self.assertEqual(r_omit["per_game"], r_off["per_game"])
        self.assertEqual(r_omit["perf"]["a_pol_states"], r_off["perf"]["a_pol_states"])
        self.assertEqual(r_omit["perf"]["a_val_states"], r_off["perf"]["a_val_states"])
        self.assertAlmostEqual(r_omit["paired_vp"], 0.0, places=9)

    def test_05_merge_same_model_exact_parity_and_side_attribution(self):
        model = _get_model()

        class _RowInv:
            def __init__(self, m):
                self._m = m
                self.encoder_version = getattr(m, "encoder_version", 18)
                self.enc_v20 = getattr(m, "enc_v20", False)
                self.use_v20_public_history = getattr(m, "use_v20_public_history", False)
                self.max_seats = getattr(m, "max_seats", 2)

            def forward_act(self, tbatch, pack_len=None, need_value=False):
                bsz = int(tbatch["scalars"].shape[0])
                counts = tbatch["counts"]
                offs = [0]
                for c in counts.tolist():
                    offs.append(offs[-1] + int(c))
                lps = []
                with torch.no_grad():
                    for i in range(bsz):
                        a, b = offs[i], offs[i + 1]
                        sub = {}
                        for k, v in tbatch.items():
                            if k == "owner":
                                sub[k] = torch.zeros((b - a,), dtype=v.dtype, device=v.device)
                            elif k.startswith("option_"):
                                sub[k] = v[a:b]
                            else:
                                sub[k] = v[i : i + 1]
                        lp_i, _, _ = self._m.forward_act(sub, pack_len=pack_len, need_value=False)
                        lps.append(lp_i)
                return torch.cat(lps, dim=0), None, None

            def forward_value(self, tbatch, pack_len=None, obs_only=False, **kw):
                bsz = int(tbatch["scalars"].shape[0])
                vws, vms = [], []
                with torch.inference_mode():
                    for i in range(bsz):
                        sub = {k: v[i : i + 1] for k, v in tbatch.items()}
                        vw_i, vm_i = self._m.forward_value(sub, pack_len=pack_len, obs_only=obs_only)
                        vws.append(vw_i)
                        vms.append(vm_i)
                return torch.cat(vws, dim=0), torch.cat(vms, dim=0)

        w_model = _RowInv(model)
        sp_small = dict(build_v5_macro_spec(preset="v7_turbo"))
        sp_small.update(
            frame_scope=1, opp_reply_cands=0,
            num_worlds=2, opening_worlds=2, endgame_worlds=2,
            horizon_turns=3, opening_horizon_turns=3, sub_horizon_turns=1, sub_num_worlds=2,
            max_cands=3, opening_max_cands=3, skip_p1_thresh=0.55, turn_skip_p1_thresh=0.55, endgame_skip_p1_thresh=0.55, endgame_horizon_turns=3, v5_exact_post_crossing=False,
            race_max_worlds=4, race_batch_worlds=2, race_eps=0.08,
        )
        r_sep = run_macro_v5_h2h(
            "merge_off", w_model, w_model, CPU,
            spec_a=sp_small, spec_b=sp_small, n_deals=2, seed_base=20287040,
            map_pool=["map0", "plan11"], num_threads=2, max_batch_size=128,
            use_bf16=False, cuda_graph=False, pipeline_runners=1, merge_same_model=False,
        )
        r_mrg = run_macro_v5_h2h(
            "merge_on", w_model, w_model, CPU,
            spec_a=sp_small, spec_b=sp_small, n_deals=2, seed_base=20287040,
            map_pool=["map0", "plan11"], num_threads=2, max_batch_size=128,
            use_bf16=False, cuda_graph=False, pipeline_runners=1, merge_same_model=True,
        )
        self.assertEqual(r_sep["per_game"], r_mrg["per_game"])
        self.assertEqual(r_sep["perf"]["a_pol_states"], r_mrg["perf"]["a_pol_states"])
        self.assertEqual(r_sep["perf"]["b_pol_states"], r_mrg["perf"]["b_pol_states"])
        self.assertEqual(r_sep["perf"]["a_val_states"], r_mrg["perf"]["a_val_states"])
        self.assertEqual(r_sep["perf"]["b_val_states"], r_mrg["perf"]["b_val_states"])
        self.assertEqual(r_mrg["perf"]["a_pol_states"], r_mrg["perf"]["b_pol_states"])
        self.assertAlmostEqual(r_mrg["paired_vp"], 0.0, places=9)

    def test_06_enable_fast_inference_parity_statedict_and_train_invalidation(self):
        from python.ppo.buffers import PinnedStagingBuffer
        import numpy as np

        model = _get_model()
        model.eval()
        sd_keys_before = list(model.state_dict().keys())
        sd_snap = {k: v.clone() for k, v in model.state_dict().items()}

        sp = build_v5_macro_spec(preset="m0b")
        runner = arknova_rs.MacroH2HRunner(
            [(20287050, 0), (20287050, 1)], sp, sp, det_base_seed=20287050,
            num_threads=1, max_batch_size=32, use_py_rng=False, map_pool=["map0"], max_seats=2,
        )
        buf = PinnedStagingBuffer(32, encoder_version=18, max_seats=2, privileged=True, option_cap=8192, pin_memory=False)
        m = runner.next_batch_into(buf.rust_dict, None)
        self.assertIsNotNone(m)
        _, kind, bs, tot_opts, pk, _ = m
        self.assertEqual(kind, "policy")
        batch = buf.to_gpu(CPU, n=bs, m=tot_opts, pack_len=pk, include_priv=False, include_options=True)

        with torch.no_grad():
            lp_std, _, _ = model.forward_act(batch, pack_len=pk, need_value=False)

        # Forward: enable_fast_inference() adds ZERO state_dict keys and matches FP32 within 1e-4
        model.enable_fast_inference(use_bf16=False)
        self.assertIsNotNone(model._fast_infer_cache)
        self.assertEqual(list(model.state_dict().keys()), sd_keys_before)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, sd_snap[k]), f"state_dict mutated for {k}")

        with torch.no_grad():
            lp_fast, _, _ = model.forward_act(batch, pack_len=pk, need_value=False)
        max_diff = (lp_fast - lp_std).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"CPU FP32 fast_inference drift too large: {max_diff}")

        # Reverse: train(True) auto-invalidates cache and disables cleanly; eval() + disable restores 0.00e+00 parity
        model.train(True)
        self.assertIsNone(model._fast_infer_cache)
        model.eval()
        with torch.no_grad():
            lp_after = model.forward_act(batch, pack_len=pk, need_value=False)[0]
        self.assertEqual((lp_after - lp_std).abs().max().item(), 0.0)

        # Explicit disable also restores 0.00e+00 parity
        model.enable_fast_inference(use_bf16=False)
        model.disable_fast_inference()
        self.assertIsNone(model._fast_infer_cache)
        with torch.no_grad():
            lp_dis = model.forward_act(batch, pack_len=pk, need_value=False)[0]
        self.assertEqual((lp_dis - lp_std).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
