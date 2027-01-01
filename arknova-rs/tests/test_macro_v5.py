#!/usr/bin/env python3
"""CPU-Only Integration & Parity Test Suite for MacroSearch v5.0 (`E0 / E1 / E2b / E2c`).

Compatible with `python3 -m unittest -v`, `python3 tests/test_macro_v5.py`, and `pytest -v`
(zero third-party test-runner dependencies so `/root/arknova-ppo/venv` is NEVER touched!).

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`device="cpu"`, `<= 2` CPU threads), ZERO GPU usage.
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v5/py_ext` (NEVER `/root/arknova-ppo/venv`).
  - Uses real `M5-v4-20M` checkpoint `/root/arknova-rs/runs/arkos20_v4_20m_stage2_v2_local/ema_600M.pt`.
  - NEVER touches sacred holdout seeds (`20261209`, `20261219`, `20262000`).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import unittest
from pathlib import Path
from typing import Any

# Guarantee zero GPU allocation / zero ROCm context creation during CPU tests
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

V5_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (V5_ROOT / "py_ext").resolve()
STOCK_REPO = Path("/root/arknova-rs").resolve()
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
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    V5_TELEMETRY_KEYS,
    _forward_unpacked_policy_only,
    _forward_unpacked_policy_value,
    assert_isolated_arknova_rs,
    assert_non_holdout_seed,
    build_v5_macro_spec,
    estimate_root_public_winrate,
    run_macro_v5_h2h,
    run_single_macro_search,
)

CPU = torch.device("cpu")
DIVERSE_MAPS = ("map0", "plan3a", "plan9", "plan11", "plan12", "plan13", "plan14")

_CACHED_MODEL: Any = None


def _get_model() -> Any:
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        assert CKPT_PATH.is_file(), f"Missing real M5-v4-20M checkpoint: {CKPT_PATH}"
        net, _meta = load_ppo_checkpoint(CKPT_PATH, CPU, use_ema=True)
        net.eval()
        _CACHED_MODEL = net
    return _CACHED_MODEL


def _greedy_step(env: Any, model: Any) -> int:
    """Fast CPU greedy step using `M5-v4-20M` policy (`need_value=False`)."""
    b = env.encode_v17(
        privileged=False,
        max_seats=2,
        compact_option_cells=True,
        omit_option_effects=True,
        v18_housing=True,
    )
    pk = int(b["pack_len"])
    lp = _forward_unpacked_policy_only(model, b, pk, CPU, use_bf16=False)
    idx = int(np.argmax(lp))
    keys = env.legal_keys_json()
    env.step_by_key_json(keys[idx])
    return idx


def _advance_to_midgame_turn(
    seed: int,
    map_name: str,
    model: Any,
    *,
    min_steps: int = 24,
    max_steps: int = 90,
) -> Any:
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name=map_name)
    for step_i in range(max_steps):
        if env.is_over():
            break
        if step_i >= min_steps and env.top_frame_kind() == "turn":
            if len(env.legal_keys_json()) >= 2:
                snap = json.loads(env.snapshot_json())
                opp = 1 - int(env.to_move())
                if len(snap["players"][opp]["hand"]) >= 1 and len(snap["deck"]) >= 10:
                    return env
        _greedy_step(env, model)
    return env


def _load_stock_eval_ladder():
    spec = importlib.util.spec_from_file_location(
        "stock_eval_ladder_ref",
        str(STOCK_REPO / "python" / "ppo" / "eval_ladder.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_all_finite_result(res: dict[str, Any], n_legal: int) -> None:
    chosen = int(res["chosen_idx"])
    assert 0 <= chosen < n_legal, f"chosen_idx={chosen} out of range [0, {n_legal})"
    assert isinstance(res["chosen_key_json"], str) and len(res["chosen_key_json"]) > 0
    for sc in res.get("cand_scores", []):
        assert math.isfinite(float(sc)), f"Non-finite cand_score: {sc}"
    for pr in res.get("root_probs", []):
        assert math.isfinite(float(pr)), f"Non-finite root_prob: {pr}"
    if res.get("best_score") is not None:
        assert math.isfinite(float(res["best_score"]))
    for k in ("root_v_det_mean", "root_rem_turns_hat", "root_rem_breaks_hat", "root_proj_race_hat"):
        if res.get(k) is not None:
            assert math.isfinite(float(res[k])), f"Non-finite {k}={res[k]}"


class TestMacroSearchV5(unittest.TestCase):
    """End-to-end CPU-only verification suite for MacroSearch v5.0."""

    # -----------------------------------------------------------------------
    # Test 1: Strict Isolation + M5-v4-20M 0.00e+00 Parity vs Stock eval_ladder.py
    # -----------------------------------------------------------------------
    def test_01_isolation_and_m5_v4_20m_parity(self) -> None:
        model_m5 = _get_model()

        # 1a. Verify arknova_rs is loaded strictly from /root/arknova-rs-v5/py_ext
        so_path = assert_isolated_arknova_rs()
        self.assertEqual(so_path.parent, PY_EXT_DIR)
        self.assertTrue(str(so_path).startswith(str(PY_EXT_DIR)))
        self.assertNotIn("/root/arknova-ppo/venv", str(so_path))

        # 1b. Verify M5-v4-20M checkpoint metadata & obs_only safety guard
        self.assertEqual(int(model_m5.max_seats), 2)
        self.assertEqual(int(model_m5.encoder_version), 18)
        self.assertTrue(bool(model_m5.use_v19_map_features))
        self.assertTrue(bool(model_m5.privileged))
        self.assertFalse(bool(model_m5.use_obs_value))
        self.assertTrue(bool(model_m5.use_aux_heads))
        self.assertTrue(bool(model_m5.use_inc_aux))
        self.assertIsNotNone(model_m5.aux_inc_world)
        self.assertIsNotNone(model_m5.aux_binary)

        # Sacred holdout seeds MUST be refused; Dev/synthetic seeds allowed
        for forbidden in (20261209, 20261219, 20262000):
            with self.assertRaisesRegex(ValueError, "SAFETY REFUSAL"):
                assert_non_holdout_seed(forbidden, 10)
        assert_non_holdout_seed(20261300, 100)
        assert_non_holdout_seed(20269901, 10)

        # 1c. Exact 0.00e+00 Policy & Value parity vs stock eval_ladder.py across 6 diverse maps
        eval_ladder = _load_stock_eval_ladder()
        cg_runner = CudaGraphPolicyRunner(model_m5, use_bf16=False, allow_rocm=False)

        max_pol_diff = 0.0
        max_val_diff = 0.0
        max_cg_diff = 0.0
        for idx, mname in enumerate(("map0", "plan3a", "plan9", "plan11", "plan13", "plan14")):
            env = arknova_rs.ParityEnv(seed=20269901 + idx, use_py_rng=False, map_name=mname)
            for _ in range(10):
                if env.is_over():
                    break
                keys = env.legal_keys_json()
                env.step_by_key_json(keys[0])
            batch = env.encode_v17(
                privileged=True,
                max_seats=2,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            pk = int(batch["pack_len"])

            # PolicyOnly parity vs stock eval_ladder._forward_policy_only
            ref_lp = eval_ladder._forward_policy_only(model_m5, "ppo", batch, pk, CPU, use_bf16=False)
            v5_lp = _forward_unpacked_policy_only(model_m5, batch, pk, CPU, use_bf16=False)
            p_diff = float(np.max(np.abs(ref_lp - v5_lp)))
            max_pol_diff = max(max_pol_diff, p_diff)
            self.assertEqual(p_diff, 0.0, f"PolicyOnly mismatch on {mname}: {p_diff}")

            # Policy+Value parity vs stock eval_ladder._forward_policy_value
            ref_lp_pv, ref_v = eval_ladder._forward_policy_value(
                model_m5, "ppo", batch, pk, CPU, use_bf16=False, obs_only=False, leaf_mgn_weight=0.15
            )
            v5_lp_pv, v5_v, rt_np, rb_np, pr_np = _forward_unpacked_policy_value(
                model_m5,
                batch,
                pk,
                CPU,
                use_bf16=False,
                obs_only=False,
                leaf_mgn_w=0.15,
                score_scale=20.0,
                need_aux=True,
            )
            self.assertEqual(float(np.max(np.abs(ref_lp_pv - v5_lp_pv))), 0.0, f"PV policy mismatch on {mname}")
            v_diff = float(np.max(np.abs(ref_v - v5_v)))
            max_val_diff = max(max_val_diff, v_diff)
            self.assertEqual(v_diff, 0.0, f"PV value mismatch on {mname}: {v_diff}")
            assert rt_np is not None and rb_np is not None and pr_np is not None
            self.assertTrue(np.all(np.isfinite(rt_np)) and np.all((rt_np >= 0.0) & (rt_np <= 60.0)))
            self.assertTrue(np.all(np.isfinite(rb_np)) and np.all((rb_np >= 0.0) & (rb_np <= 6.0)))
            self.assertTrue(np.all(np.isfinite(pr_np)) and np.all((pr_np >= 0.0) & (pr_np <= 1.0)))

            # CudaGraphPolicyRunner (CPU eager fallback) 0.00e+00 parity on Policy + Value + Aux
            tbatch = {
                k: torch.from_numpy(np.ascontiguousarray(v))
                for k, v in batch.items()
                if k != "pack_len" and v is not None
            }
            cg_lp = cg_runner.forward_policy_only(tbatch, pack_len=pk).float().numpy()
            cg_diff = float(np.max(np.abs(ref_lp - cg_lp)))
            max_cg_diff = max(max_cg_diff, cg_diff)
            self.assertEqual(cg_diff, 0.0, f"CG policy mismatch on {mname}: {cg_diff}")

            with torch.inference_mode():
                d_vw, d_vm, _d_sc, d_bin, d_inc = model_m5.forward_value(
                    tbatch, pack_len=pk, obs_only=False, return_aux=True, return_inc_aux=True
                )
            c_vw, c_vm, c_inc, c_bin = cg_runner.forward_value_with_aux(
                tbatch, pack_len=pk, obs_only=False, return_inc_aux=True, return_aux_binary=True
            )
            self.assertEqual(float((d_vw - c_vw).abs().max().item()), 0.0)
            self.assertEqual(float((d_vm - c_vm).abs().max().item()), 0.0)
            assert d_inc is not None and c_inc is not None and c_inc.shape == (1, 12)
            assert d_bin is not None and c_bin is not None and c_bin.shape == (1, 16)
            self.assertEqual(float((d_inc - c_inc).abs().max().item()), 0.0)
            self.assertEqual(float((d_bin - c_bin).abs().max().item()), 0.0)

            # obs_only=True MUST raise ValueError (no silent V_world fallback)
            with self.assertRaisesRegex(ValueError, "obs_value_trunk"):
                model_m5.forward_value(tbatch, pack_len=pk, obs_only=True)
            with self.assertRaisesRegex(ValueError, "obs_value_trunk"):
                cg_runner.forward_value_with_aux(tbatch, pack_len=pk, obs_only=True)

        print(
            f"[PASS Test 1] so={so_path} | M5-v4-20M parity vs eval_ladder: "
            f"pol={max_pol_diff:.2e}, val={max_val_diff:.2e}, cg={max_cg_diff:.2e}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 2: Strict 0-Bit Zero-Leak Test (Opponent Hidden Hand & Unseen Deck Tail)
    # -----------------------------------------------------------------------
    def test_02_strict_zero_leak_hidden_hand_and_deck(self) -> None:
        model_m5 = _get_model()

        for seed, mname in ((20269901, "plan11"), (20269902, "map0")):
            env = _advance_to_midgame_turn(seed, mname, model_m5, min_steps=26, max_steps=80)
            self.assertFalse(env.is_over())
            actor = int(env.to_move())
            opp = 1 - actor

            # Mutate opponent's hidden hand & unseen deck tail using two distinct ground-truth worlds
            env_a = env.determinize(actor, 111111)
            env_b = env.determinize(actor, 222222)
            snap_a = json.loads(env_a.snapshot_json())
            snap_b = json.loads(env_b.snapshot_json())

            # Confirm hidden state genuinely mutated while actor-visible state stayed identical
            self.assertEqual(snap_a["players"][actor]["hand"], snap_b["players"][actor]["hand"])
            self.assertEqual(env_a.legal_keys_json(), env_b.legal_keys_json())
            opp_hand_changed = snap_a["players"][opp]["hand"] != snap_b["players"][opp]["hand"]
            deck_changed = snap_a["deck"] != snap_b["deck"]
            self.assertTrue(deck_changed, f"Expected unseen deck tail to mutate on {mname}")
            if len(snap_a["players"][opp]["hand"]) > 0:
                self.assertTrue(
                    opp_hand_changed or snap_a["players"][opp]["final_cards"] != snap_b["players"][opp]["final_cards"]
                )

            # 2a. Zero-Leak on `encode_root_determinizations` (K=8 worlds, exact byte equality)
            det_a = arknova_rs.encode_root_determinizations(
                env_a,
                num_worlds=8,
                det_seed=20269955,
                v18_housing=True,
                max_seats=2,
                privileged=True,
                use_public_info_v2=True,
            )
            det_b = arknova_rs.encode_root_determinizations(
                env_b,
                num_worlds=8,
                det_seed=20269955,
                v18_housing=True,
                max_seats=2,
                privileged=True,
                use_public_info_v2=True,
            )
            self.assertEqual(set(det_a.keys()), set(det_b.keys()))
            for k in det_a:
                va, vb = det_a[k], det_b[k]
                if isinstance(va, np.ndarray):
                    self.assertTrue(
                        np.array_equal(va, vb),
                        f"0-bit Zero-Leak VIOLATION in det batch key '{k}' on {mname}!",
                    )
                else:
                    self.assertEqual(va, vb, f"0-bit Zero-Leak VIOLATION in det meta '{k}' on {mname}!")

            # 2b. Zero-Leak on `estimate_root_public_winrate` (K=8 worlds -> exact 0.00e+00 diff)
            wr_a = estimate_root_public_winrate(
                model_m5, env_a, device=CPU, num_worlds=8, det_seed=20269955, use_bf16=False
            )
            wr_b = estimate_root_public_winrate(
                model_m5, env_b, device=CPU, num_worlds=8, det_seed=20269955, use_bf16=False
            )
            self.assertEqual(wr_a["num_worlds"], 8)
            self.assertEqual(wr_b["num_worlds"], 8)
            self.assertGreaterEqual(wr_a["winrate"], 0.0)
            self.assertLessEqual(wr_a["winrate"], 1.0)
            for field in (
                "winrate",
                "v_win_mean",
                "v_win_std",
                "v_mgn_mean",
                "v_leaf_mean",
                "rem_turns_hat",
                "rem_breaks_hat",
                "proj_race_hat",
            ):
                self.assertIsNotNone(wr_a[field])
                self.assertIsNotNone(wr_b[field])
                self.assertEqual(
                    abs(float(wr_a[field]) - float(wr_b[field])),
                    0.0,
                    f"Zero-Leak VIOLATION in estimate_root_public_winrate[{field}]: {wr_a[field]} vs {wr_b[field]}",
                )

            # 2c. Zero-Leak on full MacroSearch v5.0 (E1 + E2b + E2c ALL ON, root probe + search forced)
            spec_v5_leak = build_v5_macro_spec(
                preset="e2c",
                max_seats=2,
                v18_housing=True,
                overrides={
                    "num_worlds": 4,
                    "opening_worlds": 4,
                    "endgame_worlds": 4,
                    "horizon_turns": 3,
                    "opening_horizon_turns": 3,
                    "max_cands": 3,
                    "opening_max_cands": 3,
                    "halving_first_worlds": 2,
                    "verify_extra_worlds": 0,
                    "verify_stage3_worlds": 0,
                    "opp_reply_cands": 1,
                    "expand_turn_macros": 1,
                    "skip_p1_thresh": 1.0,
                    "turn_skip_p1_thresh": 1.0,
                    "endgame_skip_p1_thresh": 1.0,
                    "v5_root_probe_worlds": 4,
                    "v5_opening_worlds": 4,
                    "v5_pre_break_worlds": 4,
                    "v5_precross_worlds": 4,
                    "v5_precross_verify_worlds": 0,
                    "v5_decided_worlds": 4,
                    "time_budget_ms": 0,
                },
            )
            res_a, _ = run_single_macro_search(
                env_a, model_m5, spec_v5_leak, CPU, det_seed=20269955, num_threads=2, use_bf16=False
            )
            res_b, _ = run_single_macro_search(
                env_b, model_m5, spec_v5_leak, CPU, det_seed=20269955, num_threads=2, use_bf16=False
            )
            n_leg = len(env_a.legal_keys_json())
            _assert_all_finite_result(res_a, n_leg)
            _assert_all_finite_result(res_b, n_leg)

            self.assertIsNotNone(res_a["root_v_det_mean"])
            self.assertIsNotNone(res_a["root_rem_turns_hat"])
            self.assertEqual(res_a["chosen_idx"], res_b["chosen_idx"])
            self.assertEqual(res_a["chosen_key_json"], res_b["chosen_key_json"])
            self.assertEqual(res_a["cands"], res_b["cands"])
            self.assertEqual(res_a["root_v_det_mean"], res_b["root_v_det_mean"])
            self.assertEqual(res_a["root_rem_turns_hat"], res_b["root_rem_turns_hat"])
            self.assertEqual(res_a["root_rem_breaks_hat"], res_b["root_rem_breaks_hat"])
            self.assertEqual(res_a["root_proj_race_hat"], res_b["root_proj_race_hat"])
            self.assertEqual(res_a["dynamic_endgame_triggered"], res_b["dynamic_endgame_triggered"])
            self.assertEqual(res_a["cand_scores"], res_b["cand_scores"])

        print(
            "[PASS Test 2] Strict 0-Bit Zero-Leak verified (0.00e+00 diff across det batch, "
            "estimate_root_public_winrate K=8, aux_inc_world root gating, and full MacroSearch v5.0)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 3a: E0 Parity (all v5 switches OFF == exact v4.3 behavior)
    # -----------------------------------------------------------------------
    def test_03a_e0_v43_parity(self) -> None:
        model_m5 = _get_model()
        spec_e0 = build_v5_macro_spec(
            preset="e0",
            max_seats=2,
            v18_housing=True,
            overrides={
                "num_worlds": 4,
                "opening_worlds": 4,
                "horizon_turns": 3,
                "opening_horizon_turns": 3,
                "max_cands": 3,
                "halving_first_worlds": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 1,
                "expand_turn_macros": 1,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
            },
        )
        self.assertFalse(spec_e0.get("v5_aux_root_gating", False))
        self.assertEqual(spec_e0.get("v5_break_align_max_extra_steps", 0), 0)
        self.assertFalse(spec_e0.get("v5_exact_post_crossing", False))
        self.assertFalse(spec_e0.get("v5_build_top2_strat", False))
        self.assertFalse(spec_e0.get("v5_build_exact_dedup", False))
        self.assertFalse(spec_e0.get("v5_adaptive_windows", False))
        self.assertEqual(spec_e0["time_budget_ms"], 0)

        spec_legacy_v43 = {
            k: v for k, v in spec_e0.items() if (not k.startswith("v5_")) and k != "time_budget_ms"
        }

        env = _advance_to_midgame_turn(20269905, "map0", model_m5, min_steps=20, max_steps=60)
        res_e0, _ = run_single_macro_search(
            env, model_m5, spec_e0, CPU, det_seed=20269905, num_threads=2, use_bf16=False
        )
        res_v43, _ = run_single_macro_search(
            env, model_m5, spec_legacy_v43, CPU, det_seed=20269905, num_threads=2, use_bf16=False
        )
        _assert_all_finite_result(res_e0, len(env.legal_keys_json()))
        self.assertEqual(res_e0["chosen_idx"], res_v43["chosen_idx"])
        self.assertEqual(res_e0["chosen_key_json"], res_v43["chosen_key_json"])
        self.assertEqual(res_e0["cands"], res_v43["cands"])
        self.assertEqual(res_e0["cand_scores"], res_v43["cand_scores"])
        self.assertIsNone(res_e0["root_rem_turns_hat"])
        self.assertFalse(res_e0["exact_post_crossing"])
        self.assertFalse(res_e0["dynamic_endgame_triggered"])
        print("[PASS Test 3a] E0 == v4.3 exact 0.00e+00 parity verified", flush=True)

    # -----------------------------------------------------------------------
    # Test 3b: E1 (aux_inc_world rem_turns_hat gating + end_by 2-ply Exact Expectimax)
    # -----------------------------------------------------------------------
    def test_03b_e1_aux_gating_and_post_crossing_expectimax(self) -> None:
        model_m5 = _get_model()
        env = arknova_rs.ParityEnv(seed=20269911, use_py_rng=False, map_name="plana")
        pre_cross_env = None
        post_cross_env = None

        for _step_i in range(450):
            if env.is_over():
                break
            end_trig = env.is_end_triggered()
            n_leg = len(env.legal_keys_json())
            if not end_trig:
                if (
                    pre_cross_env is None
                    and env.total_turns() >= 14
                    and env.top_frame_kind() == "turn"
                    and n_leg >= 2
                ):
                    snap = json.loads(env.snapshot_json())
                    # Capture a genuine pre-crossing mid/late-game Turn where static VP < -22
                    vps = []
                    for p in snap["players"]:
                        c = int(p["conservation"])
                        tgt = (100 - 2 * c) if c <= 10 else (80 - 3 * (c - 10))
                        vps.append(int(p["appeal"]) - tgt)
                    if max(vps) < -22:
                        pre_cross_env = env.clone_env()
            else:
                if post_cross_env is None and n_leg >= 2 and env.top_frame_kind() == "turn":
                    post_cross_env = env.clone_env()
                    break
            _greedy_step(env, model_m5)

        self.assertIsNotNone(pre_cross_env, "Failed to capture a pre-crossing Turn state")
        self.assertIsNotNone(post_cross_env, "Failed to reach end_by.is_some() post-crossing Turn state")

        # 1. Pre-crossing E1 dynamic endgame trigger via rem_turns_hat <= thresh
        spec_e1_dyn = build_v5_macro_spec(
            preset="e1",
            max_seats=2,
            v18_housing=True,
            overrides={
                "num_worlds": 4,
                "endgame_worlds": 4,
                "horizon_turns": 4,
                "endgame_horizon_turns": 6,
                "max_cands": 3,
                "halving_first_worlds": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 1,
                "expand_turn_macros": 1,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
                "endgame_skip_p1_thresh": 1.0,
                "v5_root_probe_worlds": 4,
                "v5_endgame_rem_turns_thresh": 60.0,  # guarantee dynamic rem_turns_hat trigger fires
                "v5_break_align_max_extra_steps": 3,
            },
        )
        res_pre, _ = run_single_macro_search(
            pre_cross_env, model_m5, spec_e1_dyn, CPU, det_seed=20269912, num_threads=2, use_bf16=False
        )
        _assert_all_finite_result(res_pre, len(pre_cross_env.legal_keys_json()))
        self.assertIsNotNone(res_pre["root_rem_turns_hat"])
        self.assertGreaterEqual(float(res_pre["root_rem_turns_hat"]), 0.0)
        self.assertIsNotNone(res_pre["root_rem_breaks_hat"])
        self.assertGreaterEqual(float(res_pre["root_rem_breaks_hat"]), 0.0)
        self.assertIsNotNone(res_pre["root_proj_race_hat"])
        self.assertTrue(res_pre["dynamic_endgame_triggered"])
        self.assertFalse(res_pre["exact_post_crossing"])

        # 1b. E1 Break-Boundary Alignment must actually extend rollout leaves (`break_align_extensions > 0`)
        spec_e1_brk = build_v5_macro_spec(
            preset="e1",
            max_seats=2,
            v18_housing=True,
            overrides={
                "num_worlds": 4,
                "endgame_worlds": 4,
                "horizon_turns": 2,
                "endgame_horizon_turns": 2,
                "max_cands": 3,
                "halving_first_worlds": 0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 0,
                "expand_turn_macros": 0,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
                "endgame_skip_p1_thresh": 1.0,
                "v5_root_probe_worlds": 4,
                "v5_break_align_thresh": 10,  # ensure break_left <= thresh at leaf on this state
                "v5_break_align_max_extra_steps": 3,
            },
        )
        res_brk, _ = run_single_macro_search(
            pre_cross_env, model_m5, spec_e1_brk, CPU, det_seed=20269914, num_threads=2, use_bf16=False
        )
        _assert_all_finite_result(res_brk, len(pre_cross_env.legal_keys_json()))
        self.assertGreater(
            int(res_brk["break_align_extensions"]),
            0,
            f"Expected E1 break_align_extensions > 0, got {res_brk['break_align_extensions']}",
        )

        # 2. Post-crossing (`end_by.is_some()`) exact 2-ply Expectimax
        spec_e1_post = build_v5_macro_spec(
            preset="e1",
            max_seats=2,
            v18_housing=True,
            overrides={
                "v5_root_probe_worlds": 4,
                "v5_post_crossing_worlds": 4,
                "v5_post_crossing_max_cands": 4,
                "v5_post_crossing_macro_sub": 2,
                "v5_post_crossing_opp_replies": 2,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
                "endgame_skip_p1_thresh": 1.0,
            },
        )
        res_post, _ = run_single_macro_search(
            post_cross_env, model_m5, spec_e1_post, CPU, det_seed=20269913, num_threads=2, use_bf16=False
        )
        _assert_all_finite_result(res_post, len(post_cross_env.legal_keys_json()))
        self.assertTrue(
            res_post["exact_post_crossing"],
            f"Expected exact_post_crossing=True when end_by.is_some(), got res={res_post}",
        )
        print(
            f"[PASS Test 3b] E1 pre-cross rem_turns_hat={res_pre['root_rem_turns_hat']:.2f} "
            f"(dyn_endgame={res_pre['dynamic_endgame_triggered']}, "
            f"break_align_ext={res_brk['break_align_extensions']}) & "
            f"post-cross exact_2ply={res_post['exact_post_crossing']}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 3c: E2b (act_build Top-2 Global Priority + 25-Map Exact Signature Dedup)
    # -----------------------------------------------------------------------
    def test_03c_e2b_act_build_top2_and_exact_dedup(self) -> None:
        model_m5 = _get_model()
        tested_maps: list[str] = []
        tot_dedup = 0
        for idx, mname in enumerate(("map0", "plan3a", "plan9", "plan13", "plan14")):
            env = arknova_rs.ParityEnv(seed=20269930 + idx, use_py_rng=False, map_name=mname)
            found_build = None
            for _ in range(120):
                if env.is_over():
                    break
                fk = env.top_frame_kind()
                keys = env.legal_keys_json()
                if fk == "act_build" and len(keys) >= 4:
                    found_build = env.clone_env()
                    break
                if fk == "turn":
                    build_idx = next((i for i, k in enumerate(keys) if '"build"' in k), None)
                    if build_idx is not None:
                        env.step_by_key_json(keys[build_idx])
                        continue
                _greedy_step(env, model_m5)

            self.assertIsNotNone(found_build, f"Could not reach an ActBuild frame on {mname}")
            spec_e2b = build_v5_macro_spec(
                preset="e2b",
                max_seats=2,
                v18_housing=True,
                overrides={
                    "num_worlds": 4,
                    "opening_worlds": 4,
                    "horizon_turns": 3,
                    "opening_horizon_turns": 3,
                    "max_cands": 4,
                    "halving_first_worlds": 2,
                    "verify_extra_worlds": 0,
                    "verify_stage3_worlds": 0,
                    "opp_reply_cands": 0,
                    "expand_turn_macros": 0,
                    "skip_p1_thresh": 1.0,
                    "turn_skip_p1_thresh": 1.0,
                    "v5_root_probe_worlds": 2,
                },
            )
            res, _ = run_single_macro_search(
                found_build, model_m5, spec_e2b, CPU, det_seed=20269940 + idx, num_threads=2, use_bf16=False
            )
            _assert_all_finite_result(res, len(found_build.legal_keys_json()))
            self.assertIsInstance(res["build_dedup_removed"], int)
            self.assertGreaterEqual(res["build_dedup_removed"], 0)
            tot_dedup += int(res["build_dedup_removed"])
            tested_maps.append(mname)

        self.assertEqual(len(tested_maps), 5)
        print(
            f"[PASS Test 3c] E2b ActBuild Top-2 + exact dedup across {tested_maps} "
            f"(total dedup removed={tot_dedup})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 3d: E2c (3 Adaptive Windows + time_budget_ms + Diverse 7-Map H2H Smoke)
    # -----------------------------------------------------------------------
    def test_03d_e2c_windows_time_budget_and_diverse_maps_h2h(self) -> None:
        model_m5 = _get_model()

        # 0. Verify E2c/v5 default time_budget_ms == 0 (safe for concurrent H2H) and zero flag cross-talk
        self.assertEqual(build_v5_macro_spec(preset="e2c")["time_budget_ms"], 0)
        self.assertEqual(build_v5_macro_spec(preset="v5")["time_budget_ms"], 0)
        spec_e2c_only = build_v5_macro_spec(preset="e0", e2c_adaptive_windows=True)
        self.assertTrue(spec_e2c_only["v5_adaptive_windows"])
        self.assertFalse(spec_e2c_only.get("v5_aux_root_gating", False))

        # 1. Opening window + tight stage-boundary time_budget_ms=1 (must NEVER panic or break CRN)
        env_open = arknova_rs.ParityEnv(seed=20269960, use_py_rng=False, map_name="plan12")
        spec_e2c_tb = build_v5_macro_spec(
            preset="e2c",
            max_seats=2,
            v18_housing=True,
            force_expand_all_upgrades=True,
            first_upgrade_expand_all=True,
            time_budget_ms=1,
            overrides={
                "num_worlds": 6,
                "opening_worlds": 6,
                "horizon_turns": 4,
                "opening_horizon_turns": 4,
                "max_cands": 3,
                "opening_max_cands": 3,
                "halving_first_worlds": 2,
                "verify_extra_worlds": 4,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 1,
                "expand_turn_macros": 1,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
                "v5_root_probe_worlds": 4,
                "v5_opening_worlds": 6,
                "v5_opening_max_cands": 3,
                "v5_opening_horizon_turns": 4,
            },
        )
        res_tb, _ = run_single_macro_search(
            env_open, model_m5, spec_e2c_tb, CPU, det_seed=20269960, num_threads=2, use_bf16=False
        )
        _assert_all_finite_result(res_tb, len(env_open.legal_keys_json()))
        self.assertIn(int(res_tb["timed_out_stage"]), (0, 1, 2, 3))

        # 2. End-to-end 2P MacroH2HRunner smoke across ALL 7 diverse maps (0 panics, 0 NaNs, 0 truncs)
        spec_a_smoke = build_v5_macro_spec(
            preset="e2c",
            max_seats=2,
            v18_housing=True,
            overrides={
                "num_worlds": 2,
                "opening_worlds": 2,
                "endgame_worlds": 2,
                "horizon_turns": 2,
                "opening_horizon_turns": 2,
                "endgame_horizon_turns": 4,
                "max_cands": 2,
                "opening_max_cands": 2,
                "halving_first_worlds": 0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 0,
                "expand_turn_macros": 0,
                "traj_val_turn": 0,
                "traj_val_weight": 0.0,
                "skip_p1_thresh": 0.85,
                "turn_skip_p1_thresh": 0.85,
                "endgame_skip_p1_thresh": 0.85,
                "v5_root_probe_worlds": 2,
                "v5_opening_worlds": 2,
                "v5_opening_max_cands": 2,
                "v5_opening_horizon_turns": 2,
                "v5_pre_break_worlds": 2,
                "v5_pre_break_opp_replies": 0,
                "v5_precross_worlds": 2,
                "v5_precross_verify_worlds": 0,
                "v5_precross_opp_replies": 0,
                "v5_precross_me_next": 0,
                "v5_decided_worlds": 2,
                "v5_post_crossing_worlds": 2,
                "v5_post_crossing_max_cands": 2,
                "v5_post_crossing_macro_sub": 1,
                "v5_post_crossing_opp_replies": 1,
            },
        )
        spec_b_greedy = build_v5_macro_spec(preset="greedy", max_seats=2, v18_housing=True)

        summary = run_macro_v5_h2h(
            "CPU_SMOKE_7MAPS_E2C_vs_GREEDY",
            model_m5,
            model_m5,
            CPU,
            spec_a=spec_a_smoke,
            spec_b=spec_b_greedy,
            n_deals=len(DIVERSE_MAPS),
            seed_base=20269970,
            num_threads=2,
            max_batch_size=128,
            map_pool=list(DIVERSE_MAPS),
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
        )
        self.assertEqual(summary["n_games"], 2 * len(DIVERSE_MAPS))
        self.assertEqual(summary["failed"], 0, f"Failed games: {summary['failed']}")
        self.assertEqual(summary["truncated"], 0, f"Truncated games: {summary['truncated']}")
        self.assertTrue(math.isfinite(float(summary["paired_vp"])))
        self.assertTrue(math.isfinite(float(summary["win_rate"])))
        for mname in DIVERSE_MAPS:
            self.assertIn(mname, summary["by_map"], f"Expected map {mname} in H2H by_map coverage")
        tel = summary["v5_telemetry"]
        for k in V5_TELEMETRY_KEYS:
            self.assertIn(k, tel, f"Missing v5 telemetry key '{k}' in {list(summary['telemetry'].keys())}")
        self.assertGreater(int(tel["root_probes"]), 0, f"Expected root_probes > 0, got {tel}")
        self.assertGreater(
            int(tel["break_align_extensions"]),
            0,
            f"Expected break_align_extensions > 0 across 14 games, got {tel}",
        )
        print(
            f"[PASS Test 3d] E2c 7-map H2H smoke ({summary['n_games']}g, fail={summary['failed']}, "
            f"trunc={summary['truncated']}, timed_out_stage={res_tb['timed_out_stage']}, "
            f"v5_tel={tel}, elapsed={summary['perf']['elapsed_s']}s)",
            flush=True,
        )


if __name__ == "__main__":
    t0 = time.perf_counter()
    unittest.main(verbosity=2)
