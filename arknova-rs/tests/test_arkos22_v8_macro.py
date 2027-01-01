#!/usr/bin/env python3
"""Arkos 2.2 V2.1 Step 0A — Bidirectional Pure-CPU Test Suite for Upgraded MacroSearch v8,
Cross-Model Statistical Gate (`eval_s2_cross_model_gate.py`), and `gumbel_is_mcts.rs` Fixes.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).
Compatible with `python3 tests/test_arkos22_v8_macro.py`, `python3 -m unittest`, and `pytest`.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (REPO_ROOT / "py_ext").resolve()
for _p in (str(REPO_ROOT), str(PY_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.eval_s2_cross_model_gate import (
    evaluate_cross_model_gate,
    parse_eval_dict,
    student_t_cdf,
    student_t_crit_two_sided,
    student_t_two_sided_p,
)
from python.search.run_macro_v5 import (
    blend_leaf_value,
    build_v5_macro_spec,
    run_single_macro_search,
)
from python.search.run_v8_search import TorchModelAdapter

CKPT_2055B = Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt")


def _advance_to_frame(seed: int, map_name: str, target_fk: str, min_turns: int = 0) -> arknova_rs.ParityEnv:
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name=map_name)
    for step_i in range(400):
        if env.is_over():
            break
        opts = env.legal_keys_json()
        fk = str(env.top_frame_kind()).lower()
        st = json.loads(env.snapshot_json())
        actor = int(env.to_move())
        turn_pp = int(st["players"][actor]["turns_taken"])
        if len(opts) >= 2 and fk == target_fk and turn_pp >= min_turns:
            return env
        if not opts:
            break
        env.step(step_i % len(opts))
    return env


def _run_single_mock(
    env: arknova_rs.ParityEnv,
    spec: dict,
    *,
    det_seed: int = 20369001,
    val_scale: float = 1.0,
    stage_val_fn=None,
) -> dict:
    runner = arknova_rs.MacroSearcher(env, spec, det_seed=det_seed, num_threads=1, max_batch_size=256)
    batch_idx = 0
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        kind, batch = nxt
        counts = batch["counts"]
        bs = len(counts)
        if kind == "policy":
            tot = int(np.sum(counts))
            ow = batch["option_words"]
            logits = np.array(
                [0.08 * math.sin(float(ow[i, 0]) * 1.13 + float(i) * 0.37) for i in range(tot)],
                dtype=np.float32,
            )
            runner.submit_evals(logits, np.empty(0, dtype=np.float32))
        elif kind == "value":
            if stage_val_fn is not None:
                vals = stage_val_fn(batch_idx, batch)
            else:
                sc = batch["scalars"]
                vals = np.array(
                    [
                        val_scale
                        * math.tanh(
                            0.15 * float(np.sum(sc[r, :12])) + 0.05 * math.sin(float(r) * 1.7 + float(batch_idx))
                        )
                        for r in range(bs)
                    ],
                    dtype=np.float32,
                )
            runner.submit_evals(np.empty(0, dtype=np.float32), vals)
            batch_idx += 1
        else:
            raise AssertionError(f"unexpected batch kind: {kind}")
    return runner.result()


class TestArkos22V8Macro(unittest.TestCase):
    # 1. Forward: Preset Hygiene, Zero v7_turbo Leakage, K=6 Defaults
    def test_v8_macro_presets_zero_v7_turbo_leakage_and_k6_defaults(self):
        presets = ("v8_macro_fast", "v8_macro_s2a", "v8_macro_online_med", "v8_macro_online_high", "v8_macro_titan")
        for p in presets:
            sp = build_v5_macro_spec(preset=p)
            # Hard Zero-v7_turbo leakage assertions
            self.assertAlmostEqual(sp["min_cand_prob"], 0.005, places=6, msg=f"{p}: min_cand_prob != 0.005")
            self.assertEqual(sp["cand_min_ratio"], 0.0, msg=f"{p}: cand_min_ratio != 0.0")
            self.assertEqual(sp["cand_cum_prob"], 0.0, msg=f"{p}: cand_cum_prob != 0.0")
            self.assertIs(sp["top_two_racing"], False, msg=f"{p}: top_two_racing must be False")
            self.assertEqual(sp["race_eps"], 0.0, msg=f"{p}: race_eps must be 0.0")
            self.assertEqual(sp["sub_horizon_turns"], 0, msg=f"{p}: sub_horizon_turns must be 0")
            self.assertEqual(sp["sub_num_worlds"], 0, msg=f"{p}: sub_num_worlds must be 0")
            self.assertIs(sp["rollout_skip_trivial_frames"], False, msg=f"{p}: rollout_skip_trivial_frames must be False")
            self.assertEqual(sp["screen_horizon_turns"], 0)
            self.assertEqual(sp["screen_worlds"], 0)

            # S1-A & C*_Uniform verified core
            self.assertEqual(sp["build_per_bucket"], 2)
            self.assertEqual(sp["terminal_anchor_mode"], 0)
            self.assertEqual(sp["soft_term_anchor_turns"], 2)
            self.assertIs(sp["dynamic_score_center"], True)
            self.assertIs(sp["legacy_nonterm_score_center_zero"], False)
            self.assertAlmostEqual(sp["opp_pikl_eta"], 6.0, places=6)
            self.assertIs(sp["use_public_info_v2"], True)
            self.assertIs(sp["use_learned_belief"], False)
            self.assertGreater(sp["macro_pac_t_stop"], 0.0)
            self.assertGreaterEqual(sp["macro_pac_min_worlds"], 8)
            self.assertGreaterEqual(sp["macro_low_roi_worlds"], 8)

            # K=6 default on fast/online; K=0 on titan
            if p == "v8_macro_titan":
                self.assertEqual(sp["halving_first_worlds"], 0)
                self.assertEqual(sp["me_next_cands"], 2)
            else:
                self.assertEqual(sp["halving_first_worlds"], 6, msg=f"{p}: K=6 halving must remain default")

        # CLI override K=0 on v8_macro_fast
        sp_k0 = build_v5_macro_spec(preset="v8_macro_fast", halving_first_worlds=0)
        self.assertEqual(sp_k0["halving_first_worlds"], 0)

        # Preserved Step 1 (S2) Dev winner `v8_macro_s2a` exact verbatim #106/#110 parameters & zero v7_turbo guards
        sp_s2a = build_v5_macro_spec(preset="v8_macro_s2a")
        expected_s2a = {
            "halving_first_worlds": 6,
            "macro_pac_min_worlds": 14,
            "macro_pac_batch_worlds": 8,
            "macro_pac_t_stop": 2.2,
            "macro_low_roi_worlds": 10,
            "build_per_bucket": 2,
            "max_cands": 6,
            "opening_max_cands": 6,
            "min_cand_prob": 0.005,
            "num_worlds": 14,
            "opening_worlds": 20,
            "endgame_worlds": 22,
            "verify_extra_worlds": 8,
            "verify_stage3_worlds": 12,
            "macro_late_boost_worlds": 0,
            "macro_selective_3ply_me_cands": 0,
            "time_budget_ms": 0,
        }
        for k, v in expected_s2a.items():
            if isinstance(v, float):
                self.assertAlmostEqual(sp_s2a[k], v, places=6, msg=f"v8_macro_s2a[{k}]={sp_s2a[k]} != {v}")
            else:
                self.assertEqual(sp_s2a[k], v, msg=f"v8_macro_s2a[{k}]={sp_s2a[k]} != {v}")

        # Bit-for-bit dict identity with exact #106 CLI invocation
        sp_s2a_cli = build_v5_macro_spec(
            preset="v8_macro_fast",
            macro_selective_3ply_me_cands=0,
            macro_late_boost_worlds=0,
            macro_pac_t_stop=2.2,
            macro_pac_min_worlds=14,
            macro_pac_batch_worlds=8,
            macro_low_roi_worlds=10,
            overrides={
                "num_worlds": 14,
                "opening_worlds": 20,
                "endgame_worlds": 22,
                "verify_extra_worlds": 8,
                "verify_stage3_worlds": 12,
            },
        )
        self.assertEqual(sp_s2a, sp_s2a_cli)
        # Cleanly accepted for Arkos 2.2-ES (`enc_v21=True`)
        sp_s2a_v21 = build_v5_macro_spec(preset="v8_macro_s2a", enc_v21=True)
        self.assertIs(sp_s2a_v21["enc_v21"], True)
        self.assertEqual(sp_s2a_v21["num_worlds"], 14)

    # 2. Reverse: Legacy v43_fast / v43_titan Bit-Exact 0.00e+00 Backward Parity
    def test_reverse_legacy_v43_fast_and_titan_bit_exact_zero_diff(self):
        for preset in ("v43_fast", "v43_titan"):
            sp = build_v5_macro_spec(preset=preset)
            self.assertEqual(float(sp.get("macro_pac_t_stop", 0.0)), 0.0)
            self.assertEqual(int(sp.get("macro_low_roi_worlds", 0)), 0)
            self.assertEqual(int(sp.get("macro_late_boost_worlds", 0)), 0)
            self.assertEqual(int(sp.get("macro_selective_3ply_me_cands", 0)), 0)

        sp_base = build_v5_macro_spec(
            preset="v43_fast",
            overrides={
                "num_worlds": 6,
                "opening_worlds": 6,
                "endgame_worlds": 6,
                "horizon_turns": 4,
                "opening_horizon_turns": 4,
                "endgame_horizon_turns": 6,
                "max_rollout_steps": 60,
                "verify_extra_worlds": 4,
                "verify_stage3_worlds": 0,
            },
        )
        sp_explicit = {
            **sp_base,
            "macro_pac_t_stop": 0.0,
            "macro_pac_min_worlds": 8,
            "macro_pac_batch_worlds": 4,
            "macro_low_roi_worlds": 0,
            "macro_late_boost_min_turn": 0,
            "macro_late_boost_worlds": 0,
            "macro_selective_3ply_me_cands": 0,
            "macro_selective_3ply_min_turn": 12,
            "macro_selective_3ply_z": 1.5,
            "macro_selective_3ply_worlds": 10,
        }

        def run_h2h(sa, sb):
            runner = arknova_rs.MacroH2HRunner(
                [(20369101, 0), (20369101, 1)], sa, sb, det_base_seed=20369101, num_threads=2, max_batch_size=256, use_py_rng=False, map_pool=["map0"]
            )
            while True:
                nxt = runner.next_batch()
                if nxt is None:
                    break
                _mid, kind, batch = nxt
                counts = batch["counts"]
                bs = len(counts)
                if kind == "policy":
                    tot = int(np.sum(counts))
                    ow = batch["option_words"]
                    logits = np.array(
                        [0.05 * math.sin(float(ow[i, 0]) * 1.2 + float(i) * 0.1) for i in range(tot)],
                        dtype=np.float32,
                    )
                    runner.submit_evals(logits, np.empty(0, dtype=np.float32))
                elif kind == "value":
                    sc = batch["scalars"]
                    vals = np.array([math.tanh(0.1 * float(sc[r, 0])) for r in range(bs)], dtype=np.float32)
                    runner.submit_evals(np.empty(0, dtype=np.float32), vals)
            return runner.results(), runner.telemetry()

        res1, tel1 = run_h2h(sp_base, sp_base)
        res2, tel2 = run_h2h(sp_explicit, sp_explicit)
        self.assertEqual([r["scores"] for r in res1], [r["scores"] for r in res2])
        self.assertEqual(tel1["total_leaves_a"], tel2["total_leaves_a"])
        self.assertEqual(tel1["overrides_a"], tel2["overrides_a"])
        self.assertEqual(tel1["macro_pac_early_stops"], 0)
        self.assertEqual(tel1["macro_selective_3ply_triggers"], 0)

    # 3. Forward: A/A Mirror Exact 0.000 VP & Zero Private-Info Leak (0.00e+00)
    def test_v8_macro_aa_mirror_exact_zero_vp_and_symmetric_telemetry(self):
        sp = build_v5_macro_spec(
            preset="v8_macro_fast",
            overrides={
                "num_worlds": 12,
                "opening_worlds": 12,
                "endgame_worlds": 12,
                "horizon_turns": 4,
                "opening_horizon_turns": 4,
                "endgame_horizon_turns": 6,
                "max_rollout_steps": 60,
                "verify_extra_worlds": 4,
                "verify_stage3_worlds": 4,
                "macro_selective_3ply_worlds": 8,
            },
        )
        runner = arknova_rs.MacroH2HRunner(
            [(20369201, 0), (20369201, 1), (20369202, 0), (20369202, 1)],
            sp,
            sp,
            det_base_seed=20369201,
            num_threads=2,
            max_batch_size=256,
            use_py_rng=False,
            map_pool=["map0", "plan1"],
        )
        while True:
            nxt = runner.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            counts = batch["counts"]
            bs = len(counts)
            if kind == "policy":
                tot = int(np.sum(counts))
                ow = batch["option_words"]
                logits = np.array(
                    [0.06 * math.sin(float(ow[i, 0]) * 1.3 + float(ow[i, 1]) * 0.7) for i in range(tot)],
                    dtype=np.float32,
                )
                runner.submit_evals(logits, np.empty(0, dtype=np.float32))
            elif kind == "value":
                sc = batch["scalars"]
                vals = np.array([math.tanh(0.1 * float(np.sum(sc[r, :8]))) for r in range(bs)], dtype=np.float32)
                runner.submit_evals(np.empty(0, dtype=np.float32), vals)
        res = runner.results()
        self.assertEqual(len(res), 4)
        for d in range(2):
            self.assertEqual(res[2 * d]["scores"], res[2 * d + 1]["scores"], f"A/A mirror violated on deal {d}")
        tel = runner.telemetry()
        self.assertGreater(tel["side_a"]["searches"], 0)
        self.assertEqual(tel["side_a"]["searches"], tel["side_b"]["searches"])
        self.assertEqual(tel["side_a"]["macro_pac_early_stops"], tel["side_b"]["macro_pac_early_stops"])
        self.assertEqual(tel["side_a"]["macro_selective_3ply_triggers"], tel["side_b"]["macro_selective_3ply_triggers"])

    def test_v8_macro_zero_private_info_leak_all_6_hidden_zones(self):
        env = _advance_to_frame(20369301, "map0", "turn", min_turns=4)
        actor = int(env.to_move())
        env_s1 = env.determinize_v2(actor, 777001)
        env_s2 = env.determinize_v2(actor, 888002)
        sp = build_v5_macro_spec(
            preset="v8_macro_fast",
            overrides={
                "num_worlds": 12,
                "horizon_turns": 4,
                "max_rollout_steps": 60,
                "verify_extra_worlds": 4,
                "verify_stage3_worlds": 0,
                "skip_p1_thresh": 0.999,
                "turn_skip_p1_thresh": 0.999,
                "macro_selective_3ply_min_turn": 0,
                "macro_selective_3ply_worlds": 8,
            },
        )
        r0 = _run_single_mock(env, sp, det_seed=20369399)
        r1 = _run_single_mock(env_s1, sp, det_seed=20369399)
        r2 = _run_single_mock(env_s2, sp, det_seed=20369399)
        for other in (r1, r2):
            self.assertEqual(other["chosen_idx"], r0["chosen_idx"])
            self.assertEqual(other["total_leaves"], r0["total_leaves"])
            self.assertEqual(other["macro_pac_early_stops"], r0["macro_pac_early_stops"])
            self.assertEqual(other["macro_selective_3ply_triggers"], r0["macro_selective_3ply_triggers"])
            self.assertEqual(
                float(np.max(np.abs(np.asarray(other["cand_scores"]) - np.asarray(r0["cand_scores"])))),
                0.0,
            )

    # 4. Forward: Dimensionless Scale Invariance (Q -> c*Q) & K_min >= 8 Floor
    def test_v8_macro_dimensionless_scale_invariance_and_kmin8_floor(self):
        env = _advance_to_frame(20369401, "map0", "turn", min_turns=3)
        sp = build_v5_macro_spec(
            preset="v8_macro_fast",
            overrides={
                "num_worlds": 16,
                "horizon_turns": 3,
                "max_rollout_steps": 40,
                "max_cands": 3,
                "halving_first_worlds": 0,
                "opp_reply_cands": 0,
                "prior_weight": 0.0,
                "skip_p1_thresh": 0.999,
                "turn_skip_p1_thresh": 0.999,
                "verify_extra_worlds": 4,
                "verify_stage3_worlds": 0,
                "macro_pac_t_stop": 2.5,
                "macro_pac_min_worlds": 2,  # below hard floor -> MUST clamp to 8!
                "macro_pac_batch_worlds": 4,
                "macro_selective_3ply_me_cands": 0,
            },
        )
        results = {c: _run_single_mock(env, sp, det_seed=20369450, val_scale=c) for c in (0.01, 1.0, 100.0)}
        ref = results[1.0]
        self.assertTrue(ref["searched"])
        self.assertGreaterEqual(ref["total_leaves"], 8 * len(ref["cands"]))
        for c in (0.01, 100.0):
            r = results[c]
            self.assertEqual(r["chosen_idx"], ref["chosen_idx"], f"scale c={c} changed chosen_idx!")
            self.assertEqual(r["total_leaves"], ref["total_leaves"], f"scale c={c} changed total_leaves!")
            self.assertEqual(r["macro_pac_early_stops"], ref["macro_pac_early_stops"])
            ref_sc = np.asarray(ref["cand_scores"])
            r_sc = np.asarray(r["cand_scores"])
            nz = np.abs(ref_sc) > 1e-6
            if np.any(nz):
                self.assertTrue(np.allclose(r_sc[nz] / ref_sc[nz], c, rtol=1e-4, atol=1e-4))

    # 5. Forward: Selective 3-Ply Trigger Gate & Zero 2-Ply/3-Ply Mixing
    def test_v8_macro_selective_3ply_gate_and_no_2ply_3ply_mixing(self):
        env_draft = arknova_rs.ParityEnv(seed=20369501, use_py_rng=False, map_name="map0")
        self.assertEqual(str(env_draft.top_frame_kind()).lower(), "action_draft")
        sp_3p = build_v5_macro_spec(
            preset="v8_macro_fast",
            overrides={
                "num_worlds": 8,
                "opening_worlds": 8,
                "horizon_turns": 3,
                "opening_horizon_turns": 3,
                "max_rollout_steps": 40,
                "max_cands": 3,
                "halving_first_worlds": 0,
                "opp_reply_cands": 2,
                "prior_weight": 0.0,
                "skip_p1_thresh": 0.999,
                "turn_skip_p1_thresh": 0.999,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "macro_pac_t_stop": 0.0,
                "macro_selective_3ply_me_cands": 2,
                "macro_selective_3ply_min_turn": 0,
                "macro_selective_3ply_z": 100.0,
                "macro_selective_3ply_worlds": 4,
            },
        )
        r_draft = _run_single_mock(env_draft, sp_3p, det_seed=20369502)
        self.assertEqual(r_draft["macro_selective_3ply_triggers"], 0)

        env_turn = _advance_to_frame(20369503, "map0", "turn", min_turns=4)
        st = json.loads(env_turn.snapshot_json())
        actor_t = int(st["players"][int(env_turn.to_move())]["turns_taken"])

        sp_below = {**sp_3p, "macro_selective_3ply_min_turn": actor_t + 1}
        r_below = _run_single_mock(env_turn, sp_below, det_seed=20369504)
        self.assertEqual(r_below["macro_selective_3ply_triggers"], 0)

        s1_batches = {"n": 0}

        def count_s1(bi, batch):
            s1_batches["n"] = max(s1_batches["n"], bi + 1)
            return np.full(len(batch["counts"]), -0.80, dtype=np.float32)

        sp_off = {**sp_3p, "macro_selective_3ply_me_cands": 0, "traj_val_turn": 0, "traj_val_weight": 0.0}
        _run_single_mock(env_turn, sp_off, det_seed=20369505, stage_val_fn=count_s1)
        n_s1 = s1_batches["n"]
        self.assertGreaterEqual(n_s1, 1)

        def split_stage_vals(bi, batch):
            v = -0.80 if bi < n_s1 else 0.75
            return np.full(len(batch["counts"]), v, dtype=np.float32)

        sp_on = {**sp_3p, "macro_selective_3ply_min_turn": actor_t, "traj_val_turn": 0, "traj_val_weight": 0.0}
        r_on = _run_single_mock(env_turn, sp_on, det_seed=20369505, stage_val_fn=split_stage_vals)
        self.assertEqual(r_on["macro_selective_3ply_triggers"], 1)
        chosen_pos = r_on["cands"].index(r_on["chosen_idx"])
        chosen_sc = float(r_on["cand_scores"][chosen_pos])
        # Depending on whether horizon_turns=3 lands on actor or opp turn, pure Stage-2 score is +0.75 or -0.75
        # (if Stage-1 -0.80/+0.80 had mixed with Stage-2, |chosen_sc| would be ~0.28, NEVER 0.75!).
        self.assertAlmostEqual(abs(chosen_sc), 0.75, places=4, msg=f"2-ply leaked into 3-ply! scores={r_on['cand_scores']}")

    # 6. Forward & Reverse: Cross-Model Statistical Gate (`eval_s2_cross_model_gate.py`)
    def test_eval_s2_cross_model_gate_math_v7_reject_overfit_reject_and_healthy_pass(self):
        for t in (-3.5, -1.0, 0.0, 1.5, 4.0):
            self.assertAlmostEqual(student_t_cdf(t, 1.0), 0.5 + math.atan(t) / math.pi, places=12)
            self.assertAlmostEqual(student_t_cdf(t, 2.0), 0.5 + t / (2.0 * math.sqrt(2.0 + t * t)), places=12)
            self.assertAlmostEqual(student_t_cdf(t, 17.5) + student_t_cdf(-t, 17.5), 1.0, places=12)
        t95 = student_t_crit_two_sided(0.05, 199.0)
        self.assertAlmostEqual(student_t_two_sided_p(t95, 199.0), 0.05, places=10)

        # A. MUST REJECT v7_turbo 3-model historical numbers
        v7_dev = [parse_eval_dict({"label": "v7_2055b", "n_deals": 100, "paired_vp": -7.21, "se_vp": 1.25, "compute_parity": {"gpu_time_ratio_ab": 0.067}}, role="dev")]
        v7_ho = [
            parse_eval_dict({"label": "v7_45b", "n_deals": 200, "paired_vp": -5.43, "se_vp": 0.91, "compute_parity": {"gpu_time_ratio_ab": 0.067}}, role="heldout"),
            parse_eval_dict({"label": "v7_tbu20m", "n_deals": 100, "paired_vp": -6.80, "se_vp": 1.30, "win_rate": 0.395, "compute_parity": {"gpu_time_ratio_ab": 0.070}}, role="heldout"),
        ]
        r_v7 = evaluate_cross_model_gate(v7_dev, v7_ho)
        self.assertFalse(r_v7["overall_pass"])
        self.assertFalse(r_v7["part1_heldout_efficacy"]["pass"])

        # B. MUST REJECT dev-overfit (dev +3.0 VP vs held-out +0.4 VP)
        ov_dev = [parse_eval_dict({"label": "dev_2055b", "n_deals": 200, "paired_vp": 3.00, "se_vp": 0.85, "compute_parity": {"gpu_time_ratio_ab": 1.01}}, role="dev")]
        ov_ho = [
            parse_eval_dict({"label": "ho_45b", "n_deals": 200, "paired_vp": 0.45, "se_vp": 0.85, "compute_parity": {"gpu_time_ratio_ab": 1.02}}, role="heldout"),
            parse_eval_dict({"label": "ho_1b", "n_deals": 200, "paired_vp": 0.35, "se_vp": 0.85, "compute_parity": {"gpu_time_ratio_ab": 1.00}}, role="heldout"),
        ]
        r_ov = evaluate_cross_model_gate(ov_dev, ov_ho)
        self.assertFalse(r_ov["overall_pass"])
        self.assertFalse(r_ov["part2_cross_model_interaction"]["pass"])
        self.assertLessEqual(r_ov["part2_cross_model_interaction"]["p_deg_one_sided"], 0.10)
        self.assertLess(r_ov["part2_cross_model_interaction"]["retention_ratio"], 0.50)

        # C. MUST REJECT negative held-out model point
        neg_ho = [
            parse_eval_dict({"label": "ho_45b", "n_deals": 200, "paired_vp": 4.20, "se_vp": 0.80, "compute_parity": {"gpu_time_ratio_ab": 1.00}}, role="heldout"),
            parse_eval_dict({"label": "ho_1b", "n_deals": 200, "paired_vp": -0.15, "se_vp": 0.80, "compute_parity": {"gpu_time_ratio_ab": 1.00}}, role="heldout"),
        ]
        r_neg = evaluate_cross_model_gate(ov_dev, neg_ho)
        self.assertFalse(r_neg["overall_pass"])
        self.assertFalse(r_neg["part1_heldout_efficacy"]["checks"]["all_points_positive"])

        # D. MUST REJECT hygiene failures
        bad_hyg_ho = [
            parse_eval_dict({"label": "ho_45b", "n_deals": 200, "paired_vp": 2.70, "se_vp": 0.80, "compute_parity": {"gpu_time_ratio_ab": 1.09}, "perf": {"cg_a": {"eager_fallbacks": 1, "value_eager_fallbacks": 0}}}, role="heldout"),
        ]
        r_hyg = evaluate_cross_model_gate(ov_dev, bad_hyg_ho)
        self.assertFalse(r_hyg["overall_pass"])
        self.assertFalse(r_hyg["part3_hygiene"]["pass"])

        # E. MUST PASS healthy generalizer across BOTH run_macro_v5.py & run_v8_search.py schemas + CLI exit codes
        v5_dev_json = {
            "label": "dev_2055b_v5",
            "n_deals": 200,
            "paired_vp": 2.80,
            "se_vp": 0.85,
            "failed": 0,
            "truncated": 0,
            "compute_parity": {"gpu_time_ratio_ab": 1.01},
            "perf": {"cg_a": {"eager_fallbacks": 0, "value_eager_fallbacks": 0}},
        }
        v8_ho_json = {
            "config": {"label": "ho_45b_v8"},
            "all": {"paired_deals": 200, "mean_vp": 2.55, "se_vp": 0.82, "wr_pct": 53.5, "truncated": 0},
            "compute_parity": {
                "gpu_time_ratio_a_over_b": 1.02,
                "graph_stats_a": {"eager_fallbacks": 0, "value_eager_fallbacks": 0},
            },
        }
        v5_ho2_json = {
            "label": "ho_1b_v5",
            "n_deals": 200,
            "paired_vp": 2.35,
            "se_vp": 0.84,
            "failed": 0,
            "truncated": 0,
            "compute_parity": {"gpu_time_ratio_ab": 1.03},
            "perf": {"cg_a": {"eager_fallbacks": 0, "value_eager_fallbacks": 0}},
        }
        with tempfile.TemporaryDirectory() as td:
            p_dev = Path(td) / "dev.json"
            p_h1 = Path(td) / "h1.json"
            p_h2 = Path(td) / "h2.json"
            p_out = Path(td) / "gate_out.json"
            p_dev.write_text(json.dumps(v5_dev_json), encoding="utf-8")
            p_h1.write_text(json.dumps(v8_ho_json), encoding="utf-8")
            p_h2.write_text(json.dumps(v5_ho2_json), encoding="utf-8")
            cp = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "python/search/eval_s2_cross_model_gate.py"),
                    "--dev-jsons", str(p_dev),
                    "--heldout-jsons", str(p_h1), str(p_h2),
                    "--out-json", str(p_out),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp.returncode, 0, msg=f"stdout={cp.stdout} | stderr={cp.stderr}")
            saved = json.loads(p_out.read_text(encoding="utf-8"))
            self.assertEqual(saved["verdict"], "PASS")

            p_v7d = Path(td) / "v7d.json"
            p_v7h = Path(td) / "v7h.json"
            p_v7d.write_text(json.dumps({"n_deals": 100, "paired_vp": -7.21, "se_vp": 1.25, "compute_parity": {"gpu_time_ratio_ab": 0.07}}), encoding="utf-8")
            p_v7h.write_text(json.dumps({"n_deals": 200, "paired_vp": -5.43, "se_vp": 0.91, "compute_parity": {"gpu_time_ratio_ab": 0.07}}), encoding="utf-8")
            cp_fail = subprocess.run(
                [sys.executable, str(REPO_ROOT / "python/search/eval_s2_cross_model_gate.py"), "--dev-jsons", str(p_v7d), "--heldout-jsons", str(p_v7h)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp_fail.returncode, 2)

    # 7. Forward: `gumbel_is_mcts.rs` + `run_v8_search.py` Root-Cause Regression Tests
    def test_gumbel_is_mcts_root_cause_fixes_combine_value_pac_vl_and_hroll_symmetry(self):
        # 7a. Exact parity between TorchModelAdapter._combine_value and run_macro_v5.blend_leaf_value
        adapter = TorchModelAdapter.__new__(TorchModelAdapter)
        adapter.mgn_w = 0.15
        v_win = torch.tensor([-1.4, -0.5, 0.0, 0.65, 1.35], dtype=torch.float32)
        v_mgn = torch.tensor([-35.0, -8.5, 0.0, 12.0, 42.0], dtype=torch.float32)
        sc = torch.tensor([-15.0, 4.0, 0.0, 10.0, 22.0], dtype=torch.float32)
        out_v8 = adapter._combine_value(v_win, v_mgn, sc)
        out_v5 = blend_leaf_value(v_win, v_mgn, leaf_mgn_w=0.15, score_center=sc, score_scale=20.0)
        self.assertLess(float(torch.max(torch.abs(out_v8 - out_v5))), 1e-6)

        # 7b. SingleV8Runner: PAC MUST NOT false-stop on exact ties & wave_iters==1 clean
        env = _advance_to_frame(20369601, "map0", "turn", min_turns=3)
        v8_cfg = {
            "kind": "v8",
            "num_worlds": 8,
            "opening_worlds": 8,
            "endgame_worlds": 8,
            "sims_per_world": 17,
            "virtual_loss_batch": 4,
            "max_considered": 4,
            "skip_p1_thresh": 0.999,
            "turn_skip_p1_thresh": 0.999,
            "add_gumbel_noise": False,
            "race_t_stop": 2.5,
            "race_min_visits_per_world": 4,
            "use_leverage_budget": False,
            "h_roll_turns": 0,
        }
        sr = arknova_rs.SingleV8Runner(v8_cfg, 20369602, 1, 256)
        sr.start_move(env)
        while True:
            nxt = sr.next_batch()
            if nxt is None:
                break
            kind, batch = nxt
            counts = batch["counts"]
            bs = len(counts)
            tot = int(np.sum(counts)) if len(counts) > 0 else 0
            if kind == "root_policy":
                sr.submit_evals(np.zeros(tot, dtype=np.float32), np.empty(0, dtype=np.float32))
            elif kind == "joint_leaf":
                sr.submit_evals(np.zeros(tot, dtype=np.float32), np.full(bs, 0.25, dtype=np.float32))
            else:
                raise AssertionError(f"unexpected kind {kind}")
        res = sr.take_result()
        self.assertIs(res["pac_early_stopped"], False)
        self.assertGreaterEqual(res["joint_leaf_states"], 8 * 17)

        # 7c. GumbelIsMctsRunner A/A mirror with H_roll=4: exact 0.000 VP symmetry across Seat 0 & Seat 1
        v8_h4 = {
            **v8_cfg,
            "num_worlds": 4,
            "opening_worlds": 4,
            "endgame_worlds": 4,
            "sims_per_world": 4,
            "virtual_loss_batch": 2,
            "h_roll_turns": 4,
            "h_roll_max_steps": 64,
        }
        h2h = arknova_rs.GumbelIsMctsRunner(
            [(20369605, 0), (20369605, 1)], v8_h4, v8_h4, det_base_seed=20369605, num_threads=2, max_batch_size=256, use_py_rng=False, map_pool=["map0"]
        )
        while True:
            nxt = h2h.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            bs = int(batch["scalars"].shape[0])
            tot = int(np.sum(batch["counts"])) if ("counts" in batch and kind != "rollout_leaf_value") else 0
            logits = (
                np.array([0.04 * math.sin(float(i) * 1.1) for i in range(tot)], dtype=np.float32)
                if kind != "rollout_leaf_value"
                else np.empty(0, dtype=np.float32)
            )
            vals = (
                np.array([math.tanh(0.1 * float(batch["scalars"][r, 0])) for r in range(bs)], dtype=np.float32)
                if kind in ("joint_leaf", "rollout_leaf_value")
                else np.empty(0, dtype=np.float32)
            )
            h2h.submit_evals(logits, vals)
        g_res = h2h.results()
        self.assertEqual(len(g_res), 2)
        self.assertEqual(g_res[0]["scores"], g_res[1]["scores"])

    # 8. Forward: Real 6-Core CPU Latency (med <= 1.5s, high <= 5.5s) & State Budget Ratios
    @unittest.skipUnless(CKPT_2055B.exists(), "2.0-5.5B checkpoint not present")
    def test_v8_macro_online_6core_cpu_latency_and_state_budgets(self):
        torch.set_num_threads(6)
        model, _ = load_ppo_checkpoint(str(CKPT_2055B), torch.device("cpu"), use_ema=True)
        model.eval()
        if hasattr(model, "enable_fast_inference"):
            model.enable_fast_inference(use_bf16=False)
        enc_v = int(getattr(model, "encoder_version", 18))
        enc_v20 = bool(getattr(model, "enc_v20", False))
        use_hist = bool(getattr(model, "use_v20_public_history", False))
        ms = int(getattr(model, "max_seats", 2))
        buf = PinnedStagingBuffer(2048, encoder_version=enc_v, max_seats=ms, enc_v20=enc_v20, collect_history=use_hist)

        def make_spec(preset: str, overrides: dict | None = None):
            return build_v5_macro_spec(
                preset=preset,
                max_seats=ms,
                v18_housing=True,
                enc_v20=enc_v20,
                collect_history=use_hist,
                overrides=overrides,
            )

        spec_g = make_spec("v43_fast", {"skip_p1_thresh": 0.0, "turn_skip_p1_thresh": 0.0, "endgame_skip_p1_thresh": 0.0, "frame_scope": 0})
        spec_probe = make_spec("v43_fast", {"num_worlds": 1, "opening_worlds": 1, "endgame_worlds": 1, "horizon_turns": 1, "opening_horizon_turns": 1, "endgame_horizon_turns": 1, "opp_reply_cands": 0, "verify_extra_worlds": 0, "verify_stage3_worlds": 0, "halving_first_worlds": 0})
        snaps: dict[str, arknova_rs.ParityEnv] = {}
        for seed, mname in [(20360101, "map0"), (20360102, "plan1")]:
            env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name=mname)
            for _ in range(450):
                if env.is_over():
                    break
                opts = env.legal_keys_json()
                fk = str(env.top_frame_kind()).lower()
                if len(opts) >= 2:
                    st = json.loads(env.snapshot_json())
                    t_pp = int(st["players"][int(env.to_move())]["turns_taken"])
                    bkt = None
                    if fk == "action_draft" and "action_draft" not in snaps:
                        bkt = "action_draft"
                    elif fk == "setup_keep" and "setup_keep" not in snaps:
                        bkt = "setup_keep"
                    elif fk == "act_build" and "act_build" not in snaps:
                        bkt = "act_build"
                    elif fk == "turn" and 4 <= t_pp < 12 and "turn_mid" not in snaps:
                        bkt = "turn_mid"
                    elif fk == "turn" and t_pp >= 12 and "turn_late" not in snaps:
                        bkt = "turn_late"
                    elif fk == "discard_final" and "discard_final" not in snaps:
                        bkt = "discard_final"
                    if bkt is not None:
                        pr, _ = run_single_macro_search(env, model, spec_probe, "cpu", det_seed=11, num_threads=2, max_batch_size=256, use_bf16=False, buf=buf)
                        if pr["searched"]:
                            snaps[bkt] = env.clone_env()
                    gr, _ = run_single_macro_search(env, model, spec_g, "cpu", det_seed=11, num_threads=2, max_batch_size=256, use_bf16=False, buf=buf)
                    env.step(int(gr["chosen_idx"]))
                elif len(opts) == 1:
                    env.step(0)
                else:
                    break
            if len(snaps) >= 6:
                break
        self.assertGreaterEqual(len(snaps), 5, f"expected >=5 diverse searched positions, got {list(snaps.keys())}")

        sp_med = make_spec("v8_macro_online_med")
        sp_hi = make_spec("v8_macro_online_high")
        med_times, hi_times = [], []
        for k, env_snap in snaps.items():
            t0 = time.perf_counter()
            run_single_macro_search(env_snap, model, sp_med, "cpu", det_seed=20369701, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            med_times.append((k, round(time.perf_counter() - t0, 3)))

            t1 = time.perf_counter()
            run_single_macro_search(env_snap, model, sp_hi, "cpu", det_seed=20369701, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            hi_times.append((k, round(time.perf_counter() - t1, 3)))

        max_med = max(dt for _, dt in med_times)
        max_hi = max(dt for _, dt in hi_times)
        print(f"  [6-core CPU latency] online_med={med_times} (max={max_med:.2f}s) | online_high={hi_times} (max={max_hi:.2f}s)", flush=True)
        self.assertLessEqual(max_med, 1.50, f"v8_macro_online_med exceeded 1.5s: {med_times}")
        self.assertLessEqual(max_hi, 5.50, f"v8_macro_online_high exceeded 5.5s: {hi_times}")

        sp_43 = make_spec("v43_fast")
        sp_8f = make_spec("v8_macro_fast")
        s43_tot = 0
        s8f_tot = 0
        for env_snap in snaps.values():
            _, p43 = run_single_macro_search(env_snap, model, sp_43, "cpu", det_seed=20369702, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            _, p8f = run_single_macro_search(env_snap, model, sp_8f, "cpu", det_seed=20369702, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            s43_tot += p43.get("pol_states", 0) + p43.get("val_states", 0)
            s8f_tot += p8f.get("pol_states", 0) + p8f.get("val_states", 0)
        fast_ratio = s8f_tot / max(1, s43_tot)
        print(f"  [State Budget] v8_macro_fast / v43_fast = {s8f_tot}/{s43_tot} = {fast_ratio:.3f}x", flush=True)
        self.assertLessEqual(fast_ratio, 1.05, f"v8_macro_fast ratio {fast_ratio:.3f}x > 1.05x")

        sp_t43 = make_spec("v43_titan")
        sp_t8 = make_spec("v8_macro_titan")
        titan_snaps = list(snaps.values())[:4]
        st43_tot = 0
        st8_tot = 0
        for env_snap in titan_snaps:
            _, pt43 = run_single_macro_search(env_snap, model, sp_t43, "cpu", det_seed=20369703, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            _, pt8 = run_single_macro_search(env_snap, model, sp_t8, "cpu", det_seed=20369703, num_threads=4, max_batch_size=1024, use_bf16=False, buf=buf)
            st43_tot += pt43.get("pol_states", 0) + pt43.get("val_states", 0)
            st8_tot += pt8.get("pol_states", 0) + pt8.get("val_states", 0)
        titan_ratio = st8_tot / max(1, st43_tot)
        print(f"  [State Budget] v8_macro_titan / v43_titan = {st8_tot}/{st43_tot} = {titan_ratio:.3f}x", flush=True)
        self.assertLessEqual(titan_ratio, 0.85, f"v8_macro_titan ratio {titan_ratio:.3f}x > 0.85x")


if __name__ == "__main__":
    unittest.main(verbosity=2)
