#!/usr/bin/env python3
"""Pure-CPU unit tests for RT-03, RT-14, and RT-45 hygiene in `run_macro_v5.py`.

Verifies:
  1. `RT-45`: `RESERVED_HOLDOUT_RANGES == ((20261200, 20261299), (20262000, 20264499))` and
     closed-interval intersection blocking (including `20262400`, `20264499`, cross-boundary
     `seed_base=20261990, deals=20`, and `deals=0` edge cases), while allowing `20280000` / `20281000`.
  2. `RT-14 / RT-44`: `V43_E0_BASE` has zero deprecated dead research keys (`v5_*`, `v6_*`, `s2_*`,
     `opp_intent_beta`, `top_two_racing`, `force_expand_all_upgrades`, `upgrade_prior_weight`)
     while locking the empirically validated `C*_Uniform` default (`terminal_anchor_mode=0`,
     `soft_term_anchor_turns=2`, `dynamic_score_center=True`, `legacy_nonterm_score_center_zero=False`,
     `use_learned_belief=False`, `belief_final_min_turn=13`, `belief_hand_mode="off"`) and preserving
     explicit `--exact-terminal-only` / `--terminal-anchor-mode 1` / `--soft-term-anchor-turns 0` pure `tv`.
  3. `RT-45`: `run_macro_v5_h2h` JSON summary includes top-level `seed_base`, `deals`, `n_deals`,
     `seed_range == [seed_base, seed_base + deals - 1]`, `preset_a`, `preset_b`.
  4. `RT-03`: CLI `--help` for `--a-obs-value` / `--b-obs-value` documents privileged `V_world`
     leaf valuation default and `4.5B` `V_obs` 40% weak-pool bias (`107.12% / +5.16 VP`).
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (REPO_ROOT / "py_ext").resolve()
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
for _p in (str(ORACLE_ROOT), str(REPO_ROOT), str(PY_EXT_DIR)):
    if os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import torch
from python.search import run_macro_v5 as rm


class TestCleanHygieneRT45(unittest.TestCase):
    def test_01_rt45_holdout_ranges_and_closed_interval_guard(self) -> None:
        self.assertEqual(
            rm.RESERVED_HOLDOUT_RANGES,
            ((20261200, 20261299), (20262000, 20264499)),
        )
        blocked_cases = [
            (20261200, 1),
            (20261299, 1),
            (20261195, 10),   # [20261195, 20261204] crosses 20261200
            (20262000, 1),
            (20262400, 1),
            (20262400, 0),    # deals=0 single-point guard inside holdout
            (20264499, 1),
            (20264499, 0),
            (20261990, 20),   # [20261990, 20262009] crosses 20262000
            (20261999, 2),    # [20261999, 20262000] touches 20262000
        ]
        for sb, nd in blocked_cases:
            with self.subTest(blocked=(sb, nd)):
                with self.assertRaises(ValueError):
                    rm.assert_non_holdout_seed(sb, nd)

        allowed_cases = [
            (20261190, 10),   # [20261190, 20261199] just below 20261200
            (20261300, 100),  # Dev 20261300..1399
            (20261990, 10),   # [20261990, 20261999] just below 20262000
            (20264500, 100),  # [20264500, 20264599] just above 20264499
            (20280000, 200),
            (20281000, 200),
            (20281000, 0),
        ]
        for sb, nd in allowed_cases:
            with self.subTest(allowed=(sb, nd)):
                rm.assert_non_holdout_seed(sb, nd)

    def test_02_rt14_v43_e0_base_clean_of_dead_research_keys(self) -> None:
        base = rm.V43_E0_BASE
        dead_prefixes = ("v5_", "v6_", "s2_")
        dead_exact = {
            "opp_intent_beta",
            "top_two_racing",
            "force_expand_all_upgrades",
            "upgrade_prior_weight",
        }
        leftovers = [
            k for k in base
            if k.startswith(dead_prefixes) or k in dead_exact
        ]
        self.assertEqual(leftovers, [], f"Deprecated dead keys left in V43_E0_BASE: {leftovers}")
        # Empirically locked C*_Uniform defaults across v43_fast / v43_titan / light / e0
        self.assertEqual(base["terminal_anchor_mode"], 0)
        self.assertEqual(base["soft_term_anchor_turns"], 2)
        self.assertTrue(base["dynamic_score_center"])
        self.assertFalse(base["legacy_nonterm_score_center_zero"])
        self.assertFalse(base["use_learned_belief"])
        self.assertEqual(base["belief_final_min_turn"], 13)
        self.assertEqual(base["belief_hand_mode"], "off")
        self.assertEqual(base["belief_hand_beta"], 0.0)
        self.assertEqual(base["build_per_bucket"], 1)
        for p_name in ("v43_fast", "v43_titan", "light", "e0", "v43"):
            sp = rm.build_v5_macro_spec(preset=p_name)
            self.assertEqual((sp["terminal_anchor_mode"], sp["soft_term_anchor_turns"]), (0, 2), p_name)
            self.assertTrue(sp["dynamic_score_center"], p_name)
            self.assertFalse(sp["legacy_nonterm_score_center_zero"], p_name)
            self.assertFalse(sp["use_learned_belief"], p_name)
            self.assertEqual(sp["belief_hand_mode"], "off", p_name)
            self.assertEqual(sp["belief_final_min_turn"], 13, p_name)
        # v41_titan remains untouched (0, 0, dynamic_score_center=False)
        sp_v41 = rm.build_v5_macro_spec(preset="v41_titan")
        self.assertEqual((sp_v41["terminal_anchor_mode"], sp_v41["soft_term_anchor_turns"]), (0, 0))
        self.assertFalse(sp_v41["dynamic_score_center"])
        # Explicit exact-terminal switches (`--exact-terminal-only`, `--terminal-anchor-mode 1`, `--soft-term-anchor-turns 0`)
        sp_ex1 = rm.build_v5_macro_spec(preset="v43_fast", exact_terminal_only=True)
        sp_ex2 = rm.build_v5_macro_spec(preset="v43_fast", terminal_anchor_mode=1)
        sp_ex3 = rm.build_v5_macro_spec(preset="v43_fast", legacy_soft_term_anchor_turns=0)
        self.assertEqual((sp_ex1["terminal_anchor_mode"], sp_ex1["soft_term_anchor_turns"]), (1, 0))
        self.assertEqual((sp_ex2["terminal_anchor_mode"], sp_ex2["soft_term_anchor_turns"]), (1, 0))
        self.assertEqual((sp_ex3["terminal_anchor_mode"], sp_ex3["soft_term_anchor_turns"]), (1, 0))
        # Old production legacy reproduction still builds cleanly
        sb = rm.build_v5_macro_spec(
            preset="v43_fast",
            legacy_soft_term_anchor_turns=2,
            legacy_nonterm_score_center_zero=True,
            use_learned_belief=True,
            belief_final_temp=0.80,
            belief_final_min_turn=10,
            belief_hand_beta=0.35,
            belief_hand_mode="legacy",
        )
        self.assertEqual((sb["terminal_anchor_mode"], sb["soft_term_anchor_turns"]), (0, 2))
        self.assertTrue(sb["legacy_nonterm_score_center_zero"])
        self.assertEqual(sb["belief_hand_mode"], "legacy")

    def test_03_rt03_cli_help_documents_vworld_leaf_and_vobs_bias(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{PY_EXT_DIR}:{REPO_ROOT}:{ORACLE_ROOT}"
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "python" / "search" / "run_macro_v5.py"), "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        out = proc.stdout
        self.assertIn("--a-obs-value", out)
        self.assertIn("--b-obs-value", out)
        self.assertIn("V_world", out)
        # RT-62 erratum: prod ema_45b_multihead.pt was trained with pool_fraction=0.0 (sequential 100.52%/ECE=0.0143),
        # while pre-commit simultaneous-frame queries exhibit an OOD shortcut.
        self.assertIn("pool_fraction=0.0", out)
        self.assertIn("OOD", out)
        self.assertIn("--sprt", out)

    def test_04_rt45_json_top_level_metadata_emitted_by_h2h(self) -> None:
        self.assertFalse(torch.cuda.is_available())
        ckpt = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")
        if not ckpt.is_file():
            self.skipTest(f"Checkpoint not present: {ckpt}")
        model, _ = rm.load_ppo_checkpoint(str(ckpt), torch.device("cpu"), use_ema=True)
        model.eval()
        sp_g = rm.build_v5_macro_spec(preset="greedy", max_seats=2, v18_housing=True)
        res = rm.run_macro_v5_h2h(
            "rt45_meta_smoke",
            model,
            model,
            torch.device("cpu"),
            spec_a=sp_g,
            spec_b=sp_g,
            n_deals=1,
            seed_base=20281000,
            num_threads=2,
            max_batch_size=32,
            map_pool=["map0"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
            preset_a="greedy",
            preset_b="greedy",
        )
        self.assertEqual(res["seed_base"], 20281000)
        self.assertEqual(res["deals"], 1)
        self.assertEqual(res["n_deals"], 1)
        self.assertEqual(res["seed_range"], [20281000, 20281000])
        self.assertEqual(res["preset_a"], "greedy")
        self.assertEqual(res["preset_b"], "greedy")
        self.assertEqual(res["failed"], 0)
        self.assertEqual(res["truncated"], 0)


    def test_05_clean_e4_dynamic_score_center_cli_toggles_and_live_cpu_step(self) -> None:
        self.assertFalse(torch.cuda.is_available())
        import arknova_rs
        from unittest import mock

        ckpt = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")
        if not ckpt.is_file():
            self.skipTest(f"Checkpoint not present: {ckpt}")
        model, meta = rm.load_ppo_checkpoint(str(ckpt), torch.device("cpu"), use_ema=True)
        model.eval()

        captured: dict = {}

        def _capture_h2h(run_label, model_a, model_b, device, *, spec_a, spec_b, **kwargs):
            captured["spec_a"] = dict(spec_a)
            captured["spec_b"] = dict(spec_b)
            # Validate Rust parse_unified_spec + live MacroH2HRunner init
            runner = arknova_rs.MacroH2HRunner(
                [(20281000, 0), (20281000, 1)],
                spec_a,
                spec_b,
                det_base_seed=20281000 + 99991,
                num_threads=2,
                max_batch_size=32,
                use_py_rng=False,
                map_pool=["map0"],
                max_seats=2,
            )
            self.assertIsNotNone(runner.next_batch())
            return {"dry_run": True}

        with (
            mock.patch.object(rm, "load_ppo_checkpoint", return_value=(model, meta)),
            mock.patch.object(rm, "run_macro_v5_h2h", side_effect=_capture_h2h),
            mock.patch.object(rm, "format_h2h_summary_report", return_value="[dry-run]"),
        ):
            # Case 1: --no-dynamic-score-center -> A=False, B=True
            captured.clear()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_macro_v5.py",
                    "--ckpt-a", str(ckpt),
                    "--preset-a", "v43_fast",
                    "--preset-b", "v43_fast",
                    "--no-dynamic-score-center",
                    "--n-deals", "200",
                    "--seed-base", "20281000",
                    "--device", "cpu",
                    "--no-gpu-lock",
                ],
            ):
                rm.main()
            self.assertIs(captured["spec_a"]["dynamic_score_center"], False)
            self.assertIs(captured["spec_b"]["dynamic_score_center"], True)

            # Case 2: --b-no-dynamic-score-center -> A=True, B=False
            captured.clear()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_macro_v5.py",
                    "--ckpt-a", str(ckpt),
                    "--preset-a", "v43_fast",
                    "--preset-b", "v43_fast",
                    "--b-no-dynamic-score-center",
                    "--n-deals", "200",
                    "--seed-base", "20281000",
                    "--device", "cpu",
                    "--no-gpu-lock",
                ],
            ):
                rm.main()
            self.assertIs(captured["spec_a"]["dynamic_score_center"], True)
            self.assertIs(captured["spec_b"]["dynamic_score_center"], False)

            # Case 3: explicit --dynamic-score-center & --b-dynamic-score-center on v41_titan (default False)
            captured.clear()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_macro_v5.py",
                    "--ckpt-a", str(ckpt),
                    "--preset-a", "v41_titan",
                    "--preset-b", "v41_titan",
                    "--dynamic-score-center",
                    "--b-dynamic-score-center",
                    "--n-deals", "200",
                    "--seed-base", "20281000",
                    "--device", "cpu",
                    "--no-gpu-lock",
                ],
            ):
                rm.main()
            self.assertIs(captured["spec_a"]["dynamic_score_center"], True)
            self.assertIs(captured["spec_b"]["dynamic_score_center"], True)

            # Case 3b: default C*_Uniform vs explicit --exact-terminal-only & --b-terminal-anchor-mode 1
            captured.clear()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_macro_v5.py",
                    "--ckpt-a", str(ckpt),
                    "--preset-a", "v43_fast",
                    "--preset-b", "v43_fast",
                    "--exact-terminal-only",
                    "--b-terminal-anchor-mode", "1",
                    "--n-deals", "200",
                    "--seed-base", "20282000",
                    "--device", "cpu",
                    "--no-gpu-lock",
                ],
            ):
                rm.main()
            self.assertEqual((captured["spec_a"]["terminal_anchor_mode"], captured["spec_a"]["soft_term_anchor_turns"]), (1, 0))
            self.assertEqual((captured["spec_b"]["terminal_anchor_mode"], captured["spec_b"]["soft_term_anchor_turns"]), (1, 0))

        # Case 4: Live CPU 1-step SingleMacroSearch with dynamic_score_center=False (c=0.0 unified)
        env = arknova_rs.ParityEnv(20281000, False, map_name="map0")
        sp_c0 = rm.build_v5_macro_spec(
            preset="v43_fast",
            dynamic_score_center=False,
            overrides={
                "num_worlds": 2,
                "opening_worlds": 2,
                "horizon_turns": 2,
                "opening_horizon_turns": 2,
                "max_cands": 2,
                "opening_max_cands": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
            },
        )
        self.assertIs(sp_c0["dynamic_score_center"], False)
        res_live, _ = rm.run_single_macro_search(
            env,
            model,
            sp_c0,
            torch.device("cpu"),
            det_seed=20281000,
            num_threads=2,
            use_bf16=False,
            use_packed_obs=True,
        )
        self.assertIn("chosen_idx", res_live)


if __name__ == "__main__":
    unittest.main(verbosity=2)
