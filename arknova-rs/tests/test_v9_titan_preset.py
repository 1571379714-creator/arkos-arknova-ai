#!/usr/bin/env python3
"""Pure-CPU bidirectional unit tests for the official `v9_titan` MacroSearch preset (`#389`).

Verifies:
  1. `v9_titan` resolves identically to `v43_titan` + `build_per_bucket=2` (all other fields
     bit-for-bit identical, zero `v7_turbo` constants, exact match to `#376/#382/#385/#388`).
  2. `v43_fast`, `v43_titan`, and `v9_fast` presets remain 100% bit-for-bit unchanged.
  3. `v9_titan` passes `build_v5_macro_spec` + `validate_macro_spec` + live Rust `MacroSearcher`
     under BOTH `enc_v20=True` (`next_batch`) and `enc_v21=True` (`next_batch_v21`) without
     triggering any `v7_turbo` guard, while `v7_turbo` remains strictly rejected on `enc_v21=True`.
  4. CLI `_PRESET_CHOICES` includes `v9_titan` cleanly; red-line `model_ppo.py` has 0 diff.
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = REPO_ROOT / "py_ext"
for _p in (str(REPO_ROOT), str(PY_EXT_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np
import arknova_rs

from python.search.run_macro_v5 import (
    TITAN_BUDGET,
    V43_ALGO_FLAGS,
    V43_E0_BASE,
    V9_FAST_BASE,
    V9_TITAN_BASE,
    build_v5_macro_spec,
    validate_macro_spec,
)

V7_TURBO_FORBIDDEN_FIELDS = (
    "top_two_racing",
    "race_eps",
    "rollout_skip_trivial_frames",
    "cand_cum_prob",
    "sub_horizon_turns",
    "sub_num_worlds",
    "screen_worlds",
)


class TestV9TitanPreset(unittest.TestCase):
    def test_01_v9_titan_bit_exact_v43_titan_plus_bpb2_and_zero_v7_turbo(self) -> None:
        """Forward: `v9_titan` == `v43_titan` + `build_per_bucket=2` across enc_v18/v20/v21."""
        for kw in (
            dict(enc_v20=False, enc_v21=False, collect_history=False),
            dict(enc_v20=True, enc_v21=False, collect_history=True),
            dict(enc_v20=False, enc_v21=True, collect_history=True),
        ):
            sp_v9t = validate_macro_spec(build_v5_macro_spec(preset="v9_titan", **kw), role="v9_titan")
            sp_ref_override = validate_macro_spec(
                build_v5_macro_spec(preset="v43_titan", build_per_bucket=2, **kw),
                role="v43_titan_bpb2",
            )
            sp_ref_json = validate_macro_spec(
                build_v5_macro_spec(preset="v43_titan", overrides={"build_per_bucket": 2}, **kw),
                role="v43_titan_json_bpb2",
            )
            sp_titan = validate_macro_spec(build_v5_macro_spec(preset="v43_titan", **kw), role="v43_titan")

            self.assertEqual(sp_v9t, sp_ref_override, f"Mismatch vs build_per_bucket=2 for {kw}")
            self.assertEqual(sp_v9t, sp_ref_json, f"Mismatch vs overrides={{build_per_bucket:2}} for {kw}")

            diffs = {
                k: (sp_titan.get(k), sp_v9t.get(k))
                for k in set(sp_titan) | set(sp_v9t)
                if sp_titan.get(k) != sp_v9t.get(k)
            }
            self.assertEqual(diffs, {"build_per_bucket": (1, 2)}, f"Unexpected diff vs v43_titan: {diffs}")

            # Verify zero v7_turbo shortcut leakage
            for fld in V7_TURBO_FORBIDDEN_FIELDS:
                val = sp_v9t.get(fld, 0)
                self.assertFalse(bool(val), f"v9_titan leaked v7_turbo field {fld}={val!r}")

        # Verify base constant dict directly
        expected_base = {**V43_E0_BASE, **TITAN_BUDGET, **V43_ALGO_FLAGS, "build_per_bucket": 2}
        self.assertEqual(V9_TITAN_BASE, expected_base)

    def test_02_existing_presets_v43_fast_v43_titan_v9_fast_unchanged(self) -> None:
        """Reverse: `v43_fast`, `v43_titan`, and `v9_fast` remain 100% bit-for-bit untouched."""
        sp_fast = build_v5_macro_spec(preset="v43_fast", enc_v20=True, collect_history=True)
        sp_titan = build_v5_macro_spec(preset="v43_titan", enc_v20=True, collect_history=True)
        sp_v9f = build_v5_macro_spec(preset="v9_fast", enc_v20=True, collect_history=True)

        # v43_fast core invariants
        self.assertEqual(sp_fast["build_per_bucket"], 1)
        self.assertEqual(sp_fast["num_worlds"], 16)
        self.assertEqual(sp_fast["horizon_turns"], 18)
        self.assertEqual(sp_fast["max_rollout_steps"], 260)
        self.assertEqual(sp_fast["opening_worlds"], 24)
        self.assertEqual(sp_fast["endgame_worlds"], 24)
        self.assertEqual(sp_fast["halving_first_worlds"], 6)
        self.assertEqual(sp_fast["verify_extra_worlds"], 12)
        self.assertEqual(sp_fast["verify_stage3_worlds"], 16)
        self.assertEqual(sp_fast["me_next_cands"], 0)
        self.assertEqual(sp_fast["terminal_anchor_mode"], 0)
        self.assertEqual(sp_fast["soft_term_anchor_turns"], 2)
        self.assertTrue(sp_fast["dynamic_score_center"])
        self.assertEqual(sp_fast["belief_hand_mode"], "off")

        # v43_titan core invariants (bpb=1 MUST stay untouched)
        self.assertEqual(sp_titan["build_per_bucket"], 1)
        self.assertEqual(sp_titan["num_worlds"], 24)
        self.assertEqual(sp_titan["horizon_turns"], 16)
        self.assertEqual(sp_titan["opening_worlds"], 48)
        self.assertEqual(sp_titan["opening_horizon_turns"], 14)
        self.assertEqual(sp_titan["max_rollout_steps"], 300)
        self.assertEqual(sp_titan["endgame_worlds"], 48)
        self.assertEqual(sp_titan["verify_extra_worlds"], 40)
        self.assertEqual(sp_titan["verify_stage3_worlds"], 64)
        self.assertEqual(sp_titan["halving_first_worlds"], 0)
        self.assertEqual(sp_titan["max_cands"], 8)
        self.assertEqual(sp_titan["opening_max_cands"], 14)
        self.assertEqual(sp_titan["expand_turn_macros"], 3)
        self.assertEqual(sp_titan["me_next_cands"], 2)
        self.assertAlmostEqual(sp_titan["me_next_p_thresh"], 0.80, places=6)
        self.assertAlmostEqual(sp_titan["me_max_w"], 0.75, places=6)

        # v9_fast exact world-count delta vs v43_titan (bpb=1 untouched)
        diffs_v9f = {
            k: (sp_titan.get(k), sp_v9f.get(k))
            for k in set(sp_titan) | set(sp_v9f)
            if sp_titan.get(k) != sp_v9f.get(k)
        }
        self.assertEqual(
            diffs_v9f,
            {
                "num_worlds": (24, 14),
                "opening_worlds": (48, 24),
                "endgame_worlds": (48, 28),
                "verify_extra_worlds": (40, 20),
                "verify_stage3_worlds": (64, 32),
            },
        )
        self.assertEqual(V9_FAST_BASE["build_per_bucket"], 1)

    def test_03_live_macro_searcher_enc_v20_and_enc_v21_plus_v7_turbo_guard(self) -> None:
        """Bidirectional live-.so test: `v9_titan` runs on enc_v20 & enc_v21; `v7_turbo` stays blocked on enc_v21."""
        # Reverse guard: v7_turbo MUST still raise ValueError on enc_v21=True
        with self.assertRaises(ValueError):
            build_v5_macro_spec(preset="v7_turbo", enc_v21=True, collect_history=True)
        with self.assertRaises(ValueError):
            validate_macro_spec(
                build_v5_macro_spec(preset="v9_titan", enc_v21=True, collect_history=True, overrides={"cand_cum_prob": 0.92}),
                role="poisoned_v9_titan",
            )

        # Live pure-CPU Rust MacroSearcher smoke on a real game state for BOTH enc_v20 & enc_v21
        env = arknova_rs.ParityEnv(seed=20376901, use_py_rng=False, map_name="map0", promo_packs=["all"])
        for _ in range(12):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            env.step_by_key_json(ks[0])

        # (a) enc_v20=True (`2.0-5.5B` path)
        sp_v20 = validate_macro_spec(build_v5_macro_spec(preset="v9_titan", enc_v20=True, collect_history=True), role="v20")
        srch_v20 = arknova_rs.MacroSearcher(env, sp_v20, det_seed=20376902, num_threads=2, max_batch_size=128)
        nxt_v20 = srch_v20.next_batch()
        self.assertIsNotNone(nxt_v20)
        kind20, b20 = nxt_v20
        self.assertEqual(kind20, "policy")
        n_opts20 = int(np.asarray(b20["counts"]).sum())
        self.assertGreater(n_opts20, 0)
        srch_v20.submit_evals(np.zeros(n_opts20, dtype=np.float32), np.zeros(0, dtype=np.float32))

        # (b) enc_v21=True (`v21_fp` path)
        sp_v21 = validate_macro_spec(build_v5_macro_spec(preset="v9_titan", enc_v21=True, collect_history=True), role="v21")
        srch_v21 = arknova_rs.MacroSearcher(env, sp_v21, det_seed=20376903, num_threads=2, max_batch_size=128)
        nxt_v21 = srch_v21.next_batch_v21()
        self.assertIsNotNone(nxt_v21)
        kind21, b21 = nxt_v21
        self.assertEqual(kind21, "policy")
        n_opts21 = int(b21["total_options"])
        self.assertGreater(n_opts21, 0)
        srch_v21.submit_evals(np.zeros(n_opts21, dtype=np.float32), np.zeros(0, dtype=np.float32))

        # Verify CLI registration + red-line untouched
        src_rm = (REPO_ROOT / "python/search/run_macro_v5.py").read_text(encoding="utf-8")
        self.assertIn('"v9_titan"', src_rm)
        res_mppo = subprocess.run(
            ["git", "diff", "main", "--", "python/ppo/model_ppo.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_mppo.stdout.strip(), "", "Red-line model_ppo.py must have 0 diff!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
