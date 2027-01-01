#!/usr/bin/env python3
"""Pure-CPU bidirectional unit tests for the official `v10_apex` MacroSearch preset (`#437`).

Verifies:
  1. `v10_apex` resolves bit-for-bit identically to `v9_titan` + the exact 11 validated D3
     overrides across `enc_v18` / `enc_v20` / `enc_v21`, with zero `v7_turbo` constants.
  2. `v43_fast`, `v43_titan`, `v9_fast`, and `v9_titan` remain 100% bit-for-bit untouched
     (including `semantic_sub_strat` omitted/False).
  3. Live pure-CPU `MacroSearcher` 1-step smoke on `v10_apex` under BOTH `enc_v20=True`
     (`next_batch`) and `enc_v21=True` (`next_batch_v21`), while poisoned `v7_turbo` overrides
     stay strictly blocked on `enc_v21=True`.
  4. CLI `--preset-a v10_apex` / `--preset-b v43_fast` parsing cleanly accepts `v10_apex`;
     red-line `python/ppo/model_ppo.py` has 0 diff vs `main` and `crates/` has 0 diff vs `HEAD`.
"""
from __future__ import annotations

import json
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
    V10_APEX_BASE,
    V9_TITAN_BASE,
    build_v5_macro_spec,
    validate_macro_spec,
)

D3_EXACT_11_OVERRIDES: dict[str, object] = {
    "build_per_bucket": 3,
    "max_cands": 10,
    "min_cand_prob": 0.005,
    "turn_skip_p1_thresh": 0.994,
    "expand_turn_macros": 4,
    "num_worlds": 32,
    "endgame_worlds": 64,
    "verify_extra_worlds": 56,
    "verify_stage3_worlds": 80,
    "verify_top_k": 4,
    "semantic_sub_strat": True,
}

V7_TURBO_FORBIDDEN_FIELDS = (
    "top_two_racing",
    "race_eps",
    "rollout_skip_trivial_frames",
    "cand_cum_prob",
    "sub_horizon_turns",
    "sub_num_worlds",
    "screen_worlds",
)


class TestV10ApexPreset(unittest.TestCase):
    def test_01_v10_apex_bit_exact_v9_titan_plus_11_d3_overrides_and_zero_v7_turbo(self) -> None:
        """Forward: `v10_apex` == `v9_titan` + exact 11 D3 overrides across enc_v18/v20/v21."""
        self.assertEqual(len(D3_EXACT_11_OVERRIDES), 11)
        self.assertEqual(V10_APEX_BASE, {**V9_TITAN_BASE, **D3_EXACT_11_OVERRIDES})

        d3_json = json.loads(
            '{"build_per_bucket":3,"max_cands":10,"min_cand_prob":0.005,'
            '"turn_skip_p1_thresh":0.994,"expand_turn_macros":4,"num_worlds":32,'
            '"endgame_worlds":64,"verify_extra_worlds":56,"verify_stage3_worlds":80,'
            '"verify_top_k":4,"semantic_sub_strat":true}'
        )
        self.assertEqual(d3_json, D3_EXACT_11_OVERRIDES)

        for kw in (
            dict(enc_v20=False, enc_v21=False, collect_history=False),
            dict(enc_v20=True, enc_v21=False, collect_history=True),
            dict(enc_v20=False, enc_v21=True, collect_history=True),
        ):
            sp_apex = validate_macro_spec(build_v5_macro_spec(preset="v10_apex", **kw), role="v10_apex")
            sp_d3 = validate_macro_spec(
                build_v5_macro_spec(preset="v9_titan", overrides=d3_json, **kw),
                role="v9_titan_d3_json",
            )
            sp_v9t = validate_macro_spec(build_v5_macro_spec(preset="v9_titan", **kw), role="v9_titan")

            self.assertEqual(sp_apex, sp_d3, f"v10_apex diverged from v9_titan + D3 JSON for {kw}")
            self.assertTrue(sp_apex["semantic_sub_strat"])

            diffs = {
                k: (sp_v9t.get(k), sp_apex.get(k))
                for k in set(sp_v9t) | set(sp_apex)
                if sp_v9t.get(k) != sp_apex.get(k)
            }
            self.assertEqual(
                set(diffs.keys()),
                set(D3_EXACT_11_OVERRIDES.keys()),
                f"Unexpected key diff vs v9_titan: {diffs}",
            )
            for k, expected in D3_EXACT_11_OVERRIDES.items():
                self.assertEqual(sp_apex[k], expected, f"Field {k} mismatch in v10_apex")

            for fld in V7_TURBO_FORBIDDEN_FIELDS:
                val = sp_apex.get(fld, 0)
                self.assertFalse(bool(val), f"v10_apex leaked v7_turbo field {fld}={val!r}")

    def test_02_existing_presets_untouched_and_semantic_off(self) -> None:
        """Reverse: `v43_fast`, `v43_titan`, `v9_fast`, `v9_titan` remain bit-exact & semantic OFF."""
        for preset in ("v43_fast", "v43_titan", "v9_fast", "v9_titan"):
            sp = build_v5_macro_spec(preset=preset, enc_v20=True, collect_history=True)
            self.assertNotIn("semantic_sub_strat", sp, f"{preset} must not set semantic_sub_strat")
            self.assertFalse(bool(sp.get("semantic_sub_strat", False)))

        sp_fast = build_v5_macro_spec(preset="v43_fast", enc_v20=True, collect_history=True)
        sp_titan = build_v5_macro_spec(preset="v43_titan", enc_v20=True, collect_history=True)
        sp_v9f = build_v5_macro_spec(preset="v9_fast", enc_v20=True, collect_history=True)
        sp_v9t = build_v5_macro_spec(preset="v9_titan", enc_v20=True, collect_history=True)
        self.assertEqual(sp_fast["build_per_bucket"], 1)
        self.assertEqual(sp_titan["build_per_bucket"], 1)
        self.assertEqual(sp_v9f["build_per_bucket"], 1)
        self.assertEqual(sp_v9t["build_per_bucket"], 2)
        self.assertEqual(sp_v9t["num_worlds"], 24)
        self.assertEqual(sp_v9t["max_cands"], 8)
        self.assertEqual(sp_v9t["expand_turn_macros"], 3)

        # Explicit kwarg/override can still toggle semantic_sub_strat off on v10_apex if desired
        sp_apex_nosem = build_v5_macro_spec(preset="v10_apex", semantic_sub_strat=False, enc_v20=True)
        self.assertFalse(sp_apex_nosem["semantic_sub_strat"])

    def test_03_live_macro_searcher_v20_and_v21_cli_and_redlines(self) -> None:
        """Bidirectional live-.so test: `v10_apex` runs on enc_v20 & enc_v21; v7_turbo blocked; CLI & red-lines."""
        with self.assertRaises(ValueError):
            validate_macro_spec(
                build_v5_macro_spec(
                    preset="v10_apex",
                    enc_v21=True,
                    collect_history=True,
                    overrides={"cand_cum_prob": 0.92},
                ),
                role="poisoned_v10_apex",
            )

        env = arknova_rs.ParityEnv(seed=20380991, use_py_rng=False, map_name="map0", promo_packs=["all"])
        for _ in range(12):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            env.step_by_key_json(ks[0])

        # (a) enc_v20=True (`2.0-5.5B` path)
        sp_v20 = validate_macro_spec(
            build_v5_macro_spec(preset="v10_apex", enc_v20=True, collect_history=True),
            role="v10_apex_v20",
        )
        srch_v20 = arknova_rs.MacroSearcher(env, sp_v20, det_seed=20380992, num_threads=2, max_batch_size=128)
        nxt_v20 = srch_v20.next_batch()
        self.assertIsNotNone(nxt_v20)
        kind20, b20 = nxt_v20
        self.assertEqual(kind20, "policy")
        n_opts20 = int(np.asarray(b20["counts"]).sum())
        self.assertGreater(n_opts20, 0)
        srch_v20.submit_evals(np.zeros(n_opts20, dtype=np.float32), np.zeros(0, dtype=np.float32))

        # (b) enc_v21=True (`v21_fp` path)
        sp_v21 = validate_macro_spec(
            build_v5_macro_spec(preset="v10_apex", enc_v21=True, collect_history=True),
            role="v10_apex_v21",
        )
        srch_v21 = arknova_rs.MacroSearcher(env, sp_v21, det_seed=20380993, num_threads=2, max_batch_size=128)
        nxt_v21 = srch_v21.next_batch_v21()
        self.assertIsNotNone(nxt_v21)
        kind21, b21 = nxt_v21
        self.assertEqual(kind21, "policy")
        n_opts21 = int(b21["total_options"])
        self.assertGreater(n_opts21, 0)
        srch_v21.submit_evals(np.zeros(n_opts21, dtype=np.float32), np.zeros(0, dtype=np.float32))

        # Verify CLI `_PRESET_CHOICES` lists `v10_apex`
        src_rm = (REPO_ROOT / "python/search/run_macro_v5.py").read_text(encoding="utf-8")
        self.assertIn('"v10_apex"', src_rm)
        help_res = subprocess.run(
            [sys.executable, "-B", "python/search/run_macro_v5.py", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("v10_apex", help_res.stdout)

        # Red-line guards: zero model_ppo.py diff vs main, zero crates/ diff vs HEAD
        res_mppo = subprocess.run(
            ["git", "diff", "main", "--", "python/ppo/model_ppo.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_mppo.stdout.strip(), "", "Red-line model_ppo.py must have 0 diff!")
        res_crates = subprocess.run(
            ["git", "diff", "HEAD", "--", "crates/"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_crates.stdout.strip(), "", "v10_apex PR must not modify Rust crates/!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
