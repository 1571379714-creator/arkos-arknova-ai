#!/usr/bin/env python3
"""Pure-CPU bidirectional live-.so tests for the full Arkos 2.2 `v10` 4-tier search ladder (`#475`).

Verifies:
  1. `v10_light` (`medium`), `v10_fast` (`high`), `v10_pro` (`max`), and `v10_apex` (`ultra`)
     resolve bit-for-bit identically to their validated `#474` `v2` / `#440` D3 specs across
     `enc_v18`, `enc_v20`, and `enc_v21`, with zero `v7_turbo` constants.
  2. All legacy presets (`light`/`V5_LIGHT_BASE`, `v43_fast`, `v43_titan`, `v9_fast`, `v9_titan`)
     remain 100% bit-for-bit untouched with `semantic_sub_strat` omitted/False.
  3. Live pure-CPU Rust `MacroSearcher` 1-step smoke on `v10_light`, `v10_fast`, and `v10_pro`
     under BOTH `enc_v20=True` (`next_batch`) and `enc_v21=True` (`next_batch_v21`), while
     poisoned `v7_turbo` overrides stay strictly blocked on `enc_v21=True`.
  4. CLI `--help` registers all 4 `v10_*` presets; red-line `python/ppo/model_ppo.py` has 0 diff
     vs `main` and `crates/` has 0 diff vs `HEAD`.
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
    V10_FAST_BASE,
    V10_LIGHT_BASE,
    V10_PRO_BASE,
    V5_LIGHT_BASE,
    V9_TITAN_BASE,
    build_v5_macro_spec,
    validate_macro_spec,
)

V10_LIGHT_EXACT_OVERRIDES: dict[str, object] = {
    "num_worlds": 8,
    "opening_worlds": 12,
    "endgame_worlds": 14,
    "max_cands": 6,
    "opening_max_cands": 8,
    "halving_first_worlds": 0,
    "verify_extra_worlds": 10,
    "verify_stage3_worlds": 0,
    "build_per_bucket": 2,
    "semantic_sub_strat": True,
}

V10_FAST_EXACT_OVERRIDES: dict[str, object] = {
    "num_worlds": 12,
    "opening_worlds": 20,
    "endgame_worlds": 24,
    "verify_extra_worlds": 18,
    "verify_stage3_worlds": 28,
    "semantic_sub_strat": True,
}

V10_PRO_EXACT_OVERRIDES: dict[str, object] = {
    "build_per_bucket": 3,
    "num_worlds": 20,
    "opening_worlds": 36,
    "endgame_worlds": 40,
    "verify_extra_worlds": 32,
    "verify_stage3_worlds": 48,
    "semantic_sub_strat": True,
}

V10_APEX_EXACT_OVERRIDES: dict[str, object] = {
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


class TestV10TierPresets(unittest.TestCase):
    def test_01_all_four_v10_presets_bit_exact_vs_validated_specs_and_zero_v7_turbo(self) -> None:
        """Forward: `v10_light/fast/pro/apex` match validated `#474`/`#440` specs across enc_v18/v20/v21."""
        self.assertEqual(V10_LIGHT_BASE, {**V5_LIGHT_BASE, **V10_LIGHT_EXACT_OVERRIDES})
        self.assertEqual(V10_FAST_BASE, {**V9_TITAN_BASE, **V10_FAST_EXACT_OVERRIDES})
        self.assertEqual(V10_PRO_BASE, {**V9_TITAN_BASE, **V10_PRO_EXACT_OVERRIDES})
        self.assertEqual(V10_APEX_BASE, {**V9_TITAN_BASE, **V10_APEX_EXACT_OVERRIDES})

        spec_cases = (
            ("v10_light", "light", V10_LIGHT_EXACT_OVERRIDES, "tier_med_135b_v10light_v2_vs_55b_v5light_100d.json"),
            ("v10_fast", "v9_titan", V10_FAST_EXACT_OVERRIDES, "tier_high_135b_v10fast_v2_vs_55b_v43fast_100d.json"),
            ("v10_pro", "v9_titan", V10_PRO_EXACT_OVERRIDES, "tier_max_135b_v10pro_v2_vs_55b_v43pro_100d.json"),
            ("v10_apex", "v9_titan", V10_APEX_EXACT_OVERRIDES, None),
        )

        for preset, ref_preset, ov, v2_json_name in spec_cases:
            for kw in (
                dict(enc_v20=False, enc_v21=False, collect_history=False),
                dict(enc_v20=True, enc_v21=False, collect_history=True),
                dict(enc_v20=False, enc_v21=True, collect_history=True),
            ):
                sp = validate_macro_spec(build_v5_macro_spec(preset=preset, **kw), role=preset)
                sp_ref = validate_macro_spec(
                    build_v5_macro_spec(preset=ref_preset, overrides=ov, **kw),
                    role=f"{ref_preset}_ov",
                )
                self.assertEqual(sp, sp_ref, f"{preset} diverged from {ref_preset}+overrides for {kw}")
                self.assertTrue(sp["semantic_sub_strat"], f"{preset} must enable semantic_sub_strat")
                self.assertEqual(sp["halving_first_worlds"], 0, f"{preset} must keep K=0")
                self.assertGreaterEqual(sp["build_per_bucket"], 2, f"{preset} must have bpb>=2")

                for fld in V7_TURBO_FORBIDDEN_FIELDS:
                    val = sp.get(fld, 0)
                    self.assertFalse(bool(val), f"{preset} leaked v7_turbo field {fld}={val!r}")

            # If validated #474 v2 JSON is present locally, assert 100% bit-identity against `spec_a`!
            if v2_json_name is not None:
                v2_path = REPO_ROOT / "runs/a22_v3_stage2_tiers_v2" / v2_json_name
                if v2_path.exists():
                    ref_spec_a = json.loads(v2_path.read_text(encoding="utf-8"))["spec_a"]
                    sp_v21 = validate_macro_spec(
                        build_v5_macro_spec(preset=preset, enc_v21=True, collect_history=True),
                        role=f"{preset}_v21_disk_check",
                    )
                    sp_v21_priv = {**sp_v21, "privileged": True}
                    self.assertEqual(
                        sp_v21_priv,
                        ref_spec_a,
                        f"{preset} does not match validated disk JSON {v2_json_name} spec_a bit-for-bit!",
                    )

    def test_02_legacy_presets_bit_exact_untouched_and_semantic_off(self) -> None:
        """Reverse: `light`, `v43_fast`, `v43_titan`, `v9_fast`, `v9_titan` remain untouched & semantic OFF."""
        for preset in ("light", "v43_fast", "v43_titan", "v9_fast", "v9_titan"):
            sp = build_v5_macro_spec(preset=preset, enc_v20=True, collect_history=True)
            self.assertNotIn("semantic_sub_strat", sp, f"{preset} must not set semantic_sub_strat")
            self.assertFalse(bool(sp.get("semantic_sub_strat", False)))

        sp_light = build_v5_macro_spec(preset="light", enc_v20=True, collect_history=True)
        self.assertEqual(sp_light["num_worlds"], 8)
        self.assertEqual(sp_light["opening_worlds"], 10)
        self.assertEqual(sp_light["endgame_worlds"], 12)
        self.assertEqual(sp_light["halving_first_worlds"], 4)
        self.assertEqual(sp_light["verify_extra_worlds"], 6)
        self.assertEqual(sp_light["verify_stage3_worlds"], 0)
        self.assertEqual(sp_light["max_cands"], 4)
        self.assertEqual(sp_light["opening_max_cands"], 6)
        self.assertEqual(sp_light["build_per_bucket"], 1)

        sp_fast = build_v5_macro_spec(preset="v43_fast", enc_v20=True, collect_history=True)
        sp_titan = build_v5_macro_spec(preset="v43_titan", enc_v20=True, collect_history=True)
        sp_v9f = build_v5_macro_spec(preset="v9_fast", enc_v20=True, collect_history=True)
        sp_v9t = build_v5_macro_spec(preset="v9_titan", enc_v20=True, collect_history=True)
        self.assertEqual(sp_fast["build_per_bucket"], 1)
        self.assertEqual(sp_fast["halving_first_worlds"], 6)
        self.assertEqual(sp_titan["build_per_bucket"], 1)
        self.assertEqual(sp_titan["num_worlds"], 24)
        self.assertEqual(sp_v9f["num_worlds"], 14)
        self.assertEqual(sp_v9t["build_per_bucket"], 2)
        self.assertEqual(sp_v9t["num_worlds"], 24)

        # Explicit kwarg can still toggle semantic_sub_strat off on any v10_* preset
        for preset in ("v10_light", "v10_fast", "v10_pro", "v10_apex"):
            sp_off = build_v5_macro_spec(preset=preset, semantic_sub_strat=False, enc_v20=True)
            self.assertFalse(sp_off["semantic_sub_strat"])

    def test_03_live_macro_searcher_v20_v21_v7_guard_cli_and_redlines(self) -> None:
        """Bidirectional live-.so test on `v10_light/fast/pro` (enc_v20 & enc_v21), CLI & red-lines."""
        env = arknova_rs.ParityEnv(seed=20382981, use_py_rng=False, map_name="map0", promo_packs=["all"])
        for _ in range(12):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            env.step_by_key_json(ks[0])

        for i, preset in enumerate(("v10_light", "v10_fast", "v10_pro")):
            # Poisoned v7_turbo override must still raise ValueError on enc_v21=True
            with self.assertRaises(ValueError):
                validate_macro_spec(
                    build_v5_macro_spec(
                        preset=preset,
                        enc_v21=True,
                        collect_history=True,
                        overrides={"cand_cum_prob": 0.92},
                    ),
                    role=f"poisoned_{preset}",
                )

            # (a) enc_v20=True (`2.0-5.5B` path)
            sp_v20 = validate_macro_spec(
                build_v5_macro_spec(preset=preset, enc_v20=True, collect_history=True),
                role=f"{preset}_v20",
            )
            srch_v20 = arknova_rs.MacroSearcher(
                env, sp_v20, det_seed=20382982 + i * 2, num_threads=2, max_batch_size=128
            )
            nxt_v20 = srch_v20.next_batch()
            self.assertIsNotNone(nxt_v20, f"{preset} enc_v20 next_batch returned None")
            kind20, b20 = nxt_v20
            self.assertEqual(kind20, "policy")
            n_opts20 = int(np.asarray(b20["counts"]).sum())
            self.assertGreater(n_opts20, 0)
            srch_v20.submit_evals(np.zeros(n_opts20, dtype=np.float32), np.zeros(0, dtype=np.float32))

            # (b) enc_v21=True (`v21_fp` path)
            sp_v21 = validate_macro_spec(
                build_v5_macro_spec(preset=preset, enc_v21=True, collect_history=True),
                role=f"{preset}_v21",
            )
            srch_v21 = arknova_rs.MacroSearcher(
                env, sp_v21, det_seed=20382983 + i * 2, num_threads=2, max_batch_size=128
            )
            nxt_v21 = srch_v21.next_batch_v21()
            self.assertIsNotNone(nxt_v21, f"{preset} enc_v21 next_batch_v21 returned None")
            kind21, b21 = nxt_v21
            self.assertEqual(kind21, "policy")
            n_opts21 = int(b21["total_options"])
            self.assertGreater(n_opts21, 0)
            srch_v21.submit_evals(np.zeros(n_opts21, dtype=np.float32), np.zeros(0, dtype=np.float32))

        # CLI `--help` must list all 4 v10_* presets
        help_res = subprocess.run(
            [sys.executable, "-B", "python/search/run_macro_v5.py", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        for preset in ("v10_light", "v10_fast", "v10_pro", "v10_apex"):
            self.assertIn(preset, help_res.stdout, f"CLI --help missing {preset}")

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
        self.assertEqual(res_crates.stdout.strip(), "", "v10 tier presets PR must not modify Rust crates/!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
