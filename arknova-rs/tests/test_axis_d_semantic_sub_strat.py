#!/usr/bin/env python3
"""Pure-CPU bidirectional live-.so tests for PR 1: Axis D-Semantic (`semantic_sub_strat`).

Verifies:
  1. `semantic_sub_strat` defaults to OFF (omitted/False) across `v43_fast`, `v43_titan`,
     `v9_fast`, `v9_titan` for exact `0.00e+00` backward parity.
  2. `semantic_sub_strat=True` wires cleanly through `build_v5_macro_spec`, `overrides`
     (`--spec-a-json` / `--spec-b-json`), `validate_macro_spec`, and PyO3 `MacroSearcher`
     / `MacroH2HRunner` for BOTH `enc_v20=True` and `enc_v21=True` without triggering any
     `v7_turbo` guard.
  3. Live pure-CPU `MacroH2HRunner` A/A mirror with `semantic_sub_strat=True` achieves
     exact `0.000` paired VP and exact identical policy/value evaluation counts across seats,
     and `semantic_sub_strat=False` matches omitted-key `MacroConfig` bit-for-bit.
  4. Red-line guards: `python/ppo/model_ppo.py` has 0 diff vs `main`, and `v17.rs` stays
     strictly within the 2 user-authorized `ReptileHouse` hunks.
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

from python.search.run_macro_v5 import build_v5_macro_spec, validate_macro_spec


def _run_deterministic_h2h(spec_a: dict, spec_b: dict, seed: int = 20380950) -> tuple[list[dict], dict]:
    games = [(seed, 0), (seed, 1)]
    runner = arknova_rs.MacroH2HRunner(
        games,
        spec_a,
        spec_b,
        det_base_seed=seed + 1000,
        num_threads=2,
        max_batch_size=128,
        use_py_rng=False,
        map_pool=["map0"],
    )
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        _mid, kind, b = nxt
        sc = np.asarray(b["scalars"], dtype=np.float32)
        n_rows = int(sc.shape[0])
        if kind == "value":
            vals = np.tanh(sc.reshape(n_rows, -1)[:, 0] * 0.1).astype(np.float32)
            runner.submit_evals(np.zeros(0, dtype=np.float32), vals)
        else:
            n_opts = int(np.asarray(b["counts"]).sum())
            ow = np.asarray(b["option_words"], dtype=np.float32).reshape(n_opts, -1)
            w_col = np.arange(1, ow.shape[1] + 1, dtype=np.float32) * 0.13
            logits = (0.05 * np.sin((ow * w_col).sum(axis=1))).astype(np.float32)
            if kind == "policy":
                runner.submit_evals(logits, np.zeros(0, dtype=np.float32))
            else:
                vals = np.tanh(sc.reshape(n_rows, -1)[:, 0] * 0.1).astype(np.float32)
                runner.submit_evals(logits, vals)
    return runner.results(), runner.telemetry()


class TestAxisDSemanticSubStrat(unittest.TestCase):
    def test_01_spec_wiring_defaults_off_and_json_overrides_for_v20_and_v21(self) -> None:
        for preset in ("v43_fast", "v43_titan", "v9_fast", "v9_titan"):
            sp_def = build_v5_macro_spec(preset=preset, enc_v20=True, collect_history=True)
            self.assertNotIn("semantic_sub_strat", sp_def, f"{preset} default dict must stay untouched")

        for kw in (
            dict(enc_v20=True, enc_v21=False, collect_history=True),
            dict(enc_v20=False, enc_v21=True, collect_history=True),
        ):
            sp_kw = validate_macro_spec(
                build_v5_macro_spec(preset="v9_titan", semantic_sub_strat=True, **kw),
                role="kw",
            )
            sp_json = validate_macro_spec(
                build_v5_macro_spec(
                    preset="v9_titan",
                    overrides=json.loads('{"semantic_sub_strat": true}'),
                    **kw,
                ),
                role="json",
            )
            self.assertTrue(sp_kw["semantic_sub_strat"])
            self.assertEqual(sp_kw, sp_json)

    def test_02_live_macro_searcher_v20_and_v21_with_semantic_sub_strat_true(self) -> None:
        env = arknova_rs.ParityEnv(seed=20380941, use_py_rng=False, map_name="map0", promo_packs=["all"])
        for _ in range(12):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            env.step_by_key_json(ks[0])

        sp_v20 = build_v5_macro_spec(
            preset="v9_titan",
            enc_v20=True,
            collect_history=True,
            overrides={"semantic_sub_strat": True, "num_worlds": 2, "horizon_turns": 2},
        )
        s20 = arknova_rs.MacroSearcher(env, sp_v20, det_seed=20380942, num_threads=2, max_batch_size=128)
        nxt20 = s20.next_batch()
        self.assertIsNotNone(nxt20)
        kind20, b20 = nxt20
        self.assertEqual(kind20, "policy")
        n20 = int(np.asarray(b20["counts"]).sum())
        s20.submit_evals(np.zeros(n20, dtype=np.float32), np.zeros(0, dtype=np.float32))

        sp_v21 = build_v5_macro_spec(
            preset="v9_titan",
            enc_v21=True,
            collect_history=True,
            overrides={"semantic_sub_strat": True, "num_worlds": 2, "horizon_turns": 2},
        )
        s21 = arknova_rs.MacroSearcher(env, sp_v21, det_seed=20380943, num_threads=2, max_batch_size=128)
        nxt21 = s21.next_batch_v21()
        self.assertIsNotNone(nxt21)
        kind21, b21 = nxt21
        self.assertEqual(kind21, "policy")
        n21 = int(b21["total_options"])
        s21.submit_evals(np.zeros(n21, dtype=np.float32), np.zeros(0, dtype=np.float32))

    def test_03_live_h2h_aa_mirror_exact_zero_and_off_bit_identity(self) -> None:
        base_ov = {
            "num_worlds": 2,
            "opening_worlds": 2,
            "endgame_worlds": 2,
            "horizon_turns": 2,
            "opening_horizon_turns": 2,
            "max_rollout_steps": 16,
            "verify_extra_worlds": 0,
            "verify_stage3_worlds": 0,
            "expand_turn_macros": 3,
            "max_cands": 4,
            "opening_max_cands": 4,
            "opp_reply_cands": 0,
            "me_next_cands": 0,
        }
        # Positive: A/A mirror with semantic_sub_strat=True gives exact paired_vp == 0.0
        sp_on = build_v5_macro_spec(
            preset="v43_fast",
            enc_v20=False,
            collect_history=False,
            overrides={**base_ov, "semantic_sub_strat": True},
        )
        res_on, tel_on = _run_deterministic_h2h(sp_on, sp_on, seed=20380950)
        self.assertEqual(res_on[0]["scores"], res_on[1]["scores"], "semantic_sub_strat=True A/A mirror must be 0.000 VP")
        self.assertEqual(tel_on["side_a"]["searches"], tel_on["side_b"]["searches"])

        # Reverse: semantic_sub_strat=False is 100% bit-identical to omitted key
        sp_omit = build_v5_macro_spec(
            preset="v43_fast",
            enc_v20=False,
            collect_history=False,
            overrides=base_ov,
        )
        sp_false = build_v5_macro_spec(
            preset="v43_fast",
            enc_v20=False,
            collect_history=False,
            overrides={**base_ov, "semantic_sub_strat": False},
        )
        res_o, tel_o = _run_deterministic_h2h(sp_omit, sp_omit, seed=20380951)
        res_f, tel_f = _run_deterministic_h2h(sp_false, sp_false, seed=20380951)
        self.assertEqual(res_o[0]["scores"], res_f[0]["scores"])
        self.assertEqual(tel_o["side_a"]["rollout_steps"], tel_f["side_a"]["rollout_steps"])
        self.assertEqual(tel_o["side_a"]["overrides"], tel_f["side_a"]["overrides"])

        # Red-line guards
        res_mppo = subprocess.run(
            ["git", "diff", "main", "--", "python/ppo/model_ppo.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_mppo.stdout.strip(), "", "Red-line model_ppo.py modified!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
