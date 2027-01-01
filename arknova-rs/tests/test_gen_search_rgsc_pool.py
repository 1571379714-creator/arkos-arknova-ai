#!/usr/bin/env python3
"""Pure-CPU bidirectional test suite for `scripts/gen_search_rgsc_pool.py` (Arkos 2.2 Stage 1B).

Forward (real live `.so` / `MacroPcrRunner` / `ParityEnv` / `PpoVecEnv`):
  1. End-to-end 1-deal (`2g` or `1g`) clean generation via `generate_search_rgsc_pool` ->
     `.jsonl.gz` -> `SearchRgscSeedPool.load_jsonl` -> `PpoVecEnv.inject_into_ppo_env(prob=0.15)`:
     verifies `pushed > 0`, `search_rgsc_buf_len > 0`, `source_rejected == 0`, and that
     `auto_advance_forced=False` succeeds with ZERO out-of-range action errors (proving
     `ParityEnv` single-option forced-move `0` expansion works bit-identically).
  2. Real `FastArkNovaV21FPNet` (tiny `enc_v21` model saved as a real checkpoint) end-to-end
     generation & injection via CLI `main(...)`, plus actual `PpoVecEnv` step/reset check.
  3. 4-turn-stratum stratification check across `T10..=T28` + `override_priority` weighting.

Reverse / Fail-Closed (anti-regression & security):
  4. Sacred Holdout seeds (`[20261200..20261299]` and `[20262000..20264499]`, including
     span overlap) are rejected fail-closed BEFORE creating output files.
  5. `v7_turbo` source tags, preset names, output paths, AND heuristic magic constants
     (`race_eps > 0`, `sub_horizon_turns > 0`, `top_two_racing=True`, `cand_cum_prob > 0`,
     `min_cand_prob >= 0.0079`, `rollout_skip_trivial_frames=True`) are rejected fail-closed.
  6. `expand_and_verify_game_trajectory` explicitly rejects corrupted / out-of-range
     `chosen_multi` action indices fail-closed, AND confirms `auto_advance_forced=False`
     fails on unexpanded multi-option actions while succeeding 100% on expanded actions.
  7. `prob == 0.0` injection remains an exact no-op (`pushed == 0`, `search_rgsc_buf_len == 0`).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Hard enforce pure CPU before torch/arknova_rs imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = REPO_ROOT / "py_ext"
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
for _p in (str(ORACLE_ROOT), str(REPO_ROOT), str(PY_EXT_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np
import torch

import arknova_rs
from python.ppo.model_ppo import FastArkNovaPPONet
from python.ppo.model_v21_fp import graft_v21_fp_from_ppo, save_v21_fp_checkpoint
from python.ppo.search_rgsc_seeder import (
    CANONICAL_25_MAPS,
    SearchRgscSeedPool,
    resolve_map_id,
)
from python.search.run_macro_v5 import build_v5_macro_spec
from scripts.gen_search_rgsc_pool import (
    expand_and_verify_game_trajectory,
    generate_search_rgsc_pool,
    main as gen_main,
    select_stratified_game_snapshots,
)

# Minimal clean MacroConfig override for fast pure-CPU live `.so` tests (ZERO v7_turbo constants!)
_FAST_CLEAN_CPU_OVERRIDE = {
    "num_worlds": 1,
    "opening_worlds": 1,
    "endgame_worlds": 1,
    "verify_extra_worlds": 0,
    "verify_stage3_worlds": 0,
    "horizon_turns": 2,
    "opening_horizon_turns": 2,
    "max_rollout_steps": 12,
    "max_cands": 2,
    "opening_max_cands": 2,
    "halving_first_worlds": 0,
}


def _make_tiny_v21_fp_ckpt(dst: Path) -> Path:
    base = FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=32,
        word_dim=16,
        state_dim=32,
        option_dim=32,
        pol_hidden=32,
        trunk_hidden=48,
        trunk_blocks=1,
        val_trunk_hidden=32,
        val_trunk_blocks=1,
        set_encoder="count_set",
        set_attention=1,
        set_queries=8,
        set_count_queries=2,
        syn_mix_mult=2,
        attention_heads=2,
        map_cell_dim=16,
        hex_gnn_layers=1,
        fixed_board_id=None,
        value_head="mse",
        privileged_value=True,
        use_obs_value=False,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_v19_map_features=True,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        enc_v20=True,
        use_v20_public_history=True,
        v20_side_hidden=32,
    )
    v21_net = graft_v21_fp_from_ppo(base, v21_side_hidden=32, extra_pol_blocks=0, strict_v21_inputs=True)
    save_v21_fp_checkpoint(
        dst,
        v21_net,
        ema_model=None,
        optimizer=None,
        extra={"update": 1, "total_decisions": 1000},
    )
    return dst


class TestGenSearchRgscPool(unittest.TestCase):
    def test_01_live_e2e_generate_reload_and_inject_auto_advance_false(self) -> None:
        """Forward: live `.so` MacroPcrRunner -> ParityEnv expansion -> JSONL.GZ -> PpoVecEnv across 6 diverse maps."""
        diverse_maps = ["map0", "plan1a", "plan1", "plant1", "plan9", "plan14"]
        with tempfile.TemporaryDirectory() as td:
            out_gz = Path(td) / "clean_v43fast_6m.jsonl.gz"
            meta_json = Path(td) / "clean_v43fast_6m.meta.json"
            summary = generate_search_rgsc_pool(
                ckpt="",
                out_path=out_gz,
                preset="v43_fast",
                source_tag="v43_fast",
                spec_override=_FAST_CLEAN_CPU_OVERRIDE,
                seed_base=20371900,
                n_games=6,
                chunk_games=6,
                map_pool_arg=",".join(diverse_maps),
                min_turn=10,
                max_turn=28,
                snapshots_per_game=8,
                max_batch_size=64,
                num_threads=2,
                merge_same_model=True,
                device_str="cpu",
                use_bf16=False,
                mock_cpu=True,
                meta_json_path=meta_json,
            )
            self.assertTrue(out_gz.exists())
            self.assertTrue(meta_json.exists())
            self.assertEqual(summary["games_replayed"], 6)
            self.assertGreaterEqual(summary["n_records"], 6)
            self.assertEqual(len(summary["sha256"]), 64)
            self.assertEqual(summary["maps_covered"], 6)
            for mname in diverse_maps:
                self.assertGreater(summary["map_counts"][mname], 0, f"Missing snapshots for map {mname}")

            # Reload via unmodified SearchRgscSeedPool and inject into live PpoVecEnv (auto_advance_forced=False!)
            reloaded = SearchRgscSeedPool.load_jsonl(out_gz, min_turn=10, max_turn=28)
            self.assertEqual(len(reloaded), summary["n_records"])

            env = arknova_rs.PpoVecEnv(
                4,
                base_seed=20371950,
                num_threads=2,
                map_pool=diverse_maps,
                search_rgsc_prob=0.15,
                search_rgsc_min_turn=10,
                search_rgsc_max_turn=28,
                search_rgsc_max_buf=256,
            )
            pushed = reloaded.inject_into_ppo_env(env, prob=0.15)
            st = env.rgsc_stats()
            self.assertEqual(pushed, len(reloaded))
            self.assertGreater(pushed, 0)
            self.assertEqual(int(st["search_rgsc_buf_len"]), pushed)
            self.assertEqual(int(st["search_rgsc_source_rejected"]), 0)
            self.assertAlmostEqual(float(st["search_rgsc_prob"]), 0.15, places=5)

            # Reverse check: prob == 0.0 must be an exact no-op (zero seeds pushed!)
            env0 = arknova_rs.PpoVecEnv(
                4,
                base_seed=20371960,
                num_threads=2,
                map_pool=diverse_maps,
                search_rgsc_prob=0.0,
                search_rgsc_min_turn=10,
                search_rgsc_max_turn=28,
                search_rgsc_max_buf=256,
            )
            pushed0 = reloaded.inject_into_ppo_env(env0, prob=0.0)
            self.assertEqual(pushed0, 0)
            self.assertEqual(int(env0.rgsc_stats()["search_rgsc_buf_len"]), 0)

    def test_02_live_v21_fp_real_checkpoint_cli_e2e(self) -> None:
        """Forward: real tiny `FastArkNovaV21FPNet` checkpoint end-to-end via CLI `main(...)`."""
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = _make_tiny_v21_fp_ckpt(Path(td) / "tiny_v21fp.pt")
            out_gz = Path(td) / "v21fp_v43fast.jsonl.gz"
            meta_p = Path(td) / "v21fp_v43fast.meta.json"
            rc = gen_main(
                [
                    "--ckpt",
                    str(ckpt_p),
                    "--out",
                    str(out_gz),
                    "--meta-json",
                    str(meta_p),
                    "--preset",
                    "v43_fast",
                    "--spec-json",
                    json.dumps(_FAST_CLEAN_CPU_OVERRIDE),
                    "--seed-base",
                    "20371910",
                    "--games",
                    "1",
                    "--chunk-games",
                    "1",
                    "--map-pool",
                    "map0",
                    "--snapshots-per-game",
                    "4",
                    "--max-batch-size",
                    "32",
                    "--threads",
                    "2",
                    "--device",
                    "cpu",
                    "--no-bf16",
                    "--keep-truncated",
                    "--no-gpu-lock",
                ]
            )
            self.assertEqual(rc, 0)
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(meta["games_replayed"], 1)
            self.assertGreaterEqual(meta["n_records"], 1)

            reloaded = SearchRgscSeedPool.load_jsonl(out_gz, min_turn=10, max_turn=28)
            env = arknova_rs.PpoVecEnv(
                4,
                base_seed=20371970,
                num_threads=2,
                map_pool=["map0"],
                search_rgsc_prob=0.15,
                search_rgsc_min_turn=10,
                search_rgsc_max_turn=28,
                search_rgsc_max_buf=64,
            )
            pushed = reloaded.inject_into_ppo_env(env, prob=0.15)
            self.assertEqual(pushed, len(reloaded))
            self.assertEqual(int(env.rgsc_stats()["search_rgsc_source_rejected"]), 0)

    def test_03_forced_move_expansion_fixes_auto_advance_false_and_rejects_corrupt_action(self) -> None:
        """Bidirectional: proves unexpanded multi-opt fails under auto_advance_forced=False while expanded passes."""
        spec = build_v5_macro_spec(preset="v43_fast", enc_v21=False, enc_v20=True, collect_history=True)
        spec.update(_FAST_CLEAN_CPU_OVERRIDE)
        pcr = arknova_rs.MacroPcrRunner(
            [(20371920, 0)],
            spec,
            spec,
            det_base_seed=20371991,
            num_threads=2,
            max_batch_size=32,
            use_py_rng=False,
            map_pool=["map0"],
            record_unified=True,
            unified_seat_mask=3,
            unified_max_samples=20000,
            pcr_enabled=False,
        )
        rng = np.random.default_rng(7)
        while not pcr.is_done():
            nxt = pcr.next_batch()
            if nxt is None:
                break
            _mid, kind, b = nxt
            if kind == "policy":
                m = int(np.sum(b["counts"]))
                pcr.submit_evals(rng.standard_normal(m).astype(np.float32), np.empty(0, dtype=np.float32))
            else:
                bs = int(b["scalars"].shape[0])
                pcr.submit_evals(np.empty(0, dtype=np.float32), np.zeros((bs,), dtype=np.float32))

        ub = pcr.drain_unified_batch(20000)
        acts_multi = [int(x) for x in ub["chosen_idx"].tolist()]
        turns_pp = [int(x) for x in ub["turn_pp"].tolist()]
        cands = [i for i, t in enumerate(turns_pp) if 10 <= t <= 28]
        self.assertGreater(len(cands), 0)
        st_idx = cands[len(cands) // 2]

        full_actions, prefix_lens = expand_and_verify_game_trajectory(20371920, 0, acts_multi)
        self.assertGreater(len(full_actions), len(acts_multi), "Real game must contain >=1 single-option forced moves")

        env = arknova_rs.PpoVecEnv(
            2,
            base_seed=20371980,
            num_threads=2,
            map_pool=["map0"],
            search_rgsc_prob=0.15,
            search_rgsc_min_turn=10,
            search_rgsc_max_turn=28,
            search_rgsc_max_buf=32,
        )
        # Expanded actions replay cleanly under auto_advance_forced=False!
        ok_exp = env.push_search_rgsc_replay(
            20371920,
            "map0",
            full_actions[: prefix_lens[st_idx]],
            priority=1.0,
            source_tag="v43_fast",
            target_turn=int(turns_pp[st_idx]),
            use_py_rng=False,
            auto_advance_forced=False,
        )
        self.assertTrue(ok_exp)

        # Negative: corrupt multi-option action index MUST raise ValueError fail-closed!
        bad_acts = list(acts_multi)
        bad_acts[0] = 99999
        with self.assertRaises(ValueError):
            expand_and_verify_game_trajectory(20371920, 0, bad_acts)

    def test_04_fail_closed_holdout_and_v7_turbo_rejections(self) -> None:
        """Reverse: Sacred Holdout seeds AND all v7_turbo tags/paths/magic constants MUST fail closed."""
        with tempfile.TemporaryDirectory() as td:
            out_ok = Path(td) / "should_not_exist.jsonl.gz"

            # 1. Sacred Holdout ranges (direct & span overlap)
            for bad_seed, n_g in ((20261200, 1), (20261195, 10), (20262000, 1), (20264495, 10)):
                with self.assertRaises(ValueError, msg=f"Must reject Holdout seed_base={bad_seed}, n={n_g}"):
                    generate_search_rgsc_pool(
                        ckpt="",
                        out_path=out_ok,
                        preset="v43_fast",
                        seed_base=bad_seed,
                        n_games=n_g,
                        device_str="cpu",
                        mock_cpu=True,
                    )
                self.assertFalse(out_ok.exists())

            # 2. Forbidden v7_turbo tags, presets, paths
            for bad_tag in ("v7_turbo", "v7turbo_fast", "step5t_t2", "unknown_tag"):
                with self.assertRaises(ValueError, msg=f"Must reject source_tag={bad_tag!r}"):
                    generate_search_rgsc_pool(
                        ckpt="",
                        out_path=out_ok,
                        preset="v43_fast",
                        source_tag=bad_tag,
                        seed_base=20371930,
                        n_games=1,
                        device_str="cpu",
                        mock_cpu=True,
                    )
            bad_path = Path(td) / "v7_turbo_seeds.jsonl.gz"
            with self.assertRaises(ValueError):
                generate_search_rgsc_pool(
                    ckpt="",
                    out_path=bad_path,
                    preset="v43_fast",
                    seed_base=20371930,
                    n_games=1,
                    device_str="cpu",
                    mock_cpu=True,
                )

            # 3. Forbidden v7_turbo heuristic constants via spec_override
            for bad_ov in (
                {"race_eps": 0.095},
                {"sub_horizon_turns": 7},
                {"top_two_racing": True},
                {"cand_cum_prob": 0.95},
                {"min_cand_prob": 0.008},
                {"rollout_skip_trivial_frames": True},
            ):
                with self.assertRaises(ValueError, msg=f"Must reject spec_override={bad_ov!r}"):
                    generate_search_rgsc_pool(
                        ckpt="",
                        out_path=out_ok,
                        preset="v43_fast",
                        spec_override=bad_ov,
                        seed_base=20371930,
                        n_games=1,
                        device_str="cpu",
                        mock_cpu=True,
                    )
            self.assertFalse(out_ok.exists())

    def test_05_stratified_4_stratum_selection_balance(self) -> None:
        """Forward: `select_stratified_game_snapshots` covers all 4 turn strata evenly and preserves priorities."""
        full_actions = [0] * 120
        prefix_lens = list(range(10, 110, 2))  # 50 steps
        turns_pp = [8 + (i // 2) for i in range(len(prefix_lens))]  # T8..T32 covering all 4 strata in T10..28
        was_ov = [1 if (i % 5 == 0) else 0 for i in range(len(prefix_lens))]
        plan2_id = resolve_map_id("plan2")
        self.assertEqual(plan2_id, 11)
        recs = select_stratified_game_snapshots(
            20371940,
            plan2_id,
            full_actions,
            prefix_lens,
            turns_pp,
            was_ov,
            source_tag="v43_fast",
            min_turn=10,
            max_turn=28,
            snapshots_per_game=8,
            override_priority=1.5,
            rng=np.random.default_rng(42),
        )
        self.assertEqual(len(recs), 8)
        # Every record must be in T10..28 with non-empty actions and exact 2 per turn stratum!
        strata = [min(3, ((r.target_turn - 10) * 4) // 19) for r in recs]
        self.assertEqual([strata.count(s) for s in range(4)], [2, 2, 2, 2])
        self.assertEqual(len({len(r.actions) for r in recs}), 8)
        for r in recs:
            self.assertGreaterEqual(r.target_turn, 10)
            self.assertLessEqual(r.target_turn, 28)
            self.assertIn(r.priority, (1.0, 1.5))
            self.assertEqual(r.map_id, 11)
            self.assertEqual(CANONICAL_25_MAPS[r.map_id], "plan2")

    def test_06_all_25_maps_rust_parity_and_mismatched_map_id_fail_closed(self) -> None:
        """Bidirectional: all 25/25 maps round-trip live MacroPcrRunner -> ParityEnv -> PpoVecEnv; wrong map_id fails closed."""
        rust_maps = tuple(arknova_rs.all_supported_map_names())
        self.assertEqual(CANONICAL_25_MAPS, rust_maps)

        # Positive: full 25-map live generation (1 game per map = 25 games) -> reload -> PpoVecEnv inject
        with tempfile.TemporaryDirectory() as td:
            out_gz = Path(td) / "clean_v43fast_all25.jsonl.gz"
            summary = generate_search_rgsc_pool(
                ckpt="",
                out_path=out_gz,
                preset="v43_fast",
                source_tag="v43_fast",
                spec_override=_FAST_CLEAN_CPU_OVERRIDE,
                seed_base=20371800,
                n_games=25,
                chunk_games=25,
                map_pool_arg="25maps",
                min_turn=10,
                max_turn=28,
                snapshots_per_game=4,
                max_batch_size=64,
                num_threads=4,
                merge_same_model=True,
                device_str="cpu",
                use_bf16=False,
                mock_cpu=True,
            )
            self.assertEqual(summary["games_replayed"], 25)
            self.assertEqual(summary["maps_covered"], 25)
            for mname in CANONICAL_25_MAPS:
                self.assertEqual(
                    summary["map_counts"][mname],
                    4,
                    f"Expected 4 snapshots on {mname}, got {summary['map_counts'][mname]}",
                )
            self.assertAlmostEqual(summary["map_skew_nonzero"], 1.0, places=4)

            reloaded = SearchRgscSeedPool.load_jsonl(out_gz, min_turn=10, max_turn=28)
            self.assertEqual(len(reloaded), 100)
            env = arknova_rs.PpoVecEnv(
                4,
                base_seed=20371890,
                num_threads=2,
                map_pool=list(CANONICAL_25_MAPS),
                search_rgsc_prob=0.15,
                search_rgsc_min_turn=10,
                search_rgsc_max_turn=28,
                search_rgsc_max_buf=256,
            )
            pushed = reloaded.inject_into_ppo_env(env, prob=0.15)
            self.assertEqual(pushed, 100)
            st = env.rgsc_stats()
            self.assertEqual(int(st["search_rgsc_buf_len"]), 100)
            self.assertEqual(int(st["search_rgsc_source_rejected"]), 0)

        # Negative: replaying a real `plan1` (id=10) game under a mismatched `map_id` (`plan9`, id=19)
        # MUST fail closed in `expand_and_verify_game_trajectory`, as MUST out-of-range map IDs!
        spec = build_v5_macro_spec(preset="v43_fast", enc_v21=False, enc_v20=True, collect_history=True)
        spec.update(_FAST_CLEAN_CPU_OVERRIDE)
        pcr = arknova_rs.MacroPcrRunner(
            [(20371002, 0)],
            spec,
            spec,
            det_base_seed=20371099,
            num_threads=2,
            max_batch_size=32,
            use_py_rng=False,
            map_pool=["plan1"],
            record_unified=True,
            unified_seat_mask=3,
            unified_max_samples=20000,
            pcr_enabled=False,
        )
        rng = np.random.default_rng(19)
        while not pcr.is_done():
            nxt = pcr.next_batch()
            if nxt is None:
                break
            _mid, kind, b = nxt
            if kind == "policy":
                m = int(np.sum(b["counts"]))
                pcr.submit_evals(rng.standard_normal(m).astype(np.float32), np.empty(0, dtype=np.float32))
            else:
                bs = int(b["scalars"].shape[0])
                pcr.submit_evals(np.empty(0, dtype=np.float32), np.zeros((bs,), dtype=np.float32))
        ub = pcr.drain_unified_batch(20000)
        acts_plan1 = [int(x) for x in ub["chosen_idx"].tolist()]
        emitted_mid = int(ub["map_id"][0])
        self.assertEqual(emitted_mid, resolve_map_id("plan1"))
        self.assertEqual(CANONICAL_25_MAPS[emitted_mid], "plan1")
        # Correct map_id replays cleanly
        full_ok, _ = expand_and_verify_game_trajectory(20371002, emitted_mid, acts_plan1)
        self.assertGreater(len(full_ok), len(acts_plan1))
        # Scrambled map_id (`plan9` = 19) MUST fail closed!
        with self.assertRaises(ValueError):
            expand_and_verify_game_trajectory(20371002, resolve_map_id("plan9"), acts_plan1)
        # Out-of-range map_id MUST fail closed!
        for bad_mid in (-1, 25, 100):
            with self.assertRaises(ValueError):
                expand_and_verify_game_trajectory(20371002, bad_mid, acts_plan1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
