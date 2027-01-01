#!/usr/bin/env python3
"""Bidirectional pure-CPU test suite for Arkos 2.2 V2.1 Step 0B Part B:
  1. Search-RGSC Clean Seed Pipeline (`search_rgsc_seeder.py`, `fit_vobs.py`, `fit_multihead_3b.py`)
     - Forward: clean `pcr_a0` / `v43_fast` / `v8_macro_fast` accepted; `v7_turbo` tag/path/heuristic
       magic constants rejected fail-closed; 25-map uniform stratification (`<= 1.05x` skew under
       10x `PlanA` skew); `T10..=T28` filtering; JSONL/JSONL.GZ round-trip; Sacred Holdout rejected;
       `prob > 0.35` rejected; live `PpoVecEnv` injection check when `.so` exposes `push_search_rgsc_seeds`.
     - Reverse: `search_rgsc_prob == 0.0` exact no-op (zero seeds pushed, zero side effects);
       `RT-62` pure-MC `V_obs` & `fit_multihead_3b.py` guard explicitly raises `ValueError` if ANY
       RGSC or Search-RGSC fragment enters `V_obs` training!
  2. Native `Arkos22ESNet` (`enc_v21`) Training & 0-Sim Eval Pipeline (`buffers.py`, `train_ppo.py`,
     `distill_21.py`, `eval_ladder.py`):
     - `slice_v21_slab_to_legacy_batch` exact `v18` & `v20` prefix parity against real Rust
       `arknova_rs.encode_v21_batch_slabs` + zero `priv_*` leak when `include_priv=False`.
     - `V21GpuRolloutBuffer` stage + GAE + minibatch gather + `is_rgsc_restart_cpu` tracking.
     - `Arkos22ESNet` Critic-Only Warmup (`0.00e+00` exact frozen drift on encoder/policy/`v_search_*`/`obs_*`,
       non-zero update on `v_rl_*`, `val_enc_grad_scale` restored cleanly to `0.08`) + 0-Anchor PPO step.
     - `distill_update_arkos22` Multi-Teacher (`v20` + `v18` frozen teachers) balanced FKL+RKL (`alpha_rkl=0.35`)
       update over real Rust-encoded `enc_v21` slabs.
     - `eval_ladder.py` real pure-CPU `V8H2HRunner` 1-deal (`2g`) 0-Sim H2H of tiny `Arkos22ESNet` vs
       tiny `FastArkNovaPPONet` (`fail=0, trunc=0, backend="rust_v8_h2h_v21"`), plus reverse legacy
       `HeadToHeadRunner` parity (`backend="rust_h2h"`).
  3. Cloud G4 Gate P1 Script (`scripts/run_a22_p1_gate_g4.sh`):
     - `DRY_RUN=1` emits zero `v7_turbo`, zero `--fused-adam`, zero Sacred Holdout seeds, and EVERY
       emitted `--flag` is a real argument registered via `argparse` in `distill_21.py`, `train_ppo.py`,
       `eval_ladder.py`, and `run_v8_search.py`!
"""
from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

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
from arknova.rl import encode
from python.ppo.buffers import (
    V21GpuRolloutBuffer,
    slice_v21_slab_to_legacy_batch,
)
from python.ppo.distill_21 import (
    MultiTeacherV21Router,
    compute_balanced_kl_div,
    distill_update_arkos22,
)
from python.ppo.eval_ladder import _forward_policy_value, eval_rust_h2h, load_any_model
import python.ppo.fit_multihead_3b as fit_multihead_3b_mod
from python.ppo.fit_vobs import compute_balanced_mc_weights
from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet
from python.ppo.model_ppo import FastArkNovaPPONet, ModelEMA, save_ppo_checkpoint
from python.ppo.search_rgsc_seeder import (
    ALLOWED_CLEAN_SEARCH_SOURCES,
    CANONICAL_25_MAPS,
    SEARCH_RGSC_MAX_PROB,
    SearchRgscSeedPool,
    SearchTrajectoryRecord,
    assert_no_rgsc_fragments_for_vobs,
    assert_valid_combined_rgsc_probs,
    assert_valid_search_rgsc_prob,
    resolve_map_id,
    validate_clean_search_source_meta,
)
from python.ppo.three_gen_opponents import ThreeGenOpponentPool
from python.ppo.train_ppo import (
    ARKOS22_ARCH_PRESETS,
    PipelinedPpoCollector,
    PipelinedV21PpoCollector,
    _default_search_rgsc_watermark,
    _FallbackThreeGenOppAdapter,
    build_arkos22_ppo_optimizer,
    load_arkos22_train_ckpt,
    ppo_update_v21,
    save_arkos22_train_ckpt,
    set_arkos22_critic_warmup_mode,
    snapshot_arkos22_frozen_params,
    verify_arkos22_zero_frozen_drift,
)


def _make_tiny_arkos22() -> Arkos22ESNet:
    cfg = Arkos22Config(
        card_dim=32,
        word_dim=16,
        set_queries=8,
        set_count_queries=2,
        syn_mix_mult=2,
        map_cell_dim=16,
        map_msg_dim=8,
        hex_layers=1,
        opp_cell_dim=8,
        ce_dim=32,
        ce_heads=2,
        ce_layers=1,
        ce_syn_tokens=4,
        pol_hidden=64,
        pol_inner=48,
        pol_blocks=1,
        state_dim=32,
        option_dim=32,
        opt_head_dim=32,
        opt_rel_dim=16,
        priv_dim=16,
        priv_heads=1,
        val_hidden=48,
        val_inner=32,
        val_shared_blocks=1,
        val_state_dim=32,
        val_enc_grad_scale=0.08,
        obs_hidden=48,
        obs_inner=32,
        obs_blocks=1,
        strict_v21_inputs=True,
    )
    return Arkos22ESNet(cfg)


def _make_tiny_ppo(*, enc_v20: bool = False, collect_history: bool = False) -> FastArkNovaPPONet:
    return FastArkNovaPPONet(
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
        value_head="hl_gauss",
        privileged_value=True,
        use_obs_value=False,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_v19_map_features=True,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        enc_v20=enc_v20,
        use_v20_public_history=collect_history,
        v20_side_hidden=32,
    )


def _encode_real_v21_states(n_states: int = 8, seed_base: int = 20365400) -> dict[str, Any]:
    """Generate genuine Rust-encoded `enc_v21` 3-slab batch from live `ParityEnv` games."""
    envs = []
    rng = np.random.default_rng(seed_base)
    maps = list(arknova_rs.all_supported_map_names())
    for i in range(n_states):
        env = arknova_rs.ParityEnv(seed=seed_base + i, use_py_rng=False, map_name=maps[i % len(maps)])
        for _ in range(8 + (i % 6)):
            if env.is_over():
                break
            keys = env.legal_keys_json()
            if not keys:
                break
            env.step_by_key_json(keys[int(rng.integers(0, len(keys)))])
        if env.is_over():
            env = arknova_rs.ParityEnv(seed=seed_base + 100 + i, use_py_rng=False, map_name="map0")
        envs.append(env)
    return arknova_rs.encode_v21_batch_slabs(envs, privileged=True)


def _extract_argparse_flags(py_path: Path) -> set[str]:
    """Static AST parser extracting every registered `--flag` in `add_argument(...)` calls."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                        flags.add(arg.value)
                        # argparse.BooleanOptionalAction registers both `--foo` and `--no-foo`
                        for kw in node.keywords:
                            if kw.arg == "action" and isinstance(kw.value, ast.Attribute) and kw.value.attr == "BooleanOptionalAction":
                                flags.add("--no-" + arg.value[2:])
            elif name == "_add_bool_pair" and node.args:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    flags.add(f"--{a0.value}")
                    flags.add(f"--no-{a0.value}")
                elif len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    flags.add(f"--{node.args[1].value}")
                    flags.add(f"--no-{node.args[1].value}")
    return flags


class TestSearchRgscAndVobsGuard(unittest.TestCase):
    def test_v7_turbo_fail_closed_tags_paths_and_constants(self) -> None:
        # 1. Approved clean tags pass
        for ok_tag in sorted(ALLOWED_CLEAN_SEARCH_SOURCES):
            validate_clean_search_source_meta(ok_tag, {"preset": ok_tag})

        # 2. Disallowed/unknown/v7_turbo tags & paths fail closed
        for bad_tag in ("", "v7_turbo", "V7_TURBO_fast", "v7turbo_20k", "step5t_t2_funnel", "unknown_search"):
            with self.assertRaises(ValueError, msg=f"Must reject tag={bad_tag!r}"):
                validate_clean_search_source_meta(bad_tag)
        with self.assertRaises(ValueError):
            validate_clean_search_source_meta("v8_macro_fast", source_path="/tmp/v7_turbo_shards/s0.npz")
        for bad_meta in (
            {"race_eps": 0.095},
            {"sub_horizon_turns": 7},
            {"top_two_racing": True},
            {"min_cand_prob": 0.008},
            {"cand_cum_prob": 0.95},
            {"nested": {"preset_a": "v7_turbo_hq"}},
        ):
            with self.assertRaises(ValueError, msg=f"Must reject meta={bad_meta!r}"):
                validate_clean_search_source_meta("v8_macro_fast", bad_meta)

    def test_25map_uniform_stratification_skew_le_105x_and_jsonl_roundtrip(self) -> None:
        pool = SearchRgscSeedPool(min_turn=10, max_turn=28, max_per_cell=128)
        # Inject extreme 10x PlanA skew + out-of-turn noise (T5, T35)
        for mi in range(25):
            reps = 40 if mi == 1 else 4  # PlanA = 10x skew!
            for r in range(reps):
                rec = SearchTrajectoryRecord(
                    deal_seed=20365500 + mi * 100 + r,
                    map_id=mi,
                    actions=[0, 1, 0, 2],
                    target_turn=10 + ((mi + r) % 19),
                    priority=10.0 if mi == 1 else 1.0,
                    source_tag="v8_macro_fast",
                )
                self.assertTrue(pool.add_record(rec))
        # Out-of-turn records are cleanly filtered out (not ingested)
        self.assertFalse(
            pool.add_record(
                SearchTrajectoryRecord(
                    deal_seed=20365999, map_id=0, actions=[0], target_turn=5, source_tag="pcr_a0"
                )
            )
        )
        self.assertFalse(
            pool.add_record(
                SearchTrajectoryRecord(
                    deal_seed=20365998, map_id=0, actions=[0], target_turn=34, source_tag="pcr_a0"
                )
            )
        )
        # Sacred Holdout seed is hard-blocked fail-closed!
        with self.assertRaises(ValueError):
            pool.add_record(
                SearchTrajectoryRecord(
                    deal_seed=20261250, map_id=0, actions=[0], target_turn=15, source_tag="pcr_a0"
                )
            )
        with self.assertRaises(ValueError):
            pool.add_record(
                SearchTrajectoryRecord(
                    deal_seed=20262500, map_id=0, actions=[0], target_turn=15, source_tag="pcr_a0"
                )
            )

        # Sample 1,000 stratified seeds -> exact 25-map balance skew <= 1.05x!
        sampled = pool.sample_balanced_batch(1000)
        counts = np.bincount([r.map_id for r in sampled], minlength=25)
        self.assertGreater(int(counts.min()), 0)
        skew = float(counts.max()) / float(counts.min())
        self.assertLessEqual(skew, 1.05, f"25-map skew={skew:.4f} > 1.05x (counts={counts.tolist()})")

        # JSONL & JSONL.GZ round-trip preserves exact records & enforces v7_turbo check on load
        with tempfile.TemporaryDirectory() as td:
            p_gz = Path(td) / "clean_seeds.jsonl.gz"
            pool.save_jsonl(p_gz, source_tag="v8_macro_fast")
            reloaded = SearchRgscSeedPool.load_jsonl(p_gz, min_turn=10, max_turn=28)
            self.assertEqual(len(reloaded), len(pool))

            bad_p = Path(td) / "bad_v7_turbo.jsonl"
            bad_p.write_text(
                '{"deal_seed": 20365501, "map_id": 0, "actions": [0], "target_turn": 14, "source_tag": "v7_turbo"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                SearchRgscSeedPool.load_jsonl(bad_p)

    def test_prob_bounds_and_prob0_exact_noop(self) -> None:
        self.assertEqual(assert_valid_search_rgsc_prob(0.0), 0.0)
        self.assertAlmostEqual(assert_valid_search_rgsc_prob(SEARCH_RGSC_MAX_PROB), 0.35)
        for bad_p in (-0.01, 0.36, 0.50, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                assert_valid_search_rgsc_prob(bad_p)

        # Combined RGSC restart cap helper (`rgsc_restart_prob + search_rgsc_prob <= 0.35`)
        self.assertEqual(assert_valid_combined_rgsc_probs(0.25, 0.0), (0.25, 0.0))
        self.assertEqual(assert_valid_combined_rgsc_probs(0.05, 0.20), (0.05, 0.20))
        self.assertEqual(assert_valid_combined_rgsc_probs(0.15, 0.20), (0.15, 0.20))
        for bad_r, bad_s in ((0.25, 0.25), (0.20, 0.20), (0.36, 0.0), (-0.01, 0.10), (0.10, float("nan"))):
            with self.assertRaises(ValueError, msg=f"Must reject combined ({bad_r}, {bad_s})"):
                assert_valid_combined_rgsc_probs(bad_r, bad_s)

        # Direct train_ppo.py CLI invocation MUST fail-closed on combined rgsc + search_rgsc > 0.35!
        with tempfile.TemporaryDirectory() as td:
            over_dir = Path(td) / "should_not_exist"
            p_cli = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "python" / "ppo" / "train_ppo.py"),
                    "--run-dir",
                    str(over_dir),
                    "--arch",
                    "arkos22_es",
                    "--device",
                    "cpu",
                    "--seed",
                    "20366800",
                    "--dev-seed-base",
                    "20365600",
                    "--rgsc-restart-prob",
                    "0.25",
                    "--search-rgsc-prob",
                    "0.25",
                ],
                env=dict(os.environ),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_cli.returncode, 0, "train_ppo.py MUST fail-closed on rgsc=0.25 + search_rgsc=0.25!")
            self.assertIn("Combined RGSC restart probability", p_cli.stderr)
            self.assertFalse(over_dir.exists(), "Fail-closed guard must reject BEFORE creating run_dir!")

        pool = SearchRgscSeedPool(min_turn=10, max_turn=28)
        pool.add_record(
            SearchTrajectoryRecord(
                deal_seed=20365550, map_id=0, actions=[0, 1], target_turn=14, source_tag="pcr_a0"
            )
        )

        class _StubEnv:
            def __init__(self) -> None:
                self.probs: list[float] = []
                self.pushed: list[Any] = []

            def set_search_rgsc_prob(self, p: float) -> None:
                self.probs.append(float(p))

            def push_search_rgsc_seeds(self, seeds: list[dict[str, Any]]) -> int:
                self.pushed.extend(seeds)
                return len(seeds)

        # Reverse test: prob == 0.0 -> exact no-op (ZERO seeds pushed!)
        env0 = _StubEnv()
        n0 = pool.inject_into_ppo_env(env0, prob=0.0)
        self.assertEqual(n0, 0)
        self.assertEqual(env0.probs, [0.0])
        self.assertEqual(len(env0.pushed), 0)

        # Forward test: prob == 0.25 -> pushes clean seed payload
        env1 = _StubEnv()
        n1 = pool.inject_into_ppo_env(env1, prob=0.25)
        self.assertEqual(n1, 1)
        self.assertEqual(env1.probs, [0.25])
        self.assertEqual(env1.pushed[0]["source_tag"], "pcr_a0")

    def test_rt62_vobs_and_multihead_reject_rgsc_fragments(self) -> None:
        # Clean pure-MC passes!
        assert_no_rgsc_fragments_for_vobs(
            is_rgsc_restart_np=np.zeros(8, dtype=np.uint8),
            rgsc_stats={"restarts": 0, "search_rgsc_restarts": 0, "restart_prob": 0.0, "search_rgsc_prob": 0.0},
            caller="unit_clean",
        )
        ep_ids = np.array([1, 1, 1, 1], dtype=np.uint64)
        actors = np.array([0, 1, 0, 1], dtype=np.uint8)
        turns = np.array([0, 0, 10, 10], dtype=np.int16)
        td_v = torch.ones(4, dtype=torch.float32)
        mc_v = torch.ones(4, dtype=torch.float32)
        w, _, _ = compute_balanced_mc_weights(
            ep_ids,
            actors,
            turns,
            td_v,
            mc_v,
            is_rgsc_restart_np=np.zeros(4, dtype=np.uint8),
        )
        self.assertEqual(tuple(w.shape), (4,))

        # Contaminated per-frame RGSC flag MUST raise ValueError in fit_vobs.compute_balanced_mc_weights!
        bad_flags = np.array([0, 0, 1, 0], dtype=np.uint8)
        with self.assertRaises(ValueError):
            compute_balanced_mc_weights(
                ep_ids,
                actors,
                turns,
                td_v,
                mc_v,
                is_rgsc_restart_np=bad_flags,
            )

        # Both fit_vobs.py and fit_multihead_3b.py bind and invoke assert_no_rgsc_fragments_for_vobs!
        self.assertIs(fit_multihead_3b_mod.assert_no_rgsc_fragments_for_vobs, assert_no_rgsc_fragments_for_vobs)
        mh_src = (REPO_ROOT / "python" / "ppo" / "fit_multihead_3b.py").read_text(encoding="utf-8")
        fv_src = (REPO_ROOT / "python" / "ppo" / "fit_vobs.py").read_text(encoding="utf-8")
        self.assertIn("assert_no_rgsc_fragments_for_vobs(", mh_src)
        self.assertIn("assert_no_rgsc_fragments_for_vobs(", fv_src)

        with self.assertRaises(ValueError):
            fit_multihead_3b_mod.assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=bad_flags,
                rgsc_stats={"restarts": 0, "search_rgsc_restarts": 0, "restart_prob": 0.0, "search_rgsc_prob": 0.0},
                caller="fit_multihead_3b.test_frame_leak",
            )
        with self.assertRaises(ValueError):
            fit_multihead_3b_mod.assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=np.zeros(4, dtype=np.uint8),
                rgsc_stats={"restarts": 0, "search_rgsc_restarts": 3, "restart_prob": 0.0, "search_rgsc_prob": 0.25},
                caller="fit_multihead_3b.test_search_rgsc_stat_leak",
            )

    def test_canonical_25_maps_exact_rust_map_id_parity(self) -> None:
        # Positive: CANONICAL_25_MAPS MUST match Rust MapId::ALL_25 (`arknova_rs.all_supported_map_names()`) 25/25!
        rust_maps = tuple(arknova_rs.all_supported_map_names())
        self.assertEqual(len(rust_maps), 25)
        self.assertEqual(CANONICAL_25_MAPS, rust_maps)
        for idx, name in enumerate(rust_maps):
            self.assertEqual(resolve_map_id(name), idx)
            self.assertEqual(resolve_map_id(idx), idx)
            rec = SearchTrajectoryRecord(
                deal_seed=20371800 + idx,
                map_id=idx,
                actions=[0],
                target_turn=14,
                source_tag="v43_fast",
            )
            rd = rec.to_rust_dict()
            self.assertEqual(rd["map_id"], idx)
            self.assertEqual(rd["map_name"], name)

        # Spot-check all 4 MapId::ALL_25 blocks explicitly
        self.assertEqual(resolve_map_id("map0"), 0)
        self.assertEqual(resolve_map_id("plana"), 1)
        self.assertEqual(resolve_map_id("plan1a"), 2)
        self.assertEqual(resolve_map_id("plan8a"), 9)
        self.assertEqual(resolve_map_id("plan1"), 10)
        self.assertEqual(resolve_map_id("plan8"), 17)
        self.assertEqual(resolve_map_id("plant1"), 18)
        self.assertEqual(resolve_map_id("plan9"), 19)
        self.assertEqual(resolve_map_id("plan14"), 24)

        # Negative: out-of-range integers & unknown map names fail closed
        for bad in (-1, 25, 99, "", "plan99", "map1"):
            with self.assertRaises(ValueError, msg=f"resolve_map_id must reject {bad!r}"):
                resolve_map_id(bad)

    def test_search_rgsc_auto_refill_prevents_starvation_and_prob0_noop(self) -> None:
        """Bidirectional live-.so test for Search-RGSC per-pool low-watermark auto-refill.

        - Forward: tiny 8-seed real midgame pool (4 maps across all MapId::ALL_25 blocks) injected
          into live 2-pool `PipelinedV21PpoCollector` (`search_rgsc_prob=0.35`) runs past >20 live
          `search_rgsc_restarts` without starving (`refills >= 2`, `search_rgsc_restarts > 20`,
          every pool's `search_rgsc_buf_len >= watermark > 0` after every refill check), plus
          deterministic per-(pool, refill) shuffle verification and legacy `PipelinedPpoCollector`
          auto-refill verification.
        - Reverse: `search_rgsc_prob == 0.0` (and `seed_pool=None`) keeps `refills == 0`,
          `pushed == 0`, `buf_len == 0`, `restarts == 0` with zero side effects.
        """
        # 1. Verify watermark formula (production 2,000-seed / 4,096-cap -> 512 => 512+2000=2512 <= 4096!)
        self.assertEqual(_default_search_rgsc_watermark(2000, 4096), 512)
        self.assertLessEqual(512 + 2000, 4096)
        self.assertEqual(_default_search_rgsc_watermark(4000, 4096), 1000)
        self.assertEqual(_default_search_rgsc_watermark(8, 256), 4)
        self.assertEqual(_default_search_rgsc_watermark(1, 256), 1)

        # 2. Build 8 real valid midgame (T10..=T28) trajectories via live ParityEnv across 4 map blocks
        seed_pool = SearchRgscSeedPool(min_turn=10, max_turn=28, seed=20372900)
        sample_maps = ("map0", "plan1a", "plan1", "plan9")
        rng_gen = np.random.default_rng(20372901)
        for i in range(8):
            m_name = sample_maps[i % len(sample_maps)]
            m_id = resolve_map_id(m_name)
            d_seed = 20372910 + i
            env = arknova_rs.ParityEnv(seed=d_seed, use_py_rng=False, map_name=m_name)
            actions: list[int] = []
            target_turn = 12
            for _ in range(400):
                if env.is_over():
                    break
                n_opts = len(env.legal_keys_json())
                if n_opts <= 0:
                    break
                t_now = int(env.total_turns()) // 2
                if n_opts >= 2 and 12 <= t_now <= 24 and len(actions) > 0:
                    target_turn = t_now
                    break
                a = 0 if n_opts == 1 else int(rng_gen.integers(0, n_opts))
                env.step(a)
                actions.append(a)
            self.assertGreater(len(actions), 0)
            self.assertGreaterEqual(target_turn, 10)
            self.assertLessEqual(target_turn, 28)
            ok_add = seed_pool.add_record(
                SearchTrajectoryRecord(
                    deal_seed=d_seed,
                    map_id=m_id,
                    actions=actions,
                    target_turn=target_turn,
                    priority=1.0 + 0.1 * float(i),
                    source_tag="v43_fast",
                )
            )
            self.assertTrue(ok_add)
        self.assertEqual(len(seed_pool), 8)

        # 3. Deterministic shuffle check (exact full unique coverage + seed reproducibility + permutation variance)
        class _RecStubEnv:
            def __init__(self) -> None:
                self.pushed: list[dict[str, Any]] = []
                self.prob = 0.0

            def set_search_rgsc_prob(self, p: float) -> None:
                self.prob = float(p)

            def push_search_rgsc_seeds(self, seeds: list[dict[str, Any]]) -> int:
                self.pushed.extend(seeds)
                return len(seeds)

        st_a, st_b, st_c = _RecStubEnv(), _RecStubEnv(), _RecStubEnv()
        self.assertEqual(seed_pool.inject_into_ppo_env(st_a, prob=0.15, shuffle_seed=20372000), 8)
        self.assertEqual(seed_pool.inject_into_ppo_env(st_b, prob=0.15, shuffle_seed=20372000), 8)
        self.assertEqual(seed_pool.inject_into_ppo_env(st_c, prob=0.15, shuffle_seed=20382007), 8)
        seq_a = [(d["deal_seed"], d["map_id"], d["target_turn"]) for d in st_a.pushed]
        seq_b = [(d["deal_seed"], d["map_id"], d["target_turn"]) for d in st_b.pushed]
        seq_c = [(d["deal_seed"], d["map_id"], d["target_turn"]) for d in st_c.pushed]
        self.assertEqual(len(set(seq_a)), 8, "Full-pool shuffle must cover 100% of unique seeds once")
        self.assertEqual(seq_a, seq_b, "Same shuffle_seed must yield bit-identical order")
        self.assertEqual(set(seq_a), set(seq_c), "Different shuffle_seeds must cover the exact same seed set")
        self.assertNotEqual(seq_a, seq_c, "Different shuffle_seeds must permute seed order")

        # 4. Forward live .so PipelinedV21PpoCollector auto-refill test (MUST exceed >20 restarts on 8-seed pool!)
        dev = torch.device("cpu")
        collector = PipelinedV21PpoCollector(
            envs_per_pool=16,
            base_seed=20372950,
            num_threads=2,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=24,
            device=dev,
            init_pool_active=False,
            num_pools=2,
            map_pool=list(sample_maps),
            rgsc_restart_prob=0.0,
            search_rgsc_prob=0.35,
            search_rgsc_min_turn=10,
            search_rgsc_max_turn=28,
            search_rgsc_max_buf=256,
            async_overlap=False,
        )
        try:
            n_init = collector.inject_search_rgsc_pool(seed_pool, prob=0.35, base_seed=20372950)
            self.assertEqual(n_init, 16)  # 8 unique seeds x 2 pools
            wm = 4
            rng_act = np.random.default_rng(20372951)
            empty_o = np.empty((0,), dtype=np.int32)
            for _round in range(60):
                for _step in range(8):
                    for p in range(collector.num_pools):
                        l_slab, _opp_g, _meta = collector.states[p]
                        n_l = int(l_slab.get("batch_size", 0))
                        if n_l > 0:
                            cnts = np.asarray(l_slab["opt_slab"]["counts"], dtype=np.int64)[:n_l]
                            acts = np.array(
                                [int(rng_act.integers(0, max(1, int(c)))) for c in cnts],
                                dtype=np.int32,
                            )
                        else:
                            acts = np.empty((0,), dtype=np.int32)
                        nxt_l, nxt_o, smeta = collector.pools[p].step_and_encode_v21(acts, empty_o)
                        collector.states[p] = (nxt_l, nxt_o, smeta["next"])
                collector.refill_search_rgsc_if_low(
                    seed_pool,
                    prob=0.35,
                    watermark=wm,
                    base_seed=20372950,
                )
                for p_idx, pool in enumerate(collector.pools):
                    cur_len = int(pool.rgsc_stats()["search_rgsc_buf_len"])
                    self.assertGreaterEqual(
                        cur_len,
                        wm,
                        f"Pool {p_idx} buf_len={cur_len} dropped below watermark={wm} after refill!",
                    )
                st_now = collector.rgsc_stats()
                if int(st_now["search_rgsc_restarts"]) >= 24 and int(st_now["search_rgsc_refills"]) >= 2:
                    break
            st_final = collector.rgsc_stats()
            self.assertGreaterEqual(
                int(st_final["search_rgsc_restarts"]),
                24,
                f"Expected >=24 live Search-RGSC restarts on 8-seed pool, got {st_final}",
            )
            self.assertGreaterEqual(
                int(st_final["search_rgsc_refills"]),
                2,
                f"Expected >=2 auto-refills, got {st_final}",
            )
            self.assertGreater(int(st_final["search_rgsc_pushed"]), 16)
            self.assertGreater(int(st_final["search_rgsc_buf_len"]), 0)
        finally:
            collector.close()

        # 5. Reverse live .so test: search_rgsc_prob == 0.0 -> STRICT zero-touch no-op (refills=0, pushed=0)!
        collector0 = PipelinedV21PpoCollector(
            envs_per_pool=4,
            base_seed=20372980,
            num_threads=1,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=24,
            device=dev,
            init_pool_active=False,
            num_pools=2,
            map_pool=["map0"],
            rgsc_restart_prob=0.0,
            search_rgsc_prob=0.0,
            search_rgsc_min_turn=10,
            search_rgsc_max_turn=28,
            search_rgsc_max_buf=256,
            async_overlap=False,
        )
        try:
            self.assertEqual(collector0.inject_search_rgsc_pool(seed_pool, prob=0.0, base_seed=20372980), 0)
            self.assertEqual(collector0.refill_search_rgsc_if_low(seed_pool, prob=0.0, base_seed=20372980), (0, 0))
            self.assertEqual(collector0.refill_search_rgsc_if_low(None, prob=0.35, base_seed=20372980), (0, 0))
            st0 = collector0.rgsc_stats()
            self.assertEqual(int(st0["search_rgsc_refills"]), 0)
            self.assertEqual(int(st0["search_rgsc_pushed"]), 0)
            self.assertEqual(int(st0["search_rgsc_buf_len"]), 0)
            self.assertEqual(int(st0["search_rgsc_restarts"]), 0)
        finally:
            collector0.close()

        # 6. Legacy PipelinedPpoCollector parity check (both forward refill & reverse prob=0.0 no-op)
        leg_col = PipelinedPpoCollector(
            envs_per_pool=4,
            base_seed=20372990,
            num_threads=1,
            encoder_version=18,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=24,
            device=dev,
            init_pool_active=False,
            num_pools=1,
            map_pool=list(sample_maps),
            rgsc_restart_prob=0.0,
            search_rgsc_prob=0.25,
            search_rgsc_min_turn=10,
            search_rgsc_max_turn=28,
            search_rgsc_max_buf=128,
        )
        # Empty buffer on start (< watermark=4) -> single refill call pushes 8 seeds cleanly!
        rf_l, p_l = leg_col.refill_search_rgsc_if_low(seed_pool, prob=0.25, watermark=4, base_seed=20372990)
        self.assertEqual((rf_l, p_l), (1, 8))
        self.assertEqual(int(leg_col.rgsc_stats()["search_rgsc_refills"]), 1)
        self.assertEqual(int(leg_col.rgsc_stats()["search_rgsc_buf_len"]), 8)
        # Buffer now >= watermark -> second call is a clean no-op
        self.assertEqual(leg_col.refill_search_rgsc_if_low(seed_pool, prob=0.25, watermark=4, base_seed=20372990), (0, 0))
        # Reverse prob=0.0 -> zero-touch no-op
        leg_col.set_search_rgsc_prob(0.0)
        self.assertEqual(leg_col.refill_search_rgsc_if_low(seed_pool, prob=0.0, watermark=4, base_seed=20372990), (0, 0))
        self.assertEqual(int(leg_col.rgsc_stats()["search_rgsc_refills"]), 1)


class TestArkos22PipelineAndZeroSimEval(unittest.TestCase):
    def test_v21_slab_buffer_and_legacy_projection_zero_priv_leak(self) -> None:
        raw_v21 = _encode_real_v21_states(n_states=6, seed_base=20365410)
        dev = torch.device("cpu")
        buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=32, opt_cap=2048)
        s0, s1, view = buf.stage_v21_slab(raw_v21)
        self.assertEqual((s0, s1), (0, 6))

        # Project v21 slab -> v18 and v20 legacy dicts, asserting exact shapes & ZERO priv_* leak!
        leg_v18 = slice_v21_slab_to_legacy_batch(view, enc_v20=False, collect_history=False, include_priv=False)
        self.assertEqual(tuple(leg_v18["scalars"].shape), (6, 493))
        self.assertEqual(int(leg_v18["packed_set_extras"].shape[-1]), 9)
        self.assertEqual(int(leg_v18["maps_dyn"].shape[-1]), 13)
        self.assertEqual(int(leg_v18["option_numbers"].shape[-1]), 15)
        self.assertNotIn("priv_sets", leg_v18)
        self.assertNotIn("v20_global", leg_v18)

        leg_v20 = slice_v21_slab_to_legacy_batch(view, enc_v20=True, collect_history=True, include_priv=False)
        self.assertEqual(tuple(leg_v20["v20_global"].shape), (6, 70))
        self.assertEqual(tuple(leg_v20["pub_history"].shape), (6, 128))
        self.assertEqual(int(leg_v20["packed_set_extras"].shape[-1]), 18)
        self.assertEqual(int(leg_v20["maps_dyn"].shape[-1]), 21)
        self.assertEqual(int(leg_v20["option_numbers"].shape[-1]), 34)
        self.assertNotIn("priv_sets", leg_v20)

        # Verify both tiny v18 and tiny v20 FastArkNovaPPONet forward cleanly on projected slabs
        t18 = _make_tiny_ppo(enc_v20=False, collect_history=False).eval()
        t20 = _make_tiny_ppo(enc_v20=True, collect_history=True).eval()
        with torch.no_grad():
            lp18, _, _ = t18.forward_act(leg_v18, pack_len=view["pack_len"], need_value=False)
            lp20, _, _ = t20.forward_act(leg_v20, pack_len=view["pack_len"], need_value=False)
        self.assertTrue(torch.isfinite(lp18).all())
        self.assertTrue(torch.isfinite(lp20).all())

        # Also verify eval_ladder._forward_policy_value on Arkos22ESNet (obs_only=True zero priv leak & obs_only=False)
        a22 = _make_tiny_arkos22().to(dev).eval()
        lp_w, v_w = _forward_policy_value(a22, "arkos22", raw_v21, int(raw_v21["pack_len"]), dev, False, obs_only=False)
        lp_o1, v_o1 = _forward_policy_value(a22, "arkos22", raw_v21, int(raw_v21["pack_len"]), dev, False, obs_only=True)
        raw_scr = dict(raw_v21)
        raw_scr["priv_slab"] = {
            "priv_sets": np.zeros_like(raw_v21["priv_slab"]["priv_sets"]),
            "priv_fp16_slab": np.full_like(raw_v21["priv_slab"]["priv_fp16_slab"], 7.5),
        }
        lp_o2, v_o2 = _forward_policy_value(a22, "arkos22", raw_scr, int(raw_v21["pack_len"]), dev, False, obs_only=True)
        self.assertTrue(np.isfinite(lp_w).all() and np.isfinite(v_w).all())
        self.assertEqual(float(np.abs(lp_o1 - lp_o2).max()), 0.0)
        self.assertEqual(float(np.abs(v_o1 - v_o2).max()), 0.0)

    def test_critic_only_warmup_exact_zero_drift_and_ppo_update_v21(self) -> None:
        torch.manual_seed(42)
        dev = torch.device("cpu")
        model = _make_tiny_arkos22().to(dev)
        opt, use_fused = build_arkos22_ppo_optimizer(
            model, lr=1e-3, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=dev
        )
        self.assertFalse(use_fused)
        with self.assertRaises(ValueError):
            build_arkos22_ppo_optimizer(model, lr=1e-3, fused_adam=True, device=dev)

        raw_v21 = _encode_real_v21_states(n_states=8, seed_base=20365430)
        buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=32, opt_cap=4096)
        s0, s1, view = buf.stage_v21_slab(raw_v21)
        n = s1 - s0
        with torch.no_grad():
            out0 = model.forward_joint_pqv(view, pack_len=view["pack_len"], value_head="rl")
            offsets0 = view["counts"].long().cumsum(0) - view["counts"].long()
            buf.old_logp[s0:s1].copy_(out0["logp"].index_select(0, offsets0))
        buf.record_step_meta_cpu(
            s0,
            s1,
            chosen_local_np=np.zeros(n, dtype=np.int32),
            v_win_np=out0["v_win"].numpy(),
            v_mgn_np=out0["v_mgn"].numpy(),
            slot_id_np=np.arange(n, dtype=np.int32),
            episode_id_np=np.arange(100, 100 + n, dtype=np.uint64),
            actor_np=np.zeros(n, dtype=np.uint8),
            is_turn_np=np.ones(n, dtype=np.uint8),
            crossed_opp_np=np.zeros(n, dtype=np.uint8),
            turn_number_np=np.full(n, 12, dtype=np.int16),
        )
        buf.set_gae_targets(
            adv=np.linspace(-1.0, 1.0, n, dtype=np.float32),
            ret_win=np.linspace(-0.8, 0.8, n, dtype=np.float32),
            ret_mgn=np.linspace(-20.0, 20.0, n, dtype=np.float32),
            td_valid=np.ones(n, dtype=np.float32),
        )

        # 1. Strict Critic-Only Warmup: EXACT 0.00e+00 drift on encoder/policy/v_search/obs, non-zero update on v_rl!
        set_arkos22_critic_warmup_mode(model, True, native_vgs=0.08)
        self.assertEqual(model.cfg.val_enc_grad_scale, 0.0)
        frozen_snap = snapshot_arkos22_frozen_params(model)
        vrl_before = model.v_rl_win_head.net[0].weight.detach().clone()
        for pg in opt.param_groups:
            if pg.get("role") == "pol":
                pg["lr"] = 0.0
        st_warm = ppo_update_v21(
            model,
            opt,
            buf,
            np.random.default_rng(1),
            epochs=1,
            minibatch_size=4,
            use_bf16=False,
            freeze_policy=True,
        )
        self.assertEqual(verify_arkos22_zero_frozen_drift(model, frozen_snap), 0.0)
        self.assertGreater(float((model.v_rl_win_head.net[0].weight - vrl_before).abs().max().item()), 0.0)
        self.assertEqual(st_warm["nan_skips"], 0.0)

        # 2. Unfreeze into 0-Anchor PPO: val_enc_grad_scale restored to 0.08, v_search & obs STAY 0.00e+00 frozen!
        set_arkos22_critic_warmup_mode(model, False, native_vgs=0.08)
        self.assertAlmostEqual(model.cfg.val_enc_grad_scale, 0.08)
        vsearch_before = model.v_search_win_head.net[0].weight.detach().clone()
        obs_before = model.obs_win_head.net[0].weight.detach().clone()
        pol_before = model.pol_in.weight.detach().clone()
        for pg in opt.param_groups:
            pg["lr"] = 1e-3
        st_ppo = ppo_update_v21(
            model,
            opt,
            buf,
            np.random.default_rng(2),
            epochs=1,
            minibatch_size=4,
            use_bf16=False,
            anchor_net=None,
            anchor_kl_coef=0.0,
            freeze_policy=False,
        )
        self.assertEqual(st_ppo["nan_skips"], 0.0)
        self.assertEqual(st_ppo["kl_abort"], 0.0)
        self.assertGreater(float((model.pol_in.weight - pol_before).abs().max().item()), 0.0)
        self.assertEqual(float((model.v_search_win_head.net[0].weight - vsearch_before).abs().max().item()), 0.0)
        self.assertEqual(float((model.obs_win_head.net[0].weight - obs_before).abs().max().item()), 0.0)

        # 3. Checkpoint save/load round-trip
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "a22_test.pt"
            ema = ModelEMA(model, decay=0.99)
            save_arkos22_train_ckpt(ck, model, ema=ema, optimizer=opt, meta={"total_decisions": 1234})
            loaded, meta = load_arkos22_train_ckpt(ck, dev, use_ema=True)
            self.assertEqual(int(meta["total_decisions"]), 1234)
            self.assertEqual(int(loaded.encoder_version), 21)

    def test_distill_update_arkos22_multiteacher_balanced_kl(self) -> None:
        torch.manual_seed(7)
        dev = torch.device("cpu")
        student = _make_tiny_arkos22().to(dev)
        t_v20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        t_v18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()
        router = MultiTeacherV21Router([t_v20, t_v18], [0.75, 0.25], dev)
        opt, _ = build_arkos22_ppo_optimizer(student, lr=5e-4, fused_adam=False, device=dev)

        raw_v21 = _encode_real_v21_states(n_states=8, seed_base=20365450)
        buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=32, opt_cap=4096)
        s0, s1, _ = buf.stage_v21_slab(raw_v21)
        n = s1 - s0
        buf.record_step_meta_cpu(
            s0,
            s1,
            chosen_local_np=np.zeros(n, dtype=np.int32),
            v_win_np=np.zeros(n, dtype=np.float32),
            v_mgn_np=np.zeros(n, dtype=np.float32),
            slot_id_np=np.arange(n, dtype=np.int32),
            episode_id_np=np.arange(1, 1 + n, dtype=np.uint64),
            actor_np=np.zeros(n, dtype=np.uint8),
            is_turn_np=np.ones(n, dtype=np.uint8),
            crossed_opp_np=np.zeros(n, dtype=np.uint8),
            turn_number_np=np.full(n, 10, dtype=np.int16),
        )
        buf.set_gae_targets(
            adv=np.zeros(n, dtype=np.float32),
            ret_win=np.linspace(-0.5, 0.5, n, dtype=np.float32),
            ret_mgn=np.linspace(-10.0, 10.0, n, dtype=np.float32),
            td_valid=np.ones(n, dtype=np.float32),
        )
        stats = distill_update_arkos22(
            student,
            router,
            opt,
            buf,
            np.random.default_rng(11),
            minibatch_size=4,
            max_grad_norm=1.5,
            use_bf16=False,
            alpha_rkl=0.35,
        )
        self.assertEqual(stats["nan_skips"], 0.0)
        self.assertTrue(np.isfinite(stats["kd_kl"]))
        self.assertGreaterEqual(stats["kd_fkl"], -1e-6)
        self.assertGreaterEqual(stats["kd_rkl"], -1e-6)
        self.assertIn("max_raw_logit", stats)
        self.assertTrue(np.isfinite(stats["max_raw_logit"]) and stats["max_raw_logit"] > 0.0)

        # Verify balanced KL handles masked -1e30 teacher options cleanly with zero NaN
        t_lp = torch.tensor([-0.1, -2.35, -1e30, -0.5, -0.93], dtype=torch.float32)
        s_lp = torch.tensor([-0.3, -1.5, -3.2, -0.7, -0.68], dtype=torch.float32)
        own = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
        kl, fkl, rkl = compute_balanced_kl_div(t_lp, s_lp, own, 2, alpha_rkl=0.35)
        self.assertTrue(bool(torch.isfinite(kl) and torch.isfinite(fkl) and torch.isfinite(rkl)))

    def test_eval_ladder_real_v8h2h_v21_and_legacy_reverse_parity(self) -> None:
        torch.manual_seed(99)
        dev = torch.device("cpu")
        a22 = _make_tiny_arkos22().to(dev).eval()
        ppo20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        ppo18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()

        # Verify checkpoint auto-detection in eval_ladder.load_any_model
        with tempfile.TemporaryDirectory() as td:
            ck22 = Path(td) / "tiny_a22.pt"
            ck20 = Path(td) / "tiny_ppo20.pt"
            save_arkos22_train_ckpt(ck22, a22)
            save_ppo_checkpoint(ck20, ppo20)
            m22, k22, _ = load_any_model(ck22, dev, use_ema=False)
            m20, k20, _ = load_any_model(ck20, dev, use_ema=False)
            self.assertEqual(k22, "arkos22")
            self.assertEqual(k20, "ppo")
            self.assertEqual(int(m22.encoder_version), 21)

            # Forward real 0-Sim H2H: Arkos22ESNet (enc_v21) vs FastArkNovaPPONet (enc_v20) via real GumbelIsMctsRunner!
            res_v21 = eval_rust_h2h(
                m22,
                "arkos22",
                m20,
                "ppo",
                dev,
                n_deals=1,
                seed_base=20365480,
                use_bf16=False,
                num_threads=2,
                map_pool=["map0"],
            )
            self.assertEqual(res_v21["backend"], "rust_v8_h2h_v21")
            self.assertEqual(res_v21["failed"], 0)
            self.assertEqual(
                res_v21["wins"] + res_v21["losses"] + res_v21["ties"] + res_v21["truncated"], 2
            )

            # Reverse test: legacy v20 vs v18 stays on untouched HeadToHeadRunner (`rust_h2h`)!
            res_leg = eval_rust_h2h(
                m20,
                "ppo",
                ppo18,
                "ppo",
                dev,
                n_deals=1,
                seed_base=20365481,
                use_bf16=False,
                num_threads=2,
                map_pool=["map0"],
            )
            self.assertEqual(res_leg["backend"], "rust_h2h")
            self.assertEqual(res_leg["failed"], 0)
            self.assertEqual(
                res_leg["wins"] + res_leg["losses"] + res_leg["ties"] + res_leg["truncated"], 2
            )


class TestGateP1G4LauncherDryRun(unittest.TestCase):
    def test_dry_run_all_cli_flags_exist_and_zero_banned_tokens(self) -> None:
        script_p = REPO_ROOT / "scripts" / "run_a22_p1_gate_g4.sh"
        self.assertTrue(script_p.is_file())
        env = dict(os.environ)
        env["DRY_RUN"] = "1"
        env["PYTHON_BIN"] = sys.executable
        proc = subprocess.run(
            ["bash", str(script_p)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout

        # Zero v7_turbo and zero --fused-adam in emitted commands!
        self.assertNotIn("--fused-adam", out)
        self.assertNotIn("v7_turbo", out.lower())

        # Extract every emitted python command line and verify EVERY `--flag` exists in its target script!
        known_flags_cache: dict[str, set[str]] = {}
        checked_scripts: set[str] = set()
        for line in out.splitlines():
            s = line.strip()
            if not s or ".py" not in s:
                continue
            tokens = shlex.split(s)
            py_idx = next((i for i, tok in enumerate(tokens) if tok.endswith(".py")), -1)
            if py_idx < 0:
                continue
            target_py = Path(tokens[py_idx])
            if not target_py.is_file():
                continue
            key = str(target_py.resolve())
            if key not in known_flags_cache:
                known_flags_cache[key] = _extract_argparse_flags(target_py)
            checked_scripts.add(target_py.name)
            emitted_flags = [tok.split("=", 1)[0] for tok in tokens[py_idx + 1 :] if tok.startswith("--")]
            unknown = [fl for fl in emitted_flags if fl not in known_flags_cache[key]]
            self.assertEqual(
                unknown,
                [],
                f"Unknown CLI flags emitted for {target_py.name}: {unknown} (allowed={sorted(known_flags_cache[key])})",
            )

        self.assertEqual(
            checked_scripts,
            {"distill_21.py", "train_ppo.py", "eval_ladder.py", "run_macro_v5.py"},
            f"Expected all 4 pipeline scripts verified, got {checked_scripts}",
        )

        # Verify exact V2.1/Route-1 Stage 1 DAgger, Stage 2 PPO hyperparams & Stage 4 MacroSearch preset defaults!
        out_norm = " ".join(out.split()).replace("\\,", ",")
        self.assertIn("--lr-max 2.0e-4", out_norm)
        self.assertIn("--lr 8.0e-6", out_norm)
        self.assertIn("--lr-min 2.5e-6", out_norm)
        self.assertIn("--save-milestones-m 20,40,120,220,320", out_norm)
        self.assertIn("--envs-per-pool 2048", out_norm)
        self.assertEqual(out_norm.count("--rollout-cuda-graph auto"), 2)
        self.assertIn("--lr-decay-start 0.50", out_norm)
        self.assertIn("--lr-warmup-updates 32", out_norm)
        self.assertIn("--lam 0.985", out_norm)
        self.assertIn("--ent-start 0.0012", out_norm)
        self.assertIn("--ent-end 0.0008", out_norm)
        self.assertIn("--build-ent-scale 0.15", out_norm)
        self.assertIn("--logit-z-coef 0.0010", out_norm)
        self.assertIn("--intra-logit-z-weight 0.05", out_norm)
        self.assertIn("--decouple-uow-ent", out_norm)
        self.assertIn("--clutch-turn-weighting", out_norm)
        self.assertIn("--clutch-high-turn 25", out_norm)
        self.assertIn("--aux-boot-weight 0.25", out_norm)
        self.assertIn("--aux-boot-warmup-m 20.0", out_norm)
        self.assertIn("--inc-aux-boot-weight 0.25", out_norm)
        self.assertIn("--inc-aux-boot-warmup-m 20.0", out_norm)
        self.assertIn("--asym-selfplay-prob 0.15", out_norm)
        self.assertIn("--asym-exclude-tier-s", out_norm)
        self.assertIn("--pool-fraction 0.15", out_norm)
        self.assertIn("--pool-start-decisions 20000000", out_norm)
        self.assertIn("--pool-snap-every 15", out_norm)
        self.assertIn("--pool-milestone-every-m 10.0", out_norm)
        self.assertIn("--pool-rotate-every 10", out_norm)
        self.assertIn("--ext-opp-fracs 0.08,0.04,0.04,0.04", out_norm)
        self.assertIn("--ext-opp-anneal-start-m 180.0", out_norm)
        self.assertIn("--ext-opp-anneal-end-m 280.0", out_norm)
        self.assertIn("--rollout-cuda-graph auto", out_norm)
        self.assertIn("--hl-critic-ramp-m 5.0", out_norm)
        self.assertIn("--preset-a v43_fast", out_norm)
        self.assertIn("--preset-b v43_fast", out_norm)
        self.assertIn("--n-deals 200", out_norm)
        # Default (`SEARCH_RGSC_SEEDS=""`): rgsc=0.25, search_rgsc=0.0, sum=0.25 (>=75% Turn-0)
        self.assertIn("--rgsc-restart-prob 0.25", out_norm)
        self.assertIn("--search-rgsc-prob 0.0", out_norm)
        self.assertNotIn("--allow-rocm", out_norm)

        # Verify P1/P2/P3 local fallback staging when /root/arknova-rs/runs/_ext_opps/ exists
        if Path("/root/arknova-rs/runs/_ext_opps/P1_no_sp.pt").is_file():
            self.assertIn("/root/arknova-rs/runs/_ext_opps/P1_no_sp.pt", out_norm)
            self.assertIn("/root/arknova-rs/runs/_ext_opps/P2_no_bu.pt", out_norm)
            self.assertIn("/root/arknova-rs/runs/_ext_opps/P3_no_as.pt", out_norm)

        # Verify SEARCH_RGSC_SEEDS auto-caps combined rgsc + search_rgsc <= 0.25 (0.05 + 0.20) & ALLOW_ROCM=1!
        srgsc_env = dict(env, SEARCH_RGSC_SEEDS="/tmp/clean_pcr_seeds.jsonl", ALLOW_ROCM="1")
        srgsc_env.pop("SEARCH_RGSC_PROB", None)
        srgsc_env.pop("RGSC_RESTART_PROB", None)
        p_srgsc = subprocess.run(["bash", str(script_p)], env=srgsc_env, capture_output=True, text=True, check=True)
        srgsc_norm = " ".join(p_srgsc.stdout.split())
        self.assertIn("--rgsc-restart-prob 0.05", srgsc_norm)
        self.assertIn("--search-rgsc-prob 0.20", srgsc_norm)
        self.assertIn("--search-rgsc-seeds /tmp/clean_pcr_seeds.jsonl", srgsc_norm)
        self.assertIn("--allow-rocm", srgsc_norm)
        self.assertIn("--allow-rocm", known_flags_cache[str((REPO_ROOT / "python/search/run_macro_v5.py").resolve())])

        # Verify explicit SEARCH_RGSC_PROB=0.25 auto-reduces RGSC_RESTART_PROB=0.0 (sum=0.25)
        srgsc25_env = dict(env, SEARCH_RGSC_SEEDS="/tmp/clean_pcr_seeds.jsonl", SEARCH_RGSC_PROB="0.25")
        srgsc25_env.pop("RGSC_RESTART_PROB", None)
        p_srgsc25 = subprocess.run(["bash", str(script_p)], env=srgsc25_env, capture_output=True, text=True, check=True)
        srgsc25_norm = " ".join(p_srgsc25.stdout.split())
        self.assertIn("--rgsc-restart-prob 0.0", srgsc25_norm)
        self.assertIn("--search-rgsc-prob 0.25", srgsc25_norm)

        # Verify env overrides for local RX 9070 / cloud LR tuning propagate cleanly without editing source
        ov_env = dict(
            env,
            PPO_LR="1.0e-5",
            PPO_LR_MIN="3.0e-6",
            STAGE2_ENVS_PER_POOL="1536",
            STAGE1_ROLLOUT_CG="off",
        )
        p_ov = subprocess.run(["bash", str(script_p)], env=ov_env, capture_output=True, text=True, check=True)
        ov_norm = " ".join(p_ov.stdout.split()).replace("\\,", ",")
        self.assertIn("--lr 1.0e-5", ov_norm)
        self.assertIn("--lr-min 3.0e-6", ov_norm)
        self.assertIn("--envs-per-pool 1536", ov_norm)
        self.assertIn("--rollout-cuda-graph off", ov_norm)
        self.assertIn("--rollout-cuda-graph auto", ov_norm)

        # Negative tests: fail-closed on combined RGSC over-cap, inflated RGSC_TOTAL_CAP, v7_turbo, or holdout seed!
        overcap_env = dict(env, RGSC_RESTART_PROB="0.25", SEARCH_RGSC_PROB="0.25")
        p_over = subprocess.run(["bash", str(script_p)], env=overcap_env, capture_output=True, text=True)
        self.assertNotEqual(p_over.returncode, 0, "run_a22_p1_gate_g4.sh MUST reject RGSC=0.25 + SEARCH_RGSC=0.25!")

        badcap_env = dict(env, RGSC_TOTAL_CAP="0.35")
        p_badcap = subprocess.run(["bash", str(script_p)], env=badcap_env, capture_output=True, text=True)
        self.assertNotEqual(p_badcap.returncode, 0, "run_a22_p1_gate_g4.sh MUST reject RGSC_TOTAL_CAP > 0.25!")

        bad_env = dict(env, SEARCH_PRESET="v7_turbo")
        p_bad = subprocess.run(["bash", str(script_p)], env=bad_env, capture_output=True, text=True)
        self.assertNotEqual(p_bad.returncode, 0, "run_a22_p1_gate_g4.sh must reject SEARCH_PRESET=v7_turbo!")

        holdout_env = dict(env, EVAL_SEARCH_SEED="20261209")
        p_ho = subprocess.run(["bash", str(script_p)], env=holdout_env, capture_output=True, text=True)
        self.assertNotEqual(p_ho.returncode, 0, "run_a22_p1_gate_g4.sh must reject Sacred Holdout seeds!")

    def test_arch_presets_exact_dims_match_contract(self) -> None:
        self.assertEqual(tuple(ARKOS22_ARCH_PRESETS.keys()), ("base", "wide_trunk", "deep_hex"))
        self.assertEqual(ARKOS22_ARCH_PRESETS["base"]["pol_hidden"], 1024)
        self.assertEqual(ARKOS22_ARCH_PRESETS["wide_trunk"]["pol_hidden"], 1280)
        self.assertEqual(ARKOS22_ARCH_PRESETS["wide_trunk"]["hex_layers"], 2)
        self.assertEqual(ARKOS22_ARCH_PRESETS["deep_hex"]["hex_layers"], 3)

    def test_three_gen_and_fallback_infer_opp_groups_and_env_sh_override(self) -> None:
        # 1. Verify scripts/env.sh preserves caller-supplied ARKNOVA_ORACLE_ROOT while keeping WSL2 default
        env_sh = REPO_ROOT / "scripts" / "env.sh"
        p_ov = subprocess.run(
            ["bash", "-c", f'source "{env_sh}" && printf "%s" "$ARKNOVA_ORACLE_ROOT"'],
            env={**os.environ, "ARKNOVA_ORACLE_ROOT": "/content/oracle"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p_ov.stdout, "/content/oracle")
        p_def = subprocess.run(
            ["bash", "-c", f'unset ARKNOVA_ORACLE_ROOT ARKNOVA_TRAINING_ROOT; source "{env_sh}" && printf "%s" "$ARKNOVA_ORACLE_ROOT"'],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(p_def.stdout.endswith("/research/python-marine-draft-20261229-audit"))

        # 2. Live Rust PpoVecEnv(enc_v21=True) opponent groups through BOTH ThreeGenOpponentPool & _FallbackThreeGenOppAdapter
        torch.manual_seed(123)
        dev = torch.device("cpu")
        m_v21 = _make_tiny_arkos22().to(dev).eval()
        m_v20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        m_v18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()

        pool = ThreeGenOpponentPool(device=dev, bf16=False)
        pool.register_model(1, m_v21, name="tiny_v21")
        pool.register_model(2, m_v20, name="tiny_v20")
        pool.register_model(3, m_v18, name="tiny_v18")

        fb = _FallbackThreeGenOppAdapter(device=dev, use_bf16=False)
        fb._opps[1] = (m_v21, 21)
        fb._opps[2] = (m_v20, 20)
        fb._opps[3] = (m_v18, 18)

        vec = arknova_rs.PpoVecEnv(
            n_envs=12,
            base_seed=20365490,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=1.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0"],
            collect_history=True,
            enc_v20=False,
            enc_v21=True,
            collect_inc_aux=True,
        )
        pool.sync_env_encoder_versions(vec)
        vec.set_group_fractions([(1, 0.34), (2, 0.33), (3, 0.33)], immediate=True)
        _, opp_groups, _ = vec.encode_initial_v21()
        self.assertGreater(len(opp_groups), 0)
        expected_n = sum(int(g["n_states"]) for g in opp_groups)

        for det in (False, True):
            a_real = pool.infer_opp_groups(opp_groups, deterministic=det)
            a_fb = fb.infer_opp_groups(opp_groups, deterministic=det)
            self.assertEqual(a_real.shape, (expected_n,))
            self.assertEqual(a_fb.shape, (expected_n,))
            self.assertEqual(a_real.dtype, np.int32)
            self.assertEqual(a_fb.dtype, np.int32)
            if det:
                self.assertTrue(np.array_equal(a_real, a_fb), f"Greedy mismatch: {a_real} vs {a_fb}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
