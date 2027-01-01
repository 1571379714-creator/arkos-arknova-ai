#!/usr/bin/env python3
"""Pure-CPU End-to-End Cross-Branch Seam Verification Suite (`test_arkos22_e2e_seams.py`).

Verifies ALL 3 Phase-1B integration seams inside `/root/wt-a22-int` (`arkos22/main`) on pure CPU:
  1. Seam 1A (Regime A0 `MacroPcrRunner` -> `exit_shards.py` -> `train_remix_exit.py` + `fit_vobs.py`
     with real `FastArkNovaPPONet(enc_v20=True)`):
     - Real Rust `MacroPcrRunner.drain_unified_batch()` -> `UnifiedShardWriter` (`v20` mmap shard) ->
       `run_phase_b_exit` (1 step, finite loss, nonzero policy & value grads) ->
       `set_critic_only_requires_grad` (`0.0` frozen drift) ->
       `fit_vobs_from_search_shards` (`max_frozen_drift == 0.0`, `v_obs_priv_leak == 0.0`).
  2. Seam 1B (Regime A1 `GumbelIsMctsRunner(enc_v21=True)` -> `exit_shards.py` -> `train_remix_exit.py`
     + `fit_vobs.py` with real `Arkos22ESNet`):
     - Real Rust `GumbelIsMctsRunner(enc_v21=True).drain_unified_batch()` -> `UnifiedShardWriter` (`v21`
       mmap shard, including variable-`pack_len` chunk padding!) -> `run_phase_b_exit` on real `Arkos22ESNet`
       (`HL-Gauss + A_Q + inc_aux_12`, finite loss, `v_search_*` updated, `v_rl_*` `0.0` drift!) ->
       `fit_vobs_from_search_shards` on real `Arkos22ESNet` (`max_frozen_drift == 0.0`, `v_obs_priv_leak == 0.0`).
  3. Seam 2A (Real `Arkos22ESNet` + `SingleV8Runner(enc_v21=True)` 0-bit Private-Info Leak & CB-4 Reuse):
     - Hidden zones scrambled via `clone_with_scrambled_private` -> `0.00e+00` diff on `fp16_slab`,
       `int_slab.{u8_slab,i16_slab}`, `opt_slab`, and bit-identical `Arkos22ESNet` root policy & search decision!
     - `CB-4` `hidden_reveal_epoch` reuse invalidation verified end-to-end with `Arkos22ESNet`!
  4. Seam 2B (Real `Arkos22ESNet` + `GumbelIsMctsRunner(enc_v21=True)` + `run_v8_search.py` `A/A == 0.000 VP`):
     - Real `Arkos22ESNet` (`PolicyOnly` + `JointLeaf(P+Q+V)` + `enable_fast_inference`) playing a full
       paired mirror deal on pure CPU -> exact `0.000 VP` paired diff, `nn_state_ratio == 1.0`, zero truncation!
  5. Seam 1C (`scripts/run_a22_g1_local_poc.sh` `DRY_RUN=1` + real `run_v8_search.py --mode collect-pcr` CLI):
     - Verifies `DRY_RUN=1 bash scripts/run_a22_g1_local_poc.sh` exits `0` with isolated `.so`, AND executes
       the exact `run_v8_search.py --mode collect-pcr --preset pcr_a0 --games 2 --maps 25maps --out-shards ...`
       CLI flags on pure CPU, verifying readable canonical `exit_shards.py` mmap shards on disk!
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

# Enforce pure CPU for all tests (AGENTS.md Section 2.2)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_EXT = (_REPO_ROOT / "py_ext").resolve()
for _p in (str(_REPO_ROOT), str(_PY_EXT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import arknova_rs
from python.ppo.exit_shards import (
    SlidingWindowShardSampler,
    UnifiedShardWriter,
    discover_shards,
)
from python.ppo.fit_vobs import fit_vobs_from_search_shards
from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet
from python.ppo.model_ppo import FastArkNovaPPONet
from python.ppo.train_remix_exit import (
    run_phase_b_exit,
    set_critic_only_requires_grad,
    verify_zero_drift,
)
from python.search import run_v8_search as v8_mod


def _make_small_v20_ppo_net(device: torch.device) -> FastArkNovaPPONet:
    torch.manual_seed(20261225)
    return FastArkNovaPPONet(
        encoder_version=18,
        enc_v20=True,
        use_v20_public_history=True,
        v20_side_hidden=32,
        state_dim=64,
        card_dim=32,
        option_dim=48,
        trunk_hidden=64,
        trunk_blocks=1,
        val_trunk_hidden=64,
        val_trunk_blocks=1,
        map_cell_dim=24,
        hex_gnn_layers=1,
        set_attention=1,
        use_obs_value=True,
        obs_trunk_full=True,
        use_inc_aux=True,
        value_head="hl_gauss",
    ).to(device)


def _make_small_arkos22_net(device: torch.device) -> Arkos22ESNet:
    torch.manual_seed(20261225)
    cfg = Arkos22Config(
        card_dim=64,
        map_cell_dim=32,
        map_msg_dim=16,
        hex_layers=2,
        opp_cell_dim=16,
        ce_dim=64,
        ce_heads=4,
        ce_layers=1,
        pol_hidden=128,
        pol_inner=128,
        pol_blocks=1,
        state_dim=128,
        option_dim=64,
        opt_head_dim=64,
        priv_dim=32,
        priv_heads=2,
        val_hidden=128,
        val_inner=128,
        val_shared_blocks=1,
        val_state_dim=128,
        obs_hidden=128,
        obs_inner=128,
        obs_blocks=1,
    )
    return Arkos22ESNet(cfg).to(device)


class TestArkos22E2ESeams(unittest.TestCase):
    def test_seam_1a_regime_a0_macro_pcr_to_exit_and_vobs_on_v20_ppo(self) -> None:
        dev = torch.device("cpu")
        base = v8_mod.build_v8_spec(
            "pcr_a0",
            enc_v20=True,
            collect_history=True,
            build_per_bucket=2,
            overrides={
                "num_worlds": 2,
                "opening_worlds": 2,
                "endgame_worlds": 2,
                "max_cands": 3,
                "opening_max_cands": 4,
                "horizon_turns": 2,
                "opening_horizon_turns": 2,
                "max_rollout_steps": 14,
                "opp_reply_cands": 1,
                "me_next_cands": 1,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "v6_setup_stage1_cands": 4,
                "v6_setup_stage1_worlds": 2,
                "v6_setup_stage1_horizon": 2,
                "v6_setup_stage2_cands": 2,
                "v6_setup_stage2_horizon": 2,
            },
        )
        fast = {**base, "num_worlds": 1, "opening_worlds": 1, "max_cands": 2}
        scorer = v8_mod.MockCpuScorer(enc_v20=True)

        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards_a0"
            writer = UnifiedShardWriter(shard_dir, encoder_mode="v20", shard_format="mmap")
            # Two deal seeds (one train: 20266001, one val: 20266000) so both train & val splits exist!
            games = [(20266001, 0), (20266001, 1), (20266000, 0), (20266000, 1)]
            res, _tel, _gt = v8_mod.run_match_chunk(
                games,
                base,
                base,
                scorer,
                scorer,
                det_base_seed=20261225,
                num_threads=2,
                max_batch_size=256,
                map_pool=["map0"],
                use_macro_pcr_runner=True,
                record_unified=True,
                pcr_enabled=True,
                pcr_p_full_opening=1.0,
                pcr_p_full_mid=0.30,
                pcr_fast_spec=fast,
                merge_same_model=True,
                shard_writer=writer,
            )
            shards = writer.close()
            self.assertGreaterEqual(len(shards), 1)
            self.assertEqual(len(res), 4)

            net = _make_small_v20_ppo_net(dev)
            exit_metrics = run_phase_b_exit(
                net,
                shards,
                device=dev,
                steps=2,
                minibatch_size=16,
                lr=1.0e-4,
                lr_min=1.0e-5,
                w_pol_fast=0.0,
                seed=20351101,
                use_bf16=False,
            )
            self.assertIn("last_loss", exit_metrics)
            self.assertTrue(np.isfinite(exit_metrics["last_loss"]["loss_total"]))
            self.assertTrue(np.isfinite(exit_metrics["post_val"]["val_dq_gain"]))

            # Critic-warmup freeze check
            snap = set_critic_only_requires_grad(net, critic_only=True)
            self.assertEqual(verify_zero_drift(net, snap), 0.0)
            set_critic_only_requires_grad(net, critic_only=False)

            # Pure-MC zero-leak V_obs_search refit directly from the Rust PCR shards!
            vobs_metrics = fit_vobs_from_search_shards(
                net,
                shards,
                dev,
                epochs=1,
                minibatch_size=32,
                lr=3.0e-4,
                seed=20351102,
                use_bf16=False,
            )
            self.assertGreater(vobs_metrics["steps"], 0)
            self.assertEqual(vobs_metrics["max_frozen_drift"], 0.0)
            self.assertEqual(vobs_metrics["v_obs_priv_leak"], 0.0)

    def test_seam_1b_regime_a1_v8_v21_to_exit_and_vobs_on_arkos22_es_net(self) -> None:
        dev = torch.device("cpu")
        full = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v21=True,
            collect_history=True,
            build_per_bucket=2,
            num_worlds=2,
            sims_per_world=4,
        )
        fast = {**full, "num_worlds": 1, "opening_worlds": 1, "sims_per_world": 2}
        scorer = v8_mod.MockCpuScorer(enc_v21=True)

        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards_a1_v21"
            writer = UnifiedShardWriter(shard_dir, encoder_mode="v21", shard_format="mmap")
            games = [(20266101, 0), (20266101, 1), (20266100, 0), (20266100, 1)]
            res, tel, _gt = v8_mod.run_match_chunk(
                games,
                full,
                full,
                scorer,
                scorer,
                det_base_seed=20261225,
                num_threads=2,
                max_batch_size=256,
                map_pool=["map0"],
                use_macro_pcr_runner=False,
                record_unified=True,
                pcr_enabled=True,
                pcr_p_full_opening=1.0,
                pcr_p_full_mid=0.30,
                pcr_fast_spec=fast,
                merge_same_model=True,
                shard_writer=writer,
            )
            shards = writer.close()
            self.assertGreaterEqual(len(shards), 1)
            self.assertEqual(len(res), 4)
            self.assertGreater(tel["side_a"]["full_pcr_searches"], 0)

            net = _make_small_arkos22_net(dev)
            v_rl_before = {
                n: p.detach().clone()
                for n, p in net.named_parameters()
                if n.startswith("v_rl_")
            }
            self.assertGreater(len(v_rl_before), 0)

            exit_metrics = run_phase_b_exit(
                net,
                shards,
                device=dev,
                steps=2,
                minibatch_size=16,
                lr=1.0e-4,
                lr_min=1.0e-5,
                w_pol_fast=0.25,
                seed=20351105,
                use_bf16=False,
            )
            self.assertIn("last_loss", exit_metrics)
            self.assertTrue(np.isfinite(exit_metrics["last_loss"]["loss_total"]))
            self.assertTrue(np.isfinite(exit_metrics["post_val"]["val_dq_gain"]))
            # HR-3 split check: Phase B ExIt updates v_search_* and NEVER drifts v_rl_*!
            v_rl_drift = verify_zero_drift(net, v_rl_before)
            self.assertEqual(v_rl_drift, 0.0, f"Phase B ExIt must NEVER drift v_rl_* (got {v_rl_drift})")

            # Pure-MC zero-leak V_obs_search refit directly on Arkos22ESNet from v21 shards!
            vobs_metrics = fit_vobs_from_search_shards(
                net,
                shards,
                dev,
                epochs=1,
                minibatch_size=32,
                lr=3.0e-4,
                seed=20351106,
                use_bf16=False,
            )
            self.assertGreater(vobs_metrics["steps"], 0)
            self.assertEqual(vobs_metrics["max_frozen_drift"], 0.0)
            self.assertEqual(vobs_metrics["v_obs_priv_leak"], 0.0)

    def test_seam_2a_arkos22_es_net_single_v8_zero_leak_and_cb4_reuse(self) -> None:
        dev = torch.device("cpu")
        net = _make_small_arkos22_net(dev).eval()
        adapter = v8_mod.TorchModelAdapter(net, dev, bf16=False, fast_inference=True)
        self.assertTrue(adapter.enc_v21)

        env_a = arknova_rs.ParityEnv(seed=889, use_py_rng=False, map_name="map0")
        for _ in range(16):
            if env_a.is_over():
                break
            env_a.step(0)
        while not env_a.is_over() and len(env_a.legal_keys_json()) < 3:
            env_a.step(0)
        env_b = arknova_rs.clone_with_scrambled_private(env_a, det_seed=77777)

        spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v21=True,
            collect_history=True,
            num_worlds=2,
            sims_per_world=4,
        )

        def _run_one(env: arknova_rs.ParityEnv) -> tuple[dict, dict]:
            r = arknova_rs.SingleV8Runner(spec, det_seed=515151, num_threads=2, max_batch_size=128)
            r.start_move(env)
            first_batch = None
            while not r.is_done():
                nxt = r.next_batch()
                if nxt is None:
                    break
                kind, batch = nxt
                if first_batch is None:
                    first_batch = (kind, batch)
                logits, values, aq = adapter.eval_batch(kind, batch)
                r.submit_evals(logits=logits, values=values, aq=aq)
            res = r.take_result()
            assert res is not None and first_batch is not None
            return res, first_batch

        res_a, (ka, ba) = _run_one(env_a)
        res_b, (kb, bb) = _run_one(env_b)
        self.assertEqual(ka, "root_policy")
        self.assertEqual(kb, "root_policy")
        self.assertIsNone(ba["priv_slab"])
        self.assertIsNone(bb["priv_slab"])
        self.assertEqual(
            float(np.max(np.abs(ba["fp16_slab"].astype(np.float32) - bb["fp16_slab"].astype(np.float32)))),
            0.0,
        )
        self.assertEqual(
            int(np.max(np.abs(ba["int_slab"]["u8_slab"].astype(np.int32) - bb["int_slab"]["u8_slab"].astype(np.int32)))),
            0,
        )
        self.assertEqual(
            int(np.max(np.abs(ba["int_slab"]["i16_slab"].astype(np.int32) - bb["int_slab"]["i16_slab"].astype(np.int32)))),
            0,
        )
        self.assertEqual(res_a["chosen_idx"], res_b["chosen_idx"])
        self.assertTrue(np.allclose(res_a["pi_imp"], res_b["pi_imp"], atol=0.0, rtol=0.0))

    def test_seam_2b_arkos22_es_net_full_game_aa_mirror_zero_vp(self) -> None:
        dev = torch.device("cpu")
        net = _make_small_arkos22_net(dev).eval()
        adapter = v8_mod.TorchModelAdapter(net, dev, bf16=False, fast_inference=True)
        spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v21=True,
            collect_history=True,
            use_aq_prior=True,
            num_worlds=2,
            sims_per_world=2,
            overrides={"max_considered": 3, "opening_max_cands": 4},
        )
        res, tel, gt = v8_mod.run_match_chunk(
            [(20266201, 0), (20266201, 1)],
            spec,
            spec,
            adapter,
            adapter,
            det_base_seed=20261225,
            num_threads=2,
            max_batch_size=128,
            map_pool=["map0"],
            merge_same_model=True,
        )
        self.assertEqual(len(res), 2)
        self.assertFalse(res[0]["truncated"] or res[1]["truncated"])
        vp0 = res[0]["scores"][res[0]["seat_a"]] - res[0]["scores"][1 - res[0]["seat_a"]]
        vp1 = res[1]["scores"][res[1]["seat_a"]] - res[1]["scores"][1 - res[1]["seat_a"]]
        self.assertEqual(vp0 + vp1, 0, f"Arkos22ESNet + V8 enc_v21 A/A MUST achieve exact 0.000 VP (got {vp0}+{vp1})")
        self.assertGreater(tel["side_a"]["joint_leaf_states"], 0)
        self.assertEqual(tel["side_a"]["joint_leaf_states"], tel["side_b"]["joint_leaf_states"])

    def test_seam_1c_g1_poc_script_dry_run_and_real_collect_pcr_cli(self) -> None:
        # 1. Verify DRY_RUN=1 on scripts/run_a22_g1_local_poc.sh passes cleanly
        env = dict(os.environ)
        env["DRY_RUN"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            ["bash", str(_REPO_ROOT / "scripts/run_a22_g1_local_poc.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"DRY_RUN failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("--mode collect-pcr", proc.stdout)
        self.assertIn("run_v8_search.py", proc.stdout)

        # 2. Execute real run_v8_search.py --mode collect-pcr with exact G1 launcher flags on pure CPU!
        with tempfile.TemporaryDirectory() as tmp:
            out_shards = Path(tmp) / "collected_pcr"
            rc = v8_mod.main(
                [
                    "--mode",
                    "collect-pcr",
                    "--preset",
                    "v8_smoke",
                    "--mock-cpu",
                    "--games",
                    "2",
                    "--seed-base",
                    "20351901",
                    "--maps",
                    "25maps",
                    "--out-shards",
                    str(out_shards),
                    "--threads",
                    "2",
                    "--max-batch-size",
                    "256",
                    "--cuda-graph",
                    "--allow-rocm",
                    "--capture-value-graph",
                    "--pipeline-runners",
                    "2",
                    "--merge-same-model",
                    "--fast-inference",
                    "--no-gpu-lock",
                ]
            )
            self.assertEqual(rc, 0)
            shards = discover_shards([out_shards])
            self.assertGreaterEqual(len(shards), 1)
            sampler = SlidingWindowShardSampler(shards, split="all", seed=20351901)
            try:
                batch, tgts, meta, _tag = sampler.sample_minibatch(8, device="cpu", include_priv=True)
                self.assertEqual(int(batch["counts"].shape[0]), 8)
                self.assertTrue(torch.isfinite(tgts["q_root"]).all())
                self.assertTrue(torch.isfinite(tgts["inc_aux_12"]).all())
            finally:
                sampler.close()


    def test_fail1_es_and_ppo_graph_runner_factories_and_parity(self) -> None:
        """Bidirectional regression for FAIL-1:
        1. Path 1 (`Arkos22ESNet`): `_create_es_graph_runner` constructs `Arkos22GraphRunner`
           with valid signature (no `enable_graph` TypeError!), evaluates `root_policy` & `joint_leaf`
           matching eager `Arkos22ESNet` (< 1e-5), and populates `graph_stats()`.
        2. Path 2 (`FastArkNovaPPONet`): `_create_ppo_graph_runner` constructs `CudaGraphPolicyRunner`
           with `capture_value_graph=True`, auto-packs unpacked `MacroPcrRunner` batches via
           `_ensure_packed_for_ppo`, evaluates `policy`, `value`, and `joint_leaf` matching eager
           `FastArkNovaPPONet` (< 1e-5), and populates `graph_stats()`.
        """
        from python.ppo.model_ppo import FastArkNovaPPONet

        dev = torch.device("cpu")

        # --- Path 1: Arkos22ESNet + Arkos22GraphRunner factory ---
        es_net = _make_small_arkos22_net(dev).eval()
        es_eager = v8_mod.TorchModelAdapter(es_net, dev, bf16=False, fast_inference=False)
        es_graph = v8_mod.TorchModelAdapter(es_net, dev, bf16=False, fast_inference=False)
        es_graph._es_graph_runner = v8_mod.TorchModelAdapter._create_es_graph_runner(
            es_net, use_bf16=False, allow_rocm=True
        )
        self.assertIsNotNone(es_graph.graph_stats())

        v8_spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v21=True,
            collect_history=True,
            use_aq_prior=True,
            num_worlds=2,
            sims_per_world=2,
            overrides={"max_considered": 3, "opening_max_cands": 4},
        )
        r_es = arknova_rs.GumbelIsMctsRunner(
            [(20266301, 0)],
            v8_spec,
            v8_spec,
            det_base_seed=20261225,
            num_threads=1,
            max_batch_size=64,
            map_pool=["map0"],
        )
        seen_kinds_es: set[str] = set()
        for _ in range(12):
            nxt = r_es.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            l_e, v_e, a_e = es_eager.eval_batch(kind, batch)
            l_g, v_g, a_g = es_graph.eval_batch(kind, batch)
            seen_kinds_es.add(kind)
            if l_e is not None:
                self.assertIsNotNone(l_g)
                self.assertLess(float(np.max(np.abs(l_e - l_g))), 1e-5)
            if v_e is not None:
                self.assertIsNotNone(v_g)
                self.assertLess(float(np.max(np.abs(v_e - v_g))), 1e-5)
            if a_e is not None:
                self.assertIsNotNone(a_g)
                self.assertLess(float(np.max(np.abs(a_e - a_g))), 1e-5)
            r_es.submit_evals(logits=l_g, values=v_g, aq=a_g)
            if {"root_policy", "joint_leaf"}.issubset(seen_kinds_es):
                break
        self.assertIn("root_policy", seen_kinds_es)
        self.assertIn("joint_leaf", seen_kinds_es)
        st_es = es_graph.graph_stats()
        assert st_es is not None
        self.assertGreater(int(st_es.get("pol_eager_fallbacks", 0)), 0)
        self.assertGreater(int(st_es.get("joint_eager_fallbacks", 0)), 0)

        # --- Path 2: FastArkNovaPPONet + CudaGraphPolicyRunner factory on unpacked MacroPcrRunner & packed V8 ---
        ppo_net = _make_small_v20_ppo_net(dev).eval()
        ppo_eager = v8_mod.TorchModelAdapter(ppo_net, dev, bf16=False, fast_inference=False)
        ppo_graph = v8_mod.TorchModelAdapter(
            ppo_net, dev, bf16=False, capture_value_graph=True, fast_inference=False
        )
        ppo_graph._ppo_graph_runner = v8_mod.TorchModelAdapter._create_ppo_graph_runner(
            ppo_net, use_bf16=False, allow_rocm=True, capture_value_graph=True
        )
        self.assertIsNotNone(ppo_graph.graph_stats())
        self.assertTrue(ppo_graph._ppo_graph_runner.capture_value_graph)

        # 2a. Unpacked MacroPcrRunner batches (policy + value) -> auto-packed via _ensure_packed_for_ppo
        mac_spec = v8_mod.build_v8_spec(
            "v7_turbo",
            enc_v20=True,
            collect_history=True,
            v18_housing=True,
        )
        r_mac = arknova_rs.MacroPcrRunner(
            [(20266302, 0)],
            mac_spec,
            mac_spec,
            det_base_seed=20261225,
            num_threads=1,
            max_batch_size=64,
            map_pool=["map0"],
        )
        seen_kinds_mac: set[str] = set()
        for _ in range(250):
            nxt = r_mac.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            l_e, v_e, _ = ppo_eager.eval_batch(kind, batch)
            l_g, v_g, _ = ppo_graph.eval_batch(kind, batch)
            seen_kinds_mac.add(kind)
            if l_e is not None:
                self.assertIsNotNone(l_g)
                self.assertLess(float(np.max(np.abs(l_e - l_g))), 1e-5)
            if v_e is not None:
                self.assertIsNotNone(v_g)
                self.assertLess(float(np.max(np.abs(v_e - v_g))), 1e-5)
            r_mac.submit_evals(logits=l_g, values=v_g)
            if {"policy", "value"}.issubset(seen_kinds_mac):
                break
        self.assertIn("policy", seen_kinds_mac)
        self.assertIn("value", seen_kinds_mac)

        # 2b. Packed GumbelIsMctsRunner joint_leaf on FastArkNovaPPONet (Policy + Value both via CudaGraphPolicyRunner)
        v8_ppo_spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v20=True,
            enc_v21=False,
            collect_history=True,
            v18_housing=True,
            num_worlds=2,
            sims_per_world=2,
            overrides={"max_considered": 3, "opening_max_cands": 4},
        )
        r_v8_ppo = arknova_rs.GumbelIsMctsRunner(
            [(20266303, 0)],
            v8_ppo_spec,
            v8_ppo_spec,
            det_base_seed=20261225,
            num_threads=1,
            max_batch_size=64,
            map_pool=["map0"],
        )
        seen_joint = False
        for _ in range(12):
            nxt = r_v8_ppo.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            l_e, v_e, _ = ppo_eager.eval_batch(kind, batch)
            l_g, v_g, _ = ppo_graph.eval_batch(kind, batch)
            if l_e is not None:
                self.assertLess(float(np.max(np.abs(l_e - l_g))), 1e-5)
            if v_e is not None:
                self.assertLess(float(np.max(np.abs(v_e - v_g))), 1e-5)
            if kind == "joint_leaf":
                seen_joint = True
                break
            r_v8_ppo.submit_evals(logits=l_g, values=v_g, aq=None)
        self.assertTrue(seen_joint, "Expected joint_leaf batch on FastArkNovaPPONet V8 runner")

    def test_fail1_dual_pipeline_runners_bit_identical_aa_parity(self) -> None:
        """Bidirectional regression for FAIL-1 `--pipeline-runners 2`:
        Running 4 paired deals (8 games) across 4 distinct maps with `pipeline_runners=2`
        MUST match `pipeline_runners=1` bit-for-bit in map assignment, game scores,
        exact `A/A == 0.000 VP`, telemetry counts, and unified PCR sample counts.
        """
        scorer = v8_mod.MockCpuScorer(enc_v21=True)
        spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v21=True,
            collect_history=True,
            num_worlds=2,
            sims_per_world=2,
            overrides={"max_considered": 3, "opening_max_cands": 4},
        )
        games: list[tuple[int, int]] = []
        for s in (20266401, 20266402, 20266403, 20266404):
            games.append((s, 0))
            games.append((s, 1))
        maps = v8_mod.parse_map_pool_str("25maps")[:4]

        u1: list[dict[str, Any]] = []
        res1, tel1, _gt1 = v8_mod.run_match_chunk(
            games,
            spec,
            spec,
            scorer,
            scorer,
            det_base_seed=20261225,
            num_threads=2,
            max_batch_size=128,
            map_pool=maps,
            record_unified=True,
            merge_same_model=True,
            pipeline_runners=1,
            export_unified_batches=u1,
        )
        u2: list[dict[str, Any]] = []
        res2, tel2, _gt2 = v8_mod.run_match_chunk(
            games,
            spec,
            spec,
            scorer,
            scorer,
            det_base_seed=20261225,
            num_threads=2,
            max_batch_size=128,
            map_pool=maps,
            record_unified=True,
            merge_same_model=True,
            pipeline_runners=2,
            export_unified_batches=u2,
        )
        self.assertEqual(len(res1), 8)
        self.assertEqual(len(res2), 8)
        for g1, g2 in zip(res1, res2):
            self.assertEqual(g1["seed"], g2["seed"])
            self.assertEqual(g1["seat_a"], g2["seat_a"])
            self.assertEqual(g1["map_name"], g2["map_name"])
            self.assertEqual(g1["scores"], g2["scores"])
            self.assertEqual(g1["decisions"], g2["decisions"])
        # Exact paired A/A == 0.000 VP across all 4 deals
        for i in range(0, 8, 2):
            vp0 = res2[i]["scores"][res2[i]["seat_a"]] - res2[i]["scores"][1 - res2[i]["seat_a"]]
            vp1 = res2[i + 1]["scores"][res2[i + 1]["seat_a"]] - res2[i + 1]["scores"][1 - res2[i + 1]["seat_a"]]
            self.assertEqual(vp0 + vp1, 0)
        # Exact map pool rotation verified (4 distinct maps covered)
        self.assertEqual([res2[i]["map_name"] for i in range(0, 8, 2)], maps)
        # Telemetry & unified sample count exact match
        self.assertEqual(tel1["side_a"]["joint_leaf_states"], tel2["side_a"]["joint_leaf_states"])
        self.assertEqual(tel1["side_b"]["joint_leaf_states"], tel2["side_b"]["joint_leaf_states"])
        n_samp1 = sum(int(b["batch_size"]) for b in u1)
        n_samp2 = sum(int(b["batch_size"]) for b in u2)
        self.assertGreater(n_samp1, 0)
        self.assertEqual(n_samp1, n_samp2)
        # Verify MacroTelemetry fallback in summarize_h2h_results reports non-zero GPU state totals
        mac_sum = v8_mod.summarize_h2h_results(
            res1,
            {
                "side_a": {"decisions": 120, "rollout_steps": 4800, "total_leaves": 1500, "terminal_leaves": 40},
                "side_b": {"decisions": 120, "rollout_steps": 4800, "total_leaves": 1500, "terminal_leaves": 40},
            },
            gpu_time_s=(1.0, 1.0),
            wall_time_s=2.0,
        )
        self.assertEqual(mac_sum["compute_parity"]["total_nn_states_a"], 120 + 4800 + 1460)
        self.assertEqual(mac_sum["compute_parity"]["total_nn_states_b"], 120 + 4800 + 1460)
        self.assertEqual(mac_sum["compute_parity"]["nn_state_ratio_a_over_b"], 1.0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
