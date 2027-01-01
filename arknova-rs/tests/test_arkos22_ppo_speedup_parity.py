#!/usr/bin/env python3
"""Bidirectional Parity & Safety Suite for Arkos 2.2 V21 PPO Throughput Fixes (#134).

Verifies all training-side throughput optimizations with ZERO mathematical drift:
  1. Forward (Fix #2): Real `PpoVecEnv(enc_v21=True, num_pools=2)` with 3-gen opponent pool
     (`v21 + v20 + v18`) + RGSC + delayed terminals comparing `async_overlap=True` vs
     `async_overlap=False` across `stagger_envs` + 2 consecutive `collect_rollout` updates ->
     exact `0.00e+00` bit-identical rollout slabs, GAE advantages, returns, `final_aux`, and stats!
  2. Forward (Fix #4): `ppo_update_v21` coalesced syncs produce exact finite updates, preserve
     `0.00e+00` frozen `v_search_*` / `obs_*` heads, enforce Layer-1 NaN skip (zero weight/Adam
     corruption), Layer-2 windowed `1.5 * target_kl` early stop, and Layer-3 `4 * target_kl`
     exact `theta_0` rollback!
  3. Forward & Reverse (Fix #1): `Arkos22GraphRunner.forward_rollout_v21` dispatch (both tuple &
     dict return), zero silent exception swallow on `mode="on"`, telemetry stat readers
     (`cg_hits/cg_fb/opp_cg_hits/opp_cg_fb`), `async_overlap=False` & `num_pools=1` clean disable,
     and legacy `PipelinedPpoCollector` (`v18/v20`) reverse parity.
  4. Post-Merge GPU Hook: When CUDA/ROCm is visible, verifies live in-place `optimizer.step()`
     weight updates propagate through `Arkos22GraphRunner.forward_rollout_v21` with `0` fallbacks!
"""
from __future__ import annotations

import copy
import inspect
import math
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

# Preserve pure-CPU isolation when invoked directly unless caller explicitly enables GPU hook.
if os.environ.get("ARKOS22_ENABLE_GPU_PARITY_HOOK", "0") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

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
from python.ppo.buffers import V21GpuRolloutBuffer
from python.ppo.model_arkos22 import Arkos22Config, Arkos22ESNet
from python.ppo.model_ppo import FastArkNovaPPONet
from python.ppo.three_gen_opponents import ThreeGenOpponentPool
from python.ppo.train_ppo import (
    PipelinedPpoCollector,
    PipelinedV21PpoCollector,
    build_arkos22_ppo_optimizer,
    build_arkos22_rollout_graph_runner,
    build_three_gen_opp_pool,
    ppo_update_v21,
    read_graph_runner_stats,
    read_opp_pool_graph_stats,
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


def _encode_real_v21_states(n_states: int = 12, seed_base: int = 20367000) -> dict[str, Any]:
    envs = []
    rng = np.random.default_rng(seed_base)
    maps = list(arknova_rs.all_supported_map_names())
    for i in range(n_states):
        env = arknova_rs.ParityEnv(seed=seed_base + i, use_py_rng=False, map_name=maps[i % len(maps)])
        for _ in range(6 + (i % 5)):
            if env.is_over():
                break
            keys = env.legal_keys_json()
            if not keys:
                break
            env.step_by_key_json(keys[int(rng.integers(0, len(keys)))])
        if env.is_over():
            env = arknova_rs.ParityEnv(seed=seed_base + 200 + i, use_py_rng=False, map_name="map0")
        envs.append(env)
    return arknova_rs.encode_v21_batch_slabs(envs, privileged=True)


class TestV21AsyncOverlapAndPpoParity(unittest.TestCase):
    def test_async_overlap_2pool_bit_exact_zero_diff_vs_sync(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(2026)
        learner = _make_tiny_arkos22().to(dev).eval()
        opp_v21 = _make_tiny_arkos22().to(dev).eval()
        opp_v20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        opp_v18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()

        def _make_opp_pool() -> ThreeGenOpponentPool:
            pool = build_three_gen_opp_pool(dev, bf16=False, fast_inference=False, use_cuda_graph=False)
            pool.register_model(1, copy.deepcopy(opp_v21), name="opp_v21")
            pool.register_model(2, copy.deepcopy(opp_v20), name="opp_v20")
            pool.register_model(3, copy.deepcopy(opp_v18), name="opp_v18")
            return pool

        def _run_collector(*, async_overlap: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            torch.manual_seed(77777)
            opp_pool = _make_opp_pool()
            col = PipelinedV21PpoCollector(
                envs_per_pool=6,
                base_seed=20367100,
                num_threads=2,
                privileged=True,
                pool_fraction=0.50,
                max_decisions=2500,
                device=dev,
                init_pool_active=True,
                num_pools=2,
                map_pool=["map0", "plan1", "plan11", "plan12"],
                pack_len_align=16,
                collect_inc_aux=True,
                rgsc_restart_prob=0.25,
                rgsc_min_turn=4,
                rgsc_max_turn=30,
                rgsc_max_buf=128,
                async_overlap=async_overlap,
            )
            self.assertEqual(col.async_overlap, async_overlap)
            self.assertEqual(col._step_executor is not None, async_overlap)
            try:
                col.sync_opp_pool(opp_pool)
                col.set_group_fractions([(1, 0.20), (2, 0.15), (3, 0.15)], immediate=True)

                buf = V21GpuRolloutBuffer(
                    max_steps=2 * 6 * 12 + 32,
                    device=dev,
                    privileged=True,
                    pack_len_align=16,
                    collect_inc_aux=True,
                )
                col.stagger_envs(learner, opp_pool, rounds=2, horizon=3, use_bf16=False)

                snaps: list[dict[str, Any]] = []
                stats_list: list[dict[str, Any]] = []
                for _upd in range(2):
                    st = col.collect_rollout(
                        buf,
                        learner,
                        opp_pool,
                        horizon=10,
                        use_bf16=False,
                        gamma=0.999,
                        lam=0.97,
                        turn_gae=True,
                        collect_aux=True,
                        aux_boot_weight=0.25,
                        collect_inc_aux=True,
                        inc_aux_boot_weight=0.25,
                    )
                    n = buf.cur_steps
                    m = buf.cur_opts
                    snaps.append(
                        {
                            "cur_steps": n,
                            "cur_opts": m,
                            "tick_starts": list(buf.tick_starts),
                            "tick_ends": list(buf.tick_ends),
                            "fp16_slab": buf.fp16_slab[:n].clone(),
                            "int_u8_slab": buf.int_u8_slab[:n].clone(),
                            "int_i16_slab": buf.int_i16_slab[:n].clone(),
                            "opt_fp16": buf.opt_fp16[:m].clone(),
                            "opt_i16_slab": buf.opt_i16_slab[:m].clone(),
                            "opt_u8_slab": buf.opt_u8_slab[:m].clone(),
                            "counts": buf.counts[:n].clone(),
                            "priv_sets": buf.priv_sets[:n].clone() if buf.priv_sets is not None else None,
                            "priv_fp16_slab": buf.priv_fp16_slab[:n].clone() if buf.priv_fp16_slab is not None else None,
                            "old_logp": buf.old_logp[:n].clone(),
                            "adv": buf.adv[:n].clone(),
                            "ret_win": buf.ret_win[:n].clone(),
                            "ret_mgn": buf.ret_mgn[:n].clone(),
                            "td_valid": buf.td_valid[:n].clone(),
                            "chosen_local_cpu": buf.chosen_local_cpu[:n].copy(),
                            "v_win_cpu": buf.v_win_cpu[:n].copy(),
                            "v_mgn_cpu": buf.v_mgn_cpu[:n].copy(),
                            "slot_id_cpu": buf.slot_id_cpu[:n].copy(),
                            "episode_id_cpu": buf.episode_id_cpu[:n].copy(),
                            "actor_cpu": buf.actor_cpu[:n].copy(),
                            "is_turn_cpu": buf.is_turn_cpu[:n].copy(),
                            "crossed_opp_cpu": buf.crossed_opp_cpu[:n].copy(),
                            "turn_number_cpu": buf.turn_number_cpu[:n].copy(),
                            "is_rgsc_restart_cpu": buf.is_rgsc_restart_cpu[:n].copy(),
                            "done_cpu": buf.done_cpu[:n].copy(),
                            "truncated_cpu": buf.truncated_cpu[:n].copy(),
                            "outcome_cpu": buf.outcome_cpu[:n].copy(),
                            "vp_margin_cpu": buf.vp_margin_cpu[:n].copy(),
                            "step_break_occ_cpu": buf.step_break_occ_cpu[:n].copy() if buf.step_break_occ_cpu is not None else None,
                            "step_first_break_inc_cpu": (
                                buf.step_first_break_inc_cpu[:n].copy() if buf.step_first_break_inc_cpu is not None else None
                            ),
                            "step_total_break_inc_cpu": (
                                buf.step_total_break_inc_cpu[:n].copy() if buf.step_total_break_inc_cpu is not None else None
                            ),
                            "step_cur_stats_cpu": buf.step_cur_stats_cpu[:n].copy() if buf.step_cur_stats_cpu is not None else None,
                            "final_aux_by_idx": copy.deepcopy(buf.final_aux_by_idx),
                        }
                    )
                    stats_list.append(st)
            finally:
                col.close()
                col.close()  # Idempotent close
                self.assertIsNone(col._step_executor)
            return snaps, stats_list

        snaps_sync, stats_sync = _run_collector(async_overlap=False)
        snaps_async, stats_async = _run_collector(async_overlap=True)

        for upd_i, (s_sync, s_async, st_s, st_a) in enumerate(zip(snaps_sync, snaps_async, stats_sync, stats_async)):
            self.assertGreater(s_sync["cur_steps"], 0)
            self.assertEqual(s_sync["cur_steps"], s_async["cur_steps"], f"upd={upd_i}: cur_steps mismatch")
            self.assertEqual(s_sync["cur_opts"], s_async["cur_opts"], f"upd={upd_i}: cur_opts mismatch")
            self.assertEqual(s_sync["tick_starts"], s_async["tick_starts"])
            self.assertEqual(s_sync["tick_ends"], s_async["tick_ends"])
            for k in (
                "fp16_slab",
                "int_u8_slab",
                "int_i16_slab",
                "opt_fp16",
                "opt_i16_slab",
                "opt_u8_slab",
                "counts",
                "priv_sets",
                "priv_fp16_slab",
                "old_logp",
                "adv",
                "ret_win",
                "ret_mgn",
                "td_valid",
            ):
                t0, t1 = s_sync[k], s_async[k]
                if t0 is None:
                    self.assertIsNone(t1)
                else:
                    self.assertTrue(torch.equal(t0, t1), f"upd={upd_i}: tensor {k} diverged (max_diff={(t0.float()-t1.float()).abs().max().item():.3e})")
            for k in (
                "chosen_local_cpu",
                "v_win_cpu",
                "v_mgn_cpu",
                "slot_id_cpu",
                "episode_id_cpu",
                "actor_cpu",
                "is_turn_cpu",
                "crossed_opp_cpu",
                "turn_number_cpu",
                "is_rgsc_restart_cpu",
                "done_cpu",
                "truncated_cpu",
                "outcome_cpu",
                "vp_margin_cpu",
                "step_break_occ_cpu",
                "step_first_break_inc_cpu",
                "step_total_break_inc_cpu",
                "step_cur_stats_cpu",
            ):
                a0, a1 = s_sync[k], s_async[k]
                if a0 is None:
                    self.assertIsNone(a1)
                else:
                    self.assertTrue(np.array_equal(a0, a1), f"upd={upd_i}: array {k} diverged!")
            self.assertEqual(set(s_sync["final_aux_by_idx"].keys()), set(s_async["final_aux_by_idx"].keys()))
            for fk, fv0 in s_sync["final_aux_by_idx"].items():
                fv1 = s_async["final_aux_by_idx"][fk]
                self.assertEqual(str(fv0), str(fv1), f"upd={upd_i}: final_aux[{fk}] diverged")
            for sk in ("n_decisions", "n_options", "n_done", "n_trunc", "delayed_patched", "delayed_ignored", "ev_win", "ev_mgn"):
                self.assertEqual(st_s[sk], st_a[sk], f"upd={upd_i}: stat {sk} diverged")

    def test_ppo_update_v21_nan_skip_kl_rollback_and_window_early_stop(self) -> None:
        torch.manual_seed(101)
        dev = torch.device("cpu")
        raw_v21 = _encode_real_v21_states(n_states=12, seed_base=20367200)

        def _prep_buf(model: Arkos22ESNet, *, old_logp_shift: float = 0.0, inject_nan_ret: bool = False) -> V21GpuRolloutBuffer:
            buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=32, opt_cap=4096)
            s0, s1, view = buf.stage_v21_slab(raw_v21)
            n = s1 - s0
            with torch.no_grad():
                out0 = model.forward_joint_pqv(view, pack_len=view["pack_len"], value_head="rl")
                offsets0 = view["counts"].long().cumsum(0) - view["counts"].long()
                buf.old_logp[s0:s1].copy_(out0["logp"].index_select(0, offsets0) + float(old_logp_shift))
            buf.record_step_meta_cpu(
                s0,
                s1,
                chosen_local_np=np.zeros(n, dtype=np.int32),
                v_win_np=out0["v_win"].numpy(),
                v_mgn_np=out0["v_mgn"].numpy(),
                slot_id_np=np.arange(n, dtype=np.int32),
                episode_id_np=np.arange(500, 500 + n, dtype=np.uint64),
                actor_np=np.zeros(n, dtype=np.uint8),
                is_turn_np=np.ones(n, dtype=np.uint8),
                crossed_opp_np=np.zeros(n, dtype=np.uint8),
                turn_number_np=np.full(n, 14, dtype=np.int16),
            )
            ret_w = np.linspace(-0.8, 0.8, n, dtype=np.float32)
            if inject_nan_ret:
                ret_w[0] = float("nan")
            buf.set_gae_targets(
                adv=np.linspace(-1.0, 1.0, n, dtype=np.float32),
                ret_win=ret_w,
                ret_mgn=np.linspace(-15.0, 15.0, n, dtype=np.float32),
                td_valid=np.ones(n, dtype=np.float32),
            )
            return buf

        # 1. Clean update: finite metrics, non-zero pol/val update, 0.00e+00 drift on v_search & obs
        m_ok = _make_tiny_arkos22().to(dev)
        opt_ok, _ = build_arkos22_ppo_optimizer(m_ok, lr=1e-3, fused_adam=False, device=dev)
        buf_ok = _prep_buf(m_ok)
        pol0 = m_ok.pol_in.weight.detach().clone()
        vs0 = m_ok.v_search_win_head.net[0].weight.detach().clone()
        obs0 = m_ok.obs_win_head.net[0].weight.detach().clone()
        st_ok = ppo_update_v21(
            m_ok, opt_ok, buf_ok, np.random.default_rng(1),
            epochs=2, minibatch_size=4, target_kl=0.5, kl_check_every=2, use_bf16=False,
        )
        self.assertEqual(st_ok["nan_skips"], 0.0)
        self.assertEqual(st_ok["kl_abort"], 0.0)
        self.assertGreater(st_ok["grad_steps"], 0.0)
        self.assertGreater(float((m_ok.pol_in.weight - pol0).abs().max().item()), 0.0)
        self.assertEqual(float((m_ok.v_search_win_head.net[0].weight - vs0).abs().max().item()), 0.0)
        self.assertEqual(float((m_ok.obs_win_head.net[0].weight - obs0).abs().max().item()), 0.0)

        # 2. Layer-1 NaN Skip: NaN target skips bad minibatch & leaves ALL parameters finite!
        m_nan = _make_tiny_arkos22().to(dev)
        opt_nan, _ = build_arkos22_ppo_optimizer(m_nan, lr=1e-3, fused_adam=False, device=dev)
        buf_nan = _prep_buf(m_nan, inject_nan_ret=True)
        st_nan = ppo_update_v21(
            m_nan, opt_nan, buf_nan, np.random.default_rng(2),
            epochs=1, minibatch_size=4, target_kl=0.5, use_bf16=False,
        )
        self.assertGreaterEqual(st_nan["nan_skips"], 1.0)
        for p in m_nan.parameters():
            self.assertTrue(bool(torch.isfinite(p).all()), "NaN leaked into model parameters!")

        # 3. Layer-3 Catastrophic 4*target_kl Rollback: exact 0.00e+00 theta_0 restoration!
        m_rb = _make_tiny_arkos22().to(dev)
        opt_rb, _ = build_arkos22_ppo_optimizer(m_rb, lr=1e-3, fused_adam=False, device=dev)
        snap_before = {k: v.detach().clone() for k, v in m_rb.named_parameters()}
        buf_rb = _prep_buf(m_rb, old_logp_shift=1.5)  # Forces huge approx_kl >> 4 * 0.03
        st_rb = ppo_update_v21(
            m_rb, opt_rb, buf_rb, np.random.default_rng(3),
            epochs=1, minibatch_size=4, target_kl=0.03, use_bf16=False,
        )
        self.assertEqual(st_rb["kl_abort"], 1.0)
        self.assertEqual(st_rb["kl_stopped"], 1.0)
        for k, p in m_rb.named_parameters():
            self.assertEqual(float((p - snap_before[k]).abs().max().item()), 0.0, f"Rollback failed on {k}!")

        # 4. Layer-2 Windowed 1.5*target_kl Early Stop (without Layer-3 rollback)
        m_es = _make_tiny_arkos22().to(dev)
        opt_es, _ = build_arkos22_ppo_optimizer(m_es, lr=1e-3, fused_adam=False, device=dev)
        buf_es = _prep_buf(m_es, old_logp_shift=0.35)  # approx_kl ~ 0.07: > 1.5*0.03=0.045, < 4*0.03=0.12
        st_es = ppo_update_v21(
            m_es, opt_es, buf_es, np.random.default_rng(4),
            epochs=2, minibatch_size=4, target_kl=0.03, kl_check_every=1, use_bf16=False,
        )
        self.assertEqual(st_es["kl_abort"], 0.0)
        self.assertEqual(st_es["kl_stopped"], 1.0)
        self.assertEqual(st_es["grad_steps"], 1.0)

    def test_rollout_graph_dispatch_no_silent_swallow_and_reverse_compat(self) -> None:
        dev = torch.device("cpu")
        model = _make_tiny_arkos22().to(dev).eval()
        raw_v21 = _encode_real_v21_states(n_states=4, seed_base=20367300)
        buf = V21GpuRolloutBuffer(max_steps=8, device=dev, privileged=True, l_store=32, opt_cap=2048)
        _, _, gpu_v = buf.stage_v21_slab(raw_v21)

        # 1. CPU rollout graph builder cleanly disables graph without silent exception
        runner_cpu, allow_rocm = build_arkos22_rollout_graph_runner(
            model, device=dev, use_bf16=False, mode="auto"
        )
        self.assertIsNone(runner_cpu)
        self.assertFalse(allow_rocm)

        # 2. Explicit mode="on" on CUDA MUST NOT silently swallow init errors!
        class _BrokenRunner:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("injected graph init failure")

        with mock.patch("python.search.cuda_graph_arkos22.Arkos22GraphRunner", _BrokenRunner):
            with self.assertRaises(RuntimeError):
                build_arkos22_rollout_graph_runner(
                    model, device=torch.device("cuda"), use_bf16=True, mode="on"
                )

        # 3. _eval_learner_act_v21 dispatches to forward_rollout_v21 cleanly (tuple & dict forms)
        calls: list[dict[str, Any]] = []

        class _StubGraphRunner:
            capture_value_graph = True

            def forward_rollout_v21(
                self,
                batch: dict[str, Any],
                *,
                pack_len: int | None = None,
                value_head: str = "rl",
                need_value: bool = True,
                device: torch.device | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                calls.append({"pack_len": pack_len, "value_head": value_head, "need_value": need_value})
                with torch.no_grad():
                    if need_value and "priv_slab" in batch:
                        o = model.forward_joint_pqv(batch, pack_len=pack_len, value_head=value_head)
                        return o["logp"].float(), o["v_win"].float(), o["v_mgn"].float()
                    o = model.forward_policy_only(batch, pack_len=pack_len)
                    return o["logp"].float(), None, None

            def stats(self) -> dict[str, Any]:
                return {"hits": len(calls), "fallbacks": 0, "graph_hits": len(calls), "eager_fallbacks": 0}

        stub = _StubGraphRunner()
        lp_g, vw_g, vm_g = PipelinedV21PpoCollector._eval_learner_act_v21(
            model, gpu_v, use_bf16=False, device=dev, rollout_graph_runner=stub, value_head="rl", need_value=True
        )
        lp_e, vw_e, vm_e = PipelinedV21PpoCollector._eval_learner_act_v21(
            model, gpu_v, use_bf16=False, device=dev, rollout_graph_runner=None, value_head="rl", need_value=True
        )
        self.assertTrue(torch.equal(lp_g, lp_e))
        self.assertTrue(torch.equal(vw_g, vw_e))
        self.assertTrue(torch.equal(vm_g, vm_e))

        lp_p, vw_p, vm_p = PipelinedV21PpoCollector._eval_learner_act_v21(
            model, gpu_v, use_bf16=False, device=dev, rollout_graph_runner=stub, value_head="rl", need_value=False
        )
        self.assertIsNone(vw_p)
        self.assertIsNone(vm_p)
        self.assertEqual(len(calls), 2)
        self.assertEqual(read_graph_runner_stats(stub), (2, 0))

        class _StubOppPool:
            def graph_stats(self) -> dict[str, Any]:
                return {"hits": 19, "fallbacks": 0, "graph_hits": 19, "eager_fallbacks": 0}

        self.assertEqual(read_opp_pool_graph_stats(_StubOppPool()), (19, 0))
        self.assertEqual(read_opp_pool_graph_stats(None), (0, 0))

        # 4. Reverse compat: num_pools=1 disables async_overlap cleanly & legacy PipelinedPpoCollector untouched
        col1 = PipelinedV21PpoCollector(
            envs_per_pool=4,
            base_seed=20367350,
            num_threads=1,
            device=dev,
            num_pools=1,
            map_pool=["map0"],
            async_overlap=True,
        )
        self.assertFalse(col1.async_overlap)
        self.assertIsNone(col1._step_executor)
        col1.close()
        self.assertIn("rollout_graph_runner", inspect.signature(PipelinedPpoCollector.collect_rollout).parameters)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU hook runs post-merge on RX 9070 / A100")
    def test_gpu_hook_inplace_optimizer_step_propagates_through_graph_zero_fallbacks(self) -> None:
        from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

        dev = torch.device("cuda")
        is_rocm = bool(getattr(torch.version, "hip", None))
        torch.manual_seed(321)
        model = _make_tiny_arkos22().to(dev).eval()
        runner = Arkos22GraphRunner(model, use_bf16=True, allow_rocm=is_rocm, capture_value_graph=True)
        self.assertTrue(hasattr(runner, "forward_rollout_v21"))

        raw_v21 = _encode_real_v21_states(n_states=8, seed_base=20367400)
        buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=32, opt_cap=2048)
        _, _, gpu_v = buf.stage_v21_slab(raw_v21)

        lp_before, vw_before, _ = runner.forward_rollout_v21(
            gpu_v, pack_len=gpu_v["pack_len"], value_head="rl", need_value=True, device=dev
        )
        lp_before = lp_before.detach().clone()
        vw_before = vw_before.detach().clone()

        # In-place weight mutation via real optimizer.step() (NO graph recapture!)
        model.train()
        opt, _ = build_arkos22_ppo_optimizer(model, lr=5e-2, fused_adam=False, device=dev)
        out_tr = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
        loss = out_tr["logp"].pow(2).mean() + out_tr["v_win"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.eval()

        lp_after, vw_after, _ = runner.forward_rollout_v21(
            gpu_v, pack_len=gpu_v["pack_len"], value_head="rl", need_value=True, device=dev
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            eager_after = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")

        self.assertGreater(float((lp_after - lp_before).abs().max().item()), 1e-4)
        self.assertLess(float((lp_after - eager_after["logp"].float()).abs().max().item()), 2e-2)
        self.assertLess(float((vw_after - eager_after["v_win"].float()).abs().max().item()), 2e-2)
        st = runner.stats()
        self.assertEqual(int(st["fallbacks"]), 0, f"Expected 0 graph fallbacks, got {st}")
        self.assertGreaterEqual(int(st["hits"]), 2)

    def test_arkos22_policy_metrics_route1_b2_parity_and_backward_compat(self) -> None:
        """Bidirectional proof of Bug #1 fix: Route-1 B2 exact 0.5*Var, act_build 0.15/0.05 & UOW zero-bias."""
        from arknova.rl import encode
        from python.ppo.train_ppo import compute_arkos22_policy_metrics
        from python.ppo.model_ppo import log_probabilities

        dev = torch.device("cpu")
        torch.manual_seed(77)

        # 1. Backward-compatible 5-arg call (`batch=None`): exact per-row shift-invariant 0.5*Var, 0.0 on K=1
        raw = torch.tensor([2.5, -1.5, 0.5, 4.0, 9.0, 1.0, -3.0], dtype=torch.float32, requires_grad=True)
        owner = torch.tensor([0, 0, 0, 1, 2, 2, 2], dtype=torch.long)
        counts = torch.tensor([3, 1, 3], dtype=torch.long)
        logp = log_probabilities(raw, owner, 3)
        ent0, lz0, lz0_m = compute_arkos22_policy_metrics(logp, raw, owner, counts, 3)
        self.assertEqual(tuple(ent0.shape), (3,))
        self.assertAlmostEqual(float(ent0[1].item()), 0.0, places=6)
        # Verify exact analytical 0.5 * Var per row: row0=[2.5,-1.5,0.5] var=8/3 -> 0.5*var=4/3; row1=0; row2=[9,1,-3] var=24.6667
        exp_z0 = 0.5 * torch.var(raw[0:3], unbiased=False)
        exp_z2 = 0.5 * torch.var(raw[4:7], unbiased=False)
        self.assertAlmostEqual(float(lz0.item()), float(((exp_z0 + exp_z2) / 3.0).item()), places=5)
        self.assertAlmostEqual(float(lz0_m.item()), float(lz0.item()), places=5)

        # Shift invariance under extreme per-row shifts (+1000 on row 0, -500 on row 2)
        shift = torch.tensor([1000.0, 1000.0, 1000.0, 42.0, -500.0, -500.0, -500.0], dtype=torch.float32)
        raw_sh = (raw.detach() + shift).requires_grad_(True)
        logp_sh = log_probabilities(raw_sh, owner, 3)
        _, lz_sh, _ = compute_arkos22_policy_metrics(logp_sh, raw_sh, owner, counts, 3)
        self.assertAlmostEqual(float(lz_sh.item()), float(lz0.item()), places=4)

        # 2. Full Route-1 B2 mode on mixed batch:
        #    Row 0: `act_build` with 48 wide options across 2 buckets (bucket 1 has 46 placements, bucket 2 has 2)
        #    Row 1: `upgrade_or_worker` with 4 upgrade options + 1 worker option
        #    Row 2: single-option frame (`K=1`)
        model = _make_tiny_arkos22().to(dev).eval()
        # Use bf16 `state` on CPU to prove zero dtype mismatch with fp32 `build_cat`/`action_cat`!
        state_fp32 = torch.randn(3, model.cfg.state_dim, dtype=torch.float32, requires_grad=True)
        state_bf16 = state_fp32.to(dtype=torch.bfloat16)

        uow_id = int(encode.WORD_INDEX["upgrade_or_worker"])
        upg_id = int(encode.WORD_INDEX["upgrade"])
        wrk_id = int(encode.WORD_INDEX["worker"])

        b0_n = 48
        b1_n = 5
        b2_n = 1
        m_tot = b0_n + b1_n + b2_n
        own_m = torch.tensor([0] * b0_n + [1] * b1_n + [2] * b2_n, dtype=torch.long)
        cnt_m = torch.tensor([b0_n, b1_n, b2_n], dtype=torch.long)
        ctx_m = torch.tensor([[encode.CTX_ACT_BUILD_ID, 0], [uow_id, 0], [0, 0]], dtype=torch.int16)
        ow_m = torch.zeros((m_tot, 3), dtype=torch.int16)
        ow_m[b0_n : b0_n + 4, 0] = upg_id
        ow_m[b0_n + 4, 0] = wrk_id
        bcat_m = torch.zeros((m_tot,), dtype=torch.uint8)
        bcat_m[:46] = 1
        bcat_m[46:48] = 2

        # Sharp realistic logits on row 0 (spread ~6.0, just like trained Arkos22ESNet!)
        raw_m_init = torch.linspace(-5.0, 4.0, m_tot, dtype=torch.float32)
        raw_m_init[b0_n : b0_n + 5] = torch.tensor([0.8, 0.6, 0.4, 0.2, 1.0], dtype=torch.float32)
        raw_m = raw_m_init.clone().requires_grad_(True)
        # Hierarchical logp matching Arkos22ESNet
        b_grp = own_m * 13 + bcat_m.long()
        b_intra = log_probabilities(raw_m, b_grp, 3 * 13)
        b_pres = torch.zeros(3 * 13, dtype=torch.bool).index_fill(0, b_grp, True).view(3, 13)
        b_cat_lp = torch.nn.functional.log_softmax(model.build_cat(state_fp32).float().masked_fill(~b_pres, -1e30), dim=1)
        lp_13 = b_cat_lp.view(-1).index_select(0, b_grp) + b_intra
        lp_flat = log_probabilities(raw_m, own_m, 3)
        lp_m = torch.where(own_m == 0, lp_13, lp_flat)

        synth_batch = {"context": ctx_m, "option_words": ow_m, "option_build_cat": bcat_m, "counts": cnt_m}
        ent_b2, lz_b2, _ = compute_arkos22_policy_metrics(
            lp_m,
            raw_m,
            own_m,
            cnt_m,
            3,
            batch=synth_batch,
            model=model,
            state=state_bf16,
            build_ent_scale=0.15,
            decouple_build_cat=True,
            intra_logit_z_weight=0.05,
            decouple_uow_ent=True,
        )
        ent_flat_scale, _, _ = compute_arkos22_policy_metrics(
            lp_m,
            raw_m,
            own_m,
            cnt_m,
            3,
            batch=synth_batch,
            model=model,
            state=state_bf16,
            build_ent_scale=1.0,
            decouple_build_cat=True,
            intra_logit_z_weight=0.05,
            decouple_uow_ent=False,
        )
        # `build_ent_scale=0.15` strictly reduces wide `act_build` entropy vs `1.0`
        self.assertLess(float(ent_b2[0].item()), float(ent_flat_scale[0].item()) * 0.5)
        self.assertAlmostEqual(float(ent_b2[2].item()), 0.0, places=6)

        # Old buggy `(LSE(raw - mean) - log K)^2` on row 0 is >=10x larger than Route-1 B2 `z_build + 0.05*z_raw`!
        r0 = raw_m[:b0_n].detach()
        old_lse_sq = float((torch.logsumexp(r0 - r0.mean(), dim=0) - math.log(b0_n)).pow(2).item())
        self.assertGreater(old_lse_sq, float(lz_b2.item()) * 10.0)

        # UOW zero-worker-bias test: `d(ent_b2[1]) / d(raw_worker)` MUST equal pure `d(H_2(q_u))/d(raw_worker)`
        # (ZERO spurious `-q_u * H_u_cond` pull toward 4-option Upgrade over 1-option Worker!).
        raw_uow = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.5], dtype=torch.float32, requires_grad=True)
        own_u = torch.zeros(5, dtype=torch.long)
        cnt_u = torch.tensor([5], dtype=torch.long)
        lp_u = log_probabilities(raw_uow, own_u, 1)
        u_batch = {
            "context": torch.tensor([[uow_id, 0]], dtype=torch.int16),
            "option_words": torch.tensor([[upg_id, 0, 0]] * 4 + [[wrk_id, 0, 0]], dtype=torch.int16),
            "option_build_cat": torch.zeros(5, dtype=torch.uint8),
            "counts": cnt_u,
        }
        ent_u_dec, _, _ = compute_arkos22_policy_metrics(
            lp_u, raw_uow, own_u, cnt_u, 1, batch=u_batch, decouple_uow_ent=True
        )
        g_dec = torch.autograd.grad(ent_u_dec[0], raw_uow, retain_graph=True)[0]
        ent_u_flat, _, _ = compute_arkos22_policy_metrics(
            lp_u, raw_uow, own_u, cnt_u, 1, batch=u_batch, decouple_uow_ent=False
        )
        g_flat = torch.autograd.grad(ent_u_flat[0], raw_uow)[0]
        # With q_u = sum(p_upg) > 0.5, binary entropy H_2(q_u) pushes UP on worker logit (g_dec[4] > 0),
        # whereas flat entropy pushes DOWN on worker logit (or far less positively) because Upgrade has 4x options!
        self.assertGreater(float(g_dec[4].item()), 0.0)
        self.assertGreater(float(g_dec[4].item()), float(g_flat[4].item()) + 0.05)

        # Full backward finiteness across mixed batch (incl. K=1, bf16 state, non-UOW rows)
        loss_chk = -ent_b2.mean() + lz_b2
        loss_chk.backward()
        self.assertTrue(torch.isfinite(raw_m.grad).all())
        self.assertTrue(torch.isfinite(state_fp32.grad).all())

    def test_arkos22_post_unfreeze_lr_warmup_and_vgs_ramp(self) -> None:
        """Bidirectional proof of Bug #2 fix: re-armed post-unfreeze pol_lr warmup + smooth vgs ramp."""
        from python.ppo.train_ppo import compute_arkos22_lr_and_vgs

        kw = dict(
            lr_max=1.2e-5,
            lr_min=3.0e-6,
            warmup_updates=32,
            schedule_decisions=320_000_000,
            decay_start_frac=0.50,
            native_vgs=0.08,
            vgs_ramp_m=5.0,
        )
        # 1. During 0..20M Critic-Only Warmup: pol_lr == 0.0, eff_vgs == 0.0, val_lr > 0
        v_w, p_w, g_w = compute_arkos22_lr_and_vgs(
            total_dec=10_000_000,
            update_idx=80,
            in_critic_warmup=True,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=0,
            pol_unfreeze_dec=0,
            **kw,
        )
        self.assertAlmostEqual(v_w, 1.2e-5, places=10)
        self.assertEqual(p_w, 0.0)
        self.assertEqual(g_w, 0.0)

        # 2. Exact unfreeze update u=155 @ 20M: pol_lr MUST start at lr_max / 32 (NOT jump to lr_max!) & vgs==0.0
        v_0, p_0, g_0 = compute_arkos22_lr_and_vgs(
            total_dec=20_000_000,
            update_idx=155,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        self.assertAlmostEqual(p_0, 1.2e-5 / 32.0, places=12)
        self.assertEqual(g_0, 0.0)
        self.assertAlmostEqual(v_0, 1.2e-5, places=10)

        # 3. Mid-warmup (u=155+15, dec=22.5M -> 50% of 5M vgs ramp, 16/32 of pol_lr warmup)
        _, p_mid, g_mid = compute_arkos22_lr_and_vgs(
            total_dec=22_500_000,
            update_idx=170,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        self.assertAlmostEqual(p_mid, 1.2e-5 * 16.0 / 32.0, places=12)
        self.assertAlmostEqual(g_mid, 0.04, places=8)

        # 4. End of warmup + vgs ramp complete (u=155+31, dec=25M)
        _, p_top, g_top = compute_arkos22_lr_and_vgs(
            total_dec=25_000_000,
            update_idx=186,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        self.assertAlmostEqual(p_top, 1.2e-5, places=12)
        self.assertAlmostEqual(g_top, 0.08, places=8)

        # 5. Cosine decay over second half of 300M post-unfreeze leg (170M -> 320M)
        _, p_170, _ = compute_arkos22_lr_and_vgs(
            total_dec=170_000_000,
            update_idx=1300,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        _, p_245, _ = compute_arkos22_lr_and_vgs(
            total_dec=245_000_000,
            update_idx=1900,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        _, p_end, _ = compute_arkos22_lr_and_vgs(
            total_dec=320_000_000,
            update_idx=2500,
            in_critic_warmup=False,
            had_critic_warmup=True,
            pol_unfreeze_update_idx=155,
            pol_unfreeze_dec=20_000_000,
            **kw,
        )
        self.assertAlmostEqual(p_170, 1.2e-5, places=12)
        self.assertAlmostEqual(p_245, 0.5 * (1.2e-5 + 3.0e-6), places=11)
        self.assertAlmostEqual(p_end, 3.0e-6, places=12)

        # 6. Optional init_pol_lr_mult scaling + reverse check (had_critic_warmup=False -> immediate native_vgs)
        _, p_scaled, g_imm = compute_arkos22_lr_and_vgs(
            total_dec=0,
            update_idx=0,
            in_critic_warmup=False,
            had_critic_warmup=False,
            pol_unfreeze_update_idx=0,
            pol_unfreeze_dec=0,
            init_pol_lr_mult=0.25,
            init_pol_warmup_m=10.0,
            **kw,
        )
        self.assertAlmostEqual(p_scaled, (1.2e-5 / 32.0) * 0.25, places=12)
        self.assertAlmostEqual(g_imm, 0.08, places=8)

    def test_v21_coexisting_pfsp_and_ext_scheduler_live_rollout_and_resume(self) -> None:
        """Bidirectional proof of Route-1 PFSP (opp_id=1) + annealed external (opp_id>=2) coexistence."""
        from python.ppo.buffers import StratifiedPFSPLeague
        from python.ppo.three_gen_opponents import ThreeGenOpponentPool
        from python.ppo.train_ppo import (
            V21MixedOpponentScheduler,
            export_league_meta,
            refresh_v21_pfsp_opponent,
            restore_league_meta,
        )

        # 1. Exact schedule math: 20M gate, coexistence (opp_id=1 NEVER overwritten!), 180M->280M linear anneal
        sched = V21MixedOpponentScheduler(
            pfsp_frac=0.15,
            pfsp_start_decisions=20_000_000,
            ext_labels=["ema_55b", "ema_45b", "ema_30b", "t_bu"],
            ext_fracs=[0.08, 0.04, 0.04, 0.04],
            ext_start_decisions=20_000_000,
            ext_anneal_start_m=180.0,
            ext_anneal_end_m=280.0,
            ext_retire_wr=0.65,
            ext_retire_min_games=4,
        )
        self.assertEqual(sched.compute_active_groups(19_999_999, league_size=3), [])
        g_20m = sched.compute_active_groups(20_000_000, league_size=1)
        self.assertEqual(g_20m, [(1, 0.15), (2, 0.08), (3, 0.04), (4, 0.04), (5, 0.04)])
        # Reverse check: league_size=0 disables PFSP while keeping external active
        self.assertEqual(
            sched.compute_active_groups(20_000_000, league_size=0),
            [(2, 0.08), (3, 0.04), (4, 0.04), (5, 0.04)],
        )
        # Mid-anneal @ 230M: external halved, PFSP untouched at 0.15
        g_230m = sched.compute_active_groups(230_000_000, league_size=5)
        self.assertEqual(g_230m[0], (1, 0.15))
        self.assertAlmostEqual(g_230m[1][1], 0.04, places=6)
        self.assertAlmostEqual(g_230m[2][1], 0.02, places=6)
        # Post-anneal @ 280M: external retired cleanly to 0, PFSP stays active
        self.assertEqual(sched.compute_active_groups(280_000_000, league_size=5), [(1, 0.15)])

        # 2. Live 3-gen ThreeGenOpponentPool + StratifiedPFSPLeague + PipelinedV21PpoCollector rollout
        dev = torch.device("cpu")
        torch.manual_seed(404)
        learner = _make_tiny_arkos22().to(dev).eval()
        ema_m = copy.deepcopy(learner).eval()
        pfsp_shell = copy.deepcopy(ema_m).eval()
        ext_v20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        ext_v18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()

        league = StratifiedPFSPLeague(recent_cap=4, milestone_cap=4, pfsp_power=2.0, seed=77)
        s1_id = league.add_ema_snapshot(ema_m, 20_000_000, milestone=True)
        with torch.no_grad():
            ema_m.pol_in.weight.add_(0.25)
        s2_id = league.add_ema_snapshot(ema_m, 22_000_000, milestone=False)
        self.assertEqual(league.size, 2)
        s1 = league.milestones[0]
        s2 = league.recent[0]
        self.assertEqual(s1.snap_id, s1_id)
        self.assertEqual(s2.snap_id, s2_id)

        opp_pool = ThreeGenOpponentPool(
            device=dev,
            bf16=False,
            fast_inference=True,
            use_cuda_graph=False,
            enable_fast_inference_on_cpu=True,
        )
        opp_pool.register_model(1, pfsp_shell, name="pfsp_v21", expected_version=21)
        opp_pool.register_model(2, ext_v20, name="ext_v20", expected_version=20)
        opp_pool.register_model(3, ext_v18, name="ext_v18", expected_version=18)

        # Rotate PFSP into opp_id=1 -> verifies weight update AND fast_inference cache parity!
        w_before = opp_pool.opponents[1].model.pol_in.weight.detach().clone()
        # Force sampling s2 by giving s1 high EWMA win rate so PFSP strongly prefers s2
        league.record_vs_snap(s1_id, 9.0, 10)
        league.record_vs_snap(s2_id, 1.0, 10)
        chosen = None
        for _ in range(8):
            chosen = refresh_v21_pfsp_opponent(opp_pool, league, dev)
            if chosen is not None and chosen.snap_id == s2_id:
                break
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.snap_id, s2_id)
        self.assertGreater(float((opp_pool.opponents[1].model.pol_in.weight - w_before).abs().max().item()), 0.1)
        self.assertTrue(opp_pool.opponents[1].fast_inference_enabled)

        col = PipelinedV21PpoCollector(
            envs_per_pool=12,
            base_seed=20367600,
            num_threads=2,
            device=dev,
            pool_fraction=0.50,
            init_pool_active=True,
            num_pools=2,
            map_pool=["map0"],
            async_overlap=True,
        )
        try:
            col.sync_opp_pool(opp_pool)
            col.set_opp_snap_id(1, 1)
            col.set_group_fractions([(1, 0.25), (2, 0.25), (3, 0.25)], immediate=True)
            # Verify all 3 opponent IDs (PFSP=1, v20=2, v18=3) are live in Rust opp_groups!
            seen_oids = {int(g["opp_id"]) for p_st in col.states for g in p_st[1]}
            buf = V21GpuRolloutBuffer(max_steps=512, device=dev, privileged=True, l_store=48, opt_cap=8192)
            r_stats = col.collect_rollout(buf, learner, opp_pool, horizon=4, use_bf16=False)
            seen_oids |= {int(g["opp_id"]) for p_st in col.states for g in p_st[1]}
            self.assertGreater(int(r_stats["n_decisions"]), 0)
            self.assertIn(1, seen_oids)
            self.assertTrue({2, 3}.issubset(seen_oids), f"Expected opp_ids 1,2,3 live; saw {seen_oids}")
        finally:
            col.close()

        # 3. Exact opp_snap_id audit attribution (survives rotations!), WR retirement, and resume round-trip
        gen_to_snap = {1: s1.snap_id, 2: s2.snap_id}
        fake_audits = [
            # Self-play & truncated & RGSC restart MUST be ignored!
            {"is_selfplay": True, "truncated": False, "is_rgsc_restart": False, "opp_id": 1, "opp_snap_id": 1, "learner_seat": 0, "winners": [0]},
            {"is_selfplay": False, "truncated": True, "is_rgsc_restart": False, "opp_id": 1, "opp_snap_id": 1, "learner_seat": 0, "winners": [0]},
            {"is_selfplay": False, "truncated": False, "is_rgsc_restart": True, "opp_id": 1, "opp_snap_id": 1, "learner_seat": 0, "winners": [0]},
            # Valid PFSP game from earlier rotation gen=1 -> credits s1 (NOT s2!)
            {"is_selfplay": False, "truncated": False, "is_rgsc_restart": False, "opp_id": 1, "opp_snap_id": 1, "learner_seat": 0, "winners": [1]},
            # 4 wins vs opp_id=2 -> triggers auto-retirement (4/4 = 1.0 >= 0.65)!
            *[{"is_selfplay": False, "truncated": False, "is_rgsc_restart": False, "opp_id": 2, "opp_snap_id": 0, "learner_seat": 0, "winners": [0]} for _ in range(4)],
        ]
        s1_games_before = s1.games_played
        s2_games_before = s2.games_played
        ret_msgs = sched.record_audits(fake_audits, league, pfsp_rot_gen=2, gen_to_snap=gen_to_snap)
        self.assertEqual(s1.games_played, s1_games_before + 1)
        self.assertEqual(s2.games_played, s2_games_before)
        self.assertEqual(len(ret_msgs), 1)
        self.assertTrue(sched.ext_retired[2])
        self.assertNotIn(2, [oid for oid, _ in sched.compute_active_groups(50_000_000, league_size=2)])

        # State-dict & league meta round-trip
        sd = sched.state_dict()
        lmeta = export_league_meta(league)
        sched2 = V21MixedOpponentScheduler(
            pfsp_frac=0.15,
            pfsp_start_decisions=20_000_000,
            ext_labels=["ema_55b", "ema_45b", "ema_30b", "t_bu"],
            ext_fracs=[0.08, 0.04, 0.04, 0.04],
            ext_start_decisions=20_000_000,
            ext_anneal_start_m=180.0,
            ext_anneal_end_m=280.0,
            ext_retire_wr=0.65,
            ext_retire_min_games=4,
        )
        sched2.load_state_dict(sd)
        self.assertTrue(sched2.ext_retired[2])
        self.assertEqual(sched2.total_games[2], 4)
        self.assertEqual(sched2.total_games[1], 1)

        league2 = StratifiedPFSPLeague(recent_cap=4, milestone_cap=4, seed=77)
        league2.add_ema_snapshot(ema_m, 20_000_000, milestone=True)
        n_rest = restore_league_meta(league2, lmeta)
        self.assertEqual(n_rest, 1)
        self.assertEqual(league2.milestones[0].games_played, s1.games_played)

    def test_ppo_update_v21_clutch_turn_weighting_and_max_raw_logit(self) -> None:
        """Bidirectional proof of clutch_turn_weighting + max_raw_logit telemetry in ppo_update_v21."""
        dev = torch.device("cpu")
        torch.manual_seed(505)
        raw_v21 = _encode_real_v21_states(n_states=8, seed_base=20367650)

        def _run_one(
            clutch_on: bool,
            turns_np: np.ndarray,
            *,
            freeze_pol: bool = False,
            ctx0_override: list[int] | None = None,
        ):
            torch.manual_seed(505)
            model = _make_tiny_arkos22().to(dev)
            opt, _ = build_arkos22_ppo_optimizer(model, lr=2e-3, fused_adam=False, device=dev)
            buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=48, opt_cap=4096)
            s0, s1, view = buf.stage_v21_slab(raw_v21)
            n = s1 - s0
            if ctx0_override is not None:
                buf.int_i16_slab[s0:s1, 0] = torch.tensor(ctx0_override, dtype=torch.int16, device=dev)
            with torch.no_grad():
                out0 = model.forward_joint_pqv(view, pack_len=view["pack_len"], value_head="rl")
                off0 = view["counts"].long().cumsum(0) - view["counts"].long()
                buf.old_logp[s0:s1].copy_(out0["logp"].index_select(0, off0))
            buf.record_step_meta_cpu(
                s0,
                s1,
                chosen_local_np=np.zeros(n, dtype=np.int32),
                v_win_np=out0["v_win"].numpy(),
                v_mgn_np=out0["v_mgn"].numpy(),
                slot_id_np=np.arange(n, dtype=np.int32),
                episode_id_np=np.arange(1, 1 + n, dtype=np.uint64),
                actor_np=np.zeros(n, dtype=np.uint8),
                is_turn_np=np.ones(n, dtype=np.uint8),
                crossed_opp_np=np.zeros(n, dtype=np.uint8),
                turn_number_np=turns_np,
            )
            buf.set_gae_targets(
                adv=np.array([-1.5, -0.8, -0.4, -0.1, 0.2, 0.6, 1.1, 1.8], dtype=np.float32),
                ret_win=np.linspace(-0.7, 0.7, n, dtype=np.float32),
                ret_mgn=np.linspace(-15.0, 15.0, n, dtype=np.float32),
                td_valid=np.ones(n, dtype=np.float32),
            )
            st = ppo_update_v21(
                model,
                opt,
                buf,
                np.random.default_rng(19),
                epochs=1,
                minibatch_size=8,
                use_bf16=False,
                freeze_policy=freeze_pol,
                clutch_turn_weighting=clutch_on,
                clutch_high_turn=25,
            )
            return model, st

        # Mixed tiers: rows 0..3 routine sub-step (ctx0=0, combined turn=4 -> w_sub=0.85),
        # rows 4..7 endgame (combined turn=56 -> per-player=28 >= 25 -> w_high=1.60)!
        mixed_turns = np.array([4, 4, 4, 4, 56, 56, 56, 56], dtype=np.int16)
        mixed_ctx0 = [0, 0, 0, 0, 0, 0, 0, 0]
        m_off, st_off = _run_one(False, mixed_turns, ctx0_override=mixed_ctx0)
        m_on, st_on = _run_one(True, mixed_turns, ctx0_override=mixed_ctx0)
        self.assertEqual(st_off["nan_skips"], 0.0)
        self.assertEqual(st_on["nan_skips"], 0.0)
        self.assertGreater(st_off["max_raw_logit"], 0.0)
        self.assertGreater(st_on["max_raw_logit"], 0.0)
        self.assertGreater(abs(st_on["loss_pol"] - st_off["loss_pol"]), 0.05)
        w_diff = float((m_on.pol_tail[-1].weight - m_off.pol_tail[-1].weight).abs().max().item())
        self.assertGreater(w_diff, 1e-5, "clutch_turn_weighting=True must change gradient weights on mixed-tier turns!")

        # Reverse test: all-high turns (all combined turn=56 -> all High tier -> weights identically 1.0 -> exact match!)
        uniform_turns = np.full(8, 56, dtype=np.int16)
        m_u_off, st_u_off = _run_one(False, uniform_turns, ctx0_override=mixed_ctx0)
        m_u_on, st_u_on = _run_one(True, uniform_turns, ctx0_override=mixed_ctx0)
        self.assertAlmostEqual(st_u_on["loss_pol"], st_u_off["loss_pol"], places=6)
        u_diff = float((m_u_on.pol_tail[-1].weight - m_u_off.pol_tail[-1].weight).abs().max().item())
        self.assertLess(u_diff, 1e-6, f"Uniform-tier clutch weighting must equal unweighted (diff={u_diff})")

        # Critic warmup (`freeze_policy=True`): max_raw_logit cleanly 0.0
        _, st_warm = _run_one(True, mixed_turns, freeze_pol=True, ctx0_override=mixed_ctx0)
        self.assertEqual(st_warm["max_raw_logit"], 0.0)

    def test_v21_aux_boot_sigmoid_and_inc_aux_boot_live_rollout(self) -> None:
        """Bidirectional proof of aux_boot_weight=0.25 sigmoid fix, single-pass EMA target & inc_aux_boot=0.25."""
        dev = torch.device("cpu")
        torch.manual_seed(606)
        model = _make_tiny_arkos22().to(dev)
        ema_net = copy.deepcopy(model).eval()
        # Force deterministic extreme raw logits on aux_binary: col 0 = -10.0, col 1 = 0.0, col 2 = +10.0!
        # Without sigmoid, raw logit 0.0 would clip to 0.0 (WRONG); with sigmoid, sigmoid(0.0) == 0.5000!
        with torch.no_grad():
            ab_last = ema_net.aux_binary[-1]
            ab_last.weight.zero_()
            ab_last.bias.zero_()
            ab_last.bias[0] = -10.0
            ab_last.bias[1] = 0.0
            ab_last.bias[2] = 10.0
            # Keep seat-swap symmetry columns (5..9, 13..15) matching 0..2 so seat perspective is transparent
            ab_last.bias[5] = -10.0
            ab_last.bias[6] = 0.0
            ab_last.bias[7] = 10.0

        ema_val_calls = 0
        orig_fwd_val = ema_net.forward_value_only

        def _counted_fwd_val(*a: Any, **kw: Any):
            nonlocal ema_val_calls
            ema_val_calls += 1
            return orig_fwd_val(*a, **kw)

        ema_net.forward_value_only = _counted_fwd_val  # type: ignore[method-assign]

        col = PipelinedV21PpoCollector(
            envs_per_pool=4,
            base_seed=20367700,
            num_threads=1,
            device=dev,
            num_pools=2,
            map_pool=["map0"],
            collect_inc_aux=True,
            async_overlap=True,
        )
        try:
            buf = V21GpuRolloutBuffer(max_steps=256, device=dev, privileged=True, l_store=48, opt_cap=8192, collect_inc_aux=True)
            r_stats = col.collect_rollout(
                buf,
                model,
                None,
                horizon=4,
                use_bf16=False,
                lam=0.985,
                collect_aux=True,
                aux_boot_weight=0.25,
                aux_target_net=ema_net,
                collect_inc_aux=True,
                inc_aux_boot_weight=0.25,
                inc_aux_target_net=ema_net,
                value_head="rl",
            )
            # Single-pass EMA bootstrap sharing: 2 pools -> EXACTLY 2 forward_value_only calls (NOT 4!)
            self.assertEqual(ema_val_calls, 2, f"Expected 2 shared EMA bootstrap calls, got {ema_val_calls}")
            self.assertGreater(float(r_stats["aux_cov"]), 0.9)
            assert buf.aux_valid_gpu is not None and buf.aux_binary_gpu is not None
            assert buf.inc_aux_targets_gpu is not None and buf.inc_aux_weights_gpu is not None

            # Verify TD-bootstrapped aux_binary targets have exact sigmoid probabilities (col1 == 0.50, col0 ~ 0, col2 ~ 1)!
            td_rows = (buf.aux_valid_gpu > 0.20) & (buf.aux_valid_gpu < 0.30)
            self.assertGreater(int(td_rows.sum().item()), 0)
            ab_td = buf.aux_binary_gpu[td_rows]
            self.assertTrue(torch.isfinite(ab_td).all())
            self.assertGreaterEqual(float(ab_td.min().item()), 0.0)
            self.assertLessEqual(float(ab_td.max().item()), 1.0)
            self.assertAlmostEqual(float(ab_td[:, 1].mean().item()), 0.5, places=4)
            self.assertLess(float(ab_td[:, 0].mean().item()), 1e-3)
            self.assertGreater(float(ab_td[:, 2].mean().item()), 0.999)

            # Verify inc_aux TD bootstrap targets & weights are active and finite
            self.assertTrue(torch.isfinite(buf.inc_aux_targets_gpu).all())
            self.assertGreater(float(buf.inc_aux_weights_gpu.max().item()), 0.20)

            # Verify ppo_update_v21 trains both aux_binary and aux_inc_world cleanly with finite losses
            opt, _ = build_arkos22_ppo_optimizer(model, lr=1e-3, fused_adam=False, device=dev)
            u_st = ppo_update_v21(
                model,
                opt,
                buf,
                np.random.default_rng(29),
                epochs=1,
                minibatch_size=16,
                use_bf16=False,
                aux_coef=0.02,
                inc_aux_world_coef=0.05,
            )
            self.assertEqual(u_st["nan_skips"], 0.0)
            self.assertGreater(u_st["loss_aux"], 0.0)
            self.assertGreater(u_st["loss_inc_aux"], 0.0)
        finally:
            col.close()

    def test_v21_asym_selfplay_setter_and_delayed_terminal_telemetry(self) -> None:
        """Verify set_asym_selfplay_prob live setter + delayed_patched/ignored telemetry on PipelinedV21PpoCollector."""
        dev = torch.device("cpu")
        torch.manual_seed(707)
        model = _make_tiny_arkos22().to(dev).eval()
        col = PipelinedV21PpoCollector(
            envs_per_pool=4,
            base_seed=20367750,
            num_threads=1,
            device=dev,
            num_pools=2,
            map_pool=["map0", "plana", "plan1", "plan2"],
            asym_selfplay_prob=0.0,
            asym_excluded_maps=["map0", "plana"],
            async_overlap=True,
        )
        try:
            self.assertEqual(col.asym_selfplay_prob, 0.0)
            col.set_asym_selfplay_prob(0.15)
            self.assertAlmostEqual(col.asym_selfplay_prob, 0.15, places=6)
            buf = V21GpuRolloutBuffer(max_steps=128, device=dev, privileged=True, l_store=48, opt_cap=8192)
            r_stats = col.collect_rollout(buf, model, None, horizon=2, use_bf16=False)
            self.assertIn("delayed_patched", r_stats)
            self.assertIn("delayed_ignored", r_stats)
            self.assertIsInstance(r_stats["delayed_patched"], int)
            self.assertIsInstance(r_stats["delayed_ignored"], int)
        finally:
            col.close()

    def test_distill_21_shared_teacher_opp_pool_zero_duplicate_vram(self) -> None:
        """Regression #170-1: Stage-1 DAgger shares exact teacher objects with ThreeGenOpponentPool (zero duplicate VRAM)."""
        from python.ppo.distill_21 import MultiTeacherV21Router, build_arkos22_dagger_shared_opp_pool

        dev = torch.device("cpu")
        torch.manual_seed(808)
        t_v20 = _make_tiny_ppo(enc_v20=True, collect_history=True).to(dev).eval()
        t_v18 = _make_tiny_ppo(enc_v20=False, collect_history=False).to(dev).eval()
        t_v21 = _make_tiny_arkos22().to(dev).eval()
        teachers = [t_v20, t_v18, t_v21]
        paths = ["/fake/ema_55b.pt", "/fake/ema_45b.pt", "/fake/a22_t.pt"]
        weights = [0.75, 0.15, 0.10]

        opp_pool, opp_groups = build_arkos22_dagger_shared_opp_pool(
            teachers,
            paths,
            weights,
            pool_fraction=0.25,
            device=dev,
            use_bf16=False,
            want_opp_cg=False,
            allow_rocm_cg=False,
        )
        self.assertIsNotNone(opp_pool)
        self.assertEqual(len(opp_groups), 3)
        for idx_t, t_net in enumerate(teachers, start=1):
            self.assertIs(
                opp_pool.opponents[idx_t].model,
                t_net,
                f"Teacher #{idx_t} MUST share exact object identity with opp_pool (zero duplicate VRAM!)",
            )
            self.assertAlmostEqual(opp_groups[idx_t - 1][1], 0.25 * weights[idx_t - 1], places=6)

        # Shared teachers continue serving MultiTeacherV21Router cleanly with zero regression!
        router = MultiTeacherV21Router(teachers, weights, dev)
        raw_v21 = _encode_real_v21_states(n_states=6, seed_base=20367810)
        buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=48, opt_cap=4096)
        _, _, gpu_v = buf.stage_v21_slab(raw_v21)
        ep_ids = torch.arange(1, 7, dtype=torch.int64, device=dev)
        lp, vw, vm, _ = router.forward_act_v21(gpu_v, ep_ids=ep_ids, need_value=True)
        self.assertTrue(torch.isfinite(lp).all() and torch.isfinite(vw).all() and torch.isfinite(vm).all())

        # Reverse test: pool_fraction=0.0 returns (None, []) cleanly
        p0, g0 = build_arkos22_dagger_shared_opp_pool(
            teachers, paths, weights, pool_fraction=0.0, device=dev, use_bf16=False, want_opp_cg=False, allow_rocm_cg=False
        )
        self.assertIsNone(p0)
        self.assertEqual(g0, [])

    def test_distill_21_resume_binds_optimizer_to_resumed_student_params(self) -> None:
        """Regression #170-2: Stage-1 DAgger --resume binds AdamW to resumed student.parameters() (not orphaned init!)."""
        import tempfile
        from python.ppo.distill_21 import init_arkos22_dagger_student_and_opt
        from python.ppo.model_ppo import ModelEMA
        from python.ppo.train_ppo import save_arkos22_train_ckpt

        dev = torch.device("cpu")
        torch.manual_seed(909)
        orig = _make_tiny_arkos22().to(dev)
        orig_opt, _ = build_arkos22_ppo_optimizer(orig, lr=2e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=dev)
        orig_ema = ModelEMA(orig, decay=0.995, init_updates=42)

        # Take 1 real optimizer step so AdamW state (step, exp_avg, exp_avg_sq) is populated in the checkpoint!
        raw_v21 = _encode_real_v21_states(n_states=4, seed_base=20367820)
        buf = V21GpuRolloutBuffer(max_steps=8, device=dev, privileged=True, l_store=48, opt_cap=2048)
        _, _, gpu_v = buf.stage_v21_slab(raw_v21)
        out = orig.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
        loss = out["logp"].pow(2).mean() + out["v_win"].pow(2).mean()
        orig_opt.zero_grad(set_to_none=True)
        loss.backward()
        orig_opt.step()

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "latest.pt"
            save_arkos22_train_ckpt(ck, orig, ema=orig_ema, optimizer=orig_opt, meta={"total_decisions": 12_345_678, "update": 77})
            res_student, res_ema, res_opt, use_fused, tot_dec, upd_idx = init_arkos22_dagger_student_and_opt(
                arch_preset="base",
                val_enc_grad_scale=0.08,
                ema_decay=0.995,
                lr_max=2e-4,
                weight_decay=1e-4,
                fused_adam=False,
                device=dev,
                resume_path=str(ck),
            )
            self.assertFalse(use_fused)
            self.assertEqual(tot_dec, 12_345_678)
            self.assertEqual(upd_idx, 77)
            self.assertEqual(res_ema.updates, 42)

            # Critical invariant: EVERY parameter in res_opt MUST be an exact live parameter of res_student!
            stu_param_ids = {id(p) for p in res_student.parameters() if p.requires_grad}
            opt_param_ids = {id(p) for pg in res_opt.param_groups for p in pg["params"]}
            self.assertEqual(opt_param_ids, stu_param_ids, "Optimizer param_groups MUST bind exact resumed student params!")

            # Live step mutates res_student weights (proving optimizer is NOT pointing at a discarded model!)
            w_before = res_student.pol_in.weight.detach().clone()
            out2 = res_student.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
            loss2 = out2["logp"].pow(2).mean() + out2["v_win"].pow(2).mean()
            res_opt.zero_grad(set_to_none=True)
            loss2.backward()
            res_opt.step()
            self.assertGreater(float((res_student.pol_in.weight - w_before).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
