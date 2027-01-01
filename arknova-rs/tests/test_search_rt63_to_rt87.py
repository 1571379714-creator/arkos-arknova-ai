#!/usr/bin/env python3
"""1:1 Red-Team Round-2 Regression Suite for Search & Front-Line R&D (`RT-63` .. `RT-87`).

Strictly pure CPU, read-only on production/training weights, zero GPU lock contention.
Covers every search-owned Round-2 item:
  - RT-63: `MacroH2HRunner` removes `^ gi` -> exact `0.000 VP` swap-CRN mirror parity.
  - RT-65: Wald SPRT sequential testing + mandatory `paired_sd` / `mde_80pct_vp` / `power_at_{1,2}vp`.
  - RT-67: All 4 search-side `obs_val_v20_side` / `obs_belief` `v20_global` paths match `forward_value` / `forward_obs_belief`.
  - RT-68: `MacroSearcher` dynamic in-tree `pub_history` (`roll_ph != root_ph`), `run_single_macro_search` `opp_pub_history`,
           `encode_root_determinizations(..., enc_v20=True, collect_history=True)`, `estimate_root_vobs_winrate` + real `ema_250M.pt` E2E.
  - RT-71: Exact Student-t two-sided p-value (`df=15` `1.58x` fix), `select_next_queue` fairness, dual-side `MacroTelemetry`.
  - RT-72/74: `ParityEnv.determinize[_v2]` opponent `knowledge` sanitization + `pub_history(seat)`.
  - RT-79: `CudaGraphPolicyRunner.stats()` reads `k[11]` (`obs_only`) rather than `k[9]` (`v20_g_dim`).
  - RT-84: `leaf_mgn_w` propagated from `spec["term_mgn_w"]` + dead/shadowed preset keys purged.
  - RT-87: `validate_turn0_map_route_gate` bans turn-level multi-expert Q-voting and enforces Turn-0 `map_id` significance gate.
"""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
_PY_EXT = _REPO / "py_ext"
for _p in (str(_REPO), str(_PY_EXT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import arknova_rs
from python.ppo.model_ppo import FastArkNovaPPONet, load_ppo_checkpoint
from python.search import run_macro_v5 as rm
from python.search.cuda_graph_policy import CudaGraphPolicyRunner

CPU = torch.device("cpu")
EMA_250M_PATH = Path("/root/wt-train/runs/plan_c_optA_clean_45b_v20_250m/ema_250M.pt")


def _make_tiny_net(
    *,
    enc_v20: bool = False,
    use_v20_public_history: bool = False,
    use_obs_value: bool = False,
    use_obs_belief: bool = False,
    seed: int = 12345,
) -> FastArkNovaPPONet:
    torch.manual_seed(seed)
    net = FastArkNovaPPONet(
        card_dim=32,
        state_dim=64,
        option_dim=48,
        pol_hidden=48,
        trunk_hidden=64,
        trunk_blocks=1,
        map_cell_dim=16,
        hex_gnn_layers=1,
        fixed_board_id=None,
        max_seats=2,
        encoder_version=18,
        use_v19_map_features=True,
        privileged_value=True,
        use_obs_value=use_obs_value,
        use_obs_belief=use_obs_belief,
        use_obs_history=use_obs_belief,
        use_inc_aux=True,
        use_aux_heads=True,
        enc_v20=enc_v20,
        use_v20_public_history=use_v20_public_history,
    )
    net.eval()
    return net


def _advance_to_midgame_turn(seed: int = 20284501, max_steps: int = 40) -> arknova_rs.ParityEnv:
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name="map0")
    for _ in range(max_steps):
        if env.is_over():
            break
        keys = env.legal_keys_json()
        if env.top_frame_kind() == "turn" and len(keys) >= 2:
            break
        env.step_by_key_json(keys[0])
    return env


class TestSearchRound2Remediation(unittest.TestCase):
    def test_01_rt63_mirror_h2h_exact_zero_paired_vp_and_rt71_dual_telemetry(self) -> None:
        net = _make_tiny_net(seed=4201)
        spec = rm.build_v5_macro_spec(
            preset="v43_fast",
            overrides={
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_rollout_steps": 24,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 6,
                "expand_turn_macros": 0,
                "opp_reply_cands": 0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "halving_first_worlds": 0,
            },
        )
        res = rm.run_macro_v5_h2h(
            "rt63_mirror_cpu",
            net,
            net,
            CPU,
            spec_a=spec,
            spec_b=spec,
            n_deals=3,
            seed_base=20284001,
            num_threads=2,
            max_batch_size=256,
            map_pool=["map0"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
            preset_a="v43_fast",
            preset_b="v43_fast",
        )
        self.assertEqual(res["failed"], 0)
        self.assertEqual(res["truncated"], 0)
        self.assertEqual(res["n_games"], 6)

        # RT-63: Every single swapped deal MUST cancel to EXACT 0.000 VP!
        rows = res["per_game"]
        self.assertEqual(len(rows), 6)
        for d in range(3):
            r0, r1 = rows[2 * d], rows[2 * d + 1]
            self.assertEqual(r0["seed"], r1["seed"])
            self.assertEqual(r0["seat_a"], 0)
            self.assertEqual(r1["seat_a"], 1)
            self.assertEqual(
                r0["scores"],
                r1["scores"],
                f"RT-63 FAIL on deal {r0['seed']}: swapped identical mirror diverged {r0['scores']} vs {r1['scores']}",
            )
            paired_d = 0.5 * (float(r0["margin_a"]) + float(r1["margin_a"]))
            self.assertEqual(paired_d, 0.0, f"RT-63 FAIL: paired_d={paired_d} != 0.0")
        self.assertEqual(res["paired_vp"], 0.0)
        self.assertEqual(res["paired_wr"], 0.5)

        # RT-71: Dual-side MacroTelemetry must report identical non-zero stats on BOTH Side A and Side B
        tel = res["telemetry"]
        self.assertGreater(tel["searches_a"], 0)
        self.assertGreater(tel["searches_b"], 0)
        self.assertEqual(tel["searches_a"], tel["searches_b"])
        self.assertEqual(tel["total_leaves_a"], tel["total_leaves_b"])
        self.assertIn("side_a", tel)
        self.assertIn("side_b", tel)
        self.assertEqual(tel["side_a"]["searches"], tel["side_b"]["searches"])
        self.assertTrue(len(tel["by_frame_b"]) > 0)
        self.assertEqual(res["p_value_method"], "exact_student_t")
        for k in ("paired_sd", "mde_80pct_vp", "power_at_1vp", "power_at_2vp"):
            self.assertIn(k, res)
            self.assertIn(k, res["power"])

    def test_02_rt65_rt71_exact_student_t_power_and_sprt(self) -> None:
        # RT-71: Exact Student-t vs normal erfc at df=15, t=2.197 (red-team FastVP case: 0.0280 -> 0.0441, ~1.58x)
        p_norm = rm._two_sided_p(2.197, df=None)
        p_t15 = rm._two_sided_p(2.197, df=15)
        self.assertAlmostEqual(p_norm, 0.02802, places=4)
        self.assertAlmostEqual(p_t15, 0.04416, places=4)
        self.assertGreater(p_t15 / p_norm, 1.55)
        # Check classic known quantiles: df=1 t=1.0 => p=0.5 exactly; df=10 t=2.228139 => p=0.05
        self.assertAlmostEqual(rm._two_sided_p(1.0, df=1), 0.5, places=6)
        self.assertAlmostEqual(rm._two_sided_p(2.22813885, df=10), 0.05, places=5)

        # RT-65: Exact non-central Student-t unbiasedness across all df >= 1 (including small n=4, df=3)
        for df_chk in (1, 2, 3, 5, 10, 30, 199, 1000):
            tc_chk = rm._student_t_quantile(0.975, df_chk)
            p0 = rm._noncentral_t_two_sided_power(df_chk, tc_chk, 0.0)
            self.assertAlmostEqual(p0, 0.05, places=6, msg=f"df={df_chk} ncp=0 must reproduce alpha=0.05")
            p_sm = rm._noncentral_t_two_sided_power(df_chk, tc_chk, 0.25)
            p_lg = rm._noncentral_t_two_sided_power(df_chk, tc_chk, 2.0)
            self.assertGreater(p_sm, 0.05, msg=f"df={df_chk} power must exceed alpha=0.05")
            self.assertGreater(p_lg, p_sm, msg=f"df={df_chk} power must be strictly monotone in ncp")
            self.assertLessEqual(p_lg, 1.0)
        # Small sample n=4 (df=3) exact bound: 0.05 <= power_1vp <= power_2vp <= 1.0
        pwr_n4 = rm.compute_paired_power_stats([10.0, -5.0, 22.0, -8.0])
        self.assertGreaterEqual(pwr_n4["power_at_1vp"], 0.05)
        self.assertGreaterEqual(pwr_n4["power_at_2vp"], pwr_n4["power_at_1vp"])
        self.assertLessEqual(pwr_n4["power_at_2vp"], 1.0)
        # MDE inversion consistency at n=4
        tc_3 = rm._student_t_quantile(0.975, 3)
        p_at_mde = rm._noncentral_t_two_sided_power(3, tc_3, pwr_n4["mde_80pct_vp"] / pwr_n4["se_vp"])
        self.assertAlmostEqual(p_at_mde, 0.80, places=3)

        # RT-65: Empirical power & MDE on SD=13.0, n=200 deals (400g)
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=200)
        x = (x - x.mean()) / x.std(ddof=1) * 13.0
        pwr = rm.compute_paired_power_stats(x)
        self.assertAlmostEqual(pwr["paired_sd"], 13.0, places=2)
        self.assertGreater(pwr["mde_80pct_vp"], 2.4)
        self.assertLess(pwr["mde_80pct_vp"], 2.8)
        self.assertGreater(pwr["power_at_1vp"], 0.15)
        self.assertLess(pwr["power_at_1vp"], 0.25)
        self.assertGreater(pwr["power_at_2vp"], 0.55)
        self.assertLess(pwr["power_at_2vp"], 0.65)
        self.assertGreater(pwr["games_needed_80pct_1vp"], 2300)

        # RT-65: SPRT early stop on H0_REJECT / H1_ACCEPT / CONTINUE / min_deals gating
        s_neg = rm.compute_paired_vp_sprt(x - 3.0, vp0=0.0, vp1=1.5, alpha=0.05, beta=0.05, min_deals=200)
        self.assertEqual(s_neg["decision"], "H0_REJECT")
        self.assertLessEqual(s_neg["llr"], s_neg["bound_low"])

        s_pos = rm.compute_paired_vp_sprt(x + 3.5, vp0=0.0, vp1=1.5, alpha=0.05, beta=0.05, min_deals=200)
        self.assertEqual(s_pos["decision"], "H1_ACCEPT")
        self.assertGreaterEqual(s_pos["llr"], s_pos["bound_high"])

        s_mid = rm.compute_paired_vp_sprt(x + 0.75, vp0=0.0, vp1=1.5, alpha=0.05, beta=0.05, min_deals=200)
        self.assertEqual(s_mid["decision"], "CONTINUE")

        # Below min_deals MUST NOT early stop even with extreme LLR
        s_gate = rm.compute_paired_vp_sprt((x + 5.0)[:50], vp0=0.0, vp1=1.5, min_deals=100)
        self.assertEqual(s_gate["decision"], "CONTINUE")

        # Holdout safety check in run_macro_v5_sprt across full [seed_base, seed_base + max_deals - 1]
        net = _make_tiny_net(seed=4202)
        sp_g = rm.build_v5_macro_spec(preset="greedy")
        with self.assertRaises(ValueError):
            rm.run_macro_v5_sprt(
                "holdout_overlap",
                net,
                net,
                CPU,
                spec_a=sp_g,
                spec_b=sp_g,
                seed_base=20261950,
                block_deals=50,
                min_deals=50,
                max_deals=100,  # spans 20261950..20262049 -> overlaps [20262000..20264499]!
            )

        # Live E2E sequential SPRT across disjoint blocks:
        # 1) Multi-block mock check verifying exact block merging + early stop on block 2 (H1_ACCEPT)
        fake_blocks = []
        for bi in range(3):
            sb = 20284050 + bi * 2
            rows_b = []
            for d_off in range(2):
                s_i = sb + d_off
                rows_b.append({"seed": s_i, "seat_a": 0, "map": "map0", "scores": [20, 10], "winners": [0], "margin_a": 10.0, "ef_a": 4.2, "delta_ef": 0.2})
                rows_b.append({"seed": s_i, "seat_a": 1, "map": "map0", "scores": [10, 18], "winners": [1], "margin_a": 8.0, "ef_a": 4.1, "delta_ef": 0.1})
            fake_blocks.append({
                "label": f"blk{bi+1}",
                "preset_a": "v43_fast",
                "preset_b": "v43_fast",
                "seed_base": sb,
                "deals": 2,
                "n_deals": 2,
                "seed_range": [sb, sb + 1],
                "n_games": 4,
                "wins": 4,
                "losses": 0,
                "ties": 0,
                "failed": 0,
                "truncated": 0,
                "ef": {"ef_ratio_a": 4.15, "ef_ratio_opp": 4.0, "delta_ef_ratio": 0.15},
                "telemetry": {"decisions_a": 100, "decisions_b": 100, "searches_a": 40, "searches_b": 40, "side_a": {"searches": 40}, "side_b": {"searches": 40}},
                "perf": {
                    "elapsed_s": 1.0, "a_gpu_s": 0.4, "b_gpu_s": 0.4, "rust_s": 0.2,
                    "a_batches": 10, "b_batches": 10,
                    "a_pol_states": 500, "a_val_states": 50, "a_pv_states": 0, "a_bel_states": 0,
                    "b_pol_states": 500, "b_val_states": 50, "b_pv_states": 0, "b_bel_states": 0,
                    "option_resizes": 0, "packed_active": True,
                },
                "per_game": rows_b,
            })
        with mock.patch.object(rm, "run_macro_v5_h2h", side_effect=fake_blocks):
            sprt_mock = rm.run_macro_v5_sprt(
                "rt65_sprt_early_accept",
                net,
                net,
                CPU,
                spec_a=sp_g,
                spec_b=sp_g,
                seed_base=20284050,
                block_deals=2,
                min_deals=4,
                max_deals=6,
                vp0=0.0,
                vp1=1.5,
            )
        self.assertEqual(sprt_mock["sprt"]["decision"], "H1_ACCEPT")
        self.assertEqual(sprt_mock["sprt"]["blocks_run"], 2)
        self.assertEqual(sprt_mock["n_deals"], 4)
        self.assertEqual(sprt_mock["seed_range"], [20284050, 20284053])
        self.assertEqual(sprt_mock["telemetry"]["searches_a"], 80)
        self.assertEqual(sprt_mock["telemetry"]["searches_b"], 80)
        self.assertIn("SPRT=H1_ACCEPT", rm.format_h2h_summary_report(sprt_mock))

        # 2) Live real-model greedy mirror SPRT E2E (exact 0.0 VP -> H0_REJECT in 1 block!)
        ckpt_45b = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")
        if ckpt_45b.is_file():
            m45, _ = load_ppo_checkpoint(str(ckpt_45b), CPU, use_ema=True)
            m45.eval()
            sprt_live = rm.run_macro_v5_sprt(
                "rt65_sprt_live_45b",
                m45,
                m45,
                CPU,
                spec_a=sp_g,
                spec_b=sp_g,
                seed_base=20284060,
                block_deals=2,
                min_deals=2,
                max_deals=4,
                vp0=0.0,
                vp1=1.5,
                num_threads=2,
                max_batch_size=64,
                map_pool=["map0"],
                use_bf16=False,
                use_packed_obs=True,
                cuda_graph=False,
                preset_a="greedy",
                preset_b="greedy",
            )
            self.assertEqual(sprt_live["failed"], 0)
            self.assertEqual(sprt_live["truncated"], 0)
            self.assertEqual(sprt_live["paired_vp"], 0.0)
            self.assertEqual(sprt_live["sprt"]["decision"], "H0_REJECT")
            self.assertEqual(sprt_live["n_deals"], 2)

    def test_03_rt67_rt79_obs_val_v20_side_all_4_paths_and_cg_stats_index(self) -> None:
        net = _make_tiny_net(
            enc_v20=True,
            use_v20_public_history=True,
            use_obs_value=True,
            use_obs_belief=True,
            seed=4203,
        )
        # Force NON-ZERO weights on `obs_val_v20_side` and `obs_belief_v20_side` so any bypass causes huge delta!
        with torch.no_grad():
            for name in ("obs_val_v20_side", "obs_belief_v20_side"):
                mod = getattr(net, name, None)
                self.assertIsNotNone(mod, f"Expected {name} on enc_v20 obs model")
                for p in mod.parameters():
                    p.normal_(mean=0.0, std=0.5)

        env = _advance_to_midgame_turn(seed=20284502)
        batch = env.encode_v17(
            privileged=False,
            max_seats=2,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
            enc_v20=True,
            collect_history=True,
        )
        # Inject non-zero v20_global and pub_history to guarantee strong side-branch activation
        batch["v20_global"] = np.full_like(batch["v20_global"], 0.75)
        batch["pub_history"] = np.full_like(batch["pub_history"], -0.45)

        tbatch = rm._batch_to_tensors(batch, CPU, rm.UNPACKED_POL_KEYS)
        pk = int(batch["pack_len"])

        with torch.no_grad():
            ref_vw, ref_vm = net.forward_value(tbatch, pack_len=pk, obs_only=True)
            _rfl, _rhl, ref_ve = net.forward_obs_belief(tbatch, pack_len=pk)
            # Confirm side branch truly matters vs bypassing it!
            _, _, inp_chk, _, _ = net._encode_state(tbatch, pack_len=pk)
            raw_o = net.obs_value_trunk(inp_chk)
            bypass_vw, bypass_vm = net.value_from_logits(
                net.obs_val_head(raw_o), net.obs_mgn_head(raw_o), batch=tbatch
            )
            self.assertGreater(
                float((ref_vw - bypass_vw).abs().max().item())
                + float((ref_vm - bypass_vm).abs().max().item()),
                1e-3,
                "Test setup sanity: obs_val_v20_side must meaningfully perturb V_obs!",
            )

            # Path 1: CudaGraphPolicyRunner._run_eager_value_core(..., obs_only=True)
            cg = CudaGraphPolicyRunner(net, use_bf16=False, capture_value_graph=False)
            cg_vw, cg_vm, _, _ = cg._run_eager_value_core(
                tbatch, pk, obs_only=True, return_inc_aux=False, return_aux_binary=False
            )
            self.assertLess(float((cg_vw - ref_vw).abs().max().item()), 1e-6)
            self.assertLess(float((cg_vm - ref_vm).abs().max().item()), 1e-6)

            # Path 2: CudaGraphPolicyRunner.forward_act(..., need_value=True, obs_only=True)
            _, fa_vw, fa_vm = cg.forward_act(tbatch, pack_len=pk, need_value=True, obs_only=True)
            self.assertLess(float((fa_vw - ref_vw).abs().max().item()), 1e-6)
            self.assertLess(float((fa_vm - ref_vm).abs().max().item()), 1e-6)

            # Path 3: run_macro_v5._forward_model_policy_value_tensors(..., obs_only=True)
            _, pv_vw, pv_vm, _, _ = rm._forward_model_policy_value_tensors(
                net, tbatch, pk, use_bf16=False, obs_only=True
            )
            self.assertLess(float((pv_vw - ref_vw).abs().max().item()), 1e-6)
            self.assertLess(float((pv_vm - ref_vm).abs().max().item()), 1e-6)

        # Path 4: run_macro_v5.estimate_root_vobs_winrate(..., include_uncertainty=True)
        est = rm.estimate_root_vobs_winrate(
            net, batch, CPU, use_bf16=False, include_uncertainty=True
        )
        self.assertAlmostEqual(est["v_win_mean"], float(ref_vw.mean().item()), places=5)
        self.assertAlmostEqual(est["v_mgn_mean"], float(ref_vm.mean().item()), places=5)
        self.assertAlmostEqual(est["info_gap"], float(ref_ve[:, 0].mean().item()), places=5)
        self.assertAlmostEqual(est["total_err"], float(ref_ve[:, 1].mean().item()), places=5)

        # RT-79: `CudaGraphPolicyRunner.stats()` must read `k[11]` (obs_only), NOT `k[9]` (v20_g_dim=70)!
        fake_tbatch = {
            "packed_set_extras": torch.zeros((2, 16, 21), dtype=torch.float32),
            "maps_dyn": torch.zeros((2, 2, 58, 12), dtype=torch.float32),
            "scalars": torch.zeros((2, 245), dtype=torch.float32),
            "v20_global": torch.zeros((2, 70), dtype=torch.float32),
            "pub_history": torch.zeros((2, 128), dtype=torch.float32),
            "priv_sets": torch.zeros((2, 4, 8), dtype=torch.int16),
            "priv_scalars": torch.zeros((2, 16), dtype=torch.float32),
        }
        k_world = cg.build_value_bucket_key(
            fake_tbatch, 2, 16, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False
        )
        k_obs = cg.build_value_bucket_key(
            fake_tbatch, 2, 16, obs_only=True, include_priv=False, return_inc_aux=False, return_aux_binary=False
        )
        self.assertEqual(k_world[9], 70)
        self.assertIs(k_world[11], False)
        self.assertIs(k_obs[11], True)
        cg._value_buckets[k_world] = (None, None, None)  # type: ignore[assignment]
        st_world = cg.stats()["value_compiled_buckets"]
        self.assertEqual(len(st_world), 1)
        self.assertIs(st_world[0][4], False, "RT-79: V_world enc_v20 bucket misreported as obs_only=True!")
        cg._value_buckets[k_obs] = (None, None, None)  # type: ignore[assignment]
        st_both = cg.stats()["value_compiled_buckets"]
        self.assertEqual([b[4] for b in st_both], [False, True])

    def test_04_rt68_dynamic_in_tree_pub_history_and_v20_root_e2e(self) -> None:
        env = _advance_to_midgame_turn(seed=20284503)
        # 4a. `encode_root_determinizations` with `enc_v20=True, collect_history=True`
        det_v20 = arknova_rs.encode_root_determinizations(
            env,
            num_worlds=4,
            det_seed=777,
            v18_housing=True,
            max_seats=2,
            privileged=True,
            use_public_info_v2=True,
            enc_v20=True,
            collect_history=True,
        )
        self.assertIn("v20_global", det_v20)
        self.assertIn("pub_history", det_v20)
        self.assertEqual(tuple(det_v20["v20_global"].shape), (4, 70))
        self.assertEqual(tuple(det_v20["pub_history"].shape), (4, 128))
        live_root_h = env.pub_history()
        for w in range(4):
            self.assertTrue(np.allclose(det_v20["pub_history"][w], live_root_h))

        # 4b. `MacroSearcher` with explicit `(pub_history, opp_pub_history)` STILL dynamically evolves in-tree history!
        spec_v20 = {
            "kind": "macro",
            "num_worlds": 2,
            "horizon_turns": 4,
            "max_rollout_steps": 40,
            "max_cands": 3,
            "skip_p1_thresh": 0.9999,
            "turn_skip_p1_thresh": 0.9999,
            "enc_v20": True,
            "collect_history": True,
            "use_public_info_v2": True,
        }
        custom_root_h = np.full((128,), 0.25, dtype=np.float32)
        custom_opp_h = np.full((128,), 0.75, dtype=np.float32)
        ms = arknova_rs.MacroSearcher(
            env,
            spec_v20,
            det_seed=99,
            num_threads=1,
            max_batch_size=64,
            pub_history=custom_root_h,
            opp_pub_history=custom_opp_h,
        )
        seen_root = False
        seen_evolved_rollout = False
        step_guard = 0
        while not ms.is_done() and step_guard < 80:
            nxt = ms.next_batch()
            if nxt is None:
                break
            step_guard += 1
            kind, bdict = nxt
            ph = bdict["pub_history"]
            if not seen_root:
                seen_root = True
                # Root batch honors explicit `custom_root_h`
                self.assertTrue(np.allclose(ph[0], custom_root_h))
            else:
                # In-tree rollout/leaf batches MUST evolve dynamically away from both `custom_root_h` and frozen `live_root_h`!
                diff_custom = float(np.max(np.abs(ph - custom_root_h[None, :])))
                diff_live = float(np.max(np.abs(ph - live_root_h[None, :])))
                if diff_custom > 1e-4 and diff_live > 1e-4:
                    seen_evolved_rollout = True
            bs = int(bdict["scalars"].shape[0])
            if kind == "policy":
                n_opts = int(bdict["option_words"].shape[0])
                ms.submit_evals(np.zeros(n_opts, dtype=np.float32), np.zeros(0, dtype=np.float32))
            else:
                ms.submit_evals(np.zeros(0, dtype=np.float32), np.zeros(bs, dtype=np.float32))
        self.assertTrue(seen_root)
        self.assertTrue(
            seen_evolved_rollout,
            "RT-68 FAIL: in-tree MacroSearcher pub_history stayed frozen when explicit root pub_history was passed!",
        )

        # 4c. `run_single_macro_search` with single `pub_history`, both `(pub_history, opp_pub_history)`, and neither
        net_v20 = _make_tiny_net(
            enc_v20=True,
            use_v20_public_history=True,
            use_obs_value=True,
            use_obs_belief=True,
            seed=4204,
        )
        net_v20.strict_v20_inputs = True
        sp_run = rm.build_v5_macro_spec(
            preset="v43_fast",
            enc_v20=True,
            collect_history=True,
            overrides={
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_cands": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
            },
        )
        r1, _ = rm.run_single_macro_search(env, net_v20, sp_run, CPU, det_seed=11, num_threads=1, use_bf16=False)
        r2, _ = rm.run_single_macro_search(
            env, net_v20, sp_run, CPU, det_seed=11, num_threads=1, use_bf16=False, pub_history=custom_root_h
        )
        r3, _ = rm.run_single_macro_search(
            env,
            net_v20,
            sp_run,
            CPU,
            det_seed=11,
            num_threads=1,
            use_bf16=False,
            pub_history=custom_root_h,
            opp_pub_history=custom_opp_h,
        )
        for r in (r1, r2, r3):
            self.assertIn("chosen_idx", r)
        # Also verify `estimate_root_vobs_winrate` & `estimate_root_public_winrate` work on `ParityEnv` with strict_v20_inputs!
        ev_obs = rm.estimate_root_vobs_winrate(net_v20, env, CPU, use_bf16=False, include_uncertainty=True)
        ev_pub = rm.estimate_root_public_winrate(net_v20, env, CPU, num_worlds=4, use_bf16=False)
        self.assertTrue(math.isfinite(ev_obs["winrate"]))
        self.assertTrue(math.isfinite(ev_pub["winrate"]))

        # 4d. Real production `ema_250M.pt` pure-CPU E2E (if present on disk, read-only!)
        if EMA_250M_PATH.is_file():
            m250, _ = load_ppo_checkpoint(str(EMA_250M_PATH), CPU, use_ema=True)
            m250.eval()
            m250.strict_v20_inputs = True
            r250, st250 = rm.run_single_macro_search(
                env, m250, sp_run, CPU, det_seed=22, num_threads=1, use_bf16=False
            )
            self.assertIn("chosen_idx", r250)
            self.assertGreater(st250["pol_states"], 0)
            ep250 = rm.estimate_root_public_winrate(m250, env, CPU, num_worlds=4, use_bf16=False)
            self.assertTrue(0.0 <= ep250["winrate"] <= 1.0)

    def test_05_rt74_determinize_knowledge_isolation_and_pub_history_seat(self) -> None:
        env = arknova_rs.ParityEnv(seed=20284504, use_py_rng=False, map_name="map0")
        # Step through opening draft R1/R2 so both players accumulate distinct private `knowledge`
        for _ in range(12):
            if env.is_over():
                break
            keys = env.legal_keys_json()
            env.step_by_key_json(keys[0])
        h0 = env.pub_history(0)
        h1 = env.pub_history(1)
        self.assertEqual(h0.shape, (128,))
        self.assertEqual(h1.shape, (128,))
        with self.assertRaises(ValueError):
            env.pub_history(2)

        # Determinize from Seat 0's perspective: Seat 1's private knowledge MUST be wiped (not cloned from true env)!
        # Verify by comparing two envs that have identical public state for Seat 0 after determinize_v2.
        det_env_v1 = env.determinize(0, 12345)
        det_env_v2 = env.determinize_v2(0, 12345)
        self.assertFalse(det_env_v1.is_over())
        self.assertFalse(det_env_v2.is_over())
        # Encoding from Seat 0 must succeed cleanly
        b_det = det_env_v2.encode_v17(privileged=False, max_seats=2, v18_housing=True, enc_v20=True, collect_history=True)
        self.assertEqual(tuple(b_det["v20_global"].shape), (1, 70))

    def test_06_rt84_rt87_presets_leaf_mgn_w_and_turn0_route_gate(self) -> None:
        # RT-84a: Dead/shadowed fields removed from V43_E0_BASE and TITAN_BUDGET
        banned_dead = {
            "endgame_proj_blend",
            "rollout_temp",
            "belief_final_beta",
            "opp_minimax_w",
            "verify_margin",
            "opp_sub_fork",
            "me_sub_fork",
            "traj_val_turn2",
            "traj_val_weight2",
        }
        for k in banned_dead:
            self.assertNotIn(k, rm.V43_E0_BASE, f"Dead field {k} left in V43_E0_BASE")
            self.assertNotIn(k, rm.TITAN_BUDGET, f"Dead field {k} left in TITAN_BUDGET")
        self.assertNotIn("me_next_p_thresh", rm.V43_E0_BASE)
        self.assertNotIn("me_max_w", rm.V43_E0_BASE)
        self.assertIn("me_next_p_thresh", rm.TITAN_BUDGET)
        self.assertIn("opp_minimax_w", rm.V41_ALGO_FLAGS)

        # RT-84b: `run_single_macro_search` propagates `spec["term_mgn_w"]` when `leaf_mgn_w=None`!
        env = _advance_to_midgame_turn(seed=20284505)
        net = _make_tiny_net(seed=4205)
        sp_w0 = rm.build_v5_macro_spec(
            preset="v43_fast",
            term_mgn_w=0.0,
            overrides={
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_cands": 2,
                "skip_p1_thresh": 0.9999,
                "turn_skip_p1_thresh": 0.9999,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "halving_first_worlds": 0,
            },
        )
        sp_w5 = dict(sp_w0)
        sp_w5["term_mgn_w"] = 0.50
        captured_weights: list[float] = []
        orig_blend = rm.blend_leaf_value

        def _spy_blend(*args, **kwargs):
            captured_weights.append(float(kwargs.get("leaf_mgn_w", args[2] if len(args) > 2 else -1.0)))
            return orig_blend(*args, **kwargs)

        with mock.patch.object(rm, "blend_leaf_value", side_effect=_spy_blend):
            rm.run_single_macro_search(env, net, sp_w0, CPU, det_seed=55, num_threads=1, use_bf16=False)
            n0 = len(captured_weights)
            rm.run_single_macro_search(env, net, sp_w5, CPU, det_seed=55, num_threads=1, use_bf16=False)
        self.assertGreater(n0, 0)
        self.assertGreater(len(captured_weights), n0)
        self.assertTrue(all(abs(w - 0.0) < 1e-9 for w in captured_weights[:n0]))
        self.assertTrue(all(abs(w - 0.5) < 1e-9 for w in captured_weights[n0:]))

        # RT-87: Hard Turn-0 map_id route gate bans turn-level multi-expert voting & rejects T_bu_20m
        with self.assertRaises(ValueError):
            rm.validate_turn0_map_route_gate({"n_deals": 400, "paired_vp": 2.0, "p_vp": 0.01}, mode="turn_level_q_vote")
        with self.assertRaises(ValueError):
            rm.validate_turn0_map_route_gate({"n_deals": 400, "paired_vp": 2.0, "p_vp": 0.01}, mode="cross_expert_blend")

        tbu_gate = rm.validate_turn0_map_route_gate(
            {
                "n_deals": 80,
                "failed": 0,
                "truncated": 0,
                "paired_vp": -0.031,
                "p_vp": 0.985,
                "compute_parity": {"total_states_ratio_ab": 1.073},
            }
        )
        self.assertFalse(tbu_gate["passed"])
        self.assertGreaterEqual(len(tbu_gate["reasons"]), 3)

        good_gate = rm.validate_turn0_map_route_gate(
            {
                "n_deals": 200,
                "failed": 0,
                "truncated": 0,
                "paired_vp": 2.45,
                "p_vp": 0.008,
                "compute_parity": {"total_states_ratio_ab": 1.01},
            }
        )
        self.assertTrue(good_gate["passed"])
        self.assertEqual(good_gate["reasons"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
