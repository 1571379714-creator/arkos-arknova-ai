#!/usr/bin/env python3
"""Pure-CPU bidirectional + live-`.so` E2E tests for PR 2 (`fit_vobs_v21.py` + `fit_vobs.py` v21_fp guard)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Strictly force pure CPU (zero GPU contact!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

RS_ROOT = Path(__file__).resolve().parents[1]
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261229-audit",
    )
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
_PY_EXT_DIR = RS_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

import numpy as np
import torch

import arknova_rs
from python.ppo.exit_shards import nest_v21_slab_batch
from python.ppo.fit_multihead_3b import select_stratified_ring_indices
from python.ppo.fit_vobs import (
    PB_ACTION_DRAFT,
    PB_DISCARD_FINAL,
    PB_DISCARD_HAND,
    PB_PLAY_OFFSET,
    PB_RARE_MAX,
    PB_SETUP_KEEP,
    _is_v21_obs_shard_net,
    compute_balanced_mc_weights,
    compute_frame_phase_buckets,
)
from python.ppo.fit_vobs_v21 import (
    RARE_PIN_PHASE_BUCKETS,
    _compute_is_setup_flags,
    build_vobs_v21_model,
    fit_vobs_v21,
    select_v21_stratified_ring_indices,
    validate_vobs_v21_hyperparams,
)
from python.ppo.model_ppo import OBS_MULTIHEAD_PREFIXES, FastArkNovaPPONet
from python.ppo.model_v21_fp import (
    FastArkNovaV21FPNet,
    is_v21_fp_checkpoint,
    load_v21_fp_checkpoint,
    save_v21_fp_checkpoint,
)
from python.ppo.search_rgsc_seeder import assert_no_rgsc_fragments_for_vobs
from python.search.run_macro_v5 import load_search_checkpoint


def _make_compact_v21_fp_net(*, seed: int = 1234) -> FastArkNovaV21FPNet:
    torch.manual_seed(seed)
    base_cfg: dict[str, Any] = {
        "max_seats": 2,
        "encoder_version": 18,
        "enc_v20": True,
        "use_v20_public_history": True,
        "privileged_value": True,
        "value_head": "mse",
        "card_dim": 32,
        "map_cell_dim": 16,
        "option_dim": 32,
        "trunk_hidden": 64,
        "trunk_blocks": 1,
        "state_dim": 64,
        "val_trunk_hidden": 64,
        "val_trunk_blocks": 1,
        "hex_gnn_layers": 1,
        "use_obs_value": True,
        "obs_trunk_full": True,
        "obs_val_dropout": 0.10,
        "use_obs_belief": True,
        "obs_belief_hidden": 64,
        "obs_belief_final_dim": 17,
        "obs_belief_hand_dim": 16,
        "obs_belief_dropout": 0.10,
        "use_inc_aux": True,
        "use_aux_heads": True,
        "fixed_board_id": None,
    }
    net = FastArkNovaV21FPNet(
        base_cfg,
        v21_side_hidden=32,
        extra_pol_blocks=0,
        strict_v21_inputs=True,
    )
    return net


class TestFitVobsV21(unittest.TestCase):
    def test_1_rgsc_pure_mc_and_holdout_guards_fail_closed(self) -> None:
        # Clean defaults pass
        validate_vobs_v21_hyperparams(
            rgsc_restart_prob=0.0,
            search_rgsc_prob=0.0,
            distill_weight=0.0,
            strict_mc=True,
            seed=20385000,
            val_seed=20386000,
            seed_span=128,
        )
        # Positive RGSC probabilities MUST be rejected
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(rgsc_restart_prob=0.10)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(search_rgsc_prob=0.05)
        # Non-pure-MC rejected by default
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(distill_weight=0.25)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(strict_mc=False)
        # Sacred holdout ranges rejected
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(seed=20261209)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(val_seed=20262050)
        # Runtime RGSC fragment guard rejects any restart bit > 0
        with self.assertRaises(ValueError):
            assert_no_rgsc_fragments_for_vobs(
                is_rgsc_restart_np=np.array([0, 0, 1, 0], dtype=np.uint8),
                caller="test_fit_vobs_v21",
            )

    def test_2_setup_keep_phase_stratified_ring_buffer_invariants(self) -> None:
        # Construct 60 complete episodes (Seat 0 & Seat 1 pairs across ActionDraft/SetupKeep/DiscardFinal/Play,
        # plus realistic common DiscardHand = 6 frames/ep) + 20 incomplete carryover episodes (vw == 0.0).
        self.assertEqual(RARE_PIN_PHASE_BUCKETS, (PB_ACTION_DRAFT, PB_SETUP_KEEP, PB_DISCARD_FINAL))
        self.assertNotIn(PB_DISCARD_HAND, RARE_PIN_PHASE_BUCKETS)

        ep_ids, slots, actors, turns, is_turn, fws, td_v, mc_v = [], [], [], [], [], [], [], []
        from python.ppo.fit_vobs import WORD_ACTION_DRAFT, WORD_DISCARD_FINAL, WORD_DISCARD_HAND, WORD_SETUP_KEEP

        for ep in range(80):
            complete = ep < 60
            slot = ep % 8
            # Genuinely rare simultaneous frames: 1 per seat per episode
            for seat in (0, 1):
                for fw in (WORD_ACTION_DRAFT, WORD_SETUP_KEEP, WORD_DISCARD_FINAL):
                    ep_ids.append(ep + 1)
                    slots.append(slot)
                    actors.append(seat)
                    turns.append(0)
                    is_turn.append(0)
                    fws.append(fw)
                    td_v.append(1.0)
                    mc_v.append(1.0 if complete else 0.0)
                # Common DiscardHand (~5-6% of all frames across breaks!)
                for _dh in range(4):
                    ep_ids.append(ep + 1)
                    slots.append(slot)
                    actors.append(seat)
                    turns.append(10)
                    is_turn.append(0)
                    fws.append(WORD_DISCARD_HAND)
                    td_v.append(1.0)
                    mc_v.append(1.0 if complete else 0.0)
            # Play turns: 40 ticks per episode (~20 per seat)
            for t in range(1, 41):
                ep_ids.append(ep + 1)
                slots.append(slot)
                actors.append(t % 2)
                turns.append(t)
                is_turn.append(1)
                fws.append(1)  # Turn
                td_v.append(1.0)
                mc_v.append(1.0 if complete else 0.0)

        ep_arr = np.asarray(ep_ids, dtype=np.uint64)
        slot_arr = np.asarray(slots, dtype=np.int32)
        act_arr = np.asarray(actors, dtype=np.uint8)
        trn_arr = np.asarray(turns, dtype=np.int32)
        it_arr = np.asarray(is_turn, dtype=np.uint8)
        fw_arr = np.asarray(fws, dtype=np.int32)
        td_t = torch.tensor(td_v, dtype=torch.float32)
        mc_t = torch.tensor(mc_v, dtype=torch.float32)

        vobs_w_t, _, diag = compute_balanced_mc_weights(
            ep_arr,
            act_arr,
            trn_arr,
            td_t,
            mc_t,
            slot_ids_np=slot_arr,
            is_turn_np=it_arr,
            frame_word_ids_np=fw_arr,
            strict_mc=True,
        )
        vw_np = vobs_w_t.numpy()
        self.assertEqual(int(diag["n_complete_eps"]), 60)

        is_setup = _compute_is_setup_flags(ep_arr, slot_arr, it_arr)
        pb_np = compute_frame_phase_buckets(trn_arr, frame_word_ids_np=fw_arr, is_setup_np=is_setup)

        sk_mask = (pb_np == PB_SETUP_KEEP) & (vw_np > 0.0)
        ad_mask = (pb_np == PB_ACTION_DRAFT) & (vw_np > 0.0)
        df_mask = (pb_np == PB_DISCARD_FINAL) & (vw_np > 0.0)
        dh_mask = (pb_np == PB_DISCARD_HAND) & (vw_np > 0.0)
        play_mask = (pb_np >= PB_PLAY_OFFSET) & (vw_np > 0.0)
        self.assertEqual(int(sk_mask.sum()), 120)
        self.assertEqual(int(ad_mask.sum()), 120)
        self.assertEqual(int(df_mask.sum()), 120)
        self.assertEqual(int(dh_mask.sum()), 480)
        sk_w_pre = float(vw_np[sk_mask].sum())
        dh_w_pre = float(vw_np[dh_mask].sum())
        play_w_pre = float(vw_np[play_mask].sum())

        # Subsample aggressively (take_k = 1100 out of 4,320 frames):
        # 1. Positive: {ActionDraft=0, SetupKeep=1, DiscardFinal=3} pinned 100% with exact Seat 0/1 pairs
        # 2. Negative: common DiscardHand=2 is NOT pinned (sampled normally with play turns)
        # 3. Unbiased Horvitz-Thompson expectations for V_obs (adj_vw) AND Belief (ht_mult)
        # 4. Higher ESS than legacy pinning of DiscardHand!
        play_w_ratios, dh_w_ratios, ht_sum_ratios, ess_v2_list, ess_legacy_list = [], [], [], [], []
        for trial in range(40):
            sel_idx, adj_vw, ht_mult, rdiag = select_v21_stratified_ring_indices(
                pb_np, vw_np, 1100, np.random.default_rng(1000 + trial), rare_pbs=RARE_PIN_PHASE_BUCKETS
            )
            self.assertEqual(rdiag["p_keep_rare"], 1.0)
            self.assertEqual(int(rdiag["n_rare_total"]), 360)  # 120 AD + 120 SK + 120 DF ONLY!
            self.assertEqual(int(rdiag["n_rare_kept"]), 360)
            self.assertLess(int(rdiag["n_discard_hand_kept"]), int(rdiag["n_discard_hand_total"]))
            ess_v2_list.append(float(rdiag["ess_ratio"]))

            # Compare ESS against legacy pinning of DiscardHand
            _, adj_leg, _ = select_stratified_ring_indices(
                pb_np, vw_np, 1100, np.random.default_rng(1000 + trial), rare_max_pb=PB_RARE_MAX
            )
            wl = adj_leg[adj_leg > 0.0].astype(np.float64)
            ess_legacy_list.append(float((wl.sum() ** 2) / np.sum(wl * wl) / len(wl)))

            sel_pb = pb_np[sel_idx]
            sel_act = act_arr[sel_idx]
            sel_sk = (sel_pb == PB_SETUP_KEEP) & (adj_vw > 0.0)
            self.assertEqual(int(sel_sk.sum()), 120)
            self.assertEqual(int((sel_sk & (sel_act == 0)).sum()), 60)
            self.assertEqual(int((sel_sk & (sel_act == 1)).sum()), 60)
            self.assertAlmostEqual(float(adj_vw[sel_sk].sum()), sk_w_pre, places=4)
            # All 3 rare pinned phases kept 100%
            self.assertEqual(int(((sel_pb == PB_ACTION_DRAFT) & (adj_vw > 0.0)).sum()), 120)
            self.assertEqual(int(((sel_pb == PB_DISCARD_FINAL) & (adj_vw > 0.0)).sum()), 120)

            sel_dh = (sel_pb == PB_DISCARD_HAND) & (adj_vw > 0.0)
            sel_play = (sel_pb >= PB_PLAY_OFFSET) & (adj_vw > 0.0)
            dh_w_ratios.append(float(adj_vw[sel_dh].sum()) / dh_w_pre)
            play_w_ratios.append(float(adj_vw[sel_play].sum()) / play_w_pre)
            ht_sum_ratios.append(float(ht_mult.sum()) / float(len(pb_np)))

        self.assertAlmostEqual(float(np.mean(play_w_ratios)), 1.0, delta=0.03)
        self.assertAlmostEqual(float(np.mean(dh_w_ratios)), 1.0, delta=0.05)
        self.assertAlmostEqual(float(np.mean(ht_sum_ratios)), 1.0, delta=1e-4)
        self.assertGreater(float(np.mean(ess_v2_list)), float(np.mean(ess_legacy_list)) + 0.15)

    def test_3_live_so_e2e_fit_vobs_v21_zero_leak_zero_frozen_drift_and_search_reload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_fit_vobs_v21_") as td:
            td_p = Path(td)
            src_ckpt = td_p / "src_v21fp.pt"
            out_ckpt = td_p / "fitted_v21fp_vobs.pt"
            out_json = td_p / "fitted_v21fp_vobs.json"

            net = _make_compact_v21_fp_net(seed=2026)
            src_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
            save_v21_fp_checkpoint(src_ckpt, net, ema_model=net)

            rep = fit_vobs_v21(
                ckpt_path=src_ckpt,
                out_path=out_ckpt,
                out_json=out_json,
                device="cpu",
                use_ema=True,
                use_bf16=False,
                reinit_obs=False,
                rollouts=2,
                val_rollouts=1,
                envs_per_pool=4,
                val_envs_per_pool=4,
                num_pools=1,
                horizon=24,
                val_horizon=16,
                threads=2,
                minibatch_size=16,
                lr=3.0e-3,
                lr_min=1.0e-3,
                lr_warmup_rollouts=0,
                val_dropout=0.10,
                belief_hidden=64,
                belief_dropout=0.10,
                ring_slots=2,
                ring_subsample=64,
                ring_warmup_slots=1,
                steps_per_rollout=3,
                distill_weight=0.0,
                strict_mc=True,
                rgsc_restart_prob=0.0,
                search_rgsc_prob=0.0,
                seed=20389100,
                val_seed=20389200,
                map_pool_arg="map0,plana",
                async_overlap=False,
                rollout_cuda_graph="off",
            )

            self.assertTrue(out_ckpt.is_file())
            self.assertTrue(out_json.is_file())
            self.assertGreater(int(rep["opt_steps"]), 0)
            self.assertEqual(float(rep["frozen_drift"]), 0.0)
            self.assertGreater(float(rep["max_obs_delta"]), 0.0)
            self.assertEqual(
                rep["rollout_cg"],
                {"mode": "off", "train_hits": 0, "train_fb": 0, "val_hits": 0, "val_fb": 0},
            )
            self.assertIn("ess_ratio", rep["last_ring_diag"])

            # Verify zero privilege leak across all public heads + positive control on V_world
            leaks = rep["priv_leak"]
            for k in (
                "obs_val_leak",
                "obs_mgn_leak",
                "obs_nopriv_diff",
                "inc_obs_leak",
                "belief_final_leak",
                "belief_hand_leak",
                "val_err_leak",
            ):
                self.assertEqual(float(leaks[k]), 0.0, f"Non-zero leak in {k}: {leaks}")
            self.assertGreater(float(leaks["v_world_priv_delta"]), 0.0)

            # Reload via BOTH `load_v21_fp_checkpoint` AND `run_macro_v5.load_search_checkpoint`
            self.assertTrue(is_v21_fp_checkpoint(out_ckpt))
            re_net, re_meta = load_v21_fp_checkpoint(out_ckpt, torch.device("cpu"), use_ema=True)
            self.assertTrue(bool(re_meta.get("vobs_v21_rt62_clean")))
            self.assertEqual(re_meta.get("vobs_rare_pin_pbs"), [0, 1, 3])

            search_net, _ = load_search_checkpoint(out_ckpt, torch.device("cpu"), use_ema=True)
            self.assertIsInstance(search_net, FastArkNovaV21FPNet)

            # Every single non-obs parameter bit-identical to source; obs_* genuinely updated
            re_sd = search_net.state_dict()
            max_non_obs_diff = 0.0
            max_obs_diff = 0.0
            for k, orig_t in src_sd.items():
                d = float((re_sd[k].float() - orig_t.float()).abs().max().item())
                if k.startswith(OBS_MULTIHEAD_PREFIXES):
                    max_obs_diff = max(max_obs_diff, d)
                else:
                    max_non_obs_diff = max(max_non_obs_diff, d)
            self.assertEqual(max_non_obs_diff, 0.0, f"Frozen param drift after save/reload: {max_non_obs_diff}")
            self.assertGreater(max_obs_diff, 0.0, "obs_* weights did not update!")

            # Live `.so` `forward_obs_value` round-trip: real priv vs scrambled priv vs stripped priv -> exact 0.00e+00!
            env = arknova_rs.PpoVecEnv(
                n_envs=4,
                base_seed=20389300,
                num_threads=2,
                v18_housing=True,
                privileged=True,
                pool_fraction=0.0,
                max_decisions=2500,
                use_py_rng=False,
                map_pool=["map0", "plana"],
                collect_history=True,
                enc_v20=False,
                enc_v21=True,
            )
            l_slab, _, _ = env.encode_initial_v21()
            b_real = {
                "encoder_version": 21,
                "fp16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["fp16_slab"])).view(torch.float16),
                "int_slab": {
                    "u8_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["u8_slab"])),
                    "i16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["i16_slab"])),
                },
                "priv_slab": {
                    "priv_sets": torch.from_numpy(np.ascontiguousarray(l_slab["priv_slab"]["priv_sets"])),
                    "priv_fp16_slab": torch.from_numpy(
                        np.ascontiguousarray(l_slab["priv_slab"]["priv_fp16_slab"])
                    ).view(torch.float16),
                },
            }
            b_scr = {
                "encoder_version": 21,
                "fp16_slab": b_real["fp16_slab"],
                "int_slab": b_real["int_slab"],
                "priv_slab": {
                    "priv_sets": torch.zeros_like(b_real["priv_slab"]["priv_sets"]),
                    "priv_fp16_slab": (torch.randn_like(b_real["priv_slab"]["priv_fp16_slab"].float()) * 10.0).to(
                        torch.float16
                    ),
                },
            }
            b_nopriv = {
                "encoder_version": 21,
                "fp16_slab": b_real["fp16_slab"],
                "int_slab": b_real["int_slab"],
            }
            search_net.eval()
            with torch.no_grad():
                o1 = search_net.forward_obs_value(b_real)
                o2 = search_net.forward_obs_value(b_scr)
                o3 = search_net.forward_obs_value(b_nopriv)
                w1 = search_net.forward_value_only(b_real, value_head="rl")
                w2 = search_net.forward_value_only(b_scr, value_head="rl")
            self.assertTrue(bool(torch.isfinite(o1["obs_win"]).all().item()))
            self.assertEqual(float((o1["obs_win"] - o2["obs_win"]).abs().max().item()), 0.0)
            self.assertEqual(float((o1["obs_win"] - o3["obs_win"]).abs().max().item()), 0.0)
            self.assertEqual(float((o1["obs_mgn"] - o2["obs_mgn"]).abs().max().item()), 0.0)
            self.assertGreater(float((w1["v_win"] - w2["v_win"]).abs().max().item()), 0.0)

    def test_4_fit_vobs_misroute_guard_bidirectional(self) -> None:
        v21_net = _make_compact_v21_fp_net(seed=777)
        # Positive: FastArkNovaV21FPNet inherits `_encode_state`, yet MUST route to `forward_obs_value`!
        self.assertTrue(hasattr(v21_net, "_encode_state"))
        self.assertTrue(_is_v21_obs_shard_net(v21_net, {"counts": torch.ones(2, dtype=torch.int32)}))

        # Negative (no regression): legacy FastArkNovaPPONet (`enc_v20=True`, `encoder_version=18`) routes to `_encode_state`!
        legacy_net = FastArkNovaPPONet(
            max_seats=2,
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            card_dim=32,
            map_cell_dim=16,
            option_dim=32,
            trunk_hidden=64,
            trunk_blocks=1,
            state_dim=64,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            hex_gnn_layers=1,
            use_obs_value=True,
            obs_trunk_full=True,
        )
        self.assertFalse(_is_v21_obs_shard_net(legacy_net, {"scalars": torch.zeros(2, 10)}))

        # Live `.so` flat v21 shard dict -> `nest_v21_slab_batch` -> `forward_obs_value` works cleanly (zero priv leak!)
        env = arknova_rs.PpoVecEnv(
            n_envs=4,
            base_seed=20389400,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0"],
            collect_history=True,
            enc_v20=False,
            enc_v21=True,
        )
        l_slab, _, _ = env.encode_initial_v21()
        flat_batch = {
            "fp16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["fp16_slab"])).view(torch.float16),
            "int_u8_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["u8_slab"])),
            "int_i16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["i16_slab"])),
            "counts": torch.from_numpy(np.ascontiguousarray(l_slab["opt_slab"]["counts"])),
        }
        self.assertTrue(_is_v21_obs_shard_net(v21_net, flat_batch))
        nbatch = nest_v21_slab_batch(flat_batch)
        self.assertNotIn("priv_slab", nbatch)
        out = v21_net.forward_obs_value(nbatch)
        self.assertEqual(tuple(out["obs_win"].shape), (4,))
        self.assertTrue(bool(torch.isfinite(out["obs_win"]).all().item()))

    def test_5_redline_zero_diff_guards(self) -> None:
        for rel in ("python/ppo/model_ppo.py", "crates"):
            p = subprocess.run(
                ["git", "diff", "--", rel],
                cwd=str(RS_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(p.stdout.strip(), "", f"Red-line diff detected on {rel}!")

    def test_7_v2_safe_defaults_and_cli_rollout_cg_flag(self) -> None:
        import inspect

        sig = inspect.signature(fit_vobs_v21).parameters
        self.assertAlmostEqual(float(sig["lr"].default), 2.0e-4, places=10)
        self.assertAlmostEqual(float(sig["lr_min"].default), 2.0e-5, places=10)
        self.assertAlmostEqual(float(sig["weight_decay"].default), 2.0e-2, places=10)
        self.assertAlmostEqual(float(sig["belief_weight_decay"].default), 5.0e-2, places=10)
        self.assertAlmostEqual(float(sig["val_dropout"].default), 0.15, places=10)
        self.assertAlmostEqual(float(sig["belief_dropout"].default), 0.25, places=10)
        self.assertAlmostEqual(float(sig["ema_decay"].default), 0.97, places=10)
        self.assertEqual(int(sig["ring_subsample"].default), 24576)
        self.assertEqual(int(sig["steps_per_rollout"].default), 12)
        self.assertEqual(str(sig["rollout_cuda_graph"].default), "auto")

        p = subprocess.run(
            [sys.executable, str(RS_ROOT / "python" / "ppo" / "fit_vobs_v21.py"), "--help"],
            cwd=str(RS_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--rollout-cuda-graph", p.stdout)

    def test_6_real_stage2_checkpoint_schema_and_zero_leak(self) -> None:
        ckpt_p = RS_ROOT / "runs" / "a22_v3_stage2_1b_a100" / "ema_650M.pt"
        if not ckpt_p.is_file():
            self.skipTest(f"Stage-2 checkpoint not present at {ckpt_p}")
        src_net, _ = load_v21_fp_checkpoint(ckpt_p, torch.device("cpu"), use_ema=True)
        net, _ = build_vobs_v21_model(ckpt_p, torch.device("cpu"), use_ema=True, reinit_obs=False)
        train_keys = [n for n, p in net.named_parameters() if p.requires_grad]
        frozen_keys = [n for n, p in net.named_parameters() if not p.requires_grad]
        self.assertEqual(len(train_keys), 65)
        self.assertGreater(len(frozen_keys), 100)
        for n in train_keys:
            self.assertTrue(n.startswith(OBS_MULTIHEAD_PREFIXES), f"Non-obs param trainable: {n}")
        # Exact 0.00e+00 match on all frozen backbone weights
        src_sd = src_net.state_dict()
        net_sd = net.state_dict()
        for n in frozen_keys:
            self.assertEqual(float((net_sd[n].float() - src_sd[n].float()).abs().max().item()), 0.0)
        # Live `.so` zero-leak check on real 1.0B weights
        env = arknova_rs.PpoVecEnv(
            n_envs=2,
            base_seed=20389500,
            num_threads=1,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=["map0"],
            collect_history=True,
            enc_v20=False,
            enc_v21=True,
        )
        l_slab, _, _ = env.encode_initial_v21()
        b_nopriv = {
            "encoder_version": 21,
            "fp16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["fp16_slab"])).view(torch.float16),
            "int_slab": {
                "u8_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["u8_slab"])),
                "i16_slab": torch.from_numpy(np.ascontiguousarray(l_slab["int_slab"]["i16_slab"])),
            },
        }
        b_real = dict(b_nopriv)
        b_real["priv_slab"] = {
            "priv_sets": torch.from_numpy(np.ascontiguousarray(l_slab["priv_slab"]["priv_sets"])),
            "priv_fp16_slab": torch.from_numpy(
                np.ascontiguousarray(l_slab["priv_slab"]["priv_fp16_slab"])
            ).view(torch.float16),
        }
        b_scr = dict(b_nopriv)
        b_scr["priv_slab"] = {
            "priv_sets": torch.zeros_like(b_real["priv_slab"]["priv_sets"]),
            "priv_fp16_slab": (torch.randn_like(b_real["priv_slab"]["priv_fp16_slab"].float()) * 10.0).to(
                torch.float16
            ),
        }
        net.eval()
        with torch.no_grad():
            o1 = net.forward_obs_value(b_real)
            o2 = net.forward_obs_value(b_scr)
            o3 = net.forward_obs_value(b_nopriv)
            w1 = net.forward_value_only(b_real, value_head="rl")
            w2 = net.forward_value_only(b_scr, value_head="rl")
        self.assertEqual(float((o1["obs_win"] - o2["obs_win"]).abs().max().item()), 0.0)
        self.assertEqual(float((o1["obs_win"] - o3["obs_win"]).abs().max().item()), 0.0)
        self.assertGreater(float((w1["v_win"] - w2["v_win"]).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
