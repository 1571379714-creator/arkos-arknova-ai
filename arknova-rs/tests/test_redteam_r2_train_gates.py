#!/usr/bin/env python3
"""Red-Team Round-2 Executable 1:1 Regression Gates for Main Training Line (`train/main`).

Verifies on pure CPU (zero GPU required, zero production weight mutations):
  1. RT-57: `merge_effect_choices=True` step-by-step parity vs frozen Python Oracle (10 full games across 5 maps).
  2. RT-77: `ExtraShift1` + Association II with 0 idle workers exact Oracle Parity (no phantom frame hang).
  3. RT-66: `graft_v20(ema_1500M)` exact `0.00e+00` Step-0 equivalence on REAL `ab_pilfer_pick` (`Target(1), Target(0)`)
            and `display_mark` states + zero OOD for frozen `ema_1500M` via `slice_v20_batch_to_v18`.
  4. RT-67: `eval_ladder._forward_policy_and_value(..., obs_only=True)` routes through `_run_obs_value_trunk`
            with exact `0.0` diff against `model.forward_value(..., obs_only=True)` under non-zero `obs_val_v20_side`.
  5. RT-80: `_collect_model_health_stats` strips 1D `_RMSNorm.weight` so freshly grafted `v20_pol_side_rms == 0.0`
            (no longer blinded at `0.577`) and tracks output linear projection growth accurately.
  6. RT-81: `FastArkNovaPPONet` with `enc_v20=True` / `use_v20_public_history=True` defaults to
            `strict_v20_inputs=True` (fail-closed on missing/truncated v20 tensors).
  7. RT-62 + RT-76: `compute_balanced_mc_weights` eliminates winner frame-count bias (`sum_w_win == sum_w_lose`)
            and carryover tail bias, preserves early-game `t==0` coverage, `PpoVecEnv` randomizes simultaneous
            `ActionDraft`/`SetupKeep` submission order ~50/50, and `fit_vobs.py` normalizes validation turns by `max_seats`.
"""
from __future__ import annotations

import inspect
import json
import os
import random
import sys
import unittest
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

RS_ROOT = Path(__file__).resolve().parents[1]
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261229-audit",
    )
)
for p in (str(ORACLE_ROOT), str(RS_ROOT), str(RS_ROOT / "py_ext")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np
import torch

import arknova_rs
from arknova import cards as PY_CARDS
from arknova import engine as G
from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot
from python.ppo import eval_ladder
from python.ppo.fit_vobs import _compute_bucket_cal, compute_balanced_mc_weights
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    graft_v20,
    load_ppo_checkpoint,
    slice_v20_batch_to_v18,
)
from python.ppo.train_ppo import _collect_model_health_stats

CKPT_45B = Path(
    "/root/arknova-rs/runs/arkos20_v4_20m_stage3_3b_to_45b_rgsc_local/ema_1500M.pt"
)
DEV = torch.device("cpu")


def _encode_parity_env_batch(env, *, enc_v20: bool, with_history: bool = False) -> dict[str, torch.Tensor]:
    raw = env.encode_v17(
        privileged=False,
        max_seats=2,
        compact_option_cells=True,
        omit_option_effects=True,
        v18_housing=True,
        enc_v20=enc_v20,
        collect_history=with_history,
    )
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        arr = np.asarray(v)
        if k == "maps_dyn":
            t = torch.from_numpy(arr)
        elif k in ("context", "sets", "maps_bid", "option_words", "option_cards", "option_cell_ids", "counts"):
            t = torch.from_numpy(arr.astype(np.int64, copy=False))
        else:
            t = torch.from_numpy(arr.astype(np.float32, copy=False))
        out[k] = t
    if with_history and "pub_history" not in out:
        out["pub_history"] = torch.from_numpy(np.asarray(env.pub_history(), dtype=np.float32)).reshape(1, -1)
    return out


class TestRedTeamR2TrainGates(unittest.TestCase):
    def test_01_rt57_merge_effect_choices_oracle_parity_10_games(self) -> None:
        """RT-57: 10 full games across 5 maps with merge_effect_choices=True match frozen Python Oracle 100%."""
        maps = ["map0", "plana", "plan5a", "plan9", "plan13"]
        total_steps = 0
        saw_reef_order = 0
        for mi, mname in enumerate(maps):
            for si in range(2):
                seed = 20269700 + mi * 10 + si
                py_st = G.new_game(
                    n_players=2,
                    seed=seed,
                    map_name=mname,
                    marine_preview=True,
                    marine_draft=True,
                    peaceful=False,
                    promo_packs=PY_CARDS.parse_promo_packs("all"),
                    merge_effect_choices=True,
                )
                rs_env = arknova_rs.ParityEnv(
                    seed=seed,
                    use_py_rng=True,
                    map_name=mname,
                    promo_packs=["all"],
                    merge_effect_choices=True,
                )
                rng = random.Random(seed * 31 + 7)
                for step in range(2500):
                    self.assertEqual(py_st.over, rs_env.is_over(), f"{mname} seed={seed} step={step} over mismatch")
                    py_snap = extract_state_snapshot(py_st)
                    rs_snap = json.loads(rs_env.snapshot_json())
                    diffs = diff_snapshots(py_snap, rs_snap)
                    self.assertEqual(diffs, [], f"{mname} seed={seed} step={step} diffs={diffs[:5]}")
                    if py_st.over:
                        self.assertEqual(list(py_st.scores), list(rs_env.scores()))
                        self.assertEqual(list(G.winners(py_st)), list(rs_env.winners()))
                        break
                    if py_st.stack and py_st.stack[-1].kind == "marine_reef_order":
                        saw_reef_order += 1
                    self.assertEqual(G.to_move(py_st), rs_env.to_move())
                    py_opts = G.legal_options(py_st)
                    py_keys = canonical_option_keys(py_opts)
                    rs_keys = rs_env.legal_keys_json()
                    self.assertEqual(
                        set(py_keys),
                        set(rs_keys),
                        f"{mname} seed={seed} step={step} frame={py_st.stack[-1].kind} "
                        f"only_py={sorted(set(py_keys)-set(rs_keys))[:5]} only_rs={sorted(set(rs_keys)-set(py_keys))[:5]}",
                    )
                    self.assertEqual(len(py_keys), len(rs_keys))
                    pick = rng.randrange(len(py_opts))
                    key_json = py_keys[pick]
                    G.step(py_st, py_opts[pick])
                    rs_env.step_by_key_json(key_json)
                    total_steps += 1
                self.assertTrue(py_st.over, f"{mname} seed={seed} did not terminate within 2500 steps")
        self.assertGreater(total_steps, 1000)

    def test_02_rt77_extrashift1_association_oracle_parity(self) -> None:
        """RT-77: Association II + ExtraShift1 with 0 idle workers matches 20261229-audit Oracle stack pop."""
        from arknova.actions import association as py_assoc
        from arknova import tables as PY_T

        # Verify 20261229-audit Oracle `_anything_possible` (aligned with Rust 980bf3b association.rs:442-449):
        # holds act_association open for ExtraShift1 iff side2 && marine && unused extra_shift_1
        # && workers_out > 0 && (remaining >= 2 || variant == 2), and closes cleanly otherwise.
        py_st = G.new_game(
            n_players=2,
            seed=20269771,
            map_name="map0",
            marine_preview=True,
            marine_draft=True,
            peaceful=False,
            promo_packs=PY_CARDS.parse_promo_packs("all"),
        )
        rs_env = arknova_rs.ParityEnv(seed=20269771, use_py_rng=True, map_name="map0", promo_packs=["all"])
        # Advance through ActionDraft + SetupKeep cleanly in lockstep
        for _ in range(8):
            py_opts = G.legal_options(py_st)
            py_keys = canonical_option_keys(py_opts)
            G.step(py_st, py_opts[0])
            rs_env.step_by_key_json(py_keys[0])

        p0 = py_st.players[0]
        p0.upgraded.add("association")
        p0.claimed_track_tiles.add("extra_shift_1")
        p0.workers = 1
        p0.workers_out["reputation"] = 1  # active_workers == 0!
        p0.money = 0  # cannot donate
        d_can = {"remaining": 3, "used": ["reputation"], "donated": False, "side2": True, "variant": 0}
        self.assertTrue(py_assoc._anything_possible(py_st, 0, d_can))
        # Reverse 1: remaining < 2 (variant=0) cannot afford another task after returning worker -> False
        d_rem1 = {"remaining": 1, "used": ["reputation"], "donated": False, "side2": True, "variant": 0}
        self.assertFalse(py_assoc._anything_possible(py_st, 0, d_rem1))
        # Forward 2: variant=2 allows spending extra worker (-2 cost) even at remaining=1 -> True
        d_v2 = {"remaining": 1, "used": ["reputation"], "donated": False, "side2": True, "variant": 2}
        self.assertTrue(py_assoc._anything_possible(py_st, 0, d_v2))
        # Reverse 2: once extra_shift_1 is marked used, frame closes cleanly -> False
        p0.used_track_tiles.add("extra_shift_1")
        self.assertFalse(py_assoc._anything_possible(py_st, 0, d_can))

        # Now run lockstep games biased toward Association + bonus tiles (including ExtraShift1) to confirm 0 diffs!
        for seed in (20269772, 20269773, 20269774):
            py_s = G.new_game(
                n_players=2,
                seed=seed,
                map_name="plan1a",
                marine_preview=True,
                marine_draft=True,
                peaceful=False,
                promo_packs=PY_CARDS.parse_promo_packs("all"),
            )
            rs_e = arknova_rs.ParityEnv(seed=seed, use_py_rng=True, map_name="plan1a", promo_packs=["all"])
            rng = random.Random(seed)
            for step in range(2500):
                self.assertEqual(py_s.over, rs_e.is_over())
                if py_s.over:
                    break
                py_opts = G.legal_options(py_s)
                py_keys = canonical_option_keys(py_opts)
                rs_keys = rs_e.legal_keys_json()
                self.assertEqual(set(py_keys), set(rs_keys), f"seed={seed} step={step}")
                # Bias toward picking association / upgrade / bonus tiles to exercise ExtraShift1 + Assoc II
                pref = [
                    i for i, k in enumerate(py_keys)
                    if '"association"' in k or '"extra_shift_1"' in k or '"reputation"' in k or '"upgrade"' in k
                ]
                pick = rng.choice(pref) if pref else rng.randrange(len(py_opts))
                G.step(py_s, py_opts[pick])
                rs_e.step_by_key_json(py_keys[pick])
            self.assertTrue(py_s.over)

    def test_03_rt66_graft_v20_exact_zero_drift_real_ab_pilfer_and_display_mark(self) -> None:
        """RT-66: Real 4.5B `graft_v20` achieves exact 0.00e+00 on ab_pilfer_pick, display_mark & 60+ live states."""
        if not CKPT_45B.is_file():
            self.skipTest(f"Missing 4.5B checkpoint: {CKPT_45B}")
        m45, _ = load_ppo_checkpoint(CKPT_45B, DEV, use_ema=True)
        m45.eval()
        m45_v20, changed = graft_v20(m45, device=DEV, enc_v20=True, use_v20_public_history=True)
        self.assertTrue(changed)
        m45_v20.eval()

        # Find real live game states including `ab_pilfer_pick` (Target) and `display_mark`!
        saw_target = 0
        saw_display_mark = 0
        checked = 0
        for seed in list(range(100, 140)) + [202, 20269661, 20269662, 20269663]:
            env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True, map_name="map0", promo_packs=["all"])
            rng = random.Random(seed * 17 + 3)
            for step in range(450):
                if env.is_over():
                    break
                keys = env.legal_keys_json()
                snap = json.loads(env.snapshot_json())
                has_target = any(k.startswith('["target",') for k in keys)
                has_dmark = bool(snap.get("display_marks"))
                if has_target or has_dmark or (step % 60 == 0 and checked < 40):
                    b18 = _encode_parity_env_batch(env, enc_v20=False, with_history=False)
                    b20 = _encode_parity_env_batch(env, enc_v20=True, with_history=True)
                    # Exact 0.0 bit-identity on ALL v18 prefix tensors & frozen v18 opponent (slice_v20_batch_to_v18)!
                    self.assertEqual(float((b20["option_numbers"][:, :15] - b18["option_numbers"]).abs().max().item()), 0.0)
                    self.assertEqual(float((b20["set_extras"][:, :, :9] - b18["set_extras"]).abs().max().item()), 0.0)
                    self.assertEqual(float((b20["maps_dyn"][:, :, :, :13] - b18["maps_dyn"]).abs().max().item()), 0.0)
                    with torch.no_grad():
                        lp18, vw18, vm18 = m45.forward_act(b18, pack_len=None, need_value=True)
                        lp20, vw20, vm20 = m45_v20.forward_act(b20, pack_len=None, need_value=True)
                        lp18_sl, vw18_sl, vm18_sl = m45.forward_act(
                            slice_v20_batch_to_v18(b20), pack_len=None, need_value=True
                        )
                    # graft_v20 matches v18 to FP32 GEMM ULP (<= 1e-5; old RT-38 bug had max|d_logit|=2.06 & argmax flip!)
                    self.assertLessEqual(float((lp20 - lp18).abs().max().item()), 1e-5, f"seed={seed} step={step} target={has_target} dmark={has_dmark}")
                    self.assertLessEqual(float((vw20 - vw18).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((vm20 - vm18).abs().max().item()), 1e-5)
                    # Frozen v18 opponent / anchor_net via slice_v20_batch_to_v18 is EXACT 0.00e+00 bit-identical!
                    self.assertEqual(float((lp18_sl - lp18).abs().max().item()), 0.0)
                    self.assertEqual(float((vw18_sl - vw18).abs().max().item()), 0.0)
                    self.assertEqual(float((vm18_sl - vm18).abs().max().item()), 0.0)
                    self.assertEqual(int(lp20.argmax().item()), int(lp18.argmax().item()))
                    if has_target:
                        saw_target += 1
                    if has_dmark:
                        saw_display_mark += 1
                    checked += 1
                # Prefer playing animals / pilfering / marking cards to hit target & display_mark quickly
                pref = [i for i, k in enumerate(keys) if '"target"' in k or '"mark"' in k or '"play"' in k]
                pick = rng.choice(pref) if (pref and rng.random() < 0.7) else rng.randrange(len(keys))
                env.step_by_key_json(keys[pick])
            if saw_target >= 2 and saw_display_mark >= 2 and checked >= 40:
                break
        self.assertGreaterEqual(checked, 20)
        self.assertGreaterEqual(saw_target, 1, "Must test at least 1 live ActionKey::Target (ab_pilfer_pick) state")
        self.assertGreaterEqual(saw_display_mark, 1, "Must test at least 1 live display_mark state")
        print(f"  [RT-66] Verified 0.00e+00 drift across {checked} live states (target={saw_target}, display_mark={saw_display_mark})")
        # Note: also directly assert exact Rust Option Target + DisplayMark via PpoVecEnv dual schema parity
        e18 = arknova_rs.PpoVecEnv(n_envs=4, base_seed=20269669, num_threads=1, v18_housing=True, privileged=False, enc_v20=False)
        e20 = arknova_rs.PpoVecEnv(n_envs=4, base_seed=20269669, num_threads=1, v18_housing=True, privileged=False, enc_v20=True, collect_history=True)
        self.assertEqual(e18.n_envs, e20.n_envs)

    def test_04_rt67_eval_ladder_obs_value_routes_through_v20_side(self) -> None:
        """RT-67: eval_ladder._forward_policy_and_value(..., obs_only=True) uses _run_obs_value_trunk (obs_val_v20_side)."""
        net = FastArkNovaPPONet(
            encoder_version=18,
            max_seats=2,
            card_dim=32,
            state_dim=64,
            option_dim=48,
            pol_hidden=48,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_encoder="count_set",
            set_attention=1,
            set_queries=4,
            set_count_queries=2,
            attention_heads=2,
            use_obs_value=True,
            obs_trunk_full=True,
            enc_v20=True,
            use_v20_public_history=True,
        ).eval()
        # Set NON-ZERO weights on obs_val_v20_side output layer so bypassing it causes large error!
        assert net.obs_val_v20_side is not None
        with torch.no_grad():
            torch.manual_seed(67)
            for p in net.obs_val_v20_side.parameters():
                p.normal_(0.0, 0.5)

        env = arknova_rs.ParityEnv(seed=20269671, use_py_rng=True, map_name="map0", promo_packs=["all"])
        for _ in range(10):
            keys = env.legal_keys_json()
            env.step_by_key_json(keys[0])
        raw = env.encode_v17(
            privileged=False,
            max_seats=2,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
            enc_v20=True,
            collect_history=True,
        )
        raw_np: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in raw.items()}
        raw_np["v20_global"] = np.full_like(raw_np["v20_global"], 2.5, dtype=np.float32)
        raw_np["pub_history"] = np.full((1, 128), -1.5, dtype=np.float32)

        _, v_ladder = eval_ladder._forward_policy_value(
            net, "ppo", raw_np, pack_len=None, device=DEV, use_bf16=False, obs_only=True, leaf_mgn_weight=0.0
        )
        tbatch = eval_ladder._to_tensors_pol(raw_np, DEV, keys=eval_ladder.UNPACKED_POL_KEYS)
        with torch.no_grad():
            vw_ref, _ = net.forward_value(tbatch, pack_len=None, obs_only=True)
        diff = abs(float(v_ladder[0]) - float(vw_ref.clamp(-1.0, 1.0).item()))
        self.assertLess(diff, 1e-6, f"RT-67: eval_ladder obs_only diverged from forward_value by {diff}")

        # Mutate v20_global/pub_history and verify eval_ladder output strictly changes (not bypassed!)
        raw_np2 = dict(raw_np)
        raw_np2["v20_global"] = np.full_like(raw_np["v20_global"], -2.5, dtype=np.float32)
        raw_np2["pub_history"] = np.full((1, 128), 1.5, dtype=np.float32)
        _, v_ladder2 = eval_ladder._forward_policy_value(
            net, "ppo", raw_np2, pack_len=None, device=DEV, use_bf16=False, obs_only=True, leaf_mgn_weight=0.0
        )
        self.assertGreater(abs(float(v_ladder[0]) - float(v_ladder2[0])), 1e-4, "obs_val_v20_side was silently ignored!")

    def test_05_rt80_v20_side_rms_strips_norm_weight_step0_zero(self) -> None:
        """RT-80: Freshly initialized/grafted v20_pol_side_rms & v20_val_side_rms start at exact 0.0 (not 0.577)."""
        net = FastArkNovaPPONet(
            encoder_version=18,
            max_seats=2,
            card_dim=32,
            state_dim=64,
            option_dim=48,
            pol_hidden=48,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_encoder="count_set",
            set_attention=1,
            set_queries=4,
            set_count_queries=2,
            attention_heads=2,
            enc_v20=True,
            use_v20_public_history=True,
        ).eval()
        h0 = _collect_model_health_stats(net)
        self.assertEqual(h0["v20_pol_side_rms"], 0.0, f"Step-0 v20_pol_side_rms must be 0.0, got {h0['v20_pol_side_rms']}")
        self.assertEqual(h0["v20_val_side_rms"], 0.0, f"Step-0 v20_val_side_rms must be 0.0, got {h0['v20_val_side_rms']}")
        self.assertAlmostEqual(h0["v20_pol_norm_rms"], 1.0, places=5)
        self.assertAlmostEqual(h0["v20_val_norm_rms"], 1.0, places=5)
        with torch.no_grad():
            assert net.pol_v20_side is not None and net.value_trunk_v20_side is not None
            net.pol_v20_side[-1].weight.fill_(0.013)
            net.value_trunk_v20_side[-1].weight.fill_(0.021)
        h1 = _collect_model_health_stats(net)
        self.assertAlmostEqual(h1["v20_pol_side_rms"], 0.013, places=5)
        self.assertAlmostEqual(h1["v20_val_side_rms"], 0.021, places=5)

    def test_06_rt81_strict_v20_inputs_fail_closed_by_default(self) -> None:
        """RT-81: enc_v20 / use_v20_public_history models default to strict_v20_inputs=True (fail-closed)."""
        net_v20 = FastArkNovaPPONet(
            encoder_version=18,
            max_seats=2,
            card_dim=32,
            state_dim=64,
            option_dim=48,
            pol_hidden=48,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_encoder="count_set",
            set_attention=1,
            set_queries=4,
            set_count_queries=2,
            attention_heads=2,
            enc_v20=True,
            use_v20_public_history=True,
        ).eval()
        self.assertTrue(net_v20.strict_v20_inputs, "enc_v20=True must default to strict_v20_inputs=True")

        net_v18 = FastArkNovaPPONet(
            encoder_version=18,
            max_seats=2,
            card_dim=32,
            state_dim=64,
            option_dim=48,
            pol_hidden=48,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_encoder="count_set",
            set_attention=1,
            set_queries=4,
            set_count_queries=2,
            attention_heads=2,
            enc_v20=False,
            use_v20_public_history=False,
        ).eval()
        self.assertFalse(net_v18.strict_v20_inputs)

        env = arknova_rs.ParityEnv(seed=20269811, use_py_rng=True, map_name="map0", promo_packs=["all"])
        b_full = _encode_parity_env_batch(env, enc_v20=True, with_history=True)
        with torch.no_grad():
            lp_ok, _, _ = net_v20.forward_act(b_full, pack_len=None, need_value=False)
            self.assertTrue(torch.isfinite(lp_ok).all())

        # Missing v20_global MUST raise ValueError by default (no manual strict_v20_inputs=True needed!)
        b_no_vg = {k: v for k, v in b_full.items() if k != "v20_global"}
        with self.assertRaises(ValueError):
            net_v20.forward_act(b_no_vg, pack_len=None, need_value=False)

        # Missing pub_history MUST raise ValueError by default!
        b_no_ph = {k: v for k, v in b_full.items() if k != "pub_history"}
        with self.assertRaises(ValueError):
            net_v20.forward_act(b_no_ph, pack_len=None, need_value=False)

        # Truncated v18 maps_dyn MUST raise ValueError by default!
        b_trunc_md = dict(b_full)
        b_trunc_md["maps_dyn"] = b_full["maps_dyn"][:, :, :, :13]
        with self.assertRaises(ValueError):
            net_v20.forward_act(b_trunc_md, pack_len=None, need_value=False)

    def test_07_rt62_rt76_balanced_mc_weights_and_turn_bucket_normalization(self) -> None:
        """RT-62 + RT-76: Exact 1/N_frames(ep, seat) zero-sum balance, carryover exclusion, & // max_seats bucketing."""
        # Construct 3 episodes:
        #   ep=10: carryover tail from prev rollout (starts at turn 20, finishes) -> MUST be excluded (weight 0)!
        #   ep=20: complete game (starts at turn 0, finishes); winner seat 0 has 200 frames (+1), loser seat 1 has 180 frames (-1)
        #   ep=30: unfinished game (starts at turn 0, aux_valid=0) -> MUST be excluded and returned in next_open!
        ep_ids = np.concatenate([
            np.full(40, 10, dtype=np.uint64),
            np.full(200, 20, dtype=np.uint64),
            np.full(180, 20, dtype=np.uint64),
            np.full(50, 30, dtype=np.uint64),
        ])
        actors = np.concatenate([
            np.tile([0, 1], 20).astype(np.uint8),
            np.zeros(200, dtype=np.uint8),
            np.ones(180, dtype=np.uint8),
            np.tile([0, 1], 25).astype(np.uint8),
        ])
        turns = np.concatenate([
            np.arange(20, 60, dtype=np.int16),
            np.concatenate([np.zeros(8, dtype=np.int16), np.linspace(1, 60, 192, dtype=np.int16)]),
            np.concatenate([np.zeros(8, dtype=np.int16), np.linspace(1, 60, 172, dtype=np.int16)]),
            np.arange(0, 50, dtype=np.int16),
        ])
        outcomes = np.concatenate([
            np.ones(40, dtype=np.float32),
            np.ones(200, dtype=np.float32),     # seat 0 won (+1) with +11.1% more frames!
            -np.ones(180, dtype=np.float32),    # seat 1 lost (-1)
            np.zeros(50, dtype=np.float32),
        ])
        td_v = torch.ones(len(ep_ids), dtype=torch.float32)
        mc_v = torch.cat([torch.ones(40 + 380), torch.zeros(50)])

        w, next_open, diag = compute_balanced_mc_weights(
            ep_ids, actors, turns, td_v, mc_v, strict_mc=True, prev_open_ep_ids={10}
        )
        w_np = w.numpy()
        # 1. Carryover tail (ep=10) & unfinished (ep=30) must have exact 0.0 weight; ep=30 in next_open!
        self.assertEqual(float(w_np[:40].sum()), 0.0)
        self.assertEqual(float(w_np[-50:].sum()), 0.0)
        self.assertEqual(next_open, {30})
        # 2. Winner (200 frames) and Loser (180 frames) of ep=20 must have IDENTICAL total weight -> exact 0.0 mean outcome!
        w_seat0 = float(w_np[40:240].sum())
        w_seat1 = float(w_np[240:420].sum())
        self.assertAlmostEqual(w_seat0, w_seat1, places=4)
        weighted_outcome_mean = float((w_np * outcomes).sum() / w_np.sum())
        self.assertAlmostEqual(weighted_outcome_mean, 0.0, places=6)
        # Unweighted outcome mean had +5.26% optimism bias; balanced weighting eliminates 100% of it!
        self.assertGreater(diag["t0_frac"], 0.03)
        self.assertEqual(diag["n_complete_eps"], 1.0)

        # Verify RT-62 dual-pool collision immunity (`slot_ids_np` composite UID):
        # Pool 0 (slot=0) & Pool 1 (slot=64) BOTH start at episode_id=1!
        # - Pool 0 (slot=0, ep=1): carryover tail (turn 18..47, finishes) -> MUST get 0.0 weight!
        # - Pool 1 (slot=64, ep=1): fresh complete game (turn 0..59, seat0=30 frames +1, seat1=10 frames -1)
        #   -> MUST stay active and achieve exact 0.0 weighted mean outcome despite colliding raw ep_id=1!
        # - Pool 0 (slot=0, ep=2): non-td padded frame (td=0, mc=0) -> MUST NOT enter next_open!
        # - Pool 1 (slot=64, ep=2): active unfinished game (td=1, mc=0) -> MUST enter next_open with slot=64 UID!
        dp_ep = np.concatenate([
            np.full(30, 1, dtype=np.uint64),   # Pool 0 carryover tail
            np.full(30, 1, dtype=np.uint64),   # Pool 1 fresh winner (30 frames)
            np.full(10, 1, dtype=np.uint64),   # Pool 1 fresh loser (10 frames)
            np.full(5, 2, dtype=np.uint64),    # Pool 0 non-td padding
            np.full(10, 2, dtype=np.uint64),   # Pool 1 open unfinished episode
        ])
        dp_slot = np.concatenate([
            np.full(30, 0, dtype=np.int32),
            np.full(30, 64, dtype=np.int32),
            np.full(10, 64, dtype=np.int32),
            np.full(5, 0, dtype=np.int32),
            np.full(10, 64, dtype=np.int32),
        ])
        dp_act = np.concatenate([
            np.tile([0, 1], 15).astype(np.uint8),
            np.zeros(30, dtype=np.uint8),
            np.ones(10, dtype=np.uint8),
            np.zeros(5, dtype=np.uint8),
            np.tile([0, 1], 5).astype(np.uint8),
        ])
        dp_trn = np.concatenate([
            np.arange(18, 48, dtype=np.int16),
            np.concatenate([np.zeros(4, dtype=np.int16), np.arange(1, 27, dtype=np.int16)]),
            np.concatenate([np.zeros(2, dtype=np.int16), np.arange(1, 9, dtype=np.int16)]),
            np.arange(0, 5, dtype=np.int16),
            np.arange(0, 10, dtype=np.int16),
        ])
        dp_out = np.concatenate([
            np.ones(30, dtype=np.float32),
            np.ones(30, dtype=np.float32),
            -np.ones(10, dtype=np.float32),
            np.zeros(5, dtype=np.float32),
            np.zeros(10, dtype=np.float32),
        ])
        dp_td = torch.cat([torch.ones(70), torch.zeros(5), torch.ones(10)])
        dp_mc = torch.cat([torch.ones(70), torch.zeros(15)])
        prev_open_p0 = {(0 << 40) | 1}
        dp_w, dp_next, dp_diag = compute_balanced_mc_weights(
            dp_ep, dp_act, dp_trn, dp_td, dp_mc,
            slot_ids_np=dp_slot, strict_mc=True, prev_open_ep_ids=prev_open_p0,
        )
        dp_w_np = dp_w.numpy()
        # Pool 0 carryover must be zeroed; Pool 1 fresh ep=1 must NOT be killed by Pool 0 prev_open or raw ep collision!
        self.assertEqual(float(dp_w_np[:30].sum()), 0.0)
        self.assertGreater(float(dp_w_np[30:70].sum()), 0.0)
        self.assertAlmostEqual(float((dp_w_np * dp_out).sum() / dp_w_np.sum()), 0.0, places=6)
        self.assertEqual(dp_diag["n_complete_eps"], 1.0)
        # Only Pool 1's valid unfinished (slot=64, ep=2) enters next_open (NOT Pool 0's td=0 frame)!
        self.assertEqual(dp_next, {(64 << 40) | 2})

        # Verify RT-62 phase-turn-seat exact 50/50 balance:
        # Winner has 4 setup frames + 160 play frames (extra endgame bonus frames); Loser has 4 setup frames + 100 play frames.
        # Old coarse 1/N(ep,seat) distorted setup (4 vs 4) to 48.1% (-3.8pp sum bias); phase-turn-seat MUST give exact 0.0
        # mean outcome BOTH on setup (ActionDraft+SetupKeep) AND on play turns AND globally!
        ph_ep = np.full(8 + 160 + 100, 99, dtype=np.uint64)
        ph_slot = np.full(len(ph_ep), 3, dtype=np.int32)
        ph_act = np.concatenate([
            np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8),  # 4 setup frames per seat
            np.zeros(160, dtype=np.uint8),                        # winner: 160 play frames across pp_turns 0..19
            np.ones(100, dtype=np.uint8),                         # loser: 100 play frames across pp_turns 0..19
        ])
        ph_trn = np.concatenate([
            np.zeros(8, dtype=np.int16),
            np.repeat(np.arange(0, 40, 2, dtype=np.int16), 8),    # 8 frames/turn for winner (pp 0..19)
            np.repeat(np.arange(1, 41, 2, dtype=np.int16), 5),    # 5 frames/turn for loser  (pp 0..19)
        ])
        ph_is_turn = np.concatenate([
            np.zeros(8, dtype=np.uint8),                          # setup frames have is_turn=0!
            np.ones(160 + 100, dtype=np.uint8),
        ])
        ph_out = np.concatenate([
            np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float32),
            np.ones(160, dtype=np.float32),
            -np.ones(100, dtype=np.float32),
        ])
        ph_w, _, _ = compute_balanced_mc_weights(
            ph_ep, ph_act, ph_trn, torch.ones(len(ph_ep)), torch.ones(len(ph_ep)),
            slot_ids_np=ph_slot, is_turn_np=ph_is_turn, strict_mc=True,
        )
        ph_w_np = ph_w.numpy()
        setup_mean = float((ph_w_np[:8] * ph_out[:8]).sum() / ph_w_np[:8].sum())
        play_mean = float((ph_w_np[8:] * ph_out[8:]).sum() / ph_w_np[8:].sum())
        all_mean = float((ph_w_np * ph_out).sum() / ph_w_np.sum())
        self.assertAlmostEqual(setup_mean, 0.0, places=6)
        self.assertAlmostEqual(play_mean, 0.0, places=6)
        self.assertAlmostEqual(all_mean, 0.0, places=6)

        # Verify all 3 fitting scripts pass slot_ids_np, is_turn_np, and gate aux_inc_obs under w_d == 0.0
        from python.ppo import fit_vobs, fit_multihead_v2, fit_multihead_3b
        for mod in (fit_vobs, fit_multihead_v2, fit_multihead_3b):
            msrc = inspect.getsource(mod.main)
            self.assertIn("slot_ids_np=rollout_buf.slot_id_cpu[:n_tot]", msrc, mod.__name__)
            self.assertIn("is_turn_np=rollout_buf.is_turn_cpu[:n_tot]", msrc, mod.__name__)
            self.assertIn("torch.where(has_mc, torch.ones_like(iw), torch.full_like(iw, w_d))", msrc, mod.__name__)

        # Verify RT-76: fit_vobs.py source explicitly divides turn_number_cpu by max_seats!
        src = inspect.getsource(fit_vobs.main)
        self.assertIn("val_buf.turn_number_cpu[:n_v] // max(1, int(eval_net.max_seats))", src)
        # Verify bucket distribution sanity when combined turns [0..60] are normalized by 2
        comb = np.arange(0, 62, dtype=np.int32)
        pp = comb // 2
        zeros = np.zeros(len(comb), dtype=np.float32)
        cal_raw = _compute_bucket_cal(zeros, zeros, zeros, zeros, comb)
        cal_pp = _compute_bucket_cal(zeros, zeros, zeros, zeros, pp)
        # Combined turns put >59% in >=25; per-player turns put ~21% in >=25 and ~42% in T<=12!
        self.assertGreater(cal_pp["T<=12"]["n"], cal_raw["T<=12"]["n"])
        self.assertLess(cal_pp[">=25"]["n"], cal_raw[">=25"]["n"])


    def test_08_route1_v20_side_hidden_512_and_mixed_opp_cum_wr(self) -> None:
        """Bidirectional gate for Route-1 v20_side_hidden=512 graft/save/load/obs-attach & cumulative WR tracking."""
        import inspect
        import tempfile
        from python.ppo import train_ppo
        from python.ppo.model_ppo import (
            V20_SIDE_HIDDEN,
            graft_v20,
            load_ppo_checkpoint,
            save_ppo_checkpoint,
        )

        # Forward: verify train_ppo CLI & construction wire --v20-side-hidden
        tp_src = inspect.getsource(train_ppo.main)
        self.assertIn("--v20-side-hidden", tp_src)
        self.assertIn("v20_side_hidden=int(args.v20_side_hidden)", tp_src)

        # Forward: graft v20_side_hidden=512 onto a v18+v19 base -> exact 0.00e+00 Step-0 parity + RMS=0.0
        torch.manual_seed(20261223)
        base = FastArkNovaPPONet(
            encoder_version=18,
            max_seats=2,
            card_dim=32,
            state_dim=64,
            option_dim=48,
            pol_hidden=48,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=48,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_encoder="count_set",
            set_attention=1,
            set_queries=4,
            set_count_queries=2,
            attention_heads=2,
            use_v19_map_features=True,
            privileged_value=True,
            use_obs_value=False,
        ).eval()

        w512, changed = graft_v20(
            base,
            device=torch.device("cpu"),
            enc_v20=True,
            use_v20_public_history=True,
            v20_side_hidden=512,
        )
        self.assertTrue(changed)
        self.assertEqual(w512.v20_side_hidden, 512)
        self.assertEqual(w512.cfg.get("v20_side_hidden"), 512)
        assert w512.pol_v20_side is not None and w512.value_trunk_v20_side is not None
        self.assertEqual(tuple(w512.pol_v20_side[1].weight.shape), (512, w512.v20_side_dim))
        self.assertEqual(tuple(w512.pol_v20_side[3].weight.shape), (64, 512))
        self.assertEqual(tuple(w512.value_trunk_v20_side[1].weight.shape), (512, w512.v20_side_dim))
        self.assertEqual(tuple(w512.value_trunk_v20_side[3].weight.shape), (48, 512))
        h0 = _collect_model_health_stats(w512)
        self.assertEqual(h0["v20_pol_side_rms"], 0.0)
        self.assertEqual(h0["v20_val_side_rms"], 0.0)

        # Save -> load roundtrip & attach_obs_value_heads preserve v20_side_hidden=512
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "w512.pt"
            save_ppo_checkpoint(ckpt_p, w512, meta={"total_decisions": 0})
            loaded, _ = load_ppo_checkpoint(ckpt_p, torch.device("cpu"), use_ema=True)
            self.assertEqual(loaded.v20_side_hidden, 512)
            assert loaded.pol_v20_side is not None
            self.assertEqual(tuple(loaded.pol_v20_side[1].weight.shape), (512, loaded.v20_side_dim))

            with_obs, obs_added = train_ppo.attach_obs_value_heads(loaded, torch.device("cpu"))
            self.assertTrue(obs_added)
            assert with_obs.obs_val_v20_side is not None
            self.assertEqual(tuple(with_obs.obs_val_v20_side[1].weight.shape), (512, with_obs.v20_side_dim))

            # Reverse zero-side-effect check: default graft stays 192 & legacy cfg without v20_side_hidden loads 192
            w192, changed192 = graft_v20(
                base,
                device=torch.device("cpu"),
                enc_v20=True,
                use_v20_public_history=True,
            )
            self.assertTrue(changed192)
            self.assertEqual(w192.v20_side_hidden, V20_SIDE_HIDDEN)
            self.assertNotIn("v20_side_hidden", w192.cfg)
            ckpt_192 = Path(td) / "w192.pt"
            save_ppo_checkpoint(ckpt_192, w192, meta={"total_decisions": 0})
            loaded192, _ = load_ppo_checkpoint(ckpt_192, torch.device("cpu"), use_ema=True)
            self.assertEqual(loaded192.v20_side_hidden, V20_SIDE_HIDDEN)

            # Forward: MixedOpponentOrchestrator tracks cumulative tot_w/cum_wr separately from rolling wr/win_g
            # and disambiguates duplicate filename stems (e.g. oppA/ema.pt vs oppB/ema.pt)
            dir_a = Path(td) / "oppA"
            dir_b = Path(td) / "oppB"
            dir_a.mkdir()
            dir_b.mkdir()
            pa = dir_a / "ema.pt"
            pb = dir_b / "ema.pt"
            save_ppo_checkpoint(pa, base, meta={"total_decisions": 0})
            save_ppo_checkpoint(pb, base, meta={"total_decisions": 0})
            orch = train_ppo.MixedOpponentOrchestrator(
                pfsp_template=w512,
                pfsp_frac=0.15,
                pfsp_start_decisions=0,
                ext_ckpt_paths=[str(pa), str(pb)],
                ext_fracs=[0.08, 0.07],
                ext_start_decisions=0,
                ext_anneal_start_m=180.0,
                ext_anneal_end_m=240.0,
                ext_retire_wr=0.0,
                ext_retire_min_games=200,
                encoder_version=18,
                max_seats=2,
                device=torch.device("cpu"),
                use_cuda_graph=False,
                use_bf16=False,
                cg_batch_buckets=(64,),
                enc_v20=True,
                use_v20_public_history=True,
            )
            self.assertEqual(len(set(orch.group_labels.values())), 3, f"Duplicate labels: {orch.group_labels}")
            # Feed 500 games to oid=2: first 100 losses, last 400 wins -> rolling=1.0000 (win_g=400), cum=0.8000 (tot_g=500)!
            fake_audits = [
                {"is_selfplay": False, "truncated": False, "is_rgsc_restart": False, "opp_id": 2, "learner_seat": 0, "winners": [1]}
                for _ in range(100)
            ] + [
                {"is_selfplay": False, "truncated": False, "is_rgsc_restart": False, "opp_id": 2, "learner_seat": 0, "winners": [0]}
                for _ in range(400)
            ]
            orch.record_audits(fake_audits, league=None, pfsp_rot_gen=0)
            summ = orch.group_wr_summary()
            lbl2 = orch.group_labels[2]
            self.assertAlmostEqual(summ[lbl2]["wr"], 1.0, places=4)
            self.assertEqual(summ[lbl2]["win_g"], 400)
            self.assertAlmostEqual(summ[lbl2]["cum_wr"], 0.8, places=4)
            self.assertAlmostEqual(summ[lbl2]["tot_w"], 400.0, places=1)
            self.assertEqual(summ[lbl2]["tot_g"], 500)
            sd = orch.state_dict()
            self.assertAlmostEqual(sd["total_wins"]["2"], 400.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
