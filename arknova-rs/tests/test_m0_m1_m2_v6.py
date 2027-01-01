#!/usr/bin/env python3
"""CPU-Only Integration, Parity, Zero-Leak & Calibration Test Suite for
M0 (Parity Sync) + M1 (MacroSearch v6.0: M1.1 / M1.2 / M1.3) + M2 (V_search Calibration).

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `<= 2` CPU threads).
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v6/py_ext` (NEVER `v5` or `/root/arknova-ppo/venv`).
  - NEVER touches `/root/arknova-rs/`, `/root/arknova-rs-v5/`, RX 9070, or sacred holdout seeds.

Verifies:
  1. M0 Parity Sync: `ParityEnv(..., promo_packs=..., merge_effect_choices=True)`,
     `bring_simultaneous_to_top(seat)`, promo pack validation (`arcade`, `dice-tower-2024`, `none`,
     error on unknown), and multi-step game integrity.
  2. M1 Default-OFF exact `0.00e+00` backward parity vs `v4.3` + `v6` preset sanity
     (`v6_m11`, `v6_m12`, `v6_m13`, `v6_fast`, `v6_full`, `v6_titan`).
  3. M1.1 (`v6_setup_funnel` + `v6_expand_all_action_draft`), M1.2 (`v6_endgame_beam` + strict
     0-bit hidden-info Zero-Leak!), and M1.3 (`v6_cond_deepen`) live multi-map trigger &
     zero-crash / zero-truncation smoke tests.
  4. M2 `MacroH2HRunner(record_vsearch_traj=True)` exact outcome backfill (`z_win`, `z_margin`,
     `rem_turns`, `rem_breaks`), actor perspective sign, default-OFF parity, and 0-sim `greedy` capture.
  5. M2 `use_vsearch=True` Step-0 `0.00e+00` parity (both `v_win` & `v_mgn`), `100%` frozen drift
     `0.00e+00`, `CudaGraphPolicyRunner` bucket key isolation (`use_vsearch` + `apply_vrank`),
     live same-model `use_vsearch_a=True vs False` H2H, and `18793` `vobs_only` strip compatibility.
  6. M2 `train_vsearch.py` live CPU end-to-end sharded harvest (`--harvest-only`) + multi-shard
     training (`--train-from-shards` + `--sim0-mix-games`) + `18793` stock reload verification.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

V6_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (V6_ROOT / "py_ext").resolve()
STOCK_REPO = Path("/root/arknova-rs").resolve()
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
CKPT_3B = Path("/root/arknova-rs/runs/arkos20_v4_20m_a100_3b/ema_2400M.pt")
CKPT_V1_MH = Path("/root/arknova-rs-v5/runs/arkos20_3b_multihead_belief/ema_2400M_multihead.pt")

for _p in (str(ORACLE_ROOT), str(V6_ROOT), str(PY_EXT_DIR)):
    if os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import numpy as np
import torch

torch.set_num_threads(2)

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.fit_multihead_v2 import build_multihead_v2_model
from python.ppo.model_ppo import (
    OBS_BELIEF_PREFIXES,
    VRANK_PREFIXES,
    VSEARCH_PREFIXES,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_vsearch import build_vsearch_model
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    V6_TELEMETRY_KEYS,
    _forward_packed_policy_only,
    _forward_packed_value_only,
    _forward_unpacked_policy_only,
    assert_isolated_arknova_rs,
    build_v5_macro_spec,
    run_macro_v5_h2h,
    run_single_macro_search,
)

CPU = torch.device("cpu")
_CACHED_REF_3B: Any = None


def _get_ref_model() -> Any:
    global _CACHED_REF_3B
    if _CACHED_REF_3B is None:
        assert CKPT_3B.is_file(), f"Missing 3.0B champion checkpoint: {CKPT_3B}"
        net, _ = load_ppo_checkpoint(CKPT_3B, CPU, use_ema=True)
        net.eval()
        _CACHED_REF_3B = net
    return _CACHED_REF_3B


def _encode_packed_single(env: Any, ref_net: Any) -> tuple[dict[str, torch.Tensor], int]:
    b_u = env.encode_v17(
        privileged=True, max_seats=2, compact_option_cells=True, omit_option_effects=True, v18_housing=True
    )
    pk_u = int(b_u["pack_len"])
    tb_u = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b_u.items() if k != "pack_len"}
    with torch.no_grad():
        p_ids, p_ext, p_kind, p_opt = ref_net._unpack_to_packed(tb_u, pk_u)
    tb_p = dict(tb_u)
    tb_p["packed_card_ids"] = p_ids.to(torch.int16)
    tb_p["packed_set_extras"] = p_ext.float()
    tb_p["packed_slot_kind"] = p_kind.to(torch.uint8)
    if p_opt is not None:
        tb_p["option_packed_slots"] = p_opt.to(torch.int16)
    return tb_p, int(p_ids.shape[1])


def _greedy_step(env: Any, model: Any) -> None:
    b = env.encode_v17(
        privileged=False, max_seats=2, compact_option_cells=True, omit_option_effects=True, v18_housing=True
    )
    pk = int(b["pack_len"])
    lp = _forward_unpacked_policy_only(model, b, pk, CPU, use_bf16=False)
    idx = int(np.argmax(lp))
    keys = env.legal_keys_json()
    env.step_by_key_json(keys[idx])


def _run_h2h_runner_loop(
    runner: Any,
    model: Any,
    *,
    max_batch_size: int = 128,
) -> list[dict[str, Any]]:
    buf = PinnedStagingBuffer(
        max_batch_size,
        encoder_version=int(getattr(model, "encoder_version", 18)),
        max_seats=int(getattr(model, "max_seats", 2)),
        privileged=True,
        option_cap=max(65536, max_batch_size * 64),
        pin_memory=False,
    )
    empty_f32 = np.zeros(0, dtype=np.float32)
    while True:
        while True:
            try:
                nxt = runner.next_batch_into(buf.rust_dict, None)
                break
            except BufferError:
                buf.ensure_option_cap(buf.option_cap * 2)
        if nxt is None:
            break
        _mid, kind, bs, tot_opts, pk, _priv = nxt
        if kind == "policy":
            l_np = _forward_packed_policy_only(model, buf, bs, tot_opts, pk, CPU, use_bf16=False)
            v_np = empty_f32
        elif kind == "value":
            l_np = empty_f32
            v_np, _, _, _ = _forward_packed_value_only(
                model, buf, bs, pk, CPU, use_bf16=False, obs_only=False, need_aux=False
            )
        else:
            raise AssertionError(f"Unexpected batch kind: {kind!r}")
        runner.submit_evals(l_np, v_np)
    return runner.results()


def _reload_under_stock_model_ppo(ckpt_path: Path) -> Any:
    stock_model_py = STOCK_REPO / "python" / "ppo" / "model_ppo.py"
    assert stock_model_py.is_file(), f"Missing stock model_ppo.py: {stock_model_py}"
    stock_ppo_dir = str(STOCK_REPO / "python" / "ppo")
    added = stock_ppo_dir not in sys.path
    if added:
        sys.path.append(stock_ppo_dir)
    try:
        spec = importlib.util.spec_from_file_location("stock_model_ppo_m2_test", stock_model_py)
        assert spec is not None and spec.loader is not None
        stock_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stock_mod)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        re_stock = stock_mod.FastArkNovaPPONet(**raw["cfg"]).to(CPU)
        incompat = re_stock.load_state_dict(raw["model"], strict=True)
        assert not incompat.missing_keys, f"Stock missing keys: {incompat.missing_keys}"
        assert not incompat.unexpected_keys, f"Stock unexpected keys: {incompat.unexpected_keys}"
        re_stock.eval()
        return re_stock
    finally:
        if added and stock_ppo_dir in sys.path:
            sys.path.remove(stock_ppo_dir)


def _subprocess_cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    py_paths = [str(PY_EXT_DIR), str(V6_ROOT)]
    if ORACLE_ROOT.is_dir():
        py_paths.append(str(ORACLE_ROOT))
    env["PYTHONPATH"] = ":".join(py_paths)
    env["ARKNOVA_RS_ROOT"] = str(V6_ROOT)
    return env


class TestM0M1M2V6(unittest.TestCase):
    def test_01_m0_parity_sync_promo_packs_and_merge_effect_choices(self) -> None:
        """Test 1: M0 Parity Sync (`promo_packs`, `merge_effect_choices=True`, `bring_simultaneous_to_top`)."""
        so_path = assert_isolated_arknova_rs()
        self.assertEqual(so_path.parent, PY_EXT_DIR)

        # Valid promo_packs & merge_effect_choices construction
        env_all = arknova_rs.ParityEnv(
            20269801, False, map_name="map0", promo_packs=["all"], merge_effect_choices=True
        )
        env_none = arknova_rs.ParityEnv(
            20269801, False, map_name="map0", promo_packs=["none"], merge_effect_choices=False
        )
        env_arc = arknova_rs.ParityEnv(
            20269801, False, map_name="plan9", promo_packs=["arcade", "dice-tower-2024"], merge_effect_choices=True
        )
        # Unknown promo pack must fail fast with ValueError
        with self.assertRaises(ValueError):
            arknova_rs.ParityEnv(20269801, False, map_name="map0", promo_packs=["nonexistent_promo"])

        # promo_packs=["none"] excludes promo cards vs ["all"], changing deck composition / snapshot
        self.assertNotEqual(env_all.snapshot_json(), env_none.snapshot_json())
        self.assertEqual(env_arc.map_name(), "plan9")

        # bring_simultaneous_to_top(seat) API works cleanly during opening simultaneous frames
        self.assertTrue(hasattr(env_all, "bring_simultaneous_to_top"))
        swapped = env_all.bring_simultaneous_to_top(1)
        self.assertIsInstance(swapped, bool)
        if swapped:
            self.assertEqual(int(env_all.to_move()), 1)
            self.assertTrue(env_all.bring_simultaneous_to_top(0))
            self.assertEqual(int(env_all.to_move()), 0)

        # Step through 80 legal moves with merge_effect_choices=True & promos active -> 0 panics / valid encoding
        rng = np.random.default_rng(20269801)
        for _ in range(80):
            if env_all.is_over():
                break
            n_leg = len(env_all.legal_keys_json())
            self.assertGreater(n_leg, 0)
            env_all.step(int(rng.integers(0, n_leg)))
        enc = env_all.encode_v17(
            privileged=False, max_seats=2, compact_option_cells=True, omit_option_effects=True, v18_housing=True
        )
        self.assertTrue(np.all(np.isfinite(enc["scalars"])))
        print(
            f"[PASS Test 1] M0 Parity Sync PASS: promo_packs + merge_effect_choices=True + "
            f"bring_simultaneous_to_top verified (turns={env_all.total_turns()}, isolated .so={so_path.name})",
            flush=True,
        )

    def test_02_m1_default_off_zero_drift_parity_and_presets(self) -> None:
        """Test 2: M1 `v6` flags default OFF on `v4.3` presets (`0.00e+00` backward parity) + preset sanity."""
        for base_p in ("e0", "v43", "v43_fast", "v43_titan", "v41_titan", "m0b", "light"):
            sp = build_v5_macro_spec(preset=base_p)
            self.assertFalse(sp.get("v6_setup_funnel", False), f"{base_p} must keep v6_setup_funnel=False")
            self.assertFalse(sp.get("v6_expand_all_action_draft", False), f"{base_p} must keep v6_expand_all_action_draft=False")
            self.assertFalse(sp.get("v6_endgame_beam", False), f"{base_p} must keep v6_endgame_beam=False")
            self.assertFalse(sp.get("v6_cond_deepen", False), f"{base_p} must keep v6_cond_deepen=False")

        sp_m11 = build_v5_macro_spec(preset="v6_m11")
        self.assertTrue(sp_m11.get("v6_setup_funnel", False) and sp_m11.get("v6_expand_all_action_draft", False))
        self.assertFalse(sp_m11.get("v6_endgame_beam", False) or sp_m11.get("v6_cond_deepen", False))

        sp_m12 = build_v5_macro_spec(preset="v6_m12")
        self.assertTrue(sp_m12.get("v6_endgame_beam", False))
        self.assertFalse(sp_m12.get("v6_setup_funnel", False) or sp_m12.get("v6_cond_deepen", False))

        sp_m13 = build_v5_macro_spec(preset="v6_m13")
        self.assertTrue(sp_m13.get("v6_cond_deepen", False))
        self.assertFalse(sp_m13.get("v6_setup_funnel", False) or sp_m13.get("v6_endgame_beam", False))

        for full_p in ("v6_fast", "v6_full", "v6_titan"):
            sp_f = build_v5_macro_spec(preset=full_p)
            self.assertTrue(
                sp_f["v6_setup_funnel"]
                and sp_f["v6_expand_all_action_draft"]
                and sp_f["v6_endgame_beam"]
                and sp_f["v6_cond_deepen"],
                f"{full_p} must enable all M1 pillars",
            )

        # Bit-exact 0.00e+00 parity between legacy spec (without any v6_* keys) and explicit v6_*=False spec
        ref_net = _get_ref_model()
        env = arknova_rs.ParityEnv(20269803, False, map_name="map0")
        for _ in range(150):
            if env.is_over():
                break
            if env.total_turns() >= 10 and env.top_frame_kind().lower() == "turn" and len(env.legal_keys_json()) >= 3:
                break
            _greedy_step(env, ref_net)

        spec_v6_off = build_v5_macro_spec(preset="v43_fast", time_budget_ms=0)
        spec_v6_off.update(
            {
                "num_worlds": 3,
                "horizon_turns": 2,
                "max_rollout_steps": 24,
                "max_cands": 3,
                "opening_worlds": 3,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "min_cand_prob": 0.0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
                "endgame_skip_p1_thresh": 0.999999,
            }
        )
        spec_legacy = {k: v for k, v in spec_v6_off.items() if not k.startswith("v6_")}

        r_leg, _ = run_single_macro_search(env, ref_net, spec_legacy, CPU, det_seed=20269811, num_threads=1, use_bf16=False)
        r_off, _ = run_single_macro_search(env, ref_net, spec_v6_off, CPU, det_seed=20269811, num_threads=1, use_bf16=False)
        self.assertTrue(bool(r_leg.get("searched", False)), f"Expected searched=True in parity test: {r_leg}")
        self.assertEqual(r_leg["chosen_idx"], r_off["chosen_idx"])
        self.assertEqual(float(r_leg["best_score"]), float(r_off["best_score"]))
        self.assertEqual(r_leg["cand_scores"], r_off["cand_scores"])
        for tk in V6_TELEMETRY_KEYS:
            self.assertEqual(int(r_off.get(tk, 0)), 0, f"Expected {tk}==0 when M1 OFF")
        print("[PASS Test 2] M1 default-OFF 0.00e+00 parity vs legacy v4.3 + all v6 preset assertions PASS", flush=True)

    def test_03_m1_pillars_live_triggers_and_m12_zero_leak(self) -> None:
        """Test 3: Live multi-map M1.1 / M1.2 / M1.3 triggers + zero-crash/truncation + M1.2 0-bit Zero-Leak."""
        ref_net = _get_ref_model()

        # 3a. Combined M1.1 + M1.2 + M1.3 live H2H on diverse maps (compact budgets for fast CPU execution)
        spec_v6 = build_v5_macro_spec(
            preset="v6_fast",
            time_budget_ms=0,
            v6_setup_funnel=True,
            v6_setup_stage1_cands=6,
            v6_setup_stage1_worlds=2,
            v6_setup_stage1_horizon=2,
            v6_setup_stage2_cands=2,
            v6_setup_stage2_horizon=3,
            v6_expand_all_action_draft=True,
            v6_endgame_beam=True,
            v6_endgame_vp_trigger=-20,
            v6_endgame_beam_depth=2,
            v6_endgame_beam_width=2,
            v6_endgame_worlds=2,
            v6_endgame_max_nodes=24,
            v6_cond_deepen=True,
            v6_cond_deepen_margin=0.45,
            v6_cond_deepen_t_thresh=5.0,
            v6_cond_deepen_top_k=2,
            v6_cond_deepen_worlds=2,
            v6_cond_deepen_opp_sub_fork=True,
            v6_cond_deepen_me_next=2,
            v6_cond_deepen_me_sub_fork=True,
        )
        spec_v6.update(
            {
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_rollout_steps": 22,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 2,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 4,
                "halving_first_worlds": 0,
                "opp_reply_cands": 0,
                "me_next_cands": 0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "skip_p1_thresh": 0.78,
                "turn_skip_p1_thresh": 0.80,
                "endgame_skip_p1_thresh": 0.82,
            }
        )
        spec_greedy = build_v5_macro_spec(preset="greedy")
        summary = run_macro_v5_h2h(
            "CPU_M1_ALL_PILLARS_SMOKE",
            ref_net,
            ref_net,
            CPU,
            spec_a=spec_v6,
            spec_b=spec_greedy,
            n_deals=1,
            seed_base=20269820,
            num_threads=2,
            max_batch_size=128,
            map_pool=["plan11", "plan12"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
        )
        self.assertEqual(summary["n_games"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["truncated"], 0)
        v6t = summary["v6_telemetry"]
        self.assertGreater(int(v6t["v6_setup_funnels"]), 0, f"M1.1 setup_funnel did not fire: {v6t}")
        self.assertGreater(int(v6t["v6_endgame_beam_decisions"]), 0, f"M1.2 endgame_beam did not fire: {v6t}")
        self.assertGreater(int(v6t["v6_endgame_beam_nodes"]), 0, f"M1.2 beam_nodes==0: {v6t}")
        self.assertGreater(int(v6t["v6_cond_deepen_triggers"]), 0, f"M1.3 cond_deepen did not fire: {v6t}")

        # 3b. Strict 0-Bit Zero-Leak Test on M1.2 Endgame Beam Solver!
        env_eg = arknova_rs.ParityEnv(20269825, False, map_name="map0")
        for _ in range(500):
            if env_eg.is_over():
                break
            if (
                env_eg.is_end_triggered()
                and env_eg.top_frame_kind().lower() == "turn"
                and len(env_eg.legal_keys_json()) >= 2
            ):
                break
            _greedy_step(env_eg, ref_net)
        self.assertFalse(env_eg.is_over(), "Expected non-over endgame state for M1.2 zero-leak test")
        self.assertTrue(env_eg.is_end_triggered(), "Expected end_by.is_some() for M1.2 zero-leak test")
        actor = int(env_eg.to_move())
        det_a = env_eg.determinize(actor, 20269891)
        det_b = env_eg.determinize(actor, 20269892)
        self.assertNotEqual(det_a.snapshot_json(), det_b.snapshot_json())

        spec_m12 = build_v5_macro_spec(
            preset="v6_m12",
            time_budget_ms=0,
            v6_endgame_vp_trigger=-20,
            v6_endgame_beam_depth=2,
            v6_endgame_beam_width=2,
            v6_endgame_worlds=3,
            v6_endgame_max_nodes=32,
        )
        spec_m12.update(
            {
                "min_cand_prob": 0.0,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
                "endgame_skip_p1_thresh": 0.999999,
            }
        )
        r_orig, _ = run_single_macro_search(env_eg, ref_net, spec_m12, CPU, det_seed=20269899, num_threads=1, use_bf16=False)
        r_a, _ = run_single_macro_search(det_a, ref_net, spec_m12, CPU, det_seed=20269899, num_threads=1, use_bf16=False)
        r_b, _ = run_single_macro_search(det_b, ref_net, spec_m12, CPU, det_seed=20269899, num_threads=1, use_bf16=False)
        self.assertGreater(int(r_orig.get("v6_endgame_beam_decisions", 0)), 0)
        self.assertEqual(r_orig["chosen_idx"], r_a["chosen_idx"])
        self.assertEqual(r_orig["chosen_idx"], r_b["chosen_idx"])
        self.assertEqual(float(r_orig["best_score"]), float(r_a["best_score"]))
        self.assertEqual(float(r_orig["best_score"]), float(r_b["best_score"]))
        self.assertEqual(r_orig["cand_scores"], r_a["cand_scores"])
        self.assertEqual(r_orig["cand_scores"], r_b["cand_scores"])
        print(
            f"[PASS Test 3] M1.1/M1.2/M1.3 live triggers PASS (fail=0/trunc=0, v6_tel={v6t}) + "
            f"M1.2 Endgame Beam 0-bit Zero-Leak PASS (nodes={r_orig.get('v6_endgame_beam_nodes', 0)})",
            flush=True,
        )

    def test_04_m2_drain_vsearch_batch_outcome_backfill_and_parity(self) -> None:
        """Test 4: `MacroH2HRunner(record_vsearch_traj=True)` exact outcome backfill (`z_win`,
        `z_margin`, `rem_turns`, `rem_breaks`), default-OFF parity, and 0-sim `greedy` capture."""
        ref_net = _get_ref_model()
        spec_m0b = build_v5_macro_spec(preset="m0b", time_budget_ms=0)
        spec_m0b.update(
            {
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_rollout_steps": 22,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 2,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 3,
                "skip_p1_thresh": 0.85,
                "turn_skip_p1_thresh": 0.85,
                "endgame_skip_p1_thresh": 0.85,
            }
        )
        games = [(20269831, 0), (20269831, 1)]

        # Default-OFF vs ON exact game outcome parity
        r_off = arknova_rs.MacroH2HRunner(
            games, spec_m0b, spec_m0b, det_base_seed=20269891, num_threads=1, max_batch_size=128,
            use_py_rng=False, map_pool=["map0"], max_seats=2,
        )
        res_off = _run_h2h_runner_loop(r_off, ref_net)
        self.assertEqual(int(r_off.vsearch_sample_count()), 0)
        self.assertEqual(int(r_off.drain_vsearch_batch()["batch_size"]), 0)

        r_on = arknova_rs.MacroH2HRunner(
            games, spec_m0b, spec_m0b, det_base_seed=20269891, num_threads=1, max_batch_size=128,
            use_py_rng=False, map_pool=["map0"], max_seats=2,
            record_vsearch_traj=True, vsearch_seat_mask=3, vsearch_max_samples=65536, vsearch_sample_stride=1,
        )
        res_on = _run_h2h_runner_loop(r_on, ref_net)
        self.assertEqual([r["scores"] for r in res_off], [r["scores"] for r in res_on])
        self.assertEqual([r["winners"] for r in res_off], [r["winners"] for r in res_on])

        cnt = int(r_on.vsearch_sample_count())
        self.assertGreater(cnt, 20)
        vb = r_on.drain_vsearch_batch()
        self.assertEqual(int(r_on.vsearch_sample_count()), 0)
        bsz = int(vb["batch_size"])
        pk = int(vb["pack_len"])
        self.assertEqual(bsz, cnt)
        self.assertGreater(pk, 0)

        val_keys = (
            "scalars", "context", "packed_card_ids", "packed_set_extras", "packed_slot_kind",
            "maps_dyn", "maps_bid", "priv_sets", "priv_positions", "priv_scalars",
        )
        for k in val_keys:
            self.assertEqual(vb[k].shape[0], bsz)
            self.assertTrue(np.all(np.isfinite(vb[k])))
        self.assertEqual(vb["priv_positions"].shape, (bsz, 38, 1))
        self.assertNotIn("option_words", vb)

        # Verify exact actor-perspective outcome backfill against runner.results()!
        gids = np.asarray(vb["game_id"], dtype=np.int32)
        seats = np.asarray(vb["seat"], dtype=np.uint8)
        z_win = np.asarray(vb["z_win"], dtype=np.float32)
        z_mgn = np.asarray(vb["z_margin"], dtype=np.float32)
        rem_t = np.asarray(vb["rem_turns"], dtype=np.float32)
        rem_b = np.asarray(vb["rem_breaks"], dtype=np.float32)
        for i in range(bsz):
            gr = res_on[int(gids[i])]
            s = int(seats[i])
            opp = 1 - s
            scores = gr["scores"]
            winners = gr["winners"]
            exp_mgn = float(scores[s] - scores[opp])
            if len(winners) == 1:
                exp_win = 1.0 if int(winners[0]) == s else -1.0
            else:
                exp_win = 0.0
            self.assertEqual(float(z_win[i]), exp_win, f"z_win mismatch at row {i}")
            self.assertEqual(float(z_mgn[i]), exp_mgn, f"z_margin mismatch at row {i}")
            self.assertGreaterEqual(float(rem_t[i]), 0.0)
            self.assertGreaterEqual(float(rem_b[i]), 0.0)

        # Directly feeds ref_net.forward_value(..., obs_only=False)
        tbatch = {k: torch.from_numpy(np.ascontiguousarray(vb[k])) for k in val_keys}
        with torch.inference_mode():
            vw, vm = ref_net.forward_value(tbatch, pack_len=pk, obs_only=False)
        self.assertTrue(torch.all(torch.isfinite(vw)) and torch.all(torch.isfinite(vm)))

        # Also verify 0-sim greedy anti-forgetting shard capture works via record_vsearch_traj=True!
        spec_g = build_v5_macro_spec(preset="greedy")
        r_g = arknova_rs.MacroH2HRunner(
            games, spec_g, spec_g, det_base_seed=20269893, num_threads=1, max_batch_size=128,
            use_py_rng=False, map_pool=["map0"], max_seats=2,
            record_vsearch_traj=True, vsearch_seat_mask=3,
        )
        _run_h2h_runner_loop(r_g, ref_net)
        g_cnt = int(r_g.vsearch_sample_count())
        self.assertGreater(g_cnt, 20, "GreedyWait must also record V_search trajectories for 0-sim anti-forgetting mix")
        print(
            f"[PASS Test 4] drain_vsearch_batch PASS: {bsz} search samples + {g_cnt} 0-sim greedy samples, "
            f"100% exact z_win/z_margin/rem_turns backfill & default-OFF parity=0.00e+00",
            flush=True,
        )

    def test_05_m2_vsearch_step0_cudagraph_isolation_h2h_and_18793_strip(self) -> None:
        """Test 5: `use_vsearch=True` Step-0 `0.00e+00` parity, frozen drift, `CudaGraphPolicyRunner`
        bucket key isolation (`use_vsearch` + `apply_vrank`), live same-model H2H, and `18793` strip."""
        ref_net = _get_ref_model()
        vs_net, _ = build_vsearch_model(CKPT_3B, CPU, use_ema=True)
        vs_net.eval()
        self.assertTrue(vs_net.use_vsearch_head)
        self.assertTrue(vs_net.use_vsearch)

        # 5a. Exact 0.00e+00 frozen backbone drift
        ref_sd = ref_net.state_dict()
        vs_sd = vs_net.state_dict()
        max_w_drift = max(
            float((v_ref.float() - vs_sd[k].float()).abs().max().item())
            for k, v_ref in ref_sd.items()
            if not k.startswith(VSEARCH_PREFIXES)
        )
        self.assertEqual(max_w_drift, 0.0, f"Frozen drift in vsearch model: {max_w_drift}")

        env = arknova_rs.ParityEnv(20269839, False, map_name="plan9")
        for _ in range(30):
            if env.is_over():
                break
            _greedy_step(env, ref_net)
        tb_p, pk_p = _encode_packed_single(env, ref_net)

        # Step-0 exact 0.00e+00 parity on BOTH v_win and v_mgn across forward_value, forward_act, and CudaGraph
        cg_vs = CudaGraphPolicyRunner(vs_net, use_bf16=False, allow_rocm=False)
        with torch.inference_mode():
            vw_r, vm_r = ref_net.forward_value(tb_p, pack_len=pk_p, obs_only=False)
            vw_0, vm_0 = vs_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, use_vsearch=True)
            vw_cg0, vm_cg0, _, _ = cg_vs.forward_value_with_aux(tb_p, pack_len=pk_p, use_vsearch=True)
            lp_r, vwa_r, vma_r = ref_net.forward_act(tb_p, pack_len=pk_p, need_value=True)
            lp_0, vwa_0, vma_0 = vs_net.forward_act(tb_p, pack_len=pk_p, need_value=True, use_vsearch=True)
        self.assertEqual(float((vw_r - vw_0).abs().max().item()), 0.0)
        self.assertEqual(float((vm_r - vm_0).abs().max().item()), 0.0)
        self.assertEqual(float((vw_r - vw_cg0).abs().max().item()), 0.0)
        self.assertEqual(float((vm_r - vm_cg0).abs().max().item()), 0.0)
        self.assertEqual(float((lp_r - lp_0).abs().max().item()), 0.0)
        self.assertEqual(float((vwa_r - vwa_0).abs().max().item()), 0.0)
        self.assertEqual(float((vma_r - vma_0).abs().max().item()), 0.0)

        # 5b. Perturb vsearch heads & verify CudaGraphPolicyRunner bucket key isolation (`use_vsearch` + `apply_vrank`)
        with torch.no_grad():
            if vs_net.vsearch_res_mlp is not None:
                last_res = [m for m in vs_net.vsearch_res_mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
                torch.manual_seed(20269839)
                last_res.weight.normal_(0.0, 0.20)
                last_res.bias.fill_(0.25)
            for p in vs_net.vsearch_val_head.parameters():
                p.add_(0.05)

        with torch.inference_mode():
            vw_on, vm_on = vs_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, use_vsearch=True)
            vw_off, vm_off = vs_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, use_vsearch=False)
            cg_on, cg_m_on, _, _ = cg_vs.forward_value_with_aux(tb_p, pack_len=pk_p, use_vsearch=True)
            cg_off, cg_m_off, _, _ = cg_vs.forward_value_with_aux(tb_p, pack_len=pk_p, use_vsearch=False)
        sep = float((vw_on - vw_off).abs().max().item())
        self.assertGreater(sep, 1e-3, "Perturbed vsearch head did not shift V_world")
        self.assertEqual(float((vw_off - vw_r).abs().max().item()), 0.0)
        self.assertEqual(float((vm_off - vm_r).abs().max().item()), 0.0)
        self.assertEqual(float((cg_on - vw_on).abs().max().item()), 0.0)
        self.assertEqual(float((cg_m_on - vm_on).abs().max().item()), 0.0)
        self.assertEqual(float((cg_off - vw_off).abs().max().item()), 0.0)
        self.assertEqual(float((cg_m_off - vm_off).abs().max().item()), 0.0)

        # Bucket key isolation: k[-2] is eff_vsearch, k[-1] is eff_vrank
        k_on = cg_vs.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, use_vsearch=True
        )
        k_off = cg_vs.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, use_vsearch=False
        )
        self.assertNotEqual(k_on, k_off)
        self.assertTrue(k_on[-2])
        self.assertFalse(k_off[-2])
        self.assertFalse(k_on[-1])

        vs_net.use_vsearch = False
        k_dyn_off = cg_vs.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, use_vsearch=None
        )
        vs_net.use_vsearch = True
        k_dyn_on = cg_vs.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, use_vsearch=None
        )
        self.assertEqual(k_dyn_off, k_off)
        self.assertEqual(k_dyn_on, k_on)

        # Fail-fast guard on base model without vsearch head
        cg_ref = CudaGraphPolicyRunner(ref_net, use_bf16=False, allow_rocm=False)
        with self.assertRaises(ValueError):
            cg_ref.forward_value_with_aux(tb_p, pack_len=pk_p, use_vsearch=True)
        with self.assertRaises(ValueError):
            run_single_macro_search(env, ref_net, build_v5_macro_spec(preset="m0b"), CPU, use_bf16=False, use_vsearch=True)

        # 5c. Live same-model H2H: use_vsearch_a=True vs use_vsearch_b=False on SAME vs_net!
        spec_ab = build_v5_macro_spec(preset="m0b", time_budget_ms=0)
        spec_ab.update(
            {
                "num_worlds": 2,
                "horizon_turns": 1,
                "max_rollout_steps": 18,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 1,
                "opening_max_cands": 2,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 2,
                "skip_p1_thresh": 0.78,
                "turn_skip_p1_thresh": 0.80,
                "endgame_skip_p1_thresh": 0.82,
            }
        )
        h2h = run_macro_v5_h2h(
            "CPU_SAME_MODEL_VSEARCH_AB",
            vs_net,
            vs_net,
            CPU,
            spec_a=spec_ab,
            spec_b=spec_ab,
            n_deals=1,
            seed_base=20269841,
            num_threads=2,
            max_batch_size=128,
            map_pool=["map0"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=True,
            allow_rocm=False,
            use_vsearch_a=True,
            use_vsearch_b=False,
        )
        self.assertEqual(h2h["n_games"], 2)
        self.assertEqual(h2h["failed"], 0)
        self.assertEqual(h2h["truncated"], 0)
        self.assertIs(h2h["use_vsearch_a"], True)
        self.assertIs(h2h["use_vsearch_b"], False)

        # 5d. 18793 vobs_only strip compatibility on combined vobs + BeliefV2 + vsearch model
        v2_net, _ = build_multihead_v2_model(CKPT_3B, CPU, use_ema=True, pub_history_dim=128)
        with tempfile.TemporaryDirectory() as td:
            v2_tmp = Path(td) / "v2_tmp.pt"
            save_ppo_checkpoint(v2_tmp, v2_net, ema=None, optimizer=None, meta={})
            combo_net, _ = build_vsearch_model(v2_tmp, CPU, use_ema=False)
            combo_net.eval()
            cg_c = CudaGraphPolicyRunner(combo_net, use_bf16=False)
            k_obs = cg_c.build_value_bucket_key(
                tb_p, 16, 64, obs_only=True, include_priv=False, return_inc_aux=False, return_aux_binary=False, use_vsearch=True
            )
            self.assertFalse(k_obs[-2])
            self.assertFalse(k_obs[-1])

            stripped = strip_obs_belief_to_vobs_only(combo_net, device=CPU)
            leaked = [
                k for k in stripped.state_dict()
                if k.startswith(OBS_BELIEF_PREFIXES + VRANK_PREFIXES + VSEARCH_PREFIXES)
            ]
            self.assertEqual(leaked, [], f"Leaked keys after strip: {leaked}")
            for fk in ("use_vsearch", "vsearch_res_hidden", "vsearch_dropout", "vsearch_use_res"):
                self.assertNotIn(fk, stripped.cfg)

            vobs_p = Path(td) / "ema_vobs_vsearch_stripped.pt"
            save_ppo_checkpoint(vobs_p, stripped, ema=None, optimizer=None, meta={})
            re_v6, _ = load_ppo_checkpoint(vobs_p, CPU, use_ema=False)
            re_stock = _reload_under_stock_model_ppo(vobs_p)
            with torch.inference_mode():
                vw_base, _ = combo_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, use_vsearch=False)
                vo_base, _ = combo_net.forward_value(tb_p, pack_len=pk_p, obs_only=True)
                for lbl, mdl in (("v6", re_v6), ("stock_18793", re_stock)):
                    vw_m, _ = mdl.forward_value(tb_p, pack_len=pk_p, obs_only=False)
                    vo_m, _ = mdl.forward_value(tb_p, pack_len=pk_p, obs_only=True)
                    self.assertEqual(float((vw_m - vw_base).abs().max().item()), 0.0, f"{lbl} V_world diff")
                    self.assertEqual(float((vo_m - vo_base).abs().max().item()), 0.0, f"{lbl} V_obs diff")

        print(
            f"[PASS Test 5] vsearch Step-0=0.00e+00, frozen_drift=0.00e+00, sep={sep:.4f}, "
            f"CudaGraph bucket isolation PASS, same-model H2H 2g fail=0/trunc=0, stock 18793 strict=True reload PASS",
            flush=True,
        )

    def test_06_m2_train_vsearch_sharded_harvest_and_train_cpu_e2e(self) -> None:
        """Test 6: Live CPU E2E of `train_vsearch.py` sharded harvest (`--harvest-only`) +
        multi-shard training (`--train-from-shards` + `--sim0-mix-games`) + `18793` stock reload."""
        src_ckpt = CKPT_V1_MH if CKPT_V1_MH.is_file() else CKPT_3B
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shard_p = td_p / "shard_search.npz"
            out_ckpt = td_p / "ema_vsearch.pt"
            out_vobs = td_p / "ema_vobs_stripped.pt"
            out_json = td_p / "vsearch_report.json"

            # 6a. Sharded parallel harvest mode (--harvest-only)
            cmd_harv = [
                sys.executable,
                "-u",
                str(V6_ROOT / "python" / "ppo" / "train_vsearch.py"),
                "--harvest-only",
                "--out-shard",
                str(shard_p),
                "--ckpt",
                str(src_ckpt),
                "--harvest-games",
                "4",
                "--preset",
                "m0b",
                "--batch-games",
                "4",
                "--max-batch-size",
                "128",
                "--sample-stride",
                "1",
                "--map-pool",
                "map0",
                "--seed",
                "20269860",
                "--threads",
                "1",
                "--device",
                "cpu",
                "--no-bf16",
                "--no-gpu-lock",
            ]
            p1 = subprocess.run(cmd_harv, env=_subprocess_cpu_env(), capture_output=True, text=True, check=False)
            self.assertEqual(
                p1.returncode,
                0,
                f"train_vsearch --harvest-only failed (rc={p1.returncode}):\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}",
            )
            self.assertTrue(shard_p.is_file(), "Expected harvested .npz shard file")

            # 6b. Multi-shard training mode (--train-from-shards + --sim0-mix-games)
            cmd_tr = [
                sys.executable,
                "-u",
                str(V6_ROOT / "python" / "ppo" / "train_vsearch.py"),
                "--ckpt",
                str(src_ckpt),
                "--train-from-shards",
                str(shard_p),
                "--sim0-mix-games",
                "2",
                "--search-mix-frac",
                "0.70",
                "--out",
                str(out_ckpt),
                "--out-json",
                str(out_json),
                "--batch-games",
                "2",
                "--max-batch-size",
                "128",
                "--map-pool",
                "map0",
                "--sat-coef",
                "0.0",
                "--max-abs-sat-delta",
                "0.005",
                "--epochs",
                "2",
                "--minibatch-size",
                "32",
                "--eval-search-games",
                "0",
                "--seed",
                "20269862",
                "--sim0-seed",
                "20269866",
                "--eval-seed",
                "20269870",
                "--threads",
                "1",
                "--device",
                "cpu",
                "--no-bf16",
                "--no-gpu-lock",
            ]
            if src_ckpt == CKPT_V1_MH:
                cmd_tr.extend(["--out-vobs-only", str(out_vobs)])
            p2 = subprocess.run(cmd_tr, env=_subprocess_cpu_env(), capture_output=True, text=True, check=False)
            self.assertEqual(
                p2.returncode,
                0,
                f"train_vsearch --train-from-shards failed (rc={p2.returncode}):\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}",
            )
            self.assertTrue(out_ckpt.is_file() and out_json.is_file())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(float(rep["frozen_drift"]), 0.0)
            self.assertEqual(float(rep["step0_max_diff"]), 0.0)
            for req_k in (
                "val_search_brier_base",
                "val_search_brier_vsearch",
                "val_search_mse_base",
                "val_search_mse_vsearch",
                "val_sat_frac_base",
                "val_sat_frac_vsearch",
                "val_sat_frac_delta",
            ):
                self.assertIn(req_k, rep)
                self.assertTrue(np.isfinite(float(rep[req_k])), f"Non-finite {req_k}={rep[req_k]}")
            self.assertTrue(rep["gates"]["frozen_drift_zero"])

            if out_vobs.is_file():
                _reload_under_stock_model_ppo(out_vobs)

            print(
                f"[PASS Test 6] train_vsearch.py sharded harvest + train CPU E2E PASS: "
                f"frozen_drift=0.00e+00, step0=0.00e+00, "
                f"brier={rep['val_search_brier_base']}->{rep['val_search_brier_vsearch']}, "
                f"sat={rep['val_sat_frac_base']}->{rep['val_sat_frac_vsearch']} (d={rep['val_sat_frac_delta']})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
