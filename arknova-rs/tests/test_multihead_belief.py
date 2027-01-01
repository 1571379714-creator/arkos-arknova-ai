#!/usr/bin/env python3
"""CPU-Only Integration & Zero-Leak Test Suite for Route 1 + Route 2:
Unified Frozen Multi-Head Pack (`V_obs + aux_inc_obs + 17-way BeliefFinal + 16-way BeliefHand + S2 ValErr`)
and `MacroSearch` Learned-Belief + S2 Adaptive World Allocation Integration.

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `<= 2` CPU threads).
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v5/py_ext` (NEVER `/root/arknova-ppo/venv`).
  - NEVER touches `/root/arknova-rs/`, `/root/arknova-rs-u19-v43/`, RX 9070, or sacred holdout seeds.
  - Works seamlessly BOTH pre-`.so`-swap (while Track A runs, testing full Python `root_belief`
    dispatch via protocol-exact harness stub + real `ema_2400M.pt` backward parity) AND post-`.so`-swap
    (auto-activating full live Rust `MacroSearcher` + `MacroH2HRunner` E2E!).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

V5_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = (V5_ROOT / "py_ext").resolve()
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

for _p in (str(ORACLE_ROOT), str(V5_ROOT), str(PY_EXT_DIR)):
    if os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import numpy as np
import torch

torch.set_num_threads(2)

import arknova_rs
from python.ppo.fit_multihead_3b import (
    BELIEF_FINAL_DIM,
    BELIEF_HAND_DIM,
    SLICE_FINAL_KIND,
    SLICE_OPP_PUBLIC_HAND_KIND,
    build_belief_targets,
    build_multihead_model,
    load_canonical_belief_metadata,
    subtract_multiset_hidden_hand,
)
from python.ppo.model_ppo import (
    OBS_BELIEF_PREFIXES,
    OBS_MULTIHEAD_PREFIXES,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    BELIEF_TELEMETRY_KEYS,
    _assert_has_obs_belief,
    _forward_root_belief_tensors,
    _forward_unpacked_policy_only,
    assert_isolated_arknova_rs,
    build_v5_macro_spec,
    estimate_root_vobs_winrate,
    run_macro_v5_h2h,
    run_single_macro_search,
)

CPU = torch.device("cpu")
EXPECTED_FINAL_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 236, 237, 238, 239, 240, 241]

_CACHED_REF_3B: Any = None
_CACHED_MH_3B: Any = None


def _get_ref_and_mh_models() -> tuple[Any, Any]:
    global _CACHED_REF_3B, _CACHED_MH_3B
    if _CACHED_REF_3B is None:
        assert CKPT_3B.is_file(), f"Missing 3.0B champion checkpoint: {CKPT_3B}"
        ref_net, _ = load_ppo_checkpoint(CKPT_3B, CPU, use_ema=True)
        ref_net.eval()
        torch.manual_seed(20265099)
        mh_net, _ = build_multihead_model(CKPT_3B, CPU, use_ema=True)
        mh_net.eval()
        _CACHED_REF_3B = ref_net
        _CACHED_MH_3B = mh_net
    return _CACHED_REF_3B, _CACHED_MH_3B


def _encode_env_dict(env: Any, *, privileged: bool = True) -> dict[str, Any]:
    return env.encode_v17(
        privileged=privileged,
        max_seats=2,
        compact_option_cells=True,
        omit_option_effects=True,
        v18_housing=True,
    )


def _dict_to_tensors(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(np.ascontiguousarray(v))
        for k, v in batch.items()
        if k != "pack_len" and v is not None
    }


def _pack_tbatch(model: Any, tbatch: dict[str, torch.Tensor], pk: int) -> tuple[dict[str, torch.Tensor], int]:
    with torch.no_grad():
        p_ids, p_ext, p_kind, p_opt = model._unpack_to_packed(tbatch, pk)
    out = dict(tbatch)
    out["packed_card_ids"] = p_ids.to(torch.int16)
    out["packed_set_extras"] = p_ext.float()
    out["packed_slot_kind"] = p_kind.to(torch.uint8)
    if p_opt is not None:
        out["option_packed_slots"] = p_opt.to(torch.int16)
    return out, int(p_ids.shape[1])


def _greedy_step(env: Any, model: Any) -> None:
    b = _encode_env_dict(env, privileged=False)
    pk = int(b["pack_len"])
    lp = _forward_unpacked_policy_only(model, b, pk, CPU, use_bf16=False)
    idx = int(np.argmax(lp))
    keys = env.legal_keys_json()
    env.step_by_key_json(keys[idx])


def _advance_midgame_turn(seed: int, map_name: str, model: Any, *, min_steps: int = 24) -> Any:
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name=map_name)
    for si in range(90):
        if env.is_over():
            break
        if si >= min_steps and env.top_frame_kind() == "turn" and len(env.legal_keys_json()) >= 2:
            snap = json.loads(env.snapshot_json())
            opp = 1 - int(env.to_move())
            if len(snap["players"][opp]["hand"]) >= 1 and len(snap["deck"]) >= 10:
                return env
        _greedy_step(env, model)
    return env


def _load_stock_model_ppo():
    ppo_dir = str(STOCK_REPO / "python" / "ppo")
    if ppo_dir not in sys.path:
        sys.path.append(ppo_dir)
    spec = importlib.util.spec_from_file_location(
        "stock_arknova_rs_model_ppo",
        str(STOCK_REPO / "python" / "ppo" / "model_ppo.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMultiHeadBeliefIntegration(unittest.TestCase):
    """5-part CPU-only verification suite for Route 1 + Route 2."""

    # -----------------------------------------------------------------------
    # Test 1: Exact 0.00e+00 Frozen Drift vs 3.0B `ema_2400M.pt`
    # -----------------------------------------------------------------------
    def test_01_frozen_drift_zero_vs_ema_2400m(self) -> None:
        so_path = assert_isolated_arknova_rs()
        self.assertEqual(so_path.parent, PY_EXT_DIR)

        ref_net, mh_net = _get_ref_and_mh_models()
        self.assertFalse(bool(ref_net.use_obs_value))
        self.assertFalse(bool(getattr(ref_net, "use_obs_belief", False)))
        self.assertTrue(bool(mh_net.use_obs_value))
        self.assertTrue(bool(mh_net.use_obs_belief))

        # 1a. Exact 0.00e+00 parameter drift & requires_grad isolation
        ref_sd = ref_net.state_dict()
        mh_sd = mh_net.state_dict()
        max_param_drift = 0.0
        for name, ref_t in ref_sd.items():
            self.assertIn(name, mh_sd, f"Missing frozen param {name} in multihead net")
            if ref_t.is_floating_point():
                d = float((ref_t.float() - mh_sd[name].float()).abs().max().item())
                max_param_drift = max(max_param_drift, d)
            else:
                self.assertTrue(torch.equal(ref_t, mh_sd[name]), f"Non-float buffer mismatch: {name}")
        self.assertEqual(max_param_drift, 0.0, f"Frozen parameter drift: {max_param_drift}")

        for name, p in mh_net.named_parameters():
            expected_grad = name.startswith(OBS_MULTIHEAD_PREFIXES)
            self.assertEqual(
                p.requires_grad,
                expected_grad,
                f"Wrong requires_grad on {name}: got {p.requires_grad}, expected {expected_grad}",
            )

        # 1b. Exact 0.00e+00 forward output drift on Policy, V_world, aux_inc_world, aux_binary
        max_pol = max_vw = max_vm = max_inc = max_bin = 0.0
        for idx, mname in enumerate(("map0", "plan3a", "plan11", "plan14")):
            env = arknova_rs.ParityEnv(seed=20269801 + idx, use_py_rng=False, map_name=mname)
            for _ in range(10):
                if env.is_over():
                    break
                env.step_by_key_json(env.legal_keys_json()[0])
            raw = _encode_env_dict(env, privileged=True)
            pk = int(raw["pack_len"])
            tb = _dict_to_tensors(raw)
            with torch.inference_mode():
                r_lp, r_vw, r_vm = ref_net.forward_act(tb, pack_len=pk, need_value=True)
                m_lp, m_vw, m_vm = mh_net.forward_act(tb, pack_len=pk, need_value=True)
                _, _, _, r_bin, r_inc = ref_net.forward_value(
                    tb, pack_len=pk, obs_only=False, return_aux=True, return_inc_aux=True
                )
                _, _, _, m_bin, m_inc = mh_net.forward_value(
                    tb, pack_len=pk, obs_only=False, return_aux=True, return_inc_aux=True
                )
            max_pol = max(max_pol, float((r_lp - m_lp).abs().max().item()))
            max_vw = max(max_vw, float((r_vw - m_vw).abs().max().item()))
            max_vm = max(max_vm, float((r_vm - m_vm).abs().max().item()))
            assert r_inc is not None and m_inc is not None
            assert r_bin is not None and m_bin is not None
            max_inc = max(max_inc, float((r_inc - m_inc).abs().max().item()))
            max_bin = max(max_bin, float((r_bin - m_bin).abs().max().item()))

        self.assertEqual(max_pol, 0.0)
        self.assertEqual(max_vw, 0.0)
        self.assertEqual(max_vm, 0.0)
        self.assertEqual(max_inc, 0.0)
        self.assertEqual(max_bin, 0.0)
        print(
            f"[PASS Test 1] 3.0B frozen drift exact 0.00e+00 "
            f"(param={max_param_drift:.1e}, pol={max_pol:.1e}, vw={max_vw:.1e}, "
            f"vm={max_vm:.1e}, inc={max_inc:.1e}, bin={max_bin:.1e})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 2: Exact 0.00e+00 Privilege Leak Across ALL 4 Public Heads
    # -----------------------------------------------------------------------
    def test_02_zero_privilege_leak_all_4_heads(self) -> None:
        ref_net, mh_net = _get_ref_and_mh_models()

        # 2a. Extreme synthetic priv_* scrambling on BOTH unpacked and packed batches
        world_diff_seen = 0.0
        for idx, mname in enumerate(("map0", "plan9", "plan11", "plan13")):
            env = _advance_midgame_turn(20269810 + idx, mname, ref_net, min_steps=24)
            raw = _encode_env_dict(env, privileged=True)
            pk = int(raw["pack_len"])
            tb_unp = _dict_to_tensors(raw)
            tb_pck, pk_p = _pack_tbatch(mh_net, tb_unp, pk)

            for tag, tb, cur_pk in (("unpacked", tb_unp, pk), ("packed", tb_pck, pk_p)):
                tb_scr = dict(tb)
                tb_scr["priv_sets"] = torch.zeros_like(tb["priv_sets"])
                tb_scr["priv_positions"] = torch.full_like(tb["priv_positions"], 99.0)
                tb_scr["priv_scalars"] = torch.full_like(tb["priv_scalars"], -99.0)
                tb_pub_only = {
                    k: v
                    for k, v in tb.items()
                    if (not k.startswith("priv_")) and (not k.startswith("option_")) and k not in ("counts", "owner")
                }

                with torch.inference_mode():
                    vw_a, vm_a, inc_a = mh_net.forward_value(
                        tb, pack_len=cur_pk, obs_only=True, return_aux=False, return_inc_aux=True
                    )
                    vw_b, vm_b, inc_b = mh_net.forward_value(
                        tb_scr, pack_len=cur_pk, obs_only=True, return_aux=False, return_inc_aux=True
                    )
                    vw_p, vm_p, inc_p = mh_net.forward_value(
                        tb_pub_only, pack_len=cur_pk, obs_only=True, return_aux=False, return_inc_aux=True
                    )
                    bf_a, bh_a, ve_a = mh_net.forward_obs_belief(tb, pack_len=cur_pk)
                    bf_b, bh_b, ve_b = mh_net.forward_obs_belief(tb_scr, pack_len=cur_pk)
                    bf_p, bh_p, ve_p = mh_net.forward_obs_belief(tb_pub_only, pack_len=cur_pk)

                    # Confirm V_world DOES react to priv_* scrambling (test is non-vacuous!)
                    w_a, _ = mh_net.forward_value(tb, pack_len=cur_pk, obs_only=False)
                    w_b, _ = mh_net.forward_value(tb_scr, pack_len=cur_pk, obs_only=False)
                    world_diff_seen = max(world_diff_seen, float((w_a - w_b).abs().max().item()))

                self.assertEqual(bf_a.shape, (1, BELIEF_FINAL_DIM))
                self.assertEqual(bh_a.shape, (1, BELIEF_HAND_DIM))
                self.assertEqual(ve_a.shape, (1, 2))
                self.assertTrue(bool((ve_a >= 0.0).all().item()), "ValErr must be non-negative (softplus)")

                for name, t1, t2 in (
                    ("V_obs_win_scr", vw_a, vw_b),
                    ("V_obs_mgn_scr", vm_a, vm_b),
                    ("aux_inc_obs_scr", inc_a, inc_b),
                    ("BeliefFinal_scr", bf_a, bf_b),
                    ("BeliefHand_scr", bh_a, bh_b),
                    ("ValErr_scr", ve_a, ve_b),
                    ("V_obs_win_pub", vw_a, vw_p),
                    ("V_obs_mgn_pub", vm_a, vm_p),
                    ("aux_inc_obs_pub", inc_a, inc_p),
                    ("BeliefFinal_pub", bf_a, bf_p),
                    ("BeliefHand_pub", bh_a, bh_p),
                    ("ValErr_pub", ve_a, ve_p),
                ):
                    assert t1 is not None and t2 is not None
                    diff = float((t1 - t2).abs().max().item())
                    self.assertEqual(diff, 0.0, f"Zero-Leak VIOLATION in {name} ({tag}, {mname}): {diff}")

        self.assertGreater(world_diff_seen, 1e-4, "Sanity: V_world must depend on priv_* tensors")

        # 2b. Real-game opponent hidden hand + unseen deck mutation via `estimate_root_vobs_winrate`
        for seed, mname in ((20269820, "plan11"), (20269821, "map0")):
            env = _advance_midgame_turn(seed, mname, ref_net, min_steps=26)
            actor = int(env.to_move())
            env_a = env.determinize(actor, 111111)
            env_b = env.determinize(actor, 222222)
            self.assertNotEqual(env_a.snapshot_json(), env_b.snapshot_json())

            est_a = estimate_root_vobs_winrate(
                mh_net, env_a, device=CPU, use_bf16=False, include_uncertainty=True
            )
            est_b = estimate_root_vobs_winrate(
                mh_net, env_b, device=CPU, use_bf16=False, include_uncertainty=True
            )
            self.assertEqual(est_a["source"], "v_obs")
            self.assertGreaterEqual(est_a["winrate"], 0.0)
            self.assertLessEqual(est_a["winrate"], 1.0)
            for k in (
                "winrate",
                "v_win_mean",
                "v_mgn_mean",
                "v_leaf_mean",
                "rem_turns_hat",
                "rem_breaks_hat",
                "info_gap",
                "total_err",
            ):
                self.assertIsNotNone(est_a[k])
                self.assertEqual(
                    abs(float(est_a[k]) - float(est_b[k])),
                    0.0,
                    f"Zero-Leak VIOLATION in estimate_root_vobs_winrate[{k}] on {mname}",
                )

        print(
            f"[PASS Test 2] Exact 0.00e+00 privilege leak across ALL 4 public heads "
            f"(V_obs, aux_inc_obs, BeliefFinal, BeliefHand, ValErr) & estimate_root_vobs_winrate "
            f"(V_world sensitivity={world_diff_seen:.3f})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 3: Exact `18793` Stripped `vobs_only` Reload Compatibility
    # -----------------------------------------------------------------------
    def test_03_18793_stripped_vobs_only_reload_compatibility(self) -> None:
        ref_net, mh_net = _get_ref_and_mh_models()
        stripped = strip_obs_belief_to_vobs_only(mh_net, device=CPU)

        # Verify zero obs_belief keys (including obs_belief_hand_prior_logits) in cfg and state_dict
        for k in stripped.cfg:
            self.assertFalse(k.startswith("obs_belief") or k == "use_obs_belief", f"Leaky cfg key: {k}")
        for k in stripped.state_dict():
            self.assertFalse(k.startswith(OBS_BELIEF_PREFIXES), f"Leaky state_dict key: {k}")
        self.assertNotIn("obs_belief_hand_prior_logits", stripped.state_dict())
        self.assertTrue(bool(stripped.use_obs_value))
        self.assertFalse(bool(stripped.use_obs_belief))
        self.assertIsNone(stripped.obs_belief_trunk)

        with tempfile.TemporaryDirectory() as td:
            vobs_path = Path(td) / "ema_2400M_vobs_test.pt"
            save_ppo_checkpoint(
                vobs_path,
                stripped,
                meta={"source": "test_multihead_belief"},
            )
            # 3a. Reload via /root/arknova-rs-v5 model_ppo
            reloaded_v5, _ = load_ppo_checkpoint(vobs_path, CPU, use_ema=True)
            reloaded_v5.eval()
            self.assertTrue(bool(reloaded_v5.use_obs_value))
            self.assertFalse(bool(reloaded_v5.use_obs_belief))

            # 3b. Reload via STOCK /root/arknova-rs/python/ppo/model_ppo.py (`18793` exact runtime!)
            stock_mod = _load_stock_model_ppo()
            reloaded_stock, _ = stock_mod.load_ppo_checkpoint(vobs_path, CPU, use_ema=True)
            reloaded_stock.eval()
            self.assertTrue(bool(reloaded_stock.use_obs_value))

            # 3c. Exact 0.00e+00 parity across mh_net, reloaded_v5, and stock 18793 reloaded model
            env = _advance_midgame_turn(20269830, "plan14", ref_net, min_steps=20)
            raw = _encode_env_dict(env, privileged=True)
            pk = int(raw["pack_len"])
            tb = _dict_to_tensors(raw)
            with torch.inference_mode():
                m_lp, m_vw, m_vm = mh_net.forward_act(tb, pack_len=pk, need_value=True)
                s_lp, s_vw, s_vm = reloaded_stock.forward_act(tb, pack_len=pk, need_value=True)
                m_ov, m_om, m_oi = mh_net.forward_value(tb, pack_len=pk, obs_only=True, return_inc_aux=True)
                s_ov, s_om, s_oi = reloaded_stock.forward_value(
                    tb, pack_len=pk, obs_only=True, return_inc_aux=True
                )
            self.assertEqual(float((m_lp - s_lp).abs().max().item()), 0.0)
            self.assertEqual(float((m_vw - s_vw).abs().max().item()), 0.0)
            self.assertEqual(float((m_vm - s_vm).abs().max().item()), 0.0)
            self.assertEqual(float((m_ov - s_ov).abs().max().item()), 0.0)
            self.assertEqual(float((m_om - s_om).abs().max().item()), 0.0)
            assert m_oi is not None and s_oi is not None
            self.assertEqual(float((m_oi - s_oi).abs().max().item()), 0.0)

            est_mh = estimate_root_vobs_winrate(mh_net, env, device=CPU, use_bf16=False)
            est_st = estimate_root_vobs_winrate(reloaded_stock, env, device=CPU, use_bf16=False)
            self.assertEqual(est_mh["winrate"], est_st["winrate"])
            self.assertEqual(est_mh["v_leaf_mean"], est_st["v_leaf_mean"])

            # Stripped vobs_only model MUST refuse belief search
            with self.assertRaisesRegex(ValueError, "obs_belief_trunk"):
                _assert_has_obs_belief(reloaded_v5, True)

        print(
            "[PASS Test 3] Stripped ema_2400M_vobs.pt reloads cleanly under BOTH v5 & stock 18793 "
            "model_ppo.py (strict=True, 0.00e+00 parity, zero obs_belief keys)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 4: Multiset `opp.hand \ opp.public_hand` Subtraction & 17-way Final Targets
    # -----------------------------------------------------------------------
    def test_04_multiset_hidden_hand_and_final_targets_exactness(self) -> None:
        has_rust_meta = hasattr(arknova_rs, "final_card_ids") and hasattr(
            arknova_rs, "card_belief_tag_masks"
        )
        final_ids, tag_masks = load_canonical_belief_metadata(require_rust=has_rust_meta)
        self.assertEqual(final_ids, EXPECTED_FINAL_IDS)
        self.assertEqual(len(final_ids), BELIEF_FINAL_DIM)
        self.assertEqual(tag_masks.dtype, np.uint16)
        self.assertGreaterEqual(int(tag_masks.shape[0]), 300)
        self.assertEqual(int(tag_masks[0]), 0)
        # Every Endgame final card has mask == 0
        for fid in final_ids:
            self.assertEqual(int(tag_masks[fid]), 0, f"Endgame card {fid} must have tag mask 0")

        # Pick 3 real zoo cards with distinct non-zero tag masks
        non_zero_cids = [cid for cid in range(12, 236) if int(tag_masks[cid]) != 0]
        c_a = non_zero_cids[0]
        c_b = next(c for c in non_zero_cids if int(tag_masks[c]) != int(tag_masks[c_a]))
        c_c = next(
            c for c in non_zero_cids if int(tag_masks[c]) not in (int(tag_masks[c_a]), int(tag_masks[c_b]))
        )

        # Row 0: opp.hand = [c_a, c_a, c_b, c_c], opp.public_hand (kind=6) = [c_a, c_c],
        #        plus c_b appears in Display (kind=0) -> MUST NOT subtract Display card!
        #        Expected H_hid = [c_a, c_b] (multiplicity 2-1=1 for c_a, 1-0=1 for c_b, 1-1=0 for c_c)
        # Row 1: opp.hand = [c_a, c_b], opp.public_hand = [c_a, c_b] -> H_hid = empty, has_hid_hand = 0
        # Row 2: opp.hand = [c_c], opp.public_hand = [] -> H_hid = [c_c], Marine final cards 236 & 241!
        priv_sets = torch.zeros((3, 38), dtype=torch.int16)
        priv_sets[0, :4] = torch.tensor([c_a, c_a, c_b, c_c], dtype=torch.int16)
        priv_sets[0, 24:26] = torch.tensor([1, 236], dtype=torch.int16)  # slot 0 (Base) & slot 11 (Marine)
        priv_sets[1, :2] = torch.tensor([c_a, c_b], dtype=torch.int16)
        priv_sets[1, 24:26] = torch.tensor([11, 0], dtype=torch.int16)  # 1 final card (post-discard, slot 10)
        priv_sets[2, :1] = torch.tensor([c_c], dtype=torch.int16)
        priv_sets[2, 24:26] = torch.tensor([240, 241], dtype=torch.int16)  # slots 15, 16 (Marine)

        p_ids = torch.zeros((3, 8), dtype=torch.int16)
        p_kind = torch.full((3, 8), 8, dtype=torch.uint8)
        # Row 0 packed: Display(0)=c_b, OwnFinal(5)=[2, 237], OppPubHand(6)=[c_a, c_c]
        p_ids[0, :5] = torch.tensor([c_b, 2, 237, c_a, c_c], dtype=torch.int16)
        p_kind[0, :5] = torch.tensor(
            [0, SLICE_FINAL_KIND, SLICE_FINAL_KIND, SLICE_OPP_PUBLIC_HAND_KIND, SLICE_OPP_PUBLIC_HAND_KIND],
            dtype=torch.uint8,
        )
        # Row 1 packed: OwnFinal(5)=[1], OppPubHand(6)=[c_a, c_b]
        p_ids[1, :3] = torch.tensor([1, c_a, c_b], dtype=torch.int16)
        p_kind[1, :3] = torch.tensor(
            [SLICE_FINAL_KIND, SLICE_OPP_PUBLIC_HAND_KIND, SLICE_OPP_PUBLIC_HAND_KIND], dtype=torch.uint8
        )
        # Row 2 packed: OwnFinal(5)=[238, 239], OppPubHand empty
        p_ids[2, :2] = torch.tensor([238, 239], dtype=torch.int16)
        p_kind[2, :2] = torch.tensor([SLICE_FINAL_KIND, SLICE_FINAL_KIND], dtype=torch.uint8)

        hid_ids, hid_valid = subtract_multiset_hidden_hand(priv_sets[:, :24], p_ids, p_kind)
        self.assertEqual(sorted(hid_ids[0][hid_valid[0]].tolist()), sorted([c_a, c_b]))
        self.assertEqual(hid_ids[1][hid_valid[1]].tolist(), [])
        self.assertEqual(hid_ids[2][hid_valid[2]].tolist(), [c_c])

        max_cid = max(max(final_ids), int(tag_masks.shape[0]) - 1)
        cid_to_slot = torch.full((max_cid + 1,), -1, dtype=torch.long)
        for slot, cid in enumerate(final_ids):
            cid_to_slot[cid] = slot
        tag_tbl = torch.from_numpy(tag_masks.astype(np.int32))

        tgts = build_belief_targets(
            priv_sets, p_ids, p_kind, cid_to_final_slot=cid_to_slot, tag_masks_table=tag_tbl
        )
        # Check final targets & own-final legal_mask (0 overlap!)
        self.assertEqual(float((tgts["y_final"] * (1.0 - tgts["legal_final_mask"])).sum().item()), 0.0)
        self.assertEqual(tgts["y_final"][0].nonzero(as_tuple=False).reshape(-1).tolist(), [0, 11])
        self.assertEqual(float(tgts["legal_final_mask"][0, 1].item()), 0.0)   # own final cid=2 -> slot 1
        self.assertEqual(float(tgts["legal_final_mask"][0, 12].item()), 0.0)  # own final cid=237 -> slot 12
        self.assertEqual(float(tgts["legal_final_mask"][0].sum().item()), 15.0)
        self.assertEqual(tgts["y_final"][1].nonzero(as_tuple=False).reshape(-1).tolist(), [10])
        self.assertEqual(float(tgts["n_opp_final"][1].item()), 1.0)
        self.assertEqual(tgts["y_final"][2].nonzero(as_tuple=False).reshape(-1).tolist(), [15, 16])

        # Check hidden-hand tag targets
        self.assertEqual(float(tgts["has_hid_hand"][0].item()), 1.0)
        self.assertEqual(float(tgts["has_hid_hand"][1].item()), 0.0)
        self.assertEqual(float(tgts["y_hand"][1].sum().item()), 0.0)
        self.assertEqual(float(tgts["has_hid_hand"][2].item()), 1.0)

        exp_mask_0 = int(tag_masks[c_a]) | int(tag_masks[c_b])
        exp_vec_0 = [float((exp_mask_0 >> b) & 1) for b in range(BELIEF_HAND_DIM)]
        self.assertEqual(tgts["y_hand"][0].tolist(), exp_vec_0)
        exp_mask_2 = int(tag_masks[c_c])
        exp_vec_2 = [float((exp_mask_2 >> b) & 1) for b in range(BELIEF_HAND_DIM)]
        self.assertEqual(tgts["y_hand"][2].tolist(), exp_vec_2)

        print(
            f"[PASS Test 4] Multiset opp.hand\\public_hand & 17-way Final targets exact "
            f"(rust_meta={has_rust_meta}, Marine IDs 236..241 verified)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 4b: Bayesian Log-Odds Prior Centering in `_forward_root_belief_tensors`
    # -----------------------------------------------------------------------
    def test_04b_belief_hand_bayesian_prior_centering(self) -> None:
        ref_net, mh_net = _get_ref_and_mh_models()
        self.assertIn("obs_belief_hand_prior_logits", mh_net.state_dict())
        prior_buf = getattr(mh_net, "obs_belief_hand_prior_logits")
        self.assertEqual(tuple(prior_buf.shape), (BELIEF_HAND_DIM,))
        self.assertEqual(prior_buf.dtype, torch.float32)

        env = _advance_midgame_turn(20269835, "map0", ref_net, min_steps=20)
        raw = _encode_env_dict(env, privileged=False)
        pk = int(raw["pack_len"])
        tb_pub = {
            k: torch.from_numpy(np.ascontiguousarray(v))
            for k, v in raw.items()
            if k in ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid")
        }
        with torch.inference_mode():
            _, raw_hand_logits, _ = mh_net.forward_obs_belief(tb_pub, pack_len=pk)

        saved_prior = prior_buf.detach().clone()
        try:
            # 0. Default `belief_hand_mode="off"` returns exact zeros even when hand_logits != prior_logits.
            _, bh_off, _, _ = _forward_root_belief_tensors(mh_net, tb_pub, pk, use_bf16=False)
            self.assertEqual(float(np.max(np.abs(bh_off))), 0.0)

            # 1. Legacy exact zero-signal case: hand_logits == prior_logits -> exact 0.00e+00 log-odds delta!
            prior_buf.copy_(raw_hand_logits[0].float())
            _, bh_zero, _, _ = _forward_root_belief_tensors(
                mh_net, tb_pub, pk, use_bf16=False, belief_hand_mode="legacy"
            )
            self.assertEqual(
                float(np.max(np.abs(bh_zero))),
                0.0,
                f"Expected exact 0.00e+00 when hand_logits == prior_logits, got {bh_zero}",
            )

            # 2. Legacy posterior above base rate (even when raw logit < 0): strictly positive log-odds boost!
            delta = torch.full((BELIEF_HAND_DIM,), 1.82, dtype=torch.float32)
            prior_buf.copy_(raw_hand_logits[0].float() - delta)
            _, bh_pos, _, _ = _forward_root_belief_tensors(
                mh_net, tb_pub, pk, use_bf16=False, belief_hand_mode="legacy"
            )
            self.assertTrue(
                np.allclose(bh_pos[0], delta.numpy(), atol=1e-6),
                f"Expected centered log-odds delta ~+1.82, got {bh_pos[0]}",
            )
            self.assertTrue(bool((bh_pos > 0.0).all()))
        finally:
            prior_buf.copy_(saved_prior)

        print(
            "[PASS Test 4b] Bayesian hand prior centering verified "
            "(hand_logits==prior_logits -> 0.00e+00; posterior>base -> strictly positive log-odds)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test 5: `run_macro_v5` `kind == "root_belief"` + Learned Belief + S2 E2E
    # -----------------------------------------------------------------------
    def test_05_run_macro_v5_h2h_learned_belief_and_s2_e2e(self) -> None:
        ref_net, mh_net = _get_ref_and_mh_models()

        # 5a. Exact 0.00e+00 backward parity when use_learned_belief=False & s2_adaptive_worlds=False
        spec_off = build_v5_macro_spec(
            preset="e0",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=False,
            s2_adaptive_worlds=False,
            overrides={
                "num_worlds": 4,
                "opening_worlds": 4,
                "horizon_turns": 3,
                "opening_horizon_turns": 3,
                "max_cands": 3,
                "halving_first_worlds": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "opp_reply_cands": 0,
                "expand_turn_macros": 0,
                "skip_p1_thresh": 1.0,
                "turn_skip_p1_thresh": 1.0,
            },
        )
        self.assertFalse(spec_off["use_learned_belief"])
        self.assertFalse(spec_off.get("s2_adaptive_worlds", False))
        env_par = _advance_midgame_turn(20269840, "map0", ref_net, min_steps=22)
        r_ref, _ = run_single_macro_search(
            env_par, ref_net, spec_off, CPU, det_seed=20269840, num_threads=2, use_bf16=False
        )
        r_mh, _ = run_single_macro_search(
            env_par, mh_net, spec_off, CPU, det_seed=20269840, num_threads=2, use_bf16=False
        )
        self.assertEqual(r_ref["chosen_idx"], r_mh["chosen_idx"])
        self.assertEqual(r_ref["cands"], r_mh["cands"])
        self.assertEqual(r_ref["cand_scores"], r_mh["cand_scores"])

        # 5b. Check if post-Track-A Route 1+2 `.so` is installed; run FULL live Rust E2E if so,
        #     otherwise exercise 100% of Python `kind == "root_belief"` packed & unpacked dispatch!
        has_rust_belief_so = hasattr(arknova_rs, "final_card_ids")

        if has_rust_belief_so:
            # --- FULL LIVE RUST E2E (post-Track-A swapped `.so`) ---
            spec_bel = build_v5_macro_spec(
                preset="e0",
                max_seats=2,
                v18_housing=True,
                use_learned_belief=True,
                belief_final_temp=1.0,
                belief_final_min_turn=2,
                belief_hand_beta=0.35,
                belief_hand_mode="legacy",
                s2_adaptive_worlds=True,
                overrides={
                    "num_worlds": 4,
                    "opening_worlds": 4,
                    "endgame_worlds": 4,
                    "horizon_turns": 2,
                    "opening_horizon_turns": 2,
                    "endgame_horizon_turns": 4,
                    "max_cands": 2,
                    "opening_max_cands": 2,
                    "halving_first_worlds": 0,
                    "verify_extra_worlds": 0,
                    "verify_stage3_worlds": 0,
                    "opp_reply_cands": 0,
                    "expand_turn_macros": 0,
                    "traj_val_turn": 0,
                    "traj_val_weight": 0.0,
                    "skip_p1_thresh": 1.0,
                    "turn_skip_p1_thresh": 1.0,
                    "endgame_skip_p1_thresh": 1.0,
                },
            )
            # Single-move packed + unpacked parity & 0-bit Zero-Leak
            actor = int(env_par.to_move())
            env_a = env_par.determinize(actor, 111111)
            env_b = env_par.determinize(actor, 222222)
            cg = CudaGraphPolicyRunner(mh_net, use_bf16=False, allow_rocm=False)

            res_p_a, st_p_a = run_single_macro_search(
                env_a, mh_net, spec_bel, CPU, det_seed=20269850, num_threads=2, use_bf16=False,
                use_packed_obs=True, cg_runner=cg,
            )
            res_p_b, _ = run_single_macro_search(
                env_b, mh_net, spec_bel, CPU, det_seed=20269850, num_threads=2, use_bf16=False,
                use_packed_obs=True,
            )
            res_u_a, st_u_a = run_single_macro_search(
                env_a, mh_net, spec_bel, CPU, det_seed=20269850, num_threads=2, use_bf16=False,
                use_packed_obs=False,
            )
            self.assertGreater(st_p_a["bel_states"], 0)
            self.assertGreater(st_u_a["bel_states"], 0)
            self.assertTrue(res_p_a["root_belief_queried"])
            self.assertIsNotNone(res_p_a["root_s2_gap"])
            self.assertGreaterEqual(float(res_p_a["root_s2_gap"]), 0.0)
            # 0-bit Zero-Leak across scrambled hidden state
            self.assertEqual(res_p_a["chosen_idx"], res_p_b["chosen_idx"])
            self.assertEqual(res_p_a["cand_scores"], res_p_b["cand_scores"])
            self.assertEqual(res_p_a["root_s2_gap"], res_p_b["root_s2_gap"])
            self.assertEqual(res_p_a["s2_worlds_chosen"], res_p_b["s2_worlds_chosen"])
            # Packed vs Unpacked parity
            self.assertEqual(res_p_a["chosen_idx"], res_u_a["chosen_idx"])
            self.assertAlmostEqual(float(res_p_a["root_s2_gap"]), float(res_u_a["root_s2_gap"]), places=5)

            # Full MacroH2HRunner CPU E2E across diverse maps
            spec_h2h_a = dict(spec_bel)
            spec_h2h_a["skip_p1_thresh"] = 0.85
            spec_h2h_a["turn_skip_p1_thresh"] = 0.85
            spec_h2h_a["endgame_skip_p1_thresh"] = 0.85
            spec_h2h_b = build_v5_macro_spec(preset="greedy", max_seats=2, v18_housing=True)
            summary = run_macro_v5_h2h(
                "CPU_E2E_BELIEF_S2_vs_GREEDY",
                mh_net,
                mh_net,
                CPU,
                spec_a=spec_h2h_a,
                spec_b=spec_h2h_b,
                n_deals=2,
                seed_base=20269860,
                num_threads=2,
                max_batch_size=128,
                map_pool=["map0", "plan11"],
                use_bf16=False,
                use_packed_obs=True,
                cuda_graph=False,
            )
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["truncated"], 0)
            self.assertGreater(summary["perf"]["a_bel_states"], 0)
            bt = summary["belief_telemetry"]
            for k in BELIEF_TELEMETRY_KEYS:
                self.assertIn(k, bt, f"Missing belief telemetry key {k}")
            self.assertGreater(int(bt["root_belief_queries"]), 0)
            self.assertGreater(int(bt["belief_final_weighted_worlds"]), 0)
            self.assertGreater(int(bt["belief_hand_weighted_worlds"]), 0)
            self.assertGreater(int(bt["s2_worlds_sum"]), 0)
            print(
                f"[PASS Test 5] LIVE RUST E2E Learned Belief + S2 passed "
                f"(4g fail=0 trunc=0, belief_tel={bt})",
                flush=True,
            )
        else:
            # --- PRE-SWAP PROTOCOL VERIFICATION (while Track A runs on old `.so`) ---
            raw = _encode_env_dict(env_par, privileged=True)
            pk_raw = int(raw["pack_len"])
            tb_raw = _dict_to_tensors(raw)
            tb_pck, pk_p = _pack_tbatch(mh_net, tb_raw, pk_raw)
            n_opts = int(raw["option_words"].shape[0])

            def _fill_packed_buf(rust_dict: dict[str, np.ndarray], include_opts: bool) -> None:
                rust_dict["scalars"][: tb_pck["scalars"].numel()] = tb_pck["scalars"].numpy().reshape(-1)
                rust_dict["context"][: tb_pck["context"].numel()] = tb_pck["context"].numpy().reshape(-1)
                rust_dict["maps_dyn"][: tb_pck["maps_dyn"].numel()] = tb_pck["maps_dyn"].numpy().reshape(-1)
                rust_dict["maps_bid"][: tb_pck["maps_bid"].numel()] = tb_pck["maps_bid"].numpy().reshape(-1)
                rust_dict["packed_card_ids"][: pk_p] = tb_pck["packed_card_ids"].numpy().reshape(-1)
                rust_dict["packed_set_extras"][: pk_p * tb_pck["packed_set_extras"].shape[2]] = (
                    tb_pck["packed_set_extras"].numpy().reshape(-1)
                )
                rust_dict["packed_slot_kind"][: pk_p] = tb_pck["packed_slot_kind"].numpy().reshape(-1)
                if include_opts:
                    rust_dict["counts"][0] = n_opts
                    for k in (
                        "option_words",
                        "option_cards",
                        "option_numbers",
                        "option_cell_ids",
                        "option_packed_slots",
                        "owner",
                    ):
                        arr = tb_pck[k].numpy().reshape(-1)
                        rust_dict[k][: arr.size] = arr
                    if "option_build_cat" in tb_pck:
                        arr = tb_pck["option_build_cat"].numpy().reshape(-1)
                        rust_dict["option_build_cat"][: arr.size] = arr
                    else:
                        rust_dict["option_build_cat"][:n_opts] = 0

            captured_single_p: list[dict[str, Any]] = []
            captured_single_u: list[dict[str, Any]] = []
            captured_h2h_p: list[dict[str, Any]] = []
            captured_h2h_u: list[dict[str, Any]] = []

            class _MockMacroSearcher:
                def __init__(self, _env, _spec, **_kw):
                    self._step = 0
                    self._cap = captured_single_p if _spec.get("use_packed_obs", True) else captured_single_u

                def is_done(self):
                    return self._step >= 2

                def next_batch_into(self, buf_dict):
                    if self._step == 0:
                        _fill_packed_buf(buf_dict, include_opts=True)
                        return ("policy", 1, n_opts, pk_p, False)
                    if self._step == 1:
                        _fill_packed_buf(buf_dict, include_opts=False)
                        return ("root_belief", 1, 0, pk_p, False)
                    return None

                def next_batch(self):
                    if self._step == 0:
                        return ("policy", dict(raw))
                    if self._step == 1:
                        b = {k: v for k, v in raw.items() if k in ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "pack_len")}
                        return ("root_belief", b)
                    return None

                def submit_evals(self, logits, values, **kwargs):
                    self._cap.append({"step": self._step, "logits": logits, "values": values, **kwargs})
                    self._step += 1

                def result(self):
                    return {
                        "chosen_idx": 0,
                        "greedy_idx": 0,
                        "chosen_key_json": env_par.legal_keys_json()[0],
                        "root_probs": [1.0],
                        "cands": [0],
                        "cand_scores": [0.0],
                        "searched": True,
                        "verified": False,
                        "frame_kind": "turn",
                        "best_score": 0.0,
                        "root_belief_queried": True,
                    }

            class _MockMacroH2HRunner:
                def __init__(self, games, sa, sb, **_kw):
                    self._games = games
                    self._step = 0
                    self._cap = captured_h2h_p if sa.get("use_packed_obs", True) else captured_h2h_u

                def next_batch_into(self, buf_a, _buf_b=None):
                    if self._step == 0:
                        _fill_packed_buf(buf_a, include_opts=False)
                        return (0, "root_belief", 1, 0, pk_p, False)
                    return None

                def next_batch(self):
                    if self._step == 0:
                        b = {k: v for k, v in raw.items() if k in ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "pack_len")}
                        return (0, "root_belief", b)
                    return None

                def submit_evals(self, logits, values, **kwargs):
                    self._cap.append({"logits": logits, "values": values, **kwargs})
                    self._step += 1

                def results(self):
                    return [
                        {
                            "seed": s,
                            "seat_a": sa,
                            "map_name": "map0",
                            "scores": [30, 20],
                            "winners": [0],
                            "truncated": False,
                            "seats": [
                                {"score": 30, "turns": 25},
                                {"score": 20, "turns": 25},
                            ],
                        }
                        for (s, sa) in self._games
                    ]

                def telemetry(self):
                    return {
                        "root_belief_queries": 1,
                        "belief_final_weighted_worlds": 8,
                        "belief_hand_weighted_worlds": 8,
                        "s2_worlds_sum": 16,
                    }

            spec_bel = build_v5_macro_spec(
                preset="v43_titan",
                max_seats=2,
                v18_housing=True,
                use_learned_belief=True,
                belief_final_temp=1.0,
                belief_hand_beta=0.35,
                s2_adaptive_worlds=True,
            )
            cg = CudaGraphPolicyRunner(mh_net, use_bf16=False, allow_rocm=False)

            with mock.patch.object(arknova_rs, "MacroSearcher", _MockMacroSearcher):
                _, st_p = run_single_macro_search(
                    env_par, mh_net, spec_bel, CPU, use_bf16=False, use_packed_obs=True, cg_runner=cg
                )
                _, st_u = run_single_macro_search(
                    env_par, mh_net, spec_bel, CPU, use_bf16=False, use_packed_obs=False
                )

            # Verify cg_runner was called ONLY for policy (1 fallback on CPU) and NEVER for root_belief!
            self.assertEqual(cg.eager_fallbacks, 1)
            self.assertEqual(cg.value_eager_fallbacks, 0)
            self.assertEqual(st_p["bel_states"], 1)
            self.assertEqual(st_u["bel_states"], 1)

            bel_p = captured_single_p[1]
            bel_u = captured_single_u[1]
            for key, expected_shape in (
                ("belief_final", (1, BELIEF_FINAL_DIM)),
                ("belief_hand", (1, BELIEF_HAND_DIM)),
                ("s2_gap", (1,)),
            ):
                arr_p = bel_p[key]
                arr_u = bel_u[key]
                self.assertEqual(arr_p.dtype, np.float32)
                self.assertEqual(arr_p.shape, expected_shape)
                self.assertTrue(arr_p.flags["C_CONTIGUOUS"])
                self.assertTrue(np.all(np.isfinite(arr_p)))
                # Packed vs Unpacked root_belief parity MUST be exact 0.00e+00!
                self.assertEqual(float(np.max(np.abs(arr_p - arr_u))), 0.0)
            self.assertGreaterEqual(float(bel_p["s2_gap"][0]), 0.0)

            with mock.patch.object(arknova_rs, "MacroH2HRunner", _MockMacroH2HRunner):
                sum_p = run_macro_v5_h2h(
                    "MOCK_H2H_PACKED",
                    mh_net,
                    mh_net,
                    CPU,
                    spec_a=spec_bel,
                    spec_b=build_v5_macro_spec(preset="v43_titan", max_seats=2, v18_housing=True),
                    n_deals=1,
                    seed_base=20269870,
                    use_bf16=False,
                    use_packed_obs=True,
                    cuda_graph=True,
                    allow_rocm=False,
                )
                sum_u = run_macro_v5_h2h(
                    "MOCK_H2H_UNPACKED",
                    mh_net,
                    mh_net,
                    CPU,
                    spec_a=spec_bel,
                    spec_b=build_v5_macro_spec(preset="v43_titan", max_seats=2, v18_housing=True),
                    n_deals=1,
                    seed_base=20269870,
                    use_bf16=False,
                    use_packed_obs=False,
                )

            self.assertEqual(sum_p["perf"]["a_bel_states"], 1)
            self.assertEqual(sum_u["perf"]["a_bel_states"], 1)
            self.assertEqual(sum_p["perf"]["cg_a"]["eager_fallbacks"], 0)
            self.assertEqual(sum_p["perf"]["cg_a"]["value_eager_fallbacks"], 0)
            self.assertEqual(sum_p["belief_telemetry"]["root_belief_queries"], 1)
            for key in ("belief_final", "belief_hand", "s2_gap"):
                self.assertEqual(float(np.max(np.abs(captured_h2h_p[0][key] - captured_h2h_u[0][key]))), 0.0)
                self.assertEqual(float(np.max(np.abs(captured_h2h_p[0][key] - bel_p[key]))), 0.0)

            print(
                "[PASS Test 5] Pre-swap backward parity (0.00e+00 on real .so) + full Python "
                "kind=='root_belief' packed/unpacked dispatch (0.00e+00 parity, 0 CG pollution) verified "
                "(live Rust E2E auto-activates post-Track-A .so swap)",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
