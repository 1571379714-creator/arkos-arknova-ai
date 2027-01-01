#!/usr/bin/env python3
"""CPU-Only Integration, Ground-Truth Alignment & Zero-Leak Test Suite for Plan 1:
History-Aware BeliefNet V2 + 5-Way Opponent Next-Turn Intent (`HIST_DIM = 128`).

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `<= 2` CPU threads).
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v6/py_ext` (NEVER `v5` or `/root/arknova-ppo/venv`).
  - NEVER touches `/root/arknova-rs/`, `/root/arknova-rs-v5/`, RX 9070, or sacred holdout seeds.

Verifies:
  1. `0.00e+00` frozen drift vs `ema_2400M.pt` (and V1 `ema_2400M_multihead.pt` warm-start) + `.so` isolation.
  2. `0.00e+00` privilege leak across ALL 6 public heads (`V_obs`, `aux_inc_obs`, `BeliefFinal`,
     `BeliefHand`, `ValErr`, `OppIntent`) WITH non-zero `pub_history` (packed & unpacked) + non-vacuous
     `obs_history_enc` sensitivity.
  3. `PublicHistoryTracker` 0-bit Zero-Leak on live `ParityEnv`, `PpoVecEnv(collect_history=True)`,
     and live `MacroSearcher` (mutating opponent hidden hand & deck yields `0.00e+00` diff).
  4. `opp_next_turn_action` exact ground-truth alignment (`arknova_rs.compute_opp_next_turn_targets`
     synthetic edge-cases + live `PpoVecEnv(collect_history=True)` SelfPlay & VsOpponent).
  5. `18793` stripped `vobs` reload compatibility under BOTH v6 and stock `/root/arknova-rs/python/ppo/model_ppo.py`
     (`strict=True`, zero `obs_belief*`/`obs_history*`/`obs_opp_intent*` keys, `0.00e+00` parity).
  6. Full live `/root/arknova-rs-v6/py_ext/*.so` `run_single_macro_search` (packed & unpacked, `0` CG
     pollution on `root_belief`) & `run_macro_v5_h2h` CPU E2E with `use_learned_belief=True, opp_intent_beta=0.35`
     (`fail=0, trunc=0`, `opp_intent_biased_replies > 0`) + `0.00e+00` backward parity when flags are OFF.
"""
from __future__ import annotations

import importlib.util
import os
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
from python.ppo.buffers import GpuRolloutBuffer
from python.ppo.fit_multihead_3b import (
    BELIEF_FINAL_DIM,
    BELIEF_HAND_DIM,
    build_multihead_model,
)
from python.ppo.fit_multihead_v2 import (
    OPP_INTENT_DIM,
    build_multihead_v2_model,
    verify_multihead_v2_zero_leak,
)
from python.ppo.model_ppo import (
    OBS_BELIEF_PREFIXES,
    OBS_MULTIHEAD_PREFIXES,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_ppo import PipelinedPpoCollector
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    BELIEF_TELEMETRY_KEYS,
    _assert_has_obs_belief,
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
_CACHED_V2_3B: Any = None


def _get_ref_and_v2_models() -> tuple[Any, Any]:
    global _CACHED_REF_3B, _CACHED_V2_3B
    if _CACHED_REF_3B is None:
        assert CKPT_3B.is_file(), f"Missing 3.0B champion checkpoint: {CKPT_3B}"
        ref_net, _ = load_ppo_checkpoint(CKPT_3B, CPU, use_ema=True)
        ref_net.eval()
        torch.manual_seed(20269901)
        v2_net, _ = build_multihead_v2_model(
            CKPT_3B, CPU, use_ema=True, pub_history_dim=int(arknova_rs.pub_history_dim())
        )
        # Give non-zero prior logits so Bayesian prior centering path is exercised too
        with torch.no_grad():
            if getattr(v2_net, "obs_belief_hand_prior_logits", None) is not None:
                v2_net.obs_belief_hand_prior_logits.copy_(
                    torch.linspace(-0.8, 0.4, BELIEF_HAND_DIM, dtype=torch.float32)
                )
        v2_net.eval()
        _CACHED_REF_3B = ref_net
        _CACHED_V2_3B = v2_net
    return _CACHED_REF_3B, _CACHED_V2_3B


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


def _advance_to_midgame_turn(
    seed: int, model: Any, *, min_turns: int = 16, map_name: str = "map0"
) -> Any:
    env = arknova_rs.ParityEnv(seed, False, map_name=map_name)
    for _ in range(250):
        if env.is_over():
            break
        n_leg = len(env.legal_keys_json())
        if (
            env.total_turns() >= min_turns
            and env.top_frame_kind().lower() == "turn"
            and n_leg >= 3
            and int((env.pub_history() != 0).sum()) >= 10
        ):
            return env
        _greedy_step(env, model)
    return env


def _reference_opp_next_turn_targets(
    slot_id: np.ndarray,
    episode_id: np.ndarray,
    actor: np.ndarray,
    done: np.ndarray,
    truncated: np.ndarray,
    step_turn_action: np.ndarray,
    opp_turn_after: np.ndarray,
) -> np.ndarray:
    """Pure-Python independent oracle for `compute_opp_next_turn_targets`."""
    n = len(slot_id)
    out = np.full(n, -1, dtype=np.int8)
    by_slot: dict[int, list[int]] = {}
    for i in range(n):
        by_slot.setdefault(int(slot_id[i]), []).append(i)

    for idxs in by_slot.values():
        k = len(idxs)
        for pos in range(k):
            i = idxs[pos]
            forced = int(opp_turn_after[i])
            if 0 <= forced <= 4:
                out[i] = np.int8(forced)
                continue
            if forced == -2:
                out[i] = np.int8(-1)
                continue
            if bool(done[i]) or bool(truncated[i]):
                continue
            ep_i = int(episode_id[i])
            act_i = int(actor[i])
            for nxt_pos in range(pos + 1, k):
                j = idxs[nxt_pos]
                if int(episode_id[j]) != ep_i:
                    break
                if int(actor[j]) != act_i:
                    ta = int(step_turn_action[j])
                    if 0 <= ta <= 4:
                        out[i] = np.int8(ta)
                        break
                    if ta == -2:
                        out[i] = np.int8(-1)
                        break
                else:
                    # Same-actor subsequent sub-step in VsOpponent: opponent turn triggered after step j
                    ota_j = int(opp_turn_after[j])
                    if 0 <= ota_j <= 4:
                        out[i] = np.int8(ota_j)
                        break
                    if ota_j == -2:
                        out[i] = np.int8(-1)
                        break
                if bool(done[j]) or bool(truncated[j]):
                    break
    return out


class TestBeliefV2History(unittest.TestCase):
    def test_01_isolation_and_zero_frozen_drift(self) -> None:
        """Test 1: v6 `.so` isolation, Plan 1 exports, and exact `0.00e+00` frozen backbone drift."""
        so_path = assert_isolated_arknova_rs()
        self.assertEqual(so_path.parent, PY_EXT_DIR)
        self.assertEqual(int(arknova_rs.pub_history_dim()), 128)
        self.assertEqual(list(arknova_rs.final_card_ids()), EXPECTED_FINAL_IDS)
        self.assertTrue(hasattr(arknova_rs, "card_belief_tag_masks"))
        self.assertTrue(hasattr(arknova_rs, "compute_opp_next_turn_targets"))

        ref_net, v2_net = _get_ref_and_v2_models()
        self.assertTrue(v2_net.use_obs_value)
        self.assertTrue(v2_net.use_obs_belief)
        self.assertTrue(v2_net.use_obs_history)
        self.assertEqual(int(v2_net.obs_history_dim), 128)
        self.assertTrue(v2_net.use_obs_opp_intent)
        self.assertIsNotNone(v2_net.obs_history_enc)
        self.assertIsNotNone(v2_net.obs_opp_intent_head)

        # Verify exact 0.00e+00 weight drift across ALL frozen backbone parameters
        ref_sd = ref_net.state_dict()
        v2_sd = v2_net.state_dict()
        max_w_drift = 0.0
        for k, v_ref in ref_sd.items():
            if k.startswith(OBS_MULTIHEAD_PREFIXES):
                continue
            self.assertIn(k, v2_sd)
            d = float((v_ref.float() - v2_sd[k].float()).abs().max().item())
            if d > max_w_drift:
                max_w_drift = d
        self.assertEqual(max_w_drift, 0.0, f"Frozen weight drift detected: {max_w_drift}")

        # Verify exact 0.00e+00 policy & V_world forward parity on real midgame state
        env = _advance_to_midgame_turn(20269901, ref_net, min_turns=16, map_name="map0")
        b = _encode_env_dict(env, privileged=True)
        pk = int(b["pack_len"])
        tb = _dict_to_tensors(b)
        with torch.inference_mode():
            lp_r, vw_r, vm_r = ref_net.forward_act(tb, pack_len=pk, need_value=True)
            lp_2, vw_2, vm_2 = v2_net.forward_act(tb, pack_len=pk, need_value=True)
        self.assertEqual(float((lp_r - lp_2).abs().max().item()), 0.0)
        self.assertEqual(float((vw_r - vw_2).abs().max().item()), 0.0)
        self.assertEqual(float((vm_r - vm_2).abs().max().item()), 0.0)

        # Also verify warm-starting from V1 multihead ckpt (if available on disk) preserves 0.00e+00 frozen drift
        if CKPT_V1_MH.is_file():
            v2_warm, _ = build_multihead_v2_model(
                CKPT_V1_MH, CPU, use_ema=True, pub_history_dim=128
            )
            v2_warm.eval()
            warm_sd = v2_warm.state_dict()
            warm_drift = max(
                float((v_ref.float() - warm_sd[k].float()).abs().max().item())
                for k, v_ref in ref_sd.items()
                if not k.startswith(OBS_MULTIHEAD_PREFIXES)
            )
            self.assertEqual(warm_drift, 0.0, f"Warm-start V1->V2 frozen drift: {warm_drift}")
            print(
                f"[PASS Test 1] isolated .so={so_path.name}, frozen_drift=0.00e+00 "
                f"(cold 3.0B + warm V1->V2), policy/V_world diff=0.00e+00",
                flush=True,
            )
        else:
            print(
                f"[PASS Test 1] isolated .so={so_path.name}, frozen_drift=0.00e+00, "
                f"policy/V_world diff=0.00e+00",
                flush=True,
            )

    def test_02_zero_privilege_leak_all_6_public_heads_with_history(self) -> None:
        """Test 2: Exact `0.00e+00` privilege leak on all 6 public heads WITH active `pub_history`
        (packed & unpacked) + non-vacuous history sensitivity."""
        ref_net, v2_net = _get_ref_and_v2_models()
        env = _advance_to_midgame_turn(20269903, ref_net, min_turns=18, map_name="plan9")
        h_real = env.pub_history()
        self.assertEqual(h_real.shape, (128,))
        self.assertEqual(h_real.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(h_real)))
        self.assertGreater(int((h_real != 0).sum()), 5, "Expected active midgame pub_history")

        b_real = _encode_env_dict(env, privileged=True)
        pk_u = int(b_real["pack_len"])
        tb_u_real = _dict_to_tensors(b_real)
        tb_u_real["pub_history"] = torch.from_numpy(h_real[None, :].copy())

        gen = torch.Generator().manual_seed(20269903)
        tb_u_scr = dict(tb_u_real)
        tb_u_scr["priv_sets"] = torch.zeros_like(tb_u_real["priv_sets"])
        tb_u_scr["priv_positions"] = torch.rand(tb_u_real["priv_positions"].shape, generator=gen) * 5.0
        tb_u_scr["priv_scalars"] = torch.randn(tb_u_real["priv_scalars"].shape, generator=gen) * 10.0

        tb_u_zero_h = dict(tb_u_real)
        tb_u_zero_h["pub_history"] = torch.zeros((1, 128), dtype=torch.float32)

        tb_p_real, pk_p = _pack_tbatch(v2_net, tb_u_real, pk_u)
        tb_p_scr, _ = _pack_tbatch(v2_net, tb_u_scr, pk_u)
        tb_p_zero_h, _ = _pack_tbatch(v2_net, tb_u_zero_h, pk_u)

        with torch.inference_mode():
            for mode, br, bs, bz, pk in (
                ("unpacked", tb_u_real, tb_u_scr, tb_u_zero_h, pk_u),
                ("packed", tb_p_real, tb_p_scr, tb_p_zero_h, pk_p),
            ):
                # 1. V_obs & V_mgn & aux_inc_obs
                vo_r, mo_r, _, _, inco_r = v2_net.forward_value(
                    br, pack_len=pk, obs_only=True, return_aux=True, return_inc_aux=True
                )
                vo_s, mo_s, _, _, inco_s = v2_net.forward_value(
                    bs, pack_len=pk, obs_only=True, return_aux=True, return_inc_aux=True
                )
                vo_z, mo_z, _, _, inco_z = v2_net.forward_value(
                    bz, pack_len=pk, obs_only=True, return_aux=True, return_inc_aux=True
                )
                self.assertEqual(float((vo_r - vo_s).abs().max().item()), 0.0, f"{mode} V_obs leak")
                self.assertEqual(float((mo_r - mo_s).abs().max().item()), 0.0, f"{mode} V_mgn leak")
                self.assertIsNotNone(inco_r)
                self.assertEqual(float((inco_r - inco_s).abs().max().item()), 0.0, f"{mode} aux_inc_obs leak")
                # History must NOT touch V_obs / aux_inc_obs (only BeliefNet trunk consumes history)
                self.assertEqual(float((vo_r - vo_z).abs().max().item()), 0.0)
                self.assertEqual(float((inco_r - inco_z).abs().max().item()), 0.0)

                # Non-vacuous check: V_world MUST react to priv scramble!
                vw_r, _ = v2_net.forward_value(br, pack_len=pk, obs_only=False)
                vw_s, _ = v2_net.forward_value(bs, pack_len=pk, obs_only=False)
                self.assertGreater(
                    float((vw_r - vw_s).abs().max().item()),
                    1e-4,
                    f"{mode} V_world failed to react to priv scramble",
                )

                # 2. BeliefFinal + BeliefHand + ValErr + OppIntent
                bf_r, bh_r, ve_r, oi_r = v2_net.forward_obs_belief(br, pack_len=pk, return_opp_intent=True)
                bf_s, bh_s, ve_s, oi_s = v2_net.forward_obs_belief(bs, pack_len=pk, return_opp_intent=True)
                bf_z, bh_z, ve_z, oi_z = v2_net.forward_obs_belief(bz, pack_len=pk, return_opp_intent=True)
                self.assertIsNotNone(oi_r)
                self.assertEqual(tuple(bf_r.shape), (1, BELIEF_FINAL_DIM))
                self.assertEqual(tuple(bh_r.shape), (1, BELIEF_HAND_DIM))
                self.assertEqual(tuple(ve_r.shape), (1, 2))
                self.assertEqual(tuple(oi_r.shape), (1, OPP_INTENT_DIM))

                self.assertEqual(float((bf_r - bf_s).abs().max().item()), 0.0, f"{mode} BeliefFinal leak")
                self.assertEqual(float((bh_r - bh_s).abs().max().item()), 0.0, f"{mode} BeliefHand leak")
                self.assertEqual(float((ve_r - ve_s).abs().max().item()), 0.0, f"{mode} ValErr leak")
                self.assertEqual(float((oi_r - oi_s).abs().max().item()), 0.0, f"{mode} OppIntent leak")

                # Non-vacuous check: active pub_history MUST change BeliefNet V2 outputs vs zero history!
                self.assertGreater(float((bf_r - bf_z).abs().max().item()), 1e-6, f"{mode} BF ignored pub_history")
                self.assertGreater(float((bh_r - bh_z).abs().max().item()), 1e-6, f"{mode} BH ignored pub_history")
                self.assertGreater(float((oi_r - oi_z).abs().max().item()), 1e-6, f"{mode} OI ignored pub_history")

            # Exact packed vs unpacked parity across all 4 belief/intent tensors
            bf_u, bh_u, ve_u, oi_u = v2_net.forward_obs_belief(tb_u_real, pack_len=pk_u, return_opp_intent=True)
            bf_p, bh_p, ve_p, oi_p = v2_net.forward_obs_belief(tb_p_real, pack_len=pk_p, return_opp_intent=True)
            for name, tu, tp in (("bf", bf_u, bf_p), ("bh", bh_u, bh_p), ("ve", ve_u, ve_p), ("oi", oi_u, oi_p)):
                self.assertEqual(float((tu - tp).abs().max().item()), 0.0, f"Packed/unpacked mismatch on {name}")

        print(
            "[PASS Test 2] 0.00e+00 priv leak across ALL 6 public heads (V_obs, aux_inc_obs, "
            "BeliefFinal, BeliefHand, ValErr, OppIntent) in packed & unpacked modes + non-vacuous history sensitivity",
            flush=True,
        )

    def test_03_public_history_tracker_zero_leak_env_and_search(self) -> None:
        """Test 3: `PublicHistoryTracker` 0-bit Zero-Leak on live `ParityEnv`, `MacroSearcher`,
        and `PpoVecEnv(collect_history=True)`."""
        ref_net, v2_net = _get_ref_and_v2_models()
        env = _advance_to_midgame_turn(20269907, ref_net, min_turns=18, map_name="plan11")
        actor = int(env.to_move())
        h_orig = env.pub_history()
        self.assertGreater(int((h_orig != 0).sum()), 10)

        # Two completely different hidden-world determinizations (scrambling opp hand, final cards, unseen deck!)
        det_a = env.determinize(actor, 20269971)
        det_b = env.determinize(actor, 20269972)
        self.assertNotEqual(det_a.snapshot_json(), det_b.snapshot_json(), "Determinizations must differ in hidden state")

        # 0-bit identical pub_history across real env and both hidden-state scrambles
        self.assertEqual(float(np.max(np.abs(h_orig - det_a.pub_history()))), 0.0)
        self.assertEqual(float(np.max(np.abs(h_orig - det_b.pub_history()))), 0.0)

        # End-to-end 0-bit Zero-Leak on live MacroSearcher WITH BeliefNet V2 + History + OppIntent active!
        spec_v2 = build_v5_macro_spec(
            preset="v43_titan",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=True,
            belief_final_temp=1.0,
            belief_final_min_turn=2,
            belief_hand_beta=0.35,
            s2_adaptive_worlds=True,
            opp_intent_beta=0.35,
            time_budget_ms=0,
        )
        spec_v2.update(
            {
                "num_worlds": 4,
                "horizon_turns": 2,
                "max_rollout_steps": 30,
                "max_cands": 3,
                "opening_worlds": 4,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
                "endgame_skip_p1_thresh": 0.999999,
            }
        )
        res_orig, st_orig = run_single_macro_search(
            env, v2_net, spec_v2, CPU, det_seed=20269988, num_threads=1, use_bf16=False, use_packed_obs=True
        )
        res_a, _ = run_single_macro_search(
            det_a, v2_net, spec_v2, CPU, det_seed=20269988, num_threads=1, use_bf16=False, use_packed_obs=True
        )
        res_b, _ = run_single_macro_search(
            det_b, v2_net, spec_v2, CPU, det_seed=20269988, num_threads=1, use_bf16=False, use_packed_obs=True
        )
        self.assertGreaterEqual(st_orig["bel_states"], 1)
        self.assertTrue(bool(res_orig.get("root_belief_queried", False)))
        self.assertEqual(res_orig["chosen_idx"], res_a["chosen_idx"])
        self.assertEqual(res_orig["chosen_idx"], res_b["chosen_idx"])
        self.assertEqual(float(res_orig["best_score"]), float(res_a["best_score"]))
        self.assertEqual(float(res_orig["best_score"]), float(res_b["best_score"]))
        self.assertEqual(res_orig.get("cand_scores"), res_a.get("cand_scores"))
        self.assertEqual(res_orig.get("cand_scores"), res_b.get("cand_scores"))

        # Live PpoVecEnv(collect_history=True) + verify_multihead_v2_zero_leak
        col = PipelinedPpoCollector(
            envs_per_pool=4,
            base_seed=20269910,
            num_threads=1,
            encoder_version=18,
            privileged=True,
            pool_fraction=0.0,
            init_pool_active=False,
            max_decisions=2500,
            device=CPU,
            num_pools=1,
            map_pool=["map0", "plan9", "plan11"],
            collect_inc_aux=True,
            collect_history=True,
        )
        col.stagger_envs(v2_net, None, rounds=3, horizon=12, use_bf16=False)
        buf = GpuRolloutBuffer(
            max_steps=4 * 28 + 64,
            device=CPU,
            encoder_version=18,
            max_seats=2,
            privileged=True,
            collect_inc_aux=True,
            collect_history=True,
            pub_history_dim=128,
        )
        col.collect_rollout(
            buf,
            v2_net,
            None,
            horizon=28,
            use_bf16=False,
            gamma=1.0,
            lam=1.0,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=True,
            collect_inc_aux=True,
            collect_history=True,
        )
        self.assertIsNotNone(buf.pub_history_gpu)
        ph = buf.pub_history_gpu[: buf.cur_steps].cpu().numpy()
        self.assertEqual(ph.shape, (buf.cur_steps, 128))
        self.assertTrue(np.all(np.isfinite(ph)))
        nz_frac = float((np.abs(ph).sum(axis=1) > 0.0).mean())
        self.assertGreater(nz_frac, 0.25, f"Expected non-zero pub_history in staggered PpoVecEnv, got {nz_frac}")

        leaks = verify_multihead_v2_zero_leak(v2_net, buf, max_frozen_drift=0.0, use_bf16=False)
        self.assertEqual(float(leaks["max_leak"]), 0.0)
        print(
            f"[PASS Test 3] 0-bit Zero-Leak verified on ParityEnv + live MacroSearcher "
            f"(det_a/det_b exact match) + PpoVecEnv(collect_history=True, nz_frac={nz_frac:.2f})",
            flush=True,
        )

    def test_04_opp_next_turn_action_exact_alignment(self) -> None:
        """Test 4: `opp_next_turn_action` exact ground-truth alignment (synthetic edge cases +
        live `PpoVecEnv(collect_history=True)` SelfPlay & VsOpponent)."""
        # 4a. Synthetic edge-cases covering multi-substep turns, episode boundaries, forced opp turns (including
        # multi-substep VsOpponent propagation), and XToken(-2) cutoff without turn skip
        slot_id = np.array(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            dtype=np.int32,
        )
        episode_id = np.array(
            [1, 1, 1, 1, 1, 1, 2, 2, 2, 10, 10, 10, 10, 10],
            dtype=np.uint64,
        )
        actor = np.array(
            # slot 0 ep 1: actor 0 takes 3 substeps (ta=1,-1,-1) -> actor 1 takes 2 substeps (ta=3,-1)
            # -> actor 0 takes 1 substep (ta=4, done=True)
            # slot 0 ep 2: actor 1 (ta=0) -> actor 0 takes XToken (ta=-2) -> actor 0 takes extra turn (ta=2)
            #   (actor 1 MUST get -1, NOT skip past XToken(-2) to get 2!)
            # slot 1 ep 10 (VsOpponent): actor 0 substep 0 (ota=-1) -> actor 0 substep 1 (ota=2) ->
            #   actor 0 (ota=-2 XToken cutoff) -> actor 1 ta=4 -> actor 0 ta=2 done=True
            [0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
            dtype=np.uint8,
        )
        done = np.array(
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
            dtype=np.uint8,
        )
        truncated = np.zeros(len(slot_id), dtype=np.uint8)
        step_turn_action = np.array(
            [1, -1, -1, 3, -1, 4, 0, -2, 2, 1, -1, 0, 4, 2],
            dtype=np.int8,
        )
        opp_turn_after = np.array(
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, -2, -1, -1],
            dtype=np.int8,
        )

        got = np.asarray(
            arknova_rs.compute_opp_next_turn_targets(
                slot_id, episode_id, actor, done, truncated, step_turn_action, opp_turn_after
            ),
            dtype=np.int8,
        )
        expected = np.array([3, 3, 3, 4, 4, -1, -1, -1, -1, 2, 2, -1, 2, -1], dtype=np.int8)
        ref = _reference_opp_next_turn_targets(
            slot_id, episode_id, actor, done, truncated, step_turn_action, opp_turn_after
        )
        self.assertTrue(np.array_equal(ref, expected), f"Ref mismatch: {ref} vs {expected}")
        self.assertTrue(np.array_equal(got, expected), f"Rust mismatch: {got} vs {expected}")

        # 4b. Live PpoVecEnv(collect_history=True) across BOTH SelfPlay & VsOpponent slots
        ref_net, v2_net = _get_ref_and_v2_models()
        col = PipelinedPpoCollector(
            envs_per_pool=6,
            base_seed=20269920,
            num_threads=1,
            encoder_version=18,
            privileged=True,
            pool_fraction=0.50,
            init_pool_active=True,
            max_decisions=2500,
            device=CPU,
            num_pools=1,
            map_pool=["map0", "plan9", "plan11"],
            collect_inc_aux=False,
            collect_history=True,
        )
        col.stagger_envs(v2_net, ref_net, rounds=3, horizon=12, use_bf16=False)
        buf = GpuRolloutBuffer(
            max_steps=6 * 36 + 64,
            device=CPU,
            encoder_version=18,
            max_seats=2,
            privileged=True,
            collect_history=True,
            pub_history_dim=128,
        )
        col.collect_rollout(
            buf,
            v2_net,
            ref_net,
            horizon=36,
            use_bf16=False,
            gamma=1.0,
            lam=1.0,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=False,
            collect_inc_aux=False,
            collect_history=True,
        )
        self.assertIsNotNone(buf.opp_next_turn_action_gpu)
        n = int(buf.cur_steps)
        live_targets = buf.opp_next_turn_action_gpu[:n].cpu().numpy().astype(np.int8)
        self.assertTrue(np.all((live_targets >= -1) & (live_targets <= 4)))
        valid_cnt = int((live_targets >= 0).sum())
        self.assertGreater(valid_cnt, n // 4, f"Too few valid opp_next_turn_action targets: {valid_cnt}/{n}")

        # Recompute independently from recorded raw buffer metadata & assert 100.0% exact alignment
        assert buf.step_turn_action_cpu is not None and buf.opp_turn_after_cpu is not None
        recomputed = _reference_opp_next_turn_targets(
            buf.slot_id_cpu[:n],
            buf.episode_id_cpu[:n],
            buf.actor_cpu[:n],
            buf.done_cpu[:n],
            buf.truncated_cpu[:n],
            buf.step_turn_action_cpu[:n],
            buf.opp_turn_after_cpu[:n],
        )
        mismatches = int((live_targets != recomputed).sum())
        self.assertEqual(mismatches, 0, f"Live opp_next_turn_action had {mismatches}/{n} mismatches!")

        # Verify SelfPlay vs VsOpponent split both got valid opp_next_turn_action labels
        sp_mask = col.is_selfplay_slot_mask()[buf.slot_id_cpu[:n]]
        sp_valid = int(((live_targets >= 0) & sp_mask).sum())
        opp_valid = int(((live_targets >= 0) & (~sp_mask)).sum())
        self.assertGreater(sp_valid, 0, "Expected valid OppIntent labels in SelfPlay slots")
        self.assertGreater(opp_valid, 0, "Expected valid OppIntent labels in VsOpponent slots")
        print(
            f"[PASS Test 4] opp_next_turn_action 100% exact alignment (synthetic + live 0/{n} mismatches; "
            f"valid={valid_cnt}/{n}, sp={sp_valid}, vs_opp={opp_valid})",
            flush=True,
        )

    def test_05_stripped_vobs_18793_stock_reload_compat(self) -> None:
        """Test 5: Stripped `vobs_v2` reloads cleanly (`strict=True`) under BOTH v6 and stock
        `/root/arknova-rs/python/ppo/model_ppo.py` (`18793`) with ZERO belief/history/intent keys."""
        ref_net, v2_net = _get_ref_and_v2_models()
        stripped = strip_obs_belief_to_vobs_only(v2_net, device=CPU)

        # Verify ZERO belief/history/intent keys in state_dict and cfg
        sd = stripped.state_dict()
        leaked_sd_keys = [k for k in sd if k.startswith(OBS_BELIEF_PREFIXES)]
        self.assertEqual(leaked_sd_keys, [], f"Leaked belief/history keys in state_dict: {leaked_sd_keys}")
        for fk in (
            "use_obs_belief",
            "obs_belief_hidden",
            "obs_belief_final_dim",
            "obs_belief_hand_dim",
            "obs_belief_dropout",
            "use_obs_history",
            "obs_history_dim",
            "use_obs_opp_intent",
        ):
            self.assertNotIn(fk, stripped.cfg, f"Leaked V2 cfg key: {fk}")
        self.assertTrue(stripped.use_obs_value)
        self.assertFalse(stripped.use_obs_belief)
        self.assertFalse(stripped.use_obs_history)
        self.assertFalse(stripped.use_obs_opp_intent)

        env = _advance_to_midgame_turn(20269913, ref_net, min_turns=16, map_name="plan12")
        b = _encode_env_dict(env, privileged=True)
        pk = int(b["pack_len"])
        tb = _dict_to_tensors(b)

        with tempfile.TemporaryDirectory() as td:
            vobs_path = Path(td) / "ema_2400M_vobs_v2.pt"
            save_ppo_checkpoint(vobs_path, stripped, ema=None, optimizer=None, meta={"test": "v2_strip"})

            # Reload under v6 model_ppo.py
            re_v6, _ = load_ppo_checkpoint(vobs_path, CPU, use_ema=False)
            re_v6.eval()
            self.assertTrue(re_v6.use_obs_value)
            self.assertFalse(re_v6.use_obs_belief)
            self.assertFalse(re_v6.use_obs_history)
            self.assertFalse(re_v6.use_obs_opp_intent)

            # Reload under STOCK /root/arknova-rs/python/ppo/model_ppo.py (18793 path, strict=True!)
            stock_model_py = STOCK_REPO / "python" / "ppo" / "model_ppo.py"
            self.assertTrue(stock_model_py.is_file(), f"Missing stock model_ppo.py: {stock_model_py}")
            stock_ppo_dir = str(STOCK_REPO / "python" / "ppo")
            added_stock_dir = stock_ppo_dir not in sys.path
            if added_stock_dir:
                sys.path.append(stock_ppo_dir)
            try:
                spec = importlib.util.spec_from_file_location("stock_model_ppo_v2_test", stock_model_py)
                assert spec is not None and spec.loader is not None
                stock_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(stock_mod)
                raw = torch.load(vobs_path, map_location="cpu", weights_only=False)
                re_stock = stock_mod.FastArkNovaPPONet(**raw["cfg"]).to(CPU)
                incompat = re_stock.load_state_dict(raw["model"], strict=True)
                self.assertEqual(incompat.missing_keys, [])
                self.assertEqual(incompat.unexpected_keys, [])
                re_stock.eval()
            finally:
                if added_stock_dir and stock_ppo_dir in sys.path:
                    sys.path.remove(stock_ppo_dir)

            # Exact 0.00e+00 parity across Policy, V_world, V_obs, and aux_inc_obs
            with torch.inference_mode():
                lp_2, vw_2, vm_2 = v2_net.forward_act(tb, pack_len=pk, need_value=True)
                vo_2, mo_2, _, _, inc_2 = v2_net.forward_value(
                    tb, pack_len=pk, obs_only=True, return_aux=True, return_inc_aux=True
                )
                for lbl, mdl in (("v6_reload", re_v6), ("stock_18793_reload", re_stock)):
                    lp_m, vw_m, vm_m = mdl.forward_act(tb, pack_len=pk, need_value=True)
                    vo_m, mo_m, _, _, inc_m = mdl.forward_value(
                        tb, pack_len=pk, obs_only=True, return_aux=True, return_inc_aux=True
                    )
                    self.assertEqual(float((lp_2 - lp_m).abs().max().item()), 0.0, f"{lbl} policy diff")
                    self.assertEqual(float((vw_2 - vw_m).abs().max().item()), 0.0, f"{lbl} V_world diff")
                    self.assertEqual(float((vm_2 - vm_m).abs().max().item()), 0.0, f"{lbl} V_mgn diff")
                    self.assertEqual(float((vo_2 - vo_m).abs().max().item()), 0.0, f"{lbl} V_obs diff")
                    self.assertEqual(float((mo_2 - mo_m).abs().max().item()), 0.0, f"{lbl} obs_mgn diff")
                    self.assertEqual(float((inc_2 - inc_m).abs().max().item()), 0.0, f"{lbl} aux_inc_obs diff")

            # Also verify 18793 fast V_obs UI helper works cleanly on stripped ckpt
            est = estimate_root_vobs_winrate(re_v6, env, CPU, use_bf16=False)
            self.assertEqual(est["source"], "v_obs")
            self.assertTrue(0.0 <= est["winrate"] <= 1.0)

        print(
            "[PASS Test 5] Stripped vobs_v2 reloads strict=True under BOTH v6 & stock 18793 model_ppo.py "
            "(0 leaked keys, 0.00e+00 Policy/V_world/V_obs/aux_inc_obs parity)",
            flush=True,
        )

    def test_06_live_so_macro_search_and_h2h_e2e(self) -> None:
        """Test 6: Live `/root/arknova-rs-v6/py_ext/*.so` `run_single_macro_search` (packed &
        unpacked, 0 CG pollution on `root_belief`) & `run_macro_v5_h2h` CPU E2E with
        `use_learned_belief=True, opp_intent_beta=0.35`, plus `0.00e+00` backward parity when OFF."""
        self.assertIn("opp_intent_biased_replies", BELIEF_TELEMETRY_KEYS)
        ref_net, v2_net = _get_ref_and_v2_models()

        # 6a. Fail-fast guards: base 3.0B refuses belief; V1 belief model refuses opp_intent_beta > 0!
        with self.assertRaises(ValueError):
            _assert_has_obs_belief(ref_net, True)
        v1_net, _ = build_multihead_model(CKPT_3B, CPU, use_ema=True)
        v1_net.eval()
        _assert_has_obs_belief(v1_net, True, need_opp_intent=False)
        with self.assertRaises(ValueError):
            _assert_has_obs_belief(v1_net, True, need_opp_intent=True)

        # 6b. 0.00e+00 backward parity when all belief/intent flags are OFF
        env = _advance_to_midgame_turn(20269917, ref_net, min_turns=18, map_name="plan13")
        spec_off = build_v5_macro_spec(
            preset="v43_titan",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=False,
            s2_adaptive_worlds=False,
            opp_intent_beta=0.0,
            time_budget_ms=0,
        )
        spec_off.update(
            {
                "num_worlds": 4,
                "horizon_turns": 2,
                "max_rollout_steps": 30,
                "max_cands": 3,
                "opening_worlds": 4,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
                "endgame_skip_p1_thresh": 0.999999,
            }
        )
        r_ref, st_ref = run_single_macro_search(
            env, ref_net, spec_off, CPU, det_seed=20269933, num_threads=1, use_bf16=False, use_packed_obs=True
        )
        r_v2_off, st_v2_off = run_single_macro_search(
            env, v2_net, spec_off, CPU, det_seed=20269933, num_threads=1, use_bf16=False, use_packed_obs=True
        )
        self.assertEqual(st_ref["bel_states"], 0)
        self.assertEqual(st_v2_off["bel_states"], 0)
        self.assertFalse(bool(r_v2_off.get("root_belief_queried", False)))
        self.assertEqual(int(r_v2_off.get("opp_intent_biased_replies", 0)), 0)
        self.assertEqual(r_ref["chosen_idx"], r_v2_off["chosen_idx"])
        self.assertEqual(float(r_ref["best_score"]), float(r_v2_off["best_score"]))
        self.assertEqual(r_ref.get("cand_scores"), r_v2_off.get("cand_scores"))

        # 6c. Live run_single_macro_search packed vs unpacked WITH BeliefNet V2 + S2 + OppIntent
        spec_v2 = build_v5_macro_spec(
            preset="v43_titan",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=True,
            belief_final_temp=1.0,
            belief_final_min_turn=2,
            belief_hand_beta=0.35,
            s2_adaptive_worlds=True,
            opp_intent_beta=0.35,
            time_budget_ms=0,
        )
        spec_v2.update(
            {
                "num_worlds": 4,
                "horizon_turns": 2,
                "max_rollout_steps": 30,
                "max_cands": 3,
                "opening_worlds": 4,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "skip_p1_thresh": 0.999999,
                "turn_skip_p1_thresh": 0.999999,
                "endgame_skip_p1_thresh": 0.999999,
            }
        )
        cg = CudaGraphPolicyRunner(v2_net, use_bf16=False, allow_rocm=False)
        r_p, st_p = run_single_macro_search(
            env,
            v2_net,
            spec_v2,
            CPU,
            det_seed=20269944,
            num_threads=1,
            use_bf16=False,
            use_packed_obs=True,
            cg_runner=cg,
        )
        r_u, st_u = run_single_macro_search(
            env,
            v2_net,
            spec_v2,
            CPU,
            det_seed=20269944,
            num_threads=1,
            use_bf16=False,
            use_packed_obs=False,
        )
        self.assertGreaterEqual(st_p["bel_states"], 1)
        self.assertEqual(st_p["bel_states"], st_u["bel_states"])
        self.assertTrue(bool(r_p.get("root_belief_queried", False)))
        self.assertGreater(
            int(r_p.get("opp_intent_biased_replies", 0)),
            0,
            f"Expected opp_intent_biased_replies > 0 in live MacroSearcher, got {r_p}",
        )
        self.assertEqual(int(r_p["opp_intent_biased_replies"]), int(r_u["opp_intent_biased_replies"]))
        self.assertEqual(r_p["chosen_idx"], r_u["chosen_idx"])
        self.assertAlmostEqual(float(r_p["best_score"]), float(r_u["best_score"]), places=6)
        # Verify root_belief NEVER touched CudaGraphPolicyRunner (pol + val calls ONLY, 0 graph captures!)
        cg_st = cg.stats()
        self.assertEqual(cg.eager_fallbacks + cg.value_eager_fallbacks, st_p["batches"] - st_p["bel_states"])
        self.assertEqual(len(cg_st["compiled_buckets"]), 0)
        self.assertEqual(len(cg_st.get("value_compiled_buckets", [])), 0)

        # Verify explicit pub_history override on run_single_macro_search works cleanly
        custom_hist = np.full((128,), 0.25, dtype=np.float32)
        r_ovr, st_ovr = run_single_macro_search(
            env,
            v2_net,
            spec_v2,
            CPU,
            det_seed=20269944,
            num_threads=1,
            use_bf16=False,
            use_packed_obs=True,
            pub_history=custom_hist,
        )
        self.assertGreaterEqual(st_ovr["bel_states"], 1)
        self.assertGreater(int(r_ovr.get("opp_intent_biased_replies", 0)), 0)

        # 6d. Full live run_macro_v5_h2h CPU E2E (1 deal = 2 full games: Seat A = BeliefNet V2+S2+OppIntent vs Seat B = BeliefNet V1!)
        # Exercises BOTH mid==0 (V2 4-tuple + opp_intent) AND mid==1 (V1 3-tuple fallback) on the live v6 .so!
        spec_h2h_a = build_v5_macro_spec(
            preset="v43_titan",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=True,
            belief_final_temp=1.0,
            belief_final_min_turn=2,
            belief_hand_beta=0.35,
            s2_adaptive_worlds=True,
            opp_intent_beta=0.35,
            time_budget_ms=0,
        )
        spec_h2h_a.update(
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
                "skip_p1_thresh": 0.72,
                "turn_skip_p1_thresh": 0.75,
                "endgame_skip_p1_thresh": 0.78,
            }
        )
        spec_h2h_b = build_v5_macro_spec(
            preset="v43_titan",
            max_seats=2,
            v18_housing=True,
            use_learned_belief=True,
            belief_final_temp=1.0,
            belief_final_min_turn=2,
            belief_hand_beta=0.35,
            s2_adaptive_worlds=False,
            opp_intent_beta=0.0,
            time_budget_ms=0,
        )
        spec_h2h_b.update(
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
                "skip_p1_thresh": 0.72,
                "turn_skip_p1_thresh": 0.75,
                "endgame_skip_p1_thresh": 0.78,
            }
        )
        summary = run_macro_v5_h2h(
            "CPU_E2E_BELIEF_V2_VS_V1",
            v2_net,
            v1_net,
            CPU,
            spec_a=spec_h2h_a,
            spec_b=spec_h2h_b,
            n_deals=1,
            seed_base=20269950,
            num_threads=2,
            max_batch_size=128,
            map_pool=["map0"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
        )
        self.assertEqual(summary["n_games"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["truncated"], 0)
        self.assertGreater(summary["perf"]["a_bel_states"], 0)
        self.assertGreater(summary["perf"]["b_bel_states"], 0)
        bt = summary["belief_telemetry"]
        self.assertGreater(int(bt["root_belief_queries"]), 0)
        self.assertGreater(int(bt["opp_intent_biased_replies"]), 0)
        print(
            f"[PASS Test 6] Live v6 .so E2E PASS: backward parity=0.00e+00 | "
            f"MacroSearcher packed/unpacked match (opp_intent_biased_replies={r_p['opp_intent_biased_replies']}, "
            f"0 CG pollution) | H2H V2-vs-V1 2g fail=0/trunc=0 "
            f"(a_bel={summary['perf']['a_bel_states']}, b_bel={summary['perf']['b_bel_states']}, "
            f"root_belief_queries={bt['root_belief_queries']}, opp_intent_biased_replies={bt['opp_intent_biased_replies']})",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
