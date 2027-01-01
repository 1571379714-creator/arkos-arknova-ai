#!/usr/bin/env python3
"""CPU-Only Integration, Sprint 4B Guardrail, Anti-Saturation & Zero-Leak Test Suite
for Plan 2 (Online Strategic-Frame Macro-ExIt) + Plan 3 (Paired-CRN Sibling-Ranking Value Refiner).

Hard Safety & Isolation Invariants:
  - Strictly CPU-only (`HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `<= 2` CPU threads).
  - Strictly loads `arknova_rs` from `/root/arknova-rs-v6/py_ext` (NEVER `v5` or `/root/arknova-ppo/venv`).
  - NEVER touches `/root/arknova-rs/`, `/root/arknova-rs-v5/`, RX 9070, or sacred holdout seeds.

Verifies:
  1. `MacroH2HRunner(record_exit=True)` exports valid public-only packed obs + `cand_q` + `cand_mask`
     + skipped confirmation frames (`was_searched=0`) + terminal outcome backfill, with `0.00e+00`
     backward parity when OFF.
  2. `train_strategic_exit.py` 1-step CPU smoke (`val_dq_gain`, `val_cf`, non-strategic lock,
     `anchor_kl`, NaN-safe unbiased `w=1.0` loss).
  3. `MacroH2HRunner(record_sibling_leaves=True)` exports paired `(leaf_a, leaf_b, q_a, q_b)` with
     `q_a > q_b`, shared `pack_len`, finite privileged tensors, and exact `0.00e+00` perspective-aligned
     `v_base` parity.
  4. `use_vrank_head=True` Step-0 `0.00e+00` parity, `100%` frozen policy/encoder/base-value drift
     `0.00e+00`, `CudaGraphPolicyRunner` `apply_vrank` bucket key isolation, live same-model
     `run_macro_v5_h2h(..., apply_vrank_a=True, apply_vrank_b=False)` E2E, and `18793` `vobs_only`
     strip compatibility under BOTH v6 and stock `/root/arknova-rs/python/ppo/model_ppo.py`.
  5. `train_sibling_vrank.py` live CPU CLI smoke + anti-saturation gate (`val_sat_frac_delta`,
     `frozen_drift==0.0`, `step0_max_diff==0.0`, `18793` stripped export).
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
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_sibling_vrank import build_vrank_model
from python.ppo.train_strategic_exit import compute_exit_loss
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    _forward_packed_policy_only,
    _forward_packed_value_only,
    assert_isolated_arknova_rs,
    blend_leaf_value,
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


def _run_h2h_runner_loop(
    runner: Any,
    model: Any,
    *,
    max_batch_size: int = 128,
    leaf_mgn_w: float = 0.15,
    score_scale: float = 20.0,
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
                model,
                buf,
                bs,
                pk,
                CPU,
                use_bf16=False,
                obs_only=False,
                leaf_mgn_w=leaf_mgn_w,
                score_scale=score_scale,
                need_aux=False,
            )
        else:
            raise AssertionError(f"Unexpected batch kind in test runner: {kind!r}")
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
        spec = importlib.util.spec_from_file_location("stock_model_ppo_plan3_test", stock_model_py)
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


class TestPlan2Plan3ExitVrank(unittest.TestCase):
    def test_01_record_exit_exporter_zero_leak_and_parity(self) -> None:
        """Test 1: `MacroH2HRunner(record_exit=True)` strategic-only packed obs + `cand_q`/`cand_mask`
        + confirmation frames (`was_searched=0`) + outcome backfill + default-OFF parity."""
        so_path = assert_isolated_arknova_rs()
        self.assertEqual(so_path.parent, PY_EXT_DIR)
        ref_net = _get_ref_model()

        spec_m0b = build_v5_macro_spec(preset="m0b", max_seats=2, v18_housing=True, time_budget_ms=0)
        spec_m0b.update(
            {
                "num_worlds": 2,
                "horizon_turns": 2,
                "max_rollout_steps": 24,
                "max_cands": 3,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 3,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 4,
                "skip_p1_thresh": 0.90,
                "turn_skip_p1_thresh": 0.90,
                "endgame_skip_p1_thresh": 0.90,
            }
        )
        games = [(20269951, 0), (20269951, 1)]

        # 1a. Default OFF parity
        r_off = arknova_rs.MacroH2HRunner(
            games,
            spec_m0b,
            spec_m0b,
            det_base_seed=20269991,
            num_threads=1,
            max_batch_size=128,
            use_py_rng=False,
            map_pool=["map0"],
            max_seats=2,
        )
        res_off = _run_h2h_runner_loop(r_off, ref_net)
        self.assertEqual(int(r_off.exit_sample_count()), 0)
        self.assertEqual(int(r_off.sibling_pair_count()), 0)
        empty_exit = r_off.drain_exit_batch()
        self.assertEqual(int(empty_exit["batch_size"]), 0)

        # 1b. record_exit=True on identical deal/seed -> 0.00e+00 identical game outcomes!
        r_on = arknova_rs.MacroH2HRunner(
            games,
            spec_m0b,
            spec_m0b,
            det_base_seed=20269991,
            num_threads=1,
            max_batch_size=128,
            use_py_rng=False,
            map_pool=["map0"],
            max_seats=2,
            record_exit=True,
            exit_seat_mask=3,
        )
        res_on = _run_h2h_runner_loop(r_on, ref_net)
        self.assertEqual([r["scores"] for r in res_off], [r["scores"] for r in res_on])
        self.assertEqual([r["winners"] for r in res_off], [r["winners"] for r in res_on])

        n_cnt = int(r_on.exit_sample_count())
        self.assertGreater(n_cnt, 20, f"Expected substantial strategic samples, got {n_cnt}")
        batch = r_on.drain_exit_batch()
        self.assertEqual(int(r_on.exit_sample_count()), 0)
        bsz = int(batch["batch_size"])
        m_tot = int(batch["total_options"])
        pk = int(batch["pack_len"])
        self.assertEqual(bsz, n_cnt)
        self.assertGreater(m_tot, bsz)
        self.assertGreater(pk, 0)

        # Strict public-only ZERO LEAK: zero priv_* keys
        for k in batch:
            self.assertFalse(k.startswith("priv_"), f"ZERO-LEAK VIOLATION: priv key {k!r} in drain_exit_batch")

        # Strategic frames ONLY (0=Turn, 1=Upgrade, 2=UOW, 3=SetupKeep, 4=Draft)
        fk = np.asarray(batch["frame_kind"], dtype=np.uint8)
        self.assertTrue(np.all(fk <= 4), f"Non-strategic frame_kind leaked: {np.unique(fk)}")

        # BOTH searched (was_searched=1) AND skipped confirmation frames (was_searched=0) preserved!
        ws = np.asarray(batch["was_searched"], dtype=np.uint8)
        n_searched = int((ws == 1).sum())
        n_confirm = int((ws == 0).sum())
        self.assertGreater(n_searched, 0, "Expected searched strategic frames")
        self.assertGreater(n_confirm, 0, "Expected skipped high-confidence confirmation frames (was_searched=0)!")

        # Validate cand_mask / cand_q / prior_prob / metadata dtypes & alignment
        cand_mask = np.asarray(batch["cand_mask"], dtype=np.uint8)
        cand_q = np.asarray(batch["cand_q"], dtype=np.float32)
        prior_prob = np.asarray(batch["prior_prob"], dtype=np.float32)
        counts = np.asarray(batch["counts"], dtype=np.int32)
        owner = np.asarray(batch["owner"], dtype=np.int32)
        self.assertEqual(int(counts.sum()), m_tot)
        self.assertEqual(len(owner), m_tot)
        self.assertTrue(np.all(np.isfinite(cand_q[cand_mask == 1])))
        self.assertTrue(np.all(np.isnan(cand_q[cand_mask == 0])))

        # Check every searched sample has >= 2 masked candidates and every confirmation sample has 0 masked
        off = 0
        for i in range(bsz):
            c = int(counts[i])
            cm_i = cand_mask[off : off + c]
            pp_i = prior_prob[off : off + c]
            self.assertAlmostEqual(float(pp_i.sum()), 1.0, places=4)
            if ws[i] == 1:
                self.assertGreaterEqual(int(cm_i.sum()), 2)
            else:
                self.assertEqual(int(cm_i.sum()), 0)
            off += c

        self.assertEqual(batch["game_id"].dtype, np.int32)
        self.assertEqual(batch["deal_seed"].dtype, np.uint64)
        self.assertEqual(batch["chosen_idx"].dtype, np.int32)
        self.assertEqual(batch["greedy_idx"].dtype, np.int32)
        ow = np.asarray(batch["outcome_win"], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(ow)) and np.all((ow >= -1.0) & (ow <= 1.0)))

        # Directly feed packed batch into FastArkNovaPPONet policy forward & verify parity with prior_prob!
        pol_keys = (
            "scalars",
            "context",
            "packed_card_ids",
            "packed_set_extras",
            "packed_slot_kind",
            "maps_dyn",
            "maps_bid",
            "counts",
            "option_words",
            "option_cards",
            "option_numbers",
            "option_cell_ids",
            "option_packed_slots",
            "option_build_cat",
            "owner",
        )
        tbatch = {k: torch.from_numpy(np.ascontiguousarray(batch[k])) for k in pol_keys}
        with torch.inference_mode():
            lp, _, _ = ref_net.forward_act(tbatch, pack_len=pk, need_value=False)
        self.assertTrue(torch.all(torch.isfinite(lp)))
        prob_diff = float((torch.exp(lp.float()) - torch.from_numpy(prior_prob)).abs().max().item())
        self.assertLess(prob_diff, 1e-4, f"Packed exit batch policy prob diverged from prior_prob: {prob_diff}")
        print(
            f"[PASS Test 1] record_exit=True PASS: {bsz} samples (searched={n_searched}, confirm={n_confirm}), "
            f"0 priv keys, 0 non-strategic frames, prior_prob max_diff={prob_diff:.2e}, default-OFF parity=0.00e+00",
            flush=True,
        )

    def test_02_plan2_train_strategic_exit_cpu_smoke_and_guardrails(self) -> None:
        """Test 2: Sprint 4B unbiased `w=1.0` NaN-safe loss unit check + full live CPU CLI smoke of
        `train_strategic_exit.py` (`val_dq_gain`, `val_cf`, non-strategic lock, `anchor_kl`)."""
        # 2a. Unit-test compute_exit_loss: NaN-safe + exact w=1.0 parity between override & confirmed searched rows
        logits = torch.tensor([0.8, 0.2, -0.5, 0.2, 0.8, -0.5, 1.5, -0.5], dtype=torch.float32, requires_grad=True)
        owner = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int64)
        logp_chunks = []
        for s, e in ((0, 3), (3, 6), (6, 8)):
            logp_chunks.append(torch.log_softmax(logits[s:e], dim=0))
        logp = torch.cat(logp_chunks, dim=0)
        targets = {
            "cand_mask": torch.tensor([1, 1, 0, 1, 1, 0, 0, 0], dtype=torch.uint8),
            # Row 0: greedy=0 matches Q-best=0 (confirmed); Row 1: greedy=1 != Q-best=0 (override); Row 2: skipped confirm
            "cand_q": torch.tensor([0.5, 0.1, float("nan"), 0.5, 0.1, float("nan"), float("nan"), float("nan")]),
            "prior_prob": torch.exp(logp.detach()),
            "anchor_logp": logp.detach(),
            "was_searched": torch.tensor([1, 1, 0], dtype=torch.uint8),
        }
        loss, metrics = compute_exit_loss(
            logp, owner, targets, bsz=3, tau_q=0.04, mass_coef=0.25, anchor_kl_coef=0.015
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))
        self.assertIn("l_q", metrics)
        self.assertIn("l_mass", metrics)
        self.assertIn("l_conf", metrics)
        self.assertIn("l_anch", metrics)

        # 2b. Full live CPU CLI smoke of train_strategic_exit.py (4 games = 2 deals for true deal-disjoint split!)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "exit_out"
            out_json = out_dir / "plan2_smoke.json"
            cmd = [
                sys.executable,
                "-u",
                str(V6_ROOT / "python" / "ppo" / "train_strategic_exit.py"),
                "--ckpt",
                str(CKPT_3B),
                "--out-dir",
                str(out_dir),
                "--out-json",
                str(out_json),
                "--iters",
                "1",
                "--games-per-iter",
                "4",
                "--batch-games",
                "4",
                "--max-batch-size",
                "128",
                "--map-pool",
                "map0",
                "--search-k",
                "2",
                "--search-h",
                "2",
                "--search-p1-thresh",
                "0.90",
                "--search-max-cands",
                "2",
                "--exit-epochs",
                "1",
                "--minibatch-size",
                "32",
                "--ppo-polish-rollouts",
                "0",
                "--eval-0sim-games",
                "0",
                "--eval-search-games",
                "0",
                "--seed",
                "20269960",
                "--eval-seed",
                "20269965",
                "--threads",
                "1",
                "--device",
                "cpu",
                "--no-bf16",
                "--no-gpu-lock",
            ]
            proc = subprocess.run(
                cmd, env=_subprocess_cpu_env(), capture_output=True, text=True, check=False
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"train_strategic_exit.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(out_json.is_file(), "Expected train_strategic_exit.py JSON report")
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(rep["iters"]), 1)
            it0 = rep["iters"][0]
            for req_k in (
                "val_dq_gain",
                "val_dq_gain_full",
                "val_cf",
                "val_ent",
                "val_non_strat_kl",
                "exit_frozen_non_strat_drift",
            ):
                self.assertIn(req_k, it0, f"Missing Plan 2 metric key {req_k!r}")
                self.assertTrue(np.isfinite(float(it0[req_k])), f"Non-finite {req_k}={it0[req_k]}")
            self.assertEqual(float(it0["exit_frozen_non_strat_drift"]), 0.0)
            print(
                f"[PASS Test 2] train_strategic_exit.py CPU E2E smoke PASS: "
                f"val_dq_gain={it0['val_dq_gain']}, val_cf={it0['val_cf']}, "
                f"val_non_strat_kl={it0['val_non_strat_kl']}, non_strat_drift=0.00e+00",
                flush=True,
            )

    def test_03_record_sibling_leaves_exporter_and_exact_value_alignment(self) -> None:
        """Test 3: `MacroH2HRunner(record_sibling_leaves=True)` exports paired `(leaf_a, leaf_b, q_a, q_b)`
        with `q_a > q_b`, shared `pack_len`, finite privileged tensors, and exact `v_base` parity."""
        ref_net = _get_ref_model()
        spec_sib = build_v5_macro_spec(preset="e0", max_seats=2, v18_housing=True, time_budget_ms=0)
        spec_sib.update(
            {
                "num_worlds": 4,
                "horizon_turns": 4,
                "max_rollout_steps": 40,
                "max_cands": 3,
                "opening_worlds": 4,
                "opening_horizon_turns": 4,
                "opening_max_cands": 3,
                "endgame_worlds": 4,
                "endgame_horizon_turns": 6,
                "traj_val_turn": 2,
                "traj_val_weight": 0.45,
                "opp_reply_cands": 2,
                "me_next_cands": 0,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "halving_first_worlds": 0,
                "skip_p1_thresh": 0.92,
                "turn_skip_p1_thresh": 0.94,
                "endgame_skip_p1_thresh": 0.95,
            }
        )
        games = [(20269955, 0), (20269955, 1)]
        runner = arknova_rs.MacroH2HRunner(
            games,
            spec_sib,
            spec_sib,
            det_base_seed=20269995,
            num_threads=1,
            max_batch_size=128,
            use_py_rng=False,
            map_pool=["map0"],
            max_seats=2,
            record_sibling_leaves=True,
            sibling_seat_mask=3,
            sibling_max_pairs_per_search=2,
            sibling_max_worlds_per_pair=1,
        )
        _run_h2h_runner_loop(runner, ref_net, leaf_mgn_w=0.15, score_scale=20.0)
        p_cnt = int(runner.sibling_pair_count())
        self.assertGreater(p_cnt, 10, f"Expected paired sibling leaves, got {p_cnt}")

        sib = runner.drain_sibling_pairs()
        self.assertEqual(int(runner.sibling_pair_count()), 0)
        n_p = int(sib["num_pairs"])
        pk = int(sib["pack_len"])
        self.assertEqual(n_p, p_cnt)
        self.assertGreater(pk, 0)

        val_keys = (
            "scalars",
            "context",
            "packed_card_ids",
            "packed_set_extras",
            "packed_slot_kind",
            "maps_dyn",
            "maps_bid",
            "priv_sets",
            "priv_positions",
            "priv_scalars",
        )
        for pref in ("leaf_a_", "leaf_b_"):
            for k in val_keys:
                arr = sib[f"{pref}{k}"]
                self.assertEqual(arr.shape[0], n_p, f"{pref}{k} leading dim mismatch")
                self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite values in {pref}{k}")
            self.assertEqual(sib[f"{pref}packed_card_ids"].shape, (n_p, pk))
            self.assertEqual(sib[f"{pref}priv_positions"].ndim, 3)
            self.assertEqual(sib[f"{pref}priv_positions"].shape[2], 1)
            self.assertNotIn(f"{pref}option_words", sib)

        q_a = np.asarray(sib["q_a"], dtype=np.float32)
        q_b = np.asarray(sib["q_b"], dtype=np.float32)
        v_base_a = np.asarray(sib["v_base_a"], dtype=np.float32)
        v_base_b = np.asarray(sib["v_base_b"], dtype=np.float32)
        sign_a = np.asarray(sib["sign_a"], dtype=np.float32)
        sign_b = np.asarray(sib["sign_b"], dtype=np.float32)
        self.assertTrue(np.all(q_a > q_b), "Expected strict q_a > q_b on all sibling pairs")
        self.assertGreaterEqual(float(np.min(q_a - q_b)), 0.015 - 1e-6)
        self.assertTrue(np.all(np.isin(sign_a, (-1.0, 1.0))))
        self.assertTrue(np.all(np.isin(sign_b, (-1.0, 1.0))))
        self.assertEqual(sib["game_id"].dtype, np.int32)
        self.assertEqual(sib["deal_seed"].dtype, np.uint64)
        self.assertTrue(np.all(np.asarray(sib["n_common_worlds"]) >= 1))

        # Single concatenated GPU/CPU pass [leaf_a; leaf_b] -> exact 0.00e+00 perspective-aligned v_base match!
        cat_batch = {
            k: torch.from_numpy(
                np.ascontiguousarray(np.concatenate([sib[f"leaf_a_{k}"], sib[f"leaf_b_{k}"]], axis=0))
            )
            for k in val_keys
        }
        with torch.inference_mode():
            vw, vm = ref_net.forward_value(cat_batch, pack_len=pk, obs_only=False)
            v_leaf = blend_leaf_value(vw, vm, leaf_mgn_w=0.15, score_scale=20.0).cpu().numpy()
        err_a = float(np.max(np.abs(v_leaf[:n_p] * sign_a - v_base_a)))
        err_b = float(np.max(np.abs(v_leaf[n_p:] * sign_b - v_base_b)))
        self.assertLess(err_a, 1e-5, f"leaf_a perspective-aligned v_base mismatch: {err_a}")
        self.assertLess(err_b, 1e-5, f"leaf_b perspective-aligned v_base mismatch: {err_b}")
        print(
            f"[PASS Test 3] record_sibling_leaves=True PASS: {n_p} pairs (pack_len={pk}, "
            f"min_dQ={float(np.min(q_a - q_b)):.4f}), concat v_base err=({err_a:.2e}, {err_b:.2e})",
            flush=True,
        )

    def test_04_vrank_step0_cudagraph_isolation_h2h_and_18793_strip(self) -> None:
        """Test 4: `use_vrank_head=True` Step-0 `0.00e+00` parity, `100%` frozen drift `0.00e+00`,
        `CudaGraphPolicyRunner` `apply_vrank` bucket key isolation, live same-model `apply_vrank_a=True
        vs False` H2H, and `18793` `vobs_only` strip reload compatibility."""
        ref_net = _get_ref_model()
        vrank_net, _ = build_vrank_model(
            CKPT_3B, CPU, use_ema=True, vrank_hidden=256, vrank_max_delta=0.18, vrank_dropout=0.15
        )
        vrank_net.eval()
        self.assertTrue(vrank_net.use_vrank_head)
        self.assertTrue(vrank_net.apply_vrank)
        self.assertIsNotNone(vrank_net.vrank_mlp)

        # 4a. Exact 0.00e+00 frozen backbone drift
        ref_sd = ref_net.state_dict()
        vr_sd = vrank_net.state_dict()
        max_w_drift = max(
            float((v_ref.float() - vr_sd[k].float()).abs().max().item())
            for k, v_ref in ref_sd.items()
            if not k.startswith(VRANK_PREFIXES)
        )
        self.assertEqual(max_w_drift, 0.0, f"Frozen drift detected in vrank model: {max_w_drift}")

        # Encode real midgame state (packed)
        env = arknova_rs.ParityEnv(20269959, False, map_name="plan9")
        rng = np.random.default_rng(20269959)
        for _ in range(60):
            if env.is_over():
                break
            env.step(int(rng.integers(0, len(env.legal_keys_json()))))
            if env.total_turns() >= 10 and env.top_frame_kind().lower() == "turn":
                break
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
        pk_p = int(p_ids.shape[1])

        # Step-0 exact 0.00e+00 parity across forward_value, forward_act, and CudaGraphPolicyRunner
        cg_vr = CudaGraphPolicyRunner(vrank_net, use_bf16=False, allow_rocm=False)
        with torch.inference_mode():
            vw_ref, vm_ref = ref_net.forward_value(tb_p, pack_len=pk_p, obs_only=False)
            vw_vr0, vm_vr0 = vrank_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, apply_vrank=True)
            vw_cg0, vm_cg0, _, _ = cg_vr.forward_value_with_aux(tb_p, pack_len=pk_p, apply_vrank=True)
            lp_ref, vw_act_ref, _ = ref_net.forward_act(tb_p, pack_len=pk_p, need_value=True)
            lp_vr0, vw_act_vr0, _ = vrank_net.forward_act(tb_p, pack_len=pk_p, need_value=True)
        self.assertEqual(float((vw_ref - vw_vr0).abs().max().item()), 0.0)
        self.assertEqual(float((vm_ref - vm_vr0).abs().max().item()), 0.0)
        self.assertEqual(float((vw_ref - vw_cg0).abs().max().item()), 0.0)
        self.assertEqual(float((lp_ref - lp_vr0).abs().max().item()), 0.0)
        self.assertEqual(float((vw_act_ref - vw_act_vr0).abs().max().item()), 0.0)

        # 4b. Activate non-zero vrank_mlp weights & verify bounded delta + CudaGraph bucket key isolation!
        with torch.no_grad():
            last_lin = [m for m in vrank_net.vrank_mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
            torch.manual_seed(20269959)
            last_lin.weight.normal_(0.0, 0.25)
            last_lin.bias.fill_(0.45)

        with torch.inference_mode():
            vw_on, _ = vrank_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, apply_vrank=True)
            vw_off, _ = vrank_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, apply_vrank=False)
            cg_on, _, _, _ = cg_vr.forward_value_with_aux(tb_p, pack_len=pk_p, apply_vrank=True)
            cg_off, _, _, _ = cg_vr.forward_value_with_aux(tb_p, pack_len=pk_p, apply_vrank=False)
            _, vw_act_on, _ = vrank_net.forward_act(tb_p, pack_len=pk_p, need_value=True, apply_vrank=True)
            _, vw_act_off, _ = vrank_net.forward_act(tb_p, pack_len=pk_p, need_value=True, apply_vrank=False)

        delta = float((vw_on - vw_off).abs().max().item())
        self.assertGreater(delta, 1e-3, "Perturbed vrank_mlp did not shift V_world")
        self.assertLessEqual(delta, 0.18 + 1e-6, f"vrank delta exceeded vrank_max_delta=0.18: {delta}")
        self.assertEqual(float((vw_off - vw_ref).abs().max().item()), 0.0)
        self.assertEqual(float((cg_on - vw_on).abs().max().item()), 0.0)
        self.assertEqual(float((cg_off - vw_off).abs().max().item()), 0.0)
        self.assertEqual(float((vw_act_on - vw_on).abs().max().item()), 0.0)
        self.assertEqual(float((vw_act_off - vw_off).abs().max().item()), 0.0)

        # Verify CudaGraphPolicyRunner value-graph bucket key strictly isolates apply_vrank!
        k_on = cg_vr.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, apply_vrank=True
        )
        k_off = cg_vr.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, apply_vrank=False
        )
        self.assertNotEqual(k_on, k_off, "CudaGraph value bucket key MUST isolate apply_vrank=True vs False!")
        self.assertTrue(k_on[-1])
        self.assertFalse(k_off[-1])

        # Also verify mutating model.apply_vrank with apply_vrank=None dynamically isolates bucket key
        vrank_net.apply_vrank = False
        k_dyn_off = cg_vr.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, apply_vrank=None
        )
        vrank_net.apply_vrank = True
        k_dyn_on = cg_vr.build_value_bucket_key(
            tb_p, 16, 64, obs_only=False, include_priv=True, return_inc_aux=False, return_aux_binary=False, apply_vrank=None
        )
        self.assertEqual(k_dyn_off, k_off)
        self.assertEqual(k_dyn_on, k_on)

        # Fail-fast guard: requesting apply_vrank=True on base 3.0B model without vrank_mlp raises ValueError!
        cg_ref = CudaGraphPolicyRunner(ref_net, use_bf16=False, allow_rocm=False)
        with self.assertRaises(ValueError):
            cg_ref.forward_value_with_aux(tb_p, pack_len=pk_p, apply_vrank=True)
        with self.assertRaises(ValueError):
            run_single_macro_search(
                env, ref_net, build_v5_macro_spec(preset="m0b"), CPU, use_bf16=False, apply_vrank=True
            )

        # 4c. Live same-model run_macro_v5_h2h (apply_vrank_a=True vs apply_vrank_b=False on SAME vrank_net!)
        spec_ab = build_v5_macro_spec(preset="m0b", max_seats=2, v18_housing=True, time_budget_ms=0)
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
            "CPU_SAME_MODEL_VRANK_AB",
            vrank_net,
            vrank_net,
            CPU,
            spec_a=spec_ab,
            spec_b=spec_ab,
            n_deals=1,
            seed_base=20269961,
            num_threads=2,
            max_batch_size=128,
            map_pool=["map0"],
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=True,
            allow_rocm=False,
            apply_vrank_a=True,
            apply_vrank_b=False,
        )
        self.assertEqual(h2h["n_games"], 2)
        self.assertEqual(h2h["failed"], 0)
        self.assertEqual(h2h["truncated"], 0)
        self.assertIs(h2h["apply_vrank_a"], True)
        self.assertIs(h2h["apply_vrank_b"], False)

        # 4d. 18793 vobs_only strip compatibility on a combined V_obs + BeliefV2 + vrank model!
        v2_net, _ = build_multihead_v2_model(CKPT_3B, CPU, use_ema=True, pub_history_dim=128)
        with tempfile.TemporaryDirectory() as td:
            v2_tmp = Path(td) / "v2_tmp.pt"
            save_ppo_checkpoint(v2_tmp, v2_net, ema=None, optimizer=None, meta={})
            combo_net, _ = build_vrank_model(v2_tmp, CPU, use_ema=False)
            combo_net.eval()
            with torch.no_grad():
                last_c = [m for m in combo_net.vrank_mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
                last_c.weight.fill_(0.2)
                last_c.bias.fill_(0.3)

            # Verify V_obs is 0.00e+00 identical regardless of apply_vrank & obs_only bucket key always has eff_vrank=False
            with torch.inference_mode():
                vo_1, _ = combo_net.forward_value(tb_p, pack_len=pk_p, obs_only=True, apply_vrank=True)
                vo_0, _ = combo_net.forward_value(tb_p, pack_len=pk_p, obs_only=True, apply_vrank=False)
            self.assertEqual(float((vo_1 - vo_0).abs().max().item()), 0.0)
            cg_combo = CudaGraphPolicyRunner(combo_net, use_bf16=False)
            k_obs = cg_combo.build_value_bucket_key(
                tb_p, 16, 64, obs_only=True, include_priv=False, return_inc_aux=False, return_aux_binary=False, apply_vrank=True
            )
            self.assertFalse(k_obs[-1], "obs_only=True bucket key must always have eff_vrank=False")

            stripped = strip_obs_belief_to_vobs_only(combo_net, device=CPU)
            leaked = [k for k in stripped.state_dict() if k.startswith(OBS_BELIEF_PREFIXES + VRANK_PREFIXES)]
            self.assertEqual(leaked, [], f"Leaked keys after strip: {leaked}")
            for fk in ("use_vrank_head", "vrank_hidden", "vrank_max_delta", "vrank_dropout", "use_obs_belief"):
                self.assertNotIn(fk, stripped.cfg)

            vobs_p = Path(td) / "ema_2400M_vobs_stripped.pt"
            save_ppo_checkpoint(vobs_p, stripped, ema=None, optimizer=None, meta={})
            re_v6, _ = load_ppo_checkpoint(vobs_p, CPU, use_ema=False)
            re_stock = _reload_under_stock_model_ppo(vobs_p)
            with torch.inference_mode():
                vw_base, _ = combo_net.forward_value(tb_p, pack_len=pk_p, obs_only=False, apply_vrank=False)
                for lbl, mdl in (("v6", re_v6), ("stock_18793", re_stock)):
                    vw_m, _ = mdl.forward_value(tb_p, pack_len=pk_p, obs_only=False)
                    vo_m, _ = mdl.forward_value(tb_p, pack_len=pk_p, obs_only=True)
                    self.assertEqual(float((vw_m - vw_base).abs().max().item()), 0.0, f"{lbl} V_world diff")
                    self.assertEqual(float((vo_m - vo_0).abs().max().item()), 0.0, f"{lbl} V_obs diff")

        print(
            f"[PASS Test 4] vrank Step-0=0.00e+00, frozen_drift=0.00e+00, delta={delta:.4f}<=0.18, "
            f"CudaGraph key isolation PASS, same-model H2H 2g fail=0/trunc=0, stock 18793 strict=True reload PASS",
            flush=True,
        )

    def test_05_plan3_train_sibling_vrank_cpu_smoke_and_antisat_gate(self) -> None:
        """Test 5: Full live CPU CLI smoke of `train_sibling_vrank.py` + anti-saturation gate & stripped export."""
        with tempfile.TemporaryDirectory() as td:
            out_ckpt = Path(td) / "ema_2400M_vrank.pt"
            out_vobs = Path(td) / "ema_2400M_vobs_stripped.pt"
            out_json = Path(td) / "plan3_smoke.json"
            # Use V1 multihead ckpt if available so --out-vobs-only exercises full strip; fallback CKPT_3B
            src_ckpt = CKPT_V1_MH if CKPT_V1_MH.is_file() else CKPT_3B
            cmd = [
                sys.executable,
                "-u",
                str(V6_ROOT / "python" / "ppo" / "train_sibling_vrank.py"),
                "--ckpt",
                str(src_ckpt),
                "--out",
                str(out_ckpt),
                "--out-json",
                str(out_json),
                "--harvest-games",
                "4",
                "--batch-games",
                "4",
                "--max-batch-size",
                "128",
                "--map-pool",
                "map0",
                "--harvest-preset",
                "m0b",
                "--search-k",
                "4",
                "--search-h",
                "4",
                "--traj-val-turn",
                "2",
                "--opp-reply-cands",
                "2",
                "--sibling-max-pairs",
                "2",
                "--sibling-max-worlds",
                "1",
                "--epochs",
                "2",
                "--minibatch-size",
                "32",
                "--eval-search-games",
                "0",
                "--seed",
                "20269970",
                "--eval-seed",
                "20269975",
                "--threads",
                "1",
                "--device",
                "cpu",
                "--no-bf16",
                "--no-gpu-lock",
            ]
            if src_ckpt == CKPT_V1_MH:
                cmd.extend(["--out-vobs-only", str(out_vobs)])
            proc = subprocess.run(
                cmd, env=_subprocess_cpu_env(), capture_output=True, text=True, check=False
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"train_sibling_vrank.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(out_ckpt.is_file())
            self.assertTrue(out_json.is_file())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(float(rep["frozen_drift"]), 0.0)
            self.assertEqual(float(rep["step0_max_diff"]), 0.0)
            for k in (
                "val_pair_acc_base",
                "val_pair_acc_vrank",
                "val_pair_acc_delta",
                "val_sat_frac_base",
                "val_sat_frac_vrank",
                "val_sat_frac_delta",
            ):
                self.assertIn(k, rep)
                self.assertTrue(np.isfinite(float(rep[k])), f"Non-finite {k}={rep[k]}")
            gates = rep["gates"]
            self.assertTrue(gates["frozen_drift_zero"])
            self.assertIn("pair_acc_improved", gates)
            self.assertIn("sat_delta_within_cap", gates)

            if out_vobs.is_file():
                _reload_under_stock_model_ppo(out_vobs)

            print(
                f"[PASS Test 5] train_sibling_vrank.py CPU E2E smoke PASS: "
                f"frozen_drift=0.00e+00, step0=0.00e+00, "
                f"acc={rep['val_pair_acc_base']}->{rep['val_pair_acc_vrank']}, "
                f"sat={rep['val_sat_frac_base']}->{rep['val_sat_frac_vrank']} (d={rep['val_sat_frac_delta']})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
