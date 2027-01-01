"""Stage 1A-Wave1 Pure-CPU Bidirectional Parity & Anti-Regression Suite (`#288 §2` & `#292`).

Verifies on live compiled `.so` + read-only `2.0-5.5B` -> `FastArkNovaV21FPNet`:
  1. P1 fail-closed `set_merge_same_model(True)` across all 5 heterogeneous spec mismatches
     (`enc_v21`, `enc_v20`, `v18_housing`, `collect_history`, `privileged_value`), plus Python
     `run_macro_v5_h2h` auto-merge / `--no-merge-same-model` / `--max-batch-size 3072`.
  2. P1 A/A CRN mirror `paired_vp == 0.000000` and exact `merge_same_model=False` vs `True`
     bit-identical outcomes and symmetric side attribution on `FastArkNovaV21FPNet`.
  3. P2A live `.so` `next_batch_into_v21` vs `next_batch_v21` across `PolicyOnly`, `ValueOnly`,
     and `PolicyAndValue` (`Gumbel`): exact `0.00e+00` bit-identical match on all 3 slabs +
     `opt_slab` + `priv_slab` + `last_value_score_centers()` + `last_batch_side_counts()`.
  4. P2A `PinnedV21SlabBuffer` contiguous `torch.Tensor` views (`is_pinned` propagation, zero
     redundant `h_*` staging copies in `Arkos22GraphRunner`), idempotent `BufferTooSmall` retry
     on tiny `option_cap=64`, CB-3 untouched `priv_*` sentinels on `PolicyOnly`, and
     `verify_disjoint` rejection on aliased slices.
  5. P2A `pipeline_runners=2` vs `1` exact bit-identical results on `FastArkNovaV21FPNet`, plus
     `Arkos22GraphRunner` GPU-D2D fast-path (`_opt_slab_as_gpu_view`) preservation.
  6. `#289` `build_unified_sample` non-zero `pub_history_v2[130]` in `drain_unified_samples`
     and `0` diff red-line guard on `crates/arknova-encode/src/v17.rs` & `python/ppo/model_ppo.py`.
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
_PY_EXT = (_REPO / "py_ext").resolve()
_ORACLE = os.environ.get(
    "ARKNOVA_ORACLE_ROOT",
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
    "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
    "research/python-marine-draft-20261114",
)
for _p in (_ORACLE, str(_REPO), str(_PY_EXT)):
    if _p and os.path.isdir(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

import arknova_rs
from python.ppo.buffers import (
    PinnedV21SlabBuffer,
    V21_FP16_STATE_HEADER,
    V21_INT_MAP_DYN_BYTES,
    V21_OPT_I16_STRIDE,
    V21_OPT_NUMBERS,
    V21_OPT_U8_STRIDE,
    V21_PRIV_FP16_STRIDE,
    V21_PRIV_SLOTS,
    V21_SET_EXTRA,
)
from python.ppo.model_v21_fp import graft_v21_fp_from_checkpoint
from python.search import run_macro_v5 as rmv5
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner, _opt_slab_as_gpu_view

_READONLY_55B = Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt")
_CPU = torch.device("cpu")


def _tiny_macro_spec(*, enc_v21: bool = True, obs_value: bool = False) -> dict:
    spec = rmv5.build_v5_macro_spec(
        preset="v43_fast",
        max_seats=2,
        v18_housing=True,
        enc_v20=(not enc_v21),
        enc_v21=enc_v21,
        collect_history=True,
        obs_value=obs_value,
    )
    spec.update(
        {
            "num_worlds": 2,
            "opening_worlds": 2,
            "endgame_worlds": 2,
            "horizon_turns": 1,
            "opening_horizon_turns": 1,
            "endgame_horizon_turns": 2,
            "max_rollout_steps": 16,
            "max_cands": 2,
            "opening_max_cands": 2,
            "verify_extra_worlds": 0,
            "verify_stage3_worlds": 0,
            "halving_first_worlds": 0,
            "skip_p1_thresh": 0.9999,
            "turn_skip_p1_thresh": 0.9999,
            "endgame_skip_p1_thresh": 0.9999,
        }
    )
    return spec


def _tiny_gumbel_spec(*, enc_v21: bool = True, privileged: bool = True) -> dict:
    return {
        "kind": "gumbel",
        "strategic_sims": 4,
        "build_sims": 2,
        "sub_sims": 2,
        "num_worlds": 1,
        "c_scale": 0.1,
        "q_rescale_floor": 0.25,
        "privileged_value": privileged,
        "v18_housing": True,
        "max_seats": 2,
        "enc_v20": (not enc_v21),
        "enc_v21": enc_v21,
        "collect_history": True,
    }


def _assert_v21_batch_bit_identical(tc: unittest.TestCase, ref_d: dict, into_d: dict, kind: str) -> None:
    tc.assertEqual(int(into_d["batch_size"]), int(ref_d["batch_size"]))
    tc.assertEqual(int(into_d["pack_len"]), int(ref_d["pack_len"]))
    tc.assertEqual(bool(into_d["privileged"]), bool(ref_d["privileged"]))

    # Compare raw IEEE-754 uint16 bits for float16 slabs (exact 0.00e+00 bit identity including -0.0/subnormals)
    ref_fp16 = np.asarray(ref_d["fp16_slab"]).view(np.uint16)
    into_fp16 = into_d["fp16_slab"].view(torch.uint16).numpy()
    tc.assertTrue(np.array_equal(into_fp16, ref_fp16), f"fp16_slab mismatch on {kind}")

    tc.assertTrue(
        np.array_equal(into_d["int_slab"]["u8_slab"].numpy(), np.asarray(ref_d["int_slab"]["u8_slab"])),
        f"int_u8_slab mismatch on {kind}",
    )
    tc.assertTrue(
        np.array_equal(into_d["int_slab"]["i16_slab"].numpy(), np.asarray(ref_d["int_slab"]["i16_slab"])),
        f"int_i16_slab mismatch on {kind}",
    )

    if ref_d["opt_slab"] is None:
        tc.assertIsNone(into_d["opt_slab"])
    else:
        tc.assertIsNotNone(into_d["opt_slab"])
        tc.assertEqual(int(into_d["total_options"]), int(ref_d["total_options"]))
        tc.assertTrue(
            np.array_equal(
                into_d["opt_slab"]["fp16"].view(torch.uint16).numpy(),
                np.asarray(ref_d["opt_slab"]["fp16"]).view(np.uint16),
            ),
            f"opt_fp16 mismatch on {kind}",
        )
        tc.assertTrue(
            np.array_equal(
                into_d["opt_slab"]["i16_slab"].numpy(),
                np.asarray(ref_d["opt_slab"]["i16_slab"]),
            ),
            f"opt_i16_slab mismatch on {kind}",
        )
        tc.assertTrue(
            np.array_equal(
                into_d["opt_slab"]["u8_slab"].numpy(),
                np.asarray(ref_d["opt_slab"]["u8_slab"]),
            ),
            f"opt_u8_slab mismatch on {kind}",
        )
        tc.assertTrue(
            np.array_equal(into_d["opt_slab"]["counts"].numpy(), np.asarray(ref_d["opt_slab"]["counts"])),
            f"counts mismatch on {kind}",
        )
        tc.assertTrue(
            np.array_equal(into_d["opt_slab"]["owner"].numpy(), np.asarray(ref_d["opt_slab"]["owner"])),
            f"owner mismatch on {kind}",
        )

    if ref_d["priv_slab"] is None:
        tc.assertIsNone(into_d["priv_slab"])
    else:
        tc.assertIsNotNone(into_d["priv_slab"])
        tc.assertTrue(
            np.array_equal(
                into_d["priv_slab"]["priv_sets"].numpy(),
                np.asarray(ref_d["priv_slab"]["priv_sets"]),
            ),
            f"priv_sets mismatch on {kind}",
        )
        tc.assertTrue(
            np.array_equal(
                into_d["priv_slab"]["priv_fp16_slab"].view(torch.uint16).numpy(),
                np.asarray(ref_d["priv_slab"]["priv_fp16_slab"]).view(np.uint16),
            ),
            f"priv_fp16_slab mismatch on {kind}",
        )


class TestWave1SearchParity(unittest.TestCase):
    _fp_model = None

    @classmethod
    def setUpClass(cls) -> None:
        assert not torch.cuda.is_available(), "Wave-1 unit tests MUST run strictly pure CPU!"
        if _READONLY_55B.is_file():
            cls._fp_model, _ = graft_v21_fp_from_checkpoint(_READONLY_55B, device=_CPU, use_ema=True)
            cls._fp_model.eval()
            cls._fp_model.enable_fast_inference(use_bf16=False)

    def test_01_p1_set_merge_same_model_fail_closed_all_5_specs_and_cli_flags(self) -> None:
        base = _tiny_macro_spec(enc_v21=False, obs_value=False)
        base["enc_v20"] = False
        base["collect_history"] = False
        games = [(20369950, 0)]

        # Positive: identical specs succeed
        r_ok = arknova_rs.MacroH2HRunner(
            games, base, base, det_base_seed=20369951, num_threads=1, max_batch_size=64, map_pool=["map0"]
        )
        r_ok.set_merge_same_model(True)
        r_ok.set_merge_same_model(False)

        # Negative: ALL 5 heterogeneous spec mismatches MUST raise ValueError fail-closed
        mismatches = [
            ("enc_v21", {**base, "enc_v21": True, "collect_history": True}, {**base, "enc_v21": False, "collect_history": True}),
            ("enc_v20", {**base, "enc_v20": True}, {**base, "enc_v20": False}),
            ("v18_housing", {**base, "v18_housing": True}, {**base, "v18_housing": False}),
            ("collect_history", {**base, "collect_history": True}, {**base, "collect_history": False}),
            ("privileged_value", {**base, "privileged": True}, {**base, "privileged": False}),
        ]
        for label, sa, sb in mismatches:
            r = arknova_rs.MacroH2HRunner(
                games, sa, sb, det_base_seed=20369952, num_threads=1, max_batch_size=64, map_pool=["map0"]
            )
            with self.assertRaises(ValueError, msg=f"mismatch on {label} must raise ValueError") as ctx:
                r.set_merge_same_model(True)
            self.assertIn(label, str(ctx.exception))

        # Verify CLI parser & _resolve_cli_merge_and_batch_size auto/explicit policy
        src = (_REPO / "python/search/run_macro_v5.py").read_text(encoding="utf-8")
        self.assertIn('"merge-same-model"', src)
        self.assertIn("--max-batch-size", src)
        sp_a = _tiny_macro_spec(enc_v21=True, obs_value=False)
        sp_b_diff = dict(sp_a, num_worlds=4)
        # Same-ckpt A/B -> auto merge ON, CUDA auto 3072, CPU auto 2048
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=sp_b_diff, same_forward_mode=True,
                device_type="cuda", merge_arg=None, max_batch_size_arg=None,
            ),
            (True, 3072),
        )
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=sp_b_diff, same_forward_mode=True,
                device_type="cpu", merge_arg=None, max_batch_size_arg=None,
            ),
            (True, 2048),
        )
        # Exact A/A mirror -> auto merge OFF (preserves exact 0.000 SIMD/TensorCore tile alignment on ties!)
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=dict(sp_a), same_forward_mode=True,
                device_type="cuda", merge_arg=None, max_batch_size_arg=None,
            ),
            (False, 2048),
        )
        # Explicit --merge-same-model / --no-merge-same-model / --max-batch-size ALWAYS honored
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=dict(sp_a), same_forward_mode=True,
                device_type="cuda", merge_arg=True, max_batch_size_arg=None,
            ),
            (True, 3072),
        )
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=sp_b_diff, same_forward_mode=True,
                device_type="cuda", merge_arg=False, max_batch_size_arg=None,
            ),
            (False, 2048),
        )
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=True, spec_a=sp_a, spec_b=sp_b_diff, same_forward_mode=True,
                device_type="cuda", merge_arg=None, max_batch_size_arg=1024,
            ),
            (True, 1024),
        )
        # Different checkpoints -> auto merge OFF, bs 2048
        self.assertEqual(
            rmv5._resolve_cli_merge_and_batch_size(
                same_model=False, spec_a=sp_a, spec_b=sp_b_diff, same_forward_mode=True,
                device_type="cuda", merge_arg=None, max_batch_size_arg=None,
            ),
            (False, 2048),
        )

    def test_02_p2a_next_batch_into_v21_bit_identical_macro_and_gumbel(self) -> None:
        # Part A: MacroH2HRunner emitting BOTH PolicyOnly and ValueOnly
        spec_m = _tiny_macro_spec(enc_v21=True, obs_value=False)
        games = [(20369960, 0), (20369960, 1)]
        r_ref = arknova_rs.MacroH2HRunner(
            games, spec_m, spec_m, det_base_seed=20369961, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        r_into = arknova_rs.MacroH2HRunner(
            games, spec_m, spec_m, det_base_seed=20369961, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        r_ref.set_merge_same_model(True)
        r_into.set_merge_same_model(True)

        v21_buf = PinnedV21SlabBuffer(128, privileged=True, option_cap=16384, pin_memory=False)
        saw_pol = 0
        saw_val = 0
        for _ in range(45):
            ref_nxt = r_ref.next_batch_v21()
            if ref_nxt is None:
                break
            mid_r, kind_r, ref_d = ref_nxt
            meta_i = r_into.next_batch_into_v21(v21_buf.rust_dict)
            self.assertIsNotNone(meta_i)
            mid_i, kind_i, bs_i, tot_i, pk_i, priv_i = meta_i
            self.assertEqual((mid_i, kind_i), (mid_r, kind_r))
            into_d = v21_buf.as_v21_batch(
                n=bs_i,
                m=tot_i,
                pack_len=pk_i,
                include_priv=bool(priv_i),
                include_options=(kind_i not in ("value", "root_belief")),
            )
            # Confirm every tensor returned is a contiguous torch.Tensor view (not numpy!)
            self.assertIsInstance(into_d["fp16_slab"], torch.Tensor)
            self.assertTrue(into_d["fp16_slab"].is_contiguous())
            self.assertIsInstance(into_d["int_slab"]["u8_slab"], torch.Tensor)
            self.assertTrue(into_d["int_slab"]["u8_slab"].is_contiguous())
            _assert_v21_batch_bit_identical(self, ref_d, into_d, f"macro:{kind_i}")
            self.assertEqual(r_into.last_batch_side_counts(), r_ref.last_batch_side_counts())

            if kind_i == "policy":
                saw_pol += 1
                logits = np.zeros(tot_i, dtype=np.float32)
                r_ref.submit_evals(logits, np.zeros(0, dtype=np.float32))
                r_into.submit_evals(logits, np.zeros(0, dtype=np.float32))
            elif kind_i == "value":
                saw_val += 1
                sc_ref = np.asarray(ref_d["score_center"], dtype=np.float32)
                sc_into = np.asarray(r_into.last_value_score_centers(), dtype=np.float32)
                self.assertTrue(np.array_equal(sc_into, sc_ref), "last_value_score_centers mismatch")
                vals = np.zeros(bs_i, dtype=np.float32)
                r_ref.submit_evals(np.zeros(0, dtype=np.float32), vals)
                r_into.submit_evals(np.zeros(0, dtype=np.float32), vals)
            else:
                self.fail(f"Unexpected kind {kind_i}")
        self.assertGreater(saw_pol, 0)
        self.assertGreater(saw_val, 0)

        # Part B: Gumbel spec emitting PolicyAndValue (privileged + options together!)
        spec_g = _tiny_gumbel_spec(enc_v21=True, privileged=True)
        rg_ref = arknova_rs.MacroH2HRunner(
            games, spec_g, spec_g, det_base_seed=20369962, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        rg_into = arknova_rs.MacroH2HRunner(
            games, spec_g, spec_g, det_base_seed=20369962, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        rg_ref.set_merge_same_model(True)
        rg_into.set_merge_same_model(True)
        saw_pv = 0
        for _ in range(15):
            ref_nxt = rg_ref.next_batch_v21()
            if ref_nxt is None:
                break
            mid_r, kind_r, ref_d = ref_nxt
            meta_i = rg_into.next_batch_into_v21(v21_buf.rust_dict)
            mid_i, kind_i, bs_i, tot_i, pk_i, priv_i = meta_i
            self.assertEqual((mid_i, kind_i), (mid_r, kind_r))
            into_d = v21_buf.as_v21_batch(
                n=bs_i,
                m=tot_i,
                pack_len=pk_i,
                include_priv=bool(priv_i),
                include_options=(kind_i not in ("value", "root_belief")),
            )
            _assert_v21_batch_bit_identical(self, ref_d, into_d, f"gumbel:{kind_i}")
            if kind_i == "policy_value":
                saw_pv += 1
                logits = np.zeros(tot_i, dtype=np.float32)
                vals = np.zeros(bs_i, dtype=np.float32)
                rg_ref.submit_evals(logits, vals)
                rg_into.submit_evals(logits, vals)
            elif kind_i == "policy":
                logits = np.zeros(tot_i, dtype=np.float32)
                rg_ref.submit_evals(logits, np.zeros(0, dtype=np.float32))
                rg_into.submit_evals(logits, np.zeros(0, dtype=np.float32))
            else:
                vals = np.zeros(bs_i, dtype=np.float32)
                rg_ref.submit_evals(np.zeros(0, dtype=np.float32), vals)
                rg_into.submit_evals(np.zeros(0, dtype=np.float32), vals)
        self.assertGreater(saw_pv, 0, "Gumbel runner must exercise PolicyAndValue slab parity")

    def test_03_p2a_idempotent_buffer_too_small_zero_leak_priv_and_disjoint_guard(self) -> None:
        spec_m = _tiny_macro_spec(enc_v21=True, obs_value=False)
        games = [(20369970, 0), (20369970, 1)]
        r_ref = arknova_rs.MacroH2HRunner(
            games, spec_m, spec_m, det_base_seed=20369971, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        r_into = arknova_rs.MacroH2HRunner(
            games, spec_m, spec_m, det_base_seed=20369971, num_threads=2, max_batch_size=128, map_pool=["map0"]
        )
        r_ref.set_merge_same_model(True)
        r_into.set_merge_same_model(True)

        # Tiny option_cap=64 triggers BufferError on opening/SetupKeep batch (>64 total options)
        tiny_buf = PinnedV21SlabBuffer(128, privileged=True, option_cap=64, pin_memory=False)
        tiny_buf.priv_sets.fill_(-777)
        tiny_buf.priv_fp16_slab.view(torch.uint16).fill_(0xCAFE)

        peek_before = r_into.peek_next_batch()
        self.assertIsNotNone(peek_before)
        # Find a batch that overflows option_cap=64
        triggered = False
        for _ in range(25):
            peek_cur = r_into.peek_next_batch()
            if peek_cur is None:
                break
            if peek_cur[1] == "policy":
                try:
                    meta_try = r_into.next_batch_into_v21(tiny_buf.rust_dict)
                except BufferError as exc:
                    triggered = True
                    self.assertIn("M=", str(exc))
                    # Idempotence: peek_next_batch() MUST be unchanged and priv sentinels untouched!
                    self.assertEqual(r_into.peek_next_batch(), peek_cur)
                    self.assertTrue(bool((tiny_buf.priv_sets == -777).all()))
                    self.assertTrue(bool((tiny_buf.priv_fp16_slab.view(torch.uint16) == 0xCAFE).all()))
                    # Grow and retry -> MUST match ref_runner bit-identically!
                    tiny_buf.ensure_option_cap(16384)
                    meta_retry = r_into.next_batch_into_v21(tiny_buf.rust_dict)
                    ref_mid, ref_kind, ref_d = r_ref.next_batch_v21()
                    mid_i, kind_i, bs_i, tot_i, pk_i, priv_i = meta_retry
                    self.assertEqual((mid_i, kind_i), (ref_mid, ref_kind))
                    self.assertFalse(priv_i)
                    # CB-3 zero-leak: PolicyOnly MUST NOT touch priv_sets / priv_fp16_slab sentinels!
                    self.assertTrue(bool((tiny_buf.priv_sets == -777).all()))
                    self.assertTrue(bool((tiny_buf.priv_fp16_slab.view(torch.uint16) == 0xCAFE).all()))
                    into_d = tiny_buf.as_v21_batch(
                        n=bs_i, m=tot_i, pack_len=pk_i, include_priv=False, include_options=True
                    )
                    self.assertIsNone(into_d["priv_slab"])
                    _assert_v21_batch_bit_identical(self, ref_d, into_d, "retry_after_overflow")
                    break
                else:
                    # Did not overflow on this batch; advance both runners in lockstep
                    _, _, ref_d = r_ref.next_batch_v21()
                    logits = np.zeros(meta_try[3], dtype=np.float32)
                    r_ref.submit_evals(logits, np.zeros(0, dtype=np.float32))
                    r_into.submit_evals(logits, np.zeros(0, dtype=np.float32))
            else:
                meta_v = r_into.next_batch_into_v21(tiny_buf.rust_dict)
                _, _, _ = r_ref.next_batch_v21()
                vals = np.zeros(meta_v[2], dtype=np.float32)
                r_ref.submit_evals(np.zeros(0, dtype=np.float32), vals)
                r_into.submit_evals(np.zeros(0, dtype=np.float32), vals)
        self.assertTrue(triggered, "Expected BufferTooSmall overflow with tiny option_cap=64")

        # Negative: aliased writable arrays MUST be rejected by BOTH layers:
        # Layer 1: same NumPy base -> rust-numpy borrow guard (TypeError)
        # Layer 2: distinct base overlapping same physical bytes -> verify_disjoint before py.detach (ValueError)
        import ctypes

        r_alias = arknova_rs.MacroH2HRunner(
            games, spec_m, spec_m, det_base_seed=20369972, num_threads=1, max_batch_size=64, map_pool=["map0"]
        )
        bad_same = dict(tiny_buf.rust_dict)
        bad_same["opt_fp16"] = bad_same["fp16_slab"][:]
        with self.assertRaises((TypeError, ValueError), msg="same-base view must be rejected"):
            r_alias.next_batch_into_v21(bad_same)
        bad_raw = dict(tiny_buf.rust_dict)
        raw_alias = np.ctypeslib.as_array((ctypes.c_uint16 * 64).from_address(int(bad_raw["fp16_slab"].ctypes.data)))
        bad_raw["opt_fp16"] = raw_alias
        with self.assertRaises(ValueError, msg="distinct-base overlapping bytes must fail verify_disjoint"):
            r_alias.next_batch_into_v21(bad_raw)

    def test_04_p2a_pinned_view_zero_extra_host_alloc_and_gpu_d2d_fastpath(self) -> None:
        # Verify Arkos22GraphRunner._copy_slab_field does ZERO lazy h_* allocation when src.is_pinned()==True
        v21_buf = PinnedV21SlabBuffer(16, privileged=True, option_cap=1024, pin_memory=False)
        batch = v21_buf.as_v21_batch(n=4, m=16, pack_len=16, include_priv=True, include_options=True)
        fp16_stride = V21_FP16_STATE_HEADER + 16 * V21_SET_EXTRA
        u8_stride = V21_INT_MAP_DYN_BYTES + 16
        self.assertEqual(tuple(batch["fp16_slab"].shape), (4, fp16_stride))
        self.assertEqual(tuple(batch["int_slab"]["u8_slab"].shape), (4, u8_stride))
        self.assertEqual(tuple(batch["int_slab"]["i16_slab"].shape), (4, 20))
        self.assertEqual(tuple(batch["opt_slab"]["fp16"].shape), (16, V21_OPT_NUMBERS))
        self.assertEqual(tuple(batch["opt_slab"]["i16_slab"].shape), (16, V21_OPT_I16_STRIDE))
        self.assertEqual(tuple(batch["opt_slab"]["u8_slab"].shape), (16, V21_OPT_U8_STRIDE))
        self.assertEqual(tuple(batch["priv_slab"]["priv_sets"].shape), (4, V21_PRIV_SLOTS))
        self.assertEqual(tuple(batch["priv_slab"]["priv_fp16_slab"].shape), (4, V21_PRIV_FP16_STRIDE))

        # Mock CUDA destination + pinned source to verify _copy_slab_field NEVER calls _get_or_alloc_host_stage
        runner = Arkos22GraphRunner(mock.MagicMock(), allow_rocm=False)
        dst = torch.zeros((4, fp16_stride), dtype=torch.float16)
        sbuf = {"fp16_slab": dst}
        fake_dst = mock.MagicMock()
        fake_dst.device = torch.device("cuda", 0)
        fake_src = mock.MagicMock(spec=torch.Tensor)
        fake_src.device = torch.device("cpu")
        fake_src.dtype = torch.float16
        fake_src.is_pinned.return_value = True
        with mock.patch.object(runner, "_get_or_alloc_host_stage", side_effect=AssertionError("must NOT alloc h_* for pinned tensor")):
            runner._copy_slab_field(sbuf, "fp16_slab", fake_dst, fake_src, 4, fp16_stride)
        fake_dst.copy_.assert_called_once_with(fake_src, non_blocking=True)

        # Verify V21GpuRolloutBuffer GPU-D2D zero-copy option view path remains untouched
        opt_view = _opt_slab_as_gpu_view(batch["opt_slab"], _CPU, 4, 16)
        self.assertIsNotNone(opt_view)
        self.assertEqual(opt_view["option_numbers"].untyped_storage().data_ptr(), batch["opt_slab"]["fp16"].untyped_storage().data_ptr())

    def test_05_p1_p2a_h2h_v21fp_mirror_merge_and_pipeline_parity(self) -> None:
        if self._fp_model is None:
            self.skipTest(f"Read-only 2.0-5.5B checkpoint missing at {_READONLY_55B}")
        spec = _tiny_macro_spec(enc_v21=True, obs_value=False)

        # 1. merge_same_model=False vs merge_same_model=None (auto ON) vs pipeline_runners=2
        r_sep = rmv5.run_macro_v5_h2h(
            "wave1_v21fp_sep",
            self._fp_model,
            self._fp_model,
            _CPU,
            spec_a=spec,
            spec_b=spec,
            n_deals=2,
            seed_base=20369980,
            map_pool=["map0", "plan11"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=1,
            merge_same_model=False,
        )
        r_auto = rmv5.run_macro_v5_h2h(
            "wave1_v21fp_merged",
            self._fp_model,
            self._fp_model,
            _CPU,
            spec_a=spec,
            spec_b=spec,
            n_deals=2,
            seed_base=20369980,
            map_pool=["map0", "plan11"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=1,
            merge_same_model=True,
        )
        r_pipe2 = rmv5.run_macro_v5_h2h(
            "wave1_v21fp_pipe2",
            self._fp_model,
            self._fp_model,
            _CPU,
            spec_a=spec,
            spec_b=spec,
            n_deals=2,
            seed_base=20369980,
            map_pool=["map0", "plan11"],
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            cuda_graph=False,
            pipeline_runners=2,
            merge_same_model=True,
        )
        self.assertFalse(r_sep["perf"]["merge_same_model"])
        self.assertTrue(r_auto["perf"]["merge_same_model"])
        self.assertTrue(r_pipe2["perf"]["merge_same_model"])
        for label, r in (("sep", r_sep), ("auto", r_auto), ("pipe2", r_pipe2)):
            self.assertEqual(r["failed"], 0, label)
            self.assertEqual(r["truncated"], 0, label)
            self.assertAlmostEqual(r["paired_vp"], 0.0, places=9, msg=label)
            self.assertEqual(r["perf"]["a_pol_states"], r["perf"]["b_pol_states"], label)
            self.assertEqual(r["perf"]["a_val_states"], r["perf"]["b_val_states"], label)
        # Exact bit-identical outcomes across merge=False, merge=True, and pipeline_runners=2
        self.assertEqual(r_sep["per_game"], r_auto["per_game"])
        self.assertEqual(r_sep["per_game"], r_pipe2["per_game"])
        self.assertEqual(r_sep["perf"]["a_pol_states"], r_auto["perf"]["a_pol_states"])
        self.assertEqual(r_sep["perf"]["a_pol_states"], r_pipe2["perf"]["a_pol_states"])

    def test_06_unified_sample_pub_history_v2_nonzero_and_redline_zero_diff(self) -> None:
        # 1. Verify #289 fix: live PyO3 MacroPcrRunner unified drain emits non-zero pub_history_v2[130]
        spec = _tiny_macro_spec(enc_v21=True, obs_value=False)
        spec_v20 = _tiny_macro_spec(enc_v21=False, obs_value=False)
        # Also verify PyMacroPcrRunner.set_merge_same_model is fail-closed
        r_bad_pcr = arknova_rs.MacroPcrRunner(
            [(20369990, 0)],
            spec,
            spec_v20,
            det_base_seed=20369991,
            num_threads=1,
            max_batch_size=64,
            map_pool=["map0"],
        )
        with self.assertRaises(ValueError):
            r_bad_pcr.set_merge_same_model(True)

        runner = arknova_rs.MacroPcrRunner(
            [(20369990, 0)],
            spec,
            spec,
            det_base_seed=20369991,
            num_threads=2,
            max_batch_size=128,
            map_pool=["map0"],
            record_unified=True,
            unified_seat_mask=0b11,
            unified_max_samples=400,
        )
        runner.set_merge_same_model(True)
        while not runner.is_done():
            nxt = runner.next_batch()
            if nxt is None:
                break
            _mid, kind, batch = nxt
            bs = int(batch["batch_size"])
            tot_opts = int(batch["total_options"])
            if kind == "policy":
                runner.submit_evals(np.zeros(tot_opts, dtype=np.float32), np.zeros(0, dtype=np.float32))
            else:
                runner.submit_evals(np.zeros(0, dtype=np.float32), np.zeros(bs, dtype=np.float32))
        self.assertGreater(runner.unified_sample_count(), 0)
        drained = runner.drain_unified_batch()
        self.assertIn("fp16_slab", drained)
        fp16 = np.asarray(drained["fp16_slab"], dtype=np.float32)
        ph2 = fp16[:, 800:930]
        nz_rows = int((np.abs(ph2).sum(axis=1) > 0.0).sum())
        self.assertGreater(nz_rows, 0, "pub_history_v2[130] in unified v21 drain must be non-zero!")

        # 2. Hard Red-Line: ZERO diff vs main on model_ppo.py; v17.rs ONLY permits the
        #    user-authorized 2026-12-29 07:26 CST ReptileHouse 7 -> 5 lines (enc_v20=true only)!
        res_mppo = subprocess.run(
            ["git", "diff", "main", "--", "python/ppo/model_ppo.py"],
            cwd=str(_REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_mppo.stdout.strip(), "", f"Red-line model_ppo.py modified!\n{res_mppo.stdout}")
        res_v17 = subprocess.run(
            ["git", "diff", "-U0", "main", "--", "crates/arknova-encode/src/v17.rs"],
            cwd=str(_REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        v17_changed = [
            ln for ln in res_v17.stdout.splitlines()
            if (ln.startswith("+") or ln.startswith("-"))
            and not ln.startswith("+++")
            and not ln.startswith("---")
        ]
        self.assertLessEqual(len(v17_changed), 8, f"Unexpected v17.rs hunks:\n{res_v17.stdout}")
        for ln in v17_changed:
            self.assertTrue(
                ("ReptileHouse" in ln) or ("Reptile House" in ln),
                f"Unauthorized non-ReptileHouse v17.rs edit: {ln!r}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
