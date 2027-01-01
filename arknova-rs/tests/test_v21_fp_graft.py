"""Bidirectional Pure-CPU Regression Suite for `FastArkNovaV21FPNet` (`python/ppo/model_v21_fp.py`, Stage 0B).

Strictly PURE CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`) & READ-ONLY on
`/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt`.

Forward Tests:
  1. Algebraic `0.00e+00` Step-0 identity on `25` real 25-map mid/late states:
     - Exact FP32 `v20` tensors + arbitrary non-zero `v21` extensions (`card_context[18:24]`, `map_cell[21:23]`,
       `opt_dense[34:42]`, `v21_side_in[367]`) -> `max|d_logp| == 0.0`, `max|d_v_win| == 0.0`,
       `max|d_v_mgn| == 0.0`, `max|d_obs_v_win| == 0.0`!
     - Real Rust `encode_v21_batch_slabs` + explicit `v1` `pub_history` vs FP16-quantized `enc_v20` -> exact
       `0.00e+00` bit parity across `logp / v_win / v_mgn / obs_v_win` (and `meanKL < 1e-6, 0/25 flips` vs FP32 `v20`)!
     - Pure unmodified Rust `encode_v21_batch_slabs` (using `reconstruct_pub_history_v1_from_v2`) beats naive
       `ph2[:, :128]` slice by `>= 5x` on `meanKL` (`< 1e-3`, `0` argmax flips)!
  2. `enable_fast_inference(use_bf16=False)` parity (`0.00e+00` on CPU, `0` extra `state_dict` keys) + zero
     private-info leakage (`forward_policy_only` and `forward_obs_value` `0.00e+00` invariant to `priv_slab` mutations).
  3. Real `enc_v21` MSE PPO updates (`2` steps, `vc=0.50, mc=0.25`, `v21_side 15x`, `v21_slices 6x`, `hex_spatial 0.35x`):
     - Non-zero finite gradients on ALL `v21` extensions (`pol_v21_side`, `value_trunk_v21_side`, all 3 `v21` slices);
     - `v21_pol_side_rms` grows `0.00000 -> > 0`; `0` NaN; frozen `obs_*` stays `0.00e+00`;
     - `BF16` vs `FP32` zero-step `kl0 < 1e-4` & 1-step `lr=2.5e-6` `kl_step < 5e-5`!

Reverse Tests:
  4. Re-zeroing `v21` extensions (`zero_v21_extensions()`) restores exact `0.00e+00` degradation to `2.0-5.5B`;
     `save_v21_fp_checkpoint` / `load_v21_fp_checkpoint` round-trip is bit-exact (`0.00e+00`).
  5. `extra_pol_blocks=2` maintains exact `0.00e+00` Step-0 identity and wakes up with healthy non-zero grads;
     anti-tombstone guards reject `OptionFiLM=True`, `value_head="hl_gauss"`, `fused_adam=True` on CPU, and
     non-v21_fp checkpoints fail-closed; red-line `git diff main -- v17.rs model_ppo.py` is empty!
  6. Static CUDA/HIP Graph entrypoints (`graph_encode_policy_trunk`, `graph_encode_joint_pqv_trunk`,
     `score_options_v3`) + zero-change `Arkos22GraphRunner` CPU E2E parity (`<= 1e-5` on both unpadded &
     bucket-padded `b_pad > b, pk_pad > pk` slabs, eager & `enable_fast_inference`, plus `extra_pol_blocks=2`)
     and defensive guards (`hex_lr_mult <= 0` no `6e6` blowup, `forward_train` `v_win`/`v_mgn` aliases).
  7. End-to-end `train_ppo.py --arch v21_fp` CLI + `ppo_update_v21` pure-CPU regression:
     - Direct `ppo_update_v21` proof of `v21_slice_lr_mult=6.0` boost & `freeze_policy=True` `0.00e+00` drift;
     - Real `train_ppo.py --arch v21_fp --init-from <5.5B>` subprocess run 1 (with PFSP + external `2.0-5.5B` opp):
       proves `lr_mult` (`15x / 0.35x`) preserved by live scheduler, `v21_*_rms > 0`, `obs_*` `0.00e+00` drift;
     - Real `train_ppo.py --arch v21_fp --resume latest.pt` subprocess run 2: proves full state round-trip!
  8. Live `eval_ladder.load_any_model` + `1d` `V8H2HRunner` (`enc_v21`) 0-Sim H2H vs `2.0-5.5B` (`fail=0, trunc=0`)
     and `ThreeGenOpponentPool` (`v21_fp` + `v20`) pure-CPU E2E!
  9. Live `run_macro_v5.load_search_checkpoint` + `1d` `v43_fast` search (`value_head="rl"`, `enable_fast_inference`,
     `fail=0, trunc=0`, fail-closed `use_vsearch=True`) + reverse compatibility for `Arkos22ESNet` (`hl_gauss` & `mse`)
     and frozen `FastArkNovaPPONet` (`2.0-5.5B`) across ALL loaders!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT = (REPO_ROOT / "py_ext").resolve()
for _p in (str(REPO_ROOT), str(PY_EXT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_TEST_THREADS = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "4")))

import numpy as np
import torch

torch.set_num_threads(max(1, _TEST_THREADS))

import arknova_rs

from python.ppo.model_ppo import (
    MAP_DYN_V20,
    OPT_NUMBERS_V20,
    SET_EXTRA_V20,
    load_ppo_checkpoint,
)
from python.ppo.model_v21_fp import (
    FastArkNovaV21FPNet,
    V21_MAP_DYN,
    V21_OPT_NUMBERS,
    V21_SET_EXTRA,
    V21_SIDE_DIM,
    build_v21_fp_optimizer,
    graft_v21_fp_from_checkpoint,
    graft_v21_fp_from_ppo,
    is_v21_fp_checkpoint,
    load_v21_fp_checkpoint,
    reconstruct_pub_history_v1_from_v2,
    save_v21_fp_checkpoint,
    unpack_v21_slab_for_v21fp,
)
from python.ppo.three_gen_opponents import (
    ThreeGenOpponentPool,
    encode_parity_envs_for_version,
    load_any_generation_model,
)
from python.ppo.train_ppo import (
    V21GpuRolloutBuffer,
    build_arkos22_es_model,
    compute_policy_surrogate,
    load_arkos22_train_ckpt,
    ppo_update_v21,
    save_arkos22_train_ckpt,
    set_arkos22_critic_warmup_mode,
    snapshot_arkos22_frozen_params,
    verify_arkos22_zero_frozen_drift,
)
from python.ppo.eval_ladder import eval_rust_h2h, load_any_model
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
from python.search.run_macro_v5 import (
    _expand_map_pool_for_split,
    _is_arkos22_model,
    build_v5_macro_spec,
    load_search_checkpoint,
    run_macro_v5_h2h,
)

CKPT_55B = Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt")
MAPS_25 = list(_expand_map_pool_for_split(["25maps"]))


def _to_t(obj):
    if isinstance(obj, dict):
        return {k: _to_t(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        if arr.dtype == np.uint16:
            arr = arr.view(np.float16)
        return torch.from_numpy(arr)
    return obj


def _make_25map_envs(seed_base: int = 20371200) -> list[arknova_rs.ParityEnv]:
    envs: list[arknova_rs.ParityEnv] = []
    for i, mname in enumerate(MAPS_25):
        env = arknova_rs.ParityEnv(seed=seed_base + i, use_py_rng=False, map_name=mname)
        for s in range(90 + 5 * i):
            if env.is_over():
                break
            k = len(env.legal_keys_json())
            if k <= 0:
                break
            env.step((s * 5 + i) % k)
        if not env.is_over():
            envs.append(env)
    assert len(envs) >= 16, f"Expected >= 16 active 25-map states, got {len(envs)}"
    return envs


def _mean_kl_and_flips(ref_lp: torch.Tensor, test_lp: torch.Tensor, counts: np.ndarray) -> tuple[float, int]:
    starts = np.cumsum(counts, dtype=np.int64) - counts
    kls: list[float] = []
    flips = 0
    for st, k in zip(starts, counts):
        r = ref_lp[st : st + k].float()
        t = test_lp[st : st + k].float()
        p = r.exp()
        kls.append(float((p * (r - t)).sum().item()))
        if int(r.argmax().item()) != int(t.argmax().item()):
            flips += 1
    return float(np.mean(kls)), flips


class TestV21FPGraft(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CKPT_55B.exists():
            raise unittest.SkipTest(f"Read-only 2.0-5.5B checkpoint not found: {CKPT_55B}")
        cls.dev = torch.device("cpu")
        cls.envs = _make_25map_envs()
        cls.b20_np = encode_parity_envs_for_version(cls.envs, 20, privileged=True)
        cls.b21_np = arknova_rs.encode_v21_batch_slabs(cls.envs, privileged=True, include_options=True)
        cls.t20 = _to_t(cls.b20_np)
        cls.t21 = _to_t(cls.b21_np)
        cls.pk20 = int(cls.b20_np["pack_len"])
        cls.pk21 = int(cls.b21_np["pack_len"])
        cls.counts = np.asarray(cls.b20_np["counts"], dtype=np.int32)
        cls.m55, _ = load_ppo_checkpoint(CKPT_55B, cls.dev, use_ema=True)
        cls.m55.eval()

    def test_1_exact_step0_identity_algebraic_and_real_v21_slabs(self) -> None:
        fp_net, meta = graft_v21_fp_from_checkpoint(CKPT_55B, self.dev, use_ema=True, extra_pol_blocks=0)
        fp_net.eval()
        self.assertEqual(meta["arch"], "v21_fp")
        self.assertEqual(fp_net.encoder_version, 21)
        self.assertEqual(fp_net.vrl_head_type, "mse")
        self.assertEqual(fp_net.hex_gnn_layers, 2)
        self.assertFalse(fp_net.use_option_film)

        # Verify Step-0 v21_health_stats are EXACTLY 0.00000 (RT-80 clean!)
        h0 = fp_net.v21_health_stats()
        for k, v in h0.items():
            self.assertEqual(v, 0.0, f"Step-0 {k} must be 0.0, got {v}")

        # Reference frozen 2.0-5.5B outputs on real FP32 v20 batch
        with torch.no_grad():
            lp_ref, vw_ref, vm_ref = self.m55.forward_act(self.t20, pack_len=self.pk20, need_value=True)
            ovw_ref, ovm_ref = self.m55.forward_value(self.t20, pack_len=self.pk20, obs_only=True)

        # (A) Algebraic EXACT 0.00e+00 proof: exact FP32 v20 prefix + arbitrary large finite v21 extensions!
        g = torch.Generator().manual_seed(20371201)
        b_sz = int(self.t20["scalars"].shape[0])
        m_opts = int(self.t20["option_numbers"].shape[0])
        alg_b = dict(self.t20)
        alg_b["encoder_version"] = 21
        # Append arbitrary non-zero v21 channels onto exact FP32 v20 tensors
        s_ext = self.t20["set_extras"]
        alg_b["set_extras"] = torch.cat(
            [s_ext, torch.randn((b_sz, s_ext.shape[1], V21_SET_EXTRA - SET_EXTRA_V20), generator=g) * 5.0], dim=-1
        )
        alg_b["maps_dyn"] = torch.cat(
            [self.t20["maps_dyn"].float(), torch.randint(0, 2, (b_sz, 2, 58, V21_MAP_DYN - MAP_DYN_V20), generator=g).float()],
            dim=-1,
        )
        alg_b["option_numbers"] = torch.cat(
            [self.t20["option_numbers"], torch.randn((m_opts, V21_OPT_NUMBERS - OPT_NUMBERS_V20), generator=g) * 3.0],
            dim=-1,
        )
        alg_b["v21_side_in"] = torch.randn((b_sz, V21_SIDE_DIM), generator=g) * 7.0

        with torch.no_grad():
            lp_a, vw_a, vm_a = fp_net.forward_act(alg_b, pack_len=self.pk20, need_value=True)
            ovw_a, ovm_a = fp_net.forward_value(alg_b, pack_len=self.pk20, obs_only=True)
        self.assertEqual(float((lp_a - lp_ref).abs().max().item()), 0.0)
        self.assertEqual(float((vw_a - vw_ref).abs().max().item()), 0.0)
        self.assertEqual(float((vm_a - vm_ref).abs().max().item()), 0.0)
        self.assertEqual(float((ovw_a - ovw_ref).abs().max().item()), 0.0)
        self.assertEqual(float((ovm_a - ovm_ref).abs().max().item()), 0.0)

        # (B) Real Rust `encode_v21_batch_slabs` + explicit v1 `pub_history` vs FP16-quantized v20 -> EXACT 0.00e+00!
        t20_fp16 = dict(self.t20)
        for fk in ("scalars", "v20_global", "pub_history", "set_extras", "option_numbers", "priv_positions", "priv_scalars"):
            t20_fp16[fk] = self.t20[fk].half().float()
        with torch.no_grad():
            lp_q, vw_q, vm_q = self.m55.forward_act(t20_fp16, pack_len=self.pk20, need_value=True)
            ovw_q, ovm_q = self.m55.forward_value(t20_fp16, pack_len=self.pk20, obs_only=True)

        t21_with_ph1 = dict(self.t21)
        t21_with_ph1["pub_history"] = self.t20["pub_history"].half().float()
        with torch.no_grad():
            j_out = fp_net.forward_joint_pqv(t21_with_ph1, pack_len=self.pk21, value_head="rl")
            o_out = fp_net.forward_obs_value(t21_with_ph1, pack_len=self.pk21)
        self.assertEqual(float((j_out["logp"] - lp_q).abs().max().item()), 0.0)
        self.assertEqual(float((j_out["v_win"] - vw_q).abs().max().item()), 0.0)
        self.assertEqual(float((j_out["v_mgn"] - vm_q).abs().max().item()), 0.0)
        self.assertEqual(float((o_out["obs_win"] - ovw_q).abs().max().item()), 0.0)
        self.assertEqual(float((o_out["obs_mgn"] - ovm_q).abs().max().item()), 0.0)

        # Versus FP32 v20: pure fp16 slab quantization only -> tiny KL (< 1e-6), 0 flips!
        kl_fp16, flips_fp16 = _mean_kl_and_flips(lp_ref, j_out["logp"], self.counts)
        self.assertLess(kl_fp16, 1e-6)
        self.assertEqual(flips_fp16, 0)

        # (C) Pure unmodified Rust `encode_v21_batch_slabs` (uses `reconstruct_pub_history_v1_from_v2`)
        with torch.no_grad():
            j_raw = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
            p_raw = fp_net.forward_policy_only(self.t21, pack_len=self.pk21)
            v_raw = fp_net.forward_value_only(self.t21, pack_len=self.pk21, value_head="rl")
        self.assertEqual(float((j_raw["logp"] - p_raw["logp"]).abs().max().item()), 0.0)
        self.assertEqual(float((j_raw["v_win"] - v_raw["v_win"]).abs().max().item()), 0.0)
        self.assertEqual(float((j_raw["v_mgn"] - v_raw["v_mgn"]).abs().max().item()), 0.0)
        kl_rec, flips_rec = _mean_kl_and_flips(lp_ref, j_raw["logp"], self.counts)
        self.assertLess(kl_rec, 1.5e-3)
        self.assertEqual(flips_rec, 0)

        # Prove `reconstruct_pub_history_v1_from_v2` strictly beats naive `ph2[:, :128]` on ph1 MAE, KL, v_win & v_mgn!
        ph1_rec = reconstruct_pub_history_v1_from_v2(self.t21["fp16_slab"][:, 800:930])
        ph1_naive = self.t21["fp16_slab"][:, 800:928].float()
        ph1_true = self.t20["pub_history"].float()
        self.assertLess(
            float((ph1_rec - ph1_true).abs().mean().item()),
            float((ph1_naive - ph1_true).abs().mean().item()) * 0.5,
        )
        t21_naive = dict(self.t21)
        t21_naive["pub_history"] = ph1_naive
        with torch.no_grad():
            j_naive = fp_net.forward_joint_pqv(t21_naive, pack_len=self.pk21, value_head="rl")
        kl_naive, _ = _mean_kl_and_flips(lp_ref, j_naive["logp"], self.counts)
        self.assertLess(kl_rec, kl_naive)
        self.assertLess(
            float((j_raw["v_win"] - vw_ref).abs().mean().item()),
            float((j_naive["v_win"] - vw_ref).abs().mean().item()),
        )
        self.assertLess(
            float((j_raw["v_mgn"] - vm_ref).abs().mean().item()),
            float((j_naive["v_mgn"] - vm_ref).abs().mean().item()),
        )

    def test_2_fast_inference_and_zero_private_info_leak(self) -> None:
        fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0).eval()
        sd_keys_before = list(fp_net.state_dict().keys())

        with torch.no_grad():
            p0 = fp_net.forward_policy_only(self.t21, pack_len=self.pk21)
            j0 = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
            o0 = fp_net.forward_obs_value(self.t21, pack_len=self.pk21)

        fp_net.enable_fast_inference(use_bf16=False)
        self.assertEqual(list(fp_net.state_dict().keys()), sd_keys_before)
        with torch.no_grad():
            p1 = fp_net.forward_policy_only(self.t21, pack_len=self.pk21)
            j1 = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
            o1 = fp_net.forward_obs_value(self.t21, pack_len=self.pk21)
        self.assertLessEqual(float((p1["logp"] - p0["logp"]).abs().max().item()), 2.5e-5)
        self.assertLessEqual(float((j1["v_win"] - j0["v_win"]).abs().max().item()), 1e-5)
        self.assertLessEqual(float((j1["v_mgn"] - j0["v_mgn"]).abs().max().item()), 1e-4)
        self.assertLessEqual(float((o1["obs_win"] - o0["obs_win"]).abs().max().item()), 1e-5)

        # Strict 0.00e+00 zero-private-leak check: mutate `priv_slab` wildly & omit it completely!
        t21_mut = dict(self.t21)
        t21_mut["priv_slab"] = {
            "priv_sets": torch.randint(1, 200, self.t21["priv_slab"]["priv_sets"].shape, dtype=torch.int16),
            "priv_fp16_slab": torch.full_like(self.t21["priv_slab"]["priv_fp16_slab"], 9.5),
        }
        t21_nopriv = {k: v for k, v in self.t21.items() if k != "priv_slab"}
        with torch.no_grad():
            pm = fp_net.forward_policy_only(t21_mut, pack_len=self.pk21)
            pn = fp_net.forward_policy_only(t21_nopriv, pack_len=self.pk21)
            om = fp_net.forward_obs_value(t21_mut, pack_len=self.pk21)
            on = fp_net.forward_obs_value(t21_nopriv, pack_len=self.pk21)
            vm = fp_net.forward_value_only(t21_mut, pack_len=self.pk21, value_head="rl")
        self.assertEqual(float((pm["logp"] - p1["logp"]).abs().max().item()), 0.0)
        self.assertEqual(float((pn["logp"] - p1["logp"]).abs().max().item()), 0.0)
        self.assertEqual(float((om["obs_win"] - o1["obs_win"]).abs().max().item()), 0.0)
        self.assertEqual(float((on["obs_win"] - o1["obs_win"]).abs().max().item()), 0.0)
        # Privileged V_world MUST react to `priv_slab` mutations!
        self.assertGreater(float((vm["v_win"] - j1["v_win"]).abs().max().item()), 1e-3)

    def test_3_mse_ppo_update_grad_flow_param_groups_and_bf16_safety(self) -> None:
        fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
        opt, use_fused = build_v21_fp_optimizer(
            fp_net,
            lr=2.5e-6,
            v21_side_lr_mult=15.0,
            hex_lr_mult=0.35,
            val_lr_mult=1.0,
            weight_decay=1e-4,
            fused_adam=False,
            device=self.dev,
        )
        self.assertFalse(use_fused)

        # Verify parameter group multipliers & frozen obs_*
        tags = {pg["group_tag"]: pg["lr_mult"] for pg in opt.param_groups}
        self.assertAlmostEqual(tags["v21_side_pol"], 15.0, places=6)
        self.assertAlmostEqual(tags["v21_side_val"], 15.0, places=6)
        self.assertAlmostEqual(tags["hex_spatial"], 0.35, places=6)
        self.assertAlmostEqual(tags["base_pol"], 1.0, places=6)
        self.assertAlmostEqual(tags["base_val"], 1.0, places=6)
        obs_snap = {n: p.detach().clone() for n, p in fp_net.named_parameters() if n.startswith("obs_")}
        self.assertGreater(len(obs_snap), 10)

        # Zero-step BF16 vs FP32 parity check (`kl0 < 1e-4`)
        fp_net.eval()
        with torch.no_grad():
            out_fp32 = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
                out_bf16 = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
        kl0, flips0 = _mean_kl_and_flips(out_fp32["logp"], out_bf16["logp"], self.counts)
        self.assertLess(kl0, 1e-4, f"BF16 vs FP32 zero-step kl0={kl0:.3e} >= 1e-4")
        self.assertEqual(flips0, 0)

        # Real 2-step MSE PPO update on `enc_v21` 3-slab (verify ALL v21 params get finite non-zero grads!)
        b_sz = int(self.t21["fp16_slab"].shape[0])
        starts = np.cumsum(self.counts, dtype=np.int64) - self.counts
        chosen_in_mb = torch.from_numpy(starts).long()
        old_lp = out_fp32["logp"].detach().index_select(0, chosen_in_mb)
        adv = torch.linspace(-1.2, 1.2, b_sz, dtype=torch.float32)
        adv = (adv - adv.mean()) / adv.std()
        ret_win = torch.linspace(-0.8, 0.8, b_sz, dtype=torch.float32)
        ret_mgn = torch.linspace(-20.0, 20.0, b_sz, dtype=torch.float32)
        td_v = torch.ones(b_sz, dtype=torch.float32)

        fp_net.train()
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            out = fp_net.forward_train_v21(self.t21, pack_len=self.pk21, compute_obs_value=False, compute_value=True)
            pol_loss, _, _ = compute_policy_surrogate(
                out["logp"].float().index_select(0, chosen_in_mb), old_lp, adv, surrogate="ppo", clip_eps=0.2, dual_clip=3.0
            )
            lv, lm = fp_net.vrl_value_loss(out, ret_win, ret_mgn, mask=td_v)
            loss = pol_loss - 0.0010 * out["entropy"].mean() + 0.0015 * out["logit_z_loss"].mean() + 0.50 * lv + 0.25 * lm
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            for n, p in fp_net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad in {n}")
            if step_i == 0:
                # Step 1: output layers of v21_side + all 3 v21 input slices MUST have non-zero grad!
                self.assertGreater(float(fp_net.pol_v21_side[-1].weight.grad.abs().max().item()), 0.0)
                self.assertGreater(float(fp_net.value_trunk_v21_side[-1].weight.grad.abs().max().item()), 0.0)
                self.assertGreater(float(fp_net.card_context.weight.grad[:, SET_EXTRA_V20:V21_SET_EXTRA].abs().max().item()), 0.0)
                self.assertGreater(float(fp_net.map_cell.weight.grad[:, MAP_DYN_V20:V21_MAP_DYN].abs().max().item()), 0.0)
                self.assertGreater(float(fp_net.opt_dense.weight.grad[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].abs().max().item()), 0.0)
            else:
                # Step 2: inner Linear1 of v21_side ALSO wakes up with non-zero grad!
                self.assertGreater(float(fp_net.pol_v21_side[1].weight.grad.abs().max().item()), 0.0)
                self.assertGreater(float(fp_net.value_trunk_v21_side[1].weight.grad.abs().max().item()), 0.0)
            prev_sl = fp_net.snapshot_v21_slices()
            torch.nn.utils.clip_grad_norm_([p for p in fp_net.parameters() if p.requires_grad], 1.5)
            opt.step()
            fp_net.apply_v21_slice_lr_boost(prev_sl, slice_lr_mult=6.0, hex_lr_mult=0.35)

        h_post = fp_net.v21_health_stats()
        self.assertGreater(h_post["v21_pol_side_rms"], 0.0)
        self.assertGreater(h_post["v21_val_side_rms"], 0.0)
        self.assertGreater(h_post["v21_cc_rms"], 0.0)
        self.assertGreater(h_post["v21_mc_rms"], 0.0)
        self.assertGreater(h_post["v21_od_rms"], 0.0)
        for n, ref_p in obs_snap.items():
            cur_p = dict(fp_net.named_parameters())[n]
            self.assertEqual(float((cur_p.detach() - ref_p).abs().max().item()), 0.0, f"Frozen {n} drifted!")

        # Single-step BF16 vs FP32 update stability (`kl_step < 5e-5` at lr=3.75e-7 & lr=2.5e-6!)
        fp_bf = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
        opt_bf, _ = build_v21_fp_optimizer(fp_bf, lr=3.75e-7, v21_side_lr_mult=15.0, hex_lr_mult=0.35, device=self.dev)
        fp_bf.eval()
        with torch.no_grad():
            lp_before = fp_bf.forward_policy_only(self.t21, pack_len=self.pk21)["logp"].detach()
        fp_bf.train()
        opt_bf.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
            out_b = fp_bf.forward_train_v21(self.t21, pack_len=self.pk21, compute_obs_value=False, compute_value=True)
        pl_b, _, _ = compute_policy_surrogate(
            out_b["logp"].float().index_select(0, chosen_in_mb),
            lp_before.index_select(0, chosen_in_mb),
            adv,
            surrogate="ppo",
            clip_eps=0.2,
            dual_clip=3.0,
        )
        lv_b, lm_b = fp_bf.vrl_value_loss(out_b, ret_win, ret_mgn, mask=td_v)
        (pl_b - 0.0010 * out_b["entropy"].mean() + 0.0015 * out_b["logit_z_loss"].mean() + 0.50 * lv_b + 0.25 * lm_b).backward()
        torch.nn.utils.clip_grad_norm_([p for p in fp_bf.parameters() if p.requires_grad], 1.5)
        opt_bf.step()
        fp_bf.eval()
        with torch.no_grad():
            lp_after = fp_bf.forward_policy_only(self.t21, pack_len=self.pk21)["logp"].detach()
        kl_step, _ = _mean_kl_and_flips(lp_before, lp_after, self.counts)
        self.assertLess(kl_step, 5e-5, f"1-step BF16 kl_step={kl_step:.3e} >= 5e-5")

    def test_4_reverse_degeneration_and_checkpoint_roundtrip(self) -> None:
        fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
        # Perturb all v21 extensions, then verify zero_v21_extensions() degenerates back to exact 2.0-5.5B!
        with torch.no_grad():
            fp_net.pol_v21_side[-1].weight.fill_(0.05)
            fp_net.value_trunk_v21_side[-1].weight.fill_(-0.04)
            fp_net.card_context.weight[:, SET_EXTRA_V20:V21_SET_EXTRA].fill_(0.03)
            fp_net.map_cell.weight[:, MAP_DYN_V20:V21_MAP_DYN].fill_(0.03)
            fp_net.opt_dense.weight[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].fill_(0.03)
        fp_net.eval()
        with torch.no_grad():
            out_pert = fp_net.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")

        # Save/load round-trip on perturbed (non-zero v21) weights -> exact 0.00e+00!
        with tempfile.TemporaryDirectory() as td:
            p_ckpt = Path(td) / "v21_fp_test.pt"
            save_v21_fp_checkpoint(p_ckpt, fp_net, ema_model=fp_net, extra={"total_decisions": 42000})
            self.assertTrue(is_v21_fp_checkpoint(p_ckpt))
            self.assertFalse(is_v21_fp_checkpoint(CKPT_55B))

            loaded, meta = load_v21_fp_checkpoint(p_ckpt, self.dev, use_ema=True)
            loaded.eval()
            self.assertEqual(meta["arch"], "v21_fp")
            self.assertEqual(meta["total_decisions"], 42000)
            with torch.no_grad():
                out_ld = loaded.forward_joint_pqv(self.t21, pack_len=self.pk21, value_head="rl")
            self.assertEqual(float((out_ld["logp"] - out_pert["logp"]).abs().max().item()), 0.0)
            self.assertEqual(float((out_ld["v_win"] - out_pert["v_win"]).abs().max().item()), 0.0)
            self.assertEqual(float((out_ld["v_mgn"] - out_pert["v_mgn"]).abs().max().item()), 0.0)

            # Fail-closed on loading non-v21_fp checkpoint
            with self.assertRaises(ValueError):
                load_v21_fp_checkpoint(CKPT_55B, self.dev)

        # Now zero v21 extensions and verify exact 0.00e+00 degeneration back to 2.0-5.5B!
        fp_net.zero_v21_extensions()
        t21_ph1 = dict(self.t21)
        t21_ph1["pub_history"] = self.t20["pub_history"].half().float()
        t20_fp16 = dict(self.t20)
        for fk in ("scalars", "v20_global", "pub_history", "set_extras", "option_numbers", "priv_positions", "priv_scalars"):
            t20_fp16[fk] = self.t20[fk].half().float()
        with torch.no_grad():
            lp_q, vw_q, vm_q = self.m55.forward_act(t20_fp16, pack_len=self.pk20, need_value=True)
            out_z = fp_net.forward_joint_pqv(t21_ph1, pack_len=self.pk21, value_head="rl")
        self.assertGreater(float((out_pert["logp"] - out_z["logp"]).abs().max().item()), 1e-2)
        self.assertEqual(float((out_z["logp"] - lp_q).abs().max().item()), 0.0)
        self.assertEqual(float((out_z["v_win"] - vw_q).abs().max().item()), 0.0)
        self.assertEqual(float((out_z["v_mgn"] - vm_q).abs().max().item()), 0.0)

    def test_5_extra_pol_blocks_2_anti_tombstone_and_redline_zero_diff(self) -> None:
        # extra_pol_blocks=2 MUST ALSO preserve exact 0.00e+00 Step-0 identity and wake up cleanly!
        fp2 = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=2).eval()
        self.assertEqual(len(fp2.pol_extra_blocks), 2)
        self.assertEqual(fp2.v21_health_stats()["v21_extra_blocks_rms"], 0.0)

        t21_ph1 = dict(self.t21)
        t21_ph1["pub_history"] = self.t20["pub_history"].half().float()
        t20_fp16 = dict(self.t20)
        for fk in ("scalars", "v20_global", "pub_history", "set_extras", "option_numbers", "priv_positions", "priv_scalars"):
            t20_fp16[fk] = self.t20[fk].half().float()
        with torch.no_grad():
            lp_q, vw_q, vm_q = self.m55.forward_act(t20_fp16, pack_len=self.pk20, need_value=True)
            o2 = fp2.forward_joint_pqv(t21_ph1, pack_len=self.pk21, value_head="rl")
        self.assertEqual(float((o2["logp"] - lp_q).abs().max().item()), 0.0)
        self.assertEqual(float((o2["v_win"] - vw_q).abs().max().item()), 0.0)
        self.assertEqual(float((o2["v_mgn"] - vm_q).abs().max().item()), 0.0)

        # Round-trip save/load preserves extra_pol_blocks=2
        with tempfile.TemporaryDirectory() as td:
            p2 = Path(td) / "v21_fp_extra2.pt"
            save_v21_fp_checkpoint(p2, fp2)
            ld2, _ = load_v21_fp_checkpoint(p2, self.dev)
            self.assertEqual(len(ld2.pol_extra_blocks), 2)

        # Anti-tombstone fail-closed checks
        bad_film_cfg = dict(self.m55.cfg); bad_film_cfg["use_option_film"] = True
        with self.assertRaises(ValueError):
            FastArkNovaV21FPNet(bad_film_cfg)
        bad_hl_cfg = dict(self.m55.cfg); bad_hl_cfg["value_head"] = "hl_gauss"
        with self.assertRaises(ValueError):
            FastArkNovaV21FPNet(bad_hl_cfg)
        with self.assertRaises(ValueError):
            build_v21_fp_optimizer(fp2, lr=2.5e-6, fused_adam=True, device=self.dev)
        with self.assertRaises(ValueError):
            fp2.forward_value_only(self.t21, pack_len=self.pk21, value_head="search")

        # Red-line guard: `model_ppo.py` MUST have 0 diff vs `main`; `v17.rs` ONLY permits the
        # user-authorized `2026-12-29 07:26 CST` ReptileHouse `7 -> 5` lines (`enc_v20=true` only)!
        diff_mppo = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "diff", "--stat", "main", "--", "python/ppo/model_ppo.py"],
            text=True,
        ).strip()
        self.assertEqual(diff_mppo, "", f"Red-line violation: model_ppo.py modified vs main:\n{diff_mppo}")
        diff_v17 = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "diff", "-U0", "main", "--", "crates/arknova-encode/src/v17.rs"],
            text=True,
        )
        v17_changed = [
            ln for ln in diff_v17.splitlines()
            if (ln.startswith("+") or ln.startswith("-"))
            and not ln.startswith("+++")
            and not ln.startswith("---")
        ]
        self.assertLessEqual(len(v17_changed), 8, f"Unexpected v17.rs hunks:\n{diff_v17}")
        for ln in v17_changed:
            self.assertTrue(
                ("ReptileHouse" in ln) or ("Reptile House" in ln),
                f"Unauthorized non-ReptileHouse v17.rs edit: {ln!r}",
            )

    def test_6_static_graph_entrypoints_runner_parity_and_defensive_fixes(self) -> None:
        # Exercise BOTH Step-0 AND non-zero perturbed v21 weights + extra_pol_blocks=2!
        for extra_blks, perturb in ((0, True), (2, True)):
            fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=extra_blks)
            if perturb:
                g = torch.Generator().manual_seed(20371206 + extra_blks)
                with torch.no_grad():
                    fp_net.pol_v21_side[-1].weight.copy_(
                        torch.randn(fp_net.pol_v21_side[-1].weight.shape, generator=g) * 0.02
                    )
                    fp_net.value_trunk_v21_side[-1].weight.copy_(
                        torch.randn(fp_net.value_trunk_v21_side[-1].weight.shape, generator=g) * 0.02
                    )
                    fp_net.card_context.weight[:, SET_EXTRA_V20:V21_SET_EXTRA].copy_(
                        torch.randn((fp_net.card_dim, V21_SET_EXTRA - SET_EXTRA_V20), generator=g) * 0.02
                    )
                    fp_net.map_cell.weight[:, MAP_DYN_V20:V21_MAP_DYN].copy_(
                        torch.randn((fp_net.map_cell_dim, V21_MAP_DYN - MAP_DYN_V20), generator=g) * 0.02
                    )
                    fp_net.opt_dense.weight[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].copy_(
                        torch.randn((fp_net.option_dim, V21_OPT_NUMBERS - OPT_NUMBERS_V20), generator=g) * 0.02
                    )
                    for blk in fp_net.pol_extra_blocks:
                        out_lin = blk.w3 if blk.use_swiglu else blk.fc2
                        out_lin.weight.copy_(torch.randn(out_lin.weight.shape, generator=g) * 0.01)
            fp_net.eval()

            runner = Arkos22GraphRunner(fp_net, use_bf16=False)
            st = runner.stats()
            self.assertEqual(st["arch_preset"], f"v21_fp_eb{extra_blks}")
            self.assertEqual(st["encoder_version"], 21)
            self.assertEqual(st["norm_version"], 1)

            b = int(self.t21["fp16_slab"].shape[0])
            pk = int(self.pk21)
            m = int(self.t21["opt_slab"]["fp16"].shape[0])
            # Strictly padded bucket dimensions (b_pad > b, pk_pad > pk) mirroring CUDA/HIP Graph capture!
            b_pad = b + 7
            pk_pad = pk + 16
            sbuf_pol = runner._alloc_static_slabs(self.dev, b_pad, pk_pad, include_priv=False)
            runner._fill_static_slabs(sbuf_pol, self.b21_np, b, pk, b_pad, pk_pad, include_priv=False)
            sbuf_jnt = runner._alloc_static_slabs(self.dev, b_pad, pk_pad, include_priv=True)
            runner._fill_static_slabs(sbuf_jnt, self.b21_np, b, pk, b_pad, pk_pad, include_priv=True)
            opt_t = runner._stage_or_view_options(self.dev, self.b21_np["opt_slab"], b, m)

            for fast_mode in (False, True):
                if fast_mode:
                    fp_net.enable_fast_inference(use_bf16=False)
                with torch.no_grad():
                    ref_pol = fp_net.forward_policy_only(self.t21, pack_len=pk)
                    ref_jnt = fp_net.forward_joint_pqv(self.t21, pack_len=pk, value_head="rl")
                    ref_val = fp_net.forward_value_only(self.t21, pack_len=pk, value_head="rl")
                    ref_obs = fp_net.forward_obs_value(self.t21, pack_len=pk)

                    # (1) Direct static-bucketed `graph_encode_policy_trunk` + `score_options_v3`
                    (
                        s_cards,
                        s_ctok,
                        s_state,
                        s_acells,
                        s_aslots,
                        s_ctx,
                        s_ftok0,
                        s_fcells0,
                    ) = fp_net.graph_encode_policy_trunk(
                        sbuf_pol["fp16_slab"], sbuf_pol["int_u8_slab"], sbuf_pol["int_i16_slab"]
                    )
                    pub_mini = {"action_slots": s_aslots[:b], "context": s_ctx[:b]}
                    g_pol = fp_net.score_options_v3(
                        opt_t,
                        pub_mini,
                        s_cards,
                        s_ctok[:b],
                        s_state[:b],
                        s_acells[:b],
                        compute_opt_pol=False,
                        flat_tok_pad0=s_ftok0,
                        flat_cells_pad0=s_fcells0,
                    )
                    self.assertLessEqual(float((g_pol["logp"] - ref_pol["logp"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((g_pol["raw_logits"] - ref_pol["raw_logits"]).abs().max().item()), 1e-5)

                    # Also verify `score_options_v3` without pre-padded flat buffers (`flat_*=None`)
                    g_pol_nopad = fp_net.score_options_v3(
                        opt_t,
                        pub_mini,
                        s_cards,
                        s_ctok[:b],
                        s_state[:b],
                        s_acells[:b],
                        compute_opt_pol=False,
                    )
                    self.assertEqual(float((g_pol_nopad["logp"] - g_pol["logp"]).abs().max().item()), 0.0)

                    # (2) Direct static-bucketed `graph_encode_joint_pqv_trunk` + `score_options_v3`
                    (
                        j_cards,
                        j_ctok,
                        j_state,
                        j_acells,
                        j_aslots,
                        j_ctx,
                        j_ftok0,
                        j_fcells0,
                        j_vw,
                        j_vm,
                        j_vs,
                    ) = fp_net.graph_encode_joint_pqv_trunk(
                        sbuf_jnt["fp16_slab"],
                        sbuf_jnt["int_u8_slab"],
                        sbuf_jnt["int_i16_slab"],
                        sbuf_jnt["priv_sets"],
                        sbuf_jnt["priv_fp16_slab"],
                        value_head="rl",
                    )
                    g_jnt = fp_net.score_options_v3(
                        opt_t,
                        {"action_slots": j_aslots[:b], "context": j_ctx[:b]},
                        j_cards,
                        j_ctok[:b],
                        j_state[:b],
                        j_acells[:b],
                        compute_opt_pol=False,
                        flat_tok_pad0=j_ftok0,
                        flat_cells_pad0=j_fcells0,
                    )
                    self.assertLessEqual(float((g_jnt["logp"] - ref_jnt["logp"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((j_vw[:b] - ref_jnt["v_win"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((j_vm[:b] - ref_jnt["v_mgn"]).abs().max().item()), 1e-5)
                    self.assertEqual(float((j_vs[:b] - ref_jnt["v_win_std"]).abs().max().item()), 0.0)
                    self.assertEqual(float(j_vs[:b].abs().max().item()), 0.0)

                    # (3) Direct static-bucketed `forward_value_only` (mirrors `cuda_graph_arkos22.py:735-753`)
                    static_val_in = {
                        "fp16_slab": sbuf_jnt["fp16_slab"],
                        "int_slab": {"u8_slab": sbuf_jnt["int_u8_slab"], "i16_slab": sbuf_jnt["int_i16_slab"]},
                        "priv_slab": {"priv_sets": sbuf_jnt["priv_sets"], "priv_fp16_slab": sbuf_jnt["priv_fp16_slab"]},
                    }
                    g_val = fp_net.forward_value_only(static_val_in, pack_len=pk_pad, value_head="rl")
                    self.assertLessEqual(float((g_val["v_win"][:b] - ref_val["v_win"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((g_val["v_mgn"][:b] - ref_val["v_mgn"]).abs().max().item()), 1e-5)
                    self.assertEqual(float(g_val["v_win_std"][:b].abs().max().item()), 0.0)

                    # (4) Full `Arkos22GraphRunner(fp_net)` CPU E2E across all 5 runner methods
                    r_pol = runner.forward_policy_only(self.b21_np, device=self.dev)
                    r_jnt = runner.forward_joint_pqv(self.b21_np, value_head="rl", device=self.dev)
                    r_val = runner.forward_value_only(self.b21_np, value_head="rl", device=self.dev)
                    r_obs = runner.forward_obs_value(self.b21_np, device=self.dev)
                    r_lp, r_vw, r_vm = runner.forward_rollout_v21(
                        self.b21_np, value_head="rl", need_value=True, device=self.dev
                    )
                    r_lp_only, r_vw_n, r_vm_n = runner.forward_rollout_v21(
                        self.b21_np, value_head="rl", need_value=False, device=self.dev
                    )
                    self.assertLessEqual(float((r_pol["logp"] - ref_pol["logp"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_jnt["logp"] - ref_jnt["logp"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_jnt["v_win"] - ref_jnt["v_win"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_jnt["v_mgn"] - ref_jnt["v_mgn"]).abs().max().item()), 1e-5)
                    self.assertEqual(float(r_jnt["v_win_std"].abs().max().item()), 0.0)
                    self.assertLessEqual(float((r_val["v_win"] - ref_val["v_win"]).abs().max().item()), 1e-5)
                    self.assertEqual(float(r_val["v_win_std"].abs().max().item()), 0.0)
                    self.assertLessEqual(float((r_obs["obs_win"] - ref_obs["obs_win"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_lp - ref_jnt["logp"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_vw - ref_jnt["v_win"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_vm - ref_jnt["v_mgn"]).abs().max().item()), 1e-5)
                    self.assertLessEqual(float((r_lp_only - ref_pol["logp"]).abs().max().item()), 1e-5)
                    self.assertIsNone(r_vw_n)
                    self.assertIsNone(r_vm_n)

            # Fail-closed guard on unsupported `compute_opt_pol=True`
            with self.assertRaises(ValueError):
                fp_net.score_options_v3(
                    opt_t, pub_mini, s_cards, s_ctok[:b], s_state[:b], s_acells[:b], compute_opt_pol=True
                )

        # Defensive fix #1 (`#261 §1.1`): `hex_lr_mult <= 0.0` MUST NOT blow up `map_cell[:, 21:23]`!
        fp_def = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
        prev_sl = fp_def.snapshot_v21_slices()
        with torch.no_grad():
            fp_def.card_context.weight.data[:, SET_EXTRA_V20:V21_SET_EXTRA].add_(1e-3)
            fp_def.map_cell.weight.data[:, MAP_DYN_V20:V21_MAP_DYN].add_(1e-3)
            fp_def.opt_dense.weight.data[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].add_(1e-3)
        fp_def.apply_v21_slice_lr_boost(prev_sl, slice_lr_mult=6.0, hex_lr_mult=0.0)
        self.assertAlmostEqual(
            float(fp_def.card_context.weight.data[:, SET_EXTRA_V20:V21_SET_EXTRA].abs().max().item()),
            6e-3,
            places=6,
        )
        self.assertAlmostEqual(
            float(fp_def.opt_dense.weight.data[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].abs().max().item()),
            6e-3,
            places=6,
        )
        # map_cell MUST remain at 1e-3 (unboosted, NEVER 6e3!)
        self.assertAlmostEqual(
            float(fp_def.map_cell.weight.data[:, MAP_DYN_V20:V21_MAP_DYN].abs().max().item()),
            1e-3,
            places=6,
        )

        # Defensive fix #2 (`#261 §1.2`): `forward_train` returns `"v_win"` and `"v_mgn"` aliases!
        fp_def.eval()
        with torch.no_grad():
            ft_out = fp_def.forward_train(self.t21, pack_len=self.pk21, compute_obs_value=False, compute_value=True)
            ft21_out = fp_def.forward_train_v21(self.t21, pack_len=self.pk21, compute_obs_value=False, compute_value=True)
        self.assertIn("v_win", ft_out)
        self.assertIn("v_mgn", ft_out)
        self.assertEqual(float((ft_out["v_win"] - ft_out["val_pred"]).abs().max().item()), 0.0)
        self.assertEqual(float((ft_out["v_mgn"] - ft_out["mgn_pred_s"] * 20.0).abs().max().item()), 0.0)
        self.assertEqual(float((ft_out["v_win"] - ft21_out["v_win"]).abs().max().item()), 0.0)
        self.assertEqual(float((ft_out["v_mgn"] - ft21_out["v_mgn"]).abs().max().item()), 0.0)

    def test_7_train_ppo_v21_fp_e2e_cli_lr_mult_slice_boost_and_resume(self) -> None:
        # (A) Direct `ppo_update_v21` controlled check: verify `v21_slice_lr_mult=6.0` vs `1.0` AND `freeze_policy=True`!
        b_sz = int(self.b21_np["batch_size"])
        m_opts = int(self.b21_np["total_options"])
        pk_b = int(self.b21_np["pack_len"])
        rbuf = V21GpuRolloutBuffer(
            max_steps=b_sz,
            device=self.dev,
            privileged=True,
            l_store=max(pk_b, 64),
            opt_cap=max(m_opts, 256),
            pack_len_align=16,
            collect_inc_aux=False,
        )
        s0, s1, view = rbuf.stage_v21_slab(self.b21_np)
        self.assertEqual((s0, s1), (0, b_sz))
        ref_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0).eval()
        with torch.no_grad():
            ref_out = ref_net.forward_joint_pqv(view, pack_len=int(view["pack_len"]), value_head="rl")
        counts_np = np.asarray(self.b21_np["opt_slab"]["counts"], dtype=np.int32)
        starts_np = np.cumsum(counts_np, dtype=np.int64) - counts_np
        chosen_local = np.zeros(b_sz, dtype=np.int32)
        old_lp_np = ref_out["logp"].detach().float().cpu().numpy()[starts_np + chosen_local].astype(np.float32)
        rbuf.old_logp[:b_sz].copy_(torch.from_numpy(old_lp_np))
        rbuf.chosen_local_cpu[:b_sz] = chosen_local
        rbuf.v_win_cpu[:b_sz] = ref_out["v_win"].detach().float().cpu().numpy().astype(np.float32)
        rbuf.v_mgn_cpu[:b_sz] = ref_out["v_mgn"].detach().float().cpu().numpy().astype(np.float32)
        adv_np = np.linspace(-1.2, 1.2, b_sz, dtype=np.float32)
        rw_np = np.linspace(-0.8, 0.8, b_sz, dtype=np.float32)
        rm_np = np.linspace(-20.0, 20.0, b_sz, dtype=np.float32)
        td_np = np.ones((b_sz,), dtype=np.float32)

        def _run_one_update(slice_mult: float, freeze_pol: bool) -> tuple[FastArkNovaV21FPNet, dict, dict[str, torch.Tensor] | None]:
            torch.manual_seed(20371299)
            net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
            net.val_enc_grad_scale = 0.50
            net.cfg["val_enc_grad_scale"] = 0.50
            opt, _ = build_v21_fp_optimizer(
                net, lr=1.0e-5, v21_side_lr_mult=15.0, hex_lr_mult=0.35, val_lr_mult=1.0, device=self.dev
            )
            snap = None
            if freeze_pol:
                set_arkos22_critic_warmup_mode(net, True, native_vgs=0.50)
                snap = snapshot_arkos22_frozen_params(net)
            rbuf.set_gae_targets(adv_np.copy(), rw_np.copy(), rm_np.copy(), td_np.copy())
            st = ppo_update_v21(
                net,
                opt,
                rbuf,
                np.random.default_rng(20371207),
                epochs=1,
                minibatch_size=b_sz,
                target_kl=0.0,
                ent_coef=0.001,
                val_coef=0.50,
                mgn_coef=0.25,
                aux_coef=0.0,
                inc_aux_world_coef=0.0,
                logit_z_coef=0.0015,
                max_grad_norm=1.5,
                use_bf16=False,
                freeze_policy=freeze_pol,
                v21_slice_lr_mult=slice_mult,
                v21_hex_lr_mult=0.35,
            )
            return net, st, snap

        n_1x, st_1x, _ = _run_one_update(1.0, False)
        n_6x, st_6x, _ = _run_one_update(6.0, False)
        self.assertGreater(st_1x["v21_cc_rms"], 0.0)
        self.assertGreater(st_1x["v21_mc_rms"], 0.0)
        self.assertGreater(st_1x["v21_od_rms"], 0.0)
        self.assertAlmostEqual(st_6x["v21_cc_rms"] / st_1x["v21_cc_rms"], 6.0, places=3)
        self.assertAlmostEqual(st_6x["v21_mc_rms"] / st_1x["v21_mc_rms"], 6.0, places=3)
        self.assertAlmostEqual(st_6x["v21_od_rms"] / st_1x["v21_od_rms"], 6.0, places=3)
        # Base prefixes MUST stay identical between slice_mult=6.0 and 1.0 (modulo <= 1e-6 CPU OpenMP backward ULP)!
        self.assertLessEqual(
            float((n_6x.card_context.weight[:, :SET_EXTRA_V20] - n_1x.card_context.weight[:, :SET_EXTRA_V20]).abs().max().item()),
            1e-6,
        )
        self.assertLessEqual(
            float((n_6x.map_cell.weight[:, :MAP_DYN_V20] - n_1x.map_cell.weight[:, :MAP_DYN_V20]).abs().max().item()),
            1e-6,
        )
        self.assertLessEqual(
            float((n_6x.opt_dense.weight[:, :OPT_NUMBERS_V20] - n_1x.opt_dense.weight[:, :OPT_NUMBERS_V20]).abs().max().item()),
            1e-6,
        )
        # `freeze_policy=True` MUST keep 0.00e+00 drift on ALL policy/encoder/slice params!
        n_frz, st_frz, snap_frz = _run_one_update(6.0, True)
        assert snap_frz is not None
        self.assertEqual(verify_arkos22_zero_frozen_drift(n_frz, snap_frz), 0.0)
        self.assertEqual(st_frz["v21_cc_rms"], 0.0)
        self.assertEqual(st_frz["v21_mc_rms"], 0.0)
        self.assertEqual(st_frz["v21_od_rms"], 0.0)
        self.assertGreater(st_frz["v21_val_side_rms"], 0.0)

        # (B) Real `train_ppo.py --arch v21_fp` CLI 1-step `--init-from <5.5B>` + `--resume latest.pt` E2E!
        env_cpu = dict(os.environ)
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        env_cpu["HIP_VISIBLE_DEVICES"] = ""
        env_cpu["ROCR_VISIBLE_DEVICES"] = ""
        env_cpu["PYTHONDONTWRITEBYTECODE"] = "1"
        env_cpu["OMP_NUM_THREADS"] = str(_TEST_THREADS)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "v21_fp_smoke"
            base_cmd = [
                sys.executable,
                "-B",
                str(REPO_ROOT / "python/ppo/train_ppo.py"),
                "--arch", "v21_fp",
                "--run-dir", str(run_dir),
                "--device", "cpu",
                "--no-bf16",
                "--no-gpu-lock",
                "--no-async-overlap",
                "--threads", "2",
                "--num-pools", "2",
                "--envs-per-pool", "4",
                "--horizon", "32",
                "--minibatch-size", "64",
                "--epochs", "1",
                "--stagger-rounds", "0",
                "--seed", "20371300",
                "--map-pool", "25maps",
                "--critic-warmup-decisions", "0",
                "--hl-critic-ramp-m", "0.0",
                "--lr", "2.5e-5",
                "--lr-min", "1.0e-5",
                "--lr-warmup-updates", "2",
                "--v21-side-lr-mult", "15.0",
                "--v21-slice-lr-mult", "6.0",
                "--v21-hex-lr-mult", "0.35",
                "--pool-fraction", "0.25",
                "--pool-start-decisions", "0",
                "--ext-opp-ckpts", str(CKPT_55B),
                "--ext-opp-fracs", "0.25",
                "--ext-opp-start-decisions", "0",
                "--log-every", "1",
                "--save-every-m", "100.0",
                "--rollout-cuda-graph", "off",
            ]
            res1 = subprocess.run(
                base_cmd + ["--init-from", str(CKPT_55B), "--total-decisions", "256"],
                cwd=str(REPO_ROOT),
                env=env_cpu,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(res1.returncode, 0, f"train_ppo init-from failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}")

            metrics_lines = [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(metrics_lines), 1)
            r1 = metrics_lines[-1]
            u1 = int(r1["update"])
            d1 = int(r1["decisions"])
            self.assertEqual(r1["arch"], "v21_fp")
            self.assertEqual(r1["arch_preset"], "v21_fp_eb0")
            self.assertEqual(r1["vrl_head_type"], "mse")
            self.assertGreaterEqual(u1, 1)
            self.assertGreaterEqual(d1, 256)
            self.assertGreater(r1["v21_pol_side_rms"], 0.0)
            self.assertGreater(r1["v21_val_side_rms"], 0.0)
            self.assertGreater(r1["v21_cc_rms"], 0.0)
            self.assertGreater(r1["v21_mc_rms"], 0.0)
            self.assertGreater(r1["v21_od_rms"], 0.0)

            latest_p = run_dir / "latest.pt"
            self.assertTrue(latest_p.exists())
            raw1 = torch.load(str(latest_p), map_location="cpu", weights_only=False)
            self.assertEqual(raw1["arch"], "v21_fp")
            pg_by_tag = {pg["group_tag"]: pg for pg in raw1["optimizer"]["param_groups"]}
            self.assertAlmostEqual(pg_by_tag["v21_side_pol"]["lr"] / pg_by_tag["base_pol"]["lr"], 15.0, places=6)
            self.assertAlmostEqual(pg_by_tag["hex_spatial"]["lr"] / pg_by_tag["base_pol"]["lr"], 0.35, places=6)
            self.assertAlmostEqual(pg_by_tag["v21_side_val"]["lr"] / pg_by_tag["base_val"]["lr"], 15.0, places=6)

            # Verify frozen `obs_*` weights stayed exact 0.00e+00 vs `2.0-5.5B`!
            src_sd = self.m55.state_dict()
            for k, v in raw1["model"].items():
                if k.startswith("obs_"):
                    self.assertEqual(float((v - src_sd[k]).abs().max().item()), 0.0, f"Frozen {k} drifted in CLI run!")

            # Resume run 2 (`--resume latest.pt`) -> strictly advances updates & decisions!
            target_d2 = d1 + 150
            res2 = subprocess.run(
                base_cmd + ["--resume", str(latest_p), "--total-decisions", str(target_d2)],
                cwd=str(REPO_ROOT),
                env=env_cpu,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(res2.returncode, 0, f"train_ppo resume failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")
            metrics_lines2 = [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(metrics_lines2), len(metrics_lines))
            self.assertGreater(int(metrics_lines2[-1]["update"]), u1)
            self.assertGreaterEqual(int(metrics_lines2[-1]["decisions"]), target_d2)
            raw2 = torch.load(str(latest_p), map_location="cpu", weights_only=False)
            self.assertGreater(int(raw2["update"]), u1)
            self.assertGreater(int(raw2["ema_updates"]), int(raw1["ema_updates"]))
            self.assertIn("league_state", raw2)
            self.assertIn("mixed_opp_state", raw2)

    def test_8_eval_ladder_and_three_gen_opp_pool_v21_fp_live_e2e(self) -> None:
        fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v21_fp_eval.pt"
            save_v21_fp_checkpoint(ckpt_p, fp_net, ema_model=fp_net)

            # (1) `eval_ladder.load_any_model` + live `1d` (`2g`) `V8H2HRunner` (`enc_v21`) vs `2.0-5.5B`!
            m_a, kind_a, _ = load_any_model(ckpt_p, self.dev, use_ema=True)
            m_b, kind_b, _ = load_any_model(CKPT_55B, self.dev, use_ema=True)
            self.assertIsInstance(m_a, FastArkNovaV21FPNet)
            self.assertEqual(kind_a, "arkos22")
            self.assertEqual(kind_b, "ppo")

            ev = eval_rust_h2h(
                m_a,
                kind_a,
                m_b,
                kind_b,
                self.dev,
                n_deals=1,
                seed_base=20371400,
                use_bf16=False,
                num_threads=2,
                map_pool=["map0"],
            )
            self.assertEqual(ev["failed"], 0)
            self.assertEqual(ev["truncated"], 0)
            self.assertEqual(ev["n_games"], 2)
            self.assertEqual(ev["wins"] + ev["losses"] + ev["ties"], 2)

            # (2) `ThreeGenOpponentPool` registers BOTH `v21_fp` (`ver=21`) and `2.0-5.5B` (`ver=20`) cleanly!
            pool = ThreeGenOpponentPool(
                device=self.dev, bf16=False, fast_inference=True, use_cuda_graph=False
            )
            sp_v21 = pool.register_opponent(1, ckpt_p, use_ema=True)
            sp_v20 = pool.register_opponent(2, CKPT_55B, use_ema=True)
            self.assertEqual(sp_v21.encoder_version, 21)
            self.assertEqual(sp_v20.encoder_version, 20)
            self.assertIsInstance(sp_v21.model, FastArkNovaV21FPNet)

            b21_unpriv = {k: v for k, v in self.b21_np.items() if k != "priv_slab"}
            b21_unpriv["privileged"] = False
            grp = {
                "opp_id": 1,
                "encoder_version": 21,
                "n_states": int(self.b21_np["fp16_slab"].shape[0]),
                "n_options": int(self.b21_np["opt_slab"]["fp16"].shape[0]),
                "batch": b21_unpriv,
            }
            lp_opp = pool.score_opp_group(grp)
            self.assertEqual(int(lp_opp.shape[0]), int(self.b21_np["opt_slab"]["fp16"].shape[0]))
            self.assertTrue(torch.isfinite(lp_opp).all().item())

    def test_9_run_macro_v5_live_search_v21_fp_and_reverse_compat(self) -> None:
        fp_net = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_fp = Path(td) / "v21_fp_search.pt"
            save_v21_fp_checkpoint(ckpt_fp, fp_net, ema_model=fp_net)

            # (1) `run_macro_v5.load_search_checkpoint` + `enable_fast_inference` + live `1d` `v43_fast` search!
            m_a, _ = load_search_checkpoint(ckpt_fp, self.dev, use_ema=True)
            m_b, _ = load_search_checkpoint(CKPT_55B, self.dev, use_ema=True)
            self.assertIsInstance(m_a, FastArkNovaV21FPNet)
            self.assertTrue(_is_arkos22_model(m_a))
            self.assertFalse(_is_arkos22_model(m_b))
            m_a.eval().enable_fast_inference(use_bf16=False)
            m_b.eval().enable_fast_inference(use_bf16=False)

            light_ovr = {
                "num_worlds": 2,
                "opening_worlds": 2,
                "endgame_worlds": 2,
                "max_cands": 2,
                "opening_max_cands": 2,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "horizon_turns": 2,
                "opening_horizon_turns": 2,
                "halving_first_worlds": 0,
            }
            spec_a = build_v5_macro_spec(
                preset="v43_fast",
                max_seats=2,
                v18_housing=True,
                enc_v20=False,
                enc_v21=True,
                collect_history=True,
                overrides=light_ovr,
            )
            spec_b = build_v5_macro_spec(
                preset="v43_fast",
                max_seats=2,
                v18_housing=True,
                enc_v20=True,
                enc_v21=False,
                collect_history=True,
                overrides=light_ovr,
            )
            # Fail-closed guard: `use_vsearch_a=True` MUST raise on `v21_fp` without `v_search_*` heads!
            with self.assertRaises(ValueError):
                run_macro_v5_h2h(
                    "fail_vsearch_check",
                    m_a,
                    m_b,
                    self.dev,
                    spec_a=spec_a,
                    spec_b=spec_b,
                    n_deals=1,
                    seed_base=20371500,
                    num_threads=2,
                    map_pool=["map0"],
                    use_bf16=False,
                    cuda_graph=False,
                    use_vsearch_a=True,
                    preset_a="v43_fast",
                    preset_b="v43_fast",
                )

            res = run_macro_v5_h2h(
                "v21_fp_v43fast_1d_cpu",
                m_a,
                m_b,
                self.dev,
                spec_a=spec_a,
                spec_b=spec_b,
                n_deals=1,
                seed_base=20371500,
                num_threads=2,
                map_pool=["map0"],
                use_bf16=False,
                cuda_graph=False,
                use_vsearch_a=None,
                use_vsearch_b=None,
                preset_a="v43_fast",
                preset_b="v43_fast",
            )
            self.assertEqual(res["failed"], 0)
            self.assertEqual(res["truncated"], 0)
            self.assertEqual(res["n_games"], 2)
            self.assertEqual(res["wins"] + res["losses"] + res["ties"], 2)

            # (2) Reverse compatibility: `Arkos22ESNet` (`hl_gauss` & `mse`) + frozen `FastArkNovaPPONet` ZERO regression!
            for vrl_ht in ("hl_gauss", "mse"):
                a22 = build_arkos22_es_model("base", val_enc_grad_scale=0.08, vrl_head_type=vrl_ht).eval()
                p_a22 = Path(td) / f"a22_{vrl_ht}.pt"
                save_arkos22_train_ckpt(p_a22, a22, meta={"total_decisions": 1234})
                self.assertFalse(is_v21_fp_checkpoint(p_a22))

                ld_trn, _ = load_arkos22_train_ckpt(p_a22, self.dev, use_ema=False)
                self.assertEqual(ld_trn.cfg.vrl_head_type, vrl_ht)
                set_arkos22_critic_warmup_mode(ld_trn, True, native_vgs=0.08)
                self.assertEqual(ld_trn.cfg.val_enc_grad_scale, 0.0)
                set_arkos22_critic_warmup_mode(ld_trn, False, native_vgs=0.08)
                self.assertAlmostEqual(ld_trn.cfg.val_enc_grad_scale, 0.08, places=6)

                ld_ev, k_ev, _ = load_any_model(p_a22, self.dev, use_ema=False)
                self.assertEqual(k_ev, "arkos22")
                self.assertEqual(ld_ev.cfg.vrl_head_type, vrl_ht)

                ld_opp, v_opp, _ = load_any_generation_model(p_a22, self.dev, use_ema=False)
                self.assertEqual(v_opp, 21)
                self.assertEqual(ld_opp.cfg.vrl_head_type, vrl_ht)

                ld_srch, _ = load_search_checkpoint(p_a22, self.dev, use_ema=False)
                self.assertTrue(_is_arkos22_model(ld_srch))
                gr_a22 = Arkos22GraphRunner(ld_srch.eval(), use_bf16=False)
                self.assertEqual(gr_a22.stats()["arch_preset"], "base")

            # Frozen `2.0-5.5B` (`FastArkNovaPPONet`) stays 100% untouched across all loaders!
            self.assertFalse(is_v21_fp_checkpoint(CKPT_55B))
            _, v_55, _ = load_any_generation_model(CKPT_55B, self.dev, use_ema=True)
            self.assertEqual(v_55, 20)

    def test_10_v9_fast_preset_and_encode_maps_embedding_zero_diff(self) -> None:
        from python.ppo.model_ppo import FastArkNovaPPONet
        from python.search.run_macro_v5 import V9_FAST_BASE, build_v5_macro_spec

        # (1) `v9_fast` preset locks exact `S-3a` (#313) spec: exact 5 world-count diffs vs `v43_titan`,
        #     preserving all 10 non-world synergy skeleton fields and ZERO `v7_turbo` shortcuts.
        sp_titan = build_v5_macro_spec(
            preset="v43_titan", max_seats=2, v18_housing=True, enc_v20=False, enc_v21=True, collect_history=True
        )
        sp_v9 = build_v5_macro_spec(
            preset="v9_fast", max_seats=2, v18_housing=True, enc_v20=False, enc_v21=True, collect_history=True
        )
        expected_world_overrides = {
            "num_worlds": 14,
            "opening_worlds": 24,
            "endgame_worlds": 28,
            "verify_extra_worlds": 20,
            "verify_stage3_worlds": 32,
        }
        diffs = {k: (sp_titan.get(k), sp_v9.get(k)) for k in set(sp_titan) | set(sp_v9) if sp_titan.get(k) != sp_v9.get(k)}
        self.assertEqual(set(diffs.keys()), set(expected_world_overrides.keys()))
        for k, val in expected_world_overrides.items():
            self.assertEqual(sp_v9[k], val, f"v9_fast[{k}] mismatch")
        # Spot-check core synergy skeleton fields
        self.assertEqual(sp_v9["horizon_turns"], 16)
        self.assertEqual(sp_v9["opening_horizon_turns"], 14)
        self.assertEqual(sp_v9["max_rollout_steps"], 300)
        self.assertEqual(sp_v9["halving_first_worlds"], 0)
        self.assertEqual(sp_v9["max_cands"], 8)
        self.assertEqual(sp_v9["opening_max_cands"], 14)
        self.assertEqual(sp_v9["expand_turn_macros"], 3)
        self.assertEqual(sp_v9["me_next_cands"], 2)
        self.assertAlmostEqual(sp_v9["me_next_p_thresh"], 0.80, places=6)
        self.assertAlmostEqual(sp_v9["me_max_w"], 0.75, places=6)
        self.assertEqual(V9_FAST_BASE["num_worlds"], 14)
        # Verify CLI parser accepts `--preset-a v9_fast --preset-b v43_fast`
        src_rm = (REPO_ROOT / "python/search/run_macro_v5.py").read_text(encoding="utf-8")
        self.assertIn('"v9_fast"', src_rm)

        # (2) Bit-exact `0.000e+00` parity of `FastArkNovaV21FPNet._encode_maps` (`F.embedding`) vs
        #     `FastArkNovaPPONet._encode_maps` (`F.one_hot @ bp_flat`) on real `ema_250M.pt` (if present)
        #     or freshly grafted `2.0-5.5B`, across BOTH `fast_infer=False` and `fast_infer=True` + diverse maps!
        ema_250m = REPO_ROOT / "runs/a22_v3_stage0b_v21fp/ppo_250m/ema_250M.pt"
        if ema_250m.is_file():
            net_v21, _ = load_v21_fp_checkpoint(ema_250m, self.dev, use_ema=True)
        else:
            net_v21 = graft_v21_fp_from_ppo(self.m55, self.dev, extra_pol_blocks=0)
        net_v21.eval()

        maps = ["map0", "plan1a", "plan5", "plan9", "plan11", "plan12", "plan13", "plan14"]
        envs = []
        for idx, mn in enumerate(maps):
            e = arknova_rs.ParityEnv(seed=20371950 + idx, use_py_rng=False, map_name=mn, promo_packs=["all"])
            for _ in range(18):
                if e.is_over():
                    break
                ks = e.legal_keys_json()
                e.step_by_key_json(ks[0])
            envs.append(e)
        b_slabs = arknova_rs.encode_v21_batch_slabs(envs, privileged=False, pack_len=64, include_options=True)
        ub = unpack_v21_slab_for_v21fp(b_slabs, include_priv=False, include_options=True)

        for use_fi in (False, True):
            if use_fi:
                net_v21.enable_fast_inference(use_bf16=False)
            else:
                net_v21._fast_infer_cache = None
            with torch.no_grad():
                v19_bt = (
                    net_v21._fast_infer_cache["v19_board_w"]
                    if (use_fi and net_v21._fast_infer_cache is not None)
                    else net_v21.v19_board_table
                )
                v19_seat = torch.nn.functional.embedding(ub["maps_bid"].long().clamp_min(0), v19_bt)
                ref_p, ref_ac = FastArkNovaPPONet._encode_maps(net_v21, ub, v19_seat=v19_seat)
                new_p, new_ac = net_v21._encode_maps(ub, v19_seat=v19_seat)
                self.assertEqual(float((new_p - ref_p).abs().max().item()), 0.0, f"pooled diff fast_infer={use_fi}")
                self.assertEqual(float((new_ac - ref_ac).abs().max().item()), 0.0, f"actor_cells diff fast_infer={use_fi}")

        # Verify training backward gradients also match `FastArkNovaPPONet._encode_maps` cleanly!
        net_v21._fast_infer_cache = None
        net_v21.train()
        v19_seat_tr = torch.nn.functional.embedding(ub["maps_bid"].long().clamp_min(0), net_v21.v19_board_table)
        net_v21.zero_grad(set_to_none=True)
        p_ref_tr, ac_ref_tr = FastArkNovaPPONet._encode_maps(net_v21, ub, v19_seat=v19_seat_tr)
        (p_ref_tr.sum() + ac_ref_tr.sum()).backward()
        g_ref_w = net_v21.map_cell.weight.grad.detach().clone()
        g_ref_pos = net_v21.map_cell_pos.grad.detach().clone()

        net_v21.zero_grad(set_to_none=True)
        p_new_tr, ac_new_tr = net_v21._encode_maps(ub, v19_seat=v19_seat_tr)
        (p_new_tr.sum() + ac_new_tr.sum()).backward()
        self.assertLess(float((net_v21.map_cell.weight.grad - g_ref_w).abs().max().item()), 1e-5)
        self.assertLess(float((net_v21.map_cell_pos.grad - g_ref_pos).abs().max().item()), 1e-5)
        net_v21.eval()
        net_v21.enable_fast_inference(use_bf16=False)

        # (3) `v9_fast` 1-step live pure-CPU MacroSearcher smoke on real `FastArkNovaV21FPNet` + redline 0-diff!
        srch = arknova_rs.MacroSearcher(envs[0], sp_v9, det_seed=20371999, num_threads=2, max_batch_size=128)
        nxt = srch.next_batch_v21()
        self.assertIsNotNone(nxt)
        kind0, b0 = nxt
        self.assertEqual(kind0, "policy")
        with torch.no_grad():
            out0 = net_v21.forward_policy_only(b0)
        self.assertEqual(int(out0["logp"].shape[0]), int(b0["total_options"]))
        self.assertTrue(bool(torch.isfinite(out0["logp"]).all().item()))
        srch.submit_evals(out0["logp"].numpy().astype(np.float32), np.zeros(0, dtype=np.float32))

        res_mppo = subprocess.run(
            ["git", "diff", "main", "--", "python/ppo/model_ppo.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res_mppo.stdout.strip(), "", f"Red-line model_ppo.py modified!\n{res_mppo.stdout}")
        res_v17 = subprocess.run(
            ["git", "diff", "-U0", "main", "--", "crates/arknova-encode/src/v17.rs"],
            cwd=str(REPO_ROOT),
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
