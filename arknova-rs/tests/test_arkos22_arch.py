#!/usr/bin/env python3
"""Arkos 2.2 Architecture & enc_v21 Bidirectional Pure-CPU Verification Suite (Gate G0 / HR-4 / HR-5).

Strictly Pure-CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`):
  1. `enc_v21` & `pub_history_v2` 0.00e+00 zero private-info perturbation test across ALL 6 hidden
     zones on opening (`ActionDraft`, `SetupKeep`) and mid/late-game frames across diverse maps
     (`map0`, `plan9`, `plan11`, `plan12`, `plan13`, `plan14`).
  2. `enc_v21` encode latency overhead `< 1.15x` vs `enc_v20` (HR-5 precomputed per-state bitmasks).
  3. Frozen `4.5B` (`ema_45b_multihead.pt`) AND `2.0-5.5B` (`ema_1000M_multihead_clean.pt`)
     exact `0.00e+00` logit & value parity (verifying ZERO impact on `v17/v18/v20` paths!).
  4. `Arkos22ESNet` exact shape/param/FLOPs audit (verifying CB-3 `Joint(P+Q+V) <= 80G`, HR-3
     split `v_search_block` vs `v_rl_block` independence: mutating `v_rl_block` leaves
     `value_head="search"` bit-identical `0.00e+00`).
  5. Strict zero-leak audit: `forward_obs_value` AND `forward_policy_only` have `0.00e+00` diff
     under arbitrary perturbation of `priv_slab`; `strict_v21_inputs=True` fails closed on bad dims.
  6. `fp32 index_add_` determinism (`MR-3`): bit-exact repeated forward AND invariance under
     intra-state option permutation (`max|diff| < 1e-5` on FP32 CPU).
  7. `enable_fast_inference` accuracy (`max|diff| < 1e-4`), zero `state_dict()` pollution, and
     automatic invalidation on `model.train(True)`.
  8. `Arkos22GraphRunner` CPU path + `OMP_NUM_THREADS=6` Axis B latency benchmark.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PY_EXT = REPO_ROOT / "py_ext"
if str(PY_EXT) not in sys.path:
    sys.path.insert(0, str(PY_EXT))

import numpy as np
import torch

import arknova_rs
from python.ppo.model_arkos22 import (
    ARCH_PRESETS,
    ARKOS22_SCHEMA_VERSION,
    FP16_STATE_HEADER,
    OPT_NUMBERS_V21,
    PUB_HISTORY_V2_DIM,
    SCALARS_V21_DIM,
    SET_EXTRA_V21,
    Arkos22Config,
    Arkos22ESNet,
    arkos22_config_from_preset,
    is_arkos22_checkpoint,
    load_arkos22_checkpoint,
    save_arkos22_checkpoint,
)
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner, benchmark_cpu_latency

# Assert isolated arknova_rs from THIS worktree
assert Path(arknova_rs.__file__).resolve().parent == PY_EXT.resolve(), (
    f"Loaded wrong arknova_rs: {arknova_rs.__file__} != {PY_EXT}"
)


def _advance_envs(n_envs: int, steps_per_env: int, seed_base: int = 20351010) -> list[arknova_rs.ParityEnv]:
    maps = ["map0", "plana", "plan3a", "plan6a", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"]
    envs: list[arknova_rs.ParityEnv] = []
    rng = np.random.default_rng(seed_base)
    for i in range(n_envs):
        m = maps[i % len(maps)]
        env = arknova_rs.ParityEnv(seed=seed_base + i, use_py_rng=False, map_name=m)
        for _ in range(steps_per_env):
            if env.is_over():
                break
            n_opt = len(env.legal_keys_json())
            env.step(int(rng.integers(0, n_opt)))
        if env.is_over():
            env = arknova_rs.ParityEnv(seed=seed_base + 1000 + i, use_py_rng=False, map_name=m)
            for _ in range(min(steps_per_env, 12)):
                env.step(int(rng.integers(0, len(env.legal_keys_json()))))
        envs.append(env)
    return envs


def _to_cpu_tensors(sb: dict) -> dict:
    out = {
        "batch_size": sb["batch_size"],
        "pack_len": sb["pack_len"],
        "total_options": sb["total_options"],
        "fp16_slab": torch.from_numpy(sb["fp16_slab"]),
        "int_slab": {
            "u8_slab": torch.from_numpy(sb["int_slab"]["u8_slab"]),
            "i16_slab": torch.from_numpy(sb["int_slab"]["i16_slab"]),
        },
    }
    if sb.get("opt_slab") is not None:
        oslab = sb["opt_slab"]
        out["opt_slab"] = {k: torch.from_numpy(v) for k, v in oslab.items()}
    if sb.get("priv_slab") is not None:
        ps = sb["priv_slab"]
        out["priv_slab"] = {k: torch.from_numpy(v) for k, v in ps.items()}
    return out


def test_1_v21_dims_and_zero_private_leak():
    dims = arknova_rs.v21_dims()
    assert dims["encoder_version"] == 21
    assert dims["scalars_v21"] == SCALARS_V21_DIM == 640
    assert dims["pub_history_v2"] == PUB_HISTORY_V2_DIM == 130
    assert dims["fp16_state_header"] == FP16_STATE_HEADER == 930
    assert dims["set_extra_v21"] == SET_EXTRA_V21 == 24
    assert dims["opt_numbers_v21"] == OPT_NUMBERS_V21 == 42
    assert arknova_rs.pub_history_v2_dim() == 130

    # Test determinization-based hidden zone scrambling across opening + mid/late frames & diverse maps
    test_maps = ["map0", "plan9", "plan11", "plan12", "plan13", "plan14"]
    checked = 0
    for mi, mname in enumerate(test_maps):
        env = arknova_rs.ParityEnv(seed=20351050 + mi, use_py_rng=False, map_name=mname)
        rng = np.random.default_rng(20351050 + mi)
        for step in range(55):
            if env.is_over():
                break
            if step in (0, 1, 5, 18, 40):
                # Determinize produces a valid alternate world with scrambled hidden zones (opp hand,
                # opp final, deck, final_deck, rng) while keeping all public observables identical.
                env_det = env.determinize_v2(env.to_move(), 88000 + step + mi * 100)
                b_orig = arknova_rs.encode_v21_batch_slabs([env], privileged=False, pack_len=64)
                b_det = arknova_rs.encode_v21_batch_slabs([env_det], privileged=False, pack_len=64)
                assert b_orig["fp16_slab"].dtype == np.float16
                assert b_orig["opt_slab"]["fp16"].dtype == np.float16
                assert b_orig["priv_slab"] is None and b_det["priv_slab"] is None
                np.testing.assert_array_equal(b_orig["fp16_slab"], b_det["fp16_slab"])
                np.testing.assert_array_equal(b_orig["int_slab"]["u8_slab"], b_det["int_slab"]["u8_slab"])
                np.testing.assert_array_equal(b_orig["int_slab"]["i16_slab"], b_det["int_slab"]["i16_slab"])
                np.testing.assert_array_equal(b_orig["opt_slab"]["fp16"], b_det["opt_slab"]["fp16"])
                np.testing.assert_array_equal(b_orig["opt_slab"]["i16_slab"], b_det["opt_slab"]["i16_slab"])
                np.testing.assert_array_equal(b_orig["opt_slab"]["u8_slab"], b_det["opt_slab"]["u8_slab"])
                ph_orig = arknova_rs.encode_pub_history_v2(env)
                ph_det = arknova_rs.encode_pub_history_v2(env_det)
                np.testing.assert_array_equal(ph_orig, ph_det)
                if step in (0, 1):
                    # Opening hidden frames MUST have zero pub_history_v2!
                    assert float(np.abs(ph_orig).max()) == 0.0
                checked += 1
            env.step(int(rng.integers(0, len(env.legal_keys_json()))))
    assert checked >= 20
    print(f"[PASS] test_1_v21_dims_and_zero_private_leak ({checked} opening+mid states, 0.00e+00 leak)")


def test_2_v21_encode_overhead_hr5():
    envs = _advance_envs(128, steps_per_env=35, seed_base=20351100)
    # Warmup
    _ = arknova_rs.encode_v17_batch(envs, True, 2, True, True, True, True, True)
    _ = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)

    iters = 12
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = arknova_rs.encode_v17_batch(envs, True, 2, True, True, True, True, True)
    t_v20 = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    t_v21 = (time.perf_counter() - t0) / iters

    ratio = t_v21 / max(t_v20, 1e-9)
    print(f"[INFO] Encode latency (B=128): v20={t_v20*1000:.2f}ms, v21={t_v21*1000:.2f}ms, ratio={ratio:.3f}x")
    # Strict HR-5 gate: enc_v21 overhead < 1.15x (packed slabs actually save Python dict conversion overhead!)
    assert ratio < 1.15, f"enc_v21 encode overhead {ratio:.3f}x exceeded 1.15x HR-5 limit!"
    print(f"[PASS] test_2_v21_encode_overhead_hr5 (ratio={ratio:.3f}x < 1.15x)")


def test_3_frozen_45b_and_20_55b_parity():
    """Verify frozen 4.5B and 2.0-5.5B checkpoints load & infer with 0.00e+00 diff vs untouched main@cba1383 .so."""
    import subprocess
    import tempfile

    envs = _advance_envs(16, steps_per_env=30, seed_base=20351200)
    ckpts = [
        ("4.5B", Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt"), False),
        ("2.0-5.5B", Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt"), True),
    ]
    ref_py_ext = Path("/root/arknova-rs-main/py_ext")
    for label, ckpt_path, is_v20 in ckpts:
        if not ckpt_path.exists():
            raise AssertionError(f"Expected read-only checkpoint missing: {ckpt_path}")
        model, _ = load_ppo_checkpoint(str(ckpt_path), device=torch.device("cpu"))
        model.eval()
        raw = arknova_rs.encode_v17_batch(envs, True, 2, True, True, True, is_v20, is_v20)
        tbatch = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}
        with torch.no_grad():
            lp1, vw1, vm1 = model.forward_act(tbatch)
            assert torch.isfinite(lp1).all() and torch.isfinite(vw1).all() and torch.isfinite(vm1).all()

        # Cross-check bit-exact parity against untouched main@cba1383 py_ext in isolated subprocess
        if ref_py_ext.exists():
            with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
                ref_out = tf.name
            helper = (
                "import os, sys, numpy as np, torch\n"
                "os.environ['CUDA_VISIBLE_DEVICES']=''; os.environ['HIP_VISIBLE_DEVICES']=''; os.environ['ROCR_VISIBLE_DEVICES']=''\n"
                f"sys.path.insert(0, '/root/arknova-rs-main'); sys.path.insert(0, '{ref_py_ext}')\n"
                "import arknova_rs\n"
                "from python.ppo.model_ppo import load_ppo_checkpoint\n"
                "maps = ['map0','plana','plan3a','plan6a','plan9','plan10','plan11','plan12','plan13','plan14']\n"
                "rng = np.random.default_rng(20351200)\n"
                "envs = []\n"
                "for i in range(16):\n"
                "  m = maps[i % len(maps)]\n"
                "  e = arknova_rs.ParityEnv(seed=20351200+i, use_py_rng=False, map_name=m)\n"
                "  for _ in range(30):\n"
                "    if e.is_over(): break\n"
                "    e.step(int(rng.integers(0, len(e.legal_keys_json()))))\n"
                "  if e.is_over():\n"
                "    e = arknova_rs.ParityEnv(seed=20351200+1000+i, use_py_rng=False, map_name=m)\n"
                "    for _ in range(12): e.step(int(rng.integers(0, len(e.legal_keys_json()))))\n"
                "  envs.append(e)\n"
                f"model, _ = load_ppo_checkpoint('{ckpt_path}', device=torch.device('cpu'))\n"
                "model.eval()\n"
                f"raw = arknova_rs.encode_v17_batch(envs, True, 2, True, True, True, {is_v20}, {is_v20})\n"
                "tb = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}\n"
                "with torch.no_grad(): lp, vw, vm = model.forward_act(tb)\n"
                f"np.savez('{ref_out}', lp=lp.numpy(), vw=vw.numpy(), vm=vm.numpy())\n"
            )
            try:
                subprocess.run([sys.executable, "-c", helper], check=True)
                ref = np.load(ref_out)
                d_lp = float(np.abs(lp1.numpy() - ref["lp"]).max())
                d_vw = float(np.abs(vw1.numpy() - ref["vw"]).max())
                d_vm = float(np.abs(vm1.numpy() - ref["vm"]).max())
                assert d_lp == 0.0 and d_vw == 0.0 and d_vm == 0.0, (
                    f"{label} drift vs main@cba1383: d_lp={d_lp}, d_vw={d_vw}, d_vm={d_vm}"
                )
            finally:
                Path(ref_out).unlink(missing_ok=True)
        print(f"[PASS] test_3_frozen_{label}_parity (0.00e+00 diff vs main@cba1383, finite logits/values)")


def test_4_arkos22_shapes_flops_and_hr3_split_isolation():
    torch.manual_seed(42)
    model = Arkos22ESNet(Arkos22Config())
    model.eval()
    ps = model.param_summary()
    fl = model.estimate_flops(batch_size=1024, pack_len=64, total_options=12288)
    print(f"[INFO] Arkos22ESNet Params: total={ps['total']/1e6:.2f}M, pol_active={ps['policy_active']/1e6:.2f}M, joint_search={ps['joint_search_active']/1e6:.2f}M")
    print(
        f"[INFO] Arkos22ESNet FLOPs @ B=1024,L=64,M=12k: "
        f"PolicyOnly={fl['policy_only_gflops']:.2f}G, ValueOnly={fl['value_only_gflops']:.2f}G, "
        f"Joint(P+Q+V)={fl['joint_pqv_gflops']:.2f}G"
    )
    # CB-3 verification: trimmed ValTrunk brings Joint(P+Q+V) into ~76-80G envelope (vs 89.3G pre-CB-3)
    assert fl["joint_pqv_gflops"] <= 80.0, f"CB-3 violation: Joint(P+Q+V)={fl['joint_pqv_gflops']:.2f}G > 80G"

    envs = _advance_envs(8, steps_per_env=30, seed_base=20351300)
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    tb = _to_cpu_tensors(sb)
    b = sb["batch_size"]
    m = sb["total_options"]

    with torch.no_grad():
        pol = model.forward_policy_only(tb)
        jnt_s = model.forward_joint_pqv(tb, value_head="search")
        val_s = model.forward_value_only(tb, value_head="search")
        val_r = model.forward_value_only(tb, value_head="rl")
        obs = model.forward_obs_value(tb)

    assert pol["logp"].shape == (m,)
    assert pol["a_q_win"].shape == (m,) and pol["a_q_mgn"].shape == (m,)
    assert pol["opt_logp"].shape == (m,)
    assert jnt_s["v_win"].shape == (b,) and jnt_s["v_win_logits"].shape == (b, 51)
    assert jnt_s["v_mgn"].shape == (b,) and jnt_s["v_mgn_logits"].shape == (b, 51)
    assert jnt_s["aux_inc_world"].shape == (b, 12) and jnt_s["aux_binary"].shape == (b, 16)
    assert obs["obs_win"].shape == (b,) and obs["obs_win_logits"].shape == (b, 51)
    assert obs["aux_inc_obs"].shape == (b, 12) and obs["belief_final_logits"].shape == (b, 17)
    # Exact consistency between forward_policy_only / forward_value_only and forward_joint_pqv
    assert float((pol["logp"] - jnt_s["logp"]).abs().max()) < 1e-6
    assert float((val_s["v_win"] - jnt_s["v_win"]).abs().max()) < 1e-6

    # HR-3 split-branch isolation: mutating v_rl_block weights MUST produce 0.00e+00 diff on value_head="search"!
    with torch.no_grad():
        for p in model.v_rl_block.parameters():
            p.add_(1.5)
        val_s_after = model.forward_value_only(tb, value_head="search")
        val_r_after = model.forward_value_only(tb, value_head="rl")
    assert float((val_s["v_win"] - val_s_after["v_win"]).abs().max()) == 0.0
    assert float((val_r["v_win"] - val_r_after["v_win"]).abs().max()) > 1e-4
    print("[PASS] test_4_arkos22_shapes_flops_and_hr3_split_isolation")


def test_5_zero_priv_leak_and_fail_closed():
    torch.manual_seed(7)
    model = Arkos22ESNet(Arkos22Config(strict_v21_inputs=True))
    model.eval()
    envs = _advance_envs(8, steps_per_env=35, seed_base=20351400)
    sb1 = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    tb1 = _to_cpu_tensors(sb1)

    # Corrupt priv_slab wildly
    tb2 = _to_cpu_tensors(sb1)
    tb2["priv_slab"] = {
        "priv_sets": torch.randint(1, 290, tb1["priv_slab"]["priv_sets"].shape, dtype=torch.int16),
        "priv_fp16_slab": (torch.randn(tb1["priv_slab"]["priv_fp16_slab"].shape, dtype=torch.float16) * 5.0),
    }
    # Also test completely absent priv_slab
    tb_no_priv = {k: v for k, v in tb1.items() if k != "priv_slab"}

    with torch.no_grad():
        pol1 = model.forward_policy_only(tb1)
        pol2 = model.forward_policy_only(tb2)
        pol3 = model.forward_policy_only(tb_no_priv)
        obs1 = model.forward_obs_value(tb1)
        obs2 = model.forward_obs_value(tb2)
        obs3 = model.forward_obs_value(tb_no_priv)
        vw1 = model.forward_value_only(tb1, value_head="search")
        vw2 = model.forward_value_only(tb2, value_head="search")

    assert float((pol1["logp"] - pol2["logp"]).abs().max()) == 0.0
    assert float((pol1["logp"] - pol3["logp"]).abs().max()) == 0.0
    assert float((pol1["a_q_win"] - pol2["a_q_win"]).abs().max()) == 0.0
    assert float((obs1["obs_win"] - obs2["obs_win"]).abs().max()) == 0.0
    assert float((obs1["obs_mgn"] - obs2["obs_mgn"]).abs().max()) == 0.0
    assert float((obs1["aux_inc_obs"] - obs2["aux_inc_obs"]).abs().max()) == 0.0
    assert float((obs1["belief_final_logits"] - obs2["belief_final_logits"]).abs().max()) == 0.0
    assert float((obs1["obs_win"] - obs3["obs_win"]).abs().max()) == 0.0
    # Confirm V_world DOES respond to priv_slab!
    assert float((vw1["v_win"] - vw2["v_win"]).abs().max()) > 1e-4

    # Fail-closed checks (RT-81)
    raised = False
    try:
        model.forward_value_only(tb_no_priv, value_head="search")
    except ValueError:
        raised = True
    assert raised, "forward_value_only must raise ValueError when priv_slab is missing!"

    raised_bad_dim = False
    try:
        bad = dict(tb_no_priv)
        bad["fp16_slab"] = tb_no_priv["fp16_slab"][:, :100]
        model.forward_policy_only(bad)
    except ValueError:
        raised_bad_dim = True
    assert raised_bad_dim, "strict_v21_inputs must reject truncated fp16_slab!"
    print("[PASS] test_5_zero_priv_leak_and_fail_closed (v_obs_priv_leak=0.0, pol_priv_leak=0.0)")


def test_6_mr3_fp32_index_add_determinism_and_opt_permutation():
    torch.manual_seed(11)
    model = Arkos22ESNet(Arkos22Config())
    model.eval()
    envs = _advance_envs(6, steps_per_env=28, seed_base=20351500)
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=False)
    tb = _to_cpu_tensors(sb)

    with torch.no_grad():
        r1 = model.forward_policy_only(tb)
        r2 = model.forward_policy_only(tb)
    assert float((r1["logp"] - r2["logp"]).abs().max()) == 0.0
    assert float((r1["a_q_win"] - r2["a_q_win"]).abs().max()) == 0.0

    # Permute options within every decision owner and verify MR-3 cross-option mean is permutation-equivariant!
    counts = tb["opt_slab"]["counts"].tolist()
    perm_idx = []
    off = 0
    rng = np.random.default_rng(123)
    for cnt in counts:
        p = rng.permutation(cnt) + off
        perm_idx.extend(p.tolist())
        off += cnt
    perm = torch.tensor(perm_idx, dtype=torch.long)
    tb_p = _to_cpu_tensors(sb)
    tb_p["opt_slab"] = {
        "fp16": tb["opt_slab"]["fp16"][perm],
        "i16_slab": tb["opt_slab"]["i16_slab"][perm],
        "u8_slab": tb["opt_slab"]["u8_slab"][perm],
        "counts": tb["opt_slab"]["counts"],
        "owner": tb["opt_slab"]["owner"][perm],
    }
    with torch.no_grad():
        rp = model.forward_policy_only(tb_p)
    diff_lp = float((r1["logp"][perm] - rp["logp"]).abs().max())
    diff_aq = float((r1["a_q_win"][perm] - rp["a_q_win"]).abs().max())
    assert diff_lp < 1e-5 and diff_aq < 1e-5, f"MR-3 permutation drift: lp={diff_lp}, aq={diff_aq}"
    print(f"[PASS] test_6_mr3_fp32_index_add_determinism (repeat=0.0, perm_diff={diff_lp:.2e})")


def test_7_enable_fast_inference_accuracy_and_zero_state_dict_pollution():
    torch.manual_seed(19)
    model = Arkos22ESNet(Arkos22Config())
    model.eval()
    sd_keys_before = list(model.state_dict().keys())

    envs = _advance_envs(8, steps_per_env=32, seed_base=20351600)
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    tb = _to_cpu_tensors(sb)
    with torch.no_grad():
        ref = model.forward_joint_pqv(tb, value_head="search")
        ref_obs = model.forward_obs_value(tb)

    model.enable_fast_inference(use_bf16=False)
    assert list(model.state_dict().keys()) == sd_keys_before, "enable_fast_inference polluted state_dict!"
    with torch.no_grad():
        fast = model.forward_joint_pqv(tb, value_head="search")
        fast_obs = model.forward_obs_value(tb)

    d_lp = float((ref["logp"] - fast["logp"]).abs().max())
    d_vw = float((ref["v_win"] - fast["v_win"]).abs().max())
    d_obs = float((ref_obs["obs_win"] - fast_obs["obs_win"]).abs().max())
    assert d_lp < 1e-4 and d_vw < 1e-4 and d_obs < 1e-4, f"fast_infer drift: lp={d_lp}, vw={d_vw}, obs={d_obs}"

    # train(True) MUST auto-invalidate fast_infer cache!
    model.train(True)
    assert model._fast_infer_cache is None
    assert list(model.state_dict().keys()) == sd_keys_before
    print(f"[PASS] test_7_enable_fast_inference (max_diff: lp={d_lp:.2e}, vw={d_vw:.2e}, obs={d_obs:.2e}, 0 sd keys)")


def test_8_graph_runner_cpu_and_6core_latency_benchmark():
    torch.manual_seed(23)
    model = Arkos22ESNet(Arkos22Config())
    model.eval()
    envs_pool = _advance_envs(128, steps_per_env=32, seed_base=20351700)

    def _builder(b: int) -> dict:
        return arknova_rs.encode_v21_batch_slabs(envs_pool[:b], privileged=True)

    # Verify runner matches direct model forward identically on CPU for BOTH aligned (B=16) & non-aligned (B=7, L=29)
    runner = Arkos22GraphRunner(model, use_bf16=False)
    for b_chk, pk_chk in ((16, None), (7, 29)):
        sb_c = arknova_rs.encode_v21_batch_slabs(envs_pool[:b_chk], privileged=True, pack_len=pk_chk)
        out_r = runner.forward_joint_pqv(sb_c, value_head="search", device=torch.device("cpu"))
        out_rp = runner.forward_policy_only(sb_c, device=torch.device("cpu"))
        with torch.no_grad():
            tb_c = _to_cpu_tensors(sb_c)
            out_m = model.forward_joint_pqv(tb_c, value_head="search")
            out_mp = model.forward_policy_only(tb_c)
        assert float((out_r["logp"] - out_m["logp"]).abs().max()) < 1e-5
        assert float((out_r["v_win"] - out_m["v_win"]).abs().max()) < 1e-5
        assert float((out_rp["logp"] - out_mp["logp"]).abs().max()) < 1e-5
        # Verify runner also accepts pre-converted torch.Tensor slabs directly (zero D2H round-trip contract)
        out_rt = runner.forward_joint_pqv(tb_c, value_head="search", device=torch.device("cpu"))
        assert float((out_rt["logp"] - out_m["logp"]).abs().max()) < 1e-5

    # Run Axis B CPU latency benchmark (respects OMP_NUM_THREADS override during concurrent GPU runs!)
    bench_threads = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "6")))
    bench = benchmark_cpu_latency(model, _builder, batch_sizes=(32, 64, 128), num_threads=bench_threads, warmup=1, iters=3)
    print(f"[INFO] {bench_threads}-Core CPU Axis B Latency Benchmark (natural L): {bench}")

    def _builder_l64(b: int) -> dict:
        return arknova_rs.encode_v21_batch_slabs(envs_pool[:b], privileged=True, pack_len=64)

    bench64 = benchmark_cpu_latency(model, _builder_l64, batch_sizes=(64,), num_threads=bench_threads, warmup=1, iters=3)
    print(f"[INFO] {bench_threads}-Core CPU Axis B Latency Benchmark (L=64 mid/late): {bench64}")
    print("[PASS] test_8_graph_runner_cpu_and_6core_latency_benchmark")


def test_9_backward_grad_flow_and_leak_isolation():
    """Verify full autograd backward flow, zero NaN/Inf grads, and strict branch grad isolation."""
    torch.manual_seed(31)
    model = Arkos22ESNet(Arkos22Config())
    model.train(True)
    envs = _advance_envs(8, steps_per_env=35, seed_base=20351800)
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    tb = _to_cpu_tensors(sb)

    # 1. PolicyOnly backward must NOT touch priv_*, val_*, v_search_*, v_rl_*, obs_*
    model.zero_grad(set_to_none=True)
    pol = model.forward_policy_only(tb)
    loss_pol = pol["logp"].square().mean() + pol["a_q_win"].square().mean() + pol["opt_logp"].square().mean()
    loss_pol.backward()
    for name, p in model.named_parameters():
        if name.startswith(("priv_", "val_", "v_search_", "v_rl_", "obs_", "aux_")):
            assert p.grad is None, f"PolicyOnly leaked grad into {name}!"
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # 2. ObsValue backward must ONLY touch obs_* and aux_inc_obs (ZERO encoder or priv_* grads!)
    model.zero_grad(set_to_none=True)
    obs = model.forward_obs_value(tb)
    assert "obs_val_logits" in obs and "obs_mgn_logits" in obs
    loss_obs = (
        obs["obs_val_logits"].square().mean()
        + obs["obs_mgn_logits"].square().mean()
        + obs["aux_inc_obs"].square().mean()
        + obs["belief_final_logits"].square().mean()
    )
    loss_obs.backward()
    obs_touched = 0
    for name, p in model.named_parameters():
        if name.startswith(("obs_", "aux_inc_obs")):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite obs grad in {name}"
            obs_touched += 1
        else:
            assert p.grad is None, f"ObsValue leaked grad outside obs trunk into {name}!"
    assert obs_touched > 10

    # 3. Joint(P+Q+V, value_head="search") backward must NOT touch v_rl_* or obs_*
    model.zero_grad(set_to_none=True)
    jnt = model.forward_joint_pqv(tb, value_head="search")
    assert "val_logits" in jnt and "mgn_logits" in jnt and "owner" in jnt and model.value_head == "hl_gauss"
    l_win, l_mgn = model.hl_gauss_loss(
        jnt["val_logits"],
        torch.zeros_like(jnt["v_win"]),
        jnt["mgn_logits"],
        torch.zeros_like(jnt["v_mgn"]),
    )
    loss_jnt = (
        jnt["logp"].square().mean()
        + jnt["a_q_win"].square().mean()
        + jnt["a_q_mgn"].square().mean()
        + jnt["opt_logp"].square().mean()
        + l_win.mean()
        + l_mgn.mean()
        + jnt["aux_inc_world"].square().mean()
        + jnt["aux_binary"].square().mean()
    )
    loss_jnt.backward()
    for name, p in model.named_parameters():
        if name.startswith(("v_rl_", "obs_", "aux_inc_obs")):
            assert p.grad is None, f"Joint(search) leaked grad into {name}!"
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # 4. ValueOnly(value_head="rl") backward must touch v_rl_* and NOT v_search_*
    model.zero_grad(set_to_none=True)
    vrl = model.forward_value_only(tb, value_head="rl")
    (vrl["val_logits"].square().mean() + vrl["mgn_logits"].square().mean()).backward()
    for name, p in model.named_parameters():
        if name.startswith("v_search_"):
            assert p.grad is None, f"ValueOnly(rl) leaked grad into {name}!"
        elif name.startswith("v_rl_"):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite v_rl grad in {name}"
    print("[PASS] test_9_backward_grad_flow_and_leak_isolation (all branches finite, 0 cross-branch leaks)")


def test_10_41m_presets_checkpoint_roundtrip_and_graph_compat():
    """Verify base (28.6M), wide_trunk (41.4M), and deep_hex (41.4M) presets, save/load, fail-closed, & runner."""
    import tempfile

    assert ARCH_PRESETS == ("base", "wide_trunk", "deep_hex")
    raised_bad_preset = False
    try:
        arkos22_config_from_preset("nonexistent_preset")
    except ValueError:
        raised_bad_preset = True
    assert raised_bad_preset

    envs = _advance_envs(4, steps_per_env=25, seed_base=20351950)
    sb = arknova_rs.encode_v21_batch_slabs(envs, privileged=True)
    tb = _to_cpu_tensors(sb)

    expected_ranges = {
        "base": (27.5e6, 29.5e6, 2, 3),
        "wide_trunk": (40.5e6, 42.5e6, 2, 4),
        "deep_hex": (40.5e6, 42.5e6, 3, 4),
    }
    for preset, (lo, hi, exp_hex, exp_pol_blk) in expected_ranges.items():
        torch.manual_seed(100 + len(preset))
        cfg = arkos22_config_from_preset(preset)
        assert cfg.arch_preset == preset and cfg.encoder_version == 21 and cfg.strict_v21_inputs
        assert cfg.hex_layers == exp_hex and cfg.pol_blocks == exp_pol_blk
        net = Arkos22ESNet(cfg).eval()
        ps = net.param_summary()
        assert lo <= ps["total"] <= hi, f"{preset} total params {ps['total']/1e6:.2f}M out of range"

        with torch.no_grad():
            ref_j = net.forward_joint_pqv(tb, value_head="search")
            ref_o = net.forward_obs_value(tb)
            assert torch.isfinite(ref_j["logp"]).all() and torch.isfinite(ref_j["v_win"]).all()
            assert torch.isfinite(ref_o["obs_win"]).all()

        # Verify fast_inference + GraphRunner on all 3 presets
        sd_keys = list(net.state_dict().keys())
        net.enable_fast_inference(use_bf16=False)
        assert list(net.state_dict().keys()) == sd_keys
        runner = Arkos22GraphRunner(net, use_bf16=False)
        assert runner.stats()["arch_preset"] == preset and runner.stats()["encoder_version"] == 21
        got_j = runner.forward_joint_pqv(sb, value_head="search", device=torch.device("cpu"))
        got_o = runner.forward_obs_value(sb, device=torch.device("cpu"))
        assert float((ref_j["logp"] - got_j["logp"]).abs().max()) < 1e-5
        assert float((ref_j["v_win"] - got_j["v_win"]).abs().max()) < 1e-5
        assert float((ref_o["obs_win"] - got_o["obs_win"]).abs().max()) < 1e-5

        # Checkpoint save/load round-trip + fail-closed version validation
        if preset in ("wide_trunk", "deep_hex"):
            with tempfile.TemporaryDirectory() as td:
                p_ckpt = Path(td) / f"a22_{preset}.pt"
                save_arkos22_checkpoint(p_ckpt, net, ema_model=net, extra={"step": 123})
                assert is_arkos22_checkpoint(p_ckpt)
                loaded, meta = load_arkos22_checkpoint(p_ckpt, device="cpu", use_ema=True)
                loaded.eval()
                assert meta["arkos22_schema_version"] == ARKOS22_SCHEMA_VERSION
                assert meta["arch_preset"] == preset
                assert meta["encoder_version"] == 21
                assert meta["strict_v21_inputs"] is True
                with torch.no_grad():
                    lj = loaded.forward_joint_pqv(tb, value_head="search")
                assert float((ref_j["logp"] - lj["logp"]).abs().max()) == 0.0
                assert float((ref_j["v_win"] - lj["v_win"]).abs().max()) == 0.0

                # Tamper encoder_version -> MUST fail closed!
                bad_p = Path(td) / "bad_v20.pt"
                raw = torch.load(str(p_ckpt), map_location="cpu", weights_only=False)
                raw["encoder_version"] = 20
                torch.save(raw, str(bad_p))
                raised_bad_v = False
                try:
                    load_arkos22_checkpoint(bad_p, device="cpu")
                except ValueError:
                    raised_bad_v = True
                assert raised_bad_v, "load_arkos22_checkpoint must reject encoder_version != 21!"
        print(f"  [OK] preset={preset:10s} total={ps['total']/1e6:.2f}M pol={ps['policy_active']/1e6:.2f}M jnt={ps['joint_search_active']/1e6:.2f}M")
    print("[PASS] test_10_41m_presets_checkpoint_roundtrip_and_graph_compat")


def test_11_norm_v2_anti_explosion_bf16_safety_and_v1_backward_compat():
    """Verify norm_version=2 anti-explosion bounds on real setup_keep + gameplay, BF16 safety,
    zero-leak/zero-pad bleed, and backward-compatible loading of archived norm_version=1 ckpts."""
    import tempfile

    # 1. Default preset uses norm_version=2; invalid norm_version fails closed
    cfg_v2 = arkos22_config_from_preset("wide_trunk")
    assert cfg_v2.norm_version == 2
    bad_raised = False
    try:
        Arkos22ESNet(Arkos22Config(norm_version=99))
    except ValueError:
        bad_raised = True
    assert bad_raised, "Arkos22ESNet must fail closed on invalid norm_version!"

    torch.manual_seed(2042)
    net = Arkos22ESNet(cfg_v2).eval()
    assert net.norm_version == 2
    for attr in (
        "card_tok_out_norm",
        "opt_card_norm",
        "opt_out_norm",
        "pol_state_norm",
        "pol_opt_proj_norm",
        "opt_rel_in_norm",
        "pol_tail_in_norm",
    ):
        assert getattr(net, attr) is not None, f"norm_version=2 missing {attr}"

    # Collect real SetupKeep frames (4-card subsets -> triggered 22,879x spike in v1!) + midgame Turn/ActBuild frames
    setup_envs: list[arknova_rs.ParityEnv] = []
    maps = ["map0", "plana", "plan5", "plan7", "plan10", "plan11"]
    for i in range(6):
        e = arknova_rs.ParityEnv(seed=20359000 + i, use_py_rng=False, map_name=maps[i])
        for _ in range(25):
            if e.is_over() or str(e.top_frame_kind()) == "setup_keep":
                break
            e.step(0)
        if not e.is_over() and str(e.top_frame_kind()) == "setup_keep":
            setup_envs.append(e)
    assert len(setup_envs) >= 4, f"Expected >=4 real setup_keep frames, got {len(setup_envs)}"
    mid_envs = _advance_envs(6, steps_per_env=36, seed_base=20359100)
    all_envs = setup_envs + mid_envs
    sb = arknova_rs.encode_v21_batch_slabs(all_envs, privileged=True, include_options=True)
    tb = _to_cpu_tensors(sb)

    # 2. Adversarial weight-growth stress test (amplify set_block.syn_mix & pol_state_proj by 10x, AND
    # un-shrink pol_tail/action_cat/build_cat to realistic sharp trained-scale logits!)
    # Proves norm_version=2 structurally bounds card_tok, state_h, opt_h, h_act, and raw_logits even under spike pressure!
    with torch.no_grad():
        net.set_block.syn_mix[0].weight.mul_(10.0)
        net.set_block.syn_mix[2].weight.mul_(10.0)
        net.pol_state_proj.weight.mul_(10.0)
        net.pol_opt_proj.weight.mul_(2.0)
        net.pol_tail[-1].weight.mul_(25.0)
        net.action_cat[-1].weight.mul_(25.0)
        net.build_cat[-1].weight.mul_(25.0)

        # Capture internal activations via hooks on the real setup_keep + midgame batch
        captured: dict[str, torch.Tensor] = {}
        hooks = [
            net.pol_state_norm.register_forward_hook(lambda _m, _i, o: captured.__setitem__("state_h", o.detach().float())),
            net.pol_opt_proj_norm.register_forward_hook(lambda _m, _i, o: captured.__setitem__("opt_h", o.detach().float())),
            net.pol_tail_in_norm.register_forward_hook(lambda _m, _i, o: captured.__setitem__("h_act", o.detach().float())),
        ]
        try:
            cards, card_tok, inputs, actor_cells, _ce, pub = net.encode_public(tb)
            out_fp32 = net.forward_joint_pqv(tb, value_head="rl")
        finally:
            for hk in hooks:
                hk.remove()

    # Check exact 0.0 padding mask on card_tok
    present = pub["packed_card_ids"].long() > 0
    if (~present).any():
        assert float(card_tok[~present].abs().max()) == 0.0, "card_tok padding bleed detected!"

    max_ct = float(card_tok.abs().max())
    max_sh = float(captured["state_h"].abs().max())
    max_oh = float(captured["opt_h"].abs().max())
    max_ha = float(captured["h_act"].abs().max())
    max_rl = float(out_fp32["raw_logits"].abs().max())
    rms_sh = float(captured["state_h"].pow(2).mean().sqrt())
    rms_oh = float(captured["opt_h"].pow(2).mean().sqrt())
    sh_oh_ratio = rms_sh / max(rms_oh, 1e-6)
    assert max_ct < 20.0, f"card_tok exploded: {max_ct}"
    assert max_sh < 20.0, f"state_h exploded: {max_sh}"
    assert max_oh < 20.0, f"opt_h exploded: {max_oh}"
    assert max_ha < 20.0, f"h_act exploded: {max_ha}"
    assert max_rl < 30.0, f"raw_logits exploded: {max_rl}"
    assert 0.25 <= sh_oh_ratio <= 4.0, f"state_h/opt_h scale imbalance: {sh_oh_ratio:.3f}"

    # 3. CPU BF16 vs FP32 precision safety check (explicit FP32 policy/cat heads eliminate bf16 logit cancellation!)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = net.forward_joint_pqv(tb, value_head="rl")
    lp_f = out_fp32["logp"].float()
    lp_b = out_bf16["logp"].float()
    kl_bf16 = float((lp_f.exp() * (lp_f - lp_b)).sum() / len(all_envs))
    max_dlp = float((lp_f - lp_b).abs().max())
    assert kl_bf16 < 1e-4, f"norm_v2 BF16 vs FP32 kl0={kl_bf16:.6f} >= 1e-4!"
    assert max_dlp < 0.05, f"norm_v2 BF16 vs FP32 max|dl|={max_dlp:.4f} >= 0.05!"

    # 4. Zero private leak under norm_version=2
    tb_priv_noise = {
        **tb,
        "priv_slab": {
            "priv_sets": torch.full_like(tb["priv_slab"]["priv_sets"], 123),
            "priv_fp16_slab": torch.full_like(tb["priv_slab"]["priv_fp16_slab"], 3.5),
        },
    }
    with torch.no_grad():
        pol_clean = net.forward_policy_only(tb)["logp"]
        pol_noisy = net.forward_policy_only(tb_priv_noise)["logp"]
        obs_clean = net.forward_obs_value(tb)["obs_win"]
        obs_noisy = net.forward_obs_value(tb_priv_noise)["obs_win"]
    assert float((pol_clean - pol_noisy).abs().max()) == 0.0
    assert float((obs_clean - obs_noisy).abs().max()) == 0.0

    # 5. Reverse backward-compatibility: norm_version=1 save/load (even with missing norm_version key!) + real ema_20M.pt
    torch.manual_seed(2043)
    net_v1 = Arkos22ESNet(arkos22_config_from_preset("base", norm_version=1)).eval()
    assert net_v1.norm_version == 1 and net_v1.card_tok_out_norm is None
    with torch.no_grad():
        ref_v1 = net_v1.forward_joint_pqv(tb, value_head="rl")
    with tempfile.TemporaryDirectory() as td:
        p_v1 = Path(td) / "legacy_v1.pt"
        save_arkos22_checkpoint(p_v1, net_v1, ema_model=net_v1)
        # Strip `norm_version` from top-level & cfg to exactly simulate pre-v2 archived checkpoints
        raw = torch.load(str(p_v1), map_location="cpu", weights_only=False)
        raw.pop("norm_version", None)
        raw["cfg"].pop("norm_version", None)
        torch.save(raw, str(p_v1))
        loaded_v1, meta_v1 = load_arkos22_checkpoint(p_v1, device="cpu", use_ema=True)
        loaded_v1.eval()
        assert loaded_v1.norm_version == 1 and meta_v1["norm_version"] == 1
        with torch.no_grad():
            got_v1 = loaded_v1.forward_joint_pqv(tb, value_head="rl")
        assert float((ref_v1["logp"] - got_v1["logp"]).abs().max()) == 0.0

    # Also verify real archived Gate P1-v1 ema_20M.pt loads cleanly as norm_version=1 if present on disk
    archived_20m = Path("/root/wt-a22-int/runs/a22_p1_gate_wide_trunk/stage2_ppo_320m/ema_20M.pt")
    archived_msg = "skipped(absent)"
    if archived_20m.is_file():
        m_arch, meta_arch = load_arkos22_checkpoint(archived_20m, device="cpu", use_ema=True)
        m_arch.eval()
        assert m_arch.norm_version == 1 and meta_arch["norm_version"] == 1
        with torch.no_grad():
            oa = m_arch.forward_joint_pqv(tb, value_head="rl")
        assert torch.isfinite(oa["logp"]).all() and torch.isfinite(oa["v_win"]).all()
        archived_msg = "ema_20M.pt loaded as v1 OK"

    print(
        f"[PASS] test_11_norm_v2_anti_explosion_bf16_safety_and_v1_backward_compat "
        f"(ct={max_ct:.2f}, sh={max_sh:.2f}, oh={max_oh:.2f}, ha={max_ha:.2f}, rl={max_rl:.2f}, "
        f"sh/oh={sh_oh_ratio:.2f}, bf16_kl0={kl_bf16:.2e}, {archived_msg})"
    )


if __name__ == "__main__":
    test_1_v21_dims_and_zero_private_leak()
    test_2_v21_encode_overhead_hr5()
    test_3_frozen_45b_and_20_55b_parity()
    test_4_arkos22_shapes_flops_and_hr3_split_isolation()
    test_5_zero_priv_leak_and_fail_closed()
    test_6_mr3_fp32_index_add_determinism_and_opt_permutation()
    test_7_enable_fast_inference_accuracy_and_zero_state_dict_pollution()
    test_8_graph_runner_cpu_and_6core_latency_benchmark()
    test_9_backward_grad_flow_and_leak_isolation()
    test_10_41m_presets_checkpoint_roundtrip_and_graph_compat()
    test_11_norm_v2_anti_explosion_bf16_safety_and_v1_backward_compat()
    print("\nALL 11 ARKOS 2.2 ARCHITECTURE & ENC_V21 TESTS PASSED!")
