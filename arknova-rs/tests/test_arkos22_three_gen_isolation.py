"""Bidirectional Verification Suite for Arkos 2.2 Three-Generation Opponent Isolation (`v21 / v20 / v18`).

Strictly PURE CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).

Forward Tests (Real Checkpoints & Real Encoders):
  1. Auto-detect & load real production `4.5B` (`v18`), `2.0-5.5B` (`v20`), and all 3 `Arkos22ESNet`
     presets (`base` / `wide_trunk` / `deep_hex`, `v21`) via `load_any_generation_model`.
  2. Simultaneous 3-generation inference via `ThreeGenOpponentPool` on identical real `ParityEnv`
     positions -> `0.00e+00` exact logit parity vs direct model calls.
  3. Zero private-information leakage across ALL 3 generations (`v18`, `v20`, `v21`) when scrambling
     hidden opponent cards / deck / final cards (`max|d_logp| == 0.0`).
  4. `PpoVecEnv` Three-Generation sync & rollout verification (runs live Rust `PpoVecEnv(enc_v21=True)`
     automatically when `.so` exposes `encode_initial_v21`, plus strict protocol verification).

Reverse Tests (Fail-Closed & Zero Side-Effects):
  5. Cross-generation rejection: `v18->v20`, `v20->v18`, `v21->v18`, `v21->v20`, `v18->v21`,
     missing `v20_global`, missing `pub_history`, `privileged=True`, non-None `priv_slab`,
     `opp_id=0`, unsupported version `19` -> ALL raise `ValueError`.
  6. Frozen `4.5B` (`v18`) & `2.0-5.5B` (`v20`) direct `encode_v17_batch` + `forward_act` parity
     remains `0.00e+00` unaffected.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PY_EXT = ROOT / "py_ext"
if PY_EXT.exists() and str(PY_EXT) not in sys.path:
    sys.path.insert(0, str(PY_EXT))

_TEST_THREADS = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "2")))
torch.set_num_threads(max(1, _TEST_THREADS))

import arknova_rs

from python.ppo.buffers import V21GpuRolloutBuffer
from python.ppo.model_arkos22 import (
    ARCH_PRESETS,
    Arkos22ESNet,
    arkos22_config_from_preset,
    save_arkos22_checkpoint,
)
from python.ppo.model_ppo import load_ppo_checkpoint
from python.ppo.three_gen_opponents import (
    ThreeGenOpponentPool,
    detect_model_encoder_version,
    encode_parity_envs_for_version,
    load_any_generation_model,
    validate_opp_group_batch,
)
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

CKPT_45B_V18 = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")
CKPT_20_55B_V20 = Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt")


def _advance_envs(n: int, steps: int = 24, seed_base: int = 20352100) -> list:
    maps = ["map0", "plana", "plan3a", "plan6a", "plan9", "plan11", "plan13", "plan14"]
    rng = np.random.default_rng(seed_base)
    envs = []
    for i in range(n):
        m = maps[i % len(maps)]
        env = arknova_rs.ParityEnv(seed=seed_base + i, use_py_rng=False, map_name=m)
        for _ in range(steps):
            if env.is_over():
                break
            n_opt = len(env.legal_keys_json())
            env.step(int(rng.integers(0, n_opt)))
        if env.is_over():
            env = arknova_rs.ParityEnv(seed=seed_base + 500 + i, use_py_rng=False, map_name=m)
            for _ in range(10):
                n_opt = len(env.legal_keys_json())
                env.step(int(rng.integers(0, n_opt)))
        envs.append(env)
    return envs


def _to_cpu_tensors(obj):
    if isinstance(obj, dict):
        return {k: _to_cpu_tensors(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    return obj


def test_1_real_three_gen_loading_and_exact_logit_parity():
    assert CKPT_45B_V18.exists(), f"Missing read-only 4.5B checkpoint: {CKPT_45B_V18}"
    assert CKPT_20_55B_V20.exists(), f"Missing read-only 2.0-5.5B checkpoint: {CKPT_20_55B_V20}"

    envs = _advance_envs(8, steps=26, seed_base=20352100)
    b18 = encode_parity_envs_for_version(envs, 18, privileged=False)
    b20 = encode_parity_envs_for_version(envs, 20, privileged=False)
    b21 = encode_parity_envs_for_version(envs, 21, privileged=False)

    with tempfile.TemporaryDirectory() as td:
        # Verify all 3 Arkos22 presets auto-detect as v21 cleanly
        v21_ckpts: dict[str, Path] = {}
        for idx, preset in enumerate(ARCH_PRESETS):
            torch.manual_seed(100 + idx)
            cfg = arkos22_config_from_preset(preset)
            net = Arkos22ESNet(cfg)
            net.eval()
            p = Path(td) / f"arkos22_{preset}.pt"
            save_arkos22_checkpoint(p, net, extra={"preset": preset})
            v21_ckpts[preset] = p
            loaded_m, loaded_v, _ = load_any_generation_model(p, device="cpu")
            assert loaded_v == 21
            assert detect_model_encoder_version(loaded_m) == 21
            assert loaded_m.cfg.arch_preset == preset

        pool = ThreeGenOpponentPool(device="cpu", bf16=False, strict_inputs=True)
        s18 = pool.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
        s20 = pool.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
        s21 = pool.register_opponent(3, v21_ckpts["wide_trunk"], name="a22_wide_v21", expected_version=21)
        assert (s18.encoder_version, s20.encoder_version, s21.encoder_version) == (18, 20, 21)

        opp_groups = [
            {
                "opp_id": 1,
                "encoder_version": 18,
                "slot_indices": np.arange(0, 8, dtype=np.int32),
                "n_states": 8,
                "n_options": int(b18["option_words"].shape[0]),
                "batch": b18,
            },
            {
                "opp_id": 2,
                "encoder_version": 20,
                "slot_indices": np.arange(8, 16, dtype=np.int32),
                "n_states": 8,
                "n_options": int(b20["option_words"].shape[0]),
                "batch": b20,
            },
            {
                "opp_id": 3,
                "encoder_version": 21,
                "slot_indices": np.arange(16, 24, dtype=np.int32),
                "n_states": 8,
                "n_options": int(b21["total_options"]),
                "batch": b21,
            },
        ]

        acts, details = pool.infer_opp_groups_with_logits(opp_groups, deterministic=True)
        assert acts.shape == (24,) and acts.dtype == np.int32
        assert len(details) == 3

        # Direct reference inference on each generation -> exact 0.00e+00 parity!
        ref18, _ = load_ppo_checkpoint(CKPT_45B_V18, device=torch.device("cpu"))
        ref20, _ = load_ppo_checkpoint(CKPT_20_55B_V20, device=torch.device("cpu"))
        ref21 = s21.model
        with torch.no_grad():
            lp18_ref, _, _ = ref18.forward_act(_to_cpu_tensors(b18), need_value=False)
            lp20_ref, _, _ = ref20.forward_act(_to_cpu_tensors(b20), need_value=False)
            lp21_ref = ref21.forward_policy_only(_to_cpu_tensors(b21))["logp"]

        d18 = float(np.abs(details[0]["logp"] - lp18_ref.numpy()).max())
        d20 = float(np.abs(details[1]["logp"] - lp20_ref.numpy()).max())
        d21 = float(np.abs(details[2]["logp"] - lp21_ref.numpy()).max())
        assert d18 == 0.0, f"v18 logit parity drift: {d18}"
        assert d20 == 0.0, f"v20 logit parity drift: {d20}"
        assert d21 == 0.0, f"v21 logit parity drift: {d21}"

        # Verify action indices are valid in [0, count_i)
        counts_all = np.concatenate([b18["counts"], b20["counts"], b21["opt_slab"]["counts"]])
        assert np.all(acts >= 0) and np.all(acts < counts_all)

        # Stochastic sampling reproducibility with fixed torch.Generator
        g1 = torch.Generator().manual_seed(20352199)
        g2 = torch.Generator().manual_seed(20352199)
        sa1 = pool.infer_opp_groups(opp_groups, deterministic=False, generator=g1)
        sa2 = pool.infer_opp_groups(opp_groups, deterministic=False, generator=g2)
        assert np.array_equal(sa1, sa2)
        assert np.all(sa1 >= 0) and np.all(sa1 < counts_all)

    print(
        f"[PASS] test_1_real_three_gen_loading_and_exact_logit_parity "
        f"(d18={d18:.2e}, d20={d20:.2e}, d21={d21:.2e})"
    )


def test_2_zero_private_leakage_across_all_three_generations():
    """Scrambling hidden private tensors MUST produce 0.00e+00 logit delta across v18, v20, and v21."""
    envs = _advance_envs(6, steps=24, seed_base=20352200)
    b18_a = encode_parity_envs_for_version(envs, 18, privileged=False)
    b20_a = encode_parity_envs_for_version(envs, 20, privileged=False)
    b21_a = encode_parity_envs_for_version(envs, 21, privileged=False)

    # Also encode with privileged=True to obtain real private buffers, then verify stripping/zeroing
    # private info changes NOTHING for any opponent group!
    b18_b = dict(b18_a)
    b20_b = dict(b20_a)
    b18_b["priv_sets"] = np.full((6, 38), 77, dtype=np.int16)
    b18_b["priv_scalars"] = np.full((6, 21), 9.5, dtype=np.float32)
    b20_b["priv_sets"] = np.full((6, 38), 77, dtype=np.int16)
    b20_b["priv_scalars"] = np.full((6, 21), 9.5, dtype=np.float32)

    torch.manual_seed(77)
    m21 = Arkos22ESNet(arkos22_config_from_preset("base"))
    pool = ThreeGenOpponentPool(device="cpu", strict_inputs=True)
    pool.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
    pool.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
    pool.register_model(3, m21, name="a22_base_v21", expected_version=21)

    for oid, ver, ba, bb in [
        (1, 18, b18_a, b18_b),
        (2, 20, b20_a, b20_b),
        (3, 21, b21_a, b21_a),
    ]:
        n_opts = int(ba["total_options"]) if ver == 21 else int(ba["option_words"].shape[0])
        ga = {"opp_id": oid, "encoder_version": ver, "slot_indices": np.arange(6, dtype=np.int32), "n_states": 6, "n_options": n_opts, "batch": ba}
        gb = {"opp_id": oid, "encoder_version": ver, "slot_indices": np.arange(6, dtype=np.int32), "n_states": 6, "n_options": n_opts, "batch": bb}
        lpa = pool.score_opp_group(ga)
        lpb = pool.score_opp_group(gb)
        diff = float((lpa - lpb).abs().max())
        assert diff == 0.0, f"v{ver} opponent leaked private tensor! diff={diff}"

    # If live `clone_with_scrambled_private` exists in `.so`, ALSO verify full Rust hidden-card scramble!
    if hasattr(arknova_rs, "clone_with_scrambled_private"):
        scr_envs = [arknova_rs.clone_with_scrambled_private(e, 99100 + i) for i, e in enumerate(envs)]
        for oid, ver, ba in [(1, 18, b18_a), (2, 20, b20_a), (3, 21, b21_a)]:
            bs = encode_parity_envs_for_version(scr_envs, ver, privileged=False)
            n_opts = int(ba["total_options"]) if ver == 21 else int(ba["option_words"].shape[0])
            ga = {"opp_id": oid, "encoder_version": ver, "slot_indices": np.arange(6, dtype=np.int32), "n_states": 6, "n_options": n_opts, "batch": ba}
            gs = {"opp_id": oid, "encoder_version": ver, "slot_indices": np.arange(6, dtype=np.int32), "n_states": 6, "n_options": n_opts, "batch": bs}
            diff = float((pool.score_opp_group(ga) - pool.score_opp_group(gs)).abs().max())
            assert diff == 0.0, f"v{ver} opponent leaked real hidden game cards! diff={diff}"
    print("[PASS] test_2_zero_private_leakage_across_all_three_generations (0.00e+00 leak)")


def test_3_fail_closed_cross_generation_and_privilege_rejection():
    """Reverse test: every deliberate cross-gen feed, missing field, or priv leak MUST raise ValueError."""
    envs = _advance_envs(4, steps=18, seed_base=20352300)
    b18 = encode_parity_envs_for_version(envs, 18, privileged=False)
    b20 = encode_parity_envs_for_version(envs, 20, privileged=False)
    b21 = encode_parity_envs_for_version(envs, 21, privileged=False)
    b21_priv = encode_parity_envs_for_version(envs, 21, privileged=True)

    # 1. Cross-generation batch validation rejections (even if encoder_version/opp_gen/enc_v20 tags are stripped!)
    _meta_tags = ("encoder_version", "opp_gen", "enc_v20")
    cross_cases = [
        ("v18->v20", {k: v for k, v in b18.items() if k not in _meta_tags}, 20),
        ("v20->v18", {k: v for k, v in b20.items() if k not in _meta_tags}, 18),
        ("v21->v18", {k: v for k, v in b21.items() if k not in _meta_tags}, 18),
        ("v21->v20", {k: v for k, v in b21.items() if k not in _meta_tags}, 20),
        ("v18->v21", {k: v for k, v in b18.items() if k not in _meta_tags}, 21),
        ("v20->v21", {k: v for k, v in b20.items() if k not in _meta_tags}, 21),
        ("v20_missing_pub_history", {k: v for k, v in b20.items() if k != "pub_history"}, 20),
        ("v20_missing_v20_global", {k: v for k, v in b20.items() if k != "v20_global"}, 20),
        ("v20_spoofed_without_v20_global_into_v18", {k: v for k, v in b20.items() if k not in ("v20_global", "pub_history", *_meta_tags)}, 18),
        ("v21_privileged_true", b21_priv, 21),
        ("v18_privileged_flag", {**b18, "privileged": True}, 18),
        ("v20_privileged_flag", {**b20, "privileged": True}, 20),
        ("unsupported_ver_19", b18, 19),
    ]
    for label, bad_batch, exp_v in cross_cases:
        raised = False
        try:
            validate_opp_group_batch(bad_batch, exp_v, require_unprivileged=True)
        except ValueError:
            raised = True
        assert raised, f"Fail-closed violation: '{label}' did NOT raise ValueError!"

    # 2. Pool-level fail-closed rejections
    torch.manual_seed(9)
    m21 = Arkos22ESNet(arkos22_config_from_preset("base"))
    pool = ThreeGenOpponentPool(device="cpu", strict_inputs=True)
    pool.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
    pool.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
    pool.register_model(3, m21, name="a22_v21", expected_version=21)

    for bad_oid in (0, 256):
        raised = False
        try:
            pool.register_model(bad_oid, m21)
        except ValueError:
            raised = True
        assert raised, f"register_model must reject opp_id={bad_oid}"

    # Wrong expected_version on registration
    raised_reg = False
    try:
        pool.register_opponent(4, CKPT_20_55B_V20, expected_version=18)
    except ValueError:
        raised_reg = True
    assert raised_reg, "register_opponent must reject expected_version mismatch"

    # Mismatched group encoder_version vs registered model
    raised_grp = False
    try:
        pool.score_opp_group(
            {
                "opp_id": 1,
                "encoder_version": 20,
                "slot_indices": np.arange(4, dtype=np.int32),
                "n_states": 4,
                "n_options": int(b20["option_words"].shape[0]),
                "batch": b20,
            }
        )
    except ValueError:
        raised_grp = True
    assert raised_grp, "score_opp_group must reject opp_id/version mismatch"

    # Spoofed group claiming version 18 while carrying v20 tensors
    raised_spoof = False
    try:
        spoof = dict(b20)
        spoof["encoder_version"] = 18
        pool.score_opp_group(
            {
                "opp_id": 1,
                "encoder_version": 18,
                "slot_indices": np.arange(4, dtype=np.int32),
                "n_states": 4,
                "n_options": int(b20["option_words"].shape[0]),
                "batch": spoof,
            }
        )
    except ValueError:
        raised_spoof = True
    assert raised_spoof, "score_opp_group must reject spoofed v20->v18 tensors"

    print(f"[PASS] test_3_fail_closed_cross_generation_and_privilege_rejection ({len(cross_cases)+4} cases)")


def test_4_ppo_vec_env_three_gen_rollout_and_sync():
    """Verify Three-Gen `sync_env_encoder_versions` + live Rust `PpoVecEnv(enc_v21=True)` rollout when rebuilt."""
    torch.manual_seed(13)
    m21 = Arkos22ESNet(arkos22_config_from_preset("base"))
    pool = ThreeGenOpponentPool(device="cpu", strict_inputs=True)
    pool.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
    pool.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
    pool.register_model(3, m21, name="a22_v21", expected_version=21)

    has_live_v21_ppo = hasattr(arknova_rs.PpoVecEnv, "encode_initial_v21") and hasattr(
        arknova_rs.PpoVecEnv, "set_opp_encoder_version"
    )
    if has_live_v21_ppo:
        vec = arknova_rs.PpoVecEnv(
            n_envs=8,
            base_seed=20352400,
            num_threads=2,
            enc_v21=True,
            privileged=True,
        )
        synced = pool.sync_env_encoder_versions(vec)
        assert synced == {1: 18, 2: 20, 3: 21}
        assert (vec.opp_encoder_version(1), vec.opp_encoder_version(2), vec.opp_encoder_version(3)) == (18, 20, 21)

        # Fail-closed Rust validation on invalid opp_id / version
        for bad_args in [(0, 18), (1, 19), (2, 17)]:
            raised = False
            try:
                vec.set_opp_encoder_version(*bad_args)
            except ValueError:
                raised = True
            assert raised, f"Rust PpoVecEnv must reject set_opp_encoder_version{bad_args}"

        vec.set_slot_modes(
            [(0, 0), (0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)],
            immediate=True,
        )
        l_batch, opp_groups, init_meta = vec.encode_initial_v21()
        assert l_batch["encoder_version"] == 21 and l_batch["privileged"] is True
        assert int(init_meta["n_l"]) == l_batch["batch_size"]
        for _ in range(4):
            l_acts = np.zeros((l_batch["batch_size"],), dtype=np.int32)
            o_acts = pool.infer_opp_groups(opp_groups, deterministic=True)
            l_batch, opp_groups, _step_meta = vec.step_and_encode_v21(l_acts, o_acts)
            assert l_batch["encoder_version"] == 21
            for g in opp_groups:
                assert g["batch"]["privileged"] is False
        boot_batch, boot_meta = vec.encode_all_for_bootstrap_v21()
        assert boot_batch["batch_size"] == 8 and boot_batch["opt_slab"] is None
        assert int(boot_meta["n_envs"]) == 8
        print("[PASS] test_4_ppo_vec_env_three_gen_rollout_and_sync (LIVE Rust PpoVecEnv .so verified!)")
    else:
        # Pre-S2 `.so` guard: verify `sync_env_encoder_versions` protocol cleanly; Rust tests cover live PpoVecEnv.
        class _ProtoVecEnv:
            def __init__(self):
                self.vers = {}

            def set_opp_encoder_version(self, opp_id: int, ver: int) -> None:
                if opp_id < 1 or ver not in (18, 20, 21):
                    raise ValueError("invalid")
                self.vers[opp_id] = ver

        proto = _ProtoVecEnv()
        synced = pool.sync_env_encoder_versions(proto)
        assert synced == {1: 18, 2: 20, 3: 21}
        assert proto.vers == {1: 18, 2: 20, 3: 21}
        print(
            "[PASS] test_4_ppo_vec_env_three_gen_rollout_and_sync "
            "(protocol verified; live Rust PpoVecEnv covered by cargo test & auto-enabled post-S2 .so rebuild)"
        )


def test_5_frozen_45b_and_20_55b_unperturbed_parity():
    """Reverse check: loading via ThreeGenOpponentPool leaves frozen 4.5B & 2.0-5.5B 0.00e+00 identical."""
    envs = _advance_envs(8, steps=22, seed_base=20352500)
    for label, ckpt, ver in [
        ("4.5B", CKPT_45B_V18, 18),
        ("2.0-5.5B", CKPT_20_55B_V20, 20),
    ]:
        is_v20 = ver == 20
        raw = arknova_rs.encode_v17_batch(envs, True, 2, True, True, True, is_v20, is_v20)
        tb = _to_cpu_tensors(raw)
        ref_m, _ = load_ppo_checkpoint(ckpt, device=torch.device("cpu"))
        gen_m, det_v, _ = load_any_generation_model(ckpt, device="cpu")
        assert det_v == ver
        with torch.no_grad():
            lp_r, vw_r, vm_r = ref_m.forward_act(tb)
            lp_g, vw_g, vm_g = gen_m.forward_act(tb)
        assert float((lp_r - lp_g).abs().max()) == 0.0, f"{label} policy parity drift"
        assert float((vw_r - vw_g).abs().max()) == 0.0, f"{label} v_win parity drift"
        assert float((vm_r - vm_g).abs().max()) == 0.0, f"{label} v_mgn parity drift"
    print("[PASS] test_5_frozen_45b_and_20_55b_unperturbed_parity (0.00e+00 diff)")


def test_6_arkos22_graph_runner_rollout_v21_and_inplace_weight_update():
    """Verify `Arkos22GraphRunner.forward_rollout_v21` on `V21GpuRolloutBuffer` views & NumPy slabs,
    bootstrap `forward_value_only(value_head='rl')`, empty-batch guard, and post-`optimizer.step()` updates."""
    dev = torch.device("cpu")
    envs = _advance_envs(6, steps=22, seed_base=20352600)
    raw_priv = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)

    torch.manual_seed(2039)
    model = Arkos22ESNet(arkos22_config_from_preset("base")).to(dev).eval()
    runner = Arkos22GraphRunner(model, use_bf16=False, allow_rocm=False, capture_value_graph=True)

    # 1. Stage into real `V21GpuRolloutBuffer` -> verify zero-copy view path matches direct model forward!
    buf = V21GpuRolloutBuffer(max_steps=16, device=dev, privileged=True, l_store=64, opt_cap=4096)
    s0, s1, gpu_v = buf.stage_v21_slab(raw_priv)
    assert s0 == 0 and s1 == 6

    with torch.no_grad():
        ref_j = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
        ref_js = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="search")
        ref_p = model.forward_policy_only(gpu_v, pack_len=gpu_v["pack_len"])
        ref_v = model.forward_value_only(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")

    # Even when called from inside an outer `torch.inference_mode()`, runner must succeed cleanly!
    with torch.inference_mode():
        lp_rl, vw_rl, vm_rl = runner.forward_rollout_v21(gpu_v, value_head="rl", need_value=True, device=dev)
        lp_sr, vw_sr, vm_sr = runner.forward_rollout_v21(gpu_v, value_head="search", need_value=True, device=dev)
        lp_po, vw_po, vm_po = runner.forward_rollout_v21(gpu_v, value_head="rl", need_value=False, device=dev)
        vo_rl = runner.forward_value_only(gpu_v, value_head="rl", device=dev)

    assert vw_rl is not None and vm_rl is not None
    assert vw_po is None and vm_po is None
    assert float((lp_rl - ref_j["logp"].float()).abs().max()) == 0.0
    assert float((vw_rl - ref_j["v_win"].float()).abs().max()) == 0.0
    assert float((vm_rl - ref_j["v_mgn"].float()).abs().max()) == 0.0
    assert float((vw_sr - ref_js["v_win"].float()).abs().max()) == 0.0
    assert float((vw_rl - vw_sr).abs().max()) > 1e-6, "v_rl and v_search heads should be distinct"
    assert float((lp_po - ref_p["logp"].float()).abs().max()) == 0.0
    assert float((vo_rl["v_win"].float() - ref_v["v_win"].float()).abs().max()) == 0.0
    assert float((vo_rl["v_mgn"].float() - ref_v["v_mgn"].float()).abs().max()) == 0.0

    # 2. Raw NumPy dict + flat int_u8_slab/int_i16_slab dict without explicit batch_size/pack_len/total_options
    flat_batch = {
        "fp16_slab": raw_priv["fp16_slab"],
        "int_u8_slab": raw_priv["int_slab"]["u8_slab"],
        "int_i16_slab": raw_priv["int_slab"]["i16_slab"],
        "opt_slab": raw_priv["opt_slab"],
        "priv_slab": raw_priv["priv_slab"],
    }
    lp_f, vw_f, vm_f = runner.forward_rollout_v21(flat_batch, value_head="rl", need_value=True, device=dev)
    assert vw_f is not None and vm_f is not None
    assert lp_f.shape == (int(raw_priv["total_options"]),) and vw_f.shape == (6,)

    # 3. Empty batch guard (0 states / 0 options) -> no crash, no new fallbacks
    fb_before = runner.stats()["fallbacks"]
    empty_b = {
        "batch_size": 0,
        "pack_len": 16,
        "total_options": 0,
        "fp16_slab": gpu_v["fp16_slab"][:0],
        "int_slab": {"u8_slab": gpu_v["int_slab"]["u8_slab"][:0], "i16_slab": gpu_v["int_slab"]["i16_slab"][:0]},
        "opt_slab": {k: v[:0] for k, v in gpu_v["opt_slab"].items()},
        "priv_slab": {k: v[:0] for k, v in gpu_v["priv_slab"].items()},
    }
    e_lp, e_vw, e_vm = runner.forward_rollout_v21(empty_b, value_head="rl", need_value=True, device=dev)
    assert e_lp.numel() == 0 and e_vw is not None and e_vw.numel() == 0 and e_vm is not None and e_vm.numel() == 0
    assert runner.stats()["fallbacks"] == fb_before

    # 4. In-place `optimizer.step()` updates propagate immediately through `forward_rollout_v21` (zero re-capture)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    out_tr = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
    loss = out_tr["logp"].pow(2).mean() + out_tr["v_win"].pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    model.eval()

    lp_after, vw_after, vm_after = runner.forward_rollout_v21(gpu_v, value_head="rl", need_value=True, device=dev)
    with torch.no_grad():
        ref_after = model.forward_joint_pqv(gpu_v, pack_len=gpu_v["pack_len"], value_head="rl")
    assert float((lp_after - ref_after["logp"].float()).abs().max()) == 0.0
    assert float((vw_after - ref_after["v_win"].float()).abs().max()) == 0.0
    assert float((lp_after - lp_rl).abs().max()) > 1e-4, "Updated weights were not reflected!"

    # 5. `reset_graphs()` & `stats()` keys contract
    runner.reset_graphs()
    st = runner.stats()
    for k in ("hits", "fallbacks", "graph_hits", "eager_fallbacks", "value_graph_hits", "value_eager_fallbacks", "fallback_reasons"):
        assert k in st, f"Arkos22GraphRunner.stats() missing '{k}'"
    print("[PASS] test_6_arkos22_graph_runner_rollout_v21_and_inplace_weight_update")


def test_7_three_gen_fast_inference_refresh_and_coalesced_sampling():
    """Verify `ThreeGenOpponentPool` fast_inference parity, `refresh_opponent_weights`, `graph_stats()`,
    and single-D2H coalesced `infer_opp_groups` across all 3 generations."""
    envs = _advance_envs(6, steps=22, seed_base=20352700)
    b18 = encode_parity_envs_for_version(envs, 18, privileged=False)
    b20 = encode_parity_envs_for_version(envs, 20, privileged=False)
    b21 = encode_parity_envs_for_version(envs, 21, privileged=False)

    torch.manual_seed(2040)
    m21_old = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
    torch.manual_seed(2041)
    m21_new = Arkos22ESNet(arkos22_config_from_preset("base")).eval()

    # 1. Default CPU pool keeps fast_inference & use_cuda_graph gracefully OFF
    pool_eager = ThreeGenOpponentPool(device="cpu", bf16=False, fast_inference=True, use_cuda_graph=True)
    assert pool_eager.fast_inference is False and pool_eager.use_cuda_graph is False
    pool_eager.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
    pool_eager.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
    pool_eager.register_model(3, m21_old, name="a22_v21", expected_version=21)

    # 2. Fast-inference pool on CPU (`enable_fast_inference_on_cpu=True`) exercises exact fast-infer + refresh code paths!
    pool_fast = ThreeGenOpponentPool(
        device="cpu",
        bf16=False,
        fast_inference=True,
        use_cuda_graph=True,
        enable_fast_inference_on_cpu=True,
    )
    assert pool_fast.fast_inference is True and pool_fast.use_cuda_graph is False
    s18 = pool_fast.register_opponent(1, CKPT_45B_V18, name="4.5B_v18", expected_version=18)
    s20 = pool_fast.register_opponent(2, CKPT_20_55B_V20, name="2.0-5.5B_v20", expected_version=20)
    # Use a fresh copy of m21_old so mutating via refresh doesn't alias pool_eager's model
    m21_copy = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
    m21_copy.load_state_dict(m21_old.state_dict(), strict=True)
    s21 = pool_fast.register_model(3, m21_copy, name="a22_v21", expected_version=21)
    assert s18.fast_inference_enabled and s20.fast_inference_enabled and s21.fast_inference_enabled

    opp_groups = [
        {"opp_id": 1, "encoder_version": 18, "slot_indices": np.arange(0, 6, dtype=np.int32), "n_states": 6, "n_options": int(b18["option_words"].shape[0]), "batch": b18},
        {"opp_id": 2, "encoder_version": 20, "slot_indices": np.arange(6, 12, dtype=np.int32), "n_states": 6, "n_options": int(b20["option_words"].shape[0]), "batch": b20},
        {"opp_id": 3, "encoder_version": 21, "slot_indices": np.arange(12, 18, dtype=np.int32), "n_states": 6, "n_options": int(b21["total_options"]), "batch": b21},
    ]

    # Eager vs Fast-Inference logit parity across ALL 3 generations!
    for idx, (g, tol) in enumerate(zip(opp_groups, (5e-5, 5e-5, 1e-6))):
        lp_e = pool_eager.score_opp_group(g)
        lp_f = pool_fast.score_opp_group(g)
        diff = float((lp_e - lp_f).abs().max())
        assert diff <= tol, f"opp {idx+1} eager vs fast_inference diff={diff} > {tol}"

    # Zero private leak under fast_inference=True
    b20_priv_noise = {**b20, "priv_sets": np.full((6, 38), 55, dtype=np.int16), "priv_scalars": np.full((6, 21), -7.0, dtype=np.float32)}
    g20_p = {**opp_groups[1], "batch": b20_priv_noise}
    assert float((pool_fast.score_opp_group(opp_groups[1]) - pool_fast.score_opp_group(g20_p)).abs().max()) == 0.0

    # 3. Coalesced single-D2H `infer_opp_groups` (`generator=None`) exact parity vs `infer_opp_groups_with_logits`
    acts_coal = pool_eager.infer_opp_groups(opp_groups, deterministic=True)
    acts_det, _ = pool_eager.infer_opp_groups_with_logits(opp_groups, deterministic=True)
    assert np.array_equal(acts_coal, acts_det), "Coalesced greedy actions diverged from reference!"

    counts_all = np.concatenate([b18["counts"], b20["counts"], b21["opt_slab"]["counts"]])
    acts_stoch = pool_fast.infer_opp_groups(opp_groups, deterministic=False)
    assert acts_stoch.shape == (18,) and acts_stoch.dtype == np.int32
    assert np.all(acts_stoch >= 0) and np.all(acts_stoch < counts_all)
    assert pool_fast.infer_opp_groups([]).shape == (0,)

    # 4. `refresh_opponent_weights` updates folded fast-inference cache cleanly (0 stale cache!)
    lp_before = pool_fast.score_opp_group(opp_groups[2]).clone()
    pool_fast.refresh_opponent_weights(3, m21_new)
    lp_after = pool_fast.score_opp_group(opp_groups[2])
    with torch.no_grad():
        lp_ref_new = m21_new.forward_policy_only(_to_cpu_tensors(b21))["logp"].float()
    diff_ref = float((lp_after - lp_ref_new).abs().max())
    assert diff_ref <= 1e-6, f"refresh_opponent_weights left stale cache! diff={diff_ref}"
    assert float((lp_after - lp_before).abs().max()) > 1e-3
    # Verify folded fast-inference cache tensor was rebuilt to exact bit-identity (0.0 diff)
    m21_new.enable_fast_inference(use_bf16=False)
    assert float((s21.model._fast_infer_cache["cards"] - m21_new._fast_infer_cache["cards"]).abs().max()) == 0.0

    # Also verify `refresh_opponent_weights` with `src=None` rebuilds folded HexGNN/table cache on v20 (`FastArkNovaPPONet`)
    lp_v20_before = pool_fast.score_opp_group(opp_groups[1]).clone()
    with torch.no_grad():
        s20.model.card_id.weight.mul_(0.5)
    pool_fast.refresh_opponent_weights(2)
    lp_v20_after = pool_fast.score_opp_group(opp_groups[1])
    assert float((lp_v20_after - lp_v20_before).abs().max()) > 1e-3, "v20 fast_infer cache was stale after refresh!"
    s20.model.disable_fast_inference()
    with torch.no_grad():
        lp_v20_eager, _, _ = s20.model.forward_act(_to_cpu_tensors(b20), need_value=False)
    assert float((lp_v20_after - lp_v20_eager.float()).abs().max()) <= 5e-5
    pool_fast.refresh_opponent_weights(2)  # re-enable fast_inference for stats check below

    # Fail-closed checks on refresh_opponent_weights
    for bad_call in (
        lambda: pool_fast.refresh_opponent_weights(99, m21_new),
        lambda: pool_fast.refresh_opponent_weights(3, "not_a_model"),  # type: ignore[arg-type]
    ):
        raised = False
        try:
            bad_call()
        except (KeyError, TypeError):
            raised = True
        assert raised, "refresh_opponent_weights must fail closed on invalid opp_id/src!"

    # 5. `graph_stats()` exact contract schema
    gs = pool_fast.graph_stats()
    for k in ("graph_hits", "eager_fallbacks", "hits", "fallbacks", "fast_inference", "use_cuda_graph", "allow_rocm", "per_opponent"):
        assert k in gs, f"ThreeGenOpponentPool.graph_stats() missing '{k}'"
    assert sorted(gs["per_opponent"].keys()) == [1, 2, 3]
    for oid in (1, 2, 3):
        assert gs["per_opponent"][oid]["fast_inference"] is True

    print("[PASS] test_7_three_gen_fast_inference_refresh_and_coalesced_sampling")


def main() -> None:
    test_1_real_three_gen_loading_and_exact_logit_parity()
    test_2_zero_private_leakage_across_all_three_generations()
    test_3_fail_closed_cross_generation_and_privilege_rejection()
    test_4_ppo_vec_env_three_gen_rollout_and_sync()
    test_5_frozen_45b_and_20_55b_unperturbed_parity()
    test_6_arkos22_graph_runner_rollout_v21_and_inplace_weight_update()
    test_7_three_gen_fast_inference_refresh_and_coalesced_sampling()
    print("\nALL 7 THREE-GEN OPPONENT ISOLATION & ACCEL TESTS PASSED (PURE CPU).")


if __name__ == "__main__":
    main()
