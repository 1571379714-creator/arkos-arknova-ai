#!/usr/bin/env python3
"""Comprehensive CPU E2E & regression test suite for ALL Section 1-4 bug fixes and `v20` encoder/grafting.

Covers:
  1. [B1] `build_m6_pro()` multi-map `fixed_board_id=None`, `use_option_film=False` default, `opt_cell_id` std=0.1 init
  2. [OptionFiLM] Bounded `OptionFiLM <= 0.5` under extreme inputs, `graft_option_film` Step-0 `0.00e+00` parity &
     grad flow on real `4.5B ema_1500M.pt`, and legacy unbounded `distill_ema.pt` strict=True load compatibility
  3. [B3/B4/B5/B6/M1] `distill_21.py` conflict-free `deterministic_map` default vs `random_hash` warning,
     B4 `Upgrade(Sponsors)` dual-upgrade ban-frame routing (incl. `UpgradeOrWorker`, sole-option Plan-11, optionless),
     B5 matched `set_bootstrap_context` + one-shot consumption across `beta=1.0/0.5/0.0`, B6 `drain_audits()` live
     aggregation, M1 MSE-based explained variance sensitivity to constant bias
  4. [B2/B8/B9/T1/T2] `train_ppo.py` post-`0d3da9a` `--m5-v4-20m` defaults, `--graft-hl-gauss` cold-critic warmup guard,
     `_collect_model_health_stats` `OptionFiLM` gate RMS/max metrics, `anchor_net.fixed_board_id=None` + `anchor_kl` logging
  5. [B7] Rust `rgsc_selfplay_only=True` gating on `VsOpponent` slots + Python audit filtering across
     `MixedOpponentOrchestrator.record_audits()`, `OppMapPFSPTracker.update()`, and `_summarize_audits()`
  6. [v20 Rust/PyO3] Live `PpoVecEnv(enc_v20=True, collect_history=True)` exact shapes (`18/21/27/70/128`), exact
     `v18` prefix & `scalars[493]` bit-identity, `opp_v20_global`/`opp_pub_history`/bootstrap keys, and live non-zero
     `v20` signals (project 3-tier slots, map dyn capacity/neighbors, build option deltas, global mechanics)
  7. [v20 Model Graft] Real `4.5B ema_1500M.pt` `graft_v20(enc_v20=True, use_v20_public_history=True)` exact `0.00e+00`
     Step-0 parity (`forward_act`, `forward_value`, `forward_train`, `v18` legacy slicing, save/load roundtrip),
     `build_ppo_optimizer` `pol`/`val` param group assignment, and finite non-zero gradients across all new `v20` params
  8. [Full Cross-Boundary E2E] Live CPU `eval_ladder.eval_rust_h2h` mixed-schema (`graft_v20(4.5B, hist=True)` vs
     ungrafted `4.5B` 0-sim parity, and vs `1.9-600M`) + live `PipelinedPpoCollector` + `GpuRolloutBuffer` +
     `ppo_update` (`v20+hist` learner vs legacy `4.5B` opponent + `anchor_net` + `clutch_turn_weighting`)
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "py_ext") not in sys.path:
    sys.path.insert(0, str(_REPO / "py_ext"))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import arknova_rs  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from python.ppo.buffers import (  # noqa: E402
    GpuRolloutBuffer,
    MAP_DYN_V20,
    OPT_NUMBERS_V20,
    PUB_HISTORY_DIM,
    PinnedStagingBuffer,
    SET_EXTRA_V20,
    V20_GLOBAL_DIM,
)
from python.ppo.distill_20m import (  # noqa: E402
    MAP_NAME_TO_IDX,
    SCALAR_UPG_BU_IDX,
    SCALAR_UPG_SP_IDX,
)
from python.ppo.distill_21 import (  # noqa: E402
    DEFAULT_DUAL_MAP_BU_PCT,
    DETERMINISTIC_DUAL_MAP_BU_PCT,
    RANDOM_HASH_DUAL_MAP_BU_PCT,
    T_BU,
    T_MAIN,
    DualDAggerRolloutActor,
    DualTeacherRouter,
    build_dual_routing_thresholds,
    build_m6_pro,
    route_dual_teachers,
)
from python.ppo.eval_ladder import eval_rust_h2h  # noqa: E402
from python.ppo.model_ppo import (  # noqa: E402
    FastArkNovaPPONet,
    ModelEMA,
    OPTION_FILM_GRAFT_KEYS,
    V20_HISTORY_DIM,
    V20_SIDE_PREFIXES,
    encode,
    graft_option_film,
    graft_v20,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (  # noqa: E402
    MixedOpponentOrchestrator,
    OppMapPFSPTracker,
    PipelinedPpoCollector,
    _collect_model_health_stats,
    _summarize_audits,
    build_ppo_optimizer,
    compute_hl_critic_warmup_schedule,
    ppo_update,
)

CKPT_45B = Path("/root/arknova-rs/runs/arkos20_v4_20m_stage3_3b_to_45b_rgsc_local/ema_1500M.pt")
CKPT_19 = Path("/root/arknova-rs/runs/_ext_opps/arkos_1.9_600m_2p_folded.pt")
CKPT_TBU = Path("/root/arknova-rs-v7/runs/l4_phase01/T_bu_20m/ema_300M.pt")
CKPT_D21 = Path("/root/arknova-rs-v7/runs/l4_phase01/distill_21_m6pro/distill_ema.pt")

DEV = torch.device("cpu")


def _make_synthetic_batch(
    b: int = 4,
    *,
    enc_v20: bool = False,
    with_history: bool = False,
    seed: int = 42,
    v20_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pk = 16
    se_dim = SET_EXTRA_V20 if enc_v20 else 9
    md_dim = MAP_DYN_V20 if enc_v20 else 13
    on_dim = OPT_NUMBERS_V20 if enc_v20 else 15
    counts = torch.full((b,), 3, dtype=torch.int32)
    m = int(counts.sum().item())
    owner = torch.repeat_interleave(torch.arange(b, dtype=torch.int64), counts.long())

    packed_set_extras = torch.randn((b, pk, se_dim), generator=g) * 0.5
    maps_dyn = torch.randint(0, 3, (b, 2, 58, md_dim), generator=g, dtype=torch.uint8)
    opt_numbers = torch.randn((m, on_dim), generator=g) * 0.5
    if enc_v20 and v20_scale != 1.0:
        packed_set_extras[:, :, 9:] *= v20_scale
        maps_dyn[:, :, :, 13:] = torch.randint(0, 8, (b, 2, 58, md_dim - 13), generator=g, dtype=torch.uint8)
        opt_numbers[:, 15:] *= v20_scale

    ow = torch.zeros((m, 3), dtype=torch.int16)
    ow[:, 0] = int(encode.WORD_INDEX["act"])
    ow[:, 1] = int(encode.WORD_INDEX["cards"])
    batch: dict[str, torch.Tensor] = {
        "scalars": torch.randn((b, 493), generator=g) * 0.3,
        "context": torch.full((b, 2), int(encode.WORD_INDEX["turn"]), dtype=torch.int16),
        "packed_card_ids": torch.randint(0, 50, (b, pk), generator=g, dtype=torch.int16),
        "packed_set_extras": packed_set_extras,
        "packed_slot_kind": torch.randint(0, 6, (b, pk), generator=g, dtype=torch.uint8),
        "maps_dyn": maps_dyn,
        "maps_bid": torch.tensor([[26 + (i % 25), 26 + ((i + 3) % 25)] for i in range(b)], dtype=torch.int16),
        "priv_sets": torch.randint(0, 50, (b, 38), generator=g, dtype=torch.int16),
        "priv_positions": torch.rand((b, 38, 1), generator=g),
        "priv_scalars": torch.randn((b, 21), generator=g) * 0.3,
        "option_words": ow,
        "option_cards": torch.zeros((m, 5), dtype=torch.int16),
        "option_numbers": opt_numbers,
        "option_cell_ids": torch.randint(0, encode.N_CELLS + 1, (m, 5), generator=g, dtype=torch.uint8),
        "option_packed_slots": torch.zeros((m, 5), dtype=torch.int16),
        "option_build_cat": torch.full((m,), 12, dtype=torch.uint8),
        "counts": counts,
        "owner": owner,
    }
    if enc_v20:
        batch["v20_global"] = torch.randn((b, V20_GLOBAL_DIM), generator=g) * v20_scale
    if with_history:
        batch["pub_history"] = torch.randn((b, V20_HISTORY_DIM), generator=g) * v20_scale
    return batch


class TestV20AndBugfixes(unittest.TestCase):
    _m45_cache: FastArkNovaPPONet | None = None

    @classmethod
    def _load_45b(cls) -> FastArkNovaPPONet:
        if cls._m45_cache is None:
            if not CKPT_45B.is_file():
                raise unittest.SkipTest(f"Missing real 4.5B checkpoint: {CKPT_45B}")
            cls._m45_cache, _ = load_ppo_checkpoint(CKPT_45B, DEV, use_ema=True)
            cls._m45_cache.eval()
        return cls._m45_cache

    def test_01_m6_pro_fixed_board_id_and_init_hygiene(self) -> None:
        m = build_m6_pro(ce_lite=False)
        self.assertIsNone(m.fixed_board_id)
        self.assertIsNone(m.cfg.get("fixed_board_id"))
        self.assertFalse(m.use_option_film)
        w_cells = m.opt_cell_id.weight[: encode.N_CELLS].detach().float()
        self.assertLess(float(w_cells.std().item()), 0.15)
        self.assertGreater(float(w_cells.std().item()), 0.05)
        self.assertEqual(float(m.opt_cell_id.weight[encode.N_CELLS].abs().max().item()), 0.0)

        m_film = build_m6_pro(ce_lite=False, use_option_film=True)
        self.assertIsNone(m_film.fixed_board_id)
        self.assertTrue(m_film.use_option_film)
        self.assertTrue(m_film.option_film_bounded)
        self.assertIsNotNone(m_film.pol_opt_gate_norm)
        self.assertEqual(float(m_film.pol_opt_gate.weight.abs().max().item()), 0.0)

    def test_02_bounded_option_film_and_legacy_ckpt_compat(self) -> None:
        net = FastArkNovaPPONet(
            max_seats=2,
            encoder_version=18,
            trunk_hidden=128,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            state_dim=64,
            option_dim=64,
            pol_hidden=64,
            card_dim=32,
            map_cell_dim=16,
            hex_gnn_layers=1,
            use_option_film=True,
            option_film_bounded=True,
            small_policy_init=False,
            use_v19_map_features=True,
            fixed_board_id=None,
        ).eval()
        with torch.no_grad():
            s_big = torch.full((4, 64), 1e4)
            o_big = torch.full((12, 64), 1e4)
            owner = torch.repeat_interleave(torch.arange(4), 3)
            sg = 0.5 * torch.tanh(net.pol_state_gate(s_big)).index_select(0, owner)
            og = torch.tanh(net.pol_opt_gate(net.pol_opt_gate_norm(o_big)))
            prod_max = float((sg * og).abs().max().item())
        self.assertLessEqual(prod_max, 0.5 + 1e-6)

        if CKPT_D21.is_file():
            legacy_m6, _ = load_ppo_checkpoint(CKPT_D21, DEV, use_ema=True)
            self.assertTrue(legacy_m6.use_option_film)
            self.assertFalse(legacy_m6.option_film_bounded)
            self.assertIsNone(legacy_m6.pol_opt_gate_norm)
            batch_v18 = _make_synthetic_batch(b=2, enc_v20=False)
            with torch.no_grad():
                lp, vw, vm = legacy_m6.forward_act(batch_v18, pack_len=16, need_value=True)
            self.assertTrue(torch.isfinite(lp).all() and torch.isfinite(vw).all() and torch.isfinite(vm).all())

        m45 = self._load_45b()
        self.assertIn("pol_opt_gate_norm.weight", OPTION_FILM_GRAFT_KEYS)
        m45_film, changed = graft_option_film(m45, device=DEV, bounded=True)
        self.assertTrue(changed)
        self.assertTrue(m45_film.use_option_film and m45_film.option_film_bounded)
        batch = _make_synthetic_batch(b=4, enc_v20=False, seed=101)
        m45.eval()
        m45_film.eval()
        with torch.no_grad():
            lp0, vw0, vm0 = m45.forward_act(batch, pack_len=16, need_value=True)
            lp1, vw1, vm1 = m45_film.forward_act(batch, pack_len=16, need_value=True)
        self.assertEqual(float((lp0 - lp1).abs().max().item()), 0.0)
        self.assertEqual(float((vw0 - vw1).abs().max().item()), 0.0)
        self.assertEqual(float((vm0 - vm1).abs().max().item()), 0.0)

        m45_film.train()
        opt = torch.optim.SGD(
            [
                m45_film.pol_opt_gate.weight,
                m45_film.pol_state_gate.weight,
                m45_film.pol_state_gate.bias,
                m45_film.pol_opt_gate_norm.weight,
            ],
            lr=1e-2,
        )
        out0 = m45_film.forward_train(batch, pack_len=16, compute_value=False, compute_obs_value=False)
        out0["logp"].pow(2).mean().backward()
        self.assertGreater(float(m45_film.pol_opt_gate.weight.grad.abs().max().item()), 0.0)
        opt.step()
        opt.zero_grad()
        out1 = m45_film.forward_train(batch, pack_len=16, compute_value=False, compute_obs_value=False)
        out1["logp"].pow(2).mean().backward()
        for pname, p in [
            ("pol_opt_gate.weight", m45_film.pol_opt_gate.weight),
            ("pol_state_gate.weight", m45_film.pol_state_gate.weight),
            ("pol_state_gate.bias", m45_film.pol_state_gate.bias),
            ("pol_opt_gate_norm.weight", m45_film.pol_opt_gate_norm.weight),
        ]:
            self.assertIsNotNone(p.grad, f"Missing grad on {pname}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}")
            self.assertGreater(float(p.grad.abs().max().item()), 0.0, f"Zero grad on {pname}")

    def test_03_distill21_b3_b4_b5_b6_m1(self) -> None:
        self.assertEqual(DEFAULT_DUAL_MAP_BU_PCT, DETERMINISTIC_DUAL_MAP_BU_PCT)
        self.assertEqual(set(DETERMINISTIC_DUAL_MAP_BU_PCT.values()), {0, 100})
        self.assertEqual(sum(1 for v in DETERMINISTIC_DUAL_MAP_BU_PCT.values() if v == 100), 7)
        self.assertAlmostEqual(sum(RANDOM_HASH_DUAL_MAP_BU_PCT.values()) / 25.0, 41.0, places=6)

        cut = build_dual_routing_thresholds(DEV, routing_mode="deterministic_map")
        upg_w = int(encode.WORD_INDEX["upgrade"])
        uow_w = int(encode.WORD_INDEX["upgrade_or_worker"])
        sp_w = int(encode.WORD_INDEX["sponsors"])
        as_w = int(encode.WORD_INDEX["association"])
        wk_w = int(encode.WORD_INDEX["worker"])
        act_w = int(encode.WORD_INDEX["act"])

        bid = torch.full((4, 2), 26 + MAP_NAME_TO_IDX["map0"], dtype=torch.long)
        sc = torch.zeros((4, 493), dtype=torch.float32)
        sc[:, SCALAR_UPG_BU_IDX] = 1.0
        ow = torch.tensor(
            [
                [act_w, as_w, 0],
                [upg_w, sp_w, 0],
                [upg_w, as_w, 0],
                [upg_w, sp_w, 0],
                [wk_w, 0, 0],
                [upg_w, sp_w, 0],
            ],
            dtype=torch.long,
        )
        owner = torch.tensor([0, 1, 1, 2, 2, 3], dtype=torch.long)
        tid = route_dual_teachers(
            {"maps_bid": bid, "scalars": sc, "option_words": ow, "owner": owner},
            torch.arange(1, 5),
            cut,
            dynamic_branch=True,
        )
        self.assertEqual(tid.tolist(), [T_BU, T_MAIN, T_MAIN, T_BU])

        ctx = torch.tensor([[act_w, 0], [upg_w, 0], [uow_w, 0], [act_w, 0]], dtype=torch.long)
        tid_noopt = route_dual_teachers(
            {"maps_bid": bid, "scalars": sc, "context": ctx},
            torch.arange(1, 5),
            cut,
            dynamic_branch=True,
        )
        self.assertEqual(tid_noopt.tolist(), [T_BU, T_MAIN, T_MAIN, T_BU])

        m45 = self._load_45b()
        mtbu, _ = load_ppo_checkpoint(CKPT_TBU, DEV, use_ema=True) if CKPT_TBU.is_file() else (m45, {})
        stu = FastArkNovaPPONet(
            max_seats=2,
            encoder_version=18,
            trunk_hidden=128,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            state_dim=64,
            option_dim=64,
            pol_hidden=64,
            card_dim=32,
            map_cell_dim=16,
            hex_gnn_layers=1,
            value_head="hl_gauss",
            use_v19_map_features=True,
            fixed_board_id=None,
        ).eval()
        router = DualTeacherRouter(m45, mtbu, DEV, dynamic_branch=False, routing_mode="random_hash")
        actor = DualDAggerRolloutActor(stu, router, teacher_prob=0.5)
        batch = _make_synthetic_batch(b=6, enc_v20=False, seed=77)
        ep_np = np.array([101, 202, 303, 404, 505, 606], dtype=np.uint64)
        for beta in (1.0, 0.5, 0.0):
            actor.teacher_prob = beta
            actor.set_step_context(ep_np)
            with torch.no_grad():
                _, vw_act, vm_act = actor.forward_act(batch, pack_len=16, need_value=True)
            actor.set_bootstrap_context(ep_np)
            self.assertIsNotNone(actor._boot_ep_ids)
            with torch.no_grad():
                vw_val, vm_val = actor.forward_value(batch, pack_len=16)
            self.assertIsNone(actor._boot_ep_ids)
            self.assertIsNone(router._boot_ep_ids)
            self.assertLess(float((vw_act - vw_val).abs().max().item()), 1e-5, f"B5 vw mismatch at beta={beta}")
            self.assertLess(float((vm_act - vm_val).abs().max().item()), 1e-4, f"B5 vm mismatch at beta={beta}")

        t_vw = torch.tensor([-0.8, -0.2, 0.3, 0.9], dtype=torch.float32)
        s_vw_biased = t_vw + 0.5
        v_var = t_vw.var(unbiased=False).clamp_min(1e-6)
        ev_mse = float((1.0 - (s_vw_biased - t_vw).pow(2).mean() / v_var).item())
        self.assertLess(ev_mse, 0.5)

        d21_src = (_REPO / "python" / "ppo" / "distill_21.py").read_text(encoding="utf-8")
        self.assertIn("[B3 WARNING]", d21_src)
        self.assertIn("warnings.warn(", d21_src)
        self.assertIn("env.drain_audits()", d21_src)
        self.assertIn("(s_vw - t_vw_f).pow(2).mean()", d21_src)

    def test_04_train_ppo_defaults_hl_guard_health_and_anchor(self) -> None:
        src = (_REPO / "python" / "ppo" / "train_ppo.py").read_text(encoding="utf-8")
        self.assertIn('_set_v4("--intra-logit-z-weight", "intra_logit_z_weight", 0.05)', src)
        self.assertIn('_set_v4("--aux-coef", "aux_coef", 0.02)', src)
        self.assertIn('_set_v4("--inc-aux-world-coef", "inc_aux_world_coef", 0.05)', src)
        self.assertIn('"--allow-zero-hl-warmup"', src)
        self.assertIn("[GRAFT-HL GUARD]", src)
        self.assertIn("anchor_net.fixed_board_id = None", src)
        self.assertIn('"anchor_kl":', src)
        self.assertIn('"anchor_kl_coef":', src)

        gs0, pol0, frz0 = compute_hl_critic_warmup_schedule(
            0, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0
        )
        self.assertEqual((gs0, pol0, frz0), (0.0, 0.0, True))
        gs_mid, pol_mid, frz_mid = compute_hl_critic_warmup_schedule(
            12_500_000, warmup_m=10.0, ramp_m=5.0, target_val_enc_grad_scale=0.10, init_pol_lr_mult=0.0
        )
        self.assertAlmostEqual(gs_mid, 0.05, places=6)
        self.assertAlmostEqual(pol_mid, 0.50, places=6)
        self.assertFalse(frz_mid)

        m_no_film = build_m6_pro(ce_lite=False, use_option_film=False)
        h0 = _collect_model_health_stats(m_no_film)
        self.assertEqual(h0["opt_film_s_rms"], 0.0)
        self.assertEqual(h0["opt_film_o_rms"], 0.0)

        m_film = build_m6_pro(ce_lite=False, use_option_film=True)
        with torch.no_grad():
            m_film.pol_opt_gate.weight.fill_(0.25)
        h1 = _collect_model_health_stats(m_film)
        self.assertGreater(h1["opt_film_s_rms"], 0.0)
        self.assertAlmostEqual(h1["opt_film_o_rms"], 0.25, places=5)
        self.assertAlmostEqual(h1["opt_film_o_max"], 0.25, places=5)

    def test_05_rgsc_selfplay_only_and_audit_filtering(self) -> None:
        env = arknova_rs.PpoVecEnv(
            n_envs=8,
            base_seed=20267701,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.5,
            max_decisions=2500,
            map_pool=["map0"],
            rgsc_restart_prob=0.80,
            rgsc_min_turn=4,
            rgsc_max_turn=30,
            rgsc_max_buf=64,
            rgsc_selfplay_only=True,
        )
        env.set_group_fractions([(1, 0.5)], immediate=True)
        l_buf = PinnedStagingBuffer(8, encoder_version=18, privileged=True, pin_memory=False)
        o_buf = PinnedStagingBuffer(8, encoder_version=18, privileged=False, pin_memory=False)
        n_l, m_l, pk_l, n_o, m_o, pk_o, _ = env.encode_initial_into(l_buf.rust_dict, o_buf.rust_dict)
        rng = np.random.default_rng(99)
        audits: list[dict] = []
        for _ in range(1800):
            if n_l > 0:
                env.record_v_world(rng.uniform(-0.8, 0.8, size=(n_l,)).astype(np.float32))
                c_l = l_buf.counts[:n_l].numpy()
                act_l = np.array([int(rng.integers(0, max(1, int(c)))) for c in c_l], dtype=np.int32)
            else:
                act_l = np.empty((0,), dtype=np.int32)
            if n_o > 0:
                c_o = o_buf.counts[:n_o].numpy()
                act_o = np.array([int(rng.integers(0, max(1, int(c)))) for c in c_o], dtype=np.int32)
            else:
                act_o = np.empty((0,), dtype=np.int32)
            n_l, m_l, pk_l, n_o, m_o, pk_o, _ = env.step_and_encode_dual_into(
                act_l, act_o, l_buf.rust_dict, o_buf.rust_dict
            )
            audits.extend(env.drain_completed_audits())
            if len(audits) >= 12 and any((not g["is_selfplay"]) for g in audits) and any(g["is_selfplay"] for g in audits):
                break
        vs_games = [g for g in audits if not g["is_selfplay"]]
        vs_rgsc = [g for g in vs_games if g.get("is_rgsc_restart", False)]
        self.assertGreater(len(vs_games), 0, "Expected completed VsOpponent games")
        self.assertEqual(len(vs_rgsc), 0, f"VsOpponent slot had RGSC restart! {vs_rgsc[:2]}")

        seat_stub = {
            "score": 20, "turns": 30, "upgrades_mask": 0b10101,
            "enclosure_sizes": [0, 3, 1, 0, 0], "pavilion_cnt": 2, "kiosk_cnt": 1,
            "special_bldg_cnt": 1, "animals_played": 7, "sponsors_played": 4, "projects_supported": 2,
        }
        fake_audits = [
            {
                "is_selfplay": False, "truncated": False, "is_rgsc_restart": True,
                "opp_id": 2, "opp_snap_id": 0, "learner_seat": 0, "winners": [1],
                "scores": [10, 20], "map_name": "map0", "opp_map_name": "plan12",
                "seats": [seat_stub, seat_stub],
            },
            {
                "is_selfplay": False, "truncated": False, "is_rgsc_restart": False,
                "opp_id": 2, "opp_snap_id": 0, "learner_seat": 0, "winners": [0],
                "scores": [25, 15], "map_name": "map0", "opp_map_name": "plan12",
                "seats": [seat_stub, seat_stub],
            },
        ]
        summ = _summarize_audits(fake_audits)
        self.assertEqual(summ["vs_opp_games"], 1)
        self.assertAlmostEqual(summ["vs_opp_wins"], 1.0)
        self.assertEqual(summ["opp_group_stats"]["2"]["games"], 1)
        self.assertAlmostEqual(summ["opp_group_stats"]["2"]["wins"], 1.0)

        tracker = OppMapPFSPTracker(["plan12", "plan13"])
        wr0 = tracker.wr_ema["plan12"]
        tracker.update(fake_audits)
        self.assertEqual(tracker.games_seen["plan12"], 1)
        self.assertGreater(tracker.wr_ema["plan12"], wr0)

        orch = MixedOpponentOrchestrator.__new__(MixedOpponentOrchestrator)
        orch.wr_windows = {2: deque(maxlen=50)}
        orch.total_games = {2: 0}
        orch.ext_retire_wr = 0.99
        orch.ext_retire_min_games = 100
        orch.ext_retired = {2: False}
        orch.group_labels = {2: "ext_test"}
        orch.record_audits(fake_audits, None, 0)
        self.assertEqual(orch.total_games[2], 1)
        self.assertEqual(len(orch.wr_windows[2]), 1)
        self.assertEqual(orch.wr_windows[2][0], 1.0)

    def test_06_live_rust_v20_features_and_prefix_bit_identity(self) -> None:
        kw = dict(
            n_envs=6,
            base_seed=20268801,
            num_threads=2,
            v18_housing=True,
            privileged=True,
            pool_fraction=0.5,
            max_decisions=2500,
            map_pool=["map0", "plan12", "plan13", "plan3a"],
            rgsc_selfplay_only=True,
        )
        e18 = arknova_rs.PpoVecEnv(**kw, collect_history=False, enc_v20=False)
        e20 = arknova_rs.PpoVecEnv(**kw, collect_history=True, enc_v20=True)
        e18.set_group_fractions([(1, 0.5)], immediate=True)
        e20.set_group_fractions([(1, 0.5)], immediate=True)

        l18 = PinnedStagingBuffer(6, encoder_version=18, privileged=True, pin_memory=False, enc_v20=False)
        o18 = PinnedStagingBuffer(6, encoder_version=18, privileged=False, pin_memory=False, enc_v20=False)
        l20 = PinnedStagingBuffer(6, encoder_version=18, privileged=True, pin_memory=False, enc_v20=True)
        o20 = PinnedStagingBuffer(6, encoder_version=18, privileged=False, pin_memory=False, enc_v20=True)

        r18 = e18.encode_initial_into(l18.rust_dict, o18.rust_dict)
        r20 = e20.encode_initial_into(l20.rust_dict, o20.rust_dict)
        n_l, m_l, pk_l, n_o, m_o, pk_o, meta20 = r20
        self.assertEqual(r18[:6], r20[:6])
        self.assertNotIn("v20_global", r18[6])
        self.assertEqual(meta20["v20_global"].shape, (n_l, V20_GLOBAL_DIM))
        self.assertEqual(meta20["opp_v20_global"].shape, (n_o, V20_GLOBAL_DIM))
        self.assertEqual(meta20["pub_history"].shape, (n_l, PUB_HISTORY_DIM))
        self.assertEqual(meta20["opp_pub_history"].shape, (n_o, PUB_HISTORY_DIM))

        np.testing.assert_array_equal(l18.scalars[:n_l].numpy(), l20.scalars[:n_l].numpy())
        se18 = l18.packed_set_extras[: n_l * pk_l * 9].numpy().reshape(n_l, pk_l, 9)
        se20 = l20.packed_set_extras[: n_l * pk_l * SET_EXTRA_V20].numpy().reshape(n_l, pk_l, SET_EXTRA_V20)
        np.testing.assert_array_equal(se18, se20[:, :, :9])
        np.testing.assert_array_equal(l18.maps_dyn[:n_l].numpy(), l20.maps_dyn[:n_l, :, :, :13].numpy())
        np.testing.assert_array_equal(l18.option_numbers[:m_l].numpy(), l20.option_numbers[:m_l, :15].numpy())

        rng = np.random.default_rng(314)
        saw_proj_tier = False
        saw_map_v20 = False
        saw_opt_delta = False
        saw_v20_global = False
        saw_pub_hist = False
        for _ in range(40):
            c_l = l20.counts[:n_l].numpy() if n_l > 0 else np.empty((0,), dtype=np.int32)
            c_o = o20.counts[:n_o].numpy() if n_o > 0 else np.empty((0,), dtype=np.int32)
            act_l = np.array([int(rng.integers(0, max(1, int(c)))) for c in c_l], dtype=np.int32)
            act_o = np.array([int(rng.integers(0, max(1, int(c)))) for c in c_o], dtype=np.int32)
            r18 = e18.step_and_encode_dual_into(act_l, act_o, l18.rust_dict, o18.rust_dict)
            r20 = e20.step_and_encode_dual_into(act_l, act_o, l20.rust_dict, o20.rust_dict)
            n_l, m_l, pk_l, n_o, m_o, pk_o, smeta20 = r20
            self.assertEqual(r18[:6], r20[:6])
            if n_l > 0:
                np.testing.assert_array_equal(l18.scalars[:n_l].numpy(), l20.scalars[:n_l].numpy())
                se20 = l20.packed_set_extras[: n_l * pk_l * SET_EXTRA_V20].numpy().reshape(n_l, pk_l, SET_EXTRA_V20)
                if np.abs(se20[:, :, 9:]).max() > 0:
                    saw_proj_tier = True
                if l20.maps_dyn[:n_l, :, :, 13:].numpy().max() > 0:
                    saw_map_v20 = True
                if m_l > 0 and np.abs(l20.option_numbers[:m_l, 15:].numpy()).max() > 0:
                    saw_opt_delta = True
                nxt = smeta20["next"]
                if np.abs(nxt["v20_global"]).max() > 0:
                    saw_v20_global = True
                if np.abs(nxt["pub_history"]).max() > 0:
                    saw_pub_hist = True
        self.assertTrue(saw_proj_tier)
        self.assertTrue(saw_v20_global)
        self.assertTrue(saw_pub_hist)
        self.assertTrue(saw_opt_delta or saw_map_v20)

        b20 = PinnedStagingBuffer(6, encoder_version=18, privileged=True, option_cap=64, pin_memory=False, enc_v20=True)
        bn, _, bmeta = e20.encode_all_for_bootstrap_into(b20.rust_dict)
        self.assertEqual(bn, 6)
        self.assertEqual(bmeta["v20_global"].shape, (6, V20_GLOBAL_DIM))
        self.assertEqual(bmeta["pub_history"].shape, (6, PUB_HISTORY_DIM))

    def test_07_real_45b_graft_v20_exact_zero_drift_and_grads(self) -> None:
        m45 = self._load_45b()
        m45_v20, changed = graft_v20(m45, device=DEV, enc_v20=True, use_v20_public_history=True)
        self.assertTrue(changed)
        self.assertTrue(m45_v20.enc_v20 and m45_v20.use_v20_public_history)
        self.assertEqual(m45_v20.set_extra_dim, SET_EXTRA_V20)
        self.assertEqual(m45_v20.map_dyn_dim, MAP_DYN_V20)
        self.assertEqual(m45_v20.opt_num_dim, OPT_NUMBERS_V20)
        self.assertEqual(m45_v20.v20_side_dim, V20_GLOBAL_DIM + V20_HISTORY_DIM)

        same_m, ch2 = graft_v20(m45_v20, device=DEV, enc_v20=True, use_v20_public_history=True)
        self.assertFalse(ch2)
        self.assertIs(same_m, m45_v20)

        batch_v20 = _make_synthetic_batch(b=4, enc_v20=True, with_history=True, seed=202, v20_scale=50.0)
        batch_v18 = {
            k: (
                v[:, :, :9] if k == "packed_set_extras"
                else v[:, :, :, :13] if k == "maps_dyn"
                else v[:, :15] if k == "option_numbers"
                else v
            )
            for k, v in batch_v20.items()
            if k not in ("v20_global", "pub_history")
        }

        m45.eval()
        m45_v20.eval()
        with torch.no_grad():
            lp_18_a, vw_18_a, vm_18_a = m45.forward_act(batch_v18, pack_len=16, need_value=True)
            # T0-6 strict guard: legacy v18 model MUST reject raw v20 batch (no silent drop/truncation)!
            with self.assertRaises(ValueError):
                m45.forward_act(batch_v20, pack_len=16, need_value=True)
            from python.ppo.model_ppo import slice_v20_batch_to_v18
            lp_18_b, vw_18_b, vm_18_b = m45.forward_act(slice_v20_batch_to_v18(batch_v20), pack_len=16, need_value=True)
            self.assertEqual(float((lp_18_a - lp_18_b).abs().max().item()), 0.0)
            self.assertEqual(float((vw_18_a - vw_18_b).abs().max().item()), 0.0)
            self.assertEqual(float((vm_18_a - vm_18_b).abs().max().item()), 0.0)

            lp_20, vw_20, vm_20 = m45_v20.forward_act(batch_v20, pack_len=16, need_value=True)
            self.assertEqual(float((lp_20 - lp_18_a).abs().max().item()), 0.0)
            self.assertEqual(float((vw_20 - vw_18_a).abs().max().item()), 0.0)
            self.assertEqual(float((vm_20 - vm_18_a).abs().max().item()), 0.0)

            fv_18_w, fv_18_m = m45.forward_value(batch_v18, pack_len=16)
            fv_20_w, fv_20_m = m45_v20.forward_value(batch_v20, pack_len=16)
            self.assertEqual(float((fv_20_w - fv_18_w).abs().max().item()), 0.0)
            self.assertEqual(float((fv_20_m - fv_18_m).abs().max().item()), 0.0)

            tr_18 = m45.forward_train(batch_v18, pack_len=16, compute_obs_value=False, compute_value=True)
            tr_20 = m45_v20.forward_train(batch_v20, pack_len=16, compute_obs_value=False, compute_value=True)
            self.assertEqual(float((tr_20["logp"] - tr_18["logp"]).abs().max().item()), 0.0)
            self.assertEqual(float((tr_20["val_pred"] - tr_18["val_pred"]).abs().max().item()), 0.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v20_45b.pt"
            ema = ModelEMA(m45_v20, decay=0.996, extra_fast_prefixes=tuple(f"{x}." for x in V20_SIDE_PREFIXES))
            save_ppo_checkpoint(p, m45_v20, ema=ema, meta={"test": "v20"})
            reloaded, _ = load_ppo_checkpoint(p, DEV, use_ema=True)
            self.assertTrue(reloaded.enc_v20 and reloaded.use_v20_public_history)
            with torch.no_grad():
                lp_r, vw_r, _ = reloaded.forward_act(batch_v20, pack_len=16, need_value=True)
            self.assertEqual(float((lp_r - lp_18_a).abs().max().item()), 0.0)
            self.assertEqual(float((vw_r - vw_18_a).abs().max().item()), 0.0)

        opt, _ = build_ppo_optimizer(
            m45_v20, lr=1e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=DEV, train_obs_value=False, split_pol_val=True
        )
        pol_ids = {id(p) for g in opt.param_groups if g.get("role") == "pol" for p in g["params"]}
        val_ids = {id(p) for g in opt.param_groups if g.get("role") == "val" for p in g["params"]}
        for p in m45_v20.pol_v20_side.parameters():
            self.assertIn(id(p), pol_ids)
        for p in m45_v20.value_trunk_v20_side.parameters():
            self.assertIn(id(p), val_ids)

        m45_v20.train()
        out = m45_v20.forward_train(batch_v20, pack_len=16, compute_obs_value=False, compute_value=True)
        loss = out["logp"].pow(2).mean() + out["val_pred"].pow(2).mean()
        loss.backward()
        self.assertGreater(float(m45_v20.card_context.weight.grad[:, 9:18].abs().max().item()), 0.0)
        self.assertGreater(float(m45_v20.map_cell.weight.grad[:, 13:21].abs().max().item()), 0.0)
        self.assertEqual(OPT_NUMBERS_V20, 34)
        self.assertGreater(float(m45_v20.opt_dense.weight.grad[:, 15:OPT_NUMBERS_V20].abs().max().item()), 0.0)
        self.assertGreater(float(m45_v20.pol_v20_side[-1].weight.grad.abs().max().item()), 0.0)
        self.assertGreater(float(m45_v20.value_trunk_v20_side[-1].weight.grad.abs().max().item()), 0.0)

    def test_08_live_e2e_eval_ladder_and_ppo_update_mixed_v20_vs_v18(self) -> None:
        m45 = self._load_45b()
        m45_v20, _ = graft_v20(m45, device=DEV, enc_v20=True, use_v20_public_history=True)
        m45_v20.eval()

        res_45 = eval_rust_h2h(
            m45_v20, "ppo", m45, "ppo", DEV,
            n_deals=2, seed_base=20269901, use_bf16=False, num_threads=2,
            map_pool=["map0", "plan12"],
        )
        self.assertEqual(res_45["failed"], 0)
        self.assertEqual(res_45["truncated"], 0)
        self.assertEqual(res_45["paired_vp"], 0.0)
        self.assertEqual(res_45["wins"], res_45["losses"])

        if CKPT_19.is_file():
            m19, _ = load_ppo_checkpoint(CKPT_19, DEV, use_ema=True)
            res_19 = eval_rust_h2h(
                m45_v20, "ppo", m19, "ppo", DEV,
                n_deals=1, seed_base=20269905, use_bf16=False, num_threads=2,
                map_pool=["plan13"],
            )
            self.assertEqual(res_19["failed"], 0)
            self.assertEqual(res_19["truncated"], 0)

        env = PipelinedPpoCollector(
            envs_per_pool=8,
            base_seed=20269911,
            num_threads=2,
            encoder_version=18,
            privileged=True,
            pool_fraction=0.5,
            max_decisions=2500,
            device=DEV,
            init_pool_active=True,
            num_pools=2,
            map_pool=["map0", "plan12", "plan13", "plan3a"],
            map_weights=[],
            pack_len_align=16,
            collect_inc_aux=True,
            rgsc_restart_prob=0.30,
            rgsc_min_turn=12,
            rgsc_max_turn=30,
            rgsc_max_buf=64,
            rgsc_selfplay_only=True,
            collect_history=True,
            enc_v20=True,
        )
        buf = GpuRolloutBuffer(
            max_steps=2 * 8 * 6 + 16,
            device=DEV,
            encoder_version=18,
            privileged=True,
            pack_len_align=16,
            collect_inc_aux=True,
            collect_history=True,
            enc_v20=True,
            collect_v20=True,
        )
        opt, _ = build_ppo_optimizer(
            m45_v20, lr=1e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=DEV, train_obs_value=False, split_pol_val=True
        )
        env.set_group_fractions([(1, 0.5)], immediate=True)
        opp_dict = {1: m45}
        env.collect_rollout(
            buf,
            m45_v20,
            opp_dict,
            horizon=6,
            use_bf16=False,
            gamma=0.999,
            lam=0.97,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=True,
            collect_inc_aux=True,
            collect_history=True,
        )
        n_s = buf.cur_steps
        self.assertGreater(n_s, 0)
        self.assertTrue(buf._v20_global_staged and buf._pub_history_staged and buf.pub_history_gpu is not None)
        ph_diff = float(np.abs(buf._pub_history_buf[:n_s].numpy() - buf.step_pub_history_cpu[:n_s]).max())
        self.assertLess(ph_diff, 1e-6)

        anchor = m45
        anchor.fixed_board_id = None
        u_stats = ppo_update(
            m45_v20,
            opt,
            buf,
            np.random.default_rng(123),
            minibatch_size=32,
            epochs=1,
            surrogate="ppo",
            clip_eps=0.2,
            dual_clip=3.0,
            target_kl=0.03,
            ent_coef=0.002,
            build_ent_scale=0.15,
            upgrade_ent_mult=1.0,
            val_coef=0.5,
            mgn_coef=0.25,
            obs_val_coef=0.0,
            aux_coef=0.02,
            max_grad_norm=0.5,
            use_bf16=False,
            inc_aux_world_coef=0.05,
            anchor_net=anchor,
            anchor_kl_coef=0.04,
            clutch_turn_weighting=True,
        )
        self.assertTrue(np.isfinite(u_stats["anchor_kl"]) and u_stats["anchor_kl"] >= 0.0)
        self.assertGreater(float(m45_v20.pol_v20_side[-1].weight.abs().max().item()), 0.0)
        self.assertGreater(float(m45_v20.value_trunk_v20_side[-1].weight.abs().max().item()), 0.0)

        env.collect_rollout(
            buf,
            m45_v20,
            opp_dict,
            horizon=3,
            use_bf16=False,
            gamma=0.999,
            lam=0.97,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=True,
            collect_inc_aux=True,
            collect_history=False,
        )
        self.assertTrue(buf._pub_history_staged and buf.pub_history_gpu is not None)

    def test_09_strict_v20_guard_diff_lr_and_macro_search_v20_parity(self) -> None:
        from python.search.run_macro_v5 import build_v5_macro_spec, run_macro_v5_h2h, run_single_macro_search

        self.assertEqual(OPT_NUMBERS_V20, 34)
        m45 = self._load_45b()
        m45_v20, _ = graft_v20(m45, device=DEV, enc_v20=True, use_v20_public_history=True)
        m45_v20.eval()
        self.assertEqual(m45_v20.opt_num_dim, 34)

        # 1. strict_v20_inputs=True MUST raise ValueError on all 5 silent zero-padding vectors!
        batch_full = _make_synthetic_batch(b=2, enc_v20=True, with_history=True, seed=909, v20_scale=5.0)
        m45_v20.strict_v20_inputs = True
        try:
            with torch.no_grad():
                lp_ok, vw_ok, _ = m45_v20.forward_act(batch_full, pack_len=16, need_value=True)
                self.assertTrue(torch.isfinite(lp_ok).all() and torch.isfinite(vw_ok).all())

            bad_md = dict(batch_full)
            bad_md["maps_dyn"] = batch_full["maps_dyn"][:, :, :, :13]
            with self.assertRaises(ValueError):
                m45_v20.forward_act(bad_md, pack_len=16, need_value=False)

            bad_se = dict(batch_full)
            bad_se["packed_set_extras"] = batch_full["packed_set_extras"][:, :, :9]
            with self.assertRaises(ValueError):
                m45_v20.forward_act(bad_se, pack_len=16, need_value=False)

            bad_on = dict(batch_full)
            bad_on["option_numbers"] = batch_full["option_numbers"][:, :15]
            with self.assertRaises(ValueError):
                m45_v20.forward_act(bad_on, pack_len=16, need_value=False)

            bad_vg = {k: v for k, v in batch_full.items() if k != "v20_global"}
            with self.assertRaises(ValueError):
                m45_v20.forward_act(bad_vg, pack_len=16, need_value=False)

            bad_ph = {k: v for k, v in batch_full.items() if k != "pub_history"}
            with self.assertRaises(ValueError):
                m45_v20.forward_act(bad_ph, pack_len=16, need_value=False)
        finally:
            m45_v20.strict_v20_inputs = False

        # 2. Verify differential LR param groups (--v20-lr-mult)
        opt_diff, _ = build_ppo_optimizer(
            m45_v20,
            lr=1e-5,
            val_lr_mult=1.0,
            weight_decay=1e-4,
            fused_adam=False,
            device=DEV,
            train_obs_value=False,
            split_pol_val=True,
            v20_lr_mult=15.0,
        )
        v20_pol_groups = [g for g in opt_diff.param_groups if g.get("role") == "v20_pol"]
        v20_val_groups = [g for g in opt_diff.param_groups if g.get("role") == "v20_val"]
        self.assertTrue(len(v20_pol_groups) >= 1 and len(v20_val_groups) >= 1)
        self.assertAlmostEqual(float(v20_pol_groups[0]["lr"]), 1.5e-4, places=9)
        self.assertAlmostEqual(float(v20_val_groups[0]["lr"]), 1.5e-4, places=9)

        # 3. Live MacroH2HRunner mixed-schema parity (packed + unpacked): graft_v20(4.5B) vs base 4.5B
        spec_tiny_a = build_v5_macro_spec(
            preset="light",
            max_seats=2,
            v18_housing=True,
            enc_v20=True,
            collect_history=True,
            overrides={
                "num_worlds": 2,
                "horizon_turns": 1,
                "max_rollout_steps": 12,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 2,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 8,
            },
        )
        spec_tiny_b = build_v5_macro_spec(
            preset="light",
            max_seats=2,
            v18_housing=True,
            enc_v20=False,
            collect_history=False,
            overrides={
                "num_worlds": 2,
                "horizon_turns": 1,
                "max_rollout_steps": 12,
                "max_cands": 2,
                "opening_worlds": 2,
                "opening_horizon_turns": 2,
                "opening_max_cands": 2,
                "endgame_worlds": 2,
                "endgame_horizon_turns": 8,
            },
        )
        # Reference baseline (base 4.5B vs base 4.5B) on identical seed_base & det_seed:
        # MacroH2HRunner uses distinct per-game det_seeds across swapped seats, so exact
        # Step-0 parity means (v20 vs base) MUST match (base vs base) bit-for-bit on every game!
        res_ref = run_macro_v5_h2h(
            "test_v20_macro_ref_v18",
            m45,
            m45,
            DEV,
            spec_a=spec_tiny_b,
            spec_b=spec_tiny_b,
            n_deals=1,
            seed_base=20269961,
            num_threads=2,
            max_batch_size=128,
            use_bf16=False,
            use_packed_obs=True,
            cuda_graph=False,
            map_pool=["map0"],
        )
        self.assertEqual(res_ref["failed"], 0)
        self.assertEqual(res_ref["truncated"], 0)
        for use_packed in (True, False):
            res = run_macro_v5_h2h(
                f"test_v20_macro_packed_{use_packed}",
                m45_v20,
                m45,
                DEV,
                spec_a=spec_tiny_a,
                spec_b=spec_tiny_b,
                n_deals=1,
                seed_base=20269961,
                num_threads=2,
                max_batch_size=128,
                use_bf16=False,
                use_packed_obs=use_packed,
                cuda_graph=False,
                map_pool=["map0"],
            )
            self.assertEqual(res["failed"], 0, f"MacroH2H failed (packed={use_packed})")
            self.assertEqual(res["truncated"], 0, f"MacroH2H truncated (packed={use_packed})")
            self.assertEqual(res["paired_vp"], res_ref["paired_vp"], f"paired_vp mismatch vs v18 ref (packed={use_packed})")
            self.assertEqual(res["wins"], res_ref["wins"])
            self.assertEqual(res["losses"], res_ref["losses"])

        # 4. Live single-move MacroSearcher (`run_macro_v5_search`) on v20+hist model (packed + unpacked)
        env = arknova_rs.ParityEnv(seed=20269971, use_py_rng=False, map_name="map0")
        for _ in range(14):
            if env.is_over():
                break
            keys = env.legal_keys_json()
            if not keys:
                break
            env.step_by_key_json(keys[0])
        for use_packed in (True, False):
            s_res, s_tel = run_single_macro_search(
                env,
                m45_v20,
                spec_tiny_a,
                DEV,
                det_seed=20269971,
                num_threads=2,
                max_batch_size=128,
                use_bf16=False,
                use_packed_obs=use_packed,
            )
            self.assertIsInstance(s_res, dict)
            self.assertGreater(int(s_tel["batches"]), 0)



    def test_10_redteam_p0_p1_remediations(self) -> None:
        """Comprehensive regression gate covering RT-03..RT-10, RT-14, RT-15, RT-21."""
        import subprocess
        import tempfile
        from python.ppo.buffers import StratifiedPFSPLeague
        from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner
        from python.ppo.model_ppo import (
            FastArkNovaPPONet,
            ModelEMA,
            compute_feature_hash,
            export_vsearch_trunk_as_base_world,
            graft_v20,
            load_ppo_checkpoint,
            save_ppo_checkpoint,
        )
        from python.ppo.train_ppo import _collect_model_health_stats

        # 1. RT-08: compute_feature_hash discriminates v18 vs v20 vs v20+hist AND keeps v18 bit-identical
        h_v18 = compute_feature_hash(18, 2)
        h_v18_explicit = compute_feature_hash(18, 2, enc_v20=False, use_v20_public_history=False)
        h_v20 = compute_feature_hash(18, 2, enc_v20=True, use_v20_public_history=False)
        h_v20h = compute_feature_hash(18, 2, enc_v20=True, use_v20_public_history=True)
        self.assertEqual(h_v18, h_v18_explicit)
        self.assertNotEqual(h_v18, h_v20)
        self.assertNotEqual(h_v20, h_v20h)

        # 2. RT-08: ParityEnv.encode_v17(enc_v20=True, collect_history=True) exposes v20 tensors
        env = arknova_rs.ParityEnv(seed=20269981, use_py_rng=False, map_name="map0")
        for _ in range(14):
            if env.is_over():
                break
            ks = env.legal_keys_json()
            if not ks:
                break
            env.step_by_key_json(ks[0])
        enc = env.encode_v17(privileged=False, v18_housing=True, enc_v20=True, collect_history=True)
        self.assertIn("v20_global", enc)
        self.assertIn("pub_history", enc)
        self.assertEqual(enc["v20_global"].shape, (1, 70))
        self.assertEqual(enc["pub_history"].shape, (1, 128))
        self.assertEqual(enc["set_extras"].shape[-1], 18)
        self.assertEqual(enc["maps_dyn"].shape[-1], 21)
        self.assertEqual(enc["option_numbers"].shape[-1], 34)

        # 3. RT-03: enc_v20 wired into obs_value_trunk, obs_belief_trunk, and vsearch_trunk (0-leak!)
        torch.manual_seed(123)
        net = FastArkNovaPPONet(
            encoder_version=18,
            set_encoder="set_film",
            set_attention=1,
            set_queries=8,
            card_dim=32,
            word_dim=16,
            state_dim=64,
            option_dim=32,
            pol_hidden=32,
            trunk_hidden=64,
            trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            privileged_value=True,
            use_obs_value=True,
            use_obs_belief=True,
            use_obs_history=True,
            use_obs_opp_intent=True,
            use_vsearch=True,
            vsearch_use_trunk=True,
            vsearch_use_res=False,
            enc_v20=True,
            use_v20_public_history=True,
        ).eval()
        self.assertIsNotNone(net.obs_val_v20_side)
        self.assertIsNotNone(net.obs_belief_v20_side)
        self.assertIsNotNone(net.vsearch_v20_side)
        # Non-zero init on side heads so we prove active sensitivity to v20_global/pub_history AND 0-leak to priv_*!
        with torch.no_grad():
            g = torch.Generator().manual_seed(12345)
            net.obs_val_v20_side[-1].weight.copy_(
                torch.randn(net.obs_val_v20_side[-1].weight.shape, generator=g) * 0.05
            )
            net.obs_belief_v20_side[-1].weight.copy_(
                torch.randn(net.obs_belief_v20_side[-1].weight.shape, generator=g) * 0.05
            )
            net.vsearch_v20_side[-1].weight.copy_(
                torch.randn(net.vsearch_v20_side[-1].weight.shape, generator=g) * 0.05
            )
        enc_p = env.encode_v17(privileged=True, v18_housing=True, enc_v20=True, collect_history=True)
        tb = {k: torch.from_numpy(np.asarray(v)) for k, v in enc_p.items()}
        tb_scr = dict(tb)
        tb_scr["priv_sets"] = torch.zeros_like(tb["priv_sets"])
        tb_scr["priv_positions"] = torch.rand_like(tb["priv_positions"]) * 5.0
        tb_scr["priv_scalars"] = torch.randn_like(tb["priv_scalars"]) * 10.0
        tb_alt_v20 = dict(tb)
        tb_alt_v20["v20_global"] = tb["v20_global"] + 1.5
        tb_alt_v20["pub_history"] = tb["pub_history"] + 0.75
        with torch.no_grad():
            vo1, mo1 = net.forward_value(tb, obs_only=True)
            vo2, mo2 = net.forward_value(tb_scr, obs_only=True)
            vo3, _ = net.forward_value(tb_alt_v20, obs_only=True)
            self.assertEqual(float((vo1 - vo2).abs().max().item()), 0.0)
            self.assertEqual(float((mo1 - mo2).abs().max().item()), 0.0)
            self.assertGreater(float((vo1 - vo3).abs().max().item()), 1e-5)

            bf1, bh1, ve1, oi1 = net.forward_obs_belief(tb, return_opp_intent=True)
            bf2, bh2, ve2, oi2 = net.forward_obs_belief(tb_scr, return_opp_intent=True)
            bf3, _, _, _ = net.forward_obs_belief(tb_alt_v20, return_opp_intent=True)
            self.assertEqual(float((bf1 - bf2).abs().max().item()), 0.0)
            self.assertEqual(float((bh1 - bh2).abs().max().item()), 0.0)
            self.assertEqual(float((ve1 - ve2).abs().max().item()), 0.0)
            self.assertEqual(float((oi1 - oi2).abs().max().item()), 0.0)
            self.assertGreater(float((bf1 - bf3).abs().max().item()), 1e-5)

            vs1, _ = net.forward_value(tb, obs_only=False, use_vsearch=True)
            vs3, _ = net.forward_value(tb_alt_v20, obs_only=False, use_vsearch=True)
            self.assertGreater(float((vs1 - vs3).abs().max().item()), 1e-5)
            promoted = export_vsearch_trunk_as_base_world(net)
            vp1, _ = promoted.forward_value(tb, obs_only=False)
            self.assertLess(float((vs1 - vp1).abs().max().item()), 1e-6)

        # Save + reload verifies feature_hash round-trip & rejects mismatched hash!
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v20_test.pt"
            save_ppo_checkpoint(ck, net)
            net_loaded, _ = load_ppo_checkpoint(ck, torch.device("cpu"), use_ema=False)
            self.assertEqual(net_loaded.feature_hash, h_v20h)
            raw = torch.load(str(ck), map_location="cpu", weights_only=False)
            raw["feature_hash"] = h_v18  # stale v18 hash MUST be rejected!
            ck_bad = Path(td) / "v20_bad_hash.pt"
            torch.save(raw, ck_bad)
            with self.assertRaises(ValueError):
                load_ppo_checkpoint(ck_bad, torch.device("cpu"), use_ema=False)

        # 4. RT-05: CudaGraphRolloutRunner refuses silent zero-padding for missing v20_global / pub_history
        cg = CudaGraphRolloutRunner(net, use_bf16=False)
        sbuf_dummy = {"v20_global": torch.zeros((2, 70)), "pub_history": torch.zeros((2, 128))}
        tb_missing_vg = {
            "scalars": torch.zeros((2, 493)),
            "context": torch.zeros((2, 2), dtype=torch.int16),
            "maps_dyn": torch.zeros((2, 2, 58, 21), dtype=torch.uint8),
            "maps_bid": torch.zeros((2, 2), dtype=torch.int16),
            "packed_card_ids": torch.zeros((2, 4), dtype=torch.int16),
            "packed_set_extras": torch.zeros((2, 4, 18)),
            "packed_slot_kind": torch.zeros((2, 4), dtype=torch.uint8),
            "pub_history": torch.zeros((2, 128)),
        }
        with self.assertRaises(ValueError):
            cg._fill_static_bucket(
                {**tb_missing_vg, **sbuf_dummy},
                tb_missing_vg,
                b=2,
                pk=4,
                b_pad=2,
                pk_pad=4,
                include_priv=False,
            )

        # 5. RT-06 & RT-07: _collect_model_health_stats includes v20 metrics & ModelEMA extra_fast_slices works!
        hstats = _collect_model_health_stats(net)
        for k in ("v20_pol_side_rms", "v20_val_side_rms", "v20_cc_rms", "v20_mc_rms", "v20_od_rms"):
            self.assertIn(k, hstats)
        ema = ModelEMA(
            net,
            decay=0.996,
            init_updates=1000,
            extra_fast_prefixes=("pol_v20_side.", "value_trunk_v20_side."),
            extra_fast_slices=(
                ("card_context.weight", (slice(None), slice(9, 18))),
                ("map_cell.weight", (slice(None), slice(13, 21))),
                ("opt_dense.weight", (slice(None), slice(15, 34))),
            ),
        )
        with torch.no_grad():
            net.card_context.weight.fill_(1.0)
            ema.ema.card_context.weight.zero_()
        ema.update(net)
        # Pretrained cols [:9] track at slow d_main=0.996 (~0.004); grafted cols [9:18] track at fast d_obs=2/11 (~0.818)!
        slow_val = float(ema.ema.card_context.weight[:, :9].mean().item())
        fast_val = float(ema.ema.card_context.weight[:, 9:18].mean().item())
        self.assertLess(slow_val, 0.01)
        self.assertGreater(fast_val, 0.50)

        # 6. RT-10: StratifiedPFSPLeague prioritizes unplayed snapshots & attributes games across rotations!
        league = StratifiedPFSPLeague(recent_cap=6, milestone_cap=6, seed=99)
        s1 = league.add_ema_snapshot(net, 1_000_000, milestone=False)
        s2 = league.add_ema_snapshot(net, 2_000_000, milestone=True)
        s3 = league.add_ema_snapshot(net, 3_000_000, milestone=False)
        opp_shell = FastArkNovaPPONet(**dict(net.cfg)).eval()
        # First sample MUST pick unplayed milestone s2!
        c1 = league.sample_and_load_opponent(opp_shell, torch.device("cpu"))
        assert c1 is not None and c1.snap_id == s2
        # Rotate BEFORE s2's games finish; next sample picks one of remaining unplayed {s1, s3}!
        c2 = league.sample_and_load_opponent(opp_shell, torch.device("cpu"))
        assert c2 is not None and c2.snap_id in (s1, s3)
        # Games from s2 finish late -> record_vs_snap credits s2 accurately!
        self.assertTrue(league.record_vs_snap(s2, 4.0, 10))
        self.assertEqual(league.milestones[0].games_played, 10)
        self.assertEqual(c2.games_played, 0)

        # 7. RT-09: train_ppo.py hard-rejects sacred Holdout seeds [20261209..1299] & [20262000..4499]!
        for bad_flag, bad_seed in (("--seed", "20262105"), ("--dev-seed-base", "20261250")):
            proc = subprocess.run(
                [sys.executable, str(_REPO / "python/ppo/train_ppo.py"), "--run-dir", "/tmp/rt09_guard_test", bad_flag, bad_seed],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"train_ppo MUST reject {bad_flag}={bad_seed}")
            self.assertIn("SACRED HOLDOUT", proc.stderr + proc.stdout)

        # 8. RT-04: MacroSearcher explicit pub_history preserves non-zero opp_hist & build_per_bucket works!
        spec_b2 = {
            "kind": "macro",
            "num_worlds": 2,
            "horizon_turns": 2,
            "max_cands": 2,
            "skip_p1_thresh": 0.9999,
            "enc_v20": True,
            "collect_history": True,
            "build_per_bucket": 2,
        }
        custom_root_h = np.full((128,), 0.25, dtype=np.float32)
        custom_opp_h = np.full((128,), 0.75, dtype=np.float32)
        ms_exp = arknova_rs.MacroSearcher(
            env, spec_b2, det_seed=42, num_threads=1, max_batch_size=32,
            pub_history=custom_root_h, opp_pub_history=custom_opp_h,
        )
        got = ms_exp.next_batch()
        assert got is not None
        _k0, b0 = got
        self.assertTrue(np.allclose(b0["pub_history"][0], custom_root_h))
        # RT-39 fail-fast: passing pub_history WITHOUT opp_pub_history when collect_history=True MUST raise ValueError!
        with self.assertRaises(ValueError):
            arknova_rs.MacroSearcher(
                env, spec_b2, det_seed=42, num_threads=1, max_batch_size=32,
                pub_history=custom_root_h,
            )
        # RT-45 interval overlap: --dev-seed-base 20261300 --eval-deals 800 spans 20261300..20262099 -> MUST reject!
        proc_ov = subprocess.run(
            [sys.executable, str(_REPO / "python/ppo/train_ppo.py"), "--run-dir", "/tmp/rt45_ov_test", "--dev-seed-base", "20261300", "--eval-deals", "800"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc_ov.returncode, 0)
        self.assertIn("SACRED HOLDOUT", proc_ov.stderr + proc_ov.stdout)
        # RT-45 distill_21 Holdout guard
        proc_d21 = subprocess.run(
            [sys.executable, str(_REPO / "python/ppo/distill_21.py"), "--run-dir", "/tmp/rt45_d21_test", "--t-main", "x", "--t-bu", "y", "--seed", "20262100"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc_d21.returncode, 0)
        self.assertIn("SACRED HOLDOUT", proc_d21.stderr + proc_d21.stdout)
        # RT-29: ModelEMA.slice_updates persists across save_ppo_checkpoint!
        self.assertGreater(ema.slice_updates, 0)
        with tempfile.TemporaryDirectory() as td_sl:
            ck_sl = Path(td_sl) / "ema.pt"
            save_ppo_checkpoint(ck_sl, net, ema=ema)
            raw_sl = torch.load(str(ck_sl), map_location="cpu", weights_only=False)
            self.assertEqual(int(raw_sl.get("ema_slice_updates", -1)), int(ema.slice_updates))


if __name__ == "__main__":
    unittest.main(verbosity=2)
