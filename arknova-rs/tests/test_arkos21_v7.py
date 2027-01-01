#!/usr/bin/env python3
"""Comprehensive verification suite for Arkos 2.1 (/root/arknova-rs-v7):
  1. M6-Pro (~32.77M default / ~32.99M with bounded --use-option-film) & M6-Pro-CE-Lite (~33.8M),
     multi-map `fixed_board_id=None`, HL-Gauss, bounded OptionFiLM
  2. --ban-upgrade-card hard mask (n_keep>=1 safety, save/load roundtrip, deepcopy/PFSP propagation,
     unbanned learner isolation)
  3. distill_21.py DualTeacherRouter (default conflict-free deterministic_map + opt-in random_hash,
     Stage 1a consistency, Stage 1b dynamic branch zero-OOD + B4 dual-upgrade routing, B5 matched
     bootstrap, B6 drain_audits, full rollout + HL-Gauss distill_update_21 across beta=1.0/0.5/0.0)
  4. CudaGraphRolloutRunner (0-fallback on CUDA; graceful eager parity fallback on CPU)
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "py_ext") not in sys.path:
    sys.path.insert(0, str(_REPO / "py_ext"))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from python.gpu_lock import gpu_heavy_lock  # noqa: E402
from python.ppo.buffers import GpuRolloutBuffer  # noqa: E402
from python.ppo.distill_20m import (  # noqa: E402
    MAP_NAME_TO_IDX,
    ORACLE_MAP_NAMES_25,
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
    distill_update_21,
    route_dual_teachers,
)
from python.ppo.model_ppo import (  # noqa: E402
    FastArkNovaPPONet,
    ModelEMA,
    encode,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (  # noqa: E402
    CudaGraphRolloutRunner,
    PipelinedPpoCollector,
    build_ppo_optimizer,
)


def _build_m5_v4_20m_dummy() -> FastArkNovaPPONet:
    return FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=128,
        word_dim=32,
        state_dim=384,
        option_dim=192,
        pol_hidden=256,
        trunk_hidden=1024,
        trunk_blocks=4,
        val_trunk_hidden=640,
        val_trunk_blocks=3,
        set_encoder="count_set",
        set_attention=1,
        set_queries=16,
        set_count_queries=4,
        count_set_q_bias_init=-1.5,
        syn_mix_mult=4,
        attention_heads=4,
        map_cell_dim=64,
        hex_gnn_layers=2,
        hex_use_3hop=True,
        hex_pure_rings=True,
        map_layer_scale=False,
        map_use_norm=False,
        map_out_norm=True,
        use_hex_state_film=True,
        use_global_token=True,
        use_swiglu=False,
        hex_global_ctx=True,
        use_option_film=False,
        small_policy_init=True,
        assume_full_seats=True,
        value_head="mse",
        val_enc_grad_scale=0.50,
        privileged_value=True,
        use_obs_value=False,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_v19_map_features=True,
        use_policy_moe=False,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        use_cross_entity=False,
        decouple_uow_ent=True,
        fixed_board_id=None,
    )


def test_1_m6_pro_architectures(device: torch.device) -> None:
    print("[TEST 1] M6-Pro (default & bounded OptionFiLM) & M6-Pro-CE-Lite architecture specs...", flush=True)
    m_base = build_m6_pro(ce_lite=False).to(device)
    n_base = sum(p.numel() for p in m_base.parameters())
    assert 32_500_000 <= n_base <= 33_000_000, f"Unexpected default M6-Pro params: {n_base:,}"
    assert m_base.fixed_board_id is None and m_base.cfg.get("fixed_board_id") is None
    assert m_base.value_head == "hl_gauss"
    assert abs(m_base.val_enc_grad_scale - 0.10) < 1e-6
    assert m_base.use_option_film is False
    assert m_base.use_cross_entity is False
    assert m_base.ban_upgrade_word_id == -1 and m_base.ban_upgrade_card == ""

    m_film = build_m6_pro(ce_lite=False, use_option_film=True).to(device)
    n_film = sum(p.numel() for p in m_film.parameters())
    assert 32_800_000 <= n_film <= 33_200_000, f"Unexpected M6-Pro+OptionFiLM params: {n_film:,}"
    assert m_film.fixed_board_id is None and m_film.cfg.get("fixed_board_id") is None
    assert m_film.use_option_film is True and m_film.option_film_bounded is True
    assert m_film.pol_opt_gate_norm is not None
    assert m_film.pol_opt_gate is not None and float(m_film.pol_opt_gate.weight.abs().max().item()) == 0.0

    m_ce = build_m6_pro(ce_lite=True).to(device)
    n_ce = sum(p.numel() for p in m_ce.parameters())
    assert n_base < n_ce <= 34_800_000, f"Unexpected M6-Pro-CE-Lite params: {n_ce:,}"
    assert m_ce.fixed_board_id is None and m_ce.cfg.get("fixed_board_id") is None
    assert m_ce.use_cross_entity is True
    assert m_ce.cross_entity_version == 2
    assert m_ce.cross_entity_dim == 192
    assert m_ce.cross_entity_layers == 1
    assert m_ce.cross_entity_back_attn is False
    print(
        f"  PASS: M6-Pro(default)={n_base/1e6:.2f}M, M6-Pro(+boundedFiLM)={n_film/1e6:.2f}M, "
        f"M6-Pro-CE-Lite={n_ce/1e6:.2f}M (all fixed_board_id=None)",
        flush=True,
    )
    del m_base, m_film, m_ce


def test_2_ban_upgrade_mask_and_roundtrip(device: torch.device) -> None:
    print("[TEST 2] --ban-upgrade-card hard mask, n_keep>=1 safety, save/load, deepcopy...", flush=True)
    net = _build_m5_v4_20m_dummy().to(device).eval()
    sp_wid = int(encode.WORD_INDEX["sponsors"])
    bu_wid = int(encode.WORD_INDEX["build"])
    upg_wid = int(encode.WORD_INDEX["upgrade"])
    net.ban_upgrade_word_id = sp_wid
    net.ban_upgrade_card = "sponsors"

    # Build a synthetic batch with 2 states:
    #   row 0: 2 options (upgrade build, upgrade sponsors) -> sponsors MUST be masked to ~0 prob!
    #   row 1: 1 option  (upgrade sponsors ONLY)           -> n_keep>=1 safety MUST keep prob == 1.0 (no NaN!)
    b = 2
    owner = torch.tensor([0, 0, 1], dtype=torch.long, device=device)
    counts = torch.tensor([2, 1], dtype=torch.long, device=device)
    ow = torch.tensor([[upg_wid, bu_wid, 0], [upg_wid, sp_wid, 0], [upg_wid, sp_wid, 0]], dtype=torch.long, device=device)
    batch = {
        "scalars": torch.zeros((b, 493), dtype=torch.float32, device=device),
        "context": torch.zeros((b, 2), dtype=torch.long, device=device),
        "maps_dyn": torch.zeros((b, 2, 58, 13), dtype=torch.uint8, device=device),
        "maps_bid": torch.full((b, 2), 26, dtype=torch.long, device=device),
        "priv_sets": torch.zeros((b, 38), dtype=torch.long, device=device),
        "priv_positions": torch.zeros((b, 38, 1), dtype=torch.float32, device=device),
        "priv_scalars": torch.zeros((b, 21), dtype=torch.float32, device=device),
        "packed_card_ids": torch.zeros((b, 16), dtype=torch.long, device=device),
        "packed_set_extras": torch.zeros((b, 16, 9), dtype=torch.float32, device=device),
        "packed_slot_kind": torch.zeros((b, 16), dtype=torch.long, device=device),
        "option_words": ow,
        "option_cards": torch.zeros((3, 5), dtype=torch.long, device=device),
        "option_numbers": torch.zeros((3, 15), dtype=torch.float32, device=device),
        "option_cell_ids": torch.full((3, 5), encode.N_CELLS, dtype=torch.long, device=device),
        "option_packed_slots": torch.zeros((3, 5), dtype=torch.long, device=device),
        "counts": counts,
        "owner": owner,
    }
    with torch.no_grad():
        lp, vw, vm = net.forward_act(batch, pack_len=16, need_value=True)
    probs = lp.exp().cpu().tolist()
    assert torch.isfinite(lp).all(), f"Non-finite logp: {lp}"
    assert probs[0] > 0.999999 and probs[1] < 1e-12, f"Row 0 sponsors not banned: {probs[:2]}"
    assert abs(probs[2] - 1.0) < 1e-6, f"Row 1 n_keep>=1 safety failed: {probs[2]}"

    # Test save_ppo_checkpoint -> load_ppo_checkpoint + deepcopy (PFSP snapshot path)
    ema = ModelEMA(net, decay=0.996)
    assert ema.ema.ban_upgrade_card == "sponsors" and ema.ema.ban_upgrade_word_id == sp_wid
    pfsp_copy = copy.deepcopy(ema.ema)
    assert pfsp_copy.ban_upgrade_card == "sponsors" and pfsp_copy.ban_upgrade_word_id == sp_wid

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "banned.pt"
        save_ppo_checkpoint(p, net, ema=ema, meta={"total_decisions": 123})
        reloaded, meta = load_ppo_checkpoint(p, device, use_ema=True)
        assert meta.get("ban_upgrade_card") == "sponsors"
        assert reloaded.ban_upgrade_card == "sponsors" and reloaded.ban_upgrade_word_id == sp_wid
        with torch.no_grad():
            lp2, _, _ = reloaded.forward_act(batch, pack_len=16, need_value=True)
        assert (lp - lp2).abs().max().item() < 1e-5
    print(f"  PASS: row0_probs={[round(x, 6) for x in probs[:2]]}, row1_safe={probs[2]:.6f}, ckpt+PFSP roundtrip OK", flush=True)
    del net, ema, pfsp_copy, reloaded


def test_3_dual_router_and_distill21_step(device: torch.device) -> None:
    print("[TEST 3] distill_21 DualTeacherRouter (deterministic_map & random_hash) & DAgger rollout+update...", flush=True)
    # 3a. Verify conflict-free default `deterministic_map` (strictly {0, 100})
    assert DEFAULT_DUAL_MAP_BU_PCT == DETERMINISTIC_DUAL_MAP_BU_PCT
    assert len(DETERMINISTIC_DUAL_MAP_BU_PCT) == 25
    assert set(DETERMINISTIC_DUAL_MAP_BU_PCT.values()) <= {0, 100}
    n_bu_maps = sum(1 for v in DETERMINISTIC_DUAL_MAP_BU_PCT.values() if v == 100)
    assert n_bu_maps == 7, f"Expected 7 pure Build-II maps, got {n_bu_maps}"
    cut_det = build_dual_routing_thresholds(device, routing_mode="deterministic_map")

    n_ep = 1000
    ep = torch.arange(1, n_ep + 1, dtype=torch.int64, device=device)
    for mname, exp_pct in [("map0", 100), ("plan3a", 100), ("plan13", 0), ("plan1a", 0), ("plan12", 0)]:
        bid = torch.full((n_ep, 2), 26 + MAP_NAME_TO_IDX[mname], dtype=torch.long, device=device)
        sc = torch.zeros((n_ep, 493), dtype=torch.float32, device=device)
        tid_a = route_dual_teachers({"maps_bid": bid, "scalars": sc}, ep, cut_det, dynamic_branch=False)
        emp = float((tid_a == T_BU).float().mean().item()) * 100.0
        assert abs(emp - exp_pct) < 1e-6, f"Deterministic map {mname} emp={emp:.1f}% vs expected {exp_pct}%"

    # 3b. Verify opt-in legacy `random_hash` table (41.0% avg)
    assert len(RANDOM_HASH_DUAL_MAP_BU_PCT) == 25
    avg_bu_rh = sum(RANDOM_HASH_DUAL_MAP_BU_PCT.values()) / 25.0
    assert abs(avg_bu_rh - 41.0) < 1e-6, f"Expected 41.0% avg T_BU for random_hash, got {avg_bu_rh}"
    cut_rh = build_dual_routing_thresholds(device, routing_mode="random_hash")
    ep_big = torch.arange(1, 10001, dtype=torch.int64, device=device)
    for mname, exp_pct in [("map0", 60), ("plan13", 60), ("plan1a", 45), ("plan1", 25), ("plan11", 25)]:
        bid = torch.full((10000, 2), 26 + MAP_NAME_TO_IDX[mname], dtype=torch.long, device=device)
        sc = torch.zeros((10000, 493), dtype=torch.float32, device=device)
        tid_a = route_dual_teachers({"maps_bid": bid, "scalars": sc}, ep_big, cut_rh, dynamic_branch=False)
        tid_b = route_dual_teachers({"maps_bid": bid, "scalars": sc}, ep_big, cut_rh, dynamic_branch=False)
        assert torch.equal(tid_a, tid_b), "Stage 1a routing not deterministic!"
        emp = float((tid_a == T_BU).float().mean().item()) * 100.0
        assert abs(emp - exp_pct) < 2.0, f"Map {mname} emp={emp:.1f}% vs expected {exp_pct}%"

    # 3c. Check Stage 1b dynamic branch ZERO-OOD + B4 dual-upgrade invariants!
    bid_b7 = torch.full((4, 2), 26 + MAP_NAME_TO_IDX["map0"], dtype=torch.long, device=device)
    sc_dyn = torch.zeros((4, 493), dtype=torch.float32, device=device)
    sc_dyn[0, SCALAR_UPG_SP_IDX] = 1.0  # Sp2 only -> MUST be T_MAIN
    sc_dyn[1, SCALAR_UPG_BU_IDX] = 1.0
    sc_dyn[1, SCALAR_UPG_SP_IDX] = 1.0  # Bu2+Sp2  -> MUST be T_MAIN (zero OOD!)
    sc_dyn[2, SCALAR_UPG_BU_IDX] = 1.0  # Bu2 only (non-upgrade frame) -> MUST be T_BU
    sc_dyn[3, SCALAR_UPG_BU_IDX] = 1.0  # Bu2 only on Upgrade(Sponsors) ban frame -> MUST be T_MAIN (B4!)
    upg_wid = int(encode.WORD_INDEX["upgrade"])
    sp_wid = int(encode.WORD_INDEX["sponsors"])
    as_wid = int(encode.WORD_INDEX["association"])
    act_wid = int(encode.WORD_INDEX["act"])
    ow_dyn = torch.tensor(
        [
            [act_wid, as_wid, 0],
            [act_wid, as_wid, 0],
            [act_wid, as_wid, 0],
            [upg_wid, sp_wid, 0],
            [upg_wid, as_wid, 0],
        ],
        dtype=torch.long,
        device=device,
    )
    owner_dyn = torch.tensor([0, 1, 2, 3, 3], dtype=torch.long, device=device)
    tid_dyn = route_dual_teachers(
        {"maps_bid": bid_b7, "scalars": sc_dyn, "option_words": ow_dyn, "owner": owner_dyn},
        torch.tensor([1, 2, 3, 4], device=device),
        cut_det,
        dynamic_branch=True,
    )
    assert int(tid_dyn[0].item()) == T_MAIN, "up_sp=1 MUST route to T_MAIN"
    assert int(tid_dyn[1].item()) == T_MAIN, "up_bu=1 & up_sp=1 MUST route to T_MAIN (zero OOD)"
    assert int(tid_dyn[2].item()) == T_BU, "up_bu=1 & up_sp=0 on regular frame MUST route to T_BU"
    assert int(tid_dyn[3].item()) == T_MAIN, "up_bu=1 & up_sp=0 on Upgrade(Sponsors) ban frame MUST route to T_MAIN (B4)"

    # 3d. Real Rust PpoVecEnv rollout + HL-Gauss distill_update_21 across beta=1.0, 0.5, 0.0
    is_cuda = device.type == "cuda"
    t_main = _build_m5_v4_20m_dummy().to(device).eval()
    t_bu = _build_m5_v4_20m_dummy().to(device).eval()
    t_bu.ban_upgrade_card = "sponsors"
    t_bu.ban_upgrade_word_id = sp_wid
    router = DualTeacherRouter(t_main, t_bu, device, dynamic_branch=False, routing_mode="deterministic_map")

    e_per_pool = 64 if is_cuda else 8
    h_steps = 8 if is_cuda else 4
    mb_sz = 512 if is_cuda else 32
    env = PipelinedPpoCollector(
        envs_per_pool=e_per_pool,
        base_seed=20269991,
        num_threads=4 if is_cuda else 2,
        encoder_version=18,
        privileged=True,
        pool_fraction=0.25,
        max_decisions=2500,
        device=device,
        init_pool_active=True,
        num_pools=2,
        map_pool=list(ORACLE_MAP_NAMES_25),
        map_weights=[],
        asym_selfplay_prob=0.10,
        asym_excluded_maps=["map0", "plana"],
        pack_len_align=16,
        collect_inc_aux=True,
    )
    env.set_group_fractions([(1, 0.125), (2, 0.125)], immediate=True)
    opp_dispatch = {1: t_main, 2: t_bu}
    buf = GpuRolloutBuffer(
        max_steps=2 * e_per_pool * h_steps + 128,
        device=device,
        encoder_version=18,
        privileged=True,
        pack_len_align=16,
        collect_inc_aux=True,
    )
    rng = np.random.default_rng(12345)

    for ce_lite in (False, True):
        student = build_m6_pro(ce_lite=ce_lite).to(device)
        ema = ModelEMA(student, decay=0.995)
        opt, _ = build_ppo_optimizer(
            student,
            lr=3e-4,
            val_lr_mult=1.0,
            weight_decay=1e-4,
            fused_adam=False,
            device=device,
            train_obs_value=False,
            train_inc_aux_pol=False,
        )
        actor = DualDAggerRolloutActor(student, router, teacher_prob=1.0)
        for beta, dyn in [(1.0, False), (0.5, True), (0.0, True)]:
            actor.teacher_prob = beta
            router.dynamic_branch = dyn
            env.collect_rollout(
                buf,
                actor,
                opp_dispatch,
                horizon=h_steps,
                use_bf16=is_cuda,
                gamma=1.0,
                lam=0.95,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=True,
                aux_boot_weight=0.25,
                aux_target_net=ema.ema,
                collect_inc_aux=True,
                inc_aux_boot_weight=0.25,
                inc_aux_target_net=ema.ema,
            )
            _ = env.drain_audits()
            stats = distill_update_21(
                student,
                router,
                opt,
                buf,
                rng,
                minibatch_size=mb_sz,
                max_grad_norm=1.0,
                use_bf16=is_cuda,
                dynamic_branch=dyn,
            )
            ema.update(student)
            assert stats["nan_skips"] == 0.0, f"NaN skips detected: {stats}"
            assert np.isfinite(stats["total_loss"]) and stats["kd_kl"] > 0.0 and stats["loss_v"] > 0.0 and stats["loss_m"] > 0.0
            assert 0.0 <= stats["val_sat"] <= 1.0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "distill_ema.pt"
            save_ppo_checkpoint(p, student, ema, meta={"stage": "test_21", "ce_lite": ce_lite})
            re_net, _ = load_ppo_checkpoint(p, device, use_ema=True)
            assert re_net.ban_upgrade_word_id == -1 and re_net.value_head == "hl_gauss"
            assert re_net.use_cross_entity == ce_lite
            assert re_net.fixed_board_id is None and re_net.cfg.get("fixed_board_id") is None
        print(
            f"  PASS: distill_21 (ce_lite={ce_lite}) beta=1.0/0.5/0.0 | "
            f"kd_kl={stats['kd_kl']:.3f} lv={stats['loss_v']:.3f} lm={stats['loss_m']:.3f} "
            f"sat={stats['val_sat']*100:.1f}% Tm/Tbu={stats['t_main_frac']*100:.0f}/{stats['t_bu_frac']*100:.0f}%",
            flush=True,
        )
        del student, ema, opt, actor, re_net
        if is_cuda:
            torch.cuda.empty_cache()


def test_4_cuda_graph_zero_fallback(device: torch.device) -> None:
    is_cuda = device.type == "cuda"
    print(
        f"[TEST 4] CudaGraphRolloutRunner ({'CUDA 0-fallback' if is_cuda else 'CPU eager fallback parity'})...",
        flush=True,
    )
    e_cnt = 128 if is_cuda else 8
    env = PipelinedPpoCollector(
        envs_per_pool=e_cnt,
        base_seed=20268888,
        num_threads=4 if is_cuda else 2,
        encoder_version=18,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        device=device,
        init_pool_active=False,
        num_pools=1,
        map_pool=list(ORACLE_MAP_NAMES_25),
        map_weights=[],
        pack_len_align=16,
        collect_inc_aux=False,
    )
    buf = GpuRolloutBuffer(
        max_steps=e_cnt * 4 + 64,
        device=device,
        encoder_version=18,
        privileged=True,
        pack_len_align=16,
        collect_inc_aux=False,
    )

    m5_ban = _build_m5_v4_20m_dummy().to(device).eval()
    m5_ban.ban_upgrade_card = "sponsors"
    m5_ban.ban_upgrade_word_id = int(encode.WORD_INDEX["sponsors"])

    m6_base = build_m6_pro(ce_lite=False).to(device).eval()
    m6_ce = build_m6_pro(ce_lite=True).to(device).eval()

    pool, stream = CudaGraphRolloutRunner.create_shared_resources(device) if is_cuda else (None, None)
    for label, net in [("M5-v4-20M[ban=sponsors]", m5_ban), ("M6-Pro(default)", m6_base), ("M6-Pro-CE-Lite", m6_ce)]:
        runner = CudaGraphRolloutRunner(
            net,
            batch_buckets=(64, 128, 256),
            use_bf16=is_cuda,
            graph_pool=pool,
            capture_stream=stream,
        )
        env.collect_rollout(
            buf,
            net,
            None,
            horizon=4 if is_cuda else 2,
            use_bf16=is_cuda,
            gamma=1.0,
            lam=0.95,
            turn_gae=True,
            margin_reward_coef=0.0,
            collect_aux=False,
            rollout_graph_runner=runner,
        )
        if is_cuda:
            assert runner.graph_hits > 0 and runner.eager_fallbacks == 0, (
                f"[{label}] CG fallback! hits={runner.graph_hits}, fb={runner.eager_fallbacks}"
            )
        else:
            assert runner.eager_fallbacks > 0 and runner._fallback_reasons.get("non_cuda_device", 0) > 0
        print(
            f"  PASS: {label:24s} -> graph_hits={runner.graph_hits}, eager_fallbacks={runner.eager_fallbacks}",
            flush=True,
        )
        del runner
        if is_cuda:
            torch.cuda.empty_cache()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        with gpu_heavy_lock("test_arkos21_v7", vram_est_gb=6.0):
            test_1_m6_pro_architectures(device)
            test_2_ban_upgrade_mask_and_roundtrip(device)
            test_3_dual_router_and_distill21_step(device)
            test_4_cuda_graph_zero_fallback(device)
    else:
        test_1_m6_pro_architectures(device)
        test_2_ban_upgrade_mask_and_roundtrip(device)
        test_3_dual_router_and_distill21_step(device)
        test_4_cuda_graph_zero_fallback(device)
    print(f"\n=== ALL ARKOS 2.1 v7 TESTS PASSED ON {device.type.upper()} (0 FAILURES) ===", flush=True)


if __name__ == "__main__":
    main()
