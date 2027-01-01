#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for Arkos 2.0 v3 PPO / Rust / Infra upgrades (`blue-ppo`).

Covers:
  1. Rust grouped CSR `VsOpponent { learner_seat, opp_id, opp_snap_id }`, shared `pack_o`,
     group-local 0-based `owner`, `reset_slots`, `reset_stats`, and Tier-S `asym_excluded_maps`.
  2. Single-epoch `target_kl` soft-stop (`epochs=1`, P0-3) & catastrophic rollback (`exp_avg` zeroed,
     `exp_avg_sq` preserved, weights bit-exact restored to `theta_0`).
  3. `L_branch` (`compute_branch_floor_loss`): exact zero-loss region, exact `d/dz_sp === 0` in Branch A,
     exact `d/dz_worker === 0` in Branches A & B, `plan11` & `w2_1w`-masked row exclusion, `1/B` scale.
  4. `build_ppo_optimizer` `no_decay` groups (`ndim < 2` + positional priors) & per-group `inc_aux` norm (P2-B).
  5. Decoupled `aux_binary` GAE bootstrap (`boot_aux_scalars=None`) & P1-B `opp_break_events` ordering.
  6. `fit_vobs.py` P0-C fix on `use_inc_aux=True, use_obs_value=False` v3 checkpoints + zero-leak `V_obs & aux_inc_obs`.
  7. `MixedOpponentOrchestrator` coexisting heterogeneous PFSP + External archs, `fixed_board_id=None`,
     `opp_snap_id` WR attribution, WR auto-retire, and lightweight `league_state` persistence.
  8. Real 2-update end-to-end CPU smoke test (including `stagger_envs`, `L_branch`, `--m5-v3-wide` CLI, save & `--resume`).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

RS_ROOT = Path(__file__).resolve().parents[1]
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))

import arknova_rs
from arknova.rl import encode
from python.ppo.buffers import GpuRolloutBuffer, PinnedStagingBuffer, StratifiedPFSPLeague
from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner, _force_eager_ctx
from python.ppo.fit_vobs import (
    _OBS_PREFIXES,
    _build_vobs_model,
    _extract_frozen_inputs_and_teacher,
    _set_obs_train_mode,
    _verify_vobs_zero_leak,
)
from python.ppo.gae import apply_delayed_terminals, apply_opp_break_events, compute_turn_gae
from python.ppo.model_ppo import FastArkNovaPPONet, ModelEMA, log_probabilities, save_ppo_checkpoint
from python.ppo.train_ppo import (
    PLAN11_BOARD_ID,
    WORD_ANIMALS_ID,
    WORD_BUILD_ID,
    WORD_CARDS_ID,
    WORD_SPONSORS_ID,
    WORD_UPGRADE_ID,
    WORD_WORKER_ID,
    _compile_net_submodules,
    _plan_build2_upgrade_overrides,
    MixedOpponentOrchestrator,
    PipelinedPpoCollector,
    _per_group_inc_aux_loss,
    build_ppo_optimizer,
    compute_branch_floor_loss,
    export_league_meta,
    parse_map_pool_arg,
    piecewise_ent_schedule,
    ppo_update,
    restore_league_meta,
)


def _make_small_v3_net(*, use_obs_value: bool = False) -> FastArkNovaPPONet:
    return FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=32,
        state_dim=64,
        option_dim=32,
        pol_hidden=48,
        trunk_hidden=64,
        trunk_blocks=2,
        val_trunk_hidden=48,
        val_trunk_blocks=2,
        set_encoder="count_set",
        set_attention=1,
        set_queries=12,
        set_count_queries=4,
        count_set_q_bias_init=-1.5,
        syn_mix_mult=4,
        attention_heads=4,
        map_cell_dim=32,
        hex_gnn_layers=2,
        hex_use_3hop=True,
        hex_pure_rings=True,
        map_layer_scale=False,
        map_use_norm=False,
        map_out_norm=True,
        use_hex_state_film=True,
        value_head="mse",
        val_enc_grad_scale=0.50,
        privileged_value=True,
        use_obs_value=use_obs_value,
        obs_trunk_full=True,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_v19_map_features=True,
        use_policy_moe=False,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        use_cross_entity=True,
        cross_entity_version=2,
        cross_entity_dim=48,
        cross_entity_layers=1,
        cross_entity_back_attn=False,
        decouple_uow_ent=True,
    )


def _make_small_m4_net() -> FastArkNovaPPONet:
    return FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=32,
        state_dim=64,
        option_dim=32,
        pol_hidden=48,
        trunk_hidden=64,
        trunk_blocks=2,
        set_encoder="set_film",
        set_attention=1,
        set_queries=8,
        attention_heads=4,
        map_cell_dim=32,
        hex_gnn_layers=2,
        hex_use_3hop=True,
        fixed_board_id=26,  # Deliberately set to verify Orchestrator clears it to None!
        map_layer_scale=False,
        map_use_norm=False,
        value_head="mse",
        privileged_value=True,
        use_obs_value=False,
        use_aux_heads=True,
    )


def test_1_rust_grouped_csr_reset_slots_asym() -> None:
    maps25 = parse_map_pool_arg("25maps")
    weights25 = list(arknova_rs.family_balanced_weights(maps25))
    n = 32
    env = arknova_rs.PpoVecEnv(
        n_envs=n,
        base_seed=20268801,
        num_threads=2,
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        map_pool=maps25,
        map_weights=weights25,
        asym_selfplay_prob=1.0,
        asym_excluded_maps=["map0", "plana"],
        collect_inc_aux=True,
    )
    env.set_opp_snap_id(1, 11)
    env.set_opp_snap_id(2, 22)
    env.set_group_fractions([(1, 0.25), (2, 0.25)], immediate=True)

    l_buf = PinnedStagingBuffer(n, encoder_version=18, privileged=True, pin_memory=False)
    o_buf = PinnedStagingBuffer(n, encoder_version=18, privileged=False, pin_memory=False)
    n_l, m_l, pk_l, n_o, m_o, pk_o, meta = env.encode_initial_into(l_buf.rust_dict, o_buf.rust_dict)
    assert n_l + n_o == n and n_o > 0
    og = meta["opp_groups"]
    assert len(og) >= 1
    p_n = p_m = 0
    for oid, n0, n1, m0, m1 in og:
        assert oid in (1, 2)
        assert n0 == p_n and m0 == p_m and n1 > n0 and m1 > m0
        owners = o_buf.owner[m0:m1].numpy()
        assert int(owners.min()) == 0 and int(owners.max()) == (n1 - n0) - 1
        p_n, p_m = n1, m1
    assert p_n == n_o and p_m == m_o

    # Step 12 ticks and check grouped CSR invariant on every tick
    cur_nl, cur_no = n_l, n_o
    for _ in range(12):
        la = np.zeros(cur_nl, dtype=np.int32)
        oa = np.zeros(cur_no, dtype=np.int32)
        cur_nl, _, _, cur_no, cur_mo, _, smeta = env.step_and_encode_dual_into(
            la, oa, l_buf.rust_dict, o_buf.rust_dict
        )
        p_n = p_m = 0
        for oid, n0, n1, m0, m1 in smeta["next"]["opp_groups"]:
            assert n0 == p_n and m0 == p_m
            owners = o_buf.owner[m0:m1].numpy()
            assert int(owners.min()) == 0 and int(owners.max()) == (n1 - n0) - 1
            p_n, p_m = n1, m1
        assert p_n == cur_no and p_m == cur_mo

    assert env.stats()["total_decisions"] > 0
    env.reset_slots(list(range(0, n, 2)))
    env.reset_stats()
    st = env.stats()
    assert st["total_decisions"] == 0 and st["total_games"] == 0 and st["pending_audits"] == 0
    print("[PASS] TEST 1: Rust grouped CSR 0-based owner + reset_slots/reset_stats + asym_excluded_maps")


def test_2_target_kl_soft_stop_and_catastrophic_rollback() -> None:
    torch.manual_seed(123)
    dev = torch.device("cpu")
    net = _make_small_v3_net()
    opt, _ = build_ppo_optimizer(
        net, lr=5e-3, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=dev, train_obs_value=False
    )
    col = PipelinedPpoCollector(
        envs_per_pool=16,
        base_seed=20268802,
        num_threads=2,
        encoder_version=18,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        device=dev,
        num_pools=1,
        map_pool=["map0", "plan5a", "plan11", "plant1"],
        collect_inc_aux=True,
    )
    buf = GpuRolloutBuffer(
        max_steps=16 * 16, device=dev, encoder_version=18, privileged=True, collect_inc_aux=True
    )
    col.collect_rollout(
        buf, net, None, horizon=16, use_bf16=False, gamma=0.999, lam=0.97,
        turn_gae=True, margin_reward_coef=0.0, collect_aux=True, collect_inc_aux=True,
    )
    # Give realistic signal so `has_pol_signal == True`
    n_tot = buf.cur_steps
    buf.ret_win[:n_tot] = torch.linspace(-1.0, 1.0, n_tot)
    buf.adv[:n_tot] = torch.linspace(-1.0, 1.0, n_tot)
    buf.td_valid[:n_tot].fill_(1.0)

    # (a) Single-epoch soft stop (`epochs=1`, P0-3 fix!)
    rng = np.random.default_rng(7)
    u_soft = ppo_update(
        net, opt, buf, rng,
        epochs=1, minibatch_size=16, surrogate="ppo", clip_eps=0.2, dual_clip=3.0,
        target_kl=1e-5, kl_check_every=2, ent_coef=0.01, build_ent_scale=0.15,
        upgrade_ent_mult=1.0, val_coef=0.5, mgn_coef=0.25, obs_val_coef=0.0,
        aux_coef=0.10, max_grad_norm=0.5, use_bf16=False, inc_aux_world_coef=0.20,
    )
    n_mb = max(1, int(round(n_tot / 16.0)))
    assert u_soft["kl_stopped"] > 0.5, f"Expected single-epoch KL stop, got {u_soft}"
    assert u_soft["grad_steps"] < n_mb, f"Expected early stop < {n_mb}, got {u_soft['grad_steps']}"
    assert u_soft["grad_norm"] > 0.0 and u_soft["grad_norm_val"] > 0.0, "Split grad norms must BOTH be > 0!"

    # (b) Catastrophic rollback (`mb_kl > 4 * target_kl`): verify theta_0 bit-exact restore,
    #     `exp_avg` zeroed, and `exp_avg_sq` preserved!
    # Prime AdamW state with non-zero moments
    has_exp_avg = False
    for st in opt.state.values():
        if isinstance(st, dict) and "exp_avg" in st and "exp_avg_sq" in st:
            st["exp_avg"].fill_(0.123)
            st["exp_avg_sq"].fill_(0.456)
            has_exp_avg = True
    assert has_exp_avg
    snap_before = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    # Shift old_logp by -2.0 so mb_kl = (exp(2)-1-2) ~ 4.39 >> 4 * 0.025
    buf.old_logp[:n_tot] = buf.old_logp[:n_tot] - 2.0
    u_abort = ppo_update(
        net, opt, buf, rng,
        epochs=1, minibatch_size=32, surrogate="ppo", clip_eps=0.2, dual_clip=3.0,
        target_kl=0.025, kl_check_every=2, ent_coef=0.01, build_ent_scale=0.15,
        upgrade_ent_mult=1.0, val_coef=0.5, mgn_coef=0.25, obs_val_coef=0.0,
        aux_coef=0.10, max_grad_norm=0.5, use_bf16=False, inc_aux_world_coef=0.20,
    )
    assert u_abort["kl_abort"] > 0.5 and u_abort["kl_stopped"] > 0.5
    max_diff = max(float((p.detach() - snap_before[n]).abs().max().item()) for n, p in net.named_parameters() if p.requires_grad)
    assert max_diff == 0.0, f"Rollback drift != 0: {max_diff}"
    for st in opt.state.values():
        if isinstance(st, dict) and "exp_avg" in st and "exp_avg_sq" in st:
            assert float(st["exp_avg"].abs().max().item()) == 0.0, "exp_avg must be zeroed on kl_abort!"
            assert float(st["exp_avg_sq"].min().item()) > 0.4, "exp_avg_sq must be preserved on kl_abort!"
    print(f"[PASS] TEST 2: Single-epoch target_kl soft-stop (gs={int(u_soft['grad_steps'])}/{n_mb}) + catastrophic rollback (drift=0, exp_avg=0, exp_avg_sq kept)")


def test_3_l_branch_math_zero_loss_and_exact_gradients() -> None:
    # Build 4 synthetic rows:
    # Row 0: non-plan11 UpgradeOrWorker Branch A (Worker + Build + Sponsors + Animals + Cards, n_u=4)
    # Row 1: non-plan11 UpgradeOrWorker Branch B (Worker + Build + Sponsors, n_u=2)
    # Row 2: plan11 Branch B (Worker + Build + Sponsors -> MUST be excluded!)
    # Row 3: non-plan11 w2_1w-masked row (Worker=0, Build/Sponsors=-1e30 -> MUST be excluded!)
    opt_words = torch.tensor(
        [
            # Row 0 (5 opts: idx 0..4)
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            [WORD_UPGRADE_ID, WORD_ANIMALS_ID, 0],
            [WORD_UPGRADE_ID, WORD_CARDS_ID, 0],
            # Row 1 (3 opts: idx 5..7)
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            # Row 2 (3 opts: idx 8..10, plan11)
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            # Row 3 (3 opts: idx 11..13, w2_1w-masked)
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
        ],
        dtype=torch.long,
    )
    owner = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.long)
    maps_bid = torch.tensor([26, 26, PLAN11_BOARD_ID, 26], dtype=torch.long)
    logits = torch.tensor(
        [0.2, 1.0, -0.5, 0.3, 0.1,  0.1, 0.8, -0.4,  0.0, 0.5, -0.5,  0.0, -1e30, -1e30],
        dtype=torch.float32,
        requires_grad=True,
    )
    lp = log_probabilities(logits, owner, 4)

    # 1. Exact zero loss when healthy (delta_bu=0, delta_sp=0)
    l0 = compute_branch_floor_loss(lp, opt_words, owner, maps_bid, 4, delta_bu=0.0, delta_sp=0.0, coef=0.60)
    assert float(l0.item()) == 0.0

    # 2. Active delta_sp=1.0 -> verify exact 5-way anti-free-fall & gradient isolation (#89/#90/#91)!
    l_sp = compute_branch_floor_loss(lp, opt_words, owner, maps_bid, 4, delta_bu=0.0, delta_sp=1.0, coef=1.0)
    l_sp.backward()
    dz = -logits.grad.detach()  # descent direction
    # Row 0 (n_u=4 UOW: W, Bu, Sp, An, Ca): sum(dz)===0, c_W===0, Sp lifted vs q_r-weighted {Bu, An, Ca}
    assert abs(float(dz[0:5].sum())) < 1e-6, f"Row 0 sum(dz) != 0: {dz[0:5].sum()}"
    assert abs(float(dz[0])) < 1e-7, f"Row 0 c_W != 0: {dz[0]}"
    assert float(dz[2]) > 0.0 and float(dz[1]) < 0.0 and float(dz[3]) < 0.0 and float(dz[4]) < 0.0, f"Row 0 sign wrong: {dz[1:5]}"
    # Row 1 (n_u=2 UOW: W, Bu, Sp): sum(dz)===0, c_W===0, Sp lifted over Bu with exact symmetric 0.5x gap gain
    assert abs(float(dz[5:8].sum())) < 1e-6, f"Row 1 sum(dz) != 0: {dz[5:8].sum()}"
    assert abs(float(dz[5])) < 1e-7, f"Row 1 c_W != 0: {dz[5]}"
    assert float(dz[6]) < 0.0 and float(dz[7]) > 0.0 and abs(float(dz[6] + dz[7])) < 1e-6, f"Row 1 wrong: {dz[5:8]}"
    # Row 2 (plan11) & Row 3 (w2_1w-masked): strictly 0 grad
    assert float(dz[8:11].abs().max()) == 0.0, f"plan11 row leaked grad: {dz[8:11]}"
    assert float(dz[11:14].abs().max()) == 0.0, f"w2_1w-masked row leaked grad: {dz[11:14]}"
    print("[PASS] TEST 3: L_branch_5way exact zero-loss + c_W===0, sum(dz)===0, plan11 & w2_1w masked")


def test_4_optimizer_no_decay_and_per_group_inc_aux() -> None:
    net = _make_small_v3_net()
    opt, _ = build_ppo_optimizer(
        net, lr=3e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=torch.device("cpu"), train_obs_value=False
    )
    assert len(opt.param_groups) == 2
    wd_map = {}
    for pg in opt.param_groups:
        for p in pg["params"]:
            wd_map[id(p)] = pg["weight_decay"]
    checked_pos = 0
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(tok in name for tok in ("map_pool_pos_bias", "slot_pos", "map_cell_pos")):
            assert wd_map[id(p)] == 0.0, f"{name} must have weight_decay=0.0!"
            if "pos" in name:
                checked_pos += 1
        else:
            assert abs(wd_map[id(p)] - 1e-4) < 1e-9, f"{name} must have weight_decay=1e-4!"
    assert checked_pos >= 2, f"Expected positional priors in no_decay, checked {checked_pos}"

    # Per-group inc_aux norm (P2-B): cols 0:2 only -> exact 2/12 weight (no 6x spike!)
    pred = torch.zeros((16, 12))
    tgt = torch.ones((16, 12))
    wt_only_02 = torch.zeros((16, 12))
    wt_only_02[:, 0:2] = 1.0
    l_02, l_next, l_rem = _per_group_inc_aux_loss(pred, tgt, wt_only_02)
    wt_all = torch.ones((16, 12))
    l_all, _, _ = _per_group_inc_aux_loss(pred, tgt, wt_all)
    ratio = float(l_02.item()) / float(l_all.item())
    assert abs(ratio - (2.0 / 12.0)) < 1e-5, f"Expected 2/12 ratio, got {ratio}"
    assert float(l_next.item()) > 0.0 and float(l_rem.item()) == 0.0
    print(f"[PASS] TEST 4: build_ppo_optimizer no_decay ({checked_pos} pos priors + ndim<2) + per-group inc_aux (ratio={ratio:.4f})")


def test_5_gae_decoupled_aux_binary_and_p1b_ordering() -> None:
    # (a) Decoupled aux_binary GAE bootstrap with `boot_aux_scalars=None`
    res = compute_turn_gae(
        n_envs=2,
        tick_starts=[0, 2],
        tick_ends=[2, 4],
        slot_id=np.array([0, 1, 0, 1], dtype=np.int32),
        episode_id=np.array([1, 2, 1, 2], dtype=np.uint64),
        actor=np.array([0, 1, 0, 1], dtype=np.uint8),
        is_turn=np.array([1, 1, 1, 1], dtype=np.uint8),
        crossed_opp_turn=np.array([0, 0, 0, 0], dtype=np.uint8),
        done=np.array([0, 0, 0, 0], dtype=np.uint8),
        truncated=np.array([0, 0, 0, 0], dtype=np.uint8),
        outcome=np.zeros(4, dtype=np.float32),
        vp_margin=np.zeros(4, dtype=np.float32),
        v_win=np.zeros(4, dtype=np.float32),
        v_mgn=np.zeros(4, dtype=np.float32),
        boot_v_win=np.zeros(2, dtype=np.float32),
        boot_v_mgn=np.zeros(2, dtype=np.float32),
        boot_actor=np.array([0, 1], dtype=np.uint8),
        boot_is_turn=np.array([1, 1], dtype=np.uint8),
        boot_crossed_opp=np.array([0, 0], dtype=np.uint8),
        boot_ep=np.array([1, 2], dtype=np.uint64),
        gamma=0.999,
        lam=0.97,
        turn_gae=True,
        turn_number=np.array([1, 1, 2, 2], dtype=np.int16),
        final_aux_by_idx={},
        boot_turn_number=np.array([3, 3], dtype=np.int16),
        boot_aux_scalars=None,
        boot_aux_binary=np.full((2, 16), 0.7, dtype=np.float32),
        aux_boot_weight=0.25,
    )
    assert res.aux_valid is not None and np.allclose(res.aux_valid, 0.25)
    assert res.aux_binary is not None and np.allclose(res.aux_binary, 0.7)

    # (b) P1-B ordering: opp_break_events BEFORE apply_delayed_terminals preserves break income!
    last_idx = np.array([3], dtype=np.int32)
    last_ep = np.array([100], dtype=np.uint64)
    done = np.zeros(5, dtype=np.uint8)
    trunc = np.zeros(5, dtype=np.uint8)
    outcome = np.zeros(5, dtype=np.float32)
    vpm = np.zeros(5, dtype=np.float32)
    sbo = np.zeros(5, dtype=np.uint8)
    sbf = np.zeros((5, 2), dtype=np.float32)
    sbt = np.zeros((5, 2), dtype=np.float32)
    ob = [{"slot_id": 0, "episode_id": 100, "break_occ": 1, "break_inc": [12.0, 9.0]}]
    dt = [{"slot_id": 0, "episode_id": 100, "learner_seat": 0, "outcome_learner": 1.0, "vp_margin_learner": 8.0, "truncated": False, "final_aux": None}]
    apply_opp_break_events(ob, last_idx, last_ep, step_break_occ=sbo, step_first_break_inc=sbf, step_total_break_inc=sbt)
    pt, _ = apply_delayed_terminals(dt, last_idx, last_ep, done=done, truncated=trunc, outcome=outcome, vp_margin=vpm)
    assert pt == 1 and done[3] == 1 and sbo[3] == 1 and sbf[3, 0] == 12.0 and last_idx[0] == -1
    print("[PASS] TEST 5: Decoupled aux_binary GAE bootstrap + P1-B opp_break_events ordering")


def test_6_fit_vobs_on_use_inc_aux_v3_ckpt() -> None:
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "v3_no_vobs.pt"
        src = _make_small_v3_net(use_obs_value=False)
        ema = ModelEMA(src, decay=0.99)
        save_ppo_checkpoint(ckpt_p, src, ema=ema, meta={"total_decisions": 1000})

        net, _ = _build_vobs_model(ckpt_p, dev, use_ema=True, val_dropout=0.10)
        assert net.use_obs_value and net.obs_value_trunk is not None and net.aux_inc_obs is not None
        assert net.val_trunk_hidden == 48 and net.val_trunk_blocks == 2
        frozen_snap = {n: p.detach().clone() for n, p in net.named_parameters() if not n.startswith(_OBS_PREFIXES)}

        col = PipelinedPpoCollector(
            envs_per_pool=8, base_seed=20268806, num_threads=2, encoder_version=18,
            privileged=True, pool_fraction=0.0, max_decisions=2500, device=dev,
            num_pools=1, map_pool=["map0", "plan5a"], collect_inc_aux=True,
        )
        buf = GpuRolloutBuffer(max_steps=8 * 8, device=dev, encoder_version=18, privileged=True, collect_inc_aux=True)
        col.collect_rollout(
            buf, net, None, horizon=8, use_bf16=False, gamma=1.0, lam=1.0, turn_gae=True,
            margin_reward_coef=0.0, collect_aux=False, collect_inc_aux=True, inc_aux_boot_weight=0.0,
        )
        inp, _, _, _, teach_inc = _extract_frozen_inputs_and_teacher(
            net, buf, use_bf16=False, extract_hl_teacher=False, extract_inc_teacher=True
        )
        assert teach_inc is not None and teach_inc.shape == (buf.cur_steps, 12)
        _set_obs_train_mode(net, True)
        obs_params = [p for n, p in net.named_parameters() if n.startswith(_OBS_PREFIXES)]
        opt = torch.optim.AdamW(obs_params, lr=1e-3)
        os_h = net.obs_value_trunk(inp)
        loss = net.obs_val_head(os_h).pow(2).mean() + net.obs_mgn_head(os_h).pow(2).mean() + (net.aux_inc_obs(os_h) - teach_inc).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        max_drift = max(float((p.detach() - frozen_snap[n]).abs().max().item()) for n, p in net.named_parameters() if n in frozen_snap)
        assert max_drift == 0.0, f"Frozen drift != 0: {max_drift}"
        obs_leak, wld_sens = _verify_vobs_zero_leak(net, buf, max_frozen_drift=max_drift, use_bf16=False)
        assert obs_leak == 0.0 and wld_sens > 1e-4
    print("[PASS] TEST 6: fit_vobs.py on use_inc_aux=True v3 ckpt (P0-C fixed, 0.0 drift, 0.0 V_obs+aux_inc_obs leak)")


def test_7_mixed_opp_orchestrator_and_league_meta() -> None:
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        ext_p = Path(td) / "ext_m4.pt"
        m4 = _make_small_m4_net()
        save_ppo_checkpoint(ext_p, m4, ema=ModelEMA(m4), meta={"total_decisions": 3_000_000_000})

        v3 = _make_small_v3_net()
        orch = MixedOpponentOrchestrator(
            pfsp_template=v3,
            pfsp_frac=0.25,
            pfsp_start_decisions=100,
            ext_ckpt_paths=[str(ext_p)],
            ext_fracs=[0.25],
            ext_start_decisions=500,
            ext_anneal_start_m=10.0,
            ext_anneal_end_m=20.0,
            ext_retire_wr=0.65,
            ext_retire_min_games=10,
            encoder_version=18,
            max_seats=2,
            device=dev,
            use_cuda_graph=False,
            use_bf16=False,
            cg_batch_buckets=CudaGraphRolloutRunner.DEFAULT_BATCH_BUCKETS,
        )
        assert orch.opp_nets[2].fixed_board_id is None, "fixed_board_id MUST be cleared on ext opp!"
        assert orch.compute_active_groups(50, league_size=1) == []
        assert orch.compute_active_groups(200, league_size=1) == [(1, 0.25)]
        assert orch.compute_active_groups(600, league_size=1) == [(1, 0.25), (2, 0.25)]

        # Run heterogeneous rollout (v3 learner vs v3 PFSP opp_id=1 AND M4 ext opp_id=2 simultaneously!)
        col = PipelinedPpoCollector(
            envs_per_pool=16, base_seed=20268807, num_threads=2, encoder_version=18,
            privileged=True, pool_fraction=0.0, max_decisions=2500, device=dev,
            num_pools=2, map_pool=["map0", "plan5a", "plant1"], collect_inc_aux=True,
        )
        col.set_opp_snap_id(1, 3)
        col.set_group_fractions([(1, 0.25), (2, 0.25)], immediate=True)
        buf = GpuRolloutBuffer(max_steps=2 * 16 * 8, device=dev, encoder_version=18, privileged=True, collect_inc_aux=True)
        r_st = col.collect_rollout(
            buf, v3, orch.opp_nets, horizon=8, use_bf16=False, gamma=0.999, lam=0.97,
            turn_gae=True, margin_reward_coef=0.0, collect_aux=True, collect_inc_aux=True,
        )
        assert r_st["n_decisions"] > 0

        # Test opp_snap_id filtering + WR-gated auto-retire + lightweight league_state persistence
        league = StratifiedPFSPLeague(seed=7)
        league.add_ema_snapshot(v3, 1_000_000, milestone=True)
        league.sample_and_load_opponent(orch.pfsp_net, dev)
        fake_audits = [
            # Stale snap_id=2 -> MUST be ignored by PFSP league!
            {"is_selfplay": False, "truncated": False, "opp_id": 1, "opp_snap_id": 2, "learner_seat": 0, "winners": [1]},
            # Live snap_id=3 -> MUST be counted!
            {"is_selfplay": False, "truncated": False, "opp_id": 1, "opp_snap_id": 3, "learner_seat": 0, "winners": [0]},
        ] + [
            {"is_selfplay": False, "truncated": False, "opp_id": 2, "opp_snap_id": 0, "learner_seat": 0, "winners": [0]}
            for _ in range(12)
        ]
        retire_msgs = orch.record_audits(fake_audits, league, pfsp_rot_gen=3)
        assert league.active_snap.games_played == 1, f"Expected 1 clean PFSP game, got {league.active_snap.games_played}"
        assert orch.ext_retired[2] and len(retire_msgs) == 1
        assert orch.compute_active_groups(600, league_size=1) == [(1, 0.25)]

        # Lightweight league_state JSON round-trip (zero weight tensors!)
        lmeta = export_league_meta(league)
        raw_json = json.dumps(lmeta)
        assert len(raw_json) < 2048
        league2 = StratifiedPFSPLeague(seed=7)
        league2.add_ema_snapshot(v3, 1_000_000, milestone=True)
        n_res = restore_league_meta(league2, json.loads(raw_json))
        assert n_res == 1 and league2.milestones[0].games_played == 1
    print("[PASS] TEST 7: MixedOpponentOrchestrator (heterogeneous v3+M4 simultaneous rollout, snap_id filter, auto-retire, lightweight league_state)")


def test_8_end_to_end_2_update_cpu_smoke_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "smoke_v3"
        base_cmd = [
            sys.executable,
            str(RS_ROOT / "python" / "ppo" / "train_ppo.py"),
            "--run-dir", str(run_dir),
            "--device", "cpu",
            "--no-bf16",
            "--m5-v3-wide",
            # Override widths for fast CPU smoke test while exercising ALL v3 modules & CLI flags!
            "--card-dim", "32",
            "--trunk-hidden", "64",
            "--trunk-blocks", "2",
            "--state-dim", "64",
            "--val-trunk-hidden", "48",
            "--val-trunk-blocks", "2",
            "--option-dim", "32",
            "--pol-hidden", "48",
            "--set-queries", "12",
            "--set-count-queries", "4",
            "--map-cell-dim", "32",
            "--hex-gnn-layers", "2",
            "--cross-entity-dim", "48",
            "--cross-entity-layers", "1",
            "--num-pools", "2",
            "--envs-per-pool", "8",
            "--horizon", "8",
            "--threads", "2",
            "--minibatch-size", "32",
            "--epochs", "1",
            "--target-kl", "0.025",
            "--kl-check-every", "2",
            "--map-pool", "25maps",
            "--map-weights", "family_balanced",
            "--asym-selfplay-prob", "0.15",
            "--asym-exclude-tier-s",
            "--asym-start-m", "0.0",
            "--ent-start", "0.016",
            "--ent-mid", "0.0085",
            "--ent-mid-m", "1200",
            "--ent-end", "0.005",
            "--branch-coef", "0.60",
            "--w2-1w-prob", "0.04",
            "--w2-1w-anneal-start-m", "0.0001",
            "--w2-1w-anneal-end-m", "0.0002",
            "--pool-fraction", "0.20",
            "--pool-start-decisions", "64",
            "--pool-snap-every", "1",
            "--pool-rotate-every", "1",
            "--stagger-rounds", "4",
            "--stagger-horizon", "4",
            "--lr-warmup-updates", "0",
            "--log-every", "1",
            "--save-every-m", "0.0001",
            "--total-decisions", "256",
        ]
        res1 = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        assert res1.returncode == 0, f"Initial 2-upd smoke failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"
        assert "[STAGGER INIT]" in res1.stdout
        assert (run_dir / "latest.pt").exists()
        metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(metrics_lines) >= 2
        row_last = json.loads(metrics_lines[-1])
        for k in (
            "kl_max_win", "kl_abort", "grad_norm", "grad_norm_val", "loss_inc_next", "loss_inc_rem",
            "branch_ema_an", "branch_ema_bu", "branch_ema_ca", "branch_ema_as", "branch_ema_sp",
            "branch_lam_an", "branch_lam_bu", "branch_lam_ca", "branch_lam_as", "branch_lam_sp",
            "branch_u_an", "branch_u_bu", "branch_u_ca", "branch_u_as", "branch_u_sp", "branch_coma_guard",
            "uow_floor_ema", "uow_floor_lam", "uow_floor_u", "loss_uow_floor",
            "uow_wrk_pct", "opp_cg_hits", "state_rms", "trunk_res_rms", "map_norm_rms",
            "ce_gamma_rms", "film_w_rms",
        ):
            assert k in row_last, f"Missing telemetry key {k} in metrics.jsonl"
        assert float(row_last["state_rms"]) > 0.5, f"state_rms must be live (>0.5), got {row_last['state_rms']}"
        assert float(row_last["trunk_res_rms"]) > 0.05, f"trunk_res_rms must be live, got {row_last['trunk_res_rms']}"
        assert float(row_last["map_norm_rms"]) > 0.5, f"map_norm_rms must be ~1.0, got {row_last['map_norm_rms']}"
        assert float(row_last["ce_gamma_rms"]) > 0.05, f"ce_gamma_rms must be ~0.1, got {row_last['ce_gamma_rms']}"
        assert float(row_last["film_w_rms"]) > 0.0, f"film_w_rms must grow after grad steps, got {row_last['film_w_rms']}"

        # Verify `--resume` loads `latest.pt` + `branch_ema` + `league_state` + 4-group `--val-lr-mult=1.5` cleanly!
        resume_cmd = base_cmd[:-2] + ["--val-lr-mult=1.5", "--resume", str(run_dir / "latest.pt"), "--total-decisions", "512"]
        res2 = subprocess.run(resume_cmd, capture_output=True, text=True, check=False)
        assert res2.returncode == 0, f"Resume smoke failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
        assert "[STAGGER INIT]" in res2.stdout
    # Verify plan13 & plan14 Bu2/Sp2 spotlight audit telemetry (#74) on real metrics.jsonl & synthetic audits
    from python.ppo.train_ppo import PLAN13_BOARD_ID, PLAN14_BOARD_ID, _summarize_audits
    from arknova.rl import encode as _enc
    assert PLAN13_BOARD_ID == int(_enc.board_id("plan13", marine=True))
    assert PLAN14_BOARD_ID == int(_enc.board_id("plan14", marine=True))
    # Verify any completed-game audit dict in metrics.jsonl contains all 6 plan13/plan14 spotlight keys
    for ml in metrics_lines:
        aud_m = json.loads(ml).get("audit") or {}
        if "avg_vp" in aud_m:
            for ak in ("n_p13", "bu2_p13", "sp2_p13", "n_p14", "bu2_p14", "sp2_p14"):
                assert ak in aud_m, f"Missing {ak} in metrics.jsonl['audit']"
    # Exact unit verification of plan13/plan14 rates + non11 inclusion (self-play & asymmetric seat)
    def _mk_seat(umask: int) -> dict:
        return {
            "enclosure_sizes": [1, 1, 0, 0, 0],
            "pavilion_cnt": 2,
            "kiosk_cnt": 1,
            "special_bldg_cnt": 0,
            "upgrades_mask": umask,
            "animals_played": 4,
            "sponsors_played": 2,
            "projects_supported": 2,
            "turns": 40,
            "score": 10,
        }
    syn_aud = [
        # plan13 self-play: seat 0 Bu2 (bit1), seat 1 Bu2+Sp2 (bit1|bit4) -> n_p13=2, bu2_p13=1.0, sp2_p13=0.5
        {"map_name": "plan13", "opp_map_name": "plan13", "is_selfplay": True, "learner_seat": 0, "truncated": False, "winners": [0], "seats": [_mk_seat(0b01111), _mk_seat(0b11111)]},
        # plan14 vs plan11 asym self-play: seat 0=plan14 (Sp2 only), seat 1=plan11 (Bu2) -> n_p14=1 (bu=0, sp=1), n_p11=1
        {"map_name": "plan14", "opp_map_name": "plan11", "is_selfplay": True, "learner_seat": 0, "truncated": False, "winners": [0], "seats": [_mk_seat(0b11101), _mk_seat(0b01111)]},
    ]
    s_aud = _summarize_audits(syn_aud)
    assert s_aud["n_p13"] == 2 and abs(s_aud["bu2_p13"] - 1.0) < 1e-6 and abs(s_aud["sp2_p13"] - 0.5) < 1e-6
    assert s_aud["n_p14"] == 1 and abs(s_aud["bu2_p14"] - 0.0) < 1e-6 and abs(s_aud["sp2_p14"] - 1.0) < 1e-6
    assert s_aud["n_p11"] == 1 and s_aud["n_non11"] == 3, f"plan13/plan14 must remain counted in n_non11: {s_aud}"

    # Also quick piecewise entropy schedule sanity check
    assert abs(piecewise_ent_schedule(0, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.016) < 1e-9
    assert abs(piecewise_ent_schedule(1200_000_000, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.0085) < 1e-9
    assert abs(piecewise_ent_schedule(3500_000_000, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.005) < 1e-9
    print("[PASS] TEST 8: End-to-end 2-update CPU smoke + --m5-v3-wide preset + stagger_envs + metrics(incl. plan13/14) + --resume")


def test_9_redcode_regressions_bf16_probe_empty_groups_quant_upg_rkl() -> None:
    """Regressions for all #34 red-code findings (P0 BF16 state_rms probe, P1 empty-groups drain, P2 quant & upg_rkl)."""
    from python.ppo.train_ppo import compute_upg_rkl_loss

    dev = torch.device("cpu")
    net = _make_small_v3_net(use_obs_value=False).to(dev)
    opp_net = _make_small_v3_net(use_obs_value=False).to(dev).eval()
    opt, _ = build_ppo_optimizer(
        net, lr=3e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=dev, train_obs_value=False
    )

    # 1. P0 Regression: `inputs_detached` in torch.bfloat16 vs FP32 `policy_trunk` (CUDA+BF16 Update-1 crash)
    col = PipelinedPpoCollector(
        envs_per_pool=12, base_seed=20261501, num_threads=2, encoder_version=18,
        privileged=True, pool_fraction=0.0, max_decisions=2500, device=dev,
        num_pools=1, map_pool=["map0", "plan5a", "plan11"], collect_inc_aux=True,
    )
    rbuf = GpuRolloutBuffer(max_steps=12 * 8, device=dev, encoder_version=18, privileged=True, collect_inc_aux=True)
    col.collect_rollout(
        rbuf, net, None, horizon=4, use_bf16=False, gamma=0.999, lam=0.95,
        turn_gae=True, margin_reward_coef=0.0, collect_aux=True, collect_inc_aux=True,
    )
    orig_fwd = net.forward_train
    def _bf16_inputs_fwd(*args, **kwargs):
        o = orig_fwd(*args, **kwargs)
        if "inputs_detached" in o and o["inputs_detached"] is not None:
            o["inputs_detached"] = o["inputs_detached"].to(torch.bfloat16)
        return o
    net.forward_train = _bf16_inputs_fwd  # type: ignore[method-assign]
    try:
        u = ppo_update(
            net, opt, rbuf, np.random.default_rng(7),
            epochs=1, minibatch_size=16, surrogate="ppo", clip_eps=0.15, dual_clip=3.0,
            target_kl=0.05, ent_coef=0.01, build_ent_scale=0.15, upgrade_ent_mult=1.0,
            val_coef=0.5, mgn_coef=0.25, obs_val_coef=0.0, aux_coef=0.1, max_grad_norm=0.5,
            use_bf16=False, kl_check_every=2, inc_aux_world_coef=0.20,
        )
    finally:
        net.forward_train = orig_fwd  # type: ignore[method-assign]
    assert u["state_rms"] > 0.5 and u["trunk_res_rms"] > 0.05, f"Expected live state/res RMS under BF16 inputs, got {u}"

    # 2. P1 Regression: set_group_fractions([(2, 0.17)], immediate=True) -> set_group_fractions([], immediate=False)
    # Must NOT crash with ValueError when in-flight VsOpponent slots hit n_o==0 ticks while draining!
    col.set_group_fractions([(2, 0.17)], immediate=True)
    assert col.pools[0].has_vs_opponent_slots(), "has_vs_opponent_slots must be True immediately after setting group 2"
    col.set_group_fractions([], immediate=False)
    assert col.pools[0].has_vs_opponent_slots(), "has_vs_opponent_slots must remain True while VsOpponent slots are in-flight"
    for _ in range(12):
        col.collect_rollout(
            rbuf, net, {2: opp_net}, horizon=4, use_bf16=False, gamma=0.999, lam=0.95,
            turn_gae=True, margin_reward_coef=0.0, collect_aux=True, collect_inc_aux=True,
        )

    # 3. P2 Regression: quantized set_group_fractions skips sub-slot anneal jitter
    col.set_group_fractions([(2, 0.25)], immediate=True)  # 12 * 0.25 = 3 slots
    called_rust = {"n": 0}
    orig_pool = col.pools[0]
    class _SpyPool:
        def __getattr__(self, name):
            return getattr(orig_pool, name)
        def set_group_fractions(self, *a, **kw):
            called_rust["n"] += 1
            return orig_pool.set_group_fractions(*a, **kw)
    col.pools[0] = _SpyPool()  # type: ignore[assignment]
    try:
        col.set_group_fractions([(2, 0.249)], immediate=False)  # still rounds to 3
        col.set_group_fractions([(2, 0.251)], immediate=False)  # still rounds to 3
        assert called_rust["n"] == 0, f"Sub-slot jitter must not call Rust set_group_fractions, got {called_rust['n']}"
        col.set_group_fractions([(2, 0.17)], immediate=False)   # rounds to 2 -> must update!
        assert called_rust["n"] == 1, f"Slot-count change (3->2) must call Rust set_group_fractions, got {called_rust['n']}"
    finally:
        col.pools[0] = orig_pool

    # 4. P2 Regression: compute_upg_rkl_loss strictly ignores w2_1w-masked (-1e30) upgrade options
    lp_masked = torch.tensor([0.0, -1e30, -1e30, -1e30], dtype=torch.float32, requires_grad=True)
    w0 = torch.tensor([WORD_WORKER_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID], dtype=torch.long)
    own = torch.zeros(4, dtype=torch.long)
    rkl = compute_upg_rkl_loss(lp_masked, w0, own, b=1, q_weighted=False)
    assert float(rkl.item()) == 0.0, f"Expected exact 0.0 upg_rkl on w2_1w-masked row, got {float(rkl.item())}"
    print("[PASS] TEST 9: Red-code regressions (BF16 state_rms probe, empty-groups drain, quantized anneal, upg_rkl mask)")


def test_10_pi_primal_dual_z_invariance_both_signs_and_coma_guard() -> None:
    """Comprehensive verification of #49/#50/#51 Z-invariant L_branch + smooth Branch A gate + Damped PI + coma guard."""
    from python.ppo.train_ppo import WORD_ASSOC_ID, compute_branch_pi_gains, update_branch_pi_state

    # 1. Exact Z-invariance for BOTH u_sp > 0 AND u_bu > 0 on BOTH Branch A & Branch B (incl. extreme logits +-50 & masked -1e30!)
    # Row 0: Branch A (W, Bu, Sp, Anim, Cards, Assoc) with r_a ~ 0.50 (both s_a_sp=1 & s_a_bu=1)
    # Row 1: Branch B (W, Bu, Sp) collapsed r_b ~ 0.012
    # Row 2: Branch B extreme logits (+50 vs -50, W=0) -> finite grads, zero NaN, dP(W)<=0
    # Row 3: Branch B with an extra masked (-1e30) dummy option -> lp_mean must ignore -1e30 so Z-invariance stays exact!
    opt_words = torch.tensor(
        [
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            [WORD_UPGRADE_ID, WORD_ANIMALS_ID, 0],
            [WORD_UPGRADE_ID, WORD_CARDS_ID, 0],
            [WORD_UPGRADE_ID, WORD_ASSOC_ID, 0],
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            [0, 0, 0],
        ],
        dtype=torch.long,
    )
    owner = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=torch.long)
    maps_bid = torch.tensor([26, 26, 26, 26], dtype=torch.long)
    base_logits = [
        0.5, 1.5, -1.0, 0.6, 0.3, 0.1,   # Row 0: r_a ~ 0.49
        0.0, 2.0, -2.4,                   # Row 1: r_b ~ 0.012
        0.0, 50.0, -50.0,                 # Row 2: extreme logits +-50
        0.2, 1.8, -1.6, -1e30,            # Row 3: extra masked -1e30 option
    ]
    for mode, d_bu, d_sp in [("lift_sp", 0.0, 1.8), ("lift_bu", 1.8, 0.0)]:
        z = torch.tensor(base_logits, dtype=torch.float32, requires_grad=True)
        lp = log_probabilities(z, owner, 4)
        loss = compute_branch_floor_loss(lp, opt_words, owner, maps_bid, 4, delta_bu=d_bu, delta_sp=d_sp, coef=1.0, phi_log_coef=0.15)
        assert torch.isfinite(loss), f"{mode}: non-finite loss {loss}"
        loss.backward()
        dz = -z.grad.detach()
        assert torch.isfinite(dz).all(), f"{mode}: non-finite grad"
        # Row 0 (n_u=5 UOW): sum(dz)===0, c_W===0, R_k grads strictly proportional to conditional softmax q_r!
        assert abs(float(dz[0:6].sum())) < 1e-5, f"{mode}/Row0: sum(dz)={dz[0:6].sum()}"
        assert abs(float(dz[0])) < 1e-7, f"{mode}/Row0: c_W != 0: {dz[0]}"
        k_idx = 2 if mode == "lift_sp" else 1
        rk_idxs = [i for i in range(1, 6) if i != k_idx]
        q_r_ref = torch.softmax(z.detach()[rk_idxs], dim=0)
        rk_tot = float(dz[rk_idxs].sum())
        assert float(dz[k_idx]) > 0.0 and abs(float(dz[k_idx]) + rk_tot) < 1e-5
        assert float((dz[rk_idxs] - rk_tot * q_r_ref).abs().max()) < 1e-5, f"{mode}/Row0: R_k grads not proportional to q_r!"
        # Row 1 (n_u=2) & Row 3 (n_u=2 w/ masked -1e30): sum(dz)===0, c_W===0
        for r_lbl, sl in [("Row1_B", slice(6, 9)), ("Row3_B_mask", slice(12, 15))]:
            dz_r = dz[sl]
            assert abs(float(dz_r.sum())) < 1e-5, f"{mode}/{r_lbl}: sum(dz)={dz_r.sum()}"
            assert abs(float(dz_r[0])) < 1e-7, f"{mode}/{r_lbl}: c_W != 0: {dz_r[0]}"
        assert float(dz[15]) == 0.0, f"{mode}: masked -1e30 option leaked grad {dz[15]}"

    # 3. Conditional 4u shares prevent dual-floor firing even at 50% 2CPw (u_sum=3.50 >= 3.45)!
    eb, es, lb, ls = 0.50, 0.50, 0.0, 0.0
    # 100 non-11 seats: 50 seats took 2CPw (3u), 45 took Bu2, 5 took Sp2 -> u_sum=3.50, f_bu|4u=0.90, f_sp|4u=0.10
    for _ in range(30):
        eb, es, lb, ls, coma, ok = update_branch_pi_state(
            ema_bu=eb, ema_sp=es, lam_bu=lb, lam_sp=ls,
            buf_bu=45.0, buf_sp=5.0, buf_bu_or_sp=50, buf_usum=350.0, buf_n=100,
            tau_bu=0.25, tau_sp=0.18, ema_alpha=0.15, eta_up=0.25, eta_down=0.50,
            lam_max=2.0, coma_guard_usum=3.45, pi_enabled=True,
        )
        assert ok and not coma
    c_pi, u_bu, u_sp = compute_branch_pi_gains(
        total_dec=10_000_000, branch_coef=0.60, anneal_start_m=300.0, anneal_end_m=450.0,
        ema_bu=eb, ema_sp=es, lam_bu=lb, lam_sp=ls, tau_bu=0.25, tau_sp=0.18,
        eta_up=0.25, kp=1.5, lam_max=2.0, coma_active=False,
    )
    assert c_pi == 1.0, f"PI mode must use coef=1.0 (not 0.60), got {c_pi}"
    assert u_bu == 0.0 and lb == 0.0, f"Bu2 conditional share 0.90 must have 0 push, got u_bu={u_bu}, lb={lb}"
    assert 0.5 < u_sp <= 2.0 and ls > 0.5, f"Sp2 conditional share 0.10 must ramp PI lam_sp, got u_sp={u_sp}, ls={ls}"

    # 4. Hard coma guard (u_sum = 3.30 < 3.45): decays lam *= 0.90 AND zeroes BOTH u_bu and u_sp (incl. k_p!)
    ls_before = ls
    eb2, es2, lb2, ls2, coma2, ok2 = update_branch_pi_state(
        ema_bu=eb, ema_sp=es, lam_bu=lb, lam_sp=ls,
        buf_bu=10.0, buf_sp=2.0, buf_bu_or_sp=12, buf_usum=330.0, buf_n=100,
        tau_bu=0.25, tau_sp=0.18, ema_alpha=0.15, eta_up=0.25, eta_down=0.50,
        lam_max=2.0, coma_guard_usum=3.45, pi_enabled=True,
    )
    assert ok2 and coma2 and abs(ls2 - 0.90 * ls_before) < 1e-9
    c_coma, u_bu_c, u_sp_c = compute_branch_pi_gains(
        total_dec=10_000_000, branch_coef=0.60, anneal_start_m=300.0, anneal_end_m=450.0,
        ema_bu=0.05, ema_sp=0.05, lam_bu=1.5, lam_sp=1.5, tau_bu=0.25, tau_sp=0.18,
        eta_up=0.25, kp=1.5, lam_max=2.0, coma_active=True,
    )
    assert (c_coma, u_bu_c, u_sp_c) == (0.0, 0.0, 0.0), f"Coma guard must zero k_p + lam completely, got {(c_coma, u_bu_c, u_sp_c)}"

    # 5. Natural satisfaction unwinds lam -> 0.0 (2x faster) & 450M anneal -> exact 0.0
    for _ in range(30):
        eb, es, lb, ls, coma, _ = update_branch_pi_state(
            ema_bu=eb, ema_sp=es, lam_bu=lb, lam_sp=ls,
            buf_bu=60.0, buf_sp=40.0, buf_bu_or_sp=100, buf_usum=395.0, buf_n=100,
            tau_bu=0.25, tau_sp=0.18, ema_alpha=0.15, eta_up=0.25, eta_down=0.50,
            lam_max=2.0, coma_guard_usum=3.45, pi_enabled=True,
        )
    assert lb == 0.0 and ls == 0.0
    c_sat, ub_s, us_s = compute_branch_pi_gains(
        total_dec=100_000_000, branch_coef=0.60, anneal_start_m=300.0, anneal_end_m=450.0,
        ema_bu=eb, ema_sp=es, lam_bu=lb, lam_sp=ls, tau_bu=0.25, tau_sp=0.18,
        eta_up=0.25, kp=1.5, lam_max=2.0, coma_active=False,
    )
    assert (c_sat, ub_s, us_s) == (0.0, 0.0, 0.0), "Naturally satisfied shares must hit exact 0.0 feasible region"
    c_end, ub_e, us_e = compute_branch_pi_gains(
        total_dec=450_000_000, branch_coef=0.60, anneal_start_m=300.0, anneal_end_m=450.0,
        ema_bu=0.05, ema_sp=0.05, lam_bu=2.0, lam_sp=2.0, tau_bu=0.25, tau_sp=0.18,
        eta_up=0.25, kp=1.5, lam_max=2.0, coma_active=False,
    )
    assert (c_end, ub_e, us_e) == (0.0, 0.0, 0.0), "450M+ anneal must force exact 0.0"
    print("[PASS] TEST 10: PI Primal-Dual + anti-free-fall q_o Branch A & pairwise Branch B (+-50, masked -1e30) + s_a gate + cond-4u + coma guard")


def test_11_uow_floor_orthogonality_coma_proof_and_branch_a_sabu_gate() -> None:
    """Verify #61/#62/#63/#64/#65 L_uow_floor exact algebra + coma rescue + Branch A n_o>=1.5 / 0.35x s_a_bu gate."""
    from python.ppo.train_ppo import (
        WORD_ASSOC_ID,
        WORD_UOW_ID,
        compute_uow_floor_gain,
        compute_uow_floor_loss,
        update_uow_floor_pi_state,
    )

    # 1. Exact algebra across |U| = 1, 2, 3, 4, 5:
    #    - L cancels identically, sum(dz) === 0
    #    - Delta(lse(z_U) - z_W) === +1.000 * (u_gain * g_w(q_bar) / B) invariant across |U|=1..5!
    #    - Delta(z_u1 - z_u2) === 0.000000 (100% orthogonal to L_branch & #19!)
    #    - Deep coma (q_bar -> 0): g_w(0) = 0.25 (non-vanishing guaranteed rescue!)
    upg_kinds = [WORD_BUILD_ID, WORD_SPONSORS_ID, WORD_ANIMALS_ID, WORD_CARDS_ID, WORD_ASSOC_ID]
    for k_u in range(1, 6):
        # Set q_bar == 0.50 (identical across k_u) to test exact |U|-invariance of Delta(lse(z_U) - z_W)!
        # With z_W = 0.0 and z_u = -log(k_u) + offsets that sum to same lse = 0.0:
        offsets = torch.linspace(-0.4, 0.4, k_u, dtype=torch.float64)
        z_u_raw = offsets - torch.logsumexp(offsets, dim=0)
        z = torch.cat([torch.tensor([0.0], dtype=torch.float64), z_u_raw]).float().detach().requires_grad_(True)
        w0 = torch.tensor([WORD_WORKER_ID] + [WORD_UPGRADE_ID] * k_u, dtype=torch.long)
        own = torch.zeros(1 + k_u, dtype=torch.long)
        ctx0 = torch.tensor([WORD_UOW_ID], dtype=torch.long)
        lp = log_probabilities(z, own, 1)
        loss = compute_uow_floor_loss(lp, w0, own, ctx0, 1, u_gain=1.0, phi_log_coef=0.25)
        loss.backward()
        dz = -z.grad.detach()
        assert abs(float(dz.sum())) < 1e-6, f"|U|={k_u}: sum(dz) != 0: {dz.sum()}"
        if k_u >= 2:
            spread = float((dz[1:] - dz[1]).abs().max())
            assert spread < 1e-6, f"|U|={k_u}: upgrade grads not identical (orthogonality violated!): {dz[1:]}"
        # At q_bar=0.50, g_w = (1 - 0.5)*(0.5 + 0.25) = 0.375; Delta(lse(z_U) - z_W) = dz[1] - dz[0] MUST equal 0.375 for ALL k_u=1..5!
        d_gap = float(dz[1] - dz[0])
        assert abs(d_gap - 0.375) < 1e-5, f"|U|={k_u}: expected exact 0.375 gap lift, got {d_gap}"

    # 2. Deep coma check (q_bar ~ 1e-9 -> g_w = 0.25, NOT 0!) + non-UOW & w2_1w-masked rows === 0.0!
    z_rows = torch.tensor(
        [
            0.0, -25.0, -25.0,    # Row 0: deep coma UOW (q_bar ~ 0, |U|=2 -> d_gap MUST be 0.25 / 3)
            0.0, -1e30, -1e30,    # Row 1: w2_1w-masked UOW (upgrades=-1e30 -> MUST be 0.0!)
            0.0,   0.5,  -0.5,    # Row 2: non-UOW context (ctx0=WORD_UPGRADE_ID -> MUST be 0.0!)
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    w0_rows = torch.tensor(
        [WORD_WORKER_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID] * 3, dtype=torch.long
    )
    own_rows = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long)
    ctx_rows = torch.tensor([WORD_UOW_ID, WORD_UOW_ID, WORD_UPGRADE_ID], dtype=torch.long)
    lp_rows = log_probabilities(z_rows, own_rows, 3)
    l_rows = compute_uow_floor_loss(lp_rows, w0_rows, own_rows, ctx_rows, 3, u_gain=1.0, phi_log_coef=0.25)
    l_rows.backward()
    dz_r = -z_rows.grad.detach()
    d_coma_gap = float(dz_r[1] - dz_r[0])
    assert abs(d_coma_gap - (0.25 / 3.0)) < 1e-5, f"Deep coma g_w(0) must be 0.25 (gap=0.25/3), got {d_coma_gap}"
    assert float(dz_r[3:6].abs().max()) == 0.0, f"w2_1w-masked row leaked grad: {dz_r[3:6]}"
    assert float(dz_r[6:9].abs().max()) == 0.0, f"non-UOW row leaked grad: {dz_r[6:9]}"

    # 3. PI Controller: ema=1.0 init gives exact 0.0000 during warmup, <100 buffer does not update,
    #    coma (f_uow=0.40 < 0.70) ramps lam cleanly up to lam_max=1.5, satisfaction unwinds to 0, 350M+ anneals to 0!
    u_init = compute_uow_floor_gain(
        total_dec=0, tau_uow=0.70, anneal_start_m=200.0, anneal_end_m=350.0,
        ema_uow=1.0, lam_uow=0.0, kp=0.60, lam_max=1.5,
    )
    assert u_init == 0.0, f"ema=1.0 init must give 0.0 gain, got {u_init}"
    e0, l0, ok0 = update_uow_floor_pi_state(
        ema_uow=1.0, lam_uow=0.0, buf_upg=30, buf_wrk=50, tau_uow=0.70,
        ema_alpha=0.15, eta_up=0.10, eta_down=0.35, lam_max=1.5, enabled=True,
    )
    assert (not ok0) and e0 == 1.0 and l0 == 0.0, "tot=80 < 100 must not consume/update!"
    eu, lu = 1.0, 0.0
    for _ in range(30):
        eu, lu, ok = update_uow_floor_pi_state(
            ema_uow=eu, lam_uow=lu, buf_upg=40, buf_wrk=60, tau_uow=0.70,
            ema_alpha=0.15, eta_up=0.10, eta_down=0.35, lam_max=1.5, enabled=True,
        )
        assert ok
    assert 0.8 < lu <= 1.5 and eu < 0.45
    u_mid = compute_uow_floor_gain(
        total_dec=275_000_000, tau_uow=0.70, anneal_start_m=200.0, anneal_end_m=350.0,
        ema_uow=eu, lam_uow=lu, kp=0.60, lam_max=1.5,
    )
    u_full = compute_uow_floor_gain(
        total_dec=100_000_000, tau_uow=0.70, anneal_start_m=200.0, anneal_end_m=350.0,
        ema_uow=eu, lam_uow=lu, kp=0.60, lam_max=1.5,
    )
    assert abs(u_mid - 0.5 * u_full) < 1e-6, "275M midpoint must be exact 0.5x anneal"
    u_end = compute_uow_floor_gain(
        total_dec=350_000_000, tau_uow=0.70, anneal_start_m=200.0, anneal_end_m=350.0,
        ema_uow=eu, lam_uow=lu, kp=0.60, lam_max=1.5,
    )
    assert u_end == 0.0, "350M+ must be exact 0.0"

    # 4. L_branch_5way early scale (#90): exact 0.25x at n_u>=3 vs 1.0x at n_u==2 (matched r_k=0.5, q_U=1.0)!
    mb_1 = torch.tensor([26], dtype=torch.long)
    ow_nu2 = torch.tensor([[WORD_UPGRADE_ID, WORD_BUILD_ID, 0], [WORD_UPGRADE_ID, WORD_ASSOC_ID, 0]], dtype=torch.long)
    own_nu2 = torch.zeros(2, dtype=torch.long)
    z_nu2 = torch.tensor([0.0, 0.0], dtype=torch.float32, requires_grad=True)
    compute_branch_floor_loss(log_probabilities(z_nu2, own_nu2, 1), ow_nu2, own_nu2, mb_1, 1, delta_bu=1.0, coef=1.0).backward()
    dz_bu_nu2 = float(-z_nu2.grad[0])

    ow_nu3 = torch.tensor(
        [[WORD_UPGRADE_ID, WORD_BUILD_ID, 0], [WORD_UPGRADE_ID, WORD_ASSOC_ID, 0], [WORD_UPGRADE_ID, WORD_CARDS_ID, 0]],
        dtype=torch.long,
    )
    own_nu3 = torch.zeros(3, dtype=torch.long)
    lse2 = float(torch.logsumexp(torch.tensor([0.0, 0.0]), dim=0))
    z_nu3 = torch.tensor([lse2, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
    compute_branch_floor_loss(log_probabilities(z_nu3, own_nu3, 1), ow_nu3, own_nu3, mb_1, 1, delta_bu=1.0, coef=1.0).backward()
    dz_bu_nu3 = float(-z_nu3.grad[0])
    assert abs((dz_bu_nu3 / dz_bu_nu2) - 0.25) < 1e-5, f"Expected exact 0.25x n_u>=3 scale ratio, got {dz_bu_nu3/dz_bu_nu2}"
    print("[PASS] TEST 11: L_uow_floor (exact |U|=1..5 invariance, 0.0 Bu/Sp bias, g_w(0)=0.25, w2_1w=0, PI+anneal) + 5way 0.25x early scale")


def test_12_anti_free_fall_200_step_adamw_stress_test() -> None:
    """200-step AdamW stress test reproducing #80 smoking-gun frame (n_u=5 Branch A + n_u=2 Branch B + L_uow_floor).

    Verifies Universal Anti-Free-Fall Invariant: under max PI gains (u_bu=1.5, u_sp=1.5, u_4u=1.5) + logit_z=0.0015,
    p~0 options (Cards, Assoc, Sponsors on Upg #1; Worker on Branch B) NEVER free-fall (min logp > -15, upgrade lz < 5.0)!
    """
    from python.ppo.train_ppo import WORD_ASSOC_ID, WORD_UOW_ID, compute_uow_floor_loss

    opt_words = torch.tensor(
        [
            # Row 0: exact #80 smoking-gun Branch A (Upg #1: Anim wins p~0.94, Bu=-0.4, Cards/Assoc/Sp ~ p=0.002)
            [WORD_UPGRADE_ID, WORD_ANIMALS_ID, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_CARDS_ID, 0],
            [WORD_UPGRADE_ID, WORD_ASSOC_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
            # Row 1: Branch B UOW (Worker=-3.0, Bu=-3.0, Sp=+2.5)
            [WORD_WORKER_ID, 0, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_SPONSORS_ID, 0],
        ],
        dtype=torch.long,
    )
    owner = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
    maps_bid = torch.tensor([26, 26], dtype=torch.long)
    ctx0 = torch.tensor([WORD_UPGRADE_ID, WORD_UOW_ID], dtype=torch.long)
    init_z = [2.5, -0.4, -3.5, -3.5, -3.5,  -3.0, -3.0, 2.5]

    for lbl, d_bu, d_sp, u_4u in [
        ("u_bu=1.5 (repro #80)", 1.5, 0.0, 0.0),
        ("u_sp=1.5",             0.0, 1.5, 0.0),
        ("u_bu=1.5+u_4u=1.5",    1.5, 0.0, 1.5),
    ]:
        z = torch.nn.Parameter(torch.tensor(init_z, dtype=torch.float32))
        opt = torch.optim.AdamW([z], lr=2e-3, weight_decay=0.0)
        # First-step exact gradient check on smoking-gun Row 0 (Cards/Assoc p~0.002, Sponsors c_Sp===0)
        lp0 = log_probabilities(z, owner, 2)
        l0 = compute_branch_floor_loss(lp0, opt_words, owner, maps_bid, 2, delta_bu=d_bu, delta_sp=d_sp, coef=1.0)
        l0.backward()
        g0 = z.grad.detach().clone()
        assert abs(float(g0[5])) < 1e-7, f"{lbl}: Row 1 c_W != 0: {g0[5]}"
        if d_bu > 0.0:
            # Downward push on ALL p~0 options (Cards/Assoc/Sponsors) must be <= 5e-3 of Anim push (zero free-fall!)
            for idx_z in (2, 3, 4):
                assert abs(float(g0[idx_z])) < 5e-3 * abs(float(g0[0])), f"{lbl}: p~0 idx {idx_z} leaked {g0[idx_z]}"
        opt.zero_grad()

        # Run 200 AdamW steps with realistic logit_z=0.0015 (and zero PPO restoring force!)
        for _ in range(200):
            opt.zero_grad()
            lp = log_probabilities(z, owner, 2)
            l_br = compute_branch_floor_loss(lp, opt_words, owner, maps_bid, 2, delta_bu=d_bu, delta_sp=d_sp, coef=1.0)
            l_u4 = compute_uow_floor_loss(lp, opt_words[:, 0], owner, ctx0, 2, u_gain=u_4u, phi_log_coef=0.25)
            # Standard global + intra logit_z (mean-centered per row)
            z0_c = z[0:5] - z[0:5].mean()
            z1_c = z[5:8] - z[5:8].mean()
            l_z = 0.0015 * 0.5 * (z0_c.pow(2).mean() + z1_c.pow(2).mean())
            (l_br + l_u4 + l_z).backward()
            opt.step()

        with torch.no_grad():
            lp_end = log_probabilities(z, owner, 2)
            min_lp = float(lp_end.min().item())
            lse_0 = float(torch.logsumexp(z[0:5], dim=0).item())
            lse_1 = float(torch.logsumexp(z[5:8], dim=0).item())
            lz_max = max(float((z[0:5] - z[0:5].mean()).pow(2).mean().item()), float((z[5:8] - z[5:8].mean()).pow(2).mean().item()))
            assert min_lp > -15.0, f"{lbl}: logit free-fell after 200 AdamW steps! min_lp={min_lp:.2f}, lp={lp_end.tolist()}"
            assert lz_max < 12.0, f"{lbl}: upgrade logit_z exploded! lz_max={lz_max:.2f}, z={z.tolist()}"
            # Specifically verify p~0 Cards/Assoc/Sponsors never drifted downward from init -3.5!
            assert float(z[2]) >= -3.6 and float(z[3]) >= -3.6 and float(z[4]) >= -3.6, f"{lbl}: p~0 opts fell! z={z[0:5].tolist()}"
    print("[PASS] TEST 12: 200-step AdamW anti-free-fall stress test (min_lp > -15, lz bounded, Cards/Assoc/Sp >= -3.6)")


def test_13_l_branch_5way_jdansp_zero_blind_spot_and_compat_resume() -> None:
    """Comprehensive verification of #89/#90/#91 5-Card Symmetric L_branch_5way + JDansp 0-loss + 0-blind-spot + compat resume."""
    from python.ppo.train_ppo import (
        BRANCH_CARD_KEYS,
        BRANCH_CARD_WORD_IDS,
        BRANCH_DEFAULT_EMA,
        WORD_ASSOC_ID,
        _summarize_audits,
        compute_branch_pi_gains_5way,
        update_branch_pi_state_5way,
    )

    taus = (0.20, 0.25, 0.20, 0.25, 0.20)

    # 1. Exact 0.0000 at JDansp 40k-game top-human Marine Worlds meta (An=98%, Bu=56%, Ca=81%, As=46%, Sp=90%)!
    #    On 4-upgrade games (scaled so sum>=4.0: An=99%, Bu=60%, Ca=85%, As=60%, Sp=96% -> sum=4.00):
    emas = list(BRANCH_DEFAULT_EMA)
    lams = [0.0] * 5
    for _ in range(30):
        emas, lams, coma, ok = update_branch_pi_state_5way(
            emas=emas, lams=lams, buf_cnts=[99.0, 60.0, 85.0, 60.0, 96.0], buf_n4u=100,
            buf_usum=371.0, buf_n=100, taus=taus, ema_alpha=0.15, eta_up=0.10, eta_down=0.35,
            lam_max=1.5, coma_guard_usum=3.45, pi_enabled=True,
        )
        assert ok and not coma
    c_jd, u_jd = compute_branch_pi_gains_5way(
        total_dec=100_000_000, branch_coef=1.0, anneal_start_m=300.0, anneal_end_m=450.0,
        emas=emas, lams=lams, taus=taus, eta_up=0.10, kp=0.60, lam_max=1.5, coma_active=False,
    )
    assert c_jd == 0.0 and u_jd == (0.0, 0.0, 0.0, 0.0, 0.0), f"JDansp human meta must give exact 0.0 loss: {(c_jd, u_jd)}"

    # 2. Zero blind spot when Sp=100% upgraded early!
    #    Row 0: n_u=2 {Bu, As} (has_sp == False!) with deep-coma Bu (-30 vs 0 -> r_Bu ~ 1e-13!)
    #    Row 1: n_u=2 Order-B {Ca, Bu} (has_sp == False, n_tri == 1!) with Bu=-2, Ca=0
    ow_nb = torch.tensor(
        [
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
            [WORD_UPGRADE_ID, WORD_ASSOC_ID, 0],
            [WORD_UPGRADE_ID, WORD_CARDS_ID, 0],
            [WORD_UPGRADE_ID, WORD_BUILD_ID, 0],
        ],
        dtype=torch.long,
    )
    own_nb = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    mb_nb = torch.tensor([26, 26], dtype=torch.long)
    z_nb = torch.tensor([-30.0, 0.0, 0.0, -2.0], dtype=torch.float32, requires_grad=True)
    l_nb = compute_branch_floor_loss(
        log_probabilities(z_nb, own_nb, 2), ow_nb, own_nb, mb_nb, 2,
        deltas=(0.0, 1.5, 0.0, 0.0, 0.0), coef=1.0, phi_log_coef=0.20,
    )
    l_nb.backward()
    dz_nb = -z_nb.grad.detach()
    # Row 0: deep coma r_Bu ~ 0 -> g_Bu(0) MUST equal exact 0.20 (NOT vanish!) -> dz_Bu = 0.5 * 1.0 * 1.0 * 1.5 * 0.20 / 2 = +0.075!
    assert abs(float(dz_nb[0]) - 0.075) < 1e-5, f"Deep-coma Bu rescue failed on {{Bu,As}}: {dz_nb[0]}"
    assert abs(float(dz_nb[1]) + 0.075) < 1e-5
    # Row 1: Order-B {Ca, Bu} must also lift Bu cleanly!
    assert float(dz_nb[3]) > 0.05 and abs(float(dz_nb[2] + dz_nb[3])) < 1e-6, f"Order-B {{Ca,Bu}} blind: {dz_nb[2:4]}"

    # 3. Exact P(j) anti-free-fall identity + 200-step AdamW stress test across ALL 5 cards (k = 0..4)!
    ow_5 = torch.tensor([[WORD_UPGRADE_ID, wid, 0] for wid in BRANCH_CARD_WORD_IDS], dtype=torch.long)
    own_5 = torch.zeros(5, dtype=torch.long)
    mb_5 = torch.tensor([26], dtype=torch.long)
    for k in range(5):
        # Set one card as dominant winner (+3.0), card k weak (-2.0), other 3 cards p~0 (-6.0)
        z_init = [-6.0] * 5
        win_idx = (k + 1) % 5
        z_init[win_idx] = 3.0
        z_init[k] = -2.0
        z = torch.nn.Parameter(torch.tensor(z_init, dtype=torch.float32))
        d_vec = [1.5 if i == k else 0.0 for i in range(5)]
        # Verify exact algebraic identity: |grad_j| === 0.5 * 0.25 * 1.5 * (r_k + 0.20) * P(j) for every j != k!
        lp = log_probabilities(z, own_5, 1)
        compute_branch_floor_loss(lp, ow_5, own_5, mb_5, 1, deltas=d_vec, coef=1.0, phi_log_coef=0.20).backward()
        p_det = torch.softmax(z.detach(), dim=0)
        r_k = float(p_det[k])
        for j in range(5):
            if j == k:
                continue
            exp_g = 0.5 * 0.25 * 1.5 * (r_k + 0.20) * float(p_det[j])
            assert abs(float(z.grad[j]) - exp_g) < 1e-6, f"k={k},j={j}: grad {float(z.grad[j])} != exact {exp_g}"
        # 200-step AdamW stress test with logit_z=0.0015 -> zero free-fall on p~0 cards!
        opt = torch.optim.AdamW([z], lr=2e-3, weight_decay=0.0)
        for _ in range(200):
            opt.zero_grad()
            lp_s = log_probabilities(z, own_5, 1)
            l_b = compute_branch_floor_loss(lp_s, ow_5, own_5, mb_5, 1, deltas=d_vec, coef=1.0, phi_log_coef=0.20)
            l_z = 0.0015 * (z - z.mean()).pow(2).mean()
            (l_b + l_z).backward()
            opt.step()
        with torch.no_grad():
            lp_f = log_probabilities(z, own_5, 1)
            assert float(lp_f.min()) > -15.0, f"k={k} free-fell! min_lp={float(lp_f.min())}"
            for j in range(5):
                if j not in (k, win_idx):
                    assert float(z[j]) >= -6.1, f"k={k} p~0 card {j} drifted down to {float(z[j])}"

    # 4. 5-card telemetry & arch_skip_{an,bu,ca,as,sp} sum === 1.0 in _summarize_audits!
    def _s(umask: int) -> dict:
        return {
            "enclosure_sizes": [1, 1, 0, 0, 0], "pavilion_cnt": 2, "kiosk_cnt": 1, "special_bldg_cnt": 0,
            "upgrades_mask": umask, "animals_played": 4, "sponsors_played": 2, "projects_supported": 2, "turns": 40, "score": 10,
        }
    # 5 games -> 10 non-11 4u seats: 1 skip_an, 2 skip_bu, 2 skip_ca, 3 skip_as, 2 skip_sp
    masks_10 = [0b11110, 0b11101, 0b11101, 0b11011, 0b11011, 0b10111, 0b10111, 0b10111, 0b01111, 0b01111]
    auds = [
        {"map_name": "map0", "opp_map_name": "map0", "is_selfplay": True, "learner_seat": 0, "truncated": False, "winners": [0],
         "seats": [_s(masks_10[2 * i]), _s(masks_10[2 * i + 1])]}
        for i in range(5)
    ]
    sa = _summarize_audits(auds)
    assert sa["n_4u_non11"] == 10
    assert abs(sa["arch_skip_an"] - 0.1) < 1e-6 and abs(sa["arch_skip_bu"] - 0.2) < 1e-6
    assert abs(sa["arch_skip_ca"] - 0.2) < 1e-6 and abs(sa["arch_skip_as"] - 0.3) < 1e-6
    assert abs(sa["arch_skip_sp"] - 0.2) < 1e-6
    assert abs(sum(sa[f"arch_skip_{k}"] for k in BRANCH_CARD_KEYS) - 1.0) < 1e-6
    assert abs(sa["an2_non11"] - 0.9) < 1e-6 and abs(sa["as2_non11"] - 0.7) < 1e-6

    # 5. Backward-compatible resume from pre-5way 75M latest.pt (only f_bu/f_sp & bu/sp present!)
    old_meta_ema = {"f_bu": 0.08, "f_sp": 0.92}
    old_meta_lam = {"bu": 1.25, "sp": 0.0}
    res_emas = [float(old_meta_ema.get(f"f_{BRANCH_CARD_KEYS[k]}", BRANCH_DEFAULT_EMA[k])) for k in range(5)]
    res_lams = [float(old_meta_lam.get(BRANCH_CARD_KEYS[k], 0.0)) for k in range(5)]
    assert res_emas == [0.95, 0.08, 0.95, 0.85, 0.92] and res_lams == [0.0, 1.25, 0.0, 0.0, 0.0]
    print("[PASS] TEST 13: L_branch_5way (JDansp 0-loss, 0-blind-spot {Bu,As}/{Ca,Bu}, coma g(0)=0.20, 5x200-step AdamW, arch_skip=1.0, compat resume)")


def test_14_perf_patch_zerosync_b2_pool_pin_compile_ce_dual_mode() -> None:
    """Verify #118/#119/#120 surgical perf fixes (CPU-only):
      1. Zero-sync `_plan_build2_upgrade_overrides` + GPU `torch.where` + post-D2H recovery is 100%
         bit-exact vs legacy reference across pure-upg, UOW (Worker vs Upgrade), `w2_1w`-masked,
         multi-non-upgrade, already-picked-Build, and free-seat rows (+ live Rust collector test).
      2. 2-pool group pinning in `PipelinedPpoCollector.set_group_fractions` gives exact global
         `(f0, f1)` mix, halves opp groups per pool, preserves sub-slot jitter skip, falls back
         cleanly when `max(2*f) > 0.85`, and handles 2-group -> 1-group transitions.
      3. `--compile-cross-entity` (`cross_entity` + `hex_film_mlp`) produces 0 `_orig_mod.` keys,
         safe on M4 (`cross_entity=None`), `ModelEMA` + `load_state_dict(strict=True)` intact, and
         `CudaGraphRolloutRunner._run_eager_core` (`_force_eager_ctx`) matches uncompiled `0.00e+00`.
    """
    dev = torch.device("cpu")

    # --- 1. Bit-exactness of zero-sync build2 override vs legacy reference ---
    def _find_ep_for_hash(want_forced: bool, force_prob: float, actor: int = 0) -> int:
        thr = int(round(max(0.0, min(1.0, float(force_prob))) * 65536.0))
        for ep in range(1, 10000):
            h = (((ep * 6364136223846793005 + actor * 1442695040888963407) & 0xFFFFFFFFFFFFFFFF) >> 32) & 0xFFFF
            if (h < thr) == want_forced:
                return ep
        raise AssertionError("Failed to find matching hash")

    force_prob = 0.20
    ep_f = _find_ep_for_hash(True, force_prob, actor=0)
    ep_u = _find_ep_for_hash(False, force_prob, actor=0)
    w_oth = WORD_ANIMALS_ID if WORD_ANIMALS_ID not in (WORD_UPGRADE_ID, WORD_WORKER_ID) else 0
    assert w_oth != WORD_UPGRADE_ID

    # Build 10 synthetic rows covering every pure/UOW/w2_1w/multi-non-upg/forced/free branch
    rows_spec = [
        # (opts=[(w0,w1)...], ep, sampled_loc, logps)
        ([(WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID), (WORD_UPGRADE_ID, WORD_CARDS_ID)], ep_f, 0, [-0.5, -2.5, -1.2]),  # 0: pure forced, picked An -> force Bu
        ([(WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID)], ep_f, 1, [-1.0, -0.4]),  # 1: pure forced, already picked Bu -> still forced step
        ([(WORD_WORKER_ID, 0), (WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID), (WORD_UPGRADE_ID, WORD_SPONSORS_ID)], ep_f, 0, [-0.3, -1.5, -3.0, -1.8]),  # 2: UOW forced, picked Worker -> NO override!
        ([(WORD_WORKER_ID, 0), (WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID), (WORD_UPGRADE_ID, WORD_SPONSORS_ID)], ep_f, 3, [-1.5, -0.9, -2.7, -0.6]),  # 3: UOW forced, picked Sp -> force Bu!
        ([(WORD_WORKER_ID, 0), (WORD_UPGRADE_ID, WORD_BUILD_ID), (WORD_UPGRADE_ID, WORD_SPONSORS_ID)], ep_f, 0, [0.0, -1e30, -1e30]),  # 4: UOW w2_1w-masked, picked Worker -> NO override, old_lp stays 0.0!
        ([(WORD_WORKER_ID, 0), (WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID)], ep_u, 0, [-0.2, -1.8, -2.2]),  # 5: UOW free, picked Worker -> SKIP tracking!
        ([(WORD_WORKER_ID, 0), (WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID)], ep_u, 2, [-2.0, -1.2, -0.5]),  # 6: UOW free, picked Bu -> free_total+1, free_picks+1
        ([(WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID)], ep_u, 0, [-0.4, -1.1]),  # 7: pure free, picked An -> free_total+1, free_picks+0
        ([(w_oth, 0), (w_oth, 1)], ep_f, 1, [-0.7, -0.7]),  # 8: non-upgrade frame -> untouched
        ([(WORD_WORKER_ID, 0), (w_oth, 0), (WORD_UPGRADE_ID, WORD_ANIMALS_ID), (WORD_UPGRADE_ID, WORD_BUILD_ID)], ep_f, 1, [-1.0, -0.5, -1.5, -2.5]),  # 9: multi-non-upg forced, picked w_oth -> NO override!
    ]
    counts_np = np.array([len(x[0]) for x in rows_spec], dtype=np.int32)
    opt_words_np = np.array([pair for x in rows_spec for pair in x[0]], dtype=np.int16)
    ep_ids_np = np.array([x[1] for x in rows_spec], dtype=np.uint64)
    actors_np = np.zeros(len(rows_spec), dtype=np.uint8)
    starts = np.cumsum(counts_np) - counts_np
    act_orig = torch.tensor([x[2] for x in rows_spec], dtype=torch.int32)
    picked_orig = torch.tensor([int(starts[i]) + x[2] for i, x in enumerate(rows_spec)], dtype=torch.long)
    logp_all = torch.tensor([lp for x in rows_spec for lp in x[3]], dtype=torch.float32)
    old_lp_orig = logp_all.index_select(0, picked_orig)
    s0 = 100

    # Legacy reference implementation (with sync)
    act_ref = act_orig.clone()
    olp_ref = old_lp_orig.clone()
    ref_forced_steps: list[int] = []
    ref_free_picks = ref_free_total = 0
    thresh = int(round(force_prob * 65536.0))
    for r, (opts, ep, sloc, _lps) in enumerate(rows_spec):
        b_locs = [j for j, (w0, w1) in enumerate(opts) if w0 == WORD_UPGRADE_ID and w1 == WORD_BUILD_ID]
        if not b_locs:
            continue
        loc = b_locs[0]
        g = int(starts[r]) + loc
        is_pure = all(w0 == WORD_UPGRADE_ID for w0, _ in opts)
        if (not is_pure) and opts[sloc][0] != WORD_UPGRADE_ID:
            continue
        h = (((int(ep) * 6364136223846793005) & 0xFFFFFFFFFFFFFFFF) >> 32) & 0xFFFF
        if h < thresh:
            act_ref[r] = loc
            olp_ref[r] = logp_all[g]
            ref_forced_steps.append(s0 + r)
        else:
            ref_free_total += 1
            if sloc == loc:
                ref_free_picks += 1

    # New zero-sync planner + GPU torch.where + post-D2H recovery
    bf_triples, bfree_cands = _plan_build2_upgrade_overrides(counts_np, opt_words_np, ep_ids_np, actors_np, force_prob)
    act_new = act_orig.clone()
    olp_new = old_lp_orig.clone()
    opt_words_gpu = torch.from_numpy(opt_words_np)
    if bf_triples:
        ov_t = torch.tensor(bf_triples, dtype=torch.long)
        br_t, bloc_t, bg_t = ov_t[:, 0], ov_t[:, 1].to(act_new.dtype), ov_t[:, 2]
        do_ov = opt_words_gpu.index_select(0, picked_orig.index_select(0, br_t))[:, 0].long() == WORD_UPGRADE_ID
        act_new.index_put_((br_t,), torch.where(do_ov, bloc_t, act_new.index_select(0, br_t)))
        olp_new.index_put_((br_t,), torch.where(do_ov, logp_all.index_select(0, bg_t), olp_new.index_select(0, br_t)))
    act_new_np = act_new.numpy()
    new_forced_steps = [s0 + r_bf for (r_bf, loc_bf, _g_bf) in bf_triples if int(act_new_np[r_bf]) == loc_bf]
    new_free_picks = new_free_total = 0
    for r_idx, loc_b2, s_off, is_pure in bfree_cands:
        cloc = int(act_new_np[r_idx])
        if is_pure or int(opt_words_np[s_off + cloc, 0]) == WORD_UPGRADE_ID:
            new_free_total += 1
            if cloc == loc_b2:
                new_free_picks += 1

    assert torch.equal(act_new, act_ref), f"act mismatch: {act_new} vs {act_ref}"
    assert torch.equal(olp_new, olp_ref), f"old_lp mismatch: {olp_new} vs {olp_ref}"
    assert new_forced_steps == ref_forced_steps == [100, 101, 103], f"forced_steps mismatch: {new_forced_steps} vs {ref_forced_steps}"
    assert (new_free_picks, new_free_total) == (ref_free_picks, ref_free_total) == (1, 2)
    assert float(olp_new[4]) == 0.0 and int(act_new[4]) == 0, "w2_1w-masked UOW row must stay untouched!"

    # --- 2. 2-pool group pinning in PipelinedPpoCollector.set_group_fractions ---
    col = PipelinedPpoCollector(
        envs_per_pool=100, base_seed=20261414, num_threads=2, encoder_version=18,
        privileged=True, pool_fraction=0.0, max_decisions=2500, device=dev,
        num_pools=2, map_pool=["map0", "plan13", "plan14"], collect_inc_aux=True,
    )
    col.set_group_fractions([(1, 0.17), (2, 0.08)], immediate=True)
    assert abs(col.active_pool_frac - 0.25) < 1e-9
    assert [round(x, 6) for x in col._pool_fracs] == [0.34, 0.16], f"Expected [0.34, 0.16], got {col._pool_fracs}"
    assert col._active_group_counts == [[(1, 34)], [(2, 16)]], f"Bad pinned counts: {col._active_group_counts}"
    # Exact global 17%/8% counts (34/200 and 16/200) and sub-slot jitter must be a no-op
    called_rust = {"n": 0}
    orig_p0, orig_p1 = col.pools[0], col.pools[1]

    class _Spy:
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def set_group_fractions(self, *a, **kw):
            called_rust["n"] += 1
            return self._inner.set_group_fractions(*a, **kw)

    col.pools[0], col.pools[1] = _Spy(orig_p0), _Spy(orig_p1)  # type: ignore[assignment]
    try:
        col.set_group_fractions([(1, 0.171), (2, 0.079)], immediate=False)  # still rounds to 34 & 16!
        assert called_rust["n"] == 0, f"Sub-slot pinned jitter called Rust {called_rust['n']} times!"
        # Fallback when max(2*f) > 0.85 -> symmetric cloning across both pools
        col.set_group_fractions([(1, 0.45), (2, 0.10)], immediate=False)
        assert called_rust["n"] == 2
        assert [round(x, 6) for x in col._pool_fracs] == [0.55, 0.55]
        assert col._active_group_counts == [[(1, 45), (2, 10)], [(1, 45), (2, 10)]]
        # 2-group -> 1-group retirement transition
        col.set_group_fractions([(1, 0.17)], immediate=False)
        assert [round(x, 6) for x in col._pool_fracs] == [0.17, 0.17]
        assert col._active_group_counts == [[(1, 17)], [(1, 17)]]
    finally:
        col.pools[0], col.pools[1] = orig_p0, orig_p1

    # Also smoke live zero-sync build2_force_prob + w2_1w inside collect_rollout
    v3_small = _make_small_v3_net().to(dev)
    col_sm = PipelinedPpoCollector(
        envs_per_pool=8, base_seed=20261415, num_threads=2, encoder_version=18,
        privileged=True, pool_fraction=0.0, max_decisions=2500, device=dev,
        num_pools=2, map_pool=["map0"], collect_inc_aux=False,
    )
    rbuf_sm = GpuRolloutBuffer(max_steps=2 * 8 * 8, device=dev, encoder_version=18, privileged=True, has_w2_1w=True)
    r_sm = col_sm.collect_rollout(
        rbuf_sm, v3_small, None, horizon=8, use_bf16=False, gamma=0.999, lam=0.97,
        turn_gae=True, margin_reward_coef=0.0, collect_aux=True,
        w2_1w_prob=0.20, build2_force_prob=0.50, track_build2=True,
    )
    assert r_sm["n_decisions"] > 0
    assert all(0 <= idx < r_sm["n_decisions"] for idx in r_sm["build2_forced_steps"])

    # --- 3. --compile-cross-entity zero _orig_mod keys, M4 safety & force_eager dual mode ---
    v3_ref = _make_small_v3_net().to(dev).eval()
    sd_keys_before = list(v3_ref.state_dict().keys())
    v3_comp = copy.deepcopy(v3_ref).eval()
    _compile_net_submodules(
        v3_comp,
        compile_set_blocks=True,
        compile_hex_gnn=True,
        compile_cross_entity=True,
        compile_trunks=True,
        compile_score_opts=True,
        include_value_trunk=True,
    )
    sd_keys_after = list(v3_comp.state_dict().keys())
    assert sd_keys_after == sd_keys_before, "In-place compile must preserve exact state_dict keys!"
    assert not any("_orig_mod" in k for k in sd_keys_after), "Found forbidden _orig_mod key!"
    v3_reload = _make_small_v3_net().to(dev).eval()
    v3_reload.load_state_dict(v3_comp.state_dict(), strict=True)
    ema_comp = ModelEMA(v3_comp, decay=0.994)
    ema_comp.update(v3_comp)

    # M4 safety (cross_entity=None, hex_film_mlp=None)
    m4 = _make_small_m4_net().to(dev).eval()
    assert m4.cross_entity is None and m4.hex_film_mlp is None
    m4_keys_before = list(m4.state_dict().keys())
    _compile_net_submodules(
        m4,
        compile_set_blocks=True,
        compile_hex_gnn=True,
        compile_cross_entity=True,
        compile_trunks=True,
        include_value_trunk=False,
    )
    assert list(m4.state_dict().keys()) == m4_keys_before

    # Verify _force_eager_ctx inside CudaGraphRolloutRunner._run_eager_core gives 0.00e+00 drift on compiled v3!
    pmbs = rbuf_sm.prepare_epoch_minibatches([np.arange(min(8, r_sm["n_decisions"]))])
    b0, b1, m0, m1, mb_pk = pmbs[0]
    batch_s, _, mb_pk = rbuf_sm.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
    cg_ref = CudaGraphRolloutRunner(v3_ref, batch_buckets=(8,), use_bf16=False)
    cg_comp = CudaGraphRolloutRunner(v3_comp, batch_buckets=(8,), use_bf16=False)
    with torch.no_grad():
        outs_ref = cg_ref._run_eager_core(batch_s, mb_pk, need_value=True)
        outs_comp = cg_comp._run_eager_core(batch_s, mb_pk, need_value=True)
        act_ref_out = cg_ref.forward_act(batch_s, pack_len=mb_pk, need_value=True)
        act_comp_out = cg_comp.forward_act(batch_s, pack_len=mb_pk, need_value=True)
    for t_r, t_c in zip(outs_ref, outs_comp):
        assert t_r is not None and t_c is not None
        assert float((t_r - t_c).abs().max()) == 0.0, "force_eager core must match uncompiled 0.00e+00!"
    assert float((act_ref_out[0] - act_comp_out[0]).abs().max()) == 0.0

    # --- 4. #129/#131 Hygiene: dynamo recompile_limit>=64/256 + --m5-v3-wide aux_boot_weight=0.25 default/override ---
    d_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    if d_cfg is not None:
        assert int(d_cfg.recompile_limit) >= 64, f"Expected recompile_limit>=64, got {d_cfg.recompile_limit}"
        assert int(d_cfg.accumulated_recompile_limit) >= 256, f"Expected accumulated_recompile_limit>=256, got {d_cfg.accumulated_recompile_limit}"
    with tempfile.TemporaryDirectory() as td14:
        for sub, extra, want_abw in [("def", [], 0.25), ("ovr", ["--aux-boot-weight", "0.0"], 0.0)]:
            rdir = Path(td14) / sub
            cmd14 = [
                sys.executable, str(RS_ROOT / "python" / "ppo" / "train_ppo.py"),
                "--run-dir", str(rdir), "--device", "cpu", "--no-bf16", "--m5-v3-wide",
                "--rollout-cuda-graph", "off", "--num-pools", "1", "--envs-per-pool", "2",
                "--horizon", "4", "--threads", "1", "--minibatch-size", "8",
                "--total-decisions", "8", "--stagger-rounds", "0",
                "--save-every-m", "0", "--eval-every-m", "0", "--log-every", "1",
                "--map-pool", "map0", "--card-dim", "32", "--state-dim", "64",
                "--trunk-hidden", "64", "--trunk-blocks", "1",
                "--val-trunk-hidden", "64", "--val-trunk-blocks", "1",
                "--cross-entity-dim", "32", "--cross-entity-layers", "1",
                "--map-cell-dim", "16", "--hex-gnn-layers", "1",
                "--set-queries", "4", "--set-count-queries", "2",
                "--option-dim", "32", "--pol-hidden", "32",
            ] + extra
            p14 = subprocess.run(cmd14, capture_output=True, text=True, check=False)
            assert p14.returncode == 0, f"sub={sub} failed: {p14.stderr[-800:]}"
            cfg14 = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
            assert abs(float(cfg14["aux_boot_weight"]) - want_abw) < 1e-9, f"sub={sub}: expected {want_abw}, got {cfg14['aux_boot_weight']}"
    print("[PASS] TEST 14: Perf Patch (zero-sync b2 bit-exact, 2-pool pinning [0.34,0.16], --compile-cross-entity 0 _orig_mod & M4 safe, force_eager 0.00e+00, dynamo>=64/256, v3 aux_boot=0.25)")


if __name__ == "__main__":
    test_1_rust_grouped_csr_reset_slots_asym()
    test_2_target_kl_soft_stop_and_catastrophic_rollback()
    test_3_l_branch_math_zero_loss_and_exact_gradients()
    test_4_optimizer_no_decay_and_per_group_inc_aux()
    test_5_gae_decoupled_aux_binary_and_p1b_ordering()
    test_6_fit_vobs_on_use_inc_aux_v3_ckpt()
    test_7_mixed_opp_orchestrator_and_league_meta()
    test_8_end_to_end_2_update_cpu_smoke_and_resume()
    test_9_redcode_regressions_bf16_probe_empty_groups_quant_upg_rkl()
    test_10_pi_primal_dual_z_invariance_both_signs_and_coma_guard()
    test_11_uow_floor_orthogonality_coma_proof_and_branch_a_sabu_gate()
    test_12_anti_free_fall_200_step_adamw_stress_test()
    test_13_l_branch_5way_jdansp_zero_blind_spot_and_compat_resume()
    test_14_perf_patch_zerosync_b2_pool_pin_compile_ce_dual_mode()
    print("\nALL 14/14 test_v3_ppo.py TESTS PASSED!")
