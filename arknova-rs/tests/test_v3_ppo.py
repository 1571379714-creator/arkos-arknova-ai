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
from python.ppo.cuda_graph_rollout import CudaGraphRolloutRunner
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

    # 2. Active delta_sp=0.15, delta_bu=0.0 -> check exact gradient isolation!
    l_sp = compute_branch_floor_loss(lp, opt_words, owner, maps_bid, 4, delta_bu=0.0, delta_sp=0.15, coef=0.60)
    l_sp.backward()
    g = logits.grad.detach()
    assert abs(float(g[0])) < 1e-7, f"Branch A d/dz_worker != 0: {g[0]}"
    assert abs(float(g[2])) < 1e-7, f"Branch A d/dz_sponsors != 0: {g[2]}"
    assert float(g[1]) > 0.0 and float(g[3]) < 0.0 and float(g[4]) < 0.0, f"Branch A sign wrong: {g[1:5]}"
    assert abs(float(g[5])) < 1e-7, f"Branch B d/dz_worker != 0: {g[5]}"
    assert float(g[6]) > 0.0 and float(g[7]) < 0.0, f"Branch B sign wrong: {g[6:8]}"
    assert float(g[8:11].abs().max()) == 0.0, f"plan11 row leaked grad: {g[8:11]}"
    assert float(g[11:14].abs().max()) == 0.0, f"w2_1w-masked row leaked grad: {g[11:14]}"
    print("[PASS] TEST 3: L_branch exact zero-loss + exact d/dz_sp===0 (A), d/dz_worker===0 (A&B), plan11 & w2_1w masked")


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
            "branch_ema_bu", "uow_wrk_pct", "opp_cg_hits", "state_rms", "trunk_res_rms", "map_norm_rms",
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
    # Also quick piecewise entropy schedule sanity check
    assert abs(piecewise_ent_schedule(0, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.016) < 1e-9
    assert abs(piecewise_ent_schedule(1200_000_000, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.0085) < 1e-9
    assert abs(piecewise_ent_schedule(3500_000_000, 0.016, 0.0085, 0.005, 1200_000_000, 3500_000_000) - 0.005) < 1e-9
    print("[PASS] TEST 8: End-to-end 2-update CPU smoke + --m5-v3-wide preset + stagger_envs + metrics + --resume")


def test_9_redcode_regressions_bf16_probe_empty_groups_quant_upg_rkl() -> None:
    """Regressions for all #34 red-code findings (P0 BF16 state_rms probe, P1 empty-groups drain, P2 quant & upg_rkl)."""
    from python.ppo.train_ppo import compute_upg_rkl_loss

    dev = torch.device("cpu")
    net = _make_tiny_v3_net(use_obs_value=False).to(dev)
    opp_net = _make_tiny_v3_net(use_obs_value=False).to(dev).eval()
    opt, _ = build_ppo_optimizer(
        net, lr=3e-4, val_lr_mult=1.0, weight_decay=1e-4, fused_adam=False, device=dev, train_obs_value=False
    )

    # 1. P0 Regression: `inputs_detached` in torch.bfloat16 vs FP32 `policy_trunk` (CUDA+BF16 Update-1 crash)
    col = PipelinedPpoCollector(
        envs_per_pool=12, seed=20261501, threads=2, device=dev, encoder_version=18,
        privileged=True, num_pools=1, map_pool="25maps", map_weights=arknova_rs.family_balanced_weights(),
        collect_inc_aux=True,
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
    orig_sgf = col.pools[0].set_group_fractions
    def _spy_sgf(*a, **kw):
        called_rust["n"] += 1
        return orig_sgf(*a, **kw)
    col.pools[0].set_group_fractions = _spy_sgf  # type: ignore[method-assign]
    try:
        col.set_group_fractions([(2, 0.249)], immediate=False)  # still rounds to 3
        col.set_group_fractions([(2, 0.251)], immediate=False)  # still rounds to 3
        assert called_rust["n"] == 0, f"Sub-slot jitter must not call Rust set_group_fractions, got {called_rust['n']}"
        col.set_group_fractions([(2, 0.17)], immediate=False)   # rounds to 2 -> must update!
        assert called_rust["n"] == 1, f"Slot-count change (3->2) must call Rust set_group_fractions, got {called_rust['n']}"
    finally:
        col.pools[0].set_group_fractions = orig_sgf  # type: ignore[method-assign]

    # 4. P2 Regression: compute_upg_rkl_loss strictly ignores w2_1w-masked (-1e30) upgrade options
    lp_masked = torch.tensor([0.0, -1e30, -1e30, -1e30], dtype=torch.float32, requires_grad=True)
    w0 = torch.tensor([WORD_WORKER_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID], dtype=torch.long)
    own = torch.zeros(4, dtype=torch.long)
    rkl = compute_upg_rkl_loss(lp_masked, w0, own, b=1, q_weighted=False)
    assert float(rkl.item()) == 0.0, f"Expected exact 0.0 upg_rkl on w2_1w-masked row, got {float(rkl.item())}"
    print("[PASS] TEST 9: Red-code regressions (BF16 state_rms probe, empty-groups drain, quantized anneal, upg_rkl mask)")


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
    print("\nALL 9/9 test_v3_ppo.py TESTS PASSED!")
