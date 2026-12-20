#!/usr/bin/env python3
"""Unit tests for Arkos 2.0 v4 M5-v4-20M preset, multi-teacher router, ragged KL, and anchor-KL PPO hook."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _TESTS_DIR.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

import arknova_rs  # noqa: E402
from python.ppo.distill_20m import (  # noqa: E402
    DEFAULT_MAP_TEACHER_PCT,
    MAP_NAME_TO_IDX,
    ORACLE_MAP_NAMES_25,
    SCALAR_UPG_AN_IDX,
    SCALAR_UPG_AS_IDX,
    SCALAR_UPG_BU_IDX,
    SCALAR_UPG_CA_IDX,
    SCALAR_UPG_SP_IDX,
    T_BU2,
    T_BUSP,
    T_SP2,
    MultiTeacherRouter,
    build_m5_v4_20m,
    build_routing_thresholds,
    compute_top1_agreement,
    route_teachers,
    slice_ragged_batch,
)
from python.ppo.model_ppo import FastArkNovaPPONet, ModelEMA, encode, load_ppo_checkpoint, save_ppo_checkpoint  # noqa: E402
from python.ppo.train_ppo import compute_ragged_kl_div  # noqa: E402


def _make_dummy_packed(b: int = 12, k_list: list[int] | None = None, device: str = "cpu") -> dict[str, torch.Tensor]:
    if k_list is None:
        k_list = [4, 7, 2, 9, 5, 3, 6, 8, 2, 10, 4, 5][:b]
    counts = torch.tensor(k_list, dtype=torch.long)
    m = int(counts.sum().item())
    owner = torch.repeat_interleave(torch.arange(b, dtype=torch.long), counts)
    sets = torch.zeros((b, 170), dtype=torch.long)
    set_extras = torch.zeros((b, 170, 9), dtype=torch.float32)
    sets[:, :16] = torch.randint(1, 299, (b, 16))
    set_extras[:, :16] = torch.randn(b, 16, 9)
    opt_slots = torch.zeros((m, 5), dtype=torch.long)
    opt_slots[:, 0] = torch.randint(0, 16, (m,))
    b_words = torch.tensor(encode.BUILD_KIND_WORD_IDS, dtype=torch.long)
    opt_w = torch.zeros((m, 3), dtype=torch.long)
    opt_w[:, 0] = torch.tensor([encode.ACT_WORD_ID, encode.BUILD_WORD_ID, encode.XTOKEN_WORD_ID])[
        torch.randint(0, 3, (m,))
    ]
    opt_w[:, 1] = b_words[torch.randint(0, len(b_words), (m,))]
    opt_num = torch.randn((m, 15))
    opt_num[:, 0] = (torch.randint(1, 6, (m,)).float() + 1.0) / 5.0
    ctx = torch.zeros((b, 2), dtype=torch.long)
    ctx[::3, 0] = encode.CTX_ACT_BUILD_ID
    opt_cells = torch.full((m, 5), encode.N_CELLS, dtype=torch.long)
    opt_cells[:, 0] = torch.randint(0, encode.N_CELLS, (m,))
    # Distinct map IDs across S, B, H, Dual maps
    bids = torch.tensor(
        [26 + MAP_NAME_TO_IDX[nm] for nm in ("plan12", "plan3a", "plan13", "plan1a", "plan8a", "map0",
                                              "plan5", "plan8", "plan11", "plant1", "plan7a", "plan4a")[:b]],
        dtype=torch.long,
    )
    unpacked = {
        "scalars": torch.zeros((b, 493), dtype=torch.float32),
        "context": ctx,
        "sets": sets,
        "set_extras": set_extras,
        "maps_dyn": torch.randint(0, 4, (b, 2, 58, 13), dtype=torch.uint8),
        "maps_bid": torch.stack([bids, bids], dim=1),
        "priv_sets": torch.randint(0, 299, (b, 38), dtype=torch.long),
        "priv_positions": torch.rand((b, 38, 1)),
        "priv_scalars": torch.randn((b, 21)),
        "option_words": opt_w,
        "option_cards": torch.randint(0, 299, (m, 5), dtype=torch.long),
        "option_numbers": opt_num,
        "option_cell_ids": opt_cells,
        "option_slots": opt_slots,
        "counts": counts,
        "owner": owner,
    }
    tmp = FastArkNovaPPONet(encoder_version=18, set_encoder="set_film", set_attention=1, set_queries=12)
    p_ids, p_ext, p_kind, p_opt_slots = tmp._unpack_to_packed(unpacked, pack_len=None)
    packed = dict(unpacked)
    packed.pop("sets")
    packed.pop("set_extras")
    packed["packed_card_ids"] = p_ids
    packed["packed_set_extras"] = p_ext
    packed["packed_slot_kind"] = p_kind
    packed["option_packed_slots"] = p_opt_slots
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in packed.items()}


def test_1_model_param_count() -> None:
    net = build_m5_v4_20m()
    n_p = sum(p.numel() for p in net.parameters())
    assert 20_000_000 <= n_p <= 20_100_000, f"Expected ~20.03M, got {n_p:,}"
    assert not net.cfg.get("use_cross_entity", False)
    assert not net.cfg.get("use_policy_moe", False)
    assert not net.cfg.get("use_obs_value", False)
    assert net.cfg["use_v19_map_features"] is True
    assert net.cfg["use_inc_aux"] is True
    assert net.cfg["hex_gnn_layers"] == 2
    assert net.cfg["trunk_hidden"] == 1024 and net.cfg["trunk_blocks"] == 4
    assert net.cfg["val_trunk_hidden"] == 640 and net.cfg["val_trunk_blocks"] == 3
    print(f"[PASS 1] M5-v4-20M exact param count = {n_p:,} ({n_p/1e6:.2f}M)")


def test_2_rust_v18_board_id_and_upgrade_offsets() -> None:
    # Verify ALL 25 maps encode exact `maps_bid = 26 + ORACLE_MAP_NAMES_25.index(m)` in real Rust PpoVecEnv!
    for idx, mname in enumerate(ORACLE_MAP_NAMES_25):
        env = arknova_rs.PpoVecEnv(
            n_envs=2, base_seed=100 + idx, num_threads=1, v18_housing=True,
            privileged=True, pool_fraction=0.0, max_decisions=2500, use_py_rng=False, map_pool=[mname],
        )
        # Check map_id via single initial encode
        from python.ppo.buffers import PinnedStagingBuffer
        buf = PinnedStagingBuffer(batch_cap=4, encoder_version=18, privileged=True, option_cap=256)
        n_l, _m_l, _pk, _no, _mo, _pko, _meta = env.encode_initial_into(buf.rust_dict, None)
        assert n_l == 2
        bid0 = int(buf.maps_bid[0, 0].item())
        assert bid0 == 26 + idx, f"Map {mname}: expected bid {26+idx}, got {bid0}"
        # At Turn 0 (opening draft), all 5 upgrade flags MUST be 0.0
        for off in (SCALAR_UPG_AN_IDX, SCALAR_UPG_BU_IDX, SCALAR_UPG_CA_IDX, SCALAR_UPG_AS_IDX, SCALAR_UPG_SP_IDX):
            assert float(buf.scalars[0, off].item()) == 0.0
    # Verify scalar upgrade bits turn 1.0 in real Rust games when upgrades occur
    env = arknova_rs.PpoVecEnv(
        n_envs=8, base_seed=777, num_threads=2, v18_housing=True,
        privileged=True, pool_fraction=0.0, max_decisions=2500, use_py_rng=False, map_pool=["map0"],
    )
    from python.ppo.buffers import PinnedStagingBuffer
    buf = PinnedStagingBuffer(batch_cap=16, encoder_version=18, privileged=True, option_cap=2048)
    n_l, _m_l, _pk, *_ = env.encode_initial_into(buf.rust_dict, None)
    seen_any_upg = [False] * 5
    rng = np.random.default_rng(123)
    for _ in range(180):
        cnts = buf.counts[:n_l].numpy()
        acts = np.array([int(rng.integers(0, max(1, int(c)))) for c in cnts], dtype=np.int32)
        n_l, _m_l, _pk, *_ = env.step_and_encode_into(acts, buf.rust_dict)
        for j, off in enumerate((SCALAR_UPG_AN_IDX, SCALAR_UPG_BU_IDX, SCALAR_UPG_CA_IDX, SCALAR_UPG_AS_IDX, SCALAR_UPG_SP_IDX)):
            vals = buf.scalars[:n_l, off]
            assert bool(((vals == 0.0) | (vals == 1.0)).all()), f"Scalar offset {off} not binary!"
            if bool((vals > 0.5).any()):
                seen_any_upg[j] = True
    assert any(seen_any_upg), "Expected at least one upgrade bit to activate during random rollout!"
    print(f"[PASS 2] Real Rust v18 25/25 board_ids exact & binary upgrade offsets verified (seen={seen_any_upg})")


def test_3_ragged_kl_and_top1_parity() -> None:
    torch.manual_seed(7)
    counts = torch.tensor([1, 5, 3, 12, 2, 8], dtype=torch.long)
    b = len(counts)
    owner = torch.repeat_interleave(torch.arange(b, dtype=torch.long), counts)
    m = int(counts.sum().item())

    def _ragged_log_softmax(raw: torch.Tensor) -> torch.Tensor:
        out = []
        off = 0
        for c in counts.tolist():
            out.append(torch.log_softmax(raw[off : off + c], dim=0))
            off += c
        return torch.cat(out, dim=0)

    raw_t = torch.randn(m)
    raw_s = torch.randn(m, requires_grad=True)
    lp_t = _ragged_log_softmax(raw_t)
    lp_s = _ragged_log_softmax(raw_s)

    kl_fast = compute_ragged_kl_div(lp_t, lp_s, owner, b)
    # Naive per-state reference
    raw_s_ref = raw_s.detach().clone().requires_grad_(True)
    lp_s_ref = _ragged_log_softmax(raw_s_ref)
    kls = []
    off = 0
    for c in counts.tolist():
        pt = lp_t[off : off + c].exp()
        kls.append((pt * (lp_t[off : off + c] - lp_s_ref[off : off + c])).sum())
        off += c
    kl_ref = torch.stack(kls).mean()
    assert abs(float(kl_fast.item() - kl_ref.item())) < 1e-6
    assert float(kl_fast.item()) >= 0.0

    kl_fast.backward()
    kl_ref.backward()
    grad_diff = float((raw_s.grad - raw_s_ref.grad).abs().max().item())
    assert grad_diff < 1e-6, f"KL backward mismatch: {grad_diff}"

    # Zero KL when identical
    kl_zero = compute_ragged_kl_div(lp_t, lp_t, owner, b)
    assert abs(float(kl_zero.item())) < 1e-6

    # Top-1 agreement exact check
    agree_self = float(compute_top1_agreement(lp_t, lp_t, owner, counts).item())
    assert abs(agree_self - 1.0) < 1e-6
    # Naive check against lp_s
    hits = 0
    off = 0
    for c in counts.tolist():
        if int(lp_t[off : off + c].argmax()) == int(lp_s.detach()[off : off + c].argmax()):
            hits += 1
        off += c
    agree_vec = float(compute_top1_agreement(lp_t, lp_s.detach(), owner, counts).item())
    assert abs(agree_vec - hits / b) < 1e-6
    print(f"[PASS 3] Ragged forward KL & Top-1 agreement exact parity (grad_diff={grad_diff:.1e})")


def test_4_dynamic_branch_routing_and_zero_ood() -> None:
    dev = torch.device("cpu")
    t0_cut, t01_cut = build_routing_thresholds(dev)
    assert len(DEFAULT_MAP_TEACHER_PCT) == 25

    # Build 7 canonical test rows
    # Row 0: plan12 pre-commit -> T1 (Sp2)
    # Row 1: plan12 Student accidentally upgraded Bu2 only -> MUST route to T0 (Bu2), NOT OOD T1!
    # Row 2: plan3a pre-commit -> T0 (Bu2)
    # Row 3: plan3a Student upgraded Sp2 only -> MUST route to T1 (Sp2), NOT OOD T0!
    # Row 4: plan13 Student upgraded Bu2 only -> MUST stay T2 (Bu+Sp Build-first)!
    # Row 5: plan1a Student upgraded Bu2 + Sp2 (no Assoc) -> MUST route to T2 (Bu+Sp)!
    # Row 6: plan11 5-upg (Bu+Sp+As all true) -> stays base_tid = T1!
    # Row 7: plan13 Student upgraded Bu2 + As2 (no Sp2) -> MUST route to T0 (Bu2), NOT OOD T2!
    maps = ["plan12", "plan12", "plan3a", "plan3a", "plan13", "plan1a", "plan11", "plan13"]
    bids = torch.tensor([26 + MAP_NAME_TO_IDX[m] for m in maps], dtype=torch.long)
    sc = torch.zeros((8, 493), dtype=torch.float32)
    sc[1, SCALAR_UPG_BU_IDX] = 1.0
    sc[3, SCALAR_UPG_SP_IDX] = 1.0
    sc[4, SCALAR_UPG_BU_IDX] = 1.0
    sc[5, SCALAR_UPG_BU_IDX] = 1.0
    sc[5, SCALAR_UPG_SP_IDX] = 1.0
    sc[6, SCALAR_UPG_BU_IDX] = 1.0
    sc[6, SCALAR_UPG_SP_IDX] = 1.0
    sc[6, SCALAR_UPG_AS_IDX] = 1.0
    sc[7, SCALAR_UPG_BU_IDX] = 1.0
    sc[7, SCALAR_UPG_AS_IDX] = 1.0
    batch = {"maps_bid": torch.stack([bids, bids], dim=1), "scalars": sc}
    ep = torch.arange(100, 108, dtype=torch.int64)

    tid_1a = route_teachers(batch, ep, t0_cut, t01_cut, dynamic_branch=False)
    assert tid_1a[0] == T_SP2 and tid_1a[1] == T_SP2 and tid_1a[2] == T_BU2 and tid_1a[4] == T_BUSP and tid_1a[6] == T_SP2

    tid_1b = route_teachers(batch, ep, t0_cut, t01_cut, dynamic_branch=True)
    expected = [T_SP2, T_BU2, T_BU2, T_SP2, T_BUSP, T_BUSP, T_SP2, T_BU2]
    assert tid_1b.tolist() == expected, f"Dynamic branch routing mismatch: got {tid_1b.tolist()}, expected {expected}"
    print(f"[PASS 4] Dynamic branch routing zero-OOD verified across all 8 edge cases: {tid_1b.tolist()}")


def test_5_router_slicing_equivalence() -> None:
    torch.manual_seed(99)
    dev = torch.device("cpu")
    # 3 distinct lightweight M4-like teachers
    teachers = [
        FastArkNovaPPONet(encoder_version=18, set_encoder="set_film", set_attention=1, set_queries=4,
                          trunk_hidden=64, trunk_blocks=1, state_dim=32, option_dim=32, pol_hidden=32,
                          map_cell_dim=16, hex_gnn_layers=1, value_head="mse", privileged_value=True,
                          use_obs_value=False).eval()
        for _ in range(3)
    ]
    router = MultiTeacherRouter(teachers, dev, dynamic_branch=False)
    batch = _make_dummy_packed(b=12, device="cpu")
    ep = torch.arange(1000, 1012, dtype=torch.int64)

    with torch.no_grad():
        lp_r, vw_r, vm_r, tid = router.forward_act(batch, need_value=True, ep_ids=ep)
        # Reference: run every teacher on the FULL unsplit batch and gather!
        full_out = [t.forward_act(batch, need_value=True) for t in teachers]
        owner = batch["owner"].long()
        lp_ref = torch.empty_like(lp_r)
        vw_ref = torch.empty_like(vw_r)
        vm_ref = torch.empty_like(vm_r)
        for k in range(3):
            rm = tid == k
            om = rm.index_select(0, owner)
            lp_ref[om] = full_out[k][0][om]
            vw_ref[rm] = full_out[k][1][rm]
            vm_ref[rm] = full_out[k][2][rm]

    lp_diff = float((lp_r - lp_ref).abs().max().item())
    vw_diff = float((vw_r - vw_ref).abs().max().item())
    vm_diff = float((vm_r - vm_ref).abs().max().item())
    assert lp_diff < 1e-5 and vw_diff < 1e-5 and vm_diff < 1e-5, f"Router slicing diff: {lp_diff}, {vw_diff}, {vm_diff}"
    print(f"[PASS 5] MultiTeacherRouter ragged slicing bit-exact (lp={lp_diff:.1e}, vw={vw_diff:.1e}, vm={vm_diff:.1e})")


def test_6_ckpt_roundtrip_and_anchor_kl(tmp_path: Path) -> None:
    torch.manual_seed(11)
    student = build_m5_v4_20m()
    ema = ModelEMA(student, decay=0.99)
    ckpt_p = tmp_path / "distill_test_ema.pt"
    save_ppo_checkpoint(ckpt_p, student, ema, optimizer=None, meta={"total_decisions": 65_000_000, "update": 500})
    loaded, meta = load_ppo_checkpoint(ckpt_p, torch.device("cpu"), use_ema=True)
    assert meta["total_decisions"] == 65_000_000
    assert sum(p.numel() for p in loaded.parameters()) == sum(p.numel() for p in student.parameters())

    batch = _make_dummy_packed(b=4, k_list=[3, 5, 2, 4], device="cpu")
    loaded.eval()
    with torch.no_grad():
        anc_lp, _, _ = loaded.forward_act(batch, need_value=False)
    student.train()
    out = student.forward_train(batch, compute_obs_value=False, compute_value=False)
    anc_kl = compute_ragged_kl_div(out["logp"], anc_lp.detach(), out["owner"], 4)
    assert abs(float(anc_kl.item())) < 1e-5
    anc_kl.backward()
    print(f"[PASS 6] Checkpoint round-trip + Stage 2 reverse-KL anchor zero-diff verified (anc_kl={anc_kl.item():.2e})")


def test_7_ban_mask_and_nan_proof_kl() -> None:
    # 7a. NaN-proof KL under exact `-1e30` and `-inf` masked teacher entries
    counts = torch.tensor([3, 4], dtype=torch.long)
    owner = torch.repeat_interleave(torch.arange(2, dtype=torch.long), counts)
    raw_t = torch.tensor([0.5, -1e30, 1.2, -float("inf"), 0.3, 0.8, -0.2])
    lp_t = torch.cat([torch.log_softmax(raw_t[:3], dim=0), torch.log_softmax(raw_t[3:], dim=0)])
    raw_s = torch.randn(7, requires_grad=True)
    lp_s = torch.cat([torch.log_softmax(raw_s[:3], dim=0), torch.log_softmax(raw_s[3:], dim=0)])
    kl = compute_ragged_kl_div(lp_t, lp_s, owner, 2)
    assert torch.isfinite(kl), f"KL produced non-finite under masked teacher: {kl}"
    kl.backward()
    assert torch.isfinite(raw_s.grad).all(), f"KL grad non-finite under masked teacher: {raw_s.grad}"

    # 7b. Verify REAL archetype teacher checkpoints auto-activate ban_upgrade_card AND play true archetype!
    p1_p = Path("/root/arknova-rs-archetype/runs/P1_no_sp/ema_150M.pt")
    p2_p = Path("/root/arknova-rs-archetype/runs/P2_no_bu/ema_250M.pt")
    p3_p = Path("/root/arknova-rs-archetype/runs/P3_no_as/ema_250M.pt")
    if p1_p.exists() and p2_p.exists() and p3_p.exists():
        dev = torch.device("cpu")
        t0, _ = load_ppo_checkpoint(p1_p, dev, use_ema=True)
        t1, _ = load_ppo_checkpoint(p2_p, dev, use_ema=True)
        t2, _ = load_ppo_checkpoint(p3_p, dev, use_ema=True)
        assert t0.ban_upgrade_card == "sponsors" and t0.ban_upgrade_word_id >= 0
        assert t1.ban_upgrade_card == "build" and t1.ban_upgrade_word_id >= 0
        assert t2.ban_upgrade_card == "association" and t2.ban_upgrade_word_id >= 0
        # Live 4-game CPU check of P2_no_bu on plan12 via eval_ladder's Rust evaluator!
        from python.ppo.eval_ladder import eval_rust_h2h
        res = eval_rust_h2h(
            t1, "ppo", t1, "ppo", dev, n_deals=2, seed_base=20261300,
            use_bf16=False, num_threads=2, map_pool=["plan12"],
        )
        aud = res["audit"]
        upg = aud["upgrade_rates"]
        assert upg[1] == 0.0, f"P2_no_bu MUST have Bu2=0.0 on plan12, got {upg}"
        assert upg[4] >= 0.5, f"P2_no_bu MUST upgrade Sponsors II on plan12, got {upg}"
        assert aud["ef"] >= 3.60, f"P2_no_bu EF too low (ban mask broken?): {aud['ef']}"
        print(f"[PASS 7] Real P2_no_bu plan12 verified (Bu2={upg[1]*100:.0f}%, Sp2={upg[4]*100:.0f}%, EF={aud['ef']:.3f}, T={aud['avg_turns']:.1f}) + NaN-proof KL OK!")
    else:
        print("[PASS 7] NaN-proof KL verified (teacher ckpts absent on this machine)")


def test_8_anchor_kl_row_mask_and_upg_rkl_dead_branch():
    from python.ppo.train_ppo import compute_ragged_kl_div, compute_upg_rkl_loss, WORD_UPGRADE_ID, WORD_WORKER_ID
    # Row 0 (normal play): student differs from anchor -> included in KL
    # Row 1 (upgrade row): excluded via row_mask=False -> ZERO gradient on row 1!
    logits_p = torch.tensor([1.0, 0.0, 0.0, -6.7, 0.0], dtype=torch.float32, requires_grad=True)
    logits_q = torch.tensor([0.0, 0.0, 0.0, -6.7, 0.0], dtype=torch.float32)
    owner = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    lp_p = torch.cat([torch.log_softmax(logits_p[:2], dim=0), torch.log_softmax(logits_p[2:], dim=0)])
    lp_q = torch.cat([torch.log_softmax(logits_q[:2], dim=0), torch.log_softmax(logits_q[2:], dim=0)])
    row_mask = torch.tensor([True, False], dtype=torch.bool)
    kl = compute_ragged_kl_div(lp_p, lp_q, owner, 2, row_mask=row_mask)
    kl.backward()
    assert torch.isfinite(kl) and float(kl) > 0.0
    assert torch.allclose(logits_p.grad[2:], torch.zeros(3), atol=1e-7), f"Excluded row got grad: {logits_p.grad[2:]}"
    assert logits_p.grad[:2].abs().max() > 1e-3

    # Verify compute_upg_rkl_loss(q_weighted=True): strong positive lift on 0.12% dead branch & EXACT 0 grad on worker!
    z = torch.tensor([0.0, 0.0, -6.7, 0.0, 0.0], dtype=torch.float32, requires_grad=True)  # opt0=worker, opt1..4=upgrades (opt2 ~0.12%)
    lp = torch.log_softmax(z, dim=0)
    w0 = torch.tensor([WORD_WORKER_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID, WORD_UPGRADE_ID], dtype=torch.long)
    own = torch.zeros(5, dtype=torch.long)
    loss = compute_upg_rkl_loss(lp, w0, own, 1, q_weighted=True)
    loss.backward()
    assert abs(float(z.grad[0])) < 1e-7, f"Worker grad MUST be exact 0.0, got {float(z.grad[0])}"
    assert float(z.grad[2]) < -0.15, f"Dead 0.12% upgrade branch should get strong negative loss grad (positive lift), got {float(z.grad[2])}"
    print(f"[PASS 8] anchor_kl row_mask zero-grad + upg_rkl(q_weighted) dead-branch lift ({-float(z.grad[2]):+.4f}, worker_grad={float(z.grad[0]):.1e}) verified!")


if __name__ == "__main__":
    import tempfile
    test_1_model_param_count()
    test_2_rust_v18_board_id_and_upgrade_offsets()
    test_3_ragged_kl_and_top1_parity()
    test_4_dynamic_branch_routing_and_zero_ood()
    test_5_router_slicing_equivalence()
    with tempfile.TemporaryDirectory() as td:
        test_6_ckpt_roundtrip_and_anchor_kl(Path(td))
    test_7_ban_mask_and_nan_proof_kl()
    test_8_anchor_kl_row_mask_and_upg_rkl_dead_branch()
    print("\n=== ALL 8 DISTILL_20M TESTS PASSED! ===")
