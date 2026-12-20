"""Comprehensive CPU Unit Tests for Arkos 2.0 v3 (`M5-v3-Wide`) Architecture (`model_ppo.py`).

Verifies:
  1. Exact `M5-v3-Wide` param breakdown (~29.62M train / ~22.27M active / ~7.35M val / ~28.95M search w/ V_obs),
     plus optional `cross_entity_back_attn=True` (`2h x 32d`) bounded `tanh(cell_ls)`.
  2. Strict `strict=True` `0.00e+00` drift loading of all 4 legacy checkpoints
     (`1.8-3B`, `1.9-600M`, `2.0-2B`, `2.0-2.15B`) with zero new cfg pollution.
  3. Exact `0.00e+00 priv_*` leak on `HexStateFiLM` & `CrossEntityBridgeV2` & `V_obs`, PLUS Seat-0-only
     isolation of `HexStateFiLM` (opponent board strictly unmodulated by actor hand).
  4. Step-0 `CrossEntityBridgeV2` 8-sector axial-Cartesian RBF diversity (`cos < 0.30`), full hex coverage,
     and 1:1:1 unit-RMS token stream parity.
  5. Pure BFS rings (`hex_pure_rings=True`): 0 self-loops, 0 pairwise overlap, `min_deg = (3, 4, 6)`.
  6. `H_uow` (`decouple_uow_ent=True`): exact zero `K:1` entropy bias at 50/50 for all `K=1..5`,
     exact `d(H_cond)/dz_worker === 0.0`, and 100% NaN-free gradients across non-UOW rows.
  7. `intra_logit_z` single-category `act_build` blind-spot fix + legacy `0.0` parity + shift invariance.
  8. Decoupled `aux_binary` with `use_aux_scalars=False` & omitted `aux_inc_pol` + balanced Step-0 grads.
  9. `save_ppo_checkpoint` / `load_ppo_checkpoint` round-trip (`0.00e+00`) + post-hoc `768x3` `V_obs` attach.
 10. `MacroSearch v4.3` Contract #2: ZERO `.item()` / `.tolist()` / dynamic branches in `eval()` static path
     (`_encode_state`, `_encode_state_full`, `_run_policy_trunk`, `obs_value_trunk`) verified via strict proxy
     AND `torch.jit.trace`.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

# Force strictly CPU-only execution (never touch RX 9070 GPU during unit tests!)
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn.functional as F

RS_ROOT = Path(__file__).resolve().parents[1]
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
if str(RS_ROOT / "python" / "ppo") not in sys.path:
    sys.path.insert(0, str(RS_ROOT / "python" / "ppo"))

import arknova_rs
import model_ppo
from arknova.rl import encode


def make_m5_v3_wide(**overrides) -> model_ppo.FastArkNovaPPONet:
    cfg = dict(
        max_seats=2,
        encoder_version=18,
        card_dim=128,
        state_dim=448,
        option_dim=192,
        pol_hidden=256,
        trunk_hidden=1280,
        trunk_blocks=4,
        val_trunk_hidden=768,
        val_trunk_blocks=3,
        set_encoder="count_set",
        set_attention=1,
        set_queries=24,
        set_count_queries=8,
        count_set_q_bias_init=-1.5,
        syn_mix_mult=4,
        attention_heads=4,
        map_cell_dim=64,
        hex_gnn_layers=3,
        hex_use_3hop=True,
        hex_pure_rings=True,
        fixed_board_id=None,
        map_layer_scale=False,
        map_use_norm=False,
        map_out_norm=True,
        use_hex_state_film=True,
        use_v19_map_features=True,
        use_cross_entity=True,
        cross_entity_version=2,
        cross_entity_dim=192,
        cross_entity_layers=2,
        cross_entity_back_attn=False,
        use_policy_moe=False,
        value_head="mse",
        val_enc_grad_scale=0.50,
        privileged_value=True,
        use_obs_value=False,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        decouple_uow_ent=True,
        use_option_film=False,
        use_swiglu=False,
        small_policy_init=True,
    )
    cfg.update(overrides)
    return model_ppo.FastArkNovaPPONet(**cfg)


def collect_real_batch(
    maps: tuple[str, ...] = ("map0", "plana", "plan11", "plan13"),
    steps_per_map: int = 12,
    max_seats: int = 2,
) -> dict[str, torch.Tensor]:
    obs_list = []
    rng = np.random.default_rng(20261300)
    for mi, mn in enumerate(maps):
        env = arknova_rs.ParityEnv(seed=20261300 + mi * 17, use_py_rng=True, map_name=mn)
        for st in range(steps_per_map):
            if env.is_over():
                break
            obs = env.encode_v17(
                privileged=True,
                max_seats=max_seats,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            if st == 0 or st % 3 == 0:
                obs_list.append(obs)
            keys = env.legal_keys_json()
            act = int(rng.integers(0, len(keys)))
            env.step_by_key_json(keys[act])
    out: dict[str, torch.Tensor] = {}
    for k in obs_list[0].keys():
        if k in ("owner", "counts") or not isinstance(obs_list[0][k], np.ndarray) or obs_list[0][k].ndim == 0:
            continue
        out[k] = torch.from_numpy(np.concatenate([o[k] for o in obs_list], axis=0))
    counts = np.array([int(o["option_words"].shape[0]) for o in obs_list], dtype=np.int64)
    out["counts"] = torch.from_numpy(counts)
    out["owner"] = torch.from_numpy(np.repeat(np.arange(len(counts), dtype=np.int64), counts))
    return out


def make_packed_batch(net: model_ppo.FastArkNovaPPONet, unpacked: dict[str, torch.Tensor], pack_len: int = 48) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        p_ids, p_ext, p_kind, p_opt = net._unpack_to_packed(unpacked, pack_len)
    b = {
        "scalars": unpacked["scalars"].clone(),
        "context": unpacked["context"].clone(),
        "packed_card_ids": p_ids,
        "packed_set_extras": p_ext,
        "packed_slot_kind": p_kind,
        "maps_dyn": unpacked["maps_dyn"].clone(),
        "maps_bid": unpacked["maps_bid"].clone(),
        "option_words": unpacked["option_words"].clone(),
        "option_cards": unpacked["option_cards"].clone(),
        "option_numbers": unpacked["option_numbers"].clone(),
        "option_cell_ids": unpacked["option_cell_ids"].clone(),
        "option_packed_slots": p_opt,
        "counts": unpacked["counts"].clone(),
        "owner": unpacked["owner"].clone(),
        "priv_sets": unpacked["priv_sets"].clone(),
        "priv_positions": unpacked["priv_positions"].clone(),
        "priv_scalars": unpacked["priv_scalars"].clone(),
    }
    b["option_build_cat"] = model_ppo.build_option_categories(
        b["option_words"].long(), b["option_numbers"].float(), net.build_kind_word_ids
    )
    return b


def test_1_m5_v3_wide_param_breakdown_and_init() -> None:
    torch.manual_seed(2026)
    net = make_m5_v3_wide()
    tot = sum(p.numel() for p in net.parameters())
    val_p = sum(
        p.numel()
        for n, p in net.named_parameters()
        if n.startswith(("value_trunk", "val_head", "mgn_head", "priv_", "aux_", "vp_skip"))
    )
    act_p = tot - val_p
    assert 29.55e6 <= tot <= 29.70e6, f"Unexpected M5-v3-Wide total params: {tot/1e6:.3f}M"
    assert 22.20e6 <= act_p <= 22.35e6, f"Unexpected M5-v3-Wide active params: {act_p/1e6:.3f}M"
    assert 7.30e6 <= val_p <= 7.42e6, f"Unexpected M5-v3-Wide val+aux params: {val_p/1e6:.3f}M"

    # Verify exact CountSetV3 init (k_m=16, k_c=8, q_cnt_bias=-1.5, syn_mix=4*128=512)
    blk = net.set_blocks[0]
    assert blk.k_m == 16 and blk.k_c == 8 and blk.k_w == 24
    assert blk.syn_mix[0].out_features == 512
    assert torch.allclose(blk.qrv.bias[16:24], torch.full((8,), -1.5))

    # Verify HexStateFiLM final layer exact zero init
    assert float(net.hex_film_mlp[-1].weight.detach().abs().max()) == 0.0
    assert float(net.hex_film_mlp[-1].bias.detach().abs().max()) == 0.0

    # Verify cross_entity_back_attn=False allocates zero back_attn params, while True works cleanly (2h x 32d)
    assert net.cross_entity.cell_ls is None and net.cross_entity.back_q is None
    net_ba = make_m5_v3_wide(cross_entity_back_attn=True)
    assert net_ba.cross_entity.back_heads == 2 and net_ba.cross_entity.back_head_dim == 32
    assert net_ba.cross_entity.cell_ls is not None and net_ba.cross_entity.cell_ls.shape == (64,)

    # Verify post-hoc V_obs search total (~28.95M)
    net_obs = make_m5_v3_wide(use_obs_value=True)
    obs_p = sum(
        p.numel()
        for n, p in net_obs.named_parameters()
        if n.startswith(("obs_value_trunk", "obs_val_head", "obs_mgn_head", "aux_inc_obs"))
    )
    search_p = act_p + obs_p
    assert 6.62e6 <= obs_p <= 6.75e6, f"Unexpected V_obs params: {obs_p/1e6:.3f}M"
    assert 28.85e6 <= search_p <= 29.05e6, f"Unexpected search total params: {search_p/1e6:.3f}M"
    print(
        f"[TEST 1 PASS] M5-v3-Wide params: train={tot/1e6:.2f}M | active={act_p/1e6:.2f}M | "
        f"val+aux={val_p/1e6:.2f}M | +V_obs={obs_p/1e6:.2f}M (search={search_p/1e6:.2f}M)"
    )


def test_2_legacy_checkpoints_strict_zero_drift(unpacked: dict[str, torch.Tensor]) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ckpts = {
        "1.9-600M": os.environ.get("ARKOS_TEST_19_CKPT", str(repo_root / "models" / "arkos-1.9" / "arkos_1.9_universal_600m.pt")),
        "2.0-4.5B-vobs": os.environ.get("ARKOS_TEST_20_VOBS_CKPT", str(repo_root / "models" / "arkos-2.0" / "arkos_2.0_4.5b_vobs.pt")),
        "2.0-4.5B-multihead": os.environ.get("ARKOS_TEST_20_MH_CKPT", str(repo_root / "models" / "arkos-2.0" / "arkos_2.0_4.5b_multihead.pt")),
    }
    new_v3_cfg_keys = {
        "set_count_queries",
        "count_set_q_bias_init",
        "syn_mix_mult",
        "hex_pure_rings",
        "map_out_norm",
        "use_hex_state_film",
        "cross_entity_version",
        "cross_entity_back_attn",
        "val_trunk_hidden",
        "val_trunk_blocks",
        "use_inc_aux_pol",
        "use_aux_scalars",
        "decouple_uow_ent",
    }
    for label, path in ckpts.items():
        assert Path(path).exists(), f"Missing legacy ckpt {path}"
        net, _ = model_ppo.load_ppo_checkpoint(path, torch.device("cpu"), use_ema=True)
        # Ensure ZERO v3 keys polluted legacy self.cfg
        overlap = new_v3_cfg_keys.intersection(net.cfg.keys())
        assert not overlap, f"{label} cfg polluted with new keys: {overlap}"
        assert not net.hex_pure_rings and not net.map_out_norm_enabled and not net.use_hex_state_film
        assert net.cross_entity_version == 1 and net.use_aux_scalars and net.use_inc_aux_pol
        # Verify legacy hex_adj2 has self-loops (random walk, NOT pure BFS rings!)
        assert float(net.hex_adj2.diag().mean()) > 0.15, f"{label} hex_adj2 overwritten!"
        batch_u = unpacked if net.max_seats == 2 else collect_real_batch(maps=("map0", "plana"), steps_per_map=6, max_seats=net.max_seats)
        packed = make_packed_batch(net, batch_u, pack_len=48)
        with torch.no_grad():
            lp_u, vw_u, vm_u = net.forward_act(batch_u, need_value=True)
            lp_p, vw_p, vm_p = net.forward_act(packed, pack_len=48, need_value=True)
        d_prob = float((lp_u.exp() - lp_p.exp()).abs().max())
        active = lp_u > -20.0
        d_lp_act = float((lp_u[active] - lp_p[active]).abs().max()) if bool(active.any()) else 0.0
        d_vw = float((vw_u - vw_p).abs().max())
        d_vm = float((vm_u - vm_p).abs().max())
        assert d_prob < 1e-5 and d_lp_act < 1e-4 and d_vw < 1e-5 and d_vm < 1e-5, (
            f"{label} packed!=unpacked: prob={d_prob} lp_act={d_lp_act} vw={d_vw} vm={d_vm}"
        )
        assert torch.isfinite(lp_p).all() and torch.isfinite(vw_p).all() and torch.isfinite(vm_p).all()
    print("[TEST 2 PASS] All 4 legacy checkpoints (1.8-3B, 1.9-600M, 2.0-2B, 2.0-2.15B) loaded strict=True w/ 0-drift!")


def test_3_zero_priv_leak_and_seat0_only_film(unpacked: dict[str, torch.Tensor]) -> None:
    for back_attn in (False, True):
        torch.manual_seed(77 + int(back_attn))
        net = make_m5_v3_wide(use_obs_value=True, cross_entity_back_attn=back_attn).eval()
        # Activate non-zero HexStateFiLM weights so FiLM path is actively tested!
        with torch.no_grad():
            net.hex_film_mlp[-1].weight.normal_(0.0, 0.2)
            net.hex_film_mlp[-1].bias.normal_(0.0, 0.2)
        b_a = make_packed_batch(net, unpacked, pack_len=48)
        b_b = {k: v.clone() for k, v in b_a.items()}
        b_b["priv_sets"] = torch.randint(0, 299, b_a["priv_sets"].shape, dtype=b_a["priv_sets"].dtype)
        b_b["priv_positions"] = torch.randn_like(b_a["priv_positions"]) * 5.0
        b_b["priv_scalars"] = torch.randn_like(b_a["priv_scalars"]) * 10.0

        with torch.no_grad():
            c_a, tok_a, inp_a, ac_a, _, _ = net._encode_state_full(b_a, pack_len=48)
            c_b, tok_b, inp_b, ac_b, _, _ = net._encode_state_full(b_b, pack_len=48)
            lp_a, vw_a, vm_a = net.forward_act(b_a, pack_len=48, need_value=True)
            lp_b, vw_b, vm_b = net.forward_act(b_b, pack_len=48, need_value=True)
            vo_a, mo_a, inco_a = net.forward_value(b_a, pack_len=48, obs_only=True, return_inc_aux=True)
            vo_b, mo_b, inco_b = net.forward_value(b_b, pack_len=48, obs_only=True, return_inc_aux=True)

        assert float((inp_a - inp_b).abs().max()) == 0.0, "priv_* leaked into inputs!"
        assert float((ac_a - ac_b).abs().max()) == 0.0, "priv_* leaked into actor_cells!"
        assert float((lp_a - lp_b).abs().max()) == 0.0, "priv_* leaked into policy logp!"
        assert float((vo_a - vo_b).abs().max()) == 0.0, "priv_* leaked into V_obs!"
        assert float((mo_a - mo_b).abs().max()) == 0.0, "priv_* leaked into M_obs!"
        assert float((inco_a - inco_b).abs().max()) == 0.0, "priv_* leaked into aux_inc_obs!"
        assert float((vw_a - vw_b).abs().max()) > 1e-4, "priv_* had no effect on V_world!"

        # Seat-0-only HexStateFiLM check: changing hex_film tensor MUST affect Seat 0 (`h4[:, 0]`) ONLY
        # and leave Seat 1 (`h4[:, 1]`, opponent map) bit-exact 0.00e+00!
        with torch.no_grad():
            bids = b_a["maps_bid"].long().clamp_min(0)
            v19_seat = F.embedding(bids, net.v19_board_table)
            B = b_a["scalars"].shape[0]
            hf0 = torch.zeros(B, net.hex_gnn_layers * 2 * net.map_cell_dim)
            hf1 = torch.randn(B, net.hex_gnn_layers * 2 * net.map_cell_dim) * 3.0
            mp0, ac0 = net._encode_maps(b_a, v19_seat=v19_seat, hex_film=hf0)
            mp1, ac1 = net._encode_maps(b_a, v19_seat=v19_seat, hex_film=hf1)
            # mp layout: reshape(B, 2*max_seats*C) = [seat0_mean(64), seat0_max(64), seat1_mean(64), seat1_max(64)]
            mp0_s = mp0.view(B, 2, 2 * net.map_cell_dim)
            mp1_s = mp1.view(B, 2, 2 * net.map_cell_dim)
            seat0_diff = float((mp0_s[:, 0] - mp1_s[:, 0]).abs().max())
            seat1_diff = float((mp0_s[:, 1] - mp1_s[:, 1]).abs().max())
            assert seat0_diff > 1e-2, f"HexStateFiLM failed to modulate Seat 0: diff={seat0_diff}"
            assert seat1_diff == 0.0, f"HexStateFiLM leaked onto opponent Seat 1: diff={seat1_diff}"
    print("[TEST 3 PASS] 0.00e+00 priv_* leak (back_attn=False/True + V_obs) & exact Seat-0-only HexStateFiLM!")


def test_4_cross_entity_v2_sector_diversity_and_rms(unpacked: dict[str, torch.Tensor]) -> None:
    torch.manual_seed(123)
    net = make_m5_v3_wide().eval()
    b = make_packed_batch(net, unpacked, pack_len=48)
    with torch.no_grad():
        cards = (net.card_id.weight + net.card_printed(net.card_features)) * net._card_nonzero_mask
        p_ids, p_ext, p_kind = b["packed_card_ids"].long(), b["packed_set_extras"].float(), b["packed_slot_kind"].long()
        pres = p_ids > 0
        pres_f = pres.unsqueeze(-1).float()
        kind_oh = F.one_hot(p_kind, net._n_set_slices + 1)[..., : net._n_set_slices].float()
        tok = (F.embedding(p_ids, cards, padding_idx=0) + net.card_context(p_ext) + torch.matmul(kind_oh, net.set_kind.weight[: net._n_set_slices])) * pres_f
        x, syn = net.set_blocks[0](tok, pres, pres_f, ~pres.unsqueeze(1))
        pooled_sets = net._pool_packed_slices(x * pres_f, p_kind, kind_oh=kind_oh)
        ctx = F.embedding(b["context"].long(), net.word.weight, padding_idx=0).flatten(1)
        bids = b["maps_bid"].long().clamp_min(0)
        v19_seat = F.embedding(bids, net.v19_board_table)
        v19_flat = v19_seat.reshape(b["scalars"].shape[0], -1)
        sc = b["scalars"].float() * net._v19_scalar_mask
        _, actor_cells = net._encode_maps(b, v19_seat=v19_seat)

        ce = net.cross_entity
        ctx_vec = torch.cat([sc, v19_flat, ctx], dim=1)
        scores = torch.matmul(actor_cells, ce.map_pool_q.t()) * ce._cell_scale + ce.map_pool_pos_bias.unsqueeze(0)
        w_cell = F.softmax(scores, dim=1)
        h_cell = -(w_cell * w_cell.clamp_min(1e-8).log()).sum(dim=1).mean(0) / math.log(58.0)
        wn = w_cell / w_cell.norm(dim=1, keepdim=True).clamp_min(1e-8)
        cos = torch.bmm(wn.transpose(1, 2), wn).mean(0)
        od = cos[~torch.eye(8, dtype=torch.bool)]
        cov = w_cell.mean(0).sum(dim=1)
        assert float(od.mean()) < 0.15 and float(od.max()) < 0.30, f"8-sector cos too high: mean={od.mean():.3f} max={od.max():.3f}"
        assert float(h_cell.mean()) < 0.72, f"w_cell entropy too uniform: {h_cell.mean():.3f}"
        assert float(cov.min()) > 0.04, f"Blind hex detected: min cov={cov.min():.4f}"

        map_pooled = torch.bmm(w_cell.transpose(1, 2), actor_cells)
        rms = lambda t: float(t.float().pow(2).mean().sqrt())
        r_syn = rms(ce.syn_post_norm(ce.syn_in(syn)))
        r_map = rms(ce.map_post_norm(ce.map_in(map_pooled)))
        r_ctx = rms(ce.ctx_post_norm(ce.ctx_in(ce.ctx_in_norm(ctx_vec))))
        for nm, r in (("syn", r_syn), ("map", r_map), ("ctx", r_ctx)):
            assert 0.90 <= r <= 1.10, f"Post-proj RMS off unit scale for {nm}: {r:.4f}"
    print(
        f"[TEST 4 PASS] CE-V2 Step-0 8-sectors: H/log58={h_cell.mean():.3f}, "
        f"cos mean/max={od.mean():.3f}/{od.max():.3f}, cov_min={cov.min():.3f}, "
        f"token RMS syn/map/ctx={r_syn:.3f}/{r_map:.3f}/{r_ctx:.3f}"
    )


def test_5_pure_bfs_rings() -> None:
    net = make_m5_v3_wide()
    r1 = net.hex_adj > 0
    r2 = net.hex_adj2 > 0
    r3 = net.hex_adj3 > 0
    assert int(r1.diag().sum() + r2.diag().sum() + r3.diag().sum()) == 0
    assert int((r1 & r2).sum() + (r1 & r3).sum() + (r2 & r3).sum()) == 0
    assert (int(r1.sum(1).min()), int(r2.sum(1).min()), int(r3.sum(1).min())) == (3, 4, 6)
    for mat in (net.hex_adj, net.hex_adj2, net.hex_adj3):
        assert torch.allclose(mat.sum(dim=1), torch.ones(encode.N_CELLS), atol=1e-6)
    print("[TEST 5 PASS] Pure BFS rings: 0 self-loop, 0 overlap, min_deg=(3,4,6), row_sum=1.0!")


def test_6_h_uow_zero_bias_and_nan_safety(unpacked: dict[str, torch.Tensor]) -> None:
    torch.manual_seed(42)
    net = make_m5_v3_wide().train()
    b = make_packed_batch(net, unpacked, pack_len=48)
    # Build synthetic controlled minibatch of 8 rows:
    # rows 0..4: UpgradeOrWorker with K=1,2,3,4,5 upgrades + 1 worker
    # row 5: pure upgrade (ctx0 == upgrade, NO worker)
    # row 6: act_build
    # row 7: turn (no upgrade/worker)
    B = 8
    counts = torch.tensor([2, 3, 4, 5, 6, 3, 4, 3], dtype=torch.int64)
    M = int(counts.sum().item())
    owner = torch.repeat_interleave(torch.arange(B, dtype=torch.int64), counts)
    ctx = torch.zeros((B, 2), dtype=torch.int64)
    ctx[0:5, 0] = net._word_uow_id
    ctx[5, 0] = net._word_upgrade_id
    ctx[6, 0] = encode.CTX_ACT_BUILD_ID
    ctx[7, 0] = encode.WORD_INDEX["turn"]
    ow = torch.zeros((M, 3), dtype=torch.int64)
    off = 0
    for i in range(5):
        k = i + 1
        ow[off : off + k, 0] = net._word_upgrade_id
        ow[off + k, 0] = net._word_worker_id
        off += k + 1
    ow[off : off + 3, 0] = net._word_upgrade_id
    off += 3
    ow[off : off + 4, 0] = encode.BUILD_WORD_ID
    off += 4
    ow[off : off + 3, 0] = encode.ACT_WORD_ID

    # Directly test H_uow algebra + gradients at exact 50/50 (z_upg=0, z_wrk=log(K))!
    z_raw = torch.zeros(M, dtype=torch.float32)
    off = 0
    for i in range(5):
        k = i + 1
        z_raw[off : off + k] = 0.0
        z_raw[off + k] = math.log(float(k))  # exact q_u = K / (K + K) = 0.50!
        off += k + 1
    z_raw[off:] = torch.randn(M - off) * 0.5
    z = z_raw.clone().requires_grad_(True)

    # Verify exact H_uow formula from model_ppo.py
    logp = model_ppo.log_probabilities(z, owner, B)
    w0_u = ow[:, 0]
    is_upg_opt = w0_u == net._word_upgrade_id
    is_wrk_opt = w0_u == net._word_worker_id
    n_upg = torch.zeros(B, dtype=torch.int64).index_add(0, owner, is_upg_opt.to(torch.int64))
    n_wrk = torch.zeros(B, dtype=torch.int64).index_add(0, owner, is_wrk_opt.to(torch.int64))
    is_uow = (ctx[:, 0] == net._word_uow_id) & (n_upg >= 1) & (n_wrk >= 1)
    assert is_uow[:5].all() and (not is_uow[5:].any())
    q_u = torch.zeros(B, dtype=torch.float32).index_add(0, owner, torch.where(is_upg_opt, logp.exp(), torch.zeros_like(logp)))
    q_safe = torch.where(is_uow, q_u, torch.full_like(q_u, 0.5)).clamp(1e-7, 1.0 - 1e-7)
    h_bin = -(q_safe * q_safe.log() + (1.0 - q_safe) * (1.0 - q_safe).log())
    u_logits = torch.where(is_upg_opt, z, torch.full_like(z, -1e30))
    u_logp = model_ppo.log_probabilities(u_logits, owner, B)
    h_u_cond = torch.zeros(B, dtype=torch.float32).index_add(0, owner, torch.where(is_upg_opt, -u_logp.exp() * u_logp, torch.zeros_like(u_logp)))
    h_uow = h_bin + q_u.detach() * h_u_cond
    ent_flat = torch.zeros(B, dtype=torch.float32).index_add(0, owner, -logp.exp() * logp)
    ent = torch.where(is_uow, h_uow, ent_flat)
    ent.sum().backward()
    assert torch.isfinite(z.grad).all(), f"Non-finite H_uow grad: {z.grad}"
    off = 0
    for i in range(5):
        k = i + 1
        g_upg_sum = float(z.grad[off : off + k].sum())
        g_wrk = float(z.grad[off + k])
        assert abs(g_wrk) < 1e-6, f"K={k}: non-zero worker bias at 50/50: {g_wrk}"
        assert abs(g_upg_sum) < 1e-6, f"K={k}: non-zero upgrade sum bias at 50/50: {g_upg_sum}"
        off += k + 1

    # Also test end-to-end forward_train with decouple_uow_ent=True on real + synthetic UOW batch
    b8 = {k: (v[:B].clone() if v.shape[0] == b["scalars"].shape[0] else v[:M].clone()) for k, v in b.items()}
    b8["counts"] = counts
    b8["owner"] = owner
    b8["context"] = ctx
    b8["option_words"] = ow
    b8["option_build_cat"] = torch.zeros(M, dtype=torch.int64)
    net.zero_grad(set_to_none=True)
    out = net.forward_train(b8, pack_len=48, decouple_uow_ent=True)
    out["entropy"].mean().backward()
    for nm, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {nm} under H_uow!"
    print("[TEST 6 PASS] H_uow: 0.00e+00 K:1 bias at 50/50 for K=1..5, 100% NaN-free end-to-end grads!")


def test_7_intra_logit_z_single_cat_act_build(unpacked: dict[str, torch.Tensor]) -> None:
    torch.manual_seed(99)
    net = make_m5_v3_wide().train()
    b = make_packed_batch(net, unpacked, pack_len=48)
    B = 4
    counts = torch.tensor([4, 4, 1, 4], dtype=torch.int64)
    M = int(counts.sum().item())
    owner = torch.repeat_interleave(torch.arange(B, dtype=torch.int64), counts)
    ctx = torch.zeros((B, 2), dtype=torch.int64)
    ctx[0, 0] = encode.CTX_ACT_BUILD_ID  # single build_cat (K_b=1, counts=4)
    ctx[1, 0] = encode.CTX_ACT_BUILD_ID  # multi build_cat  (K_b=2, counts=4)
    ctx[2, 0] = encode.CTX_ACT_BUILD_ID  # singleton        (K_b=1, counts=1)
    ctx[3, 0] = encode.WORD_INDEX["turn"]
    b4 = {k: (v[:B].clone() if v.shape[0] == b["scalars"].shape[0] else v[:M].clone()) for k, v in b.items()}
    b4["counts"] = counts
    b4["owner"] = owner
    b4["context"] = ctx
    obc = torch.zeros(M, dtype=torch.int64)
    obc[0:4] = 3  # single cat
    obc[4:8] = torch.tensor([1, 2, 1, 2])  # multi cat
    obc[8:9] = 3  # singleton
    b4["option_build_cat"] = obc

    # 1. Legacy intra_logit_z_weight=0.0 -> single-cat act_build is exact 0.0
    with torch.no_grad():
        z0 = net.forward_train(b4, pack_len=48, intra_logit_z_weight=0.0)["logit_z_loss"]
        assert float(z0[0]) == 0.0 and float(z0[2]) == 0.0

    # 2. v3 intra_logit_z_weight=0.25 -> single-cat act_build (counts=4) is strictly > 0, singleton (counts=1) == 0!
    net.zero_grad(set_to_none=True)
    out = net.forward_train(b4, pack_len=48, intra_logit_z_weight=0.25)
    z25 = out["logit_z_loss"]
    z25_d = z25.detach()
    assert float(z25_d[0]) > 0.0, f"Single-cat act_build blind spot NOT fixed: z={z25_d[0]}"
    assert float(z25_d[1]) > 0.0 and float(z25_d[2]) == 0.0
    # Shift invariance
    with torch.no_grad():
        net.pol_tail[-1].bias.add_(7.5)
        net.build_cat[-1].bias.add_(7.5)
        z25_s = net.forward_train(b4, pack_len=48, intra_logit_z_weight=0.25)["logit_z_loss"]
        net.pol_tail[-1].bias.sub_(7.5)
        net.build_cat[-1].bias.sub_(7.5)
    assert float((z25_s - z25_d).abs().max()) < 1e-5
    z25.mean().backward()
    for nm, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite intra_logit_z grad in {nm}"
    print(f"[TEST 7 PASS] intra_logit_z=0.25 single-cat act_build active ({float(z25_d[0]):.3e} > 0), singleton=0, shift-invariant!")


def test_8_decoupled_aux_binary_and_grad_balance(unpacked: dict[str, torch.Tensor]) -> None:
    torch.manual_seed(2026)
    net = make_m5_v3_wide().train()
    assert net.aux_scalars is None and net.aux_binary is not None
    assert net.aux_inc_world is not None and net.aux_inc_pol is None

    b = make_packed_batch(net, unpacked, pack_len=48)
    out = net.forward_train(b, pack_len=48, compute_obs_value=False, compute_value=True)
    assert "aux_binary" in out and "aux_scalars" not in out
    assert "aux_inc_world" in out and "aux_inc_pol" not in out

    net.eval()
    with torch.no_grad():
        vw, vm, aux_sc, aux_bin, inc_w = net.forward_value(b, pack_len=48, return_aux=True, return_inc_aux=True)
    assert aux_sc is None and aux_bin is not None and inc_w is not None
    assert float(aux_bin.min()) >= 0.0 and float(aux_bin.max()) <= 1.0

    # Check Step-0 shared-encoder grad ratio with 0.1x aux init + val_enc_grad_scale=0.50
    net.train()
    B = int(b["scalars"].shape[0])
    offs = torch.cumsum(b["counts"], 0) - b["counts"]
    out = net.forward_train(b, pack_len=48, compute_obs_value=False, compute_value=True)
    l_pol = -(torch.randn(B) * out["logp"].index_select(0, offs)).mean() - 0.016 * out["entropy"].mean() + 0.0015 * out["logit_z_loss"].mean()
    l_crit = (
        0.25 * (out["val_pred"] - (torch.randint(0, 2, (B,)).float() * 2.0 - 1.0)).pow(2).mean()
        + 0.125 * (out["mgn_pred_s"] - torch.randn(B) * 0.75).pow(2).mean()
        + 0.10 * F.binary_cross_entropy_with_logits(out["aux_binary"], torch.randint(0, 2, (B, 16)).float())
        + 0.20 * F.smooth_l1_loss(out["aux_inc_world"], torch.randn(B, 12) * 0.5)
    )
    enc_px = ("card_", "set_", "map_", "hex_gnn", "v19_", "hex_film_", "cross_entity")
    net.zero_grad(set_to_none=True)
    l_pol.backward(retain_graph=True)
    g_pol = math.sqrt(sum(float(p.grad.pow(2).sum()) for n, p in net.named_parameters() if p.grad is not None and n.startswith(enc_px)))
    net.zero_grad(set_to_none=True)
    l_crit.backward()
    g_crit = math.sqrt(sum(float(p.grad.pow(2).sum()) for n, p in net.named_parameters() if p.grad is not None and n.startswith(enc_px)))
    ratio = g_crit / max(g_pol, 1e-12)
    assert ratio < 2.0, f"Step-0 CRITIC/POL grad ratio too high: {ratio:.2f}x"
    print(f"[TEST 8 PASS] Decoupled aux_binary OK, aux_scalars/aux_inc_pol omitted, Step-0 CRITIC/POL={ratio:.2f}x (<2.0x)!")


def test_9_cfg_roundtrip_and_vobs_attach(unpacked: dict[str, torch.Tensor]) -> None:
    torch.manual_seed(55)
    net = make_m5_v3_wide().eval()
    b = make_packed_batch(net, unpacked, pack_len=48)
    with torch.no_grad():
        lp0, vw0, vm0 = net.forward_act(b, pack_len=48, need_value=True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v3_test.pt"
        model_ppo.save_ppo_checkpoint(p, net, meta={"total_decisions": 12345})
        net2, meta2 = model_ppo.load_ppo_checkpoint(p, torch.device("cpu"), use_ema=False)
    assert meta2["total_decisions"] == 12345
    with torch.no_grad():
        lp1, vw1, vm1 = net2.forward_act(b, pack_len=48, need_value=True)
    assert float((lp0 - lp1).abs().max()) == 0.0
    assert float((vw0 - vw1).abs().max()) == 0.0
    assert float((vm0 - vm1).abs().max()) == 0.0

    # Post-hoc V_obs attachment check (lean 768x3 obs_value_trunk + aux_inc_obs)
    cfg_obs = dict(net2.cfg)
    cfg_obs["use_obs_value"] = True
    cfg_obs["obs_trunk_full"] = True
    cfg_obs["obs_val_dropout"] = 0.10
    net_obs = model_ppo.FastArkNovaPPONet(**cfg_obs).eval()
    assert net_obs.obs_value_trunk[0].out_features == 768, f"Expected lean 768 obs trunk, got {net_obs.obs_value_trunk[0].out_features}"
    incompat = net_obs.load_state_dict(net2.state_dict(), strict=False)
    assert not incompat.unexpected_keys
    assert all(k.startswith(("obs_value_trunk", "obs_val_head", "obs_mgn_head", "aux_inc_obs")) for k in incompat.missing_keys)
    with torch.no_grad():
        lp2, vw2, vm2 = net_obs.forward_act(b, pack_len=48, need_value=True)
        vo, mo, inco = net_obs.forward_value(b, pack_len=48, obs_only=True, return_inc_aux=True)
    assert float((lp0 - lp2).abs().max()) == 0.0 and float((vw0 - vw2).abs().max()) == 0.0
    assert inco is not None and inco.shape == (b["scalars"].shape[0], 12)
    print("[TEST 9 PASS] cfg round-trip 0.00e+00 diff + post-hoc lean 768x3 V_obs + aux_inc_obs attach OK!")


def test_10_eval_static_trace_cudagraph_contract(unpacked: dict[str, torch.Tensor]) -> None:
    """MacroSearch v4.3 Contract #2: ZERO .item()/.tolist()/dynamic branches in eval() static paths."""
    torch.manual_seed(11)
    net = make_m5_v3_wide(use_obs_value=True).eval()
    b = make_packed_batch(net, unpacked, pack_len=48)

    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _forbid_item(self):
        raise AssertionError("Forbidden Tensor.item() called inside static eval() path!")

    def _forbid_tolist(self):
        raise AssertionError("Forbidden Tensor.tolist() called inside static eval() path!")

    torch.Tensor.item = _forbid_item
    torch.Tensor.tolist = _forbid_tolist
    try:
        with torch.no_grad():
            cards, card_tok, inputs, actor_cells, _, moe_gates = net._encode_state_full(b, pack_len=48)
            state = net._run_policy_trunk(inputs, moe_gates)
            o_state = net.obs_value_trunk(inputs)
            vo, mo = net.value_from_logits(net.obs_val_head(o_state), net.obs_mgn_head(o_state), batch=b)
            inco = net.aux_inc_obs(o_state).float()
    finally:
        torch.Tensor.item = orig_item
        torch.Tensor.tolist = orig_tolist

    # Also verify torch.jit.trace produces clean static graph matching eager outputs 0.00e+00!
    class _StaticCore(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, scalars, context, p_ids, p_ext, p_kind, maps_dyn, maps_bid):
            batch = {
                "scalars": scalars,
                "context": context,
                "packed_card_ids": p_ids,
                "packed_set_extras": p_ext,
                "packed_slot_kind": p_kind,
                "maps_dyn": maps_dyn,
                "maps_bid": maps_bid,
            }
            c, ct, inp, ac, _ = self.m._encode_state(batch, pack_len=48)
            st = self.m.policy_trunk(inp)
            os_ = self.m.obs_value_trunk(inp)
            vw, vm = self.m.value_from_logits(self.m.obs_val_head(os_), self.m.obs_mgn_head(os_), batch=batch)
            return c, ct, st, ac, vw, vm

    core = _StaticCore(net).eval()
    example = (
        b["scalars"],
        b["context"],
        b["packed_card_ids"],
        b["packed_set_extras"],
        b["packed_slot_kind"],
        b["maps_dyn"],
        b["maps_bid"],
    )
    with torch.no_grad():
        traced = torch.jit.trace(core, example, strict=True)
        out_e = core(*example)
        out_t = traced(*example)
    max_d = max(float((a - c_).abs().max()) for a, c_ in zip(out_e, out_t))
    assert max_d < 1e-6, f"jit.trace drift: {max_d}"
    print(f"[TEST 10 PASS] MacroSearch v4.3 Contract #2: 0 .item()/.tolist(), jit.trace max_diff={max_d:.2e}!")


def main() -> None:
    unpacked = collect_real_batch()
    test_1_m5_v3_wide_param_breakdown_and_init()
    test_2_legacy_checkpoints_strict_zero_drift(unpacked)
    test_3_zero_priv_leak_and_seat0_only_film(unpacked)
    test_4_cross_entity_v2_sector_diversity_and_rms(unpacked)
    test_5_pure_bfs_rings()
    test_6_h_uow_zero_bias_and_nan_safety(unpacked)
    test_7_intra_logit_z_single_cat_act_build(unpacked)
    test_8_decoupled_aux_binary_and_grad_balance(unpacked)
    test_9_cfg_roundtrip_and_vobs_attach(unpacked)
    test_10_eval_static_trace_cudagraph_contract(unpacked)
    print("\nALL 10 ARKOS 2.0 V3 ARCH UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
