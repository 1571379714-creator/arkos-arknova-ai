#!/usr/bin/env python3
"""Lossless surgical weight grafting: Arkos 1.8 Omni 3B (v18, max_seats=2) -> Arkos 1.9 Universal (v18, max_seats=4).

Guarantees:
  1. Every scalar/map/set/context/global/priv feature index of `max_seats=2` is mapped bijectively
     to its exact corresponding index in `max_seats=4`.
  2. `input_norm.weight` is scaled by `sqrt(D_2p / D_4p)` on all 2P-mapped dimensions so that on
     any 2P state (where all seat 2/3 features are identically 0.0 with `assume_full_seats=False`),
     `RMSNorm_4p(x_4p) == RMSNorm_2p(x_2p)` up to FP32 rounding (~1e-6).
  3. All 112 unchanged layers transfer verbatim; `obs_value_trunk` + `obs_val_head` + `obs_mgn_head`
     are warm-copied from the public columns of `value_trunk` + `val_head` + `mgn_head`.
  4. Optional opponent-seat prior (`opp_copy_scale`, default 0.25) initializes seat 2 & 3 weights
     from seat 1 while preserving < 1e-5 Step-0 2P drift (since seat 2/3 activations are 0 on 2P).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-universal-audit-20261230",
    )
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))

from arknova.rl import encode
from python.ppo.model_ppo import FastArkNovaPPONet, PPO_NET_SCHEMA_VERSION, compute_feature_hash


def build_scalar_index_map() -> tuple[list[int], dict[int, int]]:
    """Return:
    - `map_2_to_4`: list of length 493 where `map_2_to_4[i2] = i4` (exact bijection for all 2P scalars)
    - `extra_opp_donor`: dict `{i4_new: i2_donor}` mapping seat 2/3 scalar indices to their seat 1 donor in 2P.
    """
    pw = int(encode._PLAYER_SCALAR_WIDTH)  # 101
    map_2_to_4: list[int] = []
    extra_opp_donor: dict[int, int] = {}

    o2 = 0
    o4 = 0

    def add_shared(n: int) -> None:
        nonlocal o2, o4
        for k in range(n):
            map_2_to_4.append(o4 + k)
        o2 += n
        o4 += n

    def add_per_seat(width: int, *, copy_opp_donor: bool = True) -> None:
        nonlocal o2, o4
        # seats 0, 1 map 1:1
        for s in range(2):
            for k in range(width):
                map_2_to_4.append(o4 + s * width + k)
        # seats 2, 3 inherit from seat 1 (o2 + width + k) if requested
        if copy_opp_donor:
            for s in (2, 3):
                for k in range(width):
                    extra_opp_donor[o4 + s * width + k] = o2 + width + k
        o2 += 2 * width
        o4 += 4 * width

    def add_per_opp(width: int, *, copy_opp_donor: bool = True) -> None:
        nonlocal o2, o4
        # opp 0 maps 1:1
        for k in range(width):
            map_2_to_4.append(o4 + k)
        if copy_opp_donor:
            for o in (1, 2):
                for k in range(width):
                    extra_opp_donor[o4 + o * width + k] = o2 + k
        o2 += 1 * width
        o4 += 3 * width

    # 1. Player scalars (max_seats * 101)
    add_per_seat(pw, copy_opp_donor=True)
    # 2. Active seats mask (max_seats) — DO NOT copy donor to active_seats[2..4]
    add_per_seat(1, copy_opp_donor=False)
    # 3. Global 5
    add_shared(5)
    # 4. end_by per seat (max_seats)
    add_per_seat(1, copy_opp_donor=True)
    # 5. partner_zoos(5) + base_uni(3) + animal_uni(6) + bonus_tiles(45) + frame_scalars(27) = 86
    add_shared(5 + 3 + 6 + 45 + 27)
    # 6. map one-hot per seat (max_seats * 25)
    add_per_seat(25, copy_opp_donor=True)
    # 7. opponent last_action ((max_seats - 1) * 6)
    add_per_opp(6, copy_opp_donor=True)
    # 8. discard pile summary (21)
    add_shared(21)
    # 9. action_draft: round(1) + submitted(max_seats) + packets/kept/req(60)
    add_shared(1)
    add_per_seat(1, copy_opp_donor=True)
    add_shared(60)
    # 10. action variants per seat (max_seats * 25)
    add_per_seat(25, copy_opp_donor=True)
    # 11. ruleset & discard_boost flags: 4 + discard_boost_unlocked(max_seats)
    add_shared(4)
    add_per_seat(1, copy_opp_donor=True)

    sz2 = encode.sizes(max_seats=2)["scalars"]
    sz4 = encode.sizes(max_seats=4)["scalars"]
    assert o2 == sz2 == len(map_2_to_4), f"o2={o2} sz2={sz2} len={len(map_2_to_4)}"
    assert o4 == sz4, f"o4={o4} sz4={sz4}"
    return map_2_to_4, extra_opp_donor


def build_state_in_index_map(cfg2: dict[str, Any]) -> tuple[list[int], dict[int, int], int, int]:
    """Build exact index bijection for the full `state_in` vector (`2925 -> 4463`)."""
    sc_map, sc_donor = build_scalar_index_map()
    sz2 = encode.sizes(max_seats=2)
    sz4 = encode.sizes(max_seats=4)
    cd = int(cfg2["card_dim"])
    md = int(cfg2["map_cell_dim"])
    wd = int(cfg2["word_dim"])
    use_global = bool(cfg2.get("use_global_token", True))

    map_2_to_4: list[int] = list(sc_map)
    extra_opp_donor: dict[int, int] = dict(sc_donor)

    o2 = sz2["scalars"]
    o4 = sz4["scalars"]

    # Map features: [max_seats, 2 * map_cell_dim]
    seat_mw = 2 * md
    for s in range(2):
        for k in range(seat_mw):
            map_2_to_4.append(o4 + s * seat_mw + k)
    for s in (2, 3):
        for k in range(seat_mw):
            extra_opp_donor[o4 + s * seat_mw + k] = o2 + 1 * seat_mw + k
    o2 += 2 * seat_mw
    o4 += 4 * seat_mw

    # Pooled sets: [n_set_slices, 2 * card_dim]
    # 2P slices (8): 0=hand, 1=zoo, 2=other_zoo, 3=display, 4=projects, 5=final, 6=other_known_hand, 7=stored
    # 4P extra (4):  8=opp2_zoo (donor 2), 9=opp2_known_hand (donor 6), 10=opp3_zoo (donor 2), 11=opp3_known_hand (donor 6)
    sl_w = 2 * cd
    for sl in range(8):
        for k in range(sl_w):
            map_2_to_4.append(o4 + sl * sl_w + k)
    for new_sl, donor_sl in ((8, 2), (9, 6), (10, 2), (11, 6)):
        for k in range(sl_w):
            extra_opp_donor[o4 + new_sl * sl_w + k] = o2 + donor_sl * sl_w + k
    o2 += 8 * sl_w
    o4 += 12 * sl_w

    # Context (2 * word_dim) + global_token (card_dim if enabled)
    tail = 2 * wd + (cd if use_global else 0)
    for k in range(tail):
        map_2_to_4.append(o4 + k)
    o2 += tail
    o4 += tail

    assert len(map_2_to_4) == o2
    return map_2_to_4, extra_opp_donor, o2, o4


def graft_checkpoint(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    use_obs_value: bool = True,
    opp_copy_scale: float = 0.25,
    source_key: str = "ema",
) -> dict[str, Any]:
    ck = torch.load(str(src_path), map_location="cpu", weights_only=False)
    cfg2 = dict(ck["cfg"])
    assert int(cfg2["max_seats"]) == 2, f"Expected max_seats=2 source, got {cfg2['max_seats']}"
    assert int(cfg2["encoder_version"]) == 18, f"Expected encoder_version=18, got {cfg2['encoder_version']}"
    assert not cfg2.get("use_v19_map_features", False), "Source must not use 2P-only v19 map features"
    assert not cfg2.get("use_policy_moe", False), "Unexpected MoE in 1.8 Omni source"
    assert not cfg2.get("use_cross_entity", False), "Unexpected cross_entity in 1.8 Omni source"

    sd2 = ck.get(source_key) or ck["model"]

    cfg4 = dict(cfg2)
    cfg4["max_seats"] = 4
    cfg4["assume_full_seats"] = False
    cfg4["use_obs_value"] = bool(use_obs_value)

    m4 = FastArkNovaPPONet(**cfg4)
    sd4 = m4.state_dict()

    state_map, extra_donor, d2, d4 = build_state_in_index_map(cfg2)
    assert d2 == sd2["input_norm.weight"].shape[0], f"d2={d2} vs {sd2['input_norm.weight'].shape}"
    assert d4 == sd4["input_norm.weight"].shape[0], f"d4={d4} vs {sd4['input_norm.weight'].shape}"
    rms_scale = math.sqrt(float(d2) / float(d4))

    new_sd: dict[str, torch.Tensor] = {}
    for k, v4 in sd4.items():
        if k == "slot_kind":
            new_sd[k] = v4.clone()
        elif k == "set_kind.weight":
            w2 = sd2[k].float()  # [9, D] (0..7 real, 8 pad)
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            w4[:8] = w2[:8]
            w4[8] = w2[2]   # opp2_zoo <- other_zoo
            w4[9] = w2[6]   # opp2_known_hand <- other_known_hand
            w4[10] = w2[2]  # opp3_zoo <- other_zoo
            w4[11] = w2[6]  # opp3_known_hand <- other_known_hand
            w4[12] = 0.0    # padding_idx = 12
            new_sd[k] = w4.to(v4.dtype)
        elif k == "map_seat.weight":
            w2 = sd2[k].float()  # [2, D]
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            w4[0] = w2[0]
            w4[1] = w2[1]
            w4[2] = w2[1]
            w4[3] = w2[1]
            new_sd[k] = w4.to(v4.dtype)
        elif k == "input_norm.weight":
            w2 = sd2[k].float()  # [d2]
            w4 = torch.full_like(v4, fill_value=rms_scale, dtype=torch.float32)
            for i2, i4 in enumerate(state_map):
                w4[i4] = w2[i2] * rms_scale
            for i4_new, i2_don in extra_donor.items():
                w4[i4_new] = w2[i2_don] * rms_scale
            new_sd[k] = w4.to(v4.dtype)
        elif k == "policy_trunk.0.weight":
            w2 = sd2[k].float()  # [H, d2]
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            for i2, i4 in enumerate(state_map):
                w4[:, i4] = w2[:, i2]
            if opp_copy_scale != 0.0:
                for i4_new, i2_don in extra_donor.items():
                    w4[:, i4_new] = w2[:, i2_don] * float(opp_copy_scale)
            new_sd[k] = w4.to(v4.dtype)
        elif k == "value_trunk.0.weight":
            w2 = sd2[k].float()  # [H, d2 + priv]
            priv_dim = w2.shape[1] - d2
            assert v4.shape[1] == d4 + priv_dim
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            for i2, i4 in enumerate(state_map):
                w4[:, i4] = w2[:, i2]
            if opp_copy_scale != 0.0:
                for i4_new, i2_don in extra_donor.items():
                    w4[:, i4_new] = w2[:, i2_don] * float(opp_copy_scale)
            # Privileged columns transfer 100% verbatim
            w4[:, d4:] = w2[:, d2:]
            new_sd[k] = w4.to(v4.dtype)
        elif k.startswith("obs_value_trunk.") or k.startswith("obs_val_head.") or k.startswith("obs_mgn_head."):
            # Warm-copy V_obs from grafted public value_trunk + val_head + mgn_head!
            if k == "obs_value_trunk.0.weight":
                # Public slice [:, :d4] of grafted value_trunk.0.weight
                new_sd[k] = new_sd["value_trunk.0.weight"][:, :d4].clone()
            elif k.startswith("obs_value_trunk."):
                src_k = "value_trunk." + k[len("obs_value_trunk."):]
                new_sd[k] = sd2[src_k].clone().to(v4.dtype)
            elif k.startswith("obs_val_head."):
                src_k = "val_head." + k[len("obs_val_head."):]
                new_sd[k] = sd2[src_k].clone().to(v4.dtype)
            elif k.startswith("obs_mgn_head."):
                src_k = "mgn_head." + k[len("obs_mgn_head."):]
                new_sd[k] = sd2[src_k].clone().to(v4.dtype)
        else:
            assert k in sd2, f"Missing source key {k}"
            assert tuple(sd2[k].shape) == tuple(v4.shape), f"Shape mismatch on {k}: {sd2[k].shape} vs {v4.shape}"
            new_sd[k] = sd2[k].clone().to(v4.dtype)

    m4.load_state_dict(new_sd, strict=True)
    out = {
        "ppo_schema_version": PPO_NET_SCHEMA_VERSION,
        "encoder_version": 18,
        "feature_hash": compute_feature_hash(18, 4),
        "cfg": m4.cfg,
        "model": m4.state_dict(),
        "ema": m4.state_dict(),
        "ema_updates": 0,
        "meta": {
            "update": 0,
            "total_decisions": 0,
            "grafted_from": str(src_path),
            "graft_source_key": source_key,
            "graft_rms_scale": rms_scale,
            "graft_opp_copy_scale": float(opp_copy_scale),
            "graft_use_obs_value": bool(use_obs_value),
        },
    }
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(dst_path))
    print(
        f"Grafted {src_path} -> {dst_path} | max_seats 2->4 | state_in {d2}->{d4} (rms_scale={rms_scale:.6f}) "
        f"| opp_copy_scale={opp_copy_scale} | use_obs_value={use_obs_value} "
        f"| params={sum(p.numel() for p in m4.parameters()):,}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--no-obs-value", action="store_true")
    ap.add_argument("--opp-copy-scale", type=float, default=0.25)
    ap.add_argument("--source-key", default="ema")
    args = ap.parse_args()
    graft_checkpoint(
        args.src,
        args.dst,
        use_obs_value=not args.no_obs_value,
        opp_copy_scale=args.opp_copy_scale,
        source_key=args.source_key,
    )


if __name__ == "__main__":
    main()
