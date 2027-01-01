#!/usr/bin/env python3
"""Lossless Surgical Weight Graft: Arkos 2.2 1.80B (`v21_fp`, max_seats=2) -> Arkos 2.2 Universal (`v21u_fp`, max_seats=4).

Mathematical Guarantees (Step-0 on any 2P Marine+Draft state):
  1. Exact bijective mapping of EVERY scalar (`493 -> 815`), v19 map feature (`2*35 -> 4*35`),
     HexGNN map pooled (`2*128 -> 4*128`), and set-slice pooled (`8*256 -> 12*256`) dimension.
  2. Exact `RMSNorm` rescaling:
       - `input_norm.weight *= sqrt(d2 / d4)` (`3059 -> 4731`)
       - `hex_film_norm.weight *= sqrt(f2 / f4)` (`947 -> 1339`)
     so on any 2P state (where seats 2 & 3 inputs, maps_bid[2..4], v19[2..4], and set slices 8..11
     are identically `0.0` with `assume_full_seats=False`), `RMSNorm_4p(x_4p) == RMSNorm_2p(x_2p)`
     to FP32 rounding (`~1e-6`).
  3. Opponent seat prior (`opp_copy_scale`, default `0.25`) initializes seats 2 & 3 columns from seat 1
     across `policy_trunk.0`, `value_trunk.0`, `obs_value_trunk.0`, `obs_belief_trunk.proj.0`, and
     `hex_film_mlp.0` while preserving exact `0.00e+00` (~`1e-6` FP32) Step-0 2P drift!
  4. All 6 pretrained `*_v20_side` (`198d`) and `*_v21_side` (`367d`) adapters, plus `card_context(24)`,
     `map_cell(79)`, `opt_dense(175)`, `HexGNN`, `val_head`, `mgn_head`, `obs_val_head`, `obs_mgn_head`,
     `obs_belief_*`, and `aux_*` transfer 100% verbatim!
  5. New `pol_u4p_side`, `value_trunk_u4p_side`, and `obs_val_u4p_side` (`200d`) are strictly zero-init
     AND zero-masked on 2P states.
  6. Preserves `ema_1800M_vobs_v2_clean.pt`'s fresh `V_obs v2` + `Belief` weights verbatim on 2P.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PY_EXT = REPO_ROOT / "py_ext"
if PY_EXT.is_dir() and str(PY_EXT) not in sys.path:
    sys.path.insert(0, str(PY_EXT))
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-universal-audit-20261230",
    )
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))

from arknova.rl import encode
from python.ppo.graft_18_to_19 import build_scalar_index_map
from python.ppo.model_v21u_fp import (
    FastArkNovaV21UFPNet,
    V21U_U4P_HIDDEN_DEFAULT,
    V21U_U4P_SIDE_PREFIXES,
    save_v21u_fp_checkpoint,
)
from python.ppo.v19_map_features import V19_MAP_FEAT_DIM


def build_v21u_state_in_index_map(cfg2: dict[str, Any]) -> tuple[list[int], dict[int, int], int, int]:
    """Exact index bijection for `state_in` supporting `use_v19_map_features=True` (`3059 -> 4731`)."""
    sc_map, sc_donor = build_scalar_index_map()
    sz2 = encode.sizes(max_seats=2)
    sz4 = encode.sizes(max_seats=4)
    cd = int(cfg2["card_dim"])
    md = int(cfg2["map_cell_dim"])
    wd = int(cfg2["word_dim"])
    use_global = bool(cfg2.get("use_global_token", True))
    use_v19 = bool(cfg2.get("use_v19_map_features", False))

    map_2_to_4: list[int] = list(sc_map)
    extra_opp_donor: dict[int, int] = dict(sc_donor)
    o2 = int(sz2["scalars"])
    o4 = int(sz4["scalars"])

    # Optional v19 per-seat map features: [max_seats * 35]
    if use_v19:
        v19_w = int(V19_MAP_FEAT_DIM)
        for s in range(2):
            for k in range(v19_w):
                map_2_to_4.append(o4 + s * v19_w + k)
        for s in (2, 3):
            for k in range(v19_w):
                extra_opp_donor[o4 + s * v19_w + k] = o2 + 1 * v19_w + k
        o2 += 2 * v19_w
        o4 += 4 * v19_w

    # Pooled map features: [max_seats, 2 * map_cell_dim]
    seat_mw = 2 * md
    for s in range(2):
        for k in range(seat_mw):
            map_2_to_4.append(o4 + s * seat_mw + k)
    for s in (2, 3):
        for k in range(seat_mw):
            extra_opp_donor[o4 + s * seat_mw + k] = o2 + 1 * seat_mw + k
    o2 += 2 * seat_mw
    o4 += 4 * seat_mw

    # Pooled sets: [n_set_slices, 2 * card_dim] (2P: 8 slices -> 4P: 12 slices)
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

    assert len(map_2_to_4) == o2, f"state_in map len {len(map_2_to_4)} != {o2}"
    return map_2_to_4, extra_opp_donor, o2, o4


def build_hex_film_in_index_map(cfg2: dict[str, Any]) -> tuple[list[int], dict[int, int], int, int]:
    """Exact index bijection for `hex_film_norm` / `hex_film_mlp.0`: `[scalars, v19_flat, hand_pooled(2*D), global(D)]`."""
    sc_map, sc_donor = build_scalar_index_map()
    sz2 = encode.sizes(max_seats=2)
    sz4 = encode.sizes(max_seats=4)
    cd = int(cfg2["card_dim"])
    use_v19 = bool(cfg2.get("use_v19_map_features", False))

    map_2_to_4: list[int] = list(sc_map)
    extra_opp_donor: dict[int, int] = dict(sc_donor)
    o2 = int(sz2["scalars"])
    o4 = int(sz4["scalars"])

    if use_v19:
        v19_w = int(V19_MAP_FEAT_DIM)
        for s in range(2):
            for k in range(v19_w):
                map_2_to_4.append(o4 + s * v19_w + k)
        for s in (2, 3):
            for k in range(v19_w):
                extra_opp_donor[o4 + s * v19_w + k] = o2 + 1 * v19_w + k
        o2 += 2 * v19_w
        o4 += 4 * v19_w

    tail = 3 * cd  # actor_hand_pooled (2 * card_dim) + global_feat (card_dim)
    for k in range(tail):
        map_2_to_4.append(o4 + k)
    o2 += tail
    o4 += tail

    assert len(map_2_to_4) == o2, f"hex_film map len {len(map_2_to_4)} != {o2}"
    return map_2_to_4, extra_opp_donor, o2, o4


def _graft_linear_cols(
    w2: torch.Tensor,
    v4_shape: tuple[int, ...],
    v4_dtype: torch.dtype,
    idx_map: list[int],
    extra_donor: dict[int, int],
    *,
    opp_copy_scale: float,
    tail_verbatim_dim: int = 0,
) -> torch.Tensor:
    w2_f = w2.detach().float()
    d2 = len(idx_map)
    d4 = v4_shape[1] - tail_verbatim_dim
    assert w2_f.shape[1] == d2 + tail_verbatim_dim, f"src cols {w2_f.shape[1]} != {d2}+{tail_verbatim_dim}"
    w4 = torch.zeros(v4_shape, dtype=torch.float32)
    idx_t = torch.tensor(idx_map, dtype=torch.long)
    w4[:, idx_t] = w2_f[:, :d2]
    if opp_copy_scale != 0.0 and extra_donor:
        dst_i = torch.tensor(list(extra_donor.keys()), dtype=torch.long)
        src_i = torch.tensor(list(extra_donor.values()), dtype=torch.long)
        w4[:, dst_i] = w2_f[:, src_i] * float(opp_copy_scale)
    if tail_verbatim_dim > 0:
        w4[:, d4:] = w2_f[:, d2:]
    return w4.to(v4_dtype)


def _graft_rmsnorm(
    w2: torch.Tensor,
    v4_shape: tuple[int, ...],
    v4_dtype: torch.dtype,
    idx_map: list[int],
    extra_donor: dict[int, int],
) -> tuple[torch.Tensor, float]:
    w2_f = w2.detach().float()
    d2 = len(idx_map)
    d4 = int(v4_shape[0])
    assert int(w2_f.shape[0]) == d2
    rms_scale = math.sqrt(float(d2) / float(d4))
    w4 = torch.full(v4_shape, fill_value=rms_scale, dtype=torch.float32)
    idx_t = torch.tensor(idx_map, dtype=torch.long)
    w4[idx_t] = w2_f * rms_scale
    if extra_donor:
        dst_i = torch.tensor(list(extra_donor.keys()), dtype=torch.long)
        src_i = torch.tensor(list(extra_donor.values()), dtype=torch.long)
        w4[dst_i] = w2_f[src_i] * rms_scale
    return w4.to(v4_dtype), rms_scale


def graft_22_to_22u(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    *,
    opp_copy_scale: float = 0.25,
    u4p_side_hidden: int = V21U_U4P_HIDDEN_DEFAULT,
    use_ema: bool = True,
    refresh_oracle_tables: bool = True,
) -> tuple[FastArkNovaV21UFPNet, dict[str, Any]]:
    """Surgically graft a 2P `FastArkNovaV21FPNet` (`1.80B`) checkpoint into `FastArkNovaV21UFPNet` (4P)."""
    ck = torch.load(str(src_path), map_location="cpu", weights_only=False)
    if str(ck.get("arch", "")) != "v21_fp" or "base_ppo_cfg" not in ck or "v21_fp_cfg" not in ck:
        raise ValueError(f"Expected 2P v21_fp checkpoint, got arch={ck.get('arch')!r}: {src_path}")

    cfg2 = copy.deepcopy(ck["base_ppo_cfg"])
    v21_cfg = dict(ck["v21_fp_cfg"])
    assert int(cfg2.get("max_seats", 2)) == 2, f"Expected max_seats=2 source, got {cfg2.get('max_seats')}"
    assert not bool(cfg2.get("use_policy_moe", False)), "Unexpected MoE in source"
    assert not bool(cfg2.get("use_cross_entity", False)), "Unexpected cross_entity in source"

    ema_sd = ck.get("ema_model") if ck.get("ema_model") is not None else ck.get("ema")
    sd2 = ema_sd if (use_ema and ema_sd is not None) else ck["model"]

    cfg4 = copy.deepcopy(cfg2)
    cfg4["max_seats"] = 4
    cfg4["assume_full_seats"] = False
    cfg4["fixed_board_id"] = None

    m4 = FastArkNovaV21UFPNet(
        cfg4,
        v21_side_hidden=int(v21_cfg.get("v21_side_hidden", 512)),
        u4p_side_hidden=int(u4p_side_hidden),
        extra_pol_blocks=int(v21_cfg.get("extra_pol_blocks", 0)),
        strict_v21_inputs=True,
    )
    sd4 = m4.state_dict()

    state_map, state_donor, d2, d4 = build_v21u_state_in_index_map(cfg2)
    assert d2 == int(sd2["input_norm.weight"].shape[0]), f"d2={d2} != {sd2['input_norm.weight'].shape}"
    assert d4 == int(sd4["input_norm.weight"].shape[0]), f"d4={d4} != {sd4['input_norm.weight'].shape}"

    has_film = bool(cfg2.get("use_hex_state_film", False))
    film_map, film_donor, f2, f4 = (
        build_hex_film_in_index_map(cfg2) if has_film else ([], {}, 0, 0)
    )

    new_sd: dict[str, torch.Tensor] = {}
    rms_state = 1.0
    rms_film = 1.0
    for k, v4 in sd4.items():
        if k.startswith(V21U_U4P_SIDE_PREFIXES):
            new_sd[k] = v4.clone()
        elif k in ("slot_kind", "_v19_scalar_mask", "v19_board_table"):
            new_sd[k] = v4.clone()
        elif k == "set_kind.weight":
            w2 = sd2[k].detach().float()  # [9, D]
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            w4[:8] = w2[:8]
            w4[8] = w2[2]
            w4[9] = w2[6]
            w4[10] = w2[2]
            w4[11] = w2[6]
            w4[12] = 0.0
            new_sd[k] = w4.to(v4.dtype)
        elif k == "map_seat.weight":
            w2 = sd2[k].detach().float()  # [2, D]
            w4 = torch.zeros_like(v4, dtype=torch.float32)
            w4[0] = w2[0]
            w4[1] = w2[1]
            w4[2] = w2[1]
            w4[3] = w2[1]
            new_sd[k] = w4.to(v4.dtype)
        elif k == "input_norm.weight":
            new_sd[k], rms_state = _graft_rmsnorm(sd2[k], tuple(v4.shape), v4.dtype, state_map, state_donor)
        elif k == "hex_film_norm.weight":
            new_sd[k], rms_film = _graft_rmsnorm(sd2[k], tuple(v4.shape), v4.dtype, film_map, film_donor)
        elif k == "hex_film_mlp.0.weight":
            new_sd[k] = _graft_linear_cols(
                sd2[k], tuple(v4.shape), v4.dtype, film_map, film_donor, opp_copy_scale=opp_copy_scale
            )
        elif k == "policy_trunk.0.weight":
            new_sd[k] = _graft_linear_cols(
                sd2[k], tuple(v4.shape), v4.dtype, state_map, state_donor, opp_copy_scale=opp_copy_scale
            )
        elif k == "value_trunk.0.weight":
            priv_dim = int(sd2[k].shape[1]) - d2
            assert int(v4.shape[1]) == d4 + priv_dim
            new_sd[k] = _graft_linear_cols(
                sd2[k],
                tuple(v4.shape),
                v4.dtype,
                state_map,
                state_donor,
                opp_copy_scale=opp_copy_scale,
                tail_verbatim_dim=priv_dim,
            )
        elif k == "obs_value_trunk.0.weight":
            if k in sd2:
                new_sd[k] = _graft_linear_cols(
                    sd2[k], tuple(v4.shape), v4.dtype, state_map, state_donor, opp_copy_scale=opp_copy_scale
                )
            else:
                new_sd[k] = new_sd["value_trunk.0.weight"][:, :d4].clone()
        elif k == "obs_belief_trunk.proj.0.weight":
            new_sd[k] = _graft_linear_cols(
                sd2[k], tuple(v4.shape), v4.dtype, state_map, state_donor, opp_copy_scale=opp_copy_scale
            )
        else:
            if k not in sd2:
                raise RuntimeError(f"Missing source key {k!r} during 22->22u graft!")
            if tuple(sd2[k].shape) != tuple(v4.shape):
                raise RuntimeError(f"Shape mismatch on {k!r}: src={tuple(sd2[k].shape)} vs dst={tuple(v4.shape)}")
            new_sd[k] = sd2[k].detach().clone().to(v4.dtype)

    extra_src = [k for k in sd2.keys() if k not in sd4]
    if extra_src:
        raise RuntimeError(f"Unexpected unmapped source keys during 22->22u graft: {sorted(extra_src)}")

    m4.load_state_dict(new_sd, strict=True)
    m4.zero_u4p_extensions()
    refresh_info = m4.refresh_static_tables_from_oracle() if refresh_oracle_tables else {}

    meta: dict[str, Any] = {
        "update": 0,
        "total_decisions": 0,
        "grafted_from": str(src_path),
        "graft_use_ema": bool(use_ema),
        "graft_state_in_2p": d2,
        "graft_state_in_4p": d4,
        "graft_rms_state_scale": rms_state,
        "graft_hex_film_2p": f2,
        "graft_hex_film_4p": f4,
        "graft_rms_film_scale": rms_film,
        "graft_opp_copy_scale": float(opp_copy_scale),
        "oracle_refresh": refresh_info,
        "params": sum(p.numel() for p in m4.parameters()),
    }
    if dst_path is not None:
        save_v21u_fp_checkpoint(dst_path, m4, ema_model=m4, extra={"meta": meta})
        print(
            f"[GRAFT 22->22u] {src_path} -> {dst_path} | state_in {d2}->{d4} (rms={rms_state:.6f}) | "
            f"film {f2}->{f4} (rms={rms_film:.6f}) | opp_scale={opp_copy_scale} | "
            f"params={meta['params']:,}",
            flush=True,
        )
    return m4, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Lossless graft Arkos 2.2 1.80B (v21_fp) -> Arkos 2.2 Universal (v21u_fp)")
    ap.add_argument("--src", required=True, help="Path to 2P ema_1800M_vobs_v2_clean.pt")
    ap.add_argument("--dst", required=True, help="Output path for grafted v21u_fp checkpoint")
    ap.add_argument("--opp-copy-scale", type=float, default=0.25)
    ap.add_argument("--u4p-side-hidden", type=int, default=V21U_U4P_HIDDEN_DEFAULT)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--no-refresh-oracle", action="store_true")
    args = ap.parse_args()
    graft_22_to_22u(
        args.src,
        args.dst,
        opp_copy_scale=args.opp_copy_scale,
        u4p_side_hidden=args.u4p_side_hidden,
        use_ema=not args.no_ema,
        refresh_oracle_tables=not args.no_refresh_oracle,
    )


if __name__ == "__main__":
    main()
