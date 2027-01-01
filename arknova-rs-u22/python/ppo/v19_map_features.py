"""Arkos 2.0 `v19` 17-Family Decoupled Map Feature Layer.

Keeps the Rust->PyTorch wire tensor schema 100% bit-exact with `v18` (zero overhead,
full cross-version H2H compatibility with all `Arkos 1.8` models & `MacroSearch v4.3`,
0.00e+00 Frozen Oracle Parity), while replacing isolated 25-dim map one-hot IDs inside
`Arkos 2.0 / M5` networks with a shared 35-dim per-seat representation indexed directly
by `maps_bid`:
  - [0..17]  : 17-family one-hot (`plan1` == `plan1a`, ..., `plan8` == `plan8a`)
  - [17]     : `is_alt_side` (`1.0` for `plan1a..8a`, `0.0` otherwise)
  - [18..35] : 17 orthogonal cross-map shared mechanic multi-hot flags
"""
from __future__ import annotations

import json
import numpy as np
import torch

import arknova_rs
from arknova.rl import encode


V19_FAMILY_COUNT = 17
V19_MECHANIC_BITS = 17
V19_MAP_FEAT_DIM = V19_FAMILY_COUNT + 1 + V19_MECHANIC_BITS  # 35 dims per seat


def load_rust_v19_descriptors() -> dict:
    return json.loads(arknova_rs.v19_map_descriptors())


def build_v19_board_table(max_seats: int = 2) -> tuple[torch.Tensor, int]:
    """Build `[N_BOARDS, 35]` float32 descriptor table aligned to `encode.board_table()` IDs.

    Returns `(table, map_onehot_offset)` for the requested `max_seats` (`2` or `4`).
    Row 0 is strictly all zeros (inactive seat padding when `maps_bid == 0`).
    """
    desc = load_rust_v19_descriptors()
    assert int(desc["family_count"]) == V19_FAMILY_COUNT
    assert int(desc["mechanic_bits_count"]) == V19_MECHANIC_BITS
    n_boards = int(encode.board_table().shape[0])
    table = np.zeros((n_boards, V19_MAP_FEAT_DIM), dtype=np.float32)

    for entry in desc["maps"]:
        bid = int(entry["oracle_board_id"])
        fid = int(entry["family_id"])
        alt = 1.0 if entry["is_alt_side"] else 0.0
        mbits = int(entry["mechanic_bits"])
        assert 0 <= bid < n_boards, f"board_id {bid} out of range [0, {n_boards})"
        assert 0 <= fid < V19_FAMILY_COUNT
        # Verify alignment with Frozen Oracle encode.board_id(name, marine=True)
        oracle_bid = int(encode.board_id(entry["name"], marine=True))
        assert bid == oracle_bid, f"v19 board_id mismatch for {entry['name']}: rs={bid} != py={oracle_bid}"
        row = np.zeros(V19_MAP_FEAT_DIM, dtype=np.float32)
        row[fid] = 1.0
        row[V19_FAMILY_COUNT] = alt
        for b in range(V19_MECHANIC_BITS):
            if (mbits >> b) & 1:
                row[V19_FAMILY_COUNT + 1 + b] = 1.0
        table[bid] = row
        # Also populate non-marine board_id slot identically for Base-game maps (1..25)
        non_marine_bid = int(encode.board_id(entry["name"], marine=False))
        if 0 <= non_marine_bid < n_boards and non_marine_bid != bid:
            table[non_marine_bid] = row

    off_2p = int(desc["map_onehot_scalar_offset_2p"])
    ms = int(max_seats)
    if ms not in (2, 4):
        raise ValueError(f"Unsupported max_seats={ms} for v19_map_features (expected 2 or 4)")
    # Layout before map one-hot: player_scalars(S*101) + active(S) + global(5) + end_by(S) + shared(86)
    map_onehot_off = off_2p + (ms - 2) * (int(encode._PLAYER_SCALAR_WIDTH) + 2)
    return torch.from_numpy(table), map_onehot_off


def build_v19_scalar_mask(total_scalars: int, max_seats: int, map_onehot_offset: int) -> torch.Tensor:
    """Return `[total_scalars]` float32 mask with 0.0 over the isolated `max_seats * 25` map one-hot slice."""
    mask = torch.ones(total_scalars, dtype=torch.float32)
    span = max_seats * len(encode.MARINE_MAP_NAMES)
    assert map_onehot_offset + span <= total_scalars, (
        f"map_onehot slice [{map_onehot_offset}:{map_onehot_offset+span}] exceeds total_scalars={total_scalars}"
    )
    mask[map_onehot_offset : map_onehot_offset + span] = 0.0
    return mask
