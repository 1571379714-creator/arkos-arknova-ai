"""Canonical schema, zero-leakage/Holdout validators, binary pack/unpack, and NumPy forward reference
for Arkos-H2 (`pkg/heuristicv2/valuenet.go` & `priors.go`).

Bit-for-bit aligned with:
  - `f:\\ark nova ai\\A22_EXPORT_SPEC_FOR_H2.md` (§2, §4, §5, Appendix A.1 & A.2)
  - `web-18793/go-backend/pkg/heuristicv2/{types,canonical,valuenet,priors}.go`

Pure CPU only — never imports or touches CUDA/ROCm GPU devices.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

# Hard pure-CPU guard before any downstream library import
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "0")

import numpy as np

# ---------------------------------------------------------------------------
# Core Dimensions & Canonical Constants (types.go / Appendix A)
# ---------------------------------------------------------------------------

NUM_CARDS = 299          # Valid card indices: 1..299 (0 = unknown/mean-card slot)
NUM_CARD_SLOTS = 300     # Embedding table rows: 0..299
NUM_BASE_REPRINTS = 18
CARD_ID_UNKNOWN = 0
CARD_ID_PAD = 65535

NUM_MAPS = 25
NUM_MAP_FAMILIES = 17
NUM_ACTIONS = 5
NUM_ACTION_VARIANTS = 20
NUM_VARIANT_SLOTS = 25

PHI_SCALAR_DIM = 120
VALUE_NET_INPUT_DIM = 168  # 120 + 10 + 6 + 16 + 16
VALUE_NET_HIDDEN1 = 96
VALUE_NET_HIDDEN2 = 48
VALUE_NET_OUTPUT_DIM = 2

MAX_HAND_SLOTS = 12
MAX_ZOO_SLOTS = 32
MAX_DISPLAY_SLOTS = 6
MAX_PROJ_OBJ_SLOTS = 10

E_VARIANT_DIM = 2
E_MAP_DIM = 6
E_CARD_DIM = 8

PHI_IDX_UNKNOWN_DRAW_CNT = 32
PHI_IDX_KNOWN_PLAYABLE = 91
PHI_IDX_KNOWN_HOUSED = 92
PHI_IDX_OPP_PRI_VP_DIFF = 95

DEFAULT_WIN_SCALE_VP = 20.0
DEFAULT_LAMBDA_MARGIN = 0.20
MAX_R_HEX_VP = 2.5
MAX_R_SEL_VP = 1.2
RMS_NORM_EPS = 1e-5  # Exact Appendix A.1 & valuenet.go:25

# Frame types (Tower-Property regimes)
FRAME_POST_ACTION = 0
FRAME_SETUP_KEEP = 1
FRAME_ACTIVE_TURN = 2

# 9-bit compound ModeMask matching A22_EXPORT_SPEC Appendix A.1 & pkg/heuristicv2/types.go:71-85
# Peaceful games require BOTH their base mode bit AND MODE_BIT_PEACEFUL (0x100),
# ensuring Phase A (0x001) strictly excludes Peaceful games to H2-Mech.
MODE_2P_MARINE_DRAFT = 1 << 0    # 0x001
MODE_2P_MARINE_NODRAFT = 1 << 1  # 0x002
MODE_2P_BASE = 1 << 2            # 0x004
MODE_3P_MARINE_DRAFT = 1 << 3    # 0x008
MODE_3P_MARINE_NODRAFT = 1 << 4  # 0x010
MODE_3P_BASE = 1 << 5            # 0x020
MODE_4P_MARINE_DRAFT = 1 << 6    # 0x040
MODE_4P_BASE_OR_NODRAFT = 1 << 7 # 0x080
MODE_BIT_PEACEFUL = 1 << 8       # 0x100 (compound modifier)

MODE_MASK_BOOTSTRAP = 0x000
MODE_MASK_PHASE_A = 0x001        # 1.80B: 2P Marine+Draft Standard ONLY
MODE_MASK_ALL_PHASE_B = 0x1FF    # 2.2 Universal: all 2P-4P Standard & Peaceful

# Binary wire constants locked to Appendix A.1 & A.2 + pkg/heuristicv2/{valuenet,priors}.go
WEIGHTS_MAGIC = b"H2WT0001"
WEIGHTS_FORMAT_VER = 1
WEIGHTS_HEADER_SIZE = 256
WEIGHTS_PAYLOAD_SIZE = 27960
WEIGHTS_BINARY_SIZE = WEIGHTS_HEADER_SIZE + WEIGHTS_PAYLOAD_SIZE  # 28,216 bytes

PRIORS_MAGIC = b"H2PR0001"
PRIORS_FORMAT_VER = 1
PRIORS_HEADER_SIZE = 128
PRIORS_RESERVED_SIZE = 316
PRIORS_PAYLOAD_SIZE = 7200 + 288 + 2000 + 400 + 80 + 1200 + 576 + PRIORS_RESERVED_SIZE  # 12,060 bytes
PRIORS_BINARY_SIZE = PRIORS_HEADER_SIZE + PRIORS_PAYLOAD_SIZE  # 12,188 bytes

NUM_TEMPO_MODES = 6    # [2P_Mar, 2P_Base, 3P_Mar, 3P_Base, 4P_Mar, 4P_Base]
NUM_TEMPO_BUCKETS = 8  # [0..4, 5..9, 10..14, 15..19, 20..24, 25..29, 30..35, 36+]
TEMPO_BUCKET_EDGES: tuple[int, ...] = (0, 5, 10, 15, 20, 25, 30, 36, 999)

# Canonical tables matching Rust ids.rs / data.rs & Go canonical.go
BASE_REPRINT_IDS_18: tuple[str, ...] = (
    "001", "003", "005", "008", "009", "010",
    "011", "101", "102", "131", "207", "208",
    "225", "226", "227", "250", "261", "262",
)

MAP_RUST_NAMES_25: tuple[str, ...] = (
    "map0", "plana",
    "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
    "plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
    "plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
)

MAP_GO_NAMES_25: tuple[str, ...] = (
    "0", "A",
    "1a", "2a", "3a", "4a", "5a", "6a", "7a", "8a",
    "1", "2", "3", "4", "5", "6", "7", "8",
    "T1", "9", "10", "11", "12", "13", "14",
)

ACTION_NAMES_5: tuple[str, ...] = ("animals", "build", "cards", "association", "sponsors")

VARIANT_NAMES_20: tuple[str, ...] = tuple(
    f"{act}_{v}" for act in ACTION_NAMES_5 for v in range(1, 5)
)

# Sacred Holdout & Clean Seed Guards (AGENTS.md §2.4 & A22_EXPORT_SPEC_FOR_H2.md §1)
SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)
LEGACY_22_MAX_SEED = 20399999
RESERVED_DEV_SEED_RANGE = (20475000, 20479999)
CLEAN_EXPORT_SEED_RANGE = (20450000, 20499999)

FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "v_world",
    "priv_",
    "deck_order",
    "opp_hand",
    "opp_final",
)

REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "phi_v2_scalars",
    "map_id",
    "variant_ids",
    "hand_cids",
    "hand_playable",
    "hand_housed",
    "zoo_cids",
    "disp_cids",
    "disp_weights",
    "proj_obj_cids",
    "proj_obj_weights",
    "v_obs_win",
    "v_obs_mgn",
    "mc_win",
    "mc_mgn",
    "is_on_trajectory",
    "frame_type",
    "root_group_id",
    "phase_bucket",
    "deal_seed",
    "n_players",
    "ruleset",
    "peaceful",
)


def mode_bit_for(n_players: int, is_marine: bool, is_draft: bool, is_peaceful: bool) -> int:
    """Exact replica of pkg/heuristicv2/canonical.go:ModeBitForState.

    Returns 0 for 1P solo or invalid player count (never matches any ModeMask).
    Peaceful returns (base_bit | MODE_BIT_PEACEFUL) so `(mask & req) == req` strictly
    gates Peaceful out of Phase A (0x001).
    """
    if n_players < 2 or n_players > 4:
        return 0
    eff_draft = bool(is_marine and is_draft)
    if n_players == 2:
        if not is_marine:
            base = MODE_2P_BASE
        elif eff_draft:
            base = MODE_2P_MARINE_DRAFT
        else:
            base = MODE_2P_MARINE_NODRAFT
    elif n_players == 3:
        if not is_marine:
            base = MODE_3P_BASE
        elif eff_draft:
            base = MODE_3P_MARINE_DRAFT
        else:
            base = MODE_3P_MARINE_NODRAFT
    else:
        if is_marine and eff_draft:
            base = MODE_4P_MARINE_DRAFT
        else:
            base = MODE_4P_BASE_OR_NODRAFT
    if is_peaceful:
        return base | MODE_BIT_PEACEFUL
    return base


def mode_mask_supports(mask: int, n_players: int, is_marine: bool, is_draft: bool, is_peaceful: bool) -> bool:
    req = mode_bit_for(n_players, is_marine, is_draft, is_peaceful)
    if req == 0 or mask == 0:
        return False
    return (mask & req) == req


def turn_bucket_for(turns_taken: int) -> int:
    """Exact replica of pkg/heuristicv2/priors.go:TurnBucketFor."""
    if turns_taken < 5:
        return 0
    if turns_taken < 10:
        return 1
    if turns_taken < 15:
        return 2
    if turns_taken < 20:
        return 3
    if turns_taken < 25:
        return 4
    if turns_taken < 30:
        return 5
    if turns_taken < 36:
        return 6
    return 7


def tempo_mode_index(n_players: int, is_marine: bool) -> int:
    """Exact replica of pkg/heuristicv2/priors.go:TempoFor mode indexing."""
    if n_players <= 2:
        return 0 if is_marine else 1
    if n_players == 3:
        return 2 if is_marine else 3
    return 4 if is_marine else 5


def load_canonical_card_ids(reference_json: Path | None = None) -> tuple[list[str], dict[str, int]]:
    """Build exact 299-card ordering matching Rust data.rs & Go canonical.go:
    sorted(base 235) + sorted(marine \\ base 61) + ['281', '282', '561'].
    """
    if reference_json is None:
        here = Path(__file__).resolve()
        candidate = here.parents[2] / "web-18793" / "go-backend" / "internal" / "game" / "data" / "reference.json"
        if candidate.is_file():
            reference_json = candidate
    if reference_json is None or not reference_json.is_file():
        raise FileNotFoundError(f"reference.json not found for canonical 299-card ordering: {reference_json}")

    data = json.loads(reference_json.read_text(encoding="utf-8"))
    base_ids = sorted({str(c["id"]) for c in data["cards"] if c.get("set") == "base"})
    base_set = set(base_ids)
    mar_extra = sorted({str(c["id"]) for c in data["cards"] if c.get("set") == "marine" and str(c["id"]) not in base_set})
    ordered = base_ids + mar_extra + ["281", "282", "561"]
    if len(ordered) != NUM_CARDS:
        raise ValueError(f"Expected {NUM_CARDS} canonical cards, got {len(ordered)}")
    return ordered, {cid: idx + 1 for idx, cid in enumerate(ordered)}


# ---------------------------------------------------------------------------
# Strict Fail-Closed Dataset Validator (A22_EXPORT_SPEC_FOR_H2.md §5)
# ---------------------------------------------------------------------------

def assert_clean_seeds(seeds: np.ndarray, expected_range: tuple[int, int] | None = None) -> None:
    arr = np.asarray(seeds, dtype=np.int64)
    if arr.size == 0:
        raise ValueError("Empty deal_seed array")
    lo_s, hi_s = int(arr.min()), int(arr.max())
    for hlo, hhi in SACRED_HOLDOUT_RANGES:
        if np.any((arr >= hlo) & (arr <= hhi)):
            raise ValueError(f"SACRED HOLDOUT VIOLATION: deal_seed overlaps [{hlo}..{hhi}]!")
    if np.any(arr <= LEGACY_22_MAX_SEED):
        raise ValueError(f"SEED HYGIENE VIOLATION: found deal_seed <= {LEGACY_22_MAX_SEED} (min={lo_s})")
    if np.any((arr >= RESERVED_DEV_SEED_RANGE[0]) & (arr <= RESERVED_DEV_SEED_RANGE[1])):
        raise ValueError(f"SEED HYGIENE VIOLATION: deal_seed overlaps reserved Go Dev range {RESERVED_DEV_SEED_RANGE}")
    if np.any((arr < CLEAN_EXPORT_SEED_RANGE[0]) | (arr > CLEAN_EXPORT_SEED_RANGE[1])):
        raise ValueError(f"SEED HYGIENE VIOLATION: deal_seed [{lo_s}..{hi_s}] outside clean block {CLEAN_EXPORT_SEED_RANGE}")
    if expected_range is not None:
        elo, ehi = expected_range
        if lo_s < elo or hi_s > ehi:
            raise ValueError(f"deal_seed [{lo_s}..{hi_s}] outside expected sub-range [{elo}..{ehi}]")


def validate_npz_dataset(
    data: dict[str, np.ndarray],
    *,
    expected_seed_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of D1/D4 NPZ dataset enforcing A22_EXPORT_SPEC_FOR_H2.md §5."""
    for k in data.keys():
        kl = k.lower()
        for bad in FORBIDDEN_KEY_SUBSTRINGS:
            if bad in kl:
                raise ValueError(f"ZERO-LEAK VIOLATION: forbidden key {k!r} (matched {bad!r}) in dataset!")
    missing = [k for k in REQUIRED_NPZ_KEYS if k not in data]
    if missing:
        raise ValueError(f"Missing required D1/D4 NPZ keys: {missing}")

    sc = np.asarray(data["phi_v2_scalars"], dtype=np.float32)
    n = int(sc.shape[0])
    if sc.ndim != 2 or sc.shape[1] != PHI_SCALAR_DIM:
        raise ValueError(f"phi_v2_scalars shape mismatch: {sc.shape}, expected (N, {PHI_SCALAR_DIM})")
    if not np.all(np.isfinite(sc)):
        raise ValueError("phi_v2_scalars contains NaN or Inf")
    if float(np.max(np.abs(sc))) > 4.005:
        raise ValueError(f"phi_v2_scalars exceeds clamp [-4, 4]: max_abs={float(np.max(np.abs(sc)))}")

    shape_checks = {
        "map_id": (n,),
        "variant_ids": (n, NUM_ACTIONS),
        "hand_cids": (n, MAX_HAND_SLOTS),
        "hand_playable": (n, MAX_HAND_SLOTS),
        "hand_housed": (n, MAX_HAND_SLOTS),
        "zoo_cids": (n, MAX_ZOO_SLOTS),
        "disp_cids": (n, MAX_DISPLAY_SLOTS),
        "disp_weights": (n, MAX_DISPLAY_SLOTS),
        "proj_obj_cids": (n, MAX_PROJ_OBJ_SLOTS),
        "proj_obj_weights": (n, MAX_PROJ_OBJ_SLOTS),
        "v_obs_win": (n,),
        "v_obs_mgn": (n,),
        "mc_win": (n,),
        "mc_mgn": (n,),
        "is_on_trajectory": (n,),
        "frame_type": (n,),
        "root_group_id": (n,),
        "phase_bucket": (n,),
        "deal_seed": (n,),
        "n_players": (n,),
        "ruleset": (n,),
        "peaceful": (n,),
    }
    for k, exp_shape in shape_checks.items():
        if tuple(data[k].shape) != exp_shape:
            raise ValueError(f"Key {k!r} shape {data[k].shape} != expected {exp_shape}")

    assert_clean_seeds(data["deal_seed"], expected_range=expected_seed_range)

    # Check discrete bounds
    map_id = np.asarray(data["map_id"])
    if np.any(map_id >= NUM_MAPS):
        raise ValueError(f"map_id out of [0..24]: max={int(map_id.max())}")
    var_ids = np.asarray(data["variant_ids"])
    if np.any(var_ids > 4):
        raise ValueError(f"variant_ids out of [0..4]: max={int(var_ids.max())}")
    for ck in ("hand_cids", "zoo_cids", "disp_cids", "proj_obj_cids"):
        c_arr = np.asarray(data[ck])
        bad_c = (c_arr >= NUM_CARD_SLOTS) & (c_arr != CARD_ID_PAD)
        if np.any(bad_c):
            raise ValueError(f"{ck} has invalid card indices outside [0..299, 65535]")

    # Check v_obs finiteness & Tower-Property sibling mc=NaN contract (A-P0-4)
    v_win = np.asarray(data["v_obs_win"], dtype=np.float32)
    v_mgn = np.asarray(data["v_obs_mgn"], dtype=np.float32)
    mc_win = np.asarray(data["mc_win"], dtype=np.float32)
    mc_mgn = np.asarray(data["mc_mgn"], dtype=np.float32)
    on_traj = np.asarray(data["is_on_trajectory"], dtype=np.uint8)
    if not (np.all(np.isfinite(v_win)) and np.all(np.isfinite(v_mgn))):
        raise ValueError("v_obs_win / v_obs_mgn contains non-finite values")
    if not np.all(np.isin(on_traj, (0, 1))):
        raise ValueError("is_on_trajectory must be strictly {0, 1}")
    m_on = on_traj == 1
    m_sib = on_traj == 0
    if np.any(m_on) and not (np.all(np.isfinite(mc_win[m_on])) and np.all(np.isfinite(mc_mgn[m_on]))):
        raise ValueError("On-trajectory rows (is_on_trajectory==1) must have finite mc_win/mc_mgn")
    if np.any(m_sib) and not (np.all(np.isnan(mc_win[m_sib])) and np.all(np.isnan(mc_mgn[m_sib]))):
        raise ValueError("A-P0-4 VIOLATION: Unchosen sibling rows (is_on_trajectory==0) MUST have mc_win=NaN & mc_mgn=NaN!")

    # Assertion #7: 2P opp_extra [112:120] strictly 0.0
    n_pl = np.asarray(data["n_players"], dtype=np.uint8)
    m_2p = n_pl == 2
    if np.any(m_2p):
        max_extra = float(np.max(np.abs(sc[m_2p, 112:120])))
        if max_extra > 0.0:
            raise ValueError(f"2P opp_extra [112:120] must be strictly 0.0, got max={max_extra}")

    # Assertion #8: frame_type consistency + SetupKeep symmetry check
    ft = np.asarray(data["frame_type"], dtype=np.uint8)
    if not np.all(np.isin(ft, (0, 1, 2))):
        raise ValueError("frame_type must lie in {0, 1, 2}")
    m_sk = ft == FRAME_SETUP_KEEP
    if np.any(m_sk):
        if np.any(data["disp_cids"][m_sk] != CARD_ID_UNKNOWN):
            raise ValueError("SetupKeep (frame_type==1) rows must have disp_cids == 0 (masked display)")
        if np.any(np.abs(sc[m_sk, 14] - 1.0) > 1e-3) or np.any(np.abs(sc[m_sk, 15] - 1.0) > 1e-3):
            raise ValueError("SetupKeep (frame_type==1) rows must have is_active_turn=1.0 & is_setup_keep=1.0")
    m_pa = ft == FRAME_POST_ACTION
    if np.any(m_pa):
        if np.any(np.abs(sc[m_pa, 14]) > 1e-3) or np.any(np.abs(sc[m_pa, 15]) > 1e-3):
            raise ValueError("PostAction (frame_type==0) rows must have is_active_turn=0.0 & is_setup_keep=0.0")
    m_at = ft == FRAME_ACTIVE_TURN
    if np.any(m_at):
        if np.any(np.abs(sc[m_at, 14] - 1.0) > 1e-3) or np.any(np.abs(sc[m_at, 15]) > 1e-3):
            raise ValueError("ActiveTurn (frame_type==2) rows must have is_active_turn=1.0 & is_setup_keep=0.0")

    # Assertion #9: Hand mask self-consistency when < 12 cards
    hc = np.asarray(data["hand_cids"])
    hp = np.asarray(data["hand_playable"], dtype=np.float32)
    hh = np.asarray(data["hand_housed"], dtype=np.float32)
    n_non_pad = np.sum(hc != CARD_ID_PAD, axis=1)
    m_lt12 = n_non_pad < MAX_HAND_SLOTS
    if np.any(m_lt12):
        err_p = float(np.max(np.abs(sc[m_lt12, PHI_IDX_KNOWN_PLAYABLE] - np.clip(hp[m_lt12].sum(axis=1) / 5.0, -4.0, 4.0))))
        err_h = float(np.max(np.abs(sc[m_lt12, PHI_IDX_KNOWN_HOUSED] - np.clip(hh[m_lt12].sum(axis=1) / 5.0, -4.0, 4.0))))
        if err_p > 5e-3 or err_h > 5e-3:
            raise ValueError(f"Hand playability/housing mask mismatch: err_p={err_p:.4f}, err_h={err_h:.4f}")

    return {
        "n_rows": n,
        "n_on_trajectory": int(m_on.sum()),
        "n_siblings": int(m_sib.sum()),
        "frame_type_counts": {int(t): int((ft == t).sum()) for t in (0, 1, 2)},
        "player_counts": {int(p): int((n_pl == p).sum()) for p in (2, 3, 4) if np.any(n_pl == p)},
        "seed_min": int(data["deal_seed"].min()),
        "seed_max": int(data["deal_seed"].max()),
    }


# ---------------------------------------------------------------------------
# Binary Packing & Unpacking: weights_22.bin (exact 28,216 B, H2WT0001)
# Matches A22_EXPORT_SPEC Appendix A.1 & pkg/heuristicv2/valuenet.go
# ---------------------------------------------------------------------------

def quantize_per_col_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column Int8 quantization matching valuenet.go:dequantColTable*."""
    w = np.asarray(mat, dtype=np.float32)
    assert w.ndim == 2
    max_abs = np.max(np.abs(w), axis=0)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[None, :]), -127, 127).astype(np.int8)
    scales = np.where(max_abs > 1e-8, scales, 0.0).astype(np.float32)
    return q, scales


def quantize_per_row_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row Int8 quantization matching valuenet.go:ParseValueNet W1/W2."""
    w = np.asarray(mat, dtype=np.float32)
    assert w.ndim == 2
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    scales = np.where(max_abs > 1e-8, scales, 0.0).astype(np.float32)
    return q, scales


def pack_weights_22(
    *,
    mode_mask: int,
    params: dict[str, np.ndarray | float] | None,
    teacher_sha256_hex: str = "",
    provenance: str = "",
    prequant: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> bytes:
    """Pack exact 28,216-byte `weights_22.bin` matching Appendix A.1 & `pkg/heuristicv2/valuenet.go`.

    When `prequant` supplies `(q_int8, scales_f32)` for `"w1"` or `"w2"` (e.g., from exact GPTQ),
    those exact Int8 integers and per-row FP32 scales are written verbatim without re-quantization.
    """
    if mode_mask == MODE_MASK_BOOTSTRAP or params is None:
        payload = bytes(WEIGHTS_PAYLOAD_SIZE)
    else:
        parts: list[bytes] = []

        def _add_col_table(key: str, rows: int, cols: int) -> None:
            mat = np.asarray(params[key], dtype=np.float32)
            if mat.shape != (rows, cols):
                raise ValueError(f"{key} shape {mat.shape} != ({rows}, {cols})")
            if prequant is not None and key in prequant:
                q, sc = prequant[key]
                q = np.asarray(q, dtype=np.int8)
                sc = np.asarray(sc, dtype=np.float32)
            else:
                q, sc = quantize_per_col_int8(mat)
            parts.append(q.tobytes(order="C"))
            parts.append(sc.astype("<f4").tobytes(order="C"))

        _add_col_table("e_variant", NUM_VARIANT_SLOTS, E_VARIANT_DIM)
        _add_col_table("e_map", NUM_MAPS, E_MAP_DIM)
        _add_col_table("e_hand_disp", NUM_CARD_SLOTS, E_CARD_DIM)
        _add_col_table("e_zoo_proj", NUM_CARD_SLOTS, E_CARD_DIM)

        # Layer 1 (168->96): W1[96,168] int8 + s1[96] + b1[96] + g1[96]
        w1 = np.asarray(params["w1"], dtype=np.float32)
        b1 = np.asarray(params["b1"], dtype=np.float32)
        g1 = np.asarray(params["g1"], dtype=np.float32)
        assert w1.shape == (VALUE_NET_HIDDEN1, VALUE_NET_INPUT_DIM)
        assert b1.shape == (VALUE_NET_HIDDEN1,) and g1.shape == (VALUE_NET_HIDDEN1,)
        if prequant is not None and "w1" in prequant:
            q1, s1 = prequant["w1"]
            q1 = np.asarray(q1, dtype=np.int8)
            s1 = np.asarray(s1, dtype=np.float32)
        else:
            q1, s1 = quantize_per_row_int8(w1)
        parts.extend([
            q1.tobytes(order="C"),
            s1.astype("<f4").tobytes(order="C"),
            b1.astype("<f4").tobytes(order="C"),
            g1.astype("<f4").tobytes(order="C"),
        ])

        # Layer 2 (96->48): W2[48,96] int8 + s2[48] + b2[48] + g2[48]
        w2 = np.asarray(params["w2"], dtype=np.float32)
        b2 = np.asarray(params["b2"], dtype=np.float32)
        g2 = np.asarray(params["g2"], dtype=np.float32)
        assert w2.shape == (VALUE_NET_HIDDEN2, VALUE_NET_HIDDEN1)
        assert b2.shape == (VALUE_NET_HIDDEN2,) and g2.shape == (VALUE_NET_HIDDEN2,)
        if prequant is not None and "w2" in prequant:
            q2, s2 = prequant["w2"]
            q2 = np.asarray(q2, dtype=np.int8)
            s2 = np.asarray(s2, dtype=np.float32)
        else:
            q2, s2 = quantize_per_row_int8(w2)
        parts.extend([
            q2.tobytes(order="C"),
            s2.astype("<f4").tobytes(order="C"),
            b2.astype("<f4").tobytes(order="C"),
            g2.astype("<f4").tobytes(order="C"),
        ])

        # DualHead (48->2): W3[2,48] FP32 + b3[2] FP32 + vp_skip_w FP32 + mgn_skip_w FP32
        w3 = np.asarray(params["w3"], dtype=np.float32)
        b3 = np.asarray(params["b3"], dtype=np.float32)
        assert w3.shape == (VALUE_NET_OUTPUT_DIM, VALUE_NET_HIDDEN2)
        assert b3.shape == (VALUE_NET_OUTPUT_DIM,)
        vp_skip = max(0.0, float(params["vp_skip"]))
        mgn_skip = float(params["mgn_skip"])
        parts.extend([
            w3[0].astype("<f4").tobytes(order="C"),
            w3[1].astype("<f4").tobytes(order="C"),
            b3.astype("<f4").tobytes(order="C"),
            struct.pack("<ff", vp_skip, mgn_skip),
        ])

        payload = b"".join(parts)
        if len(payload) != WEIGHTS_PAYLOAD_SIZE:
            raise AssertionError(f"Internal payload size mismatch: {len(payload)} != {WEIGHTS_PAYLOAD_SIZE}")

    payload_sha = hashlib.sha256(payload).digest()
    teacher_sha = bytes.fromhex(teacher_sha256_hex) if teacher_sha256_hex else bytes(32)
    if len(teacher_sha) != 32:
        raise ValueError(f"teacher_sha256_hex must decode to 32 bytes, got {len(teacher_sha)}")
    prov_bytes = provenance.encode("utf-8")[:160].ljust(160, b"\x00")

    header = bytearray(WEIGHTS_HEADER_SIZE)
    header[0:8] = WEIGHTS_MAGIC
    struct.pack_into(
        "<IIIIII",
        header,
        8,
        WEIGHTS_FORMAT_VER,
        int(mode_mask),
        PHI_SCALAR_DIM,
        VALUE_NET_INPUT_DIM,
        VALUE_NET_HIDDEN1,
        VALUE_NET_HIDDEN2,
    )
    header[32:64] = payload_sha
    header[64:96] = teacher_sha
    header[96:256] = prov_bytes

    blob = bytes(header) + payload
    assert len(blob) == WEIGHTS_BINARY_SIZE
    return blob


def unpack_weights_22(raw: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray | float]]:
    """Parse, SHA256-verify, and dequantize `weights_22.bin` identically to Go `ParseValueNet`."""
    if len(raw) != WEIGHTS_BINARY_SIZE:
        raise ValueError(f"weights_22.bin size {len(raw)} != {WEIGHTS_BINARY_SIZE}")
    if raw[0:8] != WEIGHTS_MAGIC:
        raise ValueError(f"weights_22.bin bad magic {raw[0:8]!r}, want {WEIGHTS_MAGIC!r}")

    fmt_ver, mode_mask, sc_dim, in_dim, h1_dim, h2_dim = struct.unpack_from("<IIIIII", raw, 8)
    if fmt_ver != WEIGHTS_FORMAT_VER:
        raise ValueError(f"Unsupported weights format version {fmt_ver}")
    if (sc_dim, in_dim, h1_dim, h2_dim) != (
        PHI_SCALAR_DIM, VALUE_NET_INPUT_DIM, VALUE_NET_HIDDEN1, VALUE_NET_HIDDEN2
    ):
        raise ValueError(f"weights dims mismatch: {(sc_dim, in_dim, h1_dim, h2_dim)}")

    payload_sha = raw[32:64]
    teacher_sha = raw[64:96]
    prov = raw[96:256].rstrip(b"\x00 ").decode("utf-8", errors="replace")

    payload = raw[WEIGHTS_HEADER_SIZE:]
    if hashlib.sha256(payload).digest() != payload_sha:
        raise ValueError("weights_22.bin payload SHA256 verification failed!")

    header = {
        "format_version": fmt_ver,
        "mode_mask": mode_mask,
        "scalar_dim": sc_dim,
        "input_dim": in_dim,
        "hidden1": h1_dim,
        "hidden2": h2_dim,
        "payload_sha256": payload_sha.hex(),
        "teacher_sha256": teacher_sha.hex(),
        "provenance": prov,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if mode_mask == 0:
        return header, {}

    off = 0

    def _read_col_table(rows: int, cols: int) -> np.ndarray:
        nonlocal off
        q = np.frombuffer(payload, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols)
        off += rows * cols
        sc = np.frombuffer(payload, dtype="<f4", count=cols, offset=off)
        off += cols * 4
        return (q.astype(np.float32) * sc[None, :]).astype(np.float32)

    def _read_f32(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(payload, dtype="<f4", count=count, offset=off).copy()
        off += count * 4
        return arr

    e_variant = _read_col_table(NUM_VARIANT_SLOTS, E_VARIANT_DIM)
    e_map = _read_col_table(NUM_MAPS, E_MAP_DIM)
    e_hand_disp = _read_col_table(NUM_CARD_SLOTS, E_CARD_DIM)
    e_zoo_proj = _read_col_table(NUM_CARD_SLOTS, E_CARD_DIM)

    q1 = np.frombuffer(payload, dtype=np.int8, count=VALUE_NET_HIDDEN1 * VALUE_NET_INPUT_DIM, offset=off).reshape(
        VALUE_NET_HIDDEN1, VALUE_NET_INPUT_DIM
    )
    off += VALUE_NET_HIDDEN1 * VALUE_NET_INPUT_DIM
    s1 = _read_f32(VALUE_NET_HIDDEN1)
    b1 = _read_f32(VALUE_NET_HIDDEN1)
    g1 = _read_f32(VALUE_NET_HIDDEN1)
    w1 = (q1.astype(np.float32) * s1[:, None]).astype(np.float32)

    q2 = np.frombuffer(payload, dtype=np.int8, count=VALUE_NET_HIDDEN2 * VALUE_NET_HIDDEN1, offset=off).reshape(
        VALUE_NET_HIDDEN2, VALUE_NET_HIDDEN1
    )
    off += VALUE_NET_HIDDEN2 * VALUE_NET_HIDDEN1
    s2 = _read_f32(VALUE_NET_HIDDEN2)
    b2 = _read_f32(VALUE_NET_HIDDEN2)
    g2 = _read_f32(VALUE_NET_HIDDEN2)
    w2 = (q2.astype(np.float32) * s2[:, None]).astype(np.float32)

    w3_0 = _read_f32(VALUE_NET_HIDDEN2)
    w3_1 = _read_f32(VALUE_NET_HIDDEN2)
    w3 = np.stack([w3_0, w3_1], axis=0)
    b3 = _read_f32(VALUE_NET_OUTPUT_DIM)
    vp_skip, mgn_skip = struct.unpack_from("<ff", payload, off)
    off += 8
    assert off == WEIGHTS_PAYLOAD_SIZE

    return header, {
        "e_variant": e_variant,
        "e_map": e_map,
        "e_hand_disp": e_hand_disp,
        "e_zoo_proj": e_zoo_proj,
        "w1": w1,
        "b1": b1,
        "g1": g1,
        "w2": w2,
        "b2": b2,
        "g2": g2,
        "w3": w3,
        "b3": b3,
        "vp_skip": float(vp_skip),
        "mgn_skip": float(mgn_skip),
    }


def eval_weights_numpy(
    header: dict[str, Any],
    params: dict[str, np.ndarray | float],
    batch: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy FP32 forward pass matching Appendix A.1 & `pkg/heuristicv2/valuenet.go:Eval`."""
    sc = np.asarray(batch["phi_v2_scalars"], dtype=np.float32)
    n = int(sc.shape[0])
    if header.get("mode_mask", 0) == 0 or not params:
        z = np.zeros((n,), dtype=np.float32)
        return z, z, z

    x = np.zeros((n, VALUE_NET_INPUT_DIM), dtype=np.float32)
    x[:, :PHI_SCALAR_DIM] = sc

    # [120..130): E_variant
    var_ids = np.clip(np.asarray(batch["variant_ids"], dtype=np.int64), 0, 4)
    e_var = np.asarray(params["e_variant"], dtype=np.float32)
    for a in range(NUM_ACTIONS):
        x[:, 120 + a * 2 : 120 + (a + 1) * 2] = e_var[a * 5 + var_ids[:, a]]

    # [130..136): E_map
    raw_mid = np.asarray(batch["map_id"], dtype=np.int64)
    map_id = np.where(raw_mid < NUM_MAPS, raw_mid, 0)
    e_map = np.asarray(params["e_map"], dtype=np.float32)
    x[:, 130:136] = e_map[map_id]

    e_hd = np.asarray(params["e_hand_disp"], dtype=np.float32)
    e_zp = np.asarray(params["e_zoo_proj"], dtype=np.float32)

    def _pool(cids: np.ndarray, table: np.ndarray, scale: float, weights: np.ndarray | None = None) -> np.ndarray:
        c = np.asarray(cids, dtype=np.int64)
        valid = c != CARD_ID_PAD
        safe_c = np.where(valid & (c < NUM_CARD_SLOTS), c, CARD_ID_UNKNOWN)
        emb = table[safe_c]  # [N, L, 8]
        if weights is None:
            w = valid.astype(np.float32)[..., None]
        else:
            w = (valid.astype(np.float32) * np.asarray(weights, dtype=np.float32))[..., None]
        return (emb * w).sum(axis=1, dtype=np.float32) * np.float32(scale)

    x[:, 136:144] = _pool(batch["hand_cids"], e_hd, 0.25)
    x[:, 144:152] = _pool(batch["disp_cids"], e_hd, 0.25, batch["disp_weights"])
    x[:, 152:160] = _pool(batch["zoo_cids"], e_zp, 0.125)
    x[:, 160:168] = _pool(batch["proj_obj_cids"], e_zp, 0.25, batch["proj_obj_weights"])

    def _hard_swish(z: np.ndarray) -> np.ndarray:
        return z * np.clip(z + np.float32(3.0), np.float32(0.0), np.float32(6.0)) * np.float32(1.0 / 6.0)

    def _rms_norm(u: np.ndarray, g: np.ndarray) -> np.ndarray:
        sq = np.sum(u * u, axis=-1, keepdims=True, dtype=np.float32)
        inv = (1.0 / np.sqrt(sq.astype(np.float64) * (1.0 / float(u.shape[-1])) + RMS_NORM_EPS)).astype(np.float32)
        return u * inv * g[None, :]

    h1 = _hard_swish(
        _rms_norm(
            x @ np.asarray(params["w1"], dtype=np.float32).T + np.asarray(params["b1"], dtype=np.float32)[None, :],
            np.asarray(params["g1"], dtype=np.float32),
        )
    )
    h2 = _hard_swish(
        _rms_norm(
            h1 @ np.asarray(params["w2"], dtype=np.float32).T + np.asarray(params["b2"], dtype=np.float32)[None, :],
            np.asarray(params["g2"], dtype=np.float32),
        )
    )

    w3 = np.asarray(params["w3"], dtype=np.float32)
    b3 = np.asarray(params["b3"], dtype=np.float32)
    raw = h2 @ w3.T + b3[None, :]
    raw_win = raw[:, 0]
    raw_mgn_scaled = raw[:, 1]

    vp_lead = sc[:, PHI_IDX_OPP_PRI_VP_DIFF] * np.float32(50.0)
    vp_skip_pos = np.float32(max(0.0, float(params["vp_skip"])))
    mgn_skip = np.float32(params["mgn_skip"])

    win = (raw_win + vp_skip_pos * np.tanh((vp_lead * np.float32(0.05)).astype(np.float64)).astype(np.float32)).astype(np.float32)
    margin = (np.float32(20.0) * raw_mgn_scaled + mgn_skip * vp_lead).astype(np.float32)
    v_kernel = (np.float32(DEFAULT_WIN_SCALE_VP) * win + np.float32(DEFAULT_LAMBDA_MARGIN) * margin).astype(np.float32)
    return win, margin, v_kernel


# ---------------------------------------------------------------------------
# Binary Packing & Unpacking: priors_22.bin (exact 12,188 B, H2PR0001)
# Matches A22_EXPORT_SPEC Appendix A.2 & pkg/heuristicv2/priors.go
# ---------------------------------------------------------------------------

# Fixed-point scales from human units -> wire int16 (inverse of priors.go:322-411)
_T1_CARD_SCALES_12 = np.array(
    [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 50.0, 25.0, 1000.0, 1000.0, 1000.0, 50.0],
    dtype=np.float64,
)
_T1_REPRINT_SCALES_8 = _T1_CARD_SCALES_12[:8]
_T2_ENTRY_SCALES_2 = np.array([1000.0, 50.0], dtype=np.float64)
_T3_MAP_SCALES_24 = np.array(
    [1000.0] * 5         # first_upg[5]
    + [1000.0] * 5       # second_upg[5]
    + [25.0] * 3         # med_upg_turns[3] (/40 * 1000)
    + [25.0] * 2         # worker_turns[2] (/40 * 1000)
    + [1000.0]           # full_cover_rate
    + [25.0] * 3         # turns_{2p,3p,4p} (/40 * 1000)
    + [20.0] * 3         # win_vp_{2p,3p,4p} (/50 * 1000)
    + [100.0] * 2,       # breaks_{2p,mp} (/10 * 1000)
    dtype=np.float64,
)


def _quant_i16(arr: np.ndarray, scales: np.ndarray | float) -> np.ndarray:
    return np.clip(np.rint(np.asarray(arr, dtype=np.float64) * scales), -32767, 32767).astype("<i2")


def pack_priors_22(
    *,
    mode_mask: int,
    tables: dict[str, np.ndarray] | None,
    teacher_sha256_hex: str = "",
    provenance: str = "",
) -> bytes:
    """Pack exact 12,188-byte `priors_22.bin` matching Appendix A.2 & `pkg/heuristicv2/priors.go`."""
    if mode_mask == MODE_MASK_BOOTSTRAP or tables is None:
        payload = bytes(PRIORS_PAYLOAD_SIZE)
    else:
        parts: list[bytes] = []

        # 1. T1_cards: int16[300][12] = 7,200 B
        cards = np.asarray(tables["cards"], dtype=np.float64)
        if cards.shape != (NUM_CARD_SLOTS, 12):
            raise ValueError(f"cards shape {cards.shape} != ({NUM_CARD_SLOTS}, 12)")
        parts.append(_quant_i16(cards, _T1_CARD_SCALES_12[None, :]).tobytes(order="C"))

        # 2. T1_base_reprints: int16[18][8] = 288 B
        reprints = np.asarray(tables["base_reprints"], dtype=np.float64)
        if reprints.shape != (NUM_BASE_REPRINTS, 8):
            raise ValueError(f"base_reprints shape {reprints.shape} != ({NUM_BASE_REPRINTS}, 8)")
        parts.append(_quant_i16(reprints, _T1_REPRINT_SCALES_8[None, :]).tobytes(order="C"))

        # 3. T2_draft_20x25: int16[20][25][2] = 2,000 B
        draft_vm = np.asarray(tables["draft_map_val"], dtype=np.float64)
        if draft_vm.shape != (NUM_ACTION_VARIANTS, NUM_MAPS, 2):
            raise ValueError(f"draft_map_val shape {draft_vm.shape} != ({NUM_ACTION_VARIANTS}, {NUM_MAPS}, 2)")
        parts.append(_quant_i16(draft_vm, _T2_ENTRY_SCALES_2[None, None, :]).tobytes(order="C"))

        # 4. T2_pair_20x20: int8[20][20] scaled x500 = 400 B
        pair = np.asarray(tables["draft_pair_syn"], dtype=np.float64)
        if pair.shape != (NUM_ACTION_VARIANTS, NUM_ACTION_VARIANTS):
            raise ValueError(f"draft_pair_syn shape {pair.shape} != ({NUM_ACTION_VARIANTS}, {NUM_ACTION_VARIANTS})")
        pair_q = np.clip(np.rint(pair * 500.0), -127, 127).astype(np.int8)
        parts.append(pair_q.tobytes(order="C"))

        # 5. T2_mp_delta: int16[20][2] = 80 B
        mp_d = np.asarray(tables["draft_mp_delta"], dtype=np.float64)
        if mp_d.shape != (NUM_ACTION_VARIANTS, 2):
            raise ValueError(f"draft_mp_delta shape {mp_d.shape} != ({NUM_ACTION_VARIANTS}, 2)")
        parts.append(_quant_i16(mp_d, _T2_ENTRY_SCALES_2[None, :]).tobytes(order="C"))

        # 6. T3_maps_25: int16[25][24] = 1,200 B
        maps = np.asarray(tables["maps"], dtype=np.float64)
        if maps.shape != (NUM_MAPS, 24):
            raise ValueError(f"maps shape {maps.shape} != ({NUM_MAPS}, 24)")
        parts.append(_quant_i16(maps, _T3_MAP_SCALES_24[None, :]).tobytes(order="C"))

        # 7. T4_tempo_curves: int16[6][8][6] scaled x100 = 576 B
        tempo = np.asarray(tables["tempo"], dtype=np.float64)
        if tempo.shape != (NUM_TEMPO_MODES, NUM_TEMPO_BUCKETS, 6):
            raise ValueError(f"tempo shape {tempo.shape} != ({NUM_TEMPO_MODES}, {NUM_TEMPO_BUCKETS}, 6)")
        parts.append(_quant_i16(tempo, 100.0).tobytes(order="C"))

        # 8. Reserved: 316 zero bytes
        parts.append(bytes(PRIORS_RESERVED_SIZE))

        payload = b"".join(parts)
        if len(payload) != PRIORS_PAYLOAD_SIZE:
            raise AssertionError(f"priors payload mismatch: {len(payload)} != {PRIORS_PAYLOAD_SIZE}")

    payload_sha = hashlib.sha256(payload).digest()
    teacher_sha = bytes.fromhex(teacher_sha256_hex) if teacher_sha256_hex else bytes(32)
    if len(teacher_sha) != 32:
        raise ValueError("teacher_sha256_hex must decode to 32 bytes")
    prov_bytes = provenance.encode("utf-8")[:48].ljust(48, b"\x00")

    header = bytearray(PRIORS_HEADER_SIZE)
    header[0:8] = PRIORS_MAGIC
    struct.pack_into("<II", header, 8, PRIORS_FORMAT_VER, int(mode_mask))
    header[16:48] = payload_sha
    header[48:80] = teacher_sha
    header[80:128] = prov_bytes

    blob = bytes(header) + payload
    assert len(blob) == PRIORS_BINARY_SIZE
    return blob


def unpack_priors_22(raw: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Parse and SHA256-verify `priors_22.bin` identically to Go `ParsePriors` (12,188 B)."""
    if len(raw) != PRIORS_BINARY_SIZE:
        raise ValueError(f"priors_22.bin size {len(raw)} != {PRIORS_BINARY_SIZE}")
    if raw[0:8] != PRIORS_MAGIC:
        raise ValueError(f"priors_22.bin bad magic {raw[0:8]!r}, want {PRIORS_MAGIC!r}")
    fmt_ver, mode_mask = struct.unpack_from("<II", raw, 8)
    if fmt_ver != PRIORS_FORMAT_VER:
        raise ValueError(f"priors unsupported format version {fmt_ver}")

    payload_sha = raw[16:48]
    teacher_sha = raw[48:80]
    prov = raw[80:128].rstrip(b"\x00 ").decode("utf-8", errors="replace")
    payload = raw[PRIORS_HEADER_SIZE:]
    if hashlib.sha256(payload).digest() != payload_sha:
        raise ValueError("priors_22.bin payload SHA256 verification failed!")

    header = {
        "format_version": fmt_ver,
        "mode_mask": mode_mask,
        "payload_sha256": payload_sha.hex(),
        "teacher_sha256": teacher_sha.hex(),
        "provenance": prov,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if mode_mask == 0:
        return header, {}

    off = 0

    def _read_i16(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(payload, dtype="<i2", count=cnt, offset=off).reshape(shape).astype(np.float32)
        off += cnt * 2
        return arr

    cards = _read_i16((NUM_CARD_SLOTS, 12)) / _T1_CARD_SCALES_12.astype(np.float32)[None, :]
    base_reprints = _read_i16((NUM_BASE_REPRINTS, 8)) / _T1_REPRINT_SCALES_8.astype(np.float32)[None, :]
    draft_map_val = _read_i16((NUM_ACTION_VARIANTS, NUM_MAPS, 2)) / _T2_ENTRY_SCALES_2.astype(np.float32)[None, None, :]

    pair_q = np.frombuffer(payload, dtype=np.int8, count=NUM_ACTION_VARIANTS * NUM_ACTION_VARIANTS, offset=off).reshape(
        NUM_ACTION_VARIANTS, NUM_ACTION_VARIANTS
    )
    off += NUM_ACTION_VARIANTS * NUM_ACTION_VARIANTS
    draft_pair_syn = pair_q.astype(np.float32) * np.float32(1.0 / 500.0)

    draft_mp_delta = _read_i16((NUM_ACTION_VARIANTS, 2)) / _T2_ENTRY_SCALES_2.astype(np.float32)[None, :]
    maps = _read_i16((NUM_MAPS, 24)) / _T3_MAP_SCALES_24.astype(np.float32)[None, :]
    tempo = _read_i16((NUM_TEMPO_MODES, NUM_TEMPO_BUCKETS, 6)) * np.float32(1e-2)
    off += PRIORS_RESERVED_SIZE
    assert off == PRIORS_PAYLOAD_SIZE

    return header, {
        "cards": cards,
        "base_reprints": base_reprints,
        "draft_map_val": draft_map_val,
        "draft_pair_syn": draft_pair_syn,
        "draft_mp_delta": draft_mp_delta,
        "maps": maps,
        "tempo": tempo,
    }
