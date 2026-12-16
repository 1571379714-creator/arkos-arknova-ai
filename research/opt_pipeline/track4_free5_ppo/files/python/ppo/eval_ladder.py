"""Route 1 Same-Stage Historical Ladder Evaluator & Behavioral Health Audit (`N >= 100` paired deals).

Supports BOTH:
  1. Fast Pure-Rust `HeadToHeadRunner` (`need_value=False`, ~200 concurrent games):
     - `FastArkNovaPPONet` vs `v17` checkpoints (`ema_27M`, `ema_135M`, `ema_286M`, `model_405M`)
     - `FastArkNovaPPONet` vs `ArkNovaAZNet` (`step38_champ_v18_clean/best.pt`, `step39/best.pt`)
     - `FastArkNovaPPONet` vs `FastArkNovaPPONet` (single-variable ablation A/B!)
  2. Batched Oracle `v16` Bridge (exact `map0 + Marine + Draft + Promo` slice):
     - `FastArkNovaPPONet` (`v18_housing` bit-exact Python overlay!) vs `v16` checkpoints
       (`map0-rush/ema_{8,16,24,49,98,122}M.pt`, `spec_map0_v16`).

Guarantees all #11/#14 evaluation invariants:
  - Symmetric paired deals (`N >= 100` deals = `2N` games, both seats per deal).
  - Deal-clustered 95% CI, paired VP +/- SE, t, two-sided p.
  - Separate ledger `n_games == wins + losses + ties + failed + truncated`.
  - Official `engine.winners(state)` tie-break.
  - Full `audit_phase0` (enclosures 1..5, pavilions & share, kiosks, special, 5 upgrades incl.
    Sponsors II, animals, sponsors, projects, turns, VP, AND `greedy_share_cards`!).
  - Strictly `need_value=False` during pure policy eval (zero wasted value-trunk FLOPs).
  - Default dev seed `20261300` (NEVER touches reserved `@verifier` gate seeds `20261209` / `20261219`!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
DL_ROOT = Path("/mnt/c/Users/Administrator/Downloads")
RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))

if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))

import arknova_rs
from arknova import cards as an_cards, engine as an_engine
from arknova.rl import encode, env as rl_env, match as rl_match, model as oracle_model
from python.az.model_az import AZ_POL_KEYS, ArkNovaAZNet, az_to_tensors, load_az_checkpoint
from python.gpu_lock import gpu_heavy_lock
from python.ppo.model_ppo import (
    PACKED_ALL_KEYS,
    PACKED_POL_KEYS,
    UNPACKED_POL_KEYS,
    FastArkNovaPPONet,
    configure_rocm_sdpa,
    load_ppo_checkpoint,
)

configure_rocm_sdpa()

# Canonical Same-Stage Historical Benchmark Ladder (`2p + Marine + Draft + Promo + map0`)
LADDER_RUNGS: dict[str, dict[str, Any]] = {
    "8M": {
        "steps_m": 8.19,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_8M.pt"),
    },
    "16M": {
        "steps_m": 16.38,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_16M.pt"),
    },
    "24M": {
        "steps_m": 24.58,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_24M.pt"),
    },
    "27M": {
        "steps_m": 27.03,
        "kind": "v17",
        "path": str(DL_ROOT / "ema_27M.pt"),
    },
    "49M": {
        "steps_m": 49.15,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_49M.pt"),
    },
    "98M": {
        "steps_m": 98.30,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_98M.pt"),
    },
    "122M": {
        "steps_m": 122.88,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/py-5m-map0-rush-async-16x32x32-20261128/ema_122M.pt"),
    },
    "135M": {
        "steps_m": 135.17,
        "kind": "v17",
        "path": str(DL_ROOT / "ema_135M.pt"),
    },
    "146M": {
        "steps_m": 146.36,
        "kind": "v16",
        "path": str(ORACLE_ROOT / "experiments/spec_2p_marine_draft_20261119/map0/snapshots/final_ema_u1184_10002432.pt"),
    },
    "286M": {
        "steps_m": 286.72,
        "kind": "v17",
        "path": str(ORACLE_ROOT / "experiments/cloud_phase0_v17_20261203/ema_286M.pt"),
    },
    "405M": {
        "steps_m": 405.50,
        "kind": "v17",
        "path": str(DL_ROOT / "model_405M.pt"),
    },
    "step38_greedy": {
        "steps_m": 287.7,
        "kind": "az_v18",
        "path": str(RS_ROOT / "experiments/step38_champ_v18_clean/best.pt"),
    },
    "step39_gumbel": {
        "steps_m": 290.6,
        "kind": "az_v18",
        "path": str(RS_ROOT / "experiments/step39_champ_v18_mw4_long/best_gumbel.pt"),
    },
    "step40_gumbel": {
        "steps_m": 290.6,
        "kind": "az_v18",
        "path": str(RS_ROOT / "experiments/step40_champ_v18_strategic_kl/best_gumbel.pt"),
    },
}

_INT_KEYS = {
    "context", "sets", "packed_card_ids", "packed_slot_kind",
    "option_words", "option_cards", "option_slots", "option_packed_slots",
    "option_build_cat", "option_cell_ids", "counts", "owner", "maps_bid", "priv_sets",
}
_UNPACKED_VAL_KEYS = UNPACKED_POL_KEYS + ("priv_sets", "priv_positions", "priv_scalars")


class _PinnedTransferCache:
    """Reusable pinned host transfer staging buffers eliminating per-batch `cudaHostAlloc`/`cudaFreeHost`."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[str, torch.dtype], torch.Tensor] = {}

    def to_device(
        self, key: str, arr: Any, target_dtype: torch.dtype | None, device: torch.device, use_pin: bool
    ) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if target_dtype is not None and t.dtype != target_dtype:
            t = t.to(target_dtype)
        if device.type != "cuda":
            return t
        if not use_pin:
            return t.to(device, non_blocking=False)
        numel = int(t.numel())
        if numel == 0:
            return t.to(device)
        ck = (key, t.dtype)
        buf = self._bufs.get(ck)
        if buf is None or buf.numel() < numel:
            cap = max(numel, int((buf.numel() if buf is not None else 0) * 1.4))
            cap = ((cap + 4095) // 4096) * 4096
            buf = torch.empty((cap,), dtype=t.dtype, pin_memory=True)
            self._bufs[ck] = buf
        view = buf[:numel].view(t.shape)
        view.copy_(t)
        return view.to(device, non_blocking=True)


_PIN_CACHE = _PinnedTransferCache()


def _two_sided_p(t_stat: float) -> float:
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def load_any_model(
    path: str | Path, device: torch.device, *, use_ema: bool = True
) -> tuple[Any, str, Any | None]:
    """Auto-detect and load `FastArkNovaPPONet`, `ArkNovaAZNet`, or Oracle `v16`/`v17` checkpoint.

    Returns `(model, kind, oracle_encoder_or_None)` where `kind in {'ppo', 'az', 'v17', 'v16'}`.
    """
    p = Path(path)
    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    if "ppo_schema_version" in ckpt:
        net, _ = load_ppo_checkpoint(p, device, use_ema=use_ema)
        return net, "ppo", None
    if "az_version" in ckpt:
        net, _ = load_az_checkpoint(p, device, use_ema=use_ema)
        return net, "az", None
    ver = int(ckpt.get("version", 1))
    net, enc = rl_match.load(str(p), device)
    net.eval()
    return net, ("v17" if ver >= 17 else f"v{ver}"), enc


def _to_tensors_pol(batch: dict, device: torch.device, keys=UNPACKED_POL_KEYS) -> dict[str, torch.Tensor]:
    is_cuda = device.type == "cuda"
    use_pin = is_cuda and int(batch["scalars"].shape[0]) >= 64
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        if k not in batch:
            continue
        if k == "maps_dyn":
            target_dtype: torch.dtype | None = None
        elif k in _INT_KEYS:
            target_dtype = torch.int64
        else:
            target_dtype = torch.float32
        out[k] = _PIN_CACHE.to_device(k, batch[k], target_dtype, device, use_pin=use_pin)
    return out


def _forward_policy_only(
    model: Any,
    kind: str,
    batch: dict,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    """Strict `need_value=False` policy-only forward returning contiguous float32 logits `[M]`."""
    is_cuda = device.type == "cuda"
    if kind == "ppo":
        keys = PACKED_POL_KEYS if "packed_card_ids" in batch else UNPACKED_POL_KEYS
        tbatch = _to_tensors_pol(batch, device, keys=keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logp, _, _ = model.forward_act(tbatch, pack_len=pack_len, need_value=False)
        return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)
    if kind == "az":
        tbatch = az_to_tensors(batch, device, pin=(is_cuda and int(batch["scalars"].shape[0]) >= 64), keys=AZ_POL_KEYS)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            logits, _ = model.forward_search(tbatch, pack_len=pack_len, need_value=False)
        return np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
    # Oracle v17 PPO `Net`
    tbatch = oracle_model.to_tensors(
        batch,
        device,
        non_blocking=is_cuda,
        pin_memory=(is_cuda and int(batch["scalars"].shape[0]) >= 64),
        with_owner=False,
        keys=UNPACKED_POL_KEYS,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        logits, _, _, _ = model.forward_with_aux(
            tbatch, need_value=False, pack_len=pack_len, branchless_build=True
        )
    return np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)


def _assert_obs_value_ready(model: Any, kind: str, side: str) -> None:
    """Fail fast before running search if `--{a,b}-obs-value` is requested without fitted `obs_value_trunk`."""
    if kind == "ppo":
        if (
            not getattr(model, "use_obs_value", False)
            or getattr(model, "obs_value_trunk", None) is None
            or getattr(model, "obs_val_head", None) is None
            or getattr(model, "obs_mgn_head", None) is None
        ):
            raise ValueError(
                f"{side}_obs_value=True requested on FastArkNovaPPONet without obs_value_trunk "
                "(refusing silent fallback to privileged V_world!)"
            )
    elif kind == "az":
        if getattr(model, "obs_value_trunk", None) is None:
            raise ValueError(
                f"{side}_obs_value=True requested on ArkNovaAZNet without obs_value_trunk "
                "(refusing silent fallback to privileged V_world!)"
            )


def _forward_policy_value(
    model: Any,
    kind: str,
    batch: dict,
    pack_len: int,
    device: torch.device,
    use_bf16: bool,
    *,
    obs_only: bool = False,
    leaf_mgn_weight: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Combined policy + scalar leaf value forward for Gumbel K4 MCTS search (`sims > 0`).

    Uses exact Phase 4 scalar leaf blend `v_leaf = (1 - w) * clamp(v_win, -1, 1) + w * tanh(v_mgn / 20)`
    for `FastArkNovaPPONet` (single shared `_encode_state` pass for BOTH `V_world` and `V_obs`!).
    """
    is_cuda = device.type == "cuda"
    bs = int(batch["scalars"].shape[0])
    if kind == "ppo":
        if obs_only:
            _assert_obs_value_ready(model, kind, "eval")
        use_obs = bool(obs_only)
        is_packed = "packed_card_ids" in batch
        if is_packed:
            keys = PACKED_POL_KEYS if use_obs else PACKED_ALL_KEYS
        else:
            keys = UNPACKED_POL_KEYS if use_obs else _UNPACKED_VAL_KEYS
        tbatch = _to_tensors_pol(batch, device, keys=keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, card_tok, inputs, actor_cells, p_opt_slots = model._encode_state(tbatch, pack_len=pack_len)
            state = model.policy_trunk(inputs)
            if hasattr(model, "_apply_style_film"):
                state = model._apply_style_film(state, "pol")
            logp, _, _ = model._score_options(
                tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
            )
            if hasattr(model, "_apply_value_heads"):
                vw, vm, _ = model._apply_value_heads(tbatch, cards, inputs, obs_only=use_obs)
            elif use_obs:
                o_state = model.obs_value_trunk(inputs)
                vw, vm = model.value_from_logits(
                    model.obs_val_head(o_state), model.obs_mgn_head(o_state), batch=tbatch
                )
            else:
                v_state = model._encode_value_state(tbatch, cards, inputs)
                vw, vm = model.value_from_logits(
                    model.val_head(v_state), model.mgn_head(v_state), batch=tbatch
                )
            w_m = float(leaf_mgn_weight)
            v_leaf = (1.0 - w_m) * vw.float().clamp(-1.0, 1.0) + w_m * torch.tanh(vm.float() / 20.0)
        return (
            np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32),
        )
    if kind == "az":
        if obs_only and getattr(model, "obs_value_trunk", None) is None:
            raise ValueError("obs_only=True requested on ArkNovaAZNet without obs_value_trunk (refusing silent V_world(priv=0) fallback!)")
        use_priv = (not obs_only) and getattr(model, "use_world_value", False)
        use_keys = (AZ_POL_KEYS + ("priv_sets", "priv_positions", "priv_scalars")) if use_priv else AZ_POL_KEYS
        tbatch = az_to_tensors(batch, device, pin=(is_cuda and bs >= 64), keys=use_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            if obs_only and getattr(model, "obs_value_trunk", None) is not None:
                cards, sets, inputs, actor_cells = model._encode_state(tbatch, pack_len=pack_len)
                state = model.policy_trunk(inputs)
                logits, _ = model._score_options(tbatch, cards, sets, state, actor_cells)
                o_state = model.obs_value_trunk(inputs)
                vals, _, _ = model.scalar_value_from_heads(model.obs_wdl_head(o_state), model.obs_margin_head(o_state))
            else:
                logits, vals = model.forward_search(tbatch, pack_len=pack_len, need_value=True)
        return (
            np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32),
        )
    # Oracle v17 PPO `Net`
    tbatch = oracle_model.to_tensors(
        batch,
        device,
        non_blocking=is_cuda,
        pin_memory=(is_cuda and bs >= 64),
        with_owner=False,
        keys=tuple(batch.keys()),
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
        logits, _, vals, _ = model.forward_with_aux(
            tbatch, need_value=True, pack_len=pack_len, branchless_build=True
        )
    return (
        np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(vals.reshape(-1).float().cpu().numpy(), dtype=np.float32),
    )


_CTX_TURN_ID = int(encode.WORD_INDEX["turn"])
_CARDS_WORD_ID = int(encode.WORD_INDEX["cards"])


def _track_greedy_cards_share(batch: dict, logits: np.ndarray, stats: list[int]) -> None:
    """Count greedy `act cards` share on `turn` frames (catches No-Cards Trap < 2%, #11 §1.2)."""
    ctx = batch["context"]  # [B, 2]
    counts = batch["counts"]  # [B]
    ow = batch["option_words"]  # [M, 3]
    off = 0
    for i in range(int(counts.shape[0])):
        c = int(counts[i])
        if int(ctx[i, 0]) == _CTX_TURN_ID and c > 0:
            best_local = int(np.argmax(logits[off : off + c]))
            w0 = int(ow[off + best_local, 0])
            w1 = int(ow[off + best_local, 1])
            if w0 == encode.ACT_WORD_ID:
                stats[1] += 1
                if w1 == _CARDS_WORD_ID:
                    stats[0] += 1
        off += c


def _aggregate_audit(
    audits: list[dict[str, Any]],
    *,
    cards_picks: int = 0,
    act_picks: int = 0,
) -> dict[str, Any] | None:
    """Aggregate behavioral & rhythm audit telemetry over a list of seat-audit dicts (JSON-safe, zero NaN)."""
    if not audits:
        return None
    enc_totals = np.zeros(5, dtype=np.float64)
    pav_tot = kiosk_tot = spec_tot = 0.0
    upg_totals = np.zeros(5, dtype=np.float64)
    sub_drop_totals = np.zeros(5, dtype=np.float64)   # exact 4-upg subset dropping bit a (`mask == 0x1F ^ (1<<a)`)
    first_upg_totals = np.zeros(6, dtype=np.float64)  # [An, Bu, Ca, As, Sp, None] via AuditSeatStats.first_upg_taken
    bu_sp_tot = 0.0
    upg_le3_tot = 0.0
    upg_le3_turns = 0.0
    upg_le3_vp = 0.0
    anim_tot = spon_tot = proj_tot = turns_tot = vp_tot = 0.0
    fp_sum = fp_cnt = fu_sum = fu_cnt = 0.0
    t10_ap_sum = t10_co_sum = bk2_t_sum = bk2_ap_sum = bk2_co_sum = 0.0
    rhythm_cnt = 0

    for aud in audits:
        enc_totals += np.asarray(aud["enclosure_sizes"], dtype=np.float64)
        pav_tot += float(aud["pavilion_cnt"])
        kiosk_tot += float(aud["kiosk_cnt"])
        spec_tot += float(aud["special_bldg_cnt"])
        mask = int(aud["upgrades_mask"]) & 0x1F
        cnt_u = int(bin(mask).count("1"))
        for bit in range(5):
            if (mask >> bit) & 1:
                upg_totals[bit] += 1.0
            if cnt_u == 4 and mask == (0x1F ^ (1 << bit)):
                sub_drop_totals[bit] += 1.0
        fu_taken = int(aud.get("first_upg_taken", 255))
        first_upg_totals[fu_taken if 0 <= fu_taken < 5 else 5] += 1.0
        if (mask & 0x12) == 0x12:
            bu_sp_tot += 1.0
        if cnt_u <= 3:
            upg_le3_tot += 1.0
            upg_le3_turns += float(aud["turns"])
            upg_le3_vp += float(aud["score"])
        anim_tot += float(aud["animals_played"])
        spon_tot += float(aud["sponsors_played"])
        proj_tot += float(aud["projects_supported"])
        turns_tot += float(aud["turns"])
        vp_tot += float(aud["score"])
        if "turn10_appeal" in aud:
            rhythm_cnt += 1
            t10_ap_sum += float(aud["turn10_appeal"])
            t10_co_sum += float(aud["turn10_cons"])
            bk2_t_sum += float(aud.get("break2_turn", 0))
            bk2_ap_sum += float(aud.get("break2_appeal", 0))
            bk2_co_sum += float(aud.get("break2_cons", 0))
            fpt = int(aud.get("first_proj_turn", 0))
            if fpt > 0:
                fp_sum += float(fpt)
                fp_cnt += 1.0
            fut = int(aud.get("first_upg_turn", 0))
            if fut > 0:
                fu_sum += float(fut)
                fu_cnt += 1.0

    n_audited = len(audits)
    total_bldgs = max(1.0, float(enc_totals.sum()) + pav_tot + kiosk_tot + spec_tot)
    out_aud: dict[str, Any] = {
        "avg_vp": round(vp_tot / n_audited, 2),
        "avg_turns": round(turns_tot / n_audited, 2),
        "enc_sizes_avg": [round(float(x / n_audited), 2) for x in enc_totals],
        "pavilion_avg": round(pav_tot / n_audited, 2),
        "pavilion_share": round(pav_tot / total_bldgs, 3),
        "kiosk_avg": round(kiosk_tot / n_audited, 2),
        "special_avg": round(spec_tot / n_audited, 2),
        "upgrade_rates": [round(float(x / n_audited), 3) for x in upg_totals],
        "up_sponsors": round(float(upg_totals[4] / n_audited), 3),
        "sub_drop_rates": [round(float(x / n_audited), 3) for x in sub_drop_totals],
        "first_upg_rates": [round(float(x / n_audited), 3) for x in first_upg_totals],
        "bu_sp_rate": round(float(bu_sp_tot / n_audited), 3),
        "upg_le3_rate": round(float(upg_le3_tot / n_audited), 3),
        "upg_le3_avg_turns": round(upg_le3_turns / upg_le3_tot, 2) if upg_le3_tot > 0 else None,
        "upg_le3_avg_vp": round(upg_le3_vp / upg_le3_tot, 2) if upg_le3_tot > 0 else None,
        "animals_avg": round(anim_tot / n_audited, 2),
        "sponsors_avg": round(spon_tot / n_audited, 2),
        "projects_avg": round(proj_tot / n_audited, 2),
        "greedy_share_cards": round(cards_picks / max(1, act_picks), 4) if act_picks > 0 else None,
    }
    if rhythm_cnt > 0:
        out_aud["rhythm"] = {
            "t10_appeal": round(t10_ap_sum / rhythm_cnt, 2),
            "t10_cons": round(t10_co_sum / rhythm_cnt, 2),
            "bk2_turn": round(bk2_t_sum / rhythm_cnt, 2),
            "bk2_appeal": round(bk2_ap_sum / rhythm_cnt, 2),
            "bk2_cons": round(bk2_co_sum / rhythm_cnt, 2),
            "first_proj_turn": round(fp_sum / fp_cnt, 2) if fp_cnt > 0 else None,
            "first_upg_turn": round(fu_sum / fu_cnt, 2) if fu_cnt > 0 else None,
        }
    return out_aud


def _summarize_paired(
    records: list[dict[str, Any]],
    n_deals: int,
    *,
    cards_picks: int = 0,
    act_picks: int = 0,
) -> dict[str, Any]:
    """Build strict deal-clustered summary with full ledger `n_games == W+L+T+failed+truncated`."""
    wins = losses = ties = failed = truncated = 0
    paired_margins: list[float] = []
    paired_scores: list[float] = []
    audits: list[dict[str, Any]] = []

    for d in range(n_deals):
        d_m: list[float] = []
        d_s: list[float] = []
        for g_off in (0, 1):
            r = records[2 * d + g_off]
            st = r["status"]
            if st == "failed":
                failed += 1
                continue
            if st == "truncated":
                truncated += 1
                continue
            outcome = r["outcome"]
            if outcome == "win":
                wins += 1
                d_s.append(1.0)
            elif outcome == "tie":
                ties += 1
                d_s.append(0.5)
            else:
                losses += 1
                d_s.append(0.0)
            d_m.append(float(r["margin"]))

            aud = r.get("audit_seat")
            if aud is not None:
                audits.append(aud)

        if len(d_m) == 2:
            paired_margins.append(0.5 * (d_m[0] + d_m[1]))
            paired_scores.append(0.5 * (d_s[0] + d_s[1]))

    n_games = 2 * n_deals
    assert wins + losses + ties + failed + truncated == n_games
    n_finished = wins + losses + ties
    wr = (wins + 0.5 * ties) / max(1, n_finished)
    n_p = len(paired_margins)
    mean_pm = float(np.mean(paired_margins)) if n_p > 0 else None
    se_pm = float(np.std(paired_margins, ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    t_pm = (mean_pm / max(se_pm, 1e-9)) if (mean_pm is not None and n_p > 1) else 0.0
    p_pm = _two_sided_p(t_pm)

    mean_ps = float(np.mean(paired_scores)) if n_p > 0 else None
    se_ps = float(np.std(paired_scores, ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    t_ps = ((mean_ps - 0.5) / max(se_ps, 1e-9)) if (mean_ps is not None and n_p > 1) else 0.0
    p_ps = _two_sided_p(t_ps)

    out: dict[str, Any] = {
        "n_deals": n_deals,
        "n_games": n_games,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": failed,
        "truncated": truncated,
        "win_rate": wr,
        "wr_ci95_lo": (mean_ps - 1.96 * se_ps) if mean_ps is not None else None,
        "wr_ci95_hi": (mean_ps + 1.96 * se_ps) if mean_ps is not None else None,
        "p_wr": p_ps,
        "paired_vp": mean_pm,
        "se_vp": se_pm,
        "vp_ci95_lo": (mean_pm - 1.96 * se_pm) if mean_pm is not None else None,
        "vp_ci95_hi": (mean_pm + 1.96 * se_pm) if mean_pm is not None else None,
        "t_vp": t_pm,
        "p_vp": p_pm,
    }
    agg = _aggregate_audit(audits, cards_picks=cards_picks, act_picks=act_picks)
    if agg is not None:
        out["audit"] = agg
    return out


# ----------------------------------------------------------------------
# Backend 1: Fast Pure-Rust HeadToHeadRunner (`ppo` / `az` / `v17`)
# ----------------------------------------------------------------------
def eval_rust_h2h(
    model_a: Any,
    kind_a: str,
    model_b: Any,
    kind_b: str,
    device: torch.device,
    *,
    n_deals: int = 100,
    seed_base: int = 20261300,
    use_bf16: bool = True,
    num_threads: int = 8,
    a_sims: int = 0,
    a_build_sims: int = 16,
    a_sub_sims: int = 8,
    a_num_worlds: int = 4,
    a_c_scale: float = 0.1,
    a_q_floor: float = 0.25,
    a_obs_value: bool = False,
    a_leaf_mgn_w: float = 0.15,
    b_sims: int = 0,
    b_build_sims: int = 16,
    b_sub_sims: int = 8,
    b_num_worlds: int = 4,
    b_c_scale: float = 0.1,
    b_q_floor: float = 0.25,
    b_obs_value: bool = False,
    b_leaf_mgn_w: float = 0.15,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
) -> dict[str, Any]:
    if a_sims > 0 and a_obs_value:
        _assert_obs_value_ready(model_a, kind_a, "a")
    if b_sims > 0 and b_obs_value:
        _assert_obs_value_ready(model_b, kind_b, "b")
    games = []
    for d in range(n_deals):
        s = seed_base + d
        games.append((s, 0))
        games.append((s, 1))
    a_v18 = bool(getattr(model_a, "encoder_version", 17) >= 18)
    b_v18 = bool(getattr(model_b, "encoder_version", 17) >= 18)
    a_priv = bool(
        a_sims > 0
        and (not a_obs_value)
        and (getattr(model_a, "privileged", False) or getattr(model_a, "use_world_value", False))
    )
    b_priv = bool(
        b_sims > 0
        and (not b_obs_value)
        and (getattr(model_b, "privileged", False) or getattr(model_b, "use_world_value", False))
    )
    runner = arknova_rs.HeadToHeadRunner(
        games,
        a_sims=a_sims,
        a_build_sims=a_build_sims,
        a_sub_sims=a_sub_sims,
        a_privileged=a_priv,
        a_v18_housing=a_v18,
        a_num_worlds=a_num_worlds if a_sims > 0 else 1,
        a_c_scale=a_c_scale,
        a_q_floor=a_q_floor,
        b_sims=b_sims,
        b_build_sims=b_build_sims,
        b_sub_sims=b_sub_sims,
        b_privileged=b_priv,
        b_v18_housing=b_v18,
        b_num_worlds=b_num_worlds if b_sims > 0 else 1,
        b_c_scale=b_c_scale,
        b_q_floor=b_q_floor,
        det_base_seed=seed_base + 99991,
        num_threads=num_threads,
        use_py_rng=False,
        map_pool=map_pool,
        b_map_pool=b_map_pool,
    )
    need_dynamic_board = bool(b_map_pool) or (bool(map_pool) and (len(map_pool) > 1 or map_pool[0].lower() != "map0"))
    saved_fb = []
    if need_dynamic_board:
        for mdl in (model_a, model_b):
            if hasattr(mdl, "fixed_board_id") and getattr(mdl, "fixed_board_id") is not None:
                saved_fb.append((mdl, mdl.fixed_board_id))
                mdl.fixed_board_id = None
    t0 = time.perf_counter()
    cards_stats = [0, 0]  # [cards_picks, total_act_picks] for Model A
    batch_idx = 0
    while True:
        nxt = runner.next_batch()
        if nxt is None:
            break
        batch_idx += 1
        if device.type == "cuda" and (batch_idx % 200 == 0):
            torch.cuda.synchronize(device)
        mid, batch = nxt
        pk = int(batch.pop("pack_len"))
        bs = int(batch["scalars"].shape[0])
        if mid == 0:
            if a_sims > 0:
                l_np, v_np = _forward_policy_value(
                    model_a, kind_a, batch, pk, device, use_bf16,
                    obs_only=a_obs_value, leaf_mgn_weight=a_leaf_mgn_w,
                )
            else:
                l_np = _forward_policy_only(model_a, kind_a, batch, pk, device, use_bf16)
                v_np = np.zeros((bs,), dtype=np.float32)
                _track_greedy_cards_share(batch, l_np, cards_stats)
        else:
            if b_sims > 0:
                l_np, v_np = _forward_policy_value(
                    model_b, kind_b, batch, pk, device, use_bf16,
                    obs_only=b_obs_value, leaf_mgn_weight=b_leaf_mgn_w,
                )
            else:
                l_np = _forward_policy_only(model_b, kind_b, batch, pk, device, use_bf16)
                v_np = np.zeros((bs,), dtype=np.float32)
        runner.submit_evals(l_np, v_np)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for mdl, fb in saved_fb:
        mdl.fixed_board_id = fb
    dt = time.perf_counter() - t0

    raw = runner.results()
    records: list[dict[str, Any]] = []
    for r in raw:
        a_seat = int(r["seat_a"])
        o_seat = 1 - a_seat
        sc = r["scores"]
        w = r["winners"]
        if r.get("truncated", False):
            status, outcome, margin = "truncated", None, None
        else:
            status = "finished"
            margin = int(sc[a_seat] - sc[o_seat])
            if a_seat in w:
                outcome = "tie" if len(w) > 1 else "win"
            else:
                outcome = "loss"
        records.append(
            {
                "status": status,
                "outcome": outcome,
                "margin": margin,
                "map_name": r.get("map_name", "map0"),
                "audit_seat": r["seats"][a_seat] if "seats" in r else None,
            }
        )
    summary = _summarize_paired(records, n_deals, cards_picks=cards_stats[0], act_picks=cards_stats[1])
    map_names_seen = sorted({rec["map_name"] for rec in records})
    if len(map_names_seen) > 1:
        by_map: dict[str, dict[str, Any]] = {}
        for mn in map_names_seen:
            sub = [rec for rec in records if rec["map_name"] == mn]
            fin = [rec for rec in sub if rec["status"] == "finished"]
            w_cnt = sum(1 for rec in fin if rec["outcome"] == "win")
            l_cnt = sum(1 for rec in fin if rec["outcome"] == "loss")
            t_cnt = sum(1 for rec in fin if rec["outcome"] == "tie")
            wr = (w_cnt + 0.5 * t_cnt) / max(1, len(fin))
            vp_m = float(np.mean([rec["margin"] for rec in fin])) if fin else 0.0
            # Deal-paired SE/CI over deals whose two games share `mn`
            pm_list: list[float] = []
            ps_list: list[float] = []
            for d in range(n_deals):
                r0, r1 = records[2 * d], records[2 * d + 1]
                if r0["map_name"] == mn and r1["map_name"] == mn and r0["status"] == "finished" and r1["status"] == "finished":
                    s0 = 1.0 if r0["outcome"] == "win" else (0.5 if r0["outcome"] == "tie" else 0.0)
                    s1 = 1.0 if r1["outcome"] == "win" else (0.5 if r1["outcome"] == "tie" else 0.0)
                    pm_list.append(0.5 * (float(r0["margin"]) + float(r1["margin"])))
                    ps_list.append(0.5 * (s0 + s1))
            se_vp_m = float(np.std(pm_list, ddof=1) / math.sqrt(len(pm_list))) if len(pm_list) > 1 else 0.0
            se_wr_m = float(np.std(ps_list, ddof=1) / math.sqrt(len(ps_list))) if len(ps_list) > 1 else 0.0
            map_auds = [rec["audit_seat"] for rec in fin if rec.get("audit_seat") is not None]
            entry: dict[str, Any] = {
                "games": len(fin),
                "wins": w_cnt,
                "losses": l_cnt,
                "ties": t_cnt,
                "win_rate": round(wr, 4),
                "se_wr": round(se_wr_m, 4),
                "vp_margin": round(vp_m, 2),
                "se_vp": round(se_vp_m, 2),
            }
            m_agg = _aggregate_audit(map_auds)
            if m_agg is not None:
                entry["audit"] = m_agg
            by_map[mn] = entry
        summary["by_map"] = by_map
    summary["elapsed_s"] = round(dt, 2)
    if a_sims > 0:
        v_tag = "V_obs" if a_obs_value else f"V_world@K{a_num_worlds}-det"
        summary["backend"] = f"rust_h2h_gumbel({a_sims}s,{v_tag})"
    else:
        summary["backend"] = "rust_h2h"
    return summary


# ----------------------------------------------------------------------
# Backend 2: Batched Oracle v16 Bridge (`FastArkNovaPPONet v18` vs `v16` checkpoints)
# ----------------------------------------------------------------------
_SPECIAL_HOUSING_KINDS = frozenset({"petting_zoo", "reptile_house", "aviary"})


def _python_observe_v18(state, options, *, v18_housing: bool) -> dict[str, np.ndarray]:
    """Encode Oracle Python `GameState` with exact `v18_housing` overlay matching `v17.rs`."""
    obs = encode.observe(
        state,
        options,
        lookahead=False,
        privileged=False,
        compact_maps=True,
        max_seats=2,
        compact_option_cells=True,
        omit_option_effects=True,
    )
    if not v18_housing:
        return obs

    # Extend `set_extras` (170, 4) -> (170, 9) and `maps_dyn` (2, 58, 11) -> (2, 58, 13)
    se_old = obs["set_extras"]
    se_new = np.zeros((se_old.shape[0], se_old.shape[1] + 5), dtype=np.float32)
    se_new[:, : se_old.shape[1]] = se_old

    md_old = obs["maps_dyn"]
    md_new = np.zeros((md_old.shape[0], md_old.shape[1], md_old.shape[2] + 2), dtype=np.uint8)
    md_new[:, :, : md_old.shape[2]] = md_old

    frame = state.stack[-1]
    me = state.players[frame.player]
    opp = state.players[1 - frame.player]
    slices = encode.set_slices(2)
    zoo_bases = (slices[1].start, slices[2].start)

    for row_idx, (base, pl) in enumerate(zip(zoo_bases, (me, opp))):
        bldg_by_id = {b.id: b for b in pl.zoo.buildings}
        bldg_anim_cnt: dict[int, int] = {}
        bldg_anim_appeal: dict[int, int] = {}
        for cid, (bid, _spaces) in pl.housing.items():
            bldg_anim_cnt[bid] = bldg_anim_cnt.get(bid, 0) + 1
            card_obj = an_cards.player_card(pl, cid)
            ap = max(0, int(card_obj.get("appeal") or 0))
            bldg_anim_appeal[bid] = bldg_anim_appeal.get(bid, 0) + ap

        for i, cid in enumerate(pl.zoo_cards[:48]):
            at = base + i
            h_info = pl.housing.get(cid)
            if h_info is not None:
                b = bldg_by_id.get(h_info[0])
                if b is not None:
                    se_new[at, 4] = float(b.size) / 5.0
                    se_new[at, 6] = 1.0 if b.kind in _SPECIAL_HOUSING_KINDS else 0.0
                    se_new[at, 7] = float(pl.zoo.adjacent_terrain(b.cells, "rock")) / 3.0
                    se_new[at, 8] = float(pl.zoo.adjacent_terrain(b.cells, "water")) / 3.0
            elif cid in pl.aquarium_animals:
                se_new[at, 4] = 0.6
                se_new[at, 5] = 1.0

        cidx = encode.CELL_INDEX
        for b in pl.zoo.buildings:
            if not b.cells:
                continue
            acnt = min(255, bldg_anim_cnt.get(b.id, 0))
            aap = min(255, bldg_anim_appeal.get(b.id, 0) // 2)
            for cell in b.cells:
                ci = cidx[cell]
                md_new[row_idx, ci, 11] = acnt
                md_new[row_idx, ci, 12] = aap

    obs["set_extras"] = se_new
    obs["maps_dyn"] = md_new
    return obs


def _extract_python_audit_seat(state, seat_idx: int) -> dict[str, Any]:
    pl = state.players[seat_idx]
    enc = [0, 0, 0, 0, 0]
    pav = kiosk = spec = 0
    for b in pl.zoo.buildings:
        if not b.cells:
            continue
        if b.kind == "enclosure" and 1 <= b.size <= 5:
            enc[b.size - 1] += 1
        elif b.kind == "pavilion":
            pav += 1
        elif b.kind == "kiosk":
            kiosk += 1
        elif b.kind in ("petting_zoo", "reptile_house", "aviary", "small_aquarium", "large_aquarium"):
            spec += 1
    # Exact Rust `ActionKind::ALL` order (`ids.rs:64-70`): bit 0=animals, 1=build, 2=cards, 3=association, 4=sponsors
    action_order = ("animals", "build", "cards", "association", "sponsors")
    upg_mask = 0
    for bit, name in enumerate(action_order):
        if name in pl.upgraded:
            upg_mask |= 1 << bit
    animals_played = sum(1 for cid in pl.zoo_cards if an_cards.player_card(pl, cid).get("type") == "animal")
    sponsors_played = sum(1 for cid in pl.zoo_cards if an_cards.player_card(pl, cid).get("type") == "sponsor")
    return {
        "enclosure_sizes": enc,
        "pavilion_cnt": pav,
        "kiosk_cnt": kiosk,
        "special_bldg_cnt": spec,
        "upgrades_mask": upg_mask,
        "animals_played": animals_played,
        "sponsors_played": sponsors_played,
        "projects_supported": int(getattr(pl, "projects_supported", 0)),
        "turns": int(pl.turns_taken),
        "score": int(pl.victory_points),
    }


def _advance_forced_py(state) -> list:
    """Resolve forced 1-option frames in-place without auto-resetting on game over."""
    while not state.over:
        opts = an_engine.legal_options(state)
        if len(opts) > 1:
            return opts
        an_engine.step(state, opts[0])
    return []


def eval_oracle_v16_bridge(
    model_a: Any,
    kind_a: str,
    model_b: Any,
    enc_b: Any,
    device: torch.device,
    *,
    n_deals: int = 100,
    seed_base: int = 20261300,
    use_bf16: bool = True,
    batch_games: int = 40,
    max_decisions: int = 2500,
) -> dict[str, Any]:
    """Batched paired-deal eval pitting `model_a` (`v18`/`v17`) vs Oracle `v16` checkpoint on `map0+Marine+Draft+Promo`.

    Steps raw `an_engine.new_game(..., marine_preview=True, marine_draft=True, promo_packs=promos)` directly
    so completed games are NEVER silently auto-reset before auditing/scoring (#38 P0 #2)!
    """
    is_cuda = device.type == "cuda"
    a_v18 = bool(getattr(model_a, "encoder_version", 17) >= 18)
    b_extra: dict[str, Any] = {}
    if getattr(model_b, "lookahead", False):
        b_extra["lookahead"] = True
    if getattr(model_b, "map_encoder", False):
        b_extra["compact_maps"] = True

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = [None] * (2 * n_deals)  # type: ignore[list-item]
    cards_stats = [0, 0]
    promos = an_cards.parse_promo_packs(("all",))

    schedule = [(2 * d + g_off, seed_base + d, g_off) for d in range(n_deals) for g_off in (0, 1)]
    cursor = 0
    # Each active item: [game_idx, a_seat, state, options, decisions]
    active: list[list[Any]] = []

    def _fill_active() -> None:
        nonlocal cursor
        while len(active) < batch_games and cursor < len(schedule):
            g_idx, deal_seed, a_seat = schedule[cursor]
            cursor += 1
            try:
                st = an_engine.new_game(
                    2,
                    seed=deal_seed,
                    map_name="map0",
                    marine_preview=True,
                    marine_draft=True,
                    promo_packs=promos,
                )
                st.log = None
                st.cache_options = True
                opts = _advance_forced_py(st)
                active.append([g_idx, a_seat, st, opts, 0])
            except Exception as exc:
                records[g_idx] = {
                    "status": "failed",
                    "outcome": None,
                    "margin": None,
                    "audit_seat": None,
                    "error": str(exc),
                }

    _fill_active()
    while active:
        grp_a: list[list[Any]] = []
        grp_b: list[list[Any]] = []
        still_active: list[list[Any]] = []
        for item in active:
            g_idx, a_seat, st, opts, decs = item
            if st.over:
                scores = [int(pl.victory_points) for pl in st.players]
                winners = list(an_engine.winners(st))
                margin = int(scores[a_seat] - scores[1 - a_seat])
                outcome = ("tie" if len(winners) > 1 else "win") if a_seat in winners else "loss"
                records[g_idx] = {
                    "status": "finished",
                    "outcome": outcome,
                    "margin": margin,
                    "audit_seat": _extract_python_audit_seat(st, a_seat),
                }
                continue
            if decs >= max_decisions or not opts:
                records[g_idx] = {"status": "truncated", "outcome": None, "margin": None, "audit_seat": None}
                continue
            still_active.append(item)
            actor = int(st.stack[-1].player)
            if actor == a_seat:
                grp_a.append(item)
            else:
                grp_b.append(item)
        active = still_active
        _fill_active()
        if not grp_a and not grp_b:
            continue

        if grp_a:
            obs_list = [_python_observe_v18(it[2], it[3], v18_housing=a_v18) for it in grp_a]
            batch = encode.collate(obs_list)
            counts = batch["counts"]
            batch["owner"] = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
            pk = max(1, int((batch["sets"] > 0).sum(axis=1).max()))
            l_np = _forward_policy_only(model_a, kind_a, batch, pk, device, use_bf16)
            _track_greedy_cards_share(batch, l_np, cards_stats)
            off = 0
            for idx_i, it in enumerate(grp_a):
                c = int(counts[idx_i])
                act = int(np.argmax(l_np[off : off + c]))
                off += c
                try:
                    an_engine.step_trusted(it[2], it[3][act])
                    it[4] += 1
                    it[3] = _advance_forced_py(it[2])
                except Exception as exc:
                    records[it[0]] = {
                        "status": "failed",
                        "outcome": None,
                        "margin": None,
                        "audit_seat": None,
                        "error": str(exc),
                    }
                    active.remove(it)

        if grp_b:
            obs_list = [enc_b.observe(it[2], it[3], **b_extra) for it in grp_b]
            batch = enc_b.collate(obs_list)
            tbatch = oracle_model.to_tensors(batch, device, non_blocking=is_cuda, pin_memory=False)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                logits, _, _ = model_b(tbatch, need_value=False)
            l_np = logits.float().cpu().numpy()
            counts = batch["counts"]
            off = 0
            for idx_i, it in enumerate(grp_b):
                c = int(counts[idx_i])
                act = int(np.argmax(l_np[off : off + c]))
                off += c
                try:
                    an_engine.step_trusted(it[2], it[3][act])
                    it[4] += 1
                    it[3] = _advance_forced_py(it[2])
                except Exception as exc:
                    records[it[0]] = {
                        "status": "failed",
                        "outcome": None,
                        "margin": None,
                        "audit_seat": None,
                        "error": str(exc),
                    }
                    active.remove(it)

    if is_cuda:
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    summary = _summarize_paired(records, n_deals, cards_picks=cards_stats[0], act_picks=cards_stats[1])
    summary["elapsed_s"] = round(dt, 2)
    summary["backend"] = "oracle_v16_bridge"
    return summary


def eval_vs_rung(
    model_a: Any,
    kind_a: str,
    rung_or_path: str,
    device: torch.device,
    *,
    n_deals: int = 100,
    seed_base: int = 20261300,
    use_bf16: bool = True,
    num_threads: int = 8,
    a_sims: int = 0,
    a_build_sims: int = 16,
    a_sub_sims: int = 8,
    a_num_worlds: int = 4,
    a_c_scale: float = 0.1,
    a_q_floor: float = 0.25,
    a_obs_value: bool = False,
    a_leaf_mgn_w: float = 0.15,
    b_sims: int = 0,
    b_build_sims: int = 16,
    b_sub_sims: int = 8,
    b_num_worlds: int = 4,
    b_c_scale: float = 0.1,
    b_q_floor: float = 0.25,
    b_obs_value: bool = False,
    b_leaf_mgn_w: float = 0.15,
    b_no_vrank: bool = False,
    map_pool: list[str] | None = None,
    b_map_pool: list[str] | None = None,
) -> dict[str, Any]:
    path = LADDER_RUNGS[rung_or_path]["path"] if rung_or_path in LADDER_RUNGS else rung_or_path
    model_b, kind_b, enc_b = load_any_model(path, device, use_ema=True)
    if kind_b == "ppo" and b_no_vrank and hasattr(model_b, "apply_vrank"):
        model_b.apply_vrank = False
    if kind_b in ("ppo", "az", "v17"):
        res = eval_rust_h2h(
            model_a,
            kind_a,
            model_b,
            kind_b,
            device,
            n_deals=n_deals,
            seed_base=seed_base,
            use_bf16=use_bf16,
            num_threads=num_threads,
            a_sims=a_sims,
            a_build_sims=a_build_sims,
            a_sub_sims=a_sub_sims,
            a_num_worlds=a_num_worlds,
            a_c_scale=a_c_scale,
            a_q_floor=a_q_floor,
            a_obs_value=a_obs_value,
            a_leaf_mgn_w=a_leaf_mgn_w,
            b_sims=b_sims,
            b_build_sims=b_build_sims,
            b_sub_sims=b_sub_sims,
            b_num_worlds=b_num_worlds,
            b_c_scale=b_c_scale,
            b_q_floor=b_q_floor,
            b_obs_value=b_obs_value,
            b_leaf_mgn_w=b_leaf_mgn_w,
            map_pool=map_pool,
            b_map_pool=b_map_pool,
        )
    else:
        assert enc_b is not None
        res = eval_oracle_v16_bridge(
            model_a,
            kind_a,
            model_b,
            enc_b,
            device,
            n_deals=n_deals,
            seed_base=seed_base,
            use_bf16=use_bf16,
        )
    res["opponent"] = rung_or_path
    res["opponent_path"] = path
    return res


def format_eval_line(label: str, s: dict[str, Any]) -> str:
    ci_lo = f"{s['wr_ci95_lo']*100:.1f}%" if s.get("wr_ci95_lo") is not None else "n/a"
    ci_hi = f"{s['wr_ci95_hi']*100:.1f}%" if s.get("wr_ci95_hi") is not None else "n/a"
    p_vp_s = f"{s['paired_vp']:+.2f}" if s.get("paired_vp") is not None else "n/a"
    line = (
        f"[{label}] {s['wins']}W-{s['losses']}L-{s['ties']}T "
        f"(fail={s['failed']}, trunc={s['truncated']}) "
        f"WR={s['win_rate']*100:.1f}% (95% CI [{ci_lo}, {ci_hi}], p={s['p_wr']:.4f}) | "
        f"VP={p_vp_s}+/-{s['se_vp']:.2f} (t={s['t_vp']:+.2f}, p={s['p_vp']:.4f}) | "
        f"{s['elapsed_s']:.1f}s [{s.get('backend', '')}]"
    )
    if "audit" in s:
        a = s["audit"]
        gsc = f"{a['greedy_share_cards']*100:.1f}%" if a.get("greedy_share_cards") is not None else "n/a"
        line += (
            f"\n    Audit: VP={a['avg_vp']:.1f} Turns={a['avg_turns']:.1f} "
            f"Enc1..5={a['enc_sizes_avg']} Pav={a['pavilion_avg']}({a['pavilion_share']*100:.0f}%) "
            f"Kiosk={a['kiosk_avg']} Spec={a['special_avg']} Upg={a['upgrade_rates']} "
            f"SponII={a['up_sponsors']*100:.1f}% GreedyCards={gsc} "
            f"Anim={a['animals_avg']} Spon={a['sponsors_avg']} Proj={a['projects_avg']}"
        )
        if "rhythm" in a:
            rh = a["rhythm"]
            fpt_s = f"T{rh['first_proj_turn']:.1f}" if rh.get("first_proj_turn") is not None else "n/a"
            fut_s = f"T{rh['first_upg_turn']:.1f}" if rh.get("first_upg_turn") is not None else "n/a"
            line += (
                f"\n    Rhythm: T10(Ap={rh['t10_appeal']:.1f},Co={rh['t10_cons']:.1f}) "
                f"Bk2(T={rh['bk2_turn']:.1f},Ap={rh['bk2_appeal']:.1f},Co={rh['bk2_cons']:.1f}) "
                f"1stProj={fpt_s} 1stUpg={fut_s}"
            )
    if "by_map" in s:
        bm = " ".join(
            f"{mn}:{v['win_rate']*100:.0f}%({v['vp_margin']:+.1f})"
            for mn, v in s["by_map"].items()
        )
        line += f"\n    ByMap: {bm}"
    return line


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Route 1 checkpoint against same-stage historical ladder.")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to challenger checkpoint")
    ap.add_argument("--rungs", type=str, default="27M,135M,286M", help="Comma-separated ladder rungs or paths")
    ap.add_argument("--deals", type=int, default=100, help="Symmetric paired deals (2*deals games)")
    ap.add_argument("--seed-base", type=int, default=20261300, help="Deal seed base (never use 20261209/20261219 in dev!)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-ema", action="store_true", default=False)
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--a-sims", type=int, default=0)
    ap.add_argument("--a-build-sims", type=int, default=16)
    ap.add_argument("--a-sub-sims", type=int, default=8)
    ap.add_argument("--a-num-worlds", type=int, default=4)
    ap.add_argument("--a-c-scale", type=float, default=0.1)
    ap.add_argument("--a-q-floor", type=float, default=0.25)
    ap.add_argument("--a-obs-value", action="store_true", default=False)
    ap.add_argument("--a-leaf-mgn-w", type=float, default=0.15)
    ap.add_argument("--a-no-vrank", action="store_true", default=False, help="Disable VrankResidualRefiner on model A")
    ap.add_argument(
        "--a-override-forbid-upgrades",
        type=str,
        default="",
        help="Override model A forbid_upgrade_actions ('none' => unmask (), or CSV e.g. 'build')",
    )
    ap.add_argument("--a-style-id", type=int, default=-1, help="Optional Stage B2 style_id (0=auto, 1=Build_II, 2=Spon_II)")
    ap.add_argument("--b-sims", type=int, default=0)
    ap.add_argument("--b-build-sims", type=int, default=16)
    ap.add_argument("--b-sub-sims", type=int, default=8)
    ap.add_argument("--b-num-worlds", type=int, default=4)
    ap.add_argument("--b-c-scale", type=float, default=0.1)
    ap.add_argument("--b-q-floor", type=float, default=0.25)
    ap.add_argument("--b-obs-value", action="store_true", default=False)
    ap.add_argument("--b-leaf-mgn-w", type=float, default=0.15)
    ap.add_argument("--b-no-vrank", action="store_true", default=False, help="Disable VrankResidualRefiner on model B")
    ap.add_argument("--map-pool", type=str, default="map0", help="Comma-separated map names or '10maps'")
    ap.add_argument("--b-map-pool", type=str, default="", help="Optional asymmetric opponent map pool ('', 'others', 'tournament_others', '10maps', or CSV)")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    rungs = [r.strip() for r in args.rungs.split(",") if r.strip()]
    from python.ppo.train_ppo import parse_map_pool_arg
    map_pool = parse_map_pool_arg(args.map_pool)
    b_map_pool: list[str] | None = None
    if args.b_map_pool.strip():
        btok = args.b_map_pool.strip().lower()
        if btok == "others":
            b_map_pool = [m for m in parse_map_pool_arg("10maps") if m not in set(map_pool)]
        elif btok == "tournament_others":
            b_map_pool = [f"plan{k}a" for k in range(1, 9) if f"plan{k}a" not in set(map_pool)]
        else:
            b_map_pool = parse_map_pool_arg(args.b_map_pool)

    def _run() -> None:
        model_a, kind_a, _ = load_any_model(args.ckpt, device, use_ema=(not args.no_ema))
        if kind_a == "ppo":
            if args.a_no_vrank and hasattr(model_a, "apply_vrank"):
                model_a.apply_vrank = False
            if args.a_override_forbid_upgrades.strip() and hasattr(model_a, "set_forbid_upgrade_actions"):
                ov = args.a_override_forbid_upgrades.strip().lower()
                if ov in ("none", "clear", "off"):
                    model_a.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)
                else:
                    model_a.set_forbid_upgrade_actions([x.strip() for x in ov.split(",") if x.strip()])
            if int(args.a_style_id) >= 0 and hasattr(model_a, "set_style_id"):
                model_a.set_style_id(int(args.a_style_id))
        results: dict[str, Any] = {}
        for r in rungs:
            s = eval_vs_rung(
                model_a,
                kind_a,
                r,
                device,
                n_deals=args.deals,
                seed_base=args.seed_base,
                use_bf16=(not args.no_bf16),
                num_threads=args.threads,
                a_sims=args.a_sims,
                a_build_sims=args.a_build_sims,
                a_sub_sims=args.a_sub_sims,
                a_num_worlds=args.a_num_worlds,
                a_c_scale=args.a_c_scale,
                a_q_floor=args.a_q_floor,
                a_obs_value=args.a_obs_value,
                a_leaf_mgn_w=args.a_leaf_mgn_w,
                b_sims=args.b_sims,
                b_build_sims=args.b_build_sims,
                b_sub_sims=args.b_sub_sims,
                b_num_worlds=args.b_num_worlds,
                b_c_scale=args.b_c_scale,
                b_q_floor=args.b_q_floor,
                b_obs_value=args.b_obs_value,
                b_leaf_mgn_w=args.b_leaf_mgn_w,
                b_no_vrank=args.b_no_vrank,
                map_pool=map_pool,
                b_map_pool=b_map_pool,
            )
            results[r] = s
            print(format_eval_line(f"vs {r}", s), flush=True)
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")

    if device.type == "cuda":
        with gpu_heavy_lock(f"eval_ladder {Path(args.ckpt).name} vs {args.rungs}", vram_est_gb=2.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
