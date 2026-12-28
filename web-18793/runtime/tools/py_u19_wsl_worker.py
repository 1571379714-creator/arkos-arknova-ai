"""Persistent WSL2 ROCm GPU / Pure-CPU MacroSearch v4.3 / v4.3-MP worker for Arkos 1.9 Universal 600M.

Serves all non-Arkos-2.0 rooms across 2P / 3P / 4P x Base / Marine Worlds x Draft / NoDraft
x Standard / Peaceful x Promo x all 25 maps using the repository's `macro-search/v43-mp/pylibs` extension,
with a 5-tier compute ladder (2P uses multi-ply MacroSearch v4.3; 3P/4P uses 1-ply v4.3-MP):
  - low (fast/none):            0-sim Arkos 1.9 Universal 600M policy + calibrated zero-leak V_obs
  - medium (macrofast/light):   MacroSearch v4.3 / v4.3-MP Shallow (shallow lookahead, CPU-usable)
  - high (macropro/standard):   MacroSearch v4.3 / v4.3-MP Standard (full scope + TD8, no Student-t verify)
  - max (studentT_v64):         MacroSearch v4.3 / v4.3-MP Verify (full + Stage-2 Student-t verify)
  - ultra (deep/v43):           MacroSearch v4.3 / v4.3-MP Deep (full + Stage-2/Stage-3 Student-t verify; 3P/4P is 1-ply)

Supports two ops on one shared GPU/CPU model:
  1. `macro_choose`: Incremental `ParityEnv` + `PublicKnowledgeTracker` + zero-copy `PinnedStagingBuffer`
     `MacroSearcher.next_batch_into(...)` using `V_world` (`obs_only=False`) inside determinized worlds.
  2. `choose`: Bit-exact 4-seat Python `observe_v18_universal` direct policy + calibrated zero-leak `V_obs`
     (`obs_only=True`) for real-time hints, post-game analysis, AI assist, and synthetic-state fallback.

Exits cleanly on stdin EOF (managed by Windows `_U286MWSLClient` with 150s idle auto-unload).
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import json
import math
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
_SPECIAL_HOUSING_KINDS = frozenset({"petting_zoo", "reptile_house", "aviary"})
_ZOO_BASES_4P = (24, 72, 170, 242)
_INT_KEYS = frozenset({
    "context",
    "sets",
    "option_words",
    "option_cards",
    "option_slots",
    "option_cell_ids",
    "counts",
    "owner",
    "maps_bid",
    "priv_sets",
})

_U19_V43_COMMON: dict[str, Any] = {
    "kind": "macro",
    "max_seats": 4,
    "v18_housing": True,
    "privileged": True,
    "max_cands": 4,
    "opening_max_cands": 6,
    "endgame_vp_thresh": -22,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.70,
    "opp_pikl_eta": 6.0,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 0,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_t_thresh": 1.9,
    # RT-74: Empirically locked Clean-E3 defaults (`tam=0, soft=2`, `dynamic_score_center=False`
    # until u19 exposes per-leaf root_vp_lead). Replaces untested `tam=1, soft=0`.
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": False,
    "score_center_scale": 20.0,
    "time_budget_ms": 0,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    # Explicitly keep eliminated options OFF:
    "top_two_racing": False,
    "force_expand_all_upgrades": False,
}

U19_MACRO_PRESETS: dict[str, dict[str, Any]] = {
    "medium": {
        **_U19_V43_COMMON,
        "num_worlds": 6,
        "horizon_turns": 4,
        "max_rollout_steps": 120,
        "max_cands": 4,
        "opening_worlds": 10,
        "opening_horizon_turns": 6,
        "opening_max_cands": 6,
        "endgame_vp_thresh": -18,
        "endgame_worlds": 12,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.85,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.96,
        "min_cand_prob": 0.03,
        "frame_scope": 1,
        "prior_weight": 0.005,
        "halving_first_worlds": 0,
        "opp_reply_p_thresh": 0.80,
        "traj_val_turn": 0,
        "traj_val_weight": 0.0,
        "verify_extra_worlds": 0,
        "verify_t_thresh": 0.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "high": {
        **_U19_V43_COMMON,
        "num_worlds": 12,
        "horizon_turns": 16,
        "max_rollout_steps": 240,
        "opening_worlds": 16,
        "opening_horizon_turns": 14,
        "endgame_vp_thresh": -18,
        "endgame_worlds": 16,
        "skip_p1_thresh": 0.97,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.99,
        "halving_first_worlds": 4,
        "verify_extra_worlds": 0,
        "verify_t_thresh": 0.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "max": {
        **_U19_V43_COMMON,
        "num_worlds": 16,
        "horizon_turns": 18,
        "max_rollout_steps": 260,
        "opening_worlds": 24,
        "opening_horizon_turns": 16,
        "endgame_worlds": 24,
        "skip_p1_thresh": 0.975,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.99,
        "halving_first_worlds": 6,
        "verify_extra_worlds": 12,
        "verify_t_thresh": 2.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "ultra": {
        **_U19_V43_COMMON,
        "num_worlds": 16,
        "opening_worlds": 24,
        "endgame_worlds": 24,
        "horizon_turns": 18,
        "opening_horizon_turns": 16,
        "max_rollout_steps": 260,
        "halving_first_worlds": 6,
        "verify_extra_worlds": 12,
        "verify_t_thresh": 2.2,
        "verify_stage3_worlds": 16,
        "verify_stage3_t_thresh": 1.9,
    },
}

_PRESET_ALIASES = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "greedy": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "v43_fast": "high",
    "max": "max",
    "studentt_v64": "max",
    "v43_pro": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43_titan": "ultra",
    "titan": "ultra",
    "v43": "ultra",
}


def _default_research_roots() -> tuple[Path, Path, Path]:
    here = Path(__file__).resolve()
    # RT-19: Default to the exact same runtime `arknova` package as py_room_worker.py
    # so pickle.loads() never crosses diverged engine forks.
    runtime_root = here.parents[1]
    repo_root = here.parents[3]
    rs_repo = Path(
        os.environ.get("ARKNOVA_RS_U19_V43_ROOT")
        or os.environ.get("ARKOS_RS_V19_REPO")
        or str(repo_root / "macro-search" / "v43-mp")
    )
    rs_pkg = Path(os.environ.get("ARKNOVA_RS_U19_V43_PKG", str(rs_repo / "pylibs")))
    return runtime_root, rs_repo, rs_pkg


def _norm_key(k_json: str) -> str:
    return json.dumps(json.loads(k_json), separators=(",", ":"), ensure_ascii=False)


def _softmax(logits: np.ndarray) -> list[float]:
    if logits.size == 0:
        return []
    m = float(np.max(logits))
    exps = np.exp(logits.astype(np.float64) - m)
    z = float(np.sum(exps)) or 1.0
    return [float(x / z) for x in exps]


def _blend_leaf_value(vw: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    return 0.85 * vw.float().clamp(-1.0, 1.0) + 0.15 * torch.tanh(vm.float() / 20.0)


def _build_spec(preset: str, n_players: int, *, use_packed: bool, is_cuda: bool = False) -> dict[str, Any]:
    spec = dict(U19_MACRO_PRESETS[preset])
    spec["use_packed_obs"] = bool(use_packed)
    # RT-74 / RT-75: Enforce interactive wall-clock cap on `high` preset (2.5s GPU / 6.0s CPU).
    spec["time_budget_ms"] = (2500 if is_cuda else 6000) if preset == "high" else 0
    if int(n_players) >= 3:
        # RT-84: 3P/4P strictly disallow `privileged=True` (v17 privileged slots only fit 1 opponent);
        # use calibrated Pure-MC `V_obs` leaves (`privileged=False`, `obs_only=True`).
        spec["privileged"] = False
        spec["opp_reply_cands"] = 0
        spec["opp_pikl_eta"] = 0.0
        spec["me_next_cands"] = 0
    return spec


def _hydrate_research_state(st: Any) -> None:
    """Adapt a pickled work/runtime State instance to research/arknova expectations."""
    st.cached_options = None
    st._cached_legal = None
    st._enc_deck_cache = None
    st._enc_disc_cache = None
    st.cache_options = False
    st.log = None
    st.ledger = None
    for pl in st.players:
        if hasattr(pl, "_icons"):
            delattr(pl, "_icons")
        zoo = pl.zoo
        zoo._enc_map_cache = None
        if not hasattr(zoo, "_map_ver"):
            zoo._map_ver = 0
        if not hasattr(zoo, "_aquariums"):
            zoo._sync_masks()


def observe_v18_universal(
    state: Any,
    options: Sequence[Any],
    *,
    privileged: bool = False,
    max_seats: int = 4,
) -> dict[str, np.ndarray]:
    """Encode a 2P/3P/4P Python State with bit-exact 4-seat `v18_housing` matching `arknova-rs-u19`."""
    from arknova import cards as an_cards
    from arknova.rl import encode as enc17

    obs = enc17.observe(
        state,
        options,
        lookahead=False,
        privileged=bool(privileged),
        compact_maps=True,
        max_seats=int(max_seats),
        compact_option_cells=True,
        omit_option_effects=True,
    )
    se_old = obs["set_extras"]
    se_new = np.zeros((se_old.shape[0], se_old.shape[1] + 5), dtype=np.float32)
    se_new[:, : se_old.shape[1]] = se_old

    md_old = obs["maps_dyn"]
    md_new = np.zeros((md_old.shape[0], md_old.shape[1], md_old.shape[2] + 2), dtype=np.uint8)
    md_new[:, :, : md_old.shape[2]] = md_old

    frame = state.stack[-1]
    me_idx = int(frame.player)
    n_p = int(state.n)
    cidx = enc17.CELL_INDEX
    for s in range(n_p):
        seat_idx = (me_idx - s) % n_p
        pl = state.players[seat_idx]
        base = _ZOO_BASES_4P[s]
        bldg_by_id = {b.id: b for b in pl.zoo.buildings}
        bldg_cnt: dict[int, int] = {}
        bldg_ap: dict[int, int] = {}
        for cid, (bid, _spaces) in pl.housing.items():
            bldg_cnt[bid] = bldg_cnt.get(bid, 0) + 1
            ap = max(0, int(an_cards.player_card(pl, cid).get("appeal") or 0))
            bldg_ap[bid] = bldg_ap.get(bid, 0) + ap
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
        for b in pl.zoo.buildings:
            if not b.cells:
                continue
            acnt = min(255, bldg_cnt.get(b.id, 0))
            aap = min(255, bldg_ap.get(b.id, 0) // 2)
            for cell in b.cells:
                ci = cidx[cell]
                md_new[s, ci, 11] = acnt
                md_new[s, ci, 12] = aap

    obs["set_extras"] = se_new
    obs["maps_dyn"] = md_new
    return obs


def _scrub_for_perspective(state: Any, you: int, det_seed: int, state_mod: Any) -> Any:
    """RT-74 Zero-leak determinization from `you`'s perspective: preserves `you`'s real private cards
    and all publicly known cards, and deterministically resamples ALL hidden zones:
      1) Opponents' non-public `hand` cards + `deck` + `tucked` + `marine_pouches` + opponent `ab_pick` stack cards
      2) Unrevealed 6 `display` cards when `display_hidden` (Marine Worlds `action_draft`/`setup_keep`)
      3) Opponents' Map 10 `stored_cards` (non-public hidden storage)
      4) Opponents' `final_cards` + `final_deck` + `final_discard` + opponent `ab_resist` stack cards
      5) Opponents' `action_draft` private `packets` / `kept` / `required` / `final` / `pool`
      6) Re-seeds `sc.rng` from `det_seed` so the real match's RNG state never leaks.
    Preserves `state.stack` frame structure intact so `display_hidden` & mid-turn frames are NEVER clobbered!"""
    sc = state_mod.clone(state)
    rng = random.Random(det_seed)
    n_p = int(sc.n)

    # 1, 2 & 3. Hidden zoo deck + unrevealed display + opponents' hidden hand/stored/tucked/marine_pouches/ab_pick
    top_kind = sc.stack[-1].kind if sc.stack else ""
    display_hidden = (sc.ruleset == "marine" and top_kind in ("action_draft", "setup_keep"))
    unknown_zoo: list[str] = list(sc.deck)
    disp_slots: list[int] = []
    if display_hidden:
        for d_i, d_card in enumerate(sc.display):
            if d_card is not None:
                unknown_zoo.append(d_card)
                disp_slots.append(d_i)
    opp_hidden_counts: dict[int, tuple[list[str], int]] = {}
    opp_stored_counts: dict[int, int] = {}
    opp_tucked_counts: dict[int, int] = {}
    opp_pouch_shapes: dict[int, list[tuple[Any, int]]] = {}
    opp_ab_pick_frames: list[tuple[int, int]] = []
    for s in range(n_p):
        if s == you:
            continue
        pl = sc.players[s]
        pub_set = set(getattr(pl, "public_hand", ()) or ())
        kept_pub = [c for c in pl.hand if c in pub_set]
        hidden = [c for c in pl.hand if c not in pub_set]
        unknown_zoo.extend(hidden)
        opp_hidden_counts[s] = (kept_pub, len(hidden))
        stored = list(getattr(pl, "stored_cards", ()) or ())
        if stored:
            unknown_zoo.extend(stored)
            opp_stored_counts[s] = len(stored)
        tucked = list(getattr(pl, "tucked", ()) or ())
        if tucked:
            unknown_zoo.extend(tucked)
            opp_tucked_counts[s] = len(tucked)
        pouches = getattr(pl, "marine_pouches", None)
        if isinstance(pouches, dict) and pouches:
            shape: list[tuple[Any, int]] = []
            for p_host in sorted(pouches.keys(), key=str):
                p_cards = list(pouches[p_host] or ())
                if p_cards:
                    unknown_zoo.extend(p_cards)
                    shape.append((p_host, len(p_cards)))
            if shape:
                opp_pouch_shapes[s] = shape
    for fr_idx, fr in enumerate(sc.stack):
        if int(getattr(fr, "player", -1)) != you and getattr(fr, "kind", "") == "ab_pick":
            fr_data = getattr(fr, "data", None)
            if isinstance(fr_data, dict):
                fr_cards = list(fr_data.get("cards") or ())
                if fr_cards:
                    unknown_zoo.extend(fr_cards)
                    opp_ab_pick_frames.append((fr_idx, len(fr_cards)))
    unknown_zoo.sort()
    rng.shuffle(unknown_zoo)
    pos = 0
    if display_hidden:
        for d_i in disp_slots:
            sc.display[d_i] = unknown_zoo[pos]
            pos += 1
    for s, (kept_pub, n_hid) in opp_hidden_counts.items():
        dealt = unknown_zoo[pos : pos + n_hid]
        pos += n_hid
        sc.players[s].hand = kept_pub + dealt
    for s, n_st in opp_stored_counts.items():
        sc.players[s].stored_cards = unknown_zoo[pos : pos + n_st]
        pos += n_st
    for s, n_tk in opp_tucked_counts.items():
        sc.players[s].tucked = unknown_zoo[pos : pos + n_tk]
        pos += n_tk
    for s, shape in opp_pouch_shapes.items():
        new_pouches = dict(sc.players[s].marine_pouches)
        for p_host, n_pc in shape:
            new_pouches[p_host] = unknown_zoo[pos : pos + n_pc]
            pos += n_pc
        sc.players[s].marine_pouches = new_pouches
    for fr_idx, n_fc in opp_ab_pick_frames:
        sc.stack[fr_idx].data["cards"] = unknown_zoo[pos : pos + n_fc]
        pos += n_fc
    sc.deck = unknown_zoo[pos:]

    # 4. Hidden final scoring cards (opponents' final_cards + final_deck + final_discard + opponent ab_resist!)
    rng_f = random.Random(det_seed ^ 0x9E3779B97F4A7C15)
    unknown_fin: list[str] = list(sc.final_deck)
    n_fin_disc = len(getattr(sc, "final_discard", ()) or ())
    if n_fin_disc > 0:
        unknown_fin.extend(sc.final_discard)
    opp_fin_counts: dict[int, int] = {}
    opp_ab_resist_frames: list[tuple[int, int]] = []
    for s in range(n_p):
        if s == you:
            continue
        pl = sc.players[s]
        unknown_fin.extend(pl.final_cards)
        opp_fin_counts[s] = len(pl.final_cards)
    for fr_idx, fr in enumerate(sc.stack):
        if int(getattr(fr, "player", -1)) != you and getattr(fr, "kind", "") == "ab_resist":
            fr_data = getattr(fr, "data", None)
            if isinstance(fr_data, dict):
                fr_cards = list(fr_data.get("cards") or ())
                if fr_cards:
                    unknown_fin.extend(fr_cards)
                    opp_ab_resist_frames.append((fr_idx, len(fr_cards)))
    unknown_fin.sort()
    rng_f.shuffle(unknown_fin)
    fpos = 0
    for s, n_f in opp_fin_counts.items():
        sc.players[s].final_cards = unknown_fin[fpos : fpos + n_f]
        fpos += n_f
    for fr_idx, n_fr in opp_ab_resist_frames:
        sc.stack[fr_idx].data["cards"] = unknown_fin[fpos : fpos + n_fr]
        fpos += n_fr
    if n_fin_disc > 0:
        sc.final_discard = unknown_fin[fpos : fpos + n_fin_disc]
        fpos += n_fin_disc
    sc.final_deck = unknown_fin[fpos:]

    # 5. Opponents' private Marine Worlds action_draft packets / kept / required / final / pool
    ad = getattr(sc, "action_draft", None)
    if isinstance(ad, dict):
        rng_ad = random.Random(det_seed ^ 0xBF58476D1CE4E5B9)
        ad_pool: list[str] = list(ad.get("pool") or ())
        pkt_lens: dict[int, int] = {}
        kept_lens: dict[int, int] = {}
        req_present: dict[int, bool] = {}
        fin_lens: dict[int, int] = {}
        pkts = ad.get("packets") or []
        kepts = ad.get("kept") or []
        reqs = ad.get("required") or []
        fins = ad.get("final") or []
        for s in range(n_p):
            if s == you:
                continue
            if s < len(pkts) and pkts[s]:
                ad_pool.extend(pkts[s])
                pkt_lens[s] = len(pkts[s])
            if s < len(kepts) and kepts[s]:
                ad_pool.extend(kepts[s])
                kept_lens[s] = len(kepts[s])
            if s < len(reqs) and reqs[s]:
                ad_pool.append(reqs[s])
                req_present[s] = True
            if s < len(fins) and fins[s]:
                ad_pool.extend(fins[s])
                fin_lens[s] = len(fins[s])
        ad_pool.sort()
        rng_ad.shuffle(ad_pool)
        apos = 0
        for s, ln in pkt_lens.items():
            pkts[s] = ad_pool[apos : apos + ln]
            apos += ln
        for s, ln in kept_lens.items():
            kepts[s] = ad_pool[apos : apos + ln]
            apos += ln
        for s, has_req in req_present.items():
            if has_req and apos < len(ad_pool):
                reqs[s] = ad_pool[apos]
                apos += 1
        for s, ln in fin_lens.items():
            fins[s] = ad_pool[apos : apos + ln]
            apos += ln
        if "pool" in ad:
            ad["pool"] = ad_pool[apos:]

    # 6. Reseed state RNG from `det_seed` so future draws/shuffles never leak real-match RNG state.
    if hasattr(sc, "rng"):
        sc.rng = random.Random(det_seed ^ 0xD1B54A32D192ED03)
    return sc


def _u19_rank_summary(val: float, n_players: int) -> tuple[float, float, float]:
    """Exact k-way elimination piecewise-linear anchor mapping Zero-Sum Hybrid Rank -> (p1, exp_rank, slot_min)."""
    n = max(2, int(n_players))
    if n == 2:
        v = max(-1.0, min(1.0, float(val)))
        p1 = 0.5 * (v + 1.0)
        return (p1, 2.0 - p1, -1.0)
    if n == 3:
        s_min = -0.7
        v = max(s_min, min(1.0, float(val)))
        p1 = (v + 0.7) / 2.1 if v <= 0.35 else (v + 0.3) / 1.3
        if v <= 0.0:
            er = 2.0 - (v / 0.7)
        elif v <= 0.35:
            er = 2.0 - 0.5 * (v / 0.35)
        else:
            er = 1.5 - 0.5 * ((v - 0.35) / 0.65)
        return (max(0.0, min(1.0, p1)), max(1.0, min(3.0, er)), s_min)
    s_min = -0.6
    v = max(s_min, min(1.0, float(val)))
    t2 = 7.0 / 15.0
    if v <= 0.2:
        p1 = (v + 0.6) / 2.4
    elif v <= t2:
        p1 = (1.0 / 3.0) + (v - 0.2) * (5.0 / 8.0)
    else:
        p1 = (v + 1.0 / 15.0) / (16.0 / 15.0)
    if v <= 0.0:
        er = 2.5 - 1.5 * (v / 0.6)
    elif v <= 0.2:
        er = 2.5 - 0.5 * (v / 0.2)
    elif v <= t2:
        er = 2.0 - 0.5 * ((v - 0.2) / (t2 - 0.2))
    else:
        er = 1.5 - 0.5 * ((v - t2) / (1.0 - t2))
    return (max(0.0, min(1.0, p1)), max(1.0, min(4.0, er)), s_min)


def _terminal_hybrid_rank(st: Any, seat: int) -> tuple[float, float, float]:
    """Exact terminal Zero-Sum Hybrid Rank value, winrate, and rank for finished game `st`."""
    n_p = int(st.n)
    slots = (
        [1.0, -1.0]
        if n_p == 2
        else ([1.0, -0.3, -0.7] if n_p == 3 else [1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0])
    )
    scores = list(getattr(st, "scores", None) or [0] * n_p)
    projs = [int(getattr(pl, "projects_supported", 0)) for pl in st.players]
    keys = [(int(scores[i]), int(projs[i])) for i in range(n_p)]
    my_k = keys[seat]
    better = sum(1 for k in keys if k > my_k)
    tied = sum(1 for k in keys if k == my_k)
    val = sum(slots[better : better + tied]) / float(max(1, tied))
    winrate = (1.0 / float(tied)) if better == 0 else 0.0
    exp_rank = float(better) + 0.5 * float(tied + 1)
    return float(val), float(winrate), float(exp_rank)


def _bring_simultaneous_seat_py(st: Any, seat: int) -> bool:
    """Mirror Rust `bring_simultaneous_to_top` on a Python State clone without clobbering frame kind."""
    if st.over or not st.stack:
        return False
    top_kind = st.stack[-1].kind
    if top_kind not in ("action_draft", "setup_keep", "discard_hand", "discard_final"):
        return int(st.stack[-1].player) == int(seat)
    if int(st.stack[-1].player) == int(seat):
        return True
    idx = len(st.stack) - 1
    while idx >= 0 and st.stack[idx].kind == top_kind:
        if int(st.stack[idx].player) == int(seat):
            fr = st.stack.pop(idx)
            st.stack.append(fr)
            return True
        idx -= 1
    return False


def main() -> None:
    def_oracle, def_rs, def_pkg = _default_research_roots()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)  # accepted for CLI backward compatibility
    parser.add_argument("--repo", default=str(def_oracle))
    parser.add_argument("--rs-repo", default=str(def_rs))
    parser.add_argument("--arknova-rs-pkg", default=str(def_pkg))
    args = parser.parse_args()

    oracle_repo = Path(args.repo).resolve()
    rs_repo = Path(args.rs_repo).resolve()
    rs_pkg = Path(args.arknova_rs_pkg).resolve()
    os.environ["ARKNOVA_ORACLE_ROOT"] = str(oracle_repo)
    os.environ["ARKNOVA_RS_ROOT"] = str(rs_repo)
    for p in (str(oracle_repo), str(rs_repo), str(rs_pkg)):
        if p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(rs_pkg))
    sys.path.insert(1, str(rs_repo))
    sys.path.insert(2, str(oracle_repo))

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    if args.device == "cpu":
        torch.set_num_threads(max(1, min(int(args.threads), os.cpu_count() or 4)))

    import arknova_rs
    from arknova import engine, state as S
    from arknova.rl import encode as enc17
    from python.ppo import model_ppo
    from python.ppo.buffers import PinnedStagingBuffer

    if not hasattr(arknova_rs, "MacroSearcher"):
        raise RuntimeError(f"arknova_rs 缺少 MacroSearcher（请检查隔离扩展 {rs_pkg}）")

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    use_bf16 = bool(is_cuda and torch.cuda.is_bf16_supported())
    max_bs = 2048 if is_cuda else 512

    net, _meta = model_ppo.load_ppo_checkpoint(str(args.checkpoint), device, use_ema=True)
    net.eval()

    enc_ver = int(getattr(net, "encoder_version", 0))
    max_seats = int(getattr(net, "max_seats", 0))
    assume_full = bool(getattr(net, "assume_full_seats", True))
    if enc_ver != 18 or max_seats != 4 or assume_full:
        raise RuntimeError(
            f"Arkos 1.9 Universal 600M 校验失败: encoder_version={enc_ver}, "
            f"max_seats={max_seats}, assume_full_seats={assume_full}"
        )
    if not getattr(net, "use_obs_value", False) or getattr(net, "obs_value_trunk", None) is None:
        raise RuntimeError("Arkos 1.9 Universal 600M 缺少已校准的 V_obs 价值头")

    use_packed = hasattr(arknova_rs.MacroSearcher, "next_batch_into")
    staging_buf: PinnedStagingBuffer | None = (
        PinnedStagingBuffer(
            max_bs,
            encoder_version=18,
            max_seats=4,
            privileged=True,
            option_cap=max(65536, max_bs * 64),
            pin_memory=is_cuda,
        )
        if use_packed
        else None
    )

    pol_keys = tuple(model_ppo.UNPACKED_POL_KEYS)
    val_world_keys = tuple(
        k
        for k in (tuple(model_ppo.UNPACKED_POL_KEYS) + tuple(model_ppo.PRIV_KEYS))
        if not k.startswith("option_") and k not in ("counts", "owner")
    )
    val_obs_keys = tuple(
        k for k in model_ppo.UNPACKED_POL_KEYS if not k.startswith("option_") and k not in ("counts", "owner")
    )
    empty_f32 = np.zeros(0, dtype=np.float32)

    def _to_tensors(batch: dict[str, Any], keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
        tb: dict[str, torch.Tensor] = {}
        counts = batch.get("counts")
        n = int(len(counts)) if counts is not None else 0
        for k in keys:
            if k == "owner" and k not in batch and counts is not None:
                arr = np.repeat(np.arange(n, dtype=np.int64), counts)
            elif k in batch and batch[k] is not None:
                arr = np.ascontiguousarray(batch[k])
            else:
                continue
            t = torch.from_numpy(arr)
            if k != "maps_dyn":
                t = t.to(torch.int64 if k in _INT_KEYS else torch.float32)
            if is_cuda:
                t = t.pin_memory().to(device, non_blocking=True)
            tb[k] = t
        return tb

    def _forward_unpacked_policy_only(batch: dict[str, Any], pk: int) -> np.ndarray:
        tb = _to_tensors(batch, pol_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logp, _, _ = net.forward_act(tb, pack_len=pk, need_value=False)
        return np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_unpacked_value_only(batch: dict[str, Any], pk: int, *, obs_only: bool) -> np.ndarray:
        tb = _to_tensors(batch, val_obs_keys if obs_only else val_world_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            vw, vm = net.forward_value(tb, pack_len=pk, obs_only=obs_only)
            out = vw.float().clamp(-1.0, 1.0) if obs_only else _blend_leaf_value(vw, vm)
        return np.ascontiguousarray(out.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_unpacked_policy_value(batch: dict[str, Any], pk: int, *, obs_only: bool) -> tuple[np.ndarray, np.ndarray]:
        keys = pol_keys if obs_only else (pol_keys + tuple(model_ppo.PRIV_KEYS))
        tb = _to_tensors(batch, keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if obs_only:
                cards, card_tok, inputs, actor_cells, p_opt_slots = net._encode_state(tb, pack_len=pk)
                pol_s = net.policy_trunk(inputs)
                logp, _, _ = net._score_options(
                    tb, cards, card_tok, pol_s, actor_cells, p_opt_slots, return_entropy=False
                )
                o_state = net.obs_value_trunk(inputs)
                vw, _ = net.value_from_logits(
                    net.obs_val_head(o_state), net.obs_mgn_head(o_state), batch=tb
                )
                val_t = vw.float().clamp(-1.0, 1.0)
            else:
                logp, vw, vm = net.forward_act(tb, pack_len=pk, need_value=True)
                val_t = _blend_leaf_value(vw, vm)
        return (
            np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(val_t.reshape(-1).cpu().numpy(), dtype=np.float32),
        )

    def _forward_packed_policy_only(buf: PinnedStagingBuffer, n: int, m: int, pk: int) -> np.ndarray:
        tb = buf.to_gpu(device, n=n, m=m, pack_len=pk, include_priv=False, include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logp, _, _ = net.forward_act(tb, pack_len=pk, need_value=False)
        return np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_packed_value_only(buf: PinnedStagingBuffer, n: int, pk: int, *, obs_only: bool = False) -> np.ndarray:
        tb = buf.to_gpu(device, n=n, m=0, pack_len=pk, include_priv=(not obs_only), include_options=False)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            vw, vm = net.forward_value(tb, pack_len=pk, obs_only=obs_only)
            v_leaf = vw.float().clamp(-1.0, 1.0) if obs_only else _blend_leaf_value(vw, vm)
        return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_packed_policy_value(
        buf: PinnedStagingBuffer, n: int, m: int, pk: int, *, obs_only: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        tb = buf.to_gpu(device, n=n, m=m, pack_len=pk, include_priv=(not obs_only), include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if obs_only:
                cards, card_tok, inputs, actor_cells, p_opt_slots = net._encode_state(tb, pack_len=pk)
                pol_s = net.policy_trunk(inputs)
                logp, _, _ = net._score_options(
                    tb, cards, card_tok, pol_s, actor_cells, p_opt_slots, return_entropy=False
                )
                o_state = net.obs_value_trunk(inputs)
                vw, _ = net.value_from_logits(
                    net.obs_val_head(o_state), net.obs_mgn_head(o_state), batch=tb
                )
                v_leaf = vw.float().clamp(-1.0, 1.0)
            else:
                logp, vw, vm = net.forward_act(tb, pack_len=pk, need_value=True)
                v_leaf = _blend_leaf_value(vw, vm)
        return (
            np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32),
        )

    def _root_obs_value(env: Any) -> float:
        vb = env.encode_v17(
            privileged=False,
            max_seats=4,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
        )
        vpk = int(vb.pop("pack_len"))
        return float(_forward_unpacked_value_only(vb, vpk, obs_only=True)[0])

    def _eval_multiseat_debiased_vobs(
        st: Any,
        you: int,
        *,
        k_worlds: int = 4,
        det_seed: int = 20261221,
    ) -> dict[str, Any]:
        """Strictly zero-leak, stack-preserving calibrated pure-MC V_obs evaluation from `you`'s perspective.

        - NEVER clobbers `sc.stack = [Frame("turn", s)]` (preserves `display_hidden` during setup/draft,
          preserves mid-turn sub-actions, and preserves first-player tempo!).
        - When `you` is to move (or waiting in a simultaneous phase): evaluates pure-MC calibrated
          `V_obs(you)` directly on the scrubbed state (0 private leak across all 4 opponent zones!).
        - When opponents are to move: determinizes K scrubbed worlds, advances opponents via batched
          0-sim policy until `to_move == you` or `over`, and evaluates the EXACT SAME `V_obs(you)` head!
        """
        t_ev0 = time.perf_counter()
        n_p = int(st.n)
        you_i = max(0, min(n_p - 1, int(you)))
        slot_min = -1.0 if n_p == 2 else (-0.7 if n_p == 3 else -0.6)
        if st.over:
            val_t, wr_t, er_t = _terminal_hybrid_rank(st, you_i)
            wall_ms = round((time.perf_counter() - t_ev0) * 1000.0, 2)
            return {
                "val": val_t,
                "winrate": wr_t,
                "exp_rank": er_t,
                "slot_min": slot_min,
                "raw_bias": 0.0,
                "n_players": n_p,
                "v_obs": {
                    "winrate": round(wr_t, 5),
                    "v_win_mean": round(val_t, 5),
                    "exp_rank": round(er_t, 3),
                    "raw_bias": 0.0,
                    "source": "terminal",
                    "det_worlds": 0,
                },
                "wall_ms": wall_ms,
            }

        # Always scrub opponents' 4 private zones first so ZERO opponent bits can ever enter observation!
        sc0 = _scrub_for_perspective(st, you_i, int(det_seed), S)
        can_act_now = bool(sc0.stack and int(sc0.stack[-1].player) == you_i)
        if not can_act_now and _bring_simultaneous_seat_py(sc0, you_i):
            can_act_now = True

        dummy_opts = [S.Option(("break",))]
        if can_act_now:
            obs0 = observe_v18_universal(sc0, dummy_opts, privileged=False, max_seats=4)
            col_b = {k_n: np.ascontiguousarray(obs0[k_n][None, ...]) for k_n in val_obs_keys}
            pk_v = max(1, int((col_b["sets"] > 0).sum(axis=1).max()))
            v_val = float(_forward_unpacked_value_only(col_b, pk_v, obs_only=True)[0])
            v_val = max(slot_min, min(1.0, v_val))
            wr, er, _ = _u19_rank_summary(v_val, n_p)
            wall_ms = round((time.perf_counter() - t_ev0) * 1000.0, 2)
            return {
                "val": v_val,
                "winrate": wr,
                "exp_rank": er,
                "slot_min": slot_min,
                "raw_bias": 0.0,
                "n_players": n_p,
                "v_obs": {
                    "winrate": round(wr, 5),
                    "v_win_mean": round(v_val, 5),
                    "exp_rank": round(er, 3),
                    "raw_bias": 0.0,
                    "source": "v_obs_pure_mc",
                    "det_worlds": 1,
                },
                "wall_ms": wall_ms,
            }

        # Non-acting seat: roll opponents forward in K cleanly scrubbed worlds using batched 0-sim policy
        # until `to_move == you_i` or `over`, then evaluate the EXACT SAME `V_obs(you_i)` head!
        kw = max(1, int(k_worlds))
        worlds = [
            _scrub_for_perspective(
                st,
                you_i,
                (int(det_seed) ^ ((wi + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF,
                S,
            )
            for wi in range(kw)
        ]
        max_roll_steps = 24 * max(1, n_p - 1)
        for _ in range(max_roll_steps):
            step_worlds: list[tuple[int, list[Any], dict[str, Any]]] = []
            stepped_any = False
            for wi, w in enumerate(worlds):
                if w.over or not w.stack:
                    continue
                if int(w.stack[-1].player) == you_i:
                    continue
                if _bring_simultaneous_seat_py(w, you_i):
                    continue
                w_opts = engine.legal_options(w)
                if not w_opts:
                    continue
                if len(w_opts) == 1:
                    engine.step(w, w_opts[0].key)
                    stepped_any = True
                    continue
                w_obs = observe_v18_universal(w, w_opts, privileged=False, max_seats=4)
                step_worlds.append((wi, w_opts, w_obs))
            if not step_worlds:
                if not stepped_any:
                    break
                continue
            col_s = enc17.collate([x[2] for x in step_worlds])
            pk_s = max(1, int((col_s["sets"] > 0).sum(axis=1).max()))
            logits_s = _forward_unpacked_policy_only(col_s, pk_s)
            off = 0
            for wi, w_opts, _ in step_worlds:
                n_o = len(w_opts)
                seg = logits_s[off : off + n_o]
                off += n_o
                best_a = int(np.argmax(seg)) if seg.size else 0
                engine.step(worlds[wi], w_opts[best_a].key)

        v_samples: list[float] = []
        wr_samples: list[float] = []
        er_samples: list[float] = []
        obs_eval: list[dict[str, Any]] = []
        eval_is_you: list[bool] = []
        for w in worlds:
            if w.over:
                vt, wt, ert = _terminal_hybrid_rank(w, you_i)
                v_samples.append(vt)
                wr_samples.append(wt)
                er_samples.append(ert)
            else:
                at_you = bool(w.stack and int(w.stack[-1].player) == you_i)
                obs_eval.append(observe_v18_universal(w, dummy_opts, privileged=False, max_seats=4))
                eval_is_you.append(at_you)
        if obs_eval:
            col_e = {k_n: np.ascontiguousarray(np.stack([o[k_n] for o in obs_eval], axis=0)) for k_n in val_obs_keys}
            pk_e = max(1, int((col_e["sets"] > 0).sum(axis=1).max()))
            v_arr = _forward_unpacked_value_only(col_e, pk_e, obs_only=True)
            for idx_e, at_you in enumerate(eval_is_you):
                raw_v = float(v_arr[idx_e])
                if not at_you and n_p == 2:
                    raw_v = -raw_v
                elif not at_you:
                    raw_v = max(slot_min, min(1.0, -raw_v / float(n_p - 1)))
                v_c = max(slot_min, min(1.0, raw_v))
                w_c, e_c, _ = _u19_rank_summary(v_c, n_p)
                v_samples.append(v_c)
                wr_samples.append(w_c)
                er_samples.append(e_c)
        val_m = float(np.mean(v_samples)) if v_samples else 0.0
        wr_m = float(np.mean(wr_samples)) if wr_samples else (1.0 / float(n_p))
        er_m = float(np.mean(er_samples)) if er_samples else (0.5 * float(n_p + 1))
        wall_ms = round((time.perf_counter() - t_ev0) * 1000.0, 2)
        return {
            "val": val_m,
            "winrate": wr_m,
            "exp_rank": er_m,
            "slot_min": slot_min,
            "raw_bias": 0.0,
            "n_players": n_p,
            "v_obs": {
                "winrate": round(wr_m, 5),
                "v_win_mean": round(val_m, 5),
                "exp_rank": round(er_m, 3),
                "raw_bias": 0.0,
                "source": "expected_vobs_zero_leak",
                "det_worlds": kw,
            },
            "wall_ms": wall_ms,
        }

    # Warm up ROCm bf16 policy + V_obs + V_world kernels once at startup to eliminate first-move cold latency.
    if is_cuda:
        try:
            warm_env = arknova_rs.ParityEnv(
                seed=0,
                use_py_rng=True,
                map_name="map0",
                n_players=2,
                ruleset="marine",
                marine_draft=True,
                peaceful=False,
                promo_packs="none",
            )
            wb = warm_env.encode_v17(
                privileged=True,
                max_seats=4,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            wpk = int(wb.pop("pack_len"))
            _ = _forward_unpacked_policy_value(wb, wpk, obs_only=True)
            _ = _forward_unpacked_value_only(wb, wpk, obs_only=False)
            torch.cuda.synchronize(device)
        except Exception:
            pass

    # room_code -> (cfg_key, synced_steps, ParityEnv)
    # synced_steps elements are `(seat_or_none, norm_key_json, frame_tag)`.
    env_cache: OrderedDict[str, tuple[tuple[Any, ...], list[tuple[int | None, str, str]], Any]] = OrderedDict()
    cache_max = 16

    _EQUIV_MERGE_FRAMES = frozenset({"marine_reef_order", "marine_project_reward_order", "token"})
    _EQUIV_MERGE_PREFIXES = ('["reef",', '["project"', '["cube"', '["token",')

    def _parse_steps(req_obj: dict[str, Any]) -> list[tuple[int | None, str, str]]:
        raw_steps = req_obj.get("history_steps")
        if isinstance(raw_steps, list):
            out: list[tuple[int | None, str, str]] = []
            for item in raw_steps:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    tag = str(item[2]) if len(item) >= 3 and item[2] is not None else ""
                    out.append((int(item[0]), _norm_key(str(item[1])), tag))
                elif isinstance(item, dict):
                    s = item.get("seat")
                    tag = str(item.get("tag") or "")
                    out.append((int(s) if s is not None else None, _norm_key(str(item.get("key") or "")), tag))
            return out
        return [(None, _norm_key(str(k)), "") for k in (req_obj.get("history_keys") or [])]

    def _new_u19_env(
        seed: int,
        n_players: int,
        ruleset: str,
        marine_draft: bool,
        peaceful: bool,
        seat_maps: tuple[str, ...],
        promo_spec: str,
        merge_effect_choices: bool,
    ) -> Any:
        try:
            return arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=seat_maps[0],
                seat_maps=list(seat_maps),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                promo_packs=promo_spec,
                merge_effect_choices=bool(merge_effect_choices),
            )
        except TypeError:
            return arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=seat_maps[0],
                seat_maps=list(seat_maps),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                promo_packs=promo_spec,
            )

    def _sync_env(
        code: str,
        seed: int,
        n_players: int,
        ruleset: str,
        marine_draft: bool,
        peaceful: bool,
        seat_maps: tuple[str, ...],
        promo_packs: list[str],
        norm_steps: list[tuple[int | None, str, str]],
        merge_effect_choices: bool = False,
    ) -> Any:
        promo_spec = ",".join(sorted({str(p).strip().lower() for p in promo_packs if str(p).strip()})) or "none"
        cfg_key = (
            int(seed),
            int(n_players),
            str(ruleset),
            bool(marine_draft),
            bool(peaceful),
            tuple(str(m) for m in seat_maps),
            promo_spec,
            bool(merge_effect_choices),
        )
        entry = env_cache.get(code)
        env = None
        synced: list[tuple[int | None, str, str]] = []
        if entry is not None:
            prev_cfg, prev_hist, prev_env = entry
            if prev_cfg == cfg_key and len(prev_hist) <= len(norm_steps) and norm_steps[: len(prev_hist)] == prev_hist:
                env = prev_env
                synced = prev_hist
                env_cache.move_to_end(code)
        if env is None:
            env = _new_u19_env(
                seed=int(seed),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                seat_maps=seat_maps,
                promo_spec=promo_spec,
                merge_effect_choices=bool(merge_effect_choices),
            )
            synced = []
        for s_seat, k, tag in norm_steps[len(synced) :]:
            # RT-88 (EXTRA-8) defense-in-depth: skip source-tagged or Oracle-auto-resolved UI confirmation
            # steps before calling `step_by_key_json` (never via post-hoc try/except on `["done"]`!).
            if tag.startswith("skip:"):
                continue
            cur_kind = (
                str(env.top_frame_kind() or "")
                if (not env.is_over() and hasattr(env, "top_frame_kind"))
                else ""
            )
            base_tag = tag.split(":", 1)[0] if tag else ""
            if (
                base_tag in ("marine_reef_order", "marine_project_reward_order")
                and cur_kind != base_tag
                and not k.startswith('["use_track_tile"')
            ):
                continue
            if base_tag == "act_association" and k == '["done"]' and cur_kind != "act_association":
                continue
            if not base_tag and cur_kind not in ("marine_reef_order", "marine_project_reward_order"):
                if k in ('["cube"]', '["project",0]') or (
                    k.startswith('["reef",') and k.endswith(",0]")
                ):
                    continue
            if s_seat is not None and not env.is_over() and int(env.to_move()) != int(s_seat):
                if hasattr(env, "bring_simultaneous_to_top"):
                    env.bring_simultaneous_to_top(int(s_seat))
            try:
                env.step_by_key_json(k)
            except ValueError as step_exc:
                msg = str(step_exc)
                if k == '["cube"]' and "illegal option JSON" in msg:
                    # `runtime/arknova/marine.py` retains a trailing 1-option `("cube",)` step after
                    # `("project",)`, whereas `arknova-rs-u19` auto-runs `MarineProjectCube`.
                    continue
                if k == '["done"]' and merge_effect_choices and "illegal option JSON" in msg:
                    # RT-27: Only expand strictly order-equivalent merged frames (marine_reef_order,
                    # marine_project_reward_order, token) belonging to the same actor; NEVER blind-click
                    # arbitrary frames! Abort to honest fallback if any non-equivalent frame appears.
                    cur_kind = str(env.top_frame_kind() or "")
                    if cur_kind in _EQUIV_MERGE_FRAMES and not env.is_over():
                        orig_actor = int(env.to_move())
                        expanded = False
                        for _ in range(16):
                            if env.is_over() or str(env.top_frame_kind() or "") != cur_kind or int(env.to_move()) != orig_actor:
                                break
                            lkeys = [_norm_key(lk) for lk in (env.legal_keys_json() or [])]
                            if not lkeys or not all(lk.startswith(_EQUIV_MERGE_PREFIXES) for lk in lkeys):
                                raise ValueError(f"Non-equivalent option inside merged {cur_kind}: {lkeys[:3]}")
                            env.step_by_key_json(lkeys[0])
                            expanded = True
                        if expanded and (env.is_over() or str(env.top_frame_kind() or "") != cur_kind):
                            continue
                raise
        env_cache[code] = (cfg_key, norm_steps, env)
        env_cache.move_to_end(code)
        while len(env_cache) > cache_max:
            env_cache.popitem(last=False)
        return env

    so_path_u19 = str(getattr(arknova_rs, "__file__", ""))
    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
                "model": "arkos-1.9-universal-600m",
                "soPath": so_path_u19,
                "encoderVersion": enc_ver,
                "maxSeats": max_seats,
                "assumeFullSeats": assume_full,
                "packed": use_packed,
                "hipGraph": False,
                "searchVersion": "v4.3/v4.3-MP",
            }
        )
        + "\n"
    )
    sys.stdout.flush()

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op == "ping":
                resp: dict[str, Any] = {
                    "ok": True,
                    "device": str(device),
                    "model": "arkos-1.9-universal-600m",
                    "soPath": so_path_u19,
                    "packed": use_packed,
                    "hipGraph": False,
                    "searchVersion": "v4.3/v4.3-MP",
                }
            elif op == "macro_choose":
                code = str(req.get("code") or "")
                seed = int(req.get("seed") or 0)
                n_players = int(req.get("n_players") or 2)
                ruleset = str(req.get("ruleset") or "marine")
                marine_draft = bool(req.get("marine_draft", False))
                peaceful = bool(req.get("peaceful", False))
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == n_players:
                    seat_maps = tuple(str(m) for m in raw_sm)
                else:
                    seat_maps = (str(req.get("map_name") or "map0"),) * n_players
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                norm_steps = _parse_steps(req)
                caller_keys = [str(k) for k in (req.get("caller_keys") or [])]
                actor = int(req.get("actor", 0))
                raw_preset = str(req.get("preset") or "high").strip().lower()
                preset = _PRESET_ALIASES.get(raw_preset, "high")
                raw_det = req.get("det_seed")
                if raw_det is None:
                    det_seed = (20261216 ^ ((seed * 131 + len(norm_steps)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                else:
                    det_seed = int(raw_det) & 0xFFFFFFFFFFFFFFFF

                try:
                    env = _sync_env(
                        code,
                        seed,
                        n_players,
                        ruleset,
                        marine_draft,
                        peaceful,
                        seat_maps,
                        promo_packs,
                        norm_steps,
                        merge_effect_choices=bool(req.get("merge_effect_choices", False)),
                    )
                except Exception as sync_exc:
                    resp = {"ok": True, "fallback": True, "reason": f"ParityEnv sync failed: {sync_exc}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if env.is_over():
                    resp = {"ok": True, "fallback": True, "reason": "game is over"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                work_env = env
                if int(work_env.to_move()) != actor:
                    if hasattr(work_env, "clone_env") and hasattr(work_env, "bring_simultaneous_to_top"):
                        work_env = work_env.clone_env()
                        work_env.bring_simultaneous_to_top(actor)

                if work_env.is_over() or int(work_env.to_move()) != actor:
                    resp = {
                        "ok": True,
                        "fallback": True,
                        "reason": f"actor/over mismatch (over={work_env.is_over()} to_move={work_env.to_move() if not work_env.is_over() else -1} actor={actor})",
                    }
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                rs_keys = [_norm_key(k) for k in work_env.legal_keys_json()]
                caller_norm = [_norm_key(k) for k in caller_keys]
                caller_idx_by_key = {k: i for i, k in enumerate(caller_norm)}
                if len(rs_keys) != len(caller_norm) or set(rs_keys) != set(caller_norm):
                    resp = {
                        "ok": True,
                        "fallback": True,
                        "reason": f"legal_keys mismatch (rs={len(rs_keys)} py={len(caller_norm)})",
                    }
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if preset == "low" or len(rs_keys) <= 1:
                    pb = work_env.encode_v17(
                        privileged=False,
                        max_seats=4,
                        compact_option_cells=True,
                        omit_option_effects=True,
                        v18_housing=True,
                    )
                    ppk = int(pb.pop("pack_len"))
                    logits, vals = _forward_unpacked_policy_value(pb, ppk, obs_only=True)
                    rs_probs = _softmax(logits)
                    val = float(vals[0]) if vals.size else 0.0
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_caller_idx = max(range(len(caller_probs)), key=caller_probs.__getitem__) if caller_probs else 0
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "preset": "low",
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "searched": False,
                        "verified": False,
                    }
                else:
                    spec = _build_spec(preset, n_players, use_packed=use_packed, is_cuda=is_cuda)
                    searcher = arknova_rs.MacroSearcher(
                        work_env,
                        spec,
                        det_seed=det_seed,
                        num_threads=int(args.threads),
                        max_batch_size=max_bs,
                    )
                    if use_packed and staging_buf is not None:
                        while not searcher.is_done():
                            while True:
                                try:
                                    nxt_p = searcher.next_batch_into(staging_buf.rust_dict)
                                    break
                                except BufferError as exc:
                                    msg = str(exc)
                                    if "option buffer overflow" not in msg and "M=" not in msg:
                                        raise
                                    m_match = _OPT_OVERFLOW_RE.search(msg)
                                    needed = int(m_match.group(1)) if m_match else (staging_buf.option_cap * 2)
                                    staging_buf.ensure_option_cap(needed)
                            if nxt_p is None:
                                break
                            bkind, bs, tot_opts, pk, priv_flag = nxt_p
                            leaf_obs_only = not bool(priv_flag)
                            if bkind == "policy":
                                l_np = _forward_packed_policy_only(staging_buf, bs, tot_opts, pk)
                                v_np = empty_f32
                            elif bkind == "value":
                                l_np = empty_f32
                                v_np = _forward_packed_value_only(staging_buf, bs, pk, obs_only=leaf_obs_only)
                            else:
                                l_np, v_np = _forward_packed_policy_value(staging_buf, bs, tot_opts, pk, obs_only=leaf_obs_only)
                            searcher.submit_evals(l_np, v_np)
                    else:
                        leaf_obs_only = not bool(spec.get("privileged", True))
                        while not searcher.is_done():
                            nxt = searcher.next_batch()
                            if nxt is None:
                                break
                            bkind, batch = nxt
                            pk = int(batch.pop("pack_len"))
                            if bkind == "policy":
                                l_np = _forward_unpacked_policy_only(batch, pk)
                                v_np = empty_f32
                            elif bkind == "value":
                                l_np = empty_f32
                                v_np = _forward_unpacked_value_only(batch, pk, obs_only=leaf_obs_only)
                            else:
                                l_np, v_np = _forward_unpacked_policy_value(batch, pk, obs_only=leaf_obs_only)
                            searcher.submit_evals(l_np, v_np)
                    res = searcher.result()
                    rs_probs = [float(x) for x in res["root_probs"]]
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_rs_key = _norm_key(str(res["chosen_key_json"]))
                    chosen_caller_idx = caller_idx_by_key[chosen_rs_key]
                    mapped_cands: list[int] = []
                    mapped_scores: list[float] = []
                    for ri, sc in zip(res.get("cands") or [], res.get("cand_scores") or []):
                        ri_int = int(ri)
                        if 0 <= ri_int < len(rs_keys):
                            ci = caller_idx_by_key.get(rs_keys[ri_int])
                            if ci is not None:
                                mapped_cands.append(ci)
                                mapped_scores.append(float(sc))
                    best_sc = res.get("best_score")
                    v_obs_val = _root_obs_value(work_env)
                    v_obs_dict: dict[str, Any] | None = None
                    raw_bias = 0.0
                    if req.get("state_b64"):
                        try:
                            st_root = pickle.loads(base64.b64decode(req["state_b64"]))
                            _hydrate_research_state(st_root)
                            deb = _eval_multiseat_debiased_vobs(st_root, actor, k_worlds=4, det_seed=det_seed)
                            v_obs_val = float(deb["val"])
                            v_obs_dict = deb["v_obs"]
                            raw_bias = float(deb["raw_bias"])
                        except Exception:
                            pass
                    # RT-74: Do NOT collapse `best_score` back into `v_obs_val` via `raw_bias = best_sc - v_obs_val`.
                    # `val` carries calibrated zero-leak `V_obs` while `best_score`/`cand_scores` report true MacroSearch Q.
                    val = float(v_obs_val)
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "preset": preset,
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "best_score": float(best_sc) if best_sc is not None else None,
                        "v_obs_val": float(v_obs_val),
                        "v_obs": v_obs_dict,
                        "raw_bias": round(float(raw_bias), 4),
                        "cands": mapped_cands,
                        "cand_scores": mapped_scores,
                        "searched": bool(res["searched"]),
                        "verified": bool(res["verified"]),
                    }
            elif op == "batch_choose":
                items = req.get("items") or []
                results: list[dict[str, Any]] = [{"probs": [], "val": 0.0} for _ in items]
                valid_entries: list[tuple[int, Any, dict[str, Any], int, int]] = []
                for idx_item, item in enumerate(items):
                    st = pickle.loads(base64.b64decode(item["state_b64"]))
                    caller_keys = pickle.loads(base64.b64decode(item["caller_keys_b64"]))
                    _hydrate_research_state(st)
                    res_opts = engine.legal_options(st)
                    key_to_res = {o.key: o for o in res_opts}
                    eval_opts = [key_to_res.get(k, S.Option(k)) for k in caller_keys]
                    if not eval_opts:
                        continue
                    obs = observe_v18_universal(st, eval_opts, privileged=False, max_seats=4)
                    actor_i = int(st.stack[-1].player) if st.stack else 0
                    valid_entries.append((idx_item, st, obs, len(eval_opts), actor_i))
                chunk_size = 24
                for start_i in range(0, len(valid_entries), chunk_size):
                    chunk = valid_entries[start_i:start_i + chunk_size]
                    col = enc17.collate([c[2] for c in chunk])
                    pk = max(1, int((col["sets"] > 0).sum(axis=1).max()))
                    logits, vals = _forward_unpacked_policy_value(col, pk, obs_only=True)
                    off = 0
                    for ci, (orig_idx, st_i, _obs, n_opt, actor_i) in enumerate(chunk):
                        seg = logits[off:off + n_opt]
                        off += n_opt
                        probs_list = _softmax(seg)
                        val_i = float(vals[ci]) if ci < vals.size else 0.0
                        try:
                            deb_i = _eval_multiseat_debiased_vobs(st_i, actor_i, k_worlds=2, det_seed=20261500 + orig_idx * 97)
                            val_i = float(deb_i["val"])
                        except Exception:
                            pass
                        results[orig_idx] = {
                            "probs": [float(x) for x in probs_list],
                            "val": val_i,
                        }
                resp = {
                    "ok": True,
                    "results": results,
                    "info": {"mode": "fast_batch", "model": "arkos-1.9-universal-600m"},
                }
            elif op == "choose":
                st = pickle.loads(base64.b64decode(req["state_b64"]))
                caller_keys = pickle.loads(base64.b64decode(req["caller_keys_b64"]))
                _hydrate_research_state(st)

                res_opts = engine.legal_options(st)
                key_to_res = {o.key: o for o in res_opts}
                eval_opts = [key_to_res.get(k, S.Option(k)) for k in caller_keys]
                if not eval_opts:
                    resp = {
                        "ok": True,
                        "probs": [],
                        "val": 0.0,
                        "chosen_key_b64": base64.b64encode(pickle.dumps(None)).decode("ascii"),
                        "info": {"mode": "fast", "model": "arkos-1.9-universal-600m"},
                    }
                else:
                    obs = observe_v18_universal(st, eval_opts, privileged=False, max_seats=4)
                    col = enc17.collate([obs])
                    pk = max(1, int((col["sets"] > 0).sum(axis=1).max()))
                    logits, vals = _forward_unpacked_policy_value(col, pk, obs_only=True)
                    probs_list = _softmax(logits)
                    val = float(vals[0]) if vals.size else 0.0
                    v_obs_dict = None
                    raw_bias = 0.0
                    try:
                        actor_i = int(st.stack[-1].player) if st.stack else 0
                        seed_h = int(req.get("det_seed") or (20261221 ^ (len(st.deck) * 131 + actor_i)))
                        deb = _eval_multiseat_debiased_vobs(st, actor_i, k_worlds=4, det_seed=seed_h)
                        val = float(deb["val"])
                        v_obs_dict = deb["v_obs"]
                        raw_bias = float(deb["raw_bias"])
                    except Exception:
                        pass
                    best_idx = max(range(len(caller_keys)), key=probs_list.__getitem__)
                    best_key = caller_keys[best_idx]
                    resp = {
                        "ok": True,
                        "probs": [float(x) for x in probs_list],
                        "val": val,
                        "v_obs": v_obs_dict,
                        "raw_bias": round(float(raw_bias), 4),
                        "chosen_key_b64": base64.b64encode(pickle.dumps(best_key)).decode("ascii"),
                        "info": {"mode": "fast", "model": "arkos-1.9-universal-600m"},
                    }
            elif op == "eval_vobs_perspective":
                st = pickle.loads(base64.b64decode(req["state_b64"]))
                _hydrate_research_state(st)
                seat = int(req.get("seat", 0))
                det_seed = int(req.get("det_seed") or (20261600 ^ (len(st.deck) * 131 + seat)))
                req_k = req.get("k_worlds")
                k_w = max(1, min(16, int(req_k))) if req_k is not None else 4
                deb = _eval_multiseat_debiased_vobs(st, seat, k_worlds=k_w, det_seed=det_seed)
                resp = {
                    "ok": True,
                    "fallback": False,
                    "val": float(deb["val"]),
                    "winrate": float(deb["winrate"]),
                    "exp_rank": float(deb["exp_rank"]),
                    "slot_min": float(deb["slot_min"]),
                    "n_players": int(deb["n_players"]),
                    "raw_bias": round(float(deb["raw_bias"]), 4),
                    "v_obs": deb["v_obs"],
                    "wall_ms": deb["wall_ms"],
                }
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
