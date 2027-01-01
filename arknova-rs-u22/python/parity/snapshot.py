"""Canonical Option.key normalization, full-field state snapshot extraction, and minimal diff reporting."""
from __future__ import annotations

import json
from typing import Any


def canonical_key_value(obj: Any) -> Any:
    """Convert Python Option.key into a deterministic JSON-compatible structure."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (tuple, list)):
        return [canonical_key_value(x) for x in obj]
    raise TypeError(f"Unsupported type in Option.key: {type(obj).__name__} ({obj!r})")


def canonical_key_json(key: tuple) -> str:
    return json.dumps(canonical_key_value(key), separators=(",", ":"), ensure_ascii=True)


def canonical_option_keys(options) -> list[str]:
    """Return canonical JSON strings for a list of Options, asserting zero duplicates."""
    keys = [canonical_key_json(opt.key) for opt in options]
    if len(keys) != len(set(keys)):
        seen: set[str] = set()
        dups = [k for k in keys if (k in seen or seen.add(k))]
        raise AssertionError(f"Duplicate canonical option keys detected: {dups[:5]}")
    return keys


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (tuple, list)):
        return [_json_safe(x) for x in val]
    if isinstance(val, set):
        return sorted(_json_safe(x) for x in val)
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    raise TypeError(f"Unsupported snapshot value type: {type(val).__name__} ({val!r})")


def extract_player_snapshot(player) -> dict[str, Any]:
    return {
        "idx": int(player.idx),
        "appeal": int(player.appeal),
        "conservation": int(player.conservation),
        "victory_points": int(player.victory_points),
        "money": int(player.money),
        "reputation": int(player.reputation),
        "xtokens": int(player.xtokens),
        "workers": int(player.workers),
        "workers_out": {str(k): int(v) for k, v in sorted(player.workers_out.items()) if v},
        "slots": [str(a) for a in player.slots],
        "upgraded": sorted(str(a) for a in player.upgraded),
        "action_variants": {str(k): int(v) for k, v in sorted(player.action_variants.items())},
        "action_tokens": {str(k): [str(t) for t in v] for k, v in sorted(player.action_tokens.items()) if v},
        "hand": [str(c) for c in player.hand],
        "public_hand": [str(c) for c in player.public_hand],
        "zoo_cards": [str(c) for c in player.zoo_cards],
        "final_cards": [str(c) for c in player.final_cards],
        "housing": {
            str(cid): [int(bid), int(used)]
            for cid, (bid, used) in sorted(player.housing.items())
        },
        "aquarium_animals": sorted(str(c) for c in player.aquarium_animals),
        "aquarium_built": bool(player.aquarium_built),
        "card_tokens": {str(k): _json_safe(v) for k, v in sorted(player.card_tokens.items())},
        "tucked": [str(c) for c in player.tucked],
        "marine_pouches": {
            str(k): [str(c) for c in v]
            for k, v in sorted(player.marine_pouches.items())
            if v
        },
        "tokens": [bool(t) for t in player.tokens],
        "partner_zoos": [str(c) for c in player.partner_zoos],
        "universities": [str(u) for u in player.universities],
        "support_history": [_json_safe(x) for x in player.support_history],
        "donations": int(player.donations),
        "claimed_track_tiles": sorted(str(t) for t in player.claimed_track_tiles),
        "used_track_tiles": sorted(str(t) for t in player.used_track_tiles),
        "development_claims": sorted(str(c) for c in player.development_claims),
        "discard_boost_unlocked": bool(getattr(player, "discard_boost_unlocked", False)),
        "stored_cards": [str(c) for c in getattr(player, "stored_cards", ())],
        "rescued_animals": sorted(str(c) for c in getattr(player, "rescued_animals", ())),
        "claimed_continents": sorted(str(c) for c in getattr(player, "claimed_continents", ())),
        "full_cover_scored": bool(player.full_cover_scored),
        "last_action": None if player.last_action is None else str(player.last_action),
        "turns_taken": int(player.turns_taken),
        "buildings": [
            {
                "id": int(b.id),
                "kind": str(b.kind),
                "size": int(b.size),
                "cells": sorted([int(q), int(r)] for q, r in b.cells),
                "occupied": bool(b.occupied),
                "used": int(b.used),
                "name": None if b.name is None else str(b.name),
                "extra_size": int(b.extra_size),
            }
            for b in player.zoo.buildings
        ],
    }


def extract_state_snapshot(state) -> dict[str, Any]:
    ad = state.action_draft
    action_draft = None
    if ad is not None:
        action_draft = {
            "round": int(ad["round"]),
            "packets": [[str(c) for c in pkt] for pkt in ad["packets"]],
            "pool": [str(c) for c in ad["pool"]],
            "kept": [[str(c) for c in k] for k in ad["kept"]],
            "required": [None if x is None else str(x) for x in ad["required"]],
            "final": [None if x is None else [str(c) for c in x] for x in ad["final"]],
            "submitted": [bool(x) for x in ad["submitted"]],
        }
    return {
        "over": bool(state.over),
        "scores": None if state.scores is None else [int(x) for x in state.scores],
        "current": int(state.current),
        "break_pos": int(state.break_pos),
        "break_by": None if state.break_by is None else int(state.break_by),
        "end_by": None if state.end_by is None else int(state.end_by),
        "final_turns": None if state.final_turns is None else int(state.final_turns),
        "final_card_discarded": bool(state.final_card_discarded),
        "donations": int(state.donations),
        "deck": [str(c) for c in state.deck],
        "discard": [str(c) for c in state.discard],
        "display": [None if c is None else str(c) for c in state.display],
        "display_marks": {str(k): int(v) for k, v in sorted(state.display_marks.items())},
        "final_deck": [str(c) for c in state.final_deck],
        "final_discard": [str(c) for c in state.final_discard],
        "base_projects": [str(c) for c in state.base_projects],
        "base_project_deck": [str(c) for c in state.base_project_deck],
        "projects": [str(c) for c in state.projects],
        "project_tokens": {
            str(cid): {str(pos): _json_safe(val) for pos, val in sorted(slots.items(), key=lambda kv: str(kv[0]))}
            for cid, slots in sorted(state.project_tokens.items())
        },
        "partner_zoos_available": sorted(str(c) for c in state.partner_zoos_available),
        "universities_available": sorted(str(u) for u in state.universities_available),
        "animal_university_taken": bool(state.animal_university_taken),
        "bonus_tiles": {
            str(space): [str(t) for t in tiles]
            for space, tiles in sorted(state.bonus_tiles.items(), key=lambda kv: int(kv[0]))
        },
        "borrowed": None if state.borrowed is None else _json_safe(state.borrowed),
        "action_draft": action_draft,
        "stack_depth": len(state.stack),
        "stack_top": (
            {"kind": str(state.stack[-1].kind), "player": int(state.stack[-1].player)}
            if state.stack
            else None
        ),
        "players": [extract_player_snapshot(p) for p in state.players],
    }


def diff_snapshots(py_val: Any, rs_val: Any, path: str = "$", max_diffs: int = 20) -> list[str]:
    """Return human-readable minimal structural differences between Python and Rust snapshots."""
    diffs: list[str] = []

    def _walk(a: Any, b: Any, p: str) -> None:
        if len(diffs) >= max_diffs:
            return
        if type(a) is not type(b):
            diffs.append(f"{p}: type py={type(a).__name__}({a!r}) != rs={type(b).__name__}({b!r})")
            return
        if isinstance(a, dict):
            ak, bk = set(a.keys()), set(b.keys())
            for k in sorted(ak - bk):
                diffs.append(f"{p}.{k}: missing in Rust (py={a[k]!r})")
                if len(diffs) >= max_diffs:
                    return
            for k in sorted(bk - ak):
                diffs.append(f"{p}.{k}: extra in Rust (rs={b[k]!r})")
                if len(diffs) >= max_diffs:
                    return
            for k in sorted(ak & bk):
                _walk(a[k], b[k], f"{p}.{k}")
                if len(diffs) >= max_diffs:
                    return
        elif isinstance(a, list):
            if len(a) != len(b):
                diffs.append(f"{p}: len py={len(a)} != rs={len(b)} (py={a[:5]!r}, rs={b[:5]!r})")
                return
            for i, (ai, bi) in enumerate(zip(a, b)):
                _walk(ai, bi, f"{p}[{i}]")
                if len(diffs) >= max_diffs:
                    return
        elif a != b:
            diffs.append(f"{p}: py={a!r} != rs={b!r}")

    _walk(py_val, rs_val, path)
    return diffs
