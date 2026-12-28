#!/usr/bin/env python3
"""M1.2 Parity Verification Suite:
1. 100 seeds opening + 3-round action_draft + setup_keep + turn-1 legal_options (100.00% zero diff)
2. 50 multi-turn games exercising Build/Cards/Association (all 4 variants each), Breaks, Break ordering,
   Map0 tokens, Bonus tiles, Conservation/Reputation tracks, Display waves, Upgrades/Workers (100.00% zero diff)
3. 200 randomized zoo states verifying all 17 Marine endgame cards + Promo #281/#282 + #274 + projected_final_vps
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
RS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))
sys.path.insert(0, str(RS_ROOT / "py_ext"))

import arknova_rs
from arknova import cards as C, engine as G, hexmap, marine_scoring
from arknova.rl.endgame import projected_final_vps as py_projected_final_vps
from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot


def make_py_game(seed: int):
    return G.new_game(
        n_players=2,
        seed=seed,
        map_name="map0",
        marine_preview=True,
        marine_draft=True,
        peaceful=False,
        promo_packs=("arcade", "dice-tower-2024"),
    )


def assert_step_parity(py_st, rs_env, context: str, *, ignore_animals_act: bool = False):
    assert py_st.over == rs_env.is_over(), f"{context}: over py={py_st.over} != rs={rs_env.is_over()}"
    py_snap = extract_state_snapshot(py_st)
    rs_snap = json.loads(rs_env.snapshot_json())
    diffs = diff_snapshots(py_snap, rs_snap)
    if diffs:
        raise AssertionError(f"{context}: state snapshot diffs:\n  " + "\n  ".join(diffs))
    if py_st.over:
        assert list(py_st.scores) == list(rs_env.scores()), f"{context}: scores mismatch"
        assert list(G.winners(py_st)) == list(rs_env.winners()), f"{context}: winners mismatch"
        return [], []
    assert G.to_move(py_st) == rs_env.to_move(), f"{context}: to_move py={G.to_move(py_st)} != rs={rs_env.to_move()}"
    py_opts = G.legal_options(py_st)
    py_keys = canonical_option_keys(py_opts)
    rs_keys = rs_env.legal_keys_json()
    cmp_py = [k for k in py_keys if not (ignore_animals_act and k.startswith('["act","animals",'))]
    if set(cmp_py) != set(rs_keys):
        only_py = sorted(set(cmp_py) - set(rs_keys))[:10]
        only_rs = sorted(set(rs_keys) - set(cmp_py))[:10]
        raise AssertionError(
            f"{context} (frame={py_st.stack[-1].kind}): legal_options mismatch!\n"
            f"  py_count={len(cmp_py)} rs_count={len(rs_keys)}\n"
            f"  only_py={only_py}\n"
            f"  only_rs={only_rs}"
        )
    assert len(rs_keys) == len(set(rs_keys)), f"{context}: duplicate Rust keys"
    py_proj = py_projected_final_vps(py_st)
    rs_proj = list(rs_env.projected_final_vps())
    assert py_proj == rs_proj, f"{context}: projected_final_vps py={py_proj} != rs={rs_proj}"
    return py_opts, py_keys


def test_100_seeds_opening_and_draft():
    t0 = time.perf_counter()
    complement_hits = 0
    total_steps = 0
    for seed in range(100):
        py_st = make_py_game(seed)
        rs_env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True)
        chooser = random.Random(seed * 7919 + 17)
        step_i = 0
        while True:
            ctx = f"opening seed={seed} step={step_i}"
            py_opts, py_keys = assert_step_parity(py_st, rs_env, ctx)
            if py_st.stack[-1].kind == "turn":
                break
            # Bias some seeds to pick same-category draft cards to trigger Round 3 forced complement!
            if py_st.stack[-1].kind == "action_draft" and seed % 3 == 0:
                ad = py_st.action_draft
                if ad["round"] == 2 and ad["kept"][py_st.stack[-1].player]:
                    want_cat = ad["kept"][py_st.stack[-1].player][0].split("_")[0]
                    same = [i for i, o in enumerate(py_opts) if o.key[1].split("_")[0] == want_cat]
                    idx = same[0] if same else chooser.randrange(len(py_opts))
                else:
                    idx = chooser.randrange(len(py_opts))
                if ad["round"] == 3 and any(r is not None for r in ad["required"]):
                    complement_hits += 1
            else:
                idx = chooser.randrange(len(py_opts))
            G.step_trusted(py_st, py_opts[idx])
            rs_env.step_by_key_json(py_keys[idx])
            step_i += 1
            total_steps += 1
    dt = time.perf_counter() - t0
    print(f"[M1.2 GATE 1 OK] 100 seeds opening+draft+setup+turn1: {total_steps} steps, complement_hits={complement_hits}, 0 diffs in {dt:.2f}s")


def test_50_multiturn_build_cards_assoc():
    t0 = time.perf_counter()
    total_steps = 0
    frames_seen = set()
    verbs_seen = set()
    breaks_hit = 0
    for seed in range(50):
        py_st = make_py_game(1000 + seed)
        rs_env = arknova_rs.ParityEnv(seed=1000 + seed, use_py_rng=True)
        chooser = random.Random(seed * 3571 + 42)
        prev_break_by = None
        for step_i in range(90):
            ctx = f"multiturn seed={1000 + seed} step={step_i}"
            py_opts, py_keys = assert_step_parity(py_st, rs_env, ctx, ignore_animals_act=True)
            if py_st.over:
                break
            top_kind = py_st.stack[-1].kind
            frames_seen.add(top_kind)
            if py_st.break_by is not None and prev_break_by is None:
                breaks_hit += 1
            prev_break_by = py_st.break_by

            # Filter out M1.3/M1.4 actions (animals, sponsors, sponsor track tile, posturing/project sponsor triggers)
            allowed = []
            for i, opt in enumerate(py_opts):
                k = opt.key
                if k[0] == "act" and k[1] in ("animals", "sponsors"):
                    continue
                if k[0] == "use_track_tile" and k[1] == "sponsor":
                    continue
                if k[0] == "tile" and k[1] == "sponsor":
                    continue
                allowed.append(i)
            if not allowed:
                break
            # Prefer non-xtoken / interesting choices with 80% probability to exercise deep frames
            if top_kind == "turn":
                interesting = [i for i in allowed if py_opts[i].key[0] == "act"]
                pool = interesting if (interesting and chooser.random() < 0.85) else allowed
            else:
                pool = allowed
            idx = chooser.choice(pool)
            verbs_seen.add(py_opts[idx].key[0])
            G.step_trusted(py_st, py_opts[idx])
            rs_env.step_by_key_json(py_keys[idx])
            total_steps += 1
    dt = time.perf_counter() - t0
    print(
        f"[M1.2 GATE 2 OK] 50 multi-turn games: {total_steps} steps, breaks_hit={breaks_hit}, "
        f"{len(frames_seen)} frames, {len(verbs_seen)} verbs, 0 diffs in {dt:.2f}s"
    )
    print(f"  frames_seen: {sorted(frames_seen)}")
    print(f"  verbs_seen:  {sorted(verbs_seen)}")


def test_200_endgame_and_projected_vp():
    t0 = time.perf_counter()
    mo = C.marine_opening_cards()
    animals = sorted(cid for cid, c in mo.items() if c["type"] == "animal") + ["561"]
    # Only sponsors whose endgame is implemented in M1.2 (215, 218, 274, 281, 282, plus non-endgame sponsors)
    no_eg_sponsors = sorted(
        cid for cid, c in mo.items()
        if c["type"] == "sponsor" and not c.get("endgame") and cid not in {
            "201","202","204","205","206","207","208","209","210","211","212","213","214","216",
            "220","222","223","225","226","227","228","229","230","231","232","233","234","235",
            "236","237","238","239","240","241","242","243","244","245","246","247","248","249",
            "250","251","252","253","254","255","256","257","258","259","260","261","262","263",
            "264","265","266","267","268","269","270","271","272","273","275","276","277","278","279","280"
        }
    )
    # Specifically test #215, #218, #274, #281, #282 + non-endgame sponsors with icons/printed_condition_count
    from arknova import effects as E_mod, marine_sponsors as MS
    safe_sponsors = sorted(
        cid for cid, c in mo.items()
        if c["type"] == "sponsor"
        and cid not in E_mod.ENDGAME
        and cid not in E_mod.MARINE_ENDGAME
        and cid not in MS.PORT
    ) + ["215", "218", "274", "281", "282"]
    safe_sponsors = sorted(set(safe_sponsors))
    endgames = sorted(cid for cid, c in mo.items() if c["type"] == "endgame")
    base_projects = sorted(cid for cid, c in mo.items() if c["type"] == "project" and c["category"] == "base")
    continents = ["africa", "americas", "asia", "australia", "europe"]
    unis = ["hand", "science2", "science_rep", "animal:bird", "animal:predator", "animal:primate", "animal:herbivore", "animal:reptile", "animal:sea_animal"]

    rng = random.Random(20261205)
    eval_count = 0
    for trial in range(200):
        py_st = make_py_game(trial)
        py_st.final_card_discarded = rng.choice([False, True])
        payload_players = []
        for p in range(2):
            pl = py_st.players[p]
            pl.appeal = rng.randint(0, 110)
            pl.conservation = rng.randint(0, 25)
            pl.reputation = rng.randint(1, 15)
            pl.zoo_cards = rng.sample(animals, rng.randint(0, 12)) + rng.sample(safe_sponsors, rng.randint(0, 6))
            pl.final_cards = rng.sample(endgames, 2 if not py_st.final_card_discarded else rng.randint(1, 3))
            pl.partner_zoos = rng.sample(continents, rng.randint(0, 4))
            pl.universities = rng.sample(unis, rng.randint(0, 3))
            pl.support_history = []
            for pid in rng.sample(base_projects, rng.randint(0, 3)):
                pl.support_history.append((pid, "base", mo[pid]["metric"].get("tag", "")))
            for _ in range(rng.randint(0, 3)):
                pl.support_history.append(("125", "published", "bird"))
            # Place random legal buildings on map0
            pl.zoo = hexmap.Zoo(py_st.map_for(p)["layout"], marine=True)
            b_specs = []
            kinds = [("kiosk", 1), ("pavilion", 1), ("enclosure", 1), ("enclosure", 2), ("enclosure", 3),
                     ("enclosure", 4), ("enclosure", 5), ("petting_zoo", 3), ("small_aquarium", 2), ("large_aquarium", 5)]
            for _ in range(rng.randint(0, 16)):
                k, sz = rng.choice(kinds)
                nw = 1 if k in ("small_aquarium", "large_aquarium") else 0
                spots = pl.zoo.legal_placements(k, sz, build2=True, need_water=nw)
                if spots:
                    cells = rng.choice(spots)
                    b, _ = pl.zoo.place(k, sz, cells)
                    b.occupied = rng.choice([False, True])
                    b_specs.append({
                        "kind": b.kind,
                        "size": b.size,
                        "cells": sorted([q, r] for q, r in b.cells),
                        "occupied": b.occupied,
                        "name": b.name,
                    })
            payload_players.append({
                "appeal": pl.appeal,
                "conservation": pl.conservation,
                "reputation": pl.reputation,
                "zoo_cards": list(pl.zoo_cards),
                "final_cards": list(pl.final_cards),
                "partner_zoos": list(pl.partner_zoos),
                "universities": list(pl.universities),
                "support_history": [list(x) for x in pl.support_history],
                "buildings": b_specs,
            })

        res = json.loads(
            arknova_rs.m12_scoring_probe(
                json.dumps({"final_card_discarded": py_st.final_card_discarded, "players": payload_players})
            )
        )
        for cid in endgames:
            py_0 = list(marine_scoring.final_conservation_and_value(py_st, 0, cid))
            py_1 = list(marine_scoring.final_conservation_and_value(py_st, 1, cid))
            rs_pair = res["endgame"][cid]
            assert [py_0, py_1] == rs_pair, f"trial={trial} endgame={cid}: py={[py_0, py_1]} != rs={rs_pair}"
            eval_count += 2
        py_proj = py_projected_final_vps(py_st)
        rs_proj = res["projected_final_vps"]
        assert py_proj == rs_proj, f"trial={trial}: projected_final_vps py={py_proj} != rs={rs_proj}"

    dt = time.perf_counter() - t0
    print(f"[M1.2 GATE 3 OK] 200 synthetic zoos x 17 endgame cards ({eval_count} evals) + projected_final_vps: 0 diffs in {dt:.2f}s")


def test_targeted_association_projects_and_tracks():
    """Bias policy toward Association, Projects, Donations, Conservation Tiles, Break Ordering, and Multipliers."""
    t0 = time.perf_counter()
    total_steps = 0
    frames_seen = set()
    verbs_seen = set()
    for seed in range(40):
        py_st = make_py_game(2000 + seed)
        rs_env = arknova_rs.ParityEnv(seed=2000 + seed, use_py_rng=True)
        chooser = random.Random(seed * 9973 + 11)
        for step_i in range(180):
            ctx = f"targeted seed={2000 + seed} step={step_i}"
            py_opts, py_keys = assert_step_parity(py_st, rs_env, ctx, ignore_animals_act=True)
            if py_st.over:
                break
            top_kind = py_st.stack[-1].kind
            frames_seen.add(top_kind)

            allowed = []
            for i, opt in enumerate(py_opts):
                k = opt.key
                if k[0] == "act" and k[1] in ("animals", "sponsors"):
                    continue
                if k[0] == "use_track_tile" and k[1] == "sponsor":
                    continue
                if k[0] == "tile" and k[1] == "sponsor":
                    continue
                allowed.append(i)
            if not allowed:
                break

            # Priority weights to hit projects, donations, track tiles, multipliers, determination, break ordering!
            priority = []
            for i in allowed:
                k = py_opts[i].key
                if k[0] in ("support", "play_project", "play_project_display", "donate", "determination",
                            "use_track_tile", "tile", "token", "project", "cube", "repeat", "snap_two"):
                    priority.append(i)
                elif k[0] == "act" and k[1] == "association":
                    priority.append(i)
                elif k[0] == "upgrade" and k[1] == "association":
                    priority.append(i)
                elif k[0] == "worker":
                    priority.append(i)
                elif k[0] in ("partner_zoo", "university", "reputation", "multiplier", "place"):
                    priority.append(i)
            pool = priority if (priority and chooser.random() < 0.80) else allowed
            idx = chooser.choice(pool)
            verbs_seen.add(py_opts[idx].key[0])
            G.step_trusted(py_st, py_opts[idx])
            rs_env.step_by_key_json(py_keys[idx])
            total_steps += 1
    dt = time.perf_counter() - t0
    print(
        f"[M1.2 GATE 2B OK] 40 targeted assoc/project/track/break games: {total_steps} steps, "
        f"{len(frames_seen)} frames, {len(verbs_seen)} verbs, 0 diffs in {dt:.2f}s"
    )
    print(f"  frames_seen: {sorted(frames_seen)}")
    print(f"  verbs_seen:  {sorted(verbs_seen)}")


if __name__ == "__main__":
    test_100_seeds_opening_and_draft()
    test_50_multiturn_build_cards_assoc()
    test_targeted_association_projects_and_tracks()
    test_200_endgame_and_projected_vp()
    print("[ALL M1.2 PARITY GATES PASSED 100.00%]")
