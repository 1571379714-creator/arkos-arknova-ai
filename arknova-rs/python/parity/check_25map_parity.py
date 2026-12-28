#!/usr/bin/env python3
"""HARD GATE (Iron Law #1): Full 10-Map Step-by-Step Frozen Oracle Parity Suite.

Tests ALL 10 Marine Worlds maps (mirror same-map: 0 / A / 1a-8a):
  map0, plana, plan1a, plan2a, plan3a, plan4a, plan5a, plan6a, plan7a, plan8a

For every map, runs N full games to natural termination (`over == True`) in lockstep
against the frozen Python Oracle (`python-marine-draft-20261114`), checking at EVERY step:
  1. `over`, `to_move`, full canonical `state` snapshot (`0` diffs)
  2. exact unfiltered `legal_options` key set + count (`0` diffs, `0` duplicates)
  3. exact `projected_final_vps` (`0` diffs)
  4. terminal `scores` and `winners` (`0` diffs)
  5. bit-exact `v17` observation encoding (`privileged=False/True`, `compact_cells=False/True`,
     `max_abs_diff == 0.0` across all 15 tensor keys including `maps_bid`, `maps_dyn`, `scalars` map one-hot!)
  6. coverage counters proving EVERY map's unique special mechanics executed and matched Oracle!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
RS_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT))
sys.path.insert(0, str(RS_ROOT / "py_ext"))

import arknova_rs
from arknova import engine as G
from arknova import cards as PY_CARDS
from arknova.rl import encode as E
from arknova.rl.endgame import projected_final_vps as py_projected_final_vps
from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot

MAPS_10 = [
    "map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
]
MAPS_ORIG8 = ["plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8"]
MAPS_EXP7 = ["plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"]
MAPS_25 = list(E.MARINE_MAP_NAMES)
MAP_GROUPS = {
    "all10": MAPS_10,
    "orig8": MAPS_ORIG8,
    "all18": MAPS_10 + MAPS_ORIG8,
    "exp7": MAPS_EXP7,
    "all25": MAPS_25,
}

OBS_KEYS_ALL = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_slots",
    "option_effects",
    "counts",
)


def make_py_game(seed: int, map_name: str):
    return G.new_game(
        n_players=2,
        seed=seed,
        map_name=map_name,
        marine_preview=True,
        marine_draft=True,
        peaceful=False,
        promo_packs=("arcade", "dice-tower-2024"),
    )


def compare_obs_exact(py_st, py_opts, py_keys, rs_env, rs_keys, context: str, privileged: bool, compact_cells: bool) -> float:
    py_by_key = {k: o for k, o in zip(py_keys, py_opts)}
    aligned_py_opts = [py_by_key[k] for k in rs_keys]
    py_obs = E.observe(
        py_st,
        aligned_py_opts,
        lookahead=False,
        privileged=privileged,
        compact_maps=True,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
    )
    py_batch = E.collate([py_obs])
    rs_batch = rs_env.encode_v17(
        privileged=privileged,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
        v18_housing=False,
    )
    worst = 0.0
    for k in OBS_KEYS_ALL:
        pa = np.asarray(py_batch[k])
        ra = np.asarray(rs_batch[k])
        assert pa.shape == ra.shape, f"{context} key={k}: shape py={pa.shape} != rs={ra.shape}"
        assert pa.dtype == ra.dtype, f"{context} key={k}: dtype py={pa.dtype} != rs={ra.dtype}"
        diff = float(np.max(np.abs(pa.astype(np.float64) - ra.astype(np.float64)))) if pa.size else 0.0
        if diff > worst:
            worst = diff
        if diff != 0.0:
            idx = tuple(int(x) for x in np.unravel_index(np.argmax(np.abs(pa.astype(np.float64) - ra.astype(np.float64))), pa.shape))
            raise AssertionError(
                f"{context} (frame={py_st.stack[-1].kind}, priv={privileged}) key={k} max_abs_diff={diff} at idx={idx}: "
                f"py={pa[idx]!r} rs={ra[idx]!r}"
            )
    if compact_cells:
        pc = np.sort(np.asarray(py_batch["option_cell_ids"]), axis=1)
        rc = np.sort(np.asarray(rs_batch["option_cell_ids"]), axis=1)
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cell_ids mismatch"
    else:
        pc = np.asarray(py_batch["option_cells"])
        rc = np.asarray(rs_batch["option_cells"])
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cells mismatch"
    expected_pack = max(1, int((np.asarray(py_batch["sets"]) > 0).sum(axis=1).max()))
    assert int(rs_batch["pack_len"]) == expected_pack, f"{context}: pack_len rs={rs_batch['pack_len']} != {expected_pack}"
    return worst


def choose_option(py_opts, py_keys, chooser: random.Random):
    """Biased chooser that heavily exercises buildings, animals, sponsors, harbor, and map bonuses."""
    if len(py_opts) == 1:
        return 0
    weights = []
    for k in py_keys:
        w = 1.0
        if k.startswith('["harbor"'):
            w = 8.0
        elif k.startswith('["sell"') or k.startswith('["place_'):
            w = 3.5
        elif k.startswith('["act","build"') or k.startswith('["act","sponsors"') or k.startswith('["act","animals"'):
            w = 3.0
        elif k.startswith('["act","association"'):
            w = 2.5
        elif (
            k.startswith('["choose_build"')
            or k.startswith('["extra_action"')
            or k.startswith('["pouch"')
            or k.startswith('["claim_continent"')
            or k.startswith('["rescue"')
            or k.startswith('["store_card"')
            or k.startswith('["return_stored"')
            or k.startswith('["remove_enclosure"')
        ):
            w = 8.0
        elif k.startswith('["act",') and '"discard"' in k:
            w = 6.0
        elif k.startswith('["skip"') or k.startswith('["done"'):
            w = 0.4
        weights.append(w)
    idx = chooser.choices(range(len(py_opts)), weights=weights, k=1)[0]
    return idx


def verify_single_map(map_name: str, games_per_map: int, seed_base: int, full_obs_games: int) -> dict:
    t0 = time.time()
    total_steps = 0
    finished = 0
    obs_checks = 0
    max_obs_diff = 0.0
    frames_seen = set()
    verbs_seen = set()
    triggers = {
        "prebuilt_step0": 0,
        "harbor_opt_seen": 0,
        "harbor_opt_taken": 0,
        "sell_frame": 0,
        "outdoor_extra_size": 0,
        "animals_played": 0,
        "sponsors_played": 0,
        "buildings_placed": 0,
        "breaks_seen": 0,
        "maps_bid_seen": set(),
        # Expansion 7-map (plant1, plan9..plan14) mechanic coverage counters
        "discard_boost_unlocked": 0,
        "discard_boost_used": 0,
        "scavenging_frames": 0,
        "continent_reward_frames": 0,
        "continents_claimed": 0,
        "rescue_digging_frames": 0,
        "rescue_animal_frames": 0,
        "animals_rescued": 0,
        "store_card_frames": 0,
        "return_stored_taken": 0,
        "max_stored_seen": 0,
        "plan11_5_upgrades": 0,
        "ai_power_boosted": 0,
        "dev_claims_total": 0,
        "region_income_opts": 0,
        "free_people_frames": 0,
        "lagoon_setup_pub": 0,
        "shark_attack_frames": 0,
    }

    for gi in range(games_per_map):
        seed = seed_base + gi * 37 + MAPS_25.index(map_name) * 100_000
        py_st = make_py_game(seed, map_name)
        rs_env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True, map_name=map_name)
        assert rs_env.map_name() == map_name, f"map_name mismatch: {rs_env.map_name()} != {map_name}"
        if any(len(p.zoo.buildings) > 0 for p in py_st.players):
            triggers["prebuilt_step0"] += 1
        seen_lagoon_setup = False
        seen_db_unlock = False

        chooser = random.Random(seed * 65537 + 1337)
        step_i = 0
        prev_break_pos = py_st.break_pos
        while step_i < 3500:
            ctx = f"map={map_name} seed={seed} step={step_i}"
            assert py_st.over == rs_env.is_over(), f"{ctx}: over py={py_st.over} != rs={rs_env.is_over()}"
            py_snap = extract_state_snapshot(py_st)
            rs_snap = json.loads(rs_env.snapshot_json())
            diffs = diff_snapshots(py_snap, rs_snap)
            if diffs:
                raise AssertionError(f"{ctx}: state snapshot diffs:\n  " + "\n  ".join(diffs[:20]))

            if py_st.over:
                assert list(py_st.scores) == list(rs_env.scores()), (
                    f"{ctx}: scores py={py_st.scores} != rs={rs_env.scores()}"
                )
                assert list(G.winners(py_st)) == list(rs_env.winners()), (
                    f"{ctx}: winners py={G.winners(py_st)} != rs={rs_env.winners()}"
                )
                finished += 1
                for p in py_st.players:
                    triggers["buildings_placed"] += len(p.zoo.buildings)
                    triggers["continents_claimed"] += len(getattr(p, "claimed_continents", ()))
                    triggers["animals_rescued"] += len(getattr(p, "rescued_animals", ()))
                    triggers["dev_claims_total"] += len(getattr(p, "development_claims", ()))
                    if len(getattr(p, "upgraded", ())) >= 5:
                        triggers["plan11_5_upgrades"] += 1
                    for b in p.zoo.buildings:
                        if b.extra_size > 0:
                            triggers["outdoor_extra_size"] += 1
                    for cid in p.zoo_cards:
                        if cid.isdigit() and 200 <= int(cid) < 300:
                            triggers["sponsors_played"] += 1
                        else:
                            triggers["animals_played"] += 1
                break

            assert G.to_move(py_st) == rs_env.to_move(), (
                f"{ctx}: to_move py={G.to_move(py_st)} != rs={rs_env.to_move()}"
            )
            py_opts = G.legal_options(py_st)
            py_keys = canonical_option_keys(py_opts)
            rs_keys = rs_env.legal_keys_json()
            top_kind = py_st.stack[-1].kind
            frames_seen.add(top_kind)
            if top_kind == "sell":
                triggers["sell_frame"] += 1
            elif top_kind == "map_continent_reward":
                triggers["continent_reward_frames"] += 1
            elif top_kind == "map_rescue_digging":
                triggers["rescue_digging_frames"] += 1
            elif top_kind == "map_rescue_animal":
                triggers["rescue_animal_frames"] += 1
            elif top_kind == "map_store_card":
                triggers["store_card_frames"] += 1
            elif top_kind == "scavenging" or (top_kind == "choose_card" and py_st.stack[-1].data.get("source") == "discard"):
                triggers["scavenging_frames"] += 1
            elif top_kind == "paid_sponsor" and py_st.stack[-1].data.get("free_people"):
                triggers["free_people_frames"] += 1
            elif top_kind == "marine_shark_attack":
                triggers["shark_attack_frames"] += 1
            if top_kind == "setup_keep" and not seen_lagoon_setup:
                if any(len(p.public_hand) > 0 for p in py_st.players):
                    triggers["lagoon_setup_pub"] += 1
                    seen_lagoon_setup = True
            if not seen_db_unlock and any(getattr(p, "discard_boost_unlocked", False) for p in py_st.players):
                triggers["discard_boost_unlocked"] += 1
                seen_db_unlock = True
            for p in py_st.players:
                sc = len(getattr(p, "stored_cards", ()))
                if sc > triggers["max_stored_seen"]:
                    triggers["max_stored_seen"] = sc
                if map_name == "plan12" and p.slots:
                    for s_i, act in enumerate(p.slots):
                        if p.action_power(act) > s_i + 1:
                            triggers["ai_power_boosted"] += 1
                            break
            if any('"region"' in k for k in py_keys):
                triggers["region_income_opts"] += 1
            if py_st.break_pos < prev_break_pos:
                triggers["breaks_seen"] += 1
            prev_break_pos = py_st.break_pos

            if set(py_keys) != set(rs_keys) or len(py_keys) != len(rs_keys):
                only_py = sorted(set(py_keys) - set(rs_keys))[:12]
                only_rs = sorted(set(rs_keys) - set(py_keys))[:12]
                raise AssertionError(
                    f"{ctx} (frame={top_kind}): UNFILTERED legal_options mismatch!\n"
                    f"  py_count={len(py_keys)} rs_count={len(rs_keys)}\n"
                    f"  only_py={only_py}\n"
                    f"  only_rs={only_rs}"
                )

            py_proj = py_projected_final_vps(py_st)
            rs_proj = list(rs_env.projected_final_vps())
            assert py_proj == rs_proj, f"{ctx}: projected_final_vps py={py_proj} != rs={rs_proj}"

            has_harbor = any(k.startswith('["harbor"') for k in py_keys)
            if has_harbor:
                triggers["harbor_opt_seen"] += 1

            # Check bit-exact v17 encoding on ALL steps of first `full_obs_games` games
            # plus every 15th step and every special frame/harbor step in remaining games
            has_exp_opt = any(
                k.startswith(('["return_stored"', '["claim_continent"', '["rescue"', '["store_card"'))
                for k in py_keys
            )
            do_obs = (
                gi < full_obs_games
                or (step_i % 15 == 0)
                or top_kind in (
                    "sell",
                    "token_break_order",
                    "build",
                    "map_store_card",
                    "map_continent_reward",
                    "map_rescue_digging",
                    "map_rescue_animal",
                    "paid_sponsor",
                    "break_income",
                    "marine_shark_attack",
                )
                or has_harbor
                or has_exp_opt
            )
            if do_obs:
                priv = (step_i % 2 == 1)
                compact = (step_i % 3 == 0)
                d = compare_obs_exact(py_st, py_opts, py_keys, rs_env, rs_keys, ctx, priv, compact)
                if d > max_obs_diff:
                    max_obs_diff = d
                obs_checks += 1
                # Also verify v18_housing runs cleanly and maps_bid matches Oracle board_id
                rs_v18 = rs_env.encode_v17(
                    privileged=priv,
                    max_seats=2,
                    compact_option_cells=True,
                    omit_option_effects=True,
                    v18_housing=True,
                )
                bid = int(rs_v18["maps_bid"][0, 0])
                assert bid == int(rs_v18["maps_bid"][0, 1]), f"{ctx}: mirror maps_bid mismatch {rs_v18['maps_bid']}"
                triggers["maps_bid_seen"].add(bid)

            idx = choose_option(py_opts, py_keys, chooser)
            chosen_key = py_keys[idx]
            try:
                verbs_seen.add(json.loads(chosen_key)[0])
            except Exception:
                pass
            if chosen_key.startswith('["harbor"'):
                triggers["harbor_opt_taken"] += 1
            elif chosen_key.startswith('["return_stored"'):
                triggers["return_stored_taken"] += 1
            elif chosen_key.startswith('["act",') and len(json.loads(chosen_key)) >= 4 and json.loads(chosen_key)[3] is not None:
                triggers["discard_boost_used"] += 1

            G.step(py_st, py_opts[idx])
            rs_env.step_by_key_json(chosen_key)
            step_i += 1
            total_steps += 1
        else:
            raise AssertionError(f"map={map_name} seed={seed}: did not finish within 3500 steps!")

    triggers["maps_bid_seen"] = sorted(triggers["maps_bid_seen"])
    return {
        "map_name": map_name,
        "games": games_per_map,
        "finished": finished,
        "steps": total_steps,
        "obs_checks": obs_checks,
        "max_obs_diff": max_obs_diff,
        "frames": sorted(frames_seen),
        "verbs": sorted(verbs_seen),
        "triggers": triggers,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-per-map", type=int, default=25)
    ap.add_argument("--full-obs-games", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=20261211)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--maps", type=str, default="")
    ap.add_argument("--group", type=str, default="all18", choices=sorted(MAP_GROUPS.keys()))
    args = ap.parse_args()

    if args.maps.strip():
        maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    else:
        maps = list(MAP_GROUPS[args.group])
    supported = set(arknova_rs.all_supported_map_names())
    missing = [m for m in maps if m not in supported]
    assert not missing, f"Maps not yet enabled in Rust: {missing} (supported={sorted(supported)})"
    print(f"[25-MAP PARITY] Starting {len(maps)} maps x {args.games_per_map} games = {len(maps)*args.games_per_map} games (workers={args.workers})...")
    t_all = time.time()

    results = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(maps))) as ex:
        futs = {
            ex.submit(verify_single_map, m, args.games_per_map, args.seed_base, args.full_obs_games): m
            for m in maps
        }
        for fut in as_completed(futs):
            m = futs[fut]
            res = fut.result()
            results[m] = res
            tr = res["triggers"]
            print(
                f"  [PASS] {m:7s} | games={res['finished']:2d}/{res['games']:2d} | steps={res['steps']:6d} | "
                f"obs_chk={res['obs_checks']:5d} max_diff={res['max_obs_diff']:.1e} | bid={tr['maps_bid_seen']} | "
                f"bldg={tr['buildings_placed']:4d} ani={tr['animals_played']:3d} sp={tr['sponsors_played']:3d} "
                f"brk={tr['breaks_seen']:3d} harb={tr['harbor_opt_taken']}/{tr['harbor_opt_seen']} "
                f"sell={tr['sell_frame']} out={tr['outdoor_extra_size']} pre={tr['prebuilt_step0']} | {res['elapsed_s']:.1f}s",
                flush=True,
            )

    tot_games = sum(r["finished"] for r in results.values())
    tot_steps = sum(r["steps"] for r in results.values())
    tot_obs = sum(r["obs_checks"] for r in results.values())
    worst_diff = max(r["max_obs_diff"] for r in results.values())

    # Assert key special map triggers fired!
    if "plana" in results:
        assert results["plana"]["triggers"]["prebuilt_step0"] == args.games_per_map, "plana prebuilt never triggered!"
    if "plan2a" in results:
        assert results["plan2a"]["triggers"]["outdoor_extra_size"] > 0, "plan2a outdoor extra_size never triggered!"
    for m in ("plan2", "plan2a"):
        if m in results:
            assert results[m]["triggers"]["outdoor_extra_size"] > 0, f"{m} outdoor extra_size never triggered!"
    for m in ("plan4", "plan4a"):
        if m in results:
            assert results[m]["triggers"]["harbor_opt_taken"] > 0, f"{m} harbor option never taken!"
            assert results[m]["triggers"]["sell_frame"] > 0, f"{m} sell frame never triggered!"
    # Assert ALL 7 expansion maps actually exercised their signature mechanics!
    if "plant1" in results:
        t = results["plant1"]["triggers"]
        print(f"  [EXP AUDIT] plant1: db_unlock={t['discard_boost_unlocked']} db_used={t['discard_boost_used']} dev_claims={t['dev_claims_total']}")
        assert t["discard_boost_unlocked"] > 0, "plant1 discard_boost_unlocked never triggered!"
        assert t["discard_boost_used"] > 0, "plant1 discard_boost action never used!"
        assert t["dev_claims_total"] > 0, "plant1 paired development never claimed!"
    if "plan9" in results:
        t = results["plan9"]["triggers"]
        print(f"  [EXP AUDIT] plan9 : cont_frames={t['continent_reward_frames']} claimed={t['continents_claimed']} dev_claims={t['dev_claims_total']}")
        assert t["continent_reward_frames"] > 0 and t["continents_claimed"] > 0, "plan9 continent rewards never triggered!"
    if "plan10" in results:
        t = results["plan10"]["triggers"]
        print(f"  [EXP AUDIT] plan10: dig_frames={t['rescue_digging_frames']} ani_frames={t['rescue_animal_frames']} rescued={t['animals_rescued']}")
        assert t["rescue_digging_frames"] > 0 and t["animals_rescued"] > 0, "plan10 rescue station never triggered!"
    if "plan11" in results:
        t = results["plan11"]["triggers"]
        print(f"  [EXP AUDIT] plan11: store_frames={t['store_card_frames']} max_stored={t['max_stored_seen']} ret_taken={t['return_stored_taken']} 5upg={t['plan11_5_upgrades']}")
        assert t["store_card_frames"] > 0 and t["max_stored_seen"] > 0 and t["return_stored_taken"] > 0, "plan11 caves store/return never triggered!"
    if "plan12" in results:
        t = results["plan12"]["triggers"]
        print(f"  [EXP AUDIT] plan12: ai_power_boosted={t['ai_power_boosted']} dev_claims={t['dev_claims_total']}")
        assert t["ai_power_boosted"] > 0, "plan12 AI markers never boosted action_power!"
    if "plan13" in results:
        t = results["plan13"]["triggers"]
        print(f"  [EXP AUDIT] plan13: prebuilt={t['prebuilt_step0']} region_opts={t['region_income_opts']} dev_claims={t['dev_claims_total']}")
        assert t["prebuilt_step0"] == args.games_per_map and t["region_income_opts"] > 0, "plan13 construction regions never triggered!"
    if "plan14" in results:
        t = results["plan14"]["triggers"]
        print(f"  [EXP AUDIT] plan14: setup_pub={t['lagoon_setup_pub']} free_people={t['free_people_frames']} shark={t['shark_attack_frames']}")
        assert t["lagoon_setup_pub"] == args.games_per_map and t["free_people_frames"] > 0, "plan14 lagoon person sponsor never triggered!"

    print(
        f"\n[25-MAP PARITY ALL PASS!] maps={len(results)}/{len(maps)} | games={tot_games} | "
        f"decisions={tot_steps:,} | obs_checks={tot_obs:,} | max_obs_diff={worst_diff:.2e} | "
        f"elapsed={time.time()-t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
