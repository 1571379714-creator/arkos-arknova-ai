#!/usr/bin/env python3
"""M1.1 Parity Gate:
1. All 299 cards (CARD_IDS 1..=299) & map0 58 cells exact parity vs Python Oracle.
2. 1,000 randomized map0 zoo board states testing all 12 standard/special Marine shapes,
   all 20 sponsor unique buildings (incl. #279 Underwater Tunnel & #281 Arcade),
   adjacent_terrain (water/rock/plain), kiosk_income, is_fully_covered,
   #269 expand_enclosure options, and marine_scoring._shape_key — 100.00% zero diff.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

RS_ROOT = Path(__file__).resolve().parents[2]
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
sys.path.insert(0, str(RS_ROOT / "scripts"))
sys.path.insert(0, str(ORACLE_ROOT))
sys.path.insert(0, str(RS_ROOT / "py_ext"))

import arknova_rs
from check_oracle_sha import verify_oracle
from arknova import cards, engine as G, hexmap, maps, marine_scoring, marine_sponsors, promo
from arknova.actions import sponsors as act_sponsors
from arknova.rl import encode


def check_catalog_and_map0() -> list[str]:
    rs = json.loads(arknova_rs.m11_catalog_json())
    assert len(rs["cards"]) == len(encode.CARD_IDS) == 299

    st_dummy = G.new_game(2, seed=0, map_name="map0", marine_preview=True, marine_draft=False, promo_packs=cards.parse_promo_packs("all"))
    mc = cards.marine_opening_cards()
    pc = cards.promo_cards()

    sponsor_bld_ids: list[str] = []
    for i, (cid, rsc) in enumerate(zip(encode.CARD_IDS, rs["cards"]), start=1):
        assert rsc["idx"] == i and rsc["id"] == cid, f"CardId mismatch at {i}: rs={rsc['id']} py={cid}"
        c = mc.get(cid) or pc[cid]
        assert rsc["type"] == c["type"], f"{cid} type mismatch"
        assert rsc["cost"] == int(c.get("cost") or 0), f"{cid} cost mismatch"
        assert rsc["size"] == int(c.get("size") or 0), f"{cid} size mismatch"
        assert rsc["level"] == int(c.get("level") or 0), f"{cid} level mismatch"
        assert rsc["appeal"] == int(c.get("appeal") or 0), f"{cid} appeal mismatch"
        assert rsc["conservation"] == int(c.get("conservation") or 0), f"{cid} conservation mismatch"
        assert rsc["reputation"] == int(c.get("reputation") or 0), f"{cid} reputation mismatch"
        assert rsc["wave"] == bool(c.get("wave", False)), f"{cid} wave mismatch"
        assert rsc["reef_dweller"] == bool(c.get("reef_dweller", False)), f"{cid} reef_dweller mismatch"
        assert rsc["is_small"] == cards.is_small(cid), f"{cid} is_small mismatch"
        assert rsc["is_large"] == cards.is_large(cid), f"{cid} is_large mismatch"
        assert rsc["is_person_sponsor"] == promo.person_sponsor(st_dummy, cid), f"{cid} person_sponsor mismatch"
        assert rsc["printed_icons"] == cards.printed_icons(c), f"{cid} printed_icons rs={rsc['printed_icons']} py={cards.printed_icons(c)}"
        mb = c.get("marine_building")
        if mb is not None:
            sponsor_bld_ids.append(cid)
            assert rsc["marine_building"] is not None, f"{cid} missing marine_building in Rust"
            assert rsc["marine_building"]["size"] == mb["size"], f"{cid} mb size mismatch"
            assert rsc["marine_building"]["is_tunnel"] == (cid == "279")
        else:
            assert rsc["marine_building"] is None, f"{cid} unexpected marine_building in Rust"

    # Verify initial decks match engine.py:73-83
    py_deck_base = sorted(
        k for k, d in mc.items()
        if d["type"] in ("animal", "sponsor") or (d["type"] == "project" and d["category"] != "base")
    )
    py_final = sorted(k for k, d in mc.items() if d["type"] == "endgame")
    py_base_proj = sorted(k for k, d in mc.items() if d.get("category") == "base")
    assert rs["initial_marine_deck_base"] == py_deck_base
    assert rs["initial_promo_deck_cards"] == ["281", "282", "561"]
    assert rs["initial_final_deck"] == py_final
    assert rs["initial_base_projects"] == py_base_proj

    # Verify map0 58 cells
    m0 = maps.marine_boards()["map0"]["layout"]
    py_cells = sorted(m0.cells.items())
    assert len(rs["map0_cells"]) == len(py_cells) == 58
    for i, ((coord, info), rcell) in enumerate(zip(py_cells, rs["map0_cells"])):
        assert rcell["idx"] == i
        assert (rcell["q"], rcell["r"]) == coord
        assert rcell["terrain"] == info.terrain
        assert rcell["bonus"] == info.bonus
        assert rcell["build2_only"] == info.build2_only

    print(f"[CATALOG & MAP0 OK] 299/299 cards, {len(sponsor_bld_ids)} sponsor buildings, 58/58 map0 cells 100.00% identical")
    return sponsor_bld_ids


STD_SHAPES_ALL = [
    ("enclosure", 1, 0, 0),
    ("enclosure", 2, 0, 0),
    ("enclosure", 3, 0, 0),
    ("enclosure", 4, 0, 0),
    ("enclosure", 5, 0, 0),
    ("kiosk", 1, 0, 0),
    ("pavilion", 1, 0, 0),
    ("petting_zoo", 3, 0, 0),
    ("reptile_house", 5, 0, 0),
    ("aviary", 5, 0, 0),
    ("small_aquarium", 2, 0, 1),
    ("large_aquarium", 5, 0, 1),
]


def _fs_to_list(fs) -> list[list[int]]:
    return [[int(q), int(r)] for q, r in sorted(fs)]


def check_1000_boards(boards: int, sponsor_bld_ids: list[str], seed: int) -> None:
    rng = random.Random(seed)
    board_spec = maps.marine_boards()["map0"]
    mapdef = board_spec["layout"]
    promo_packs = cards.parse_promo_packs("all")
    t0 = time.perf_counter()

    total_std_q = 0
    total_spon_q = 0
    total_adj_q = 0
    total_exp_q = 0

    for bi in range(boards):
        st = G.new_game(2, seed=seed + bi, map_name="map0", marine_preview=True, marine_draft=False, promo_packs=promo_packs)
        st.log = None
        pl = st.players[0]
        zoo = pl.zoo

        # Randomly place 0..16 buildings of varied kinds (including kiosks, aquariums, #279 tunnel, enclosures)
        target_n = 0 if bi == 0 else rng.randint(1, 16)
        placed_spec = []
        for step_i in range(target_n):
            b2 = rng.random() < 0.65
            anyt = rng.random() < 0.20
            allowt = rng.random() < 0.20
            if step_i > 0 and rng.random() < 0.15 and "279" not in [p[4] for p in placed_spec]:
                # Try placing #279 Underwater Tunnel on water!
                pl.upgraded = {"build"} if b2 else set()
                pl.zoo_cards = ["219"] if anyt else []
                spots = act_sponsors.building_spots(st, 0, "279")
                if spots:
                    fs = rng.choice(spots)
                    b, _ = zoo.place("tunnel", 2, fs, name="279")
                    placed_spec.append(("tunnel", 2, [(int(q), int(r)) for q, r in sorted(fs)], False, "279"))
                    continue
            kind, sz, nrock, nwater = rng.choice(STD_SHAPES_ALL)
            spots = zoo.legal_placements(kind, sz, build2=b2, need_rock=nrock, need_water=nwater,
                                         any_terrain=anyt, allow_terrain=allowt)
            if not spots:
                continue
            fs = rng.choice(spots)
            b, _ = zoo.place(kind, sz, fs)
            occ = (kind == "enclosure") and (rng.random() < 0.5)
            b.occupied = occ
            placed_spec.append((kind, sz, [(int(q), int(r)) for q, r in sorted(fs)], occ, None))

        # Build test queries for this board state
        std_queries = []
        py_std = []
        # Test every standard shape with varied flag combos
        for kind, sz, nrock, nwater in STD_SHAPES_ALL:
            b2 = rng.random() < 0.5
            anyt = rng.random() < 0.25
            allowt = rng.random() < 0.25
            minb = rng.choice((0, 0, 1, 2))
            adj = rng.random() < 0.9
            std_queries.append((kind, sz, b2, nrock, nwater, minb, adj, anyt, allowt))
            py_spots = zoo.legal_placements(
                kind, sz, build2=b2, need_rock=nrock, need_water=nwater,
                min_border=minb, adjacent=adj, any_terrain=anyt, allow_terrain=allowt,
            )
            py_std.append([_fs_to_list(fs) for fs in py_spots])
        total_std_q += len(std_queries)

        # Test a sample (or all on every 10th board) of the 20 sponsor unique buildings
        spon_subset = sponsor_bld_ids if (bi % 10 == 0) else rng.sample(sponsor_bld_ids, 5)
        spon_queries = []
        py_spon = []
        for cid in spon_subset:
            b2 = rng.random() < 0.5
            anyt = rng.random() < 0.25
            pl.upgraded = {"build"} if b2 else set()
            pl.zoo_cards = ["219"] if anyt else []
            spon_queries.append((cid, b2, anyt))
            py_spots = act_sponsors.building_spots(st, 0, cid)
            py_spon.append([_fs_to_list(fs) for fs in py_spots])
        total_spon_q += len(spon_queries)

        # Test adjacent_terrain on every placed building + random cell
        adj_queries = []
        py_adj = []
        for b in zoo.buildings:
            coords = [(int(q), int(r)) for q, r in sorted(b.cells)]
            for t in ("rock", "water", "plain"):
                adj_queries.append((coords, t))
                py_adj.append(zoo.adjacent_terrain(b.cells, t))
        total_adj_q += len(adj_queries)

        # Test #269 expand_enclosure options across all 4 (build2, any_terrain) combos
        expand_queries = [(False, False), (True, False), (False, True), (True, True)]
        py_expand = []
        for b2, anyt in expand_queries:
            pl.upgraded = {"build"} if b2 else set()
            pl.zoo_cards = ["219"] if anyt else []
            opts = marine_sponsors._expand_options(st, type("F", (), {"player": 0, "data": {}})())
            # Skip index 0 ("skip")
            pairs = [[int(o.key[1]), [int(o.key[2][0][0]), int(o.key[2][0][1])]] for o in opts if o.key[0] == "expand_enclosure"]
            py_expand.append(pairs)
        total_exp_q += len(expand_queries)

        py_kiosk = zoo.kiosk_income()
        py_full = zoo.is_fully_covered()
        py_skeys = [[[int(q), int(r)] for q, r in marine_scoring._shape_key(b.cells)] for b in zoo.buildings if b.cells]

        rs = json.loads(arknova_rs.m11_zoo_probe(placed_spec, std_queries, spon_queries, adj_queries, expand_queries))

        assert rs["std"] == py_std, f"board {bi}: std legal_placements mismatch!"
        assert rs["sponsor"] == py_spon, f"board {bi}: sponsor building_spots mismatch!"
        assert rs["adj"] == py_adj, f"board {bi}: adjacent_terrain mismatch!"
        assert rs["expand"] == py_expand, f"board {bi}: expand_enclosure mismatch! rs={rs['expand']} py={py_expand}"
        assert rs["kiosk_income"] == py_kiosk, f"board {bi}: kiosk_income rs={rs['kiosk_income']} py={py_kiosk}"
        assert rs["fully_covered"] == py_full, f"board {bi}: fully_covered mismatch!"
        assert rs["shape_keys"] == py_skeys, f"board {bi}: shape_keys rs={rs['shape_keys']} py={py_skeys}"

    dt = time.perf_counter() - t0
    print(
        f"[M1.1 ZOO PARITY OK] {boards} boards 100.00% zero diff in {dt:.2f}s "
        f"(std_q={total_std_q:,}, sponsor_q={total_spon_q:,}, adj_q={total_adj_q:,}, expand_q={total_exp_q:,})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    verify_oracle(ORACLE_ROOT)
    spon_blds = check_catalog_and_map0()
    check_1000_boards(args.boards, spon_blds, args.seed)


if __name__ == "__main__":
    main()
