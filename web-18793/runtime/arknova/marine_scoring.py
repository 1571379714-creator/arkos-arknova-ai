"""Printed metrics used by Marine Worlds conservation projects and final cards."""
from functools import lru_cache

from . import cards, tables as T
from .hexmap import neighbors, orientations
from .state import EngineError


def _icon_count(icons, tag):
    return icons.get({"research": "science", "petting": "pet"}.get(tag, tag), 0)


def metric(state, seat, spec):
    player = state.players[seat]
    icons = cards.icons_ro(player)
    kind = spec["type"]
    if kind == "count_icons":
        return _icon_count(icons, spec["tag"])
    if kind in ("distinct_animal_tags", "distinct_continent_tags"):
        tags = T.CONTINENTS if kind == "distinct_continent_tags" else spec["include"]
        return sum(bool(_icon_count(icons, tag)) for tag in tags)
    if kind == "count_animals":
        return sum(spec.get("printedStandardSizeMin", 0) <= c["size"] <= spec.get("printedStandardSizeMax", 99)
                   for cid in player.zoo_cards if (c := cards.opening_card(state, cid))["type"] == "animal")
    if kind == "exists_animal_with_matching_partner":
        return int(any(c["type"] == "animal" and spec["animalTag"] in c["tags"]
                       and any(tag in player.partner_zoos for tag in c["tags"])
                       for cid in player.zoo_cards if (c := cards.opening_card(state, cid))))
    if kind == "supported_projects":
        return len(player.support_history)
    if kind == "empty_buildable_hexes":
        return len(player.zoo.mapdef.buildable_cells() - player.zoo.cell_owner.keys())
    if kind == "track":
        return getattr(player, spec["track"])
    if kind == "played_sponsor_cards":
        return sum(cards.opening_card(state, c)["type"] == "sponsor" for c in player.zoo_cards)
    if kind == "strictly_more_icons_than_right_neighbor":
        if state.n < 2:
            raise EngineError("right-neighbor objective requires at least two players")
        right = cards.icons_ro(state.players[(seat - 1) % state.n])
        tags = T.CONTINENTS if spec.get("tagClass") == "continent" else spec["includedAnimalTags"]
        weight = spec.get("ownPartnerIconsWeight", 1)
        return sum(_icon_count(icons, t) + (weight - 1) * (t in player.partner_zoos) > _icon_count(right, t)
                   for t in tags)
    if kind == "maximum_icons_among_eligible_tags":
        tags = T.CONTINENTS if spec.get("tagClass") == "continent" else spec["includedAnimalTags"]
        excluded = {tag for cid, row, tag in player.support_history
                    if row == "base" and cid in spec["excludedProjectIds"]}
        return max((_icon_count(icons, tag) for tag in tags if tag not in excluded), default=0)
    if kind == "min_building_counts":
        return min(player.zoo.count(k) for k in spec["buildingTypes"])
    if kind == "distinct_building_shapes":
        return len({_shape_key(b.cells) for b in player.zoo.buildings if b.cells})
    if kind == "count_printed_conditions":
        return sum(len(c.get("requirements", ())) if c["type"] == "animal" else c.get("printed_condition_count", 0)
                   for cid in player.zoo_cards if cid not in player.rescued_animals
                   and (c := cards.opening_card(state, cid)))
    raise EngineError(f"unported Marine Worlds metric: {kind}")


@lru_cache(maxsize=4096)
def _shape_key_fs(cells_fs):
    if len(cells_fs) == 1:
        return ((0, 0),)
    reflected = {(r, q) for q, r in cells_fs}
    return min(tuple(sorted(shape)) for positions in (cells_fs, reflected) for shape in orientations(positions))


def _shape_key(cells):
    return _shape_key_fs(cells if type(cells) is frozenset else frozenset(cells))


def _board_condition(zoo, kind):
    buildable = zoo.mapdef.buildable_cells()
    occupied = zoo.cell_owner
    if kind == "every_buildable_hex_covered":
        return buildable <= occupied.keys()
    if kind == "every_border_buildable_hex_covered":
        return all(c in occupied for c in buildable if zoo.mapdef.is_border(c))
    if kind in ("every_water_hex_adjacent_to_building", "every_rock_hex_adjacent_to_building"):
        terrain = "water" if "water" in kind else "rock"
        return all(c in occupied or any(n in occupied for n in neighbors(c))
                   for c, info in zoo.mapdef.cells.items() if info.terrain == terrain)
    raise EngineError(f"unported Marine Worlds board condition: {kind}")


def final_conservation_and_value(state, seat, card_id):
    """Return (conservation_points, metric_value_or_None) computing `metric()` at most once."""
    card = cards.opening_card(state, card_id)
    scoring = card["scoring"]
    kind = scoring["type"]
    if kind == "sum_satisfied":
        cons = sum(o["conservation"] for o in scoring["objectives"]
                   if _board_condition(state.players[seat].zoo, o["type"]))
        return cons, None
    value = metric(state, seat, card["metric"])
    if kind == "threshold":
        cons = max((t["conservation"] for t in scoring["thresholds"] if value >= t["minimum"]), default=0)
        return cons, value
    if kind == "per_qualifying_tag":
        return min(scoring["cap"], value * scoring["conservationEach"]), value
    raise EngineError(f"unported Marine Worlds final scoring: {kind}")


def final_conservation(state, seat, card_id):
    return final_conservation_and_value(state, seat, card_id)[0]
