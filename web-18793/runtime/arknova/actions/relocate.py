"""Moving animals into a newly built Reptile House or Large Bird Aviary (allowed only when it is built)."""
from .. import cards, effects as E, marine
from ..state import Option, pop, push, register_choice
from . import animals


def _movable(state, p, building):
    """[(card id, spaces)] for animals in standard enclosures that fit the special enclosure."""
    player = state.players[p]
    found = []
    for card_id, (home, _) in player.housing.items():
        if player.zoo.buildings[home].kind != "enclosure":
            continue
        enc = cards.card(card_id)["enclosure"]
        for entry in enc.get("special", []):
            if (animals.SPECIAL_KINDS.get(entry["type"]) == building.kind
                    and building.size - building.used >= entry["size"]
                    and animals._terrain_ok(player, building, enc)):
                found.append((card_id, entry["size"]))
    return found


def after_special_built(state, p, building):
    if state.ruleset == "marine" and building.kind in marine.AQUARIUM_KINDS:
        player = state.players[p]
        previously_built = player.aquarium_built or any(
            b.id != building.id and b.kind in marine.AQUARIUM_KINDS for b in player.zoo.buildings)
        player.aquarium_built = True
        if previously_built:
            return
    if state.ruleset == "marine" and building.kind in (*marine.AQUARIUM_KINDS, "reptile_house", "aviary"):
        if next(_marine_moves(state, p, building.id, ()), None) is not None:
            push(state, "move_aquarium", p, building=building.id, moved=[])
        return
    if building.kind in ("reptile_house", "aviary") and _movable(state, p, building):
        push(state, "move_animals", p, building=building.id)


def _options(state, frame):
    building = state.players[frame.player].zoo.buildings[frame.data["building"]]
    return [Option(("move", c), f"Move {cards.card(c)['name']} into the new {building.kind}")
            for c, _ in _movable(state, frame.player, building)] + [Option(("done",), "Finish moving animals")]


def _apply(state, frame, option):
    if option.key[0] == "done":
        pop(state, frame)
        return
    player = state.players[frame.player]
    building = player.zoo.buildings[frame.data["building"]]
    card_id = option.key[1]
    spaces = dict(_movable(state, frame.player, building))[card_id]
    player.zoo.buildings[player.housing[card_id][0]].occupied = False
    building.used += spaces
    player.housing[card_id] = (building.id, spaces)
    if not _movable(state, frame.player, building):
        pop(state, frame)
    if state.map_name_for(frame.player) == "plan9":
        from ..map_rules import queue_continent_arrival

        queue_continent_arrival(state, frame.player, cards.opening_card(state, card_id), (building.id,))


def _marine_moves(state, p, destination, moved):
    player = state.players[p]
    building = player.zoo.buildings[destination]
    is_aquarium = building.kind in marine.AQUARIUM_KINDS
    for card_id in player.zoo_cards:
        if card_id in moved or card_id in player.rescued_animals:
            continue
        card = cards.opening_card(state, card_id)
        if card["type"] != "animal":
            continue
        if is_aquarium:
            targets = marine.aquarium_allocations(player, card)
        else:
            targets = [((b, n),) for b, n in animals.housings(player, card_id) if b == destination]
        # Recompute with freed counters when moving between aquariums.
        if not targets and not is_aquarium:
            continue
        for ordinary, source in marine.housing_sources(player, card_id, card, exclude=destination):
            choices = marine.aquarium_allocations(player, card, freed=source) if is_aquarium and source else targets
            for target in choices:
                if any(tank == destination for tank, _ in target):
                    key = ("migrate_aquarium", card_id, source, target)
                    yield Option(key if ordinary is None else (*key, ordinary))


def _aquarium_options(state, frame):
    return list(_marine_moves(state, frame.player, frame.data["building"], frame.data["moved"])) + [E.SKIP]


def _aquarium_apply(state, frame, option):
    if option.key[0] == "skip":
        pop(state, frame)
        return
    _, card_id, source, target, *ordinary = option.key
    player = state.players[frame.player]
    marine.free_housing(player, card_id, ordinary[0] if ordinary else None, source)
    marine.change_aquarium_load(player, target)
    if player.zoo.buildings[frame.data["building"]].kind in marine.AQUARIUM_KINDS:
        player.aquarium_animals.add(card_id)
    else:
        player.housing[card_id] = target[0]
    if ordinary:
        from ..map_rules import queue_continent_arrival
        queue_continent_arrival(state, frame.player, cards.opening_card(state, card_id), (b for b, _ in target))
    frame.data["moved"].append(card_id)
    if next(_marine_moves(state, frame.player, frame.data["building"], frame.data["moved"]), None) is None:
        pop(state, frame)


E.AFTER_BUILD_HOOKS.append(after_special_built)
register_choice("move_animals", _options, _apply)
register_choice("move_aquarium", _aquarium_options, _aquarium_apply)
