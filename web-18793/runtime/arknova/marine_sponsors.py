"""Marine-specific sponsor programs that differ from the base engine."""
from . import cards, effects as E, tables as T
from .hexmap import MARINE_SHAPES, Zoo, neighbors
from .marine_scoring import _shape_key
from .state import EngineError, Option, pop, push, register_auto, register_choice

PORT = {"207", "208", "225", "226", "227", "250", "261", "262", "265", "266", "267", "268",
        "269", "270", "271", "272", "273", "274", "275", "276", "277", "278", "279", "280"}
ANIMAL_ICONS = frozenset((*T.ANIMAL_CATEGORIES, "sea_animal"))
ZOO_ICONS = ANIMAL_ICONS.union(T.CONTINENTS)
PERSON_SPONSORS = frozenset(("202", "203", "210", "211", "212", "213", "214", "216", "217", "219",
                             "221", "229", "230", "236", "237", "238", "239", "240", "241", "242",
                             "262", "266", "275", "276"))


def meets_requirements(state, p, card):
    player = state.players[p]
    icons = cards.icons(player)
    for requirement in card["sponsor_requirements"]:
        op = requirement["op"]
        count = requirement.get("count", 0)
        if op == "icon_count_at_least":
            allowed = icons.get(requirement["tag"], 0) >= count
        elif op == "building_count_at_least":
            allowed = player.zoo.count(requirement["building"]) >= count
        elif op == "owned_partner_zoos_at_least":
            allowed = len(player.partner_zoos) >= count
        elif op == "action_card_upgraded":
            allowed = E.is_upgraded(state, p, requirement["action"])
        elif op == "track_at_most":
            allowed = getattr(player, requirement["track"]) <= count
        elif op == "track_at_least":
            allowed = getattr(player, requirement["track"]) >= count
        else:
            raise EngineError(f"unported Marine Worlds sponsor requirement: {op}")
        if not allowed:
            return False
    return True


def immediate(state, p, card_id):
    player = state.players[p]
    icons = cards.icons(player)
    count = sum(icons.get(k, 0) > 0 for k in ZOO_ICONS)
    if card_id == "207":
        E.gain(state, p, "conservation", count // 2)
        for opponent in state.players:
            if opponent.idx != p:
                E.gain(state, opponent.idx, "money", 2 * (count // 2))
    elif card_id == "208":
        E.gain(state, p, "appeal", icons.get("science", 0))
    elif card_id == "225":
        E.gain(state, p, "xtoken", 1)
    elif card_id == "227":
        push(state, "marine_sponsor_waza", p)
    elif card_id == "262":
        E.gain(state, p, "money", 2 * count)
    elif card_id == "265":
        push(state, "free_build", p, kinds=[("kiosk", 1)])
    elif card_id == "267":
        built = player.zoo.count("kiosk") + player.zoo.count("pavilion")
        E.gain(state, p, "appeal", 5 if built >= 7 else 3 if built >= 4 else int(built > 0))
    elif card_id == "268":
        count = icons.get("europe", 0)
        E.gain(state, p, "money", 10 if count >= 5 else 5 if count >= 3 else 2 if count else 0)
    elif card_id == "272":
        push(state, "free_build", p, kinds=[("enclosure", 3)])
    elif card_id == "273":
        from .actions.association import _donation_cost
        if player.money >= _donation_cost(state, p):
            push(state, "marine_sponsor_donate", p)
    elif card_id == "275":
        candidates = [c for c in state.discard if cards.opening_card(state, c)["type"] == "animal"
                      and "pet" in cards.opening_card(state, c)["tags"]]
        if candidates:
            push(state, "marine_sponsor_pets", p, cards=candidates)
    elif card_id == "276":
        # The placement resolves before counting pavilions.
        push(state, "marine_sponsor_pavilions", p)
        push(state, "free_build", p, kinds=[("pavilion", 1)])
    elif card_id == "280":
        push(state, "free_build", p, kinds=[("pavilion", 1)])
        push(state, "free_build", p, kinds=[("kiosk", 1)])
        push(state, "marine_reconstruct_lift", p, selected=())


def icon_trigger(state, owner, p, card_id, icons, new_icons):
    if card_id == "208":
        E.gain(state, owner, "money", 2 * icons.get("science", 0))
    elif card_id == "250" and owner == p:
        for _ in range(icons.get("reptile", 0)):
            if not E.collect_marine_item(state, owner, {"source": "250", "op": "icon_trigger", "card": "250"}):
                push(state, "ab_sun", owner, left=2)
    elif card_id == "262" and owner == p:
        amount = len(ZOO_ICONS.intersection(new_icons))
        if E.collecting_marine_effects(state, owner):
            for _ in range(amount):
                E.collect_marine_item(state, owner, {"source": "262", "op": "icon_trigger", "card": "262"})
        else:
            E.gain(state, owner, "appeal", amount)
            E.gain(state, owner, "money", 2 * amount)
    elif card_id == "266":
        E.gain(state, owner, "money", 3 * icons.get("sea_animal", 0))
    elif card_id == "268" and owner == p:
        from . import marine
        for _ in range(icons.get("europe", 0)):
            if "action" in state.turn:
                state.turn["after"].append(("marine_mark", p, {}))
            elif marine.has_markable_display_animal(state) or E.collecting_marine_effects(state, owner):
                push(state, "marine_mark", p)
    elif card_id == "269" and owner == p:
        for _ in range(icons.get("australia", 0)):
            if not E.collect_marine_item(state, owner, {"source": "269", "op": "icon_trigger", "card": "269"}):
                push(state, "marine_sponsor_expand", p)
    elif card_id == "270" and owner == p:
        for _ in range(icons.get("sea_animal", 0)):
            if not E.collect_marine_item(state, owner, {"source": "270", "op": "icon_trigger", "card": "270"}):
                push(state, "marine_sponsor_expedition", p)
    elif card_id == "275":
        E.gain(state, owner, "money", 2 * icons.get("pet", 0))


def income(state, p, card_id):
    if card_id == "265":
        E.gain(state, p, "money", sum(q.zoo.count("kiosk") for q in state.players if q.idx != p))
    elif card_id == "274":
        E.gain(state, p, "appeal", 1)


def endgame(state, p, card_id):
    player = state.players[p]
    icons = cards.icons(player)
    if card_id in ("208", "261"):
        E.score(state, p, "conservation", int(sum(bool(icons.get(k)) for k in ANIMAL_ICONS) >= 5))
    elif card_id in ("225", "226"):
        E.score(state, p, "conservation", int(all(icons.get(k) for k in T.CONTINENTS)))
    elif card_id == "265":
        E.score(state, p, "conservation", int(player.zoo.count("kiosk") >= 5))
    elif card_id == "267":
        occupied = player.zoo.cell_owner
        buildable = player.zoo.mapdef.buildable_cells()
        count = sum(len(set(neighbors(next(iter(b.cells)))) & (buildable - occupied.keys())) >= 3
                    for b in player.zoo.buildings if b.kind == "kiosk")
        E.score(state, p, "conservation", min(3, count))
    elif card_id == "268":
        E.score(state, p, "conservation", int(player.donations >= 3))
    elif card_id == "269":
        E.score(state, p, "appeal", min(5, sum(map(len, player.marine_pouches.values())) + len(player.tucked)))
    elif card_id == "271":
        E.score(state, p, "conservation", int(all(c in player.zoo.cell_owner
                for c, info in player.zoo.mapdef.cells.items() if info.bonus)))
    elif card_id == "272":
        E.score(state, p, "conservation", int(all(c in player.zoo.cell_owner
                for c in player.zoo.mapdef.buildable_cells() if player.zoo.mapdef.is_border(c))))
    elif card_id == "279":
        tunnel = next((b for b in player.zoo.buildings if b.kind == "tunnel"), None)
        if tunnel is not None:
            count = sum(b.kind in ("small_aquarium", "large_aquarium") for b in player.zoo.adjacent_buildings(tunnel))
            E.score(state, p, "appeal", (0, 3, 5)[count])
    elif card_id == "280":
        E.score(state, p, "appeal", 5 * player.zoo.is_fully_covered())


def _waza_apply(state, frame, option):
    pop(state, frame)
    from . import marine
    kind = option.key[1]
    state.players[frame.player].card_tokens["227"] = kind
    marine.search_deck(state, frame.player, cards.is_small if kind == "small" else cards.is_large,
                       description=kind, recycle=True)


def _donate_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "donate":
        from .actions.association import commit_donation
        commit_donation(state, frame.player)


def _pavilions(state, frame):
    pop(state, frame)
    E.gain(state, frame.player, "appeal", state.players[frame.player].zoo.count("pavilion"))


def _expedition_options(state, frame):
    from . import promo
    return [E.SKIP, Option(("dive",))] + [Option(("discard_person", cid))
                                         for cid in state.players[frame.player].zoo_cards
                                         if promo.person_sponsor(state, cid)]


def _expedition_apply(state, frame, option):
    pop(state, frame)
    p = frame.player
    if option.key[0] == "dive":
        from . import marine
        marine.reveal_sponsors(state, p, 3)
    elif option.key[0] == "discard_person":
        player = state.players[p]
        cid = option.key[1]
        player.zoo_cards.remove(cid)
        state.discard.append(cid)
        state.discard.extend(player.marine_pouches.pop(cid, ()))
        player.card_tokens.pop(cid, None)
        E.gain(state, p, "conservation", 1)


_ENCLOSURE_KEYS = {size: _shape_key(MARINE_SHAPES["enclosure", size]) for size in range(2, 6)}


def _expand_options(state, frame):
    p = frame.player
    player = state.players[p]
    zoo = player.zoo
    legal_cells = {next(iter(cells)) for cells in zoo.legal_placements(
        "enclosure", 1, build2=E.is_upgraded(state, p, "build"), any_terrain="219" in player.zoo_cards)}
    options = [E.SKIP]
    for building in zoo.buildings:
        if building.kind != "enclosure" or building.size >= 5:
            continue
        adjacent = {n for cell in building.cells for n in neighbors(cell)}
        for added in sorted(adjacent & legal_cells):
            if _shape_key(building.cells | {added}) == _ENCLOSURE_KEYS[building.size + 1]:
                options.append(Option(("expand_enclosure", building.id, (added,))))
    return options


def _expand_apply(state, frame, option):
    from types import SimpleNamespace
    from . import map_rules, sponsor_effects
    from .state import under

    pop(state, frame)
    if option.key[0] == "skip":
        return
    p = frame.player
    _, building_id, (cell,) = option.key
    zoo = state.players[p].zoo
    building = zoo.buildings[building_id]
    building.cells |= {cell}
    building.size += 1
    zoo.cell_owner[cell] = building_id
    zoo._sync_masks()
    map_rules._outdoor(state, p, building)
    added_part = SimpleNamespace(cells=frozenset((cell,)), kind="enclosure", size=1)
    with E.collect_marine_effects(state, p):
        sponsor_effects._terrain_build_hook(state, p, added_part)
        E.coverage_rewards(state, p, [zoo.mapdef.cells[cell].bonus], added_cells=(cell,))
        if building.occupied:
            under(state, ("card", "269"), E.gain, state, p, "appeal", 2)


def _lift_options(state, frame):
    selected = frame.data["selected"]
    options = [E.SKIP]
    if selected:
        options.append(Option(("relocate_selected",)))
    if len(selected) < 3:
        options.extend(Option(("lift", E.cells_key(b.cells))) for b in state.players[frame.player].zoo.buildings
                       if b.cells and b.id not in selected)
    return options


def _lift_apply(state, frame, option):
    verb = option.key[0]
    if verb == "lift":
        zoo = state.players[frame.player].zoo
        frame.data["selected"] += (zoo.cell_owner[option.key[1][0]],)
        return
    pop(state, frame)
    if verb == "relocate_selected":
        push(state, "marine_reconstruct_place", frame.player, selected=frame.data["selected"], placements=())


def _relocate_options(state, frame):
    from .actions.sponsors import building_spots

    p, data = frame.player, frame.data
    player = state.players[p]
    zoo = Zoo(player.zoo.mapdef, marine=player.zoo.marine)
    placements = dict(data["placements"])
    for b in player.zoo.buildings:
        if b.cells and (b.id not in data["selected"] or b.id in placements):
            zoo.place(b.kind, b.size, placements.get(b.id, b.cells))
    options = [Option(("cancel_relocation",))]
    for building_id in data["selected"]:
        if building_id in placements:
            continue
        building = player.zoo.buildings[building_id]
        if building.kind in ("unique", "tunnel"):
            spots = building_spots(state, p, building.name, zoo=zoo)
        else:
            settings = dict(build2=E.is_upgraded(state, p, "build"),
                            need_water=int(building.kind in ("small_aquarium", "large_aquarium")),
                            any_terrain="219" in player.zoo_cards)
            spots = zoo.legal_placements(building.kind, building.size, **settings)
        options.extend(Option(("relocate_building", building_id, E.cells_key(cells)))
                       for cells in sorted(spots or (), key=E.cells_key))
    return options


def _relocate_apply(state, frame, option):
    if option.key[0] == "cancel_relocation":
        pop(state, frame)
        return
    _, building_id, cells = option.key
    frame.data["placements"] += ((building_id, cells),)
    if len(frame.data["placements"]) < len(frame.data["selected"]):
        return
    pop(state, frame)
    player = state.players[frame.player]
    zoo = player.zoo
    before = set(zoo.cell_owner)
    for old_id, _ in frame.data["placements"]:
        for cell in zoo.buildings[old_id].cells:
            del zoo.cell_owner[cell]
    for new_id, new_cells in frame.data["placements"]:
        zoo.buildings[new_id].cells = frozenset(new_cells)
        zoo.cell_owner.update((cell, new_id) for cell in new_cells)
    zoo._sync_masks()
    from . import map_rules
    for b in zoo.buildings:
        map_rules._outdoor(state, frame.player, b)
    E.coverage_rewards(state, frame.player, (), added_cells=zoo.cell_owner.keys() - before, physical_coverage=False)


def _pets_apply(state, frame, option):
    pop(state, frame)
    card = option.key[1]
    state.discard.remove(card)
    E.to_hand(state, frame.player, card, True)


register_choice("marine_sponsor_pets", lambda s, f: [Option(("take", c)) for c in f.data["cards"]], _pets_apply)
register_choice("marine_sponsor_waza", lambda s, f: [Option(("kind", k)) for k in ("small", "large")], _waza_apply)
register_choice("marine_sponsor_donate", lambda s, f: [Option(("donate",)), E.SKIP], _donate_apply)
register_auto("marine_sponsor_pavilions", _pavilions)
register_choice("marine_sponsor_expedition", _expedition_options, _expedition_apply)
register_choice("marine_sponsor_expand", _expand_options, _expand_apply)
register_choice("marine_reconstruct_lift", _lift_options, _lift_apply)
register_choice("marine_reconstruct_place", _relocate_options, _relocate_apply)
