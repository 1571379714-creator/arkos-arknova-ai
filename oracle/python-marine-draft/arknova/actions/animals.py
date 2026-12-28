"""Animals action: play animal cards from hand (or from the display on side II) into enclosures."""
from .. import abilities, cards, effects as E, marine, sponsor_rules as SR, tables as T
from ..state import EngineError, Option, pop, push, register_action, register_auto, register_choice

ON_ANIMAL_PLAYED = []  # fn(state, player_idx, card_id), called after an animal is fully played
ON_ENCLOSURE_FILLED = []  # fn(state, player_idx, building): an empty standard enclosure received an animal

SPECIAL_KINDS = {"Reptile House": "reptile_house", "Large Bird Aviary": "aviary", "Petting Zoo": "petting_zoo",
                 "reptile_house": "reptile_house", "large_bird_aviary": "aviary", "petting_zoo": "petting_zoo"}


def _count(state, p, strength):
    return T.ANIMALS_TABLE[E.is_upgraded(state, p, "animals")][min(strength, 5) - 1]


def _num(v):
    return v if isinstance(v, int) else 0


def _cost(player, card_id, c=None):
    c = cards.player_card(player, card_id) if c is None else c
    continents = c["tags"] if player.ruleset == "marine" else cards.animal_continents(card_id)
    discount = T.PARTNER_ZOO_DISCOUNT * sum(player.partner_zoos.count(k) for k in continents)
    return max(0, c["cost"] - discount - SR.animal_cost_reduction(player, card_id))


def _terrain_ok(player, building, enc):
    return SR.ignores_terrain(player) or (player.zoo.adjacent_terrain(building.cells, "rock") >= _num(enc.get("rock"))
            and player.zoo.adjacent_terrain(building.cells, "water") >= _num(enc.get("water")))


def housings(player, card_id):
    """[(building id, spaces used)] where the animal could live; spaces is 0 for a standard enclosure."""
    c = cards.player_card(player, card_id)
    enc = c["enclosure"]
    found = []
    size = enc.get("standard_size")
    if size is not None:
        for b in player.zoo.buildings:
            if b.kind == "enclosure" and not b.occupied and enclosure_capacity(player, b) >= size and _terrain_ok(player, b, enc):
                found.append((b.id, 0))
        # Flock Animal X: may instead join a herbivore in an occupied enclosure of size X or more.
        flock = next((a["value"] for a in c.get("marine_abilities", c.get("abilities", ()))
                      if a.get("type", a.get("keyword")) in ("flock_animal", "FLOCK_ANIMAL")), None)
        if flock is not None:
            if player.ruleset == "marine":
                has_herd = any(
                    other not in player.rescued_animals
                    and cards.player_card(player, other)["type"] == "animal"
                    and "herbivore" in cards.player_card(player, other)["tags"]
                    and cards.player_card(player, other)["size"] >= flock
                    for other in player.zoo_cards
                )
                if has_herd:
                    occ = [
                        b.id for b in player.zoo.buildings
                        if b.kind == "enclosure" and b.occupied and enclosure_capacity(player, b) >= flock
                        and _terrain_ok(player, b, enc)
                    ] or [b.id for b in player.zoo.buildings if b.kind == "enclosure" and b.occupied]
                    found.extend((bid, 0) for bid in occ)
            else:
                if any(cards.player_card(player, other).get("type") == "animal"
                       and "herbivore" in cards.player_card(player, other).get("tags", ())
                       and (cards.player_card(player, other).get("size") or 0) >= flock
                       for other in player.zoo_cards):
                    occ = [
                        b.id for b in player.zoo.buildings
                        if b.kind == "enclosure" and b.occupied and enclosure_capacity(player, b) >= flock
                        and _terrain_ok(player, b, enc)
                    ] or [b.id for b in player.zoo.buildings if b.kind == "enclosure" and b.occupied]
                    found.extend((bid, 0) for bid in occ)
    for entry in c.get("accommodations", enc.get("special", ())):
        kind = SPECIAL_KINDS.get(entry["type"])
        if kind is None:
            continue
        capacity = entry.get("capacity", entry.get("size"))
        for b in player.zoo.buildings:
            limit = b.size
            if b.kind == kind and limit - b.used >= capacity and _terrain_ok(player, b, enc):
                found.append((b.id, capacity))
    return found


def enclosure_capacity(player, building):
    extra = (2 if building.size == 3 and "272" in player.zoo_cards
             and any(player.zoo.mapdef.is_border(c) for c in building.cells) else 0)
    return building.capacity + extra


def _plays(state, p, small_only=False, context=None):
    """[(key, card id, building id, spaces, total cost)] for every play available now."""
    player = state.players[p]
    sources = [(("play", c), c, 0) for c in player.hand]
    upgraded = E.is_upgraded(state, p, "animals") if context is None else context["upgraded"]
    variant = (context["variant"] if context is not None and not small_only else 0)
    if upgraded and not small_only:
        sources += [(("play_display", i), state.display[i], i + 1) for i in E.cards_in_range(state, p)]
    plays = []
    for key, c, extra in sources:
        facts = cards.opening_card(state, c)
        if facts["type"] != "animal" or not SR.animal_allowed(player, c) or (small_only and facts["size"] > 2):
            continue
        first_discount = 2 if variant == 3 and not upgraded and not context["played"] else 0
        cost = max(0, _cost(player, c, facts) - first_discount) + extra
        if cost > player.money:
            continue
        if state.ruleset == "marine":
            missing = cards.marine_requirements(player, facts, upgraded)
            allowance = SR.requirement_allowance(state, player, c)
            for modifiers in _marine_admission_modifiers(player, facts, c, context, variant, missing, allowance):
                extra_payment = 2 if "extra_payment" in modifiers else 0
                if cost + extra_payment > player.money:
                    continue
                for allocation in marine.aquarium_allocations(player, facts):
                    plays.append((("aquarium_" + key[0], key[1], allocation, *modifiers), c, None, None,
                                  cost + extra_payment))
                for building_id, spaces in housings(player, c):
                    plays.append(((*key, building_id, *modifiers), c, building_id, spaces, cost + extra_payment))
            continue
        if not SR.requirements_ok(player, c, state):
            continue
        for building_id, spaces in housings(player, c):
            plays.append(((key[0], key[1], building_id), c, building_id, spaces, cost))
    return plays


def _marine_admission_modifiers(player, facts, card_id, context, variant, missing, allowance):
    requirements = facts["requirements"]
    by_variant = [()]
    if variant == 1 and not context["played"] and context["strength"] >= (3 if context["upgraded"] else 5):
        by_variant.extend(("variant_waiver", need) for need in dict.fromkeys(requirements))
    for waiver in by_variant:
        available = list(requirements)
        remaining = missing.copy()
        if waiver:
            available.remove(waiver[1])
            if waiver[1] in remaining:
                remaining.remove(waiver[1])
        for camouflage in [()] + [(source, need) for source in player.camouflages if source != card_id
                                  for need in dict.fromkeys(available)]:
            deficit = len(remaining) - bool(camouflage and camouflage[1] in remaining)
            tile = "ignore_animal_requirements_3"
            payments = [()] if deficit <= allowance else []
            if player.has_track_tile(tile) and deficit <= allowance + 3:
                payments.append((tile,))
            for payment in payments:
                yield (*camouflage, *waiver, *payment)
                if variant == 3 and context["upgraded"]:
                    yield (*camouflage, *waiver, *payment, "extra_payment")


def _context(state, p, strength):
    return dict(upgraded=E.is_upgraded(state, p, "animals"), variant=E.action_variant(state, p, "animals"),
                strength=strength, played=0)


def _has_play_for_card(state, player, c, facts, cost, upgraded, variant, context):
    if state.ruleset == "marine":
        missing = cards.marine_requirements(player, facts, upgraded)
        allowance = SR.requirement_allowance(state, player, c)
        for modifiers in _marine_admission_modifiers(player, facts, c, context, variant, missing, allowance):
            extra_payment = 2 if "extra_payment" in modifiers else 0
            if cost + extra_payment > player.money:
                continue
            if marine.aquarium_allocations(player, facts) or housings(player, c):
                return True
        return False
    return SR.requirements_ok(player, c, state) and bool(housings(player, c))


def feasible(state, p, strength):
    return feasibility_plan(state, p, strength)[0] != "none"


def feasibility_plan(state, p, strength):
    """Exact feasibility summary for _action_strength_options without mutating hand per card.

    Returns:
      ('none', None)   -> infeasible with or without discarding any hand card
      ('always', None) -> feasible even if any single hand card is discarded
      ('except', cid)  -> feasible without discard, and with discard iff discarded != cid
    """
    if _count(state, p, strength) <= 0:
        return "none", None
    player = state.players[p]
    context = _context(state, p, strength) if state.ruleset == "marine" else None
    upgraded = E.is_upgraded(state, p, "animals") if context is None else context["upgraded"]
    variant = context["variant"] if context is not None else 0
    first_discount = 2 if (variant == 3 and not upgraded and not context["played"]) else 0
    # Check display first: any single playable display animal immediately yields ("always", None).
    if upgraded:
        for i in E.cards_in_range(state, p):
            c = state.display[i]
            facts = cards.opening_card(state, c)
            if facts["type"] != "animal" or not SR.animal_allowed(player, c):
                continue
            cost = max(0, _cost(player, c, facts) - first_discount) + (i + 1)
            if cost <= player.money and _has_play_for_card(state, player, c, facts, cost, upgraded, variant, context):
                return "always", None
    hand_ids = set()
    for c in player.hand:
        if c in hand_ids:
            return "always", None
        facts = cards.opening_card(state, c)
        if facts["type"] != "animal" or not SR.animal_allowed(player, c):
            continue
        cost = max(0, _cost(player, c, facts) - first_discount)
        if cost <= player.money and _has_play_for_card(state, player, c, facts, cost, upgraded, variant, context):
            hand_ids.add(c)
            if len(hand_ids) >= 2:
                return "always", None
    if not hand_ids:
        return "none", None
    return "except", next(iter(hand_ids))


def start(state, p, strength):
    context = _context(state, p, strength)
    push(state, "act_animals", p, remaining=_count(state, p, strength), phase="play", all_small=True, **context)
    if context["variant"] == 2:
        state.turn["after"].append(("marine_hunter_offer", p, {"count": 6 if context["upgraded"] else 4}))
    elif context["variant"] == 4:
        state.turn["after"].append(("marine_mark", p, {}))
    if state.ruleset == "marine" and E.is_upgraded(state, p, "animals") and strength >= T.ANIMALS_II_REPUTATION_STRENGTH:
        push(state, "marine_animals_reputation", p)
    elif E.is_upgraded(state, p, "animals") and strength >= T.ANIMALS_II_REPUTATION_STRENGTH:
        E.gain(state, p, "reputation", 1)


def _small_in_display(state, p):
    slots = (i for i, c in enumerate(state.display) if c is not None)
    return [i for i in slots
            if cards.opening_card(state, state.display[i])["type"] == "animal"
            and cards.opening_card(state, state.display[i])["size"] <= 2]


def _advance(state, frame):
    """The current phase is over: go on to the next one, or leave the action.

    Phases: "play" (the action's own animals), then, with Waza Small Animals Program after only
    small animals, "bonus" (one further small animal) and "take" (one small animal from the display).
    """
    d = frame.data
    p = frame.player
    if d["phase"] == "play":
        if not (d["played"] and d["all_small"] and SR.has_small_program(state.players[p])):
            pop(state, frame)
            return
        d["phase"] = "bonus"
        if _plays(state, p, small_only=True, context=d if state.ruleset == "marine" else None):
            return
    if d["phase"] == "bonus":
        d["phase"] = "take"
        if _small_in_display(state, p):
            return
    pop(state, frame)


def _options(state, frame):
    d = frame.data
    p = frame.player
    if d["phase"] == "take":
        takes = [Option(("take_small", i), f"Take {cards.opening_card(state, state.display[i])['name']} from folder {i + 1}")
                 for i in _small_in_display(state, p)]
        if state.ruleset == "marine":
            return takes + [E.SKIP]
        return takes or [Option(("done",), "Finish")]
    options = []
    context = d if state.ruleset == "marine" else None
    for key, c, building_id, spaces, cost in _plays(state, p, small_only=d["phase"] == "bonus", context=context):
        name = cards.name(state, c)
        destination = key[2] if building_id is None else (f"building {building_id}" if isinstance(building_id, int) else building_id)
        label = f"Play {name} into {destination} for {cost}"
        options.append(Option(key, label))
    if d["played"] or not options or d["phase"] == "bonus":
        options.append(Option(("done",), "Finish"))
    return options


def _apply(state, frame, option):
    p = frame.player
    player = state.players[p]
    d = frame.data
    if option.key[0] == "done" or (state.ruleset == "marine" and option.key[0] == "skip" and d["phase"] == "take"):
        if d["phase"] == "take":
            pop(state, frame)
        else:
            _advance(state, frame)
        return
    if option.key[0] == "take_small":
        pop(state, frame)
        E.to_hand(state, p, E.take_from_display(state, option.key[1]), True)  # display
        return
    context = d if state.ruleset == "marine" else None
    match = next(m for m in _plays(state, p, small_only=d["phase"] == "bonus", context=context) if m[0] == option.key)
    _, card_id, building_id, spaces, cost = match
    modifiers = option.key[3:]
    if modifiers and modifiers[0] in player.camouflages:
        player.camouflages.remove(option.key[3])
    if "variant_waiver" in modifiers:
        d["remaining"] = 1
    if "ignore_animal_requirements_3" in modifiers:
        player.used_track_tiles.add("ignore_animal_requirements_3")
    own_mark = (context is not None and d["variant"] == 4 and d["upgraded"]
                and option.key[0].endswith("_display") and state.display_marks.get(card_id) == p)
    player.money -= cost
    if option.key[0] in ("play", "aquarium_play"):
        player.hand.remove(card_id)
    else:
        E.take_from_display(state, option.key[1])
    aquarium = building_id is None
    filled = False
    if aquarium:
        marine.change_aquarium_load(player, option.key[2])
        player.aquarium_animals.add(card_id)
    else:
        building = player.zoo.buildings[building_id]
        filled = building.kind == "enclosure" and not building.occupied
        if building.kind == "enclosure":
            building.occupied = True
        else:
            building.used += spaces
        player.housing[card_id] = (building_id, spaces)
    icons_before = cards.icons(player)
    player.zoo_cards.append(card_id)
    d["remaining"] -= 1
    d["played"] += 1
    in_play_phase = d["phase"] == "play"
    c = cards.opening_card(state, card_id)
    d["all_small"] = d["all_small"] and c["size"] <= 2
    if state.ruleset == "marine":
        from ..map_rules import queue_continent_arrival

        push(state, "marine_animal_continue", p)
        with E.collect_marine_effects(state, p):
            marine.queue_animal_effects(
                state, p, card_id,
                extra_payment="extra_payment" in modifiers,
                marked_reputation=own_mark,
            )
            E.icons_played(state, p, cards.printed_icons(c), icons_before)
            SR.on_animal_played(state, p, card_id)
            for hook in ON_ANIMAL_PLAYED:
                hook(state, p, card_id)
            if filled:
                for hook in ON_ENCLOSURE_FILLED:
                    hook(state, p, building)
            if aquarium or filled or building.kind != "enclosure":
                destination = tuple(b for b, _ in option.key[2]) if aquarium else (building_id,)
                queue_continent_arrival(state, p, c, destination)
        return
    if not in_play_phase or d["remaining"] <= 0 or not _plays(state, p):
        _advance(state, frame)
    for kind in ("appeal", "conservation", "reputation"):
        E.gain(state, p, kind, c.get(kind, 0))
    SR.on_animal_played(state, p, card_id)
    for hook in ON_ANIMAL_PLAYED:
        hook(state, p, card_id)
    if filled:
        for hook in ON_ENCLOSURE_FILLED:
            hook(state, p, building)
    if (filled or building.kind != "enclosure") and state.map_name_for(p) == "plan9":
        from ..map_rules import queue_continent_arrival

        queue_continent_arrival(state, p, c, (building_id,))
    abilities.resolve(state, p, card_id)
    E.icons_played(state, p, cards.printed_icons(c), icons_before)


def release_animal(state, p, card_id, allocation=None):
    player = state.players[p]
    if card_id in player.rescued_animals:
        raise EngineError("rescued animals cannot be released")
    if state.ruleset == "marine":
        c = cards.opening_card(state, card_id)
        sources = marine.housing_sources(player, card_id, c)
        # The low-level caller may still pass only an explicit special allocation.
        if allocation is not None and allocation not in sources:
            allocation = (None, allocation)
        source = sources[0] if allocation is None and len(sources) == 1 else allocation
        if source not in sources:
            raise EngineError("Marine Worlds release requires a legal housing source")
        marine.free_housing(player, card_id, *source)
        player.zoo_cards.remove(card_id)
        player.appeal = max(0, player.appeal - c["appeal"])
        state.discard.extend(player.marine_pouches.pop(card_id, ()))
        state.discard.append(card_id)
        return
    player.zoo_cards.remove(card_id)
    building_id, spaces = player.housing.pop(card_id)
    player.appeal = max(0, player.appeal - cards.opening_card(state, card_id)["appeal"])
    building = player.zoo.buildings[building_id]
    if building.kind == "enclosure":
        building.occupied = any(home == building_id for home, _ in player.housing.values())
    else:
        building.used -= spaces
    state.discard.append(card_id)


def _marine_continue(state, frame):
    pop(state, frame)
    action = state.stack[-1]
    if action.data["phase"] != "play" or action.data["remaining"] <= 0 \
            or not _plays(state, frame.player, context=action.data):
        _advance(state, action)


def _marine_icons(state, frame):
    pop(state, frame)
    p = frame.player
    card_id = frame.data["card"]
    E.icons_played(state, p, cards.printed_icons(cards.opening_card(state, card_id)), frame.data["before"])
    SR.on_animal_played(state, p, card_id)
    for hook in ON_ANIMAL_PLAYED:
        hook(state, p, card_id)
    if frame.data["building"] is not None:
        for hook in ON_ENCLOSURE_FILLED:
            hook(state, p, state.players[p].zoo.buildings[frame.data["building"]])


def _marine_reputation(state, frame, option):
    pop(state, frame)
    if option.key[0] == "reputation":
        E.gain(state, frame.player, "reputation", 1)


register_auto("marine_animal_continue", _marine_continue)
register_auto("marine_animal_icons", _marine_icons)
register_choice("marine_animals_reputation", lambda s, f: [Option(("reputation",)), E.SKIP], _marine_reputation)
register_action("animals", feasible, start)
register_choice("act_animals", _options, _apply)
