"""Marine Worlds display and aquarium rules."""
from dataclasses import dataclass
from itertools import combinations, product

from . import abilities, cards, effects as E, marine_scoring, tables as T
from .state import EngineError, Option, log, pop, push, register_auto, register_choice

AQUARIUM_KINDS = {"small_aquarium": "small", "large_aquarium": "large", "tunnel": "tunnel"}
TANK_LIMITS = {"small": 2, "large": 5, "tunnel": 2}


def refill_waves(display, draw, discard, is_wave):
    kept = [card for card in display if card is not None]
    if len(kept) > T.DISPLAY_SIZE:
        raise EngineError("display exceeds its capacity")
    for _ in range(10_000):
        waves = 0
        while len(kept) < T.DISPLAY_SIZE:
            card = draw()
            if card is None:
                break
            if not card:
                raise EngineError("deck returned an empty card id")
            kept.append(card)
            waves += bool(is_wave(card))
        if not waves:
            return kept
        discard(kept[:waves])
        del kept[:waves]
    raise EngineError("wave refill did not converge")


@dataclass(frozen=True)
class Aquarium:
    id: str | int
    kind: str
    used: int = 0
    water: int = 0
    rock: int = 0


def aquarium_options(capacity, water, rock, tanks):
    """Enumerate complete allocations. An animal needing zero tokens still uses a tank."""
    tanks = tuple(tanks)
    if capacity < 0:
        return []
    if (len({t.id for t in tanks}) != len(tanks)
            or len({t.kind for t in tanks}) != len(tanks)
            or any(t.id is None or t.id == "" or t.kind not in TANK_LIMITS
                   or not 0 <= t.used <= TANK_LIMITS[t.kind] for t in tanks)):
        raise EngineError("invalid aquarium state")
    eligible = [t for t in tanks if t.water >= water and t.rock >= rock]
    if capacity == 0:
        return [((t.id, 0),) for t in eligible]
    amounts = [range(min(capacity, TANK_LIMITS[t.kind] - t.used) + 1) for t in eligible]
    return [tuple((t.id, n) for t, n in zip(eligible, split, strict=True) if n)
            for split in product(*amounts) if sum(split) == capacity]


def aquarium_allocations(player, card, *, release=False, exclude=None, freed=()):
    """Use aggregate counters, with independent terrain checks for every tank."""
    accommodation = next((a for a in card.get("accommodations", ()) if a["type"] == "aquarium"), None)
    if accommodation is None:
        return []
    enc = card["enclosure"]
    ignore_terrain = "219" in player.zoo_cards
    refunded = dict(freed)
    tanks = []
    for building in player.zoo.buildings:
        kind = AQUARIUM_KINDS.get(building.kind)
        if kind is None or building.id == exclude:
            continue
        used = building.used - refunded.get(building.id, 0)
        tanks.append(Aquarium(building.id, kind, TANK_LIMITS[kind] - used if release else used,
                             enc["water"] if ignore_terrain else player.zoo.adjacent_terrain(building.cells, "water"),
                             enc["rock"] if ignore_terrain else player.zoo.adjacent_terrain(building.cells, "rock")))
    return aquarium_options(accommodation["capacity"], enc["water"], enc["rock"], tanks)


def change_aquarium_load(player, allocation, direction=1):
    for building, count in allocation:
        player.zoo.buildings[building].used += direction * count


def housing_sources(player, card_id, card, exclude=None):
    """Special counters take precedence over the smallest eligible occupied enclosure."""
    from .actions.animals import SPECIAL_KINDS, _terrain_ok, enclosure_capacity

    if card_id in player.rescued_animals:
        return []

    special = aquarium_allocations(player, card, release=True, exclude=exclude)
    for entry in card["accommodations"]:
        kind = SPECIAL_KINDS.get(entry["type"])
        count = entry["capacity"]
        if kind is not None:
            special += [((b.id, count),) for b in player.zoo.buildings
                        if b.id != exclude and b.kind == kind and b.used >= count
                        and _terrain_ok(player, b, card["enclosure"])]
    if special:
        return [(None, allocation) for allocation in special]
    occupied = [b for b in player.zoo.buildings
                if b.kind == "enclosure" and b.occupied and enclosure_capacity(player, b) >= card["size"]]
    eligible = [b for b in occupied if _terrain_ok(player, b, card["enclosure"])] or occupied
    if not eligible:
        return [(None, ())]
    smallest = min(enclosure_capacity(player, b) for b in eligible)
    return [(b.id, ()) for b in eligible if enclosure_capacity(player, b) == smallest]


def free_housing(player, card_id, ordinary, allocation):
    if ordinary is not None:
        player.zoo.buildings[ordinary].occupied = False
        for occupant, (home, _) in tuple(player.housing.items()):
            if home == ordinary:
                del player.housing[occupant]
    change_aquarium_load(player, allocation, -1)
    player.housing.pop(card_id, None)
    player.aquarium_animals.discard(card_id)


def has_markable_display_animal(state):
    return any(
        card_id is not None and card_id not in state.display_marks and cards.opening_card(state, card_id)["type"] == "animal"
        for card_id in state.display
    )


def mark_options(state, frame):
    return [Option(("mark", i), f"Mark display folder {i + 1}")
            for i, card_id in enumerate(state.display)
            if card_id is not None and card_id not in state.display_marks
            and cards.opening_card(state, card_id)["type"] == "animal"] + [E.SKIP]


def mark_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "mark":
        state.display_marks[state.display[option.key[1]]] = frame.player


def digging_options(state, frame):
    return ([Option(("discard_display", i)) for i, card in enumerate(state.display) if card is not None]
            + [Option(("discard_hand", card)) for card in state.players[frame.player].hand]
            + [E.SKIP])


def digging_apply(state, frame, option):
    pop(state, frame)
    verb, *args = option.key
    if verb == "skip":
        return
    if frame.data["left"] > 1:
        push(state, "marine_digging", frame.player, left=frame.data["left"] - 1)
    if verb == "discard_display":
        E.discard_from_display(state, args[0])
        E.refill_display(state)
    else:
        player = state.players[frame.player]
        player.hand.remove(args[0])
        state.discard.append(args[0])
        card = E.draw_from_deck(state)
        if card is not None:
            E.to_hand(state, frame.player, card, False)


def trade_options(state, frame):
    p = state.players[frame.player]
    choices = [E.SKIP]
    if p.xtokens:
        choices.append(Option(("x_for_money",)))
    if p.money >= 5 and p.xtokens < T.MAX_XTOKENS:
        choices.append(Option(("money_for_x",)))
    return choices


def trade_apply(state, frame, option):
    pop(state, frame)
    p = state.players[frame.player]
    if option.key[0] == "x_for_money":
        p.xtokens -= 1
        p.money += 5
    elif option.key[0] == "money_for_x":
        p.money -= 5
        p.xtokens += 1


def shark_targets(state, player):
    return [state.display[i] for i in E.cards_in_range(state, player)
            if cards.opening_card(state, state.display[i])["type"] == "animal"]


def shark_options(state, frame):
    targets = shark_targets(state, frame.player)
    return ([Option(("shark_attack", *chosen))
             for chosen in combinations(targets, min(len(targets), frame.data["count"]))]
            if targets else [E.SKIP])


def shark_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "skip":
        return
    chosen = option.key[1:]
    total = sum(cards.opening_card(state, card_id)["appeal"] for card_id in chosen)
    for index, card_id in enumerate(state.display):
        if card_id in chosen:
            E.discard_from_display(state, index)
    E.gain(state, frame.player, "appeal", total // 2)


_AFTER_ACTION_TYPES = frozenset(("mark", "clever", "determination"))


def _is_after_action_ability(kind):
    return kind in _AFTER_ACTION_TYPES or kind.startswith("boost_") or kind.startswith("action_")


def queue_animal_effects(state, p, card_id, *, extra_payment=False, marked_reputation=False):
    """Printed gains, normal abilities, then reef abilities in zoo order."""
    card = cards.opening_card(state, card_id)
    program = []
    if extra_payment:
        program.append(("animals_3", {"type": "appeal", "value": 1}))
    if marked_reputation:
        program.append(("animals_4", {"type": "reputation", "value": 1}))
    program.extend((card_id, {"type": kind, "value": card[kind]})
                   for kind in ("appeal", "conservation", "reputation") if card[kind])
    program.extend((card_id, effect) for effect in cards.normal_abilities(state, card_id))
    if E.collecting_marine_effects(state, p):
        player = state.players[p]
        if card["reef_dweller"]:
            for source in player.zoo_cards:
                if source in player.rescued_animals:
                    continue
                for eff in cards.opening_card(state, source).get("reef_abilities", ()):
                    program.append((source, eff))
        for source, effect in program:
            kind = effect["type"]
            if kind == "flock_animal":
                continue
            if card_id == "561" and source == "561" and not state.merge_effect_choices:
                prev_collector = getattr(state, "_marine_collector", None)
                state._marine_collector = None
                try:
                    _animal_effect(state, p, source, effect)
                finally:
                    state._marine_collector = prev_collector
            elif _is_after_action_ability(kind):
                _animal_effect(state, p, source, effect)
            elif kind in ("appeal", "conservation", "reputation"):
                E.collect_marine_item(
                    state, p,
                    {"source": source, "op": "gain", "kind": kind, "amount": effect["value"],
                     "cause": ("card", source) if str(source).isdigit() else None},
                )
            else:
                E.collect_marine_item(state, p, {"source": source, "op": "animal_effect", "effect": effect})
        return
    if card["reef_dweller"]:
        push(state, "marine_reef_group", p)
    for source, effect in reversed(program):
        push(state, "marine_animal_effect", p, source=source, effect=effect)


def _run_effect(state, frame):
    pop(state, frame)
    _animal_effect(state, frame.player, frame.data["source"], frame.data["effect"])


def _animal_effect(state, p, source, effect):
    kind = effect["type"]
    value = effect.get("value")
    player = state.players[p]
    if kind in ("appeal", "conservation", "reputation", "money", "reef_money", "conservation_point"):
        E.gain(state, p, {"reef_money": "money", "conservation_point": "conservation"}.get(kind, kind), value)
    elif kind == "mark":
        abilities.after_finishing(state, "marine_mark", p)
    elif kind == "digging":
        push(state, "marine_digging", p, left=value)
    elif kind == "trade":
        push(state, "marine_trade", p)
    elif kind == "shark_attack":
        if shark_targets(state, p):
            push(state, "marine_shark_attack", p, count=value)
    elif kind == "camouflage":
        player.camouflages.append(source)
    elif kind == "sea_animal_magnet":
        for index, card_id in enumerate(state.display):
            if card_id and "sea_animal" in cards.opening_card(state, card_id).get("tags", ()):
                E.to_hand(state, p, E.take_from_display(state, index), True)
    elif kind == "take_card_in_range":
        push(state, "marine_take_in_range", p)
    elif kind == "extra_shift":
        offer_return_worker(state, p)
    elif kind == "cut_down":
        if any(b.kind == "enclosure" and not b.occupied for b in player.zoo.buildings):
            push(state, "marine_sawing", p)
    elif kind == "glide":
        if player.hand:
            push(state, "marine_glide", p, count=value)
    elif kind == "pouch":
        if player.hand:
            push(state, "marine_pouch", p, source=source, count=value)
    elif kind == "adapt":
        adapt(state, p, value)
    elif kind == "scuba_dive":
        icons = cards.icons(player)
        count = icons.get("sea_animal", 0) + icons.get("reptile", 0)
        reveal_sponsors(state, p, count)
    elif kind == "monkey_gang":
        search_icon(state, p, "primate", recycle=True)
    elif kind == "marketing":
        push(state, "paid_sponsor", p)
    elif kind == "symbiosis":
        _open_symbiosis(state, p, source, (source,))
    elif kind != "flock_animal":
        fn = abilities.ABILITIES.get(kind.upper())
        if fn is None:
            raise EngineError(f"unported Marine Worlds animal effect: {kind}")
        fn(state, p, source, value)


def adapt(state, p, count):
    drawn = []
    for _ in range(count):
        if not state.final_deck:
            state.final_deck, state.final_discard = state.final_discard, []
            state.rng.shuffle(state.final_deck)
        if state.final_deck:
            drawn.append(state.final_deck.pop())
    if drawn:
        state.players[p].final_cards.extend(drawn)
        push(state, "marine_adapt", p, count=len(drawn))


def reveal_sponsors(state, p, count):
    revealed = [card for _ in range(count) if (card := E.draw_from_deck(state)) is not None]
    log(state, f"P{p} reveals {revealed} for Scuba Dive")
    if any(cards.opening_card(state, c)["type"] == "sponsor" for c in revealed):
        push(state, "marine_scuba", p, cards=revealed)
    else:
        state.discard.extend(revealed)


def search_icon(state, p, icon, *, recycle=False):
    """Reveal in draw order, take the first matching icon, and return misses to the bottom."""
    def matches(card):
        facts = cards.opening_card(state, card)
        return facts["type"] in ("sponsor", "animal") and icon in facts["tags"]
    search_deck(state, p, matches, recycle=recycle, description=icon)


def lagoon_find_person(state, p):
    people = state.map_for(p).get("people", ())
    if people:
        search_deck(state, p, lambda cid: cid in people or cid == "282",
                    recycle=True, description="Lagoon person")


def search_deck(state, p, matches, *, recycle=False, description):
    misses = []
    revealed = []
    found = None
    for _ in range(len(state.deck) + (len(state.discard) if recycle else 0)):
        card = E.draw_from_deck(state)
        if card is None:
            break
        revealed.append(card)
        if matches(card):
            found = card
            E.to_hand(state, p, card, True)
            break
        misses.append(card)
    state.deck[:0] = reversed(misses)
    log(state, f"P{p} reveals {revealed} searching for {description}")
    return revealed, found


def _open_symbiosis(state, p, source, trail):
    choices = []
    player = state.players[p]
    for card_id in player.zoo_cards:
        if card_id == source or card_id in player.rescued_animals:
            continue
        card = cards.opening_card(state, card_id)
        if "sea_animal" not in card["tags"]:
            continue
        for i, effect in enumerate(cards.normal_abilities(state, card_id)):
            if effect["type"] != "symbiosis" or card_id not in trail:
                choices.append((card_id, i))
    if choices:
        push(state, "marine_symbiosis", p, source=source, trail=trail, choices=choices)


def _symbiosis_apply(state, frame, option):
    pop(state, frame)
    _, card, index = option.key
    source, trail = frame.data["source"], frame.data["trail"]
    effect = cards.normal_abilities(state, card)[index]
    if effect["type"] == "symbiosis":
        _open_symbiosis(state, frame.player, source, (*trail, card))
    else:
        _animal_effect(state, frame.player, source, effect)


def _take_options(state, frame):
    options = [Option(("display", i)) for i in E.cards_in_range(state, frame.player)]
    if state.deck or state.discard:
        options.append(Option(("deck",)))
    return options or [E.SKIP]


def _take_apply(state, frame, option):
    pop(state, frame)
    kind = option.key[0]
    if kind == "display":
        E.to_hand(state, frame.player, E.take_from_display(state, option.key[1]), True)
    elif kind == "deck":
        E.to_hand(state, frame.player, E.draw_from_deck(state), False)


def offer_return_worker(state, p):
    if any(state.players[p].workers_out.values()):
        push(state, "marine_return_worker", p)


def _return_options(state, frame):
    return [Option(("return_worker", task)) for task, n in state.players[frame.player].workers_out.items() if n] + [E.SKIP]


def _return_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "return_worker":
        state.players[frame.player].workers_out[option.key[1]] -= 1


def _sawing_options(state, frame):
    return [Option(("sawing", E.cells_key(b.cells))) for b in state.players[frame.player].zoo.buildings
            if b.kind == "enclosure" and not b.occupied] + [E.SKIP]


def _sawing_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "skip":
        return
    from .actions.animals import enclosure_capacity
    player = state.players[frame.player]
    zoo = player.zoo
    building = zoo.buildings[zoo.cell_owner[option.key[1][0]]]
    E.gain(state, frame.player, "money", 2 * enclosure_capacity(player, building))
    zoo.remove_empty_enclosure(building)


def _hand_subsets(state, frame, verb):
    return [Option((verb, *chosen)) for n in range(min(frame.data["count"], len(state.players[frame.player].hand)) + 1)
            for chosen in combinations(sorted(state.players[frame.player].hand), n)]


def _pouch_apply(state, frame, option):
    pop(state, frame)
    player = state.players[frame.player]
    chosen = option.key[1:]
    if chosen:
        for card in chosen:
            player.hand.remove(card)
        player.marine_pouches.setdefault(frame.data["source"], []).extend(chosen)
        E.gain(state, frame.player, "appeal", 2 * len(chosen))


def _glide_apply(state, frame, option):
    pop(state, frame)
    hand = state.players[frame.player].hand
    count = 0
    for card in option.key[1:]:
        count += cards.opening_card(state, card).get("tags", ()).count("sea_animal")
        hand.remove(card)
        state.discard.append(card)
    for _ in range(count):
        push(state, "marine_glide_reward", frame.player)


def _glide_reward_options(state, frame):
    result = [Option(("reputation",)), Option(("appeal",))]
    if len(E.free_build_options(state, frame.player, [("kiosk", 1)])) > 1:
        result.append(Option(("kiosk",)))
    return result


def _glide_reward_apply(state, frame, option):
    pop(state, frame)
    kind = option.key[0]
    if kind == "kiosk":
        push(state, "free_build", frame.player, kinds=[("kiosk", 1)])
    else:
        E.gain(state, frame.player, kind, 2 if kind == "appeal" else 1)


def _adapt_options(state, frame):
    return [Option(("adapt", *chosen)) for chosen in
            combinations(sorted(state.players[frame.player].final_cards), frame.data["count"])]


def _adapt_apply(state, frame, option):
    pop(state, frame)
    for card in option.key[1:]:
        state.players[frame.player].final_cards.remove(card)
        state.final_discard.append(card)


def _scuba_options(state, frame):
    return [Option(("take", c)) for c in frame.data["cards"] if cards.opening_card(state, c)["type"] == "sponsor"]


def _scuba_apply(state, frame, option):
    pop(state, frame)
    taken = option.key[1]
    E.to_hand(state, frame.player, taken, True)
    state.discard.extend(c for c in frame.data["cards"] if c != taken)


def _university_slot(state, frame):
    pop(state, frame)
    E.development_rewards(state, frame.player, "university_slots", frame.data["slot"])


def _university_search(state, frame, option):
    pop(state, frame)
    if option.key[0] == "search":
        search_icon(state, frame.player, frame.data["icon"])


def _hunter_offer(state, frame):
    pop(state, frame)
    if not any(cards.opening_card(state, c)["type"] == "animal" for c in state.players[frame.player].hand):
        push(state, "marine_hunter_proof", frame.player, count=frame.data["count"])


def _hunter_proof(state, frame, option):
    pop(state, frame)
    if option.key[0] == "reveal":
        player = state.players[frame.player]
        log(state, f"P{frame.player} shows {player.hand} for Animals 2")
        player.public_hand.extend(c for c in player.hand if c not in player.public_hand)
        abilities.ABILITIES["HUNTER"](state, frame.player, "animals_2", frame.data["count"])


def _project_reward_options(state, frame):
    p = frame.player
    data = frame.data
    token = data.get("token")
    program = list(data["program"])
    if state.merge_effect_choices:
        token_gains = E.map_program_gains(state.map_for(p)["tokens"][token][0]) if token is not None else []
        if token_gains is not None and all(e["type"] == "gain" and isinstance(e["amount"], int) for e in program):
            gains = [(e["resource"], e["amount"]) for e in program]
            label = E.equivalent_gains(state, p, gains + token_gains)
            if label:
                return [Option(("done",), label)]
    if token is not None:
        return [Option(("project",)), Option(("cube",))]
    return [Option(("project", idx)) for idx, _ in enumerate(program)]


def _project_reward_order(state, frame, option):
    pop(state, frame)
    p = frame.player
    data = frame.data
    token = data.get("token")
    program = list(data["program"])
    if option.key == ("done",):
        if token is not None:
            push(state, "marine_project_cube", p, token=token)
        push(state, "marine_project_rewards", p, source=data["source"], program=program)
    elif option.key == ("cube",):
        if len(program) == 1:
            push(state, "marine_project_rewards", p, source=data["source"], program=program)
        else:
            push(state, "marine_project_reward_order", p, source=data["source"], token=None, program=program)
        E.take_map_token(state, p, token)
    elif option.key == ("project",):
        push(state, "marine_project_cube", p, token=token)
        if len(program) == 1:
            push(state, "marine_project_rewards", p, source=data["source"], program=program)
        else:
            push(state, "marine_project_reward_order", p, source=data["source"], token=None, program=program)
    else:
        idx = option.key[1]
        remaining = [eff for i, eff in enumerate(program) if i != idx]
        if len(remaining) == 1:
            push(state, "marine_project_effect", p, source=data["source"], effect=remaining[0])
        elif remaining:
            push(state, "marine_project_reward_order", p, source=data["source"], token=None, program=remaining)
        push(state, "marine_project_effect", p, source=data["source"], effect=program[idx])


def _project_cube(state, frame):
    pop(state, frame)
    E.take_map_token(state, frame.player, frame.data["token"])


def _project_rewards(state, frame):
    pop(state, frame)
    for effect in reversed(frame.data["program"]):
        push(state, "marine_project_effect", frame.player, source=frame.data["source"], effect=effect)


def _project_amount(state, p, spec):
    if isinstance(spec, int):
        return spec
    if spec["type"] == "floor_divide":
        return marine_scoring.metric(state, p, spec["metric"]) // spec["divisor"]
    return marine_scoring.metric(state, p, spec)


def _project_effect(state, frame):
    pop(state, frame)
    p = frame.player
    effect = frame.data["effect"]
    kind = effect["type"]
    if kind == "gain":
        E.gain(state, p, effect["resource"], _project_amount(state, p, effect["amount"]))
    elif kind == "reveal_until_icon":
        search_icon(state, p, effect["tag"])
    elif kind == "trigger_reef_dwellers":
        push(state, "marine_reef_group", p)
    else:
        _animal_effect(state, p, frame.data["source"], {"type": kind,
                       "value": _project_amount(state, p, effect.get("amount", 1))})


def _reef_group(state, frame):
    pop(state, frame)
    p = frame.player
    reef = []
    player = state.players[p]
    for source in player.zoo_cards:
        if source in player.rescued_animals:
            continue
        for item in cards.opening_card(state, source).get("reef_abilities", ()):
            if _is_after_action_ability(item["type"]):
                _animal_effect(state, p, source, item)
            else:
                reef.append((source, item))
    if len(reef) == 1:
        source, effect = reef[0]
        _animal_effect(state, p, source, effect)
    elif reef:
        push(state, "marine_reef_order", p, reef=reef)


def _reef_options(state, frame):
    if "items" in frame.data:
        return E._marine_effect_order_options(state, frame)
    reef = frame.data["reef"]
    if state.merge_effect_choices and len(reef) > 1 and all(
        e["type"] in ("money", "reef_money", "appeal") for _, e in reef
    ):
        gains = (("money" if e["type"] == "reef_money" else e["type"], e.get("value")) for _, e in reef)
        label = E.equivalent_gains(state, frame.player, gains)
        if label:
            return [Option(("done",), label)]
    return [Option(("reef", source, index)) for index, (source, _) in enumerate(reef)]


def _reef_apply(state, frame, option):
    if "items" in frame.data:
        return E._marine_effect_order_apply(state, frame, option)
    if option.key == ("done",):
        pop(state, frame)
        for source, effect in frame.data["reef"]:
            _animal_effect(state, frame.player, source, effect)
        return
    source, effect = frame.data["reef"].pop(option.key[2])
    if not frame.data["reef"]:
        pop(state, frame)
    _animal_effect(state, frame.player, source, effect)


register_choice("marine_mark", mark_options, mark_apply)
register_choice("marine_digging", digging_options, digging_apply)
register_choice("marine_trade", trade_options, trade_apply)
register_choice("marine_shark_attack", shark_options, shark_apply)
register_auto("marine_animal_effect", _run_effect)
register_choice("marine_symbiosis", lambda s, f: [Option(("copy", *c)) for c in f.data["choices"]], _symbiosis_apply)
register_choice("marine_take_in_range", _take_options, _take_apply)
register_choice("marine_return_worker", _return_options, _return_apply)
register_choice("marine_sawing", _sawing_options, _sawing_apply)
register_choice("marine_glide", lambda s, f: _hand_subsets(s, f, "glide"), _glide_apply)
register_choice("marine_pouch", lambda s, f: _hand_subsets(s, f, "tuck"), _pouch_apply)
register_choice("marine_glide_reward", _glide_reward_options, _glide_reward_apply)
register_choice("marine_adapt", _adapt_options, _adapt_apply)
register_choice("marine_scuba", _scuba_options, _scuba_apply)
register_auto("marine_university_slot", _university_slot)
register_choice("marine_university_search", lambda s, f: [Option(("search", f.data["icon"])), E.SKIP],
                _university_search)
register_auto("marine_hunter_offer", _hunter_offer)
register_choice("marine_hunter_proof", lambda s, f: [Option(("reveal",)), E.SKIP], _hunter_proof)
register_choice("marine_project_reward_order", _project_reward_options, _project_reward_order)
register_auto("marine_project_cube", _project_cube)
register_auto("marine_project_rewards", _project_rewards)
register_auto("marine_project_effect", _project_effect)
register_auto("marine_reef_group", _reef_group)
register_choice("marine_reef_order", _reef_options, _reef_apply)
