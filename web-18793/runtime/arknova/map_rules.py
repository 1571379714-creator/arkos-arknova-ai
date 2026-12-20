"""Special rules of zoo maps 1-8 (Map 0, 3 and A have none beyond their layout).

Every rule checks the affected player's map. The rules attach to
generic hooks: effects.AFTER_BUILD_HOOKS and BREAK_INCOME_HOOKS, CONDITION_ALLOWANCE, SPONSOR_LEVEL_DELTA,
animals.ON_ENCLOSURE_FILLED and engine.EXTRA_OPTIONS / EXTRA_APPLY (the harbour).
The special cells come from tables.MAPS[map]["special"] (axial coordinates).
"""
from . import cards, effects as E, engine, marine, sponsor_rules as SR, tables as T
from .actions import animals
from .hexmap import neighbors
from .state import Option, pop, push, register_auto, register_choice, under

HARBOR_MONEY = 3


def cells_of(state, name, seat=0):
    return state.map_for(seat)["special"].get(name, [])


def _family(state, number, seat):
    return state.map_name_for(seat).removesuffix("a") == f"plan{number}"


def _covered(player, cell):
    return cell in player.zoo.cell_owner


def _adjacent(cells, target):
    return any(n in target for c in cells for n in neighbors(c))


# ---- Map 1: observation tower -------------------------------------------------------------

OBSERVATION_APPEAL = 2


def _tower(state, p, building):
    if _family(state, 1, p) and _adjacent(building.cells, cells_of(state, "observation_tower", p)):
        under(state, ("obs_tower",), E.gain, state, p, "appeal", OBSERVATION_APPEAL)


# ---- Map 2: outdoor area ------------------------------------------------------------------

OUTDOOR_EXTRA_SIZE = 2


def _outdoor(state, p, building):
    if _family(state, 2, p) and building.kind == "enclosure":
        building.extra_size = OUTDOOR_EXTRA_SIZE if _adjacent(building.cells, cells_of(state, "outdoor_area", p)) else 0


# ---- Map 4: commercial harbour ------------------------------------------------------------

def harbor_active(state, p):
    return _family(state, 4, p) and any(_covered(state.players[p], c)
                                      for c in cells_of(state, "harbor_connecting_building_space", p))


def _harbor_options(state, frame):
    p = frame.player
    if (not harbor_active(state, p) or p != state.current or state.turn_flags.get("harbor")
            or any(f.kind in ("break", "setup_keep", "action_draft", "final_scoring", "sell", "token") for f in state.stack)):
        return []
    return [Option(("harbor", c), f"Harbour: discard {cards.name(state, c)} for {HARBOR_MONEY} money")
            for c in sorted(set(state.players[p].hand)) if _harbor_leaves_options(state, frame, c)]


def _harbor_after_options(state, frame):
    p = frame.player
    return [
        Option(("sell", c), f"Harbour: discard {cards.name(state, c)} for {HARBOR_MONEY} money")
        for c in sorted(set(state.players[p].hand))
    ] + [E.SKIP]


def _harbor_after_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "skip":
        return
    p = frame.player
    player = state.players[p]
    player.hand.remove(option.key[1])
    state.discard.append(option.key[1])
    state.turn_flags["harbor"] = True
    E.gain(state, p, "money", HARBOR_MONEY)


def push_harbor_after_if_needed(state, p):
    if (
        state.ruleset == "marine"
        and harbor_active(state, p)
        and not state.turn_flags.get("harbor")
        and state.players[p].hand
    ):
        push(state, "sell", p)
        return True
    return False


def _mentions(key, card_id):
    return any(k == card_id or (isinstance(k, tuple) and _mentions(k, card_id)) for k in key)


def _harbor_leaves_options(state, frame, card_id):
    """Discarding `card_id` must not leave the pending decision with nothing to choose: in the middle of an
    action that plays a hand card (say, an association action whose only options play this card), discarding
    that card would. A hand discard is exempt (_harbor_apply ends it once satisfied). Only cards that the
    pending options name are checked, by computing the options without the card."""
    if frame.kind == "discard_hand":
        return True
    options = engine.legal_options(state, extras=False)
    if not any(_mentions(o.key, card_id) for o in options):
        return True
    hand = state.players[frame.player].hand
    i = hand.index(card_id)
    hand.pop(i)
    cached, state.cached_options = state.cached_options, None
    use_cache, state.cache_options = state.cache_options, False
    try:
        rem = engine.CHOICES[frame.kind][0](state, frame)
        if frame.kind == "act_association" and not frame.data.get("used"):
            rem = [o for o in rem if o.key != ("done",)]
        elif frame.kind == "act_animals" and not frame.data.get("played") and frame.data.get("phase") == "play":
            rem = [o for o in rem if o.key != ("done",)]
        return bool(rem)
    finally:
        hand.insert(i, card_id)
        state.cached_options, state.cache_options = cached, use_cache


def _harbor_apply(state, frame, option):
    player = state.players[frame.player]
    player.hand.remove(option.key[1])
    state.discard.append(option.key[1])
    state.turn_flags["harbor"] = True
    E.gain(state, frame.player, "money", HARBOR_MONEY)
    # The decision stays pending; if it is a hand discard that this discard has satisfied (hand empty, or down to
    # the hand limit at a break), it ends here: otherwise it would offer nothing (a crash) or force discards
    # below the limit.
    top = state.stack[-1]
    if top.kind == "discard_hand" and top.player == frame.player:
        limit = top.data.get("limit")
        if not player.hand or (limit is not None and len(player.hand) <= limit):
            pop(state, top)


# ---- Map 5: park restaurant ---------------------------------------------------------------

def _restaurant_income(state, p):
    if not _family(state, 5, p):
        return
    player = state.players[p]
    n = sum(1 for r in cells_of(state, "park_restaurant", p) for c in neighbors(r)
            if c in player.zoo.mapdef.cells and _covered(player, c))
    E.gain(state, p, "money", n)


# ---- Map 6: research institute -------------------------------------------------------------

def _institute(state, player, card_id):
    if _family(state, 6, player.idx) and any(_covered(player, c)
                                           for c in cells_of(state, "institute_connecting_building_space", player.idx)):
        return 1
    return 0


# ---- Map 7: ice cream parlours ------------------------------------------------------------

def _ice_cream(state, p):
    if not _family(state, 7, p):
        return
    player = state.players[p]
    if all(_covered(player, c) for c in cells_of(state, "kiosk_bonus", p)):
        E.gain(state, p, "money", player.zoo.count("kiosk"))


# ---- Map 8: Hollywood Hills ---------------------------------------------------------------

def _hollywood(state, p, building):
    if state.ruleset == "marine" or not _family(state, 8, p):
        return
    for _ in range(sum(1 for c in building.cells if c in cells_of(state, "H", p))):
        SR.reveal_until(state, p, lambda cid: cards.opening_card(state, cid)["type"] == "sponsor")


def _hollywood_level(state, p, card_id):
    player = state.players[p]
    if _family(state, 8, p) and all(_covered(player, c) for c in cells_of(state, "H", p)):
        return -1
    return 0


_BOARD_MUTATING_BREAK_OPS = frozenset({
    "optional_build",
    "optional_choose_and_build",
    "optional_remove_empty_standard_enclosure",
})


def _map_region_income(state, frame):
    from .state import under

    pop(state, frame)
    p = frame.player
    region_id = frame.data["region_id"]
    board = state.map_for(p)
    region = next((r for r in board.get("regions", ()) if r["id"] == region_id), None)
    if region is not None and region["cells"] <= state.players[p].zoo.cell_owner.keys():
        under(state, ("income", "map"), E.apply_map_rewards, state, p, region["incomeWhileComplete"])


def _new_maps_income(state, p):
    board = state.map_for(p)
    player = state.players[p]
    for region in reversed(board.get("regions", ())):
        if region["cells"] <= player.zoo.cell_owner.keys():
            push(state, "map_region_income", p, region_id=region["id"])
    E.gain(state, p, "money", 2 * len(player.stored_cards))


def _flat_map_income_amount(state, p):
    player = state.players[p]
    total = 2 * len(player.stored_cards)
    if _family(state, 5, p):
        total += sum(
            1
            for r in cells_of(state, "park_restaurant", p)
            for c in neighbors(r)
            if c in player.zoo.mapdef.cells and _covered(player, c)
        )
    if _family(state, 7, p) and all(_covered(player, c) for c in cells_of(state, "kiosk_bonus", p)):
        total += player.zoo.count("kiosk")
    return total


def _break_order_options(state, frame):
    items = frame.data["items"]
    if state.merge_effect_choices and len(items) > 1:
        board = state.map_for(frame.player)
        player = state.players[frame.player]
        gains = []
        has_appeal_track = False
        appeal_delta = 0
        for kind, key in items:
            if kind == "appeal":
                has_appeal_track = True
                parsed = [("money", T.appeal_income(player.appeal))]
            elif kind == "kiosk":
                parsed = [("money", player.zoo.kiosk_income())]
            elif kind == "map":
                parsed = [("money", _flat_map_income_amount(state, frame.player))]
            elif kind in ("token", "token_once"):
                immediate, income = board["tokens"][int(key)]
                program = income if "placement" in board else immediate
                if kind == "token_once" and program:
                    program = [{**program[0], "repeat": 1}]
                parsed = E.map_program_gains(program)
            elif kind == "region":
                region = next(r for r in board["regions"] if r["id"] == key)
                covered = region["cells"] <= player.zoo.cell_owner.keys()
                program = region["incomeWhileComplete"] if covered else ()
                parsed = E.map_program_gains(program)
            else:
                break  # Sponsor income may compute or unlock further effects.
            if parsed is None:
                break
            gains.extend(parsed)
            appeal_delta += sum(amt for res, amt in parsed if res == "appeal")
        else:
            if not (has_appeal_track and T.appeal_income(player.appeal + appeal_delta) != T.appeal_income(player.appeal)):
                label = E.equivalent_gains(state, frame.player, gains)
                if label:
                    return [Option(("done",), label)]
    labels = {"appeal": "领取魅力轨收入", "kiosk": "领取贩售亭收入", "map": "领取地图收入"}
    return [Option(("token", kind, str(key), idx), labels.get(kind, ""))
            for idx, (kind, key) in enumerate(items)]


def _break_order_apply(state, frame, option):
    pop(state, frame)
    items = frame.data["items"]
    if option.key == ("done",):
        for kind, key in reversed(items):
            push(state, "break_income_entry", frame.player, kind=kind, key=key)
        return
    _, kind, key, idx = option.key
    p = frame.player
    remaining = [it for i, it in enumerate(items) if i != idx]
    if remaining:
        push(state, "token", p, items=remaining)
    _run_break_income_entry(state, p, kind, key)


def _break_income_entry(state, frame):
    pop(state, frame)
    _run_break_income_entry(state, frame.player, frame.data["kind"], frame.data["key"])


def _run_break_income_entry(state, p, kind, key):
    from . import marine_sponsors
    from .state import under

    player = state.players[p]
    if kind == "appeal":
        under(state, ("income", "appeal"), E.gain, state, p, "money", T.appeal_income(player.appeal))
    elif kind == "kiosk":
        under(state, ("income", "kiosk"), E.gain, state, p, "money", player.zoo.kiosk_income())
    elif kind == "map":
        _flat_map_income(state, p)
    elif kind == "region":
        push(state, "map_region_income", p, region_id=key)
    elif kind in ("token", "token_once"):
        tok_idx = int(key)
        board = state.map_for(p)
        immediate, income = board["tokens"][tok_idx]
        program = income if "placement" in board else immediate
        if kind == "token_once" and program:
            program = [{**program[0], "repeat": 1}]
        under(state, ("income", "token"), E.apply_map_rewards, state, p, program)
    elif kind == "sponsor":
        if state.ruleset == "marine" and key in marine_sponsors.PORT:
            marine_sponsors.income(state, p, key)
        elif key in E.INCOME:
            under(state, ("income", key), E.INCOME[key], state, p)


def _flat_map_income(state, p):
    from .state import under

    under(state, ("income", "map"), _restaurant_income, state, p)
    under(state, ("income", "map"), _ice_cream, state, p)
    under(state, ("income", "map"), E.gain, state, p, "money", 2 * len(state.players[p].stored_cards))


def push_arcade_break_order(state, p):
    """Arcade income reads live appeal, which other pending income can change."""
    player = state.players[p]
    if "281" not in player.zoo_cards:
        return False
    board = state.map_for(p)
    items = [("appeal", "track"), ("kiosk", "income"), ("map", "income")]
    items.extend(("region", r["id"]) for r in board.get("regions", ()) if r["incomeWhileComplete"])
    items.extend(("token", str(i)) for i, (on_map, (_, income)) in enumerate(zip(player.tokens, board["tokens"]))
                 if not on_map and income)
    items.extend(("sponsor", cid) for cid in player.zoo_cards if cid in E.INCOME
                 or (state.ruleset == "marine" and cid in ("265", "274")))
    push(state, "token", p, items=items)
    return True


def push_marine_break_order_if_needed(state, p):
    from . import marine_sponsors

    if state.ruleset != "marine":
        return False
    board = state.map_for(p)
    player = state.players[p]
    region_items = [("region", r["id"]) for r in (board.get("regions") or ())]
    token_items = []
    for idx, (on_map, (_, inc)) in enumerate(zip(player.tokens, board["tokens"])):
        if not on_map and inc:
            repeats = max(1, inc[0].get("repeat", 1)) if len(inc) == 1 else 1
            if repeats > 1:
                token_items.extend(("token_once", str(idx)) for _ in range(repeats))
            else:
                token_items.append(("token", str(idx)))
    sponsor_items = [
        ("sponsor", cid)
        for cid in player.zoo_cards
        if (cid in ("265", "274")) or (cid not in marine_sponsors.PORT and cid in E.INCOME)
    ]
    if not (region_items or token_items or sponsor_items):
        return False
    items = [("appeal", "track"), ("kiosk", "income"), ("map", "income")] + region_items + token_items + sponsor_items
    push(state, "token", p, items=items)
    return True


def _return_stored_options(state, frame):
    if any(f.kind in ("setup_keep", "action_draft", "final_scoring") for f in state.stack):
        return []
    return [Option(("return_stored", card)) for card in state.players[frame.player].stored_cards]


def _return_stored(state, frame, option):
    player = state.players[frame.player]
    player.stored_cards.remove(option.key[1])
    E.to_hand(state, frame.player, option.key[1], False)


CONTINENT_REWARDS = {
    "reputation_1": {"op": "gain", "resource": "reputation", "count": 1},
    "money_4": {"op": "gain", "resource": "money", "count": 4},
    "appeal_2": {"op": "gain", "resource": "appeal", "count": 2},
    "clever_1": {"op": "optional_move_action_card"},
    "free_kiosk_or_pavilion": {"op": "optional_choose_and_build", "choices": ("kiosk", "pavilion")},
}


def offer_continent_reward(state, p, continent=None):
    player = state.players[p]
    choices = [tag for tag in state.map_for(p).get("continent_areas", ())
               if tag not in player.claimed_continents and (continent is None or continent == tag)]
    if choices:
        push(state, "map_continent_reward", p, continents=choices)


def queue_continent_arrival(state, p, card, buildings):
    areas = state.map_for(p).get("continent_areas")
    if not areas:
        return
    player = state.players[p]
    footprint = {cell for b in buildings for cell in player.zoo.buildings[b].cells}
    if E.collecting_marine_effects(state, p):
        for tag, cells in areas.items():
            if tag in card["tags"] and tag not in player.claimed_continents and cells & footprint:
                E.collect_marine_item(state, p, {"source": "map9", "op": "continent_arrival", "continent": tag})
        return
    for tag, cells in reversed(tuple(areas.items())):
        if tag in card["tags"] and tag not in player.claimed_continents and cells & footprint:
            push(state, "map_continent_arrival", p, continent=tag)


def _continent_arrival(state, frame):
    pop(state, frame)
    offer_continent_reward(state, frame.player, frame.data["continent"])


def _continent_options(state, frame):
    claimed = state.players[frame.player].claimed_continents
    return [Option(("claim_continent", tag, reward)) for tag in frame.data["continents"]
            if tag not in claimed for reward in CONTINENT_REWARDS] + [E.SKIP]


def _continent_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "skip":
        return
    _, tag, reward = option.key
    p = frame.player
    claimed = state.players[p].claimed_continents
    claimed.add(tag)
    effects = [CONTINENT_REWARDS[reward]]
    if len(claimed) == len(state.map_for(p)["continent_areas"]):
        effects.append({"op": "gain", "resource": "conservation", "count": 1})
    E.apply_map_rewards(state, p, effects)


def _rescue_digging(state, frame, option):
    verb, *args = option.key
    card_id = None if verb == "skip" else state.display[args[0]] if verb == "discard_display" else args[0]
    marine.digging_apply(state, frame, option)
    player = state.players[frame.player]
    if card_id and card_id in state.discard and len(player.rescued_animals) < 3:
        card = cards.opening_card(state, card_id)
        if card["type"] == "animal" and "pet" not in card["tags"]:
            push(state, "map_rescue_animal", frame.player, card=card_id)


def _rescue_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "skip":
        return
    p, card_id = frame.player, frame.data["card"]
    player = state.players[p]
    before = cards.icons(player)
    state.discard.remove(card_id)
    player.zoo_cards.append(card_id)
    player.rescued_animals.add(card_id)
    with E.collect_marine_effects(state, p):
        E.icons_played(state, p, cards.printed_icons(cards.opening_card(state, card_id)), before)
        SR.on_animal_played(state, p, card_id)
        for hook in animals.ON_ANIMAL_PLAYED:
            hook(state, p, card_id)


def register():
    E.AFTER_BUILD_HOOKS.extend([_outdoor, _hollywood])
    animals.ON_ENCLOSURE_FILLED.append(_tower)
    E.BREAK_INCOME_HOOKS.extend([_restaurant_income, _ice_cream, _new_maps_income])
    E.CONDITION_ALLOWANCE.append(_institute)
    E.SPONSOR_LEVEL_DELTA.append(_hollywood_level)
    engine.EXTRA_OPTIONS.append(_harbor_options)
    engine.EXTRA_APPLY["harbor"] = _harbor_apply
    engine.EXTRA_OPTIONS.append(_return_stored_options)
    engine.EXTRA_APPLY["return_stored"] = _return_stored


register()

register_auto("map_continent_arrival", _continent_arrival)
register_choice("map_continent_reward", _continent_options, _continent_apply)
register_choice("map_rescue_digging", marine.digging_options, _rescue_digging)
register_choice("map_rescue_animal", lambda s, f: [Option(("rescue", f.data["card"])), E.SKIP], _rescue_apply)
register_auto("map_region_income", _map_region_income)
register_choice("token", _break_order_options, _break_order_apply)
register_auto("break_income_entry", _break_income_entry)
register_choice("sell", _harbor_after_options, _harbor_after_apply)
