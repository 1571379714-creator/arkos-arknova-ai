"""Sponsors action: play sponsor cards, or advance the break and take money.

`play_sponsor` is the one way a sponsor enters play (this action, the bonus tile, Okapi
Stable): printed points, unique building, immediate effect and icon triggers. The effects
themselves are registered by card id in sponsor_effects.py and sponsor_rules.py.
"""
from .. import cards, effects as E, marine_sponsors, promo, sponsor_rules as SR, tables as T
from ..state import Option, pop, push, register_action, register_auto, register_choice, under


def _budget(state, p, strength):
    return strength + 1 if E.is_upgraded(state, p, "sponsors") else strength


def building_spots(state, p, card_id, *, zoo=None):
    """Legal positions for the card's unique building ([] if none); None if the card has no building."""
    facts = cards.opening_card(state, card_id)
    if state.ruleset == "marine":
        building = facts.get("marine_building")
        if building is None:
            return None
        placement = building.get("placement", {})
        spec = dict(size=building["size"], shape=building["cells"],
                    rock=max(building.get("adjacentRockHexes", 0), placement.get("adjacentRockHexes", 0)),
                    water=max(building.get("adjacentWaterHexes", 0), placement.get("adjacentWaterHexes", 0)),
                    min_border=placement.get("minBorderHexes", 0), needs_adjacency=True)
    else:
        spec = cards.card(card_id).get("building")
    if not spec:
        return None
    player = state.players[p]
    zoo = player.zoo if zoo is None else zoo
    if card_id == "279" and not zoo.cell_owner:
        return []
    spots = zoo.legal_placements(
        "unique", spec["size"], build2="build" in player.upgraded, shape=[tuple(c) for c in spec["shape"]],
        need_rock=spec["rock"], need_water=spec["water"], min_border=spec["min_border"],
        adjacent=spec["needs_adjacency"], any_terrain="219" in player.zoo_cards, allow_terrain=card_id == "279")
    if card_id == "279":
        spots = [cells for cells in spots if all(zoo.mapdef.cells[c].terrain == "water" for c in cells)]
    return spots


def can_play(state, p, card_id):
    """Conditions and (for unique buildings) room on the map; level and money are checked by the caller."""
    c = cards.opening_card(state, card_id)
    if c["type"] != "sponsor":
        return False
    if state.ruleset == "marine":
        return marine_sponsors.meets_requirements(state, p, c) and building_spots(state, p, card_id) != []
    return cards.unmet_requirements(state.players[p], card_id) == 0 and building_spots(state, p, card_id) != []


_MARINE_PORT_IMMEDIATES = frozenset(
    ("207", "208", "225", "227", "262", "265", "267", "268", "272", "273", "275", "276", "280")
)


def _has_marine_immediate(card_id):
    if card_id in marine_sponsors.PORT:
        return card_id in _MARINE_PORT_IMMEDIATES
    return (card_id in E.MARINE_IMMEDIATE
            or (card_id in E.IMMEDIATE and card_id not in SR.BREEDING and card_id != SR.OKAPI))


def _finish_marine_sponsor(state, p, card_id, icons_before, *, building_cells=None, skip_printed=False):
    c = cards.opening_card(state, card_id)
    with E.collect_marine_effects(state, p):
        if not skip_printed:
            for kind in ("appeal", "conservation", "reputation"):
                if c[kind]:
                    under(state, ("card", card_id), E.gain, state, p, kind, c[kind])
        if _has_marine_immediate(card_id):
            E.collect_marine_item(state, p, {"source": card_id, "op": "sponsor_immediate", "card": card_id})
        E.icons_played(state, p, cards.printed_icons(c), icons_before)
        if building_cells is not None:
            building = c["marine_building"]
            E.place_building(state, p, "tunnel" if card_id == "279" else "unique",
                             building["size"], building_cells, name=card_id,
                             bonus_repeats=2 if card_id == "271" else 1)


def play_sponsor(state, p, card_id):
    """Put a sponsor card into play: printed points, unique building, immediate effect, icon triggers.
    The caller has already paid and removed the card from where it came from."""
    player = state.players[p]
    icons_before = cards.icons(player)
    player.zoo_cards.append(card_id)
    promo.on_sponsor_played(state, p, card_id)
    if state.ruleset == "marine":
        SR.init_card_tokens(state, p, card_id)
        c = cards.opening_card(state, card_id)
        if c.get("marine_building"):
            if card_id == "281":
                for kind in ("appeal", "conservation", "reputation"):
                    if c[kind]:
                        under(state, ("card", card_id), E.gain, state, p, kind, c[kind])
                push(state, "sponsor_building", p, card=card_id, icons_before=icons_before, skip_printed=True)
            else:
                push(state, "sponsor_building", p, card=card_id, icons_before=icons_before)
            return
        _finish_marine_sponsor(state, p, card_id, icons_before)
        return
    c = cards.card(card_id)
    # Icon triggers and the immediate effect run now; the building frame is pushed last so
    # that it is the first choice the player makes.
    E.icons_played(state, p, cards.icons_of(card_id), icons_before)
    if card_id in E.IMMEDIATE:
        E.IMMEDIATE[card_id](state, p)
    for kind in ("reputation", "conservation", "appeal"):
        E.gain(state, p, kind, c[kind])
    if c.get("building"):
        push(state, "sponsor_building", p, card=card_id)


def _level(state, p, card_id):
    return SR.sponsor_level(state, p, card_id)


def _playable(state, p, budget, *, upgraded=None, discount=0):
    """(source, card id, extra cost) for sponsor cards the player could play within the level budget."""
    player = state.players[p]
    found = [("hand", c, 0) for c in player.hand]
    if upgraded is None:
        upgraded = E.is_upgraded(state, p, "sponsors")
    if upgraded:
        found += [(("display", i), state.display[i], i + 1) for i in E.cards_in_range(state, p)]
    return [(src, c, extra) for src, c, extra in found
            if player.money >= extra and can_play(state, p, c) and max(0, _level(state, p, c) - discount) <= budget]


def feasible(state, p, strength):
    return True  # the break option is always available


def start(state, p, strength):
    variant = E.action_variant(state, p, "sponsors")
    upgraded = E.is_upgraded(state, p, "sponsors")
    data = dict(strength=strength, budget=_budget(state, p, strength), played=0,
                variant=variant, upgraded=upgraded, extra_used=False, coupon=False, mode=None)
    if variant == 2:
        state.turn["sponsors_income_bonus"] = (p, 5 if upgraded else 3)
        push(state, "sponsors_income_end", p)
    if variant in (3, 4) and upgraded:
        push(state, "sponsors_mode", p, **data)
    elif variant in (1, 3, 4):
        push(state, "sponsors_extra_before", p, **data)
    else:
        push(state, "act_sponsors", p, **data)


def _options(state, frame):
    d = frame.data
    options = []
    if d["played"] == 0 and d.get("mode") != "cards":
        options.append(Option(("break",), f"Break {d['strength']} and take money"))
    for discount in (0, 2) if d.get("coupon") else (0,):
        for src, card_id, extra in _playable(state, frame.player, d["budget"], upgraded=d.get("upgraded"),
                                              discount=discount):
            key = ("play", card_id) if src == "hand" else ("play_display", src[1])
            if discount:
                key += ("sponsor_discount",)
            options.append(Option(key, f"Play {cards.name(state, card_id)}"))
    if d["played"] or not options:
        options.append(Option(("done",), "Finish"))
    return options


def _apply(state, frame, option):
    d = frame.data
    p = frame.player
    player = state.players[p]
    kind = option.key[0]
    if kind in ("break", "done"):
        pop(state, frame)
        _after_extra(state, p, d)
        if kind == "break":
            _money_mode(state, p, d)
        return
    if kind == "play":
        card_id = option.key[1]
        player.hand.remove(card_id)
    else:
        player.money -= option.key[1] + 1
        card_id = E.take_from_display(state, option.key[1])
    discount = 2 if len(option.key) > 2 else 0
    d["budget"] -= max(0, _level(state, p, card_id) - discount)
    if discount:
        d["coupon"] = False
    d["played"] += 1
    if not d.get("upgraded", E.is_upgraded(state, p, "sponsors")):
        pop(state, frame)
        _after_extra(state, p, d)
    elif state.ruleset == "marine":
        push(state, "sponsors_continue", p)
    play_sponsor(state, p, card_id)


def _sponsors_continue(state, frame):
    pop(state, frame)
    if state.stack and state.stack[-1].kind == "act_sponsors" and state.stack[-1].player == frame.player:
        act = state.stack[-1]
        opts = _options(state, act)
        if len(opts) == 1 and opts[0].key == ("done",):
            pop(state, act)
            _after_extra(state, act.player, act.data)


def _money_mode(state, p, data):
    E.gain(state, p, "money", data["strength"] * (2 if data["upgraded"] else 1))
    E.advance_break(state, p, data["strength"])


def _after_extra(state, p, data):
    if (data["variant"] in (1, 3, 4) and not data["extra_used"]
            and not (data["variant"] == 4 and data["upgraded"] and data["mode"] != "money")):
        push(state, "sponsors_extra_after", p, **data)


def _discardable(state, p, upgraded):
    return [cid for cid in state.players[p].hand
            if upgraded or cards.opening_card(state, cid)["type"] == "sponsor"]


def _mode_options(state, frame):
    d = frame.data
    p = frame.player
    options = [Option(("sponsor_money_mode",))]
    playable = _playable(state, p, d["budget"], upgraded=True)
    if d["variant"] == 3 and not playable:
        for discard in _discardable(state, p, True):
            if any(card != discard for _, card, _ in _playable(state, p, d["budget"], upgraded=True, discount=2)):
                playable = True
                break
    if playable:
        options.append(Option(("sponsor_play_mode",)))
    return options


def _mode_apply(state, frame, option):
    pop(state, frame)
    d = frame.data
    d["mode"] = "money" if option.key[0] == "sponsor_money_mode" else "cards"
    if d["variant"] == 4 and d["mode"] == "cards":
        push(state, "act_sponsors", frame.player, **d)
    else:
        push(state, "sponsors_extra_before", frame.player, **d)


def _extra_options(state, frame):
    p, d = frame.player, frame.data
    player = state.players[p]
    options = [E.SKIP]
    if d["variant"] == 1:
        if player.xtokens:
            options.append(Option(("x_for_money",)))
        if player.money >= 5:
            options.append(Option(("money_for_x",)))
        if d["upgraded"]:
            if player.xtokens:
                options.append(Option(("x_for_reputation",)))
            if player.money >= 5:
                options.append(Option(("money_for_reputation",)))
        return options
    discards = _discardable(state, p, d["upgraded"])
    if d["variant"] == 3:
        options.extend(Option(("sponsor_discard_money", cid)) for cid in discards)
        if frame.kind == "sponsors_extra_before" and d["upgraded"] and d["mode"] == "cards":
            options.extend(Option(("sponsor_discard_coupon", cid)) for cid in discards
                           if any(card != cid for _, card, _ in _playable(state, p, d["budget"],
                                                                          upgraded=True, discount=2)))
    elif d["upgraded"]:
        paid = [cid for cid in player.hand if can_play(state, p, cid) and player.money >= _level(state, p, cid)]
        options.extend(Option(("sponsor_discard_play", discard, cid))
                       for discard in discards for cid in paid if discard != cid)
    else:
        folders = [i for i, cid in enumerate(state.display) if cid is not None
                   and cards.opening_card(state, cid)["type"] == "sponsor"]
        options.extend(Option(("sponsor_discard_snap", discard, i))
                       for discard in discards for i in folders)
        if not folders:
            options.extend(Option(("sponsor_discard_snap", discard)) for discard in discards)
    return options


def _extra_apply(state, frame, option):
    pop(state, frame)
    d, p = frame.data, frame.player
    player = state.players[p]
    kind, *args = option.key
    d["extra_used"] = kind != "skip"
    if kind == "sponsor_discard_coupon":
        d["coupon"] = True
    if frame.kind == "sponsors_extra_before":
        push(state, "sponsors_main", p, **d)
    if kind == "skip":
        return
    if d["variant"] == 1:
        source, target = kind.split("_for_")
        if source == "x":
            player.xtokens -= 1
        else:
            player.money -= 5
        E.gain(state, p, "xtoken" if target == "x" else target, 5 if target == "money" else 1)
        return
    player.hand.remove(args[0])
    state.discard.append(args[0])
    if kind == "sponsor_discard_money":
        E.gain(state, p, "money", 4)
    elif kind == "sponsor_discard_snap" and len(args) > 1:
        E.to_hand(state, p, E.take_from_display(state, args[1]), True)
    elif kind == "sponsor_discard_play":
        cid = args[1]
        player.money -= _level(state, p, cid)
        player.hand.remove(cid)
        play_sponsor(state, p, cid)


def _main(state, frame):
    pop(state, frame)
    d, p = frame.data, frame.player
    if d["mode"] == "money":
        _after_extra(state, p, d)
        _money_mode(state, p, d)
    else:
        push(state, "act_sponsors", p, **d)


def _income_end(state, frame):
    pop(state, frame)
    state.turn.pop("sponsors_income_bonus", None)


def _building_options(state, frame):
    spots = building_spots(state, frame.player, frame.data["card"]) or []
    options = [Option(("place", E.cells_key(c)), f"Place the building at {E.cells_key(c)}") for c in spots]
    if state.ruleset == "marine" and not options:
        from ..state import EngineError
        raise EngineError("mandatory sponsor building has no legal placement")
    return options or [E.SKIP]


def _building_apply(state, frame, option):
    pop(state, frame)
    if "icons_before" in frame.data:
        _finish_marine_sponsor(
            state,
            frame.player,
            frame.data["card"],
            frame.data["icons_before"],
            building_cells=frozenset(option.key[1]) if option.key[0] == "place" else None,
            skip_printed=bool(frame.data.get("skip_printed")),
        )
        return
    if option.key[0] == "place":
        c = cards.opening_card(state, frame.data["card"])
        building = c.get("marine_building") or cards.card(frame.data["card"])["building"]
        card_id = frame.data["card"]
        E.place_building(state, frame.player, "tunnel" if card_id == "279" else "unique",
                         building["size"], frozenset(option.key[1]), name=card_id,
                         bonus_repeats=2 if card_id == "271" else 1)


def _paid_options(state, frame):
    """Play one sponsor card from hand by paying its level in money (bonus tile, Okapi Stable)."""
    if any(f.kind == "sponsor_building" and f.player == frame.player for f in state.stack):
        return [E.SKIP]
    player = state.players[frame.player]
    people = state.map_for(frame.player).get("people", ())
    if frame.data.get("free_people"):
        return [Option(("play", c), f"Play {cards.name(state, c)} for free")
                for c in player.hand if (c in people or c == "282") and can_play(state, frame.player, c)] + [E.SKIP]
    return [Option(("play", c), f"Play {cards.name(state, c)} for {_level(state, frame.player, c)} money")
            for c in player.hand
            if can_play(state, frame.player, c) and player.money >= _level(state, frame.player, c)] + [E.SKIP]


def _paid_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "play":
        player = state.players[frame.player]
        if frame.data.get("token_card"):
            player.card_tokens[frame.data["token_card"]] -= 1
        if not frame.data.get("free_people"):
            player.money -= _level(state, frame.player, option.key[1])
        player.hand.remove(option.key[1])
        play_sponsor(state, frame.player, option.key[1])


register_action("sponsors", feasible, start)
register_choice("act_sponsors", _options, _apply)
register_auto("sponsors_continue", _sponsors_continue)
register_choice("sponsor_building", _building_options, _building_apply)
register_choice("paid_sponsor", _paid_options, _paid_apply)
register_choice("sponsors_mode", _mode_options, _mode_apply)
register_choice("sponsors_extra_before", _extra_options, _extra_apply)
register_choice("sponsors_extra_after", _extra_options, _extra_apply)
register_auto("sponsors_main", _main)
register_auto("sponsors_income_end", _income_end)
