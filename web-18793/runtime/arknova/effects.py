"""Shared game effects: gains, track bonuses, the display, and placing buildings.

Action modules and card effects should go through these helpers so that track
bonuses and follow-up choices are triggered consistently. Helpers that need a
player decision push a choice frame; it resolves before the caller's frame continues.
"""
from contextlib import contextmanager

from . import cards, tables as T
from .state import EngineError, Option, log, note, pop, push, register_auto, register_choice, under


def collecting_marine_effects(state, p):
    cur = getattr(state, "_marine_collector", None)
    return state.ruleset == "marine" and cur is not None and cur[0] == p


def collect_marine_item(state, p, item):
    if not collecting_marine_effects(state, p):
        return False
    state._marine_collector[1].append(item)
    return True


@contextmanager
def collect_marine_effects(state, p, *, always_defer=False):
    if state.ruleset != "marine":
        yield None
        return
    cur = getattr(state, "_marine_collector", None)
    if cur is not None and cur[0] == p:
        yield cur[1]
        return
    bucket = []
    prev = cur
    state._marine_collector = (p, bucket)
    try:
        yield bucket
    finally:
        state._marine_collector = prev
        if bucket:
            queue_marine_effects(state, p, bucket, always_defer=always_defer)


def queue_marine_effects(state, p, items, *, always_defer=False):
    items = list(items)
    if not items:
        return
    if len(items) == 1 and not always_defer:
        _run_marine_effect_item(state, p, items[0])
        return
    if len(items) == 1:
        push(state, "marine_effect_item", p, item=items[0])
        return
    push(state, "marine_reef_order", p, items=items)


def _marine_pure_gain(state, p, item):
    op = item["op"]
    if op == "gain":
        return [(item["kind"], item["amount"])]
    if op == "map_reward":
        return map_program_gains([item["effect"]])
    if op == "icon_trigger" and item.get("card") == "262":
        return [("appeal", 1), ("money", 2)]
    if op == "animal_effect":
        eff = item["effect"]
        kind = eff.get("type")
        if kind in ("money", "reef_money", "appeal", "conservation", "conservation_point", "reputation"):
            res = {"reef_money": "money", "conservation_point": "conservation"}.get(kind, kind)
            return [(res, eff.get("value"))]
        if kind == "petting_zoo_animal":
            return [("appeal", 3 * cards.icons(state.players[p]).get("pet", 0))]
        if kind == "water_affinity":
            player = state.players[p]
            b_id, _ = player.housing[item["source"]]
            bld = player.zoo.buildings[b_id]
            amt = eff.get("value", 0) if player.zoo.adjacent_terrain(bld.cells, "water") else 0
            return [("appeal", amt)]
    return None


def _marine_effect_order_options(state, frame):
    items = frame.data["items"]
    if state.merge_effect_choices and len(items) > 1:
        gains = []
        for item in items:
            parsed = _marine_pure_gain(state, frame.player, item)
            if parsed is None:
                break
            gains.extend(parsed)
        else:
            label = equivalent_gains(state, frame.player, gains)
            if label:
                return [Option(("done",), label)]
    return [
        Option(("reef", str(it["source"]), idx) if str(it["source"]).isdigit() else ("reef", idx))
        for idx, it in enumerate(items)
    ]


def _marine_effect_order_apply(state, frame, option):
    pop(state, frame)
    p = frame.player
    items = frame.data["items"]
    if option.key == ("done",):
        for item in reversed(items):
            push(state, "marine_effect_item", p, item=item)
        return
    idx = option.key[-1]
    remaining = [it for i, it in enumerate(items) if i != idx]
    if remaining:
        if len(remaining) == 1 and state.merge_effect_choices:
            push(state, "marine_effect_item", p, item=remaining[0])
        else:
            push(state, "marine_reef_order", p, items=remaining)
    _run_marine_effect_item(state, p, items[idx])


def _marine_effect_item_auto(state, frame):
    pop(state, frame)
    _run_marine_effect_item(state, frame.player, frame.data["item"])


def _run_marine_effect_item(state, p, item):
    op = item["op"]
    if op == "gain":
        if item.get("cause") is not None:
            under(state, item["cause"], gain, state, p, item["kind"], item["amount"])
        else:
            gain(state, p, item["kind"], item["amount"])
    elif op == "map_reward":
        _execute_marine_map_reward(state, p, item["effect"])
    elif op == "reveal_sponsor":
        from . import sponsor_rules as SR
        SR.reveal_until(state, p, lambda cid: cards.opening_card(state, cid)["type"] == "sponsor")
    elif op == "archaeologist":
        push(state, "archaeologist", p)
    elif op == "okapi_stable":
        from . import sponsor_rules as SR
        SR.run_marine_okapi(state, p)
    elif op == "icon_trigger":
        from . import sponsor_effects as SE
        SE.run_marine_icon_trigger(state, p, item["card"])
    elif op == "clever":
        push(state, "clever", p)
    elif op == "sponsor_immediate":
        from . import marine_sponsors
        cid = item["card"]
        if cid in marine_sponsors.PORT:
            marine_sponsors.immediate(state, p, cid)
        elif cid in MARINE_IMMEDIATE:
            MARINE_IMMEDIATE[cid](state, p)
        elif cid in IMMEDIATE:
            IMMEDIATE[cid](state, p)
    elif op == "animal_effect":
        from . import marine
        marine._animal_effect(state, p, item["source"], item["effect"])
    elif op == "continent_arrival":
        from .map_rules import offer_continent_reward
        offer_continent_reward(state, p, item["continent"])
    elif op == "university_search":
        push(state, "marine_university_search", p, icon=item["icon"])
    else:
        raise EngineError(f"unknown marine effect item {op!r}")


# ---- deck and display -------------------------------------------------------

def draw_from_deck(state):
    if not state.deck:
        state.deck, state.discard = state.discard, []
        state.rng.shuffle(state.deck)
    return state.deck.pop() if state.deck else None


def to_hand(state, p, card, public):
    """Put a card into player p's hand; `public` cards are also noted in public_hand (once)."""
    player = state.players[p]
    player.hand.append(card)
    if public and card not in player.public_hand:
        player.public_hand.append(card)


def cards_in_range(state, p):
    """Display indices (folder - 1) the player may take from by reputation."""
    folders = T.reputation_folders(state.players[p].reputation)
    return [i for i in range(folders) if state.display[i] is not None]


def _display_departure(state, card_id, *, discard):
    owner = state.display_marks.pop(card_id, None)
    if owner is None:
        if discard:
            state.discard.append(card_id)
        return
    if discard:
        to_hand(state, owner, card_id, True)
    else:
        gain(state, owner, "money", 2)


def take_from_display(state, index):
    card_id, state.display[index] = state.display[index], None
    _display_departure(state, card_id, discard=False)
    return card_id


def discard_from_display(state, index, *, refill_first=False):
    card_id, state.display[index] = state.display[index], None
    if refill_first:
        refill_display(state)
    _display_departure(state, card_id, discard=True)


def refill_display(state, *, opening=False):
    kept = [c for c in state.display if c is not None]
    if state.ruleset == "marine" and not opening:
        from .marine import refill_waves
        def discard_batch(batch):
            for card_id in batch:
                _display_departure(state, card_id, discard=True)

        kept = refill_waves(kept, lambda: draw_from_deck(state), discard_batch,
                            lambda card: cards.opening_card(state, card).get("wave", False))
        state.display = kept + [None] * (T.DISPLAY_SIZE - len(kept))
        return
    while len(kept) < T.DISPLAY_SIZE:
        card_id = draw_from_deck(state)
        if card_id is None:
            break
        kept.append(card_id)
    state.display = kept + [None] * (T.DISPLAY_SIZE - len(kept))


def advance_break(state, p, steps):
    """Move the break token; the player who reaches the end triggers the break and gains an X-token."""
    if state.break_by is not None or steps <= 0:
        return
    state.break_pos = min(state.break_pos + steps, T.BREAK_TRACK[state.n])
    if state.break_pos >= T.BREAK_TRACK[state.n]:
        state.break_by = p
        log(state, f"P{p} triggers a break")
        note(state, p, "break_triggered")
        under(state, ("break",), gain, state, p, "xtoken", 1)


def is_upgraded(state, p, action):
    """Side II of the action card in use; a borrowed card (Hypnosis) uses its owner's side."""
    if state.borrowed and state.borrowed[0] == action:
        return state.borrowed[1]
    return action in state.players[p].upgraded


def action_variant(state, p, action):
    if state.ruleset != "marine":
        return 0
    if state.borrowed and state.borrowed[0] == action:
        return state.borrowed[2]
    return state.players[p].action_variants.get(action, 0)


# ---- action card tokens -------------------------------------------------

IMMUNITY_CARDS = {"225"}  # Quarantine Lab
INTERACTIVE_MIN_APPEAL = 5
VENOM_COST = 2
CONSTRICTION_PENALTY = 2


def affected(state, q):
    """Whether Venom, Constriction, Hypnosis and Pilfering can target player q."""
    player = state.players[q]
    return player.appeal >= INTERACTIVE_MIN_APPEAL and not IMMUNITY_CARDS & set(player.zoo_cards)


def tokens_on(state, p, action):
    return state.players[p].action_tokens.get(action, [])


def add_action_token(state, p, action, token):
    """Put a token on an action card. Venom and Constriction: at most one of each per card."""
    held = state.players[p].action_tokens.setdefault(action, [])
    if token != "multiplier" and token in held:
        return False
    held.append(token)
    return True


def remove_action_token(state, p, action, token):
    held = state.players[p].action_tokens.get(action, [])
    if token in held:
        held.remove(token)
    if not held:
        state.players[p].action_tokens.pop(action, None)


def has_venom(state, p):
    return any("venom" in held for held in state.players[p].action_tokens.values())


# ---- card effect registries ----------------------------------------------
# Sponsor (and final scoring) card effects register here by card id.

ICON_TRIGGERS = {}  # card id -> fn(state, owner, player, icons, new_icons): icons were played into player's zoo
IMMEDIATE = {}      # card id -> fn(state, p): when the card is played
MARINE_IMMEDIATE = {}  # card id -> fn(state, p): marine-only immediate effects
INCOME = {}         # card id -> fn(state, p): in every break
BREAK_INCOME_HOOKS = []  # fn(state, p): extra income in every break (map rules)
CONDITION_ALLOWANCE = []  # fn(state, player, card_id) -> int: animal conditions that may be ignored (map rules)
SPONSOR_LEVEL_DELTA = []  # fn(state, p, card_id) -> int: change to a sponsor's level (map rules)
ENDGAME = {}        # card id -> fn(state, p): at final scoring; use score(), not gain()
MARINE_ENDGAME = {}  # card id -> fn(state, p): marine-only final scoring effects


def register(table, *card_ids):
    def wrap(fn):
        for card_id in card_ids:
            table[card_id] = fn
        return fn
    return wrap


def icons_played(state, p, icons, before):
    """Announce icons added to player p's zoo. `before` is that zoo's icon count beforehand."""
    if not icons:
        return
    new_icons = [i for i in icons if not before.get(i)]
    if state.ruleset == "marine":
        from . import marine_sponsors
    for step in range(state.n):
        owner = (p + step) % state.n
        for card_id in list(state.players[owner].zoo_cards):
            if state.ruleset == "marine" and card_id in marine_sponsors.PORT:
                under(state, ("card", card_id), marine_sponsors.icon_trigger, state, owner, p, card_id, icons, new_icons)
                continue
            trigger = ICON_TRIGGERS.get(card_id)
            if trigger:
                under(state, ("card", card_id), trigger, state, owner, p, icons, new_icons)


def score(state, p, kind, amount):
    """Final-scoring gain: no track bonuses, no follow-up choices."""
    player = state.players[p]
    if kind == "conservation":
        player.conservation += amount
    elif kind == "appeal":
        player.appeal += amount
    else:
        raise ValueError(kind)


# ---- gains ------------------------------------------------------------------

def apply_effects(state, p, effects):
    for kind, amount in effects:
        gain(state, p, kind, amount)


def map_building(definition):
    if definition.startswith("standard_"):
        return "enclosure", int(definition.split("_")[1])
    return {"kiosk": ("kiosk", 1), "pavilion": ("pavilion", 1),
            "reptile_house": ("reptile_house", 5), "large_bird_aviary": ("aviary", 5)}[definition]


def apply_map_rewards(state, p, program):
    if not program:
        return
    if not isinstance(program[0], dict):
        apply_effects(state, p, program)
    elif collecting_marine_effects(state, p):
        for effect in program:
            op = effect["op"]
            if op in ("mask_next_action_strength", "unlock_map_ability") or (
                    "action" in state.turn and op in ("optional_move_action_card", "choose_unmarked_display_animal", "mark_display_animal")):
                _execute_marine_map_reward(state, p, effect)
            else:
                collect_marine_item(state, p, {"source": "map", "op": "map_reward", "effect": effect})
    else:
        for effect in reversed(program):
            push(state, "marine_map_reward", p, effect=effect)


def _marine_map_reward(state, frame):
    pop(state, frame)
    _execute_marine_map_reward(state, frame.player, frame.data["effect"])


def _execute_marine_map_reward(state, p, effect):
    from . import abilities, engine, marine

    op, amount = effect["op"], effect.get("count", 1)
    direct = {"take_card": "card", "hire_worker": "worker", "upgrade_action_card": "upgrade",
              "gain_partner_zoo": "partner_zoo", "gain_university": "university",
              "place_multiplier_token": "multiplier", "optional_play_sponsor_for_money": "sponsor_for_money"}
    if op in direct:
        gain(state, p, direct[op], amount)
    elif op == "gain":
        kind = effect["resource"]
        gain(state, p, "xtoken" if kind == "x_tokens" else kind, amount)
    elif op == "snap":
        _mandatory_snap(state, p)
    elif op == "mask_next_action_strength":
        pass  # Strength derives from current coverage and development.
    elif op == "return_association_worker":
        marine.offer_return_worker(state, p)
    elif op == "store_hand_card":
        player = state.players[p]
        if len(player.stored_cards) < 3 and player.hand:
            push(state, "map_store_card", p)
    elif op == "adaptation":
        marine.adapt(state, p, amount)
    elif op == "hunter":
        abilities.ABILITIES["HUNTER"](state, p, None, amount)
    elif op == "optional_remove_empty_standard_enclosure":
        if any(b.kind == "enclosure" and not b.occupied for b in state.players[p].zoo.buildings):
            push(state, "marine_sawing", p)
    elif op == "take_display_cards" and effect["filter"]["kind"] == "animal":
        for i, cid in enumerate(state.display):
            if cid and cards.opening_card(state, cid)["type"] == "animal":
                to_hand(state, p, take_from_display(state, i), True)
    elif op == "optional_play_sponsor" and effect.get("filter", {}).get("personSponsor"):
        push(state, "paid_sponsor", p, free_people=True)
    elif op == "optional_play_sponsor" and state.map_name_for(p) == "plan9":
        push(state, "paid_sponsor", p)
    elif op == "optional_digging" and effect.get("rescueHandler") == "map10_rescue_station":
        push(state, "map_rescue_digging", p, left=1)
    elif op == "remove_continent_area_marker":
        from .map_rules import offer_continent_reward
        offer_continent_reward(state, p)
    elif op == "shark_attack":
        if marine.shark_targets(state, p):
            push(state, "marine_shark_attack", p, count=amount)
    elif op == "map_wave":
        for i, card in enumerate(state.display):
            if card is not None:
                discard_from_display(state, i)
                break
        refill_display(state)
    elif op in ("optional_build", "optional_choose_and_build"):
        defs = [effect["definitionId"]] if op == "optional_build" else effect["choices"]
        push(state, "free_build", p, kinds=[map_building(definition) for definition in defs])
    elif op == "optional_move_action_card":
        for _ in range(effect.get("repeat", 1)):
            if "action" in state.turn:
                abilities.after_finishing(state, "clever", p)
            else:
                push(state, "clever", p)
    elif op == "optional_extra_action":
        engine.offer_extra_action(state, p, T.ACTIONS)
    elif op == "optional_pouch_hand_cards":
        abilities.ABILITIES["POUCH"](state, p, None, effect["maximum"])
    elif op == "unlock_map_ability" and effect["abilityId"] == "tournament_discard_boost":
        state.players[p].discard_boost_unlocked = True
    elif op in ("choose_unmarked_display_animal", "mark_display_animal"):
        if "action" in state.turn:
            abilities.after_finishing(state, "marine_mark", p)
        elif marine.has_markable_display_animal(state):
            push(state, "marine_mark", p)
    elif op == "shuffle_discard_pile_face_down_and_draw":
        abilities.ABILITIES["SCAVENGING"](state, p, None, amount)
    else:
        raise EngineError(f"unported Marine map reward {op}")


register_auto("marine_map_reward", _marine_map_reward)


def _map_store_options(state, frame):
    return [Option(("store_card", card)) for card in state.players[frame.player].hand] + [SKIP]


def _map_store_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "store_card":
        player = state.players[frame.player]
        player.hand.remove(option.key[1])
        player.stored_cards.append(option.key[1])


register_choice("map_store_card", _map_store_options, _map_store_apply)


def map_program_gains(program):
    """Decode only map rewards which grant a fixed amount to their owner."""
    if any(not isinstance(e, dict) or e.get("op") != "gain" or e.get("target", "owner") != "owner"
           for e in program):
        return None
    return [("xtoken" if e["resource"] == "x_tokens" else e["resource"], e.get("count", 1))
            for e in program]


def equivalent_gains(state, p, gains):
    """Describe mandatory gains whose order cannot change state or expose a choice."""
    from . import map_rules

    player = state.players[p]
    if (player.stored_cards or player.has_track_tile("sponsor") or player.has_track_tile("extra_shift_1")
            or (player.hand and map_rules.harbor_active(state, p) and not state.turn_flags.get("harbor"))):
        return None
    labels = {"money": "元", "appeal": "魅力", "xtoken": "个 X"}
    totals = {}
    for kind, amount in gains:
        if kind not in labels or type(amount) is not int or amount <= 0:
            return None
        if kind == "money" and state.turn.get("sponsors_income_bonus", (None, 0))[0] == p:
            return None
        totals[kind] = totals.get(kind, 0) + amount
    x = min(totals.get("xtoken", 0), max(0, T.MAX_XTOKENS - player.xtokens))
    if x:
        totals["xtoken"] = x
    else:
        totals.pop("xtoken", None)
    return "领取 " + "、".join(f"{n} {labels[k]}" for k, n in totals.items()) if totals else "结算奖励"


def gain(state, p, kind, amount=1):
    """Apply one effect to player p. Unknown kinds raise, so typos surface in tests."""
    player = state.players[p]
    if amount <= 0:
        return
    cause = state.causes[-1] if state.causes else None
    source = (cause[1] if isinstance(cause, tuple) and len(cause) >= 2 and cause[0] == "card"
              else (cause[0] if isinstance(cause, tuple) and cause else "gain"))
    if collect_marine_item(state, p, {"source": str(source), "op": "gain", "kind": kind, "amount": amount, "cause": cause}):
        return
    if state.ledger is not None:
        state.ledger.append(("gain", p, kind, amount, state.causes[-1] if state.causes else None))
    if kind == "money":
        player.money += amount
        owner, bonus = state.turn.get("sponsors_income_bonus", (None, 0))
        if owner == p:
            del state.turn["sponsors_income_bonus"]
            player.money += bonus
    elif kind == "appeal":
        player.appeal += amount
    elif kind == "xtoken":
        player.xtokens = min(T.MAX_XTOKENS, player.xtokens + amount)
    elif kind == "conservation":
        _gain_conservation(state, p, amount)
    elif kind == "reputation":
        _gain_reputation(state, p, amount)
    elif kind == "worker":
        for _ in range(amount):
            if player.workers < T.MAX_WORKERS:
                player.workers += 1
                board = state.map_for(p)
                if "worker_slots" in board:
                    apply_map_rewards(state, p, board["worker_slots"].get(str(player.workers), ()))
                elif player.workers == T.MAX_WORKERS:
                    apply_map_rewards(state, p, board["last_worker"])
                if board.get("people"):
                    from . import marine
                    marine.lagoon_find_person(state, p)
    elif kind == "upgrade":
        for _ in range(amount):
            push(state, "upgrade", p)
    elif kind == "card":
        for _ in range(amount):
            push(state, "take_card", p)
    elif kind == "clever":
        if state.ruleset == "marine" and "action" in state.turn:
            from . import abilities_action
            for _ in range(amount):
                abilities_action.after_finishing(state, "clever", p)
        else:
            for _ in range(amount):
                push(state, "clever", p)
    elif kind == "enclosure":
        push(state, "free_build", p, kinds=[("enclosure", amount)])
    elif kind == "kiosk":  # map placement bonus: a free kiosk
        for _ in range(amount):
            push(state, "free_build", p, kinds=[("kiosk", 1)])
    elif kind == "special_enclosure":  # Map 5: a free reptile house or aviary, even with Build not upgraded
        push(state, "free_build", p, kinds=[("reptile_house", 5), ("aviary", 5)])
    elif kind == "multiplier":
        push(state, "place_multiplier", p)
    elif kind == "partner_zoo":
        push(state, "gain_partner_zoo", p)
    elif kind == "university":
        push(state, "gain_university", p)
    elif kind == "sponsor_for_money":
        push(state, "paid_sponsor", p)
    elif kind == "extra_shift":
        from . import marine
        marine.offer_return_worker(state, p)
    elif kind == "snap":
        for _ in range(amount):
            _mandatory_snap(state, p)
    elif kind == "extra_action":
        from . import engine
        engine.offer_extra_action(state, p, T.ACTIONS)
    elif kind == "pouch":
        from . import abilities
        abilities.ABILITIES["POUCH"](state, p, None, amount)
    else:
        raise ValueError(f"unknown effect {kind!r}")


def _gain_conservation(state, p, amount):
    player = state.players[p]
    old, player.conservation = player.conservation, player.conservation + amount
    new = player.conservation

    def crossed(space):
        return old < space <= new

    for space in (*T.CONSERVATION_TILE_SPACES, T.CONSERVATION_UPGRADE_OR_WORKER, T.CONSERVATION_FINAL_CARD_DISCARD):
        if crossed(space):
            note(state, p, "conservation_stop", space)
    if crossed(T.CONSERVATION_FINAL_CARD_DISCARD) and not state.final_card_discarded:
        push_final_card_discards(state)
    for space in reversed(T.CONSERVATION_TILE_SPACES):
        if crossed(space):
            push(state, "conservation_tile", p, space=space)
    if crossed(T.CONSERVATION_UPGRADE_OR_WORKER):
        push(state, "upgrade_or_worker", p)


def push_final_card_discards(state):
    state.final_card_discarded = True
    for q in reversed(range(state.n)):
        if len(state.players[q].final_cards) > 1:
            push(state, "discard_final", q)


def _gain_reputation(state, p, amount):
    player = state.players[p]
    if state.ruleset == "marine":
        for left in range(amount - 1, -1, -1):
            if player.reputation >= T.REPUTATION_CAP_WITHOUT_CARDS_II and not is_upgraded(state, p, "cards"):
                return
            if player.reputation >= T.REPUTATION_MAX:
                if state.bonus_tiles.get(15):
                    if left:
                        push(state, "continue_reputation", p, remaining=left)
                    push(state, "conservation_tile", p, space=15)
                else:
                    gain(state, p, "appeal", left + 1)
                return
            player.reputation += 1
            bonus = T.REPUTATION_BONUS.get(player.reputation)
            if not bonus:
                continue
            resume = push(state, "continue_reputation", p, remaining=left) if left else None
            under(state, ("track", "reputation", player.reputation), gain, state, p, bonus, 1)
            if resume is not None:
                if state.stack[-1] is not resume:
                    return
                pop(state, resume)
        return
    for _ in range(amount):
        if player.reputation >= T.REPUTATION_MAX:
            player.appeal += 1
            continue
        if player.reputation >= T.REPUTATION_CAP_WITHOUT_CARDS_II and "cards" not in player.upgraded:
            break
        player.reputation += 1
        bonus = T.REPUTATION_BONUS.get(player.reputation)
        if bonus:
            under(state, ("track", "reputation", player.reputation), gain, state, p, bonus, 1)


def _continue_reputation(state, frame):
    pop(state, frame)
    _gain_reputation(state, frame.player, frame.data["remaining"])


def take_map_token(state, p, index):
    """Remove a left-edge token (when supporting a project) and gain its bonus."""
    player = state.players[p]
    assert player.tokens[index]
    player.tokens[index] = False
    _map_token_effect(state, p, index)


def token_income(state, p):
    """Break income from activated repeating left-edge bonuses."""
    if "placement" in state.map_for(p):
        for on_map, (_, income) in reversed(list(zip(state.players[p].tokens, state.map_for(p)["tokens"]))):
            if not on_map:
                apply_map_rewards(state, p, income)
        return
    for index, (on_map, (_, repeats)) in enumerate(zip(state.players[p].tokens, state.map_for(p)["tokens"])):
        if repeats and not on_map:
            _map_token_effect(state, p, index)


def _map_token_effect(state, p, index):
    apply_map_rewards(state, p, state.map_for(p)["tokens"][index][0])


def _development_available(state, attribute, target, on_board, from_supply):
    remaining = 4 - sum(getattr(player, attribute).count(target) for player in state.players)
    return remaining > int(on_board) if from_supply else on_board and remaining > 0


def can_take_partner_zoo(state, p, continent, *, from_supply=False, upgraded=None):
    player = state.players[p]
    slot = len(player.partner_zoos)
    if state.ruleset == "marine":
        if upgraded is None:
            upgraded = is_upgraded(state, p, "association")
        return (continent in T.CONTINENTS and slot < (T.MAX_PARTNER_ZOOS if upgraded else 2)
                and (from_supply or continent not in player.partner_zoos)
                and _development_available(state, "partner_zoos", continent,
                                           continent in state.partner_zoos_available, from_supply))
    return (continent in state.partner_zoos_available and continent not in player.partner_zoos
            and slot < T.MAX_PARTNER_ZOOS and (slot < 2 or "association" in player.upgraded))


def take_partner_zoo(state, p, continent, *, from_supply=False):
    player = state.players[p]
    slot = len(player.partner_zoos)
    before = cards.icons(player)
    player.partner_zoos.append(continent)
    if not from_supply:
        state.partner_zoos_available.discard(continent)
    if state.ruleset == "marine":
        with collect_marine_effects(state, p):
            icons_played(state, p, {continent: 1}, before)
            development_rewards(state, p, "partner_zoo_slots", slot)
        return
    icons_played(state, p, {continent: 1}, before)
    development_rewards(state, p, "partner_zoo_slots", slot)


def _marine_dev_rewards(state, frame):
    pop(state, frame)
    development_rewards(state, frame.player, frame.data["kind"], frame.data["slot"])


def development_rewards(state, p, kind, index):
    board, player = state.map_for(p), state.players[p]
    program = list(board[kind][index])
    for reward in board.get("paired_development", ()):
        ordinal = reward["ordinal"]
        if (ordinal not in player.development_claims and len(player.partner_zoos) >= reward["requiredPartnerZoos"]
                and len(player.universities) >= reward["requiredUniversities"]):
            player.development_claims.add(ordinal)
            program.extend(reward["effects"])
    apply_map_rewards(state, p, program)


def can_take_university(state, p, university, *, from_supply=False):
    player = state.players[p]
    if university in T.ANIMAL_UNIVERSITIES:
        return (state.ruleset == "marine" and (from_supply or not state.animal_university_taken)
                and len(player.universities) < len(state.map_for(p)["university_slots"])
                and (from_supply or not any(u in T.ANIMAL_UNIVERSITIES for u in player.universities))
                and not any(university in other.universities for other in state.players))
    if state.ruleset == "marine":
        return (university in T.UNIVERSITIES and len(player.universities) < len(state.map_for(p)["university_slots"])
                and (from_supply or university not in player.universities)
                and _development_available(state, "universities", university,
                                           university in state.universities_available, from_supply))
    return (university in state.universities_available and university not in player.universities
            and len(player.universities) < len(state.map_for(p)["university_slots"]))


def university_options(state, p, *, from_supply=False):
    options = T.UNIVERSITIES + (T.ANIMAL_UNIVERSITIES if state.ruleset == "marine" else [])
    return [Option(("university", u), f"University: {u}") for u in options
            if can_take_university(state, p, u, from_supply=from_supply)]


def take_university(state, p, university, *, from_supply=False):
    player = state.players[p]
    slot = len(player.universities)
    before = cards.icons(player)
    player.universities.append(university)
    if university in T.ANIMAL_UNIVERSITIES:
        if not from_supply:
            state.animal_university_taken = True
        icon = university.split(":", 1)[1]
        if state.ruleset == "marine":
            with collect_marine_effects(state, p):
                icons_played(state, p, {"science": 1, icon: 1}, before)
                development_rewards(state, p, "university_slots", slot)
                collect_marine_item(state, p, {"source": university, "op": "university_search", "icon": icon})
            return
        push(state, "marine_university_search", p, icon=icon)
        push(state, "marine_university_slot", p, slot=slot)
        icons_played(state, p, {"science": 1, icon: 1}, before)
        return
    if not from_supply:
        state.universities_available.discard(university)
    science = {"science2": 2, "science_rep": 1}.get(university, 0)
    rep = {"hand": 1, "science_rep": 2}.get(university, 0)
    if state.ruleset == "marine":
        with collect_marine_effects(state, p):
            if science:
                icons_played(state, p, {"science": science}, before)
            development_rewards(state, p, "university_slots", slot)
            if rep:
                collect_marine_item(
                    state,
                    p,
                    {"source": university, "op": "gain", "kind": "reputation", "amount": rep, "cause": None},
                )
        return
    icons_played(state, p, {"science": science} if science else {}, before)
    board = state.map_for(p)
    program = list(board["university_slots"][slot])
    for reward in board.get("paired_development", ()):
        ordinal = reward["ordinal"]
        if (ordinal not in player.development_claims and len(player.partner_zoos) >= reward["requiredPartnerZoos"]
                and len(player.universities) >= reward["requiredUniversities"]):
            player.development_claims.add(ordinal)
            program.extend(reward["effects"])
    if rep and program:
        items = []
        for eff in program:
            if isinstance(eff, dict):
                op = eff["op"]
                if op in ("mask_next_action_strength", "unlock_map_ability") or (
                        "action" in state.turn and op in ("optional_move_action_card", "choose_unmarked_display_animal", "mark_display_animal")):
                    _execute_marine_map_reward(state, p, eff)
                else:
                    items.append({"source": "map", "op": "map_reward", "effect": eff})
            else:
                items.append({"source": "map", "op": "gain", "kind": eff[0], "amount": eff[1], "cause": None})
        items.append({"source": university, "op": "gain", "kind": "reputation", "amount": rep, "cause": None})
        queue_marine_effects(state, p, items, always_defer=False)
        return
    apply_map_rewards(state, p, program)
    gain(state, p, "reputation", rep)


# ---- buildings --------------------------------------------------------------

AFTER_BUILD_HOOKS = []  # fn(state, player_idx, building); may push choice frames


def place_building(state, p, kind, size, cells, name=None, *, bonus_repeats=1):
    """Put a building on the map (no payment) and resolve everything placement triggers."""
    player = state.players[p]
    before = cards.icons(player) if state.ruleset == "marine" and kind in ("small_aquarium", "large_aquarium") else None
    building, bonuses = player.zoo.place(kind, size, cells, name=name)
    for hook in reversed(AFTER_BUILD_HOOKS):
        if hook.__name__ == "_terrain_build_hook":
            continue
        hook(state, p, building)
    with collect_marine_effects(state, p):
        if before is not None:
            icons_played(state, p, {"water": 1}, before)
        for hook in reversed(AFTER_BUILD_HOOKS):
            if hook.__name__ == "_terrain_build_hook":
                hook(state, p, building)
        if kind == "pavilion":
            under(state, ("build", "pavilion"), gain, state, p, "appeal", 1)
            if state.ruleset == "marine" and "276" in player.zoo_cards:
                marker = ("276", p)
                paid = state.turn.setdefault("pavilion_x_paid", set())
                if marker not in paid:
                    paid.add(marker)
                    gain(state, p, "xtoken", 1)
        coverage_rewards(state, p, bonuses, bonus_repeats, added_cells=cells)
    return building


def coverage_rewards(state, p, bonuses, bonus_repeats=1, *, added_cells=(), physical_coverage=True):
    player = state.players[p]
    board = state.map_for(p)
    with collect_marine_effects(state, p):
        if board.get("regions"):
            for region in reversed(board["regions"]):
                if region["cells"].intersection(added_cells) and region["cells"] <= player.zoo.cell_owner.keys():
                    apply_map_rewards(state, p, region["immediateOnTransitionToComplete"])
        if not player.full_cover_scored and player.zoo.is_fully_covered():
            player.full_cover_scored = True
            if "full_coverage" in board:
                apply_map_rewards(state, p, board["full_coverage"])
            else:
                under(state, ("build", "cover"), gain, state, p, "appeal", T.FULL_COVER_APPEAL)
        if state.ruleset == "marine" and physical_coverage and added_cells:
            from . import map_rules
            if map_rules._family(state, 8, p):
                h_cells = map_rules.cells_of(state, "H", p)
                for c in sorted(added_cells):
                    if c in h_cells:
                        collect_marine_item(state, p, {"source": "hollywood_hills", "op": "reveal_sponsor"})
        if state.ruleset == "marine" and "280" in player.zoo_cards:
            return
        if "placement" in board and physical_coverage:
            from .sponsor_rules import queue_uncovered_bonus

            queue_uncovered_bonus(state, p, added_cells)
        for bonus in reversed(bonuses):
            if bonus:
                for _ in range(bonus_repeats):
                    program = board["placement"][bonus] if "placement" in board else T.PLACEMENT_BONUS[bonus]
                    under(state, ("placement", bonus), apply_map_rewards, state, p, program)


_CELLS_KEY_CACHE = {}


def cells_key(cells):
    if type(cells) is frozenset:
        key = _CELLS_KEY_CACHE.get(cells)
        if key is None:
            key = tuple(sorted(cells))
            _CELLS_KEY_CACHE[cells] = key
        return key
    return tuple(sorted(cells))


# ---- choice frames ----------------------------------------------------------

SKIP = Option(("skip",), "Skip")


def _upgrade_options(state, frame):
    player = state.players[frame.player]
    if len(player.upgraded) >= (5 if state.map_name_for(frame.player) == "plan11" else 4):
        return [SKIP]
    return [Option(("upgrade", a), f"Upgrade {a}") for a in T.ACTIONS if a not in player.upgraded] or [SKIP]


def _upgrade_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "upgrade":
        state.players[frame.player].upgraded.add(option.key[1])


def _upgrade_or_worker_options(state, frame):
    player = state.players[frame.player]
    options = _upgrade_options(state, frame)
    if player.workers < T.MAX_WORKERS:
        options = [o for o in options if o is not SKIP] + [Option(("worker",), "Hire an association worker")]
    return options


def _upgrade_or_worker_apply(state, frame, option):
    if option.key[0] == "worker":
        pop(state, frame)
        gain(state, frame.player, "worker", 1)
    else:
        _upgrade_apply(state, frame, option)


def _tile_options(state, frame):
    tiles = state.bonus_tiles.get(frame.data["space"], [])
    fallback = (Option(("appeal",), "Take 1 appeal") if frame.data["space"] == 15
                else Option(("money",), f"Take {T.CONSERVATION_TILE_MONEY} money"))
    return [fallback] + [
        Option(("tile", t), f"Take bonus tile {t}") for t in tiles]


def _tile_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "money":
        gain(state, frame.player, "money", T.CONSERVATION_TILE_MONEY)
    elif option.key[0] == "appeal":
        gain(state, frame.player, "appeal", 1)
    else:
        tile = option.key[1]
        state.bonus_tiles[frame.data["space"]].remove(tile)
        if state.ruleset == "marine":
            _apply_marine_track_tile(state, frame.player, tile)
        else:
            apply_effects(state, frame.player, T.BONUS_TILES[tile])


def _apply_marine_track_tile(state, p, tile):
    from . import abilities, marine

    player = state.players[p]
    player.claimed_track_tiles.add(tile)
    if tile in T.HELD_TRACK_TILES:
        return
    if tile == "snap_and_hand_limit_1":
        _mandatory_snap(state, p)
        return
    player.used_track_tiles.add(tile)
    if tile == "posturing_3":
        abilities.ABILITIES["POSTURING"](state, p, tile, 3)
    elif tile == "adaptation_3":
        marine.adapt(state, p, 3)
    elif tile == "cards3":
        for _ in range(3):
            push(state, "marine_take_in_range", p)
    else:
        apply_effects(state, p, T.BONUS_TILES[tile])


def _mandatory_snap(state, p):
    if any(card is not None for card in state.display):
        push(state, "ab_snap", p, left=1, can_replenish=False, replenish_between=False, mandatory=True)


register_auto("continue_reputation", _continue_reputation)


def _take_card_options(state, frame):
    options = [Option(("deck",), "Draw from the deck")] if state.deck or state.discard else []
    options += [Option(("display", i), f"Take folder {i + 1}") for i in cards_in_range(state, frame.player)]
    return options or [SKIP]


def _take_card_apply(state, frame, option):
    pop(state, frame)
    player = state.players[frame.player]
    if option.key[0] == "deck":
        to_hand(state, frame.player, draw_from_deck(state), False)  # face down from the deck
    elif option.key[0] == "display":
        to_hand(state, frame.player, take_from_display(state, option.key[1]), True)  # face-up display
        # Outside a turn (break income) the display is refilled straight away in base;
        # Marine refills after each player's break resolution finishes.
        if not state.turn and state.ruleset != "marine":
            refill_display(state)


def _clever_options(state, frame):
    slots = state.players[frame.player].slots
    return [Option(("clever", a), f"Move {a} to slot 1") for a in slots[1:]] + [SKIP]


def _clever_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "clever":
        move_action_to_front(state, frame.player, option.key[1])


def move_action_to_front(state, p, action):
    slots = state.players[p].slots
    slots.remove(action)
    slots.insert(0, action)


def free_build_options(state, p, kinds):
    player = state.players[p]
    options = []
    for kind, size in kinds:
        # Diversity Researcher (219) lets its owner build on water and rock.
        for c in player.zoo.legal_placements(kind, size, build2="build" in player.upgraded,
                                             any_terrain="219" in player.zoo_cards):
            options.append(Option(("place", kind, size, cells_key(c)), f"Build {kind} at {cells_key(c)}"))
    return options + [SKIP]


def _free_build_options(state, frame):
    return free_build_options(state, frame.player, frame.data["kinds"])


def _free_build_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "place":
        left = frame.data.get("left", 1)
        if left > 1:
            push(state, "free_build", frame.player, kinds=frame.data["kinds"], left=left - 1)
        _, kind, size, cells = option.key
        if state.ruleset == "marine":
            with collect_marine_effects(state, frame.player):
                place_building(state, frame.player, kind, size, frozenset(cells))
        else:
            place_building(state, frame.player, kind, size, frozenset(cells))


def _multiplier_options(state, frame):
    return [Option(("multiplier", a), f"Put the x2 token on {a}") for a in frame.data.get("actions", T.ACTIONS)]


def _multiplier_apply(state, frame, option):
    pop(state, frame)
    add_action_token(state, frame.player, option.key[1], "multiplier")


def _partner_zoo_options(state, frame):
    return [Option(("partner_zoo", c), f"Partner zoo: {c}") for c in T.CONTINENTS
            if can_take_partner_zoo(state, frame.player, c)] or [SKIP]


def _partner_zoo_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "partner_zoo":
        take_partner_zoo(state, frame.player, option.key[1])


def _university_options(state, frame):
    return university_options(state, frame.player) or [SKIP]


def _university_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "university":
        take_university(state, frame.player, option.key[1])


def _discard_final_options(state, frame):
    return [Option(("discard_final", c), f"Discard final scoring card {c}")
            for c in state.players[frame.player].final_cards]


def _discard_final_apply(state, frame, option):
    pop(state, frame)
    state.players[frame.player].final_cards.remove(option.key[1])
    state.final_deck.insert(0, option.key[1])


def _discard_hand_options(state, frame):
    return [Option(("discard", c), f"Discard {c}") for c in state.players[frame.player].hand]


def _discard_hand_apply(state, frame, option):
    """Discard cards until `count` have been discarded or the hand is down to `limit`."""
    player = state.players[frame.player]
    player.hand.remove(option.key[1])
    state.discard.append(option.key[1])
    data = frame.data
    data["count"] = data.get("count", 1) - 1
    limit = data.get("limit")
    if (limit is not None and len(player.hand) <= limit) or (limit is None and data["count"] <= 0) \
            or not player.hand:
        pop(state, frame)


register_choice("upgrade", _upgrade_options, _upgrade_apply)
register_choice("upgrade_or_worker", _upgrade_or_worker_options, _upgrade_or_worker_apply)
register_choice("conservation_tile", _tile_options, _tile_apply)
register_choice("take_card", _take_card_options, _take_card_apply)
register_choice("clever", _clever_options, _clever_apply)
register_choice("free_build", _free_build_options, _free_build_apply)
register_choice("place_multiplier", _multiplier_options, _multiplier_apply)
register_choice("gain_partner_zoo", _partner_zoo_options, _partner_zoo_apply)
register_choice("gain_university", _university_options, _university_apply)
register_auto("marine_dev_rewards", _marine_dev_rewards)
register_auto("marine_effect_item", _marine_effect_item_auto)
register_choice("discard_final", _discard_final_options, _discard_final_apply)
register_choice("discard_hand", _discard_hand_options, _discard_hand_apply)
