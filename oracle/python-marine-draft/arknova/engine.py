"""Game setup, the turn loop, breaks and final scoring.

Public API:
    state = new_game(n_players=2, seed=0)
    options = legal_options(state)      # for state.stack[-1].player
    step(state, option)                 # applies it and runs the engine to the next choice
    to_move(state)                      # index of the player who must choose
"""
import random
from itertools import combinations

from . import cards, draft, maps, marine, marine_scoring, marine_sponsors, promo, tables as T
from . import effects as E
from .hexmap import MAP0, Zoo
from .state import (ACTIONS, AUTOS, CHOICES, EngineError, Option, Player, State, clone, log, note, pop, push, under,
                    register_auto, register_choice)

MAP_DEFS = {"map0": MAP0}
maps.register(MAP_DEFS)  # maps 1-8 and A from data/maps (layouts, side panels, left-edge tokens)
SETUP_DRAW, SETUP_KEEP = 8, 4
EXTRA_OPTIONS = []  # fn(state, frame) -> [Option]: options added to whatever decision is pending (map rules)
EXTRA_APPLY = {}  # option key[0] -> fn(state, frame, option): handled by step; the decision stays pending


def new_game(n_players=2, seed=0, map_name="map0", *, draft_fixture=None, marine_preview=False,
             marine_draft=True, peaceful=False, seat_maps=None, merge_effect_choices=False, promo_packs=()):
    """Start a base game, a draft fixture, or Marine Worlds with standard or drafted actions."""
    use_marine = marine_preview or draft_fixture is not None
    use_draft = use_marine and marine_draft
    if not 1 <= n_players <= 4:
        raise EngineError("the engine accepts 1–4 seats")
    promo_packs = tuple(dict.fromkeys(promo_packs))
    if unknown_packs := set(promo_packs) - cards.PROMO_PACKS.keys():
        raise EngineError(f"unsupported promo packs: {', '.join(sorted(unknown_packs))}")
    if draft_fixture is not None and not marine_draft:
        raise EngineError("the draft fixture requires drafted action cards")
    chosen = (map_name,) * n_players if seat_maps is None else tuple(seat_maps)
    if len(chosen) != n_players:
        raise EngineError("exactly one map is required per seat")
    if use_marine and not 2 <= n_players <= 4:
        raise EngineError("Marine Worlds requires a ported map and 2–4 seats")
    catalog = maps.marine_boards()
    if unknown := set(chosen) - catalog.keys():
        raise EngineError(f"unsupported maps: {', '.join(sorted(unknown))}")
    rng = random.Random(seed)
    players = []
    for i, name in enumerate(chosen):
        others = [a for a in T.ACTIONS if a != "animals"]
        if not use_draft:
            rng.shuffle(others)
        if not use_marine and name in MAP_DEFS:
            zoo = Zoo(MAP_DEFS[name])
            for kind, size, cells in T.MAPS[name].get("prebuilt", []):
                zoo.place(kind, size, cells)
        else:
            board = catalog[name]
            zoo = Zoo(board["layout"], marine=True)
            for definition, cells in board["prebuilt"]:
                kind, size = E.map_building(definition)
                zoo.place(kind, size, map(tuple, cells))
        slots = [] if use_draft else ["animals"] + others
        players.append(Player(idx=i, zoo=zoo, slots=slots, appeal=i))
    state = State(players=players, rng=rng, map_name=chosen[0],
                  seat_maps=chosen if seat_maps is not None else (),
                  peaceful=peaceful or n_players == 1, draft_enabled=use_draft,
                  merge_effect_choices=merge_effect_choices, promo_packs=promo_packs)
    if use_marine:
        state.ruleset = "marine"
        state.setup_only = not marine_preview
        for player in players:
            player.ruleset = state.ruleset

    if use_marine:
        catalog = cards.marine_opening_cards()
        state.deck = sorted(c for c, d in catalog.items() if d["type"] in ("animal", "sponsor")
                            or (d["type"] == "project" and d["category"] != "base"))
        state.final_deck = sorted(c for c, d in catalog.items() if d["type"] == "endgame")
        base = sorted(c for c, d in catalog.items() if d.get("category") == "base")
    else:
        state.deck = cards.zoo_deck_ids()
        state.final_deck = cards.ids_of("endgame")
        base = cards.ids_of("project", category="base")
    state.deck.extend(sorted(card_id for pack in promo_packs for card_id in cards.PROMO_PACKS[pack]))
    rng.shuffle(state.deck)
    E.refill_display(state, opening=True)
    rng.shuffle(state.final_deck)
    rng.shuffle(base)
    state.base_projects = base[:T.BASE_PROJECTS[n_players]]
    state.base_project_deck = base[T.BASE_PROJECTS[n_players]:]
    state.project_tokens = {cid: {} for cid in state.base_projects}
    if n_players == 2:
        for position, cid in enumerate(state.base_projects, start=1):
            state.project_tokens[cid][position] = "blocked"
    state.partner_zoos_available = set(T.CONTINENTS)
    state.universities_available = set(T.UNIVERSITIES)
    tiles = sorted((*T.BONUS_TILES, *T.MARINE_BONUS_TILES) if use_marine else T.BONUS_TILES)
    rng.shuffle(tiles)
    state.bonus_tiles = {T.CONSERVATION_TILE_SPACES[0]: tiles[:2], T.CONSERVATION_TILE_SPACES[1]: tiles[2:4]}
    if use_marine:
        state.bonus_tiles[15] = tiles[4:5]

    if use_draft:
        draft.begin(state, True if draft_fixture is None else draft_fixture)
        return state
    _personal_setup(state)
    return state


def _personal_setup(state):
    push(state, "setup_complete" if state.setup_only else "turn", 0)
    deal_order = state.players if state.ruleset == "marine" else reversed(state.players)
    for player in deal_order:
        player.final_cards = [state.final_deck.pop() for _ in range(2)]
        player.hand = [state.deck.pop() for _ in range(SETUP_DRAW)]
        if state.map_for(player.idx).get("people"):
            marine.lagoon_find_person(state, player.idx)
    for player in reversed(state.players):
        push(state, "setup_keep", player.idx)


def to_move(state):
    if state.setup_complete:
        raise EngineError("draft fixture finished opening setup")
    return state.stack[-1].player


def legal_options(state, extras=True):
    """Options of the pending decision, plus (extras=True) the map-rule options from EXTRA_OPTIONS."""
    if state.over or state.setup_complete:
        return []
    probing = getattr(state, "_probing_venom", False)
    if state.cache_options and extras and not probing and state._cached_legal is not None:
        return state._cached_legal
    if state.cache_options and state.cached_options is not None:
        options = state.cached_options
    else:
        frame = state.stack[-1]
        options = CHOICES[frame.kind][0](state, frame)
    if extras and EXTRA_OPTIONS:
        added = [o for fn in EXTRA_OPTIONS for o in fn(state, state.stack[-1])]
        if added:
            options = list(options) + added
    if not probing:
        options = _filter_marine_venom(state, options)
        if state.cache_options and extras:
            state._cached_legal = options
    return options


def _venom_probe_clone(state, actor):
    """Copy state for the Venom lookahead gate with hidden zones scrubbed."""
    probe = clone(state)
    probe.cache_options = False
    probe.cached_options = None
    probe._cached_legal = None
    probe.log = None
    probe.ledger = None
    probe._probing_venom = True
    probe._probe_venom_unpaid = False
    probe.deck = ["401"] * len(state.deck)
    probe.final_deck = ["001"] * len(state.final_deck)
    for player in probe.players:
        if player.idx != actor:
            pub = set(player.public_hand)
            player.hand = [c if c in pub else "401" for c in player.hand]
            player.final_cards = ["001"] * len(player.final_cards)
    return probe


def _apply_chosen(state, frame, chosen):
    state.cached_options = None
    state._cached_legal = None
    if state.ledger is not None:
        state.causes.append(("move", frame.kind, chosen.label or str(chosen.key)))
    try:
        if chosen.key[0] in EXTRA_APPLY:
            EXTRA_APPLY[chosen.key[0]](state, frame, chosen)  # the decision stays pending
        else:
            CHOICES[frame.kind][1](state, frame, chosen)
        _settle(state)
    finally:
        if state.ledger is not None:
            state.causes.pop()


def _venom_branch_rank(o):
    k = o.key
    v = k[0]
    if v in ("done", "skip", "pass"):
        return 0
    if v == "build":
        if k[1] in ("kiosk", "pavilion"):
            return 1
        return 2 + (k[2] if len(k) > 2 and isinstance(k[2], int) else 3)
    return 10


def _venom_dedup_key(state, actor, opt):
    """Equivalence key for options with identical money effect under Marine Venom probing."""
    k = opt.key
    v = k[0]
    if v in ("build", "engineer", "place") and len(k) >= 4 and isinstance(k[3], tuple):
        cells = k[3]
        map_cells = state.players[actor].zoo.mapdef.cells
        bonuses = tuple(sorted(b for c in cells for b in (map_cells[c].bonus,) if b))
        terrain = 0 if v == "place" else sum(1 for c in cells if map_cells[c].terrain != "plain")
        return (v, k[1], k[2], terrain, bonuses)
    if v in ("discard", "discard_final", "discard_display"):
        return (v,)
    if v == "display" and state.stack and state.stack[-1].kind in ("act_cards", "take_card"):
        return ("display", bool(state.display_marks))
    if v == "take" and state.stack and state.stack[-1].kind == "ab_snap":
        return ("ab_snap_take",)
    return None


def _all_branches_venom_unpaid(st, actor, depth_left, budget):
    if getattr(st, "_probe_venom_unpaid", False):
        return True
    if st.over or not st.stack or st.stack[-1].player != actor or st.stack[-1].kind == "turn":
        return False
    if depth_left <= 0 or budget[0] <= 0:
        return False
    budget[0] -= 1
    st._probing_venom = True
    sub_opts = legal_options(st, extras=True)
    if not sub_opts:
        return False
    ordered_opts = sorted(sub_opts, key=_venom_branch_rank)
    seen_dedup = set()
    for sub_opt in ordered_opts:
        dk = _venom_dedup_key(st, actor, sub_opt)
        if dk is not None:
            if dk in seen_dedup:
                continue
            seen_dedup.add(dk)
        nxt = clone(st)
        nxt._probing_venom = True
        _apply_chosen(nxt, nxt.stack[-1], sub_opt)
        if not _all_branches_venom_unpaid(nxt, actor, depth_left - 1, budget):
            return False
    return True


def _venom_option_unsafe(base, opt, actor, at_root):
    sub = clone(base)
    sub._probing_venom = True
    _apply_chosen(sub, sub.stack[-1], opt)
    if getattr(sub, "_probe_venom_unpaid", False):
        return True
    if (not sub.over and sub.stack and sub.stack[-1].player == actor and sub.stack[-1].kind != "turn"
            and not sub.turn_flags.get("venom_removed_own")
            and (not at_root or (opt.key[0] == "act" and "venom" not in E.tokens_on(base, actor, opt.key[1])))):
        return _all_branches_venom_unpaid(sub, actor, 10, [64])
    return False


def _filter_marine_venom(state, options):
    if len(options) <= 1 or state.ruleset != "marine" or not state.stack:
        return options
    actor = state.current
    if state.stack[-1].player != actor or state.turn_flags.get("venom_removed_own"):
        return options
    if not E.has_venom(state, actor):
        return options
    if any(f.kind in ("break", "final_scoring", "setup_keep", "action_draft") for f in state.stack):
        return options
    at_root = state.stack[-1].kind == "turn"
    player = state.players[actor]
    can_pay = player.money >= E.VENOM_COST
    if not at_root:
        top_kind = state.stack[-1].kind
        simple_turn = (
            len(state.stack) == 2
            and state.stack[0].kind == "turn_end"
            and not state.turn.get("multiplier_left")
            and not state.turn.get("after")
        )
        # Zero-cost sub-decisions cannot drop money below VENOM_COST when the turn has no pending follow-ups.
        if simple_turn and can_pay and top_kind in ("free_build", "act_cards"):
            return options
        if simple_turn and top_kind == "act_build":
            # Max single building cost is 4*size (2 base + 2 terrain); if money >= 2 + 4*size, safe without cloning.
            base = None
            safe = []
            for opt in options:
                k = opt.key
                v = k[0]
                if v in ("done", "skip") and can_pay:
                    safe.append(opt)
                    continue
                if v in ("build", "engineer") and len(k) > 2 and isinstance(k[2], int) and player.money >= E.VENOM_COST + 4 * k[2]:
                    safe.append(opt)
                    continue
                if base is None:
                    base = _venom_probe_clone(state, actor)
                if not _venom_option_unsafe(base, opt, actor, False):
                    safe.append(opt)
            return safe if safe else options
        base = None
        sub_cache = {}
        safe = []
        for opt in options:
            dk = _venom_dedup_key(state, actor, opt)
            if dk is not None and dk in sub_cache:
                unsafe = sub_cache[dk]
            else:
                if base is None:
                    base = _venom_probe_clone(state, actor)
                unsafe = _venom_option_unsafe(base, opt, actor, False)
                if dk is not None:
                    sub_cache[dk] = unsafe
            if not unsafe:
                safe.append(opt)
        return safe if safe else options
    base = _venom_probe_clone(state, actor)
    deck_safe = len(state.deck) >= 8
    venom_actions = {a for a in player.slots if "venom" in E.tokens_on(state, actor, a)}
    mult_actions = {a for a in player.slots if "multiplier" in E.tokens_on(state, actor, a)}
    base_strength = {a: _card_strength(state, actor, a) for a in player.slots}
    root_cache = {}
    safe = []
    for opt in options:
        key = opt.key
        kind = key[0]
        if kind in ("act", "xtoken") and key[1] in venom_actions:
            safe.append(opt)
            continue
        if kind == "xtoken" and can_pay:
            safe.append(opt)
            continue
        ckey = None
        if kind == "act":
            act, x = key[1], key[2]
            if can_pay and act in ("cards", "sponsors") and act not in mult_actions:
                safe.append(opt)
                continue
            if act == "build" and act not in mult_actions and player.money >= E.VENOM_COST + 20:
                safe.append(opt)
                continue
            if deck_safe and len(key) == 4:
                card = key[3]
                if act == "cards" and act not in mult_actions:
                    ckey = ("cards", min(base_strength.get(act, 1) + x + 1, 5), True)
                elif act in ("build", "cards"):
                    ckey = (act, x, "any_discard")
                elif act == "sponsors" and cards.opening_card(state, card)["type"] != "sponsor":
                    ckey = (act, x, "non_sponsor")
                elif act == "animals" and cards.opening_card(state, card)["type"] != "animal":
                    ckey = (act, x, "non_animal")
                elif act == "association" and cards.opening_card(state, card)["type"] != "project":
                    ckey = (act, x, "non_project")
            elif deck_safe and len(key) == 3 and act == "cards" and act not in mult_actions:
                ckey = ("cards", min(base_strength.get(act, 1) + x, 5), False)
        if ckey is not None and ckey in root_cache:
            unsafe = root_cache[ckey]
        else:
            unsafe = _venom_option_unsafe(base, opt, actor, True)
            if ckey is not None:
                root_cache[ckey] = unsafe
        if not unsafe:
            safe.append(opt)
    return safe if safe else options


def step(state, option):
    """Apply an Option (or its key) for the top frame, then run until the next choice."""
    if state.setup_complete:
        raise EngineError("draft fixture finished opening setup")
    if state.over:
        raise EngineError("the game is over")
    frame = state.stack[-1]
    key = option.key if isinstance(option, Option) else tuple(option)
    chosen = next((o for o in legal_options(state) if o.key == key), None)
    if chosen is None:
        raise EngineError(f"illegal option {key} for {frame.kind}")
    if state.log is not None:
        log(state, f"P{frame.player} {frame.kind}: {chosen.label or chosen.key}")
    _apply_chosen(state, frame, chosen)
    return state


def step_trusted(state, chosen):
    """Fast path for callers (e.g. SelfPlayEnv) that already selected `chosen` from `legal_options(state)`."""
    if state.setup_complete:
        raise EngineError("draft fixture finished opening setup")
    if state.over:
        raise EngineError("the game is over")
    frame = state.stack[-1]
    if state.log is not None:
        log(state, f"P{frame.player} {frame.kind}: {chosen.label or chosen.key}")
    _apply_chosen(state, frame, chosen)
    return state


def _held_track_options(state, frame):
    if (state.ruleset != "marine" or frame.player != state.current
            or any(f.kind in ("break", "final_scoring", "setup_keep", "action_draft", "sponsor_building")
                   for f in state.stack)):
        return []
    player = state.players[frame.player]
    options = []
    if player.has_track_tile("sponsor"):
        options.append(Option(("use_track_tile", "sponsor"), "Use Marketing"))
    if player.has_track_tile("extra_shift_1"):
        options.append(Option(("use_track_tile", "extra_shift_1"), "Use Extra Shift"))
    return options


def _held_track_apply(state, frame, option):
    p, tile = frame.player, option.key[1]
    state.players[p].used_track_tiles.add(tile)
    if tile == "sponsor":
        push(state, "paid_sponsor", p)
    else:
        marine.offer_return_worker(state, p)


EXTRA_OPTIONS.append(_held_track_options)
EXTRA_APPLY["use_track_tile"] = _held_track_apply


def _settle(state):
    while not state.over and not state.setup_complete:
        if not state.stack:
            raise EngineError("empty stack while the game is running")
        frame = state.stack[-1]
        if frame.kind in AUTOS:
            AUTOS[frame.kind](state, frame)
        elif frame.kind in CHOICES:
            options = CHOICES[frame.kind][0](state, frame)
            if not options:
                raise EngineError(f"choice frame {frame.kind} has no options")
            state.cached_options = options if state.cache_options else None
            state._cached_legal = None
            return
        else:
            raise EngineError(f"no handler for frame {frame.kind}")


# ---- setup ------------------------------------------------------------------

def _setup_options(state, frame):
    hand = state.players[frame.player].hand
    return [Option(("keep",) + keep, "Keep " + ", ".join(keep))
            for keep in combinations(sorted(hand), len(hand) - (SETUP_DRAW - SETUP_KEEP))]


def _setup_apply(state, frame, option):
    pop(state, frame)
    player = state.players[frame.player]
    keep = list(option.key[1:])
    state.discard.extend(c for c in player.hand if c not in keep)
    player.hand = keep


def _finish_draft(state, frame):
    selections = draft.advance(state, frame)
    if selections is None:
        return
    for player, selected in zip(state.players, selections, strict=True):
        others = [a for a in T.ACTIONS if a != "animals"]
        state.rng.shuffle(others)
        player.slots = ["animals"] + others
        player.action_variants = {kind: int(variant) for kind, variant in
                                  (card_id.split("_") for card_id in selected)}
    _personal_setup(state)


def _finish_setup_fixture(state, frame):
    pop(state, frame)
    state.setup_complete = True


# ---- turn -------------------------------------------------------------------

def _card_strength(state, owner, action, actor=None):
    """Slot strength of an action card, lowered by a Constriction token on it."""
    penalty = E.CONSTRICTION_PENALTY if "constriction" in E.tokens_on(state, owner, action) else 0
    row = state.players[owner]
    if actor is not None and actor != owner and state.ruleset == "marine":
        own = state.players[actor]
        return own.action_power(own.slots[row.slots.index(action)]) - penalty
    return row.action_power(action) - penalty


def _action_strength_options(state, p, action, base):
    player = state.players[p]
    boosts = range(player.xtokens + 1)
    feasible = ACTIONS[action][0]
    can_discard = bool(
        player.discard_boost_unlocked
        and not state.turn_flags.get("discard_boost")
        and state.current == p
        and not any(frame.kind == "break" for frame in state.stack)
        and player.hand
    )
    max_s = base + player.xtokens + (1 if can_discard else 0)

    if action in ("cards", "sponsors"):
        options = [Option(("act", action, x), f"{action} at strength {base + x}" + (f" (+{x} X)" if x else ""))
                   for x in boosts if base + x >= 1]
        if not can_discard:
            return options
        for card in player.hand:
            cname = cards.name(state, card)
            for x in boosts:
                strength = base + x + 1
                if strength >= 1:
                    options.append(Option(("act", action, x, card),
                                          f"{action} at strength {strength} (discard {cname}, {x} X)"))
        return options

    if action == "build":
        ok_by_s = {}
        seen_true = False
        for s in range(max(1, base), max_s + 1):
            if seen_true:
                ok_by_s[s] = True
            else:
                v = bool(feasible(state, p, s))
                ok_by_s[s] = v
                if v:
                    seen_true = True
        options = [Option(("act", action, x), f"{action} at strength {base + x}" + (f" (+{x} X)" if x else ""))
                   for x in boosts if ok_by_s.get(base + x, False)]
        if not can_discard:
            return options
        for card in player.hand:
            cname = cards.name(state, card)
            for x in boosts:
                strength = base + x + 1
                if ok_by_s.get(strength, False):
                    options.append(Option(("act", action, x, card),
                                          f"{action} at strength {strength} (discard {cname}, {x} X)"))
        return options

    if action == "animals":
        from .actions import animals as _animals_act
        upgraded = E.is_upgraded(state, p, "animals")
        variant = E.action_variant(state, p, "animals") if state.ruleset == "marine" else 0
        waiver_thresh = (3 if upgraded else 5) if variant == 1 else None
        plan_cache = {}

        def _animals_plan(s):
            if s < 1 or _animals_act._count(state, p, s) <= 0:
                return "none", None
            wkey = (s >= waiver_thresh) if waiver_thresh is not None else False
            res = plan_cache.get(wkey)
            if res is None:
                res = plan_cache[wkey] = _animals_act.feasibility_plan(state, p, s)
            return res

        options = [Option(("act", action, x), f"{action} at strength {base + x}" + (f" (+{x} X)" if x else ""))
                   for x in boosts if _animals_plan(base + x)[0] != "none"]
        if not can_discard:
            return options
        for card in player.hand:
            cname = cards.name(state, card)
            for x in boosts:
                strength = base + x + 1
                mode, only = _animals_plan(strength)
                if mode == "always" or (mode == "except" and card != only):
                    options.append(Option(("act", action, x, card),
                                          f"{action} at strength {strength} (discard {cname}, {x} X)"))
        return options

    if action == "association":
        base_ok = {}
        seen_true = False
        for s in range(max(1, base), max_s + 1):
            if seen_true:
                base_ok[s] = True
            else:
                v = bool(feasible(state, p, s))
                base_ok[s] = v
                if v:
                    seen_true = True
        options = [Option(("act", action, x), f"{action} at strength {base + x}" + (f" (+{x} X)" if x else ""))
                   for x in boosts if base_ok.get(base + x, False)]
        if not can_discard or not seen_true:
            return options
        for index, card in enumerate(player.hand[:]):
            cname = cards.name(state, card)
            if cards.opening_card(state, card)["type"] != "project":
                for x in boosts:
                    strength = base + x + 1
                    if base_ok.get(strength, False):
                        options.append(Option(("act", action, x, card),
                                              f"{action} at strength {strength} (discard {cname}, {x} X)"))
                continue
            player.hand.pop(index)
            state.discard.append(card)
            try:
                card_true = False
                for x in boosts:
                    strength = base + x + 1
                    if not base_ok.get(strength, False):
                        continue
                    if card_true or feasible(state, p, strength):
                        card_true = True
                        options.append(Option(("act", action, x, card),
                                              f"{action} at strength {strength} (discard {cname}, {x} X)"))
            finally:
                state.discard.pop()
                player.hand.insert(index, card)
        return options

    options = [Option(("act", action, x), f"{action} at strength {base + x}" + (f" (+{x} X)" if x else ""))
               for x in boosts if base + x >= 1 and feasible(state, p, base + x)]
    if not can_discard:
        return options
    # The discarded card cannot also serve as the action's target or payment.
    for index, card in enumerate(player.hand[:]):
        player.hand.pop(index)
        state.discard.append(card)
        try:
            for x in boosts:
                strength = base + x + 1
                if strength >= 1 and feasible(state, p, strength):
                    options.append(Option(("act", action, x, card),
                                          f"{action} at strength {strength} (discard {cards.name(state, card)}, {x} X)"))
        finally:
            state.discard.pop()
            player.hand.insert(index, card)
    return options


def _pay_action_boost(state, p, key):
    player = state.players[p]
    player.xtokens -= key[2]
    if len(key) == 3:
        return key[2]
    player.hand.remove(key[3])
    state.discard.append(key[3])
    state.turn_flags["discard_boost"] = True
    return key[2] + 1


def _turn_options(state, frame, charge_venom=True):
    player = state.players[frame.player]
    poisoned = state.ruleset != "marine" and E.has_venom(state, frame.player)
    options = []
    for action in player.slots:
        # While holding Venom, using a card without a Venom token costs money.
        cost = E.VENOM_COST if poisoned and "venom" not in E.tokens_on(state, frame.player, action) else 0
        if charge_venom and player.money < cost:
            continue
        if action in ACTIONS:
            base = _card_strength(state, frame.player, action)
            paid = min(player.money, cost)
            player.money -= paid  # the action must still be possible once the Venom cost is paid
            try:
                options.extend(_action_strength_options(state, frame.player, action, base))
            finally:
                player.money += paid
        if player.xtokens < T.MAX_XTOKENS:
            options.append(Option(("xtoken", action), f"Take an X-token with {action}"))
    if not options and charge_venom:
        return _turn_options(state, frame, charge_venom=False)  # cannot pay: no player may be left stuck
    return options


def _use_card(state, owner, action, actor=None):
    """Strength of the card as used now; using it discards its Venom and Constriction tokens."""
    strength = _card_strength(state, owner, action, actor)
    had_venom = "venom" in E.tokens_on(state, owner, action)
    E.remove_action_token(state, owner, action, "venom")
    if had_venom and state.ruleset == "marine" and (actor is None or actor == owner) and owner == state.current:
        state.turn_flags["venom_removed_own"] = True
    E.remove_action_token(state, owner, action, "constriction")
    return strength


def _turn_apply(state, frame, option):
    pop(state, frame)
    p = frame.player
    player = state.players[p]
    action = option.key[1]
    player.last_action = "xtoken" if option.key[0] == "xtoken" else action
    if state.ruleset != "marine" and E.has_venom(state, p) and "venom" not in E.tokens_on(state, p, action):
        player.money -= min(player.money, E.VENOM_COST)
    mult_left = E.tokens_on(state, p, action).count("multiplier") if state.ruleset == "marine" else 0
    strength = _use_card(state, p, action)
    state.turn = {"action": action, "after": [], "xtoken": option.key[0] == "xtoken",
                  "base_strength": strength, "multiplier_left": mult_left}
    push(state, "turn_end", p, phase=0)
    if option.key[0] == "xtoken":
        E.gain(state, p, "xtoken", 1)
        return
    strength += _pay_action_boost(state, p, option.key)
    state.turn["strength"] = strength
    ACTIONS[action][1](state, p, strength)


def _repeat_options(state, frame):
    """Multiplier token: the action just executed may be executed a second time."""
    p = frame.player
    turn = state.turn
    if state.ruleset == "marine" and not turn["xtoken"]:
        return _action_strength_options(state, p, turn["action"], turn["base_strength"]) + [E.SKIP]
    if turn["xtoken"]:
        can = state.players[p].xtokens < T.MAX_XTOKENS
    else:
        can = ACTIONS[turn["action"]][0](state, p, turn["strength"])
    return ([Option(("repeat",), f"Use the x2 token: {turn['action']} again")] if can else []) + [E.SKIP]


def _repeat_apply(state, frame, option):
    pop(state, frame)
    if state.ruleset == "marine":
        if option.key[0] == "skip":
            state.turn["multiplier_left"] = 0
            return
        E.remove_action_token(state, frame.player, state.turn["action"], "multiplier")
        state.turn["multiplier_left"] -= 1
        if state.turn["xtoken"]:
            E.gain(state, frame.player, "xtoken", 1)
            return
        strength = state.turn["base_strength"] + _pay_action_boost(state, frame.player, option.key)
        state.turn["strength"] = strength
        state.turn.pop("pavilion_x_paid", None)
        ACTIONS[state.turn["action"]][1](state, frame.player, strength)
        return
    if option.key[0] != "repeat":
        return
    if state.turn["xtoken"]:
        E.gain(state, frame.player, "xtoken", 1)
    else:
        state.turn.pop("pavilion_x_paid", None)
        ACTIONS[state.turn["action"]][1](state, frame.player, state.turn["strength"])


def _turn_end(state, frame):
    p = frame.player
    player = state.players[p]
    if frame.data["phase"] == 0:
        action = state.turn["action"]
        if state.ruleset == "marine":
            if state.turn.get("multiplier_left", 0) > 0:
                push(state, "multiplier_repeat", p)
                return
        elif "multiplier" in E.tokens_on(state, p, action):
            E.remove_action_token(state, p, action, "multiplier")
            push(state, "multiplier_repeat", p)
            return
        frame.data["phase"] = 1
        player.slots.remove(state.turn["action"])
        player.slots.insert(0, state.turn["action"])
        for kind, who, data in reversed(state.turn["after"]):
            if kind == "marine_mark" and not marine.has_markable_display_animal(state):
                continue
            push(state, kind, who, **data)
        return
    if frame.data["phase"] == 1 and state.ruleset == "marine":
        frame.data["phase"] = 2
        from . import map_rules
        if map_rules.push_harbor_after_if_needed(state, p):
            return
    pop(state, frame)
    player.turns_taken = getattr(player, "turns_taken", 0) + 1
    if state.ruleset == "marine":
        player.camouflages.clear()
        if not state.turn_flags.get("venom_settled"):
            if E.has_venom(state, p) and not state.turn_flags.get("venom_removed_own"):
                if player.money < E.VENOM_COST:
                    state.turn_flags["venom_unpaid"] = True
                    if getattr(state, "_probing_venom", False):
                        state._probe_venom_unpaid = True
                player.money -= min(player.money, E.VENOM_COST)
            state.turn_flags["venom_settled"] = True
    E.refill_display(state)
    state.turn = {}
    _check_end(state, during_break=False)
    push(state, "next_turn", p)
    if state.break_by is not None:
        push(state, "break", state.break_by, phase=0)


# ---- extra actions (Action: X, Determination, Hypnosis) ---------------------------

def offer_extra_action(state, p, actions, owner=None, optional=True):
    """After the current action finishes, let player p take one more action with one of the
    given action cards. `owner` is the player whose cards are used (Hypnosis); default p."""
    state.turn["after"].append(("extra_action", p, {"actions": list(actions), "optional": optional,
                                                    "owner": p if owner is None else owner}))


def _extra_options(state, frame):
    p, owner = frame.player, frame.data["owner"]
    options = []
    for action in frame.data["actions"]:
        if action not in ACTIONS:
            continue
        base = _card_strength(state, owner, action, p)
        card_owner = state.players[owner]
        state.borrowed = (action, action in card_owner.upgraded,
                          card_owner.action_variants.get(action, 0)) if owner != p else None
        try:
            options.extend(_action_strength_options(state, p, action, base))
        finally:
            state.borrowed = None
        if (state.ruleset == "marine" or frame.data.get("borrowed_take_x")) and state.players[p].xtokens < T.MAX_XTOKENS:
            options.append(Option(("xtoken", action), f"Take an X-token with the borrowed {action}"))
    if frame.data["optional"] or not options:
        options.append(E.SKIP)
    return options


def _extra_apply(state, frame, option):
    pop(state, frame)
    if option.key[0] == "xtoken":
        p, owner = frame.player, frame.data["owner"]
        action = option.key[1]
        mult_left = E.tokens_on(state, p, action).count("multiplier") if state.ruleset == "marine" and owner == p else 0
        base_strength = _use_card(state, owner, action, p)
        if mult_left > 0:
            state.turn = {"action": action, "after": [], "xtoken": True, "outer": state.turn,
                          "base_strength": base_strength, "multiplier_left": mult_left}
            push(state, "extra_end", p, phase=0, owner=owner)
            E.gain(state, p, "xtoken", 1)
            return
        E.move_action_to_front(state, owner, action)
        E.gain(state, p, "xtoken", 1)
        return
    if option.key[0] != "act":
        return
    p, owner = frame.player, frame.data["owner"]
    action = option.key[1]
    state.players[p].last_action = action  # an extra action is a main action too
    if state.ruleset != "marine" and owner == p and E.has_venom(state, p) and "venom" not in E.tokens_on(state, p, action):
        state.players[p].money -= min(state.players[p].money, E.VENOM_COST)
    mult_left = E.tokens_on(state, p, action).count("multiplier") if state.ruleset == "marine" and owner == p else 0
    base_strength = _use_card(state, owner, action, p)
    strength = base_strength + _pay_action_boost(state, p, option.key)
    # The outer turn has already moved its card; this action gets its own scratch context.
    state.turn = {"action": action, "after": [], "xtoken": False, "strength": strength, "outer": state.turn,
                  "base_strength": base_strength, "multiplier_left": mult_left}
    if owner != p:
        card_owner = state.players[owner]
        state.borrowed = (action, action in card_owner.upgraded, card_owner.action_variants.get(action, 0))
    push(state, "extra_end", p, phase=0, owner=owner)
    ACTIONS[action][1](state, p, strength)


def _extra_end(state, frame):
    if frame.data["phase"] == 0:
        if state.ruleset == "marine" and frame.data["owner"] == frame.player and state.turn.get("multiplier_left", 0) > 0:
            push(state, "multiplier_repeat", frame.player)
            return
        frame.data["phase"] = 1
        slots = state.players[frame.data["owner"]].slots
        slots.remove(state.turn["action"])
        slots.insert(0, state.turn["action"])
        state.borrowed = None
        for kind, who, data in reversed(state.turn["after"]):
            if kind == "marine_mark" and not marine.has_markable_display_animal(state):
                continue
            push(state, kind, who, **data)
        return
    pop(state, frame)
    state.turn = state.turn["outer"]


def _check_end(state, during_break):
    if state.end_by is not None:
        return
    # At the end of a turn only that player's counters are checked; in a break, everyone's.
    candidates = state.players if during_break else [state.players[state.current]]
    triggered = [q.idx for q in candidates if q.victory_points >= 0]
    if triggered:
        state.end_by = triggered[0]
        state.final_turns = state.n if during_break else state.n - 1
        log(state, f"P{state.end_by} triggers the end of the game")


def _next_turn(state, frame):
    pop(state, frame)
    if state.final_turns is not None:
        if state.final_turns == 0:
            push(state, "final_scoring", state.current, phase=0)
            return
        state.final_turns -= 1
    state.current = (state.current + 1) % state.n
    state.turn_flags = {}
    for player in state.players:
        player.camouflages.clear()
    push(state, "turn", state.current)


# ---- break ------------------------------------------------------------------

def _break(state, frame):
    phase = frame.data["phase"]
    if phase == 0:
        note(state, frame.player, "break_begins")
        frame.data["phase"] = 1
        for player in reversed(state.players):
            if len(player.hand) > player.hand_limit:
                push(state, "discard_hand", player.idx, limit=player.hand_limit)
    elif phase == 1:
        frame.data["phase"] = 2
        for player in state.players:
            player.workers_out = {}
            player.action_tokens = {}
        state.partner_zoos_available = set(T.CONTINENTS)
        state.universities_available = set(T.UNIVERSITIES)
        if state.ruleset == "marine":
            state.turn_flags.clear()
            state.turn.pop("pavilion_x_paid", None)
        state.animal_university_taken = False
        for index in (0, 1):
            if state.display[index] is not None:
                E.discard_from_display(state, index)
        E.refill_display(state)
        note(state, frame.player, "break_reset")
        frame.data["order"] = [(frame.player + i) % state.n for i in range(state.n)]
    elif phase == 2:
        if state.ruleset == "marine":
            E.refill_display(state)
        if not frame.data["order"]:
            frame.data["phase"] = 3
            return
        p = frame.data["order"].pop(0)
        player = state.players[p]
        from . import map_rules
        if state.promo_packs and map_rules.push_arcade_break_order(state, p):
            return
        if map_rules.push_marine_break_order_if_needed(state, p):
            return
        income = T.appeal_income(player.appeal) + player.zoo.kiosk_income()
        under(state, ("income", "appeal"), E.gain, state, p, "money", income)
        log(state, f"P{p} income {income}")
        under(state, ("income", "token"), E.token_income, state, p)
        for card_id in reversed(player.zoo_cards):
            if state.ruleset == "marine" and card_id in marine_sponsors.PORT:
                marine_sponsors.income(state, p, card_id)
            elif card_id in E.INCOME:
                under(state, ("income", card_id), E.INCOME[card_id], state, p)
        for hook in E.BREAK_INCOME_HOOKS:
            under(state, ("income", "map"), hook, state, p)
    else:
        pop(state, frame)
        state.break_pos = 0
        state.break_by = None
        _check_end(state, during_break=True)


# ---- end of game ------------------------------------------------------------

def _final_scoring(state, frame):
    if frame.data["phase"] == 0:
        frame.data["phase"] = 1
        if not state.final_card_discarded:
            E.push_final_card_discards(state)
        return
    pop(state, frame)
    promo.score_endgame(state)
    if state.ruleset == "marine":
        totals = [sum(marine_scoring.final_conservation(state, p.idx, cid) for cid in p.final_cards)
                  for p in state.players]
        for p, value in enumerate(totals):
            E.score(state, p, "conservation", value)
    # End-game effects read only icons, buildings and reputation, which final scoring does not change.
    for p in range(state.n):
        player = state.players[p]
        for card_id in player.zoo_cards + (player.final_cards if state.ruleset == "base" else []):
            if state.ruleset == "marine" and card_id in marine_sponsors.PORT:
                marine_sponsors.endgame(state, p, card_id)
            elif state.ruleset == "marine" and card_id in E.MARINE_ENDGAME:
                E.MARINE_ENDGAME[card_id](state, p)
            elif card_id in E.ENDGAME:
                E.ENDGAME[card_id](state, p)
    if state.ruleset == "marine":
        appeal = [player.appeal for player in state.players]
        for p, player in enumerate(state.players):
            if "274" in player.zoo_cards:
                E.score(state, p, "appeal", 2 * sum(other > appeal[p] for other in appeal))
    state.scores = [player.victory_points for player in state.players]
    state.stack.clear()
    state.over = True


def winners(state):
    """Players with the highest score; ties broken by conservation projects supported."""
    best = max(zip(state.scores, (p.projects_supported for p in state.players)))
    return [p.idx for p in state.players if (state.scores[p.idx], p.projects_supported) == best]


register_choice("setup_keep", _setup_options, _setup_apply)
register_choice("action_draft", draft.options, draft.apply)
register_auto("draft_round", _finish_draft)
register_auto("setup_complete", _finish_setup_fixture)
register_choice("turn", _turn_options, _turn_apply)
register_choice("multiplier_repeat", _repeat_options, _repeat_apply)
register_choice("extra_action", _extra_options, _extra_apply)
register_auto("extra_end", _extra_end)
register_auto("turn_end", _turn_end)
register_auto("next_turn", _next_turn)
register_auto("break", _break)
register_auto("final_scoring", _final_scoring)
