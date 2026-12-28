"""Sponsor card effects: passives (icon triggers, build hooks), immediate, income and endgame effects.

Cards are registered in the effects.py tables by card id. Cards whose rules change other
parts of the engine (action costs, projects, unique building placement, ...) live elsewhere.
Cards 205, 223, 255 and 256 only have printed points and icons and register nothing here.
"""
from . import abilities_basic as AB, cards, effects as E, mapinfo, tables as T
from .hexmap import neighbors
from .state import push, under

CATEGORY_CARD = {"231": "primate", "232": "reptile", "233": "bird", "234": "predator", "235": "herbivore"}
MONEY_ANY_ZOO = {"236": "primate", "237": "reptile", "238": "bird", "239": "predator", "240": "herbivore"}
APPEAL_OWN_ZOO = {"243": "herbivore", "244": "bird", "245": "water", "246": "rock", "247": "primate"}
INCOME_THRESHOLDS = [(5, 9), (3, 6), (1, 3)]  # (icons needed, money), best first
EXPLORER_ICONS = set(T.CONTINENTS) | set(T.ANIMAL_CATEGORIES)


def _icons(state, p):
    return cards.icons(state.players[p])


def _distinct(state, p, kinds):
    have = _icons(state, p)
    return sum(1 for k in kinds if have.get(k, 0) > 0)


def _others(state, p):
    return [q for q in range(state.n) if q != p]


def _give_others_money(state, p, conservation, amount=2):
    for q in _others(state, p):
        E.gain(state, q, "money", amount * conservation)


# ---- icon triggers: own zoo --------------------------------------------------

def _own_icon_gain(card_ids_to_icon, kind, amount):
    def make(icon):
        def trigger(state, owner, player, icons, new_icons):
            if player == owner:
                n = icons.get(icon, 0)
                if state.ruleset == "marine" and E.collecting_marine_effects(state, owner):
                    for _ in range(n):
                        E.gain(state, owner, kind, amount)
                else:
                    E.gain(state, owner, kind, amount * n)
        return trigger
    for card_id, icon in card_ids_to_icon.items():
        E.ICON_TRIGGERS[card_id] = make(icon)


_own_icon_gain({"202": "science"}, "reputation", 1)
_own_icon_gain({"204": "science"}, "conservation", 1)
_own_icon_gain(APPEAL_OWN_ZOO, "appeal", 2)
_own_icon_gain({"248": "primate"}, "xtoken", 1)


_FREE_BUILD_SPECS = {"210": ("kiosk", 1), "211": ("enclosure", 1), "213": ("pavilion", 1)}


def _run_free_build_trigger(state, p, card_id):
    kind, size = _FREE_BUILD_SPECS[card_id]
    zoo = state.players[p].zoo
    if zoo.legal_placements(kind, size, build2="build" in state.players[p].upgraded,
                            any_terrain="219" in state.players[p].zoo_cards):  # Diversity Researcher
        push(state, "free_build", p, kinds=[(kind, size)])


def _free_build_trigger(card_id, icon, kind, size):
    def trigger(state, owner, player, icons, new_icons):
        if player != owner:
            return
        for _ in range(icons.get(icon, 0)):
            if not E.collect_marine_item(state, owner, {"source": card_id, "op": "icon_trigger", "card": card_id}):
                _run_free_build_trigger(state, owner, card_id)
    E.ICON_TRIGGERS[card_id] = trigger


_free_build_trigger("210", "americas", "kiosk", 1)
_free_build_trigger("211", "europe", "enclosure", 1)
_free_build_trigger("213", "asia", "pavilion", 1)


@E.register(E.ICON_TRIGGERS, "212")
def expert_australia(state, owner, player, icons, new_icons):
    if player == owner:
        for _ in range(icons.get("australia", 0)):
            if not E.collect_marine_item(state, owner, {"source": "212", "op": "icon_trigger", "card": "212"}):
                if state.players[owner].hand:
                    push(state, "ab_pouch", owner, left=1)


@E.register(E.ICON_TRIGGERS, "214")
def expert_africa(state, owner, player, icons, new_icons):
    if player == owner:
        if state.ruleset == "marine" and "action" in state.turn:
            from . import abilities_action
            for _ in range(icons.get("africa", 0)):
                abilities_action.after_finishing(state, "clever", owner)
        else:
            for _ in range(icons.get("africa", 0)):
                if not E.collect_marine_item(state, owner, {"source": "214", "op": "clever"}):
                    push(state, "clever", owner)


@E.register(E.ICON_TRIGGERS, "249")
def barred_owl_hut(state, owner, player, icons, new_icons):
    """Perception 2 per bird icon: draw 2, keep 1."""
    if player == owner:
        for _ in range(icons.get("bird", 0)):
            if not E.collect_marine_item(state, owner, {"source": "249", "op": "icon_trigger", "card": "249"}):
                AB._offer_pick(state, owner, [E.draw_from_deck(state) for _ in range(2)], 1)


@E.register(E.ICON_TRIGGERS, "250")
def sea_turtle_tank(state, owner, player, icons, new_icons):
    """Sunbathing 2 per reptile icon."""
    if player == owner:
        for _ in range(icons.get("reptile", 0)):
            if not E.collect_marine_item(state, owner, {"source": "250", "op": "icon_trigger", "card": "250"}):
                if state.players[owner].hand:
                    push(state, "ab_sun", owner, left=2)


@E.register(E.ICON_TRIGGERS, "252")
def hyena_compound(state, owner, player, icons, new_icons):
    """Hunter X per predator icon, X = predator icons in the owner's zoo."""
    if player != owner:
        return
    for _ in range(icons.get("predator", 0)):
        if not E.collect_marine_item(state, owner, {"source": "252", "op": "icon_trigger", "card": "252"}):
            x = _icons(state, owner).get("predator", 0)
            AB.hunter(state, owner, "252", x)


def run_marine_icon_trigger(state, p, card_id):
    if card_id in _FREE_BUILD_SPECS:
        _run_free_build_trigger(state, p, card_id)
    elif card_id == "212":
        if state.players[p].hand:
            push(state, "ab_pouch", p, left=1)
    elif card_id == "249":
        AB._offer_pick(state, p, [E.draw_from_deck(state) for _ in range(2)], 1)
    elif card_id == "250":
        if state.players[p].hand:
            push(state, "ab_sun", p, left=2)
    elif card_id == "252":
        AB.hunter(state, p, "252", _icons(state, p).get("predator", 0))
    elif card_id == "262":
        E.gain(state, p, "appeal", 1)
        E.gain(state, p, "money", 2)
    elif card_id == "269":
        push(state, "marine_sponsor_expand", p)
    elif card_id == "270":
        push(state, "marine_sponsor_expedition", p)
    else:
        raise ValueError(f"unknown marine icon trigger {card_id!r}")


@E.register(E.ICON_TRIGGERS, "262")
def explorer(state, owner, player, icons, new_icons):
    if player == owner:
        n = sum(1 for i in new_icons if i in EXPLORER_ICONS)
        if state.ruleset == "marine" and E.collecting_marine_effects(state, owner):
            for _ in range(n):
                E.gain(state, owner, "appeal", 1)
                E.gain(state, owner, "money", 2)
        else:
            E.gain(state, owner, "appeal", n)
            E.gain(state, owner, "money", 2 * n)


# ---- icon triggers: any zoo (the owner gains) ----------------------------------

def _any_icon_gain(card_ids_to_icon, kind, amount):
    def make(icon):
        def trigger(state, owner, player, icons, new_icons):
            E.gain(state, owner, kind, amount * icons.get(icon, 0))
        return trigger
    for card_id, icon in card_ids_to_icon.items():
        E.ICON_TRIGGERS[card_id] = make(icon)


_any_icon_gain({"208": "science"}, "money", 2)
_any_icon_gain(MONEY_ANY_ZOO, "money", 3)
_any_icon_gain({"251": "bear"}, "appeal", 2)


# ---- immediate -----------------------------------------------------------------

@E.register(E.IMMEDIATE, "201", "254")
def take_card(state, p):
    E.gain(state, p, "card", 1)


@E.register(E.IMMEDIATE, "216")
def talented_communicator(state, p):
    E.gain(state, p, "worker", 1)


@E.register(E.IMMEDIATE, "207")
def basic_research(state, p):
    n = _distinct(state, p, T.CONTINENTS + T.ANIMAL_CATEGORIES) // 2
    _give_others_money(state, p, n)
    E.gain(state, p, "conservation", n)


@E.register(E.IMMEDIATE, "222")
def release_of_patents(state, p):
    n = min(3, _icons(state, p).get("science", 0))
    _give_others_money(state, p, n)
    E.gain(state, p, "conservation", n)


def _appeal_per_icon(card_ids_to_icon):
    def make(icon):
        return lambda state, p: E.gain(state, p, "appeal", _icons(state, p).get(icon, 0))
    for card_id, icon in card_ids_to_icon.items():
        E.IMMEDIATE[card_id] = make(icon)


_appeal_per_icon({"208": "science", "241": "water", **{c: i for c, i in CATEGORY_CARD.items()}})


def _is_active_terrain(zoo, cell, terrain, *, uncovered_only=False):
    if cell not in zoo.mapdef.cells or zoo.mapdef.cells[cell].terrain != terrain:
        return False
    if not uncovered_only or cell not in zoo.cell_owner:
        return True
    return terrain == "water" and zoo.buildings[zoo.cell_owner[cell]].kind == "tunnel"


def _terrain_counts(state, p, terrain):
    zoo = state.players[p].zoo
    if state.ruleset != "marine":
        return mapinfo.connected_terrain(zoo, terrain)
    cells = [c for c in mapinfo.terrain_cells(zoo, terrain)
             if _is_active_terrain(zoo, c, terrain, uncovered_only=True)]
    connected = sum(
        (c in zoo.cell_owner) or mapinfo.next_to_building(zoo, c)
        for c in cells
    )
    return connected, len(cells) - connected


@E.register(E.IMMEDIATE, "242")
def geologist_immediate(state, p):
    E.gain(state, p, "appeal", 3 * (_icons(state, p).get("rock", 0) // 2))


@E.register(E.IMMEDIATE, "258")
def native_seabirds_immediate(state, p):
    E.gain(state, p, "appeal", _terrain_counts(state, p, "water")[0])


@E.register(E.IMMEDIATE, "259")
def native_lizards_immediate(state, p):
    E.gain(state, p, "appeal", _terrain_counts(state, p, "rock")[0])


@E.register(E.IMMEDIATE, "260")
def native_farm_animals_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.connected_empty_border(state.players[p].zoo))


@E.register(E.IMMEDIATE, "264")
def new_world_monkeys_immediate(state, p):
    E.gain(state, p, "appeal", mapinfo.bonus_spaces(state.players[p].zoo)[0])


@E.register(E.IMMEDIATE, "262")
def explorer_immediate(state, p):
    E.gain(state, p, "money", 2 * _distinct(state, p, T.CONTINENTS + T.ANIMAL_CATEGORIES))


def _revised_immediate_gain(kind, value_fn):
    def immediate(state, p):
        E.gain(state, p, kind, value_fn(state, p))
    return immediate


def _register_both(primary, secondary, card_id, fn):
    primary[card_id] = fn
    secondary[card_id] = fn


def _small_animal_count(state, p):
    return sum(1 for c in state.players[p].zoo_cards if cards.is_small(c))


def _large_animal_count(state, p):
    return sum(1 for c in state.players[p].zoo_cards if cards.is_large(c))


_MARINE_UNIV_MONEY = {0: 0, 1: 2, 2: 5}
for _cid, _icon in (("210", "americas"), ("211", "europe"), ("212", "australia"), ("213", "asia"), ("214", "africa")):
    _register_both(E.IMMEDIATE, E.MARINE_IMMEDIATE, _cid, _revised_immediate_gain("appeal", lambda s, p, i=_icon: _icons(s, p).get(i, 0)))
for _cid, _kind, _fn in (
    ("203", "money", lambda s, p: _MARINE_UNIV_MONEY.get(len(s.players[p].universities), 10)),
    ("204", "money", lambda s, p: 2 * _icons(s, p).get("science", 0)),
    ("206", "appeal", lambda s, p: 2 * s.players[p].projects_supported),
    ("209", "xtoken", lambda s, p: 1),
    ("220", "money", lambda s, p: 3),
    ("224", "xtoken", lambda s, p: 1),
    ("228", "money", lambda s, p: 2 * _small_animal_count(s, p)),
    ("229", "appeal", _small_animal_count),
    ("230", "appeal", lambda s, p: 2 * _large_animal_count(s, p)),
):
    _register_both(E.IMMEDIATE, E.MARINE_IMMEDIATE, _cid, _revised_immediate_gain(_kind, _fn))

# #225 Quarantine Lab gains 1 X immediately in Marine/BGA print (marine_sponsors handles Marine port).
E.IMMEDIATE["225"] = _revised_immediate_gain("xtoken", lambda s, p: 1)


# #261 Guided School Tours now carries appeal=1, conservation=1 directly in cards.json / cards_base.json.


# ---- income ----------------------------------------------------------------------

@E.register(E.INCOME, "201")
def science_lab_income(state, p):
    E.gain(state, p, "card", 1)


@E.register(E.INCOME, "206")
def medical_breakthrough_income(state, p):
    E.gain(state, p, "conservation", 1)


@E.register(E.INCOME, "209")
def technology_institute_income(state, p):
    E.gain(state, p, "xtoken", 1)


@E.register(E.INCOME, "220")
def federal_grants_income(state, p):
    E.gain(state, p, "money", 3)


def _sponsorship_income(icon):
    def income(state, p):
        n = _icons(state, p).get(icon, 0)
        E.gain(state, p, "money", next((money for need, money in INCOME_THRESHOLDS if n >= need), 0))
    return income


for _card_id, _icon in CATEGORY_CARD.items():
    E.INCOME[_card_id] = _sponsorship_income(_icon)


@E.register(E.INCOME, "257")
def side_entrance_income(state, p):
    zoo = state.players[p].zoo
    entrance = next((b for b in zoo.buildings if b.name == "257"), None)
    if entrance is None:
        return
    n = sum(1 for b in zoo.adjacent_buildings(entrance) if not (b.kind == "enclosure" and not b.occupied))
    E.gain(state, p, "money", 2 * n)


# ---- build hooks ---------------------------------------------------------------------

def _covered_next_to(zoo, building, terrain, *, uncovered_only=False):
    return sum(1 for c in building.cells
               if any(_is_active_terrain(zoo, n, terrain, uncovered_only=uncovered_only)
                      for n in neighbors(c)))


def _terrain_build_hook(state, p, building):
    player = state.players[p]
    uncovered_only = state.ruleset == "marine"
    for card_id, terrain in (("241", "water"), ("242", "rock")):
        if card_id in player.zoo_cards:
            under(state, ("card", card_id), E.gain, state, p, "money", _covered_next_to(player.zoo, building, terrain, uncovered_only=uncovered_only))


if _terrain_build_hook not in E.AFTER_BUILD_HOOKS:
    E.AFTER_BUILD_HOOKS.append(_terrain_build_hook)


# ---- endgame ---------------------------------------------------------------------------

def _score_threshold(icon, steps):
    """steps: [(icons needed, conservation)] best first; the best one reached counts."""
    def endgame(state, p):
        n = _icons(state, p).get(icon, 0)
        E.score(state, p, "conservation", next((c for need, c in steps if n >= need), 0))
    return endgame


E.ENDGAME["201"] = _score_threshold("science", [(6, 2), (3, 1)])
E.ENDGAME["251"] = _score_threshold("bear", [(6, 2), (3, 1)])
for _card_id, _icon in APPEAL_OWN_ZOO.items():
    E.ENDGAME[_card_id] = _score_threshold(_icon, [(6, 1)])


@E.register(E.ENDGAME, "208", "261")
def five_categories(state, p):
    if _distinct(state, p, T.ANIMAL_CATEGORIES) >= 5:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "225", "226")
def five_continents(state, p):
    if _distinct(state, p, T.CONTINENTS) >= 5:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "241")
def hydrologist_endgame(state, p):
    if _terrain_counts(state, p, "water")[1] == 0:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "242")
def geologist_endgame(state, p):
    if _terrain_counts(state, p, "rock")[1] == 0:
        E.score(state, p, "conservation", 1)


@E.register(E.ENDGAME, "257")
def side_entrance_endgame(state, p):
    if state.players[p].zoo.is_fully_covered():
        E.score(state, p, "appeal", 5)


@E.register(E.ENDGAME, "258")
def native_seabirds_endgame(state, p):
    E.score(state, p, "conservation", _terrain_counts(state, p, "water")[1] // 2)


@E.register(E.ENDGAME, "259")
def native_lizards_endgame(state, p):
    E.score(state, p, "conservation", _terrain_counts(state, p, "rock")[1] // 2)


def _empty_components_conservation(zoo):
    unvisited = set(mapinfo.empty_spaces(zoo))
    total = 0
    while unvisited:
        queue = [unvisited.pop()]
        for cell in queue:
            for n in neighbors(cell):
                if n in unvisited:
                    unvisited.remove(n)
                    queue.append(n)
        total += len(queue) // 6
    return total


@E.register(E.ENDGAME, "260")
def native_farm_animals_endgame(state, p):
    zoo = state.players[p].zoo
    E.score(state, p, "conservation", _empty_components_conservation(zoo))


@E.register(E.ENDGAME, "264")
def new_world_monkeys_endgame(state, p):
    E.score(state, p, "conservation", mapinfo.bonus_spaces(state.players[p].zoo)[1] // 2)


def _revised_endgame_score(kind, value_fn):
    def endgame(state, p):
        amount = value_fn(state, p)
        if amount:
            E.score(state, p, kind, amount)
    return endgame


for _cid, _fn in (
    ("203", lambda s, p: int(len(s.players[p].universities) >= 3)),
    ("209", lambda s, p: int(len(s.players[p].universities) >= 3)),
    ("210", lambda s, p: int(sum(1 for b in s.players[p].zoo.buildings if b.kind == "kiosk") >= 5)),
    ("211", lambda s, p: int(sum(1 for b in s.players[p].zoo.buildings
                                 if b.kind == "enclosure" and b.capacity == 1 and b.occupied) >= 5)),
    ("216", lambda s, p: int(s.players[p].reputation >= 9)),
    ("220", lambda s, p: int(s.players[p].reputation >= 9)),
    ("221", lambda s, p: int(not mapinfo.empty_border_spaces(s.players[p].zoo))),
):
    _register_both(E.ENDGAME, E.MARINE_ENDGAME, _cid, _revised_endgame_score("conservation", _fn))

_register_both(E.ENDGAME, E.MARINE_ENDGAME, "214", _revised_endgame_score("appeal", lambda s, p: s.players[p].xtokens))
_register_both(E.ENDGAME, E.MARINE_ENDGAME, "217", _revised_endgame_score("appeal", lambda s, p: 5 if s.players[p].zoo.is_fully_covered() else 0))
_register_both(E.ENDGAME, E.MARINE_ENDGAME, "219", _revised_endgame_score(
    "appeal",
    lambda s, p: min(6, 2 * min(_icons(s, p).get("water", 0), _icons(s, p).get("rock", 0))),
))
