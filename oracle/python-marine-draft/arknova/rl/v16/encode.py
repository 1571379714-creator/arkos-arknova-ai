"""Turn a pending decision into arrays for a network: what the deciding player may see, and one
row per legal option. Two players only. Nothing hidden from the deciding player is read: not the
deck order, the other hand, or the other player's final scoring cards.

Version 3 (2026-10-17) adds to version 2:
- the board: per cell its terrain, Build II flag, placement bonus and special-site membership, and which
  map is played, so one network can play every map;
- the opponent's known hand cards (cards the deciding player saw enter it), a summary of the discard pile
  (card types and icons), and the opponent's last main action;
- per option, the slot of each of its cards in the card sets, so the network can use that card's
  representation in context (attention over the sets, in the model);
- optional one-step look-ahead per option (`observe(..., lookahead=True)`): the change in the deciding player's
  appeal, conservation, money, reputation, hand size, X-tokens and points, the opponent's points, and
  whether the decision stays with the same player, from applying the option to a copy of the state. The
  copy's deck is reshuffled first, so the look-ahead never reveals the deck order.
- privileged inputs for the value network only (`observe(..., privileged=True)`, zero otherwise): the
  opponent's whole hand and final scoring cards, the next deck cards in order, and a summary of the rest of
  the deck. The policy never reads them (the model enforces it, and a test checks it); the value network is
  used only in training, as the baseline of the advantages (asymmetric actor-critic: Pinto et al. 2017; the
  value also gets the normal observation, as Baisero & Amato 2022 require for an unbiased baseline).
Versions 1 and 2 are frozen in arknova/rl/v1 and arknova/rl/v2 for checkpoints trained with them.

Not encoded yet: which animal is housed in which enclosure.
"""
import copy
import random
import re

import numpy as np

from ... import cards, draft, effects as E, engine as G, maps as zoo_maps, state as S, tables as T
from ...hexmap import MAP0

# ---- vocabularies -------------------------------------------------------------------------

CARD_IDS = (
    sorted(cards.all_cards())
    + sorted(cards.marine_opening_cards().keys() - cards.all_cards().keys())
    + sorted(cards.promo_cards().keys() - cards.all_cards().keys() - cards.marine_opening_cards().keys())
)
CARD_INDEX = {c: i + 1 for i, c in enumerate(CARD_IDS)}  # 0 = no card
N_CARDS = len(CARD_IDS) + 1

ICONS = ["africa", "americas", "asia", "australia", "europe", "bear", "bird", "herbivore", "pet", "predator",
         "primate", "reptile", "rock", "science", "water", "sea_animal"]
CARD_TYPES = ["animal", "sponsor", "project", "endgame"]
BUILDING_KINDS = ["enclosure", "kiosk", "pavilion", "petting_zoo", "reptile_house", "aviary",
                  "small_aquarium", "large_aquarium"]  # then "other"
TOKEN_KINDS = ["venom", "constriction", "multiplier"]

# every word that appears in an option key (verbs and named arguments), plus the decision kinds
_OPTION_WORDS = """act africa americas animals asia association australia aviary boost break build card cards cards3
clever deck discard discard_display discard_final discard_hand display donate done enclosure enclosure3 engineer
europe hand keep kind kiosk large money money10 move multiplier no partner_zoo pavilion petting_zoo pick place play
play_display play_project play_project_display play_release play_release_display release repeat reptile_house
reputation reputation2 science2 science_rep sell skip small snap sponsor sponsors support take take_small tile token
tuck university upgrade worker xtoken xtoken3 yes""".split()
NONE, UNKNOWN = 0, 1
WORDS = (["<none>", "<unknown>"] + _OPTION_WORDS
         + sorted(k for k in S.CHOICES if k not in _OPTION_WORDS and k != "action_draft")
         + ["action_draft", "draft", "small_aquarium", "large_aquarium", "mark",
            "aquarium_play", "aquarium_play_display", "migrate_aquarium", "shark_attack",
            "x_for_money", "money_for_x", "snap_two", "pay", "copy", "glide", "adapt", "sawing",
            "return_worker", "search", "appeal", "animal", "sea_animal", "predator", "herbivore", "primate",
            "bird", "reptile", "science", "partner_zoo", "animals_ii", "reputation_3", "variant_waiver",
            "extra_payment", "reveal", "project", "cube", "reef", "build_extra", "hire_worker", "extra_workers",
            "determination", "take_card_instead", "sponsor_money_mode", "sponsor_play_mode", "sponsor_discount",
            "sponsor_discard_money", "sponsor_discard_coupon", "sponsor_discard_snap", "sponsor_discard_play",
            "x_for_reputation", "money_for_reputation", "dive", "discard_person", "expand_enclosure",
            "lift", "relocate_selected", "relocate_building", "cancel_relocation", "use_track_tile", "harbor",
            "store_card", "return_stored", "rescue", "claim_continent", "reputation_1", "money_4", "appeal_2",
            "clever_1", "free_kiosk_or_pavilion", "copy_uncovered_bonus"]
         + list(draft.VARIANTS) + list(T.MARINE_BONUS_TILES))
WORDS = list(dict.fromkeys(WORDS))
WORD_INDEX = {w: i for i, w in enumerate(WORDS)}
N_WORDS = len(WORDS)
ACT_WORD_ID = WORD_INDEX["act"]
XTOKEN_WORD_ID = WORD_INDEX["xtoken"]
ACTION_WORD_IDS = tuple(WORD_INDEX[a] for a in T.ACTIONS)

# verbs whose first number is a display folder: the card there is added to the option's cards
DISPLAY_VERBS = {"display", "snap", "play_display", "discard_display", "play_project_display", "sponsor_discard_snap",
                 "play_release_display", "take_small", "mark", "aquarium_play_display"}
DISPLAY_FRAMES = {"ab_snap"}  # here "take" also names a folder

CELLS = sorted(MAP0.cells)
CELL_INDEX = {c: i for i, c in enumerate(CELLS)}
N_CELLS = len(CELLS)
CELL_FEATURES = len(BUILDING_KINDS) + 3  # kinds, other, size, occupied

FRAME_NUMBERS = ["budget", "count", "discard", "draw", "drawn", "left", "limit", "played", "remaining", "strength",
                 "space", "snap_count", "cost", "terrain"]
FRAME_FLAGS = ["all_small", "donated", "engineer_used", "may_snap", "normal_done", "side2", "upgraded", "optional",
               "extra_done", "extra_used", "coupon", "mandatory", "free_people"]

# card sets in the observation: (name, padded length)
SETS = [("hand", 24), ("zoo", 48), ("other_zoo", 48), ("display", 6), ("projects", 12), ("final", 5),
        ("other_known_hand", 24), ("stored", 3), ("opponent2_zoo", 48), ("opponent2_known_hand", 24),
        ("opponent3_zoo", 48), ("opponent3_known_hand", 24)]
ZOO_SETS = ("zoo", "other_zoo", "opponent2_zoo", "opponent3_zoo")
KNOWN_HAND_SETS = ("other_known_hand", "opponent2_known_hand", "opponent3_known_hand")
MAX_SEATS = len(ZOO_SETS)
SET_SLICES, _at = {}, 0
for _name, _size in SETS:
    SET_SLICES[_name] = slice(_at, _at + _size)
    _at += _size
N_SET_SLOTS = _at

OPTION_ARGS, OPTION_CARDS, OPTION_NUMBERS = 2, 5, 15
SET_EXTRA = 4  # numbers per card in a set that depend on where it lies (see _set_extras)

VERSION = 16  # relative seat order in mixed-size observations

# the board: every map uses Map 0's 58 cells (checked in tests), so cell features line up across maps
MAP_NAMES = ["map0", *(f"plan{i}" for i in range(1, 9)), "plana", *(f"plan{i}a" for i in range(1, 9)),
             "plant1", *(f"plan{i}" for i in range(9, 15))]
MARINE_MAP_NAMES = MAP_NAMES
BOARD_BONUSES = ["card", "clever", "kiosk", "money10", "money2", "money5", "multiplier", "partner_zoo", "rep1",
                 "rep2", "sponsor_for_money", "university", "worker1", "xtoken", "mark", "scavenging",
                 "store", "extra_shift", "adapt", "appeal1", "shark", "wave", "rescue_digging"]
SPECIAL_SITES = ["H", "build2_with_money2", "commercial_harbor", "harbor_connecting_building_space", "hollywood_h",
                 "ice_cream_parlors", "institute_connecting_building_space", "kiosk_bonus", "observation_tower",
                 "outdoor_area", "park_restaurant", "partner_zoo_bonus", "prebuilt_enclosure_size3",
                 "prebuilt_kiosk", "research_institute", "restaurant_adjacent_spaces", "silver_lake",
                 "start_enclosure", "start_kiosk", "xtoken_at_bonus", "ai_markers",
                 "region_north", "region_east", "region_south", "region_west",
                 *(f"continent_{tag}" for tag in T.CONTINENTS)]
BOARD_FEATURES = 3 + len(BOARD_BONUSES) + len(SPECIAL_SITES)  # water, rock, Build II, bonus, special sites
LAST_ACTIONS = T.ACTIONS + ["xtoken"]
LOOKAHEAD_FEATURES = 9

# privileged (hidden) information, for the value network only
PRIV_SETS = [("other_hand", 24), ("other_final", 2), ("deck_next", 12)]
PRIV_SLICES, _p = {}, 0
for _name, _size in PRIV_SETS:
    PRIV_SLICES[_name] = slice(_p, _p + _size)
    _p += _size
N_PRIV_SLOTS = _p
PRIV_SCALARS = len(CARD_TYPES) + len(ICONS) + 1  # summary of the deck beyond the next cards, and its size

REQUIREMENTS = ["science", "Partner Zoo", "animalsII", "sponsorsII", "appeal", "reputation", "primate", "reptile",
                "bird", "predator", "herbivore", "bear", "africa", "americas", "asia", "australia", "europe",
                "sea_animal", "university", "reputation_3"]
ABILITIES = sorted({a["keyword"] for c in cards.all_cards().values() for a in c.get("abilities") or []}
                   | {a["type"].upper() for c in cards.marine_opening_cards().values()
                      for a in c.get("marine_abilities", ()) + c.get("reef_abilities", ())})
PROMO_EXTRA_ABILITIES = sorted(
    ({a["keyword"] for c in cards.promo_cards().values() for a in c.get("abilities") or []}
     | {a["type"].upper() for c in cards.promo_cards().values()
        for a in (*c.get("marine_abilities", ()), *c.get("reef_abilities", ()))})
    - set(ABILITIES)
)
TIMINGS = ["income", "immediate", "passive", "endgame"]
EFFECT_WORDS = ["Money", "ConservationPoint", "Appeal", "Reputation", "XToken", "Slot", "BuildActionCard",
                "AnimalActionCard"]
SPECIAL_ENCLOSURES = ["Reptile House", "Aviary", "Petting Zoo"]
PROJECT_CATEGORIES = ["base", "release", "breed", "normal"]
PROJECT_ICONS = sorted({c.get("icon") for c in cards.all_cards().values() if c["type"] == "project"} - {None})
BONUS_TILE_NAMES = [*T.BONUS_TILES, *T.MARINE_BONUS_TILES]


def card_features():
    """[N_CARDS, F] printed features of every card; row 0 (no card) is zero."""
    rows = []
    for card_id in CARD_IDS:
        c = cards.all_cards().get(card_id) or cards.marine_opening_cards().get(card_id) or cards.promo_cards()[card_id]
        row = [c["type"] == t for t in CARD_TYPES]
        for key, scale in (("cost", 30), ("size", 5), ("appeal", 10), ("conservation", 3), ("reputation", 3),
                           ("level", 8), ("min_reputation", 15), ("max_appeal", 50)):
            value = c.get(key)
            row.append(value / scale if isinstance(value, (int, float)) else 0)
        icons = cards.printed_icons(c)
        row += [icons.get(icon, 0) for icon in ICONS]
        enclosure = c.get("enclosure") or {}
        row += [(enclosure.get("rock") or 0) / 2, (enclosure.get("water") or 0) / 2]
        special = {e.get("type"): e.get("size", 0) for e in enclosure.get("special") or [] if isinstance(e, dict)}
        special.update({{"reptile_house": "Reptile House", "large_bird_aviary": "Aviary",
                         "petting_zoo": "Petting Zoo"}.get(e["type"], e["type"]): e["capacity"]
                        for e in c.get("accommodations", ())})
        row += [(special[k] + 1) / 5 if k in special else 0 for k in SPECIAL_ENCLOSURES]
        row += [(special["aquarium"] + 1) / 5 if "aquarium" in special else 0,
                bool(c.get("reef_dweller")), bool(c.get("wave")), enclosure.get("standard_size") is not None]
        requirement_names = {"animals_ii": "animalsII", "partner_zoo": "Partner Zoo"}
        requirements = [requirement_names.get(r, r) for r in (c.get("requirements") or ())]
        row += [requirements.count(r) / 2 for r in REQUIREMENTS]
        abilities = {a["keyword"]: a.get("value") for a in c.get("abilities") or []}
        abilities.update({a["type"].upper(): a.get("value")
                          for a in (*c.get("marine_abilities", ()), *c.get("reef_abilities", ()))})
        row += [(abilities[k] / 4 if isinstance(abilities[k], (int, float)) and abilities[k] else 1)
                if k in abilities else 0 for k in ABILITIES]
        effects = c.get("effects") or []
        row += [sum(e["timing"] == t for e in effects) for t in TIMINGS]
        words = [w for e in effects for w in re.findall(r"\{([A-Za-z]+)", e["text"])]
        row += [words.count(w) / 2 for w in EFFECT_WORDS]
        building = c.get("building") or {}
        row += [bool(building), (building.get("size") or 0) / 5, bool(c.get("human"))]
        row += [c.get("category") == k for k in PROJECT_CATEGORIES]
        row += [c.get("icon") == k for k in PROJECT_ICONS]
        slots = sorted(c.get("slots") or [], key=lambda slot: slot["position"])[:3]
        slots += [None] * (3 - len(slots))
        for slot in slots:
            row.append(((slot.get("required") or 0) / 5) if slot else 0)
            row.append(sum(r["amount"] for r in slot["rewards"]) / 5 if slot else 0)
        scoring = c.get("scoring") or []
        if isinstance(scoring, dict):
            scoring = [{"threshold": t["minimum"]} for t in scoring.get("thresholds", ())]
        row += [max((t.get("threshold") or 0 for t in scoring), default=0) / 10, len(scoring) / 4]
        row += [(abilities[k] / 4 if isinstance(abilities[k], (int, float)) and abilities[k] else 1)
                if k in abilities else 0 for k in PROMO_EXTRA_ABILITIES]
        rows.append(row)
    table = np.zeros((N_CARDS, len(rows[0])), dtype=np.float32)
    table[1:] = np.asarray(rows, dtype=np.float32)
    return table


_BOARDS = {}
_CARD_SUMMARY = None


def board(map_name, marine=False):
    """[N_CELLS, BOARD_FEATURES] fixed features of a map's cells (cached)."""
    key = (map_name, marine)
    if key not in _BOARDS:
        catalog_board = marine or map_name not in T.MAPS
        spec = zoo_maps.marine_boards()[map_name] if catalog_board else T.MAPS[map_name]
        mapdef = spec["layout"] if catalog_board else G.MAP_DEFS[map_name]
        out = np.zeros((N_CELLS, BOARD_FEATURES), dtype=np.float32)
        for cell, info in mapdef.cells.items():
            row = out[CELL_INDEX[cell]]
            row[0], row[1], row[2] = info.terrain == "water", info.terrain == "rock", info.build2_only
            if info.bonus in BOARD_BONUSES:
                row[3 + BOARD_BONUSES.index(info.bonus)] = 1
        sites = {**spec.get("special", {}),
                 **{f"region_{r['id']}": r["cells"] for r in spec.get("regions", ())},
                 **{f"continent_{tag}": cells for tag, cells in spec.get("continent_areas", {}).items()}}
        for name, site_cells in sites.items():
            if name in SPECIAL_SITES:
                for cell in site_cells:
                    if cell in CELL_INDEX:
                        out[CELL_INDEX[cell], 3 + len(BOARD_BONUSES) + SPECIAL_SITES.index(name)] = 1
        _BOARDS[key] = out
    return _BOARDS[key]


_BOARD_KEYS = tuple((m, False) for m in MAP_NAMES) + tuple((m, True) for m in MARINE_MAP_NAMES)
_BOARD_IDS = {key: i + 1 for i, key in enumerate(_BOARD_KEYS)}
_BOARD_TABLE = None


def board_id(map_name, marine=False):
    """Deterministic integer id for a static board layout across worker processes (0 = empty seat)."""
    return _BOARD_IDS[(map_name, bool(marine))]


def board_table():
    """Return cached [1 + N_BOARDS, N_CELLS, BOARD_FEATURES] lookup table (row 0 = empty seat)."""
    global _BOARD_TABLE
    if _BOARD_TABLE is None:
        rows = [np.zeros((N_CELLS, BOARD_FEATURES), dtype=np.float32)]
        rows.extend(board(m, marine) for m, marine in _BOARD_KEYS)
        _BOARD_TABLE = np.stack(rows, axis=0)
    return _BOARD_TABLE


def expand_maps(batch):
    """Reconstruct full float32 `maps` from compact IPC (`maps_dyn` uint8 + `maps_bid` int16) in-place."""
    if "maps_dyn" not in batch:
        return batch
    dyn = batch.pop("maps_dyn")
    bids = batch.pop("maps_bid")
    table = board_table()
    b = dyn.shape[0]
    batch["maps"] = np.concatenate(
        (dyn.astype(np.float32).reshape(b, -1), table[bids].reshape(b, -1)),
        axis=1,
    )
    return batch


def _card_summary():
    """[N_CARDS, types + icons] per card, for summing over piles like the discard pile."""
    global _CARD_SUMMARY
    if _CARD_SUMMARY is None:
        table = np.zeros((N_CARDS, len(CARD_TYPES) + len(ICONS)), dtype=np.float32)
        for card_id, i in CARD_INDEX.items():
            c = cards.all_cards().get(card_id) or cards.marine_opening_cards().get(card_id) or cards.promo_cards()[card_id]
            icons = cards.printed_icons(c)
            table[i] = [c["type"] == t for t in CARD_TYPES] + [icons.get(k, 0) for k in ICONS]
        _CARD_SUMMARY = table
    return _CARD_SUMMARY


def _clone(state):
    clone = getattr(S, "clone", None)
    return clone(state) if clone else copy.deepcopy(state)


_SHUFFLE = random.Random(0)


def _lookahead(state, options, on):
    """[n, LOOKAHEAD_FEATURES]: what applying each option changes, up to the next decision (zero when off).
    Costs one state copy and one engine step per option, several times the rest of the encoding."""
    out = np.zeros((len(options), LOOKAHEAD_FEATURES), dtype=np.float32)
    if not on:
        return out
    p = state.stack[-1].player

    def snapshot(st):
        me, other = st.players[p], st.players[1 - p]
        return np.array([me.appeal / 10, me.conservation / 3, me.money / 10, me.reputation / 3, len(me.hand) / 3,
                         me.xtokens / 2, me.victory_points / 10, other.victory_points / 10], dtype=np.float32)

    before = snapshot(state)
    for i, option in enumerate(options):
        clone = _clone(state)
        clone.log, clone.cached_options = None, None
        clone.rng = random.Random(_SHUFFLE.random())
        clone.rng.shuffle(clone.deck)  # the deciding player does not know the deck order
        try:
            G.step(clone, option)
        except Exception:  # noqa: BLE001  an engine error in a look-ahead leaves that row at zero
            continue
        out[i, :8] = snapshot(clone) - before
        out[i, 8] = (not clone.over) and clone.stack[-1].player == p
    return out


# ---- observation --------------------------------------------------------------------------

_BUILDING_KIND_INDEX = {k: i for i, k in enumerate(BUILDING_KINDS)}
_N_BUILDING_KINDS = len(BUILDING_KINDS)
_ALL_UNIS = T.UNIVERSITIES + T.ANIMAL_UNIVERSITIES
_MAP_ONEHOT = {m: [m == x for x in MARINE_MAP_NAMES] for m in MARINE_MAP_NAMES}
_MAP_ONEHOT_ZERO = [False] * len(MARINE_MAP_NAMES)
_LAST_ACT_ONEHOT = {a: [a == x for x in LAST_ACTIONS] for a in LAST_ACTIONS}
_LAST_ACT_ONEHOT_ZERO = [False] * len(LAST_ACTIONS)
_NO_DRAFT_ZEROS = [0] * (1 + MAX_SEATS + 3 * len(draft.VARIANTS))
_DECK_NEXT_LEN = PRIV_SLICES["deck_next"].stop - PRIV_SLICES["deck_next"].start
_DECK_POS_TABLE = [np.empty(0, dtype=np.float32)] + [
    (np.arange(k, dtype=np.float32) + 1.0) / k for k in range(1, _DECK_NEXT_LEN + 1)
]
_TANK_ALLOC_INDEX = {
    "small_aquarium": 0, "large_aquarium": 1, "tunnel": 2,
    "reptile_house": 3, "aviary": 4, "petting_zoo": 5,
}


def _player_features(player, out):
    out += [player.money / 50, player.appeal / 100, player.conservation / 40, player.reputation / 15,
            player.xtokens / 5, player.workers / 4, player.active_workers / 4, len(player.hand) / 10,
            player.projects_supported / 7, player.victory_points / 100]
    upgraded = player.upgraded
    has_slots = bool(player.slots)
    action_tokens = player.action_tokens
    for action in T.ACTIONS:
        tokens = action_tokens.get(action, ())
        out += [action in upgraded, player.action_power(action) / 5 if has_slots else 0]
        if tokens:
            out += [tokens.count(kind) for kind in TOKEN_KINDS]
        else:
            out += [0] * len(TOKEN_KINDS)
    pzoos = player.partner_zoos
    out += [c in pzoos for c in T.CONTINENTS]
    unis = player.universities
    out += [u in unis for u in _ALL_UNIS]
    out += player.tokens
    icons = cards.icons(player)
    icons_get = icons.get
    out += [icons_get(icon, 0) / 5 for icon in ICONS]
    kinds = [0] * (_N_BUILDING_KINDS + 1)
    empty = [0] * 5
    bidx = _BUILDING_KIND_INDEX.get
    sa_load = la_load = tn_load = 0
    for b in player.zoo.buildings:
        bk = b.kind
        kinds[bidx(bk, -1)] += 1
        if bk == "enclosure":
            if not b.occupied:
                empty[min(b.size, 5) - 1] += 1
        elif bk == "small_aquarium":
            sa_load = b.used
        elif bk == "large_aquarium":
            la_load = b.used
        elif bk == "tunnel":
            tn_load = b.used
    out += [k / 5 for k in kinds] + empty
    out += [sa_load / 2, la_load / 5, tn_load / 2]
    out.append(len(player.zoo.cell_owner) / N_CELLS)
    out += [player.has_track_tile(tile) for tile in T.HELD_TRACK_TILES]
    out.append(player.hand_limit / 6)
    out.append(len(player.stored_cards) / 3)
    claimed = player.claimed_continents
    out += [tag in claimed for tag in T.CONTINENTS]


def _map_features(zoo, out):
    """out: [N_CELLS, CELL_FEATURES] view to fill."""
    bidx = _BUILDING_KIND_INDEX.get
    cidx = CELL_INDEX
    fallback = _N_BUILDING_KINDS
    for b in zoo.buildings:
        kind = bidx(b.kind, fallback)
        sz = b.size
        occ = 1 if (b.occupied or b.used > 0) else 0
        for cell in b.cells:
            ci = cidx[cell]
            out[ci, kind] = 1
            out[ci, -2] = sz
            out[ci, -1] = occ


def _fill(sets, name, ids):
    span = SET_SLICES[name]
    cidx = CARD_INDEX
    limit = span.stop - span.start
    vals = [cidx[c] for c in ids if c is not None][:limit]
    if vals:
        sets[span.start:span.start + len(vals)] = vals


def _set_extras(state, me, opponents):
    """[N_SET_SLOTS, SET_EXTRA] numbers for each card that depend on the game, aligned with `sets`."""
    out = np.zeros((N_SET_SLOTS, SET_EXTRA), dtype=np.float32)
    at = SET_SLICES["hand"].start
    if not state.setup_only:
        is_marine = state.ruleset == "marine"
        anim_up = "animals" in me.upgraded
        money = me.money
        for card_id in me.hand[:SET_SLICES["hand"].stop - at]:
            c = cards.opening_card(state, card_id)
            if is_marine:
                meets = c["type"] == "animal" and not cards.marine_requirements(me, c, anim_up)
            else:
                meets = cards.unmet_requirements(me, card_id) == 0
            out[at, 0] = meets
            out[at, 1] = (c.get("cost") or 0) <= money
            at += 1
    for name, player in zip(ZOO_SETS, (me, *opponents)):
        at = SET_SLICES[name].start
        ctok = player.card_tokens
        rescued = player.rescued_animals
        for card_id in player.zoo_cards[:SET_SLICES[name].stop - at]:
            tokens = ctok.get(card_id, 0)
            out[at, 0] = (tokens if isinstance(tokens, int) else 1) / 5
            out[at, 1] = card_id in rescued
            at += 1
    at = SET_SLICES["display"].start
    reachable = T.reputation_folders(me.reputation)
    dmarks = state.display_marks
    me_idx = me.idx
    n_seats = state.n
    for folder, card_id in enumerate(state.display[:6]):
        if card_id is not None:
            owner = dmarks.get(card_id)
            out[at, 0] = (folder + 1) / 6
            out[at, 1] = folder < reachable
            out[at, 2] = owner == me_idx
            out[at, 3] = (me_idx - owner) % n_seats if owner is not None else 0
            at += 1
    at = SET_SLICES["projects"].start
    ptoks = state.project_tokens
    for card_id in (state.base_projects + state.projects)[:SET_SLICES["projects"].stop - at]:
        taken = ptoks.get(card_id)
        if taken:
            vals = taken.values()
            n_me = n_opp = n_blk = 0
            for t in vals:
                if t == me_idx:
                    n_me += 1
                elif t == "blocked":
                    n_blk += 1
                elif isinstance(t, int):
                    n_opp += 1
            out[at, 0] = n_me
            out[at, 1] = n_opp
            out[at, 2] = n_blk
            out[at, 3] = len(cards.opening_card(state, card_id).get("slots") or ()) - len(taken)
        else:
            out[at, 3] = len(cards.opening_card(state, card_id).get("slots") or ())
        at += 1
    return out


def _option_rows(state, frame, options):
    n = len(options)
    words = np.zeros((n, 1 + OPTION_ARGS), dtype=np.int16)
    card_ids = np.zeros((n, OPTION_CARDS), dtype=np.int16)
    numbers = np.zeros((n, OPTION_NUMBERS), dtype=np.float32)
    cells = np.zeros((n, N_CELLS), dtype=np.uint8)
    folders = frame.kind in DISPLAY_FRAMES
    for i, option in enumerate(options):
        key = option.key
        verb = key[0]
        if verb in ("play", "play_display", "aquarium_play", "aquarium_play_display"):
            numbers[i, -2] = "ignore_animal_requirements_3" in key[3:]
        if verb == "support":
            numbers[i, -1] = "base_project_requirement_icon_1" in key[4:]
        player = state.players[frame.player]
        allocations = ()
        source_enclosure = None
        if verb in ("aquarium_play", "aquarium_play_display", "migrate_aquarium"):
            allocations = (key[3], key[2]) if verb == "migrate_aquarium" else (key[2],)
            if verb == "migrate_aquarium" and len(key) > 4:
                source_enclosure = key[4]
            key = key[:2] + (key[3:] if verb != "migrate_aquarium" else ())
        elif verb in ("release", "play_release", "play_release_display") and len(key) > 5:
            source_enclosure, allocation = key[5]
            allocations = ((), allocation)
            key = key[:5]
        for j, allocation in enumerate(allocations):
            for building, amount in allocation:
                tank = player.zoo.buildings[building]
                column = 6 * j + ("small_aquarium", "large_aquarium", "tunnel", "reptile_house", "aviary",
                                  "petting_zoo").index(tank.kind)
                numbers[i, 1 + column] = (amount + 1) / 6
        if source_enclosure is not None:
            for cell in player.zoo.buildings[source_enclosure].cells:
                cells[i, CELL_INDEX[cell]] = 1
        words[i, 0] = WORD_INDEX.get(verb, UNKNOWN)
        n_args = n_cards = n_numbers = 0
        folder = verb in DISPLAY_VERBS or (folders and verb == "take")
        for offset, part in enumerate(key[1:], start=1):
            if isinstance(part, str):
                head, _, tail = part.partition(":")
                card_id = CARD_INDEX.get(tail if tail else head)
                if card_id and n_cards < OPTION_CARDS:
                    card_ids[i, n_cards] = card_id
                    n_cards += 1
                if (tail or not card_id) and n_args < OPTION_ARGS:
                    n_args += 1
                    words[i, n_args] = WORD_INDEX.get(head, UNKNOWN)
            elif isinstance(part, tuple):
                for cell in part:
                    cells[i, CELL_INDEX[cell]] = 1
            else:
                if verb == "target":
                    part = (frame.player - part) % state.n
                if offset == 2 and frame.kind == "act_animals" and verb in ("play", "play_display"):
                    for cell in player.zoo.buildings[part].cells:
                        cells[i, CELL_INDEX[cell]] = 1
                if folder or verb == "snap_two":
                    folder = False
                    shown = state.display[part] if part < len(state.display) else None
                    if shown is not None and n_cards < OPTION_CARDS:
                        card_ids[i, n_cards] = CARD_INDEX[shown]
                        n_cards += 1
                if n_numbers < OPTION_NUMBERS - 2:
                    numbers[i, n_numbers] = (part + 1) / 5
                    n_numbers += 1
    return words, card_ids, numbers, cells


def _known_hand(state, me, other):
    """Cards the deciding player saw enter the opponent's hand and has not seen anywhere public since. Read
    from public zones only, never from the opponent's actual hand, so nothing hidden leaks (a card that left
    the hand face down stays listed)."""
    pub = getattr(other, "public_hand", ())
    if not pub:
        return []
    seen = set(other.zoo_cards) | set(me.zoo_cards) | set(state.discard) | set(me.hand) | set(me.final_cards)
    seen |= {c for c in state.display if c is not None} | set(state.base_projects) | set(state.projects)
    return [c for c in pub if c not in seen]


def _privileged(state, me, other, on):
    """Hidden information for the value network: (card ids [N_PRIV_SLOTS], position of each deck card
    [N_PRIV_SLOTS, 1], deck summary [PRIV_SCALARS]). All zero when off."""
    ids = np.zeros(N_PRIV_SLOTS, dtype=np.int16)
    position = np.zeros((N_PRIV_SLOTS, 1), dtype=np.float32)
    summary = np.zeros(PRIV_SCALARS, dtype=np.float32)
    if not on:
        return ids, position, summary

    cget = CARD_INDEX.get

    def fill(name, cards_):
        span = PRIV_SLICES[name]
        limit = span.stop - span.start
        found = [idx for c in cards_ if (idx := cget(c)) is not None][:limit]
        if found:
            ids[span.start:span.start + len(found)] = found
        return span.start, len(found)

    fill("other_hand", other.hand)
    fill("other_final", other.final_cards)
    deck = state.deck
    dk_len = len(deck)
    upcoming_head = deck[-_DECK_NEXT_LEN:][::-1] if dk_len else ()
    start, n = fill("deck_next", upcoming_head)
    if n:
        position[start:start + n, 0] = _DECK_POS_TABLE[n]
    if dk_len > _DECK_NEXT_LEN:
        rest = [idx for c in deck[:-_DECK_NEXT_LEN] if (idx := cget(c)) is not None]
        if rest:
            summary[:-1] = _card_summary()[rest].sum(0) / 50
    summary[-1] = dk_len / 200
    return ids, position, summary


def observe(state, options=None, lookahead=False, privileged=False, compact_maps=False):
    """Arrays for the decision on top of the stack, from the deciding player's side."""
    if state.setup_only and (lookahead or privileged):
        raise ValueError("draft fixtures accept only the acting player's visible observation")
    frame = state.stack[-1]
    seats = tuple(state.players[(frame.player - offset) % state.n] for offset in range(state.n))
    me, *opponents = seats
    if state.n > 2 and (privileged or lookahead):
        raise ValueError("multiplayer observations use visible features only")
    if options is None:
        options = G.legal_options(state)

    scalars = []
    for player in seats:
        _player_features(player, scalars)
    scalars += [0] * (len(scalars) // state.n) * (MAX_SEATS - state.n)
    scalars += [n < state.n for n in range(MAX_SEATS)]
    scalars += [state.break_pos / T.BREAK_TRACK[state.n], state.donations / 5, len(state.deck) / 200,
                state.final_turns is not None,
                len(state.stack) / 4]
    scalars += [state.end_by == player.idx for player in seats] + [0] * (MAX_SEATS - state.n)
    scalars += [c in state.partner_zoos_available for c in T.CONTINENTS]
    scalars += [u in state.universities_available for u in T.UNIVERSITIES]
    scalars += [E.can_take_university(state, me.idx, u) for u in T.ANIMAL_UNIVERSITIES]
    for space in sorted(state.bonus_tiles)[:2]:
        scalars += [name in state.bonus_tiles[space] for name in BONUS_TILE_NAMES]
    scalars += [0] * len(BONUS_TILE_NAMES) * (2 - min(2, len(state.bonus_tiles)))
    scalars += [name in state.bonus_tiles.get(15, ()) for name in BONUS_TILE_NAMES]
    data = frame.data
    scalars += [(data.get(k) or 0) / 5 if isinstance(data.get(k), int) else 0 for k in FRAME_NUMBERS]
    scalars += [bool(data.get(k)) for k in FRAME_FLAGS]
    for player in seats:
        scalars += _MAP_ONEHOT.get(state.map_name_for(player.idx), _MAP_ONEHOT_ZERO)
    scalars += [0] * len(MARINE_MAP_NAMES) * (MAX_SEATS - state.n)
    for player in opponents:
        scalars += _LAST_ACT_ONEHOT.get(player.last_action, _LAST_ACT_ONEHOT_ZERO)
    scalars += [0] * len(LAST_ACTIONS) * (MAX_SEATS - state.n)
    cget = CARD_INDEX.get
    discard = [idx for c in state.discard if (idx := cget(c)) is not None]
    if discard:
        scalars += (_card_summary()[discard].sum(0) / 20).tolist()
    else:
        scalars += [0.0] * (PRIV_SCALARS - 1)
    scalars.append(len(discard) / 50)
    if state.action_draft is not None:
        private = draft.view(state, me.idx)
        scalars += [private["round"] / 3, *(private["submitted"][p.idx] for p in seats)]
        scalars += [0] * (MAX_SEATS - state.n)
        for key in ("packet", "kept", "required"):
            own = private[key] if key != "required" else (private[key],)
            scalars += [variant in own for variant in draft.VARIANTS]
    else:
        scalars += _NO_DRAFT_ZEROS
    for player in seats:
        scalars += [player.action_variants.get(action, 0) / 4 for action in T.ACTIONS]
    scalars += [0] * len(T.ACTIONS) * (MAX_SEATS - state.n)
    scalars += [state.ruleset == "marine", state.draft_enabled, state.peaceful, bool(state.turn_flags.get("discard_boost"))]
    scalars += [player.discard_boost_unlocked for player in seats] + [0] * (MAX_SEATS - state.n)

    sets = np.zeros(N_SET_SLOTS, dtype=np.int16)
    _fill(sets, "hand", me.hand)
    for name, player in zip(ZOO_SETS, seats):
        _fill(sets, name, player.zoo_cards)
    display_hidden = state.ruleset == "marine" and frame.kind in ("action_draft", "setup_keep")
    if not display_hidden:
        _fill(sets, "display", state.display)
    _fill(sets, "projects", state.base_projects + state.projects)
    _fill(sets, "final", me.final_cards)
    for name, opponent in zip(KNOWN_HAND_SETS, opponents):
        _fill(sets, name, _known_hand(state, me, opponent))
    _fill(sets, "stored", me.stored_cards)

    extras = _set_extras(state, me, opponents)
    if display_hidden:
        extras[SET_SLICES["display"]] = 0

    if compact_maps:
        maps_dyn = np.zeros((MAX_SEATS, N_CELLS, CELL_FEATURES), dtype=np.uint8)
        maps_bid = np.zeros((MAX_SEATS,), dtype=np.int16)
        marine_flag = state.ruleset == "marine"
        for row, player in enumerate(seats):
            _map_features(player.zoo, maps_dyn[row])
            maps_bid[row] = board_id(state.map_name_for(player.idx), marine_flag)
    else:
        maps = np.zeros((MAX_SEATS, N_CELLS, CELL_FEATURES), dtype=np.float32)
        layout = np.zeros((MAX_SEATS, N_CELLS, BOARD_FEATURES), dtype=np.float32)
        for row, player in enumerate(seats):
            _map_features(player.zoo, maps[row])
            layout[row] = board(state.map_name_for(player.idx), state.ruleset == "marine")
        maps = np.concatenate((maps.reshape(-1), layout.reshape(-1)))

    parent = state.stack[-2].kind if len(state.stack) > 1 else None
    words, card_ids, numbers, cells = _option_rows(state, frame, options)
    slot_of = np.zeros(N_CARDS, dtype=np.int16)  # card index -> 1 + its first slot in `sets` (0: not in a set)
    rev = np.flatnonzero(sets)[::-1]
    if rev.size:
        slot_of[sets[rev]] = rev + 1
    slot_of[0] = 0
    slots = slot_of[card_ids]
    obs = {
        "scalars": np.asarray(scalars, dtype=np.float32),
        "context": np.array([WORD_INDEX.get(frame.kind, UNKNOWN), WORD_INDEX.get(parent, NONE)], dtype=np.int16),
        "sets": sets,
        "set_extras": extras,
        "option_words": words, "option_cards": card_ids, "option_numbers": numbers, "option_cells": cells,
        "option_slots": slots, "option_effects": _lookahead(state, options, lookahead),
        **dict(zip(PRIV_KEYS, _privileged(state, me, opponents[0], privileged))),
    }
    if compact_maps:
        obs["maps_dyn"] = maps_dyn
        obs["maps_bid"] = maps_bid
    else:
        obs["maps"] = maps
    return obs


N_SCALARS = None  # set on first use by sizes()


def sizes():
    """Array widths a model needs."""
    global N_SCALARS
    if N_SCALARS is None:
        N_SCALARS = len(observe(G.new_game(2, seed=0))["scalars"])
    return {"scalars": N_SCALARS, "maps": MAX_SEATS * N_CELLS * (CELL_FEATURES + BOARD_FEATURES),
            "sets": N_SET_SLOTS, "cards": N_CARDS, "set_extra": SET_EXTRA, "words": N_WORDS, "cells": N_CELLS,
            "option_numbers": OPTION_NUMBERS, "option_effects": LOOKAHEAD_FEATURES, "set_kinds": len(SETS),
            "priv_sets": len(PRIV_SETS), "priv_scalars": PRIV_SCALARS}


PRIV_KEYS = ("priv_sets", "priv_positions", "priv_scalars")  # read by the value network only
STATE_KEYS = ("scalars", "context", "sets", "set_extras", "maps") + PRIV_KEYS
OPTION_KEYS = ("option_words", "option_cards", "option_numbers", "option_cells", "option_slots", "option_effects")


def collate(observations):
    """Stack observations; option rows are concatenated, with `counts` saying how many each has."""
    if "maps_dyn" in observations[0]:
        s_keys = tuple(k for k in STATE_KEYS if k != "maps") + ("maps_dyn", "maps_bid")
    else:
        s_keys = STATE_KEYS
    batch = {k: np.stack([o[k] for o in observations]) for k in s_keys}
    for k in OPTION_KEYS:
        batch[k] = np.concatenate([o[k] for o in observations])
    batch["counts"] = np.array([len(o["option_words"]) for o in observations], dtype=np.int32)
    return batch
