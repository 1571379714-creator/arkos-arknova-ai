"""Card data access. Game state stores card ids only; card facts are looked up here."""
import json
from functools import lru_cache
from pathlib import Path

from .tables import CONTINENTS

DATA = Path(__file__).resolve().parent.parent / "data" / "cards.json"


@lru_cache(maxsize=None)
def all_cards():
    """Base-game cards by id."""
    cards = json.loads(DATA.read_text())["cards"]
    return {c["id"]: c for c in cards if c["base_game"]}


def card(card_id):
    return all_cards().get(card_id) or promo_cards()[card_id]


PROMO_PACKS = {"arcade": ("281",), "dice-tower-2024": ("282", "561")}


def parse_promo_packs(spec):
    """Parse promo pack specification ('none'/'' -> (), 'all' -> all PROMO_PACKS)."""
    if not spec:
        return ()
    if isinstance(spec, (list, tuple, set)):
        tokens = [str(x).strip() for x in spec if str(x).strip()]
    else:
        tokens = [t.strip() for t in str(spec).split(",") if t.strip()]
    if not tokens or tokens == ["none"]:
        return ()
    if "all" in tokens:
        return tuple(PROMO_PACKS.keys())
    unknown = set(tokens) - set(PROMO_PACKS)
    if unknown:
        raise ValueError(f"Unknown promo packs: {', '.join(sorted(unknown))}")
    return tuple(dict.fromkeys(tokens))


def parse_promo_packs(spec):
    """Parse promo pack specification ('none'/'' -> (), 'all' -> all PROMO_PACKS)."""
    if not spec:
        return ()
    if isinstance(spec, (list, tuple, set)):
        tokens = [str(x).strip() for x in spec if str(x).strip()]
    else:
        tokens = [t.strip() for t in str(spec).split(",") if t.strip()]
    if not tokens or tokens == ["none"]:
        return ()
    if "all" in tokens:
        return tuple(PROMO_PACKS.keys())
    unknown = set(tokens) - set(PROMO_PACKS)
    if unknown:
        raise ValueError(f"Unknown promo packs: {', '.join(sorted(unknown))}")
    return tuple(dict.fromkeys(tokens))


@lru_cache(maxsize=1)
def promo_cards():
    """Arcade and Dice Tower 2024 facts, shared by both rule sets."""
    sponsors = {c["id"]: c for c in json.loads(DATA.read_text(encoding="utf-8"))["cards"]
                if c["id"] in ("281", "282")}
    arcade = sponsors["281"]
    arcade["building"] = dict(size=1, shape=((0, 0),), rock=0, water=0, min_border=0,
                              needs_adjacency=True)
    arcade["marine_building"] = dict(size=1, cells=((0, 0),))
    for sponsor in sponsors.values():
        sponsor["sponsor_requirements"] = ()
    abilities = (("PETTING_ZOO_ANIMAL", None), ("WATER_AFFINITY", 2))
    return {**sponsors, "561": dict(
        id="561", type="animal", name="Capybara", size=1, cost=7, appeal=0, conservation=0,
        reputation=0, wave=False, reef_dweller=False, tags=["pet"], requirements=[], continents=[],
        enclosure=dict(rock=0, water=0), accommodations=[dict(type="petting_zoo", capacity=1)],
        abilities=[dict(keyword=k, value=v) for k, v in abilities],
        marine_abilities=[dict(type=k.lower(), value=v) for k, v in abilities],
    )}


@lru_cache(maxsize=1)
def marine_opening_cards():
    """Frozen Go card facts for the Marine Worlds ruleset."""
    return json.loads(DATA.with_name("marine-opening.json").read_text(encoding="utf-8"))["cards"]


@lru_cache(maxsize=1)
def peaceful_alternatives():
    return json.loads(DATA.with_name("peaceful-alternatives.json").read_text(encoding="utf-8"))["rulesets"]


def normal_abilities(state, card_id):
    """Return normal abilities in a common form, replacing only the printed attack in peaceful mode."""
    facts = opening_card(state, card_id)
    if state.ruleset == "marine":
        abilities = facts.get("marine_abilities", ())
    else:
        abilities = [{"type": a["keyword"].lower(), "value": a.get("value")} for a in facts["abilities"]]
    if not state.peaceful:
        return abilities
    alternatives = peaceful_alternatives()[state.ruleset].get(card_id, ())
    return [next((replacement for normal, replacement in alternatives
                  if effect["type"] == normal["type"]
                  and (state.ruleset == "base" or effect.get("value") == normal.get("value"))), effect)
            for effect in abilities]


@lru_cache(maxsize=2)
def _legacy_pre_issue2_cards(ruleset):
    """Cached read-only pre-Issue-#2 overrides for cards 129/279/482.
    Only consulted when replaying historical saves that explicitly set `_legacy_pre_issue2=True`."""
    import copy as _copy
    src = marine_opening_cards() if ruleset == "marine" else all_cards()
    out = {}
    if "279" in src:
        c279 = _copy.deepcopy(src["279"])
        c279["wave"] = False
        out["279"] = c279
    if "482" in src:
        c482 = _copy.deepcopy(src["482"])
        if isinstance(c482.get("enclosure"), dict):
            c482["enclosure"]["water"] = 0
        out["482"] = c482
    if "129" in src:
        c129 = _copy.deepcopy(src["129"])
        slots = c129.get("slots")
        if isinstance(slots, list) and len(slots) > 1 and isinstance(slots[1], dict):
            slots[1]["required"] = 4
            if isinstance(slots[1].get("condition"), dict):
                slots[1]["condition"]["minimum"] = 4
        out["129"] = c129
    return out


def opening_card(state, card_id):
    if getattr(state, "_legacy_pre_issue2", False):
        ov = _legacy_pre_issue2_cards(state.ruleset).get(card_id)
        if ov is not None:
            return ov
    return (marine_opening_cards().get(card_id) or promo_cards()[card_id]
            if state.ruleset == "marine" else card(card_id))


def player_card(player, card_id):
    return opening_card(player, card_id)


def name(state, card_id):
    c = opening_card(state, card_id)
    return c.get("name") or all_cards().get(card_id, {}).get("name", card_id)


def ids_of(card_type, **where):
    return sorted(c["id"] for c in all_cards().values()
                  if c["type"] == card_type and all(c.get(k) == v for k, v in where.items()))


def zoo_deck_ids():
    """Animals, sponsors and non-base conservation projects: the zoo card deck."""
    return sorted(c["id"] for c in all_cards().values()
                  if c["type"] in ("animal", "sponsor")
                  or (c["type"] == "project" and c["category"] != "base"))


def icons_of(card_id):
    """Icons one card adds to a zoo: its tags plus its rock/water requirement icons."""
    return printed_icons(card(card_id))


def printed_icons(c):
    counts = {}
    for tag in c.get("tags", []):
        counts[tag] = counts.get(tag, 0) + 1
    enclosure = c.get("enclosure") or {}
    for terrain in ("rock", "water"):
        n = enclosure.get(terrain)
        if isinstance(n, int) and n and terrain not in c.get("tags", []):
            counts[terrain] = counts.get(terrain, 0) + n
    return counts


def is_small(card_id):
    c = all_cards().get(card_id) or marine_opening_cards().get(card_id) or promo_cards()[card_id]
    return c["type"] == "animal" and c["size"] <= 2


def is_large(card_id):
    c = all_cards().get(card_id) or marine_opening_cards().get(card_id) or promo_cards()[card_id]
    return c["type"] == "animal" and c["size"] >= 4


def icons_ro(player):
    """Read-only cached icon counts in a zoo (do not mutate the returned dict)."""
    ruleset = player.ruleset
    aquariums = player.zoo._aquariums if ruleset == "marine" else 0
    zc = player.zoo_cards
    pz = player.partner_zoos
    un = player.universities
    cached = getattr(player, "_icons", None)
    if (cached is not None
            and cached[3] == aquariums
            and cached[4] == ruleset
            and cached[0] == zc
            and cached[1] == pz
            and cached[2] == un):
        return cached[5]
    counts = {}

    def add(icon, n=1):
        counts[icon] = counts.get(icon, 0) + n

    for cid in zc:
        c = player_card(player, cid)
        for tag in c.get("tags", []):
            add(tag)
        enclosure = c.get("enclosure") or {}
        for terrain in ("rock", "water"):
            n = enclosure.get(terrain)
            if isinstance(n, int) and n and terrain not in c.get("tags", []):
                add(terrain, n)
    for continent in pz:
        add(continent)
    for university in un:
        add("science", {"science2": 2, "science_rep": 1}.get(university, int(university.startswith("animal:"))))
        if university.startswith("animal:"):
            add(university.split(":", 1)[1])
    if aquariums:
        add("water", aquariums)
    counts = {k: v for k, v in counts.items() if v}
    player._icons = (list(zc), list(pz), list(un), aquariums, ruleset, counts)
    return counts


def icons(player):
    """Icon counts in a zoo: card tags (incl. rock/water requirements), partner zoos, universities."""
    return dict(icons_ro(player))


def animal_continents(card_id):
    return [t for t in card(card_id).get("continents", []) if t in CONTINENTS]


def unmet_requirements(player, card_id):
    """Number of play conditions on the card's left side that the player does not meet."""
    c = card(card_id)
    reqs = c.get("requirements", ())
    if not reqs:
        return 0
    have = icons_ro(player)
    n_unis = len(player.universities)
    needs = {}
    for r in reqs:
        needs[r] = needs.get(r, 0) + 1
    unmet = 0
    for need, n in needs.items():
        if need in ("animalsII", "sponsorsII"):
            unmet += 0 if need[:-2] in player.upgraded else 1
        elif need == "Partner Zoo":
            continents = animal_continents(card_id)
            owned = [z for z in player.partner_zoos if z in continents] if continents else player.partner_zoos
            need_cnt = 1 if continents else n
            unmet += max(0, need_cnt - len(owned))
        elif need == "reputation":
            unmet += 0 if player.reputation >= c["min_reputation"] else 1
        elif need == "appeal":
            unmet += 0 if player.appeal <= c["max_appeal"] else 1
        elif need == "university":
            unmet += max(0, n - n_unis)
        else:
            unmet += max(0, n - have.get(need, 0))
    return unmet


def marine_requirements(player, card, upgraded):
    """Return one entry per missing requirement unit, using the action's locked face."""
    reqs = card["requirements"]
    if not reqs:
        return []
    have_ro = icons_ro(player)
    used = None
    missing = []
    n_unis = len(player.universities)
    for need in reqs:
        if need == "partner_zoo":
            met = any(tag in player.partner_zoos for tag in card["tags"])
        elif need == "animals_ii":
            met = upgraded
        elif need == "reputation_3":
            met = player.reputation >= 3
        else:
            base = n_unis if need == "university" else have_ro.get(need, 0)
            prev = 0 if used is None else used.get(need, 0)
            met = (base - prev) > 0
            if used is None:
                used = {need: 1}
            else:
                used[need] = prev + 1
        if not met:
            missing.append(need)
    return missing
