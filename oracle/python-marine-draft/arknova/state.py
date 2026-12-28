"""Game state and the pending-decision machinery shared by the UI, bots and the RL wrapper.

The state is plain data (safe to deepcopy for undo and search). Everything a player
can choose is expressed as a Frame on `state.stack`; the top frame's legal Options
are the only way to change the game. Frames are either *choices* (a player picks an
Option) or *auto* (the engine resolves them without input).
"""
import copy
import random
from dataclasses import dataclass, field

from . import tables as T
from .hexmap import Building, Zoo


class EngineError(Exception):
    pass


@dataclass
class Frame:
    kind: str
    player: int
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Option:
    key: tuple
    label: str = ""


@dataclass
class Player:
    idx: int
    zoo: Zoo
    slots: list  # action card names; slots[0] is slot 1
    appeal: int = 0
    money: int = T.START_MONEY
    conservation: int = 0
    reputation: int = 1
    xtokens: int = 0
    upgraded: set = field(default_factory=set)
    workers: int = 1  # hired association workers
    workers_out: dict = field(default_factory=dict)  # task -> workers placed since the last break
    partner_zoos: list = field(default_factory=list)
    universities: list = field(default_factory=list)
    support_history: list = field(default_factory=list)
    donations: int = 0
    tokens: list = field(default_factory=lambda: [True] * 7)  # True while still on the map's left edge
    hand: list = field(default_factory=list)
    public_hand: list = field(default_factory=list)  # hand cards the opponent saw enter it; may hold stale ids
    zoo_cards: list = field(default_factory=list)  # played animals and sponsors
    final_cards: list = field(default_factory=list)
    housing: dict = field(default_factory=dict)  # animal card id -> (building id, spaces used)
    aquarium_animals: set = field(default_factory=set)
    aquarium_built: bool = False
    action_tokens: dict = field(default_factory=dict)  # action -> ["venom" | "constriction" | "multiplier", ...]
    card_tokens: dict = field(default_factory=dict)  # sponsor card id -> player tokens left on it
    tucked: list = field(default_factory=list)  # cards placed under other cards (Pouch); out of play
    marine_pouches: dict = field(default_factory=dict)  # animal id -> face-down cards under it
    full_cover_scored: bool = False
    last_action: str | None = None  # action card (or "xtoken") used for the latest main action
    action_variants: dict = field(default_factory=dict)
    ruleset: str = "base"
    camouflages: list = field(default_factory=list)
    claimed_track_tiles: set = field(default_factory=set)
    used_track_tiles: set = field(default_factory=set)
    discard_boost_unlocked: bool = False
    development_claims: set = field(default_factory=set)
    stored_cards: list = field(default_factory=list)
    rescued_animals: set = field(default_factory=set)
    claimed_continents: set = field(default_factory=set)
    turns_taken: int = 0

    def has_track_tile(self, tile):
        return tile in self.claimed_track_tiles and tile not in self.used_track_tiles

    def strength(self, action):
        return self.slots.index(action) + 1

    def action_power(self, action):
        slot = self.slots.index(action)
        markers = self.zoo.mapdef.ai_markers
        if not markers:
            return slot + 1
        count = sum(cell in self.zoo.cell_owner for cell in markers)
        count += (len(self.universities) >= 2) + (self.workers >= 3)
        return ((1, 2, 3, 4, 5), (2, 2, 3, 4, 5), (3, 3, 3, 4, 5),
                (3, 3, 3, 5, 5), (3, 3, 3, 6, 6))[count][slot]

    @property
    def active_workers(self):
        return self.workers - sum(self.workers_out.values())

    @property
    def hand_limit(self):
        limit = T.HAND_LIMIT_UNIVERSITY if "hand" in self.universities else T.HAND_LIMIT
        return limit + ("snap_and_hand_limit_1" in self.claimed_track_tiles)

    @property
    def projects_supported(self):
        return len(self.support_history) if self.ruleset == "marine" else self.tokens.count(False)

    @property
    def victory_points(self):
        return T.victory_points(self.appeal, self.conservation)


@dataclass
class State:
    players: list
    rng: random.Random
    map_name: str = "map0"
    current: int = 0
    deck: list = field(default_factory=list)
    discard: list = field(default_factory=list)
    display: list = field(default_factory=list)  # index 0 is folder 1; None = taken this turn
    display_marks: dict = field(default_factory=dict)  # physical card id -> owning seat
    final_deck: list = field(default_factory=list)
    final_discard: list = field(default_factory=list)
    break_pos: int = 0
    break_by: int | None = None  # player who triggered the pending break
    base_projects: list = field(default_factory=list)
    base_project_deck: list = field(default_factory=list)  # unused base projects
    borrowed: tuple | None = None  # (action, upgraded, variant) while using another player's card
    projects: list = field(default_factory=list)  # above the board, index 0 is leftmost
    project_tokens: dict = field(default_factory=dict)  # card id -> {slot position: player idx or "blocked"}
    donations: int = 0
    donation_seats: list = field(default_factory=list)
    partner_zoos_available: set = field(default_factory=set)
    universities_available: set = field(default_factory=set)
    animal_university_taken: bool = False
    bonus_tiles: dict = field(default_factory=dict)  # conservation space -> [tile name]
    final_card_discarded: bool = False
    end_by: int | None = None
    final_turns: int | None = None
    over: bool = False
    scores: list | None = None
    ruleset: str = "base"
    action_draft: dict | None = None
    peaceful: bool = False
    draft_enabled: bool = False
    merge_effect_choices: bool = False
    promo_packs: tuple = ()
    seat_maps: tuple = ()
    setup_only: bool = False
    setup_complete: bool = False
    turn: dict = field(default_factory=dict)  # scratch for the turn in progress
    turn_flags: dict = field(default_factory=dict)  # once-per-turn markers (map rules); reset each turn
    stack: list = field(default_factory=list)
    log: list | None = field(default_factory=list)
    # Opt-in speed-up for callers that only change the state through engine.step: the options of
    # the pending decision are computed once instead of on every query.
    cache_options: bool = False
    cached_options: list | None = None
    _cached_legal: list | None = None
    # Opt-in record of what a real move gains and why (the board's activity feed). None while the AI
    # searches, so the hot paths only pay for one attribute test. Entries: ("gain", p, kind, amount,
    # cause) and ("note", p, what, detail, cause); causes nest in `causes`.
    ledger: list | None = None
    causes: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.players)

    @property
    def map(self):
        return self.map_for(0)

    def map_name_for(self, seat):
        return self.seat_maps[seat] if self.seat_maps else self.map_name

    def map_for(self, seat):
        name = self.map_name_for(seat)
        if self.ruleset == "marine" or name not in T.MAPS:
            return _get_marine_boards()[name]
        return T.MAPS[name]


_MARINE_BOARDS = None


def _get_marine_boards():
    global _MARINE_BOARDS
    if _MARINE_BOARDS is None:
        from .maps import marine_boards
        _MARINE_BOARDS = marine_boards()
    return _MARINE_BOARDS


CHOICES = {}  # kind -> (options(state, frame) -> [Option], apply(state, frame, option))
AUTOS = {}    # kind -> resolve(state, frame)
ACTIONS = {}  # action name -> (feasible(state, player_idx, strength) -> bool, start(state, player_idx, strength))


def register_choice(kind, options, apply):
    CHOICES[kind] = (options, apply)


def register_auto(kind, resolve):
    AUTOS[kind] = resolve


def register_action(name, feasible, start):
    ACTIONS[name] = (feasible, start)


def push(state, kind, player, /, **data):
    frame = Frame(kind, player, data)
    state.stack.append(frame)
    return frame


def pop(state, frame):
    for i in range(len(state.stack) - 1, -1, -1):
        if state.stack[i] is frame:
            del state.stack[i]
            return
    raise EngineError(f"frame {frame.kind} is not on the stack")


def note(state, p, what, detail=None):
    """Record an event for the activity feed (a break, a track stop reached)."""
    if state.ledger is not None:
        state.ledger.append(("note", p, what, detail, state.causes[-1] if state.causes else None))


def under(state, cause, fn, *args, **kwargs):
    """Call fn with `cause` as the reason for any gain it makes (while recording ledger or Marine effects)."""
    if state.ledger is None and getattr(state, "_marine_collector", None) is None:
        return fn(*args, **kwargs)
    state.causes.append(cause)
    try:
        return fn(*args, **kwargs)
    finally:
        state.causes.pop()


def log(state, message):
    if state.log is not None:
        state.log.append(message)


# ---- fast copy ---------------------------------------------------------------

_ATOMS = frozenset({int, str, float, bool, type(None), frozenset, bytes, Option})


def _copy_value(v):
    """Copy a nested value made of lists, dicts, sets, tuples and immutable atoms."""
    t = type(v)
    if t in _ATOMS:
        return v
    if t is list:
        return [x if type(x) in _ATOMS else _copy_value(x) for x in v]
    if t is dict:
        return {k: (x if type(x) in _ATOMS else _copy_value(x)) for k, x in v.items()}
    if t is tuple:
        return tuple([x if type(x) in _ATOMS else _copy_value(x) for x in v])
    if t is set:
        return set(v)  # members are hashable, so immutable
    if t is Frame:
        return Frame(v.kind, v.player, _copy_value(v.data))
    return copy.deepcopy(v)  # anything unexpected keeps deepcopy's behaviour


_FLAT_PLAYER_LISTS = frozenset({
    "slots", "partner_zoos", "universities", "support_history", "tokens",
    "hand", "public_hand", "zoo_cards", "final_cards", "tucked", "stored_cards",
})
_FLAT_PLAYER_SETS = frozenset({
    "upgraded", "aquarium_animals", "claimed_track_tiles", "used_track_tiles",
    "development_claims", "rescued_animals", "claimed_continents",
})
_FLAT_PLAYER_DICTS = frozenset({
    "workers_out", "housing", "card_tokens", "action_variants",
})
_FLAT_STATE_LISTS = frozenset({
    "deck", "discard", "display", "final_deck", "final_discard",
    "base_projects", "base_project_deck", "projects", "causes",
})
_FLAT_STATE_SETS = frozenset({"partner_zoos_available", "universities_available"})
_FLAT_STATE_DICTS = frozenset({"display_marks", "turn_flags"})


def _copy_zoo(zoo):
    new = Zoo.__new__(Zoo)
    new.__dict__.update(zoo.__dict__)  # mapdef, bitmasks, _placements & _adj_terrain caches shared (rebound on write)
    new.buildings = [Building(b.id, b.kind, b.size, b.cells, b.occupied, b.used, b.name, b.extra_size)
                     for b in zoo.buildings]
    new.cell_owner = dict(zoo.cell_owner)  # direct mutations (e.g. marine relocate) stay isolated
    return new


def _copy_player(p):
    new = Player.__new__(Player)
    d = new.__dict__
    atoms = _ATOMS
    for k, v in p.__dict__.items():
        if k == "zoo":
            d[k] = _copy_zoo(v)
        elif k == "_icons":
            d[k] = v  # immutable (tuple_key, read-only counts dict)
        elif k in _FLAT_PLAYER_LISTS or k in _FLAT_PLAYER_SETS or k in _FLAT_PLAYER_DICTS:
            d[k] = v.copy()
        else:
            d[k] = v if type(v) in atoms else _copy_value(v)
    return new


def clone(state, *, copy_rng=True):
    """Independent copy of a State, equivalent to copy.deepcopy but several times faster."""
    new = State.__new__(State)
    d = new.__dict__
    atoms = _ATOMS
    for k, v in state.__dict__.items():
        if k == "cached_options" or k == "_cached_legal":
            d[k] = None
        elif k == "players":
            d[k] = [_copy_player(p) for p in v]
        elif k == "rng":
            if copy_rng:
                rng = random.Random()
                rng.setstate(v.getstate())
                d[k] = rng
            else:
                d[k] = v
        elif k in _FLAT_STATE_LISTS or k in _FLAT_STATE_SETS or k in _FLAT_STATE_DICTS:
            d[k] = v.copy() if v is not None else None
        elif k == "_enc_deck_cache" or k == "_enc_disc_cache":
            d[k] = v  # immutable (tuple_key, cached_summary)
        else:
            d[k] = v if type(v) in atoms else _copy_value(v)
    return new
