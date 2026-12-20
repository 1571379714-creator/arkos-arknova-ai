"""Physical action-card draft. The trainer receives only the acting seat's view."""
from itertools import combinations

from . import tables as T
from .state import EngineError, Option, pop, push

VARIANTS = tuple(f"{action}_{i}" for action in T.ACTIONS for i in range(1, 5))


def category(card_id):
    return card_id.split("_")[0]


def begin(state, fixture):
    if fixture is True:
        deck = list(VARIANTS)
        state.rng.shuffle(deck)
        packets = [deck[i:i+3] for i in range(0, state.n*3, 3)]
        pool = deck[state.n*3:]
    else:
        packets, pool = fixture
        packets, pool = [list(p) for p in packets], list(pool)
        if (len(packets) != state.n or any(len(p) != 3 for p in packets)
                or sorted(pool + sum(packets, [])) != sorted(VARIANTS)):
            raise EngineError("draft fixture must contain the complete physical action-card pool")
    state.action_draft = dict(round=1, packets=packets, pool=pool,
                              kept=[[] for _ in state.players],
                              required=[None] * state.n, final=[None] * state.n,
                              submitted=[False] * state.n)
    schedule(state)


def schedule(state):
    push(state, "draft_round", 0)
    for player in reversed(state.players):
        push(state, "action_draft", player.idx)


def view(state, player):
    d = state.action_draft
    return dict(round=d["round"], packet=list(d["packets"][player]),
                kept=list(d["kept"][player]), required=d["required"][player],
                submitted=list(d["submitted"]))


def options(state, frame):
    d = view(state, frame.player)
    if d["round"] < 3:
        choices = [(c,) for c in d["packet"]]
    else:
        choices = [(a, b) for a, b in combinations(d["kept"], 2)
                   if category(a) != category(b) and (d["required"] is None or d["required"] in (a, b))]
    return [Option(("draft",) + pair) for pair in choices]


def apply(state, frame, option):
    d, player = state.action_draft, frame.player
    pop(state, frame)
    if d["round"] < 3:
        card_id = option.key[1]
        d["packets"][player].remove(card_id)
        d["kept"][player].append(card_id)
    else:
        d["final"][player] = option.key[1:]
    d["submitted"][player] = True


def advance(state, frame):
    d = state.action_draft
    pop(state, frame)
    if d["round"] == 3:
        state.action_draft = None
        return d["final"]
    packets = d["packets"]
    d["packets"] = packets[-1:] + packets[:-1]
    d["round"] += 1
    d["submitted"] = [False] * state.n
    if d["round"] == 3:
        for seat, packet in enumerate(d["packets"]):
            kept = d["kept"][seat]
            kept.extend(packet)
            if len({category(c) for c in kept}) == 1:
                eligible = [c for c in d["pool"] if category(c) != category(kept[0])]
                card_id = state.rng.choice(eligible)
                d["pool"].remove(card_id)
                d["required"][seat] = card_id
                kept.append(card_id)
        d["packets"] = [[] for _ in state.players]
    schedule(state)
    return None
