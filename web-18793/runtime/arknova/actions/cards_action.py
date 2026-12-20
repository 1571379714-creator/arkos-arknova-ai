"""Cards action: advance the break 2, then draw (deck, or display in range on side II) or snap."""
from itertools import combinations

from .. import effects as E
from .. import tables as T
from ..state import Option, pop, push, register_action, register_choice


def _row(state, p, strength):
    upgraded = E.is_upgraded(state, p, "cards")
    return upgraded, T.CARDS_TABLE[upgraded][min(strength, 5) - 1]


def feasible(state, p, strength):
    return True


def start(state, p, strength):
    upgraded, (draw, discard, may_snap) = _row(state, p, strength)
    variant = E.action_variant(state, p, "cards")
    snap_count = 1
    if variant == 1:
        discard = 0
    elif variant == 3:
        may_snap = strength >= (2 if upgraded else 3)
        snap_count = 2 if upgraded and strength >= 5 else 1
    push(state, "act_cards", p, draw=draw, discard=discard, may_snap=may_snap, upgraded=upgraded,
         drawn=0, snap_count=snap_count, clever_cost=(0 if upgraded else 2) if variant == 4 else None)
    if variant == 2:
        push(state, "marine_digging", p, left=2 if upgraded else 1)
    E.advance_break(state, p, 2)


def _options(state, frame):
    d = frame.data
    options = []
    if state.deck or state.discard:
        options.append(Option(("deck",), "Draw from the deck"))
    if d["upgraded"]:
        options += [Option(("display", i), f"Take folder {i + 1}") for i in E.cards_in_range(state, frame.player)]
    if d["may_snap"] and d["drawn"] == 0:
        occupied = [i for i, c in enumerate(state.display) if c is not None]
        options += [Option(("snap", i), f"Snap folder {i + 1}") for i in occupied]
        if d.get("snap_count", 1) == 2:
            options += [Option(("snap_two", i, j), f"Snap folders {i + 1} and {j + 1}")
                        for i, j in combinations(occupied, 2)]
    return options or [E.SKIP]


def _finish(state, frame):
    pop(state, frame)
    cost = frame.data["clever_cost"]
    if cost is not None:
        state.turn["after"].append(("cards_variant_clever", frame.player, {"cost": cost}))


def _apply(state, frame, option):
    d = frame.data
    player = state.players[frame.player]
    kind = option.key[0]
    if kind in ("snap", "snap_two", "skip"):
        _finish(state, frame)
        for folder in option.key[1:]:
            E.to_hand(state, frame.player, E.take_from_display(state, folder), True)
        return
    if kind == "deck" and not d["upgraded"]:
        # Side I draws only from the deck, so there is nothing further to choose.
        for _ in range(d["draw"]):
            card_id = E.draw_from_deck(state)
            if card_id is not None:
                E.to_hand(state, frame.player, card_id, False)  # deck draw
        d["drawn"] = d["draw"]
    else:
        if kind == "deck":
            E.to_hand(state, frame.player, E.draw_from_deck(state), False)
        else:
            E.to_hand(state, frame.player, E.take_from_display(state, option.key[1]), True)  # display
        d["drawn"] += 1
    if d["drawn"] >= d["draw"]:
        _finish(state, frame)
        if d["discard"] and player.hand:
            push(state, "discard_hand", frame.player, count=d["discard"])


def _clever_options(state, frame):
    player = state.players[frame.player]
    cost = frame.data["cost"]
    if cost:
        return ([Option(("pay",), f"Pay {cost} for Clever")] if player.money >= cost else []) + [E.SKIP]
    options = [Option(("clever", action), f"Move {action} to slot 1") for action in player.slots]
    return options if frame.data.get("paid") else options + [E.SKIP]


def _clever_apply(state, frame, option):
    kind = option.key[0]
    if kind == "pay":
        state.players[frame.player].money -= frame.data["cost"]
        frame.data.update(cost=0, paid=True)
    else:
        pop(state, frame)
        if kind == "clever":
            E.move_action_to_front(state, frame.player, option.key[1])


register_action("cards", feasible, start)
register_choice("act_cards", _options, _apply)
register_choice("cards_variant_clever", _clever_options, _clever_apply)
