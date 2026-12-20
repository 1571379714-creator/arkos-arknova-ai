"""Association action: reputation, partner zoos, universities, conservation projects and donations.

Side I performs one task. Side II performs several tasks of different types whose values sum
to at most the strength, then may donate once. The side is fixed when the action starts, so
an upgrade gained midway (a partner zoo or university bonus) does not change the action.

Release into the Wild projects: supporting a slot releases one animal from the zoo (icon of the
project, size within the slot's limits). Option keys carry the animal as a fifth element:
("release", project, position, token, animal), ("play_release", card, ...), ("play_release_display",
index, ...). A base project slot reached with a Breeding token carries "token:<card id>" there.
"""
from itertools import combinations

from .. import cards, effects as E, marine, marine_scoring
from .. import sponsor_rules as SR
from .. import tables as T
from . import animals
from ..state import Option, pop, push, register_action, register_auto, register_choice

SUPPORTABLE_CATEGORIES = ("base", "normal", "breed", "release")
PROJECT_TRACK_TILE = "base_project_requirement_icon_1"


def _workers_needed(player, task):
    """Workers the task would take, or None when it is blocked."""
    out = player.workers_out.get(task, 0)
    if out == 0:
        need = 1
    elif out < (2 if player.ruleset == "marine" else 3):
        need = 2
    else:
        return None
    return need if player.active_workers >= need else None


# ---- projects ---------------------------------------------------------------

def _count(player, icon):
    if icon == "all-animals":
        return len(set(T.ANIMAL_CATEGORIES) & set(cards.icons(player)))
    if icon == "all-continents":
        return len(set(T.CONTINENTS) & set(cards.icons(player)))
    if icon in ("animal-size-2", "animal-size-4"):
        sizes = [c.get("size") for cid in player.zoo_cards
                 if (c := cards.player_card(player, cid))["type"] == "animal"]
        sizes = [s for s in sizes if s is not None]
        return sum(1 for s in sizes if (s <= 2 if icon == "animal-size-2" else s >= 4))
    return cards.icons(player).get(icon, 0)


def _breed_ok(player, icon):
    for cid in player.zoo_cards:
        c = cards.player_card(player, cid)
        if c["type"] == "animal" and icon in c.get("tags", []) \
                and any(k in player.partner_zoos for k in c["tags"]):
            return True
    return False


def _slot_extras(player, project, slot):
    """The ways the player can fill this slot, as the optional fifth key element: None (conditions
    met), an animal to release, or "token:<id>" (a Breeding token supplies the missing icon).
    Empty when the slot is out of reach."""
    category = project["category"]
    if category == "release":
        return SR.releasable(player, project, slot)
    if category == "breed":
        return [None] if _breed_ok(player, project["icon"]) else []
    if category in ("base", "normal") and slot["required"] is not None:
        count = _count(player, project["icon"])
        if count >= slot["required"]:
            return [None]
        if category == "base" and count + 1 >= slot["required"]:
            return [SR.TOKEN_FLAG + cid for cid in SR.breeding_cards(player)]
    return []


def _support_choices(state, p, project_id):
    """(position, token_index, extra) triples the player could take on this project right now."""
    player = state.players[p]
    taken = state.project_tokens.get(project_id, {})
    project = cards.opening_card(state, project_id)
    if state.ruleset == "marine":
        return _marine_support_choices(state, p, project, taken, project_id)
    if project["category"] not in SUPPORTABLE_CATEGORIES:
        return []
    if p in taken.values() and not (project["category"] == "release" and SR.multi_support_release(player)):
        return []
    tokens = [i for i, on_map in enumerate(player.tokens) if on_map]
    choices = [(slot["position"], i, extra) for slot in project["slots"] if slot["position"] not in taken
               for extra in _slot_extras(player, project, slot) for i in tokens]
    return choices


def _marine_support_choices(state, p, project, taken, project_id):
    player = state.players[p]
    if any(pid == project_id for pid, _, _ in player.support_history):
        if not any(cid in player.zoo_cards for cid in project["repeat_with"]):
            return []
    metric = project["metric"]
    base_row = project_id in state.base_projects
    if metric["type"] == "release_animal":
        value = 0
    else:
        value = marine_scoring.metric(state, p, metric)
        if metric["type"] == "exists_animal_with_matching_partner" and not value:
            return []
    payments = [()]
    if base_row:
        sources = [SR.TOKEN_FLAG + cid for cid in SR.breeding_cards(player)]
        if player.has_track_tile(PROJECT_TRACK_TILE):
            sources.append(PROJECT_TRACK_TILE)
        for count in range(1, len(sources) + 1):
            payments.extend(combinations(sources, count))
    options = []
    tokens = [i for i, on_map in enumerate(player.tokens) if on_map] or [-1]
    for slot in project["slots"]:
        pos = slot["position"]
        if pos in taken:
            continue
        condition = slot["condition"]
        if metric["type"] == "release_animal":
            extras = [(cid, source) for cid in player.zoo_cards if
                      (c := cards.opening_card(state, cid))["type"] == "animal" and metric["tag"] in c["tags"]
                      and c["size"] in condition["values"] for source in marine.housing_sources(player, cid, c)]
        else:
            required = max(metric.get("minimum", 0), condition.get("minimum", 0))
            extras = [payment for payment in payments if value + len(payment) >= required]
        options.extend((pos, i, extra) for i in tokens for extra in extras)
    return options


def _extra_text(state, extra):
    """The part of a support option's label that tells options on the same slot apart."""
    if extra is None:
        return ""
    if isinstance(extra, str) and extra.startswith("token:"):
        return f", using a token from {cards.card(extra[6:])['name']}"
    if isinstance(extra, tuple) and (not extra or extra[0] == PROJECT_TRACK_TILE
                                     or extra[0].startswith(SR.TOKEN_FLAG)):
        return "".join(", using the project bonus tile" if source == PROJECT_TRACK_TILE
                       else _extra_text(state, source) for source in extra)
    animal = extra[0] if isinstance(extra, tuple) else extra
    return f", release {cards.name(state, animal)}"


def _key(prefix, ref, choice):
    position, token, extra = choice
    if isinstance(extra, tuple):
        return (prefix, ref, position, token, *extra)
    return (prefix, ref, position, token) + (() if extra is None else (extra,))


def _project_options(state, p, side2):
    player = state.players[p]
    options = []
    for pid in state.base_projects + state.projects:
        prefix = "release" if cards.opening_card(state, pid)["category"] == "release" else "support"
        for choice in _support_choices(state, p, pid):
            options.append(Option(_key(prefix, pid, choice),
                                  f"Support {cards.name(state, pid)} (slot {choice[0]}, token {choice[1]}"
                                  f"{_extra_text(state, choice[2])})"))
    for cid in player.hand:
        project = cards.opening_card(state, cid)
        if project["type"] == "project":
            prefix = "play_release" if project["category"] == "release" else "play_project"
            for choice in _support_choices(state, p, cid):
                options.append(Option(_key(prefix, cid, choice),
                                      f"Play {cards.name(state, cid)} and support it "
                                      f"(slot {choice[0]}, token {choice[1]}{_extra_text(state, choice[2])})"))
    if side2:
        for index in E.cards_in_range(state, p):
            cid = state.display[index]
            project = cards.opening_card(state, cid)
            if project["type"] != "project" or player.money < index + 1:
                continue
            prefix = "play_release_display" if project["category"] == "release" else "play_project_display"
            for choice in _support_choices(state, p, cid):
                options.append(Option(_key(prefix, index, choice),
                                      f"Play {cards.name(state, cid)} from folder {index + 1} and support it "
                                      f"(slot {choice[0]}, token {choice[1]}{_extra_text(state, choice[2])})"))
    return options


# ---- tasks ------------------------------------------------------------------

def _task_options(state, p, remaining, used, side2, variant=0):
    """All options for starting a task now (donation and done are handled by the frame)."""
    player = state.players[p]
    options = []
    for task in T.TASK_VALUE:
        workers = _workers_needed(player, task)
        if task in used or workers is None:
            continue
        price = SR.task_value(player, task)
        max_extra = player.active_workers - workers if variant == 2 and side2 else 0
        extras = [extra for extra in range(max_extra + 1) if max(0, price - 2 * extra) <= remaining]
        if not extras:
            continue
        choices = []
        if task == "reputation":
            choices.append(Option(("reputation",), f"Reputation +{T.TASK_REPUTATION_GAIN}"))
        elif task == "partner_zoo":
            choices += [Option(("partner_zoo", c), f"Partner zoo: {c}") for c in T.CONTINENTS
                        if E.can_take_partner_zoo(state, p, c, from_supply=variant == 1, upgraded=side2)]
        elif task == "university":
            choices += E.university_options(state, p, from_supply=variant == 1 and side2)
        else:
            choices += _project_options(state, p, side2)
            if variant == 2 and not side2 and player.workers < T.MAX_WORKERS:
                choices.append(Option(("hire_worker",), "Hire a worker in the project space"))
        for choice in choices:
            for extra in extras:
                options.append(choice if not extra else Option((*choice.key, "extra_workers", extra),
                                                               f"{choice.label} (+{extra} workers)"))
    return options


PROJECT_KEYS = ("support", "play_project", "play_project_display",
                "release", "play_release", "play_release_display")


def _task_of(key):
    kind = key[0]
    return "project" if kind in PROJECT_KEYS or kind == "hire_worker" else kind


def _donation_cost(state, p=None, d=None):
    costs = T.DONATION_COSTS[state.n]
    price = costs[state.donations] if state.donations < len(costs) else T.DONATION_FINAL_COST
    if p is not None and state.ruleset == "marine" and "273" in state.players[p].zoo_cards:
        price -= cards.icons(state.players[p]).get("science", 0)
    if d is not None and d["variant"] == 3 and d["side2"]:
        price = max(0, price - state.players[p].xtokens)
    return max(0, price)


def commit_donation(state, p, data=None):
    player = state.players[p]
    player.money -= _donation_cost(state, p, data)
    state.donations += 1
    state.donation_seats.append(p)
    player.donations += 1
    E.gain(state, p, "conservation", 1)


def _can_donate(state, p, d):
    return d["side2"] and d["used"] and not d["donated"] and state.players[p].money >= _donation_cost(state, p, d)


def _can_take_card(state, p, d):
    return (d["variant"] == 4 and d["side2"] and d["used"] and not d["donated"]
            and (state.deck or state.discard or E.cards_in_range(state, p)))


def _anything_possible(state, p, d):
    player = state.players[p]
    can_extra_shift = (
        d["side2"]
        and state.ruleset == "marine"
        and player.has_track_tile("extra_shift_1")
        and any(player.workers_out.values())
        and (d["remaining"] >= 2 or d["variant"] == 2)
    )
    return (bool(_task_options(state, p, d["remaining"], d["used"], d["side2"], d["variant"]))
            or _can_donate(state, p, d) or _can_take_card(state, p, d) or can_extra_shift)


def feasible(state, p, strength):
    up = E.is_upgraded(state, p, "association")
    variant = E.action_variant(state, p, "association")
    return (variant == 4 and not up and strength >= 5
            or bool(_task_options(state, p, strength, [], up, variant)))


def start(state, p, strength):
    push(state, "act_association", p, strength=strength, remaining=strength, used=[], donated=False,
         side2=E.is_upgraded(state, p, "association"), variant=E.action_variant(state, p, "association"))


def _options(state, frame):
    d = frame.data
    p = frame.player
    options = _task_options(state, p, d["remaining"], d["used"], d["side2"], d["variant"])
    if d["variant"] == 4 and not d["side2"] and d["strength"] >= 5 and not d["used"]:
        options.append(Option(("determination",), "Determination instead of assigning workers"))
    if _can_donate(state, p, d):
        options.append(Option(("donate",), f"Donate {_donation_cost(state, p, d)} money for 1 conservation"))
    if _can_take_card(state, p, d):
        options.append(Option(("take_card_instead",), "Take a card instead of donating"))
    if d["used"] or not options:
        options.append(Option(("done",), "Finish"))
    return options


def _apply(state, frame, option):
    d = frame.data
    p = frame.player
    player = state.players[p]
    key = option.key
    extra_workers = 0
    if len(key) >= 3 and key[-2] == "extra_workers":
        extra_workers = key[-1]
        key = key[:-2]
    kind = key[0]

    if kind == "done":
        pop(state, frame)
        return
    if kind == "determination":
        pop(state, frame)
        from .. import engine
        engine.offer_extra_action(state, p, T.ACTIONS, optional=False)
        return
    if kind == "take_card_instead":
        pop(state, frame)
        push(state, "marine_take_in_range", p)
        return

    if kind == "donate":
        if state.ruleset == "marine":
            pop(state, frame)
            commit_donation(state, p, d)
            return
        player.money -= _donation_cost(state, p, d)
        state.donations += 1
        state.donation_seats.append(p)
        player.donations += 1
        d["donated"] = True

        def effects():
            E.gain(state, p, "conservation", 1)
    else:
        task = _task_of(key)
        player.workers_out[task] = player.workers_out.get(task, 0) + _workers_needed(player, task) + extra_workers
        cost = max(0, SR.task_value(player, task) - 2 * extra_workers)
        d["remaining"] -= cost
        d["used"].append(task)
        effects = _task_effects(state, p, key, variant=d["variant"], side2=d["side2"])

    if not d["side2"]:
        pop(state, frame)  # the final gains may push frames of their own
        if d["variant"] == 3 and d["strength"] > cost:
            push(state, "marine_association_surplus", p)
        effects()
        return
    effects()
    # Gains may have pushed frames; only end here when ours is still on top and nothing is left to do.
    if state.stack and state.stack[-1] is frame and not _anything_possible(state, p, d):
        pop(state, frame)


def _task_effects(state, p, key, *, variant=0, side2=False):
    kind = key[0]
    if kind == "reputation":
        return lambda: E.gain(state, p, "reputation", T.TASK_REPUTATION_GAIN)
    if kind == "partner_zoo":
        return lambda: E.take_partner_zoo(state, p, key[1], from_supply=variant == 1)
    if kind == "university":
        return lambda: E.take_university(state, p, key[1], from_supply=variant == 1 and side2)
    player = state.players[p]
    if kind == "hire_worker":
        def hire():
            E.gain(state, p, "worker", 1)
            player.workers_out["project"] += 1
        return hire
    played = kind in ("play_project", "play_release", "play_project_display", "play_release_display")
    if kind in ("support", "release"):
        project_id = key[1]
    elif kind in ("play_project", "play_release"):
        project_id = key[1]
        player.hand.remove(project_id)
        _put_project_in_play(state, project_id)
    else:  # play_*_display
        player.money -= key[1] + 1
        project_id = E.take_from_display(state, key[1])
        _put_project_in_play(state, project_id)
    position, token = key[2], key[3]
    extra = key[4] if len(key) > 4 else None
    project = cards.opening_card(state, project_id)
    slot = next(s for s in project["slots"] if s["position"] == position)
    if state.ruleset == "marine" and project_id in state.base_projects:
        for payment in key[4:]:
            if payment == PROJECT_TRACK_TILE:
                player.used_track_tiles.add(payment)
            else:
                SR.spend_breeding_token(player, payment[len(SR.TOKEN_FLAG):])
        extra = None
    if extra is not None and extra.startswith(SR.TOKEN_FLAG):
        SR.spend_breeding_token(player, extra[len(SR.TOKEN_FLAG):])
        extra = None

    def support():
        if state.ruleset == "marine":
            row = "base" if project_id in state.base_projects else "published"
            player.support_history.append((project_id, row, project["metric"].get("tag", "")))
            if extra is not None:
                animals.release_animal(state, p, extra, key[5])
            state.project_tokens[project_id][position] = p
            program = [{"type": "gain", "resource": r["reward"], "amount": r["amount"]}
                       for r in slot["rewards"]]
            program.extend(slot["effects"])
            if played:
                program.extend(project["on_publish"])
            if project["category"] == "release" and SR.multi_support_release(player):
                program.append({"type": "gain", "resource": "conservation", "amount": 1, "source": "224"})
            if token == -1:
                if len(program) > 1:
                    push(state, "marine_project_reward_order", p, source=project_id, program=program, token=None)
                else:
                    push(state, "marine_project_rewards", p, source=project_id, program=program)
            else:
                push(state, "marine_project_reward_order", p, source=project_id, program=program, token=token)
            return
        for reward, amount in project.get("play_bonus", []) if played else []:
            E.gain(state, p, reward, amount)
        if extra is not None:
            animals.release_animal(state, p, extra, key[5] if len(key) > 5 else None)
        state.project_tokens[project_id][position] = p
        E.take_map_token(state, p, token)
        for r in slot["rewards"]:
            E.gain(state, p, r["reward"], r["amount"])
        if project["category"] == "release":
            SR.release_bonus(state, p)
    return support


def _put_project_in_play(state, project_id):
    state.projects.insert(0, project_id)
    state.project_tokens[project_id] = {}
    while len(state.projects) > T.PROJECTS_ABOVE_BOARD[state.n]:
        gone = state.projects.pop()
        state.project_tokens.pop(gone, None)
        state.discard.append(gone)


def _surplus(state, frame):
    pop(state, frame)
    E.gain(state, frame.player, "xtoken", 1)


register_auto("marine_association_surplus", _surplus)
register_action("association", feasible, start)
register_choice("act_association", _options, _apply)
