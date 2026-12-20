"""Build action: side I builds one building (size <= strength); side II several different ones
(total size <= strength). Each space costs tables.BUILD_COST_PER_SPACE."""
from .. import effects as E
from .. import sponsor_rules as SR
from .. import tables as T
from ..state import Frame, Option, pop, push, register_action, register_auto, register_choice

SIDE_I = [("kiosk", 1), ("pavilion", 1)] + [("enclosure", s) for s in range(1, 6)] + [("petting_zoo", 3)]
SIDE_II_EXTRA = [("reptile_house", 5), ("aviary", 5)]
AQUARIUMS = [("small_aquarium", 2), ("large_aquarium", 5)]


def _candidates(state, p, budget, built, *, variant=0, terrain=0, upgraded=None):
    """Yield (kind, size, placements) for every building that can be built right now."""
    player = state.players[p]
    if upgraded is None:
        upgraded = E.is_upgraded(state, p, "build")
    kinds = SIDE_I + (SIDE_II_EXTRA if upgraded else [])
    if state.ruleset == "marine":
        kinds = kinds + AQUARIUMS
    for kind, size in kinds:
        repeatable = variant == 3 and upgraded and kind == "enclosure"
        if size > budget or ((kind, size) in built and not repeatable):
            continue
        if T.BUILD_COST_PER_SPACE * size > player.money:
            continue
        need_water = int((kind, size) in AQUARIUMS)
        placements = player.zoo.legal_placements(kind, size, build2=upgraded,
                                                 need_water=need_water, any_terrain=SR.ignores_terrain(player),
                                                 allow_terrain=variant == 4)
        if variant == 4:
            placements = [cells for cells in placements
                          if _terrain_price(player, cells, upgraded, terrain)[0] is not None]
        if placements:
            yield kind, size, placements


def feasible(state, p, strength):
    variant = E.action_variant(state, p, "build")
    upgraded = E.is_upgraded(state, p, "build")
    return (next(_candidates(state, p, strength + (variant == 3), (), variant=variant, upgraded=upgraded), None)
            is not None or bool(_extra_placements(state, p, variant, upgraded)))


def start(state, p, strength):
    variant = E.action_variant(state, p, "build")
    push(state, "act_build", p, budget=strength + (variant == 3), built=[], upgraded=E.is_upgraded(state, p, "build"),
         normal_done=False, engineer_used=False, variant=variant, terrain=0, extra_done=False)


def _terrain_price(player, cells, upgraded, used):
    terrain = sum(player.zoo.mapdef.cells[c].terrain != "plain" for c in cells)
    price = T.BUILD_COST_PER_SPACE * len(cells)
    if SR.ignores_terrain(player):
        credited = min(terrain, 1 - used) if upgraded else 0
    elif terrain + used > 1:
        return None, 0
    else:
        credited = terrain
        if not upgraded:
            price += 2 * terrain
    return (price, credited) if price <= player.money else (None, 0)


def _price(player, cells, data):
    if data.get("variant", 0) == 4:
        return _terrain_price(player, cells, data["upgraded"], data["terrain"])
    return T.BUILD_COST_PER_SPACE * len(cells), 0


def _extra_placements(state, p, variant, upgraded):
    player = state.players[p]
    if variant not in (1, 2) or player.money < (2 if upgraded else 3):
        return []
    kind = "pavilion" if variant == 1 else "kiosk"
    return player.zoo.legal_placements(kind, 1, build2=upgraded, any_terrain=SR.ignores_terrain(player))


def _normal_candidates(state, p, data):
    return _candidates(state, p, data["budget"], data["built"], variant=data.get("variant", 0),
                       upgraded=data["upgraded"] and E.is_upgraded(state, p, "build"), terrain=data.get("terrain", 0))


def _normal_open(state, p, d):
    """Whether the action's own building budget still allows another building."""
    if d["normal_done"] or d["budget"] <= 0:
        return False
    return next(_normal_candidates(state, p, d), None) is not None


def _engineer_candidates(state, p, d):
    """Engineer: once per action, one more building of the kind and size just built (no special
    enclosures), at the normal cost, regardless of the budget or the no-identical rule."""
    player = state.players[p]
    if d["engineer_used"] or not SR.has_engineer(player):
        return
    built = []
    for item in d["built"]:
        if item not in built:
            built.append(item)
    if d.get("extra_done"):
        extra_item = ("pavilion" if d.get("variant") == 1 else "kiosk", 1)
        if extra_item not in built:
            built.append(extra_item)
    for kind, size in built:
        if kind not in SR.ENGINEER_KINDS or T.BUILD_COST_PER_SPACE * size > player.money:
            continue
        placements = player.zoo.legal_placements(kind, size, build2=d["upgraded"],
                                                 any_terrain=SR.ignores_terrain(player),
                                                 allow_terrain=d.get("variant", 0) == 4)
        if d.get("variant", 0) == 4:
            placements = [cells for cells in placements if _price(player, cells, d)[0] is not None]
        if placements:
            yield kind, size, placements


def _options(state, frame):
    d = frame.data
    p = frame.player
    options = []
    need_label = state.log is not None
    player = state.players[p]
    cells_key = E.cells_key
    if not d["normal_done"]:
        for kind, size, placements in _normal_candidates(state, p, d):
            if need_label:
                for cells in placements:
                    cost, _ = _price(player, cells, d)
                    key = cells_key(cells)
                    options.append(Option(("build", kind, size, key), f"Build {kind} {size} at {key} for {cost}"))
            else:
                options.extend(Option(("build", kind, size, cells_key(cells))) for cells in placements)
    for kind, size, placements in _engineer_candidates(state, p, d):
        if need_label:
            for cells in placements:
                cost, _ = _price(player, cells, d)
                key = cells_key(cells)
                options.append(Option(("engineer", kind, size, key),
                                      f"Engineer: build another {kind} {size} at {key} for {cost}"))
        else:
            options.extend(Option(("engineer", kind, size, cells_key(cells))) for cells in placements)
    if not d.get("extra_done"):
        kind = "pavilion" if d.get("variant") == 1 else "kiosk"
        extra = _extra_placements(state, p, d.get("variant", 0), d["upgraded"])
        if extra:
            options.extend(Option(("build_extra", kind, 1, cells_key(cells))) for cells in extra)
    if d["built"] or d.get("extra_done"):
        options.append(Option(("done",), "Done building"))
    elif not options:
        options.append(E.SKIP)  # defensive: not reachable when start() follows feasible()
    return options


def _apply(state, frame, option):
    if option.key[0] not in ("build", "engineer", "build_extra"):
        pop(state, frame)
        return
    kind_of_build, kind, size, cells = option.key
    d = frame.data
    p = frame.player
    if kind_of_build == "build_extra":
        price, credited = (2 if d["upgraded"] else 3), 0
        d["extra_done"] = True
    else:
        price, credited = _price(state.players[p], cells, d)
    state.players[p].money -= price
    d["terrain"] = d.get("terrain", 0) + credited
    if kind_of_build == "engineer":
        d["engineer_used"] = True
    elif kind_of_build == "build":
        d["budget"] -= size
        d["built"].append((kind, size))
        if not d["upgraded"] or d["budget"] <= 0:
            d["normal_done"] = True
    # Engineer may still offer a building afterwards; only leave early when it cannot.
    # In Marine, coverage/milestone rewards (e.g. marketing playing #217) can grant Engineer mid-Build.
    engineer_possible = (
        (not d["engineer_used"])
        if state.ruleset == "marine"
        else (SR.has_engineer(state.players[p]) and not d["engineer_used"])
    )
    extra_possible = not d.get("extra_done") and d.get("variant", 0) in (1, 2)
    finished = d["normal_done"] and not engineer_possible and not extra_possible
    if finished:
        pop(state, frame)
    if credited and d["upgraded"]:
        E.gain(state, p, "money", 2)
    E.place_building(state, p, kind, size, frozenset(cells))
    if not finished:
        if state.ruleset == "marine" and state.stack[-1] is not frame:
            # Marine map/placement rewards push frames above act_build; re-check once they settle.
            idx = next(i for i, f in enumerate(state.stack) if f is frame)
            state.stack.insert(idx + 1, Frame("build_continue", p))
        elif not _can_continue(state, p, d):
            pop(state, frame)  # nothing more to build (money from bonuses was already counted)


def _can_continue(state, p, d):
    extra_possible = not d.get("extra_done") and d.get("variant", 0) in (1, 2)
    return (_normal_open(state, p, d)
            or any(True for _ in _engineer_candidates(state, p, d))
            or (extra_possible and bool(_extra_placements(state, p, d["variant"], d["upgraded"]))))


def _build_continue(state, frame):
    pop(state, frame)
    action = state.stack[-1]
    if not _can_continue(state, frame.player, action.data):
        pop(state, action)


register_action("build", feasible, start)
register_choice("act_build", _options, _apply)
register_auto("build_continue", _build_continue)
