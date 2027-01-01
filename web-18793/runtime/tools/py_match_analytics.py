"""Ark Nova Stat (62+3 per-game metrics) extractor & strategic post-game coaching analytics.

Provides:
  1. `compute_arknova_match_statistics(...)`:
     Exact per-player computation of all 62 single-game statistics from Ark Nova Stat
     ("Last X Games Stat") plus 3 efficiency/determination metrics from "Map Stat"
     (`points_per_turn`, `points_per_money`, `determinations`), via isolated zero-mutation
     replay of effective (non-undone) room events.
  2. `build_strategic_postgame_analysis(...)`:
     Constructs a turn-by-turn OHLC win-rate K-line chart, break phase breakdown,
     cross-player stat-backed strengths & improvement insights, action-category mismatch
     diagnostics, curated top turning points / brilliant plays, and backward-compatible
     full decision entries.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Callable

from arknova import cards as an_cards
from arknova import effects as E
from arknova import engine as an_engine
from arknova import state as S
from arknova.actions import animals as an_animals

_MICRO_ORDER_FRAMES = frozenset({
    "marine_reef_order",
    "marine_project_reward_order",
})
_CORE_STRAT_FRAMES = frozenset({
    "turn",
    "extra_action",
    "setup_keep",
    "action_draft",
    "discard_final",
    "upgrade",
    "upgrade_or_worker",
})
_GRADE_LABELS: dict[str, str] = {
    "S+": "宗师统治",
    "S": "大师发挥",
    "S-": "准大师级",
    "A+": "卓越表现",
    "A": "优秀上乘",
    "A-": "良好偏上",
    "B+": "稳中有亮",
    "B": "中规中矩",
    "B-": "略有起伏",
    "C": "发挥偏低",
    "D": "严重失准",
    "F": "彻底失控",
}


def _lerp_piecewise(x: float, pts: list[tuple[float, float]]) -> float:
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / max(1e-9, x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def _win_pct_to_logit(pct: float) -> float:
    p = min(0.995, max(0.005, pct / 100.0))
    return math.log(p / (1.0 - p))


def _compute_grade_and_breakdown(
    *,
    my_rank: int,
    n_players: int,
    my_score: int,
    rel_diff: float,
    ppt: float,
    ai_match_score: float,
    main_top1_rate: float,
    top3_rate: float,
    main_cnt: int,
    blunders: int,
    mistakes: int,
    eff_avg_wl: float,
    avg_logit_loss: float,
    severe_pol_miss_rate: float,
    mean_win: float,
    peak_win: float,
    frac_hopeless: float,
) -> tuple[str, str, float, dict[str, float], str]:
    base_win = 100.0 / max(2, n_players)

    # Pillar 1: Actual match outcome, relative score margin & scoring efficiency (40%)
    rel_score = _lerp_piecewise(
        rel_diff,
        [(-85, 0), (-70, 4), (-50, 18), (-30, 40), (-15, 62), (-8, 73), (-3, 80), (0, 84), (10, 92), (25, 99), (45, 100)],
    )
    if my_rank == 1:
        rel_score = min(100.0, rel_score + 4.0)
    elif n_players >= 3 and my_rank == 2:
        rel_score = min(100.0, rel_score + 2.0)
    abs_score = _lerp_piecewise(
        float(my_score),
        [(30, 0), (50, 10), (65, 26), (85, 52), (100, 72), (112, 84), (122, 92), (132, 99), (145, 100)],
    )
    ppt_score = _lerp_piecewise(
        ppt,
        [(1.0, 0), (1.5, 12), (2.2, 34), (2.8, 56), (3.4, 74), (4.0, 88), (4.6, 98), (5.2, 100)],
    )
    result_score = 0.55 * rel_score + 0.25 * abs_score + 0.20 * ppt_score

    # Pillar 2: Core strategic decision quality (28%)
    match_sub = _lerp_piecewise(
        ai_match_score,
        [(35, 0), (55, 20), (65, 45), (75, 66), (82, 80), (88, 90), (94, 97), (98, 100)],
    )
    main_t1_sub = _lerp_piecewise(
        main_top1_rate,
        [(15, 0), (30, 20), (45, 48), (58, 68), (68, 82), (78, 91), (88, 97), (95, 100)],
    )
    top3_sub = _lerp_piecewise(
        top3_rate,
        [(30, 0), (55, 25), (70, 52), (80, 72), (88, 85), (94, 94), (98, 100)],
    )
    strategy_score = 0.45 * match_sub + 0.35 * main_t1_sub + 0.20 * top3_sub

    # Pillar 3: Mistake discipline (17%), de-noised and corrected for sigmoid saturation
    denom_turns = max(12, main_cnt)
    blunder_rate = blunders / denom_turns
    mistake_rate = mistakes / denom_turns
    discipline_raw = (
        100.0
        - 95.0 * blunder_rate
        - 34.0 * mistake_rate
        - 13.0 * eff_avg_wl
        - 160.0 * max(0.0, avg_logit_loss - 0.015)
        - 28.0 * max(0.0, severe_pol_miss_rate - 0.15)
    )
    # Discount apparent "low win-loss" when most of the match was spent in a hopeless saturated zone
    hopeless_scale = 1.0 - 0.35 * max(0.0, frac_hopeless - 0.40)
    discipline_score = max(0.0, min(100.0, discipline_raw * hopeless_scale))

    # Pillar 4: Game-arc trajectory & competitive control (15%)
    win_ratio = mean_win / max(1.0, base_win)
    traj_base = _lerp_piecewise(
        win_ratio,
        [(0.0, 0), (0.10, 10), (0.30, 30), (0.55, 54), (0.80, 72), (1.00, 82), (1.30, 92), (1.60, 99)],
    )
    traj_pen = 26.0 * max(0.0, frac_hopeless - 0.30)
    if my_rank > 1 and peak_win >= base_win + 20.0:
        traj_pen += min(22.0, 0.60 * (peak_win - (base_win + 10.0)))
    trajectory_score = max(0.0, min(100.0, traj_base - traj_pen))
    if my_rank == 1:
        trajectory_score = max(trajectory_score, 76.0)

    composite = round(
        0.40 * result_score + 0.28 * strategy_score + 0.17 * discipline_score + 0.15 * trajectory_score,
        1,
    )

    # 12-tier scale: S+ / S / S- / A+ / A / A- / B+ / B / B- / C / D / F
    tiers: tuple[tuple[str, float, bool], ...] = (
        ("S+", 92.0, my_rank == 1 and blunders == 0),
        ("S",  87.0, my_rank == 1 or rel_diff >= -2.0),
        ("S-", 82.0, my_rank == 1 or rel_diff >= -6.0),
        ("A+", 77.0, my_rank == 1 or rel_diff >= -12.0),
        ("A",  72.0, my_rank == 1 or rel_diff >= -18.0),
        ("A-", 67.0, my_rank == 1 or rel_diff >= -24.0),
        ("B+", 62.0, my_rank == 1 or rel_diff >= -32.0),
        ("B",  56.0, my_rank == 1 or rel_diff >= -40.0),
        ("B-", 50.0, my_rank == 1 or rel_diff >= -48.0),
        ("C",  42.0, my_rank == 1 or (rel_diff > -58.0 and my_score >= 55)),
        ("D",  32.0, my_rank == 1 or (rel_diff > -80.0 and my_score >= 40)),
        ("F",  -1.0, True),
    )

    raw_tier = "F"
    for g, thr, _ in tiers:
        if composite >= thr:
            raw_tier = g
            break

    grade = "F"
    for g, thr, eligible in tiers:
        if composite >= thr and eligible:
            grade = g
            break

    cap_note = ""
    if grade != raw_tier:
        if raw_tier == "S+" and grade == "S":
            cap_note = "S+ 需本局夺冠且 0 恶手"
        else:
            cap_note = f"受终局实绩限制（相对均分 {rel_diff:+.0f} / 总分 {my_score}），评级上限为 {grade}"

    breakdown = {
        "result": round(result_score, 1),
        "strategy": round(strategy_score, 1),
        "discipline": round(discipline_score, 1),
        "trajectory": round(trajectory_score, 1),
    }
    return grade, _GRADE_LABELS[grade], composite, breakdown, cap_note


ENCLOSURE_BUILDING_KINDS = frozenset({
    "enclosure",
    "petting_zoo",
    "reptile_house",
    "aviary",
    "small_aquarium",
    "large_aquarium",
})
UNIQUE_BUILDING_KINDS = frozenset({"unique", "tunnel"})
MAIN_ACTION_KEYS = ("build", "animals", "cards", "association", "sponsors")

ICON_STAT_MAP: tuple[tuple[str, str], ...] = (
    ("africa", "Africa_icons"),
    ("europe", "Europe_icons"),
    ("asia", "Asia_icons"),
    ("australia", "Australia_icons"),
    ("americas", "Americas_icons"),
    ("bird", "Bird_icons"),
    ("predator", "Predator_icons"),
    ("herbivore", "Herbivore_icons"),
    ("bear", "Bear_icons"),
    ("reptile", "Reptile_icons"),
    ("primate", "Primate_icons"),
    ("pet", "Petting_Zoo_icons"),
    ("sea_animal", "Sea_Animal_icons"),
    ("water", "Water_icons"),
    ("rock", "Rock_icons"),
    ("science", "Science_icons"),
)


def _blank_player_stats(seat: int) -> dict[str, Any]:
    d: dict[str, Any] = {
        "player": seat,
        # 1. Core & Pace
        "Number_of_turns": 0,
        "Number_of_breaks_triggered": 0,
        "Triggered_end_of_game": 0,
        "Appeal": 0,
        "Conservation": 0,
        "Score": 0,
        "Reputation": 0,
        "points_per_turn": 0.0,
        "points_per_money": 0.0,
        # 2. Actions & X-Tokens
        "Build_actions": 0,
        "Animals_actions": 0,
        "Cards_actions": 0,
        "Association_actions": 0,
        "Sponsors_actions": 0,
        "determinations": 0,
        "X_Tokens_gained": 0,
        "X_Tokens_gained_instead_of_action": 0,
        "X_Tokens_used": 0,
        # 3. Economy
        "Money_gained": 0,
        "Money_gained_through_income": 0,
        "Money_spent_on_animals": 0,
        "Money_spent_on_enclosures": 0,
        "Money_spent_on_donations": 0,
        "Money_spent_for_playing_cards_from_reputation_range": 0,
        # 4. Cards & Played
        "Cards_drawn_from_deck": 0,
        "Cards_taken_from_reputation_range": 0,
        "Snapped_cards": 0,
        "Discarded_cards": 0,
        "Played_sponsors": 0,
        "Played_animals": 0,
        "Released_animals": 0,
        # 5. Association
        "Association_workers": 0,
        "Donation_association_tasks": 0,
        "Reputation_association_tasks": 0,
        "Partner_zoo_association_tasks": 0,
        "University_association_tasks": 0,
        "Conservation_project_association_tasks": 0,
        # 6. Buildings & Hexes
        "Built_enclosures": 0,
        "Built_kiosks": 0,
        "Built_pavilions": 0,
        "Built_unique_buildings": 0,
        "Covered_hexes": 0,
        "Empty_hexes": 0,
        # 7. Upgraded Action Cards
        "Upgraded_action_cards": 0,
        "Upgraded_Animals_action_card": 0,
        "Upgraded_Build_action_card": 0,
        "Upgraded_Cards_action_card": 0,
        "Upgraded_Sponsors_action_card": 0,
        "Upgraded_Association_action_card": 0,
    }
    for _, stat_key in ICON_STAT_MAP:
        d[stat_key] = 0
    return d


def compute_arknova_match_statistics(
    room: dict[str, Any],
    *,
    translate_and_step: Callable[..., None],
    undone_indices_fn: Callable[[list[dict[str, Any]]], set[int]],
) -> list[dict[str, Any]]:
    """Compute all 62+3 Ark Nova Stat metrics per seat for a Python-engine room."""
    states: list[S.State] = room["states"]
    events: list[dict[str, Any]] = room["events"]
    if not states:
        return []
    st_end = states[-1]
    n = st_end.n
    stats = [_blank_player_stats(i) for i in range(n)]
    removed = undone_indices_fn(events)

    # Track card origin per atomic engine step so display refills never count as player deck draws,
    # and strictly gate on `st_arg is ctx["active_state"]` so feasibility probes on cloned states are ignored.
    ctx: dict[str, Any] = {
        "active_state": None,
        "step_deck_cards": set(),
        "step_display_cards": set(),
        "step_in_snap": False,
        "step_in_setup": False,
        "step_gain_money": [0] * n,
        "in_break": False,
    }

    orig_gain = E.gain
    orig_draw = E.draw_from_deck
    orig_take_disp = E.take_from_display
    orig_to_hand = E.to_hand
    orig_release = an_animals.release_animal

    def wrapped_gain(st_arg: S.State, p_idx: int, kind: str, amount: int = 1):
        if st_arg is not ctx["active_state"]:
            return orig_gain(st_arg, p_idx, kind, amount)
        if 0 <= p_idx < n:
            m_before = st_arg.players[p_idx].money
            x_before = st_arg.players[p_idx].xtokens
            cause = st_arg.causes[-1] if st_arg.causes else None
            in_income = (
                (isinstance(cause, tuple) and bool(cause) and cause[0] == "income")
                or ctx["in_break"]
                or any(f.kind == "break" for f in st_arg.stack)
            )
            res = orig_gain(st_arg, p_idx, kind, amount)
            if kind == "money":
                dm = st_arg.players[p_idx].money - m_before
                if dm > 0:
                    stats[p_idx]["Money_gained"] += dm
                    ctx["step_gain_money"][p_idx] += dm
                    if in_income:
                        stats[p_idx]["Money_gained_through_income"] += dm
            elif kind == "xtoken":
                dx = st_arg.players[p_idx].xtokens - x_before
                if dx > 0:
                    stats[p_idx]["X_Tokens_gained"] += dx
            return res
        return orig_gain(st_arg, p_idx, kind, amount)

    def wrapped_draw(st_arg: S.State):
        cid = orig_draw(st_arg)
        if st_arg is ctx["active_state"] and cid is not None:
            ctx["step_deck_cards"].add(cid)
        return cid

    def wrapped_take_disp(st_arg: S.State, index: int):
        cid = orig_take_disp(st_arg, index)
        if st_arg is ctx["active_state"] and cid is not None:
            ctx["step_display_cards"].add(cid)
        return cid

    def wrapped_to_hand(st_arg: S.State, p_idx: int, card: Any, public: bool):
        if st_arg is ctx["active_state"] and card is not None and 0 <= p_idx < n and not ctx["step_in_setup"]:
            if card in ctx["step_display_cards"]:
                ctx["step_display_cards"].discard(card)
                if not ctx["step_in_snap"]:
                    stats[p_idx]["Cards_taken_from_reputation_range"] += 1
            elif card in ctx["step_deck_cards"]:
                ctx["step_deck_cards"].discard(card)
                stats[p_idx]["Cards_drawn_from_deck"] += 1
        return orig_to_hand(st_arg, p_idx, card, public)

    def wrapped_release(st_arg: S.State, p_idx: int, card_id: str, allocation=None):
        if st_arg is ctx["active_state"] and 0 <= p_idx < n:
            stats[p_idx]["Released_animals"] += 1
        return orig_release(st_arg, p_idx, card_id, allocation)

    def _record_step(st_arg: S.State, opt: S.Option) -> None:
        if not st_arg.stack:
            an_engine.step(st_arg, opt)
            return
        frame = st_arg.stack[-1]
        p_idx = frame.player
        fkind = frame.kind
        key = opt.key if isinstance(opt.key, tuple) else (opt.key,)
        k0 = str(key[0]) if key else ""

        ctx["active_state"] = st_arg
        ctx["step_deck_cards"].clear()
        ctx["step_display_cards"].clear()
        ctx["step_gain_money"] = [0] * n
        ctx["in_break"] = fkind == "break"
        ctx["step_in_setup"] = fkind in ("action_draft", "setup_keep")
        ctx["step_in_snap"] = (
            fkind == "ab_snap"
            or k0 in ("snap", "snap_two", "sponsor_discard_snap")
        )

        setup_was_done = fkind not in ("action_draft", "setup_keep")
        before_money = [pl.money for pl in st_arg.players]
        before_x = [pl.xtokens for pl in st_arg.players]
        before_hands = [Counter(pl.hand) for pl in st_arg.players]
        before_zoo = [Counter(pl.zoo_cards) for pl in st_arg.players]
        before_disc_len = len(st_arg.discard)
        ledger_start = len(st_arg.ledger) if st_arg.ledger is not None else 0

        # Pre-step action & option classification
        if 0 <= p_idx < n:
            if fkind == "turn":
                if k0 == "act" and len(key) >= 2:
                    act_name = str(key[1])
                    if act_name == "build":
                        stats[p_idx]["Build_actions"] += 1
                    elif act_name == "animals":
                        stats[p_idx]["Animals_actions"] += 1
                    elif act_name == "cards":
                        stats[p_idx]["Cards_actions"] += 1
                    elif act_name == "association":
                        stats[p_idx]["Association_actions"] += 1
                    elif act_name == "sponsors":
                        stats[p_idx]["Sponsors_actions"] += 1
                elif k0 == "xtoken":
                    stats[p_idx]["X_Tokens_gained_instead_of_action"] += 1
            elif fkind == "extra_action":
                if k0 == "act" and len(key) >= 2:
                    if frame.data.get("owner") is None:
                        stats[p_idx]["determinations"] += 1
                    act_name = str(key[1])
                    if act_name == "build":
                        stats[p_idx]["Build_actions"] += 1
                    elif act_name == "animals":
                        stats[p_idx]["Animals_actions"] += 1
                    elif act_name == "cards":
                        stats[p_idx]["Cards_actions"] += 1
                    elif act_name == "association":
                        stats[p_idx]["Association_actions"] += 1
                    elif act_name == "sponsors":
                        stats[p_idx]["Sponsors_actions"] += 1
                elif k0 == "xtoken":
                    stats[p_idx]["X_Tokens_gained_instead_of_action"] += 1
            elif fkind == "repeat_action" and k0 == "repeat":
                if st_arg.turn.get("xtoken"):
                    stats[p_idx]["X_Tokens_gained_instead_of_action"] += 1
                else:
                    act_name = str(st_arg.turn.get("action") or "")
                    if act_name == "build":
                        stats[p_idx]["Build_actions"] += 1
                    elif act_name == "animals":
                        stats[p_idx]["Animals_actions"] += 1
                    elif act_name == "cards":
                        stats[p_idx]["Cards_actions"] += 1
                    elif act_name == "association":
                        stats[p_idx]["Association_actions"] += 1
                    elif act_name == "sponsors":
                        stats[p_idx]["Sponsors_actions"] += 1

            # Snaps
            if fkind == "act_cards" and k0 == "snap":
                stats[p_idx]["Snapped_cards"] += 1
            elif fkind == "act_cards" and k0 == "snap_two":
                stats[p_idx]["Snapped_cards"] += 2
            elif fkind == "ab_snap" and k0 == "take":
                stats[p_idx]["Snapped_cards"] += 1
            elif k0 == "sponsor_discard_snap" and len(key) >= 3:
                stats[p_idx]["Snapped_cards"] += 1

            # Association tasks
            if fkind == "act_association":
                if k0 == "reputation":
                    stats[p_idx]["Reputation_association_tasks"] += 1
                elif k0 == "partner_zoo":
                    stats[p_idx]["Partner_zoo_association_tasks"] += 1
                elif k0 == "university":
                    stats[p_idx]["University_association_tasks"] += 1
                elif k0 in (
                    "support",
                    "release",
                    "play_project",
                    "play_release",
                    "play_project_display",
                    "play_release_display",
                ):
                    stats[p_idx]["Conservation_project_association_tasks"] += 1

        # Execute the authoritative engine step
        try:
            an_engine.step(st_arg, opt)
        finally:
            ctx["active_state"] = None

        # Post-step accounting
        if st_arg.ledger is not None:
            for entry in st_arg.ledger[ledger_start:]:
                if len(entry) >= 3 and entry[0] == "note" and entry[2] == "break_begins":
                    bp = int(entry[1])
                    if 0 <= bp < n:
                        stats[bp]["Number_of_breaks_triggered"] += 1

        for pi in range(n):
            pl = st_arg.players[pi]
            # X tokens spent (net decrease + any gained in same step)
            if before_x[pi] > pl.xtokens and pi == p_idx:
                # For act/extra_action with explicit x boost, use exact key[2] if present; otherwise delta
                pass
            if pi == p_idx and k0 == "act" and len(key) >= 3 and isinstance(key[2], int) and key[2] > 0:
                stats[pi]["X_Tokens_used"] += int(key[2])
            elif before_x[pi] > pl.xtokens:
                stats[pi]["X_Tokens_used"] += before_x[pi] - pl.xtokens

            # Residual direct money gains outside E.gain (e.g. Pilfer, Marine special +5)
            net_dm = pl.money - before_money[pi]
            if net_dm > ctx["step_gain_money"][pi]:
                stats[pi]["Money_gained"] += net_dm - ctx["step_gain_money"][pi]

            # Played animals & sponsors (detect newly added cards in zoo_cards)
            after_zoo = Counter(pl.zoo_cards)
            added_zoo = after_zoo - before_zoo[pi]
            for cid, cnt in added_zoo.items():
                ctype = an_cards.opening_card(st_arg, cid)["type"]
                if ctype == "animal":
                    stats[pi]["Played_animals"] += cnt
                elif ctype == "sponsor":
                    stats[pi]["Played_sponsors"] += cnt

        # Money spent breakdown for acting player
        if 0 <= p_idx < n:
            paid_total = max(0, before_money[p_idx] - st_arg.players[p_idx].money + ctx["step_gain_money"][p_idx])
            if fkind == "act_animals" and k0 in ("play", "play_display", "aquarium_play", "aquarium_play_display"):
                rep_fee = (int(key[1]) + 1) if k0.endswith("_display") and len(key) >= 2 and isinstance(key[1], int) else 0
                if rep_fee > 0:
                    stats[p_idx]["Money_spent_for_playing_cards_from_reputation_range"] += rep_fee
                stats[p_idx]["Money_spent_on_animals"] += max(0, paid_total - rep_fee)
            elif fkind == "act_build" and k0 in ("build", "engineer", "build_extra"):
                stats[p_idx]["Money_spent_on_enclosures"] += paid_total
            elif fkind == "act_association" and k0 == "donate":
                stats[p_idx]["Money_spent_on_donations"] += paid_total
            elif fkind == "act_sponsors" and k0 == "play_display" and len(key) >= 2 and isinstance(key[1], int):
                stats[p_idx]["Money_spent_for_playing_cards_from_reputation_range"] += int(key[1]) + 1
            elif fkind == "act_association" and k0 in ("play_project_display", "play_release_display") and len(key) >= 2 and isinstance(key[1], int):
                stats[p_idx]["Money_spent_for_playing_cards_from_reputation_range"] += int(key[1]) + 1

        # Hand discards after setup is complete
        if setup_was_done and len(st_arg.discard) > before_disc_len:
            newly_discarded = Counter(st_arg.discard[before_disc_len:])
            for pi in range(n):
                after_hand = Counter(st_arg.players[pi].hand)
                left_hand = before_hands[pi] - after_hand
                if not left_hand:
                    continue
                after_zoo = Counter(st_arg.players[pi].zoo_cards)
                added_zoo = after_zoo - before_zoo[pi]
                # Cards that left hand, did not enter zoo, and appeared in discard pile
                for cid, cnt in left_hand.items():
                    avail_disc = newly_discarded.get(cid, 0)
                    if avail_disc <= 0:
                        continue
                    not_played = max(0, cnt - added_zoo.get(cid, 0))
                    matched = min(not_played, avail_disc)
                    if matched > 0:
                        stats[pi]["Discarded_cards"] += matched
                        newly_discarded[cid] -= matched

    E.gain = wrapped_gain
    E.draw_from_deck = wrapped_draw
    E.take_from_display = wrapped_take_disp
    E.to_hand = wrapped_to_hand
    an_animals.release_animal = wrapped_release
    try:
        for i, ev in enumerate(events):
            if i in removed or i >= len(states) - 1:
                continue
            cmd = ev.get("command") or {}
            ckind = str(cmd.get("kind") or "")
            if ckind in ("undo", "confirmTurn"):
                continue
            seat = int(cmd.get("player", 0))
            probe = S.clone(states[i])
            probe.ledger = []
            try:
                translate_and_step(probe, seat, cmd, step=_record_step)
            except Exception:
                # Defensive: never crash statistics if a legacy/synthetic event fails isolated replay
                continue
    finally:
        E.gain = orig_gain
        E.draw_from_deck = orig_draw
        E.take_from_display = orig_take_disp
        E.to_hand = orig_to_hand
        an_animals.release_animal = orig_release

    # Fill final-state exact snapshots
    for i, pl in enumerate(st_end.players):
        row = stats[i]
        turns_taken = int(pl.turns_taken)
        if turns_taken <= 0:
            turns_taken = (
                row["Build_actions"]
                + row["Animals_actions"]
                + row["Cards_actions"]
                + row["Association_actions"]
                + row["Sponsors_actions"]
                + row["X_Tokens_gained_instead_of_action"]
            )
        score_100 = 100 + int(pl.victory_points)
        row["Number_of_turns"] = turns_taken
        row["Triggered_end_of_game"] = 1 if st_end.end_by == i else 0
        row["Appeal"] = int(pl.appeal)
        row["Conservation"] = int(pl.conservation)
        row["Score"] = score_100
        row["Reputation"] = int(pl.reputation)
        row["points_per_turn"] = round(score_100 / turns_taken, 2) if turns_taken > 0 else 0.0
        row["points_per_money"] = round(score_100 / row["Money_gained"], 2) if row["Money_gained"] > 0 else 0.0
        row["Association_workers"] = int(pl.workers)
        row["Donation_association_tasks"] = int(pl.donations)

        # Buildings & hex coverage
        enc_cnt = 0
        kiosk_cnt = 0
        pav_cnt = 0
        uniq_cnt = 0
        for b in pl.zoo.buildings:
            if b.kind in ENCLOSURE_BUILDING_KINDS:
                enc_cnt += 1
            elif b.kind == "kiosk":
                kiosk_cnt += 1
            elif b.kind == "pavilion":
                pav_cnt += 1
            elif b.kind in UNIQUE_BUILDING_KINDS:
                uniq_cnt += 1
        buildable = pl.zoo.mapdef.buildable_cells()
        covered_set = set(pl.zoo.cell_owner.keys())
        row["Built_enclosures"] = enc_cnt
        row["Built_kiosks"] = kiosk_cnt
        row["Built_pavilions"] = pav_cnt
        row["Built_unique_buildings"] = uniq_cnt
        row["Covered_hexes"] = len(covered_set)
        row["Empty_hexes"] = len(buildable - covered_set)

        # Upgraded action cards
        upg = set(pl.upgraded)
        row["Upgraded_action_cards"] = len(upg)
        row["Upgraded_Animals_action_card"] = 1 if "animals" in upg else 0
        row["Upgraded_Build_action_card"] = 1 if "build" in upg else 0
        row["Upgraded_Cards_action_card"] = 1 if "cards" in upg else 0
        row["Upgraded_Sponsors_action_card"] = 1 if "sponsors" in upg else 0
        row["Upgraded_Association_action_card"] = 1 if "association" in upg else 0

        # 16 official icon counts
        icon_counts = an_cards.icons(pl)
        for py_key, stat_key in ICON_STAT_MAP:
            row[stat_key] = int(icon_counts.get(py_key, 0))

    return stats


# ---- Strategic Post-Game Review & Win-Rate K-Line Builder --------------------

_CATEGORY_LABELS: dict[str, str] = {
    "setup": "起手轮抽与留牌",
    "animals": "动物出牌与安置",
    "build": "建造与布局",
    "cards": "抽牌与精选",
    "association": "协会与保护项目",
    "sponsors": "赞助商与领钱",
    "upgrade": "行动卡升级",
    "bonus": "奖励与效果选择",
    "other": "其他决策",
}


def _classify_decision_category(frame_kind: str, opt_key: tuple, chosen_label: str) -> str:
    k0 = str(opt_key[0]) if opt_key else ""
    if frame_kind in ("action_draft", "setup_keep", "discard_final"):
        return "setup"
    if frame_kind == "upgrade":
        return "upgrade"
    if frame_kind == "act_animals" or (frame_kind in ("turn", "extra_action") and k0 == "act" and len(opt_key) >= 2 and opt_key[1] == "animals"):
        return "animals"
    if frame_kind in ("act_build", "free_build") or (frame_kind in ("turn", "extra_action") and k0 == "act" and len(opt_key) >= 2 and opt_key[1] == "build"):
        return "build"
    if frame_kind in ("act_cards", "take_card", "ab_snap", "discard", "break_discard", "ab_digging", "cards_discard", "marine_digging", "harbor") or (
        "discard" in frame_kind and frame_kind != "discard_final"
    ) or (
        frame_kind in ("turn", "extra_action") and k0 == "act" and len(opt_key) >= 2 and opt_key[1] == "cards"
    ) or ("弃置手牌" in chosen_label or "精选" in chosen_label):
        return "cards"
    if frame_kind in ("act_association", "gain_partner_zoo", "gain_university") or (
        frame_kind in ("turn", "extra_action") and k0 == "act" and len(opt_key) >= 2 and opt_key[1] == "association"
    ):
        return "association"
    if frame_kind in ("act_sponsors", "sponsors_mode", "sponsors_extra_before", "sponsors_extra_after", "paid_sponsor") or (
        frame_kind in ("turn", "extra_action") and k0 == "act" and len(opt_key) >= 2 and opt_key[1] == "sponsors"
    ):
        return "sponsors"
    if frame_kind in ("turn", "extra_action") and k0 == "xtoken":
        return "other"
    if "升级" in chosen_label:
        return "upgrade"
    return "bonus"


_ANIMAL_UNIV_ZH: dict[str, str] = {
    "animal:bird": "鸟类大学",
    "animal:predator": "食肉类大学",
    "animal:herbivore": "食草类大学",
    "animal:bear": "熊类大学",
    "animal:reptile": "爬行类大学",
    "animal:primate": "灵长类大学",
    "animal:sea_animal": "海洋类大学",
    "animal:pet": "萌宠大学",
}


def _prettify_label(text: str) -> str:
    out = str(text or "")
    for raw, zh in _ANIMAL_UNIV_ZH.items():
        if raw in out:
            out = out.replace(raw, zh)
    return out


def _short_turn_action(frame_kind: str, chosen_label: str) -> str:
    if frame_kind in ("action_draft", "setup_keep"):
        return "起手轮抽/留牌"
    lbl = _prettify_label(chosen_label).strip()
    if len(lbl) <= 18:
        return lbl
    return lbl[:17] + "…"


def _terminal_win_pct(st_end: S.State, seat: int) -> tuple[float, int, int, int, str]:
    """Return `(final_win_pct, rank_1idx, my_score, score_diff_to_winner, winner_name)`."""
    n = st_end.n
    scores = [100 + int(p.victory_points) for p in st_end.players]
    tbs = [int(p.projects_supported) for p in st_end.players]
    order = sorted(range(n), key=lambda i: (scores[i], tbs[i]), reverse=True)
    best_pair = (scores[order[0]], tbs[order[0]])
    winners = [i for i in range(n) if (scores[i], tbs[i]) == best_pair]
    rank = 1
    for i in range(n):
        if (scores[i], tbs[i]) > (scores[seat], tbs[seat]):
            rank += 1
    if seat in winners:
        win_pct = 100.0 / len(winners)
    else:
        win_pct = 0.0
    winner_idx = order[0]
    diff = scores[seat] - scores[winner_idx]
    return win_pct, rank, scores[seat], diff, f"席位 {winner_idx + 1}"


def _build_moment_takeaway(
    moment_kind: str,
    cat: str,
    phase_name: str,
    chosen: str,
    suggested: str,
    win_before: float,
    win_after: float,
    prob_gap: float,
    st_before: S.State,
    seat: int,
) -> str:
    pl = st_before.players[seat]
    delta = win_after - win_before
    if moment_kind == "brilliant":
        return (
            f"{phase_name}关键节点走出高收益操作（胜率 {win_before:.1f}% → {win_after:.1f}%，{delta:+.1f}%），"
            f"在当前魅力 {pl.appeal} / 保护 {pl.conservation} 节奏下显著扩大了局面优势。"
        )
    cat_hint = {
        "setup": "起手轮抽/留牌决定了前两轮休息前的经济与保护方向，优先保留能与初始合作园/基础项目形成联动的牌组。",
        "animals": "此时动物出牌节奏更关键——直接转化已建饲养区或高魅力/保护点收益，往往优于低效过渡动作。",
        "build": "建造时机需兼顾下一次休息前的资金周转与后续高价值动物的格型需求，避免空置或卡槽。",
        "cards": "在卡牌行动上，模型更倾向高信息密度的抽牌/精准精选，以尽早锁定可落地的核心引擎或保护项目。",
        "association": "协会行动是拉升保护点与解锁升级/事务员的核心杠杆，推迟关键保护项目或大学会让对手先手抢占高档位。",
        "sponsors": "赞助商与领钱的权衡取决于当前资金与休息进度：引擎期优先铺长线收益，临近休息则可主动推进休息节奏。",
        "upgrade": "行动卡升级顺序直接决定中后期爆发上限，建议结合本局手牌结构优先升级最高频的核心卡。",
        "bonus": "奖励/效果选择虽属单步细节，但在关键资源卡点（资金、声望、X标记）上会影响下一回合能否顺利连招。",
    }.get(cat, "此处分歧较大，建议回看当时手牌与公共展示区，比较两条路线的下两回合收益。")
    if delta <= -6.0:
        return (
            f"{phase_name}出现明显胜率回撤（{win_before:.1f}% → {win_after:.1f}%，{delta:+.1f}%；"
            f"与模型首选「{suggested}」策略概率差 {prob_gap:.1f}%）。{cat_hint}"
        )
    return (
        f"{phase_name}此处与模型首选「{suggested}」分歧显著（策略概率差 {prob_gap:.1f}%，"
        f"胜率 {win_before:.1f}% → {win_after:.1f}%）。{cat_hint}"
    )


def build_strategic_postgame_analysis(
    *,
    room: dict[str, Any],
    seat: int,
    player_name: str,
    names: list[str],
    policy_label: str,
    raw_evals: list[dict[str, Any]],
    unrated: int,
    all_player_stats: list[dict[str, Any]],
    rank_summary_fn: Callable[[float, int], tuple[float, float, float]],
    removed_indices: set[int] | None = None,
    fallback_steps: int = 0,
    fallback_model: str | None = None,
) -> dict[str, Any]:
    """Assemble full strategic review, OHLC win-rate K-line, insights, and legacy entries."""
    states: list[S.State] = room["states"]
    st_end = states[-1]
    n = st_end.n
    base_win_pct = round(100.0 / max(1, n), 1)

    final_win_pct, my_rank, my_score, score_diff, fallback_winner = _terminal_win_pct(st_end, seat)
    scores_all = [100 + int(p.victory_points) for p in st_end.players]
    tbs_all = [int(p.projects_supported) for p in st_end.players]
    winner_idx = max(range(n), key=lambda i: (scores_all[i], tbs_all[i]))
    winner_name = names[winner_idx] if 0 <= winner_idx < len(names) else fallback_winner

    # Enrich each evaluated decision with calibrated win% and expected rank
    enriched: list[dict[str, Any]] = []
    for item in raw_evals:
        val_cal = float(item["val"])
        win_prob, exp_rank, slot_min = rank_summary_fn(val_cal, n)
        win_pct = round(win_prob * 100.0, 2)
        item_copy = dict(item)
        item_copy["chosen"] = _prettify_label(item_copy.get("chosen", ""))
        item_copy["suggested"] = _prettify_label(item_copy.get("suggested", ""))
        item_copy["win_pct"] = win_pct
        item_copy["exp_rank"] = round(exp_rank, 2)
        item_copy["slot_min"] = slot_min
        item_copy["category"] = _classify_decision_category(
            item["frame_kind"], item["opt_key"], item_copy["chosen"]
        )
        enriched.append(item_copy)

    # Track break round per state index along effective (non-undone) transitions
    removed_set = removed_indices or set()
    break_round_at: list[int] = [1] * len(states)
    cur_break_round = 1
    for si in range(1, len(states)):
        if (si - 1) not in removed_set and states[si - 1].break_pos > 0 and states[si].break_pos == 0 and not states[si].over:
            cur_break_round += 1
        break_round_at[si] = cur_break_round

    # Compute before -> after win_pct for each evaluated decision.
    # RT-35: Prefer immediate post-action same-seat `val_after` (zero opponent-turn attribution)
    # when provided; fall back to next decision's win_pct or terminal only when consecutive same-seat.
    for idx_e, item in enumerate(enriched):
        if item.get("val_after") is not None:
            wp_after, _, _ = rank_summary_fn(float(item["val_after"]), n)
            next_win = round(wp_after * 100.0, 2)
        elif idx_e + 1 < len(enriched):
            next_win = enriched[idx_e + 1]["win_pct"]
        else:
            next_win = final_win_pct
        item["win_after"] = round(next_win, 2)
        item["win_delta"] = round(next_win - item["win_pct"], 2)

    # Build Turn-by-Turn OHLC Win-Rate K-Line (grouped by player's own turn index / setup)
    kline_groups: list[tuple[int, list[dict[str, Any]]]] = []
    group_map: dict[int, list[dict[str, Any]]] = {}
    group_order: list[int] = []
    for item in enriched:
        t_key = int(item["turn"])
        if t_key not in group_map:
            group_map[t_key] = []
            group_order.append(t_key)
        group_map[t_key].append(item)
    for t_key in group_order:
        kline_groups.append((t_key, group_map[t_key]))

    kline: list[dict[str, Any]] = []
    breaks_markers: list[dict[str, Any]] = []
    prev_break_round = 1
    for gi, (t_key, items) in enumerate(kline_groups):
        first = items[0]
        last = items[-1]
        o_pct = round(first["win_pct"], 1)
        if gi + 1 < len(kline_groups):
            c_pct = round(kline_groups[gi + 1][1][0]["win_pct"], 1)
            er_close = round(kline_groups[gi + 1][1][0]["exp_rank"], 2)
        else:
            c_pct = round(final_win_pct, 1)
            er_close = float(my_rank)
        intra_vals = [x["win_pct"] for x in items] + [o_pct, c_pct]
        h_pct = round(max(intra_vals), 1)
        l_pct = round(min(intra_vals), 1)
        b_round = break_round_at[min(first["state_idx"], len(break_round_at) - 1)]
        break_before = b_round > prev_break_round
        if break_before:
            breaks_markers.append({"turn": t_key, "candleIndex": gi, "round": b_round})
            prev_break_round = b_round
        # Pick primary action label of this turn
        main_item = next(
            (x for x in items if x["frame_kind"] in ("turn", "extra_action", "setup_keep", "action_draft")),
            first,
        )
        max_gap_turn = max(x["gap"] for x in items)
        kline.append({
            "index": gi,
            "turn": t_key,
            "label": "起手" if t_key == 0 else f"T{t_key}",
            "seq": first["seq"],
            "endSeq": last["seq"],
            "open": o_pct,
            "high": h_pct,
            "low": l_pct,
            "close": c_pct,
            "delta": round(c_pct - o_pct, 1),
            "expRankOpen": round(first["exp_rank"], 2),
            "expRankClose": er_close,
            "breakBefore": break_before,
            "breakRound": b_round,
            "actionLabel": _short_turn_action(main_item["frame_kind"], main_item["chosen"]),
            "decisionsInTurn": len(items),
            "maxGap": round(max_gap_turn, 2),
            "tag": "",
        })

    # Tag peak, trough, biggest drop, biggest surge on K-line
    if kline:
        peak_c = max(kline, key=lambda c: (c["high"], c["close"]))
        trough_c = min(kline, key=lambda c: (c["low"], c["close"]))
        worst_drop_c = min(kline, key=lambda c: c["delta"])
        best_gain_c = max(kline, key=lambda c: c["delta"])
        if worst_drop_c["delta"] <= -6.0:
            worst_drop_c["tag"] = "turning_down"
        if best_gain_c["delta"] >= 6.0 and not best_gain_c["tag"]:
            best_gain_c["tag"] = "turning_up"
        if not peak_c["tag"] and peak_c["high"] >= base_win_pct + 10.0:
            peak_c["tag"] = "peak"
        if not trough_c["tag"] and trough_c["low"] <= max(5.0, base_win_pct - 12.0):
            trough_c["tag"] = "trough"

    # Compute de-noised Go-style move quality classification & importance-weighted overview metrics
    n_dec = len(enriched)
    move_quality = {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0}
    quality_labels = {
        "best": "一选",
        "good": "好手",
        "inaccuracy": "缓手",
        "mistake": "疑问手",
        "blunder": "恶手",
    }
    w_sum = 0.0
    acc_w_sum = 0.0
    eff_win_losses: list[float] = []
    logit_loss_w_sum = 0.0
    top1_cnt = 0
    top2_cnt = 0
    top3_cnt = 0
    main_cnt = 0
    main_top1_cnt = 0
    severe_pol_miss_cnt = 0

    for x in enriched:
        fk = str(x.get("frame_kind") or "")
        c_rank = int(x.get("choice_rank") or (1 if x["actual_idx"] == x["best_idx"] else 2))
        num_opts = int(x.get("num_opts") or 2)
        x["choice_rank"] = c_rank
        x["num_opts"] = num_opts
        ap = float(x.get("actual_p") or 0.0)
        bp = float(x.get("best_p") or 0.0)
        pgap = float(x.get("prob_gap") or 0.0)
        ratio = (ap / bp) if bp > 1e-6 else 1.0
        wb = float(x["win_pct"])
        wa = float(x["win_after"])
        w_loss = max(0.0, -float(x["win_delta"]))
        x["win_loss"] = round(w_loss, 2)

        s_idx = int(x.get("state_idx", -1))
        is_term_step = 0 <= s_idx + 1 < len(states) and bool(states[s_idx + 1].over)
        is_micro = fk in _MICRO_ORDER_FRAMES
        high_branch = num_opts >= 25
        term_protected = is_term_step and (wb < 40.0 or pgap < 40.0 or ratio >= 0.35)

        if c_rank == 1:
            top1_cnt += 1
        if c_rank <= 2:
            top2_cnt += 1
        if c_rank <= 3:
            top3_cnt += 1
        if fk in ("turn", "extra_action"):
            main_cnt += 1
            if c_rank == 1:
                main_top1_cnt += 1

        if is_micro:
            w = 0.25
        elif fk in _CORE_STRAT_FRAMES:
            w = 1.8
        elif high_branch:
            w = 0.65
        else:
            w = 1.0

        # Attribute win-rate loss only when move actually diverged from AI policy
        # (filters RNG draw luck, 4-world MC V_obs jitter, and terminal-step 0%/100% snaps).
        if c_rank == 1 or term_protected or (pgap < 15.0 and ratio >= 0.55):
            eff_wl = 0.0
            eff_logit = 0.0
        else:
            div_conf = min(1.0, max(0.25, (pgap - 8.0) / 37.0, (0.65 - ratio) / 0.45))
            eff_wl = w_loss * div_conf
            eff_logit = max(0.0, _win_pct_to_logit(wb) - _win_pct_to_logit(wa)) * div_conf

        x["eff_win_loss"] = round(eff_wl, 2)
        x["is_micro_order"] = is_micro
        x["term_protected"] = term_protected
        eff_win_losses.append(eff_wl)
        logit_loss_w_sum += w * eff_logit

        if (not is_micro) and (not high_branch) and c_rank > 1 and bp >= 70.0 and ap <= 6.0:
            severe_pol_miss_cnt += 1

        # Classify into 5 de-noised Go-style tiers
        if c_rank == 1:
            q_tier = "best"
            acc_i = 1.0
        elif (not is_micro) and (not term_protected) and (
            eff_wl >= 10.0 or ((not high_branch) and eff_wl >= 6.5 and pgap >= 70.0 and ratio < 0.12)
        ):
            q_tier = "blunder"
            acc_i = max(0.0, 0.85 - 0.045 * eff_wl - 0.004 * pgap)
        elif (not is_micro) and (not term_protected) and (
            eff_wl >= 4.5 or ((not high_branch) and eff_wl >= 2.5 and pgap >= 55.0 and ratio < 0.20)
        ):
            q_tier = "mistake"
            acc_i = max(0.10, 0.90 - 0.04 * eff_wl - 0.0035 * pgap)
        elif (c_rank <= 3 and eff_wl < 2.5 and (pgap < 30.0 or ratio >= 0.40)) or (pgap < 15.0 and ratio >= 0.55):
            q_tier = "good"
            acc_i = max(0.76, 1.0 - 0.025 * eff_wl - 0.0025 * pgap)
        else:
            q_tier = "inaccuracy"
            gap_pen = 0.0025 * pgap if high_branch else 0.0038 * pgap
            acc_i = max(0.28 if high_branch else 0.18, 0.92 - 0.035 * eff_wl - gap_pen)
        x["quality_tier"] = q_tier
        x["quality_label"] = "妙手" if (q_tier == "best" and x["win_delta"] >= 6.0) else quality_labels[q_tier]
        move_quality[q_tier] += 1
        w_sum += w
        acc_w_sum += w * acc_i

    top1_rate = round(100.0 * top1_cnt / n_dec, 1) if n_dec else 100.0
    top2_rate = round(100.0 * top2_cnt / n_dec, 1) if n_dec else 100.0
    top3_rate = round(100.0 * top3_cnt / n_dec, 1) if n_dec else 100.0
    main_top1_rate = round(100.0 * main_top1_cnt / main_cnt, 1) if main_cnt else top1_rate
    ai_match_score = round(100.0 * acc_w_sum / w_sum, 1) if w_sum > 0 else 100.0
    avg_win_loss = round(sum(eff_win_losses) / n_dec, 2) if n_dec else 0.0
    avg_logit_loss = (logit_loss_w_sum / w_sum) if w_sum > 0 else 0.0
    severe_pol_miss_rate = (severe_pol_miss_cnt / n_dec) if n_dec else 0.0
    agreement_rate = top1_rate
    avg_prob_gap = round(sum(x["prob_gap"] for x in enriched) / n_dec, 1) if n_dec else 0.0
    big_mistakes = move_quality["blunder"] + move_quality["mistake"]

    start_win = kline[0]["open"] if kline else base_win_pct
    peak_win = max((c["high"] for c in kline), default=final_win_pct)
    peak_turn = max(kline, key=lambda c: c["high"])["turn"] if kline else 0
    trough_win = min((c["low"] for c in kline), default=final_win_pct)
    trough_turn = min(kline, key=lambda c: c["low"])["turn"] if kline else 0

    running_max = start_win
    max_drawdown = 0.0
    for c in kline:
        running_max = max(running_max, c["high"])
        max_drawdown = max(max_drawdown, running_max - c["low"])
    max_drawdown = round(max_drawdown, 1)

    my_stat = all_player_stats[seat] if 0 <= seat < len(all_player_stats) else None
    win_stat = all_player_stats[winner_idx] if 0 <= winner_idx < len(all_player_stats) else None
    opp_stats = [s for idx_s, s in enumerate(all_player_stats) if idx_s != seat]
    avg_opp_score = (
        sum(int(o["Score"]) for o in opp_stats) / len(opp_stats)
        if opp_stats
        else float(my_score)
    )
    rel_diff = float(my_score) - avg_opp_score
    my_ppt = float(my_stat.get("points_per_turn", 0.0)) if my_stat else 0.0
    wbs = [float(x["win_pct"]) for x in enriched]
    mean_win_pct = (sum(wbs) / len(wbs)) if wbs else base_win_pct
    frac_hopeless = (
        sum(1 for w_val in wbs if w_val < base_win_pct * 0.2) / len(wbs)
        if wbs
        else 0.0
    )

    if n_dec > 0:
        grade, grade_label, rating_score, rating_breakdown, grade_cap_note = _compute_grade_and_breakdown(
            my_rank=my_rank,
            n_players=n,
            my_score=my_score,
            rel_diff=rel_diff,
            ppt=my_ppt,
            ai_match_score=ai_match_score,
            main_top1_rate=main_top1_rate,
            top3_rate=top3_rate,
            main_cnt=main_cnt,
            blunders=move_quality["blunder"],
            mistakes=move_quality["mistake"],
            eff_avg_wl=avg_win_loss,
            avg_logit_loss=avg_logit_loss,
            severe_pol_miss_rate=severe_pol_miss_rate,
            mean_win=mean_win_pct,
            peak_win=peak_win,
            frac_hopeless=frac_hopeless,
        )
    else:
        grade, grade_label, rating_score, grade_cap_note = "B", _GRADE_LABELS["B"], 60.0, ""
        rating_breakdown = {"result": 60.0, "strategy": 60.0, "discipline": 60.0, "trajectory": 60.0}

    # Phase-by-phase breakdown (split K-line cleanly into 3 or 4 narrative arcs)
    phases: list[dict[str, Any]] = []
    if kline:
        klen = len(kline)
        if klen <= 3:
            slices = [("全盘走势", 0, klen)]
        elif klen <= 8:
            mid = klen // 2
            slices = [("开局与铺垫", 0, mid), ("中后期与收官", mid, klen)]
        else:
            p1 = max(1, round(klen * 0.25))
            p2 = max(p1 + 1, round(klen * 0.62))
            p3 = max(p2 + 1, round(klen * 0.85))
            slices = [
                ("开局与引擎铺垫", 0, p1),
                ("中期发育与扩张", p1, p2),
                ("中后期保护冲刺", p2, p3),
                ("终局收官", p3, klen),
            ]
        for p_name, lo_i, hi_i in slices:
            seg = kline[lo_i:hi_i]
            if not seg:
                continue
            p_start = seg[0]["open"]
            p_end = seg[-1]["close"]
            p_delta = round(p_end - p_start, 1)
            # Dominant categories in this slice
            t_set = {c["turn"] for c in seg}
            seg_evals = [x for x in enriched if x["turn"] in t_set]
            cat_cnt = Counter(x["category"] for x in seg_evals)
            top_cats = [_CATEGORY_LABELS.get(k, k) for k, _ in cat_cnt.most_common(2)]
            seg_mismatches = sum(1 for x in seg_evals if x["quality_tier"] in ("mistake", "blunder"))
            seg_top1 = round(100.0 * sum(1 for x in seg_evals if x["choice_rank"] == 1) / len(seg_evals), 1) if seg_evals else 100.0
            seg_blunders = sum(1 for x in seg_evals if x["quality_tier"] == "blunder")
            if p_start <= 3.0 and p_end <= 3.0:
                tone = "已处于大幅落后局面，未能实现翻盘"
            elif p_start >= 97.0 and p_end >= 97.0:
                tone = "已牢牢掌控胜势，稳健收官"
            elif p_delta >= 12.0:
                tone = f"胜率强势攀升 {p_delta:+.1f}%，节奏掌握极佳"
            elif p_delta >= 3.0:
                tone = f"胜率稳步抬升 {p_delta:+.1f}%，局面占优"
            elif p_delta > -3.0:
                tone = f"胜率基本持平（{p_delta:+.1f}%），局势胶着"
            elif p_delta > -12.0:
                tone = f"胜率小幅回落 {p_delta:+.1f}%，存在节奏损耗"
            else:
                tone = f"胜率大幅滑坡 {p_delta:+.1f}%，是本局关键失分期"
            if seg_mismatches > 0:
                tone += f"（期间出现 {seg_mismatches} 处疑问手/恶手）"
            turn_range = (
                f"{seg[0]['label']}" if len(seg) == 1 else f"{seg[0]['label']}–{seg[-1]['label']}"
            )
            phases.append({
                "name": p_name,
                "turnRange": turn_range,
                "startWinPct": p_start,
                "endWinPct": p_end,
                "deltaPct": p_delta,
                "top1Rate": seg_top1,
                "blunderCount": seg_blunders,
                "mistakeCount": seg_mismatches,
                "dominantActions": top_cats,
                "commentary": tone + "。",
            })

    # Category mismatch diagnostics (group decisions by strategic theme!)
    cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in enriched:
        cat_groups[x["category"]].append(x)
    category_breakdown: list[dict[str, Any]] = []
    for cat_key, items in cat_groups.items():
        cnt = len(items)
        mm = sum(1 for x in items if x["gap"] >= 4.0)
        avg_g = round(sum(x["prob_gap"] for x in items) / cnt, 1)
        win_loss = round(sum(min(0.0, x["win_delta"]) for x in items if x["gap"] >= 2.0), 1)
        category_breakdown.append({
            "key": cat_key,
            "category": _CATEGORY_LABELS.get(cat_key, cat_key),
            "count": cnt,
            "mismatchCount": mm,
            "avgProbGap": avg_g,
            "totalWinLoss": win_loss,
        })
    category_breakdown.sort(key=lambda r: (r["mismatchCount"], abs(r["totalWinLoss"]), r["avgProbGap"]), reverse=True)

    # Cross-player stat-backed Strengths & Improvements (using our exact 65 Ark Nova Stat metrics!)
    strengths: list[dict[str, str]] = []
    improvements: list[dict[str, str]] = []

    if my_stat and opp_stats:
        avg_opp_ppt = sum(o["points_per_turn"] for o in opp_stats) / len(opp_stats)
        avg_opp_ppm = sum(o["points_per_money"] for o in opp_stats) / len(opp_stats)
        avg_opp_cons = sum(o["Conservation"] for o in opp_stats) / len(opp_stats)
        avg_opp_upg = sum(o["Upgraded_action_cards"] for o in opp_stats) / len(opp_stats)
        avg_opp_proj = sum(o["Conservation_project_association_tasks"] for o in opp_stats) / len(opp_stats)
        avg_opp_money = sum(o["Money_gained"] for o in opp_stats) / len(opp_stats)

        if my_stat["points_per_turn"] >= avg_opp_ppt and my_stat["Number_of_turns"] > 0:
            strengths.append({
                "title": "回合转化效率领先",
                "metric": f"{my_stat['points_per_turn']:.2f} 分/回合（对手均 {avg_opp_ppt:.2f}）",
                "detail": "平均每个行动回合带来的分数产出高于同桌均值，单步质量扎实。",
            })
        elif my_stat["Number_of_turns"] > 0 and my_stat["points_per_turn"] < avg_opp_ppt - 0.35:
            improvements.append({
                "title": "提升单回合产分密度",
                "category": "节奏效率",
                "metric": f"{my_stat['points_per_turn']:.2f} 分/回合 vs 胜者 {win_stat['points_per_turn']:.2f}",
                "detail": "总行动效率偏低，建议减少低收益空转与偏晚的过渡建造，尽量在单次行动内联动多个收益（地图奖励/能力/保护）。",
            })

        if my_stat["points_per_money"] >= avg_opp_ppm and my_stat["Money_gained"] > 0:
            strengths.append({
                "title": "资金利用效率高",
                "metric": f"{my_stat['points_per_money']:.2f} 分/钱（累计获钱 {my_stat['Money_gained']}）",
                "detail": "每单位资金转化出的终局分数优于对手，花钱节奏较克制。",
            })
        elif my_stat["Money_gained"] < avg_opp_money * 0.85:
            improvements.append({
                "title": "前中期经济引擎偏弱",
                "category": "经济结构",
                "metric": f"总获钱 {my_stat['Money_gained']}（对手均 {avg_opp_money:.0f}；收入 {my_stat['Money_gained_through_income']}）",
                "detail": "全盘资金流入明显落后于对手，限制了高价值动物与建造连招；前两轮休息前可更重视贩售亭、早期魅力及高性价比赞助商。",
            })

        if my_stat["Conservation"] >= avg_opp_cons + 2:
            strengths.append({
                "title": "保护点数路线推进果断",
                "metric": f"保护 {my_stat['Conservation']}（支持项目 {my_stat['Conservation_project_association_tasks']} 次 · 捐赠 {my_stat['Donation_association_tasks']} 次）",
                "detail": "保护轨推进领先同桌，能更早拿到升级、额外事务员与里程碑奖励。",
            })
        elif my_stat["Conservation"] <= avg_opp_cons - 3:
            improvements.append({
                "title": "保护项目与协会推进偏慢",
                "category": "保护路线",
                "metric": f"保护 {my_stat['Conservation']} vs 胜者 {win_stat['Conservation']}（项目 {my_stat['Conservation_project_association_tasks']} vs {win_stat['Conservation_project_association_tasks']}）",
                "detail": "保护轨差距是终局拉分主因（1 保护点在 10 点后等值 3 魅力）。建议更早围绕公共基础项目凑图标并尽早派工抢占高档位。",
            })

        if my_stat["Upgraded_action_cards"] >= 3 and my_stat["Upgraded_action_cards"] >= avg_opp_upg:
            strengths.append({
                "title": "行动卡升级体系完整",
                "metric": f"已升级 {my_stat['Upgraded_action_cards']} 张行动卡",
                "detail": "顺利解锁多张 II 面行动卡，中后期行动上限与灵活度充足。",
            })
        elif my_stat["Upgraded_action_cards"] <= 2 and my_stat["Upgraded_action_cards"] < avg_opp_upg:
            improvements.append({
                "title": "行动卡升级数量偏少",
                "category": "行动升级",
                "metric": f"升级 {my_stat['Upgraded_action_cards']} 张（对手均 {avg_opp_upg:.1f} 张）",
                "detail": "缺少关键 II 面卡（如动物 II / 协会 II / 卡牌 II）会显著压缩后半局爆发力，优先通过保护 2 点与早期大学/声望轨拿齐 3 张以上升级。",
            })

        if my_stat["Empty_hexes"] >= 14 and my_stat["Number_of_turns"] >= 20:
            improvements.append({
                "title": "地图开发与版图奖励利用不足",
                "category": "版图布局",
                "metric": f"剩余空地 {my_stat['Empty_hexes']} 格（已覆盖 {my_stat['Covered_hexes']} 格）",
                "detail": "较多版图格与放置奖励尚未兑现，可结合前期建造顺手踩下声望、X标记和抽牌奖励格来提速。",
            })
        elif my_stat["Empty_hexes"] <= 6:
            strengths.append({
                "title": "版图覆盖紧凑高效",
                "metric": f"已覆盖 {my_stat['Covered_hexes']} 格（仅余 {my_stat['Empty_hexes']} 空地）",
                "detail": "充分兑现了地图放置奖励与空间利用率。",
            })

        if my_stat["X_Tokens_gained_instead_of_action"] >= 4:
            improvements.append({
                "title": "改取 X 行动偏频繁",
                "category": "行动节奏",
                "metric": f"改取 X 共 {my_stat['X_Tokens_gained_instead_of_action']} 次（消耗 {my_stat['X_Tokens_used']} 枚）",
                "detail": "改取 X 虽能调序，但会白耗整回合动作数；尽量通过地图奖励或效果获取 X，并靠合理规划行动卡槽位顺序减少空过。",
            })

    # Add AI-agreement & top-mismatch-category coaching insights
    if agreement_rate >= 65.0:
        strengths.append({
            "title": "整体决策与高水平策略高度吻合",
            "metric": f"首选一致率 {agreement_rate:.1f}%（平均概率差 {avg_prob_gap:.1f}%）",
            "detail": "绝大多数回合的大方向判断稳健，很少出现明显漏招。",
        })
    if category_breakdown and category_breakdown[0]["mismatchCount"] >= 2:
        top_cat = category_breakdown[0]
        improvements.insert(0, {
            "title": f"重点复盘「{top_cat['category']}」类决策",
            "category": top_cat["category"],
            "metric": f"共 {top_cat['count']} 步 · {top_cat['mismatchCount']} 处大分歧 · 累计胜率流失 {top_cat['totalWinLoss']:.1f}%",
            "detail": f"本局你在「{top_cat['category']}」上与模型的分歧最集中，优先回看下方该类关键转折点，往往能带来最大的水平提升。",
        })

    if not strengths:
        strengths.append({
            "title": "保持了完整对局与复盘样本",
            "metric": f"已评估 {n_dec} 步决策 · 胜率峰值 {peak_win:.1f}%",
            "detail": "结合上方胜率 K 线与关键转折点回放，可迅速定位节奏拐点。",
        })
    if not improvements:
        improvements.append({
            "title": "微调细节冲击更高上限",
            "category": "细节优化",
            "metric": f"最大回撤 {max_drawdown:.1f}% · 大分歧仅 {big_mistakes} 处",
            "detail": "本局没有严重结构性失误，可在中后期收官轮次进一步压榨终局计分卡与捐赠/保护项目的最后几分。",
        })

    strengths = strengths[:4]
    improvements = improvements[:4]

    # Curate Top 3–5 Key Turning Points (deduplicated per turn!) + 1–2 Brilliant Moments
    def _phase_for_turn(t: int) -> str:
        for ph in phases:
            if ph["turnRange"] == ("起手" if t == 0 else f"T{t}"):
                return ph["name"]
        # Fallback match by candle index
        if kline:
            for idx_c, c in enumerate(kline):
                if c["turn"] == t:
                    frac = idx_c / max(1, len(kline) - 1)
                    if frac < 0.25:
                        return "开局与引擎铺垫"
                    if frac < 0.62:
                        return "中期发育与扩张"
                    if frac < 0.85:
                        return "中后期保护冲刺"
                    return "终局收官"
        return "对局中"

    # Best turning-down candidates (combine attributed win_loss + model probability gap; skip micro-order / terminal-snap noise)
    best_per_turn_bad: dict[int, dict[str, Any]] = {}
    for x in enriched:
        if x["actual_idx"] == x["best_idx"] or x.get("is_micro_order") or x.get("term_protected"):
            continue
        eff_wl = float(x.get("eff_win_loss", max(0.0, -x["win_delta"])))
        severity = eff_wl * 2.4 + x["prob_gap"] * 0.35
        if severity < 15.0:
            continue
        t = x["turn"]
        if t not in best_per_turn_bad or severity > best_per_turn_bad[t]["_sev"]:
            xc = dict(x)
            xc["_sev"] = severity
            best_per_turn_bad[t] = xc

    sorted_bad = sorted(best_per_turn_bad.values(), key=lambda x: x["_sev"], reverse=True)[:4]
    sorted_bad.sort(key=lambda x: x["seq"])

    # Best brilliant / turning-up candidates (strong positive win swing + good alignment)
    best_per_turn_good: dict[int, dict[str, Any]] = {}
    for x in enriched:
        if x["win_delta"] >= 6.0 and x["prob_gap"] <= 25.0:
            t = x["turn"]
            if t not in best_per_turn_bad and (t not in best_per_turn_good or x["win_delta"] > best_per_turn_good[t]["win_delta"]):
                best_per_turn_good[t] = x
    sorted_good = sorted(best_per_turn_good.values(), key=lambda x: x["win_delta"], reverse=True)[:2]

    key_moments: list[dict[str, Any]] = []
    for x in sorted_bad:
        mkind = "mistake" if (x["quality_tier"] == "blunder" or x["win_delta"] <= -6.0 or x["gap"] >= 5.0) else "turning"
        ph_name = _phase_for_turn(x["turn"])
        k_lbl = "恶手 · 关键失分" if x["quality_tier"] == "blunder" else ("疑问手 · 策略分歧" if mkind == "mistake" else "缓手 · 次优选择")
        key_moments.append({
            "kind": mkind,
            "kindLabel": k_lbl,
            "qualityLabel": x["quality_label"],
            "choiceRank": x["choice_rank"],
            "numOpts": x["num_opts"],
            "seq": x["seq"],
            "turn": x["turn"],
            "phase": ph_name,
            "category": _CATEGORY_LABELS.get(x["category"], x["category"]),
            "winBefore": round(x["win_pct"], 1),
            "winAfter": round(x["win_after"], 1),
            "winDelta": round(x["win_delta"], 1),
            "chosen": x["chosen"],
            "suggested": x["suggested"],
            "actualProb": round(x["actual_p"], 1),
            "bestProb": round(x["best_p"], 1),
            "gap": x["gap"],
            "takeaway": _build_moment_takeaway(
                mkind, x["category"], ph_name, x["chosen"], x["suggested"],
                x["win_pct"], x["win_after"], x["prob_gap"],
                states[x["state_idx"]], seat,
            ),
        })
    for x in sorted_good:
        ph_name = _phase_for_turn(x["turn"])
        key_moments.append({
            "kind": "brilliant",
            "kindLabel": "妙手 · 高光提速",
            "qualityLabel": x["quality_label"],
            "choiceRank": x["choice_rank"],
            "numOpts": x["num_opts"],
            "seq": x["seq"],
            "turn": x["turn"],
            "phase": ph_name,
            "category": _CATEGORY_LABELS.get(x["category"], x["category"]),
            "winBefore": round(x["win_pct"], 1),
            "winAfter": round(x["win_after"], 1),
            "winDelta": round(x["win_delta"], 1),
            "chosen": x["chosen"],
            "suggested": x["suggested"],
            "actualProb": round(x["actual_p"], 1),
            "bestProb": round(x["best_p"], 1),
            "gap": x["gap"],
            "takeaway": _build_moment_takeaway(
                "brilliant", x["category"], ph_name, x["chosen"], x["suggested"],
                x["win_pct"], x["win_after"], x["prob_gap"],
                states[x["state_idx"]], seat,
            ),
        })
    key_moments.sort(key=lambda m: m["seq"])

    # Executive 1-2 sentence verdict synthesizing the whole game arc
    worst_phase = min(phases, key=lambda p: p["deltaPct"]) if phases else None
    best_phase = max(phases, key=lambda p: p["deltaPct"]) if phases else None
    if my_rank == 1:
        if max_drawdown <= 15.0:
            verdict = (
                f"整局发挥稳健夺冠（{my_score} 分 · 综合评分 {rating_score:.1f} / 评级 {grade}「{grade_label}」），"
                f"主行动一选率 {main_top1_rate:.1f}%（AI 吻合度 {ai_match_score:.1f}），单步有效胜率损失仅 {avg_win_loss:.2f}%。"
            )
        else:
            verdict = (
                f"逆境翻盘夺冠（{my_score} 分 · 综合评分 {rating_score:.1f} / 评级 {grade}「{grade_label}」，主行动一选率 {main_top1_rate:.1f}%）："
                f"盘中一度回撤至 {trough_win:.1f}%（第 {trough_turn} 回合），凭借「{best_phase['name'] if best_phase else '中后期'}」的关键发力成功锁定胜局。"
            )
    else:
        lead_note = (
            f"盘中最高胜率曾达 {peak_win:.1f}%（第 {peak_turn} 回合），"
            if peak_win >= base_win_pct + 8.0
            else "开局以来长期处于追赶态势，"
        )
        drop_note = (
            f"核心失分集中在「{worst_phase['name']}」（{worst_phase['deltaPct']:+.1f}%）"
            if worst_phase and worst_phase["deltaPct"] <= -5.0
            else "全盘节奏略逊于胜者"
        )
        verdict = (
            f"最终位列第 {my_rank}/{n} 名（{my_score} 分，落后 {winner_name} {abs(score_diff)} 分 · 综合评分 {rating_score:.1f} / 评级 {grade}「{grade_label}」）。"
            f"{lead_note}{drop_note}；全盘共出现 {move_quality['blunder']} 处恶手、{move_quality['mistake']} 处疑问手（主行动一选率 {main_top1_rate:.1f}%）。"
        )

    # Legacy-compatible full decision entries (rendered inside collapsible drawer)
    entries: list[dict[str, Any]] = []
    for x in enriched:
        if n > 2:
            val_reason = (
                f"当时局面 {policy_label} 胜率估值 {x['win_pct']:.1f}% → {x['win_after']:.1f}%（{x['win_delta']:+.1f}% · "
                f"预计第 {x['exp_rank']:.2f} 名 · 排位价值 {x['val']:+.2f}，{n}人局区间 [{x['slot_min']:+.2f}, +1.00]）"
            )
        else:
            val_reason = (
                f"当时局面 {policy_label} 胜率估值 {x['win_pct']:.1f}% → {x['win_after']:.1f}%（{x['win_delta']:+.1f}% · 价值 {x['val']:+.2f}）"
            )
        entries.append({
            "seq": x["seq"],
            "turn": x["turn"],
            "chosen": x["chosen"],
            "suggested": x["suggested"],
            "gap": x["gap"],
            "rating": f"{x['quality_label']}（AI 第{x['choice_rank']}/{x['num_opts']}选）",
            "winBefore": round(x["win_pct"], 1),
            "winAfter": round(x["win_after"], 1),
            "winDelta": round(x["win_delta"], 1),
            "category": _CATEGORY_LABELS.get(x["category"], x["category"]),
            "reasons": [
                f"你的选择为 AI 第 {x['choice_rank']}/{x['num_opts']} 选（策略概率 {x['actual_p']:.1f}% vs 一选 {x['best_p']:.1f}%，概率差 {x['prob_gap']:.1f}%）",
                val_reason,
            ],
        })

    overview = {
        "rank": my_rank,
        "totalPlayers": n,
        "score": my_score,
        "scoreDiffToWinner": score_diff,
        "winnerName": winner_name,
        "grade": grade,
        "gradeLabel": grade_label,
        "ratingScore": rating_score,
        "ratingBreakdown": rating_breakdown,
        "gradeCapNote": grade_cap_note or None,
        "aiMatchScore": ai_match_score,
        "top1Rate": top1_rate,
        "top2Rate": top2_rate,
        "top3Rate": top3_rate,
        "mainTop1Rate": main_top1_rate,
        "mainDecisions": main_cnt,
        "avgWinLoss": avg_win_loss,
        "moveQuality": move_quality,
        "agreementRate": agreement_rate,
        "avgProbGap": avg_prob_gap,
        "bigMistakes": big_mistakes,
        "startWinPct": start_win,
        "peakWinPct": peak_win,
        "peakTurn": peak_turn,
        "troughWinPct": trough_win,
        "troughTurn": trough_turn,
        "finalWinPct": round(final_win_pct, 1),
        "maxDrawdown": max_drawdown,
        "baseWinPct": base_win_pct,
        "verdict": verdict,
    }

    fb_suffix = f" · 含 {fallback_steps} 步回退至 {fallback_model}" if fallback_steps > 0 and fallback_model else ""
    return {
        "player": seat,
        "name": player_name,
        "method": f"Python PPO 赛后复盘（{policy_label} · 0-sim 策略与公开盘面 V_obs / 终局零泄密推演评估{fb_suffix}）",
        "fallback": bool(fallback_steps > 0),
        "fallbackSteps": int(fallback_steps),
        "fallbackModel": fallback_model if fallback_steps > 0 else None,
        "summary": verdict,
        "decisions": n_dec,
        "unrated": unrated,
        "overview": overview,
        "kline": kline,
        "breaks": breaks_markers,
        "phases": phases,
        "insights": {
            "strengths": strengths,
            "improvements": improvements,
            "categoryBreakdown": category_breakdown[:6],
        },
        "keyMoments": key_moments,
        "entries": entries,
    }
