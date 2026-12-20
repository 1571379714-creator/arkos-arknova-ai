"""Exact Endgame Solver (Combo #4; validated via EndgameOnlyPolicyBot at N=100: +1.80 +/- 0.58 VP, t=+3.12).

Activates when the game has triggered end_by or any player is within `vp_thresh` points of crossing
(default -18 VP). Evaluates leaf states using exact projected terminal scores (matching
`engine._final_scoring`: promo endgame + sponsor endgame + best kept final card) blended with
batched privileged neural value on determinized worlds, with root-aligned turn horizons and strict
CRN pairing across candidates.
"""
from __future__ import annotations

import math
import time

import torch

from .. import effects as E, engine as G, marine_scoring, marine_sponsors, promo
from ..state import clone


def is_endgame(state, vp_thresh: int = -18) -> bool:
    """True when the game is in its final 1-2 turns (end triggered or close to crossing)."""
    if state.over or not state.stack:
        return False
    if state.end_by is not None:
        return True
    return any(pl.victory_points >= vp_thresh for pl in state.players)


def projected_final_vps(state) -> list[float]:
    """Exact projected final victory points for every seat matching `engine._final_scoring` without mutating state.

    Includes:
    - Promo endgame cards (#281 Arcade, #282 Promotion Team)
    - Marine & base sponsor endgame cards (PORT, MARINE_ENDGAME, ENDGAME, #274)
    - Final scoring cards (takes best single card when `not state.final_card_discarded` and >1 held)
    """
    if state.over:
        return [float(pl.victory_points) for pl in state.players]

    saved = [(pl.appeal, pl.conservation) for pl in state.players]
    try:
        # 1. Promo endgame (uses pre-endgame appeal ordering, exact match to engine._final_scoring)
        promo.score_endgame(state)

        # 2. Final scoring cards (keep best 1 if discard hasn't happened yet and >1 held)
        is_marine = state.ruleset == "marine"
        keep_one = (not state.final_card_discarded)
        if is_marine:
            totals = []
            for pl in state.players:
                if not pl.final_cards:
                    totals.append(0)
                elif keep_one and len(pl.final_cards) > 1:
                    totals.append(max(int(marine_scoring.final_conservation(state, pl.idx, cid)) for cid in pl.final_cards))
                else:
                    totals.append(sum(int(marine_scoring.final_conservation(state, pl.idx, cid)) for cid in pl.final_cards))
            for p, value in enumerate(totals):
                if value:
                    E.score(state, p, "conservation", value)

        # 3. Sponsor endgame effects (and base final_cards)
        for p, player in enumerate(state.players):
            for card_id in player.zoo_cards:
                if is_marine and card_id in marine_sponsors.PORT:
                    marine_sponsors.endgame(state, p, card_id)
                elif is_marine and card_id in E.MARINE_ENDGAME:
                    E.MARINE_ENDGAME[card_id](state, p)
                elif card_id in E.ENDGAME:
                    E.ENDGAME[card_id](state, p)
            if not is_marine and player.final_cards:
                if keep_one and len(player.final_cards) > 1:
                    base_a, base_c = player.appeal, player.conservation
                    best_vp = float(player.victory_points)
                    best_ac = (base_a, base_c)
                    for cid in player.final_cards:
                        player.appeal, player.conservation = base_a, base_c
                        if cid in E.ENDGAME:
                            E.ENDGAME[cid](state, p)
                        cand_vp = float(player.victory_points)
                        if cand_vp > best_vp:
                            best_vp = cand_vp
                            best_ac = (player.appeal, player.conservation)
                    player.appeal, player.conservation = best_ac
                else:
                    for cid in player.final_cards:
                        if cid in E.ENDGAME:
                            E.ENDGAME[cid](state, p)

        # 4. Marine #274 (compares post-sponsor appeal across players, exact match to engine.py:974-978)
        if is_marine:
            appeal = [pl.appeal for pl in state.players]
            for p, player in enumerate(state.players):
                if "274" in player.zoo_cards:
                    E.score(state, p, "appeal", 2 * sum(other > appeal[p] for other in appeal))

        return [float(pl.victory_points) for pl in state.players]
    finally:
        for pl, (a, c) in zip(state.players, saved):
            pl.appeal, pl.conservation = a, c


def projected_final_vp(state, seat: int) -> float:
    """Exact projected final victory points for `seat` without mutating state."""
    return projected_final_vps(state)[seat]


def exact_leaf_value(state, actor: int, net_val: float | None = None) -> float:
    """Exact outcome + VP margin evaluation for terminal or near-terminal endgame leaves (2p-4p)."""
    if state.over:
        if state.n <= 2:
            win = G.winners(state)
            outcome = (1.0 if len(win) == 1 else 0.0) if actor in win else -1.0
        else:
            from .elo import rank_scores_and_payoffs
            scores = [int(pl.victory_points) for pl in state.players]
            supports = [int(pl.projects_supported) for pl in state.players]
            payoffs, _, _ = rank_scores_and_payoffs(scores, supports, winner_bonus=0.50)
            max_abs = max(1e-6, float(max(abs(float(x)) for x in payoffs)))
            outcome = float(payoffs[actor]) / max_abs
        my_vp = float(state.players[actor].victory_points)
        opp_vp = max(float(pl.victory_points) for i, pl in enumerate(state.players) if i != actor)
        return outcome + 0.08 * math.tanh((my_vp - opp_vp) / 15.0)
    vps = projected_final_vps(state)
    my_proj = vps[actor]
    opp_proj = max(v for i, v in enumerate(vps) if i != actor)
    proj_val = math.tanh((my_proj - opp_proj) / 14.0)
    if net_val is None:
        return proj_val
    w_exact = 0.75 if state.end_by is not None else 0.55
    return w_exact * proj_val + (1.0 - w_exact) * float(net_val)


def _advance_forced_fast(st):
    while not st.over:
        opts = G.legal_options(st)
        if len(opts) > 1:
            return opts
        G.step_trusted(st, opts[0])
    return []


def _actor_val(v, cur_player: int, actor: int, n_seats: int) -> float:
    if isinstance(v, (list, tuple)):
        return float(v[(cur_player - actor) % n_seats])
    return (1.0 if cur_player == actor else -1.0) * float(v)


def _batch_eval_states(bot, states, opts_list, *, privileged: bool):
    """Evaluate a list of states in batch via `bot._eval_batch` when available (privileged=True on det worlds)."""
    if not states:
        return [], []
    if hasattr(bot, "_eval_batch"):
        lp_all, vals, counts = bot._eval_batch(states, opts_list, privileged=privileged)
        probs_list = []
        off = 0
        for c in counts:
            probs_list.append(torch.exp(lp_all[off:off + c]).tolist())
            off += c
        return probs_list, vals
    probs_list, vals = [], []
    for st, opts in zip(states, opts_list):
        p_t, v = bot.probabilities(st, opts)
        probs_list.append(p_t.tolist())
        vals.append(v)
    return probs_list, vals


def _score_leaves_batched(bot, states, actor: int) -> list[float]:
    """Score terminal and non-terminal determinized states using exact_leaf_value + batched privileged critic."""
    scores = [0.0] * len(states)
    eval_idx, eval_st, eval_op = [], [], []
    for i, st in enumerate(states):
        opts = _advance_forced_fast(st)
        if st.over or not st.stack or not opts:
            scores[i] = exact_leaf_value(st, actor, net_val=None)
        else:
            eval_idx.append(i)
            eval_st.append(st)
            eval_op.append(opts)
    if eval_st:
        _, vals = _batch_eval_states(bot, eval_st, eval_op, privileged=True)
        for i, st, v in zip(eval_idx, eval_st, vals):
            nv = _actor_val(v, st.stack[-1].player, actor, st.n)
            scores[i] = exact_leaf_value(st, actor, net_val=nv)
    return scores


def _expand_turn_beam(bot, st, actor: int, *, beam_width: int = 3, max_substeps: int = 10):
    """Find the best end-of-turn state for `actor` via batched macro beam search over sub-decisions."""
    init_turns = sum(pl.turns_taken for pl in st.players)
    beam = [st]
    finished = []
    for _ in range(max_substeps):
        if not beam:
            break
        active, active_opts = [], []
        for s in beam:
            opts = _advance_forced_fast(s)
            if s.over or not s.stack or s.stack[-1].player != actor or sum(pl.turns_taken for pl in s.players) > init_turns:
                finished.append(s)
            else:
                active.append(s)
                active_opts.append(opts)
        if not active:
            break
        probs_list, _ = _batch_eval_states(bot, active, active_opts, privileged=False)
        next_states = []
        for s, opts, probs in zip(active, active_opts, probs_list):
            top_idx = sorted(range(len(opts)), key=lambda i: -probs[i])[:beam_width]
            for k, idx in enumerate(top_idx):
                ns = s if (len(top_idx) == 1 and k == 0) else clone(s, copy_rng=True)
                G.step_trusted(ns, opts[idx])
                _advance_forced_fast(ns)
                next_states.append(ns)
        if len(next_states) <= beam_width:
            beam = next_states
        else:
            scores = _score_leaves_batched(bot, next_states, actor)
            ranked = sorted(range(len(next_states)), key=scores.__getitem__, reverse=True)[:beam_width]
            beam = [next_states[i] for i in ranked]
    finished.extend(beam)
    if not finished:
        return st
    if len(finished) == 1:
        return finished[0]
    scores = _score_leaves_batched(bot, finished, actor)
    return finished[max(range(len(finished)), key=scores.__getitem__)]


def _rollout_batch_to_target(bot, states, actor: int, target_turns: int, *, max_steps: int = 40) -> list[float]:
    """Batched greedy rollout across all candidates in one determinization to shared `target_turns`."""
    active = list(range(len(states)))
    for _ in range(max_steps):
        if not active:
            break
        step_ids, step_st, step_op = [], [], []
        for wid in active:
            st = states[wid]
            opts = _advance_forced_fast(st)
            if st.over or not st.stack or not opts:
                continue
            if sum(pl.turns_taken for pl in st.players) >= target_turns and st.stack[-1].kind == "turn":
                continue
            if len(opts) <= 1:
                G.step_trusted(st, opts[0])
                step_ids.append(wid)
                continue
            step_ids.append(wid)
            step_st.append(st)
            step_op.append(opts)
        if not step_st:
            # If only single-option steps remained, loop again via active; else done
            if not step_ids:
                break
            active = step_ids
            continue
        probs_list, _ = _batch_eval_states(bot, step_st, step_op, privileged=False)
        for st, opts, probs in zip(step_st, step_op, probs_list):
            best = max(range(len(opts)), key=probs.__getitem__)
            G.step_trusted(st, opts[best])
            _advance_forced_fast(st)
        active = step_ids
    return _score_leaves_batched(bot, states, actor)


def solve_endgame(
    bot,
    state,
    options,
    probs,
    cands,
    actor: int,
    deadline: float,
    *,
    determinize_fn,
    dets: int = 6,
    beam_width: int = 3,
    max_turn_depth: int = 2,
):
    """Macro beam + exact-VP endgame search over determinized worlds with strict CRN pairing.

    Checks `deadline` ONLY between complete determinizations (never mid-world) so every candidate
    is averaged over the exact same set of determinized worlds and shared root `target_turns`.
    Returns dict `{cand_idx: mean_value}`.
    """
    root_turns = sum(pl.turns_taken for pl in state.players)
    target_turns = root_turns + max_turn_depth
    q_sums = {ci: 0.0 for ci in cands}
    q_cnts = {ci: 0 for ci in cands}

    for d in range(dets):
        if d > 0 and time.perf_counter() >= deadline:
            break
        base_world = determinize_fn(state, actor, bot.rng)
        worlds = []
        for idx_c, ci in enumerate(cands):
            w = base_world if idx_c == len(cands) - 1 else clone(base_world, copy_rng=True)
            G.step_trusted(w, options[ci])
            _advance_forced_fast(w)
            if not w.over:
                w = _expand_turn_beam(bot, w, actor, beam_width=beam_width)
            worlds.append(w)
        vals = _rollout_batch_to_target(bot, worlds, actor, target_turns)
        for ci, val in zip(cands, vals):
            q_sums[ci] += val
            q_cnts[ci] += 1
    return {ci: q_sums[ci] / max(1, q_cnts[ci]) for ci in cands}


class _FastEvalAdapter:
    """Thin adapter letting `solve_endgame` reuse `FastPolicyEvaluator` / `RemotePolicyEvaluator`."""

    def __init__(self, evaluator, rng):
        self._ev = evaluator
        self.rng = rng

    def _eval_batch(self, states, opts_list, privileged=False):
        use_priv = bool(privileged and all(s.n <= 2 for s in states))
        probs_list, vals = self._ev.eval_states(
            states, opts_list, need_value=bool(privileged), privileged=use_priv
        )
        # Re-pack probs into logp tensor + counts matching `_batch_eval_states` expectations
        flat_lp = []
        counts = []
        for probs in probs_list:
            counts.append(len(probs))
            flat_lp.extend(math.log(max(p, 1e-12)) for p in probs)
        return torch.tensor(flat_lp, dtype=torch.float32), vals, counts


def solve_endgame_fast(
    evaluator,
    state,
    options,
    probs,
    cands,
    actor: int,
    deadline: float,
    *,
    determinize_fn,
    dets: int = 12,
    beam_width: int = 3,
    max_turn_depth: int = 2,
    rng,
):
    """GPU-batched wrapper around validated `solve_endgame`."""
    adapter = _FastEvalAdapter(evaluator, rng)
    return solve_endgame(
        adapter,
        state,
        options,
        probs,
        cands,
        actor,
        deadline,
        determinize_fn=determinize_fn,
        dets=dets,
        beam_width=beam_width,
        max_turn_depth=max_turn_depth,
    )
