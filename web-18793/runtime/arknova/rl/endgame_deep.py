"""Module 3: Deep Zero-Leak Exact-Terminal Endgame Minimax / Best-Response Solver.

Upgrades over legacy `endgame.py` (which won +35 Elo / +1.80 VP, t=+3.12 with 6 dets, depth=2, 0.45 critic):
1. Pure exact terminal scoring (`state.over == True` via fast batched GPU rollouts — ZERO noisy critic!).
2. Within-turn macro-beam expansion for our turn (`beam_width`, scored via exact `projected_final_vps`).
3. 2-Ply Opponent Best-Response / Soft-Minimax check (`opp_top_k` plausible opponent counter-actions
   with `p_opp >= opp_min_prob`), catching lethal opponent endgame swings (e.g. visible conservation
   projects or snapped animals) before triggering `end_by`.
4. Strict CRN pairing across all candidates + prior-calibrated paired-t override gate.
5. Strictly zero hidden-information leakage (all worlds determinized from `actor`'s public view).
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Sequence

from .. import engine as G
from ..state import clone
from . import encode, endgame, fast_rollout as FR


def _diverse_top_k(state, opts, probs: Sequence[float], k: int, min_prob: float = 0.05) -> list[int]:
    """Select top-k structurally distinct plausible actions (always includes argmax)."""
    ranked = sorted(range(len(opts)), key=lambda i: -probs[i])
    if not ranked:
        return []
    out = [ranked[0]]
    seen_sig = set()
    kind = state.stack[-1].kind if state.stack else ""
    if kind == "turn":
        def _sig(o):
            kk = o.key
            return (kk[0], kk[1]) if kk and len(kk) >= 2 else kk
    else:
        def _sig(o):
            kk = o.key
            return kk[:2] if kk and len(kk) >= 2 else kk
    seen_sig.add(_sig(opts[ranked[0]]))
    for idx in ranked[1:]:
        if len(out) >= k:
            break
        if probs[idx] < min_prob:
            continue
        s = _sig(opts[idx])
        if s not in seen_sig:
            seen_sig.add(s)
            out.append(idx)
    if len(out) < k:
        for idx in ranked[1:]:
            if len(out) >= k:
                break
            if probs[idx] >= min_prob and idx not in out:
                out.append(idx)
    return out


def _expand_my_turn_beam_batched(
    evaluator,
    states: list[Any],
    actor: int,
    *,
    beam_width: int = 3,
    max_substeps: int = 10,
    deadline: float | None = None,
) -> list[Any] | None:
    """Expand each state through the rest of `actor`'s current turn using batched policy + exact projected VP.

    Returns one best end-of-turn state per input root state, or `None` if `deadline` is exceeded.
    """
    n_roots = len(states)
    if n_roots == 0:
        return []
    init_turns = [sum(pl.turns_taken for pl in s.players) for s in states]
    beams: list[list[Any]] = [[s] for s in states]
    finished: list[list[Any]] = [[] for _ in range(n_roots)]

    for _ in range(max_substeps):
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        eval_meta = []  # (root_i, state, opts)
        for ri in range(n_roots):
            still = []
            for s in beams[ri]:
                opts = FR.advance_forced(s)
                if (
                    s.over
                    or not s.stack
                    or not opts
                    or s.stack[-1].player != actor
                    or sum(pl.turns_taken for pl in s.players) > init_turns[ri]
                ):
                    finished[ri].append(s)
                else:
                    eval_meta.append((ri, s, opts))
                    still.append(s)
            beams[ri] = []
        if not eval_meta:
            break
        probs_list, _ = evaluator.eval_states(
            [x[1] for x in eval_meta],
            [x[2] for x in eval_meta],
            need_value=False,
            privileged=False,
            max_chunk=512,
        )
        next_by_root: list[list[Any]] = [[] for _ in range(n_roots)]
        for (ri, s, opts), probs in zip(eval_meta, probs_list):
            top_idx = _diverse_top_k(s, opts, probs, beam_width, min_prob=0.02)
            for k_i, idx in enumerate(top_idx):
                ns = s if (len(top_idx) == 1 and k_i == 0) else clone(s, copy_rng=True)
                G.step_trusted(ns, opts[idx])
                FR.advance_forced(ns)
                next_by_root[ri].append(ns)
        for ri in range(n_roots):
            cand_s = next_by_root[ri]
            if len(cand_s) <= beam_width:
                beams[ri] = cand_s
            else:
                # Score purely by exact projected terminal VP (zero critic noise, super fast!)
                scored = [(endgame.exact_leaf_value(ns, actor, net_val=None), idx, ns) for idx, ns in enumerate(cand_s)]
                scored.sort(key=lambda x: x[0], reverse=True)
                beams[ri] = [x[2] for x in scored[:beam_width]]

    out = []
    for ri in range(n_roots):
        pool = finished[ri] + beams[ri]
        if not pool:
            out.append(states[ri])
        elif len(pool) == 1:
            out.append(pool[0])
        else:
            best_s = max(pool, key=lambda s: endgame.exact_leaf_value(s, actor, net_val=None))
            out.append(best_s)
    return out


def _rollout_states_to_terminal(
    evaluator,
    states: list[Any],
    actor: int,
    *,
    max_steps: int = 600,
    margin_weight: float = 0.08,
    margin_scale: float = 15.0,
    deadline: float | None = None,
) -> list[float] | None:
    """Batched greedy policy rollout of arbitrary states all the way to `state.over == True`."""
    obs_kw = evaluator.observe_kwargs(privileged=False)
    n = len(states)
    vals = [0.0] * n
    active = list(range(n))

    for _ in range(max_steps):
        if not active:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        step_ids, step_obs, step_opts = [], [], []
        for idx in active:
            w = states[idx]
            w_opts = FR.advance_forced(w)
            if w.over or not w.stack or not w_opts:
                vals[idx] = FR.terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
            else:
                step_ids.append(idx)
                step_opts.append(w_opts)
                step_obs.append(evaluator.encoder.observe(w, w_opts, **obs_kw))
        if not step_ids:
            active = []
            break
        collated = evaluator.encoder.collate(step_obs)
        actions = evaluator.eval_actions_collated(collated, temperature=0.0, max_chunk=512)
        for idx, w_opts, act_i in zip(step_ids, step_opts, actions.tolist()):
            G.step_trusted(states[idx], w_opts[act_i])
        active = step_ids

    for idx in active:
        w = states[idx]
        FR.advance_forced(w)
        vals[idx] = FR.terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
    return vals


def solve_endgame_deep(
    evaluator,
    state,
    options,
    probs: Sequence[float],
    cands: list[int],
    actor: int,
    greedy_ci: int,
    deadline: float,
    *,
    dets: int = 24,
    beam_width: int = 3,
    opp_top_k: int = 3,
    opp_min_prob: float = 0.06,
    opp_minimax_alpha: float = 0.70,
    margin_weight: float = 0.08,
    margin_scale: float = 15.0,
    override_z_scale: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[int, dict[int, dict[int, float]]]:
    """Deep Zero-Leak Exact-Terminal Endgame Solver with 2-Ply Opponent Best-Response.

    Runs in complete CRN micro-waves (e.g. 8 worlds per wave) checking `deadline` ONLY between
    waves so every candidate is evaluated on the exact same set of determinized worlds.
    Returns `(best_cand_idx, world_scores)`.
    """
    from .search_v2 import override_z_threshold, paired_stats

    if not cands:
        return greedy_ci, {}
    if len(cands) == 1:
        return cands[0], {}
    if greedy_ci not in cands:
        cands = [greedy_ci] + list(cands)

    local_rng = rng if rng is not None else random.Random(20261205)
    k = len(cands)
    # Choose wave size so batched GPU rollouts stay wide (~128-256 states) without overrunning deadline
    wave_target = 96 if (state.n >= 3 or int(getattr(evaluator, "ver", 17)) <= 16) else 160
    wave_worlds = max(4, min(dets, max(4, wave_target // max(1, k * max(1, opp_top_k)))))
    world_scores: dict[int, dict[int, float]] = {}

    done_w = 0
    last_wave_s = 0.0
    while done_w < dets:
        rem = deadline - time.perf_counter()
        if done_w > 0 and rem <= max(2.0, last_wave_s * 1.1):
            break
        if rem <= 0.05:
            break
        t_wave = time.perf_counter()
        w_cnt = min(wave_worlds, dets - done_w)
        wave_seeds = [local_rng.randrange(2**31) for _ in range(w_cnt)]

        # 1. Determinize shared CRN worlds & step each root candidate
        root_states = []
        root_meta = []  # (ws, ci)
        for ws in wave_seeds:
            base = FR.determinize_zero_leak(state, actor, random.Random(ws))
            for idx_c, ci in enumerate(cands):
                w = base if idx_c == k - 1 else clone(base, copy_rng=True)
                G.step_trusted(w, options[ci])
                FR.advance_forced(w)
                root_states.append(w)
                root_meta.append((ws, ci))

        # 2. Expand our remaining within-turn sub-decisions via exact-VP macro beam (deadline-checked!)
        if beam_width > 1:
            after_me = _expand_my_turn_beam_batched(
                evaluator, root_states, actor, beam_width=beam_width, deadline=deadline
            )
            if after_me is None:
                break
        else:
            after_me = root_states

        if time.perf_counter() >= deadline:
            break

        # 3. 2-Ply Opponent Best-Response branching on non-terminal opponent turns
        if opp_top_k > 1:
            opp_need_idx, opp_states, opp_opts = [], [], []
            for ri, w in enumerate(after_me):
                w_opts = FR.advance_forced(w)
                if not w.over and w.stack and w_opts and w.stack[-1].player != actor:
                    opp_need_idx.append(ri)
                    opp_states.append(w)
                    opp_opts.append(w_opts)
            opp_probs_map: dict[int, tuple[list[Any], list[float]]] = {}
            if opp_states:
                p_list, _ = evaluator.eval_states(
                    opp_states, opp_opts, need_value=False, privileged=False, max_chunk=512
                )
                for ri, w_opts, pr in zip(opp_need_idx, opp_opts, p_list):
                    opp_probs_map[ri] = (w_opts, pr)

            roll_states = []
            # Each root item maps to list of (roll_idx, is_opp_greedy)
            root_branches: list[list[tuple[int, bool]]] = [[] for _ in range(len(after_me))]
            for ri, w in enumerate(after_me):
                if ri in opp_probs_map:
                    w_opts, pr = opp_probs_map[ri]
                    opp_cands = _diverse_top_k(w, w_opts, pr, opp_top_k, min_prob=opp_min_prob)
                    for b_i, o_ci in enumerate(opp_cands):
                        bw = w if (len(opp_cands) == 1 and b_i == 0) else clone(w, copy_rng=True)
                        G.step_trusted(bw, w_opts[o_ci])
                        FR.advance_forced(bw)
                        root_branches[ri].append((len(roll_states), b_i == 0))
                        roll_states.append(bw)
                else:
                    root_branches[ri].append((len(roll_states), True))
                    roll_states.append(w)

            roll_vals = _rollout_states_to_terminal(
                evaluator,
                roll_states,
                actor,
                margin_weight=margin_weight,
                margin_scale=margin_scale,
                deadline=deadline,
            )
            if roll_vals is None:
                break

            # Aggregate opponent branches via soft-minimax: alpha * min(opp_cands) + (1 - alpha) * opp_greedy
            for ri, (ws, ci) in enumerate(root_meta):
                br = root_branches[ri]
                vals_b = [roll_vals[idx] for idx, _ in br]
                v_greedy = vals_b[0]
                v_worst = min(vals_b)
                v_agg = opp_minimax_alpha * v_worst + (1.0 - opp_minimax_alpha) * v_greedy
                world_scores.setdefault(ws, {})[ci] = v_agg
        else:
            roll_vals = _rollout_states_to_terminal(
                evaluator,
                after_me,
                actor,
                margin_weight=margin_weight,
                margin_scale=margin_scale,
                deadline=deadline,
            )
            if roll_vals is None:
                break
            for (ws, ci), v in zip(root_meta, roll_vals):
                world_scores.setdefault(ws, {})[ci] = v

        last_wave_s = time.perf_counter() - t_wave
        done_w += w_cnt

    if not world_scores:
        return greedy_ci, world_scores

    shared = [d for d in world_scores.values() if all(ci in d for ci in cands)]
    if not shared:
        return greedy_ci, world_scores
    means = {ci: sum(d[ci] for d in shared) / len(shared) for ci in cands}
    best_ci = max(cands, key=lambda ci: means[ci])
    if best_ci == greedy_ci:
        return greedy_ci, world_scores

    mean_diff, _se, n_sh, t_stat = paired_stats(best_ci, greedy_ci, world_scores)
    # Endgame uses exact terminal scoring, so allow slightly lower gate (0.75x) than noisy midgame
    z_req = override_z_threshold(probs[greedy_ci], override_z_scale * 0.75)
    if n_sh >= 4 and mean_diff > 0.0 and t_stat >= z_req:
        return best_ci, world_scores
    return greedy_ci, world_scores
