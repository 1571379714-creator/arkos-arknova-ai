"""Module 2+: Full-Game CRN Policy Rollout + Sequential Halving + Confidence Gate + Diversity Bot.

Built on top of `fast_rollout.py` (`need_value=False`, bf16 RX 9070, 8-worker persistent pool).
Strictly enforces:
- Zero hidden-information leakage (all search worlds pass through `determinize_zero_leak`)
- Exact CRN pairing across competing candidates (paired t-stat early stop & confidence override gate)
- Hard per-move wall-clock ceiling (`max_move_time <= 30.0s`)
- Clean modular hooks for Module 3 (Deep Endgame Minimax), Module 4 (Ensemble Proposals), and
  Module 5 (Calibrated HL-Gauss Value / Hybrid Truncated Search).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
import select
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .. import engine as G
from . import calibrated_value as CV, encode, endgame, endgame_deep as ED, fast_rollout as FR, match as MATCH


# Building kinds systematically under-explored by pure self-play PPO on Map 0
_RARE_BUILD_SIGS = frozenset({
    ("build", "enclosure", 5),
    ("build", "aviary", None),
    ("build", "reptile_house", None),
    ("build", "large_aquarium", None),
    ("build", "enclosure", 4),
    ("build", "petting_zoo", None),
    ("build", "small_aquarium", None),
})


def _build_sig(opt) -> tuple:
    k = opt.key
    if len(k) >= 3 and k[0] in ("build", "engineer", "build_extra") and k[1] == "enclosure":
        return ("build", "enclosure", int(k[2]))
    if len(k) >= 2 and k[0] in ("build", "engineer", "build_extra"):
        return ("build", k[1], None)
    return (k[0],) if k else ("?",)


def select_candidates_v2(
    state,
    options,
    probs: Sequence[float],
    *,
    diversity: bool = True,
    max_turn_cands: int = 8,
    max_build_cands: int = 8,
    max_setup_cands: int = 12,
    max_sub_cands: int = 6,
    extra_cands: Sequence[int] = (),
) -> tuple[list[int], str, bool]:
    """Select root candidates and classify decision mode.

    Returns `(cand_indices, mode, has_rare_diversity)` where:
    - `mode` in `{"fast", "setup", "upgrade", "build", "turn", "sub"}`
    - `has_rare_diversity` is True when a rare high-value building/upgrade was injected.
    """
    n_opts = len(options)
    if n_opts <= 1 or not state.stack:
        return [0] if n_opts == 1 else [], "fast", False

    kind = state.stack[-1].kind
    ranked = sorted(range(n_opts), key=lambda i: -probs[i])
    cands: list[int] = []
    seen: set[int] = set()
    has_rare = False

    def _add(idx: int):
        if 0 <= idx < n_opts and idx not in seen:
            seen.add(idx)
            cands.append(idx)

    # Always include greedy top-1 first
    _add(ranked[0])

    if kind in ("setup_keep", "action_draft"):
        for i in ranked[:min(max_setup_cands, n_opts)]:
            _add(i)
        for i in extra_cands:
            if len(cands) < max_setup_cands + 4:
                _add(i)
        return cands, "setup", False

    if kind in ("upgrade", "upgrade_or_worker"):
        if diversity:
            for i in ranked:
                _add(i)
            has_rare = len(cands) > 1
        else:
            for i in ranked[:min(4, n_opts)]:
                if probs[i] >= 0.01 or len(cands) < 2:
                    _add(i)
        for i in extra_cands:
            _add(i)
        return cands, ("fast" if len(cands) <= 1 else "upgrade"), has_rare

    if kind == "act_build":
        if diversity:
            best_by_sig: dict[tuple, int] = {}
            second_for_top_sig: int | None = None
            top_sig = _build_sig(options[ranked[0]])
            for i in ranked:
                sig = _build_sig(options[i])
                if sig not in best_by_sig:
                    best_by_sig[sig] = i
                elif sig == top_sig and second_for_top_sig is None:
                    second_for_top_sig = i
            # First add top-probability building kinds, then ensure rare high-value builds are included.
            rare_idxs = []
            for sig, idx in best_by_sig.items():
                if sig in _RARE_BUILD_SIGS:
                    rare_idxs.append(idx)
                    if probs[idx] < 0.15:
                        has_rare = True
            for idx in best_by_sig.values():
                if len(cands) >= max_build_cands - min(2, len(rare_idxs)):
                    break
                _add(idx)
            for idx in rare_idxs:
                if len(cands) < max_build_cands:
                    _add(idx)
            if second_for_top_sig is not None and len(cands) < max_build_cands:
                _add(second_for_top_sig)
        else:
            for i in ranked[:min(max_build_cands, n_opts)]:
                if probs[i] >= 0.015 or len(cands) < 2:
                    _add(i)
        for i in extra_cands:
            if len(cands) < max_build_cands + 2:
                _add(i)
        return cands, ("fast" if len(cands) <= 1 else "build"), has_rare

    if kind == "turn":
        if diversity:
            best_by_act: dict[tuple, int] = {}
            for i in ranked:
                k = options[i].key
                sig = (k[0], k[1]) if k and k[0] in ("act", "xtoken") and len(k) >= 2 else ((k[0],) if k else ("?",))
                best_by_act.setdefault(sig, i)
            for idx in best_by_act.values():
                if len(cands) < max_turn_cands:
                    _add(idx)
            for i in ranked:
                if len(cands) >= max_turn_cands:
                    break
                if probs[i] >= 0.02:
                    _add(i)
        else:
            for i in ranked[:min(max_turn_cands, n_opts)]:
                if probs[i] >= 0.015 or len(cands) < 2:
                    _add(i)
        for i in extra_cands:
            if len(cands) < max_turn_cands + 2:
                _add(i)
        return cands, ("fast" if len(cands) <= 1 else "turn"), False

    # Sub-decisions (act_animals, act_association, act_sponsors, act_cards, snap, discard, etc.)
    if diversity and kind in ("act_animals", "act_association", "act_sponsors", "act_cards", "snap", "support_project", "release"):
        by_obj: dict[tuple, int] = {}
        for i in ranked:
            k = options[i].key
            sig = k[:2] if len(k) >= 2 else k
            by_obj.setdefault(sig, i)
        for idx in by_obj.values():
            if len(cands) < max_sub_cands:
                _add(idx)
    for i in ranked:
        if len(cands) >= max_sub_cands:
            break
        if probs[i] >= 0.02 or len(cands) < 2:
            _add(i)
    for i in extra_cands:
        if len(cands) < max_sub_cands + 2:
            _add(i)
    return cands, ("fast" if len(cands) <= 1 else "sub"), False


def paired_stats(a: int, b: int, world_scores: dict[int, dict[int, float]]) -> tuple[float, float, int, float]:
    """Paired CRN comparison of candidate `a` minus candidate `b` over all shared worlds.

    Returns `(mean_diff, se, n_shared, t_stat)`.
    """
    diffs = [d[a] - d[b] for d in world_scores.values() if a in d and b in d]
    n = len(diffs)
    if n == 0:
        return 0.0, 1e9, 0, 0.0
    mean = sum(diffs) / n
    if n == 1:
        return mean, 1e9, 1, 0.0
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(max(var, 0.0) / n)
    if se <= 1e-12:
        t_stat = 1e6 if mean > 1e-12 else (-1e6 if mean < -1e-12 else 0.0)
    else:
        t_stat = mean / se
    return mean, se, n, t_stat


def override_z_threshold(greedy_prob: float, scale: float = 1.0) -> float:
    """Prior-calibrated paired z-score required to override the neural policy's greedy move."""
    if scale <= 0.0:
        return 0.0
    if greedy_prob < 0.55:
        base = 0.50
    elif greedy_prob < 0.80:
        base = 1.00
    elif greedy_prob < 0.92:
        base = 1.50
    else:
        base = 2.00
    return base * float(scale)


@dataclass
class SearchV2Config:
    """Configuration for `SearchV2Bot` (supports time-budgeted real play AND fixed-world ablation)."""

    # Wall-clock budgets (strictly capped <= 30.0s per move)
    max_move_time: float = 28.0
    setup_time: float = 25.0
    upgrade_time: float = 20.0
    endgame_time: float = 22.0
    turn_time: float = 12.0
    build_time: float = 10.0
    sub_time: float = 5.0

    # Optional fixed total rollout-game budget per searched move (when > 0, ideal for deterministic ablations!)
    # Example: fixed_game_budget=192 means ~192 total full-game rollouts distributed across SH rounds (~2-4s real-time).
    fixed_game_budget: int = 0
    setup_game_mult: float = 2.0
    upgrade_game_mult: float = 1.5
    endgame_game_mult: float = 1.5
    sub_game_mult: float = 0.6

    # Confidence skip thresholds (skip search when neural policy is overwhelmingly confident)
    turn_conf_skip: float = 0.96
    build_conf_skip: float = 0.95
    sub_conf_skip: float = 0.90
    override_rare_build_skip: bool = True  # Still search act_build if a rare 5-hex build is legal & diversity=True

    # Candidate diversity & Sequential Halving settings
    diversity: bool = True
    min_worlds_r1: int = 12
    max_worlds_total: int = 512
    early_stop_worlds: int = 24
    early_stop_z: float = 2.6
    override_z_scale: float = 1.0
    margin_weight: float = 0.08
    margin_scale: float = 15.0
    rollout_temperature: float = 0.0
    rollout_max_turns: int | None = None  # None = full-game rollout to state.over!

    # Endgame solver integration (Module 3)
    use_endgame_solver: bool = True
    endgame_only: bool = False  # If True, fast-path midgame/setup/upgrade and search ONLY in endgame!
    endgame_mode: str = "legacy"  # "legacy" | "deep_minimax" | "rollout_only"
    endgame_vp_thresh: int = -18
    endgame_dets: int = 24
    endgame_beam_width: int = 3
    endgame_opp_top_k: int = 3
    endgame_turn_depth: int = 2

    # Module 4: optional secondary proposal model(s)
    proposal_top_k: int = 3


class SearchV2Bot:
    """High-throughput zero-leak CRN Full-Game Rollout + Sequential Halving Bot."""

    def __init__(
        self,
        evaluator: FR.FastPolicyEvaluator,
        rollout_engine: FR.LocalRolloutEngine | FR.PoolRolloutEngine,
        config: SearchV2Config | None = None,
        *,
        seed: int = 20261205,
        proposal_evaluators: Sequence[Any] = (),
    ):
        self.evaluator = evaluator
        self.engine = rollout_engine
        self.cfg = config or SearchV2Config()
        self.rng = random.Random(seed)
        self.proposal_evaluators = list(proposal_evaluators)
        self._world_seed_seq = seed * 100003 + 17
        self.stats = {
            "calls": 0,
            "searched": 0,
            "overrides": 0,
            "overrides_high_conf": 0,
            "gate_blocked": 0,
            "early_stops": 0,
            "total_rollout_games": 0,
            "modes": Counter(),
            "latencies": [],
            "max_latency": 0.0,
        }

    def _next_seeds(self, count: int) -> list[int]:
        base = self._world_seed_seq
        self._world_seed_seq += count
        return [base + i for i in range(count)]

    def _move_budget(self, mode: str, frame_kind: str = "") -> tuple[float, int]:
        """Return `(time_budget_s, game_budget_cap)` for the current decision mode."""
        cfg = self.cfg
        if cfg.fixed_game_budget > 0:
            # In fixed-game ablation mode, use max_move_time only as safety ceiling so waves aren't mid-aborted.
            if frame_kind == "action_draft":
                mult = 1.0
            else:
                m_map = {
                    "setup": cfg.setup_game_mult,
                    "upgrade": cfg.upgrade_game_mult,
                    "endgame": cfg.endgame_game_mult,
                    "turn": 1.0,
                    "build": 1.0,
                    "sub": cfg.sub_game_mult,
                }
                mult = m_map.get(mode, 1.0)
            g_lim = max(16, int(round(cfg.fixed_game_budget * mult)))
            return float(cfg.max_move_time), g_lim
        t_map = {
            "setup": cfg.setup_time if frame_kind != "action_draft" else min(12.0, cfg.setup_time),
            "upgrade": cfg.upgrade_time,
            "endgame": cfg.endgame_time,
            "turn": cfg.turn_time,
            "build": cfg.build_time,
            "sub": cfg.sub_time,
        }
        t_lim = min(float(cfg.max_move_time), float(t_map.get(mode, cfg.sub_time)))
        return t_lim, 0

    def _extra_proposals(self, state, options, greedy_ci: int) -> tuple[list[int], bool]:
        """Query auxiliary proposal models; returns `(extra_cand_indices, top1_disagreed)`."""
        if not self.proposal_evaluators:
            return [], False
        extras = []
        disagreed = False
        k = max(1, int(self.cfg.proposal_top_k))
        for pev in self.proposal_evaluators:
            p, _ = pev.eval_single(state, options, need_value=False)
            ranked = sorted(range(len(options)), key=lambda i: -p[i])
            if ranked and ranked[0] != greedy_ci and p[ranked[0]] >= 0.20:
                disagreed = True
            for idx in ranked[:k]:
                if p[idx] >= 0.10 and idx != greedy_ci and idx not in extras:
                    extras.append(idx)
        return extras, disagreed

    def _sequential_halving(
        self,
        state,
        options,
        probs: Sequence[float],
        cands: list[int],
        actor: int,
        greedy_ci: int,
        deadline: float,
        game_budget: int,
    ) -> tuple[int, dict[int, dict[int, float]]]:
        """Run Sequential Halving over CRN full-game rollouts with paired-t early stop & override gate."""
        cfg = self.cfg
        alive = list(cands)
        world_scores: dict[int, dict[int, float]] = {}
        games_used = 0

        # Compact halving schedule so each wave stays wide (B >= 64..384) and avoids tiny ROCm batches:
        # K <= 3 -> 1 round (all K share every world); 4 <= K <= 8 -> 2 rounds (K -> 2/3); K >= 9 -> 3 rounds.
        if len(alive) <= 3:
            n_rounds = 1
        elif len(alive) <= 8 or (0 < game_budget <= 160):
            n_rounds = 2
        else:
            n_rounds = 3
        now = time.perf_counter()

        for r in range(n_rounds):
            now = time.perf_counter()
            if now >= deadline:
                break
            k = len(alive)
            if k <= 1:
                break

            is_last_round = (r == n_rounds - 1) or (k == 2)
            if game_budget > 0:
                rem_games = max(0, game_budget - games_used)
                if rem_games < k:
                    break
                rem_rounds = max(1, n_rounds - r)
                round_games = rem_games if is_last_round else max(k * min(cfg.min_worlds_r1, max(4, rem_games // (2 * k))), rem_games // rem_rounds)
                target_worlds = max(4, min(cfg.max_worlds_total, round_games // k))
                round_deadline = deadline
            else:
                # Time-budgeted real play: allocate equal time slice per halving round; run in CRN micro-waves
                rem_time = max(0.05, deadline - now)
                rem_rounds = max(1, n_rounds - r)
                round_time = rem_time if is_last_round else (rem_time / rem_rounds)
                round_deadline = min(deadline, now + round_time)
                target_worlds = cfg.max_worlds_total

            # Run CRN waves sized for fat GPU batches while guaranteeing each wave completes cleanly inside deadline
            # (v16 dense 20M and 3p/4p games have ~2-4x longer rollouts per game than v17 2p).
            target_b = int(getattr(self.engine, "target_batch", 384))
            ev_ver = int(getattr(self.evaluator, "ver", 17))
            if ev_ver <= 16:
                wave_cap = 64 if state.n >= 4 else (96 if state.n == 3 else 128)
                target_b = min(target_b, wave_cap)
            elif state.n >= 3:
                target_b = min(target_b, 192 if state.n == 3 else 128)
            min_w_floor = 8 if (ev_ver <= 16 or state.n >= 3) else 16
            wave_size = min(target_worlds, max(cfg.min_worlds_r1, max(min_w_floor, target_b // k)))
            worlds_this_round = 0
            early_stopped = False
            last_wave_g_per_s = 0.0

            while worlds_this_round < target_worlds:
                rem_t = round_deadline - time.perf_counter()
                if rem_t <= (1.2 if (game_budget <= 0 and worlds_this_round > 0) else 0.05):
                    break
                if game_budget > 0 and games_used >= game_budget:
                    break
                w_ask = min(wave_size, target_worlds - worlds_this_round)
                if game_budget <= 0 and last_wave_g_per_s > 0.0 and worlds_this_round > 0:
                    # Fit next wave comfortably inside remaining round_deadline so we never abort a wave mid-flight
                    max_fit_w = int((rem_t * 0.80 * last_wave_g_per_s) // k)
                    if max_fit_w < 4:
                        break
                    w_ask = min(w_ask, max_fit_w)
                if game_budget > 0:
                    w_ask = min(w_ask, max(1, (game_budget - games_used) // k))
                if w_ask <= 0:
                    break
                seeds = self._next_seeds(w_ask)
                t_wv = time.perf_counter()
                wave_res = self.engine.rollout_crn_worlds(
                    state,
                    options,
                    alive,
                    seeds,
                    actor,
                    max_turns=cfg.rollout_max_turns,
                    temperature=cfg.rollout_temperature,
                    margin_weight=cfg.margin_weight,
                    margin_scale=cfg.margin_scale,
                    deadline=round_deadline if worlds_this_round > 0 else deadline,
                    worlds_per_wave=w_ask,
                )
                if not wave_res:
                    break
                dt_wv = max(1e-3, time.perf_counter() - t_wv)
                world_scores.update(wave_res)
                done_w = len(wave_res)
                last_wave_g_per_s = (done_w * k) / dt_wv
                worlds_this_round += done_w
                games_used += done_w * k
                self.stats["total_rollout_games"] += done_w * k

                # Check statistical early-stop once enough shared CRN worlds accumulated
                if k >= 2:
                    shared_all = [d for d in world_scores.values() if all(ci in d for ci in alive)]
                    if len(shared_all) >= cfg.early_stop_worlds:
                        means = {ci: sum(d[ci] for d in shared_all) / len(shared_all) for ci in alive}
                        ranked_now = sorted(alive, key=lambda ci: means[ci], reverse=True)
                        top1, top2 = ranked_now[0], ranked_now[1]
                        _, _, n_sh, t12 = paired_stats(top1, top2, world_scores)
                        if n_sh >= cfg.early_stop_worlds and t12 >= cfg.early_stop_z:
                            if top1 == greedy_ci:
                                early_stopped = True
                                break
                            _, _, n_g, t_g = paired_stats(top1, greedy_ci, world_scores)
                            z_req = override_z_threshold(probs[greedy_ci], cfg.override_z_scale)
                            if n_g >= cfg.early_stop_worlds and t_g >= max(z_req, cfg.early_stop_z):
                                early_stopped = True
                                break

            if early_stopped:
                self.stats["early_stops"] += 1
                break

            if is_last_round or len(alive) <= 2:
                break

            # Rank alive candidates over ALL worlds shared by the entire alive cohort (pure CRN!)
            shared_cohort = [d for d in world_scores.values() if all(ci in d for ci in alive)]
            if not shared_cohort:
                break
            means = {ci: sum(d[ci] for d in shared_cohort) / len(shared_cohort) for ci in alive}
            ranked = sorted(alive, key=lambda ci: means[ci], reverse=True)
            rem_rounds_after = n_rounds - 1 - r
            keep = 2 if rem_rounds_after == 1 else max(2, min(4, (len(alive) + 1) // 2))
            next_alive = ranked[:keep]
            # Protect greedy_ci through Round 1 so it always gets paired against the eventual winner
            if r == 0 and greedy_ci in alive and greedy_ci not in next_alive:
                next_alive[-1] = greedy_ci
            alive = next_alive

        # Final selection over surviving candidates using shared CRN worlds + confidence gate
        shared_final = [d for d in world_scores.values() if all(ci in d for ci in alive)]
        if not shared_final:
            return greedy_ci, world_scores
        means = {ci: sum(d[ci] for d in shared_final) / len(shared_final) for ci in alive}
        best_ci = max(alive, key=lambda ci: means[ci])
        if best_ci == greedy_ci:
            return greedy_ci, world_scores

        mean_diff, _se, n_sh, t_stat = paired_stats(best_ci, greedy_ci, world_scores)
        z_req = override_z_threshold(probs[greedy_ci], cfg.override_z_scale)
        if n_sh >= 4 and mean_diff > 0.0 and t_stat >= z_req:
            return best_ci, world_scores
        self.stats["gate_blocked"] += 1
        return greedy_ci, world_scores

    def choose_with_info(self, state, rng=None) -> tuple[Any, dict[str, Any]]:
        t0 = time.perf_counter()
        options = G.legal_options(state)
        self.stats["calls"] += 1
        if len(options) <= 1 or not state.stack:
            self.stats["modes"]["fast"] += 1
            dt = time.perf_counter() - t0
            self.stats["latencies"].append(("fast", dt))
            return options[0], {"mode": "fast", "dt": dt}

        probs, _ = self.evaluator.eval_single(state, options, need_value=False)
        greedy_ci = max(range(len(options)), key=probs.__getitem__)
        p_top1 = probs[greedy_ci]
        actor = state.stack[-1].player
        cfg = self.cfg

        use_endgame = bool(
            cfg.use_endgame_solver
            and cfg.endgame_mode != "rollout_only"
            and endgame.is_endgame(state, vp_thresh=cfg.endgame_vp_thresh)
        )

        extras, prop_disagreed = self._extra_proposals(state, options, greedy_ci)
        cands, mode, has_rare = select_candidates_v2(
            state,
            options,
            probs,
            diversity=cfg.diversity,
            extra_cands=extras,
        )

        # Confidence fast-path skipping
        skip = False
        if mode == "fast" or len(cands) <= 1:
            skip = True
        elif cfg.endgame_only and not use_endgame:
            skip = True
        elif not use_endgame:
            if mode == "turn" and p_top1 >= cfg.turn_conf_skip and not prop_disagreed:
                skip = True
            elif mode == "build":
                if p_top1 >= cfg.build_conf_skip and not (cfg.override_rare_build_skip and has_rare) and not prop_disagreed:
                    skip = True
            elif mode == "sub" and p_top1 >= cfg.sub_conf_skip and not prop_disagreed:
                skip = True

        if skip:
            self.stats["modes"]["fast"] += 1
            dt = time.perf_counter() - t0
            self.stats["latencies"].append(("fast", dt))
            return options[greedy_ci], {"mode": "fast", "dt": dt}

        active_mode = "endgame" if use_endgame else mode
        self.stats["searched"] += 1
        self.stats["modes"][active_mode] += 1
        t_lim, g_lim = self._move_budget(active_mode, frame_kind=state.stack[-1].kind)
        deadline = t0 + t_lim

        if use_endgame and cfg.endgame_mode == "deep_minimax":
            best_ci, world_scores = ED.solve_endgame_deep(
                self.evaluator,
                state,
                options,
                probs,
                cands[:min(10, len(cands))],
                actor,
                greedy_ci,
                deadline,
                dets=cfg.endgame_dets,
                beam_width=cfg.endgame_beam_width,
                opp_top_k=cfg.endgame_opp_top_k,
                margin_weight=cfg.margin_weight,
                margin_scale=cfg.margin_scale,
                override_z_scale=cfg.override_z_scale,
                rng=self.rng,
            )
        elif use_endgame and cfg.endgame_mode == "legacy":
            # Fast GPU-accelerated version of validated EndgameOnly solver
            q_final = endgame.solve_endgame_fast(
                self.evaluator,
                state,
                options,
                probs,
                cands[:min(10, len(cands))],
                actor,
                deadline,
                determinize_fn=FR.determinize_zero_leak,
                dets=cfg.endgame_dets,
                beam_width=cfg.endgame_beam_width,
                max_turn_depth=cfg.endgame_turn_depth,
                rng=self.rng,
            )
            pool = list(q_final.keys())
            best_ci = max(pool, key=lambda ci: q_final[ci] + 0.004 * math.log(max(probs[ci], 0.02))) if pool else greedy_ci
            world_scores = {}
        else:
            best_ci, world_scores = self._sequential_halving(
                state, options, probs, cands, actor, greedy_ci, deadline, g_lim
            )

        if best_ci != greedy_ci:
            self.stats["overrides"] += 1
            if p_top1 >= 0.90:
                self.stats["overrides_high_conf"] += 1
        dt = time.perf_counter() - t0
        self.stats["max_latency"] = max(self.stats["max_latency"], dt)
        self.stats["latencies"].append((active_mode, dt))
        return options[best_ci], {
            "mode": active_mode,
            "dt": dt,
            "n_cands": len(cands),
            "n_worlds": len(world_scores),
            "overrode": best_ci != greedy_ci,
        }

    def choose(self, state, rng=None):
        opt, _ = self.choose_with_info(state, rng)
        return opt


# ---- Central GPU Inference Server + Remote Evaluator (for 8-way parallel N=100 evaluation) ----

def _gpu_server_main(
    pipes,
    checkpoint_specs: Sequence[dict[str, Any]],
    device: str,
    max_chunk: int,
):
    """Single GPU process serving multiple parallel evaluation game workers with batch coalescing."""
    evaluators: dict[str, FR.FastPolicyEvaluator] = {}
    for spec in checkpoint_specs:
        name = spec["name"]
        cal_fn = None
        if spec.get("calibrated_value_ckpt"):
            cal_net = CV.CalibratedHLGaussValueNet.load_checkpoint(spec["calibrated_value_ckpt"], device=device)
            cal_fn = cal_net
        evaluators[name] = FR.FastPolicyEvaluator(
            spec["checkpoint"],
            device=device,
            extra_checkpoints=spec.get("extra_checkpoints", ()),
            primary_weight=spec.get("primary_weight", 1.0),
            calibrated_value_fn=cal_fn,
        )

    open_pipes = list(pipes)
    while open_pipes:
        try:
            ready, _, _ = select.select(open_pipes, [], [], 0.05)
        except (ValueError, OSError):
            break
        if not ready:
            continue
        # Lockstep coalescing window (up to 8ms) so concurrent eval workers merge into fat B>=256 GPU forwards
        if len(ready) < len(open_pipes):
            t_coal = time.perf_counter() + 0.008
            ready_set = set(ready)
            while len(ready_set) < len(open_pipes):
                rem = t_coal - time.perf_counter()
                if rem <= 0:
                    break
                more, _, _ = select.select([p for p in open_pipes if p not in ready_set], [], [], rem)
                if not more:
                    break
                ready_set.update(more)
            ready = list(ready_set)

        # Collect all immediately available requests across workers and coalesce identical `(model, op)` batches!
        act_groups: dict[tuple[str, float], list[tuple[Any, dict[str, np.ndarray]]]] = {}
        state_reqs = []
        val_groups: dict[str, list[tuple[Any, dict[str, np.ndarray]]]] = {}

        for p in ready:
            try:
                msg = p.recv()
            except EOFError:
                open_pipes.remove(p)
                continue
            if msg is None:
                open_pipes.remove(p)
                p.close()
                continue
            op = msg[0]
            if op == "actions":
                _, model_name, collated, temp = msg
                act_groups.setdefault((model_name, float(temp)), []).append((p, collated))
            elif op == "probs":
                state_reqs.append((p, msg[1], msg[2], msg[3], msg[4]))
            elif op == "values":
                _, model_name, collated = msg
                val_groups.setdefault(model_name, []).append((p, collated))

        # Coalesced policy-only action batches (the 98% hot path!)
        for (model_name, temp), items in act_groups.items():
            ev = evaluators[model_name]
            merged = FR.concat_collated([b for _, b in items])
            actions = ev.eval_actions_collated(merged, temperature=temp, max_chunk=max_chunk)
            off = 0
            for p, b in items:
                cnt = int(len(b["counts"]))
                p.send(actions[off:off + cnt])
                off += cnt

        # Coalesced value batches
        for model_name, items in val_groups.items():
            ev = evaluators[model_name]
            merged = FR.concat_collated([b for _, b in items])
            vals = ev.eval_values_collated(merged, max_chunk=max_chunk)
            off = 0
            for p, b in items:
                cnt = int(len(b["counts"]))
                p.send(vals[off:off + cnt])
                off += cnt

        # Coalesced full probability + optional value requests
        if state_reqs:
            import torch
            from . import model as M
            prob_groups: dict[tuple[str, bool, bool], list[tuple[Any, dict[str, np.ndarray]]]] = {}
            for p, model_name, collated, need_value, priv in state_reqs:
                prob_groups.setdefault((model_name, bool(need_value), bool(priv)), []).append((p, collated))
            for (model_name, need_value, _priv), items in prob_groups.items():
                ev = evaluators[model_name]
                merged = FR.concat_collated([b for _, b in items])
                batch = ev._to_device_batch(merged, need_value=need_value)
                n_tot = int(len(merged["counts"]))
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=ev.use_bf16):
                    logits, owner, values = ev._forward_logits(batch, need_value=need_value)
                    logp = M.log_probabilities(logits.float(), owner, n_tot)
                    probs_cpu = logp.exp().cpu().tolist()
                if need_value and values is not None:
                    v_cpu = values.float().cpu()
                    vals_all = v_cpu.tolist() if (v_cpu.ndim == 2 and v_cpu.shape[1] > 1) else v_cpu.reshape(-1).tolist()
                else:
                    vals_all = [0.0] * n_tot
                dec_off = 0
                opt_off = 0
                for p, b in items:
                    cnts = b["counts"].tolist()
                    n_b = len(cnts)
                    probs_out = []
                    for c in cnts:
                        probs_out.append(probs_cpu[opt_off:opt_off + c])
                        opt_off += c
                    p.send((probs_out, vals_all[dec_off:dec_off + n_b]))
                    dec_off += n_b


class RemotePolicyEvaluator:
    """Drop-in `FastPolicyEvaluator` client talking to `_gpu_server_main` over a multiprocessing Pipe."""

    def __init__(self, conn, model_name: str, obs_meta: dict[str, Any]):
        self.conn = conn
        self.model_name = model_name
        self.ver = int(obs_meta.get("ver", encode.VERSION))
        self.encoder = MATCH.VERSIONS.get(self.ver, (encode, None))[0]
        self.use_la = bool(obs_meta.get("use_la", False))
        self.use_cmap = bool(obs_meta.get("use_cmap", True))
        self.use_priv = bool(obs_meta.get("use_priv", True))
        self.max_seats = int(obs_meta.get("max_seats", 2))
        self.compact_maps = bool(obs_meta.get("compact_maps", True))
        self.compact_option_cells = bool(obs_meta.get("compact_option_cells", True))
        self.omit_option_effects = bool(obs_meta.get("omit_option_effects", True))
        self.calibrated_value_fn = obs_meta.get("has_calibrated_value", False) or None

    def observe_kwargs(self, privileged: bool = False, n_seats: int = 2) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "lookahead": self.use_la,
            "privileged": bool(privileged and self.use_priv and n_seats <= 2),
        }
        if self.compact_maps:
            kw["compact_maps"] = True
        if self.ver >= 17:
            kw["max_seats"] = self.max_seats
            if self.compact_option_cells:
                kw["compact_option_cells"] = True
            if self.omit_option_effects:
                kw["omit_option_effects"] = True
        return kw

    def eval_actions_collated(
        self,
        collated: dict[str, np.ndarray],
        *,
        temperature: float = 0.0,
        max_chunk: int = 512,
    ) -> np.ndarray:
        if len(collated["counts"]) == 0:
            return np.empty(0, dtype=np.int64)
        self.conn.send(("actions", self.model_name, collated, float(temperature)))
        return self.conn.recv()

    def eval_values_collated(self, collated: dict[str, np.ndarray], max_chunk: int = 512) -> np.ndarray:
        if len(collated["counts"]) == 0:
            return np.empty(0, dtype=np.float32)
        self.conn.send(("values", self.model_name, collated))
        return self.conn.recv()

    def eval_states(
        self,
        states: Sequence[Any],
        opts_list: Sequence[Sequence[Any]],
        *,
        need_value: bool = False,
        privileged: bool = False,
        max_chunk: int = 256,
    ) -> tuple[list[list[float]], list[float]]:
        if not states:
            return [], []
        n_seats = max((st.n for st in states), default=2)
        obs_kw = self.observe_kwargs(privileged=privileged, n_seats=n_seats)
        obs = [self.encoder.observe(st, opts, **obs_kw) for st, opts in zip(states, opts_list)]
        collated = self.encoder.collate(obs)
        self.conn.send(("probs", self.model_name, collated, bool(need_value), bool(obs_kw["privileged"])))
        return self.conn.recv()

    def eval_single(self, state, options, *, need_value: bool = True) -> tuple[list[float], float]:
        probs_list, vals = self.eval_states([state], [options], need_value=need_value, privileged=False)
        return probs_list[0], float(vals[0])


def preset_search_v2_config(preset: str = "strong_30s") -> SearchV2Config:
    """Return empirically validated production presets for `U286MSearchBot`."""
    if preset == "endgame_only":
        # Pure Module 3 Deep Zero-Leak Endgame Minimax: N=100 verified +70.4 Elo / +7.18 VP (t=+6.73)
        return SearchV2Config(
            max_move_time=12.0,
            endgame_only=True,
            use_endgame_solver=True,
            endgame_mode="deep_minimax",
            endgame_vp_thresh=-24,
            endgame_dets=16,
            endgame_beam_width=3,
            endgame_opp_top_k=3,
            override_z_scale=1.0,
        )
    if preset == "fast":
        # Module 2+3 (~1.5-2s/move): N=100 verified 76.5% / +205.0 Elo / +13.63 VP (t=+8.73)
        return SearchV2Config(
            max_move_time=14.0,
            fixed_game_budget=64,
            diversity=True,
            override_z_scale=1.0,
            endgame_mode="deep_minimax",
            endgame_vp_thresh=-24,
            endgame_dets=16,
            endgame_beam_width=3,
            endgame_opp_top_k=3,
            turn_conf_skip=0.85,
            build_conf_skip=0.85,
            sub_conf_skip=0.55,
        )
    if preset == "balanced":
        # Wall-clock <=15s/move with deeper CRN rollouts and 32-world endgame minimax
        return SearchV2Config(
            max_move_time=14.0,
            setup_time=12.0,
            upgrade_time=10.0,
            endgame_time=10.0,
            turn_time=6.0,
            build_time=5.0,
            sub_time=3.0,
            fixed_game_budget=0,
            diversity=True,
            override_z_scale=1.0,
            early_stop_worlds=32,
            early_stop_z=2.6,
            endgame_mode="deep_minimax",
            endgame_vp_thresh=-24,
            endgame_dets=32,
            endgame_beam_width=3,
            endgame_opp_top_k=3,
            turn_conf_skip=0.88,
            build_conf_skip=0.88,
            sub_conf_skip=0.55,
        )
    if preset == "strong_30s":
        # Maximum practical strength within strict <= 30.0s per-move hard cap
        return SearchV2Config(
            max_move_time=25.0,
            setup_time=22.0,
            upgrade_time=18.0,
            endgame_time=18.0,
            turn_time=14.0,
            build_time=12.0,
            sub_time=5.0,
            fixed_game_budget=0,
            diversity=True,
            override_z_scale=1.0,
            early_stop_worlds=40,
            early_stop_z=2.6,
            max_worlds_total=512,
            endgame_mode="deep_minimax",
            endgame_vp_thresh=-24,
            endgame_dets=40,
            endgame_beam_width=4,
            endgame_opp_top_k=3,
            turn_conf_skip=0.90,
            build_conf_skip=0.90,
            sub_conf_skip=0.58,
        )
    raise ValueError(f"Unknown U286MSearchBot preset: {preset!r}")


class U286MSearchBot:
    """Turnkey production wrapper combining Module 1 (PoolRolloutEngine) + Module 2 (Full-Game CRN
    Rollout + Sequential Halving + Diversity + Paired-t Gate) + Module 3 (Deep Zero-Leak Endgame Minimax).

    Presets:
    - `"endgame_only"`: +70.4 Elo / +7.18 VP (t=+6.73, N=100), ~0.5s/move endgame only
    - `"fast"`:         +205.0 Elo / +13.63 VP (t=+8.73, N=100), ~1.5-2s/searched move
    - `"balanced"`:     wall-clock <= 15s/move
    - `"strong_30s"`:   maximum strength within strict <= 30.0s/move hard cap (default)
    """

    def __init__(
        self,
        checkpoint,
        *,
        preset: str = "strong_30s",
        device: str = "cuda",
        num_workers: int = 8,
        nice_inc: int = 10,
        seed: int = 20261205,
        config: SearchV2Config | None = None,
    ):
        self.preset = preset
        self.cfg = config if config is not None else preset_search_v2_config(preset)
        self.evaluator = FR.FastPolicyEvaluator(checkpoint, device=device)
        use_pool = int(num_workers) > 0 and not self.cfg.endgame_only
        if use_pool:
            self.engine = FR.PoolRolloutEngine(
                self.evaluator,
                num_workers=num_workers,
                nice_inc=nice_inc,
                target_batch=512,
                max_chunk=512,
            )
        else:
            self.engine = FR.LocalRolloutEngine(self.evaluator, target_batch=256, max_chunk=512)
        self.bot = SearchV2Bot(self.evaluator, self.engine, self.cfg, seed=seed)

    @property
    def stats(self) -> dict[str, Any]:
        return self.bot.stats

    def choose_with_info(self, state, rng=None):
        return self.bot.choose_with_info(state, rng)

    def choose(self, state, rng=None):
        return self.bot.choose(state, rng)

    def close(self):
        self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Universal alias: supports v16 (ema_289M / 314M / 2p-4p / all 25 maps / all modes) & v17 (ema_286M)
UniversalSearchBot = U286MSearchBot
