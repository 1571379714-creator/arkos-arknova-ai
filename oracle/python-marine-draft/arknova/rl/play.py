"""Use a trained network as a player with the same interface as the bots in arknova.bot."""
import math
import random
import time
from collections import Counter

import torch

from .. import engine as G
from ..state import clone
from . import endgame, model as M


class PolicyBot:
    """Plays the network's most likely option (or samples from it)."""

    def __init__(self, checkpoint, device="cpu", sample=False):
        from .match import load
        self.device = torch.device(device)
        self.net, self.encoder = load(checkpoint, self.device)
        self.sample = sample

    def probabilities(self, state, options):
        extra = {"lookahead": True} if getattr(self.net, "lookahead", False) else {}
        ver = getattr(self.encoder, "VERSION", 0)
        if getattr(self.net, "map_encoder", False) and ver >= 16:
            extra["compact_maps"] = True
        if ver >= 17:
            extra["max_seats"] = getattr(self.net, "max_seats", 4)
        batch = M.to_tensors(self.encoder.collate([self.encoder.observe(state, options, **extra)]), self.device)
        with torch.no_grad():
            logits, _, value = self.net(batch)
        return torch.softmax(logits, 0), float(value.reshape(-1)[0])

    def choose(self, state, rng):
        options = G.legal_options(state)
        if len(options) == 1:
            return options[0]
        p, _ = self.probabilities(state, options)
        index = rng.choices(range(len(options)), weights=p.tolist())[0] if self.sample else int(p.argmax())
        return options[index]


def _prior_bonus(prob: float, weight: float = 0.004) -> float:
    """Tie-breaker only: capped so a weak policy prior cannot override clear search gains."""
    return weight * math.log(max(prob, 0.02))


def _determinize(state, actor: int, rng: random.Random):
    """Clone state and shuffle hidden deck / opponent hidden hand & final cards."""
    w = clone(state, copy_rng=False)
    w.log = None
    w.ledger = None
    w.cache_options = True
    w.cached_options = None
    w._cached_legal = None
    w.rng = random.Random(rng.randrange(2**31))

    pool = list(w.deck)
    opp_info = []
    for pl in w.players:
        if pl.idx == actor:
            opp_info.append((pl.idx, None, 0, None, 0))
            continue
        pub = list(getattr(pl, "public_hand", ()))
        kept, hidden_cnt = [], 0
        for c in pl.hand:
            if c in pub:
                kept.append(c)
                pub.remove(c)
            else:
                pool.append(c)
                hidden_cnt += 1
        kept_stored, stored_hidden = [], 0
        for c in getattr(pl, "stored_cards", ()):
            if c in pub:
                kept_stored.append(c)
                pub.remove(c)
            else:
                pool.append(c)
                stored_hidden += 1
        opp_info.append((pl.idx, kept, hidden_cnt, kept_stored, stored_hidden))
    pool.sort()
    rng.shuffle(pool)
    pos = 0
    for idx, kept, hidden_cnt, kept_stored, stored_hidden in opp_info:
        if kept is not None:
            w.players[idx].hand = kept + pool[pos:pos + hidden_cnt]
            pos += hidden_cnt
            if kept_stored or stored_hidden:
                w.players[idx].stored_cards = kept_stored + pool[pos:pos + stored_hidden]
                pos += stored_hidden
    w.deck = pool[pos:]

    fpool = list(w.final_deck)
    fcnt = []
    for pl in w.players:
        if pl.idx == actor:
            fcnt.append((pl.idx, 0))
        else:
            fpool.extend(pl.final_cards)
            fcnt.append((pl.idx, len(pl.final_cards)))
    fpool.sort()
    rng.shuffle(fpool)
    fpos = 0
    for idx, nf in fcnt:
        if nf:
            w.players[idx].final_cards = fpool[fpos:fpos + nf]
            fpos += nf
    w.final_deck = fpool[fpos:]
    return w


def _advance_forced(st):
    while not st.over:
        opts = G.legal_options(st)
        if len(opts) > 1:
            return opts
        G.step_trusted(st, opts[0])
    return []


def _terminal_value(w, actor: int) -> float:
    win = G.winners(w)
    outcome = (1.0 if len(win) == 1 else 0.0) if actor in win else -1.0
    my_vp = int(w.players[actor].victory_points)
    opp_vp = max(int(pl.victory_points) for i, pl in enumerate(w.players) if i != actor)
    return outcome + 0.05 * math.tanh((my_vp - opp_vp) / 20.0)


def _turn_count(w) -> int:
    return sum(pl.turns_taken for pl in w.players)


def _select_candidates(state, opts, probs):
    """Select structurally diverse candidates without skipping high-confidence weak-policy moves."""
    kind = state.stack[-1].kind
    ranked = sorted(range(len(opts)), key=lambda i: -probs[i])

    if kind in ("setup_keep", "action_draft"):
        return ranked[:min(16, len(opts))], "setup"

    if kind in ("upgrade", "upgrade_or_worker"):
        return ranked[:min(6, len(opts))], "upgrade"

    if kind == "act_build":
        best_by_type = {}
        for i in ranked:
            k = opts[i].key
            sig = (k[0], k[1], k[2] if (k[0] == "build" and k[1] == "enclosure") else None) if len(k) >= 2 else (k[0],)
            best_by_type.setdefault(sig, i)
        cands = list(best_by_type.values())[:6]
        return cands, ("fast" if len(cands) <= 1 else "build")

    if kind == "turn":
        best_by_act = {}
        for i in ranked:
            k = opts[i].key
            sig = (k[0], k[1]) if k[0] in ("act", "xtoken") and len(k) >= 2 else (k[0],)
            best_by_act.setdefault(sig, i)
        cands = list(best_by_act.values())
        for i in ranked:
            if len(cands) >= 10:
                break
            if i not in cands:
                cands.append(i)
        return cands, ("fast" if len(cands) <= 1 else "turn")

    if kind in ("act_animals", "act_association", "act_sponsors", "act_cards"):
        best_by_obj = {}
        for i in ranked:
            k = opts[i].key
            sig = k[:2] if len(k) >= 2 else k
            best_by_obj.setdefault(sig, i)
        cands = list(best_by_obj.values())[:8]
        return cands, ("fast" if len(cands) <= 1 else "sub")

    cands = ranked[:min(6, len(opts))]
    return cands, ("fast" if len(cands) <= 1 else "sub")


def _sub_diverse_indices(state, opts, probs, max_keep=3):
    """Select structurally distinct sub-options for within-turn deterministic combo search."""
    kind = state.stack[-1].kind
    ranked = sorted(range(len(opts)), key=lambda i: -probs[i])
    if kind == "act_build":
        by_sig = {}
        for i in ranked:
            k = opts[i].key
            sig = (k[0], k[1], k[2] if (k[0] == "build" and k[1] == "enclosure") else None) if len(k) >= 2 else (k[0],)
            by_sig.setdefault(sig, i)
        return list(by_sig.values())[:max_keep] or ranked[:max_keep]
    by_obj = {}
    for i in ranked:
        k = opts[i].key
        sig = k[:2] if len(k) >= 2 else k
        by_obj.setdefault(sig, i)
    out = list(by_obj.values())[:max_keep]
    for i in ranked:
        if len(out) >= max_keep:
            break
        if i not in out:
            out.append(i)
    return out


def _is_major_draw_move(opt) -> bool:
    """True when the root action itself primarily blind-draws cards ('cards' action)."""
    k = opt.key
    return bool(k and k[0] in ("act", "xtoken") and len(k) > 1 and k[1] == "cards")


def _value_for_actor(val, cur_player: int, actor: int, n_seats: int) -> float:
    """Convert scalar (2p) or actor-relative seat vector (3-4p) value prediction to `actor`'s perspective."""
    if isinstance(val, (list, tuple)):
        return float(val[(cur_player - actor) % n_seats])
    return (1.0 if cur_player == actor else -1.0) * float(val)


class SearchPolicyBot(PolicyBot):
    """Value-gated, determinized batched turn-horizon lookahead with soft ~10s per-move budget."""

    def __init__(self, checkpoint, device="cpu", soft_budget=7.5, seed=20261127, endgame_solver=False,
                 endgame_only=False, endgame_vp_thresh=-18, endgame_dets=6, endgame_beam_width=3,
                 endgame_turn_depth=2):
        super().__init__(checkpoint, device=device, sample=False)
        self.soft_budget = float(soft_budget)
        self.rng = random.Random(seed)
        self.endgame_only = bool(endgame_only)
        self.endgame_solver = bool(endgame_solver or endgame_only)
        self.endgame_vp_thresh = int(endgame_vp_thresh)
        self.endgame_dets = int(endgame_dets)
        self.endgame_beam_width = int(endgame_beam_width)
        self.endgame_turn_depth = int(endgame_turn_depth)
        self._use_priv = bool(getattr(self.net, "privileged", False))
        self._use_la = bool(getattr(self.net, "lookahead", False))
        self._use_cmap = bool(getattr(self.net, "map_encoder", False))
        self.stats = {
            "calls": 0,
            "overrides": 0,
            "overrides_high_conf": 0,
            "modes": Counter(),
            "latencies": [],
        }

    def _eval_batch(self, states, opts_list, privileged=False, max_chunk=32):
        if not states:
            return torch.empty(0), [], []
        lps, vals, cnts = [], [], []
        extra = {"lookahead": True} if self._use_la else {}
        ver = getattr(self.encoder, "VERSION", 0)
        if self._use_cmap and ver >= 16:
            extra["compact_maps"] = True
        if ver >= 17:
            extra["max_seats"] = getattr(self.net, "max_seats", 4)
        use_priv = bool(privileged and self._use_priv)
        for off in range(0, len(states), max_chunk):
            st_c = states[off:off + max_chunk]
            op_c = opts_list[off:off + max_chunk]
            obs = [self.encoder.observe(st, opts, privileged=use_priv, **extra) for st, opts in zip(st_c, op_c)]
            batch = M.to_tensors(self.encoder.collate(obs), self.device)
            with torch.inference_mode():
                logits, owner, values = self.net(batch)
                logp = M.log_probabilities(logits.float(), owner, len(st_c))
            lps.append(logp.cpu())
            v_cpu = values.float().cpu()
            if v_cpu.ndim == 2 and v_cpu.shape[1] > 1:
                vals.extend(v_cpu.tolist())
            else:
                vals.extend(v_cpu.reshape(-1).tolist())
            cnts.extend(batch["counts"].cpu().tolist())
        return (lps[0] if len(lps) == 1 else torch.cat(lps, dim=0)), vals, cnts

    def _score_beam_states(self, items, actor):
        eval_items, scores_map = [], {}
        for idx, (w, _) in enumerate(items):
            opts = _advance_forced(w)
            if w.over:
                scores_map[idx] = _terminal_value(w, actor)
            else:
                eval_items.append((idx, w, opts))
        if eval_items:
            _, vals, _ = self._eval_batch([x[1] for x in eval_items], [x[2] for x in eval_items], privileged=True)
            for (idx, w, _), v in zip(eval_items, vals):
                scores_map[idx] = _value_for_actor(v, w.stack[-1].player, actor, w.n)
        return scores_map

    def _det_best_turn_path(self, state, opts, cand_idx, actor, beam_width=3, max_sub=8):
        """Find best Turn-1 combo path on a determinized world (zero hidden-info leakage)."""
        if _is_major_draw_move(opts[cand_idx]):
            return None
        base_hand_n = len(state.players[actor].hand)
        w0 = _determinize(state, actor, self.rng)
        G.step(w0, opts[cand_idx])
        _advance_forced(w0)
        if len(w0.players[actor].hand) - base_hand_n >= 2:
            return None

        beam, finished = [(w0, [])], []
        for _ in range(max_sub):
            expand_st, expand_op, expand_meta = [], [], []
            for w, path in beam:
                w_opts = _advance_forced(w)
                if w.over or w.stack[-1].player != actor or w.stack[-1].kind == "turn":
                    finished.append((w, path))
                else:
                    expand_st.append(w)
                    expand_op.append(w_opts)
                    expand_meta.append((w, path))
            if not expand_st:
                break
            lp_all, _, counts = self._eval_batch(expand_st, expand_op, privileged=False)
            nxt = []
            off = 0
            for (w, path), w_opts, c in zip(expand_meta, expand_op, counts):
                seg_probs = torch.exp(lp_all[off:off + c]).tolist()
                off += c
                major_draw = (len(w.players[actor].hand) - base_hand_n >= 2)
                chosen = ([max(range(len(w_opts)), key=seg_probs.__getitem__)]
                          if major_draw else _sub_diverse_indices(w, w_opts, seg_probs, max_keep=beam_width))
                for idx_opt in chosen:
                    nw = w if len(chosen) == 1 else clone(w)
                    key = w_opts[idx_opt].key
                    G.step(nw, w_opts[idx_opt])
                    _advance_forced(nw)
                    nxt.append((nw, path + [key]))
            if len(nxt) <= beam_width:
                beam = nxt
            else:
                scores_map = self._score_beam_states(nxt, actor)
                beam = [nxt[i] for i in sorted(range(len(nxt)), key=scores_map.__getitem__, reverse=True)[:beam_width]]

        for w, path in beam:
            _advance_forced(w)
            finished.append((w, path))
        if len(finished) <= 1:
            return finished[0][1] if finished else None
        scores_map = self._score_beam_states(finished, actor)
        return finished[max(range(len(finished)), key=scores_map.__getitem__)][1]

    def _rollout_eval(self, state, opts, cands, actor, dets, ply, deadline=None, det_paths=None):
        """Rollout candidates across shared CRN `dets` worlds to `base_turns + ply`."""
        target_turns = _turn_count(state) + ply
        worlds, meta = [], []
        for _ in range(dets):
            base = _determinize(state, actor, self.rng)
            for idx_c, ci in enumerate(cands):
                w = base if idx_c == len(cands) - 1 else clone(base)
                G.step(w, opts[ci])
                if det_paths and det_paths.get(ci):
                    for key in det_paths[ci]:
                        w_opts = _advance_forced(w)
                        if w.over or not w_opts:
                            break
                        match_opt = next((o for o in w_opts if o.key == key), None)
                        if match_opt is None:
                            break
                        G.step(w, match_opt)
                worlds.append(w)
                meta.append(ci)

        done_val, active, leaves = {}, list(range(len(worlds))), []
        for _ in range(max(40, 40 * ply)):
            if not active or (deadline is not None and time.perf_counter() >= deadline):
                break
            step_ids, step_st, step_op = [], [], []
            for wid in active:
                w = worlds[wid]
                w_opts = _advance_forced(w)
                if w.over:
                    done_val[wid] = _terminal_value(w, actor)
                elif w.stack[-1].kind == "turn" and _turn_count(w) >= target_turns:
                    leaves.append((wid, w, w_opts))
                else:
                    step_ids.append(wid)
                    step_st.append(w)
                    step_op.append(w_opts)
            if not step_ids:
                active = []
                break
            lp_all, _, counts = self._eval_batch(step_st, step_op, privileged=False)
            off, next_active = 0, []
            for wid, w, w_opts, c in zip(step_ids, step_st, step_op, counts):
                G.step(w, w_opts[int(lp_all[off:off + c].argmax().item())])
                off += c
                next_active.append(wid)
            active = next_active

        for wid in active:
            w = worlds[wid]
            w_opts = _advance_forced(w)
            if w.over:
                done_val[wid] = _terminal_value(w, actor)
            else:
                leaves.append((wid, w, w_opts))

        if leaves:
            _, vals, _ = self._eval_batch([x[1] for x in leaves], [x[2] for x in leaves], privileged=True)
            for (wid, w, _), v in zip(leaves, vals):
                done_val[wid] = _value_for_actor(v, w.stack[-1].player, actor, w.n)

        q_sums, q_cnts = Counter(), Counter()
        for wid, ci in enumerate(meta):
            if wid in done_val:
                q_sums[ci] += done_val[wid]
                q_cnts[ci] += 1
        return {ci: q_sums[ci] / max(1, q_cnts[ci]) for ci in cands}

    def _search_staged(
        self, state, options, probs, cands, actor, deadline,
        *, d1, p1, gap_thresh, d2_wide, p2_wide, d2_tight, p2_tight, d3_deep, p3_deep, det_paths=None,
    ):
        """Run full-coverage stage 1, value-gated stage 2, and optional deep stage 3."""
        q1 = self._rollout_eval(state, options, cands, actor, dets=d1, ply=p1, deadline=deadline, det_paths=det_paths)
        ranked1 = sorted(cands, key=lambda ci: q1[ci] + _prior_bonus(probs[ci]), reverse=True)
        top3 = ranked1[:min(3, len(ranked1))]
        gap = (q1[ranked1[0]] - q1[ranked1[1]]) if len(ranked1) >= 2 else 1.0
        if gap >= gap_thresh:
            if time.perf_counter() + 0.5 < deadline:
                return self._rollout_eval(
                    state, options, top3, actor, dets=d2_wide, ply=p2_wide, deadline=deadline, det_paths=det_paths,
                ), top3
            return q1, cands
        top4 = ranked1[:min(4, len(ranked1))]
        if time.perf_counter() + 0.5 < deadline:
            q_final = self._rollout_eval(
                state, options, top4, actor, dets=d2_tight, ply=p2_tight, deadline=deadline, det_paths=det_paths,
            )
            pool = top4
        else:
            return q1, cands
        if time.perf_counter() + 2.5 < deadline and len(pool) >= 2:
            top3_d = sorted(pool, key=lambda ci: q_final[ci] + _prior_bonus(probs[ci]), reverse=True)[:3]
            q_deep = self._rollout_eval(
                state, options, top3_d, actor, dets=d3_deep, ply=p3_deep, deadline=deadline, det_paths=det_paths,
            )
            for ci, v in q_deep.items():
                q_final[ci] = 0.30 * q_final[ci] + 0.70 * v
        return q_final, pool

    def search_probabilities(self, state, options):
        t0 = time.perf_counter()
        p_t, root_val = self.probabilities(state, options)
        probs = p_t.tolist()
        self.stats["calls"] += 1
        if len(options) <= 1 or not state.stack:
            self.stats["modes"]["fast"] += 1
            self.stats["latencies"].append(("fast", time.perf_counter() - t0))
            return p_t, root_val

        use_endgame = bool(
            getattr(self, "endgame_solver", False)
            and endgame.is_endgame(state, vp_thresh=getattr(self, "endgame_vp_thresh", -18))
        )
        if getattr(self, "endgame_only", False) and not use_endgame:
            self.stats["modes"]["fast"] += 1
            self.stats["latencies"].append(("fast", time.perf_counter() - t0))
            return p_t, root_val

        cands, mode = _select_candidates(state, options, probs)
        if mode == "fast" or len(cands) <= 1:
            self.stats["modes"]["fast"] += 1
            self.stats["latencies"].append(("fast", time.perf_counter() - t0))
            return p_t, root_val

        actor = state.stack[-1].player
        deadline = t0 + (self.soft_budget * 1.5 if mode == "setup" else self.soft_budget)
        active_mode = "endgame" if use_endgame else mode
        self.stats["modes"][active_mode] += 1

        if use_endgame:
            q_final = endgame.solve_endgame(
                self, state, options, probs, cands[:min(10, len(cands))], actor, deadline,
                determinize_fn=_determinize,
                dets=getattr(self, "endgame_dets", 6),
                beam_width=getattr(self, "endgame_beam_width", 3),
                max_turn_depth=getattr(self, "endgame_turn_depth", 2),
            )
            pool = list(q_final.keys())
        elif mode == "setup":
            q1 = self._rollout_eval(state, options, cands, actor, dets=8, ply=3, deadline=deadline)
            top5 = sorted(cands, key=lambda ci: q1[ci] + _prior_bonus(probs[ci]), reverse=True)[:5]
            if time.perf_counter() + 1.5 < deadline:
                q_final = self._rollout_eval(state, options, top5, actor, dets=16, ply=5, deadline=deadline)
                pool = top5
            else:
                q_final, pool = q1, cands
        elif mode == "upgrade":
            q_final = self._rollout_eval(state, options, cands, actor, dets=16, ply=5, deadline=deadline)
            pool = cands
        elif mode == "build":
            q1 = self._rollout_eval(state, options, cands, actor, dets=3, ply=1, deadline=deadline)
            ranked1 = sorted(cands, key=lambda ci: q1[ci] + _prior_bonus(probs[ci]), reverse=True)
            if len(ranked1) >= 2 and (q1[ranked1[0]] - q1[ranked1[1]]) < 0.08 and time.perf_counter() + 1.5 < deadline:
                top3 = ranked1[:3]
                q_final = self._rollout_eval(state, options, top3, actor, dets=6, ply=2, deadline=deadline)
                pool = top3
            else:
                q_final, pool = q1, cands
        elif mode == "turn":
            det_paths = {ci: self._det_best_turn_path(state, options, ci, actor, beam_width=3) for ci in cands}
            q_final, pool = self._search_staged(
                state, options, probs, cands, actor, deadline,
                d1=4, p1=1, gap_thresh=0.12, d2_wide=8, p2_wide=3, d2_tight=10, p2_tight=3, d3_deep=12, p3_deep=5,
                det_paths=det_paths,
            )
        else:
            q_final, pool = self._search_staged(
                state, options, probs, cands, actor, deadline,
                d1=3, p1=1, gap_thresh=0.10, d2_wide=5, p2_wide=2, d2_tight=6, p2_tight=2, d3_deep=8, p3_deep=4,
            )

        greedy_ci = max(range(len(options)), key=probs.__getitem__)
        best_ci = max(pool, key=lambda ci: q_final[ci] + _prior_bonus(probs[ci]))
        if best_ci != greedy_ci:
            self.stats["overrides"] += 1
            if probs[greedy_ci] >= 0.90:
                self.stats["overrides_high_conf"] += 1
        self.stats["latencies"].append((active_mode, time.perf_counter() - t0))

        out_probs = list(probs)
        out_probs[best_ci] = max(out_probs) + 1.0
        z = sum(out_probs)
        return torch.tensor([x / z for x in out_probs]), root_val

    def choose(self, state, rng):
        options = G.legal_options(state)
        if len(options) == 1:
            return options[0]
        p, _ = self.search_probabilities(state, options)
        return options[int(p.argmax())]


class EndgameOnlyPolicyBot(SearchPolicyBot):
    """Greedy neural policy + exact determinized endgame solver in the final 1-2 turns only.

    Validated by N=100 symmetric paired-deal ablation on ema_286M.pt (Map 0 Marine+Draft+Promo):
    54W-44L-2T (55.0%, ~+35 Elo), paired margin +1.80 +/- 0.58 VP (t=+3.12, p~0.003),
    overriding only ~3.3 endgame moves/game with zero hidden-info leakage and 4.3x lower latency
    than full-game SearchPolicyBot (which scored 50W-50L).
    """

    def __init__(self, checkpoint, device="cpu", soft_budget=1.5, seed=20261127,
                 endgame_vp_thresh=-18, dets=6, beam_width=3, max_turn_depth=2):
        super().__init__(
            checkpoint,
            device=device,
            soft_budget=soft_budget,
            seed=seed,
            endgame_solver=True,
            endgame_only=True,
            endgame_vp_thresh=endgame_vp_thresh,
            endgame_dets=dets,
            endgame_beam_width=beam_width,
            endgame_turn_depth=max_turn_depth,
        )


from .search_v2 import SearchV2Bot, SearchV2Config, U286MSearchBot, UniversalSearchBot, preset_search_v2_config  # noqa: E402,F401

