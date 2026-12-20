"""High-throughput zero-leak CRN rollout & batched GPU policy inference engine (Module 1).

Designed for local 7950X + RX 9070 (ROCm bf16) or CUDA/CPU deployment while respecting
`RESOURCE_COOP.md` resource etiquette (default <= 8 workers, nice +10, RAM guard).

Key optimizations over legacy `play.py`:
- `need_value=False` during rollouts (skips separate value trunk + privileged encoder: ~2x fewer FLOPs)
- `compact_maps=True`, `compact_option_cells=True`, `omit_option_effects=True` (zero-sync Hex-GNN gather)
- `branchless_build=True` + GPU scatter-argmax (only [B] int64 action indices return from GPU to CPU)
- `torch.autocast("cuda", dtype=torch.bfloat16)` with fat batches (`B = 128..512`)
- Persistent worker pool (`PoolRolloutEngine`): pickles root state ONCE per wave, runs Cython encoding
  and `step_trusted` in parallel across workers while keeping all determinized worlds in worker RAM.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import pickle
import random
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .. import draft as D, engine as G
from ..state import clone
from . import encode, endgame, match as MATCH, model as M
from .elo import rank_scores_and_payoffs

# Keys needed by Net.forward(..., need_value=False) — skips priv_* upload completely.
_POLICY_KEYS_COMPACT = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_slots",
    "counts",
    "owner",
)
_POLICY_KEYS_DENSE = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cells",
    "option_slots",
    "counts",
    "owner",
)


def mem_available_gb() -> float:
    """Return available system memory in GiB (Linux /proc/meminfo, fallback 16.0)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def loadavg_1m() -> float:
    """Return 1-minute system load average (0.0 on Windows)."""
    if hasattr(os, "getloadavg"):
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return 0.0
    return 0.0


def check_coop_resources(requested_workers: int, min_avail_gb: float = 4.0) -> int:
    """Adapt worker count conservatively to protect shared 15 GiB WSL2 RAM."""
    w = max(0, int(requested_workers))
    if w == 0:
        return 0
    avail = mem_available_gb()
    if avail < min_avail_gb:
        return max(1, min(w, 2))
    if avail < min_avail_gb + 2.0:
        return max(1, min(w, 4))
    return w


def wait_for_quiet_load(max_load: float = 8.0, timeout: float = 30.0) -> float:
    """Wait briefly before micro-benchmarks if another process is compiling heavily."""
    deadline = time.perf_counter() + float(timeout)
    la = loadavg_1m()
    while la > max_load and time.perf_counter() < deadline:
        time.sleep(2.0)
        la = loadavg_1m()
    return la


def determinize_zero_leak(state, actor: int, rng: random.Random):
    """Clone state and reshuffle all information hidden from `actor`.

    Hidden pools reshuffled:
    - draw deck + every opponent's non-public hand cards + every opponent's non-public stored cards
    - final_deck + every opponent's final scoring cards
    Clears `log`/`ledger` and assigns a fresh deterministic `w.rng` derived from `rng`.
    Does NOT mutate `state`.
    """
    w = clone(state, copy_rng=False)
    w.log = None
    w.ledger = None
    w.cache_options = True
    w.cached_options = None
    w._cached_legal = None
    w.rng = random.Random(rng.randrange(2**31))

    pool = list(w.deck)
    # During Marine Worlds pre-game draft/setup_keep, the 6-card display is hidden from players
    hide_display = bool(
        w.ruleset == "marine"
        and w.stack
        and w.stack[-1].kind in ("action_draft", "setup_keep")
        and getattr(w, "display", None)
    )
    n_disp = len(w.display) if hide_display else 0
    if hide_display:
        pool.extend(w.display)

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
    if hide_display:
        w.display = pool[pos:pos + n_disp]
        pos += n_disp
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
    if getattr(w, "base_project_deck", None):
        bpd = sorted(w.base_project_deck)
        rng.shuffle(bpd)
        w.base_project_deck = bpd

    # Reshuffle hidden action-draft variants belonging to other seats / unrevealed draft pool (2p/3p/4p).
    # Reads ONLY public `(round, submitted)` + actor's own visible cards -> provably zero-leak.
    ad = getattr(w, "action_draft", None)
    if ad is not None:
        my_visible = set(ad["packets"][actor]) | set(ad["kept"][actor])
        if ad["final"][actor] is not None:
            my_visible.update(ad["final"][actor])
        hidden_v = sorted(v for v in D.VARIANTS if v not in my_visible)
        rng.shuffle(hidden_v)
        vpos = 0
        rnd = int(ad["round"])
        for idx in range(w.n):
            if idx == actor:
                continue
            sub = bool(ad["submitted"][idx])
            if rnd == 1:
                n_pkt, n_kept = (2, 1) if sub else (3, 0)
                ad["packets"][idx] = hidden_v[vpos:vpos + n_pkt]
                vpos += n_pkt
                ad["kept"][idx] = hidden_v[vpos:vpos + n_kept]
                vpos += n_kept
                ad["required"][idx] = None
                ad["final"][idx] = None
            elif rnd == 2:
                n_pkt, n_kept = (1, 2) if sub else (2, 1)
                ad["packets"][idx] = hidden_v[vpos:vpos + n_pkt]
                vpos += n_pkt
                ad["kept"][idx] = hidden_v[vpos:vpos + n_kept]
                vpos += n_kept
                ad["required"][idx] = None
                ad["final"][idx] = None
            else:
                # Round 3: exact mirror of draft.advance (3 kept cards; if all 1 category, draw 4th required card)
                ad["packets"][idx] = []
                new_kept = hidden_v[vpos:vpos + 3]
                vpos += 3
                req = None
                if len(new_kept) == 3 and len({D.category(c) for c in new_kept}) == 1:
                    cat0 = D.category(new_kept[0])
                    for j in range(vpos, len(hidden_v)):
                        if D.category(hidden_v[j]) != cat0:
                            req = hidden_v.pop(j)
                            new_kept.append(req)
                            break
                ad["kept"][idx] = new_kept
                ad["required"][idx] = req
                if sub:
                    valid_pairs = [
                        (new_kept[i], new_kept[j])
                        for i in range(len(new_kept))
                        for j in range(i + 1, len(new_kept))
                        if D.category(new_kept[i]) != D.category(new_kept[j])
                        and (req is None or req in (new_kept[i], new_kept[j]))
                    ]
                    ad["final"][idx] = rng.choice(valid_pairs) if valid_pairs else None
                else:
                    ad["final"][idx] = None
        ad["pool"] = hidden_v[vpos:]
    return w


def advance_forced(st):
    """Fast-forward forced single-option decisions using trusted step; returns legal options or []."""
    while not st.over:
        opts = G.legal_options(st)
        if len(opts) > 1:
            return opts
        if not opts:
            return []
        G.step_trusted(st, opts[0])
    return []


def terminal_value(
    w,
    actor: int,
    margin_weight: float = 0.08,
    margin_scale: float = 15.0,
    mp_winner_bonus: float = 0.50,
) -> float:
    """Exact outcome (+1/0/-1 for 2p; win-dominant rank payoff in [-1, +1] for 3p/4p) + VP margin tie-breaker."""
    if not w.over:
        return endgame.exact_leaf_value(w, actor, net_val=None)
    if w.n <= 2:
        win = G.winners(w)
        outcome = (1.0 if len(win) == 1 else 0.0) if actor in win else -1.0
    else:
        scores = [int(pl.victory_points) for pl in w.players]
        supports = [int(pl.projects_supported) for pl in w.players]
        payoffs, _, _ = rank_scores_and_payoffs(scores, supports, winner_bonus=mp_winner_bonus)
        max_abs = max(1e-6, float(np.max(np.abs(payoffs))))
        outcome = float(payoffs[actor]) / max_abs
    if margin_weight == 0.0:
        return outcome
    my_vp = float(w.players[actor].victory_points)
    opp_vp = max(float(pl.victory_points) for i, pl in enumerate(w.players) if i != actor)
    return outcome + margin_weight * math.tanh((my_vp - opp_vp) / margin_scale)


def concat_collated(batches: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate multiple already-collated observation dicts along batch / option axes."""
    if len(batches) == 1:
        return batches[0]
    first = batches[0]
    return {k: np.concatenate([b[k] for b in batches], axis=0) for k in first}


def _select_actions_gpu(
    logits: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
    temperature: float = 0.0,
) -> np.ndarray:
    """Select one action index per decision directly on GPU and return `[B]` int64 numpy array."""
    n = int(counts.shape[0])
    m = int(logits.shape[0])
    if temperature > 0.0:
        logp = M.log_probabilities(logits.float() / float(temperature), owner, n)
        rel_idx, _ = M.sample(logp, owner, counts)
        return rel_idx.cpu().numpy().astype(np.int64, copy=False)
    scores = logits.float()
    best = torch.full((n,), -1e30, device=scores.device, dtype=torch.float32).scatter_reduce(
        0, owner, scores, "amax"
    )
    pos = torch.arange(m, device=scores.device, dtype=torch.long)
    picked = torch.full((n,), m, device=scores.device, dtype=torch.long).scatter_reduce(
        0, owner, torch.where(scores >= best.index_select(0, owner), pos, m), "amin"
    )
    rel_idx = picked - (counts.cumsum(0) - counts)
    return rel_idx.cpu().numpy().astype(np.int64, copy=False)


class FastPolicyEvaluator:
    """Batched bf16 GPU/CPU policy (+ optional value / ensemble / calibrated value) evaluator."""

    def __init__(
        self,
        checkpoint_or_pair,
        device: str = "cuda",
        *,
        use_bf16: bool | None = None,
        extra_checkpoints: Sequence[tuple[Any, float]] = (),
        primary_weight: float = 1.0,
        calibrated_value_fn: Callable | None = None,
    ):
        self.device = torch.device(device)
        if isinstance(checkpoint_or_pair, tuple) and len(checkpoint_or_pair) == 2:
            self.net, self.encoder = checkpoint_or_pair
            self.net = self.net.to(self.device).eval()
        else:
            self.net, self.encoder = MATCH.load(checkpoint_or_pair, self.device)
            self.net.eval()

        self.use_bf16 = (
            bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            if use_bf16 is None
            else bool(use_bf16 and self.device.type == "cuda")
        )
        self.pin_memory = bool(self.device.type == "cuda")
        self.use_la = bool(getattr(self.net, "lookahead", False))
        self.use_cmap = bool(getattr(self.net, "map_encoder", False))
        self.use_priv = bool(getattr(self.net, "privileged", False))
        self.max_seats = int(getattr(self.net, "max_seats", getattr(self.encoder, "MAX_SEATS", 4)))
        self.ver = int(getattr(self.encoder, "VERSION", 0))
        self.compact_maps = bool((self.use_cmap and self.ver >= 16) or self.ver == 16)
        self.compact_option_cells = bool(self.use_cmap and self.ver >= 17)
        self.omit_option_effects = bool(not self.use_la and self.ver >= 17)

        # Optional ensemble networks (must share same encoder version & architecture family)
        self.ensemble: list[tuple[torch.nn.Module, float]] = [(self.net, float(primary_weight))]
        for ckpt, w in extra_checkpoints:
            if isinstance(ckpt, tuple) and len(ckpt) == 2:
                enet = ckpt[0].to(self.device).eval()
            else:
                enet, _ = MATCH.load(ckpt, self.device)
                enet.eval()
            self.ensemble.append((enet, float(w)))
        w_sum = sum(w for _, w in self.ensemble)
        self.ensemble = [(net, w / w_sum) for net, w in self.ensemble]
        self.calibrated_value_fn = calibrated_value_fn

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

    def _to_device_batch(self, collated: dict[str, np.ndarray], *, need_value: bool) -> dict[str, torch.Tensor]:
        if need_value:
            keys = None
        else:
            keys = tuple(k for k in collated.keys() if not k.startswith("priv_")) + ("owner",)
        return M.to_tensors(
            collated,
            self.device,
            non_blocking=self.pin_memory,
            pin_memory=self.pin_memory,
            with_owner=True,
            keys=keys,
        )

    def _call_single_net(self, net: torch.nn.Module, batch: dict[str, torch.Tensor], *, need_value: bool):
        if self.ver >= 17:
            return net(batch, need_value=need_value, branchless_build=True)
        if self.ver == 16:
            return net(batch, need_value=need_value)
        return net(batch)

    def _forward_logits(self, batch: dict[str, torch.Tensor], *, need_value: bool):
        if len(self.ensemble) == 1:
            logits, owner, values = self._call_single_net(self.net, batch, need_value=need_value)
            return logits, owner, values
        # Weighted log-probability ensemble across multiple independent checkpoints.
        n = int(batch["counts"].shape[0])
        acc_logp = None
        acc_val = None
        owner = None
        for net, w in self.ensemble:
            lg, ow, vl = self._call_single_net(net, batch, need_value=need_value)
            owner = ow
            lp = M.log_probabilities(lg.float(), ow, n)
            acc_logp = (w * lp) if acc_logp is None else (acc_logp + w * lp)
            if need_value and vl is not None:
                vf = vl.float()
                acc_val = (w * vf) if acc_val is None else (acc_val + w * vf)
        return acc_logp, owner, acc_val

    def eval_actions_collated(
        self,
        collated: dict[str, np.ndarray],
        *,
        temperature: float = 0.0,
        max_chunk: int = 512,
    ) -> np.ndarray:
        """Fast policy-only action selection (`need_value=False`) from an already-collated numpy batch."""
        n_total = int(len(collated["counts"]))
        if n_total == 0:
            return np.empty(0, dtype=np.int64)
        # Fast path: single GPU call when <= max_chunk (common case!)
        if n_total <= max_chunk:
            batch = self._to_device_batch(collated, need_value=False)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, owner, _ = self._forward_logits(batch, need_value=False)
            return _select_actions_gpu(logits, owner, batch["counts"], temperature=temperature)

        # Chunked path for very large batches
        counts = collated["counts"]
        opt_offsets = np.concatenate(([0], np.cumsum(counts)))
        out = np.empty(n_total, dtype=np.int64)
        for s in range(0, n_total, max_chunk):
            e = min(s + max_chunk, n_total)
            os_i, oe_i = int(opt_offsets[s]), int(opt_offsets[e])
            sub = {}
            for k, arr in collated.items():
                if k.startswith("option_"):
                    sub[k] = arr[os_i:oe_i]
                else:
                    sub[k] = arr[s:e]
            batch = self._to_device_batch(sub, need_value=False)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, owner, _ = self._forward_logits(batch, need_value=False)
            out[s:e] = _select_actions_gpu(logits, owner, batch["counts"], temperature=temperature)
        return out

    def eval_states(
        self,
        states: Sequence[Any],
        opts_list: Sequence[Sequence[Any]],
        *,
        need_value: bool = False,
        privileged: bool = False,
        max_chunk: int = 256,
    ) -> tuple[list[list[float]], list[float]]:
        """Evaluate list of `(state, options)` returning `(probs_list, values_list)`."""
        if not states:
            return [], []
        n_seats = max((st.n for st in states), default=2)
        obs_kw = self.observe_kwargs(privileged=privileged, n_seats=n_seats)
        probs_out: list[list[float]] = []
        vals_out: list[float] = []
        for off in range(0, len(states), max_chunk):
            st_c = states[off:off + max_chunk]
            op_c = opts_list[off:off + max_chunk]
            obs = [self.encoder.observe(st, opts, **obs_kw) for st, opts in zip(st_c, op_c)]
            collated = self.encoder.collate(obs)
            batch = self._to_device_batch(collated, need_value=need_value)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, owner, values = self._forward_logits(batch, need_value=need_value)
                logp = M.log_probabilities(logits.float(), owner, len(st_c))
                probs_cpu = logp.exp().cpu().tolist()
            if need_value and values is not None:
                if self.calibrated_value_fn is not None:
                    v_list = self.calibrated_value_fn(batch, collated, st_c)
                else:
                    v_cpu = values.float().cpu()
                    v_list = v_cpu[:, 0].tolist() if (v_cpu.ndim == 2 and v_cpu.shape[1] > 1) else v_cpu.reshape(-1).tolist()
                vals_out.extend(v_list)
            else:
                vals_out.extend([0.0] * len(st_c))
            pos = 0
            for c in collated["counts"].tolist():
                probs_out.append(probs_cpu[pos:pos + c])
                pos += c
        return probs_out, vals_out

    def eval_values_collated(self, collated: dict[str, np.ndarray], max_chunk: int = 512) -> np.ndarray:
        """Evaluate scalar/calibrated values for a collated batch (used by truncated search / Module 5)."""
        n_total = int(len(collated["counts"]))
        if n_total == 0:
            return np.empty(0, dtype=np.float32)
        has_fv = self.calibrated_value_fn is not None or hasattr(self.net, "forward_value")
        counts = collated["counts"]
        opt_offsets = np.concatenate(([0], np.cumsum(counts)))
        out = np.empty(n_total, dtype=np.float32)
        for s in range(0, n_total, max_chunk):
            e = min(s + max_chunk, n_total)
            if has_fv:
                sub = {k: arr[s:e] for k, arr in collated.items() if not k.startswith("option_")}
                sub["counts"] = counts[s:e]
                batch = M.to_tensors(sub, self.device, non_blocking=self.pin_memory, pin_memory=self.pin_memory, with_owner=False)
            else:
                os_i, oe_i = int(opt_offsets[s]), int(opt_offsets[e])
                sub = {k: (arr[os_i:oe_i] if k.startswith("option_") else arr[s:e]) for k, arr in collated.items()}
                batch = M.to_tensors(sub, self.device, non_blocking=self.pin_memory, pin_memory=self.pin_memory, with_owner=True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                if self.calibrated_value_fn is not None:
                    vals = self.calibrated_value_fn(batch)
                elif hasattr(self.net, "forward_value"):
                    vals = self.net.forward_value(batch)
                else:
                    _, _, vals = self._call_single_net(self.net, batch, need_value=True)
            vf = vals.float()
            if vf.ndim == 2 and vf.shape[1] > 1:
                vf = vf[:, 0]
            out[s:e] = vf.reshape(-1).cpu().numpy()
        return out

    def eval_single(self, state, options, *, need_value: bool = True) -> tuple[list[float], float]:
        probs_list, vals = self.eval_states([state], [options], need_value=need_value, privileged=False)
        return probs_list[0], float(vals[0])


def _apply_init_path(w, path_keys):
    for key in path_keys:
        w_opts = advance_forced(w)
        if w.over or not w_opts:
            break
        match_opt = next((o for o in w_opts if o.key == key), None)
        if match_opt is None:
            break
        G.step_trusted(w, match_opt)


def _step_rollout_local_wave(
    root_state,
    options,
    cand_indices: Sequence[int],
    world_seeds: Sequence[int],
    actor: int,
    evaluator: FastPolicyEvaluator,
    *,
    max_turns: int | None = None,
    max_steps: int = 800,
    temperature: float = 0.0,
    margin_weight: float = 0.08,
    margin_scale: float = 15.0,
    init_paths: dict[int, Sequence[Any]] | None = None,
    deadline: float | None = None,
    max_chunk: int = 512,
) -> dict[int, dict[int, float]]:
    """Run one complete CRN wave in-process: every `world_seed` x every `cand_idx` to completion."""
    obs_kw = evaluator.observe_kwargs(privileged=False)
    target_turns = None if max_turns is None else (sum(pl.turns_taken for pl in root_state.players) + int(max_turns))

    worlds = []
    meta = []  # (world_seed, cand_idx)
    for ws in world_seeds:
        if deadline is not None and time.perf_counter() >= deadline:
            return {}
        base = determinize_zero_leak(root_state, actor, random.Random(int(ws)))
        for idx_c, ci in enumerate(cand_indices):
            w = base if idx_c == len(cand_indices) - 1 else clone(base, copy_rng=True)
            G.step_trusted(w, options[ci])
            if init_paths and init_paths.get(ci):
                _apply_init_path(w, init_paths[ci])
            worlds.append(w)
            meta.append((int(ws), int(ci)))

    done_val: dict[int, float] = {}
    active = list(range(len(worlds)))
    leaves = []

    for _ in range(max_steps):
        if not active:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            return {}
        step_ids, step_obs, step_opts = [], [], []
        for wid in active:
            w = worlds[wid]
            w_opts = advance_forced(w)
            if w.over or not w.stack or not w_opts:
                done_val[wid] = terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
            elif target_turns is not None and w.stack[-1].kind == "turn" and sum(pl.turns_taken for pl in w.players) >= target_turns:
                leaves.append((wid, w, w_opts))
            else:
                step_ids.append(wid)
                step_opts.append(w_opts)
                step_obs.append(evaluator.encoder.observe(w, w_opts, **obs_kw))
        if not step_ids:
            active = []
            break
        collated = evaluator.encoder.collate(step_obs)
        actions = evaluator.eval_actions_collated(collated, temperature=temperature, max_chunk=max_chunk)
        for wid, w_opts, act_i in zip(step_ids, step_opts, actions.tolist()):
            G.step_trusted(worlds[wid], w_opts[act_i])
        active = step_ids

    for wid in active:
        w = worlds[wid]
        w_opts = advance_forced(w)
        if w.over or not w.stack or not w_opts:
            done_val[wid] = terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
        else:
            leaves.append((wid, w, w_opts))

    if leaves:
        if evaluator.calibrated_value_fn is not None or target_turns is not None:
            l_obs_kw = evaluator.observe_kwargs(privileged=True, n_seats=root_state.n)
            l_obs = [evaluator.encoder.observe(w, opts, **l_obs_kw) for _, w, opts in leaves]
            l_col = evaluator.encoder.collate(l_obs)
            vals = evaluator.eval_values_collated(l_col, max_chunk=max_chunk)
            for (wid, w, _), v in zip(leaves, vals.tolist()):
                sign = 1.0 if w.stack[-1].player == actor else -1.0
                done_val[wid] = sign * float(v)
        else:
            for wid, w, _ in leaves:
                done_val[wid] = endgame.exact_leaf_value(w, actor, net_val=None)

    results: dict[int, dict[int, float]] = {int(ws): {} for ws in world_seeds}
    for wid, (ws, ci) in enumerate(meta):
        results[ws][ci] = done_val[wid]
    return results


class LocalRolloutEngine:
    """In-process batched CRN rollout engine (0 extra processes; ideal for parallel game eval & tests)."""

    def __init__(self, evaluator: FastPolicyEvaluator, *, target_batch: int = 256, max_chunk: int = 512):
        self.evaluator = evaluator
        self.target_batch = max(16, int(target_batch))
        self.max_chunk = max(64, int(max_chunk))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def rollout_crn_worlds(
        self,
        root_state,
        options,
        cand_indices: Sequence[int],
        world_seeds: Sequence[int],
        actor: int,
        *,
        max_turns: int | None = None,
        max_steps: int = 1600,
        temperature: float = 0.0,
        margin_weight: float = 0.08,
        margin_scale: float = 15.0,
        init_paths: dict[int, Sequence[Any]] | None = None,
        deadline: float | None = None,
        worlds_per_wave: int | None = None,
    ) -> dict[int, dict[int, float]]:
        k = len(cand_indices)
        if k == 0 or not world_seeds:
            return {}
        wpw = worlds_per_wave or max(1, self.target_batch // k)
        out: dict[int, dict[int, float]] = {}
        for off in range(0, len(world_seeds), wpw):
            if deadline is not None and off > 0 and time.perf_counter() >= deadline:
                break
            wave_seeds = world_seeds[off:off + wpw]
            wave_res = _step_rollout_local_wave(
                root_state,
                options,
                cand_indices,
                wave_seeds,
                actor,
                self.evaluator,
                max_turns=max_turns,
                max_steps=max_steps,
                temperature=temperature,
                margin_weight=margin_weight,
                margin_scale=margin_scale,
                init_paths=init_paths,
                deadline=deadline,
                max_chunk=self.max_chunk,
            )
            if not wave_res:
                break
            out.update(wave_res)
        return out


# ---- Persistent multi-worker rollout pool (for single-game real-time <=30s play) ----

def _rollout_worker_main(conn, obs_kw: dict[str, Any], nice_inc: int, encoder_version: int = encode.VERSION):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if nice_inc > 0 and hasattr(os, "nice"):
        try:
            os.nice(nice_inc)
        except OSError:
            pass
    enc_mod = MATCH.VERSIONS.get(int(encoder_version), (encode, None))[0]

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        cmd = msg[0]
        if cmd != "wave":
            continue
        (
            _,
            state_bytes,
            cand_indices,
            world_seeds,
            actor,
            max_turns,
            max_steps,
            margin_weight,
            margin_scale,
            init_paths,
            need_leaf_obs,
            leaf_obs_kw,
        ) = msg

        root_state = pickle.loads(state_bytes)
        options = G.legal_options(root_state)
        target_turns = None if max_turns is None else (sum(pl.turns_taken for pl in root_state.players) + int(max_turns))

        worlds = []
        meta = []
        for ws in world_seeds:
            base = determinize_zero_leak(root_state, actor, random.Random(int(ws)))
            for idx_c, ci in enumerate(cand_indices):
                w = base if idx_c == len(cand_indices) - 1 else clone(base, copy_rng=True)
                G.step_trusted(w, options[ci])
                if init_paths and init_paths.get(ci):
                    _apply_init_path(w, init_paths[ci])
                worlds.append(w)
                meta.append((int(ws), int(ci)))

        done_val: dict[int, float] = {}
        active = list(range(len(worlds)))
        leaves = []
        aborted = False

        for _ in range(max_steps):
            if not active:
                break
            step_ids, step_obs, step_opts = [], [], []
            for wid in active:
                w = worlds[wid]
                w_opts = advance_forced(w)
                if w.over or not w.stack or not w_opts:
                    done_val[wid] = terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
                elif target_turns is not None and w.stack[-1].kind == "turn" and sum(pl.turns_taken for pl in w.players) >= target_turns:
                    leaves.append((wid, w, w_opts))
                else:
                    step_ids.append(wid)
                    step_opts.append(w_opts)
                    step_obs.append(enc_mod.observe(w, w_opts, **obs_kw))
            if not step_ids:
                active = []
                break
            conn.send(("obs", enc_mod.collate(step_obs)))
            reply = conn.recv()
            if reply is None or reply[0] == "abort":
                aborted = True
                break
            actions = reply[1]
            for wid, w_opts, act_i in zip(step_ids, step_opts, actions.tolist()):
                G.step_trusted(worlds[wid], w_opts[act_i])
            active = step_ids

        if aborted:
            conn.send(("done", {}, None, None))
            continue

        for wid in active:
            w = worlds[wid]
            w_opts = advance_forced(w)
            if w.over or not w.stack or not w_opts:
                done_val[wid] = terminal_value(w, actor, margin_weight=margin_weight, margin_scale=margin_scale)
            else:
                leaves.append((wid, w, w_opts))

        leaf_batch = None
        leaf_meta = None
        if leaves:
            if need_leaf_obs:
                l_kw = dict(leaf_obs_kw)
                if root_state.n > 2:
                    l_kw["privileged"] = False
                l_obs = [enc_mod.observe(w, opts, **l_kw) for _, w, opts in leaves]
                leaf_batch = enc_mod.collate(l_obs)
                leaf_meta = [(wid, 1.0 if w.stack[-1].player == actor else -1.0) for wid, w, _ in leaves]
            else:
                for wid, w, _ in leaves:
                    done_val[wid] = endgame.exact_leaf_value(w, actor, net_val=None)

        results: dict[int, dict[int, float]] = {int(ws): {} for ws in world_seeds}
        for wid, (ws, ci) in enumerate(meta):
            if wid in done_val:
                results[ws][ci] = done_val[wid]
        conn.send(("done", results, leaf_batch, (leaf_meta, meta) if leaf_meta is not None else None))


class PoolRolloutEngine:
    """Persistent multi-worker CRN rollout pool + central GPU batched forward.

    Respects `RESOURCE_COOP.md`: defaults to <= 8 workers with `nice +10` and RAM guard.
    """

    def __init__(
        self,
        evaluator: FastPolicyEvaluator,
        num_workers: int = 8,
        *,
        nice_inc: int = 10,
        target_batch: int = 384,
        max_chunk: int = 512,
        min_avail_gb: float = 4.0,
    ):
        self.evaluator = evaluator
        self.num_workers = check_coop_resources(min(8, max(1, int(num_workers))), min_avail_gb=min_avail_gb)
        self.target_batch = max(64, int(target_batch))
        self.max_chunk = max(128, int(max_chunk))
        self._obs_kw = evaluator.observe_kwargs(privileged=False)
        self._leaf_obs_kw = evaluator.observe_kwargs(privileged=True)
        self._ctx = mp.get_context("spawn")
        self._pipes = []
        self._procs = []
        for _ in range(self.num_workers):
            parent, child = self._ctx.Pipe(duplex=True)
            proc = self._ctx.Process(
                target=_rollout_worker_main,
                args=(child, self._obs_kw, nice_inc, self.evaluator.ver),
                daemon=True,
            )
            proc.start()
            child.close()
            self._pipes.append(parent)
            self._procs.append(proc)

    def close(self):
        for p in self._pipes:
            try:
                p.send(None)
                p.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
        self._pipes.clear()
        self._procs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _run_wave(
        self,
        state_bytes: bytes,
        cand_indices: Sequence[int],
        wave_seeds: Sequence[int],
        actor: int,
        *,
        max_turns: int | None,
        max_steps: int,
        temperature: float,
        margin_weight: float,
        margin_scale: float,
        init_paths: dict[int, Sequence[Any]] | None,
        deadline: float | None,
    ) -> dict[int, dict[int, float]]:
        # Partition wave_seeds across workers
        shards: list[list[int]] = [[] for _ in range(self.num_workers)]
        for i, ws in enumerate(wave_seeds):
            shards[i % self.num_workers].append(int(ws))
        active_w = [wi for wi, s in enumerate(shards) if s]
        need_leaf_obs = bool(self.evaluator.calibrated_value_fn is not None or max_turns is not None)
        for wi in active_w:
            self._pipes[wi].send((
                "wave",
                state_bytes,
                list(cand_indices),
                shards[wi],
                int(actor),
                max_turns,
                int(max_steps),
                float(margin_weight),
                float(margin_scale),
                init_paths,
                need_leaf_obs,
                self._leaf_obs_kw,
            ))

        results: dict[int, dict[int, float]] = {}
        pending_leaves = []
        running = list(active_w)
        aborted = False

        while running:
            obs_workers, obs_batches, next_running = [], [], []
            for wi in running:
                tag, *payload = self._pipes[wi].recv()
                if tag == "obs":
                    obs_workers.append(wi)
                    obs_batches.append(payload[0])
                    next_running.append(wi)
                elif tag == "done":
                    w_res, leaf_batch, leaf_info = payload
                    results.update(w_res)
                    if leaf_batch is not None and leaf_info is not None:
                        pending_leaves.append((leaf_batch, leaf_info))
            if not obs_workers:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                aborted = True
                for wi in obs_workers:
                    self._pipes[wi].send(("abort",))
                # Drain final done messages so pipes stay synchronized
                for wi in obs_workers:
                    self._pipes[wi].recv()
                break
            merged = concat_collated(obs_batches)
            actions = self.evaluator.eval_actions_collated(
                merged, temperature=temperature, max_chunk=self.max_chunk
            )
            off = 0
            for wi, b in zip(obs_workers, obs_batches):
                cnt = int(len(b["counts"]))
                self._pipes[wi].send(("act", actions[off:off + cnt]))
                off += cnt
            running = next_running

        if aborted:
            return {}

        if pending_leaves:
            merged_leaves = concat_collated([lb for lb, _ in pending_leaves])
            vals = self.evaluator.eval_values_collated(merged_leaves, max_chunk=self.max_chunk)
            off = 0
            for lb, (leaf_meta, full_meta) in pending_leaves:
                cnt = int(len(lb["counts"]))
                sub_v = vals[off:off + cnt].tolist()
                off += cnt
                for (wid, sign), v in zip(leaf_meta, sub_v):
                    ws, ci = full_meta[wid]
                    results.setdefault(ws, {})[ci] = sign * float(v)
        return results

    def rollout_crn_worlds(
        self,
        root_state,
        options,
        cand_indices: Sequence[int],
        world_seeds: Sequence[int],
        actor: int,
        *,
        max_turns: int | None = None,
        max_steps: int = 1600,
        temperature: float = 0.0,
        margin_weight: float = 0.08,
        margin_scale: float = 15.0,
        init_paths: dict[int, Sequence[Any]] | None = None,
        deadline: float | None = None,
        worlds_per_wave: int | None = None,
    ) -> dict[int, dict[int, float]]:
        k = len(cand_indices)
        if k == 0 or not world_seeds:
            return {}
        # Strip heavy log/ledger before pickling root state ONCE.
        saved_log, saved_ledger = root_state.log, root_state.ledger
        try:
            root_state.log = None
            root_state.ledger = None
            state_bytes = pickle.dumps(root_state, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            root_state.log, root_state.ledger = saved_log, saved_ledger

        wpw = worlds_per_wave or max(self.num_workers, self.target_batch // k)
        out: dict[int, dict[int, float]] = {}
        for off in range(0, len(world_seeds), wpw):
            if deadline is not None and off > 0 and time.perf_counter() >= deadline:
                break
            wave_seeds = world_seeds[off:off + wpw]
            wave_res = self._run_wave(
                state_bytes,
                cand_indices,
                wave_seeds,
                actor,
                max_turns=max_turns,
                max_steps=max_steps,
                temperature=temperature,
                margin_weight=margin_weight,
                margin_scale=margin_scale,
                init_paths=init_paths,
                deadline=deadline,
            )
            if not wave_res:
                break
            out.update(wave_res)
        return out
