"""Zero-copy SharedMemory VecEnv (True Combo #3) eliminating 308 MB/batch Pipe pickle/unpickle overhead.

Allocates ONE double-buffered (`groups=2`) POSIX/Windows SharedMemory block across all workers:
- Fixed-size state arrays live contiguously as `[groups, workers, share, ...]`, so main process reads
  `[workers * share, ...]` directly with ZERO `pickle` and ZERO `np.concatenate` on state arrays!
- Variable-length option arrays live in per-`(group, worker)` slabs (`opt_cap = share * 128`); any rare
  overflow transparently falls back to Pipe for that single step.
"""
from __future__ import annotations

import atexit
from multiprocessing import shared_memory
import queue
import threading

import numpy as np

from .. import cards
from . import encode
from .env import SelfPlayEnv, SnapshotBank, _mp_context, _safe_step
from .elo import parse_seat_mix


def _build_layout(workers: int, share: int, groups: int, max_seats: int, compact_option_cells: bool,
                  has_effects: bool, opt_cap: int):
    """Compute aligned byte offsets and shapes for every state and option array in the SharedMemory slab."""
    sz = encode.sizes(max_seats=max_seats)
    state_specs = [
        ("scalars", (sz["scalars"],), np.float32),
        ("context", (2,), np.int16),
        ("sets", (sz["sets"],), np.int16),
        ("set_extras", (sz["sets"], sz["set_extra"]), np.float32),
        ("maps_dyn", (max_seats, encode.N_CELLS, encode.CELL_FEATURES), np.uint8),
        ("maps_bid", (max_seats,), np.int16),
        ("priv_sets", (encode.N_PRIV_SLOTS,), np.int16),
        ("priv_positions", (encode.N_PRIV_SLOTS, 1), np.float32),
        ("priv_scalars", (encode.PRIV_SCALARS,), np.float32),
        ("counts", (), np.int32),
        ("_players", (), np.int8),
        ("_seats", (), np.int8),
    ]
    cell_key = "option_cell_ids" if compact_option_cells else "option_cells"
    cell_cols = encode.MAX_OPTION_CELLS if compact_option_cells else encode.N_CELLS
    opt_specs = [
        ("option_words", (1 + encode.OPTION_ARGS,), np.int16),
        ("option_cards", (encode.OPTION_CARDS,), np.int16),
        ("option_numbers", (encode.OPTION_NUMBERS,), np.float32),
        (cell_key, (cell_cols,), np.uint8),
        ("option_slots", (encode.OPTION_CARDS,), np.int16),
    ]
    if has_effects:
        opt_specs.append(("option_effects", (encode.LOOKAHEAD_FEATURES,), np.float32))

    layout = {"state": {}, "opt": {}}
    offset = 0

    def _align(off: int, align: int = 64) -> int:
        return (off + align - 1) & ~(align - 1)

    for name, tail_shape, dtype in state_specs:
        offset = _align(offset)
        full_shape = (groups, workers, share, *tail_shape)
        nbytes = int(np.prod(full_shape)) * np.dtype(dtype).itemsize
        layout["state"][name] = (offset, full_shape, np.dtype(dtype).str)
        offset += nbytes

    for name, tail_shape, dtype in opt_specs:
        offset = _align(offset)
        full_shape = (groups, workers, opt_cap, *tail_shape)
        nbytes = int(np.prod(full_shape)) * np.dtype(dtype).itemsize
        layout["opt"][name] = (offset, full_shape, np.dtype(dtype).str)
        offset += nbytes

    layout["total_bytes"] = _align(offset)
    layout["opt_cap"] = opt_cap
    return layout


def _attach_views(buf, layout):
    state_views = {}
    for name, (off, shape, dt_str) in layout["state"].items():
        state_views[name] = np.ndarray(shape, dtype=np.dtype(dt_str), buffer=buf, offset=off)
    opt_views = {}
    for name, (off, shape, dt_str) in layout["opt"].items():
        opt_views[name] = np.ndarray(shape, dtype=np.dtype(dt_str), buffer=buf, offset=off)
    return state_views, opt_views


def _shm_worker(pipe, shm_name, layout, worker_idx, seed, n_envs, groups, lookahead, privileged, zero_final, aux,
                maps, marine_preview, marine_draft, peaceful, mixed_seat_maps, seats, slot_states, slot_offset,
                promo_packs, gamma, turn_discount, seat_mix, rank_rewards, winner_bonus, value_width,
                map_elos, map_bias_weight, speed_bonus, speed_target_turns, speed_one_sided,
                max_seats, compact_option_cells, snapshot_prob, snapshot_vp_min, snapshot_capacity):
    shm = shared_memory.SharedMemory(name=shm_name)
    state_views, opt_views = _attach_views(shm.buf, layout)
    state_keys = [k for k in state_views if k not in ("counts", "_players", "_seats")]
    opt_keys = list(opt_views.keys())
    opt_cap = int(layout["opt_cap"])
    omit_effects = bool((not lookahead) and compact_option_cells)

    snap_bank = (
        SnapshotBank(capacity=snapshot_capacity, vp_min=snapshot_vp_min)
        if float(snapshot_prob) > 0.0 else None
    )
    envs = [
        SelfPlayEnv(
            seed * 1000 + i, zero_final, maps,
            marine_preview=marine_preview, marine_draft=marine_draft, peaceful=peaceful,
            mixed_seat_maps=mixed_seat_maps, seats=seats, promo_packs=promo_packs,
            init_rng_state=(slot_states[i]["rng_state"] if slot_states is not None else None),
            init_deals=(slot_states[i].get("deals_started", 0) if slot_states is not None else 0),
            gamma=gamma, turn_discount=turn_discount, seat_mix=seat_mix,
            rank_rewards=rank_rewards, winner_bonus=winner_bonus, value_width=value_width,
            map_elos=map_elos, map_bias_weight=map_bias_weight,
            speed_bonus=speed_bonus, speed_target_turns=speed_target_turns, speed_one_sided=speed_one_sided,
            max_seats=max_seats, snapshot_bank=snap_bank, snapshot_prob=snapshot_prob,
        )
        for i in range(n_envs)
    ]
    size = n_envs // groups
    outbox = queue.Queue()

    def send_loop():
        while True:
            msg = outbox.get()
            if msg is None:
                return
            pipe.send(msg)

    sender = threading.Thread(target=send_loop, daemon=True)
    sender.start()

    def write_view(group: int, part):
        obs_list = [
            e.observe(lookahead, privileged, compact_maps=True,
                      compact_option_cells=compact_option_cells,
                      omit_option_effects=omit_effects)
            for e in part
        ]
        sv_counts = state_views["counts"][group, worker_idx]
        sv_pl = state_views["_players"][group, worker_idx]
        sv_st = state_views["_seats"][group, worker_idx]
        total_opts = 0
        for j, (e, o) in enumerate(zip(part, obs_list)):
            c = len(o["option_words"])
            sv_counts[j] = c
            sv_pl[j] = e.player
            sv_st[j] = e.seats
            total_opts += c
            for k in state_keys:
                state_views[k][group, worker_idx, j] = o[k]
        if total_opts <= opt_cap:
            pos = 0
            for o in obs_list:
                c = len(o["option_words"])
                nxt = pos + c
                for k in opt_keys:
                    opt_views[k][group, worker_idx, pos:nxt] = o[k]
                pos = nxt
            return (group, total_opts, None)
        # Rare overflow fallback: send only option arrays through Pipe
        fallback_opts = {k: np.concatenate([o[k] for o in obs_list]) for k in opt_keys}
        return (group, total_opts, fallback_opts)

    try:
        while True:
            command, payload = pipe.recv()
            if command == "observe":
                g = int(payload)
                outbox.put(write_view(g, envs[g * size:(g + 1) * size]))
            elif command == "step":
                if len(payload) == 4:
                    g, actions, shaping, capture_mask = payload
                else:
                    g, actions, shaping = payload
                    capture_mask = None
                part = envs[g * size:(g + 1) * size]
                if capture_mask is None:
                    results = [_safe_step(e, int(a), shaping) for e, a in zip(part, actions)]
                else:
                    results = [_safe_step(e, int(a), shaping, allow_snapshot_capture=bool(cm))
                               for e, a, cm in zip(part, actions, capture_mask)]
                rewards = [(r[0], e.aux_reward) for r, e in zip(results, part)] if aux else [r[0] for r in results]
                meta = write_view(g, part)
                outbox.put((
                    meta,
                    np.array(rewards, dtype=np.float32),
                    np.array([r[1] for r in results], dtype=bool),
                    [r[2] for r in results if r[2]],
                ))
            elif command == "set_speed_target":
                val = float(payload)
                for e in envs:
                    e.speed_target_turns = val
            elif command == "sampler_state":
                outbox.put([
                    {
                        "slot": int(slot_offset + i),
                        "deals_started": int(e.deals_started),
                        "rng_state": e.seeds.getstate(),
                        "in_flight_seed": int(e.seed),
                        "in_flight_decisions": int(e.decisions),
                    }
                    for i, e in enumerate(envs)
                ])
            else:
                outbox.put(None)
                sender.join()
                pipe.close()
                return
    finally:
        shm.close()


class ShmVecEnv:
    """Drop-in zero-copy SharedMemory replacement for `VecEnv` (compact_maps + compact_option_cells)."""

    def __init__(self, workers, per_worker, seed=0, groups=1, lookahead=False, privileged=False, zero_final=False,
                 aux=False, maps=("map0",), *, marine_preview=False, marine_draft=True, peaceful=False,
                 mixed_seat_maps=False, seats=2, promo_packs=(), slot_states=None, gamma=1.0, turn_discount=True,
                 seat_mix=None, rank_rewards=False, winner_bonus=0.0, value_width=None,
                 map_elos=None, map_bias_weight=0.0, speed_bonus=0.0, speed_target_turns=38.0,
                 speed_one_sided=False, expand_maps=False, max_seats=4, compact_option_cells=True,
                 snapshot_prob=0.0, snapshot_vp_min=-18, snapshot_capacity=128):
        assert per_worker % groups == 0
        if expand_maps:
            raise ValueError("ShmVecEnv requires compact_maps (expand_maps=False)")
        max_seats = int(max_seats)
        if max_seats not in (2, 4):
            raise ValueError("max_seats must be 2 or 4")
        if max_seats == 2 and (seats != 2 or parse_seat_mix(seat_mix)):
            raise ValueError("max_seats=2 requires seats=2 and no seat_mix")
        self.max_seats = max_seats
        promo_packs = tuple(cards.parse_promo_packs(promo_packs))
        if slot_states is not None and len(slot_states) != workers * per_worker:
            raise ValueError(f"slot_states length {len(slot_states)} != {workers * per_worker}")
        self.workers = int(workers)
        self.groups = int(groups)
        self.share = per_worker // groups
        self.per_worker = int(per_worker)
        self.n = workers * per_worker
        self.n_group = workers * self.share
        self.last_seats = None
        self.expand_maps = False
        self._closed = False

        has_effects = bool(lookahead or not compact_option_cells)
        opt_cap = max(512, self.share * 128)
        self._layout = _build_layout(workers, self.share, groups, max_seats, compact_option_cells, has_effects, opt_cap)
        self._shm = shared_memory.SharedMemory(create=True, size=self._layout["total_bytes"])
        self._state_views, self._opt_views = _attach_views(self._shm.buf, self._layout)
        self._state_keys = [k for k in self._state_views if k not in ("_players", "_seats")]
        self._opt_keys = list(self._opt_views.keys())
        atexit.register(self._cleanup_shm)

        self.pipes, self.processes = [], []
        ctx = _mp_context()
        for i in range(workers):
            ours, theirs = ctx.Pipe()
            worker_slots = slot_states[i * per_worker:(i + 1) * per_worker] if slot_states is not None else None
            proc = ctx.Process(
                target=_shm_worker,
                args=(theirs, self._shm.name, self._layout, i, seed + i + 1, per_worker, groups,
                      lookahead, privileged, zero_final, aux, maps, marine_preview, marine_draft, peaceful,
                      mixed_seat_maps, seats, worker_slots, i * per_worker, promo_packs, gamma, turn_discount,
                      seat_mix, rank_rewards, winner_bonus, value_width, map_elos, map_bias_weight,
                      speed_bonus, speed_target_turns, speed_one_sided, max_seats, compact_option_cells,
                      snapshot_prob, snapshot_vp_min, snapshot_capacity),
                daemon=True,
            )
            proc.start()
            self.pipes.append(ours)
            self.processes.append(proc)

    def _read_group(self, metas):
        group = int(metas[0][0])
        # Copy contiguous state slab for `group` out of SharedMemory so subsequent worker writes never race!
        obs = {}
        for k in self._state_keys:
            arr = self._state_views[k][group]
            obs[k] = arr.reshape((self.n_group, *arr.shape[2:])).copy()
        players = self._state_views["_players"][group].reshape(self.n_group).copy()
        self.last_seats = self._state_views["_seats"][group].reshape(self.n_group).copy()

        total_m = sum(int(m[1]) for m in metas)
        for k in self._opt_keys:
            ov = self._opt_views[k][group]
            out = np.empty((total_m, *ov.shape[2:]), dtype=ov.dtype)
            pos = 0
            for w_idx, (_, m_i, fallback) in enumerate(metas):
                nxt = pos + int(m_i)
                if fallback is None:
                    out[pos:nxt] = ov[w_idx, :m_i]
                else:
                    out[pos:nxt] = fallback[k]
                pos = nxt
            obs[k] = out
        return obs, players

    def observe(self, group=0):
        for pipe in self.pipes:
            pipe.send(("observe", group))
        metas = [pipe.recv() for pipe in self.pipes]
        return self._read_group(metas)

    def send_step(self, group, actions, shaping=0.0, capture_mask=None):
        k = self.share
        for i, pipe in enumerate(self.pipes):
            if capture_mask is None:
                pipe.send(("step", (group, actions[i * k:(i + 1) * k], shaping)))
            else:
                pipe.send(("step", (group, actions[i * k:(i + 1) * k], shaping, capture_mask[i * k:(i + 1) * k])))

    def recv_step(self):
        parts = [pipe.recv() for pipe in self.pipes]
        obs, players = self._read_group([p[0] for p in parts])
        return (
            obs,
            players,
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
            [info for p in parts for info in p[3]],
        )

    def step(self, actions, shaping=0.0, group=0):
        self.send_step(group, actions, shaping)
        return self.recv_step()

    def set_speed_target(self, target_turns):
        val = float(target_turns)
        for pipe in self.pipes:
            pipe.send(("set_speed_target", val))

    def sampler_state(self):
        for pipe in self.pipes:
            pipe.send(("sampler_state", None))
        parts = [pipe.recv() for pipe in self.pipes]
        return [slot for part in parts for slot in part]

    def _cleanup_shm(self):
        if not self._closed:
            self._closed = True
            self._state_views = None
            self._opt_views = None
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=2)
        self._cleanup_shm()
