"""Self-play environment with one transition per policy decision; forced choices resolve automatically.

Two-seat games return a scalar for the actor. Three- and four-seat games return a vector in engine
seat order. Rewards combine the terminal outcome with an optional change in each seat's track lead.
"""
import json
import multiprocessing
import os
import queue
import random
import sys
import threading
from pathlib import Path

import numpy as np

from .. import bot, cards, engine as G, state as S, tables as T
from . import encode
from .elo import expected_map_baseline, parse_seat_mix, rank_scores_and_payoffs

SHAPING_SCALE = 1 / 20  # a 20-point lead on the track is worth as much as a win
MAX_DECISIONS = 2500    # a game still running after this many decisions is cut off as a draw


class SnapshotBank:
    """Worker-local ring buffer of key mid/endgame states for state-reset curriculum training."""

    BUCKET_WEIGHTS = (("endgame", 0.60), ("pre_break", 0.20), ("mid_pivot", 0.20))

    def __init__(self, capacity=128, vp_min=-18, min_pool=16, capture_prob=0.08):
        self.capacity = max(12, int(capacity))
        self.vp_min = int(vp_min)
        self.min_pool = max(1, min(int(min_pool), self.capacity))
        self.capture_prob = float(capture_prob)
        c_end = max(4, int(round(self.capacity * 0.60)))
        c_brk = max(4, int(round(self.capacity * 0.20)))
        c_mid = max(4, self.capacity - c_end - c_brk)
        self._caps = {"endgame": c_end, "pre_break": c_brk, "mid_pivot": c_mid}
        self._buckets = {"endgame": [], "pre_break": [], "mid_pivot": []}
        self._cursors = {"endgame": 0, "pre_break": 0, "mid_pivot": 0}

    def __len__(self):
        return sum(len(v) for v in self._buckets.values())

    def bucket_counts(self):
        return {k: len(v) for k, v in self._buckets.items()}

    def _put(self, bucket, snap):
        buf = self._buckets[bucket]
        cap = self._caps[bucket]
        if len(buf) < cap:
            buf.append(snap)
        else:
            idx = self._cursors[bucket] % cap
            buf[idx] = snap
            self._cursors[bucket] = idx + 1

    def maybe_capture(self, env, allow_capture=True):
        """Capture at most one snapshot per bucket per full episode at turn boundaries."""
        if not allow_capture or env.from_snapshot:
            return
        st = env.state
        if st.over or not st.stack or st.stack[-1].kind != "turn":
            return
        captured = env._captured_buckets
        need_warmup = len(self) < self.min_pool
        prob = 1.0 if need_warmup else self.capture_prob
        candidates = []
        if "endgame" not in captured and (
            st.end_by is not None or any(pl.victory_points >= self.vp_min for pl in st.players)
        ):
            candidates.append("endgame")
        if "pre_break" not in captured and st.break_pos >= T.BREAK_TRACK[st.n] - 2:
            candidates.append("pre_break")
        if "mid_pivot" not in captured and any(
            pl.conservation >= 4 and pl.turns_taken >= 10 for pl in st.players
        ):
            candidates.append("mid_pivot")
        if not candidates:
            return
        for bucket in candidates:
            if prob >= 1.0 or env.seeds.random() < prob:
                self._put(bucket, S.clone(st))
                captured.add(bucket)

    def sample(self, rng):
        avail = [(b, w) for b, w in self.BUCKET_WEIGHTS if self._buckets[b]]
        if not avail:
            return None, None
        total = sum(w for _, w in avail)
        r = rng.random() * total
        acc = 0.0
        chosen = avail[-1][0]
        for b, w in avail:
            acc += w
            if r <= acc:
                chosen = b
                break
        buf = self._buckets[chosen]
        return chosen, S.clone(buf[rng.randrange(len(buf))])


def lead(state, p):
    return (bot.track_value(state.players[p]) - bot.track_value(state.players[1 - p])) * SHAPING_SCALE


def seat_potentials(state):
    scores = np.array([bot.track_value(player) for player in state.players], dtype=np.float32)
    return (scores - (scores.sum() - scores) / (state.n - 1)) * SHAPING_SCALE


def seat_outcomes(state, *, rank_rewards=False, winner_bonus=0.0, map_elos=None, map_bias_weight=0.0,
                  speed_bonus=0.0, speed_target_turns=38.0, speed_one_sided=False):
    if rank_rewards:
        scores = [player.victory_points for player in state.players]
        supports = [player.projects_supported for player in state.players]
        reward = rank_scores_and_payoffs(scores, supports, winner_bonus=winner_bonus)[0]
    else:
        reward = np.zeros(state.n, dtype=np.float32)
        winners = G.winners(state)
        if len(winners) < state.n:
            reward.fill(-1)
            reward[winners] = 1
            if speed_bonus and len(winners) > 0:
                avg_turns = float(np.mean([player.turns_taken for player in state.players]))
                raw = (float(speed_target_turns) - avg_turns) / 10.0
                if speed_one_sided:
                    bonus = float(speed_bonus) * max(0.0, min(1.0, raw))
                    if bonus > 0.0:
                        reward = reward.copy()
                        reward[winners] += bonus / len(winners)
                else:
                    bonus = float(speed_bonus) * max(-1.0, min(1.0, raw))
                    loser_count = state.n - len(winners)
                    reward = reward.copy()
                    reward[winners] += bonus / len(winners)
                    loser_mask = np.ones(state.n, dtype=bool)
                    loser_mask[winners] = False
                    reward[loser_mask] -= bonus / loser_count
    if map_elos and map_bias_weight:
        seat_maps = [state.map_name_for(idx) for idx in range(state.n)]
        bias = expected_map_baseline(seat_maps, map_elos, winner_bonus=winner_bonus)
        reward = reward - float(map_bias_weight) * bias
    return reward


def _padded_potentials(state, width):
    out = np.zeros(width, dtype=np.float32)
    out[:state.n] = seat_potentials(state)
    return out


def _to_tuple_rng_state(state):
    """Ensure random.Random RNG state loaded from JSON/torch uses tuples as required by setstate()."""
    if isinstance(state, (list, tuple)):
        return tuple(_to_tuple_rng_state(item) for item in state)
    return state


class SelfPlayEnv:
    def __init__(self, seed, zero_final=False, maps=("map0",), *, marine_preview=False,
                 marine_draft=True, peaceful=False, mixed_seat_maps=False, seat_maps=None, seats=2,
                 promo_packs=(), init_rng_state=None, init_deals=0, gamma=1.0, turn_discount=True,
                 seat_mix=None, rank_rewards=False, winner_bonus=0.0, value_width=None,
                 map_elos=None, map_bias_weight=0.0, speed_bonus=0.0, speed_target_turns=38.0,
                 speed_one_sided=False, max_seats=4, snapshot_bank=None, snapshot_prob=0.0):
        # zero_final: the shaping potential (the lead) counts as 0 once the game is over, so a game's
        # discounted shaping rewards sum to minus the starting lead and the return is the win/loss alone;
        # the shaping still rewards gaining the lead during the game (Ng, Harada & Russell 1999).
        self.zero_final = zero_final
        self.gamma = float(gamma)
        self.turn_discount = bool(turn_discount)
        self.maps = tuple(dict.fromkeys(maps))
        self.marine_preview = marine_preview
        self.marine_draft = marine_draft
        self.peaceful = peaceful
        self.mixed_seat_maps = mixed_seat_maps
        self.fixed_seat_maps = tuple(seat_maps) if seat_maps is not None else None
        self.seat_mix = parse_seat_mix(seat_mix)
        self.seats = max(self.seat_mix) if self.seat_mix else seats
        self.rank_rewards = bool(rank_rewards)
        self.winner_bonus = float(winner_bonus)
        self.map_elos = dict(map_elos) if map_elos else None
        self.map_bias_weight = float(map_bias_weight)
        self.speed_bonus = float(speed_bonus)
        self.speed_target_turns = float(speed_target_turns)
        self.speed_one_sided = bool(speed_one_sided)
        if value_width is None:
            self.value_width = 4 if self.seat_mix else (seats if seats > 2 else 1)
        else:
            self.value_width = int(value_width)
        self.vector_rewards = bool(self.seat_mix or self.seats > 2 or self.value_width > 1)
        self.promo_packs = tuple(cards.parse_promo_packs(promo_packs))
        self.max_seats = int(max_seats)
        if self.max_seats not in (2, 4):
            raise ValueError("max_seats must be 2 or 4")
        if self.max_seats == 2 and (seats != 2 or self.seat_mix):
            raise ValueError("max_seats=2 requires seats=2 and no seat_mix")
        if seats not in (2, 3, 4):
            raise ValueError("PPO supports 2–4 seats")
        if self.seat_mix and self.fixed_seat_maps is not None:
            raise ValueError("seat_mix cannot be combined with fixed seat_maps")
        if self.fixed_seat_maps is not None and len(self.fixed_seat_maps) != seats:
            raise ValueError("seat map assignments must match the number of seats")
        req_maps = max(self.seat_mix) if self.seat_mix else seats
        if self.mixed_seat_maps and self.fixed_seat_maps is None and len(self.maps) < req_maps:
            raise ValueError("mixed seat maps require one distinct map per seat")
        self.map_name = self.maps[0]
        self.aux_reward = 0.0
        self.snapshot_bank = snapshot_bank
        self.snapshot_prob = float(snapshot_prob)
        self.from_snapshot = False
        self.snapshot_bucket = None
        self._captured_buckets = set()
        self.deals_started = int(init_deals)
        self.seeds = random.Random(seed)
        if init_rng_state is not None:
            self.seeds.setstate(_to_tuple_rng_state(init_rng_state))
        self.reset()

    def reset(self):
        self.deals_started += 1
        self.seed = self.seeds.randrange(2 ** 31)
        self._captured_buckets = set()
        if (self.snapshot_bank is not None and self.snapshot_prob > 0.0
                and len(self.snapshot_bank) >= self.snapshot_bank.min_pool
                and self.seeds.random() < self.snapshot_prob):
            bucket, st = self.snapshot_bank.sample(self.seeds)
            if st is not None:
                # Re-shuffle unknown deck order (determinization) so policy cannot memorize fixed draws.
                self.seeds.shuffle(st.deck)
                if hasattr(st, "_enc_deck_cache"):
                    delattr(st, "_enc_deck_cache")
                st.rng = random.Random(self.seed)
                st.log = None
                st.cache_options = True
                st.cached_options = None
                st._cached_legal = None
                self.state = st
                self.seats = st.n
                self.map_name = st.map_name
                self.seat_maps = st.seat_maps or None
                self.from_snapshot = True
                self.snapshot_bucket = bucket
                self.history = []
                self.decisions = 0
                self.actions = dict.fromkeys(T.ACTIONS, 0)
                self.xtoken_actions = 0
                self.xtoken_slot_sum = 0
                self._advance()
                return
        self.from_snapshot = False
        self.snapshot_bucket = None
        if self.seat_mix:
            self.seats = self.seeds.choices(list(self.seat_mix), weights=list(self.seat_mix.values()), k=1)[0]
        self.seat_maps = self.fixed_seat_maps
        if self.mixed_seat_maps and self.seat_maps is None:
            self.seat_maps = tuple(self.seeds.sample(self.maps, self.seats))
        if self.seat_maps is not None:
            self.map_name = self.seat_maps[0]
        elif len(self.maps) > 1:  # drawn only then, so single-map runs keep their old deals
            self.map_name = self.seeds.choice(self.maps)
        self.history = []  # option indices chosen so far: with the seed and map, enough to replay the game
        self.state = self._new_game()
        self.state.log = None
        self.state.cache_options = True
        self.decisions = 0
        self.actions = dict.fromkeys(T.ACTIONS, 0)
        self.xtoken_actions = 0
        self.xtoken_slot_sum = 0
        self._advance()

    def _new_game(self):
        return G.new_game(self.seats, seed=self.seed, map_name=self.map_name, marine_preview=self.marine_preview,
                          marine_draft=self.marine_draft, peaceful=self.peaceful, seat_maps=self.seat_maps,
                          promo_packs=self.promo_packs)

    def _advance(self):
        """Take forced decisions until a real choice (or the end of the game)."""
        state = self.state
        while not state.over:
            self.options = G.legal_options(state)
            if len(self.options) > 1:
                return
            self._count(self.options[0])
            G.step(state, self.options[0])

    def _count(self, option):
        if option.key[0] == "act":
            self.actions[option.key[1]] += 1
        elif option.key[0] == "xtoken":
            self.xtoken_actions += 1
            if self.state.stack:
                pl = self.state.players[self.player]
                if option.key[1] in pl.slots:
                    self.xtoken_slot_sum += pl.action_power(option.key[1])

    @property
    def player(self):
        return self.state.stack[-1].player

    def observe(self, lookahead=False, privileged=False, compact_maps=False, compact_option_cells=False,
                omit_option_effects=False):
        return encode.observe(
            self.state, self.options, lookahead, privileged,
            compact_maps=compact_maps, max_seats=self.max_seats,
            compact_option_cells=compact_option_cells,
            omit_option_effects=omit_option_effects,
        )

    def step(self, index, shaping=0.0, allow_snapshot_capture=True):
        """Returns (reward, done, info). On done the next game has started.
        With shaping=None the reward comes in two parts, (win/loss, change in lead), each from the side of
        the player who decided, so a caller can apply its own shaping weight (the league does, per agent)."""
        state, p = self.state, self.player
        parts = shaping is None
        vector_mode = self.vector_rewards
        if vector_mode and parts:
            raise ValueError("per-agent shaping is only implemented for two-seat scalar rewards")
        before = 0.0
        if shaping or parts:
            before = _padded_potentials(state, self.value_width) if vector_mode else lead(state, p)
        self.history.append(index)
        self._count(self.options[index])
        G.step_trusted(state, self.options[index])
        self.decisions += 1
        self._advance()
        done = state.over or self.decisions >= MAX_DECISIONS
        if not done and self.snapshot_bank is not None:
            self.snapshot_bank.maybe_capture(self, allow_capture=allow_snapshot_capture)
        removed = 0.0  # the final lead that zero_final leaves out of this step's shaping
        if done:
            gamma_step = self.gamma
        else:
            boundary = (self.player != p) or (state.stack[-1].kind == "turn")
            gamma_step = self.gamma if (not self.turn_discount or boundary) else 1.0
        if shaping or parts:
            after = _padded_potentials(state, self.value_width) if vector_mode else lead(state, p)
            if done and self.zero_final:
                removed, after = after, (np.zeros(self.value_width, dtype=np.float32) if vector_mode else 0.0)
            change = gamma_step * after - before
        else:
            change = np.zeros(self.value_width, dtype=np.float32) if vector_mode else 0.0
        if vector_mode:
            reward = np.zeros(self.value_width, dtype=np.float32)
            reward[:state.n] += shaping * change[:state.n]
        else:
            reward = 0.0 if parts else shaping * change
        if done:
            info = {
                "seed": int(self.seed),
                "deal": int(self.deals_started),
                "decisions": int(self.decisions),
                "turns": round(float(np.mean([pl.turns_taken for pl in state.players])), 2),
                "finished": bool(state.over),
                "truncated": bool(not state.over),
                "crashed": False,
                "seats": int(state.n),
                "scores": [int(pl.victory_points) for pl in state.players],
                "support_counts": [int(pl.projects_supported) for pl in state.players],
                "winners": [int(w) for w in G.winners(state)] if state.over else [],
                "actions": self.actions,
                "xtoken_count": int(self.xtoken_actions),
                "xtoken_slot_sum": int(self.xtoken_slot_sum),
                "seat_maps": tuple(state.map_name_for(idx) for idx in range(state.n)),
                "from_snapshot": bool(self.from_snapshot),
                "snapshot_bucket": self.snapshot_bucket,
            }
            if state.over:
                outcomes = seat_outcomes(
                    state,
                    rank_rewards=self.rank_rewards,
                    winner_bonus=self.winner_bonus,
                    map_elos=self.map_elos,
                    map_bias_weight=self.map_bias_weight,
                    speed_bonus=self.speed_bonus,
                    speed_target_turns=self.speed_target_turns,
                    speed_one_sided=self.speed_one_sided,
                )
                info["outcomes"] = outcomes.tolist()
                if vector_mode:
                    reward[:state.n] += outcomes
                else:
                    reward += float(outcomes[p])
            # the same step's reward without zero_final (so its game return is win + margin/20), for an
            # auxiliary value head; equal to reward when zero_final is off
            if vector_mode:
                aux_r = reward.copy()
                if shaping:
                    aux_r[:state.n] += shaping * gamma_step * removed[:state.n]
                self.aux_reward = aux_r
            else:
                self.aux_reward = reward + (0.0 if parts else shaping * gamma_step * removed)
            self.reset()
            if parts:
                return (reward, change), True, info
            return reward, True, info
        self.aux_reward = reward.copy() if vector_mode else reward
        return ((0.0, change) if parts else reward), False, None


CRASHES = Path(__file__).resolve().parent.parent.parent / "experiments" / "crashes"


def _safe_step(env, index, shaping, allow_snapshot_capture=True):
    """An engine error must not end a training run: save how to replay the game, start a new one."""
    try:
        return env.step(index, shaping, allow_snapshot_capture=allow_snapshot_capture)
    except Exception as error:  # noqa: BLE001
        ep_seed = int(env.seed)
        ep_deal = int(env.deals_started)
        ep_decisions = int(env.decisions)
        ep_seats = int(env.seats)
        ep_from_snap = bool(env.from_snapshot)
        ep_snap_bucket = env.snapshot_bucket
        ep_maps = tuple(env.state.map_name_for(idx) for idx in range(env.seats))
        CRASHES.mkdir(parents=True, exist_ok=True)
        with (CRASHES / "crashes.jsonl").open("a") as log:
            log.write(json.dumps({"error": repr(error), "seed": ep_seed, "map": env.map_name,
                                  "choices": env.history, "marine_preview": env.marine_preview,
                                  "marine_draft": env.marine_draft, "peaceful": env.peaceful,
                                  "promo_packs": env.promo_packs,
                                  "seat_maps": env.seat_maps, "seats": env.seats,
                                  "from_snapshot": ep_from_snap, "snapshot_bucket": ep_snap_bucket}) + "\n")
        env.reset()
        crash_info = {
            "seed": ep_seed,
            "deal": ep_deal,
            "decisions": ep_decisions,
            "finished": False,
            "truncated": False,
            "crashed": True,
            "seats": ep_seats,
            "scores": [0] * ep_seats,
            "support_counts": [0] * ep_seats,
            "winners": [],
            "seat_maps": ep_maps,
            "from_snapshot": ep_from_snap,
            "snapshot_bucket": ep_snap_bucket,
            "error": repr(error),
        }
        if env.vector_rewards:
            env.aux_reward = np.zeros(env.value_width, dtype=np.float32)
            return env.aux_reward.copy(), True, crash_info
        env.aux_reward = 0.0
        return ((0.0, 0.0) if shaping is None else 0.0), True, crash_info


def _worker(pipe, seed, n_envs, groups, lookahead=False, privileged=False, zero_final=False, aux=False,
            maps=("map0",), marine_preview=False, marine_draft=True, peaceful=False, mixed_seat_maps=False, seats=2,
            slot_states=None, slot_offset=0, promo_packs=(), gamma=1.0, turn_discount=True,
            seat_mix=None, rank_rewards=False, winner_bonus=0.0, value_width=None,
            map_elos=None, map_bias_weight=0.0, speed_bonus=0.0, speed_target_turns=38.0, speed_one_sided=False,
            max_seats=4, compact_option_cells=False, snapshot_prob=0.0, snapshot_vp_min=-18, snapshot_capacity=128):
    """Steps its games on command. Games are split into `groups` that are stepped separately, so the
    main process can choose moves for one group while this process plays the other. Results go out
    through a sending thread, so stepping the next group does not wait for the main process to read."""
    snap_bank = (
        SnapshotBank(capacity=snapshot_capacity, vp_min=snapshot_vp_min)
        if float(snapshot_prob) > 0.0 else None
    )
    envs = [
        SelfPlayEnv(
            seed * 1000 + i,
            zero_final,
            maps,
            marine_preview=marine_preview,
            marine_draft=marine_draft,
            peaceful=peaceful,
            mixed_seat_maps=mixed_seat_maps,
            seats=seats,
            promo_packs=promo_packs,
            init_rng_state=(slot_states[i]["rng_state"] if slot_states is not None else None),
            init_deals=(slot_states[i].get("deals_started", 0) if slot_states is not None else 0),
            gamma=gamma,
            turn_discount=turn_discount,
            seat_mix=seat_mix,
            rank_rewards=rank_rewards,
            winner_bonus=winner_bonus,
            value_width=value_width,
            map_elos=map_elos,
            map_bias_weight=map_bias_weight,
            speed_bonus=speed_bonus,
            speed_target_turns=speed_target_turns,
            speed_one_sided=speed_one_sided,
            max_seats=max_seats,
            snapshot_bank=snap_bank,
            snapshot_prob=snapshot_prob,
        )
        for i in range(n_envs)
    ]
    size = n_envs // groups
    outbox = queue.Queue()

    def send_loop():
        while True:
            message = outbox.get()
            if message is None:
                return
            pipe.send(message)

    sender = threading.Thread(target=send_loop, daemon=True)
    sender.start()

    omit_effects = bool((not lookahead) and compact_option_cells)

    def view(part):
        return (encode.collate([e.observe(lookahead, privileged, compact_maps=True,
                                          compact_option_cells=compact_option_cells,
                                          omit_option_effects=omit_effects) for e in part]),
                np.array([e.player for e in part], dtype=np.int8),
                np.array([e.seats for e in part], dtype=np.int8))

    while True:
        command, payload = pipe.recv()
        if command == "observe":
            outbox.put(view(envs[payload * size:(payload + 1) * size]))
        elif command == "step":
            if len(payload) == 4:
                group, actions, shaping, capture_mask = payload
            else:
                group, actions, shaping = payload
                capture_mask = None
            part = envs[group * size:(group + 1) * size]
            if capture_mask is None:
                results = [_safe_step(e, int(a), shaping) for e, a in zip(part, actions)]
            else:
                results = [_safe_step(e, int(a), shaping, allow_snapshot_capture=bool(cm))
                           for e, a, cm in zip(part, actions, capture_mask)]
            # with aux, each reward is the pair (reward, auxiliary reward), see SelfPlayEnv.aux_reward
            rewards = [(r[0], e.aux_reward) for r, e in zip(results, part)] if aux else [r[0] for r in results]
            outbox.put((view(part), np.array(rewards, dtype=np.float32),
                        np.array([r[1] for r in results], dtype=bool), [r[2] for r in results if r[2]]))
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


def _join(batches):
    out = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    return out


def replay(seed, choices, map_name="map0", *, marine_preview=False, marine_draft=True, peaceful=False,
           seat_maps=None, seats=None, promo_packs=()):
    """The game from a crash record, stopped just before its last choice. Returns (env, last index)."""
    env = SelfPlayEnv(0, maps=(map_name,), marine_preview=marine_preview, marine_draft=marine_draft,
                      peaceful=peaceful, seat_maps=seat_maps, seats=seats or (len(seat_maps) if seat_maps else 2),
                      promo_packs=promo_packs)
    env.seed, env.history, env.decisions = seed, [], 0
    env.state = env._new_game()
    env.state.log = None
    env.state.cache_options = True
    env._advance()
    for index in choices[:-1]:
        env.step(index)
    return env, choices[-1]


def _mp_context():
    """Prefer spawn on Windows and ROCm/initialized-CUDA hosts to avoid forking GPU contexts."""
    if os.name == "nt":
        return multiprocessing.get_context("spawn")
    torch = sys.modules.get("torch")
    if torch is not None and (getattr(torch.version, "hip", None) or torch.cuda.is_initialized()):
        return multiprocessing.get_context("spawn")
    return multiprocessing.get_context()


class VecEnv:
    """`workers` processes with `per_worker` games each. The games form `groups` groups (each worker
    holds an equal share of every group); a group is stepped with send_step then recv_step, so the
    caller can work on one group while the workers step another."""

    def __init__(self, workers, per_worker, seed=0, groups=1, lookahead=False, privileged=False, zero_final=False,
                 aux=False, maps=("map0",), *, marine_preview=False, marine_draft=True, peaceful=False,
                 mixed_seat_maps=False, seats=2, promo_packs=(), slot_states=None, gamma=1.0, turn_discount=True,
                 seat_mix=None, rank_rewards=False, winner_bonus=0.0, value_width=None,
                 map_elos=None, map_bias_weight=0.0, speed_bonus=0.0, speed_target_turns=38.0,
                 speed_one_sided=False, expand_maps=True, max_seats=4, compact_option_cells=False,
                 snapshot_prob=0.0, snapshot_vp_min=-18, snapshot_capacity=128):
        assert per_worker % groups == 0
        max_seats = int(max_seats)
        if max_seats not in (2, 4):
            raise ValueError("max_seats must be 2 or 4")
        if max_seats == 2 and (seats != 2 or parse_seat_mix(seat_mix)):
            raise ValueError("max_seats=2 requires seats=2 and no seat_mix")
        self.max_seats = max_seats
        promo_packs = tuple(cards.parse_promo_packs(promo_packs))
        if slot_states is not None and len(slot_states) != workers * per_worker:
            raise ValueError(f"slot_states length {len(slot_states)} != {workers * per_worker}")
        self.pipes, self.processes = [], []
        self.groups, self.share = groups, per_worker // groups
        self.per_worker, self.n = per_worker, workers * per_worker
        self.n_group = workers * self.share
        self.last_seats = None
        self.expand_maps = bool(expand_maps)
        ctx = _mp_context()
        for i in range(workers):
            ours, theirs = ctx.Pipe()
            worker_slots = slot_states[i * per_worker:(i + 1) * per_worker] if slot_states is not None else None
            process = ctx.Process(target=_worker,
                                  args=(theirs, seed + i + 1, per_worker, groups, lookahead, privileged, zero_final,
                                        aux, maps, marine_preview, marine_draft, peaceful, mixed_seat_maps, seats,
                                        worker_slots, i * per_worker, promo_packs, gamma, turn_discount,
                                        seat_mix, rank_rewards, winner_bonus, value_width,
                                        map_elos, map_bias_weight, speed_bonus, speed_target_turns, speed_one_sided,
                                        max_seats, compact_option_cells,
                                        snapshot_prob, snapshot_vp_min, snapshot_capacity),
                                  daemon=True)
            process.start()
            self.pipes.append(ours)
            self.processes.append(process)

    def _join_obs(self, obs_parts):
        joined = _join(obs_parts)
        return encode.expand_maps(joined) if self.expand_maps else joined

    def observe(self, group=0):
        for pipe in self.pipes:
            pipe.send(("observe", group))
        parts = [pipe.recv() for pipe in self.pipes]
        self.last_seats = np.concatenate([p[2] for p in parts])
        return self._join_obs([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def send_step(self, group, actions, shaping=0.0, capture_mask=None):
        k = self.share
        for i, pipe in enumerate(self.pipes):
            if capture_mask is None:
                pipe.send(("step", (group, actions[i * k:(i + 1) * k], shaping)))
            else:
                pipe.send(("step", (group, actions[i * k:(i + 1) * k], shaping, capture_mask[i * k:(i + 1) * k])))

    def recv_step(self):
        """Results of the oldest group sent: (observations, players to decide, rewards, dones, infos)."""
        parts = [pipe.recv() for pipe in self.pipes]
        self.last_seats = np.concatenate([p[0][2] for p in parts])
        return (self._join_obs([p[0][0] for p in parts]), np.concatenate([p[0][1] for p in parts]),
                np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                [info for p in parts for info in p[3]])

    def step(self, actions, shaping=0.0, group=0):
        self.send_step(group, actions, shaping)
        return self.recv_step()

    def set_speed_target(self, target_turns):
        """Update speed_target_turns across all worker environments."""
        val = float(target_turns)
        for pipe in self.pipes:
            pipe.send(("set_speed_target", val))

    def sampler_state(self):
        """Snapshot per-slot deal RNG state and current in-flight deal metadata across all workers."""
        for pipe in self.pipes:
            pipe.send(("sampler_state", None))
        parts = [pipe.recv() for pipe in self.pipes]
        return [slot for part in parts for slot in part]

    def close(self):
        for pipe in self.pipes:
            pipe.send(("close", None))
        for process in self.processes:
            process.join(timeout=2)
