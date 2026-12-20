"""Mixed 2-to-4 player zero-sum rank payoffs, online Elo tracker, and per-map Elo bias."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _payoff_slots(n: int, winner_bonus: float) -> tuple[np.ndarray, float]:
    slots = np.arange(n, dtype=np.float64)
    base_borda = 1.0 - 2.0 * slots / (n - 1)
    bonus_vec = np.zeros(n, dtype=np.float64)
    if n >= 3 and winner_bonus > 0.0:
        bonus_vec[0] = 1.0
        bonus_vec[1:] = -1.0 / (n - 1)
    raw = base_borda + winner_bonus * bonus_vec
    scale = 1.0 / math.sqrt(float(np.mean(raw ** 2)))
    return raw * scale, scale


def load_map_elos(path) -> dict[str, float]:
    """Load a 25-map Elo table (standings_25.json or {map: elo} dict) centered at mean 1500."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, dict) and isinstance(doc.get("standings"), list):
        raw = {str(r["map"]): float(r["elo"]) for r in doc["standings"] if "map" in r and "elo" in r}
    elif isinstance(doc, dict):
        raw = {str(k): float(v) for k, v in doc.items()}
    else:
        raise ValueError(f"unsupported map Elo JSON format in {path}")
    if not raw:
        raise ValueError(f"empty map Elo table in {path}")
    mean = sum(raw.values()) / len(raw)
    return {m: 1500.0 + (v - mean) for m, v in raw.items()}


def pairwise_expected_scores(ratings: np.ndarray | list[float]) -> np.ndarray:
    """Mean pairwise logistic win probability of each seat against the other N-1 seats (sums to N/2)."""
    r = np.asarray(ratings, dtype=np.float64)
    n = len(r)
    exp = np.zeros(n, dtype=np.float64)
    for i in range(n):
        total = 0.0
        for j in range(n):
            if i != j:
                total += 1.0 / (1.0 + 10.0 ** ((r[j] - r[i]) / 400.0))
        exp[i] = total / (n - 1)
    return exp


def expected_map_baseline(
    seat_maps: list[str] | tuple[str, ...],
    map_elos: dict[str, float] | None,
    *,
    winner_bonus: float = 0.30,
) -> np.ndarray:
    """Zero-sum expected RL payoff per seat induced strictly by initial map Elos."""
    n = len(seat_maps)
    if not map_elos or n < 2:
        return np.zeros(n, dtype=np.float32)
    r = np.array([float(map_elos.get(m, 1500.0)) for m in seat_maps], dtype=np.float64)
    exp = pairwise_expected_scores(r)
    _, scale = _payoff_slots(n, float(winner_bonus))
    return (scale * 2.0 * (exp - 0.5)).astype(np.float32)


def parse_seat_mix(spec) -> dict[int, float]:
    """Parse a seat mix spec like '2:0.25,3:0.35,4:0.40' or mapping into normalized {seats: prob}."""
    if spec is None or spec == "":
        return {}
    raw: dict[int, float] = {}
    if isinstance(spec, dict):
        items = spec.items()
    else:
        items = []
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"invalid seat-mix entry {part!r}; expected 'seats:weight'")
            k, v = part.split(":", 1)
            items.append((k.strip(), v.strip()))
    for k, v in items:
        seats = int(k)
        weight = float(v)
        if seats not in (2, 3, 4):
            raise ValueError(f"unsupported seat count {seats} in seat mix (expected 2, 3, or 4)")
        if weight <= 0.0 or not math.isfinite(weight):
            raise ValueError(f"seat-mix weight must be positive finite for seats={seats}, got {weight}")
        raw[seats] = raw.get(seats, 0.0) + weight
    if not raw:
        raise ValueError("empty seat mix")
    total = sum(raw.values())
    return {s: w / total for s, w in sorted(raw.items())}


def rank_scores_and_payoffs(
    scores,
    support_counts=None,
    *,
    winner_bonus: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Compute zero-sum RL payoffs (unit variance) and Elo scores (mean 0.5) for 2-4 player games.

    Returns ``(rl_payoffs, elo_scores, ranks_1based)`` aligned with the input seat order.
    Ties (matching both ``scores[i]`` and ``support_counts[i]``) share the mean of their rank slots,
    preserving strict zero-sum for ``rl_payoffs`` and strict sum ``n / 2`` for ``elo_scores``.
    """
    n = len(scores)
    if n < 2:
        raise ValueError(f"at least 2 players required, got {n}")
    supports = [0] * n if support_counts is None else [int(x) for x in support_counts]
    if len(supports) != n:
        raise ValueError("support_counts length mismatch")
    bonus = float(winner_bonus)
    if bonus < 0.0 or not math.isfinite(bonus):
        raise ValueError(f"winner_bonus must be finite >= 0, got {winner_bonus}")

    slots = np.arange(n, dtype=np.float64)
    slot_payoff, _ = _payoff_slots(n, bonus)
    bonus_vec = np.zeros(n, dtype=np.float64)
    if n >= 3 and bonus > 0.0:
        bonus_vec[0] = 1.0
        bonus_vec[1:] = -1.0 / (n - 1)

    base_elo = 1.0 - slots / (n - 1)
    slot_elo = base_elo + 0.5 * bonus * bonus_vec

    order = sorted(range(n), key=lambda i: (int(scores[i]), int(supports[i])), reverse=True)
    rl_out = np.zeros(n, dtype=np.float32)
    elo_out = np.zeros(n, dtype=np.float64)
    ranks = [0.0] * n

    pos = 0
    while pos < n:
        end = pos + 1
        key = (int(scores[order[pos]]), int(supports[order[pos]]))
        while end < n and (int(scores[order[end]]), int(supports[order[end]])) == key:
            end += 1
        avg_payoff = float(slot_payoff[pos:end].mean())
        avg_elo = float(slot_elo[pos:end].mean())
        avg_rank = 1.0 + 0.5 * (pos + end - 1)
        for idx in order[pos:end]:
            rl_out[idx] = avg_payoff
            elo_out[idx] = avg_elo
            ranks[idx] = avg_rank
        pos = end

    return rl_out, elo_out, ranks


class MultiPlayerElo:
    """Online 2-4 player Elo tracker with pinned anchor IDs and PFSP weighting."""

    def __init__(self, initial_elo: float = 1500.0, anchors=(), base_ratings: dict[str, float] | None = None):
        self.initial_elo = float(initial_elo)
        self.ratings: dict[str, float] = {}
        self.base_ratings: dict[str, float] = {k: float(v) for k, v in (base_ratings or {}).items()}
        for k, v in self.base_ratings.items():
            self.ratings[k] = float(v)
        self.games: dict[str, int] = {k: 0 for k in self.base_ratings}
        self.firsts: dict[str, float] = {k: 0.0 for k in self.base_ratings}
        self.anchors: set[str] = set(anchors)
        for aid in self.anchors:
            self.ensure(aid)

    def ensure(self, ctrl_id: str, rating: float | None = None) -> float:
        if ctrl_id not in self.ratings:
            self.ratings[ctrl_id] = self.initial_elo if rating is None else float(rating)
            self.games[ctrl_id] = 0
            self.firsts[ctrl_id] = 0.0
        return self.ratings[ctrl_id]

    def snapshot_rating(self, target_id: str, from_id: str = "live") -> float:
        src = self.ratings.get(from_id, self.initial_elo)
        self.ratings[target_id] = float(src)
        self.games.setdefault(target_id, 0)
        self.firsts.setdefault(target_id, 0.0)
        return self.ratings[target_id]

    def expected_scores(self, controllers: list[str] | tuple[str, ...]) -> np.ndarray:
        r = np.array([self.ensure(c) for c in controllers], dtype=np.float64)
        return pairwise_expected_scores(r)

    def record_game(
        self,
        controllers: list[str] | tuple[str, ...],
        scores,
        support_counts=None,
        *,
        winner_bonus: float = 0.30,
        k_live: float = 24.0,
        live_id: str = "live",
        k_default: float = 0.0,
        k_map: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], list[float]]:
        """Update Elo ratings for one completed 2-4 player game.

        Anchors in ``self.anchors`` always use ``K = 0``. By default only ``live_id`` moves
        (single-sided tracking against a stable frozen pool), preventing rating drift.
        """
        n = len(controllers)
        _, elo_scores, ranks = rank_scores_and_payoffs(
            scores, support_counts, winner_bonus=winner_bonus
        )
        exp = self.expected_scores(controllers)
        min_rank = min(ranks)
        n_winners = sum(1 for rk in ranks if rk == min_rank)

        deltas: dict[str, float] = {}
        for i, ctrl in enumerate(controllers):
            self.games[ctrl] = self.games.get(ctrl, 0) + 1
            if ranks[i] == min_rank:
                self.firsts[ctrl] = self.firsts.get(ctrl, 0.0) + (1.0 / n_winners)
            if ctrl in self.anchors:
                k_val = 0.0
            elif k_map is not None and ctrl in k_map:
                k_val = float(k_map[ctrl])
            elif ctrl == live_id:
                k_val = float(k_live)
            else:
                k_val = float(k_default)
            delta = k_val * float(elo_scores[i] - exp[i])
            if delta != 0.0:
                deltas[ctrl] = deltas.get(ctrl, 0.0) + delta

        for ctrl, delta in deltas.items():
            self.ratings[ctrl] = self.ratings.get(ctrl, self.initial_elo) + delta
        return deltas, ranks

    def pfsp_weights(
        self,
        live_id: str,
        candidates: list[str] | tuple[str, ...],
        *,
        power: float = 2.0,
        even_share: float = 0.20,
    ) -> np.ndarray:
        """Mix hard-opponent PFSP ``(1 - p)^power`` with close-Elo pairing around ``p=0.5``."""
        m = len(candidates)
        if m == 0:
            return np.zeros(0, dtype=np.float64)
        r_live = self.ensure(live_id)
        p = np.array(
            [1.0 / (1.0 + 10.0 ** ((self.ensure(c) - r_live) / 400.0)) for c in candidates],
            dtype=np.float64,
        )
        hard = (1.0 - p) ** float(power)
        hard = hard / hard.sum() if hard.sum() > 0 else np.full(m, 1.0 / m)
        close = np.exp(-((p - 0.5) ** 2) / 0.08)
        close = close / close.sum() if close.sum() > 0 else np.full(m, 1.0 / m)
        mix = (1.0 - float(even_share)) * hard + float(even_share) * close
        return mix / mix.sum()

    def leaderboard(self) -> list[dict]:
        rows = []
        for cid, elo in self.ratings.items():
            g = self.games.get(cid, 0)
            base = self.base_ratings.get(cid)
            rows.append({
                "id": cid,
                "elo": round(float(elo), 2),
                "base_elo": round(float(base), 2) if base is not None else None,
                "delta_base": round(float(elo) - float(base), 2) if base is not None else None,
                "games": int(g),
                "first_rate": round(float(self.firsts.get(cid, 0.0) / g), 4) if g else None,
                "anchor": cid in self.anchors,
            })
        rows.sort(key=lambda r: r["elo"], reverse=True)
        return rows

    def to_dict(self) -> dict:
        return {
            "initial_elo": self.initial_elo,
            "ratings": {k: float(v) for k, v in self.ratings.items()},
            "base_ratings": {k: float(v) for k, v in self.base_ratings.items()},
            "games": {k: int(v) for k, v in self.games.items()},
            "firsts": {k: float(v) for k, v in self.firsts.items()},
            "anchors": sorted(self.anchors),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultiPlayerElo":
        obj = cls(
            initial_elo=data.get("initial_elo", 1500.0),
            anchors=data.get("anchors", ()),
            base_ratings=data.get("base_ratings"),
        )
        for k, v in (data.get("ratings") or {}).items():
            obj.ratings[k] = float(v)
        for k, v in (data.get("games") or {}).items():
            obj.games[k] = int(v)
        for k, v in (data.get("firsts") or {}).items():
            obj.firsts[k] = float(v)
        return obj
