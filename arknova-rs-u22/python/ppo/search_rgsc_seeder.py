#!/usr/bin/env python3
"""Search-State-Seeded 2D-RGSC Seeder & Fail-Closed Guardrails (`Arkos 2.2` Step 0B).

Implements the V2.1 Search-State-Seeded 2D-RGSC pipeline:
  1. **Zero `v7_turbo` Contamination (Fail-Closed)**: Rejects ANY `v7_turbo` source tag, path,
     preset, OR heuristic config fingerprint (`race_eps > 0`, `sub_horizon_turns > 0`,
     `top_two_racing == True`, `cand_cum_prob > 0`, `min_cand_prob >= 0.0079`,
     `rollout_skip_trivial_frames == True`). Whitelists strictly clean `pcr_a0`, `v43_fast`,
     `v43_titan`, and `v8_macro_*` sources.
  2. **25-Map Uniform Stratified `T10..=T28` Seed Pool (`SearchRgscSeedPool`)**:
     Partitions replayable `(deal_seed, map_id, actions, target_turn, priority, source_tag)`
     snapshots into `25 maps x 4 turn strata` (`10..=28`) with round-robin map cursors
     guaranteeing `<= 1.05x` map skew even under 10x skewed input arrival, while capping
     `search_rgsc_prob <= 0.35` (recommended `0.20..=0.25`) so `>= 75–80%` of episodes remain
     Turn-0 full games.
  3. **Exact `PpoVecEnv` Injection Hook**:
     Connects seamlessly to `PyPpoVecEnv.push_search_rgsc_seeds(...)` / `push_search_rgsc_replay(...)`
     and `set_search_rgsc_prob(...)` (`prob == 0.0` -> exact `0.00e+00` baseline no-op).
  4. **RT-62 Pure-MC `V_obs` / Multihead Fragment Guard (`assert_no_rgsc_fragments_for_vobs`)**:
     Fail-closed guard used by `fit_vobs.py` & `fit_multihead_3b.py` rejecting any RGSC restart
     fragment (`is_rgsc_restart > 0`, `rgsc_restart_prob > 0`, `search_rgsc_prob > 0`,
     `restarts > 0`, or `search_rgsc_restarts > 0`).
"""
from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)


def assert_safe_seed(seed: int, *, span: int = 1, name: str = "seed") -> None:
    lo = int(seed)
    hi = lo + max(1, int(span)) - 1
    for flo, fhi in SACRED_HOLDOUT_RANGES:
        if max(lo, flo) <= min(hi, fhi):
            raise ValueError(
                f"{name}={seed} (span={span}, [{lo}..{hi}]) overlaps SACRED HOLDOUT range [{flo}..{fhi}]!"
            )

SEARCH_RGSC_MIN_TURN: int = 10
SEARCH_RGSC_MAX_TURN: int = 28
SEARCH_RGSC_NUM_STRATA: int = 4
SEARCH_RGSC_NUM_MAPS: int = 25
SEARCH_RGSC_MAX_PROB: float = 0.35
SEARCH_RGSC_SCHEMA_VERSION: int = 1

# Exact 25-map ordering matching `arknova_core::ids::MapId::ALL_25` (`crates/arknova-core/src/ids.rs:782-891`):
#   0=map0, 1=plana, 2..9=plan1a..plan8a, 10..17=plan1..plan8, 18=plant1, 19..24=plan9..plan14
CANONICAL_25_MAPS: tuple[str, ...] = (
    "map0",
    "plana",
    "plan1a",
    "plan2a",
    "plan3a",
    "plan4a",
    "plan5a",
    "plan6a",
    "plan7a",
    "plan8a",
    "plan1",
    "plan2",
    "plan3",
    "plan4",
    "plan5",
    "plan6",
    "plan7",
    "plan8",
    "plant1",
    "plan9",
    "plan10",
    "plan11",
    "plan12",
    "plan13",
    "plan14",
)
MAP_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_25_MAPS)}

ALLOWED_CLEAN_SEARCH_SOURCES: tuple[str, ...] = (
    "pcr_a0",
    "v43_fast",
    "v43_titan",
    "v8_macro_fast",
    "v8_macro_s2a",
    "v8_macro_online_med",
    "v8_macro_online_high",
    "v8_macro_titan",
)

_FORBIDDEN_SOURCE_TOKENS: tuple[str, ...] = (
    "v7_turbo",
    "v7turbo",
    "turbo",
    "step5",
    "funnel",
    "screen_only",
)


def resolve_map_id(map_id_or_name: int | str) -> int:
    """Resolve an integer `0..24` or canonical map name (`map0`, `plan1a`, ...) to `0..24`."""
    if isinstance(map_id_or_name, (int, np.integer)):
        mi = int(map_id_or_name)
        if not (0 <= mi < SEARCH_RGSC_NUM_MAPS):
            raise ValueError(f"map_id={mi} out of range [0, {SEARCH_RGSC_NUM_MAPS - 1}]")
        return mi
    tok = str(map_id_or_name).strip().lower()
    if tok in MAP_NAME_TO_ID:
        return MAP_NAME_TO_ID[tok]
    raise ValueError(f"Unknown canonical map name {map_id_or_name!r}")


def _check_config_dict_no_v7_turbo(cfg: Mapping[str, Any], *, ctx: str = "config") -> None:
    """Recursively reject `v7_turbo` heuristic magic constants inside any nested search config dict."""
    for k, v in cfg.items():
        kl = str(k).lower()
        if isinstance(v, Mapping):
            _check_config_dict_no_v7_turbo(v, ctx=f"{ctx}.{k}")
            continue
        if isinstance(v, str):
            vl = v.lower()
            for bad in _FORBIDDEN_SOURCE_TOKENS:
                if bad in vl:
                    raise ValueError(
                        f"Search-RGSC HARD REJECT ({ctx}.{k}): forbidden v7_turbo token {bad!r} in {v!r}"
                    )
            continue
        if kl == "race_eps" and float(v) > 0.0:
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}={v}): raw race_eps > 0 (v7_turbo heuristic banned)"
            )
        if kl == "sub_horizon_turns" and int(v) > 0:
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}={v}): sub_horizon_turns > 0 (v7_turbo sub_H=7 banned)"
            )
        if kl == "top_two_racing" and bool(v):
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}=True): top_two_racing banned (v7_turbo heuristic)"
            )
        if kl == "cand_cum_prob" and float(v) > 0.0:
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}={v}): cand_cum_prob > 0 banned (v7_turbo heuristic)"
            )
        if kl == "min_cand_prob" and float(v) >= 0.0079:
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}={v}): min_cand_prob >= 0.0079 banned (v7_turbo 0.008 pruning)"
            )
        if kl == "rollout_skip_trivial_frames" and bool(v):
            raise ValueError(
                f"Search-RGSC HARD REJECT ({ctx}.{k}=True): rollout_skip_trivial_frames banned (v7_turbo heuristic)"
            )


def validate_clean_search_source_meta(
    source_tag: str,
    meta: Mapping[str, Any] | None = None,
    *,
    source_path: str | Path | None = None,
) -> str:
    """Fail-closed validation guaranteeing ZERO `v7_turbo` contamination in Search-RGSC sources.

    Returns the normalized clean `source_tag` on success; raises `ValueError` on ANY violation.
    """
    tag = str(source_tag or "").strip()
    if not tag:
        raise ValueError("Search-RGSC HARD REJECT: empty source_tag (fail-closed)")
    low = tag.lower()
    for bad in _FORBIDDEN_SOURCE_TOKENS:
        if bad in low:
            raise ValueError(
                f"Search-RGSC HARD REJECT: forbidden v7_turbo token {bad!r} in source_tag={tag!r}"
            )
    allowed = any(low == ok or low.startswith(f"{ok}_") or low.startswith(f"{ok}:") for ok in ALLOWED_CLEAN_SEARCH_SOURCES)
    if not allowed:
        raise ValueError(
            f"Search-RGSC HARD REJECT: unrecognized source_tag={tag!r} (allowed: {ALLOWED_CLEAN_SEARCH_SOURCES})"
        )
    if source_path is not None:
        sp_low = str(source_path).lower()
        for bad in _FORBIDDEN_SOURCE_TOKENS:
            if bad in sp_low:
                raise ValueError(
                    f"Search-RGSC HARD REJECT: forbidden v7_turbo token {bad!r} in source_path={str(source_path)!r}"
                )
    if meta is not None:
        _check_config_dict_no_v7_turbo(meta, ctx="meta")
    return tag


def assert_valid_search_rgsc_prob(prob: float, *, max_prob: float = SEARCH_RGSC_MAX_PROB) -> float:
    """Validate `search_rgsc_prob` is finite and within `[0.0, max_prob]` (protecting Turn-0 share)."""
    p = float(prob)
    if (not np.isfinite(p)) or p < 0.0 or p > float(max_prob):
        raise ValueError(
            f"search_rgsc_prob={p} out of safe range [0.0, {max_prob}] "
            "(recommended 0.20..0.25 to preserve 75–80% Turn-0 full games)"
        )
    return p


def assert_valid_combined_rgsc_probs(
    rgsc_restart_prob: float,
    search_rgsc_prob: float,
    *,
    max_total: float = SEARCH_RGSC_MAX_PROB,
) -> tuple[float, float]:
    """Fail-closed guard preventing additive over-restarts (`rgsc_restart_prob + search_rgsc_prob <= max_total`)."""
    cap = float(max_total)
    r = float(rgsc_restart_prob)
    if (not np.isfinite(r)) or r < 0.0 or r > cap + 1e-9:
        raise ValueError(
            f"rgsc_restart_prob={r} out of safe range [0.0, {cap}] "
            "(must leave >=65-75% Turn-0 full games)"
        )
    s = assert_valid_search_rgsc_prob(float(search_rgsc_prob), max_prob=cap)
    tot = r + s
    if tot > cap + 1e-9:
        raise ValueError(
            f"Combined RGSC restart probability rgsc_restart_prob ({r:.4f}) + "
            f"search_rgsc_prob ({s:.4f}) = {tot:.4f} exceeds max_total={cap:.4f} "
            "(refusing additive midgame restart collapse of Turn-0 full games)"
        )
    return r, s


def assert_no_rgsc_fragments_for_vobs(
    *,
    rgsc_restart_prob: float = 0.0,
    search_rgsc_prob: float = 0.0,
    is_rgsc_restart_np: np.ndarray | None = None,
    rgsc_stats: Mapping[str, Any] | None = None,
    caller: str = "fit_vobs",
) -> None:
    """RT-62 Fail-Closed Guard: strictly forbid RGSC / Search-RGSC fragments in `V_obs` & multihead fitting!

    Raises `ValueError` immediately if:
      - `rgsc_restart_prob > 0.0` or `search_rgsc_prob > 0.0`, OR
      - any frame in `is_rgsc_restart_np` has `> 0`, OR
      - `rgsc_stats` reports non-zero `restarts`, `search_rgsc_restarts`, `restart_prob`, or `search_rgsc_prob`.
    """
    if float(rgsc_restart_prob) > 0.0 or float(search_rgsc_prob) > 0.0:
        raise ValueError(
            f"[RT-62 VIOLATION in {caller}] V_obs / multihead fitting strictly forbids RGSC restarts "
            f"(got rgsc_restart_prob={rgsc_restart_prob}, search_rgsc_prob={search_rgsc_prob}; both MUST be 0.0)!"
        )
    if is_rgsc_restart_np is not None:
        arr = np.asarray(is_rgsc_restart_np)
        if arr.size > 0:
            n_bad = int(np.count_nonzero(arr > 0))
            if n_bad > 0:
                raise ValueError(
                    f"[RT-62 VIOLATION in {caller}] Detected {n_bad}/{arr.size} RGSC restart fragment frames "
                    "inside pure-MC V_obs rollout! Full Turn-0 games ONLY are permitted."
                )
    if rgsc_stats is not None:
        for k in ("restarts", "search_rgsc_restarts"):
            if int(rgsc_stats.get(k, 0)) > 0:
                raise ValueError(
                    f"[RT-62 VIOLATION in {caller}] Collector reported non-zero {k}={rgsc_stats[k]} "
                    "during pure-MC V_obs fitting!"
                )
        for k in ("restart_prob", "search_rgsc_prob"):
            if float(rgsc_stats.get(k, 0.0)) > 0.0:
                raise ValueError(
                    f"[RT-62 VIOLATION in {caller}] Collector has non-zero {k}={rgsc_stats[k]} "
                    "during pure-MC V_obs fitting!"
                )


@dataclass
class SearchTrajectoryRecord:
    """One verified replayable `T10..=T28` Search-RGSC trajectory snapshot."""

    deal_seed: int
    map_id: int
    actions: list[int]
    target_turn: int
    priority: float = 1.0
    source_tag: str = "v8_macro_fast"
    seat_maps: list[int] | None = None
    hidden_reveal_epoch: int | None = None

    def to_rust_dict(self) -> dict[str, Any]:
        """Convert to the exact dict schema accepted by `PyPpoVecEnv.push_search_rgsc_seeds`."""
        d: dict[str, Any] = {
            "deal_seed": int(self.deal_seed),
            "map_id": int(self.map_id),
            "map_name": CANONICAL_25_MAPS[int(self.map_id)],
            "actions": [int(a) for a in self.actions],
            "target_turn": int(self.target_turn),
            "priority": float(self.priority),
            "source_tag": str(self.source_tag),
        }
        if self.seat_maps is not None:
            d["seat_maps"] = [int(x) for x in self.seat_maps]
        return d

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchRgscSeedPool:
    """25-Map Uniform Stratified (`4 turn strata x 25 maps`) `T10..=T28` Search-RGSC Seed Pool.

    Enforces:
      - Fail-closed clean-source validation (ZERO `v7_turbo` tags or magic constants);
      - Sacred Holdout seed block (`[20261200..20261299]` & `[20262000..20264499]`);
      - Round-robin 25-map cursor guaranteeing `<= 1.05x` map skew even under 10x skewed input;
      - Strict `T10..=T28` turn windowing and clean `prob == 0.0` legacy bit-identity.
    """

    def __init__(
        self,
        *,
        min_turn: int = SEARCH_RGSC_MIN_TURN,
        max_turn: int = SEARCH_RGSC_MAX_TURN,
        max_per_cell: int = 256,
        seed: int = 20365500,
    ) -> None:
        self.min_turn = int(min_turn)
        self.max_turn = max(self.min_turn, int(max_turn))
        self.max_per_cell = max(1, int(max_per_cell))
        self.rng = np.random.default_rng(int(seed))
        self._cells: list[list[list[SearchTrajectoryRecord]]] = [
            [[] for _ in range(SEARCH_RGSC_NUM_MAPS)] for _ in range(SEARCH_RGSC_NUM_STRATA)
        ]
        self._map_cursor: int = 0
        self.total_added: int = 0
        self.total_rejected_v7_turbo: int = 0
        self.total_popped: int = 0
        self.map_pop_counts: np.ndarray = np.zeros((SEARCH_RGSC_NUM_MAPS,), dtype=np.int64)

    def _stratum_of(self, turn: int) -> int:
        span = max(1, self.max_turn - self.min_turn + 1)
        off = max(0, min(self.max_turn, int(turn)) - self.min_turn)
        return min(SEARCH_RGSC_NUM_STRATA - 1, (off * SEARCH_RGSC_NUM_STRATA) // span)

    def __len__(self) -> int:
        return sum(len(cell) for row in self._cells for cell in row)

    def all_records(self) -> list[SearchTrajectoryRecord]:
        """Return a flat shallow copy of all validated records across every `(stratum, map)` cell."""
        return [rec for row in self._cells for cell in row for rec in cell]

    def map_counts(self) -> np.ndarray:
        out = np.zeros((SEARCH_RGSC_NUM_MAPS,), dtype=np.int64)
        for row in self._cells:
            for mi, cell in enumerate(row):
                out[mi] += len(cell)
        return out

    def add_record(
        self,
        rec: SearchTrajectoryRecord,
        *,
        source_meta: Mapping[str, Any] | None = None,
        source_path: str | Path | None = None,
    ) -> bool:
        """Validate and insert one `SearchTrajectoryRecord` into its `(turn_stratum, map_id)` cell."""
        try:
            clean_tag = validate_clean_search_source_meta(
                rec.source_tag, source_meta, source_path=source_path
            )
        except ValueError:
            self.total_rejected_v7_turbo += 1
            raise

        assert_safe_seed(int(rec.deal_seed), span=1, name="search_rgsc.deal_seed")
        mi = resolve_map_id(rec.map_id)
        if rec.target_turn < self.min_turn or rec.target_turn > self.max_turn:
            return False
        if (not np.isfinite(rec.priority)) or float(rec.priority) <= 0.0:
            raise ValueError(f"Invalid Search-RGSC priority={rec.priority}")
        if len(rec.actions) == 0:
            raise ValueError("SearchTrajectoryRecord.actions must be non-empty")

        norm = SearchTrajectoryRecord(
            deal_seed=int(rec.deal_seed),
            map_id=mi,
            actions=[int(a) for a in rec.actions],
            target_turn=int(rec.target_turn),
            priority=float(rec.priority),
            source_tag=clean_tag,
            seat_maps=([resolve_map_id(x) for x in rec.seat_maps] if rec.seat_maps is not None else None),
            hidden_reveal_epoch=(int(rec.hidden_reveal_epoch) if rec.hidden_reveal_epoch is not None else None),
        )
        si = self._stratum_of(norm.target_turn)
        cell = self._cells[si][mi]
        if len(cell) < self.max_per_cell:
            cell.append(norm)
            self.total_added += 1
            return True
        # Priority-aware bounded replacement strictly within this (stratum, map) cell
        idxs = self.rng.integers(0, len(cell), size=min(8, len(cell)))
        victim = int(min(idxs, key=lambda idx: cell[int(idx)].priority))
        if norm.priority >= cell[victim].priority:
            cell[victim] = norm
            self.total_added += 1
            return True
        return False

    def sample_balanced_batch(
        self,
        count: int,
        *,
        consume: bool = False,
    ) -> list[SearchTrajectoryRecord]:
        """Draw `count` records via round-robin across all non-empty maps (skew <= 1.05x)."""
        out: list[SearchTrajectoryRecord] = []
        for _ in range(max(0, int(count))):
            chosen_m: int | None = None
            start = self._map_cursor % SEARCH_RGSC_NUM_MAPS
            for off in range(SEARCH_RGSC_NUM_MAPS):
                mi = (start + off) % SEARCH_RGSC_NUM_MAPS
                if any(len(self._cells[si][mi]) > 0 for si in range(SEARCH_RGSC_NUM_STRATA)):
                    chosen_m = mi
                    self._map_cursor = (mi + 1) % SEARCH_RGSC_NUM_MAPS
                    break
            if chosen_m is None:
                break
            ne_s = [si for si in range(SEARCH_RGSC_NUM_STRATA) if len(self._cells[si][chosen_m]) > 0]
            si = int(ne_s[int(self.rng.integers(0, len(ne_s)))])
            cell = self._cells[si][chosen_m]
            if len(cell) == 1:
                pick = 0
            else:
                w = np.array([(max(0.0, r.priority) + 1e-6) ** 0.6 for r in cell], dtype=np.float64)
                w /= max(1e-12, float(w.sum()))
                pick = int(self.rng.choice(len(cell), p=w))
            rec = cell.pop(pick) if consume else cell[pick]
            self.total_popped += 1
            self.map_pop_counts[chosen_m] += 1
            out.append(rec)
        return out

    def save_jsonl(self, path: str | Path, *, source_tag: str, source_meta: Mapping[str, Any] | None = None) -> Path:
        """Persist validated seed pool as compact `.jsonl` (or `.jsonl.gz`) with clean-source header."""
        clean_tag = validate_clean_search_source_meta(source_tag, source_meta, source_path=path)
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "__header__": True,
            "schema_version": SEARCH_RGSC_SCHEMA_VERSION,
            "source_tag": clean_tag,
            "min_turn": self.min_turn,
            "max_turn": self.max_turn,
            "n_records": len(self),
            "meta": dict(source_meta or {}),
        }
        opener = gzip.open if dst.suffix == ".gz" else open
        with opener(dst, "wt", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for row in self._cells:
                for cell in row:
                    for rec in cell:
                        f.write(json.dumps(rec.to_json_dict()) + "\n")
        return dst

    @classmethod
    def load_jsonl(
        cls,
        path: str | Path,
        *,
        min_turn: int = SEARCH_RGSC_MIN_TURN,
        max_turn: int = SEARCH_RGSC_MAX_TURN,
        max_per_cell: int = 256,
        seed: int = 20365500,
    ) -> "SearchRgscSeedPool":
        """Load & fail-closed validate a Search-RGSC JSONL seed file (rejects any `v7_turbo` metadata)."""
        src = Path(path)
        sp_low = str(src).lower()
        for bad in _FORBIDDEN_SOURCE_TOKENS:
            if bad in sp_low:
                raise ValueError(
                    f"Search-RGSC HARD REJECT: forbidden v7_turbo token {bad!r} in seed path {str(src)!r}"
                )
        pool = cls(min_turn=min_turn, max_turn=max_turn, max_per_cell=max_per_cell, seed=seed)
        opener = gzip.open if src.suffix == ".gz" else open
        with opener(src, "rt", encoding="utf-8") as f:
            for ln_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("__header__"):
                    validate_clean_search_source_meta(
                        str(obj.get("source_tag", "")),
                        obj.get("meta") if isinstance(obj.get("meta"), Mapping) else None,
                        source_path=src,
                    )
                    continue
                rec = SearchTrajectoryRecord(
                    deal_seed=int(obj["deal_seed"]),
                    map_id=resolve_map_id(obj["map_id"]),
                    actions=[int(a) for a in obj["actions"]],
                    target_turn=int(obj["target_turn"]),
                    priority=float(obj.get("priority", 1.0)),
                    source_tag=str(obj.get("source_tag", "")),
                    seat_maps=obj.get("seat_maps"),
                    hidden_reveal_epoch=obj.get("hidden_reveal_epoch"),
                )
                pool.add_record(
                    rec,
                    source_meta=obj.get("meta") if isinstance(obj.get("meta"), Mapping) else None,
                    source_path=src,
                )
        return pool

    from_jsonl = load_jsonl

    def inject_into_ppo_env(
        self,
        vec_env: Any,
        *,
        prob: float = 0.25,
        max_seeds: int | None = None,
        consume: bool = False,
        shuffle_seed: int | None = None,
    ) -> int:
        """Inject balanced `T10..=T28` seeds into `PyPpoVecEnv` and configure `search_rgsc_prob`.

        When `prob == 0.0`, sets `search_rgsc_prob=0.0` (if supported) and pushes `0` seeds
        (`0.00e+00` bit-identical legacy 2D-RGSC behavior).
        When `shuffle_seed` is provided (e.g. during deterministic per-pool auto-refill),
        uses an isolated local RNG to deterministically permute a shallow copy of the seed
        batch without mutating `self.rng` or `self._map_cursor`, preventing fixed map-order
        bias across refills and giving 100% unique seed coverage on full-pool pushes.
        """
        p = assert_valid_search_rgsc_prob(prob)
        if p <= 0.0:
            if hasattr(vec_env, "set_search_rgsc_prob"):
                vec_env.set_search_rgsc_prob(0.0)
            return 0
        if len(self) == 0:
            raise ValueError("Cannot enable search_rgsc_prob > 0 with an empty SearchRgscSeedPool!")
        n_take = len(self) if max_seeds is None else min(len(self), max(1, int(max_seeds)))
        if shuffle_seed is None:
            batch = self.sample_balanced_batch(n_take, consume=consume)
        else:
            local_rng = np.random.default_rng(int(shuffle_seed) & 0x7FFF_FFFF_FFFF_FFFF)
            if (not consume) and (max_seeds is None or n_take >= len(self)):
                # Full-pool deterministic shuffle: every unique record pushed exactly once.
                all_recs = self.all_records()
                perm = local_rng.permutation(len(all_recs))
                batch = [all_recs[int(i)] for i in perm]
            elif consume:
                batch = self.sample_balanced_batch(n_take, consume=True)
                perm = local_rng.permutation(len(batch))
                batch = [batch[int(i)] for i in perm]
            else:
                # Non-mutating balanced subsample across a shuffled 25-map order.
                non_empty_maps = [
                    mi
                    for mi in range(SEARCH_RGSC_NUM_MAPS)
                    if any(len(self._cells[si][mi]) > 0 for si in range(SEARCH_RGSC_NUM_STRATA))
                ]
                map_order = [non_empty_maps[int(i)] for i in local_rng.permutation(len(non_empty_maps))]
                batch = []
                for k in range(n_take):
                    mi = map_order[k % len(map_order)]
                    ne_s = [si for si in range(SEARCH_RGSC_NUM_STRATA) if len(self._cells[si][mi]) > 0]
                    si = int(ne_s[int(local_rng.integers(0, len(ne_s)))])
                    cell = self._cells[si][mi]
                    if len(cell) == 1:
                        pick = 0
                    else:
                        w = np.array([(max(0.0, r.priority) + 1e-6) ** 0.6 for r in cell], dtype=np.float64)
                        w /= max(1e-12, float(w.sum()))
                        pick = int(local_rng.choice(len(cell), p=w))
                    batch.append(cell[pick])
                perm = local_rng.permutation(len(batch))
                batch = [batch[int(i)] for i in perm]
        seed_dicts = [r.to_rust_dict() for r in batch]
        if hasattr(vec_env, "push_search_rgsc_seeds"):
            pushed = int(vec_env.push_search_rgsc_seeds(seed_dicts))
        elif hasattr(vec_env, "push_search_rgsc_replay"):
            pushed = 0
            for d in seed_dicts:
                ok = vec_env.push_search_rgsc_replay(
                    int(d["deal_seed"]),
                    str(d["map_name"]),
                    [int(a) for a in d["actions"]],
                    priority=float(d["priority"]),
                    source_tag=str(d["source_tag"]),
                    seat_maps=d.get("seat_maps"),
                )
                if ok:
                    pushed += 1
        else:
            raise RuntimeError(
                "Target PpoVecEnv does not expose push_search_rgsc_seeds / push_search_rgsc_replay "
                "(rebuild arknova_rs .so after Step 0B integration!)"
            )
        if hasattr(vec_env, "set_search_rgsc_prob"):
            vec_env.set_search_rgsc_prob(p)
        return pushed


def extract_clean_search_seeds_from_trajectories(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    source_tag: str,
    source_meta: Mapping[str, Any] | None = None,
    min_turn: int = SEARCH_RGSC_MIN_TURN,
    max_turn: int = SEARCH_RGSC_MAX_TURN,
    snapshots_per_game: int = 2,
    seed: int = 20365501,
) -> SearchRgscSeedPool:
    """Extract a 25-map balanced `T10..=T28` `SearchRgscSeedPool` from clean search game trajectories.

    Each trajectory mapping must provide:
      - `deal_seed`: int (checked against Sacred Holdout block)
      - `map_id` (or `map_name`): int `0..24` or canonical map name
      - `actions`: list[int] of legal_options indices from Turn 0
      - `turn_per_step`: list[int] of acting player's `turns_taken` at each decision step
      - optional `step_priority`: list[float] (e.g. search `|dq|` or `1.0`)
      - optional `seat_maps`: `[int, int]`
      - optional `source_tag` / `meta` (individually fail-closed validated!)
    """
    clean_tag = validate_clean_search_source_meta(source_tag, source_meta)
    pool = SearchRgscSeedPool(min_turn=min_turn, max_turn=max_turn, seed=seed)
    rng = np.random.default_rng(int(seed) + 13)
    k_per_game = max(1, int(snapshots_per_game))

    for traj in trajectories:
        t_tag = str(traj.get("source_tag") or clean_tag)
        t_meta = traj.get("meta") if isinstance(traj.get("meta"), Mapping) else source_meta
        validate_clean_search_source_meta(t_tag, t_meta)

        ds = int(traj["deal_seed"])
        mi = resolve_map_id(traj["map_id"] if "map_id" in traj else traj["map_name"])
        acts = [int(a) for a in traj["actions"]]
        turns = [int(t) for t in traj["turn_per_step"]]
        prios = traj.get("step_priority")
        if len(turns) != len(acts):
            raise ValueError(f"Trajectory deal_seed={ds}: len(turn_per_step)={len(turns)} != len(actions)={len(acts)}")
        cand_steps = [idx for idx, t in enumerate(turns) if min_turn <= t <= max_turn and idx > 0]
        if not cand_steps:
            continue
        chosen = (
            cand_steps
            if len(cand_steps) <= k_per_game
            else sorted(int(x) for x in rng.choice(cand_steps, size=k_per_game, replace=False))
        )
        for st_idx in chosen:
            pr = float(prios[st_idx]) if (prios is not None and st_idx < len(prios) and float(prios[st_idx]) > 0.0) else 1.0
            rec = SearchTrajectoryRecord(
                deal_seed=ds,
                map_id=mi,
                actions=acts[:st_idx],
                target_turn=int(turns[st_idx]),
                priority=pr,
                source_tag=t_tag,
                seat_maps=([resolve_map_id(x) for x in traj["seat_maps"]] if traj.get("seat_maps") is not None else None),
            )
            pool.add_record(rec, source_meta=t_meta)
    return pool


__all__ = [
    "ALLOWED_CLEAN_SEARCH_SOURCES",
    "CANONICAL_25_MAPS",
    "MAP_NAME_TO_ID",
    "SEARCH_RGSC_MAX_PROB",
    "SEARCH_RGSC_MAX_TURN",
    "SEARCH_RGSC_MIN_TURN",
    "SEARCH_RGSC_NUM_MAPS",
    "SEARCH_RGSC_NUM_STRATA",
    "SearchRgscSeedPool",
    "SearchTrajectoryRecord",
    "assert_no_rgsc_fragments_for_vobs",
    "assert_valid_combined_rgsc_probs",
    "assert_valid_search_rgsc_prob",
    "extract_clean_search_seeds_from_trajectories",
    "resolve_map_id",
    "validate_clean_search_source_meta",
]
