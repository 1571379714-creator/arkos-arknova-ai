#!/usr/bin/env python3
"""Track #4 Stage B Leak-Free Multi-World `ΔEV` Teacher Labeling & Two-Zone Trajectory Collector (`collect_stage_b_labels.py`).

Implements `TRACK4_MULTI_ARCHETYPE_SPEC.md` §3.1:
  Phase 1 — Opponent-Balanced Multi-World `ΔEV` Teacher Labeling (`OpeningDetEvalRunner`):
    - Strictly disjoint training seeds (`seed >= 20400000`; refuses reserved holdout seeds
      `20261209/20261219/20262000` AND refuses Dev `20261300` unless `--allow-dev-val` is set).
    - Evaluates `N_deals` independent opening seats (50/50 Seat 0 & Seat 1, 1 seat per deal)
      paused strictly at `to_move == seat && Frame::SetupKeep { player: seat }` after neutral
      `E_B` `ActionDraft`.
    - Each opening seat runs `k_per_opp` Paired-CRN worlds vs `E_B` + `k_per_opp` Paired-CRN
      worlds vs `E_S` (`k_per_opp=5` => `K_det=10` total Paired-CRN worlds = 20 games/seat!).
    - Strict Confident-Label Filter (eliminates bimodal policy averaging!):
        * `label = 2` (`S`, teacher `E_S`) iff `ΔEV > +2.5 VP` AND `ΔEV / max(SE, 0.5) > +1.5`.
        * `label = 1` (`B`, teacher `E_B`) iff `ΔEV < -2.5 VP` AND `|ΔEV| / max(SE, 0.5) > +1.5`.
        * Ambiguous seats excluded from hard Stage B1a distillation (left for Stage B1b free PPO!).
    - Deal-level majority-class cap (`<= 3:1`, Pitfall #11: NEVER upsample single decision frames!).

  Phase 2 — Two-Zone Trajectory Capture (Packed `v18` + Teacher `logp` + Optional `V_obs`):
    - Rolls out the winning teacher (`E_B` for `label=1`, `E_S` for `label=2`) against 50/50
      `{E_B, E_S}` opponents via zero-copy packed `MacroH2HRunner`, capturing EVERY decision from
      `ActionDraft` -> `SetupKeep` -> `First Build/Sponsors II` (Zone 1, including all `Animals-1st`
      turns!) through `state.over` (Zone 2, post-fork execution).
    - Saves sharded `.npz` files with `zone_id`, `is_action_draft`, `is_setup_keep`,
      `is_upgrade_frame`, `label`, `teacher_logp`, and `teacher_obs_{vwin,vmgn}` (when available),
      strictly unweighted `w = 1.0` per decision (Pitfall #11).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_REPO = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
for _cand in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_REPO),
    str(Path(__file__).resolve().parent),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import arknova_rs
from arknova.rl import encode
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import load_any_model
from python.ppo.train_ppo import parse_map_pool_arg

from eval_oracle_gate import run_opening_det_batched

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
DEV_SEED_LO = 20261300
DEV_SEED_HI = 20261999

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
WORD_ACTION_DRAFT = int(encode.WORD_INDEX.get("action_draft", -1))
WORD_SETUP_KEEP = int(encode.WORD_INDEX.get("setup_keep", -1))
WORD_UPGRADE = int(encode.WORD_INDEX.get("upgrade", -1))
WORD_UOW = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))

# Verified `v17.rs:365-370`: `scalars[:, 10 + 5*a] == is_upgraded(a)` (`a=1` Build II -> 15, `a=4` Sponsors II -> 30)
SCALAR_BUILD_UPG_IDX = 15
SCALAR_SPON_UPG_IDX = 30


def _assert_safe_stage_b_seeds(seed_base: int, n_deals: int, *, allow_dev_val: bool) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(n_deals))
    for rs in RESERVED_SEEDS:
        if lo <= rs <= hi or lo == rs:
            raise RuntimeError(f"SAFETY ABORT: seed range [{lo}, {hi}] touches reserved holdout seed {rs}!")
    if not allow_dev_val:
        if lo < 20400000:
            raise RuntimeError(
                f"SAFETY ABORT: Stage B training seed_base={lo} must be >= 20400000 "
                "(pass --allow-dev-val ONLY for held-out Dev 20261300 validation collection)!"
            )
        if not (hi < DEV_SEED_LO or lo > DEV_SEED_HI):
            raise RuntimeError(f"SAFETY ABORT: training seed range [{lo}, {hi}] overlaps Dev 20261300!")


def _label_opening_seats(
    rows: list[dict[str, Any]],
    *,
    delta_ev_thresh: float,
    t_thresh: float,
    se_floor: float = 0.5,
) -> list[dict[str, Any]]:
    """Aggregate Opponent-Balanced Paired-CRN `ΔEV = VP_margin(E_S) - VP_margin(E_B)` per `(deal_seed, seat)`."""
    paired: dict[tuple[int, int, int, int], dict[int, float]] = {}
    seat_map: dict[tuple[int, int], str] = {}
    for r in rows:
        if bool(r.get("truncated", False)):
            continue
        ds = int(r["deal_seed"])
        st = int(r["seat"])
        wi = int(r["world_idx"])
        oa = int(r["opp_arm"])
        arm = int(r["arm"])
        paired.setdefault((ds, st, wi, oa), {})[arm] = float(r["vp_margin"])
        seat_map[(ds, st)] = str(r.get("map_name", "map0"))

    by_seat: dict[tuple[int, int], list[float]] = {}
    for (ds, st, _wi, _oa), amap in paired.items():
        if 0 in amap and 1 in amap:
            by_seat.setdefault((ds, st), []).append(amap[1] - amap[0])

    out: list[dict[str, Any]] = []
    for (ds, st) in sorted(seat_map.keys()):
        diffs = by_seat.get((ds, st), [])
        n = len(diffs)
        if n == 0:
            continue
        arr = np.asarray(diffs, dtype=np.float64)
        ev = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        t_val = ev / max(se, float(se_floor))
        if ev > float(delta_ev_thresh) and t_val > float(t_thresh):
            label = 2  # E_S (Sponsors II)
        elif ev < -float(delta_ev_thresh) and (-t_val) > float(t_thresh):
            label = 1  # E_B (Build II)
        else:
            label = 0  # Ambiguous (excluded from hard B1a distillation)
        out.append({
            "deal_seed": ds,
            "seat": st,
            "map_name": seat_map[(ds, st)],
            "k_pairs": n,
            "delta_ev": round(ev, 4),
            "se": round(se, 4),
            "t_stat": round(t_val, 3),
            "label": label,
        })
    return out


def _cap_majority_class_deals(
    confident: list[dict[str, Any]],
    *,
    max_ratio: float = 3.0,
    seed: int = 20409999,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pitfall #11: cap class imbalance strictly at the opening-deal level (<= 3:1), NEVER upsampling frames."""
    b_list = [r for r in confident if r["label"] == 1]
    s_list = [r for r in confident if r["label"] == 2]
    stats = {"raw_b": len(b_list), "raw_s": len(s_list), "kept_b": len(b_list), "kept_s": len(s_list)}
    if not b_list or not s_list or max_ratio <= 0.0:
        return b_list + s_list, stats
    rng = np.random.default_rng(seed)
    if len(b_list) > int(math.ceil(len(s_list) * max_ratio)):
        keep_n = int(math.floor(len(s_list) * max_ratio))
        idx = sorted(rng.choice(len(b_list), size=keep_n, replace=False).tolist())
        b_list = [b_list[i] for i in idx]
    elif len(s_list) > int(math.ceil(len(b_list) * max_ratio)):
        keep_n = int(math.floor(len(b_list) * max_ratio))
        idx = sorted(rng.choice(len(s_list), size=keep_n, replace=False).tolist())
        s_list = [s_list[i] for i in idx]
    stats["kept_b"] = len(b_list)
    stats["kept_s"] = len(s_list)
    merged = b_list + s_list
    merged.sort(key=lambda r: (r["deal_seed"], r["seat"]))
    return merged, stats


class _ShardWriter:
    """Streaming compact `.npz` shard writer for Stage B Two-Zone trajectories (`w = 1.0` unweighted!)."""

    def __init__(self, out_dir: Path, prefix: str, max_decisions_per_shard: int = 65536):
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_dec = max(1024, int(max_decisions_per_shard))
        self.shard_idx = 0
        self.total_decisions = 0
        self.total_options = 0
        self.shard_files: list[str] = []
        self._reset()

    def _reset(self) -> None:
        self._cur_n = 0
        self._cur_m = 0
        self._max_pk = 1
        self._chunks: list[dict[str, np.ndarray]] = []

    def add_batch(self, chunk: dict[str, np.ndarray]) -> None:
        n = int(chunk["scalars"].shape[0])
        m = int(chunk["option_words"].shape[0])
        if n <= 0:
            return
        self._chunks.append(chunk)
        self._cur_n += n
        self._cur_m += m
        self._max_pk = max(self._max_pk, int(chunk["packed_card_ids"].shape[1]))
        if self._cur_n >= self.max_dec:
            self.flush()

    def flush(self) -> None:
        if self._cur_n <= 0:
            return
        n_tot = self._cur_n
        pk = self._max_pk
        # Pad packed card arrays cleanly up to shard `pk` using exact `len(encode.set_slices(2))` (8)!
        p_ids = np.zeros((n_tot, pk), dtype=np.int16)
        se_dim = int(self._chunks[0]["packed_set_extras"].shape[2])
        p_ext = np.zeros((n_tot, pk, se_dim), dtype=np.float16)
        pad_slot_kind = len(encode.set_slices(2))
        p_kind = np.full((n_tot, pk), pad_slot_kind, dtype=np.uint8)
        off_n = 0
        for ch in self._chunks:
            cn = int(ch["scalars"].shape[0])
            cpk = int(ch["packed_card_ids"].shape[1])
            p_ids[off_n : off_n + cn, :cpk] = ch["packed_card_ids"]
            p_ext[off_n : off_n + cn, :cpk] = ch["packed_set_extras"]
            p_kind[off_n : off_n + cn, :cpk] = ch["packed_slot_kind"]
            off_n += cn

        def _cat(key: str) -> np.ndarray:
            return np.concatenate([c[key] for c in self._chunks], axis=0)

        payload: dict[str, np.ndarray] = {
            "scalars": _cat("scalars"),
            "context": _cat("context"),
            "packed_card_ids": p_ids,
            "packed_set_extras": p_ext,
            "packed_slot_kind": p_kind,
            "maps_dyn": _cat("maps_dyn"),
            "maps_bid": _cat("maps_bid"),
            "counts": _cat("counts"),
            "option_words": _cat("option_words"),
            "option_cards": _cat("option_cards"),
            "option_numbers": _cat("option_numbers"),
            "option_cell_ids": _cat("option_cell_ids"),
            "option_packed_slots": _cat("option_packed_slots"),
            "option_build_cat": _cat("option_build_cat"),
            "teacher_logp": _cat("teacher_logp"),
            "teacher_obs_vwin": _cat("teacher_obs_vwin"),
            "teacher_obs_vmgn": _cat("teacher_obs_vmgn"),
            "has_obs_val": _cat("has_obs_val"),
            "label": _cat("label"),
            "zone_id": _cat("zone_id"),
            "is_action_draft": _cat("is_action_draft"),
            "is_setup_keep": _cat("is_setup_keep"),
            "is_upgrade_frame": _cat("is_upgrade_frame"),
        }
        shard_path = self.out_dir / f"{self.prefix}_shard_{self.shard_idx:04d}.npz"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(shard_path, **payload)
        self.shard_files.append(shard_path.name)
        self.shard_idx += 1
        self.total_decisions += n_tot
        self.total_options += self._cur_m
        self._reset()


def _capture_teacher_trajectories_for_group(
    games: list[tuple[int, int]],
    map_name: str,
    *,
    teacher_model: Any,
    opp_model: Any,
    label_val: int,
    writer: _ShardWriter,
    device: torch.device,
    threads: int,
    max_batch_size: int,
    use_bf16: bool,
    det_seed: int,
) -> dict[str, int]:
    """Roll out winning teacher (`model_id=0`) vs opponent (`model_id=1`) on exact `(deal_seed, seat)`
    using zero-copy packed `MacroH2HRunner` and stream EVERY teacher decision (Zone 1 + Zone 2) into `_ShardWriter`."""
    if not games:
        return {"games": 0, "decisions": 0, "zone1": 0, "zone2": 0, "setup_keep": 0, "upgrade": 0}

    is_cuda = device.type == "cuda"
    spec_greedy = {"kind": "greedy", "v18_housing": True, "use_packed_obs": True}
    runner = arknova_rs.MacroH2HRunner(
        games,
        spec_greedy,
        spec_greedy,
        det_base_seed=int(det_seed),
        num_threads=int(threads),
        max_batch_size=int(max_batch_size),
        use_py_rng=False,
        map_pool=[map_name],
        b_map_pool=None,
    )
    buf = PinnedStagingBuffer(
        max(64, int(max_batch_size)),
        encoder_version=18,
        max_seats=2,
        privileged=False,
        option_cap=max(65536, int(max_batch_size) * 64),
        pin_memory=is_cuda,
    )
    has_obs_val = bool(
        getattr(teacher_model, "use_obs_value", False)
        and getattr(teacher_model, "obs_value_trunk", None) is not None
    )
    empty_f32 = np.zeros(0, dtype=np.float32)

    st = {"games": len(games), "decisions": 0, "zone1": 0, "zone2": 0, "setup_keep": 0, "upgrade": 0}
    while True:
        while True:
            try:
                nxt = runner.next_batch_into(buf.rust_dict, None)
                break
            except BufferError as exc:
                msg = str(exc)
                if "option buffer overflow" not in msg:
                    raise
                m_match = _OPT_OVERFLOW_RE.search(msg)
                needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                buf.ensure_option_cap(needed)
        if nxt is None:
            break
        mid, _kind_s, b_n, b_m, b_pk, _priv = nxt
        mdl = teacher_model if mid == 0 else opp_model
        tbatch = buf.to_gpu(device, n=b_n, m=b_m, pack_len=b_pk, include_priv=False, include_options=True)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            if mid == 0 and has_obs_val:
                logp, vw_o, vm_o = mdl.forward_act(tbatch, pack_len=b_pk, need_value=True, obs_only=True)
            else:
                logp, _, _ = mdl.forward_act(tbatch, pack_len=b_pk, need_value=False)
                vw_o = vm_o = None

        lp_np = np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)

        if mid == 0:
            sc_np = buf.scalars[:b_n].numpy().copy()
            ctx_np = buf.context[:b_n].numpy().copy()
            p_ids = buf.packed_card_ids[: b_n * b_pk].numpy().reshape(b_n, b_pk).copy()
            p_ext = buf.packed_set_extras[: b_n * b_pk * buf.set_extra_dim].numpy().reshape(
                b_n, b_pk, buf.set_extra_dim
            ).astype(np.float16, copy=True)
            p_kind = buf.packed_slot_kind[: b_n * b_pk].numpy().reshape(b_n, b_pk).copy()
            has_bu_or_sp = (sc_np[:, SCALAR_BUILD_UPG_IDX] > 0.5) | (sc_np[:, SCALAR_SPON_UPG_IDX] > 0.5)
            zone_id = np.where(has_bu_or_sp, 2, 1).astype(np.uint8)
            ctx0 = ctx_np[:, 0]
            is_ad = (ctx0 == WORD_ACTION_DRAFT).astype(np.uint8)
            is_sk = (ctx0 == WORD_SETUP_KEEP).astype(np.uint8)
            is_upg = ((ctx0 == WORD_UPGRADE) | (ctx0 == WORD_UOW)).astype(np.uint8)

            if has_obs_val and vw_o is not None and vm_o is not None:
                vwin_np = vw_o.float().cpu().numpy().astype(np.float32, copy=True)
                vmgn_np = vm_o.float().cpu().numpy().astype(np.float32, copy=True)
                has_ov_np = np.ones(b_n, dtype=np.uint8)
            else:
                vwin_np = np.zeros(b_n, dtype=np.float32)
                vmgn_np = np.zeros(b_n, dtype=np.float32)
                has_ov_np = np.zeros(b_n, dtype=np.uint8)

            writer.add_batch({
                "scalars": sc_np,
                "context": ctx_np,
                "packed_card_ids": p_ids,
                "packed_set_extras": p_ext,
                "packed_slot_kind": p_kind,
                "maps_dyn": buf.maps_dyn[:b_n].numpy().copy(),
                "maps_bid": buf.maps_bid[:b_n].numpy().copy(),
                "counts": buf.counts[:b_n].numpy().copy(),
                "option_words": buf.option_words[:b_m].numpy().copy(),
                "option_cards": buf.option_cards[:b_m].numpy().copy(),
                "option_numbers": buf.option_numbers[:b_m].numpy().copy(),
                "option_cell_ids": buf.option_cell_ids[:b_m].numpy().copy(),
                "option_packed_slots": buf.option_packed_slots[:b_m].numpy().copy(),
                "option_build_cat": buf.option_build_cat[:b_m].numpy().copy(),
                "teacher_logp": lp_np.copy(),
                "teacher_obs_vwin": vwin_np,
                "teacher_obs_vmgn": vmgn_np,
                "has_obs_val": has_ov_np,
                "label": np.full(b_n, int(label_val), dtype=np.uint8),
                "zone_id": zone_id,
                "is_action_draft": is_ad,
                "is_setup_keep": is_sk,
                "is_upgrade_frame": is_upg,
            })
            st["decisions"] += b_n
            st["zone1"] += int((zone_id == 1).sum())
            st["zone2"] += int((zone_id == 2).sum())
            st["setup_keep"] += int(is_sk.sum())
            st["upgrade"] += int(is_upg.sum())

        runner.submit_evals(lp_np, empty_f32)

    return st


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #4 Stage B Multi-World ΔEV Labeler & Two-Zone Trajectory Collector.")
    ap.add_argument("--ckpt-b", type=str, required=True, help="Build II teacher E_B (e.g. /ema_3000M.pt or vobs ckpt)")
    ap.add_argument("--ckpt-s", type=str, required=True, help="Sponsors II teacher E_S (e.g. E_S_A2/ema_350M.pt)")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for labels_manifest.json + .npz shards")
    ap.add_argument("--maps", type=str, default="plan3a,plan5a,plan6a,plan8a")
    ap.add_argument("--n-deals", type=int, default=4000, help="Independent opening deals (1 seat/deal, 50/50 Seat 0 & 1)")
    ap.add_argument("--seed-base", type=int, default=20400000, help="Disjoint seed base (>= 20400000 for train)")
    ap.add_argument("--det-base-seed", type=int, default=20450000)
    ap.add_argument("--allow-dev-val", action="store_true", default=False, help="Allow Dev 20261300 for held-out val set ONLY")
    ap.add_argument("--k-per-opp", type=int, default=5, help="Paired-CRN worlds per opp arm (5 x [E_B, E_S] = K_det=10)")
    ap.add_argument("--delta-ev-thresh", type=float, default=2.5, help="Strict confident-label |ΔEV| cutoff (VP)")
    ap.add_argument("--t-thresh", type=float, default=1.5, help="Strict confident-label |t| cutoff")
    ap.add_argument("--max-class-ratio", type=float, default=3.0, help="Max majority:minority deal-level ratio (Pitfall #11)")
    ap.add_argument("--label-chunk-deals", type=int, default=500, help="Chunk size for OpeningDetEvalRunner labeling")
    ap.add_argument("--shard-decisions", type=int, default=65536, help="Decisions per output .npz shard")
    ap.add_argument("--prefix", type=str, default="stage_b_train")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--skip-trajectories", action="store_true", default=False, help="Only run Phase 1 labeling")
    args = ap.parse_args()

    _assert_safe_stage_b_seeds(args.seed_base, args.n_deals, allow_dev_val=args.allow_dev_val)
    map_pool = parse_map_pool_arg(args.maps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    t0 = time.perf_counter()
    model_b, _, _ = load_any_model(args.ckpt_b, device, use_ema=True)
    model_s, _, _ = load_any_model(args.ckpt_s, device, use_ema=True)
    model_b.eval()
    model_s.eval()
    for mdl in (model_b, model_s):
        if hasattr(mdl, "fixed_board_id") and (len(map_pool) > 1 or map_pool[0] != "map0"):
            mdl.fixed_board_id = None

    # ---- Phase 1: Opponent-Balanced Multi-World ΔEV Labeling (50/50 Seat 0 & Seat 1, 1 seat/deal) ----
    all_labels: list[dict[str, Any]] = []
    tot_label_dec = 0
    chunk_sz = max(1, int(args.label_chunk_deals))
    print(
        f"[STAGE B PHASE 1] Labeling {args.n_deals} independent deals (1 seat/deal) | maps={map_pool} | "
        f"K_det={2*args.k_per_opp} ({args.k_per_opp} vs E_B + {args.k_per_opp} vs E_S)...",
        flush=True,
    )
    for start in range(0, int(args.n_deals), chunk_sz):
        end = min(int(args.n_deals), start + chunk_sz)
        # Split even deals (seat=0) and odd deals (seat=1) so every deal evaluates exactly 1 independent seat
        # while preserving exact `di % len(map_pool)` map balance!
        for target_seat in (0, 1):
            sub_seeds = [int(args.seed_base) + d for d in range(start, end) if (d % 2) == target_seat]
            if not sub_seeds:
                continue
            runner = arknova_rs.OpeningDetEvalRunner(
                deal_seeds=sub_seeds,
                map_pool=map_pool,
                k_det=int(args.k_per_opp),
                split_sel_eval=False,
                include_true_deal=False,
                det_base_seed=int(args.det_base_seed) + start * 100 + target_seat * 17,
                v18_housing=True,
                num_threads=int(args.threads),
                max_batch_size=int(args.max_batch_size),
                mode="setup_keep",
                seats=[target_seat],
                opp_arms=[0, 1],
                use_py_rng=False,
            )
            rows, perf = run_opening_det_batched(
                runner,
                {0: model_b, 1: model_s},
                device,
                max_batch_size=args.max_batch_size,
                use_bf16=use_bf16,
            )
            tot_label_dec += int(perf["total_decisions"])
            all_labels.extend(
                _label_opening_seats(
                    rows,
                    delta_ev_thresh=args.delta_ev_thresh,
                    t_thresh=args.t_thresh,
                )
            )
        print(
            f"  [PHASE 1 PROGRESS] {end}/{args.n_deals} deals | labeled={len(all_labels)} | "
            f"B={sum(1 for r in all_labels if r['label']==1)} S={sum(1 for r in all_labels if r['label']==2)} "
            f"ambig={sum(1 for r in all_labels if r['label']==0)}",
            flush=True,
        )

    confident_raw = [r for r in all_labels if r["label"] in (1, 2)]
    confident_kept, bal_stats = _cap_majority_class_deals(
        confident_raw, max_ratio=args.max_class_ratio, seed=int(args.seed_base) + 99991
    )
    t_p1 = time.perf_counter() - t0
    print(
        f"[STAGE B PHASE 1 DONE] {len(all_labels)} seats in {t_p1:.1f}s ({tot_label_dec/max(1e-6,t_p1):,.0f} dec/s) | "
        f"confident raw B={bal_stats['raw_b']} S={bal_stats['raw_s']} -> capped(<= {args.max_class_ratio}:1) "
        f"kept B={bal_stats['kept_b']} S={bal_stats['kept_s']}",
        flush=True,
    )

    # ---- Phase 2: Two-Zone Trajectory Capture for Confident Opening Seats ----
    traj_stats: dict[str, Any] = {"skipped": bool(args.skip_trajectories)}
    shard_files: list[str] = []
    if not args.skip_trajectories and confident_kept:
        t2_0 = time.perf_counter()
        writer = _ShardWriter(out_dir / "shards", args.prefix, max_decisions_per_shard=args.shard_decisions)
        # Group by `(map_name, label, opp_arm)` with 50/50 opp split (`E_B` vs `E_S`)!
        grouped: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
        for idx, rec in enumerate(confident_kept):
            opp_arm = idx % 2  # 50% vs E_B, 50% vs E_S
            key = (str(rec["map_name"]), int(rec["label"]), int(opp_arm))
            grouped.setdefault(key, []).append((int(rec["deal_seed"]), int(rec["seat"])))

        tot_z1 = tot_z2 = tot_sk = tot_upg = tot_g = 0
        for g_idx, ((mn, lbl, opp_arm), glist) in enumerate(sorted(grouped.items())):
            t_mdl = model_b if lbl == 1 else model_s
            o_mdl = model_b if opp_arm == 0 else model_s
            gs = _capture_teacher_trajectories_for_group(
                glist,
                mn,
                teacher_model=t_mdl,
                opp_model=o_mdl,
                label_val=lbl,
                writer=writer,
                device=device,
                threads=args.threads,
                max_batch_size=args.max_batch_size,
                use_bf16=use_bf16,
                det_seed=int(args.det_base_seed) + 700000 + g_idx * 97,
            )
            tot_g += gs["games"]
            tot_z1 += gs["zone1"]
            tot_z2 += gs["zone2"]
            tot_sk += gs["setup_keep"]
            tot_upg += gs["upgrade"]
        writer.flush()
        shard_files = writer.shard_files
        t_p2 = time.perf_counter() - t2_0
        traj_stats = {
            "skipped": False,
            "games_captured": tot_g,
            "total_decisions": writer.total_decisions,
            "total_options": writer.total_options,
            "zone1_decisions": tot_z1,
            "zone2_decisions": tot_z2,
            "setup_keep_rows": tot_sk,
            "upgrade_rows": tot_upg,
            "num_shards": len(shard_files),
            "shard_files": shard_files,
            "elapsed_s": round(t_p2, 2),
        }
        print(
            f"[STAGE B PHASE 2 DONE] {tot_g} confident trajectories -> {writer.total_decisions:,} decisions "
            f"(Z1={tot_z1:,}, Z2={tot_z2:,}, SetupKeep={tot_sk:,}, Upg={tot_upg:,}) in {len(shard_files)} shards ({t_p2:.1f}s)",
            flush=True,
        )

    manifest = {
        "stage": "track4_stage_b_labels",
        "prefix": args.prefix,
        "ckpt_b": str(args.ckpt_b),
        "ckpt_s": str(args.ckpt_s),
        "maps": map_pool,
        "n_deals": int(args.n_deals),
        "seed_base": int(args.seed_base),
        "allow_dev_val": bool(args.allow_dev_val),
        "k_per_opp": int(args.k_per_opp),
        "delta_ev_thresh": float(args.delta_ev_thresh),
        "t_thresh": float(args.t_thresh),
        "max_class_ratio": float(args.max_class_ratio),
        "balance_stats": bal_stats,
        "n_total_labeled": len(all_labels),
        "n_ambiguous": sum(1 for r in all_labels if r["label"] == 0),
        "phase1_elapsed_s": round(t_p1, 2),
        "trajectories": traj_stats,
        "labels": all_labels,
    }
    manifest_path = out_dir / f"{args.prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[STAGE B SAVED] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
