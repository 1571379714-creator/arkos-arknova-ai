#!/usr/bin/env python3
"""Track #4 (`M4-Free5`) High-Speed Upgrade-Frame-Only Unbiased ExIt Collector.

Implements `TRACK4_FREE5_SEARCH_SPEC.md §3.2-3.3`:
  - Runs `MacroH2HRunner` in mirror mode with `frame_scope = 4` (`UpgradeOnly`),
    `force_expand_all_upgrades = True`, `upgrade_prior_weight = 0.0`, equal
    `num_worlds = endgame_worlds = 32` (`halving_first_worlds = 0`, `verify_extra_worlds = 0`,
    `top_two_racing = False`) so EVERY legal upgrade choice (`2..=6` options) receives an exact,
    unbiased, selection-bias-free Paired-CRN `16-ply` rollout Q-vector!
  - On all ~173 non-upgrade decisions/seat/game: executes 0-sim Greedy `M4-Free5` while uniformly
    sampling `capture_anchor_prob` (~8.5%, ~15 states/seat-game) into a companion non-upgrade
    anchor buffer (`state + options + frozen logp_0`, 0 extra search cost).
  - Strictly de-privileged (`privileged = false`, 0-bit Zero-Leak) packed `v18` `.npz` shards
    via `runner.drain_upgrade_exit_batch()` and `runner.drain_anchor_batch()`.
  - Hard disjoint seed guard (`seed_base >= 20350000`), atomic `.npz` sharding with `--resume`,
    zero-copy `PinnedStagingBuffer` + optional `--cuda-graph-policy`, and `allow_nan=False` JSON.

Usage:
  python3 collect_upgrade_exit.py \
      --ckpt /content/research_opt/runs/m4_free5_p2/ema_final.pt \
      --out-dir /content/research_opt/free5_exit_data \
      --n-games 1536 --shard-games 128 --map-pool 10maps --cuda-graph-policy --resume
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
for _candidate in (
    os.environ.get("ARKNOVA_RS_ROOT", ""),
    os.environ.get("ARKNOVA_ORACLE_ROOT", ""),
    str(_THIS_FILE.parents[2] / "arknova-rs"),
):
    if _candidate and os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

import arknova_rs
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.eval_ladder import load_any_model
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_bench import (
    _assert_has_obs_value,
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_value_only,
)

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")

# Sacred Holdout, Dev, and Track #3 collector seed ranges that MUST NEVER overlap!
MIN_ALLOWED_SEED_BASE = 20350000
FORBIDDEN_SEED_RANGES = (
    (20261209, 20261209 + 2000),
    (20261219, 20261219 + 2000),
    (20261300, 20261300 + 2000),
    (20262000, 20262000 + 2000),
    (20310000, 20310000 + 10000),
)

ALL_10_MAPS = [
    "map0", "plana", "plan1a", "plan2a", "plan3a",
    "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
]

UPGRADE_NAMES = ("animals", "build", "cards", "association", "sponsors")


def _assert_disjoint_seeds(seed_base: int, n_deals: int) -> None:
    lo, hi = int(seed_base), int(seed_base) + int(n_deals)
    if lo < MIN_ALLOWED_SEED_BASE:
        raise ValueError(
            f"SEED GUARD REFUSAL: seed_base={lo} < {MIN_ALLOWED_SEED_BASE}! "
            "Use seed_base >= 20350000 to stay strictly disjoint from Dev, Holdout, and Track #3."
        )
    for flo, fhi in FORBIDDEN_SEED_RANGES:
        if lo < fhi and hi > flo:
            raise ValueError(
                f"SEED CONTAMINATION REFUSAL: deal range [{lo}, {hi}) overlaps "
                f"forbidden range [{flo}, {fhi})!"
            )


def _parse_maps(raw: str) -> list[str]:
    s = raw.strip().lower()
    if s in ("10maps", "all10", "all"):
        return list(ALL_10_MAPS)
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def build_upgrade_exit_spec(
    *,
    v18_housing: bool,
    obs_value: bool,
    num_worlds: int,
    horizon_turns: int,
    endgame_horizon_turns: int,
    anchor_prob: float,
    terminal_anchor_mode: int,
    opp_reply_cands: int,
    me_next_cands: int,
    leaf_mgn_w: float,
) -> dict[str, Any]:
    """Exact `TRACK4_FREE5_SEARCH_SPEC.md §3.2` unbiased `UpgradeOnly` collector MacroConfig."""
    k = int(num_worlds)
    return {
        "kind": "macro",
        "v18_housing": bool(v18_housing),
        "privileged": not bool(obs_value),
        "frame_scope": 4,  # UpgradeOnly (with is_open / is_eg short-circuit guard in Rust!)
        "force_expand_all_upgrades": True,
        "upgrade_prior_weight": 0.0,  # Strictly unbiased raw Q (zero prior contamination!)
        "num_worlds": k,
        "opening_worlds": k,
        "endgame_worlds": k,  # Equal K across BOTH midgame & endgame upgrade frames!
        "horizon_turns": int(horizon_turns),
        "opening_horizon_turns": int(horizon_turns),
        "endgame_vp_thresh": -22,
        "endgame_horizon_turns": int(endgame_horizon_turns),
        "max_rollout_steps": 300,
        "max_cands": 6,
        "opening_max_cands": 6,
        "skip_p1_thresh": 0.999,
        "endgame_skip_p1_thresh": 0.999,
        "turn_skip_p1_thresh": 0.999,
        "min_cand_prob": 0.0,
        "prior_weight": 0.0,
        "halving_first_worlds": 0,  # Equal K on ALL 2..=6 options!
        "verify_extra_worlds": 0,
        "verify_stage3_worlds": 0,
        "top_two_racing": False,
        "term_mgn_w": float(leaf_mgn_w),
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "terminal_anchor_mode": int(terminal_anchor_mode),
        "use_public_info_v2": True,
        "opp_reply_cands": int(opp_reply_cands),
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.70,
        "me_next_cands": int(me_next_cands),
        "me_next_p_thresh": 0.85,
        "me_max_w": 0.75,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "capture_upgrade_exit": True,
        "capture_anchor_prob": float(anchor_prob),
    }


def _atomic_save_npz(out_path: Path, arrays: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out_path)


def _validate_upgrade_batch(batch: dict[str, Any], expected_k: int) -> dict[str, Any]:
    for k in batch:
        if k.startswith("priv_"):
            raise RuntimeError(f"ZERO-LEAK VIOLATION: upgrade shard contains privileged key '{k}'!")
    n = int(batch["num_rows"])
    m = int(batch["total_options"])
    if n == 0:
        raise RuntimeError("Empty upgrade exit batch drained from shard!")
    counts = np.asarray(batch["counts"], dtype=np.int32)
    owner = np.asarray(batch["owner"], dtype=np.int32)
    if int(counts.sum()) != m or int(owner.shape[0]) != m:
        raise RuntimeError(f"Ragged option mismatch: counts.sum()={int(counts.sum())}, m={m}, owner={owner.shape}")
    n_opts = np.asarray(batch["n_opts"], dtype=np.uint8)
    if not np.all((n_opts >= 2) & (n_opts <= 6)):
        raise RuntimeError(f"Invalid upgrade n_opts outside [2, 6]: min={n_opts.min()} max={n_opts.max()}")
    if not np.array_equal(counts, n_opts.astype(np.int32)):
        raise RuntimeError("Mismatch between ragged counts and n_opts on upgrade exit batch!")
    k_worlds = np.asarray(batch["k_worlds"], dtype=np.uint16)
    if not np.all(k_worlds == int(expected_k)):
        raise RuntimeError(
            f"Unbalanced K-worlds in upgrade exit batch: expected exact {expected_k}, "
            f"got [{int(k_worlds.min())}, {int(k_worlds.max())}]!"
        )
    q_mean = np.asarray(batch["q_mean"], dtype=np.float32)
    q_se = np.asarray(batch["q_se_vs_best"], dtype=np.float32)
    pi_0 = np.asarray(batch["pi_0"], dtype=np.float32)
    if not (np.all(np.isfinite(q_mean)) and np.all(np.isfinite(q_se)) and np.all(np.isfinite(pi_0))):
        raise RuntimeError("Non-finite value detected in q_mean / q_se_vs_best / pi_0!")
    if np.any(q_se < -1e-6):
        raise RuntimeError(f"Negative q_se_vs_best detected: min={float(q_se.min())}")

    chosen = np.asarray(batch["chosen_idx"], dtype=np.uint8)
    greedy = np.asarray(batch["greedy_idx"], dtype=np.uint8)
    override_rate = float(np.mean(chosen != greedy))
    # Compute mean ΔQ of search argmax vs greedy_idx (exact value of search override on upgrade frames)
    rows = np.arange(n)
    dq_gain = q_mean[rows, chosen] - q_mean[rows, greedy]
    return {
        "n_rows": n,
        "total_options": m,
        "pack_len": int(batch["pack_len"]),
        "override_rate": round(override_rate, 5),
        "mean_search_dq_vs_greedy": round(float(np.mean(dq_gain)), 6),
        "mean_q_se_vs_best": round(float(np.mean(q_se[q_se > 0.0])) if np.any(q_se > 0.0) else 0.0, 6),
        "uow_frac": round(float(np.mean(np.asarray(batch["frame_kind"]) == 1)), 4),
    }


def _validate_anchor_batch(batch: dict[str, Any]) -> dict[str, Any]:
    for k in batch:
        if k.startswith("priv_"):
            raise RuntimeError(f"ZERO-LEAK VIOLATION: anchor shard contains privileged key '{k}'!")
    n = int(batch["num_rows"])
    m = int(batch["total_options"])
    if n == 0:
        raise RuntimeError("Empty non-upgrade anchor batch drained from shard!")
    counts = np.asarray(batch["counts"], dtype=np.int32)
    owner = np.asarray(batch["owner"], dtype=np.int32)
    logp_0 = np.asarray(batch["logp_0"], dtype=np.float32)
    if int(counts.sum()) != m or int(owner.shape[0]) != m or int(logp_0.shape[0]) != m:
        raise RuntimeError(
            f"Anchor ragged mismatch: counts.sum()={int(counts.sum())}, m={m}, logp_0={logp_0.shape}"
        )
    if not np.all(np.isfinite(logp_0)):
        raise RuntimeError("Non-finite logp_0 in anchor shard!")
    fks = list(batch["frame_kind"])
    if len(fks) != n:
        raise RuntimeError(f"Anchor frame_kind len {len(fks)} != num_rows {n}")
    bad = [fk for fk in fks if fk in ("upgrade", "upgrade_or_worker")]
    if bad:
        raise RuntimeError(f"Anchor shard leaked upgrade frames: {len(bad)}")
    fk_counts: dict[str, int] = {}
    for fk in fks:
        fk_counts[str(fk)] = fk_counts.get(str(fk), 0) + 1
    return {
        "n_rows": n,
        "total_options": m,
        "pack_len": int(batch["pack_len"]),
        "top_frames": dict(sorted(fk_counts.items(), key=lambda kv: -kv[1])[:8]),
    }


def _run_shard(
    shard_idx: int,
    deal_seeds: list[int],
    model: Any,
    enc_ver: int,
    spec: dict[str, Any],
    map_pool: list[str],
    device: torch.device,
    *,
    num_threads: int,
    max_batch_size: int,
    obs_value: bool,
    leaf_mgn_w: float,
    use_bf16: bool,
    cuda_graph_policy: bool,
    out_dir: Path,
) -> dict[str, Any]:
    games = [(int(ds), s) for ds in deal_seeds for s in (0, 1)]
    n_games = len(games)
    eff_bs = max(64, int(max_batch_size))

    runner = arknova_rs.MacroH2HRunner(
        games,
        spec,
        spec,
        det_base_seed=int(deal_seeds[0]) * 13 + 7919,
        num_threads=int(num_threads),
        max_batch_size=eff_bs,
        use_py_rng=False,
        map_pool=map_pool,
        b_map_pool=None,
    )

    buf = PinnedStagingBuffer(
        eff_bs,
        encoder_version=enc_ver,
        max_seats=2,
        privileged=(not obs_value),
        option_cap=max(65536, eff_bs * 64),
        pin_memory=(device.type == "cuda"),
    )
    cg = CudaGraphPolicyRunner(model, use_bf16=use_bf16) if cuda_graph_policy else None
    empty_f32 = np.zeros(0, dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pol_st = val_st = pv_st = 0
    gpu_s = rust_s = 0.0

    while True:
        tr0 = time.perf_counter()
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
        rust_s += time.perf_counter() - tr0
        if nxt is None:
            break
        _mid, kind, bs, tot_opts, pk, _priv = nxt
        tg0 = time.perf_counter()
        if kind == "policy":
            pol_st += bs
            l_np = _forward_packed_policy_only(model, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg)
            v_np = empty_f32
        elif kind == "value":
            val_st += bs
            l_np = empty_f32
            v_np = _forward_packed_value_only(
                model, buf, bs, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w
            )
        else:
            pv_st += bs
            l_np, v_np = _forward_packed_policy_value(
                model, buf, bs, tot_opts, pk, device, use_bf16, obs_only=obs_value, leaf_mgn_w=leaf_mgn_w
            )
        gpu_s += time.perf_counter() - tg0
        tr1 = time.perf_counter()
        runner.submit_evals(l_np, v_np)
        rust_s += time.perf_counter() - tr1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    raw_res = runner.results()
    tel = runner.telemetry()
    # Verify frame_scope=4 searched ZERO non-upgrade frames!
    for fk, (_tot, srch, _ov) in tel.get("by_frame_a", {}).items():
        if fk not in ("upgrade", "upgrade_or_worker") and int(srch) > 0:
            raise RuntimeError(f"SCOPE-4 VIOLATION: searched non-upgrade frame '{fk}' ({srch} times)!")

    upg_batch = runner.drain_upgrade_exit_batch(v18_housing=(enc_ver >= 18))
    anc_batch = runner.drain_anchor_batch(v18_housing=(enc_ver >= 18))
    upg_stats = _validate_upgrade_batch(upg_batch, expected_k=int(spec["num_worlds"]))
    anc_stats = _validate_anchor_batch(anc_batch)

    # Save upgrade shard
    upg_arrays = {k: v for k, v in upg_batch.items() if k not in ("num_rows", "total_options", "pack_len")}
    upg_arrays["pack_len"] = np.int32(upg_batch["pack_len"])
    upg_path = out_dir / f"upgrade_exit_shard_{shard_idx:04d}.npz"
    _atomic_save_npz(upg_path, upg_arrays)

    # Save companion anchor shard (store frame_kind as fixed UTF-8 string array, no object pickle!)
    anc_arrays = {
        k: (np.asarray(v, dtype="U24") if k == "frame_kind" else v)
        for k, v in anc_batch.items()
        if k not in ("num_rows", "total_options", "pack_len")
    }
    anc_arrays["pack_len"] = np.int32(anc_batch["pack_len"])
    anc_path = out_dir / f"anchor_shard_{shard_idx:04d}.npz"
    _atomic_save_npz(anc_path, anc_arrays)

    # Aggregate seat-level upgrade diversity telemetry across this shard
    trunc_games = sum(1 for r in raw_res if r.get("truncated", False))
    first_upg_cnt = [0] * 6  # [An, Bu, Ca, As, Sp, none]
    upg_taken_cnt = [0] * 5
    bu_sp_both = 0
    fast_le3 = 0
    total_seats = 0
    for r in raw_res:
        for s in r["seats"]:
            total_seats += 1
            mask = int(s["upgrades_mask"])
            for b in range(5):
                if (mask >> b) & 1:
                    upg_taken_cnt[b] += 1
            if (mask & 0x12) == 0x12:
                bu_sp_both += 1
            if mask.bit_count() <= 3:
                fast_le3 += 1
            fut = int(s.get("first_upg_taken", 255))
            first_upg_cnt[fut if 0 <= fut < 5 else 5] += 1

    shard_meta = {
        "shard_idx": shard_idx,
        "deal_seed_lo": int(deal_seeds[0]),
        "deal_seed_hi": int(deal_seeds[-1]),
        "n_games": n_games,
        "truncated_games": int(trunc_games),
        "elapsed_s": round(dt, 2),
        "s_per_game": round(dt / max(1, n_games), 3),
        "gpu_s": round(gpu_s, 2),
        "rust_s": round(rust_s, 2),
        "pol_states": int(pol_st),
        "val_states": int(val_st),
        "pv_states": int(pv_st),
        "upgrade_shard": upg_path.name,
        "anchor_shard": anc_path.name,
        "upgrade_stats": upg_stats,
        "anchor_stats": anc_stats,
        "upgrade_switch_counts_a": [int(x) for x in tel.get("upgrade_switch_counts", [0] * 5)],
        "seat_telemetry": {
            "total_seats": total_seats,
            "upg_taken_cnt": upg_taken_cnt,
            "first_upg_cnt": first_upg_cnt,
            "bu_sp_both_cnt": bu_sp_both,
            "fast_le3_cnt": fast_le3,
        },
    }
    (out_dir / f"shard_{shard_idx:04d}_meta.json").write_text(
        json.dumps(shard_meta, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[SHARD {shard_idx:04d}] games={n_games} ({dt:.1f}s, {dt / max(1, n_games):.2f}s/g) | "
        f"upg_rows={upg_stats['n_rows']} (ov={100 * upg_stats['override_rate']:.1f}%, "
        f"dQ={upg_stats['mean_search_dq_vs_greedy']:+.4f}) | "
        f"anc_rows={anc_stats['n_rows']} | trunc={trunc_games}",
        flush=True,
    )
    return shard_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect unbiased Upgrade-Only ExIt + Anchor shards.")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to post-Phase-2 M4-Free5 checkpoint.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output shard directory.")
    ap.add_argument("--n-games", type=int, default=1536, help="Total mirror games (even; 2 per deal).")
    ap.add_argument("--shard-games", type=int, default=128, help="Mirror games per shard (even).")
    ap.add_argument("--seed-base", type=int, default=20350000, help="Disjoint deal seed base (>= 20350000).")
    ap.add_argument("--map-pool", type=str, default="10maps", help="'10maps' or comma-separated map names.")
    ap.add_argument("--num-worlds", type=int, default=32, help="Equal Paired-CRN K worlds (midgame & endgame).")
    ap.add_argument("--horizon-turns", type=int, default=16)
    ap.add_argument("--endgame-horizon-turns", type=int, default=99)
    ap.add_argument("--anchor-prob", type=float, default=0.085, help="Uniform non-upgrade anchor sampling prob.")
    ap.add_argument("--terminal-anchor-mode", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--opp-reply-cands", type=int, default=2)
    ap.add_argument("--me-next-cands", type=int, default=2)
    ap.add_argument("--leaf-mgn-w", type=float, default=0.15)
    ap.add_argument("--obs-value", action="store_true", default=False, help="Use V_obs instead of V_world.")
    ap.add_argument("--num-threads", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False)
    ap.add_argument("--resume", action="store_true", default=False)
    args = ap.parse_args()

    if args.n_games <= 0 or args.n_games % 2 != 0:
        raise ValueError(f"--n-games must be a positive even integer (got {args.n_games})")
    if args.shard_games <= 0 or args.shard_games % 2 != 0:
        raise ValueError(f"--shard-games must be a positive even integer (got {args.shard_games})")
    if not (0.0 < args.anchor_prob <= 1.0):
        raise ValueError(f"--anchor-prob must be in (0, 1] (got {args.anchor_prob})")

    n_deals = args.n_games // 2
    shard_deals = args.shard_games // 2
    _assert_disjoint_seeds(args.seed_base, n_deals)
    map_pool = _parse_maps(args.map_pool)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind, _ = load_any_model(args.ckpt, device, use_ema=True)
    if kind != "ppo":
        raise RuntimeError(f"Expected FastArkNovaPPONet ('ppo'), got '{kind}'")
    if args.obs_value:
        _assert_has_obs_value(model, True)
    # Enforce strictly FREE upgrade policy (refuse stale Drop-1 specialist masks!)
    if getattr(model, "forbid_upgrade_actions", ()) or getattr(model, "forbid_uow_upgrade_at_1w", False):
        raise RuntimeError(
            "REFUSAL: collector checkpoint has non-empty static forbid_upgrade_actions / "
            "forbid_uow_upgrade_at_1w! Collect ExIt strictly from a 100% FREE M4-Free5 model."
        )
    enc_ver = int(getattr(model, "encoder_version", 18))
    prev_fb = getattr(model, "fixed_board_id", None)
    if len(map_pool) > 1 or map_pool[0].lower() != "map0":
        if hasattr(model, "fixed_board_id"):
            model.fixed_board_id = None

    spec = build_upgrade_exit_spec(
        v18_housing=(enc_ver >= 18),
        obs_value=args.obs_value,
        num_worlds=args.num_worlds,
        horizon_turns=args.horizon_turns,
        endgame_horizon_turns=args.endgame_horizon_turns,
        anchor_prob=args.anchor_prob,
        terminal_anchor_mode=args.terminal_anchor_mode,
        opp_reply_cands=args.opp_reply_cands,
        me_next_cands=args.me_next_cands,
        leaf_mgn_w=args.leaf_mgn_w,
    )

    shard_metas: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    try:
        shard_idx = 0
        for d0 in range(0, n_deals, shard_deals):
            d1 = min(n_deals, d0 + shard_deals)
            deal_seeds = [int(args.seed_base) + d for d in range(d0, d1)]
            upg_p = args.out_dir / f"upgrade_exit_shard_{shard_idx:04d}.npz"
            anc_p = args.out_dir / f"anchor_shard_{shard_idx:04d}.npz"
            meta_p = args.out_dir / f"shard_{shard_idx:04d}_meta.json"
            if args.resume and upg_p.is_file() and anc_p.is_file() and meta_p.is_file():
                sm = json.loads(meta_p.read_text(encoding="utf-8"))
                shard_metas.append(sm)
                print(
                    f"[SHARD {shard_idx:04d}] RESUMED existing "
                    f"(upg={sm['upgrade_stats']['n_rows']}, anc={sm['anchor_stats']['n_rows']})",
                    flush=True,
                )
            else:
                sm = _run_shard(
                    shard_idx,
                    deal_seeds,
                    model,
                    enc_ver,
                    spec,
                    map_pool,
                    device,
                    num_threads=args.num_threads,
                    max_batch_size=args.max_batch_size,
                    obs_value=args.obs_value,
                    leaf_mgn_w=args.leaf_mgn_w,
                    use_bf16=(not args.no_bf16),
                    cuda_graph_policy=args.cuda_graph_policy,
                    out_dir=args.out_dir,
                )
                shard_metas.append(sm)
            shard_idx += 1
    finally:
        if hasattr(model, "fixed_board_id"):
            model.fixed_board_id = prev_fb

    tot_games = sum(int(m["n_games"]) for m in shard_metas)
    tot_upg = sum(int(m["upgrade_stats"]["n_rows"]) for m in shard_metas)
    tot_anc = sum(int(m["anchor_stats"]["n_rows"]) for m in shard_metas)
    tot_trunc = sum(int(m["truncated_games"]) for m in shard_metas)
    tot_seats = max(1, sum(int(m["seat_telemetry"]["total_seats"]) for m in shard_metas))
    agg_upg_taken = [
        sum(int(m["seat_telemetry"]["upg_taken_cnt"][b]) for m in shard_metas) for b in range(5)
    ]
    agg_first_upg = [
        sum(int(m["seat_telemetry"]["first_upg_cnt"][b]) for m in shard_metas) for b in range(6)
    ]
    agg_bu_sp = sum(int(m["seat_telemetry"]["bu_sp_both_cnt"]) for m in shard_metas)
    agg_fast_le3 = sum(int(m["seat_telemetry"]["fast_le3_cnt"]) for m in shard_metas)
    agg_ov = (
        sum(float(m["upgrade_stats"]["override_rate"]) * int(m["upgrade_stats"]["n_rows"]) for m in shard_metas)
        / max(1, tot_upg)
    )
    agg_dq = (
        sum(
            float(m["upgrade_stats"]["mean_search_dq_vs_greedy"]) * int(m["upgrade_stats"]["n_rows"])
            for m in shard_metas
        )
        / max(1, tot_upg)
    )
    agg_switches = [
        sum(int(m["upgrade_switch_counts_a"][b]) for m in shard_metas) for b in range(5)
    ]

    summary = {
        "ckpt": str(args.ckpt),
        "out_dir": str(args.out_dir),
        "seed_base": int(args.seed_base),
        "n_deals": n_deals,
        "n_games": tot_games,
        "n_shards": len(shard_metas),
        "truncated_games": tot_trunc,
        "map_pool": map_pool,
        "spec": spec,
        "total_upgrade_rows": tot_upg,
        "total_anchor_rows": tot_anc,
        "mean_override_rate": round(agg_ov, 5),
        "mean_search_dq_vs_greedy": round(agg_dq, 6),
        "upgrade_switch_counts_a": dict(zip(UPGRADE_NAMES, agg_switches)),
        "seat_upgrade_rates": {
            UPGRADE_NAMES[b]: round(agg_upg_taken[b] / tot_seats, 4) for b in range(5)
        },
        "seat_first_upg_rates": {
            (UPGRADE_NAMES[b] if b < 5 else "none"): round(agg_first_upg[b] / tot_seats, 4)
            for b in range(6)
        },
        "seat_bu_sp_both_rate": round(agg_bu_sp / tot_seats, 4),
        "seat_fast_le3_rate": round(agg_fast_le3 / tot_seats, 4),
        "wall_elapsed_s": round(time.perf_counter() - t_all, 2),
        "shards": shard_metas,
    }
    (args.out_dir / "collect_upgrade_exit_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[COLLECT UPGRADE EXIT DONE] games={tot_games} upg_rows={tot_upg:,} anc_rows={tot_anc:,} "
        f"ov={100 * agg_ov:.1f}% dQ={agg_dq:+.4f} trunc={tot_trunc} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
