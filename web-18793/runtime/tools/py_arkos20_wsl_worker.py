"""Persistent WSL2 ROCm HIP-Graph GPU / Pure-CPU MacroSearch v4.3 + Learned BeliefNet worker
for Arkos 2.0 v4 (M5-v4-20M, 4.5B + CRN-RGSC, `ema_45b_multihead.pt`).

Uses the repository's `arknova-rs/` workspace (`py_ext/arknova_rs.*`,
`python/search/run_macro_v5.py`, `python/search/cuda_graph_policy.py`), serving 2-player Marine
Worlds Action Draft across ALL 25 maps (symmetric and asymmetric per-seat matchups, with or
without promo packs) with:
  - Calibrated zero-leak `V_obs` + `aux_inc_obs` (`<0.5ms`, `ECE=0.0143`)
  - Learned BeliefNet V1 (`17-way BeliefFinal T=0.80 min_turn=10` + `16-way BeliefHand beta=0.35`, `s2=False`)
  - ROCm HIP Graph acceleration (`allow_rocm=True, capture_value_graph=True`) when `device == "cuda"`
  - Strict zero-GPU pure-CPU mode when `device == "cpu"`

5-tier search ladder (aligned with HTTP `botBudget` enum `low | medium | high | max | ultra`):
  - low    (greedy / fast / none):      0-sim Arkos 2.0 4.5B policy + zero-leak V_obs
  - medium (light / macrofast):         V5 Light v4.3 + Learned BeliefNet
  - high   (v43_fast / standard):       v4.3-Fast + Learned BeliefNet (2500ms interactive cap on GPU)
  - max    (v43_pro / studentt_v64):    v4.3-Pro + Learned BeliefNet
  - ultra  (v43_titan / gen4_titan):    v4.3-Titan + Learned BeliefNet (flagship)

Ops:
  - `ping`: health & capability metadata
  - `macro_choose`: incremental ParityEnv sync -> `low` or `run_single_macro_search` + `estimate_root_vobs_winrate`
    returning full `probs`, `chosen_idx`, `cands`, `cand_scores`, `v_obs`, `belief_*`, `stats`
  - `batch_eval_history`: single-pass Rust `ParityEnv` replay + batched 0-sim Policy + `V_obs` for `/analysis`
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


_REPO_ROOT = Path(__file__).resolve().parents[3]
_V5_REPO = Path(
    os.environ.get("ARKNOVA_RS_V20_ROOT")
    or os.environ.get("ARKOS_RS_V20_REPO")
    or str(_REPO_ROOT / "arknova-rs")
)
_V5_PY_EXT = Path(
    os.environ.get("ARKNOVA_RS_V20_PKG")
    or os.environ.get("ARKOS_RS_V20_PKG")
    or str(_V5_REPO / "py_ext")
)
_DEFAULT_CKPT = os.environ.get(
    "ARKNOVA_ARKOS20_CKPT",
    str(_REPO_ROOT / "models" / "arkos-2.0" / "arkos_2.0_4.5b_multihead.pt"),
)

_PRESET_ALIASES: dict[str, str] = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "greedy": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "v43_fast": "high",
    "max": "max",
    "studentt_v64": "max",
    "v43_pro": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43_titan": "ultra",
    "titan": "ultra",
}

_BELIEF_FLAGS: dict[str, Any] = {
    "use_learned_belief": True,
    "belief_final_temp": 0.80,
    "belief_final_min_turn": 10,
    "belief_hand_beta": 0.35,
    "s2_adaptive_worlds": False,
}


def _norm_key(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return raw.strip()


def _softmax(logits: np.ndarray) -> list[float]:
    if logits.size == 0:
        return []
    m = float(np.max(logits))
    ex = np.exp(logits - m)
    s = float(np.sum(ex))
    if not math.isfinite(s) or s <= 0.0:
        return [1.0 / logits.size] * int(logits.size)
    return [float(x / s) for x in ex]


def _collate_unpacked(batches: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
    state_keys = ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "counts")
    opt_keys = ("option_words", "option_cards", "option_numbers", "option_cell_ids", "option_slots")
    out: dict[str, Any] = {}
    for k in state_keys:
        out[k] = np.ascontiguousarray(np.concatenate([b[k] for b in batches], axis=0))
    for k in opt_keys:
        out[k] = np.ascontiguousarray(np.concatenate([b[k] for b in batches], axis=0))
    owners = []
    for i, b in enumerate(batches):
        n_opt = int(b["counts"][0])
        owners.append(np.full((n_opt,), i, dtype=np.int64))
    out["owner"] = np.ascontiguousarray(np.concatenate(owners, axis=0))
    pk = max(1, max(int(b.get("pack_len", 1)) for b in batches))
    return out, pk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=_DEFAULT_CKPT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--v5-repo", default=str(_V5_REPO))
    ap.add_argument("--arknova-rs-pkg", default=str(_V5_PY_EXT))
    ap.add_argument("--disable-belief", action="store_true")
    args = ap.parse_args()

    v5_repo = Path(args.v5_repo).resolve()
    v5_ext = Path(args.arknova_rs_pkg).expanduser().resolve()
    if not v5_ext.is_dir():
        for cand in (v5_repo / "py_ext", v5_repo / "pylibs", v5_repo / "py_pkg"):
            if cand.is_dir():
                v5_ext = cand.resolve()
                break
    os.environ["ARKNOVA_RS_ROOT"] = str(v5_repo)
    os.environ["ARKOS_RS_V20_PKG"] = str(v5_ext)
    for p in (str(v5_repo), str(v5_ext)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    eff_dev = str(args.device).strip().lower()
    if eff_dev == "auto" or (eff_dev == "cuda" and not torch.cuda.is_available()):
        eff_dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(eff_dev)
    is_cuda = device.type == "cuda"
    if not is_cuda and torch.get_num_threads() > 6:
        torch.set_num_threads(6)

    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
    from python.search.cuda_graph_policy import CudaGraphPolicyRunner
    from python.search.run_macro_v5 import (
        INTERACTIVE_TIME_BUDGET_MS,
        TITAN_BUDGET,
        V43_ALGO_FLAGS,
        V43_E0_BASE,
        V5_LIGHT_BASE,
        _forward_unpacked_policy_only,
        _forward_unpacked_policy_value,
        assert_isolated_arknova_rs,
        estimate_root_vobs_winrate,
        run_single_macro_search,
    )

    so_path = assert_isolated_arknova_rs()
    if is_cuda:
        try:
            configure_rocm_sdpa()
        except Exception:
            pass

    model, _meta = load_ppo_checkpoint(str(args.checkpoint), device, use_ema=True)
    model.eval()
    if hasattr(model, "fixed_board_id") and getattr(model, "fixed_board_id") is not None:
        model.fixed_board_id = None

    has_vobs = bool(getattr(model, "use_obs_value", False))
    has_belief = bool(getattr(model, "use_obs_belief", False)) and (not args.disable_belief)
    belief_cfg = dict(_BELIEF_FLAGS) if has_belief else {
        "use_learned_belief": False,
        "belief_final_temp": 0.0,
        "belief_final_min_turn": 6,
        "belief_hand_beta": 0.0,
        "s2_adaptive_worlds": False,
    }

    presets: dict[str, dict[str, Any]] = {
        "medium": {
            **V5_LIGHT_BASE,
            **V43_ALGO_FLAGS,
            **belief_cfg,
            "max_seats": 2,
            "v18_housing": True,
            "time_budget_ms": 0,
        },
        "high": {
            **V43_E0_BASE,
            **V43_ALGO_FLAGS,
            **belief_cfg,
            "max_seats": 2,
            "v18_housing": True,
            # Interactive 2.5s cap only on GPU (on CPU, wall-clock cap would prematurely cut Stage 1).
            "time_budget_ms": INTERACTIVE_TIME_BUDGET_MS if is_cuda else 0,
        },
        "max": {
            **V43_E0_BASE,
            **V43_ALGO_FLAGS,
            **belief_cfg,
            "max_seats": 2,
            "v18_housing": True,
            "num_worlds": 20,
            "horizon_turns": 16,
            "max_rollout_steps": 300,
            "max_cands": 6,
            "opening_worlds": 32,
            "opening_horizon_turns": 14,
            "opening_max_cands": 10,
            "endgame_worlds": 32,
            "endgame_horizon_turns": 99,
            "halving_first_worlds": 0,
            "expand_turn_macros": 3,
            "me_next_cands": 1,
            "verify_extra_worlds": 24,
            "verify_stage3_worlds": 32,
            "time_budget_ms": 0,
        },
        "ultra": {
            **V43_E0_BASE,
            **TITAN_BUDGET,
            **V43_ALGO_FLAGS,
            **belief_cfg,
            "max_seats": 2,
            "v18_housing": True,
            "time_budget_ms": 0,
        },
    }

    max_bs = 2048 if is_cuda else 512
    staging_buf = PinnedStagingBuffer(
        max_bs,
        encoder_version=int(getattr(model, "encoder_version", 18)),
        max_seats=int(getattr(model, "max_seats", 2)),
        privileged=True,
        option_cap=max(65536, max_bs * 64),
        pin_memory=is_cuda,
    )
    cg_runner: CudaGraphPolicyRunner | None = None
    if is_cuda:
        try:
            cg_runner = CudaGraphPolicyRunner(
                model,
                use_bf16=True,
                allow_rocm=True,
                capture_value_graph=True,
            )
        except Exception:
            cg_runner = None

    # room_code -> ((seed, seat_maps, promo_tuple, merge_effect_choices), synced_steps, ParityEnv)
    # synced_steps elements are `(seat_or_none, norm_key_json)`.
    env_cache: OrderedDict[
        str,
        tuple[tuple[int, tuple[str, str], tuple[str, ...], bool], list[tuple[int | None, str]], Any],
    ] = OrderedDict()
    cache_max = 16

    def _parse_steps(req_obj: dict[str, Any]) -> list[tuple[int | None, str]]:
        raw_steps = req_obj.get("history_steps")
        if isinstance(raw_steps, list):
            out: list[tuple[int | None, str]] = []
            for item in raw_steps:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    out.append((int(item[0]), _norm_key(str(item[1]))))
                elif isinstance(item, dict):
                    s = item.get("seat")
                    out.append((int(s) if s is not None else None, _norm_key(str(item.get("key") or ""))))
            return out
        return [(None, _norm_key(str(k))) for k in (req_obj.get("history_keys") or [])]

    def _apply_step(env_obj: Any, seat: int | None, key_json: str) -> None:
        if seat is not None and not env_obj.is_over() and int(env_obj.to_move()) != int(seat):
            if hasattr(env_obj, "bring_simultaneous_to_top"):
                env_obj.bring_simultaneous_to_top(int(seat))
        env_obj.step_by_key_json(key_json)

    def _new_parity_env(
        seed: int,
        seat_maps: tuple[str, str],
        promo_tuple: tuple[str, ...],
        merge_effect_choices: bool,
    ) -> Any:
        try:
            return arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=seat_maps[0],
                seat_maps=seat_maps,
                promo_packs=list(promo_tuple),
                merge_effect_choices=bool(merge_effect_choices),
            )
        except TypeError:
            try:
                return arknova_rs.ParityEnv(
                    seed=int(seed),
                    use_py_rng=True,
                    map_name=seat_maps[0],
                    seat_maps=seat_maps,
                    promo_packs=list(promo_tuple),
                )
            except TypeError:
                return arknova_rs.ParityEnv(
                    seed=int(seed),
                    use_py_rng=True,
                    map_name=seat_maps[0],
                    seat_maps=seat_maps,
                )

    def _sync_env(
        code: str,
        seed: int,
        seat_maps: tuple[str, str],
        promo_packs: list[str],
        merge_effect_choices: bool,
        norm_steps: list[tuple[int | None, str]],
    ) -> Any:
        sm = (str(seat_maps[0]), str(seat_maps[1]))
        promo_tuple = tuple(sorted(str(p).strip().lower() for p in promo_packs if str(p).strip()))
        cfg_key = (int(seed), sm, promo_tuple, bool(merge_effect_choices))
        entry = env_cache.get(code)
        env = None
        synced: list[tuple[int | None, str]] = []
        if entry is not None:
            prev_cfg, prev_hist, prev_env = entry
            if prev_cfg == cfg_key and len(prev_hist) <= len(norm_steps) and norm_steps[: len(prev_hist)] == prev_hist:
                env = prev_env
                synced = prev_hist
                env_cache.move_to_end(code)
        if env is None:
            env = _new_parity_env(int(seed), sm, promo_tuple, bool(merge_effect_choices))
            synced = []
        for s_seat, k in norm_steps[len(synced) :]:
            _apply_step(env, s_seat, k)
        env_cache[code] = (cfg_key, norm_steps, env)
        env_cache.move_to_end(code)
        while len(env_cache) > cache_max:
            env_cache.popitem(last=False)
        return env

    def _vobs_summary(env: Any, pre_batch: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not has_vobs:
            return None
        vo = estimate_root_vobs_winrate(
            model,
            pre_batch if pre_batch is not None else env,
            device,
            use_bf16=is_cuda,
            include_uncertainty=has_belief,
        )
        return {
            "winrate": round(float(vo["winrate"]), 5),
            "v_win_mean": round(float(vo["v_win_mean"]), 5),
            "v_mgn_mean": round(float(vo["v_mgn_mean"]), 3),
            "v_leaf_mean": round(float(vo["v_leaf_mean"]), 5),
            "rem_turns_hat": round(float(vo["rem_turns_hat"]), 2) if vo.get("rem_turns_hat") is not None else None,
            "rem_breaks_hat": round(float(vo["rem_breaks_hat"]), 2) if vo.get("rem_breaks_hat") is not None else None,
            "info_gap": round(float(vo["info_gap"]), 4) if vo.get("info_gap") is not None else None,
            "total_err": round(float(vo["total_err"]), 4) if vo.get("total_err") is not None else None,
            "source": "v_obs",
        }

    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
                "model": "arkos-2.0-4.5b-multihead",
                "soPath": str(so_path),
                "hasVObs": has_vobs,
                "hasLearnedBelief": has_belief,
                "hipGraph": cg_runner is not None,
                "searchVersion": "v4.3+BeliefNet",
                "maps": 25,
            }
        )
        + "\n"
    )
    sys.stdout.flush()

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op == "ping":
                resp: dict[str, Any] = {
                    "ok": True,
                    "device": str(device),
                    "model": "arkos-2.0-4.5b-multihead",
                    "hasVObs": has_vobs,
                    "hasLearnedBelief": has_belief,
                    "hipGraph": cg_runner is not None,
                    "searchVersion": "v4.3+BeliefNet",
                }
            elif op == "macro_choose":
                code = str(req.get("code") or "")
                seed = int(req.get("seed") or 0)
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == 2:
                    seat_maps = (str(raw_sm[0]), str(raw_sm[1]))
                else:
                    mn = str(req.get("map_name") or "map0")
                    seat_maps = (mn, mn)
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                merge_effect_choices = bool(req.get("merge_effect_choices", False))
                norm_steps = _parse_steps(req)
                caller_keys = [str(k) for k in (req.get("caller_keys") or [])]
                actor = int(req.get("actor", 0))
                raw_preset = str(req.get("preset") or "ultra").strip().lower()
                preset = _PRESET_ALIASES.get(raw_preset, "ultra")
                raw_det = req.get("det_seed")
                if raw_det is None:
                    det_seed = (20261300 ^ ((seed * 131 + len(norm_steps)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                else:
                    det_seed = int(raw_det) & 0xFFFFFFFFFFFFFFFF

                try:
                    env = _sync_env(code, seed, seat_maps, promo_packs, merge_effect_choices, norm_steps)
                except Exception as sync_exc:
                    resp = {"ok": True, "fallback": True, "reason": f"ParityEnv sync failed: {sync_exc}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if env.is_over():
                    resp = {"ok": True, "fallback": True, "reason": "game is over"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                work_env = env
                if int(work_env.to_move()) != actor:
                    if hasattr(work_env, "clone_env") and hasattr(work_env, "bring_simultaneous_to_top"):
                        work_env = work_env.clone_env()
                        work_env.bring_simultaneous_to_top(actor)

                if work_env.is_over() or int(work_env.to_move()) != actor:
                    resp = {
                        "ok": True,
                        "fallback": True,
                        "reason": f"actor/over mismatch (over={work_env.is_over()} to_move={work_env.to_move() if not work_env.is_over() else -1} actor={actor})",
                    }
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                rs_keys = [_norm_key(k) for k in work_env.legal_keys_json()]
                caller_norm = [_norm_key(k) for k in caller_keys]
                caller_idx_by_key = {k: i for i, k in enumerate(caller_norm)}
                if len(rs_keys) != len(caller_norm) or set(rs_keys) != set(caller_norm):
                    resp = {
                        "ok": True,
                        "fallback": True,
                        "reason": f"legal_keys mismatch (rs={len(rs_keys)} py={len(caller_norm)})",
                    }
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if preset == "low" or len(rs_keys) <= 1:
                    t0 = time.perf_counter()
                    pb = work_env.encode_v17(
                        privileged=False,
                        max_seats=2,
                        compact_option_cells=True,
                        omit_option_effects=True,
                        v18_housing=True,
                    )
                    ppk = int(pb["pack_len"])
                    logits = _forward_unpacked_policy_only(model, pb, ppk, device, use_bf16=is_cuda)
                    rs_probs = _softmax(logits)
                    vobs = _vobs_summary(work_env, pre_batch=pb)
                    val = float(vobs["v_win_mean"]) if vobs is not None else 0.0
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_caller_idx = max(range(len(caller_probs)), key=caller_probs.__getitem__) if caller_probs else 0
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "preset": "low",
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "searched": False,
                        "verified": False,
                        "cands": [],
                        "cand_scores": [],
                        "v_obs": vobs,
                        "belief_queried": False,
                        "stats": {
                            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "pol_states": 1,
                            "val_states": 1,
                            "bel_states": 0,
                        },
                    }
                else:
                    spec = presets[preset]
                    res, stats = run_single_macro_search(
                        work_env,
                        model,
                        spec,
                        device,
                        det_seed=det_seed,
                        num_threads=int(args.threads),
                        max_batch_size=max_bs,
                        obs_value=False,
                        use_bf16=is_cuda,
                        use_packed_obs=True,
                        cg_runner=cg_runner,
                        buf=staging_buf,
                    )
                    vobs = _vobs_summary(work_env)
                    rs_probs = [float(x) for x in res["root_probs"]]
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_rs_key = _norm_key(str(res["chosen_key_json"]))
                    chosen_caller_idx = caller_idx_by_key[chosen_rs_key]
                    mapped_cands: list[int] = []
                    mapped_scores: list[float] = []
                    for ri, sc in zip(res.get("cands") or [], res.get("cand_scores") or []):
                        ri_int = int(ri)
                        if 0 <= ri_int < len(rs_keys):
                            ci = caller_idx_by_key.get(rs_keys[ri_int])
                            if ci is not None:
                                mapped_cands.append(ci)
                                mapped_scores.append(float(sc))
                    best_sc = res.get("best_score")
                    val = (
                        float(vobs["v_win_mean"])
                        if vobs is not None
                        else (float(best_sc) if best_sc is not None else 0.0)
                    )
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "preset": preset,
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "best_score": float(best_sc) if best_sc is not None else None,
                        "searched": bool(res.get("searched", False)),
                        "verified": bool(res.get("verified", False)),
                        "cands": mapped_cands,
                        "cand_scores": mapped_scores,
                        "v_obs": vobs,
                        "belief_queried": bool(res.get("root_belief_queried", False)),
                        "belief_final_weighted_worlds": int(res.get("belief_final_weighted_worlds", 0)),
                        "belief_hand_weighted_worlds": int(res.get("belief_hand_weighted_worlds", 0)),
                        "stats": stats,
                    }
            elif op == "batch_eval_history":
                seed = int(req.get("seed") or 0)
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == 2:
                    seat_maps = (str(raw_sm[0]), str(raw_sm[1]))
                else:
                    mn = str(req.get("map_name") or "map0")
                    seat_maps = (mn, mn)
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                merge_effect_choices = bool(req.get("merge_effect_choices", False))
                promo_tuple = tuple(sorted(p.strip().lower() for p in promo_packs if p.strip()))
                items = req.get("items") or []
                results: list[dict[str, Any]] = [{"probs": [], "val": 0.0, "ok": False} for _ in items]
                parsed_items = [(idx, item, _parse_steps(item)) for idx, item in enumerate(items)]
                indexed_items = sorted(parsed_items, key=lambda triple: len(triple[2]))
                env = _new_parity_env(seed, seat_maps, promo_tuple, merge_effect_choices)
                synced: list[tuple[int | None, str]] = []
                encoded_queue: list[tuple[int, dict[str, Any], list[str], dict[str, int]]] = []
                for orig_idx, item, hsteps in indexed_items:
                    actor = int(item.get("actor", 0))
                    ckeys = [_norm_key(str(k)) for k in (item.get("caller_keys") or [])]
                    try:
                        if not (len(synced) <= len(hsteps) and hsteps[: len(synced)] == synced):
                            env = _new_parity_env(seed, seat_maps, promo_tuple, merge_effect_choices)
                            synced = []
                        for s_seat, k in hsteps[len(synced) :]:
                            _apply_step(env, s_seat, k)
                        synced = hsteps
                        if env.is_over():
                            continue
                        work_env = env
                        if int(work_env.to_move()) != actor:
                            if hasattr(work_env, "clone_env") and hasattr(work_env, "bring_simultaneous_to_top"):
                                work_env = work_env.clone_env()
                                work_env.bring_simultaneous_to_top(actor)
                        if work_env.is_over() or int(work_env.to_move()) != actor:
                            continue
                        rs_keys = [_norm_key(k) for k in work_env.legal_keys_json()]
                        c_map = {k: i for i, k in enumerate(ckeys)}
                        if len(rs_keys) != len(ckeys) or set(rs_keys) != set(ckeys):
                            continue
                        b = work_env.encode_v17(
                            privileged=False,
                            max_seats=2,
                            compact_option_cells=True,
                            omit_option_effects=True,
                            v18_housing=True,
                        )
                        encoded_queue.append((orig_idx, b, rs_keys, c_map))
                    except Exception:
                        continue

                chunk_size = 32 if is_cuda else 16
                for s_i in range(0, len(encoded_queue), chunk_size):
                    chunk = encoded_queue[s_i : s_i + chunk_size]
                    col, pk = _collate_unpacked([x[1] for x in chunk])
                    logits, vals, _rt, _rb, _pr = _forward_unpacked_policy_value(
                        model,
                        col,
                        pk,
                        device,
                        use_bf16=is_cuda,
                        obs_only=has_vobs,
                        leaf_mgn_w=0.0,
                        score_scale=20.0,
                        need_aux=False,
                    )
                    off = 0
                    for ci, (orig_idx, b, rs_keys, c_map) in enumerate(chunk):
                        n_opt = int(b["counts"][0])
                        seg = logits[off : off + n_opt]
                        off += n_opt
                        rs_probs = _softmax(seg)
                        caller_probs = [0.0] * len(c_map)
                        for r_i, rk in enumerate(rs_keys):
                            caller_probs[c_map[rk]] = rs_probs[r_i]
                        results[orig_idx] = {
                            "ok": True,
                            "probs": caller_probs,
                            "val": float(vals[ci]) if ci < vals.size else 0.0,
                        }
                resp = {
                    "ok": True,
                    "results": results,
                    "info": {"mode": "vobs_batch", "model": "arkos-2.0-4.5b-multihead"},
                }
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
