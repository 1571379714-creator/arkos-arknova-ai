"""Persistent WSL2 ROCm GPU / Pure-CPU MacroSearch v4.3 inference worker for Arkos 1.8 (v18 M4/M3v3).

Supports 5-tier search presets for 2-player Marine Worlds Action Draft across all 10 tournament maps
(`0`, `A`, `1a`–`8a`, including asymmetric per-seat matchups) with dynamic checkpoint caching
(`Arkos 1.8 Map0 3B` / `Arkos 1.8 Map*-Pro 1B` specialists / `Arkos 1.8 Omni 3B`):
  - low:         Pure Arkos 1.8 policy + calibrated V_obs (no search)
  - medium:      MacroFast v4.3 (Public-Info v2 + Packed-Obs + v4.3 terminal/piKL)
  - high:        MacroPro v4.3
  - max:         StudentT_V64 v4.3
  - ultra:       Gen4_Titan v4.3

Synchronizes authoritative state + Public-Info v2 (`PublicKnowledgeTracker`) incrementally via
`arknova_rs.ParityEnv` + canonical action key history (`step_by_key_json`), falling back cleanly
if any key parity differs.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")


def _default_research_roots() -> tuple[Path, Path]:
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    env_oracle = os.environ.get("ARKNOVA_ORACLE_ROOT")
    if env_oracle:
        oracle = Path(env_oracle).expanduser().resolve()
    elif (repo_root / "oracle" / "python-marine-draft").is_dir():
        oracle = repo_root / "oracle" / "python-marine-draft"
    else:
        oracle = here.parents[4] / "research" / "python-marine-draft-20261114"
    env_rs = os.environ.get("ARKNOVA_RS_U19_V43_ROOT") or os.environ.get("ARKNOVA_RS_ROOT")
    if env_rs:
        rs_repo = Path(env_rs).expanduser().resolve()
    elif (repo_root / "macro-search" / "v43-mp").is_dir():
        rs_repo = repo_root / "macro-search" / "v43-mp"
    else:
        rs_repo = here.parents[4] / "research" / "arknova-rs"
    return oracle, rs_repo


_COMMON_BASE: dict[str, Any] = {
    "kind": "macro",
    "max_seats": 2,
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "privileged": True,
    "v18_housing": True,
    # MacroSearch v4.3 locked production upgrades (Dev 20261300 + Holdout 20261209 verified):
    "terminal_anchor_mode": 1,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "opp_pikl_eta": 6.0,
    # Explicitly keep eliminated / diagnostic options OFF:
    "top_two_racing": False,
    "force_expand_all_upgrades": False,
}

GEN4_PRESETS: dict[str, dict[str, Any]] = {
    "medium": {
        **_COMMON_BASE,
        "num_worlds": 6,
        "horizon_turns": 4,
        "max_rollout_steps": 120,
        "max_cands": 4,
        "opening_worlds": 12,
        "opening_horizon_turns": 6,
        "opening_max_cands": 8,
        "endgame_vp_thresh": -18,
        "endgame_worlds": 12,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.85,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.96,
        "min_cand_prob": 0.03,
        "frame_scope": 1,
        "prior_weight": 0.005,
        "expand_turn_macros": 2,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.8,
        "opp_minimax_w": 0.7,
        "traj_val_turn": 0,
        "traj_val_weight": 0.0,
        "me_next_cands": 0,
        "me_next_p_thresh": 0.8,
        "me_max_w": 0.75,
        "verify_extra_worlds": 0,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 0.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "high": {
        **_COMMON_BASE,
        "num_worlds": 16,
        "horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_worlds": 24,
        "opening_horizon_turns": 14,
        "opening_max_cands": 12,
        "endgame_vp_thresh": -18,
        "endgame_worlds": 24,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.97,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.99,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "expand_turn_macros": 3,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.7,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "me_next_cands": 2,
        "me_next_p_thresh": 0.8,
        "me_max_w": 0.75,
        "verify_extra_worlds": 0,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 0.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "max": {
        **_COMMON_BASE,
        "num_worlds": 24,
        "horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_worlds": 48,
        "opening_horizon_turns": 14,
        "opening_max_cands": 14,
        "endgame_vp_thresh": -22,
        "endgame_worlds": 48,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.975,
        "turn_skip_p1_thresh": 0.0,
        "endgame_skip_p1_thresh": 0.99,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "expand_turn_macros": 3,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.7,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "me_next_cands": 2,
        "me_next_p_thresh": 0.8,
        "me_max_w": 0.75,
        "verify_extra_worlds": 40,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 2.0,
        "verify_stage3_worlds": 0,
        "verify_stage3_t_thresh": 0.0,
    },
    "ultra": {
        **_COMMON_BASE,
        "num_worlds": 24,
        "horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_worlds": 48,
        "opening_horizon_turns": 14,
        "opening_max_cands": 14,
        "endgame_vp_thresh": -22,
        "endgame_worlds": 48,
        "endgame_horizon_turns": 99,
        "skip_p1_thresh": 0.975,
        "turn_skip_p1_thresh": 0.988,
        "endgame_skip_p1_thresh": 0.992,
        "min_cand_prob": 0.008,
        "frame_scope": 2,
        "prior_weight": 0.003,
        "expand_turn_macros": 3,
        "opp_reply_cands": 2,
        "opp_reply_p_thresh": 0.85,
        "opp_minimax_w": 0.7,
        "traj_val_turn": 8,
        "traj_val_weight": 0.45,
        "me_next_cands": 2,
        "me_next_p_thresh": 0.8,
        "me_max_w": 0.75,
        "verify_extra_worlds": 40,
        "verify_margin": 0.07,
        "verify_top_k": 3,
        "opp_sub_fork": False,
        "me_sub_fork": False,
        "traj_val_turn2": 0,
        "traj_val_weight2": 0.0,
        "verify_t_thresh": 2.2,
        "verify_stage3_worlds": 64,
        "verify_stage3_t_thresh": 1.9,
    },
}

_PRESET_ALIASES = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "medium": "medium",
    "macrofast": "medium",
    "high": "high",
    "macropro": "high",
    "standard": "high",
    "max": "max",
    "studentt_v64": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
}


def _norm_key(k_json: str) -> str:
    return json.dumps(json.loads(k_json), separators=(",", ":"), ensure_ascii=False)


def _softmax(logits: np.ndarray) -> list[float]:
    if logits.size == 0:
        return []
    m = float(np.max(logits))
    exps = np.exp(logits.astype(np.float64) - m)
    z = float(np.sum(exps)) or 1.0
    return [float(x / z) for x in exps]


def main() -> None:
    def_oracle, def_rs = _default_research_roots()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--oracle-repo", default=str(def_oracle))
    parser.add_argument("--rs-repo", default=str(def_rs))
    def_pkg = (
        os.environ.get("ARKNOVA_RS_U19_V43_PKG")
        or os.environ.get("ARKNOVA_RS_V43_PKG")
        or os.environ.get("ARKNOVA_RS_V41_PKG")
        or os.environ.get("ARKOS_RS_PKG")
        or str(def_rs / "pylibs")
    )
    parser.add_argument("--arknova-rs-pkg", default=def_pkg)
    args = parser.parse_args()

    oracle_repo = Path(args.oracle_repo).resolve()
    rs_repo = Path(args.rs_repo).resolve()
    os.environ["ARKNOVA_ORACLE_ROOT"] = str(oracle_repo)
    os.environ["ARKNOVA_RS_ROOT"] = str(rs_repo)
    for p in (str(oracle_repo), str(rs_repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    rs_pkg = Path(args.arknova_rs_pkg)
    if not rs_pkg.is_dir():
        for cand in (rs_repo / "pylibs", rs_repo / "py_pkg", Path("/root/arknova-rs-v43/py_pkg"), Path("/root/arknova-rs-v41/py_pkg")):
            if cand.is_dir():
                rs_pkg = cand
                break
    if rs_pkg.is_dir():
        rs_pkg_str = str(rs_pkg.resolve())
        if rs_pkg_str in sys.path:
            sys.path.remove(rs_pkg_str)
        sys.path.insert(0, rs_pkg_str)

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    eff_dev = str(args.device).lower()
    if eff_dev == "auto" or (eff_dev == "cuda" and not torch.cuda.is_available()):
        eff_dev = "cuda" if torch.cuda.is_available() else "cpu"
    if eff_dev == "cpu" and torch.get_num_threads() > 8:
        torch.set_num_threads(8)

    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import (
        UNPACKED_POL_KEYS,
        _UNPACKED_VAL_KEYS,
        _forward_policy_only,
        _to_tensors_pol,
        load_any_model,
    )

    if not hasattr(arknova_rs, "MacroSearcher"):
        raise RuntimeError("arknova_rs 缺少 MacroSearcher，请先在隔离目录编译安装 v4.3 扩展")

    device = torch.device(eff_dev)
    is_cuda = device.type == "cuda"
    max_bs = 2048 if is_cuda else 512
    use_packed = hasattr(arknova_rs.MacroSearcher, "next_batch_into")
    staging_buf: PinnedStagingBuffer | None = (
        PinnedStagingBuffer(
            max_bs,
            encoder_version=18,
            max_seats=2,
            privileged=True,
            option_cap=max(65536, max_bs * 64),
            pin_memory=is_cuda,
        )
        if use_packed
        else None
    )
    model_cache: OrderedDict[str, tuple[Any, str]] = OrderedDict()
    model_cache_max = 2

    def _get_model(ckpt_path: str) -> tuple[Any, str]:
        key = str(Path(ckpt_path).resolve())
        hit = model_cache.get(key)
        if hit is not None:
            model_cache.move_to_end(key)
            return hit
        m, mk, _ = load_any_model(key, device, use_ema=True)
        model_cache[key] = (m, mk)
        model_cache.move_to_end(key)
        while len(model_cache) > model_cache_max:
            model_cache.popitem(last=False)
            if is_cuda:
                torch.cuda.empty_cache()
        return m, mk

    default_model, default_model_kind = _get_model(args.checkpoint)
    empty_f32 = np.zeros(0, dtype=np.float32)

    def _forward_value_only(model: Any, batch: dict[str, Any], pk: int, *, obs_only: bool = False) -> np.ndarray:
        val_keys = tuple(
            k for k in (_UNPACKED_VAL_KEYS if not obs_only else UNPACKED_POL_KEYS)
            if not k.startswith("option_") and k not in ("counts", "owner")
        )
        tbatch = _to_tensors_pol(batch, device, keys=val_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            vw, vm = model.forward_value(tbatch, pack_len=pk, obs_only=obs_only)
            v_leaf = 0.85 * vw.float().clamp(-1.0, 1.0) + 0.15 * torch.tanh(vm.float() / 20.0)
        return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_packed_policy_only(
        model: Any, buf: PinnedStagingBuffer, n: int, m: int, pk: int
    ) -> np.ndarray:
        tbatch = buf.to_gpu(
            device,
            n=n,
            m=m,
            pack_len=pk,
            include_priv=False,
            include_options=True,
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            logp, _, _ = model.forward_act(tbatch, pack_len=pk, need_value=False)
        return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)

    def _forward_packed_value_only(
        model: Any, buf: PinnedStagingBuffer, n: int, pk: int, *, obs_only: bool = False
    ) -> np.ndarray:
        tbatch = buf.to_gpu(
            device,
            n=n,
            m=0,
            pack_len=pk,
            include_priv=(not obs_only),
            include_options=False,
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            vw, vm = model.forward_value(tbatch, pack_len=pk, obs_only=obs_only)
            v_leaf = 0.85 * vw.float().clamp(-1.0, 1.0) + 0.15 * torch.tanh(vm.float() / 20.0)
        return np.ascontiguousarray(v_leaf.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _root_value_det(model: Any, env: Any, det_seed: int) -> float:
        if getattr(model, "use_obs_value", False) and getattr(model, "obs_value_trunk", None) is not None:
            vb = env.encode_v17(
                privileged=False,
                max_seats=2,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            vpk = int(vb.pop("pack_len"))
            return float(_forward_value_only(model, vb, vpk, obs_only=True)[0])
        det_env = env.determinize(env.to_move(), det_seed)
        vb = det_env.encode_v17(
            privileged=True,
            max_seats=2,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
        )
        vpk = int(vb.pop("pack_len"))
        return float(_forward_value_only(model, vb, vpk, obs_only=False)[0])

    # room_code -> ((seed, seat_maps_tuple, promo_tuple), synced_norm_keys, ParityEnv)
    env_cache: OrderedDict[str, tuple[tuple[int, tuple[str, str], tuple[str, ...]], list[str], Any]] = OrderedDict()
    cache_max = 16

    def _sync_env(
        code: str,
        seed: int,
        seat_maps: tuple[str, str],
        promo_packs: list[str],
        history_keys: list[str],
    ) -> Any:
        sm = (str(seat_maps[0]), str(seat_maps[1]))
        cfg_key = (int(seed), sm, tuple(sorted(str(p) for p in promo_packs)))
        norm_hist = [_norm_key(k) for k in history_keys]
        entry = env_cache.get(code)
        env = None
        synced: list[str] = []
        if entry is not None:
            prev_cfg, prev_hist, prev_env = entry
            if prev_cfg == cfg_key and len(prev_hist) <= len(norm_hist) and norm_hist[: len(prev_hist)] == prev_hist:
                env = prev_env
                synced = prev_hist
                env_cache.move_to_end(code)
        if env is None:
            env = arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=sm[0],
                seat_maps=sm,
                promo_packs=list(cfg_key[2]),
            )
            synced = []
        for k in norm_hist[len(synced) :]:
            env.step_by_key_json(k)
        env_cache[code] = (cfg_key, norm_hist, env)
        env_cache.move_to_end(code)
        while len(env_cache) > cache_max:
            env_cache.popitem(last=False)
        return env

    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
                "modelKind": default_model_kind,
                "packed": use_packed,
                "searchVersion": "v4.3",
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
                    "packed": use_packed,
                    "searchVersion": "v4.3",
                }
            elif op == "choose":
                code = str(req.get("code") or "")
                seed = int(req.get("seed") or 0)
                map_name = str(req.get("map_name") or "map0")
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == 2:
                    seat_maps = (str(raw_sm[0]), str(raw_sm[1]))
                else:
                    seat_maps = (map_name, map_name)
                req_ckpt = str(req.get("checkpoint") or args.checkpoint)
                model, model_kind = _get_model(req_ckpt)
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                history_keys = [str(k) for k in (req.get("history_keys") or [])]
                caller_keys = [str(k) for k in (req.get("caller_keys") or [])]
                actor = int(req.get("actor", 0))
                raw_preset = str(req.get("preset") or "ultra").strip().lower()
                preset = _PRESET_ALIASES.get(raw_preset, "ultra")
                raw_det = req.get("det_seed")
                if raw_det is None:
                    det_seed = (20261209 ^ ((seed * 131 + len(history_keys)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                else:
                    det_seed = int(raw_det) & 0xFFFFFFFFFFFFFFFF

                try:
                    env = _sync_env(code, seed, seat_maps, promo_packs, history_keys)
                except Exception as sync_exc:
                    resp = {"ok": True, "fallback": True, "reason": f"ParityEnv sync failed: {sync_exc}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if env.is_over() or env.to_move() != actor:
                    resp = {
                        "ok": True,
                        "fallback": True,
                        "reason": f"actor/over mismatch (over={env.is_over()} actor={actor})",
                    }
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                rs_keys = [_norm_key(k) for k in env.legal_keys_json()]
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
                    pb = env.encode_v17(
                        privileged=False,
                        max_seats=2,
                        compact_option_cells=True,
                        omit_option_effects=True,
                        v18_housing=True,
                    )
                    ppk = int(pb.pop("pack_len"))
                    logits = _forward_policy_only(model, model_kind, pb, ppk, device, use_bf16=is_cuda)
                    rs_probs = _softmax(logits)
                    val = _root_value_det(model, env, det_seed)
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
                    }
                else:
                    spec = GEN4_PRESETS[preset]
                    searcher = arknova_rs.MacroSearcher(
                        env,
                        spec,
                        det_seed=det_seed,
                        num_threads=int(args.threads),
                        max_batch_size=max_bs,
                    )
                    if use_packed and staging_buf is not None and model_kind == "ppo":
                        while not searcher.is_done():
                            while True:
                                try:
                                    nxt_p = searcher.next_batch_into(staging_buf.rust_dict)
                                    break
                                except BufferError as exc:
                                    msg = str(exc)
                                    if "option buffer overflow" not in msg:
                                        raise
                                    m_match = _OPT_OVERFLOW_RE.search(msg)
                                    needed = int(m_match.group(1)) if m_match else (staging_buf.option_cap * 2)
                                    staging_buf.ensure_option_cap(needed)
                            if nxt_p is None:
                                break
                            bkind, bs, tot_opts, pk, _priv_flag = nxt_p
                            if bkind == "policy":
                                l_np = _forward_packed_policy_only(model, staging_buf, bs, tot_opts, pk)
                                v_np = empty_f32
                            else:
                                l_np = empty_f32
                                v_np = _forward_packed_value_only(model, staging_buf, bs, pk, obs_only=False)
                            searcher.submit_evals(l_np, v_np)
                    else:
                        while not searcher.is_done():
                            nxt = searcher.next_batch()
                            if nxt is None:
                                break
                            bkind, batch = nxt
                            pk = int(batch.pop("pack_len"))
                            if bkind == "policy":
                                l_np = _forward_policy_only(model, model_kind, batch, pk, device, use_bf16=is_cuda)
                                v_np = empty_f32
                            else:
                                l_np = empty_f32
                                v_np = _forward_value_only(model, batch, pk, obs_only=False)
                            searcher.submit_evals(l_np, v_np)
                    res = searcher.result()
                    rs_probs = [float(x) for x in res["root_probs"]]
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_rs_key = _norm_key(str(res["chosen_key_json"]))
                    chosen_caller_idx = caller_idx_by_key[chosen_rs_key]
                    best_sc = res.get("best_score")
                    val = float(best_sc) if best_sc is not None else _root_value_det(model, env, det_seed)
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "preset": preset,
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "searched": bool(res["searched"]),
                        "verified": bool(res["verified"]),
                    }
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
