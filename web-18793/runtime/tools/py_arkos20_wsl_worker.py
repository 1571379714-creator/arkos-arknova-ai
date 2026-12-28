"""Persistent WSL2 ROCm HIP-Graph GPU / Pure-CPU MacroSearch v4.3 (`C*_Uniform`) worker
for Arkos 2.0 v4 (M5-v4-20M, 4.5B + CRN-RGSC, `ema_45b_multihead.pt`) and v20 checkpoints
(`enc_v20=True`, `use_v20_public_history=True`, e.g. `ema_250M.pt`).

Uses the repository's `arknova-rs/` workspace (`py_ext/arknova_rs.*`
+ `python/search/run_macro_v5.py` + `python/search/cuda_graph_policy.py`), serving 2-player Marine
Worlds Action Draft across ALL 25 maps (symmetric and asymmetric per-seat matchups, with or
without promo packs) with:
  - Calibrated zero-leak `V_obs` + `aux_inc_obs` (`<0.5ms`, `ECE=0.0143` when `model.use_obs_value=True`)
  - Empirically locked `C*_Uniform` search (`tam=0, soft=2, dsc=True`, BeliefFinal & BeliefHand OFF)
  - Automatic `enc_v20` (`v20_global` + `pub_history`) detection with strict input validation
  - ROCm HIP Graph acceleration (`allow_rocm=True, capture_value_graph=True`) when `device == "cuda"`
  - Strict zero-GPU pure-CPU mode when `device == "cpu"`

5-tier search ladder (aligned with HTTP `botBudget` enum `low | medium | high | max | ultra`):
  - low    (greedy / fast / none):      0-sim Arkos 2.0 policy + zero-leak V_obs
  - medium (light / macrofast):         V5 Light v4.3 (`C*_Uniform`)
  - high   (v43_fast / standard):       v4.3-Fast (`C*_Uniform`, 2500ms GPU / 6000ms CPU cap)
  - max    (v43_pro / studentt_v64):    v4.3-Pro (`C*_Uniform`, honest 2-ply)
  - ultra  (v43_titan / v43):           v4.3-Titan (`C*_Uniform`, flagship)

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
    "v43": "ultra",
}

# Empirically locked C*_Uniform baseline (400g Confirm-1 & Confirm-2 @ 20282000..2199):
# BeliefHand disabled (`off`, beta=0.0) & BeliefFinal disabled (`use_learned_belief=False`).
_BELIEF_FLAGS: dict[str, Any] = {
    "use_learned_belief": False,
    "belief_final_temp": 0.0,
    "belief_final_min_turn": 13,
    "belief_hand_mode": "off",
    "belief_hand_beta": 0.0,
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
    opt_state_keys = ("priv_sets", "priv_positions", "priv_scalars", "v20_global", "pub_history")
    opt_keys = ("option_words", "option_cards", "option_numbers", "option_cell_ids", "option_slots")
    out: dict[str, Any] = {}
    for k in state_keys:
        out[k] = np.ascontiguousarray(np.concatenate([b[k] for b in batches], axis=0))
    for k in opt_state_keys:
        if k in batches[0]:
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
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--enable-belief", action="store_true")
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
    if args.data_dir:
        os.environ["ARKNOVA_DATA_DIR"] = str(Path(args.data_dir).resolve())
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
    if not is_cuda:
        # Unlock multi-core CPU inference (previously trapped at 1 thread due to OMP_NUM_THREADS=1!)
        cpu_threads = max(1, min(6, os.cpu_count() or 6))
        torch.set_num_threads(cpu_threads)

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
        extract_aux_vectors,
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
    enc_v20 = bool(getattr(model, "enc_v20", False))
    use_v20_hist = bool(getattr(model, "use_v20_public_history", False))
    use_obs_hist = bool(getattr(model, "use_obs_history", False))
    collect_hist = bool(use_v20_hist or use_obs_hist)
    if (enc_v20 or use_v20_hist) and hasattr(model, "strict_v20_inputs"):
        model.strict_v20_inputs = True
    has_belief = (
        bool(getattr(model, "use_obs_belief", False))
        and (not args.disable_belief)
        and (bool(args.enable_belief) or bool(_BELIEF_FLAGS.get("use_learned_belief", False)))
    )
    belief_cfg = dict(_BELIEF_FLAGS) if has_belief else {
        "use_learned_belief": False,
        "belief_final_temp": 0.0,
        "belief_final_min_turn": 13,
        "belief_hand_mode": "off",
        "belief_hand_beta": 0.0,
        "s2_adaptive_worlds": False,
    }

    # Empirically validated C*_Uniform (wt-online@0e2f4c7):
    # Clean-E3: tam=0, soft=2 (+2.03 VP, p=0.0186); Clean-E4: fixed dsc=True (+1.91 VP, p=0.0552);
    # Confirm-1/2 (20282000..2199): C*_Uniform beats Legacy (+1.105 VP, close +7.09pp) & BeliefFinal.
    cstar_algo_flags: dict[str, Any] = {
        **V43_ALGO_FLAGS,
        "terminal_anchor_mode": 0,
        "soft_term_anchor_turns": 2,
        "dynamic_score_center": True,
        "legacy_nonterm_score_center_zero": False,
    }
    v20_spec_flags: dict[str, Any] = {
        "max_seats": 2,
        "v18_housing": True,
        "enc_v20": enc_v20,
        "collect_history": collect_hist,
    }

    presets: dict[str, dict[str, Any]] = {
        "medium": {
            **V5_LIGHT_BASE,
            **cstar_algo_flags,
            **belief_cfg,
            **v20_spec_flags,
            "time_budget_ms": 0,
        },
        "high": {
            **V43_E0_BASE,
            **cstar_algo_flags,
            **belief_cfg,
            **v20_spec_flags,
            # Interactive time budget cap on both GPU (2.5s) and CPU (6.0s) to prevent server stalls.
            "time_budget_ms": INTERACTIVE_TIME_BUDGET_MS if is_cuda else 6000,
        },
        "max": {
            **V43_E0_BASE,
            **cstar_algo_flags,
            **belief_cfg,
            **v20_spec_flags,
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
            "me_next_cands": 0,  # Honest 2-ply (removed dead `me_next_cands: 1`)
            "verify_extra_worlds": 24,
            "verify_stage3_worlds": 32,
            "time_budget_ms": 0,
        },
        "ultra": {
            **V43_E0_BASE,
            **TITAN_BUDGET,
            **cstar_algo_flags,
            **belief_cfg,
            **v20_spec_flags,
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
        enc_v20=enc_v20,
        collect_history=collect_hist,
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
    # synced_steps elements are `(seat_or_none, norm_key_json, frame_tag)`.
    env_cache: OrderedDict[
        str,
        tuple[tuple[int, tuple[str, str], tuple[str, ...], bool], list[tuple[int | None, str, str]], Any],
    ] = OrderedDict()
    cache_max = 16

    def _parse_steps(req_obj: dict[str, Any]) -> list[tuple[int | None, str, str]]:
        raw_steps = req_obj.get("history_steps")
        if isinstance(raw_steps, list):
            out: list[tuple[int | None, str, str]] = []
            for item in raw_steps:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    tag = str(item[2]) if len(item) >= 3 and item[2] is not None else ""
                    out.append((int(item[0]), _norm_key(str(item[1])), tag))
                elif isinstance(item, dict):
                    s = item.get("seat")
                    tag = str(item.get("tag") or "")
                    out.append((int(s) if s is not None else None, _norm_key(str(item.get("key") or "")), tag))
            return out
        return [(None, _norm_key(str(k)), "") for k in (req_obj.get("history_keys") or [])]

    def _apply_step(env_obj: Any, seat: int | None, key_json: str, tag: str = "") -> None:
        # RT-88 (EXTRA-8) defense-in-depth: skip source-tagged or Oracle-auto-resolved UI confirmation
        # steps before calling `step_by_key_json` (never via post-hoc try/except on `["done"]`!).
        if tag.startswith("skip:"):
            return
        cur_kind = (
            str(env_obj.top_frame_kind() or "")
            if (not env_obj.is_over() and hasattr(env_obj, "top_frame_kind"))
            else ""
        )
        base_tag = tag.split(":", 1)[0] if tag else ""
        if (
            base_tag in ("marine_reef_order", "marine_project_reward_order")
            and cur_kind != base_tag
            and not key_json.startswith('["use_track_tile"')
        ):
            return
        if base_tag == "act_association" and key_json == '["done"]' and cur_kind != "act_association":
            return
        if not base_tag and cur_kind not in ("marine_reef_order", "marine_project_reward_order"):
            if key_json in ('["cube"]', '["project",0]') or (
                key_json.startswith('["reef",') and key_json.endswith(",0]")
            ):
                return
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
        norm_steps: list[tuple[int | None, str, str]],
    ) -> Any:
        sm = (str(seat_maps[0]), str(seat_maps[1]))
        promo_tuple = tuple(sorted(str(p).strip().lower() for p in promo_packs if str(p).strip()))
        cfg_key = (int(seed), sm, promo_tuple, bool(merge_effect_choices))
        entry = env_cache.get(code)
        env = None
        synced: list[tuple[int | None, str, str]] = []
        if entry is not None:
            prev_cfg, prev_hist, prev_env = entry
            if prev_cfg == cfg_key and len(prev_hist) <= len(norm_steps) and norm_steps[: len(prev_hist)] == prev_hist:
                env = prev_env
                synced = prev_hist
                env_cache.move_to_end(code)
        if env is None:
            env = _new_parity_env(int(seed), sm, promo_tuple, bool(merge_effect_choices))
            synced = []
        for s_seat, k, tag in norm_steps[len(synced) :]:
            _apply_step(env, s_seat, k, tag)
        env_cache[code] = (cfg_key, norm_steps, env)
        env_cache.move_to_end(code)
        while len(env_cache) > cache_max:
            env_cache.popitem(last=False)
        return env

    def _encode_env(env_obj: Any, *, privileged: bool = False) -> dict[str, Any]:
        if enc_v20 or collect_hist:
            return env_obj.encode_v17(
                privileged=privileged,
                max_seats=2,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
                enc_v20=enc_v20,
                collect_history=collect_hist,
            )
        return env_obj.encode_v17(
            privileged=privileged,
            max_seats=2,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
        )

    def _vobs_summary(env: Any, pre_batch: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not has_vobs:
            return None
        target = pre_batch if pre_batch is not None else (_encode_env(env, privileged=False) if (enc_v20 or collect_hist) else env)
        vo = estimate_root_vobs_winrate(
            model,
            target,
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

    def _hip_graph_active() -> bool:
        if cg_runner is None:
            return False
        return not bool(getattr(cg_runner, "_policy_graph_disabled", False))

    def _eval_expected_vobs_after_opp(
        work_env: Any, seat: int, det_seed: int, k_worlds: int
    ) -> dict[str, Any]:
        """Same-head, zero-leak expected V_obs(seat) when to_move != seat:
        determinizes K PublicKnowledgeTracker-v2 worlds from `seat`'s perspective, advances
        opponent's pending action(s) via batched 0-sim policy until `to_move == seat` or `over`,
        and evaluates the EXACT SAME `V_obs(seat)` head (eliminating `-V_world(opp) - V_obs(you)`
        cross-head jumps and canceling common weak-pool optimism bias cleanly!)."""
        worlds: list[Any] = []
        use_det_v2 = hasattr(work_env, "determinize_v2")
        for wi in range(max(1, int(k_worlds))):
            w_seed = (int(det_seed) ^ ((wi + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            w_env = work_env.determinize_v2(seat, w_seed) if use_det_v2 else work_env.determinize(seat, w_seed)
            worlds.append(w_env)

        max_roll_steps = 28
        for _ in range(max_roll_steps):
            active_idx: list[int] = []
            batches: list[dict[str, Any]] = []
            stepped_any = False
            for wi, w in enumerate(worlds):
                if w.is_over():
                    continue
                if int(w.to_move()) == seat:
                    continue
                if hasattr(w, "bring_simultaneous_to_top") and w.bring_simultaneous_to_top(seat) and int(w.to_move()) == seat:
                    continue
                b = _encode_env(w, privileged=False)
                n_opt = int(b["counts"][0])
                if n_opt <= 1:
                    if n_opt == 1:
                        w.step(0)
                        stepped_any = True
                    continue
                active_idx.append(wi)
                batches.append(b)
            if not active_idx:
                if not stepped_any:
                    break
                continue
            col, pk = _collate_unpacked(batches)
            logits = _forward_unpacked_policy_only(model, col, pk, device, use_bf16=is_cuda)
            off = 0
            for wi, b in zip(active_idx, batches):
                n_opt = int(b["counts"][0])
                seg = logits[off : off + n_opt]
                off += n_opt
                best_a = int(np.argmax(seg)) if seg.size else 0
                worlds[wi].step(best_a)

        obs_keys = ["scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid"]
        if not has_vobs:
            obs_keys.extend(["priv_sets", "priv_positions", "priv_scalars"])
        if enc_v20:
            obs_keys.append("v20_global")
        if collect_hist:
            obs_keys.append("pub_history")
        vw_samples: list[float] = []
        vm_samples: list[float] = []
        rt_samples: list[float] = []
        rb_samples: list[float] = []
        eval_batches: list[dict[str, Any]] = []
        eval_signs: list[float] = []

        for w in worlds:
            if w.is_over():
                sc = list(w.scores()) if hasattr(w, "scores") else [0, 0]
                if sc[seat] > sc[1 - seat]:
                    vw_samples.append(1.0)
                elif sc[seat] < sc[1 - seat]:
                    vw_samples.append(-1.0)
                else:
                    vw_samples.append(0.0)
                vm_samples.append(float(sc[seat] - sc[1 - seat]))
                rt_samples.append(0.0)
                rb_samples.append(0.0)
            else:
                sgn = 1.0 if int(w.to_move()) == seat else -1.0
                eval_batches.append(_encode_env(w, privileged=(not has_vobs)))
                eval_signs.append(sgn)

        if eval_batches:
            pk_e = max(1, max(int(b.get("pack_len", 1)) for b in eval_batches))
            tb_e: dict[str, torch.Tensor] = {}
            for k_name in obs_keys:
                if k_name not in eval_batches[0]:
                    continue
                arr = np.ascontiguousarray(np.concatenate([b[k_name] for b in eval_batches], axis=0))
                t_k = torch.from_numpy(arr)
                if t_k.dtype in (torch.int8, torch.int16, torch.int32):
                    t_k = t_k.long()
                tb_e[k_name] = t_k.to(device, non_blocking=is_cuda)
            want_inc_aux = bool(getattr(model, "use_inc_aux", False))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                fv_out = model.forward_value(
                    tb_e, pack_len=pk_e, obs_only=has_vobs, return_aux=False, return_inc_aux=want_inc_aux
                )
            if want_inc_aux and len(fv_out) >= 3:
                vw_t, vm_t, inc_o = fv_out[0], fv_out[1], fv_out[2]
            else:
                vw_t, vm_t, inc_o = fv_out[0], fv_out[1], None
            vw_arr = vw_t.detach().float().clamp(-1.0, 1.0).reshape(-1).cpu().numpy()
            vm_arr = vm_t.detach().float().reshape(-1).cpu().numpy()
            rt_np, rb_np, _ = extract_aux_vectors(inc_o, None)
            for idx_e, sgn in enumerate(eval_signs):
                vw_samples.append(float(sgn * vw_arr[idx_e]))
                vm_samples.append(float(sgn * vm_arr[idx_e]))
                if rt_np is not None and idx_e < rt_np.size:
                    rt_samples.append(float(rt_np[idx_e]))
                if rb_np is not None and idx_e < rb_np.size:
                    rb_samples.append(float(rb_np[idx_e]))

        vw_me = float(np.mean(vw_samples)) if vw_samples else 0.0
        vm_me = float(np.mean(vm_samples)) if vm_samples else 0.0
        rt_hat = round(float(np.mean(rt_samples)), 2) if rt_samples else None
        rb_hat = round(float(np.mean(rb_samples)), 2) if rb_samples else None
        wp_me = max(0.0, min(1.0, 0.5 * (vw_me + 1.0)))
        return {
            "val": vw_me,
            "v_obs": {
                "winrate": round(wp_me, 5),
                "v_win_mean": round(vw_me, 5),
                "v_mgn_mean": round(vm_me, 3),
                "rem_turns_hat": rt_hat,
                "rem_breaks_hat": rb_hat,
                "source": "expected_vobs_zero_leak",
                "det_worlds": len(worlds),
                "publicInfoV2": bool(use_det_v2),
            },
        }

    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
                "model": "arkos-2.0-4.5b-multihead",
                "soPath": str(so_path),
                "hasVObs": has_vobs,
                "encV20": enc_v20,
                "useV20History": use_v20_hist,
                "collectHistory": collect_hist,
                "hasLearnedBelief": has_belief,
                "hipGraph": _hip_graph_active(),
                "searchVersion": "v4.3+DynamicSC+CleanUniform" if not has_belief else "v4.3+BeliefFinal",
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
                cg_stats = cg_runner.stats() if cg_runner is not None and hasattr(cg_runner, "stats") else None
                resp: dict[str, Any] = {
                    "ok": True,
                    "device": str(device),
                    "model": "arkos-2.0-4.5b-multihead",
                    "soPath": str(so_path),
                    "hasVObs": has_vobs,
                    "encV20": enc_v20,
                    "useV20History": use_v20_hist,
                    "collectHistory": collect_hist,
                    "hasLearnedBelief": has_belief,
                    "hipGraph": _hip_graph_active(),
                    "hipGraphStats": cg_stats,
                    "cpuThreads": int(torch.get_num_threads()) if not is_cuda else None,
                    "searchVersion": "v4.3+DynamicSC+CleanUniform" if not has_belief else "v4.3+BeliefFinal",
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
                raw_preset = str(req.get("preset") or "high").strip().lower()
                preset = _PRESET_ALIASES.get(raw_preset, "high")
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
                    pb = _encode_env(work_env, privileged=False)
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
                        "belief_applied": False,
                        "belief_final_weighted_worlds": 0,
                        "belief_hand_weighted_worlds": 0,
                        "hipGraph": False,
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
                        "belief_applied": bool(
                            int(res.get("belief_final_weighted_worlds", 0)) > 0
                            or int(res.get("belief_hand_weighted_worlds", 0)) > 0
                        ),
                        "belief_final_weighted_worlds": int(res.get("belief_final_weighted_worlds", 0)),
                        "belief_hand_weighted_worlds": int(res.get("belief_hand_weighted_worlds", 0)),
                        "hipGraph": _hip_graph_active() and bool(res.get("searched", False)),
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
                synced: list[tuple[int | None, str, str]] = []
                encoded_queue: list[tuple[int, dict[str, Any], list[str], dict[str, int]]] = []
                for orig_idx, item, hsteps in indexed_items:
                    actor = int(item.get("actor", 0))
                    ckeys = [_norm_key(str(k)) for k in (item.get("caller_keys") or [])]
                    try:
                        if not (len(synced) <= len(hsteps) and hsteps[: len(synced)] == synced):
                            env = _new_parity_env(seed, seat_maps, promo_tuple, merge_effect_choices)
                            synced = []
                        for s_seat, k, tag in hsteps[len(synced) :]:
                            _apply_step(env, s_seat, k, tag)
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
                        b = _encode_env(work_env, privileged=(not has_vobs))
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
            elif op == "eval_vobs_perspective":
                t_ev0 = time.perf_counter()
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
                seat = int(req.get("seat", 0))
                raw_det = req.get("det_seed")
                if raw_det is None:
                    det_seed = (20261400 ^ ((seed * 131 + len(norm_steps) * 17 + seat) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                else:
                    det_seed = int(raw_det) & 0xFFFFFFFFFFFFFFFF
                promo_tuple = tuple(sorted(str(p).strip().lower() for p in promo_packs if str(p).strip()))
                cfg_key = (int(seed), seat_maps, promo_tuple, bool(merge_effect_choices))

                # Reuse env_cache[code] if exact match (0ms), otherwise replay on an isolated env without clobbering cache!
                try:
                    entry = env_cache.get(code)
                    if entry is not None and entry[0] == cfg_key and entry[1] == norm_steps:
                        env = entry[2]
                    else:
                        env = _new_parity_env(int(seed), seat_maps, promo_tuple, bool(merge_effect_choices))
                        for s_seat, k, tag in norm_steps:
                            _apply_step(env, s_seat, k, tag)
                except Exception as sync_exc:
                    resp = {"ok": True, "fallback": True, "reason": f"ParityEnv eval sync failed: {sync_exc}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                if env.is_over():
                    sc = list(env.scores()) if hasattr(env, "scores") else [0, 0]
                    if sc[seat] > sc[1 - seat]:
                        vw_term = 1.0
                    elif sc[seat] < sc[1 - seat]:
                        vw_term = -1.0
                    else:
                        vw_term = 0.0
                    mgn_term = float(sc[seat] - sc[1 - seat])
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "val": vw_term,
                        "v_obs": {
                            "winrate": round(0.5 * (vw_term + 1.0), 5),
                            "v_win_mean": round(vw_term, 5),
                            "v_mgn_mean": round(mgn_term, 3),
                            "source": "terminal",
                        },
                        "wall_ms": round((time.perf_counter() - t_ev0) * 1000.0, 2),
                    }
                else:
                    work_env = env
                    if int(work_env.to_move()) != seat:
                        if hasattr(work_env, "clone_env") and hasattr(work_env, "bring_simultaneous_to_top"):
                            tmp_env = work_env.clone_env()
                            if tmp_env.bring_simultaneous_to_top(seat) and int(tmp_env.to_move()) == seat:
                                work_env = tmp_env

                    if int(work_env.to_move()) == seat:
                        vobs = _vobs_summary(work_env)
                        vw_val = float(vobs["v_win_mean"]) if vobs is not None else 0.0
                        resp = {
                            "ok": True,
                            "fallback": False,
                            "val": vw_val,
                            "v_obs": vobs,
                            "wall_ms": round((time.perf_counter() - t_ev0) * 1000.0, 2),
                        }
                    else:
                        # Non-acting seat (e.g., player just ended turn -> DecisionPlayer == opponent):
                        # Strictly zero-leak + SAME V_obs(seat) head via PublicKnowledgeTracker-v2 determinization
                        # + batched 0-sim opponent-turn advance -> V_obs(seat) (ZERO cross-head jump!).
                        default_k = 16 if is_cuda else 8
                        req_k = req.get("k_worlds")
                        k_worlds = max(1, min(32, int(req_k))) if req_k is not None else default_k
                        exp_res = _eval_expected_vobs_after_opp(work_env, seat, det_seed, k_worlds)
                        resp = {
                            "ok": True,
                            "fallback": False,
                            "val": float(exp_res["val"]),
                            "v_obs": exp_res["v_obs"],
                            "hipGraph": False,
                            "wall_ms": round((time.perf_counter() - t_ev0) * 1000.0, 2),
                        }
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
