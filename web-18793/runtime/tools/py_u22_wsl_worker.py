"""Persistent WSL2 ROCm HIP-Graph GPU / Pure-CPU MacroSearch v10 / v10-MP worker
for Arkos 2.2 Universal 600M (`FastArkNovaV21UFPNet`, `enc_v21u`, `max_seats=4`,
`ema_600M_vobs_v2_clean.pt`).

Uses the repository's `arknova-rs-u22/` workspace (`py_ext/arknova_rs.*` +
`python/search/run_macro_u22.py` + `python/search/cuda_graph_arkos22.py`), serving
all non-2P-Marine-Draft rooms across 2P / 3P / 4P x Base / Marine Worlds x
Draft / NoDraft x Standard / Peaceful x Promo Packs x all 25 maps with:
  - Calibrated zero-leak `V_obs v2` (`RT-62` Pure-MC, `ALL ECE=0.0112`, `4P ECE=0.0067`, `priv_leak=0.0`)
  - Certified MacroSearch `v10` (2P: 2/3-ply `C*_Uniform` + `SemanticSubStrat`) and
    honest 1-ply multi-world `v10-MP` (3P/4P: `privileged=False`, zero-leak `V_obs` leaves,
    round-normalized horizons, `opp_reply_cands=0`, `me_next_cands=0`)
  - Zero-copy `V21UPinnedIntoBuffer` + ROCm HIP Graph (`Arkos22GraphRunner`, `allow_rocm=True`) on GPU
  - Strict `@torch.inference_mode(False)` + `@torch.no_grad()` on every forward call
  - Strict zero-GPU pure-CPU mode when `device == "cpu"`

5-tier search ladder (aligned with HTTP `botBudget` enum `low | medium | high | max | ultra`):
  - low    (greedy / fast / none):                   0-sim Arkos 2.2 Universal 600M policy + zero-leak V_obs v2
  - medium (v10_light[_mp] / light / macrofast):     v10-Light (2P) / v10-Light-MP (3P/4P 1-ply)
  - high   (v10_fast[_mp] / v43_fast / standard):    v10-Fast (2P) / v10-Fast-MP (3P/4P 1-ply), 2.5s GPU / 6s CPU cap
  - max    (v10_pro[_mp] / v43_pro / studentt_v64):  v10-Pro (2P 3-ply) / v10-Pro-MP (3P/4P 1-ply)
  - ultra  (v10_apex[_mp] / v10 / v43_titan / deep): v10-Apex (2P) / v10-Apex-MP (3P/4P 1-ply)

Ops:
  - `ping`: health & capability metadata
  - `macro_choose`: incremental `ParityEnv` sync -> `low` or `run_single_macro_search` + zero-leak `V_obs`
  - `batch_eval_history`: single-pass Rust `ParityEnv` replay + batched 0-sim Policy + `V_obs` for `/analysis`
  - `eval_vobs_perspective`: zero-leak same-head `V_obs(seat)` (direct or K-world expected after opponent turns)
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
_U22_REPO = Path(
    os.environ.get("ARKNOVA_RS_U22_ROOT")
    or os.environ.get("ARKOS_RS_U22_REPO")
    or str(_REPO_ROOT / "arknova-rs-u22")
)
_U22_PY_EXT = Path(
    os.environ.get("ARKNOVA_RS_U22_PKG")
    or os.environ.get("ARKOS_RS_U22_PKG")
    or str(_U22_REPO / "py_ext")
)
_DEFAULT_CKPT = os.environ.get(
    "ARKNOVA_U22_CKPT",
    str(_REPO_ROOT / "models" / "arkos-2.2" / "arkos_2.2_universal_600m_vobs_v2.pt"),
)

_PRESET_ALIASES: dict[str, str] = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "greedy": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "v10_light": "medium",
    "v10_light_mp": "medium",
    "v43_light": "medium",
    "v43_light_mp": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "v43_fast": "high",
    "v43_fast_mp": "high",
    "v10_fast": "high",
    "v10_fast_mp": "high",
    "max": "max",
    "studentt_v64": "max",
    "v43_pro": "max",
    "v43_pro_mp": "max",
    "v10_pro": "max",
    "v10_pro_mp": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43_titan": "ultra",
    "titan": "ultra",
    "v43": "ultra",
    "v43_mp": "ultra",
    "v10_apex": "ultra",
    "v10_apex_mp": "ultra",
    "v10": "ultra",
}

_TIER_TO_U22_PRESET: dict[str, str] = {
    "medium": "v10_light",
    "high": "v10_fast",
    "max": "v10_pro",
    "ultra": "v10_apex",
}

_EQUIV_MERGE_FRAMES = frozenset({"marine_reef_order", "marine_project_reward_order", "token"})
_EQUIV_MERGE_PREFIXES = ('["reef",', '["project"', '["cube"', '["token",')


def _norm_key(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return raw.strip()


def _softmax(logits: np.ndarray) -> list[float]:
    if logits.size == 0:
        return []
    m = float(np.max(logits))
    ex = np.exp(logits.astype(np.float64) - m)
    s = float(np.sum(ex))
    if not math.isfinite(s) or s <= 0.0:
        return [1.0 / logits.size] * int(logits.size)
    return [float(x / s) for x in ex]


def _extract_inc_aux_vectors(
    aux_inc: torch.Tensor | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if aux_inc is None:
        return None, None
    inc_np = aux_inc.detach().float().cpu().numpy()
    if inc_np.ndim == 2 and inc_np.shape[1] >= 6:
        rem_turns = np.ascontiguousarray(np.clip(inc_np[:, 5] * 40.0, 0.0, 60.0), dtype=np.float32)
        rem_breaks = np.ascontiguousarray(np.clip(inc_np[:, 4] * 4.0, 0.0, 6.0), dtype=np.float32)
        return rem_turns, rem_breaks
    return None, None


def _u22_rank_summary(val: float, n_players: int) -> tuple[float, float, float]:
    """Exact k-way elimination piecewise-linear anchor mapping Zero-Sum Hybrid Rank -> (p1, exp_rank, slot_min)."""
    n = max(2, int(n_players))
    if n == 2:
        v = max(-1.0, min(1.0, float(val)))
        p1 = 0.5 * (v + 1.0)
        return (p1, 2.0 - p1, -1.0)
    if n == 3:
        s_min = -0.7
        v = max(s_min, min(1.0, float(val)))
        p1 = (v + 0.7) / 2.1 if v <= 0.35 else (v + 0.3) / 1.3
        if v <= 0.0:
            er = 2.0 - (v / 0.7)
        elif v <= 0.35:
            er = 2.0 - 0.5 * (v / 0.35)
        else:
            er = 1.5 - 0.5 * ((v - 0.35) / 0.65)
        return (max(0.0, min(1.0, p1)), max(1.0, min(3.0, er)), s_min)
    s_min = -0.6
    v = max(s_min, min(1.0, float(val)))
    t2 = 7.0 / 15.0
    if v <= 0.2:
        p1 = (v + 0.6) / 2.4
    elif v <= t2:
        p1 = (1.0 / 3.0) + (v - 0.2) * (5.0 / 8.0)
    else:
        p1 = (v + 1.0 / 15.0) / (16.0 / 15.0)
    if v <= 0.0:
        er = 2.5 - 1.5 * (v / 0.6)
    elif v <= 0.2:
        er = 2.5 - 0.5 * (v / 0.2)
    elif v <= t2:
        er = 2.0 - 0.5 * ((v - 0.2) / (t2 - 0.2))
    else:
        er = 1.5 - 0.5 * ((v - t2) / (1.0 - t2))
    return (max(0.0, min(1.0, p1)), max(1.0, min(4.0, er)), s_min)


def _env_is_end_triggered(env_obj: Any) -> bool:
    if hasattr(env_obj, "is_end_triggered"):
        try:
            return bool(env_obj.is_end_triggered())
        except Exception:
            pass
    try:
        sd = json.loads(env_obj.snapshot_json())
        return sd.get("end_by") is not None
    except Exception:
        return False


def _env_terminal_outcomes(env_obj: Any, seat: int, hybrid_fn: Any) -> tuple[float, float, float, float]:
    """Return `(hybrid_outcome, margin_vs_best, winrate, exp_rank)` for a finished `ParityEnv`."""
    n_p = int(env_obj.n_players()) if hasattr(env_obj, "n_players") else 2
    scores_raw = env_obj.scores() if hasattr(env_obj, "scores") else None
    scores = [int(x) for x in scores_raw] if scores_raw is not None else [0] * n_p
    tiebreaks: list[int] | None = None
    if len(set(scores)) < len(scores):
        try:
            sd = json.loads(env_obj.snapshot_json())
            pls = sd.get("players") or []
            if len(pls) == n_p:
                tiebreaks = [int(pl.get("projects_supported", 0)) for pl in pls]
        except Exception:
            tiebreaks = None
    outcomes, margins, ranks = hybrid_fn(scores, tiebreaks)
    tb = tiebreaks if tiebreaks is not None else [0] * n_p
    keys = [(scores[i], tb[i]) for i in range(n_p)]
    my_k = keys[seat]
    better = sum(1 for k in keys if k > my_k)
    tied = sum(1 for k in keys if k == my_k)
    wr = (1.0 / float(max(1, tied))) if better == 0 else 0.0
    return float(outcomes[seat]), float(margins[seat]), float(wr), float(ranks[seat])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=_DEFAULT_CKPT)
    ap.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--u22-repo", default=str(_U22_REPO))
    ap.add_argument("--arknova-rs-pkg", default="")
    ap.add_argument("--data-dir", default="")
    args = ap.parse_args()

    u22_repo = Path(args.u22_repo).resolve()
    u22_ext = Path(args.arknova_rs_pkg).resolve() if args.arknova_rs_pkg else (u22_repo / "py_ext").resolve()
    os.environ["ARKNOVA_RS_ROOT"] = str(u22_repo)
    os.environ["ARKNOVA_RS_U22_PKG"] = str(u22_ext)
    if args.data_dir:
        os.environ["ARKNOVA_DATA_DIR"] = str(Path(args.data_dir).resolve())
    for p in (str(u22_repo), str(u22_ext)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    if not is_cuda:
        cpu_threads = max(1, min(int(args.threads) if int(args.threads) > 0 else 6, os.cpu_count() or 6))
        torch.set_num_threads(cpu_threads)

    import arknova_rs
    from python.ppo.model_ppo import configure_rocm_sdpa
    from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
    from python.search.run_macro_u22 import (
        V21UPinnedIntoBuffer,
        _forward_v21_policy_only,
        _v21_to_device,
        assert_isolated_arknova_rs,
        blend_leaf_value,
        build_u22_macro_spec,
        hybrid_rank_outcomes_and_margins_py,
        is_v21u_model,
        load_u22_checkpoint,
        run_single_macro_search,
    )

    so_path = assert_isolated_arknova_rs()
    if is_cuda:
        try:
            configure_rocm_sdpa()
        except Exception:
            pass

    model, _meta = load_u22_checkpoint(str(args.checkpoint), device, use_ema=True)
    model.eval()
    if hasattr(model, "fixed_board_id") and getattr(model, "fixed_board_id") is not None:
        model.fixed_board_id = None
    if not is_v21u_model(model):
        raise RuntimeError(f"Expected FastArkNovaV21UFPNet checkpoint, got {type(model).__name__}")
    if hasattr(model, "strict_v21_inputs"):
        model.strict_v21_inputs = True
    if hasattr(model, "enable_fast_inference"):
        try:
            model.enable_fast_inference(use_bf16=is_cuda)
        except Exception:
            pass

    enc_ver = int(getattr(model, "encoder_version", 21))
    max_seats = int(getattr(model, "max_seats", 4))
    has_vobs = bool(
        getattr(model, "use_obs_value", False)
        and getattr(model, "obs_value_trunk", None) is not None
        and getattr(model, "obs_val_head", None) is not None
        and getattr(model, "obs_mgn_head", None) is not None
    )
    if max_seats < 4 or not has_vobs:
        raise RuntimeError(
            f"Arkos 2.2 Universal 校验失败: enc_ver={enc_ver}, max_seats={max_seats}, has_vobs={has_vobs}"
        )

    model_id = "arkos-2.2-universal-600m"
    search_version = "v10/v10-MP+SemanticSubStrat+DynamicSC"
    max_bs = 2048 if is_cuda else 512

    staging_buf = V21UPinnedIntoBuffer(
        max_bs,
        privileged=True,
        option_cap=max(65536, max_bs * 64),
        pin_memory=is_cuda,
    )
    cg_runner: Arkos22GraphRunner | None = None
    if is_cuda:
        try:
            cg_runner = Arkos22GraphRunner(
                model,
                use_bf16=True,
                allow_rocm=True,
                capture_value_graph=True,
            )
        except Exception:
            cg_runner = None

    def _hip_graph_active() -> bool:
        if cg_runner is None:
            return False
        return not bool(getattr(cg_runner, "_pol_graph_disabled", False))

    # room_code -> (cfg_key, synced_steps, ParityEnv)
    env_cache: OrderedDict[str, tuple[tuple[Any, ...], list[tuple[int | None, str, str]], Any]] = OrderedDict()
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

    def _new_u22_env(
        seed: int,
        n_players: int,
        ruleset: str,
        marine_draft: bool,
        peaceful: bool,
        seat_maps: tuple[str, ...],
        promo_spec: str,
        merge_effect_choices: bool,
    ) -> Any:
        try:
            return arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=seat_maps[0],
                seat_maps=list(seat_maps),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                promo_packs=promo_spec,
                merge_effect_choices=bool(merge_effect_choices),
            )
        except TypeError:
            return arknova_rs.ParityEnv(
                seed=int(seed),
                use_py_rng=True,
                map_name=seat_maps[0],
                seat_maps=list(seat_maps),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                promo_packs=promo_spec,
            )

    def _apply_step(
        env_obj: Any,
        seat: int | None,
        key_json: str,
        tag: str = "",
        *,
        merge_effect_choices: bool = False,
    ) -> None:
        # RT-88 defense-in-depth: skip source-tagged or Oracle-auto-resolved UI confirmation steps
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
        try:
            env_obj.step_by_key_json(key_json)
        except ValueError as step_exc:
            msg = str(step_exc)
            if key_json == '["cube"]' and "illegal option JSON" in msg:
                return
            if key_json == '["done"]' and merge_effect_choices and "illegal option JSON" in msg:
                cur_kind2 = str(env_obj.top_frame_kind() or "")
                if cur_kind2 in _EQUIV_MERGE_FRAMES and not env_obj.is_over():
                    orig_actor = int(env_obj.to_move())
                    expanded = False
                    for _ in range(16):
                        if (
                            env_obj.is_over()
                            or str(env_obj.top_frame_kind() or "") != cur_kind2
                            or int(env_obj.to_move()) != orig_actor
                        ):
                            break
                        lkeys = [_norm_key(lk) for lk in (env_obj.legal_keys_json() or [])]
                        if not lkeys or not all(lk.startswith(_EQUIV_MERGE_PREFIXES) for lk in lkeys):
                            raise ValueError(f"Non-equivalent option inside merged {cur_kind2}: {lkeys[:3]}")
                        env_obj.step_by_key_json(lkeys[0])
                        expanded = True
                    if expanded and (env_obj.is_over() or str(env_obj.top_frame_kind() or "") != cur_kind2):
                        return
            raise

    def _sync_env(
        code: str,
        seed: int,
        n_players: int,
        ruleset: str,
        marine_draft: bool,
        peaceful: bool,
        seat_maps: tuple[str, ...],
        promo_packs: list[str],
        norm_steps: list[tuple[int | None, str, str]],
        merge_effect_choices: bool = False,
    ) -> Any:
        promo_spec = ",".join(sorted({str(p).strip().lower() for p in promo_packs if str(p).strip()})) or "none"
        cfg_key = (
            int(seed),
            int(n_players),
            str(ruleset),
            bool(marine_draft),
            bool(peaceful),
            tuple(str(m) for m in seat_maps),
            promo_spec,
            bool(merge_effect_choices),
        )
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
            env = _new_u22_env(
                seed=int(seed),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                seat_maps=seat_maps,
                promo_spec=promo_spec,
                merge_effect_choices=bool(merge_effect_choices),
            )
            synced = []
        for s_seat, k, tag in norm_steps[len(synced) :]:
            _apply_step(env, s_seat, k, tag, merge_effect_choices=bool(merge_effect_choices))
        env_cache[code] = (cfg_key, norm_steps, env)
        env_cache.move_to_end(code)
        while len(env_cache) > cache_max:
            env_cache.popitem(last=False)
        return env

    @torch.inference_mode(False)
    @torch.no_grad()
    def _forward_obs_batch(
        envs_list: list[Any],
        pre_batch: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        batch = (
            pre_batch
            if (isinstance(pre_batch, dict) and "fp16_slab" in pre_batch)
            else arknova_rs.encode_v21_batch_slabs(
                envs_list, privileged=False, pack_len=None, include_options=False
            )
        )
        tb = _v21_to_device(batch, device, strip_priv=True)
        pk = int(batch["pack_len"]) if "pack_len" in batch else None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=is_cuda, cache_enabled=False):
            out = model.forward_obs_value(tb, pack_len=pk)
            vw = out["obs_win"].float()
            vm = out["obs_mgn"].float()
            inc_o = out.get("aux_inc_obs")
        vw_arr = vw.detach().float().clamp(-1.0, 1.0).reshape(-1).cpu().numpy()
        vm_arr = vm.detach().float().reshape(-1).cpu().numpy()
        rt_np, rb_np = _extract_inc_aux_vectors(inc_o)
        return vw_arr, vm_arr, rt_np, rb_np

    @torch.inference_mode(False)
    @torch.no_grad()
    def _refine_endgame_vobs_batch(
        envs_in: list[Any],
        vw_in: np.ndarray,
        vm_in: np.ndarray,
        rt_in: np.ndarray | None,
        *,
        det_seed_base: int = 20269700,
        k_worlds: int = 8,
        already_determinized: bool = False,
        seats_in: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[bool]]:
        """Strictly zero-leak endgame V_obs refinement across 2P/3P/4P via `ParityEnv.determinize`
        (RT-74 PublicKnowledgeTracker) + CRN batched 0-sim rollout to terminal."""
        vw_out = np.asarray(vw_in, dtype=np.float64).copy().reshape(-1)
        vm_out = np.asarray(vm_in, dtype=np.float64).copy().reshape(-1)
        n_items = len(envs_in)
        refined_flags = [False] * n_items
        if n_items == 0:
            return vw_out, vm_out, refined_flags

        _REM_T_MAX = 6.5
        _REM_T_SPAN = 3.5
        cand_specs: list[tuple[int, int, int, bool, float, float]] = []
        for idx_i, env_i in enumerate(envs_in):
            if env_i.is_over():
                continue
            rt_val = (
                float(rt_in[idx_i])
                if (rt_in is not None and idx_i < rt_in.size and math.isfinite(float(rt_in[idx_i])))
                else 99.0
            )
            # Only inspect snapshot_json for `end_by` when plausibly near endgame (zero midgame JSON cost)
            et = _env_is_end_triggered(env_i) if rt_val <= 12.0 else False
            if not et and rt_val > _REM_T_MAX:
                continue
            alpha = 1.0 if et else max(0.0, min(1.0, (_REM_T_MAX - rt_val) / _REM_T_SPAN))
            if alpha <= 1e-6:
                continue
            seat_i = int(seats_in[idx_i]) if (seats_in is not None and idx_i < len(seats_in)) else int(env_i.to_move())
            n_p_i = int(env_i.n_players()) if hasattr(env_i, "n_players") else 2
            cand_specs.append((idx_i, seat_i, n_p_i, et, rt_val, alpha))

        if not cand_specs:
            return vw_out, vm_out, refined_flags

        all_worlds: list[Any] = []
        world_meta: list[tuple[int, int, int, bool, float]] = []
        eff_k = 1 if already_determinized else max(1, int(k_worlds))
        for idx_i, seat_i, n_p_i, et, rt_val, _alpha in cand_specs:
            env_i = envs_in[idx_i]
            if already_determinized:
                all_worlds.append(env_i.clone_env())
                world_meta.append((idx_i, seat_i, n_p_i, et, rt_val))
            else:
                for wi in range(eff_k):
                    # True CRN across consecutive decisions: w_seed depends ONLY on (det_seed_base, wi)
                    w_seed = (int(det_seed_base) ^ ((wi + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
                    all_worlds.append(env_i.determinize(seat_i, w_seed))
                    world_meta.append((idx_i, seat_i, n_p_i, et, rt_val))

        max_np = max(np_i for (_, _, np_i, _, _, _) in cand_specs)
        all_end_trig = all(et for (_, _, _, et, _, _) in cand_specs)
        max_roll_steps = (24 if all_end_trig else 40) * max(1, max_np - 1)
        for _ in range(max_roll_steps):
            active = [wi for wi, w in enumerate(all_worlds) if not w.is_over()]
            if not active:
                break
            b_a = arknova_rs.encode_v21_batch_slabs(
                [all_worlds[wi] for wi in active],
                privileged=False,
                pack_len=None,
                include_options=True,
            )
            cnts = b_a["opt_slab"]["counts"]
            need_idx: list[int] = []
            for pos, wi in enumerate(active):
                c_opt = int(cnts[pos])
                if c_opt == 1:
                    all_worlds[wi].step(0)
                elif c_opt > 1:
                    need_idx.append(wi)
            if not need_idx:
                continue
            if len(need_idx) == len(active):
                b_n, cnt_n = b_a, cnts
            else:
                b_n = arknova_rs.encode_v21_batch_slabs(
                    [all_worlds[wi] for wi in need_idx],
                    privileged=False,
                    pack_len=None,
                    include_options=True,
                )
                cnt_n = b_n["opt_slab"]["counts"]
            logits = _forward_v21_policy_only(model, b_n, device, use_bf16=is_cuda, cg_runner=None)
            off = 0
            for pos, wi in enumerate(need_idx):
                c_opt = int(cnt_n[pos])
                seg = logits[off : off + c_opt]
                off += c_opt
                best_a = int(np.argmax(seg)) if seg.size else 0
                all_worlds[wi].step(best_a)

        # Backup any non-terminated determinized worlds strictly via zero-leak V_obs (RT-84 safe for 2P/3P/4P!)
        non_term = [wi for wi, w in enumerate(all_worlds) if not w.is_over()]
        nt_vw: dict[int, float] = {}
        nt_vm: dict[int, float] = {}
        if non_term:
            vw_nt, vm_nt, _, _ = _forward_obs_batch([all_worlds[wi] for wi in non_term])
            for pos, wi in enumerate(non_term):
                _, seat_i, n_p_i, _, _ = world_meta[wi]
                slot_min_i = -1.0 if n_p_i == 2 else (-0.7 if n_p_i == 3 else -0.6)
                at_me = int(all_worlds[wi].to_move()) == seat_i
                raw_v = float(vw_nt[pos])
                raw_m = float(vm_nt[pos])
                if at_me:
                    nt_vw[wi] = max(slot_min_i, min(1.0, raw_v))
                    nt_vm[wi] = raw_m
                elif n_p_i == 2:
                    nt_vw[wi] = max(-1.0, min(1.0, -raw_v))
                    nt_vm[wi] = -raw_m
                else:
                    nt_vw[wi] = max(slot_min_i, min(1.0, -raw_v / float(n_p_i - 1)))
                    nt_vm[wi] = -raw_m / float(n_p_i - 1)

        by_idx_w: dict[int, list[float]] = {idx_i: [] for idx_i, _, _, _, _, _ in cand_specs}
        by_idx_m: dict[int, list[float]] = {idx_i: [] for idx_i, _, _, _, _, _ in cand_specs}
        for wi, (idx_i, seat_i, n_p_i, et, rt_val) in enumerate(world_meta):
            w = all_worlds[wi]
            if w.is_over():
                hyb_o, mgn_o, _, _ = _env_terminal_outcomes(w, seat_i, hybrid_rank_outcomes_and_margins_py)
                if n_p_i == 2:
                    if et:
                        sgn_d = 1.0 if mgn_o > 0.0 else (-1.0 if mgn_o < 0.0 else 0.0)
                        w_val = 0.85 * sgn_d + 0.15 * math.tanh(mgn_o / 3.0)
                    else:
                        sigma = 3.5 * math.sqrt(max(1.0, rt_val))
                        w_val = math.tanh(mgn_o / sigma)
                else:
                    w_val = float(hyb_o)
                by_idx_w[idx_i].append(float(w_val))
                by_idx_m[idx_i].append(float(mgn_o))
            else:
                by_idx_w[idx_i].append(nt_vw[wi])
                by_idx_m[idx_i].append(nt_vm[wi])

        for idx_i, _seat_i, n_p_i, _et, _rt_val, alpha in cand_specs:
            ws = by_idx_w[idx_i]
            ms = by_idx_m[idx_i]
            if ws:
                slot_min_i = -1.0 if n_p_i == 2 else (-0.7 if n_p_i == 3 else -0.6)
                rw = float(np.mean(ws))
                rm = float(np.mean(ms))
                blended_w = (1.0 - alpha) * float(vw_out[idx_i]) + alpha * rw
                blended_m = (1.0 - alpha) * float(vm_out[idx_i]) + alpha * rm
                vw_out[idx_i] = max(slot_min_i + 0.002, min(0.998, blended_w))
                vm_out[idx_i] = blended_m
                refined_flags[idx_i] = True

        return vw_out, vm_out, refined_flags

    def _vobs_summary(
        env: Any,
        pre_batch: dict[str, Any] | None = None,
        det_seed: int = 20269700,
    ) -> dict[str, Any]:
        n_p = int(env.n_players()) if hasattr(env, "n_players") else 2
        vw_arr, vm_arr, rt_np, rb_np = _forward_obs_batch([env], pre_batch=pre_batch)
        vw_ref, vm_ref, ref_flags = _refine_endgame_vobs_batch(
            [env],
            vw_arr,
            vm_arr,
            rt_np,
            det_seed_base=int(det_seed),
            k_worlds=(12 if is_cuda else 8),
            already_determinized=False,
        )
        vw_val = float(vw_ref[0])
        vm_val = float(vm_ref[0])
        wr, er, s_min = _u22_rank_summary(vw_val, n_p)
        v_leaf_t = blend_leaf_value(
            torch.tensor([vw_val], dtype=torch.float32),
            torch.tensor([vm_val], dtype=torch.float32),
            leaf_mgn_w=0.15,
            score_scale=20.0,
        )
        vl_val = float(v_leaf_t.reshape(-1)[0].item())
        return {
            "winrate": round(float(wr), 5),
            "v_win_mean": round(vw_val, 5),
            "v_mgn_mean": round(vm_val, 3),
            "v_leaf_mean": round(vl_val, 5),
            "exp_rank": round(float(er), 3),
            "slot_min": round(float(s_min), 4),
            "rem_turns_hat": round(float(np.mean(rt_np)), 2) if rt_np is not None else None,
            "rem_breaks_hat": round(float(np.mean(rb_np)), 2) if rb_np is not None else None,
            "info_gap": None,
            "total_err": None,
            "source": "v_obs_endgame_rollout" if ref_flags[0] else "v_obs",
        }

    @torch.inference_mode(False)
    @torch.no_grad()
    def _eval_expected_vobs_after_opp(
        work_env: Any, seat: int, det_seed: int, k_worlds: int
    ) -> dict[str, Any]:
        """Same-head, strictly zero-leak expected V_obs(seat) across 2P/3P/4P when to_move != seat."""
        n_p = int(work_env.n_players()) if hasattr(work_env, "n_players") else 2
        slot_min = -1.0 if n_p == 2 else (-0.7 if n_p == 3 else -0.6)
        worlds: list[Any] = []
        for wi in range(max(1, int(k_worlds))):
            w_seed = (int(det_seed) ^ ((wi + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            worlds.append(work_env.determinize(seat, w_seed))

        max_roll_steps = 28 * max(1, n_p - 1)
        for _ in range(max_roll_steps):
            active_idx: list[int] = []
            for wi, w in enumerate(worlds):
                if w.is_over():
                    continue
                if int(w.to_move()) == seat:
                    continue
                if hasattr(w, "bring_simultaneous_to_top") and w.bring_simultaneous_to_top(seat) and int(w.to_move()) == seat:
                    continue
                active_idx.append(wi)
            if not active_idx:
                break
            b_v21 = arknova_rs.encode_v21_batch_slabs(
                [worlds[wi] for wi in active_idx],
                privileged=False,
                pack_len=None,
                include_options=True,
            )
            counts_arr = b_v21["opt_slab"]["counts"]
            need_model = any(int(counts_arr[bi]) > 1 for bi in range(len(active_idx)))
            if not need_model:
                progressed = False
                for bi, wi in enumerate(active_idx):
                    if int(counts_arr[bi]) == 1:
                        worlds[wi].step(0)
                        progressed = True
                if not progressed:
                    break
                continue
            logits = _forward_v21_policy_only(model, b_v21, device, use_bf16=is_cuda, cg_runner=None)
            off = 0
            for bi, wi in enumerate(active_idx):
                n_opt = int(counts_arr[bi])
                seg = logits[off : off + n_opt]
                off += n_opt
                if n_opt <= 0:
                    continue
                best_a = 0 if n_opt == 1 else (int(np.argmax(seg)) if seg.size else 0)
                worlds[wi].step(best_a)

        vw_samples: list[float] = []
        vm_samples: list[float] = []
        wr_samples: list[float] = []
        er_samples: list[float] = []
        rt_samples: list[float] = []
        rb_samples: list[float] = []
        eval_envs: list[Any] = []
        eval_at_seat: list[bool] = []

        for w in worlds:
            if w.is_over():
                hyb_o, mgn_o, wr_o, er_o = _env_terminal_outcomes(w, seat, hybrid_rank_outcomes_and_margins_py)
                vw_samples.append(hyb_o)
                vm_samples.append(mgn_o)
                wr_samples.append(wr_o)
                er_samples.append(er_o)
                rt_samples.append(0.0)
                rb_samples.append(0.0)
            else:
                eval_envs.append(w)
                eval_at_seat.append(int(w.to_move()) == seat)

        if eval_envs:
            vw_arr, vm_arr, rt_np, rb_np = _forward_obs_batch(eval_envs)
            vw_ref, vm_ref, _ = _refine_endgame_vobs_batch(
                eval_envs,
                vw_arr,
                vm_arr,
                rt_np,
                det_seed_base=int(det_seed),
                k_worlds=1,
                already_determinized=True,
                seats_in=[seat] * len(eval_envs),
            )
            for idx_e, at_me in enumerate(eval_at_seat):
                raw_v = float(vw_ref[idx_e])
                raw_m = float(vm_ref[idx_e])
                if at_me:
                    v_c = max(slot_min, min(1.0, raw_v))
                    m_c = raw_m
                elif n_p == 2:
                    v_c = max(-1.0, min(1.0, -raw_v))
                    m_c = -raw_m
                else:
                    v_c = max(slot_min, min(1.0, -raw_v / float(n_p - 1)))
                    m_c = -raw_m / float(n_p - 1)
                w_c, e_c, _ = _u22_rank_summary(v_c, n_p)
                vw_samples.append(v_c)
                vm_samples.append(m_c)
                wr_samples.append(w_c)
                er_samples.append(e_c)
                if rt_np is not None and idx_e < rt_np.size:
                    rt_samples.append(float(rt_np[idx_e]))
                if rb_np is not None and idx_e < rb_np.size:
                    rb_samples.append(float(rb_np[idx_e]))

        vw_me = float(np.mean(vw_samples)) if vw_samples else 0.0
        vm_me = float(np.mean(vm_samples)) if vm_samples else 0.0
        wr_me = float(np.mean(wr_samples)) if wr_samples else (1.0 / float(n_p))
        er_me = float(np.mean(er_samples)) if er_samples else (0.5 * float(n_p + 1))
        rt_hat = round(float(np.mean(rt_samples)), 2) if rt_samples else None
        rb_hat = round(float(np.mean(rb_samples)), 2) if rb_samples else None
        return {
            "val": vw_me,
            "winrate": wr_me,
            "exp_rank": er_me,
            "slot_min": slot_min,
            "n_players": n_p,
            "v_obs": {
                "winrate": round(wr_me, 5),
                "v_win_mean": round(vw_me, 5),
                "v_mgn_mean": round(vm_me, 3),
                "exp_rank": round(er_me, 3),
                "slot_min": round(slot_min, 4),
                "rem_turns_hat": rt_hat,
                "rem_breaks_hat": rb_hat,
                "source": "expected_vobs_zero_leak",
                "det_worlds": len(worlds),
                "publicInfoV2": True,
            },
        }

    # Startup ready handshake
    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
                "model": model_id,
                "soPath": str(so_path),
                "encoderVersion": enc_ver,
                "maxSeats": max_seats,
                "hasVObs": has_vobs,
                "encV21": True,
                "packed": True,
                "hipGraph": _hip_graph_active(),
                "searchVersion": search_version,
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
                    "model": model_id,
                    "soPath": str(so_path),
                    "encoderVersion": enc_ver,
                    "maxSeats": max_seats,
                    "hasVObs": has_vobs,
                    "encV21": True,
                    "packed": True,
                    "hipGraph": _hip_graph_active(),
                    "hipGraphStats": cg_stats,
                    "cpuThreads": int(torch.get_num_threads()) if not is_cuda else None,
                    "searchVersion": search_version,
                }
            elif op == "macro_choose":
                code = str(req.get("code") or "")
                seed = int(req.get("seed") or 0)
                n_players = int(req.get("n_players") or 2)
                ruleset = str(req.get("ruleset") or "marine")
                marine_draft = bool(req.get("marine_draft", False))
                peaceful = bool(req.get("peaceful", False))
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == n_players:
                    seat_maps = tuple(str(m) for m in raw_sm)
                else:
                    seat_maps = (str(req.get("map_name") or "map0"),) * n_players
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
                    env = _sync_env(
                        code,
                        seed,
                        n_players,
                        ruleset,
                        marine_draft,
                        peaceful,
                        seat_maps,
                        promo_packs,
                        norm_steps,
                        merge_effect_choices=merge_effect_choices,
                    )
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

                vobs_seed = (20269700 ^ ((int(seed) * 131) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                if preset == "low" or len(rs_keys) <= 1:
                    t0 = time.perf_counter()
                    pb = arknova_rs.encode_v21_batch_slabs(
                        [work_env], privileged=False, pack_len=None, include_options=True
                    )
                    logits = _forward_v21_policy_only(model, pb, device, use_bf16=is_cuda, cg_runner=None)
                    rs_probs = _softmax(logits)
                    vobs = _vobs_summary(work_env, pre_batch=pb, det_seed=vobs_seed)
                    val = float(vobs["v_win_mean"])
                    caller_probs = [0.0] * len(caller_norm)
                    for r_i, rk in enumerate(rs_keys):
                        caller_probs[caller_idx_by_key[rk]] = rs_probs[r_i]
                    chosen_caller_idx = max(range(len(caller_probs)), key=caller_probs.__getitem__) if caller_probs else 0
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "model": model_id,
                        "searchVersion": search_version,
                        "algoLabel": f"greedy ({n_players}P 0-Sim)",
                        "preset": "low",
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "v_obs_val": val,
                        "v_obs": vobs,
                        "raw_bias": 0.0,
                        "searched": False,
                        "verified": False,
                        "cands": [],
                        "cand_scores": [],
                        "hipGraph": False,
                        "stats": {
                            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "pol_states": 1,
                            "val_states": 1,
                        },
                    }
                else:
                    u22_preset = _TIER_TO_U22_PRESET.get(preset, "v10_fast")
                    t_cap = (2500 if is_cuda else 6000) if preset == "high" else 0
                    spec, eff_obs, algo_label = build_u22_macro_spec(
                        n_players,
                        preset=u22_preset,
                        model=model,
                        obs_value=(True if n_players >= 3 else False),
                        time_budget_ms=t_cap,
                    )
                    res, stats = run_single_macro_search(
                        work_env,
                        model,
                        spec,
                        device,
                        det_seed=det_seed,
                        num_threads=int(args.threads),
                        max_batch_size=max_bs,
                        obs_value=eff_obs,
                        use_bf16=is_cuda,
                        use_packed_obs=True,
                        cg_runner=cg_runner,
                        buf=staging_buf,
                    )
                    vobs = _vobs_summary(work_env, det_seed=vobs_seed)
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
                    val = float(vobs["v_win_mean"])
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "model": model_id,
                        "searchVersion": search_version,
                        "algoLabel": algo_label,
                        "preset": preset,
                        "probs": caller_probs,
                        "chosen_idx": chosen_caller_idx,
                        "val": val,
                        "best_score": float(best_sc) if best_sc is not None else None,
                        "v_obs_val": val,
                        "v_obs": vobs,
                        "raw_bias": 0.0,
                        "searched": bool(res.get("searched", False)),
                        "verified": bool(res.get("verified", False)),
                        "cands": mapped_cands,
                        "cand_scores": mapped_scores,
                        "hipGraph": _hip_graph_active() and bool(res.get("searched", False)),
                        "stats": stats,
                    }
            elif op == "batch_eval_history":
                seed = int(req.get("seed") or 0)
                n_players = int(req.get("n_players") or 2)
                ruleset = str(req.get("ruleset") or "marine")
                marine_draft = bool(req.get("marine_draft", False))
                peaceful = bool(req.get("peaceful", False))
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == n_players:
                    seat_maps = tuple(str(m) for m in raw_sm)
                else:
                    seat_maps = (str(req.get("map_name") or "map0"),) * n_players
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                promo_spec = ",".join(sorted({p.strip().lower() for p in promo_packs if p.strip()})) or "none"
                merge_effect_choices = bool(req.get("merge_effect_choices", False))
                items = req.get("items") or []
                results: list[dict[str, Any]] = [{"probs": [], "val": 0.0, "ok": False} for _ in items]
                parsed_items = [(idx, item, _parse_steps(item)) for idx, item in enumerate(items)]
                indexed_items = sorted(parsed_items, key=lambda triple: len(triple[2]))
                env = _new_u22_env(
                    seed, n_players, ruleset, marine_draft, peaceful, seat_maps, promo_spec, merge_effect_choices
                )
                synced: list[tuple[int | None, str, str]] = []
                encoded_queue: list[tuple[int, Any, list[str], dict[str, int]]] = []
                for orig_idx, item, hsteps in indexed_items:
                    actor = int(item.get("actor", 0))
                    ckeys = [_norm_key(str(k)) for k in (item.get("caller_keys") or [])]
                    try:
                        if not (len(synced) <= len(hsteps) and hsteps[: len(synced)] == synced):
                            env = _new_u22_env(
                                seed,
                                n_players,
                                ruleset,
                                marine_draft,
                                peaceful,
                                seat_maps,
                                promo_spec,
                                merge_effect_choices,
                            )
                            synced = []
                        for s_seat, k, tag in hsteps[len(synced) :]:
                            _apply_step(env, s_seat, k, tag, merge_effect_choices=merge_effect_choices)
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
                        encoded_queue.append((orig_idx, work_env.clone_env(), rs_keys, c_map))
                    except Exception:
                        continue

                chunk_size = 32 if is_cuda else 16
                v21_all_envs: list[Any] = []
                v21_all_orig: list[int] = []
                v21_all_vw: list[float] = []
                v21_all_vm: list[float] = []
                v21_all_rt: list[float] = []
                for s_i in range(0, len(encoded_queue), chunk_size):
                    chunk = encoded_queue[s_i : s_i + chunk_size]
                    chunk_envs = [x[1] for x in chunk]
                    batch_v21 = arknova_rs.encode_v21_batch_slabs(
                        chunk_envs, privileged=False, pack_len=None, include_options=True
                    )
                    logits = _forward_v21_policy_only(model, batch_v21, device, use_bf16=is_cuda, cg_runner=None)
                    vals, mgns, rt_c, _ = _forward_obs_batch(chunk_envs, pre_batch=batch_v21)
                    counts_arr = batch_v21["opt_slab"]["counts"]
                    off = 0
                    for ci, (orig_idx, env_c, rs_keys, c_map) in enumerate(chunk):
                        n_opt = int(counts_arr[ci])
                        seg = logits[off : off + n_opt]
                        off += n_opt
                        rs_probs = _softmax(seg)
                        caller_probs = [0.0] * len(c_map)
                        for r_i, rk in enumerate(rs_keys):
                            caller_probs[c_map[rk]] = rs_probs[r_i]
                        v_ci = float(vals[ci]) if ci < vals.size else 0.0
                        m_ci = float(mgns[ci]) if ci < mgns.size else 0.0
                        rt_ci = float(rt_c[ci]) if (rt_c is not None and ci < rt_c.size) else 99.0
                        results[orig_idx] = {
                            "ok": True,
                            "probs": caller_probs,
                            "val": v_ci,
                        }
                        v21_all_envs.append(env_c)
                        v21_all_orig.append(orig_idx)
                        v21_all_vw.append(v_ci)
                        v21_all_vm.append(m_ci)
                        v21_all_rt.append(rt_ci)

                if v21_all_envs:
                    vw_ref_all, _, ref_flags_all = _refine_endgame_vobs_batch(
                        v21_all_envs,
                        np.asarray(v21_all_vw, dtype=np.float64),
                        np.asarray(v21_all_vm, dtype=np.float64),
                        np.asarray(v21_all_rt, dtype=np.float64),
                        det_seed_base=(20269700 ^ ((int(seed) * 131) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF,
                        k_worlds=(12 if is_cuda else 8),
                        already_determinized=False,
                    )
                    for pos_i, orig_idx in enumerate(v21_all_orig):
                        if ref_flags_all[pos_i]:
                            results[orig_idx]["val"] = float(vw_ref_all[pos_i])

                resp = {
                    "ok": True,
                    "results": results,
                    "info": {"mode": "vobs_batch", "model": model_id},
                }
            elif op == "eval_vobs_perspective":
                t_ev0 = time.perf_counter()
                code = str(req.get("code") or "")
                seed = int(req.get("seed") or 0)
                n_players = int(req.get("n_players") or 2)
                ruleset = str(req.get("ruleset") or "marine")
                marine_draft = bool(req.get("marine_draft", False))
                peaceful = bool(req.get("peaceful", False))
                raw_sm = req.get("seat_maps")
                if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == n_players:
                    seat_maps = tuple(str(m) for m in raw_sm)
                else:
                    seat_maps = (str(req.get("map_name") or "map0"),) * n_players
                promo_packs = [str(p) for p in (req.get("promo_packs") or [])]
                promo_spec = ",".join(sorted({p.strip().lower() for p in promo_packs if p.strip()})) or "none"
                merge_effect_choices = bool(req.get("merge_effect_choices", False))
                norm_steps = _parse_steps(req)
                seat = int(req.get("seat", 0))
                raw_det = req.get("det_seed")
                if raw_det is None:
                    det_seed = (20261400 ^ ((seed * 131 + len(norm_steps) * 17 + seat) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
                else:
                    det_seed = int(raw_det) & 0xFFFFFFFFFFFFFFFF
                cfg_key = (
                    int(seed),
                    int(n_players),
                    str(ruleset),
                    bool(marine_draft),
                    bool(peaceful),
                    seat_maps,
                    promo_spec,
                    bool(merge_effect_choices),
                )
                try:
                    entry = env_cache.get(code)
                    if entry is not None and entry[0] == cfg_key and entry[1] == norm_steps:
                        env = entry[2]
                    else:
                        env = _new_u22_env(
                            seed, n_players, ruleset, marine_draft, peaceful, seat_maps, promo_spec, merge_effect_choices
                        )
                        for s_seat, k, tag in norm_steps:
                            _apply_step(env, s_seat, k, tag, merge_effect_choices=merge_effect_choices)
                except Exception as sync_exc:
                    resp = {"ok": True, "fallback": True, "reason": f"ParityEnv eval sync failed: {sync_exc}"}
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
                    continue

                slot_min = -1.0 if n_players == 2 else (-0.7 if n_players == 3 else -0.6)
                if env.is_over():
                    hyb_o, mgn_o, wr_o, er_o = _env_terminal_outcomes(env, seat, hybrid_rank_outcomes_and_margins_py)
                    resp = {
                        "ok": True,
                        "fallback": False,
                        "model": model_id,
                        "val": hyb_o,
                        "winrate": wr_o,
                        "exp_rank": er_o,
                        "slot_min": slot_min,
                        "n_players": n_players,
                        "v_obs": {
                            "winrate": round(wr_o, 5),
                            "v_win_mean": round(hyb_o, 5),
                            "v_mgn_mean": round(mgn_o, 3),
                            "exp_rank": round(er_o, 3),
                            "slot_min": round(slot_min, 4),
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
                        vobs = _vobs_summary(
                            work_env,
                            det_seed=(20269700 ^ ((int(seed) * 131) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF,
                        )
                        vw_val = float(vobs["v_win_mean"])
                        resp = {
                            "ok": True,
                            "fallback": False,
                            "model": model_id,
                            "val": vw_val,
                            "winrate": float(vobs["winrate"]),
                            "exp_rank": float(vobs["exp_rank"]),
                            "slot_min": slot_min,
                            "n_players": n_players,
                            "v_obs": vobs,
                            "wall_ms": round((time.perf_counter() - t_ev0) * 1000.0, 2),
                        }
                    else:
                        default_k = 12 if is_cuda else 6
                        req_k = req.get("k_worlds")
                        k_worlds = max(1, min(32, int(req_k))) if req_k is not None else default_k
                        exp_res = _eval_expected_vobs_after_opp(work_env, seat, det_seed, k_worlds)
                        resp = {
                            "ok": True,
                            "fallback": False,
                            "model": model_id,
                            "val": float(exp_res["val"]),
                            "winrate": float(exp_res["winrate"]),
                            "exp_rank": float(exp_res["exp_rank"]),
                            "slot_min": slot_min,
                            "n_players": n_players,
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
