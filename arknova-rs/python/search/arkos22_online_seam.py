"""Online `enc_v21` Worker Seam (`18793/18796` Parity Protocol) for Arkos 2.2.

Provides a clean, self-contained online inference seam matching `py_arkos20_wsl_worker.py`'s
exact 4-operation protocol (`ping`, `macro_choose`, `eval_vobs_perspective`, `batch_eval_history`)
while keeping `/root/wt-online/` and `/root/arknova-rs-u19-18796/` 100% untouched.

Key Guarantees:
  1. **Simultaneous 4-Phase Replay Parity**: Replays chronological actions on `arknova_rs.ParityEnv`,
     honors `RT-88` skip tags (`skip:*`, `marine_reef_order`, `marine_project_reward_order`), and
     invokes `bring_simultaneous_to_top(seat)` on a cloned `work_env` across `action_draft`,
     `setup_keep`, `discard_hand`, and `discard_final`.
  2. **Zero Private-Info Leakage (`pol_priv_leak === 0.0`, `v_obs_priv_leak === 0.0`)**:
     Policy and `V_obs_search` paths NEVER build or transfer `priv_slab` / `priv_*` tensors.
  3. **Zero `v7_turbo` Policy**: Online presets resolve strictly to `V8_MACRO_ONLINE_MED_BASE` /
     `V8_MACRO_ONLINE_HIGH_BASE` / `V8_MACRO_FAST_BASE` / `V8_MACRO_TITAN_BASE` (or 0-sim `low`);
     any `v7_turbo*` preset name fails closed with `ValueError`.
  4. **Full Backward Compatibility**: Supports `Arkos22ESNet` (`enc_v21`), frozen `2.0-5.5B`
     (`v20`), frozen `4.5B` (`v18`), and explicit `select_backend_route(...)` routing that sends
     3P/4P and 2P base/non-draft/peaceful games strictly to `arkos19_universal_18796` (never
     mislabeling 3P/4P as `Arkos 2.2` or `Gen4_Titan`).
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

import arknova_rs

from python.ppo.model_arkos22 import Arkos22ESNet
from python.ppo.three_gen_opponents import (
    detect_model_encoder_version,
    encode_parity_envs_for_version,
    load_any_generation_model,
)
from python.search.run_macro_v5 import (
    V8_MACRO_FAST_BASE,
    V8_MACRO_ONLINE_HIGH_BASE,
    V8_MACRO_ONLINE_MED_BASE,
    V8_MACRO_TITAN_BASE,
    _V8_MACRO_ZERO_V7_GUARDS,
    run_single_macro_search,
)

SIMULTANEOUS_PHASES: tuple[str, ...] = (
    "action_draft",
    "setup_keep",
    "discard_hand",
    "discard_final",
)

RT88_AUTO_SKIP_FRAMES: frozenset[str] = frozenset(
    {"marine_reef_order", "marine_project_reward_order"}
)

ONLINE_PRESET_ALIASES: dict[str, str] = {
    "low": "low",
    "0sim": "low",
    "none": "low",
    "medium": "v8_macro_online_med",
    "med": "v8_macro_online_med",
    "macrofast": "v8_macro_online_med",
    "v8_macro_online_med": "v8_macro_online_med",
    "high": "v8_macro_online_high",
    "macropro": "v8_macro_online_high",
    "v43": "v8_macro_online_high",
    "v8_macro_online_high": "v8_macro_online_high",
    "max": "v8_macro_fast",
    "v8_macro_fast": "v8_macro_fast",
    "ultra": "v8_macro_titan",
    "v8_macro_titan": "v8_macro_titan",
}


def _assert_zero_v7_turbo(spec: dict[str, Any], name: str) -> None:
    """Fail-closed verifier confirming no `v7_turbo` pruning/skipping shortcut exists in `spec`."""
    for k, expected in _V8_MACRO_ZERO_V7_GUARDS.items():
        if k in spec and spec[k] != expected:
            raise ValueError(
                f"Preset '{name}' violated zero-v7_turbo invariant: {k}={spec[k]!r} != {expected!r}"
            )


def resolve_online_preset(preset: str) -> tuple[str, dict[str, Any]]:
    """Resolve an online difficulty/preset alias into `(canonical_name, macro_spec)` with zero `v7_turbo`."""
    raw = str(preset or "high").strip().lower()
    if "v7_turbo" in raw or "v7turbo" in raw:
        raise ValueError(
            f"Preset '{preset}' is forbidden in Arkos 2.2: v7_turbo shortcuts are permanently banned"
        )
    canonical = ONLINE_PRESET_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(
            f"Unknown online preset '{preset}'. Supported: {sorted(ONLINE_PRESET_ALIASES.keys())}"
        )
    if canonical == "low":
        return "low", {"kind": "0sim", "time_budget_ms": 0}
    table = {
        "v8_macro_online_med": V8_MACRO_ONLINE_MED_BASE,
        "v8_macro_online_high": V8_MACRO_ONLINE_HIGH_BASE,
        "v8_macro_fast": V8_MACRO_FAST_BASE,
        "v8_macro_titan": V8_MACRO_TITAN_BASE,
    }
    spec = dict(table[canonical])
    _assert_zero_v7_turbo(spec, canonical)
    return canonical, spec


def select_backend_route(
    n_players: int,
    *,
    marine_worlds: bool = True,
    action_draft: bool = True,
    peaceful: bool = False,
    model_encoder_version: int = 21,
) -> dict[str, Any]:
    """Enforce `AGENTS.md §1` dual-engine routing between 2P Arkos 2.x and `Arkos 1.9 Universal`."""
    np_int = int(n_players)
    if np_int < 2 or np_int > 4:
        raise ValueError(f"n_players must be in [2, 4], got {np_int}")

    if np_int != 2 or (not marine_worlds) or (not action_draft) or peaceful:
        return {
            "backend": "arkos19_universal_18796",
            "model_label": "arkos-1.9-universal-600m",
            "encoder_version": 18,
            "multiplayer_1ply": np_int > 2,
            "allow_gen4_titan_label": False,
        }

    v = int(model_encoder_version)
    if v == 21:
        return {
            "backend": "arkos22_v21",
            "model_label": "arkos-2.2-es-v21",
            "encoder_version": 21,
            "multiplayer_1ply": False,
            "allow_gen4_titan_label": False,
        }
    if v == 20:
        return {
            "backend": "arkos20_v20",
            "model_label": "arkos-2.0-5.5b-v20",
            "encoder_version": 20,
            "multiplayer_1ply": False,
            "allow_gen4_titan_label": False,
        }
    if v == 18:
        return {
            "backend": "arkos20_v18",
            "model_label": "arkos-2.0-4.5b-v18",
            "encoder_version": 18,
            "multiplayer_1ply": False,
            "allow_gen4_titan_label": False,
        }
    raise ValueError(f"Unsupported 2P model_encoder_version={v} (expected 18, 20, or 21)")


def _env_top_frame_kind(env: Any) -> str:
    if hasattr(env, "top_frame_kind"):
        return str(env.top_frame_kind())
    if hasattr(env, "snapshot_json"):
        import json

        snap = json.loads(env.snapshot_json())
        st = snap.get("stack") or []
        if st:
            last = st[-1]
            if isinstance(last, dict):
                return str(last.get("kind") or last.get("type") or "")
    return ""


def _parse_action_entry(entry: Any) -> tuple[int | None, Any, str]:
    """Normalize chronological history entries: `idx`, `(seat, key_or_idx)`, `(seat, key_or_idx, tag)`."""
    if isinstance(entry, dict):
        seat = entry.get("seat")
        key = entry.get("key", entry.get("action_idx"))
        tag = str(entry.get("tag", "") or "")
        return (None if seat is None else int(seat)), key, tag
    if isinstance(entry, (list, tuple)):
        if len(entry) == 2:
            return (None if entry[0] is None else int(entry[0])), entry[1], ""
        if len(entry) >= 3:
            return (None if entry[0] is None else int(entry[0])), entry[1], str(entry[2] or "")
    return None, entry, ""


def _resolve_legal_index(env: Any, key_or_idx: Any) -> int:
    legal = env.legal_keys_json()
    if isinstance(key_or_idx, (int, np.integer)):
        idx = int(key_or_idx)
        if idx < 0 or idx >= len(legal):
            raise ValueError(f"Replay action index {idx} out of range [0, {len(legal)})")
        return idx
    key_str = str(key_or_idx)
    try:
        return legal.index(key_str)
    except ValueError as exc:
        raise ValueError(
            f"Replay action key {key_str!r} not in {len(legal)} legal keys (sample={legal[:3]})"
        ) from exc


def replay_parity_env(
    seed: int,
    *,
    map_name: str = "map0",
    seat_maps: tuple[str, str] | None = None,
    use_py_rng: bool = True,
    actions: Sequence[Any] = (),
    merge_effect_choices: bool = False,
    promo_packs: list[str] | None = None,
) -> tuple[Any, dict[str, int]]:
    """Replay a chronological action stream onto a fresh `ParityEnv` with RT-88 skip & simultaneous support."""
    env = arknova_rs.ParityEnv(
        seed=int(seed),
        use_py_rng=bool(use_py_rng),
        map_name=str(map_name),
        seat_maps=seat_maps,
        promo_packs=promo_packs,
        merge_effect_choices=bool(merge_effect_choices),
    )
    applied = 0
    skipped_rt88 = 0
    brought_sim = 0
    for raw_entry in actions:
        if env.is_over():
            break
        seat, key_or_idx, tag = _parse_action_entry(raw_entry)
        # RT-88 skip guard: skip auto-resolved Oracle confirm frames (`skip:<ftag>`)
        if tag.startswith("skip:"):
            skipped_rt88 += 1
            continue
        if tag in RT88_AUTO_SKIP_FRAMES and len(env.legal_keys_json()) <= 1:
            skipped_rt88 += 1
            continue
        if seat is not None and env.to_move() != seat:
            ok = env.bring_simultaneous_to_top(seat)
            if not ok:
                raise ValueError(
                    f"Replay seat mismatch at step {applied}: expected seat {seat}, "
                    f"env.to_move()={env.to_move()}, top_frame={_env_top_frame_kind(env)!r}"
                )
            brought_sim += 1
        idx = _resolve_legal_index(env, key_or_idx)
        env.step(idx)
        applied += 1
    return env, {
        "applied": applied,
        "skipped_rt88": skipped_rt88,
        "brought_simultaneous": brought_sim,
    }


def _to_device_recursive(obj: Any, device: torch.device, *, strip_keys: frozenset[str] = frozenset()) -> Any:
    non_blocking = device.type == "cuda"
    if isinstance(obj, dict):
        return {
            k: _to_device_recursive(v, device, strip_keys=strip_keys)
            for k, v in obj.items()
            if k not in strip_keys
        }
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).to(device, non_blocking=non_blocking)
    return obj


class Arkos22OnlineWorker:
    """In-process `18793/18796`-protocol online worker supporting `enc_v21`, `v20`, and `v18`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        num_threads: int = 2,
        ckpt_path: str | None = None,
        mgn_w: float = 0.15,
    ) -> None:
        self.device = torch.device(device)
        self.bf16 = bool(bf16 and self.device.type == "cuda")
        self.num_threads = max(1, int(num_threads))
        self.ckpt_path = ckpt_path
        self.mgn_w = float(mgn_w)
        self.encoder_version = detect_model_encoder_version(model)
        self.model = model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.encoder_version == 21 and hasattr(self.model, "cfg"):
            self.model.cfg.strict_v21_inputs = True
        elif self.encoder_version == 20 and hasattr(self.model, "strict_v20_inputs"):
            self.model.strict_v20_inputs = True
        self.arch_preset = (
            str(self.model.cfg.arch_preset)
            if isinstance(self.model, Arkos22ESNet)
            else f"ppo_v{self.encoder_version}"
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        num_threads: int = 2,
        use_ema: bool = True,
    ) -> "Arkos22OnlineWorker":
        model, _ver, _meta = load_any_generation_model(
            ckpt_path,
            device=device,
            use_ema=use_ema,
            strict_inputs=True,
        )
        return cls(
            model,
            device=device,
            bf16=bf16,
            num_threads=num_threads,
            ckpt_path=str(ckpt_path),
        )

    def _amp_ctx(self):
        if self.bf16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _encode_public(self, envs: Sequence[Any], *, include_options: bool = True) -> dict[str, Any]:
        """Encode `ParityEnv` list strictly with `privileged=False` (0.00e+00 private exposure!)."""
        if self.encoder_version == 21:
            return arknova_rs.encode_v21_batch_slabs(
                list(envs),
                privileged=False,
                pack_len=None,
                include_options=bool(include_options),
            )
        return encode_parity_envs_for_version(envs, self.encoder_version, privileged=False)

    @torch.inference_mode()
    def eval_policy_zero_leak(self, envs: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return `(logp[M], counts[B])` using strictly public tensors (`pol_priv_leak === 0.0`)."""
        raw = self._encode_public(envs, include_options=True)
        if self.encoder_version == 21:
            assert raw.get("priv_slab") is None and raw.get("privileged") is False
            tb = _to_device_recursive(raw, self.device, strip_keys=frozenset({"priv_slab"}))
            with self._amp_ctx():
                out = self.model.forward_policy_only(tb, pack_len=int(raw["pack_len"]))
            logp = out["logp"].detach().float().cpu().numpy()
            counts = np.asarray(raw["opt_slab"]["counts"], dtype=np.int32)
            return logp, counts

        strip = frozenset({"priv_sets", "priv_positions", "priv_scalars", "opp_gen"})
        if self.encoder_version == 18:
            strip = strip | frozenset({"v20_global", "pub_history"})
        tb = _to_device_recursive(raw, self.device, strip_keys=strip)
        if self.encoder_version == 20:
            tb["encoder_version"] = 18
            tb["enc_v20"] = True
        with self._amp_ctx():
            logp_t, _, _ = self.model.forward_act(tb, need_value=False)
        return logp_t.detach().float().cpu().numpy(), np.asarray(raw["counts"], dtype=np.int32)

    @torch.inference_mode()
    def eval_vobs_zero_leak(self, envs: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return `(v_obs_win[B], v_obs_mgn[B])` using strictly public tensors (`v_obs_priv_leak === 0.0`)."""
        raw = self._encode_public(envs, include_options=False)
        if self.encoder_version == 21:
            assert raw.get("priv_slab") is None and raw.get("privileged") is False
            tb = _to_device_recursive(raw, self.device, strip_keys=frozenset({"priv_slab"}))
            with self._amp_ctx():
                out = self.model.forward_obs_value(tb, pack_len=int(raw["pack_len"]))
            return (
                out["obs_win"].detach().float().cpu().numpy(),
                out["obs_mgn"].detach().float().cpu().numpy(),
            )

        strip = frozenset({"priv_sets", "priv_positions", "priv_scalars", "opp_gen"})
        if self.encoder_version == 18:
            strip = strip | frozenset({"v20_global", "pub_history"})
        tb = _to_device_recursive(raw, self.device, strip_keys=strip)
        if self.encoder_version == 20:
            tb["encoder_version"] = 18
            tb["enc_v20"] = True
        with self._amp_ctx():
            vw, vm = self.model.forward_value(tb, obs_only=True)
        return vw.detach().float().cpu().numpy(), vm.detach().float().cpu().numpy()

    def _terminal_outcome_for_seat(self, env: Any, seat: int) -> tuple[float, float]:
        scores = list(env.scores()) if hasattr(env, "scores") else [0, 0]
        s_me = float(scores[seat])
        s_op = float(scores[1 - seat])
        mgn = s_me - s_op
        win = 1.0 if mgn > 0 else (-1.0 if mgn < 0 else 0.0)
        return win, mgn

    def eval_vobs_perspective(
        self,
        env: Any,
        perspective_seat: int,
        *,
        n_det: int = 0,
        det_seed: int = 20353000,
    ) -> dict[str, Any]:
        """Evaluate strictly zero-leak `V_obs` from `perspective_seat`, handling simultaneous frames."""
        seat = int(perspective_seat)
        if seat not in (0, 1):
            raise ValueError(f"perspective_seat must be 0 or 1, got {seat}")
        if env.is_over():
            w, m = self._terminal_outcome_for_seat(env, seat)
            return {
                "perspective_seat": seat,
                "v_obs_win": w,
                "v_obs_mgn": m,
                "winrate_pct": 50.0 * (w + 1.0),
                "simultaneous_brought_to_top": False,
                "method": "terminal",
            }

        work = env.clone_env()
        brought = False
        if work.to_move() != seat:
            brought = bool(work.bring_simultaneous_to_top(seat))

        if work.to_move() == seat:
            vw, vm = self.eval_vobs_zero_leak([work])
            w = float(vw[0])
            m = float(vm[0])
            return {
                "perspective_seat": seat,
                "v_obs_win": w,
                "v_obs_mgn": m,
                "winrate_pct": 50.0 * (w + 1.0),
                "simultaneous_brought_to_top": brought,
                "method": "direct_vobs_zero_leak",
            }

        # Opponent to move on a non-simultaneous turn: optional constrained determinize_v2 + 0-sim advance (RT-23)
        if n_det > 0 and hasattr(work, "determinize_v2"):
            wins: list[float] = []
            mgns: list[float] = []
            pending: list[Any] = []
            for k in range(int(n_det)):
                d_env = work.determinize_v2(seat, int(det_seed) + k * 7919)
                stepped_any = False
                for _ in range(16):
                    if d_env.is_over() or d_env.to_move() == seat:
                        break
                    n_opt = len(d_env.legal_keys_json())
                    if n_opt <= 1:
                        if n_opt == 1:
                            d_env.step(0)
                            stepped_any = True
                            continue
                        break
                    lp, _ = self.eval_policy_zero_leak([d_env])
                    d_env.step(int(np.argmax(lp)))
                    stepped_any = True
                if d_env.is_over():
                    w_t, m_t = self._terminal_outcome_for_seat(d_env, seat)
                    wins.append(w_t)
                    mgns.append(m_t)
                elif d_env.to_move() == seat and stepped_any:
                    pending.append(d_env)
            if pending:
                p_vw, p_vm = self.eval_vobs_zero_leak(pending)
                wins.extend(float(x) for x in p_vw)
                mgns.extend(float(x) for x in p_vm)
            if wins:
                w = float(np.mean(wins))
                m = float(np.mean(mgns))
                return {
                    "perspective_seat": seat,
                    "v_obs_win": w,
                    "v_obs_mgn": m,
                    "winrate_pct": 50.0 * (w + 1.0),
                    "simultaneous_brought_to_top": False,
                    "method": "expected_vobs_zero_leak",
                    "n_det_used": len(wins),
                }

        # Fast zero-leak perspective sign flip when `n_det == 0`
        vw, vm = self.eval_vobs_zero_leak([work])
        w = -float(vw[0])
        m = -float(vm[0])
        return {
            "perspective_seat": seat,
            "v_obs_win": w,
            "v_obs_mgn": m,
            "winrate_pct": 50.0 * (w + 1.0),
            "simultaneous_brought_to_top": False,
            "method": "sign_flipped_vobs_zero_leak",
        }

    def _run_v21_cpu_oneply_budgeted(
        self,
        work_env: Any,
        macro_spec: dict[str, Any],
        *,
        time_budget_ms_override: int | None,
    ) -> dict[str, Any]:
        """Deterministic, strictly zero-leak `enc_v21` 1-ply candidate search (pre-S2 `.so` fallback)."""
        t0 = time.perf_counter()
        budget_ms = int(
            macro_spec.get("time_budget_ms", 950)
            if time_budget_ms_override is None
            else time_budget_ms_override
        )
        max_cands = max(2, int(macro_spec.get("max_cands", 4)))
        actor = int(work_env.to_move())

        logp, _ = self.eval_policy_zero_leak([work_env])
        probs = np.exp(logp - np.max(logp))
        probs = probs / max(float(probs.sum()), 1e-12)
        n_opts = int(len(logp))
        if n_opts <= 1:
            return {
                "action_idx": 0,
                "probs": probs.tolist(),
                "search_engine": "v21_oneply_vobs_zero_leak",
                "cands_evaluated": n_opts,
            }

        k = min(max_cands, n_opts)
        cand_indices = [int(i) for i in np.argsort(-probs)[:k]]
        child_envs: list[Any] = []
        child_cand_idx: list[int] = []
        scores_by_cand: dict[int, float] = {}

        for ci in cand_indices:
            if budget_ms > 0 and (time.perf_counter() - t0) * 1000.0 >= budget_ms * 0.70:
                break
            ch = work_env.clone_env()
            ch.step(ci)
            if ch.is_over():
                w_t, m_t = self._terminal_outcome_for_seat(ch, actor)
                scores_by_cand[ci] = w_t + self.mgn_w * float(np.tanh(m_t / 15.0))
            else:
                child_envs.append(ch)
                child_cand_idx.append(ci)

        if child_envs:
            vw, vm = self.eval_vobs_zero_leak(child_envs)
            for ci, ch, w_c, m_c in zip(child_cand_idx, child_envs, vw, vm):
                sign = 1.0 if int(ch.to_move()) == actor else -1.0
                val = sign * (float(w_c) + self.mgn_w * float(np.tanh(float(m_c) / 15.0)))
                scores_by_cand[ci] = val

        best_idx = max(
            cand_indices,
            key=lambda ci: (
                scores_by_cand.get(ci, -1e9) + 0.10 * float(logp[ci]),
                float(probs[ci]),
            ),
        )
        return {
            "action_idx": int(best_idx),
            "probs": probs.tolist(),
            "cand_scores": {str(ci): float(v) for ci, v in scores_by_cand.items()},
            "search_engine": "v21_oneply_vobs_zero_leak",
            "cands_evaluated": len(scores_by_cand),
        }

    def macro_choose(
        self,
        env: Any,
        *,
        preset: str = "v8_macro_online_med",
        target_seat: int | None = None,
        det_seed: int = 20353000,
        time_budget_ms_override: int | None = None,
    ) -> dict[str, Any]:
        """Choose an action for `env` via `enc_v21` / `v20` / `v18` with simultaneous frame parity."""
        t0 = time.perf_counter()
        canonical, macro_spec = resolve_online_preset(preset)
        if env.is_over():
            raise ValueError("Cannot run macro_choose on a finished game")

        work = env.clone_env()
        brought_sim = False
        if target_seat is not None and int(work.to_move()) != int(target_seat):
            brought_sim = bool(work.bring_simultaneous_to_top(int(target_seat)))
            if not brought_sim or int(work.to_move()) != int(target_seat):
                raise ValueError(
                    f"target_seat={target_seat} is not active and cannot be brought to top "
                    f"(to_move={work.to_move()}, top_frame={_env_top_frame_kind(work)!r})"
                )

        actor = int(work.to_move())
        legal = work.legal_keys_json()
        vobs_info = self.eval_vobs_perspective(work, actor, n_det=0, det_seed=det_seed)

        if canonical == "low" or len(legal) <= 1:
            logp, _ = self.eval_policy_zero_leak([work])
            probs = np.exp(logp - np.max(logp))
            probs = probs / max(float(probs.sum()), 1e-12)
            action_idx = int(np.argmax(logp))
            search_engine = "0sim_zero_leak"
            extra_meta: dict[str, Any] = {}
        elif self.encoder_version == 21:
            if hasattr(arknova_rs.MacroSearcher, "next_batch_v21"):
                # Native Rust `MacroSearcher(enc_v21=True)` with `v8_macro_online_{med,high}`!
                spec_run = dict(macro_spec)
                if time_budget_ms_override is not None:
                    spec_run["time_budget_ms"] = int(time_budget_ms_override)
                spec_run["enc_v21"] = True
                spec_run["enc_v20"] = False
                spec_run["collect_history"] = True
                sr, s_stats = run_single_macro_search(
                    work,
                    self.model,
                    spec_run,
                    device=self.device,
                    det_seed=int(det_seed),
                    num_threads=self.num_threads,
                    use_bf16=self.bf16,
                    obs_value=False,
                    use_packed_obs=False,
                )
                action_idx = int(
                    sr.get("chosen_idx", sr.get("action_idx", sr.get("best_idx", 0)))
                )
                logp, _ = self.eval_policy_zero_leak([work])
                probs = np.exp(logp - np.max(logp))
                probs = probs / max(float(probs.sum()), 1e-12)
                search_engine = "MacroSearcher_enc_v21"
                extra_meta = {
                    **{k: v for k, v in sr.items() if k in ("searched", "cands", "worlds", "elapsed_ms", "best_score")},
                    "wall_ms": float(s_stats.get("wall_ms", 0.0)),
                }
            else:
                sr = self._run_v21_cpu_oneply_budgeted(
                    work,
                    macro_spec,
                    time_budget_ms_override=time_budget_ms_override,
                )
                action_idx = int(sr["action_idx"])
                probs = np.asarray(sr["probs"], dtype=np.float64)
                search_engine = sr["search_engine"]
                extra_meta = {
                    "cands_evaluated": sr["cands_evaluated"],
                    "cand_scores": sr.get("cand_scores", {}),
                }
        else:
            # Backward-compatible v18 / v20 production MacroSearcher path!
            spec_run = dict(macro_spec)
            if time_budget_ms_override is not None:
                spec_run["time_budget_ms"] = int(time_budget_ms_override)
            # Keep `enc_v20` exact for v20 vs v18
            spec_run["enc_v20"] = self.encoder_version == 20
            spec_run["enc_v21"] = False
            spec_run["collect_history"] = self.encoder_version == 20
            sr, s_stats = run_single_macro_search(
                work,
                self.model,
                spec_run,
                device=self.device,
                det_seed=int(det_seed),
                num_threads=self.num_threads,
                use_bf16=self.bf16,
                obs_value=False,
                use_packed_obs=True,
            )
            action_idx = int(
                sr.get("chosen_idx", sr.get("action_idx", sr.get("best_idx", sr.get("action", 0))))
            )
            logp, _ = self.eval_policy_zero_leak([work])
            probs = np.exp(logp - np.max(logp))
            probs = probs / max(float(probs.sum()), 1e-12)
            search_engine = f"MacroSearcher_v{self.encoder_version}"
            extra_meta = {
                **{k: v for k, v in sr.items() if k in ("searched", "cands", "worlds", "elapsed_ms", "best_score")},
                "wall_ms": float(s_stats.get("wall_ms", 0.0)),
            }

        top_order = np.argsort(-probs)[: min(5, len(legal))]
        top_actions = [
            {"idx": int(i), "key": legal[int(i)], "prob": float(probs[int(i)])}
            for i in top_order
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "action_idx": action_idx,
            "action_key": legal[action_idx],
            "actor": actor,
            "n_legal": len(legal),
            "probs": [float(x) for x in probs],
            "top_actions": top_actions,
            "v_obs_win": float(vobs_info["v_obs_win"]),
            "v_obs_mgn": float(vobs_info["v_obs_mgn"]),
            "winrate_pct": float(vobs_info["winrate_pct"]),
            "preset_resolved": canonical,
            "encoder_version": self.encoder_version,
            "arch_preset": self.arch_preset,
            "search_engine": search_engine,
            "simultaneous_brought_to_top": brought_sim,
            "zero_v7_turbo": True,
            "elapsed_ms": elapsed_ms,
            "extra": extra_meta,
        }

    def batch_eval_history(
        self,
        seed: int,
        actions: Sequence[Any],
        *,
        map_name: str = "map0",
        seat_maps: tuple[str, str] | None = None,
        use_py_rng: bool = True,
        perspective_seat: int = 0,
        eval_plies: Sequence[int] | None = None,
        merge_effect_choices: bool = False,
    ) -> dict[str, Any]:
        """Replay a game trace and compute strictly zero-leak `V_obs` evaluations across plies."""
        env = arknova_rs.ParityEnv(
            seed=int(seed),
            use_py_rng=bool(use_py_rng),
            map_name=str(map_name),
            seat_maps=seat_maps,
            merge_effect_choices=bool(merge_effect_choices),
        )
        wanted = None if eval_plies is None else set(int(p) for p in eval_plies)
        points: list[dict[str, Any]] = []
        skipped_rt88 = 0

        def _record(ply: int) -> None:
            if wanted is not None and ply not in wanted:
                return
            ev = self.eval_vobs_perspective(env, perspective_seat, n_det=0)
            points.append(
                {
                    "ply": ply,
                    "to_move": None if env.is_over() else int(env.to_move()),
                    "is_over": bool(env.is_over()),
                    "v_obs_win": float(ev["v_obs_win"]),
                    "v_obs_mgn": float(ev["v_obs_mgn"]),
                    "winrate_pct": float(ev["winrate_pct"]),
                    "simultaneous_brought_to_top": bool(ev["simultaneous_brought_to_top"]),
                }
            )

        _record(0)
        ply = 0
        for raw_entry in actions:
            if env.is_over():
                break
            seat, key_or_idx, tag = _parse_action_entry(raw_entry)
            if tag.startswith("skip:"):
                skipped_rt88 += 1
                continue
            if tag in RT88_AUTO_SKIP_FRAMES and len(env.legal_keys_json()) <= 1:
                skipped_rt88 += 1
                continue
            if seat is not None and env.to_move() != seat:
                ok = env.bring_simultaneous_to_top(seat)
                if not ok:
                    raise ValueError(f"batch_eval_history seat mismatch at ply={ply}")
            idx = _resolve_legal_index(env, key_or_idx)
            env.step(idx)
            ply += 1
            _record(ply)

        return {
            "ok": True,
            "encoder_version": self.encoder_version,
            "arch_preset": self.arch_preset,
            "perspective_seat": int(perspective_seat),
            "total_plies": ply,
            "skipped_rt88": skipped_rt88,
            "points": points,
        }

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch `18793/18796` JSON-RPC worker ops: `ping`, `macro_choose`, `eval_vobs_perspective`, `batch_eval_history`."""
        op = str(req.get("op") or "").strip().lower()
        if op == "ping":
            return {
                "ok": True,
                "encoder_version": self.encoder_version,
                "arch_preset": self.arch_preset,
                "device": str(self.device),
                "num_threads": self.num_threads,
                "supported_presets": sorted(ONLINE_PRESET_ALIASES.keys()),
                "zero_v7_turbo": True,
                "u19_passthrough_supported": True,
                "has_macro_searcher_v21": hasattr(arknova_rs.MacroSearcher, "next_batch_v21"),
            }
        if op == "macro_choose":
            env, rstats = replay_parity_env(
                int(req.get("seed", 0)),
                map_name=str(req.get("map_name", "map0")),
                seat_maps=req.get("seat_maps"),
                use_py_rng=bool(req.get("use_py_rng", True)),
                actions=req.get("actions", ()),
                merge_effect_choices=bool(req.get("merge_effect_choices", False)),
                promo_packs=req.get("promo_packs"),
            )
            res = self.macro_choose(
                env,
                preset=str(req.get("preset", req.get("difficulty", "v8_macro_online_med"))),
                target_seat=req.get("target_seat", req.get("seat")),
                det_seed=int(req.get("det_seed", 20353000)),
                time_budget_ms_override=req.get("time_budget_ms"),
            )
            res["replay_stats"] = rstats
            return res
        if op == "eval_vobs_perspective":
            env, rstats = replay_parity_env(
                int(req.get("seed", 0)),
                map_name=str(req.get("map_name", "map0")),
                seat_maps=req.get("seat_maps"),
                use_py_rng=bool(req.get("use_py_rng", True)),
                actions=req.get("actions", ()),
                merge_effect_choices=bool(req.get("merge_effect_choices", False)),
                promo_packs=req.get("promo_packs"),
            )
            res = self.eval_vobs_perspective(
                env,
                int(req.get("perspective_seat", req.get("seat", 0))),
                n_det=int(req.get("n_det", 0)),
                det_seed=int(req.get("det_seed", 20353000)),
            )
            res["ok"] = True
            res["replay_stats"] = rstats
            return res
        if op == "batch_eval_history":
            return self.batch_eval_history(
                int(req.get("seed", 0)),
                req.get("actions", ()),
                map_name=str(req.get("map_name", "map0")),
                seat_maps=req.get("seat_maps"),
                use_py_rng=bool(req.get("use_py_rng", True)),
                perspective_seat=int(req.get("perspective_seat", req.get("seat", 0))),
                eval_plies=req.get("eval_plies"),
                merge_effect_choices=bool(req.get("merge_effect_choices", False)),
            )
        raise ValueError(f"Unsupported worker op '{op}'")
