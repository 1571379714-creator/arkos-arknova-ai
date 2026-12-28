"""Cross-platform Arkos 2.0 (4.5B + BeliefNet V1) & Arkos 1.9 Universal inference + MacroSearch engine.

Supports:
- Arkos 2.0 v4 (`M5-v4-20M`, `4.5B + CRN-RGSC`, max_seats=2, 2P Marine Draft all 25 maps)
  with calibrated zero-leak `V_obs` (`ECE=1.43%`) + `MacroSearch v4.3 + Learned BeliefNet V1 (T=0.80)`.
- Arkos 1.9 Universal 600M (max_seats=4, 2P/3P/4P x Base/Marine x Draft/NoDraft x all 25 maps)
  with calibrated zero-leak `V_obs` + `MacroSearch v4.3 / v4.3-MP`.
- Zero-leak public observation projection (`sanitize_observation`) for external bots.
- Both stateful session management and stateless incremental history replay.
- Auto CUDA (NVIDIA / ROCm) or CPU device selection with zero hardcoded local paths.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Optional, Sequence
import uuid

import numpy as np
import torch

from .models import REPO_ROOT, ensure_model, resolve_model_path

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
_INT_KEYS = frozenset({
    "context",
    "sets",
    "option_words",
    "option_cards",
    "option_slots",
    "option_cell_ids",
    "counts",
    "owner",
    "maps_bid",
    "priv_sets",
})

_V43_COMMON: dict[str, Any] = {
    "kind": "macro",
    "v18_housing": True,
    "privileged": True,
    "max_cands": 4,
    "opening_max_cands": 6,
    "endgame_vp_thresh": -22,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.70,
    "opp_pikl_eta": 6.0,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 0,
    "me_next_p_thresh": 0.80,
    "me_max_w": 0.75,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_t_thresh": 1.9,
    "terminal_anchor_mode": 0,
    "soft_term_anchor_turns": 2,
    "dynamic_score_center": True,
    "score_center_scale": 20.0,
    "use_public_info_v2": True,
    "use_packed_obs": True,
    "top_two_racing": False,
    "force_expand_all_upgrades": False,
}

SEARCH_PRESETS: dict[str, dict[str, Any]] = {
    "medium": {
        **_V43_COMMON,
        "num_worlds": 8,
        "opening_worlds": 10,
        "endgame_worlds": 12,
        "horizon_turns": 12,
        "opening_horizon_turns": 12,
        "max_rollout_steps": 220,
        "halving_first_worlds": 4,
        "verify_extra_worlds": 4,
        "verify_stage3_worlds": 0,
    },
    "high": {
        **_V43_COMMON,
        "num_worlds": 12,
        "opening_worlds": 16,
        "endgame_worlds": 16,
        "horizon_turns": 16,
        "opening_horizon_turns": 14,
        "max_rollout_steps": 260,
        "halving_first_worlds": 6,
        "verify_extra_worlds": 8,
        "verify_stage3_worlds": 8,
    },
    "max": {
        **_V43_COMMON,
        "num_worlds": 24,
        "opening_worlds": 48,
        "endgame_worlds": 48,
        "horizon_turns": 16,
        "opening_horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_max_cands": 14,
        "expand_turn_macros": 3,
        "me_next_cands": 2,
        "halving_first_worlds": 0,
        "verify_extra_worlds": 40,
        "verify_stage3_worlds": 0,
    },
    "ultra": {
        **_V43_COMMON,
        "num_worlds": 24,
        "opening_worlds": 48,
        "endgame_worlds": 48,
        "horizon_turns": 16,
        "opening_horizon_turns": 16,
        "max_rollout_steps": 300,
        "max_cands": 8,
        "opening_max_cands": 14,
        "expand_turn_macros": 3,
        "me_next_cands": 2,
        "halving_first_worlds": 0,
        "verify_extra_worlds": 40,
        "verify_stage3_worlds": 64,
    },
}

PRESET_ALIASES: dict[str, str] = {
    "low": "low",
    "fast": "low",
    "greedy": "low",
    "0sim": "low",
    "none": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "max": "max",
    "studentt": "max",
    "ultra": "ultra",
    "deep": "ultra",
    "gen4": "ultra",
    "v43": "ultra",
}


def normalize_map_name(name: str) -> str:
    """Accept both canonical names (`map0`, `plana`, `plan1a`..`plan14`, `plant1`) and friendly `map*` aliases."""
    s = str(name or "map0").strip().lower().replace("-", "").replace("_", "")
    if s in ("0", "map0", "plan0"):
        return "map0"
    if s in ("a", "mapa", "plana"):
        return "plana"
    if s in ("t1", "mapt1", "plant1"):
        return "plant1"
    if s.startswith("map") and len(s) > 3:
        return "plan" + s[3:]
    return s


def normalize_action_key(key: Any) -> str:
    """Canonicalize an Arkos semantic JSON action key string."""
    if isinstance(key, str):
        return json.dumps(json.loads(key), separators=(",", ":"), ensure_ascii=False)
    return json.dumps(key, separators=(",", ":"), ensure_ascii=False)


def _softmax(logits: np.ndarray) -> list[float]:
    if logits.size == 0:
        return []
    m = float(np.max(logits))
    exps = np.exp(logits.astype(np.float64) - m)
    z = float(np.sum(exps)) or 1.0
    return [float(x / z) for x in exps]


def _blend_leaf_value(vw: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    return 0.85 * vw.float().clamp(-1.0, 1.0) + 0.15 * torch.tanh(vm.float() / 20.0)


def sanitize_observation(snapshot: dict[str, Any], viewer_seat: int) -> dict[str, Any]:
    """Strip all hidden opponent/deck information so external bots receive a strict zero-leak view."""
    obs = copy.deepcopy(snapshot)
    for hidden_list_key, count_key in (
        ("deck", "deck_size"),
        ("final_deck", "final_deck_size"),
        ("final_discard", "final_discard_size"),
        ("base_project_deck", "base_project_deck_size"),
    ):
        val = obs.pop(hidden_list_key, None)
        if isinstance(val, list):
            obs[count_key] = len(val)

    ad = obs.get("action_draft")
    if isinstance(ad, dict) and isinstance(ad.get("packets"), list):
        packets = ad["packets"]
        ad["packets"] = [
            pkt if i == viewer_seat else {"hidden_count": len(pkt) if isinstance(pkt, list) else 0}
            for i, pkt in enumerate(packets)
        ]

    players = obs.get("players")
    if isinstance(players, list):
        for pl in players:
            if not isinstance(pl, dict):
                continue
            idx = int(pl.get("idx", -1))
            if idx != viewer_seat:
                hand = pl.pop("hand", None)
                pl["hand_size"] = len(hand) if isinstance(hand, list) else 0
                fc = pl.pop("final_cards", None)
                pl["final_cards_count"] = len(fc) if isinstance(fc, list) else 0
                sc = pl.pop("stored_cards", None)
                if isinstance(sc, list):
                    pl["stored_cards_count"] = len(sc)
    obs["viewer_seat"] = int(viewer_seat)
    return obs


_V20_BELIEF_FLAGS: dict[str, Any] = {
    "use_learned_belief": True,
    "belief_final_temp": 0.80,
    "belief_final_min_turn": 10,
    "belief_hand_mode": "off",
    "belief_hand_beta": 0.0,
    "s2_adaptive_worlds": False,
}


def _detect_engine_family(model_or_path: str, ckpt_path: Path) -> str:
    _, spec = resolve_model_path(model_or_path)
    if spec is not None:
        return spec.engine_family
    low = ckpt_path.name.lower()
    if any(tok in low for tok in ("2.0", "20_", "45b", "multihead", "1500m", "2400m")):
        return "v20"
    return "v19"


def _locate_rs_paths(
    *,
    engine_family: str = "v20",
    rs_pkg_dir: Optional[str] = None,
    rs_repo_dir: Optional[str] = None,
) -> tuple[Path, Path]:
    """Locate the compiled arknova_rs PyO3 extension and matching Python PPO/Search module."""
    candidate_repos: list[Path] = []
    if rs_repo_dir:
        candidate_repos.append(Path(rs_repo_dir))
    if engine_family == "v20":
        for env_k in ("ARKOS_RS_V20_REPO", "ARKNOVA_RS_V20_ROOT", "ARKOS_RS_REPO"):
            if os.environ.get(env_k):
                candidate_repos.append(Path(os.environ[env_k]))
        candidate_repos.extend([REPO_ROOT / "arknova-rs"])
    else:
        for env_k in ("ARKOS_RS_V19_REPO", "ARKNOVA_RS_U19_V43_ROOT", "ARKOS_RS_REPO"):
            if os.environ.get(env_k):
                candidate_repos.append(Path(os.environ[env_k]))
        candidate_repos.extend([
            REPO_ROOT / "macro-search" / "v43-mp",
            REPO_ROOT / "arknova-rs-u19",
        ])

    chosen_repo: Optional[Path] = None
    for r in candidate_repos:
        if (r / "python" / "ppo" / "model_ppo.py").is_file():
            chosen_repo = r.resolve()
            break
    if chosen_repo is None:
        raise FileNotFoundError(
            f"Could not locate python/ppo/model_ppo.py for engine_family='{engine_family}'. "
            f"Set ARKOS_RS_V20_REPO (for 2.0) or ARKOS_RS_V19_REPO (for 1.9)."
        )

    candidate_pkgs: list[Path] = []
    if rs_pkg_dir:
        candidate_pkgs.append(Path(rs_pkg_dir))
    if engine_family == "v20":
        for env_k in ("ARKOS_RS_V20_PKG", "ARKNOVA_RS_V20_PKG", "ARKOS_RS_PKG"):
            if os.environ.get(env_k):
                candidate_pkgs.append(Path(os.environ[env_k]))
        candidate_pkgs.extend([
            chosen_repo / "py_ext",
            chosen_repo / "pylibs",
            chosen_repo / "py_pkg",
            chosen_repo / "target" / "release",
        ])
        default_pkg = chosen_repo / "py_ext"
    else:
        for env_k in ("ARKOS_RS_V19_PKG", "ARKNOVA_RS_U19_V43_PKG", "ARKOS_RS_PKG"):
            if os.environ.get(env_k):
                candidate_pkgs.append(Path(os.environ[env_k]))
        candidate_pkgs.extend([
            chosen_repo / "pylibs",
            chosen_repo / "py_pkg",
            chosen_repo / "target" / "release",
            REPO_ROOT / "macro-search" / "v43-mp" / "pylibs",
            REPO_ROOT / "macro-search" / "v43-mp" / "py_pkg",
        ])
        default_pkg = chosen_repo / "pylibs"

    chosen_pkg = default_pkg
    for p in candidate_pkgs:
        if p.is_dir() and any(p.glob("arknova_rs*")):
            chosen_pkg = p.resolve()
            break
    return chosen_repo, chosen_pkg


@dataclass
class GameSession:
    session_id: str
    seed: int
    n_players: int
    ruleset: str
    marine_draft: bool
    peaceful: bool
    seat_maps: tuple[str, ...]
    promo_packs: tuple[str, ...]
    env: Any
    history_keys: list[str] = field(default_factory=list)


class ArkosEngine:
    """Thread-safe cross-platform Arkos 2.0 (4.5B + BeliefNet V1) & Arkos 1.9 Universal engine."""

    def __init__(
        self,
        model: str = "2.0",
        *,
        device: str = "auto",
        threads: int = 4,
        models_dir: Optional[Path] = None,
        auto_download: bool = True,
        rs_pkg_dir: Optional[str] = None,
        rs_repo_dir: Optional[str] = None,
        default_preset: str = "high",
        disable_belief: bool = True,
        enable_belief: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.model_name = str(model)
        self.default_preset = PRESET_ALIASES.get(default_preset.lower(), "high")
        self.threads = max(1, int(threads))

        ckpt_path = ensure_model(model, models_dir=models_dir, auto_download=auto_download)
        self.checkpoint_path = ckpt_path
        self.engine_family = _detect_engine_family(model, ckpt_path)

        rs_repo, rs_pkg = _locate_rs_paths(
            engine_family=self.engine_family,
            rs_pkg_dir=rs_pkg_dir,
            rs_repo_dir=rs_repo_dir,
        )
        self.rs_repo = rs_repo
        self.rs_pkg = rs_pkg

        if self.engine_family == "v20":
            os.environ["ARKOS_RS_V20_PKG"] = str(rs_pkg)
            os.environ.setdefault("ARKNOVA_RS_ROOT", str(rs_repo))
        os.environ.setdefault("ARKNOVA_ORACLE_ROOT", str((REPO_ROOT / "oracle" / "python-marine-draft").resolve()))

        # Ensure matching sys.path precedence for this engine family
        for p in (str(rs_repo), str(rs_pkg)):
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)

        # Check if a conflicting arknova_rs binary from the other family is already imported
        loaded_mod = sys.modules.get("arknova_rs")
        if loaded_mod is not None:
            loaded_file = Path(getattr(loaded_mod, "__file__", "") or "").resolve()
            if loaded_file.parent != rs_pkg.resolve():
                raise RuntimeError(
                    f"Cannot load engine_family='{self.engine_family}' in the same Python process as an "
                    f"already-loaded `arknova_rs` from {loaded_file.parent} (expected {rs_pkg}). "
                    f"Use separate processes or `StdioArkosBot` (`python -m arkos_bot_api.server --stdio`) "
                    f"when running Arkos 2.0 and Arkos 1.9 Universal side by side."
                )

        try:
            import arknova_rs  # type: ignore
        except ImportError as exc:
            build_dir = REPO_ROOT / ("arknova-rs" if self.engine_family == "v20" else "macro-search/v43-mp")
            sub = "py_ext" if self.engine_family == "v20" else "pylibs"
            env_hint = "ARKOS_RS_V20_PKG" if self.engine_family == "v20" else "ARKOS_RS_V19_PKG"
            raise ImportError(
                f"Failed to import compiled Rust module `arknova_rs` for '{self.engine_family}' (searched {rs_pkg}).\n"
                f"Build it once with:\n"
                f"  cd {build_dir}\n"
                f"  cargo build --release -p arknova-py\n"
                f"  mkdir -p {sub} && cp target/release/libarknova_rs.so {sub}/arknova_rs.so\n"
                f"Or set {env_hint}=/path/to/dir-containing-arknova_rs.so"
            ) from exc

        from python.ppo import model_ppo  # type: ignore
        from python.ppo.buffers import PinnedStagingBuffer  # type: ignore

        self._arknova_rs = arknova_rs
        self._model_ppo = model_ppo

        if device == "auto":
            resolved_dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_dev = str(device).lower()
            if resolved_dev == "cuda" and not torch.cuda.is_available():
                resolved_dev = "cpu"
        self.device = torch.device(resolved_dev)
        self.is_cuda = self.device.type == "cuda"
        self.use_bf16 = bool(self.is_cuda and torch.cuda.is_bf16_supported())
        if not self.is_cuda:
            torch.set_num_threads(max(1, min(self.threads, os.cpu_count() or 4)))

        if self.is_cuda and hasattr(model_ppo, "configure_rocm_sdpa"):
            try:
                model_ppo.configure_rocm_sdpa()
            except Exception:
                pass

        self.net, self._ckpt_meta = model_ppo.load_ppo_checkpoint(
            str(ckpt_path), self.device, use_ema=True
        )
        self.net.eval()
        if hasattr(self.net, "fixed_board_id") and getattr(self.net, "fixed_board_id") is not None:
            self.net.fixed_board_id = None

        self.encoder_version = int(getattr(self.net, "encoder_version", 18))
        self.max_seats = int(getattr(self.net, "max_seats", 2 if self.engine_family == "v20" else 4))
        self.assume_full_seats = bool(getattr(self.net, "assume_full_seats", self.max_seats == 2))
        self.has_obs_value = bool(
            getattr(self.net, "use_obs_value", False) and getattr(self.net, "obs_value_trunk", None) is not None
        )
        self.has_obs_belief = bool(
            self.engine_family == "v20"
            and getattr(self.net, "use_obs_belief", False)
            and (bool(enable_belief) or (not disable_belief))
        )
        self.has_macro_search = hasattr(arknova_rs, "MacroSearcher")
        self.use_packed = bool(self.has_macro_search and hasattr(arknova_rs.MacroSearcher, "next_batch_into"))
        self.max_batch_size = 2048 if self.is_cuda else 512

        self._staging_buf = (
            PinnedStagingBuffer(
                self.max_batch_size,
                encoder_version=self.encoder_version,
                max_seats=self.max_seats,
                privileged=True,
                option_cap=max(65536, self.max_batch_size * 64),
                pin_memory=self.is_cuda,
            )
            if self.use_packed
            else None
        )

        # Arkos 2.0 (v20) MacroSearch v4.3 + Learned BeliefNet V1 + optional CUDA/HIP Graph wiring
        self._cg_runner: Any = None
        self._v20_presets: dict[str, dict[str, Any]] = {}
        self._v20_forward_pol: Any = None
        self._v20_vobs_fn: Any = None
        self._v20_run_macro: Any = None
        if self.engine_family == "v20":
            from python.search.cuda_graph_policy import CudaGraphPolicyRunner  # type: ignore
            from python.search.run_macro_v5 import (  # type: ignore
                INTERACTIVE_TIME_BUDGET_MS,
                TITAN_BUDGET,
                V43_ALGO_FLAGS,
                V43_E0_BASE,
                V5_LIGHT_BASE,
                _forward_unpacked_policy_only,
                estimate_root_vobs_winrate,
                run_single_macro_search,
            )

            self._v20_forward_pol = _forward_unpacked_policy_only
            self._v20_vobs_fn = estimate_root_vobs_winrate
            self._v20_run_macro = run_single_macro_search
            belief_cfg = (
                dict(_V20_BELIEF_FLAGS)
                if self.has_obs_belief
                else {
                    "use_learned_belief": False,
                    "belief_final_temp": 0.0,
                    "belief_final_min_turn": 6,
                    "belief_hand_beta": 0.0,
                    "s2_adaptive_worlds": False,
                }
            )
            self._v20_presets = {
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
                    "time_budget_ms": INTERACTIVE_TIME_BUDGET_MS if self.is_cuda else 0,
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
            if self.is_cuda:
                try:
                    self._cg_runner = CudaGraphPolicyRunner(
                        self.net,
                        use_bf16=self.use_bf16,
                        allow_rocm=True,
                        capture_value_graph=True,
                    )
                except Exception:
                    self._cg_runner = None

        self._pol_keys = tuple(model_ppo.UNPACKED_POL_KEYS)
        self._val_world_keys = tuple(
            k
            for k in (tuple(model_ppo.UNPACKED_POL_KEYS) + tuple(model_ppo.PRIV_KEYS))
            if not k.startswith("option_") and k not in ("counts", "owner")
        )
        self._val_obs_keys = tuple(
            k for k in model_ppo.UNPACKED_POL_KEYS if not k.startswith("option_") and k not in ("counts", "owner")
        )
        self._empty_f32 = np.zeros(0, dtype=np.float32)

        self._sessions: dict[str, GameSession] = {}
        self._history_cache: OrderedDict[str, tuple[tuple[Any, ...], list[str], Any]] = OrderedDict()
        self._history_cache_max = 16

    def info(self) -> dict[str, Any]:
        return {
            "ok": True,
            "model": self.model_name,
            "engine_family": self.engine_family,
            "checkpoint": str(self.checkpoint_path.name),
            "device": str(self.device),
            "encoder_version": self.encoder_version,
            "max_seats": self.max_seats,
            "assume_full_seats": self.assume_full_seats,
            "has_obs_value": self.has_obs_value,
            "has_learned_belief": self.has_obs_belief,
            "has_macro_search": self.has_macro_search,
            "packed_obs": self.use_packed,
            "default_preset": self.default_preset,
            "presets": ["low", "medium", "high", "max", "ultra"],
        }

    def _make_env(
        self,
        *,
        seed: int,
        n_players: int,
        ruleset: str,
        marine_draft: bool,
        peaceful: bool,
        seat_maps: Sequence[str],
        promo_packs: Sequence[str],
    ) -> Any:
        if n_players > self.max_seats:
            raise ValueError(
                f"Model '{self.model_name}' supports max_seats={self.max_seats}, got n_players={n_players}. "
                f"Use model='1.9-universal' for 3P/4P games."
            )
        sm = [normalize_map_name(m) for m in seat_maps]
        if len(sm) != n_players:
            sm = [sm[0] if sm else "map0"] * n_players
        promo_list = sorted({str(p).strip().lower() for p in promo_packs if str(p).strip()})

        if self.engine_family == "v20":
            if int(n_players) != 2 or str(ruleset).lower() != "marine" or (not bool(marine_draft)) or bool(peaceful):
                raise ValueError(
                    f"Arkos 2.0 ('{self.model_name}') is specialized for 2P Marine Worlds Action Draft (non-peaceful, all 25 maps). "
                    f"For 3P/4P, Base game, non-draft, or peaceful modes, use model='1.9-universal'."
                )
            try:
                return self._arknova_rs.ParityEnv(
                    seed=int(seed),
                    use_py_rng=True,
                    map_name=sm[0],
                    seat_maps=(sm[0], sm[1]),
                    promo_packs=promo_list,
                )
            except TypeError:
                return self._arknova_rs.ParityEnv(
                    seed=int(seed),
                    use_py_rng=True,
                    map_name=sm[0],
                    seat_maps=(sm[0], sm[1]),
                )

        promo_spec = ",".join(promo_list) or "none"
        return self._arknova_rs.ParityEnv(
            seed=int(seed),
            use_py_rng=True,
            map_name=sm[0],
            seat_maps=sm,
            n_players=int(n_players),
            ruleset=str(ruleset),
            marine_draft=bool(marine_draft),
            peaceful=bool(peaceful),
            promo_packs=promo_spec,
        )

    def _to_tensors(self, batch: dict[str, Any], keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
        tb: dict[str, torch.Tensor] = {}
        counts = batch.get("counts")
        n = int(len(counts)) if counts is not None else 0
        for k in keys:
            if k == "owner" and k not in batch and counts is not None:
                arr = np.repeat(np.arange(n, dtype=np.int64), counts)
            elif k in batch and batch[k] is not None:
                arr = np.ascontiguousarray(batch[k])
            else:
                continue
            t = torch.from_numpy(arr)
            if k != "maps_dyn":
                t = t.to(torch.int64 if k in _INT_KEYS else torch.float32)
            if self.is_cuda:
                t = t.pin_memory().to(self.device, non_blocking=True)
            tb[k] = t
        return tb

    def _forward_unpacked_policy_only(self, batch: dict[str, Any], pk: int) -> np.ndarray:
        tb = self._to_tensors(batch, self._pol_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logp, _, _ = self.net.forward_act(tb, pack_len=pk, need_value=False)
        return np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_unpacked_value_only(self, batch: dict[str, Any], pk: int, *, obs_only: bool) -> np.ndarray:
        use_obs = bool(obs_only and self.has_obs_value)
        tb = self._to_tensors(batch, self._val_obs_keys if use_obs else self._val_world_keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            vw, vm = self.net.forward_value(tb, pack_len=pk, obs_only=use_obs)
            out = vw.float().clamp(-1.0, 1.0) if use_obs else _blend_leaf_value(vw, vm)
        return np.ascontiguousarray(out.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_unpacked_policy_value(
        self, batch: dict[str, Any], pk: int, *, obs_only: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        use_obs = bool(obs_only and self.has_obs_value)
        keys = self._pol_keys if use_obs else (self._pol_keys + tuple(self._model_ppo.PRIV_KEYS))
        tb = self._to_tensors(batch, keys)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            if use_obs:
                cards, card_tok, inputs, actor_cells, p_opt_slots = self.net._encode_state(tb, pack_len=pk)
                pol_s = self.net.policy_trunk(inputs)
                logp, _, _ = self.net._score_options(
                    tb, cards, card_tok, pol_s, actor_cells, p_opt_slots, return_entropy=False
                )
                o_state = self.net.obs_value_trunk(inputs)
                vw, _ = self.net.value_from_logits(
                    self.net.obs_val_head(o_state), self.net.obs_mgn_head(o_state), batch=tb
                )
                val_t = vw.float().clamp(-1.0, 1.0)
            else:
                logp, vw, vm = self.net.forward_act(tb, pack_len=pk, need_value=True)
                val_t = _blend_leaf_value(vw, vm)
        return (
            np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(val_t.reshape(-1).cpu().numpy(), dtype=np.float32),
        )

    def _forward_packed_policy_only(self, n: int, m: int, pk: int) -> np.ndarray:
        assert self._staging_buf is not None
        tb = self._staging_buf.to_gpu(self.device, n=n, m=m, pack_len=pk, include_priv=False, include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logp, _, _ = self.net.forward_act(tb, pack_len=pk, need_value=False)
        return np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_packed_value_only(self, n: int, pk: int, *, obs_only: bool = False) -> np.ndarray:
        assert self._staging_buf is not None
        use_obs = bool(obs_only and self.has_obs_value)
        tb = self._staging_buf.to_gpu(self.device, n=n, m=0, pack_len=pk, include_priv=(not use_obs), include_options=False)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            vw, vm = self.net.forward_value(tb, pack_len=pk, obs_only=use_obs)
            out = vw.float().clamp(-1.0, 1.0) if use_obs else _blend_leaf_value(vw, vm)
        return np.ascontiguousarray(out.reshape(-1).cpu().numpy(), dtype=np.float32)

    def _forward_packed_policy_value(
        self, n: int, m: int, pk: int, *, obs_only: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._staging_buf is not None
        use_obs = bool(obs_only and self.has_obs_value)
        tb = self._staging_buf.to_gpu(self.device, n=n, m=m, pack_len=pk, include_priv=(not use_obs), include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logp, vw, vm = self.net.forward_act(tb, pack_len=pk, need_value=True)
            out = vw.float().clamp(-1.0, 1.0) if use_obs else _blend_leaf_value(vw, vm)
        return (
            np.ascontiguousarray(logp.float().reshape(-1).cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(out.reshape(-1).cpu().numpy(), dtype=np.float32),
        )

    def _root_obs_value(self, env: Any, det_seed: int = 20261216) -> float:
        if self.has_obs_value:
            vb = env.encode_v17(
                privileged=False,
                max_seats=self.max_seats,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            vpk = int(vb.pop("pack_len"))
            return float(self._forward_unpacked_value_only(vb, vpk, obs_only=True)[0])
        det_env = env.determinize(int(env.to_move()), int(det_seed) & 0xFFFFFFFFFFFFFFFF)
        vb = det_env.encode_v17(
            privileged=True,
            max_seats=self.max_seats,
            compact_option_cells=True,
            omit_option_effects=True,
            v18_housing=True,
        )
        vpk = int(vb.pop("pack_len"))
        return float(self._forward_unpacked_value_only(vb, vpk, obs_only=False)[0])

    def _build_search_spec(self, preset: str, n_players: int) -> dict[str, Any]:
        spec = dict(SEARCH_PRESETS[preset])
        spec["max_seats"] = self.max_seats
        spec["use_packed_obs"] = bool(self.use_packed)
        if int(n_players) >= 3:
            spec["opp_reply_cands"] = 0
            spec["opp_pikl_eta"] = 0.0
            spec["me_next_cands"] = 0
        return spec

    def _choose_on_env_locked(
        self,
        env: Any,
        *,
        preset: Optional[str] = None,
        det_seed: Optional[int] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        if env.is_over():
            return {"ok": True, "is_over": True, "chosen_key": None, "scores": list(env.scores())}

        raw_preset = (preset or self.default_preset).strip().lower()
        resolved_preset = PRESET_ALIASES.get(raw_preset, "high")
        if resolved_preset != "low" and not self.has_macro_search:
            resolved_preset = "low"

        legal_keys = [normalize_action_key(k) for k in env.legal_keys_json()]
        if not legal_keys:
            raise RuntimeError("No legal actions available in non-terminal state.")

        actor = int(env.to_move())
        ds = int(det_seed if det_seed is not None else 20261216) & 0xFFFFFFFFFFFFFFFF
        belief_queried = False
        if self.engine_family == "v20":
            if resolved_preset == "low" or len(legal_keys) == 1:
                pb = env.encode_v17(
                    privileged=False,
                    max_seats=2,
                    compact_option_cells=True,
                    omit_option_effects=True,
                    v18_housing=True,
                )
                ppk = int(pb["pack_len"])
                logits = self._v20_forward_pol(self.net, pb, ppk, self.device, use_bf16=self.use_bf16)
                probs = _softmax(logits)
                if self.has_obs_value:
                    vo = self._v20_vobs_fn(
                        self.net,
                        pb,
                        self.device,
                        use_bf16=self.use_bf16,
                        include_uncertainty=self.has_obs_belief,
                    )
                    val = float(vo["v_win_mean"])
                else:
                    val = self._root_obs_value(env, det_seed=ds)
                best_idx = max(range(len(probs)), key=probs.__getitem__) if probs else 0
                chosen_key = legal_keys[best_idx]
                searched = False
                verified = False
            else:
                spec = self._v20_presets[resolved_preset]
                res, _stats = self._v20_run_macro(
                    env,
                    self.net,
                    spec,
                    self.device,
                    det_seed=ds,
                    num_threads=self.threads,
                    max_batch_size=self.max_batch_size,
                    obs_value=False,
                    use_bf16=self.use_bf16,
                    use_packed_obs=True,
                    cg_runner=self._cg_runner,
                    buf=self._staging_buf,
                )
                probs = [float(x) for x in res["root_probs"]]
                chosen_key = normalize_action_key(str(res["chosen_key_json"]))
                best_idx = legal_keys.index(chosen_key)
                if self.has_obs_value:
                    vo = self._v20_vobs_fn(
                        self.net,
                        env,
                        self.device,
                        use_bf16=self.use_bf16,
                        include_uncertainty=self.has_obs_belief,
                    )
                    val = float(vo["v_win_mean"])
                else:
                    best_sc = res.get("best_score")
                    val = float(best_sc) if best_sc is not None else 0.0
                searched = bool(res.get("searched", False))
                verified = bool(res.get("verified", False))
                belief_queried = bool(res.get("root_belief_queried", False))
        elif resolved_preset == "low" or len(legal_keys) == 1:
            pb = env.encode_v17(
                privileged=False,
                max_seats=self.max_seats,
                compact_option_cells=True,
                omit_option_effects=True,
                v18_housing=True,
            )
            ppk = int(pb.pop("pack_len"))
            if self.has_obs_value:
                logits, vals = self._forward_unpacked_policy_value(pb, ppk, obs_only=True)
                val = float(vals[0]) if vals.size else 0.0
            else:
                logits = self._forward_unpacked_policy_only(pb, ppk)
                val = self._root_obs_value(env, det_seed=ds)
            probs = _softmax(logits)
            best_idx = max(range(len(probs)), key=probs.__getitem__) if probs else 0
            chosen_key = legal_keys[best_idx]
            searched = False
            verified = False
        else:
            n_players = int(env.n_players())
            spec = self._build_search_spec(resolved_preset, n_players)
            searcher = self._arknova_rs.MacroSearcher(
                env,
                spec,
                det_seed=ds,
                num_threads=self.threads,
                max_batch_size=self.max_batch_size,
            )
            if self.use_packed and self._staging_buf is not None:
                while not searcher.is_done():
                    while True:
                        try:
                            nxt_p = searcher.next_batch_into(self._staging_buf.rust_dict)
                            break
                        except BufferError as exc:
                            msg = str(exc)
                            if "option buffer overflow" not in msg and "M=" not in msg:
                                raise
                            m_match = _OPT_OVERFLOW_RE.search(msg)
                            needed = int(m_match.group(1)) if m_match else (self._staging_buf.option_cap * 2)
                            self._staging_buf.ensure_option_cap(needed)
                    if nxt_p is None:
                        break
                    bkind, bs, tot_opts, pk, _priv_flag = nxt_p
                    if bkind == "policy":
                        l_np = self._forward_packed_policy_only(bs, tot_opts, pk)
                        v_np = self._empty_f32
                    elif bkind == "value":
                        l_np = self._empty_f32
                        v_np = self._forward_packed_value_only(bs, pk, obs_only=False)
                    else:
                        l_np, v_np = self._forward_packed_policy_value(bs, tot_opts, pk, obs_only=False)
                    searcher.submit_evals(l_np, v_np)
            else:
                while not searcher.is_done():
                    nxt = searcher.next_batch()
                    if nxt is None:
                        break
                    bkind, batch = nxt
                    pk = int(batch.pop("pack_len"))
                    if bkind == "policy":
                        l_np = self._forward_unpacked_policy_only(batch, pk)
                        v_np = self._empty_f32
                    elif bkind == "value":
                        l_np = self._empty_f32
                        v_np = self._forward_unpacked_value_only(batch, pk, obs_only=False)
                    else:
                        l_np, v_np = self._forward_unpacked_policy_value(batch, pk, obs_only=False)
                    searcher.submit_evals(l_np, v_np)
            res = searcher.result()
            probs = [float(x) for x in res["root_probs"]]
            chosen_key = normalize_action_key(str(res["chosen_key_json"]))
            best_idx = legal_keys.index(chosen_key)
            best_sc = res.get("best_score")
            val = float(best_sc) if best_sc is not None else self._root_obs_value(env)
            searched = bool(res["searched"])
            verified = bool(res["verified"])

        order = sorted(range(len(legal_keys)), key=lambda i: probs[i], reverse=True)
        top_candidates = [
            {"idx": i, "key": legal_keys[i], "prob": round(probs[i], 5)}
            for i in order[: max(1, int(top_k))]
        ]
        return {
            "ok": True,
            "is_over": False,
            "actor": actor,
            "frame": str(env.top_frame_kind()),
            "preset": resolved_preset,
            "chosen_idx": int(best_idx),
            "chosen_key": chosen_key,
            "val": round(val, 5),
            "searched": searched,
            "verified": verified,
            "belief_queried": belief_queried,
            "top_candidates": top_candidates,
            "num_legal": len(legal_keys),
        }

    # -------- Stateful session API --------

    def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        seed: int = 20261216,
        n_players: int = 2,
        ruleset: str = "marine",
        marine_draft: bool = True,
        peaceful: bool = False,
        seat_maps: Sequence[str] = ("map0", "map0"),
        promo_packs: Sequence[str] = (),
    ) -> dict[str, Any]:
        with self._lock:
            sid = session_id or uuid.uuid4().hex[:12]
            raw_sm = seat_maps if len(seat_maps) == n_players else (seat_maps[0] if seat_maps else "map0",) * n_players
            sm = tuple(normalize_map_name(m) for m in raw_sm)
            pp = tuple(str(p) for p in promo_packs)
            env = self._make_env(
                seed=seed,
                n_players=n_players,
                ruleset=ruleset,
                marine_draft=marine_draft,
                peaceful=peaceful,
                seat_maps=sm,
                promo_packs=pp,
            )
            sess = GameSession(
                session_id=sid,
                seed=int(seed),
                n_players=int(n_players),
                ruleset=str(ruleset),
                marine_draft=bool(marine_draft),
                peaceful=bool(peaceful),
                seat_maps=sm,
                promo_packs=pp,
                env=env,
            )
            self._sessions[sid] = sess
            return self._session_view_locked(sess, viewer_seat=int(env.to_move()))

    def _get_session_locked(self, session_id: str) -> GameSession:
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return sess

    def _session_view_locked(
        self, sess: GameSession, *, viewer_seat: Optional[int] = None, include_snapshot: bool = True
    ) -> dict[str, Any]:
        env = sess.env
        is_over = bool(env.is_over())
        actor = -1 if is_over else int(env.to_move())
        vs = actor if (viewer_seat is None and actor >= 0) else (0 if viewer_seat is None else int(viewer_seat))
        legal_keys = [] if is_over else [normalize_action_key(k) for k in env.legal_keys_json()]
        out: dict[str, Any] = {
            "ok": True,
            "session_id": sess.session_id,
            "seed": sess.seed,
            "n_players": sess.n_players,
            "ruleset": sess.ruleset,
            "marine_draft": sess.marine_draft,
            "peaceful": sess.peaceful,
            "seat_maps": list(sess.seat_maps),
            "step_count": len(sess.history_keys),
            "is_over": is_over,
            "actor": actor,
            "frame": "" if is_over else str(env.top_frame_kind()),
            "legal_actions": legal_keys,
        }
        if is_over:
            out["scores"] = [int(x) for x in env.scores()]
            out["winners"] = [int(x) for x in env.winners()]
        if include_snapshot:
            snap = json.loads(env.snapshot_json())
            out["observation"] = sanitize_observation(snap, viewer_seat=vs)
        return out

    def get_state(
        self, session_id: str, *, viewer_seat: Optional[int] = None, include_snapshot: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            sess = self._get_session_locked(session_id)
            return self._session_view_locked(sess, viewer_seat=viewer_seat, include_snapshot=include_snapshot)

    def step(self, session_id: str, action_key: Any, *, include_snapshot: bool = False) -> dict[str, Any]:
        with self._lock:
            sess = self._get_session_locked(session_id)
            norm = normalize_action_key(action_key)
            sess.env.step_by_key_json(norm)
            sess.history_keys.append(norm)
            return self._session_view_locked(sess, include_snapshot=include_snapshot)

    def choose_action(
        self,
        session_id: str,
        *,
        preset: Optional[str] = None,
        det_seed: Optional[int] = None,
        apply: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        with self._lock:
            sess = self._get_session_locked(session_id)
            ds = det_seed
            if ds is None:
                ds = (20261216 ^ ((sess.seed * 131 + len(sess.history_keys)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            res = self._choose_on_env_locked(sess.env, preset=preset, det_seed=ds, top_k=top_k)
            res["session_id"] = sess.session_id
            if apply and res.get("chosen_key") is not None and not res.get("is_over"):
                sess.env.step_by_key_json(res["chosen_key"])
                sess.history_keys.append(res["chosen_key"])
                res["applied"] = True
                res["next_is_over"] = bool(sess.env.is_over())
                res["next_actor"] = -1 if res["next_is_over"] else int(sess.env.to_move())
                if res["next_is_over"]:
                    res["scores"] = [int(x) for x in sess.env.scores()]
                    res["winners"] = [int(x) for x in sess.env.winners()]
            else:
                res["applied"] = False
            return res

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    # -------- Stateless incremental history API --------

    def act_from_history(
        self,
        *,
        game_id: str = "default",
        seed: int = 20261216,
        n_players: int = 2,
        ruleset: str = "marine",
        marine_draft: bool = True,
        peaceful: bool = False,
        seat_maps: Sequence[str] = ("map0", "map0"),
        promo_packs: Sequence[str] = (),
        history_keys: Sequence[Any] = (),
        preset: Optional[str] = None,
        det_seed: Optional[int] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        with self._lock:
            sm = tuple(str(m) for m in (seat_maps if len(seat_maps) == n_players else (seat_maps[0] if seat_maps else "map0",) * n_players))
            promo_spec = ",".join(sorted({str(p).strip().lower() for p in promo_packs if str(p).strip()})) or "none"
            cfg_key = (int(seed), int(n_players), str(ruleset), bool(marine_draft), bool(peaceful), sm, promo_spec)
            norm_hist = [normalize_action_key(k) for k in history_keys]

            entry = self._history_cache.get(game_id)
            env = None
            synced: list[str] = []
            if entry is not None:
                prev_cfg, prev_hist, prev_env = entry
                if prev_cfg == cfg_key and len(prev_hist) <= len(norm_hist) and norm_hist[: len(prev_hist)] == prev_hist:
                    env = prev_env
                    synced = prev_hist
                    self._history_cache.move_to_end(game_id)
            if env is None:
                env = self._make_env(
                    seed=seed,
                    n_players=n_players,
                    ruleset=ruleset,
                    marine_draft=marine_draft,
                    peaceful=peaceful,
                    seat_maps=sm,
                    promo_packs=promo_packs,
                )
                synced = []
            for k in norm_hist[len(synced) :]:
                # Cross-version parity bridge between Arkos 2.0 (v6 explicit 1-option marine_project_reward_order)
                # and Arkos 1.9 (v43-mp auto-collapsed single-option marine_project_reward_order).
                if not env.is_over():
                    top_fk = str(env.top_frame_kind() or "")
                    if k in ('["cube"]', '["project",0]') and top_fk != "marine_project_reward_order":
                        continue
                    while not env.is_over() and str(env.top_frame_kind() or "") == "marine_project_reward_order":
                        lks = [normalize_action_key(x) for x in env.legal_keys_json()]
                        if len(lks) == 1 and lks[0] != k:
                            env.step_by_key_json(lks[0])
                        else:
                            break
                env.step_by_key_json(k)
            self._history_cache[game_id] = (cfg_key, norm_hist, env)
            self._history_cache.move_to_end(game_id)
            while len(self._history_cache) > self._history_cache_max:
                self._history_cache.popitem(last=False)

            ds = det_seed
            if ds is None:
                ds = (20261216 ^ ((int(seed) * 131 + len(norm_hist)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            return self._choose_on_env_locked(env, preset=preset, det_seed=ds, top_k=top_k)
