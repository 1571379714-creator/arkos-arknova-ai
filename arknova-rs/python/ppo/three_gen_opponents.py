"""Three-Generation Opponent Encoding Isolation (`v21 / v20 / v18`) for Arkos 2.2.

Manages heterogeneous opponent pools during Arkos 2.2 PPO / Multi-Teacher DAgger training
where:
  - Learner (`opp_id == 0`) always runs native `enc_v21` (`Arkos22ESNet`, 3-slab + `priv_slab`),
  - Opponent groups (`opp_id >= 1`) may span ALL THREE model generations simultaneously:
      * Generation `18`: frozen `4.5B` / `T_bu_20m` (`FastArkNovaPPONet`, `enc_v20=False`),
      * Generation `20`: frozen `2.0-5.5B` (`FastArkNovaPPONet`, `enc_v20=True` + `pub_history`),
      * Generation `21`: Arkos 2.2 EMA / PFSP snapshots (`Arkos22ESNet`, `enc_v21` 3-slab).

Hard Safety Invariants (Fail-Closed):
  1. ZERO cross-generation tensor feeding: every opponent group batch is strictly schema-checked
     (`validate_opp_group_batch`) before forward; mismatches raise `ValueError` immediately.
  2. ZERO private-information exposure to opponents: every opponent group MUST carry
     `privileged == False` (and `priv_slab is None` for `v21`); private tensors are never
     transferred or read during opponent inference.
  3. `strict_v20_inputs=True` (for `v20`) and `strict_v21_inputs=True` (for `v21`) are enforced
     unconditionally so missing `v20_global` / `pub_history` or truncated slabs can never fall
     back silently to zero-padding.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from python.ppo.model_arkos22 import (
    Arkos22ESNet,
    is_arkos22_checkpoint,
    load_arkos22_checkpoint,
)
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    load_ppo_checkpoint,
    sample_gumbel_max,
)

SUPPORTED_ENCODER_VERSIONS: tuple[int, ...] = (18, 20, 21)

# Exact per-generation public tensor strides (mirroring Rust `arknova_encode::vocab`).
_V18_SET_EXTRA_DIM = 9       # SET_EXTRA(4) + 5
_V18_CELL_FEAT_DIM = 13      # CELL_FEATURES(11) + 2
_V18_OPT_NUM_DIM = 15        # OPTION_NUMBERS(15)

_V20_SET_EXTRA_DIM = 18      # SET_EXTRA_V18(9) + 9
_V20_CELL_FEAT_DIM = 21      # CELL_FEATURES_V18(13) + 8
_V20_OPT_NUM_DIM = 34        # OPTION_NUMBERS(15) + 19
_V20_GLOBAL_DIM = 70         # V20_GLOBAL_DIM(70)
_PUB_HISTORY_V1_DIM = 128    # arknova_core::public_history::PUB_HISTORY_DIM(128)

_PRIV_KEYS_LEGACY: tuple[str, ...] = ("priv_sets", "priv_positions", "priv_scalars")


def detect_model_encoder_version(model: nn.Module) -> int:
    """Detect exact encoder generation (`18`, `20`, or `21`) for a loaded Ark Nova policy model."""
    if isinstance(model, Arkos22ESNet) or int(getattr(model, "encoder_version", -1)) == 21:
        return 21
    if isinstance(model, FastArkNovaPPONet) or hasattr(model, "enc_v20"):
        if bool(getattr(model, "enc_v20", False)) or bool(
            getattr(model, "use_v20_public_history", False)
        ):
            return 20
        enc_v = int(getattr(model, "encoder_version", 18))
        if enc_v == 18:
            return 18
        raise ValueError(
            f"Unsupported FastArkNovaPPONet encoder_version={enc_v} (supported: 18, 20, 21)"
        )
    raise ValueError(f"Cannot detect encoder_version for unsupported model type {type(model).__name__}")


def load_any_generation_model(
    path: str | Path,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = True,
    strict_inputs: bool = True,
) -> tuple[nn.Module, int, dict[str, Any]]:
    """Auto-detect & load any `v18`, `v20`, or `v21` checkpoint with fail-closed strict input checks."""
    dev = torch.device(device)
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    from python.ppo.model_v21_fp import is_v21_fp_checkpoint, load_v21_fp_checkpoint

    if is_v21_fp_checkpoint(raw):
        model, meta = load_v21_fp_checkpoint(
            ckpt_path,
            device=dev,
            use_ema=use_ema,
            strict_v21_inputs=strict_inputs,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, 21, meta
    if is_arkos22_checkpoint(raw):
        model, meta = load_arkos22_checkpoint(
            ckpt_path,
            device=dev,
            use_ema=use_ema,
            strict_v21_inputs=strict_inputs,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, 21, meta

    model, meta = load_ppo_checkpoint(ckpt_path, device=dev, use_ema=use_ema)
    ver = detect_model_encoder_version(model)
    if ver == 20 and hasattr(model, "strict_v20_inputs"):
        model.strict_v20_inputs = bool(strict_inputs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ver, meta


def _shape_last_dim(arr: Any) -> int | None:
    if arr is None:
        return None
    if hasattr(arr, "shape") and len(arr.shape) >= 1:
        return int(arr.shape[-1])
    return None


def _is_nonempty_batch(batch: dict[str, Any], expected_version: int) -> bool:
    if expected_version == 21:
        return int(batch.get("batch_size", 0)) > 0
    sc = batch.get("scalars")
    if sc is None or not hasattr(sc, "shape") or len(sc.shape) < 1:
        return False
    return int(sc.shape[0]) > 0


def validate_opp_group_batch(
    batch: dict[str, Any],
    expected_version: int,
    *,
    require_unprivileged: bool = True,
) -> None:
    """Fail-closed validator guaranteeing exact generation isolation & zero private exposure."""
    if expected_version not in SUPPORTED_ENCODER_VERSIONS:
        raise ValueError(
            f"Unsupported expected_version={expected_version}; must be in {SUPPORTED_ENCODER_VERSIONS}"
        )
    if not isinstance(batch, dict):
        raise ValueError(f"Opponent batch must be a dict, got {type(batch).__name__}")

    if "encoder_version" in batch and batch["encoder_version"] is not None:
        got_v = int(batch["encoder_version"])
        if expected_version == 20:
            # `FastArkNovaPPONet` v20 checkpoints carry base `encoder_version=18` + `enc_v20=True`.
            if got_v not in (18, 20):
                raise ValueError(
                    f"Opponent v20 batch encoder_version mismatch: got {got_v}, expected 18 (with enc_v20=True) or 20"
                )
        elif got_v != expected_version:
            raise ValueError(
                f"Opponent batch encoder_version mismatch: batch has {got_v}, expected {expected_version}"
            )
    if "opp_gen" in batch and batch["opp_gen"] is not None:
        if int(batch["opp_gen"]) != expected_version:
            raise ValueError(
                f"Opponent batch opp_gen={int(batch['opp_gen'])} != expected {expected_version}"
            )
    if expected_version == 20 and "enc_v20" in batch and batch["enc_v20"] is False:
        raise ValueError("v20 opponent batch has enc_v20=False (refusing v18->v20 cross-feed)")
    if expected_version == 18 and batch.get("enc_v20") is True:
        raise ValueError("v18 opponent batch has enc_v20=True (refusing v20->v18 cross-feed)")

    if require_unprivileged:
        if bool(batch.get("privileged", False)):
            raise ValueError("Opponent batch MUST have privileged=False (refusing private exposure)")
        if batch.get("priv_slab") is not None:
            raise ValueError("Opponent v21 batch MUST NOT carry priv_slab")

    if expected_version == 21:
        if "scalars" in batch or "v20_global" in batch:
            raise ValueError(
                "Cross-generation contamination: legacy v18/v20 keys found in v21 opponent batch"
            )
        for req in ("fp16_slab", "int_slab", "opt_slab"):
            if batch.get(req) is None:
                raise ValueError(f"v21 opponent batch missing required key '{req}'")
        int_slab = batch["int_slab"]
        opt_slab = batch["opt_slab"]
        if not isinstance(int_slab, dict) or "u8_slab" not in int_slab or "i16_slab" not in int_slab:
            raise ValueError("v21 opponent batch 'int_slab' missing u8_slab/i16_slab")
        if not isinstance(opt_slab, dict) or not all(
            k in opt_slab for k in ("fp16", "i16_slab", "u8_slab", "counts", "owner")
        ):
            raise ValueError("v21 opponent batch 'opt_slab' missing required keys")
        return

    # Legacy v18 / v20 checks: strictly forbid v21 3-slab keys
    if "fp16_slab" in batch or "int_slab" in batch or "opt_slab" in batch:
        raise ValueError(
            f"Cross-generation contamination: v21 slab keys found in v{expected_version} opponent batch"
        )

    for req in ("scalars", "context", "maps_dyn", "maps_bid", "option_words", "option_numbers", "counts", "owner"):
        if batch.get(req) is None:
            raise ValueError(f"v{expected_version} opponent batch missing required key '{req}'")

    se = batch.get("set_extras")
    if se is None:
        se = batch.get("packed_set_extras")
    if se is None:
        raise ValueError(f"v{expected_version} opponent batch missing set_extras / packed_set_extras")

    se_dim = _shape_last_dim(se)
    cell_dim = _shape_last_dim(batch["maps_dyn"])
    opt_dim = _shape_last_dim(batch["option_numbers"])

    if expected_version == 20:
        vg = batch.get("v20_global")
        ph = batch.get("pub_history")
        if vg is None:
            raise ValueError("v20 opponent batch missing required 'v20_global' (refusing v18->v20 cross-feed)")
        if ph is None:
            raise ValueError("v20 opponent batch missing required 'pub_history' (refusing silent zero history)")
        if _shape_last_dim(vg) != _V20_GLOBAL_DIM:
            raise ValueError(f"v20 opponent v20_global last dim {_shape_last_dim(vg)} != {_V20_GLOBAL_DIM}")
        if _shape_last_dim(ph) != _PUB_HISTORY_V1_DIM:
            raise ValueError(f"v20 opponent pub_history last dim {_shape_last_dim(ph)} != {_PUB_HISTORY_V1_DIM}")
        if se_dim != _V20_SET_EXTRA_DIM:
            raise ValueError(
                f"v20 opponent set_extras dim {se_dim} != {_V20_SET_EXTRA_DIM} (v18->v20 cross-feed rejected)"
            )
        if cell_dim != _V20_CELL_FEAT_DIM:
            raise ValueError(
                f"v20 opponent maps_dyn dim {cell_dim} != {_V20_CELL_FEAT_DIM} (v18->v20 cross-feed rejected)"
            )
        if opt_dim != _V20_OPT_NUM_DIM:
            raise ValueError(
                f"v20 opponent option_numbers dim {opt_dim} != {_V20_OPT_NUM_DIM} (v18->v20 cross-feed rejected)"
            )
    else:
        # expected_version == 18: strictly forbid v20 extensions!
        if batch.get("v20_global") is not None:
            raise ValueError(
                "Cross-generation contamination: 'v20_global' present in v18 opponent batch (v20->v18 rejected)"
            )
        if se_dim != _V18_SET_EXTRA_DIM:
            raise ValueError(
                f"v18 opponent set_extras dim {se_dim} != {_V18_SET_EXTRA_DIM} (v20->v18 cross-feed rejected)"
            )
        if cell_dim != _V18_CELL_FEAT_DIM:
            raise ValueError(
                f"v18 opponent maps_dyn dim {cell_dim} != {_V18_CELL_FEAT_DIM} (v20->v18 cross-feed rejected)"
            )
        if opt_dim != _V18_OPT_NUM_DIM:
            raise ValueError(
                f"v18 opponent option_numbers dim {opt_dim} != {_V18_OPT_NUM_DIM} (v20->v18 cross-feed rejected)"
            )


def encode_parity_envs_for_version(
    envs: Sequence[Any],
    version: int,
    *,
    privileged: bool = False,
    pack_len: int | None = None,
) -> dict[str, Any]:
    """Encode a list of `arknova_rs.ParityEnv` into a strictly schema-tagged `v18`, `v20`, or `v21` dict."""
    import arknova_rs

    if version not in SUPPORTED_ENCODER_VERSIONS:
        raise ValueError(f"Unsupported encoder version {version}; expected {SUPPORTED_ENCODER_VERSIONS}")
    env_list = list(envs)
    if version == 21:
        return arknova_rs.encode_v21_batch_slabs(
            env_list,
            privileged=bool(privileged),
            pack_len=pack_len,
            include_options=True,
        )
    if version == 20:
        d = arknova_rs.encode_v17_batch(
            env_list,
            bool(privileged),
            2,
            True,
            True,
            True,
            True,
            True,
        )
        # Base `FastArkNovaPPONet` v20 schema keeps `encoder_version=18` + `enc_v20=True`.
        d["encoder_version"] = 18
        d["enc_v20"] = True
        d["opp_gen"] = 20
        d["privileged"] = bool(privileged)
        return d
    # version == 18
    d = arknova_rs.encode_v17_batch(
        env_list,
        bool(privileged),
        2,
        True,
        True,
        True,
        False,
        False,
    )
    d["encoder_version"] = 18
    d["enc_v20"] = False
    d["opp_gen"] = 18
    d["privileged"] = bool(privileged)
    return d


def _to_device_recursive(
    obj: Any,
    device: torch.device,
    *,
    strip_keys: frozenset[str] = frozenset(),
) -> Any:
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


def _sample_or_argmax_ragged(
    logp: torch.Tensor,
    counts: np.ndarray,
    *,
    deterministic: bool,
    temperature: float,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """Sample or argmax one action index per state from ragged `[M]` log-probabilities."""
    n_states = int(len(counts))
    out = np.empty((n_states,), dtype=np.int32)
    lp_cpu = logp.detach().float().cpu()
    off = 0
    inv_t = 1.0 / max(float(temperature), 1e-6)
    for i in range(n_states):
        c = int(counts[i])
        if c <= 0:
            raise ValueError(f"State {i} has non-positive option count {c}")
        seg = lp_cpu[off : off + c]
        off += c
        if deterministic or c == 1 or temperature <= 1e-6:
            out[i] = int(torch.argmax(seg).item())
        else:
            probs = torch.softmax(seg * inv_t, dim=0)
            out[i] = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    if off != int(lp_cpu.numel()):
        raise ValueError(f"Ragged option count sum {off} != logp len {int(lp_cpu.numel())}")
    return out


@dataclass
class OpponentSpec:
    opp_id: int
    name: str
    encoder_version: int
    model: nn.Module
    ckpt_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    temperature: float = 1.0
    deterministic: bool = False
    fast_inference_enabled: bool = False
    cg_runner: Any | None = None


class ThreeGenOpponentPool:
    """Isolated multi-generation (`v18` + `v20` + `v21`) opponent inference manager.

    On CUDA/ROCm (`device.type == "cuda"`), optionally accelerates ALL registered opponents with:
      1. `enable_fast_inference()` (folded tables + Associative 2-GEMM HexGNN),
      2. Per-opponent static CUDA/HIP Graph runners (`CudaGraphPolicyRunner` for `v18`/`v20` with
         on-GPU `_unpack_to_packed`, `Arkos22GraphRunner` for `v21`),
      3. Single coalesced GPU->CPU action D2H transfer across all opponent groups via
         vectorized `sample_gumbel_max`.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        bf16: bool = False,
        strict_inputs: bool = True,
        fast_inference: bool = True,
        use_cuda_graph: bool = True,
        allow_rocm: bool = False,
        enable_fast_inference_on_cpu: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.bf16 = bool(bf16 and self.device.type == "cuda")
        self.strict_inputs = bool(strict_inputs)
        self._is_rocm = bool(getattr(torch.version, "hip", None))
        self.allow_rocm = bool(allow_rocm)
        self.fast_inference = bool(
            fast_inference and (self.device.type == "cuda" or enable_fast_inference_on_cpu)
        )
        self.use_cuda_graph = bool(
            use_cuda_graph and self.device.type == "cuda" and ((not self._is_rocm) or self.allow_rocm)
        )
        self.opponents: dict[int, OpponentSpec] = {}

    def _build_opp_graph_runner(self, model: nn.Module, encoder_version: int) -> Any | None:
        if not self.use_cuda_graph:
            return None
        if encoder_version == 21:
            from python.search.cuda_graph_arkos22 import Arkos22GraphRunner

            return Arkos22GraphRunner(
                model,  # type: ignore[arg-type]
                use_bf16=self.bf16,
                allow_rocm=self.allow_rocm,
                capture_value_graph=False,
            )
        from python.search.cuda_graph_policy import CudaGraphPolicyRunner

        return CudaGraphPolicyRunner(
            model,
            batch_buckets=(
                8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048, 3072, 4096
            ),
            use_bf16=self.bf16,
            allow_rocm=self.allow_rocm,
            capture_value_graph=False,
        )

    def _attach_opponent_accel(self, spec: OpponentSpec) -> None:
        if self.fast_inference and hasattr(spec.model, "enable_fast_inference"):
            spec.model.enable_fast_inference(use_bf16=self.bf16)
            spec.fast_inference_enabled = True
        else:
            spec.fast_inference_enabled = False
        spec.cg_runner = self._build_opp_graph_runner(spec.model, spec.encoder_version)

    def register_model(
        self,
        opp_id: int,
        model: nn.Module,
        *,
        name: str = "",
        ckpt_path: str | None = None,
        meta: dict[str, Any] | None = None,
        expected_version: int | None = None,
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> OpponentSpec:
        oid = int(opp_id)
        if oid < 1 or oid > 255:
            raise ValueError(f"opp_id must be in [1, 255], got {oid}")
        ver = detect_model_encoder_version(model)
        if expected_version is not None and int(expected_version) != ver:
            raise ValueError(
                f"Opponent {oid} ('{name}') encoder_version mismatch: "
                f"model is v{ver}, expected v{expected_version}"
            )
        model = model.to(self.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if ver == 21:
            if hasattr(model, "strict_v21_inputs"):
                model.strict_v21_inputs = bool(self.strict_inputs)
            if hasattr(model, "cfg") and not isinstance(model.cfg, dict) and hasattr(model.cfg, "strict_v21_inputs"):
                model.cfg.strict_v21_inputs = bool(self.strict_inputs)
        elif ver == 20 and hasattr(model, "strict_v20_inputs"):
            model.strict_v20_inputs = bool(self.strict_inputs)

        spec = OpponentSpec(
            opp_id=oid,
            name=name or f"opp{oid}_v{ver}",
            encoder_version=ver,
            model=model,
            ckpt_path=ckpt_path,
            meta=dict(meta or {}),
            temperature=float(temperature),
            deterministic=bool(deterministic),
        )
        self._attach_opponent_accel(spec)
        self.opponents[oid] = spec
        return spec

    def refresh_opponent_weights(
        self,
        opp_id: int,
        src: nn.Module | dict[str, torch.Tensor] | None = None,
    ) -> OpponentSpec:
        """Reload/refresh opponent weights (e.g. EMA self-play snapshot) and rebuild folded caches/graphs cleanly."""
        oid = int(opp_id)
        if oid not in self.opponents:
            raise KeyError(f"Unregistered opponent opp_id={oid}")
        spec = self.opponents[oid]
        if hasattr(spec.model, "disable_fast_inference"):
            spec.model.disable_fast_inference()
        elif hasattr(spec.model, "_fast_infer_cache"):
            spec.model._fast_infer_cache = None
        if src is not None:
            if isinstance(src, dict):
                sd = src
            elif hasattr(src, "ema") and isinstance(getattr(src, "ema"), nn.Module):
                sd = src.ema.state_dict()
            elif isinstance(src, nn.Module):
                sd = src.state_dict()
            else:
                raise TypeError(f"Unsupported weight source type {type(src).__name__} for refresh_opponent_weights")
            spec.model.load_state_dict(sd, strict=True)
        spec.model.eval()
        for p in spec.model.parameters():
            p.requires_grad_(False)
        if self.fast_inference and hasattr(spec.model, "enable_fast_inference"):
            spec.model.enable_fast_inference(use_bf16=self.bf16)
            spec.fast_inference_enabled = True
        else:
            spec.fast_inference_enabled = False
        if spec.cg_runner is not None:
            if hasattr(spec.cg_runner, "reset_graphs"):
                spec.cg_runner.reset_graphs()
            else:
                spec.cg_runner = self._build_opp_graph_runner(spec.model, spec.encoder_version)
        return spec

    def graph_stats(self) -> dict[str, Any]:
        """Aggregate CUDA/HIP graph hits & eager fallbacks across all registered opponents."""
        tot_hits = 0
        tot_fb = 0
        per_opp: dict[int, dict[str, Any]] = {}
        for oid, spec in sorted(self.opponents.items()):
            hits = 0
            fb = 0
            last_err: str | None = None
            if spec.cg_runner is not None and hasattr(spec.cg_runner, "stats"):
                st = spec.cg_runner.stats()
                hits = int(st.get("graph_hits", st.get("hits", 0)))
                fb = int(st.get("eager_fallbacks", st.get("fallbacks", 0)))
                last_err = st.get("last_error", st.get("last_capture_error"))
            tot_hits += hits
            tot_fb += fb
            per_opp[oid] = {
                "name": spec.name,
                "encoder_version": spec.encoder_version,
                "fast_inference": spec.fast_inference_enabled,
                "graph_hits": hits,
                "eager_fallbacks": fb,
                "last_error": last_err,
            }
        return {
            "graph_hits": tot_hits,
            "eager_fallbacks": tot_fb,
            "hits": tot_hits,
            "fallbacks": tot_fb,
            "fast_inference": self.fast_inference,
            "use_cuda_graph": self.use_cuda_graph,
            "allow_rocm": self.allow_rocm,
            "per_opponent": per_opp,
        }

    def register_opponent(
        self,
        opp_id: int,
        ckpt_path: str | Path,
        *,
        name: str = "",
        use_ema: bool = True,
        expected_version: int | None = None,
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> OpponentSpec:
        model, ver, meta = load_any_generation_model(
            ckpt_path,
            device=self.device,
            use_ema=use_ema,
            strict_inputs=self.strict_inputs,
        )
        if expected_version is not None and int(expected_version) != ver:
            raise ValueError(
                f"Checkpoint {ckpt_path} is v{ver}, expected v{expected_version}"
            )
        return self.register_model(
            opp_id,
            model,
            name=name or Path(ckpt_path).stem,
            ckpt_path=str(ckpt_path),
            meta=meta,
            expected_version=ver,
            temperature=temperature,
            deterministic=deterministic,
        )

    def sync_env_encoder_versions(self, vec_env: Any) -> dict[int, int]:
        """Push every registered opponent's `encoder_version` into Rust `PpoVecEnv`."""
        synced: dict[int, int] = {}
        for oid, spec in sorted(self.opponents.items()):
            vec_env.set_opp_encoder_version(oid, spec.encoder_version)
            synced[oid] = spec.encoder_version
        return synced

    @torch.inference_mode(False)
    @torch.no_grad()
    def _score_opp_group_with_meta(
        self, group: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly validate & run policy-only inference, returning `(logp[M], owner[M], counts[B])` on `self.device`."""
        oid = int(group["opp_id"])
        if oid not in self.opponents:
            raise KeyError(f"Unregistered opponent opp_id={oid} in opp_groups")
        spec = self.opponents[oid]
        grp_ver = int(group["encoder_version"])
        if grp_ver != spec.encoder_version:
            raise ValueError(
                f"Opponent {oid} ('{spec.name}') group encoder_version={grp_ver} != registered v{spec.encoder_version}"
            )
        batch = group["batch"]
        validate_opp_group_batch(batch, spec.encoder_version, require_unprivileged=True)

        n_states = int(group.get("n_states", 0))
        n_options = int(group.get("n_options", 0))
        if n_states == 0 or n_options == 0 or not _is_nonempty_batch(batch, spec.encoder_version):
            return (
                torch.empty((0,), dtype=torch.float32, device=self.device),
                torch.empty((0,), dtype=torch.int64, device=self.device),
                torch.empty((0,), dtype=torch.int32, device=self.device),
            )

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.bf16
            else contextlib.nullcontext()
        )
        if spec.encoder_version == 21:
            pk = int(batch["pack_len"]) if "pack_len" in batch else None
            if spec.cg_runner is not None:
                out = spec.cg_runner.forward_policy_only(batch, device=self.device, pack_len=pk)
                return (
                    out["logp"].float(),
                    out["owner"].long(),
                    out["counts"].to(torch.int32),
                )
            tb = _to_device_recursive(batch, self.device, strip_keys=frozenset({"priv_slab"}))
            with amp_ctx:
                out = spec.model.forward_policy_only(tb, pack_len=pk)
            return (
                out["logp"].float(),
                tb["opt_slab"]["owner"].long(),
                tb["opt_slab"]["counts"].to(torch.int32),
            )

        # Legacy v18 or v20: strictly strip privileged keys before H2D/forward!
        strip = frozenset(_PRIV_KEYS_LEGACY) | frozenset({"opp_gen"})
        if spec.encoder_version == 18:
            strip = strip | frozenset({"v20_global", "pub_history"})
        pk = int(batch["pack_len"]) if "pack_len" in batch else None
        if pk is None and spec.cg_runner is not None and "packed_card_ids" not in batch and "sets" in batch:
            sets_raw = batch["sets"]
            if not isinstance(sets_raw, torch.Tensor):
                # Compute pack_len on CPU before H2D so `_unpack_to_packed` avoids a GPU->CPU `.item()` sync!
                pk = max(1, int((np.asarray(sets_raw) > 0).sum(axis=1).max()))
        tb = _to_device_recursive(batch, self.device, strip_keys=strip)
        if spec.encoder_version == 20:
            tb["encoder_version"] = 18
            tb["enc_v20"] = True
        if spec.cg_runner is not None:
            if "packed_card_ids" not in tb and hasattr(spec.model, "_unpack_to_packed"):
                p_ids, p_ext, p_kind, p_opt_slots = spec.model._unpack_to_packed(tb, pk)
                tb["packed_card_ids"] = p_ids.to(torch.int16)
                tb["packed_set_extras"] = p_ext
                tb["packed_slot_kind"] = p_kind.to(torch.uint8)
                if p_opt_slots is not None:
                    tb["option_packed_slots"] = p_opt_slots.to(torch.int16)
                pk = int(p_ids.shape[1])
            logp = spec.cg_runner.forward_policy_only(tb, pack_len=pk).float()
        else:
            with amp_ctx:
                logp, _, _ = spec.model.forward_act(tb, pack_len=pk, need_value=False)
            logp = logp.float()
        return logp, tb["owner"].long(), tb["counts"].to(torch.int32)

    @torch.inference_mode(False)
    @torch.no_grad()
    def score_opp_group(self, group: dict[str, Any]) -> torch.Tensor:
        """Strictly validate & run policy-only inference for one isolated opponent group."""
        logp, _, _ = self._score_opp_group_with_meta(group)
        return logp

    def infer_opp_groups_with_logits(
        self,
        opp_groups: Sequence[dict[str, Any]],
        *,
        deterministic: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Infer actions + per-group logp diagnostics across all isolated opponent groups."""
        if not opp_groups:
            return np.zeros((0,), dtype=np.int32), []
        act_chunks: list[np.ndarray] = []
        details: list[dict[str, Any]] = []
        for g in opp_groups:
            oid = int(g["opp_id"])
            spec = self.opponents[oid]
            logp = self.score_opp_group(g)
            batch = g["batch"]
            if spec.encoder_version == 21:
                counts = np.asarray(batch["opt_slab"]["counts"], dtype=np.int32)
            else:
                counts = np.asarray(batch["counts"], dtype=np.int32)
            det = spec.deterministic if deterministic is None else bool(deterministic)
            acts = _sample_or_argmax_ragged(
                logp,
                counts,
                deterministic=det,
                temperature=spec.temperature,
                generator=generator,
            )
            act_chunks.append(acts)
            details.append(
                {
                    "opp_id": oid,
                    "encoder_version": spec.encoder_version,
                    "n_states": int(len(counts)),
                    "n_options": int(logp.numel()),
                    "logp": logp.detach().float().cpu().numpy(),
                    "actions": acts,
                }
            )
        return np.concatenate(act_chunks, axis=0).astype(np.int32, copy=False), details

    @torch.inference_mode(False)
    @torch.no_grad()
    def infer_opp_groups(
        self,
        opp_groups: Sequence[dict[str, Any]],
        *,
        deterministic: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """Return flat `int32[N_opp]` actions in exact `cur_opp_slots` concatenation order.

        Coalesces ALL opponent group action selections on `self.device` via vectorized
        `sample_gumbel_max` and performs ONE single D2H `.cpu().numpy()` copy when `generator is None`.
        """
        if not opp_groups:
            return np.zeros((0,), dtype=np.int32)
        if generator is not None:
            acts, _ = self.infer_opp_groups_with_logits(
                opp_groups,
                deterministic=deterministic,
                generator=generator,
            )
            return acts

        gpu_chunks: list[torch.Tensor] = []
        for g in opp_groups:
            oid = int(g["opp_id"])
            logp, owner_t, counts_t = self._score_opp_group_with_meta(g)
            if counts_t.numel() == 0 or logp.numel() == 0:
                continue
            spec = self.opponents[oid]
            det = spec.deterministic if deterministic is None else bool(deterministic)
            greedy = bool(det or spec.temperature <= 1e-6)
            scaled_lp = (
                logp
                if (greedy or abs(spec.temperature - 1.0) < 1e-6)
                else (logp * (1.0 / float(spec.temperature)))
            )
            act_gpu, _, _ = sample_gumbel_max(scaled_lp, owner_t, counts_t, greedy=greedy)
            gpu_chunks.append(act_gpu)

        if not gpu_chunks:
            return np.zeros((0,), dtype=np.int32)
        if len(gpu_chunks) == 1:
            return gpu_chunks[0].to(dtype=torch.int32).cpu().numpy()
        return torch.cat(gpu_chunks, dim=0).to(dtype=torch.int32).cpu().numpy()
