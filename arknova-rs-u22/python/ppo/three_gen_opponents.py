"""Multi-Generation Universal Opponent Isolation (`v21u` / `v18` max_seats=4) for Arkos 2.2 Universal.

Manages heterogeneous multi-seat (`2P/3P/4P` x `Base/Marine/Draft/Peaceful`) opponent pools during
Universal PPO training where:
  - Learner (`opp_id == 0`) runs `FastArkNovaV21UFPNet` (`enc_v21u`, `max_seats=4`),
  - Opponent groups (`opp_id >= 1`) may span BOTH generations simultaneously across ALL player counts:
      * Generation `18`: native 4P `Arkos 1.9 Universal 600M` (`FastArkNovaPPONet`, `max_seats=4`),
      * Generation `21`: Universal PFSP snapshots & permanently pinned grafted `1.80B` anchor (`FastArkNovaV21UFPNet`).

Hard Safety Invariants (Fail-Closed):
  1. Zero cross-generation tensor feeding (`validate_opp_group_batch`).
  2. Zero private-information exposure (`privileged == False`, `priv_slab is None`).
  3. `@torch.inference_mode(False)` + `@torch.no_grad()` on all CUDA/HIP Graph runners.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    load_ppo_checkpoint,
    sample_gumbel_max,
)
from python.ppo.model_v21u_fp import (
    FastArkNovaV21UFPNet,
    is_v21u_fp_checkpoint,
    load_v21u_fp_checkpoint,
)

SUPPORTED_ENCODER_VERSIONS: tuple[int, ...] = (18, 21)

_V18_SET_EXTRA_DIM = 9
_V18_CELL_FEAT_DIM = 13
_V18_OPT_NUM_DIM = 15
_PRIV_KEYS_LEGACY: tuple[str, ...] = ("priv_sets", "priv_positions", "priv_scalars")


def detect_model_encoder_version(model: nn.Module) -> int:
    if isinstance(model, FastArkNovaV21UFPNet) or int(getattr(model, "encoder_version", -1)) == 21:
        return 21
    if isinstance(model, FastArkNovaPPONet):
        enc_v = int(getattr(model, "encoder_version", 18))
        if enc_v == 18:
            return 18
        raise ValueError(f"Unsupported FastArkNovaPPONet encoder_version={enc_v} (supported: 18, 21)")
    raise ValueError(f"Cannot detect encoder_version for model type {type(model).__name__}")


def load_any_generation_model(
    path: str | Path,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = True,
    strict_inputs: bool = True,
) -> tuple[nn.Module, int, dict[str, Any]]:
    dev = torch.device(device)
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if is_v21u_fp_checkpoint(raw):
        model, meta = load_v21u_fp_checkpoint(
            ckpt_path, device=dev, use_ema=use_ema, strict_v21_inputs=strict_inputs
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, 21, meta

    model, meta = load_ppo_checkpoint(ckpt_path, device=dev, use_ema=use_ema)
    ver = detect_model_encoder_version(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ver, meta


def _shape_last_dim(arr: Any) -> int | None:
    if arr is not None and hasattr(arr, "shape") and len(arr.shape) >= 1:
        return int(arr.shape[-1])
    return None


def _is_nonempty_batch(batch: dict[str, Any], expected_version: int) -> bool:
    if expected_version == 21:
        return int(batch.get("batch_size", 0)) > 0
    sc = batch.get("scalars")
    return sc is not None and hasattr(sc, "shape") and len(sc.shape) >= 1 and int(sc.shape[0]) > 0


def validate_opp_group_batch(
    batch: dict[str, Any],
    expected_version: int,
    *,
    require_unprivileged: bool = True,
) -> None:
    if expected_version not in SUPPORTED_ENCODER_VERSIONS:
        raise ValueError(f"Unsupported expected_version={expected_version}")
    if not isinstance(batch, dict):
        raise ValueError(f"Opponent batch must be a dict, got {type(batch).__name__}")
    if require_unprivileged:
        if bool(batch.get("privileged", False)):
            raise ValueError("Opponent batch MUST have privileged=False")
        if batch.get("priv_slab") is not None:
            raise ValueError("Opponent v21u batch MUST NOT carry priv_slab")

    if expected_version == 21:
        if "scalars" in batch:
            raise ValueError("Cross-generation contamination: legacy 'scalars' in v21u opponent batch")
        for req in ("fp16_slab", "int_slab", "opt_slab"):
            if batch.get(req) is None:
                raise ValueError(f"v21u opponent batch missing '{req}'")
        return

    if "fp16_slab" in batch or "int_slab" in batch or "opt_slab" in batch:
        raise ValueError("Cross-generation contamination: v21u slab keys found in v18 opponent batch")
    for req in ("scalars", "context", "maps_dyn", "maps_bid", "option_words", "option_numbers", "counts", "owner"):
        if batch.get(req) is None:
            raise ValueError(f"v18 opponent batch missing '{req}'")
    se = batch.get("set_extras") if batch.get("set_extras") is not None else batch.get("packed_set_extras")
    if _shape_last_dim(se) != _V18_SET_EXTRA_DIM:
        raise ValueError(f"v18 opponent set_extras dim {_shape_last_dim(se)} != {_V18_SET_EXTRA_DIM}")
    if _shape_last_dim(batch["maps_dyn"]) != _V18_CELL_FEAT_DIM:
        raise ValueError(f"v18 opponent maps_dyn dim {_shape_last_dim(batch['maps_dyn'])} != {_V18_CELL_FEAT_DIM}")
    if _shape_last_dim(batch["option_numbers"]) != _V18_OPT_NUM_DIM:
        raise ValueError(f"v18 opponent option_numbers dim {_shape_last_dim(batch['option_numbers'])} != {_V18_OPT_NUM_DIM}")


def _to_device_recursive(obj: Any, device: torch.device, *, strip_keys: frozenset[str] = frozenset()) -> Any:
    nb = device.type == "cuda"
    if isinstance(obj, dict):
        return {k: _to_device_recursive(v, device, strip_keys=strip_keys) for k, v in obj.items() if k not in strip_keys}
    if isinstance(obj, torch.Tensor):
        t = obj.view(torch.float16) if obj.dtype == torch.uint16 else obj
        return t.to(device, non_blocking=nb)
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        t = torch.from_numpy(arr)
        if t.dtype == torch.uint16:
            t = t.view(torch.float16)
        return t.to(device, non_blocking=nb)
    return obj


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
    """Isolated multi-generation (`v18` max_seats=4 + `v21u` max_seats=4) opponent inference manager."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        bf16: bool = False,
        strict_inputs: bool = True,
        fast_inference: bool = True,
        use_cuda_graph: bool = True,
        allow_rocm: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.bf16 = bool(bf16 and self.device.type == "cuda")
        self.strict_inputs = bool(strict_inputs)
        self._is_rocm = bool(getattr(torch.version, "hip", None))
        self.allow_rocm = bool(allow_rocm)
        self.fast_inference = bool(fast_inference and self.device.type == "cuda")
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
            pack_buckets=(16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352),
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
            raise ValueError(f"Opponent {oid} version mismatch: got v{ver}, expected v{expected_version}")
        model = model.to(self.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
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
            ckpt_path, device=self.device, use_ema=use_ema, strict_inputs=self.strict_inputs
        )
        return self.register_model(
            opp_id,
            model,
            name=name or Path(ckpt_path).stem,
            ckpt_path=str(ckpt_path),
            meta=meta,
            expected_version=expected_version if expected_version is not None else ver,
            temperature=temperature,
            deterministic=deterministic,
        )

    def refresh_opponent_weights(self, opp_id: int, src: nn.Module | dict[str, torch.Tensor] | None = None) -> OpponentSpec:
        oid = int(opp_id)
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
                raise TypeError(f"Unsupported weight source {type(src).__name__}")
            spec.model.load_state_dict(sd, strict=True)
        spec.model.eval()
        for p in spec.model.parameters():
            p.requires_grad_(False)
        if self.fast_inference and hasattr(spec.model, "enable_fast_inference"):
            spec.model.enable_fast_inference(use_bf16=self.bf16)
            spec.fast_inference_enabled = True
        else:
            spec.fast_inference_enabled = False
        if spec.cg_runner is not None and hasattr(spec.cg_runner, "reset_graphs"):
            spec.cg_runner.reset_graphs()
        return spec

    def sync_env_encoder_versions(self, vec_env: Any) -> dict[int, int]:
        synced: dict[int, int] = {}
        for oid, spec in sorted(self.opponents.items()):
            vec_env.set_opp_encoder_version(oid, spec.encoder_version)
            synced[oid] = spec.encoder_version
        return synced

    def graph_stats(self) -> dict[str, Any]:
        tot_hits = 0
        tot_fb = 0
        per_opp: dict[int, dict[str, Any]] = {}
        for oid, spec in sorted(self.opponents.items()):
            hits = fb = 0
            if spec.cg_runner is not None and hasattr(spec.cg_runner, "stats"):
                st = spec.cg_runner.stats()
                hits = int(st.get("graph_hits", st.get("hits", 0)))
                fb = int(st.get("eager_fallbacks", st.get("fallbacks", 0)))
            tot_hits += hits
            tot_fb += fb
            per_opp[oid] = {"name": spec.name, "ver": spec.encoder_version, "hits": hits, "fallbacks": fb}
        return {"hits": tot_hits, "fallbacks": tot_fb, "graph_hits": tot_hits, "eager_fallbacks": tot_fb, "per_opponent": per_opp}

    @torch.inference_mode(False)
    @torch.no_grad()
    def _score_opp_group_with_meta(self, group: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        oid = int(group["opp_id"])
        spec = self.opponents[oid]
        grp_ver = int(group["encoder_version"])
        if grp_ver != spec.encoder_version:
            raise ValueError(f"Opponent {oid} group ver={grp_ver} != registered v{spec.encoder_version}")
        batch = group["batch"]
        validate_opp_group_batch(batch, spec.encoder_version, require_unprivileged=True)

        n_states = int(group.get("n_states", batch.get("batch_size", 0)))
        if "n_options" in group:
            n_options = int(group["n_options"])
        elif "total_options" in batch:
            n_options = int(batch["total_options"])
        elif isinstance(batch.get("opt_slab"), dict) and "fp16" in batch["opt_slab"]:
            n_options = int(batch["opt_slab"]["fp16"].shape[0])
        elif "option_words" in batch:
            n_options = int(batch["option_words"].shape[0])
        else:
            n_options = 0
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
                return out["logp"].float(), out["owner"].long(), out["counts"].to(torch.int32)
            tb = _to_device_recursive(batch, self.device, strip_keys=frozenset({"priv_slab"}))
            with amp_ctx:
                out = spec.model.forward_policy_only(tb, pack_len=pk)
            return out["logp"].float(), tb["opt_slab"]["owner"].long(), tb["opt_slab"]["counts"].to(torch.int32)

        strip = frozenset(_PRIV_KEYS_LEGACY) | frozenset({"opp_gen", "v20_global", "pub_history"})
        pk = int(batch["pack_len"]) if "pack_len" in batch else None
        if pk is None and spec.cg_runner is not None and "packed_card_ids" not in batch and "sets" in batch:
            sets_raw = batch["sets"]
            if not isinstance(sets_raw, torch.Tensor):
                pk = max(1, int((np.asarray(sets_raw) > 0).sum(axis=1).max()))
        tb = _to_device_recursive(batch, self.device, strip_keys=strip)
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
    def infer_opp_groups(
        self,
        opp_groups: Sequence[dict[str, Any]],
        *,
        deterministic: bool | None = None,
    ) -> np.ndarray:
        if not opp_groups:
            return np.zeros((0,), dtype=np.int32)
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


__all__ = [
    "SUPPORTED_ENCODER_VERSIONS",
    "detect_model_encoder_version",
    "load_any_generation_model",
    "validate_opp_group_batch",
    "OpponentSpec",
    "ThreeGenOpponentPool",
]
