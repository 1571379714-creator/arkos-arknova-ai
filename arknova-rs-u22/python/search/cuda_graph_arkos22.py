#!/usr/bin/env python3
"""Arkos 2.2 Universal (`V21U`, `max_seats=4`): 3-Slab H2D + Static-Bucketed CUDA/HIP Graph Runner.

Hard Engineering Guarantees:
  1. Exact locked `V21U` 3-slab contract (`fp16_slab: 1452 + pk * 24`, `int_u8_slab: 5336 + pk`,
     `int_i16_slab: 6 + pk`, `opt_slab: 42/13/6`, `PAD_SLOT_KIND = 12`, `pack_buckets` up to `352`).
  2. Static-bucketed CUDA/HIP Graphs for ALL 3 modes:
       - `PolicyOnly` (`graph_encode_policy_trunk`, `include_priv=False`)
       - `Joint(P+V)` (`graph_encode_joint_pqv_trunk`, `value_head="rl"`, `include_priv=True`)
       - `ValueOnly` (`forward_value_only`, BOTH `value_head="rl"` [`include_priv=True`] AND
         `value_head="obs"` [`include_priv=False` — zero-leak 3P/4P `v10-MP` leaf graphs!])
  3. Strictly `@torch.inference_mode(False)` + `@torch.no_grad()` on every graph entry to prevent
     PyTorch inference-tensor tainting across coexisting graph runners (per AGENTS.md / arkos22_memory).
  4. Zero `torch.compile`, zero full-model `.to(bf16)` cast, automatic clean CPU/eager fallback.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
import torch

from python.ppo.model_v21u_fp import (
    FastArkNovaV21UFPNet,
    V21U_FP16_STATE_HEADER,
    V21U_INT_I16_HEADER,
    V21U_INT_MAP_DYN_BYTES,
    V21U_OPT_I16_STRIDE,
    V21U_OPT_NUMBERS,
    V21U_OPT_U8_STRIDE,
    V21U_PAD_SLOT_KIND,
    V21U_PRIV_FP16_STRIDE,
    V21U_PRIV_SLOTS,
    V21U_SET_EXTRA,
)


def _select_bucket(val: int, buckets: tuple[int, ...]) -> int | None:
    for b in buckets:
        if val <= b:
            return b
    return None


def _to_tensor(arr: Any, device: torch.device, non_blocking: bool = False) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        t = arr
    else:
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype == torch.uint16:
        t = t.view(torch.float16)
    if t.device != device:
        t = t.to(device=device, non_blocking=non_blocking)
    return t


def _as_cpu_or_same_device(arr: Any) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        t = arr
    else:
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype == torch.uint16:
        t = t.view(torch.float16)
    return t


def _extract_int_slabs(slab_batch: dict[str, Any]) -> tuple[Any, Any]:
    int_s = slab_batch.get("int_slab")
    if isinstance(int_s, dict):
        return int_s["u8_slab"], int_s["i16_slab"]
    return slab_batch["int_u8_slab"], slab_batch["int_i16_slab"]


def _infer_slab_dims(
    slab_batch: dict[str, Any], *, pack_len_override: int | None = None
) -> tuple[int, int, int]:
    fp16 = slab_batch["fp16_slab"]
    _u8, i16 = _extract_int_slabs(slab_batch)
    b = int(slab_batch["batch_size"]) if "batch_size" in slab_batch else int(fp16.shape[0])
    if pack_len_override is not None:
        pk = int(pack_len_override)
    elif "pack_len" in slab_batch and slab_batch["pack_len"] is not None:
        pk = int(slab_batch["pack_len"])
    else:
        pk = max(1, int(i16.shape[1]) - V21U_INT_I16_HEADER)
    opt_s = slab_batch.get("opt_slab")
    if "total_options" in slab_batch and slab_batch["total_options"] is not None:
        m = int(slab_batch["total_options"])
    elif isinstance(opt_s, dict) and opt_s.get("fp16") is not None:
        m = int(opt_s["fp16"].shape[0])
    else:
        m = 0
    return b, pk, m


def _opt_slab_as_gpu_view(
    opt_slab: dict[str, Any], dev: torch.device, b: int, m: int
) -> dict[str, torch.Tensor] | None:
    fp16 = opt_slab.get("fp16")
    i16 = opt_slab.get("i16_slab")
    u8 = opt_slab.get("u8_slab")
    counts = opt_slab.get("counts")
    owner = opt_slab.get("owner")
    if not (
        isinstance(fp16, torch.Tensor)
        and isinstance(i16, torch.Tensor)
        and isinstance(u8, torch.Tensor)
        and isinstance(counts, torch.Tensor)
        and isinstance(owner, torch.Tensor)
        and fp16.device == dev
        and i16.device == dev
        and u8.device == dev
        and counts.device == dev
        and owner.device == dev
    ):
        return None
    if fp16.dtype == torch.uint16:
        fp16 = fp16.view(torch.float16)
    oi16 = i16[:m]
    ou8 = u8[:m]
    return {
        "option_numbers": fp16[:m],
        "option_words": oi16[:, 0:3],
        "option_cards": oi16[:, 3:8],
        "option_packed_slots": oi16[:, 8:13],
        "option_cell_ids": ou8[:, 0:5],
        "option_build_cat": ou8[:, 5],
        "counts": counts[:b],
        "owner": owner[:m],
    }


def _copy_to_dst(dst: torch.Tensor, src: Any, host_stage: torch.Tensor | None = None) -> None:
    t = _as_cpu_or_same_device(src)
    if t.device == dst.device:
        dst.copy_(t, non_blocking=(dst.device.type == "cuda"))
        return
    if dst.device.type == "cuda":
        if t.device.type == "cpu" and t.is_pinned():
            dst.copy_(t, non_blocking=True)
            return
        if host_stage is not None and t.device.type == "cpu":
            host_stage.copy_(t)
            dst.copy_(host_stage, non_blocking=True)
            return
    dst.copy_(t, non_blocking=(dst.device.type == "cuda"))


class Arkos22OptionArena:
    """Zero-alloc pre-allocated GPU/CPU option slab staging arena with pinned host buffers."""

    def __init__(self, device: torch.device, init_cap: int = 65536) -> None:
        self.device = device
        self.cap = 0
        self.counts_cap = 0
        self._alloc(max(4096, int(init_cap)))

    def _alloc(self, cap: int) -> None:
        self.cap = int(cap)
        self.opt_fp16 = torch.empty((self.cap, V21U_OPT_NUMBERS), dtype=torch.float16, device=self.device)
        self.opt_i16 = torch.empty((self.cap, V21U_OPT_I16_STRIDE), dtype=torch.int16, device=self.device)
        self.opt_u8 = torch.empty((self.cap, V21U_OPT_U8_STRIDE), dtype=torch.uint8, device=self.device)
        self.owner = torch.empty((self.cap,), dtype=torch.int32, device=self.device)
        if self.device.type == "cuda":
            self.h_opt_fp16: torch.Tensor | None = torch.empty(
                (self.cap, V21U_OPT_NUMBERS), dtype=torch.float16, pin_memory=True
            )
            self.h_opt_i16: torch.Tensor | None = torch.empty(
                (self.cap, V21U_OPT_I16_STRIDE), dtype=torch.int16, pin_memory=True
            )
            self.h_opt_u8: torch.Tensor | None = torch.empty(
                (self.cap, V21U_OPT_U8_STRIDE), dtype=torch.uint8, pin_memory=True
            )
            self.h_owner: torch.Tensor | None = torch.empty((self.cap,), dtype=torch.int32, pin_memory=True)
        else:
            self.h_opt_fp16 = self.h_opt_i16 = self.h_opt_u8 = self.h_owner = None

    def stage(self, opt_slab: dict[str, Any], n: int, m: int) -> dict[str, torch.Tensor]:
        if m > self.cap:
            self._alloc(max(m, int(self.cap * 1.4)))
        if n > self.counts_cap:
            self.counts_cap = max(n, 4096)
            self.counts = torch.empty((self.counts_cap,), dtype=torch.int32, device=self.device)
            self.h_counts: torch.Tensor | None = (
                torch.empty((self.counts_cap,), dtype=torch.int32, pin_memory=True)
                if self.device.type == "cuda"
                else None
            )

        _copy_to_dst(self.opt_fp16[:m], opt_slab["fp16"][:m], self.h_opt_fp16[:m] if self.h_opt_fp16 is not None else None)
        _copy_to_dst(self.opt_i16[:m], opt_slab["i16_slab"][:m], self.h_opt_i16[:m] if self.h_opt_i16 is not None else None)
        _copy_to_dst(self.opt_u8[:m], opt_slab["u8_slab"][:m], self.h_opt_u8[:m] if self.h_opt_u8 is not None else None)
        _copy_to_dst(self.counts[:n], opt_slab["counts"][:n], self.h_counts[:n] if self.h_counts is not None else None)
        _copy_to_dst(self.owner[:m], opt_slab["owner"][:m], self.h_owner[:m] if self.h_owner is not None else None)

        oi16 = self.opt_i16[:m]
        ou8 = self.opt_u8[:m]
        return {
            "option_numbers": self.opt_fp16[:m],
            "option_words": oi16[:, 0:3],
            "option_cards": oi16[:, 3:8],
            "option_packed_slots": oi16[:, 8:13],
            "option_cell_ids": ou8[:, 0:5],
            "option_build_cat": ou8[:, 5],
            "counts": self.counts[:n],
            "owner": self.owner[:m],
        }


class Arkos22GraphRunner:
    """Native CUDA/HIP Graph 3-Slab Runner for `FastArkNovaV21UFPNet` (`max_seats=4`)."""

    def __init__(
        self,
        model: FastArkNovaV21UFPNet,
        batch_buckets: tuple[int, ...] = (
            8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048, 3072, 4096
        ),
        pack_buckets: tuple[int, ...] = (
            16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352
        ),
        use_bf16: bool = True,
        warmup_iters: int = 3,
        allow_rocm: bool = False,
        capture_value_graph: bool = True,
    ) -> None:
        self.model = model
        self.batch_buckets = tuple(sorted({int(x) for x in batch_buckets if int(x) > 0}))
        self.pack_buckets = tuple(sorted({int(x) for x in pack_buckets if int(x) > 0}))
        self.use_bf16 = bool(use_bf16)
        self.warmup_iters = max(1, int(warmup_iters))
        self.allow_rocm = bool(allow_rocm)
        self.capture_value_graph = bool(capture_value_graph)
        self._is_rocm = bool(getattr(torch.version, "hip", None))

        self._pol_graph_disabled = False
        self._joint_graph_disabled = False
        self._val_graph_disabled = not self.capture_value_graph
        self._last_error: str | None = None

        self._graph_pools: dict[int, Any] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._opt_arenas: dict[int, Arkos22OptionArena] = {}

        self._pol_buckets: dict[tuple[int, int], tuple[Any, dict[str, torch.Tensor], tuple[torch.Tensor, ...]]] = {}
        self._joint_buckets: dict[
            tuple[int, int, str], tuple[Any, dict[str, torch.Tensor], tuple[torch.Tensor, ...]]
        ] = {}
        self._val_buckets: dict[
            tuple[int, int, str], tuple[Any, dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = {}

        self.pol_graph_hits = 0
        self.pol_eager_fallbacks = 0
        self.joint_graph_hits = 0
        self.joint_eager_fallbacks = 0
        self.val_graph_hits = 0
        self.val_eager_fallbacks = 0
        self._fallback_reasons: Counter[str] = Counter()

    def stats(self) -> dict[str, Any]:
        tot_hits = self.pol_graph_hits + self.joint_graph_hits + self.val_graph_hits
        tot_fb = self.pol_eager_fallbacks + self.joint_eager_fallbacks + self.val_eager_fallbacks
        return {
            "backend": "hip_graph" if self._is_rocm else "cuda_graph",
            "is_rocm": self._is_rocm,
            "allow_rocm": self.allow_rocm,
            "capture_value_graph": self.capture_value_graph,
            "arch_preset": str(getattr(self.model, "arch_preset", "v21u_fp")),
            "encoder_version": int(getattr(self.model, "encoder_version", 21)),
            "max_seats": int(getattr(self.model, "max_seats", 4)),
            "graph_hits": self.pol_graph_hits + self.joint_graph_hits,
            "eager_fallbacks": self.pol_eager_fallbacks + self.joint_eager_fallbacks,
            "value_graph_hits": self.val_graph_hits,
            "value_eager_fallbacks": self.val_eager_fallbacks,
            "hits": tot_hits,
            "fallbacks": tot_fb,
            "pol_graph_hits": self.pol_graph_hits,
            "pol_eager_fallbacks": self.pol_eager_fallbacks,
            "joint_graph_hits": self.joint_graph_hits,
            "joint_eager_fallbacks": self.joint_eager_fallbacks,
            "val_graph_hits": self.val_graph_hits,
            "val_eager_fallbacks": self.val_eager_fallbacks,
            "captured_pol_buckets": len(self._pol_buckets),
            "captured_joint_buckets": len(self._joint_buckets),
            "captured_val_buckets": len(self._val_buckets),
            "last_error": self._last_error,
            "fallback_reasons": dict(self._fallback_reasons),
        }

    def reset_graphs(self) -> None:
        self._pol_buckets.clear()
        self._joint_buckets.clear()
        self._val_buckets.clear()
        self._pol_graph_disabled = False
        self._joint_graph_disabled = False
        self._val_graph_disabled = not self.capture_value_graph
        self._last_error = None

    def _can_use_graph(self, device: torch.device, disabled: bool) -> bool:
        if disabled or device.type != "cuda" or getattr(self.model, "training", False):
            return False
        if self._is_rocm and not self.allow_rocm:
            return False
        return True

    def _fallback_reason_for(
        self, device: torch.device, disabled: bool, b_pad: int | None, pk_pad: int | None
    ) -> str:
        if getattr(self.model, "training", False):
            return "model_training"
        if device.type != "cuda":
            return "non_cuda_device"
        if self._is_rocm and not self.allow_rocm:
            return "rocm_graph_disabled"
        if disabled:
            return "graph_disabled"
        if b_pad is None:
            return "batch_overflow"
        if pk_pad is None:
            return "pack_overflow"
        return "eager_fallback"

    def _get_pool_and_stream(self, device: torch.device) -> tuple[Any, torch.cuda.Stream]:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        pool = self._graph_pools.get(idx)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._graph_pools[idx] = pool
        stream = self._capture_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._capture_streams[idx] = stream
        return pool, stream

    def _get_opt_arena(self, device: torch.device, init_cap: int = 65536) -> Arkos22OptionArena:
        idx = -1 if device.type == "cpu" else (device.index if device.index is not None else torch.cuda.current_device())
        arena = self._opt_arenas.get(idx)
        if arena is None:
            arena = Arkos22OptionArena(device, init_cap=init_cap)
            self._opt_arenas[idx] = arena
        return arena

    def _alloc_static_slabs(
        self, device: torch.device, b_pad: int, pk_pad: int, include_priv: bool
    ) -> dict[str, torch.Tensor]:
        sbuf: dict[str, torch.Tensor] = {
            "fp16_slab": torch.zeros(
                (b_pad, V21U_FP16_STATE_HEADER + pk_pad * V21U_SET_EXTRA), dtype=torch.float16, device=device
            ),
            "int_u8_slab": torch.zeros(
                (b_pad, V21U_INT_MAP_DYN_BYTES + pk_pad), dtype=torch.uint8, device=device
            ),
            "int_i16_slab": torch.zeros(
                (b_pad, V21U_INT_I16_HEADER + pk_pad), dtype=torch.int16, device=device
            ),
        }
        sbuf["int_u8_slab"][:, V21U_INT_MAP_DYN_BYTES:].fill_(V21U_PAD_SLOT_KIND)
        if include_priv:
            sbuf["priv_sets"] = torch.zeros((b_pad, V21U_PRIV_SLOTS), dtype=torch.int16, device=device)
            sbuf["priv_fp16_slab"] = torch.zeros((b_pad, V21U_PRIV_FP16_STRIDE), dtype=torch.float16, device=device)
        return sbuf

    def _get_or_alloc_host_stage(
        self, sbuf: dict[str, torch.Tensor], key: str, gpu_buf: torch.Tensor
    ) -> torch.Tensor | None:
        if gpu_buf.device.type != "cuda":
            return None
        hk = f"h_{key}"
        hb = sbuf.get(hk)
        if hb is None:
            hb = torch.empty(gpu_buf.shape, dtype=gpu_buf.dtype, pin_memory=True)
            sbuf[hk] = hb
        return hb

    def _copy_slab_field(
        self,
        sbuf: dict[str, torch.Tensor],
        key: str,
        dst_slice: torch.Tensor,
        src_slice: Any,
        rows: int,
        cols: int | None = None,
    ) -> None:
        t = _as_cpu_or_same_device(src_slice)
        if t.device == dst_slice.device:
            dst_slice.copy_(t, non_blocking=(dst_slice.device.type == "cuda"))
            return
        if dst_slice.device.type == "cuda" and t.device.type == "cpu" and not t.is_pinned():
            hb = self._get_or_alloc_host_stage(sbuf, key, sbuf[key])
            if hb is not None:
                h_slice = hb[:rows] if cols is None else hb[:rows, :cols]
                h_slice.copy_(t)
                dst_slice.copy_(h_slice, non_blocking=True)
                return
        dst_slice.copy_(t, non_blocking=(dst_slice.device.type == "cuda"))

    def _fill_static_slabs(
        self,
        sbuf: dict[str, torch.Tensor],
        slab_batch: dict[str, Any],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
        include_priv: bool,
    ) -> None:
        src_u8, src_i16 = _extract_int_slabs(slab_batch)
        fp16_w = V21U_FP16_STATE_HEADER + pk * V21U_SET_EXTRA
        self._copy_slab_field(
            sbuf, "fp16_slab", sbuf["fp16_slab"][:b, :fp16_w], slab_batch["fp16_slab"][:b, :fp16_w], b, fp16_w
        )
        if pk < pk_pad:
            sbuf["fp16_slab"][:b, fp16_w:].zero_()
        if b < b_pad:
            sbuf["fp16_slab"][b:b_pad].copy_(sbuf["fp16_slab"][0:1].expand(b_pad - b, -1))

        u8_w = V21U_INT_MAP_DYN_BYTES + pk
        self._copy_slab_field(sbuf, "int_u8_slab", sbuf["int_u8_slab"][:b, :u8_w], src_u8[:b, :u8_w], b, u8_w)
        if pk < pk_pad:
            sbuf["int_u8_slab"][:b, u8_w:].fill_(V21U_PAD_SLOT_KIND)
        if b < b_pad:
            sbuf["int_u8_slab"][b:b_pad].copy_(sbuf["int_u8_slab"][0:1].expand(b_pad - b, -1))

        i16_w = V21U_INT_I16_HEADER + pk
        self._copy_slab_field(sbuf, "int_i16_slab", sbuf["int_i16_slab"][:b, :i16_w], src_i16[:b, :i16_w], b, i16_w)
        if pk < pk_pad:
            sbuf["int_i16_slab"][:b, i16_w:].zero_()
        if b < b_pad:
            sbuf["int_i16_slab"][b:b_pad].copy_(sbuf["int_i16_slab"][0:1].expand(b_pad - b, -1))

        if include_priv:
            ps = slab_batch.get("priv_slab")
            if ps is None:
                raise ValueError("strict_v21_inputs: privileged call requires priv_slab!")
            self._copy_slab_field(sbuf, "priv_sets", sbuf["priv_sets"][:b], ps["priv_sets"][:b], b)
            self._copy_slab_field(sbuf, "priv_fp16_slab", sbuf["priv_fp16_slab"][:b], ps["priv_fp16_slab"][:b], b)
            if b < b_pad:
                sbuf["priv_sets"][b:b_pad].copy_(sbuf["priv_sets"][0:1].expand(b_pad - b, -1))
                sbuf["priv_fp16_slab"][b:b_pad].copy_(sbuf["priv_fp16_slab"][0:1].expand(b_pad - b, -1))

    def _to_device_batch(
        self, slab_batch: dict[str, Any], device: torch.device, include_priv: bool, include_opts: bool
    ) -> dict[str, Any]:
        nb = device.type == "cuda"
        src_u8, src_i16 = _extract_int_slabs(slab_batch)
        out: dict[str, Any] = {
            "fp16_slab": _to_tensor(slab_batch["fp16_slab"], device, non_blocking=nb),
            "int_slab": {
                "u8_slab": _to_tensor(src_u8, device, non_blocking=nb),
                "i16_slab": _to_tensor(src_i16, device, non_blocking=nb),
            },
        }
        if include_opts and slab_batch.get("opt_slab") is not None:
            oslab = slab_batch["opt_slab"]
            out["opt_slab"] = {
                "fp16": _to_tensor(oslab["fp16"], device, non_blocking=nb),
                "i16_slab": _to_tensor(oslab["i16_slab"], device, non_blocking=nb),
                "u8_slab": _to_tensor(oslab["u8_slab"], device, non_blocking=nb),
                "counts": _to_tensor(oslab["counts"], device, non_blocking=nb),
                "owner": _to_tensor(oslab["owner"], device, non_blocking=nb),
            }
        if include_priv:
            ps = slab_batch.get("priv_slab")
            if ps is None:
                raise ValueError("strict_v21_inputs: privileged call requires priv_slab!")
            out["priv_slab"] = {
                "priv_sets": _to_tensor(ps["priv_sets"], device, non_blocking=nb),
                "priv_fp16_slab": _to_tensor(ps["priv_fp16_slab"], device, non_blocking=nb),
            }
        return out

    def _stage_or_view_options(
        self, dev: torch.device, opt_slab: dict[str, Any], b: int, m: int
    ) -> dict[str, torch.Tensor]:
        gpu_view = _opt_slab_as_gpu_view(opt_slab, dev, b, m)
        if gpu_view is not None:
            return gpu_view
        arena = self._get_opt_arena(dev, init_cap=max(65536, m))
        return arena.stage(opt_slab, b, m)

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward_policy_only(
        self,
        slab_batch: dict[str, Any],
        device: torch.device | None = None,
        *,
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = device if device is not None else self.model.card_id.weight.device
        b, pk, m = _infer_slab_dims(slab_batch, pack_len_override=pack_len)
        if b <= 0 or m <= 0:
            return {
                "logp": torch.empty((0,), dtype=torch.float32, device=dev),
                "owner": torch.empty((0,), dtype=torch.int64, device=dev),
                "counts": torch.empty((max(0, b),), dtype=torch.int32, device=dev),
            }

        b_pad = _select_bucket(b, self.batch_buckets)
        pk_pad = _select_bucket(pk, self.pack_buckets)
        if self._can_use_graph(dev, self._pol_graph_disabled) and b_pad is not None and pk_pad is not None:
            key = (b_pad, pk_pad)
            try:
                entry = self._pol_buckets.get(key)
                if entry is None:
                    sbuf = self._alloc_static_slabs(dev, b_pad, pk_pad, include_priv=False)
                    self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=False)
                    pool, stream = self._get_pool_and_stream(dev)
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(stream), torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                    ):
                        for _ in range(self.warmup_iters):
                            _ = self.model.graph_encode_policy_trunk(
                                sbuf["fp16_slab"], sbuf["int_u8_slab"], sbuf["int_i16_slab"]
                            )
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                        ):
                            outs = self.model.graph_encode_policy_trunk(
                                sbuf["fp16_slab"], sbuf["int_u8_slab"], sbuf["int_i16_slab"]
                            )
                    entry = (g, sbuf, outs)
                    self._pol_buckets[key] = entry

                g, sbuf, outs = entry
                self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=False)
                g.replay()
                self.pol_graph_hits += 1
                s_cards, s_ctok, s_state, s_acells, s_aslots, s_ctx, s_ftok0, s_fcells0 = outs
                opt_t = self._stage_or_view_options(dev, slab_batch["opt_slab"], b, m)
                pub_mini = {"action_slots": s_aslots[:b], "context": s_ctx[:b]}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    res = self.model.score_options_v3(
                        opt_t,
                        pub_mini,
                        s_cards,
                        s_ctok[:b],
                        s_state[:b],
                        s_acells[:b],
                        compute_opt_pol=False,
                        flat_tok_pad0=s_ftok0,
                        flat_cells_pad0=s_fcells0,
                    )
                res["state"] = s_state[:b]
                res["actor_cells"] = s_acells[:b]
                res["owner"] = opt_t["owner"]
                res["counts"] = opt_t["counts"]
                return res
            except RuntimeError as exc:
                self._pol_graph_disabled = True
                self._last_error = str(exc)
                self._fallback_reasons["pol_graph_runtime_error"] += 1
        else:
            self._fallback_reasons[f"pol_{self._fallback_reason_for(dev, self._pol_graph_disabled, b_pad, pk_pad)}"] += 1

        self.pol_eager_fallbacks += 1
        tbatch = self._to_device_batch(slab_batch, dev, include_priv=False, include_opts=True)
        use_ac = self.use_bf16 and dev.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            out = self.model.forward_policy_only(tbatch, pack_len=pk)
        out["owner"] = tbatch["opt_slab"]["owner"]
        out["counts"] = tbatch["opt_slab"]["counts"]
        return out

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward_joint_pqv(
        self,
        slab_batch: dict[str, Any],
        *,
        value_head: str = "rl",
        device: torch.device | None = None,
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = device if device is not None else self.model.card_id.weight.device
        b, pk, m = _infer_slab_dims(slab_batch, pack_len_override=pack_len)
        if b <= 0 or m <= 0:
            return {
                "logp": torch.empty((0,), dtype=torch.float32, device=dev),
                "v_win": torch.empty((max(0, b),), dtype=torch.float32, device=dev),
                "v_mgn": torch.empty((max(0, b),), dtype=torch.float32, device=dev),
                "v_win_std": torch.empty((max(0, b),), dtype=torch.float32, device=dev),
                "owner": torch.empty((0,), dtype=torch.int64, device=dev),
                "counts": torch.empty((max(0, b),), dtype=torch.int32, device=dev),
            }

        b_pad = _select_bucket(b, self.batch_buckets)
        pk_pad = _select_bucket(pk, self.pack_buckets)
        if value_head == "rl" and self._can_use_graph(dev, self._joint_graph_disabled) and b_pad is not None and pk_pad is not None:
            key = (b_pad, pk_pad, value_head)
            try:
                entry = self._joint_buckets.get(key)
                if entry is None:
                    sbuf = self._alloc_static_slabs(dev, b_pad, pk_pad, include_priv=True)
                    self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=True)
                    pool, stream = self._get_pool_and_stream(dev)
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(stream), torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                    ):
                        for _ in range(self.warmup_iters):
                            _ = self.model.graph_encode_joint_pqv_trunk(
                                sbuf["fp16_slab"],
                                sbuf["int_u8_slab"],
                                sbuf["int_i16_slab"],
                                sbuf["priv_sets"],
                                sbuf["priv_fp16_slab"],
                                value_head=value_head,
                            )
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                        ):
                            outs = self.model.graph_encode_joint_pqv_trunk(
                                sbuf["fp16_slab"],
                                sbuf["int_u8_slab"],
                                sbuf["int_i16_slab"],
                                sbuf["priv_sets"],
                                sbuf["priv_fp16_slab"],
                                value_head=value_head,
                            )
                    entry = (g, sbuf, outs)
                    self._joint_buckets[key] = entry

                g, sbuf, outs = entry
                self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=True)
                g.replay()
                self.joint_graph_hits += 1
                s_cards, s_ctok, s_state, s_acells, s_aslots, s_ctx, s_ftok0, s_fcells0, s_vw, s_vm, s_vs = outs
                opt_t = self._stage_or_view_options(dev, slab_batch["opt_slab"], b, m)
                pub_mini = {"action_slots": s_aslots[:b], "context": s_ctx[:b]}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    res = self.model.score_options_v3(
                        opt_t,
                        pub_mini,
                        s_cards,
                        s_ctok[:b],
                        s_state[:b],
                        s_acells[:b],
                        compute_opt_pol=False,
                        flat_tok_pad0=s_ftok0,
                        flat_cells_pad0=s_fcells0,
                    )
                res["v_win"] = s_vw[:b].clone()
                res["v_mgn"] = s_vm[:b].clone()
                res["v_win_std"] = s_vs[:b].clone()
                res["state"] = s_state[:b]
                res["actor_cells"] = s_acells[:b]
                res["owner"] = opt_t["owner"]
                res["counts"] = opt_t["counts"]
                return res
            except RuntimeError as exc:
                self._joint_graph_disabled = True
                self._last_error = str(exc)
                self._fallback_reasons["joint_graph_runtime_error"] += 1
        else:
            self._fallback_reasons[
                f"joint_{self._fallback_reason_for(dev, self._joint_graph_disabled, b_pad, pk_pad)}"
            ] += 1

        self.joint_eager_fallbacks += 1
        inc_priv = value_head != "obs"
        tbatch = self._to_device_batch(slab_batch, dev, include_priv=inc_priv, include_opts=True)
        use_ac = self.use_bf16 and dev.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            out = self.model.forward_joint_pqv(tbatch, pack_len=pk, value_head=value_head)
        out["owner"] = tbatch["opt_slab"]["owner"]
        out["counts"] = tbatch["opt_slab"]["counts"]
        return out

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward_rollout_v21(
        self,
        batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        value_head: str = "rl",
        need_value: bool = True,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        dev = device if device is not None else self.model.card_id.weight.device
        b, pk, m = _infer_slab_dims(batch, pack_len_override=pack_len)
        want_val = bool(need_value and (value_head == "obs" or batch.get("priv_slab") is not None))
        if b <= 0 or m <= 0:
            empty_lp = torch.empty((0,), dtype=torch.float32, device=dev)
            if want_val:
                empty_v = torch.empty((max(0, b),), dtype=torch.float32, device=dev)
                return empty_lp, empty_v, empty_v.clone()
            return empty_lp, None, None
        if want_val:
            res = self.forward_joint_pqv(batch, value_head=value_head, device=dev, pack_len=pk)
            return res["logp"].float(), res["v_win"].float(), res["v_mgn"].float()
        res = self.forward_policy_only(batch, device=dev, pack_len=pk)
        return res["logp"].float(), None, None

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward_value_only(
        self,
        slab_batch: dict[str, Any],
        *,
        value_head: str = "rl",
        device: torch.device | None = None,
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Static-graphed value forward supporting BOTH `value_head='rl'` (`include_priv=True`)
        and zero-leak `value_head='obs'` (`include_priv=False`, 3P/4P `v10-MP` leaves!)."""
        dev = device if device is not None else self.model.card_id.weight.device
        b, pk, _m = _infer_slab_dims(slab_batch, pack_len_override=pack_len)
        if b <= 0:
            empty = torch.empty((0,), dtype=torch.float32, device=dev)
            return {"v_win": empty, "v_mgn": empty.clone(), "v_win_std": empty.clone()}
        inc_priv = value_head != "obs"
        b_pad = _select_bucket(b, self.batch_buckets)
        pk_pad = _select_bucket(pk, self.pack_buckets)
        if self._can_use_graph(dev, self._val_graph_disabled) and b_pad is not None and pk_pad is not None:
            key = (b_pad, pk_pad, value_head)
            try:
                entry = self._val_buckets.get(key)
                if entry is None:
                    sbuf = self._alloc_static_slabs(dev, b_pad, pk_pad, include_priv=inc_priv)
                    self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=inc_priv)
                    static_in: dict[str, Any] = {
                        "fp16_slab": sbuf["fp16_slab"],
                        "int_slab": {"u8_slab": sbuf["int_u8_slab"], "i16_slab": sbuf["int_i16_slab"]},
                    }
                    if inc_priv:
                        static_in["priv_slab"] = {
                            "priv_sets": sbuf["priv_sets"],
                            "priv_fp16_slab": sbuf["priv_fp16_slab"],
                        }
                    pool, stream = self._get_pool_and_stream(dev)
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(stream), torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                    ):
                        for _ in range(self.warmup_iters):
                            _ = self.model.forward_value_only(static_in, pack_len=pk_pad, value_head=value_head)
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False
                        ):
                            vo = self.model.forward_value_only(static_in, pack_len=pk_pad, value_head=value_head)
                            outs = (vo["v_win"], vo["v_mgn"], vo["v_win_std"])
                    entry = (g, sbuf, outs)
                    self._val_buckets[key] = entry

                g, sbuf, outs = entry
                self._fill_static_slabs(sbuf, slab_batch, b, pk, b_pad, pk_pad, include_priv=inc_priv)
                g.replay()
                self.val_graph_hits += 1
                s_vw, s_vm, s_vs = outs
                return {
                    "v_win": s_vw[:b].clone(),
                    "v_mgn": s_vm[:b].clone(),
                    "v_win_std": s_vs[:b].clone(),
                }
            except RuntimeError as exc:
                self._val_graph_disabled = True
                self._last_error = str(exc)
                self._fallback_reasons["val_graph_runtime_error"] += 1
        else:
            self._fallback_reasons[
                f"val_{self._fallback_reason_for(dev, self._val_graph_disabled, b_pad, pk_pad)}"
            ] += 1

        self.val_eager_fallbacks += 1
        tbatch = self._to_device_batch(slab_batch, dev, include_priv=inc_priv, include_opts=False)
        use_ac = self.use_bf16 and dev.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            return self.model.forward_value_only(tbatch, pack_len=pk, value_head=value_head)

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward_obs_value(
        self,
        slab_batch: dict[str, Any],
        *,
        device: torch.device | None = None,
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly public zero-leak `V_obs` evaluation (NEVER stages `priv_slab`!)."""
        return self.forward_value_only(slab_batch, value_head="obs", device=device, pack_len=pack_len)


__all__ = ["Arkos22OptionArena", "Arkos22GraphRunner"]
