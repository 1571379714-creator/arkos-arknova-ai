#!/usr/bin/env python3
"""MacroSearch v5.0: Native `torch.cuda.CUDAGraph` / ROCm HIP Graph Static-Bucketed Runner
for `FastArkNovaPPONet` (`M5-v4-20M`: `max_seats=2`, `use_v19_map_features=True`, `CountSetV3`,
`HexStateFiLM`, `privileged_value=True`, `use_aux_heads=True`, `use_inc_aux=True`).

Upgrades vs `u19-v43`:
  1. Configurable `allow_rocm: bool = False` (wired to `--allow-rocm` CLI flag) with automatic
     safe eager fallback if ROCm/HIP Graph capture or replay raises a `RuntimeError`.
  2. Fixes MoE / trunk dispatch by routing through `_encode_state_full` + `_run_policy_trunk`
     instead of calling `policy_trunk(inputs)` directly.
  3. Adds static-bucketed `encode_value_trunk` and clean `forward_value_with_aux` returning
     `(v_win, v_mgn, aux_inc_world, aux_binary)` using a shared per-device graph memory pool
     so BOTH `PolicyOnly` and `ValueOnly` batches can run inside static CUDA/HIP Graphs.
  4. Keeps ragged `_score_options(...)` strictly outside graphs and preserves full backward
     compatibility with `obs_only=True` guardrail (never silently falling back to `V_world`).
"""
from __future__ import annotations

import sys
from collections import Counter
from typing import Any

import numpy as np
import torch


def _select_bucket(val: int, buckets: tuple[int, ...]) -> int | None:
    for b in buckets:
        if val <= b:
            return b
    return None


def _resolve_pad_slot_kind(model: Any) -> int:
    n_sl = getattr(model, "_n_set_slices", None)
    if n_sl is not None:
        return int(n_sl)
    max_seats = int(getattr(model, "max_seats", 2))
    try:
        from arknova.rl import encode

        return int(len(encode.set_slices(max_seats)))
    except Exception:
        # 2 global slices (display, base_projects) + 3 per-seat slices (hand, zoo, final)
        return 2 + 3 * max_seats


def _assert_obs_value_supported(model: Any, obs_only: bool) -> None:
    if not obs_only:
        return
    if (
        (not getattr(model, "use_obs_value", False))
        or getattr(model, "obs_value_trunk", None) is None
        or getattr(model, "obs_val_head", None) is None
        or getattr(model, "obs_mgn_head", None) is None
    ):
        raise ValueError(
            "obs_only=True requested on FastArkNovaPPONet without obs_value_trunk "
            "(refusing silent fallback to privileged V_world!)"
        )


def _resolve_effective_vrank(model: Any, apply_vrank: bool | None, obs_only: bool) -> bool:
    """Resolve effective `apply_vrank` flag for Plan 3 (`vrank_mlp`) with fail-fast guard.

    - Refuses `apply_vrank=True` on models without `use_vrank_head=True` / `vrank_mlp`.
    - Always returns `False` when `obs_only=True` (`vrank_mlp` is privileged `V_world`-only).
    - Reads `model.apply_vrank` dynamically when `apply_vrank is None` so bucket keys never go stale.
    """
    has_vrank = bool(
        getattr(model, "use_vrank_head", False) and getattr(model, "vrank_mlp", None) is not None
    )
    if apply_vrank is True and not has_vrank:
        raise ValueError(
            "apply_vrank=True requested on FastArkNovaPPONet without use_vrank_head=True / vrank_mlp "
            "(refusing silent fallback!)"
        )
    if obs_only or (not has_vrank):
        return False
    return bool(getattr(model, "apply_vrank", True)) if apply_vrank is None else bool(apply_vrank)


def _resolve_effective_vsearch(model: Any, use_vsearch: bool | None, obs_only: bool) -> bool:
    """Resolve effective `use_vsearch` flag for M2 calibrated search-value head with fail-fast guard.

    - Refuses `use_vsearch=True` on models without `use_vsearch_head=True` / `vsearch_*` heads.
    - Always returns `False` when `obs_only=True` (`vsearch_*` is privileged `V_world`-only).
    - Reads `model.use_vsearch` dynamically when `use_vsearch is None` so bucket keys never go stale.
    """
    has_vs = bool(
        getattr(model, "use_vsearch_head", False)
        and getattr(model, "vsearch_val_head", None) is not None
        and getattr(model, "vsearch_mgn_head", None) is not None
    )
    if use_vsearch is True and not has_vs:
        raise ValueError(
            "use_vsearch=True requested on FastArkNovaPPONet without use_vsearch_head=True / vsearch_* heads "
            "(refusing silent fallback!)"
        )
    if obs_only or (not has_vs):
        return False
    return bool(getattr(model, "use_vsearch", False)) if use_vsearch is None else bool(use_vsearch)


class _DirectOptionArena:
    """Reusable GPU option staging buffers eliminating 8 dynamic allocations per PolicyOnly batch."""

    def __init__(self, device: torch.device, opt_num_dim: int, init_cap: int = 65536) -> None:
        self.device = device
        self.opt_num_dim = int(opt_num_dim)
        self.cap = 0
        self.counts_cap = 0
        self.counts = torch.empty((0,), dtype=torch.int32, device=device)
        self._alloc(max(4096, int(init_cap)))

    def _alloc(self, cap: int) -> None:
        c = ((int(cap) + 4095) // 4096) * 4096
        d = self.device
        self.cap = c
        self.option_words = torch.empty((c, 3), dtype=torch.int16, device=d)
        self.option_cards = torch.empty((c, 5), dtype=torch.int16, device=d)
        self.option_numbers = torch.empty((c, self.opt_num_dim), dtype=torch.float32, device=d)
        self.option_cell_ids = torch.empty((c, 5), dtype=torch.uint8, device=d)
        self.option_packed_slots = torch.empty((c, 5), dtype=torch.int16, device=d)
        self.option_build_cat = torch.empty((c,), dtype=torch.uint8, device=d)
        self.owner_i32 = torch.empty((c,), dtype=torch.int32, device=d)

    def stage_from_pinned(self, buf: Any, n: int, m: int) -> dict[str, torch.Tensor]:
        if m > self.cap:
            self._alloc(max(m, int(self.cap * 1.4)))
        if n > self.counts_cap:
            self.counts_cap = max(n, 4096)
            self.counts = torch.empty((self.counts_cap,), dtype=torch.int32, device=self.device)
        self.counts[:n].copy_(buf.counts[:n], non_blocking=True)
        self.option_words[:m].copy_(buf.option_words[:m], non_blocking=True)
        self.option_cards[:m].copy_(buf.option_cards[:m], non_blocking=True)
        self.option_numbers[:m].copy_(buf.option_numbers[:m], non_blocking=True)
        self.option_cell_ids[:m].copy_(buf.option_cell_ids[:m], non_blocking=True)
        self.option_packed_slots[:m].copy_(buf.option_packed_slots[:m], non_blocking=True)
        self.option_build_cat[:m].copy_(buf.option_build_cat[:m], non_blocking=True)
        self.owner_i32[:m].copy_(buf.owner[:m], non_blocking=True)
        return {
            "counts": self.counts[:n],
            "option_words": self.option_words[:m],
            "option_cards": self.option_cards[:m],
            "option_numbers": self.option_numbers[:m],
            "option_cell_ids": self.option_cell_ids[:m],
            "option_packed_slots": self.option_packed_slots[:m],
            "option_build_cat": self.option_build_cat[:m],
            "owner": self.owner_i32[:m],
        }


class CudaGraphPolicyRunner:
    """Native `torch.cuda.CUDAGraph` / HIP Graph static-bucketed wrapper for `FastArkNovaPPONet`.

    Supports BOTH:
      - `encode_policy_trunk` / `forward_policy_only` (98%-hot `PolicyOnly` rollout batches)
      - `encode_value_trunk` / `forward_value_with_aux` (`ValueOnly` leaves & Stage-0 root probes)
    """

    def __init__(
        self,
        model: Any,
        batch_buckets: tuple[int, ...] = (
            16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096
        ),
        pack_buckets: tuple[int, ...] = (32, 48, 64, 80, 96, 112, 128, 176, 224, 288, 352),
        use_bf16: bool = True,
        warmup_iters: int = 3,
        allow_rocm: bool = False,
        capture_value_graph: bool = True,
    ) -> None:
        self.model = model
        self.batch_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in batch_buckets if int(x) > 0}))
        self.pack_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in pack_buckets if int(x) > 0}))
        self.use_bf16 = bool(use_bf16)
        self.warmup_iters = max(1, int(warmup_iters))
        self.allow_rocm = bool(allow_rocm)
        self.capture_value_graph = bool(capture_value_graph)
        self._is_rocm = bool(getattr(torch.version, "hip", None))
        self.pad_slot_kind = _resolve_pad_slot_kind(model)

        # Automatic safe eager fallback latches if ROCm/HIP or CUDA graph capture errors out
        self._policy_graph_disabled: bool = False
        self._value_graph_disabled: bool = False
        self._last_capture_error: str | None = None

        # Shared CUDA/HIP Graph memory pool per device (avoids per-bucket intermediate scratch VRAM)
        self._graph_pools: dict[int, Any] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._opt_arenas: dict[tuple[int, int], _DirectOptionArena] = {}

        # Policy buckets: key -> (graph, static_inputs, (cards, card_tok, state, actor_cells))
        self._buckets: dict[
            tuple[Any, ...],
            tuple[
                torch.cuda.CUDAGraph,
                dict[str, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            ],
        ] = {}

        # Value+Aux buckets: key -> (graph, static_inputs, (v_win, v_mgn, aux_inc, aux_bin))
        self._value_buckets: dict[
            tuple[Any, ...],
            tuple[
                torch.cuda.CUDAGraph,
                dict[str, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
            ],
        ] = {}

        self.graph_hits: int = 0
        self.eager_fallbacks: int = 0
        self._fallback_reasons: Counter[str] = Counter()

        self.value_graph_hits: int = 0
        self.value_eager_fallbacks: int = 0
        self._value_fallback_reasons: Counter[str] = Counter()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "hip_graph" if self._is_rocm else "cuda_graph",
            "is_rocm": self._is_rocm,
            "allow_rocm": self.allow_rocm,
            "capture_value_graph": self.capture_value_graph,
            "policy_graph_disabled": self._policy_graph_disabled,
            "value_graph_disabled": self._value_graph_disabled,
            "last_capture_error": self._last_capture_error,
            "pad_slot_kind": int(self.pad_slot_kind),
            "graph_hits": int(self.graph_hits),
            "eager_fallbacks": int(self.eager_fallbacks),
            "compiled_buckets": sorted(
                {(int(k[0]), int(k[1]), k[2], int(k[8])) for k in self._buckets},
                key=lambda x: (x[3], x[0], x[1], -1 if x[2] is None else int(x[2])),
            ),
            "fallback_reasons": dict(self._fallback_reasons),
            "value_graph_hits": int(self.value_graph_hits),
            "value_eager_fallbacks": int(self.value_eager_fallbacks),
            "value_compiled_buckets": sorted(
                {
                    (
                        int(k[0]),   # b_pad
                        int(k[1]),   # pk_pad
                        k[2],        # cur_fb
                        int(k[8]),   # max_seats
                        bool(k[11]), # obs_only (RT-79: k[9] is v20_g_dim, k[10] is pub_h_dim!)
                        bool(k[-2]) if len(k) > 15 else False,
                        bool(k[-1]) if len(k) > 14 else False,
                    )
                    for k in self._value_buckets
                },
                key=lambda x: (x[3], int(x[4]), int(x[5]), int(x[6]), x[0], x[1], -1 if x[2] is None else int(x[2])),
            ),
            "value_fallback_reasons": dict(self._value_fallback_reasons),
        }

    def _record_fallback(self, reason: str) -> None:
        self.eager_fallbacks += 1
        self._fallback_reasons[reason] += 1

    def _record_value_fallback(self, reason: str) -> None:
        self.value_eager_fallbacks += 1
        self._value_fallback_reasons[reason] += 1

    def _run_eager_policy_core(
        self, sbuf: dict[str, torch.Tensor], pk_pad: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exact MoE-safe `_encode_state_full + _run_policy_trunk` core."""
        if hasattr(self.model, "_encode_state_full") and hasattr(self.model, "_run_policy_trunk"):
            cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self.model._encode_state_full(
                sbuf, pack_len=pk_pad
            )
            if getattr(self.model, "pol_v20_side", None) is not None:
                state = self.model._run_policy_trunk(inputs, moe_gates, batch=sbuf)
            else:
                state = self.model._run_policy_trunk(inputs, moe_gates)
        else:
            cards, card_tok, inputs, actor_cells, p_opt_slots = self.model._encode_state(
                sbuf, pack_len=pk_pad
            )
            state = self.model.policy_trunk(inputs)
        return cards, card_tok, state, actor_cells, p_opt_slots

    def _run_eager_value_core(
        self,
        sbuf: dict[str, torch.Tensor],
        pk_pad: int | None,
        *,
        obs_only: bool,
        return_inc_aux: bool,
        return_aux_binary: bool,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Exact `V_world` (+ optional `vsearch_*` / `vrank_mlp`) / `V_obs` + aux forward core."""
        _assert_obs_value_supported(self.model, obs_only)
        eff_vrank = _resolve_effective_vrank(self.model, apply_vrank, obs_only)
        eff_vsearch = _resolve_effective_vsearch(self.model, use_vsearch, obs_only)
        cards, _card_tok, inputs, _actor_cells, _ = self.model._encode_state(sbuf, pack_len=pk_pad)
        if obs_only:
            # RT-67: Always route through `_run_obs_value_trunk(inputs, batch=sbuf)` so `obs_val_v20_side` is active!
            if hasattr(self.model, "_run_obs_value_trunk"):
                o_state = self.model._run_obs_value_trunk(inputs, batch=sbuf)
            else:
                o_state = self.model.obs_value_trunk(inputs)
            v_win, v_mgn = self.model.value_from_logits(
                self.model.obs_val_head(o_state), self.model.obs_mgn_head(o_state), batch=sbuf
            )
            aux_inc = (
                self.model.aux_inc_obs(o_state).float()
                if (
                    return_inc_aux
                    and getattr(self.model, "use_inc_aux", False)
                    and getattr(self.model, "aux_inc_obs", None) is not None
                )
                else None
            )
            return v_win, v_mgn, aux_inc, None

        v_state = self.model._encode_value_state(sbuf, cards, inputs, use_vsearch=eff_vsearch)
        if hasattr(self.model, "eval_world_value_heads"):
            v_win, v_mgn = self.model.eval_world_value_heads(
                v_state, batch=sbuf, use_vsearch=eff_vsearch, apply_vrank=eff_vrank
            )
        else:
            v_win, v_mgn = self.model.value_from_logits(
                self.model.val_head(v_state), self.model.mgn_head(v_state), batch=sbuf
            )
            if hasattr(self.model, "apply_vrank_delta"):
                v_win = self.model.apply_vrank_delta(v_win, v_state, apply_vrank=eff_vrank)
        aux_inc = (
            self.model.aux_inc_world(v_state).float()
            if (
                return_inc_aux
                and getattr(self.model, "use_inc_aux", False)
                and getattr(self.model, "aux_inc_world", None) is not None
            )
            else None
        )
        aux_bin = (
            torch.sigmoid(self.model.aux_binary(v_state).float())
            if (
                return_aux_binary
                and getattr(self.model, "use_aux_heads", False)
                and getattr(self.model, "aux_binary", None) is not None
            )
            else None
        )
        return v_win, v_mgn, aux_inc, aux_bin

    def _fill_static_public_from_pinned(
        self,
        sbuf: dict[str, torch.Tensor],
        buf: Any,
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
    ) -> None:
        """Zero-alloc direct async H2D from `PinnedStagingBuffer` into static Graph `sbuf`."""
        for k in ("scalars", "context", "maps_dyn", "maps_bid"):
            src = getattr(buf, k)[:b]
            dst = sbuf[k]
            dst[:b].copy_(src, non_blocking=True)
            if b < b_pad:
                dst[b:b_pad].copy_(dst[0:1].expand(b_pad - b, *dst.shape[1:]))
        for k in ("v20_global", "pub_history"):
            if k in sbuf:
                src_t = getattr(buf, k, None)
                if src_t is not None:
                    dst = sbuf[k]
                    dst[:b].copy_(src_t[:b], non_blocking=True)
                    if b < b_pad:
                        dst[b:b_pad].copy_(dst[0:1].expand(b_pad - b, *dst.shape[1:]))

        se_dim = int(buf.se_dim)
        src_ids = buf.packed_card_ids[: b * pk].view(b, pk)
        src_ext = buf.packed_set_extras[: b * pk * se_dim].view(b, pk, se_dim)
        src_kind = buf.packed_slot_kind[: b * pk].view(b, pk)

        dst_ids = sbuf["packed_card_ids"]
        dst_ext = sbuf["packed_set_extras"]
        dst_kind = sbuf["packed_slot_kind"]

        dst_ids[:b, :pk].copy_(src_ids, non_blocking=True)
        dst_ext[:b, :pk].copy_(src_ext, non_blocking=True)
        dst_kind[:b, :pk].copy_(src_kind, non_blocking=True)

        if b < b_pad:
            rem = b_pad - b
            dst_ids[b:b_pad, :pk].copy_(dst_ids[0:1, :pk].expand(rem, pk))
            dst_ext[b:b_pad, :pk].copy_(dst_ext[0:1, :pk].expand(rem, pk, se_dim))
            dst_kind[b:b_pad, :pk].copy_(dst_kind[0:1, :pk].expand(rem, pk))

        if pk < pk_pad:
            dst_ids[:, pk:pk_pad].zero_()
            dst_ext[:, pk:pk_pad].zero_()
            dst_kind[:, pk:pk_pad].fill_(self.pad_slot_kind)

    def _fill_static_value_from_pinned(
        self,
        sbuf: dict[str, torch.Tensor],
        buf: Any,
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
        *,
        include_priv: bool,
    ) -> None:
        self._fill_static_public_from_pinned(sbuf, buf, b, pk, b_pad, pk_pad)
        if include_priv:
            for k in ("priv_sets", "priv_positions", "priv_scalars"):
                src = getattr(buf, k)[:b]
                dst = sbuf[k]
                dst[:b].copy_(src, non_blocking=True)
                if b < b_pad:
                    dst[b:b_pad].copy_(dst[0:1].expand(b_pad - b, *dst.shape[1:]))

    def _get_opt_arena(self, device: torch.device, opt_num_dim: int, init_cap: int) -> _DirectOptionArena:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        akey = (dev_idx, int(opt_num_dim))
        arena = self._opt_arenas.get(akey)
        if arena is None:
            arena = _DirectOptionArena(device, int(opt_num_dim), init_cap=max(65536, int(init_cap)))
            self._opt_arenas[akey] = arena
        return arena

    def _fill_static_public_bucket(
        self,
        sbuf: dict[str, torch.Tensor],
        tbatch: dict[str, torch.Tensor],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
    ) -> None:
        # 1. Fixed-width per-row tensors: copy [:b] and replicate row 0 into [b:b_pad]
        for k in ("scalars", "context", "maps_dyn", "maps_bid"):
            src = tbatch[k][:b]
            dst = sbuf[k]
            dst[:b].copy_(src)
            if b < b_pad:
                dst[b:b_pad].copy_(src[0:1].expand(b_pad - b, *src.shape[1:]))
        for k in ("v20_global", "pub_history"):
            if k in sbuf:
                src = tbatch[k][:b]
                dst = sbuf[k]
                dst[:b].copy_(src)
                if b < b_pad:
                    dst[b:b_pad].copy_(src[0:1].expand(b_pad - b, *src.shape[1:]))

        # 2. Packed card tensors: copy [:b, :pk], replicate row 0 into [b:b_pad, :pk],
        #    and fill tail columns [:, pk:pk_pad] with exact zero / pad_slot_kind sentinels.
        src_ids = tbatch["packed_card_ids"][:b, :pk]
        src_ext = tbatch["packed_set_extras"][:b, :pk]
        src_kind = tbatch["packed_slot_kind"][:b, :pk]

        dst_ids = sbuf["packed_card_ids"]
        dst_ext = sbuf["packed_set_extras"]
        dst_kind = sbuf["packed_slot_kind"]

        dst_ids[:b, :pk].copy_(src_ids)
        dst_ext[:b, :pk].copy_(src_ext)
        dst_kind[:b, :pk].copy_(src_kind)

        if b < b_pad:
            rem = b_pad - b
            dst_ids[b:b_pad, :pk].copy_(src_ids[0:1].expand(rem, pk))
            dst_ext[b:b_pad, :pk].copy_(src_ext[0:1].expand(rem, pk, src_ext.shape[2]))
            dst_kind[b:b_pad, :pk].copy_(src_kind[0:1].expand(rem, pk))

        if pk < pk_pad:
            dst_ids[:, pk:pk_pad].zero_()
            dst_ext[:, pk:pk_pad].zero_()
            dst_kind[:, pk:pk_pad].fill_(self.pad_slot_kind)

    def _fill_static_value_bucket(
        self,
        sbuf: dict[str, torch.Tensor],
        tbatch: dict[str, torch.Tensor],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
        *,
        include_priv: bool,
    ) -> None:
        self._fill_static_public_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad)
        if include_priv:
            for k in ("priv_sets", "priv_positions", "priv_scalars"):
                src = tbatch[k][:b]
                dst = sbuf[k]
                dst[:b].copy_(src)
                if b < b_pad:
                    dst[b:b_pad].copy_(src[0:1].expand(b_pad - b, *src.shape[1:]))

    def _alloc_static_public_buf(
        self, tbatch: dict[str, torch.Tensor], b_pad: int, pk_pad: int
    ) -> dict[str, torch.Tensor]:
        device = tbatch["scalars"].device
        n_scalars = int(tbatch["scalars"].shape[1])
        se_dim = int(tbatch["packed_set_extras"].shape[2])
        se_dtype = tbatch["packed_set_extras"].dtype
        max_seats = int(tbatch["maps_dyn"].shape[1])
        n_cells = int(tbatch["maps_dyn"].shape[2])
        cell_dim = int(tbatch["maps_dyn"].shape[3])
        sbuf: dict[str, torch.Tensor] = {
            "scalars": torch.zeros((b_pad, n_scalars), dtype=tbatch["scalars"].dtype, device=device),
            "context": torch.zeros((b_pad, 2), dtype=tbatch["context"].dtype, device=device),
            "packed_card_ids": torch.zeros(
                (b_pad, pk_pad), dtype=tbatch["packed_card_ids"].dtype, device=device
            ),
            "packed_set_extras": torch.zeros((b_pad, pk_pad, se_dim), dtype=se_dtype, device=device),
            "packed_slot_kind": torch.full(
                (b_pad, pk_pad),
                self.pad_slot_kind,
                dtype=tbatch["packed_slot_kind"].dtype,
                device=device,
            ),
            "maps_dyn": torch.zeros(
                (b_pad, max_seats, n_cells, cell_dim),
                dtype=tbatch["maps_dyn"].dtype,
                device=device,
            ),
            "maps_bid": torch.zeros(
                (b_pad, max_seats), dtype=tbatch["maps_bid"].dtype, device=device
            ),
        }
        for k in ("v20_global", "pub_history"):
            if k in tbatch:
                sbuf[k] = torch.zeros(
                    (b_pad, int(tbatch[k].shape[1])), dtype=tbatch[k].dtype, device=device
                )
        return sbuf

    def _get_pool_and_stream(self, device: torch.device) -> tuple[Any, torch.cuda.Stream]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if dev_idx not in self._capture_streams:
            self._capture_streams[dev_idx] = torch.cuda.Stream(device=device)
        if dev_idx not in self._graph_pools:
            self._graph_pools[dev_idx] = torch.cuda.graph_pool_handle()
        return self._graph_pools[dev_idx], self._capture_streams[dev_idx]

    def _capture_policy_bucket(
        self,
        key: tuple[Any, ...],
        tbatch: dict[str, torch.Tensor],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
    ) -> tuple[
        torch.cuda.CUDAGraph,
        dict[str, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        device = tbatch["scalars"].device
        with torch.inference_mode(False), torch.no_grad():
            sbuf = self._alloc_static_public_buf(tbatch, b_pad, pk_pad)
            # Populate with live valid data BEFORE warmup & capture (valid board/card IDs for v19!)
            self._fill_static_public_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad)

            pool, cap_stream = self._get_pool_and_stream(device)
            cur_stream = torch.cuda.current_stream(device)

            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    for _ in range(self.warmup_iters):
                        _ = self._run_eager_policy_core(sbuf, pk_pad)
            cur_stream.wait_stream(cap_stream)

            g = torch.cuda.CUDAGraph()
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    c, ct, st, ac, _ = self._run_eager_policy_core(sbuf, pk_pad)
                    static_outs = (c, ct, st, ac)
            cur_stream.wait_stream(cap_stream)

        entry = (g, sbuf, static_outs)
        self._buckets[key] = entry
        return entry

    def _capture_value_bucket(
        self,
        key: tuple[Any, ...],
        tbatch: dict[str, torch.Tensor],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
        *,
        obs_only: bool,
        include_priv: bool,
        return_inc_aux: bool,
        return_aux_binary: bool,
        apply_vrank: bool,
        use_vsearch: bool = False,
    ) -> tuple[
        torch.cuda.CUDAGraph,
        dict[str, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]:
        device = tbatch["scalars"].device
        with torch.inference_mode(False), torch.no_grad():
            sbuf = self._alloc_static_public_buf(tbatch, b_pad, pk_pad)
            if include_priv:
                priv_slots = int(tbatch["priv_sets"].shape[1])
                priv_sc_dim = int(tbatch["priv_scalars"].shape[1])
                sbuf["priv_sets"] = torch.zeros(
                    (b_pad, priv_slots), dtype=tbatch["priv_sets"].dtype, device=device
                )
                sbuf["priv_positions"] = torch.zeros(
                    (b_pad, priv_slots, 1), dtype=tbatch["priv_positions"].dtype, device=device
                )
                sbuf["priv_scalars"] = torch.zeros(
                    (b_pad, priv_sc_dim), dtype=tbatch["priv_scalars"].dtype, device=device
                )
            self._fill_static_value_bucket(
                sbuf, tbatch, b, pk, b_pad, pk_pad, include_priv=include_priv
            )

            pool, cap_stream = self._get_pool_and_stream(device)
            cur_stream = torch.cuda.current_stream(device)

            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    for _ in range(self.warmup_iters):
                        _ = self._run_eager_value_core(
                            sbuf,
                            pk_pad,
                            obs_only=obs_only,
                            return_inc_aux=return_inc_aux,
                            return_aux_binary=return_aux_binary,
                            apply_vrank=apply_vrank,
                            use_vsearch=use_vsearch,
                        )
            cur_stream.wait_stream(cap_stream)

            g = torch.cuda.CUDAGraph()
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    static_outs = self._run_eager_value_core(
                        sbuf,
                        pk_pad,
                        obs_only=obs_only,
                        return_inc_aux=return_inc_aux,
                        return_aux_binary=return_aux_binary,
                        apply_vrank=apply_vrank,
                        use_vsearch=use_vsearch,
                    )
            cur_stream.wait_stream(cap_stream)

        entry = (g, sbuf, static_outs)
        self._value_buckets[key] = entry
        return entry

    def _can_use_graph(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None,
        *,
        for_value: bool = False,
        style_id: int | torch.Tensor | None = None,
        include_priv: bool = False,
    ) -> tuple[bool, str, int, int, int, int]:
        if getattr(self.model, "training", False):
            return False, "model_training", 0, 0, 0, 0
        if "packed_card_ids" not in tbatch:
            return False, "unpacked_batch", 0, 0, 0, 0
        scalars = tbatch["scalars"]
        if scalars.device.type != "cuda":
            return False, "non_cuda_device", 0, 0, 0, 0
        if self._is_rocm and not self.allow_rocm:
            return False, "rocm_graph_disabled", 0, 0, 0, 0
        if for_value:
            if not self.capture_value_graph:
                return False, "value_graph_disabled", 0, 0, 0, 0
            if self._value_graph_disabled:
                return False, "rocm_capture_failed" if self._is_rocm else "graph_capture_failed", 0, 0, 0, 0
            if include_priv and not all(
                k in tbatch for k in ("priv_sets", "priv_positions", "priv_scalars")
            ):
                return False, "missing_priv_tensors", 0, 0, 0, 0
        else:
            if self._policy_graph_disabled:
                return False, "rocm_capture_failed" if self._is_rocm else "graph_capture_failed", 0, 0, 0, 0
            if style_id is not None and not hasattr(self.model, "_apply_style_film"):
                return False, "unsupported_style_id", 0, 0, 0, 0

        b = int(scalars.shape[0])
        if b <= 0:
            return False, "empty_batch", 0, 0, 0, 0
        pk_in = int(tbatch["packed_card_ids"].shape[1])
        pk = min(int(pack_len), pk_in) if pack_len is not None else pk_in
        if pk <= 0:
            return False, "empty_pack_len", 0, 0, 0, 0

        b_pad = _select_bucket(b, self.batch_buckets)
        if b_pad is None:
            return False, "batch_overflow", b, pk, 0, 0
        pk_pad = _select_bucket(pk, self.pack_buckets)
        if pk_pad is None:
            return False, "pack_overflow", b, pk, b_pad, 0
        return True, "", b, pk, b_pad, pk_pad

    def encode_policy_trunk(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        style_id: int | torch.Tensor | None = None,
        slice_pack: bool = True,
        clone_outputs: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run `_encode_state_full + _run_policy_trunk` via static CUDA/HIP Graph bucket (or eager)."""
        ok, reason, b, pk, b_pad, pk_pad = self._can_use_graph(
            tbatch, pack_len, for_value=False, style_id=style_id
        )
        is_cuda = tbatch["scalars"].device.type == "cuda"
        if not ok:
            self._record_fallback(reason)
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                return self._run_eager_policy_core(tbatch, pack_len)

        cur_fb = getattr(self.model, "fixed_board_id", None)
        allow_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        )
        v20_g_dim = int(tbatch["v20_global"].shape[1]) if "v20_global" in tbatch else 0
        pub_h_dim = int(tbatch["pub_history"].shape[1]) if "pub_history" in tbatch else 0
        key = (
            b_pad,
            pk_pad,
            cur_fb,
            allow_tf32,
            tbatch["packed_set_extras"].dtype,
            int(tbatch["packed_set_extras"].shape[2]),
            int(tbatch["maps_dyn"].shape[3]),
            int(tbatch["scalars"].shape[1]),
            int(tbatch["maps_dyn"].shape[1]),
            v20_g_dim,
            pub_h_dim,
        )
        try:
            with torch.inference_mode(False), torch.no_grad():
                if key not in self._buckets:
                    g, _sbuf, static_outs = self._capture_policy_bucket(
                        key, tbatch, b, pk, b_pad, pk_pad
                    )
                else:
                    g, sbuf, static_outs = self._buckets[key]
                    self._fill_static_public_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad)
                g.replay()
                self.graph_hits += 1

                static_cards, static_card_tok, static_state, static_actor_cells = static_outs
                card_tok = static_card_tok[:b, :pk] if slice_pack else static_card_tok[:b]
                state = static_state[:b]
                actor_cells = static_actor_cells[:b]
                if clone_outputs:
                    cards = static_cards.clone()
                    card_tok = card_tok.clone()
                    state = state.clone()
                    actor_cells = actor_cells.clone()
                else:
                    cards = static_cards
                p_opt_slots = tbatch.get("option_packed_slots")
            return cards, card_tok, state, actor_cells, p_opt_slots
        except RuntimeError as exc:
            self._policy_graph_disabled = True
            self._last_capture_error = str(exc)
            fail_reason = "rocm_capture_failed" if self._is_rocm else "graph_capture_failed"
            self._record_fallback(fail_reason)
            print(
                f"[CudaGraphPolicyRunner] Policy graph capture/replay failed ({exc}); "
                "falling back safely to eager mode.",
                file=sys.stderr,
                flush=True,
            )
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                return self._run_eager_policy_core(tbatch, pack_len)

    encode_and_trunk = encode_policy_trunk

    def build_value_bucket_key(
        self,
        tbatch: dict[str, torch.Tensor],
        b_pad: int,
        pk_pad: int,
        *,
        obs_only: bool,
        include_priv: bool,
        return_inc_aux: bool,
        return_aux_binary: bool,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[Any, ...]:
        """Construct the static value-graph bucket key, strictly isolating BOTH `use_vsearch` (`k[-2]`)
        and `apply_vrank` (`k[-1]`) so toggled modes NEVER share a captured value graph on the same model."""
        cur_fb = getattr(self.model, "fixed_board_id", None)
        allow_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        )
        priv_slots = int(tbatch["priv_sets"].shape[1]) if include_priv else 0
        priv_sc_dim = int(tbatch["priv_scalars"].shape[1]) if include_priv else 0
        v20_g_dim = int(tbatch["v20_global"].shape[1]) if "v20_global" in tbatch else 0
        pub_h_dim = int(tbatch["pub_history"].shape[1]) if "pub_history" in tbatch else 0
        eff_vsearch = _resolve_effective_vsearch(self.model, use_vsearch, obs_only)
        eff_vrank = _resolve_effective_vrank(self.model, apply_vrank, obs_only)
        return (
            b_pad,
            pk_pad,
            cur_fb,
            allow_tf32,
            tbatch["packed_set_extras"].dtype,
            int(tbatch["packed_set_extras"].shape[2]),
            int(tbatch["maps_dyn"].shape[3]),
            int(tbatch["scalars"].shape[1]),
            int(tbatch["maps_dyn"].shape[1]),
            v20_g_dim,
            pub_h_dim,
            bool(obs_only),
            bool(return_inc_aux),
            bool(return_aux_binary),
            priv_slots,
            priv_sc_dim,
            bool(eff_vsearch),
            bool(eff_vrank),
        )

    def encode_value_trunk(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        obs_only: bool = False,
        return_inc_aux: bool = True,
        return_aux_binary: bool = True,
        clone_outputs: bool = True,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Static-bucketed value + auxiliary head forward returning
        `(v_win, v_mgn, aux_inc_world, aux_binary)` for `M5-v4-20M` (`max_seats=2, v19=True`).
        """
        _assert_obs_value_supported(self.model, obs_only)
        eff_vrank = _resolve_effective_vrank(self.model, apply_vrank, obs_only)
        eff_vsearch = _resolve_effective_vsearch(self.model, use_vsearch, obs_only)
        include_priv = (not obs_only) and bool(getattr(self.model, "privileged", False))
        ok, reason, b, pk, b_pad, pk_pad = self._can_use_graph(
            tbatch, pack_len, for_value=True, include_priv=include_priv
        )
        is_cuda = tbatch["scalars"].device.type == "cuda"
        if not ok:
            self._record_value_fallback(reason)
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                return self._run_eager_value_core(
                    tbatch,
                    pack_len,
                    obs_only=obs_only,
                    return_inc_aux=return_inc_aux,
                    return_aux_binary=return_aux_binary,
                    apply_vrank=eff_vrank,
                    use_vsearch=eff_vsearch,
                )

        key = self.build_value_bucket_key(
            tbatch,
            b_pad,
            pk_pad,
            obs_only=obs_only,
            include_priv=include_priv,
            return_inc_aux=return_inc_aux,
            return_aux_binary=return_aux_binary,
            apply_vrank=eff_vrank,
            use_vsearch=eff_vsearch,
        )
        try:
            with torch.inference_mode(False), torch.no_grad():
                if key not in self._value_buckets:
                    g, _sbuf, static_outs = self._capture_value_bucket(
                        key,
                        tbatch,
                        b,
                        pk,
                        b_pad,
                        pk_pad,
                        obs_only=obs_only,
                        include_priv=include_priv,
                        return_inc_aux=return_inc_aux,
                        return_aux_binary=return_aux_binary,
                        apply_vrank=eff_vrank,
                        use_vsearch=eff_vsearch,
                    )
                else:
                    g, sbuf, static_outs = self._value_buckets[key]
                    self._fill_static_value_bucket(
                        sbuf, tbatch, b, pk, b_pad, pk_pad, include_priv=include_priv
                    )
                g.replay()
                self.value_graph_hits += 1

                s_vw, s_vm, s_inc, s_bin = static_outs
                v_win = s_vw[:b]
                v_mgn = s_vm[:b]
                aux_inc = s_inc[:b] if s_inc is not None else None
                aux_bin = s_bin[:b] if s_bin is not None else None
                if clone_outputs:
                    v_win = v_win.clone()
                    v_mgn = v_mgn.clone()
                    if aux_inc is not None:
                        aux_inc = aux_inc.clone()
                    if aux_bin is not None:
                        aux_bin = aux_bin.clone()
            return v_win, v_mgn, aux_inc, aux_bin
        except RuntimeError as exc:
            self._value_graph_disabled = True
            self._last_capture_error = str(exc)
            fail_reason = "rocm_capture_failed" if self._is_rocm else "graph_capture_failed"
            self._record_value_fallback(fail_reason)
            print(
                f"[CudaGraphPolicyRunner] Value graph capture/replay failed ({exc}); "
                "falling back safely to eager mode.",
                file=sys.stderr,
                flush=True,
            )
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                return self._run_eager_value_core(
                    tbatch,
                    pack_len,
                    obs_only=obs_only,
                    return_inc_aux=return_inc_aux,
                    return_aux_binary=return_aux_binary,
                    apply_vrank=eff_vrank,
                    use_vsearch=eff_vsearch,
                )

    def forward_value_with_aux(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        obs_only: bool = False,
        return_inc_aux: bool = True,
        return_aux_binary: bool = True,
        clone_outputs: bool = True,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute `(v_win, v_mgn, aux_inc_world, aux_binary)` via static value graph or eager."""
        return self.encode_value_trunk(
            tbatch,
            pack_len=pack_len,
            obs_only=obs_only,
            return_inc_aux=return_inc_aux,
            return_aux_binary=return_aux_binary,
            clone_outputs=clone_outputs,
            apply_vrank=apply_vrank,
            use_vsearch=use_vsearch,
        )

    def forward_policy_only(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        style_id: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-option log-probabilities `[M]` using static-bucketed CUDA/HIP Graphs."""
        is_cuda = tbatch["scalars"].device.type == "cuda"
        cards, card_tok, state, actor_cells, p_opt_slots = self.encode_policy_trunk(
            tbatch, pack_len=pack_len, style_id=style_id, slice_pack=False, clone_outputs=False
        )
        with torch.no_grad(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
        ):
            if hasattr(self.model, "_apply_style_film"):
                state = self.model._apply_style_film(state, "pol", style_id)
            logp, _, _ = self.model._score_options(
                tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
            )
        return logp

    def forward_value_from_pinned(
        self,
        buf: Any,
        n: int,
        pack_len: int,
        device: torch.device,
        *,
        obs_only: bool = False,
        return_inc_aux: bool = True,
        return_aux_binary: bool = True,
        clone_outputs: bool = False,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Zero-alloc direct-DMA pinned -> static Value Graph forward (falls back on first capture)."""
        _assert_obs_value_supported(self.model, obs_only)
        eff_vrank = _resolve_effective_vrank(self.model, apply_vrank, obs_only)
        eff_vsearch = _resolve_effective_vsearch(self.model, use_vsearch, obs_only)
        include_priv = (not obs_only) and bool(getattr(self.model, "privileged", False))
        b = int(n)
        pk = max(1, int(pack_len))
        b_pad = _select_bucket(b, self.batch_buckets) if b > 0 else None
        pk_pad = _select_bucket(pk, self.pack_buckets)
        can_direct = (
            device.type == "cuda"
            and (not getattr(self.model, "training", False))
            and ((not self._is_rocm) or self.allow_rocm)
            and self.capture_value_graph
            and (not self._value_graph_disabled)
            and b_pad is not None
            and pk_pad is not None
            and ((not include_priv) or getattr(buf, "priv_sets", None) is not None)
        )
        if can_direct:
            assert b_pad is not None and pk_pad is not None
            cur_fb = getattr(self.model, "fixed_board_id", None)
            allow_tf32 = (
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
            )
            priv_slots = int(buf.priv_slots) if include_priv else 0
            priv_sc_dim = int(buf.priv_scalars_dim) if include_priv else 0
            v20_g_dim = int(buf.v20_global.shape[1]) if getattr(buf, "v20_global", None) is not None else 0
            pub_h_dim = int(buf.pub_history.shape[1]) if getattr(buf, "pub_history", None) is not None else 0
            key = (
                b_pad,
                pk_pad,
                cur_fb,
                allow_tf32,
                buf.packed_set_extras.dtype,
                int(buf.se_dim),
                int(buf.cell_dim),
                int(buf.n_scalars),
                int(buf.max_seats),
                v20_g_dim,
                pub_h_dim,
                bool(obs_only),
                bool(return_inc_aux),
                bool(return_aux_binary),
                priv_slots,
                priv_sc_dim,
                bool(eff_vsearch),
                bool(eff_vrank),
            )
            entry = self._value_buckets.get(key)
            if entry is not None:
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        g, sbuf, static_outs = entry
                        self._fill_static_value_from_pinned(
                            sbuf, buf, b, pk, b_pad, pk_pad, include_priv=include_priv
                        )
                        g.replay()
                        self.value_graph_hits += 1
                        s_vw, s_vm, s_inc, s_bin = static_outs
                        v_win = s_vw[:b]
                        v_mgn = s_vm[:b]
                        aux_inc = s_inc[:b] if s_inc is not None else None
                        aux_bin = s_bin[:b] if s_bin is not None else None
                        if clone_outputs:
                            v_win = v_win.clone()
                            v_mgn = v_mgn.clone()
                            if aux_inc is not None:
                                aux_inc = aux_inc.clone()
                            if aux_bin is not None:
                                aux_bin = aux_bin.clone()
                    return v_win, v_mgn, aux_inc, aux_bin
                except RuntimeError:
                    pass
        tbatch = buf.to_gpu(
            device, n=b, m=0, pack_len=pk, include_priv=include_priv, include_options=False
        )
        return self.encode_value_trunk(
            tbatch,
            pack_len=pk,
            obs_only=obs_only,
            return_inc_aux=return_inc_aux,
            return_aux_binary=return_aux_binary,
            clone_outputs=clone_outputs,
            apply_vrank=eff_vrank,
            use_vsearch=eff_vsearch,
        )

    def forward_policy_only_numpy(
        self,
        buf: Any,
        n: int,
        m: int,
        pack_len: int,
        device: torch.device,
        *,
        style_id: int | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Zero-copy `PinnedStagingBuffer` -> direct-DMA CUDA/HIP Graph policy forward -> contiguous `f32`."""
        b = int(n)
        pk = max(1, int(pack_len))
        b_pad = _select_bucket(b, self.batch_buckets) if b > 0 else None
        pk_pad = _select_bucket(pk, self.pack_buckets)
        can_direct = (
            device.type == "cuda"
            and (not getattr(self.model, "training", False))
            and ((not self._is_rocm) or self.allow_rocm)
            and (not self._policy_graph_disabled)
            and (style_id is None or hasattr(self.model, "_apply_style_film"))
            and b_pad is not None
            and pk_pad is not None
        )
        if can_direct:
            assert b_pad is not None and pk_pad is not None
            cur_fb = getattr(self.model, "fixed_board_id", None)
            allow_tf32 = (
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
            )
            v20_g_dim = int(buf.v20_global.shape[1]) if getattr(buf, "v20_global", None) is not None else 0
            pub_h_dim = int(buf.pub_history.shape[1]) if getattr(buf, "pub_history", None) is not None else 0
            key = (
                b_pad,
                pk_pad,
                cur_fb,
                allow_tf32,
                buf.packed_set_extras.dtype,
                int(buf.se_dim),
                int(buf.cell_dim),
                int(buf.n_scalars),
                int(buf.max_seats),
                v20_g_dim,
                pub_h_dim,
            )
            entry = self._buckets.get(key)
            if entry is not None:
                try:
                    arena = self._get_opt_arena(device, int(buf.opt_num_dim), max(int(m), int(buf.option_cap)))
                    with torch.inference_mode(False), torch.no_grad():
                        g, sbuf, static_outs = entry
                        self._fill_static_public_from_pinned(sbuf, buf, b, pk, b_pad, pk_pad)
                        g.replay()
                        self.graph_hits += 1
                        static_cards, static_card_tok, static_state, static_actor_cells = static_outs
                        opt_tbatch = arena.stage_from_pinned(buf, b, int(m))
                        opt_tbatch["scalars"] = sbuf["scalars"][:b]
                        opt_tbatch["context"] = sbuf["context"][:b]
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                            state = static_state[:b]
                            if hasattr(self.model, "_apply_style_film"):
                                state = self.model._apply_style_film(state, "pol", style_id)
                            logp, _, _ = self.model._score_options(
                                opt_tbatch,
                                static_cards,
                                static_card_tok[:b],
                                state,
                                static_actor_cells[:b],
                                opt_tbatch["option_packed_slots"],
                                return_entropy=False,
                            )
                    return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)
                except RuntimeError:
                    pass
        tbatch = buf.to_gpu(
            device,
            n=b,
            m=int(m),
            pack_len=pk,
            include_priv=False,
            include_options=True,
        )
        logp = self.forward_policy_only(tbatch, pack_len=pk, style_id=style_id)
        return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)

    def forward_act(
        self,
        tbatch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = False,
        obs_only: bool = False,
        style_id: int | torch.Tensor | None = None,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Drop-in `FastArkNovaPPONet.forward_act` compatible wrapper (graph-accelerated when `need_value=False`)."""
        if not need_value:
            logp = self.forward_policy_only(tbatch, pack_len=pack_len, style_id=style_id)
            return logp, None, None
        _assert_obs_value_supported(self.model, obs_only)
        eff_vrank = _resolve_effective_vrank(self.model, apply_vrank, obs_only)
        eff_vsearch = _resolve_effective_vsearch(self.model, use_vsearch, obs_only)
        is_cuda = tbatch["scalars"].device.type == "cuda"
        with torch.no_grad(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
        ):
            if hasattr(self.model, "_encode_state_full") and hasattr(self.model, "_run_policy_trunk"):
                cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self.model._encode_state_full(
                    tbatch, pack_len=pack_len
                )
                if getattr(self.model, "pol_v20_side", None) is not None:
                    state = self.model._run_policy_trunk(inputs, moe_gates, batch=tbatch)
                else:
                    state = self.model._run_policy_trunk(inputs, moe_gates)
            else:
                cards, card_tok, inputs, actor_cells, p_opt_slots = self.model._encode_state(
                    tbatch, pack_len=pack_len
                )
                state = self.model.policy_trunk(inputs)
            if hasattr(self.model, "_apply_style_film"):
                state = self.model._apply_style_film(state, "pol", style_id)
            logp, _, _ = self.model._score_options(
                tbatch, cards, card_tok, state, actor_cells, p_opt_slots, return_entropy=False
            )
            if obs_only:
                # RT-67: Always route through `_run_obs_value_trunk(inputs, batch=tbatch)` so `obs_val_v20_side` is active!
                if hasattr(self.model, "_run_obs_value_trunk"):
                    o_state = self.model._run_obs_value_trunk(inputs, batch=tbatch)
                else:
                    o_state = self.model.obs_value_trunk(inputs)
                v_win, v_mgn = self.model.value_from_logits(
                    self.model.obs_val_head(o_state), self.model.obs_mgn_head(o_state), batch=tbatch
                )
            else:
                v_state = self.model._encode_value_state(tbatch, cards, inputs, use_vsearch=eff_vsearch)
                if hasattr(self.model, "eval_world_value_heads"):
                    v_win, v_mgn = self.model.eval_world_value_heads(
                        v_state, batch=tbatch, use_vsearch=eff_vsearch, apply_vrank=eff_vrank
                    )
                else:
                    v_win, v_mgn = self.model.value_from_logits(
                        self.model.val_head(v_state), self.model.mgn_head(v_state), batch=tbatch
                    )
                    if hasattr(self.model, "apply_vrank_delta"):
                        v_win = self.model.apply_vrank_delta(v_win, v_state, apply_vrank=eff_vrank)
        return logp, v_win, v_mgn
