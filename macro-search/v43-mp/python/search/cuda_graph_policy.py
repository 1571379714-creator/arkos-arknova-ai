#!/usr/bin/env python3
"""T1-1 (Arkos 1.9 Multi-Seat): Native `torch.cuda.CUDAGraph` Static-Bucketed Runner for `FastArkNovaPPONet`.

Captures eager `model._encode_state + model.policy_trunk` into native `torch.cuda.CUDAGraph`
instances keyed by static `(B_pad, pk_pad)` buckets (sharing a single CUDA Graph memory pool
for minimal VRAM overhead), keeping ragged `_score_options(...)` and `_apply_style_film(...)`
strictly outside CUDA graphs!

Multi-Seat (`max_seats=2..4`) & ROCm Safety Upgrades vs `v4.3`:
  1. Extended default `pack_buckets = (32, 64, 96, 128, 176, 224, 288, 352)` so 3P/4P late-game
     packed card counts (`> 176`, up to `n_set_slots` for `max_seats=4`) never overflow to eager.
  2. Dynamic `pad_slot_kind` resolved from `model._n_set_slices` (falling back cleanly to
     `len(encode.set_slices(max_seats))`, e.g. `8` for `max_seats=2` and `14` for `max_seats=4`).
  3. Cache key includes `(b_pad, pk_pad, fixed_board_id, allow_tf32, se_dtype, se_dim, cell_dim,
     n_scalars, max_seats)` so `2P/3P/4P` and dynamic board configs never collide.
  4. Safe ROCm/HIP guard (`allow_rocm=False` default): on AMD ROCm (`torch.version.hip is not None`),
     falls back cleanly to eager (`rocm_graph_disabled`) unless caller explicitly sets `allow_rocm=True`.
"""
from __future__ import annotations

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


class CudaGraphPolicyRunner:
    """Native `torch.cuda.CUDAGraph` static-bucketed wrapper for `_encode_state + policy_trunk`.

    Designed for the 98%-hot `PolicyOnly` inference path in `MacroSearch v4.3 / v4.3-MP`
    across both `max_seats=2` (Arkos 1.8) and `max_seats=4` (Arkos 1.9 Universal).
    """

    def __init__(
        self,
        model: Any,
        batch_buckets: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
        pack_buckets: tuple[int, ...] = (32, 64, 96, 128, 176, 224, 288, 352),
        use_bf16: bool = True,
        warmup_iters: int = 3,
        allow_rocm: bool = False,
    ) -> None:
        self.model = model
        self.batch_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in batch_buckets if int(x) > 0}))
        self.pack_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in pack_buckets if int(x) > 0}))
        self.use_bf16 = bool(use_bf16)
        self.warmup_iters = max(1, int(warmup_iters))
        self.allow_rocm = bool(allow_rocm)
        self._is_rocm = bool(getattr(torch.version, "hip", None))
        self.pad_slot_kind = _resolve_pad_slot_kind(model)

        # Shared CUDA Graph memory pool per device (avoids per-bucket intermediate scratch VRAM!)
        self._graph_pools: dict[int, Any] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}

        # Keyed by `(b_pad, pk_pad, fixed_board_id, allow_tf32, se_dtype, se_dim, cell_dim, n_scalars, max_seats)`
        # Value: `(graph, static_inputs, static_outputs)`
        self._buckets: dict[
            tuple[Any, ...],
            tuple[
                torch.cuda.CUDAGraph,
                dict[str, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            ],
        ] = {}

        self.graph_hits: int = 0
        self.eager_fallbacks: int = 0
        self._fallback_reasons: Counter[str] = Counter()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "cuda_graph",
            "is_rocm": self._is_rocm,
            "allow_rocm": self.allow_rocm,
            "pad_slot_kind": int(self.pad_slot_kind),
            "graph_hits": int(self.graph_hits),
            "eager_fallbacks": int(self.eager_fallbacks),
            "compiled_buckets": sorted(
                {(int(k[0]), int(k[1]), k[2], int(k[8])) for k in self._buckets},
                key=lambda x: (x[3], x[0], x[1], -1 if x[2] is None else int(x[2])),
            ),
            "fallback_reasons": dict(self._fallback_reasons),
        }

    def _record_fallback(self, reason: str) -> None:
        self.eager_fallbacks += 1
        self._fallback_reasons[reason] += 1

    def _run_eager_core(
        self, sbuf: dict[str, torch.Tensor], pk_pad: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cards, card_tok, inputs, actor_cells, _ = self.model._encode_state(sbuf, pack_len=pk_pad)
        state = self.model.policy_trunk(inputs)
        return cards, card_tok, state, actor_cells

    def _fill_static_bucket(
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

    def _capture_bucket(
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
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        n_scalars = int(tbatch["scalars"].shape[1])
        se_dim = int(tbatch["packed_set_extras"].shape[2])
        se_dtype = tbatch["packed_set_extras"].dtype
        max_seats = int(tbatch["maps_dyn"].shape[1])
        n_cells = int(tbatch["maps_dyn"].shape[2])
        cell_dim = int(tbatch["maps_dyn"].shape[3])

        with torch.inference_mode(False), torch.no_grad():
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
            # Populate with live valid data BEFORE warmup & capture (guaranteed valid board/card IDs)
            self._fill_static_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad)

            if dev_idx not in self._capture_streams:
                self._capture_streams[dev_idx] = torch.cuda.Stream(device=device)
            if dev_idx not in self._graph_pools:
                self._graph_pools[dev_idx] = torch.cuda.graph_pool_handle()

            cap_stream = self._capture_streams[dev_idx]
            pool = self._graph_pools[dev_idx]
            cur_stream = torch.cuda.current_stream(device)

            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    for _ in range(self.warmup_iters):
                        _ = self._run_eager_core(sbuf, pk_pad)
            cur_stream.wait_stream(cap_stream)

            g = torch.cuda.CUDAGraph()
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    static_outs = self._run_eager_core(sbuf, pk_pad)
            cur_stream.wait_stream(cap_stream)

        entry = (g, sbuf, static_outs)
        self._buckets[key] = entry
        return entry

    def _can_use_graph(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None,
        style_id: int | torch.Tensor | None,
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
        """Run `_encode_state + policy_trunk` via static native `CUDAGraph` bucket (or eager fallback)."""
        ok, reason, b, pk, b_pad, pk_pad = self._can_use_graph(tbatch, pack_len, style_id)
        is_cuda = tbatch["scalars"].device.type == "cuda"
        if not ok:
            self._record_fallback(reason)
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                cards, card_tok, inputs, actor_cells, p_opt_slots = self.model._encode_state(
                    tbatch, pack_len=pack_len
                )
                state = self.model.policy_trunk(inputs)
            return cards, card_tok, state, actor_cells, p_opt_slots

        cur_fb = getattr(self.model, "fixed_board_id", None)
        allow_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        )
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
        )
        with torch.inference_mode(False), torch.no_grad():
            if key not in self._buckets:
                g, _sbuf, static_outs = self._capture_bucket(key, tbatch, b, pk, b_pad, pk_pad)
            else:
                g, sbuf, static_outs = self._buckets[key]
                self._fill_static_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad)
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

    encode_and_trunk = encode_policy_trunk

    def forward_policy_only(
        self,
        tbatch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        style_id: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-option log-probabilities `[M]` using static-bucketed native CUDA Graphs."""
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
        """Zero-copy `PinnedStagingBuffer` -> native CUDA Graph policy forward -> contiguous `f32` numpy."""
        tbatch = buf.to_gpu(
            device,
            n=n,
            m=m,
            pack_len=pack_len,
            include_priv=False,
            include_options=True,
        )
        logp = self.forward_policy_only(tbatch, pack_len=pack_len, style_id=style_id)
        return np.ascontiguousarray(logp.float().cpu().numpy(), dtype=np.float32)

    def forward_act(
        self,
        tbatch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = False,
        obs_only: bool = False,
        extra_feats: torch.Tensor | None = None,
        style_id: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Drop-in `FastArkNovaPPONet.forward_act` compatible wrapper (CUDA Graph when `need_value=False`)."""
        if not need_value:
            logp = self.forward_policy_only(tbatch, pack_len=pack_len, style_id=style_id)
            return logp, None, None
        is_cuda = tbatch["scalars"].device.type == "cuda"
        kw: dict[str, Any] = {
            "pack_len": pack_len,
            "need_value": True,
            "obs_only": obs_only,
        }
        if extra_feats is not None:
            kw["extra_feats"] = extra_feats
        if style_id is not None:
            kw["style_id"] = style_id
        with torch.no_grad(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
        ):
            return self.model.forward_act(tbatch, **kw)
