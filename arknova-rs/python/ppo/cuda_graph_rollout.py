"""Native `torch.cuda.CUDAGraph` Static-Bucketed Rollout Runner for `FastArkNovaPPONet`.

Extends the proven `v4.3` `CudaGraphPolicyRunner` (`1.691x` GPU forward speedup, `>1.5M` calls,
`0` fallbacks) to PPO training rollouts (`gpu_fwd_act`):
  - `need_value=True` (Learner rollout): captures `_encode_state_full + policy_trunk +
    _encode_value_state + val_head + mgn_head + value_from_logits` into a single native CUDA Graph
    per `(B_pad, pk_pad, need_value)` bucket sharing ONE memory pool!
  - `need_value=False` (Opponent rollout): captures `_encode_state_full + policy_trunk`.
  - Ragged `_score_options(...)` stays cleanly outside the CUDA Graph (`0.000000` drift).

PPO Training In-Place Weight Safety:
  - CUDA Graphs bind to the GPU memory addresses (`data_ptr()`) of `model` parameters.
  - PyTorch `AdamW.step()` mutates parameter tensors strictly in-place, so `g.replay()` ALWAYS reads
    the live updated weights from the latest PPO minibatch with ZERO recapturing overhead!
  - `reset()` is provided if weights are ever re-allocated (e.g., model move or architecture swap).
"""
from __future__ import annotations

from collections import Counter
import contextlib
from typing import Any

import torch


def _force_eager_ctx() -> Any:
    """Bypass in-place `torch.compile` inside CUDAGraph warmup/capture/fallback (0-VRAM dual mode, #119/#120)."""
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "set_stance"):
        return compiler.set_stance("force_eager")
    return contextlib.nullcontext()


def _select_bucket(val: int, buckets: tuple[int, ...]) -> int | None:
    for b in buckets:
        if val <= b:
            return b
    return None


class CudaGraphRolloutRunner:
    """Drop-in `forward_act` accelerator for PPO rollout (`need_value=True` and `need_value=False`).

    Supports sharing ONE global `graph_pool` AND ONE `capture_stream` across learner and all
    heterogeneous `arch_sig` opponent runners (minimizing CUDA Graph workspace VRAM while keeping
    stream capture/replay strictly race-free on the default stream).
    Invariant: all replays execute sequentially on the default stream, and `_score_options`
    immediately consumes `static_outs` into fresh output tensors before any other runner replays.
    """

    DEFAULT_BATCH_BUCKETS: tuple[int, ...] = (64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048)

    @staticmethod
    def create_shared_resources(device: torch.device) -> tuple[Any, torch.cuda.Stream]:
        """Allocate ONE `(graph_pool, capture_stream)` pair shared across learner + opp runners."""
        if device.type != "cuda":
            raise ValueError(f"create_shared_resources requires a CUDA device, got {device}")
        return torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=device)

    def __init__(
        self,
        model: Any,
        batch_buckets: tuple[int, ...] = DEFAULT_BATCH_BUCKETS,
        pack_buckets: tuple[int, ...] = (32, 48, 64, 80, 96, 112, 128, 160, 192),
        use_bf16: bool = True,
        warmup_iters: int = 3,
        graph_pool: Any | None = None,
        capture_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.model = model
        self.batch_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in batch_buckets if int(x) > 0}))
        self.pack_buckets: tuple[int, ...] = tuple(sorted({int(x) for x in pack_buckets if int(x) > 0}))
        self.use_bf16 = bool(use_bf16)
        self.warmup_iters = max(1, int(warmup_iters))
        self.pad_slot_kind = int(getattr(model, "_n_set_slices", 8))

        self._shared_graph_pool: Any | None = graph_pool
        self._shared_capture_stream: torch.cuda.Stream | None = capture_stream
        self._graph_pools: dict[int, Any] = {}
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._buckets: dict[
            tuple[Any, ...],
            tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], tuple[torch.Tensor | None, ...]],
        ] = {}

        self.graph_hits: int = 0
        self.eager_fallbacks: int = 0
        self._fallback_reasons: Counter[str] = Counter()

    def reset(self) -> None:
        """Drop all captured graphs (only needed if parameter storages are re-allocated)."""
        self._buckets.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "cuda_graph_rollout",
            "graph_hits": int(self.graph_hits),
            "eager_fallbacks": int(self.eager_fallbacks),
            "n_buckets": len(self._buckets),
            "fallback_reasons": dict(self._fallback_reasons),
        }

    def _record_fallback(self, reason: str) -> None:
        self.eager_fallbacks += 1
        self._fallback_reasons[reason] += 1

    def _run_eager_core(
        self, sbuf: dict[str, torch.Tensor], pk_pad: int, need_value: bool
    ) -> tuple[torch.Tensor | None, ...]:
        with _force_eager_ctx():
            cards, card_tok, inputs, actor_cells, _, moe_gates = self.model._encode_state_full(
                sbuf, pack_len=pk_pad
            )
            state = self.model._run_policy_trunk(inputs, moe_gates, batch=sbuf)
            if not need_value:
                return cards, card_tok, state, actor_cells, None, None
            v_state = self.model._encode_value_state(sbuf, cards, inputs)
            v_win, v_mgn = self.model.value_from_logits(
                self.model.val_head(v_state), self.model.mgn_head(v_state), batch=sbuf
            )
            return cards, card_tok, state, actor_cells, v_win, v_mgn

    def _fill_static_bucket(
        self,
        sbuf: dict[str, torch.Tensor],
        tbatch: dict[str, torch.Tensor],
        b: int,
        pk: int,
        b_pad: int,
        pk_pad: int,
        include_priv: bool,
    ) -> None:
        fixed_keys = ["scalars", "context", "maps_dyn", "maps_bid"]
        if include_priv:
            fixed_keys.extend(["priv_sets", "priv_positions", "priv_scalars"])
        for k in fixed_keys:
            src = tbatch[k][:b]
            dst = sbuf[k]
            dst[:b].copy_(src)
            if b < b_pad:
                dst[b:b_pad].copy_(src[0:1].expand(b_pad - b, *src.shape[1:]))
        for opt_k in ("v20_global", "pub_history"):
            if opt_k not in sbuf:
                continue
            if opt_k not in tbatch:
                raise ValueError(
                    f"CudaGraphRolloutRunner: missing required '{opt_k}' in tbatch "
                    "(refusing silent zero-padding!)"
                )
            dst = sbuf[opt_k]
            src = tbatch[opt_k][:b]
            dst[:b].copy_(src)
            if b < b_pad:
                dst[b:b_pad].copy_(src[0:1].expand(b_pad - b, *src.shape[1:]))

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
        need_value: bool,
        include_priv: bool,
    ) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], tuple[torch.Tensor | None, ...]]:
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
            if include_priv:
                for pk_name in ("priv_sets", "priv_positions", "priv_scalars"):
                    src = tbatch[pk_name]
                    sbuf[pk_name] = torch.zeros(
                        (b_pad, *src.shape[1:]), dtype=src.dtype, device=device
                    )
            if bool(getattr(self.model, "enc_v20", False)):
                if "v20_global" not in tbatch:
                    raise ValueError(
                        "CudaGraphRolloutRunner: enc_v20=True model missing required 'v20_global' in tbatch "
                        "(refusing silent zero-padding!)"
                    )
                vsrc = tbatch["v20_global"]
                sbuf["v20_global"] = torch.zeros((b_pad, *vsrc.shape[1:]), dtype=vsrc.dtype, device=device)
            if bool(getattr(self.model, "use_v20_public_history", False)):
                if "pub_history" not in tbatch:
                    raise ValueError(
                        "CudaGraphRolloutRunner: use_v20_public_history=True model missing required 'pub_history' "
                        "in tbatch (refusing silent zero-padding!)"
                    )
                hsrc = tbatch["pub_history"]
                sbuf["pub_history"] = torch.zeros((b_pad, *hsrc.shape[1:]), dtype=hsrc.dtype, device=device)

            self._fill_static_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad, include_priv)

            if self._shared_capture_stream is not None:
                cap_stream = self._shared_capture_stream
            else:
                if dev_idx not in self._capture_streams:
                    self._capture_streams[dev_idx] = torch.cuda.Stream(device=device)
                cap_stream = self._capture_streams[dev_idx]
            if self._shared_graph_pool is not None:
                pool = self._shared_graph_pool
            else:
                if dev_idx not in self._graph_pools:
                    self._graph_pools[dev_idx] = torch.cuda.graph_pool_handle()
                pool = self._graph_pools[dev_idx]
            cur_stream = torch.cuda.current_stream(device)

            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    for _ in range(self.warmup_iters):
                        _ = self._run_eager_core(sbuf, pk_pad, need_value)
            cur_stream.wait_stream(cap_stream)

            g = torch.cuda.CUDAGraph()
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    static_outs = self._run_eager_core(sbuf, pk_pad, need_value)
            cur_stream.wait_stream(cap_stream)

        entry = (g, sbuf, static_outs)
        self._buckets[key] = entry
        return entry

    def _can_use_graph(
        self, tbatch: dict[str, torch.Tensor], pack_len: int | None, need_value: bool
    ) -> tuple[bool, str, int, int, int, int, bool]:
        if getattr(self.model, "training", False):
            return False, "model_training", 0, 0, 0, 0, False
        if "packed_card_ids" not in tbatch:
            return False, "unpacked_batch", 0, 0, 0, 0, False
        scalars = tbatch["scalars"]
        if scalars.device.type != "cuda":
            return False, "non_cuda_device", 0, 0, 0, 0, False
        include_priv = bool(need_value and getattr(self.model, "privileged", False))
        if include_priv and "priv_sets" not in tbatch:
            return False, "missing_priv", 0, 0, 0, 0, False

        b = int(scalars.shape[0])
        if b <= 0:
            return False, "empty_batch", 0, 0, 0, 0, include_priv
        pk_in = int(tbatch["packed_card_ids"].shape[1])
        pk = min(int(pack_len), pk_in) if pack_len is not None else pk_in
        if pk <= 0:
            return False, "empty_pack_len", 0, 0, 0, 0, include_priv

        b_pad = _select_bucket(b, self.batch_buckets)
        if b_pad is None:
            return False, "batch_overflow", b, pk, 0, 0, include_priv
        pk_pad = _select_bucket(pk, self.pack_buckets)
        if pk_pad is None:
            return False, "pack_overflow", b, pk, b_pad, 0, include_priv
        return True, "", b, pk, b_pad, pk_pad, include_priv

    def forward_act(
        self,
        tbatch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Drop-in `FastArkNovaPPONet.forward_act` accelerated via static native `CUDAGraph`."""
        ok, reason, b, pk, b_pad, pk_pad, include_priv = self._can_use_graph(
            tbatch, pack_len, need_value
        )
        is_cuda = tbatch["scalars"].device.type == "cuda"
        if not ok:
            self._record_fallback(reason)
            with torch.no_grad(), _force_eager_ctx(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and is_cuda)
            ):
                return self.model.forward_act(tbatch, pack_len=pack_len, need_value=need_value)

        cur_fb = getattr(self.model, "fixed_board_id", None)
        allow_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        )
        key = (
            b_pad,
            pk_pad,
            bool(need_value),
            bool(include_priv),
            cur_fb,
            allow_tf32,
            tbatch["packed_set_extras"].dtype,
            int(tbatch["packed_set_extras"].shape[2]),
            int(tbatch["maps_dyn"].shape[3]),
            int(tbatch["scalars"].shape[1]),
            int(tbatch["maps_dyn"].shape[1]),
            int(tbatch["v20_global"].shape[1]) if (getattr(self.model, "enc_v20", False) and "v20_global" in tbatch) else (int(getattr(self.model, "v20_global_dim", 70)) if getattr(self.model, "enc_v20", False) else 0),
            int(tbatch["pub_history"].shape[1]) if (getattr(self.model, "use_v20_public_history", False) and "pub_history" in tbatch) else (int(getattr(self.model, "v20_history_dim", 128)) if getattr(self.model, "use_v20_public_history", False) else 0),
        )
        with torch.inference_mode(False), torch.no_grad():
            if key not in self._buckets:
                g, _sbuf, static_outs = self._capture_bucket(
                    key, tbatch, b, pk, b_pad, pk_pad, need_value, include_priv
                )
            else:
                g, sbuf, static_outs = self._buckets[key]
                self._fill_static_bucket(sbuf, tbatch, b, pk, b_pad, pk_pad, include_priv)
            g.replay()
            self.graph_hits += 1

            static_cards, static_card_tok, static_state, static_actor_cells, static_vw, static_vm = static_outs
            assert static_cards is not None and static_card_tok is not None
            assert static_state is not None and static_actor_cells is not None
            # Consume slices immediately inside `_score_options` before any next replay!
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                logp, _, _ = self.model._score_options(
                    tbatch,
                    static_cards,
                    static_card_tok[:b],
                    static_state[:b],
                    static_actor_cells[:b],
                    tbatch.get("option_packed_slots"),
                    return_entropy=False,
                )
            if not need_value:
                return logp, None, None
            assert static_vw is not None and static_vm is not None
            return logp, static_vw[:b].clone(), static_vm[:b].clone()
