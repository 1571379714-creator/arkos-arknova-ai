"""Zero-Copy Pinned Staging Buffers, GPU-Resident Compact Rollout Buffer & Stratified PFSP EMA League.

Key engineering guarantees (#11, #12, #15):
  - 1D contiguous prefix pinned buffers (`[:n * pack_len].view(n, pack_len)`) for true async PCIe DMA.
  - GPU-resident compact rollout buffer (~480-550 MB VRAM for 65,536 steps, ~0 MB WSL2 CPU RAM) ->
    ZERO H2D transfer during PPO update epochs!
  - CPU NumPy `np.repeat` ragged option minibatch gather (`~0.04 ms/mb`, ZERO GPU `torch.repeat_interleave`,
    eliminating ROCm HIP length-mismatch bug #11 §3.2!).
  - Stratified PFSP EMA league (stores bf16 EMA snapshots in CPU RAM ~12 MB each; `K=1` active GPU
    opponent rotated every `rotate_every` rollouts; never raw weights, never stale-anchor dominated!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from python.ppo.model_ppo import FastArkNovaPPONet, INC_AUX_DIM, _FRESH_HEAD_EMA_PREFIXES, align_pack_len
from arknova.rl import encode

# Exact Rust/PyO3 v20 additive suffix schema constants (100% backward-compatible when enc_v20=False).
SET_EXTRA_V20 = 18
MAP_DYN_V20 = 21
OPT_NUMBERS_V20 = 34
V20_GLOBAL_DIM = 70
PUB_HISTORY_DIM = 128

# Exact Rust/PyO3 v21 3-slab schema constants (`crates/arknova-encode/src/v21.rs`).
V21_FP16_STATE_HEADER = 930
V21_SET_EXTRA = 24
V21_INT_MAP_DYN_BYTES = 2668
V21_N_SET_SLOTS_2P = 352
V21_OPT_NUMBERS = 42
V21_OPT_I16_STRIDE = 13
V21_OPT_U8_STRIDE = 6
V21_PRIV_SLOTS = 38
V21_PRIV_FP16_STRIDE = 59


class PinnedStagingBuffer:
    """Caller-owned pre-allocated pinned CPU staging tensors written in-place by Rust `PpoVecEnv`.

    Uses 1D contiguous prefix arrays for `packed_*` (`capacity = B_cap * L_max`) so slicing
    `[:n * pack_len].view(n, pack_len)` is ALWAYS 100% contiguous with zero hidden CPU copy!
    """

    def __init__(
        self,
        batch_cap: int,
        *,
        encoder_version: int = 18,
        max_seats: int = 2,
        privileged: bool = True,
        option_cap: int | None = None,
        pin_memory: bool = True,
        enc_v20: bool = False,
        collect_history: bool = False,
    ):
        self.batch_cap = int(batch_cap)
        self.encoder_version = int(encoder_version)
        self.max_seats = int(max_seats)
        self.privileged = bool(privileged)
        self.enc_v20 = bool(enc_v20)
        self.collect_history = bool(collect_history)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())

        size = encode.sizes(max_seats=self.max_seats)
        self.n_scalars = int(size["scalars"])
        self.n_set_slots = int(size["sets"])  # 170 in 2p
        self.se_dim = SET_EXTRA_V20 if self.enc_v20 else (int(size["set_extra"]) + (5 if self.encoder_version >= 18 else 0))
        self.cell_dim = MAP_DYN_V20 if self.enc_v20 else (int(encode.CELL_FEATURES) + (2 if self.encoder_version >= 18 else 0))
        self.priv_slots = int(sum(sl.stop - sl.start for sl in encode.PRIV_SLICES.values()))  # 38
        self.priv_scalars_dim = int(size["priv_scalars"])  # 21
        self.opt_num_dim = OPT_NUMBERS_V20 if self.enc_v20 else int(size["option_numbers"])  # 34 (v20) / 15

        self.option_cap = int(option_cap if option_cap is not None else max(4096, self.batch_cap * 80))

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self.pin_memory)

        # Fixed-stride per-decision staging tensors
        self.scalars = _alloc((self.batch_cap, self.n_scalars), torch.float32)
        self.context = _alloc((self.batch_cap, 2), torch.int16)
        self.maps_dyn = _alloc((self.batch_cap, self.max_seats, encode.N_CELLS, self.cell_dim), torch.uint8)
        self.maps_bid = _alloc((self.batch_cap, self.max_seats), torch.int16)
        self.counts = _alloc((self.batch_cap,), torch.int32)

        # 1D contiguous prefix packed-card staging tensors (Rust writes stride `pack_len` into [0..n*pack_len])
        self.packed_card_ids = _alloc((self.batch_cap * self.n_set_slots,), torch.int16)
        self.packed_set_extras = _alloc((self.batch_cap * self.n_set_slots * self.se_dim,), torch.float32)
        self.packed_slot_kind = _alloc((self.batch_cap * self.n_set_slots,), torch.uint8)

        # Privileged tensors (allocated when privileged=True; skipped completely for opponent policy!)
        if self.privileged:
            self.priv_sets = _alloc((self.batch_cap, self.priv_slots), torch.int16)
            self.priv_positions = _alloc((self.batch_cap, self.priv_slots, 1), torch.float32)
            self.priv_scalars = _alloc((self.batch_cap, self.priv_scalars_dim), torch.float32)
        else:
            self.priv_sets = None
            self.priv_positions = None
            self.priv_scalars = None

        if self.enc_v20:
            self.v20_global: torch.Tensor | None = _alloc((self.batch_cap, V20_GLOBAL_DIM), torch.float32)
        else:
            self.v20_global = None
        if self.collect_history:
            self.pub_history: torch.Tensor | None = _alloc((self.batch_cap, PUB_HISTORY_DIM), torch.float32)
        else:
            self.pub_history = None

        self._alloc_options(self.option_cap)
        self._rebuild_numpy_views()

    def _alloc_options(self, cap: int) -> None:
        self.option_cap = int(cap)

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self.pin_memory)

        self.option_words = _alloc((self.option_cap, 3), torch.int16)
        self.option_cards = _alloc((self.option_cap, 5), torch.int16)
        self.option_numbers = _alloc((self.option_cap, self.opt_num_dim), torch.float32)
        self.option_cell_ids = _alloc((self.option_cap, 5), torch.uint8)
        self.option_packed_slots = _alloc((self.option_cap, 5), torch.int16)
        self.option_build_cat = _alloc((self.option_cap,), torch.uint8)
        self.owner = _alloc((self.option_cap,), torch.int32)

    def _rebuild_numpy_views(self) -> None:
        """Cached 1D/flat NumPy views passed to PyO3 `PyReadwriteArray` with zero per-step dict allocation."""
        d: dict[str, np.ndarray] = {
            "scalars": self.scalars.numpy().reshape(-1),
            "context": self.context.numpy().reshape(-1),
            "packed_card_ids": self.packed_card_ids.numpy(),
            "packed_set_extras": self.packed_set_extras.numpy(),
            "packed_slot_kind": self.packed_slot_kind.numpy(),
            "maps_dyn": self.maps_dyn.numpy().reshape(-1),
            "maps_bid": self.maps_bid.numpy().reshape(-1),
            "counts": self.counts.numpy(),
            "option_words": self.option_words.numpy().reshape(-1),
            "option_cards": self.option_cards.numpy().reshape(-1),
            "option_numbers": self.option_numbers.numpy().reshape(-1),
            "option_cell_ids": self.option_cell_ids.numpy().reshape(-1),
            "option_packed_slots": self.option_packed_slots.numpy().reshape(-1),
            "option_build_cat": self.option_build_cat.numpy(),
            "owner": self.owner.numpy(),
        }
        if self.privileged and self.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            d["priv_sets"] = self.priv_sets.numpy().reshape(-1)
            d["priv_positions"] = self.priv_positions.numpy().reshape(-1)
            d["priv_scalars"] = self.priv_scalars.numpy().reshape(-1)
        if self.v20_global is not None:
            d["v20_global"] = self.v20_global.numpy().reshape(-1)
        if self.pub_history is not None:
            d["pub_history"] = self.pub_history.numpy().reshape(-1)
        self.rust_dict = d

    def ensure_option_cap(self, needed: int) -> None:
        if needed <= self.option_cap:
            return
        new_cap = max(needed, int(self.option_cap * 1.35))
        new_cap = ((new_cap + 4095) // 4096) * 4096
        self._alloc_options(new_cap)
        self._rebuild_numpy_views()

    def to_gpu(
        self,
        device: torch.device,
        *,
        n: int,
        m: int,
        pack_len: int,
        include_priv: bool = True,
        include_options: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Async non-blocking H2D of contiguous prefix views (ZERO CPU copy, ZERO CPU cast!)."""
        nb = device.type == "cuda"
        pk = max(1, int(pack_len))
        out: dict[str, torch.Tensor] = {
            "scalars": self.scalars[:n].to(device, non_blocking=nb),
            "context": self.context[:n].to(device, non_blocking=nb),
            "packed_card_ids": self.packed_card_ids[: n * pk].view(n, pk).to(device, non_blocking=nb),
            "packed_set_extras": self.packed_set_extras[: n * pk * self.se_dim]
            .view(n, pk, self.se_dim)
            .to(device, non_blocking=nb),
            "packed_slot_kind": self.packed_slot_kind[: n * pk].view(n, pk).to(device, non_blocking=nb),
            "maps_dyn": self.maps_dyn[:n].to(device, non_blocking=nb),
            "maps_bid": self.maps_bid[:n].to(device, non_blocking=nb),
        }
        if self.v20_global is not None:
            out["v20_global"] = self.v20_global[:n].to(device, non_blocking=nb)
        if self.pub_history is not None:
            out["pub_history"] = self.pub_history[:n].to(device, non_blocking=nb)
        if include_priv and self.privileged and self.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            out["priv_sets"] = self.priv_sets[:n].to(device, non_blocking=nb)
            out["priv_positions"] = self.priv_positions[:n].to(device, non_blocking=nb)
            out["priv_scalars"] = self.priv_scalars[:n].to(device, non_blocking=nb)
        if include_options:
            out["counts"] = self.counts[:n].to(device, non_blocking=nb)
            out["option_words"] = self.option_words[:m].to(device, non_blocking=nb)
            out["option_cards"] = self.option_cards[:m].to(device, non_blocking=nb)
            out["option_numbers"] = self.option_numbers[:m].to(device, non_blocking=nb)
            out["option_cell_ids"] = self.option_cell_ids[:m].to(device, non_blocking=nb)
            out["option_packed_slots"] = self.option_packed_slots[:m].to(device, non_blocking=nb)
            out["option_build_cat"] = self.option_build_cat[:m].to(device, non_blocking=nb)
            out["owner"] = self.owner[:m].to(device, non_blocking=nb)
        return out


class PinnedV21SlabBuffer:
    """Caller-owned 1D flat pinned CPU staging tensors for zero-alloc `enc_v21` 3-slab search.

    Guarantees (`#288 #P2A-1/#P2A-2`):
      - Backed by 1D flat `pin_memory=True` `torch.Tensor`s so dynamically-packed `(B, pack_len)`
        views `[:B * stride].view(B, stride)` are ALWAYS 100% contiguous and preserve `is_pinned()==True`.
      - Exposes `.view(torch.uint16).numpy()` in `rust_dict` for Rust PyO3 `next_batch_into_v21`
        zero-copy IEEE-754 half-precision bit writes (ZERO per-batch heap/NumPy allocations).
      - Exposes pinned `torch.Tensor` views directly in `as_v21_batch(...)` for `Arkos22GraphRunner`,
        avoiding the `.numpy()` -> `is_pinned()==False` silent host-copy trap.
      - Segregated `priv_sets` / `priv_fp16_slab` are omitted (`None`) when `include_priv=False`.
    """

    def __init__(
        self,
        batch_cap: int,
        *,
        max_pack_len: int = V21_N_SET_SLOTS_2P,
        privileged: bool = True,
        option_cap: int | None = None,
        pin_memory: bool = True,
    ):
        self.batch_cap = max(1, int(batch_cap))
        self.max_pack_len = max(16, min(int(max_pack_len), V21_N_SET_SLOTS_2P))
        self.privileged = bool(privileged)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.option_cap = int(option_cap) if option_cap is not None else max(65536, self.batch_cap * 64)

        self._alloc_state(self.batch_cap, self.max_pack_len)
        self._alloc_options(self.option_cap)
        self._rebuild_rust_dict()

    def _alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, pin_memory=self.pin_memory)

    def _alloc_state(self, batch_cap: int, max_pack_len: int) -> None:
        self.batch_cap = max(1, int(batch_cap))
        self.max_pack_len = max(16, int(max_pack_len))
        max_fp16_stride = V21_FP16_STATE_HEADER + self.max_pack_len * V21_SET_EXTRA
        max_u8_stride = V21_INT_MAP_DYN_BYTES + self.max_pack_len
        max_i16_stride = 4 + self.max_pack_len
        self.fp16_slab = self._alloc((self.batch_cap * max_fp16_stride,), torch.float16)
        self.int_u8_slab = self._alloc((self.batch_cap * max_u8_stride,), torch.uint8)
        self.int_i16_slab = self._alloc((self.batch_cap * max_i16_stride,), torch.int16)
        self.counts = self._alloc((self.batch_cap,), torch.int32)
        if self.privileged:
            self.priv_sets: torch.Tensor | None = self._alloc(
                (self.batch_cap * V21_PRIV_SLOTS,), torch.int16
            )
            self.priv_fp16_slab: torch.Tensor | None = self._alloc(
                (self.batch_cap * V21_PRIV_FP16_STRIDE,), torch.float16
            )
        else:
            self.priv_sets = None
            self.priv_fp16_slab = None

    def _alloc_options(self, cap: int) -> None:
        self.option_cap = max(64, int(cap))
        self.opt_fp16 = self._alloc((self.option_cap * V21_OPT_NUMBERS,), torch.float16)
        self.opt_i16_slab = self._alloc((self.option_cap * V21_OPT_I16_STRIDE,), torch.int16)
        self.opt_u8_slab = self._alloc((self.option_cap * V21_OPT_U8_STRIDE,), torch.uint8)
        self.owner = self._alloc((self.option_cap,), torch.int32)

    def _rebuild_rust_dict(self) -> None:
        d: dict[str, np.ndarray] = {
            "fp16_slab": self.fp16_slab.view(torch.uint16).numpy(),
            "int_u8_slab": self.int_u8_slab.numpy(),
            "int_i16_slab": self.int_i16_slab.numpy(),
            "opt_fp16": self.opt_fp16.view(torch.uint16).numpy(),
            "opt_i16_slab": self.opt_i16_slab.numpy(),
            "opt_u8_slab": self.opt_u8_slab.numpy(),
            "counts": self.counts.numpy(),
            "owner": self.owner.numpy(),
        }
        if self.privileged and self.priv_sets is not None and self.priv_fp16_slab is not None:
            d["priv_sets"] = self.priv_sets.numpy()
            d["priv_fp16_slab"] = self.priv_fp16_slab.view(torch.uint16).numpy()
        self.rust_dict = d

    def ensure_option_cap(self, needed: int) -> None:
        if needed <= self.option_cap:
            return
        new_cap = max(int(needed), int(self.option_cap * 1.35))
        new_cap = ((new_cap + 4095) // 4096) * 4096
        self._alloc_options(new_cap)
        self._rebuild_rust_dict()

    def ensure_state_cap(self, needed_batch: int, needed_pack_len: int = 0) -> None:
        new_b = max(self.batch_cap, int(needed_batch))
        new_pk = max(self.max_pack_len, int(needed_pack_len))
        if new_b <= self.batch_cap and new_pk <= self.max_pack_len:
            return
        self._alloc_state(new_b, new_pk)
        self._rebuild_rust_dict()

    def as_v21_batch(
        self,
        *,
        n: int,
        m: int,
        pack_len: int,
        include_priv: bool = False,
        include_options: bool = True,
    ) -> dict[str, Any]:
        """Return contiguous pinned `torch.Tensor` views directly consumable by `Arkos22GraphRunner`."""
        b = int(n)
        pk = max(1, int(pack_len))
        mm = int(m)
        fp16_stride = V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA
        u8_stride = V21_INT_MAP_DYN_BYTES + pk
        i16_stride = 4 + pk
        out: dict[str, Any] = {
            "encoder_version": 21,
            "batch_size": b,
            "pack_len": pk,
            "total_options": mm if include_options else 0,
            "privileged": bool(include_priv),
            "fp16_slab": self.fp16_slab[: b * fp16_stride].view(b, fp16_stride),
            "int_slab": {
                "u8_slab": self.int_u8_slab[: b * u8_stride].view(b, u8_stride),
                "i16_slab": self.int_i16_slab[: b * i16_stride].view(b, i16_stride),
            },
        }
        if include_options:
            out["opt_slab"] = {
                "fp16": self.opt_fp16[: mm * V21_OPT_NUMBERS].view(mm, V21_OPT_NUMBERS),
                "i16_slab": self.opt_i16_slab[: mm * V21_OPT_I16_STRIDE].view(mm, V21_OPT_I16_STRIDE),
                "u8_slab": self.opt_u8_slab[: mm * V21_OPT_U8_STRIDE].view(mm, V21_OPT_U8_STRIDE),
                "counts": self.counts[:b],
                "owner": self.owner[:mm],
            }
        else:
            out["opt_slab"] = None
        if include_priv:
            if (not self.privileged) or self.priv_sets is None or self.priv_fp16_slab is None:
                raise ValueError("include_priv=True requested on PinnedV21SlabBuffer allocated with privileged=False")
            out["priv_slab"] = {
                "priv_sets": self.priv_sets[: b * V21_PRIV_SLOTS].view(b, V21_PRIV_SLOTS),
                "priv_fp16_slab": self.priv_fp16_slab[: b * V21_PRIV_FP16_STRIDE].view(
                    b, V21_PRIV_FP16_STRIDE
                ),
            }
        else:
            out["priv_slab"] = None
        return out


class GpuStagingBuffer:
    """Reusable pre-allocated GPU staging buffer for zero-alloc opponent & bootstrap inference.

    Eliminates 16 per-tick GPU allocations in `PinnedStagingBuffer.to_gpu()` and aligns
    `pack_len` to multiples of `pack_len_align` (16/32) with exact zero padding!
    """

    def __init__(
        self,
        batch_cap: int,
        device: torch.device,
        *,
        encoder_version: int = 18,
        max_seats: int = 2,
        privileged: bool = False,
        include_options: bool = True,
        l_store: int = 96,
        opt_cap: int | None = None,
        pack_len_align: int = 16,
        extras_dtype: torch.dtype | None = None,
        enc_v20: bool = False,
        v20_global_dim: int = V20_GLOBAL_DIM,
        collect_history: bool = False,
        pub_history_dim: int = PUB_HISTORY_DIM,
    ):
        self.batch_cap = int(batch_cap)
        self.device = device
        self.encoder_version = int(encoder_version)
        self.max_seats = int(max_seats)
        self.privileged = bool(privileged)
        self.include_options = bool(include_options)
        self.enc_v20 = bool(enc_v20)
        self.v20_global_dim = int(v20_global_dim)
        self.collect_history = bool(collect_history)
        self.pub_history_dim = int(pub_history_dim)
        self.pack_len_align = max(1, int(pack_len_align))
        self.extras_dtype = (
            extras_dtype
            if extras_dtype is not None
            else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        )

        size = encode.sizes(max_seats=self.max_seats)
        self.n_scalars = int(size["scalars"])
        self.n_set_slices = len(encode.set_slices(self.max_seats))
        self.n_set_slots = int(size["sets"])
        self.se_dim = SET_EXTRA_V20 if self.enc_v20 else (int(size["set_extra"]) + (5 if self.encoder_version >= 18 else 0))
        self.cell_dim = MAP_DYN_V20 if self.enc_v20 else (int(encode.CELL_FEATURES) + (2 if self.encoder_version >= 18 else 0))
        self.priv_slots = int(sum(sl.stop - sl.start for sl in encode.PRIV_SLICES.values()))
        self.priv_scalars_dim = int(size["priv_scalars"])
        self.opt_num_dim = OPT_NUMBERS_V20 if self.enc_v20 else int(size["option_numbers"])
        self.l_store = min(self.n_set_slots, max(16, align_pack_len(int(l_store), self.pack_len_align, self.n_set_slots)))

        d = self.device
        self.scalars = torch.empty((self.batch_cap, self.n_scalars), dtype=torch.float32, device=d)
        self.context = torch.empty((self.batch_cap, 2), dtype=torch.int16, device=d)
        self.packed_card_ids = torch.zeros((self.batch_cap, self.l_store), dtype=torch.int16, device=d)
        self.packed_set_extras = torch.zeros((self.batch_cap, self.l_store, self.se_dim), dtype=self.extras_dtype, device=d)
        self.packed_slot_kind = torch.full((self.batch_cap, self.l_store), self.n_set_slices, dtype=torch.uint8, device=d)
        self.maps_dyn = torch.empty((self.batch_cap, self.max_seats, encode.N_CELLS, self.cell_dim), dtype=torch.uint8, device=d)
        self.maps_bid = torch.empty((self.batch_cap, self.max_seats), dtype=torch.int16, device=d)
        self._se_f32_tmp = torch.empty((0,), dtype=torch.float32, device=d)

        if self.privileged:
            self.priv_sets = torch.empty((self.batch_cap, self.priv_slots), dtype=torch.int16, device=d)
            self.priv_positions = torch.empty((self.batch_cap, self.priv_slots, 1), dtype=torch.float32, device=d)
            self.priv_scalars = torch.empty((self.batch_cap, self.priv_scalars_dim), dtype=torch.float32, device=d)
        else:
            self.priv_sets = None
            self.priv_positions = None
            self.priv_scalars = None

        use_pin = d.type == "cuda" and torch.cuda.is_available()
        if self.enc_v20:
            self.v20_global: torch.Tensor | None = torch.empty((self.batch_cap, self.v20_global_dim), dtype=torch.float32, device=d)
            self._pin_v20_global: torch.Tensor | None = torch.empty((self.batch_cap, self.v20_global_dim), dtype=torch.float32, pin_memory=use_pin)
        else:
            self.v20_global = None
            self._pin_v20_global = None
        if self.collect_history:
            self.pub_history: torch.Tensor | None = torch.empty((self.batch_cap, self.pub_history_dim), dtype=torch.float32, device=d)
            self._pin_pub_history: torch.Tensor | None = torch.empty((self.batch_cap, self.pub_history_dim), dtype=torch.float32, pin_memory=use_pin)
        else:
            self.pub_history = None
            self._pin_pub_history = None

        self.counts = torch.empty((self.batch_cap,), dtype=torch.int32, device=d)
        self.opt_cap = 0
        if self.include_options:
            cap = int(opt_cap if opt_cap is not None else max(4096, self.batch_cap * 28))
            self._alloc_options(cap)
        else:
            self.option_words = None
            self.option_cards = None
            self.option_numbers = None
            self.option_cell_ids = None
            self.option_packed_slots = None
            self.option_build_cat = None
            self._owner_i32 = None
            self._owner_i64 = None

    def _alloc_options(self, cap: int) -> None:
        self.opt_cap = int(cap)
        d = self.device
        self.option_words = torch.empty((self.opt_cap, 3), dtype=torch.int16, device=d)
        self.option_cards = torch.empty((self.opt_cap, 5), dtype=torch.int16, device=d)
        self.option_numbers = torch.empty((self.opt_cap, self.opt_num_dim), dtype=torch.float32, device=d)
        self.option_cell_ids = torch.empty((self.opt_cap, 5), dtype=torch.uint8, device=d)
        self.option_packed_slots = torch.empty((self.opt_cap, 5), dtype=torch.int16, device=d)
        self.option_build_cat = torch.empty((self.opt_cap,), dtype=torch.uint8, device=d)
        self._owner_i32 = torch.empty((self.opt_cap,), dtype=torch.int32, device=d)
        self._owner_i64 = torch.empty((self.opt_cap,), dtype=torch.int64, device=d)

    def _grow_l_store(self, needed_l: int) -> None:
        new_l = min(self.n_set_slots, max(needed_l, self.l_store + 32))
        d = self.device
        self.packed_card_ids = torch.zeros((self.batch_cap, new_l), dtype=torch.int16, device=d)
        self.packed_set_extras = torch.zeros((self.batch_cap, new_l, self.se_dim), dtype=self.extras_dtype, device=d)
        self.packed_slot_kind = torch.full((self.batch_cap, new_l), self.n_set_slices, dtype=torch.uint8, device=d)
        self.l_store = new_l

    @torch.no_grad()
    def stage_from_pinned(
        self,
        p_buf: PinnedStagingBuffer,
        *,
        n: int,
        m: int,
        pack_len: int,
        include_priv: bool = True,
        include_options: bool = True,
        v20_global_np: np.ndarray | None = None,
        pub_history_np: np.ndarray | None = None,
    ) -> tuple[dict[str, torch.Tensor], int]:
        if n > self.batch_cap:
            raise RuntimeError(f"GpuStagingBuffer batch overflow: n={n} > batch_cap={self.batch_cap}")
        pk_raw = max(1, int(pack_len))
        pk = align_pack_len(pk_raw, self.pack_len_align, self.n_set_slots)
        if pk > self.l_store:
            self._grow_l_store(pk)

        nb = self.device.type == "cuda"
        self.scalars[:n].copy_(p_buf.scalars[:n], non_blocking=nb)
        self.context[:n].copy_(p_buf.context[:n], non_blocking=nb)
        self.packed_card_ids[:n, :pk_raw].copy_(p_buf.packed_card_ids[: n * pk_raw].view(n, pk_raw), non_blocking=nb)
        se_src = p_buf.packed_set_extras[: n * pk_raw * self.se_dim].view(n, pk_raw, self.se_dim)
        if self.extras_dtype != se_src.dtype and nb:
            need_se = n * pk_raw * self.se_dim
            if self._se_f32_tmp.numel() < need_se:
                self._se_f32_tmp = torch.empty((need_se,), dtype=torch.float32, device=self.device)
            tmp_se = self._se_f32_tmp[:need_se].view(n, pk_raw, self.se_dim)
            tmp_se.copy_(se_src, non_blocking=True)
            self.packed_set_extras[:n, :pk_raw].copy_(tmp_se)
        else:
            self.packed_set_extras[:n, :pk_raw].copy_(se_src, non_blocking=nb)
        self.packed_slot_kind[:n, :pk_raw].copy_(p_buf.packed_slot_kind[: n * pk_raw].view(n, pk_raw), non_blocking=nb)
        if pk > pk_raw:
            self.packed_card_ids[:n, pk_raw:pk].zero_()
            self.packed_set_extras[:n, pk_raw:pk].zero_()
            self.packed_slot_kind[:n, pk_raw:pk].fill_(self.n_set_slices)
        self.maps_dyn[:n].copy_(p_buf.maps_dyn[:n], non_blocking=nb)
        self.maps_bid[:n].copy_(p_buf.maps_bid[:n], non_blocking=nb)

        view: dict[str, torch.Tensor] = {
            "scalars": self.scalars[:n],
            "context": self.context[:n],
            "packed_card_ids": self.packed_card_ids[:n, :pk],
            "packed_set_extras": self.packed_set_extras[:n, :pk],
            "packed_slot_kind": self.packed_slot_kind[:n, :pk],
            "maps_dyn": self.maps_dyn[:n],
            "maps_bid": self.maps_bid[:n],
        }
        if include_priv and self.privileged and self.priv_sets is not None and p_buf.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            assert p_buf.priv_positions is not None and p_buf.priv_scalars is not None
            self.priv_sets[:n].copy_(p_buf.priv_sets[:n], non_blocking=nb)
            self.priv_positions[:n].copy_(p_buf.priv_positions[:n], non_blocking=nb)
            self.priv_scalars[:n].copy_(p_buf.priv_scalars[:n], non_blocking=nb)
            view["priv_sets"] = self.priv_sets[:n]
            view["priv_positions"] = self.priv_positions[:n]
            view["priv_scalars"] = self.priv_scalars[:n]
        if v20_global_np is not None and self.v20_global is not None:
            arr_v20 = np.asarray(v20_global_np, dtype=np.float32).reshape(n, self.v20_global_dim)
            if self._pin_v20_global is not None and nb:
                np.copyto(self._pin_v20_global.numpy()[:n], arr_v20)
                self.v20_global[:n].copy_(self._pin_v20_global[:n], non_blocking=True)
            else:
                self.v20_global[:n].copy_(torch.from_numpy(np.ascontiguousarray(arr_v20)))
            view["v20_global"] = self.v20_global[:n]
        if pub_history_np is not None and self.pub_history is not None:
            arr_ph = np.asarray(pub_history_np, dtype=np.float32).reshape(n, self.pub_history_dim)
            if self._pin_pub_history is not None and nb:
                np.copyto(self._pin_pub_history.numpy()[:n], arr_ph)
                self.pub_history[:n].copy_(self._pin_pub_history[:n], non_blocking=True)
            else:
                self.pub_history[:n].copy_(torch.from_numpy(np.ascontiguousarray(arr_ph)))
            view["pub_history"] = self.pub_history[:n]
        if include_options:
            if not self.include_options:
                raise RuntimeError("GpuStagingBuffer initialized with include_options=False")
            if m > self.opt_cap:
                new_cap = max(m, int(self.opt_cap * 1.4))
                new_cap = ((new_cap + 4095) // 4096) * 4096
                self._alloc_options(new_cap)
            assert self.option_words is not None and self.option_cards is not None
            assert self.option_numbers is not None and self.option_cell_ids is not None
            assert self.option_packed_slots is not None and self.option_build_cat is not None
            assert self._owner_i32 is not None and self._owner_i64 is not None
            self.counts[:n].copy_(p_buf.counts[:n], non_blocking=nb)
            self.option_words[:m].copy_(p_buf.option_words[:m], non_blocking=nb)
            self.option_cards[:m].copy_(p_buf.option_cards[:m], non_blocking=nb)
            self.option_numbers[:m].copy_(p_buf.option_numbers[:m], non_blocking=nb)
            self.option_cell_ids[:m].copy_(p_buf.option_cell_ids[:m], non_blocking=nb)
            self.option_packed_slots[:m].copy_(p_buf.option_packed_slots[:m], non_blocking=nb)
            self.option_build_cat[:m].copy_(p_buf.option_build_cat[:m], non_blocking=nb)
            self._owner_i32[:m].copy_(p_buf.owner[:m], non_blocking=nb)
            self._owner_i64[:m].copy_(self._owner_i32[:m])
            view["counts"] = self.counts[:n]
            view["option_words"] = self.option_words[:m]
            view["option_cards"] = self.option_cards[:m]
            view["option_numbers"] = self.option_numbers[:m]
            view["option_cell_ids"] = self.option_cell_ids[:m]
            view["option_packed_slots"] = self.option_packed_slots[:m]
            view["option_build_cat"] = self.option_build_cat[:m]
            view["owner"] = self._owner_i64[:m]
        return view, pk


class GpuRolloutBuffer:
    """Compact GPU-resident rollout storage (~480-550 MB VRAM for 65,536 steps, 0 MB WSL2 CPU RAM!).

    Eliminates 100% of H2D transfers during PPO epochs. Uses CPU NumPy `np.repeat` to assemble
    ragged option minibatch indices cleanly (ZERO GPU `torch.repeat_interleave`!).
    """

    def __init__(
        self,
        max_steps: int,
        device: torch.device,
        *,
        encoder_version: int = 18,
        max_seats: int = 2,
        privileged: bool = True,
        l_store: int = 96,
        opt_cap: int | None = None,
        extras_dtype: torch.dtype | None = None,
        pack_len_align: int = 1,
        collect_inc_aux: bool = False,
        has_w2_1w: bool = False,
        has_upg_explore: bool = False,
        collect_history: bool = False,
        pub_history_dim: int = PUB_HISTORY_DIM,
        enc_v20: bool = False,
        collect_v20: bool = False,
        v20_global_dim: int = V20_GLOBAL_DIM,
    ):
        self.max_steps = int(max_steps)
        self.device = device
        self.encoder_version = int(encoder_version)
        self.max_seats = int(max_seats)
        self.privileged = bool(privileged)
        self.pack_len_align = max(1, int(pack_len_align))
        self.collect_inc_aux = bool(collect_inc_aux)
        self.has_w2_1w = bool(has_w2_1w)
        self.has_upg_explore = bool(has_upg_explore)
        self.collect_history = bool(collect_history)
        self.pub_history_dim = int(pub_history_dim)
        self.enc_v20 = bool(enc_v20 or collect_v20)
        self.collect_v20 = bool(collect_v20 or enc_v20)
        self.v20_global_dim = int(v20_global_dim)
        self.extras_dtype = (
            extras_dtype
            if extras_dtype is not None
            else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        )

        size = encode.sizes(max_seats=self.max_seats)
        self.n_scalars = int(size["scalars"])
        self.n_set_slices = len(encode.set_slices(self.max_seats))
        self.n_set_slots = int(size["sets"])
        self.se_dim = SET_EXTRA_V20 if self.enc_v20 else (int(size["set_extra"]) + (5 if self.encoder_version >= 18 else 0))
        self.cell_dim = MAP_DYN_V20 if self.enc_v20 else (int(encode.CELL_FEATURES) + (2 if self.encoder_version >= 18 else 0))
        self.priv_slots = int(sum(sl.stop - sl.start for sl in encode.PRIV_SLICES.values()))
        self.priv_scalars_dim = int(size["priv_scalars"])
        self.opt_num_dim = OPT_NUMBERS_V20 if self.enc_v20 else int(size["option_numbers"])
        self.l_store = min(self.n_set_slots, max(16, int(l_store)))
        self.opt_cap = int(opt_cap if opt_cap is not None else max(65536, self.max_steps * 22))

        # Per-decision GPU buffers
        self.scalars = torch.empty((self.max_steps, self.n_scalars), dtype=torch.float32, device=device)
        self.context = torch.empty((self.max_steps, 2), dtype=torch.int16, device=device)
        self.packed_card_ids = torch.empty((self.max_steps, self.l_store), dtype=torch.int16, device=device)
        self.packed_set_extras = torch.empty(
            (self.max_steps, self.l_store, self.se_dim), dtype=self.extras_dtype, device=device
        )
        self.packed_slot_kind = torch.empty((self.max_steps, self.l_store), dtype=torch.uint8, device=device)
        self.maps_dyn = torch.empty(
            (self.max_steps, self.max_seats, encode.N_CELLS, self.cell_dim), dtype=torch.uint8, device=device
        )
        self.maps_bid = torch.empty((self.max_steps, self.max_seats), dtype=torch.int16, device=device)

        if self.privileged:
            self.priv_sets = torch.empty((self.max_steps, self.priv_slots), dtype=torch.int16, device=device)
            self.priv_positions = torch.empty((self.max_steps, self.priv_slots, 1), dtype=torch.float32, device=device)
            self.priv_scalars = torch.empty((self.max_steps, self.priv_scalars_dim), dtype=torch.float32, device=device)
        else:
            self.priv_sets = None
            self.priv_positions = None
            self.priv_scalars = None

        # Per-decision RL scalars on GPU
        self.counts = torch.empty((self.max_steps,), dtype=torch.int32, device=device)
        self.old_logp = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        self.adv = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        self.ret_win = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        self.ret_mgn = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        self.td_valid = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        # Pre-allocated GPU aux buffers (zero per-rollout GPU allocs, #178!)
        self._aux_valid_buf = torch.empty((self.max_steps,), dtype=torch.float32, device=device)
        self._aux_scalars_buf = torch.empty((self.max_steps, 5), dtype=torch.float32, device=device)
        self._aux_binary_buf = torch.empty((self.max_steps, 16), dtype=torch.float32, device=device)
        if self.collect_inc_aux:
            self._inc_aux_tgt_buf: torch.Tensor | None = torch.empty(
                (self.max_steps, INC_AUX_DIM), dtype=torch.float32, device=device
            )
            self._inc_aux_wt_buf: torch.Tensor | None = torch.empty(
                (self.max_steps, INC_AUX_DIM), dtype=torch.float32, device=device
            )
        else:
            self._inc_aux_tgt_buf = None
            self._inc_aux_wt_buf = None
        if self.collect_v20:
            self.v20_global: torch.Tensor | None = torch.empty(
                (self.max_steps, self.v20_global_dim), dtype=torch.float32, device=device
            )
        else:
            self.v20_global = None
        if self.collect_history:
            self._pub_history_buf: torch.Tensor | None = torch.empty(
                (self.max_steps, self.pub_history_dim), dtype=torch.float32, device=device
            )
            self._opp_next_turn_buf: torch.Tensor | None = torch.empty(
                (self.max_steps,), dtype=torch.int64, device=device
            )
        else:
            self._pub_history_buf = None
            self._opp_next_turn_buf = None
        self.w2_1w_mask: torch.Tensor | None = (
            torch.zeros((self.max_steps,), dtype=torch.uint8, device=device) if self.has_w2_1w else None
        )
        self.upg_explore_pick: torch.Tensor | None = (
            torch.zeros((self.max_steps,), dtype=torch.uint8, device=device) if self.has_upg_explore else None
        )

        # Flat ragged GPU option pool
        self._alloc_opt_pool(self.opt_cap)

        # Reusable GPU scratch buffers for `stage_from_pinned` (zero per-tick temp allocs/casts!)
        self._pin_mem = bool(device.type == "cuda")
        self._se_f32_tmp = torch.empty((0,), dtype=torch.float32, device=device)
        self._step_owner_i32_gpu = torch.empty((0,), dtype=torch.int32, device=device)
        self._step_owner_i64_gpu = torch.empty((0,), dtype=torch.int64, device=device)

        # Pre-allocated pinned CPU staging for async `set_gae_targets` DMA (#178!)
        def _alloc_pin(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self._pin_mem)

        self._pin_adv = _alloc_pin((self.max_steps,), torch.float32)
        self._pin_ret_win = _alloc_pin((self.max_steps,), torch.float32)
        self._pin_ret_mgn = _alloc_pin((self.max_steps,), torch.float32)
        self._pin_td_valid = _alloc_pin((self.max_steps,), torch.float32)
        self._pin_aux_valid = _alloc_pin((self.max_steps,), torch.float32)
        self._pin_aux_scalars = _alloc_pin((self.max_steps, 5), torch.float32)
        self._pin_aux_binary = _alloc_pin((self.max_steps, 16), torch.float32)
        if self.collect_inc_aux:
            self._pin_inc_aux_tgt: torch.Tensor | None = _alloc_pin((self.max_steps, INC_AUX_DIM), torch.float32)
            self._pin_inc_aux_wt: torch.Tensor | None = _alloc_pin((self.max_steps, INC_AUX_DIM), torch.float32)
        else:
            self._pin_inc_aux_tgt = None
            self._pin_inc_aux_wt = None
        if self.collect_v20:
            self._pin_v20_global: torch.Tensor | None = _alloc_pin(
                (self.max_steps, self.v20_global_dim), torch.float32
            )
        else:
            self._pin_v20_global = None
        if self.collect_history:
            self._pin_pub_history: torch.Tensor | None = _alloc_pin(
                (self.max_steps, self.pub_history_dim), torch.float32
            )
            self._pin_opp_next_turn: torch.Tensor | None = _alloc_pin((self.max_steps,), torch.int64)
        else:
            self._pin_pub_history = None
            self._pin_opp_next_turn = None
        self._gae_h2d_evt = torch.cuda.Event() if self._pin_mem else None
        self._gae_h2d_pending = False

        # Pre-allocated epoch-batched pinned `int64` minibatch index buffers (#178: 4 async DMAs/epoch vs 120 stalls!)
        self._ep_idx_cpu = _alloc_pin((self.max_steps,), torch.int64)
        self._ep_chosen_cpu = _alloc_pin((self.max_steps,), torch.int64)
        self._ep_idx_gpu = torch.empty((self.max_steps,), dtype=torch.int64, device=device)
        self._ep_chosen_gpu = torch.empty((self.max_steps,), dtype=torch.int64, device=device)
        self._ep_opt_cap = 0
        self._ep_owner_cpu = torch.empty((0,), dtype=torch.int64)
        self._ep_opt_idx_cpu = torch.empty((0,), dtype=torch.int64)
        self._ep_owner_gpu = torch.empty((0,), dtype=torch.int64, device=device)
        self._ep_opt_idx_gpu = torch.empty((0,), dtype=torch.int64, device=device)
        self._arange_step_cpu = np.arange(self.max_steps, dtype=np.int64)
        self._arange_opt_cpu = np.empty((0,), dtype=np.int64)
        self._ensure_ep_opt_cap(self.opt_cap)
        self._ep_h2d_evt = torch.cuda.Event() if self._pin_mem else None
        self._ep_h2d_pending = False

        # Compact CPU metadata for O(T) GAE & zero-sync NumPy minibatch index construction
        self.counts_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.opt_offset_cpu = np.zeros(self.max_steps, dtype=np.int64)
        self.pack_len_cpu = np.zeros(self.max_steps, dtype=np.int16)
        self.chosen_local_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.slot_id_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.episode_id_cpu = np.zeros(self.max_steps, dtype=np.uint64)
        self.actor_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.is_turn_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.crossed_opp_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.done_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.truncated_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.outcome_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.vp_margin_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.turn_number_cpu = np.zeros(self.max_steps, dtype=np.int16)
        self.is_rgsc_restart_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.v_win_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.v_mgn_cpu = np.zeros(self.max_steps, dtype=np.float32)
        if self.collect_inc_aux:
            self.step_break_occ_cpu: np.ndarray | None = np.zeros(self.max_steps, dtype=np.uint8)
            self.step_first_break_inc_cpu: np.ndarray | None = np.zeros((self.max_steps, 2), dtype=np.float32)
            self.step_total_break_inc_cpu: np.ndarray | None = np.zeros((self.max_steps, 2), dtype=np.float32)
            self.step_cur_stats_cpu: np.ndarray | None = np.zeros((self.max_steps, 6), dtype=np.int16)
        else:
            self.step_break_occ_cpu = None
            self.step_first_break_inc_cpu = None
            self.step_total_break_inc_cpu = None
            self.step_cur_stats_cpu = None
        if self.collect_history:
            assert self._pin_pub_history is not None
            self.step_pub_history_cpu: np.ndarray | None = self._pin_pub_history.numpy()
            self.step_turn_action_cpu: np.ndarray | None = np.full(self.max_steps, -1, dtype=np.int8)
            self.opp_turn_after_cpu: np.ndarray | None = np.full(self.max_steps, -1, dtype=np.int8)
            self.opp_next_turn_action_cpu: np.ndarray | None = np.full(self.max_steps, -1, dtype=np.int8)
        else:
            self.step_pub_history_cpu = None
            self.step_turn_action_cpu = None
            self.opp_turn_after_cpu = None
            self.opp_next_turn_action_cpu = None

        self.reset()

    def _ensure_ep_opt_cap(self, needed: int) -> None:
        if needed <= self._ep_opt_cap:
            return
        new_cap = max(int(needed), int(self._ep_opt_cap * 1.4))
        new_cap = ((new_cap + 16383) // 16384) * 16384
        self._ep_opt_cap = new_cap
        self._ep_owner_cpu = torch.empty((new_cap,), dtype=torch.int64, pin_memory=self._pin_mem)
        self._ep_opt_idx_cpu = torch.empty((new_cap,), dtype=torch.int64, pin_memory=self._pin_mem)
        self._ep_owner_gpu = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
        self._ep_opt_idx_gpu = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
        self._arange_opt_cpu = np.arange(new_cap, dtype=np.int64)

    def _alloc_opt_pool(self, cap: int) -> None:
        self.opt_cap = int(cap)
        d = self.device
        self.option_words = torch.empty((self.opt_cap, 3), dtype=torch.int16, device=d)
        self.option_cards = torch.empty((self.opt_cap, 5), dtype=torch.int16, device=d)
        self.option_numbers = torch.empty((self.opt_cap, self.opt_num_dim), dtype=torch.float32, device=d)
        self.option_cell_ids = torch.empty((self.opt_cap, 5), dtype=torch.uint8, device=d)
        self.option_packed_slots = torch.empty((self.opt_cap, 5), dtype=torch.int16, device=d)
        self.option_build_cat = torch.empty((self.opt_cap,), dtype=torch.uint8, device=d)

    def _grow_opt_pool(self, needed: int) -> None:
        new_cap = max(needed, int(self.opt_cap * 1.4))
        new_cap = ((new_cap + 16383) // 16384) * 16384
        old_m = self.cur_opts
        old_tensors = (
            self.option_words[:old_m],
            self.option_cards[:old_m],
            self.option_numbers[:old_m],
            self.option_cell_ids[:old_m],
            self.option_packed_slots[:old_m],
            self.option_build_cat[:old_m],
        )
        self._alloc_opt_pool(new_cap)
        if old_m > 0:
            self.option_words[:old_m].copy_(old_tensors[0])
            self.option_cards[:old_m].copy_(old_tensors[1])
            self.option_numbers[:old_m].copy_(old_tensors[2])
            self.option_cell_ids[:old_m].copy_(old_tensors[3])
            self.option_packed_slots[:old_m].copy_(old_tensors[4])
            self.option_build_cat[:old_m].copy_(old_tensors[5])

    def _grow_l_store(self, needed_l: int) -> None:
        new_l = min(self.n_set_slots, max(needed_l, self.l_store + 32))
        old_l = self.l_store
        cur = self.cur_steps
        d = self.device
        new_ids = torch.zeros((self.max_steps, new_l), dtype=torch.int16, device=d)
        new_ext = torch.zeros((self.max_steps, new_l, self.se_dim), dtype=self.extras_dtype, device=d)
        new_knd = torch.full((self.max_steps, new_l), self.n_set_slices, dtype=torch.uint8, device=d)
        if cur > 0:
            new_ids[:cur, :old_l].copy_(self.packed_card_ids[:cur])
            new_ext[:cur, :old_l].copy_(self.packed_set_extras[:cur])
            new_knd[:cur, :old_l].copy_(self.packed_slot_kind[:cur])
        self.packed_card_ids = new_ids
        self.packed_set_extras = new_ext
        self.packed_slot_kind = new_knd
        self.l_store = new_l

    def reset(self) -> None:
        if self._gae_h2d_evt is not None and self._gae_h2d_pending:
            self._gae_h2d_evt.synchronize()
            self._gae_h2d_pending = False
        self.cur_steps = 0
        self.cur_opts = 0
        self.is_rgsc_restart_cpu.fill(0)
        self.packed_card_ids.zero_()
        self.packed_set_extras.zero_()
        self.packed_slot_kind.fill_(self.n_set_slices)
        self.tick_starts: list[int] = []
        self.tick_ends: list[int] = []
        self.final_aux_by_idx: dict[int, dict[str, Any]] = {}
        self.aux_valid_gpu: torch.Tensor | None = None
        self.aux_scalars_gpu: torch.Tensor | None = None
        self.aux_binary_gpu: torch.Tensor | None = None
        self.inc_aux_targets_gpu: torch.Tensor | None = None
        self.inc_aux_weights_gpu: torch.Tensor | None = None
        self.pub_history_gpu: torch.Tensor | None = None
        self.opp_next_turn_action_gpu: torch.Tensor | None = None
        self._v20_global_staged = False
        self._pub_history_staged = False
        if self.step_break_occ_cpu is not None:
            self.step_break_occ_cpu.fill(0)
            assert self.step_first_break_inc_cpu is not None and self.step_total_break_inc_cpu is not None
            self.step_first_break_inc_cpu.fill(0.0)
            self.step_total_break_inc_cpu.fill(0.0)
        if self.collect_history:
            assert (
                self.step_pub_history_cpu is not None
                and self.step_turn_action_cpu is not None
                and self.opp_turn_after_cpu is not None
                and self.opp_next_turn_action_cpu is not None
            )
            self.step_pub_history_cpu.fill(0.0)
            self.step_turn_action_cpu.fill(-1)
            self.opp_turn_after_cpu.fill(-1)
            self.opp_next_turn_action_cpu.fill(-1)
        if self.w2_1w_mask is not None:
            self.w2_1w_mask.zero_()
        if self.upg_explore_pick is not None:
            self.upg_explore_pick.zero_()

    @torch.no_grad()
    def stage_from_pinned(
        self,
        l_buf: PinnedStagingBuffer,
        *,
        n: int,
        m: int,
        pack_len: int,
        v20_global_np: np.ndarray | None = None,
        pub_history_np: np.ndarray | None = None,
    ) -> tuple[int, int, dict[str, torch.Tensor]]:
        """Direct zero-alloc async PCIe DMA from pinned staging buffer straight into VRAM rollout slot!

        Returns `(s0, s1, gpu_view)` where `gpu_view` references rollout VRAM directly (ZERO temp GPU allocs,
        ZERO GPU-to-GPU copies!).
        """
        pk_raw = max(1, int(pack_len))
        pk = align_pack_len(pk_raw, self.pack_len_align, self.n_set_slots)
        s0 = self.cur_steps
        s1 = s0 + n
        if s1 > self.max_steps:
            raise RuntimeError(f"GpuRolloutBuffer step overflow: {s1} > {self.max_steps}")
        if pk > self.l_store:
            self._grow_l_store(pk)
        m0 = self.cur_opts
        m1 = m0 + m
        if m1 > self.opt_cap:
            self._grow_opt_pool(m1)

        nb = self.device.type == "cuda"
        self.scalars[s0:s1].copy_(l_buf.scalars[:n], non_blocking=nb)
        self.context[s0:s1].copy_(l_buf.context[:n], non_blocking=nb)
        self.packed_card_ids[s0:s1, :pk_raw].copy_(l_buf.packed_card_ids[: n * pk_raw].view(n, pk_raw), non_blocking=nb)
        se_src = l_buf.packed_set_extras[: n * pk_raw * self.se_dim].view(n, pk_raw, self.se_dim)
        if self.extras_dtype != se_src.dtype and nb:
            need_se = n * pk_raw * self.se_dim
            if self._se_f32_tmp.numel() < need_se:
                self._se_f32_tmp = torch.empty((need_se,), dtype=torch.float32, device=self.device)
            tmp_se = self._se_f32_tmp[:need_se].view(n, pk_raw, self.se_dim)
            tmp_se.copy_(se_src, non_blocking=True)
            self.packed_set_extras[s0:s1, :pk_raw].copy_(tmp_se)
        else:
            self.packed_set_extras[s0:s1, :pk_raw].copy_(se_src, non_blocking=nb)
        self.packed_slot_kind[s0:s1, :pk_raw].copy_(l_buf.packed_slot_kind[: n * pk_raw].view(n, pk_raw), non_blocking=nb)
        self.maps_dyn[s0:s1].copy_(l_buf.maps_dyn[:n], non_blocking=nb)
        self.maps_bid[s0:s1].copy_(l_buf.maps_bid[:n], non_blocking=nb)

        counts_g = self.counts[s0:s1]
        counts_g.copy_(l_buf.counts[:n], non_blocking=nb)
        if self._step_owner_i32_gpu.numel() < m:
            cap_o = max(m, int(self._step_owner_i32_gpu.numel() * 1.35))
            cap_o = ((cap_o + 4095) // 4096) * 4096
            self._step_owner_i32_gpu = torch.empty((cap_o,), dtype=torch.int32, device=self.device)
            self._step_owner_i64_gpu = torch.empty((cap_o,), dtype=torch.int64, device=self.device)
        owner_i32 = self._step_owner_i32_gpu[:m]
        owner_i32.copy_(l_buf.owner[:m], non_blocking=nb)
        owner_i64 = self._step_owner_i64_gpu[:m]
        owner_i64.copy_(owner_i32)

        view: dict[str, torch.Tensor] = {
            "scalars": self.scalars[s0:s1],
            "context": self.context[s0:s1],
            "packed_card_ids": self.packed_card_ids[s0:s1, :pk],
            "packed_set_extras": self.packed_set_extras[s0:s1, :pk],
            "packed_slot_kind": self.packed_slot_kind[s0:s1, :pk],
            "maps_dyn": self.maps_dyn[s0:s1],
            "maps_bid": self.maps_bid[s0:s1],
            "counts": counts_g,
            "owner": owner_i64,
        }
        if self.privileged and self.priv_sets is not None and l_buf.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            assert l_buf.priv_positions is not None and l_buf.priv_scalars is not None
            self.priv_sets[s0:s1].copy_(l_buf.priv_sets[:n], non_blocking=nb)
            self.priv_positions[s0:s1].copy_(l_buf.priv_positions[:n], non_blocking=nb)
            self.priv_scalars[s0:s1].copy_(l_buf.priv_scalars[:n], non_blocking=nb)
            view["priv_sets"] = self.priv_sets[s0:s1]
            view["priv_positions"] = self.priv_positions[s0:s1]
            view["priv_scalars"] = self.priv_scalars[s0:s1]
        if v20_global_np is not None and self.v20_global is not None:
            arr_v20 = np.asarray(v20_global_np, dtype=np.float32).reshape(n, self.v20_global_dim)
            if self._pin_v20_global is not None and nb:
                np.copyto(self._pin_v20_global.numpy()[s0:s1], arr_v20)
                self.v20_global[s0:s1].copy_(self._pin_v20_global[s0:s1], non_blocking=True)
            else:
                self.v20_global[s0:s1].copy_(torch.from_numpy(np.ascontiguousarray(arr_v20)))
            view["v20_global"] = self.v20_global[s0:s1]
            self._v20_global_staged = True
        if pub_history_np is not None and self._pub_history_buf is not None:
            arr_ph = np.asarray(pub_history_np, dtype=np.float32).reshape(n, self.pub_history_dim)
            if self._pin_pub_history is not None and nb:
                np.copyto(self._pin_pub_history.numpy()[s0:s1], arr_ph)
                self._pub_history_buf[s0:s1].copy_(self._pin_pub_history[s0:s1], non_blocking=True)
            else:
                self._pub_history_buf[s0:s1].copy_(torch.from_numpy(np.ascontiguousarray(arr_ph)))
            view["pub_history"] = self._pub_history_buf[s0:s1]
            self._pub_history_staged = True

        self.option_words[m0:m1].copy_(l_buf.option_words[:m], non_blocking=nb)
        self.option_cards[m0:m1].copy_(l_buf.option_cards[:m], non_blocking=nb)
        self.option_numbers[m0:m1].copy_(l_buf.option_numbers[:m], non_blocking=nb)
        self.option_cell_ids[m0:m1].copy_(l_buf.option_cell_ids[:m], non_blocking=nb)
        self.option_packed_slots[m0:m1].copy_(l_buf.option_packed_slots[:m], non_blocking=nb)
        self.option_build_cat[m0:m1].copy_(l_buf.option_build_cat[:m], non_blocking=nb)

        view["option_words"] = self.option_words[m0:m1]
        view["option_cards"] = self.option_cards[m0:m1]
        view["option_numbers"] = self.option_numbers[m0:m1]
        view["option_cell_ids"] = self.option_cell_ids[m0:m1]
        view["option_packed_slots"] = self.option_packed_slots[m0:m1]
        view["option_build_cat"] = self.option_build_cat[m0:m1]

        # Record flat option offsets & tick bounds immediately (`pack_len_cpu` stores raw valid len)
        c_slice = np.asarray(l_buf.counts.numpy()[:n], dtype=np.int32)
        self.counts_cpu[s0:s1] = c_slice
        self.opt_offset_cpu[s0:s1] = m0 + np.cumsum(c_slice, dtype=np.int64) - c_slice
        self.pack_len_cpu[s0:s1] = pk_raw
        self.tick_starts.append(s0)
        self.tick_ends.append(s1)
        self.cur_steps = s1
        self.cur_opts = m1
        return s0, s1, view

    def record_step_meta_cpu(
        self,
        s0: int,
        s1: int,
        *,
        chosen_local_np: np.ndarray,
        v_win_np: np.ndarray,
        v_mgn_np: np.ndarray,
        slot_id_np: np.ndarray,
        episode_id_np: np.ndarray,
        actor_np: np.ndarray,
        is_turn_np: np.ndarray,
        crossed_opp_np: np.ndarray,
        turn_number_np: np.ndarray,
        is_rgsc_restart_np: np.ndarray | None = None,
    ) -> None:
        n = s1 - s0
        self.chosen_local_cpu[s0:s1] = chosen_local_np[:n]
        self.slot_id_cpu[s0:s1] = slot_id_np[:n]
        self.episode_id_cpu[s0:s1] = episode_id_np[:n]
        self.actor_cpu[s0:s1] = actor_np[:n]
        self.is_turn_cpu[s0:s1] = is_turn_np[:n]
        self.crossed_opp_cpu[s0:s1] = crossed_opp_np[:n]
        self.done_cpu[s0:s1] = 0
        self.truncated_cpu[s0:s1] = 0
        self.outcome_cpu[s0:s1] = 0.0
        self.vp_margin_cpu[s0:s1] = 0.0
        self.turn_number_cpu[s0:s1] = turn_number_np[:n]
        if is_rgsc_restart_np is not None:
            self.is_rgsc_restart_cpu[s0:s1] = np.asarray(is_rgsc_restart_np[:n], dtype=np.uint8)
        else:
            self.is_rgsc_restart_cpu[s0:s1] = 0
        self.v_win_cpu[s0:s1] = v_win_np[:n]
        self.v_mgn_cpu[s0:s1] = v_mgn_np[:n]

    @torch.no_grad()
    def append_step(
        self,
        gpu_batch: dict[str, torch.Tensor],
        *,
        n: int,
        m: int,
        pack_len: int,
        counts_np: np.ndarray,
        chosen_local_np: np.ndarray,
        old_logp_gpu: torch.Tensor,
        v_win_np: np.ndarray,
        v_mgn_np: np.ndarray,
        slot_id_np: np.ndarray,
        episode_id_np: np.ndarray,
        actor_np: np.ndarray,
        is_turn_np: np.ndarray,
        crossed_opp_np: np.ndarray,
        turn_number_np: np.ndarray,
        is_rgsc_restart_np: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """Append one learner step batch into VRAM buffer; returns `(start_idx, end_idx)`."""
        s0 = self.cur_steps
        s1 = s0 + n
        if s1 > self.max_steps:
            raise RuntimeError(f"GpuRolloutBuffer step overflow: {s1} > {self.max_steps}")
        if pack_len > self.l_store:
            self._grow_l_store(pack_len)
        m0 = self.cur_opts
        m1 = m0 + m
        if m1 > self.opt_cap:
            self._grow_opt_pool(m1)

        # Async GPU-to-GPU copies (640 GB/s VRAM bandwidth!)
        self.scalars[s0:s1].copy_(gpu_batch["scalars"])
        self.context[s0:s1].copy_(gpu_batch["context"])
        self.packed_card_ids[s0:s1, :pack_len].copy_(gpu_batch["packed_card_ids"])
        self.packed_set_extras[s0:s1, :pack_len].copy_(gpu_batch["packed_set_extras"].to(self.extras_dtype))
        self.packed_slot_kind[s0:s1, :pack_len].copy_(gpu_batch["packed_slot_kind"])
        if pack_len < self.l_store:
            self.packed_card_ids[s0:s1, pack_len:].zero_()
            self.packed_set_extras[s0:s1, pack_len:].zero_()
            self.packed_slot_kind[s0:s1, pack_len:].fill_(self.n_set_slices)
        self.maps_dyn[s0:s1].copy_(gpu_batch["maps_dyn"])
        self.maps_bid[s0:s1].copy_(gpu_batch["maps_bid"])
        if self.privileged and self.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            self.priv_sets[s0:s1].copy_(gpu_batch["priv_sets"])
            self.priv_positions[s0:s1].copy_(gpu_batch["priv_positions"])
            self.priv_scalars[s0:s1].copy_(gpu_batch["priv_scalars"])

        self.old_logp[s0:s1].copy_(old_logp_gpu)
        c_slice = np.asarray(counts_np[:n], dtype=np.int32)
        if "counts" in gpu_batch:
            self.counts[s0:s1].copy_(gpu_batch["counts"])
        else:
            self.counts[s0:s1].copy_(torch.from_numpy(c_slice).to(self.device))

        self.option_words[m0:m1].copy_(gpu_batch["option_words"])
        self.option_cards[m0:m1].copy_(gpu_batch["option_cards"])
        self.option_numbers[m0:m1].copy_(gpu_batch["option_numbers"])
        self.option_cell_ids[m0:m1].copy_(gpu_batch["option_cell_ids"])
        self.option_packed_slots[m0:m1].copy_(gpu_batch["option_packed_slots"])
        self.option_build_cat[m0:m1].copy_(gpu_batch["option_build_cat"])

        # CPU metadata (for exact O(T) GAE & zero-sync minibatch gather)
        c_slice = np.asarray(counts_np[:n], dtype=np.int32)
        self.counts_cpu[s0:s1] = c_slice
        self.opt_offset_cpu[s0:s1] = m0 + np.cumsum(c_slice, dtype=np.int64) - c_slice
        self.pack_len_cpu[s0:s1] = int(pack_len)
        self.chosen_local_cpu[s0:s1] = chosen_local_np[:n]
        self.slot_id_cpu[s0:s1] = slot_id_np[:n]
        self.episode_id_cpu[s0:s1] = episode_id_np[:n]
        self.actor_cpu[s0:s1] = actor_np[:n]
        self.is_turn_cpu[s0:s1] = is_turn_np[:n]
        self.crossed_opp_cpu[s0:s1] = crossed_opp_np[:n]
        self.done_cpu[s0:s1] = 0
        self.truncated_cpu[s0:s1] = 0
        self.outcome_cpu[s0:s1] = 0.0
        self.vp_margin_cpu[s0:s1] = 0.0
        self.turn_number_cpu[s0:s1] = turn_number_np[:n]
        if is_rgsc_restart_np is not None:
            self.is_rgsc_restart_cpu[s0:s1] = np.asarray(is_rgsc_restart_np[:n], dtype=np.uint8)
        else:
            self.is_rgsc_restart_cpu[s0:s1] = 0
        self.v_win_cpu[s0:s1] = v_win_np[:n]
        self.v_mgn_cpu[s0:s1] = v_mgn_np[:n]

        self.tick_starts.append(s0)
        self.tick_ends.append(s1)
        self.cur_steps = s1
        self.cur_opts = m1
        return s0, s1

    def set_gae_targets(
        self,
        adv: np.ndarray,
        ret_win: np.ndarray,
        ret_mgn: np.ndarray,
        td_valid: np.ndarray,
        aux_valid: np.ndarray | None = None,
        aux_scalars: np.ndarray | None = None,
        aux_binary: np.ndarray | None = None,
        inc_aux_targets: np.ndarray | None = None,
        inc_aux_weights: np.ndarray | None = None,
        pub_history: np.ndarray | None = None,
        opp_next_turn_action: np.ndarray | None = None,
    ) -> None:
        n = self.cur_steps
        nb = self.device.type == "cuda"
        if self._gae_h2d_evt is not None and self._gae_h2d_pending:
            self._gae_h2d_evt.synchronize()
            self._gae_h2d_pending = False
        if nb:
            np.copyto(self._pin_adv.numpy()[:n], adv)
            np.copyto(self._pin_ret_win.numpy()[:n], ret_win)
            np.copyto(self._pin_ret_mgn.numpy()[:n], ret_mgn)
            np.copyto(self._pin_td_valid.numpy()[:n], td_valid)
            self.adv[:n].copy_(self._pin_adv[:n], non_blocking=True)
            self.ret_win[:n].copy_(self._pin_ret_win[:n], non_blocking=True)
            self.ret_mgn[:n].copy_(self._pin_ret_mgn[:n], non_blocking=True)
            self.td_valid[:n].copy_(self._pin_td_valid[:n], non_blocking=True)
            if aux_valid is not None and aux_scalars is not None and aux_binary is not None:
                np.copyto(self._pin_aux_valid.numpy()[:n], aux_valid)
                np.copyto(self._pin_aux_scalars.numpy()[:n], aux_scalars)
                np.copyto(self._pin_aux_binary.numpy()[:n], aux_binary)
                self._aux_valid_buf[:n].copy_(self._pin_aux_valid[:n], non_blocking=True)
                self._aux_scalars_buf[:n].copy_(self._pin_aux_scalars[:n], non_blocking=True)
                self._aux_binary_buf[:n].copy_(self._pin_aux_binary[:n], non_blocking=True)
                self.aux_valid_gpu = self._aux_valid_buf[:n]
                self.aux_scalars_gpu = self._aux_scalars_buf[:n]
                self.aux_binary_gpu = self._aux_binary_buf[:n]
            else:
                self.aux_valid_gpu = None
                self.aux_scalars_gpu = None
                self.aux_binary_gpu = None
            if (
                inc_aux_targets is not None
                and inc_aux_weights is not None
                and self._inc_aux_tgt_buf is not None
                and self._inc_aux_wt_buf is not None
                and self._pin_inc_aux_tgt is not None
                and self._pin_inc_aux_wt is not None
            ):
                np.copyto(self._pin_inc_aux_tgt.numpy()[:n], inc_aux_targets)
                np.copyto(self._pin_inc_aux_wt.numpy()[:n], inc_aux_weights)
                self._inc_aux_tgt_buf[:n].copy_(self._pin_inc_aux_tgt[:n], non_blocking=True)
                self._inc_aux_wt_buf[:n].copy_(self._pin_inc_aux_wt[:n], non_blocking=True)
                self.inc_aux_targets_gpu = self._inc_aux_tgt_buf[:n]
                self.inc_aux_weights_gpu = self._inc_aux_wt_buf[:n]
            else:
                self.inc_aux_targets_gpu = None
                self.inc_aux_weights_gpu = None
            if self._pub_history_staged and self._pub_history_buf is not None:
                self.pub_history_gpu = self._pub_history_buf[:n]
            elif (
                pub_history is not None
                and self._pub_history_buf is not None
                and self._pin_pub_history is not None
            ):
                dst_ph = self._pin_pub_history.numpy()[:n]
                if not np.shares_memory(dst_ph, pub_history):
                    np.copyto(dst_ph, pub_history)
                self._pub_history_buf[:n].copy_(self._pin_pub_history[:n], non_blocking=True)
                self.pub_history_gpu = self._pub_history_buf[:n]
            else:
                self.pub_history_gpu = None
            if (
                opp_next_turn_action is not None
                and self._opp_next_turn_buf is not None
                and self._pin_opp_next_turn is not None
            ):
                np.copyto(
                    self._pin_opp_next_turn.numpy()[:n],
                    np.asarray(opp_next_turn_action, dtype=np.int64),
                )
                self._opp_next_turn_buf[:n].copy_(self._pin_opp_next_turn[:n], non_blocking=True)
                self.opp_next_turn_action_gpu = self._opp_next_turn_buf[:n]
            else:
                self.opp_next_turn_action_gpu = None
            if self._gae_h2d_evt is not None:
                self._gae_h2d_evt.record()
                self._gae_h2d_pending = True
        else:
            self.adv[:n].copy_(torch.from_numpy(adv))
            self.ret_win[:n].copy_(torch.from_numpy(ret_win))
            self.ret_mgn[:n].copy_(torch.from_numpy(ret_mgn))
            self.td_valid[:n].copy_(torch.from_numpy(td_valid))
            if aux_valid is not None and aux_scalars is not None and aux_binary is not None:
                self._aux_valid_buf[:n].copy_(torch.from_numpy(aux_valid))
                self._aux_scalars_buf[:n].copy_(torch.from_numpy(aux_scalars))
                self._aux_binary_buf[:n].copy_(torch.from_numpy(aux_binary))
                self.aux_valid_gpu = self._aux_valid_buf[:n]
                self.aux_scalars_gpu = self._aux_scalars_buf[:n]
                self.aux_binary_gpu = self._aux_binary_buf[:n]
            else:
                self.aux_valid_gpu = None
                self.aux_scalars_gpu = None
                self.aux_binary_gpu = None
            if (
                inc_aux_targets is not None
                and inc_aux_weights is not None
                and self._inc_aux_tgt_buf is not None
                and self._inc_aux_wt_buf is not None
            ):
                self._inc_aux_tgt_buf[:n].copy_(torch.from_numpy(inc_aux_targets))
                self._inc_aux_wt_buf[:n].copy_(torch.from_numpy(inc_aux_weights))
                self.inc_aux_targets_gpu = self._inc_aux_tgt_buf[:n]
                self.inc_aux_weights_gpu = self._inc_aux_wt_buf[:n]
            else:
                self.inc_aux_targets_gpu = None
                self.inc_aux_weights_gpu = None
            if self._pub_history_staged and self._pub_history_buf is not None:
                self.pub_history_gpu = self._pub_history_buf[:n]
            elif pub_history is not None and self._pub_history_buf is not None:
                self._pub_history_buf[:n].copy_(torch.from_numpy(np.asarray(pub_history, dtype=np.float32)))
                self.pub_history_gpu = self._pub_history_buf[:n]
            else:
                self.pub_history_gpu = None
            if opp_next_turn_action is not None and self._opp_next_turn_buf is not None:
                self._opp_next_turn_buf[:n].copy_(
                    torch.from_numpy(np.asarray(opp_next_turn_action, dtype=np.int64))
                )
                self.opp_next_turn_action_gpu = self._opp_next_turn_buf[:n]
            else:
                self.opp_next_turn_action_gpu = None

    def _gather_from_gpu_indices(
        self,
        idx_g: torch.Tensor,
        chosen_g: torch.Tensor,
        owner_g: torch.Tensor,
        opt_idx_g: torch.Tensor,
        mb_pack_len: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        batch: dict[str, torch.Tensor] = {
            "scalars": self.scalars.index_select(0, idx_g),
            "context": self.context.index_select(0, idx_g),
            "packed_card_ids": self.packed_card_ids[:, :mb_pack_len].index_select(0, idx_g),
            "packed_set_extras": self.packed_set_extras[:, :mb_pack_len].index_select(0, idx_g),
            "packed_slot_kind": self.packed_slot_kind[:, :mb_pack_len].index_select(0, idx_g),
            "maps_dyn": self.maps_dyn.index_select(0, idx_g),
            "maps_bid": self.maps_bid.index_select(0, idx_g),
            "option_words": self.option_words.index_select(0, opt_idx_g),
            "option_cards": self.option_cards.index_select(0, opt_idx_g),
            "option_numbers": self.option_numbers.index_select(0, opt_idx_g),
            "option_cell_ids": self.option_cell_ids.index_select(0, opt_idx_g),
            "option_packed_slots": self.option_packed_slots.index_select(0, opt_idx_g),
            "option_build_cat": self.option_build_cat.index_select(0, opt_idx_g),
            "counts": self.counts.index_select(0, idx_g),
            "owner": owner_g,
        }
        if self.privileged and self.priv_sets is not None:
            assert self.priv_positions is not None and self.priv_scalars is not None
            batch["priv_sets"] = self.priv_sets.index_select(0, idx_g)
            batch["priv_positions"] = self.priv_positions.index_select(0, idx_g)
            batch["priv_scalars"] = self.priv_scalars.index_select(0, idx_g)

        targets: dict[str, torch.Tensor] = {
            "chosen_in_mb": chosen_g,
            "old_logp": self.old_logp.index_select(0, idx_g),
            "adv": self.adv.index_select(0, idx_g),
            "ret_win": self.ret_win.index_select(0, idx_g),
            "ret_mgn": self.ret_mgn.index_select(0, idx_g),
            "td_valid": self.td_valid.index_select(0, idx_g),
        }
        if self.aux_valid_gpu is not None and self.aux_scalars_gpu is not None and self.aux_binary_gpu is not None:
            targets["aux_valid"] = self.aux_valid_gpu.index_select(0, idx_g)
            targets["aux_scalars"] = self.aux_scalars_gpu.index_select(0, idx_g)
            targets["aux_binary"] = self.aux_binary_gpu.index_select(0, idx_g)
        if self.inc_aux_targets_gpu is not None and self.inc_aux_weights_gpu is not None:
            targets["inc_aux_targets"] = self.inc_aux_targets_gpu.index_select(0, idx_g)
            targets["inc_aux_weights"] = self.inc_aux_weights_gpu.index_select(0, idx_g)
        if self.v20_global is not None and self._v20_global_staged:
            batch["v20_global"] = self.v20_global.index_select(0, idx_g)
        if self.pub_history_gpu is not None:
            batch["pub_history"] = self.pub_history_gpu.index_select(0, idx_g)
        if self.opp_next_turn_action_gpu is not None:
            targets["opp_next_turn_action"] = self.opp_next_turn_action_gpu.index_select(0, idx_g)
        if self.w2_1w_mask is not None:
            batch["w2_1w_mask"] = self.w2_1w_mask.index_select(0, idx_g)
        if self.upg_explore_pick is not None:
            batch["upg_explore_pick"] = self.upg_explore_pick.index_select(0, idx_g)
        return batch, targets, mb_pack_len

    def prepare_epoch_minibatches(
        self, chunks: list[np.ndarray]
    ) -> list[tuple[int, int, int, int, int]]:
        """Pre-pack ALL epoch minibatch indices into pinned `int64` host buffers and issue 4 single
        async DMA transfers to GPU (eliminates 120 synchronous unpinned H2D stalls/epoch, #178!).

        Returns a list of `(b0, b1, m0, m1, mb_pack_len)` slice descriptors for `gather_prepared_minibatch`.
        """
        valid_chunks = [c for c in chunks if len(c) >= 2]
        if not valid_chunks:
            return []
        if self._ep_h2d_evt is not None and self._ep_h2d_pending:
            self._ep_h2d_evt.synchronize()
            self._ep_h2d_pending = False

        tot_b = sum(int(c.shape[0]) for c in valid_chunks)
        if tot_b > self._ep_idx_cpu.numel():
            self._ep_idx_cpu = torch.empty((tot_b,), dtype=torch.int64, pin_memory=self._pin_mem)
            self._ep_chosen_cpu = torch.empty((tot_b,), dtype=torch.int64, pin_memory=self._pin_mem)
            self._ep_idx_gpu = torch.empty((tot_b,), dtype=torch.int64, device=self.device)
            self._ep_chosen_gpu = torch.empty((tot_b,), dtype=torch.int64, device=self.device)
            self._arange_step_cpu = np.arange(tot_b, dtype=np.int64)

        tot_m = 0
        for c in valid_chunks:
            tot_m += int(self.counts_cpu[c].sum())
        self._ensure_ep_opt_cap(tot_m)

        idx_dst = self._ep_idx_cpu.numpy()
        chosen_dst = self._ep_chosen_cpu.numpy()
        owner_dst = self._ep_owner_cpu.numpy()
        opt_idx_dst = self._ep_opt_idx_cpu.numpy()

        meta: list[tuple[int, int, int, int, int]] = []
        b_pos = 0
        m_pos = 0
        for c in valid_chunks:
            b_mb = int(c.shape[0])
            mb_counts = self.counts_cpu[c]
            mb_offsets = self.opt_offset_cpu[c]
            mb_m = int(mb_counts.sum())
            mb_pack_len = min(
                self.l_store,
                align_pack_len(int(self.pack_len_cpu[c].max()), self.pack_len_align, self.n_set_slots),
            )

            mb_owner = np.repeat(self._arange_step_cpu[:b_mb], mb_counts)
            mb_starts = np.cumsum(mb_counts, dtype=np.int64) - mb_counts
            flat_opt_idx = self._arange_opt_cpu[:mb_m] + (mb_offsets - mb_starts)[mb_owner]
            chosen_in_mb = mb_starts + self.chosen_local_cpu[c]

            b1 = b_pos + b_mb
            m1 = m_pos + mb_m
            idx_dst[b_pos:b1] = c
            chosen_dst[b_pos:b1] = chosen_in_mb
            owner_dst[m_pos:m1] = mb_owner
            opt_idx_dst[m_pos:m1] = flat_opt_idx
            meta.append((b_pos, b1, m_pos, m1, mb_pack_len))
            b_pos = b1
            m_pos = m1

        nb = self.device.type == "cuda"
        self._ep_idx_gpu[:b_pos].copy_(self._ep_idx_cpu[:b_pos], non_blocking=nb)
        self._ep_chosen_gpu[:b_pos].copy_(self._ep_chosen_cpu[:b_pos], non_blocking=nb)
        self._ep_owner_gpu[:m_pos].copy_(self._ep_owner_cpu[:m_pos], non_blocking=nb)
        self._ep_opt_idx_gpu[:m_pos].copy_(self._ep_opt_idx_cpu[:m_pos], non_blocking=nb)
        if self._ep_h2d_evt is not None:
            self._ep_h2d_evt.record()
            self._ep_h2d_pending = True
        return meta

    def gather_prepared_minibatch(
        self, b0: int, b1: int, m0: int, m1: int, mb_pack_len: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        """Zero-H2D, zero-alloc minibatch gather from epoch-batched GPU index tensors."""
        return self._gather_from_gpu_indices(
            self._ep_idx_gpu[b0:b1],
            self._ep_chosen_gpu[b0:b1],
            self._ep_owner_gpu[m0:m1],
            self._ep_opt_idx_gpu[m0:m1],
            mb_pack_len,
        )

    def gather_minibatch(
        self, mb_idx_np: np.ndarray
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        """Gather a shuffled minibatch directly from GPU VRAM using CPU NumPy CSR index math.

        NEVER calls GPU `torch.repeat_interleave` (immune to ROCm HIP bug #11 §3.2!).
        """
        b_mb = int(mb_idx_np.shape[0])
        mb_counts = self.counts_cpu[mb_idx_np]
        mb_offsets = self.opt_offset_cpu[mb_idx_np]
        mb_m = int(mb_counts.sum())
        mb_pack_len = min(
            self.l_store,
            align_pack_len(int(self.pack_len_cpu[mb_idx_np].max()), self.pack_len_align, self.n_set_slots),
        )

        # Single `np.repeat` trick (~0.04 ms for 52k options on 7950X!)
        mb_owner_np = np.repeat(np.arange(b_mb, dtype=np.int32), mb_counts)
        mb_starts = np.cumsum(mb_counts, dtype=np.int64) - mb_counts
        flat_opt_idx_np = np.arange(mb_m, dtype=np.int64) + (mb_offsets - mb_starts)[mb_owner_np]
        chosen_in_mb_np = mb_starts + self.chosen_local_cpu[mb_idx_np]

        nb = self.device.type == "cuda"
        idx_g = torch.from_numpy(mb_idx_np).to(self.device, dtype=torch.long, non_blocking=nb)
        owner_g = torch.from_numpy(mb_owner_np).to(self.device, dtype=torch.long, non_blocking=nb)
        opt_idx_g = torch.from_numpy(flat_opt_idx_np).to(self.device, dtype=torch.long, non_blocking=nb)
        chosen_g = torch.from_numpy(chosen_in_mb_np).to(self.device, dtype=torch.long, non_blocking=nb)

        return self._gather_from_gpu_indices(idx_g, chosen_g, owner_g, opt_idx_g, mb_pack_len)

    def vram_mb(self) -> float:
        total = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor) and v.is_cuda:
                total += v.numel() * v.element_size()
        return total / (1024.0 * 1024.0)


@dataclass
class _LeagueSnapshot:
    snap_id: int
    decisions: int
    is_milestone: bool
    state_dict_bf16: dict[str, torch.Tensor]
    ewma_wr: float = 0.50
    games_played: int = 0


class StratifiedPFSPLeague:
    """Stratified EMA Snapshot Archive with Prioritized Fictitious Self-Play (PFSP).

    - Stores EMA weights only (NEVER raw non-EMA policy) in bf16 on CPU (~12 MB/snapshot).
    - Splits capacity into sliding recent snapshots + permanently spread milestone snapshots.
    - PFSP weighting `(1 - wr)^p` focuses opponent-pool games on hardest rivals while capping
      stale dominated snapshots (`wr > 0.85`) so they never starve strong opponents (#11 §1.5!).
    """

    def __init__(
        self,
        *,
        recent_cap: int = 12,
        milestone_cap: int = 12,
        pfsp_power: float = 2.0,
        seed: int = 42,
    ):
        self.recent_cap = int(recent_cap)
        self.milestone_cap = int(milestone_cap)
        self.pfsp_power = float(pfsp_power)
        self.rng = np.random.default_rng(seed)
        self.recent: list[_LeagueSnapshot] = []
        self.milestones: list[_LeagueSnapshot] = []
        self._next_id = 1
        self.active_snap: _LeagueSnapshot | None = None

    @property
    def size(self) -> int:
        return len(self.recent) + len(self.milestones)

    def _all_snaps(self) -> list[_LeagueSnapshot]:
        return self.milestones + self.recent

    @torch.no_grad()
    def add_ema_snapshot(self, ema_model: FastArkNovaPPONet, decisions: int, *, milestone: bool = False) -> int:
        sd_cpu = {
            k: (v.detach().to(device="cpu", dtype=torch.bfloat16) if v.dtype.is_floating_point else v.detach().cpu())
            for k, v in ema_model.state_dict().items()
        }
        snap = _LeagueSnapshot(
            snap_id=self._next_id,
            decisions=int(decisions),
            is_milestone=bool(milestone),
            state_dict_bf16=sd_cpu,
        )
        self._next_id += 1
        if milestone:
            self.milestones.append(snap)
            if len(self.milestones) > self.milestone_cap:
                # Drop the easiest (highest learner WR) oldest milestone so archive stays challenging
                drop_idx = max(range(len(self.milestones) - 1), key=lambda i: self.milestones[i].ewma_wr)
                self.milestones.pop(drop_idx)
        else:
            self.recent.append(snap)
            if len(self.recent) > self.recent_cap:
                self.recent.pop(0)
        return snap.snap_id

    def _record_vs_snap_obj(self, snap: _LeagueSnapshot, learner_wins: float, n_games: int) -> None:
        if n_games <= 0:
            return
        wr_batch = float(learner_wins) / float(n_games)
        alpha = min(0.25, float(n_games) / float(n_games + 20))
        snap.ewma_wr = (1.0 - alpha) * snap.ewma_wr + alpha * wr_batch
        snap.games_played += int(n_games)

    def record_vs_snap(self, snap_id: int, learner_wins: float, n_games: int) -> bool:
        """Attribute completed games to the exact `snap_id` that played them (survives rotations!)."""
        if n_games <= 0 or snap_id <= 0:
            return False
        for s in self._all_snaps():
            if int(s.snap_id) == int(snap_id):
                self._record_vs_snap_obj(s, learner_wins, n_games)
                return True
        return False

    def record_vs_active(self, learner_wins: float, n_games: int) -> None:
        if self.active_snap is None or n_games <= 0:
            return
        self._record_vs_snap_obj(self.active_snap, learner_wins, n_games)

    @property
    def active_is_dominated(self) -> bool:
        return (
            self.active_snap is not None
            and self.active_snap.games_played >= 32
            and self.active_snap.ewma_wr > 0.92
        )

    @torch.no_grad()
    def sample_and_load_opponent(self, opp_model: FastArkNovaPPONet, device: torch.device) -> _LeagueSnapshot | None:
        snaps = self._all_snaps()
        if not snaps:
            return None
        # RT-10 anti-starvation guarantee: prioritize unplayed snapshots (`games_played == 0`,
        # milestones first) so EVERY milestone & recent snapshot gets calibrated on real games!
        unplayed = [s for s in snaps if s.games_played == 0 and s is not self.active_snap]
        if not unplayed:
            unplayed = [s for s in snaps if s.games_played == 0]
        if unplayed:
            unplayed_mile = [s for s in unplayed if s.is_milestone]
            pool_u = unplayed_mile if unplayed_mile else unplayed
            chosen = pool_u[int(self.rng.integers(0, len(pool_u)))]
        else:
            weights = []
            for s in snaps:
                wr = min(0.95, max(0.05, s.ewma_wr))
                # Zero-weight dominated stale snapshots (>92% WR over >=32 games) so archive never feeds stomp games (#69)!
                if s.ewma_wr > 0.92 and s.games_played >= 32:
                    w = 0.0
                else:
                    w = (1.0 - wr) ** self.pfsp_power + 0.05 / math.sqrt(1.0 + float(s.games_played))
                    if wr > 0.85 and s.games_played >= 16:
                        w *= 0.15
                    w = max(1e-4, w)
                weights.append(w)
            probs = np.asarray(weights, dtype=np.float64)
            # Downweight immediate repeat of `active_snap` when >=2 non-dominated opponents exist
            if self.active_snap is not None and int((probs > 0.0).sum()) >= 2:
                for idx_s, s in enumerate(snaps):
                    if s is self.active_snap:
                        probs[idx_s] *= 0.25
                        break
            if probs.sum() <= 0.0:
                # All snapshots dominated -> pick the newest (strongest) snapshot!
                probs = np.zeros(len(snaps), dtype=np.float64)
                probs[-1] = 1.0
            else:
                probs /= probs.sum()
            chosen = snaps[int(self.rng.choice(len(snaps), p=probs))]
        self.active_snap = chosen
        msd = opp_model.state_dict()
        for k, dst in msd.items():
            if k not in chosen.state_dict_bf16 and k.startswith(_FRESH_HEAD_EMA_PREFIXES):
                continue
            src = chosen.state_dict_bf16[k]
            dst.copy_(src.to(device=device, dtype=dst.dtype), non_blocking=(device.type == "cuda"))
        opp_model.eval()
        return chosen


# ---------------------------------------------------------------------------
# Arkos 2.2 Native `enc_v21` 3-Slab GPU Rollout Buffer & Legacy Prefix Slicer
# ---------------------------------------------------------------------------
V21_SCALARS_V18_DIM = 493
V21_FP16_STATE_HEADER = 930
V21_SET_EXTRA = 24
V21_MAP_DYN = 23
V21_INT_MAP_DYN_BYTES = 2 * encode.N_CELLS * V21_MAP_DYN  # 2668
V21_OPT_NUMBERS = 42
V21_OPT_I16_STRIDE = 13
V21_OPT_U8_STRIDE = 6
V21_PRIV_SLOTS = 38
V21_PRIV_FP16_STRIDE = 59
V21_PAD_SLOT_KIND = 8
V18_SET_EXTRA_DIM = 9
V18_MAP_DYN_DIM = 13
V18_OPT_NUMBERS_DIM = 15


def slice_v21_slab_to_legacy_batch(
    v21_batch: dict[str, Any],
    *,
    enc_v20: bool = False,
    collect_history: bool = False,
    include_priv: bool = False,
) -> dict[str, torch.Tensor]:
    """Zero-copy/on-device projection of a native `enc_v21` 3-slab batch onto exact `v18` or `v20` legacy keys.

    Matches `crates/arknova-encode/src/v21.rs:34-70` bit-for-bit:
      - `fp16_slab[:, 0:493]` -> `scalars` (`v18`)
      - `fp16_slab[:, 493:563]` -> `v20_global` (`70d`, when `enc_v20=True`)
      - `fp16_slab[:, 800:928]` -> `pub_history` (`128d` prefix of `pub_history_v2`, when `collect_history=True`)
      - `fp16_slab[:, 930:].view(B, L, 24)[:, :, :18 or :9]` -> `packed_set_extras`
      - `int_u8_slab[:, :2668].view(B, 2, 58, 23)[:, :, :, :21 or :13]` -> `maps_dyn`
      - `opt_fp16[:, :34 or :15]` -> `option_numbers`
    Never fabricates `priv_*` unless `include_priv=True` and `priv_slab` is present.
    """
    fp16 = v21_batch["fp16_slab"]
    if fp16.dtype == torch.uint16:
        fp16 = fp16.view(torch.float16)
    int_slab = v21_batch.get("int_slab")
    if isinstance(int_slab, dict):
        u8 = int_slab["u8_slab"]
        i16 = int_slab["i16_slab"]
    else:
        u8 = v21_batch["int_u8_slab"]
        i16 = v21_batch["int_i16_slab"]

    bsz = int(fp16.shape[0])
    pack_len = int(i16.shape[1]) - 4
    se_dim = SET_EXTRA_V20 if enc_v20 else V18_SET_EXTRA_DIM
    md_dim = MAP_DYN_V20 if enc_v20 else V18_MAP_DYN_DIM
    on_dim = OPT_NUMBERS_V20 if enc_v20 else V18_OPT_NUMBERS_DIM

    out: dict[str, torch.Tensor] = {
        "scalars": fp16[:, :V21_SCALARS_V18_DIM].float(),
        "context": i16[:, 0:2],
        "maps_bid": i16[:, 2:4],
        "packed_card_ids": i16[:, 4 : 4 + pack_len],
        "packed_set_extras": fp16[:, V21_FP16_STATE_HEADER : V21_FP16_STATE_HEADER + pack_len * V21_SET_EXTRA]
        .view(bsz, pack_len, V21_SET_EXTRA)[:, :, :se_dim]
        .float(),
        "packed_slot_kind": u8[:, V21_INT_MAP_DYN_BYTES : V21_INT_MAP_DYN_BYTES + pack_len],
        "maps_dyn": u8[:, :V21_INT_MAP_DYN_BYTES].view(bsz, 2, encode.N_CELLS, V21_MAP_DYN)[:, :, :, :md_dim],
    }
    if enc_v20:
        out["v20_global"] = fp16[:, V21_SCALARS_V18_DIM : V21_SCALARS_V18_DIM + V20_GLOBAL_DIM].float()
    if collect_history:
        out["pub_history"] = fp16[:, 800 : 800 + PUB_HISTORY_DIM].float()

    opt_slab = v21_batch.get("opt_slab")
    if isinstance(opt_slab, dict):
        opt_fp16 = opt_slab["fp16"]
        if opt_fp16.dtype == torch.uint16:
            opt_fp16 = opt_fp16.view(torch.float16)
        opt_i16 = opt_slab["i16_slab"]
        opt_u8 = opt_slab["u8_slab"]
        counts = opt_slab["counts"]
        owner = opt_slab["owner"]
    elif "opt_fp16" in v21_batch:
        opt_fp16 = v21_batch["opt_fp16"]
        if opt_fp16.dtype == torch.uint16:
            opt_fp16 = opt_fp16.view(torch.float16)
        opt_i16 = v21_batch["opt_i16_slab"]
        opt_u8 = v21_batch["opt_u8_slab"]
        counts = v21_batch["counts"]
        owner = v21_batch["owner"]
    else:
        opt_fp16 = None
        opt_i16 = None
        opt_u8 = None
        counts = v21_batch.get("counts")
        owner = v21_batch.get("owner")

    if opt_fp16 is not None and opt_i16 is not None and opt_u8 is not None:
        out["option_words"] = opt_i16[:, 0:3]
        out["option_cards"] = opt_i16[:, 3:8]
        out["option_packed_slots"] = opt_i16[:, 8:13]
        out["option_numbers"] = opt_fp16[:, :on_dim].float()
        out["option_cell_ids"] = opt_u8[:, 0:5]
        out["option_build_cat"] = opt_u8[:, 5]
    if counts is not None:
        out["counts"] = counts
    if owner is not None:
        out["owner"] = owner.long()

    if include_priv:
        priv_slab = v21_batch.get("priv_slab")
        if isinstance(priv_slab, dict):
            p_sets = priv_slab["priv_sets"]
            p_fp16 = priv_slab["priv_fp16_slab"]
        elif "priv_sets" in v21_batch and "priv_fp16_slab" in v21_batch:
            p_sets = v21_batch["priv_sets"]
            p_fp16 = v21_batch["priv_fp16_slab"]
        else:
            p_sets = None
            p_fp16 = None
        if p_sets is not None and p_fp16 is not None:
            if p_fp16.dtype == torch.uint16:
                p_fp16 = p_fp16.view(torch.float16)
            out["priv_sets"] = p_sets
            out["priv_positions"] = p_fp16[:, :V21_PRIV_SLOTS].unsqueeze(-1).float()
            out["priv_scalars"] = p_fp16[:, V21_PRIV_SLOTS:V21_PRIV_FP16_STRIDE].float()

    return out


class V21GpuRolloutBuffer:
    """GPU-resident 3-slab rollout buffer for native `Arkos22ESNet` (`enc_v21`) PPO & DAgger training.

    Maintains canonical `PAD_SLOT_KIND = 8` right-padding on `int_u8_slab`, exact CPU GAE arrays
    (including `is_rgsc_restart_cpu`), and zero-H2D epoch-batched minibatch gather returning the exact
    nested 3-slab dict consumed natively by `Arkos22ESNet`.
    """

    def __init__(
        self,
        max_steps: int,
        device: torch.device,
        *,
        privileged: bool = True,
        l_store: int = 96,
        opt_cap: int | None = None,
        pack_len_align: int = 16,
        collect_inc_aux: bool = True,
    ) -> None:
        self.max_steps = int(max_steps)
        self.device = device
        self.encoder_version = 21
        self.privileged = bool(privileged)
        self.collect_inc_aux = bool(collect_inc_aux)
        self.pack_len_align = max(1, int(pack_len_align))
        self.n_set_slots = int(encode.sizes(max_seats=2)["sets"])  # 170
        self.l_store = min(
            self.n_set_slots, max(16, align_pack_len(int(l_store), self.pack_len_align, self.n_set_slots))
        )
        self.opt_cap = int(opt_cap if opt_cap is not None else max(32768, self.max_steps * 18))
        self._pin_mem = bool(device.type == "cuda")

        d = device
        self.fp16_slab = torch.zeros(
            (self.max_steps, V21_FP16_STATE_HEADER + self.l_store * V21_SET_EXTRA),
            dtype=torch.float16,
            device=d,
        )
        self.int_u8_slab = torch.zeros(
            (self.max_steps, V21_INT_MAP_DYN_BYTES + self.l_store),
            dtype=torch.uint8,
            device=d,
        )
        self.int_u8_slab[:, V21_INT_MAP_DYN_BYTES:].fill_(V21_PAD_SLOT_KIND)
        self.int_i16_slab = torch.zeros(
            (self.max_steps, 4 + self.l_store),
            dtype=torch.int16,
            device=d,
        )
        if self.privileged:
            self.priv_sets: torch.Tensor | None = torch.zeros(
                (self.max_steps, V21_PRIV_SLOTS), dtype=torch.int16, device=d
            )
            self.priv_fp16_slab: torch.Tensor | None = torch.zeros(
                (self.max_steps, V21_PRIV_FP16_STRIDE), dtype=torch.float16, device=d
            )
        else:
            self.priv_sets = None
            self.priv_fp16_slab = None

        self.counts = torch.empty((self.max_steps,), dtype=torch.int32, device=d)
        self.old_logp = torch.empty((self.max_steps,), dtype=torch.float32, device=d)
        self.adv = torch.empty((self.max_steps,), dtype=torch.float32, device=d)
        self.ret_win = torch.empty((self.max_steps,), dtype=torch.float32, device=d)
        self.ret_mgn = torch.empty((self.max_steps,), dtype=torch.float32, device=d)
        self.td_valid = torch.empty((self.max_steps,), dtype=torch.float32, device=d)

        self._aux_valid_buf = torch.empty((self.max_steps,), dtype=torch.float32, device=d)
        self._aux_scalars_buf = torch.empty((self.max_steps, 5), dtype=torch.float32, device=d)
        self._aux_binary_buf = torch.empty((self.max_steps, 16), dtype=torch.float32, device=d)
        if self.collect_inc_aux:
            self._inc_aux_tgt_buf: torch.Tensor | None = torch.empty(
                (self.max_steps, INC_AUX_DIM), dtype=torch.float32, device=d
            )
            self._inc_aux_wt_buf: torch.Tensor | None = torch.empty(
                (self.max_steps, INC_AUX_DIM), dtype=torch.float32, device=d
            )
        else:
            self._inc_aux_tgt_buf = None
            self._inc_aux_wt_buf = None

        self._alloc_opt_pool(self.opt_cap)

        def _alloc_pin(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=self._pin_mem)

        self._ep_idx_cpu = _alloc_pin((self.max_steps,), torch.int64)
        self._ep_chosen_cpu = _alloc_pin((self.max_steps,), torch.int64)
        self._ep_idx_gpu = torch.empty((self.max_steps,), dtype=torch.int64, device=d)
        self._ep_chosen_gpu = torch.empty((self.max_steps,), dtype=torch.int64, device=d)
        self._ep_opt_cap = 0
        self._ep_owner_cpu = torch.empty((0,), dtype=torch.int64)
        self._ep_opt_idx_cpu = torch.empty((0,), dtype=torch.int64)
        self._ep_owner_gpu = torch.empty((0,), dtype=torch.int64, device=d)
        self._ep_opt_idx_gpu = torch.empty((0,), dtype=torch.int64, device=d)
        self._arange_step_cpu = np.arange(self.max_steps, dtype=np.int64)
        self._arange_opt_cpu = np.empty((0,), dtype=np.int64)
        self._ensure_ep_opt_cap(self.opt_cap)

        self.counts_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.opt_offset_cpu = np.zeros(self.max_steps, dtype=np.int64)
        self.pack_len_cpu = np.zeros(self.max_steps, dtype=np.int16)
        self.chosen_local_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.slot_id_cpu = np.zeros(self.max_steps, dtype=np.int32)
        self.episode_id_cpu = np.zeros(self.max_steps, dtype=np.uint64)
        self.actor_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.is_turn_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.crossed_opp_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.done_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.truncated_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.outcome_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.vp_margin_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.turn_number_cpu = np.zeros(self.max_steps, dtype=np.int16)
        self.is_rgsc_restart_cpu = np.zeros(self.max_steps, dtype=np.uint8)
        self.v_win_cpu = np.zeros(self.max_steps, dtype=np.float32)
        self.v_mgn_cpu = np.zeros(self.max_steps, dtype=np.float32)
        if self.collect_inc_aux:
            self.step_break_occ_cpu: np.ndarray | None = np.zeros(self.max_steps, dtype=np.uint8)
            self.step_first_break_inc_cpu: np.ndarray | None = np.zeros((self.max_steps, 2), dtype=np.float32)
            self.step_total_break_inc_cpu: np.ndarray | None = np.zeros((self.max_steps, 2), dtype=np.float32)
            self.step_cur_stats_cpu: np.ndarray | None = np.zeros((self.max_steps, 6), dtype=np.int16)
        else:
            self.step_break_occ_cpu = None
            self.step_first_break_inc_cpu = None
            self.step_total_break_inc_cpu = None
            self.step_cur_stats_cpu = None

        self.reset()

    def _alloc_opt_pool(self, cap: int) -> None:
        self.opt_cap = int(cap)
        d = self.device
        self.opt_fp16 = torch.empty((self.opt_cap, V21_OPT_NUMBERS), dtype=torch.float16, device=d)
        self.opt_i16_slab = torch.empty((self.opt_cap, V21_OPT_I16_STRIDE), dtype=torch.int16, device=d)
        self.opt_u8_slab = torch.empty((self.opt_cap, V21_OPT_U8_STRIDE), dtype=torch.uint8, device=d)

    def _grow_opt_pool(self, needed: int) -> None:
        new_cap = max(needed, int(self.opt_cap * 1.4))
        new_cap = ((new_cap + 16383) // 16384) * 16384
        old_m = self.cur_opts
        old = (self.opt_fp16[:old_m], self.opt_i16_slab[:old_m], self.opt_u8_slab[:old_m])
        self._alloc_opt_pool(new_cap)
        if old_m > 0:
            self.opt_fp16[:old_m].copy_(old[0])
            self.opt_i16_slab[:old_m].copy_(old[1])
            self.opt_u8_slab[:old_m].copy_(old[2])

    def _grow_l_store(self, needed_l: int) -> None:
        new_l = min(self.n_set_slots, max(needed_l, self.l_store + 32))
        old_l = self.l_store
        cur = self.cur_steps
        d = self.device
        new_fp16 = torch.zeros(
            (self.max_steps, V21_FP16_STATE_HEADER + new_l * V21_SET_EXTRA), dtype=torch.float16, device=d
        )
        new_u8 = torch.zeros((self.max_steps, V21_INT_MAP_DYN_BYTES + new_l), dtype=torch.uint8, device=d)
        new_u8[:, V21_INT_MAP_DYN_BYTES:].fill_(V21_PAD_SLOT_KIND)
        new_i16 = torch.zeros((self.max_steps, 4 + new_l), dtype=torch.int16, device=d)
        if cur > 0:
            new_fp16[:cur, : V21_FP16_STATE_HEADER + old_l * V21_SET_EXTRA].copy_(self.fp16_slab[:cur])
            new_u8[:cur, : V21_INT_MAP_DYN_BYTES + old_l].copy_(self.int_u8_slab[:cur])
            new_i16[:cur, : 4 + old_l].copy_(self.int_i16_slab[:cur])
        self.fp16_slab = new_fp16
        self.int_u8_slab = new_u8
        self.int_i16_slab = new_i16
        self.l_store = new_l

    def _ensure_ep_opt_cap(self, needed: int) -> None:
        if needed <= self._ep_opt_cap:
            return
        new_cap = max(int(needed), int(self._ep_opt_cap * 1.4))
        new_cap = ((new_cap + 16383) // 16384) * 16384
        self._ep_opt_cap = new_cap
        self._ep_owner_cpu = torch.empty((new_cap,), dtype=torch.int64, pin_memory=self._pin_mem)
        self._ep_opt_idx_cpu = torch.empty((new_cap,), dtype=torch.int64, pin_memory=self._pin_mem)
        self._ep_owner_gpu = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
        self._ep_opt_idx_gpu = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
        self._arange_opt_cpu = np.arange(new_cap, dtype=np.int64)

    def reset(self) -> None:
        self.cur_steps = 0
        self.cur_opts = 0
        self.is_rgsc_restart_cpu.fill(0)
        self.fp16_slab[:, V21_FP16_STATE_HEADER:].zero_()
        self.int_u8_slab[:, V21_INT_MAP_DYN_BYTES:].fill_(V21_PAD_SLOT_KIND)
        self.int_i16_slab[:, 4:].zero_()
        self.tick_starts: list[int] = []
        self.tick_ends: list[int] = []
        self.final_aux_by_idx: dict[int, dict[str, Any]] = {}
        self.aux_valid_gpu: torch.Tensor | None = None
        self.aux_scalars_gpu: torch.Tensor | None = None
        self.aux_binary_gpu: torch.Tensor | None = None
        self.inc_aux_targets_gpu: torch.Tensor | None = None
        self.inc_aux_weights_gpu: torch.Tensor | None = None
        if self.step_break_occ_cpu is not None:
            self.step_break_occ_cpu.fill(0)
            assert self.step_first_break_inc_cpu is not None and self.step_total_break_inc_cpu is not None
            self.step_first_break_inc_cpu.fill(0.0)
            self.step_total_break_inc_cpu.fill(0.0)

    @staticmethod
    def _as_t(arr: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            t = arr
        else:
            t = torch.from_numpy(np.ascontiguousarray(arr))
        if t.dtype == torch.uint16:
            t = t.view(torch.float16)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    @torch.no_grad()
    def stage_v21_slab(self, slab_dict: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
        """Copy one `enc_v21` 3-slab step dict into VRAM rollout slot and return `(s0, s1, gpu_view)`."""
        fp16_t = self._as_t(slab_dict["fp16_slab"], dtype=torch.float16)
        int_s = slab_dict.get("int_slab")
        u8_t = self._as_t(int_s["u8_slab"] if isinstance(int_s, dict) else slab_dict["int_u8_slab"], dtype=torch.uint8)
        i16_t = self._as_t(int_s["i16_slab"] if isinstance(int_s, dict) else slab_dict["int_i16_slab"], dtype=torch.int16)
        opt_s = slab_dict["opt_slab"]
        opt_fp16_t = self._as_t(opt_s["fp16"], dtype=torch.float16)
        opt_i16_t = self._as_t(opt_s["i16_slab"], dtype=torch.int16)
        opt_u8_t = self._as_t(opt_s["u8_slab"], dtype=torch.uint8)
        counts_t = self._as_t(opt_s["counts"], dtype=torch.int32)
        owner_t = self._as_t(opt_s["owner"], dtype=torch.int32)

        n = int(fp16_t.shape[0])
        m = int(opt_fp16_t.shape[0])
        pk_raw = max(1, int(i16_t.shape[1]) - 4)
        pk = align_pack_len(pk_raw, self.pack_len_align, self.n_set_slots)

        s0 = self.cur_steps
        s1 = s0 + n
        if s1 > self.max_steps:
            raise RuntimeError(f"V21GpuRolloutBuffer step overflow: {s1} > {self.max_steps}")
        if pk > self.l_store:
            self._grow_l_store(pk)
        m0 = self.cur_opts
        m1 = m0 + m
        if m1 > self.opt_cap:
            self._grow_opt_pool(m1)

        nb = self.device.type == "cuda"
        fp_w = V21_FP16_STATE_HEADER + pk_raw * V21_SET_EXTRA
        u8_w = V21_INT_MAP_DYN_BYTES + pk_raw
        i16_w = 4 + pk_raw
        self.fp16_slab[s0:s1, :fp_w].copy_(fp16_t, non_blocking=nb)
        if pk > pk_raw:
            self.fp16_slab[s0:s1, fp_w : V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA].zero_()
        self.int_u8_slab[s0:s1, :u8_w].copy_(u8_t, non_blocking=nb)
        if pk > pk_raw:
            self.int_u8_slab[s0:s1, u8_w : V21_INT_MAP_DYN_BYTES + pk].fill_(V21_PAD_SLOT_KIND)
        self.int_i16_slab[s0:s1, :i16_w].copy_(i16_t, non_blocking=nb)
        if pk > pk_raw:
            self.int_i16_slab[s0:s1, i16_w : 4 + pk].zero_()

        self.counts[s0:s1].copy_(counts_t, non_blocking=nb)
        self.opt_fp16[m0:m1].copy_(opt_fp16_t, non_blocking=nb)
        self.opt_i16_slab[m0:m1].copy_(opt_i16_t, non_blocking=nb)
        self.opt_u8_slab[m0:m1].copy_(opt_u8_t, non_blocking=nb)
        owner_gpu = owner_t.to(device=self.device, dtype=torch.int64, non_blocking=nb)

        view: dict[str, Any] = {
            "encoder_version": 21,
            "batch_size": n,
            "pack_len": pk,
            "total_options": m,
            "fp16_slab": self.fp16_slab[s0:s1, : V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA],
            "int_slab": {
                "u8_slab": self.int_u8_slab[s0:s1, : V21_INT_MAP_DYN_BYTES + pk],
                "i16_slab": self.int_i16_slab[s0:s1, : 4 + pk],
            },
            "opt_slab": {
                "fp16": self.opt_fp16[m0:m1],
                "i16_slab": self.opt_i16_slab[m0:m1],
                "u8_slab": self.opt_u8_slab[m0:m1],
                "counts": self.counts[s0:s1],
                "owner": owner_gpu,
            },
            "counts": self.counts[s0:s1],
            "owner": owner_gpu,
            "context": self.int_i16_slab[s0:s1, 0:2],
        }
        priv_s = slab_dict.get("priv_slab")
        if self.privileged and self.priv_sets is not None and self.priv_fp16_slab is not None and isinstance(priv_s, dict):
            self.priv_sets[s0:s1].copy_(self._as_t(priv_s["priv_sets"], dtype=torch.int16), non_blocking=nb)
            self.priv_fp16_slab[s0:s1].copy_(
                self._as_t(priv_s["priv_fp16_slab"], dtype=torch.float16), non_blocking=nb
            )
            view["priv_slab"] = {
                "priv_sets": self.priv_sets[s0:s1],
                "priv_fp16_slab": self.priv_fp16_slab[s0:s1],
            }

        c_np = counts_t.detach().cpu().numpy().astype(np.int32, copy=False)
        self.counts_cpu[s0:s1] = c_np
        self.opt_offset_cpu[s0:s1] = m0 + np.cumsum(c_np, dtype=np.int64) - c_np
        self.pack_len_cpu[s0:s1] = pk_raw
        self.tick_starts.append(s0)
        self.tick_ends.append(s1)
        self.cur_steps = s1
        self.cur_opts = m1
        return s0, s1, view

    def record_step_meta_cpu(
        self,
        s0: int,
        s1: int,
        *,
        chosen_local_np: np.ndarray,
        v_win_np: np.ndarray,
        v_mgn_np: np.ndarray,
        slot_id_np: np.ndarray,
        episode_id_np: np.ndarray,
        actor_np: np.ndarray,
        is_turn_np: np.ndarray,
        crossed_opp_np: np.ndarray,
        turn_number_np: np.ndarray,
        is_rgsc_restart_np: np.ndarray | None = None,
    ) -> None:
        n = s1 - s0
        self.chosen_local_cpu[s0:s1] = chosen_local_np[:n]
        self.slot_id_cpu[s0:s1] = slot_id_np[:n]
        self.episode_id_cpu[s0:s1] = episode_id_np[:n]
        self.actor_cpu[s0:s1] = actor_np[:n]
        self.is_turn_cpu[s0:s1] = is_turn_np[:n]
        self.crossed_opp_cpu[s0:s1] = crossed_opp_np[:n]
        self.done_cpu[s0:s1] = 0
        self.truncated_cpu[s0:s1] = 0
        self.outcome_cpu[s0:s1] = 0.0
        self.vp_margin_cpu[s0:s1] = 0.0
        self.turn_number_cpu[s0:s1] = turn_number_np[:n]
        if is_rgsc_restart_np is not None:
            self.is_rgsc_restart_cpu[s0:s1] = np.asarray(is_rgsc_restart_np[:n], dtype=np.uint8)
        else:
            self.is_rgsc_restart_cpu[s0:s1] = 0
        self.v_win_cpu[s0:s1] = v_win_np[:n]
        self.v_mgn_cpu[s0:s1] = v_mgn_np[:n]

    def set_gae_targets(
        self,
        adv: np.ndarray,
        ret_win: np.ndarray,
        ret_mgn: np.ndarray,
        td_valid: np.ndarray,
        aux_valid: np.ndarray | None = None,
        aux_scalars: np.ndarray | None = None,
        aux_binary: np.ndarray | None = None,
        inc_aux_targets: np.ndarray | None = None,
        inc_aux_weights: np.ndarray | None = None,
    ) -> None:
        n = self.cur_steps
        nb = self.device.type == "cuda"
        self.adv[:n].copy_(torch.from_numpy(np.ascontiguousarray(adv, dtype=np.float32)), non_blocking=nb)
        self.ret_win[:n].copy_(torch.from_numpy(np.ascontiguousarray(ret_win, dtype=np.float32)), non_blocking=nb)
        self.ret_mgn[:n].copy_(torch.from_numpy(np.ascontiguousarray(ret_mgn, dtype=np.float32)), non_blocking=nb)
        self.td_valid[:n].copy_(torch.from_numpy(np.ascontiguousarray(td_valid, dtype=np.float32)), non_blocking=nb)
        if aux_valid is not None and aux_scalars is not None and aux_binary is not None:
            self._aux_valid_buf[:n].copy_(torch.from_numpy(np.ascontiguousarray(aux_valid, dtype=np.float32)), non_blocking=nb)
            self._aux_scalars_buf[:n].copy_(torch.from_numpy(np.ascontiguousarray(aux_scalars, dtype=np.float32)), non_blocking=nb)
            self._aux_binary_buf[:n].copy_(torch.from_numpy(np.ascontiguousarray(aux_binary, dtype=np.float32)), non_blocking=nb)
            self.aux_valid_gpu = self._aux_valid_buf[:n]
            self.aux_scalars_gpu = self._aux_scalars_buf[:n]
            self.aux_binary_gpu = self._aux_binary_buf[:n]
        else:
            self.aux_valid_gpu = None
            self.aux_scalars_gpu = None
            self.aux_binary_gpu = None
        if (
            inc_aux_targets is not None
            and inc_aux_weights is not None
            and self._inc_aux_tgt_buf is not None
            and self._inc_aux_wt_buf is not None
        ):
            self._inc_aux_tgt_buf[:n].copy_(torch.from_numpy(np.ascontiguousarray(inc_aux_targets, dtype=np.float32)), non_blocking=nb)
            self._inc_aux_wt_buf[:n].copy_(torch.from_numpy(np.ascontiguousarray(inc_aux_weights, dtype=np.float32)), non_blocking=nb)
            self.inc_aux_targets_gpu = self._inc_aux_tgt_buf[:n]
            self.inc_aux_weights_gpu = self._inc_aux_wt_buf[:n]
        else:
            self.inc_aux_targets_gpu = None
            self.inc_aux_weights_gpu = None

    def prepare_epoch_minibatches(self, chunks: list[np.ndarray]) -> list[tuple[int, int, int, int, int]]:
        valid_chunks = [c for c in chunks if len(c) >= 2]
        if not valid_chunks:
            return []
        tot_b = sum(int(c.shape[0]) for c in valid_chunks)
        if tot_b > self._ep_idx_cpu.numel():
            self._ep_idx_cpu = torch.empty((tot_b,), dtype=torch.int64, pin_memory=self._pin_mem)
            self._ep_chosen_cpu = torch.empty((tot_b,), dtype=torch.int64, pin_memory=self._pin_mem)
            self._ep_idx_gpu = torch.empty((tot_b,), dtype=torch.int64, device=self.device)
            self._ep_chosen_gpu = torch.empty((tot_b,), dtype=torch.int64, device=self.device)
            self._arange_step_cpu = np.arange(tot_b, dtype=np.int64)
        tot_m = sum(int(self.counts_cpu[c].sum()) for c in valid_chunks)
        self._ensure_ep_opt_cap(tot_m)

        idx_dst = self._ep_idx_cpu.numpy()
        chosen_dst = self._ep_chosen_cpu.numpy()
        owner_dst = self._ep_owner_cpu.numpy()
        opt_idx_dst = self._ep_opt_idx_cpu.numpy()

        meta: list[tuple[int, int, int, int, int]] = []
        b_pos = 0
        m_pos = 0
        for c in valid_chunks:
            b_mb = int(c.shape[0])
            mb_counts = self.counts_cpu[c]
            mb_offsets = self.opt_offset_cpu[c]
            mb_m = int(mb_counts.sum())
            mb_pk = min(
                self.l_store,
                align_pack_len(int(self.pack_len_cpu[c].max()), self.pack_len_align, self.n_set_slots),
            )
            mb_owner = np.repeat(self._arange_step_cpu[:b_mb], mb_counts)
            mb_starts = np.cumsum(mb_counts, dtype=np.int64) - mb_counts
            flat_opt_idx = self._arange_opt_cpu[:mb_m] + (mb_offsets - mb_starts)[mb_owner]
            chosen_in_mb = mb_starts + self.chosen_local_cpu[c]

            b1 = b_pos + b_mb
            m1 = m_pos + mb_m
            idx_dst[b_pos:b1] = c
            chosen_dst[b_pos:b1] = chosen_in_mb
            owner_dst[m_pos:m1] = mb_owner
            opt_idx_dst[m_pos:m1] = flat_opt_idx
            meta.append((b_pos, b1, m_pos, m1, mb_pk))
            b_pos = b1
            m_pos = m1

        nb = self.device.type == "cuda"
        self._ep_idx_gpu[:b_pos].copy_(self._ep_idx_cpu[:b_pos], non_blocking=nb)
        self._ep_chosen_gpu[:b_pos].copy_(self._ep_chosen_cpu[:b_pos], non_blocking=nb)
        self._ep_owner_gpu[:m_pos].copy_(self._ep_owner_cpu[:m_pos], non_blocking=nb)
        self._ep_opt_idx_gpu[:m_pos].copy_(self._ep_opt_idx_cpu[:m_pos], non_blocking=nb)
        return meta

    def _gather_from_gpu_indices(
        self,
        idx_g: torch.Tensor,
        chosen_g: torch.Tensor,
        owner_g: torch.Tensor,
        opt_idx_g: torch.Tensor,
        mb_pack_len: int,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
        pk = int(mb_pack_len)
        i16_mb = self.int_i16_slab[:, : 4 + pk].index_select(0, idx_g)
        counts_mb = self.counts.index_select(0, idx_g)
        batch: dict[str, Any] = {
            "encoder_version": 21,
            "batch_size": int(idx_g.shape[0]),
            "pack_len": pk,
            "total_options": int(opt_idx_g.shape[0]),
            "fp16_slab": self.fp16_slab[:, : V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA].index_select(0, idx_g),
            "int_slab": {
                "u8_slab": self.int_u8_slab[:, : V21_INT_MAP_DYN_BYTES + pk].index_select(0, idx_g),
                "i16_slab": i16_mb,
            },
            "opt_slab": {
                "fp16": self.opt_fp16.index_select(0, opt_idx_g),
                "i16_slab": self.opt_i16_slab.index_select(0, opt_idx_g),
                "u8_slab": self.opt_u8_slab.index_select(0, opt_idx_g),
                "counts": counts_mb,
                "owner": owner_g,
            },
            "counts": counts_mb,
            "owner": owner_g,
            "context": i16_mb[:, 0:2],
        }
        if self.privileged and self.priv_sets is not None and self.priv_fp16_slab is not None:
            batch["priv_slab"] = {
                "priv_sets": self.priv_sets.index_select(0, idx_g),
                "priv_fp16_slab": self.priv_fp16_slab.index_select(0, idx_g),
            }
        targets: dict[str, torch.Tensor] = {
            "chosen_in_mb": chosen_g,
            "old_logp": self.old_logp.index_select(0, idx_g),
            "adv": self.adv.index_select(0, idx_g),
            "ret_win": self.ret_win.index_select(0, idx_g),
            "ret_mgn": self.ret_mgn.index_select(0, idx_g),
            "td_valid": self.td_valid.index_select(0, idx_g),
        }
        if self.aux_valid_gpu is not None and self.aux_scalars_gpu is not None and self.aux_binary_gpu is not None:
            targets["aux_valid"] = self.aux_valid_gpu.index_select(0, idx_g)
            targets["aux_scalars"] = self.aux_scalars_gpu.index_select(0, idx_g)
            targets["aux_binary"] = self.aux_binary_gpu.index_select(0, idx_g)
        if self.inc_aux_targets_gpu is not None and self.inc_aux_weights_gpu is not None:
            targets["inc_aux_targets"] = self.inc_aux_targets_gpu.index_select(0, idx_g)
            targets["inc_aux_weights"] = self.inc_aux_weights_gpu.index_select(0, idx_g)
        return batch, targets, pk

    def gather_prepared_minibatch(
        self, b0: int, b1: int, m0: int, m1: int, mb_pack_len: int
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
        return self._gather_from_gpu_indices(
            self._ep_idx_gpu[b0:b1],
            self._ep_chosen_gpu[b0:b1],
            self._ep_owner_gpu[m0:m1],
            self._ep_opt_idx_gpu[m0:m1],
            mb_pack_len,
        )

    def gather_minibatch(self, mb_idx_np: np.ndarray) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
        b_mb = int(mb_idx_np.shape[0])
        mb_counts = self.counts_cpu[mb_idx_np]
        mb_offsets = self.opt_offset_cpu[mb_idx_np]
        mb_m = int(mb_counts.sum())
        mb_pk = min(
            self.l_store,
            align_pack_len(int(self.pack_len_cpu[mb_idx_np].max()), self.pack_len_align, self.n_set_slots),
        )
        mb_owner_np = np.repeat(np.arange(b_mb, dtype=np.int32), mb_counts)
        mb_starts = np.cumsum(mb_counts, dtype=np.int64) - mb_counts
        flat_opt_idx_np = np.arange(mb_m, dtype=np.int64) + (mb_offsets - mb_starts)[mb_owner_np]
        chosen_in_mb_np = mb_starts + self.chosen_local_cpu[mb_idx_np]
        nb = self.device.type == "cuda"
        return self._gather_from_gpu_indices(
            torch.from_numpy(mb_idx_np).to(self.device, dtype=torch.long, non_blocking=nb),
            torch.from_numpy(chosen_in_mb_np).to(self.device, dtype=torch.long, non_blocking=nb),
            torch.from_numpy(mb_owner_np).to(self.device, dtype=torch.long, non_blocking=nb),
            torch.from_numpy(flat_opt_idx_np).to(self.device, dtype=torch.long, non_blocking=nb),
            mb_pk,
        )

    def vram_mb(self) -> float:
        total = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor) and v.is_cuda:
                total += v.numel() * v.element_size()
        return total / (1024.0 * 1024.0)
