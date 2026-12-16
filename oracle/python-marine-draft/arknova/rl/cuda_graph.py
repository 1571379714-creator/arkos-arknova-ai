"""Packed static-bucketed CUDA Graph engine for Actor inference + packed static-bucketed Learner compile.

Unlike naive `compile_friendly` (which disabled `pack_tokens` and blew up attention FLOPs 30x -> 2.9x slower + OOM),
this module keeps `pack_tokens=True` by precomputing `L_bucket` and `M_bucket` on CPU from NumPy arrays
(zero GPU->CPU sync!) and isolating padded options onto a sentinel decision row `B` (`B_pad = B + 1`).
"""
from __future__ import annotations

import numpy as np
import torch

from . import encode, model as M

L_BUCKETS = (32, 48, 64, 96, 128, 170, 224, 314)
M_BUCKETS = (2048, 3072, 4608, 6144, 8192, 10240, 12288, 16384, 24576, 32768)


def pick_l_bucket(sets_np: np.ndarray, max_slots: int) -> int:
    """Pick smallest static packed token length >= max occupied card slots in `sets_np` (CPU, ~0.02 ms)."""
    max_cards = int((sets_np > 0).sum(axis=1).max()) if sets_np.size else 1
    max_cards = max(1, min(max_cards, max_slots))
    for b in L_BUCKETS:
        if b >= max_cards:
            return min(b, max_slots)
    return max_slots


def pick_m_bucket(total_m: int) -> int | None:
    """Pick smallest static option capacity strictly > total_m (reserving >=1 slot for sentinel row B)."""
    need = int(total_m) + 1
    for cap in M_BUCKETS:
        if cap >= need:
            return cap
    return None


class BucketedActorGraph:
    """Static-bucketed CUDA Graph runner for `need_value=False` Actor sampling.

    - Preserves `pack_tokens=True` via CPU-selected `L_bucket`.
    - Isolates padded options onto sentinel decision `B` (`B_pad = B + 1`), guaranteeing bit-exact
      equivalence with eager inference on real decisions `0..B-1`.
    - Because `SharedWeights.read_into(net)` updates weights in-place (`copy_`), captured graphs
      automatically see newly published weights with zero re-capture.
    - Safely supports both real NVIDIA CUDA Graph capture (`use_cuda_graph=True`) and eager
      bucketed execution (`use_cuda_graph=False`) for unit testing on CPU/ROCm.
    """

    def __init__(self, net: M.Net, device: torch.device, *, use_bf16: bool = False, use_cuda_graph: bool = True):
        self.net = net
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.use_cuda_graph = bool(
            use_cuda_graph
            and self.device.type == "cuda"
            and not getattr(torch.version, "hip", None)
            and hasattr(torch.cuda, "CUDAGraph")
        )
        self._entries: dict[tuple[int, int, int, tuple[str, ...]], dict] = {}
        self._last_entry: dict | None = None
        self._last_total_m: int = 0
        self.stats = {"hits": 0, "captures": 0, "fallbacks": 0}

    def _alloc_entry(self, obs_np: dict, b_real: int, l_bucket: int, m_bucket: int, keys: tuple[str, ...]) -> dict:
        b_pad = b_real + 1
        static_in: dict[str, torch.Tensor] = {}
        host_in: dict[str, torch.Tensor] = {}
        pin_host = self.device.type == "cuda"
        int_keys = {"context", "sets", "option_words", "option_cards", "option_slots",
                    "option_cell_ids", "priv_sets", "counts", "owner", "maps_bid"}
        for k in keys:
            if k == "owner":
                static_in[k] = torch.full((m_bucket,), b_real, dtype=torch.long, device=self.device)
                host_in[k] = torch.full((m_bucket,), b_real, dtype=torch.long, pin_memory=pin_host)
                continue
            arr = obs_np[k]
            if k == "maps_dyn":
                dt = torch.uint8
            elif k in int_keys:
                dt = torch.long
            else:
                dt = torch.float32
            if k.startswith("option_"):
                shape = (m_bucket, *arr.shape[1:])
                fill_val = encode.N_CELLS if k == "option_cell_ids" else 0
                static_in[k] = torch.full(shape, fill_val, dtype=dt, device=self.device)
                host_in[k] = torch.empty(shape, dtype=dt, pin_memory=pin_host)
            else:
                shape = (b_pad, *arr.shape[1:])
                static_in[k] = torch.zeros(shape, dtype=dt, device=self.device)
                host_in[k] = torch.zeros(shape, dtype=dt, pin_memory=pin_host)
        if "owner" not in static_in:
            static_in["owner"] = torch.full((m_bucket,), b_real, dtype=torch.long, device=self.device)
            host_in["owner"] = torch.full((m_bucket,), b_real, dtype=torch.long, pin_memory=pin_host)

        entry = {
            "b_real": b_real,
            "b_pad": b_pad,
            "l_bucket": l_bucket,
            "m_bucket": m_bucket,
            "static_in": static_in,
            "host_in": host_in,
            "graph": None,
            "out_action": None,
            "out_picked": None,
            "out_logp": None,
        }
        return entry

    def _fill_static_inputs(self, entry: dict, obs_np: dict, keys: tuple[str, ...], pin_mem: bool) -> int:
        b_real = entry["b_real"]
        m_bucket = entry["m_bucket"]
        static_in = entry["static_in"]
        host_in = entry["host_in"]
        counts_np = np.asarray(obs_np["counts"], dtype=np.int64)
        total_m = int(counts_np.sum())
        owner_np = np.repeat(np.arange(b_real, dtype=np.int64), counts_np)
        nb = bool(self.device.type == "cuda")

        def _copy_to(k: str, src_np: np.ndarray, rows: int, pad_val: int | float | None = None):
            dst = static_in[k]
            h = host_in[k]
            t = torch.as_tensor(src_np)
            if rows > 0:
                h[:rows].copy_(t)
                dst[:rows].copy_(h[:rows], non_blocking=nb)
            if pad_val is not None and rows < dst.shape[0]:
                dst[rows:].fill_(pad_val)

        for k in keys:
            if k == "owner":
                continue
            arr = obs_np[k]
            if k == "counts":
                _copy_to(k, counts_np, b_real, pad_val=m_bucket - total_m)
            elif k.startswith("option_"):
                # Padding rows total_m..m_bucket belong strictly to sentinel decision B (never read)
                # and always hold valid in-bounds indices from init or prior real steps.
                _copy_to(k, arr, total_m, pad_val=None)
            else:
                _copy_to(k, arr, b_real, pad_val=None)
        _copy_to("owner", owner_np, total_m, pad_val=b_real)
        return total_m

    def last_batch_view(self) -> dict[str, torch.Tensor] | None:
        """Zero-copy GPU view of the last sampled real batch (0..b_real-1, 0..total_m-1) for pool_net slicing."""
        entry = self._last_entry
        if entry is None:
            return None
        b_real = entry["b_real"]
        total_m = self._last_total_m
        view: dict[str, torch.Tensor] = {}
        for k, t in entry["static_in"].items():
            if k == "owner" or k.startswith("option_"):
                view[k] = t[:total_m]
            else:
                view[k] = t[:b_real]
        return view

    def _run_step(self, static_in: dict, b_real: int, b_pad: int, l_bucket: int):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits, owner, _, _ = self.net.forward_with_aux(
                static_in, need_value=False, pack_len=l_bucket, branchless_build=True
            )
        logp = M.log_probabilities(logits.float(), owner, b_pad)
        action_all, picked_all = M.sample(logp, owner, static_in["counts"])
        out_action = action_all[:b_real]
        out_picked = picked_all[:b_real]
        out_logp = logp.index_select(0, out_picked)
        return out_action, out_picked, out_logp

    def _capture(self, entry: dict) -> None:
        static_in = entry["static_in"]
        b_real, b_pad, l_bucket = entry["b_real"], entry["b_pad"], entry["l_bucket"]
        # Warmup on side stream before CUDA Graph capture (PyTorch recommended pattern)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run_step(static_in, b_real, b_pad, l_bucket)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_action, out_picked, out_logp = self._run_step(static_in, b_real, b_pad, l_bucket)
        entry["graph"] = g
        entry["out_action"] = out_action
        entry["out_picked"] = out_picked
        entry["out_logp"] = out_logp
        self.stats["captures"] += 1

    def sample(self, obs_np: dict, keys: tuple[str, ...], *, pin_mem: bool = False):
        """Run bucketed actor forward+sample. Returns `(action_t, picked_t, picked_logp_t)` or `None` on overflow."""
        b_real = int(len(obs_np["counts"]))
        total_m = int(np.asarray(obs_np["counts"]).sum())
        m_bucket = pick_m_bucket(total_m)
        if m_bucket is None:
            self.stats["fallbacks"] += 1
            return None
        max_slots = int(obs_np["sets"].shape[1])
        l_bucket = pick_l_bucket(obs_np["sets"], max_slots)
        sig_keys = tuple(k for k in keys if k in obs_np)
        key = (b_real, l_bucket, m_bucket, sig_keys)
        entry = self._entries.get(key)
        if entry is None:
            entry = self._alloc_entry(obs_np, b_real, l_bucket, m_bucket, sig_keys)
            total_m = self._fill_static_inputs(entry, obs_np, sig_keys, pin_mem)
            if self.use_cuda_graph:
                self._capture(entry)
            self._entries[key] = entry
        else:
            total_m = self._fill_static_inputs(entry, obs_np, sig_keys, pin_mem)
            self.stats["hits"] += 1

        self._last_entry = entry
        self._last_total_m = total_m
        if self.use_cuda_graph:
            entry["graph"].replay()
            return entry["out_action"], entry["out_picked"], entry["out_logp"]
        return self._run_step(entry["static_in"], b_real, entry["b_pad"], l_bucket)


class PackedLearnerWrapper(torch.nn.Module):
    """Thin compile-safe wrapper exposing explicit `(logits, owner, value, aux)` with static `pack_len`."""

    def __init__(self, net: M.Net):
        super().__init__()
        self.net = net

    def forward(self, batch: dict, pack_len: int):
        return self.net.forward_with_aux(batch, need_value=True, pack_len=pack_len, branchless_build=True)
