#!/usr/bin/env python3
"""Arkos 2.2 UnifiedSearchSample Packed Disk Shards & Streaming Mmap Dataset (`exit_shards.py`).

Implements the memory-safe (`<= 8 GiB` host RAM on WSL2 15 GiB, HR-2) disk shard writer,
reader, and multi-generation sliding-window (`70/30`) sampler shared across:
  - G1 Local PoC on `Arkos 2.0-1B-v20w512 (2.0-5.5B)` (`encoder_mode="v20"`),
  - Gen 0..3 on `Arkos 2.2-ES` (`encoder_mode="v21"`, 3-slab `fp16_slab` / `int_slab` / `opt_slab`),
  - Phase B ExIt training, Phase C 15% ExIt replay co-training, Phase D consolidation,
  - Pure-MC zero-leak `V_obs_search` fitting (`include_priv=False` physically excludes `priv_*`).

Storage Formats:
  1. `"mmap"` (default for local WSL2 streaming): shard directory containing packed `u8/i16/f16`
     `.npy` arrays + `manifest.json`, opened via `np.load(..., mmap_mode="r")` for O(1) random
     minibatch indexing with minimal RSS.
  2. `"compressed"`: single `.npz` compressed archive (`np.savez_compressed`, `u8/i16/f16` packed)
     for compact G4<->NTFS archival, streamed via an LRU cache bounded by `max_cache_bytes`.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

SCHEMA_VERSION = "arkos22_unified_v1"
PRIV_FIELD_PREFIX = "priv_"
# Canonical 2P packed_slot_kind pad sentinel (crates/arknova-encode/src/v17.rs:175 & model_arkos22.py:80)
PACKED_SLOT_KIND_PAD = 8
LEGACY_BAD_SLOT_KIND_PAD = 10
V21_INT_MAP_DYN_BYTES = 2 * 58 * 23  # 2668 bytes before packed_slot_kind[pack_len] in v21 int_u8_slab
SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)

# Canonical packed dtypes per field
_PER_SAMPLE_TARGET_DTYPES: dict[str, np.dtype] = {
    "counts": np.dtype(np.int32),
    "cand_counts": np.dtype(np.int32),
    "q_root": np.dtype(np.float32),
    "was_full_pcr": np.dtype(np.uint8),
    "was_searched": np.dtype(np.uint8),
    "was_override": np.dtype(np.uint8),
    "frame_kind": np.dtype(np.uint8),
    "turn_pp": np.dtype(np.uint16),
    "seat": np.dtype(np.uint8),
    "map_id": np.dtype(np.uint8),
    "game_id": np.dtype(np.int32),
    "deal_seed": np.dtype(np.uint64),
    "z_win_search": np.dtype(np.float16),
    "z_mgn_search": np.dtype(np.float16),
    "inc_aux_12": np.dtype(np.float16),
    "inc_aux_valid": np.dtype(np.uint8),
}

_PER_OPTION_TARGET_DTYPES: dict[str, np.dtype] = {
    "pi_prior": np.dtype(np.float16),
    "pi_imp": np.dtype(np.float16),
}

_PER_CAND_TARGET_DTYPES: dict[str, np.dtype] = {
    "cand_indices": np.dtype(np.int32),
    "cand_q": np.dtype(np.float16),
    "cand_se_crn": np.dtype(np.float16),
}

_PUBLIC_SAMPLE_DTYPES_V20: dict[str, np.dtype] = {
    "scalars": np.dtype(np.float16),
    "context": np.dtype(np.int16),
    "packed_card_ids": np.dtype(np.int16),
    "packed_set_extras": np.dtype(np.float16),
    "packed_slot_kind": np.dtype(np.uint8),
    "maps_dyn": np.dtype(np.uint8),
    "maps_bid": np.dtype(np.int16),
    "v20_global": np.dtype(np.float16),
    "pub_history": np.dtype(np.float16),
}

_PUBLIC_OPTION_DTYPES_V20: dict[str, np.dtype] = {
    "option_words": np.dtype(np.int16),
    "option_cards": np.dtype(np.int16),
    "option_numbers": np.dtype(np.float16),
    "option_cell_ids": np.dtype(np.uint8),
    "option_packed_slots": np.dtype(np.int16),
    "option_build_cat": np.dtype(np.uint8),
}

_PUBLIC_SAMPLE_DTYPES_V21: dict[str, np.dtype] = {
    "fp16_slab": np.dtype(np.float16),
    "int_slab": np.dtype(np.int16),
    "int_u8_slab": np.dtype(np.uint8),
    "int_i16_slab": np.dtype(np.int16),
    "context": np.dtype(np.int16),
    "pub_history_v2": np.dtype(np.float16),
}

_PUBLIC_OPTION_DTYPES_V21: dict[str, np.dtype] = {
    "opt_slab": np.dtype(np.float16),
    "opt_fp16": np.dtype(np.float16),
    "opt_i16_slab": np.dtype(np.int16),
    "opt_u8_slab": np.dtype(np.uint8),
    "opt_int": np.dtype(np.int16),
    "opt_card_role": np.dtype(np.uint8),
    "opt_build_cat": np.dtype(np.uint8),
}

_PRIV_SAMPLE_DTYPES: dict[str, np.dtype] = {
    "priv_sets": np.dtype(np.int16),
    "priv_positions": np.dtype(np.float16),
    "priv_scalars": np.dtype(np.float16),
    "priv_slab": np.dtype(np.float16),
    "priv_fp16_slab": np.dtype(np.float16),
}


def assert_safe_seed(seed: int, span: int = 1, *, name: str = "seed") -> None:
    """Hard Sacred Holdout guard rejecting any overlap with `[20261200..20261299]` or `[20262000..20264499]`."""
    s_lo = int(seed)
    s_span = max(1, int(span))
    s_hi = s_lo + s_span - 1
    for flo, fhi in SACRED_HOLDOUT_RANGES:
        if max(s_lo, flo) <= min(s_hi, fhi):
            raise ValueError(
                f"{name}={s_lo} (span={s_span}, [{s_lo}..{s_hi}]) overlaps "
                f"SACRED HOLDOUT range [{flo}..{fhi}]!"
            )


def get_process_rss_bytes() -> int:
    """Return current process resident set size (RSS) in bytes (Linux/WSL2 `/proc/self/statm`)."""
    try:
        parts = Path("/proc/self/statm").read_text().split()
        if len(parts) >= 2:
            return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return 0


def _as_np(x: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def _cast_to_torch_input(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert packed shard array to PyTorch tensor on `device` (f16 -> f32 for safe autocast/CPU)."""
    if arr.dtype == np.float16:
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.int32, copy=False)
    elif arr.dtype == np.uint64:
        arr = arr.astype(np.int64, copy=False)
    t = torch.from_numpy(np.ascontiguousarray(arr))
    return t.to(device, non_blocking=(device.type == "cuda"))


def _compute_offsets(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts, dtype=np.int64)
    off = np.empty(len(c) + 1, dtype=np.int64)
    off[0] = 0
    if len(c) > 0:
        np.cumsum(c, out=off[1:])
    return off


def resolve_drain_encoder_mode(drain: dict[str, Any], encoder_mode: str | None = None) -> str:
    """Resolve and validate drain `encoder_mode` ('v20' vs 'v21'), failing closed on explicit mismatch.

    Prevents silent v21 slab dropping when caller omits `encoder_mode` on a drain with
    `enc_v21=True`, `encoder_version=21`, or `fp16_slab` present (FAIL-3 fix).
    """
    enc_v21_val = drain.get("enc_v21", None)
    enc_ver_raw = drain.get("encoder_version", None)
    enc_ver = int(enc_ver_raw) if enc_ver_raw is not None else 0
    has_v21_flag = bool(enc_v21_val is True) or (enc_ver == 21)
    has_v21_slab = (
        ("fp16_slab" in drain and drain["fp16_slab"] is not None)
        or ("int_u8_slab" in drain and drain["int_u8_slab"] is not None)
        or (isinstance(drain.get("int_slab"), dict) and "u8_slab" in drain["int_slab"])
    )
    has_v20_keys = ("scalars" in drain and drain["scalars"] is not None) and (not has_v21_slab)
    detected = "v21" if (has_v21_flag or has_v21_slab) else "v20"

    if encoder_mode is None:
        return detected
    if encoder_mode not in ("v20", "v21"):
        raise ValueError(f"Unsupported encoder_mode={encoder_mode!r} (expected 'v20', 'v21', or None)")
    if encoder_mode == "v20" and (has_v21_flag or has_v21_slab):
        raise ValueError(
            f"Explicit encoder_mode='v20' conflicts with v21 drain "
            f"(enc_v21={enc_v21_val!r}, encoder_version={enc_ver_raw!r}, has_v21_slab={has_v21_slab})! "
            "Refusing to silently drop v21 slabs."
        )
    if encoder_mode == "v21" and (
        (enc_v21_val is False and not has_v21_slab)
        or (enc_ver in (17, 18, 19, 20))
        or (has_v20_keys and not has_v21_flag and not has_v21_slab)
    ):
        raise ValueError(
            f"Explicit encoder_mode='v21' conflicts with non-v21 drain "
            f"(enc_v21={enc_v21_val!r}, encoder_version={enc_ver_raw!r}, has_v20_keys={has_v20_keys})!"
        )
    return encoder_mode


def convert_rust_unified_drain(
    drain: dict[str, Any],
    *,
    encoder_mode: str | None = None,
    beta_imp: float = 16.0,
) -> dict[str, np.ndarray]:
    """Normalize a Rust `UnifiedSearchSample` drain dict into canonical packed shard arrays.

    Auto-detects `encoder_mode` ('v21' vs 'v20') from `enc_v21` / `encoder_version` / `fp16_slab`
    when `encoder_mode is None`, and raises `ValueError` on explicit mismatch (fail-closed).
    Supports both:
      - sparse candidate format (`cand_counts`/`cand_indices`/`cand_q`/`cand_se_crn`), and
      - dense per-option candidate format (`cand_mask` [M], `cand_q` [M], optional `cand_se_crn` [M]).
    If `pi_imp` or `q_root` are absent, computes KL-regularized Completed-Q `pi_imp` & `q_root` cleanly.
    """
    resolved_mode = resolve_drain_encoder_mode(drain, encoder_mode)
    # Flatten optional nested v21 sub-dicts (`int_slab`, `opt_slab`, `priv_slab`) cleanly
    if isinstance(drain.get("int_slab"), dict) or isinstance(drain.get("opt_slab"), dict) or isinstance(drain.get("priv_slab"), dict):
        flat: dict[str, Any] = {k: v for k, v in drain.items() if k not in ("int_slab", "opt_slab", "priv_slab")}
        if isinstance(drain.get("int_slab"), dict):
            flat["int_u8_slab"] = drain["int_slab"]["u8_slab"]
            flat["int_i16_slab"] = drain["int_slab"]["i16_slab"]
            if "context" not in flat:
                flat["context"] = np.asarray(flat["int_i16_slab"])[:, 0:2]
        if isinstance(drain.get("opt_slab"), dict):
            oslab = drain["opt_slab"]
            flat["opt_fp16"] = oslab["fp16"]
            flat["opt_i16_slab"] = oslab["i16_slab"]
            flat["opt_u8_slab"] = oslab["u8_slab"]
            if "counts" not in flat and "counts" in oslab:
                flat["counts"] = oslab["counts"]
            if "owner" not in flat and "owner" in oslab:
                flat["owner"] = oslab["owner"]
        if isinstance(drain.get("priv_slab"), dict):
            pslab = drain["priv_slab"]
            flat["priv_sets"] = pslab["priv_sets"]
            flat["priv_fp16_slab"] = pslab["priv_fp16_slab"]
        drain = flat
    out: dict[str, np.ndarray] = {}
    counts = _as_np(drain["counts"], np.dtype(np.int32)).reshape(-1)
    n = int(len(counts))
    total_opts = int(counts.sum())
    opt_offsets = _compute_offsets(counts)
    out["counts"] = counts

    pub_sample_spec = _PUBLIC_SAMPLE_DTYPES_V20 if resolved_mode == "v20" else _PUBLIC_SAMPLE_DTYPES_V21
    pub_opt_spec = _PUBLIC_OPTION_DTYPES_V20 if resolved_mode == "v20" else _PUBLIC_OPTION_DTYPES_V21

    for k, dt in pub_sample_spec.items():
        if k in drain and drain[k] is not None:
            out[k] = _as_np(drain[k], dt)
    for k, dt in pub_opt_spec.items():
        if k in drain and drain[k] is not None:
            out[k] = _as_np(drain[k], dt)

    for k, v in drain.items():
        if v is None or k in out or k in ("opt_offsets", "cand_offsets", "owner", "cand_mask"):
            continue
        if k.startswith(PRIV_FIELD_PREFIX):
            dt = _PRIV_SAMPLE_DTYPES.get(k, np.dtype(np.float16))
            out[k] = _as_np(v, dt)
        elif k in _PER_SAMPLE_TARGET_DTYPES:
            out[k] = _as_np(v, _PER_SAMPLE_TARGET_DTYPES[k])
        elif k in _PER_OPTION_TARGET_DTYPES:
            out[k] = _as_np(v, _PER_OPTION_TARGET_DTYPES[k])
        elif k in _PER_CAND_TARGET_DTYPES:
            out[k] = _as_np(v, _PER_CAND_TARGET_DTYPES[k])

    if "was_searched" not in out:
        out["was_searched"] = np.ones((n,), dtype=np.uint8)
    if "was_full_pcr" not in out:
        out["was_full_pcr"] = out["was_searched"].copy()
    if "was_override" not in out:
        out["was_override"] = np.zeros((n,), dtype=np.uint8)
    if "frame_kind" not in out:
        if "context" in out and out["context"].ndim == 2 and len(out["context"]) == n:
            out["frame_kind"] = np.clip(out["context"][:, 0], 0, 255).astype(np.uint8)
        else:
            out["frame_kind"] = np.zeros((n,), dtype=np.uint8)
    if "turn_pp" not in out:
        out["turn_pp"] = np.zeros((n,), dtype=np.uint16)
    if "seat" not in out:
        out["seat"] = np.zeros((n,), dtype=np.uint8)
    if "map_id" not in out:
        out["map_id"] = np.zeros((n,), dtype=np.uint8)
    if "game_id" not in out:
        out["game_id"] = np.arange(n, dtype=np.int32)
    if "deal_seed" not in out:
        out["deal_seed"] = np.arange(n, dtype=np.uint64)
    if "z_win_search" not in out:
        z_src = drain.get("outcome_win", np.zeros((n,), dtype=np.float32))
        out["z_win_search"] = _as_np(z_src, np.dtype(np.float16)).reshape(n)
    if "z_mgn_search" not in out:
        m_src = drain.get("outcome_mgn", np.zeros((n,), dtype=np.float32))
        out["z_mgn_search"] = _as_np(m_src, np.dtype(np.float16)).reshape(n)
    if "inc_aux_12" not in out:
        out["inc_aux_12"] = np.zeros((n, 12), dtype=np.float16)
        out["inc_aux_valid"] = np.zeros((n,), dtype=np.uint8)
    elif "inc_aux_valid" not in out:
        out["inc_aux_valid"] = np.ones((n,), dtype=np.uint8)

    if "pi_prior" not in out:
        if "prior_prob" in drain and drain["prior_prob"] is not None:
            out["pi_prior"] = _as_np(drain["prior_prob"], np.dtype(np.float16)).reshape(total_opts)
        else:
            pri = np.zeros((total_opts,), dtype=np.float32)
            for i in range(n):
                c = int(counts[i])
                if c > 0:
                    pri[opt_offsets[i] : opt_offsets[i + 1]] = 1.0 / float(c)
            out["pi_prior"] = pri.astype(np.float16)
    else:
        out["pi_prior"] = out["pi_prior"].reshape(total_opts)

    if "cand_indices" not in out:
        cand_mask_raw = drain.get("cand_mask")
        cand_q_raw = drain.get("cand_q")
        cand_se_raw = drain.get("cand_se_crn")
        if cand_mask_raw is not None and cand_q_raw is not None:
            cm = _as_np(cand_mask_raw).reshape(total_opts) > 0
            cq = _as_np(cand_q_raw, np.dtype(np.float32)).reshape(total_opts)
            cse = (
                _as_np(cand_se_raw, np.dtype(np.float32)).reshape(total_opts)
                if cand_se_raw is not None
                else np.zeros((total_opts,), dtype=np.float32)
            )
            c_cnts = np.zeros((n,), dtype=np.int32)
            c_idx_l: list[np.ndarray] = []
            c_q_l: list[np.ndarray] = []
            c_se_l: list[np.ndarray] = []
            for i in range(n):
                s, e = int(opt_offsets[i]), int(opt_offsets[i + 1])
                loc = np.flatnonzero(cm[s:e]).astype(np.int32)
                c_cnts[i] = int(len(loc))
                if len(loc) > 0:
                    c_idx_l.append(loc)
                    c_q_l.append(cq[s:e][loc])
                    c_se_l.append(cse[s:e][loc])
            out["cand_counts"] = c_cnts
            out["cand_indices"] = np.concatenate(c_idx_l) if c_idx_l else np.zeros((0,), dtype=np.int32)
            out["cand_q"] = (
                np.concatenate(c_q_l).astype(np.float16) if c_q_l else np.zeros((0,), dtype=np.float16)
            )
            out["cand_se_crn"] = (
                np.concatenate(c_se_l).astype(np.float16) if c_se_l else np.zeros((0,), dtype=np.float16)
            )
        else:
            out["cand_counts"] = np.zeros((n,), dtype=np.int32)
            out["cand_indices"] = np.zeros((0,), dtype=np.int32)
            out["cand_q"] = np.zeros((0,), dtype=np.float16)
            out["cand_se_crn"] = np.zeros((0,), dtype=np.float16)
    else:
        if "cand_counts" not in out:
            raise ValueError("Sparse `cand_indices` requires `cand_counts`!")
        c_tot = int(out["cand_counts"].sum())
        out["cand_indices"] = out["cand_indices"].reshape(c_tot)
        cm_raw = drain.get("cand_mask")
        cq_flat = out["cand_q"].reshape(-1)
        if cq_flat.size == total_opts and c_tot != total_opts and cm_raw is not None:
            cm_bool = _as_np(cm_raw).reshape(total_opts) > 0
            out["cand_q"] = cq_flat[cm_bool].astype(np.float16, copy=False).reshape(c_tot)
        else:
            out["cand_q"] = cq_flat.reshape(c_tot)
        if "cand_se_crn" not in out:
            out["cand_se_crn"] = np.zeros((c_tot,), dtype=np.float16)
        else:
            cse_flat = out["cand_se_crn"].reshape(-1)
            if cse_flat.size == total_opts and c_tot != total_opts and cm_raw is not None:
                cm_bool = _as_np(cm_raw).reshape(total_opts) > 0
                out["cand_se_crn"] = cse_flat[cm_bool].astype(np.float16, copy=False).reshape(c_tot)
            else:
                out["cand_se_crn"] = cse_flat.reshape(c_tot)

    if "pi_imp" not in out or "q_root" not in out:
        cand_off = _compute_offsets(out["cand_counts"])
        pi_prior_f = out["pi_prior"].astype(np.float32)
        pi_imp_f = pi_prior_f.copy()
        q_root_f = (
            out["q_root"].astype(np.float32)
            if "q_root" in out
            else np.zeros((n,), dtype=np.float32)
        )
        cq_f = out["cand_q"].astype(np.float32)
        ci = out["cand_indices"]
        ws = out["was_searched"]
        need_pi = "pi_imp" not in out
        need_qr = "q_root" not in out
        for i in range(n):
            os_, oe = int(opt_offsets[i]), int(opt_offsets[i + 1])
            c_n = oe - os_
            if c_n <= 0:
                continue
            pr = np.maximum(pi_prior_f[os_:oe], 0.0)
            pr_s = float(pr.sum())
            pr = (pr / pr_s) if pr_s > 1e-12 else np.full((c_n,), 1.0 / float(c_n), dtype=np.float32)
            cs, ce = int(cand_off[i]), int(cand_off[i + 1])
            if ws[i] > 0 and (ce - cs) >= 2:
                loc = ci[cs:ce]
                qv = np.nan_to_num(cq_f[cs:ce], nan=0.0, posinf=0.0, neginf=0.0)
                w_c = pr[loc]
                w_c_sum = float(w_c.sum())
                v_base = float((w_c * qv).sum() / w_c_sum) if w_c_sum > 1e-12 else float(qv.mean())
                adv = np.zeros((c_n,), dtype=np.float32)
                adv[loc] = qv - v_base
                if need_pi:
                    log_u = np.log(np.maximum(pr, 1e-12)) + float(beta_imp) * adv
                    log_u -= float(log_u.max())
                    p_new = np.exp(np.clip(log_u, -60.0, 0.0))
                    p_new /= max(1e-12, float(p_new.sum()))
                    pi_imp_f[os_:oe] = p_new
                if need_qr:
                    p_use = pi_imp_f[os_:oe]
                    p_c = p_use[loc]
                    p_cs = float(p_c.sum())
                    q_root_f[i] = float((p_c * qv).sum() / p_cs) if p_cs > 1e-12 else v_base
            else:
                if need_pi:
                    pi_imp_f[os_:oe] = pr
                if need_qr and (ce - cs) == 1:
                    q_root_f[i] = float(cq_f[cs])
        if need_pi:
            out["pi_imp"] = pi_imp_f.astype(np.float16)
        if need_qr:
            out["q_root"] = q_root_f.astype(np.float32)

    return out


class UnifiedShardWriter:
    """Accumulates `UnifiedSearchSample` batches and flushes packed `mmap` or `compressed` shards."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        encoder_mode: str = "v20",
        shard_format: str = "mmap",
        max_samples_per_shard: int = 250_000,
        generation: int = 0,
        prefix: str = "shard",
    ) -> None:
        if encoder_mode not in ("v20", "v21"):
            raise ValueError(f"Unsupported encoder_mode={encoder_mode!r} (expected 'v20' or 'v21')")
        if shard_format not in ("mmap", "compressed"):
            raise ValueError(f"Unsupported shard_format={shard_format!r} (expected 'mmap' or 'compressed')")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder_mode = encoder_mode
        self.shard_format = shard_format
        self.max_samples_per_shard = max(1, int(max_samples_per_shard))
        self.generation = int(generation)
        self.prefix = str(prefix)

        self._chunks: list[dict[str, np.ndarray]] = []
        self._buf_samples = 0
        self._shard_idx = 0
        self.written_shards: list[Path] = []

    def append(self, sample_dict: dict[str, Any], *, normalize: bool = True) -> list[Path]:
        """Append a batch of samples; flushes automatically when `max_samples_per_shard` is reached."""
        packed = (
            convert_rust_unified_drain(sample_dict, encoder_mode=self.encoder_mode)
            if normalize
            else {k: _as_np(v) for k, v in sample_dict.items() if v is not None}
        )
        n = int(len(packed["counts"]))
        if n == 0:
            return []
        self._chunks.append(packed)
        self._buf_samples += n
        flushed: list[Path] = []
        if self._buf_samples >= self.max_samples_per_shard:
            p = self.flush()
            if p is not None:
                flushed.append(p)
        return flushed

    def flush(self) -> Path | None:
        """Flush buffered samples to a new shard on disk and clear RAM buffer."""
        if not self._chunks:
            return None
        keys = sorted(set().union(*(c.keys() for c in self._chunks)))
        merged: dict[str, np.ndarray] = {}
        for k in keys:
            parts = [c[k] for c in self._chunks if k in c]
            if len(parts) != len(self._chunks):
                raise ValueError(f"Inconsistent shard field {k!r} across appended chunks!")
            if len(parts) > 1 and parts[0].ndim >= 2:
                widths = {p.shape[1] for p in parts}
                if len(widths) > 1:
                    max_w = max(widths)
                    pad_val = PACKED_SLOT_KIND_PAD if k in ("packed_slot_kind", "int_u8_slab") else 0
                    padded = []
                    for p in parts:
                        dw = max_w - int(p.shape[1])
                        if dw > 0:
                            pad_spec = [(0, 0), (0, dw)] + [(0, 0)] * (p.ndim - 2)
                            padded.append(np.pad(p, pad_spec, mode="constant", constant_values=pad_val))
                        else:
                            padded.append(p)
                    parts = padded
            merged[k] = np.concatenate(parts, axis=0)

        counts = merged["counts"]
        cand_counts = merged["cand_counts"]
        opt_offsets = _compute_offsets(counts)
        cand_offsets = _compute_offsets(cand_counts)
        merged["opt_offsets"] = opt_offsets
        merged["cand_offsets"] = cand_offsets

        n_samples = int(len(counts))
        n_options = int(opt_offsets[-1])
        n_cands = int(cand_offsets[-1])

        pub_sample_keys: list[str] = []
        pub_opt_keys: list[str] = []
        priv_keys: list[str] = []
        target_keys: list[str] = []

        for k, arr in merged.items():
            if k in ("opt_offsets", "cand_offsets"):
                continue
            if k.startswith(PRIV_FIELD_PREFIX):
                priv_keys.append(k)
            elif k in _PER_SAMPLE_TARGET_DTYPES or k in _PER_OPTION_TARGET_DTYPES or k in _PER_CAND_TARGET_DTYPES:
                target_keys.append(k)
            elif len(arr) == n_options and (
                k in _PUBLIC_OPTION_DTYPES_V20 or k in _PUBLIC_OPTION_DTYPES_V21 or k.startswith("opt")
            ):
                pub_opt_keys.append(k)
            else:
                pub_sample_keys.append(k)

        deal_seeds = merged["deal_seed"]
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "encoder_mode": self.encoder_mode,
            "shard_format": self.shard_format,
            "generation": self.generation,
            "n_samples": n_samples,
            "n_options": n_options,
            "n_candidates": n_cands,
            "seed_min": int(deal_seeds.min()) if n_samples > 0 else 0,
            "seed_max": int(deal_seeds.max()) if n_samples > 0 else 0,
            "public_sample_fields": sorted(pub_sample_keys),
            "public_option_fields": sorted(pub_opt_keys),
            "priv_fields": sorted(priv_keys),
            "target_fields": sorted(target_keys),
        }

        if self.shard_format == "mmap":
            shard_path = self.out_dir / f"{self.prefix}_{self._shard_idx:04d}"
            shard_path.mkdir(parents=True, exist_ok=True)
            for k, arr in merged.items():
                np.save(shard_path / f"{k}.npy", arr, allow_pickle=False)
            (shard_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        else:
            shard_path = self.out_dir / f"{self.prefix}_{self._shard_idx:04d}.npz"
            save_dict: dict[str, Any] = dict(merged)
            save_dict["__manifest_json__"] = np.frombuffer(
                json.dumps(manifest).encode("utf-8"), dtype=np.uint8
            )
            np.savez_compressed(shard_path, **save_dict)

        self._shard_idx += 1
        self._chunks.clear()
        self._buf_samples = 0
        self.written_shards.append(shard_path)
        return shard_path

    def close(self) -> list[Path]:
        self.flush()
        return list(self.written_shards)


def compress_mmap_shard_to_npz(mmap_dir: str | Path, out_npz: str | Path) -> Path:
    """Archive an `mmap` shard directory into a single compressed `.npz` file."""
    src = Path(mmap_dir)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    manifest["shard_format"] = "compressed"
    save_dict: dict[str, Any] = {
        "__manifest_json__": np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
    }
    for npy in sorted(src.glob("*.npy")):
        save_dict[npy.stem] = np.load(npy, mmap_mode="r")
    dst = Path(out_npz)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **save_dict)
    return dst


def decompress_npz_to_mmap_shard(npz_path: str | Path, out_dir: str | Path) -> Path:
    """Expand a compressed `.npz` shard into an `mmap` directory for zero-copy streaming."""
    src = Path(npz_path)
    dst = Path(out_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    with np.load(src, allow_pickle=False) as z:
        manifest = json.loads(bytes(z["__manifest_json__"].tolist()).decode("utf-8"))
        manifest["shard_format"] = "mmap"
        for k in z.files:
            if k == "__manifest_json__":
                continue
            np.save(dst / f"{k}.npy", z[k], allow_pickle=False)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dst


def _gather_ragged_slices(
    arr: np.ndarray,
    offsets: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Gather variable-length slices `[offsets[i] : offsets[i+1]]` for `i in indices` without full-array load."""
    starts = offsets[indices]
    ends = offsets[indices + 1]
    lens = ends - starts
    tot = int(lens.sum())
    tail_shape = arr.shape[1:]
    out = np.empty((tot,) + tail_shape, dtype=arr.dtype)
    pos = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        ln = e - s
        if ln > 0:
            out[pos : pos + ln] = arr[s:e]
            pos += ln
    return out


class UnifiedShardReader:
    """Transparent reader for either an `mmap` shard directory or a compressed `.npz` shard.

    Hard Security Invariant:
      When `include_priv=False`, `priv_*` files/arrays are NEVER opened or accessed!
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.is_mmap = self.path.is_dir()
        self._arrays: dict[str, np.ndarray] = {}
        self._npz_obj: Any = None
        if self.is_mmap:
            self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        else:
            with np.load(self.path, allow_pickle=False) as z:
                self.manifest = json.loads(bytes(z["__manifest_json__"].tolist()).decode("utf-8"))
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported shard schema_version={self.manifest.get('schema_version')!r}")
        self.encoder_mode: str = str(self.manifest["encoder_mode"])
        self.n_samples: int = int(self.manifest["n_samples"])
        self.n_options: int = int(self.manifest["n_options"])
        self.n_candidates: int = int(self.manifest["n_candidates"])
        self.public_sample_fields: tuple[str, ...] = tuple(self.manifest["public_sample_fields"])
        self.public_option_fields: tuple[str, ...] = tuple(self.manifest["public_option_fields"])
        self.priv_fields: tuple[str, ...] = tuple(self.manifest["priv_fields"])
        self.target_fields: tuple[str, ...] = tuple(self.manifest["target_fields"])
        for pf in self.public_sample_fields + self.public_option_fields:
            if pf.startswith(PRIV_FIELD_PREFIX):
                raise RuntimeError(f"PRIVACY VIOLATION: privileged key {pf!r} listed in public fields!")

    def _get(self, key: str) -> np.ndarray:
        if key not in self._arrays:
            if self.is_mmap:
                self._arrays[key] = np.load(self.path / f"{key}.npy", mmap_mode="r")
            else:
                if self._npz_obj is None:
                    self._npz_obj = np.load(self.path, allow_pickle=False)
                self._arrays[key] = self._npz_obj[key]
        return self._arrays[key]

    def close(self) -> None:
        self._arrays.clear()
        if self._npz_obj is not None:
            self._npz_obj.close()
            self._npz_obj = None

    def estimated_ram_bytes(self) -> int:
        if self.is_mmap:
            return 4 * 1024 * 1024
        return int(sum(a.nbytes for a in self._arrays.values()))

    def deal_seeds(self) -> np.ndarray:
        return np.asarray(self._get("deal_seed"), dtype=np.uint64)

    def read_batch(
        self,
        indices: np.ndarray | Sequence[int],
        *,
        device: torch.device | str = "cpu",
        include_priv: bool = False,
        include_options: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]:
        """Read a minibatch by integer indices. Physically omits `priv_*` unless `include_priv=True`."""
        dev = torch.device(device)
        idx = np.asarray(indices, dtype=np.int64)
        bsz = int(len(idx))
        opt_offsets = np.asarray(self._get("opt_offsets"), dtype=np.int64)
        cand_offsets = np.asarray(self._get("cand_offsets"), dtype=np.int64)

        batch: dict[str, torch.Tensor] = {}
        raw_pub: dict[str, np.ndarray] = {}
        for k in self.public_sample_fields:
            arr = self._get(k)
            raw_pub[k] = np.asarray(arr[idx])

        # Fail-closed normalization of legacy `pad_val=10` right-padding -> canonical `PACKED_SLOT_KIND_PAD=8`
        if "packed_slot_kind" in raw_pub:
            sk = raw_pub["packed_slot_kind"]
            if sk.size > 0 and int(sk.max()) > PACKED_SLOT_KIND_PAD:
                invalid = sk > PACKED_SLOT_KIND_PAD
                if bool(np.any(sk[invalid] != LEGACY_BAD_SLOT_KIND_PAD)):
                    bad_vals = np.unique(sk[invalid]).tolist()
                    raise ValueError(
                        f"Corrupted packed_slot_kind values {bad_vals} > {PACKED_SLOT_KIND_PAD} "
                        f"in shard {self.path} (only legacy pad {LEGACY_BAD_SLOT_KIND_PAD} can be normalized)!"
                    )
                if "packed_card_ids" in raw_pub:
                    cids = raw_pub["packed_card_ids"]
                    if cids.shape == sk.shape and bool(np.any(cids[invalid] != 0)):
                        raise ValueError(
                            f"Corrupted packed_slot_kind=={LEGACY_BAD_SLOT_KIND_PAD} with non-zero "
                            f"packed_card_ids in shard {self.path}!"
                        )
                if "packed_set_extras" in raw_pub:
                    se = raw_pub["packed_set_extras"]
                    if se.shape[:2] == sk.shape and bool(np.any(se[invalid] != 0)):
                        raise ValueError(
                            f"Corrupted packed_slot_kind=={LEGACY_BAD_SLOT_KIND_PAD} with non-zero "
                            f"packed_set_extras in shard {self.path}!"
                        )
                sk_clean = np.array(sk, copy=True)
                sk_clean[invalid] = PACKED_SLOT_KIND_PAD
                raw_pub["packed_slot_kind"] = sk_clean

        if "int_u8_slab" in raw_pub:
            u8 = raw_pub["int_u8_slab"]
            if u8.ndim == 2 and u8.shape[1] > V21_INT_MAP_DYN_BYTES:
                tail = u8[:, V21_INT_MAP_DYN_BYTES:]
                if tail.size > 0 and int(tail.max()) > PACKED_SLOT_KIND_PAD:
                    invalid = tail > PACKED_SLOT_KIND_PAD
                    if bool(np.any(tail[invalid] != LEGACY_BAD_SLOT_KIND_PAD)):
                        bad_vals = np.unique(tail[invalid]).tolist()
                        raise ValueError(
                            f"Corrupted v21 int_u8_slab packed_slot_kind values {bad_vals} > {PACKED_SLOT_KIND_PAD} "
                            f"in shard {self.path}!"
                        )
                    if "int_i16_slab" in raw_pub:
                        i16 = raw_pub["int_i16_slab"]
                        if i16.ndim == 2 and i16.shape[1] == 4 + tail.shape[1]:
                            if bool(np.any(i16[:, 4:][invalid] != 0)):
                                raise ValueError(
                                    f"Corrupted v21 int_u8_slab=={LEGACY_BAD_SLOT_KIND_PAD} with non-zero "
                                    f"packed_card_ids in shard {self.path}!"
                                )
                    u8_clean = np.array(u8, copy=True)
                    u8_clean[:, V21_INT_MAP_DYN_BYTES:][invalid] = PACKED_SLOT_KIND_PAD
                    raw_pub["int_u8_slab"] = u8_clean

        for k, arr_np in raw_pub.items():
            batch[k] = _cast_to_torch_input(arr_np, dev)

        if include_priv:
            for k in self.priv_fields:
                arr = self._get(k)
                batch[k] = _cast_to_torch_input(np.asarray(arr[idx]), dev)

        counts_np = np.asarray(self._get("counts")[idx], dtype=np.int32)
        batch["counts"] = torch.from_numpy(counts_np).to(dev, non_blocking=(dev.type == "cuda"))

        targets: dict[str, torch.Tensor] = {}
        if include_options:
            for k in self.public_option_fields:
                gathered = _gather_ragged_slices(self._get(k), opt_offsets, idx)
                batch[k] = _cast_to_torch_input(gathered, dev)

            owner_np = np.repeat(np.arange(bsz, dtype=np.int64), counts_np)
            tot_m = int(len(owner_np))
            batch["owner"] = torch.from_numpy(owner_np).to(dev, non_blocking=(dev.type == "cuda"))

            pi_prior_g = _gather_ragged_slices(self._get("pi_prior"), opt_offsets, idx).astype(np.float32)
            pi_imp_g = _gather_ragged_slices(self._get("pi_imp"), opt_offsets, idx).astype(np.float32)
            targets["pi_prior"] = torch.from_numpy(pi_prior_g).to(dev, non_blocking=(dev.type == "cuda"))
            targets["pi_imp"] = torch.from_numpy(pi_imp_g).to(dev, non_blocking=(dev.type == "cuda"))

            cand_mask_np = np.zeros((tot_m,), dtype=np.uint8)
            cand_q_np = np.zeros((tot_m,), dtype=np.float32)
            cand_se_np = np.zeros((tot_m,), dtype=np.float32)
            mb_opt_off = _compute_offsets(counts_np)
            c_idx_arr = self._get("cand_indices")
            c_q_arr = self._get("cand_q")
            c_se_arr = self._get("cand_se_crn")
            for b_i, raw_i in enumerate(idx.tolist()):
                cs, ce = int(cand_offsets[raw_i]), int(cand_offsets[raw_i + 1])
                if ce > cs and counts_np[b_i] > 0:
                    loc = np.asarray(c_idx_arr[cs:ce], dtype=np.int64)
                    valid = (loc >= 0) & (loc < counts_np[b_i])
                    if np.any(valid):
                        dst = int(mb_opt_off[b_i]) + loc[valid]
                        cand_mask_np[dst] = 1
                        cand_q_np[dst] = np.asarray(c_q_arr[cs:ce], dtype=np.float32)[valid]
                        cand_se_np[dst] = np.asarray(c_se_arr[cs:ce], dtype=np.float32)[valid]

            targets["cand_mask"] = torch.from_numpy(cand_mask_np).to(dev, non_blocking=(dev.type == "cuda"))
            targets["cand_q"] = torch.from_numpy(cand_q_np).to(dev, non_blocking=(dev.type == "cuda"))
            targets["cand_se_crn"] = torch.from_numpy(cand_se_np).to(dev, non_blocking=(dev.type == "cuda"))

        for k in ("q_root", "z_win_search", "z_mgn_search", "inc_aux_12", "inc_aux_valid",
                  "was_full_pcr", "was_searched", "was_override"):
            if k in self.target_fields:
                targets[k] = _cast_to_torch_input(np.asarray(self._get(k)[idx]), dev)

        meta: dict[str, np.ndarray] = {}
        for k in ("frame_kind", "turn_pp", "seat", "map_id", "game_id", "deal_seed"):
            if k in self.target_fields:
                meta[k] = np.asarray(self._get(k)[idx])
        if "context" in self.public_sample_fields:
            meta["frame_word_id"] = np.asarray(self._get("context")[idx, 0], dtype=np.int32)

        if not include_priv:
            for k in batch.keys():
                assert not k.startswith(PRIV_FIELD_PREFIX), f"Leaked privileged tensor {k!r}!"

        return batch, targets, meta

    def read_public_minibatch(
        self,
        indices: np.ndarray | Sequence[int],
        *,
        device: torch.device | str = "cpu",
        include_options: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]:
        """Strictly public-only accessor (physically excludes all `priv_*` fields for `V_obs` & leak audits)."""
        return self.read_batch(indices, device=device, include_priv=False, include_options=include_options)


def discover_shards(paths: Sequence[str | Path]) -> list[Path]:
    """Recursively expand shard directories / `.npz` files / nested parent directories into sorted unique shard paths."""
    found_map: dict[str, Path] = {}

    def _visit(p: Path) -> None:
        if not p.exists():
            return
        if p.is_file() and p.suffix == ".npz":
            rp = p.resolve()
            found_map[str(rp)] = rp
        elif p.is_dir():
            if (p / "manifest.json").is_file():
                rp = p.resolve()
                found_map[str(rp)] = rp
            else:
                for child in sorted(p.iterdir()):
                    if child.is_dir() or (child.is_file() and child.suffix == ".npz"):
                        _visit(child)

    for raw in paths:
        _visit(Path(raw))
    return [found_map[k] for k in sorted(found_map.keys())]


_PAD_SLOT_KIND_KEYS: frozenset[str] = frozenset({"packed_slot_kind", "int_u8_slab"})
_OPTION_TARGET_KEYS: frozenset[str] = frozenset({"pi_prior", "pi_imp", "cand_mask", "cand_q", "cand_se_crn"})


def _concat_shard_batches(
    parts: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]],
    option_keys: frozenset[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Merge multiple shard sub-batches into one coherent minibatch.

    Handles cross-shard variable `pack_len` right-padding (`PACKED_SLOT_KIND_PAD = 8` for
    `packed_slot_kind` & `int_u8_slab`, `0` otherwise) and ragged `owner` row offsetting.
    """
    if len(parts) == 1:
        return parts[0]

    out_batch: dict[str, torch.Tensor] = {}
    first_b, first_t, first_m = parts[0]
    for k in first_b.keys():
        if k == "owner":
            owners: list[torch.Tensor] = []
            row_off = 0
            for b_i, _, _ in parts:
                owners.append(b_i["owner"] + row_off)
                row_off += int(b_i["counts"].shape[0])
            out_batch["owner"] = torch.cat(owners, dim=0)
            continue

        ts = [p[0][k] for p in parts]
        if k not in option_keys and ts[0].ndim >= 2:
            w0 = int(ts[0].shape[1])
            if any(int(t.shape[1]) != w0 for t in ts[1:]):
                max_w = max(int(t.shape[1]) for t in ts)
                pad_val = PACKED_SLOT_KIND_PAD if k in _PAD_SLOT_KIND_KEYS else 0
                padded: list[torch.Tensor] = []
                for t in ts:
                    w = int(t.shape[1])
                    if w < max_w:
                        pad = torch.full(
                            (int(t.shape[0]), max_w - w) + tuple(t.shape[2:]),
                            pad_val,
                            dtype=t.dtype,
                            device=t.device,
                        )
                        padded.append(torch.cat([t, pad], dim=1))
                    else:
                        padded.append(t)
                ts = padded
        out_batch[k] = torch.cat(ts, dim=0)

    out_targets: dict[str, torch.Tensor] = {}
    for k in first_t.keys():
        out_targets[k] = torch.cat([p[1][k] for p in parts], dim=0)

    out_meta: dict[str, np.ndarray] = {}
    for k in first_m.keys():
        out_meta[k] = np.concatenate([p[2][k] for p in parts], axis=0)

    return out_batch, out_targets, out_meta


class SlidingWindowShardSampler:
    """Memory-bounded multi-generation sliding-window (`70/30`) shard sampler with deal-disjoint splits.

    Enforces:
      - Exact deal-disjoint train/val partition (`deal_seed % val_mod == 0` -> val) so swapped
        seats from the same deal NEVER cross train/val.
      - Bounded LRU reader cache (`max_cache_bytes`, default `512 MiB`) keeping WSL2 RSS well under `8 GiB`.
      - Exact `current_weight` (default `0.70`) vs `1 - current_weight` (`0.30`) multi-gen sampling.
      - Cross-shard minibatch mixing (`mix_shards`) & stratified `full_pcr_frac` oversampling.
      - Deterministic all-shard strided validation (`iter_strided` / `iter_sequential(..., strided=True)`).
    """

    def __init__(
        self,
        current_shards: Sequence[str | Path],
        prev_shards: Sequence[str | Path] = (),
        *,
        current_weight: float = 0.70,
        split: str = "train",
        val_mod: int = 10,
        max_cache_bytes: int = 512 * 1024 * 1024,
        seed: int = 20351000,
    ) -> None:
        if split not in ("train", "val", "all"):
            raise ValueError(f"Unsupported split={split!r}")
        self.current_paths = discover_shards(current_shards)
        self.prev_paths = discover_shards(prev_shards)
        if not self.current_paths:
            raise ValueError("SlidingWindowShardSampler requires at least one current shard!")
        self.current_weight = float(current_weight) if self.prev_paths else 1.0
        self.split = split
        self.val_mod = max(2, int(val_mod))
        self.max_cache_bytes = max(64 * 1024 * 1024, int(max_cache_bytes))
        self.rng = np.random.default_rng(int(seed))

        self._cache: OrderedDict[Path, UnifiedShardReader] = OrderedDict()
        self._cur_index, self._cur_full_index = self._index_pool(self.current_paths)
        self._prev_index, self._prev_full_index = self._index_pool(self.prev_paths)
        self._cur_weights = self._pool_probs(self._cur_index)
        self._prev_weights = self._pool_probs(self._prev_index)
        self._cur_full_weights = self._arr_probs(self._cur_full_index)
        self._prev_full_weights = self._arr_probs(self._prev_full_index)
        self.n_current = int(sum(len(ix) for _, ix in self._cur_index))
        self.n_prev = int(sum(len(ix) for _, ix in self._prev_index))
        self.n_current_full = int(sum(len(ix) for ix in self._cur_full_index))
        self.n_prev_full = int(sum(len(ix) for ix in self._prev_full_index))
        if self.n_current == 0 and self.n_prev == 0:
            raise ValueError(f"No samples available in split={split!r}!")
        if self.n_prev == 0:
            self.current_weight = 1.0
        elif self.n_current == 0:
            self.current_weight = 0.0

    def _index_pool(
        self, paths: list[Path]
    ) -> tuple[list[tuple[Path, np.ndarray]], list[np.ndarray]]:
        entries: list[tuple[Path, np.ndarray]] = []
        full_entries: list[np.ndarray] = []
        for p in paths:
            rdr = UnifiedShardReader(p)
            try:
                ds = rdr.deal_seeds()
                if self.split == "all":
                    sel = np.arange(len(ds), dtype=np.int64)
                elif self.split == "val":
                    sel = np.flatnonzero((ds % np.uint64(self.val_mod)) == np.uint64(0)).astype(np.int64)
                else:
                    sel = np.flatnonzero((ds % np.uint64(self.val_mod)) != np.uint64(0)).astype(np.int64)
                if len(sel) > 0:
                    cand_off = np.asarray(rdr._get("cand_offsets"), dtype=np.int64)
                    cand_cnt = cand_off[1:] - cand_off[:-1]
                    opt_cnt = np.asarray(rdr._get("counts"), dtype=np.int64)
                    ws = (
                        np.asarray(rdr._get("was_searched"), dtype=np.uint8)
                        if "was_searched" in rdr.target_fields
                        else np.ones((len(ds),), dtype=np.uint8)
                    )
                    wf = (
                        np.asarray(rdr._get("was_full_pcr"), dtype=np.uint8)
                        if "was_full_pcr" in rdr.target_fields
                        else np.ones((len(ds),), dtype=np.uint8)
                    )
                    f_mask = (ws[sel] > 0) & (wf[sel] > 0) & (cand_cnt[sel] >= 2) & (opt_cnt[sel] >= 2)
                    full_sel = sel[f_mask]
                    entries.append((p, sel))
                    full_entries.append(full_sel)
            finally:
                rdr.close()
        return entries, full_entries

    @staticmethod
    def _pool_probs(entries: list[tuple[Path, np.ndarray]]) -> np.ndarray:
        if not entries:
            return np.zeros((0,), dtype=np.float64)
        lens = np.array([len(ix) for _, ix in entries], dtype=np.float64)
        return lens / max(1.0, float(lens.sum()))

    @staticmethod
    def _arr_probs(arrs: list[np.ndarray]) -> np.ndarray:
        if not arrs:
            return np.zeros((0,), dtype=np.float64)
        lens = np.array([len(ix) for ix in arrs], dtype=np.float64)
        s = float(lens.sum())
        if s <= 0.0:
            return np.zeros((len(arrs),), dtype=np.float64)
        return lens / s

    def _get_reader(self, path: Path) -> UnifiedShardReader:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        rdr = UnifiedShardReader(path)
        self._cache[path] = rdr
        self._evict_if_needed()
        return rdr

    def _evict_if_needed(self) -> None:
        while len(self._cache) > 1:
            tot = sum(r.estimated_ram_bytes() for r in self._cache.values())
            if tot <= self.max_cache_bytes:
                break
            _, old = self._cache.popitem(last=False)
            old.close()

    def close(self) -> None:
        for r in self._cache.values():
            r.close()
        self._cache.clear()

    @staticmethod
    def _allocate_counts(total: int, weights: np.ndarray) -> np.ndarray:
        """Deterministically allocate `total` integer draws across items proportional to `weights`."""
        k = int(len(weights))
        if total <= 0 or k == 0:
            return np.zeros((k,), dtype=np.int64)
        w = np.asarray(weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 0.0:
            w = np.ones((k,), dtype=np.float64) / float(k)
        else:
            w = w / s
        raw = w * float(total)
        counts = np.floor(raw).astype(np.int64)
        rem = int(total - int(counts.sum()))
        if rem > 0:
            order = np.argsort(-(raw - counts), kind="stable")
            counts[order[:rem]] += 1
        return counts

    def sample_minibatch(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        include_priv: bool = True,
        include_options: bool = True,
        full_pcr_frac: float = 0.0,
        mix_shards: int = 4,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray], str]:
        """Draw one random minibatch respecting `current_weight` (`70/30` multi-gen), cross-shard mixing,
        and optional stratified `full_pcr_frac` oversampling (`was_full_pcr & cand_counts >= 2`).

        Returns `(batch, targets, meta, source_pool)` where `source_pool` is `"current"` or `"prev"`.
        """
        use_cur = bool(self.rng.random() < self.current_weight)
        pool = self._cur_index if use_cur else self._prev_index
        full_pool = self._cur_full_index if use_cur else self._prev_full_index
        probs = self._cur_weights if use_cur else self._prev_weights
        full_probs = self._cur_full_weights if use_cur else self._prev_full_weights
        n_pool_full = self.n_current_full if use_cur else self.n_prev_full
        source_tag = "current" if use_cur else "prev"

        bsz = max(1, int(batch_size))
        fp_frac = float(max(0.0, min(1.0, full_pcr_frac)))
        if fp_frac > 0.0 and n_pool_full > 0:
            n_full_tot = max(0, min(bsz, int(round(bsz * fp_frac))))
            n_unif_tot = bsz - n_full_tot
        else:
            n_full_tot = 0
            n_unif_tot = bsz

        # Fast path: single-shard pool with no stratified oversampling
        if len(pool) == 1 and n_full_tot == 0:
            shard_path, valid_idx = pool[0]
            take = min(bsz, len(valid_idx))
            chosen = self.rng.choice(valid_idx, size=take, replace=(len(valid_idx) < bsz))
            rdr = self._get_reader(shard_path)
            batch, targets, meta = rdr.read_batch(
                chosen, device=device, include_priv=include_priv, include_options=include_options
            )
            return batch, targets, meta, source_tag

        k_mix = max(1, min(int(mix_shards), len(pool)))
        sel_shards = list(
            int(x) for x in self.rng.choice(len(pool), size=k_mix, replace=False, p=probs)
        )

        # Allocate uniform draws across selected shards proportional to shard size
        unif_alloc: dict[int, int] = {}
        if n_unif_tot > 0:
            u_counts = self._allocate_counts(n_unif_tot, probs[sel_shards])
            for s_i, c_i in zip(sel_shards, u_counts.tolist()):
                if c_i > 0:
                    unif_alloc[s_i] = c_i

        # Allocate full-PCR draws across full-PCR-bearing selected shards (fallback to any full-PCR shard if none)
        full_alloc: dict[int, int] = {}
        if n_full_tot > 0:
            fp_shards = [s_i for s_i in sel_shards if len(full_pool[s_i]) > 0]
            if not fp_shards:
                nz = [i for i in range(len(pool)) if len(full_pool[i]) > 0]
                k_fp = min(k_mix, len(nz))
                nz_p = full_probs[nz]
                nz_p = nz_p / max(1e-12, float(nz_p.sum()))
                fp_shards = [int(nz[j]) for j in self.rng.choice(len(nz), size=k_fp, replace=False, p=nz_p)]
            f_counts = self._allocate_counts(n_full_tot, full_probs[fp_shards])
            for s_i, c_i in zip(fp_shards, f_counts.tolist()):
                if c_i > 0:
                    full_alloc[s_i] = c_i

        active_shards = list(dict.fromkeys(list(unif_alloc.keys()) + list(full_alloc.keys())))
        parts: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]] = []
        opt_keys: frozenset[str] = frozenset()
        for s_i in active_shards:
            shard_path, valid_idx = pool[s_i]
            idx_chunks: list[np.ndarray] = []
            nu = unif_alloc.get(s_i, 0)
            if nu > 0:
                idx_chunks.append(self.rng.choice(valid_idx, size=nu, replace=(len(valid_idx) < nu)))
            nf = full_alloc.get(s_i, 0)
            if nf > 0:
                f_idx = full_pool[s_i]
                idx_chunks.append(self.rng.choice(f_idx, size=nf, replace=(len(f_idx) < nf)))
            chosen = idx_chunks[0] if len(idx_chunks) == 1 else np.concatenate(idx_chunks, axis=0)
            rdr = self._get_reader(shard_path)
            if not opt_keys:
                opt_keys = frozenset(rdr.public_option_fields)
            parts.append(
                rdr.read_batch(
                    chosen, device=device, include_priv=include_priv, include_options=include_options
                )
            )

        batch, targets, meta = _concat_shard_batches(parts, opt_keys)
        return batch, targets, meta, source_tag

    def iter_strided(
        self,
        batch_size: int,
        *,
        max_samples: int | None = 36_000,
        device: torch.device | str = "cpu",
        include_priv: bool = True,
        include_options: bool = True,
        pools: str = "current",
    ) -> Iterator[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]]:
        """Deterministic all-shard strided iterator covering EVERY shard & deal evenly.

        When `total_avail <= max_samples` (or `max_samples is None/<=0`), visits 100% of samples sequentially.
        Otherwise allocates `max_samples` proportionally across all shards (minimum 1 per non-empty shard)
        using deterministic evenly-spaced indices (`np.linspace`).
        """
        entries = self._cur_index if pools == "current" else (self._cur_index + self._prev_index)
        if not entries:
            return
        lens = np.array([len(ix) for _, ix in entries], dtype=np.int64)
        total_avail = int(lens.sum())
        if max_samples is None or int(max_samples) <= 0 or total_avail <= int(max_samples):
            for shard_path, valid_idx in entries:
                rdr = self._get_reader(shard_path)
                for s in range(0, len(valid_idx), int(batch_size)):
                    chunk = valid_idx[s : s + int(batch_size)]
                    yield rdr.read_batch(
                        chunk, device=device, include_priv=include_priv, include_options=include_options
                    )
            return

        target_n = int(max_samples)
        raw = lens.astype(np.float64) * (float(target_n) / float(total_avail))
        takes = np.maximum(1, np.floor(raw).astype(np.int64))
        takes = np.minimum(takes, lens)
        rem = target_n - int(takes.sum())
        if rem > 0:
            frac = raw - takes.astype(np.float64)
            order = np.argsort(-frac, kind="stable")
            for idx_s in order:
                if rem <= 0:
                    break
                if takes[idx_s] < lens[idx_s]:
                    takes[idx_s] += 1
                    rem -= 1
        elif rem < 0:
            # Only happens if len(entries) > max_samples; trim largest shards down to >=1
            order = np.argsort(-takes, kind="stable")
            for idx_s in order:
                if rem >= 0:
                    break
                if takes[idx_s] > 1:
                    takes[idx_s] -= 1
                    rem += 1

        for (shard_path, valid_idx), take_i in zip(entries, takes.tolist()):
            if take_i <= 0:
                continue
            if take_i >= len(valid_idx):
                picked = valid_idx
            else:
                pos = np.linspace(0, len(valid_idx) - 1, take_i, dtype=np.int64)
                picked = valid_idx[pos]
            rdr = self._get_reader(shard_path)
            for s in range(0, len(picked), int(batch_size)):
                chunk = picked[s : s + int(batch_size)]
                yield rdr.read_batch(
                    chunk, device=device, include_priv=include_priv, include_options=include_options
                )

    def iter_strided_val(
        self,
        batch_size: int,
        *,
        max_samples: int | None = 36_000,
        device: torch.device | str = "cpu",
        include_priv: bool = True,
        include_options: bool = True,
        pools: str = "current",
    ) -> Iterator[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]]:
        """Alias for `iter_strided` (all-shard representative validation pass)."""
        return self.iter_strided(
            batch_size,
            max_samples=max_samples,
            device=device,
            include_priv=include_priv,
            include_options=include_options,
            pools=pools,
        )

    def iter_sequential(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        include_priv: bool = True,
        include_options: bool = True,
        pools: str = "current",
        strided: bool = False,
        max_samples: int | None = None,
    ) -> Iterator[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray]]]:
        """Deterministic sequential (or all-shard strided when `strided=True`) pass."""
        if strided:
            yield from self.iter_strided(
                batch_size,
                max_samples=max_samples,
                device=device,
                include_priv=include_priv,
                include_options=include_options,
                pools=pools,
            )
            return
        entries = self._cur_index if pools == "current" else (self._cur_index + self._prev_index)
        for shard_path, valid_idx in entries:
            rdr = self._get_reader(shard_path)
            for s in range(0, len(valid_idx), int(batch_size)):
                chunk = valid_idx[s : s + int(batch_size)]
                yield rdr.read_batch(
                    chunk, device=device, include_priv=include_priv, include_options=include_options
                )


def nest_v21_slab_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Convert a flat `v21` shard batch (`fp16_slab`, `int_u8_slab`, `int_i16_slab`,
    optional `opt_fp16`/`opt_i16_slab`/`opt_u8_slab`, optional segregated `priv_sets`/`priv_fp16_slab`)
    into the nested 3-slab dict consumed natively by `Arkos22ESNet`.

    Leaves `v20` batches and already-nested `v21` dicts untouched. NEVER fabricates `priv_slab`
    when `priv_*` keys are absent (preserves `v_obs_priv_leak === 0.0`).
    """
    if "fp16_slab" not in batch or isinstance(batch.get("int_slab"), dict):
        return batch
    if "int_u8_slab" not in batch or "int_i16_slab" not in batch:
        return batch
    out: dict[str, Any] = {
        "encoder_version": 21,
        "fp16_slab": batch["fp16_slab"],
        "int_slab": {
            "u8_slab": batch["int_u8_slab"],
            "i16_slab": batch["int_i16_slab"],
        },
    }
    for k in ("counts", "owner", "context", "batch_size", "pack_len", "total_options", "score_center"):
        if k in batch:
            out[k] = batch[k]
    if "opt_fp16" in batch and "opt_i16_slab" in batch and "opt_u8_slab" in batch:
        out["opt_slab"] = {
            "fp16": batch["opt_fp16"],
            "i16_slab": batch["opt_i16_slab"],
            "u8_slab": batch["opt_u8_slab"],
            "counts": batch["counts"],
            "owner": batch["owner"],
        }
    if "priv_sets" in batch and "priv_fp16_slab" in batch:
        out["priv_slab"] = {
            "priv_sets": batch["priv_sets"],
            "priv_fp16_slab": batch["priv_fp16_slab"],
        }
    return out
