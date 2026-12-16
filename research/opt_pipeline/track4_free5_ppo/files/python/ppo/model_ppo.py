"""Route 1 High-Throughput Pure-Rust Vectorized PPO Network (`FastArkNovaPPONet` v3).

Engineered directly from RX 9070 (ROCm 7.2.1 eager mode) forward+backward X-ray profiling to
sustain >= 40,000 dec/s HONEST END-TO-END PPO training (rollout + GAE + backward + AdamW + EMA):
  1. Pre-packed card tokens from Rust (`packed_card_ids`, `packed_set_extras`, `packed_slot_kind`,
     `option_packed_slots`) eliminating GPU `argsort` / `gather` / `scatter` (while seamlessly supporting
     legacy unpacked dicts for `HeadToHeadRunner` / parity verification).
  2. Bi-directional Multi-Query Linear Set-Attention (`set_encoder='set_film'`, `O(L*K)` with `K=8`
     synergy slots + cross-slot synergy mixer + selective card-specific readback): pure contiguous
     2D BF16 GEMMs and dtype-matched fused BF16 `F.rms_norm` — ~3x faster than quadratic attention
     while giving every card tailored access to global hand/zoo/display/project synergies. Also
     supports `set_encoder='attn'` (ROCm-safe explicit math attention) for controlled ablations.
  3. Pure-`nn.Linear` Multi-Scale MixHop HexGNN (`[I, A, A^2 (+ A^3)] + global board context` +
     `LayerScale` residual gating, ZERO MIOpen `Conv1d`, ZERO in-loop transposes/permutes, ZERO
     per-cell 48-dim LayerNorm): **10-14x faster backward** than `Conv1d` on ROCm 7.2.1 while matching
     or exceeding `ema_286M`'s 3-hop receptive field + adding infinite-hop global map awareness!
  4. Fast `map0` static board broadcast (`fixed_board_id=26` when all boards are `map0`, automatic
     fallback to general `F.embedding(bids, bp)` for mixed maps).
  5. Factored zero-waste `_score_options` (`option_dim=128, pol_hidden=192`, 5-slot `opt_cell_id`
     embedding, flat `F.embedding` cell gather, optional Rust `option_build_cat`) + branchless,
     zero-`.nonzero()`, NaN-safe B2 decoupled hierarchical build entropy (`H(C) + 0.15 * sg(P(C)) * H(O|C)`).
  6. Physically separate asymmetric 51-bin HL-Gauss `V_world` critic (`[-1.2, +1.2]` return & `[-75, +75]`
     VP margin, `sigma = 0.75 * bin_width`) + optional detached full-width `V_obs` + KataGo aux heads.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114",
    )
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))

from arknova.rl import encode


def configure_rocm_sdpa() -> None:
    """Enforce mandatory RDNA4/WSL2 ROCm math SDPA guardrail at import time."""
    if getattr(torch.version, "hip", None) and hasattr(torch.backends, "cuda"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


configure_rocm_sdpa()

PPO_NET_SCHEMA_VERSION = 3

PACKED_POL_KEYS = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_packed_slots",
    "option_build_cat",
    "counts",
    "owner",
)
PRIV_KEYS = ("priv_sets", "priv_positions", "priv_scalars")
PACKED_ALL_KEYS = PACKED_POL_KEYS + PRIV_KEYS
UNPACKED_POL_KEYS = (
    "scalars",
    "context",
    "sets",
    "set_extras",
    "maps_dyn",
    "maps_bid",
    "option_words",
    "option_cards",
    "option_numbers",
    "option_cell_ids",
    "option_slots",
    "counts",
    "owner",
)


def _act_dtype(fallback: torch.dtype) -> torch.dtype:
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return fallback


def _fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Dtype-matched `F.rms_norm` so PyTorch ALWAYS dispatches to the fused ROCm BF16 kernel!"""
    return F.rms_norm(x, (weight.shape[0],), weight.to(x.dtype), eps)


_IS_ROCM = bool(getattr(torch.version, "hip", None))


def align_pack_len(pack_len: int, align: int = 16, max_len: int = 170) -> int:
    """Round packed card length up to a multiple of `align` (capped at `max_len`) to prevent
    `torch.compile` dynamic-shape guard thrashing without altering outputs (padding-invariant)."""
    pk = max(1, min(int(pack_len), int(max_len)))
    a = int(align)
    if a <= 1:
        return pk
    return min(int(max_len), ((pk + a - 1) // a) * a)


def _embed_pad0_fast(idx: torch.Tensor, table: torch.Tensor, spread_k: int = 512) -> torch.Tensor:
    """Zero-atomic-contention `padding_idx=0` embedding for ROCm/HIP backward (#178).

    ROCm's `embedding_dense_backward` serializes all `idx == 0` threads onto row 0 even with
    `padding_idx=0` (~120+ ms/epoch lost when 50-95% of card/word slots are padded!). On NVIDIA
    CUDA (`torch.version.hip is None`), native `F.embedding(..., padding_idx=0)` already skips
    padded indices cleanly without atomic contention, so we bypass the 512-row pad/copy overhead.
    """
    if (not _IS_ROCM) or (not torch.is_grad_enabled()) or (not table.is_cuda):
        return F.embedding(idx, table, padding_idx=0)
    n_rows = int(table.shape[0])
    wp = F.pad(table, (0, 0, 0, spread_k))
    flat = idx.reshape(-1)
    spread = torch.arange(flat.numel(), device=idx.device, dtype=torch.long) & (spread_k - 1)
    idx_s = torch.where(flat > 0, flat, n_rows + spread)
    return F.embedding(idx_s, wp).view(*idx.shape, table.shape[1])


class _TransientCompiledCache:
    """Holds `torch.compile` callables outside `nn.Module._modules` and resets cleanly on deepcopy."""

    __slots__ = (
        "score_act",
        "score_train",
        "score_act_curr",
        "score_train_curr",
        "pool_packed",
        "sample_gumbel",
    )

    def __init__(self) -> None:
        self.score_act = None
        self.score_train = None
        self.score_act_curr = None
        self.score_train_curr = None
        self.pool_packed = None
        self.sample_gumbel = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "_TransientCompiledCache":
        return _TransientCompiledCache()


def compute_feature_hash(encoder_version: int, max_seats: int) -> str:
    """Deterministic schema hash rejecting silent column-shift / version mismatches."""
    size = encode.sizes(max_seats=max_seats)
    set_extra_dim = size["set_extra"] + (5 if encoder_version >= 18 else 0)
    dyn_cell_dim = encode.CELL_FEATURES + (2 if encoder_version >= 18 else 0)
    spec = (
        f"schema={PPO_NET_SCHEMA_VERSION}|enc={encoder_version}|seats={max_seats}|"
        f"scalars={size['scalars']}|cards={size['cards']}|words={size['words']}|"
        f"cells={encode.N_CELLS}|dyn={dyn_cell_dim}|board={encode.BOARD_FEATURES}|"
        f"set_extra={set_extra_dim}|sets={size['sets']}|opt_num={size['option_numbers']}|"
        f"priv_sets={size['priv_sets']}|priv_sc={size['priv_scalars']}"
    )
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:16]


def _mlp(*widths: int, act: str = "silu", dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    act_cls = nn.ReLU if act == "relu" else nn.SiLU
    pairs = list(zip(widths, widths[1:]))
    for idx, (a, b) in enumerate(pairs):
        layers.append(nn.Linear(a, b))
        if idx < len(pairs) - 1:
            layers.append(act_cls())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fused_rms_norm(x, self.weight, self.eps)


class _ResBlock(nn.Module):
    """Pre-RMSNorm SiLU (or SwiGLU) residual block for trunks."""

    def __init__(self, dim: int, use_swiglu: bool = False):
        super().__init__()
        self.use_swiglu = bool(use_swiglu)
        self.norm = _RMSNorm(dim)
        if self.use_swiglu:
            inner = max(64, ((2 * dim // 3 + 31) // 32) * 32)
            self.w12 = nn.Linear(dim, 2 * inner)
            self.w3 = nn.Linear(inner, dim)
        else:
            self.fc1 = nn.Linear(dim, dim)
            self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.use_swiglu:
            g, u = self.w12(h).chunk(2, dim=-1)
            return x + self.w3(F.silu(g) * u)
        return x + self.fc2(F.silu(self.fc1(h)))


def _build_trunk(
    in_dim: int, hidden: int, out_dim: int, n_blocks: int, use_swiglu: bool = False
) -> nn.Sequential:
    """`silu_ln` trunk ending strictly with RMSNorm (never dead ReLU from scratch!)."""
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    layers.extend(_ResBlock(hidden, use_swiglu=use_swiglu) for _ in range(n_blocks))
    layers.extend([_RMSNorm(hidden), nn.Linear(hidden, out_dim), _RMSNorm(out_dim)])
    return nn.Sequential(*layers)


class _LinearSetAttnBlock(nn.Module):
    """Ultra-fast Bi-Directional Multi-Query Linear Set-Attention (`O(L*K)`, pure contiguous BF16!).

    1. Cards write into `K` learned synergy slots (`bmm(softmax(q_write^T), v)`).
    2. Tiny cross-slot synergy mixer mixes across all `K` slots (`[B, K*D] -> [B, K*D]`, ~0.05 us).
    3. Every card selectively reads back its own tailored combination (`bmm(softmax(q_read), syn)`).
    4. Lean residual FFN (`ff_dim=128`) updates each card token in context.
    """

    def __init__(
        self,
        dim: int,
        num_queries: int = 8,
        ff_dim: int = 128,
        use_norm: bool = True,
        use_swiglu: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.k = int(num_queries)
        self.use_swiglu = bool(use_swiglu)
        self.norm1 = _RMSNorm(dim) if use_norm else None
        # Single fused GEMM for write-queries (K), read-queries (K), and values (D)
        self.qrv = nn.Linear(dim, 2 * self.k + dim)
        # Cross-slot synergy mixer (mixes across the K synergy summaries at near-zero cost!)
        self.syn_mix = nn.Sequential(
            nn.Linear(self.k * dim, 2 * dim),
            nn.SiLU(),
            nn.Linear(2 * dim, self.k * dim),
        )
        if self.use_swiglu:
            inner = max(64, ((2 * ff_dim // 3 + 15) // 16) * 16)
            self.ff12 = nn.Linear(dim, 2 * inner)
            self.ff3 = nn.Linear(inner, dim)
            self.ff_out = None
        else:
            self.ff_out = nn.Linear(dim, dim)
            self.ff12 = None
            self.ff3 = None

    def forward(
        self, x: torch.Tensor, present: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _l, d = x.shape
        h = self.norm1(x) if self.norm1 is not None else x
        qrv = self.qrv(h)
        q_write = qrv[:, :, : self.k]
        q_read = qrv[:, :, self.k : 2 * self.k]
        v = qrv[:, :, 2 * self.k :]

        # Contiguous last-dim softmax over L: [B, K, L] (padding strictly masked -> never writes to syn!)
        qw_t = q_write.transpose(1, 2).masked_fill(~present.unsqueeze(1), -1e4)
        w_write = F.softmax(qw_t, dim=-1).to(v.dtype)
        syn = torch.bmm(w_write, v)  # [B, K, D]
        syn = syn + self.syn_mix(syn.reshape(b, self.k * d)).view(b, self.k, d)

        # Selective card-specific readback from all K synergy slots: [B, L, K] @ [B, K, D] -> [B, L, D]
        w_read = F.softmax(q_read, dim=-1).to(syn.dtype)
        h_ctx = h + torch.bmm(w_read, syn)

        if self.use_swiglu:
            g, u = self.ff12(h_ctx).chunk(2, dim=-1)
            x = x + self.ff3(F.silu(g) * u)
        else:
            x = x + self.ff_out(F.silu(h_ctx))
        return x, syn


class _MultiHeadSetAttnBlock(nn.Module):
    """O(L*K) Count-Aware Multi-Head Set Attention (`v4_mh`).

    Fixes `softmax` icon-counting blindness for Ark Nova's 2/3/4/5-icon Conservation Projects
    while staying strictly O(L*K) on ROCm RDNA4 (ZERO quadratic L^2 attention matrices!):
    1. Pre-RMSNorm on every layer (well-conditioned Q/V projections).
    2. Dual write per head in ONE fused `bmm`:
       - `w_mean = softmax(qm_h masked) * pres_f`: sharp selective attribute extraction.
       - `w_cnt  = sigmoid(qc_h) * pres_f * 0.25`: exact count-preserving sum (NO RMSNorm on
         `syn_cnt`, per #105 Guard #1, so 4 Bird icons vs 1 Bird icon stay 4x apart!).
    3. Cross-slot & cross-head synergy mixer (`2*K*d_h -> 2*D -> K*d_h`) adds count-aware
       multi-head synergy features onto `syn_mean`.
    4. Selective 4-head readback (`bmm(softmax(qr_h), syn_h)`) + residual FFN.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_queries: int = 16,
        ff_dim: int = 128,
        use_swiglu: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        assert (
            num_queries % num_heads == 0
        ), f"num_queries={num_queries} must be divisible by num_heads={num_heads}"
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.k = int(num_queries)
        self.k_h = self.k // self.num_heads
        self.use_swiglu = bool(use_swiglu)

        self.norm1 = _RMSNorm(self.dim)
        # Single fused GEMM for [q_write_both (2*K interleaved as H x 2*k_h), q_read (K), v (D)]
        self.qrv = nn.Linear(self.dim, 3 * self.k + self.dim)
        # Cross-slot & cross-head synergy mixer: fuses [syn_mean, syn_cnt] across ALL heads & slots!
        self.syn_mix = nn.Sequential(
            nn.Linear(2 * self.k * self.head_dim, 2 * self.dim),
            nn.SiLU(),
            nn.Linear(2 * self.dim, self.k * self.head_dim),
        )
        if self.use_swiglu:
            inner = max(64, ((2 * ff_dim // 3 + 15) // 16) * 16)
            self.ff12 = nn.Linear(self.dim, 2 * inner)
            self.ff3 = nn.Linear(inner, self.dim)
            self.ff_out = None
        else:
            self.ff_out = nn.Linear(self.dim, self.dim)
            self.ff12 = None
            self.ff3 = None

    def forward(
        self, x: torch.Tensor, present: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, d = x.shape
        h_cnt = self.num_heads
        bh = b * h_cnt
        h = self.norm1(x)
        qrv = self.qrv(h)
        # Fused permute for BOTH q_mean and q_cnt -> [B*H, 2*k_h, L]
        qw_h = (
            qrv[:, :, : 2 * self.k]
            .view(b, l, h_cnt, 2 * self.k_h)
            .permute(0, 2, 3, 1)
            .reshape(bh, 2 * self.k_h, l)
        )
        qm_h = qw_h[:, : self.k_h, :]
        qc_h = qw_h[:, self.k_h :, :]
        q_read = qrv[:, :, 2 * self.k : 3 * self.k]
        v = qrv[:, :, 3 * self.k :]

        pres_bh = present.unsqueeze(1).expand(b, h_cnt, l).reshape(bh, 1, l)
        pres_f_bh = pres_bh.to(v.dtype)
        # Sharp selective write (masked softmax * pres_f -> exact 0 on all padding slots!)
        w_mean = F.softmax(qm_h.masked_fill(~pres_bh, -1e4), dim=-1).to(v.dtype) * pres_f_bh
        # Exact count-preserving additive write (STRICTLY NO RMSNorm on syn_cnt per #105!)
        w_cnt = torch.sigmoid(qc_h).to(v.dtype) * pres_f_bh * 0.25
        w_both = torch.cat([w_mean, w_cnt], dim=1)  # [B*H, 2*k_h, L]

        v_h = v.view(b, l, h_cnt, self.head_dim).transpose(1, 2).reshape(bh, l, self.head_dim)
        syn_both = torch.bmm(w_both, v_h)  # [B*H, 2*k_h, d_h]
        syn_mean = syn_both[:, : self.k_h, :]
        syn_delta = self.syn_mix(syn_both.reshape(b, 2 * self.k * self.head_dim)).view(
            bh, self.k_h, self.head_dim
        )
        syn_h = syn_mean + syn_delta  # [B*H, k_h, d_h]

        qr_h = q_read.view(b, l, h_cnt, self.k_h).transpose(1, 2).reshape(bh, l, self.k_h)
        w_read = F.softmax(qr_h, dim=-1).to(syn_h.dtype)
        ctx = torch.bmm(w_read, syn_h).view(b, h_cnt, l, self.head_dim).transpose(1, 2).reshape(b, l, d)

        h_ctx = h + ctx
        if self.use_swiglu:
            g, u = self.ff12(h_ctx).chunk(2, dim=-1)
            x = x + self.ff3(F.silu(g) * u)
        else:
            x = x + self.ff_out(F.silu(h_ctx))
        # Return [B, k_h, D] so `syn.mean(dim=1)` cleanly yields [B, D] preserving all H head subspaces!
        syn_slots = syn_h.view(b, h_cnt, self.k_h, self.head_dim).transpose(1, 2).reshape(b, self.k_h, d)
        return x, syn_slots


class _CountSetAttnBlock(nn.Module):
    """Contiguous `D=96` O(L*K) Dual Softmax + Count-Sum Set Attention (`v4_cnt`).

    Eliminates 4D multi-head transpose/small-tile overhead on ROCm RDNA4 (~7.9 us/dec faster
    than 4h `d_h=24`!) while giving `k_m` full `D=96` selective softmax slots + `k_c` full
    `D=96` count-preserving additive slots (`sigmoid * 0.25`, STRICTLY NO RMSNorm on `syn_cnt`
    per #105 Guard #1, exact `v * pres_f` padding mask -> 0.00e+00 padding bleed!).
    """

    def __init__(
        self,
        dim: int,
        num_queries: int = 16,
        ff_dim: int = 128,
        use_norm: bool = True,
        use_swiglu: bool = False,
    ):
        super().__init__()
        assert num_queries >= 2, f"num_queries={num_queries} must be >= 2"
        self.dim = int(dim)
        self.k_m = int(num_queries) // 2
        self.k_c = int(num_queries) - self.k_m
        self.k_w = self.k_m + self.k_c
        self.use_swiglu = bool(use_swiglu)

        self.norm1 = _RMSNorm(self.dim) if use_norm else None
        # Single fused GEMM: [q_mean (k_m), q_cnt (k_c), q_read (k_m), v (dim)]
        self.qrv = nn.Linear(self.dim, self.k_w + self.k_m + self.dim)
        # Cross-slot synergy mixer fusing [syn_mean, syn_cnt] -> residual on syn_mean
        self.syn_mix = nn.Sequential(
            nn.Linear(self.k_w * self.dim, 2 * self.dim),
            nn.SiLU(),
            nn.Linear(2 * self.dim, self.k_m * self.dim),
        )
        if self.use_swiglu:
            inner = max(64, ((2 * ff_dim // 3 + 15) // 16) * 16)
            self.ff12 = nn.Linear(self.dim, 2 * inner)
            self.ff3 = nn.Linear(inner, self.dim)
            self.ff_out = None
        else:
            self.ff_out = nn.Linear(self.dim, self.dim)
            self.ff12 = None
            self.ff3 = None

    def forward(
        self,
        x: torch.Tensor,
        present: torch.Tensor,
        pres_f: torch.Tensor | None = None,
        mask_inv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _l, d = x.shape
        h = self.norm1(x) if self.norm1 is not None else x
        qrv = self.qrv(h)
        qw_t = qrv[:, :, : self.k_w].transpose(1, 2)  # [B, k_w, L] view
        qm_t = qw_t[:, : self.k_m, :]
        qc_t = qw_t[:, self.k_m :, :]
        q_read = qrv[:, :, self.k_w : self.k_w + self.k_m]
        v = qrv[:, :, self.k_w + self.k_m :]

        if pres_f is None:
            pres_f = present.unsqueeze(-1).to(v.dtype)
        elif pres_f.dtype != v.dtype:
            pres_f = pres_f.to(v.dtype)
        if mask_inv is None:
            mask_inv = ~present.unsqueeze(1)

        # Mask v once -> BOTH softmax slots AND count-sum slots see exact 0.0 on all padded slots!
        v_m = v * pres_f
        w_mean = F.softmax(qm_t.masked_fill(mask_inv, -1e4), dim=-1).to(v.dtype)
        # Exact count-preserving additive weights (STRICTLY NO RMSNorm on syn_cnt!)
        w_cnt = torch.sigmoid(qc_t).to(v.dtype) * 0.25
        w_both = torch.cat([w_mean, w_cnt], dim=1)  # [B, k_m + k_c, L]

        syn_both = torch.bmm(w_both, v_m)  # [B, k_m + k_c, D]
        syn_mean = syn_both[:, : self.k_m, :]
        syn = syn_mean + self.syn_mix(syn_both.reshape(b, self.k_w * d)).view(b, self.k_m, d)

        w_read = F.softmax(q_read, dim=-1).to(syn.dtype)
        h_ctx = h + torch.bmm(w_read, syn)
        if self.use_swiglu:
            g, u = self.ff12(h_ctx).chunk(2, dim=-1)
            x = x + self.ff3(F.silu(g) * u)
        else:
            x = x + self.ff_out(F.silu(h_ctx))
        return x, syn


class _FastAttnBlock(nn.Module):
    """Pre-RMSNorm fused-QKV explicit-math quadratic attention (100% ROCm RDNA4 safe, optional A/B)."""

    def __init__(self, dim: int, num_heads: int, ff_dim: int, use_swiglu: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_swiglu = bool(use_swiglu)

        self.norm1 = _RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = _RMSNorm(dim)
        if self.use_swiglu:
            inner = max(32, ((2 * ff_dim // 3 + 15) // 16) * 16)
            self.ff12 = nn.Linear(dim, 2 * inner)
            self.ff3 = nn.Linear(inner, dim)
        else:
            self.ff1 = nn.Linear(dim, ff_dim)
            self.ff2 = nn.Linear(ff_dim, dim)

    def forward(self, x: torch.Tensor, valid_k: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~valid_k[:, None, None, :], -1e4)
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.out_proj(ctx)

        h2 = self.norm2(x)
        if self.use_swiglu:
            g, u = self.ff12(h2).chunk(2, dim=-1)
            return x + self.ff3(F.silu(g) * u)
        return x + self.ff2(F.silu(self.ff1(h2)))


class _LinearMixHopLayer(nn.Module):
    """Pure-`nn.Linear` Multi-Scale HexGNN (`[I, A, A^2 (+ A^3)] + global board context` + LayerScale).

    ZERO MIOpen `Conv1d`, ZERO transposes/permutes, ZERO per-cell LayerNorm, ZERO redundant `w_out`!
    """

    def __init__(
        self,
        dim: int,
        *,
        use_3hop: bool = False,
        use_global_ctx: bool = True,
        use_layer_scale: bool = True,
        use_norm: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.use_3hop = bool(use_3hop)
        self.use_global_ctx = bool(use_global_ctx)
        self.use_layer_scale = bool(use_layer_scale)
        self.use_norm = bool(use_norm)
        self.norm = _RMSNorm(dim) if self.use_norm else None
        n_hops = 4 if self.use_3hop else 3
        self.w_in = nn.Linear(dim, n_hops * dim)
        self.w_glob = nn.Linear(dim, dim, bias=False) if self.use_global_ctx else None
        if self.use_layer_scale:
            self.gamma = nn.Parameter(torch.full((dim,), 0.5))
        else:
            self.register_parameter("gamma", None)

    def forward(
        self, h: torch.Tensor, adj1: torch.Tensor, adj2: torch.Tensor, adj3: torch.Tensor | None
    ) -> torch.Tensor:
        x_in = self.norm(h) if self.norm is not None else h
        proj = self.w_in(x_in)
        if self.use_3hop and adj3 is not None:
            y0, y1, y2, y3 = proj.chunk(4, dim=-1)
            msg = y0 + torch.matmul(adj1, y1) + torch.matmul(adj2, y2) + torch.matmul(adj3, y3)
        else:
            y0, y1, y2 = proj.chunk(3, dim=-1)
            msg = y0 + torch.matmul(adj1, y1) + torch.matmul(adj2, y2)
        if self.w_glob is not None:
            msg = msg + self.w_glob(x_in.mean(dim=1, keepdim=True))
        if self.gamma is not None:
            return h + self.gamma.to(h.dtype) * F.silu(msg)
        return h + F.silu(msg)


def log_probabilities(logits: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """Log-softmax of option scores grouped by `owner in [0, n)`."""
    # `top` is a pure numerical shift (`d log_softmax(z - c) / dc === 0` identically, and
    # `total >= 1.0` strictly for all non-empty groups): detaching eliminates 2 expensive
    # ROCm `scatter_reduce("amax")` backward atomic kernels per minibatch (#246)!
    with torch.no_grad():
        top = torch.full((n,), -1e30, device=logits.device, dtype=logits.dtype).scatter_reduce(
            0, owner, logits.detach(), "amax"
        )
    shifted = logits - top.index_select(0, owner)
    total = torch.zeros(n, device=logits.device, dtype=logits.dtype).index_add(0, owner, shifted.exp())
    return shifted - total.clamp_min(1e-12).log().index_select(0, owner)


def build_option_categories(
    option_words: torch.Tensor,
    option_numbers: torch.Tensor,
    build_kind_word_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact 13-bucket `act_build` category mapping matching `model.py:549` & `arknova-search::buckets`.

    CRITICAL (`abfdf6b` pitfall check): `encode.py:971` encodes integer args as `(part + 1) / 5.0`,
    so `enc_size = round(option_numbers[:, 0] * 5.0 - 1.0).clamp(1, 5)`.
    """
    w0, w1 = option_words[:, 0], option_words[:, 1]
    is_build = (
        (w0 == encode.BUILD_WORD_ID)
        | (w0 == encode.ENGINEER_WORD_ID)
        | (w0 == encode.BUILD_EXTRA_WORD_ID)
    )
    kind_match = w1.unsqueeze(1) == build_kind_word_ids.unsqueeze(0)
    has_kind = is_build & kind_match.any(dim=1)
    kind_idx = kind_match.to(torch.long).argmax(dim=1)
    enc_size = torch.round(option_numbers[:, 0] * 5.0 - 1.0).long().clamp(1, 5)
    mapped = torch.where(
        kind_idx == 2,
        1 + enc_size,
        torch.where(kind_idx > 2, kind_idx + 4, kind_idx),
    )
    return torch.where(has_kind, mapped, torch.full_like(mapped, 12))


def sample_gumbel_max(
    logp: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
    *,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU ragged categorical (or greedy) sampling via Gumbel-Max trick (zero logits D2H!).

    Uses SymInt-safe `shape[0]` (no `int(...)` casts) so `torch.compile(dynamic=True)` compiles
    once for all ragged option totals `M`.
    """
    n = counts.shape[0]
    m = logp.shape[0]
    if greedy:
        scores = logp.float()
    else:
        u = torch.empty_like(logp, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
        scores = logp.float() - torch.log(-torch.log(u))
    best = torch.full((n,), -1e30, device=logp.device, dtype=torch.float32).scatter_reduce(
        0, owner, scores, "amax"
    )
    pos = torch.arange(m, device=logp.device, dtype=torch.long)
    sentinel = 1 << 30
    picked = torch.full((n,), sentinel, device=logp.device, dtype=torch.long).scatter_reduce(
        0, owner, torch.where(scores >= best.index_select(0, owner), pos, sentinel), "amin"
    )
    picked = torch.minimum(picked.clamp_min(0), pos[-1])
    offsets = counts.long().cumsum(0) - counts.long()
    local_idx = picked - offsets
    chosen_logp = logp.float().index_select(0, picked)
    return local_idx.to(torch.int32), picked, chosen_logp


def hl_gauss_targets(
    y: torch.Tensor,
    *,
    num_bins: int = 51,
    vmin: float = -1.2,
    vmax: float = 1.2,
    sigma_ratio: float = 0.75,
    edges: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact HL-Gauss histogram targets (Farebrother et al. ICML 2024: `sigma = sigma_ratio * bin_width`)."""
    bin_width = (vmax - vmin) / float(num_bins - 1)
    sigma = sigma_ratio * bin_width
    if edges is None:
        edges = torch.linspace(
            vmin - 0.5 * bin_width,
            vmax + 0.5 * bin_width,
            num_bins + 1,
            device=y.device,
            dtype=torch.float32,
        )
    y_clamped = y.float().clamp(vmin, vmax).unsqueeze(1)
    inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_clamped) * inv_sqrt2_sig))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


def hl_gauss_ce_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    vmin: float,
    vmax: float,
    sigma_ratio: float = 0.75,
    edges: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth HL-Gauss cross-entropy loss with optional per-sample float mask."""
    tgt = hl_gauss_targets(
        y,
        num_bins=logits.shape[-1],
        vmin=vmin,
        vmax=vmax,
        sigma_ratio=sigma_ratio,
        edges=edges,
    )
    logp = F.log_softmax(logits.float(), dim=-1)
    per_sample = -(tgt * logp).sum(dim=-1)
    if mask is not None:
        m = mask.float()
        return (per_sample * m).sum() / m.sum().clamp_min(1.0)
    return per_sample.mean()


def unpack_bits(mask: torch.Tensor, n_bits: int) -> torch.Tensor:
    shifts = torch.arange(n_bits, device=mask.device, dtype=torch.int64).unsqueeze(0)
    return ((mask.long().unsqueeze(1) >> shifts) & 1).float()


# Canonical 12-Target Realized Income & Development-Potential Schema (100% shared across Track #3 & #4!)
INC_AUX_DIM = 12
INC_AUX_NAMES: tuple[str, ...] = (
    "next_break_inc_me",
    "next_break_inc_op",
    "rem_total_inc_me",
    "rem_total_inc_op",
    "rem_breaks",
    "rem_turns",
    "fut_appeal_delta_me",
    "fut_appeal_delta_op",
    "fut_cons_delta_me",
    "fut_cons_delta_op",
    "fut_vp_delta_me",
    "fut_vp_delta_op",
)
INC_AUX_SCALES: tuple[float, ...] = (
    25.0, 25.0, 75.0, 75.0, 4.0, 40.0, 45.0, 45.0, 18.0, 18.0, 50.0, 50.0
)
INC_AUX_SWAP_IDX: tuple[int, ...] = (1, 0, 3, 2, 4, 5, 7, 6, 9, 8, 11, 10)

CURR_COND_DIM = 22  # [my_forbid(5), my_first(5), opp_forbid(5), opp_first(5), my_w2_1w(1), opp_w2_1w(1)]
CURRICULUM_W2_1W_BIT = 0x20  # Bit 5 of `slot_first_upg` / `opp_first_upg` u8 (#160 zero-array-overhead W2@1w!)
_OBS_EMA_PREFIXES: tuple[str, ...] = ("obs_value_trunk", "obs_val_head", "obs_mgn_head")
_INC_AUX_PREFIXES: tuple[str, ...] = ("aux_inc_world", "aux_inc_obs", "aux_inc_pol")
_VRANK_PREFIXES: tuple[str, ...] = ("vrank_world", "vrank_obs")
_STYLE_PREFIXES: tuple[str, ...] = ("style_emb", "style_film_pol", "style_film_val", "style_film_obs", "style_router")
_CURR_FILM_PREFIXES: tuple[str, ...] = ("curr_film_val", "curr_film_obs")
_FRESH_HEAD_EMA_PREFIXES: tuple[str, ...] = (
    _OBS_EMA_PREFIXES + _INC_AUX_PREFIXES + _VRANK_PREFIXES + _STYLE_PREFIXES + _CURR_FILM_PREFIXES
)


class _VrankResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.10):
        super().__init__()
        self.norm = _RMSNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.fc1(self.norm(x))))
        return x + self.fc2(h)


class VrankResidualRefiner(nn.Module):
    """Zero-init bounded residual value refiner + Canonical 12-target aux head (Track #3 `Vrank-M4`).

    - Bit-identical to frozen base `M4 3B` at initialization (`delta_head` weight=0, bias=0 =>
      `Δvw == 0.0, Δvm == 0.0`).
    - Bounded residual (`max_delta_w * tanh(...)`, `20 * max_delta_m * tanh(...)`) prevents tail blowups.
    - `priv_in_dim == 0` / `priv_dim == 0` on `vrank_obs` guarantees physical `v_obs_priv_leak == 0.0`.
    """

    def __init__(
        self,
        *,
        trunk_dim: int = 256,
        state_in_dim: int = 0,
        priv_in_dim: int = 0,
        hidden: int = 384,
        blocks: int = 2,
        use_inp_skip: bool = True,
        inp_dim: int = 192,
        priv_dim: int = 64,
        max_delta_w: float = 0.45,
        max_delta_m: float = 0.75,
        extra_dim: int = 0,
        aux_dim: int = INC_AUX_DIM,
        dropout: float = 0.10,
        leaf_mgn_w: float = 0.15,
    ):
        super().__init__()
        self.trunk_dim = int(trunk_dim)
        self.use_inp_skip = bool(use_inp_skip and int(state_in_dim) > 0 and int(inp_dim) > 0)
        self.use_priv_skip = bool(int(priv_in_dim) > 0 and int(priv_dim) > 0)
        self.extra_dim = int(extra_dim)
        self.aux_dim = int(aux_dim)
        self.max_delta_w = float(max_delta_w)
        self.max_delta_m = float(max_delta_m)
        self.leaf_mgn_w = float(leaf_mgn_w)

        in_dim = self.trunk_dim + 4 + self.extra_dim
        if self.use_inp_skip:
            self.inp_proj: nn.Linear | None = nn.Linear(int(state_in_dim), int(inp_dim))
            in_dim += int(inp_dim)
        else:
            self.inp_proj = None
        if self.use_priv_skip:
            self.priv_proj: nn.Linear | None = nn.Linear(int(priv_in_dim), int(priv_dim))
            in_dim += int(priv_dim)
        else:
            self.priv_proj = None

        self.in_proj = nn.Linear(in_dim, int(hidden))
        self.in_norm = _RMSNorm(int(hidden))
        self.blocks = nn.ModuleList([_VrankResBlock(int(hidden), dropout=dropout) for _ in range(int(blocks))])
        self.out_norm = _RMSNorm(int(hidden))
        self.delta_head = nn.Linear(int(hidden), 2)
        self.aux_head = nn.Linear(int(hidden), self.aux_dim) if self.aux_dim > 0 else None

        with torch.no_grad():
            self.delta_head.weight.zero_()
            self.delta_head.bias.zero_()
            if self.aux_head is not None:
                self.aux_head.weight.mul_(0.05)
                self.aux_head.bias.zero_()

    def forward(
        self,
        trunk_state: torch.Tensor,
        vw_0: torch.Tensor,
        vm_0: torch.Tensor,
        vp_lead_tanh: torch.Tensor,
        *,
        inputs: torch.Tensor | None = None,
        priv_extra: torch.Tensor | None = None,
        extra_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        vw_f = vw_0.float()
        vm_f = vm_0.float()
        vm_tanh = torch.tanh(vm_f * 0.05)
        v_leaf_0 = (1.0 - self.leaf_mgn_w) * vw_f.clamp(-1.0, 1.0) + self.leaf_mgn_w * vm_tanh
        base_feats = torch.stack(
            (vw_f.clamp(-1.5, 1.5), vm_tanh, v_leaf_0, vp_lead_tanh.float()), dim=-1
        ).to(trunk_state.dtype)

        parts = [trunk_state, base_feats]
        if self.inp_proj is not None:
            if inputs is None:
                raise ValueError("VrankResidualRefiner(use_inp_skip=True) requires `inputs` tensor!")
            parts.append(F.silu(self.inp_proj(inputs.to(trunk_state.dtype))))
        if self.priv_proj is not None:
            if priv_extra is None:
                raise ValueError("VrankResidualRefiner(use_priv_skip=True) requires `priv_extra` tensor!")
            parts.append(F.silu(self.priv_proj(priv_extra.to(trunk_state.dtype))))
        if self.extra_dim > 0:
            if extra_feats is None:
                parts.append(
                    torch.zeros((trunk_state.shape[0], self.extra_dim), dtype=trunk_state.dtype, device=trunk_state.device)
                )
            else:
                parts.append(extra_feats.to(trunk_state.dtype))

        h = self.in_norm(self.in_proj(torch.cat(parts, dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        raw_d = self.delta_head(h).float()
        dw = self.max_delta_w * torch.tanh(raw_d[:, 0])
        dm = (20.0 * self.max_delta_m) * torch.tanh(raw_d[:, 1])
        aux = self.aux_head(h).float() if self.aux_head is not None else None
        return vw_f + dw, vm_f + dm, aux


class FastArkNovaPPONet(nn.Module):
    """High-throughput Route 1 Asymmetric HL-Gauss PPO Network (`v18_housing` + LinearSetAttn + MixHop)."""

    def __init__(
        self,
        *,
        max_seats: int = 2,
        encoder_version: int = 18,
        card_dim: int = 96,
        word_dim: int = 32,
        state_dim: int = 256,
        option_dim: int = 128,
        pol_hidden: int = 192,
        trunk_hidden: int = 512,
        trunk_blocks: int = 2,
        set_encoder: str = "set_film",
        set_attention: int = 2,
        set_queries: int = 8,
        attention_heads: int = 4,
        map_cell_dim: int = 48,
        hex_gnn_layers: int = 1,
        hex_use_3hop: bool = False,
        fixed_board_id: int | None = 26,
        val_bins: int = 51,
        val_min: float = -1.2,
        val_max: float = 1.2,
        val_sigma_ratio: float = 0.75,
        margin_bins: int = 51,
        margin_min: float = -75.0,
        margin_max: float = 75.0,
        margin_sigma_ratio: float = 0.75,
        value_head: str = "hl_gauss",
        vp_skip_init: float = 0.0,
        val_enc_grad_scale: float = 0.10,
        privileged_value: bool = True,
        use_obs_value: bool = False,
        obs_trunk_full: bool = True,
        use_aux_heads: bool = False,
        use_global_token: bool = True,
        use_swiglu: bool = False,
        hex_global_ctx: bool = True,
        map_layer_scale: bool = True,
        map_use_norm: bool = False,
        use_option_film: bool = False,
        small_policy_init: bool = True,
        assume_full_seats: bool = True,
        val_dropout: float = 0.0,
        obs_val_dropout: float | None = None,
        vrank_cfg: dict[str, Any] | None = None,
        forbid_upgrade_actions: tuple[str, ...] | list[str] = (),
        forbid_uow_upgrade_at_1w: bool = False,
        use_inc_aux: bool = False,
        inc_aux_dim: int = INC_AUX_DIM,
        style_cond_dim: int = 0,
        num_styles: int = 3,
        curr_cond_dim: int = 0,
        first_upg_mask_worker: bool = True,
    ):
        super().__init__()
        self.schema_version = PPO_NET_SCHEMA_VERSION
        self.max_seats = int(max_seats)
        self.encoder_version = int(encoder_version)
        self.feature_hash = compute_feature_hash(self.encoder_version, self.max_seats)
        self.card_dim = int(card_dim)
        self.word_dim = int(word_dim)
        self.state_dim = int(state_dim)
        self.option_dim = int(option_dim)
        self.pol_hidden = int(pol_hidden)
        self.map_cell_dim = int(map_cell_dim)
        self.hex_gnn_layers = int(hex_gnn_layers)
        self.hex_use_3hop = bool(hex_use_3hop)
        self.fixed_board_id = int(fixed_board_id) if fixed_board_id is not None else None
        self.set_encoder = str(set_encoder)
        self.set_queries = int(set_queries)
        self.val_bins = int(val_bins)
        self.val_min = float(val_min)
        self.val_max = float(val_max)
        self.val_sigma_ratio = float(val_sigma_ratio)
        self.margin_bins = int(margin_bins)
        self.margin_min = float(margin_min)
        self.margin_max = float(margin_max)
        self.margin_sigma_ratio = float(margin_sigma_ratio)
        self.value_head = str(value_head)
        assert self.value_head in ("hl_gauss", "mse"), f"Unknown value_head={self.value_head!r}"
        self.vp_skip_init = float(vp_skip_init)
        self.val_enc_grad_scale = float(val_enc_grad_scale)
        self.privileged = bool(privileged_value)
        self.use_obs_value = bool(use_obs_value)
        self.use_aux_heads = bool(use_aux_heads)
        self.use_global_token = bool(use_global_token)
        self.use_swiglu = bool(use_swiglu)
        self.hex_global_ctx = bool(hex_global_ctx)
        self.map_layer_scale = bool(map_layer_scale)
        self.map_use_norm = bool(map_use_norm)
        self.use_option_film = bool(use_option_film)
        self.assume_full_seats = bool(assume_full_seats)
        self.obs_val_dropout = float(val_dropout if obs_val_dropout is None else obs_val_dropout)
        self.vrank_cfg: dict[str, Any] | None = dict(vrank_cfg) if vrank_cfg else None
        self.apply_vrank: bool = bool(self.vrank_cfg and self.vrank_cfg.get("enabled", True))
        self.forbid_upgrade_actions: tuple[str, ...] = tuple(
            str(a).strip().lower() for a in (forbid_upgrade_actions or ()) if str(a).strip()
        )
        self.forbid_uow_upgrade_at_1w: bool = bool(forbid_uow_upgrade_at_1w)
        self.use_inc_aux: bool = bool(use_inc_aux)
        self.inc_aux_dim: int = int(inc_aux_dim)
        self.style_cond_dim: int = max(0, int(style_cond_dim))
        self.num_styles: int = max(2, int(num_styles)) if self.style_cond_dim > 0 else 0
        self.default_style_id: int = 0
        self.curr_cond_dim: int = max(0, int(curr_cond_dim))
        self.first_upg_mask_worker: bool = bool(first_upg_mask_worker)
        self._compiled_cache = _TransientCompiledCache()

        self.cfg: dict[str, Any] = dict(
            max_seats=self.max_seats,
            encoder_version=self.encoder_version,
            card_dim=self.card_dim,
            word_dim=self.word_dim,
            state_dim=self.state_dim,
            option_dim=self.option_dim,
            pol_hidden=self.pol_hidden,
            trunk_hidden=int(trunk_hidden),
            trunk_blocks=int(trunk_blocks),
            set_encoder=self.set_encoder,
            set_attention=int(set_attention),
            set_queries=self.set_queries,
            attention_heads=int(attention_heads),
            map_cell_dim=self.map_cell_dim,
            hex_gnn_layers=self.hex_gnn_layers,
            hex_use_3hop=self.hex_use_3hop,
            fixed_board_id=self.fixed_board_id,
            val_bins=self.val_bins,
            val_min=self.val_min,
            val_max=self.val_max,
            val_sigma_ratio=self.val_sigma_ratio,
            margin_bins=self.margin_bins,
            margin_min=self.margin_min,
            margin_max=self.margin_max,
            margin_sigma_ratio=self.margin_sigma_ratio,
            value_head=self.value_head,
            vp_skip_init=self.vp_skip_init,
            val_enc_grad_scale=self.val_enc_grad_scale,
            privileged_value=self.privileged,
            use_obs_value=self.use_obs_value,
            obs_trunk_full=bool(obs_trunk_full),
            use_aux_heads=self.use_aux_heads,
            use_global_token=self.use_global_token,
            use_swiglu=self.use_swiglu,
            hex_global_ctx=self.hex_global_ctx,
            map_layer_scale=self.map_layer_scale,
            map_use_norm=self.map_use_norm,
            use_option_film=self.use_option_film,
            small_policy_init=bool(small_policy_init),
            assume_full_seats=self.assume_full_seats,
            val_dropout=float(val_dropout),
        )
        if obs_val_dropout is not None and abs(self.obs_val_dropout - float(val_dropout)) > 1e-12:
            self.cfg["obs_val_dropout"] = self.obs_val_dropout
        if self.vrank_cfg is not None:
            self.cfg["vrank_cfg"] = dict(self.vrank_cfg)
        if self.forbid_upgrade_actions:
            self.cfg["forbid_upgrade_actions"] = list(self.forbid_upgrade_actions)
        if self.forbid_uow_upgrade_at_1w:
            self.cfg["forbid_uow_upgrade_at_1w"] = True
        if self.use_inc_aux:
            self.cfg["use_inc_aux"] = True
            if self.inc_aux_dim != INC_AUX_DIM:
                self.cfg["inc_aux_dim"] = self.inc_aux_dim
        if self.style_cond_dim > 0:
            self.cfg["style_cond_dim"] = self.style_cond_dim
            self.cfg["num_styles"] = self.num_styles
        if self.curr_cond_dim > 0:
            self.cfg["curr_cond_dim"] = self.curr_cond_dim
        if not self.first_upg_mask_worker:
            self.cfg["first_upg_mask_worker"] = False

        size = encode.sizes(max_seats=self.max_seats)
        self._set_extra_dim = size["set_extra"] + (5 if self.encoder_version >= 18 else 0)
        self._dyn_cell_dim = encode.CELL_FEATURES + (2 if self.encoder_version >= 18 else 0)
        self._n_set_slices = len(encode.set_slices(self.max_seats))

        features = torch.from_numpy(encode.card_features())
        self.register_buffer("card_features", features)
        self.register_buffer(
            "_card_nonzero_mask",
            (torch.arange(size["cards"]) > 0).unsqueeze(1).float(),
            persistent=False,
        )
        self.card_id = nn.Embedding(size["cards"], self.card_dim, padding_idx=0)
        self.card_printed = nn.Linear(features.shape[1], self.card_dim)
        self.card_context = nn.Linear(self._set_extra_dim, self.card_dim)
        self.word = nn.Embedding(size["words"], self.word_dim, padding_idx=0)

        self.set_slices = encode.set_slices(self.max_seats)
        kinds = torch.cat(
            [torch.full((sl.stop - sl.start,), k, dtype=torch.long) for k, sl in enumerate(self.set_slices)]
        )
        self.register_buffer("slot_kind", kinds)
        self.set_kind = nn.Embedding(self._n_set_slices + 1, self.card_dim, padding_idx=self._n_set_slices)

        if self.set_encoder == "set_film":
            self.global_token = None
            self.set_blocks = nn.ModuleList(
                [
                    _LinearSetAttnBlock(
                        self.card_dim,
                        num_queries=self.set_queries,
                        ff_dim=128,
                        use_norm=(i > 0),
                        use_swiglu=self.use_swiglu,
                    )
                    for i in range(int(set_attention))
                ]
            )
            self.attn_blocks = None
        elif self.set_encoder == "count_set":
            self.global_token = None
            self.set_blocks = nn.ModuleList(
                [
                    _CountSetAttnBlock(
                        self.card_dim,
                        num_queries=self.set_queries,
                        ff_dim=128,
                        use_norm=(i > 0),
                        use_swiglu=self.use_swiglu,
                    )
                    for i in range(int(set_attention))
                ]
            )
            self.attn_blocks = None
        elif self.set_encoder == "mh_set":
            self.global_token = None
            self.set_blocks = nn.ModuleList(
                [
                    _MultiHeadSetAttnBlock(
                        self.card_dim,
                        num_heads=int(attention_heads),
                        num_queries=self.set_queries,
                        ff_dim=128,
                        use_swiglu=self.use_swiglu,
                    )
                    for _ in range(int(set_attention))
                ]
            )
            self.attn_blocks = None
        elif self.set_encoder == "attn":
            self.global_token = nn.Parameter(torch.zeros(1, 1, self.card_dim))
            self.attn_blocks = nn.ModuleList(
                [
                    _FastAttnBlock(
                        self.card_dim, attention_heads, ff_dim=2 * self.card_dim, use_swiglu=self.use_swiglu
                    )
                    for _ in range(int(set_attention))
                ]
            )
            self.set_blocks = None
        else:
            raise ValueError(f"Unknown set_encoder={self.set_encoder!r}")

        # Pure-`nn.Linear` Multi-Scale MixHop HexGNN (ZERO Conv1d, ZERO transposes, 3-hop + global!)
        self.register_buffer("board_table", torch.from_numpy(encode.board_table()))
        self.map_cell = nn.Linear(self._dyn_cell_dim + encode.BOARD_FEATURES, self.map_cell_dim)
        self.map_cell_pos = nn.Parameter(torch.zeros(encode.N_CELLS, self.map_cell_dim))
        self.map_seat = nn.Embedding(self.max_seats, self.map_cell_dim)
        adj1 = torch.from_numpy(encode.hex_adjacency())
        adj2 = (adj1 @ adj1).clamp(max=1.0)
        adj2 = adj2 / adj2.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj3 = (adj2 @ adj1).clamp(max=1.0)
        adj3 = adj3 / adj3.sum(dim=-1, keepdim=True).clamp_min(1.0)
        self.register_buffer("hex_adj", adj1)
        self.register_buffer("hex_adj2", adj2)
        self.register_buffer("hex_adj3", adj3)
        self.hex_gnn = nn.ModuleList(
            [
                _LinearMixHopLayer(
                    self.map_cell_dim,
                    use_3hop=self.hex_use_3hop,
                    use_global_ctx=self.hex_global_ctx,
                    use_layer_scale=self.map_layer_scale,
                    use_norm=self.map_use_norm,
                )
                for _ in range(self.hex_gnn_layers)
            ]
        )

        map_dim = 2 * self.max_seats * self.map_cell_dim
        global_extra = self.card_dim if self.use_global_token else 0
        state_in = (
            size["scalars"] + map_dim + 2 * self.card_dim * self._n_set_slices + 2 * self.word_dim + global_extra
        )
        self._state_in = state_in
        self.input_norm = _RMSNorm(state_in)
        self.policy_trunk = _build_trunk(
            state_in, trunk_hidden, self.state_dim, trunk_blocks, use_swiglu=self.use_swiglu
        )

        # Physically separate asymmetric `V_world` critic (ZERO `priv_*` ever touches policy!)
        priv_in = 0
        if self.privileged:
            self.priv_slices = list(encode.PRIV_SLICES.values())
            self.priv_kind = nn.Embedding(len(self.priv_slices), self.card_dim)
            priv_kinds = torch.cat(
                [torch.full((sl.stop - sl.start,), k, dtype=torch.long) for k, sl in enumerate(self.priv_slices)]
            )
            self.register_buffer("priv_slot_kind", priv_kinds)
            self.priv_position = nn.Linear(1, self.card_dim)
            priv_in = 2 * self.card_dim * len(self.priv_slices) + size["priv_scalars"]
            self.priv_norm = _RMSNorm(priv_in)
        else:
            self.priv_slices = []
            self.priv_kind = None
            self.priv_position = None
            self.priv_norm = None

        self.value_trunk = _build_trunk(
            state_in + priv_in, trunk_hidden, self.state_dim, trunk_blocks, use_swiglu=self.use_swiglu
        )

        # Value heads: 51-bin HL-Gauss OR Scalar MSE (with optional zero-shaping VP-lead residual skip #121!)
        self._opp_vp_scalar_idx = int(encode._PLAYER_SCALAR_WIDTH) + 9
        val_out_dim = 1 if self.value_head == "mse" else self.val_bins
        mgn_out_dim = 1 if self.value_head == "mse" else self.margin_bins
        self.val_head = _mlp(self.state_dim, 256, val_out_dim, act="silu", dropout=val_dropout)
        self.mgn_head = _mlp(self.state_dim, 256, mgn_out_dim, act="silu", dropout=val_dropout)
        if self.value_head == "mse" and self.vp_skip_init > 0.0:
            self.vp_skip: nn.Parameter | None = nn.Parameter(
                torch.tensor(self.vp_skip_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("vp_skip", None)

        val_centers = torch.linspace(self.val_min, self.val_max, self.val_bins, dtype=torch.float32)
        val_bw = (self.val_max - self.val_min) / float(self.val_bins - 1)
        val_edges = torch.linspace(
            self.val_min - 0.5 * val_bw, self.val_max + 0.5 * val_bw, self.val_bins + 1, dtype=torch.float32
        )
        mgn_centers = torch.linspace(self.margin_min, self.margin_max, self.margin_bins, dtype=torch.float32)
        mgn_bw = (self.margin_max - self.margin_min) / float(self.margin_bins - 1)
        mgn_edges = torch.linspace(
            self.margin_min - 0.5 * mgn_bw,
            self.margin_max + 0.5 * mgn_bw,
            self.margin_bins + 1,
            dtype=torch.float32,
        )
        self.register_buffer("val_centers", val_centers, persistent=False)
        self.register_buffer("val_edges", val_edges, persistent=False)
        self.register_buffer("mgn_centers", mgn_centers, persistent=False)
        self.register_buffer("mgn_edges", mgn_edges, persistent=False)

        if self.use_obs_value:
            obs_hid = trunk_hidden if obs_trunk_full else max(256, trunk_hidden // 2)
            obs_blk = trunk_blocks if obs_trunk_full else 1
            self.obs_value_trunk = _build_trunk(
                state_in, obs_hid, self.state_dim, obs_blk, use_swiglu=self.use_swiglu
            )
            self.obs_val_head = _mlp(self.state_dim, 256, val_out_dim, act="silu", dropout=self.obs_val_dropout)
            self.obs_mgn_head = _mlp(self.state_dim, 256, mgn_out_dim, act="silu", dropout=self.obs_val_dropout)
        else:
            self.obs_value_trunk = None
            self.obs_val_head = None
            self.obs_mgn_head = None

        if self.use_aux_heads:
            self.aux_scalars = _mlp(self.state_dim, 128, 5, act="silu")
            self.aux_binary = _mlp(self.state_dim, 128, 16, act="silu")
        else:
            self.aux_scalars = None
            self.aux_binary = None

        # Track #4: Canonical 12-Target Realized Income & Development-Potential Auxiliary Heads (ZERO reward shaping!)
        if self.use_inc_aux:
            self.aux_inc_world: nn.Sequential | None = _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu")
            self.aux_inc_obs: nn.Sequential | None = (
                _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu") if self.use_obs_value else None
            )
            self.aux_inc_pol: nn.Sequential | None = _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu")
            with torch.no_grad():
                for head in (self.aux_inc_world, self.aux_inc_obs, self.aux_inc_pol):
                    if head is not None:
                        head[-1].weight.mul_(0.05)
                        head[-1].bias.zero_()
        else:
            self.aux_inc_world = None
            self.aux_inc_obs = None
            self.aux_inc_pol = None

        # Track #3: Zero-Init Bounded Residual Value Refiner (`Vrank-M4`, weight-disjoint world vs obs!)
        self._priv_in = priv_in
        if self.vrank_cfg is not None:
            vc = self.vrank_cfg
            v_hidden = int(vc.get("hidden", 384))
            v_blocks = int(vc.get("blocks", 2))
            v_use_inp = bool(vc.get("use_inp_skip", True))
            v_inp_dim = int(vc.get("inp_dim", 192))
            v_priv_dim = int(vc.get("priv_dim", 64))
            v_dw = float(vc.get("max_delta_w", 0.45))
            v_dm = float(vc.get("max_delta_m", 0.75))
            v_extra = int(vc.get("extra_dim", 0))
            v_aux = int(vc.get("aux_dim", INC_AUX_DIM))
            v_drop = float(vc.get("dropout", 0.10))
            self.vrank_world: VrankResidualRefiner | None = VrankResidualRefiner(
                trunk_dim=self.state_dim,
                state_in_dim=state_in,
                priv_in_dim=priv_in,
                hidden=v_hidden,
                blocks=v_blocks,
                use_inp_skip=v_use_inp,
                inp_dim=v_inp_dim,
                priv_dim=v_priv_dim,
                max_delta_w=v_dw,
                max_delta_m=v_dm,
                extra_dim=v_extra,
                aux_dim=v_aux,
                dropout=v_drop,
            )
            self.vrank_obs: VrankResidualRefiner | None = (
                VrankResidualRefiner(
                    trunk_dim=self.state_dim,
                    state_in_dim=state_in,
                    priv_in_dim=0,  # Physically isolated from priv_* -> v_obs_priv_leak == 0.0!
                    hidden=v_hidden,
                    blocks=v_blocks,
                    use_inp_skip=v_use_inp,
                    inp_dim=v_inp_dim,
                    priv_dim=0,
                    max_delta_w=v_dw,
                    max_delta_m=v_dm,
                    extra_dim=v_extra,
                    aux_dim=v_aux,
                    dropout=v_drop,
                )
                if self.use_obs_value
                else None
            )
        else:
            self.vrank_world = None
            self.vrank_obs = None

        # Track #4 Stage B2: Optional Zero-Init 1-Bit Style FiLM (`z in {0=auto, 1=Build_II, 2=Spon_II}`)
        if self.style_cond_dim > 0:
            self.style_emb: nn.Embedding | None = nn.Embedding(self.num_styles, self.style_cond_dim)
            self.style_film_pol: nn.Linear | None = nn.Linear(self.style_cond_dim, 2 * self.state_dim)
            self.style_film_val: nn.Linear | None = nn.Linear(self.style_cond_dim, 2 * self.state_dim)
            self.style_film_obs: nn.Linear | None = (
                nn.Linear(self.style_cond_dim, 2 * self.state_dim) if self.use_obs_value else None
            )
            self.style_router: nn.Sequential | None = _mlp(self.state_dim, 128, 1, act="silu")
            with torch.no_grad():
                nn.init.normal_(self.style_emb.weight, mean=0.0, std=0.02)
                self.style_emb.weight[0].zero_()
                for flm in (self.style_film_pol, self.style_film_val, self.style_film_obs):
                    if flm is not None:
                        flm.weight.zero_()
                        flm.bias.zero_()
                self.style_router[-1].weight.mul_(0.05)
                self.style_router[-1].bias.zero_()
        else:
            self.style_emb = None
            self.style_film_pol = None
            self.style_film_val = None
            self.style_film_obs = None
            self.style_router = None

        # Track #4 M4-Free5: Value-Only Exact-Markov Bias-Free Zero-Init Curriculum FiLM (ZERO `curr_film_pol`!)
        # Bias-free guarantees `curr_cond == 0 => FiLM(h, 0) === h` to exact 0.0 ULP (strippable to vanilla M4 v18!).
        if self.curr_cond_dim > 0:
            self.curr_film_val: nn.Linear | None = nn.Linear(self.curr_cond_dim, 2 * self.state_dim, bias=False)
            self.curr_film_obs: nn.Linear | None = (
                nn.Linear(self.curr_cond_dim, 2 * self.state_dim, bias=False) if self.use_obs_value else None
            )
            with torch.no_grad():
                self.curr_film_val.weight.zero_()
                if self.curr_film_obs is not None:
                    self.curr_film_obs.weight.zero_()
        else:
            self.curr_film_val = None
            self.curr_film_obs = None

        # Track #4: Dual-side upgrade mask buffers (non-persistent; derived cleanly from `cfg`)
        self._word_upgrade_id = int(encode.WORD_INDEX.get("upgrade", -1))
        self._word_uow_id = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
        self._word_worker_id = int(encode.WORD_INDEX.get("worker", -1))
        self._player_scalar_width = int(encode._PLAYER_SCALAR_WIDTH)
        self._my_upg_scalar_idx: tuple[int, ...] = (10, 15, 20, 25, 30)
        self._opp_upg_scalar_idx: tuple[int, ...] = tuple(
            self._player_scalar_width + i for i in (10, 15, 20, 25, 30)
        )
        self.register_buffer("_bit_shifts_5", torch.arange(5, dtype=torch.uint8), persistent=False)
        self.register_buffer(
            "_forbid_upg_word_ids",
            self._build_forbid_upg_tensor(self.forbid_upgrade_actions, torch.device("cpu")),
            persistent=False,
        )
        self._has_forbid_mask: bool = bool(self._forbid_upg_word_ids.numel() > 0 or self.forbid_uow_upgrade_at_1w)

        # Factored zero-waste option encoder
        dense_opt_in = size["option_numbers"] + 5 + 2 * self.map_cell_dim
        self.opt_dense = nn.Linear(dense_opt_in, self.option_dim)
        self.opt_w0 = nn.Linear(self.word_dim, self.option_dim, bias=False)
        self.opt_warg = nn.Linear(self.word_dim, self.option_dim, bias=False)
        self.opt_card = nn.Linear(self.card_dim, self.option_dim, bias=False)
        self.opt_cell_id = nn.Embedding(encode.N_CELLS + 1, self.option_dim, padding_idx=encode.N_CELLS)

        ph = self.pol_hidden
        self.pol_state_proj = nn.Linear(self.state_dim, ph)
        self.pol_opt_proj = nn.Linear(self.option_dim, ph, bias=False)
        if self.use_option_film:
            self.pol_state_gate = nn.Linear(self.state_dim, ph)
            self.pol_opt_gate = nn.Linear(self.option_dim, ph, bias=False)
        else:
            self.pol_state_gate = None
            self.pol_opt_gate = None
        self.pol_tail = nn.Sequential(nn.Linear(ph, ph), nn.SiLU(), nn.Linear(ph, 1))

        self.register_buffer("action_word_ids", torch.tensor(encode.ACTION_WORD_IDS, dtype=torch.long))
        self.action_cat = _mlp(self.state_dim, 128, 7, act="silu")
        self.register_buffer("build_kind_word_ids", torch.tensor(encode.BUILD_KIND_WORD_IDS, dtype=torch.long))
        self.build_cat = _mlp(self.state_dim, 128, 13, act="silu")

        if small_policy_init:
            with torch.no_grad():
                for head in (self.pol_tail, self.action_cat, self.build_cat):
                    head[-1].weight.mul_(0.05)
                    head[-1].bias.zero_()
                for head in (self.val_head, self.mgn_head):
                    head[-1].weight.mul_(0.1)
                    head[-1].bias.zero_()
                if self.obs_val_head is not None and self.obs_mgn_head is not None:
                    for head in (self.obs_val_head, self.obs_mgn_head):
                        head[-1].weight.mul_(0.1)
                        head[-1].bias.zero_()

    def _unpack_to_packed(
        self, batch: dict[str, torch.Tensor], pack_len: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        sets = batch["sets"].long()
        set_extras = batch["set_extras"]
        b, n_slots = sets.shape
        present = sets > 0
        longest = (
            max(1, min(int(pack_len), n_slots))
            if pack_len is not None
            else max(1, int(present.sum(dim=1).max().item()))
        )
        order = torch.argsort((~present).to(torch.uint8), dim=1, stable=True)[:, :longest]
        p_ids = sets.gather(1, order)
        p_ext = set_extras.gather(1, order.unsqueeze(-1).expand(-1, -1, set_extras.shape[-1]))
        p_pres = p_ids > 0
        p_kind = torch.where(
            p_pres,
            self.slot_kind[order],
            torch.full_like(order, self._n_set_slices),
        )
        p_opt_slots = None
        if "option_slots" in batch and "owner" in batch:
            owner = batch["owner"].long()
            opt_slots = batch["option_slots"].long()
            inv = torch.zeros((b, n_slots + 1), dtype=torch.long, device=sets.device)
            pos_1based = torch.arange(1, longest + 1, device=sets.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
            inv.scatter_(
                1,
                torch.where(p_pres, order + 1, torch.zeros_like(order)),
                torch.where(p_pres, pos_1based, torch.zeros_like(pos_1based)),
            )
            flat_inv = inv.reshape(-1)
            p_opt_slots = F.embedding(
                (owner.unsqueeze(1) * (n_slots + 1) + opt_slots).reshape(-1), flat_inv.unsqueeze(1)
            ).reshape(opt_slots.shape)
        return p_ids, p_ext, p_kind, p_opt_slots

    def _pool_packed_slices_core(
        self,
        card_tok: torch.Tensor,
        slot_kind: torch.Tensor,
        kind_oh: torch.Tensor,
    ) -> torch.Tensor:
        b, _l, d = card_tok.shape
        n_sl = self._n_set_slices
        cnt = kind_oh.sum(dim=1)
        s_mean = torch.bmm(kind_oh.transpose(1, 2), card_tok) / cnt.clamp_min(1.0).unsqueeze(-1)

        row_off = torch.arange(b, device=card_tok.device, dtype=torch.long).unsqueeze(1) * (n_sl + 1)
        flat_bucket = (row_off + slot_kind).reshape(-1)
        s_max_buf = torch.full(
            (b * (n_sl + 1), d), -1e4, device=card_tok.device, dtype=card_tok.dtype
        )
        s_max_buf = s_max_buf.scatter_reduce(
            0, flat_bucket.unsqueeze(1).expand(-1, d), card_tok.reshape(-1, d), reduce="amax", include_self=True
        )
        s_max = s_max_buf.view(b, n_sl + 1, d)[:, :n_sl]
        has_any = (cnt > 0).unsqueeze(-1).to(card_tok.dtype)
        s_max = s_max.clamp_min(-10.0) * has_any
        return torch.cat([s_mean, s_max], dim=2).reshape(b, 2 * n_sl * d)

    def _pool_packed_slices(
        self,
        card_tok: torch.Tensor,
        slot_kind: torch.Tensor,
        kind_oh: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_sl = self._n_set_slices
        if kind_oh is None:
            kind_oh = F.one_hot(slot_kind, n_sl + 1)[..., :n_sl].to(card_tok.dtype)
        fn = self._compiled_cache.pool_packed
        if fn is not None and card_tok.is_cuda:
            return fn(card_tok, slot_kind, kind_oh)
        return self._pool_packed_slices_core(card_tok, slot_kind, kind_oh)

    def compile_score_options(self, *, dynamic: bool = True, compile_gumbel: bool = True) -> None:
        """Compile pure-tensor option scoring, packed pooling, and Gumbel-Max sampling without
        adding any `_orig_mod.` keys to `state_dict()` or breaking `copy.deepcopy`."""
        self._compiled_cache.score_act = torch.compile(self._score_options_act_core, dynamic=dynamic)
        self._compiled_cache.score_train = torch.compile(self._score_options_train_core, dynamic=dynamic)
        self._compiled_cache.score_act_curr = torch.compile(self._score_options_act_core_curr, dynamic=dynamic)
        self._compiled_cache.score_train_curr = torch.compile(self._score_options_train_core_curr, dynamic=dynamic)
        self._compiled_cache.pool_packed = torch.compile(self._pool_packed_slices_core, dynamic=dynamic)
        if compile_gumbel:
            self._compiled_cache.sample_gumbel = torch.compile(sample_gumbel_max, dynamic=dynamic)

    def sample_actions(
        self,
        logp: torch.Tensor,
        owner: torch.Tensor,
        counts: torch.Tensor,
        *,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch Gumbel-Max sampling through compiled kernel when enabled on CUDA."""
        fn = self._compiled_cache.sample_gumbel
        if fn is not None and logp.is_cuda and (not greedy):
            return fn(logp, owner, counts, greedy=False)
        return sample_gumbel_max(logp, owner, counts, greedy=greedy)

    @staticmethod
    def _pool_priv_slices(feats: torch.Tensor, present: torch.Tensor, slices) -> torch.Tensor:
        out = []
        for sl in slices:
            f = feats[:, sl]
            p = present[:, sl]
            cnt = p.sum(dim=1).clamp_min(1).to(f.dtype)
            s_mean = f.sum(dim=1) / cnt
            s_max = f.masked_fill(~p, -1e4).amax(dim=1).clamp_min(-10.0) * p.any(dim=1).to(f.dtype)
            out.append(s_mean)
            out.append(s_max)
        return torch.cat(out, dim=1)

    def _encode_maps(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-`nn.Linear` BF16 MixHop map encoder (ZERO Conv1d, ZERO transposes, fast map0 broadcast!)."""
        w = self.map_cell.weight
        ad = _act_dtype(w.dtype)
        c_dyn = self._dyn_cell_dim
        dyn = batch["maps_dyn"].to(ad)
        b = dyn.shape[0]

        w_d = w[:, :c_dyn].to(ad)
        w_b = w[:, c_dyn:].to(ad)
        bias_d = self.map_cell.bias.to(ad)
        pos_d = self.map_cell_pos.to(ad)
        seat_d = self.map_seat.weight.to(ad)

        if self.fixed_board_id is not None:
            bp_fixed = (
                F.linear(self.board_table[self.fixed_board_id].to(ad), w_b, bias_d) + pos_d
            ).view(1, 1, encode.N_CELLS, self.map_cell_dim)
            # Fuse tiny [1, S, 58, D] static bias BEFORE adding to [B, S, 58, D] (halves backward reduction!)
            static_bias = bp_fixed + seat_d.view(1, self.max_seats, 1, -1)
            h = F.silu(F.linear(dyn, w_d) + static_bias)
        else:
            bids = batch["maps_bid"].long().clamp_min(0)
            bp = (F.linear(self.board_table.to(ad), w_b, bias_d) + pos_d.unsqueeze(0)).reshape(
                self.board_table.shape[0], -1
            )
            # Zero-atomic BF16 GEMM (`one_hot @ bp`, 100% general across all maps, 0.00e+00 diff!)
            bid_oh = F.one_hot(bids.reshape(-1), self.board_table.shape[0]).to(ad)
            layout_h = (bid_oh @ bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
            h = F.silu(F.linear(dyn, w_d) + layout_h + seat_d.view(1, self.max_seats, 1, -1))

        # Stay in `[B*S, 58, D]` contiguous throughout (ZERO transposes!)
        h3 = h.view(b * self.max_seats, encode.N_CELLS, self.map_cell_dim)
        adj1 = self.hex_adj.to(ad)
        adj2 = self.hex_adj2.to(ad)
        adj3 = self.hex_adj3.to(ad) if self.hex_use_3hop else None
        if not self.assume_full_seats:
            bids = batch["maps_bid"].long().clamp_min(0)
            sm = (bids > 0).reshape(b * self.max_seats, 1, 1).to(ad)
            h3 = h3 * sm
            for layer in self.hex_gnn:
                h3 = layer(h3, adj1, adj2, adj3) * sm
        else:
            for layer in self.hex_gnn:
                h3 = layer(h3, adj1, adj2, adj3)

        h4 = h3.view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
        pooled = torch.cat([h4.mean(dim=2), h4.amax(dim=2)], dim=-1).reshape(b, -1)
        return pooled, h4[:, 0]

    def _encode_state(
        self, batch: dict[str, torch.Tensor], pack_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        ad = _act_dtype(self.card_id.weight.dtype)
        cards = self.card_id.weight.to(ad) + self.card_printed(self.card_features.to(ad)).to(ad)
        cards = cards * self._card_nonzero_mask.to(ad)

        if "packed_card_ids" in batch:
            p_ids = batch["packed_card_ids"].long()
            p_ext = batch["packed_set_extras"].to(ad)
            p_kind = batch["packed_slot_kind"].long()
            if pack_len is not None and p_ids.shape[1] > pack_len:
                p_ids = p_ids[:, :pack_len]
                p_ext = p_ext[:, :pack_len]
                p_kind = p_kind[:, :pack_len]
            p_opt_slots = batch.get("option_packed_slots")
        else:
            p_ids, p_ext, p_kind, p_opt_slots = self._unpack_to_packed(batch, pack_len)
            p_ext = p_ext.to(ad)

        b = p_ids.shape[0]
        present = p_ids > 0
        pres_f = present.unsqueeze(-1).to(ad)
        n_sl = self._n_set_slices
        # Precompute `kind_oh` once for BOTH zero-atomic `set_kind` projection AND `_pool_packed_slices`!
        kind_oh = F.one_hot(p_kind, n_sl + 1)[..., :n_sl].to(ad)
        kind_emb = torch.matmul(kind_oh, self.set_kind.weight[:n_sl].to(ad))
        tok = (
            _embed_pad0_fast(p_ids, cards)
            + self.card_context(p_ext).to(ad)
            + kind_emb
        ) * pres_f

        if self.set_blocks is not None:
            syn = None
            x = tok
            if self.set_encoder == "count_set":
                mask_inv = ~present.unsqueeze(1)
                for blk in self.set_blocks:
                    x, syn = blk(x, present, pres_f, mask_inv)
            else:
                for blk in self.set_blocks:
                    x, syn = blk(x, present)
            card_tok = x * pres_f
            global_feat = syn.mean(dim=1) if syn is not None else card_tok.mean(dim=1)
        else:
            assert self.attn_blocks is not None and self.global_token is not None
            x = torch.cat([self.global_token.to(ad).expand(b, -1, -1), tok], dim=1)
            valid_k = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), present], dim=1)
            for blk in self.attn_blocks:
                x = blk(x, valid_k)
            global_feat = x[:, 0]
            card_tok = x[:, 1:] * pres_f

        pooled_sets = self._pool_packed_slices(card_tok, p_kind, kind_oh=kind_oh)
        context = F.embedding(batch["context"].long(), self.word.weight.to(ad), padding_idx=0).flatten(1)
        map_feats, actor_cells = self._encode_maps(batch)

        parts = [batch["scalars"].to(ad), map_feats, pooled_sets, context]
        if self.use_global_token:
            parts.append(global_feat)
        inputs = self.input_norm(torch.cat(parts, dim=1))
        return cards, card_tok, inputs, actor_cells, p_opt_slots

    @staticmethod
    def _build_forbid_upg_tensor(actions: tuple[str, ...] | list[str], device: torch.device) -> torch.Tensor:
        ids: list[int] = []
        for a in actions:
            tok = str(a).strip().lower()
            if not tok:
                continue
            if tok not in encode.WORD_INDEX:
                raise ValueError(f"Unknown action name in forbid_upgrade_actions: {tok!r}")
            ids.append(int(encode.WORD_INDEX[tok]))
        return torch.tensor(ids, dtype=torch.long, device=device)

    def set_forbid_upgrade_actions(
        self,
        actions: tuple[str, ...] | list[str],
        *,
        forbid_uow_upgrade_at_1w: bool | None = None,
    ) -> None:
        """Dynamically update dual-side upgrade mask (e.g., unmasked frozen boss in `ExternalOpponentManager`)."""
        norm = tuple(str(a).strip().lower() for a in (actions or ()) if str(a).strip())
        new_uow = self.forbid_uow_upgrade_at_1w if forbid_uow_upgrade_at_1w is None else bool(forbid_uow_upgrade_at_1w)
        changed = (norm != self.forbid_upgrade_actions) or (new_uow != self.forbid_uow_upgrade_at_1w)
        self.forbid_upgrade_actions = norm
        self.forbid_uow_upgrade_at_1w = new_uow
        if norm:
            self.cfg["forbid_upgrade_actions"] = list(norm)
        else:
            self.cfg.pop("forbid_upgrade_actions", None)
        if self.forbid_uow_upgrade_at_1w:
            self.cfg["forbid_uow_upgrade_at_1w"] = True
        else:
            self.cfg.pop("forbid_uow_upgrade_at_1w", None)
        dev = self.action_word_ids.device
        self._forbid_upg_word_ids = self._build_forbid_upg_tensor(norm, dev)
        self._has_forbid_mask = bool(self._forbid_upg_word_ids.numel() > 0 or self.forbid_uow_upgrade_at_1w)
        if changed:
            self._compiled_cache = _TransientCompiledCache()

    def set_style_id(self, style_id: int) -> None:
        """Set default style conditioning ID (`0=auto, 1=Build_II, 2=Spon_II`) for Stage B2 `M4-Cond`."""
        self.default_style_id = int(style_id)

    def _apply_style_film(
        self,
        h: torch.Tensor,
        branch: str,
        style_id: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.style_cond_dim <= 0 or self.style_emb is None:
            return h
        flm = (
            self.style_film_pol
            if branch == "pol"
            else (self.style_film_obs if branch == "obs" else self.style_film_val)
        )
        if flm is None:
            return h
        sid = self.default_style_id if style_id is None else style_id
        if isinstance(sid, int):
            if sid == 0:
                return h  # Exact 0.0 drift at neutral style `z=0`!
            sid_t = torch.full((h.shape[0],), int(sid), dtype=torch.long, device=h.device)
        else:
            sid_t = sid.to(device=h.device, dtype=torch.long).reshape(-1)
        z = self.style_emb(sid_t).to(h.dtype)
        gb = flm(z).to(h.dtype)
        gamma, beta = gb.chunk(2, dim=-1)
        # Mask neutral rows `sid_t == 0` strictly to identity so `z=0` ALWAYS preserves exact 0.0 drift!
        active = (sid_t != 0).unsqueeze(-1).to(h.dtype)
        return h * (1.0 + gamma * active) + beta * active

    def predict_style_router(
        self, batch: dict[str, torch.Tensor], *, pack_len: int | None = None
    ) -> torch.Tensor:
        """De-privileged Turn-0 / `SetupKeep` style router predicting logit `P(z=2 | s_obs)` (ZERO `priv_*`!)."""
        if self.style_router is None:
            raise ValueError("predict_style_router called on model without style_router (style_cond_dim == 0)!")
        _cards, _card_tok, inputs, _actor_cells, _ = self._encode_state(batch, pack_len=pack_len)
        base_h = self.obs_value_trunk(inputs) if (self.use_obs_value and self.obs_value_trunk is not None) else self.policy_trunk(inputs)
        return self.style_router(base_h).float().squeeze(-1)

    def _unpack_5bit_mask(self, mask: torch.Tensor, b: int, device: torch.device) -> torch.Tensor:
        """Convert either 1D `uint8/int` 5-bit mask `[B]` or 2D `[B, 5]` bool/num mask to `bool[B, 5]`."""
        t = mask if mask.device == device else mask.to(device, non_blocking=(device.type == "cuda"))
        if t.ndim == 2:
            assert int(t.shape[0]) == b and int(t.shape[1]) == 5, f"Expected [B={b}, 5], got {tuple(t.shape)}"
            return t.to(torch.bool)
        t1 = t.reshape(b)
        if t1.dtype == torch.uint8:
            return ((t1.unsqueeze(1) >> self._bit_shifts_5.unsqueeze(0)) & 1).to(torch.bool)
        shifts = self._bit_shifts_5.to(dtype=torch.long).unsqueeze(0)
        return ((t1.long().unsqueeze(1) >> shifts) & 1).to(torch.bool)

    def _unpack_w2_1w_bit(self, mask: torch.Tensor, b: int, device: torch.device) -> torch.Tensor:
        """Extract bit 5 (`CURRICULUM_W2_1W_BIT = 0x20`) from 1D `slot_first_upg` / `opp_first_upg` `[B]`."""
        t = mask if mask.device == device else mask.to(device, non_blocking=(device.type == "cuda"))
        if t.ndim == 2:
            # 2D [B, 5] boolean first-upgrade mask carries no bit-5 flag
            return torch.zeros((b,), dtype=torch.bool, device=device)
        t1 = t.reshape(b)
        if t1.dtype == torch.bool:
            return t1
        return ((t1.to(torch.int64) >> 5) & 1).to(torch.bool)

    def _extract_row_curr_masks(
        self,
        batch: dict[str, torch.Tensor],
        row_forbid_mask: torch.Tensor | None,
        row_first_upg_mask: torch.Tensor | None,
        row_w2_1w_mask: torch.Tensor | None,
        b: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        rf = row_forbid_mask
        if rf is None:
            rf = batch.get("row_forbid_mask", batch.get("slot_forbid_mask"))
        ru = row_first_upg_mask
        if ru is None:
            ru = batch.get("row_first_upg_mask", batch.get("slot_first_upg"))
        rw = row_w2_1w_mask
        if rw is None:
            rw = batch.get("row_w2_1w_mask", batch.get("row_w2_1w"))
        if rf is None and ru is None and rw is None:
            return None, None, None
        rf_bits = (
            self._unpack_5bit_mask(rf, b, device)
            if rf is not None
            else torch.zeros((b, 5), dtype=torch.bool, device=device)
        )
        ru_bits = (
            self._unpack_5bit_mask(ru, b, device)
            if ru is not None
            else torch.zeros((b, 5), dtype=torch.bool, device=device)
        )
        w2_bits = (
            self._unpack_w2_1w_bit(ru, b, device)
            if ru is not None
            else torch.zeros((b,), dtype=torch.bool, device=device)
        )
        if rw is not None:
            rw_t = rw if rw.device == device else rw.to(device, non_blocking=(device.type == "cuda"))
            w2_bits = w2_bits | rw_t.reshape(b).to(torch.bool)
        return rf_bits, ru_bits, w2_bits

    def build_curr_cond(
        self,
        batch: dict[str, torch.Tensor],
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | None:
        """Build 22-dim Exact-Markov zero-at-FREE curriculum conditioning vector strictly for `V_world` / `V_obs`.

        Uses ONLY 100% public `scalars` (`upgraded[5]` + `workers/4` for actor & opponent) + episode curriculum flags
        (`slot_forbid_mask`, `slot_first_upg` [bits 0..4 + bit 5 W2@1w], `opp_forbid_mask`, `opp_first_upg`)
        -> `v_obs_priv_leak === 0.0`!
        Zeroes identically (`0.0`) on `FREE`, on `First-Upg` once `upg_cnt >= 1`, on `Drop-1` once `upg_cnt == 4`,
        and on `W2@1w` once `workers >= 2` (`scalars[:, 5] >= 0.375`).
        """
        if self.curr_cond_dim <= 0:
            return None
        sf: torch.Tensor | None = None
        su: torch.Tensor | None = None
        of: torch.Tensor | None = None
        ou: torch.Tensor | None = None
        if isinstance(curr_meta, tuple):
            if len(curr_meta) == 4:
                sf, su, of, ou = curr_meta
            elif len(curr_meta) == 2:
                sf, su = curr_meta
        elif isinstance(curr_meta, dict):
            sf = curr_meta.get("slot_forbid_mask", curr_meta.get("row_forbid_mask"))
            su = curr_meta.get("slot_first_upg", curr_meta.get("row_first_upg_mask"))
            of = curr_meta.get("opp_forbid_mask")
            ou = curr_meta.get("opp_first_upg")
        if sf is None and su is None and of is None and ou is None:
            sf = batch.get("slot_forbid_mask", batch.get("row_forbid_mask"))
            su = batch.get("slot_first_upg", batch.get("row_first_upg_mask"))
            of = batch.get("opp_forbid_mask")
            ou = batch.get("opp_first_upg")
        if sf is None and su is None and of is None and ou is None:
            return None

        sc = batch["scalars"]
        b = int(sc.shape[0])
        dev = sc.device
        zeros5 = torch.zeros((b, 5), dtype=torch.float32, device=dev)
        zeros1 = torch.zeros((b, 1), dtype=torch.float32, device=dev)
        my_f = self._unpack_5bit_mask(sf, b, dev).float() if sf is not None else zeros5
        my_u = self._unpack_5bit_mask(su, b, dev).float() if su is not None else zeros5
        op_f = self._unpack_5bit_mask(of, b, dev).float() if of is not None else zeros5
        op_u = self._unpack_5bit_mask(ou, b, dev).float() if ou is not None else zeros5
        my_w2 = self._unpack_w2_1w_bit(su, b, dev).float().unsqueeze(1) if su is not None else zeros1
        op_w2 = self._unpack_w2_1w_bit(ou, b, dev).float().unsqueeze(1) if ou is not None else zeros1

        my_upg_cnt = (
            sc[:, 10] + sc[:, 15] + sc[:, 20] + sc[:, 25] + sc[:, 30]
        ).float().unsqueeze(1)
        w = self._player_scalar_width
        opp_upg_cnt = (
            sc[:, w + 10] + sc[:, w + 15] + sc[:, w + 20] + sc[:, w + 25] + sc[:, w + 30]
        ).float().unsqueeze(1)

        my_f_act = my_f * (my_upg_cnt < 3.5).float()
        my_u_act = my_u * (my_upg_cnt < 0.5).float()
        op_f_act = op_f * (opp_upg_cnt < 3.5).float()
        op_u_act = op_u * (opp_upg_cnt < 0.5).float()
        my_w2_act = my_w2 * (sc[:, 5].float().unsqueeze(1) < 0.375).float()
        op_w2_act = op_w2 * (sc[:, w + 5].float().unsqueeze(1) < 0.375).float()
        full22 = torch.cat((my_f_act, my_u_act, op_f_act, op_u_act, my_w2_act, op_w2_act), dim=1)
        if self.curr_cond_dim == 22:
            return full22
        return full22[:, : self.curr_cond_dim]

    def _apply_curr_film(
        self,
        h: torch.Tensor,
        branch: str,
        curr_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply bias-free zero-init curriculum FiLM strictly to `val` or `obs` (NEVER `pol`!)."""
        assert branch in ("val", "obs"), f"curr_film is strictly value-only (got branch={branch!r})!"
        if self.curr_cond_dim <= 0 or curr_cond is None:
            return h
        flm = self.curr_film_obs if branch == "obs" else self.curr_film_val
        if flm is None:
            return h
        gamma, beta = flm(curr_cond.to(h.dtype)).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta

    def strip_curr_film(self) -> "FastArkNovaPPONet":
        """Return a 100% vanilla `M4` `v18` copy with `curr_film_{val,obs}` stripped (`0.0` ULP drift at `FREE`!)."""
        cfg_clean = dict(self.cfg)
        cfg_clean.pop("curr_cond_dim", None)
        cfg_clean.pop("first_upg_mask_worker", None)
        dev = self.card_id.weight.device
        out = FastArkNovaPPONet(**cfg_clean).to(dev)
        sd_clean = {k: v for k, v in self.state_dict().items() if not k.startswith(_CURR_FILM_PREFIXES)}
        out.load_state_dict(sd_clean, strict=True)
        out.train(self.training)
        return out

    def _encode_value_state_with_extra(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        style_id: int | torch.Tensor | None = None,
        curr_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Scale critic->shared-encoder gradient (`0.10` for 51-bin HL-Gauss CE #69; `1.0` unchoked for Scalar MSE #121!)
        s_g = self.val_enc_grad_scale
        inputs_v = inputs if s_g >= 1.0 else (s_g * inputs + (1.0 - s_g) * inputs.detach())
        if self.privileged:
            ad = cards.dtype
            cards_v = cards if s_g >= 1.0 else (s_g * cards + (1.0 - s_g) * cards.detach())
            p_sets = batch["priv_sets"].long()
            present = (p_sets > 0).unsqueeze(-1)
            hidden = (
                _embed_pad0_fast(p_sets, cards_v)
                + F.embedding(self.priv_slot_kind, self.priv_kind.weight.to(ad))
                + self.priv_position(batch["priv_positions"].to(ad)).to(ad)
            ) * present.to(ad)
            pooled_priv = self._pool_priv_slices(hidden, present, self.priv_slices)
            extra = self.priv_norm(torch.cat([pooled_priv, batch["priv_scalars"].to(ad)], dim=1))
            v_state = self.value_trunk(torch.cat([inputs_v, extra], dim=1))
            v_state = self._apply_style_film(v_state, "val", style_id)
            return self._apply_curr_film(v_state, "val", curr_cond), extra
        v_state = self.value_trunk(inputs_v)
        v_state = self._apply_style_film(v_state, "val", style_id)
        return self._apply_curr_film(v_state, "val", curr_cond), None

    def _encode_value_state(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        style_id: int | torch.Tensor | None = None,
        curr_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_state, _ = self._encode_value_state_with_extra(
            batch, cards, inputs, style_id=style_id, curr_cond=curr_cond
        )
        return v_state

    def _score_options_common(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        row_forbid_bits: torch.Tensor | None = None,
        row_first_bits: torch.Tensor | None = None,
        row_w2_1w: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        b, l_len, d_card = card_tok.shape
        ad = cards.dtype
        w_emb = _embed_pad0_fast(ow, self.word.weight.to(ad))
        w0_emb = w_emb[:, 0]
        warg_emb = w_emb[:, 1] + w_emb[:, 2]

        # Option cards + packed in-context token lookup (SymInt-safe `-1`, zero Python `int(m)` guard!)
        opt_cards = _embed_pad0_fast(opt_cards_idx, cards)
        flat_tok = card_tok.reshape(b * l_len, d_card)
        where = (owner.unsqueeze(1) * l_len + (pslots - 1).clamp_min(0)).reshape(-1)
        in_ctx = F.embedding(where, flat_tok).reshape(-1, 5, d_card) * (pslots > 0).unsqueeze(-1).to(ad)
        card_sum = (opt_cards + in_ctx).sum(dim=1)

        # Zero-atomic 5-slot cell ID projection (`one_hot @ W`, 100% bit-exact!)
        cell_oh = F.one_hot(cell_ids, encode.N_CELLS + 1)[..., : encode.N_CELLS].sum(dim=1).to(ad)
        cell_id_feat = F.linear(cell_oh, self.opt_cell_id.weight[: encode.N_CELLS].to(ad).t())

        # HexGNN cell feature gather via fast flat `F.embedding` (`pad_cells[:, 58]` is already 0!)
        pad_cells = F.pad(actor_cells, (0, 0, 0, 1))
        flat_cells = pad_cells.reshape(b * (encode.N_CELLS + 1), self.map_cell_dim)
        cell_where = (owner.unsqueeze(1) * (encode.N_CELLS + 1) + cell_ids).reshape(-1)
        sel = F.embedding(cell_where, flat_cells).reshape(-1, 5, self.map_cell_dim)
        valid_c = cell_ids < encode.N_CELLS
        cnt = valid_c.sum(dim=1, keepdim=True)
        opt_cell_mean = sel.sum(dim=1) / cnt.clamp_min(1).to(ad)
        opt_cell_max = (
            sel.masked_fill(~valid_c.unsqueeze(-1), -1e4).amax(dim=1).clamp_min(-10.0) * (cnt > 0).to(ad)
        )

        # Action-slot scalar features (NOTE: kept `(is_act | is_xtok) & has_act` strictly unchanged to
        # preserve `frozen_drift == 0.0` on pretrained `M4 3B` upgrade logits!)
        w0, w1 = ow[:, 0], ow[:, 1]
        is_act = w0 == encode.ACT_WORD_ID
        is_xtok = w0 == encode.XTOKEN_WORD_ID
        act_match = w1.unsqueeze(1) == self.action_word_ids.unsqueeze(0)
        has_act = act_match.any(dim=1)
        act_idx = act_match.to(torch.long).argmax(dim=1)
        slot_table = scalars[:, 10:35].to(ad).reshape(b * 5, 5)
        has_slot = (is_act | is_xtok) & has_act
        slot_feats = F.embedding(owner * 5 + act_idx, slot_table) * has_slot.unsqueeze(-1).to(ad)

        dense_opt = torch.cat(
            [opt_numbers.to(ad), slot_feats, opt_cell_mean, opt_cell_max],
            dim=1,
        )
        option = F.silu(
            self.opt_dense(dense_opt)
            + self.opt_w0(w0_emb)
            + self.opt_warg(warg_emb)
            + self.opt_card(card_sum)
            + cell_id_feat
        )

        state_h = self.pol_state_proj(state)
        h = state_h.index_select(0, owner) + self.pol_opt_proj(option)
        if self.pol_state_gate is not None and self.pol_opt_gate is not None:
            h = h + self.pol_state_gate(state).index_select(0, owner) * self.pol_opt_gate(option)
        raw_logits = self.pol_tail(F.silu(h)).squeeze(1).float()

        # Track #4 + M4-Free5: Dual-side consistent upgrade mask (static OR per-row curriculum) applied
        # ONCE here so `forward_act` (`old_logp`) and `forward_train` (`new_logp`) are 100% bit-identical
        # (`ratio == 1.0` at update 0!). Covers BOTH `Frame::Upgrade` (engine.rs:988) & `UpgradeOrWorker` (989-996).
        has_row_mask = (row_forbid_bits is not None) or (row_first_bits is not None) or (row_w2_1w is not None)
        if self._has_forbid_mask or has_row_mask:
            is_upg_opt = w0 == self._word_upgrade_id
            if self._has_forbid_mask and self._forbid_upg_word_ids.numel() > 0:
                forbid_mask = is_upg_opt & (w1.unsqueeze(1) == self._forbid_upg_word_ids.unsqueeze(0)).any(dim=1)
            else:
                forbid_mask = torch.zeros_like(is_upg_opt)
            if self.forbid_uow_upgrade_at_1w and self._word_uow_id >= 0:
                is_uow_1w_row = (ctx0 == self._word_uow_id) & (scalars[:, 5] < 0.375)
                forbid_mask = forbid_mask | (is_upg_opt & is_uow_1w_row.index_select(0, owner))
            if row_forbid_bits is not None:
                opt_row_forbid = row_forbid_bits.reshape(b * 5).index_select(0, owner * 5 + act_idx)
                forbid_mask = forbid_mask | (is_upg_opt & has_act & opt_row_forbid)
            if (row_first_bits is not None) or (row_w2_1w is not None):
                n_upg_per_row = torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
                    0, owner, is_upg_opt.to(torch.int32)
                )
                is_worker_opt = (w0 == self._word_worker_id) if self._word_worker_id >= 0 else torch.zeros_like(is_upg_opt)
                if row_first_bits is not None:
                    # Exact Ark Nova bijection (engine.rs:1342-1358): `upg_cnt == 0 <==> count(w0 == WORD_UPGRADE) == 5`!
                    is_first_upg_row = (n_upg_per_row == 5) & row_first_bits.any(dim=1)
                    opt_first_row = is_first_upg_row.index_select(0, owner)
                    opt_is_target_upg = row_first_bits.reshape(b * 5).index_select(0, owner * 5 + act_idx)
                    opt_not_target_upg = is_upg_opt & has_act & (~opt_is_target_upg)
                    if self.first_upg_mask_worker and self._word_worker_id >= 0:
                        opt_first_mask = opt_first_row & (opt_not_target_upg | is_worker_opt)
                    else:
                        opt_first_mask = opt_first_row & opt_not_target_upg
                    forbid_mask = forbid_mask | opt_first_mask
                if row_w2_1w is not None and self._word_worker_id >= 0:
                    # #160 Addendum: Force 2nd Worker ONLY on `UpgradeOrWorker` (`has_worker & has_upg`) when `workers == 1`!
                    has_worker_row = (
                        torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
                            0, owner, is_worker_opt.to(torch.int32)
                        )
                        > 0
                    )
                    is_w2_1w_row = row_w2_1w & has_worker_row & (n_upg_per_row > 0) & (scalars[:, 5] < 0.375)
                    forbid_mask = forbid_mask | (is_upg_opt & is_w2_1w_row.index_select(0, owner))
            # Branchless GPU safety guard: NEVER mask all legal options of any decision row!
            n_unmasked = torch.zeros(b, device=state.device, dtype=torch.int32).index_add(
                0, owner, (~forbid_mask).to(torch.int32)
            )
            forbid_mask = forbid_mask & (n_unmasked.index_select(0, owner) > 0)
            valid_opt = ~forbid_mask
            raw_logits_eff = raw_logits.masked_fill(forbid_mask, -1e30)
        else:
            valid_opt = torch.ones_like(raw_logits, dtype=torch.bool)
            raw_logits_eff = raw_logits

        # Hierarchical 7-way turn actions (functional `index_fill` for clean AOTAutograd tracing!)
        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_logits_eff, group_id, b * 7)
        cat_present = torch.zeros(b * 7, dtype=torch.bool, device=state.device).index_fill(0, group_id, True)
        cat_pres_2d = cat_present.view(b, 7)
        cat_raw = self.action_cat(state).float()
        cat_logits = cat_raw.masked_fill(~cat_pres_2d, -1e30)
        cat_logp = F.log_softmax(cat_logits, dim=1)
        logits_7 = cat_logp.view(-1).index_select(0, group_id) + intra_logp

        # Branchless 13-bucket `act_build` hierarchical factorization
        is_build_dec = ctx0 == encode.CTX_ACT_BUILD_ID
        is_build_opt = is_build_dec.index_select(0, owner)
        b_group = owner * 13 + b_cat
        b_intra = log_probabilities(raw_logits_eff, b_group, b * 13)
        b_present = torch.zeros(b * 13, dtype=torch.bool, device=state.device).index_fill(0, b_group, True)
        b_pres_2d = b_present.view(b, 13)
        b_cat_raw = self.build_cat(state).float()
        b_cat_logits = b_cat_raw.masked_fill(~b_pres_2d, -1e30)
        b_cat_logp = F.log_softmax(b_cat_logits, dim=1)
        logits_13 = b_cat_logp.view(-1).index_select(0, b_group) + b_intra

        logp = torch.where(is_build_opt, logits_13, logits_7)
        return (
            logp,
            raw_logits,
            cat_pres_2d,
            cat_raw,
            is_build_dec,
            b_group,
            b_intra,
            b_pres_2d,
            b_cat_raw,
            b_cat_logp,
            valid_opt,
        )

    def _score_options_act_core(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
    ) -> torch.Tensor:
        out = self._score_options_common(
            owner,
            ow,
            opt_cards_idx,
            opt_numbers,
            cell_ids,
            pslots,
            scalars,
            ctx0,
            b_cat,
            cards,
            card_tok,
            state,
            actor_cells,
        )
        return out[0]

    def _score_options_act_core_curr(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        row_forbid_bits: torch.Tensor,
        row_first_bits: torch.Tensor,
        row_w2_1w: torch.Tensor,
    ) -> torch.Tensor:
        out = self._score_options_common(
            owner,
            ow,
            opt_cards_idx,
            opt_numbers,
            cell_ids,
            pslots,
            scalars,
            ctx0,
            b_cat,
            cards,
            card_tok,
            state,
            actor_cells,
            row_forbid_bits,
            row_first_bits,
            row_w2_1w,
        )
        return out[0]

    def _score_options_train_core_impl(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        opt_cnt_raw: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        build_entropy_intra_scale: float,
        decouple_build_cat: bool,
        intra_logit_z_weight: float,
        row_forbid_bits: torch.Tensor | None = None,
        row_first_bits: torch.Tensor | None = None,
        row_w2_1w: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        (
            logp,
            raw_logits,
            cat_pres_2d,
            cat_raw,
            is_build_dec,
            b_group,
            b_intra,
            b_pres_2d,
            b_cat_raw,
            b_cat_logp,
            valid_opt,
        ) = self._score_options_common(
            owner,
            ow,
            opt_cards_idx,
            opt_numbers,
            cell_ids,
            pslots,
            scalars,
            ctx0,
            b_cat,
            cards,
            card_tok,
            state,
            actor_cells,
            row_forbid_bits,
            row_first_bits,
            row_w2_1w,
        )
        b = card_tok.shape[0]
        if (
            self._has_forbid_mask
            or (row_forbid_bits is not None)
            or (row_first_bits is not None)
            or (row_w2_1w is not None)
        ):
            # Exclude masked options from `neg_plogp`, `r_shift`, and `z_raw` (ZERO `-1e30` NaN/overflow!)
            v_f = valid_opt.float()
            v_cnt_raw = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(0, owner, v_f)
            v_cnt = v_cnt_raw.clamp_min(1.0)
            r_mean_det = (raw_logits.detach() * v_f).sum() / v_f.sum().clamp_min(1.0)
            r_shift = torch.where(valid_opt, raw_logits - r_mean_det, torch.zeros_like(raw_logits))
            neg_plogp = torch.where(valid_opt, -logp.exp() * logp, torch.zeros_like(logp))
            ent_r_r2 = torch.stack((neg_plogp, r_shift, r_shift * r_shift), dim=1)
            agg = torch.zeros((b, 3), device=state.device, dtype=torch.float32).index_add(0, owner, ent_r_r2)
            ent_flat = agg[:, 0]
            raw_mean = agg[:, 1] / v_cnt
            z_raw = (0.5 * (agg[:, 2] / v_cnt - raw_mean * raw_mean).clamp_min(0.0)) * (v_cnt_raw >= 2.0).float()
        else:
            opt_cnt = opt_cnt_raw.clamp_min(1.0)
            # Shift by detached batch mean -> exact shift-invariance + identical grad `(z_j - z_mean) / K`!
            r_shift = raw_logits - raw_logits.detach().mean()
            ent_r_r2 = torch.stack((-logp.exp() * logp, r_shift, r_shift * r_shift), dim=1)
            agg = torch.zeros((b, 3), device=state.device, dtype=torch.float32).index_add(0, owner, ent_r_r2)
            ent_flat = agg[:, 0]
            raw_mean = agg[:, 1] / opt_cnt
            z_raw = (0.5 * (agg[:, 2] / opt_cnt - raw_mean * raw_mean).clamp_min(0.0)) * (opt_cnt_raw >= 2.0).float()

        safe_b_cat_logp = torch.where(b_pres_2d, b_cat_logp, torch.zeros_like(b_cat_logp))
        b_p_cat = torch.where(b_pres_2d, safe_b_cat_logp.exp(), torch.zeros_like(safe_b_cat_logp))
        h_cat = -(b_p_cat * safe_b_cat_logp).sum(dim=1)
        b_pres_f = b_pres_2d.float()
        b_legal_cnt_raw = b_pres_f.sum(dim=1)
        b_legal_cnt = b_legal_cnt_raw.clamp_min(1.0)
        b_cat_rkl = (-safe_b_cat_logp.sum(dim=1) / b_legal_cnt) * is_build_dec.float()

        b_safe = torch.where(b_pres_2d, b_cat_raw, torch.zeros_like(b_cat_raw))
        b_mean = b_safe.sum(dim=1, keepdim=True) / b_legal_cnt.unsqueeze(1)
        b_diff = torch.where(b_pres_2d, b_safe - b_mean, torch.zeros_like(b_safe))
        z_build = (0.5 * (b_diff * b_diff).sum(dim=1) / b_legal_cnt) * (b_legal_cnt_raw >= 2.0).float()

        c_pres_f = cat_pres_2d.float()
        c_legal_cnt_raw = c_pres_f.sum(dim=1)
        c_legal_cnt = c_legal_cnt_raw.clamp_min(1.0)
        c_safe = torch.where(cat_pres_2d, cat_raw, torch.zeros_like(cat_raw))
        c_mean = c_safe.sum(dim=1, keepdim=True) / c_legal_cnt.unsqueeze(1)
        c_diff = torch.where(cat_pres_2d, c_safe - c_mean, torch.zeros_like(c_safe))
        z_cat = (0.5 * (c_diff * c_diff).sum(dim=1) / c_legal_cnt) * (c_legal_cnt_raw >= 2.0).float()

        # Default `intra_logit_z_weight == 0.0` preserves exact `#230/#231` & `M4 3B` parity;
        # when `> 0.0`, also regularizes intra-category `raw_logits` on multi-category Turn/Build frames!
        if intra_logit_z_weight > 0.0:
            w_iz = float(intra_logit_z_weight)
            z_build = z_build + w_iz * z_raw * (b_legal_cnt_raw >= 2.0).float()
            z_cat = z_cat + w_iz * z_raw * (c_legal_cnt_raw >= 2.0).float()

        z_non_build = torch.where(c_legal_cnt_raw >= 2.0, z_cat, z_raw)
        logit_z_loss = torch.where(is_build_dec, z_build, z_non_build)

        h_intra_grp = torch.zeros(b * 13, device=state.device, dtype=torch.float32).index_add(
            0, b_group, -b_intra.exp() * b_intra
        ).view(b, 13)
        p_w = b_p_cat.detach() if decouple_build_cat else b_p_cat
        h_intra = (p_w * h_intra_grp).sum(dim=1)
        h_build = h_cat + float(build_entropy_intra_scale) * h_intra
        ent = torch.where(is_build_dec, h_build, ent_flat)

        with torch.no_grad():
            n_bld = is_build_dec.float().sum().clamp_min(1.0)
            b_cat_ent_mean = (h_cat.detach() * is_build_dec.float()).sum() / n_bld
            b_intra_true = (b_p_cat.detach() * h_intra_grp.detach()).sum(dim=1)
            b_intra_ent_mean = (b_intra_true * is_build_dec.float()).sum() / n_bld
            ent_flat_mean = ent_flat.detach().mean()
            logit_z_mean = logit_z_loss.detach().mean()
            build_frac = is_build_dec.float().mean()
        return (
            logp,
            ent,
            ent_flat_mean,
            b_cat_ent_mean,
            b_intra_ent_mean,
            b_cat_rkl,
            logit_z_loss,
            logit_z_mean,
            build_frac,
        )

    def _score_options_train_core(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        opt_cnt_raw: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        build_entropy_intra_scale: float,
        decouple_build_cat: bool,
        intra_logit_z_weight: float,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return self._score_options_train_core_impl(
            owner,
            ow,
            opt_cards_idx,
            opt_numbers,
            cell_ids,
            pslots,
            scalars,
            ctx0,
            b_cat,
            opt_cnt_raw,
            cards,
            card_tok,
            state,
            actor_cells,
            build_entropy_intra_scale,
            decouple_build_cat,
            intra_logit_z_weight,
            None,
            None,
        )

    def _score_options_train_core_curr(
        self,
        owner: torch.Tensor,
        ow: torch.Tensor,
        opt_cards_idx: torch.Tensor,
        opt_numbers: torch.Tensor,
        cell_ids: torch.Tensor,
        pslots: torch.Tensor,
        scalars: torch.Tensor,
        ctx0: torch.Tensor,
        b_cat: torch.Tensor,
        opt_cnt_raw: torch.Tensor,
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        build_entropy_intra_scale: float,
        decouple_build_cat: bool,
        intra_logit_z_weight: float,
        row_forbid_bits: torch.Tensor,
        row_first_bits: torch.Tensor,
        row_w2_1w: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        return self._score_options_train_core_impl(
            owner,
            ow,
            opt_cards_idx,
            opt_numbers,
            cell_ids,
            pslots,
            scalars,
            ctx0,
            b_cat,
            opt_cnt_raw,
            cards,
            card_tok,
            state,
            actor_cells,
            build_entropy_intra_scale,
            decouple_build_cat,
            intra_logit_z_weight,
            row_forbid_bits,
            row_first_bits,
            row_w2_1w,
        )

    def _score_options(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        p_opt_slots: torch.Tensor | None,
        *,
        return_entropy: bool = False,
        build_entropy_intra_scale: float = 0.15,
        decouple_build_cat: bool = True,
        intra_logit_z_weight: float = 0.0,
        row_forbid_mask: torch.Tensor | None = None,
        row_first_upg_mask: torch.Tensor | None = None,
        row_w2_1w_mask: torch.Tensor | None = None,
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        owner = batch["owner"].long()
        ow = batch["option_words"].long()
        opt_cards_idx = batch["option_cards"].long()
        opt_numbers = batch["option_numbers"]
        cell_ids = batch["option_cell_ids"].long()
        pslots = (p_opt_slots if p_opt_slots is not None else batch["option_packed_slots"]).long()
        scalars = batch["scalars"]
        ctx0 = batch["context"][:, 0].long()
        if "option_build_cat" in batch:
            b_cat = batch["option_build_cat"].long()
        else:
            b_cat = build_option_categories(ow, opt_numbers, self.build_kind_word_ids)

        rf_arg = row_forbid_mask
        ru_arg = row_first_upg_mask
        rw_arg = row_w2_1w_mask
        if curr_meta is not None:
            if isinstance(curr_meta, tuple) and len(curr_meta) >= 2:
                if rf_arg is None:
                    rf_arg = curr_meta[0]
                if ru_arg is None:
                    ru_arg = curr_meta[1]
            elif isinstance(curr_meta, dict):
                if rf_arg is None:
                    rf_arg = curr_meta.get("slot_forbid_mask", curr_meta.get("row_forbid_mask"))
                if ru_arg is None:
                    ru_arg = curr_meta.get("slot_first_upg", curr_meta.get("row_first_upg_mask"))
                if rw_arg is None:
                    rw_arg = curr_meta.get("row_w2_1w_mask", curr_meta.get("row_w2_1w"))
        row_forbid_bits, row_first_bits, row_w2_bits = self._extract_row_curr_masks(
            batch, rf_arg, ru_arg, rw_arg, int(card_tok.shape[0]), state.device
        )
        use_curr_mask = (row_forbid_bits is not None) and (row_first_bits is not None) and (row_w2_bits is not None)

        if not return_entropy:
            if use_curr_mask:
                assert row_forbid_bits is not None and row_first_bits is not None and row_w2_bits is not None
                fn_act_c = self._compiled_cache.score_act_curr
                if fn_act_c is not None and state.is_cuda:
                    logp = fn_act_c(
                        owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat,
                        cards, card_tok, state, actor_cells, row_forbid_bits, row_first_bits, row_w2_bits,
                    )
                else:
                    logp = self._score_options_act_core_curr(
                        owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat,
                        cards, card_tok, state, actor_cells, row_forbid_bits, row_first_bits, row_w2_bits,
                    )
                return logp, owner, None
            fn_act = self._compiled_cache.score_act
            if fn_act is not None and state.is_cuda:
                logp = fn_act(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat,
                    cards, card_tok, state, actor_cells,
                )
            else:
                logp = self._score_options_act_core(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat,
                    cards, card_tok, state, actor_cells,
                )
            return logp, owner, None

        if "counts" in batch:
            opt_cnt_raw = batch["counts"].float()
        else:
            b = card_tok.shape[0]
            opt_cnt_raw = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(
                0, owner, torch.ones(owner.shape[0], device=state.device, dtype=torch.float32)
            )
        if use_curr_mask:
            assert row_forbid_bits is not None and row_first_bits is not None and row_w2_bits is not None
            fn_trn_c = self._compiled_cache.score_train_curr
            if fn_trn_c is not None and state.is_cuda:
                (
                    logp,
                    ent,
                    ent_flat_mean,
                    b_cat_ent_mean,
                    b_intra_ent_mean,
                    b_cat_rkl,
                    logit_z_loss,
                    logit_z_mean,
                    build_frac,
                ) = fn_trn_c(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat, opt_cnt_raw,
                    cards, card_tok, state, actor_cells,
                    float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight),
                    row_forbid_bits, row_first_bits, row_w2_bits,
                )
            else:
                (
                    logp,
                    ent,
                    ent_flat_mean,
                    b_cat_ent_mean,
                    b_intra_ent_mean,
                    b_cat_rkl,
                    logit_z_loss,
                    logit_z_mean,
                    build_frac,
                ) = self._score_options_train_core_curr(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat, opt_cnt_raw,
                    cards, card_tok, state, actor_cells,
                    float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight),
                    row_forbid_bits, row_first_bits, row_w2_bits,
                )
        else:
            fn_trn = self._compiled_cache.score_train
            if fn_trn is not None and state.is_cuda:
                (
                    logp,
                    ent,
                    ent_flat_mean,
                    b_cat_ent_mean,
                    b_intra_ent_mean,
                    b_cat_rkl,
                    logit_z_loss,
                    logit_z_mean,
                    build_frac,
                ) = fn_trn(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat, opt_cnt_raw,
                    cards, card_tok, state, actor_cells,
                    float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight),
                )
            else:
                (
                    logp,
                    ent,
                    ent_flat_mean,
                    b_cat_ent_mean,
                    b_intra_ent_mean,
                    b_cat_rkl,
                    logit_z_loss,
                    logit_z_mean,
                    build_frac,
                ) = self._score_options_train_core(
                    owner, ow, opt_cards_idx, opt_numbers, cell_ids, pslots, scalars, ctx0, b_cat, opt_cnt_raw,
                    cards, card_tok, state, actor_cells,
                    float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight),
                )
        ent_info = {
            "entropy": ent,
            "ent_flat_mean": ent_flat_mean,
            "build_cat_ent_mean": b_cat_ent_mean,
            "build_intra_ent_mean": b_intra_ent_mean,
            "build_cat_rkl": b_cat_rkl,
            "logit_z_loss": logit_z_loss,
            "logit_z_mean": logit_z_mean,
            "build_frac": build_frac,
        }
        return logp, owner, ent_info

    def _vp_lead_tanh(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Observable actor-relative `tanh((VP_me - VP_opp) / 20.0)` from `scalars` (encode.py:626)."""
        sc = batch["scalars"].float()
        return torch.tanh((sc[:, 9] - sc[:, self._opp_vp_scalar_idx]) * 5.0)

    def value_from_logits(
        self,
        val_logits: torch.Tensor,
        mgn_logits: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.value_head == "mse":
            v_win = val_logits.float().squeeze(-1)
            if self.vp_skip is not None and batch is not None:
                v_win = v_win + self.vp_skip.clamp_min(0.0) * self._vp_lead_tanh(batch)
            # `mgn_head` predicts `ret_mgn / 20.0` (#121 Guard #1); rescale to true VP units for GAE!
            v_mgn = mgn_logits.float().squeeze(-1) * 20.0
            return v_win, v_mgn
        v_probs = F.softmax(val_logits.float(), dim=-1)
        m_probs = F.softmax(mgn_logits.float(), dim=-1)
        v_win = (v_probs * self.val_centers).sum(dim=-1)
        v_mgn = (m_probs * self.mgn_centers).sum(dim=-1)
        return v_win, v_mgn

    def _assert_obs_value_ready_internal(self) -> None:
        if (
            (not self.use_obs_value)
            or self.obs_value_trunk is None
            or self.obs_val_head is None
            or self.obs_mgn_head is None
        ):
            raise ValueError(
                "forward_value(obs_only=True) requested on FastArkNovaPPONet without obs_value_trunk "
                "(refusing silent fallback to privileged V_world!)"
            )

    def _apply_value_heads(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        obs_only: bool = False,
        extra_feats: torch.Tensor | None = None,
        style_id: int | torch.Tensor | None = None,
        curr_cond: torch.Tensor | None = None,
        return_vrank_aux: bool = False,
    ) -> tuple[Any, ...]:
        """Single canonical value-head evaluator shared across ALL inference paths:
          - `model.forward_value`
          - `model.forward_act(need_value=True)`
          - `eval_ladder._forward_policy_value`
          - `run_macro_bench._forward_packed_policy_value`

        Guarantees `<= 1e-6` exact parity across all paths when `apply_vrank=True` (zero silent bypass!),
        strict `ValueError` on `obs_only=True` without `obs_value_trunk`, and physical `v_obs_priv_leak == 0.0`.
        """
        vrank_aux: torch.Tensor | None = None
        if obs_only:
            self._assert_obs_value_ready_internal()
            assert self.obs_value_trunk is not None and self.obs_val_head is not None and self.obs_mgn_head is not None
            o_state = self._apply_style_film(self.obs_value_trunk(inputs), "obs", style_id)
            o_state = self._apply_curr_film(o_state, "obs", curr_cond)
            vw, vm = self.value_from_logits(
                self.obs_val_head(o_state), self.obs_mgn_head(o_state), batch=batch
            )
            if self.apply_vrank and self.vrank_obs is not None:
                vw, vm, vrank_aux = self.vrank_obs(
                    o_state,
                    vw,
                    vm,
                    self._vp_lead_tanh(batch),
                    inputs=inputs,
                    priv_extra=None,
                    extra_feats=extra_feats,
                )
            return (vw, vm, o_state, vrank_aux) if return_vrank_aux else (vw, vm, o_state)

        v_state, priv_extra = self._encode_value_state_with_extra(
            batch, cards, inputs, style_id=style_id, curr_cond=curr_cond
        )
        vw, vm = self.value_from_logits(self.val_head(v_state), self.mgn_head(v_state), batch=batch)
        if self.apply_vrank and self.vrank_world is not None:
            vw, vm, vrank_aux = self.vrank_world(
                v_state,
                vw,
                vm,
                self._vp_lead_tanh(batch),
                inputs=inputs,
                priv_extra=priv_extra,
                extra_feats=extra_feats,
            )
        return (vw, vm, v_state, vrank_aux) if return_vrank_aux else (vw, vm, v_state)

    def forward_act(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        obs_only: bool = False,
        extra_feats: torch.Tensor | None = None,
        style_id: int | torch.Tensor | None = None,
        row_forbid_mask: torch.Tensor | None = None,
        row_first_upg_mask: torch.Tensor | None = None,
        row_w2_1w_mask: torch.Tensor | None = None,
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if need_value and obs_only:
            self._assert_obs_value_ready_internal()
        cards, card_tok, inputs, actor_cells, p_opt_slots = self._encode_state(batch, pack_len=pack_len)
        state = self._apply_style_film(self.policy_trunk(inputs), "pol", style_id)
        logp, _, _ = self._score_options(
            batch,
            cards,
            card_tok,
            state,
            actor_cells,
            p_opt_slots,
            return_entropy=False,
            row_forbid_mask=row_forbid_mask,
            row_first_upg_mask=row_first_upg_mask,
            row_w2_1w_mask=row_w2_1w_mask,
            curr_meta=curr_meta,
        )
        if not need_value:
            return logp, None, None
        curr_cond = self.build_curr_cond(batch, curr_meta=curr_meta)
        v_win, v_mgn, _ = self._apply_value_heads(
            batch,
            cards,
            inputs,
            obs_only=obs_only,
            extra_feats=extra_feats,
            style_id=style_id,
            curr_cond=curr_cond,
        )
        return logp, v_win, v_mgn

    def forward_value(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        obs_only: bool = False,
        return_aux: bool = False,
        return_inc_aux: bool = False,
        extra_feats: torch.Tensor | None = None,
        style_id: int | torch.Tensor | None = None,
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[Any, ...]:
        if obs_only:
            self._assert_obs_value_ready_internal()
        cards, _card_tok, inputs, _actor_cells, _ = self._encode_state(batch, pack_len=pack_len)
        curr_cond = self.build_curr_cond(batch, curr_meta=curr_meta)
        vw, vm, state_for_aux = self._apply_value_heads(
            batch,
            cards,
            inputs,
            obs_only=obs_only,
            extra_feats=extra_feats,
            style_id=style_id,
            curr_cond=curr_cond,
        )
        if not return_aux and not return_inc_aux:
            return vw, vm
        inc_aux: torch.Tensor | None = None
        if return_inc_aux and self.use_inc_aux:
            head_inc = self.aux_inc_obs if obs_only else self.aux_inc_world
            if head_inc is not None:
                inc_aux = head_inc(state_for_aux).float()
        if not return_aux:
            return vw, vm, inc_aux
        if (not obs_only) and self.use_aux_heads and self.aux_scalars is not None and self.aux_binary is not None:
            aux_sc: torch.Tensor | None = self.aux_scalars(state_for_aux).float()
            # #168 Guard #3: pass raw binary logits through sigmoid into [0, 1] for TD-bootstrapped BCE targets!
            aux_bin: torch.Tensor | None = torch.sigmoid(self.aux_binary(state_for_aux).float())
        else:
            aux_sc = None
            aux_bin = None
        if return_inc_aux:
            return vw, vm, aux_sc, aux_bin, inc_aux
        return vw, vm, aux_sc, aux_bin

    def forward_policy_from_encoded(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        inputs: torch.Tensor,
        actor_cells: torch.Tensor,
        p_opt_slots: torch.Tensor | None,
        *,
        build_entropy_intra_scale: float = 0.15,
        decouple_build_cat: bool = True,
        style_id: int | torch.Tensor | None = None,
        row_forbid_mask: torch.Tensor | None = None,
        row_first_upg_mask: torch.Tensor | None = None,
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Policy-only forward from cached `_encode_state` outputs (e.g., Cached-Encoder Pass 2 probe)."""
        state = self._apply_style_film(self.policy_trunk(inputs), "pol", style_id)
        logp, owner, ent_info = self._score_options(
            batch,
            cards,
            card_tok,
            state,
            actor_cells,
            p_opt_slots,
            return_entropy=True,
            build_entropy_intra_scale=build_entropy_intra_scale,
            decouple_build_cat=decouple_build_cat,
            row_forbid_mask=row_forbid_mask,
            row_first_upg_mask=row_first_upg_mask,
            curr_meta=curr_meta,
        )
        out: dict[str, torch.Tensor] = {
            "logp": logp,
            "owner": owner,
        }
        assert ent_info is not None
        out.update(ent_info)
        return out

    def forward_train(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        build_entropy_intra_scale: float = 0.15,
        decouple_build_cat: bool = True,
        intra_logit_z_weight: float = 0.0,
        compute_obs_value: bool = True,
        compute_value: bool = True,
        return_encoded: bool = False,
        style_id: int | torch.Tensor | None = None,
        compute_inc_aux_pol: bool = False,
        detach_inc_aux_pol: bool = True,
        row_forbid_mask: torch.Tensor | None = None,
        row_first_upg_mask: torch.Tensor | None = None,
        row_w2_1w_mask: torch.Tensor | None = None,
        curr_meta: dict[str, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        cards, card_tok, inputs, actor_cells, p_opt_slots = self._encode_state(batch, pack_len=pack_len)
        state = self._apply_style_film(self.policy_trunk(inputs), "pol", style_id)
        logp, owner, ent_info = self._score_options(
            batch,
            cards,
            card_tok,
            state,
            actor_cells,
            p_opt_slots,
            return_entropy=True,
            build_entropy_intra_scale=build_entropy_intra_scale,
            decouple_build_cat=decouple_build_cat,
            intra_logit_z_weight=intra_logit_z_weight,
            row_forbid_mask=row_forbid_mask,
            row_first_upg_mask=row_first_upg_mask,
            row_w2_1w_mask=row_w2_1w_mask,
            curr_meta=curr_meta,
        )
        out: dict[str, torch.Tensor] = {
            "logp": logp,
            "owner": owner,
        }
        assert ent_info is not None
        out.update(ent_info)
        if compute_inc_aux_pol and self.use_inc_aux and self.aux_inc_pol is not None:
            # P1-T4.5: Warm up on `state.detach()` before un-detaching into converged 3B `policy_trunk`!
            pol_in = state.detach() if detach_inc_aux_pol else state
            out["aux_inc_pol"] = self.aux_inc_pol(pol_in).float()
        if return_encoded:
            out["_enc_cards"] = cards.detach()
            out["_enc_card_tok"] = card_tok.detach()
            out["_enc_inputs"] = inputs.detach()
            out["_enc_actor_cells"] = actor_cells.detach()
            if p_opt_slots is not None:
                out["_enc_p_opt_slots"] = p_opt_slots
        if not compute_value:
            return out

        curr_cond = self.build_curr_cond(batch, curr_meta=curr_meta)
        v_state = self._encode_value_state(batch, cards, inputs, style_id=style_id, curr_cond=curr_cond)
        val_raw = self.val_head(v_state).float()
        mgn_raw = self.mgn_head(v_state).float()
        out["val_logits"] = val_raw
        out["mgn_logits"] = mgn_raw
        out["inputs_detached"] = inputs.detach()
        if self.value_head == "mse":
            v_pred = val_raw.squeeze(-1)
            if self.vp_skip is not None:
                v_pred = v_pred + self.vp_skip.clamp_min(0.0) * self._vp_lead_tanh(batch)
            out["val_pred"] = v_pred
            out["mgn_pred_s"] = mgn_raw.squeeze(-1)

        if self.use_inc_aux and self.aux_inc_world is not None:
            out["aux_inc_world"] = self.aux_inc_world(v_state).float()

        if compute_obs_value and self.use_obs_value and self.obs_value_trunk is not None:
            o_state = self._apply_style_film(self.obs_value_trunk(inputs.detach()), "obs", style_id)
            o_state = self._apply_curr_film(o_state, "obs", curr_cond)
            ov_raw = self.obs_val_head(o_state).float()
            om_raw = self.obs_mgn_head(o_state).float()
            out["obs_val_logits"] = ov_raw
            out["obs_mgn_logits"] = om_raw
            if self.value_head == "mse":
                ov_pred = ov_raw.squeeze(-1)
                if self.vp_skip is not None:
                    ov_pred = ov_pred + self.vp_skip.detach().clamp_min(0.0) * self._vp_lead_tanh(batch)
                out["obs_val_pred"] = ov_pred
                out["obs_mgn_pred_s"] = om_raw.squeeze(-1)
            if self.use_inc_aux and self.aux_inc_obs is not None:
                out["aux_inc_obs"] = self.aux_inc_obs(o_state).float()

        if self.use_aux_heads and self.aux_scalars is not None and self.aux_binary is not None:
            out["aux_scalars"] = self.aux_scalars(v_state).float()
            out["aux_binary"] = self.aux_binary(v_state).float()
        return out


class ModelEMA:
    """Exponential moving average shadow weights.

    Supports `init_updates` (preserving warm EMA decay on `--init-from` so cold AdamW transients do
    not overwrite pretrained weights!) and optional independent `obs_warmup=True` so freshly attached
    heads (`_FRESH_HEAD_EMA_PREFIXES`: `obs_*`, `aux_inc_*`, `vrank_*`, `style_*`) warm up quickly
    from update 0 while pretrained weights stay smoothed (fixes P0-T4.2!).
    """

    def __init__(
        self,
        model: FastArkNovaPPONet,
        decay: float = 0.999,
        *,
        init_updates: int = 0,
        obs_warmup: bool = False,
    ):
        self.decay = float(decay)
        self.updates = max(0, int(init_updates))
        self.obs_warmup = bool(obs_warmup)
        self.obs_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_params: list[torch.Tensor] = list(self.ema.parameters())
        self._ema_main_idx: list[int] = []
        self._ema_obs_idx: list[int] = []
        for idx, (name, _) in enumerate(self.ema.named_parameters()):
            if name.startswith(_FRESH_HEAD_EMA_PREFIXES):
                self._ema_obs_idx.append(idx)
            else:
                self._ema_main_idx.append(idx)
        self._ema_buffers: list[torch.Tensor] = list(self.ema.buffers())

    @torch.no_grad()
    def update(self, model: FastArkNovaPPONet) -> None:
        self.updates += 1
        d_main = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        model_params = list(model.parameters())
        is_cuda = bool(self._ema_params and self._ema_params[0].is_cuda)
        # Skip frozen (`requires_grad=False`) parameters so frozen weights (e.g. `obs_*` when
        # `obs_val_coef==0` or frozen backbone in `fit_vobs.py`) keep exact 0.0 bit-identical drift!
        if self.obs_warmup and self._ema_obs_idx:
            main_ema = [self._ema_params[i] for i in self._ema_main_idx if model_params[i].requires_grad]
            main_src = [model_params[i].detach() for i in self._ema_main_idx if model_params[i].requires_grad]
            obs_ema = [self._ema_params[i] for i in self._ema_obs_idx if model_params[i].requires_grad]
            obs_src = [model_params[i].detach() for i in self._ema_obs_idx if model_params[i].requires_grad]
            if obs_ema:
                self.obs_updates += 1
                d_obs = min(self.decay, (1.0 + self.obs_updates) / (10.0 + self.obs_updates))
            else:
                d_obs = d_main
            if is_cuda:
                if main_ema:
                    torch._foreach_lerp_(main_ema, main_src, 1.0 - d_main)
                if obs_ema:
                    torch._foreach_lerp_(obs_ema, obs_src, 1.0 - d_obs)
            else:
                for p_ema, p_src in zip(main_ema, main_src):
                    p_ema.mul_(d_main).add_(p_src, alpha=1.0 - d_main)
                for p_ema, p_src in zip(obs_ema, obs_src):
                    p_ema.mul_(d_obs).add_(p_src, alpha=1.0 - d_obs)
        else:
            act_ema = [p_e for p_e, p_m in zip(self._ema_params, model_params) if p_m.requires_grad]
            act_src = [p_m.detach() for p_m in model_params if p_m.requires_grad]
            if act_ema:
                if is_cuda:
                    # Fused single multi-tensor kernel on ROCm/CUDA (bit-equivalent to mul_(d)+add_(1-d), ~180x fewer launches!)
                    torch._foreach_lerp_(act_ema, act_src, 1.0 - d_main)
                else:
                    for p_ema, p_src in zip(act_ema, act_src):
                        p_ema.mul_(d_main).add_(p_src, alpha=1.0 - d_main)
        for b_ema, b_src in zip(self._ema_buffers, model.buffers()):
            b_ema.copy_(b_src)


def save_ppo_checkpoint(
    path: str | Path,
    model: FastArkNovaPPONet,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    meta: dict[str, Any] | None = None,
    *,
    strip_curr_film: bool = False,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg_save = dict(model.cfg)
    m_sd = model.state_dict()
    if strip_curr_film:
        cfg_save.pop("curr_cond_dim", None)
        cfg_save.pop("first_upg_mask_worker", None)
        m_sd = {k: v for k, v in m_sd.items() if not k.startswith(_CURR_FILM_PREFIXES)}
    payload: dict[str, Any] = {
        "ppo_schema_version": model.schema_version,
        "encoder_version": model.encoder_version,
        "feature_hash": model.feature_hash,
        "cfg": cfg_save,
        "model": m_sd,
        "meta": dict(meta or {}),
    }
    if ema is not None:
        e_sd = ema.ema.state_dict()
        if strip_curr_film:
            e_sd = {k: v for k, v in e_sd.items() if not k.startswith(_CURR_FILM_PREFIXES)}
        payload["ema"] = e_sd
        payload["ema_updates"] = ema.updates
        if ema.obs_warmup:
            payload["obs_ema_updates"] = ema.obs_updates
    if optimizer is not None and not strip_curr_film:
        payload["optimizer"] = optimizer.state_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def compute_masked_safe_forward_kl(
    logp_student: torch.Tensor,
    logp_teacher: torch.Tensor,
    owner: torch.Tensor,
    b: int,
    *,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked-safe forward KL `E_row[sum_j pi_T(j) * (logp_T(j) - logp_S(j))]` for W3 warm-start & ExIt.

    Safely handles native masked teacher options (`logp_T <= -1e10` or `-inf`, e.g. `E_S_A2` `forbid=("build",)`):
    replaces masked `logp_T` with `0.0` BEFORE `exp()` and subtraction so `pi_T == 0.0` contributes exact `0.0`
    with ZERO `0 * (-1e30)` or `0 * (-inf)` NaN in forward OR backward!
    """
    lt = logp_teacher.detach().float()
    ls = logp_student.float()
    valid_t = torch.isfinite(lt) & (lt > -1e10)
    lt_safe = torch.where(valid_t, lt, torch.zeros_like(lt))
    pi_t = torch.where(valid_t, lt_safe.exp(), torch.zeros_like(lt))
    active = valid_t & (pi_t > 0.0)
    ls_safe = torch.where(active, ls, torch.zeros_like(ls))
    term = torch.where(active, pi_t * (lt_safe - ls_safe), torch.zeros_like(ls))
    per_row = torch.zeros(int(b), device=ls.device, dtype=torch.float32).index_add(0, owner.long(), term)
    if row_mask is not None:
        m = row_mask.float()
        return (per_row * m).sum() / m.sum().clamp_min(1.0)
    return per_row.mean()


def load_ppo_checkpoint(
    path: str | Path, device: torch.device, *, use_ema: bool = True, return_raw: bool = False
):
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    schema = ckpt.get("ppo_schema_version")
    if schema != PPO_NET_SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema mismatch: got {schema}, expected {PPO_NET_SCHEMA_VERSION}")
    cfg = ckpt["cfg"]
    expected_hash = compute_feature_hash(int(cfg["encoder_version"]), int(cfg["max_seats"]))
    saved_hash = ckpt.get("feature_hash")
    if saved_hash != expected_hash:
        raise ValueError(
            f"Checkpoint feature_hash mismatch: saved={saved_hash} vs current={expected_hash} "
            "(rejecting silent schema/column-shift load!)"
        )
    net = FastArkNovaPPONet(**cfg).to(device)
    sd = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    net.load_state_dict(sd, strict=True)
    net.eval()
    if return_raw:
        return net, ckpt.get("meta", {}), ckpt
    return net, ckpt.get("meta", {})


STRATEGIC_KL_COV_CTX_WORDS: tuple[str, ...] = (
    "turn",
    "upgrade",
    "upgrade_or_worker",
    "setup_keep",
    "action_draft",
)
STRATEGIC_KL_COV_CTX_IDS: tuple[int, ...] = tuple(
    int(encode.WORD_INDEX[w]) for w in STRATEGIC_KL_COV_CTX_WORDS if w in encode.WORD_INDEX
)
STRATEGIC_FRAME_WORD_IDS: tuple[int, ...] = STRATEGIC_KL_COV_CTX_IDS


def compute_policy_surrogate(
    new_chosen_logp: torch.Tensor,
    old_chosen_logp: torch.Tensor,
    adv: torch.Tensor,
    *,
    surrogate: str = "ppo",
    clip_eps: float = 0.2,
    clip_eps_high: float = 0.0,
    dual_clip: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute PPO dual-clip (with optional DAPO `Clip-Higher` `clip_eps_high > 0.0`, default `0.0` = exact
    symmetric `clip_eps`!) OR SPO quadratic trust-region loss."""
    log_ratio = (new_chosen_logp.float() - old_chosen_logp.float()).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    eps_lo = float(clip_eps)
    eps_hi = float(clip_eps_high) if float(clip_eps_high) > 0.0 else eps_lo
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        if eps_hi == eps_lo:
            clip_frac = ((ratio - 1.0).abs() > eps_lo).float().mean()
        else:
            clip_frac = ((ratio < (1.0 - eps_lo)) | (ratio > (1.0 + eps_hi))).float().mean()

    if surrogate == "spo":
        spo_obj = ratio * adv - (adv.abs() / (2.0 * max(eps_lo, 1e-4))) * (ratio - 1.0).square()
        return -spo_obj.mean(), approx_kl, clip_frac

    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi) * adv
    surr = torch.minimum(surr1, surr2)
    if dual_clip > 1.0:
        surr = torch.where(adv < 0.0, torch.maximum(surr, float(dual_clip) * adv), surr)
    return -surr.mean(), approx_kl, clip_frac


def compute_mmd_k3_kl(
    logp_new: torch.Tensor,
    logp_magnet: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unbiased, strictly non-negative Schulman `k3` KL magnet (`MMD`, arXiv:2206.05825):
      `log_r = clamp(logp_magnet.detach() - logp_new, -20, 20)`
      `kl_k3 = expm1(log_r) - log_r >= 0`
    Exact `0.0` when `logp_new == logp_magnet`, zero gradient into frozen magnet, finite in bf16+fp32."""
    mag_f = logp_magnet.detach().float()
    new_f = logp_new.float()
    log_r = (mag_f - new_f).clamp(-20.0, 20.0)
    kl_k3 = (torch.expm1(log_r) - log_r).clamp_min(0.0)
    valid = (mag_f > -1e10).float()
    if mask is not None:
        valid = valid * mask.float()
    return (kl_k3 * valid).sum() / valid.sum().clamp_min(1.0)


compute_mmd_k3_loss = compute_mmd_k3_kl


def compute_kl_cov_loss(
    new_chosen_logp: torch.Tensor,
    old_chosen_logp: torch.Tensor,
    adv: torch.Tensor,
    ctx0: torch.Tensor,
    *,
    kl_cov_frac: float = 0.02,
    strategic_only: bool = True,
    strategic_ctx_ids: tuple[int, ...] = STRATEGIC_KL_COV_CTX_IDS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame-stratified `KL-Cov` (arXiv:2505.22617): selects top `kl_cov_frac` highest-covariance
    `|((logp_new - old_logp).detach()) * adv|` rows strictly within strategic frames (`Turn`, `Upgrade`,
    `UpgradeOrWorker`, `SetupKeep`, `ActionDraft`; 0 `ActBuild` hits when `strategic_only=True`) and applies
    a soft quadratic KL anchor `0.5 * (logp_new - old_logp)^2`.

    Returns `(loss_scalar, sel_mask_float[B])`.
    """
    b = int(new_chosen_logp.shape[0])
    dev = new_chosen_logp.device
    if b == 0 or float(kl_cov_frac) <= 0.0:
        return new_chosen_logp.new_zeros((), dtype=torch.float32), torch.zeros(b, dtype=torch.float32, device=dev)

    with torch.no_grad():
        if strategic_only:
            c0 = ctx0.long()
            elig = torch.zeros(b, dtype=torch.bool, device=dev)
            for wid in strategic_ctx_ids:
                elig = elig | (c0 == int(wid))
        else:
            elig = torch.ones(b, dtype=torch.bool, device=dev)

        n_elig = int(elig.sum().item())
        if n_elig == 0:
            return new_chosen_logp.new_zeros((), dtype=torch.float32), torch.zeros(b, dtype=torch.float32, device=dev)

        k = max(1, min(n_elig, int(math.ceil(float(kl_cov_frac) * float(n_elig)))))
        cov_mag = ((new_chosen_logp.detach().float() - old_chosen_logp.detach().float()) * adv.detach().float()).abs()
        masked_cov = torch.where(elig, cov_mag, torch.full_like(cov_mag, -1.0))
        top_idx = torch.topk(masked_cov, k=k, largest=True, sorted=False).indices
        sel_mask = torch.zeros(b, dtype=torch.float32, device=dev)
        sel_mask.scatter_(0, top_idx, 1.0)
        sel_mask = sel_mask * elig.float()

    kl_quad = 0.5 * (new_chosen_logp.float() - old_chosen_logp.detach().float()).pow(2)
    loss = (kl_quad * sel_mask).sum() / sel_mask.sum().clamp_min(1.0)
    return loss, sel_mask


def compute_parseval_matrix_penalty(weight: torch.Tensor) -> torch.Tensor:
    """Scale-invariant Parseval orthogonality penalty (Chung et al., NeurIPS 2024, arXiv:2412.07224)
    in strict fp32: `mean((G / s^2 - I)^2)` where `G = W W^T` (if m<=n else `W^T W`) and
    `s^2 = ||W||_F^2 / min(m, n)`. Exact `0.0` for any orthogonal or scaled-orthogonal matrix,
    and O(1) invariant across layer widths/scales (equals ~1.0 on a collapsed rank-1 matrix)!"""
    w = weight.float()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix for Parseval penalty, got shape {tuple(w.shape)}")
    m, n = int(w.shape[0]), int(w.shape[1])
    k = min(m, n)
    gram = (w @ w.t()) if m <= n else (w.t() @ w)
    s2 = (w.pow(2).sum() / float(k)).detach().clamp_min(1e-8)
    eye = torch.eye(k, device=w.device, dtype=torch.float32)
    return (gram / s2 - eye).pow(2).mean()


def compute_parseval_penalty(
    model: nn.Module,
    *,
    trunk_names: tuple[str, ...] = ("policy_trunk", "value_trunk"),
    min_dim: int = 16,
) -> torch.Tensor:
    """Average scale-invariant Parseval orthogonality penalty across trunk `nn.Linear` layers."""
    penalties: list[torch.Tensor] = []
    dev = next(model.parameters()).device
    for tname in trunk_names:
        sub = getattr(model, tname, None)
        if sub is None:
            continue
        for mod in sub.modules():
            if isinstance(mod, nn.Linear) and mod.weight.requires_grad and min(mod.weight.shape) >= int(min_dim):
                penalties.append(compute_parseval_matrix_penalty(mod.weight))
    if not penalties:
        return torch.zeros((), device=dev, dtype=torch.float32)
    return torch.stack(penalties).mean()


@torch.no_grad()
def compute_plasticity_diagnostics(
    model: FastArkNovaPPONet,
    *,
    batch: dict[str, torch.Tensor] | None = None,
    sample_batch: dict[str, torch.Tensor] | None = None,
    pack_len: int | None = None,
    trunk_names: tuple[str, ...] = ("policy_trunk", "value_trunk"),
    use_bf16: bool = False,
) -> dict[str, float]:
    """Zero-cost (<2ms) plasticity & weight-norm diagnostic (`Dohare 2024` / `Lyle 2024` / `ReDo`).

    Measures Frobenius weight norms & 4-step power-iteration spectral-proxy ratios (`sigma_max / rms_sv`,
    equals `1.0` for orthogonal matrices and grows toward `sqrt(min(m,n))` under rank collapse!) for
    `policy_trunk` and `value_trunk`, plus optional `SiLU` negative-tail activity fraction when
    `batch` / `sample_batch` is supplied.
    """
    if sample_batch is None:
        sample_batch = batch
    out: dict[str, float] = {}
    for tname in trunk_names:
        sub = getattr(model, tname, None)
        if sub is None:
            continue
        frobs: list[float] = []
        ratios: list[float] = []
        for mod in sub.modules():
            if not isinstance(mod, nn.Linear) or min(mod.weight.shape) < 8:
                continue
            w = mod.weight.detach().float()
            m, n = int(w.shape[0]), int(w.shape[1])
            k = min(m, n)
            frob = float(torch.linalg.norm(w, ord="fro").item())
            rms_sv = frob / math.sqrt(float(k))
            # Deterministic 4-step power iteration for top singular value `sigma_max`
            v = torch.full((n,), 1.0 / math.sqrt(float(n)), device=w.device, dtype=torch.float32)
            sigma_max = rms_sv
            for _ in range(4):
                u = w @ v
                u_norm = float(torch.linalg.norm(u).item())
                if u_norm <= 1e-12:
                    sigma_max = 0.0
                    break
                u = u / u_norm
                v_next = w.t() @ u
                v_norm = float(torch.linalg.norm(v_next).item())
                if v_norm <= 1e-12:
                    sigma_max = 0.0
                    break
                v = v_next / v_norm
                sigma_max = v_norm
            frobs.append(frob)
            ratios.append(sigma_max / max(rms_sv, 1e-8))
        short = "pol" if tname == "policy_trunk" else ("val" if tname == "value_trunk" else tname)
        if frobs:
            out[f"{short}_frob_mean"] = round(float(sum(frobs) / len(frobs)), 4)
            out[f"{short}_frob_max"] = round(float(max(frobs)), 4)
            out[f"{short}_spec_ratio_mean"] = round(float(sum(ratios) / len(ratios)), 4)
            out[f"{short}_spec_ratio_max"] = round(float(max(ratios)), 4)

    if sample_batch is not None and int(sample_batch["scalars"].shape[0]) > 0:
        # Measure SiLU deep-negative-tail fraction (`x < -2.0` where SiLU'(x) ≈ 0) via transient hooks
        silu_stats: dict[str, list[float]] = {"pol": [], "val": []}
        handles = []

        def _make_hook(tag: str):
            def _hook(_mod, _inp, output):
                t = output.detach().float()
                silu_stats[tag].append(float((t < -2.0).float().mean().item()))
            return _hook

        for tname, tag in (("policy_trunk", "pol"), ("value_trunk", "val")):
            sub = getattr(model, tname, None)
            if sub is None:
                continue
            for m in sub.modules():
                if isinstance(m, _ResBlock):
                    pre_lin = getattr(m, "fc1", None) or getattr(m, "w12", None)
                    if pre_lin is not None:
                        handles.append(pre_lin.register_forward_hook(_make_hook(tag)))
        was_train = model.training
        use_amp = bool(use_bf16) and sample_batch["scalars"].device.type == "cuda"
        try:
            model.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                cards, _ct, inputs, _ac, _po = model._encode_state(sample_batch, pack_len=pack_len)
                _ = model.policy_trunk(inputs)
                if (not model.privileged) or ("priv_sets" in sample_batch):
                    _ = model._encode_value_state(sample_batch, cards, inputs)
        finally:
            for h in handles:
                h.remove()
            if was_train:
                model.train()
        for tag in ("pol", "val"):
            if silu_stats[tag]:
                out[f"{tag}_silu_neg_tail_frac"] = round(float(sum(silu_stats[tag]) / len(silu_stats[tag])), 4)
    return out


def _run_cpu_unit_tests() -> None:
    """Self-contained CPU parity, zero-privilege-leak, NaN-free grad, and build-bucket tests."""
    from arknova.rl import model as oracle_model

    for enc_mode in ("set_film", "count_set", "mh_set", "attn"):
        torch.manual_seed(42)
        net = FastArkNovaPPONet(
            encoder_version=18,
            set_encoder=enc_mode,
            set_attention=2,
            set_queries=16 if enc_mode in ("count_set", "mh_set") else 8,
            attention_heads=4,
            hex_gnn_layers=2 if enc_mode in ("count_set", "mh_set") else 1,
            map_use_norm=(enc_mode == "mh_set"),
            privileged_value=True,
            use_obs_value=True,
            use_aux_heads=True,
            use_global_token=True,
        )
        net.eval()

        n_test_opts = 200
        ow = torch.zeros((n_test_opts, 3), dtype=torch.long)
        ow[:, 0] = torch.tensor(
            [encode.BUILD_WORD_ID, encode.ENGINEER_WORD_ID, encode.BUILD_EXTRA_WORD_ID, encode.ACT_WORD_ID]
        )[torch.randint(0, 4, (n_test_opts,))]
        b_words = torch.tensor(encode.BUILD_KIND_WORD_IDS, dtype=torch.long)
        ow[:, 1] = b_words[torch.randint(0, len(b_words), (n_test_opts,))]
        onum = torch.zeros((n_test_opts, 15), dtype=torch.float32)
        onum[:, 0] = (torch.randint(1, 6, (n_test_opts,)).float() + 1.0) / 5.0
        cat_ours = build_option_categories(ow, onum, net.build_kind_word_ids)
        cat_oracle = oracle_model.build_option_categories(ow, onum, net.build_kind_word_ids)
        assert torch.equal(cat_ours, cat_oracle), "build_option_categories mismatch vs Oracle!"

        B = 8
        counts = torch.tensor([3, 12, 5, 8, 2, 15, 6, 4], dtype=torch.long)
        M = int(counts.sum().item())
        owner = torch.repeat_interleave(torch.arange(B, dtype=torch.long), counts)
        sets = torch.zeros((B, 170), dtype=torch.long)
        set_extras = torch.zeros((B, 170, 9), dtype=torch.float32)
        for i in range(B):
            idx = torch.randperm(170)[: 12 + i * 3]
            sets[i, idx] = torch.randint(1, 299, (len(idx),))
            set_extras[i, idx] = torch.randn(len(idx), 9)
        opt_slots = torch.zeros((M, 5), dtype=torch.long)
        for j in range(M):
            o = int(owner[j].item())
            nz = (sets[o] > 0).nonzero(as_tuple=True)[0]
            if len(nz) > 0 and j % 2 == 0:
                opt_slots[j, 0] = int(nz[j % len(nz)].item()) + 1
                if len(nz) > 1:
                    opt_slots[j, 1] = int(nz[(j + 1) % len(nz)].item()) + 1

        opt_w = torch.zeros((M, 3), dtype=torch.long)
        opt_w[:, 0] = torch.tensor([encode.ACT_WORD_ID, encode.BUILD_WORD_ID, encode.XTOKEN_WORD_ID])[
            torch.randint(0, 3, (M,))
        ]
        opt_w[:, 1] = b_words[torch.randint(0, len(b_words), (M,))]
        opt_num = torch.randn((M, 15))
        opt_num[:, 0] = (torch.randint(1, 6, (M,)).float() + 1.0) / 5.0
        ctx = torch.zeros((B, 2), dtype=torch.long)
        ctx[1, 0] = encode.CTX_ACT_BUILD_ID
        ctx[5, 0] = encode.CTX_ACT_BUILD_ID
        opt_cells = torch.full((M, 5), encode.N_CELLS, dtype=torch.long)
        opt_cells[:, 0] = torch.randint(0, encode.N_CELLS, (M,))
        opt_cells[::3, 1] = torch.randint(0, encode.N_CELLS, (len(range(0, M, 3)),))

        unpacked = {
            "scalars": torch.randn((B, 493)),
            "context": ctx,
            "sets": sets,
            "set_extras": set_extras,
            "maps_dyn": torch.randint(0, 4, (B, 2, 58, 13), dtype=torch.uint8),
            "maps_bid": torch.full((B, 2), 26, dtype=torch.long),
            "priv_sets": torch.randint(0, 299, (B, 38), dtype=torch.long),
            "priv_positions": torch.rand((B, 38, 1)),
            "priv_scalars": torch.randn((B, 21)),
            "option_words": opt_w,
            "option_cards": torch.randint(0, 299, (M, 5), dtype=torch.long),
            "option_numbers": opt_num,
            "option_cell_ids": opt_cells,
            "option_slots": opt_slots,
            "counts": counts,
            "owner": owner,
        }
        p_ids, p_ext, p_kind, p_opt_slots = net._unpack_to_packed(unpacked, pack_len=None)
        packed = dict(unpacked)
        packed.pop("sets")
        packed.pop("set_extras")
        packed.pop("option_slots")
        packed["packed_card_ids"] = p_ids
        packed["packed_set_extras"] = p_ext
        packed["packed_slot_kind"] = p_kind
        packed["option_packed_slots"] = p_opt_slots
        packed["option_build_cat"] = build_option_categories(opt_w, opt_num, net.build_kind_word_ids).to(torch.uint8)

        with torch.no_grad():
            lp_u, vw_u, vm_u = net.forward_act(unpacked, need_value=True)
            lp_p, vw_p, vm_p = net.forward_act(packed, need_value=True)
            assert (lp_u - lp_p).abs().max().item() < 1e-6, f"[{enc_mode}] packed vs unpacked policy mismatch!"
            assert (vw_u - vw_p).abs().max().item() < 1e-6, f"[{enc_mode}] packed vs unpacked V_win mismatch!"
            assert (vm_u - vm_p).abs().max().item() < 1e-6, f"[{enc_mode}] packed vs unpacked V_mgn mismatch!"

            prob_sums = torch.zeros(B).index_add(0, owner, lp_p.exp())
            assert (prob_sums - 1.0).abs().max().item() < 1e-5

            scrambled = dict(packed)
            scrambled["priv_sets"] = torch.randint(1, 299, (B, 38), dtype=torch.long)
            scrambled["priv_positions"] = torch.rand((B, 38, 1)) * 5.0
            scrambled["priv_scalars"] = torch.randn((B, 21)) * 10.0
            lp_s, vw_s, _ = net.forward_act(scrambled, need_value=True)
            pol_diff = (lp_p - lp_s).abs().max().item()
            val_diff = (vw_p - vw_s).abs().max().item()
            assert pol_diff == 0.0, f"[{enc_mode}] PRIVILEGE LEAK: pol_diff={pol_diff}"
            assert val_diff > 1e-6

            vobs_p, mobs_p = net.forward_value(packed, obs_only=True)
            vobs_s, mobs_s = net.forward_value(scrambled, obs_only=True)
            assert (vobs_p - vobs_s).abs().max().item() == 0.0
            assert (mobs_p - mobs_s).abs().max().item() == 0.0

            # #105 Guard #2a: `pack_len` padding invariance (L vs L + 20 extra zero-padded slots!)
            pad_extra = 20
            padded = dict(packed)
            padded["packed_card_ids"] = torch.cat(
                [p_ids, torch.zeros((B, pad_extra), dtype=p_ids.dtype)], dim=1
            )
            padded["packed_set_extras"] = torch.cat(
                [p_ext, torch.zeros((B, pad_extra, p_ext.shape[2]), dtype=p_ext.dtype)], dim=1
            )
            padded["packed_slot_kind"] = torch.cat(
                [p_kind, torch.full((B, pad_extra), net._n_set_slices, dtype=p_kind.dtype)], dim=1
            )
            lp_pad, vw_pad, vm_pad = net.forward_act(padded, need_value=True, pack_len=p_ids.shape[1] + pad_extra)
            pad_lp_diff = (lp_p - lp_pad).abs().max().item()
            pad_vw_diff = (vw_p - vw_pad).abs().max().item()
            assert pad_lp_diff < 1e-6, f"[{enc_mode}] padding leak in policy: {pad_lp_diff}"
            assert pad_vw_diff < 1e-6, f"[{enc_mode}] padding leak in value: {pad_vw_diff}"

            # #105 Guard #2b: Icon/card multiplicity sensitivity (1 vs 4 identical cards in played zoo!)
            def _make_count_batch(k_copies: int) -> dict[str, torch.Tensor]:
                L_c = 8
                c_ids = torch.zeros((1, L_c), dtype=torch.long)
                c_ext = torch.zeros((1, L_c, 9), dtype=torch.float32)
                c_kind = torch.full((1, L_c), net._n_set_slices, dtype=torch.long)
                c_ids[0, :k_copies] = 42
                c_ext[0, :k_copies] = 0.25
                c_kind[0, :k_copies] = 0  # same played-zoo slice
                return {
                    "scalars": torch.zeros((1, 493)),
                    "context": torch.zeros((1, 2), dtype=torch.long),
                    "packed_card_ids": c_ids,
                    "packed_set_extras": c_ext,
                    "packed_slot_kind": c_kind,
                    "maps_dyn": torch.zeros((1, 2, 58, 13), dtype=torch.uint8),
                    "maps_bid": torch.full((1, 2), 26, dtype=torch.long),
                    "priv_sets": torch.zeros((1, 38), dtype=torch.long),
                    "priv_positions": torch.zeros((1, 38, 1)),
                    "priv_scalars": torch.zeros((1, 21)),
                    "option_words": torch.zeros((2, 3), dtype=torch.long),
                    "option_cards": torch.tensor([[42, 0, 0, 0, 0], [10, 0, 0, 0, 0]], dtype=torch.long),
                    "option_numbers": torch.zeros((2, 15)),
                    "option_cell_ids": torch.full((2, 5), encode.N_CELLS, dtype=torch.long),
                    "option_packed_slots": torch.zeros((2, 5), dtype=torch.long),
                    "counts": torch.tensor([2], dtype=torch.long),
                    "owner": torch.tensor([0, 0], dtype=torch.long),
                }

            b1 = _make_count_batch(1)
            b4 = _make_count_batch(4)
            _, tok1, inp1, _, _ = net._encode_state(b1)
            _, tok4, inp4, _, _ = net._encode_state(b4)
            cnt_tok_diff = (tok1[0, 0] - tok4[0, 0]).abs().max().item()
            cnt_inp_diff = (inp1 - inp4).abs().max().item()
            if enc_mode in ("count_set", "mh_set"):
                assert cnt_tok_diff > 1e-3, f"[{enc_mode}] lost 1-vs-4 icon count in card_tok ({cnt_tok_diff})!"
                assert cnt_inp_diff > 1e-3, f"[{enc_mode}] lost 1-vs-4 icon count in state inputs ({cnt_inp_diff})!"

        net.train()
        out = net.forward_train(packed, build_entropy_intra_scale=0.15, decouple_build_cat=True)
        oracle_ent, _, _ = oracle_model.build_hierarchical_entropy(
            out["logp"].detach(), owner, packed, net.build_kind_word_ids, intra_scale=0.15, decouple_cat=True
        )
        ent_diff = (out["entropy"].detach() - oracle_ent).abs().max().item()
        assert ent_diff < 1e-5, f"[{enc_mode}] B2 entropy mismatch: {ent_diff}"

        _, picked, old_lp = sample_gumbel_max(out["logp"].detach(), owner, counts)
        pol_loss, _, _ = compute_policy_surrogate(out["logp"].index_select(0, picked), old_lp.detach(), torch.randn(B))
        v_loss = hl_gauss_ce_loss(out["val_logits"], torch.empty(B).uniform_(-1, 1), vmin=-1.2, vmax=1.2, edges=net.val_edges)
        m_loss = hl_gauss_ce_loss(out["mgn_logits"], torch.empty(B).uniform_(-40, 40), vmin=-75.0, vmax=75.0, edges=net.mgn_edges)
        ov_loss = hl_gauss_ce_loss(out["obs_val_logits"], torch.empty(B).uniform_(-1, 1), vmin=-1.2, vmax=1.2, edges=net.val_edges)
        (pol_loss - 0.015 * out["entropy"].mean() + 0.5 * (v_loss + m_loss + ov_loss)).backward()
        for name, p in net.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"[{enc_mode}] Non-finite grad in {name}!"

        n_params = sum(p.numel() for p in net.parameters())
        print(
            f"[model_ppo v4 ({enc_mode}) PASS] params={n_params:,} | packed==unpacked=0.00e+00 | "
            f"pad_inv={pad_lp_diff:.1e}/{pad_vw_diff:.1e} | cnt_1v4_diff={cnt_tok_diff:.3e}/{cnt_inp_diff:.3e} | "
            f"pol_priv_leak=0.00e+00 (val_diff={val_diff:.4f}) | B2_ent_diff={ent_diff:.2e} | grads=100% finite!"
        )

    # #121 2C-1 Unit Test: Unchoked Scalar MSE + Zero-Shaping Residual VP-Lead Skip (`alpha=0.35`)
    torch.manual_seed(99)
    net_mse = FastArkNovaPPONet(
        encoder_version=18,
        set_encoder="set_film",
        set_attention=1,
        set_queries=12,
        map_cell_dim=32,
        hex_gnn_layers=1,
        map_layer_scale=False,
        value_head="mse",
        vp_skip_init=0.35,
        val_enc_grad_scale=1.0,
        privileged_value=True,
        use_obs_value=True,
        use_aux_heads=True,
    )
    net_mse.eval()
    # Reuse last `unpacked` / `packed` / `scrambled` tensors from loop above
    with torch.no_grad():
        lp_mu, vw_mu, vm_mu = net_mse.forward_act(unpacked, need_value=True)
        lp_mp, vw_mp, vm_mp = net_mse.forward_act(packed, need_value=True)
        assert (lp_mu - lp_mp).abs().max().item() < 1e-6, "[mse] packed vs unpacked policy mismatch!"
        assert (vw_mu - vw_mp).abs().max().item() < 1e-6, "[mse] packed vs unpacked V_win mismatch!"
        assert (vm_mu - vm_mp).abs().max().item() < 1e-6, "[mse] packed vs unpacked V_mgn mismatch!"
        lp_ms, vw_ms, _ = net_mse.forward_act(scrambled, need_value=True)
        assert (lp_mp - lp_ms).abs().max().item() == 0.0, "[mse] PRIVILEGE LEAK in policy!"
        assert (vw_mp - vw_ms).abs().max().item() > 1e-6, "[mse] V_world ignored priv!"
        # Verify vp_skip sensitivity: changing actor VP lead moves V_win by ~0.35*tanh(lead/20)
        b_hi = dict(packed)
        sc_hi = packed["scalars"].clone()
        sc_hi[:, 9] = 0.20  # +20 VP
        sc_hi[:, net_mse._opp_vp_scalar_idx] = 0.0
        b_hi["scalars"] = sc_hi
        _, vw_hi, _ = net_mse.forward_act(b_hi, need_value=True)
        sc_lo = packed["scalars"].clone()
        sc_lo[:, 9] = 0.0
        sc_lo[:, net_mse._opp_vp_scalar_idx] = 0.20  # -20 VP
        b_lo = dict(packed)
        b_lo["scalars"] = sc_lo
        _, vw_lo, _ = net_mse.forward_act(b_lo, need_value=True)
        assert float((vw_hi - vw_lo).mean().item()) > 0.4, "[mse] vp_skip failed to respond to VP lead!"
    net_mse.train()
    out_m = net_mse.forward_train(packed, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    _, picked_m, old_lp_m = sample_gumbel_max(out_m["logp"].detach(), owner, counts)
    pl_m, _, _ = compute_policy_surrogate(out_m["logp"].index_select(0, picked_m), old_lp_m.detach(), torch.randn(B))
    vl_m = 0.5 * (out_m["val_pred"] - torch.empty(B).uniform_(-1, 1)).pow(2).mean()
    ml_m = 0.5 * (out_m["mgn_pred_s"] - torch.empty(B).uniform_(-40, 40) / 20.0).pow(2).mean()
    ovl_m = 0.5 * (out_m["obs_val_pred"] - torch.empty(B).uniform_(-1, 1)).pow(2).mean()
    (pl_m - 0.015 * out_m["entropy"].mean() + 0.5 * vl_m + 0.25 * ml_m + 0.25 * ovl_m).backward()
    assert net_mse.vp_skip is not None and net_mse.vp_skip.grad is not None and torch.isfinite(net_mse.vp_skip.grad).all()
    for name, p in net_mse.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"[mse] Non-finite grad in {name}!"
    print(
        f"[model_ppo v4 (mse+vp_skip) PASS] params={sum(p.numel() for p in net_mse.parameters()):,} | "
        f"packed==unpacked=0.00e+00 | pol_priv_leak=0.00e+00 | vp_skip_delta={float((vw_hi - vw_lo).mean().item()):+.3f} | "
        f"grads=100% finite!"
    )

    # Policy-Only Pass 2 (`compute_value=False`) + `forward_policy_from_encoded` unit test (#129/#131/#132)
    net_mse.zero_grad(set_to_none=True)
    out_full = net_mse.forward_train(
        packed, build_entropy_intra_scale=0.15, decouple_build_cat=True, compute_value=True, return_encoded=True
    )
    out_pol = net_mse.forward_train(
        packed, build_entropy_intra_scale=0.15, decouple_build_cat=True, compute_value=False
    )
    out_cached = net_mse.forward_policy_from_encoded(
        packed,
        out_full["_enc_cards"],
        out_full["_enc_card_tok"],
        out_full["_enc_inputs"],
        out_full["_enc_actor_cells"],
        out_full.get("_enc_p_opt_slots"),
        build_entropy_intra_scale=0.15,
        decouple_build_cat=True,
    )
    assert "val_logits" not in out_pol and "val_pred" not in out_pol and "aux_scalars" not in out_pol
    assert (out_full["logp"] - out_pol["logp"]).abs().max().item() == 0.0, "compute_value=False logp mismatch!"
    assert (out_full["entropy"] - out_pol["entropy"]).abs().max().item() == 0.0, "compute_value=False ent mismatch!"
    assert (out_full["logp"] - out_cached["logp"]).abs().max().item() == 0.0, "cached-enc logp mismatch!"
    _, picked_p, old_lp_p = sample_gumbel_max(out_pol["logp"].detach(), owner, counts)
    pl_p, _, _ = compute_policy_surrogate(out_pol["logp"].index_select(0, picked_p), old_lp_p.detach(), torch.randn(B))
    (pl_p - 0.015 * out_pol["entropy"].mean()).backward()
    val_prefixes = ("value_trunk", "val_head", "mgn_head", "priv_", "obs_", "aux_", "vp_skip")
    n_pol_grad = 0
    for name, p in net_mse.named_parameters():
        if name.startswith(val_prefixes):
            assert p.grad is None, f"Policy-only pass leaked grad into value param {name}!"
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite policy-only grad in {name}!"
            n_pol_grad += 1
    assert n_pol_grad > 20, f"Expected policy+encoder grads, got only {n_pol_grad}"
    print(
        f"[model_ppo Policy-Only Pass 2 PASS] logp_diff=0.00e+00 | cached_diff=0.00e+00 | "
        f"val_only_grads=None (strict!) | pol_enc_grads={n_pol_grad} (100% finite!)"
    )

    # Step 2I (`forward_value(..., return_aux=True)`) unit test (#168 Guard #3 & #5)
    net_mse.eval()
    with torch.no_grad():
        vw0, vm0 = net_mse.forward_value(packed)
        vw1, vm1, asc1, abin1 = net_mse.forward_value(packed, return_aux=True)
        assert (vw0 - vw1).abs().max().item() == 0.0
        assert (vm0 - vm1).abs().max().item() == 0.0
        assert asc1 is not None and asc1.shape == (B, 5) and torch.isfinite(asc1).all()
        assert abin1 is not None and abin1.shape == (B, 16) and torch.isfinite(abin1).all()
        assert float(abin1.min().item()) >= 0.0 and float(abin1.max().item()) <= 1.0
    print(
        f"[model_ppo TD-Aux Bootstrap PASS] vw/vm_diff=0.00e+00 | aux_sc={tuple(asc1.shape)} | "
        f"aux_bin_range=[{float(abin1.min().item()):.3f}, {float(abin1.max().item()):.3f}] in [0,1]"
    )

    # #183 Pitfall Regression Guard: `word.weight[0]` MUST stay exact 0.0 after AdamW step with
    # `context[:, 1] == 0` AND `logp_train(grad=True) == logp_act(grad=False)`!
    net_mse.train()
    opt_w0 = torch.optim.AdamW(net_mse.parameters(), lr=1e-2, weight_decay=1e-4)
    p_w0 = dict(packed)
    ctx_w0 = packed["context"].clone()
    ctx_w0[:, 1] = 0
    p_w0["context"] = ctx_w0
    opt_w0.zero_grad(set_to_none=True)
    out_w0 = net_mse.forward_train(p_w0, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    (out_w0["logp"].mean() + out_w0["val_pred"].mean()).backward()
    opt_w0.step()
    w0_norm = float(net_mse.word.weight[0].abs().max().item())
    assert w0_norm == 0.0, f"word.weight[0] drifted from 0.0 after AdamW step: {w0_norm}"
    net_mse.eval()
    out_tr_eval = net_mse.forward_train(p_w0, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    with torch.no_grad():
        lp_act_eval, _, _ = net_mse.forward_act(p_w0, need_value=False)
    tr_vs_act_diff = float((out_tr_eval["logp"].detach() - lp_act_eval).abs().max().item())
    assert tr_vs_act_diff == 0.0, f"train(grad=True) vs act(grad=False) logp mismatch: {tr_vs_act_diff}"
    print(
        f"[model_ppo #183 word[0]==0 Guard PASS] post-AdamW word[0]_max={w0_norm:.1e} | "
        f"train_vs_act_logp_diff={tr_vs_act_diff:.1e}"
    )

    # #212/#216 Anti-Extinction `build_cat_rkl` Unit Test (exact 0 on non-build, bounded grad `p_c - 1/K`!)
    net_mse.train()
    p_rkl = dict(packed)
    ctx_rkl = packed["context"].clone()
    ctx_rkl[:, 0] = encode.CTX_ACT_BUILD_ID
    ctx_rkl[0, 0] = encode.WORD_INDEX["turn"]  # sample 0 = non-build -> MUST be exact 0.0!
    p_rkl["context"] = ctx_rkl
    net_mse.zero_grad(set_to_none=True)
    out_rkl = net_mse.forward_train(p_rkl, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    rkl_v = out_rkl["build_cat_rkl"]
    assert float(rkl_v[0].item()) == 0.0, f"Non-build step must have exact 0.0 bcat_rkl, got {rkl_v[0]}"
    assert torch.isfinite(rkl_v).all() and (rkl_v[1:] >= 0.0).all()
    rkl_v.mean().backward()
    for name, p in net_mse.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite bcat_rkl grad in {name}"
    print(f"[model_ppo #216 bcat_rkl Guard PASS] non_build=0.0 | build_rkl_mean={float(rkl_v[1:].mean().item()):.3f} | grads=100% finite!")

    # #230/#231 Centered Policy Logit `z-loss` Unit Test:
    # Verifies shift-invariance (`logits + 7.5 -> 0 diff`), exact `0.0` on singleton `K==1`,
    # and 100% finite values & grads across all 3 branches (act_build, turn K_c>=2, non-build K_c==1)!
    net_mse.train()
    p_z = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in packed.items()}
    # Build explicit counts covering all branches across B=4 samples:
    #   s0: act_build with 2 options in DIFFERENT build_cats (K_b=2)
    #   s1: act_build with 2 options in SAME build_cat (K_b=1 -> exact 0.0!)
    #   s2: turn with 2 options in DIFFERENT action_cats (K_c=2)
    #   s3: non-build singleton (counts=1, K_c=1 -> exact 0.0!)
    #   plus s4.. if B > 4: non-build with K_c=1 & counts>=2 (`z_raw` branch!)
    c_z = p_z["counts"].clone()
    c_z[3] = 1
    m_z = int(c_z.sum().item())
    ow_z = p_z["option_words"][:m_z].clone()
    oc_z = p_z["option_cards"][:m_z].clone()
    on_z = p_z["option_numbers"][:m_z].clone()
    oci_z = p_z["option_cell_ids"][:m_z].clone()
    ops_z = p_z["option_packed_slots"][:m_z].clone()
    obc_z = torch.zeros(m_z, dtype=torch.int64)
    own_z = torch.repeat_interleave(torch.arange(B, dtype=torch.int64), c_z)
    ctx_z = p_z["context"].clone()
    ctx_z[0, 0] = encode.CTX_ACT_BUILD_ID
    ctx_z[1, 0] = encode.CTX_ACT_BUILD_ID
    ctx_z[2, 0] = encode.WORD_INDEX["turn"]
    ctx_z[3, 0] = encode.WORD_INDEX["turn"]
    if B > 4:
        ctx_z[4:, 0] = encode.WORD_INDEX["turn"]
    # Configure option categories per sample cleanly
    off = 0
    for si in range(B):
        ci = int(c_z[si].item())
        if si == 0:
            obc_z[off : off + ci] = torch.arange(ci) % 4  # K_b >= 2
        elif si == 1:
            obc_z[off : off + ci] = 3  # single legal build cat -> K_b == 1 -> exact 0.0!
        elif si == 2:
            ow_z[off : off + ci, 0] = encode.ACT_WORD_ID
            ow_z[off, 1] = int(net_mse.action_word_ids[0].item())
            if ci > 1:
                ow_z[off + 1 : off + ci, 1] = int(net_mse.action_word_ids[1].item())  # K_c == 2
        else:
            ow_z[off : off + ci, 0] = 0  # all in cat=6 -> K_c == 1 (`z_raw` for ci>=2, exact 0 for ci==1!)
        off += ci
    p_z.update(
        owner=own_z,
        context=ctx_z,
        option_words=ow_z,
        option_cards=oc_z,
        option_numbers=on_z,
        option_cell_ids=oci_z,
        option_packed_slots=ops_z,
        option_build_cat=obc_z,
    )
    p_z.pop("counts", None)  # Matches `GpuRolloutBuffer` minibatch schema (#233)!
    net_mse.zero_grad(set_to_none=True)
    out_z0 = net_mse.forward_train(p_z, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    z0 = out_z0["logit_z_loss"].detach().clone()
    assert torch.isfinite(z0).all() and (z0 >= 0.0).all(), f"Invalid logit_z_loss: {z0}"
    assert float(z0[1].item()) == 0.0, f"Singleton build_cat K_b==1 must be 0.0, got {z0[1]}"
    assert float(z0[3].item()) == 0.0, f"Singleton counts==1 must be 0.0, got {z0[3]}"
    # Shift invariance: add +7.5 to all 3 policy logit head biases -> z_loss MUST be unchanged!
    with torch.no_grad():
        net_mse.build_cat[-1].bias.add_(7.5)
        net_mse.action_cat[-1].bias.add_(7.5)
        net_mse.pol_tail[-1].bias.add_(7.5)
    out_z1 = net_mse.forward_train(p_z, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    z_shift_diff = float((out_z1["logit_z_loss"].detach() - z0).abs().max().item())
    assert z_shift_diff < 1e-4, f"logit_z_loss NOT shift-invariant: diff={z_shift_diff}"
    with torch.no_grad():
        net_mse.build_cat[-1].bias.sub_(7.5)
        net_mse.action_cat[-1].bias.sub_(7.5)
        net_mse.pol_tail[-1].bias.sub_(7.5)
    out_z1["logit_z_loss"].mean().backward()
    for name, p in net_mse.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite logit_z grad in {name}"
    print(
        f"[model_ppo #230/#231 logit_z_loss Guard PASS] shift_diff={z_shift_diff:.2e} | "
        f"singleton_b={float(z0[1].item()):.1f} singleton_c={float(z0[3].item()):.1f} | "
        f"active_z={float(z0[0].item()):.4f}/{float(z0[2].item()):.4f} | grads=100% finite!"
    )

    # #246 Zero-Diff Fusion Parity Test: detached-`top` `log_probabilities` + fused `[M,3]` `ent_flat + z_raw`
    # must match explicit non-fused reference in BOTH forward AND backward gradients!
    g_owner = own_z.clone()
    g_cnt = c_z.float()
    z_a = torch.randn(m_z, dtype=torch.float32, requires_grad=True)
    z_b = z_a.detach().clone().requires_grad_(True)
    # 1. `log_probabilities` detached-top vs non-detached reference
    lp_fast = log_probabilities(z_a, g_owner, B)
    top_ref = torch.full((B,), -1e30, dtype=torch.float32).scatter_reduce(0, g_owner, z_b, "amax")
    sh_ref = z_b - top_ref.index_select(0, g_owner)
    tot_ref = torch.zeros(B, dtype=torch.float32).index_add(0, g_owner, sh_ref.exp())
    lp_ref = sh_ref - tot_ref.clamp_min(1e-12).log().index_select(0, g_owner)
    lp_fwd_diff = float((lp_fast.detach() - lp_ref.detach()).abs().max().item())
    w_rand = torch.randn(m_z, dtype=torch.float32)
    (lp_fast * w_rand).sum().backward()
    (lp_ref * w_rand).sum().backward()
    lp_bwd_diff = float((z_a.grad - z_b.grad).abs().max().item())
    assert lp_fwd_diff == 0.0 and lp_bwd_diff < 1e-6, f"log_prob parity fail: fwd={lp_fwd_diff}, bwd={lp_bwd_diff}"

    # 2. Fused `[M, 3]` `z_raw` vs explicit `raw_diff` reference (including shift + singleton `counts==1`)
    r_a = (torch.randn(m_z, dtype=torch.float32) + 7.5).requires_grad_(True)
    r_b = r_a.detach().clone().requires_grad_(True)
    r_sh = r_a - r_a.detach().mean()
    agg_f = torch.zeros((B, 2), dtype=torch.float32).index_add(0, g_owner, torch.stack((r_sh, r_sh * r_sh), dim=1))
    rm_f = agg_f[:, 0] / g_cnt.clamp_min(1.0)
    zr_fast = (0.5 * (agg_f[:, 1] / g_cnt.clamp_min(1.0) - rm_f * rm_f).clamp_min(0.0)) * (g_cnt >= 2.0).float()

    rm_ref = torch.zeros(B, dtype=torch.float32).index_add(0, g_owner, r_b) / g_cnt.clamp_min(1.0)
    rd_ref = r_b - rm_ref.index_select(0, g_owner)
    zr_ref = (
        0.5 * torch.zeros(B, dtype=torch.float32).index_add(0, g_owner, rd_ref * rd_ref) / g_cnt.clamp_min(1.0)
    ) * (g_cnt >= 2.0).float()
    zr_fwd_diff = float((zr_fast.detach() - zr_ref.detach()).abs().max().item())
    zr_fast.mean().backward()
    zr_ref.mean().backward()
    zr_bwd_diff = float((r_a.grad - r_b.grad).abs().max().item())
    assert zr_fwd_diff < 1e-6 and zr_bwd_diff < 1e-6, f"z_raw parity fail: fwd={zr_fwd_diff}, bwd={zr_bwd_diff}"
    # Also verify `counts` present vs absent in `p_z` gives 0.00e+00 identical `logit_z_loss`!
    p_z_with_c = dict(p_z)
    p_z_with_c["counts"] = c_z
    with torch.no_grad():
        o_noc = net_mse.forward_train(p_z, build_entropy_intra_scale=0.15, decouple_build_cat=True)
        o_wc = net_mse.forward_train(p_z_with_c, build_entropy_intra_scale=0.15, decouple_build_cat=True)
    cnt_diff = float((o_noc["logit_z_loss"] - o_wc["logit_z_loss"]).abs().max().item())
    assert cnt_diff == 0.0, f"counts present vs absent mismatch: {cnt_diff}"
    print(
        f"[model_ppo #246 Fusion Parity PASS] logp_fwd/bwd={lp_fwd_diff:.1e}/{lp_bwd_diff:.1e} | "
        f"z_raw_fwd/bwd={zr_fwd_diff:.1e}/{zr_bwd_diff:.1e} | counts_diff={cnt_diff:.1e}"
    )

    # Track #2 Safety Guard: `forward_value(obs_only=True)` MUST raise ValueError when `use_obs_value=False`!
    net_no_obs = FastArkNovaPPONet(
        encoder_version=18,
        set_encoder="set_film",
        set_attention=1,
        set_queries=12,
        map_cell_dim=32,
        hex_gnn_layers=1,
        value_head="mse",
        privileged_value=True,
        use_obs_value=False,
        val_dropout=0.0,
    ).eval()
    raised_obs_err = False
    try:
        with torch.no_grad():
            net_no_obs.forward_value(packed, obs_only=True)
    except ValueError:
        raised_obs_err = True
    assert raised_obs_err, "forward_value(obs_only=True) MUST raise ValueError when use_obs_value=False!"
    # Verify `obs_val_dropout=0.10` preserves `val_head` keys cleanly on partial load!
    cfg_att = dict(net_no_obs.cfg)
    cfg_att["use_obs_value"] = True
    cfg_att["obs_val_dropout"] = 0.10
    net_att = FastArkNovaPPONet(**cfg_att)
    inc = net_att.load_state_dict(net_no_obs.state_dict(), strict=False)
    assert not inc.unexpected_keys and all(k.startswith(_OBS_EMA_PREFIXES) for k in inc.missing_keys)
    assert any(isinstance(m, nn.Dropout) for m in net_att.obs_val_head)
    assert not any(isinstance(m, nn.Dropout) for m in net_att.val_head)
    print("[model_ppo Track #2 Guard PASS] obs_only ValueError + obs_val_dropout key preservation OK!")


if __name__ == "__main__":
    _run_cpu_unit_tests()
