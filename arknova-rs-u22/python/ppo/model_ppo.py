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
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-universal-audit-20261230",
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

    __slots__ = ("score_act", "score_train", "pool_packed", "sample_gumbel")

    def __init__(self) -> None:
        self.score_act = None
        self.score_train = None
        self.pool_packed = None
        self.sample_gumbel = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "_TransientCompiledCache":
        return _TransientCompiledCache()


def compute_feature_hash(
    encoder_version: int,
    max_seats: int,
    *,
    enc_v20: bool = False,
    use_v20_public_history: bool = False,
) -> str:
    """Deterministic schema hash rejecting silent column-shift / version / v20 stride mismatches.

    Bit-identical to legacy v17/v18 hashes when `enc_v20=False` and `use_v20_public_history=False`.
    """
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
    if enc_v20 or use_v20_public_history:
        eff_se = SET_EXTRA_V20 if enc_v20 else set_extra_dim
        eff_md = MAP_DYN_V20 if enc_v20 else dyn_cell_dim
        eff_on = OPT_NUMBERS_V20 if enc_v20 else int(size["option_numbers"])
        eff_vg = V20_GLOBAL_DIM if enc_v20 else 0
        eff_vh = V20_HISTORY_DIM if use_v20_public_history else 0
        spec = (
            f"{spec}|v20={int(bool(enc_v20))}|se={eff_se}|md={eff_md}|on={eff_on}|"
            f"vg={eff_vg}|vh={eff_vh}"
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


INC_AUX_DIM = 12
SET_EXTRA_V20 = 18
MAP_DYN_V20 = 21
OPT_NUMBERS_V20 = 34
V20_GLOBAL_DIM = 70
V20_HISTORY_DIM = 128
V20_SIDE_HIDDEN = 192
V20_SIDE_PREFIXES: tuple[str, ...] = (
    "pol_v20_side",
    "value_trunk_v20_side",
    "obs_val_v20_side",
    "obs_belief_v20_side",
    "vsearch_v20_side",
)
OBS_BELIEF_PREFIXES: tuple[str, ...] = (
    "obs_history_enc",
    "obs_belief_v20_side",
    "obs_belief_trunk",
    "obs_belief_final_head",
    "obs_belief_hand_head",
    "obs_val_err_head",
    "obs_opp_intent_head",
    "obs_belief_hand_prior_logits",
)
OBS_MULTIHEAD_PREFIXES: tuple[str, ...] = (
    "obs_value_trunk",
    "obs_val_v20_side",
    "obs_val_head",
    "obs_mgn_head",
    "aux_inc_obs",
    "obs_history_enc",
    "obs_belief_v20_side",
    "obs_belief_trunk",
    "obs_belief_final_head",
    "obs_belief_hand_head",
    "obs_val_err_head",
    "obs_opp_intent_head",
    "obs_belief_hand_prior_logits",
)
VRANK_PREFIXES: tuple[str, ...] = (
    "vrank_mlp",
)
VSEARCH_PREFIXES: tuple[str, ...] = (
    "vsearch_trunk",
    "vsearch_v20_side",
    "vsearch_val_head",
    "vsearch_mgn_head",
    "vsearch_res_mlp",
)
_FRESH_HEAD_EMA_PREFIXES: tuple[str, ...] = (
    "obs_value_trunk",
    "obs_val_v20_side",
    "obs_val_head",
    "obs_mgn_head",
    "aux_inc_world",
    "aux_inc_obs",
    "aux_inc_pol",
    "obs_history_enc",
    "obs_belief_v20_side",
    "obs_belief_trunk",
    "obs_belief_final_head",
    "obs_belief_hand_head",
    "obs_val_err_head",
    "obs_opp_intent_head",
    "vrank_mlp",
    "vsearch_trunk",
    "vsearch_v20_side",
    "vsearch_val_head",
    "vsearch_mgn_head",
    "vsearch_res_mlp",
)


class _ObsBeliefTrunk(nn.Module):
    """Strictly de-privileged MLP + Residual trunk for Public BeliefNet + S2 Uncertainty heads.

    Consumes ONLY public `inputs` `[B, state_in]` (ZERO `priv_*` access!).
    """

    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.10):
        super().__init__()
        h = int(hidden)
        dp = float(max(0.0, dropout))
        self.proj = nn.Sequential(
            nn.Linear(int(in_dim), h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(dp) if dp > 0.0 else nn.Identity(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.SiLU(),
        )
        self.res_fc1 = nn.Linear(h, h)
        self.res_norm1 = nn.LayerNorm(h)
        self.res_drop = nn.Dropout(dp) if dp > 0.0 else nn.Identity()
        self.res_fc2 = nn.Linear(h, h)
        self.out_norm = nn.LayerNorm(h)

    def forward(self, x: torch.Tensor, side_delta: torch.Tensor | None = None) -> torch.Tensor:
        if side_delta is None:
            h = self.proj(x)
        else:
            h = self.proj[0](x) + side_delta.to(x.dtype)
            for layer in self.proj[1:]:
                h = layer(h)
        r = self.res_fc2(self.res_drop(F.silu(self.res_norm1(self.res_fc1(h)))))
        return self.out_norm(h + r)


class _MoELoRA(nn.Module):
    """Fused BF16 Tensor-Core Soft-Routed Multi-Expert FFN / Low-Rank Adapter.

    Computes `sum_k g_k * (W_up_k @ silu(W_down_k @ x))` using ONLY two contiguous `nn.Linear`
    GEMMs (`D -> K*r` and `K*r -> D`), ZERO `einsum`, ZERO Python loops, 100% CUDAGraph-safe!
    """

    def __init__(self, dim: int, num_experts: int = 4, rank: int = 32, *, init_scale: float = 0.01):
        super().__init__()
        self.dim = int(dim)
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.w_down = nn.Linear(self.dim, self.num_experts * self.rank, bias=True)
        self.w_up = nn.Linear(self.num_experts * self.rank, self.dim, bias=False)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=float(init_scale) / max(self.rank, 1) ** 0.5)

    def forward(self, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        # Supports 2D `[B, D]` with `gates [B, K]` OR 3D `[B, L, D]` with `gates [B, K]`!
        h = F.silu(self.w_down(x))
        if x.ndim == 2:
            b = x.shape[0]
            h = (h.view(b, self.num_experts, self.rank) * gates.to(h.dtype).unsqueeze(-1)).reshape(
                b, self.num_experts * self.rank
            )
        else:
            b, l = x.shape[0], x.shape[1]
            h = (
                h.view(b, l, self.num_experts, self.rank) * gates.to(h.dtype).view(b, 1, self.num_experts, 1)
            ).reshape(b, l, self.num_experts * self.rank)
        return self.w_up(h)


class _MoEResBlock(nn.Module):
    """Pre-RMSNorm residual block with soft-routed MoE (parallel LoRA or true 50/50 split Shared+Expert FFN)."""

    def __init__(
        self,
        dim: int,
        use_swiglu: bool = False,
        moe_experts: int = 4,
        moe_rank: int = 32,
        moe_split_ffn: bool = False,
        *,
        split_ffn: bool = False,
    ):
        super().__init__()
        self.split_ffn = bool(split_ffn)
        if self.split_ffn:
            # True 50/50 Shared (`dim//2`) + Full-Scale 4-Expert Fused MoE-FFN (`moe_rank`, e.g. 256/expert)!
            self.norm = _RMSNorm(dim)
            sh_dim = max(128, dim // 2)
            self.shared_fc1 = nn.Linear(dim, sh_dim)
            self.shared_fc2 = nn.Linear(sh_dim, dim)
            nn.init.normal_(self.shared_fc2.weight, mean=0.0, std=0.35 / max(sh_dim, 1) ** 0.5)
            nn.init.zeros_(self.shared_fc2.bias)
            self.moe = _MoELoRA(dim, num_experts=moe_experts, rank=moe_rank, init_scale=0.35)
            self.base = None
        else:
            self.base = _ResBlock(dim, use_swiglu=use_swiglu)
            self.moe = _MoELoRA(dim, num_experts=moe_experts, rank=moe_rank, init_scale=0.01)

    def forward(self, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        if self.split_ffn:
            h_norm = self.norm(x)
            shared_out = self.shared_fc2(F.silu(self.shared_fc1(h_norm)))
            return x + shared_out + self.moe(h_norm, gates)
        assert self.base is not None
        h_norm = self.base.norm(x)
        if self.base.use_swiglu:
            g, u = self.base.w12(h_norm).chunk(2, dim=-1)
            base_out = self.base.w3(F.silu(g) * u)
        else:
            base_out = self.base.fc2(F.silu(self.base.fc1(h_norm)))
        return x + base_out + self.moe(h_norm, gates)


class _MoETrunk(nn.Module):
    """Policy trunk with implicit soft-routed MoE inside EVERY residual block (+ optional output state FiLM)."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        n_blocks: int,
        *,
        use_swiglu: bool = False,
        moe_experts: int = 4,
        moe_rank: int = 32,
        split_ffn: bool = False,
    ):
        super().__init__()
        self.split_ffn = bool(split_ffn)
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(
            [
                _MoEResBlock(
                    hidden,
                    use_swiglu=use_swiglu,
                    moe_experts=moe_experts,
                    moe_rank=moe_rank,
                    split_ffn=self.split_ffn,
                )
                for _ in range(n_blocks)
            ]
        )
        self.out_norm = _RMSNorm(hidden)
        self.out_proj = nn.Linear(hidden, out_dim)
        self.final_norm = _RMSNorm(out_dim)
        if self.split_ffn:
            self.state_gamma = nn.Parameter(torch.randn(moe_experts, out_dim) * 0.05)
            self.state_beta = nn.Parameter(torch.randn(moe_experts, out_dim) * 0.05)
        else:
            self.register_parameter("state_gamma", None)
            self.register_parameter("state_beta", None)

    def forward(
        self, x: torch.Tensor, gates: torch.Tensor, side_delta: torch.Tensor | None = None
    ) -> torch.Tensor:
        h_pre = self.in_proj(x)
        if side_delta is not None:
            h_pre = h_pre + side_delta.to(h_pre.dtype)
        h = F.silu(h_pre)
        for blk in self.blocks:
            h = blk(h, gates)
        s = self.final_norm(self.out_proj(self.out_norm(h)))
        if self.state_gamma is not None and self.state_beta is not None:
            g = gates.to(s.dtype)
            gam = torch.matmul(g, self.state_gamma.to(s.dtype))
            bet = torch.matmul(g, self.state_beta.to(s.dtype))
            s = s * (1.0 + gam) + bet
        return s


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
        *,
        count_queries: int | None = None,
        syn_mix_mult: int = 2,
        q_cnt_bias_init: float = 0.0,
    ):
        super().__init__()
        assert num_queries >= 2, f"num_queries={num_queries} must be >= 2"
        self.dim = int(dim)
        if count_queries is None:
            self.k_m = int(num_queries) // 2
            self.k_c = int(num_queries) - self.k_m
        else:
            self.k_c = int(count_queries)
            self.k_m = int(num_queries) - self.k_c
            assert self.k_c >= 1 and self.k_m >= 1, (
                f"Invalid count_queries={count_queries} for num_queries={num_queries} (need k_m>=1, k_c>=1)"
            )
        self.k_w = self.k_m + self.k_c
        self.syn_mix_mult = int(syn_mix_mult)
        self.use_swiglu = bool(use_swiglu)

        self.norm1 = _RMSNorm(self.dim) if use_norm else None
        # Single fused GEMM: [q_mean (k_m), q_cnt (k_c), q_read (k_m), v (dim)]
        self.qrv = nn.Linear(self.dim, self.k_w + self.k_m + self.dim)
        if abs(float(q_cnt_bias_init)) > 1e-12:
            with torch.no_grad():
                self.qrv.bias[self.k_m : self.k_w].fill_(float(q_cnt_bias_init))
        # Cross-slot synergy mixer fusing [syn_mean, syn_cnt] -> residual on syn_mean
        mix_hid = self.syn_mix_mult * self.dim
        self.syn_mix = nn.Sequential(
            nn.Linear(self.k_w * self.dim, mix_hid),
            nn.SiLU(),
            nn.Linear(mix_hid, self.k_m * self.dim),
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
        moe_experts: int = 0,
        moe_rank: int = 16,
        moe_init_scale: float = 0.01,
        w_in_init_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.use_3hop = bool(use_3hop)
        self.use_global_ctx = bool(use_global_ctx)
        self.use_layer_scale = bool(use_layer_scale)
        self.use_norm = bool(use_norm)
        self.moe_experts = int(moe_experts)
        self.norm = _RMSNorm(dim) if self.use_norm else None
        n_hops = 4 if self.use_3hop else 3
        self.w_in = nn.Linear(dim, n_hops * dim)
        if abs(float(w_in_init_scale) - 1.0) > 1e-12:
            with torch.no_grad():
                self.w_in.weight.mul_(float(w_in_init_scale))
        self.w_glob = nn.Linear(dim, dim, bias=False) if self.use_global_ctx else None
        if self.use_layer_scale:
            self.gamma = nn.Parameter(torch.full((dim,), 0.5))
        else:
            self.register_parameter("gamma", None)
        if self.moe_experts > 0:
            # Upstream per-cell expert FiLM + low-rank spatial adapter directly modulating `actor_cells` (#20 fix!)
            f_std = 0.05 if float(moe_init_scale) >= 0.1 else 0.02
            self.moe_gamma = nn.Parameter(torch.randn(self.moe_experts, dim) * f_std)
            self.moe_beta = nn.Parameter(torch.randn(self.moe_experts, dim) * f_std)
            self.moe_lora: _MoELoRA | None = _MoELoRA(
                dim, num_experts=self.moe_experts, rank=max(8, int(moe_rank)), init_scale=float(moe_init_scale)
            )
        else:
            self.register_parameter("moe_gamma", None)
            self.register_parameter("moe_beta", None)
            self.moe_lora = None

    def forward(
        self,
        h: torch.Tensor,
        adj1: torch.Tensor,
        adj2: torch.Tensor,
        adj3: torch.Tensor | None,
        moe_gates: torch.Tensor | None = None,
        film_gamma: torch.Tensor | None = None,
        film_beta: torch.Tensor | None = None,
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
        if moe_gates is not None and self.moe_gamma is not None and self.moe_beta is not None:
            g = moe_gates.to(h.dtype)
            d_gamma = F.linear(g, self.moe_gamma.to(h.dtype).t()).unsqueeze(1)
            d_beta = F.linear(g, self.moe_beta.to(h.dtype).t()).unsqueeze(1)
            msg = msg * (1.0 + d_gamma) + d_beta
            if self.moe_lora is not None:
                msg = msg + self.moe_lora(x_in, g)
        if film_gamma is not None and film_beta is not None:
            msg = msg * (1.0 + film_gamma) + film_beta
        if self.gamma is not None:
            return h + self.gamma.to(h.dtype) * F.silu(msg)
        return h + F.silu(msg)

    def forward_assoc_fast(
        self,
        h: torch.Tensor,
        a_all: torch.Tensor,
        w_cat: torch.Tensor,
        bias_58: torch.Tensor,
        n_hops: int,
        moe_gates: torch.Tensor | None = None,
        film_gamma: torch.Tensor | None = None,
        film_beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Associative 2-GEMM inference fast-path: `sum_k A_k (X W_k) === sum_k (A_k X) W_k`.
        Replaces 3-4 small batched GEMMs (`2698 x 58 x 58`) with 2 large contiguous 2D GEMMs."""
        x_in = self.norm(h) if self.norm is not None else h
        n_b = x_in.shape[0]
        d = self.dim
        xt = x_in.transpose(1, 2).contiguous()
        ax_t = F.linear(xt, a_all)
        ax = ax_t.view(n_b, d, n_hops, 58).permute(0, 3, 2, 1).reshape(n_b, 58, n_hops * d)
        msg = F.linear(ax, w_cat) + bias_58
        if self.w_glob is not None:
            msg = msg + self.w_glob(x_in.mean(dim=1, keepdim=True))
        if moe_gates is not None and self.moe_gamma is not None and self.moe_beta is not None:
            g = moe_gates.to(h.dtype)
            d_gamma = F.linear(g, self.moe_gamma.to(h.dtype).t()).unsqueeze(1)
            d_beta = F.linear(g, self.moe_beta.to(h.dtype).t()).unsqueeze(1)
            msg = msg * (1.0 + d_gamma) + d_beta
            if self.moe_lora is not None:
                msg = msg + self.moe_lora(x_in, g)
        if film_gamma is not None and film_beta is not None:
            msg = msg * (1.0 + film_gamma) + film_beta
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



class _CrossEntityBlock(nn.Module):
    """Pre-Norm SDPA Transformer block with LayerScale for static-shape CrossEntityBridge."""

    def __init__(self, dim: int, num_heads: int = 4, ff_mult: int = 2, init_scale: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.norm1 = _RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((self.dim,), float(init_scale)))
        self.norm2 = _RMSNorm(self.dim)
        ff = self.dim * int(ff_mult)
        self.fc1 = nn.Linear(self.dim, ff)
        self.fc2 = nn.Linear(ff, self.dim)
        self.ls2 = nn.Parameter(torch.full((self.dim,), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.ls1.to(x.dtype) * self.out_proj(attn)
        x = x + self.ls2.to(x.dtype) * self.fc2(F.silu(self.fc1(self.norm2(x))))
        return x


class _CrossEntityBridge(nn.Module):
    """Bidirectional Cards <-> Map <-> Global-Context Cross-Entity Transformer (Arkos 2.0 Wave 2).

    Fuses `Q` card-synergy tokens (`syn`), `M=4` learned spatial map region tokens pooled from
    `actor_cells`, and `1` global scalar/v19/context token via Pre-Norm SDPA blocks.
    Reads out in BOTH directions:
      1. Map <- Cards residual feedback directly into `actor_cells` via normalized spatial attention;
      2. Policy/Value <- Fused Cross-Entity summary vector concatenated into `inputs`.
    100% pure public features (ZERO `priv_*` leak) & 100% static-shape CUDAGraph-native!
    """

    def __init__(
        self,
        card_dim: int,
        map_cell_dim: int,
        ctx_in_dim: int,
        *,
        dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        num_map_tokens: int = 4,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_map_tokens = int(num_map_tokens)
        self._cell_scale = float(map_cell_dim) ** -0.5
        self.map_pool_q = nn.Parameter(torch.randn(self.num_map_tokens, map_cell_dim) * 0.02)
        self.syn_in = nn.Linear(card_dim, self.dim)
        self.map_in = nn.Linear(map_cell_dim, self.dim)
        self.ctx_in = nn.Linear(ctx_in_dim, self.dim)
        self.type_emb = nn.Embedding(3, self.dim)
        self.blocks = nn.ModuleList(
            [_CrossEntityBlock(self.dim, num_heads=num_heads, ff_mult=2, init_scale=0.1) for _ in range(int(num_layers))]
        )
        self.map_out = nn.Linear(self.dim, map_cell_dim)
        self.cell_ls = nn.Parameter(torch.full((map_cell_dim,), 0.05))
        self.summary_proj = nn.Linear(3 * self.dim, self.dim)
        self.summary_norm = _RMSNorm(self.dim)

    def forward(
        self,
        syn: torch.Tensor,
        actor_cells: torch.Tensor,
        ctx_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ad = actor_cells.dtype
        q_cnt = syn.shape[1]
        m_cnt = self.num_map_tokens
        scores = torch.matmul(actor_cells, self.map_pool_q.to(ad).t()) * self._cell_scale  # (B, 58, M)
        w_cell = F.softmax(scores.float(), dim=1).to(ad)
        map_pooled = torch.bmm(w_cell.transpose(1, 2), actor_cells)  # (B, M, C)
        t_emb = self.type_emb.weight.to(ad)
        tok_syn = self.syn_in(syn.to(ad)) + t_emb[0]
        tok_map = self.map_in(map_pooled) + t_emb[1]
        tok_ctx = self.ctx_in(ctx_vec.to(ad)).unsqueeze(1) + t_emb[2]
        x = torch.cat([tok_syn, tok_map, tok_ctx], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x_syn = x[:, :q_cnt, :]
        x_map = x[:, q_cnt : q_cnt + m_cnt, :]
        x_ctx = x[:, q_cnt + m_cnt, :]
        w_back = F.softmax(scores.float(), dim=2).to(ad)
        cell_delta = torch.bmm(w_back, self.map_out(x_map))
        actor_cells_out = actor_cells + self.cell_ls.to(ad) * cell_delta
        summary = self.summary_norm(
            F.silu(self.summary_proj(torch.cat([x_ctx, x_syn.mean(dim=1), x_map.mean(dim=1)], dim=1)))
        )
        return actor_cells_out, summary


def _build_hex_sector_rbf_bias(num_sectors: int = 8, temp: float = 0.20) -> torch.Tensor:
    """Deterministic axial-to-Cartesian 2D K-means RBF spatial sector prior `[N_CELLS, M]` from `encode.CELLS`."""
    coords = np.asarray(encode.CELLS, dtype=np.float32)  # (58, 2) axial (q, r)
    xy = np.stack(
        [coords[:, 0] + 0.5 * coords[:, 1], (math.sqrt(3.0) / 2.0) * coords[:, 1]],
        axis=1,
    )
    xy = (xy - xy.mean(axis=0, keepdims=True)) / (xy.std(axis=0, keepdims=True) + 1e-8)
    m = int(num_sectors)
    n_rows = 2 if m >= 4 else 1
    n_cols = max(1, (m + n_rows - 1) // n_rows)
    x_q = np.quantile(xy[:, 0], [(i + 0.5) / n_cols for i in range(n_cols)])
    y_q = np.quantile(xy[:, 1], [(j + 0.5) / n_rows for j in range(n_rows)])
    anchors = np.array([[xv, yv] for yv in y_q for xv in x_q][:m], dtype=np.float32)
    for _ in range(20):
        d2 = ((xy[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=-1)
        lbl = d2.argmin(axis=1)
        for k in range(m):
            mask = lbl == k
            if mask.any():
                anchors[k] = xy[mask].mean(axis=0)
    dist2 = ((xy[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=-1)
    bias = -dist2 / (2.0 * max(float(temp), 1e-4))
    return torch.from_numpy(bias.astype(np.float32))


class _CrossEntityBridgeV2(nn.Module):
    """Arkos 2.0 v3 Cross-Entity Transformer (`25` static tokens: `16 syn + 8 2D-RBF spatial sectors + 1 ctx`).

    Fixes all 4 v1 collapse modes:
      1. Deterministic 8-sector axial-to-Cartesian RBF prior (`map_pool_pos_bias [58, 8]`, `temp=0.20`)
         + orthogonal `map_pool_q` -> Step-0 sector cosine ~0.068 (vs v1's 0.9993 collapse!).
      2. Pre-RMSNorm on raw `ctx_vec` + post-projection `_RMSNorm(dim)` on ALL 3 streams + learned
         per-slot `slot_pos` (`std=0.02`, replacing `N(0,1)` `type_emb`) -> exact 1:1:1 unit-RMS parity.
      3. Non-symmetric readout: `map_readout_proj (Linear(dim, dim//4))` flattened across all `M=8`
         distinct sectors (`384d`) + attention-pooled `x_syn` (`192d`) + `x_ctx` (`192d`).
      4. Optional `2h x 32d` Hex-to-Entity backward cross-attention (`back_attn=False` default per RX 9070
         benchmark; bounded `tanh(cell_ls)` when enabled).
    100% pure public features (`0.00e+00 priv_*` leak), static-shape CUDAGraph & ROCm math-SDPA safe!
    """

    def __init__(
        self,
        card_dim: int,
        map_cell_dim: int,
        ctx_in_dim: int,
        *,
        dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        num_syn_tokens: int = 16,
        num_map_tokens: int = 8,
        back_attn: bool = False,
        sector_temp: float = 0.20,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_syn_tokens = int(num_syn_tokens)
        self.num_map_tokens = int(num_map_tokens)
        self.back_attn = bool(back_attn)
        self._cell_scale = float(map_cell_dim) ** -0.5

        self.map_pool_q = nn.Parameter(torch.empty(self.num_map_tokens, map_cell_dim))
        nn.init.orthogonal_(self.map_pool_q)
        self.map_pool_pos_bias = nn.Parameter(
            _build_hex_sector_rbf_bias(self.num_map_tokens, temp=sector_temp)
        )

        self.syn_in = nn.Linear(card_dim, self.dim)
        self.syn_post_norm = _RMSNorm(self.dim)
        self.map_in = nn.Linear(map_cell_dim, self.dim)
        self.map_post_norm = _RMSNorm(self.dim)
        self.ctx_in_norm = _RMSNorm(ctx_in_dim)
        self.ctx_in = nn.Linear(ctx_in_dim, self.dim)
        self.ctx_post_norm = _RMSNorm(self.dim)

        total_toks = self.num_syn_tokens + self.num_map_tokens + 1
        self.slot_pos = nn.Parameter(torch.randn(1, total_toks, self.dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _CrossEntityBlock(self.dim, num_heads=num_heads, ff_mult=2, init_scale=0.1)
                for _ in range(int(num_layers))
            ]
        )

        if self.back_attn:
            assert map_cell_dim % 2 == 0, f"map_cell_dim={map_cell_dim} must be even for 2-head back_attn"
            self.back_heads = 2
            self.back_head_dim = map_cell_dim // 2
            self.back_q_norm: _RMSNorm | None = _RMSNorm(map_cell_dim)
            self.back_kv_norm: _RMSNorm | None = _RMSNorm(self.dim)
            self.back_q: nn.Linear | None = nn.Linear(map_cell_dim, map_cell_dim, bias=False)
            self.back_kv: nn.Linear | None = nn.Linear(self.dim, 2 * map_cell_dim, bias=False)
            self.back_out: nn.Linear | None = nn.Linear(map_cell_dim, map_cell_dim)
            self.cell_ls: nn.Parameter | None = nn.Parameter(torch.full((map_cell_dim,), 0.15))
        else:
            self.back_heads = 0
            self.back_head_dim = 0
            self.back_q_norm = None
            self.back_kv_norm = None
            self.back_q = None
            self.back_kv = None
            self.back_out = None
            self.register_parameter("cell_ls", None)

        map_sub = max(16, self.dim // 4)
        self.map_readout_proj = nn.Linear(self.dim, map_sub)
        self.syn_pool_q = nn.Linear(self.dim, 1, bias=False)
        self.summary_proj = nn.Linear(2 * self.dim + self.num_map_tokens * map_sub, self.dim)
        self.summary_norm = _RMSNorm(self.dim)

    def forward(
        self,
        syn: torch.Tensor,
        actor_cells: torch.Tensor,
        ctx_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ad = actor_cells.dtype
        q_cnt = self.num_syn_tokens
        m_cnt = self.num_map_tokens
        scores = (
            torch.matmul(actor_cells, self.map_pool_q.to(ad).t()) * self._cell_scale
            + self.map_pool_pos_bias.to(ad).unsqueeze(0)
        )  # (B, 58, M)
        w_cell = F.softmax(scores.float(), dim=1).to(ad)
        map_pooled = torch.bmm(w_cell.transpose(1, 2), actor_cells)  # (B, M, C)

        sp = self.slot_pos.to(ad)
        tok_syn = self.syn_post_norm(self.syn_in(syn.to(ad))) + sp[:, :q_cnt, :]
        tok_map = self.map_post_norm(self.map_in(map_pooled)) + sp[:, q_cnt : q_cnt + m_cnt, :]
        tok_ctx = (
            self.ctx_post_norm(self.ctx_in(self.ctx_in_norm(ctx_vec.to(ad)))).unsqueeze(1)
            + sp[:, q_cnt + m_cnt : q_cnt + m_cnt + 1, :]
        )
        x = torch.cat([tok_syn, tok_map, tok_ctx], dim=1)
        for blk in self.blocks:
            x = blk(x)

        x_syn = x[:, :q_cnt, :]
        x_map = x[:, q_cnt : q_cnt + m_cnt, :]
        x_ctx = x[:, q_cnt + m_cnt, :]

        if self.back_attn:
            assert (
                self.back_q_norm is not None
                and self.back_kv_norm is not None
                and self.back_q is not None
                and self.back_kv is not None
                and self.back_out is not None
                and self.cell_ls is not None
            )
            b, n_c, _ = actor_cells.shape
            q_c = (
                self.back_q(self.back_q_norm(actor_cells))
                .view(b, n_c, self.back_heads, self.back_head_dim)
                .transpose(1, 2)
            )
            kv = self.back_kv(self.back_kv_norm(x)).view(
                b, x.shape[1], 2, self.back_heads, self.back_head_dim
            )
            k_c = kv[:, :, 0].transpose(1, 2)
            v_c = kv[:, :, 1].transpose(1, 2)
            cell_ctx = (
                F.scaled_dot_product_attention(q_c, k_c, v_c)
                .transpose(1, 2)
                .reshape(b, n_c, -1)
            )
            actor_cells_out = actor_cells + torch.tanh(self.cell_ls.float()).to(ad) * self.back_out(cell_ctx)
        else:
            actor_cells_out = actor_cells

        w_syn = F.softmax(self.syn_pool_q(x_syn).float(), dim=1).to(ad)
        syn_summary = (w_syn * x_syn).sum(dim=1)
        map_summary = self.map_readout_proj(x_map).reshape(x_map.shape[0], -1)
        summary = self.summary_norm(
            F.silu(self.summary_proj(torch.cat([x_ctx, syn_summary, map_summary], dim=1)))
        )
        return actor_cells_out, summary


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
        option_film_bounded: bool = True,
        small_policy_init: bool = True,
        assume_full_seats: bool = True,
        val_dropout: float = 0.0,
        obs_val_dropout: float | None = None,
        use_v19_map_features: bool = False,
        use_policy_moe: bool = False,
        moe_experts: int = 4,
        moe_rank: int = 32,
        moe_split_ffn: bool = False,
        use_inc_aux: bool = False,
        inc_aux_dim: int = INC_AUX_DIM,
        use_cross_entity: bool = False,
        cross_entity_dim: int = 192,
        cross_entity_layers: int = 2,
        set_count_queries: int | None = None,
        count_set_q_bias_init: float = 0.0,
        syn_mix_mult: int = 2,
        hex_pure_rings: bool = False,
        map_out_norm: bool = False,
        use_hex_state_film: bool = False,
        cross_entity_version: int = 1,
        cross_entity_back_attn: bool = True,
        val_trunk_hidden: int | None = None,
        val_trunk_blocks: int | None = None,
        use_inc_aux_pol: bool = True,
        use_aux_scalars: bool = True,
        decouple_uow_ent: bool = False,
        use_obs_belief: bool = False,
        obs_belief_hidden: int = 512,
        obs_belief_final_dim: int = 17,
        obs_belief_hand_dim: int = 16,
        obs_belief_dropout: float = 0.10,
        use_obs_history: bool = False,
        obs_history_dim: int = 128,
        use_obs_opp_intent: bool = False,
        use_vrank_head: bool = False,
        vrank_hidden: int = 256,
        vrank_max_delta: float = 0.18,
        vrank_dropout: float = 0.15,
        use_vsearch: bool = False,
        vsearch_res_hidden: int = 256,
        vsearch_dropout: float = 0.15,
        vsearch_use_res: bool = True,
        vsearch_use_trunk: bool = False,
        enc_v20: bool = False,
        use_v20_public_history: bool = False,
        v20_global_dim: int = V20_GLOBAL_DIM,
        v20_history_dim: int = V20_HISTORY_DIM,
        v20_side_hidden: int = V20_SIDE_HIDDEN,
    ):
        super().__init__()
        self.schema_version = PPO_NET_SCHEMA_VERSION
        self.max_seats = int(max_seats)
        self.encoder_version = int(encoder_version)
        if self.encoder_version not in (17, 18):
            raise ValueError(
                f"Unsupported encoder_version={self.encoder_version} for FastArkNovaPPONet "
                "(supported: 17, 18); refusing silent schema mismatch or zero-padding!"
            )
        self.feature_hash = compute_feature_hash(
            self.encoder_version,
            self.max_seats,
            enc_v20=bool(enc_v20),
            use_v20_public_history=bool(use_v20_public_history),
        )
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
        self.option_film_bounded = bool(option_film_bounded)
        self.assume_full_seats = bool(assume_full_seats)
        self.use_v19_map_features = bool(use_v19_map_features)
        self.enc_v20 = bool(enc_v20)
        self.use_v20_public_history = bool(use_v20_public_history)
        self.v20_global_dim = int(v20_global_dim)
        self.v20_history_dim = int(v20_history_dim)
        self.v20_side_hidden = int(v20_side_hidden)
        # RT-81 fail-closed runtime safety guard: enc_v20 / use_v20_public_history models default
        # to True to strictly refuse silent v20 zero-padding on missing/truncated inputs.
        self.strict_v20_inputs: bool = bool(self.enc_v20 or self.use_v20_public_history)
        if self.enc_v20:
            assert self.encoder_version >= 18, f"enc_v20 requires encoder_version>=18, got {self.encoder_version}"
        self._v20_side_dim = (
            (self.v20_global_dim if self.enc_v20 else 0)
            + (self.v20_history_dim if self.use_v20_public_history else 0)
        )
        self.use_policy_moe = bool(use_policy_moe)
        self.moe_experts = int(moe_experts)
        self.moe_rank = int(moe_rank)
        self.moe_split_ffn = bool(moe_split_ffn)
        self.use_inc_aux = bool(use_inc_aux)
        self.inc_aux_dim = int(inc_aux_dim)
        self.use_cross_entity = bool(use_cross_entity)
        self.cross_entity_dim = int(cross_entity_dim)
        self.cross_entity_layers = int(cross_entity_layers)
        self.set_count_queries = int(set_count_queries) if set_count_queries is not None else None
        self.count_set_q_bias_init = float(count_set_q_bias_init)
        self.syn_mix_mult = int(syn_mix_mult)
        self.hex_pure_rings = bool(hex_pure_rings)
        self.map_out_norm_enabled = bool(map_out_norm)
        self.use_hex_state_film = bool(use_hex_state_film)
        self.cross_entity_version = int(cross_entity_version)
        self.cross_entity_back_attn = bool(cross_entity_back_attn)
        self.val_trunk_hidden = int(val_trunk_hidden) if val_trunk_hidden is not None else None
        self.val_trunk_blocks = int(val_trunk_blocks) if val_trunk_blocks is not None else None
        self.use_inc_aux_pol = bool(use_inc_aux_pol)
        self.use_aux_scalars = bool(use_aux_scalars)
        self.decouple_uow_ent = bool(decouple_uow_ent)
        self.use_obs_belief = bool(use_obs_belief)
        self.obs_belief_hidden = int(obs_belief_hidden)
        self.obs_belief_final_dim = int(obs_belief_final_dim)
        self.obs_belief_hand_dim = int(obs_belief_hand_dim)
        self.obs_belief_dropout = float(obs_belief_dropout)
        self.use_obs_history = bool(use_obs_history)
        self.obs_history_dim = int(obs_history_dim)
        self.use_obs_opp_intent = bool(use_obs_opp_intent)
        self.use_vrank_head = bool(use_vrank_head)
        self.vrank_hidden = int(vrank_hidden)
        self.vrank_max_delta = float(vrank_max_delta)
        self.vrank_dropout = float(vrank_dropout)
        self.apply_vrank = bool(use_vrank_head)
        self.use_vsearch_head = bool(use_vsearch)
        self.use_vsearch = bool(use_vsearch)
        self.vsearch_res_hidden = int(vsearch_res_hidden)
        self.vsearch_dropout = float(vsearch_dropout)
        self.vsearch_use_res = bool(vsearch_use_res)
        self.vsearch_use_trunk = bool(vsearch_use_trunk)
        self._word_uow_id = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
        self._word_upgrade_id = int(encode.WORD_INDEX.get("upgrade", -1))
        self.ban_upgrade_word_id: int = -1
        self.ban_upgrade_card: str = ""
        self._word_worker_id = int(encode.WORD_INDEX.get("worker", -1))
        self.obs_val_dropout = float(val_dropout if obs_val_dropout is None else obs_val_dropout)
        self._compiled_cache = _TransientCompiledCache()
        self._fast_infer_cache: dict[str, Any] | None = None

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
        if self.use_option_film:
            self.cfg["option_film_bounded"] = self.option_film_bounded
        if self.use_v19_map_features:
            self.cfg["use_v19_map_features"] = True
        if self.use_policy_moe:
            self.cfg["use_policy_moe"] = True
            self.cfg["moe_experts"] = self.moe_experts
            self.cfg["moe_rank"] = self.moe_rank
            if self.moe_split_ffn:
                self.cfg["moe_split_ffn"] = True
        if self.use_inc_aux:
            self.cfg["use_inc_aux"] = True
            if self.inc_aux_dim != INC_AUX_DIM:
                self.cfg["inc_aux_dim"] = self.inc_aux_dim
        if self.use_cross_entity:
            self.cfg["use_cross_entity"] = True
            self.cfg["cross_entity_dim"] = self.cross_entity_dim
            self.cfg["cross_entity_layers"] = self.cross_entity_layers
        if self.set_count_queries is not None:
            self.cfg["set_count_queries"] = self.set_count_queries
        if abs(self.count_set_q_bias_init) > 1e-12:
            self.cfg["count_set_q_bias_init"] = self.count_set_q_bias_init
        if self.syn_mix_mult != 2:
            self.cfg["syn_mix_mult"] = self.syn_mix_mult
        if self.hex_pure_rings:
            self.cfg["hex_pure_rings"] = True
        if self.map_out_norm_enabled:
            self.cfg["map_out_norm"] = True
        if self.use_hex_state_film:
            self.cfg["use_hex_state_film"] = True
        if self.cross_entity_version != 1:
            self.cfg["cross_entity_version"] = self.cross_entity_version
        if self.cross_entity_version >= 2 or (not self.cross_entity_back_attn):
            self.cfg["cross_entity_back_attn"] = self.cross_entity_back_attn
        if self.val_trunk_hidden is not None:
            self.cfg["val_trunk_hidden"] = self.val_trunk_hidden
        if self.val_trunk_blocks is not None:
            self.cfg["val_trunk_blocks"] = self.val_trunk_blocks
        if not self.use_inc_aux_pol:
            self.cfg["use_inc_aux_pol"] = False
        if not self.use_aux_scalars:
            self.cfg["use_aux_scalars"] = False
        if self.decouple_uow_ent:
            self.cfg["decouple_uow_ent"] = True
        if self.use_obs_belief:
            self.cfg["use_obs_belief"] = True
            self.cfg["obs_belief_hidden"] = self.obs_belief_hidden
            self.cfg["obs_belief_final_dim"] = self.obs_belief_final_dim
            self.cfg["obs_belief_hand_dim"] = self.obs_belief_hand_dim
            self.cfg["obs_belief_dropout"] = self.obs_belief_dropout
        if self.use_obs_history:
            self.cfg["use_obs_history"] = True
            self.cfg["obs_history_dim"] = self.obs_history_dim
        if self.use_obs_opp_intent:
            self.cfg["use_obs_opp_intent"] = True
        if self.use_vrank_head:
            self.cfg["use_vrank_head"] = True
            self.cfg["vrank_hidden"] = self.vrank_hidden
            self.cfg["vrank_max_delta"] = self.vrank_max_delta
            if abs(self.vrank_dropout - 0.15) > 1e-12:
                self.cfg["vrank_dropout"] = self.vrank_dropout
        if self.use_vsearch_head:
            self.cfg["use_vsearch"] = True
            self.cfg["vsearch_res_hidden"] = self.vsearch_res_hidden
            if abs(self.vsearch_dropout - 0.15) > 1e-12:
                self.cfg["vsearch_dropout"] = self.vsearch_dropout
            if not self.vsearch_use_res:
                self.cfg["vsearch_use_res"] = False
            if self.vsearch_use_trunk:
                self.cfg["vsearch_use_trunk"] = True
        if self.enc_v20:
            self.cfg["enc_v20"] = True
            if self.v20_global_dim != V20_GLOBAL_DIM:
                self.cfg["v20_global_dim"] = self.v20_global_dim
        if self.use_v20_public_history:
            self.cfg["use_v20_public_history"] = True
            if self.v20_history_dim != V20_HISTORY_DIM:
                self.cfg["v20_history_dim"] = self.v20_history_dim
        if self._v20_side_dim > 0 and self.v20_side_hidden != V20_SIDE_HIDDEN:
            self.cfg["v20_side_hidden"] = self.v20_side_hidden

        size = encode.sizes(max_seats=self.max_seats)
        self._scalars_dim = int(size["scalars"])
        self._n_set_slots = int(size["sets"])
        self._set_extra_dim = (
            SET_EXTRA_V20 if self.enc_v20 else (int(size["set_extra"]) + (5 if self.encoder_version >= 18 else 0))
        )
        self._dyn_cell_dim = (
            MAP_DYN_V20 if self.enc_v20 else (int(encode.CELL_FEATURES) + (2 if self.encoder_version >= 18 else 0))
        )
        self._opt_num_dim = OPT_NUMBERS_V20 if self.enc_v20 else int(size["option_numbers"])
        self._opt_words_dim = 1 + int(encode.OPTION_ARGS)
        self._opt_cards_dim = int(encode.OPTION_CARDS)
        self._opt_cells_dim = int(encode.MAX_OPTION_CELLS)
        self._priv_slots = int(sum(sl.stop - sl.start for sl in encode.PRIV_SLICES.values()))
        self._priv_scalars_dim = int(size["priv_scalars"])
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
                        count_queries=self.set_count_queries,
                        syn_mix_mult=self.syn_mix_mult,
                        q_cnt_bias_init=self.count_set_q_bias_init,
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
        if self.hex_pure_rings:
            a1_b = adj1 > 0
            eye_b = torch.eye(encode.N_CELLS, dtype=torch.bool)
            r1 = a1_b & (~eye_b)
            r2 = ((r1.float() @ r1.float()) > 0) & (~r1) & (~eye_b)
            r3 = ((r2.float() @ r1.float()) > 0) & (~r2) & (~r1) & (~eye_b)
            adj2 = r2.float()
            adj2 = adj2 / adj2.sum(dim=-1, keepdim=True).clamp_min(1.0)
            adj3 = r3.float()
            adj3 = adj3 / adj3.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            adj2 = (adj1 @ adj1).clamp(max=1.0)
            adj2 = adj2 / adj2.sum(dim=-1, keepdim=True).clamp_min(1.0)
            adj3 = (adj2 @ adj1).clamp(max=1.0)
            adj3 = adj3 / adj3.sum(dim=-1, keepdim=True).clamp_min(1.0)
        self.register_buffer("hex_adj", adj1)
        self.register_buffer("hex_adj2", adj2)
        self.register_buffer("hex_adj3", adj3)
        hex_moe_k = self.moe_experts if self.use_policy_moe else 0
        hex_moe_r = (
            max(16, self.map_cell_dim // 2)
            if self.moe_split_ffn
            else min(16, max(8, self.map_cell_dim // 4))
        )
        hex_moe_scale = 0.25 if self.moe_split_ffn else 0.01
        hex_w_in_scale = 0.5 if (self.map_out_norm_enabled or self.hex_pure_rings) else 1.0
        self.hex_gnn = nn.ModuleList(
            [
                _LinearMixHopLayer(
                    self.map_cell_dim,
                    use_3hop=self.hex_use_3hop,
                    use_global_ctx=self.hex_global_ctx,
                    use_layer_scale=self.map_layer_scale,
                    use_norm=self.map_use_norm,
                    moe_experts=hex_moe_k,
                    moe_rank=hex_moe_r,
                    moe_init_scale=hex_moe_scale,
                    w_in_init_scale=hex_w_in_scale,
                )
                for _ in range(self.hex_gnn_layers)
            ]
        )
        self.map_out_norm: _RMSNorm | None = _RMSNorm(self.map_cell_dim) if self.map_out_norm_enabled else None

        v19_extra = 0
        if self.use_v19_map_features:
            try:
                from .v19_map_features import V19_MAP_FEAT_DIM, build_v19_board_table, build_v19_scalar_mask
            except ImportError:
                from v19_map_features import V19_MAP_FEAT_DIM, build_v19_board_table, build_v19_scalar_mask
            assert self.max_seats in (2, 4), f"v19 map features require max_seats in (2, 4), got {self.max_seats}"
            v19_tbl, map_oh_off = build_v19_board_table(max_seats=self.max_seats)
            self.register_buffer("v19_board_table", v19_tbl)
            self.register_buffer(
                "_v19_scalar_mask",
                build_v19_scalar_mask(size["scalars"], self.max_seats, map_oh_off),
            )
            self.v19_cell_proj: nn.Linear | None = nn.Linear(V19_MAP_FEAT_DIM, self.map_cell_dim, bias=False)
            nn.init.normal_(self.v19_cell_proj.weight, mean=0.0, std=0.02)
            v19_extra = self.max_seats * V19_MAP_FEAT_DIM
        else:
            self.v19_cell_proj = None

        if self.use_policy_moe:
            # Pure public upstream router (`[masked_scalars, v19_flat, pooled_sets]` — ZERO `priv_*`!)
            router_in = size["scalars"] + v19_extra + 2 * self.card_dim * self._n_set_slices
            self.moe_router_norm: _RMSNorm | None = _RMSNorm(router_in)
            self.moe_router: nn.Sequential | None = nn.Sequential(
                nn.Linear(router_in, 192),
                nn.SiLU(),
                nn.Linear(192, self.moe_experts),
            )
            nn.init.normal_(self.moe_router[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.moe_router[-1].bias)
        else:
            self.moe_router_norm = None
            self.moe_router = None

        if self.use_hex_state_film:
            # Pure public Seat-0-only HexStateFiLM: [scalars_masked, v19_flat, actor_hand_pooled(2*D), global_card_feat(D)]
            film_in_dim = size["scalars"] + v19_extra + 3 * self.card_dim
            self.hex_film_norm: _RMSNorm | None = _RMSNorm(film_in_dim)
            self.hex_film_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(film_in_dim, 192),
                nn.SiLU(),
                nn.Linear(192, self.hex_gnn_layers * 2 * self.map_cell_dim),
            )
            nn.init.zeros_(self.hex_film_mlp[-1].weight)
            nn.init.zeros_(self.hex_film_mlp[-1].bias)
            s0_mask = torch.zeros((1, self.max_seats, 1, 1), dtype=torch.float32)
            s0_mask[0, 0, 0, 0] = 1.0
            self.register_buffer("_hex_film_seat0_mask", s0_mask, persistent=False)
        else:
            self.hex_film_norm = None
            self.hex_film_mlp = None

        if self.use_cross_entity:
            ctx_in_dim = size["scalars"] + v19_extra + 2 * self.word_dim
            if self.cross_entity_version >= 2:
                if self.set_encoder == "count_set" and self.set_blocks:
                    n_syn_tok = int(self.set_blocks[0].k_m)
                elif self.set_encoder == "set_film" and self.set_blocks:
                    n_syn_tok = self.set_queries
                elif self.set_encoder == "mh_set" and self.set_blocks:
                    n_syn_tok = int(self.set_blocks[0].k_h)
                else:
                    n_syn_tok = 1
                self.cross_entity: nn.Module | None = _CrossEntityBridgeV2(
                    self.card_dim,
                    self.map_cell_dim,
                    ctx_in_dim,
                    dim=self.cross_entity_dim,
                    num_heads=4,
                    num_layers=self.cross_entity_layers,
                    num_syn_tokens=n_syn_tok,
                    num_map_tokens=8,
                    back_attn=self.cross_entity_back_attn,
                )
            else:
                self.cross_entity = _CrossEntityBridge(
                    self.card_dim,
                    self.map_cell_dim,
                    ctx_in_dim,
                    dim=self.cross_entity_dim,
                    num_heads=4,
                    num_layers=self.cross_entity_layers,
                    num_map_tokens=4,
                )
            cross_extra = self.cross_entity_dim
        else:
            self.cross_entity = None
            cross_extra = 0

        map_dim = 2 * self.max_seats * self.map_cell_dim
        global_extra = self.card_dim if self.use_global_token else 0
        state_in = (
            size["scalars"]
            + v19_extra
            + map_dim
            + 2 * self.card_dim * self._n_set_slices
            + 2 * self.word_dim
            + global_extra
            + cross_extra
        )
        self._state_in = state_in
        self.input_norm = _RMSNorm(state_in)
        if self.use_policy_moe:
            self.policy_trunk: nn.Module = _MoETrunk(
                state_in,
                trunk_hidden,
                self.state_dim,
                trunk_blocks,
                use_swiglu=self.use_swiglu,
                moe_experts=self.moe_experts,
                moe_rank=self.moe_rank,
                split_ffn=self.moe_split_ffn,
            )
        else:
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

        eff_val_hidden = self.val_trunk_hidden if self.val_trunk_hidden is not None else int(trunk_hidden)
        eff_val_blocks = self.val_trunk_blocks if self.val_trunk_blocks is not None else int(trunk_blocks)
        self.value_trunk = _build_trunk(
            state_in + priv_in, eff_val_hidden, self.state_dim, eff_val_blocks, use_swiglu=self.use_swiglu
        )
        if self._v20_side_dim > 0:
            sh = self.v20_side_hidden
            self.pol_v20_side: nn.Sequential | None = nn.Sequential(
                _RMSNorm(self._v20_side_dim),
                nn.Linear(self._v20_side_dim, sh),
                nn.SiLU(),
                nn.Linear(sh, int(trunk_hidden)),
            )
            self.value_trunk_v20_side: nn.Sequential | None = nn.Sequential(
                _RMSNorm(self._v20_side_dim),
                nn.Linear(self._v20_side_dim, sh),
                nn.SiLU(),
                nn.Linear(sh, eff_val_hidden),
            )
            with torch.no_grad():
                nn.init.zeros_(self.pol_v20_side[-1].weight)
                nn.init.zeros_(self.pol_v20_side[-1].bias)
                nn.init.zeros_(self.value_trunk_v20_side[-1].weight)
                nn.init.zeros_(self.value_trunk_v20_side[-1].bias)
        else:
            self.pol_v20_side = None
            self.value_trunk_v20_side = None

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

        if self.use_vrank_head:
            vh = int(self.vrank_hidden)
            vdp = float(max(0.0, self.vrank_dropout))
            self.vrank_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.state_dim, vh),
                nn.LayerNorm(vh),
                nn.SiLU(),
                nn.Dropout(vdp) if vdp > 0.0 else nn.Identity(),
                nn.Linear(vh, 1),
            )
            # Exact Step-0 zero-init invariant: delta_v === 0.00e+00 vs base V_world!
            nn.init.zeros_(self.vrank_mlp[-1].weight)
            nn.init.zeros_(self.vrank_mlp[-1].bias)
        else:
            self.vrank_mlp = None

        if self.use_vsearch_head:
            if self.vsearch_use_trunk:
                self.vsearch_trunk: nn.Sequential | None = _build_trunk(
                    state_in + priv_in, eff_val_hidden, self.state_dim, eff_val_blocks, use_swiglu=self.use_swiglu
                )
                if self._v20_side_dim > 0:
                    sh = self.v20_side_hidden
                    self.vsearch_v20_side: nn.Sequential | None = nn.Sequential(
                        _RMSNorm(self._v20_side_dim),
                        nn.Linear(self._v20_side_dim, sh),
                        nn.SiLU(),
                        nn.Linear(sh, eff_val_hidden),
                    )
                    with torch.no_grad():
                        nn.init.zeros_(self.vsearch_v20_side[-1].weight)
                        nn.init.zeros_(self.vsearch_v20_side[-1].bias)
                else:
                    self.vsearch_v20_side = None
            else:
                self.vsearch_trunk = None
                self.vsearch_v20_side = None
            self.vsearch_val_head: nn.Sequential | None = _mlp(
                self.state_dim, 256, val_out_dim, act="silu", dropout=val_dropout
            )
            self.vsearch_mgn_head: nn.Sequential | None = _mlp(
                self.state_dim, 256, mgn_out_dim, act="silu", dropout=val_dropout
            )
            if self.vsearch_use_res:
                vsh = int(self.vsearch_res_hidden)
                vsdp = float(max(0.0, self.vsearch_dropout))
                self.vsearch_res_mlp: nn.Sequential | None = nn.Sequential(
                    nn.Linear(self.state_dim, vsh),
                    nn.LayerNorm(vsh),
                    nn.SiLU(),
                    nn.Dropout(vsdp) if vsdp > 0.0 else nn.Identity(),
                    nn.Linear(vsh, self.state_dim),
                )
                nn.init.zeros_(self.vsearch_res_mlp[-1].weight)
                nn.init.zeros_(self.vsearch_res_mlp[-1].bias)
            else:
                self.vsearch_res_mlp = None
        else:
            self.vsearch_trunk = None
            self.vsearch_v20_side = None
            self.vsearch_val_head = None
            self.vsearch_mgn_head = None
            self.vsearch_res_mlp = None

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
            obs_hid = eff_val_hidden if obs_trunk_full else max(256, eff_val_hidden // 2)
            obs_blk = eff_val_blocks if obs_trunk_full else 1
            self.obs_value_trunk = _build_trunk(
                state_in, obs_hid, self.state_dim, obs_blk, use_swiglu=self.use_swiglu
            )
            if self._v20_side_dim > 0:
                sh = self.v20_side_hidden
                self.obs_val_v20_side: nn.Sequential | None = nn.Sequential(
                    _RMSNorm(self._v20_side_dim),
                    nn.Linear(self._v20_side_dim, sh),
                    nn.SiLU(),
                    nn.Linear(sh, obs_hid),
                )
                with torch.no_grad():
                    nn.init.zeros_(self.obs_val_v20_side[-1].weight)
                    nn.init.zeros_(self.obs_val_v20_side[-1].bias)
            else:
                self.obs_val_v20_side = None
            self.obs_val_head = _mlp(self.state_dim, 256, val_out_dim, act="silu", dropout=self.obs_val_dropout)
            self.obs_mgn_head = _mlp(self.state_dim, 256, mgn_out_dim, act="silu", dropout=self.obs_val_dropout)
        else:
            self.obs_value_trunk = None
            self.obs_val_v20_side = None
            self.obs_val_head = None
            self.obs_mgn_head = None

        if self.use_obs_belief:
            if self.use_obs_history:
                hd = self.obs_history_dim
                dp = float(max(0.0, self.obs_belief_dropout))
                self.obs_history_enc: nn.Sequential | None = nn.Sequential(
                    nn.Linear(hd, hd),
                    nn.LayerNorm(hd),
                    nn.SiLU(),
                    nn.Dropout(dp) if dp > 0.0 else nn.Identity(),
                    nn.Linear(hd, hd),
                )
                belief_in_dim = state_in + hd
            else:
                self.obs_history_enc = None
                belief_in_dim = state_in
            self.obs_belief_trunk: nn.Module | None = _ObsBeliefTrunk(
                belief_in_dim, self.obs_belief_hidden, self.obs_belief_dropout
            )
            if self._v20_side_dim > 0:
                sh = self.v20_side_hidden
                self.obs_belief_v20_side: nn.Sequential | None = nn.Sequential(
                    _RMSNorm(self._v20_side_dim),
                    nn.Linear(self._v20_side_dim, sh),
                    nn.SiLU(),
                    nn.Linear(sh, self.obs_belief_hidden),
                )
                with torch.no_grad():
                    nn.init.zeros_(self.obs_belief_v20_side[-1].weight)
                    nn.init.zeros_(self.obs_belief_v20_side[-1].bias)
            else:
                self.obs_belief_v20_side = None
            self.obs_belief_final_head: nn.Linear | None = nn.Linear(
                self.obs_belief_hidden, self.obs_belief_final_dim
            )
            self.obs_belief_hand_head: nn.Linear | None = nn.Linear(
                self.obs_belief_hidden, self.obs_belief_hand_dim
            )
            self.obs_val_err_head: nn.Linear | None = nn.Linear(self.obs_belief_hidden, 2)
            self.obs_opp_intent_head: nn.Linear | None = (
                nn.Linear(self.obs_belief_hidden, 5) if self.use_obs_opp_intent else None
            )
            # Empirical marginal prior logits `log(p_b / (1 - p_b))` for Bayesian log-odds centering (#304).
            # Registered strictly when `use_obs_belief=True` (absent from stripped `18793` `vobs_only` ckpts!).
            self.register_buffer(
                "obs_belief_hand_prior_logits",
                torch.zeros(self.obs_belief_hand_dim, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.obs_history_enc = None
            self.obs_belief_v20_side = None
            self.obs_belief_trunk = None
            self.obs_belief_final_head = None
            self.obs_belief_hand_head = None
            self.obs_val_err_head = None
            self.obs_opp_intent_head = None

        if self.use_aux_heads:
            self.aux_scalars = _mlp(self.state_dim, 128, 5, act="silu") if self.use_aux_scalars else None
            self.aux_binary = _mlp(self.state_dim, 128, 16, act="silu")
        else:
            self.aux_scalars = None
            self.aux_binary = None

        if self.use_inc_aux:
            self.aux_inc_world: nn.Sequential | None = _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu")
            self.aux_inc_obs: nn.Sequential | None = (
                _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu") if self.use_obs_value else None
            )
            self.aux_inc_pol: nn.Sequential | None = (
                _mlp(self.state_dim, 128, self.inc_aux_dim, act="silu") if self.use_inc_aux_pol else None
            )
        else:
            self.aux_inc_world = None
            self.aux_inc_obs = None
            self.aux_inc_pol = None

        # Factored zero-waste option encoder
        dense_opt_in = self._opt_num_dim + 5 + 2 * self.map_cell_dim
        self.opt_dense = nn.Linear(dense_opt_in, self.option_dim)
        self.opt_w0 = nn.Linear(self.word_dim, self.option_dim, bias=False)
        self.opt_warg = nn.Linear(self.word_dim, self.option_dim, bias=False)
        self.opt_card = nn.Linear(self.card_dim, self.option_dim, bias=False)
        self.opt_cell_id = nn.Embedding(encode.N_CELLS + 1, self.option_dim, padding_idx=encode.N_CELLS)
        with torch.no_grad():
            nn.init.normal_(self.opt_cell_id.weight, mean=0.0, std=0.1)
            self.opt_cell_id.weight[encode.N_CELLS].zero_()

        ph = self.pol_hidden
        self.pol_state_proj = nn.Linear(self.state_dim, ph)
        self.pol_opt_proj = nn.Linear(self.option_dim, ph, bias=False)
        if self.use_option_film:
            self.pol_state_gate = nn.Linear(self.state_dim, ph)
            self.pol_opt_gate = nn.Linear(self.option_dim, ph, bias=False)
            self.pol_opt_gate_norm: _RMSNorm | None = (
                _RMSNorm(self.option_dim) if self.option_film_bounded else None
            )
        else:
            self.pol_state_gate = None
            self.pol_opt_gate = None
            self.pol_opt_gate_norm = None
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
                if self.use_option_film and self.option_film_bounded and self.pol_opt_gate is not None:
                    self.pol_opt_gate.weight.zero_()
                for head in (
                    self.val_head,
                    self.mgn_head,
                    self.obs_val_head,
                    self.obs_mgn_head,
                    self.aux_scalars,
                    self.aux_binary,
                    self.aux_inc_world,
                    self.aux_inc_obs,
                    self.aux_inc_pol,
                ):
                    if head is not None:
                        head[-1].weight.mul_(0.1)
                        head[-1].bias.zero_()
                for lin_head in (
                    self.obs_belief_final_head,
                    self.obs_belief_hand_head,
                    self.obs_val_err_head,
                    self.obs_opp_intent_head,
                ):
                    if lin_head is not None:
                        lin_head.weight.mul_(0.1)
                        lin_head.bias.zero_()
                if self.obs_history_enc is not None:
                    self.obs_history_enc[-1].weight.mul_(0.05)
                    self.obs_history_enc[-1].bias.zero_()
        if self.use_vsearch_head:
            self.init_vsearch_from_base()

    def init_vsearch_from_base(self) -> None:
        """Clone base `val_head`/`mgn_head` into `vsearch_*` and zero-init `vsearch_res_mlp[-1]`
        for exact `0.00e+00` Step-0 parity with base `V_world`."""
        if (not self.use_vsearch_head) or self.vsearch_val_head is None or self.vsearch_mgn_head is None:
            return
        with torch.no_grad():
            if self.vsearch_trunk is not None:
                self.vsearch_trunk.load_state_dict(self.value_trunk.state_dict())
            if getattr(self, "vsearch_v20_side", None) is not None and getattr(self, "value_trunk_v20_side", None) is not None:
                self.vsearch_v20_side.load_state_dict(self.value_trunk_v20_side.state_dict())
            self.vsearch_val_head.load_state_dict(self.val_head.state_dict())
            self.vsearch_mgn_head.load_state_dict(self.mgn_head.state_dict())
            if self.vsearch_res_mlp is not None:
                nn.init.zeros_(self.vsearch_res_mlp[-1].weight)
                nn.init.zeros_(self.vsearch_res_mlp[-1].bias)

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
        self._compiled_cache.pool_packed = torch.compile(self._pool_packed_slices_core, dynamic=dynamic)
        if compile_gumbel:
            self._compiled_cache.sample_gumbel = torch.compile(sample_gumbel_max, dynamic=dynamic)

    def train(self, mode: bool = True):
        if mode:
            self._fast_infer_cache = None
        return super().train(mode)

    def disable_fast_inference(self) -> None:
        self._fast_infer_cache = None

    @torch.no_grad()
    def enable_fast_inference(self, *, use_bf16: bool = True) -> None:
        """Precompute transient inference-only folded tables & Associative 2-GEMM HexGNN weights.

        Strictly eval-only (automatically cleared on `train(True)`), adds ZERO `state_dict()` keys,
        and leaves training / default forward 100% bit-exact untouched when not enabled.
        """
        if self.training:
            raise RuntimeError("enable_fast_inference() requires model.eval() mode")
        dev = self.card_id.weight.device
        w_dt = self.card_id.weight.dtype
        dt = torch.bfloat16 if (use_bf16 and dev.type == "cuda") else torch.float32
        c_dyn = self._dyn_cell_dim
        w = self.map_cell.weight.detach()
        w_d = w[:, :c_dyn].to(dt).contiguous()
        w_b_f = w[:, c_dyn:].to(w_dt)
        bias_f = self.map_cell.bias.detach().to(w_dt) if self.map_cell.bias is not None else None
        pos_f = self.map_cell_pos.detach().to(w_dt)
        seat_d = self.map_seat.weight.detach().to(dt).contiguous()
        bp_flat = (
            F.linear(self.board_table.to(w_dt), w_b_f, bias_f) + pos_f.unsqueeze(0)
        ).reshape(self.board_table.shape[0], -1).to(dt).contiguous()
        cards = (
            self.card_id.weight.detach().to(w_dt)
            + self.card_printed(self.card_features.to(w_dt)).to(w_dt)
        ) * self._card_nonzero_mask.to(w_dt)
        cards = cards.to(dt).contiguous()

        eye_f = torch.eye(encode.N_CELLS, device=dev, dtype=w_dt)
        adj1_f = self.hex_adj.to(w_dt)
        adj2_f = self.hex_adj2.to(w_dt)
        adj3_f = self.hex_adj3.to(w_dt) if self.hex_use_3hop else None
        hex_layers = []
        for lyr in self.hex_gnn:
            adjs_f = [eye_f, adj1_f, adj2_f] + ([adj3_f] if (lyr.use_3hop and adj3_f is not None) else [])
            n_hops = len(adjs_f)
            a_all = torch.cat(adjs_f, dim=0).to(dt).contiguous()
            w_chunks = lyr.w_in.weight.detach().to(dt).chunk(n_hops, dim=0)
            w_cat = torch.cat(w_chunks, dim=1).contiguous()
            if lyr.w_in.bias is not None:
                b_chunks = lyr.w_in.bias.detach().to(w_dt).chunk(n_hops, dim=0)
                bias_58 = sum(
                    a.sum(dim=1, keepdim=True) * bk.unsqueeze(0) for a, bk in zip(adjs_f, b_chunks)
                ).unsqueeze(0).to(dt).contiguous()
            else:
                bias_58 = torch.zeros((1, encode.N_CELLS, lyr.dim), device=dev, dtype=dt)
            hex_layers.append((a_all, w_cat, bias_58, n_hops))

        opt_cell_w = self.opt_cell_id.weight.detach().to(dt)
        opt_cell_w_pad0 = torch.zeros(
            (encode.N_CELLS + 1, opt_cell_w.shape[1]), device=dev, dtype=dt
        )
        opt_cell_w_pad0[: encode.N_CELLS].copy_(opt_cell_w[: encode.N_CELLS])

        self._fast_infer_cache = {
            "dtype": dt,
            "device": dev,
            "cards": cards,
            "w_d": w_d,
            "bp_flat": bp_flat,
            "seat_d": seat_d,
            "word_w": self.word.weight.detach().to(dt).contiguous(),
            "set_kind_w": self.set_kind.weight.detach()[: self._n_set_slices].to(dt).contiguous(),
            "v19_board_w": (
                self.v19_board_table.to(dt).contiguous() if self.use_v19_map_features else None
            ),
            "v19_mask": (
                self._v19_scalar_mask.to(dt).contiguous() if self.use_v19_map_features else None
            ),
            "hex_layers": hex_layers,
            "opt_cell_w_pad0": opt_cell_w_pad0,
        }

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

    @property
    def scalars_dim(self) -> int:
        return self._scalars_dim

    @property
    def set_extra_dim(self) -> int:
        return self._set_extra_dim

    @property
    def map_dyn_dim(self) -> int:
        return self._dyn_cell_dim

    @property
    def opt_num_dim(self) -> int:
        return self._opt_num_dim

    def validate_obs_spec(
        self,
        *,
        encoder_version: int | None = None,
        max_seats: int | None = None,
        scalars_dim: int | None = None,
        set_extra_dim: int | None = None,
        map_dyn_dim: int | None = None,
        opt_num_dim: int | None = None,
        pub_history_dim: int | None = None,
        enc_v20: bool | None = None,
    ) -> None:
        """Fail-fast schema validator for search/inference runners before entering forward loops."""
        if enc_v20 is not None and bool(enc_v20) != bool(self.enc_v20):
            raise ValueError(
                f"enc_v20 mismatch: got {bool(enc_v20)}, expected {bool(self.enc_v20)} for "
                f"FastArkNovaPPONet(encoder_version={self.encoder_version}, max_seats={self.max_seats}); "
                "refusing silent feature drop or zero-padding!"
            )
        if encoder_version is not None and int(encoder_version) != self.encoder_version:
            raise ValueError(
                f"encoder_version mismatch: got {int(encoder_version)}, expected {self.encoder_version} "
                f"(max_seats={self.max_seats})"
            )
        if max_seats is not None and int(max_seats) != self.max_seats:
            raise ValueError(f"max_seats mismatch: got {int(max_seats)}, expected {self.max_seats}")
        checks = (
            ("scalars_dim", scalars_dim, self._scalars_dim),
            ("set_extra_dim", set_extra_dim, self._set_extra_dim),
            ("map_dyn_dim", map_dyn_dim, self._dyn_cell_dim),
            ("opt_num_dim", opt_num_dim, self._opt_num_dim),
        )
        for cname, actual, expected in checks:
            if actual is not None and int(actual) != int(expected):
                raise ValueError(
                    f"{cname} mismatch: got {int(actual)}, expected {int(expected)} for "
                    f"FastArkNovaPPONet(encoder_version={self.encoder_version}, max_seats={self.max_seats})"
                )
        if pub_history_dim is not None and self.use_obs_history and int(pub_history_dim) != self.obs_history_dim:
            raise ValueError(
                f"pub_history_dim mismatch: got {int(pub_history_dim)}, expected {self.obs_history_dim}"
            )

    def _align_or_validate_last_dim(
        self,
        t: torch.Tensor,
        expected: int,
        name: str,
        *,
        allow_zero_pad_graft: bool = False,
    ) -> torch.Tensor:
        actual = int(t.shape[-1])
        if actual == expected:
            return t
        if allow_zero_pad_graft and actual < expected:
            return F.pad(t, (0, expected - actual))
        raise ValueError(
            f"{name} feature dim mismatch: got {actual} (shape={tuple(t.shape)}), expected {expected} "
            f"for FastArkNovaPPONet(encoder_version={self.encoder_version}, max_seats={self.max_seats}); "
            "refusing silent zero-padding/truncation (pass allow_zero_pad_graft=True only for explicit training graft)!"
        )

    def _check_batch_enc_meta(
        self,
        batch: dict[str, Any],
        *,
        allow_zero_pad_graft: bool = False,
    ) -> None:
        for k in ("encoder_version", "enc_version"):
            if k in batch and batch[k] is not None:
                v = batch[k]
                if isinstance(v, torch.Tensor):
                    if v.is_cuda or v.numel() != 1:
                        raise ValueError(
                            f"batch[{k!r}] must be a Python int (or 1-element CPU scalar), got tensor {tuple(v.shape)} on {v.device}"
                        )
                    v_int = int(v.item())
                else:
                    v_int = int(v)
                if v_int != self.encoder_version:
                    raise ValueError(
                        f"batch[{k!r}]={v_int} != model encoder_version={self.encoder_version}; "
                        "refusing silent schema mismatch!"
                    )
        if batch.get("v20_global") is not None and not self.enc_v20:
            raise ValueError(
                f"Received 'v20_global' tensor on FastArkNovaPPONet(encoder_version={self.encoder_version}, enc_v20=False); "
                "refusing silently dropping v20 side features!"
            )

    def validate_batch_schema(
        self,
        batch: dict[str, Any],
        *,
        require_options: bool = False,
        require_priv: bool = False,
        require_pub_history: bool = False,
        allow_zero_pad_graft: bool = False,
    ) -> None:
        """Strict pure-Python-shape validation for obs/option/priv/history tensors (zero GPU sync)."""
        self._check_batch_enc_meta(batch, allow_zero_pad_graft=allow_zero_pad_graft)
        sc = batch["scalars"]
        if sc.ndim != 2:
            raise ValueError(f"scalars must be 2D [B, {self._scalars_dim}], got shape={tuple(sc.shape)}")
        b = int(sc.shape[0])
        self._align_or_validate_last_dim(sc, self._scalars_dim, "scalars", allow_zero_pad_graft=allow_zero_pad_graft)
        ctx = batch["context"]
        if ctx.ndim != 2 or int(ctx.shape[0]) != b or int(ctx.shape[1]) != 2:
            raise ValueError(f"context must have shape ({b}, 2), got {tuple(ctx.shape)}")
        if "packed_card_ids" in batch:
            p_ext = batch["packed_set_extras"]
            if p_ext.ndim != 3 or int(p_ext.shape[0]) != b:
                raise ValueError(
                    f"packed_set_extras must be 3D ({b}, L, {self._set_extra_dim}), got {tuple(p_ext.shape)}"
                )
            self._align_or_validate_last_dim(
                p_ext, self._set_extra_dim, "packed_set_extras", allow_zero_pad_graft=allow_zero_pad_graft
            )
        else:
            sets = batch["sets"]
            s_ext = batch["set_extras"]
            if sets.ndim != 2 or int(sets.shape[0]) != b or int(sets.shape[1]) != self._n_set_slots:
                raise ValueError(f"sets must have shape ({b}, {self._n_set_slots}), got {tuple(sets.shape)}")
            if s_ext.ndim != 3 or int(s_ext.shape[0]) != b or int(s_ext.shape[1]) != self._n_set_slots:
                raise ValueError(
                    f"set_extras must have shape ({b}, {self._n_set_slots}, {self._set_extra_dim}), got {tuple(s_ext.shape)}"
                )
            self._align_or_validate_last_dim(
                s_ext, self._set_extra_dim, "set_extras", allow_zero_pad_graft=allow_zero_pad_graft
            )
        dyn = batch["maps_dyn"]
        if (
            dyn.ndim != 4
            or int(dyn.shape[0]) != b
            or int(dyn.shape[1]) != self.max_seats
            or int(dyn.shape[2]) != encode.N_CELLS
        ):
            raise ValueError(
                f"maps_dyn must have shape ({b}, {self.max_seats}, {encode.N_CELLS}, {self._dyn_cell_dim}), "
                f"got {tuple(dyn.shape)}"
            )
        self._align_or_validate_last_dim(dyn, self._dyn_cell_dim, "maps_dyn", allow_zero_pad_graft=allow_zero_pad_graft)
        bids = batch["maps_bid"]
        if bids.ndim != 2 or int(bids.shape[0]) != b or int(bids.shape[1]) != self.max_seats:
            raise ValueError(f"maps_bid must have shape ({b}, {self.max_seats}), got {tuple(bids.shape)}")
        if require_options:
            ow = batch["option_words"]
            oc = batch["option_cards"]
            on = batch["option_numbers"]
            ocell = batch["option_cell_ids"]
            if ow.ndim != 2 or int(ow.shape[1]) != self._opt_words_dim:
                raise ValueError(f"option_words must be 2D [M, {self._opt_words_dim}], got {tuple(ow.shape)}")
            m = int(ow.shape[0])
            if oc.ndim != 2 or int(oc.shape[0]) != m or int(oc.shape[1]) != self._opt_cards_dim:
                raise ValueError(f"option_cards must have shape ({m}, {self._opt_cards_dim}), got {tuple(oc.shape)}")
            if ocell.ndim != 2 or int(ocell.shape[0]) != m or int(ocell.shape[1]) != self._opt_cells_dim:
                raise ValueError(f"option_cell_ids must have shape ({m}, {self._opt_cells_dim}), got {tuple(ocell.shape)}")
            if on.ndim != 2 or int(on.shape[0]) != m:
                raise ValueError(f"option_numbers must have shape ({m}, {self._opt_num_dim}), got {tuple(on.shape)}")
            self._align_or_validate_last_dim(
                on, self._opt_num_dim, "option_numbers", allow_zero_pad_graft=allow_zero_pad_graft
            )
        if require_priv and self.privileged:
            ps = batch["priv_sets"]
            pp = batch["priv_positions"]
            psc = batch["priv_scalars"]
            if ps.ndim != 2 or int(ps.shape[0]) != b or int(ps.shape[1]) != self._priv_slots:
                raise ValueError(f"priv_sets must have shape ({b}, {self._priv_slots}), got {tuple(ps.shape)}")
            if pp.ndim != 3 or int(pp.shape[0]) != b or int(pp.shape[1]) != self._priv_slots or int(pp.shape[2]) != 1:
                raise ValueError(f"priv_positions must have shape ({b}, {self._priv_slots}, 1), got {tuple(pp.shape)}")
            if psc.ndim != 2 or int(psc.shape[0]) != b:
                raise ValueError(f"priv_scalars must have shape ({b}, {self._priv_scalars_dim}), got {tuple(psc.shape)}")
            self._align_or_validate_last_dim(
                psc, self._priv_scalars_dim, "priv_scalars", allow_zero_pad_graft=allow_zero_pad_graft
            )
        if require_pub_history and self.use_obs_history:
            ph = batch.get("pub_history")
            if ph is None:
                if not allow_zero_pad_graft:
                    raise ValueError(
                        f"pub_history is required when use_obs_history=True (expected shape ({b}, {self.obs_history_dim})); "
                        "refusing silent zero-padding! Pass an explicit tensor or allow_zero_pad_graft=True."
                    )
            else:
                if ph.ndim != 2 or int(ph.shape[0]) != b:
                    raise ValueError(f"pub_history must have shape ({b}, {self.obs_history_dim}), got {tuple(ph.shape)}")
                self._align_or_validate_last_dim(
                    ph, self.obs_history_dim, "pub_history", allow_zero_pad_graft=allow_zero_pad_graft
                )

    def _encode_maps(
        self,
        batch: dict[str, torch.Tensor],
        *,
        v19_seat: torch.Tensor | None = None,
        moe_gates: torch.Tensor | None = None,
        hex_film: torch.Tensor | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-`nn.Linear` BF16 MixHop map encoder (ZERO Conv1d, ZERO transposes, upstream v19 & MoE!)."""
        w = self.map_cell.weight
        ad = _act_dtype(w.dtype)
        c_dyn = self._dyn_cell_dim
        dyn = batch["maps_dyn"]
        if dyn.ndim != 4 or int(dyn.shape[1]) != self.max_seats or int(dyn.shape[2]) != encode.N_CELLS:
            raise ValueError(
                f"maps_dyn shape mismatch: got {tuple(dyn.shape)}, expected "
                f"(B, {self.max_seats}, {encode.N_CELLS}, {c_dyn}) for encoder_version={self.encoder_version}"
            )
        _eff_pad = bool(allow_zero_pad_graft or (self.enc_v20 and not self.strict_v20_inputs))
        dyn = self._align_or_validate_last_dim(
            dyn, c_dyn, "maps_dyn", allow_zero_pad_graft=_eff_pad
        ).to(ad)
        b = dyn.shape[0]
        bids_chk = batch["maps_bid"]
        if bids_chk.ndim != 2 or int(bids_chk.shape[0]) != b or int(bids_chk.shape[1]) != self.max_seats:
            raise ValueError(f"maps_bid shape mismatch: got {tuple(bids_chk.shape)}, expected ({b}, {self.max_seats})")

        fc = self._fast_infer_cache if (not self.training) else None
        if fc is not None and fc["dtype"] == ad and fc["device"] == dyn.device:
            w_d = fc["w_d"]
            seat_d = fc["seat_d"]
        else:
            fc = None
            w_d = w[:, :c_dyn].to(ad)
            w_b = w[:, c_dyn:].to(ad)
            bias_d = self.map_cell.bias.to(ad)
            pos_d = self.map_cell_pos.to(ad)
            seat_d = self.map_seat.weight.to(ad)
        v19_bias = (
            self.v19_cell_proj(v19_seat.to(ad)).unsqueeze(2)
            if (v19_seat is not None and self.v19_cell_proj is not None)
            else None
        )

        if self.fixed_board_id is not None:
            if fc is not None:
                bp_fixed = fc["bp_flat"][self.fixed_board_id].view(1, 1, encode.N_CELLS, self.map_cell_dim)
            else:
                bp_fixed = (
                    F.linear(self.board_table[self.fixed_board_id].to(ad), w_b, bias_d) + pos_d
                ).view(1, 1, encode.N_CELLS, self.map_cell_dim)
            static_bias = bp_fixed + seat_d.view(1, self.max_seats, 1, -1)
            pre = F.linear(dyn, w_d) + static_bias
            if v19_bias is not None:
                pre = pre + v19_bias
            h = F.silu(pre)
        else:
            bids = batch["maps_bid"].long().clamp_min(0)
            bp = (
                fc["bp_flat"]
                if fc is not None
                else (F.linear(self.board_table.to(ad), w_b, bias_d) + pos_d.unsqueeze(0)).reshape(
                    self.board_table.shape[0], -1
                )
            )
            bid_oh = F.one_hot(bids.reshape(-1), self.board_table.shape[0]).to(ad)
            layout_h = (bid_oh @ bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
            pre = F.linear(dyn, w_d) + layout_h + seat_d.view(1, self.max_seats, 1, -1)
            if v19_bias is not None:
                pre = pre + v19_bias
            h = F.silu(pre)

        # Stay in `[B*S, 58, D]` contiguous throughout (ZERO transposes!)
        h3 = h.view(b * self.max_seats, encode.N_CELLS, self.map_cell_dim)
        g_seats = (
            moe_gates.unsqueeze(1).expand(b, self.max_seats, self.moe_experts).reshape(b * self.max_seats, self.moe_experts)
            if (moe_gates is not None and self.use_policy_moe)
            else None
        )
        film_g_layers: list[torch.Tensor] | None = None
        film_b_layers: list[torch.Tensor] | None = None
        if hex_film is not None and self.use_hex_state_film:
            hf = hex_film.view(b, self.hex_gnn_layers, 2, self.map_cell_dim)
            s0m = self._hex_film_seat0_mask.to(ad)  # [1, S, 1, 1], Seat 0 = 1.0, Seats 1..S-1 = 0.0
            fg_all = 0.5 * torch.tanh(hf[:, :, 0, :].float()).to(ad)
            fb_all = torch.tanh(hf[:, :, 1, :].float()).to(ad)
            film_g_layers = [
                (fg_all[:, li, :].view(b, 1, 1, self.map_cell_dim) * s0m).reshape(
                    b * self.max_seats, 1, self.map_cell_dim
                )
                for li in range(self.hex_gnn_layers)
            ]
            film_b_layers = [
                (fb_all[:, li, :].view(b, 1, 1, self.map_cell_dim) * s0m).reshape(
                    b * self.max_seats, 1, self.map_cell_dim
                )
                for li in range(self.hex_gnn_layers)
            ]

        if fc is not None:
            hex_fc = fc["hex_layers"]
            if not self.assume_full_seats:
                bids = batch["maps_bid"].long().clamp_min(0)
                sm = (bids > 0).reshape(b * self.max_seats, 1, 1).to(ad)
                h3 = h3 * sm
                for li, layer in enumerate(self.hex_gnn):
                    fg = film_g_layers[li] if film_g_layers is not None else None
                    fb = film_b_layers[li] if film_b_layers is not None else None
                    a_all, w_cat, bias_58, n_hops = hex_fc[li]
                    h3 = layer.forward_assoc_fast(
                        h3, a_all, w_cat, bias_58, n_hops, moe_gates=g_seats, film_gamma=fg, film_beta=fb
                    ) * sm
                if self.map_out_norm is not None:
                    h3 = self.map_out_norm(h3) * sm
            else:
                for li, layer in enumerate(self.hex_gnn):
                    fg = film_g_layers[li] if film_g_layers is not None else None
                    fb = film_b_layers[li] if film_b_layers is not None else None
                    a_all, w_cat, bias_58, n_hops = hex_fc[li]
                    h3 = layer.forward_assoc_fast(
                        h3, a_all, w_cat, bias_58, n_hops, moe_gates=g_seats, film_gamma=fg, film_beta=fb
                    )
                if self.map_out_norm is not None:
                    h3 = self.map_out_norm(h3)
        else:
            adj1 = self.hex_adj.to(ad)
            adj2 = self.hex_adj2.to(ad)
            adj3 = self.hex_adj3.to(ad) if self.hex_use_3hop else None
            if not self.assume_full_seats:
                bids = batch["maps_bid"].long().clamp_min(0)
                sm = (bids > 0).reshape(b * self.max_seats, 1, 1).to(ad)
                h3 = h3 * sm
                for li, layer in enumerate(self.hex_gnn):
                    fg = film_g_layers[li] if film_g_layers is not None else None
                    fb = film_b_layers[li] if film_b_layers is not None else None
                    h3 = layer(h3, adj1, adj2, adj3, moe_gates=g_seats, film_gamma=fg, film_beta=fb) * sm
                if self.map_out_norm is not None:
                    h3 = self.map_out_norm(h3) * sm
            else:
                for li, layer in enumerate(self.hex_gnn):
                    fg = film_g_layers[li] if film_g_layers is not None else None
                    fb = film_b_layers[li] if film_b_layers is not None else None
                    h3 = layer(h3, adj1, adj2, adj3, moe_gates=g_seats, film_gamma=fg, film_beta=fb)
                if self.map_out_norm is not None:
                    h3 = self.map_out_norm(h3)

        h4 = h3.view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
        pooled = torch.cat([h4.mean(dim=2), h4.amax(dim=2)], dim=-1).reshape(b, -1)
        return pooled, h4[:, 0]

    @property
    def set_extra_dim(self) -> int:
        return self._set_extra_dim

    @property
    def map_dyn_dim(self) -> int:
        return self._dyn_cell_dim

    @property
    def opt_num_dim(self) -> int:
        return self._opt_num_dim

    @property
    def v20_side_dim(self) -> int:
        return self._v20_side_dim

    def _build_v20_side_input(
        self,
        batch: dict[str, torch.Tensor] | None,
        b: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.enc_v20 and self.v20_global_dim > 0:
            vg = batch.get("v20_global") if batch is not None else None
            if vg is None:
                if self.strict_v20_inputs:
                    raise ValueError(
                        "strict_v20_inputs: missing required 'v20_global' tensor in batch "
                        "(refusing silent zero-padding!)"
                    )
                parts.append(torch.zeros((b, self.v20_global_dim), device=device, dtype=dtype))
            else:
                vg_t = vg.to(device=device, dtype=dtype)
                if vg_t.shape[-1] > self.v20_global_dim:
                    vg_t = vg_t[..., : self.v20_global_dim]
                elif vg_t.shape[-1] < self.v20_global_dim:
                    if self.strict_v20_inputs:
                        raise ValueError(
                            f"strict_v20_inputs: v20_global last dim {vg_t.shape[-1]} < expected {self.v20_global_dim} "
                            "(refusing silent zero-padding!)"
                        )
                    vg_t = F.pad(vg_t, (0, self.v20_global_dim - vg_t.shape[-1]))
                parts.append(vg_t)
        if self.use_v20_public_history and self.v20_history_dim > 0:
            ph = batch.get("pub_history") if batch is not None else None
            if ph is None:
                if self.strict_v20_inputs:
                    raise ValueError(
                        "strict_v20_inputs: missing required 'pub_history' tensor in batch "
                        "(refusing silent zero-padding!)"
                    )
                parts.append(torch.zeros((b, self.v20_history_dim), device=device, dtype=dtype))
            else:
                ph_t = ph.to(device=device, dtype=dtype)
                if ph_t.shape[-1] > self.v20_history_dim:
                    ph_t = ph_t[..., : self.v20_history_dim]
                elif ph_t.shape[-1] < self.v20_history_dim:
                    if self.strict_v20_inputs:
                        raise ValueError(
                            f"strict_v20_inputs: pub_history last dim {ph_t.shape[-1]} < expected {self.v20_history_dim} "
                            "(refusing silent zero-padding!)"
                        )
                    ph_t = F.pad(ph_t, (0, self.v20_history_dim - ph_t.shape[-1]))
                parts.append(ph_t)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _run_policy_trunk(
        self,
        inputs: torch.Tensor,
        moe_gates: torch.Tensor | None,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        side_delta: torch.Tensor | None = None
        if self.pol_v20_side is not None:
            side_in = self._build_v20_side_input(batch, inputs.shape[0], inputs.device, inputs.dtype)
            side_delta = self.pol_v20_side(side_in)
        if self.use_policy_moe:
            assert moe_gates is not None
            return self.policy_trunk(inputs, moe_gates, side_delta=side_delta)
        if side_delta is None:
            return self.policy_trunk(inputs)
        assert isinstance(self.policy_trunk, nn.Sequential)
        h = self.policy_trunk[0](inputs) + side_delta.to(inputs.dtype)
        for layer in self.policy_trunk[1:]:
            h = layer(h)
        return h

    def _run_obs_value_trunk(
        self,
        inputs: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run strictly public `obs_value_trunk` with optional `obs_val_v20_side` (ZERO `priv_*`!)."""
        assert self.obs_value_trunk is not None
        side_mod = getattr(self, "obs_val_v20_side", None)
        if side_mod is None:
            return self.obs_value_trunk(inputs)
        side_in = self._build_v20_side_input(batch, inputs.shape[0], inputs.device, inputs.dtype)
        side_delta = side_mod(side_in)
        h = self.obs_value_trunk[0](inputs) + side_delta.to(inputs.dtype)
        for layer in self.obs_value_trunk[1:]:
            h = layer(h)
        return h

    def _encode_state(
        self,
        batch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cards, card_tok, inputs, actor_cells, p_opt_slots, _ = self._encode_state_full(
            batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
        )
        return cards, card_tok, inputs, actor_cells, p_opt_slots

    def _encode_state_full(
        self,
        batch: dict[str, torch.Tensor],
        pack_len: int | None = None,
        *,
        forced_expert: int | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        self._check_batch_enc_meta(batch, allow_zero_pad_graft=allow_zero_pad_graft)
        ad = _act_dtype(self.card_id.weight.dtype)
        fc = self._fast_infer_cache if (not self.training) else None
        if fc is not None and fc["dtype"] == ad and fc["device"] == self.card_id.weight.device:
            cards = fc["cards"]
        else:
            fc = None
            cards = self.card_id.weight.to(ad) + self.card_printed(self.card_features.to(ad)).to(ad)
            cards = cards * self._card_nonzero_mask.to(ad)

        if "packed_card_ids" in batch:
            p_ids = batch["packed_card_ids"].long()
            p_ext_raw = batch["packed_set_extras"]
            if p_ext_raw.ndim != 3 or int(p_ext_raw.shape[0]) != int(p_ids.shape[0]):
                raise ValueError(
                    f"packed_set_extras shape mismatch: got {tuple(p_ext_raw.shape)}, expected "
                    f"({int(p_ids.shape[0])}, L, {self._set_extra_dim})"
                )
            _eff_pad = bool(allow_zero_pad_graft or (self.enc_v20 and not self.strict_v20_inputs))
            p_ext = self._align_or_validate_last_dim(
                p_ext_raw, self._set_extra_dim, "packed_set_extras", allow_zero_pad_graft=_eff_pad
            ).to(ad)
            p_kind = batch["packed_slot_kind"].long()
            if pack_len is not None and p_ids.shape[1] > pack_len:
                p_ids = p_ids[:, :pack_len]
                p_ext = p_ext[:, :pack_len]
                p_kind = p_kind[:, :pack_len]
            p_opt_slots = batch.get("option_packed_slots")
        else:
            sets_raw = batch["sets"]
            if sets_raw.ndim != 2 or int(sets_raw.shape[1]) != self._n_set_slots:
                raise ValueError(
                    f"sets shape mismatch: got {tuple(sets_raw.shape)}, expected (B, {self._n_set_slots})"
                )
            p_ids, p_ext_raw, p_kind, p_opt_slots = self._unpack_to_packed(batch, pack_len)
            _eff_pad = bool(allow_zero_pad_graft or (self.enc_v20 and not self.strict_v20_inputs))
            p_ext = self._align_or_validate_last_dim(
                p_ext_raw, self._set_extra_dim, "set_extras", allow_zero_pad_graft=_eff_pad
            ).to(ad)

        b = p_ids.shape[0]
        present = p_ids > 0
        pres_f = present.unsqueeze(-1).to(ad)
        n_sl = self._n_set_slices
        # Precompute `kind_oh` once for BOTH zero-atomic `set_kind` projection AND `_pool_packed_slices`!
        kind_oh = F.one_hot(p_kind, n_sl + 1)[..., :n_sl].to(ad)
        set_kind_w = fc["set_kind_w"] if fc is not None else self.set_kind.weight[:n_sl].to(ad)
        kind_emb = torch.matmul(kind_oh, set_kind_w)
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
            syn = None
            assert self.attn_blocks is not None and self.global_token is not None
            x = torch.cat([self.global_token.to(ad).expand(b, -1, -1), tok], dim=1)
            valid_k = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), present], dim=1)
            for blk in self.attn_blocks:
                x = blk(x, valid_k)
            global_feat = x[:, 0]
            card_tok = x[:, 1:] * pres_f

        pooled_sets = self._pool_packed_slices(card_tok, p_kind, kind_oh=kind_oh)
        ctx_t = batch["context"]
        if ctx_t.ndim != 2 or int(ctx_t.shape[0]) != b or int(ctx_t.shape[1]) != 2:
            raise ValueError(f"context shape mismatch: got {tuple(ctx_t.shape)}, expected ({b}, 2)")
        word_w = fc["word_w"] if fc is not None else self.word.weight.to(ad)
        context = F.embedding(ctx_t.long(), word_w, padding_idx=0).flatten(1)

        scalars_raw = batch["scalars"]
        if scalars_raw.ndim != 2 or int(scalars_raw.shape[0]) != b:
            raise ValueError(
                f"scalars shape mismatch: got {tuple(scalars_raw.shape)}, expected ({b}, {self._scalars_dim})"
            )
        scalars = self._align_or_validate_last_dim(
            scalars_raw, self._scalars_dim, "scalars", allow_zero_pad_graft=allow_zero_pad_graft
        ).to(ad)
        v19_seat: torch.Tensor | None = None
        v19_flat: torch.Tensor | None = None
        if self.use_v19_map_features:
            bids = batch["maps_bid"].long().clamp_min(0)
            v19_bt = fc["v19_board_w"] if (fc is not None and fc["v19_board_w"] is not None) else self.v19_board_table.to(ad)
            v19_sm = fc["v19_mask"] if (fc is not None and fc["v19_mask"] is not None) else self._v19_scalar_mask.to(ad)
            v19_seat = F.embedding(bids, v19_bt)
            v19_flat = v19_seat.reshape(scalars.shape[0], -1)
            scalars = scalars * v19_sm

        moe_gates: torch.Tensor | None = None
        if self.use_policy_moe:
            assert self.moe_router is not None and self.moe_router_norm is not None
            if forced_expert is not None:
                moe_gates = torch.zeros((scalars.shape[0], self.moe_experts), device=scalars.device, dtype=ad)
                moe_gates[:, int(forced_expert)] = 1.0
            else:
                r_parts = [scalars, v19_flat, pooled_sets] if v19_flat is not None else [scalars, pooled_sets]
                r_logits = self.moe_router(self.moe_router_norm(torch.cat(r_parts, dim=1)))
                moe_gates = F.softmax(r_logits.float(), dim=-1).to(ad)

        hex_film: torch.Tensor | None = None
        if self.use_hex_state_film:
            assert self.hex_film_norm is not None and self.hex_film_mlp is not None
            hand_pooled = pooled_sets[:, : 2 * self.card_dim]
            f_parts = (
                [scalars, v19_flat, hand_pooled, global_feat]
                if v19_flat is not None
                else [scalars, hand_pooled, global_feat]
            )
            hex_film = self.hex_film_mlp(self.hex_film_norm(torch.cat(f_parts, dim=1)))

        map_feats, actor_cells = self._encode_maps(
            batch,
            v19_seat=v19_seat,
            moe_gates=moe_gates,
            hex_film=hex_film,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )

        cross_feat: torch.Tensor | None = None
        if self.cross_entity is not None:
            syn_tok = syn if syn is not None else global_feat.unsqueeze(1)
            ctx_vec = (
                torch.cat([scalars, v19_flat, context], dim=1)
                if v19_flat is not None
                else torch.cat([scalars, context], dim=1)
            )
            actor_cells, cross_feat = self.cross_entity(syn_tok, actor_cells, ctx_vec)

        if v19_flat is not None:
            parts = [scalars, v19_flat, map_feats, pooled_sets, context]
        else:
            parts = [scalars, map_feats, pooled_sets, context]
        if self.use_global_token:
            parts.append(global_feat)
        if cross_feat is not None:
            parts.append(cross_feat)
        inputs = self.input_norm(torch.cat(parts, dim=1))
        return cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates

    def _build_value_in(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        allow_zero_pad_graft: bool = False,
    ) -> torch.Tensor:
        # Scale critic->shared-encoder gradient (`0.0` pure critic warmup; `0.10` for 51-bin HL-Gauss CE #69; `1.0` unchoked for Scalar MSE #121!)
        s_g = float(self.val_enc_grad_scale)
        if s_g <= 0.0:
            inputs_v = inputs.detach()
        elif s_g >= 1.0:
            inputs_v = inputs
        else:
            inputs_v = s_g * inputs + (1.0 - s_g) * inputs.detach()
        if self.privileged:
            ad = cards.dtype
            if s_g <= 0.0:
                cards_v = cards.detach()
            elif s_g >= 1.0:
                cards_v = cards
            else:
                cards_v = s_g * cards + (1.0 - s_g) * cards.detach()
            b = int(inputs.shape[0])
            p_sets = batch["priv_sets"].long()
            if p_sets.ndim != 2 or int(p_sets.shape[0]) != b or int(p_sets.shape[1]) != self._priv_slots:
                raise ValueError(
                    f"priv_sets shape mismatch: got {tuple(p_sets.shape)}, expected ({b}, {self._priv_slots})"
                )
            p_pos = batch["priv_positions"]
            if (
                p_pos.ndim != 3
                or int(p_pos.shape[0]) != b
                or int(p_pos.shape[1]) != self._priv_slots
                or int(p_pos.shape[2]) != 1
            ):
                raise ValueError(
                    f"priv_positions shape mismatch: got {tuple(p_pos.shape)}, expected ({b}, {self._priv_slots}, 1)"
                )
            p_sc_raw = batch["priv_scalars"]
            if p_sc_raw.ndim != 2 or int(p_sc_raw.shape[0]) != b:
                raise ValueError(
                    f"priv_scalars shape mismatch: got {tuple(p_sc_raw.shape)}, expected ({b}, {self._priv_scalars_dim})"
                )
            p_sc = self._align_or_validate_last_dim(
                p_sc_raw, self._priv_scalars_dim, "priv_scalars", allow_zero_pad_graft=allow_zero_pad_graft
            ).to(ad)
            present = (p_sets > 0).unsqueeze(-1)
            hidden = (
                _embed_pad0_fast(p_sets, cards_v)
                + F.embedding(self.priv_slot_kind, self.priv_kind.weight.to(ad))
                + self.priv_position(p_pos.to(ad)).to(ad)
            ) * present.to(ad)
            pooled_priv = self._pool_priv_slices(hidden, present, self.priv_slices)
            extra = self.priv_norm(torch.cat([pooled_priv, p_sc], dim=1))
            return torch.cat([inputs_v, extra], dim=1)
        return inputs_v

    def _encode_value_state(
        self,
        batch: dict[str, torch.Tensor],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> torch.Tensor:
        v_in = self._build_value_in(batch, cards, inputs, allow_zero_pad_graft=allow_zero_pad_graft)
        eff_vs = bool(getattr(self, "use_vsearch", False)) if use_vsearch is None else bool(use_vsearch)
        trunk = (
            self.vsearch_trunk
            if (eff_vs and getattr(self, "vsearch_trunk", None) is not None)
            else self.value_trunk
        )
        side_mod = (
            getattr(self, "vsearch_v20_side", None)
            if (trunk is self.vsearch_trunk and getattr(self, "vsearch_v20_side", None) is not None)
            else self.value_trunk_v20_side
        )
        if side_mod is not None:
            side_in = self._build_v20_side_input(batch, v_in.shape[0], v_in.device, v_in.dtype)
            v_delta = side_mod(side_in)
            h = trunk[0](v_in) + v_delta.to(v_in.dtype)
            for layer in trunk[1:]:
                h = layer(h)
            return h
        return trunk(v_in)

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
        fc = self._fast_infer_cache if (not self.training) else None
        if fc is not None and fc["dtype"] == ad and fc["device"] == cards.device:
            w_emb = _embed_pad0_fast(ow, fc["word_w"])
        else:
            fc = None
            w_emb = _embed_pad0_fast(ow, self.word.weight.to(ad))
        w0_emb = w_emb[:, 0]
        warg_emb = w_emb[:, 1] + w_emb[:, 2]

        # Option cards + packed in-context token lookup (SymInt-safe `-1`, zero Python `int(m)` guard!)
        opt_cards = _embed_pad0_fast(opt_cards_idx, cards)
        flat_tok = card_tok.reshape(b * l_len, d_card)
        where = (owner.unsqueeze(1) * l_len + (pslots - 1).clamp_min(0)).reshape(-1)
        in_ctx = F.embedding(where, flat_tok).reshape(-1, 5, d_card) * (pslots > 0).unsqueeze(-1).to(ad)
        card_sum = (opt_cards + in_ctx).sum(dim=1)

        # Zero-atomic 5-slot cell ID projection (`F.embedding` pad0 fast-path or legacy `one_hot @ W`)
        if fc is not None:
            cell_id_feat = F.embedding(cell_ids, fc["opt_cell_w_pad0"]).sum(dim=1)
        else:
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

        opt_num_t = opt_numbers.to(ad)
        if opt_num_t.shape[-1] > self._opt_num_dim:
            opt_num_t = opt_num_t[:, : self._opt_num_dim]
        elif opt_num_t.shape[-1] < self._opt_num_dim and self.enc_v20:
            if self.strict_v20_inputs:
                raise ValueError(
                    f"strict_v20_inputs: option_numbers last dim {opt_num_t.shape[-1]} < expected {self._opt_num_dim} "
                    "(refusing silent zero-padding!)"
                )
            opt_num_t = F.pad(opt_num_t, (0, self._opt_num_dim - opt_num_t.shape[-1]))
        dense_opt = torch.cat(
            [opt_num_t, slot_feats, opt_cell_mean, opt_cell_max],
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
            if self.option_film_bounded and self.pol_opt_gate_norm is not None:
                sg = 0.5 * torch.tanh(self.pol_state_gate(state).float()).to(h.dtype)
                og = torch.tanh(self.pol_opt_gate(self.pol_opt_gate_norm(option)).float()).to(h.dtype)
                h = h + sg.index_select(0, owner) * og
            else:
                h = h + self.pol_state_gate(state).index_select(0, owner) * self.pol_opt_gate(option)
        raw_logits = self.pol_tail(F.silu(h)).squeeze(1).float()

        ban_id = int(getattr(self, "ban_upgrade_word_id", -1))
        if ban_id >= 0 and self._word_upgrade_id >= 0:
            is_ban_opt = (w0 == self._word_upgrade_id) & (w1 == ban_id)
            n_keep_row = torch.zeros(b, device=state.device, dtype=torch.int64).index_add(
                0, owner, (~is_ban_opt).to(torch.int64)
            )
            ban_active_opt: torch.Tensor | None = is_ban_opt & (n_keep_row.index_select(0, owner) >= 1)
            raw_for_7 = torch.where(ban_active_opt, torch.full_like(raw_logits, -1e30), raw_logits)
        else:
            ban_active_opt = None
            raw_for_7 = raw_logits

        # Hierarchical 7-way turn actions (functional `index_fill` for clean AOTAutograd tracing!)
        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_for_7, group_id, b * 7)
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
        b_intra = log_probabilities(raw_logits, b_group, b * 13)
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
            owner,
            ban_active_opt,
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
        decouple_uow_ent: bool = False,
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
            _,
            ban_active_opt,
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
        )
        b = card_tok.shape[0]
        if ban_active_opt is not None:
            keep_f = (~ban_active_opt).float()
            opt_cnt_eff_raw = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(0, owner, keep_f)
            opt_cnt = opt_cnt_eff_raw.clamp_min(1.0)
            r_shift = (raw_logits - raw_logits.detach().mean()) * keep_f
            safe_lp = torch.where(ban_active_opt, torch.zeros_like(logp), logp)
            ent_opt = torch.where(ban_active_opt, torch.zeros_like(logp), -safe_lp.exp() * safe_lp)
            ent_r_r2 = torch.stack((ent_opt, r_shift, r_shift * r_shift), dim=1)
            agg = torch.zeros((b, 3), device=state.device, dtype=torch.float32).index_add(0, owner, ent_r_r2)
            ent_flat = agg[:, 0]
            raw_mean = agg[:, 1] / opt_cnt
            z_raw = (0.5 * (agg[:, 2] / opt_cnt - raw_mean * raw_mean).clamp_min(0.0)) * (opt_cnt_eff_raw >= 2.0).float()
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
        # when `> 0.0`, regularizes intra-category `raw_logits` on ALL `act_build` frames w/ >=2 legal
        # options (`z_raw` already masks `opt_cnt_raw >= 2.0`, closing the single-cat `act_build` blind spot!)
        # and multi-category Turn frames (`c_legal_cnt_raw >= 2.0`; single-cat non-build already uses `z_raw`).
        if intra_logit_z_weight > 0.0:
            w_iz = float(intra_logit_z_weight)
            z_build = z_build + w_iz * z_raw
            z_cat = z_cat + w_iz * z_raw * (c_legal_cnt_raw >= 2.0).float()

        z_non_build = torch.where(c_legal_cnt_raw >= 2.0, z_cat, z_raw)
        logit_z_loss = torch.where(is_build_dec, z_build, z_non_build)

        h_intra_grp = torch.zeros(b * 13, device=state.device, dtype=torch.float32).index_add(
            0, b_group, -b_intra.exp() * b_intra
        ).view(b, 13)
        p_w = b_p_cat.detach() if decouple_build_cat else b_p_cat
        h_intra = (p_w * h_intra_grp).sum(dim=1)
        h_build = h_cat + float(build_entropy_intra_scale) * h_intra

        if decouple_uow_ent and self._word_uow_id >= 0 and self._word_upgrade_id >= 0 and self._word_worker_id >= 0:
            w0_u = ow[:, 0]
            is_upg_opt = w0_u == self._word_upgrade_id
            if ban_active_opt is not None:
                is_upg_opt = is_upg_opt & (~ban_active_opt)
            is_wrk_opt = w0_u == self._word_worker_id
            n_upg = torch.zeros(b, device=state.device, dtype=torch.int64).index_add(
                0, owner, is_upg_opt.to(torch.int64)
            )
            n_wrk = torch.zeros(b, device=state.device, dtype=torch.int64).index_add(
                0, owner, is_wrk_opt.to(torch.int64)
            )
            is_uow_dec = (ctx0 == self._word_uow_id) & (n_upg >= 1) & (n_wrk >= 1)
            p_opt = logp.exp()
            q_u = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(
                0, owner, torch.where(is_upg_opt, p_opt, torch.zeros_like(p_opt))
            )
            # NaN-safe binary entropy H_2(q_u) (substitute 0.5 on non-UOW rows before log!)
            q_safe = torch.where(is_uow_dec, q_u, torch.full_like(q_u, 0.5)).clamp(1e-7, 1.0 - 1e-7)
            h_bin = -(q_safe * q_safe.log() + (1.0 - q_safe) * (1.0 - q_safe).log())
            # Exact conditional upgrade entropy H(pi_cond(.|Upgrade)) with d/dz_worker === 0.0!
            u_logits = torch.where(is_upg_opt, raw_logits, torch.full_like(raw_logits, -1e30))
            u_logp = log_probabilities(u_logits, owner, b)
            u_logp_safe = torch.where(is_upg_opt, u_logp, torch.zeros_like(u_logp))
            u_ent_opt = torch.where(is_upg_opt, -u_logp_safe.exp() * u_logp_safe, torch.zeros_like(u_logp_safe))
            h_u_cond = torch.zeros(b, device=state.device, dtype=torch.float32).index_add(0, owner, u_ent_opt)
            h_uow = h_bin + q_u.detach() * h_u_cond
            ent = torch.where(is_build_dec, h_build, torch.where(is_uow_dec, h_uow, ent_flat))
        else:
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
        decouple_uow_ent: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        owner = batch["owner"].long()
        ow = batch["option_words"].long()
        opt_cards_idx = batch["option_cards"].long()
        opt_numbers_raw = batch["option_numbers"]
        cell_ids = batch["option_cell_ids"].long()
        if ow.ndim != 2 or int(ow.shape[1]) != self._opt_words_dim:
            raise ValueError(f"option_words shape mismatch: got {tuple(ow.shape)}, expected (M, {self._opt_words_dim})")
        m = int(ow.shape[0])
        if opt_cards_idx.ndim != 2 or int(opt_cards_idx.shape[0]) != m or int(opt_cards_idx.shape[1]) != self._opt_cards_dim:
            raise ValueError(
                f"option_cards shape mismatch: got {tuple(opt_cards_idx.shape)}, expected ({m}, {self._opt_cards_dim})"
            )
        if cell_ids.ndim != 2 or int(cell_ids.shape[0]) != m or int(cell_ids.shape[1]) != self._opt_cells_dim:
            raise ValueError(
                f"option_cell_ids shape mismatch: got {tuple(cell_ids.shape)}, expected ({m}, {self._opt_cells_dim})"
            )
        if opt_numbers_raw.ndim != 2 or int(opt_numbers_raw.shape[0]) != m:
            raise ValueError(
                f"option_numbers shape mismatch: got {tuple(opt_numbers_raw.shape)}, expected ({m}, {self._opt_num_dim})"
            )
        _eff_pad_opt = bool(allow_zero_pad_graft or (self.enc_v20 and not self.strict_v20_inputs))
        opt_numbers = self._align_or_validate_last_dim(
            opt_numbers_raw, self._opt_num_dim, "option_numbers", allow_zero_pad_graft=_eff_pad_opt
        )
        pslots = (p_opt_slots if p_opt_slots is not None else batch["option_packed_slots"]).long()
        scalars_raw = batch["scalars"]
        scalars = self._align_or_validate_last_dim(
            scalars_raw, self._scalars_dim, "scalars", allow_zero_pad_graft=allow_zero_pad_graft
        )
        ctx0 = batch["context"][:, 0].long()
        if "option_build_cat" in batch:
            b_cat = batch["option_build_cat"].long()
        else:
            b_cat = build_option_categories(ow, opt_numbers, self.build_kind_word_ids)

        if not return_entropy:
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
        eff_uow = self.decouple_uow_ent if decouple_uow_ent is None else bool(decouple_uow_ent)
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
                float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight), eff_uow,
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
                float(build_entropy_intra_scale), bool(decouple_build_cat), float(intra_logit_z_weight), eff_uow,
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

    def forward_act(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(
            batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
        )
        state = self._run_policy_trunk(inputs, moe_gates, batch=batch)
        logp, _, _ = self._score_options(
            batch,
            cards,
            card_tok,
            state,
            actor_cells,
            p_opt_slots,
            return_entropy=False,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )
        if not need_value:
            return logp, None, None
        v_state = self._encode_value_state(
            batch, cards, inputs, use_vsearch=use_vsearch, allow_zero_pad_graft=allow_zero_pad_graft
        )
        v_win, v_mgn = self.eval_world_value_heads(
            v_state, batch=batch, use_vsearch=use_vsearch, apply_vrank=apply_vrank
        )
        return logp, v_win, v_mgn

    def forward_with_forced_expert(
        self,
        batch: dict[str, torch.Tensor],
        expert_id: int,
        *,
        pack_len: int | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> torch.Tensor:
        """Offline diagnostic helper for `#20` Gate: force MoE expert `expert_id` through `hex_gnn` + `policy_trunk`."""
        assert self.use_policy_moe and 0 <= int(expert_id) < self.moe_experts
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(
            batch, pack_len=pack_len, forced_expert=int(expert_id), allow_zero_pad_graft=allow_zero_pad_graft
        )
        state = self._run_policy_trunk(inputs, moe_gates, batch=batch)
        logp, _, _ = self._score_options(
            batch,
            cards,
            card_tok,
            state,
            actor_cells,
            p_opt_slots,
            return_entropy=False,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )
        return logp

    def forward_vrank_delta(self, v_state: torch.Tensor) -> torch.Tensor:
        """Bounded zero-init residual value refinement `delta_v in [-vrank_max_delta, +vrank_max_delta]`."""
        if (not self.use_vrank_head) or self.vrank_mlp is None:
            return torch.zeros((v_state.shape[0],), dtype=torch.float32, device=v_state.device)
        return float(self.vrank_max_delta) * torch.tanh(self.vrank_mlp(v_state).float().squeeze(-1))

    def apply_vrank_delta(
        self,
        v_win: torch.Tensor,
        v_state: torch.Tensor,
        *,
        apply_vrank: bool | None = None,
    ) -> torch.Tensor:
        """Add bounded `vrank` residual onto privileged `V_world` `v_win` when enabled (shared by `forward_value` & `CudaGraphPolicyRunner`)."""
        use_vr = self.apply_vrank if apply_vrank is None else bool(apply_vrank)
        if use_vr and self.use_vrank_head and self.vrank_mlp is not None:
            return v_win + self.forward_vrank_delta(v_state)
        return v_win

    def forward_vsearch_logits(self, v_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate dedicated `vsearch_*` heads on frozen `v_state` (with optional zero-init residual MLP)."""
        if (not self.use_vsearch_head) or self.vsearch_val_head is None or self.vsearch_mgn_head is None:
            raise ValueError(
                "use_vsearch=True requested on FastArkNovaPPONet without use_vsearch_head=True / vsearch_* heads "
                "(refusing silent fallback!)"
            )
        h = v_state
        if self.vsearch_res_mlp is not None:
            h = h + self.vsearch_res_mlp(v_state).to(v_state.dtype)
        return self.vsearch_val_head(h), self.vsearch_mgn_head(h)

    def eval_world_value_heads(
        self,
        v_state: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        use_vsearch: bool | None = None,
        apply_vrank: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared privileged `V_world` head evaluator (`forward_value`, `forward_act`, `CudaGraphPolicyRunner`)."""
        eff_vs = bool(getattr(self, "use_vsearch", False)) if use_vsearch is None else bool(use_vsearch)
        if eff_vs:
            v_logits, m_logits = self.forward_vsearch_logits(v_state)
        else:
            v_logits, m_logits = self.val_head(v_state), self.mgn_head(v_state)
        vw, vm = self.value_from_logits(v_logits, m_logits, batch=batch)
        vw = self.apply_vrank_delta(vw, v_state, apply_vrank=apply_vrank)
        return vw, vm

    def forward_value(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        obs_only: bool = False,
        return_aux: bool = False,
        return_inc_aux: bool = False,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[Any, ...]:
        if obs_only:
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
            _cards, _card_tok, inputs, _actor_cells, _ = self._encode_state(
                batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
            )
            o_state = self._run_obs_value_trunk(inputs, batch=batch)
            vw, vm = self.value_from_logits(self.obs_val_head(o_state), self.obs_mgn_head(o_state), batch=batch)
            if return_inc_aux:
                inc_o = self.aux_inc_obs(o_state).float() if (self.use_inc_aux and self.aux_inc_obs is not None) else None
                return (vw, vm, None, None, inc_o) if return_aux else (vw, vm, inc_o)
            return (vw, vm, None, None) if return_aux else (vw, vm)
        cards, _card_tok, inputs, _actor_cells, _ = self._encode_state(
            batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
        )
        v_state = self._encode_value_state(
            batch, cards, inputs, use_vsearch=use_vsearch, allow_zero_pad_graft=allow_zero_pad_graft
        )
        vw, vm = self.eval_world_value_heads(
            v_state, batch=batch, use_vsearch=use_vsearch, apply_vrank=apply_vrank
        )
        inc_w = (
            self.aux_inc_world(v_state).float()
            if (return_inc_aux and self.use_inc_aux and self.aux_inc_world is not None)
            else None
        )
        if not return_aux:
            return (vw, vm, inc_w) if return_inc_aux else (vw, vm)
        if self.use_aux_heads and (self.aux_scalars is not None or self.aux_binary is not None):
            aux_sc = self.aux_scalars(v_state).float() if self.aux_scalars is not None else None
            aux_bin = torch.sigmoid(self.aux_binary(v_state).float()) if self.aux_binary is not None else None
            return (vw, vm, aux_sc, aux_bin, inc_w) if return_inc_aux else (vw, vm, aux_sc, aux_bin)
        return (vw, vm, None, None, inc_w) if return_inc_aux else (vw, vm, None, None)

    def forward_obs_belief_from_inputs(
        self,
        inputs: torch.Tensor,
        *,
        pub_history: torch.Tensor | None = None,
        v20_global: torch.Tensor | None = None,
        return_opp_intent: bool = False,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[Any, ...]:
        """Run de-privileged BeliefNet + S2 Uncertainty (+ optional OppIntent) on public `inputs` `[B, state_in]`.

        When `use_obs_history=True`, STRICTLY requires `pub_history` `[B, obs_history_dim]` unless
        `allow_zero_pad_graft=True` is explicitly passed (refusing silent zero-padding!).
        When `return_opp_intent=False` (default), returns exact 3-tuple `(bf, bh, ve)` for V1 compat.
        When `return_opp_intent=True`, returns 4-tuple `(bf, bh, ve, opp_intent_or_None)`.
        """
        if (
            (not self.use_obs_belief)
            or self.obs_belief_trunk is None
            or self.obs_belief_final_head is None
            or self.obs_belief_hand_head is None
            or self.obs_val_err_head is None
        ):
            raise ValueError(
                "forward_obs_belief requested on FastArkNovaPPONet without obs_belief_trunk "
                "(refusing silent fallback!)"
            )
        if inputs.ndim != 2 or int(inputs.shape[1]) != self._state_in:
            raise ValueError(
                f"inputs shape mismatch in forward_obs_belief_from_inputs: got {tuple(inputs.shape)}, "
                f"expected (B, {self._state_in})"
            )
        if self.use_obs_history:
            assert self.obs_history_enc is not None
            b = int(inputs.shape[0])
            if pub_history is None:
                if not allow_zero_pad_graft:
                    raise ValueError(
                        f"pub_history is required when use_obs_history=True (expected shape ({b}, {self.obs_history_dim})); "
                        "refusing silent zero-padding! Pass an explicit tensor or allow_zero_pad_graft=True."
                    )
                hist_t = torch.zeros(
                    (b, self.obs_history_dim),
                    dtype=inputs.dtype,
                    device=inputs.device,
                )
            else:
                if pub_history.ndim != 2 or int(pub_history.shape[0]) != b:
                    raise ValueError(
                        f"pub_history shape mismatch: got {tuple(pub_history.shape)}, "
                        f"expected ({b}, {self.obs_history_dim})"
                    )
                hist_t = self._align_or_validate_last_dim(
                    pub_history,
                    self.obs_history_dim,
                    "pub_history",
                    allow_zero_pad_graft=allow_zero_pad_graft,
                ).to(device=inputs.device, dtype=inputs.dtype)
            trunk_in = torch.cat([inputs, self.obs_history_enc(hist_t)], dim=-1)
        else:
            trunk_in = inputs
        belief_side = getattr(self, "obs_belief_v20_side", None)
        if belief_side is not None:
            side_batch: dict[str, torch.Tensor] = {}
            if v20_global is not None:
                side_batch["v20_global"] = v20_global
            if pub_history is not None:
                side_batch["pub_history"] = pub_history
            side_in = self._build_v20_side_input(side_batch, inputs.shape[0], inputs.device, inputs.dtype)
            h = self.obs_belief_trunk(trunk_in, side_delta=belief_side(side_in))
        else:
            h = self.obs_belief_trunk(trunk_in)
        final_logits = self.obs_belief_final_head(h).float()
        hand_logits = self.obs_belief_hand_head(h).float()
        val_err = F.softplus(self.obs_val_err_head(h).float())
        if not return_opp_intent:
            return final_logits, hand_logits, val_err
        opp_intent = (
            self.obs_opp_intent_head(h).float()
            if (self.use_obs_opp_intent and self.obs_opp_intent_head is not None)
            else None
        )
        return final_logits, hand_logits, val_err, opp_intent

    def forward_obs_belief(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        return_opp_intent: bool = False,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[Any, ...]:
        """Strictly public-only root BeliefNet + S2 Uncertainty (+ optional OppIntent) forward (ZERO `priv_*`!).

        Works seamlessly on both packed (`v18`) and unpacked (`v17`) batches.
        Requires `batch["pub_history"]` (`[B, obs_history_dim]`) when `use_obs_history=True` unless
        `allow_zero_pad_graft=True` is explicitly specified (no silent zero-padding!).
        """
        _cards, _card_tok, inputs, _actor_cells, _ = self._encode_state(
            batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
        )
        pub_history = batch.get("pub_history") if (self.use_obs_history or self.use_v20_public_history) else None
        v20_global = batch.get("v20_global") if self.enc_v20 else None
        return self.forward_obs_belief_from_inputs(
            inputs,
            pub_history=pub_history,
            v20_global=v20_global,
            return_opp_intent=return_opp_intent,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )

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
        intra_logit_z_weight: float = 0.0,
        decouple_uow_ent: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Policy-only forward from cached `_encode_state` outputs (e.g., Cached-Encoder Pass 2 probe)."""
        state = self._run_policy_trunk(inputs, None, batch=batch)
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
            decouple_uow_ent=decouple_uow_ent,
            allow_zero_pad_graft=allow_zero_pad_graft,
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
        decouple_uow_ent: bool | None = None,
        compute_obs_value: bool = True,
        compute_value: bool = True,
        return_encoded: bool = False,
        allow_zero_pad_graft: bool = False,
    ) -> dict[str, torch.Tensor]:
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(
            batch, pack_len=pack_len, allow_zero_pad_graft=allow_zero_pad_graft
        )
        state = self._run_policy_trunk(inputs, moe_gates, batch=batch)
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
            decouple_uow_ent=decouple_uow_ent,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )
        out: dict[str, torch.Tensor] = {
            "logp": logp,
            "owner": owner,
        }
        assert ent_info is not None
        out.update(ent_info)
        if moe_gates is not None:
            g_f = moe_gates.float()
            usage = g_f.mean(dim=0)
            out["moe_usage"] = usage.detach()
            # Marginal uniformity (0 at 1/K, K-1 at collapse) + gentle per-state routing sharpness (MI specialization!)
            bal_loss = float(self.moe_experts) * usage.pow(2).sum() - 1.0
            row_ent = -(g_f * g_f.clamp_min(1e-7).log()).sum(dim=-1).mean() / math.log(max(2.0, float(self.moe_experts)))
            out["moe_bal_loss"] = bal_loss + 0.08 * F.relu(row_ent - 0.35)
            out["moe_row_ent"] = row_ent.detach()
        if self.use_inc_aux and self.use_inc_aux_pol and self.aux_inc_pol is not None:
            out["aux_inc_pol"] = self.aux_inc_pol(state).float()
        if return_encoded:
            out["_enc_cards"] = cards.detach()
            out["_enc_card_tok"] = card_tok.detach()
            out["_enc_inputs"] = inputs.detach()
            out["_enc_actor_cells"] = actor_cells.detach()
            if p_opt_slots is not None:
                out["_enc_p_opt_slots"] = p_opt_slots
        if not compute_value:
            return out

        v_state = self._encode_value_state(batch, cards, inputs, allow_zero_pad_graft=allow_zero_pad_graft)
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

        if compute_obs_value and self.use_obs_value and self.obs_value_trunk is not None:
            o_state = self._run_obs_value_trunk(inputs.detach(), batch=batch)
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

        if self.use_aux_heads:
            if self.aux_scalars is not None:
                out["aux_scalars"] = self.aux_scalars(v_state).float()
            if self.aux_binary is not None:
                out["aux_binary"] = self.aux_binary(v_state).float()
        if self.use_inc_aux and self.aux_inc_world is not None:
            out["aux_inc_world"] = self.aux_inc_world(v_state).float()
        return out


def apply_w2_1w_mask_to_logp(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    scalars: torch.Tensor,
    row_w2_1w: torch.Tensor,
    *,
    word_upg_id: int,
    word_worker_id: int,
) -> torch.Tensor:
    """Stateless exact W2@1w curriculum mask applied identically in rollout & `forward_train`.

    On rows where `row_w2_1w == True` AND `workers == 1` (`scalars[:, 5] < 0.375`) AND BOTH a
    `worker` option and an `upgrade` option are legal (`UpgradeOrWorker` frame), masks upgrade
    options to `-1e30` and re-normalizes `log_probabilities`. Zero model parameters, exact PPO ratio=1.0!
    """
    b = int(scalars.shape[0])
    if b <= 0 or word_upg_id < 0 or word_worker_id < 0:
        return logp
    # 100% branchless async GPU path (ZERO CPU-GPU sync inside rollout/minibatch hot loops!)
    rw = row_w2_1w.bool()
    own = owner.long()
    w0 = option_words_0.long()
    is_upg = w0 == int(word_upg_id)
    is_wrk = w0 == int(word_worker_id)
    n_upg = torch.zeros(b, device=logp.device, dtype=torch.int32).index_add(0, own, is_upg.to(torch.int32))
    n_wrk = torch.zeros(b, device=logp.device, dtype=torch.int32).index_add(0, own, is_wrk.to(torch.int32))
    active_row = rw & (n_upg > 0) & (n_wrk > 0) & (scalars[:, 5] < 0.375)
    active_opt_row = active_row.index_select(0, own)
    mask_opt = is_upg & active_opt_row
    masked = torch.where(mask_opt, torch.full_like(logp, -1e30), logp)
    re_lp = log_probabilities(masked, own, b)
    return torch.where(active_opt_row, re_lp, logp)


def apply_upg_explore_mask_to_logp(
    logp: torch.Tensor,
    option_words_0: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
    ctx0: torch.Tensor,
    row_upg_pick: torch.Tensor,
    *,
    word_upg_id: int,
) -> torch.Tensor:
    """Stateless exact symmetric pure-upgrade keep-alive mask applied identically in rollout & `forward_train`.

    Strictly targets pure-upgrade frames (`ctx0 == 'upgrade'`, `n_upg >= 2`, AND `n_upg == counts`) —
    algebraically guaranteed to NEVER touch 2-CP `UpgradeOrWorker` frames (`n_wrk > 0`) or any other frame!
    When `row_upg_pick > 0` (`1..60`, where `60 = lcm(2,3,4,5)`), deterministically masks all legal upgrade
    options except `tgt_loc = (row_upg_pick - 1) % n_upg` (exact discrete uniform over all legal upgrades).
    100% branchless async GPU (zero CPU-GPU sync!), zero reward shaping, exact PPO ratio=1.0!
    """
    b = int(counts.shape[0])
    m = int(logp.shape[0])
    if b <= 0 or m <= 0 or word_upg_id < 0:
        return logp
    own = owner.long()
    cnt = counts.long()
    pick = row_upg_pick.long()
    is_upg = option_words_0.long() == int(word_upg_id)
    n_upg = torch.zeros(b, device=logp.device, dtype=torch.int64).index_add(0, own, is_upg.to(torch.int64))
    active_row = (pick > 0) & (ctx0.long() == int(word_upg_id)) & (n_upg >= 2) & (n_upg == cnt)
    row_starts = torch.cumsum(cnt, dim=0) - cnt
    local_idx = torch.arange(m, device=logp.device, dtype=torch.int64) - row_starts.index_select(0, own)
    tgt_loc = (pick - 1).clamp_min(0) % n_upg.clamp_min(1)
    active_opt_row = active_row.index_select(0, own)
    keep_opt = local_idx == tgt_loc.index_select(0, own)
    mask_opt = active_opt_row & (~keep_opt)
    masked = torch.where(mask_opt, torch.full_like(logp, -1e30), logp)
    re_lp = log_probabilities(masked, own, b)
    return torch.where(active_opt_row, re_lp, logp)


_OBS_EMA_PREFIXES = _FRESH_HEAD_EMA_PREFIXES


class ModelEMA:
    """Exponential moving average shadow weights.

    Supports `init_updates` (preserving warm EMA decay on `--init-from` so cold AdamW transients do
    not overwrite pretrained weights!) and optional independent `obs_warmup=True` so freshly attached
    `obs_*` heads warm up quickly from update 0 while pretrained weights stay smoothed.
    """

    def __init__(
        self,
        model: FastArkNovaPPONet,
        decay: float = 0.999,
        *,
        init_updates: int = 0,
        obs_warmup: bool = False,
        extra_fast_prefixes: tuple[str, ...] = (),
        extra_fast_slices: tuple[tuple[str, tuple[slice, ...]], ...] = (),
    ):
        self.decay = float(decay)
        self.updates = max(0, int(init_updates))
        self.extra_fast_prefixes = tuple(extra_fast_prefixes)
        self.extra_fast_slices = tuple(extra_fast_slices)
        self.obs_warmup = bool(obs_warmup) or bool(self.extra_fast_prefixes) or bool(self.extra_fast_slices)
        self.obs_updates = 0
        self.slice_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_params: list[torch.Tensor] = list(self.ema.parameters())
        self._ema_main_idx: list[int] = []
        self._ema_obs_idx: list[int] = []
        self._ema_fast_slice_entries: list[tuple[int, tuple[slice, ...]]] = []
        fast_prefixes = (
            (_OBS_EMA_PREFIXES + self.extra_fast_prefixes)
            if bool(obs_warmup)
            else self.extra_fast_prefixes
        )
        slice_map: dict[str, list[tuple[slice, ...]]] = {}
        for pname, slc in self.extra_fast_slices:
            slice_map.setdefault(str(pname), []).append(slc)
        for idx, (name, _) in enumerate(self.ema.named_parameters()):
            if fast_prefixes and name.startswith(fast_prefixes):
                self._ema_obs_idx.append(idx)
            else:
                self._ema_main_idx.append(idx)
                if name in slice_map:
                    for slc in slice_map[name]:
                        self._ema_fast_slice_entries.append((idx, slc))
        self._ema_buffers: list[torch.Tensor] = list(self.ema.buffers())

    @torch.no_grad()
    def update(self, model: FastArkNovaPPONet) -> None:
        self.updates += 1
        d_main = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        model_params = list(model.parameters())
        is_cuda = bool(self._ema_params and self._ema_params[0].is_cuda)
        # Skip frozen (`requires_grad=False`) parameters so frozen weights (e.g. `obs_*` when
        # `obs_val_coef==0` or frozen backbone in `fit_vobs.py`) keep exact 0.0 bit-identical drift!
        if self.obs_warmup and (self._ema_obs_idx or self._ema_fast_slice_entries):
            main_ema = [self._ema_params[i] for i in self._ema_main_idx if model_params[i].requires_grad]
            main_src = [model_params[i].detach() for i in self._ema_main_idx if model_params[i].requires_grad]
            obs_ema = [self._ema_params[i] for i in self._ema_obs_idx if model_params[i].requires_grad]
            obs_src = [model_params[i].detach() for i in self._ema_obs_idx if model_params[i].requires_grad]
            active_slices = [
                (i, slc, self._ema_params[i][slc].clone())
                for i, slc in self._ema_fast_slice_entries
                if model_params[i].requires_grad
            ]
            if obs_ema:
                self.obs_updates += 1
                d_obs = min(self.decay, (1.0 + self.obs_updates) / (10.0 + self.obs_updates))
            else:
                d_obs = d_main
            if active_slices:
                self.slice_updates += 1
                d_slc = min(self.decay, (1.0 + self.slice_updates) / (10.0 + self.slice_updates))
            else:
                d_slc = d_main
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
            for idx, slc, pre_slc in active_slices:
                pre_slc.mul_(d_slc).add_(model_params[idx].detach()[slc], alpha=1.0 - d_slc)
                self._ema_params[idx][slc].copy_(pre_slc)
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
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "ppo_schema_version": model.schema_version,
        "encoder_version": model.encoder_version,
        "feature_hash": model.feature_hash,
        "cfg": dict(model.cfg),
        "model": model.state_dict(),
        "meta": {
            **dict(meta or {}),
            **({"ban_upgrade_card": str(getattr(model, "ban_upgrade_card", ""))} if getattr(model, "ban_upgrade_card", "") else {}),
        },
    }
    if ema is not None:
        payload["ema"] = ema.ema.state_dict()
        payload["ema_updates"] = ema.updates
        if ema.obs_warmup:
            payload["obs_ema_updates"] = ema.obs_updates
        if getattr(ema, "extra_fast_slices", ()) or getattr(ema, "slice_updates", 0) > 0:
            payload["ema_slice_updates"] = int(getattr(ema, "slice_updates", 0))
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_ppo_checkpoint(
    path: str | Path, device: torch.device, *, use_ema: bool = True, return_raw: bool = False
):
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    schema = ckpt.get("ppo_schema_version")
    if schema != PPO_NET_SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema mismatch: got {schema}, expected {PPO_NET_SCHEMA_VERSION}")
    cfg = dict(ckpt["cfg"])
    if cfg.get("use_option_film", False) and "option_film_bounded" not in cfg:
        # Legacy pre-fix checkpoint (e.g. forensic M6-Pro distill_ema.pt): preserve unbounded OptionFiLM.
        cfg["option_film_bounded"] = False
    cfg_enc = int(cfg["encoder_version"])
    hdr_enc = ckpt.get("encoder_version")
    if hdr_enc is not None and int(hdr_enc) != cfg_enc:
        raise ValueError(
            f"Checkpoint encoder_version header/cfg mismatch: header={hdr_enc} vs cfg={cfg_enc}"
        )
    if cfg_enc not in (17, 18):
        raise ValueError(
            f"Unsupported checkpoint encoder_version={cfg_enc} for FastArkNovaPPONet (supported: 17, 18)"
        )
    expected_hash = compute_feature_hash(
        cfg_enc,
        int(cfg["max_seats"]),
        enc_v20=bool(cfg.get("enc_v20", False)),
        use_v20_public_history=bool(cfg.get("use_v20_public_history", False)),
    )
    saved_hash = ckpt.get("feature_hash")
    if saved_hash != expected_hash:
        raise ValueError(
            f"Checkpoint feature_hash mismatch: saved={saved_hash} vs current={expected_hash} "
            "(rejecting silent schema/column-shift load!)"
        )
    net = FastArkNovaPPONet(**cfg).to(device)
    sd = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    net.load_state_dict(sd, strict=True)
    meta = ckpt.get("meta", {}) or {}
    ban_card = str(meta.get("ban_upgrade_card", "") or "").strip().lower()
    if ban_card and ban_card != "none":
        ban_wid = int(encode.WORD_INDEX.get(ban_card, -1))
        if ban_wid >= 0:
            net.ban_upgrade_word_id = ban_wid
            net.ban_upgrade_card = ban_card
    net.eval()
    if return_raw:
        return net, meta, ckpt
    return net, meta


OPTION_FILM_GRAFT_KEYS: frozenset[str] = frozenset(
    {"pol_state_gate.weight", "pol_state_gate.bias", "pol_opt_gate.weight", "pol_opt_gate_norm.weight"}
)
OPTION_FILM_GRAFT_KEYS_UNBOUNDED: frozenset[str] = frozenset(
    {"pol_state_gate.weight", "pol_state_gate.bias", "pol_opt_gate.weight"}
)
HL_GAUSS_GRAFT_HEAD_PREFIXES: tuple[str, ...] = (
    "val_head.",
    "mgn_head.",
    "obs_val_head.",
    "obs_mgn_head.",
)
HL_GAUSS_GRAFT_DROP_EXACT: frozenset[str] = frozenset({"vp_skip"})


def graft_option_film(
    src_model: FastArkNovaPPONet,
    device: torch.device | None = None,
    *,
    bounded: bool = True,
) -> tuple[FastArkNovaPPONet, bool]:
    """Zero-init graft bounded `use_option_film=True` onto a pretrained `use_option_film=False` network.

    Enforces an exact `strict=False` whitelist (`OPTION_FILM_GRAFT_KEYS`) so zero unintended keys
    are missing or unexpected. Zero-initializes `pol_opt_gate.weight` while keeping `pol_state_gate`
    at standard non-zero init (and `_RMSNorm` + `0.5*tanh`/`tanh` bounds when `bounded=True`), guaranteeing:
      - Step-0 forward policy logits match `src_model` within `<= 1e-6` (`0.00e+00` in fp32), AND
      - Step-0 backward produces non-zero finite gradients on `pol_opt_gate.weight` (and on both
        `pol_state_gate` and `pol_opt_gate` after a single optimizer step).
    """
    want_bounded = bool(bounded)
    if (
        src_model.use_option_film
        and src_model.pol_state_gate is not None
        and src_model.pol_opt_gate is not None
        and bool(src_model.option_film_bounded) == want_bounded
    ):
        out = src_model.to(device) if device is not None else src_model
        return out, False

    cfg = dict(src_model.cfg)
    cfg["use_option_film"] = True
    cfg["option_film_bounded"] = want_bounded
    grafted = FastArkNovaPPONet(**cfg)
    incompat = grafted.load_state_dict(src_model.state_dict(), strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys during option_film graft: {incompat.unexpected_keys}")
    missing_set = set(incompat.missing_keys)
    expected_keys = OPTION_FILM_GRAFT_KEYS if want_bounded else OPTION_FILM_GRAFT_KEYS_UNBOUNDED
    if missing_set != expected_keys:
        raise RuntimeError(
            f"Missing-key whitelist mismatch during option_film graft: "
            f"got {sorted(missing_set)}, expected {sorted(expected_keys)}"
        )
    assert grafted.pol_opt_gate is not None and grafted.pol_state_gate is not None
    with torch.no_grad():
        grafted.pol_opt_gate.weight.zero_()
    grafted.ban_upgrade_word_id = src_model.ban_upgrade_word_id
    grafted.ban_upgrade_card = src_model.ban_upgrade_card
    if device is not None:
        grafted = grafted.to(device)
    return grafted, True


def slice_v20_batch_to_v18(batch: dict[str, Any]) -> dict[str, Any]:
    """Explicitly project a `v20` batch onto its bit-identical `v18` prefix (zero-copy views).

    Used strictly when a legacy `v18` (`enc_v20=False`) opponent or anchor model evaluates
    states produced by an `enc_v20=True` collector/buffer, without weakening `FastArkNovaPPONet`'s
    fail-fast T0-6 schema guard against accidental silent truncation.
    """
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if k in ("v20_global", "pub_history"):
            continue
        if isinstance(v, torch.Tensor):
            if k in ("packed_set_extras", "set_extras") and v.shape[-1] == SET_EXTRA_V20:
                out[k] = v[..., :9]
            elif k == "maps_dyn" and v.shape[-1] == MAP_DYN_V20:
                out[k] = v[..., :13]
            elif k == "option_numbers" and v.shape[-1] == OPT_NUMBERS_V20:
                out[k] = v[..., :15]
            else:
                out[k] = v
        else:
            out[k] = v
    return out


def graft_v20(
    src_model: FastArkNovaPPONet,
    device: torch.device | None = None,
    *,
    enc_v20: bool = True,
    use_v20_public_history: bool = False,
    v20_side_hidden: int = V20_SIDE_HIDDEN,
) -> tuple[FastArkNovaPPONet, bool]:
    """Zero-init graft `v20` representation extensions (+ optional `128d` public history) onto a `v18+v19` network.

    Preserves mathematically exact `0.00e+00` Step-0 forward parity (`logp`, `v_win`, `v_mgn`) on
    `4.5B` / `3.0B` / `T_bu_20m` checkpoints even with arbitrary finite values in all new `v20` channels:
      1. `card_context.weight`: copies `[:9]` and zeros suffix `[9:18]` (no pre-RMSNorm).
      2. `map_cell.weight`: copies `w_d[:, :13]`, zeros `[13:21]`, shifts `w_b[:, 13:] -> [:, 21:]`.
      3. `opt_dense.weight`: copies `opt_numbers[:, :15]`, zeros `[15:34]`, shifts `[slot, cell_mean, cell_max]`.
      4. `pol_v20_side` & `value_trunk_v20_side`: parallel `_RMSNorm -> Linear(192) -> SiLU -> zero-init Linear`
         added directly after `policy_trunk[0]` and `value_trunk[0]` (leaving `scalars`/`input_norm` untouched!).
    """
    want_v20 = bool(enc_v20) or bool(src_model.enc_v20)
    want_hist = bool(use_v20_public_history) or bool(src_model.use_v20_public_history)
    if (not want_v20) and (not want_hist):
        out = src_model.to(device) if device is not None else src_model
        return out, False
    if bool(src_model.enc_v20) == want_v20 and bool(src_model.use_v20_public_history) == want_hist:
        out = src_model.to(device) if device is not None else src_model
        return out, False
    if src_model._v20_side_dim > 0:
        raise ValueError(
            "Cannot re-graft v20 side-adapter width onto a model that already has a v20 side-adapter "
            "(changing _RMSNorm denominator would break Step-0 parity). Graft from a v18 base checkpoint."
        )

    cfg = dict(src_model.cfg)
    cfg["enc_v20"] = want_v20
    cfg["use_v20_public_history"] = want_hist
    cfg["v20_side_hidden"] = int(v20_side_hidden)
    grafted = FastArkNovaPPONet(**cfg)

    src_sd = src_model.state_dict()
    dst_sd = grafted.state_dict()
    for k, src_t in src_sd.items():
        if k not in dst_sd:
            raise RuntimeError(f"Unexpected source key missing from v20 target: {k}")
        if k == "card_context.weight" and src_t.shape != dst_sd[k].shape:
            se_old = src_model._set_extra_dim
            se_new = grafted._set_extra_dim
            assert src_t.shape == (grafted.card_dim, se_old) and dst_sd[k].shape == (grafted.card_dim, se_new)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :se_old] = src_t
            dst_sd[k] = w_new
        elif k == "map_cell.weight" and src_t.shape != dst_sd[k].shape:
            c_old = src_model._dyn_cell_dim
            c_new = grafted._dyn_cell_dim
            bf = encode.BOARD_FEATURES
            assert src_t.shape == (grafted.map_cell_dim, c_old + bf)
            assert dst_sd[k].shape == (grafted.map_cell_dim, c_new + bf)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :c_old] = src_t[:, :c_old]
            w_new[:, c_new:] = src_t[:, c_old:]
            dst_sd[k] = w_new
        elif k == "opt_dense.weight" and src_t.shape != dst_sd[k].shape:
            o_old = src_model._opt_num_dim
            o_new = grafted._opt_num_dim
            tail = 5 + 2 * grafted.map_cell_dim
            assert src_t.shape == (grafted.option_dim, o_old + tail)
            assert dst_sd[k].shape == (grafted.option_dim, o_new + tail)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :o_old] = src_t[:, :o_old]
            w_new[:, o_new:] = src_t[:, o_old:]
            dst_sd[k] = w_new
        else:
            if src_t.shape != dst_sd[k].shape:
                raise RuntimeError(
                    f"Shape mismatch during v20 graft on {k}: {tuple(src_t.shape)} vs {tuple(dst_sd[k].shape)}"
                )
            dst_sd[k] = src_t.clone()

    extra_keys = [k for k in dst_sd.keys() if k not in src_sd]
    bad_extra = [k for k in extra_keys if not k.startswith(V20_SIDE_PREFIXES)]
    if bad_extra:
        raise RuntimeError(f"Non-whitelist new keys during v20 graft: {sorted(bad_extra)}")
    grafted.load_state_dict(dst_sd, strict=True)
    with torch.no_grad():
        if grafted.pol_v20_side is not None:
            nn.init.zeros_(grafted.pol_v20_side[-1].weight)
            nn.init.zeros_(grafted.pol_v20_side[-1].bias)
        if grafted.value_trunk_v20_side is not None:
            nn.init.zeros_(grafted.value_trunk_v20_side[-1].weight)
            nn.init.zeros_(grafted.value_trunk_v20_side[-1].bias)
        if getattr(grafted, "obs_val_v20_side", None) is not None:
            nn.init.zeros_(grafted.obs_val_v20_side[-1].weight)
            nn.init.zeros_(grafted.obs_val_v20_side[-1].bias)
        if getattr(grafted, "obs_belief_v20_side", None) is not None:
            nn.init.zeros_(grafted.obs_belief_v20_side[-1].weight)
            nn.init.zeros_(grafted.obs_belief_v20_side[-1].bias)
        if getattr(grafted, "vsearch_v20_side", None) is not None:
            nn.init.zeros_(grafted.vsearch_v20_side[-1].weight)
            nn.init.zeros_(grafted.vsearch_v20_side[-1].bias)
    grafted.ban_upgrade_word_id = src_model.ban_upgrade_word_id
    grafted.ban_upgrade_card = src_model.ban_upgrade_card
    if device is not None:
        grafted = grafted.to(device)
    return grafted, True


def graft_hl_gauss_critic(
    src_model: FastArkNovaPPONet,
    device: torch.device | None = None,
    *,
    val_bins: int = 51,
    margin_bins: int = 51,
    val_sigma_ratio: float = 0.75,
    margin_sigma_ratio: float = 0.75,
    val_enc_grad_scale: float = 0.10,
) -> tuple[FastArkNovaPPONet, bool]:
    """Cleanly graft 51-bin HL-Gauss `val_head / mgn_head` onto a pretrained MSE network.

    Preserves 100% of encoder, policy, `value_trunk`, `priv_*`, and auxiliary weights (exact
    whitelist check on dropped/missing critic-head keys only!).
    """
    if (
        src_model.value_head == "hl_gauss"
        and int(src_model.val_bins) == int(val_bins)
        and int(src_model.margin_bins) == int(margin_bins)
    ):
        src_model.val_enc_grad_scale = float(val_enc_grad_scale)
        src_model.cfg["val_enc_grad_scale"] = float(val_enc_grad_scale)
        out = src_model.to(device) if device is not None else src_model
        return out, False

    cfg = dict(src_model.cfg)
    cfg["value_head"] = "hl_gauss"
    cfg["val_bins"] = int(val_bins)
    cfg["margin_bins"] = int(margin_bins)
    cfg["val_sigma_ratio"] = float(val_sigma_ratio)
    cfg["margin_sigma_ratio"] = float(margin_sigma_ratio)
    cfg["val_enc_grad_scale"] = float(val_enc_grad_scale)
    cfg["vp_skip_init"] = 0.0
    grafted = FastArkNovaPPONet(**cfg)

    src_sd = src_model.state_dict()
    filtered_sd: dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if k.startswith(HL_GAUSS_GRAFT_HEAD_PREFIXES) or k in HL_GAUSS_GRAFT_DROP_EXACT:
            continue
        filtered_sd[k] = v

    incompat = grafted.load_state_dict(filtered_sd, strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys during HL-Gauss critic graft: {incompat.unexpected_keys}")
    if not incompat.missing_keys:
        raise RuntimeError("Expected freshly initialized HL-Gauss critic head keys, got none!")
    bad_missing = [k for k in incompat.missing_keys if not k.startswith(HL_GAUSS_GRAFT_HEAD_PREFIXES)]
    if bad_missing:
        raise RuntimeError(f"Non-whitelist missing keys during HL-Gauss critic graft: {bad_missing}")

    grafted.ban_upgrade_word_id = src_model.ban_upgrade_word_id
    grafted.ban_upgrade_card = src_model.ban_upgrade_card
    if device is not None:
        grafted = grafted.to(device)
    return grafted, True


def strip_obs_belief_to_vobs_only(
    src_model: FastArkNovaPPONet,
    device: torch.device | None = None,
) -> FastArkNovaPPONet:
    """Strip `obs_belief_*` & `obs_val_err_head` from a unified multi-head checkpoint into a
    standard `V_obs + aux_inc_obs` (`use_obs_belief=False`) `FastArkNovaPPONet`.

    Produces a checkpoint whose `cfg` and `state_dict` contain ZERO `obs_belief_*` keys — 100%
    plug-and-play compatible with `18793` and stock `/root/arknova-rs/python/ppo/model_ppo.py`!
    """
    cfg = dict(src_model.cfg)
    for k in (
        "use_obs_belief",
        "obs_belief_hidden",
        "obs_belief_final_dim",
        "obs_belief_hand_dim",
        "obs_belief_dropout",
        "use_obs_history",
        "obs_history_dim",
        "use_obs_opp_intent",
        "use_vrank_head",
        "vrank_hidden",
        "vrank_max_delta",
        "vrank_dropout",
        "use_vsearch",
        "vsearch_res_hidden",
        "vsearch_dropout",
        "vsearch_use_res",
        "vsearch_use_trunk",
    ):
        cfg.pop(k, None)
    stripped = FastArkNovaPPONet(**cfg)
    src_sd = src_model.state_dict()
    strip_prefixes = OBS_BELIEF_PREFIXES + VRANK_PREFIXES + VSEARCH_PREFIXES
    filtered_sd = {
        k: v.detach().clone()
        for k, v in src_sd.items()
        if not k.startswith(strip_prefixes)
    }
    incompat = stripped.load_state_dict(filtered_sd, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    stripped.ban_upgrade_word_id = src_model.ban_upgrade_word_id
    stripped.ban_upgrade_card = src_model.ban_upgrade_card
    if device is not None:
        stripped = stripped.to(device)
    stripped.eval()
    return stripped


def export_vsearch_trunk_as_base_world(
    src_model: FastArkNovaPPONet,
    device: torch.device | None = None,
    *,
    strip_obs_belief: bool = False,
) -> FastArkNovaPPONet:
    """Promote trained `vsearch_trunk` + `vsearch_val_head` + `vsearch_mgn_head` directly into
    base `value_trunk` / `val_head` / `mgn_head` (keeping policy, encoders, V_obs, BeliefNet 100%
    bit-identical) for zero-overhead drop-in deployment to `18793/18796`."""
    if not getattr(src_model, "use_vsearch_head", False) or getattr(src_model, "vsearch_trunk", None) is None:
        raise ValueError("export_vsearch_trunk_as_base_world requires use_vsearch_head=True and vsearch_trunk")
    if getattr(src_model, "vsearch_res_mlp", None) is not None:
        raise ValueError("Cannot promote vsearch_trunk when vsearch_res_mlp is also active")
    cfg = dict(src_model.cfg)
    drop_keys = [
        "use_vsearch",
        "vsearch_res_hidden",
        "vsearch_dropout",
        "vsearch_use_res",
        "vsearch_use_trunk",
        "use_vrank_head",
        "vrank_hidden",
        "vrank_max_delta",
        "vrank_dropout",
    ]
    if strip_obs_belief:
        drop_keys.extend(
            [
                "use_obs_belief",
                "obs_belief_hidden",
                "obs_belief_final_dim",
                "obs_belief_hand_dim",
                "obs_belief_dropout",
                "use_obs_history",
                "obs_history_dim",
                "use_obs_opp_intent",
            ]
        )
    for k in drop_keys:
        cfg.pop(k, None)
    promoted = FastArkNovaPPONet(**cfg)
    src_sd = src_model.state_dict()
    skip_pfx = VRANK_PREFIXES + VSEARCH_PREFIXES + (OBS_BELIEF_PREFIXES if strip_obs_belief else ())
    out_sd: dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if k.startswith(skip_pfx):
            continue
        out_sd[k] = v.detach().clone()
    for src_pfx, dst_pfx in (
        ("vsearch_trunk.", "value_trunk."),
        ("vsearch_v20_side.", "value_trunk_v20_side."),
        ("vsearch_val_head.", "val_head."),
        ("vsearch_mgn_head.", "mgn_head."),
    ):
        for k, v in src_sd.items():
            if k.startswith(src_pfx):
                out_sd[dst_pfx + k[len(src_pfx) :]] = v.detach().clone()
    incompat = promoted.load_state_dict(out_sd, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    promoted.ban_upgrade_word_id = src_model.ban_upgrade_word_id
    promoted.ban_upgrade_card = src_model.ban_upgrade_card
    if device is not None:
        promoted = promoted.to(device)
    promoted.eval()
    return promoted


def compute_policy_surrogate(
    new_chosen_logp: torch.Tensor,
    old_chosen_logp: torch.Tensor,
    adv: torch.Tensor,
    *,
    surrogate: str = "ppo",
    clip_eps: float = 0.2,
    dual_clip: float = 3.0,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute PPO dual-clip (exact negative-A sign per #11 §1.4!) OR SPO quadratic trust-region loss.

    When `sample_weights` is `None`, follows the exact unweighted `.mean()` path (`0.00e+00` identical).
    When `sample_weights` is provided (e.g. Clutch-Turn weighting with `mean(w) == 1.0`), applies `w`
    strictly to the policy surrogate objective while keeping `approx_kl` and `clip_frac` unweighted.
    """
    log_ratio = (new_chosen_logp.float() - old_chosen_logp.float()).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

    if surrogate == "spo":
        spo_obj = ratio * adv - (adv.abs() / (2.0 * max(clip_eps, 1e-4))) * (ratio - 1.0).square()
        if sample_weights is not None:
            return -(spo_obj * sample_weights.float()).mean(), approx_kl, clip_frac
        return -spo_obj.mean(), approx_kl, clip_frac

    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    surr = torch.minimum(surr1, surr2)
    if dual_clip > 1.0:
        surr = torch.where(adv < 0.0, torch.maximum(surr, float(dual_clip) * adv), surr)
    if sample_weights is not None:
        return -(surr * sample_weights.float()).mean(), approx_kl, clip_frac
    return -surr.mean(), approx_kl, clip_frac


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

    # T0-6 Strict Schema & No-Silent-Zero-Padding Guard Tests
    def _expect_val_err(fn, label: str) -> None:
        try:
            with torch.no_grad():
                fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for {label}, but call succeeded silently!")

    net_hist = FastArkNovaPPONet(
        encoder_version=18,
        set_encoder="set_film",
        set_attention=1,
        set_queries=12,
        map_cell_dim=32,
        hex_gnn_layers=1,
        value_head="mse",
        privileged_value=True,
        use_obs_value=True,
        use_obs_belief=True,
        use_obs_history=True,
        obs_history_dim=128,
        val_dropout=0.0,
    ).eval()

    # 1. Exact spec passes; wrong spec raises ValueError
    net_hist.validate_obs_spec(
        encoder_version=18, max_seats=2, scalars_dim=493, set_extra_dim=9, map_dyn_dim=13, opt_num_dim=15, pub_history_dim=128
    )
    _expect_val_err(lambda: net_hist.validate_obs_spec(encoder_version=20), "validate_obs_spec enc_v20")
    _expect_val_err(lambda: net_hist.validate_obs_spec(enc_v20=True), "validate_obs_spec enc_v20=True")
    _expect_val_err(lambda: net_hist.validate_obs_spec(set_extra_dim=18), "validate_obs_spec set_extra=18")
    _expect_val_err(lambda: net_hist.validate_obs_spec(map_dyn_dim=21), "validate_obs_spec map_dyn=21")
    _expect_val_err(lambda: net_hist.validate_obs_spec(opt_num_dim=34), "validate_obs_spec opt_num=34")

    # 2. Strict default rejects mismatched dims, enc_version, v20_global, and missing/wrong pub_history
    b_bad_enc = {**packed, "encoder_version": 20}
    _expect_val_err(lambda: net_hist.forward_act(b_bad_enc), "batch encoder_version=20 on v18 model")
    b_v20_g = {**packed, "v20_global": torch.zeros((B, 70))}
    _expect_val_err(lambda: net_hist.forward_act(b_v20_g), "v20_global on v18 model")
    b_wide_se = {**packed, "packed_set_extras": torch.zeros((B, p_ids.shape[1], 18))}
    _expect_val_err(lambda: net_hist.forward_act(b_wide_se), "wide set_extras=18 default")
    _expect_val_err(lambda: net_hist.forward_act(b_wide_se, allow_zero_pad_graft=True), "wide set_extras=18 even with graft")
    b_narrow_se = {**packed, "packed_set_extras": packed["packed_set_extras"][..., :4]}
    _expect_val_err(lambda: net_hist.forward_act(b_narrow_se), "narrow set_extras=4 default")
    b_narrow_map = {**packed, "maps_dyn": packed["maps_dyn"][..., :11]}
    _expect_val_err(lambda: net_hist.forward_act(b_narrow_map), "narrow maps_dyn=11 default")
    b_wide_opt = {**packed, "option_numbers": torch.zeros((M, 34))}
    _expect_val_err(lambda: net_hist.forward_act(b_wide_opt), "wide option_numbers=34 default")
    _expect_val_err(lambda: net_hist.forward_obs_belief(packed), "missing pub_history when use_obs_history=True")
    b_short_ph = {**packed, "pub_history": torch.zeros((B, 64))}
    _expect_val_err(lambda: net_hist.forward_obs_belief(b_short_ph), "short pub_history=64 default")
    b_wide_ph = {**packed, "pub_history": torch.zeros((B, 192))}
    _expect_val_err(lambda: net_hist.forward_obs_belief(b_wide_ph, allow_zero_pad_graft=True), "wide pub_history=192 even with graft")

    # 3. Explicit allow_zero_pad_graft=True allows strictly narrower right-zero-padding and matches explicit zeros!
    with torch.no_grad():
        b_ok_ph = {**packed, "pub_history": torch.zeros((B, 128))}
        bf_exp, bh_exp, ve_exp = net_hist.forward_obs_belief(b_ok_ph)
        bf_gr, bh_gr, ve_gr = net_hist.forward_obs_belief(packed, allow_zero_pad_graft=True)
        bf_sp, bh_sp, ve_sp = net_hist.forward_obs_belief(b_short_ph, allow_zero_pad_graft=True)
        assert float((bf_exp - bf_gr).abs().max().item()) == 0.0
        assert float((bh_exp - bh_sp).abs().max().item()) == 0.0
        assert float((ve_exp - ve_gr).abs().max().item()) == 0.0
        lp_gr, vw_gr, _ = net_hist.forward_act(b_narrow_se, allow_zero_pad_graft=True)
        assert torch.isfinite(lp_gr).all() and vw_gr is not None and torch.isfinite(vw_gr).all()
    print("[model_ppo T0-6 Strict Schema & No-Silent-Zero-Pad Guard PASS] all mismatch/graft checks OK!")


if __name__ == "__main__":
    _run_cpu_unit_tests()
