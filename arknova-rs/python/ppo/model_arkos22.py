#!/usr/bin/env python3
"""Arkos 2.2-ES (`Arkos22ESNet`) — Entity-Spatial Co-Designed Next-Gen 2P Architecture.

Co-designed for BOTH strong 0-Sim play AND high-throughput Search (`Arkos-Search v8` Gumbel-IS-MCTS
+ `ReMix-ExIt`), incorporating all Red-Team mandatory patches (`CB-3`, `HR-3`, `MR-3`, `HR-5`):
  1. Native `enc_v21` 3-slab `fp16` input (`scalars_v21[640]`, `action_slots[2,5,16]`,
     `pub_history_v2[130]`, `packed_set_extras[L,24]`, `maps_dyn[2,58,23]`, `opt_numbers[M,42]`)
     with fail-closed `strict_v21_inputs=True`.
  2. `FastHexEncoder` (100% pure `F.linear` GEMM — ZERO MIOpen Conv, ZERO 4-hop 4D permute):
     - Seat 0: 2-layer Fused Occupancy-Gated 1-Hop Hex-Mixer (`D_cell=64, D_msg=32`) with full-context
       FiLM at every layer (structurally solves `#20` multi-archetype spatial specialization).
     - Seat 1: lightweight 1-layer 1-hop (`32d`) + 2-sector RBF readout.
     - 8+2 deterministic axial-to-Cartesian 2D-RBF spatial sector pooling (pure 2D `F.linear` GEMM).
  3. `CountSetV4` (`128d`, `12` softmax + `4` count slots, zero RMSNorm on count slots) +
     Pre-Norm SDPA Cross-Entity Transformer (`T=26` static tokens, `D=128, H=2, head_dim=64`
     RDNA4 FlashAttn fast path) + bidirectional feedback back to `actor_cells` (via `S_rbf_back`)
     and `card_tok` (via `CountSet` read weights) + `scatter_reduce(amax)` slice pooling.
  4. `SimBaV2` Pre-RMSNorm SwiGLU Policy Trunk (`3xSwiGLU(1024, inner=768) -> 512d`) +
     `_score_options_v3`: role-aware `F.embedding_bag` option cards, bounded multiplicative
     `OptionFiLM`, deterministic `fp32 index_add_` `O(M)` `64d` cross-option relative context (`MR-3`),
     and 4-output tail `[pol_logit, a_q_win, a_q_mgn, opt_pol_logit]`.
  5. CB-3 & HR-3 Patched Asymmetric Critic (`V_world`):
     - Per-card public FiLM on 38 priv tokens -> 5-slice `{mean,max}` (`10` zone tokens) ->
       `10x26` `PrivCrossAttn` (`H=1, head_dim=64`, `val_enc_grad_scale=0.08`, strictly isolated).
     - Shared `2xSwiGLU(640,480)` -> split dedicated `v_search_block` & `v_rl_block` (`1xSwiGLU(640,480)->512`)
       -> `51-bin HL-Gauss` win (`[-1.2,+1.2]`) & margin (`[-75,+75]`) heads + `12` `aux_inc_world`
       + `16` `aux_binary`. Trims Joint `(P+Q+V)` to `~67.85 GFLOPs` and eliminates PPO/ExIt
       trunk interference!
  6. Physically isolated `obs_value_trunk` (`3xSwiGLU(640)->512`, explicit `phase_id` embedding,
     `51-bin HL-Gauss`, `12` `aux_inc_obs`, `17-way BeliefFinal`, `v_obs_priv_leak === 0.0`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arknova.rl import encode
from python.ppo.model_ppo import (
    INC_AUX_DIM,
    _CountSetAttnBlock,
    _RMSNorm,
    _act_dtype,
    _build_hex_sector_rbf_bias,
    _embed_pad0_fast,
    hl_gauss_ce_loss,
    hl_gauss_targets,
    log_probabilities,
)
from python.ppo.v19_map_features import (
    V19_MAP_FEAT_DIM,
    build_v19_board_table,
    build_v19_scalar_mask,
)

# Exact Arkos 2.2 enc_v21 schema constants (mirroring crates/arknova-encode/src/v21.rs)
ARKOS22_SCHEMA_VERSION = 1
V21_ENCODER_VERSION = 21
ARCH_PRESETS: tuple[str, ...] = ("base", "wide_trunk", "deep_hex")
_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    "base": {
        "arch_preset": "base",
        "hex_layers": 2,
        "pol_hidden": 1024,
        "pol_inner": 768,
        "pol_blocks": 3,
        "val_hidden": 640,
        "val_inner": 480,
        "obs_hidden": 640,
        "obs_inner": 480,
    },
    "wide_trunk": {
        "arch_preset": "wide_trunk",
        "hex_layers": 2,
        "pol_hidden": 1280,
        "pol_inner": 960,
        "pol_blocks": 4,
        "val_hidden": 768,
        "val_inner": 576,
        "obs_hidden": 768,
        "obs_inner": 576,
    },
    "deep_hex": {
        "arch_preset": "deep_hex",
        "hex_layers": 3,
        "pol_hidden": 1280,
        "pol_inner": 960,
        "pol_blocks": 4,
        "val_hidden": 768,
        "val_inner": 576,
        "obs_hidden": 768,
        "obs_inner": 576,
    },
}
SCALARS_V18_PREFIX_DIM = 493
SCALARS_V21_DIM = 640
ACTION_SLOTS_SEATS = 2
ACTION_SLOTS_COUNT = 5
ACTION_SLOT_FEAT_DIM = 16
ACTION_SLOTS_V21_DIM = ACTION_SLOTS_SEATS * ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM  # 160
PUB_HISTORY_V2_DIM = 130
FP16_STATE_HEADER = SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM + PUB_HISTORY_V2_DIM  # 930
SET_EXTRA_V21 = 24
MAP_DYN_V21 = 23
INT_MAP_DYN_BYTES = 2 * encode.N_CELLS * MAP_DYN_V21  # 2668
OPT_NUMBERS_V21 = 42
OPT_I16_STRIDE = 13
OPT_U8_STRIDE = 6
PRIV_SLOTS = 38
PRIV_SCALARS = 21
PRIV_FP16_STRIDE = PRIV_SLOTS + PRIV_SCALARS  # 59
PAD_SLOT_KIND = 8
PHASE_ID_SLICE = slice(631, 636)  # 5-way public simultaneous/play phase_id one-hot


@dataclass
class Arkos22Config:
    arch_preset: str = "base"
    encoder_version: int = V21_ENCODER_VERSION
    max_seats: int = 2
    card_dim: int = 128
    word_dim: int = 32
    set_queries: int = 16
    set_count_queries: int = 4
    syn_mix_mult: int = 4
    count_set_q_bias_init: float = -1.5
    map_cell_dim: int = 64
    map_msg_dim: int = 32
    hex_layers: int = 2
    opp_cell_dim: int = 32
    num_actor_sectors: int = 8
    num_opp_sectors: int = 2
    ce_dim: int = 128
    ce_heads: int = 2
    ce_layers: int = 1
    ce_syn_tokens: int = 8
    pol_hidden: int = 1024
    pol_inner: int = 768
    pol_blocks: int = 3
    state_dim: int = 512
    option_dim: int = 192
    opt_head_dim: int = 256
    opt_rel_dim: int = 64
    priv_dim: int = 64
    priv_heads: int = 1
    val_hidden: int = 640
    val_inner: int = 480
    val_shared_blocks: int = 2
    val_state_dim: int = 512
    val_enc_grad_scale: float = 0.08
    obs_hidden: int = 640
    obs_inner: int = 480
    obs_blocks: int = 3
    obs_dropout: float = 0.15
    val_bins: int = 51
    val_min: float = -1.2
    val_max: float = 1.2
    val_sigma_ratio: float = 0.75
    margin_bins: int = 51
    margin_min: float = -75.0
    margin_max: float = 75.0
    margin_sigma_ratio: float = 0.75
    belief_final_dim: int = 17
    strict_v21_inputs: bool = True
    small_policy_init: bool = True
    norm_version: int = 2
    vrl_head_type: str = "hl_gauss"

    def __post_init__(self) -> None:
        vt = str(self.vrl_head_type).strip().lower()
        if vt not in ("hl_gauss", "mse"):
            raise ValueError(
                f"Unsupported Arkos22Config vrl_head_type={self.vrl_head_type!r}; expected 'hl_gauss' or 'mse'"
            )
        self.vrl_head_type = vt

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, preset: str = "base", **overrides: Any) -> "Arkos22Config":
        key = str(preset).strip().lower()
        if key not in _PRESET_OVERRIDES:
            raise ValueError(f"Unknown Arkos22 arch_preset={preset!r}; expected one of {ARCH_PRESETS}")
        kw = dict(_PRESET_OVERRIDES[key])
        kw.update(overrides)
        kw["arch_preset"] = key
        cfg = cls(**kw)
        if int(cfg.encoder_version) != V21_ENCODER_VERSION:
            raise ValueError(
                f"Arkos22Config requires encoder_version=={V21_ENCODER_VERSION}, got {cfg.encoder_version}"
            )
        return cfg

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Arkos22Config":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        cfg = cls(**filtered)
        if int(cfg.encoder_version) != V21_ENCODER_VERSION:
            raise ValueError(
                f"Arkos22Config requires encoder_version=={V21_ENCODER_VERSION}, got {cfg.encoder_version}"
            )
        return cfg


def arkos22_config_from_preset(preset: str = "base", **overrides: Any) -> Arkos22Config:
    """Build a validated `Arkos22Config` for named presets (`base` 28.6M, `wide_trunk` 41.4M, `deep_hex` 41.4M)."""
    return Arkos22Config.from_preset(preset, **overrides)


def _as_fp16_tensor(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy reinterpret `uint16` IEEE-754 bits as `torch.float16` (or pass float tensors through)."""
    if t.dtype == torch.uint16:
        return t.view(torch.float16)
    return t


class _SimBaSwiGLUBlock(nn.Module):
    """SimBaV2-style Pre-RMSNorm SwiGLU residual block with learnable bounded residual scale."""

    def __init__(self, dim: int, inner: int, init_scale: float = 0.25, dropout: float = 0.0):
        super().__init__()
        self.norm = _RMSNorm(dim)
        self.fc12 = nn.Linear(dim, 2 * inner)
        self.fc3 = nn.Linear(inner, dim)
        self.ls = nn.Parameter(torch.full((dim,), float(init_scale)))
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, g = self.fc12(h).chunk(2, dim=-1)
        h = u * F.silu(g)
        if self.drop is not None:
            h = self.drop(h)
        h = self.fc3(h)
        # Bounded smooth scaling keeps multi-gen feature norm strictly controlled
        scale = torch.tanh(self.ls.float()).to(x.dtype)
        return x + scale * h


class _GatedOneHopHexLayer(nn.Module):
    """Pure-`F.linear` Occupancy-Gated 1-Hop Hex-Mixer (ZERO MIOpen Conv, ZERO 4D permute).

    Uses a single `[B*D_msg, 58] x [58, 58]` 2D GEMM over `adj1`, cutting intermediate hex
    activation memory traffic by `5.3x` vs 4-hop MixHop while letting stacked nonlinear layers
    respect dynamic occupied/rock/water obstacles!
    """

    def __init__(self, dim: int, msg_dim: int, init_scale: float = 0.35):
        super().__init__()
        self.dim = int(dim)
        self.msg_dim = int(msg_dim)
        # Fused self + message + gate projection (1 GEMM on [B*58, dim] instead of 2!)
        self.w_smg = nn.Linear(self.dim, self.dim + 2 * self.msg_dim)
        self.w_nbr = nn.Linear(self.msg_dim, self.dim, bias=False)
        self.w_glob = nn.Linear(self.dim, self.dim, bias=False)
        self.ls = nn.Parameter(torch.full((self.dim,), float(init_scale)))

    def forward(
        self,
        h: torch.Tensor,
        adj1: torch.Tensor,
        fg_plus1: torch.Tensor,
        fb: torch.Tensor,
        ls_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        smg = self.w_smg(h)
        h_self = smg[:, :, : self.dim]
        msg = smg[:, :, self.dim : self.dim + self.msg_dim]
        gate = smg[:, :, self.dim + self.msg_dim :]
        gmsg = msg * torch.sigmoid(gate)
        # Single contiguous 2D GEMM over 58 cells (100% pure GEMM, ROCm HIP Graph safe!)
        nbr = F.linear(gmsg.transpose(1, 2).contiguous(), adj1).transpose(1, 2).contiguous()
        upd = (h_self + self.w_nbr(nbr) + self.w_glob(h.mean(dim=1, keepdim=True))) * fg_plus1 + fb
        sc = ls_scale if ls_scale is not None else torch.tanh(self.ls.float()).to(h.dtype)
        return h + sc * F.silu(upd)


class _LiteOppHexLayer(nn.Module):
    """Lightweight 1-layer 1-hop pure-GEMM encoder for Seat 1 (opponent board)."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.dim = int(dim)
        self.w_self = nn.Linear(self.dim, self.dim)
        self.w_nbr = nn.Linear(self.dim, self.dim, bias=False)
        self.w_glob = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, h: torch.Tensor, adj1: torch.Tensor) -> torch.Tensor:
        nbr = F.linear(h.transpose(1, 2).contiguous(), adj1).transpose(1, 2).contiguous()
        upd = self.w_self(h) + self.w_nbr(nbr) + self.w_glob(h.mean(dim=1, keepdim=True))
        return h + 0.5 * F.silu(upd)


class _PreNormSDPATransformerBlock(nn.Module):
    """Static-shape Pre-Norm SDPA Transformer block with LayerScale."""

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
        q = qkv[:, :, 0].transpose(1, 2).contiguous()
        k = qkv[:, :, 1].transpose(1, 2).contiguous()
        v = qkv[:, :, 2].transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.ls1.to(x.dtype) * self.out_proj(attn)
        x = x + self.ls2.to(x.dtype) * self.fc2(F.silu(self.fc1(self.norm2(x))))
        return x


class _PrivCrossAttnBlock(nn.Module):
    """Asymmetric Privileged-to-Public Cross-Attention (`38` priv tokens -> `26` public tokens).

    Lives strictly inside the privileged critic branch (`V_world`) and NEVER feeds back into
    `policy_trunk`, `actor_cells`, `card_tok`, or `obs_value_trunk`.
    Uses `head_dim=64` (`priv_dim=64, num_heads=1`) to hit RDNA4 FlashAttention fast path
    and delegates nonlinear mixing directly to the downstream 3L `640d` SwiGLU `ValTrunk`.
    """

    def __init__(self, priv_dim: int, pub_dim: int, num_heads: int = 1, init_scale: float = 0.2):
        super().__init__()
        assert priv_dim % num_heads == 0
        self.priv_dim = int(priv_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.priv_dim // self.num_heads
        self.q_norm = _RMSNorm(self.priv_dim)
        self.kv_norm = _RMSNorm(pub_dim)
        self.q_proj = nn.Linear(self.priv_dim, self.priv_dim, bias=False)
        self.kv_proj = nn.Linear(pub_dim, 2 * self.priv_dim, bias=False)
        self.out_proj = nn.Linear(self.priv_dim, self.priv_dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((self.priv_dim,), float(init_scale)))

    def forward(self, priv_tok: torch.Tensor, pub_tok: torch.Tensor) -> torch.Tensor:
        b, t_p, d = priv_tok.shape
        t_k = pub_tok.shape[1]
        if self.num_heads == 1:
            q = self.q_proj(self.q_norm(priv_tok)).unsqueeze(1)
            k, v = self.kv_proj(self.kv_norm(pub_tok)).chunk(2, dim=-1)
            attn = F.scaled_dot_product_attention(q, k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
        else:
            q = self.q_proj(self.q_norm(priv_tok)).view(b, t_p, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
            kv = self.kv_proj(self.kv_norm(pub_tok)).view(b, t_k, 2, self.num_heads, self.head_dim)
            k = kv[:, :, 0].transpose(1, 2).contiguous()
            v = kv[:, :, 1].transpose(1, 2).contiguous()
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t_p, d)
        return priv_tok + self.ls1.to(priv_tok.dtype) * self.out_proj(attn)


class _HLGaussHead(nn.Module):
    """51-bin HL-Gauss distributional value head with exact expectation & distributional std."""

    def __init__(self, in_dim: int, hidden: int, num_bins: int, vmin: float, vmax: float, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(hidden, num_bins))
        self.net = nn.Sequential(*layers)
        centers = torch.linspace(vmin, vmax, num_bins, dtype=torch.float32)
        bw = (vmax - vmin) / float(num_bins - 1)
        edges = torch.linspace(vmin - 0.5 * bw, vmax + 0.5 * bw, num_bins + 1, dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("edges", edges, persistent=False)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.num_bins = int(num_bins)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.net(h).float()
        probs = F.softmax(logits, dim=-1)
        mean = (probs * self.centers).sum(dim=-1)
        var = (probs * (self.centers.unsqueeze(0) - mean.unsqueeze(1)).square()).sum(dim=-1).clamp_min(1e-8)
        std = var.sqrt()
        return mean, logits, std


class _ScalarValueHead(nn.Module):
    """Scalar MSE value head (1:1 parity with `FastArkNovaPPONet`, explicit FP32 output)."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        *,
        out_scale: float = 1.0,
        apply_tanh: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        self.out_scale = float(out_scale)
        self.apply_tanh = bool(apply_tanh)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            raw = self.net(h.float()).float()  # [B, 1]
        s = raw.squeeze(-1)  # [B]
        mean = torch.tanh(s) if self.apply_tanh else (s * self.out_scale)
        std = torch.zeros_like(mean)
        return mean, raw, std


class Arkos22ESNet(nn.Module):
    """Arkos 2.2-ES (`Arkos22ESNet`) — Entity-Spatial Co-Designed Next-Gen 2P Network."""

    def __init__(self, cfg: Arkos22Config | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Arkos22Config()
        c = self.cfg
        self.arch_preset = str(c.arch_preset)
        self.encoder_version = int(c.encoder_version)
        self.max_seats = int(c.max_seats)
        self.strict_v21_inputs = bool(c.strict_v21_inputs)
        self.norm_version = int(c.norm_version)
        if self.norm_version not in (1, 2):
            raise ValueError(f"Unsupported Arkos22 norm_version={self.norm_version}; expected 1 or 2")
        self._norm_v2 = self.norm_version >= 2
        self.vrl_head_type = str(c.vrl_head_type).strip().lower()
        if self.vrl_head_type not in ("hl_gauss", "mse"):
            raise ValueError(
                f"Unsupported Arkos22ESNet vrl_head_type={c.vrl_head_type!r}; expected 'hl_gauss' or 'mse'"
            )
        self.value_head = "hl_gauss"
        self.val_bins = int(c.val_bins)
        self.val_min = float(c.val_min)
        self.val_max = float(c.val_max)
        self.val_sigma_ratio = float(c.val_sigma_ratio)
        self.margin_bins = int(c.margin_bins)
        self.margin_min = float(c.margin_min)
        self.margin_max = float(c.margin_max)
        self.margin_sigma_ratio = float(c.margin_sigma_ratio)
        self._n_set_slices = PAD_SLOT_KIND  # 8 slices in 2P
        self._fast_infer_cache: dict[str, Any] | None = None

        # --- Static card & board tables ---
        card_feats = torch.from_numpy(encode.card_features())  # [300, 184]
        self.register_buffer("card_features", card_feats)
        nz = torch.ones((card_feats.shape[0], 1), dtype=torch.float32)
        nz[0, 0] = 0.0
        self.register_buffer("_card_nonzero_mask", nz, persistent=False)
        self.card_id = nn.Embedding(card_feats.shape[0], c.card_dim, padding_idx=0)
        self.card_printed = nn.Linear(card_feats.shape[1], c.card_dim)
        self.card_context = nn.Linear(SET_EXTRA_V21, c.card_dim)
        self.set_kind = nn.Embedding(self._n_set_slices + 1, c.card_dim, padding_idx=self._n_set_slices)
        self.word = nn.Embedding(encode.N_WORDS, c.word_dim, padding_idx=0)

        # --- v19 17-family decoupled map descriptors (0 H2D cost!) ---
        v19_tbl, map_oh_off = build_v19_board_table()
        self.register_buffer("v19_board_table", v19_tbl)
        v19_sm_full = torch.ones((SCALARS_V21_DIM,), dtype=torch.float32)
        v19_sm_full[:SCALARS_V18_PREFIX_DIM].copy_(
            build_v19_scalar_mask(SCALARS_V18_PREFIX_DIM, self.max_seats, map_oh_off)
        )
        self.register_buffer("_v19_scalar_mask", v19_sm_full)
        self.v19_actor_proj = nn.Linear(V19_MAP_FEAT_DIM, c.map_cell_dim, bias=False)
        self.v19_opp_proj = nn.Linear(V19_MAP_FEAT_DIM, c.opp_cell_dim, bias=False)

        # --- Card Set Encoder (CountSetV4) + Board-Aware Readback ---
        self.set_block = _CountSetAttnBlock(
            c.card_dim,
            num_queries=c.set_queries,
            ff_dim=c.card_dim,
            use_norm=True,
            use_swiglu=False,
            count_queries=c.set_count_queries,
            syn_mix_mult=c.syn_mix_mult,
            q_cnt_bias_init=c.count_set_q_bias_init,
        )
        # Compress 16 (12 mean + 4 count) synergy slots -> 8 Cross-Entity tokens (structured per-group proj)
        assert c.set_queries % c.ce_syn_tokens == 0, "set_queries must be divisible by ce_syn_tokens"
        self._syn_group_sz = c.set_queries // c.ce_syn_tokens
        self.syn_to_ce = nn.Linear(self._syn_group_sz * c.card_dim, c.ce_dim)
        # Factorized board-aware readback from refined CE syn tokens [B, 8, D_ce] -> [B, k_m, D_card] -> card_tok
        self.ce_to_card_slot = nn.Linear(c.ce_syn_tokens, self.set_block.k_m, bias=False)
        self.ce_to_card_proj = nn.Linear(c.ce_dim, c.card_dim)
        self.card_rb_ls = nn.Parameter(torch.full((c.card_dim,), 0.15))
        self.card_tok_out_norm = _RMSNorm(c.card_dim) if self._norm_v2 else None

        # --- FastHexEncoder (Asymmetric Pure-GEMM 1-Hop) ---
        self.register_buffer("board_table", torch.from_numpy(encode.board_table()))  # [N_BOARDS, 58, 56]
        self.register_buffer("hex_adj1", torch.from_numpy(encode.hex_adjacency()))   # [58, 58]
        # Deterministic 2D-RBF spatial sector matrices (fixed geometric basis, zero collapse)
        rbf_8_bias = _build_hex_sector_rbf_bias(c.num_actor_sectors, temp=0.22)  # [58, 8]
        self.register_buffer("rbf_pool_8", F.softmax(rbf_8_bias, dim=0).t().contiguous())  # [8, 58]
        self.register_buffer("rbf_back_8", F.softmax(rbf_8_bias, dim=1).contiguous())      # [58, 8]
        rbf_2_bias = _build_hex_sector_rbf_bias(c.num_opp_sectors, temp=0.35)  # [58, 2]
        self.register_buffer("rbf_pool_2", F.softmax(rbf_2_bias, dim=0).t().contiguous())  # [2, 58]

        # Actor (Seat 0): 3L Occupancy-Gated 1-Hop Hex-Mixer + Full-Context FiLM
        self.map_cell_actor = nn.Linear(MAP_DYN_V21 + encode.BOARD_FEATURES, c.map_cell_dim)
        self.map_cell_pos_actor = nn.Parameter(torch.zeros(encode.N_CELLS, c.map_cell_dim))
        hex_film_in = (
            SCALARS_V21_DIM
            + 2 * V19_MAP_FEAT_DIM
            + PUB_HISTORY_V2_DIM
            + ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM
            + 2 * c.card_dim
        )
        self.hex_film_norm = _RMSNorm(hex_film_in)
        self.hex_film_mlp = nn.Sequential(
            nn.Linear(hex_film_in, 256),
            nn.SiLU(),
            nn.Linear(256, c.hex_layers * 2 * c.map_cell_dim),
        )
        self.hex_layers = nn.ModuleList(
            [_GatedOneHopHexLayer(c.map_cell_dim, c.map_msg_dim) for _ in range(c.hex_layers)]
        )
        self.map_out_norm_actor = _RMSNorm(c.map_cell_dim)

        # Opponent (Seat 1): 1L Lightweight 1-Hop Hex-Mixer
        self.map_cell_opp = nn.Linear(MAP_DYN_V21 + encode.BOARD_FEATURES, c.opp_cell_dim)
        self.map_cell_pos_opp = nn.Parameter(torch.zeros(encode.N_CELLS, c.opp_cell_dim))
        self.hex_opp_layer = _LiteOppHexLayer(c.opp_cell_dim)
        self.map_out_norm_opp = _RMSNorm(c.opp_cell_dim)

        # --- Cross-Entity Transformer (T=26 static tokens, D=128, 2L, H=2 head_dim=64) ---
        self.ce_tokens_total = (
            c.ce_syn_tokens + c.num_actor_sectors + c.num_opp_sectors + ACTION_SLOTS_COUNT + 1 + 2
        )  # 8 + 8 + 2 + 5 + 1 + 2 = 26
        self.ce_asec_in = nn.Linear(c.map_cell_dim, c.ce_dim)
        self.ce_osec_in = nn.Linear(c.opp_cell_dim, c.ce_dim)
        self.ce_me_slot_in = nn.Linear(ACTION_SLOT_FEAT_DIM, c.ce_dim)
        self.ce_opp_slot_in = nn.Linear(ACTION_SLOTS_COUNT * ACTION_SLOT_FEAT_DIM, c.ce_dim)
        glob_ctx_in = SCALARS_V21_DIM + 2 * V19_MAP_FEAT_DIM + 2 * c.word_dim
        self.ce_glob_norm_in = _RMSNorm(glob_ctx_in)
        self.ce_glob_in = nn.Linear(glob_ctx_in, c.ce_dim)
        self.ce_hist_norm_in = _RMSNorm(PUB_HISTORY_V2_DIM)
        self.ce_hist_in = nn.Linear(PUB_HISTORY_V2_DIM, c.ce_dim)
        # Single unified token norm across all 26 tokens (replaces 7 separate tiny RMSNorm launches!)
        self.ce_in_norm = _RMSNorm(c.ce_dim)

        self.ce_slot_pos = nn.Parameter(torch.randn(1, self.ce_tokens_total, c.ce_dim) * 0.02)
        self.ce_blocks = nn.ModuleList(
            [_PreNormSDPATransformerBlock(c.ce_dim, num_heads=c.ce_heads, ff_mult=2) for _ in range(c.ce_layers)]
        )
        # Bidirectional sectors -> actor_cells back-projection via static S_rbf_back
        self.ce_sec_to_cell = nn.Linear(c.ce_dim, c.map_cell_dim)
        self.cell_back_ls = nn.Parameter(torch.full((c.map_cell_dim,), 0.15))

        # Non-symmetric Cross-Entity readout
        sec_sub = c.ce_dim // 4  # 32
        self.ce_sec_readout = nn.Linear(c.ce_dim, sec_sub)
        self.ce_syn_pool_q = nn.Linear(c.ce_dim, 1, bias=False)
        self.ce_summary_proj = nn.Linear(
            c.num_actor_sectors * sec_sub + 3 * c.ce_dim, 2 * c.ce_dim
        )
        self.ce_summary_norm = _RMSNorm(2 * c.ce_dim)

        # --- Shared Public Input Representation ---
        self._state_in = (
            SCALARS_V21_DIM
            + 2 * V19_MAP_FEAT_DIM
            + PUB_HISTORY_V2_DIM
            + ACTION_SLOTS_V21_DIM
            + 2 * self._n_set_slices * c.card_dim
            + c.num_actor_sectors * (c.map_cell_dim // 2)
            + c.num_opp_sectors * c.opp_cell_dim
            + 2 * c.ce_dim
            + 2 * c.word_dim
        )
        self.actor_sec_flat_proj = nn.Linear(c.map_cell_dim, c.map_cell_dim // 2)
        self.input_norm = _RMSNorm(self._state_in)

        # --- SimBaV2 SwiGLU Policy Trunk (3x1024, inner=768 -> 512) ---
        self.pol_in = nn.Linear(self._state_in, c.pol_hidden)
        self.pol_blocks = nn.ModuleList(
            [_SimBaSwiGLUBlock(c.pol_hidden, c.pol_inner) for _ in range(c.pol_blocks)]
        )
        self.pol_out_norm1 = _RMSNorm(c.pol_hidden)
        self.pol_out = nn.Linear(c.pol_hidden, c.state_dim)
        self.pol_out_norm2 = _RMSNorm(c.state_dim)

        # --- _score_options_v3 (Role-Aware + Bounded OptionFiLM + fp32 index_add_ Rel + 4-Out) ---
        self.opt_card_role = nn.Parameter(torch.randn(5, c.card_dim) * 0.02)
        dense_opt_in = OPT_NUMBERS_V21 + ACTION_SLOT_FEAT_DIM + 2 * c.map_cell_dim
        self.opt_dense = nn.Linear(dense_opt_in, c.option_dim)
        self.opt_w0 = nn.Linear(c.word_dim, c.option_dim, bias=False)
        self.opt_warg = nn.Linear(c.word_dim, c.option_dim, bias=False)
        self.opt_card = nn.Linear(c.card_dim, c.option_dim, bias=False)
        self.opt_card_norm = _RMSNorm(c.card_dim) if self._norm_v2 else None
        self.opt_out_norm = _RMSNorm(c.option_dim) if self._norm_v2 else None
        self.opt_cell_id = nn.Embedding(encode.N_CELLS + 1, c.option_dim, padding_idx=encode.N_CELLS)
        with torch.no_grad():
            nn.init.normal_(self.opt_cell_id.weight, mean=0.0, std=0.1)
            self.opt_cell_id.weight[encode.N_CELLS].zero_()

        ph = c.opt_head_dim
        self.pol_state_proj = nn.Linear(c.state_dim, ph)
        self.pol_state_norm = _RMSNorm(ph) if self._norm_v2 else None
        self.pol_opt_proj = nn.Linear(c.option_dim, ph, bias=False)
        self.pol_opt_proj_norm = _RMSNorm(ph) if self._norm_v2 else None
        self.pol_state_gate = nn.Linear(c.state_dim, ph)
        self.pol_opt_gate_norm = _RMSNorm(c.option_dim)
        self.pol_opt_gate = nn.Linear(c.option_dim, ph, bias=False)
        # Compact low-rank MR-3 cross-option relative context (`ph -> opt_rel_dim -> ph`, 4x fewer fp32 atomics!)
        self.opt_rel_in_norm = _RMSNorm(ph) if self._norm_v2 else None
        self.opt_rel_down = nn.Linear(ph, c.opt_rel_dim, bias=False)
        self.opt_rel_up = nn.Linear(c.opt_rel_dim, ph, bias=False)
        self.pol_tail_in_norm = _RMSNorm(ph) if self._norm_v2 else None
        # Main tail -> 3 outputs: [raw_pol_logit, a_q_win, a_q_mgn]
        self.pol_tail = nn.Sequential(nn.Linear(ph, ph), nn.SiLU(), nn.Linear(ph, 3))
        # KataGo T2-4 Optimistic Policy head on detached trunk features (0.0 trunk drift!)
        self.opt_pol_tail = nn.Sequential(nn.Linear(ph, ph // 2), nn.SiLU(), nn.Linear(ph // 2, 1))

        self.register_buffer("action_word_ids", torch.tensor(encode.ACTION_WORD_IDS, dtype=torch.long))
        slot_verbs_list = [
            encode.ACT_WORD_ID,
            encode.XTOKEN_WORD_ID,
            encode.WORD_INDEX["upgrade"],
            encode.WORD_INDEX["clever"],
            encode.WORD_INDEX["multiplier"],
        ]
        self.register_buffer("slot_target_verbs", torch.tensor(slot_verbs_list, dtype=torch.long))
        # Tiny 216-entry L1 lookup tables replacing broadcast compare + argmax kernels on M options!
        w_is_verb = torch.zeros((encode.N_WORDS,), dtype=torch.bool)
        for wid in slot_verbs_list:
            w_is_verb[int(wid)] = True
        w_to_act = torch.full((encode.N_WORDS,), 5, dtype=torch.long)
        for ai, wid in enumerate(encode.ACTION_WORD_IDS):
            w_to_act[int(wid)] = ai
        self.register_buffer("_word_is_slot_verb", w_is_verb, persistent=False)
        self.register_buffer("_word_to_act_idx", w_to_act, persistent=False)
        self.action_cat = nn.Sequential(nn.Linear(c.state_dim, 128), nn.SiLU(), nn.Linear(128, 7))
        self.build_cat = nn.Sequential(nn.Linear(c.state_dim, 128), nn.SiLU(), nn.Linear(128, 13))

        # --- CB-3 + HR-3 Patched Asymmetric Privileged Critic (`V_world`) ---
        self.priv_slices = list(encode.PRIV_SLICES.values())
        self.priv_kind = nn.Embedding(len(self.priv_slices), c.card_dim)
        priv_kinds = torch.cat(
            [torch.full((sl.stop - sl.start,), k, dtype=torch.long) for k, sl in enumerate(self.priv_slices)]
        )
        self.register_buffer("priv_slot_kind", priv_kinds)
        self.priv_position = nn.Linear(1, c.card_dim)
        self.priv_in_proj = nn.Linear(c.card_dim, c.priv_dim)
        # Per-card public-context FiLM before 5-slice pooling + 10x26 SDPA Cross-Attention
        self.priv_card_film = nn.Linear(c.ce_dim, 2 * c.priv_dim)
        self.priv_cross_attn = _PrivCrossAttnBlock(c.priv_dim, c.ce_dim, num_heads=c.priv_heads)
        priv_out_dim = 2 * len(self.priv_slices) * c.priv_dim + PRIV_SCALARS
        self.priv_norm = _RMSNorm(priv_out_dim)

        val_in_dim = self._state_in + priv_out_dim
        self.val_in = nn.Linear(val_in_dim, c.val_hidden)
        self.val_shared_blocks = nn.ModuleList(
            [_SimBaSwiGLUBlock(c.val_hidden, c.val_inner) for _ in range(c.val_shared_blocks)]
        )
        # HR-3 Split final blocks: dedicated `v_search_block` vs `v_rl_block` -> 512d
        self.v_search_block = _SimBaSwiGLUBlock(c.val_hidden, c.val_inner)
        self.v_search_out = nn.Sequential(
            _RMSNorm(c.val_hidden), nn.Linear(c.val_hidden, c.val_state_dim), _RMSNorm(c.val_state_dim)
        )
        self.v_rl_block = _SimBaSwiGLUBlock(c.val_hidden, c.val_inner)
        self.v_rl_out = nn.Sequential(
            _RMSNorm(c.val_hidden), nn.Linear(c.val_hidden, c.val_state_dim), _RMSNorm(c.val_state_dim)
        )

        # 51-bin HL-Gauss heads for V_search (ExIt); V_rl supports 51-bin HL-Gauss (default) or scalar MSE
        self.v_search_win_head = _HLGaussHead(c.val_state_dim, 256, c.val_bins, c.val_min, c.val_max)
        self.v_search_mgn_head = _HLGaussHead(c.val_state_dim, 256, c.margin_bins, c.margin_min, c.margin_max)
        if self.vrl_head_type == "mse":
            self.v_rl_win_head: nn.Module = _ScalarValueHead(
                c.val_state_dim, 256, out_scale=1.0, apply_tanh=True
            )
            # Predicts `ret_mgn * 0.05` internally (`out_scale=20.0` restores raw VP units, 1:1 with Route-1 1B!)
            self.v_rl_mgn_head: nn.Module = _ScalarValueHead(
                c.val_state_dim, 256, out_scale=20.0, apply_tanh=False
            )
        else:
            self.v_rl_win_head = _HLGaussHead(c.val_state_dim, 256, c.val_bins, c.val_min, c.val_max)
            self.v_rl_mgn_head = _HLGaussHead(c.val_state_dim, 256, c.margin_bins, c.margin_min, c.margin_max)
        self.aux_inc_world = nn.Sequential(nn.Linear(c.val_state_dim, 128), nn.SiLU(), nn.Linear(128, INC_AUX_DIM))
        self.aux_binary = nn.Sequential(nn.Linear(c.val_state_dim, 128), nn.SiLU(), nn.Linear(128, 16))

        # --- Physically Isolated Zero-Leak `V_obs` (`obs_value_trunk`) ---
        self.obs_phase_proj = nn.Linear(5, 32)
        obs_in_dim = self._state_in + 32
        self.obs_in = nn.Linear(obs_in_dim, c.obs_hidden)
        self.obs_blocks = nn.ModuleList(
            [_SimBaSwiGLUBlock(c.obs_hidden, c.obs_inner, dropout=c.obs_dropout) for _ in range(c.obs_blocks)]
        )
        self.obs_out = nn.Sequential(
            _RMSNorm(c.obs_hidden), nn.Linear(c.obs_hidden, c.val_state_dim), _RMSNorm(c.val_state_dim)
        )
        self.obs_win_head = _HLGaussHead(
            c.val_state_dim, 256, c.val_bins, c.val_min, c.val_max, dropout=c.obs_dropout
        )
        self.obs_mgn_head = _HLGaussHead(
            c.val_state_dim, 256, c.margin_bins, c.margin_min, c.margin_max, dropout=c.obs_dropout
        )
        self.aux_inc_obs = nn.Sequential(nn.Linear(c.val_state_dim, 128), nn.SiLU(), nn.Linear(128, INC_AUX_DIM))
        self.obs_belief_final_head = nn.Linear(c.val_state_dim, c.belief_final_dim)

        if c.small_policy_init:
            self._apply_small_init()

    def _apply_small_init(self) -> None:
        with torch.no_grad():
            for head in (self.pol_tail, self.opt_pol_tail, self.action_cat, self.build_cat):
                head[-1].weight.mul_(0.05)
                head[-1].bias.zero_()
            nn.init.zeros_(self.pol_opt_gate.weight)
            nn.init.zeros_(self.opt_rel_up.weight)
            for h_mod in (
                self.v_search_win_head,
                self.v_search_mgn_head,
                self.v_rl_win_head,
                self.v_rl_mgn_head,
                self.obs_win_head,
                self.obs_mgn_head,
            ):
                h_mod.net[-1].weight.mul_(0.1)
                h_mod.net[-1].bias.zero_()
            for seq in (self.aux_inc_world, self.aux_binary, self.aux_inc_obs):
                seq[-1].weight.mul_(0.1)
                seq[-1].bias.zero_()
            self.obs_belief_final_head.weight.mul_(0.1)
            self.obs_belief_final_head.bias.zero_()

    # --- Fast eval-only static table folding (0 state_dict keys added, auto-clears on train(True)) ---
    def train(self, mode: bool = True):
        if mode:
            self._fast_infer_cache = None
        return super().train(mode)

    def disable_fast_inference(self) -> None:
        self._fast_infer_cache = None

    @torch.no_grad()
    def enable_fast_inference(self, *, use_bf16: bool = True) -> None:
        if self.training:
            raise RuntimeError("enable_fast_inference() requires model.eval() mode")
        dev = self.card_id.weight.device
        w_dt = self.card_id.weight.dtype
        dt = torch.bfloat16 if (use_bf16 and dev.type == "cuda") else torch.float32

        cards = (
            self.card_id.weight.detach().to(w_dt)
            + self.card_printed(self.card_features.to(w_dt)).to(w_dt)
        ) * self._card_nonzero_mask.to(w_dt)

        wa = self.map_cell_actor.weight.detach()
        wa_d = wa[:, :MAP_DYN_V21].to(dt).contiguous()
        wa_b = wa[:, MAP_DYN_V21:].to(w_dt)
        ba = self.map_cell_actor.bias.detach().to(w_dt)
        bp_actor = (
            F.linear(self.board_table.to(w_dt), wa_b, ba) + self.map_cell_pos_actor.detach().to(w_dt).unsqueeze(0)
        )
        # Fold v19_actor_proj directly into per-board static bias!
        v19_a = self.v19_actor_proj(self.v19_board_table.to(w_dt)).unsqueeze(1)
        bp_actor = (bp_actor + v19_a).reshape(self.board_table.shape[0], -1).to(dt).contiguous()

        wo = self.map_cell_opp.weight.detach()
        wo_d = wo[:, :MAP_DYN_V21].to(dt).contiguous()
        wo_b = wo[:, MAP_DYN_V21:].to(w_dt)
        bo = self.map_cell_opp.bias.detach().to(w_dt)
        bp_opp = (
            F.linear(self.board_table.to(w_dt), wo_b, bo) + self.map_cell_pos_opp.detach().to(w_dt).unsqueeze(0)
        )
        v19_o = self.v19_opp_proj(self.v19_board_table.to(w_dt)).unsqueeze(1)
        bp_opp = (bp_opp + v19_o).reshape(self.board_table.shape[0], -1).to(dt).contiguous()

        opt_cell_w = self.opt_cell_id.weight.detach().to(dt)
        opt_cell_w_pad0 = torch.zeros((encode.N_CELLS + 1, opt_cell_w.shape[1]), device=dev, dtype=dt)
        opt_cell_w_pad0[: encode.N_CELLS].copy_(opt_cell_w[: encode.N_CELLS])

        word_w_f = self.word.weight.detach().to(w_dt)
        word_w_f = word_w_f.clone()
        word_w_f[0].zero_()
        opt_w0_folded = F.linear(word_w_f, self.opt_w0.weight.detach().to(w_dt)).to(dt).contiguous()
        opt_w0_folded[0].zero_()
        opt_warg_folded = F.linear(word_w_f, self.opt_warg.weight.detach().to(w_dt)).to(dt).contiguous()
        opt_warg_folded[0].zero_()

        set_kind_w_pad = torch.zeros((self._n_set_slices + 1, self.cfg.card_dim), device=dev, dtype=dt)
        set_kind_w_pad[: self._n_set_slices].copy_(self.set_kind.weight.detach()[: self._n_set_slices].to(dt))

        self._fast_infer_cache = {
            "dtype": dt,
            "device": dev,
            "cards": cards.to(dt).contiguous(),
            "wa_d": wa_d,
            "bp_actor": bp_actor,
            "wo_d": wo_d,
            "bp_opp": bp_opp,
            "word_w": word_w_f.to(dt).contiguous(),
            "opt_w0_folded": opt_w0_folded,
            "opt_warg_folded": opt_warg_folded,
            "set_kind_w_pad": set_kind_w_pad,
            "v19_board_w": self.v19_board_table.to(dt).contiguous(),
            "v19_mask": self._v19_scalar_mask.to(dt).contiguous(),
            "adj1": self.hex_adj1.to(dt).contiguous(),
            "rbf_pool_8": self.rbf_pool_8.to(dt).contiguous(),
            "rbf_back_8": self.rbf_back_8.to(dt).contiguous(),
            "rbf_pool_2": self.rbf_pool_2.to(dt).contiguous(),
            "opt_cell_w_pad0": opt_cell_w_pad0,
            "opt_card_role": self.opt_card_role.detach().to(dt).contiguous(),
            "cell_back_scale": torch.tanh(self.cell_back_ls.detach().float()).to(dt).contiguous(),
            "card_rb_scale": torch.tanh(self.card_rb_ls.detach().float()).to(dt).contiguous(),
            "hex_ls_scales": [torch.tanh(lyr.ls.detach().float()).to(dt).contiguous() for lyr in self.hex_layers],
            "priv_kind_w": self.priv_kind.weight.detach().to(dt).contiguous(),
        }

    # --- Strict fail-closed 3-slab / dict unpacker ---
    def _unpack_public(
        self, batch: dict[str, Any], pack_len: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Unpack 3-slab public batch (or validated unpacked dict) with zero hidden reads."""
        if "fp16_slab" in batch:
            fp16 = _as_fp16_tensor(batch["fp16_slab"])
            if fp16.ndim != 2 or fp16.shape[1] < FP16_STATE_HEADER + SET_EXTRA_V21:
                raise ValueError(f"strict_v21_inputs: invalid fp16_slab shape {tuple(fp16.shape)}")
            b = int(fp16.shape[0])
            rem = int(fp16.shape[1]) - FP16_STATE_HEADER
            if rem % SET_EXTRA_V21 != 0:
                raise ValueError(f"strict_v21_inputs: fp16_slab tail {rem} not divisible by {SET_EXTRA_V21}")
            pk = rem // SET_EXTRA_V21

            int_slab = batch.get("int_slab")
            if not isinstance(int_slab, dict) or "u8_slab" not in int_slab or "i16_slab" not in int_slab:
                raise ValueError("strict_v21_inputs: missing required int_slab.{u8_slab,i16_slab}")
            u8 = int_slab["u8_slab"]
            i16 = int_slab["i16_slab"]
            if u8.shape != (b, INT_MAP_DYN_BYTES + pk):
                raise ValueError(f"strict_v21_inputs: int_slab.u8_slab shape {tuple(u8.shape)} != ({b}, {INT_MAP_DYN_BYTES + pk})")
            if i16.shape != (b, 4 + pk):
                raise ValueError(f"strict_v21_inputs: int_slab.i16_slab shape {tuple(i16.shape)} != ({b}, {4 + pk})")

            scalars_v21 = fp16[:, 0:SCALARS_V21_DIM]
            action_slots = fp16[:, SCALARS_V21_DIM : SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM].view(
                b, ACTION_SLOTS_SEATS, ACTION_SLOTS_COUNT, ACTION_SLOT_FEAT_DIM
            )
            pub_history_v2 = fp16[:, SCALARS_V21_DIM + ACTION_SLOTS_V21_DIM : FP16_STATE_HEADER]
            packed_set_extras = fp16[:, FP16_STATE_HEADER:].view(b, pk, SET_EXTRA_V21)

            maps_dyn = u8[:, :INT_MAP_DYN_BYTES].view(b, self.max_seats, encode.N_CELLS, MAP_DYN_V21)
            packed_slot_kind = u8[:, INT_MAP_DYN_BYTES:]
            context = i16[:, 0:2]
            maps_bid = i16[:, 2:4]
            packed_card_ids = i16[:, 4:]
        else:
            req = (
                "scalars_v21",
                "action_slots",
                "pub_history_v2",
                "packed_card_ids",
                "packed_set_extras",
                "packed_slot_kind",
                "maps_dyn",
                "maps_bid",
                "context",
            )
            for k in req:
                if k not in batch or batch[k] is None:
                    raise ValueError(f"strict_v21_inputs: missing required public tensor '{k}'")
            scalars_v21 = _as_fp16_tensor(batch["scalars_v21"])
            action_slots = _as_fp16_tensor(batch["action_slots"])
            pub_history_v2 = _as_fp16_tensor(batch["pub_history_v2"])
            packed_card_ids = batch["packed_card_ids"]
            packed_set_extras = _as_fp16_tensor(batch["packed_set_extras"])
            packed_slot_kind = batch["packed_slot_kind"]
            maps_dyn = batch["maps_dyn"]
            maps_bid = batch["maps_bid"]
            context = batch["context"]
            b = int(scalars_v21.shape[0])
            pk = int(packed_card_ids.shape[1])
            if scalars_v21.shape != (b, SCALARS_V21_DIM):
                raise ValueError(f"strict_v21_inputs: scalars_v21 {tuple(scalars_v21.shape)} != ({b}, {SCALARS_V21_DIM})")
            if action_slots.shape != (b, ACTION_SLOTS_SEATS, ACTION_SLOTS_COUNT, ACTION_SLOT_FEAT_DIM):
                raise ValueError(f"strict_v21_inputs: action_slots shape {tuple(action_slots.shape)}")
            if pub_history_v2.shape != (b, PUB_HISTORY_V2_DIM):
                raise ValueError(f"strict_v21_inputs: pub_history_v2 shape {tuple(pub_history_v2.shape)}")
            if packed_set_extras.shape != (b, pk, SET_EXTRA_V21):
                raise ValueError(f"strict_v21_inputs: packed_set_extras shape {tuple(packed_set_extras.shape)}")
            if maps_dyn.shape != (b, self.max_seats, encode.N_CELLS, MAP_DYN_V21):
                raise ValueError(f"strict_v21_inputs: maps_dyn shape {tuple(maps_dyn.shape)}")

        if pack_len is not None and pk > pack_len:
            packed_card_ids = packed_card_ids[:, :pack_len]
            packed_set_extras = packed_set_extras[:, :pack_len]
            packed_slot_kind = packed_slot_kind[:, :pack_len]

        return {
            "scalars_v21": scalars_v21,
            "action_slots": action_slots,
            "pub_history_v2": pub_history_v2,
            "packed_card_ids": packed_card_ids,
            "packed_set_extras": packed_set_extras,
            "packed_slot_kind": packed_slot_kind,
            "maps_dyn": maps_dyn,
            "maps_bid": maps_bid,
            "context": context,
        }

    def _unpack_options(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if "opt_slab" in batch and batch["opt_slab"] is not None:
            oslab = batch["opt_slab"]
            opt_fp16 = _as_fp16_tensor(oslab["fp16"])
            oi16 = oslab["i16_slab"]
            ou8 = oslab["u8_slab"]
            if opt_fp16.ndim != 2 or opt_fp16.shape[1] != OPT_NUMBERS_V21:
                raise ValueError(f"strict_v21_inputs: opt_slab.fp16 shape {tuple(opt_fp16.shape)}")
            return {
                "option_numbers": opt_fp16,
                "option_words": oi16[:, 0:3],
                "option_cards": oi16[:, 3:8],
                "option_packed_slots": oi16[:, 8:13],
                "option_cell_ids": ou8[:, 0:5],
                "option_build_cat": ou8[:, 5],
                "counts": oslab["counts"],
                "owner": oslab["owner"],
            }
        req = (
            "option_numbers",
            "option_words",
            "option_cards",
            "option_packed_slots",
            "option_cell_ids",
            "option_build_cat",
            "counts",
            "owner",
        )
        for k in req:
            if k not in batch or batch[k] is None:
                raise ValueError(f"strict_v21_inputs: missing required option tensor '{k}'")
        opt_num = _as_fp16_tensor(batch["option_numbers"])
        if opt_num.ndim != 2 or opt_num.shape[1] != OPT_NUMBERS_V21:
            raise ValueError(f"strict_v21_inputs: option_numbers shape {tuple(opt_num.shape)}")
        return {
            "option_numbers": opt_num,
            "option_words": batch["option_words"],
            "option_cards": batch["option_cards"],
            "option_packed_slots": batch["option_packed_slots"],
            "option_cell_ids": batch["option_cell_ids"],
            "option_build_cat": batch["option_build_cat"],
            "counts": batch["counts"],
            "owner": batch["owner"],
        }

    def _unpack_priv(self, batch: dict[str, Any], b: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if "priv_slab" in batch and batch["priv_slab"] is not None:
            ps = batch["priv_slab"]
            priv_sets = ps["priv_sets"]
            pfp = _as_fp16_tensor(ps["priv_fp16_slab"])
            if priv_sets.shape != (b, PRIV_SLOTS) or pfp.shape != (b, PRIV_FP16_STRIDE):
                raise ValueError(
                    f"strict_v21_inputs: invalid priv_slab shapes {tuple(priv_sets.shape)}, {tuple(pfp.shape)}"
                )
            return priv_sets, pfp[:, :PRIV_SLOTS].unsqueeze(-1), pfp[:, PRIV_SLOTS:PRIV_FP16_STRIDE]
        for k in ("priv_sets", "priv_positions", "priv_scalars"):
            if k not in batch or batch[k] is None:
                raise ValueError(f"strict_v21_inputs: privileged V_world requires '{k}'")
        psets = batch["priv_sets"]
        ppos = _as_fp16_tensor(batch["priv_positions"])
        psc = _as_fp16_tensor(batch["priv_scalars"])
        if psets.shape != (b, PRIV_SLOTS) or psc.shape != (b, PRIV_SCALARS):
            raise ValueError("strict_v21_inputs: invalid priv_* shapes")
        if ppos.ndim == 2:
            ppos = ppos.unsqueeze(-1)
        return psets, ppos, psc

    # --- Public Encoder (ZERO priv_* access!) ---
    def _pool_packed_slices(
        self, card_tok: torch.Tensor, slot_kind: torch.Tensor, kind_oh: torch.Tensor
    ) -> torch.Tensor:
        """Zero-broadcast O(B*L*D) mean+amax slice pooling via `scatter_reduce` (eliminates 268MB alloc!)."""
        b, _l, d = card_tok.shape
        n_sl = self._n_set_slices
        cnt = kind_oh.sum(dim=1)  # [B, 8]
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

    def encode_public(
        self, batch: dict[str, Any], pack_len: int | None = None
    ) -> tuple[
        torch.Tensor,  # cards [300, D_card]
        torch.Tensor,  # card_tok [B, L, D_card]
        torch.Tensor,  # inputs [B, state_in]
        torch.Tensor,  # actor_cells [B, 58, D_cell]
        torch.Tensor,  # ce_tokens [B, 26, D_ce]
        dict[str, torch.Tensor],  # unpacked public dict
    ]:
        pub = self._unpack_public(batch, pack_len=pack_len)
        ad = _act_dtype(self.card_id.weight.dtype)
        dev = self.card_id.weight.device
        fc = self._fast_infer_cache if (not self.training) else None
        if fc is None or fc["dtype"] != ad or fc["device"] != dev:
            fc = None

        cards = (
            fc["cards"]
            if fc is not None
            else (self.card_id.weight.to(ad) + self.card_printed(self.card_features.to(ad)).to(ad))
            * self._card_nonzero_mask.to(ad)
        )

        p_ids = pub["packed_card_ids"].long()
        p_ext = pub["packed_set_extras"].to(ad)
        p_kind = pub["packed_slot_kind"].long().clamp(0, self._n_set_slices)
        b, l_len = p_ids.shape
        present = p_ids > 0
        pres_f = present.unsqueeze(-1).to(ad)

        kind_oh = F.one_hot(p_kind, self._n_set_slices + 1)[..., : self._n_set_slices].to(ad)
        if fc is not None:
            kind_emb = F.embedding(p_kind, fc["set_kind_w_pad"])
        else:
            kind_emb = F.embedding(p_kind, self.set_kind.weight.to(ad), padding_idx=self._n_set_slices)
        tok = (_embed_pad0_fast(p_ids, cards) + self.card_context(p_ext).to(ad) + kind_emb) * pres_f

        # 1. Card CountSetV4 Layer 1
        mask_inv = ~present.unsqueeze(1)
        # Capture w_read for zero-overhead board-aware readback!
        h_n = self.set_block.norm1(tok) if self.set_block.norm1 is not None else tok
        qrv = self.set_block.qrv(h_n)
        k_w = self.set_block.k_w
        k_m = self.set_block.k_m
        qw_t = qrv[:, :, :k_w].transpose(1, 2)
        q_read = qrv[:, :, k_w : k_w + k_m]
        v = qrv[:, :, k_w + k_m :] * pres_f
        w_mean = F.softmax(qw_t[:, :k_m, :].masked_fill(mask_inv, -1e4), dim=-1).to(v.dtype)
        w_cnt = torch.sigmoid(qw_t[:, k_m:, :]).to(v.dtype) * 0.25
        syn_both = torch.bmm(torch.cat([w_mean, w_cnt], dim=1), v)  # [B, 16, 128]
        syn_1 = syn_both[:, :k_m, :] + self.set_block.syn_mix(syn_both.reshape(b, k_w * self.cfg.card_dim)).view(
            b, k_m, self.cfg.card_dim
        )
        w_read = F.softmax(q_read, dim=-1).to(syn_1.dtype)
        if self._norm_v2:
            # Exact `_CountSetAttnBlock.forward()` parity: residual `h_n + bmm` + `F.silu` nonlinearity
            h_ctx = h_n + torch.bmm(w_read, syn_1)
            card_tok_1 = (tok + self.set_block.ff_out(F.silu(h_ctx))) * pres_f
        else:
            card_tok_1 = (tok + self.set_block.ff_out(torch.bmm(w_read, syn_1))) * pres_f

        # Quick hand_pooled for hex_film (slice 0 = hand)
        hand_k = kind_oh[:, :, 0:1].transpose(1, 2)  # [B, 1, L]
        hand_mean = torch.bmm(hand_k, card_tok_1).squeeze(1) / hand_k.sum(dim=2).clamp_min(1.0)
        hand_max = (
            card_tok_1.masked_fill(kind_oh[:, :, 0:1] < 0.5, -1e4).amax(dim=1).clamp_min(-10.0)
            * (kind_oh[:, :, 0].sum(dim=1, keepdim=True) > 0).to(ad)
        )
        hand_pooled = torch.cat([hand_mean, hand_max], dim=1)  # [B, 256]

        # Public scalars + v19 + action_slots + pub_history_v2 + context
        scalars_raw = pub["scalars_v21"].to(ad)
        bids = pub["maps_bid"].long().clamp_min(0)
        v19_bt = fc["v19_board_w"] if fc is not None else self.v19_board_table.to(ad)
        v19_sm = fc["v19_mask"] if fc is not None else self._v19_scalar_mask.to(ad)
        v19_seat = F.embedding(bids, v19_bt)  # [B, 2, 35]
        v19_flat = v19_seat.reshape(b, -1)    # [B, 70]
        # Mask isolated 2x25 map one-hot inside legacy prefix [0..493] in a single elementwise mul!
        scalars_v21 = scalars_raw * v19_sm
        action_slots = pub["action_slots"].to(ad)  # [B, 2, 5, 16]
        pub_hist = pub["pub_history_v2"].to(ad)    # [B, 130]
        word_w = fc["word_w"] if fc is not None else self.word.weight.to(ad)
        context_emb = F.embedding(pub["context"].long(), word_w, padding_idx=0).flatten(1)  # [B, 64]

        # 2. FastHexEncoder (Asymmetric Seat 0: 3L gated 1-hop; Seat 1: 1L 32d)
        adj1 = fc["adj1"] if fc is not None else self.hex_adj1.to(ad)
        maps_dyn = pub["maps_dyn"].to(ad)  # [B, 2, 58, 23]

        # Full-context FiLM for Seat 0
        film_in = torch.cat(
            [scalars_v21, v19_flat, pub_hist, action_slots[:, 0].reshape(b, -1), hand_pooled], dim=1
        )
        hf = self.hex_film_mlp(self.hex_film_norm(film_in)).view(b, self.cfg.hex_layers, 2, self.cfg.map_cell_dim)
        fg_all_p1 = 1.0 + 0.5 * torch.tanh(hf[:, :, 0, :].float()).to(ad)
        fb_all = torch.tanh(hf[:, :, 1, :].float()).to(ad)

        if fc is not None:
            bp_a = F.embedding(bids[:, 0], fc["bp_actor"]).view(b, encode.N_CELLS, self.cfg.map_cell_dim)
            ha = F.silu(F.linear(maps_dyn[:, 0], fc["wa_d"]) + bp_a)
            bp_o = F.embedding(bids[:, 1], fc["bp_opp"]).view(b, encode.N_CELLS, self.cfg.opp_cell_dim)
            ho = F.silu(F.linear(maps_dyn[:, 1], fc["wo_d"]) + bp_o)
        else:
            wa = self.map_cell_actor.weight.to(ad)
            bp_a_tbl = (
                F.linear(self.board_table.to(ad), wa[:, MAP_DYN_V21:], self.map_cell_actor.bias.to(ad))
                + self.map_cell_pos_actor.to(ad).unsqueeze(0)
                + self.v19_actor_proj(self.v19_board_table.to(ad)).unsqueeze(1)
            ).reshape(self.board_table.shape[0], -1)
            bp_a = F.embedding(bids[:, 0], bp_a_tbl).view(b, encode.N_CELLS, self.cfg.map_cell_dim)
            ha = F.silu(F.linear(maps_dyn[:, 0], wa[:, :MAP_DYN_V21]) + bp_a)

            wo = self.map_cell_opp.weight.to(ad)
            bp_o_tbl = (
                F.linear(self.board_table.to(ad), wo[:, MAP_DYN_V21:], self.map_cell_opp.bias.to(ad))
                + self.map_cell_pos_opp.to(ad).unsqueeze(0)
                + self.v19_opp_proj(self.v19_board_table.to(ad)).unsqueeze(1)
            ).reshape(self.board_table.shape[0], -1)
            bp_o = F.embedding(bids[:, 1], bp_o_tbl).view(b, encode.N_CELLS, self.cfg.opp_cell_dim)
            ho = F.silu(F.linear(maps_dyn[:, 1], wo[:, :MAP_DYN_V21]) + bp_o)

        hex_ls_list = fc["hex_ls_scales"] if fc is not None else None
        for li, lyr in enumerate(self.hex_layers):
            ha = lyr(
                ha,
                adj1,
                fg_all_p1[:, li : li + 1, :],
                fb_all[:, li : li + 1, :],
                ls_scale=hex_ls_list[li] if hex_ls_list is not None else None,
            )
        actor_cells = self.map_out_norm_actor(ha)  # [B, 58, 64]
        opp_cells = self.map_out_norm_opp(self.hex_opp_layer(ho, adj1))  # [B, 58, 32]

        # 8+2 deterministic 2D-RBF spatial sector pooling (pure 2D F.linear GEMM, ZERO 3D broadcast!)
        rbf_p8 = fc["rbf_pool_8"] if fc is not None else self.rbf_pool_8.to(ad)
        rbf_b8 = fc["rbf_back_8"] if fc is not None else self.rbf_back_8.to(ad)
        rbf_p2 = fc["rbf_pool_2"] if fc is not None else self.rbf_pool_2.to(ad)
        actor_sec = F.linear(actor_cells.transpose(1, 2), rbf_p8).transpose(1, 2)  # [B, 8, 64]
        opp_sec = F.linear(opp_cells.transpose(1, 2), rbf_p2).transpose(1, 2)      # [B, 2, 32]

        # 3. Cross-Entity Transformer (T=26 static tokens, D=128, H=2 head_dim=64)
        t_syn = self.syn_to_ce(
            syn_both.reshape(b, self.cfg.ce_syn_tokens, self._syn_group_sz * self.cfg.card_dim)
        )
        t_asec = self.ce_asec_in(actor_sec)
        t_osec = self.ce_osec_in(opp_sec)
        t_me_sl = self.ce_me_slot_in(action_slots[:, 0])
        t_opp_sl = self.ce_opp_slot_in(action_slots[:, 1].reshape(b, -1)).unsqueeze(1)
        t_glob = self.ce_glob_in(
            self.ce_glob_norm_in(torch.cat([scalars_v21, v19_flat, context_emb], dim=1))
        ).unsqueeze(1)
        t_hist = self.ce_hist_in(self.ce_hist_norm_in(pub_hist)).unsqueeze(1)

        ce_x = self.ce_in_norm(
            torch.cat([t_syn, t_asec, t_osec, t_me_sl, t_opp_sl, t_glob, t_hist], dim=1)
        ) + self.ce_slot_pos.to(ad)
        for blk in self.ce_blocks:
            ce_x = blk(ce_x)

        ce_syn_out = ce_x[:, 0 : self.cfg.ce_syn_tokens]
        ce_asec_out = ce_x[:, self.cfg.ce_syn_tokens : self.cfg.ce_syn_tokens + self.cfg.num_actor_sectors]
        ce_glob_out = ce_x[:, -2]
        ce_hist_out = ce_x[:, -1]

        # 4. Bidirectional Feedback (Sectors -> actor_cells via 2D F.linear; Board/Action -> card_tok)
        sec_back = self.ce_sec_to_cell(ce_asec_out)  # [B, 8, 64]
        cell_delta = F.linear(sec_back.transpose(1, 2), rbf_b8).transpose(1, 2)  # [B, 58, 64]
        cb_scale = fc["cell_back_scale"] if fc is not None else torch.tanh(self.cell_back_ls.float()).to(ad)
        actor_cells = actor_cells + cb_scale * cell_delta

        rb_syn = self.ce_to_card_proj(
            self.ce_to_card_slot(ce_syn_out.transpose(1, 2)).transpose(1, 2)
        )  # [B, k_m, D_card]
        card_rb = torch.bmm(w_read, rb_syn)
        crb_scale = fc["card_rb_scale"] if fc is not None else torch.tanh(self.card_rb_ls.float()).to(ad)
        card_tok = (card_tok_1 + crb_scale * card_rb) * pres_f
        if self.card_tok_out_norm is not None:
            card_tok = self.card_tok_out_norm(card_tok) * pres_f

        # 5. Assemble public `inputs` [B, state_in]
        pooled_sets = self._pool_packed_slices(card_tok, p_kind, kind_oh)
        syn_w = F.softmax(self.ce_syn_pool_q(ce_syn_out).squeeze(-1), dim=-1).to(ad)
        syn_pool = torch.bmm(syn_w.unsqueeze(1), ce_syn_out).squeeze(1)
        sec_flat_ce = self.ce_sec_readout(ce_asec_out).reshape(b, -1)
        ce_summary = self.ce_summary_norm(
            self.ce_summary_proj(torch.cat([sec_flat_ce, syn_pool, ce_glob_out, ce_hist_out], dim=1))
        )
        actor_sec_flat = self.actor_sec_flat_proj(actor_sec).reshape(b, -1)
        opp_sec_flat = opp_sec.reshape(b, -1)

        inputs = self.input_norm(
            torch.cat(
                [
                    scalars_v21,
                    v19_flat,
                    pub_hist,
                    action_slots.reshape(b, -1),
                    pooled_sets,
                    actor_sec_flat,
                    opp_sec_flat,
                    ce_summary,
                    context_emb,
                ],
                dim=1,
            )
        )
        return cards, card_tok, inputs, actor_cells, ce_x, pub

    def run_policy_trunk(self, inputs: torch.Tensor) -> torch.Tensor:
        h = self.pol_in(inputs)
        for blk in self.pol_blocks:
            h = blk(h)
        return self.pol_out_norm2(self.pol_out(self.pol_out_norm1(h)))

    def score_options_v3(
        self,
        opt: dict[str, torch.Tensor],
        pub: dict[str, torch.Tensor],
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        *,
        compute_opt_pol: bool = True,
        flat_tok_pad0: torch.Tensor | None = None,
        flat_cells_pad0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Role-aware + Bounded OptionFiLM + deterministic `fp32 index_add_` O(M) relative scorer."""
        ad = cards.dtype
        dev = cards.device
        b = int(state.shape[0])
        l_len = int(card_tok.shape[1])
        d_card = int(card_tok.shape[2])
        fc = self._fast_infer_cache if (not self.training) else None
        if fc is None or fc["dtype"] != ad or fc["device"] != dev:
            fc = None

        owner = opt["owner"].long()
        counts = opt["counts"].long()
        ow = opt["option_words"].long()
        opt_cards_idx = opt["option_cards"].long()
        opt_numbers = opt["option_numbers"].to(ad)
        cell_ids = opt["option_cell_ids"].long().clamp(0, encode.N_CELLS)
        pslots = opt["option_packed_slots"].long()
        b_cat = opt["option_build_cat"].long().clamp(0, 12)
        ctx0 = pub["context"][:, 0].long()

        # Pre-folded word projections eliminate 2 M-row GEMMs in fast inference (0.0 diff!)
        if fc is not None:
            w0_proj = F.embedding(ow[:, 0], fc["opt_w0_folded"])
            warg_proj = F.embedding_bag(ow[:, 1:3], fc["opt_warg_folded"], mode="sum")
        else:
            word_w = self.word.weight.to(ad)
            w_emb = _embed_pad0_fast(ow, word_w)
            w0_proj = self.opt_w0(w_emb[:, 0])
            warg_proj = self.opt_warg(w_emb[:, 1] + w_emb[:, 2])

        # Role-aware multi-card option aggregation via fused `embedding_bag` (ZERO [M, 5, 128] alloc!)
        card_pres_bool = opt_cards_idx > 0
        if flat_tok_pad0 is None:
            flat_tok_pad0 = F.pad(card_tok.reshape(b * l_len, d_card), (0, 0, 1, 0))
        valid_slot = (pslots > 0) & card_pres_bool
        where_pad0 = torch.where(valid_slot, owner.unsqueeze(1) * l_len + pslots, 0)
        role_w = fc["opt_card_role"] if fc is not None else self.opt_card_role.to(ad)
        card_sum = (
            F.embedding_bag(opt_cards_idx, cards, mode="sum")
            + F.embedding_bag(where_pad0, flat_tok_pad0, mode="sum")
            + torch.matmul(card_pres_bool.to(ad), role_w)
        )
        if self.opt_card_norm is not None:
            has_opt_card = card_pres_bool.any(dim=1, keepdim=True).to(ad)
            card_sum = self.opt_card_norm(card_sum) * has_opt_card

        if fc is not None:
            cell_id_feat = F.embedding_bag(cell_ids, fc["opt_cell_w_pad0"], mode="sum")
        else:
            cell_id_feat = F.embedding(cell_ids, self.opt_cell_id.weight.to(ad), padding_idx=encode.N_CELLS).sum(dim=1)

        if flat_cells_pad0 is None:
            flat_cells_pad0 = F.pad(actor_cells, (0, 0, 0, 1)).reshape(b * (encode.N_CELLS + 1), self.cfg.map_cell_dim)
        cell_where = (owner.unsqueeze(1) * (encode.N_CELLS + 1) + cell_ids).reshape(-1)
        sel = F.embedding(cell_where, flat_cells_pad0).reshape(-1, 5, self.cfg.map_cell_dim)
        valid_c = cell_ids < encode.N_CELLS
        cnt_c = valid_c.sum(dim=1, keepdim=True)
        opt_cell_mean = sel.sum(dim=1) / cnt_c.clamp_min(1).to(ad)
        opt_cell_max = sel.masked_fill(~valid_c.unsqueeze(-1), -1e4).amax(dim=1).clamp_min(-10.0) * (cnt_c > 0).to(ad)

        # Rich 16d action-slot features bound to ALL action-targeting options (O(1) L1 table lookup!)
        w0, w1 = ow[:, 0], ow[:, 1]
        is_act = w0 == encode.ACT_WORD_ID
        is_xtok = w0 == encode.XTOKEN_WORD_ID
        is_slot_verb = self._word_is_slot_verb[w0]
        act_raw = self._word_to_act_idx[w1]
        has_act = act_raw < 5
        act_idx = act_raw.clamp_max(4)
        me_slots_flat = pub["action_slots"][:, 0].to(ad).reshape(b * ACTION_SLOTS_COUNT, ACTION_SLOT_FEAT_DIM)
        has_slot = is_slot_verb & has_act
        slot_feats = F.embedding(owner * ACTION_SLOTS_COUNT + act_idx, me_slots_flat) * has_slot.unsqueeze(-1).to(ad)

        dense_opt = torch.cat([opt_numbers, slot_feats, opt_cell_mean, opt_cell_max], dim=1)
        option = F.silu(
            self.opt_dense(dense_opt)
            + w0_proj
            + warg_proj
            + self.opt_card(card_sum)
            + cell_id_feat
        )
        if self.opt_out_norm is not None:
            option = self.opt_out_norm(option)

        # Bounded multiplicative OptionFiLM (natively trained from Step 0)
        state_h = self.pol_state_proj(state)
        opt_h = self.pol_opt_proj(option)
        if self.pol_state_norm is not None:
            state_h = self.pol_state_norm(state_h)
        if self.pol_opt_proj_norm is not None:
            opt_h = self.pol_opt_proj_norm(opt_h)
        h = state_h.index_select(0, owner) + opt_h
        sg = 0.5 * torch.tanh(self.pol_state_gate(state).float()).to(ad)
        og = torch.tanh(self.pol_opt_gate(self.pol_opt_gate_norm(option)).float()).to(ad)
        h = h + sg.index_select(0, owner) * og

        # Deterministic fp32 index_add_ O(M) cross-option relative context (MR-3, 64d bottleneck!)
        h_rel_in = self.opt_rel_in_norm(h) if self.opt_rel_in_norm is not None else h
        r = self.opt_rel_down(h_rel_in)
        sum_r = torch.zeros((b, self.cfg.opt_rel_dim), device=dev, dtype=torch.float32)
        sum_r.index_add_(0, owner, r.float())
        mean_r = (sum_r / counts.float().clamp_min(1.0).unsqueeze(1)).to(ad)
        h = h + self.opt_rel_up(r - mean_r.index_select(0, owner))
        h_act = F.silu(h)
        if self.pol_tail_in_norm is not None:
            h_act = self.pol_tail_in_norm(h_act)

        if self._norm_v2:
            # Explicit FP32 policy/action-Q/category head GEMMs eliminate bf16 logit cancellation (~0.01ms)
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                tail3 = self.pol_tail(h_act.float()).float()  # [M, 3]
        else:
            tail3 = self.pol_tail(h_act).float()  # [M, 3]
        raw_logits = tail3[:, 0]
        a_q_win = tail3[:, 1]
        a_q_mgn = tail3[:, 2]

        # Hierarchical 7-way turn + 13-bucket act_build factorization
        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_logits, group_id, b * 7)
        cat_present = torch.zeros(b * 7, dtype=torch.bool, device=dev).index_fill(0, group_id, True)
        cat_pres_2d = cat_present.view(b, 7)
        if self._norm_v2:
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                act_cat_logits = self.action_cat(state.float()).float()
        else:
            act_cat_logits = self.action_cat(state).float()
        cat_logp = F.log_softmax(act_cat_logits.masked_fill(~cat_pres_2d, -1e30), dim=1)
        logits_7 = cat_logp.view(-1).index_select(0, group_id) + intra_logp

        is_build_opt = (ctx0 == encode.CTX_ACT_BUILD_ID).index_select(0, owner)
        b_group = owner * 13 + b_cat
        b_intra = log_probabilities(raw_logits, b_group, b * 13)
        b_present = torch.zeros(b * 13, dtype=torch.bool, device=dev).index_fill(0, b_group, True)
        b_pres_2d = b_present.view(b, 13)
        if self._norm_v2:
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                bld_cat_logits = self.build_cat(state.float()).float()
        else:
            bld_cat_logits = self.build_cat(state).float()
        b_cat_logp = F.log_softmax(bld_cat_logits.masked_fill(~b_pres_2d, -1e30), dim=1)
        logits_13 = b_cat_logp.view(-1).index_select(0, b_group) + b_intra

        logp = torch.where(is_build_opt, logits_13, logits_7)

        out_d: dict[str, torch.Tensor] = {
            "logp": logp,
            "raw_logits": raw_logits,
            "a_q_win": a_q_win,
            "a_q_mgn": a_q_mgn,
            "owner": owner,
        }
        if compute_opt_pol:
            if self._norm_v2:
                with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                    opt_raw_logits = self.opt_pol_tail(h_act.detach().float()).squeeze(1).float()
            else:
                opt_raw_logits = self.opt_pol_tail(h_act.detach()).squeeze(1).float()
            out_d["opt_raw_logits"] = opt_raw_logits
            out_d["opt_logp"] = log_probabilities(opt_raw_logits, owner, b)
        return out_d

    # --- CB-3 + HR-3 Patched Asymmetric Privileged Critic (`V_world`) ---
    def _encode_priv_critic_shared(
        self,
        batch: dict[str, Any],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        ce_tokens: torch.Tensor,
    ) -> torch.Tensor:
        b = int(inputs.shape[0])
        ad = cards.dtype
        s_g = float(self.cfg.val_enc_grad_scale)
        if s_g <= 0.0:
            inputs_v = inputs.detach()
            cards_v = cards.detach()
            ce_v = ce_tokens.detach()
        elif s_g >= 1.0:
            inputs_v, cards_v, ce_v = inputs, cards, ce_tokens
        else:
            inputs_v = s_g * inputs + (1.0 - s_g) * inputs.detach()
            cards_v = s_g * cards + (1.0 - s_g) * cards.detach()
            ce_v = s_g * ce_tokens + (1.0 - s_g) * ce_tokens.detach()

        fc = self._fast_infer_cache if (not self.training) else None
        if fc is None or fc["dtype"] != ad or fc["device"] != cards.device:
            fc = None
        p_sets, p_pos, p_sc = self._unpack_priv(batch, b)
        p_sets_l = p_sets.long()
        present = (p_sets_l > 0).unsqueeze(-1)
        pres_f = present.to(ad)
        pk_w = fc["priv_kind_w"] if fc is not None else self.priv_kind.weight.to(ad)
        priv_raw = (
            _embed_pad0_fast(p_sets_l, cards_v)
            + F.embedding(self.priv_slot_kind, pk_w)
            + self.priv_position(p_pos.to(ad)).to(ad)
        ) * pres_f
        priv_tok = self.priv_in_proj(priv_raw)
        # Per-card public-context FiLM conditioning BEFORE 5-slice mean+max pooling
        pf_g, pf_b = self.priv_card_film(ce_v[:, -2]).chunk(2, dim=-1)
        priv_tok = (
            priv_tok * (1.0 + 0.5 * torch.tanh(pf_g.float()).to(ad).unsqueeze(1))
            + torch.tanh(pf_b.float()).to(ad).unsqueeze(1)
        ) * pres_f

        pooled_parts: list[torch.Tensor] = []
        for sl in self.priv_slices:
            sub = priv_tok[:, sl, :]
            sub_m = present[:, sl, :]
            sub_f = sub_m.to(ad)
            cnt = sub_f.sum(dim=1).clamp_min(1.0)
            mean_v = sub.sum(dim=1) / cnt
            max_v = sub.masked_fill(~sub_m, -1e4).amax(dim=1).clamp_min(-10.0) * (sub_f.sum(dim=1) > 0).to(ad)
            pooled_parts.append(mean_v)
            pooled_parts.append(max_v)
        # 10 rich privileged-zone tokens (5 slices x {mean, max}) cross-attending ALL 26 public entities!
        priv_zones = torch.stack(pooled_parts, dim=1)  # [B, 10, priv_dim]
        priv_ctx = self.priv_cross_attn(priv_zones, ce_v).reshape(b, -1)
        priv_extra = self.priv_norm(torch.cat([priv_ctx, p_sc.to(ad)], dim=1))

        h = self.val_in(torch.cat([inputs_v, priv_extra], dim=1))
        for blk in self.val_shared_blocks:
            h = blk(h)
        return h

    def run_value_head_from_shared(
        self, h_shared: torch.Tensor, value_head: str = "search"
    ) -> dict[str, torch.Tensor]:
        if value_head == "search":
            v_state = self.v_search_out(self.v_search_block(h_shared))
            v_win, v_win_logits, v_win_std = self.v_search_win_head(v_state)
            v_mgn, v_mgn_logits, v_mgn_std = self.v_search_mgn_head(v_state)
        elif value_head == "rl":
            v_state = self.v_rl_out(self.v_rl_block(h_shared))
            v_win, v_win_logits, v_win_std = self.v_rl_win_head(v_state)
            v_mgn, v_mgn_logits, v_mgn_std = self.v_rl_mgn_head(v_state)
        else:
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'search' or 'rl'")
        return {
            "v_win": v_win,
            "v_mgn": v_mgn,
            "v_win_logits": v_win_logits,
            "v_mgn_logits": v_mgn_logits,
            "val_pred": v_win,
            "mgn_pred_s": v_mgn * 0.05,
            "val_logits": v_win_logits,
            "mgn_logits": v_mgn_logits,
            "v_win_std": v_win_std,
            "v_mgn_std": v_mgn_std,
            "v_state": v_state,
            "aux_inc_world": self.aux_inc_world(v_state).float(),
            "aux_binary": self.aux_binary(v_state).float(),
        }

    # --- Public Clean Forward APIs (Required by Search & Train Contracts) ---
    def forward_policy_only(
        self, batch: dict[str, Any], pack_len: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Strictly public Policy + A_Q(s,a) + Optimistic Policy forward (ZERO priv_* access!)."""
        cards, card_tok, inputs, actor_cells, _, pub = self.encode_public(batch, pack_len=pack_len)
        state = self.run_policy_trunk(inputs)
        opt = self._unpack_options(batch)
        out = self.score_options_v3(opt, pub, cards, card_tok, state, actor_cells)
        out["state"] = state
        out["actor_cells"] = actor_cells
        return out

    def forward_joint_pqv(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
        *,
        value_head: str = "search",
    ) -> dict[str, torch.Tensor]:
        """Fused Joint `(Policy + A_Q + V_world)` forward for MCTS leaf expansion & ExIt training."""
        cards, card_tok, inputs, actor_cells, ce_tokens, pub = self.encode_public(batch, pack_len=pack_len)
        state = self.run_policy_trunk(inputs)
        h_val_shared = self._encode_priv_critic_shared(batch, cards, inputs, ce_tokens)
        val_out = self.run_value_head_from_shared(h_val_shared, value_head=value_head)
        opt = self._unpack_options(batch)
        pol_out = self.score_options_v3(opt, pub, cards, card_tok, state, actor_cells)
        pol_out.update(val_out)
        pol_out["state"] = state
        pol_out["actor_cells"] = actor_cells
        return pol_out

    def forward_value_only(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
        *,
        value_head: str = "search",
    ) -> dict[str, torch.Tensor]:
        """Privileged `V_world` forward (`value_head='search'` or `'rl'`, no option scoring)."""
        cards, _, inputs, _, ce_tokens, _ = self.encode_public(batch, pack_len=pack_len)
        h_val_shared = self._encode_priv_critic_shared(batch, cards, inputs, ce_tokens)
        return self.run_value_head_from_shared(h_val_shared, value_head=value_head)

    def forward_obs_value(
        self, batch: dict[str, Any], pack_len: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Physically isolated zero-leak `V_obs` + `aux_inc_obs` + `BeliefFinal` (ZERO priv_* access!)."""
        _, _, inputs, _, _, pub = self.encode_public(batch, pack_len=pack_len)
        ad = inputs.dtype
        phase_oh = pub["scalars_v21"][:, PHASE_ID_SLICE].to(ad)
        phase_emb = F.silu(self.obs_phase_proj(phase_oh))
        h = self.obs_in(torch.cat([inputs.detach(), phase_emb], dim=1))
        for blk in self.obs_blocks:
            h = blk(h)
        obs_state = self.obs_out(h)
        obs_win, obs_win_logits, obs_win_std = self.obs_win_head(obs_state)
        obs_mgn, obs_mgn_logits, obs_mgn_std = self.obs_mgn_head(obs_state)
        return {
            "obs_win": obs_win,
            "obs_mgn": obs_mgn,
            "obs_win_logits": obs_win_logits,
            "obs_val_logits": obs_win_logits,
            "obs_mgn_logits": obs_mgn_logits,
            "obs_win_std": obs_win_std,
            "obs_mgn_std": obs_mgn_std,
            "aux_inc_obs": self.aux_inc_obs(obs_state).float(),
            "belief_final_logits": self.obs_belief_final_head(obs_state).float(),
        }

    @property
    def val_centers(self) -> torch.Tensor:
        return self.v_search_win_head.centers

    @property
    def val_edges(self) -> torch.Tensor:
        return self.v_search_win_head.edges

    @property
    def mgn_centers(self) -> torch.Tensor:
        return self.v_search_mgn_head.centers

    @property
    def mgn_edges(self) -> torch.Tensor:
        return self.v_search_mgn_head.edges

    # --- Graph-capture helper methods (static shapes inside CUDA/HIP Graph, ragged opts outside) ---
    def graph_encode_policy_trunk(
        self,
        fp16_slab: torch.Tensor,
        int_u8_slab: torch.Tensor,
        int_i16_slab: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
        }
        cards, card_tok, inputs, actor_cells, _, pub = self.encode_public(batch)
        state = self.run_policy_trunk(inputs)
        b_pad, l_pad, d_card = card_tok.shape
        flat_tok_pad0 = F.pad(card_tok.reshape(b_pad * l_pad, d_card), (0, 0, 1, 0))
        flat_cells_pad0 = F.pad(actor_cells, (0, 0, 0, 1)).reshape(
            b_pad * (encode.N_CELLS + 1), self.cfg.map_cell_dim
        )
        return cards, card_tok, state, actor_cells, pub["action_slots"], pub["context"], flat_tok_pad0, flat_cells_pad0

    def graph_encode_joint_pqv_trunk(
        self,
        fp16_slab: torch.Tensor,
        int_u8_slab: torch.Tensor,
        int_i16_slab: torch.Tensor,
        priv_sets: torch.Tensor,
        priv_fp16_slab: torch.Tensor,
        value_head: str = "search",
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
        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
            "priv_slab": {"priv_sets": priv_sets, "priv_fp16_slab": priv_fp16_slab},
        }
        cards, card_tok, inputs, actor_cells, ce_tokens, pub = self.encode_public(batch)
        state = self.run_policy_trunk(inputs)
        h_val = self._encode_priv_critic_shared(batch, cards, inputs, ce_tokens)
        vout = self.run_value_head_from_shared(h_val, value_head=value_head)
        b_pad, l_pad, d_card = card_tok.shape
        flat_tok_pad0 = F.pad(card_tok.reshape(b_pad * l_pad, d_card), (0, 0, 1, 0))
        flat_cells_pad0 = F.pad(actor_cells, (0, 0, 0, 1)).reshape(
            b_pad * (encode.N_CELLS + 1), self.cfg.map_cell_dim
        )
        return (
            cards,
            card_tok,
            state,
            actor_cells,
            pub["action_slots"],
            pub["context"],
            flat_tok_pad0,
            flat_cells_pad0,
            vout["v_win"],
            vout["v_mgn"],
            vout["v_win_std"],
        )

    def hl_gauss_loss(
        self,
        win_logits: torch.Tensor,
        win_target: torch.Tensor,
        mgn_logits: torch.Tensor,
        mgn_target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        l_win = hl_gauss_ce_loss(
            win_logits,
            win_target,
            vmin=c.val_min,
            vmax=c.val_max,
            sigma_ratio=c.val_sigma_ratio,
            edges=self.v_search_win_head.edges,
            mask=mask,
        )
        l_mgn = hl_gauss_ce_loss(
            mgn_logits,
            mgn_target,
            vmin=c.margin_min,
            vmax=c.margin_max,
            sigma_ratio=c.margin_sigma_ratio,
            edges=self.v_search_mgn_head.edges,
            mask=mask,
        )
        return l_win, l_mgn

    def vrl_value_loss(
        self,
        out: dict[str, torch.Tensor],
        ret_win: torch.Tensor,
        ret_mgn: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `v_rl` value loss: 51-bin HL-Gauss CE (default) or 1:1 Route-1 1B scalar MSE."""
        if self.vrl_head_type == "mse":
            vw = out["v_win"].float()
            vm_s = out["mgn_pred_s"].float()
            rw = ret_win.float()
            rm_s = ret_mgn.float() * 0.05
            if mask is not None:
                m = mask.float()
                denom = m.sum().clamp_min(1.0)
                l_win = 0.5 * ((vw - rw).pow(2) * m).sum() / denom
                l_mgn = 0.5 * ((vm_s - rm_s).pow(2) * m).sum() / denom
            else:
                l_win = 0.5 * (vw - rw).pow(2).mean()
                l_mgn = 0.5 * (vm_s - rm_s).pow(2).mean()
            return l_win, l_mgn
        return self.hl_gauss_loss(
            out["val_logits"],
            ret_win.float(),
            out["mgn_logits"],
            ret_mgn.float(),
            mask=mask,
        )

    def param_summary(self) -> dict[str, int]:
        def _cnt(mods: list[nn.Module]) -> int:
            return sum(p.numel() for m in mods for p in m.parameters())

        p_set = _cnt([self.card_id, self.card_printed, self.card_context, self.set_kind, self.word, self.set_block, self.syn_to_ce, self.ce_to_card_slot, self.ce_to_card_proj]) + self.card_rb_ls.numel()
        p_hex = (
            _cnt([self.v19_actor_proj, self.v19_opp_proj, self.map_cell_actor, self.hex_film_norm, self.hex_film_mlp, self.hex_layers, self.map_out_norm_actor, self.map_cell_opp, self.hex_opp_layer, self.map_out_norm_opp, self.actor_sec_flat_proj])
            + self.map_cell_pos_actor.numel()
            + self.map_cell_pos_opp.numel()
        )
        p_ce = (
            _cnt([self.ce_asec_in, self.ce_osec_in, self.ce_me_slot_in, self.ce_opp_slot_in, self.ce_glob_norm_in, self.ce_glob_in, self.ce_hist_norm_in, self.ce_hist_in, self.ce_in_norm, self.ce_blocks, self.ce_sec_to_cell, self.ce_sec_readout, self.ce_syn_pool_q, self.ce_summary_proj, self.ce_summary_norm, self.input_norm])
            + self.ce_slot_pos.numel()
            + self.cell_back_ls.numel()
        )
        p_pol = _cnt([self.pol_in, self.pol_blocks, self.pol_out_norm1, self.pol_out, self.pol_out_norm2])
        p_opt = (
            _cnt([self.opt_dense, self.opt_w0, self.opt_warg, self.opt_card, self.opt_cell_id, self.pol_state_proj, self.pol_opt_proj, self.pol_state_gate, self.pol_opt_gate_norm, self.pol_opt_gate, self.opt_rel_down, self.opt_rel_up, self.pol_tail, self.opt_pol_tail, self.action_cat, self.build_cat])
            + self.opt_card_role.numel()
        )
        p_priv = _cnt([self.priv_kind, self.priv_position, self.priv_in_proj, self.priv_card_film, self.priv_cross_attn, self.priv_norm])
        p_val_shared = _cnt([self.val_in, self.val_shared_blocks, self.aux_inc_world, self.aux_binary])
        p_val_search = _cnt([self.v_search_block, self.v_search_out, self.v_search_win_head, self.v_search_mgn_head])
        p_val_rl = _cnt([self.v_rl_block, self.v_rl_out, self.v_rl_win_head, self.v_rl_mgn_head])
        p_obs = _cnt([self.obs_phase_proj, self.obs_in, self.obs_blocks, self.obs_out, self.obs_win_head, self.obs_mgn_head, self.aux_inc_obs, self.obs_belief_final_head])
        total = sum(p.numel() for p in self.parameters())
        pol_active = p_set + p_hex + p_ce + p_pol + p_opt
        joint_active = pol_active + p_priv + p_val_shared + p_val_search
        return {
            "set": p_set,
            "fast_hex": p_hex,
            "cross_entity": p_ce,
            "pol_trunk": p_pol,
            "opt_head": p_opt,
            "priv_attn": p_priv,
            "val_shared": p_val_shared,
            "val_search_branch": p_val_search,
            "val_rl_branch": p_val_rl,
            "obs_trunk": p_obs,
            "policy_active": pol_active,
            "joint_search_active": joint_active,
            "total": total,
        }

    def estimate_flops(self, batch_size: int = 1024, pack_len: int = 64, total_options: int = 12288) -> dict[str, float]:
        """Exact analytical GEMM/SDPA GFLOPs (2 * MACs) for PolicyOnly, ValueOnly, and Joint(P+Q+V)."""
        c = self.cfg
        B, L, M = int(batch_size), int(pack_len), int(total_options)

        def gf(r: int, k: int, n: int) -> float:
            return 2.0 * r * k * n

        def swiglu(r: int, d: int, inn: int) -> float:
            return gf(r, d, 2 * inn) + gf(r, inn, d)

        # 1. Card + CountSetV4 + factorized board-aware readback
        k_w, k_m = self.set_block.k_w, self.set_block.k_m
        f_set = (
            gf(B * L, SET_EXTRA_V21, c.card_dim)
            + gf(B * L, c.card_dim, k_w + k_m + c.card_dim)
            + 2.0 * B * k_w * L * c.card_dim
            + gf(B, k_w * c.card_dim, c.syn_mix_mult * c.card_dim)
            + gf(B, c.syn_mix_mult * c.card_dim, k_m * c.card_dim)
            + 2.0 * B * L * k_m * c.card_dim
            + gf(B * L, c.card_dim, c.card_dim)
            + gf(B * c.ce_syn_tokens, self._syn_group_sz * c.card_dim, c.ce_dim)
            + 2.0 * B * c.ce_dim * c.ce_syn_tokens * k_m
            + gf(B * k_m, c.ce_dim, c.card_dim)
            + 2.0 * B * L * k_m * c.card_dim
            + 2.0 * B * self._n_set_slices * L * c.card_dim
        )

        # 2. FastHexEncoder
        f_hex = (
            gf(B * 58, MAP_DYN_V21, c.map_cell_dim)
            + gf(B * 58, MAP_DYN_V21, c.opp_cell_dim)
            + gf(B, self.hex_film_norm.weight.numel(), 256)
            + gf(B, 256, c.hex_layers * 2 * c.map_cell_dim)
            + c.hex_layers
            * (
                gf(B * 58, c.map_cell_dim, 2 * c.map_msg_dim + c.map_cell_dim)
                + gf(B * c.map_msg_dim, 58, 58)
                + gf(B * 58, c.map_msg_dim, c.map_cell_dim)
                + gf(B, c.map_cell_dim, c.map_cell_dim)
            )
            + gf(B * 58, c.opp_cell_dim, 2 * c.opp_cell_dim)
            + gf(B * c.opp_cell_dim, 58, 58)
            + gf(B, c.opp_cell_dim, c.opp_cell_dim)
        )

        # 3. Cross-Entity Transformer + static RBF back-proj
        T = self.ce_tokens_total
        f_ce_blk = (
            gf(B * T, c.ce_dim, 3 * c.ce_dim)
            + 4.0 * B * T * T * c.ce_dim
            + gf(B * T, c.ce_dim, c.ce_dim)
            + 2.0 * gf(B * T, c.ce_dim, 2 * c.ce_dim)
        )
        f_ce = (
            c.ce_layers * f_ce_blk
            + gf(B * c.num_actor_sectors, c.ce_dim, c.map_cell_dim)
            + 2.0 * B * 58 * c.num_actor_sectors * c.map_cell_dim
        )

        # 4. Policy Trunk
        f_pol_trunk = (
            gf(B, self._state_in, c.pol_hidden)
            + c.pol_blocks * swiglu(B, c.pol_hidden, c.pol_inner)
            + gf(B, c.pol_hidden, c.state_dim)
        )

        # 5. Option Scorer v3 (with compact MR-3 64d bottleneck)
        dense_opt_in = OPT_NUMBERS_V21 + ACTION_SLOT_FEAT_DIM + 2 * c.map_cell_dim
        f_opt = (
            gf(M, dense_opt_in, c.option_dim)
            + 2.0 * gf(M, c.word_dim, c.option_dim)
            + gf(M, c.card_dim, c.option_dim)
            + 2.0 * (gf(B, c.state_dim, c.opt_head_dim) + gf(M, c.option_dim, c.opt_head_dim))
            + 2.0 * gf(M, c.opt_head_dim, c.opt_rel_dim)
            + gf(M, c.opt_head_dim, c.opt_head_dim)
            + gf(M, c.opt_head_dim, 3)
            + gf(M, c.opt_head_dim, c.opt_head_dim // 2)
        )

        # 6. CB-3 Lean Critic (Per-card FiLM + 10x26 PrivCrossAttn H=1 head_dim=64 + 2 shared + 1 split)
        n_priv_zones = 2 * len(self.priv_slices)
        f_priv = (
            gf(B * PRIV_SLOTS, c.card_dim, c.priv_dim)
            + gf(B, c.ce_dim, 2 * c.priv_dim)
            + gf(B * T, c.ce_dim, 2 * c.priv_dim)
            + gf(B * n_priv_zones, c.priv_dim, 2 * c.priv_dim)
            + 4.0 * B * n_priv_zones * T * c.priv_dim
        )
        val_in_dim = self._state_in + 2 * len(self.priv_slices) * c.priv_dim + PRIV_SCALARS
        f_val_trunk = (
            gf(B, val_in_dim, c.val_hidden)
            + (c.val_shared_blocks + 1) * swiglu(B, c.val_hidden, c.val_inner)
            + gf(B, c.val_hidden, c.val_state_dim)
            + 2.0 * (gf(B, c.val_state_dim, 256) + gf(B, 256, c.val_bins))
        )

        f_pub = f_set + f_hex + f_ce
        return {
            "set_gflops": f_set / 1e9,
            "hex_gflops": f_hex / 1e9,
            "ce_gflops": f_ce / 1e9,
            "pol_trunk_gflops": f_pol_trunk / 1e9,
            "opt_head_gflops": f_opt / 1e9,
            "priv_attn_gflops": f_priv / 1e9,
            "val_trunk_gflops": f_val_trunk / 1e9,
            "policy_only_gflops": (f_pub + f_pol_trunk + f_opt) / 1e9,
            "value_only_gflops": (f_pub + f_priv + f_val_trunk) / 1e9,
            "joint_pqv_gflops": (f_pub + f_pol_trunk + f_opt + f_priv + f_val_trunk) / 1e9,
        }


def is_arkos22_checkpoint(ckpt_or_path: str | Path | dict[str, Any]) -> bool:
    """Return True iff the checkpoint dict or file is an Arkos 2.2 (`encoder_version==21`) checkpoint."""
    if isinstance(ckpt_or_path, dict):
        ckpt = ckpt_or_path
    else:
        ckpt = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return False
    if "arkos22_schema_version" in ckpt:
        return True
    if int(ckpt.get("encoder_version", 0) or 0) == V21_ENCODER_VERSION:
        return True
    cfg = ckpt.get("cfg")
    if isinstance(cfg, dict) and int(cfg.get("encoder_version", 0) or 0) == V21_ENCODER_VERSION:
        return True
    return False


def save_arkos22_checkpoint(
    path: str | Path,
    model: Arkos22ESNet,
    *,
    ema_model: Arkos22ESNet | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save an Arkos 2.2 checkpoint with strict `arch_preset`, `encoder_version=21`, and `strict_v21_inputs=True` metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_d = model.cfg.to_dict()
    cfg_d["encoder_version"] = V21_ENCODER_VERSION
    cfg_d["strict_v21_inputs"] = True
    payload: dict[str, Any] = {
        "arkos22_schema_version": ARKOS22_SCHEMA_VERSION,
        "arch": "Arkos22ESNet",
        "arch_preset": str(model.cfg.arch_preset),
        "encoder_version": V21_ENCODER_VERSION,
        "norm_version": int(model.cfg.norm_version),
        "vrl_head_type": str(model.cfg.vrl_head_type),
        "strict_v21_inputs": True,
        "cfg": cfg_d,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if ema_model is not None:
        if isinstance(ema_model, dict):
            payload["ema_model"] = ema_model
        else:
            ema_mod = ema_model.ema if hasattr(ema_model, "ema") else ema_model
            payload["ema_model"] = {k: v.detach().cpu() for k, v in ema_mod.state_dict().items()}
            if hasattr(ema_model, "updates"):
                payload["ema_updates"] = int(getattr(ema_model, "updates", 0))
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        for k, v in extra.items():
            if k not in ("arkos22_schema_version", "encoder_version", "cfg", "model", "ema_model", "optimizer"):
                payload[k] = v
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(out_path)
    return out_path


def load_arkos22_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
    *,
    use_ema: bool = True,
    strict_v21_inputs: bool = True,
    return_raw: bool = False,
) -> tuple[Arkos22ESNet, dict[str, Any]] | tuple[Arkos22ESNet, dict[str, Any], dict[str, Any]]:
    """Fail-closed loader for Arkos 2.2 checkpoints (`base` / `wide_trunk` / `deep_hex`)."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid Arkos22 checkpoint object at {path}")
    schema = ckpt.get("arkos22_schema_version")
    if schema is not None and int(schema) != ARKOS22_SCHEMA_VERSION:
        raise ValueError(f"Arkos22 schema mismatch: got {schema}, expected {ARKOS22_SCHEMA_VERSION}")
    hdr_enc = ckpt.get("encoder_version")
    if hdr_enc is None or int(hdr_enc) != V21_ENCODER_VERSION:
        raise ValueError(
            f"Refusing non-v21 checkpoint in load_arkos22_checkpoint: header encoder_version={hdr_enc!r}"
        )
    raw_cfg = ckpt.get("cfg")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Arkos22 checkpoint missing 'cfg' dict: {path}")
    cfg_enc = raw_cfg.get("encoder_version")
    if cfg_enc is not None and int(cfg_enc) != V21_ENCODER_VERSION:
        raise ValueError(f"Arkos22 cfg encoder_version={cfg_enc!r} != {V21_ENCODER_VERSION}")
    cfg_d = dict(raw_cfg)
    if "arch_preset" not in cfg_d and ckpt.get("arch_preset") is not None:
        cfg_d["arch_preset"] = str(ckpt["arch_preset"])
    if strict_v21_inputs:
        cfg_d["strict_v21_inputs"] = True
    ema_sd = ckpt.get("ema_model") if ckpt.get("ema_model") is not None else ckpt.get("ema")
    sd = ema_sd if (use_ema and ema_sd is not None) else ckpt.get("model")
    if sd is None:
        raise ValueError(f"Arkos22 checkpoint missing 'model'/'ema_model' state_dict: {path}")
    if "norm_version" not in cfg_d:
        if ckpt.get("norm_version") is not None:
            cfg_d["norm_version"] = int(ckpt["norm_version"])
        else:
            # Auto-detect archived norm_version=1 checkpoints (e.g. Gate P1-v1/v2 ema_20M.pt)
            cfg_d["norm_version"] = 2 if (isinstance(sd, dict) and "card_tok_out_norm.weight" in sd) else 1
    if "vrl_head_type" not in cfg_d:
        if ckpt.get("vrl_head_type") is not None:
            cfg_d["vrl_head_type"] = str(ckpt["vrl_head_type"])
        elif isinstance(sd, dict) and "v_rl_win_head.net.2.weight" in sd:
            cfg_d["vrl_head_type"] = (
                "mse" if int(sd["v_rl_win_head.net.2.weight"].shape[0]) == 1 else "hl_gauss"
            )
        else:
            cfg_d["vrl_head_type"] = "hl_gauss"
    cfg = Arkos22Config.from_dict(cfg_d)
    net = Arkos22ESNet(cfg).to(dev)
    net.load_state_dict(sd, strict=True)
    meta: dict[str, Any] = {}
    if isinstance(ckpt.get("meta"), dict):
        meta.update(ckpt["meta"])
    for k, v in ckpt.items():
        if k not in ("model", "ema_model", "ema", "optimizer", "cfg", "meta"):
            meta[k] = v
    meta.update({
        "arkos22_schema_version": int(schema if schema is not None else ARKOS22_SCHEMA_VERSION),
        "arch": "Arkos22ESNet",
        "arch_preset": str(cfg.arch_preset),
        "encoder_version": V21_ENCODER_VERSION,
        "norm_version": int(cfg.norm_version),
        "vrl_head_type": str(cfg.vrl_head_type),
        "strict_v21_inputs": bool(cfg.strict_v21_inputs),
        "used_ema": bool(use_ema and ema_sd is not None),
        "cfg": cfg.to_dict(),
    })
    if "v_search_trained" in meta and meta["v_search_trained"] is not None:
        net.v_search_trained = bool(meta["v_search_trained"])
    if return_raw:
        return net, meta, ckpt
    return net, meta


__all__ = [
    "ARKOS22_SCHEMA_VERSION",
    "ARCH_PRESETS",
    "Arkos22Config",
    "Arkos22ESNet",
    "arkos22_config_from_preset",
    "is_arkos22_checkpoint",
    "save_arkos22_checkpoint",
    "load_arkos22_checkpoint",
    "V21_ENCODER_VERSION",
    "SCALARS_V21_DIM",
    "ACTION_SLOTS_V21_DIM",
    "PUB_HISTORY_V2_DIM",
    "FP16_STATE_HEADER",
    "SET_EXTRA_V21",
    "MAP_DYN_V21",
    "OPT_NUMBERS_V21",
    "hl_gauss_targets",
    "hl_gauss_ce_loss",
]
