"""Standalone De-Privileged HL-Gauss Gumbel AlphaZero Network (`ArkNovaAZNet`).

Reuses frozen static read-only tables (`card_features`, `board_table`, `hex_adjacency`, vocab IDs)
from `arknova.rl.encode` without touching any file in `python-marine-draft-20261114/`.
Key Phase 3 architectural upgrades over PPO `Net`:
  1. Physically DE-PRIVILEGED value trunk (ZERO `priv_*` inputs -> train/search 100% in-distribution).
  2. HL-Gauss distributional value head: 3-way WDL + 51-bin VP margin [-50, +50] (sigma=1.5 bins).
     Search scalar leaf value = 0.85 * (P(Win) - P(Loss)) + 0.15 * tanh(E[margin] / 20.0).
  3. Optional KataGo dense auxiliary heads (training-only, ZERO inference overhead):
     final VPs, final conservation, turns remaining, final upgrade masks (10), base project masks (6).
  4. Optional v18 `housing` input channels (`encoder_version=18` single-variable ablation).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ORACLE_ROOT = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261114"
)
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))

from arknova.rl import encode


def configure_rocm_sdpa() -> None:
    """Enforce RDNA4/WSL2 ROCm math SDPA guardrail."""
    if getattr(torch.version, "hip", None) and hasattr(torch.backends, "cuda"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


configure_rocm_sdpa()

AZ_POL_KEYS = (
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
AZ_PRIV_KEYS = ("priv_sets", "priv_positions", "priv_scalars")
AZ_TRAIN_KEYS = AZ_POL_KEYS + AZ_PRIV_KEYS
AZ_INT_KEYS = {
    "context",
    "sets",
    "priv_sets",
    "option_words",
    "option_cards",
    "option_slots",
    "option_cell_ids",
    "counts",
    "owner",
    "maps_bid",
}


def az_to_tensors(batch: dict, device: torch.device, pin: bool = True, keys=AZ_POL_KEYS) -> dict:
    """Zero-waste H2D transfer for de-privileged `ArkNovaAZNet` (never transfers `priv_*`)."""
    is_cuda = device.type == "cuda"
    use_pin = pin and is_cuda
    out = {}
    for k in keys:
        if k not in batch:
            continue
        t = torch.from_numpy(batch[k])
        if k == "maps_dyn":
            pass
        elif k in AZ_INT_KEYS:
            if t.dtype != torch.int64:
                t = t.to(torch.int64)
        else:
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
        if use_pin:
            t = t.pin_memory()
        out[k] = t.to(device, non_blocking=is_cuda) if is_cuda else t
    return out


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


class _ResBlock(nn.Module):
    def __init__(self, dim: int, act: str = "silu"):
        super().__init__()
        self.act = act
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fn = F.relu if self.act == "relu" else F.silu
        return x + self.fc2(fn(self.fc1(self.norm(x))))


def _build_trunk(in_dim: int, hidden: int, out_dim: int, n_blocks: int, style: str = "silu_ln") -> nn.Sequential:
    if style == "relu_v17":
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
        layers.extend(_ResBlock(hidden, act="relu") for _ in range(n_blocks))
        layers.extend([nn.LayerNorm(hidden), nn.Linear(hidden, out_dim), nn.ReLU()])
        return nn.Sequential(*layers)
    layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
    layers.extend(_ResBlock(hidden, act="silu") for _ in range(n_blocks))
    # End trunk with LayerNorm (never ReLU!) so from-scratch policy/value heads can NEVER suffer dead neurons!
    layers.extend([nn.LayerNorm(hidden), nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim)])
    return nn.Sequential(*layers)


class _HexGNNLayer(nn.Module):
    """Residual hex-grid message-passing layer over `[B, S, N_CELLS, D]`."""

    def __init__(self, dim: int, act: str = "silu"):
        super().__init__()
        self.act = act
        self.w_self = nn.Linear(dim, dim)
        self.w_neigh = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.matmul(adj.to(h.dtype), h)
        fn = F.relu if self.act == "relu" else F.silu
        return h + fn(self.norm(self.w_self(h) + self.w_neigh(neigh)))


def log_probabilities(logits: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """Log-softmax of option scores grouped by `owner in [0, n)`."""
    top = torch.full((n,), -1e30, device=logits.device, dtype=logits.dtype).scatter_reduce(
        0, owner, logits, "amax"
    )
    total = torch.zeros(n, device=logits.device, dtype=logits.dtype).index_add(
        0, owner, (logits - top.index_select(0, owner)).exp()
    )
    return logits - top.index_select(0, owner) - total.clamp_min(1.0).log().index_select(0, owner)


def build_option_categories(
    option_words: torch.Tensor,
    option_numbers: torch.Tensor,
    build_kind_word_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact 13-bucket `act_build` category mapping matching `arknova-search::buckets`."""
    w0, w1 = option_words[:, 0], option_words[:, 1]
    is_build = (
        (w0 == encode.BUILD_WORD_ID)
        | (w0 == encode.ENGINEER_WORD_ID)
        | (w0 == encode.BUILD_EXTRA_WORD_ID)
    )
    m = option_words.shape[0]
    cat = torch.full((m,), 12, device=option_words.device, dtype=torch.long)
    kind_match = w1.unsqueeze(1) == build_kind_word_ids.unsqueeze(0)
    has_kind = is_build & kind_match.any(dim=1)
    kind_idx = kind_match.to(torch.long).argmax(dim=1)
    enc_size = torch.round(option_numbers[:, 0] * 5.0 - 1.0).long().clamp(1, 5)
    mapped = torch.where(
        kind_idx == 2,
        1 + enc_size,
        torch.where(kind_idx > 2, kind_idx + 4, kind_idx),
    )
    return torch.where(has_kind, mapped, cat)


class ArkNovaAZNet(nn.Module):
    """De-privileged HL-Gauss + optional KataGo Aux + optional v18 Housing Gumbel AlphaZero Net."""

    def __init__(
        self,
        *,
        max_seats: int = 2,
        card_dim: int = 96,
        word_dim: int = 32,
        state_dim: int = 256,
        option_dim: int = 192,
        trunk_hidden: int = 512,
        trunk_blocks: int = 2,
        set_attention: int = 2,
        attention_heads: int = 4,
        policy_layers: int = 2,
        map_cell_dim: int = 48,
        hex_gnn_layers: int = 3,
        margin_bins: int = 51,
        margin_min: float = -50.0,
        margin_max: float = 50.0,
        use_aux_heads: bool = False,
        encoder_version: int = 17,
        small_policy_init: bool = True,
        use_world_value: bool = False,
        backbone_style: str = "silu_ln",
        val_dropout: float = 0.0,
        obs_trunk_full: bool = False,
    ):
        super().__init__()
        self.cfg = dict(
            max_seats=int(max_seats),
            card_dim=int(card_dim),
            word_dim=int(word_dim),
            state_dim=int(state_dim),
            option_dim=int(option_dim),
            trunk_hidden=int(trunk_hidden),
            trunk_blocks=int(trunk_blocks),
            set_attention=int(set_attention),
            attention_heads=int(attention_heads),
            policy_layers=int(policy_layers),
            map_cell_dim=int(map_cell_dim),
            hex_gnn_layers=int(hex_gnn_layers),
            margin_bins=int(margin_bins),
            margin_min=float(margin_min),
            margin_max=float(margin_max),
            use_aux_heads=bool(use_aux_heads),
            encoder_version=int(encoder_version),
            small_policy_init=bool(small_policy_init),
            use_world_value=bool(use_world_value),
            backbone_style=str(backbone_style),
            val_dropout=float(val_dropout),
            obs_trunk_full=bool(obs_trunk_full),
        )
        self.backbone_style = str(backbone_style)
        self.val_dropout = float(val_dropout)
        bb_act = "relu" if self.backbone_style == "relu_v17" else "silu" 
        self.max_seats = int(max_seats)
        self.map_cell_dim = int(map_cell_dim)
        self.hex_gnn_layers = int(hex_gnn_layers)
        self.use_aux_heads = bool(use_aux_heads)
        self.encoder_version = int(encoder_version)
        self.margin_bins = int(margin_bins)
        self.margin_min = float(margin_min)
        self.margin_max = float(margin_max)
        # When `use_world_value=True`:
        #   - Policy trunk & heads remain 100% strictly DE-PRIVILEGED (zero `priv_*` inputs ever!)
        #   - `value_trunk` evaluates world-consistent `V_world(det_world)` EXCLUSIVELY on 6-zone
        #     zero-leak determinized trees so `V(me) + V(opp) == 0` across turn boundaries!
        #   - `obs_value_trunk` evaluates strictly DE-PRIVILEGED standalone `V_obs(obs)` for Gate P3-G3!
        self.use_world_value = bool(use_world_value)
        self.privileged = bool(use_world_value)

        size = encode.sizes(max_seats=self.max_seats)
        set_extra_dim = size["set_extra"] + (5 if self.encoder_version >= 18 else 0)
        dyn_cell_dim = encode.CELL_FEATURES + (2 if self.encoder_version >= 18 else 0)
        self._dyn_cell_dim = dyn_cell_dim

        features = torch.from_numpy(encode.card_features())
        self.register_buffer("card_features", features)
        self.register_buffer(
            "_card_nonzero_mask",
            (torch.arange(size["cards"]) > 0).unsqueeze(1).float(),
            persistent=False,
        )
        self.card_id = nn.Embedding(size["cards"], card_dim, padding_idx=0)
        self.card_printed = nn.Linear(features.shape[1], card_dim)
        self.card_context = nn.Linear(set_extra_dim, card_dim)
        self.word = nn.Embedding(size["words"], word_dim, padding_idx=0)

        self.set_slices = encode.set_slices(self.max_seats)
        kinds = torch.cat(
            [torch.full((sl.stop - sl.start,), k, dtype=torch.long) for k, sl in enumerate(self.set_slices)]
        )
        self.register_buffer("slot_kind", kinds)
        self.set_kind = nn.Embedding(len(self.set_slices), card_dim)

        self.global_token = nn.Parameter(torch.zeros(1, 1, card_dim))
        enc_layer = nn.TransformerEncoderLayer(
            card_dim,
            attention_heads,
            dim_feedforward=2 * card_dim,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.attention = nn.TransformerEncoder(enc_layer, set_attention, enable_nested_tensor=False)

        self.register_buffer("board_table", torch.from_numpy(encode.board_table()))
        self.map_cell = nn.Linear(dyn_cell_dim + encode.BOARD_FEATURES, self.map_cell_dim)
        self.map_cell_pos = nn.Parameter(torch.zeros(encode.N_CELLS, self.map_cell_dim))
        self.map_seat = nn.Embedding(self.max_seats, self.map_cell_dim)
        self.register_buffer("hex_adj", torch.from_numpy(encode.hex_adjacency()))
        self.hex_gnn = nn.ModuleList([_HexGNNLayer(self.map_cell_dim, act=bb_act) for _ in range(self.hex_gnn_layers)])
        map_dim = 2 * self.max_seats * self.map_cell_dim

        state_in = size["scalars"] + map_dim + 2 * card_dim * len(self.set_slices) + 2 * word_dim
        self.input_norm = nn.LayerNorm(state_in)
        self.policy_trunk = _build_trunk(state_in, trunk_hidden, state_dim, trunk_blocks, style=self.backbone_style)
        priv_in = 0
        if self.use_world_value:
            self.priv_slices = list(encode.PRIV_SLICES.values())
            self.priv_kind = nn.Embedding(len(self.priv_slices), card_dim)
            priv_kinds = torch.cat(
                [torch.full((sl.stop - sl.start,), k, dtype=torch.long) for k, sl in enumerate(self.priv_slices)]
            )
            self.register_buffer("priv_slot_kind", priv_kinds)
            self.priv_position = nn.Linear(1, card_dim)
            priv_in = 2 * card_dim * len(self.priv_slices) + size["priv_scalars"]
            self.priv_norm = nn.LayerNorm(priv_in)
            # Standalone strictly de-privileged obs-only value head (Gate P3-G3 calibration)
            if obs_trunk_full:
                self.obs_value_trunk = _build_trunk(state_in, trunk_hidden, state_dim, trunk_blocks, style=self.backbone_style)
                self.obs_wdl_head = _mlp(state_dim, 256, 3, act="silu", dropout=self.val_dropout)
                self.obs_margin_head = _mlp(state_dim, 256, self.margin_bins, act="silu", dropout=self.val_dropout)
            else:
                self.obs_value_trunk = _build_trunk(state_in, trunk_hidden // 2, state_dim, 1, style="silu_ln")
                self.obs_wdl_head = _mlp(state_dim, 128, 3, act="silu", dropout=self.val_dropout)
                self.obs_margin_head = _mlp(state_dim, 128, self.margin_bins, act="silu", dropout=self.val_dropout)
        else:
            self.priv_slices = []
            self.priv_kind = None
            self.priv_position = None
            self.priv_norm = None
            self.obs_value_trunk = None
            self.obs_wdl_head = None
            self.obs_margin_head = None
        self.value_trunk = _build_trunk(state_in + priv_in, trunk_hidden, state_dim, trunk_blocks, style=self.backbone_style)

        slot_extra = 5
        cell_extra = 2 * self.map_cell_dim
        opt_in = (
            2 * word_dim
            + card_dim
            + size["option_numbers"]
            + size["cells"]
            + size["option_effects"]
            + slot_extra
            + cell_extra
        )
        if self.backbone_style == "relu_v17":
            self.option = nn.Sequential(nn.Linear(opt_in, option_dim), nn.ReLU())
        else:
            self.option = nn.Sequential(nn.Linear(opt_in, option_dim), nn.LayerNorm(option_dim), nn.SiLU())
        self.policy = _mlp(state_dim + option_dim, *([256] * policy_layers), 1, act=bb_act)
        self.register_buffer("action_word_ids", torch.tensor(encode.ACTION_WORD_IDS, dtype=torch.long))
        self.action_cat = _mlp(state_dim, 128, 7, act=bb_act)
        self.register_buffer(
            "build_kind_word_ids", torch.tensor(encode.BUILD_KIND_WORD_IDS, dtype=torch.long)
        )
        self.build_cat = _mlp(state_dim, 128, 13, act=bb_act)

        # HL-Gauss Main Value Heads (always SiLU + optional dropout to prevent overfitting!)
        self.wdl_head = _mlp(state_dim, 256, 3, act="silu", dropout=self.val_dropout)
        self.margin_head = _mlp(state_dim, 256, self.margin_bins, act="silu", dropout=self.val_dropout)
        bin_centers = torch.linspace(self.margin_min, self.margin_max, self.margin_bins, dtype=torch.float32)
        self.register_buffer("margin_centers", bin_centers, persistent=False)

        # Optional KataGo Dense Auxiliary Heads (training-only, ZERO inference cost!)
        if self.use_aux_heads:
            # 5 continuous: [my_final_vp/30, opp_final_vp/30, my_final_cons/20, opp_final_cons/20, turns_rem/30]
            self.aux_scalars = _mlp(state_dim, 128, 5)
            # 16 binary logits: [my_5_upgrades, opp_5_upgrades, my_3_base_proj, opp_3_base_proj]
            self.aux_binary = _mlp(state_dim, 128, 16)
        else:
            self.aux_scalars = None
            self.aux_binary = None

        if small_policy_init:
            with torch.no_grad():
                heads = [self.policy, self.action_cat, self.build_cat, self.wdl_head, self.margin_head]
                if self.obs_wdl_head is not None and self.obs_margin_head is not None:
                    heads.extend([self.obs_wdl_head, self.obs_margin_head])
                for head in heads:
                    head[-1].weight.mul_(0.1)
                    head[-1].bias.zero_()

    def _attend(self, sets: torch.Tensor, present: torch.Tensor, pack_len: int | None) -> torch.Tensor:
        longest = (
            max(1, min(int(pack_len), sets.shape[1]))
            if pack_len is not None
            else max(1, int(present.sum(1).max()))
        )
        order = torch.argsort((~present).to(torch.uint8), dim=1, stable=True)[:, :longest]
        index = order.unsqueeze(-1).expand(-1, -1, sets.shape[-1])
        packed, mask = sets.gather(1, index), ~present.gather(1, order)
        tokens = torch.cat([self.global_token.expand(len(sets), -1, -1), packed], dim=1)
        mask = torch.cat([torch.zeros_like(mask[:, :1]), mask], dim=1)
        out = self.attention(tokens, src_key_padding_mask=mask)[:, 1:]
        return torch.zeros_like(sets, dtype=out.dtype).scatter(1, index, out)

    @staticmethod
    def _pool_slices(feats: torch.Tensor, present: torch.Tensor, slices) -> torch.Tensor:
        out = []
        for sl in slices:
            f = feats[:, sl]
            p = present[:, sl]
            cnt = p.sum(dim=1).clamp(min=1)
            s_mean = f.sum(dim=1) / cnt
            s_max = f.masked_fill(~p, -1e4).amax(dim=1).clamp(min=-10.0) * p.any(dim=1)
            out.append(s_mean)
            out.append(s_max)
        return torch.cat(out, dim=1)

    def _encode_maps(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        dyn = batch["maps_dyn"].float()
        bids = batch["maps_bid"].clamp(min=0)
        b = dyn.shape[0]
        seat_valid = bids > 0
        c_dyn = self._dyn_cell_dim
        if not torch.is_grad_enabled():
            w = self.map_cell.weight
            bp = (
                F.linear(self.board_table, w[:, c_dyn:], self.map_cell.bias)
                + self.map_cell_pos.unsqueeze(0)
            ).reshape(self.board_table.shape[0], -1)
            oh = F.one_hot(bids.reshape(-1), self.board_table.shape[0]).to(bp.dtype)
            layout_h = (oh @ bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
            act_fn = F.relu if self.backbone_style == "relu_v17" else F.silu
            h = act_fn(
                F.linear(dyn, w[:, :c_dyn])
                + layout_h
                + self.map_seat.weight.view(1, self.max_seats, 1, -1)
            )
        else:
            flat_table = self.board_table.view(self.board_table.shape[0], -1)
            layout = F.embedding(bids.reshape(-1), flat_table).view(
                b, self.max_seats, encode.N_CELLS, encode.BOARD_FEATURES
            )
            cell_in = torch.cat([dyn, layout], dim=-1)
            act_fn = F.relu if self.backbone_style == "relu_v17" else F.silu
            h = act_fn(
                self.map_cell(cell_in)
                + self.map_cell_pos.view(1, 1, encode.N_CELLS, -1)
                + self.map_seat.weight.view(1, self.max_seats, 1, -1)
            )
        seat_mask = seat_valid.unsqueeze(-1).unsqueeze(-1).to(h.dtype)
        h = h * seat_mask
        for layer in self.hex_gnn:
            h = layer(h, self.hex_adj) * seat_mask
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)
        return pooled.reshape(b, -1), h[:, 0]

    def _encode_state(self, batch: dict, pack_len: int | None):
        cards = self.card_id.weight + self.card_printed(self.card_features)
        cards = cards * self._card_nonzero_mask.to(cards.dtype)
        present = (batch["sets"] > 0).unsqueeze(-1)
        sets = (
            F.embedding(batch["sets"], cards)
            + self.card_context(batch["set_extras"])
            + self.set_kind(self.slot_kind)
        )
        sets = self._attend(sets, present[..., 0], pack_len=pack_len)
        sets = sets * present.to(sets.dtype)
        pooled_sets = self._pool_slices(sets, present, self.set_slices)
        context = self.word(batch["context"]).flatten(1)
        map_feats, actor_cells = self._encode_maps(batch)
        inputs = torch.cat([batch["scalars"], map_feats, pooled_sets, context], dim=1)
        inputs = self.input_norm(inputs)
        return cards, sets, inputs, actor_cells

    def _score_options(
        self,
        batch: dict,
        cards: torch.Tensor,
        sets: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        words = self.word(batch["option_words"])
        m = int(batch["option_slots"].shape[0])
        owner = batch["owner"]
        option_cards = F.embedding(batch["option_cards"], cards)
        slots = batch["option_slots"]
        flat = sets.reshape(-1, sets.shape[-1])
        where = (owner.unsqueeze(1) * sets.shape[1] + (slots - 1).clamp(min=0)).reshape(-1)
        in_context = F.embedding(where, flat).reshape(option_cards.shape) * (slots > 0).unsqueeze(-1).to(
            option_cards.dtype
        )

        cell_ids = batch["option_cell_ids"]
        buf = state.new_zeros((m, encode.N_CELLS + 1), dtype=batch["option_numbers"].dtype)
        buf.scatter_(1, cell_ids, 1.0)
        opt_cells = buf[:, : encode.N_CELLS]
        opt_effects = batch["option_numbers"].new_zeros((m, encode.LOOKAHEAD_FEATURES))

        ow = batch["option_words"]
        w0, w1 = ow[:, 0], ow[:, 1]
        is_act = w0 == encode.ACT_WORD_ID
        is_xtok = w0 == encode.XTOKEN_WORD_ID
        act_match = w1.unsqueeze(1) == self.action_word_ids.unsqueeze(0)
        has_act = act_match.any(dim=1)
        act_idx = act_match.to(torch.long).argmax(dim=1)
        slot_table = batch["scalars"][:, 10:35].view(len(state), 5, 5)
        has_slot = (is_act | is_xtok) & has_act
        slot_feats = slot_table[owner, act_idx] * has_slot.unsqueeze(-1).to(slot_table.dtype)

        valid = cell_ids < encode.N_CELLS
        cnt = valid.sum(dim=1, keepdim=True)
        pad_cells = F.pad(actor_cells, (0, 0, 0, 1))
        sel = pad_cells[owner.unsqueeze(1), cell_ids]
        v_f = valid.unsqueeze(-1).to(sel.dtype)
        opt_cell_mean = (sel * v_f).sum(dim=1) / cnt.clamp(min=1).to(sel.dtype)
        opt_cell_max = (
            sel.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=1).clamp(min=-10.0)
            * (cnt > 0).to(sel.dtype)
        )

        opt_parts = [
            words[:, 0],
            words[:, 1:].sum(1),
            (option_cards + in_context).sum(1),
            batch["option_numbers"],
            opt_cells,
            opt_effects,
            slot_feats,
            opt_cell_mean,
            opt_cell_max,
        ]
        option = self.option(torch.cat(opt_parts, dim=1))
        raw_logits = self.policy(torch.cat([state.index_select(0, owner), option], dim=1)).squeeze(1)

        # Hierarchical 7-way turn actions
        cat = torch.full((m,), 6, device=state.device, dtype=torch.long)
        cat = torch.where(is_xtok, 5, cat)
        cat = torch.where(is_act & has_act, act_idx, cat)
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_logits.float(), group_id, len(state) * 7)
        cat_present = torch.zeros(len(state) * 7, dtype=torch.bool, device=state.device)
        cat_present.index_fill_(0, group_id, True)
        cat_logits = self.action_cat(state).float().masked_fill(~cat_present.view(len(state), 7), -1e30)
        cat_logp = F.log_softmax(cat_logits, dim=1)
        logits = cat_logp.view(-1).index_select(0, group_id) + intra_logp

        # Branchless 13-bucket `act_build` hierarchical factorization
        is_build_opt = (batch["context"][:, 0] == encode.CTX_ACT_BUILD_ID).index_select(0, owner)
        b_cat = build_option_categories(batch["option_words"], batch["option_numbers"], self.build_kind_word_ids)
        b_group = owner * 13 + b_cat
        b_intra = log_probabilities(raw_logits.float(), b_group, len(state) * 13)
        b_present = torch.zeros(len(state) * 13, dtype=torch.bool, device=state.device)
        b_present.index_fill_(0, b_group, True)
        b_cat_logits = self.build_cat(state).float().masked_fill(~b_present.view(len(state), 13), -1e30)
        b_cat_logp = F.log_softmax(b_cat_logits, dim=1)
        build_logits = b_cat_logp.view(-1).index_select(0, b_group) + b_intra
        logits = torch.where(is_build_opt, build_logits, logits)
        return logits, owner

    def scalar_value_from_heads(
        self, wdl_logits: torch.Tensor, margin_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert HL-Gauss heads to `(leaf_value, expected_win_val, expected_margin)` in float32."""
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        exp_win = wdl_p[:, 2] - wdl_p[:, 0]  # P(Win) - P(Loss) in [-1, +1]
        margin_p = F.softmax(margin_logits.float(), dim=-1)
        exp_margin = (margin_p * self.margin_centers.to(margin_p.dtype)).sum(dim=-1)
        leaf_val = 0.85 * exp_win + 0.15 * torch.tanh(exp_margin / 20.0)
        return leaf_val, exp_win, exp_margin

    def _encode_value_state(self, batch: dict, cards: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        if self.use_world_value:
            present = (batch["priv_sets"] > 0).unsqueeze(-1)
            hidden = (
                F.embedding(batch["priv_sets"], cards)
                + self.priv_kind(self.priv_slot_kind)
                + self.priv_position(batch["priv_positions"])
            ) * present.to(cards.dtype)
            pooled_priv = self._pool_slices(hidden, present, self.priv_slices)
            extra = self.priv_norm(torch.cat([pooled_priv, batch["priv_scalars"]], dim=1))
            return self.value_trunk(torch.cat([inputs, extra], dim=1))
        return self.value_trunk(inputs)

    def forward_search(
        self, batch: dict, pack_len: int | None = None, need_value: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fast inference path for self-play & evaluation (policy is 100% obs-only; value uses det world)."""
        cards, sets, inputs, actor_cells = self._encode_state(batch, pack_len=pack_len)
        state = self.policy_trunk(inputs)
        logits, _ = self._score_options(batch, cards, sets, state, actor_cells)
        if not need_value:
            return logits, None
        v_state = self._encode_value_state(batch, cards, inputs)
        wdl_logits = self.wdl_head(v_state)
        margin_logits = self.margin_head(v_state)
        leaf_val, _, _ = self.scalar_value_from_heads(wdl_logits, margin_logits)
        return logits, leaf_val

    def forward_value_heads(
        self, batch: dict, pack_len: int | None = None, *, obs_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Value-only path for fast LIVE calibration evaluation (`obs_only=True` uses strictly de-privileged V_obs)."""
        cards, _sets, inputs, _actor_cells = self._encode_state(batch, pack_len=pack_len)
        if obs_only and self.use_world_value and self.obs_value_trunk is not None:
            o_state = self.obs_value_trunk(inputs)
            return self.obs_wdl_head(o_state).float(), self.obs_margin_head(o_state).float()
        v_state = self._encode_value_state(batch, cards, inputs)
        return self.wdl_head(v_state).float(), self.margin_head(v_state).float()

    def forward_train(self, batch: dict, pack_len: int | None = None) -> dict[str, torch.Tensor]:
        """Full training forward returning policy logits, HL-Gauss world & obs value heads, and optional aux heads."""
        cards, sets, inputs, actor_cells = self._encode_state(batch, pack_len=pack_len)
        state = self.policy_trunk(inputs)
        logits, owner = self._score_options(batch, cards, sets, state, actor_cells)
        v_state = self._encode_value_state(batch, cards, inputs)
        out = {
            "logits": logits,
            "owner": owner,
            "wdl_logits": self.wdl_head(v_state).float(),
            "margin_logits": self.margin_head(v_state).float(),
        }
        if self.use_world_value and self.obs_value_trunk is not None:
            # Detach `inputs` so standalone de-privileged `V_obs` has ZERO gradient interference with policy/V_world!
            o_state = self.obs_value_trunk(inputs.detach())
            out["obs_wdl_logits"] = self.obs_wdl_head(o_state).float()
            out["obs_margin_logits"] = self.obs_margin_head(o_state).float()
        if self.use_aux_heads and self.aux_scalars is not None and self.aux_binary is not None:
            out["aux_scalars"] = self.aux_scalars(v_state).float()
            out["aux_binary"] = self.aux_binary(v_state).float()
        return out


class ModelEMA:
    """Exponential moving average shadow weights for smooth self-play & evaluation."""

    def __init__(self, model: ArkNovaAZNet, decay: float = 0.995):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: ArkNovaAZNet) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def save_az_checkpoint(
    path: str | Path,
    model: ArkNovaAZNet,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    meta: dict | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "az_version": 1,
        "cfg": dict(model.cfg),
        "model": model.state_dict(),
        "meta": dict(meta or {}),
    }
    if ema is not None:
        payload["ema"] = ema.ema.state_dict()
        payload["ema_updates"] = ema.updates
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_az_checkpoint(
    path: str | Path, device: torch.device, use_ema: bool = True
) -> tuple[ArkNovaAZNet, dict]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    net = ArkNovaAZNet(**ckpt["cfg"]).to(device)
    sd = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    net.load_state_dict(sd)
    net.eval()
    return net, ckpt.get("meta", {})


@torch.no_grad()
def load_ema286_backbone(
    model: ArkNovaAZNet, ckpt_path: str | Path, *, load_value_trunk: bool = True
) -> dict[str, int]:
    """Transfer proven Hex-GNN + Set-Attention + Policy + optional Value-Trunk backbone from
    frozen `ema_286M.pt` into `ArkNovaAZNet(backbone_style='relu_v17')`.
    New `v18 housing` input columns are ZERO-INITIALIZED so step-0 policy logits are 100% BIT-EXACT!
    New HL-Gauss `wdl_head`, `margin_head`, and standalone de-privileged `obs_*` heads start fresh!
    """
    assert model.backbone_style == "relu_v17", "load_ema286_backbone requires backbone_style='relu_v17'"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src = ckpt.get("model", ckpt)
    dst = model.state_dict()
    copied = 0
    extended = 0

    for k, dst_t in dst.items():
        if k.startswith(("wdl_head.", "margin_head.", "obs_value_trunk.", "obs_wdl_head.", "obs_margin_head.", "aux_")):
            continue
        if not load_value_trunk and k.startswith(("value_trunk.", "priv_")):
            continue
        src_k = ("trunk." + k[len("policy_trunk."):]) if k.startswith("policy_trunk.") else k
        if src_k not in src:
            continue
        src_t = src[src_k]
        if src_t.shape == dst_t.shape:
            dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
            copied += 1
        elif k == "card_context.weight" and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] < dst_t.shape[1]:
            # v17 (4) -> v18 (9): exact copy [:4], exact zero [4:]!
            dst_t.zero_()
            dst_t[:, : src_t.shape[1]].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
            extended += 1
        elif k == "map_cell.weight" and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] < dst_t.shape[1]:
            # v17 (11 dyn + 56 board = 67) -> v18 (13 dyn + 56 board = 69):
            # exact copy dyn[:11], zero v18 housing [11:13], exact copy board[13:]!
            c_old = encode.CELL_FEATURES
            c_new = model._dyn_cell_dim
            dst_t.zero_()
            dst_t[:, :c_old].copy_(src_t[:, :c_old].to(device=dst_t.device, dtype=dst_t.dtype))
            dst_t[:, c_new:].copy_(src_t[:, c_old:].to(device=dst_t.device, dtype=dst_t.dtype))
            extended += 1
        else:
            raise ValueError(f"Unexpected shape mismatch for {k}: src={src_t.shape} vs dst={dst_t.shape}")
    obs_copied = 0
    if load_value_trunk and model.use_world_value and model.obs_value_trunk is not None and model.cfg.get("obs_trunk_full", False):
        for k, dst_t in dst.items():
            if not k.startswith("obs_value_trunk."):
                continue
            src_k = "value_trunk." + k[len("obs_value_trunk."):]
            if src_k not in src:
                continue
            src_t = src[src_k]
            if src_t.shape == dst_t.shape:
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                obs_copied += 1
            elif src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] > dst_t.shape[1]:
                # Exact de-privileged slice [:state_in] (ZERO priv_* columns ever enter obs_value_trunk!)
                dst_t.copy_(src_t[:, : dst_t.shape[1]].to(device=dst_t.device, dtype=dst_t.dtype))
                obs_copied += 1
            else:
                raise ValueError(f"Unexpected obs_value_trunk mismatch for {k}: src={src_t.shape} vs dst={dst_t.shape}")
    return {"copied": copied, "extended_v18": extended, "obs_trunk_copied": obs_copied}
