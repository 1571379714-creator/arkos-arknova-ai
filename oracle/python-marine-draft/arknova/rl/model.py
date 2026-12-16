"""Policy and value network: one state vector per decision, one score per legal option. Version 3 (encoder v3);
version 2 is frozen in arknova/rl/v2."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if getattr(torch.version, "hip", None) and hasattr(torch.backends, "cuda"):
    # ROCm AOTriton Efficient/Flash SDPA kernels can hang on RDNA4/WSL with variable sequence lengths.
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

from . import encode


def _mlp(*widths):
    layers = []
    for a, b in zip(widths, widths[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class _ResBlock(nn.Module):
    """Pre-LN residual block for state/value trunks."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(F.relu(self.fc1(self.norm(x))))


def _build_trunk(in_dim, hidden, out_dim, n_blocks):
    """Build either a plain MLP trunk (n_blocks == 0) or a Pre-LN residual trunk."""
    if not n_blocks:
        return nn.Sequential(_mlp(in_dim, hidden, out_dim), nn.ReLU())
    layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
    layers.extend(_ResBlock(hidden) for _ in range(n_blocks))
    layers.extend([nn.LayerNorm(hidden), nn.Linear(hidden, out_dim), nn.ReLU()])
    return nn.Sequential(*layers)


class _HexGNNLayer(nn.Module):
    """Residual hex-grid message-passing layer over [B, S, N_CELLS, D]."""

    def __init__(self, dim):
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_neigh = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, adj):
        neigh = torch.matmul(adj.to(h.dtype), h)
        return h + F.relu(self.norm(self.w_self(h) + self.w_neigh(neigh)))


class Net(nn.Module):
    """The defaults reproduce the first v2 network. The options are the "network hygiene" changes from the
    audit (docs/rl/06_audit.md), each switchable so their effects can be separated:
    - separate_value: the value head gets its own trunk instead of sharing the policy's;
    - input_norm: LayerNorm on the trunk input;
    - small_policy_init: last policy layer scaled by 0.01, so the policy starts near uniform;
    - policy_layers: hidden layers in the option-scoring head;
    - trunk_hidden, state_dim: widths of the trunks (hidden layer, output); 512 and 256 by default.
    Version 3 adds:
    - a learned embedding of which set each card slot belongs to (hand, own zoo, display, ...);
    - set_attention: transformer layers over all cards in the sets (0: none), so a card's representation can
      depend on the other cards (an animal and the enclosure it fits, a sponsor and the icons it scores);
    - option cards use their representation in context (the slot the encoder found for them) when the card
      lies in a set, plus the look-ahead columns (zero unless the encoder computes them);
    - aux_value: a second value head for an auxiliary return (see self.aux); needs nothing else;
    - privileged_value: the value trunk also reads hidden information (the opponent's hand and final cards,
      the next deck cards, a deck summary; encoder `privileged=True`). Needs separate_value, so that nothing
      hidden reaches the policy; the policy never reads those inputs either way."""

    def __init__(self, card_dim=64, word_dim=32, state_dim=256, option_dim=128, separate_value=False,
                 input_norm=False, small_policy_init=False, policy_layers=1, set_attention=0, attention_heads=4,
                 privileged_value=False, aux_value=False, trunk_hidden=512, value_seats=1,
                 map_encoder=False, map_cell_dim=48, hierarchical_actions=False,
                 max_seats=4, hex_gnn_layers=0, trunk_blocks=0, hierarchical_build=False):
        super().__init__()
        self.max_seats = int(max_seats)
        self.hex_gnn_layers = int(hex_gnn_layers)
        self.trunk_blocks = int(trunk_blocks)
        self.hierarchical_build = bool(hierarchical_build)
        size = encode.sizes(max_seats=self.max_seats)
        self.map_encoder = bool(map_encoder)
        self.map_cell_dim = int(map_cell_dim)
        self.hierarchical_actions = bool(hierarchical_actions)
        features = torch.from_numpy(encode.card_features())
        self.register_buffer("card_features", features)
        self.register_buffer("_card_nonzero_mask", (torch.arange(size["cards"]) > 0).unsqueeze(1).float(), persistent=False)
        self.card_id = nn.Embedding(size["cards"], card_dim, padding_idx=0)
        self.card_printed = nn.Linear(features.shape[1], card_dim)
        self.card_context = nn.Linear(size["set_extra"], card_dim)  # where the card lies: slots taken, playable
        self.word = nn.Embedding(size["words"], word_dim, padding_idx=0)
        self.set_slices = encode.set_slices(self.max_seats)
        kinds = torch.cat([torch.full((sl.stop - sl.start,), k) for k, sl in enumerate(self.set_slices)])
        self.register_buffer("slot_kind", kinds)
        self.set_kind = nn.Embedding(len(self.set_slices), card_dim)
        self.attention = None
        if set_attention:
            self.global_token = nn.Parameter(torch.zeros(1, 1, card_dim))
            layer = nn.TransformerEncoderLayer(card_dim, attention_heads, dim_feedforward=2 * card_dim, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.attention = nn.TransformerEncoder(layer, set_attention, enable_nested_tensor=False)
        if self.map_encoder:
            self.register_buffer("board_table", torch.from_numpy(encode.board_table()))
            self.map_cell = nn.Linear(encode.CELL_FEATURES + encode.BOARD_FEATURES, self.map_cell_dim)
            self.map_cell_pos = nn.Parameter(torch.zeros(encode.N_CELLS, self.map_cell_dim))
            self.map_seat = nn.Embedding(self.max_seats, self.map_cell_dim)
            if self.hex_gnn_layers > 0:
                self.register_buffer("hex_adj", torch.from_numpy(encode.hex_adjacency()))
                self.hex_gnn = nn.ModuleList([_HexGNNLayer(self.map_cell_dim) for _ in range(self.hex_gnn_layers)])
            else:
                self.hex_gnn = None
            map_dim = 2 * self.max_seats * self.map_cell_dim
        else:
            self.hex_gnn = None
            map_dim = size["maps"]
        state_in = size["scalars"] + map_dim + 2 * card_dim * len(self.set_slices) + 2 * word_dim
        self.input_norm = nn.LayerNorm(state_in) if input_norm else None
        self.trunk = _build_trunk(state_in, trunk_hidden, state_dim, self.trunk_blocks)
        self.privileged = privileged_value
        if privileged_value and not separate_value:
            raise ValueError("privileged_value needs separate_value: hidden information must not reach the policy")
        priv_in = 0
        if privileged_value:
            self.priv_kind = nn.Embedding(size["priv_sets"], card_dim)
            kinds = torch.cat([torch.full((sl.stop - sl.start,), k)
                               for k, sl in enumerate(encode.PRIV_SLICES.values())])
            self.register_buffer("priv_slot_kind", kinds)
            self.priv_position = nn.Linear(1, card_dim)
            self.priv_slices = list(encode.PRIV_SLICES.values())
            priv_in = 2 * card_dim * len(self.priv_slices) + size["priv_scalars"]
            self.priv_norm = nn.LayerNorm(priv_in) if input_norm else None
        self.value_trunk = (
            _build_trunk(state_in + priv_in, trunk_hidden, state_dim, self.trunk_blocks)
            if separate_value else None
        )
        slot_extra = 5 if self.hierarchical_actions else 0
        cell_extra = 2 * self.map_cell_dim if (self.map_encoder and self.hex_gnn_layers > 0) else 0
        self.option = nn.Sequential(
            nn.Linear(2 * word_dim + card_dim + size["option_numbers"] + size["cells"] + size["option_effects"]
                      + slot_extra + cell_extra, option_dim), nn.ReLU())
        self.policy = _mlp(state_dim + option_dim, *([256] * policy_layers), 1)
        if self.hierarchical_actions:
            self.register_buffer("action_word_ids", torch.tensor(encode.ACTION_WORD_IDS, dtype=torch.long))
            self.action_cat = _mlp(state_dim, 128, 7)
        else:
            self.action_cat = None
        if self.hierarchical_build:
            self.register_buffer("build_kind_word_ids", torch.tensor(encode.BUILD_KIND_WORD_IDS, dtype=torch.long))
            self.build_cat = _mlp(state_dim, 128, 13)
        else:
            self.build_cat = None
        self.value = _mlp(state_dim, 256, value_seats)
        # aux_value: a second value head on the same value features, trained on another return (the shaped
        # win + margin/20) as an auxiliary task; the policy never uses it. forward() leaves its estimate in
        # self.last_aux so the network's outputs stay (logits, owner, value) for every caller.
        self.aux = _mlp(state_dim, 256, value_seats) if aux_value else None
        self.last_aux = None
        if small_policy_init:
            with torch.no_grad():
                self.policy[-1].weight.mul_(0.01)
                self.policy[-1].bias.zero_()
                if self.action_cat is not None:
                    self.action_cat[-1].weight.mul_(0.01)
                    self.action_cat[-1].bias.zero_()
                if self.build_cat is not None:
                    self.build_cat[-1].weight.mul_(0.01)
                    self.build_cat[-1].bias.zero_()

    pack_tokens = True  # attention over the occupied slots only (about 32 of 164); False: over all slots

    def _attend(self, sets, present, pack_len=None):
        """Transformer layers over the cards in the sets. A global token that is never masked keeps rows without
        cards well defined. With pack_tokens, each row's cards are moved to the front (their order kept) and
        the batch is cut to `pack_len` (when precomputed on CPU for CUDA Graph / compile) or the batch's max
        cards, so attention costs about (50 / 165)^2 of the full version; the result is scattered back to the
        slots. Same output either way (tested)."""
        if self.pack_tokens:
            if pack_len is not None:
                longest = max(1, min(int(pack_len), sets.shape[1]))
            else:
                longest = max(1, int(present.sum(1).max()))
            order = torch.argsort((~present).to(torch.uint8), dim=1, stable=True)[:, :longest]
            index = order.unsqueeze(-1).expand(-1, -1, sets.shape[-1])
            packed, mask = sets.gather(1, index), ~present.gather(1, order)
        else:
            packed, mask = sets, ~present
        tokens = torch.cat([self.global_token.expand(len(sets), -1, -1), packed], dim=1)
        mask = torch.cat([torch.zeros_like(mask[:, :1]), mask], dim=1)
        out = self.attention(tokens, src_key_padding_mask=mask)[:, 1:]
        if not self.pack_tokens:
            return out
        return torch.zeros_like(sets).scatter(1, index, out)  # empty slots get zero (masked again by the caller)

    def _encode_maps(self, batch):
        """Compact GPU map encoder: shared per-cell MLP (optionally + Hex-GNN) + per-seat mean/max pooling.

        Under inference (`not torch.is_grad_enabled()`), splits the linear projection algebraically via the
        tiny `[N_BOARDS, 58, 75]` table (avoids materializing 89MB layout + 108MB concat: 2.4x faster at B=2560).
        Under training, uses the single contiguous `map_cell` GEMM to avoid gradient-split overhead.
        """
        if "maps_dyn" in batch:
            dyn = batch["maps_dyn"].float()
            bids = batch["maps_bid"].clamp(min=0)
            b = dyn.shape[0]
            seat_valid = bids > 0
            if not torch.is_grad_enabled():
                w = self.map_cell.weight
                c_dyn = encode.CELL_FEATURES
                bp = (
                    F.linear(self.board_table, w[:, c_dyn:], self.map_cell.bias)
                    + self.map_cell_pos.unsqueeze(0)
                ).reshape(self.board_table.shape[0], -1)
                oh = F.one_hot(bids.reshape(-1), self.board_table.shape[0]).to(bp.dtype)
                layout_h = (oh @ bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
                h = F.relu(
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
                h = F.relu(
                    self.map_cell(cell_in)
                    + self.map_cell_pos.view(1, 1, encode.N_CELLS, -1)
                    + self.map_seat.weight.view(1, self.max_seats, 1, -1)
                )
        else:
            raw = batch["maps"]
            b = raw.shape[0]
            dyn_len = self.max_seats * encode.N_CELLS * encode.CELL_FEATURES
            dyn = raw[:, :dyn_len].view(b, self.max_seats, encode.N_CELLS, encode.CELL_FEATURES)
            layout = raw[:, dyn_len:].view(b, self.max_seats, encode.N_CELLS, encode.BOARD_FEATURES)
            seat_valid = layout.abs().sum(dim=(-1, -2)) > 0
            cell_in = torch.cat([dyn, layout], dim=-1)
            h = F.relu(
                self.map_cell(cell_in)
                + self.map_cell_pos.view(1, 1, encode.N_CELLS, -1)
                + self.map_seat.weight.view(1, self.max_seats, 1, -1)
            )
        seat_mask = seat_valid.unsqueeze(-1).unsqueeze(-1).to(h.dtype)
        h = h * seat_mask
        if self.hex_gnn is not None:
            for layer in self.hex_gnn:
                h = layer(h, self.hex_adj) * seat_mask
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)
        return pooled.reshape(b, -1), h[:, 0]

    def invalidate_cache(self):
        """No-op hook retained for caller API compatibility (card table is always computed live)."""
        pass

    @staticmethod
    def _pool_slices(feats, present, slices):
        """Contiguous per-slice mean + max pooling (exact interleaved layout; avoids GPU atomic scatter contention)."""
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

    def _encode_state(self, batch, pack_len=None):
        cards = self.card_id.weight + self.card_printed(self.card_features)
        cards = cards * self._card_nonzero_mask.to(cards.dtype)  # row 0 = no card
        # lookups go through F.embedding / index_select: the gradient of plain indexing is very slow on the GPU
        present = (batch["sets"] > 0).unsqueeze(-1)
        sets = F.embedding(batch["sets"], cards) + self.card_context(batch["set_extras"]) + self.set_kind(self.slot_kind)
        if self.attention is not None:
            sets = self._attend(sets, present[..., 0], pack_len=pack_len)
        sets = sets * present  # [B, slots, D]
        pooled_sets = self._pool_slices(sets, present, self.set_slices)
        context = self.word(batch["context"]).flatten(1)
        if self.map_encoder:
            map_feats, actor_cells = self._encode_maps(batch)
        else:
            map_feats, actor_cells = batch["maps"], None
        inputs = torch.cat([batch["scalars"], map_feats, pooled_sets, context], dim=1)
        if self.input_norm is not None:
            inputs = self.input_norm(inputs)
        return cards, sets, inputs, actor_cells

    def _encode_value_pair(self, batch, cards, inputs, state=None):
        if self.privileged:  # hidden information, for the value only (the policy below never sees it)
            present = (batch["priv_sets"] > 0).unsqueeze(-1)
            hidden = (F.embedding(batch["priv_sets"], cards) + self.priv_kind(self.priv_slot_kind)
                      + self.priv_position(batch["priv_positions"])) * present
            pooled_priv = self._pool_slices(hidden, present, self.priv_slices)
            extra = torch.cat([pooled_priv, batch["priv_scalars"]], dim=1)
            if self.priv_norm is not None:
                extra = self.priv_norm(extra)
            value_state = self.value_trunk(torch.cat([inputs, extra], dim=1))
        elif self.value_trunk is not None:
            value_state = self.value_trunk(inputs)
        else:
            value_state = self.trunk(inputs) if state is None else state
        aux_out = self.aux(value_state).squeeze(1) if self.aux is not None else None
        return self.value(value_state).squeeze(1), aux_out

    def _encode_value(self, batch, cards, inputs, state=None):
        val_out, aux_out = self._encode_value_pair(batch, cards, inputs, state=state)
        self.last_aux = aux_out
        return val_out

    def forward_value(self, batch, pack_len=None):
        """Value-only fast path (skips policy trunk, options, option_cells gather, and hierarchical heads)."""
        cards, _sets, inputs, _actor_cells = self._encode_state(batch, pack_len=pack_len)
        return self._encode_value(batch, cards, inputs, state=None)

    def forward_with_aux(self, batch, need_value=True, pack_len=None, branchless_build=False):
        """Pure functional forward returning `(logits, owner, value_out, aux_out)` for CUDA Graph / torch.compile."""
        cards, sets, inputs, actor_cells = self._encode_state(batch, pack_len=pack_len)
        state = self.trunk(inputs)
        if need_value:
            value_out, aux_out = self._encode_value_pair(batch, cards, inputs, state=state)
        else:
            value_out, aux_out = None, None

        words = self.word(batch["option_words"])                      # [M, 1 + args, W]
        m = int(batch["option_slots"].shape[0])
        owner = batch.get("owner")
        if owner is None:
            counts = batch["counts"]
            if counts.device.type == "cuda" and getattr(torch.version, "hip", None):
                # Guard against intermittent ROCm HIP repeat_interleave length mismatches on small count vectors.
                counts_cpu = counts.detach().cpu()
                total_c = int(counts_cpu.sum())
                if total_c != m:
                    raise RuntimeError(
                        f"option batch mismatch: counts.sum()={total_c}, option_slots={m}, words={int(words.shape[0])}"
                    )
                owner = torch.repeat_interleave(
                    torch.arange(len(state), dtype=torch.long),
                    counts_cpu,
                    output_size=total_c,
                ).to(state.device)
            else:
                owner = torch.repeat_interleave(
                    torch.arange(len(state), device=state.device),
                    counts,
                    output_size=m,
                )
        option_cards = F.embedding(batch["option_cards"], cards)  # [M, cards, D]
        slots = batch["option_slots"]  # 1 + slot of each option card in its decision's sets, 0 if not in a set
        flat = sets.reshape(-1, sets.shape[-1])
        where = (owner.unsqueeze(1) * sets.shape[1] + (slots - 1).clamp(min=0)).reshape(-1)
        in_context = F.embedding(where, flat).reshape(option_cards.shape) * (slots > 0).unsqueeze(-1)
        has_cell_ids = "option_cell_ids" in batch
        if has_cell_ids:
            cell_ids = batch["option_cell_ids"]
            buf = state.new_zeros((m, encode.N_CELLS + 1), dtype=batch["option_numbers"].dtype)
            buf.scatter_(1, cell_ids, 1.0)
            opt_cells = buf[:, :encode.N_CELLS]
        else:
            opt_cells = batch["option_cells"]
        opt_effects = batch.get("option_effects")
        if opt_effects is None:
            opt_effects = batch["option_numbers"].new_zeros((m, encode.LOOKAHEAD_FEATURES))
        opt_parts = [words[:, 0], words[:, 1:].sum(1), (option_cards + in_context).sum(1),
                     batch["option_numbers"], opt_cells, opt_effects]
        if self.hierarchical_actions:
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
            opt_parts.append(slot_feats)
        if self.map_encoder and self.hex_gnn_layers > 0:
            if has_cell_ids:
                valid = cell_ids < encode.N_CELLS
                cnt = valid.sum(dim=1, keepdim=True)
                pad_cells = F.pad(actor_cells, (0, 0, 0, 1))
                sel = pad_cells[owner.unsqueeze(1), cell_ids]  # [M, 5, D] — zero sync, zero chunk loop
                v_f = valid.unsqueeze(-1).to(sel.dtype)
                opt_cell_mean = (sel * v_f).sum(dim=1) / cnt.clamp(min=1).to(sel.dtype)
                opt_cell_max = (
                    sel.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=1).clamp(min=-10.0)
                    * (cnt > 0).to(sel.dtype)
                )
            else:
                cell_cnt = opt_cells.sum(dim=1, keepdim=True)
                cell_idx = (cell_cnt.squeeze(1) > 0.5).nonzero(as_tuple=True)[0]
                d_cell = actor_cells.shape[-1]
                opt_cell_mean = actor_cells.new_zeros((m, d_cell))
                opt_cell_max = actor_cells.new_zeros((m, d_cell))
                n_cell_opts = int(cell_idx.numel())
                if n_cell_opts > 0:
                    sub_owner = owner.index_select(0, cell_idx)
                    sub_oc = opt_cells.index_select(0, cell_idx)
                    sub_cnt = cell_cnt.index_select(0, cell_idx)
                    chunk = 2048
                    if n_cell_opts <= chunk:
                        sel = actor_cells.index_select(0, sub_owner)
                        oc = sub_oc.to(sel.dtype)
                        mean_sub = torch.bmm(oc.unsqueeze(1), sel).squeeze(1) / sub_cnt.clamp(min=1.0).to(sel.dtype)
                        max_sub = sel.masked_fill((sub_oc <= 0.5).unsqueeze(-1), -1e4).amax(dim=1).clamp(min=-10.0)
                    else:
                        mean_chunks, max_chunks = [], []
                        for s in range(0, n_cell_opts, chunk):
                            e = min(s + chunk, n_cell_opts)
                            sel = actor_cells.index_select(0, sub_owner[s:e])
                            oc = sub_oc[s:e]
                            cnt = sub_cnt[s:e]
                            mean_chunks.append(
                                torch.bmm(oc.to(sel.dtype).unsqueeze(1), sel).squeeze(1) / cnt.clamp(min=1.0).to(sel.dtype)
                            )
                            max_chunks.append(
                                sel.masked_fill((oc <= 0.5).unsqueeze(-1), -1e4).amax(dim=1).clamp(min=-10.0)
                            )
                        mean_sub = torch.cat(mean_chunks, dim=0)
                        max_sub = torch.cat(max_chunks, dim=0)
                    opt_cell_mean = opt_cell_mean.to(mean_sub.dtype).index_copy(0, cell_idx, mean_sub)
                    opt_cell_max = opt_cell_max.to(max_sub.dtype).index_copy(0, cell_idx, max_sub)
            opt_parts.extend([opt_cell_mean, opt_cell_max])
        option = self.option(torch.cat(opt_parts, dim=1))
        raw_logits = self.policy(torch.cat([state.index_select(0, owner), option], dim=1)).squeeze(1)
        logits = raw_logits
        if self.hierarchical_actions:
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
        if self.hierarchical_build:
            is_build_dec = (batch["context"][:, 0] == encode.CTX_ACT_BUILD_ID)
            if branchless_build:
                # Zero-sync branchless path for CUDA Graph capture & packed torch.compile (keeps pack_tokens!).
                is_build_opt = is_build_dec.index_select(0, owner)
                b_cat = build_option_categories(
                    batch["option_words"], batch["option_numbers"], self.build_kind_word_ids
                )
                b_group = owner * 13 + b_cat
                b_intra = log_probabilities(raw_logits.float(), b_group, len(state) * 13)
                b_present = torch.zeros(len(state) * 13, dtype=torch.bool, device=state.device)
                b_present.index_fill_(0, b_group, True)
                b_cat_logits = self.build_cat(state).float().masked_fill(~b_present.view(len(state), 13), -1e30)
                b_cat_logp = F.log_softmax(b_cat_logits, dim=1)
                build_logits = b_cat_logp.view(-1).index_select(0, b_group) + b_intra
                logits = torch.where(is_build_opt, build_logits, logits.float())
            else:
                build_dec_idx = is_build_dec.nonzero(as_tuple=True)[0]
                n_bld_dec = int(build_dec_idx.numel())
                if n_bld_dec > 0:
                    dec_map = torch.full((len(state),), -1, device=state.device, dtype=torch.long)
                    dec_map[build_dec_idx] = torch.arange(n_bld_dec, device=state.device, dtype=torch.long)
                    opt_local_dec = dec_map.index_select(0, owner)
                    build_opt_idx = (opt_local_dec >= 0).nonzero(as_tuple=True)[0]
                    if build_opt_idx.numel() > 0:
                        local_dec = opt_local_dec.index_select(0, build_opt_idx)
                        b_cat = build_option_categories(
                            batch["option_words"].index_select(0, build_opt_idx),
                            batch["option_numbers"].index_select(0, build_opt_idx),
                            self.build_kind_word_ids,
                        )
                        b_group = local_dec * 13 + b_cat
                        b_intra = log_probabilities(
                            raw_logits.index_select(0, build_opt_idx).float(), b_group, n_bld_dec * 13
                        )
                        b_present = torch.zeros(n_bld_dec * 13, dtype=torch.bool, device=state.device)
                        b_present.index_fill_(0, b_group, True)
                        b_cat_logits = self.build_cat(state.index_select(0, build_dec_idx)).float().masked_fill(
                            ~b_present.view(n_bld_dec, 13), -1e30
                        )
                        b_cat_logp = F.log_softmax(b_cat_logits, dim=1)
                        build_logits = b_cat_logp.view(-1).index_select(0, b_group) + b_intra
                        logits = logits.float().index_copy(0, build_opt_idx, build_logits)
        return logits, owner, value_out, aux_out

    def forward(self, batch, need_value=True, pack_len=None, branchless_build=False):
        """Return option logits, option owners, and value predictions in actor-relative seat order."""
        logits, owner, value_out, aux_out = self.forward_with_aux(
            batch, need_value=need_value, pack_len=pack_len, branchless_build=branchless_build
        )
        self.last_aux = aux_out
        return logits, owner, value_out


def to_tensors(batch, device, non_blocking=False, pin_memory=False, with_owner=True, keys=None):
    out = {}
    int_keys = ("context", "sets", "option_words", "option_cards", "option_slots", "option_cell_ids",
                "priv_sets", "counts", "owner", "maps_bid")
    dev = torch.device(device)
    pin = bool(pin_memory and dev.type == "cuda")
    nb = bool(non_blocking and dev.type == "cuda")
    key_set = set(keys) if keys is not None else None
    if with_owner and "owner" not in batch and "counts" in batch and (key_set is None or "owner" in key_set):
        counts_np = np.asarray(batch["counts"], dtype=np.int64)
        batch = {**batch, "owner": np.repeat(np.arange(len(counts_np), dtype=np.int64), counts_np)}
    for key, array in batch.items():
        if key_set is not None and key not in key_set:
            continue
        cpu = torch.as_tensor(array)
        if key == "maps_dyn":
            cpu = cpu.to(torch.uint8)
        elif key in int_keys:
            cpu = cpu.long()
        else:
            cpu = cpu.float()
        if pin and cpu.device.type == "cpu":
            cpu = cpu.pin_memory()
        out[key] = cpu.to(dev, non_blocking=nb)
    return out


def log_probabilities(logits, owner, n):
    """Log-softmax of the option scores within each decision."""
    top = torch.full((n,), -1e30, device=logits.device).scatter_reduce(0, owner, logits, "amax")
    total = torch.zeros(n, device=logits.device).index_add(0, owner, (logits - top.index_select(0, owner)).exp())
    return logits - top.index_select(0, owner) - total.clamp_min(1.0).log().index_select(0, owner)


def build_option_categories(option_words, option_numbers, build_kind_word_ids):
    """Map each act_build option row to its 13-way category bucket (0..11 building kinds, 12 other/done)."""
    w0, w1 = option_words[:, 0], option_words[:, 1]
    is_bld_verb = (
        (w0 == encode.BUILD_WORD_ID)
        | (w0 == encode.ENGINEER_WORD_ID)
        | (w0 == encode.BUILD_EXTRA_WORD_ID)
    )
    kind_match = w1.unsqueeze(1) == build_kind_word_ids.unsqueeze(0)
    has_kind = kind_match.any(dim=1)
    kind_idx = kind_match.to(torch.long).argmax(dim=1)
    enc_size = torch.round(option_numbers[:, 0] * 5.0 - 1.0).long().clamp(1, 5)
    kind_to_bucket = torch.where(
        kind_idx == 0, 0,
        torch.where(
            kind_idx == 1, 1,
            torch.where(
                kind_idx == 2, 1 + enc_size,
                kind_idx + 4,
            ),
        ),
    )
    return torch.where(is_bld_verb & has_kind, kind_to_bucket, 12)


def sample(logp, owner, counts):
    """One option per decision, drawn from the policy. Returns the index within each decision's options."""
    n = len(counts)
    noisy = logp - torch.log(-torch.log(torch.rand_like(logp).clamp_min(1e-20)))
    best = torch.full((n,), -1e30, device=logp.device).scatter_reduce(0, owner, noisy, "amax")
    position = torch.arange(len(logp), device=logp.device)
    picked = torch.full((n,), len(logp), device=logp.device).scatter_reduce(
        0, owner, torch.where(noisy >= best[owner], position, len(logp)), "amin")
    return picked - (counts.cumsum(0) - counts), picked


def entropy(logp, owner, n):
    return torch.zeros(n, device=logp.device).index_add(0, owner, -logp.exp() * logp)


def build_hierarchical_entropy(logp, owner, batch, build_kind_word_ids, intra_scale=0.15, decouple_cat=True):
    """Hierarchical entropy for act_build decisions: H(C) + intra_scale * H(O | C).

    Non-act_build decisions keep standard flat entropy H(O).
    When decouple_cat=True (default), the conditional placement entropy uses stop-grad P(C)
    so the building-category head receives pure unbiased grad H(C) with zero 1-hex placement-count bias,
    while the placement head still receives intra_scale * P(C) * grad H(O | C).
    Returns (ent_per_decision, build_cat_ent_mean_or_None, build_intra_ent_mean_or_None).
    """
    n = len(batch["context"])
    ent = entropy(logp, owner, n)
    is_build_dec = (batch["context"][:, 0] == encode.CTX_ACT_BUILD_ID)
    build_dec_idx = is_build_dec.nonzero(as_tuple=True)[0]
    n_bld = int(build_dec_idx.numel())
    if n_bld == 0:
        return ent, None, None
    device = logp.device
    dec_map = torch.full((n,), -1, device=device, dtype=torch.long)
    dec_map[build_dec_idx] = torch.arange(n_bld, device=device, dtype=torch.long)
    opt_local_dec = dec_map.index_select(0, owner)
    build_opt_idx = (opt_local_dec >= 0).nonzero(as_tuple=True)[0]
    if build_opt_idx.numel() == 0:
        return ent, None, None
    local_dec = opt_local_dec.index_select(0, build_opt_idx)
    b_cat = build_option_categories(
        batch["option_words"].index_select(0, build_opt_idx),
        batch["option_numbers"].index_select(0, build_opt_idx),
        build_kind_word_ids.to(device=device),
    )
    b_group = local_dec * 13 + b_cat
    logp_b = logp.index_select(0, build_opt_idx)
    n_groups = n_bld * 13
    b_present = torch.zeros(n_groups, dtype=torch.bool, device=device)
    b_present.index_fill_(0, b_group, True)
    # Exact log P(c) = logsumexp_{o in (i, c)} logp[o]
    top_cat = torch.full((n_groups,), -1e30, device=device, dtype=logp.dtype).scatter_reduce(
        0, b_group, logp_b, "amax"
    )
    sum_exp = torch.zeros(n_groups, device=device, dtype=logp.dtype).index_add(
        0, b_group, (logp_b - top_cat.index_select(0, b_group)).exp()
    )
    log_p_cat = torch.where(
        b_present, top_cat + sum_exp.clamp_min(1.0).log(), torch.zeros_like(top_cat)
    )
    p_cat = torch.where(b_present, log_p_cat.exp(), torch.zeros_like(log_p_cat))
    h_cat = -(p_cat * log_p_cat).view(n_bld, 13).sum(dim=1)
    # Exact conditional placement entropy H(O | C = c)
    intra_logp = log_probabilities(logp_b, b_group, n_groups)
    h_intra_bucket = torch.zeros(n_groups, device=device, dtype=logp.dtype).index_add(
        0, b_group, -intra_logp.exp() * intra_logp
    )
    p_weight = p_cat.detach() if decouple_cat else p_cat
    h_intra = (p_weight * h_intra_bucket).view(n_bld, 13).sum(dim=1)
    h_build = h_cat + float(intra_scale) * h_intra
    ent = ent.index_copy(0, build_dec_idx, h_build)
    h_intra_true = (p_cat.detach() * h_intra_bucket.detach()).view(n_bld, 13).sum(dim=1)
    return ent, h_cat.detach().mean(), h_intra_true.mean()


HEAD_KEYS = ("value.2.weight", "value.2.bias", "aux.2.weight", "aux.2.bias")


def load_compatible_state_dict(net, state_dict):
    """Load checkpoint weights for warm-starts across seat counts or optional aux heads.

    Keeps trunk, encoder embeddings, and policy head strict while broadcasting 1-output
    value/aux heads (2p) to multi-seat heads (3p/4p) or resetting incompatible output heads.
    """
    own = net.state_dict()
    adapted = []
    for key, src in state_dict.items():
        if key not in own:
            if key in HEAD_KEYS or key.startswith("aux."):
                adapted.append(key)
                continue
            raise ValueError(f"unexpected state_dict key: {key}")
        dst = own[key]
        if src.shape == dst.shape:
            own[key] = src.to(dtype=dst.dtype, device=dst.device)
        elif key == "card_features" and src.ndim == 2 and dst.ndim == 2 and src.shape[0] <= dst.shape[0] and src.shape[1] <= dst.shape[1]:
            # Keep the current card_features table (which includes appended promo rows/columns).
            adapted.append(key)
        elif key == "card_id.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape[0] <= dst.shape[0] and src.shape[1] == dst.shape[1]:
            new = torch.zeros_like(dst)
            new[:src.shape[0]] = src.to(dtype=dst.dtype, device=dst.device)
            own[key] = new
            adapted.append(key)
        elif key == "card_printed.weight" and src.ndim == 2 and dst.ndim == 2 and src.shape[0] == dst.shape[0] and src.shape[1] <= dst.shape[1]:
            new = torch.zeros_like(dst)
            new[:, :src.shape[1]] = src.to(dtype=dst.dtype, device=dst.device)
            own[key] = new
            adapted.append(key)
        elif key in HEAD_KEYS and src.ndim == dst.ndim and src.shape[1:] == dst.shape[1:]:
            if src.shape[0] == 1 and dst.shape[0] > 1:
                src_t = src.to(dtype=dst.dtype, device=dst.device)
                new = torch.empty_like(dst)
                new[0] = src_t[0]
                # Opponents are negatively correlated under zero-sum; preserve zero-sum expectation across seats.
                new[1:] = -src_t / (dst.shape[0] - 1)
                own[key] = new
            adapted.append(key)
        else:
            raise ValueError(f"incompatible shape for {key}: {tuple(src.shape)} != {tuple(dst.shape)}")
    for key in own:
        if key not in state_dict:
            if key in HEAD_KEYS or key.startswith("aux."):
                adapted.append(key)
            else:
                raise ValueError(f"missing state_dict key: {key}")
    net.load_state_dict(own, strict=True)
    return adapted
