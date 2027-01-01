"""Arkos 2.2 Universal (`FastArkNovaV21UFPNet`, `enc_v21u`, `max_seats=4`) Zero-Drift Expansion.

Extends `FastArkNovaV21FPNet` (`Arkos 2.2 1.80B`) cleanly to full player-count (`2P/3P/4P`) and
full-rules (`Base/Marine` x `Draft/NoDraft` x `Standard/Peaceful` x `All 25 Maps` x `Promos`) while
preserving exact Step-0 mathematical identity (`kl0 < 1e-6`, `max|d_logit| < 1e-4`,
`max|d_Vworld| < 1e-4`, `max|d_Vobs| < 1e-4`) on 2P Marine+Draft relative to `ema_1800M_vobs_v2_clean.pt`.

Locked V21U 3-Slab Binary Contract (matches `crates/arknova-encode/src/v21.rs` byte-for-byte):
  - `V21U_MAX_SEATS = 4` (`assume_full_seats = False`, `euclid_rel_seat = False`)
  - `fp16_slab` (`[B, 1452 + pk * 24]`):
      * `[0:815]`    : `scalars_4p` (`TOTAL_SCALARS_4P = 815`, exact `u19/v17.rs` layout)
      * `[815:885]`  : `v20_global` (`70`: `me` + `opp_primary`)
      * `[885:962]`  : `scalars_v21_delta` (`77`: `me` + `opp_primary`)
      * `[962:1122]` : `action_slots` (`160` = `2 * 5 * 16`, `[me, opp_primary]`)
      * `[1122:1252]`: `pub_history_v2` (`130`, `[me, opp_primary]`)
      * `[1252:1452]`: `u4p_extra` (`200` = `opp_extra_0[100] + opp_extra_1[100]`; strictly `0.0` on 2P;
                       `[100:200] == 0.0` on 3P)
      * `[1452:]`    : `packed_set_extras` (`pk * 24`, `V21U_SET_EXTRA = 24`, `max_pk = 314`)
      * Note `[885:1252]` is contiguous `367d` `v21_side_in` and `[1252:1452]` is contiguous `200d` `u4p_side_in`!
  - `int_u8_slab` (`[B, 5336 + pk]`): `maps_dyn[4, 58, 23]` (`5336` bytes) + `packed_slot_kind[pk]`
    (slices `0..11`, `V21U_PAD_SLOT_KIND = 12`).
  - `int_i16_slab` (`[B, 6 + pk]`): `context[2]` + `maps_bid[4]` + `packed_card_ids[pk]`.
  - `opt_slab`: verbatim `opt_fp16[M, 42]`, `opt_i16_slab[M, 13]`, `opt_u8_slab[M, 6]`, `counts[B]`, `owner[M]`.
  - `priv_slab`: `priv_sets[B, 38]` + `priv_fp16_slab[B, 59]` (verbatim on 2P, deterministically zeroed
    on 3P/4P per `RT-84`; physically omitted/`None` on all public `PolicyOnly` / `V_obs` calls!).

Zero-Drift Multi-Seat Architecture Guarantees:
  1. All 6 pretrained `*_v20_side` (`198d`) and `*_v21_side` (`367d`) modules stay 100% verbatim in width.
  2. Parallel zero-init `pol_u4p_side`, `value_trunk_u4p_side`, and `obs_val_u4p_side`
     (`_RMSNorm(200) -> Linear(200, 256) -> SiLU -> zero Linear(hidden)`) ingest `u4p_extra[200]` and
     are strictly zero-masked whenever `n_players == 2` (`active_seats[2] + active_seats[3] == 0.0`,
     zero-host-sync CUDA/HIP Graph safe!) so 2P outputs suffer ZERO bias leakage even after 3P/4P training.
  3. `_vp_lead_tanh` generalizes to `me.vp - max_{j != me, active} opp_j.vp` (bit-identical on 2P).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arknova.rl import encode
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    OBS_MULTIHEAD_PREFIXES,
    V20_GLOBAL_DIM,
    V20_HISTORY_DIM,
    _RMSNorm,
    _ResBlock,
    _act_dtype,
    _embed_pad0_fast,
    log_probabilities,
)

V21U_FP_SCHEMA_VERSION = 1
V21U_FP_ARCH_NAME = "v21u_fp"
V21U_ENCODER_VERSION = 21
V21U_MAX_SEATS = 4

# Exact locked `V21U` 3-slab layout constants (`crates/arknova-encode/src/v21.rs`)
V21U_SCALARS_V18_DIM = 815           # [0:815]
V21U_V20_GLOBAL_DIM = V20_GLOBAL_DIM  # 70 -> [815:885]
V21U_SCALARS_DELTA_DIM = 77          # 77 -> [885:962]
V21U_ACTION_SLOTS_DIM = 160          # 160 -> [962:1122]
V21U_PUB_HISTORY_V2_DIM = 130        # 130 -> [1122:1252]
V21U_EXTRA_DIM = 200                 # 200 -> [1252:1452]
V21U_FP16_STATE_HEADER = (
    V21U_SCALARS_V18_DIM
    + V21U_V20_GLOBAL_DIM
    + V21U_SCALARS_DELTA_DIM
    + V21U_ACTION_SLOTS_DIM
    + V21U_PUB_HISTORY_V2_DIM
    + V21U_EXTRA_DIM
)  # 1452
V21U_SIDE_DIM = V21U_SCALARS_DELTA_DIM + V21U_ACTION_SLOTS_DIM + V21U_PUB_HISTORY_V2_DIM  # 367
V21U_SIDE_HIDDEN_DEFAULT = 512
V21U_U4P_HIDDEN_DEFAULT = 256

V21U_SET_EXTRA = 24       # 18 (v20) + 6 (v21)
V21U_MAP_DYN = 23         # 21 (v20) + 2 (v21)
V21U_OPT_NUMBERS = 42     # 34 (v20) + 8 (v21)
V21U_OPT_I16_STRIDE = 13
V21U_OPT_U8_STRIDE = 6
V21U_INT_MAP_DYN_BYTES = V21U_MAX_SEATS * encode.N_CELLS * V21U_MAP_DYN  # 5336
V21U_INT_I16_HEADER = 2 + V21U_MAX_SEATS  # 6 (context[2] + maps_bid[4])
V21U_N_SET_SLOTS_4P = 314
V21U_PAD_SLOT_KIND = 12   # 12 real slices (0..11), 12 = pad
V21U_PRIV_SLOTS = 38
V21U_PRIV_FP16_STRIDE = 59  # 38 (positions) + 21 (scalars)
V21U_ACTIVE_SEATS_OFF = 4 * int(encode._PLAYER_SCALAR_WIDTH)  # 404 -> active_seats[0..4]

V21U_U4P_SIDE_PREFIXES: tuple[str, ...] = (
    "pol_u4p_side.",
    "value_trunk_u4p_side.",
    "obs_val_u4p_side.",
)
V21U_BOUNDARY_PREFIXES: tuple[str, ...] = (
    "input_norm.",
    "policy_trunk.0.",
    "value_trunk.0.",
    "set_kind.",
    "map_seat.",
    "hex_film_norm.",
    "hex_film_mlp.0.",
    "pol_u4p_side.",
    "value_trunk_u4p_side.",
    "val_head.",
    "mgn_head.",
    "aux_scalars.",
    "aux_binary.",
    "aux_inc_world.",
)
V21U_NEW_PARAM_PREFIXES: tuple[str, ...] = (
    "pol_u4p_side.",
    "value_trunk_u4p_side.",
    "input_norm.",
    "set_kind.",
    "map_seat.",
)
V21U_FP_SIDE_PREFIXES: tuple[str, ...] = (
    "pol_v21_side",
    "value_trunk_v21_side",
    "pol_extra_blocks",
    "pol_u4p_side",
    "value_trunk_u4p_side",
    "obs_val_u4p_side",
)
V21U_FP_HEX_SPATIAL_PREFIXES: tuple[str, ...] = (
    "hex_gnn.",
    "map_cell.",
    "map_cell_pos",
    "map_seat.",
    "map_out_norm.",
    "v19_cell_proj.",
    "hex_film_norm.",
    "hex_film_mlp.",
)
V21U_FP_VAL_RL_PREFIXES: tuple[str, ...] = (
    "value_trunk.",
    "value_trunk_v20_side.",
    "value_trunk_v21_side.",
    "value_trunk_u4p_side.",
    "val_head.",
    "mgn_head.",
    "vp_skip",
    "priv_kind.",
    "priv_position.",
    "priv_norm.",
    "aux_scalars.",
    "aux_binary.",
    "aux_inc_world.",
)
V21U_OBS_MULTIHEAD_PREFIXES: tuple[str, ...] = OBS_MULTIHEAD_PREFIXES + ("obs_val_u4p_side",)
V21U_FP_FROZEN_PPO_PREFIXES: tuple[str, ...] = (
    "obs_value_trunk.",
    "obs_val_v20_side.",
    "obs_val_u4p_side.",
    "obs_val_head.",
    "obs_mgn_head.",
    "obs_belief_trunk.",
    "obs_belief_v20_side.",
    "obs_belief_final_head.",
    "obs_belief_hand_head.",
    "obs_val_err_head.",
    "obs_history_enc.",
    "obs_opp_intent_head.",
    "aux_inc_obs.",
    "vsearch_",
    "vrank_",
)


def _as_tensor_fp16_safe(arr: Any) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        t = arr
    else:
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype == torch.uint16:
        t = t.view(torch.float16)
    return t


def reconstruct_pub_history_v1_from_v2(ph2: torch.Tensor) -> torch.Tensor:
    """Invert `encode_pub_history_v2` (`public_history.rs`) back into `pub_history_v1[B, 128]` semantics."""
    if ph2.ndim != 2 or int(ph2.shape[1]) < V21U_PUB_HISTORY_V2_DIM:
        raise ValueError(
            f"reconstruct_pub_history_v1_from_v2 expected [B, >={V21U_PUB_HISTORY_V2_DIM}], got {tuple(ph2.shape)}"
        )
    ph2_f = ph2.float()
    b = int(ph2_f.shape[0])
    out = torch.zeros((b, V20_HISTORY_DIM), dtype=torch.float32, device=ph2_f.device)
    out[:, 0:16] = ph2_f[:, 0:16]
    out[:, 16:32] = ph2_f[:, 32:48]
    net_tag = ph2_f[:, 64:80]
    out[:, 32:48] = net_tag.clamp(0.0, 1.0)
    out[:, 48:64] = (-net_tag).clamp(0.0, 1.0)
    out[:, 64:96] = ph2_f[:, 80:112]
    return out


def unpack_v21u_slab_for_v21ufp(
    batch: dict[str, Any],
    *,
    include_priv: bool = False,
    include_options: bool = True,
    pack_len: int | None = None,
) -> dict[str, Any]:
    """Convert a native `enc_v21u` 3-slab batch (or already-unpacked `v21u` dict) for `FastArkNovaV21UFPNet`.

    Physically NEVER reads `priv_slab` / `priv_sets` / `priv_fp16_slab` when `include_priv=False`.
    """
    if "fp16_slab" not in batch:
        out = dict(batch)
        if not include_priv:
            out.pop("priv_sets", None)
            out.pop("priv_positions", None)
            out.pop("priv_scalars", None)
            out.pop("priv_slab", None)
        if "v21_side_in" not in out:
            if all(k in out for k in ("scalars_v21_delta", "action_slots", "pub_history_v2")):
                out["v21_side_in"] = torch.cat(
                    [
                        out["scalars_v21_delta"].float(),
                        out["action_slots"].float(),
                        out["pub_history_v2"].float(),
                    ],
                    dim=-1,
                )
        return out

    fp16 = _as_tensor_fp16_safe(batch["fp16_slab"])
    int_slab = batch.get("int_slab")
    if isinstance(int_slab, dict):
        u8 = _as_tensor_fp16_safe(int_slab["u8_slab"])
        i16 = _as_tensor_fp16_safe(int_slab["i16_slab"])
    else:
        u8 = _as_tensor_fp16_safe(batch["int_u8_slab"])
        i16 = _as_tensor_fp16_safe(batch["int_i16_slab"])

    bsz = int(fp16.shape[0])
    raw_pk = int(i16.shape[1]) - V21U_INT_I16_HEADER
    pk = raw_pk if pack_len is None else min(raw_pk, int(pack_len))

    ph2 = fp16[:, 1122:1252].float()
    if "pub_history" in batch and batch["pub_history"] is not None:
        pub_h1 = _as_tensor_fp16_safe(batch["pub_history"]).float()
    else:
        pub_h1 = reconstruct_pub_history_v1_from_v2(ph2)

    # Contiguous slices directly from fp16_slab (zero scatter copy on GPU!)
    v21_side_in = fp16[:, 885:1252].float()       # [77 | 160 | 130] = 367d
    u4p_side_in = fp16[:, 1252:1452].float()      # 200d (strictly 0.0 on 2P!)

    out = {
        "encoder_version": V21U_ENCODER_VERSION,
        "max_seats": V21U_MAX_SEATS,
        "pack_len": pk,
        "scalars": fp16[:, :V21U_SCALARS_V18_DIM].float(),
        "v20_global": fp16[:, 815:885].float(),
        "pub_history": pub_h1,
        "pub_history_v2": ph2,
        "v21_side_in": v21_side_in,
        "u4p_side_in": u4p_side_in,
        "context": i16[:, 0:2],
        "maps_bid": i16[:, 2:6],
        "packed_card_ids": i16[:, V21U_INT_I16_HEADER : V21U_INT_I16_HEADER + pk],
        "packed_set_extras": fp16[
            :, V21U_FP16_STATE_HEADER : V21U_FP16_STATE_HEADER + pk * V21U_SET_EXTRA
        ]
        .view(bsz, pk, V21U_SET_EXTRA)
        .float(),
        "packed_slot_kind": u8[:, V21U_INT_MAP_DYN_BYTES : V21U_INT_MAP_DYN_BYTES + pk],
        "maps_dyn": u8[:, :V21U_INT_MAP_DYN_BYTES].view(bsz, V21U_MAX_SEATS, encode.N_CELLS, V21U_MAP_DYN),
    }

    if include_options:
        opt_slab = batch.get("opt_slab")
        if isinstance(opt_slab, dict):
            opt_fp16 = _as_tensor_fp16_safe(opt_slab["fp16"])
            opt_i16 = _as_tensor_fp16_safe(opt_slab["i16_slab"])
            opt_u8 = _as_tensor_fp16_safe(opt_slab["u8_slab"])
            counts = _as_tensor_fp16_safe(opt_slab["counts"])
            owner = _as_tensor_fp16_safe(opt_slab["owner"])
        elif "opt_fp16" in batch:
            opt_fp16 = _as_tensor_fp16_safe(batch["opt_fp16"])
            opt_i16 = _as_tensor_fp16_safe(batch["opt_i16_slab"])
            opt_u8 = _as_tensor_fp16_safe(batch["opt_u8_slab"])
            counts = _as_tensor_fp16_safe(batch["counts"])
            owner = _as_tensor_fp16_safe(batch["owner"])
        else:
            opt_fp16 = opt_i16 = opt_u8 = None
            counts = batch.get("counts")
            owner = batch.get("owner")

        if opt_fp16 is not None and opt_i16 is not None and opt_u8 is not None:
            out["option_words"] = opt_i16[:, 0:3]
            out["option_cards"] = opt_i16[:, 3:8]
            out["option_packed_slots"] = opt_i16[:, 8:13]
            out["option_numbers"] = opt_fp16[:, :V21U_OPT_NUMBERS].float()
            out["option_cell_ids"] = opt_u8[:, 0:5]
            out["option_build_cat"] = opt_u8[:, 5]
        if counts is not None:
            out["counts"] = _as_tensor_fp16_safe(counts)
        if owner is not None:
            out["owner"] = _as_tensor_fp16_safe(owner).long()

    if include_priv:
        priv_slab = batch.get("priv_slab")
        if isinstance(priv_slab, dict):
            p_sets = _as_tensor_fp16_safe(priv_slab["priv_sets"])
            p_fp16 = _as_tensor_fp16_safe(priv_slab["priv_fp16_slab"])
        elif "priv_sets" in batch and "priv_fp16_slab" in batch:
            p_sets = _as_tensor_fp16_safe(batch["priv_sets"])
            p_fp16 = _as_tensor_fp16_safe(batch["priv_fp16_slab"])
        else:
            p_sets = p_fp16 = None
        if p_sets is not None and p_fp16 is not None:
            out["priv_sets"] = p_sets
            out["priv_positions"] = p_fp16[:, :V21U_PRIV_SLOTS].unsqueeze(-1).float()
            out["priv_scalars"] = p_fp16[:, V21U_PRIV_SLOTS:V21U_PRIV_FP16_STRIDE].float()

    return out


class FastArkNovaV21UFPNet(FastArkNovaPPONet):
    """Universal 2P/3P/4P zero-drift `enc_v21u` expansion of `FastArkNovaV21FPNet` (`Arkos 2.2 1.80B`)."""

    def __init__(
        self,
        base_ppo_cfg: dict[str, Any],
        *,
        v21_side_hidden: int = V21U_SIDE_HIDDEN_DEFAULT,
        u4p_side_hidden: int = V21U_U4P_HIDDEN_DEFAULT,
        extra_pol_blocks: int = 0,
        strict_v21_inputs: bool = True,
    ) -> None:
        cfg_in = dict(base_ppo_cfg)
        cfg_in["max_seats"] = V21U_MAX_SEATS
        cfg_in["assume_full_seats"] = False
        cfg_in["fixed_board_id"] = None
        if bool(cfg_in.get("use_option_film", False)):
            raise ValueError("FastArkNovaV21UFPNet forbids OptionFiLM!")
        if bool(cfg_in.get("use_policy_moe", False)):
            raise ValueError("FastArkNovaV21UFPNet requires dense policy_trunk (use_policy_moe=False)!")
        if str(cfg_in.get("value_head", "mse")).strip().lower() != "mse":
            raise ValueError(
                f"FastArkNovaV21UFPNet enforces scalar MSE v_rl; got value_head={cfg_in.get('value_head')!r}"
            )
        if not bool(cfg_in.get("enc_v20", False)):
            raise ValueError("FastArkNovaV21UFPNet must expand a v20 base config (enc_v20=True)!")
        if int(extra_pol_blocks) < 0:
            raise ValueError(f"extra_pol_blocks must be >= 0, got {extra_pol_blocks}")

        self.base_ppo_cfg: dict[str, Any] = copy.deepcopy(cfg_in)
        super().__init__(**cfg_in)
        # Decouple static tables from module-level cache so checkpoint loads never mutate shared arrays.
        self.card_features = self.card_features.clone()
        self.board_table = self.board_table.clone()

        self.arch_name = V21U_FP_ARCH_NAME
        self.encoder_version = V21U_ENCODER_VERSION
        self.enc_v21 = True
        self.is_universal = True
        self.strict_v21_inputs = bool(strict_v21_inputs)
        self.vrl_head_type = "mse"
        self.v21_side_dim = V21U_SIDE_DIM
        self.v21_side_hidden = int(v21_side_hidden)
        self.u4p_side_dim = V21U_EXTRA_DIM
        self.u4p_side_hidden = int(u4p_side_hidden)
        self.extra_pol_blocks = int(extra_pol_blocks)
        self.arch_preset = f"v21u_fp_eb{self.extra_pol_blocks}"
        self.norm_version = 1

        self._set_extra_dim = V21U_SET_EXTRA
        self._dyn_cell_dim = V21U_MAP_DYN
        self._opt_num_dim = V21U_OPT_NUMBERS

        # Widen the 3 input projections to exact `v21` widths (verbatim match with `1.80B`!)
        self.card_context = nn.Linear(V21U_SET_EXTRA, self.card_dim)
        self.map_cell = nn.Linear(V21U_MAP_DYN + encode.BOARD_FEATURES, self.map_cell_dim)
        self.opt_dense = nn.Linear(
            V21U_OPT_NUMBERS + 5 + 2 * self.map_cell_dim,
            self.option_dim,
        )

        trunk_hidden = int(self.policy_trunk[0].out_features)
        eff_val_hidden = int(self.value_trunk[0].out_features)

        # Verbatim `1.80B` `v21` side-adapters (`367d`)
        self.pol_v21_side = nn.Sequential(
            _RMSNorm(self.v21_side_dim),
            nn.Linear(self.v21_side_dim, self.v21_side_hidden),
            nn.SiLU(),
            nn.Linear(self.v21_side_hidden, trunk_hidden),
        )
        self.value_trunk_v21_side = nn.Sequential(
            _RMSNorm(self.v21_side_dim),
            nn.Linear(self.v21_side_dim, self.v21_side_hidden),
            nn.SiLU(),
            nn.Linear(self.v21_side_hidden, eff_val_hidden),
        )

        # Parallel zero-init `u4p_side` adapters (`200d`, strictly zero-masked when n_players == 2!)
        self.pol_u4p_side = nn.Sequential(
            _RMSNorm(self.u4p_side_dim),
            nn.Linear(self.u4p_side_dim, self.u4p_side_hidden),
            nn.SiLU(),
            nn.Linear(self.u4p_side_hidden, trunk_hidden),
        )
        self.value_trunk_u4p_side = nn.Sequential(
            _RMSNorm(self.u4p_side_dim),
            nn.Linear(self.u4p_side_dim, self.u4p_side_hidden),
            nn.SiLU(),
            nn.Linear(self.u4p_side_hidden, eff_val_hidden),
        )
        if self.use_obs_value and self.obs_value_trunk is not None:
            obs_hid = int(self.obs_value_trunk[0].out_features)
            self.obs_val_u4p_side: nn.Sequential | None = nn.Sequential(
                _RMSNorm(self.u4p_side_dim),
                nn.Linear(self.u4p_side_dim, self.u4p_side_hidden),
                nn.SiLU(),
                nn.Linear(self.u4p_side_hidden, obs_hid),
            )
        else:
            self.obs_val_u4p_side = None

        self.pol_extra_blocks = nn.ModuleList(
            [_ResBlock(trunk_hidden, use_swiglu=self.use_swiglu) for _ in range(self.extra_pol_blocks)]
        )

        self.zero_u4p_extensions()

        self.v21u_fp_cfg: dict[str, Any] = {
            "arch": V21U_FP_ARCH_NAME,
            "v21u_fp_schema_version": V21U_FP_SCHEMA_VERSION,
            "encoder_version": V21U_ENCODER_VERSION,
            "max_seats": V21U_MAX_SEATS,
            "is_universal": True,
            "strict_v21_inputs": self.strict_v21_inputs,
            "v21_side_dim": self.v21_side_dim,
            "v21_side_hidden": self.v21_side_hidden,
            "u4p_side_dim": self.u4p_side_dim,
            "u4p_side_hidden": self.u4p_side_hidden,
            "extra_pol_blocks": self.extra_pol_blocks,
            "vrl_head_type": "mse",
            "hex_gnn_layers": int(self.hex_gnn_layers),
            "use_option_film": False,
        }

    @torch.no_grad()
    def zero_u4p_extensions(self) -> None:
        """Reset ONLY the new 3P/4P `u4p_side` output projections to exact `0.0`."""
        for mod in (self.pol_u4p_side, self.value_trunk_u4p_side, self.obs_val_u4p_side):
            if mod is not None:
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)

    def _check_batch_enc_meta(
        self,
        batch: dict[str, Any],
        *,
        allow_zero_pad_graft: bool = False,
    ) -> None:
        for k in ("encoder_version", "enc_version"):
            if k in batch and batch[k] is not None:
                v = batch[k]
                v_int = int(v.item()) if isinstance(v, torch.Tensor) else int(v)
                if v_int != V21U_ENCODER_VERSION:
                    raise ValueError(
                        f"FastArkNovaV21UFPNet expected encoder_version={V21U_ENCODER_VERSION}, got batch[{k!r}]={v_int}"
                    )

    def _build_v21_side_input(
        self,
        batch: dict[str, Any] | None,
        b: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        v21_in = batch.get("v21_side_in") if batch is not None else None
        if v21_in is None:
            if self.strict_v21_inputs:
                raise ValueError(
                    "strict_v21_inputs: missing required 'v21_side_in' tensor [B, 367] in batch!"
                )
            return torch.zeros((b, self.v21_side_dim), device=device, dtype=dtype)
        t = v21_in.to(device=device, dtype=dtype)
        if t.ndim != 2 or int(t.shape[0]) != b or int(t.shape[1]) != self.v21_side_dim:
            raise ValueError(
                f"v21_side_in shape mismatch: got {tuple(t.shape)}, expected ({b}, {self.v21_side_dim})"
            )
        return t

    def _build_u4p_side_input_and_mask(
        self,
        batch: dict[str, Any] | None,
        b: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(u4p_in[B, 200], mp_mask[B, 1])` where `mp_mask == 0.0` strictly on 2P states!"""
        u4p_in = batch.get("u4p_side_in") if batch is not None else None
        if u4p_in is None:
            if self.strict_v21_inputs:
                raise ValueError(
                    "strict_v21_inputs: missing required 'u4p_side_in' tensor [B, 200] in batch!"
                )
            u_t = torch.zeros((b, self.u4p_side_dim), device=device, dtype=dtype)
        else:
            u_t = u4p_in.to(device=device, dtype=dtype)
            if u_t.ndim != 2 or int(u_t.shape[0]) != b or int(u_t.shape[1]) != self.u4p_side_dim:
                raise ValueError(
                    f"u4p_side_in shape mismatch: got {tuple(u_t.shape)}, expected ({b}, {self.u4p_side_dim})"
                )
        mp_explicit = batch.get("mp_mask") if batch is not None else None
        sc = batch.get("scalars") if batch is not None else None
        if mp_explicit is not None:
            mp_mask = mp_explicit.to(device=device, dtype=dtype).reshape(b, 1)
        elif sc is not None and sc.ndim == 2 and int(sc.shape[1]) >= V21U_ACTIVE_SEATS_OFF + 4:
            # active_seats[2] + active_seats[3] > 0.5 iff n_players >= 3 (zero-host-sync CUDA-Graph safe!)
            mp_mask = (sc[:, V21U_ACTIVE_SEATS_OFF + 2 : V21U_ACTIVE_SEATS_OFF + 4].sum(dim=-1, keepdim=True) > 0.5).to(
                dtype
            )
        else:
            mp_mask = (u_t.abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype)
        return u_t, mp_mask

    def _vp_lead_tanh(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact `tanh((VP_me - max_{active opp} VP_opp) / 20.0)` (bit-identical to 2P when seats 2..3 inactive)."""
        sc = batch["scalars"].float()
        pw = int(encode._PLAYER_SCALAR_WIDTH)
        act_off = V21U_ACTIVE_SEATS_OFF
        me_vp = sc[:, 9]
        opp1_vp = sc[:, pw + 9]
        opp2_vp = torch.where(sc[:, act_off + 2] > 0.5, sc[:, 2 * pw + 9], torch.full_like(opp1_vp, -1e4))
        opp3_vp = torch.where(sc[:, act_off + 3] > 0.5, sc[:, 3 * pw + 9], torch.full_like(opp1_vp, -1e4))
        best_opp = torch.maximum(opp1_vp, torch.maximum(opp2_vp, opp3_vp))
        return torch.tanh((me_vp - best_opp) * 5.0)

    @torch.no_grad()
    def refresh_static_tables_from_oracle(self) -> dict[str, Any]:
        """Refresh `card_features` (300 cards), `board_table` (51 Base+Marine boards), and `v19_board_table` from active Oracle."""
        if hasattr(encode, "_CARD_FEATURES"):
            encode._CARD_FEATURES = None
        if hasattr(encode, "_BOARDS") and isinstance(encode._BOARDS, dict):
            encode._BOARDS.clear()
        if hasattr(encode, "_BOARD_TABLE"):
            encode._BOARD_TABLE = None
        new_cf = torch.from_numpy(np.array(encode.card_features(), copy=True)).to(
            device=self.card_features.device,
            dtype=self.card_features.dtype,
        )
        new_bt = torch.from_numpy(np.array(encode.board_table(), copy=True)).to(
            device=self.board_table.device,
            dtype=self.board_table.dtype,
        )
        if tuple(new_cf.shape) != tuple(self.card_features.shape):
            raise ValueError(
                f"refresh_static_tables_from_oracle: card_features shape mismatch "
                f"{tuple(new_cf.shape)} != {tuple(self.card_features.shape)}"
            )
        if tuple(new_bt.shape) != tuple(self.board_table.shape):
            raise ValueError(
                f"refresh_static_tables_from_oracle: board_table shape mismatch "
                f"{tuple(new_bt.shape)} != {tuple(self.board_table.shape)}"
            )
        cf_rows = torch.nonzero((self.card_features != new_cf).any(dim=1), as_tuple=False).flatten().tolist()
        bt_rows = torch.nonzero((self.board_table != new_bt).any(dim=(1, 2)), as_tuple=False).flatten().tolist()
        self.card_features.copy_(new_cf)
        self.board_table.copy_(new_bt)
        v19_rows: list[int] = []
        if getattr(self, "use_v19_map_features", False) and getattr(self, "v19_board_table", None) is not None:
            from python.ppo.v19_map_features import build_v19_board_table

            new_v19_t, _ = build_v19_board_table(max_seats=int(self.max_seats))
            new_v19 = new_v19_t.to(
                device=self.v19_board_table.device,
                dtype=self.v19_board_table.dtype,
            )
            if tuple(new_v19.shape) == tuple(self.v19_board_table.shape):
                v19_rows = torch.nonzero((self.v19_board_table != new_v19).any(dim=1), as_tuple=False).flatten().tolist()
                self.v19_board_table.copy_(new_v19)
        had_fast_cache = getattr(self, "_fast_infer_cache", None) is not None
        if had_fast_cache:
            fc_dt = self._fast_infer_cache.get("dtype") if isinstance(self._fast_infer_cache, dict) else None
            self._fast_infer_cache = None
            if (not self.training) and hasattr(self, "enable_fast_inference"):
                self.enable_fast_inference(use_bf16=(fc_dt == torch.bfloat16))
        return {
            "oracle_encode_file": str(getattr(encode, "__file__", "")),
            "card_rows_changed": len(cf_rows),
            "board_rows_changed": len(bt_rows),
            "v19_rows_changed": len(v19_rows),
            "fast_cache_rebuilt": had_fast_cache,
        }

    def _encode_maps(
        self,
        batch: dict[str, torch.Tensor],
        *,
        v19_seat: torch.Tensor | None = None,
        moe_gates: torch.Tensor | None = None,
        hex_film: torch.Tensor | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact `F.embedding(bids, bp)` 4-seat HexGNN with inactive seat zeroing (`assume_full_seats=False`)."""
        w = self.map_cell.weight
        ad = _act_dtype(w.dtype)
        c_dyn = self._dyn_cell_dim
        dyn = batch["maps_dyn"]
        if dyn.ndim != 4 or int(dyn.shape[1]) != self.max_seats or int(dyn.shape[2]) != encode.N_CELLS:
            raise ValueError(
                f"maps_dyn shape mismatch: got {tuple(dyn.shape)}, expected "
                f"(B, {self.max_seats}, {encode.N_CELLS}, {c_dyn})"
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

        bids = bids_chk.long().clamp_min(0)
        bp = (
            fc["bp_flat"]
            if fc is not None
            else (F.linear(self.board_table.to(ad), w_b, bias_d) + pos_d.unsqueeze(0)).reshape(
                self.board_table.shape[0], -1
            )
        )
        layout_h = F.embedding(bids.reshape(-1), bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
        pre = F.linear(dyn, w_d) + layout_h + seat_d.view(1, self.max_seats, 1, -1)
        if v19_bias is not None:
            pre = pre + v19_bias
        h = F.silu(pre)

        h3 = h.view(b * self.max_seats, encode.N_CELLS, self.map_cell_dim)
        film_g_layers: list[torch.Tensor] | None = None
        film_b_layers: list[torch.Tensor] | None = None
        if hex_film is not None and self.use_hex_state_film:
            hf = hex_film.view(b, self.hex_gnn_layers, 2, self.map_cell_dim)
            s0m = self._hex_film_seat0_mask.to(ad)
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

        sm = (bids > 0).reshape(b * self.max_seats, 1, 1).to(ad)
        h3 = h3 * sm
        if fc is not None:
            hex_fc = fc["hex_layers"]
            for li, layer in enumerate(self.hex_gnn):
                fg = film_g_layers[li] if film_g_layers is not None else None
                fb = film_b_layers[li] if film_b_layers is not None else None
                a_all, w_cat, bias_58, n_hops = hex_fc[li]
                h3 = layer.forward_assoc_fast(
                    h3, a_all, w_cat, bias_58, n_hops, moe_gates=None, film_gamma=fg, film_beta=fb
                ) * sm
            if self.map_out_norm is not None:
                h3 = self.map_out_norm(h3) * sm
        else:
            adj1 = self.hex_adj.to(ad)
            adj2 = self.hex_adj2.to(ad)
            adj3 = self.hex_adj3.to(ad) if self.hex_use_3hop else None
            for li, layer in enumerate(self.hex_gnn):
                fg = film_g_layers[li] if film_g_layers is not None else None
                fb = film_b_layers[li] if film_b_layers is not None else None
                h3 = layer(h3, adj1, adj2, adj3, moe_gates=None, film_gamma=fg, film_beta=fb) * sm
            if self.map_out_norm is not None:
                h3 = self.map_out_norm(h3) * sm

        h4 = h3.view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
        pooled = torch.cat([h4.mean(dim=2), h4.amax(dim=2)], dim=-1).reshape(b, -1)
        return pooled, h4[:, 0]

    def _run_policy_trunk(
        self,
        inputs: torch.Tensor,
        moe_gates: torch.Tensor | None,
        batch: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        assert isinstance(self.policy_trunk, nn.Sequential)
        h = self.policy_trunk[0](inputs)
        if self.pol_v20_side is not None:
            v20_in = self._build_v20_side_input(batch, inputs.shape[0], inputs.device, inputs.dtype)
            h = h + self.pol_v20_side(v20_in).to(inputs.dtype)
        v21_in = self._build_v21_side_input(batch, inputs.shape[0], inputs.device, inputs.dtype)
        h = h + self.pol_v21_side(v21_in).to(inputs.dtype)
        u4p_in, mp_mask = self._build_u4p_side_input_and_mask(batch, inputs.shape[0], inputs.device, inputs.dtype)
        h = h + self.pol_u4p_side(u4p_in).to(inputs.dtype) * mp_mask

        n_pre_tail = len(self.policy_trunk) - 3
        for layer in self.policy_trunk[1:n_pre_tail]:
            h = layer(h)
        for blk in self.pol_extra_blocks:
            h = blk(h)
        for layer in self.policy_trunk[n_pre_tail:]:
            h = layer(h)
        return h

    def _run_obs_value_trunk(
        self,
        inputs: torch.Tensor,
        batch: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Strictly public zero-leak `obs_value_trunk` with `obs_val_v20_side` + masked `obs_val_u4p_side`."""
        assert self.obs_value_trunk is not None
        h = self.obs_value_trunk[0](inputs)
        side_v20 = getattr(self, "obs_val_v20_side", None)
        if side_v20 is not None:
            v20_in = self._build_v20_side_input(batch, inputs.shape[0], inputs.device, inputs.dtype)
            h = h + side_v20(v20_in).to(inputs.dtype)
        if self.obs_val_u4p_side is not None:
            u4p_in, mp_mask = self._build_u4p_side_input_and_mask(batch, inputs.shape[0], inputs.device, inputs.dtype)
            h = h + self.obs_val_u4p_side(u4p_in).to(inputs.dtype) * mp_mask
        for layer in self.obs_value_trunk[1:]:
            h = layer(h)
        return h

    def _encode_value_state(
        self,
        batch: dict[str, Any],
        cards: torch.Tensor,
        inputs: torch.Tensor,
        *,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> torch.Tensor:
        v_in = self._build_value_in(batch, cards, inputs, allow_zero_pad_graft=allow_zero_pad_graft)
        trunk = self.value_trunk
        h = trunk[0](v_in)
        if self.value_trunk_v20_side is not None:
            v20_in = self._build_v20_side_input(batch, v_in.shape[0], v_in.device, v_in.dtype)
            h = h + self.value_trunk_v20_side(v20_in).to(v_in.dtype)
        if self.value_trunk_v21_side is not None:
            v21_in = self._build_v21_side_input(batch, v_in.shape[0], v_in.device, v_in.dtype)
            h = h + self.value_trunk_v21_side(v21_in).to(v_in.dtype)
        if self.value_trunk_u4p_side is not None:
            u4p_in, mp_mask = self._build_u4p_side_input_and_mask(batch, v_in.shape[0], v_in.device, v_in.dtype)
            h = h + self.value_trunk_u4p_side(u4p_in).to(v_in.dtype) * mp_mask
        for layer in trunk[1:]:
            h = layer(h)
        return h

    def _score_options_with_raw_logits(
        self,
        unpacked: dict[str, Any],
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        p_opt_slots: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        owner = unpacked["owner"].long()
        ow = unpacked["option_words"].long()
        opt_cards_idx = unpacked["option_cards"].long()
        opt_numbers = unpacked["option_numbers"]
        cell_ids = unpacked["option_cell_ids"].long()
        pslots = (p_opt_slots if p_opt_slots is not None else unpacked["option_packed_slots"]).long()
        scalars = unpacked["scalars"]
        ctx0 = unpacked["context"][:, 0].long()
        b_cat = unpacked["option_build_cat"].long()
        common = self._score_options_common(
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
        logp, raw_logits = common[0], common[1]
        return logp, raw_logits, owner

    # --- Native `v21u` 3-Slab APIs ---

    def forward_policy_only(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly public Policy forward on native `v21u` 3-slab (ZERO `priv_*` access!)."""
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=False, include_options=True, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(ub, pack_len=eff_pk)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        logp, raw_logits, owner = self._score_options_with_raw_logits(
            ub, cards, card_tok, state, actor_cells, p_opt_slots
        )
        return {
            "logp": logp,
            "raw_logits": raw_logits,
            "owner": owner,
            "state": state,
            "actor_cells": actor_cells,
            "card_tok": card_tok,
        }

    def forward_value_only(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
        *,
        value_head: str = "rl",
        obs_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Value-only forward (`value_head='rl'` privileged on 2P / zero-priv on 3P/4P, or `'obs'` zero-leak)."""
        if obs_only or value_head == "obs":
            return self.forward_obs_value(batch, pack_len=pack_len)
        if value_head != "rl":
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'rl' or 'obs'")

        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=True, include_options=False, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        cards, _, inputs, _, _, _ = self._encode_state_full(ub, pack_len=eff_pk)
        v_state = self._encode_value_state(ub, cards, inputs)
        v_raw = self.val_head(v_state).float()
        m_raw = self.mgn_head(v_state).float()
        v_win, v_mgn = self.value_from_logits(v_raw, m_raw, batch=ub)
        out: dict[str, torch.Tensor] = {
            "v_win": v_win,
            "v_mgn": v_mgn,
            "v_win_std": torch.zeros_like(v_win),
            "val_pred": v_win,
            "mgn_pred_s": m_raw.float().squeeze(-1),
            "val_logits": v_raw.float(),
            "mgn_logits": m_raw.float(),
            "v_state": v_state,
        }
        if self.use_inc_aux and self.aux_inc_world is not None:
            out["aux_inc_world"] = self.aux_inc_world(v_state).float()
        if self.use_aux_heads and self.aux_binary is not None:
            out["aux_binary"] = self.aux_binary(v_state).float()
        return out

    def forward_obs_value(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly public zero-leak `V_obs` forward across 2P/3P/4P (ZERO `priv_*` access!)."""
        if (
            (not self.use_obs_value)
            or self.obs_value_trunk is None
            or self.obs_val_head is None
            or self.obs_mgn_head is None
        ):
            raise ValueError("forward_obs_value requested without obs_value_trunk!")
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=False, include_options=False, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        _, _, inputs, _, _, _ = self._encode_state_full(ub, pack_len=eff_pk)
        o_state = self._run_obs_value_trunk(inputs.detach(), batch=ub)
        ov_raw = self.obs_val_head(o_state).float()
        om_raw = self.obs_mgn_head(o_state).float()
        obs_win, obs_mgn = self.value_from_logits(ov_raw, om_raw, batch=ub)
        out: dict[str, torch.Tensor] = {
            "v_win": obs_win,
            "v_mgn": obs_mgn,
            "v_win_std": torch.zeros_like(obs_win),
            "obs_win": obs_win,
            "obs_mgn": obs_mgn,
            "val_pred": obs_win,
            "mgn_pred_s": om_raw.squeeze(-1),
            "obs_val_logits": ov_raw,
            "obs_mgn_logits": om_raw,
        }
        if self.use_inc_aux and self.aux_inc_obs is not None:
            out["aux_inc_obs"] = self.aux_inc_obs(o_state).float()
        return out

    def forward_joint_pqv(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
        *,
        value_head: str = "rl",
    ) -> dict[str, torch.Tensor]:
        """Single-encode joint Policy + Value forward on native `v21u` 3-slab."""
        if value_head == "obs":
            ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=False, include_options=True, pack_len=pack_len)
            eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
            cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(ub, pack_len=eff_pk)
            state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
            logp, raw_logits, owner = self._score_options_with_raw_logits(
                ub, cards, card_tok, state, actor_cells, p_opt_slots
            )
            o_state = self._run_obs_value_trunk(inputs.detach(), batch=ub)
            v_raw = self.obs_val_head(o_state).float()
            m_raw = self.obs_mgn_head(o_state).float()
            v_win, v_mgn = self.value_from_logits(v_raw, m_raw, batch=ub)
            return {
                "logp": logp,
                "raw_logits": raw_logits,
                "owner": owner,
                "state": state,
                "actor_cells": actor_cells,
                "card_tok": card_tok,
                "v_win": v_win,
                "v_mgn": v_mgn,
                "v_win_std": torch.zeros_like(v_win),
                "val_pred": v_win,
                "mgn_pred_s": m_raw.squeeze(-1),
            }
        if value_head != "rl":
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'rl' or 'obs'")

        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=True, include_options=True, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(ub, pack_len=eff_pk)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        logp, raw_logits, owner = self._score_options_with_raw_logits(
            ub, cards, card_tok, state, actor_cells, p_opt_slots
        )
        v_state = self._encode_value_state(ub, cards, inputs)
        v_raw = self.val_head(v_state).float()
        m_raw = self.mgn_head(v_state).float()
        v_win, v_mgn = self.value_from_logits(v_raw, m_raw, batch=ub)
        out: dict[str, torch.Tensor] = {
            "logp": logp,
            "raw_logits": raw_logits,
            "owner": owner,
            "state": state,
            "actor_cells": actor_cells,
            "card_tok": card_tok,
            "v_win": v_win,
            "v_mgn": v_mgn,
            "v_win_std": torch.zeros_like(v_win),
            "val_pred": v_win,
            "mgn_pred_s": m_raw.float().squeeze(-1),
            "val_logits": v_raw.float(),
            "mgn_logits": m_raw.float(),
            "v_state": v_state,
        }
        if self.use_inc_aux and self.aux_inc_world is not None:
            out["aux_inc_world"] = self.aux_inc_world(v_state).float()
        if self.use_aux_heads and self.aux_binary is not None:
            out["aux_binary"] = self.aux_binary(v_state).float()
        return out

    # --- Static CUDA/HIP Graph Entrypoints (`Arkos22GraphRunner` max_seats=4) ---

    def graph_encode_policy_trunk(
        self,
        fp16_slab: torch.Tensor,
        int_u8_slab: torch.Tensor,
        int_i16_slab: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
        }
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=False, include_options=False)
        cards, card_tok, inputs, actor_cells, _, moe_gates = self._encode_state_full(ub)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        b_pad, l_pad, d_card = card_tok.shape
        flat_tok_pad0 = F.pad(card_tok.reshape(b_pad * l_pad, d_card), (0, 0, 1, 0))
        flat_cells_pad0 = F.pad(actor_cells, (0, 0, 0, 1)).reshape(
            b_pad * (encode.N_CELLS + 1), self.map_cell_dim
        )
        slot_table_25 = ub["scalars"][:, 10:35].to(cards.dtype)
        return (
            cards,
            card_tok,
            state,
            actor_cells,
            slot_table_25,
            ub["context"],
            flat_tok_pad0,
            flat_cells_pad0,
        )

    def graph_encode_joint_pqv_trunk(
        self,
        fp16_slab: torch.Tensor,
        int_u8_slab: torch.Tensor,
        int_i16_slab: torch.Tensor,
        priv_sets: torch.Tensor,
        priv_fp16_slab: torch.Tensor,
        value_head: str = "rl",
    ) -> tuple[torch.Tensor, ...]:
        if value_head != "rl":
            raise ValueError(f"graph_encode_joint_pqv_trunk expected value_head='rl', got {value_head!r}")
        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
            "priv_slab": {"priv_sets": priv_sets, "priv_fp16_slab": priv_fp16_slab},
        }
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=True, include_options=False)
        cards, card_tok, inputs, actor_cells, _, moe_gates = self._encode_state_full(ub)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        v_state = self._encode_value_state(ub, cards, inputs)
        v_raw = self.val_head(v_state).float()
        m_raw = self.mgn_head(v_state).float()
        v_win, v_mgn = self.value_from_logits(v_raw, m_raw, batch=ub)
        v_win_std = torch.zeros_like(v_win)

        b_pad, l_pad, d_card = card_tok.shape
        flat_tok_pad0 = F.pad(card_tok.reshape(b_pad * l_pad, d_card), (0, 0, 1, 0))
        flat_cells_pad0 = F.pad(actor_cells, (0, 0, 0, 1)).reshape(
            b_pad * (encode.N_CELLS + 1), self.map_cell_dim
        )
        slot_table_25 = ub["scalars"][:, 10:35].to(cards.dtype)
        return (
            cards,
            card_tok,
            state,
            actor_cells,
            slot_table_25,
            ub["context"],
            flat_tok_pad0,
            flat_cells_pad0,
            v_win,
            v_mgn,
            v_win_std,
        )

    def score_options_v3(
        self,
        opt: dict[str, torch.Tensor],
        pub: dict[str, torch.Tensor],
        cards: torch.Tensor,
        card_tok: torch.Tensor,
        state: torch.Tensor,
        actor_cells: torch.Tensor,
        *,
        compute_opt_pol: bool = False,
        flat_tok_pad0: torch.Tensor | None = None,
        flat_cells_pad0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if compute_opt_pol:
            raise ValueError("FastArkNovaV21UFPNet does not define opt_pol_tail")

        b, l_len, d_card = card_tok.shape
        ad = cards.dtype
        fc = self._fast_infer_cache if (not self.training) else None
        if fc is None or fc["dtype"] != ad or fc["device"] != cards.device:
            fc = None

        owner = opt["owner"].long()
        ow = opt["option_words"].long()
        opt_cards_idx = opt["option_cards"].long()
        opt_numbers = opt["option_numbers"]
        cell_ids = opt["option_cell_ids"].long()
        pslots = opt["option_packed_slots"].long()
        ctx0 = pub["context"][:, 0].long()
        b_cat = opt["option_build_cat"].long()

        if fc is not None:
            w_emb = _embed_pad0_fast(ow, fc["word_w"])
        else:
            w_emb = _embed_pad0_fast(ow, self.word.weight.to(ad))
        w0_emb = w_emb[:, 0]
        warg_emb = w_emb[:, 1] + w_emb[:, 2]

        opt_cards = _embed_pad0_fast(opt_cards_idx, cards)
        if flat_tok_pad0 is not None:
            where_pad0 = torch.where(pslots > 0, owner.unsqueeze(1) * l_len + pslots, 0).reshape(-1)
            in_ctx = F.embedding(where_pad0, flat_tok_pad0).reshape(-1, 5, d_card)
        else:
            flat_tok = card_tok.reshape(b * l_len, d_card)
            where = (owner.unsqueeze(1) * l_len + (pslots - 1).clamp_min(0)).reshape(-1)
            in_ctx = F.embedding(where, flat_tok).reshape(-1, 5, d_card) * (pslots > 0).unsqueeze(-1).to(ad)
        card_sum = (opt_cards + in_ctx).sum(dim=1)

        if fc is not None:
            cell_id_feat = F.embedding(cell_ids, fc["opt_cell_w_pad0"]).sum(dim=1)
        else:
            cell_oh = F.one_hot(cell_ids, encode.N_CELLS + 1)[..., : encode.N_CELLS].sum(dim=1).to(ad)
            cell_id_feat = F.linear(cell_oh, self.opt_cell_id.weight[: encode.N_CELLS].to(ad).t())

        if flat_cells_pad0 is None:
            pad_cells = F.pad(actor_cells, (0, 0, 0, 1))
            flat_cells_pad0 = pad_cells.reshape(b * (encode.N_CELLS + 1), self.map_cell_dim)
        cell_where = (owner.unsqueeze(1) * (encode.N_CELLS + 1) + cell_ids).reshape(-1)
        sel = F.embedding(cell_where, flat_cells_pad0).reshape(-1, 5, self.map_cell_dim)
        valid_c = cell_ids < encode.N_CELLS
        cnt = valid_c.sum(dim=1, keepdim=True)
        opt_cell_mean = sel.sum(dim=1) / cnt.clamp_min(1).to(ad)
        opt_cell_max = (
            sel.masked_fill(~valid_c.unsqueeze(-1), -1e4).amax(dim=1).clamp_min(-10.0) * (cnt > 0).to(ad)
        )

        w0, w1 = ow[:, 0], ow[:, 1]
        is_act = w0 == encode.ACT_WORD_ID
        is_xtok = w0 == encode.XTOKEN_WORD_ID
        act_match = w1.unsqueeze(1) == self.action_word_ids.unsqueeze(0)
        has_act = act_match.any(dim=1)
        act_idx = act_match.to(torch.long).argmax(dim=1)
        if "action_slots" in pub and pub["action_slots"].ndim == 2 and int(pub["action_slots"].shape[1]) == 25:
            slot_table = pub["action_slots"].to(ad).reshape(b * 5, 5)
        elif "scalars" in pub:
            slot_table = pub["scalars"][:, 10:35].to(ad).reshape(b * 5, 5)
        else:
            raise ValueError("score_options_v3 expected pub['action_slots'] [B,25] or pub['scalars'] [B,815]")
        has_slot = (is_act | is_xtok) & has_act
        slot_feats = F.embedding(owner * 5 + act_idx, slot_table) * has_slot.unsqueeze(-1).to(ad)

        opt_num_t = opt_numbers.to(ad)
        dense_opt = torch.cat([opt_num_t, slot_feats, opt_cell_mean, opt_cell_max], dim=1)
        option = F.silu(
            self.opt_dense(dense_opt)
            + self.opt_w0(w0_emb)
            + self.opt_warg(warg_emb)
            + self.opt_card(card_sum)
            + cell_id_feat
        )

        state_h = self.pol_state_proj(state)
        h = state_h.index_select(0, owner) + self.pol_opt_proj(option)
        raw_logits = self.pol_tail(F.silu(h)).squeeze(1).float()

        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_logits, group_id, b * 7)
        cat_present = torch.zeros(b * 7, dtype=torch.bool, device=state.device).index_fill(0, group_id, True)
        cat_pres_2d = cat_present.view(b, 7)
        cat_raw = self.action_cat(state).float()
        cat_logp = F.log_softmax(cat_raw.masked_fill(~cat_pres_2d, -1e30), dim=1)
        logits_7 = cat_logp.view(-1).index_select(0, group_id) + intra_logp

        is_build_dec = ctx0 == encode.CTX_ACT_BUILD_ID
        is_build_opt = is_build_dec.index_select(0, owner)
        b_group = owner * 13 + b_cat
        b_intra = log_probabilities(raw_logits, b_group, b * 13)
        b_present = torch.zeros(b * 13, dtype=torch.bool, device=state.device).index_fill(0, b_group, True)
        b_pres_2d = b_present.view(b, 13)
        b_cat_raw = self.build_cat(state).float()
        b_cat_logp = F.log_softmax(b_cat_raw.masked_fill(~b_pres_2d, -1e30), dim=1)
        logits_13 = b_cat_logp.view(-1).index_select(0, b_group) + b_intra

        logp = torch.where(is_build_opt, logits_13, logits_7)
        return {"logp": logp, "raw_logits": raw_logits, "owner": owner}

    def forward_train_v21(
        self,
        batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        build_entropy_intra_scale: float = 0.15,
        decouple_build_cat: bool = True,
        intra_logit_z_weight: float = 0.05,
        decouple_uow_ent: bool | None = None,
        compute_obs_value: bool = False,
        compute_value: bool = True,
    ) -> dict[str, torch.Tensor]:
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=compute_value, include_options=True, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        out = super().forward_train(
            ub,
            pack_len=eff_pk,
            build_entropy_intra_scale=build_entropy_intra_scale,
            decouple_build_cat=decouple_build_cat,
            intra_logit_z_weight=intra_logit_z_weight,
            decouple_uow_ent=decouple_uow_ent,
            compute_obs_value=compute_obs_value,
            compute_value=compute_value,
        )
        if compute_value and "val_pred" in out and "mgn_pred_s" in out:
            out["v_win"] = out["val_pred"]
            out["v_mgn"] = out["mgn_pred_s"] * 20.0
        return out

    def forward_act(
        self,
        batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=need_value, include_options=True, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        return super().forward_act(
            ub,
            pack_len=eff_pk,
            need_value=need_value,
            apply_vrank=apply_vrank,
            use_vsearch=use_vsearch,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )

    def forward_value(
        self,
        batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        obs_only: bool = False,
        return_aux: bool = False,
        return_inc_aux: bool = False,
        apply_vrank: bool | None = None,
        use_vsearch: bool | None = None,
        allow_zero_pad_graft: bool = False,
    ) -> tuple[Any, ...]:
        ub = unpack_v21u_slab_for_v21ufp(batch, include_priv=(not obs_only), include_options=False, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        return super().forward_value(
            ub,
            pack_len=eff_pk,
            obs_only=obs_only,
            return_aux=return_aux,
            return_inc_aux=return_inc_aux,
            apply_vrank=apply_vrank,
            use_vsearch=use_vsearch,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )

    @staticmethod
    def vrl_value_loss(
        out: dict[str, torch.Tensor],
        ret_win: torch.Tensor,
        ret_mgn: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vw = out["val_pred"].float() if "val_pred" in out else out["v_win"].float()
        vm_s = out["mgn_pred_s"].float() if "mgn_pred_s" in out else (out["v_mgn"].float() * 0.05)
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

    @torch.no_grad()
    def v21_health_stats(self) -> dict[str, float]:
        def _rms(t: torch.Tensor) -> float:
            return float(t.detach().float().pow(2).mean().sqrt().item()) if t.numel() > 0 else 0.0

        return {
            "v21_pol_side_rms": _rms(self.pol_v21_side[-1].weight),
            "v21_val_side_rms": _rms(self.value_trunk_v21_side[-1].weight),
            "u4p_pol_side_rms": _rms(self.pol_u4p_side[-1].weight),
            "u4p_val_side_rms": _rms(self.value_trunk_u4p_side[-1].weight),
            "u4p_obs_side_rms": _rms(self.obs_val_u4p_side[-1].weight) if self.obs_val_u4p_side is not None else 0.0,
        }


# ---------------------------------------------------------------------------
# Parameter Grouping, Boundary Freezing & Optimizer Helper (NO fused-adam!)
# ---------------------------------------------------------------------------

def _is_no_decay(pname: str, p: torch.Tensor) -> bool:
    return p.ndim < 2 or pname.endswith(".bias") or ("norm" in pname.lower())


def is_v21u_frozen_ppo_param(pname: str) -> bool:
    return pname.startswith(V21U_FP_FROZEN_PPO_PREFIXES)


def is_v21u_boundary_param(pname: str) -> bool:
    return pname.startswith(V21U_BOUNDARY_PREFIXES)


def is_v21u_new_param(pname: str) -> bool:
    return pname.startswith(V21U_NEW_PARAM_PREFIXES)


def set_v21u_backbone_frozen(model: FastArkNovaV21UFPNet, freeze_backbone: bool) -> int:
    """Toggle Phase-0 boundary warmup (`freeze_backbone=True` freezes deep 2P backbone, keeps 4P boundary trainable)."""
    n_train = 0
    for pname, p in model.named_parameters():
        if is_v21u_frozen_ppo_param(pname):
            p.requires_grad_(False)
        elif freeze_backbone:
            p.requires_grad_(is_v21u_boundary_param(pname))
        else:
            p.requires_grad_(True)
        if p.requires_grad:
            n_train += 1
    return n_train


def build_v21u_fp_param_groups(
    model: FastArkNovaV21UFPNet,
    *,
    lr: float,
    new_param_lr_mult: float = 3.5,
    hex_lr_mult: float = 0.5,
    val_lr_mult: float = 1.0,
    weight_decay: float = 1.0e-4,
    freeze_backbone: bool = False,
) -> list[dict[str, Any]]:
    """Build differential-LR AdamW param groups for Universal 2P/3P/4P fine-tuning."""
    set_v21u_backbone_frozen(model, freeze_backbone=freeze_backbone)
    buckets: dict[tuple[str, str, float, bool], list[torch.Tensor]] = {}
    for pname, p in model.named_parameters():
        if is_v21u_frozen_ppo_param(pname):
            continue
        is_nd = _is_no_decay(pname, p)
        is_val = pname.startswith(V21U_FP_VAL_RL_PREFIXES)
        role = "val" if is_val else "pol"
        if pname.startswith(("pol_u4p_side.", "value_trunk_u4p_side.")):
            tag = "u4p_side_val" if is_val else "u4p_side_pol"
            mult = float(new_param_lr_mult) * (float(val_lr_mult) if is_val else 1.0)
        elif pname.startswith(("input_norm.", "set_kind.", "map_seat.")):
            tag = "boundary_4p"
            mult = float(new_param_lr_mult)
        elif is_val:
            tag = "base_val"
            mult = float(val_lr_mult)
        elif pname.startswith(V21U_FP_HEX_SPATIAL_PREFIXES):
            tag = "hex_spatial"
            mult = float(hex_lr_mult)
        else:
            tag = "base_pol"
            mult = 1.0
        key = (tag, role, mult, is_nd)
        buckets.setdefault(key, []).append(p)

    groups: list[dict[str, Any]] = []
    for (tag, role, mult, is_nd), params in buckets.items():
        groups.append(
            {
                "name": f"{tag}_{'nd' if is_nd else 'wd'}",
                "group_tag": tag,
                "role": role,
                "lr": float(lr) * float(mult),
                "lr_mult": float(mult),
                "weight_decay": 0.0 if is_nd else float(weight_decay),
                "params": params,
            }
        )
    return groups


def build_v21u_fp_optimizer(
    model: FastArkNovaV21UFPNet,
    *,
    lr: float,
    new_param_lr_mult: float = 3.5,
    hex_lr_mult: float = 0.5,
    val_lr_mult: float = 1.0,
    weight_decay: float = 1.0e-4,
    freeze_backbone: bool = False,
    fused_adam: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.optim.Optimizer, bool]:
    """Build standard AdamW (`fused=False` strictly enforced per AGENTS.md); returns `(optimizer, False)`."""
    del fused_adam, device
    groups = build_v21u_fp_param_groups(
        model,
        lr=lr,
        new_param_lr_mult=new_param_lr_mult,
        hex_lr_mult=hex_lr_mult,
        val_lr_mult=val_lr_mult,
        weight_decay=weight_decay,
        freeze_backbone=freeze_backbone,
    )
    return torch.optim.AdamW(groups, lr=float(lr), eps=1e-5, fused=False), False


# ---------------------------------------------------------------------------
# Checkpoint Serialization
# ---------------------------------------------------------------------------

def is_v21u_fp_checkpoint(ckpt_or_path: str | Path | dict[str, Any]) -> bool:
    if isinstance(ckpt_or_path, dict):
        ckpt = ckpt_or_path
    else:
        ckpt = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return False
    if str(ckpt.get("arch", "")) == V21U_FP_ARCH_NAME:
        return True
    if "v21u_fp_schema_version" in ckpt or "v21u_fp_cfg" in ckpt:
        return True
    return False


def save_v21u_fp_checkpoint(
    path: str | Path,
    model: FastArkNovaV21UFPNet,
    *,
    ema_model: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": V21U_FP_ARCH_NAME,
        "v21u_fp_schema_version": V21U_FP_SCHEMA_VERSION,
        "encoder_version": V21U_ENCODER_VERSION,
        "max_seats": V21U_MAX_SEATS,
        "is_universal": True,
        "strict_v21_inputs": True,
        "vrl_head_type": "mse",
        "v21u_fp_cfg": dict(model.v21u_fp_cfg),
        "base_ppo_cfg": copy.deepcopy(model.base_ppo_cfg),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if ema_model is not None:
        if isinstance(ema_model, dict):
            ema_sd = ema_model
        else:
            ema_mod = ema_model.ema if hasattr(ema_model, "ema") else ema_model
            ema_sd = {k: v.detach().cpu() for k, v in ema_mod.state_dict().items()}
            if hasattr(ema_model, "updates"):
                payload["ema_updates"] = int(getattr(ema_model, "updates", 0))
        payload["ema_model"] = ema_sd
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        reserved = {
            "arch",
            "v21u_fp_schema_version",
            "encoder_version",
            "max_seats",
            "is_universal",
            "v21u_fp_cfg",
            "base_ppo_cfg",
            "model",
            "ema_model",
            "optimizer",
        }
        for k, v in extra.items():
            if k not in reserved:
                payload[k] = v
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(out_path)
    return out_path


def load_v21u_fp_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
    *,
    use_ema: bool = True,
    strict_v21_inputs: bool = True,
    return_raw: bool = False,
) -> tuple[FastArkNovaV21UFPNet, dict[str, Any]] | tuple[FastArkNovaV21UFPNet, dict[str, Any], dict[str, Any]]:
    dev = torch.device("cpu") if device is None else torch.device(device)
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict) or not is_v21u_fp_checkpoint(ckpt):
        raise ValueError(f"Refusing non-v21u_fp checkpoint in load_v21u_fp_checkpoint: {path}")
    schema = ckpt.get("v21u_fp_schema_version")
    if schema is not None and int(schema) != V21U_FP_SCHEMA_VERSION:
        raise ValueError(f"v21u_fp schema mismatch: got {schema}, expected {V21U_FP_SCHEMA_VERSION}")
    base_cfg = ckpt.get("base_ppo_cfg")
    v21u_cfg = ckpt.get("v21u_fp_cfg")
    if not isinstance(base_cfg, dict) or not isinstance(v21u_cfg, dict):
        raise ValueError(f"v21u_fp checkpoint missing base_ppo_cfg/v21u_fp_cfg: {path}")

    ema_sd = ckpt.get("ema_model") if ckpt.get("ema_model") is not None else ckpt.get("ema")
    sd = ema_sd if (use_ema and ema_sd is not None) else ckpt.get("model")
    if sd is None:
        raise ValueError(f"v21u_fp checkpoint missing model/ema_model state_dict: {path}")

    net = FastArkNovaV21UFPNet(
        base_cfg,
        v21_side_hidden=int(v21u_cfg.get("v21_side_hidden", V21U_SIDE_HIDDEN_DEFAULT)),
        u4p_side_hidden=int(v21u_cfg.get("u4p_side_hidden", V21U_U4P_HIDDEN_DEFAULT)),
        extra_pol_blocks=int(v21u_cfg.get("extra_pol_blocks", 0)),
        strict_v21_inputs=bool(strict_v21_inputs),
    ).to(dev)
    net.load_state_dict(sd, strict=True)
    assert int(net.max_seats) == V21U_MAX_SEATS
    assert tuple(net.card_context.weight.shape) == (net.card_dim, V21U_SET_EXTRA)
    assert tuple(net.map_cell.weight.shape) == (net.map_cell_dim, V21U_MAP_DYN + encode.BOARD_FEATURES)
    assert tuple(net.opt_dense.weight.shape) == (net.option_dim, V21U_OPT_NUMBERS + 5 + 2 * net.map_cell_dim)

    meta: dict[str, Any] = {}
    if isinstance(ckpt.get("meta"), dict):
        meta.update(ckpt["meta"])
    for k, v in ckpt.items():
        if k not in ("model", "ema_model", "ema", "optimizer", "base_ppo_cfg", "v21u_fp_cfg", "meta"):
            meta[k] = v
    meta.update(
        {
            "arch": V21U_FP_ARCH_NAME,
            "v21u_fp_schema_version": V21U_FP_SCHEMA_VERSION,
            "encoder_version": V21U_ENCODER_VERSION,
            "max_seats": V21U_MAX_SEATS,
            "is_universal": True,
            "used_ema": bool(use_ema and ema_sd is not None),
            "v21u_fp_cfg": dict(net.v21u_fp_cfg),
            "base_ppo_cfg": copy.deepcopy(net.base_ppo_cfg),
        }
    )
    if return_raw:
        return net, meta, ckpt
    return net, meta


__all__ = [
    "V21U_FP_SCHEMA_VERSION",
    "V21U_FP_ARCH_NAME",
    "V21U_ENCODER_VERSION",
    "V21U_MAX_SEATS",
    "V21U_SCALARS_V18_DIM",
    "V21U_V20_GLOBAL_DIM",
    "V21U_SCALARS_DELTA_DIM",
    "V21U_ACTION_SLOTS_DIM",
    "V21U_PUB_HISTORY_V2_DIM",
    "V21U_EXTRA_DIM",
    "V21U_FP16_STATE_HEADER",
    "V21U_SIDE_DIM",
    "V21U_SET_EXTRA",
    "V21U_MAP_DYN",
    "V21U_OPT_NUMBERS",
    "V21U_OPT_I16_STRIDE",
    "V21U_OPT_U8_STRIDE",
    "V21U_INT_MAP_DYN_BYTES",
    "V21U_INT_I16_HEADER",
    "V21U_N_SET_SLOTS_4P",
    "V21U_PAD_SLOT_KIND",
    "V21U_PRIV_SLOTS",
    "V21U_PRIV_FP16_STRIDE",
    "V21U_ACTIVE_SEATS_OFF",
    "V21U_OBS_MULTIHEAD_PREFIXES",
    "V21U_FP_FROZEN_PPO_PREFIXES",
    "reconstruct_pub_history_v1_from_v2",
    "unpack_v21u_slab_for_v21ufp",
    "FastArkNovaV21UFPNet",
    "set_v21u_backbone_frozen",
    "build_v21u_fp_param_groups",
    "build_v21u_fp_optimizer",
    "is_v21u_fp_checkpoint",
    "save_v21u_fp_checkpoint",
    "load_v21u_fp_checkpoint",
]
