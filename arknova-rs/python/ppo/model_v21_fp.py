"""Minimal Zero-Initialized Function-Preserving Expansion (`FastArkNovaV21FPNet`) of `2.0-5.5B` (`v20w512`) to `enc_v21`.

Hard Architectural & Red-Line Invariants (Arkos 2.2 V3 Pivot Plan — Stage 0B):
  1. ZERO edits to `crates/arknova-encode/src/v17.rs` or `python/ppo/model_ppo.py` (`FastArkNovaPPONet` untouched).
  2. NO `OptionFiLM` (`use_option_film=False` enforced; PoC-B1 tombstone: -30.4% speed / -0.66 VP).
  3. NO 3rd `HexGNN` layer (`hex_gnn_layers=2` preserved; HexGNN is 40.7% of search GPU).
  4. Scalar `MSE` `v_rl` (`value_head="mse"`, exact 1:1 `Route-1 1B` parity).
  5. Exact `0.00e+00` Step-0 mathematical identity relative to the frozen `2.0-5.5B` base on all matched inputs:
     - `card_context.weight (128, 18 -> 24)`: copies `[:18]`, zeros `[18:24]` (no pre-RMSNorm).
     - `map_cell.weight (64, 77 -> 79)`: copies dyn `[:21]`, zeros `[21:23]`, shifts `BOARD_FEATURES (56)` right by `+2`.
     - `opt_dense.weight (192, 167 -> 175)`: copies opt_num `[:34]`, zeros `[34:42]`, shifts `[slot 5, cell_mean 64, cell_max 64]` right by `+8`.
     - Existing `pol_v20_side / value_trunk_v20_side / obs_val_v20_side / obs_belief_v20_side` (`_RMSNorm(198)`) remain
       100% untouched (never changing their `_RMSNorm` denominator!).
     - New parallel zero-init `pol_v21_side / value_trunk_v21_side` (`_RMSNorm(367) -> Linear(512) -> SiLU -> zero Linear`)
       ingest `[scalars_v21_delta(77) | action_slots(160) | pub_history_v2(130)]` (367d — capturing ALL 50 new
       actor-symmetric `pub_history_v2` channels from `crates/arknova-encode/src/public_history.rs:22-63` in addition
       to `scalars_v21_delta` & `action_slots`), injected right after `trunk[0]`.
     - Optional `extra_pol_blocks >= 0` (default `0`): zero-init `_ResBlock(trunk_hidden)` (`fc2=0`) appended before
       the final `_RMSNorm -> Linear -> _RMSNorm` projection of `policy_trunk` without shifting any base `policy_trunk.*` key.
  6. `pub_history_v2` vs `pub_history_v1` Safeguard:
     - `crates/arknova-encode/src/v21.rs:1138-1145` writes symmetric `pub_history_v2[130]` into `fp16_slab[:, 800:930]`
       (NOT opponent-only `pub_history_v1[128]`). Naively slicing `fp16_slab[:, 800:928]` into `2.0-5.5B`'s trained
       `pol_v20_side` corrupts `v_mgn` by `3.49 VP` and `V_obs` by `0.401` (`meanKL=2.32e-3`).
     - Therefore `unpack_v21_slab_for_v21fp`:
         (a) uses explicit `batch["pub_history"]` verbatim when provided (exact `0.00e+00` bit identity to FP16 `v20`);
         (b) otherwise applies `reconstruct_pub_history_v1_from_v2(fp16_slab[:, 800:930])` (exact inverse layout map
             recovering opp profile `[0:16]`, opp tags `[16:32]`, opp last played/discarded `[32:64]`, opp recent 4 turns
             `[64:96]`, slashing `meanKL` `7.1x` to `3.25e-4` with `0` argmax flips, while `pol_v21_side` receives the
             full lossless `130d` `pub_history_v2`).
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
    MAP_DYN_V20,
    OPT_NUMBERS_V20,
    SET_EXTRA_V20,
    V20_GLOBAL_DIM,
    V20_HISTORY_DIM,
    _RMSNorm,
    _ResBlock,
    _act_dtype,
    _embed_pad0_fast,
    load_ppo_checkpoint,
    log_probabilities,
)

V21_FP_SCHEMA_VERSION = 1
V21_FP_ARCH_NAME = "v21_fp"
V21_ENCODER_VERSION = 21

# Exact native `enc_v21` 3-slab layout constants (crates/arknova-encode/src/v21.rs:34-70)
V21_SCALARS_V18_DIM = 493
V21_V20_GLOBAL_DIM = V20_GLOBAL_DIM  # 70 -> fp16_slab[:, 493:563]
V21_SCALARS_DELTA_DIM = 77           # 77 -> fp16_slab[:, 563:640]
V21_ACTION_SLOTS_DIM = 160           # 160 -> fp16_slab[:, 640:800]
V21_PUB_HISTORY_V2_DIM = 130         # 130 -> fp16_slab[:, 800:930]
V21_FP16_STATE_HEADER = (
    V21_SCALARS_V18_DIM
    + V21_V20_GLOBAL_DIM
    + V21_SCALARS_DELTA_DIM
    + V21_ACTION_SLOTS_DIM
    + V21_PUB_HISTORY_V2_DIM
)  # 930
V21_SIDE_DIM = V21_SCALARS_DELTA_DIM + V21_ACTION_SLOTS_DIM + V21_PUB_HISTORY_V2_DIM  # 367
V21_SIDE_HIDDEN_DEFAULT = 512

V21_SET_EXTRA = 24     # 18 (v20) + 6 (v21)
V21_MAP_DYN = 23       # 21 (v20) + 2 (v21)
V21_OPT_NUMBERS = 42   # 34 (v20) + 8 (v21)
V21_INT_MAP_DYN_BYTES = 2 * encode.N_CELLS * V21_MAP_DYN  # 2668
V21_PRIV_SLOTS = 38
V21_PRIV_FP16_STRIDE = 59  # 38 (positions) + 21 (scalars)

V21_FP_SIDE_PREFIXES: tuple[str, ...] = (
    "pol_v21_side",
    "value_trunk_v21_side",
    "pol_extra_blocks",
)
V21_FP_HEX_SPATIAL_PREFIXES: tuple[str, ...] = (
    "hex_gnn.",
    "map_cell.",
    "map_cell_pos",
    "map_seat.",
    "map_out_norm.",
    "v19_cell_proj.",
    "hex_film_norm.",
    "hex_film_mlp.",
)
V21_FP_VAL_RL_PREFIXES: tuple[str, ...] = (
    "value_trunk.",
    "value_trunk_v20_side.",
    "value_trunk_v21_side.",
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
V21_FP_FROZEN_PPO_PREFIXES: tuple[str, ...] = (
    "obs_value_trunk.",
    "obs_val_v20_side.",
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
    """Invert `encode_pub_history_v2` (`public_history.rs:22-63`) back into `pub_history_v1[B, 128]` semantics.

    Layout alignment:
      - `v1[0:16]`   <- `v2[0:16]`   (opponent cumulative public action profile)
      - `v1[16:32]`  <- `v2[32:48]`  (opponent revealed 16-tag preference)
      - `v1[32:48]`  <- `clamp(v2[64:80], 0, 1)`   (opponent last played/taken tags)
      - `v1[48:64]`  <- `clamp(-v2[64:80], 0, 1)`  (opponent last discarded/skipped tags)
      - `v1[64:96]`  <- `v2[80:112]` (opponent 4 most recent `Frame::Turn` events)
      - `v1[96:128]` <- `0.0`        (opponent turns 5..8, not stored in `pub_history_v2`)
    """
    if ph2.ndim != 2 or int(ph2.shape[1]) < V21_PUB_HISTORY_V2_DIM:
        raise ValueError(
            f"reconstruct_pub_history_v1_from_v2 expected [B, >={V21_PUB_HISTORY_V2_DIM}], got {tuple(ph2.shape)}"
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


def unpack_v21_slab_for_v21fp(
    batch: dict[str, Any],
    *,
    include_priv: bool = False,
    include_options: bool = True,
    pack_len: int | None = None,
) -> dict[str, Any]:
    """Convert a native `enc_v21` 3-slab batch (or already-unpacked `v21` dict) for `FastArkNovaV21FPNet`.

    Physically NEVER reads `priv_slab` / `priv_sets` / `priv_fp16_slab` when `include_priv=False`.
    """
    if "fp16_slab" not in batch:
        # Already unpacked `v21` dict (used for exact algebraic FP32 parity tests or custom callers)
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
    raw_pk = int(i16.shape[1]) - 4
    pk = raw_pk if pack_len is None else min(raw_pk, int(pack_len))

    ph2 = fp16[:, 800:V21_FP16_STATE_HEADER].float()
    if "pub_history" in batch and batch["pub_history"] is not None:
        pub_h1 = _as_tensor_fp16_safe(batch["pub_history"]).float()
    else:
        pub_h1 = reconstruct_pub_history_v1_from_v2(ph2)

    v21_side_in = fp16[:, 563:V21_FP16_STATE_HEADER].float()  # [77 | 160 | 130] == 367 contiguous!

    out = {
        "encoder_version": V21_ENCODER_VERSION,
        "pack_len": pk,
        "scalars": fp16[:, :V21_SCALARS_V18_DIM].float(),
        "v20_global": fp16[:, V21_SCALARS_V18_DIM : V21_SCALARS_V18_DIM + V21_V20_GLOBAL_DIM].float(),
        "pub_history": pub_h1,
        "pub_history_v2": ph2,
        "v21_side_in": v21_side_in,
        "context": i16[:, 0:2],
        "maps_bid": i16[:, 2:4],
        "packed_card_ids": i16[:, 4 : 4 + pk],
        "packed_set_extras": fp16[:, V21_FP16_STATE_HEADER : V21_FP16_STATE_HEADER + pk * V21_SET_EXTRA]
        .view(bsz, pk, V21_SET_EXTRA)
        .float(),
        "packed_slot_kind": u8[:, V21_INT_MAP_DYN_BYTES : V21_INT_MAP_DYN_BYTES + pk],
        "maps_dyn": u8[:, :V21_INT_MAP_DYN_BYTES].view(bsz, 2, encode.N_CELLS, V21_MAP_DYN),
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
            out["option_numbers"] = opt_fp16[:, :V21_OPT_NUMBERS].float()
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
            out["priv_positions"] = p_fp16[:, :V21_PRIV_SLOTS].unsqueeze(-1).float()
            out["priv_scalars"] = p_fp16[:, V21_PRIV_SLOTS:V21_PRIV_FP16_STRIDE].float()

    return out


class FastArkNovaV21FPNet(FastArkNovaPPONet):
    """Minimal zero-initialized function-preserving `enc_v21` expansion of `FastArkNovaPPONet` (`2.0-5.5B`)."""

    def __init__(
        self,
        base_ppo_cfg: dict[str, Any],
        *,
        v21_side_hidden: int = V21_SIDE_HIDDEN_DEFAULT,
        extra_pol_blocks: int = 0,
        strict_v21_inputs: bool = True,
    ) -> None:
        cfg_in = dict(base_ppo_cfg)
        if bool(cfg_in.get("use_option_film", False)):
            raise ValueError(
                "FastArkNovaV21FPNet forbids OptionFiLM (PoC-B1 tombstone: -30.4% speed / -0.66 VP)!"
            )
        if bool(cfg_in.get("use_policy_moe", False)):
            raise ValueError("FastArkNovaV21FPNet requires dense policy_trunk (use_policy_moe=False)!")
        if str(cfg_in.get("value_head", "mse")).strip().lower() != "mse":
            raise ValueError(
                f"FastArkNovaV21FPNet enforces scalar MSE v_rl (Exp-C winner); got value_head={cfg_in.get('value_head')!r}"
            )
        if not bool(cfg_in.get("enc_v20", False)):
            raise ValueError("FastArkNovaV21FPNet must expand a v20 base config (enc_v20=True)!")
        if int(extra_pol_blocks) < 0:
            raise ValueError(f"extra_pol_blocks must be >= 0, got {extra_pol_blocks}")
        if int(v21_side_hidden) <= 0:
            raise ValueError(f"v21_side_hidden must be > 0, got {v21_side_hidden}")

        self.base_ppo_cfg: dict[str, Any] = copy.deepcopy(cfg_in)
        super().__init__(**cfg_in)
        # Decouple registered static tables from shared `encode._BOARD_TABLE` numpy memory so
        # `load_state_dict(...)` on old checkpoints can never mutate the module-level cache in-place.
        self.card_features = self.card_features.clone()
        self.board_table = self.board_table.clone()

        # Promote schema & feature widths from `v20` -> native `v21`
        self.arch_name = V21_FP_ARCH_NAME
        self.encoder_version = V21_ENCODER_VERSION
        self.enc_v21 = True
        self.strict_v21_inputs = bool(strict_v21_inputs)
        self.vrl_head_type = "mse"
        self.v21_side_dim = V21_SIDE_DIM
        self.v21_side_hidden = int(v21_side_hidden)
        self.extra_pol_blocks = int(extra_pol_blocks)
        # Telemetry attributes read by `Arkos22GraphRunner.stats()` (`cuda_graph_arkos22.py:274,276`)
        self.arch_preset = f"v21_fp_eb{self.extra_pol_blocks}"
        self.norm_version = 1

        self._set_extra_dim = V21_SET_EXTRA
        self._dyn_cell_dim = V21_MAP_DYN
        self._opt_num_dim = V21_OPT_NUMBERS

        # Widen the 3 input linear projections in-place so inherited `_encode_state_full`,
        # `_encode_maps`, `_score_options_common`, and `enable_fast_inference()` work 100% natively!
        self.card_context = nn.Linear(V21_SET_EXTRA, self.card_dim)
        self.map_cell = nn.Linear(V21_MAP_DYN + encode.BOARD_FEATURES, self.map_cell_dim)
        self.opt_dense = nn.Linear(
            V21_OPT_NUMBERS + 5 + 2 * self.map_cell_dim,
            self.option_dim,
        )

        trunk_hidden = int(self.policy_trunk[0].out_features)
        eff_val_hidden = int(self.value_trunk[0].out_features)

        # Strictly parallel zero-init `v21` side-adapters (existing `*_v20_side` `_RMSNorm(198)` untouched!)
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

        # Optional zero-init extra policy residual blocks (default 0; does NOT shift `policy_trunk.*` keys!)
        self.pol_extra_blocks = nn.ModuleList(
            [_ResBlock(trunk_hidden, use_swiglu=self.use_swiglu) for _ in range(self.extra_pol_blocks)]
        )

        self.zero_v21_extensions()

        self.v21_fp_cfg: dict[str, Any] = {
            "arch": V21_FP_ARCH_NAME,
            "v21_fp_schema_version": V21_FP_SCHEMA_VERSION,
            "encoder_version": V21_ENCODER_VERSION,
            "strict_v21_inputs": self.strict_v21_inputs,
            "v21_side_dim": self.v21_side_dim,
            "v21_side_hidden": self.v21_side_hidden,
            "extra_pol_blocks": self.extra_pol_blocks,
            "vrl_head_type": "mse",
            "hex_gnn_layers": int(self.hex_gnn_layers),
            "use_option_film": False,
        }

    @torch.no_grad()
    def zero_v21_extensions(self) -> None:
        """Reset all `v21`-only weights (`pol_v21_side[-1]`, `value_trunk_v21_side[-1]`,
        `pol_extra_blocks.*.fc2/w3`, and the 3 `v21` suffix slices) to exact `0.0`."""
        nn.init.zeros_(self.pol_v21_side[-1].weight)
        nn.init.zeros_(self.pol_v21_side[-1].bias)
        nn.init.zeros_(self.value_trunk_v21_side[-1].weight)
        nn.init.zeros_(self.value_trunk_v21_side[-1].bias)
        for blk in self.pol_extra_blocks:
            out_lin = blk.w3 if blk.use_swiglu else blk.fc2
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
        self.card_context.weight[:, SET_EXTRA_V20:V21_SET_EXTRA].zero_()
        self.map_cell.weight[:, MAP_DYN_V20:V21_MAP_DYN].zero_()
        self.opt_dense.weight[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].zero_()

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
                if v_int != V21_ENCODER_VERSION:
                    raise ValueError(
                        f"FastArkNovaV21FPNet expected encoder_version={V21_ENCODER_VERSION}, got batch[{k!r}]={v_int}"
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
                    "strict_v21_inputs: missing required 'v21_side_in' tensor [B, 367] in batch "
                    "(refusing silent zero-padding!)"
                )
            return torch.zeros((b, self.v21_side_dim), device=device, dtype=dtype)
        t = v21_in.to(device=device, dtype=dtype)
        if t.ndim != 2 or int(t.shape[0]) != b or int(t.shape[1]) != self.v21_side_dim:
            raise ValueError(
                f"v21_side_in shape mismatch: got {tuple(t.shape)}, expected ({b}, {self.v21_side_dim})"
            )
        return t

    @torch.no_grad()
    def refresh_static_tables_from_oracle(self) -> dict[str, Any]:
        """Refresh registered `card_features` and `board_table` buffers from the active Python Oracle.

        Used when initializing `FastArkNovaV21FPNet` (`--init-from`) from a checkpoint saved under
        an older Oracle snapshot (e.g. `20261114` -> `20261229-audit`: Issue #2 fixes on cards
        `#129`, `#279`, `#482` and `plan2a` cells `(4,1)/(4,2)`). Preserves tensor device, dtype,
        and shapes, rebuilds `_fast_infer_cache` if active, and NEVER alters learnable parameters
        or frozen external opponent weights (`0` diff on `python/ppo/model_ppo.py`).
        """
        # Recompute fresh from active Oracle JSONs (immune to prior in-place mutation of
        # `encode._BOARD_TABLE` by legacy `FastArkNovaPPONet.load_state_dict(...)` calls).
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

        cf_diff = self.card_features != new_cf
        cf_rows = torch.nonzero(cf_diff.any(dim=1), as_tuple=False).flatten().tolist()
        changed_card_ids = sorted(
            str(encode.CARD_IDS[r - 1]) if (1 <= r <= len(encode.CARD_IDS)) else f"row{r}"
            for r in cf_rows
        )
        card_elems_changed = int(cf_diff.sum().item())

        bt_diff = self.board_table != new_bt
        bt_rows = torch.nonzero(bt_diff.any(dim=(1, 2)), as_tuple=False).flatten().tolist()
        changed_boards: dict[str, list[int]] = {}
        board_cells_changed = 0
        board_elems_changed = int(bt_diff.sum().item())
        for bi in bt_rows:
            key = (
                f"{encode._BOARD_KEYS[bi - 1][0]}:{int(encode._BOARD_KEYS[bi - 1][1])}"
                if (1 <= bi <= len(encode._BOARD_KEYS))
                else f"row{bi}"
            )
            cells = torch.nonzero(bt_diff[bi].any(dim=1), as_tuple=False).flatten().tolist()
            changed_boards[key] = cells
            board_cells_changed += len(cells)

        self.card_features.copy_(new_cf)
        self.board_table.copy_(new_bt)
        had_fast_cache = getattr(self, "_fast_infer_cache", None) is not None
        if had_fast_cache:
            fc_dt = self._fast_infer_cache.get("dtype") if isinstance(self._fast_infer_cache, dict) else None
            self._fast_infer_cache = None
            if (not self.training) and hasattr(self, "enable_fast_inference"):
                self.enable_fast_inference(use_bf16=(fc_dt == torch.bfloat16))

        return {
            "oracle_encode_file": str(getattr(encode, "__file__", "")),
            "card_rows_changed": len(cf_rows),
            "changed_card_ids": changed_card_ids,
            "card_elems_changed": card_elems_changed,
            "board_rows_changed": len(bt_rows),
            "changed_boards": changed_boards,
            "board_cells_changed": board_cells_changed,
            "board_elems_changed": board_elems_changed,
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
        """Bit-exact `F.embedding(bids, bp)` override of `FastArkNovaPPONet._encode_maps` (`0` diff on `model_ppo.py`).

        Replaces dense `F.one_hot(bids, 51) @ bp_flat` (`[2B, 51] @ [51, 3712]`) with direct row gather
        `F.embedding(bids.reshape(-1), bp)` (`0.00e+00` FP32/BF16 parity, zero one-hot allocation, CUDA/HIP Graph safe).
        """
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
            layout_h = F.embedding(bids.reshape(-1), bp).view(b, self.max_seats, encode.N_CELLS, self.map_cell_dim)
            pre = F.linear(dyn, w_d) + layout_h + seat_d.view(1, self.max_seats, 1, -1)
            if v19_bias is not None:
                pre = pre + v19_bias
            h = F.silu(pre)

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

        # Base layers: SiLU + base ResBlocks (`policy_trunk[1 : -3]`), then optional `pol_extra_blocks`,
        # then tail (`_RMSNorm -> Linear(1024, 384) -> _RMSNorm`, `policy_trunk[-3:]`).
        n_pre_tail = len(self.policy_trunk) - 3
        for layer in self.policy_trunk[1:n_pre_tail]:
            h = layer(h)
        for blk in self.pol_extra_blocks:
            h = blk(h)
        for layer in self.policy_trunk[n_pre_tail:]:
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
        eff_vs = bool(getattr(self, "use_vsearch", False)) if use_vsearch is None else bool(use_vsearch)
        trunk = (
            self.vsearch_trunk
            if (eff_vs and getattr(self, "vsearch_trunk", None) is not None)
            else self.value_trunk
        )
        side_v20 = (
            getattr(self, "vsearch_v20_side", None)
            if (trunk is self.vsearch_trunk and getattr(self, "vsearch_v20_side", None) is not None)
            else self.value_trunk_v20_side
        )
        h = trunk[0](v_in)
        if side_v20 is not None:
            v20_in = self._build_v20_side_input(batch, v_in.shape[0], v_in.device, v_in.dtype)
            h = h + side_v20(v20_in).to(v_in.dtype)
        if trunk is self.value_trunk and self.value_trunk_v21_side is not None:
            v21_in = self._build_v21_side_input(batch, v_in.shape[0], v_in.device, v_in.dtype)
            h = h + self.value_trunk_v21_side(v21_in).to(v_in.dtype)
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

    # --- Native `v21` 3-Slab APIs (Drop-in parity with `Arkos22ESNet` & `V21GpuRolloutBuffer`) ---

    def forward_policy_only(
        self,
        batch: dict[str, Any],
        pack_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly public Policy forward on native `v21` 3-slab (ZERO `priv_*` access!)."""
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=False, include_options=True, pack_len=pack_len)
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
        """Value-only forward (`value_head='rl'` privileged scalar MSE, or `obs_only=True`/`value_head='obs'` zero-leak)."""
        if obs_only or value_head == "obs":
            return self.forward_obs_value(batch, pack_len=pack_len)
        if value_head not in ("rl", "search"):
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'rl', 'search', or 'obs'")
        use_vs = value_head == "search"
        if use_vs and ((not self.use_vsearch_head) or self.vsearch_val_head is None):
            raise ValueError("value_head='search' requested on FastArkNovaV21FPNet without trained vsearch heads!")

        ub = unpack_v21_slab_for_v21fp(batch, include_priv=True, include_options=False, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        cards, _, inputs, _, _, _ = self._encode_state_full(ub, pack_len=eff_pk)
        v_state = self._encode_value_state(ub, cards, inputs, use_vsearch=use_vs)
        if use_vs:
            v_raw, m_raw = self.forward_vsearch_logits(v_state)
        else:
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
        """Strictly public zero-leak `V_obs` forward (ZERO `priv_*` access!)."""
        if (
            (not self.use_obs_value)
            or self.obs_value_trunk is None
            or self.obs_val_head is None
            or self.obs_mgn_head is None
        ):
            raise ValueError("forward_obs_value requested without obs_value_trunk (refusing silent fallback!)")
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=False, include_options=False, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        _, _, inputs, _, _, _ = self._encode_state_full(ub, pack_len=eff_pk)
        o_state = self._run_obs_value_trunk(inputs.detach(), batch=ub)
        ov_raw = self.obs_val_head(o_state).float()
        om_raw = self.obs_mgn_head(o_state).float()
        obs_win, obs_mgn = self.value_from_logits(ov_raw, om_raw, batch=ub)
        out: dict[str, torch.Tensor] = {
            "v_win": obs_win,
            "v_mgn": obs_mgn,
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
        """Single-encode joint Policy + privileged scalar-MSE `V_world` forward on native `v21` 3-slab."""
        if value_head not in ("rl", "search"):
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'rl' or 'search'")
        use_vs = value_head == "search"
        if use_vs and ((not self.use_vsearch_head) or self.vsearch_val_head is None):
            raise ValueError("value_head='search' requested on FastArkNovaV21FPNet without trained vsearch heads!")

        ub = unpack_v21_slab_for_v21fp(batch, include_priv=True, include_options=True, pack_len=pack_len)
        eff_pk = pack_len if pack_len is not None else ub.get("pack_len")
        cards, card_tok, inputs, actor_cells, p_opt_slots, moe_gates = self._encode_state_full(ub, pack_len=eff_pk)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        logp, raw_logits, owner = self._score_options_with_raw_logits(
            ub, cards, card_tok, state, actor_cells, p_opt_slots
        )
        v_state = self._encode_value_state(ub, cards, inputs, use_vsearch=use_vs)
        if use_vs:
            v_raw, m_raw = self.forward_vsearch_logits(v_state)
        else:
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

    # --- Static CUDA/HIP Graph Entrypoints (`Arkos22GraphRunner` zero-change compatibility) ---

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
        """Static-shape, zero-host-sync, `enable_fast_inference()`-compatible policy trunk for CUDA/HIP Graph."""
        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
        }
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=False, include_options=False)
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
        """Static-shape, zero-host-sync, `enable_fast_inference()`-compatible Joint(P+V) trunk for CUDA/HIP Graph."""
        if value_head not in ("rl", "search"):
            raise ValueError(f"Unknown value_head={value_head!r}; expected 'rl' or 'search'")
        use_vs = value_head == "search"
        if use_vs and ((not self.use_vsearch_head) or self.vsearch_val_head is None):
            raise ValueError("value_head='search' requested on FastArkNovaV21FPNet without trained vsearch heads!")

        batch = {
            "fp16_slab": fp16_slab,
            "int_slab": {"u8_slab": int_u8_slab, "i16_slab": int_i16_slab},
            "priv_slab": {"priv_sets": priv_sets, "priv_fp16_slab": priv_fp16_slab},
        }
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=True, include_options=False)
        cards, card_tok, inputs, actor_cells, _, moe_gates = self._encode_state_full(ub)
        state = self._run_policy_trunk(inputs, moe_gates, batch=ub)
        v_state = self._encode_value_state(ub, cards, inputs, use_vsearch=use_vs)
        if use_vs:
            v_raw, m_raw = self.forward_vsearch_logits(v_state)
        else:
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
        """Option scorer matching `Arkos22GraphRunner` contract with exact `FastArkNovaPPONet` bit parity.

        Reuses pre-padded `flat_tok_pad0` (`[1 + b_pad * l_pad, d_card]`) and `flat_cells_pad0`
        (`[b_pad * 59, map_cell_dim]`) from `graph_encode_*_trunk` with zero padding reallocation.
        """
        if compute_opt_pol:
            raise ValueError("FastArkNovaV21FPNet does not define an opt_pol_tail head (compute_opt_pol=True unsupported)")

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
            raise ValueError(
                "FastArkNovaV21FPNet.score_options_v3 expected pub['action_slots'] [B, 25] or pub['scalars'] [B, 493]"
            )
        has_slot = (is_act | is_xtok) & has_act
        slot_feats = F.embedding(owner * 5 + act_idx, slot_table) * has_slot.unsqueeze(-1).to(ad)

        opt_num_t = opt_numbers.to(ad)
        if int(opt_num_t.shape[-1]) != self._opt_num_dim:
            raise ValueError(
                f"FastArkNovaV21FPNet.score_options_v3: option_numbers last dim {int(opt_num_t.shape[-1])} != {self._opt_num_dim}"
            )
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

        ban_id = int(getattr(self, "ban_upgrade_word_id", -1))
        if ban_id >= 0 and self._word_upgrade_id >= 0:
            is_ban_opt = (w0 == self._word_upgrade_id) & (w1 == ban_id)
            n_keep_row = torch.zeros(b, device=state.device, dtype=torch.int64).index_add(
                0, owner, (~is_ban_opt).to(torch.int64)
            )
            ban_active_opt = is_ban_opt & (n_keep_row.index_select(0, owner) >= 1)
            raw_for_7 = torch.where(ban_active_opt, torch.full_like(raw_logits, -1e30), raw_logits)
        else:
            raw_for_7 = raw_logits

        cat = torch.where(is_xtok, 5, torch.where(is_act & has_act, act_idx, 6))
        group_id = owner * 7 + cat
        intra_logp = log_probabilities(raw_for_7, group_id, b * 7)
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
        return {
            "logp": logp,
            "raw_logits": raw_logits,
            "owner": owner,
        }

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
        """Exact `Route-1 1B` training forward on native `v21` 3-slab (hierarchical entropy, logit_z, scalar MSE)."""
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=compute_value, include_options=True, pack_len=pack_len)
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

    # Override legacy `FastArkNovaPPONet` entrypoints so both 3-slab & unpacked `v21` dicts work uniformly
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
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=need_value, include_options=True, pack_len=pack_len)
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
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=(not obs_only), include_options=False, pack_len=pack_len)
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

    def forward_train(
        self,
        batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        build_entropy_intra_scale: float = 0.15,
        decouple_build_cat: bool = True,
        intra_logit_z_weight: float = 0.05,
        decouple_uow_ent: bool | None = None,
        compute_obs_value: bool = True,
        compute_value: bool = True,
        return_encoded: bool = False,
        allow_zero_pad_graft: bool = False,
    ) -> dict[str, torch.Tensor]:
        ub = unpack_v21_slab_for_v21fp(batch, include_priv=compute_value, include_options=True, pack_len=pack_len)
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
            return_encoded=return_encoded,
            allow_zero_pad_graft=allow_zero_pad_graft,
        )
        if compute_value and "val_pred" in out and "mgn_pred_s" in out:
            out["v_win"] = out["val_pred"]
            out["v_mgn"] = out["mgn_pred_s"] * 20.0
        return out

    @staticmethod
    def vrl_value_loss(
        out: dict[str, torch.Tensor],
        ret_win: torch.Tensor,
        ret_mgn: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 1:1 `Route-1 1B` scalar MSE value loss (`train_ppo.py:2803-2804`)."""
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

    # --- `v21` Slice LR Boost & Health Telemetry (mirrors `Route-1 1B` `train_ppo.py:2983-2995` & `RT-80`) ---

    @torch.no_grad()
    def snapshot_v21_slices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Snapshot the 3 `v21`-only input weight suffix slices before `optimizer.step()`."""
        return (
            self.card_context.weight.data[:, SET_EXTRA_V20:V21_SET_EXTRA].clone(),
            self.map_cell.weight.data[:, MAP_DYN_V20:V21_MAP_DYN].clone(),
            self.opt_dense.weight.data[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS].clone(),
        )

    @torch.no_grad()
    def apply_v21_slice_lr_boost(
        self,
        prev_slices: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        slice_lr_mult: float = 6.0,
        hex_lr_mult: float = 0.35,
    ) -> None:
        """Apply exact post-step `slice_lr_mult` (`6x`) on the 3 `v21`-only input suffix slices
        without disturbing old `card_context` (`1.0x`), `opt_dense` (`1.0x`), or `map_cell` (`hex_lr_mult`)."""
        prev_cc, prev_mc, prev_od = prev_slices
        sm = float(slice_lr_mult)
        hm_raw = float(hex_lr_mult)
        alpha_base = sm - 1.0
        if abs(alpha_base) > 1e-9:
            cc_cur = self.card_context.weight.data[:, SET_EXTRA_V20:V21_SET_EXTRA]
            cc_cur.add_(cc_cur - prev_cc, alpha=alpha_base)
            od_cur = self.opt_dense.weight.data[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS]
            od_cur.add_(od_cur - prev_od, alpha=alpha_base)
        if hm_raw > 1e-9:
            alpha_mc = (sm / hm_raw) - 1.0
            if abs(alpha_mc) > 1e-9:
                mc_cur = self.map_cell.weight.data[:, MAP_DYN_V20:V21_MAP_DYN]
                mc_cur.add_(mc_cur - prev_mc, alpha=alpha_mc)

    @torch.no_grad()
    def v21_health_stats(self) -> dict[str, float]:
        """Exact `RT-80`-clean RMS telemetry of `v21` adapters (Step-0 == 0.00000; excludes 1D `_RMSNorm.weight`!)."""
        def _rms(t: torch.Tensor) -> float:
            return float(t.detach().float().pow(2).mean().sqrt().item()) if t.numel() > 0 else 0.0

        extra_rms = 0.0
        if len(self.pol_extra_blocks) > 0:
            ws = [
                (blk.w3.weight if blk.use_swiglu else blk.fc2.weight).detach().float().reshape(-1)
                for blk in self.pol_extra_blocks
            ]
            extra_rms = float(torch.cat(ws).pow(2).mean().sqrt().item())

        return {
            "v21_pol_side_rms": _rms(self.pol_v21_side[-1].weight),
            "v21_val_side_rms": _rms(self.value_trunk_v21_side[-1].weight),
            "v21_cc_rms": _rms(self.card_context.weight[:, SET_EXTRA_V20:V21_SET_EXTRA]),
            "v21_mc_rms": _rms(self.map_cell.weight[:, MAP_DYN_V20:V21_MAP_DYN]),
            "v21_od_rms": _rms(self.opt_dense.weight[:, OPT_NUMBERS_V20:V21_OPT_NUMBERS]),
            "v21_extra_blocks_rms": extra_rms,
        }


# ---------------------------------------------------------------------------
# Parameter Grouping & Optimizer Helper (`v21_side 15x`, `hex_spatial 0.25-0.5x`, `base 1.0x`)
# ---------------------------------------------------------------------------

def _is_no_decay(pname: str, p: torch.Tensor) -> bool:
    return p.ndim < 2 or pname.endswith(".bias") or ("norm" in pname.lower())


def is_v21_fp_frozen_ppo_param(pname: str) -> bool:
    return pname.startswith(V21_FP_FROZEN_PPO_PREFIXES)


def is_v21_fp_val_rl_param(pname: str) -> bool:
    return pname.startswith(V21_FP_VAL_RL_PREFIXES)


def is_v21_fp_side_param(pname: str) -> bool:
    return pname.startswith(V21_FP_SIDE_PREFIXES)


def is_v21_fp_hex_spatial_param(pname: str) -> bool:
    return pname.startswith(V21_FP_HEX_SPATIAL_PREFIXES)


def build_v21_fp_param_groups(
    model: FastArkNovaV21FPNet,
    *,
    lr: float,
    v21_side_lr_mult: float = 15.0,
    hex_lr_mult: float = 0.35,
    val_lr_mult: float = 1.0,
    weight_decay: float = 1.0e-4,
    freeze_obs_and_search: bool = True,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups for `FastArkNovaV21FPNet`:
      - `v21_side` (`pol_v21_side`, `pol_extra_blocks`, `value_trunk_v21_side`): `15.0x` lr_mult
      - `hex_spatial` (`hex_gnn`, `map_cell`, `map_cell_pos`, `map_seat`, `map_out_norm`, `v19_cell_proj`, `hex_film_*`): `0.25-0.5x` (default `0.35x`)
      - `base_pol` (all remaining policy/shared params): `1.0x`
      - `base_val` (`value_trunk`, `value_trunk_v20_side`, `val_head`, `mgn_head`, `priv_*`, `aux_*`): `val_lr_mult`
      - `v21_slices` (`card_context[:,18:24]`, `map_cell[:,21:23]`, `opt_dense[:,34:42]`): boosted cleanly to `6.0x` via
        `snapshot_v21_slices()` + `apply_v21_slice_lr_boost(slice_lr_mult=6.0, hex_lr_mult=hex_lr_mult)`.
    """
    buckets: dict[tuple[str, str, float, bool], list[torch.Tensor]] = {}
    for pname, p in model.named_parameters():
        if freeze_obs_and_search and is_v21_fp_frozen_ppo_param(pname):
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        is_nd = _is_no_decay(pname, p)
        if is_v21_fp_val_rl_param(pname):
            role = "val"
            if pname.startswith("value_trunk_v21_side."):
                tag = "v21_side_val"
                mult = float(v21_side_lr_mult) * float(val_lr_mult)
            else:
                tag = "base_val"
                mult = float(val_lr_mult)
        else:
            role = "pol"
            if is_v21_fp_side_param(pname):
                tag = "v21_side_pol"
                mult = float(v21_side_lr_mult)
            elif is_v21_fp_hex_spatial_param(pname):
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


def build_v21_fp_optimizer(
    model: FastArkNovaV21FPNet,
    *,
    lr: float,
    v21_side_lr_mult: float = 15.0,
    hex_lr_mult: float = 0.35,
    val_lr_mult: float = 1.0,
    weight_decay: float = 1.0e-4,
    fused_adam: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[torch.optim.Optimizer, bool]:
    dev = torch.device(device)
    is_rocm = bool(getattr(torch.version, "hip", None))
    if fused_adam and (is_rocm or dev.type != "cuda"):
        raise ValueError("`--fused-adam` is forbidden on ROCm/HIP and CPU! Use standard AdamW (fused=False).")
    use_fused = bool(fused_adam) and (dev.type == "cuda") and (not is_rocm)
    groups = build_v21_fp_param_groups(
        model,
        lr=lr,
        v21_side_lr_mult=v21_side_lr_mult,
        hex_lr_mult=hex_lr_mult,
        val_lr_mult=val_lr_mult,
        weight_decay=weight_decay,
    )
    opt = torch.optim.AdamW(groups, lr=float(lr), eps=1e-5, fused=use_fused)
    return opt, use_fused


# ---------------------------------------------------------------------------
# Strict Fail-Closed Zero-Init Graft & Checkpoint Serialization
# ---------------------------------------------------------------------------

def graft_v21_fp_from_ppo(
    src_model: FastArkNovaPPONet,
    device: torch.device | str | None = None,
    *,
    v21_side_hidden: int = V21_SIDE_HIDDEN_DEFAULT,
    extra_pol_blocks: int = 0,
    strict_v21_inputs: bool = True,
) -> FastArkNovaV21FPNet:
    """Zero-init graft a `v20w512` `FastArkNovaPPONet` (e.g., `2.0-5.5B`) into `FastArkNovaV21FPNet`.

    Verifies every single source key is copied with exact shape/slice alignment and ONLY whitelisted
    `V21_FP_SIDE_PREFIXES` keys are newly created (`strict=True` load!).
    """
    if isinstance(src_model, FastArkNovaV21FPNet):
        raise ValueError("Source model is already a FastArkNovaV21FPNet; refusing double graft!")
    if not bool(getattr(src_model, "enc_v20", False)):
        raise ValueError("graft_v21_fp_from_ppo requires a v20 base model (enc_v20=True)!")

    grafted = FastArkNovaV21FPNet(
        src_model.cfg,
        v21_side_hidden=v21_side_hidden,
        extra_pol_blocks=extra_pol_blocks,
        strict_v21_inputs=strict_v21_inputs,
    )

    src_sd = src_model.state_dict()
    dst_sd = grafted.state_dict()
    for k, src_t in src_sd.items():
        if k not in dst_sd:
            raise RuntimeError(f"Unexpected source key missing from FastArkNovaV21FPNet: {k!r}")
        if k == "card_context.weight":
            assert tuple(src_t.shape) == (grafted.card_dim, SET_EXTRA_V20), f"bad src card_context: {src_t.shape}"
            assert tuple(dst_sd[k].shape) == (grafted.card_dim, V21_SET_EXTRA)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :SET_EXTRA_V20].copy_(src_t)
            dst_sd[k] = w_new
        elif k == "map_cell.weight":
            bf = int(encode.BOARD_FEATURES)
            assert tuple(src_t.shape) == (grafted.map_cell_dim, MAP_DYN_V20 + bf), f"bad src map_cell: {src_t.shape}"
            assert tuple(dst_sd[k].shape) == (grafted.map_cell_dim, V21_MAP_DYN + bf)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :MAP_DYN_V20].copy_(src_t[:, :MAP_DYN_V20])
            w_new[:, V21_MAP_DYN:].copy_(src_t[:, MAP_DYN_V20:])
            dst_sd[k] = w_new
        elif k == "opt_dense.weight":
            tail = 5 + 2 * grafted.map_cell_dim
            assert tuple(src_t.shape) == (grafted.option_dim, OPT_NUMBERS_V20 + tail), f"bad src opt_dense: {src_t.shape}"
            assert tuple(dst_sd[k].shape) == (grafted.option_dim, V21_OPT_NUMBERS + tail)
            w_new = torch.zeros_like(dst_sd[k])
            w_new[:, :OPT_NUMBERS_V20].copy_(src_t[:, :OPT_NUMBERS_V20])
            w_new[:, V21_OPT_NUMBERS:].copy_(src_t[:, OPT_NUMBERS_V20:])
            dst_sd[k] = w_new
        else:
            if tuple(src_t.shape) != tuple(dst_sd[k].shape):
                raise RuntimeError(
                    f"Shape mismatch during v21_fp graft on {k!r}: src={tuple(src_t.shape)} vs dst={tuple(dst_sd[k].shape)}"
                )
            dst_sd[k] = src_t.detach().clone()

    extra_keys = [k for k in dst_sd.keys() if k not in src_sd]
    bad_extra = [k for k in extra_keys if not k.startswith(V21_FP_SIDE_PREFIXES)]
    if bad_extra:
        raise RuntimeError(f"Non-whitelist new keys during v21_fp graft: {sorted(bad_extra)}")

    grafted.load_state_dict(dst_sd, strict=True)
    grafted.zero_v21_extensions()
    grafted.ban_upgrade_word_id = int(getattr(src_model, "ban_upgrade_word_id", -1))
    grafted.ban_upgrade_card = getattr(src_model, "ban_upgrade_card", None)
    if device is not None:
        grafted = grafted.to(torch.device(device))
    return grafted


def graft_v21_fp_from_checkpoint(
    src_ckpt_path: str | Path,
    device: torch.device | str | None = None,
    *,
    use_ema: bool = True,
    v21_side_hidden: int = V21_SIDE_HIDDEN_DEFAULT,
    extra_pol_blocks: int = 0,
    strict_v21_inputs: bool = True,
) -> tuple[FastArkNovaV21FPNet, dict[str, Any]]:
    """Load a read-only `2.0-5.5B` (`v20w512`) checkpoint and zero-init graft to `FastArkNovaV21FPNet`."""
    src_model, src_meta = load_ppo_checkpoint(Path(src_ckpt_path), torch.device("cpu"), use_ema=use_ema)
    grafted = graft_v21_fp_from_ppo(
        src_model,
        device=device,
        v21_side_hidden=v21_side_hidden,
        extra_pol_blocks=extra_pol_blocks,
        strict_v21_inputs=strict_v21_inputs,
    )
    meta = dict(src_meta)
    meta["grafted_from"] = str(src_ckpt_path)
    meta["arch"] = V21_FP_ARCH_NAME
    meta["encoder_version"] = V21_ENCODER_VERSION
    meta["v21_fp_cfg"] = dict(grafted.v21_fp_cfg)
    return grafted, meta


def is_v21_fp_checkpoint(ckpt_or_path: str | Path | dict[str, Any]) -> bool:
    if isinstance(ckpt_or_path, dict):
        ckpt = ckpt_or_path
    else:
        ckpt = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return False
    if str(ckpt.get("arch", "")) == V21_FP_ARCH_NAME:
        return True
    if "v21_fp_schema_version" in ckpt or "v21_fp_cfg" in ckpt:
        return True
    return False


def save_v21_fp_checkpoint(
    path: str | Path,
    model: FastArkNovaV21FPNet,
    *,
    ema_model: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a canonical `FastArkNovaV21FPNet` (`arch='v21_fp'`) checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": V21_FP_ARCH_NAME,
        "v21_fp_schema_version": V21_FP_SCHEMA_VERSION,
        "encoder_version": V21_ENCODER_VERSION,
        "strict_v21_inputs": True,
        "vrl_head_type": "mse",
        "v21_fp_cfg": dict(model.v21_fp_cfg),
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
        for k, v in extra.items():
            if k not in (
                "arch",
                "v21_fp_schema_version",
                "encoder_version",
                "v21_fp_cfg",
                "base_ppo_cfg",
                "model",
                "ema_model",
                "optimizer",
            ):
                payload[k] = v
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(out_path)
    return out_path


def load_v21_fp_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
    *,
    use_ema: bool = True,
    strict_v21_inputs: bool = True,
    return_raw: bool = False,
) -> tuple[FastArkNovaV21FPNet, dict[str, Any]] | tuple[FastArkNovaV21FPNet, dict[str, Any], dict[str, Any]]:
    """Fail-closed canonical loader for `FastArkNovaV21FPNet` (`arch='v21_fp'`) checkpoints."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict) or not is_v21_fp_checkpoint(ckpt):
        raise ValueError(f"Refusing non-v21_fp checkpoint in load_v21_fp_checkpoint: {path}")
    schema = ckpt.get("v21_fp_schema_version")
    if schema is not None and int(schema) != V21_FP_SCHEMA_VERSION:
        raise ValueError(f"v21_fp schema mismatch: got {schema}, expected {V21_FP_SCHEMA_VERSION}")
    hdr_enc = ckpt.get("encoder_version")
    if hdr_enc is None or int(hdr_enc) != V21_ENCODER_VERSION:
        raise ValueError(f"v21_fp header encoder_version={hdr_enc!r} != {V21_ENCODER_VERSION}")
    base_cfg = ckpt.get("base_ppo_cfg")
    v21_cfg = ckpt.get("v21_fp_cfg")
    if not isinstance(base_cfg, dict) or not isinstance(v21_cfg, dict):
        raise ValueError(f"v21_fp checkpoint missing 'base_ppo_cfg' or 'v21_fp_cfg': {path}")

    ema_sd = ckpt.get("ema_model") if ckpt.get("ema_model") is not None else ckpt.get("ema")
    sd = ema_sd if (use_ema and ema_sd is not None) else ckpt.get("model")
    if sd is None:
        raise ValueError(f"v21_fp checkpoint missing 'model'/'ema_model' state_dict: {path}")

    net = FastArkNovaV21FPNet(
        base_cfg,
        v21_side_hidden=int(v21_cfg.get("v21_side_hidden", V21_SIDE_HIDDEN_DEFAULT)),
        extra_pol_blocks=int(v21_cfg.get("extra_pol_blocks", 0)),
        strict_v21_inputs=bool(strict_v21_inputs),
    ).to(dev)
    net.load_state_dict(sd, strict=True)

    # Automatic load-time structural integrity checks
    assert tuple(net.card_context.weight.shape) == (net.card_dim, V21_SET_EXTRA)
    assert tuple(net.map_cell.weight.shape) == (net.map_cell_dim, V21_MAP_DYN + encode.BOARD_FEATURES)
    assert tuple(net.opt_dense.weight.shape) == (net.option_dim, V21_OPT_NUMBERS + 5 + 2 * net.map_cell_dim)
    assert not bool(net.use_option_film)
    assert net.vrl_head_type == "mse"

    meta: dict[str, Any] = {}
    if isinstance(ckpt.get("meta"), dict):
        meta.update(ckpt["meta"])
    for k, v in ckpt.items():
        if k not in ("model", "ema_model", "ema", "optimizer", "base_ppo_cfg", "v21_fp_cfg", "meta"):
            meta[k] = v
    meta.update(
        {
            "arch": V21_FP_ARCH_NAME,
            "v21_fp_schema_version": V21_FP_SCHEMA_VERSION,
            "encoder_version": V21_ENCODER_VERSION,
            "strict_v21_inputs": bool(strict_v21_inputs),
            "vrl_head_type": "mse",
            "used_ema": bool(use_ema and ema_sd is not None),
            "v21_fp_cfg": dict(net.v21_fp_cfg),
            "base_ppo_cfg": copy.deepcopy(net.base_ppo_cfg),
        }
    )
    if return_raw:
        return net, meta, ckpt
    return net, meta


__all__ = [
    "V21_FP_SCHEMA_VERSION",
    "V21_FP_ARCH_NAME",
    "V21_ENCODER_VERSION",
    "V21_SIDE_DIM",
    "V21_SIDE_HIDDEN_DEFAULT",
    "V21_SET_EXTRA",
    "V21_MAP_DYN",
    "V21_OPT_NUMBERS",
    "V21_FP_SIDE_PREFIXES",
    "V21_FP_HEX_SPATIAL_PREFIXES",
    "V21_FP_VAL_RL_PREFIXES",
    "V21_FP_FROZEN_PPO_PREFIXES",
    "reconstruct_pub_history_v1_from_v2",
    "unpack_v21_slab_for_v21fp",
    "FastArkNovaV21FPNet",
    "is_v21_fp_frozen_ppo_param",
    "is_v21_fp_val_rl_param",
    "is_v21_fp_side_param",
    "is_v21_fp_hex_spatial_param",
    "build_v21_fp_param_groups",
    "build_v21_fp_optimizer",
    "graft_v21_fp_from_ppo",
    "graft_v21_fp_from_checkpoint",
    "is_v21_fp_checkpoint",
    "save_v21_fp_checkpoint",
    "load_v21_fp_checkpoint",
]
