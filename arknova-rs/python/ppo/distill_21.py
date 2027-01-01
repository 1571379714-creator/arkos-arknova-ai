#!/usr/bin/env python3
"""Arkos 2.1 Phase 1b: Dual-Grandmaster Online Soft-Target Distillation -> M6-Pro (32.99M / CE-V2-Lite ~33.6M).

Design (Approved Arkos 2.1 Plan v2 — 1B + 2A + 3A):
  - Student: `M6-Pro` (~32.77M Dense default / ~32.99M with `--use-option-film`, enc=v18+v19,
    `fixed_board_id=None` multi-map, 1280x4 pol / 896x3 val, state=448, card=160, CountSetV3 14m+6c,
    HexGNN 80x3 3-hop pure-rings + HexStateFiLM + map_out_norm, optional `--use-option-film` [default False],
    native 51-bin HL-Gauss value/margin heads with `val_enc_grad_scale=0.10`, decoupled aux_binary +
    inc_aux_world, decouple_uow_ent; optional `--ce-lite` 1-layer 192d CrossEntityV2 ~33.8M).
  - Pure Dual-Grandmaster Frozen Teacher Pool (ZERO weak-teacher contamination!):
      * T_MAIN (0) = Arkos 2.0 4.5B (`ban=""`, Holdout +11.24 VP vs 1.9, unbanned all-around/Sp2/Bu+Sp apex)
      * T_BU   (1) = T_bu_20m (`ban="sponsors"`, modern 20M Build-II grandmaster trained from 4.5B + Turn-stratified TTL=1 RGSC)
  - Conflict-Free 25-Map Routing (`--routing-mode deterministic_map`, default — ZERO forward-KL mode averaging!):
      * 7 pure Build-II maps (`map0, plan3, plan3a, plan4a, plan5a, plan6a, plan14`): 100% T_BU
      * 18 T_MAIN maps (S10 + H1 `plan13` + D7 hybrid maps):                          100% T_MAIN
      * Opt-in `--routing-mode random_hash` restores legacy 60/45/25% overlap with an explicit warning.
  - Two-Phase Online DAgger (default 80M decisions):
      * Stage 1a (0 -> stage1a_m, default 35M): 100% Teacher-driven rollouts (`beta=1.0`, fixed single
        teacher per episode, zero mid-game switching) against 75% SP + 25% {T_MAIN, T_BU, 1.9-600M}.
      * Stage 1b (stage1a_m -> dagger_pure_m -> total_m, default 35M -> 55M -> 80M): Online DAgger with
        `beta` annealing `0.50 -> 0.00`, then 100% Student rollouts. Branch-consistent dynamic teacher
        routing reads acting player's `[up_bu, up_sp]` from `scalars[:, [15, 30]]` on GPU with zero sync:
          - `up_sp == True`                                -> T_MAIN (zero OOD: T_BU has `ban=sponsors`!)
          - `up_bu == True & ~up_sp & upg_sp_ban_frame`    -> T_MAIN (unbanned; avoids `-1e30` dual-upgrade ban!)
          - `up_bu == True & ~up_sp & ~upg_sp_ban_frame`   -> T_BU   (consistent Build-II specialist continuation!)
          - `~up_bu & ~up_sp`                              -> base_tid (deterministic map or opt-in episode hash)
  - Exact Losses (`0d3da9a` hemostasis recipe + native 51-bin HL-Gauss):
      * Policy: forward KL(pi_T || pi_S) + logit_z_coef=0.0015 (intra_logit_z_weight=0.05)
      * Value & Margin: exact 51-bin HL-Gauss cross-entropy blending 0.5*Teacher_V + 0.5*GAE_ret
        (RAW VP `[-75, +75]` for `mgn_logits` — exact match to `train_ppo.py`!)
      * Aux: `aux_binary (0.02)` + `aux_inc_world (0.05)`
  - Outputs standard `save_ppo_checkpoint` files (`distill_ema.pt`, `latest.pt`, `ema_*M.pt`)
    directly loadable by `eval_ladder.py` and `train_ppo.py --init-from`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_PPO_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PPO_DIR.parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

from python.gpu_lock import gpu_heavy_lock  # noqa: E402
from python.ppo.buffers import (  # noqa: E402
    GpuRolloutBuffer,
    V21GpuRolloutBuffer,
    slice_v21_slab_to_legacy_batch,
)
from python.ppo.distill_20m import (  # noqa: E402
    MAP_NAME_TO_IDX,
    ORACLE_MAP_NAMES_25,
    SCALAR_UPG_BU_IDX,
    SCALAR_UPG_SP_IDX,
    compute_top1_agreement,
    cosine_lr,
    hash_episode_bucket,
    slice_ragged_batch,
)
from python.ppo.model_ppo import (  # noqa: E402
    FastArkNovaPPONet,
    ModelEMA,
    encode,
    hl_gauss_ce_loss,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (  # noqa: E402
    ARKOS22_ARCH_PRESETS,
    PipelinedPpoCollector,
    PipelinedV21PpoCollector,
    _FallbackThreeGenOppAdapter,
    _compile_net_submodules,
    _infer_arkos22_preset_name,
    _per_group_inc_aux_loss,
    _summarize_audits,
    build_arkos22_es_model,
    build_arkos22_ppo_optimizer,
    build_ppo_optimizer,
    build_three_gen_opp_pool,
    compute_arkos22_policy_metrics,
    compute_ragged_kl_div,
    load_arkos22_train_ckpt,
    read_opp_pool_graph_stats,
    save_arkos22_train_ckpt,
)

# Teacher IDs: 0 = T_MAIN (4.5B unbanned), 1 = T_BU (T_bu_20m ban=sponsors)
T_MAIN = 0
T_BU = 1

ROUTING_MODES: tuple[str, str] = ("deterministic_map", "random_hash")

# Word IDs for exact Upgrade(Sponsors) ban-frame detection (mirrors `model_ppo.py:_score_options_common`).
WORD_UPGRADE_ID: int = int(encode.WORD_INDEX.get("upgrade", -1))
WORD_UOW_ID: int = int(encode.WORD_INDEX.get("upgrade_or_worker", -1))
WORD_SPONSORS_ID: int = int(encode.WORD_INDEX.get("sponsors", -1))

# [B3 Guardrail — Default] Conflict-free deterministic 25-map single-teacher routing (strictly `{0, 100}`).
# Eliminates unobservable `hash(episode_id)` forward-KL mode averaging (`p_bu * pi_BU + (1 - p_bu) * pi_MAIN`)
# on ALL 25/25 maps. Mirrors `distill_20m.py`'s 7 pure Build-II maps (`100% T_BU`), while routing all 18
# remaining maps (S10 + H1 `plan13` + D7 dual/hybrid maps) 100% to unbanned generalist grandmaster `T_MAIN`
# (`4.5B`, which natively handles Sp2, Bu+Sp dual-upgrade, and adaptive lines without any upgrade ban).
DETERMINISTIC_DUAL_MAP_BU_PCT: dict[str, int] = {
    # 7 Pure Build-II maps (exact match to `distill_20m.py` B-Core/B-Lean/D-Build): 100% T_BU
    "map0": 100,
    "plan3": 100,
    "plan3a": 100,
    "plan4a": 100,
    "plan5a": 100,
    "plan6a": 100,
    "plan14": 100,
    # 10 Pure Sponsor-II maps: 100% T_MAIN
    "plan12": 0,
    "plan5": 0,
    "plant1": 0,
    "plan2": 0,
    "plan4": 0,
    "plan6": 0,
    "plan7": 0,
    "plan9": 0,
    "plan10": 0,
    "plan11": 0,
    # 1 Pure Skip-Assoc / Bu+Sp Hybrid map (`plan13` requires unbanned T_MAIN, NEVER ban=sponsors T_BU!): 100% T_MAIN
    "plan13": 0,
    # 7 Dual / Hollywood hybrid maps (unbanned 4.5B handles both lines coherently): 100% T_MAIN
    "plan8a": 0,
    "plan8": 0,
    "plan1a": 0,
    "plan1": 0,
    "plana": 0,
    "plan7a": 0,
    "plan2a": 0,
}

# [Legacy Opt-In] Cluster-overlapping 25-map random-hash routing (`--routing-mode random_hash`).
# WARNING: mixes conflicting teachers (`T_MAIN` vs `T_BU`) via unobservable `hash(episode_id)` on all 25 maps
# (uniform 41.0% T_BU / 59.0% T_MAIN), inducing forward-KL linear mode averaging on pre-upgrade states.
RANDOM_HASH_DUAL_MAP_BU_PCT: dict[str, int] = {
    # B7 + plan13 (8 maps): 60% T_BU / 40% T_MAIN
    "map0": 60,
    "plan3": 60,
    "plan3a": 60,
    "plan4a": 60,
    "plan5a": 60,
    "plan6a": 60,
    "plan7": 60,
    "plan13": 60,
    # D7 remaining (6 maps): 45% T_BU / 55% T_MAIN
    "plan1a": 45,
    "plan2a": 45,
    "plan7a": 45,
    "plan8a": 45,
    "plan9": 45,
    "plan10": 45,
    # S10 + H1 (11 maps): 25% T_BU / 75% T_MAIN
    "plan1": 25,
    "plan2": 25,
    "plan4": 25,
    "plan5": 25,
    "plan6": 25,
    "plan8": 25,
    "plana": 25,
    "plant1": 25,
    "plan11": 25,
    "plan12": 25,
    "plan14": 25,
}

DEFAULT_DUAL_MAP_BU_PCT: dict[str, int] = DETERMINISTIC_DUAL_MAP_BU_PCT
assert set(DETERMINISTIC_DUAL_MAP_BU_PCT.keys()) == set(ORACLE_MAP_NAMES_25), (
    "Deterministic map routing table must cover exact 25 maps!"
)
assert set(DETERMINISTIC_DUAL_MAP_BU_PCT.values()) <= {0, 100}, (
    "Deterministic map routing table MUST use strictly {0, 100} per map (zero random-hash mode averaging)!"
)
assert set(RANDOM_HASH_DUAL_MAP_BU_PCT.keys()) == set(ORACLE_MAP_NAMES_25), (
    "Random-hash map routing table must cover exact 25 maps!"
)


def build_dual_routing_thresholds(
    device: torch.device,
    *,
    routing_mode: str = "deterministic_map",
) -> torch.Tensor:
    """Build GPU `[25]` int64 lookup table of `p_bu` thresholds (in `0..100`) indexed by `oracle_onehot_idx`."""
    if routing_mode == "deterministic_map":
        table = DETERMINISTIC_DUAL_MAP_BU_PCT
    elif routing_mode == "random_hash":
        table = RANDOM_HASH_DUAL_MAP_BU_PCT
    else:
        raise ValueError(f"Unsupported routing_mode={routing_mode!r}; expected one of {ROUTING_MODES}")
    t_bu_cut = [int(table[name]) for name in ORACLE_MAP_NAMES_25]
    return torch.tensor(t_bu_cut, dtype=torch.int64, device=device)


def _detect_sponsor_upgrade_ban_frames(
    batch: dict[str, torch.Tensor],
    up_sp: torch.Tensor,
    b: int,
    device: torch.device,
) -> torch.Tensor:
    """Detect rows `[B]` where `T_BU`'s `ban_upgrade_card='sponsors'` (`-1e30`) would actively mask `Upgrade(Sponsors)`.

    - When option tensors (`option_words`, `owner`) are present (`forward_act` & `distill_update_21`), uses the
      EXACT same condition as `FastArkNovaPPONet._score_options_common`: fires iff `(w0 == 'upgrade') & (w1 == 'sponsors')`
      appears among legal options AND at least one other legal option exists (`n_keep >= 1`). This covers both
      pure `Upgrade` and `UpgradeOrWorker` frames while leaving sole-option 5th-upgrade Plan 11 states unaffected.
    - When option tensors are absent (optionless `forward_value` bootstrap batches), falls back to
      `batch['context'][:, 0] in {'upgrade', 'upgrade_or_worker'} & (~up_sp)`.
    - 100% branchless on GPU (zero CPU-GPU sync).
    """
    if WORD_UPGRADE_ID < 0 or WORD_SPONSORS_ID < 0:
        return torch.zeros((b,), dtype=torch.bool, device=device)
    ow = batch.get("option_words")
    owner = batch.get("owner")
    if ow is not None and owner is not None:
        own_l = owner.long()
        is_upg_sp_opt = (ow[:, 0].long() == WORD_UPGRADE_ID) & (ow[:, 1].long() == WORD_SPONSORS_ID)
        has_upg_sp = (
            torch.zeros((b,), dtype=torch.int64, device=device).index_add(
                0, own_l, is_upg_sp_opt.to(torch.int64)
            )
            > 0
        )
        n_keep = torch.zeros((b,), dtype=torch.int64, device=device).index_add(
            0, own_l, (~is_upg_sp_opt).to(torch.int64)
        )
        return has_upg_sp & (n_keep >= 1)
    ctx = batch.get("context")
    if ctx is not None:
        ctx0 = ctx[:, 0].long()
        is_upg_ctx = ctx0 == WORD_UPGRADE_ID
        if WORD_UOW_ID >= 0:
            is_upg_ctx = is_upg_ctx | (ctx0 == WORD_UOW_ID)
        return is_upg_ctx & (~up_sp)
    return torch.zeros((b,), dtype=torch.bool, device=device)


def route_dual_teachers(
    batch: dict[str, torch.Tensor],
    ep_ids: torch.Tensor | None,
    t_bu_cut: torch.Tensor,
    *,
    dynamic_branch: bool = False,
) -> torch.Tensor:
    """Compute per-state teacher IDs (`[B]` int64 in `{0=T_MAIN, 1=T_BU}`) with zero CPU-GPU sync.

    - `dynamic_branch=False` (Stage 1a): purely determined by `(board_id, episode_id)` -> 100% consistent
      single grandmaster for every step of a game.
    - `dynamic_branch=True` (Stage 1b Online DAgger & V(S_T) bootstrap): inspects acting player's actual
      upgraded flags `(up_bu, up_sp)` from `scalars[:, [15, 30]]`:
        * `up_sp == True`                                -> `T_MAIN` (unbanned 4.5B; ZERO OOD on `T_BU`!)
        * `up_bu == True & ~up_sp & is_upg_sp_ban_frame` -> `T_MAIN` (B4 fix: unbanned 4.5B evaluates
          legitimate `Build II -> Sponsors II` dual-upgrade lines without `T_BU`'s `-1e30` sponsor ban!)
        * `up_bu == True & ~up_sp & ~is_upg_sp_ban_frame` -> `T_BU`  (modern Build-II continuation!)
        * `~up_bu & ~up_sp`                              -> `base_tid` (deterministic map or opt-in hash)
    """
    bid = (batch["maps_bid"][:, 0].to(torch.int64) - 26).clamp(0, 24)
    b = bid.shape[0]
    if ep_ids is not None:
        h = hash_episode_bucket(ep_ids, mod=100, salt=0x21A7)
    else:
        # Deterministic fallback when ep_ids is absent: exact for `deterministic_map` (`t_bu_cut in {0, 100}`);
        # picks majority teacher per map under `random_hash`.
        h = torch.full((b,), 50, dtype=torch.int64, device=bid.device)

    cut = t_bu_cut.index_select(0, bid)
    base_tid = torch.where(
        h < cut,
        torch.full_like(bid, T_BU),
        torch.full_like(bid, T_MAIN),
    )
    if not dynamic_branch:
        return base_tid

    sc = batch["scalars"]
    up_bu = sc[:, SCALAR_UPG_BU_IDX] > 0.5
    up_sp = sc[:, SCALAR_UPG_SP_IDX] > 0.5

    tid = base_tid
    # Committed to Build II without Sponsors II:
    #   - On non-upgrade-ban frames -> T_BU (consistent Build-II specialist continuation)
    #   - On Upgrade / UpgradeOrWorker frames where Upgrade(Sponsors) is a legal non-sole option ->
    #     route to unbanned T_MAIN so T_BU's `-1e30` ban NEVER teaches P(Upgrade Sponsors | up_bu) = 0!
    bu_only = up_bu & (~up_sp)
    is_upg_sp_ban_frame = _detect_sponsor_upgrade_ban_frames(batch, up_sp, b, bid.device)
    tid = torch.where(bu_only & (~is_upg_sp_ban_frame), torch.full_like(tid, T_BU), tid)
    tid = torch.where(bu_only & is_upg_sp_ban_frame, torch.full_like(tid, T_MAIN), tid)
    # Committed to Sponsors II (with or without Build II) -> T_MAIN (strictly zero OOD on T_BU!)
    tid = torch.where(up_sp, torch.full_like(tid, T_MAIN), tid)
    return tid


def build_m6_pro(*, ce_lite: bool = False, use_option_film: bool = False) -> FastArkNovaPPONet:
    """Build Arkos 2.1 multi-map `M6-Pro` student (`fixed_board_id=None`, `use_option_film` opt-in)."""
    model = FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=160,
        word_dim=32,
        state_dim=448,
        option_dim=256,
        pol_hidden=320,
        trunk_hidden=1280,
        trunk_blocks=4,
        val_trunk_hidden=896,
        val_trunk_blocks=3,
        set_encoder="count_set",
        set_attention=1,
        set_queries=20,
        set_count_queries=6,
        count_set_q_bias_init=-1.5,
        syn_mix_mult=4,
        attention_heads=4,
        map_cell_dim=80,
        hex_gnn_layers=3,
        hex_use_3hop=True,
        hex_pure_rings=True,
        fixed_board_id=None,
        map_layer_scale=False,
        map_use_norm=False,
        map_out_norm=True,
        use_hex_state_film=True,
        use_global_token=True,
        use_swiglu=False,
        hex_global_ctx=True,
        use_option_film=bool(use_option_film),
        small_policy_init=True,
        assume_full_seats=True,
        value_head="hl_gauss",
        vp_skip_init=0.0,
        val_enc_grad_scale=0.10,
        privileged_value=True,
        use_obs_value=False,
        obs_trunk_full=True,
        val_dropout=0.0,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_v19_map_features=True,
        use_policy_moe=False,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        use_cross_entity=bool(ce_lite),
        cross_entity_version=2,
        cross_entity_dim=192,
        cross_entity_layers=1,
        cross_entity_back_attn=False,
        decouple_uow_ent=True,
    )
    assert model.fixed_board_id is None, (
        f"Multi-map M6-Pro MUST have fixed_board_id=None, got {model.fixed_board_id!r}"
    )
    assert model.cfg.get("fixed_board_id") is None, (
        f"Multi-map M6-Pro cfg['fixed_board_id'] must be None, got {model.cfg.get('fixed_board_id')!r}"
    )
    return model


class DualTeacherRouter:
    """Frozen 2-teacher (`0=T_MAIN 4.5B`, `1=T_BU T_bu_20m`) dispatcher with 1.0x total forward cost."""

    def __init__(
        self,
        t_main: FastArkNovaPPONet,
        t_bu: FastArkNovaPPONet,
        device: torch.device,
        *,
        dynamic_branch: bool = False,
        routing_mode: str = "deterministic_map",
    ) -> None:
        self.teachers = [t_main, t_bu]
        self.device = device
        self.dynamic_branch = bool(dynamic_branch)
        self.routing_mode = str(routing_mode)
        self.t_bu_cut = build_dual_routing_thresholds(device, routing_mode=self.routing_mode)
        self._step_ep_ids: torch.Tensor | None = None
        self._boot_ep_ids: torch.Tensor | None = None
        # Attributes inspected by `PipelinedPpoCollector.collect_rollout`
        self.use_aux_heads = False
        self.use_inc_aux = False
        self.aux_scalars = None
        self.aux_binary = None
        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)

    def eval(self) -> DualTeacherRouter:
        for t in self.teachers:
            t.eval()
        return self

    def set_step_context(self, ep_ids_np: np.ndarray) -> None:
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._step_ep_ids = torch.from_numpy(arr.copy()).to(
            self.device, non_blocking=(self.device.type == "cuda")
        )

    def set_bootstrap_context(self, ep_ids_np: np.ndarray) -> None:
        """Register exact per-pool `b_meta['episode_id']` for the immediately following `forward_value` bootstrap."""
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._boot_ep_ids = torch.from_numpy(arr.copy()).to(
            self.device, non_blocking=(self.device.type == "cuda")
        )

    def forward_act(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        ep_ids: torch.Tensor | None = None,
        dynamic_branch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        eff_ep = ep_ids if ep_ids is not None else self._step_ep_ids
        eff_dyn = self.dynamic_branch if dynamic_branch is None else bool(dynamic_branch)
        tid = route_dual_teachers(batch, eff_ep, self.t_bu_cut, dynamic_branch=eff_dyn)
        b = int(tid.shape[0])
        m = int(batch["owner"].shape[0])
        out_logp = torch.empty((m,), dtype=torch.float32, device=self.device)
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.device) if need_value else None
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.device) if need_value else None

        for k, net in enumerate(self.teachers):
            rmask = tid == k
            sel = rmask.nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            if sel.numel() == b:
                lp_k, vw_k, vm_k = net.forward_act(batch, pack_len=pack_len, need_value=need_value)
                out_logp.copy_(lp_k.float())
                if need_value and out_vw is not None and out_vm is not None:
                    assert vw_k is not None and vm_k is not None
                    out_vw.copy_(vw_k.float())
                    out_vm.copy_(vm_k.float())
                break
            sub, omask = slice_ragged_batch(batch, sel, rmask)
            assert omask is not None
            lp_k, vw_k, vm_k = net.forward_act(sub, pack_len=pack_len, need_value=need_value)
            out_logp[omask] = lp_k.float()
            if need_value and out_vw is not None and out_vm is not None:
                assert vw_k is not None and vm_k is not None
                out_vw.index_copy_(0, sel, vw_k.float())
                out_vm.index_copy_(0, sel, vm_k.float())

        return out_logp, out_vw, out_vm, tid

    def forward_value(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        return_aux: bool = False,
        return_inc_aux: bool = False,
        ep_ids: torch.Tensor | None = None,
        dynamic_branch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not return_aux and not return_inc_aux, "DualTeacherRouter.forward_value does not supply student aux"
        b_rows = int(batch["scalars"].shape[0])
        boot_ep = self._boot_ep_ids
        self._boot_ep_ids = None  # consume once so stale pool IDs never leak across pools
        if ep_ids is not None:
            eff_ep: torch.Tensor | None = ep_ids
        elif boot_ep is not None and int(boot_ep.shape[0]) == b_rows:
            eff_ep = boot_ep
        else:
            eff_ep = None
        eff_dyn = self.dynamic_branch if dynamic_branch is None else bool(dynamic_branch)
        tid = route_dual_teachers(batch, eff_ep, self.t_bu_cut, dynamic_branch=eff_dyn)
        b = int(tid.shape[0])
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.device)
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.device)
        for k, net in enumerate(self.teachers):
            rmask = tid == k
            sel = rmask.nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            if sel.numel() == b:
                vw_k, vm_k = net.forward_value(batch, pack_len=pack_len)
                out_vw.copy_(vw_k.float())
                out_vm.copy_(vm_k.float())
                break
            sub, _ = slice_ragged_batch(batch, sel, rmask)
            vw_k, vm_k = net.forward_value(sub, pack_len=pack_len)
            out_vw.index_copy_(0, sel, vw_k.float())
            out_vm.index_copy_(0, sel, vm_k.float())
        return out_vw, out_vm


class DualDAggerRolloutActor:
    """Per-episode DAgger actor mixing `DualTeacherRouter` (prob `beta`) and `student` (prob `1-beta`)."""

    def __init__(self, student: FastArkNovaPPONet, router: DualTeacherRouter, teacher_prob: float = 1.0) -> None:
        self.student = student
        self.router = router
        self.teacher_prob = float(teacher_prob)
        self._step_ep_ids: torch.Tensor | None = None
        self._boot_ep_ids: torch.Tensor | None = None
        self.use_aux_heads = bool(student.use_aux_heads)
        self.use_inc_aux = bool(student.use_inc_aux)
        self.aux_scalars = student.aux_scalars
        self.aux_binary = student.aux_binary

    def eval(self) -> DualDAggerRolloutActor:
        self.student.eval()
        self.router.eval()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self.student, name)

    def set_step_context(self, ep_ids_np: np.ndarray) -> None:
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._step_ep_ids = torch.from_numpy(arr.copy()).to(
            self.router.device, non_blocking=(self.router.device.type == "cuda")
        )
        self.router._step_ep_ids = self._step_ep_ids

    def set_bootstrap_context(self, ep_ids_np: np.ndarray) -> None:
        """Register exact per-pool `b_meta['episode_id']` for matched GAE bootstrap in `forward_value`."""
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._boot_ep_ids = torch.from_numpy(arr.copy()).to(
            self.router.device, non_blocking=(self.router.device.type == "cuda")
        )
        self.router._boot_ep_ids = self._boot_ep_ids

    def forward_act(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        beta = float(self.teacher_prob)
        if beta >= 1.0 - 1e-6:
            lp, vw, vm, _ = self.router.forward_act(batch, pack_len=pack_len, need_value=need_value)
            return lp, vw, vm
        if beta <= 1e-6:
            return self.student.forward_act(batch, pack_len=pack_len, need_value=need_value)

        assert self._step_ep_ids is not None
        h_mix = hash_episode_bucket(self._step_ep_ids, mod=10000, salt=0xD466)
        thr = int(round(beta * 10000.0))
        t_mask = h_mix < thr
        s_mask = ~t_mask
        t_sel = t_mask.nonzero(as_tuple=True)[0]
        s_sel = s_mask.nonzero(as_tuple=True)[0]
        b = int(t_mask.shape[0])
        if t_sel.numel() == b:
            lp, vw, vm, _ = self.router.forward_act(batch, pack_len=pack_len, need_value=need_value)
            return lp, vw, vm
        if s_sel.numel() == b:
            return self.student.forward_act(batch, pack_len=pack_len, need_value=need_value)

        m = int(batch["owner"].shape[0])
        out_lp = torch.empty((m,), dtype=torch.float32, device=self.router.device)
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.router.device) if need_value else None
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.router.device) if need_value else None

        sub_t, om_t = slice_ragged_batch(batch, t_sel, t_mask)
        assert om_t is not None
        lp_t, vw_t, vm_t, _ = self.router.forward_act(
            sub_t, pack_len=pack_len, need_value=need_value, ep_ids=self._step_ep_ids.index_select(0, t_sel)
        )
        out_lp[om_t] = lp_t.float()
        if need_value and out_vw is not None and out_vm is not None:
            assert vw_t is not None and vm_t is not None
            out_vw.index_copy_(0, t_sel, vw_t.float())
            out_vm.index_copy_(0, t_sel, vm_t.float())

        sub_s, om_s = slice_ragged_batch(batch, s_sel, s_mask)
        assert om_s is not None
        lp_s, vw_s, vm_s = self.student.forward_act(sub_s, pack_len=pack_len, need_value=need_value)
        out_lp[om_s] = lp_s.float()
        if need_value and out_vw is not None and out_vm is not None:
            assert vw_s is not None and vm_s is not None
            out_vw.index_copy_(0, s_sel, vw_s.float())
            out_vm.index_copy_(0, s_sel, vm_s.float())

        return out_lp, out_vw, out_vm

    def forward_value(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        return_aux: bool = False,
        return_inc_aux: bool = False,
        ep_ids: torch.Tensor | None = None,
    ) -> Any:
        """Bootstrap V(S_T) matched 1-to-1 with `forward_act`'s value baseline across all DAgger phases (B5 fix).

        - `beta >= 1.0` (Stage 1a): 100% `router.forward_value` with exact `b_meta['episode_id']`.
        - `beta <= 0.0` (Stage 1b pure student): 100% `student.forward_value` (matches `forward_act`!).
        - `0 < beta < 1` (Stage 1b mixed DAgger): uses the exact same per-episode hash split
          (`hash_episode_bucket(ep_ids, mod=10000, salt=0xD466) < round(beta * 10000)`) as `forward_act`,
          bootstrapping teacher-driven episodes with `router` and student-driven episodes with `student`.
        """
        beta = float(self.teacher_prob)
        b = int(batch["scalars"].shape[0])
        boot_ep = self._boot_ep_ids
        self._boot_ep_ids = None
        self.router._boot_ep_ids = None
        if ep_ids is not None:
            eff_ep: torch.Tensor | None = ep_ids
        elif boot_ep is not None and int(boot_ep.shape[0]) == b:
            eff_ep = boot_ep
        else:
            eff_ep = None

        if beta >= 1.0 - 1e-6:
            return self.router.forward_value(
                batch,
                pack_len=pack_len,
                return_aux=return_aux,
                return_inc_aux=return_inc_aux,
                ep_ids=eff_ep,
            )
        if beta <= 1e-6:
            return self.student.forward_value(
                batch,
                pack_len=pack_len,
                return_aux=return_aux,
                return_inc_aux=return_inc_aux,
            )

        assert not return_aux and not return_inc_aux, (
            "Mixed DAgger forward_value requires external aux_target_net / inc_aux_target_net"
        )
        if eff_ep is None:
            # Graceful fallback if caller did not supply bootstrap ep_ids
            if beta < 0.5:
                return self.student.forward_value(batch, pack_len=pack_len)
            return self.router.forward_value(batch, pack_len=pack_len, ep_ids=None)

        h_mix = hash_episode_bucket(eff_ep, mod=10000, salt=0xD466)
        thr = int(round(beta * 10000.0))
        t_mask = h_mix < thr
        s_mask = ~t_mask
        t_sel = t_mask.nonzero(as_tuple=True)[0]
        s_sel = s_mask.nonzero(as_tuple=True)[0]
        if t_sel.numel() == b:
            return self.router.forward_value(batch, pack_len=pack_len, ep_ids=eff_ep)
        if s_sel.numel() == b:
            return self.student.forward_value(batch, pack_len=pack_len)

        out_vw = torch.empty((b,), dtype=torch.float32, device=self.router.device)
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.router.device)

        sub_t, _ = slice_ragged_batch(batch, t_sel, t_mask)
        vw_t, vm_t = self.router.forward_value(
            sub_t, pack_len=pack_len, ep_ids=eff_ep.index_select(0, t_sel)
        )
        out_vw.index_copy_(0, t_sel, vw_t.float())
        out_vm.index_copy_(0, t_sel, vm_t.float())

        sub_s, _ = slice_ragged_batch(batch, s_sel, s_mask)
        vw_s, vm_s = self.student.forward_value(sub_s, pack_len=pack_len)
        out_vw.index_copy_(0, s_sel, vw_s.float())
        out_vm.index_copy_(0, s_sel, vm_s.float())
        return out_vw, out_vm


def distill_update_21(
    student: FastArkNovaPPONet,
    router: DualTeacherRouter,
    optimizer: torch.optim.Optimizer,
    rollout_buf: GpuRolloutBuffer,
    rng: np.random.Generator,
    *,
    minibatch_size: int,
    max_grad_norm: float,
    use_bf16: bool,
    dynamic_branch: bool,
    kd_pol_coef: float = 1.0,
    kd_val_coef: float = 0.50,
    kd_mgn_coef: float = 0.25,
    ret_val_blend: float = 0.50,
    aux_coef: float = 0.02,
    inc_aux_coef: float = 0.05,
    logit_z_coef: float = 0.0015,
    intra_logit_z_weight: float = 0.05,
    teacher_temp: float = 1.0,
) -> dict[str, float]:
    """1 epoch of online dual-grandmaster soft-target distillation with exact 51-bin HL-Gauss value/margin."""
    student.train()
    n_tot = rollout_buf.cur_steps
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    t0 = time.perf_counter()

    ep_arr = np.asarray(rollout_buf.episode_id_cpu[:n_tot], dtype=np.uint64).view(np.int64)
    ep_ids_all_gpu = torch.from_numpy(ep_arr.copy()).to(dev, non_blocking=is_cuda)

    perm = rng.permutation(n_tot)
    chunks = [perm[i : i + minibatch_size] for i in range(0, n_tot, minibatch_size)]
    mb_meta = rollout_buf.prepare_epoch_minibatches(chunks)

    # Accumulate 14 GPU scalars (single `.cpu()` sync at end of epoch!)
    acc = torch.zeros(14, dtype=torch.float32, device=dev)
    tid_acc = torch.zeros(2, dtype=torch.float32, device=dev)
    n_steps = 0
    nan_skips = 0
    all_params = [p for p in student.parameters() if p.requires_grad]

    for b0, b1, m0, m1, mb_pk in mb_meta:
        batch, targets, mb_pk = rollout_buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
        b_sz = int(b1 - b0)
        ep_mb = ep_ids_all_gpu.index_select(0, rollout_buf._ep_idx_gpu[b0:b1])

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            t_logp, t_vwin, t_vmgn, tid = router.forward_act(
                batch, pack_len=mb_pk, need_value=True, ep_ids=ep_mb, dynamic_branch=dynamic_branch
            )
            assert t_vwin is not None and t_vmgn is not None
            if abs(float(teacher_temp) - 1.0) > 1e-6:
                owner_l = batch["owner"].long()
                scaled = t_logp.float() / float(teacher_temp)
                rmax = torch.full((b_sz,), -1e9, dtype=torch.float32, device=dev)
                rmax.scatter_reduce_(0, owner_l, scaled, reduce="amax", include_self=True)
                ex = (scaled - rmax.index_select(0, owner_l)).exp()
                rsum = torch.zeros((b_sz,), dtype=torch.float32, device=dev)
                rsum.index_add_(0, owner_l, ex)
                t_logp = (scaled - rmax.index_select(0, owner_l)) - rsum.clamp_min(1e-12).log().index_select(0, owner_l)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            out = student.forward_train(
                batch,
                pack_len=mb_pk,
                build_entropy_intra_scale=0.15,
                decouple_build_cat=True,
                intra_logit_z_weight=float(intra_logit_z_weight),
                decouple_uow_ent=True,
                compute_obs_value=False,
                compute_value=True,
            )

        s_logp = out["logp"].float()
        owner = out["owner"]
        loss_kd_pol = compute_ragged_kl_div(t_logp.detach(), s_logp, owner, b_sz)

        td_v = targets["td_valid"].float()
        t_vw_f = t_vwin.detach().float()
        t_vm_f = t_vmgn.detach().float()
        r_vw_f = targets["ret_win"].float()
        r_vm_f = targets["ret_mgn"].float()

        if student.value_head == "hl_gauss":
            v_kd = hl_gauss_ce_loss(
                out["val_logits"],
                t_vw_f,
                vmin=student.val_min,
                vmax=student.val_max,
                sigma_ratio=student.val_sigma_ratio,
                edges=student.val_edges,
            )
            v_mc = hl_gauss_ce_loss(
                out["val_logits"],
                r_vw_f,
                vmin=student.val_min,
                vmax=student.val_max,
                sigma_ratio=student.val_sigma_ratio,
                edges=student.val_edges,
                mask=td_v,
            )
            loss_v = (1.0 - float(ret_val_blend)) * v_kd + float(ret_val_blend) * v_mc

            # RAW VP [-75, +75] matching `train_ppo.py` L2591-2599 (NOT * 0.05!)
            m_kd = hl_gauss_ce_loss(
                out["mgn_logits"],
                t_vm_f,
                vmin=student.margin_min,
                vmax=student.margin_max,
                sigma_ratio=student.margin_sigma_ratio,
                edges=student.mgn_edges,
            )
            m_mc = hl_gauss_ce_loss(
                out["mgn_logits"],
                r_vm_f,
                vmin=student.margin_min,
                vmax=student.margin_max,
                sigma_ratio=student.margin_sigma_ratio,
                edges=student.mgn_edges,
                mask=td_v,
            )
            loss_m = (1.0 - float(ret_val_blend)) * m_kd + float(ret_val_blend) * m_mc
        else:
            td_den = td_v.sum().clamp_min(1.0)
            s_vw_m = out["val_pred"].float()
            s_vm_s = out["mgn_pred_s"].float()
            v_kd = 0.5 * (s_vw_m - t_vw_f).pow(2).mean()
            v_mc = 0.5 * ((s_vw_m - r_vw_f).pow(2) * td_v).sum() / td_den
            loss_v = (1.0 - float(ret_val_blend)) * v_kd + float(ret_val_blend) * v_mc
            m_kd = 0.5 * (s_vm_s - t_vm_f * 0.05).pow(2).mean()
            m_mc = 0.5 * ((s_vm_s - r_vm_f * 0.05).pow(2) * td_v).sum() / td_den
            loss_m = (1.0 - float(ret_val_blend)) * m_kd + float(ret_val_blend) * m_mc

        total_loss = float(kd_pol_coef) * loss_kd_pol + float(kd_val_coef) * loss_v + float(kd_mgn_coef) * loss_m

        loss_aux = torch.zeros((), dtype=torch.float32, device=dev)
        if aux_coef > 0.0 and "aux_valid" in targets and out.get("aux_binary") is not None:
            am = targets["aux_valid"].float()
            am_sum = am.sum().clamp_min(1.0)
            abin_l = F.binary_cross_entropy_with_logits(
                out["aux_binary"].float(), targets["aux_binary"].float(), reduction="none"
            ).mean(dim=1)
            loss_aux = (abin_l * am).sum() / am_sum
            total_loss = total_loss + float(aux_coef) * loss_aux

        loss_inc = torch.zeros((), dtype=torch.float32, device=dev)
        if inc_aux_coef > 0.0 and "inc_aux_targets" in targets and out.get("aux_inc_world") is not None:
            loss_inc, _, _ = _per_group_inc_aux_loss(
                out["aux_inc_world"], targets["inc_aux_targets"], targets["inc_aux_weights"]
            )
            total_loss = total_loss + float(inc_aux_coef) * loss_inc

        loss_z = torch.zeros((), dtype=torch.float32, device=dev)
        if logit_z_coef > 0.0 and "logit_z_loss" in out:
            loss_z = out["logit_z_loss"].float().mean()
            total_loss = total_loss + float(logit_z_coef) * loss_z

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm)
        fin = torch.isfinite(total_loss.detach() + gn.detach().float())
        if not bool(fin.item()):
            nan_skips += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        n_steps += 1

        with torch.no_grad():
            if student.value_head == "hl_gauss":
                s_vw = (F.softmax(out["val_logits"].detach().float(), dim=-1) * student.val_centers).sum(dim=-1)
                s_vm = (F.softmax(out["mgn_logits"].detach().float(), dim=-1) * student.mgn_centers).sum(dim=-1)
            else:
                s_vw = out["val_pred"].detach().float()
                s_vm = out["mgn_pred_s"].detach().float() * 20.0
            top1 = compute_top1_agreement(t_logp, s_logp, owner, batch["counts"])
            v_var = t_vw_f.var(unbiased=False).clamp_min(1e-6)
            ev_v = 1.0 - (s_vw - t_vw_f).pow(2).mean() / v_var
            m_var = t_vm_f.var(unbiased=False).clamp_min(1e-6)
            ev_m = 1.0 - (s_vm - t_vm_f).pow(2).mean() / m_var
            val_sat = (s_vw.abs() >= 0.80).float().mean()
            t_ent = -(t_logp.float().exp() * t_logp.float()).sum() / float(b_sz)
            s_ent = out["entropy"].detach().float().mean()
            acc[0] += loss_kd_pol.detach()
            acc[1] += loss_v.detach()
            acc[2] += loss_m.detach()
            acc[3] += loss_aux.detach()
            acc[4] += loss_inc.detach()
            acc[5] += loss_z.detach()
            acc[6] += total_loss.detach()
            acc[7] += gn.detach().float()
            acc[8] += top1
            acc[9] += ev_v
            acc[10] += ev_m
            acc[11] += t_ent
            acc[12] += s_ent
            acc[13] += val_sat
            tid_acc[0] += (tid == T_MAIN).float().mean()
            tid_acc[1] += (tid == T_BU).float().mean()

    inv = 1.0 / max(1, n_steps)
    vals = (acc * inv).cpu().tolist()
    tids = (tid_acc * inv).cpu().tolist()
    return {
        "kd_kl": vals[0],
        "loss_v": vals[1],
        "loss_m": vals[2],
        "loss_aux": vals[3],
        "loss_inc": vals[4],
        "logit_z": vals[5],
        "total_loss": vals[6],
        "grad_norm": vals[7],
        "top1_agree": vals[8],
        "ev_win_kd": vals[9],
        "ev_mgn_kd": vals[10],
        "t_ent": vals[11],
        "s_ent": vals[12],
        "val_sat": vals[13],
        "t_main_frac": tids[0],
        "t_bu_frac": tids[1],
        "nan_skips": float(nan_skips),
        "train_s": time.perf_counter() - t0,
    }


# ============================================================================
# Arkos 2.2-ES (`--arch arkos22_es`, Native `enc_v21`) Multi-Teacher DAgger
# ============================================================================


def _slice_v21_ragged_batch(
    v21_batch: dict[str, Any],
    sel: torch.Tensor,
    rmask: torch.Tensor,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Slice a subset of rows `sel` from a native `enc_v21` 3-slab batch (remapping ragged `owner`)."""
    b_sub = int(sel.shape[0])
    int_s = v21_batch["int_slab"]
    out: dict[str, Any] = {
        "encoder_version": 21,
        "batch_size": b_sub,
        "pack_len": int(v21_batch.get("pack_len", int(int_s["i16_slab"].shape[1]) - 4)),
        "fp16_slab": v21_batch["fp16_slab"].index_select(0, sel),
        "int_slab": {
            "u8_slab": int_s["u8_slab"].index_select(0, sel),
            "i16_slab": int_s["i16_slab"].index_select(0, sel),
        },
    }
    if "priv_slab" in v21_batch and isinstance(v21_batch["priv_slab"], dict):
        ps = v21_batch["priv_slab"]
        out["priv_slab"] = {
            "priv_sets": ps["priv_sets"].index_select(0, sel),
            "priv_fp16_slab": ps["priv_fp16_slab"].index_select(0, sel),
        }
    omask: torch.Tensor | None = None
    if "opt_slab" in v21_batch and isinstance(v21_batch["opt_slab"], dict):
        oslab = v21_batch["opt_slab"]
        owner_full = oslab["owner"].long()
        omask = rmask.index_select(0, owner_full)
        remap = torch.full((int(rmask.shape[0]),), -1, dtype=torch.int64, device=sel.device)
        remap[sel] = torch.arange(b_sub, dtype=torch.int64, device=sel.device)
        sub_owner = remap.index_select(0, owner_full[omask])
        sub_counts = oslab["counts"].index_select(0, sel)
        out["opt_slab"] = {
            "fp16": oslab["fp16"][omask],
            "i16_slab": oslab["i16_slab"][omask],
            "u8_slab": oslab["u8_slab"][omask],
            "counts": sub_counts,
            "owner": sub_owner,
        }
        out["counts"] = sub_counts
        out["owner"] = sub_owner
        out["total_options"] = int(sub_owner.shape[0])
    return out, omask


def compute_balanced_kl_div(
    t_logp: torch.Tensor,
    s_logp: torch.Tensor,
    owner: torch.Tensor,
    batch_size: int,
    *,
    alpha_rkl: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balanced Forward+Reverse KL: `(1 - alpha) * KL(pi_T || pi_S) + alpha * KL(pi_S || pi_T)`.

    Preserves crisp teacher entropy (~0.41) while avoiding pure Reverse-KL mode collapse.
    Safely clamps banned teacher log-probs (`-1e30`) to `-30.0` inside RKL so `0 * 1e30` never explodes.
    """
    a = float(max(0.0, min(1.0, alpha_rkl)))
    fkl = compute_ragged_kl_div(t_logp, s_logp, owner, batch_size)
    if a <= 0.0:
        return fkl, fkl, fkl.new_zeros(())
    t_lp_safe = t_logp.float().clamp_min(-30.0)
    rkl = compute_ragged_kl_div(s_logp, t_lp_safe, owner, batch_size)
    return (1.0 - a) * fkl + a * rkl, fkl, rkl


class MultiTeacherV21Router:
    """Episode-consistent heterogeneous multi-teacher router (`v20`/`v18`/`v21` teachers on native `v21` slabs).

    Routes each episode to ONE consistent frozen teacher via `hash_episode_bucket(ep_id)` matching
    `teacher_weights` (e.g. `75% 2.0-5.5B + 15% T_bu_20m + 10% 4.5B`, ZERO split-map conflict hack!).
    Projects `v21` slabs directly to `v20`/`v18` on GPU via `slice_v21_slab_to_legacy_batch` (0 extra Rust encodes).
    """

    def __init__(
        self,
        teachers: list[Any],
        weights: list[float],
        device: torch.device,
    ) -> None:
        if not teachers:
            raise ValueError("MultiTeacherV21Router requires at least 1 frozen teacher!")
        if len(weights) != len(teachers):
            raise ValueError(f"len(weights)={len(weights)} != len(teachers)={len(teachers)}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if np.any(w_arr < 0.0) or float(w_arr.sum()) <= 0.0:
            raise ValueError(f"Invalid teacher weights: {weights}")
        w_norm = w_arr / float(w_arr.sum())
        cum = np.cumsum(w_norm)
        cum[-1] = 1.0
        self.teachers = list(teachers)
        self.weights = [float(x) for x in w_norm]
        self.cum_thresh = torch.tensor(
            [int(round(c * 10000.0)) for c in cum], dtype=torch.int64, device=device
        )
        self.device = device
        self._step_ep_ids: torch.Tensor | None = None
        self._boot_ep_ids: torch.Tensor | None = None
        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)

    def eval(self) -> MultiTeacherV21Router:
        for t in self.teachers:
            t.eval()
        return self

    def route_episode_ids(self, ep_ids: torch.Tensor | None, b: int) -> torch.Tensor:
        if len(self.teachers) == 1:
            return torch.zeros((int(b),), dtype=torch.int64, device=self.device)
        if ep_ids is None:
            return torch.zeros((int(b),), dtype=torch.int64, device=self.device)
        h = hash_episode_bucket(ep_ids.to(self.device), mod=10000, salt=0xA22D)
        tid = torch.zeros((int(b),), dtype=torch.int64, device=self.device)
        for k in range(1, len(self.teachers)):
            tid = torch.where(h >= self.cum_thresh[k - 1], torch.full_like(tid, k), tid)
        return tid

    def _run_one_teacher_act(
        self,
        net: Any,
        v21_sub: dict[str, Any],
        *,
        need_value: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        pk = int(v21_sub.get("pack_len", 1))
        if hasattr(net, "forward_joint_pqv"):
            if need_value and "priv_slab" in v21_sub:
                out = net.forward_joint_pqv(v21_sub, pack_len=pk, value_head="rl")
                return out["logp"].float(), out["v_win"].float(), out["v_mgn"].float()
            out = net.forward_policy_only(v21_sub, pack_len=pk)
            return out["logp"].float(), None, None
        leg = slice_v21_slab_to_legacy_batch(
            v21_sub,
            enc_v20=bool(getattr(net, "enc_v20", False)),
            collect_history=bool(getattr(net, "use_v20_public_history", False)),
            include_priv=bool(need_value),
        )
        lp, vw, vm = net.forward_act(leg, pack_len=pk, need_value=need_value)
        return lp.float(), (vw.float() if vw is not None else None), (vm.float() if vm is not None else None)

    def _run_one_teacher_val(self, net: Any, v21_sub: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        pk = int(v21_sub.get("pack_len", 1))
        if hasattr(net, "forward_value_only"):
            vout = net.forward_value_only(v21_sub, pack_len=pk, value_head="rl")
            return vout["v_win"].float(), vout["v_mgn"].float()
        leg = slice_v21_slab_to_legacy_batch(
            v21_sub,
            enc_v20=bool(getattr(net, "enc_v20", False)),
            collect_history=bool(getattr(net, "use_v20_public_history", False)),
            include_priv=True,
        )
        vw, vm = net.forward_value(leg, pack_len=pk)
        return vw.float(), vm.float()

    @torch.no_grad()
    def forward_act_v21(
        self,
        v21_batch: dict[str, Any],
        *,
        ep_ids: torch.Tensor | None = None,
        need_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        b = int(v21_batch["fp16_slab"].shape[0])
        m = int(v21_batch["opt_slab"]["owner"].shape[0])
        eff_ep = ep_ids if ep_ids is not None else self._step_ep_ids
        tid = self.route_episode_ids(eff_ep, b)
        out_lp = torch.empty((m,), dtype=torch.float32, device=self.device)
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.device) if need_value else None
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.device) if need_value else None

        for k, net in enumerate(self.teachers):
            rmask = tid == k
            sel = rmask.nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            if sel.numel() == b:
                lp_k, vw_k, vm_k = self._run_one_teacher_act(net, v21_batch, need_value=need_value)
                out_lp.copy_(lp_k)
                if need_value and out_vw is not None and out_vm is not None:
                    assert vw_k is not None and vm_k is not None
                    out_vw.copy_(vw_k)
                    out_vm.copy_(vm_k)
                break
            sub_v21, omask = _slice_v21_ragged_batch(v21_batch, sel, rmask)
            assert omask is not None
            lp_k, vw_k, vm_k = self._run_one_teacher_act(net, sub_v21, need_value=need_value)
            out_lp[omask] = lp_k
            if need_value and out_vw is not None and out_vm is not None:
                assert vw_k is not None and vm_k is not None
                out_vw.index_copy_(0, sel, vw_k)
                out_vm.index_copy_(0, sel, vm_k)
        return out_lp, out_vw, out_vm, tid

    @torch.no_grad()
    def forward_value_v21(
        self,
        v21_batch: dict[str, Any],
        *,
        ep_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = int(v21_batch["fp16_slab"].shape[0])
        boot_ep = self._boot_ep_ids
        self._boot_ep_ids = None
        eff_ep = ep_ids if ep_ids is not None else (boot_ep if (boot_ep is not None and int(boot_ep.shape[0]) == b) else None)
        tid = self.route_episode_ids(eff_ep, b)
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.device)
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.device)
        for k, net in enumerate(self.teachers):
            rmask = tid == k
            sel = rmask.nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            if sel.numel() == b:
                vw_k, vm_k = self._run_one_teacher_val(net, v21_batch)
                out_vw.copy_(vw_k)
                out_vm.copy_(vm_k)
                break
            sub_v21, _ = _slice_v21_ragged_batch(v21_batch, sel, rmask)
            vw_k, vm_k = self._run_one_teacher_val(net, sub_v21)
            out_vw.index_copy_(0, sel, vw_k)
            out_vm.index_copy_(0, sel, vm_k)
        return {"v_win": out_vw, "v_mgn": out_vm}


class MultiTeacherV21DAggerActor:
    """Per-episode DAgger rollout actor mixing `MultiTeacherV21Router` (prob `beta`) and `Arkos22ESNet` student."""

    def __init__(self, student: Any, router: MultiTeacherV21Router, teacher_prob: float = 1.0) -> None:
        self.student = student
        self.router = router
        self.teacher_prob = float(teacher_prob)
        self._step_ep_ids: torch.Tensor | None = None
        self._boot_ep_ids: torch.Tensor | None = None

    def eval(self) -> MultiTeacherV21DAggerActor:
        self.student.eval()
        self.router.eval()
        return self

    def set_step_context(self, ep_ids_np: np.ndarray) -> None:
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._step_ep_ids = torch.from_numpy(arr.copy()).to(
            self.router.device, non_blocking=(self.router.device.type == "cuda")
        )
        self.router._step_ep_ids = self._step_ep_ids

    def set_bootstrap_context(self, ep_ids_np: np.ndarray) -> None:
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._boot_ep_ids = torch.from_numpy(arr.copy()).to(
            self.router.device, non_blocking=(self.router.device.type == "cuda")
        )
        self.router._boot_ep_ids = self._boot_ep_ids

    @torch.no_grad()
    def forward_act_v21(
        self,
        v21_batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        value_head: str = "rl",
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        beta = float(self.teacher_prob)
        if beta >= 1.0 - 1e-6:
            lp, vw, vm, _ = self.router.forward_act_v21(v21_batch, need_value=need_value)
            return lp, vw, vm
        if beta <= 1e-6:
            if need_value and "priv_slab" in v21_batch:
                out = self.student.forward_joint_pqv(v21_batch, pack_len=pack_len, value_head=value_head)
                return out["logp"].float(), out["v_win"].float(), out["v_mgn"].float()
            out = self.student.forward_policy_only(v21_batch, pack_len=pack_len)
            return out["logp"].float(), None, None

        assert self._step_ep_ids is not None
        h_mix = hash_episode_bucket(self._step_ep_ids, mod=10000, salt=0xD466)
        thr = int(round(beta * 10000.0))
        t_mask = h_mix < thr
        s_mask = ~t_mask
        t_sel = t_mask.nonzero(as_tuple=True)[0]
        s_sel = s_mask.nonzero(as_tuple=True)[0]
        b = int(t_mask.shape[0])
        if t_sel.numel() == b:
            lp, vw, vm, _ = self.router.forward_act_v21(v21_batch, need_value=need_value)
            return lp, vw, vm
        if s_sel.numel() == b:
            out = self.student.forward_joint_pqv(v21_batch, pack_len=pack_len, value_head=value_head)
            return out["logp"].float(), (out["v_win"].float() if need_value else None), (out["v_mgn"].float() if need_value else None)

        m = int(v21_batch["opt_slab"]["owner"].shape[0])
        out_lp = torch.empty((m,), dtype=torch.float32, device=self.router.device)
        out_vw = torch.empty((b,), dtype=torch.float32, device=self.router.device) if need_value else None
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.router.device) if need_value else None

        sub_t, om_t = _slice_v21_ragged_batch(v21_batch, t_sel, t_mask)
        assert om_t is not None
        lp_t, vw_t, vm_t, _ = self.router.forward_act_v21(
            sub_t, ep_ids=self._step_ep_ids.index_select(0, t_sel), need_value=need_value
        )
        out_lp[om_t] = lp_t
        if need_value and out_vw is not None and out_vm is not None:
            assert vw_t is not None and vm_t is not None
            out_vw.index_copy_(0, t_sel, vw_t)
            out_vm.index_copy_(0, t_sel, vm_t)

        sub_s, om_s = _slice_v21_ragged_batch(v21_batch, s_sel, s_mask)
        assert om_s is not None
        out_s = self.student.forward_joint_pqv(sub_s, pack_len=pack_len, value_head=value_head)
        out_lp[om_s] = out_s["logp"].float()
        if need_value and out_vw is not None and out_vm is not None:
            out_vw.index_copy_(0, s_sel, out_s["v_win"].float())
            out_vm.index_copy_(0, s_sel, out_s["v_mgn"].float())
        return out_lp, out_vw, out_vm

    @torch.no_grad()
    def forward_value_v21(
        self,
        v21_batch: dict[str, Any],
        *,
        pack_len: int | None = None,
        value_head: str = "rl",
    ) -> dict[str, torch.Tensor]:
        beta = float(self.teacher_prob)
        b = int(v21_batch["fp16_slab"].shape[0])
        boot_ep = self._boot_ep_ids
        self._boot_ep_ids = None
        self.router._boot_ep_ids = None
        eff_ep = boot_ep if (boot_ep is not None and int(boot_ep.shape[0]) == b) else None
        if beta >= 1.0 - 1e-6:
            return self.router.forward_value_v21(v21_batch, ep_ids=eff_ep)
        if beta <= 1e-6 or eff_ep is None:
            return self.student.forward_value_only(v21_batch, pack_len=pack_len, value_head=value_head)

        h_mix = hash_episode_bucket(eff_ep, mod=10000, salt=0xD466)
        thr = int(round(beta * 10000.0))
        t_mask = h_mix < thr
        s_mask = ~t_mask
        t_sel = t_mask.nonzero(as_tuple=True)[0]
        s_sel = s_mask.nonzero(as_tuple=True)[0]
        if t_sel.numel() == b:
            return self.router.forward_value_v21(v21_batch, ep_ids=eff_ep)
        if s_sel.numel() == b:
            return self.student.forward_value_only(v21_batch, pack_len=pack_len, value_head=value_head)

        out_vw = torch.empty((b,), dtype=torch.float32, device=self.router.device)
        out_vm = torch.empty((b,), dtype=torch.float32, device=self.router.device)
        sub_t, _ = _slice_v21_ragged_batch(v21_batch, t_sel, t_mask)
        vt = self.router.forward_value_v21(sub_t, ep_ids=eff_ep.index_select(0, t_sel))
        out_vw.index_copy_(0, t_sel, vt["v_win"])
        out_vm.index_copy_(0, t_sel, vt["v_mgn"])
        sub_s, _ = _slice_v21_ragged_batch(v21_batch, s_sel, s_mask)
        vs = self.student.forward_value_only(sub_s, pack_len=pack_len, value_head=value_head)
        out_vw.index_copy_(0, s_sel, vs["v_win"].float())
        out_vm.index_copy_(0, s_sel, vs["v_mgn"].float())
        return {"v_win": out_vw, "v_mgn": out_vm}


def distill_update_arkos22(
    student: Any,
    router: MultiTeacherV21Router,
    optimizer: torch.optim.Optimizer,
    rollout_buf: V21GpuRolloutBuffer,
    rng: np.random.Generator,
    *,
    minibatch_size: int = 4096,
    max_grad_norm: float = 1.5,
    use_bf16: bool = True,
    alpha_rkl: float = 0.35,
    kd_pol_coef: float = 1.0,
    kd_val_coef: float = 0.50,
    kd_mgn_coef: float = 0.25,
    ret_val_blend: float = 0.50,
    aux_coef: float = 0.02,
    inc_aux_coef: float = 0.05,
    logit_z_coef: float = 0.0015,
    intra_logit_z_weight: float = 0.05,
    build_ent_scale: float = 0.15,
    decouple_uow_ent: bool = True,
    teacher_temp: float = 1.0,
) -> dict[str, float]:
    """1 epoch of multi-teacher balanced FKL+RKL online DAgger distillation onto native `Arkos22ESNet`."""
    student.train()
    n_tot = int(rollout_buf.cur_steps)
    dev = rollout_buf.device
    is_cuda = dev.type == "cuda"
    t0 = time.perf_counter()

    ep_arr = np.asarray(rollout_buf.episode_id_cpu[:n_tot], dtype=np.uint64).view(np.int64)
    ep_ids_all_gpu = torch.from_numpy(ep_arr.copy()).to(dev, non_blocking=is_cuda)

    perm = rng.permutation(n_tot)
    chunks = [perm[i : i + int(minibatch_size)] for i in range(0, n_tot, int(minibatch_size))]
    mb_meta = rollout_buf.prepare_epoch_minibatches(chunks)

    acc = torch.zeros(16, dtype=torch.float32, device=dev)
    max_raw_logit_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    n_steps = 0
    nan_skips = 0
    all_params = [p for p in student.parameters() if p.requires_grad]

    for b0, b1, m0, m1, mb_pk in mb_meta:
        batch, targets, mb_pk = rollout_buf.gather_prepared_minibatch(b0, b1, m0, m1, mb_pk)
        b_sz = int(b1 - b0)
        ep_mb = ep_ids_all_gpu.index_select(0, rollout_buf._ep_idx_gpu[b0:b1])

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            t_logp, t_vwin, t_vmgn, _tid = router.forward_act_v21(batch, ep_ids=ep_mb, need_value=True)
            assert t_vwin is not None and t_vmgn is not None
            if abs(float(teacher_temp) - 1.0) > 1e-6:
                owner_l = batch["owner"].long()
                scaled = t_logp.float() / float(teacher_temp)
                rmax = torch.full((b_sz,), -1e9, dtype=torch.float32, device=dev)
                rmax.scatter_reduce_(0, owner_l, scaled, reduce="amax", include_self=True)
                ex = (scaled - rmax.index_select(0, owner_l)).exp()
                rsum = torch.zeros((b_sz,), dtype=torch.float32, device=dev)
                rsum.index_add_(0, owner_l, ex)
                t_logp = (scaled - rmax.index_select(0, owner_l)) - rsum.clamp_min(1e-12).log().index_select(0, owner_l)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            out = student.forward_joint_pqv(batch, pack_len=mb_pk, value_head="rl")

        s_logp = out["logp"].float()
        owner = out["owner"].long()
        loss_kd_pol, loss_fkl, loss_rkl = compute_balanced_kl_div(
            t_logp.detach(), s_logp, owner, b_sz, alpha_rkl=float(alpha_rkl)
        )

        td_v = targets["td_valid"].float()
        t_vw_f = t_vwin.detach().float()
        t_vm_f = t_vmgn.detach().float()
        r_vw_f = targets["ret_win"].float()
        r_vm_f = targets["ret_mgn"].float()

        v_kd, m_kd = student.hl_gauss_loss(out["val_logits"], t_vw_f, out["mgn_logits"], t_vm_f)
        v_mc, m_mc = student.hl_gauss_loss(out["val_logits"], r_vw_f, out["mgn_logits"], r_vm_f, mask=td_v)
        loss_v = (1.0 - float(ret_val_blend)) * v_kd + float(ret_val_blend) * v_mc
        loss_m = (1.0 - float(ret_val_blend)) * m_kd + float(ret_val_blend) * m_mc

        total_loss = float(kd_pol_coef) * loss_kd_pol + float(kd_val_coef) * loss_v + float(kd_mgn_coef) * loss_m

        loss_aux = torch.zeros((), dtype=torch.float32, device=dev)
        if float(aux_coef) > 0.0 and "aux_valid" in targets and out.get("aux_binary") is not None:
            am = targets["aux_valid"].float()
            abin = F.binary_cross_entropy_with_logits(
                out["aux_binary"].float(), targets["aux_binary"].float(), reduction="none"
            ).mean(dim=1)
            loss_aux = (abin * am).sum() / am.sum().clamp_min(1.0)
            total_loss = total_loss + float(aux_coef) * loss_aux

        loss_inc = torch.zeros((), dtype=torch.float32, device=dev)
        if float(inc_aux_coef) > 0.0 and "inc_aux_targets" in targets and out.get("aux_inc_world") is not None:
            loss_inc, _, _ = _per_group_inc_aux_loss(
                out["aux_inc_world"].float(), targets["inc_aux_targets"], targets["inc_aux_weights"]
            )
            total_loss = total_loss + float(inc_aux_coef) * loss_inc

        ent_row, loss_z, lz_mean = compute_arkos22_policy_metrics(
            s_logp,
            out["raw_logits"],
            owner,
            batch["counts"],
            b_sz,
            batch=batch,
            model=student,
            state=out.get("state"),
            build_ent_scale=float(build_ent_scale),
            decouple_build_cat=True,
            intra_logit_z_weight=float(intra_logit_z_weight),
            decouple_uow_ent=bool(decouple_uow_ent),
        )
        if float(logit_z_coef) > 0.0:
            total_loss = total_loss + float(logit_z_coef) * loss_z

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(all_params, float(max_grad_norm))
        fin = torch.isfinite(total_loss.detach() + gn.detach().float())
        if not bool(fin.item()):
            nan_skips += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        n_steps += 1

        with torch.no_grad():
            s_vw = out["v_win"].detach().float()
            s_vm = out["v_mgn"].detach().float()
            top1 = compute_top1_agreement(t_logp, s_logp, owner, batch["counts"])
            ev_v = 1.0 - (s_vw - t_vw_f).pow(2).mean() / t_vw_f.var(unbiased=False).clamp_min(1e-6)
            ev_m = 1.0 - (s_vm - t_vm_f).pow(2).mean() / t_vm_f.var(unbiased=False).clamp_min(1e-6)
            val_sat = (s_vw.abs() >= 0.80).float().mean()
            t_p = t_logp.float().exp()
            t_ent = -(torch.where(t_p > 1e-12, t_p * t_logp.float(), torch.zeros_like(t_p))).sum() / float(b_sz)
            s_ent = ent_row.detach().mean()
            acc[0] += loss_kd_pol.detach()
            acc[1] += loss_fkl.detach()
            acc[2] += loss_rkl.detach()
            acc[3] += loss_v.detach()
            acc[4] += loss_m.detach()
            acc[5] += loss_aux.detach()
            acc[6] += loss_inc.detach()
            acc[7] += lz_mean.detach()
            acc[8] += total_loss.detach()
            acc[9] += gn.detach().float()
            acc[10] += top1
            acc[11] += ev_v
            acc[12] += ev_m
            acc[13] += t_ent
            acc[14] += s_ent
            acc[15] += val_sat
            rl_t = out.get("raw_logits")
            if rl_t is not None and rl_t.numel() > 0:
                max_raw_logit_gpu = torch.maximum(max_raw_logit_gpu, rl_t.detach().float().abs().max())

    inv = 1.0 / max(1, n_steps)
    vals = (acc * inv).cpu().tolist()
    max_rl_val = float(max_raw_logit_gpu.item())
    return {
        "kd_kl": vals[0],
        "kd_fkl": vals[1],
        "kd_rkl": vals[2],
        "loss_v": vals[3],
        "loss_m": vals[4],
        "loss_aux": vals[5],
        "loss_inc": vals[6],
        "logit_z": vals[7],
        "total_loss": vals[8],
        "grad_norm": vals[9],
        "top1_agree": vals[10],
        "ev_win_kd": vals[11],
        "ev_mgn_kd": vals[12],
        "t_ent": vals[13],
        "s_ent": vals[14],
        "val_sat": vals[15],
        "max_raw_logit": max_rl_val,
        "nan_skips": float(nan_skips),
        "train_s": time.perf_counter() - t0,
    }


def _load_any_frozen_teacher(path: str | Path, device: torch.device) -> Any:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if str(raw.get("arch", "")) == "arkos22_es" or "v_rl_win_head.net.0.weight" in raw.get("model", {}):
        net, _ = load_arkos22_train_ckpt(path, device, use_ema=True)
    else:
        net, _ = load_ppo_checkpoint(path, device, use_ema=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def init_arkos22_dagger_student_and_opt(
    *,
    arch_preset: str,
    val_enc_grad_scale: float,
    ema_decay: float,
    lr_max: float,
    weight_decay: float,
    fused_adam: bool,
    device: torch.device,
    resume_path: str | Path = "",
) -> tuple[Any, ModelEMA, torch.optim.Optimizer, bool, int, int]:
    """Build or resume `Arkos22ESNet` student + EMA BEFORE constructing AdamW optimizer.

    Ensures `--resume` binds AdamW directly to the resumed `student.parameters()` (never an
    orphaned fresh model) and restores optimizer state cleanly onto those live parameters.
    """
    raw: dict[str, Any] | None = None
    total_dec = 0
    upd_idx = 0
    if str(resume_path).strip():
        student, meta, raw = load_arkos22_train_ckpt(str(resume_path).strip(), device, use_ema=False, return_raw=True)
        student.cfg.val_enc_grad_scale = float(val_enc_grad_scale)
        ema = ModelEMA(student, decay=float(ema_decay))
        ema_sd = raw.get("ema_model") if raw.get("ema_model") is not None else raw.get("ema")
        if ema_sd is not None:
            ema.ema.load_state_dict(ema_sd, strict=True)
            ema.updates = int(raw.get("ema_updates", 0))
        total_dec = int(meta.get("total_decisions", 0))
        upd_idx = int(meta.get("update", 0))
    else:
        student = build_arkos22_es_model(
            arch_preset,
            val_enc_grad_scale=float(val_enc_grad_scale),
            strict_v21_inputs=True,
        ).to(device)
        ema = ModelEMA(student, decay=float(ema_decay))

    optimizer, use_fused = build_arkos22_ppo_optimizer(
        student,
        lr=float(lr_max),
        val_lr_mult=1.0,
        weight_decay=float(weight_decay),
        fused_adam=bool(fused_adam),
        device=device,
    )
    if raw is not None and "optimizer" in raw:
        try:
            optimizer.load_state_dict(raw["optimizer"])
            for pg in optimizer.param_groups:
                pg["fused"] = bool(use_fused)
        except ValueError:
            pass
    return student, ema, optimizer, use_fused, total_dec, upd_idx


def build_arkos22_dagger_shared_opp_pool(
    teachers: list[Any],
    teacher_paths: list[str],
    teacher_weights: list[float],
    *,
    pool_fraction: float,
    device: torch.device,
    use_bf16: bool,
    want_opp_cg: bool,
    allow_rocm_cg: bool,
) -> tuple[Any | None, list[tuple[int, float]]]:
    """Register already-loaded frozen `teachers` directly into `ThreeGenOpponentPool` (ZERO duplicate VRAM!)."""
    pf = float(pool_fraction)
    if pf <= 0.0:
        return None, []
    opp_pool = build_three_gen_opp_pool(
        device,
        bf16=use_bf16,
        fast_inference=True,
        use_cuda_graph=want_opp_cg,
        allow_rocm=allow_rocm_cg,
    )
    opp_groups: list[tuple[int, float]] = []
    for idx_t, (t_net, tp, tw) in enumerate(zip(teachers, teacher_paths, teacher_weights), start=1):
        opp_pool.register_model(
            idx_t,
            t_net,
            name=Path(tp).stem,
            ckpt_path=str(tp),
        )
        opp_groups.append((idx_t, pf * float(tw)))
    return opp_pool, opp_groups


def run_arkos22_dagger_main(
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    run_dir: Path,
) -> None:
    """Multi-Teacher Balanced FKL+RKL Online DAgger Pre-Warm for fresh `Arkos22ESNet` (`enc_v21`)."""
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))

    if args.teacher_ckpts.strip():
        t_paths = [p.strip() for p in args.teacher_ckpts.split(",") if p.strip()]
    else:
        t_paths = [p.strip() for p in (args.t_main, args.t_bu) if p and p.strip()]
    if not t_paths:
        raise ValueError("--arch arkos22_es requires --teacher-ckpts (or --t-main/--t-bu)!")

    if args.teacher_weights.strip():
        t_weights = [float(x.strip()) for x in args.teacher_weights.split(",") if x.strip()]
        if len(t_weights) != len(t_paths):
            raise ValueError(f"--teacher-weights len {len(t_weights)} != --teacher-ckpts len {len(t_paths)}")
    else:
        t_weights = [1.0 / float(len(t_paths))] * len(t_paths)

    teachers = [_load_any_frozen_teacher(p, device) for p in t_paths]
    router = MultiTeacherV21Router(teachers, t_weights, device)

    student, ema, optimizer, use_fused, total_dec, upd_idx = init_arkos22_dagger_student_and_opt(
        arch_preset=str(args.arch_preset),
        val_enc_grad_scale=float(args.val_enc_grad_scale),
        ema_decay=float(args.ema_decay),
        lr_max=float(args.lr_max),
        weight_decay=float(args.weight_decay),
        fused_adam=bool(args.fused_adam),
        device=device,
        resume_path=str(args.resume),
    )

    is_rocm_dev = bool(getattr(torch.version, "hip", None))
    rcg_mode = str(getattr(args, "rollout_cuda_graph", "auto") or "auto").strip().lower()
    want_opp_cg = (device.type == "cuda") and (
        rcg_mode == "on" or (rcg_mode == "auto" and not is_rocm_dev)
    )
    allow_rocm_cg = bool(rcg_mode == "on" and is_rocm_dev)

    opp_pool, opp_groups = build_arkos22_dagger_shared_opp_pool(
        teachers,
        t_paths,
        router.weights,
        pool_fraction=float(args.pool_fraction),
        device=device,
        use_bf16=use_bf16,
        want_opp_cg=want_opp_cg,
        allow_rocm_cg=allow_rocm_cg,
    )

    maps_25 = list(ORACLE_MAP_NAMES_25)
    collector = PipelinedV21PpoCollector(
        envs_per_pool=int(args.envs_per_pool),
        base_seed=int(args.seed),
        num_threads=int(args.threads),
        privileged=True,
        pool_fraction=float(args.pool_fraction),
        max_decisions=2500,
        device=device,
        init_pool_active=(float(args.pool_fraction) > 0.0),
        num_pools=int(args.num_pools),
        map_pool=maps_25,
        map_weights=[],
        asym_selfplay_prob=0.10,
        asym_excluded_maps=["map0", "plana"],
        pack_len_align=16,
        collect_inc_aux=True,
        async_overlap=(not bool(getattr(args, "no_async_overlap", False))),
    )
    if opp_pool is not None:
        collector.sync_opp_pool(opp_pool)
        collector.set_group_fractions(opp_groups, immediate=True)

    max_steps = int(args.num_pools) * int(args.envs_per_pool) * int(args.horizon) + 256
    rollout_buf = V21GpuRolloutBuffer(
        max_steps=max_steps,
        device=device,
        privileged=True,
        pack_len_align=16,
        collect_inc_aux=True,
    )

    milestones = sorted(float(x) for x in args.save_milestones_m.split(",") if x.strip())
    saved_ms: set[float] = {m for m in milestones if total_dec >= m * 1e6}
    target_dec = int(round(float(args.total_m) * 1e6))
    stage1a_dec = float(args.stage1a_m) * 1e6
    pure_dec = float(args.dagger_pure_m) * 1e6
    actor = MultiTeacherV21DAggerActor(student, router, teacher_prob=1.0)

    if int(args.stagger_rounds) > 0 and int(args.stagger_horizon) > 0:
        stag_s = collector.stagger_envs(
            actor,
            opp_pool,
            rounds=int(args.stagger_rounds),
            horizon=int(args.stagger_horizon),
            use_bf16=use_bf16,
        )
        _ = collector.drain_audits()
        print(f"[A22 DAGGER STAGGER] R={args.stagger_rounds}x{args.stagger_horizon} ({stag_s:.2f}s)", flush=True)

    n_params = sum(p.numel() for p in student.parameters())
    print(
        f"[A22 DAGGER INIT] preset={_infer_arkos22_preset_name(student.cfg)} ({n_params/1e6:.2f}M) | "
        f"teachers={len(teachers)} weights={[round(w,3) for w in router.weights]} alpha_rkl={args.alpha_rkl:.2f} | "
        f"Stage1a 0->{args.stage1a_m:.0f}M -> Mix -> Pure {args.dagger_pure_m:.0f}->{args.total_m:.0f}M | "
        f"fused={use_fused}",
        flush=True,
    )

    metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    t_start = time.perf_counter()
    dec_start = total_dec
    audits_accum: list[dict[str, Any]] = []
    delayed_patched_accum = 0
    delayed_ignored_accum = 0
    try:
        while total_dec < target_dec:
            if total_dec < stage1a_dec:
                phase = "1a"
                beta = 1.0
            elif total_dec < pure_dec:
                phase = "1b-mix"
                frac = (total_dec - stage1a_dec) / max(1.0, pure_dec - stage1a_dec)
                beta = 0.50 * (1.0 - frac)
            else:
                phase = "1b-stu"
                beta = 0.0
            actor.teacher_prob = beta

            cur_lr = cosine_lr(
                float(total_dec),
                float(target_dec),
                float(args.lr_max),
                float(args.lr_min),
                int(args.lr_warmup_updates),
                upd_idx,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            t_u0 = time.perf_counter()
            r_stats = collector.collect_rollout(
                rollout_buf,
                actor,
                opp_pool,
                horizon=int(args.horizon),
                use_bf16=use_bf16,
                gamma=1.0,
                lam=0.95,
                turn_gae=True,
                margin_reward_coef=0.0,
                collect_aux=True,
                aux_boot_weight=(0.25 if total_dec >= 2_000_000 else 0.0),
                aux_target_net=ema.ema,
                collect_inc_aux=True,
                inc_aux_boot_weight=(0.25 if total_dec >= 5_000_000 else 0.0),
                inc_aux_target_net=ema.ema,
                value_head="rl",
            )
            audits_accum.extend(collector.drain_audits())
            delayed_patched_accum += int(r_stats.get("delayed_patched", 0))
            delayed_ignored_accum += int(r_stats.get("delayed_ignored", 0))
            u_stats = distill_update_arkos22(
                student,
                router,
                optimizer,
                rollout_buf,
                rng,
                minibatch_size=int(args.minibatch_size),
                max_grad_norm=float(args.max_grad_norm),
                use_bf16=use_bf16,
                alpha_rkl=float(args.alpha_rkl),
                kd_pol_coef=float(args.kd_pol_coef),
                kd_val_coef=float(args.kd_val_coef),
                kd_mgn_coef=float(args.kd_mgn_coef),
                ret_val_blend=float(args.ret_val_blend),
                aux_coef=float(args.aux_coef),
                inc_aux_coef=float(args.inc_aux_coef),
                logit_z_coef=float(args.logit_z_coef),
                intra_logit_z_weight=float(args.intra_logit_z_weight),
                teacher_temp=float(args.teacher_temp),
            )
            ema.update(student)

            n_step = int(rollout_buf.cur_steps)
            total_dec += n_step
            upd_idx += 1
            u_dt = time.perf_counter() - t_u0
            e2e_s = (total_dec - dec_start) / max(1e-6, time.perf_counter() - t_start)

            if upd_idx % int(args.log_every) == 0 or total_dec >= target_dec:
                aud = _summarize_audits(audits_accum)
                audits_accum.clear()
                opp_cg_hits, opp_cg_fb = read_opp_pool_graph_stats(opp_pool)
                rec = {
                    "update": upd_idx,
                    "decisions": total_dec,
                    "arch": "arkos22_es",
                    "arch_preset": _infer_arkos22_preset_name(student.cfg),
                    "phase": phase,
                    "beta": round(beta, 3),
                    "lr": cur_lr,
                    "async_overlap": int(collector.async_overlap),
                    "dec_s_upd": round(n_step / max(1e-6, u_dt), 1),
                    "dec_s_e2e": round(e2e_s, 1),
                    "rollout_s": round(float(r_stats.get("rollout_s", 0.0)), 3),
                    "train_s": round(float(u_stats["train_s"]), 3),
                    **{k: round(float(v), 5) for k, v in u_stats.items() if k != "train_s"},
                    "delayed_patched": int(delayed_patched_accum),
                    "delayed_ignored": int(delayed_ignored_accum),
                    "cg_fb": 0,
                    "opp_cg_hits": opp_cg_hits,
                    "opp_cg_fb": opp_cg_fb,
                    "audit": aud,
                }
                delayed_patched_accum = 0
                delayed_ignored_accum = 0
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                print(
                    f"[A22-DAGGER u={upd_idx:4d} dec={total_dec/1e6:6.2f}M {phase:6s} b={beta:.2f}] "
                    f"e2e={e2e_s:7,.0f}/s | kl={u_stats['kd_kl']:.4f} (f={u_stats['kd_fkl']:.4f} r={u_stats['kd_rkl']:.4f}) "
                    f"top1={u_stats['top1_agree']*100:5.1f}% s_ent={u_stats['s_ent']:.3f}/{u_stats['t_ent']:.3f} "
                    f"evV={u_stats['ev_win_kd']:+.3f} gn={u_stats['grad_norm']:.2f} "
                    f"maxL={u_stats.get('max_raw_logit', 0.0):.2f} "
                    f"dt={rec['delayed_patched']}/{rec['delayed_ignored']} "
                    f"opp_cg={opp_cg_hits}/{opp_cg_fb}",
                    flush=True,
                )

            meta_save = {
                "total_decisions": total_dec,
                "update": upd_idx,
                "stage": "distill_arkos22_es",
                "arch_preset": _infer_arkos22_preset_name(student.cfg),
                "alpha_rkl": float(args.alpha_rkl),
                "teacher_ckpts": t_paths,
                "teacher_weights": router.weights,
            }
            for ms in milestones:
                if ms not in saved_ms and total_dec >= ms * 1e6:
                    saved_ms.add(ms)
                    save_arkos22_train_ckpt(run_dir / f"ema_{int(round(ms))}M.pt", student, ema=ema, optimizer=None, meta=meta_save)
                    save_arkos22_train_ckpt(run_dir / "latest.pt", student, ema=ema, optimizer=optimizer, meta=meta_save)

        meta_fin = {
            "total_decisions": total_dec,
            "update": upd_idx,
            "stage": "distill_arkos22_es_final",
            "arch_preset": _infer_arkos22_preset_name(student.cfg),
            "alpha_rkl": float(args.alpha_rkl),
            "teacher_ckpts": t_paths,
            "teacher_weights": router.weights,
        }
        save_arkos22_train_ckpt(run_dir / "distill_ema.pt", student, ema=ema, optimizer=None, meta=meta_fin)
        save_arkos22_train_ckpt(run_dir / "latest.pt", student, ema=ema, optimizer=optimizer, meta=meta_fin)
        print(f"[A22-DAGGER DONE] Saved {run_dir / 'distill_ema.pt'} @ {total_dec/1e6:.2f}M", flush=True)
    finally:
        metrics_f.close()
        collector.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 2.1 / 2.2 Online DAgger Distillation (M6-Pro & Arkos 2.2-ES).")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--arch", type=str, default="m6_pro", choices=["m6_pro", "arkos22_es"], help="Student architecture ('m6_pro' legacy v18/v19 or 'arkos22_es' native enc_v21)")
    ap.add_argument("--arch-preset", type=str, default="wide_trunk", choices=list(ARKOS22_ARCH_PRESETS.keys()), help="Arkos 2.2-ES preset when --arch arkos22_es")
    ap.add_argument("--teacher-ckpts", type=str, default="", help="Comma-separated frozen teacher checkpoints for --arch arkos22_es (e.g. '2.0-5.5B,T_bu_20m,4.5B')")
    ap.add_argument("--teacher-weights", type=str, default="0.75,0.15,0.10", help="Comma-separated episode routing weights matching --teacher-ckpts")
    ap.add_argument("--alpha-rkl", type=float, default=0.35, help="Balanced Reverse-KL weight in (1-alpha)*FKL + alpha*RKL for --arch arkos22_es (0.35 preserves ent~0.41)")
    ap.add_argument("--val-enc-grad-scale", type=float, default=0.08, help="Critic->shared-encoder grad scale for --arch arkos22_es")
    ap.add_argument("--t-main", type=str, default="", help="Unbanned Arkos 2.0 4.5B champion checkpoint (required for legacy --arch m6_pro)")
    ap.add_argument("--t-bu", type=str, default="", help="Modern Build-II grandmaster T_bu_20m (ban=sponsors; required for legacy --arch m6_pro)")
    ap.add_argument("--opp-19", type=str, default="", help="Optional 1.9-600M sparring opponent checkpoint")
    ap.add_argument("--ce-lite", action="store_true", default=False, help="Enable 1-layer 192d CrossEntityV2 on M6-Pro (~33.8M)")
    ap.add_argument(
        "--use-option-film",
        action="store_true",
        default=False,
        help="Opt-in OptionFiLM on M6-Pro (default False; avoids forcing OptionFiLM unless explicitly enabled)",
    )
    ap.add_argument(
        "--routing-mode",
        type=str,
        choices=ROUTING_MODES,
        default="deterministic_map",
        help=(
            "25-map teacher routing mode: 'deterministic_map' (default, conflict-free single teacher per map) "
            "or 'random_hash' (legacy 60/45/25%% per-episode mixing; WARNING: induces forward-KL mode averaging)"
        ),
    )
    ap.add_argument("--seed", type=int, default=20269500)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--fused-adam", action="store_true", default=False, help="Use CUDA fused AdamW (NVIDIA only; auto-off on ROCm)")
    ap.add_argument("--compile-student", action="store_true", default=False, help="In-place torch.compile(dynamic=True) on student submodules")
    ap.add_argument("--num-pools", type=int, default=2)
    ap.add_argument("--envs-per-pool", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--pool-fraction", type=float, default=0.25, help="Fraction of envs vs {T_MAIN, T_BU[, 1.9]} opponents")
    ap.add_argument("--stage1a-m", type=float, default=35.0, help="M decisions for Stage 1a pure Teacher rollout")
    ap.add_argument("--dagger-pure-m", type=float, default=55.0, help="M decisions where beta hits 0.0 (100 pct Student)")
    ap.add_argument("--total-m", type=float, default=80.0, help="Total M decisions for Stage 1a + Stage 1b")
    ap.add_argument("--lr-max", type=float, default=3.0e-4)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--lr-warmup-updates", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--kd-pol-coef", type=float, default=1.0)
    ap.add_argument("--kd-val-coef", type=float, default=0.50)
    ap.add_argument("--kd-mgn-coef", type=float, default=0.25)
    ap.add_argument("--ret-val-blend", type=float, default=0.50)
    ap.add_argument("--logit-z-coef", type=float, default=0.0015)
    ap.add_argument("--intra-logit-z-weight", type=float, default=0.05)
    ap.add_argument("--aux-coef", type=float, default=0.02)
    ap.add_argument("--inc-aux-coef", type=float, default=0.05)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--save-milestones-m", type=str, default="35,60,80")
    ap.add_argument("--stagger-rounds", type=int, default=16)
    ap.add_argument("--stagger-horizon", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--rollout-cuda-graph", type=str, default="auto", choices=["auto", "on", "off"], help="Opponent CUDA/HIP Graph mode for --arch arkos22_es")
    ap.add_argument("--no-async-overlap", action="store_true", default=False, help="Disable 2-pool async Rust/GPU ping-pong overlap for --arch arkos22_es")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    _d_span = max(1, int(args.num_pools) * int(args.envs_per_pool))
    _d_lo, _d_hi = int(args.seed), int(args.seed) + _d_span - 1
    for _flo, _fhi in ((20261200, 20261299), (20262000, 20264499)):
        if max(_d_lo, _flo) <= min(_d_hi, _fhi):
            raise ValueError(
                f"--seed={args.seed} (span={_d_span}, [{_d_lo}..{_d_hi}]) overlaps SACRED HOLDOUT range "
                f"[{_flo}..{_fhi}]! Refusing contaminated distill run."
            )

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))

    if args.arch == "arkos22_es":
        def _run_a22_dagger() -> None:
            run_arkos22_dagger_main(args, device, use_bf16, run_dir)

        if args.no_gpu_lock or device.type != "cuda":
            _run_a22_dagger()
        else:
            with gpu_heavy_lock(f"distill_21 arkos22_es -> {run_dir.name}", vram_est_gb=8.0):
                _run_a22_dagger()
        return

    if not args.t_main.strip() or not args.t_bu.strip():
        raise ValueError("Legacy --arch m6_pro requires both --t-main and --t-bu!")

    def _run() -> None:
        # 1. Load frozen dual grandmasters (+ optional 1.9-600M sparring opponent)
        t_main_net, _ = load_ppo_checkpoint(args.t_main, device, use_ema=True)
        t_bu_net, _ = load_ppo_checkpoint(args.t_bu, device, use_ema=True)
        opp19_net = None
        if args.opp_19.strip():
            opp19_net, _ = load_ppo_checkpoint(args.opp_19.strip(), device, use_ema=True)

        # P0 Startup Assertions (strict mask + architecture integrity!)
        assert t_main_net.ban_upgrade_word_id == -1 and t_main_net.ban_upgrade_card == "", (
            f"T_MAIN must be unbanned, got ban={t_main_net.ban_upgrade_card!r} (wid={t_main_net.ban_upgrade_word_id})"
        )
        assert t_bu_net.ban_upgrade_card == "sponsors" and t_bu_net.ban_upgrade_word_id >= 0, (
            f"T_BU must have ban_upgrade_card='sponsors', got {t_bu_net.ban_upgrade_card!r} (wid={t_bu_net.ban_upgrade_word_id})"
        )
        if opp19_net is not None:
            assert opp19_net.ban_upgrade_word_id == -1, f"opp19 must be unbanned, got {opp19_net.ban_upgrade_card!r}"

        for n in (t_main_net, t_bu_net, *([opp19_net] if opp19_net is not None else [])):
            n.eval()
            for p in n.parameters():
                p.requires_grad_(False)

        if args.routing_mode == "random_hash":
            warn_msg = (
                "[B3 WARNING] --routing-mode=random_hash mixes conflicting teachers (T_MAIN vs T_BU) via "
                "unobservable hash(episode_id) on all 25 maps, forcing forward-KL linear mode averaging "
                "(p_bu * pi_BU + (1 - p_bu) * pi_MAIN) and degraded T=1.0 stochastic rollouts. "
                "Prefer the default --routing-mode=deterministic_map for production runs!"
            )
            warnings.warn(warn_msg, UserWarning, stacklevel=1)
            print(warn_msg, flush=True)

        router = DualTeacherRouter(
            t_main_net,
            t_bu_net,
            device,
            dynamic_branch=False,
            routing_mode=str(args.routing_mode),
        )
        opp_dispatch: dict[int, FastArkNovaPPONet] = {1: t_main_net, 2: t_bu_net}
        if opp19_net is not None:
            opp_dispatch[3] = opp19_net

        # 2. Build or resume multi-map `M6-Pro` student (fixed_board_id=None, native 51-bin HL-Gauss)
        student = build_m6_pro(
            ce_lite=bool(args.ce_lite),
            use_option_film=bool(args.use_option_film),
        ).to(device)
        n_params = sum(p.numel() for p in student.parameters())
        assert student.fixed_board_id is None, (
            f"Multi-map student MUST have fixed_board_id=None, got {student.fixed_board_id!r}"
        )
        assert student.cfg.get("fixed_board_id") is None, (
            f"Multi-map student cfg['fixed_board_id'] must be None, got {student.cfg.get('fixed_board_id')!r}"
        )
        assert student.use_option_film == bool(args.use_option_film), (
            f"OptionFiLM mismatch: model={student.use_option_film} vs flag={args.use_option_film}"
        )
        assert student.ban_upgrade_word_id == -1 and student.ban_upgrade_card == "", "Student MUST be unbanned!"
        assert student.value_head == "hl_gauss", f"Student must use hl_gauss, got {student.value_head!r}"
        assert abs(float(student.val_enc_grad_scale) - 0.10) < 1e-6, f"Unexpected val_enc_grad_scale={student.val_enc_grad_scale}"
        assert 32_500_000 <= n_params <= 35_000_000, f"Unexpected M6-Pro param count: {n_params:,}"

        print(
            f"[P0 VERIFIED] Student=M6-Pro{'+CE-V2-Lite' if args.ce_lite else ''} ({n_params/1e6:.2f}M, "
            f"fixed_bid={student.fixed_board_id}, opt_film={'on' if student.use_option_film else 'off'}, "
            f"HL-Gauss 51-bin, gs={student.val_enc_grad_scale:.2f}, ban=none) | "
            f"routing={args.routing_mode} | "
            f"T_MAIN(ban=none) | T_BU(ban={t_bu_net.ban_upgrade_card},wid={t_bu_net.ban_upgrade_word_id}) | "
            f"opp19={'on' if opp19_net is not None else 'off'}",
            flush=True,
        )

        ema = ModelEMA(student, decay=float(args.ema_decay))
        optimizer, use_fused = build_ppo_optimizer(
            student,
            lr=float(args.lr_max),
            val_lr_mult=1.0,
            weight_decay=float(args.weight_decay),
            fused_adam=bool(args.fused_adam),
            device=device,
            train_obs_value=False,
            train_inc_aux_pol=False,
        )

        total_dec = 0
        upd_idx = 0
        if args.resume:
            raw = torch.load(args.resume, map_location="cpu", weights_only=False)
            student.load_state_dict(raw["model"], strict=True)
            if "ema" in raw:
                ema.ema.load_state_dict(raw["ema"], strict=True)
                ema.updates = int(raw.get("ema_updates", 0))
            if "optimizer" in raw:
                optimizer.load_state_dict(raw["optimizer"])
                for pg in optimizer.param_groups:
                    pg["fused"] = bool(use_fused)
            assert student.fixed_board_id is None, (
                f"Resumed multi-map student MUST have fixed_board_id=None, got {student.fixed_board_id!r}"
            )
            meta = raw.get("meta", {})
            total_dec = int(meta.get("total_decisions", 0))
            upd_idx = int(meta.get("update", 0))
            print(f"[DISTILL21 RESUME] {args.resume} @ {total_dec/1e6:.2f}M (u={upd_idx})", flush=True)

        # Compile AFTER ModelEMA + optimizer restore so ema.ema stays uncompiled and state_dict has zero `_orig_mod` keys!
        if args.compile_student and device.type == "cuda":
            _compile_net_submodules(
                student,
                compile_set_blocks=True,
                compile_hex_gnn=True,
                compile_cross_entity=bool(student.use_cross_entity),
                compile_trunks=True,
                compile_score_opts=True,
                include_value_trunk=True,
            )
            print("[DISTILL21] Compiled student submodules (dynamic=True)", flush=True)

        # 3. Build 2-pool overlapped Rust PpoVecEnv (strictly uniform 25maps!)
        maps_25 = list(ORACLE_MAP_NAMES_25)
        assert len(maps_25) == 25
        env = PipelinedPpoCollector(
            envs_per_pool=int(args.envs_per_pool),
            base_seed=int(args.seed),
            num_threads=int(args.threads),
            encoder_version=18,
            privileged=True,
            pool_fraction=float(args.pool_fraction),
            max_decisions=2500,
            device=device,
            init_pool_active=(float(args.pool_fraction) > 0.0),
            num_pools=int(args.num_pools),
            map_pool=maps_25,
            map_weights=[],
            asym_selfplay_prob=0.10,
            asym_excluded_maps=["map0", "plana"],
            pack_len_align=16,
            collect_inc_aux=True,
        )
        if float(args.pool_fraction) > 0.0:
            pf = float(args.pool_fraction)
            if opp19_net is not None:
                # 40% T_MAIN, 40% T_BU, 20% 1.9-600M within the opponent slot
                env.set_group_fractions([(1, pf * 0.40), (2, pf * 0.40), (3, pf * 0.20)], immediate=True)
            else:
                env.set_group_fractions([(1, pf * 0.50), (2, pf * 0.50)], immediate=True)

        max_steps = int(args.num_pools) * int(args.envs_per_pool) * int(args.horizon) + 256
        rollout_buf = GpuRolloutBuffer(
            max_steps=max_steps,
            device=device,
            encoder_version=18,
            privileged=True,
            pack_len_align=16,
            collect_inc_aux=True,
        )

        milestones = sorted(float(x) for x in args.save_milestones_m.split(",") if x.strip())
        saved_ms: set[float] = {m for m in milestones if total_dec >= m * 1e6}
        target_dec = int(round(float(args.total_m) * 1e6))
        stage1a_dec = float(args.stage1a_m) * 1e6
        pure_dec = float(args.dagger_pure_m) * 1e6
        actor = DualDAggerRolloutActor(student, router, teacher_prob=1.0)

        if int(args.stagger_rounds) > 0 and int(args.stagger_horizon) > 0:
            stag_s = env.stagger_envs(
                actor,
                opp_dispatch if float(args.pool_fraction) > 0.0 else None,
                rounds=int(args.stagger_rounds),
                horizon=int(args.stagger_horizon),
                use_bf16=use_bf16,
            )
            _ = env.drain_audits()  # discard warmup stagger audits so Rust RAM stays bounded and u=1 stats are clean
            print(
                f"[STAGGER INIT] R={args.stagger_rounds}x{args.stagger_horizon} ticks ({stag_s:.2f}s)",
                flush=True,
            )

        metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        t_start = time.perf_counter()
        dec_start = total_dec
        audits_accum: list[dict[str, Any]] = []

        print(
            f"[DISTILL21 INIT] M6-Pro{'+CE-Lite' if args.ce_lite else ''} ({n_params/1e6:.2f}M, "
            f"fixed_bid={student.fixed_board_id}, opt_film={'on' if student.use_option_film else 'off'}) | "
            f"25maps uniform ({args.routing_mode}) | "
            f"Stage1a 0->{args.stage1a_m:.0f}M (beta=1.0) -> Stage1b {args.stage1a_m:.0f}->{args.dagger_pure_m:.0f}M "
            f"(beta=0.5->0.0) -> PureStudent {args.dagger_pure_m:.0f}->{args.total_m:.0f}M | "
            f"E={args.num_pools}x{args.envs_per_pool} H={args.horizon} mb={args.minibatch_size} "
            f"fused={use_fused} compile={args.compile_student} pf={args.pool_fraction}",
            flush=True,
        )

        try:
            while total_dec < target_dec:
                if total_dec < stage1a_dec:
                    phase = "1a"
                    beta = 1.0
                    dyn_branch = False
                elif total_dec < pure_dec:
                    phase = "1b-mix"
                    frac = (total_dec - stage1a_dec) / max(1.0, pure_dec - stage1a_dec)
                    beta = 0.50 * (1.0 - frac)
                    dyn_branch = True
                else:
                    phase = "1b-stu"
                    beta = 0.0
                    dyn_branch = True

                actor.teacher_prob = beta
                router.dynamic_branch = dyn_branch

                cur_lr = cosine_lr(
                    float(total_dec),
                    float(target_dec),
                    float(args.lr_max),
                    float(args.lr_min),
                    int(args.lr_warmup_updates),
                    upd_idx,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                t_u0 = time.perf_counter()
                r_stats = env.collect_rollout(
                    rollout_buf,
                    actor,
                    opp_dispatch if float(args.pool_fraction) > 0.0 else None,
                    horizon=int(args.horizon),
                    use_bf16=use_bf16,
                    gamma=1.0,
                    lam=0.95,
                    turn_gae=True,
                    margin_reward_coef=0.0,
                    collect_aux=True,
                    aux_boot_weight=(0.25 if total_dec >= 2_000_000 else 0.0),
                    aux_target_net=ema.ema,
                    collect_inc_aux=True,
                    inc_aux_boot_weight=(0.25 if total_dec >= 5_000_000 else 0.0),
                    inc_aux_target_net=ema.ema,
                )
                # [B6 fix] Drain completed episode audits every update to prevent unbounded Rust RAM growth
                # and power live EF / Turns / Bu2 / Sp2 / opp-WR distillation telemetry.
                audits_accum.extend(env.drain_audits())
                u_stats = distill_update_21(
                    student,
                    router,
                    optimizer,
                    rollout_buf,
                    rng,
                    minibatch_size=int(args.minibatch_size),
                    max_grad_norm=float(args.max_grad_norm),
                    use_bf16=use_bf16,
                    dynamic_branch=dyn_branch,
                    kd_pol_coef=float(args.kd_pol_coef),
                    kd_val_coef=float(args.kd_val_coef),
                    kd_mgn_coef=float(args.kd_mgn_coef),
                    ret_val_blend=float(args.ret_val_blend),
                    aux_coef=float(args.aux_coef),
                    inc_aux_coef=float(args.inc_aux_coef),
                    logit_z_coef=float(args.logit_z_coef),
                    intra_logit_z_weight=float(args.intra_logit_z_weight),
                    teacher_temp=float(args.teacher_temp),
                )
                ema.update(student)

                n_step = int(rollout_buf.cur_steps)
                total_dec += n_step
                upd_idx += 1
                u_dt = time.perf_counter() - t_u0
                e2e_s = (total_dec - dec_start) / max(1e-6, time.perf_counter() - t_start)

                if upd_idx % int(args.log_every) == 0 or total_dec >= target_dec:
                    aud = _summarize_audits(audits_accum)
                    audits_accum.clear()
                    ogs = aud.get("opp_group_stats", {})
                    opp_str = " ".join(
                        f"g{gid}={v['wins']/max(1,v['games'])*100:.0f}%({v['games']})"
                        for gid, v in sorted(ogs.items())
                    )
                    rec = {
                        "update": upd_idx,
                        "decisions": total_dec,
                        "phase": phase,
                        "beta": round(beta, 3),
                        "lr": cur_lr,
                        "dec_s_upd": round(n_step / max(1e-6, u_dt), 1),
                        "dec_s_e2e": round(e2e_s, 1),
                        "rollout_s": round(float(r_stats.get("rollout_s", 0.0)), 3),
                        "train_s": round(float(u_stats["train_s"]), 3),
                        **{k: round(float(v), 5) for k, v in u_stats.items() if k != "train_s"},
                        "audit_games": int(aud.get("games", 0)),
                        "ef": round(float(aud.get("ef", 0.0)), 3),
                        "turns": round(float(aud.get("avg_turns", 0.0)), 2),
                        "bu2": round(float(aud.get("up_build", 0.0)), 3),
                        "sp2": round(float(aud.get("up_sponsors", 0.0)), 3),
                        "n_trunc": int(aud.get("truncated", 0)),
                        "opp_group_stats": ogs,
                    }
                    metrics_f.write(json.dumps(rec) + "\n")
                    metrics_f.flush()
                    print(
                        f"u={upd_idx:4d} dec={total_dec/1e6:6.2f}M [{phase:6s} b={beta:.2f}] | "
                        f"e2e={e2e_s:7,.0f} dec/s (r={r_stats.get('rollout_s',0)*1e3:.0f}ms t={u_stats['train_s']*1e3:.0f}ms) | "
                        f"kd_kl={u_stats['kd_kl']:.4f} top1={u_stats['top1_agree']*100:5.1f}% "
                        f"evV={u_stats['ev_win_kd']:+.3f} evM={u_stats['ev_mgn_kd']:+.3f} sat={u_stats['val_sat']*100:4.1f}% "
                        f"aux={u_stats['loss_aux']:.3f} inc={u_stats['loss_inc']:.3f} "
                        f"z={u_stats['logit_z']:.2f} gn={u_stats['grad_norm']:.2f} | "
                        f"Tm/Tbu={u_stats['t_main_frac']*100:.0f}/{u_stats['t_bu_frac']*100:.0f}% | "
                        f"EF={aud.get('ef',0):.2f} T={aud.get('avg_turns',0):.1f} "
                        f"Bu/Sp={aud.get('up_build',0)*100:.0f}/{aud.get('up_sponsors',0)*100:.0f}% "
                        f"[{opp_str}]",
                        flush=True,
                    )

                meta_save = {
                    "total_decisions": total_dec,
                    "update": upd_idx,
                    "stage": "distill_arkos21_m6pro",
                    "ce_lite": bool(args.ce_lite),
                    "use_option_film": bool(args.use_option_film),
                    "routing_mode": str(args.routing_mode),
                }
                for ms in milestones:
                    if ms not in saved_ms and total_dec >= ms * 1e6:
                        saved_ms.add(ms)
                        mpath = run_dir / f"ema_{int(round(ms))}M.pt"
                        save_ppo_checkpoint(mpath, student, ema, optimizer=None, meta=meta_save)
                        save_ppo_checkpoint(run_dir / "latest.pt", student, ema, optimizer=optimizer, meta=meta_save)
                        print(f"[DISTILL21 CKPT] Saved {mpath} + latest.pt @ {total_dec/1e6:.2f}M", flush=True)

            meta_fin = {
                "total_decisions": total_dec,
                "update": upd_idx,
                "stage": "distill_arkos21_m6pro_final",
                "ce_lite": bool(args.ce_lite),
                "use_option_film": bool(args.use_option_film),
                "routing_mode": str(args.routing_mode),
            }
            save_ppo_checkpoint(run_dir / "distill_ema.pt", student, ema, optimizer=None, meta=meta_fin)
            save_ppo_checkpoint(run_dir / "latest.pt", student, ema, optimizer=optimizer, meta=meta_fin)
            print(f"[DISTILL21 DONE] Saved {run_dir / 'distill_ema.pt'} @ {total_dec/1e6:.2f}M", flush=True)
        finally:
            metrics_f.close()

    if args.no_gpu_lock:
        _run()
    else:
        with gpu_heavy_lock(f"distill_21 -> {run_dir.name}", vram_est_gb=8.0):
            _run()


if __name__ == "__main__":
    main()
