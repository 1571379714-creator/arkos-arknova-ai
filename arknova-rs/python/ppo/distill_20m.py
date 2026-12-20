#!/usr/bin/env python3
"""Arkos 2.0 v4 Stage 1: Two-Phase Multi-Teacher Online Soft-Target Distillation -> M5-v4-20M (20.03M).

Design:
  - Student: `M5-v4-20M` (20.03M Dense, enc=v18, 1024x4 pol / 640x3 val, CountSetV3 12m+4c,
    HexGNN 64x2 3-hop pure-rings + HexStateFiLM + map_out_norm + v19_map_features, no CE/MoE,
    decoupled aux_binary + inc_aux_world, decouple_uow_ent).
  - 3 Frozen M4 (10.9M) Teachers sharing exact v18 Rust PpoVecEnv tensors (ZERO Rust edits!):
      * T0 = P1_no_sp (Bu2 master, +1.79 VP vs 1.9)
      * T1 = P2_no_bu (Sp2 master, +2.02 VP vs 1.9)
      * T2 = P3_no_as (Bu+Sp skip-Assoc / 3-upg rush master, plan13 #1 +2.19 VP)
  - Stage 1a (0 -> stage1a_m, default 30M):
      * 100% Teacher-driven rollouts (per-map / per-episode fixed single teacher, zero mid-game mixing)
        playing 75% self-play + 25% vs {T0, T1, T2, 1.9-600M}.
      * Dense per-action forward KL(pi_T || pi_S) + Value/Margin MSE + real rollout aux_binary & inc_aux + logit_z.
  - Stage 1b (stage1a_m -> total_m, default 30M -> 65M):
      * Online DAgger: per-episode teacher_prob beta anneals 0.50 -> 0.00 (by dagger_pure_m=45M), then 100% Student!
      * Branch-Consistent Dynamic Teacher Selection reads Student's actual upgraded flags `[up_bu, up_as, up_sp]`
        from `scalars[:, [15, 25, 30]]` on GPU with zero sync, guaranteeing zero OOD teacher queries.
  - Outputs standard `save_ppo_checkpoint` files (`latest.pt`, `ema_30M.pt`, `ema_65M.pt`, `distill_ema.pt`)
    directly loadable by `eval_ladder.py` and `train_ppo.py --init-from`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_PPO_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PPO_DIR.parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

from python.ppo.buffers import GpuRolloutBuffer  # noqa: E402
from python.gpu_lock import gpu_heavy_lock  # noqa: E402
from python.ppo.model_ppo import (  # noqa: E402
    FastArkNovaPPONet,
    ModelEMA,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import (  # noqa: E402
    PipelinedPpoCollector,
    _per_group_inc_aux_loss,
    build_ppo_optimizer,
    compute_ragged_kl_div,
)

# Exact `ids.rs` `MapId::oracle_onehot_idx()` order (0..24); `maps_bid = 26 + idx`.
ORACLE_MAP_NAMES_25: tuple[str, ...] = (
    "map0",    # 0
    "plan1",   # 1
    "plan2",   # 2
    "plan3",   # 3
    "plan4",   # 4
    "plan5",   # 5
    "plan6",   # 6
    "plan7",   # 7
    "plan8",   # 8
    "plana",   # 9
    "plan1a",  # 10
    "plan2a",  # 11
    "plan3a",  # 12
    "plan4a",  # 13
    "plan5a",  # 14
    "plan6a",  # 15
    "plan7a",  # 16
    "plan8a",  # 17
    "plant1",  # 18
    "plan9",   # 19
    "plan10",  # 20
    "plan11",  # 21
    "plan12",  # 22
    "plan13",  # 23
    "plan14",  # 24
)
MAP_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ORACLE_MAP_NAMES_25)}
PLAN11_IDX: int = MAP_NAME_TO_IDX["plan11"]

# Exact v18 acting-player scalar indices for `ActionKind::ALL = [Animals, Build, Cards, Association, Sponsors]`
# (verified against `crates/arknova-encode/src/v17.rs`: 10 base scalars + 5 * 5 action blocks).
SCALAR_UPG_AN_IDX: int = 10
SCALAR_UPG_BU_IDX: int = 15
SCALAR_UPG_CA_IDX: int = 20
SCALAR_UPG_AS_IDX: int = 25
SCALAR_UPG_SP_IDX: int = 30

# Teacher IDs: 0 = T0 (P1_no_sp / Bu2), 1 = T1 (P2_no_bu / Sp2), 2 = T2 (P3_no_as / Bu+Sp)
T_BU2 = 0
T_SP2 = 1
T_BUSP = 2

# 25-map Stage 1 routing probabilities `(p_T0_bu2, p_T1_sp2, p_T2_busp)` per map (sum = 100 integer pct)
# Locked directly from 12,500-game Hodge ratings + user confirmation (`3a/4a/5a` -> Build/T0).
DEFAULT_MAP_TEACHER_PCT: dict[str, tuple[int, int, int]] = {
    # 10 Pure Sponsor-II maps -> 100% T1 (P2_no_bu)
    "plan12": (0, 100, 0),
    "plan5": (0, 100, 0),
    "plant1": (0, 100, 0),
    "plan2": (0, 100, 0),
    "plan4": (0, 100, 0),
    "plan6": (0, 100, 0),
    "plan7": (0, 100, 0),
    "plan9": (0, 100, 0),
    "plan10": (0, 100, 0),
    "plan11": (0, 100, 0),
    # 7 Pure Build-II maps -> 100% T0 (P1_no_sp)
    "plan3a": (100, 0, 0),
    "plan4a": (100, 0, 0),
    "plan5a": (100, 0, 0),
    "map0": (100, 0, 0),
    "plan3": (100, 0, 0),
    "plan6a": (100, 0, 0),
    "plan14": (100, 0, 0),
    # 1 Pure Skip-Assoc Hybrid map -> 100% T2 (P3_no_as)
    "plan13": (0, 0, 100),
    # 7 Dual / Hollywood hybrid maps -> fixed single teacher per episode_id (zero mid-game mixing!)
    "plan8a": (0, 70, 30),
    "plan8": (40, 40, 20),
    "plan1a": (50, 50, 0),
    "plan1": (50, 50, 0),
    "plana": (50, 50, 0),
    "plan7a": (50, 50, 0),
    "plan2a": (50, 50, 0),
}


def build_m5_v4_20m() -> FastArkNovaPPONet:
    """Construct locked Arkos 2.0 v4 `M5-v4-20M` Dense student (exact 20.03M params)."""
    return FastArkNovaPPONet(
        max_seats=2,
        encoder_version=18,
        card_dim=128,
        word_dim=32,
        state_dim=384,
        option_dim=192,
        pol_hidden=256,
        trunk_hidden=1024,
        trunk_blocks=4,
        val_trunk_hidden=640,
        val_trunk_blocks=3,
        set_encoder="count_set",
        set_attention=1,
        set_queries=16,
        set_count_queries=4,
        count_set_q_bias_init=-1.5,
        syn_mix_mult=4,
        attention_heads=4,
        map_cell_dim=64,
        hex_gnn_layers=2,
        hex_use_3hop=True,
        hex_pure_rings=True,
        map_layer_scale=False,
        map_use_norm=False,
        map_out_norm=True,
        use_hex_state_film=True,
        use_v19_map_features=True,
        use_cross_entity=False,
        use_policy_moe=False,
        fixed_board_id=None,
        value_head="mse",
        vp_skip_init=0.0,
        val_enc_grad_scale=0.50,
        privileged_value=True,
        use_obs_value=False,
        obs_trunk_full=True,
        use_aux_heads=True,
        use_aux_scalars=False,
        use_inc_aux=True,
        use_inc_aux_pol=False,
        use_global_token=True,
        use_swiglu=False,
        hex_global_ctx=True,
        use_option_film=False,
        small_policy_init=True,
        assume_full_seats=True,
        val_dropout=0.0,
        decouple_uow_ent=True,
    )


def build_routing_thresholds(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `[25]` integer thresholds `(t0_cut, t01_cut)` in `[0, 100]` on `device`.

    For episode bucket `h in [0, 99]`:
      - `h < t0_cut[map_idx]` -> T0 (Bu2)
      - `t0_cut[map_idx] <= h < t01_cut[map_idx]` -> T1 (Sp2)
      - `h >= t01_cut[map_idx]` -> T2 (Bu+Sp)
    """
    t0_cut = []
    t01_cut = []
    for name in ORACLE_MAP_NAMES_25:
        p0, p1, p2 = DEFAULT_MAP_TEACHER_PCT[name]
        assert p0 + p1 + p2 == 100, f"Routing pct for {name} must sum to 100"
        t0_cut.append(p0)
        t01_cut.append(p0 + p1)
    return (
        torch.tensor(t0_cut, dtype=torch.int64, device=device),
        torch.tensor(t01_cut, dtype=torch.int64, device=device),
    )


def hash_episode_bucket(ep_ids: torch.Tensor, mod: int = 100, salt: int = 0) -> torch.Tensor:
    """Deterministic unsigned-style hash of `int64` episode IDs into `[0, mod - 1]` on GPU (zero sync!)."""
    # Mask to positive 62-bit before multiply-xor mix to stay overflow-safe in signed int64.
    x = (ep_ids.to(torch.int64) ^ int(salt)) & 0x3FFF_FFFF_FFFF_FFFF
    x = ((x * 2654435761) ^ (x >> 17)) & 0x3FFF_FFFF_FFFF_FFFF
    return torch.remainder(x, int(mod))


def route_teachers(
    batch: dict[str, torch.Tensor],
    ep_ids: torch.Tensor | None,
    t0_cut: torch.Tensor,
    t01_cut: torch.Tensor,
    *,
    dynamic_branch: bool = False,
) -> torch.Tensor:
    """Compute per-state teacher IDs (`[B]` int64 in `{0, 1, 2}`) with zero CPU-GPU sync.

    - `dynamic_branch=False` (Stage 1a): purely determined by `(board_id, episode_id)` -> 100% consistent
      single teacher for every step of a game.
    - `dynamic_branch=True` (Stage 1b Online DAgger): checks the acting player's actual upgraded cards
      `(up_bu, up_as, up_sp)` from `scalars[:, [15, 25, 30]]` so Student states already committed to a
      branch ALWAYS receive non-OOD labels from the matching expert:
        * `up_bu & up_sp & ~up_as` -> T2 (Bu+Sp)
        * `up_bu & up_sp & up_as` (plan11 5-upg) -> `base_tid`
        * `up_bu & ~up_sp` -> keep T2 if `base_tid == T2` (plan13/8/8a Build-first), else T0 (Bu2)
        * `up_sp & ~up_bu` -> T1 (Sp2)
        * neither `up_bu` nor `up_sp` -> `base_tid`
    """
    bid = (batch["maps_bid"][:, 0].to(torch.int64) - 26).clamp(0, 24)
    b = bid.shape[0]
    if ep_ids is not None:
        h = hash_episode_bucket(ep_ids, mod=100, salt=0x51A7)
    else:
        # Deterministic fallback for bootstrap value calls without episode_id (always picks majority teacher).
        h = torch.full((b,), 25, dtype=torch.int64, device=bid.device)

    c0 = t0_cut.index_select(0, bid)
    c01 = t01_cut.index_select(0, bid)
    base_tid = torch.where(
        h < c0,
        torch.full_like(bid, T_BU2),
        torch.where(h < c01, torch.full_like(bid, T_SP2), torch.full_like(bid, T_BUSP)),
    )
    if not dynamic_branch:
        return base_tid

    sc = batch["scalars"]
    up_bu = sc[:, SCALAR_UPG_BU_IDX] > 0.5
    up_as = sc[:, SCALAR_UPG_AS_IDX] > 0.5
    up_sp = sc[:, SCALAR_UPG_SP_IDX] > 0.5

    tid = base_tid.clone()
    # Committed to Bu+Sp without Assoc (e.g. skip-Assoc 4-upg) -> T2
    mask_busp = up_bu & up_sp & (~up_as)
    tid = torch.where(mask_busp, torch.full_like(tid, T_BUSP), tid)
    # Committed to Build II only -> keep T2 if base is T2 AND Assoc not upgraded (zero OOD!), else T0
    mask_bu_only = up_bu & (~up_sp)
    bu_target = torch.where((base_tid == T_BUSP) & (~up_as), torch.full_like(tid, T_BUSP), torch.full_like(tid, T_BU2))
    tid = torch.where(mask_bu_only, bu_target, tid)
    # Committed to Sponsors II only -> T1
    mask_sp_only = up_sp & (~up_bu)
    tid = torch.where(mask_sp_only, torch.full_like(tid, T_SP2), tid)
    return tid


def slice_ragged_batch(
    batch: dict[str, torch.Tensor],
    sel_rows: torch.Tensor,
    row_mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Slice a GPU packed/ragged state+option batch to `sel_rows` (indices where `row_mask` is True).

    Returns `(sub_batch, opt_mask)` where `opt_mask` is `[M]` bool (or `None` if batch has no options).
    """
    b_full = int(row_mask.shape[0])
    has_opts = ("owner" in batch) and (batch["owner"] is not None)
    opt_mask: torch.Tensor | None = None
    new_owner: torch.Tensor | None = None
    if has_opts:
        owner = batch["owner"].long()
        opt_mask = row_mask.index_select(0, owner)
        row_map = torch.full((b_full,), -1, dtype=torch.long, device=sel_rows.device)
        row_map.scatter_(0, sel_rows, torch.arange(sel_rows.shape[0], dtype=torch.long, device=sel_rows.device))
        new_owner = row_map.index_select(0, owner[opt_mask])

    sub: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if not torch.is_tensor(v):
            sub[k] = v
            continue
        if k == "owner":
            assert new_owner is not None
            sub[k] = new_owner
        elif k.startswith("option_"):
            assert opt_mask is not None
            sub[k] = v[opt_mask]
        elif v.ndim >= 1 and int(v.shape[0]) == b_full:
            sub[k] = v.index_select(0, sel_rows)
        else:
            sub[k] = v
    return sub, opt_mask


class MultiTeacherRouter:
    """Frozen 3-teacher (`T0=Bu2, T1=Sp2, T2=Bu+Sp`) dispatcher with 1.0x total forward cost via slicing."""

    def __init__(
        self,
        teachers: list[FastArkNovaPPONet],
        device: torch.device,
        *,
        dynamic_branch: bool = False,
    ) -> None:
        assert len(teachers) == 3
        self.teachers = teachers
        self.device = device
        self.dynamic_branch = bool(dynamic_branch)
        self.t0_cut, self.t01_cut = build_routing_thresholds(device)
        self._step_ep_ids: torch.Tensor | None = None
        # Attributes inspected by `DualPoolVecEnv.collect_rollout`
        self.use_aux_heads = False
        self.use_inc_aux = False
        self.aux_scalars = None
        self.aux_binary = None
        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)

    def eval(self) -> MultiTeacherRouter:
        for t in self.teachers:
            t.eval()
        return self

    def set_step_context(self, ep_ids_np: np.ndarray) -> None:
        # `uint64 -> int64` bit-preserving view (safe for hash mixing).
        arr = np.asarray(ep_ids_np, dtype=np.uint64).view(np.int64)
        self._step_ep_ids = torch.from_numpy(arr.copy()).to(self.device, non_blocking=(self.device.type == "cuda"))

    def forward_act(
        self,
        batch: dict[str, torch.Tensor],
        *,
        pack_len: int | None = None,
        need_value: bool = True,
        ep_ids: torch.Tensor | None = None,
        dynamic_branch: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Run routed teachers on `batch` and return `(logp, v_win, v_mgn, tid)` (1.0x single-teacher FLOPs!)."""
        eff_ep = ep_ids if ep_ids is not None else self._step_ep_ids
        eff_dyn = self.dynamic_branch if dynamic_branch is None else bool(dynamic_branch)
        tid = route_teachers(batch, eff_ep, self.t0_cut, self.t01_cut, dynamic_branch=eff_dyn)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not return_aux and not return_inc_aux, "MultiTeacherRouter.forward_value does not supply student aux"
        # Use dynamic branch routing so mid-game bootstrap V(S_T) always matches the actual branch!
        tid = route_teachers(batch, None, self.t0_cut, self.t01_cut, dynamic_branch=True)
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


class DAggerRolloutActor:
    """Adapter passed as `learner_net` to `DualPoolVecEnv.collect_rollout`.

    Decides per-episode (`episode_id` hash < `teacher_prob`) whether a game is 100% Teacher-played
    or 100% Student-played (never switching mid-game!). Bootstrap V(S_T) uses `router` for low bias,
    while Student's EMA supplies `aux_binary` / `inc_aux` bootstrap via `aux_target_net` / `inc_aux_target_net`.
    """

    def __init__(self, student: FastArkNovaPPONet, router: MultiTeacherRouter, teacher_prob: float = 1.0) -> None:
        self.student = student
        self.router = router
        self.teacher_prob = float(teacher_prob)
        self._step_ep_ids: torch.Tensor | None = None
        # Expose Student's aux flags so `collect_rollout` collects `aux_binary` & `inc_aux` targets cleanly!
        self.use_aux_heads = bool(student.use_aux_heads)
        self.use_inc_aux = bool(student.use_inc_aux)
        self.aux_scalars = student.aux_scalars
        self.aux_binary = student.aux_binary

    def eval(self) -> DAggerRolloutActor:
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.router.forward_value(
            batch, pack_len=pack_len, return_aux=return_aux, return_inc_aux=return_inc_aux
        )


def compute_top1_agreement(
    t_logp: torch.Tensor,
    s_logp: torch.Tensor,
    owner: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Exact fraction of states where Student argmax matches Teacher argmax (vectorized, zero Python loop)."""
    # Compute ragged per-state argmax via offset-shifted indices (exact for arbitrary K).
    # For each state s, find max value of t_logp and s_logp via scatter_reduce('amax'),
    # then check if the teacher-best option also achieves the student max!
    b = int(counts.shape[0])
    dev = t_logp.device
    neg_inf = torch.full((b,), -1e9, dtype=torch.float32, device=dev)
    t_max = neg_inf.scatter_reduce(0, owner, t_logp.float(), reduce="amax", include_self=True)
    s_max = neg_inf.scatter_reduce(0, owner, s_logp.float(), reduce="amax", include_self=True)
    both_best = ((t_logp.float() >= t_max.index_select(0, owner) - 1e-6)
                 & (s_logp.float() >= s_max.index_select(0, owner) - 1e-6)).float()
    hit_row = torch.zeros((b,), dtype=torch.float32, device=dev)
    hit_row.index_add_(0, owner, both_best)
    return (hit_row > 0.5).float().mean()


def distill_update(
    student: FastArkNovaPPONet,
    router: MultiTeacherRouter,
    optimizer: torch.optim.Optimizer,
    rollout_buf: GpuRolloutBuffer,
    rng: np.random.Generator,
    *,
    minibatch_size: int,
    max_grad_norm: float,
    use_bf16: bool,
    dynamic_branch: bool,
    kd_pol_coef: float = 1.0,
    kd_val_coef: float = 0.5,
    kd_mgn_coef: float = 0.5,
    ret_val_blend: float = 0.5,
    aux_coef: float = 0.10,
    inc_aux_coef: float = 0.20,
    logit_z_coef: float = 0.0015,
    intra_logit_z_weight: float = 0.25,
    teacher_temp: float = 1.0,
) -> dict[str, float]:
    """Run 1 epoch of vectorized online multi-teacher soft-target distillation directly from VRAM buffer."""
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

    # Accumulate 13 GPU scalars (single `.cpu()` at end of epoch!)
    acc = torch.zeros(13, dtype=torch.float32, device=dev)
    tid_acc = torch.zeros(3, dtype=torch.float32, device=dev)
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
                # Temperature-adjusted teacher distribution over ragged options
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
                intra_logit_z_weight=intra_logit_z_weight,
                decouple_uow_ent=True,
                compute_obs_value=False,
                compute_value=True,
            )

        s_logp = out["logp"].float()
        owner = out["owner"]
        loss_kd_pol = compute_ragged_kl_div(t_logp.detach(), s_logp, owner, b_sz)

        # Value & margin loss: blend Teacher V_world + realized rollout GAE return where td_valid==1
        td_v = targets["td_valid"].float()
        td_den = td_v.sum().clamp_min(1.0)
        s_vwin = out["val_pred"].float()
        s_vmgn_s = out["mgn_pred_s"].float()
        t_vmgn_s = t_vmgn.detach().float() * 0.05
        r_vmgn_s = targets["ret_mgn"].float() * 0.05

        v_kd = 0.5 * (s_vwin - t_vwin.detach().float()).pow(2).mean()
        v_mc = 0.5 * ((s_vwin - targets["ret_win"].float()).pow(2) * td_v).sum() / td_den
        loss_v = (1.0 - ret_val_blend) * v_kd + ret_val_blend * v_mc

        m_kd = 0.5 * (s_vmgn_s - t_vmgn_s).pow(2).mean()
        m_mc = 0.5 * ((s_vmgn_s - r_vmgn_s).pow(2) * td_v).sum() / td_den
        loss_m = (1.0 - ret_val_blend) * m_kd + ret_val_blend * m_mc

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
            top1 = compute_top1_agreement(t_logp, s_logp, owner, batch["counts"])
            # Explained variance of student value vs teacher value
            v_var = t_vwin.float().var(unbiased=False).clamp_min(1e-6)
            ev_v = 1.0 - (s_vwin.detach() - t_vwin.float()).pow(2).mean() / v_var
            m_var = t_vmgn_s.var(unbiased=False).clamp_min(1e-6)
            ev_m = 1.0 - (s_vmgn_s.detach() - t_vmgn_s).pow(2).mean() / m_var

            acc[0].add_(loss_kd_pol.detach())
            acc[1].add_(loss_v.detach())
            acc[2].add_(loss_m.detach())
            acc[3].add_(loss_aux.detach())
            acc[4].add_(loss_inc.detach())
            acc[5].add_(out["logit_z_mean"].detach() if "logit_z_mean" in out else loss_z.detach())
            acc[6].add_(out["ent_flat_mean"].detach())
            acc[7].add_(gn.detach().float())
            acc[8].add_(top1)
            acc[9].add_(ev_v)
            acc[10].add_(ev_m)
            acc[11].add_(v_kd.detach())
            acc[12].add_(m_kd.detach())
            for k in range(3):
                tid_acc[k].add_((tid == k).float().mean())

    den = float(max(1, n_steps))
    st = (acc / den).cpu().tolist()
    tc = (tid_acc / den).cpu().tolist()
    return {
        "train_s": time.perf_counter() - t0,
        "grad_steps": float(n_steps),
        "nan_skips": float(nan_skips),
        "kd_kl": st[0],
        "loss_val": st[1],
        "loss_mgn": st[2],
        "loss_aux": st[3],
        "loss_inc": st[4],
        "logit_z": st[5],
        "ent": st[6],
        "grad_norm": st[7],
        "top1_agree": st[8],
        "ev_win_kd": st[9],
        "ev_mgn_kd": st[10],
        "v_kd": st[11],
        "m_kd": st[12],
        "t0_frac": tc[0],
        "t1_frac": tc[1],
        "t2_frac": tc[2],
    }


def cosine_lr(dec: float, total_dec: float, lr_max: float, lr_min: float, warmup_u: int, upd_idx: int) -> float:
    if upd_idx < warmup_u:
        return lr_max * float(upd_idx + 1) / float(max(1, warmup_u))
    frac = min(1.0, max(0.0, dec / max(1.0, total_dec)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))


def main() -> None:
    ap = argparse.ArgumentParser(description="Arkos 2.0 v4 Stage 1: Multi-Teacher Online DAgger Distillation -> M5-v4-20M")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--t0-bu2", type=str, default="/root/arknova-rs-archetype/runs/P1_no_sp/ema_150M.pt")
    ap.add_argument("--t1-sp2", type=str, default="/root/arknova-rs-archetype/runs/P2_no_bu/ema_250M.pt")
    ap.add_argument("--t2-busp", type=str, default="/root/arknova-rs-archetype/runs/P3_no_as/ema_250M.pt")
    ap.add_argument("--opp-19", type=str, default="/root/arknova-rs/runs/_ext_opps/arkos_1.9_600m_2p_folded.pt")
    ap.add_argument("--seed", type=int, default=20269910)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--num-pools", type=int, default=2)
    ap.add_argument("--envs-per-pool", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--pool-fraction", type=float, default=0.25, help="Fraction of envs vs {T0,T1,T2,1.9} opponents")
    ap.add_argument("--stage1a-m", type=float, default=30.0, help="M decisions for Stage 1a pure Teacher rollout")
    ap.add_argument("--dagger-pure-m", type=float, default=45.0, help="M decisions where beta hits 0.0 (100% Student)")
    ap.add_argument("--total-m", type=float, default=65.0, help="Total M decisions for Stage 1a + Stage 1b")
    ap.add_argument("--lr-max", type=float, default=6.0e-4)
    ap.add_argument("--lr-min", type=float, default=1.0e-4)
    ap.add_argument("--lr-warmup-updates", type=int, default=24)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--logit-z-coef", type=float, default=0.0015)
    ap.add_argument("--aux-coef", type=float, default=0.10)
    ap.add_argument("--inc-aux-coef", type=float, default=0.20)
    ap.add_argument("--save-milestones-m", type=str, default="30,45,65")
    ap.add_argument("--stagger-rounds", type=int, default=16)
    ap.add_argument("--stagger-horizon", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))

    def _run() -> None:
        # 1. Load 3 frozen M4 teachers + 1.9-600M sparring opponent
        t0_net, _ = load_ppo_checkpoint(args.t0_bu2, device, use_ema=True)
        t1_net, _ = load_ppo_checkpoint(args.t1_sp2, device, use_ema=True)
        t2_net, _ = load_ppo_checkpoint(args.t2_busp, device, use_ema=True)
        opp19_net, _ = load_ppo_checkpoint(args.opp_19, device, use_ema=True)
        # P0 Guard: MUST verify each archetype teacher's `ban_upgrade_card` mask is active!
        assert t0_net.ban_upgrade_card == "sponsors" and t0_net.ban_upgrade_word_id >= 0, (
            f"T0 must have ban_upgrade_card='sponsors', got {t0_net.ban_upgrade_card!r} (wid={t0_net.ban_upgrade_word_id})"
        )
        assert t1_net.ban_upgrade_card == "build" and t1_net.ban_upgrade_word_id >= 0, (
            f"T1 must have ban_upgrade_card='build', got {t1_net.ban_upgrade_card!r} (wid={t1_net.ban_upgrade_word_id})"
        )
        assert t2_net.ban_upgrade_card == "association" and t2_net.ban_upgrade_word_id >= 0, (
            f"T2 must have ban_upgrade_card='association', got {t2_net.ban_upgrade_card!r} (wid={t2_net.ban_upgrade_word_id})"
        )
        assert opp19_net.ban_upgrade_word_id == -1, f"opp19 must be unbanned, got {opp19_net.ban_upgrade_card!r}"
        print(
            f"[TEACHERS VERIFIED] T0(ban={t0_net.ban_upgrade_card},wid={t0_net.ban_upgrade_word_id}) | "
            f"T1(ban={t1_net.ban_upgrade_card},wid={t1_net.ban_upgrade_word_id}) | "
            f"T2(ban={t2_net.ban_upgrade_card},wid={t2_net.ban_upgrade_word_id}) | "
            f"opp19(ban=none)",
            flush=True,
        )
        for n in (t0_net, t1_net, t2_net, opp19_net):
            n.eval()
            for p in n.parameters():
                p.requires_grad_(False)
        router = MultiTeacherRouter([t0_net, t1_net, t2_net], device, dynamic_branch=False)
        opp_dispatch = {1: t0_net, 2: t1_net, 3: t2_net, 4: opp19_net}

        # 2. Build or resume `M5-v4-20M` student
        student = build_m5_v4_20m().to(device)
        n_params = sum(p.numel() for p in student.parameters())
        assert 19_900_000 <= n_params <= 20_200_000, f"Unexpected M5-v4-20M param count: {n_params:,}"
        ema = ModelEMA(student, decay=float(args.ema_decay))
        optimizer, _ = build_ppo_optimizer(
            student,
            lr=float(args.lr_max),
            val_lr_mult=1.0,
            weight_decay=float(args.weight_decay),
            fused_adam=False,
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
            meta = raw.get("meta", {})
            total_dec = int(meta.get("total_decisions", 0))
            upd_idx = int(meta.get("update", 0))
            print(f"[DISTILL RESUME] {args.resume} @ {total_dec/1e6:.2f}M (u={upd_idx})", flush=True)

        # 3. Build 2-pool overlapped Rust PpoVecEnv (uniform 25maps!)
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
            map_weights=[],  # strictly uniform across all 25 maps (4.0% each)
            asym_selfplay_prob=0.10,
            asym_excluded_maps=["map0", "plana"],
            pack_len_align=16,
            collect_inc_aux=True,
        )
        if float(args.pool_fraction) > 0.0:
            q = float(args.pool_fraction) / 4.0
            env.set_group_fractions([(1, q), (2, q), (3, q), (4, q)], immediate=True)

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
        actor = DAggerRolloutActor(student, router, teacher_prob=1.0)
        if int(args.stagger_rounds) > 0 and int(args.stagger_horizon) > 0:
            stag_s = env.stagger_envs(
                actor,
                opp_dispatch if float(args.pool_fraction) > 0.0 else None,
                rounds=int(args.stagger_rounds),
                horizon=int(args.stagger_horizon),
                use_bf16=use_bf16,
            )
            print(
                f"[STAGGER INIT] R={args.stagger_rounds}x{args.stagger_horizon} ticks ({stag_s:.2f}s, steady-state ready)",
                flush=True,
            )
        metrics_f = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        t_start = time.perf_counter()
        dec_start = total_dec

        print(
            f"[DISTILL INIT] M5-v4-20M ({n_params/1e6:.2f}M) | 25maps uniform | "
            f"Stage1a 0->{args.stage1a_m:.0f}M (beta=1.0) -> Stage1b {args.stage1a_m:.0f}->{args.dagger_pure_m:.0f}M "
            f"(beta=0.5->0.0) -> PureStudent {args.dagger_pure_m:.0f}->{args.total_m:.0f}M | "
            f"E={args.num_pools}x{args.envs_per_pool} H={args.horizon} mb={args.minibatch_size} pf={args.pool_fraction}",
            flush=True,
        )

        try:
            while total_dec < target_dec:
                # Phase schedule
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
                    float(total_dec), float(target_dec),
                    float(args.lr_max), float(args.lr_min),
                    int(args.lr_warmup_updates), upd_idx,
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
                u_stats = distill_update(
                    student,
                    router,
                    optimizer,
                    rollout_buf,
                    rng,
                    minibatch_size=int(args.minibatch_size),
                    max_grad_norm=float(args.max_grad_norm),
                    use_bf16=use_bf16,
                    dynamic_branch=dyn_branch,
                    aux_coef=float(args.aux_coef),
                    inc_aux_coef=float(args.inc_aux_coef),
                    logit_z_coef=float(args.logit_z_coef),
                )
                ema.update(student)

                n_step = int(rollout_buf.cur_steps)
                total_dec += n_step
                upd_idx += 1
                u_dt = time.perf_counter() - t_u0
                e2e_s = (total_dec - dec_start) / max(1e-6, time.perf_counter() - t_start)

                if upd_idx % int(args.log_every) == 0 or total_dec >= target_dec:
                    aud = r_stats.get("audit", {})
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
                        f"evV={u_stats['ev_win_kd']:+.3f} evM={u_stats['ev_mgn_kd']:+.3f} "
                        f"aux={u_stats['loss_aux']:.3f} inc={u_stats['loss_inc']:.3f} "
                        f"z={u_stats['logit_z']:.2f} gn={u_stats['grad_norm']:.2f} | "
                        f"T0/1/2={u_stats['t0_frac']*100:.0f}/{u_stats['t1_frac']*100:.0f}/{u_stats['t2_frac']*100:.0f}% | "
                        f"EF={aud.get('ef',0):.2f} T={aud.get('avg_turns',0):.1f} Bu/Sp={aud.get('up_build',0)*100:.0f}/{aud.get('up_sponsors',0)*100:.0f}% "
                        f"[{opp_str}]",
                        flush=True,
                    )

                meta_save = {"total_decisions": total_dec, "update": upd_idx, "stage": "distill_v4_20m"}
                for ms in milestones:
                    if ms not in saved_ms and total_dec >= ms * 1e6:
                        saved_ms.add(ms)
                        mpath = run_dir / f"ema_{int(round(ms))}M.pt"
                        save_ppo_checkpoint(mpath, student, ema, optimizer=None, meta=meta_save)
                        save_ppo_checkpoint(run_dir / "latest.pt", student, ema, optimizer=optimizer, meta=meta_save)
                        print(f"[DISTILL CKPT] Saved {mpath} + latest.pt @ {total_dec/1e6:.2f}M", flush=True)

            # Final save: `distill_ema.pt` + `latest.pt`
            meta_fin = {"total_decisions": total_dec, "update": upd_idx, "stage": "distill_v4_20m_final"}
            save_ppo_checkpoint(run_dir / "distill_ema.pt", student, ema, optimizer=None, meta=meta_fin)
            save_ppo_checkpoint(run_dir / "latest.pt", student, ema, optimizer=optimizer, meta=meta_fin)
            print(f"[DISTILL DONE] Saved {run_dir / 'distill_ema.pt'} @ {total_dec/1e6:.2f}M", flush=True)
        finally:
            metrics_f.close()

    if args.no_gpu_lock:
        _run()
    else:
        with gpu_heavy_lock(f"distill_20m -> {run_dir.name}", vram_est_gb=5.0):
            _run()


if __name__ == "__main__":
    main()
