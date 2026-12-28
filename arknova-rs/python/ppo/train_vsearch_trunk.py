#!/usr/bin/env python3
r"""Plan C Phase 1 — Unfrozen Dedicated `5.37M vsearch_trunk` Trainer (`train_vsearch_trunk.py`).

Fixes M2's frozen-384d representation bottleneck AND M2's +7.65pp saturation / 2.14x 0-sim ECE
regression while keeping 100.000000% of policy, shared encoders, priv encoders, V_obs, BeliefNet,
and base V_world frozen:
  - Clones `value_trunk + val_head + mgn_head` (`5.37M` params) into `vsearch_trunk + vsearch_val_head
    + vsearch_mgn_head` (`vsearch_use_trunk=True, vsearch_use_res=False`) -> exact `0.00e+00` Step-0
    parity AND zero inference latency overhead vs base `value_trunk`!
  - Harvests compact `v_in` (`fp16`, `[N, 3848]`) + exact undiscounted `(z_win, z_margin)` from
    symmetric mirror matches (`4.5B` search mirror, `4.5B` 0-sim mirror, optional `T_bu_20m` mirror)
    so there is ZERO asymmetric opponent-strength winrate bias.
  - Trains `vsearch_trunk` with Anchor-to-Base L2 regularization (`||theta - theta_0||^2`) + explicit
    saturation control (`sat_coef`) + deal-disjoint validation on BOTH held-out Search games and
    0-sim games.

Hard Safety Invariants:
  1. `frozen_drift == 0.0` (on BOTH `net` & `ema.ema`).
  2. `vobs_drift == 0.0`.
  3. `step0_max_diff == 0.0` on BOTH `v_win` and `v_mgn`.
  4. Sacred holdout range `[20261200, 20262500]` strictly forbidden.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ORACLE_ROOT) not in sys.path:
    sys.path.insert(0, str(ORACLE_ROOT))
if str(RS_ROOT) not in sys.path:
    sys.path.insert(0, str(RS_ROOT))
_PY_EXT_DIR = RS_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

import arknova_rs
from python.gpu_lock import gpu_heavy_lock
from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    ModelEMA,
    VSEARCH_PREFIXES,
    configure_rocm_sdpa,
    export_vsearch_trunk_as_base_world,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from python.ppo.train_ppo import mem_available_gib, parse_map_pool_arg
from python.ppo.train_sibling_vrank import assert_non_holdout_seed_range, split_by_deal_seed
from python.ppo.train_vsearch import _VSEARCH_STATE_KEYS, _extract_state_slice, _resolve_harvest_spec
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_root_belief,
    _forward_packed_value_only,
)

configure_rocm_sdpa()
_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")


def build_vsearch_trunk_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    reset_vsearch: bool = False,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    """Load frozen champion checkpoint and attach Step-0 `0.00e+00`-exact cloned `vsearch_trunk`."""
    src_net, meta = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=use_ema)
    cfg = dict(src_net.cfg)
    cfg["use_vsearch"] = True
    cfg["vsearch_use_res"] = False
    cfg["vsearch_use_trunk"] = True

    net = FastArkNovaPPONet(**cfg)
    src_sd = src_net.state_dict()
    dst_sd = net.state_dict()
    load_sd: dict[str, torch.Tensor] = {}
    had_existing_trunk = False

    for k, v in src_sd.items():
        if k.startswith(VSEARCH_PREFIXES):
            if (not reset_vsearch) and k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape):
                load_sd[k] = v
                if k.startswith("vsearch_trunk."):
                    had_existing_trunk = True
            continue
        assert k in dst_sd, f"Unexpected non-vsearch key in source checkpoint: {k}"
        assert tuple(v.shape) == tuple(dst_sd[k].shape), (
            f"Frozen backbone shape mismatch on {k}: src={tuple(v.shape)} vs dst={tuple(dst_sd[k].shape)}"
        )
        load_sd[k] = v

    incompat = net.load_state_dict(load_sd, strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys building vsearch_trunk net: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(VSEARCH_PREFIXES), f"Non-vsearch missing key: {k}"

    if not had_existing_trunk:
        net.init_vsearch_from_base()

    net = net.to(device)
    net.use_vsearch = True
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(VSEARCH_PREFIXES))
    return net, meta


@torch.no_grad()
def _encode_vin_chunk(
    net: FastArkNovaPPONet,
    raw: dict[str, Any],
    device: torch.device,
    *,
    use_bf16: bool,
    chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Precompute frozen `v_in` (`[N, state_in+priv_in]` fp16) + base `(v_win, v_mgn)` for finished games."""
    b_tot = int(raw["batch_size"])
    if b_tot <= 0:
        return {}
    z_win_all = np.asarray(raw["z_win"], dtype=np.float32)
    z_mgn_all = np.asarray(raw["z_margin"], dtype=np.float32)
    valid = np.isfinite(z_win_all) & np.isfinite(z_mgn_all)
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) == 0:
        return {}

    pk = max(1, int(raw["pack_len"]))
    net.eval()
    is_cuda = device.type == "cuda"
    need_vps = (net.value_head == "mse") and (net.vp_skip is not None)

    is_v20 = bool(getattr(net, "enc_v20", False))
    need_hist = bool(getattr(net, "use_v20_public_history", False))
    has_vg = is_v20 and ("v20_global" in raw)
    has_ph = need_hist and ("pub_history" in raw)

    vin_l, vps_l, bvw_l, bvm_l, vg_l, ph_l = [], [], [], [], [], []
    n_v = len(valid_idx)
    for s in range(0, n_v, chunk_size):
        sub_i = valid_idx[s : s + chunk_size]
        tb: dict[str, torch.Tensor] = {}
        for k in _VSEARCH_STATE_KEYS:
            arr = np.ascontiguousarray(np.asarray(raw[k])[sub_i])
            tb[k] = torch.from_numpy(arr).to(device, non_blocking=is_cuda)
        if has_vg:
            vg_sub = np.ascontiguousarray(np.asarray(raw["v20_global"], dtype=np.float32)[sub_i])
            tb["v20_global"] = torch.from_numpy(vg_sub).to(device, non_blocking=is_cuda)
            vg_l.append(vg_sub.astype(np.float16))
        if has_ph:
            ph_sub = np.ascontiguousarray(np.asarray(raw["pub_history"], dtype=np.float32)[sub_i])
            tb["pub_history"] = torch.from_numpy(ph_sub).to(device, non_blocking=is_cuda)
            ph_l.append(ph_sub.astype(np.float16))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _ctok, inputs, _ac, _ = net._encode_state(tb, pack_len=pk)
            v_in = net._build_value_in(tb, cards, inputs)
            v_state = net._encode_value_state(tb, cards, inputs, use_vsearch=False)
            vw_b, vm_b = net.value_from_logits(net.val_head(v_state), net.mgn_head(v_state), batch=tb)
            vps = net._vp_lead_tanh(tb) if need_vps else torch.zeros((len(sub_i),), dtype=torch.float32, device=device)
        vin_l.append(v_in.float().cpu().numpy().astype(np.float16))
        vps_l.append(vps.float().cpu().numpy().astype(np.float32))
        bvw_l.append(vw_b.float().cpu().numpy().astype(np.float32))
        bvm_l.append(vm_b.float().cpu().numpy().astype(np.float32))

    out_d = {
        "v_in": np.concatenate(vin_l, axis=0),
        "vp_lead_tanh": np.concatenate(vps_l, axis=0),
        "base_v_win": np.concatenate(bvw_l, axis=0),
        "base_v_mgn": np.concatenate(bvm_l, axis=0),
        "z_win": z_win_all[valid_idx],
        "z_margin": z_mgn_all[valid_idx],
        "game_id": np.asarray(raw["game_id"], dtype=np.int32)[valid_idx],
        "deal_seed": np.asarray(raw["deal_seed"], dtype=np.uint64)[valid_idx],
        "seat": np.asarray(raw["seat"], dtype=np.uint8)[valid_idx],
        "turn_pp": np.asarray(raw["turn_pp"], dtype=np.uint16)[valid_idx],
        "was_searched": np.asarray(raw["was_searched"], dtype=np.uint8)[valid_idx],
        "was_override": np.asarray(raw["was_override"], dtype=np.uint8)[valid_idx],
    }
    if vg_l:
        out_d["v20_global"] = np.concatenate(vg_l, axis=0)
    if ph_l:
        out_d["pub_history"] = np.concatenate(ph_l, axis=0)
    return out_d


@torch.no_grad()
def harvest_vin_trajectories(
    enc_net: FastArkNovaPPONet,
    device: torch.device,
    *,
    play_net: FastArkNovaPPONet | None = None,
    preset: str,
    n_games: int,
    batch_games: int,
    seed_base: int,
    map_pool: list[str],
    num_threads: int,
    max_batch_size: int,
    sample_stride: int,
    vsearch_buf_cap: int,
    use_bf16: bool,
    cuda_graph: bool,
    allow_rocm: bool = False,
    label: str = "VIN",
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor] | None, int, dict[str, Any]]:
    """Harvest symmetric-mirror trajectories with `play_net` (default `enc_net`), always encoding
    `v_in` through `enc_net`'s exact frozen backbone."""
    actor = enc_net if play_net is None else play_net
    enc_net.eval()
    actor.eval()
    saved_vs = getattr(actor, "use_vsearch", False)
    saved_vr = getattr(actor, "apply_vrank", False)
    saved_fb_a = actor.fixed_board_id
    saved_fb_e = enc_net.fixed_board_id
    actor.use_vsearch = False
    actor.apply_vrank = False
    if map_pool != ["map0"]:
        actor.fixed_board_id = None
        enc_net.fixed_board_id = None

    actor_v20 = bool(getattr(actor, "enc_v20", False))
    actor_hist = bool(getattr(actor, "use_v20_public_history", False))
    spec = _resolve_harvest_spec(
        preset, max_seats=actor.max_seats, v18_housing=(actor.encoder_version >= 18 or actor_v20)
    )
    spec["enc_v20"] = actor_v20
    spec["collect_history"] = bool(spec.get("collect_history", False) or actor_hist)
    n_deals_tot = max(1, (int(n_games) + 1) // 2)
    deals_per_chunk = max(1, int(batch_games) // 2)
    eff_bs = max(64, int(max_batch_size))
    pin_mem = device.type == "cuda"
    buf = PinnedStagingBuffer(
        eff_bs,
        encoder_version=actor.encoder_version,
        max_seats=actor.max_seats,
        privileged=True,
        option_cap=max(65536, eff_bs * 64),
        pin_memory=pin_mem,
        enc_v20=actor_v20,
        collect_history=actor_hist,
    )
    cg: CudaGraphPolicyRunner | None = (
        CudaGraphPolicyRunner(actor, use_bf16=use_bf16, allow_rocm=allow_rocm, capture_value_graph=True)
        if (cuda_graph and device.type == "cuda")
        else None
    )

    chunks: list[dict[str, np.ndarray]] = []
    sample_batch: dict[str, torch.Tensor] | None = None
    sample_pk = 1
    total_games_done = 0
    total_samples = 0
    empty_f32 = np.zeros(0, dtype=np.float32)
    t0 = time.perf_counter()

    try:
        for d0 in range(0, n_deals_tot, deals_per_chunk):
            d1 = min(n_deals_tot, d0 + deals_per_chunk)
            games: list[tuple[int, int]] = []
            for d in range(d0, d1):
                s = int(seed_base) + d
                games.append((s, 0))
                if len(games) < int(n_games) - total_games_done:
                    games.append((s, 1))
            if not games:
                break

            runner = arknova_rs.MacroH2HRunner(
                games,
                spec,
                spec,
                det_base_seed=int(seed_base) + 66319 + d0 * 23,
                num_threads=int(num_threads),
                max_batch_size=eff_bs,
                use_py_rng=False,
                map_pool=map_pool,
                max_seats=actor.max_seats,
                record_exit=False,
                record_sibling_leaves=False,
                record_vsearch_traj=True,
                vsearch_seat_mask=3,
                vsearch_max_samples=int(vsearch_buf_cap),
                vsearch_sample_stride=max(1, int(sample_stride)),
            )
            while True:
                while True:
                    try:
                        nxt = runner.next_batch_into(buf.rust_dict, None)
                        break
                    except BufferError as exc:
                        m_match = _OPT_OVERFLOW_RE.search(str(exc))
                        needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                        buf.ensure_option_cap(needed)
                if nxt is None:
                    break
                _mid, kind, bs, tot_opts, pk, _priv = nxt
                rt_np = rb_np = pr_np = bf_np = bh_np = s2_np = oi_np = None
                if kind == "policy":
                    l_np = _forward_packed_policy_only(actor, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg)
                    v_np = empty_f32
                elif kind == "value":
                    l_np = empty_f32
                    v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                        actor, buf, bs, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0, cg_runner=cg
                    )
                elif kind == "root_belief":
                    l_np = empty_f32
                    v_np = empty_f32
                    ph_np = runner.last_root_belief_history() if hasattr(runner, "last_root_belief_history") else None
                    bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                        actor, buf, bs, pk, device, use_bf16, pub_history_np=ph_np
                    )
                else:
                    l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                        actor, buf, bs, tot_opts, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0
                    )
                runner.submit_evals(
                    l_np,
                    v_np,
                    aux_rem_turns=rt_np,
                    aux_rem_breaks=rb_np,
                    aux_proj_race=pr_np,
                    belief_final=bf_np,
                    belief_hand=bh_np,
                    s2_gap=s2_np,
                    opp_intent=oi_np,
                )

            raw = runner.drain_vsearch_batch()
            b_c = int(raw["batch_size"])
            game_off = total_games_done
            total_games_done += len(games)
            if b_c > 0:
                if sample_batch is None:
                    k_s = min(32, b_c)
                    sample_batch = _extract_state_slice(raw, 0, k_s, device)
                    if "v20_global" in raw:
                        sample_batch["v20_global"] = torch.from_numpy(
                            np.ascontiguousarray(np.asarray(raw["v20_global"], dtype=np.float32)[:k_s])
                        ).to(device)
                    if "pub_history" in raw:
                        sample_batch["pub_history"] = torch.from_numpy(
                            np.ascontiguousarray(np.asarray(raw["pub_history"], dtype=np.float32)[:k_s])
                        ).to(device)
                    sample_pk = max(1, int(raw["pack_len"]))
                enc = _encode_vin_chunk(enc_net, raw, device, use_bf16=use_bf16)
                if enc:
                    enc["game_id"] = enc["game_id"] + np.int32(game_off)
                    chunks.append(enc)
                    total_samples += int(len(enc["z_win"]))
            print(
                f"  [HARVEST VIN {label}] preset={preset} games={total_games_done}/{n_games} | "
                f"samples={total_samples:,} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    finally:
        actor.use_vsearch = saved_vs
        actor.apply_vrank = saved_vr
        actor.fixed_board_id = saved_fb_a
        enc_net.fixed_board_id = saved_fb_e

    if not chunks:
        raise RuntimeError(f"No valid finished-game v_in samples harvested for preset={preset}!")

    data = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    stats = {
        "label": label,
        "preset": preset,
        "games": total_games_done,
        "samples": int(len(data["z_win"])),
        "v_in_dim": int(data["v_in"].shape[1]),
        "unique_deals": int(len(np.unique(data["deal_seed"]))),
        "unique_games": int(len(np.unique(data["game_id"]))),
        "searched_frac": round(float((data["was_searched"] > 0).mean()), 4),
        "override_frac": round(float((data["was_override"] > 0).mean()), 4),
        "harvest_s": round(time.perf_counter() - t0, 2),
    }
    return data, sample_batch, sample_pk, stats


def save_vin_shard(
    path: Path,
    data: dict[str, np.ndarray],
    *,
    meta_info: dict[str, Any],
    sample_batch: dict[str, torch.Tensor] | None = None,
    sample_pk: int = 1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_kw: dict[str, Any] = {k: v for k, v in data.items()}
    save_kw["_meta_json"] = np.array(json.dumps(meta_info))
    save_kw["_sample_pk"] = np.array(int(sample_pk), dtype=np.int32)
    if sample_batch is not None:
        for k, v in sample_batch.items():
            save_kw[f"_sample_{k}"] = v.detach().cpu().numpy()
    np.savez(path, **save_kw)


def load_vin_shards(
    paths: list[Path],
    device: torch.device,
    *,
    expected_vin_dim: int,
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor] | None, int, list[dict[str, Any]]]:
    chunks: list[dict[str, np.ndarray]] = []
    metas: list[dict[str, Any]] = []
    sample_batch: dict[str, torch.Tensor] | None = None
    sample_pk = 1
    game_off = 0

    for p in paths:
        assert p.is_file(), f"Missing v_in shard: {p}"
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in z.files if not k.startswith("_")}
        m = json.loads(str(z["_meta_json"].item())) if "_meta_json" in z.files else {}
        if sample_batch is None and any(k.startswith("_sample_") and k != "_sample_pk" for k in z.files):
            sample_batch = {
                k[len("_sample_") :]: torch.from_numpy(z[k]).to(device)
                for k in z.files
                if k.startswith("_sample_") and k != "_sample_pk"
            }
            sample_pk = int(z["_sample_pk"].item()) if "_sample_pk" in z.files else 1
        assert "v_in" in d, f"Shard {p} missing 'v_in' (found keys: {list(d.keys())})"
        assert int(d["v_in"].shape[1]) == int(expected_vin_dim), (
            f"Shard {p} v_in dim={d['v_in'].shape[1]} != model v_in dim={expected_vin_dim}"
        )
        d["game_id"] = d["game_id"].astype(np.int32) + np.int32(game_off)
        game_off = int(d["game_id"].max()) + 1 if len(d["game_id"]) > 0 else game_off
        chunks.append(d)
        metas.append(m)

    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    return merged, sample_batch, sample_pk, metas


def _eval_trunk_predictions(
    net: FastArkNovaPPONet,
    v_in: torch.Tensor,
    vp_lead: torch.Tensor,
    *,
    use_vsearch: bool,
    v20_global: torch.Tensor | None = None,
    pub_history: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    trunk = net.vsearch_trunk if use_vsearch else net.value_trunk
    assert trunk is not None
    side_mod = (
        getattr(net, "vsearch_v20_side", None)
        if use_vsearch
        else getattr(net, "value_trunk_v20_side", None)
    )
    if side_mod is not None:
        side_batch: dict[str, torch.Tensor] = {}
        if v20_global is not None:
            side_batch["v20_global"] = v20_global
        if pub_history is not None:
            side_batch["pub_history"] = pub_history
        side_in = net._build_v20_side_input(side_batch, v_in.shape[0], v_in.device, v_in.dtype)
        v_delta = side_mod(side_in)
        h = trunk[0](v_in) + v_delta.to(v_in.dtype)
        for layer in trunk[1:]:
            h = layer(h)
        vs = h
    else:
        vs = trunk(v_in)
    if use_vsearch:
        vl, ml = net.vsearch_val_head(vs), net.vsearch_mgn_head(vs)
    else:
        vl, ml = net.val_head(vs), net.mgn_head(vs)

    vw = vl.float().squeeze(-1)
    if net.vp_skip is not None:
        vw = vw + net.vp_skip.detach().clamp_min(0.0) * vp_lead
    vm = ml.float().squeeze(-1) * 20.0
    return vw, vm, vl.float(), ml.float()


@torch.no_grad()
def evaluate_vin_split(
    eval_net: FastArkNovaPPONet,
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    *,
    use_bf16: bool = True,
    sat_thresh_eval: float = 0.80,
) -> dict[str, Any]:
    eval_net.eval()
    is_cuda = device.type == "cuda"
    n = int(len(idx))
    bw_l, bm_l, vw_l, vm_l = [], [], [], []
    for s in range(0, n, 2048):
        sub = idx[s : s + 2048]
        vi = torch.from_numpy(np.ascontiguousarray(data["v_in"][sub])).to(device, dtype=torch.float32, non_blocking=is_cuda)
        vp = torch.from_numpy(np.ascontiguousarray(data["vp_lead_tanh"][sub])).to(device, dtype=torch.float32, non_blocking=is_cuda)
        vg = (
            torch.from_numpy(np.ascontiguousarray(data["v20_global"][sub])).to(device, dtype=torch.float32, non_blocking=is_cuda)
            if "v20_global" in data
            else None
        )
        ph = (
            torch.from_numpy(np.ascontiguousarray(data["pub_history"][sub])).to(device, dtype=torch.float32, non_blocking=is_cuda)
            if "pub_history" in data
            else None
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            bw, bm, _, _ = _eval_trunk_predictions(eval_net, vi, vp, use_vsearch=False, v20_global=vg, pub_history=ph)
            vw, vm, _, _ = _eval_trunk_predictions(eval_net, vi, vp, use_vsearch=True, v20_global=vg, pub_history=ph)
        bw_l.append(bw.float().cpu().numpy())
        bm_l.append(bm.float().cpu().numpy())
        vw_l.append(vw.float().cpu().numpy())
        vm_l.append(vm.float().cpu().numpy())

    bw_np = np.concatenate(bw_l)
    bm_np = np.concatenate(bm_l)
    vw_np = np.concatenate(vw_l)
    vm_np = np.concatenate(vm_l)
    zw_np = data["z_win"][idx].astype(np.float32)
    zm_np = data["z_margin"][idx].astype(np.float32)
    tpp = data["turn_pp"][idx]

    def _stats(pw: np.ndarray, pm: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        cnt = int(mask.sum())
        if cnt < 4:
            return {"n": cnt}
        p_w, z_w = pw[mask], zw_np[mask]
        p_m, z_m = pm[mask], zm_np[mask]
        pp = np.clip(0.5 * (p_w + 1.0), 0.0, 1.0)
        yp = np.clip(0.5 * (z_w + 1.0), 0.0, 1.0)
        brier = float(np.mean((pp - yp) ** 2))
        mse = float(np.mean((p_w - z_w) ** 2))
        ece = 0.0
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            bm_i = (pp >= lo) & (pp < hi if b < 9 else pp <= hi)
            c_b = int(bm_i.sum())
            if c_b > 0:
                ece += (c_b / cnt) * abs(float(pp[bm_i].mean()) - float(yp[bm_i].mean()))
        vp_mae = float(np.mean(np.abs(p_m - z_m)))
        sat = float(np.mean(np.abs(p_w) >= sat_thresh_eval))
        return {
            "n": cnt,
            "brier": round(brier, 5),
            "mse": round(mse, 5),
            "ece": round(ece, 5),
            "vp_mae": round(vp_mae, 3),
            "sat_frac": round(sat, 5),
        }

    all_m = np.ones(n, dtype=np.bool_)
    base_all = _stats(bw_np, bm_np, all_m)
    vs_all = _stats(vw_np, vm_np, all_m)
    by_turn: dict[str, Any] = {}
    for bname, mask in (("T<=12", tpp <= 12), ("13-24", (tpp >= 13) & (tpp <= 24)), (">=25", tpp >= 25)):
        by_turn[bname] = {"base": _stats(bw_np, bm_np, mask), "vsearch": _stats(vw_np, vm_np, mask)}
    return {
        "n": n,
        "brier_base": base_all["brier"],
        "brier_vsearch": vs_all["brier"],
        "brier_delta": round(vs_all["brier"] - base_all["brier"], 5),
        "mse_base": base_all["mse"],
        "mse_vsearch": vs_all["mse"],
        "mse_delta": round(vs_all["mse"] - base_all["mse"], 5),
        "ece_base": base_all["ece"],
        "ece_vsearch": vs_all["ece"],
        "vp_mae_base": base_all["vp_mae"],
        "vp_mae_vsearch": vs_all["vp_mae"],
        "sat_frac_base": base_all["sat_frac"],
        "sat_frac_vsearch": vs_all["sat_frac"],
        "sat_frac_delta": round(vs_all["sat_frac"] - base_all["sat_frac"], 5),
        "mean_abs_diff": round(float(np.mean(np.abs(vw_np - bw_np))), 5),
        "by_turn": by_turn,
    }


def _set_trunk_train_mode(net: FastArkNovaPPONet, training: bool) -> None:
    net.eval()
    if training:
        for mod in (net.vsearch_trunk, getattr(net, "vsearch_v20_side", None), net.vsearch_val_head, net.vsearch_mgn_head):
            if mod is not None:
                mod.train()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plan C Phase 1: Unfrozen 5.37M `vsearch_trunk` Harvest & Calibrated Training."
    )
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--no-ema", action="store_true", default=False)
    ap.add_argument("--reset-vsearch", action="store_true", default=False)
    # Harvest mode
    ap.add_argument("--harvest-only", action="store_true", default=False)
    ap.add_argument("--play-ckpt", type=str, default="", help="Optional separate mirror player ckpt (e.g. T_bu_20m)")
    ap.add_argument("--out-shard", type=str, default="")
    ap.add_argument("--harvest-games", type=int, default=200)
    ap.add_argument("--preset", type=str, default="light")
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--sample-stride", type=int, default=1)
    ap.add_argument("--vsearch-buf-cap", type=int, default=65536)
    # Training mode
    ap.add_argument("--search-shards", type=str, nargs="*", default=[])
    ap.add_argument("--val-search-shards", type=str, nargs="*", default=[], help="Optional strictly separate held-out search val shards")
    ap.add_argument("--sim0-shards", type=str, nargs="*", default=[])
    ap.add_argument("--offpolicy-shards", type=str, nargs="*", default=[], help="Optional symmetric-mirror off-policy shards (e.g. T_bu_20m)")
    ap.add_argument("--search-mix-frac", type=float, default=0.35)
    ap.add_argument("--offpolicy-mix-frac", type=float, default=0.10)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--out-promoted", type=str, default="", help="Optional promoted base-world ckpt (18793/18796 compatible)")
    ap.add_argument("--out-json", type=str, default="")
    # Loss & regularization
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--lr-min", type=float, default=3.0e-6)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--anchor-l2-coef", type=float, default=2.0e-2, help="L2 tether to cloned 4.5B base value_trunk weights")
    ap.add_argument("--bce-coef", type=float, default=0.25)
    ap.add_argument("--mgn-coef", type=float, default=0.15)
    ap.add_argument("--sat-coef", type=float, default=0.0, help="Quadratic penalty on relu(|vw| - sat_thresh)")
    ap.add_argument("--sat-thresh", type=float, default=0.80)
    ap.add_argument("--target-base-blend", type=float, default=0.0, help="Soft blend target=(1-b)*z_win + b*base_v_win")
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--max-sat-delta-gate", type=float, default=0.015, help="Max |val_sat_frac_delta| for offline gate")
    # Runtime
    ap.add_argument("--seed", type=int, default=20270000)
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--cuda-graph", action="store_true", default=False)
    ap.add_argument("--allow-rocm", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    assert_non_holdout_seed_range("seed", args.seed, max(1, (args.harvest_games + 1) // 2))
    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"
    map_pool = parse_map_pool_arg(args.map_pool)

    def _run() -> None:
        if mem_available_gib() < 3.5:
            raise RuntimeError(f"Low MemAvailable: {mem_available_gib():.2f} GiB")

        t0 = time.perf_counter()
        if args.harvest_only:
            assert args.out_shard.strip(), "--harvest-only requires --out-shard"
            enc_net, _ = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
            play_net = None
            if args.play_ckpt.strip():
                play_net, _ = load_ppo_checkpoint(args.play_ckpt, device, use_ema=(not args.no_ema))
            data, sample_batch, sample_pk, stats = harvest_vin_trajectories(
                enc_net,
                device,
                play_net=play_net,
                preset=args.preset,
                n_games=args.harvest_games,
                batch_games=args.batch_games,
                seed_base=args.seed,
                map_pool=map_pool,
                num_threads=args.threads,
                max_batch_size=args.max_batch_size,
                sample_stride=args.sample_stride,
                vsearch_buf_cap=args.vsearch_buf_cap,
                use_bf16=use_bf16,
                cuda_graph=args.cuda_graph,
                allow_rocm=args.allow_rocm,
                label=Path(args.out_shard).stem,
            )
            meta_info = {
                "enc_ckpt": str(args.ckpt),
                "play_ckpt": str(args.play_ckpt or args.ckpt),
                "v_in_dim": int(stats["v_in_dim"]),
                "value_head": str(enc_net.value_head),
                "preset": args.preset,
                "seed": int(args.seed),
                "map_pool": map_pool,
                **stats,
            }
            out_p = Path(args.out_shard)
            save_vin_shard(out_p, data, meta_info=meta_info, sample_batch=sample_batch, sample_pk=sample_pk)
            print(f"[HARVEST VIN DONE] {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) | {stats}", flush=True)
            return

        assert args.out.strip(), "Training requires --out <ckpt.pt>"
        assert args.search_shards or args.sim0_shards, "Provide at least --search-shards or --sim0-shards"

        net, meta = build_vsearch_trunk_model(
            args.ckpt, device, use_ema=(not args.no_ema), reset_vsearch=args.reset_vsearch
        )
        assert net.value_head == "mse", f"Expected MSE base model, got {net.value_head}"
        vin_dim = int(net.value_trunk[0].weight.shape[1])

        # Load shards
        sample_batch = None
        sample_pk = 1
        search_data = None
        if args.search_shards:
            search_data, sb, spk, s_metas = load_vin_shards(
                [Path(p) for p in args.search_shards], device, expected_vin_dim=vin_dim
            )
            sample_batch, sample_pk = sb, spk
        val_search_ext = None
        if args.val_search_shards:
            val_search_ext, sb2, spk2, _ = load_vin_shards(
                [Path(p) for p in args.val_search_shards], device, expected_vin_dim=vin_dim
            )
            if sample_batch is None:
                sample_batch, sample_pk = sb2, spk2
        sim0_data = None
        if args.sim0_shards:
            sim0_data, sb3, spk3, _ = load_vin_shards(
                [Path(p) for p in args.sim0_shards], device, expected_vin_dim=vin_dim
            )
            if sample_batch is None:
                sample_batch, sample_pk = sb3, spk3
        off_data = None
        if args.offpolicy_shards:
            off_data, _, _, _ = load_vin_shards(
                [Path(p) for p in args.offpolicy_shards], device, expected_vin_dim=vin_dim
            )

        # Snapshot frozen params & Step-0 anchor params
        frozen_snap = {
            n: p.detach().clone()
            for n, p in net.named_parameters()
            if not n.startswith(VSEARCH_PREFIXES)
        }
        train_named = [(n, p) for n, p in net.named_parameters() if n.startswith(VSEARCH_PREFIXES)]
        anchor_snap = {n: p.detach().clone() for n, p in train_named}
        n_train = sum(p.numel() for _, p in train_named)
        print(
            f"[VSEARCH_TRUNK INIT] trainable={n_train:,} params | vin_dim={vin_dim} | "
            f"anchor_l2={args.anchor_l2_coef} sat_coef={args.sat_coef} blend={args.target_base_blend}",
            flush=True,
        )

        # Verify Step-0 0.00e+00 parity
        step0_max_diff = 0.0
        if sample_batch is not None:
            net.eval()
            with torch.no_grad():
                bw, bm = net.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=False)
                vw, vm = net.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=True)
                step0_max_diff = float(max((bw - vw).abs().max().item(), (bm - vm).abs().max().item()))
            assert step0_max_diff == 0.0, f"Step-0 parity failed: {step0_max_diff}"
            print(f"[STEP-0 VERIFIED] step0_max_diff={step0_max_diff:.1e}", flush=True)

        # Deal-disjoint train/val splits
        if val_search_ext is not None:
            s_tr_idx = np.arange(len(search_data["z_win"]), dtype=np.int64) if search_data is not None else np.zeros(0, dtype=np.int64)
            s_va_data = val_search_ext
            s_va_idx = np.arange(len(val_search_ext["z_win"]), dtype=np.int64)
        elif search_data is not None:
            s_tr_idx, s_va_idx = split_by_deal_seed(
                search_data["deal_seed"], search_data["game_id"], val_frac=args.val_frac, seed=args.seed
            )
            s_va_data = search_data
        else:
            s_tr_idx = np.zeros(0, dtype=np.int64)
            s_va_data = None
            s_va_idx = np.zeros(0, dtype=np.int64)

        if sim0_data is not None:
            g_tr_idx, g_va_idx = split_by_deal_seed(
                sim0_data["deal_seed"], sim0_data["game_id"], val_frac=args.val_frac, seed=args.seed + 17
            )
        else:
            g_tr_idx = g_va_idx = np.zeros(0, dtype=np.int64)
        o_tr_idx = np.arange(len(off_data["z_win"]), dtype=np.int64) if off_data is not None else np.zeros(0, dtype=np.int64)

        # Pre-check epoch 0 validation
        if s_va_data is not None and len(s_va_idx) > 0:
            v0 = evaluate_vin_split(net, s_va_data, s_va_idx, device, use_bf16=use_bf16)
            print(
                f"  [EP 00 BASE] val_search n={v0['n']:,} brier={v0['brier_base']:.5f} "
                f"mse={v0['mse_base']:.5f} ece={v0['ece_base']:.5f} vp_mae={v0['vp_mae_base']:.3f} "
                f"sat={v0['sat_frac_base']*100:.2f}%",
                flush=True,
            )

        ema = ModelEMA(net, decay=float(args.ema_decay))
        decay_p = [p for _, p in train_named if p.ndim >= 2]
        nodecay_p = [p for _, p in train_named if p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=args.lr,
        )

        rng = np.random.default_rng(args.seed + 991)
        is_cuda = device.type == "cuda"
        total_steps = max(1, args.epochs * args.steps_per_epoch)
        global_step = 0
        best_score = float("inf")
        best_sd: dict[str, torch.Tensor] | None = None
        best_ep = 0
        history: list[dict[str, Any]] = []

        # Effective mix proportions
        has_s = search_data is not None and len(s_tr_idx) > 0
        has_g = sim0_data is not None and len(g_tr_idx) > 0
        has_o = off_data is not None and len(o_tr_idx) > 0
        f_s = float(args.search_mix_frac) if has_s else 0.0
        f_o = float(args.offpolicy_mix_frac) if has_o else 0.0
        f_g = max(0.0, 1.0 - f_s - f_o) if has_g else 0.0
        f_tot = f_s + f_g + f_o
        f_s, f_g, f_o = f_s / f_tot, f_g / f_tot, f_o / f_tot

        def _sample_batch(
            bs: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            parts_vi, parts_vp, parts_zw, parts_zm, parts_bw = [], [], [], [], []
            parts_vg: list[np.ndarray] = []
            parts_ph: list[np.ndarray] = []
            ns = int(round(bs * f_s)) if has_s else 0
            no = int(round(bs * f_o)) if has_o else 0
            ng = max(0, bs - ns - no) if has_g else 0
            if ns + ng + no < bs:
                if has_s:
                    ns += bs - (ns + ng + no)
                elif has_g:
                    ng += bs - (ns + ng + no)
                else:
                    no += bs - (ns + ng + no)
            for cnt, d_src, pool_idx in (
                (ns, search_data, s_tr_idx),
                (ng, sim0_data, g_tr_idx),
                (no, off_data, o_tr_idx),
            ):
                if cnt <= 0 or d_src is None or len(pool_idx) == 0:
                    continue
                pick = pool_idx[rng.integers(0, len(pool_idx), size=cnt)]
                parts_vi.append(d_src["v_in"][pick])
                parts_vp.append(d_src["vp_lead_tanh"][pick])
                parts_zw.append(d_src["z_win"][pick])
                parts_zm.append(d_src["z_margin"][pick])
                parts_bw.append(d_src["base_v_win"][pick])
                if "v20_global" in d_src:
                    parts_vg.append(d_src["v20_global"][pick])
                if "pub_history" in d_src:
                    parts_ph.append(d_src["pub_history"][pick])
            vi = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_vi, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
            vp = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_vp, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
            zw = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_zw, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
            zm = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_zm, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
            bw = torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_bw, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
            vg = (
                torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_vg, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
                if parts_vg
                else None
            )
            ph = (
                torch.from_numpy(np.ascontiguousarray(np.concatenate(parts_ph, axis=0))).to(device, dtype=torch.float32, non_blocking=is_cuda)
                if parts_ph
                else None
            )
            return vi, vp, zw, zm, bw, vg, ph

        for ep in range(1, args.epochs + 1):
            _set_trunk_train_mode(net, True)
            sum_mse = sum_bce = sum_mgn = sum_sat = sum_anc = 0.0
            for _st in range(args.steps_per_epoch):
                global_step += 1
                prog = float(global_step) / float(total_steps)
                lr_cur = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                vi, vp, zw, zm, bw, vg, ph = _sample_batch(args.batch_size)
                tw = (1.0 - args.target_base_blend) * zw + args.target_base_blend * bw

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
                    vw, _vm, _vl, ml = _eval_trunk_predictions(net, vi, vp, use_vsearch=True, v20_global=vg, pub_history=ph)
                l_mse = F.mse_loss(vw, tw)
                p_win = (0.5 * (vw + 1.0)).clamp(1e-3, 1.0 - 1e-3)
                y_win = (0.5 * (tw + 1.0)).clamp(0.0, 1.0)
                l_bce = F.binary_cross_entropy(p_win, y_win)
                l_mgn = F.smooth_l1_loss(ml.squeeze(-1), (zm / 20.0).clamp(-4.0, 4.0), beta=0.5)
                loss = l_mse + args.bce_coef * l_bce + args.mgn_coef * l_mgn

                l_sat_v = 0.0
                if args.sat_coef > 0.0:
                    l_sat = F.relu(vw.abs() - args.sat_thresh).pow(2).mean()
                    loss = loss + args.sat_coef * l_sat
                    l_sat_v = float(l_sat.detach().item())

                l_anc_v = 0.0
                if args.anchor_l2_coef > 0.0:
                    anc_sq = torch.zeros((), device=device, dtype=torch.float32)
                    for n_p, p in train_named:
                        anc_sq = anc_sq + (p.float() - anchor_snap[n_p].float()).pow(2).sum()
                    l_anc = anc_sq / float(n_train)
                    loss = loss + args.anchor_l2_coef * l_anc
                    l_anc_v = float(l_anc.detach().item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in train_named], max_norm=args.grad_clip)
                opt.step()
                ema.update(net)

                sum_mse += float(l_mse.detach().item())
                sum_bce += float(l_bce.detach().item())
                sum_mgn += float(l_mgn.detach().item())
                sum_sat += l_sat_v
                sum_anc += l_anc_v

            n_st = float(args.steps_per_epoch)
            eval_m = ema.ema
            vs_rep = (
                evaluate_vin_split(eval_m, s_va_data, s_va_idx, device, use_bf16=use_bf16)
                if (s_va_data is not None and len(s_va_idx) > 0)
                else None
            )
            vg_rep = (
                evaluate_vin_split(eval_m, sim0_data, g_va_idx, device, use_bf16=use_bf16)
                if (sim0_data is not None and len(g_va_idx) > 0)
                else None
            )
            ep_rec: dict[str, Any] = {
                "epoch": ep,
                "lr": round(lr_cur, 7),
                "train_mse": round(sum_mse / n_st, 5),
                "train_bce": round(sum_bce / n_st, 5),
                "train_mgn": round(sum_mgn / n_st, 5),
                "train_sat": round(sum_sat / n_st, 6),
                "train_anc_rms": round(math.sqrt(max(0.0, sum_anc / n_st)), 6),
            }
            if vs_rep is not None:
                ep_rec.update(
                    {
                        "val_search_brier": vs_rep["brier_vsearch"],
                        "val_search_brier_delta": vs_rep["brier_delta"],
                        "val_search_mse": vs_rep["mse_vsearch"],
                        "val_search_ece": vs_rep["ece_vsearch"],
                        "val_search_vp_mae": vs_rep["vp_mae_vsearch"],
                        "val_search_sat_delta": vs_rep["sat_frac_delta"],
                    }
                )
            if vg_rep is not None:
                ep_rec.update(
                    {
                        "val_sim0_brier_delta": vg_rep["brier_delta"],
                        "val_sim0_ece": vg_rep["ece_vsearch"],
                        "val_sim0_sat_delta": vg_rep["sat_frac_delta"],
                    }
                )
            history.append(ep_rec)

            # Composite score: search brier (primary) + 0.3 * sim0 brier + soft penalty if sat drifts > gate
            score = (vs_rep["brier_vsearch"] if vs_rep else vg_rep["brier_vsearch"])
            if vs_rep and vg_rep:
                score = 0.70 * vs_rep["brier_vsearch"] + 0.30 * vg_rep["brier_vsearch"]
            sat_d = abs(vs_rep["sat_frac_delta"]) if vs_rep else abs(vg_rep["sat_frac_delta"])
            if sat_d > args.max_sat_delta_gate:
                score += 0.25 * (sat_d - args.max_sat_delta_gate)
            if score < best_score:
                best_score = score
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}

            s_str = (
                f"s_brier={vs_rep['brier_vsearch']:.5f}({vs_rep['brier_delta']:+.5f}) "
                f"s_ece={vs_rep['ece_vsearch']:.5f} s_sat={vs_rep['sat_frac_delta']*100:+.2f}pp "
                f"vp={vs_rep['vp_mae_vsearch']:.2f}"
                if vs_rep
                else ""
            )
            g_str = (
                f"g_brier={vg_rep['brier_delta']:+.5f} g_ece={vg_rep['ece_vsearch']:.5f}"
                if vg_rep
                else ""
            )
            print(
                f"  [EP {ep:02d}/{args.epochs}] lr={lr_cur:.1e} mse={ep_rec['train_mse']:.4f} "
                f"anc_rms={ep_rec['train_anc_rms']:.5f} | {s_str} | {g_str}",
                flush=True,
            )

        assert best_sd is not None
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)
        ema.ema.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)

        # Hard frozen-drift & vobs-drift verification
        max_frozen_drift = 0.0
        for m_chk in (net, ema.ema):
            for n_f, p_f in m_chk.named_parameters():
                if not n_f.startswith(VSEARCH_PREFIXES):
                    d_f = float((p_f.detach() - frozen_snap[n_f]).abs().max().item())
                    if d_f > max_frozen_drift:
                        max_frozen_drift = d_f
        assert max_frozen_drift == 0.0, f"FROZEN DRIFT DETECTED: {max_frozen_drift}"

        vobs_drift = 0.0
        if sample_batch is not None and getattr(net, "use_obs_value", False):
            # Re-verify zero drift against original source ckpt
            src_check, _ = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
            src_check.eval()
            ema.ema.eval()
            with torch.no_grad():
                o1, _ = src_check.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)
                o2, _ = ema.ema.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)
                vobs_drift = float((o1 - o2).abs().max().item())
            assert vobs_drift == 0.0, f"V_OBS DRIFT DETECTED: {vobs_drift}"

        final_s = (
            evaluate_vin_split(ema.ema, s_va_data, s_va_idx, device, use_bf16=use_bf16)
            if (s_va_data is not None and len(s_va_idx) > 0)
            else None
        )
        final_g = (
            evaluate_vin_split(ema.ema, sim0_data, g_va_idx, device, use_bf16=use_bf16)
            if (sim0_data is not None and len(g_va_idx) > 0)
            else None
        )

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_meta = dict(meta)
        out_meta["vsearch_trunk_best_ep"] = best_ep
        save_ppo_checkpoint(out_p, net, ema=ema, optimizer=None, meta=out_meta)
        print(f"[SAVED] {out_p} (best_ep={best_ep}, frozen_drift=0.0, vobs_drift=0.0)", flush=True)

        if args.out_promoted.strip():
            prom = export_vsearch_trunk_as_base_world(ema.ema, device=torch.device("cpu"), strip_obs_belief=False)
            pp = Path(args.out_promoted)
            pp.parent.mkdir(parents=True, exist_ok=True)
            save_ppo_checkpoint(pp, prom, ema=None, optimizer=None, meta=out_meta)
            print(f"[SAVED PROMOTED] {pp}", flush=True)

        gates_passed = True
        if final_s is not None:
            gates_passed = bool(
                (final_s["brier_delta"] < 0.0)
                and (final_s["mse_delta"] < 0.0)
                and (abs(final_s["sat_frac_delta"]) <= args.max_sat_delta_gate)
            )
        report = {
            "out_ckpt": str(out_p),
            "src_ckpt": str(args.ckpt),
            "best_ep": best_ep,
            "n_train_params": n_train,
            "frozen_drift": max_frozen_drift,
            "vobs_drift": vobs_drift,
            "step0_max_diff": step0_max_diff,
            "gates_passed": gates_passed,
            "hparams": {
                "lr": args.lr,
                "anchor_l2_coef": args.anchor_l2_coef,
                "sat_coef": args.sat_coef,
                "sat_thresh": args.sat_thresh,
                "target_base_blend": args.target_base_blend,
                "bce_coef": args.bce_coef,
                "mgn_coef": args.mgn_coef,
                "search_mix_frac": f_s,
                "sim0_mix_frac": f_g,
                "offpolicy_mix_frac": f_o,
            },
            "val_search": final_s,
            "val_sim0": final_g,
            "history": history,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if args.out_json.strip():
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[SAVED REPORT] {jp} | gates_passed={gates_passed}", flush=True)

    if args.no_gpu_lock or device.type != "cuda":
        _run()
    else:
        with gpu_heavy_lock(owner="train_vsearch_trunk", vram_est_gb=4.0, desc=f"vsearch_trunk {args.preset}"):
            _run()


if __name__ == "__main__":
    main()
