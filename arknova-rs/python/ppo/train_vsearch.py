#!/usr/bin/env python3
r"""M2 — Search-Game Outcome-Calibrated Value Head (`train_vsearch.py`).

Attaches dedicated `vsearch_*` heads (`vsearch_val_head`, `vsearch_mgn_head`, optional zero-init
residual `vsearch_res_mlp`) onto a 100.000000%-frozen champion checkpoint (`ema_2400M.pt` or
`ema_4500M.pt` / `ema_*_multihead*.pt`):
  - `vsearch_val_head` & `vsearch_mgn_head` are clone-initialized from base `val_head`/`mgn_head`.
  - `vsearch_res_mlp` final layer is zero-initialized (`v_state + 0.0 === v_state`).
  - Step-0 parity vs base `V_world` is exact `0.00e+00` on BOTH `v_win` and `v_mgn`!

Supports:
  1. Sharded parallel harvesting (`--harvest-only --out-shard <path.npz|.pt> --harvest-games N --seed S
     --preset v43_fast|v6_fast|v6_titan|m0b|greedy ...`) so local RX 9070 and Colab L4 can harvest
     5,000+ search games in parallel.
  2. Multi-shard training (`--train-from-shards <paths...> --sim0-mix-games 1000 --out <ema_vsearch.pt>
     --out-vobs-only <stripped.pt> --out-json <report.json>`) mixing `70%` search-game states + `30%`
     0-sim anti-forgetting states on EXACT real game outcomes (`z_win`, `z_margin`), with `sat_coef=0.0`!
  3. Single-command combined harvest+train mode (when neither `--harvest-only` nor `--train-from-shards`
     is specified).

Hard Offline Gates (ALL MUST PASS before Search H2H):
  1. `frozen_drift == 0.0` (on BOTH `net` & `ema.ema`, 100% backbone/policy/base-val/`obs_*` frozen!).
  2. `vobs_drift == 0.0` (if `use_obs_value`).
  3. `step0_max_diff == 0.0` (BOTH `v_win` & `v_mgn` before training).
  4. `val_search_brier_vsearch < val_search_brier_base` AND `val_search_mse_vsearch < val_search_mse_base`.
  5. `abs(val_sat_frac_delta) <= 0.005` (`<= 0.5pp`, preventing Plan 3a's compression bug!).
  6. 100% deal-disjoint (`deal_seed`) 90/10 train/val split + Sacred Holdout range `[20261200, 20262500]`
     strictly forbidden.
"""
from __future__ import annotations

import argparse
import inspect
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
    hl_gauss_targets,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_ppo import mem_available_gib, parse_map_pool_arg
from python.ppo.train_sibling_vrank import assert_non_holdout_seed_range, split_by_deal_seed
from python.search.cuda_graph_policy import CudaGraphPolicyRunner
from python.search.run_macro_v5 import (
    _forward_packed_policy_only,
    _forward_packed_policy_value,
    _forward_packed_root_belief,
    _forward_packed_value_only,
    build_v5_macro_spec,
    run_macro_v5_h2h,
)

configure_rocm_sdpa()

_OPT_OVERFLOW_RE = re.compile(r"M=(\d+)")
_VSEARCH_STATE_KEYS: tuple[str, ...] = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "priv_sets",
    "priv_positions",
    "priv_scalars",
)


def build_vsearch_model(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    vsearch_res_hidden: int = 256,
    vsearch_dropout: float = 0.15,
    vsearch_use_res: bool = True,
    reset_vsearch: bool = False,
) -> tuple[FastArkNovaPPONet, dict[str, Any]]:
    """Load frozen champion checkpoint and attach Step-0 `0.00e+00`-exact `vsearch_*` heads."""
    src_net, meta = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=use_ema)
    cfg = dict(src_net.cfg)
    cfg["use_vsearch"] = True
    cfg["vsearch_res_hidden"] = int(vsearch_res_hidden)
    cfg["vsearch_dropout"] = float(vsearch_dropout)
    cfg["vsearch_use_res"] = bool(vsearch_use_res)

    net = FastArkNovaPPONet(**cfg)
    src_sd = src_net.state_dict()
    dst_sd = net.state_dict()
    load_sd: dict[str, torch.Tensor] = {}
    had_existing_vsearch = False

    for k, v in src_sd.items():
        if k.startswith(VSEARCH_PREFIXES):
            if (not reset_vsearch) and k in dst_sd and tuple(v.shape) == tuple(dst_sd[k].shape):
                load_sd[k] = v
                had_existing_vsearch = True
            continue
        assert k in dst_sd, f"Unexpected non-vsearch key in source checkpoint: {k}"
        assert tuple(v.shape) == tuple(dst_sd[k].shape), (
            f"Frozen backbone shape mismatch on {k}: src={tuple(v.shape)} vs dst={tuple(dst_sd[k].shape)}"
        )
        load_sd[k] = v

    incompat = net.load_state_dict(load_sd, strict=False)
    assert not incompat.unexpected_keys, f"Unexpected keys building vsearch net: {incompat.unexpected_keys}"
    for k in incompat.missing_keys:
        assert k.startswith(VSEARCH_PREFIXES), f"Non-vsearch missing key: {k}"

    if not had_existing_vsearch:
        # Clone loaded base `val_head`/`mgn_head` -> `vsearch_*` and zero-init `vsearch_res_mlp[-1]`!
        net.init_vsearch_from_base()

    net = net.to(device)
    net.use_vsearch = True
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(VSEARCH_PREFIXES))
    return net, meta


def _resolve_harvest_spec(
    preset: str,
    *,
    max_seats: int,
    v18_housing: bool,
) -> dict[str, Any]:
    """Resolve `v43_fast`, `v6_fast`, `v6_titan`, `v6_full`, `m0b`, `light`, `greedy`, etc."""
    p = preset.strip().lower()
    if p == "v6_full":
        p = "v6_fast"
    try:
        return build_v5_macro_spec(
            preset=p,
            max_seats=max_seats,
            v18_housing=v18_housing,
            obs_value=False,
            overrides={"time_budget_ms": 0} if p != "greedy" else None,
        )
    except ValueError:
        # Clean fallback if v6 presets aren't registered yet in build_v5_macro_spec
        if p in ("v6_fast", "v6_titan"):
            base_p = "v43_titan" if p == "v6_titan" else "e0"
            return build_v5_macro_spec(
                preset=base_p,
                max_seats=max_seats,
                v18_housing=v18_housing,
                obs_value=False,
                overrides={
                    "v6_setup_funnel": True,
                    "v6_expand_all_action_draft": True,
                    "v6_endgame_beam": True,
                    "v6_cond_deepen": True,
                    "time_budget_ms": 0,
                },
            )
        raise


def _extract_state_slice(raw: dict[str, Any], s: int, e: int, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in _VSEARCH_STATE_KEYS:
        arr = np.asarray(raw[k][s:e])
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        out[k] = torch.from_numpy(arr).to(device, non_blocking=(device.type == "cuda"))
    return out


@torch.no_grad()
def _encode_vsearch_chunk(
    net: FastArkNovaPPONet,
    raw: dict[str, Any],
    device: torch.device,
    *,
    use_bf16: bool,
    chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Precompute frozen `(v_state, vp_lead_tanh, base_v_win, base_v_mgn)` for all finished-game samples."""
    b_tot = int(raw["batch_size"])
    if b_tot <= 0:
        return {}
    z_win_all = np.asarray(raw["z_win"], dtype=np.float32)
    z_mgn_all = np.asarray(raw["z_margin"], dtype=np.float32)
    # Filter strictly to completed non-truncated games (`z_win` and `z_margin` finite!)
    valid = np.isfinite(z_win_all) & np.isfinite(z_mgn_all)
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) == 0:
        return {}

    pk = max(1, int(raw["pack_len"]))
    net.eval()
    is_cuda = device.type == "cuda"
    need_vps = (net.value_head == "mse") and (net.vp_skip is not None)

    vs_l, vps_l, bvw_l, bvm_l = [], [], [], []
    n_v = len(valid_idx)
    for s in range(0, n_v, chunk_size):
        sub_i = valid_idx[s : s + chunk_size]
        tb: dict[str, torch.Tensor] = {}
        for k in _VSEARCH_STATE_KEYS:
            arr = np.ascontiguousarray(np.asarray(raw[k])[sub_i])
            tb[k] = torch.from_numpy(arr).to(device, non_blocking=is_cuda)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and is_cuda)):
            cards, _ctok, inputs, _ac, _ = net._encode_state(tb, pack_len=pk)
            v_state = net._encode_value_state(tb, cards, inputs)
            vw_b, vm_b = net.value_from_logits(net.val_head(v_state), net.mgn_head(v_state), batch=tb)
            vps = net._vp_lead_tanh(tb) if need_vps else torch.zeros((len(sub_i),), dtype=torch.float32, device=device)
        vs_l.append(v_state.float().cpu().numpy().astype(np.float16))
        vps_l.append(vps.float().cpu().numpy().astype(np.float32))
        bvw_l.append(vw_b.float().cpu().numpy().astype(np.float32))
        bvm_l.append(vm_b.float().cpu().numpy().astype(np.float32))

    return {
        "v_state": np.concatenate(vs_l, axis=0),
        "vp_lead_tanh": np.concatenate(vps_l, axis=0),
        "base_v_win": np.concatenate(bvw_l, axis=0),
        "base_v_mgn": np.concatenate(bvm_l, axis=0),
        "z_win": z_win_all[valid_idx],
        "z_margin": z_mgn_all[valid_idx],
        "rem_turns": np.asarray(raw["rem_turns"], dtype=np.float32)[valid_idx],
        "rem_breaks": np.asarray(raw["rem_breaks"], dtype=np.float32)[valid_idx],
        "game_id": np.asarray(raw["game_id"], dtype=np.int32)[valid_idx],
        "deal_seed": np.asarray(raw["deal_seed"], dtype=np.uint64)[valid_idx],
        "seat": np.asarray(raw["seat"], dtype=np.uint8)[valid_idx],
        "turn_idx": np.asarray(raw["turn_idx"], dtype=np.uint16)[valid_idx],
        "turn_pp": np.asarray(raw["turn_pp"], dtype=np.uint16)[valid_idx],
        "breaks_done": np.asarray(raw["breaks_done"], dtype=np.uint16)[valid_idx],
        "was_searched": np.asarray(raw["was_searched"], dtype=np.uint8)[valid_idx],
        "was_override": np.asarray(raw["was_override"], dtype=np.uint8)[valid_idx],
        "dq_search": np.asarray(raw["dq_search"], dtype=np.float32)[valid_idx],
    }


@torch.no_grad()
def harvest_vsearch_trajectories(
    net: FastArkNovaPPONet,
    device: torch.device,
    *,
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
    label: str = "SEARCH",
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor] | None, int, dict[str, Any]]:
    """Harvest search-game or 0-sim trajectories via `MacroH2HRunner(..., record_vsearch_traj=True)`."""
    net.eval()
    saved_vs = getattr(net, "use_vsearch", False)
    saved_vr = getattr(net, "apply_vrank", False)
    saved_fb = net.fixed_board_id
    net.use_vsearch = False
    net.apply_vrank = False
    if map_pool != ["map0"]:
        net.fixed_board_id = None

    spec = _resolve_harvest_spec(
        preset, max_seats=net.max_seats, v18_housing=(net.encoder_version >= 18)
    )
    n_deals_tot = max(1, (int(n_games) + 1) // 2)
    deals_per_chunk = max(1, int(batch_games) // 2)
    eff_bs = max(64, int(max_batch_size))
    pin_mem = device.type == "cuda"
    buf = PinnedStagingBuffer(
        eff_bs,
        encoder_version=net.encoder_version,
        max_seats=net.max_seats,
        privileged=True,
        option_cap=max(65536, eff_bs * 64),
        pin_memory=pin_mem,
    )
    cg: CudaGraphPolicyRunner | None = (
        CudaGraphPolicyRunner(net, use_bf16=use_bf16, allow_rocm=allow_rocm, capture_value_graph=True)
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
                max_seats=net.max_seats,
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
                        msg = str(exc)
                        m_match = _OPT_OVERFLOW_RE.search(msg)
                        needed = int(m_match.group(1)) if m_match else (buf.option_cap * 2)
                        buf.ensure_option_cap(needed)
                if nxt is None:
                    break
                _mid, kind, bs, tot_opts, pk, _priv = nxt
                rt_np = rb_np = pr_np = bf_np = bh_np = s2_np = oi_np = None
                if kind == "policy":
                    l_np = _forward_packed_policy_only(net, buf, bs, tot_opts, pk, device, use_bf16, cg_runner=cg)
                    v_np = empty_f32
                elif kind == "value":
                    l_np = empty_f32
                    v_np, rt_np, rb_np, pr_np = _forward_packed_value_only(
                        net, buf, bs, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0, cg_runner=cg
                    )
                elif kind == "root_belief":
                    l_np = empty_f32
                    v_np = empty_f32
                    ph_np = runner.last_root_belief_history() if hasattr(runner, "last_root_belief_history") else None
                    bf_np, bh_np, s2_np, oi_np = _forward_packed_root_belief(
                        net, buf, bs, pk, device, use_bf16, pub_history_np=ph_np
                    )
                else:
                    l_np, v_np, rt_np, rb_np, pr_np = _forward_packed_policy_value(
                        net, buf, bs, tot_opts, pk, device, use_bf16, obs_only=False, leaf_mgn_w=0.15, score_scale=20.0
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
                    sample_pk = max(1, int(raw["pack_len"]))
                enc = _encode_vsearch_chunk(net, raw, device, use_bf16=use_bf16)
                if enc:
                    enc["game_id"] = enc["game_id"] + np.int32(game_off)
                    chunks.append(enc)
                    total_samples += int(len(enc["z_win"]))
            print(
                f"  [HARVEST VSEARCH {label}] preset={preset} games={total_games_done}/{n_games} | "
                f"samples={total_samples:,} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    finally:
        net.use_vsearch = saved_vs
        net.apply_vrank = saved_vr
        net.fixed_board_id = saved_fb

    if not chunks:
        raise RuntimeError(f"No valid finished-game V_search samples harvested for preset={preset}!")

    data = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    stats = {
        "preset": preset,
        "games": total_games_done,
        "samples": int(len(data["z_win"])),
        "unique_deals": int(len(np.unique(data["deal_seed"]))),
        "unique_games": int(len(np.unique(data["game_id"]))),
        "searched_frac": round(float((data["was_searched"] > 0).mean()), 4),
        "override_frac": round(float((data["was_override"] > 0).mean()), 4),
        "harvest_s": round(time.perf_counter() - t0, 2),
    }
    return data, sample_batch, sample_pk, stats


def save_vsearch_shard(
    path: Path,
    data: dict[str, np.ndarray],
    *,
    meta_info: dict[str, Any],
    sample_batch: dict[str, torch.Tensor] | None = None,
    sample_pk: int = 1,
) -> None:
    """Save compact shard as `.pt` or `.npz` (auto-selected by file suffix)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".pt":
        payload: dict[str, Any] = {
            "data": data,
            "meta": meta_info,
            "sample_pk": int(sample_pk),
        }
        if sample_batch is not None:
            payload["sample_batch_cpu"] = {k: v.detach().cpu() for k, v in sample_batch.items()}
        torch.save(payload, path)
    else:
        save_kw: dict[str, Any] = {k: v for k, v in data.items()}
        save_kw["_meta_json"] = np.array(json.dumps(meta_info))
        save_kw["_sample_pk"] = np.array(int(sample_pk), dtype=np.int32)
        if sample_batch is not None:
            for k, v in sample_batch.items():
                save_kw[f"_sample_{k}"] = v.detach().cpu().numpy()
        np.savez(path, **save_kw)


def load_vsearch_shards(
    paths: list[Path],
    device: torch.device,
    *,
    expected_state_dim: int,
    expected_value_head: str,
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor] | None, int, list[dict[str, Any]]]:
    """Load and concatenate one or more `.pt` / `.npz` shards with strict schema validation."""
    chunks: list[dict[str, np.ndarray]] = []
    metas: list[dict[str, Any]] = []
    sample_batch: dict[str, torch.Tensor] | None = None
    sample_pk = 1
    game_off = 0

    for p in paths:
        assert p.is_file(), f"Missing shard file: {p}"
        if p.suffix.lower() == ".pt":
            obj = torch.load(p, map_location="cpu", weights_only=False)
            d = {k: np.asarray(v) for k, v in obj["data"].items()}
            m = dict(obj.get("meta") or {})
            if sample_batch is None and obj.get("sample_batch_cpu"):
                sample_batch = {k: v.to(device) for k, v in obj["sample_batch_cpu"].items()}
                sample_pk = int(obj.get("sample_pk", 1))
        else:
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

        if m.get("state_dim") is not None:
            assert int(m["state_dim"]) == int(expected_state_dim), (
                f"Shard {p} state_dim={m['state_dim']} != model state_dim={expected_state_dim}"
            )
        if m.get("value_head") is not None:
            assert str(m["value_head"]) == str(expected_value_head), (
                f"Shard {p} value_head={m['value_head']} != model value_head={expected_value_head}"
            )
        assert int(d["v_state"].shape[1]) == int(expected_state_dim)
        d["game_id"] = d["game_id"].astype(np.int32) + np.int32(game_off)
        game_off = int(d["game_id"].max()) + 1 if len(d["game_id"]) > 0 else game_off
        chunks.append(d)
        metas.append(m)

    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    return merged, sample_batch, sample_pk, metas


def _eval_vsearch_predictions(
    net: FastArkNovaPPONet,
    v_state: torch.Tensor,
    vp_lead: torch.Tensor,
    *,
    use_vsearch: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(v_win, v_mgn, v_logits, m_logits)` directly from frozen `v_state`."""
    if use_vsearch:
        vl, ml = net.forward_vsearch_logits(v_state)
    else:
        vl, ml = net.val_head(v_state), net.mgn_head(v_state)

    if net.value_head == "mse":
        vw = vl.float().squeeze(-1)
        if net.vp_skip is not None:
            vw = vw + net.vp_skip.detach().clamp_min(0.0) * vp_lead
        vm = ml.float().squeeze(-1) * 20.0
    else:
        vp = F.softmax(vl.float(), dim=-1)
        mp = F.softmax(ml.float(), dim=-1)
        vw = (vp * net.val_centers).sum(dim=-1)
        vm = (mp * net.mgn_centers).sum(dim=-1)
    return vw, vm, vl.float(), ml.float()


@torch.no_grad()
def evaluate_vsearch_split(
    eval_net: FastArkNovaPPONet,
    v_state: torch.Tensor,
    vp_lead: torch.Tensor,
    z_win: torch.Tensor,
    z_mgn: torch.Tensor,
    turn_pp: np.ndarray,
    *,
    sat_thresh_eval: float = 0.80,
) -> dict[str, Any]:
    """Compute base vs `vsearch` Brier, MSE, 10-bin ECE, VP MAE, and saturation fraction on held-out states."""
    eval_net.eval()
    n = int(len(z_win))
    bw_l, bm_l, vw_l, vm_l = [], [], [], []
    for s in range(0, n, 2048):
        e = min(n, s + 2048)
        vs_c = v_state[s:e].float()
        vp_c = vp_lead[s:e]
        bw, bm, _, _ = _eval_vsearch_predictions(eval_net, vs_c, vp_c, use_vsearch=False)
        vw, vm, _, _ = _eval_vsearch_predictions(eval_net, vs_c, vp_c, use_vsearch=True)
        bw_l.append(bw.cpu().numpy())
        bm_l.append(bm.cpu().numpy())
        vw_l.append(vw.cpu().numpy())
        vm_l.append(vm.cpu().numpy())

    bw_np = np.concatenate(bw_l)
    bm_np = np.concatenate(bm_l)
    vw_np = np.concatenate(vw_l)
    vm_np = np.concatenate(vm_l)
    zw_np = z_win.cpu().numpy()
    zm_np = z_mgn.cpu().numpy()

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
    buckets = {
        "T<=12": turn_pp <= 12,
        "13-24": (turn_pp >= 13) & (turn_pp <= 24),
        ">=25": turn_pp >= 25,
    }
    by_turn = {
        k: {"base": _stats(bw_np, bm_np, m), "vsearch": _stats(vw_np, vm_np, m)}
        for k, m in buckets.items()
    }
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


def _set_vsearch_train_mode(net: FastArkNovaPPONet, training: bool) -> None:
    """Keep 100% of frozen encoder/policy/base-val/obs_* in `.eval()`; toggle ONLY `vsearch_*`."""
    net.eval()
    if training:
        for mod in (net.vsearch_val_head, net.vsearch_mgn_head, net.vsearch_res_mlp):
            if mod is not None:
                mod.train()


def _compute_vsearch_loss(
    net: FastArkNovaPPONet,
    v_state: torch.Tensor,
    vp_lead: torch.Tensor,
    z_win: torch.Tensor,
    z_mgn: torch.Tensor,
    *,
    bce_coef: float,
    mgn_coef: float,
    sat_coef: float,
    sat_thresh: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute calibrated real-outcome loss on frozen `v_state` (supports BOTH `mse` & `hl_gauss`)."""
    vw, _vm, vl, ml = _eval_vsearch_predictions(net, v_state, vp_lead, use_vsearch=True)
    if net.value_head == "mse":
        l_mse = F.mse_loss(vw, z_win)
        p_win = (0.5 * (vw + 1.0)).clamp(1e-3, 1.0 - 1e-3)
        y_win = (0.5 * (z_win + 1.0)).clamp(0.0, 1.0)
        l_bce = F.binary_cross_entropy(p_win, y_win)
        l_mgn = F.smooth_l1_loss(ml.squeeze(-1), (z_mgn / 20.0).clamp(-4.0, 4.0), beta=0.5)
        loss = l_mse + float(bce_coef) * l_bce + float(mgn_coef) * l_mgn
    else:
        tw = hl_gauss_targets(
            z_win,
            num_bins=net.val_bins,
            vmin=net.val_min,
            vmax=net.val_max,
            sigma_ratio=net.val_sigma_ratio,
            edges=net.val_edges,
        )
        tm = hl_gauss_targets(
            z_mgn,
            num_bins=net.margin_bins,
            vmin=net.margin_min,
            vmax=net.margin_max,
            sigma_ratio=net.margin_sigma_ratio,
            edges=net.mgn_edges,
        )
        l_hl_w = -(tw * F.log_softmax(vl, dim=-1)).sum(dim=-1).mean()
        l_hl_m = -(tm * F.log_softmax(ml, dim=-1)).sum(dim=-1).mean()
        l_mse = F.mse_loss(vw, z_win)
        l_bce = l_hl_w
        l_mgn = l_hl_m
        loss = l_hl_w + 0.25 * l_mse + float(mgn_coef) * l_hl_m

    l_sat_val = 0.0
    if float(sat_coef) > 0.0:
        l_sat = F.relu(vw.abs() - float(sat_thresh)).pow(2).mean()
        loss = loss + float(sat_coef) * l_sat
        l_sat_val = float(l_sat.detach().item())

    return loss, {
        "l_mse": float(l_mse.detach().item()),
        "l_bce": float(l_bce.detach().item()),
        "l_mgn": float(l_mgn.detach().item()),
        "l_sat": l_sat_val,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="M2 Sharded Search-Game Outcome-Calibrated Value Head (`train_vsearch.py`)."
    )
    ap.add_argument("--ckpt", type=str, required=True, help="Frozen champion ckpt (e.g. ema_2400M.pt or ema_4500M.pt)")
    ap.add_argument("--no-ema", action="store_true", default=False)
    ap.add_argument("--reset-vsearch", action="store_true", default=False)
    # Mode 1: Sharded parallel harvest
    ap.add_argument("--harvest-only", action="store_true", default=False, help="Harvest & save compact shard then exit")
    ap.add_argument("--out-shard", type=str, default="", help="Output shard path (.npz or .pt) for --harvest-only")
    ap.add_argument("--harvest-games", type=int, default=1000, help="Search games to harvest")
    ap.add_argument("--preset", type=str, default="v43_fast", help="Harvest search preset (v43_fast|v6_fast|v6_titan|m0b|greedy)")
    ap.add_argument("--batch-games", type=int, default=64, help="Concurrent games per MacroH2HRunner chunk")
    ap.add_argument("--max-batch-size", type=int, default=2048)
    ap.add_argument("--sample-stride", type=int, default=1, help="Turn sampling stride (overrides bypass stride)")
    ap.add_argument("--vsearch-buf-cap", type=int, default=65536)
    # Mode 2: Multi-shard training
    ap.add_argument("--train-from-shards", type=str, nargs="*", default=[], help="One or more harvested search shard paths")
    ap.add_argument("--sim0-shards", type=str, nargs="*", default=[], help="Optional pre-harvested 0-sim anti-forgetting shards")
    ap.add_argument("--sim0-mix-games", type=int, default=1000, help="0-sim greedy games to harvest for 30%% anti-forgetting mix (0 to skip)")
    ap.add_argument("--search-mix-frac", type=float, default=0.70, help="Fraction of search-game states per minibatch (default 0.70)")
    ap.add_argument("--out", type=str, default="", help="Output checkpoint with trained `vsearch_*` heads")
    ap.add_argument("--out-vobs-only", type=str, default="", help="Optional stripped 18793-compatible `vobs` export")
    ap.add_argument("--out-json", type=str, default="", help="Optional JSON evaluation & gate report path")
    # Architecture & Loss (`sat_coef = 0.0` by default!)
    ap.add_argument("--vsearch-res-hidden", type=int, default=256)
    ap.add_argument("--vsearch-dropout", type=float, default=0.15)
    ap.add_argument("--no-vsearch-res", action="store_true", default=False, help="Disable residual MLP on v_state")
    ap.add_argument("--bce-coef", type=float, default=0.25, help="Calibrated BCE weight on MSE winrate head")
    ap.add_argument("--mgn-coef", type=float, default=0.35, help="VP margin Huber/HL-Gauss loss weight")
    ap.add_argument("--sat-coef", type=float, default=0.0, help="Anti-saturation penalty (0.0 default — NO compression!)")
    ap.add_argument("--sat-thresh", type=float, default=0.80)
    ap.add_argument("--max-abs-sat-delta", type=float, default=0.005, help="Hard gate: |Δval_sat_frac(|V|>=0.80)| <= 0.005")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lr-min", type=float, default=5.0e-6)
    ap.add_argument("--weight-decay", type=float, default=1.0e-2)
    ap.add_argument("--minibatch-size", type=int, default=1024)
    ap.add_argument("--ema-decay", type=float, default=0.92)
    # Post-gate same-model Search-vs-Search H2H
    ap.add_argument("--eval-search-games", type=int, default=0, help="Optional post-gate H2H (use_vsearch=True vs False)")
    ap.add_argument("--eval-preset", type=str, default="v43_fast", help="Search preset for post-gate H2H")
    ap.add_argument("--eval-even-if-gates-fail", action="store_true", default=False)
    # Runtime & Seeds
    ap.add_argument("--map-pool", type=str, default="25maps")
    ap.add_argument("--cuda-graph", action="store_true", default=False)
    ap.add_argument("--allow-rocm", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20265000)
    ap.add_argument("--sim0-seed", type=int, default=20267000)
    ap.add_argument("--eval-seed", type=int, default=20266000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--no-gpu-lock", action="store_true", default=False)
    args = ap.parse_args()

    if args.harvest_only:
        assert args.out_shard.strip(), "--harvest-only requires --out-shard <path.npz|.pt>"
    else:
        assert args.out.strip(), "Training mode requires --out <ckpt.pt>"

    assert_non_holdout_seed_range("seed", args.seed, max(1, (args.harvest_games + 1) // 2))
    if args.sim0_mix_games > 0:
        assert_non_holdout_seed_range("sim0_seed", args.sim0_seed, max(1, (args.sim0_mix_games + 1) // 2))
    if args.eval_search_games > 0:
        assert_non_holdout_seed_range("eval_seed", args.eval_seed, max(1, (args.eval_search_games + 1) // 2))

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and device.type == "cuda"

    def _run() -> None:
        mem = mem_available_gib()
        if mem < 4.0:
            raise RuntimeError(f"Low MemAvailable: {mem:.2f} GiB < 4.0 GiB")
        t0 = time.perf_counter()

        map_pool = parse_map_pool_arg(args.map_pool)

        # --- MODE 1: HARVEST-ONLY SHARD ---
        if args.harvest_only:
            base_net, _ = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
            base_net.eval()
            for p in base_net.parameters():
                p.requires_grad_(False)
            data, s_batch, s_pk, h_stats = harvest_vsearch_trajectories(
                base_net,
                device,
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
                label="SHARD",
            )
            shard_meta = {
                "src_ckpt": str(args.ckpt),
                "state_dim": int(base_net.state_dim),
                "value_head": str(base_net.value_head),
                "preset": str(args.preset),
                "seed": int(args.seed),
                "map_pool": list(map_pool),
                **h_stats,
            }
            out_sp = Path(args.out_shard.strip())
            save_vsearch_shard(out_sp, data, meta_info=shard_meta, sample_batch=s_batch, sample_pk=s_pk)
            print(f"[SAVED VSEARCH SHARD] {out_sp} | {json.dumps(h_stats)}", flush=True)
            return

        # --- MODE 2: MULTI-SHARD / COMBINED TRAINING ---
        net, meta = build_vsearch_model(
            args.ckpt,
            device,
            use_ema=(not args.no_ema),
            vsearch_res_hidden=args.vsearch_res_hidden,
            vsearch_dropout=args.vsearch_dropout,
            vsearch_use_res=(not args.no_vsearch_res),
            reset_vsearch=args.reset_vsearch,
        )
        if map_pool != ["map0"]:
            net.fixed_board_id = None
            net.cfg["fixed_board_id"] = None

        frozen_snap = {
            n: p.detach().clone()
            for n, p in net.named_parameters()
            if not n.startswith(VSEARCH_PREFIXES)
        }
        train_named = [(n, p) for n, p in net.named_parameters() if n.startswith(VSEARCH_PREFIXES)]
        train_params = [p for _, p in train_named]
        n_train = sum(p.numel() for p in train_params)
        print(
            f"[TRAIN_VSEARCH INIT] src={Path(args.ckpt).name} | head={net.value_head} | "
            f"trainable={n_train:,} (vsearch_* ONLY, 100% backbone/policy/base-val/obs_* FROZEN!) | "
            f"shards={len(args.train_from_shards)} | sim0_mix_games={args.sim0_mix_games} | "
            f"search_mix={args.search_mix_frac:.2f} | sat_coef={args.sat_coef} | MemAvail={mem:.2f}GiB",
            flush=True,
        )

        # Load or harvest search-game states
        sample_batch: dict[str, torch.Tensor] | None = None
        sample_pk = 1
        shard_metas: list[dict[str, Any]] = []
        if args.train_from_shards:
            search_data, sample_batch, sample_pk, shard_metas = load_vsearch_shards(
                [Path(x) for x in args.train_from_shards],
                device,
                expected_state_dim=net.state_dim,
                expected_value_head=net.value_head,
            )
            search_stats = {
                "from_shards": [str(x) for x in args.train_from_shards],
                "samples": int(len(search_data["z_win"])),
                "unique_deals": int(len(np.unique(search_data["deal_seed"]))),
                "shard_metas": shard_metas,
            }
        else:
            search_data, sample_batch, sample_pk, search_stats = harvest_vsearch_trajectories(
                net,
                device,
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
                label="SEARCH",
            )

        # Load or harvest 0-sim anti-forgetting states
        sim0_data: dict[str, np.ndarray] | None = None
        sim0_stats: dict[str, Any] = {"samples": 0}
        if args.sim0_shards:
            sim0_data, s0_b, s0_pk, _ = load_vsearch_shards(
                [Path(x) for x in args.sim0_shards],
                device,
                expected_state_dim=net.state_dim,
                expected_value_head=net.value_head,
            )
            if sample_batch is None and s0_b is not None:
                sample_batch, sample_pk = s0_b, s0_pk
            sim0_stats = {
                "from_shards": [str(x) for x in args.sim0_shards],
                "samples": int(len(sim0_data["z_win"])),
                "unique_deals": int(len(np.unique(sim0_data["deal_seed"]))),
            }
        elif int(args.sim0_mix_games) > 0:
            sim0_data, s0_b, s0_pk, sim0_stats = harvest_vsearch_trajectories(
                net,
                device,
                preset="greedy",
                n_games=args.sim0_mix_games,
                batch_games=max(args.batch_games, 64),
                seed_base=args.sim0_seed,
                map_pool=map_pool,
                num_threads=args.threads,
                max_batch_size=args.max_batch_size,
                sample_stride=args.sample_stride,
                vsearch_buf_cap=args.vsearch_buf_cap,
                use_bf16=use_bf16,
                cuda_graph=args.cuda_graph,
                allow_rocm=args.allow_rocm,
                label="SIM0",
            )
            if sample_batch is None and s0_b is not None:
                sample_batch, sample_pk = s0_b, s0_pk

        # Step-0 exact `0.00e+00` invariant check BEFORE any training step!
        net.eval()
        step0_max_diff = 0.0
        vobs_before: torch.Tensor | None = None
        if sample_batch is not None:
            with torch.inference_mode():
                vw_on, vm_on = net.forward_value(sample_batch, pack_len=sample_pk, obs_only=False, use_vsearch=True)
                vw_off, vm_off = net.forward_value(sample_batch, pack_len=sample_pk, obs_only=False, use_vsearch=False)
                step0_max_diff = max(
                    float((vw_on - vw_off).abs().max().item()),
                    float((vm_on - vm_off).abs().max().item()),
                )
                if net.use_obs_value:
                    vobs_before = net.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)[0].detach().clone()
        else:
            # Fallback using precomputed frozen v_state slice if shard omitted raw sample_batch
            vs_chk = torch.from_numpy(search_data["v_state"][:32].astype(np.float32)).to(device)
            vp_chk = torch.from_numpy(search_data["vp_lead_tanh"][:32]).to(device)
            with torch.inference_mode():
                vw_on, vm_on, _, _ = _eval_vsearch_predictions(net, vs_chk, vp_chk, use_vsearch=True)
                vw_off, vm_off, _, _ = _eval_vsearch_predictions(net, vs_chk, vp_chk, use_vsearch=False)
                step0_max_diff = max(
                    float((vw_on - vw_off).abs().max().item()),
                    float((vm_on - vm_off).abs().max().item()),
                )
        if not args.reset_vsearch and not bool(meta.get("vsearch_fitted", False)):
            assert step0_max_diff == 0.0, f"Step-0 vsearch invariant violated: max_diff={step0_max_diff}"
        print(f"[STEP-0 INVARIANT VERIFIED] max_diff={step0_max_diff:.1e}", flush=True)

        # 100% deal-disjoint 90/10 split on search states (and separately on 0-sim states if present!)
        s_tr_i, s_va_i = split_by_deal_seed(
            search_data["deal_seed"], search_data["game_id"], val_frac=args.val_frac, seed=args.seed + 211
        )
        print(
            f"[DEAL-DISJOINT SPLIT] search=(tr={len(s_tr_i):,}, va={len(s_va_i):,}) | "
            f"sim0_total={sim0_stats.get('samples', 0):,}",
            flush=True,
        )

        def _pack_tensors(d: dict[str, np.ndarray], idx: np.ndarray) -> tuple[torch.Tensor, ...]:
            return (
                torch.from_numpy(d["v_state"][idx]).to(device),
                torch.from_numpy(d["vp_lead_tanh"][idx]).to(device),
                torch.from_numpy(d["z_win"][idx]).to(device),
                torch.from_numpy(d["z_margin"][idx]).to(device),
            )

        s_tr_vs, s_tr_vp, s_tr_zw, s_tr_zm = _pack_tensors(search_data, s_tr_i)
        s_va_vs, s_va_vp, s_va_zw, s_va_zm = _pack_tensors(search_data, s_va_i)
        s_va_trn = search_data["turn_pp"][s_va_i]

        has_sim0 = sim0_data is not None and len(sim0_data["z_win"]) >= 8
        if has_sim0:
            assert sim0_data is not None
            g_tr_i, g_va_i = split_by_deal_seed(
                sim0_data["deal_seed"], sim0_data["game_id"], val_frac=args.val_frac, seed=args.sim0_seed + 311
            )
            g_tr_vs, g_tr_vp, g_tr_zw, g_tr_zm = _pack_tensors(sim0_data, g_tr_i)
            g_va_vs, g_va_vp, g_va_zw, g_va_zm = _pack_tensors(sim0_data, g_va_i)
            g_va_trn = sim0_data["turn_pp"][g_va_i]
        else:
            g_tr_vs = g_tr_vp = g_tr_zw = g_tr_zm = None
            g_va_vs = g_va_vp = g_va_zw = g_va_zm = None
            g_va_trn = None

        decay_p = [p for _, p in train_named if p.ndim >= 2]
        nodecay_p = [p for _, p in train_named if p.ndim < 2]
        opt_groups: list[dict[str, Any]] = []
        if decay_p:
            opt_groups.append({"params": decay_p, "weight_decay": args.weight_decay})
        if nodecay_p:
            opt_groups.append({"params": nodecay_p, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, eps=1e-5)
        ema = ModelEMA(net, decay=args.ema_decay)

        rng = np.random.default_rng(args.seed + 419)
        n_s_tr = int(len(s_tr_i))
        mb_sz = max(2, min(n_s_tr, int(args.minibatch_size)))
        mix_f = float(max(0.1, min(1.0, args.search_mix_frac))) if has_sim0 else 1.0
        k_search = max(1, int(round(mb_sz * mix_f))) if has_sim0 else mb_sz
        k_sim0 = (mb_sz - k_search) if has_sim0 else 0
        steps_per_ep = max(1, int(math.ceil(float(n_s_tr) / float(max(1, k_search)))))

        best_brier_gated = float("inf")
        best_sd_gated: dict[str, torch.Tensor] | None = None
        best_brier_any = float("inf")
        best_sd_any: dict[str, torch.Tensor] | None = None
        epoch_hist: list[dict[str, Any]] = []

        for ep in range(1, int(args.epochs) + 1):
            frac = float(ep - 1) / float(max(1, int(args.epochs) - 1))
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            _set_vsearch_train_mode(net, True)
            s_perm = rng.permutation(n_s_tr)
            mse_acc = bce_acc = mgn_acc = 0.0
            n_st = 0

            for st_i in range(steps_per_ep):
                s0 = st_i * k_search
                s_ch = s_perm[s0 : s0 + k_search]
                if len(s_ch) < 2 and (not has_sim0):
                    continue
                s_idx = torch.from_numpy(s_ch).to(device)
                vs_b = s_tr_vs.index_select(0, s_idx).float()
                vp_b = s_tr_vp.index_select(0, s_idx)
                zw_b = s_tr_zw.index_select(0, s_idx)
                zm_b = s_tr_zm.index_select(0, s_idx)

                if has_sim0 and k_sim0 > 0:
                    assert g_tr_vs is not None and g_tr_vp is not None and g_tr_zw is not None and g_tr_zm is not None
                    g_idx = torch.randint(0, len(g_tr_zw), (k_sim0,), device=device)
                    vs_b = torch.cat([vs_b, g_tr_vs.index_select(0, g_idx).float()], dim=0)
                    vp_b = torch.cat([vp_b, g_tr_vp.index_select(0, g_idx)], dim=0)
                    zw_b = torch.cat([zw_b, g_tr_zw.index_select(0, g_idx)], dim=0)
                    zm_b = torch.cat([zm_b, g_tr_zm.index_select(0, g_idx)], dim=0)

                loss, linfo = _compute_vsearch_loss(
                    net,
                    vs_b,
                    vp_b,
                    zw_b,
                    zm_b,
                    bce_coef=args.bce_coef,
                    mgn_coef=args.mgn_coef,
                    sat_coef=args.sat_coef,
                    sat_thresh=args.sat_thresh,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()
                ema.update(net)

                mse_acc += linfo["l_mse"]
                bce_acc += linfo["l_bce"]
                mgn_acc += linfo["l_mgn"]
                n_st += 1

            vm = evaluate_vsearch_split(ema.ema, s_va_vs, s_va_vp, s_va_zw, s_va_zm, s_va_trn)
            rec = {
                "epoch": ep,
                "lr": round(cur_lr, 6),
                "train_mse": round(mse_acc / max(1, n_st), 5),
                "train_bce": round(bce_acc / max(1, n_st), 5),
                "train_mgn": round(mgn_acc / max(1, n_st), 5),
                "val_brier_base": vm["brier_base"],
                "val_brier_vsearch": vm["brier_vsearch"],
                "val_mse_vsearch": vm["mse_vsearch"],
                "val_sat_delta": vm["sat_frac_delta"],
                "val_vp_mae_vsearch": vm["vp_mae_vsearch"],
            }
            epoch_hist.append(rec)

            cur_vs_sd = {
                k: v.detach().clone()
                for k, v in ema.ema.state_dict().items()
                if k.startswith(VSEARCH_PREFIXES)
            }
            if vm["brier_vsearch"] < best_brier_any:
                best_brier_any = vm["brier_vsearch"]
                best_sd_any = cur_vs_sd
            if abs(vm["sat_frac_delta"]) <= float(args.max_abs_sat_delta) and vm["brier_vsearch"] < best_brier_gated:
                best_brier_gated = vm["brier_vsearch"]
                best_sd_gated = cur_vs_sd

            if ep == 1 or ep % 3 == 0 or ep == int(args.epochs):
                print(
                    f"  ep={ep:2d}/{args.epochs} | lr={cur_lr:.2e} | tr_mse={rec['train_mse']:.4f} | "
                    f"val_brier={vm['brier_base']:.5f}->{vm['brier_vsearch']:.5f} ({vm['brier_delta']:+.5f}) | "
                    f"val_mse={vm['mse_base']:.5f}->{vm['mse_vsearch']:.5f} | "
                    f"val_sat={vm['sat_frac_base']:.4f}->{vm['sat_frac_vsearch']:.4f} ({vm['sat_frac_delta']:+.4f}) | "
                    f"vp_mae={vm['vp_mae_base']:.2f}->{vm['vp_mae_vsearch']:.2f}",
                    flush=True,
                )

        chosen_sd = best_sd_gated if best_sd_gated is not None else best_sd_any
        if chosen_sd is not None:
            with torch.no_grad():
                ema.ema.load_state_dict(chosen_sd, strict=False)
                net.load_state_dict(chosen_sd, strict=False)

        eval_net = ema.ema.eval()
        eval_net.use_vsearch = True
        final_search_val = evaluate_vsearch_split(eval_net, s_va_vs, s_va_vp, s_va_zw, s_va_zm, s_va_trn)
        final_sim0_val = (
            evaluate_vsearch_split(eval_net, g_va_vs, g_va_vp, g_va_zw, g_va_zm, g_va_trn)
            if (has_sim0 and g_va_vs is not None and g_va_vp is not None and g_va_zw is not None and g_va_zm is not None and g_va_trn is not None)
            else None
        )

        # Gate 1: Exact `0.00e+00` frozen drift on ALL non-vsearch params (BOTH `net` and `ema.ema`)!
        max_frozen_drift = 0.0
        for chk_m in (net, eval_net):
            for name, p in chk_m.named_parameters():
                if name in frozen_snap:
                    max_frozen_drift = max(max_frozen_drift, float((p.detach() - frozen_snap[name]).abs().max().item()))
        assert max_frozen_drift == 0.0, f"FROZEN WEIGHT DRIFT DETECTED: {max_frozen_drift}"

        # Gate 2: Exact `0.00e+00` V_obs isolation
        vobs_drift = 0.0
        if vobs_before is not None and sample_batch is not None and eval_net.use_obs_value:
            with torch.inference_mode():
                vobs_after = eval_net.forward_value(sample_batch, pack_len=sample_pk, obs_only=True)[0]
                vobs_drift = float((vobs_after - vobs_before).abs().max().item())
            assert vobs_drift == 0.0, f"V_obs drift detected from vsearch_*: {vobs_drift}"

        gate_frozen = max_frozen_drift == 0.0
        gate_vobs = vobs_drift == 0.0
        gate_step0 = step0_max_diff == 0.0
        gate_brier = final_search_val["brier_vsearch"] < final_search_val["brier_base"]
        gate_mse = final_search_val["mse_vsearch"] < final_search_val["mse_base"]
        gate_sat = abs(final_search_val["sat_frac_delta"]) <= float(args.max_abs_sat_delta)
        gates_passed = bool(gate_frozen and gate_vobs and gate_step0 and gate_brier and gate_mse and gate_sat)
        print(
            f"[OFFLINE GATES VSEARCH] passed={gates_passed} | frozen_drift={max_frozen_drift:.1e} | "
            f"vobs_drift={vobs_drift:.1e} | step0={step0_max_diff:.1e} | "
            f"brier={final_search_val['brier_base']:.5f}->{final_search_val['brier_vsearch']:.5f} (pass={gate_brier}) | "
            f"mse={final_search_val['mse_base']:.5f}->{final_search_val['mse_vsearch']:.5f} (pass={gate_mse}) | "
            f"|dsat|={abs(final_search_val['sat_frac_delta']):.5f} <= {args.max_abs_sat_delta:.5f} (pass={gate_sat})",
            flush=True,
        )

        # Save V_search checkpoint
        out_meta = dict(meta)
        out_meta.update(
            {
                "vsearch_fitted": True,
                "vsearch_src_ckpt": str(args.ckpt),
                "vsearch_frozen_drift": max_frozen_drift,
                "vsearch_vobs_drift": vobs_drift,
                "vsearch_step0_max_diff": step0_max_diff,
                "vsearch_search_val": final_search_val,
                "vsearch_sim0_val": final_sim0_val,
                "vsearch_gates_passed": gates_passed,
            }
        )
        out_p = Path(args.out.strip())
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_ppo_checkpoint(out_p, eval_net, ema=ema, optimizer=None, meta=out_meta)
        print(f"[SAVED VSEARCH CKPT] {out_p}", flush=True)

        # Optional 18793-compatible stripped vobs_only export
        if args.out_vobs_only.strip():
            vobs_only = strip_obs_belief_to_vobs_only(eval_net, device=torch.device("cpu"))
            vobs_p = Path(args.out_vobs_only.strip())
            vobs_p.parent.mkdir(parents=True, exist_ok=True)
            save_ppo_checkpoint(vobs_p, vobs_only, ema=None, optimizer=None, meta=dict(meta))
            re_vobs, _ = load_ppo_checkpoint(vobs_p, torch.device("cpu"), use_ema=False)
            assert not re_vobs.use_vsearch_head and "use_vsearch" not in re_vobs.cfg
            for k in re_vobs.state_dict():
                assert not k.startswith(VSEARCH_PREFIXES), f"Leaked vsearch key {k}"
            print(f"[SAVED VOBS-ONLY (18793-COMPAT)] {vobs_p} (strict reload verified!)", flush=True)

        # Optional post-gate same-model Search-vs-Search H2H (`use_vsearch_a=True` vs `use_vsearch_b=False`)
        eval_h2h: dict[str, Any] | None = None
        if int(args.eval_search_games) > 0 and (gates_passed or args.eval_even_if_gates_fail):
            eval_spec = _resolve_harvest_spec(
                args.eval_preset, max_seats=eval_net.max_seats, v18_housing=(eval_net.encoder_version >= 18)
            )
            n_eval_deals = max(1, int(args.eval_search_games) // 2)
            h2h_kw: dict[str, Any] = dict(
                spec_a=eval_spec,
                spec_b=eval_spec,
                n_deals=n_eval_deals,
                seed_base=int(args.eval_seed),
                num_threads=int(args.threads),
                max_batch_size=int(args.max_batch_size),
                map_pool=map_pool,
                use_bf16=use_bf16,
                cuda_graph=args.cuda_graph,
                allow_rocm=args.allow_rocm,
            )
            h2h_sig = inspect.signature(run_macro_v5_h2h)
            if "use_vsearch_a" in h2h_sig.parameters and "use_vsearch_b" in h2h_sig.parameters:
                h2h_kw["use_vsearch_a"] = True
                h2h_kw["use_vsearch_b"] = False
                eval_h2h = run_macro_v5_h2h("vsearch_vs_base", eval_net, eval_net, device, **h2h_kw)
            else:
                base_twin, _ = load_ppo_checkpoint(args.ckpt, device, use_ema=(not args.no_ema))
                if map_pool != ["map0"]:
                    base_twin.fixed_board_id = None
                base_twin.eval()
                eval_h2h = run_macro_v5_h2h("vsearch_vs_base", eval_net, base_twin, device, **h2h_kw)
            print(
                f"[EVAL H2H VSEARCH vs BASE ({args.eval_preset}, {2 * n_eval_deals}g)] "
                f"WR={eval_h2h.get('paired_wr', 0.0):.4f}±{eval_h2h.get('se_wr', 0.0):.4f} | "
                f"VP={eval_h2h.get('paired_vp', 0.0):+.2f}±{eval_h2h.get('se_vp', 0.0):.2f} (p={eval_h2h.get('p_vp', 1.0):.4f}) | "
                f"dEF={(eval_h2h.get('ef') or {}).get('paired_delta_ef', 0.0):+.4f}",
                flush=True,
            )
            eval_h2h = {k: v for k, v in eval_h2h.items() if k != "per_game"}

        if args.out_json.strip():
            jp = Path(args.out_json.strip())
            jp.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "out_ckpt": str(out_p),
                "out_vobs_only": args.out_vobs_only.strip(),
                "src_ckpt": str(args.ckpt),
                "value_head": str(net.value_head),
                "frozen_drift": max_frozen_drift,
                "vobs_drift": vobs_drift,
                "step0_max_diff": step0_max_diff,
                "search_stats": search_stats,
                "sim0_stats": sim0_stats,
                "val_search_brier_base": final_search_val["brier_base"],
                "val_search_brier_vsearch": final_search_val["brier_vsearch"],
                "val_search_brier_delta": final_search_val["brier_delta"],
                "val_search_mse_base": final_search_val["mse_base"],
                "val_search_mse_vsearch": final_search_val["mse_vsearch"],
                "val_search_mse_delta": final_search_val["mse_delta"],
                "val_search_ece_base": final_search_val["ece_base"],
                "val_search_ece_vsearch": final_search_val["ece_vsearch"],
                "val_search_vp_mae_base": final_search_val["vp_mae_base"],
                "val_search_vp_mae_vsearch": final_search_val["vp_mae_vsearch"],
                "val_sat_frac_base": final_search_val["sat_frac_base"],
                "val_sat_frac_vsearch": final_search_val["sat_frac_vsearch"],
                "val_sat_frac_delta": final_search_val["sat_frac_delta"],
                "val_search_by_turn": final_search_val["by_turn"],
                "val_sim0": final_sim0_val,
                "gates": {
                    "frozen_drift_zero": gate_frozen,
                    "vobs_drift_zero": gate_vobs,
                    "step0_zero_diff": gate_step0,
                    "brier_improved": gate_brier,
                    "mse_improved": gate_mse,
                    "abs_sat_delta_within_cap": gate_sat,
                },
                "gates_passed": gates_passed,
                "eval_h2h": eval_h2h,
                "epoch_history": epoch_hist,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[SAVED REPORT] {jp}", flush=True)

    if device.type == "cuda" and (not args.no_gpu_lock):
        with gpu_heavy_lock(f"train_vsearch {Path(args.ckpt).name}", vram_est_gb=4.0):
            _run()
    else:
        _run()


if __name__ == "__main__":
    main()
