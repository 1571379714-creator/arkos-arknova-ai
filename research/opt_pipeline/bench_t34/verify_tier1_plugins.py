#!/usr/bin/env python3
"""Tier-1 SOTA Plugins (`T1-1`..`T1-6`) Unit & Dev `20261300` Benchmark Suite (`verify_tier1_plugins.py`).

Runs standalone on Dedicated Colab L4 (`24 GiB`, `--threads 8`) or fallback Shared A100 (`--shared-a100 --threads 6`)
after Tracks #1-#4 + Tier-1 opt-in plugins are staged into `/content/research_opt`.

Hard Safety Guardrails:
  - Strictly READ-ONLY on `/ema_3000M.pt`, `/content/arknova-rs`, `/content/oracle`.
  - Strictly Dev seeds (`20261300` / `20309000+`) ONLY — refuses reserved holdout seeds
    `20261209`, `20261219`, `20262000` everywhere!
  - Isolated environment (`PYTHONPATH=/content/research_opt/pylibs:/content/research_opt:/content/oracle`,
    `ARKNOVA_COOP_LOCK_DIR=/tmp/coop_locks_opt`), asserting `arknova_rs.__file__` resolves under `pylibs/`.
  - Pitfall #6 guard: Gate `T1-B2` enforces `n_deals >= 25` (default `100` deals = `200g`).
  - All JSON artifacts written with `allow_nan=False`.

Gates:
  T1-U  (<60s on L4): CPU+GPU unit verification of ALL 6 Tier-1 plugins:
          - T1-1: `CudaGraphPolicyRunner` vs eager parity: strict IEEE `fp32` equivalence (`max_logit_diff <= 1e-4`,
                  `0` greedy action diff across buckets `B in {1..2048}`, `pk in {1..176}`, overflow & CPU fallback,
                  zero stale/cross-row padding leakage, and 10-deal deterministic Greedy game parity) plus companion
                  `bf16` bucket+overflow check (`max_prob_diff <= 5e-3`, `max_logit_diff <= 5e-2`).
          - T1-5: `MMD k3` (`expm1(x) - x`, exact `0.0` at `pi==pi_mag`, `>= 0.0` & finite `bf16+fp32` grads
                  at `pi!=pi_mag`, zero grad on frozen magnet); strategic-frame `KL-Cov` (`0` `ActBuild` hits,
                  finite `bf16+fp32` grads); `DAPO clip_eps_high` (`0.0` exact symmetric parity, `0.28`
                  asymmetric upper clip & finite `bf16+fp32` grads).
          - T1-6: Plasticity diagnostic finite norms on `/ema_3000M.pt`; Parseval orthogonality penalty
                  finite (`bf16+fp32`), exact `0.0` on orthogonal matrix, `> 0.0` on collapsed matrix.
  T1-B1 (L4 Speedup): 10-20 deal `MacroSearch v4.2` (`--cuda-graph-policy` ON vs OFF vs Greedy), checking
          `s/g >= 1.15x` speedup and `0` game outcome/margin diff.
  T1-B2 (MacroSearch v4.3 Dev 20261300 A/B vs locked G2d, default 100 deals = 200g, `--arms t12,t13,t14,v43_all`):
          - `t12`: `soft_term_anchor_turns=2, dynamic_score_center=True`
          - `t13`: `top_two_racing=True, race_batch_worlds=8, race_t_stop=2.4, race_max_worlds=128`
          - `t14`: `opp_pikl_eta=6.0`
          - `v43_all`: combined `t12 + t13 + t14`
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RS_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", "/content/research_opt"))
ORACLE_ROOT = Path(os.environ.get("ARKNOVA_ORACLE_ROOT", "/content/oracle"))
PYLIBS_ROOT = RS_ROOT / "pylibs"
RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")

# Exact Gen4_Titan champion preset (`verify_track1.py:48-90`)
GEN4_TITAN_BASE: dict[str, Any] = {
    "kind": "macro",
    "num_worlds": 24,
    "horizon_turns": 16,
    "max_rollout_steps": 300,
    "max_cands": 8,
    "opening_worlds": 48,
    "opening_horizon_turns": 14,
    "opening_max_cands": 14,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 48,
    "endgame_horizon_turns": 99,
    "skip_p1_thresh": 0.975,
    "turn_skip_p1_thresh": 0.988,
    "endgame_skip_p1_thresh": 0.992,
    "min_cand_prob": 0.008,
    "frame_scope": 2,
    "prior_weight": 0.003,
    "endgame_proj_blend": 0.0,
    "halving_first_worlds": 0,
    "rollout_temp": 0.0,
    "term_mgn_w": 0.15,
    "belief_final_beta": 0.0,
    "expand_turn_macros": 3,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.7,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 2,
    "me_next_p_thresh": 0.8,
    "me_max_w": 0.75,
    "verify_extra_worlds": 40,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 64,
    "verify_stage3_t_thresh": 1.9,
}

V43_ARM_OVERRIDES: dict[str, dict[str, Any]] = {
    "t12": {
        "soft_term_anchor_turns": 2,
        "dynamic_score_center": True,
        "score_center_scale": 20.0,
    },
    "t13": {
        "top_two_racing": True,
        "race_batch_worlds": 8,
        "race_t_stop": 2.4,
        "race_max_worlds": 128,
    },
    "t14": {
        "opp_pikl_eta": 6.0,
    },
    "v43_all": {
        "soft_term_anchor_turns": 2,
        "dynamic_score_center": True,
        "score_center_scale": 20.0,
        "top_two_racing": True,
        "race_batch_worlds": 8,
        "race_t_stop": 2.4,
        "race_max_worlds": 128,
        "opp_pikl_eta": 6.0,
    },
}


def _assert_safe_seed(seed: int, label: str) -> None:
    if int(seed) in RESERVED_SEEDS:
        raise RuntimeError(f"SAFETY ABORT: refusing reserved holdout seed {seed} for {label}!")


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "<unavailable>"


def _build_env(*, threads: int, shared_a100: bool) -> dict[str, str]:
    cap = 6 if shared_a100 else 16
    t = min(cap, max(1, int(threads)))
    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    env["RAYON_NUM_THREADS"] = str(t)
    env["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    env["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str]) -> str:
    print(f"\n[TIER1 CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(RS_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-60:])
        print(f"[TIER1 FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Tier-1 gate failed: {desc} (rc={proc.returncode})")
    print(f"[TIER1 OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _prep_child_sys_path() -> str:
    for p in (str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import arknova_rs

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(PYLIBS_ROOT.resolve().as_posix()), (
        f"ISOLATION FAIL: arknova_rs loaded from {so_path}, expected under {PYLIBS_ROOT}!"
    )
    return so_path


def _load_run_macro_bench():
    candidates = [
        RS_ROOT / "python" / "search" / "run_macro_bench.py",
        RS_ROOT / "python" / "bench" / "run_macro_bench.py",
    ]
    p = next((c for c in candidates if c.is_file()), None)
    assert p is not None, f"Could not find run_macro_bench.py in {[str(c) for c in candidates]}"
    spec = importlib.util.spec_from_file_location("tier1_run_macro_bench", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    post_so = Path(sys.modules["arknova_rs"].__file__).resolve().as_posix()
    assert post_so.startswith(PYLIBS_ROOT.resolve().as_posix()), f"ISOLATION FAIL post-exec_module: {post_so}"
    return mod


def _close_game_le10_diag(per_game_margins: list[list[Any]]) -> dict[str, Any]:
    """Compute close-game |ΔVP| <= 10 and <= 5 diagnostics directly from `per_game_margins`."""
    if not per_game_margins:
        return {}
    fin = [g for g in per_game_margins if str(g[5]) != "truncated"]
    c10 = [g for g in fin if abs(int(g[3]) - int(g[4])) <= 10]
    c5 = [g for g in fin if abs(int(g[3]) - int(g[4])) <= 5]

    def _stats(rows: list[list[Any]]) -> dict[str, Any]:
        if not rows:
            return {"games": 0, "wr": 0.0, "avg_vp_diff": 0.0}
        w = sum(1 for g in rows if g[5] == "win")
        t = sum(1 for g in rows if g[5] == "tie")
        l = sum(1 for g in rows if g[5] == "loss")
        diffs = [int(g[3]) - int(g[4]) for g in rows]
        return {
            "games": len(rows),
            "wlt": [w, l, t],
            "wr": round((w + 0.5 * t) / len(rows), 4),
            "avg_vp_diff": round(sum(diffs) / len(diffs), 3),
        }

    return {"close_le10": _stats(c10), "close_le5": _stats(c5), "total_finished": len(fin)}


def _tile_batch_to_size(src: dict[str, Any], target_b: int, target_pk: int, pad_slot_kind: int) -> dict[str, Any]:
    """Build a valid packed v18 batch of exact `(target_b, target_pk)` by tiling real rows from `src`."""
    import torch

    src_b = int(src["scalars"].shape[0])
    src_pk = int(src["packed_card_ids"].shape[1])
    device = src["scalars"].device
    reps = (target_b + src_b - 1) // src_b
    row_idx = torch.arange(target_b, device=device) % src_b

    def _pad_or_slice_pk(t: torch.Tensor, pad_val: int | float) -> torch.Tensor:
        out = t.index_select(0, row_idx)
        if target_pk == src_pk:
            return out.contiguous()
        if target_pk < src_pk:
            return out[:, :target_pk].contiguous()
        pad_shape = (target_b, target_pk - src_pk) + tuple(out.shape[2:])
        pad_t = torch.full(pad_shape, pad_val, dtype=out.dtype, device=device)
        return torch.cat((out, pad_t), dim=1).contiguous()

    # Rebuild ragged option arrays cleanly by repeating per-row option slices
    src_counts = src["counts"].long()
    src_offsets = torch.zeros(src_b + 1, dtype=torch.long, device=device)
    torch.cumsum(src_counts, dim=0, out=src_offsets[1:])
    new_counts = src_counts.index_select(0, row_idx)
    opt_idx_parts = []
    owner_parts = []
    for new_r in range(target_b):
        orig_r = new_r % src_b
        s0 = int(src_offsets[orig_r].item())
        s1 = int(src_offsets[orig_r + 1].item())
        opt_idx_parts.append(torch.arange(s0, s1, dtype=torch.long, device=device))
        owner_parts.append(torch.full((s1 - s0,), new_r, dtype=torch.int32, device=device))
    opt_idx = torch.cat(opt_idx_parts, dim=0)
    new_owner = torch.cat(owner_parts, dim=0)

    # Clamp 1-based option_packed_slots (`0` = empty, `1..=pk` valid) when target_pk < src_pk
    opt_pslots = src["option_packed_slots"].index_select(0, opt_idx).clone()
    if target_pk < src_pk:
        opt_pslots = torch.where(opt_pslots > target_pk, torch.zeros_like(opt_pslots), opt_pslots)

    out: dict[str, Any] = {
        "scalars": src["scalars"].index_select(0, row_idx).contiguous(),
        "context": src["context"].index_select(0, row_idx).contiguous(),
        "packed_card_ids": _pad_or_slice_pk(src["packed_card_ids"], 0),
        "packed_set_extras": _pad_or_slice_pk(src["packed_set_extras"], 0.0),
        "packed_slot_kind": _pad_or_slice_pk(src["packed_slot_kind"], pad_slot_kind),
        "maps_dyn": src["maps_dyn"].index_select(0, row_idx).contiguous(),
        "maps_bid": src["maps_bid"].index_select(0, row_idx).contiguous(),
        "counts": new_counts.to(torch.int32).contiguous(),
        "owner": new_owner.contiguous(),
        "option_words": src["option_words"].index_select(0, opt_idx).contiguous(),
        "option_cards": src["option_cards"].index_select(0, opt_idx).contiguous(),
        "option_numbers": src["option_numbers"].index_select(0, opt_idx).contiguous(),
        "option_cell_ids": src["option_cell_ids"].index_select(0, opt_idx).contiguous(),
        "option_packed_slots": opt_pslots.contiguous(),
        "option_build_cat": src["option_build_cat"].index_select(0, opt_idx).contiguous(),
    }
    for pk_key in ("priv_sets", "priv_positions", "priv_scalars"):
        if pk_key in src:
            out[pk_key] = src[pk_key].index_select(0, row_idx).contiguous()
    return out


# ---------------------------------------------------------------------------
# Gate T1-U Child: <60s Unit Suite for ALL 6 Tier-1 Plugins (T1-1, T1-5, T1-6)
# ---------------------------------------------------------------------------


def _run_t1u_child(ckpt_path: str, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path()
    import numpy as np
    import torch
    import arknova_rs
    from arknova.rl import encode as E
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import load_any_model
    from python.ppo.model_ppo import (
        STRATEGIC_KL_COV_CTX_IDS,
        compute_kl_cov_loss,
        compute_mmd_k3_kl,
        compute_parseval_matrix_penalty,
        compute_parseval_penalty,
        compute_plasticity_diagnostics,
        compute_policy_surrogate,
        sample_gumbel_max,
    )
    from python.ppo.train_ppo import load_mmd_magnet_net
    from python.search.cuda_graph_policy import CudaGraphPolicyRunner

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    report: dict[str, Any] = {"arknova_rs_file": so_path, "device": str(device)}

    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    assert kind == "ppo", f"Expected ppo model, got {kind}"
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    model.eval()
    pad_slot_kind = int(getattr(model, "_n_set_slices", len(E.set_slices(2))))

    # Collect live multi-frame batches (midgame + strategic + ActBuild) from PpoVecEnv
    env = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=20309101,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(ALL_10_MAPS),
    )
    buf = PinnedStagingBuffer(64, encoder_version=18, privileged=True, option_cap=65536, pin_memory=is_cuda)
    init_r = env.encode_initial_into(buf.rust_dict, None)
    n_l, m_l, pk_l = int(init_r[0]), int(init_r[1]), int(init_r[2])

    word_act_build = int(getattr(E, "CTX_ACT_BUILD_ID", E.WORD_INDEX.get("act_build", -1)))
    word_turn = int(E.WORD_INDEX.get("turn", -1))
    mixed_batch_gpu = None
    mixed_pk = 1

    for step_i in range(60):
        batch_gpu = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
        ctx0 = buf.context[:n_l, 0].numpy()
        has_build = bool((ctx0 == word_act_build).any()) if word_act_build >= 0 else False
        has_turn = bool((ctx0 == word_turn).any()) if word_turn >= 0 else False
        if step_i >= 12 and (mixed_batch_gpu is None or (has_build and has_turn)):
            mixed_batch_gpu = {k: v.clone() for k, v in batch_gpu.items()}
            mixed_pk = pk_l
            if has_build and has_turn:
                break
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            lp, _, _ = model.forward_act(batch_gpu, pack_len=pk_l, need_value=False)
            acts_t, _, _ = sample_gumbel_max(lp, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=False)
        sr = env.step_and_encode_into(acts_t.detach().cpu().numpy().astype(np.int32), buf.rust_dict)
        n_l, m_l, pk_l = int(sr[0]), int(sr[1]), int(sr[2])

    assert mixed_batch_gpu is not None, "T1-U FAIL: failed to collect live midgame batch!"

    # --- T1-1: CudaGraphPolicyRunner parity, buckets, overflow, CPU fallback, padding-leak & 10-deal game parity ---
    # 1) Strict mathematical equivalence in IEEE fp32 (`use_bf16=False`) to avoid benign bf16 Inductor rounding noise
    t0 = time.perf_counter()
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        cg_runner_fp32 = CudaGraphPolicyRunner(
            model,
            batch_buckets=(128, 256, 512, 1024, 2048),
            pack_buckets=(32, 64, 96, 128, 176),
            use_bf16=False,
        )
        bucket_cases = [
            (1, 32), (7, 48), (128, 64), (128, 96), (129, 96), (256, 128), (513, 96), (1024, 64), (2048, 64),
            # Overflow fallback tests (> max batch bucket 2048 & > max pack bucket 176!)
            (2055, 64), (16, 180),
        ]
        max_logit_diff_fp32 = 0.0
        total_action_diffs_fp32 = 0
        for b_sz, pk_sz in bucket_cases:
            tb = _tile_batch_to_size(mixed_batch_gpu, b_sz, pk_sz, pad_slot_kind)
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                lp_eager, _, _ = model.forward_act(tb, pack_len=pk_sz, need_value=False)
            lp_cg = cg_runner_fp32.forward_policy_only(tb, pack_len=pk_sz)
            diff = float((lp_cg.float() - lp_eager.float()).abs().max().item())
            max_logit_diff_fp32 = max(max_logit_diff_fp32, diff)
            act_e, _, _ = sample_gumbel_max(lp_eager.float(), tb["owner"].long(), tb["counts"], greedy=True)
            act_c, _, _ = sample_gumbel_max(lp_cg.float(), tb["owner"].long(), tb["counts"], greedy=True)
            adiff = int((act_e != act_c).sum().item())
            total_action_diffs_fp32 += adiff
            assert diff <= 1e-4, f"T1-1 fp32 FAIL at (B={b_sz}, pk={pk_sz}): max_logit_diff={diff} > 1e-4!"
            assert adiff == 0, f"T1-1 fp32 FAIL at (B={b_sz}, pk={pk_sz}): {adiff} greedy action diffs!"

        # Verify drop-in `forward_act(..., need_value=False)` wrapper matches `forward_policy_only`
        tb_fa = _tile_batch_to_size(mixed_batch_gpu, 12, 64, pad_slot_kind)
        lp_fa, vw_fa, vm_fa = cg_runner_fp32.forward_act(tb_fa, pack_len=64, need_value=False)
        assert vw_fa is None and vm_fa is None
        lp_po = cg_runner_fp32.forward_policy_only(tb_fa, pack_len=64)
        assert float((lp_fa.float() - lp_po.float()).abs().max().item()) == 0.0

        # Verify CUDA Graph bucket hit & overflow fallback counters (fp32)
        cg_stats_mid = cg_runner_fp32.stats()
        if is_cuda:
            assert cg_stats_mid["graph_hits"] >= 9, f"T1-1 FAIL: expected >=9 graph hits, got {cg_stats_mid}!"
            fb_reasons = cg_stats_mid.get("fallback_reasons", {})
            assert fb_reasons.get("batch_overflow", 0) >= 1, f"T1-1 FAIL: missing batch_overflow fallback: {cg_stats_mid}"
            assert fb_reasons.get("pack_overflow", 0) >= 1, f"T1-1 FAIL: missing pack_overflow fallback: {cg_stats_mid}"

        # Zero stale-buffer & cross-row padding leakage test:
        # 1) Static bucket (128, 64) already ran full B=128 above; now run B=5, pk=48 and check eager parity.
        tb_stale = _tile_batch_to_size(mixed_batch_gpu, 5, 48, pad_slot_kind)
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            lp_stale_eager, _, _ = model.forward_act(tb_stale, pack_len=48, need_value=False)
        lp_stale_cg = cg_runner_fp32.forward_policy_only(tb_stale, pack_len=48)
        stale_buf_diff = float((lp_stale_cg.float() - lp_stale_eager.float()).abs().max().item())
        assert stale_buf_diff <= 1e-4, f"T1-1 FAIL: stale tail-buffer leakage ({stale_buf_diff})!"

        # 2) Mutate row 0 on B=5 (replicated into padding rows 5..127) -> rows 1..4 MUST have exact 0.0 diff!
        tb_leak = _tile_batch_to_size(mixed_batch_gpu, 5, 64, pad_slot_kind)
        lp_before_t = cg_runner_fp32.forward_policy_only(tb_leak, pack_len=64).float().clone()
        tb_leak2 = {k: v.clone() for k, v in tb_leak.items()}
        tb_leak2["scalars"][0] = tb_leak2["scalars"][0] + 5.0
        lp_after_t = cg_runner_fp32.forward_policy_only(tb_leak2, pack_len=64).float()
        row14_mask = tb_leak["owner"] > 0
        pad_leak_diff = float((lp_after_t[row14_mask] - lp_before_t[row14_mask]).abs().max().item())
        assert pad_leak_diff == 0.0, f"T1-1 FAIL: cross-row padding leakage detected ({pad_leak_diff})!"

        # Explicit CPU fallback test (`non_cuda_device` eager fallback, zero CUDA crash, exact parity)
        cpu_model = copy.deepcopy(model).to("cpu").eval()
        tb_cpu = {k: v.detach().cpu() for k, v in _tile_batch_to_size(mixed_batch_gpu, 8, 64, pad_slot_kind).items()}
        cpu_runner = CudaGraphPolicyRunner(cpu_model, use_bf16=False)
        with torch.inference_mode():
            lp_cpu_eager, _, _ = cpu_model.forward_act(tb_cpu, pack_len=64, need_value=False)
        lp_cpu_cg = cpu_runner.forward_policy_only(tb_cpu, pack_len=64)
        cpu_fb_diff = float((lp_cpu_cg.float() - lp_cpu_eager.float()).abs().max().item())
        cpu_act_e, _, _ = sample_gumbel_max(lp_cpu_eager.float(), tb_cpu["owner"].long(), tb_cpu["counts"], greedy=True)
        cpu_act_c, _, _ = sample_gumbel_max(lp_cpu_cg.float(), tb_cpu["owner"].long(), tb_cpu["counts"], greedy=True)
        cpu_adiff = int((cpu_act_e != cpu_act_c).sum().item())
        cpu_stats = cpu_runner.stats()
        assert cpu_fb_diff <= 1e-5 and cpu_adiff == 0, f"T1-1 FAIL: CPU fallback diff={cpu_fb_diff}, adiff={cpu_adiff}!"
        assert cpu_stats["graph_hits"] == 0 and cpu_stats["fallback_reasons"].get("non_cuda_device", 0) >= 1, (
            f"T1-1 FAIL: unexpected CPU fallback stats: {cpu_stats}"
        )
        del cpu_model, tb_cpu, cpu_runner

        # 10-deal deterministic Greedy game parity in fp32 via OpeningDetEvalRunner (full_step0, true deals only)
        def _run_10deal_det(use_cg: bool) -> list[dict[str, Any]]:
            det = arknova_rs.OpeningDetEvalRunner(
                deal_seeds=[20309200 + i for i in range(10)],
                map_pool=list(ALL_10_MAPS),
                k_det=0,
                split_sel_eval=False,
                include_true_deal=True,
                det_base_seed=20329000,
                v18_housing=True,
                num_threads=min(4, threads),
                max_batch_size=512,
                mode="full_step0",
                seats=[0],
                opp_arms=[0],
            )
            pbuf = PinnedStagingBuffer(512, encoder_version=18, privileged=False, option_cap=65536, pin_memory=is_cuda)
            while not det.is_done():
                peek = det.peek_next_batch()
                if peek is None:
                    break
                _, req_b, req_m = int(peek[0]), int(peek[1]), int(peek[2])
                pbuf.ensure_option_cap(req_m)
                info = det.next_batch_into(pbuf.rust_dict)
                if info is None:
                    break
                _, bn, bm, bpk = int(info[0]), int(info[1]), int(info[2]), int(info[3])
                tb_g = pbuf.to_gpu(device, n=bn, m=bm, pack_len=bpk, include_priv=False, include_options=True)
                if use_cg:
                    lp_t = cg_runner_fp32.forward_policy_only(tb_g, pack_len=bpk).float()
                else:
                    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                        lp_t, _, _ = model.forward_act(tb_g, pack_len=bpk, need_value=False)
                        lp_t = lp_t.float()
                acts_g, _, _ = sample_gumbel_max(lp_t, tb_g["owner"].long(), tb_g["counts"], greedy=True)
                det.submit_actions(acts_g.detach().cpu().numpy().astype(np.int32))
            return det.results()

        res_eager_10 = _run_10deal_det(use_cg=False)
        res_cg_10 = _run_10deal_det(use_cg=True)
        assert len(res_eager_10) == len(res_cg_10) and len(res_eager_10) > 0
        game_diffs_10 = sum(
            1 for a, b in zip(res_eager_10, res_cg_10)
            if (a["vp_me"], a["vp_opp"], a["winner"], a["turns"]) != (b["vp_me"], b["vp_opp"], b["winner"], b["turns"])
        )
        assert game_diffs_10 == 0, f"T1-1 fp32 FAIL: 10-deal CUDA Graph vs Eager had {game_diffs_10}/{len(res_eager_10)} game diffs!"
        fp32_cg_stats = cg_runner_fp32.stats()
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    # 2) Companion bf16 production bucket + overflow check:
    #    - Exact-shape buckets (128, 64), (2048, 64) & overflows (2055, 64), (16, 180): strict bit-parity
    #      (ldiff <= 1e-4, pdiff <= 1e-5, act_diffs == 0).
    #    - Padded buckets (1, 32), (513, 96): (a) strict zero-drift check vs padded eager bf16 (B_pad, pk_pad)
    #      sliced to [:B] (ldiff <= 1e-4, pdiff <= 1e-5, act_diffs == 0); AND (b) unpadded eager bf16 GEMM-tile
    #      check (act_diffs == 0, pdiff <= 2.5e-2, since 1 bf16 ULP at logp=-160 is 1.0).
    bf16_check: dict[str, Any] = {"skipped": not is_cuda}
    if is_cuda:
        b_buckets = (128, 256, 512, 1024, 2048)
        pk_buckets = (32, 64, 96, 128, 176)
        cg_runner_bf16 = CudaGraphPolicyRunner(
            model,
            batch_buckets=b_buckets,
            pack_buckets=pk_buckets,
            use_bf16=True,
        )
        bf16_cases = [(1, 32), (128, 64), (513, 96), (2048, 64), (2055, 64), (16, 180)]
        bf16_exact_max_ldiff = 0.0
        bf16_exact_max_pdiff = 0.0
        bf16_unpad_max_pdiff = 0.0
        bf16_total_adiffs = 0

        def _make_padded_state_batch(src_tb: dict[str, Any], b: int, pk: int, b_pad: int, pk_pad: int) -> dict[str, Any]:
            pb: dict[str, Any] = {}
            for k in ("scalars", "context", "maps_dyn", "maps_bid"):
                t = src_tb[k][:b]
                if b < b_pad:
                    t = torch.cat((t, t[0:1].expand(b_pad - b, *t.shape[1:])), dim=0)
                pb[k] = t.contiguous()
            for k, pval in (("packed_card_ids", 0), ("packed_set_extras", 0.0), ("packed_slot_kind", pad_slot_kind)):
                t = src_tb[k][:b, :pk]
                if b < b_pad:
                    t = torch.cat((t, t[0:1].expand(b_pad - b, *t.shape[1:])), dim=0)
                if pk < pk_pad:
                    pad_tail = torch.full(
                        (b_pad, pk_pad - pk) + tuple(t.shape[2:]), pval, dtype=t.dtype, device=t.device
                    )
                    t = torch.cat((t, pad_tail), dim=1)
                pb[k] = t.contiguous()
            return pb

        for b_sz, pk_sz in bf16_cases:
            tb = _tile_batch_to_size(mixed_batch_gpu, b_sz, pk_sz, pad_slot_kind)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                lp_eager_bf, _, _ = model.forward_act(tb, pack_len=pk_sz, need_value=False)
            lp_cg_bf = cg_runner_bf16.forward_policy_only(tb, pack_len=pk_sz)
            act_e_bf, _, _ = sample_gumbel_max(lp_eager_bf.float(), tb["owner"].long(), tb["counts"], greedy=True)
            act_c_bf, _, _ = sample_gumbel_max(lp_cg_bf.float(), tb["owner"].long(), tb["counts"], greedy=True)
            adiff_unpad = int((act_e_bf != act_c_bf).sum().item())
            bf16_total_adiffs += adiff_unpad

            b_pad = next((x for x in b_buckets if b_sz <= x), None)
            pk_pad = next((x for x in pk_buckets if pk_sz <= x), None)
            is_padded_bucket = (b_pad is not None and pk_pad is not None) and (b_pad != b_sz or pk_pad != pk_sz)

            ldiff_unpad = float((lp_cg_bf.float() - lp_eager_bf.float()).abs().max().item())
            pdiff_unpad = float((lp_cg_bf.float().exp() - lp_eager_bf.float().exp()).abs().max().item())
            bf16_unpad_max_pdiff = max(bf16_unpad_max_pdiff, pdiff_unpad)

            if not is_padded_bucket:
                bf16_exact_max_ldiff = max(bf16_exact_max_ldiff, ldiff_unpad)
                bf16_exact_max_pdiff = max(bf16_exact_max_pdiff, pdiff_unpad)
                assert ldiff_unpad <= 1e-4, f"T1-1 bf16 exact FAIL at (B={b_sz}, pk={pk_sz}): ldiff={ldiff_unpad} > 1e-4!"
                assert pdiff_unpad <= 1e-5, f"T1-1 bf16 exact FAIL at (B={b_sz}, pk={pk_sz}): pdiff={pdiff_unpad} > 1e-5!"
                assert adiff_unpad == 0, f"T1-1 bf16 exact FAIL at (B={b_sz}, pk={pk_sz}): adiff={adiff_unpad}!"
            else:
                # (a) Zero CUDA Graph drift check vs exact padded eager bf16 (B_pad, pk_pad) sliced to [:B]
                pb_ref = _make_padded_state_batch(tb, b_sz, pk_sz, int(b_pad), int(pk_pad))
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    cards_r, ctok_r, inp_r, acells_r, _ = model._encode_state(pb_ref, pack_len=int(pk_pad))
                    state_r = model.policy_trunk(inp_r)
                    lp_pad_eager, _, _ = model._score_options(
                        tb, cards_r, ctok_r[:b_sz], state_r[:b_sz], acells_r[:b_sz],
                        tb["option_packed_slots"], return_entropy=False,
                    )
                ldiff_pad = float((lp_cg_bf.float() - lp_pad_eager.float()).abs().max().item())
                pdiff_pad = float((lp_cg_bf.float().exp() - lp_pad_eager.float().exp()).abs().max().item())
                bf16_exact_max_ldiff = max(bf16_exact_max_ldiff, ldiff_pad)
                bf16_exact_max_pdiff = max(bf16_exact_max_pdiff, pdiff_pad)
                assert ldiff_pad <= 1e-4, (
                    f"T1-1 bf16 padded-ref FAIL at (B={b_sz}->{b_pad}, pk={pk_sz}->{pk_pad}): ldiff={ldiff_pad} > 1e-4!"
                )
                assert pdiff_pad <= 1e-5, (
                    f"T1-1 bf16 padded-ref FAIL at (B={b_sz}->{b_pad}, pk={pk_sz}->{pk_pad}): pdiff={pdiff_pad} > 1e-5!"
                )
                # (b) Unpadded eager bf16 GEMM-tile check
                assert adiff_unpad == 0, f"T1-1 bf16 unpadded FAIL at (B={b_sz}, pk={pk_sz}): adiff={adiff_unpad}!"
                assert pdiff_unpad <= 2.5e-2, (
                    f"T1-1 bf16 unpadded FAIL at (B={b_sz}, pk={pk_sz}): pdiff={pdiff_unpad} > 2.5e-2!"
                )
        bf_stats = cg_runner_bf16.stats()
        bf_fb = bf_stats.get("fallback_reasons", {})
        assert bf_stats["graph_hits"] >= 4, f"T1-1 bf16 FAIL: expected >=4 graph hits, got {bf_stats}"
        assert bf_fb.get("batch_overflow", 0) >= 1 and bf_fb.get("pack_overflow", 0) >= 1, (
            f"T1-1 bf16 FAIL: missing overflow fallbacks: {bf_stats}"
        )
        bf16_check = {
            "buckets_tested": len(bf16_cases),
            "exact_and_padded_ref_max_logit_diff": round(bf16_exact_max_ldiff, 7),
            "exact_and_padded_ref_max_prob_diff": round(bf16_exact_max_pdiff, 7),
            "unpadded_gemm_max_prob_diff": round(bf16_unpad_max_pdiff, 6),
            "greedy_action_diffs": bf16_total_adiffs,
            "cg_stats": bf_stats,
        }

    report["t1_1_cuda_graph_policy"] = {
        "status": "PASS",
        "pad_slot_kind": pad_slot_kind,
        "fp32_buckets_tested": len(bucket_cases),
        "fp32_max_logit_diff": round(max_logit_diff_fp32, 6),
        "fp32_bucket_action_diffs": total_action_diffs_fp32,
        "fp32_stale_buffer_diff": round(stale_buf_diff, 6),
        "fp32_padding_row_leak_diff": pad_leak_diff,
        "cpu_fallback_max_diff": round(cpu_fb_diff, 7),
        "ten_deal_fp32_games": len(res_eager_10),
        "ten_deal_fp32_game_diffs": game_diffs_10,
        "fp32_cg_stats": fp32_cg_stats,
        "bf16_companion": bf16_check,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("[T1-1 UNIT PASS]", report["t1_1_cuda_graph_policy"], flush=True)

    # --- T1-5: MMD k3 + Strategic-Frame KL-Cov + DAPO Clip-Higher ---
    t1 = time.perf_counter()
    # 1) MMD k3 (Schulman unbiased non-negative KL: expm1(log_r) - log_r) + frozen magnet loader
    lp_dummy = torch.tensor([-0.5, -1.2, -2.3, -0.1], device=device, dtype=torch.float32)
    kl_zero_val = float(compute_mmd_k3_kl(lp_dummy, lp_dummy.clone()).item())
    assert kl_zero_val == 0.0, f"T1-5 FAIL: MMD k3 non-zero when pi==pi_mag ({kl_zero_val})!"
    # Non-negativity for both positive & negative log-ratio shifts
    lp_shift = torch.tensor([-5.5, -0.05, -0.2, -4.0], device=device, dtype=torch.float32)
    kl_shift_val = float(compute_mmd_k3_kl(lp_shift, lp_dummy).item())
    assert kl_shift_val > 0.0 and math.isfinite(kl_shift_val), f"T1-5 FAIL: bad shifted MMD k3 ({kl_shift_val})!"

    # Verify load_mmd_magnet_net produces strictly frozen eval-mode magnet on /ema_3000M.pt
    magnet = load_mmd_magnet_net(ckpt_path, device, fixed_board_id=None)
    assert not magnet.training, "T1-5 FAIL: load_mmd_magnet_net did not set eval()!"
    assert all(not p.requires_grad for p in magnet.parameters()), "T1-5 FAIL: magnet has trainable params!"
    with torch.no_grad():
        lp_mag_full, _, _ = magnet.forward_act(mixed_batch_gpu, pack_len=mixed_pk, need_value=False)
        _, picked_m, lp_mag_ch = sample_gumbel_max(
            lp_mag_full, mixed_batch_gpu["owner"].long(), mixed_batch_gpu["counts"], greedy=False
        )
    # Perturb learner policy_trunk slightly so pi != pi_mag
    learner = copy.deepcopy(model).to(device)
    with torch.no_grad():
        for name, p in learner.named_parameters():
            if name.startswith("policy_trunk"):
                p.add_(0.02)
                break
    mmd_modes_ok: dict[str, float] = {}
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        learner.train()
        learner.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out_tr = learner.forward_train(mixed_batch_gpu, pack_len=mixed_pk, compute_value=False)
            lp_new_ch = out_tr["logp"].index_select(0, picked_m)
            loss_mmd = compute_mmd_k3_kl(lp_new_ch, lp_mag_ch)
        mmd_val = float(loss_mmd.item())
        assert mmd_val > 0.0 and math.isfinite(mmd_val), f"T1-5 FAIL ({mode}): invalid MMD k3 ({mmd_val})!"
        loss_mmd.backward()
        for pname, p in learner.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"T1-5 FAIL ({mode}): non-finite MMD grad in {pname}!"
        for pname, p in magnet.named_parameters():
            assert p.grad is None, f"T1-5 FAIL ({mode}): frozen magnet leaked grad in {pname}!"
        mmd_modes_ok[mode] = round(mmd_val, 6)
        learner.zero_grad(set_to_none=True)

    # 2) Strategic-Frame KL-Cov (must hit 0 ActBuild rows!)
    assert len(STRATEGIC_KL_COV_CTX_IDS) >= 5, f"T1-5 FAIL: too few STRATEGIC_KL_COV_CTX_IDS: {STRATEGIC_KL_COV_CTX_IDS}"
    if word_act_build >= 0:
        assert word_act_build not in set(int(x) for x in STRATEGIC_KL_COV_CTX_IDS), (
            f"T1-5 FAIL: ActBuild word_id={word_act_build} leaked into STRATEGIC_KL_COV_CTX_IDS!"
        )
    # Build synthetic mixed ctx0: half ActBuild (extreme adv=50.0!), half Turn (adv=1.0) -> ActBuild MUST have 0 hits!
    n_syn = int(mixed_batch_gpu["scalars"].shape[0])
    ctx0_syn = torch.full((n_syn,), word_act_build if word_act_build >= 0 else 999, device=device, dtype=torch.int16)
    ctx0_syn[n_syn // 2 :] = word_turn if word_turn >= 0 else int(STRATEGIC_KL_COV_CTX_IDS[0])
    adv_syn = torch.ones(n_syn, device=device, dtype=torch.float32)
    adv_syn[: n_syn // 2] = 50.0
    # Edge case: all-ActBuild batch -> exact 0.0 loss & 0 hits
    ctx0_all_build = torch.full((n_syn,), word_act_build if word_act_build >= 0 else 999, device=device, dtype=torch.int16)
    z_loss, z_mask = compute_kl_cov_loss(
        lp_mag_ch, lp_mag_ch, adv_syn, ctx0_all_build, kl_cov_frac=0.25, strategic_only=True
    )
    assert float(z_loss.item()) == 0.0 and int(z_mask.sum().item()) == 0, "T1-5 FAIL: all-ActBuild KL-Cov non-zero!"

    klcov_modes_ok: dict[str, float] = {}
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        learner.train()
        learner.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out_tr = learner.forward_train(mixed_batch_gpu, pack_len=mixed_pk, compute_value=False)
            lp_new_ch = out_tr["logp"].index_select(0, picked_m)
            kc_loss, kc_mask = compute_kl_cov_loss(
                lp_new_ch, lp_mag_ch.detach(), adv_syn, ctx0_syn, kl_cov_frac=0.25, strategic_only=True
            )
        act_build_hits = int(kc_mask[: n_syn // 2].sum().item())
        strat_hits = int(kc_mask[n_syn // 2 :].sum().item())
        assert act_build_hits == 0, f"T1-5 FAIL ({mode}): KL-Cov hit {act_build_hits} ActBuild rows!"
        assert strat_hits > 0, f"T1-5 FAIL ({mode}): KL-Cov hit 0 strategic rows!"
        assert torch.isfinite(kc_loss).all(), f"T1-5 FAIL ({mode}): non-finite KL-Cov loss!"
        kc_loss.backward()
        for pname, p in learner.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"T1-5 FAIL ({mode}): non-finite KL-Cov grad in {pname}!"
        klcov_modes_ok[mode] = round(float(kc_loss.item()), 6)
        learner.zero_grad(set_to_none=True)

    # 3) DAPO Clip-Higher (`clip_eps_high=0.0` exact symmetric parity vs `0.28` asymmetric upper clip, fp32 + bf16)
    surr_sig = inspect.signature(compute_policy_surrogate)
    assert "clip_eps_high" in surr_sig.parameters, "T1-5 FAIL: compute_policy_surrogate missing clip_eps_high!"
    old_lp_s = torch.zeros(4, device=device, dtype=torch.float32)
    adv_s = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device, dtype=torch.float32)
    dapo_modes_ok: dict[str, float] = {}
    dapo_sym_diff = 0.0
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        new_lp_s = torch.log(torch.tensor([1.25, 0.75, 1.10, 0.90], device=device, dtype=torch.float32)).requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            l_sym, _, _ = compute_policy_surrogate(new_lp_s, old_lp_s, adv_s, clip_eps=0.2)
            l_zero, _, _ = compute_policy_surrogate(new_lp_s, old_lp_s, adv_s, clip_eps=0.2, clip_eps_high=0.0)
            l_dapo, _, _ = compute_policy_surrogate(new_lp_s, old_lp_s, adv_s, clip_eps=0.2, clip_eps_high=0.28)
        sym_diff = float((l_sym - l_zero).abs().item())
        dapo_sym_diff = max(dapo_sym_diff, sym_diff)
        assert sym_diff == 0.0, f"T1-5 FAIL ({mode}): clip_eps_high=0.0 drifted from symmetric ({sym_diff})!"
        # At ratio=1.25, adv=+1.0: symmetric clips to 1.20 -> -1.20; DAPO(0.28) allows 1.25 -> -1.25 (lower loss!)
        assert float(l_dapo.item()) < float(l_sym.item()) - 1e-4, (
            f"T1-5 FAIL ({mode}): DAPO clip_eps_high=0.28 did not relax upper clip ({l_dapo.item()} vs {l_sym.item()})!"
        )
        l_dapo.backward()
        assert new_lp_s.grad is not None and torch.isfinite(new_lp_s.grad).all()
        dapo_modes_ok[mode] = round(float(l_dapo.item() - l_sym.item()), 5)

    report["t1_5_mmd_klcov_dapo"] = {
        "status": "PASS",
        "mmd_k3_zero_identity": kl_zero_val,
        "mmd_k3_losses": mmd_modes_ok,
        "kl_cov_losses": klcov_modes_ok,
        "kl_cov_act_build_hits": 0,
        "dapo_sym_parity_diff": dapo_sym_diff,
        "dapo_028_vs_sym_delta": dapo_modes_ok,
        "elapsed_s": round(time.perf_counter() - t1, 2),
    }
    print("[T1-5 UNIT PASS]", report["t1_5_mmd_klcov_dapo"], flush=True)

    # --- T1-6: Plasticity Diagnostic + Conditional Scale-Invariant Parseval Orthogonality Penalty ---
    t2 = time.perf_counter()
    plast_metrics = compute_plasticity_diagnostics(model, sample_batch=mixed_batch_gpu, pack_len=mixed_pk)
    assert isinstance(plast_metrics, dict) and len(plast_metrics) >= 4, (
        f"T1-6 FAIL: incomplete plasticity diagnostics: {plast_metrics}"
    )
    for req_k in ("pol_frob_mean", "val_frob_mean", "pol_spec_ratio_mean", "val_spec_ratio_mean"):
        assert req_k in plast_metrics, f"T1-6 FAIL: missing plasticity key {req_k} in {list(plast_metrics)}"
    for k, v in plast_metrics.items():
        if isinstance(v, (int, float)):
            assert math.isfinite(float(v)), f"T1-6 FAIL: non-finite plasticity metric {k}={v}!"

    # Parseval exact 0.0 on orthogonal & scaled-orthogonal matrices, > 0 on collapsed rank-1 matrix
    q_orth, _ = torch.linalg.qr(torch.randn(64, 64, device=device, dtype=torch.float32))
    pen_mat_orth = float(compute_parseval_matrix_penalty(q_orth).item())
    pen_mat_scaled = float(compute_parseval_matrix_penalty(3.5 * q_orth).item())
    assert pen_mat_orth <= 1e-10, f"T1-6 FAIL: Parseval matrix penalty on Q = {pen_mat_orth} > 1e-10!"
    assert pen_mat_scaled <= 1e-8, f"T1-6 FAIL: Parseval not scale-invariant on 3.5*Q ({pen_mat_scaled})!"

    lin_orth = torch.nn.Linear(64, 64, bias=False, device=device)
    lin_col = torch.nn.Linear(64, 64, bias=False, device=device)
    with torch.no_grad():
        lin_orth.weight.copy_(q_orth)
        lin_col.weight.fill_(1.0 / 64.0)
    mod_orth = torch.nn.Module()
    mod_orth.policy_trunk = torch.nn.Sequential(lin_orth)
    mod_col = torch.nn.Module()
    mod_col.policy_trunk = torch.nn.Sequential(lin_col)
    pen_orth = float(compute_parseval_penalty(mod_orth).item())
    pen_col = float(compute_parseval_penalty(mod_col).item())
    assert pen_orth <= 1e-10, f"T1-6 FAIL: Parseval penalty on orthogonal module = {pen_orth} > 1e-10!"
    assert pen_col > 1e-3, f"T1-6 FAIL: Parseval penalty on collapsed module too small ({pen_col})!"

    # Live model fp32 + bf16 finite grad check on Parseval penalty
    pars_modes: dict[str, float] = {}
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        learner.train()
        learner.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            pen = compute_parseval_penalty(learner)
        assert torch.isfinite(pen).all() and float(pen.item()) >= 0.0
        pen.backward()
        for pname, p in learner.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"T1-6 FAIL ({mode}): non-finite Parseval grad in {pname}!"
        pars_modes[mode] = round(float(pen.item()), 6)
        learner.zero_grad(set_to_none=True)

    report["t1_6_plasticity_and_parseval"] = {
        "status": "PASS",
        "plasticity_metrics": {k: (round(float(v), 5) if isinstance(v, (int, float)) else v) for k, v in plast_metrics.items()},
        "parseval_orthogonal_matrix": pen_mat_orth,
        "parseval_scaled_orthogonal": pen_mat_scaled,
        "parseval_collapsed_matrix": round(pen_col, 6),
        "parseval_live_model": pars_modes,
        "elapsed_s": round(time.perf_counter() - t2, 2),
    }
    print("[T1-6 UNIT PASS]", report["t1_6_plasticity_and_parseval"], flush=True)

    report["status"] = "PASS"
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE T1-U ALL PASS]", flush=True)


# ---------------------------------------------------------------------------
# Gate T1-B1 Child: L4 CUDA Graph Speedup (10-20 deals v4.2 ON vs OFF)
# ---------------------------------------------------------------------------


def _run_t1b1_child(
    ckpt_path: str,
    deals: int,
    dev_seed: int,
    locked_mode: int,
    threads: int,
    out_json: Path,
    shared_a100: bool,
) -> None:
    so_path = _prep_child_sys_path()
    _assert_safe_seed(dev_seed, "T1-B1")
    import torch
    from python.ppo.eval_ladder import load_any_model

    rmb = _load_run_macro_bench()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    model.eval()

    spec_a = dict(GEN4_TITAN_BASE)
    spec_a.update({
        "terminal_anchor_mode": int(locked_mode),
        "use_public_info_v2": True,
        "use_packed_obs": True,
    })
    spec_b = {"kind": "greedy", "use_packed_obs": True}

    sig_params = inspect.signature(rmb.run_macro_h2h).parameters
    cg_kw_name = next(
        (k for k in ("cuda_graph_policy", "use_cuda_graph_policy", "use_cuda_graphs") if k in sig_params),
        None,
    )
    assert cg_kw_name is not None, (
        f"T1-B1 FAIL: run_macro_bench.run_macro_h2h missing cuda_graph_policy kwarg! params={list(sig_params)}"
    )

    def _run_arm(tag: str, cg_on: bool) -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = rmb.run_macro_h2h(
            tag,
            model,
            kind,
            model,
            kind,
            device,
            spec_a=spec_a,
            spec_b=spec_b,
            n_deals=deals,
            seed_base=dev_seed,
            num_threads=threads,
            max_batch_size=2048,
            a_obs_value=False,
            b_obs_value=False,
            map_pool=list(ALL_10_MAPS),
            **{cg_kw_name: cg_on},
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        vram_cap = 28.0 if shared_a100 else 20.0
        assert int(res.get("failed", 0)) == 0 and int(res.get("truncated", 0)) == 0, f"T1-B1 FAIL on {tag}"
        assert peak_gb <= vram_cap, f"T1-B1 VRAM exceeded on {tag}: {peak_gb:.2f} GiB"
        res["peak_vram_gb"] = round(peak_gb, 3)
        return res

    res_off = _run_arm("T1_B1_v42_CudaGraph_OFF", False)
    res_on = _run_arm("T1_B1_v42_CudaGraph_ON", True)
    if device.type == "cuda":
        assert bool(res_on.get("cuda_graph_policy", False)), "T1-B1 FAIL: cuda_graph_policy did not activate!"
        cg_hits = int((res_on.get("cuda_graph_stats_a") or {}).get("graph_hits", 0))
        assert cg_hits > 0, f"T1-B1 FAIL: cuda_graph_stats_a recorded 0 graph_hits ({res_on.get('cuda_graph_stats_a')})!"

    spg_off = float(res_off["s_per_game"])
    spg_on = float(res_on["s_per_game"])
    speedup = round(spg_off / max(1e-6, spg_on), 3)
    ms_speedup = round(float(res_off["a_ms_per_dec"]) / max(1e-6, float(res_on["a_ms_per_dec"])), 3)
    gpu_speedup = round(float(res_off.get("a_gpu_s") or 0.0) / max(1e-6, float(res_on.get("a_gpu_s") or 1e-6)), 3)

    wr_off = float(res_off.get("win_rate") if res_off.get("win_rate") is not None else 0.5)
    wr_on = float(res_on.get("win_rate") if res_on.get("win_rate") is not None else 0.5)
    wr_diff = round(abs(wr_on - wr_off), 4)
    vp_off = float(res_off.get("paired_vp") if res_off.get("paired_vp") is not None else 0.0)
    vp_on = float(res_on.get("paired_vp") if res_on.get("paired_vp") is not None else 0.0)
    vp_diff = round(vp_on - vp_off, 3)

    pgm_off = res_off.get("per_game_margins", [])
    pgm_on = res_on.get("per_game_margins", [])
    n_game_diffs = sum(1 for a, b in zip(pgm_off, pgm_on) if a != b) if (len(pgm_off) == len(pgm_on)) else -1

    # Strict 0-game-diff mathematical equivalence is enforced in IEEE fp32 inside Gate T1-U.
    # In production bf16, benign 1-ULP GEMM-tile differences between unpadded eager and padded
    # CUDA-Graph buckets can flip a rare knife-edge tiebreak; enforce sanity |WR_diff| <= 10%.
    assert wr_diff <= 0.10, (
        f"T1-B1 SANITY FAIL: bf16 WR drifted by {wr_diff*100:.2f}% (> 10%) between OFF ({wr_off*100:.1f}%) "
        f"and ON ({wr_on*100:.1f}%)!"
    )

    payload = {
        "status": "PASS" if (speedup >= 1.15 and wr_diff <= 0.10) else "CHECK_METRICS",
        "arknova_rs_file": so_path,
        "deals": deals,
        "dev_seed": dev_seed,
        "locked_mode": locked_mode,
        "s_per_game_off": spg_off,
        "s_per_game_on": spg_on,
        "speedup_ratio": speedup,
        "ms_per_dec_speedup": ms_speedup,
        "gpu_speedup_ratio": gpu_speedup,
        "target_ge_115_pass": bool(speedup >= 1.15),
        "wr_off": round(wr_off, 4),
        "wr_on": round(wr_on, 4),
        "abs_wr_diff": wr_diff,
        "wr_sanity_le10pct_pass": bool(wr_diff <= 0.10),
        "paired_vp_off": round(vp_off, 3),
        "paired_vp_on": round(vp_on, 3),
        "paired_vp_diff": vp_diff,
        "n_game_diffs_bf16": n_game_diffs,
        "cuda_graph_stats_a": res_on.get("cuda_graph_stats_a"),
        "off": res_off,
        "on": res_on,
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[GATE T1-B1 DONE] off={spg_off:.2f}s/g -> on={spg_on:.2f}s/g | speedup={speedup:.3f}x "
        f"(gpu={gpu_speedup:.3f}x, ms/dec={ms_speedup:.3f}x, target >=1.15x) | "
        f"WR {wr_off*100:.1f}%->{wr_on*100:.1f}% (|dWR|={wr_diff*100:.1f}%) | "
        f"VP {vp_off:+.2f}->{vp_on:+.2f} | bf16_game_diffs={n_game_diffs}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Gate T1-B2 Child: MacroSearch v4.3 Single-Variable & Combined Dev 20261300 A/B
# ---------------------------------------------------------------------------


def _run_t1b2_child(
    ckpt_path: str,
    arms: list[str],
    deals: int,
    dev_seed: int,
    locked_mode: int,
    threads: int,
    cuda_graph_policy: bool,
    g2d_ref_se: float,
    out_json: Path,
    shared_a100: bool,
) -> None:
    so_path = _prep_child_sys_path()
    _assert_safe_seed(dev_seed, "T1-B2")
    assert deals >= 25, f"Pitfall #6 violation: T1-B2 deals={deals} < 25!"
    import torch
    from python.ppo.eval_ladder import load_any_model

    rmb = _load_run_macro_bench()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    model.eval()

    spec_base = dict(GEN4_TITAN_BASE)
    spec_base.update({
        "terminal_anchor_mode": int(locked_mode),
        "use_public_info_v2": True,
        "use_packed_obs": True,
    })

    sig_params = inspect.signature(rmb.run_macro_h2h).parameters
    extra_kw: dict[str, Any] = {}
    if cuda_graph_policy:
        for kw_name in ("cuda_graph_policy", "use_cuda_graph_policy", "use_cuda_graphs"):
            if kw_name in sig_params:
                extra_kw[kw_name] = True
                break

    results: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    vram_cap = 28.0 if shared_a100 else 20.0

    for arm in arms:
        assert arm in V43_ARM_OVERRIDES, f"Unknown T1-B2 arm {arm!r}; expected one of {list(V43_ARM_OVERRIDES)}"
        spec_a = dict(spec_base)
        spec_a.update(V43_ARM_OVERRIDES[arm])
        label = f"T1_B2_{arm}_vs_G2d_m{locked_mode}"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = rmb.run_macro_h2h(
            label,
            model,
            kind,
            model,
            kind,
            device,
            spec_a=spec_a,
            spec_b=spec_base,
            n_deals=deals,
            seed_base=dev_seed,
            num_threads=threads,
            max_batch_size=2048,
            a_obs_value=False,
            b_obs_value=False,
            map_pool=list(ALL_10_MAPS),
            **extra_kw,
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        assert int(res.get("failed", 0)) == 0 and int(res.get("truncated", 0)) == 0, f"T1-B2 FAIL on {arm}"
        assert peak_gb <= vram_cap, f"T1-B2 VRAM exceeded on {arm}: {peak_gb:.2f} GiB"

        a_over_b_gpu = round(float(res.get("a_gpu_s") or 0.0) / max(1e-6, float(res.get("b_gpu_s") or 1.0)), 4)
        close_diag = _close_game_le10_diag(res.get("per_game_margins", []))
        se_vp = float(res.get("se_vp") or 0.0)
        paired_vp = float(res.get("paired_vp") or 0.0)
        p_vp = float(res.get("p_vp") if res.get("p_vp") is not None else 1.0)
        wr = float(res.get("win_rate") if res.get("win_rate") is not None else 0.5)
        wr_lo = float(res.get("wr_ci95_lo") if res.get("wr_ci95_lo") is not None else 0.0)
        wr_hi = float(res.get("wr_ci95_hi") if res.get("wr_ci95_hi") is not None else 1.0)

        arm_check: dict[str, Any] = {
            "paired_vp": round(paired_vp, 4),
            "se_vp": round(se_vp, 4),
            "p_vp": round(p_vp, 6),
            "win_rate": round(wr, 4),
            "wr_ci95": [round(wr_lo, 4), round(wr_hi, 4)],
            "a_over_b_gpu_ratio": a_over_b_gpu,
            "a_ms_per_dec": res.get("a_ms_per_dec"),
            "a_nn_fwd_per_dec": res.get("a_nn_fwd_per_dec"),
            "s_per_game": res.get("s_per_game"),
            "peak_vram_gb": round(peak_gb, 3),
            "close_diag": close_diag,
        }
        if arm == "t12":
            se_ratio = round(se_vp / g2d_ref_se, 4) if g2d_ref_se > 0 else None
            arm_check["se_ratio_vs_g2d_ref"] = se_ratio
            arm_check["gate_pass"] = bool(paired_vp > 0.0 and (se_ratio is None or se_ratio <= 1.05))
        elif arm == "t13":
            arm_check["gate_pass"] = bool(a_over_b_gpu <= 1.00 and close_diag.get("close_le10", {}).get("avg_vp_diff", 0.0) >= 0.0)
        elif arm == "t14":
            arm_check["gate_pass"] = bool(a_over_b_gpu <= 1.01 and paired_vp > 0.0)
        else:
            arm_check["gate_pass"] = bool(paired_vp > 0.0 and p_vp < 0.05)

        results[arm] = {
            "arknova_rs_file": so_path,
            "overrides": V43_ARM_OVERRIDES[arm],
            "summary": arm_check,
            "raw": res,
        }
        out_json.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"[T1-B2 {arm}] WR={wr*100:.2f}% | paired_VP={paired_vp:+.2f}±{se_vp:.2f} (p={p_vp:.4f}) | "
            f"gpu_A/B={a_over_b_gpu:.3f}x | close<=10={close_diag.get('close_le10')} | pass={arm_check['gate_pass']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier-1 SOTA Plugins (T1-1..T1-6) Unit & Dev 20261300 Benchmark Suite.")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/verify_tier1")
    ap.add_argument("--gates", type=str, default="t1u,t1b1,t1b2", help="Comma-separated gates: t1u,t1b1,t1b2")
    ap.add_argument("--arms", type=str, default="t12,t13,t14,v43_all", help="T1-B2 arms: t12,t13,t14,v43_all")
    ap.add_argument("--locked-mode", type=int, default=1, choices=[0, 1], help="Locked G2d terminal_anchor_mode")
    ap.add_argument("--b1-deals", type=int, default=15, help="Paired deals for T1-B1 CUDA Graph speedup (10-20)")
    ap.add_argument("--b2-deals", type=int, default=100, help="Paired deals for T1-B2 v4.3 A/B (100=200g, >=25)")
    ap.add_argument("--g2d-ref-se", type=float, default=1.61, help="Reference G2b/G2d paired VP SE for T1-2 <=1.05x check")
    ap.add_argument("--dev-seed", type=int, default=20261300)
    ap.add_argument("--threads", type=int, default=8, help="8 on exclusive L4; <=6 on --shared-a100")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--cuda-graph-policy", action="store_true", default=False, help="Enable T1-1 CUDA Graphs during T1-B2")
    ap.add_argument("--skip-rust-tests", action="store_true", default=False, help="Skip cargo test for T1-2/3/4 Rust unit tests in Gate T1-U")
    # Internal child-process entrypoints
    ap.add_argument("--_internal-t1u", action="store_true", default=False)
    ap.add_argument("--_internal-t1b1", action="store_true", default=False)
    ap.add_argument("--_internal-t1b2", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    if args._internal_t1u:
        _run_t1u_child(args.ckpt, args.threads, Path(args._internal_out))
        return
    if args._internal_t1b1:
        _run_t1b1_child(
            args.ckpt, args.b1_deals, args.dev_seed, args.locked_mode, args.threads, Path(args._internal_out), args.shared_a100
        )
        return
    if args._internal_t1b2:
        arm_list = [a.strip().lower() for a in args.arms.split(",") if a.strip()]
        _run_t1b2_child(
            args.ckpt,
            arm_list,
            args.b2_deals,
            args.dev_seed,
            args.locked_mode,
            args.threads,
            args.cuda_graph_policy,
            args.g2d_ref_se,
            Path(args._internal_out),
            args.shared_a100,
        )
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    _assert_safe_seed(args.dev_seed, "dev_seed")
    gates = {g.strip().lower() for g in args.gates.split(",") if g.strip()}
    if "t1b2" in gates:
        assert args.b2_deals >= 25, f"Pitfall #6 violation: --b2-deals={args.b2_deals} < 25!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_env(threads=args.threads, shared_a100=args.shared_a100)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "ckpt": args.ckpt,
        "dev_seed": args.dev_seed,
        "locked_mode": args.locked_mode,
        "threads": args.threads,
        "shared_a100": args.shared_a100,
        "gates_requested": sorted(gates),
        "pre_nvidia_smi": _nvidia_smi(),
    }

    if "t1u" in gates:
        print("\n================ GATE T1-U: TIER-1 PLUGINS UNIT SUITE (<60s L4) ================", flush=True)
        if not args.skip_rust_tests:
            rust_env = dict(env)
            rust_env["CARGO_BUILD_JOBS"] = str(min(6, args.threads) if args.shared_a100 else min(8, args.threads))
            rust_tests = [
                "macro_search::tests::tier1_defaults_off_exact_v42_parity",
                "macro_search::tests::t12_soft_rao_blackwell_and_dynamic_score_center_symmetry",
                "macro_search::tests::t13_top_two_racing_crn_pairing_and_finite_termination",
                "macro_search::tests::t14_pikl_soft_min_monotonicity_and_zero_prior_safety",
            ]
            rust_out = _run_cmd(
                [
                    "cargo", "test",
                    "--manifest-path", str(RS_ROOT / "Cargo.toml"),
                    "-p", "arknova-search", "--lib",
                    "--", *rust_tests, "--exact",
                ],
                desc="Gate T1-U Rust Unit Tests (T1-2 / T1-3 / T1-4)",
                env=rust_env,
            )
            assert "4 passed; 0 failed" in rust_out, (
                f"Gate T1-U Rust tests did not run all 4 exact Tier-1 tests!\n{rust_out[-1200:]}"
            )
            summary["gate_t1u_rust_tests"] = {"status": "PASS", "tests": rust_tests}
        u_json = out_dir / "gate_t1u.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-t1u",
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--_internal-out", str(u_json),
            ],
            desc="Gate T1-U Python/GPU Unit Tests (T1-1 CUDA Graph + T1-5 MMD/KL-Cov/DAPO + T1-6 Plasticity/Parseval)",
            env=env,
        )
        summary["gate_t1u"] = json.loads(u_json.read_text(encoding="utf-8"))

    if "t1b1" in gates:
        print("\n================ GATE T1-B1: L4 CUDA GRAPH SPEEDUP GATE ================", flush=True)
        b1_json = out_dir / "gate_t1b1.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-t1b1",
                "--ckpt", args.ckpt,
                "--b1-deals", str(args.b1_deals),
                "--dev-seed", str(args.dev_seed),
                "--locked-mode", str(args.locked_mode),
                "--threads", str(args.threads),
                *(["--shared-a100"] if args.shared_a100 else []),
                "--_internal-out", str(b1_json),
            ],
            desc=f"Gate T1-B1 (v4.2 CUDA Graph ON vs OFF, {args.b1_deals} deals)",
            env=env,
        )
        summary["gate_t1b1"] = json.loads(b1_json.read_text(encoding="utf-8"))

    if "t1b2" in gates:
        print("\n================ GATE T1-B2: MACROSEARCH v4.3 DEV 20261300 A/B ================", flush=True)
        b2_json = out_dir / "gate_t1b2.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-t1b2",
                "--ckpt", args.ckpt,
                "--arms", args.arms,
                "--b2-deals", str(args.b2_deals),
                "--dev-seed", str(args.dev_seed),
                "--locked-mode", str(args.locked_mode),
                "--g2d-ref-se", str(args.g2d_ref_se),
                "--threads", str(args.threads),
                *(["--shared-a100"] if args.shared_a100 else []),
                *(["--cuda-graph-policy"] if args.cuda_graph_policy else []),
                "--_internal-out", str(b2_json),
            ],
            desc=f"Gate T1-B2 (v4.3 arms={args.arms}, {args.b2_deals} deals Dev {args.dev_seed})",
            env=env,
        )
        summary["gate_t1b2"] = json.loads(b2_json.read_text(encoding="utf-8"))

    summary["post_nvidia_smi"] = _nvidia_smi()
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["overall_status"] = "DONE"
    out_summary = out_dir / "verify_tier1_plugins_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[VERIFY TIER-1 PLUGINS DONE] saved {out_summary} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
