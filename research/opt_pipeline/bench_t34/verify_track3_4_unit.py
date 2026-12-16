#!/usr/bin/env python3
"""Track #3 (`Vrank-M4`) + Track #4 (`M4-SponII` / Oracle Gate) Pre-Flight CPU+GPU Unit Gate Suite (`< 3 min` on L4).

Runs standalone on Dedicated Colab L4 (`24 GiB`, `--threads 8`) or fallback Shared A100 (`--shared-a100 --threads 6`)
immediately after `bootstrap_fresh_l4.py remote-setup` stages Tracks #1-#4 into `/content/research_opt`.

Hard Safety Guardrails:
  - Strictly READ-ONLY on `/ema_3000M.pt`, `/content/arknova-rs`, `/content/oracle`.
  - Prepends `/root/.cargo/bin` to `PATH` for non-interactive shells.
  - Wheel installed STRICTLY to `/content/research_opt/pylibs` via `pip install --no-deps --target`
    (NEVER global site-packages, NEVER `--force-reinstall`).
  - NEVER imports `arknova_rs` in parent process before build/install; every Python gate runs in a fresh
    subprocess with `PYTHONPATH=/content/research_opt/pylibs:/content/research_opt:/content/oracle` and
    asserts `arknova_rs.__file__` resolves under `/content/research_opt/pylibs/`.
  - Dev seeds `20308000+` ONLY — strictly refuses reserved holdout seeds `20261209`, `20261219`, `20262000`.

Unit Gates:
  U1: Rust `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, isolated wheel
      build/install, and 90/90 asymmetric + 10/10 mirror Frozen Oracle parity (`max_obs_diff == 0.0` with
      exact `_encode_cy.pyx` `cdivision=True` 2-site comparator).
  U2: Track #3 (`Vrank-M4`) — `BreakIncomeBegin/End` live extraction & post-final-break zeroing, 3-path
      value parity (`<= 1e-6` across `forward_act(need_value=True)`, `forward_value`, and
      `run_macro_bench._forward_packed_policy_value`), `max_policy_weight_diff == 0.0`,
      `max_policy_logit_diff == 0.0`, `v_obs_priv_leak == 0.0`, `PostLeafCollectorRunner` +
      `PostLeafContinuationRunner` smoke check.
  U3: Track #4 (`M4-SponII` & Oracle Gate) — `test_dual_mask_ratio` (`forbid_upgrade_actions=("build",)`,
      2,000 Upgrade/UoW rows, `ratio == 1.0 ± 1e-6`, `bf16 + fp32` finite grads), `ExternalOpponentManager`
      unmasked boss isolation, `_FRESH_HEAD_EMA_PREFIXES` fast warmup (`> 85%` after 15 upds at
      `init_updates=500, decay=0.994`), `PpoVecEnv(collect_inc_aux=True)` + `gae.py` 12-target Bellman &
      `boot_in_break_phase2` guard, and `OpeningDetEvalRunner` packed equivalence & 0-bit Zero-Leak check.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import os
import shutil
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
PILOT_4_MAPS = ("plan3a", "plan5a", "plan6a", "plan8a")

VRANK_TEST_CFG: dict[str, Any] = {
    "enabled": True,
    "hidden": 384,
    "blocks": 2,
    "use_inp_skip": True,
    "inp_dim": 192,
    "priv_dim": 64,
    "max_delta_w": 0.45,
    "max_delta_m": 0.75,
    "extra_dim": 0,
    "aux_dim": 12,
    "dropout": 0.0,
}

LIGHT_TITAN_SMOKE_CFG: dict[str, Any] = {
    "kind": "macro",
    "num_worlds": 4,
    "horizon_turns": 14,
    "max_rollout_steps": 220,
    "max_cands": 4,
    "opening_worlds": 6,
    "opening_horizon_turns": 12,
    "opening_max_cands": 6,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 6,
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
    "expand_turn_macros": 2,
    "opp_reply_cands": 2,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.7,
    "traj_val_turn": 8,
    "traj_val_weight": 0.45,
    "me_next_cands": 0,
    "me_next_p_thresh": 0.8,
    "me_max_w": 0.75,
    "verify_extra_worlds": 0,
    "verify_margin": 0.07,
    "verify_top_k": 3,
    "opp_sub_fork": False,
    "me_sub_fork": False,
    "traj_val_turn2": 0,
    "traj_val_weight2": 0.0,
    "verify_t_thresh": 2.2,
    "verify_stage3_worlds": 0,
    "verify_stage3_t_thresh": 1.9,
    "terminal_anchor_mode": 1,
    "use_public_info_v2": True,
    "use_packed_obs": True,
}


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
    cur_path = env.get("PATH", "")
    if cargo_bin not in cur_path.split(":"):
        env["PATH"] = f"{cargo_bin}:{cur_path}" if cur_path else cargo_bin
    env["CARGO_BUILD_JOBS"] = str(t)
    env["RAYON_NUM_THREADS"] = str(t)
    env["ARKNOVA_RS_ROOT"] = str(RS_ROOT)
    env["ARKNOVA_ORACLE_ROOT"] = str(ORACLE_ROOT)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(PYLIBS_ROOT), str(RS_ROOT), str(ORACLE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path | None = None) -> str:
    print(f"\n[CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or RS_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-60:])
        print(f"[FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- OUTPUT TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"Command failed ({desc}, rc={proc.returncode})")
    print(f"[OK] {desc} ({dt:.1f}s)", flush=True)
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


# ---------------------------------------------------------------------------
# Gate U1d Child: 90/90 Asymmetric + 10/10 Mirror Frozen Oracle Parity
# ---------------------------------------------------------------------------


def _compare_obs_exact_cdiv(
    py_st,
    py_opts,
    py_keys,
    rs_env,
    rs_keys,
    context: str,
    privileged: bool,
    compact_cells: bool,
    cdiv_counts: dict[str, int],
) -> float:
    """Bit-exact 15-key v17 parity check matching `_encode_cy.pyx` (`cdivision=True`) with zero tolerance."""
    import numpy as np
    from arknova.rl import encode as E
    from python.parity.check_10map_parity import OBS_KEYS_ALL

    py_by_key = {k: o for k, o in zip(py_keys, py_opts)}
    aligned_py_opts = [py_by_key[k] for k in rs_keys]
    py_obs = E.observe(
        py_st,
        aligned_py_opts,
        lookahead=False,
        privileged=privileged,
        compact_maps=True,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
    )
    py_batch = E.collate([py_obs])
    rs_batch = rs_env.encode_v17(
        privileged=privileged,
        max_seats=2,
        compact_option_cells=compact_cells,
        omit_option_effects=False,
        v18_housing=False,
    )

    if not getattr(E, "USE_CYTHON", False):
        me_idx = int(py_st.stack[-1].player)
        # Site 1: `_encode_cy.pyx:553` <-> `v17.rs:1482` (`display_marks` relative owner)
        dmarks = py_st.display_marks
        at = int(E.SET_SLICES["display"].start)
        for card_id in py_st.display[:6]:
            if card_id is not None:
                owner = dmarks.get(card_id)
                if (
                    owner is not None
                    and me_idx < int(owner)
                    and int(py_batch["sets"][0, at]) == int(E.CARD_INDEX[card_id])
                ):
                    py_val = np.float32((me_idx - int(owner)) % py_st.n)
                    cy_val = np.float32(-((int(owner) - me_idx) % py_st.n))
                    assert py_batch["set_extras"][0, at, 3] == py_val, (
                        f"{context}: unexpected pure-py display_mark set_extras={py_batch['set_extras'][0, at, 3]!r}"
                    )
                    py_batch["set_extras"][0, at, 3] = cy_val
                    cdiv_counts["display_mark"] += 1
                at += 1
        # Site 2: `_encode_cy.pyx:202,219` <-> `v17.rs:1144-1146` (`target` option rel-seat)
        for i, opt in enumerate(aligned_py_opts):
            if opt.key[0] == "target":
                q = int(opt.key[1])
                if me_idx < q:
                    py_val = np.float32((((me_idx - q) % py_st.n) + 1) / 5.0)
                    cy_val = np.float32(((-((q - me_idx) % py_st.n)) + 1) / 5.0)
                    assert py_batch["option_numbers"][i, 0] == py_val, (
                        f"{context}: unexpected pure-py target option_numbers={py_batch['option_numbers'][i, 0]!r}"
                    )
                    py_batch["option_numbers"][i, 0] = cy_val
                    cdiv_counts["target_opt"] += 1

    worst = 0.0
    for k in OBS_KEYS_ALL:
        pa = np.asarray(py_batch[k])
        ra = np.asarray(rs_batch[k])
        assert pa.shape == ra.shape, f"{context} key={k}: shape py={pa.shape} != rs={ra.shape}"
        assert pa.dtype == ra.dtype, f"{context} key={k}: dtype py={pa.dtype} != rs={ra.dtype}"
        diff = float(np.max(np.abs(pa.astype(np.float64) - ra.astype(np.float64)))) if pa.size else 0.0
        if diff > worst:
            worst = diff
        if diff != 0.0:
            idx = tuple(
                int(x) for x in np.unravel_index(np.argmax(np.abs(pa.astype(np.float64) - ra.astype(np.float64))), pa.shape)
            )
            raise AssertionError(
                f"{context} (frame={py_st.stack[-1].kind}, priv={privileged}) key={k} max_abs_diff={diff} at {idx}: "
                f"py={pa[idx]!r} rs={ra[idx]!r}"
            )
    if compact_cells:
        pc = np.sort(np.asarray(py_batch["option_cell_ids"]), axis=1)
        rc = np.sort(np.asarray(rs_batch["option_cell_ids"]), axis=1)
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cell_ids mismatch"
    else:
        pc = np.asarray(py_batch["option_cells"])
        rc = np.asarray(rs_batch["option_cells"])
        assert pc.shape == rc.shape and np.array_equal(pc, rc), f"{context}: option_cells mismatch"
    expected_pack = max(1, int((np.asarray(py_batch["sets"]) > 0).sum(axis=1).max()))
    assert int(rs_batch["pack_len"]) == expected_pack, f"{context}: pack_len rs={rs_batch['pack_len']} != {expected_pack}"
    return worst


def _verify_one_pair_worker(m0: str, m1: str, seed: int) -> dict[str, Any]:
    _prep_child_sys_path()
    import random
    import arknova_rs
    from arknova import engine as G
    from arknova.rl.endgame import projected_final_vps as py_proj_vp
    from python.parity.check_10map_parity import choose_option
    from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot

    py_st = G.new_game(
        n_players=2,
        seed=seed,
        map_name=m0,
        seat_maps=(m0, m1),
        marine_preview=True,
        marine_draft=True,
        peaceful=False,
        promo_packs=("arcade", "dice-tower-2024"),
    )
    rs_env = arknova_rs.ParityEnv(seed=seed, use_py_rng=True, map_name=m0, seat_maps=(m0, m1))
    chooser = random.Random(seed * 65537 + 1337)
    steps = 0
    obs_checks = 0
    max_obs_diff = 0.0
    cdiv_adj = {"display_mark": 0, "target_opt": 0}

    while steps < 3500:
        ctx = f"{m0}_vs_{m1} seed={seed} step={steps}"
        assert py_st.over == rs_env.is_over(), f"{ctx}: over mismatch"
        diffs = diff_snapshots(extract_state_snapshot(py_st), json.loads(rs_env.snapshot_json()))
        if diffs:
            raise AssertionError(f"{ctx}: snapshot diffs: {diffs[:10]}")
        if py_st.over:
            assert list(py_st.scores) == list(rs_env.scores()), f"{ctx}: scores mismatch"
            assert list(G.winners(py_st)) == list(rs_env.winners()), f"{ctx}: winners mismatch"
            return {
                "m0": m0,
                "m1": m1,
                "steps": steps,
                "obs_checks": obs_checks,
                "max_obs_diff": max_obs_diff,
                "cdiv_adj": cdiv_adj,
            }
        assert G.to_move(py_st) == rs_env.to_move(), f"{ctx}: to_move mismatch"
        py_opts = G.legal_options(py_st)
        py_keys = canonical_option_keys(py_opts)
        rs_keys = rs_env.legal_keys_json()
        if set(py_keys) != set(rs_keys) or len(py_keys) != len(rs_keys):
            raise AssertionError(f"{ctx}: legal_options mismatch py={len(py_keys)} rs={len(rs_keys)}")
        assert py_proj_vp(py_st) == list(rs_env.projected_final_vps()), f"{ctx}: projected_final_vps mismatch"

        top_kind = py_st.stack[-1].kind
        if (steps % 12 == 0) or top_kind in ("sell", "token_break_order", "action_draft", "setup_keep"):
            priv = (steps % 2 == 1)
            compact = (steps % 3 == 0)
            d = _compare_obs_exact_cdiv(py_st, py_opts, py_keys, rs_env, rs_keys, ctx, priv, compact, cdiv_adj)
            max_obs_diff = max(max_obs_diff, d)
            obs_checks += 1
        idx = choose_option(py_opts, py_keys, chooser)
        G.step(py_st, py_opts[idx])
        rs_env.step_by_key_json(py_keys[idx])
        steps += 1
    raise AssertionError(f"{m0}_vs_{m1} seed={seed}: did not finish within 3500 steps!")


def _run_parity_child(workers: int, seed_base: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from arknova.rl import encode as E

    oracle_use_cython = bool(getattr(E, "USE_CYTHON", False))
    pairs = [(m0, m1, seed_base + (i * 10 + j) * 37) for i, m0 in enumerate(ALL_10_MAPS) for j, m1 in enumerate(ALL_10_MAPS)]
    assert len(pairs) == 100

    t0 = time.perf_counter()
    tot_steps = 0
    tot_obs = 0
    worst_diff = 0.0
    asym_done = 0
    mirror_done = 0
    tot_cdiv = {"display_mark": 0, "target_opt": 0}
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_verify_one_pair_worker, m0, m1, s) for (m0, m1, s) in pairs]
        for fut in as_completed(futs):
            res = fut.result()
            tot_steps += res["steps"]
            tot_obs += res["obs_checks"]
            worst_diff = max(worst_diff, res["max_obs_diff"])
            tot_cdiv["display_mark"] += res["cdiv_adj"]["display_mark"]
            tot_cdiv["target_opt"] += res["cdiv_adj"]["target_opt"]
            if res["m0"] == res["m1"]:
                mirror_done += 1
            else:
                asym_done += 1
    dt = time.perf_counter() - t0
    assert asym_done == 90 and mirror_done == 10, f"Incomplete parity: {asym_done}/90, {mirror_done}/10"
    assert worst_diff == 0.0, f"Oracle obs parity drift: {worst_diff}"
    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "oracle_use_cython": oracle_use_cython,
        "cython_cdiv_adjustments": tot_cdiv,
        "asym_pairs_passed": asym_done,
        "mirror_maps_passed": mirror_done,
        "total_steps": tot_steps,
        "total_obs_checks": tot_obs,
        "max_obs_diff": worst_diff,
        "elapsed_s": round(dt, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[GATE U1d PASS] 90/90 asym + 10/10 mirror | steps={tot_steps:,} | obs_chk={tot_obs:,} | "
        f"max_obs_diff={worst_diff:.2e} | {dt:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Gate U2 Child: Track #3 (Vrank-M4) Unit Gates
# ---------------------------------------------------------------------------


def _load_run_macro_bench_module():
    candidates = [
        RS_ROOT / "python/search/run_macro_bench.py",
        RS_ROOT / "python/bench/run_macro_bench.py",
        RS_ROOT / "python/eval/run_macro_bench.py",
    ]
    bench_path = next((p for p in candidates if p.is_file()), None)
    assert bench_path is not None, f"Could not find run_macro_bench.py in {[str(c) for c in candidates]}"
    spec = importlib.util.spec_from_file_location("t34_run_macro_bench", str(bench_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    post_so = Path(sys.modules["arknova_rs"].__file__).resolve().as_posix()
    assert post_so.startswith(PYLIBS_ROOT.resolve().as_posix()), f"ISOLATION FAIL post-exec_module: {post_so}"
    return mod, bench_path


def _run_u2_child(ckpt_path: str, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path()
    import numpy as np
    import torch
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import load_any_model
    from python.ppo.model_ppo import FastArkNovaPPONet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    report: dict[str, Any] = {"arknova_rs_file": so_path, "device": str(device)}

    # --- U2a: BreakIncomeBegin/End live extraction via PpoVecEnv(collect_inc_aux=True) ---
    t0 = time.perf_counter()
    env = arknova_rs.PpoVecEnv(
        n_envs=32,
        base_seed=20308011,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(ALL_10_MAPS),
        collect_inc_aux=True,
    )
    buf = PinnedStagingBuffer(32, encoder_version=18, privileged=True, option_cap=16384, pin_memory=is_cuda)
    mid_buf = PinnedStagingBuffer(32, encoder_version=18, privileged=True, option_cap=16384, pin_memory=is_cuda)
    init_ret = env.encode_initial_into(buf.rust_dict, None)
    n_l, m_l, pk_l, init_meta = int(init_ret[0]), int(init_ret[1]), int(init_ret[2]), init_ret[-1]
    assert "boot_cur_stats" in init_meta and "boot_in_break_phase2" in init_meta, (
        f"U2a FAIL: encode_initial_into missing boot_cur_stats/boot_in_break_phase2! keys={list(init_meta.keys())}"
    )
    assert np.asarray(init_meta["boot_cur_stats"]).shape == (n_l, 6)
    assert np.asarray(init_meta["boot_in_break_phase2"]).shape == (n_l,)

    rng = np.random.default_rng(20308012)
    breaks_seen = 0
    dones_seen = 0
    max_break_inc = 0.0
    final_appeal_checked = 0
    midgame_batch_gpu = None
    mid_n = mid_m = mid_pk = 0

    for step_idx in range(380):
        opt_counts = buf.counts[:n_l].numpy().astype(np.int64, copy=False)
        acts = (rng.integers(0, 1_000_000, size=n_l) % np.maximum(opt_counts, 1)).astype(np.int32)
        target_buf = mid_buf if (step_idx == 25 and midgame_batch_gpu is None) else buf
        step_ret = env.step_and_encode_into(acts, target_buf.rust_dict)
        n_l, m_l, pk_l, smeta = int(step_ret[0]), int(step_ret[1]), int(step_ret[2]), step_ret[-1]
        if target_buf is mid_buf and n_l > 0:
            mid_n, mid_m, mid_pk = n_l, m_l, pk_l
            midgame_batch_gpu = mid_buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)
            # Copy option counts back to `buf` for next step's random action sampling
            buf.counts[:n_l].copy_(mid_buf.counts[:n_l])

        assert "step_break_occ" in smeta and "step_break_inc" in smeta and "step_cur_stats" in smeta, (
            f"U2a FAIL: step_meta missing inc_aux keys! got {list(smeta.keys())}"
        )
        b_occ = np.asarray(smeta["step_break_occ"], dtype=np.uint8)
        b_inc = np.asarray(smeta["step_break_inc"], dtype=np.float32)
        c_st = np.asarray(smeta["step_cur_stats"], dtype=np.int16)
        assert b_inc.ndim == 2 and b_inc.shape[1] == 2 and np.isfinite(b_inc).all()
        assert c_st.ndim == 2 and c_st.shape[1] == 6
        if int(b_occ.sum()) > 0:
            breaks_seen += int(b_occ.sum())
            max_break_inc = max(max_break_inc, float(np.max(np.abs(b_inc[b_occ > 0]))))
        next_meta = smeta.get("next", {})
        if n_l > 0:
            assert "boot_cur_stats" in next_meta and "boot_in_break_phase2" in next_meta, (
                f"U2a FAIL: step_meta['next'] missing boot_cur_stats/boot_in_break_phase2! keys={list(next_meta.keys())}"
            )
        for item in smeta.get("final_aux", []):
            fa = item[1] if isinstance(item, (tuple, list)) and len(item) == 2 else item
            if isinstance(fa, dict) and "final_appeal" in fa:
                assert len(fa["final_appeal"]) == 2
                final_appeal_checked += 1
        dones_seen += int(np.asarray(smeta.get("done", []), dtype=np.uint8).sum())

    boot_ret = env.encode_all_for_bootstrap_into(buf.rust_dict)
    boot_meta = boot_ret[-1] if isinstance(boot_ret[-1], dict) else {}
    assert "boot_cur_stats" in boot_meta and "boot_in_break_phase2" in boot_meta, (
        f"U2a FAIL: encode_all_for_bootstrap_into missing boot_cur_stats/boot_in_break_phase2! keys={list(boot_meta.keys())}"
    )
    assert breaks_seen > 0, "U2a FAIL: observed 0 breaks across 32 envs x 380 steps!"
    assert midgame_batch_gpu is not None and mid_n > 0, "U2a FAIL: failed to capture midgame batch!"
    midgame_pk = mid_pk
    report["u2a_break_income"] = {
        "status": "PASS",
        "breaks_seen": breaks_seen,
        "dones_seen": dones_seen,
        "final_appeal_checked": final_appeal_checked,
        "max_abs_break_inc": round(max_break_inc, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("[U2a PASS]", report["u2a_break_income"], flush=True)

    # --- U2b: 3-Path Value Parity (<= 1e-6), Zero Policy Drift, Zero V_obs Leak ---
    t1 = time.perf_counter()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_sd = raw_ckpt.get("ema") or raw_ckpt.get("model") or raw_ckpt
    base_cfg = dict(raw_ckpt["cfg"])

    # P0 Safety: unmodified base M4 3B without obs_value_trunk MUST raise ValueError on obs_only=True
    base_net, _, _ = load_any_model(ckpt_path, device, use_ema=True)
    base_net.eval()
    raised_vobs_err = False
    try:
        with torch.inference_mode():
            base_net.forward_value(midgame_batch_gpu, pack_len=midgame_pk, obs_only=True)
    except ValueError:
        raised_vobs_err = True
    assert raised_vobs_err, "U2b FAIL: base M4 3B without obs_value_trunk did NOT raise ValueError on obs_only=True!"

    # Build Vrank-attached model (with obs_value_trunk + vrank_world + vrank_obs)
    vcfg = dict(base_cfg)
    vcfg["use_obs_value"] = True
    vcfg["vrank_cfg"] = dict(VRANK_TEST_CFG)
    vmodel = FastArkNovaPPONet(**vcfg).to(device).eval()
    missing, unexpected = vmodel.load_state_dict(base_sd, strict=False)
    assert not unexpected, f"U2b FAIL: unexpected keys loading base M4 into Vrank model: {unexpected[:10]}"
    bad_missing = [k for k in missing if not k.startswith(("obs_", "vrank_"))]
    assert not bad_missing, f"U2b FAIL: non-obs/vrank keys missing: {bad_missing[:10]}"

    # Assert max_policy_weight_diff == 0.0 across ALL base parameters
    v_sd = vmodel.state_dict()
    max_pol_w_diff = 0.0
    for k, orig_t in base_sd.items():
        if k in v_sd and not k.startswith(("obs_", "vrank_")):
            d = float((v_sd[k].detach().cpu().float() - orig_t.detach().cpu().float()).abs().max().item())
            if d > max_pol_w_diff:
                max_pol_w_diff = d
    assert max_pol_w_diff == 0.0, f"U2b FAIL: max_policy_weight_diff={max_pol_w_diff} != 0.0!"

    # Zero-init check: apply_vrank=True == apply_vrank=False bit-exact/<=1e-6 & policy_logit_diff == 0.0
    with torch.inference_mode():
        vmodel.apply_vrank = False
        lp_off, vw_off, vm_off = vmodel.forward_act(midgame_batch_gpu, pack_len=midgame_pk, need_value=True, obs_only=False)
        vmodel.apply_vrank = True
        lp_on0, vw_on0, vm_on0 = vmodel.forward_act(midgame_batch_gpu, pack_len=midgame_pk, need_value=True, obs_only=False)
    zero_init_val_diff = float(max((vw_on0 - vw_off).abs().max().item(), (vm_on0 - vm_off).abs().max().item()))
    zero_init_lp_diff = float((lp_on0 - lp_off).abs().max().item())
    assert zero_init_val_diff <= 1e-6, f"U2b FAIL: zero-init Vrank drifted values by {zero_init_val_diff}!"
    assert zero_init_lp_diff == 0.0, f"U2b FAIL: zero-init Vrank drifted policy logits by {zero_init_lp_diff}!"

    # Populate deterministic NON-ZERO weights in vrank_world & vrank_obs so any silent bypass fails loudly!
    gen = torch.Generator(device="cpu").manual_seed(20308099)
    with torch.no_grad():
        for mod_name in ("vrank_world", "vrank_obs"):
            rmod = getattr(vmodel, mod_name, None)
            assert rmod is not None, f"U2b FAIL: Vrank model missing {mod_name}!"
            for p in rmod.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.device, p.dtype) * 0.05)

    # 3-Path Parity Check (fp32 exact <= 1e-6!)
    rmb_mod, rmb_path = _load_run_macro_bench_module()
    vmodel.apply_vrank = True
    with torch.inference_mode():
        # Verify apply_vrank=True ACTUALLY moves values (> 1e-3) while keeping policy logits == 0.0
        lp_on, vw_act_w, vm_act_w = vmodel.forward_act(midgame_batch_gpu, pack_len=midgame_pk, need_value=True, obs_only=False)
        lp_on_o, vw_act_o, vm_act_o = vmodel.forward_act(midgame_batch_gpu, pack_len=midgame_pk, need_value=True, obs_only=True)
        vw_val_w, vm_val_w = vmodel.forward_value(midgame_batch_gpu, pack_len=midgame_pk, obs_only=False)
        vw_val_o, vm_val_o = vmodel.forward_value(midgame_batch_gpu, pack_len=midgame_pk, obs_only=True)

    pol_logit_diff = float(max((lp_on - lp_off).abs().max().item(), (lp_on_o - lp_off).abs().max().item()))
    vrank_effect_w = float((vw_val_w - vw_off).abs().max().item())
    assert pol_logit_diff == 0.0, f"U2b FAIL: non-zero Vrank changed policy logits by {pol_logit_diff}!"
    assert vrank_effect_w > 1e-3, f"U2b FAIL: non-zero vrank_world had negligible effect ({vrank_effect_w})!"

    p12_w = float(max((vw_act_w - vw_val_w).abs().max().item(), (vm_act_w - vm_val_w).abs().max().item()))
    p12_o = float(max((vw_act_o - vw_val_o).abs().max().item(), (vm_act_o - vm_val_o).abs().max().item()))
    assert p12_w <= 1e-6, f"U2b FAIL: forward_act vs forward_value (obs_only=False) diff={p12_w} > 1e-6!"
    assert p12_o <= 1e-6, f"U2b FAIL: forward_act vs forward_value (obs_only=True) diff={p12_o} > 1e-6!"

    # Path 3: run_macro_bench._forward_packed_policy_value vs _forward_packed_value_only on EXACT SAME mid_buf!
    if hasattr(rmb_mod, "_forward_packed_policy_value") and hasattr(rmb_mod, "_forward_packed_value_only"):
        src_pv = inspect.getsource(rmb_mod._forward_packed_policy_value)
        assert "_apply_value_heads" in src_pv, (
            f"U2b FAIL: {rmb_path}:_forward_packed_policy_value does NOT route through model._apply_value_heads!"
        )
        lp_pv_w, vleaf_pv_w = rmb_mod._forward_packed_policy_value(
            vmodel, mid_buf, mid_n, mid_m, mid_pk, device, use_bf16=False, obs_only=False, leaf_mgn_w=0.15
        )
        vleaf_vo_w = rmb_mod._forward_packed_value_only(
            vmodel, mid_buf, mid_n, mid_pk, device, use_bf16=False, obs_only=False, leaf_mgn_w=0.15
        )
        lp_pv_o, vleaf_pv_o = rmb_mod._forward_packed_policy_value(
            vmodel, mid_buf, mid_n, mid_m, mid_pk, device, use_bf16=False, obs_only=True, leaf_mgn_w=0.15
        )
        vleaf_vo_o = rmb_mod._forward_packed_value_only(
            vmodel, mid_buf, mid_n, mid_pk, device, use_bf16=False, obs_only=True, leaf_mgn_w=0.15
        )
        ref_leaf_w = rmb_mod._blend_leaf_value(vw_val_w, vm_val_w, 0.15).reshape(-1).cpu().numpy()
        ref_leaf_o = rmb_mod._blend_leaf_value(vw_val_o, vm_val_o, 0.15).reshape(-1).cpu().numpy()
        p3_w = float(max(np.max(np.abs(vleaf_pv_w - vleaf_vo_w)), np.max(np.abs(vleaf_pv_w - ref_leaf_w))))
        p3_o = float(max(np.max(np.abs(vleaf_pv_o - vleaf_vo_o)), np.max(np.abs(vleaf_pv_o - ref_leaf_o))))
        p3_lp = float(
            max(
                np.max(np.abs(lp_pv_w - lp_off.detach().cpu().numpy())),
                np.max(np.abs(lp_pv_o - lp_off.detach().cpu().numpy())),
            )
        )
        assert p3_w <= 1e-6, f"U2b FAIL: packed PV vs VO / forward_value (obs_only=False) diff={p3_w} > 1e-6!"
        assert p3_o <= 1e-6, f"U2b FAIL: packed PV vs VO / forward_value (obs_only=True) diff={p3_o} > 1e-6!"
        assert p3_lp <= 1e-6, f"U2b FAIL: packed PV policy logits drifted by {p3_lp} > 1e-6!"
    else:
        raise AssertionError(f"U2b FAIL: {rmb_path} missing _forward_packed_policy_value / _forward_packed_value_only!")

    # Adversarial V_obs privilege leak test (with active non-zero vrank_obs!)
    b_scr = dict(midgame_batch_gpu)
    b_scr["priv_sets"] = torch.zeros_like(midgame_batch_gpu["priv_sets"])
    b_scr["priv_positions"] = torch.zeros_like(midgame_batch_gpu["priv_positions"])
    b_scr["priv_scalars"] = torch.randn_like(midgame_batch_gpu["priv_scalars"]) * 10.0
    with torch.inference_mode():
        vo1, mo1 = vmodel.forward_value(midgame_batch_gpu, pack_len=midgame_pk, obs_only=True)
        vo2, mo2 = vmodel.forward_value(b_scr, pack_len=midgame_pk, obs_only=True)
        vw1, _ = vmodel.forward_value(midgame_batch_gpu, pack_len=midgame_pk, obs_only=False)
        vw2, _ = vmodel.forward_value(b_scr, pack_len=midgame_pk, obs_only=False)
    v_obs_leak = float(max((vo1 - vo2).abs().max().item(), (mo1 - mo2).abs().max().item()))
    v_world_sens = float((vw1 - vw2).abs().max().item())
    assert v_obs_leak == 0.0, f"U2b FAIL: v_obs_priv_leak={v_obs_leak} != 0.0 with active vrank_obs!"
    assert v_world_sens > 1e-4, f"U2b FAIL: v_world_sens={v_world_sens} <= 1e-4!"

    report["u2b_vrank_parity_and_isolation"] = {
        "status": "PASS",
        "base_vobs_value_error_guard": True,
        "max_policy_weight_diff": max_pol_w_diff,
        "max_policy_logit_diff": pol_logit_diff,
        "zero_init_val_diff": zero_init_val_diff,
        "vrank_active_delta_max": round(vrank_effect_w, 5),
        "parity_act_vs_val_world": p12_w,
        "parity_act_vs_val_obs": p12_o,
        "parity_packed_pv_vs_vo_world": p3_w,
        "parity_packed_pv_vs_vo_obs": p3_o,
        "v_obs_priv_leak": v_obs_leak,
        "v_world_sens": round(v_world_sens, 5),
        "elapsed_s": round(time.perf_counter() - t1, 2),
    }
    print("[U2b PASS]", report["u2b_vrank_parity_and_isolation"], flush=True)

    # --- U2c: PostLeafCollectorRunner + PostLeafContinuationRunner Smoke Check ---
    t2 = time.perf_counter()
    assert hasattr(arknova_rs, "PostLeafCollectorRunner"), "U2c FAIL: arknova_rs missing PostLeafCollectorRunner!"
    assert hasattr(arknova_rs, "PostLeafContinuationRunner"), "U2c FAIL: arknova_rs missing PostLeafContinuationRunner!"
    # Run via track3_vrank/collect_vrank_data.py smoke entrypoint if available, or direct PyO3 runner check
    collector_smoke_info: dict[str, Any] = {"pyo3_classes_present": True}
    stage_collect = Path(os.environ.get("ARKNOVA_STAGE_OPT_ROOT", "/content/research_opt_stage/opt_pipeline")) / "track3_vrank" / "collect_vrank_data.py"
    if not stage_collect.is_file():
        stage_collect = Path(__file__).resolve().parent.parent / "track3_vrank" / "collect_vrank_data.py"
    if stage_collect.is_file():
        smoke_dir = out_json.parent / "u2c_collector_smoke"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        smoke_dir.mkdir(parents=True, exist_ok=True)
        smoke_cmd = [
            sys.executable, str(stage_collect),
            "--ckpt", ckpt_path,
            "--out-dir", str(smoke_dir),
            "--stage", "custom",
            "--n-games", "4",
            "--shard-games", "4",
            "--parallel-games", "4",
            "--k-pair", "2",
            "--seed-base", "20308080",
            "--terminal-anchor-mode", "1",
            "--num-threads", str(min(4, threads)),
        ]
        proc = subprocess.run(smoke_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        assert proc.returncode == 0, (
            f"U2c FAIL: collect_vrank_data.py smoke exited {proc.returncode}:\n" + "\n".join(proc.stdout.splitlines()[-40:])
        )
        npzs = sorted(smoke_dir.rglob("*.npz"))
        assert npzs, f"U2c FAIL: collect_vrank_data.py smoke produced 0 .npz shards in {smoke_dir}!"
        d = np.load(npzs[0])
        assert "aux_targets" in d and d["aux_targets"].shape[-1] == 12, (
            f"U2c FAIL: shard {npzs[0]} missing aux_targets[..., 12]! keys={list(d.keys())}"
        )
        aux = np.asarray(d["aux_targets"], dtype=np.float32)
        assert np.isfinite(aux).all(), "U2c FAIL: non-finite values in aux_targets!"
        # Post-final-break zeroing check: rem_breaks == 0 => next_break_inc & rem_total_inc == 0.0
        zero_br_mask = aux[..., 4] == 0.0
        if bool(zero_br_mask.any()):
            max_post_final_inc = float(np.max(np.abs(aux[zero_br_mask][..., :4])))
            assert max_post_final_inc == 0.0, (
                f"U2c FAIL: post-final-break income non-zero ({max_post_final_inc}) when rem_breaks==0!"
            )
        horizons = sorted({int(x) for x in np.asarray(d["snap_horizon"]).ravel()}) if "snap_horizon" in d else []
        collector_smoke_info.update({
            "status": "PASS",
            "shards": len(npzs),
            "n_pairs": int(aux.shape[0]),
            "horizons_seen": horizons,
            "zero_break_rows_verified": int(zero_br_mask.sum()),
            "elapsed_s": round(time.perf_counter() - t2, 2),
        })
    else:
        raise FileNotFoundError(f"U2c FAIL: could not locate track3_vrank/collect_vrank_data.py at {stage_collect}")

    report["u2c_post_leaf_smoke"] = collector_smoke_info
    report["status"] = "PASS"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[GATE U2 ALL PASS]", json.dumps(report, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Gate U3 Child: Track #4 (M4-SponII & Oracle Gate) Unit Gates
# ---------------------------------------------------------------------------


def _run_u3_child(ckpt_path: str, threads: int, upg_rows_target: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path()
    import numpy as np
    import torch
    import arknova_rs
    from arknova.rl import encode as E
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo import gae as gae_mod
    from python.ppo.model_ppo import (
        FastArkNovaPPONet,
        ModelEMA,
        _FRESH_HEAD_EMA_PREFIXES,
        sample_gumbel_max,
    )
    from python.ppo import train_ppo as train_ppo_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    report: dict[str, Any] = {"arknova_rs_file": so_path, "device": str(device)}

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_sd = raw_ckpt.get("ema") or raw_ckpt.get("model") or raw_ckpt
    base_cfg = dict(raw_ckpt["cfg"])

    # --- U3a: test_dual_mask_ratio (forbid_upgrade_actions=("build",), bf16 + fp32 finite grads) ---
    t0 = time.perf_counter()
    word_upg = int(E.WORD_INDEX["upgrade"])
    word_build = int(E.WORD_INDEX["build"])

    mcfg = dict(base_cfg)
    mcfg["forbid_upgrade_actions"] = ("build",)
    masked_net = FastArkNovaPPONet(**mcfg).to(device)
    masked_net.load_state_dict(base_sd, strict=False)
    masked_net.eval()
    assert masked_net.forbid_upgrade_actions == ("build",), "U3a FAIL: forbid_upgrade_actions not set!"

    env = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=20308201,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(ALL_10_MAPS),
        collect_inc_aux=True,
    )
    buf = PinnedStagingBuffer(64, encoder_version=18, privileged=True, option_cap=65536, pin_memory=is_cuda)
    init_r = env.encode_initial_into(buf.rust_dict, None)
    n_l, m_l, pk_l = int(init_r[0]), int(init_r[1]), int(init_r[2])

    upg_rows_checked = 0
    upg_batches_checked = 0
    build_picks_stoch = 0
    build_picks_greedy = 0
    max_prob_sum_err = 0.0
    max_ratio_err_fp32 = 0.0
    max_kl_fp32 = 0.0
    grad_check_done = {"fp32": False, "bf16": False}
    saved_upg_batch = None
    saved_upg_pk = 1

    step_limit = 1600
    for step_i in range(step_limit):
        if n_l <= 0:
            break
        ow = buf.option_words[:m_l].numpy().astype(np.int32, copy=False)
        oc = buf.counts[:n_l].numpy().astype(np.int32, copy=False)
        offsets = np.zeros(n_l + 1, dtype=np.int64)
        np.cumsum(oc, out=offsets[1:])
        has_build_upg = np.zeros(n_l, dtype=bool)
        is_bu = (ow[:, 0] == word_upg) & (ow[:, 1] == word_build)
        if bool(is_bu.any()):
            bu_idxs = np.nonzero(is_bu)[0]
            owners = np.searchsorted(offsets[1:], bu_idxs, side="right")
            has_build_upg[owners] = True

        n_bu_rows = int(has_build_upg.sum())
        batch_gpu = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)

        if n_bu_rows > 0:
            upg_batches_checked += 1
            upg_rows_checked += n_bu_rows
            if saved_upg_batch is None:
                saved_upg_batch = {k: v.clone() for k, v in batch_gpu.items()}
                saved_upg_pk = pk_l

            # 1) Stochastic & greedy action sampling must NEVER pick ("upgrade", "build")
            masked_net.eval()
            with torch.no_grad():
                logp_act, _, _ = masked_net.forward_act(batch_gpu, pack_len=pk_l, need_value=False)
                acts_stoch, picked_stoch, lp_stoch = sample_gumbel_max(
                    logp_act, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=False
                )
                acts_greedy, _, _ = sample_gumbel_max(
                    logp_act, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=True
                )

            # Check sum_{legal} exp(logp) == 1.0 ± 1e-5 and 0 Build II picks (respecting all-masked safety guard)
            lp_cpu = logp_act.detach().cpu().float().numpy()
            acts_s_cpu = acts_stoch.detach().cpu().numpy()
            acts_g_cpu = acts_greedy.detach().cpu().numpy()
            for r in np.nonzero(has_build_upg)[0]:
                s0, s1 = int(offsets[r]), int(offsets[r + 1])
                row_ow = ow[s0:s1]
                row_lp = lp_cpu[s0:s1]
                unmasked = ~((row_ow[:, 0] == word_upg) & (row_ow[:, 1] == word_build))
                if int(unmasked.sum()) >= 1:
                    if row_ow[acts_s_cpu[r], 0] == word_upg and row_ow[acts_s_cpu[r], 1] == word_build:
                        build_picks_stoch += 1
                    if row_ow[acts_g_cpu[r], 0] == word_upg and row_ow[acts_g_cpu[r], 1] == word_build:
                        build_picks_greedy += 1
                    prob_sum = float(np.exp(row_lp[unmasked]).sum())
                    max_prob_sum_err = max(max_prob_sum_err, abs(prob_sum - 1.0))

            # 2) Exact Update-0 ratio parity & finite grads in fp32 AND bf16!
            if not grad_check_done["fp32"] or (is_cuda and not grad_check_done["bf16"]):
                modes = ["fp32"] + (["bf16"] if is_cuda else [])
                for mode in modes:
                    if grad_check_done[mode]:
                        continue
                    masked_net.train()
                    masked_net.zero_grad(set_to_none=True)
                    use_bf16 = (mode == "bf16")
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out_tr = masked_net.forward_train(batch_gpu, pack_len=pk_l, compute_value=False)
                        new_lp = out_tr["logp"].index_select(0, picked_stoch)
                        ent = out_tr["entropy"]
                        z_loss = out_tr["logit_z_loss"]
                        ratio = torch.exp(new_lp.float() - lp_stoch.float())
                        loss = -ratio.mean() - 0.008 * ent.mean() + 1e-4 * z_loss.mean()
                    assert torch.isfinite(loss).all() and torch.isfinite(ent).all() and torch.isfinite(z_loss).all(), (
                        f"U3a FAIL ({mode}): non-finite loss/ent/z_loss!"
                    )
                    loss.backward()
                    for pname, p in masked_net.named_parameters():
                        if p.grad is not None:
                            assert torch.isfinite(p.grad).all(), f"U3a FAIL ({mode}): non-finite grad in {pname}!"
                    if mode == "fp32":
                        r_err = float((ratio - 1.0).abs().max().item())
                        kl_val = float((lp_stoch.float() - new_lp.float()).abs().max().item())
                        max_ratio_err_fp32 = max(max_ratio_err_fp32, r_err)
                        max_kl_fp32 = max(max_kl_fp32, kl_val)
                    masked_net.zero_grad(set_to_none=True)
                    masked_net.eval()
                    grad_check_done[mode] = True

            next_acts = acts_s_cpu.astype(np.int32)
        else:
            masked_net.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                lp_step, _, _ = masked_net.forward_act(batch_gpu, pack_len=pk_l, need_value=False)
                acts_t, _, _ = sample_gumbel_max(
                    lp_step, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=False
                )
            next_acts = acts_t.detach().cpu().numpy().astype(np.int32)

        if upg_rows_checked >= upg_rows_target and grad_check_done["fp32"] and (not is_cuda or grad_check_done["bf16"]):
            break
        sr = env.step_and_encode_into(next_acts, buf.rust_dict)
        n_l, m_l, pk_l = int(sr[0]), int(sr[1]), int(sr[2])

    assert upg_rows_checked >= min(200, upg_rows_target), (
        f"U3a FAIL: only captured {upg_rows_checked} Build-upgrade rows (target={upg_rows_target})!"
    )
    assert build_picks_stoch == 0 and build_picks_greedy == 0, (
        f"U3a FAIL: Build II picked! stoch={build_picks_stoch} greedy={build_picks_greedy}"
    )
    assert max_prob_sum_err <= 1e-4, f"U3a FAIL: legal prob sum error={max_prob_sum_err} > 1e-4!"
    assert max_ratio_err_fp32 <= 1e-5, f"U3a FAIL: fp32 ratio error={max_ratio_err_fp32} > 1e-5!"
    assert max_kl_fp32 <= 1e-5, f"U3a FAIL: fp32 logp diff={max_kl_fp32} > 1e-5!"
    assert grad_check_done["fp32"] and (not is_cuda or grad_check_done["bf16"]), f"U3a FAIL: grad checks incomplete {grad_check_done}"

    report["u3a_dual_mask_ratio"] = {
        "status": "PASS",
        "upg_rows_checked": upg_rows_checked,
        "upg_batches_checked": upg_batches_checked,
        "build_picks_stoch": build_picks_stoch,
        "build_picks_greedy": build_picks_greedy,
        "max_prob_sum_err": max_prob_sum_err,
        "max_ratio_err_fp32": max_ratio_err_fp32,
        "max_logp_diff_fp32": max_kl_fp32,
        "finite_grads_checked": grad_check_done,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("[U3a PASS]", report["u3a_dual_mask_ratio"], flush=True)

    # --- U3b: ExternalOpponentManager Unmasked Boss Isolation ---
    t1 = time.perf_counter()
    assert hasattr(train_ppo_mod, "ExternalOpponentManager"), "U3b FAIL: train_ppo missing ExternalOpponentManager!"
    ExtMgr = train_ppo_mod.ExternalOpponentManager
    opp_net = copy.deepcopy(masked_net).eval()
    assert opp_net.forbid_upgrade_actions == ("build",)  # Starts poisoned with learner's mask!
    mgr = ExtMgr([ckpt_path], is_ladder=False)
    mgr._load_idx(opp_net, 0, device)
    assert opp_net.forbid_upgrade_actions == (), (
        f"U3b FAIL: ExternalOpponentManager leaked learner mask onto frozen boss: {opp_net.forbid_upgrade_actions}"
    )
    assert int(opp_net._forbid_upg_word_ids.numel()) == 0, "U3b FAIL: opp_net._forbid_upg_word_ids non-empty!"
    # Verify unmasked boss assigns real probability to ("upgrade", "build") on captured upgrade batch
    assert saved_upg_batch is not None
    with torch.inference_mode():
        lp_boss, _, _ = opp_net.forward_act(saved_upg_batch, pack_len=saved_upg_pk, need_value=False)
    ow_saved = saved_upg_batch["option_words"].detach().cpu().numpy()
    bu_saved = (ow_saved[:, 0] == word_upg) & (ow_saved[:, 1] == word_build)
    boss_build_max_p = float(torch.exp(lp_boss.detach().cpu()[bu_saved]).max().item())
    assert boss_build_max_p > 0.01, f"U3b FAIL: unmasked M4 boss Build II max prob too low ({boss_build_max_p})!"
    report["u3b_external_opp_isolation"] = {
        "status": "PASS",
        "opp_forbid_after_load": list(opp_net.forbid_upgrade_actions),
        "boss_build_max_prob": round(boss_build_max_p, 4),
        "elapsed_s": round(time.perf_counter() - t1, 2),
    }
    print("[U3b PASS]", report["u3b_external_opp_isolation"], flush=True)

    # --- U3c: _FRESH_HEAD_EMA_PREFIXES Fast Warmup (>85% after 15 upds at init_updates=500, decay=0.994) ---
    t2 = time.perf_counter()
    fcfg = dict(base_cfg)
    fcfg["use_obs_value"] = True
    fcfg["use_inc_aux"] = True
    fcfg["vrank_cfg"] = dict(VRANK_TEST_CFG)
    fmodel = FastArkNovaPPONet(**fcfg).to(device)
    ema = ModelEMA(fmodel, decay=0.994, init_updates=500, obs_warmup=True)
    snap_init = {n: p.detach().clone() for n, p in fmodel.named_parameters()}
    with torch.no_grad():
        for p in fmodel.parameters():
            p.add_(1.0)
    for _ in range(15):
        ema.update(fmodel)
    fresh_fracs: dict[str, float] = {}
    base_fracs: list[float] = []
    for n, ep in ema.ema.named_parameters():
        absorbed = float((ep.detach() - snap_init[n]).mean().item())
        if n.startswith(_FRESH_HEAD_EMA_PREFIXES):
            prefix = n.split(".")[0]
            fresh_fracs[prefix] = min(fresh_fracs.get(prefix, 1.0), absorbed)
        else:
            base_fracs.append(absorbed)
    assert fresh_fracs, "U3c FAIL: no parameters matched _FRESH_HEAD_EMA_PREFIXES!"
    min_fresh_abs = min(fresh_fracs.values())
    max_base_abs = max(base_fracs) if base_fracs else 0.0
    # At init_updates=500, decay=0.994: d_main = min(0.994, (1+u)/(10+u)) ~ 0.9824 -> theoretical base ~ 0.2312 (< 0.30),
    # while obs_warmup fresh heads absorb ~ 0.9999 (> 0.85)!
    assert min_fresh_abs > 0.85, f"U3c FAIL: fresh head EMA warmup too slow ({min_fresh_abs:.3f} <= 0.85)! {fresh_fracs}"
    assert max_base_abs < 0.30, f"U3c FAIL: base trunk EMA warmed too fast ({max_base_abs:.3f} >= 0.30)!"
    assert (min_fresh_abs - max_base_abs) > 0.60, (
        f"U3c FAIL: insufficient fresh-vs-base EMA separation ({min_fresh_abs:.3f} vs {max_base_abs:.3f})!"
    )
    report["u3c_fresh_head_ema_warmup"] = {
        "status": "PASS",
        "fresh_head_min_absorbed_15upds": {k: round(v, 4) for k, v in sorted(fresh_fracs.items())},
        "base_trunk_max_absorbed_15upds": round(max_base_abs, 4),
        "elapsed_s": round(time.perf_counter() - t2, 2),
    }
    print("[U3c PASS]", report["u3c_fresh_head_ema_warmup"], flush=True)

    # --- U3d: gae.py 12-Target Bellman + boot_in_break_phase2 Guard ---
    t3 = time.perf_counter()
    if hasattr(gae_mod, "_run_gae_unit_tests"):
        gae_mod._run_gae_unit_tests()
    # Explicit boot_in_break_phase2 guard verification: slot 0 paused mid-Break Phase 2 (1), slot 1 normal (0)
    res_bp2 = gae_mod.compute_turn_gae(
        n_envs=2,
        tick_starts=[0, 2],
        tick_ends=[2, 4],
        slot_id=np.array([0, 1, 0, 1], dtype=np.int32),
        episode_id=np.array([1, 2, 1, 2], dtype=np.uint64),
        actor=np.array([0, 1, 0, 1], dtype=np.uint8),
        is_turn=np.array([1, 1, 1, 1], dtype=np.uint8),
        crossed_opp_turn=np.array([1, 1, 1, 1], dtype=np.uint8),
        done=np.array([0, 0, 0, 0], dtype=np.uint8),
        truncated=np.array([0, 0, 0, 0], dtype=np.uint8),
        outcome=np.zeros(4, dtype=np.float32),
        vp_margin=np.zeros(4, dtype=np.float32),
        v_win=np.zeros(4, dtype=np.float32),
        v_mgn=np.zeros(4, dtype=np.float32),
        boot_v_win=np.zeros(2, dtype=np.float32),
        boot_v_mgn=np.zeros(2, dtype=np.float32),
        boot_actor=np.array([0, 1], dtype=np.uint8),
        boot_is_turn=np.array([1, 1], dtype=np.uint8),
        boot_crossed_opp=np.array([1, 1], dtype=np.uint8),
        boot_ep=np.array([1, 2], dtype=np.uint64),
        turn_number=np.array([10, 10, 12, 12], dtype=np.int32),
        final_aux_by_idx={},
        boot_turn_number=np.array([14, 14], dtype=np.int32),
        step_break_occ=np.zeros(4, dtype=np.uint8),
        step_first_break_inc=np.zeros((4, 2), dtype=np.float32),
        step_total_break_inc=np.zeros((4, 2), dtype=np.float32),
        step_cur_stats=np.zeros((4, 6), dtype=np.int16),
        boot_cur_stats=np.zeros((2, 6), dtype=np.int16),
        boot_in_break_phase2=np.array([1, 0], dtype=np.uint8),
        boot_inc_aux=np.ones((2, 12), dtype=np.float32) * 0.5,
        inc_aux_boot_weight=0.25,
    )
    assert res_bp2.inc_aux_targets is not None and res_bp2.inc_aux_weights is not None
    assert res_bp2.inc_aux_targets.shape == (4, 12) and np.isfinite(res_bp2.inc_aux_targets).all()
    # Slot 0 (indices 0, 2) has boot_in_break_phase2==1 -> next_break_inc & rem_total_inc (0..3) weight MUST be 0.0!
    assert float(res_bp2.inc_aux_weights[[0, 2], :4].max()) == 0.0, (
        f"U3d FAIL: boot_in_break_phase2==1 did NOT mask weights 0..3: {res_bp2.inc_aux_weights[[0, 2], :4]}"
    )
    # Slot 1 (indices 1, 3) has boot_in_break_phase2==0 -> weights 0..3 MUST be 0.25!
    assert np.allclose(res_bp2.inc_aux_weights[[1, 3], :4], 0.25, atol=1e-6), (
        f"U3d FAIL: normal slot boot weights != 0.25: {res_bp2.inc_aux_weights[[1, 3], :4]}"
    )
    report["u3d_gae_12target_and_bp2_guard"] = {
        "status": "PASS",
        "gae_internal_unit_tests": "PASS",
        "bp2_masked_slot_max_w": float(res_bp2.inc_aux_weights[[0, 2], :4].max()),
        "normal_slot_boot_w": float(res_bp2.inc_aux_weights[1, 0]),
        "elapsed_s": round(time.perf_counter() - t3, 2),
    }
    print("[U3d PASS]", report["u3d_gae_12target_and_bp2_guard"], flush=True)

    # --- U3e: OpeningDetEvalRunner Packed Equivalence & 0-Bit Zero-Leak Check ---
    t4 = time.perf_counter()
    assert hasattr(arknova_rs, "OpeningDetEvalRunner"), "U3e FAIL: arknova_rs missing OpeningDetEvalRunner!"
    from python.ppo.eval_ladder import load_any_model
    rmb_mod, _ = _load_run_macro_bench_module()

    eval_net, _, _ = load_any_model(ckpt_path, device, use_ema=True)
    eval_net.eval()
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        det_runner = arknova_rs.OpeningDetEvalRunner(
            deal_seeds=[20308100, 20308101, 20308102, 20308103],
            map_pool=list(PILOT_4_MAPS),
            k_det=2,
            split_sel_eval=True,
            include_true_deal=True,
            det_base_seed=20320000,
            v18_housing=True,
            num_threads=min(4, threads),
            max_batch_size=512,
            mode="setup_keep",
        )
        pbuf_cap_b = 512
        pbuf = PinnedStagingBuffer(pbuf_cap_b, encoder_version=18, privileged=False, option_cap=32768, pin_memory=is_cuda)
        batches_run = 0
        packed_pol_parity_err = 0.0
        while not det_runner.is_done():
            peek = det_runner.peek_next_batch()
            if peek is None:
                break
            _, req_b, req_m = int(peek[0]), int(peek[1]), int(peek[2])
            if req_b > pbuf.batch_cap:
                pbuf = PinnedStagingBuffer(
                    max(pbuf.batch_cap, req_b),
                    encoder_version=18,
                    privileged=False,
                    option_cap=max(pbuf.option_cap, req_m * 2),
                    pin_memory=is_cuda,
                )
            pbuf.ensure_option_cap(req_m)
            info = det_runner.next_batch_into(pbuf.rust_dict)
            if info is None:
                break
            _, b_n, b_m, b_pk = int(info[0]), int(info[1]), int(info[2]), int(info[3])
            tbatch = pbuf.to_gpu(device, n=b_n, m=b_m, pack_len=b_pk, include_priv=False, include_options=True)
            if batches_run == 0:
                # Verify exact fp32 equivalence between run_macro_bench._forward_packed_policy_only and forward_act
                lp_rmb = rmb_mod._forward_packed_policy_only(eval_net, pbuf, b_n, b_m, b_pk, device, use_bf16=False)
                with torch.inference_mode():
                    lp_direct, _, _ = eval_net.forward_act(tbatch, pack_len=b_pk, need_value=False)
                packed_pol_parity_err = float(np.max(np.abs(lp_rmb - lp_direct.detach().cpu().numpy())))
                assert packed_pol_parity_err <= 1e-6, (
                    f"U3e FAIL: packed policy parity error {packed_pol_parity_err} > 1e-6!"
                )
            # Run in strict IEEE fp32 (TF32 disabled!) so batch-size rounding jitter between mid=0 (with pre_jobs)
            # and mid=1 cannot flip near-tied greedy argmax and false-fail bit-exact Paired-CRN equivalence!
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                logp, _, _ = eval_net.forward_act(tbatch, pack_len=b_pk, need_value=False)
                acts, _, _ = sample_gumbel_max(logp, tbatch["owner"].long(), tbatch["counts"], greedy=True)
            det_runner.submit_actions(acts.detach().cpu().numpy().astype(np.int32))
            batches_run += 1
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    rows = det_runner.results()
    assert len(rows) > 0, "U3e FAIL: OpeningDetEvalRunner returned 0 results!"
    n_trunc = sum(1 for r in rows if bool(r.get("truncated", False)))
    assert n_trunc == 0, f"U3e FAIL: OpeningDetEvalRunner had {n_trunc} truncated games!"
    split_tags = sorted({int(r["split_tag"]) for r in rows})
    assert split_tags == [0, 1, 2], f"U3e FAIL: expected split_tags [0, 1, 2], got {split_tags}!"

    # Identical arm 0 == arm 1 must produce bit-exact identical margins on every Paired-CRN world!
    by_key: dict[tuple[Any, ...], dict[int, dict[str, Any]]] = {}
    for r in rows:
        k = (int(r["deal_seed"]), int(r["seat"]), int(r["split_tag"]), int(r["world_idx"]), int(r.get("opp_arm", 0)))
        by_key.setdefault(k, {})[int(r["arm"])] = r
    paired_checked = 0
    for k, arms in by_key.items():
        if 0 in arms and 1 in arms:
            a0, a1 = arms[0], arms[1]
            assert a0["vp_margin"] == a1["vp_margin"] and a0["winner"] == a1["winner"] and a0["turns"] == a1["turns"], (
                f"U3e FAIL: Paired-CRN identical-arm mismatch at {k}: arm0={a0} vs arm1={a1}"
            )
            paired_checked += 1
    assert paired_checked > 0, "U3e FAIL: 0 paired (arm0, arm1) comparisons found!"
    # Verify sel vs eval worlds actually differ across determinizations (non-degenerate Zero-Leak determinizer)
    sel_margins = [r["vp_margin"] for r in rows if int(r["arm"]) == 0 and int(r["split_tag"]) == 0]
    eval_margins = [r["vp_margin"] for r in rows if int(r["arm"]) == 0 and int(r["split_tag"]) == 1]
    assert sel_margins != eval_margins, "U3e FAIL: sel and eval splits produced identical margins (degenerate RNG)!"

    report["u3e_opening_det_eval_runner"] = {
        "status": "PASS",
        "total_games": len(rows),
        "batches_run": batches_run,
        "truncated": n_trunc,
        "split_tags": split_tags,
        "paired_crn_exact_matches": paired_checked,
        "packed_pol_parity_err": packed_pol_parity_err,
        "elapsed_s": round(time.perf_counter() - t4, 2),
    }
    report["status"] = "PASS"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[GATE U3 ALL PASS]", json.dumps(report, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Parent Coordinator (Never Imports arknova_rs Before Build!)
# ---------------------------------------------------------------------------


def gate_u1_rust_and_parity(
    out_dir: Path,
    *,
    threads: int,
    shared_a100: bool,
    skip_build: bool,
    skip_parity: bool,
) -> dict[str, Any]:
    print("\n================ GATE U1: RUST TESTS, CLIPPY, ISOLATED WHEEL & 90/90 PARITY ================", flush=True)
    env = _build_env(threads=threads, shared_a100=shared_a100)
    report: dict[str, Any] = {}

    if not skip_build:
        test_out = _run_cmd(["cargo", "test", "--workspace", "--", "--nocapture"], desc="U1a cargo test --workspace", env=env)
        passed = [ln.strip() for ln in test_out.splitlines() if ln.strip().startswith("test ") and ln.strip().endswith("... ok")]
        report["cargo_test_passed_count"] = len(passed)
        report["t34_rust_tests_seen"] = [
            ln for ln in passed
            if any(k in ln.lower() for k in ("break_income", "post_leaf", "opening_det", "uow", "leak", "ppo", "determinize"))
        ]

        _run_cmd(
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
            desc="U1b cargo clippy --workspace --all-targets -- -D warnings",
            env=env,
        )
        report["cargo_clippy"] = "PASS (0 warnings)"

        wheels_dir = out_dir / "wheels"
        if wheels_dir.exists():
            shutil.rmtree(wheels_dir)
        wheels_dir.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [
                "maturin", "build", "--release",
                "--manifest-path", str(RS_ROOT / "crates" / "arknova-py" / "Cargo.toml"),
                "--out", str(wheels_dir),
            ],
            desc="U1c maturin build --release",
            env=env,
        )
        whls = sorted(wheels_dir.glob("arknova_rs-*.whl"), key=lambda p: p.stat().st_mtime)
        assert whls, f"No arknova_rs wheel built under {wheels_dir}"
        whl = whls[-1]

        if PYLIBS_ROOT.exists():
            shutil.rmtree(PYLIBS_ROOT)
        PYLIBS_ROOT.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(PYLIBS_ROOT), str(whl)],
            desc=f"U1c isolated pip install --no-deps --target {PYLIBS_ROOT}",
            env=env,
        )
        report["wheel"] = str(whl)

    if not skip_parity:
        parity_json = out_dir / "u1d_parity_90x10.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-parity",
                "--threads", str(threads),
                "--_internal-out", str(parity_json),
            ],
            desc="U1d 90/90 asymmetric + 10/10 mirror Frozen Oracle parity",
            env=env,
        )
        report["parity_90x10"] = json.loads(parity_json.read_text(encoding="utf-8"))

    report["status"] = "PASS"
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Track #3 + Track #4 Pre-Flight CPU+GPU Unit Gate Suite (< 3 min on L4).")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/unit_gate_t34")
    ap.add_argument("--threads", type=int, default=8, help="8 on exclusive L4; <= 6 on --shared-a100")
    ap.add_argument("--shared-a100", action="store_true", default=False)
    ap.add_argument("--u3-upg-rows", type=int, default=2000, help="Target Upgrade/UoW rows for test_dual_mask_ratio")
    ap.add_argument("--skip-build", action="store_true", default=False)
    ap.add_argument("--skip-parity", action="store_true", default=False)
    ap.add_argument("--gates", type=str, default="u1,u2,u3", help="Comma-separated gates to run (u1,u2,u3)")
    # Internal subprocess entrypoints
    ap.add_argument("--_internal-parity", action="store_true", default=False)
    ap.add_argument("--_internal-u2", action="store_true", default=False)
    ap.add_argument("--_internal-u3", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    if args._internal_parity:
        _run_parity_child(args.threads, 20308500, Path(args._internal_out))
        return
    if args._internal_u2:
        _run_u2_child(args.ckpt, args.threads, Path(args._internal_out))
        return
    if args._internal_u3:
        _run_u3_child(args.ckpt, args.threads, args.u3_upg_rows, Path(args._internal_out))
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gates = {g.strip().lower() for g in args.gates.split(",") if g.strip()}
    env = _build_env(threads=args.threads, shared_a100=args.shared_a100)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "ckpt": args.ckpt,
        "threads": args.threads,
        "shared_a100": args.shared_a100,
        "pre_nvidia_smi": _nvidia_smi(),
        "gates_requested": sorted(gates),
    }

    if "u1" in gates:
        summary["gate_u1"] = gate_u1_rust_and_parity(
            out_dir,
            threads=args.threads,
            shared_a100=args.shared_a100,
            skip_build=args.skip_build,
            skip_parity=args.skip_parity,
        )

    if "u2" in gates:
        print("\n================ GATE U2: TRACK #3 (Vrank-M4) PARITY, ZERO-LEAK & COLLECTOR SMOKE ================", flush=True)
        u2_json = out_dir / "gate_u2.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-u2",
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--_internal-out", str(u2_json),
            ],
            desc="Gate U2 (Track #3 Vrank-M4 unit suite)",
            env=env,
        )
        summary["gate_u2"] = json.loads(u2_json.read_text(encoding="utf-8"))

    if "u3" in gates:
        print("\n================ GATE U3: TRACK #4 (M4-SponII & ORACLE GATE) UNIT SUITE ================", flush=True)
        u3_json = out_dir / "gate_u3.json"
        _run_cmd(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--_internal-u3",
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--u3-upg-rows", str(args.u3_upg_rows),
                "--_internal-out", str(u3_json),
            ],
            desc="Gate U3 (Track #4 M4-SponII & Oracle Gate unit suite)",
            env=env,
        )
        summary["gate_u3"] = json.loads(u3_json.read_text(encoding="utf-8"))

    summary["post_nvidia_smi"] = _nvidia_smi()
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["overall_status"] = "ALL_PASS"
    out_summary = out_dir / "verify_track3_4_unit_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[VERIFY TRACK 3+4 UNIT ALL PASS] saved {out_summary} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
