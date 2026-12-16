#!/usr/bin/env python3
"""M4-Free5 ("Full 5-Choose-<=4 Free-Order" Upgrade Policy) Pre-Flight CPU+GPU Unit Gate Suite (`< 3 min` A100/L4).

Runs standalone on Shared A100 (`--shared-a100 --threads 6`) or Dedicated Colab L4 (`--threads 8`)
immediately after `stage_track4_free5_rust.py` + `stage_track4_free5_ppo.py` are staged on top of
Track #1-#4 + Tier-1 plugins (`#107`).

Hard Safety Guardrails:
  - Strictly READ-ONLY on `/ema_3000M.pt`, `ema_3000M_vobs_dev.pt`, `/content/arknova-rs`, `/content/oracle`.
  - Prepends `/root/.cargo/bin` to `PATH` for non-interactive shells.
  - Wheel installed STRICTLY to `<rs_root>/pylibs` via `pip install --no-deps --target`
    (NEVER global site-packages, NEVER `--force-reinstall`).
  - NEVER imports `arknova_rs` in parent process before build/install; every Python gate runs in a fresh
    subprocess with `PYTHONPATH=<rs_root>/pylibs:<rs_root>:<oracle_root>` and asserts `arknova_rs.__file__`
    resolves under `<rs_root>/pylibs/`.
  - Strictly Dev seeds (`20341000+`) ONLY — refuses reserved holdout seeds `20261209`, `20261219`, `20262000`.
  - All JSON artifacts written with `allow_nan=False`.

Unit Gates (`#153/#154/#155/#158`):
  U-F5-1: Rust `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, isolated
          wheel build/install, 90/90 asymmetric + 10/10 mirror Frozen Oracle parity (`max_obs_diff == 0.0`
          with exact `_encode_cy.pyx` `cdivision=True` 2-site comparator), `PpoVecEnv` curriculum sampling /
          reset / `BootstrapMeta` / `VsOpponent` `(0,0)` / `set_upgrade_curriculum` validation & annealing,
          and unified `AuditSeatStats.first_upg_taken` parity (`PpoVecEnv` & `HeadToHeadRunner`).
  U-F5-2: `model_ppo.py` dual-side per-row `Drop-1` (all 5 masks `0x01..0x10` non-empty, `0` forbidden picks,
          `Worker` untouched on `Drop-1`/`FREE`) & `First-Upg` (`first_upg_mask_worker=True`, `upg_cnt==0 <->
          n_upg_per_row==5` bijection, exact `n_unmasked==1`, `ratio==1.0`, `∂logp/∂θ==0.0` on forced 1-opt
          rows, finite `fp32+bf16` grads) + `#160` `W2@1w` `0x20`; value-only 22-dim exact-Markov zero-init `curr_film_{val,obs}`
          (ZERO `curr_film_pol`, exact Markov expiry, Phase-2 freeze `0.0` AdamW drift, strip-to-vanilla
          `0.0` ULP parity, `v_obs_priv_leak == 0.0`); `W3` masked-safe forward KL zero-NaN check.
  U-F5-3: `MacroSearch` `force_expand_all_upgrades=True` & `frame_scope=4` (`UpgradeOnly`, `num_worlds=32`,
          `endgame_worlds=32`, `upgrade_prior_weight=0.0`, `is_open`/`is_eg` short-circuit guard, default-OFF
          IEEE `fp32` bit-exactness, `upgrade_switch_counts` & `AuditSeatStats.first_upg_taken` telemetry).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

RESERVED_SEEDS = frozenset({20261209, 20261219, 20262000})
ALL_10_MAPS = ("map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a")
PILOT_4_MAPS = ("plan3a", "plan5a", "plan6a", "plan8a")
ACTION_KIND_NAMES = ("animals", "build", "cards", "association", "sponsors")
CURR_META_KEYS = ("slot_forbid_mask", "slot_first_upg", "opp_forbid_mask", "opp_first_upg")

LIGHT_TITAN_FREE5_BASE: dict[str, Any] = {
    "kind": "macro",
    "num_worlds": 2,
    "horizon_turns": 6,
    "max_rollout_steps": 80,
    "max_cands": 3,
    "opening_worlds": 2,
    "opening_horizon_turns": 6,
    "opening_max_cands": 3,
    "endgame_vp_thresh": -22,
    "endgame_worlds": 2,
    "endgame_horizon_turns": 12,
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
    "expand_turn_macros": 0,
    "opp_reply_cands": 1,
    "opp_reply_p_thresh": 0.85,
    "opp_minimax_w": 0.7,
    "traj_val_turn": 4,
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


def _default_rs_root() -> Path:
    env_v = os.environ.get("ARKNOVA_RS_ROOT", "").strip()
    if env_v:
        return Path(env_v)
    for cand in ("/content/opt_pipeline", "/content/research_opt"):
        if os.path.isdir(cand):
            return Path(cand)
    return Path("/content/research_opt")


def _default_oracle_root() -> Path:
    return Path(os.environ.get("ARKNOVA_ORACLE_ROOT", "/content/oracle"))


def _assert_safe_seed_range(seed_base: int, count: int, label: str) -> None:
    lo = int(seed_base)
    hi = lo + max(1, int(count))
    for rs in RESERVED_SEEDS:
        if lo <= rs <= hi or lo == rs:
            raise RuntimeError(f"SAFETY ABORT: seed range [{lo}, {hi}] for {label} touches reserved holdout {rs}!")


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "<unavailable>"


def _build_env(*, rs_root: Path, oracle_root: Path, threads: int, shared_a100: bool) -> dict[str, str]:
    cap = 6 if shared_a100 else 16
    t = min(cap, max(1, int(threads)))
    pylibs_root = rs_root / "pylibs"
    env = dict(os.environ)
    cargo_bin = "/root/.cargo/bin"
    if cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}" if env.get("PATH") else cargo_bin
    env["CARGO_BUILD_JOBS"] = str(min(6, t) if shared_a100 else min(8, t))
    env["RAYON_NUM_THREADS"] = str(t)
    env["ARKNOVA_RS_ROOT"] = str(rs_root)
    env["ARKNOVA_ORACLE_ROOT"] = str(oracle_root)
    env["ARKNOVA_COOP_LOCK_DIR"] = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "/tmp/coop_locks_opt")
    pp = [str(pylibs_root), str(rs_root), str(oracle_root)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pp)
    return env


def _run_cmd(cmd: list[str], *, desc: str, env: dict[str, str], cwd: Path) -> str:
    print(f"\n[FREE5 UNIT CMD] {desc}:\n  {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-70:])
        print(f"[FREE5 UNIT FAIL] {desc} (rc={proc.returncode}, {dt:.1f}s)\n--- TAIL ---\n{tail}", flush=True)
        raise RuntimeError(f"M4-Free5 unit gate failed ({desc}, rc={proc.returncode})")
    print(f"[FREE5 UNIT OK] {desc} ({dt:.1f}s)", flush=True)
    return proc.stdout


def _prep_child_sys_path(rs_root: Path, oracle_root: Path) -> str:
    pylibs_root = rs_root / "pylibs"
    for p in (str(pylibs_root), str(rs_root), str(oracle_root)):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import arknova_rs

    so_path = Path(arknova_rs.__file__).resolve().as_posix()
    assert so_path.startswith(pylibs_root.resolve().as_posix()), (
        f"ISOLATION FAIL: arknova_rs loaded from {so_path}, expected under {pylibs_root}!"
    )
    return so_path


def _load_run_macro_bench(rs_root: Path):
    pylibs_root = rs_root / "pylibs"
    candidates = [
        rs_root / "python" / "search" / "run_macro_bench.py",
        rs_root / "python" / "bench" / "run_macro_bench.py",
    ]
    p = next((c for c in candidates if c.is_file()), None)
    assert p is not None, f"Could not locate run_macro_bench.py in {[str(c) for c in candidates]}"
    spec = importlib.util.spec_from_file_location("free5_run_macro_bench", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    post_so = Path(sys.modules["arknova_rs"].__file__).resolve().as_posix()
    assert post_so.startswith(pylibs_root.resolve().as_posix()), f"ISOLATION FAIL post-exec_module: {post_so}"
    return mod


def _find_free5_script(rs_root: Path, subdir: str, filename: str) -> Path | None:
    stage_opt = Path(os.environ.get("ARKNOVA_STAGE_OPT_ROOT", "/content/research_opt_stage/opt_pipeline"))
    here_opt = Path(__file__).resolve().parent.parent
    candidates = [
        here_opt / subdir / filename,
        stage_opt / subdir / filename,
        rs_root / "python" / "ppo" / filename,
        rs_root / "python" / "search" / filename,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# Gate U-F5-1a Child: 90/90 Asymmetric + 10/10 Mirror Frozen Oracle Parity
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
                int(x)
                for x in np.unravel_index(np.argmax(np.abs(pa.astype(np.float64) - ra.astype(np.float64))), pa.shape)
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


def _verify_one_pair_worker(rs_root_s: str, oracle_root_s: str, m0: str, m1: str, seed: int) -> dict[str, Any]:
    _prep_child_sys_path(Path(rs_root_s), Path(oracle_root_s))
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
        if (steps % 12 == 0) or top_kind in ("sell", "token_break_order", "action_draft", "setup_keep", "upgrade", "upgrade_or_worker"):
            priv = (steps % 2 == 1)
            compact = (steps % 3 == 0)
            d = _compare_obs_exact_cdiv(py_st, py_opts, py_keys, rs_env, rs_keys, ctx, priv, compact, cdiv_adj)
            max_obs_diff = max(max_obs_diff, d)
            obs_checks += 1

        chosen_idx = choose_option(py_opts, py_keys, chooser)
        chosen_key = py_keys[chosen_idx]
        G.step(py_st, py_opts[chosen_idx])
        rs_env.step_by_key_json(chosen_key)
        steps += 1

    raise AssertionError(f"{m0}_vs_{m1} seed={seed}: exceeded 3500 steps without termination!")


def _run_uf5_1a_parity_child(rs_root: Path, oracle_root: Path, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    from concurrent.futures import ProcessPoolExecutor, as_completed

    pairs = [(m0, m1) for m0 in ALL_10_MAPS for m1 in ALL_10_MAPS]
    seed_base = 20341000
    _assert_safe_seed_range(seed_base, len(pairs), "U-F5-1a parity")
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    workers = max(1, min(int(threads), 8))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_verify_one_pair_worker, str(rs_root), str(oracle_root), m0, m1, seed_base + idx): (m0, m1)
            for idx, (m0, m1) in enumerate(pairs)
        }
        for fut in as_completed(futs):
            results.append(fut.result())

    tot_steps = sum(r["steps"] for r in results)
    tot_obs = sum(r["obs_checks"] for r in results)
    worst_diff = max((r["max_obs_diff"] for r in results), default=0.0)
    assert len(results) == 100 and worst_diff == 0.0, f"U-F5-1a FAIL: worst_obs_diff={worst_diff}"
    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "pairs_verified": len(results),
        "total_steps": tot_steps,
        "total_obs_checks": tot_obs,
        "max_obs_diff": worst_diff,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[U-F5-1a ORACLE PARITY PASS]", payload, flush=True)


# ---------------------------------------------------------------------------
# Gate U-F5-1b Child: PpoVecEnv Curriculum Sampling / Reset / BootstrapMeta &
# Unified AuditSeatStats.first_upg_taken Parity
# ---------------------------------------------------------------------------


def _run_uf5_1b_env_child(rs_root: Path, oracle_root: Path, ckpt_path: str, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import torch
    import arknova_rs
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.eval_ladder import load_any_model
    from python.ppo.model_ppo import sample_gumbel_max

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    rng = np.random.default_rng(20342000)

    # 1) Default OFF (`emit_curriculum_meta=False`): ZERO curriculum keys across Initial / Step / Bootstrap!
    env_off = arknova_rs.PpoVecEnv(
        n_envs=8,
        base_seed=20342001,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(PILOT_4_MAPS),
    )
    buf8 = PinnedStagingBuffer(8, encoder_version=18, privileged=True, option_cap=16384, pin_memory=False)
    init_off = env_off.encode_initial_into(buf8.rust_dict, None)
    meta_init_off = init_off[6]
    for k in CURR_META_KEYS:
        assert k not in meta_init_off, f"U-F5-1b FAIL: default-OFF InitialEncodeMeta leaked key {k}!"
    n_l_off = int(init_off[0])
    acts_off = np.zeros(n_l_off, dtype=np.int32)
    step_off = env_off.step_and_encode_into(acts_off, buf8.rust_dict)
    meta_next_off = step_off[6].get("next", step_off[6])
    for k in CURR_META_KEYS:
        assert k not in meta_next_off, f"U-F5-1b FAIL: default-OFF StepMeta.next leaked key {k}!"
    boot_off = env_off.encode_all_for_bootstrap_into(buf8.rust_dict)
    meta_boot_off = boot_off[2]
    for k in CURR_META_KEYS:
        assert k not in meta_boot_off, f"U-F5-1b FAIL: default-OFF BootstrapMeta leaked key {k}!"

    # 2) Curriculum ON: Verify VsOpponent opp seat strictly (0, 0), disjoint 5-bit + bit-5 W2@1w (0x20) masks,
    #    BootstrapMeta slot-for-slot agreement with StepMeta.next, validation, and annealing!
    p_d1 = [0.10, 0.10, 0.10, 0.10, 0.10]
    p_fu = [0.03, 0.03, 0.03, 0.03, 0.03]
    p_w2 = 0.05  # #160 addendum: 30% FREE + 50% Drop-1 + 15% First-Upg + 5% W2@1w (0x20)!
    w2_bit = 0x20

    # 2a) Pure VsOpponent (`pool_fraction=1.0`): opponent seat MUST ALWAYS be `(0, 0)`!
    env_vs = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=20342100,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=1.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(PILOT_4_MAPS),
        curriculum_p_drop1=p_d1,
        curriculum_p_first_upg=p_fu,
        curriculum_p_w2_1w=p_w2,
        curriculum_mirror_sp=False,
        emit_curriculum_meta=True,
    )
    buf64 = PinnedStagingBuffer(64, encoder_version=18, privileged=True, option_cap=65536, pin_memory=is_cuda)
    buf64_opp = PinnedStagingBuffer(64, encoder_version=18, privileged=False, option_cap=65536, pin_memory=is_cuda)
    buf64_boot = PinnedStagingBuffer(64, encoder_version=18, privileged=True, option_cap=1024, pin_memory=False)
    init_vs = env_vs.encode_initial_into(buf64.rust_dict, buf64_opp.rust_dict)
    m_init_vs = init_vs[6]
    n_l_vs = int(init_vs[0])
    for k in CURR_META_KEYS:
        assert k in m_init_vs, f"U-F5-1b FAIL: InitialEncodeMeta missing {k} when emit_curriculum_meta=True!"
        arr = np.asarray(m_init_vs[k])
        assert arr.dtype == np.uint8 and arr.shape == (n_l_vs,), f"U-F5-1b FAIL: {k} shape/dtype {arr.shape}/{arr.dtype}"
    assert int(np.asarray(m_init_vs["opp_forbid_mask"]).max(initial=0)) == 0, "U-F5-1b FAIL: VsOpp opp_forbid_mask != 0!"
    assert int(np.asarray(m_init_vs["opp_first_upg"]).max(initial=0)) == 0, "U-F5-1b FAIL: VsOpp opp_first_upg != 0!"
    sf = np.asarray(m_init_vs["slot_forbid_mask"])
    su = np.asarray(m_init_vs["slot_first_upg"])
    assert int(((sf != 0) & (su != 0)).max(initial=0)) == 0, "U-F5-1b FAIL: slot_forbid_mask & slot_first_upg overlap!"

    # Validate bad curriculum probabilities (incl. p_w2_1w) raise ValueError
    for bad_d1, bad_fu, bad_w2, lbl in (
        ([0.3, 0.3, 0.3, 0.2, 0.0], [0.0] * 5, 0.0, "sum>1"),
        ([0.15] * 5, [0.05] * 5, 0.05, "sum_with_w2>1"),
        ([-0.1, 0.0, 0.0, 0.0, 0.0], [0.0] * 5, 0.0, "negative_d1"),
        ([0.0] * 5, [0.0] * 5, -0.05, "negative_w2"),
        ([0.0] * 5, [0.0] * 5, float("nan"), "nan_w2"),
    ):
        raised = False
        try:
            env_vs.set_upgrade_curriculum(bad_d1, bad_fu, bad_w2, immediate=False)
        except ValueError:
            raised = True
        assert raised, f"U-F5-1b FAIL: set_upgrade_curriculum accepted invalid {lbl}!"

    # 2b) SelfPlay (`pool_fraction=0.0`, `n_envs=64`): empirical freq + BootstrapMeta parity + immediate=False anneal
    env_sp = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=20342200,
        num_threads=min(4, threads),
        v18_housing=True,
        privileged=True,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=False,
        map_pool=list(PILOT_4_MAPS),
        curriculum_p_drop1=p_d1,
        curriculum_p_first_upg=p_fu,
        curriculum_p_w2_1w=p_w2,
        curriculum_mirror_sp=False,
        emit_curriculum_meta=True,
    )
    init_sp = env_sp.encode_initial_into(buf64.rust_dict, None)
    n_l_sp, m_l_sp, pk_l_sp = int(init_sp[0]), int(init_sp[1]), int(init_sp[2])
    meta_sp = init_sp[6]
    # Verify BootstrapMeta agrees slot-for-slot with InitialEncodeMeta on all learner slots!
    boot_sp = env_sp.encode_all_for_bootstrap_into(buf64_boot.rust_dict)
    n_boot, _pk_boot, boot_meta = int(boot_sp[0]), int(boot_sp[1]), boot_sp[2]
    assert n_boot == 64
    learner_slots = np.asarray(meta_sp["learner_slots"], dtype=np.int64)
    for k in CURR_META_KEYS:
        assert k in boot_meta, f"U-F5-1b FAIL: BootstrapMeta missing {k}!"
        b_arr = np.asarray(boot_meta[k], dtype=np.uint8)
        i_arr = np.asarray(meta_sp[k], dtype=np.uint8)
        assert b_arr.shape == (64,)
        assert np.array_equal(b_arr[learner_slots], i_arr), (
            f"U-F5-1b FAIL: BootstrapMeta[{k}] != InitialEncodeMeta[{k}]!"
        )

    # Check empirical distribution over 5,120 draws (30% FREE + 50% Drop-1 + 15% First-Upg + 5% W2@1w 0x20)
    drop1_cnt = np.zeros(5, dtype=np.int64)
    first_cnt = np.zeros(5, dtype=np.int64)
    w2_cnt = 0
    free_cnt = 0
    total_draws = 0
    for sample_i in range(40):
        env_s = arknova_rs.PpoVecEnv(
            n_envs=64,
            base_seed=20343000 + sample_i * 100,
            num_threads=min(4, threads),
            v18_housing=True,
            privileged=False,
            pool_fraction=0.0,
            max_decisions=2500,
            use_py_rng=False,
            map_pool=list(PILOT_4_MAPS),
            curriculum_p_drop1=p_d1,
            curriculum_p_first_upg=p_fu,
            curriculum_p_w2_1w=p_w2,
            curriculum_mirror_sp=False,
            emit_curriculum_meta=True,
        )
        bm = env_s.encode_all_for_bootstrap_into(buf64_opp.rust_dict)[2]
        for fk, uk in (("slot_forbid_mask", "slot_first_upg"), ("opp_forbid_mask", "opp_first_upg")):
            f_arr = np.asarray(bm[fk], dtype=np.uint8)
            u_arr = np.asarray(bm[uk], dtype=np.uint8)
            assert int(((f_arr != 0) & (u_arr != 0)).max()) == 0
            for fv, uv in zip(f_arr.tolist(), u_arr.tolist()):
                total_draws += 1
                if fv == 0 and uv == 0:
                    free_cnt += 1
                elif fv != 0:
                    assert (fv & (fv - 1)) == 0 and fv < 32
                    drop1_cnt[int(fv).bit_length() - 1] += 1
                elif uv == w2_bit:
                    w2_cnt += 1
                else:
                    assert (uv & (uv - 1)) == 0 and uv < 32
                    first_cnt[int(uv).bit_length() - 1] += 1

    # 4-sigma binomial check across 5,120 draws
    free_rate = free_cnt / max(1, total_draws)
    w2_rate = w2_cnt / max(1, total_draws)
    assert abs(free_rate - 0.30) <= 4.0 * math.sqrt(0.30 * 0.70 / total_draws), (
        f"U-F5-1b FAIL: empirical FREE rate {free_rate:.4f} drifted >4σ from 0.30 (N={total_draws})!"
    )
    assert abs(w2_rate - 0.05) <= 4.0 * math.sqrt(0.05 * 0.95 / total_draws), (
        f"U-F5-1b FAIL: empirical W2@1w (0x20) rate {w2_rate:.4f} drifted >4σ from 0.05 (N={total_draws})!"
    )
    for a in range(5):
        r_d1 = drop1_cnt[a] / total_draws
        r_fu = first_cnt[a] / total_draws
        assert abs(r_d1 - 0.10) <= 4.0 * math.sqrt(0.10 * 0.90 / total_draws), f"U-F5-1b FAIL: Drop1[{a}]={r_d1:.4f}"
        assert abs(r_fu - 0.03) <= 4.0 * math.sqrt(0.03 * 0.97 / total_draws), f"U-F5-1b FAIL: FirstUpg[{a}]={r_fu:.4f}"

    # 2c) Live rollout through episode completions:
    #     - Verify `set_upgrade_curriculum([0]*5, [0]*5, 0.0, immediate=False)` preserves in-flight episodes
    #       and resets completed slots to `(0, 0)` while STILL emitting all 4 keys (zero flicker)!
    #     - Verify `PpoVecEnv.drain_completed_audits()` exposes `first_upg_taken`, `seat_forbid_mask`, `seat_first_upg`!
    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    assert kind == "ppo"
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    model.eval()

    # Re-encode initial state on env_sp so buf64 has valid initial obs
    init_sp2 = env_sp.encode_initial_into(buf64.rust_dict, None)
    n_l_sp, m_l_sp, pk_l_sp = int(init_sp2[0]), int(init_sp2[1]), int(init_sp2[2])
    pre_anneal_boot = env_sp.encode_all_for_bootstrap_into(buf64_boot.rust_dict)[2]
    pre_slot_f = np.asarray(pre_anneal_boot["slot_forbid_mask"], dtype=np.uint8).copy()
    pre_slot_u = np.asarray(pre_anneal_boot["slot_first_upg"], dtype=np.uint8).copy()
    # Anneal to 100% FREE with immediate=False -> in-flight episodes MUST NOT change immediately!
    env_sp.set_upgrade_curriculum([0.0] * 5, [0.0] * 5, 0.0, immediate=False)
    post_anneal_boot = env_sp.encode_all_for_bootstrap_into(buf64_boot.rust_dict)[2]
    assert np.array_equal(np.asarray(post_anneal_boot["slot_forbid_mask"], dtype=np.uint8), pre_slot_f), (
        "U-F5-1b FAIL: immediate=False mutated active in-flight slot_forbid_mask!"
    )
    assert np.array_equal(np.asarray(post_anneal_boot["slot_first_upg"], dtype=np.uint8), pre_slot_u), (
        "U-F5-1b FAIL: immediate=False mutated active in-flight slot_first_upg!"
    )

    audits_seen: list[dict[str, Any]] = []
    boot_checks = 0
    for step_i in range(420):
        batch_g = buf64.to_gpu(device, n=n_l_sp, m=m_l_sp, pack_len=pk_l_sp, include_priv=False, include_options=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
            lp, _, _ = model.forward_act(batch_g, pack_len=pk_l_sp, need_value=False)
            acts_t, _, _ = sample_gumbel_max(lp, batch_g["owner"].long(), batch_g["counts"], greedy=False)
        sr = env_sp.step_and_encode_into(acts_t.detach().cpu().numpy().astype(np.int32), buf64.rust_dict)
        n_l_sp, m_l_sp, pk_l_sp = int(sr[0]), int(sr[1]), int(sr[2])
        smeta = sr[6]
        next_m = smeta.get("next", smeta)
        for k in CURR_META_KEYS:
            assert k in next_m, f"U-F5-1b FAIL: StepMeta.next dropped key {k} after annealing to 0!"
        if step_i in (31, 159, 319):
            bm_mid = env_sp.encode_all_for_bootstrap_into(buf64_boot.rust_dict)[2]
            l_slots = np.asarray(next_m["learner_slots"], dtype=np.int64)
            for k in CURR_META_KEYS:
                assert np.array_equal(np.asarray(bm_mid[k], dtype=np.uint8)[l_slots], np.asarray(next_m[k], dtype=np.uint8)), (
                    f"U-F5-1b FAIL at step {step_i}: BootstrapMeta[{k}] != StepMeta.next[{k}]!"
                )
            boot_checks += 1
        drained = env_sp.drain_completed_audits()
        if drained:
            audits_seen.extend(drained)
        if len(audits_seen) >= 24 and boot_checks >= 2:
            break

    assert len(audits_seen) >= 8, f"U-F5-1b FAIL: expected >=8 completed PpoVecEnv games, got {len(audits_seen)}!"
    bm_end = env_sp.encode_all_for_bootstrap_into(buf64_boot.rust_dict)[2]
    free_after_reset = int(
        ((np.asarray(bm_end["slot_forbid_mask"]) == 0) & (np.asarray(bm_end["slot_first_upg"]) == 0)).sum()
    )
    assert free_after_reset > 0, "U-F5-1b FAIL: no slots transitioned to FREE after annealing!"

    first_upg_nonzero = 0
    for ag in audits_seen:
        assert "seat_forbid_mask" in ag and "seat_first_upg" in ag, (
            f"U-F5-1b FAIL: PpoAuditGame missing seat_forbid_mask/seat_first_upg: keys={list(ag.keys())}"
        )
        seats_aud = ag.get("seats") or []
        assert len(seats_aud) == 2
        for st_a in seats_aud:
            assert "first_upg_taken" in st_a, f"U-F5-1b FAIL: PpoAuditGame seat missing first_upg_taken: {st_a.keys()}"
            fut = int(st_a["first_upg_taken"])
            umask = int(st_a["upgrades_mask"])
            if umask == 0:
                assert fut == 255, f"U-F5-1b FAIL: upgrades_mask==0 but first_upg_taken={fut}!"
            else:
                assert 0 <= fut <= 4, f"U-F5-1b FAIL: invalid first_upg_taken={fut} with upgrades_mask={umask}!"
                assert (umask & (1 << fut)) != 0, (
                    f"U-F5-1b FAIL: first_upg_taken={fut} bit not set in upgrades_mask={umask:#x}!"
                )
                first_upg_nonzero += 1
    assert first_upg_nonzero >= 10, f"U-F5-1b FAIL: too few upgraded seats verified ({first_upg_nonzero})!"

    # 3) Verify unified `AuditSeatStats.first_upg_taken` + Free5 audit aggregation on `HeadToHeadRunner`!
    from python.ppo.eval_ladder import eval_rust_h2h

    h2h_res = eval_rust_h2h(
        model,
        kind,
        model,
        kind,
        device,
        n_deals=2,
        seed_base=20342500,
        use_bf16=is_cuda,
        num_threads=min(4, threads),
        a_sims=0,
        b_sims=0,
        map_pool=list(PILOT_4_MAPS),
    )
    assert int(h2h_res.get("failed", 0)) == 0 and int(h2h_res.get("truncated", 0)) == 0
    aud_h2h = h2h_res.get("audit") or {}
    for req_ak in ("sub_drop_rates", "first_upg_rates", "bu_sp_rate", "upg_le3_rate"):
        assert req_ak in aud_h2h, f"U-F5-1b FAIL: eval_rust_h2h audit missing {req_ak}: {list(aud_h2h.keys())}"
    assert len(aud_h2h["sub_drop_rates"]) == 5 and len(aud_h2h["first_upg_rates"]) == 6

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "default_off_zero_keys": True,
        "vs_opp_opp_strict_zero": True,
        "empirical_draws": total_draws,
        "empirical_free_rate": round(free_rate, 4),
        "empirical_w2_1w_rate": round(w2_rate, 4),
        "empirical_drop1_rates": [round(float(x / total_draws), 4) for x in drop1_cnt],
        "empirical_first_upg_rates": [round(float(x / total_draws), 4) for x in first_cnt],
        "bootstrap_meta_checks": boot_checks,
        "ppo_audit_games_checked": len(audits_seen),
        "first_upg_seats_verified": first_upg_nonzero,
        "h2h_audit_free5_keys": ["sub_drop_rates", "first_upg_rates", "bu_sp_rate", "upg_le3_rate"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[U-F5-1b ENV+CURRICULUM+AUDIT PASS]", payload, flush=True)


# ---------------------------------------------------------------------------
# Gate U-F5-2 Child: Dual-Side Per-Row Drop-1 & First-Upg Masks +
# Value-Only curr_film_{val,obs} + W3 Masked-Safe KL Zero-NaN Check
# ---------------------------------------------------------------------------


def _run_uf5_2_model_child(
    rs_root: Path,
    oracle_root: Path,
    ckpt_path: str,
    threads: int,
    upg_rows_target: int,
    out_json: Path,
) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import numpy as np
    import torch
    import arknova_rs
    from arknova.rl import encode as E
    from python.ppo.buffers import PinnedStagingBuffer
    from python.ppo.model_ppo import (
        CURR_COND_DIM,
        CURRICULUM_W2_1W_BIT,
        FastArkNovaPPONet,
        _FRESH_HEAD_EMA_PREFIXES,
        compute_masked_safe_forward_kl,
        load_ppo_checkpoint,
        sample_gumbel_max,
    )
    from python.ppo import train_ppo as train_ppo_mod

    assert CURR_COND_DIM == 22, f"U-F5-2 FAIL: expected CURR_COND_DIM==22 (#160), got {CURR_COND_DIM}!"
    assert CURRICULUM_W2_1W_BIT == 0x20, f"U-F5-2 FAIL: expected CURRICULUM_W2_1W_BIT==0x20, got {CURRICULUM_W2_1W_BIT:#x}!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    report: dict[str, Any] = {"arknova_rs_file": so_path, "device": str(device)}

    base_net, _ = load_ppo_checkpoint(ckpt_path, torch.device("cpu"), use_ema=True)
    base_cfg = dict(base_net.cfg)
    base_net = base_net.to(device).eval()
    if hasattr(base_net, "fixed_board_id"):
        base_net.fixed_board_id = None

    word_upg = int(E.WORD_INDEX["upgrade"])
    word_worker = int(E.WORD_INDEX["worker"])
    allowed_extra_words = {int(E.WORD_INDEX[w]) for w in ("harbor", "use_track_tile") if w in E.WORD_INDEX}
    act_word_ids = [int(E.ACTION_WORD_IDS[a]) for a in range(5)]

    # --- U-F5-2a: Per-Row Dual-Side Drop-1 (all 5) & First-Upg (all 5, first_upg_mask_worker=True) ---
    t0 = time.perf_counter()
    env = arknova_rs.PpoVecEnv(
        n_envs=64,
        base_seed=20344001,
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

    # Inspect exact forward_act / forward_train curr kwargs so we match train-arch-audit verbatim
    fa_params = set(inspect.signature(base_net.forward_act).parameters)
    ft_params = set(inspect.signature(base_net.forward_train).parameters)
    assert "row_forbid_mask" in fa_params or "curr_meta" in fa_params, (
        f"U-F5-2 FAIL: forward_act missing curriculum mask kwargs! params={sorted(fa_params)}"
    )
    assert "row_forbid_mask" in ft_params or "curr_meta" in ft_params, (
        f"U-F5-2 FAIL: forward_train missing curriculum mask kwargs! params={sorted(ft_params)}"
    )

    def _pack_curr_kwargs(
        params: set[str],
        rf: torch.Tensor,
        ru: torch.Tensor,
        of: torch.Tensor | None = None,
        ou: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        of_eff = torch.zeros_like(rf) if of is None else of
        ou_eff = torch.zeros_like(ru) if ou is None else ou
        kw: dict[str, Any] = {}
        if "curr_meta" in params:
            kw["curr_meta"] = {
                "slot_forbid_mask": rf,
                "slot_first_upg": ru,
                "opp_forbid_mask": of_eff,
                "opp_first_upg": ou_eff,
            }
        else:
            if "row_forbid_mask" in params:
                kw["row_forbid_mask"] = rf
            if "row_first_upg" in params:
                kw["row_first_upg"] = ru
            elif "row_first_upg_mask" in params:
                kw["row_first_upg_mask"] = ru
            if "opp_forbid_mask" in params:
                kw["opp_forbid_mask"] = of_eff
            if "opp_first_upg" in params:
                kw["opp_first_upg"] = ou_eff
        return kw

    my_upg_cols = (10, 15, 20, 25, 30)
    bijection_checked = 0
    drop1_rows_checked = [0] * 5
    first_upg_rows_checked = [0] * 5
    first_upg_pure_1opt_rows = 0
    first_upg_extra_rows = 0
    first_uow_rows_checked = 0
    drop1_uow_worker_unmasked_rows = 0
    forbidden_picks_total = 0
    worker_evasion_picks = 0
    max_prob_sum_err = 0.0
    max_ratio_err_fp32 = 0.0
    max_forced_1opt_grad = -1.0
    grad_checked = {"fp32": False, "bf16": False}
    saved_midgame_batch = None
    saved_midgame_pk = 1
    saved_upg_batch = None
    saved_upg_pk = 1
    saved_uow_batch = None
    saved_uow_pk = 1
    saved_uow_row_idx = -1
    saved_pure_upg_row_idx = -1
    saved_uow_extra_batch = None
    saved_uow_extra_pk = 1
    saved_uow_extra_row_idx = -1

    prev_m_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_c_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False

    for step_i in range(1800):
        if n_l <= 0:
            break
        ow = buf.option_words[:m_l].numpy().astype(np.int32, copy=False)
        oc = buf.counts[:n_l].numpy().astype(np.int32, copy=False)
        sc = buf.scalars[:n_l].numpy()
        offsets = np.zeros(n_l + 1, dtype=np.int64)
        np.cumsum(oc, out=offsets[1:])

        is_upg_opt = ow[:, 0] == word_upg
        upg_per_row = np.zeros(n_l, dtype=np.int32)
        if bool(is_upg_opt.any()):
            idxs = np.nonzero(is_upg_opt)[0]
            owners_np = np.searchsorted(offsets[1:], idxs, side="right")
            np.add.at(upg_per_row, owners_np, 1)

        # Non-consuming mid-turn extras (`plan7a` `['harbor']` or `['use_track_tile']`, engine.rs:167-312)
        is_extra_opt = (ow[:, 0] != word_upg) & (ow[:, 0] != word_worker)
        extra_per_row = np.zeros(n_l, dtype=np.int32)
        if bool(is_extra_opt.any()):
            e_idxs = np.nonzero(is_extra_opt)[0]
            e_owners = np.searchsorted(offsets[1:], e_idxs, side="right")
            np.add.at(extra_per_row, e_owners, 1)

        has_upg_rows = np.nonzero(upg_per_row > 0)[0]
        batch_gpu = buf.to_gpu(device, n=n_l, m=m_l, pack_len=pk_l, include_priv=True, include_options=True)

        if step_i >= 25 and saved_midgame_batch is None:
            saved_midgame_batch = {k: v.clone() for k, v in batch_gpu.items()}
            saved_midgame_pk = pk_l

        if len(has_upg_rows) > 0:
            if saved_upg_batch is None:
                saved_upg_batch = {k: v.clone() for k, v in batch_gpu.items()}
                saved_upg_pk = pk_l
            if saved_uow_batch is None:
                uow_pure_r = -1
                pure_u_r = -1
                for r in has_upg_rows.tolist():
                    s0_c, s1_c = int(offsets[r]), int(offsets[r + 1])
                    has_w_c = bool((ow[s0_c:s1_c, 0] == word_worker).any())
                    if has_w_c and int(extra_per_row[r]) == 0:
                        uow_pure_r = r
                    elif not has_w_c:
                        pure_u_r = r
                if uow_pure_r >= 0:
                    saved_uow_batch = {k: v.clone() for k, v in batch_gpu.items()}
                    saved_uow_pk = pk_l
                    saved_uow_row_idx = uow_pure_r
                    saved_pure_upg_row_idx = pure_u_r
            if saved_uow_extra_batch is None:
                for r in has_upg_rows.tolist():
                    s0_c, s1_c = int(offsets[r]), int(offsets[r + 1])
                    if bool((ow[s0_c:s1_c, 0] == word_worker).any()) and int(extra_per_row[r]) > 0:
                        saved_uow_extra_batch = {k: v.clone() for k, v in batch_gpu.items()}
                        saved_uow_extra_pk = pk_l
                        saved_uow_extra_row_idx = r
                        break

            # 1) Verify exact `upg_cnt == 0 <==> n_upg_per_row == 5` bijection on EVERY Upgrade/UoW row!
            for r in has_upg_rows.tolist():
                upg_cnt_scalar = int(round(float(sum(sc[r, c] for c in my_upg_cols))))
                assert (upg_cnt_scalar == 0) == (int(upg_per_row[r]) == 5), (
                    f"U-F5-2 FAIL: bijection broken! upg_cnt_scalar={upg_cnt_scalar} vs n_upg_per_row={upg_per_row[r]}"
                )
                bijection_checked += 1

            # 2) Assign ALL 11 regimes across rows (cycling FREE, 5 Drop-1, 5 First-Upg)
            rf_np = np.zeros(n_l, dtype=np.uint8)
            ru_np = np.zeros(n_l, dtype=np.uint8)
            for idx_i, r in enumerate(has_upg_rows.tolist()):
                reg = (step_i + idx_i) % 11
                if 1 <= reg <= 5:
                    rf_np[r] = np.uint8(1 << (reg - 1))
                elif 6 <= reg <= 10:
                    ru_np[r] = np.uint8(1 << (reg - 6))
            rf_t = torch.from_numpy(rf_np).to(device)
            ru_t = torch.from_numpy(ru_np).to(device)

            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            try:
                base_net.eval()
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    lp_curr, _, _ = base_net.forward_act(
                        batch_gpu, pack_len=pk_l, need_value=False, **_pack_curr_kwargs(fa_params, rf_t, ru_t)
                    )
                    acts_s, picked_s, lp_ch_s = sample_gumbel_max(
                        lp_curr, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=False
                    )
                    acts_g, _, _ = sample_gumbel_max(
                        lp_curr, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=True
                    )
                    lp_free_ref, _, _ = base_net.forward_act(batch_gpu, pack_len=pk_l, need_value=False)
            finally:
                if is_cuda:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
                    torch.backends.cudnn.allow_tf32 = prev_c_tf32

            lp_np = lp_curr.detach().cpu().float().numpy()
            lp_free_np = lp_free_ref.detach().cpu().float().numpy()
            as_np = acts_s.detach().cpu().numpy()
            ag_np = acts_g.detach().cpu().numpy()

            for r in has_upg_rows.tolist():
                s0, s1 = int(offsets[r]), int(offsets[r + 1])
                row_ow = ow[s0:s1]
                row_lp = lp_np[s0:s1]
                row_probs = np.exp(row_lp)
                fv = int(rf_np[r])
                uv = int(ru_np[r])
                has_worker = bool((row_ow[:, 0] == word_worker).any())
                is_first_row = (int(upg_per_row[r]) == 5) and (uv != 0)

                if fv == 0 and uv == 0:
                    # FREE row: exact 0.0 diff vs unmasked reference!
                    assert float(np.max(np.abs(row_lp - lp_free_np[s0:s1]))) <= 1e-6, "U-F5-2 FAIL: FREE row drifted!"
                elif fv != 0:
                    a = fv.bit_length() - 1
                    drop1_rows_checked[a] += 1
                    forb_opt = (row_ow[:, 0] == word_upg) & (row_ow[:, 1] == act_word_ids[a])
                    unmasked = ~forb_opt
                    assert int(unmasked.sum()) >= 1, f"U-F5-2 FAIL: Drop-1({a}) left 0 unmasked options!"
                    if forb_opt[as_np[r]] or forb_opt[ag_np[r]]:
                        forbidden_picks_total += 1
                    assert float(row_probs[forb_opt].max(initial=0.0)) <= 1e-10, "U-F5-2 FAIL: Drop-1 prob > 0!"
                    max_prob_sum_err = max(max_prob_sum_err, abs(float(row_probs[unmasked].sum()) - 1.0))
                    if has_worker:
                        # Worker MUST remain unmasked on Drop-1!
                        w_mask = row_ow[:, 0] == word_worker
                        assert float(row_lp[w_mask].max()) > -1e10, "U-F5-2 FAIL: Drop-1 masked Worker!"
                        drop1_uow_worker_unmasked_rows += 1
                elif is_first_row:
                    a = uv.bit_length() - 1
                    first_upg_rows_checked[a] += 1
                    target_opt = (row_ow[:, 0] == word_upg) & (row_ow[:, 1] == act_word_ids[a])
                    forb_upg = (row_ow[:, 0] == word_upg) & (~target_opt)
                    w_mask = row_ow[:, 0] == word_worker
                    extra_mask = (row_ow[:, 0] != word_upg) & (~w_mask)
                    has_extra = bool(extra_mask.any())
                    assert int(target_opt.sum()) == 1, f"U-F5-2 FAIL: First-Upg({a}) target missing at upg_cnt==0!"
                    assert float(row_probs[forb_upg].max(initial=0.0)) <= 1e-10, (
                        f"U-F5-2 FAIL: First-Upg({a}) left forbidden upgrade unmasked!"
                    )
                    if has_worker:
                        first_uow_rows_checked += 1
                        if w_mask[as_np[r]] or w_mask[ag_np[r]]:
                            worker_evasion_picks += 1
                        assert float(row_probs[w_mask].max()) <= 1e-10, "U-F5-2 FAIL: First-Upg left Worker unmasked!"
                    if not has_extra:
                        # Pure 1-opt row (no harbor / use_track_tile extras): EXACTLY 1 unmasked option (Upgrade(a))!
                        first_upg_pure_1opt_rows += 1
                        if not target_opt[as_np[r]] or not target_opt[ag_np[r]]:
                            forbidden_picks_total += 1
                        assert abs(float(row_lp[target_opt][0])) <= 1e-5, (
                            f"U-F5-2 FAIL: forced 1-opt First-Upg logp != 0.0 ({row_lp[target_opt][0]})!"
                        )
                    else:
                        # Non-consuming mid-turn extras (`plan7a` `['harbor']` / `['use_track_tile']`, #171):
                        # remain legal alongside target_opt without evading the unpopped upgrade frame!
                        first_upg_extra_rows += 1
                        if allowed_extra_words:
                            extra_w0 = set(int(w) for w in row_ow[extra_mask, 0].tolist())
                            assert extra_w0 <= allowed_extra_words, (
                                f"U-F5-2 FAIL: unexpected extra option words {extra_w0 - allowed_extra_words} in First-Upg row!"
                            )
                        unmasked = target_opt | extra_mask
                        assert float(row_lp[target_opt][0]) > -1e10 and float(row_probs[target_opt][0]) > 0.0, (
                            f"U-F5-2 FAIL: First-Upg target_opt masked on extra-present row ({row_lp[target_opt][0]})!"
                        )
                        max_prob_sum_err = max(max_prob_sum_err, abs(float(row_probs[unmasked].sum()) - 1.0))
                        if (not unmasked[as_np[r]]) or (not unmasked[ag_np[r]]):
                            forbidden_picks_total += 1
                else:
                    # First-Upg(a) at upg_cnt >= 1: strict no-op == FREE!
                    assert float(np.max(np.abs(row_lp - lp_free_np[s0:s1]))) <= 1e-6, (
                        "U-F5-2 FAIL: First-Upg active after upg_cnt >= 1!"
                    )

            # 3) Autograd update-0 ratio parity & finite grads in BOTH fp32 and bf16!
            if not grad_checked["fp32"] or (is_cuda and not grad_checked["bf16"]):
                for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
                    if grad_checked[mode]:
                        continue
                    if is_cuda and mode == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    try:
                        base_net.train()
                        base_net.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
                            out_tr = base_net.forward_train(
                                batch_gpu, pack_len=pk_l, compute_value=False, **_pack_curr_kwargs(ft_params, rf_t, ru_t)
                            )
                            new_lp = out_tr["logp"].index_select(0, picked_s)
                            ent = out_tr["entropy"]
                            z_loss = out_tr["logit_z_loss"]
                            ratio = torch.exp(new_lp.float() - lp_ch_s.float())
                            loss = -ratio.mean() - 0.008 * ent.mean() + 1e-4 * z_loss.mean()
                        assert torch.isfinite(loss).all() and torch.isfinite(ent).all() and torch.isfinite(z_loss).all()
                        loss.backward()
                        for pname, p in base_net.named_parameters():
                            if p.grad is not None:
                                assert torch.isfinite(p.grad).all(), f"U-F5-2 FAIL ({mode}): non-finite grad in {pname}!"
                        if mode == "fp32":
                            max_ratio_err_fp32 = max(max_ratio_err_fp32, float((ratio - 1.0).abs().max().item()))
                        base_net.zero_grad(set_to_none=True)
                        base_net.eval()
                        grad_checked[mode] = True
                    finally:
                        if is_cuda:
                            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
                            torch.backends.cudnn.allow_tf32 = prev_c_tf32

            # 4) Exact ∂logp/∂θ == 0.0 on pure (no harbor/track-tile extra) forced 1-option First-Upg(a) rows!
            pure_r5_np = (upg_per_row == 5) & (extra_per_row == 0)
            if max_forced_1opt_grad < 0.0 and bool(pure_r5_np.any()):
                r5_mask = torch.from_numpy(pure_r5_np.astype(np.bool_)).to(device)
                rf_zero = torch.zeros(n_l, dtype=torch.uint8, device=device)
                ru_all_sp = torch.full((n_l,), 0x10, dtype=torch.uint8, device=device)  # Force Sponsors-1st
                base_net.train()
                base_net.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=False):
                    out_1o = base_net.forward_train(
                        batch_gpu, pack_len=pk_l, compute_value=False, **_pack_curr_kwargs(ft_params, rf_zero, ru_all_sp)
                    )
                    _, picked_1o, _ = sample_gumbel_max(
                        out_1o["logp"].detach(), batch_gpu["owner"].long(), batch_gpu["counts"], greedy=True
                    )
                    lp_1o = out_1o["logp"].index_select(0, picked_1o)[r5_mask]
                    ent_1o = out_1o["entropy"][r5_mask]
                    z_1o = out_1o["logit_z_loss"][r5_mask]
                    assert float(lp_1o.abs().max().item()) <= 1e-5
                    assert float(ent_1o.abs().max().item()) <= 1e-5
                    assert float(z_1o.abs().max().item()) <= 1e-5
                    (lp_1o.sum() + ent_1o.sum() + z_1o.sum()).backward()
                gmax = 0.0
                for p in base_net.parameters():
                    if p.grad is not None:
                        gmax = max(gmax, float(p.grad.detach().abs().max().item()))
                max_forced_1opt_grad = gmax
                assert max_forced_1opt_grad <= 1e-6, f"U-F5-2 FAIL: forced 1-opt grad non-zero ({max_forced_1opt_grad})!"
                base_net.zero_grad(set_to_none=True)
                base_net.eval()

            next_acts = as_np.astype(np.int32)
        else:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                lp_step, _, _ = base_net.forward_act(batch_gpu, pack_len=pk_l, need_value=False)
                acts_t, _, _ = sample_gumbel_max(lp_step, batch_gpu["owner"].long(), batch_gpu["counts"], greedy=False)
            next_acts = acts_t.detach().cpu().numpy().astype(np.int32)

        tot_u_checked = sum(drop1_rows_checked) + sum(first_upg_rows_checked)
        if (
            tot_u_checked >= upg_rows_target
            and all(c >= 5 for c in drop1_rows_checked)
            and all(c >= 2 for c in first_upg_rows_checked)
            and first_upg_pure_1opt_rows >= 1
            and grad_checked["fp32"]
            and (not is_cuda or grad_checked["bf16"])
            and max_forced_1opt_grad >= 0.0
            and saved_midgame_batch is not None
            and saved_uow_batch is not None
        ):
            break
        sr = env.step_and_encode_into(next_acts, buf.rust_dict)
        n_l, m_l, pk_l = int(sr[0]), int(sr[1]), int(sr[2])

    assert forbidden_picks_total == 0, f"U-F5-2 FAIL: forbidden_picks_total={forbidden_picks_total}!"
    assert worker_evasion_picks == 0, f"U-F5-2 FAIL: worker_evasion_picks={worker_evasion_picks}!"
    assert all(c > 0 for c in drop1_rows_checked), f"U-F5-2 FAIL: missed Drop-1 masks: {drop1_rows_checked}"
    assert all(c > 0 for c in first_upg_rows_checked), f"U-F5-2 FAIL: missed First-Upg masks: {first_upg_rows_checked}"
    assert first_upg_pure_1opt_rows >= 1, "U-F5-2 FAIL: observed 0 pure harbor-free 1-opt First-Upg rows!"
    assert max_prob_sum_err <= 1e-4, f"U-F5-2 FAIL: max_prob_sum_err={max_prob_sum_err}!"
    assert max_ratio_err_fp32 <= 1e-5, f"U-F5-2 FAIL: max_ratio_err_fp32={max_ratio_err_fp32}!"
    assert max_forced_1opt_grad >= 0.0 and max_forced_1opt_grad <= 1e-6
    assert saved_midgame_batch is not None and saved_upg_batch is not None and saved_uow_batch is not None

    # --- U-F5-2a (#160 Addendum): W2@1w (`0x20`) forced Worker ONLY when workers==1 & UpgradeOrWorker ---
    b_uow = int(saved_uow_batch["scalars"].shape[0])
    rf_z_uow = torch.zeros(b_uow, dtype=torch.uint8, device=device)
    ru_w2_uow = torch.full((b_uow,), CURRICULUM_W2_1W_BIT, dtype=torch.uint8, device=device)

    # Case A: workers == 1 (scalars[:, 5] = 0.25 < 0.375) on UpgradeOrWorker row -> forces Worker (n_unmasked==1)!
    uow_b_1w = {k: v.clone() for k, v in saved_uow_batch.items()}
    uow_b_1w["scalars"][:, 5] = 0.25
    # Case B: workers == 2 (scalars[:, 5] = 0.50 >= 0.375) -> strict no-op == FREE!
    uow_b_2w = {k: v.clone() for k, v in saved_uow_batch.items()}
    uow_b_2w["scalars"][:, 5] = 0.50

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        base_net.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            lp_w2_1w, _, _ = base_net.forward_act(
                uow_b_1w, pack_len=saved_uow_pk, need_value=False,
                row_forbid_mask=rf_z_uow, row_first_upg_mask=ru_w2_uow,
            )
            acts_w2_1w, picked_w2_1w, lp_ch_w2_1w = sample_gumbel_max(
                lp_w2_1w, uow_b_1w["owner"].long(), uow_b_1w["counts"], greedy=False
            )
            lp_free_1w, _, _ = base_net.forward_act(uow_b_1w, pack_len=saved_uow_pk, need_value=False)
            lp_w2_2w, _, _ = base_net.forward_act(
                uow_b_2w, pack_len=saved_uow_pk, need_value=False,
                row_forbid_mask=rf_z_uow, row_first_upg_mask=ru_w2_uow,
            )
            lp_free_2w, _, _ = base_net.forward_act(uow_b_2w, pack_len=saved_uow_pk, need_value=False)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32

    ow_uow = uow_b_1w["option_words"].detach().cpu().numpy()
    own_uow = uow_b_1w["owner"].detach().cpu().numpy()
    r_mask_uow = own_uow == saved_uow_row_idx
    row_ow_uow = ow_uow[r_mask_uow]
    row_lp_1w = lp_w2_1w.detach().cpu().float().numpy()[r_mask_uow]
    w_is_worker = row_ow_uow[:, 0] == word_worker
    w_is_upg = row_ow_uow[:, 0] == word_upg
    assert int(w_is_worker.sum()) == 1 and int(w_is_upg.sum()) >= 1
    assert abs(float(row_lp_1w[w_is_worker][0])) <= 1e-5, f"U-F5-2 W2@1w FAIL: Worker logp != 0.0 ({row_lp_1w[w_is_worker]})"
    assert float(np.exp(row_lp_1w[w_is_upg]).max()) <= 1e-10, "U-F5-2 W2@1w FAIL: Upgrade prob > 0 when W2@1w forced!"
    picked_local_uow = int(acts_w2_1w[saved_uow_row_idx].item())
    assert bool(w_is_worker[picked_local_uow]), "U-F5-2 W2@1w FAIL: stochastic sample did not pick Worker!"

    # Case B: workers == 2 MUST be exact no-op == FREE across ALL rows!
    w2_at_2w_diff = float((lp_w2_2w.float() - lp_free_2w.float()).abs().max().item())
    assert w2_at_2w_diff <= 1e-6, f"U-F5-2 W2@1w FAIL: 0x20 did not expire at workers==2 (diff={w2_at_2w_diff})!"

    # Case C: Pure Frame::Upgrade (no Worker option) even at workers == 1 MUST be exact no-op == FREE!
    w2_pure_upg_diff = 0.0
    if saved_pure_upg_row_idx >= 0:
        r_mask_pu = own_uow == saved_pure_upg_row_idx
        w2_pure_upg_diff = float((lp_w2_1w.float()[r_mask_pu] - lp_free_1w.float()[r_mask_pu]).abs().max().item())
        assert w2_pure_upg_diff <= 1e-6, f"U-F5-2 W2@1w FAIL: 0x20 mutated pure Frame::Upgrade ({w2_pure_upg_diff})!"

    # Autograd ratio == 1.0 + finite grads (fp32 + bf16) + exact ∂logp/∂θ == 0.0 on forced W2@1w row!
    w2_ratio_err_fp32 = 0.0
    w2_forced_grad = 0.0
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        if is_cuda and mode == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            base_net.train()
            base_net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
                out_w2 = base_net.forward_train(
                    uow_b_1w, pack_len=saved_uow_pk, compute_value=False,
                    row_forbid_mask=rf_z_uow, row_first_upg_mask=ru_w2_uow,
                )
                nlp_w2 = out_w2["logp"].index_select(0, picked_w2_1w)
                ratio_w2 = torch.exp(nlp_w2.float() - lp_ch_w2_1w.float())
                loss_w2 = -ratio_w2.mean() - 0.008 * out_w2["entropy"].mean() + 1e-4 * out_w2["logit_z_loss"].mean()
            assert torch.isfinite(loss_w2).all()
            loss_w2.backward()
            for pname, p in base_net.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"U-F5-2 W2@1w FAIL ({mode}): non-finite grad in {pname}!"
            if mode == "fp32":
                w2_ratio_err_fp32 = float((ratio_w2 - 1.0).abs().max().item())
                assert w2_ratio_err_fp32 <= 1e-5, f"U-F5-2 W2@1w FAIL: fp32 ratio err={w2_ratio_err_fp32}!"
            base_net.zero_grad(set_to_none=True)
            if mode == "fp32":
                with torch.autocast("cuda", enabled=False):
                    out_w2_g = base_net.forward_train(
                        uow_b_1w, pack_len=saved_uow_pk, compute_value=False,
                        row_forbid_mask=rf_z_uow, row_first_upg_mask=ru_w2_uow,
                    )
                    lp_uow_only = out_w2_g["logp"].index_select(0, picked_w2_1w)[saved_uow_row_idx]
                    ent_uow_only = out_w2_g["entropy"][saved_uow_row_idx]
                    z_uow_only = out_w2_g["logit_z_loss"][saved_uow_row_idx]
                    (lp_uow_only + ent_uow_only + z_uow_only).backward()
                for p in base_net.parameters():
                    if p.grad is not None:
                        w2_forced_grad = max(w2_forced_grad, float(p.grad.detach().abs().max().item()))
                assert w2_forced_grad <= 1e-6, f"U-F5-2 W2@1w FAIL: forced 1-opt grad={w2_forced_grad}!"
                base_net.zero_grad(set_to_none=True)
            base_net.eval()
        finally:
            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
                torch.backends.cudnn.allow_tf32 = prev_c_tf32

    # Case D (opportunistic): extra-present (`plan7a` harbor / use_track_tile) UpgradeOrWorker row under W2@1w (#171)
    w2_extra_checked = False
    if saved_uow_extra_batch is not None and saved_uow_extra_row_idx >= 0:
        b_ue = int(saved_uow_extra_batch["scalars"].shape[0])
        uow_e_1w = {k: v.clone() for k, v in saved_uow_extra_batch.items()}
        uow_e_1w["scalars"][:, 5] = 0.25
        rf_ze = torch.zeros(b_ue, dtype=torch.uint8, device=device)
        ru_w2e = torch.full((b_ue,), CURRICULUM_W2_1W_BIT, dtype=torch.uint8, device=device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            lp_e_1w, _, _ = base_net.forward_act(
                uow_e_1w, pack_len=saved_uow_extra_pk, need_value=False,
                row_forbid_mask=rf_ze, row_first_upg_mask=ru_w2e,
            )
        ow_ue = uow_e_1w["option_words"].detach().cpu().numpy()
        own_ue = uow_e_1w["owner"].detach().cpu().numpy()
        rm_ue = own_ue == saved_uow_extra_row_idx
        row_ow_ue = ow_ue[rm_ue]
        row_lp_ue = lp_e_1w.detach().cpu().float().numpy()[rm_ue]
        row_p_ue = np.exp(row_lp_ue)
        ue_w = row_ow_ue[:, 0] == word_worker
        ue_u = row_ow_ue[:, 0] == word_upg
        ue_x = (~ue_w) & (~ue_u)
        assert float(row_p_ue[ue_u].max()) <= 1e-10, "U-F5-2 W2@1w FAIL: Upgrade unmasked on extra-present UoW row!"
        assert float(row_lp_ue[ue_w][0]) > -1e10 and float(row_p_ue[ue_w][0]) > 0.0, (
            "U-F5-2 W2@1w FAIL: Worker masked on extra-present UoW row!"
        )
        assert abs(float(row_p_ue[ue_w | ue_x].sum()) - 1.0) <= 1e-4, (
            "U-F5-2 W2@1w FAIL: unmasked prob sum != 1.0 on extra-present UoW row!"
        )
        w2_extra_checked = True

    report["u_f5_2a_dual_row_masks"] = {
        "status": "PASS",
        "bijection_rows_verified": bijection_checked,
        "drop1_rows_by_action": drop1_rows_checked,
        "first_upg_rows_by_action": first_upg_rows_checked,
        "first_upg_pure_1opt_rows": first_upg_pure_1opt_rows,
        "first_upg_extra_rows": first_upg_extra_rows,
        "first_uow_rows_checked": first_uow_rows_checked,
        "drop1_uow_worker_unmasked_rows": drop1_uow_worker_unmasked_rows,
        "forbidden_picks": forbidden_picks_total,
        "worker_evasion_picks": worker_evasion_picks,
        "max_prob_sum_err": max_prob_sum_err,
        "max_ratio_err_fp32": max_ratio_err_fp32,
        "max_forced_1opt_grad": max_forced_1opt_grad,
        "w2_1w_at_2w_diff": w2_at_2w_diff,
        "w2_1w_pure_upg_diff": w2_pure_upg_diff,
        "w2_1w_extra_row_checked": w2_extra_checked,
        "w2_1w_ratio_err_fp32": w2_ratio_err_fp32,
        "w2_1w_forced_grad": w2_forced_grad,
        "grad_checked": grad_checked,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("[U-F5-2a DUAL-ROW MASK + W2@1w PASS]", report["u_f5_2a_dual_row_masks"], flush=True)

    # --- U-F5-2b: Value-Only 22-Dim Exact-Markov Zero-Init curr_film_{val,obs} (#160) ---
    t1 = time.perf_counter()
    c_cfg = dict(base_cfg)
    c_cfg["use_obs_value"] = True
    c_cfg["use_inc_aux"] = True
    c_cfg["curr_cond_dim"] = CURR_COND_DIM  # 22 dims (#160)
    cnet = FastArkNovaPPONet(**c_cfg).to(device).eval()
    cnet.load_state_dict(base_net.state_dict(), strict=False)
    if hasattr(cnet, "fixed_board_id"):
        cnet.fixed_board_id = None

    curr_param_names = [n for n, _ in cnet.named_parameters() if "curr_film" in n]
    assert any("curr_film_val" in n for n in curr_param_names), f"U-F5-2b FAIL: missing curr_film_val: {curr_param_names}"
    assert any("curr_film_obs" in n for n in curr_param_names), f"U-F5-2b FAIL: missing curr_film_obs: {curr_param_names}"
    assert not any("pol" in n for n in curr_param_names), f"U-F5-2b FAIL: illegal curr_film_pol found: {curr_param_names}"
    assert cnet.curr_film_val.bias is None and cnet.curr_film_obs.bias is None, "U-F5-2b FAIL: curr_film has bias!"
    assert tuple(cnet.curr_film_val.weight.shape)[1] == CURR_COND_DIM
    assert float(cnet.curr_film_val.weight.abs().max().item()) == 0.0, "U-F5-2b FAIL: curr_film_val not zero-init!"
    assert float(cnet.curr_film_obs.weight.abs().max().item()) == 0.0, "U-F5-2b FAIL: curr_film_obs not zero-init!"
    assert any("curr_film_" in p for p in _FRESH_HEAD_EMA_PREFIXES), "U-F5-2b FAIL: curr_film_ missing from _FRESH_HEAD_EMA_PREFIXES!"
    assert any("curr_film_obs" in p for p in train_ppo_mod._OBS_ONLY_PREFIXES), "U-F5-2b FAIL: curr_film_obs missing from _OBS_ONLY_PREFIXES!"

    # Verify Exact-Markov expiry on public `build_curr_cond` across all 22 dims (incl. W2@1w dims 20 & 21!)
    b_mg = int(saved_midgame_batch["scalars"].shape[0])
    sc_test = saved_midgame_batch["scalars"].clone()
    w_stride = int(getattr(E, "_PLAYER_SCALAR_WIDTH", 0))
    assert w_stride > 0
    # Row 0: 0 upgs + 1 worker (0.25); Row 1: 1 upg + 2 workers (0.50); Row 2: 3 upgs + 2 workers; Row 3: 4 upgs + 2 workers
    for r_idx, cnt, w_val in ((0, 0, 0.25), (1, 1, 0.50), (2, 3, 0.50), (3, 4, 0.50)):
        sc_test[r_idx, 5] = w_val
        sc_test[r_idx, w_stride + 5] = w_val
        for a_i, col in enumerate(my_upg_cols):
            val = 1.0 if a_i < cnt else 0.0
            sc_test[r_idx, col] = val
            sc_test[r_idx, w_stride + col] = val
    mg_active = {k: v.clone() for k, v in saved_midgame_batch.items()}
    mg_active["scalars"] = sc_test
    rf_all_bu = torch.full((b_mg,), 0x02, dtype=torch.uint8, device=device)
    ru_all_sp = torch.full((b_mg,), 0x10, dtype=torch.uint8, device=device)
    ru_all_w2 = torch.full((b_mg,), CURRICULUM_W2_1W_BIT, dtype=torch.uint8, device=device)
    z_u8 = torch.zeros(b_mg, dtype=torch.uint8, device=device)

    cc_free = cnet.build_curr_cond(mg_active, curr_meta=(z_u8, z_u8, z_u8, z_u8))
    assert cc_free is not None and cc_free.shape == (b_mg, CURR_COND_DIM) and float(cc_free.abs().max().item()) == 0.0
    cc_first = cnet.build_curr_cond(mg_active, curr_meta=(z_u8, ru_all_sp, z_u8, ru_all_sp))
    assert float(cc_first[0].sum().item()) == 2.0 and float(cc_first[1:4].abs().max().item()) == 0.0
    cc_drop = cnet.build_curr_cond(mg_active, curr_meta=(rf_all_bu, z_u8, rf_all_bu, z_u8))
    assert float(cc_drop[0:3].sum().item()) == 6.0 and float(cc_drop[3].abs().max().item()) == 0.0
    cc_w2 = cnet.build_curr_cond(mg_active, curr_meta=(z_u8, ru_all_w2, z_u8, ru_all_w2))
    assert float(cc_w2[0, 20].item()) == 1.0 and float(cc_w2[0, 21].item()) == 1.0, "U-F5-2b FAIL: W2@1w inactive at workers==1!"
    assert float(cc_w2[1:4].abs().max().item()) == 0.0, "U-F5-2b FAIL: W2@1w did not expire at workers>=2!"
    # Seat-flip symmetry check (dims [0:10] <-> [10:20] AND dim 20 <-> dim 21)
    mg_1 = {"scalars": sc_test[:1]}
    cc_a1 = cnet.build_curr_cond(mg_1, curr_meta=(rf_all_bu[:1], ru_all_w2[:1], z_u8[:1], ru_all_sp[:1]))
    cc_a2 = cnet.build_curr_cond(mg_1, curr_meta=(z_u8[:1], ru_all_sp[:1], rf_all_bu[:1], ru_all_w2[:1]))
    assert torch.equal(cc_a1[:, :10], cc_a2[:, 10:20]) and torch.equal(cc_a1[:, 10:20], cc_a2[:, :10])
    assert torch.equal(cc_a1[:, 20], cc_a2[:, 21]) and torch.equal(cc_a1[:, 21], cc_a2[:, 20])

    # Perturb curr_film_{val,obs} to non-zero weights -> verify zero policy leak, FREE==None==stripped 0.0 ULP, v_obs_priv_leak==0.0
    gen = torch.Generator(device=device).manual_seed(20344099)
    with torch.no_grad():
        cnet.curr_film_val.weight.copy_(torch.randn(cnet.curr_film_val.weight.shape, generator=gen, device=device) * 0.15)
        cnet.curr_film_obs.weight.copy_(torch.randn(cnet.curr_film_obs.weight.shape, generator=gen, device=device) * 0.15)

    cm_active = (rf_all_bu, z_u8, z_u8, z_u8)
    cm_free = (z_u8, z_u8, z_u8, z_u8)
    cm_opp_only = (z_u8, z_u8, rf_all_bu, z_u8)

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            vw_none, vm_none = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=False)
            vo_none, mo_none = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=True)
            vw_free, vm_free = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=False, curr_meta=cm_free)
            vo_free, mo_free = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=True, curr_meta=cm_free)
            vw_act, _ = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=False, curr_meta=cm_active)
            vo_act, mo_act = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=True, curr_meta=cm_active)

            lp_none, _, _ = cnet.forward_act(mg_active, pack_len=saved_midgame_pk, need_value=False)
            lp_opp_curr, _, _ = cnet.forward_act(mg_active, pack_len=saved_midgame_pk, need_value=False, curr_meta=cm_opp_only)

            mg_scr = {k: v.clone() for k, v in mg_active.items()}
            mg_scr["priv_sets"] = torch.zeros_like(mg_scr["priv_sets"])
            mg_scr["priv_positions"] = torch.zeros_like(mg_scr["priv_positions"])
            mg_scr["priv_scalars"] = torch.randn_like(mg_scr["priv_scalars"]) * 10.0
            vo_scr, mo_scr = cnet.forward_value(mg_scr, pack_len=saved_midgame_pk, obs_only=True, curr_meta=cm_active)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32

    pol_curr_leak = float((lp_none - lp_opp_curr).abs().max().item())
    vw_delta_active = float((vw_act[:3] - vw_none[:3]).abs().max().item())
    vo_delta_active = float((vo_act[:3] - vo_none[:3]).abs().max().item())
    free_vs_none_diff = float(
        max(
            (vw_free - vw_none).abs().max().item(),
            (vm_free - vm_none).abs().max().item(),
            (vo_free - vo_none).abs().max().item(),
            (mo_free - mo_none).abs().max().item(),
        )
    )
    v_obs_priv_leak = float(max((vo_act - vo_scr).abs().max().item(), (mo_act - mo_scr).abs().max().item()))
    assert pol_curr_leak == 0.0, f"U-F5-2b FAIL: policy leaked curr_cond ({pol_curr_leak})!"
    assert vw_delta_active > 1e-4 and vo_delta_active > 1e-4, (
        f"U-F5-2b FAIL: active curr_film did not modulate values (vw={vw_delta_active}, vo={vo_delta_active})!"
    )
    assert free_vs_none_diff == 0.0, f"U-F5-2b FAIL: FREE curr_cond != None ({free_vs_none_diff})!"
    assert v_obs_priv_leak == 0.0, f"U-F5-2b FAIL: V_obs leaked priv_* under curr_cond ({v_obs_priv_leak})!"

    # Strip-to-vanilla 0.0 ULP parity check (`strip_curr_film()` returns a fresh vanilla copy!)
    assert hasattr(cnet, "strip_curr_film"), "U-F5-2b FAIL: FastArkNovaPPONet missing strip_curr_film()!"
    stripped_net = cnet.strip_curr_film().eval()
    assert not any("curr_film" in n for n, _ in stripped_net.named_parameters()), "U-F5-2b FAIL: strip_curr_film left params!"
    assert int(stripped_net.cfg.get("curr_cond_dim", 0)) == 0, "U-F5-2b FAIL: strip_curr_film left cfg['curr_cond_dim']!=0!"
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            vw_str, vm_str = stripped_net.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=False)
            vo_str, mo_str = stripped_net.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=True)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32
    strip_ulp_diff = float(
        max(
            (vw_str - vw_none).abs().max().item(),
            (vm_str - vm_none).abs().max().item(),
            (vo_str - vo_none).abs().max().item(),
            (mo_str - mo_none).abs().max().item(),
        )
    )
    assert strip_ulp_diff == 0.0, f"U-F5-2b FAIL: stripped model drifted from curr=0 ({strip_ulp_diff})!"

    # Phase-2 inactive-head freeze check (0.0 AdamW weight-decay drift on curr_film_{val,obs}!)
    opt_p2, _ = train_ppo_mod.build_ppo_optimizer(
        cnet,
        lr=1e-3,
        val_lr_mult=1.0,
        weight_decay=1e-2,
        fused_adam=False,
        device=device,
        train_obs_value=True,
        train_inc_aux_world=True,
        train_inc_aux_obs=True,
        train_inc_aux_pol=False,
        train_vrank=False,
        train_curr_film=False,
    )
    assert not cnet.curr_film_val.weight.requires_grad and not cnet.curr_film_obs.weight.requires_grad, (
        "U-F5-2b FAIL: train_curr_film=False did not freeze curr_film_{val,obs}!"
    )
    snap_cf_v = cnet.curr_film_val.weight.detach().clone()
    snap_cf_o = cnet.curr_film_obs.weight.detach().clone()
    cnet.train()
    for _ in range(3):
        opt_p2.zero_grad(set_to_none=True)
        vw_t, _ = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=False)
        vo_t, _ = cnet.forward_value(mg_active, pack_len=saved_midgame_pk, obs_only=True)
        (vw_t.pow(2).mean() + vo_t.pow(2).mean()).backward()
        opt_p2.step()
    freeze_drift = float(
        max(
            (cnet.curr_film_val.weight.detach() - snap_cf_v).abs().max().item(),
            (cnet.curr_film_obs.weight.detach() - snap_cf_o).abs().max().item(),
        )
    )
    assert cnet.curr_film_val.weight.grad is None and cnet.curr_film_obs.weight.grad is None
    assert freeze_drift == 0.0, f"U-F5-2b FAIL: Phase-2 frozen curr_film drifted by {freeze_drift}!"

    report["u_f5_2b_curr_film_val_obs"] = {
        "status": "PASS",
        "curr_cond_dim": CURR_COND_DIM,
        "zero_curr_film_pol": True,
        "pol_curr_leak": pol_curr_leak,
        "active_vw_delta": round(vw_delta_active, 5),
        "active_vo_delta": round(vo_delta_active, 5),
        "free_vs_none_diff": free_vs_none_diff,
        "strip_to_vanilla_ulp_diff": strip_ulp_diff,
        "v_obs_priv_leak": v_obs_priv_leak,
        "phase2_freeze_adamw_drift": freeze_drift,
        "elapsed_s": round(time.perf_counter() - t1, 2),
    }
    print("[U-F5-2b CURR_FILM PASS]", report["u_f5_2b_curr_film_val_obs"], flush=True)

    # --- U-F5-2c: W3 Masked-Safe Forward KL Zero-NaN Check (`compute_masked_safe_forward_kl`) ---
    t2 = time.perf_counter()
    teacher_es = copy.deepcopy(base_net).eval()
    teacher_es.set_forbid_upgrade_actions(("build",), forbid_uow_upgrade_at_1w=False)
    student_w3 = copy.deepcopy(base_net)
    student_w3.set_forbid_upgrade_actions((), forbid_uow_upgrade_at_1w=False)

    with torch.no_grad():
        lp_t_es, _, _ = teacher_es.forward_act(saved_upg_batch, pack_len=saved_upg_pk, need_value=False)
    pi_t_es = torch.exp(lp_t_es.float())
    n_zero_pi = int((pi_t_es == 0.0).sum().item())
    assert n_zero_pi > 0, "U-F5-2c FAIL: masked teacher E_S had 0 masked (pi_T==0) options on upgrade batch!"

    w3_modes: dict[str, float] = {}
    b_upg_w3 = int(saved_upg_batch["scalars"].shape[0])
    for mode in (["fp32", "bf16"] if is_cuda else ["fp32"]):
        student_w3.train()
        student_w3.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out_s = student_w3.forward_train(saved_upg_batch, pack_len=saved_upg_pk, compute_value=False)
            kl_w3 = compute_masked_safe_forward_kl(
                out_s["logp"], lp_t_es, saved_upg_batch["owner"].long(), b_upg_w3
            )
        assert torch.isfinite(kl_w3).all() and float(kl_w3.item()) >= -1e-6, (
            f"U-F5-2c FAIL ({mode}): invalid W3 KL={kl_w3.item()}!"
        )
        kl_w3.backward()
        for pname, p in student_w3.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"U-F5-2c FAIL ({mode}): non-finite W3 KL grad in {pname}!"
        w3_modes[mode] = round(float(kl_w3.item()), 6)
        student_w3.zero_grad(set_to_none=True)

    report["u_f5_2c_w3_masked_safe_kl"] = {
        "status": "PASS",
        "teacher_zero_prob_options": n_zero_pi,
        "kl_by_mode": w3_modes,
        "elapsed_s": round(time.perf_counter() - t2, 2),
    }
    print("[U-F5-2c W3 SAFE KL PASS]", report["u_f5_2c_w3_masked_safe_kl"], flush=True)

    report["status"] = "PASS"
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE U-F5-2 ALL PASS]", flush=True)


# ---------------------------------------------------------------------------
# Gate U-F5-3 Child: MacroSearch force_expand_all_upgrades & frame_scope=4
# ---------------------------------------------------------------------------


def _run_uf5_3_search_child(rs_root: Path, oracle_root: Path, ckpt_path: str, threads: int, out_json: Path) -> None:
    so_path = _prep_child_sys_path(rs_root, oracle_root)
    import torch
    from python.ppo.eval_ladder import load_any_model

    t0 = time.perf_counter()
    rmb = _load_run_macro_bench(rs_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    model, kind, _ = load_any_model(ckpt_path, device, use_ema=True)
    assert kind == "ppo"
    if hasattr(model, "fixed_board_id"):
        model.fixed_board_id = None
    model.eval()

    spec_legacy = dict(LIGHT_TITAN_FREE5_BASE)
    spec_def_off = dict(LIGHT_TITAN_FREE5_BASE)
    spec_def_off.update({
        "force_expand_all_upgrades": False,
        "upgrade_prior_weight": -1.0,
    })
    spec_greedy = {"kind": "greedy", "use_packed_obs": True}

    # 1) Default-OFF bit-exact parity in IEEE fp32 (TF32 disabled!)
    t_p1 = time.perf_counter()
    prev_m_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    prev_c_tf32 = bool(torch.backends.cudnn.allow_tf32) if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        res_leg = rmb.run_macro_h2h(
            "UF5_3_Legacy_Baseline",
            model,
            kind,
            model,
            kind,
            device,
            spec_a=spec_legacy,
            spec_b=spec_greedy,
            n_deals=1,
            seed_base=20345001,
            num_threads=threads,
            max_batch_size=1024,
            a_obs_value=False,
            b_obs_value=False,
            map_pool=list(PILOT_4_MAPS),
            use_bf16=False,
        )
        res_off = rmb.run_macro_h2h(
            "UF5_3_Default_OFF",
            model,
            kind,
            model,
            kind,
            device,
            spec_a=spec_def_off,
            spec_b=spec_greedy,
            n_deals=1,
            seed_base=20345001,
            num_threads=threads,
            max_batch_size=1024,
            a_obs_value=False,
            b_obs_value=False,
            map_pool=list(PILOT_4_MAPS),
            use_bf16=False,
        )
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32
    dt_p12 = round(time.perf_counter() - t_p1, 2)

    assert int(res_leg.get("failed", 0)) == 0 and int(res_leg.get("truncated", 0)) == 0
    assert int(res_off.get("failed", 0)) == 0 and int(res_off.get("truncated", 0)) == 0
    assert int(res_leg["telemetry"]["searches_a"]) >= 10, (
        f"U-F5-3 FAIL: too few legacy searches ({res_leg['telemetry']['searches_a']})!"
    )
    assert res_leg.get("per_game_margins") == res_off.get("per_game_margins"), (
        f"U-F5-3 FAIL: default-OFF drifted from legacy!\nleg={res_leg.get('per_game_margins')}\noff={res_off.get('per_game_margins')}"
    )
    assert res_leg["telemetry"]["searches_a"] == res_off["telemetry"]["searches_a"], (
        "U-F5-3 FAIL: default-OFF search count drifted from legacy!"
    )
    print(f"[U-F5-3 pass1+2 default-OFF fp32 parity PASS] searches={res_leg['telemetry']['searches_a']} ({dt_p12}s)", flush=True)

    # 2) force_expand_all_upgrades=True with extreme skip_p1_thresh=0.9999 & max_cands=4
    t_p3 = time.perf_counter()
    spec_force = dict(LIGHT_TITAN_FREE5_BASE)
    spec_force.update({
        "force_expand_all_upgrades": True,
        "upgrade_prior_weight": -1.0,
        "num_worlds": 4,
        "endgame_worlds": 4,
        "horizon_turns": 8,
        "endgame_horizon_turns": 16,
        "max_rollout_steps": 90,
        "max_cands": 4,
        "skip_p1_thresh": 0.9999,
        "turn_skip_p1_thresh": 0.9999,
        "endgame_skip_p1_thresh": 0.9999,
    })
    res_force = rmb.run_macro_h2h(
        "UF5_3_ForceExpandAllUpgrades",
        model,
        kind,
        model,
        kind,
        device,
        spec_a=spec_force,
        spec_b=spec_greedy,
        n_deals=2,
        seed_base=20345101,
        num_threads=threads,
        max_batch_size=1024,
        a_obs_value=False,
        b_obs_value=False,
        map_pool=list(PILOT_4_MAPS),
        use_bf16=is_cuda,
    )
    dt_p3 = round(time.perf_counter() - t_p3, 2)
    assert int(res_force.get("failed", 0)) == 0 and int(res_force.get("truncated", 0)) == 0
    bf_force = (res_force.get("telemetry") or {}).get("by_frame_a") or {}
    upg_searched_force = 0
    for fk, fv in bf_force.items():
        if fk.lower() in ("upgrade", "upgrade_or_worker", "upgradeorworker"):
            s_cnt = int(fv[1]) if isinstance(fv, (tuple, list)) else int(fv.get("searched", fv.get("searches", 0)))
            upg_searched_force += s_cnt
    assert upg_searched_force >= 8, (
        f"U-F5-3 FAIL: force_expand_all_upgrades=True searched only {upg_searched_force} upgrade frames! by_frame={bf_force}"
    )
    print(f"[U-F5-3 pass3 force_expand_all_upgrades PASS] upg_searched={upg_searched_force} ({dt_p3}s)", flush=True)

    # 3) frame_scope=4 (`UpgradeOnly`, num_worlds=endgame_worlds=32, upgrade_prior_weight=0.0):
    #    MUST search ONLY Upgrade/UpgradeOrWorker — exact 0 opening (ActionDraft/SetupKeep) & 0 non-upgrade searches!
    t_p4 = time.perf_counter()
    spec_uonly = dict(LIGHT_TITAN_FREE5_BASE)
    spec_uonly.update({
        "frame_scope": 4,
        "force_expand_all_upgrades": True,
        "upgrade_prior_weight": 0.0,
        "num_worlds": 32,
        "endgame_worlds": 32,
        "opening_worlds": 32,
        "horizon_turns": 6,
        "opening_horizon_turns": 6,
        "endgame_horizon_turns": 12,
        "max_rollout_steps": 80,
        "expand_turn_macros": 0,
        "opp_reply_cands": 0,
        "me_next_cands": 0,
        "halving_first_worlds": 0,
        "verify_extra_worlds": 0,
        "verify_stage3_worlds": 0,
    })
    res_uonly = rmb.run_macro_h2h(
        "UF5_3_FrameScope4_UpgradeOnly",
        model,
        kind,
        model,
        kind,
        device,
        spec_a=spec_uonly,
        spec_b=spec_greedy,
        n_deals=2,
        seed_base=20345201,
        num_threads=threads,
        max_batch_size=2048,
        a_obs_value=False,
        b_obs_value=False,
        map_pool=list(PILOT_4_MAPS),
        use_bf16=is_cuda,
    )
    dt_p4 = round(time.perf_counter() - t_p4, 2)
    assert int(res_uonly.get("failed", 0)) == 0 and int(res_uonly.get("truncated", 0)) == 0
    tel_uo = res_uonly.get("telemetry") or {}
    bf_uo = tel_uo.get("by_frame_a") or {}
    upg_s_uo = 0
    non_upg_s_uo = 0
    non_upg_leaks: dict[str, int] = {}
    for fk, fv in bf_uo.items():
        s_cnt = int(fv[1]) if isinstance(fv, (tuple, list)) else int(fv.get("searched", fv.get("searches", 0)))
        if fk.lower() in ("upgrade", "upgrade_or_worker", "upgradeorworker"):
            upg_s_uo += s_cnt
        else:
            non_upg_s_uo += s_cnt
            if s_cnt > 0:
                non_upg_leaks[fk] = s_cnt
    assert upg_s_uo >= 8, f"U-F5-3 FAIL: frame_scope=4 searched only {upg_s_uo} upgrade frames! by_frame={bf_uo}"
    assert non_upg_s_uo == 0, (
        f"U-F5-3 FAIL: frame_scope=4 is_open/is_eg guard LEAKED non-upgrade searches: {non_upg_leaks}!"
    )
    print(f"[U-F5-3 pass4 frame_scope=4 K=32 PASS] upg_searched={upg_s_uo} non_upg=0 ({dt_p4}s)", flush=True)

    # Check MacroH2HRunner telemetry + audit expose unified Free5 fields (#161/#162)
    assert "upgrade_switch_counts" in (res_force.get("telemetry") or {}), "U-F5-3 FAIL: missing upgrade_switch_counts!"
    assert "first_upg_counts_a" in res_uonly, "U-F5-3 FAIL: run_macro_bench missing first_upg_counts_a!"
    aud_m = res_uonly.get("audit") or {}
    for req_ak in ("sub_drop_rates", "first_upg_rates", "bu_sp_rate", "upg_le3_rate"):
        assert req_ak in aud_m, f"U-F5-3 FAIL: MacroH2HRunner audit missing {req_ak}: {list(aud_m.keys())}"

    payload = {
        "status": "PASS",
        "arknova_rs_file": so_path,
        "default_off_bit_exact_fp32": True,
        "force_expand_upg_searched": upg_searched_force,
        "frame_scope4_upg_searched": upg_s_uo,
        "frame_scope4_non_upg_searched": non_upg_s_uo,
        "upgrade_switch_counts": (res_force.get("telemetry") or {}).get("upgrade_switch_counts"),
        "first_upg_counts_a": res_uonly.get("first_upg_counts_a"),
        "macro_audit_free5_keys": ["sub_drop_rates", "first_upg_rates", "bu_sp_rate", "upg_le3_rate"],
        "pass_elapsed_s": {"p12_default_off_fp32": dt_p12, "p3_force_expand": dt_p3, "p4_frame_scope4_k32": dt_p4},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("[GATE U-F5-3 ALL PASS]", payload, flush=True)


# ---------------------------------------------------------------------------
# Parent Coordinator (NEVER Imports arknova_rs Before Build!)
# ---------------------------------------------------------------------------


def gate_build_and_rust_tests(
    rs_root: Path,
    oracle_root: Path,
    out_dir: Path,
    *,
    threads: int,
    shared_a100: bool,
) -> dict[str, Any]:
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=threads, shared_a100=shared_a100)
    report: dict[str, Any] = {}

    test_out = _run_cmd(
        ["cargo", "test", "--workspace", "--", "--nocapture"],
        desc="U-F5-1 cargo test --workspace",
        env=env,
        cwd=rs_root,
    )
    passed = [ln.strip() for ln in test_out.splitlines() if ln.strip().startswith("test ") and ln.strip().endswith("... ok")]
    required_free5_rust = (
        "free5_curriculum_sampling_bootstrap_overflow_and_anneal",
        "free5_first_upg_taken_and_audit_curriculum_fields",
        "free5_force_expand_all_upgrades_bypasses_gates_and_prior_zero",
        "free5_upgrade_only_scope4_and_exit_collector_zero_leak",
    )
    missing_rust = [t for t in required_free5_rust if not any(t in ln for ln in passed)]
    assert not missing_rust, f"U-F5-1 FAIL: missing required M4-Free5 Rust unit tests in cargo test output: {missing_rust}"
    free5_tests = [
        ln
        for ln in passed
        if any(k in ln.lower() for k in ("curriculum", "first_upg", "force_expand", "upgrade_only", "frame_scope", "free5"))
    ]
    report["cargo_test_passed_count"] = len(passed)
    report["free5_rust_tests_seen"] = free5_tests

    _run_cmd(
        ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        desc="U-F5-1 cargo clippy --workspace --all-targets -- -D warnings",
        env=env,
        cwd=rs_root,
    )
    report["cargo_clippy"] = "PASS (0 warnings)"

    wheels_dir = out_dir / "wheels"
    if wheels_dir.exists():
        shutil.rmtree(wheels_dir)
    wheels_dir.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [
            "maturin",
            "build",
            "--release",
            "--manifest-path",
            str(rs_root / "crates" / "arknova-py" / "Cargo.toml"),
            "--out",
            str(wheels_dir),
        ],
        desc="U-F5-1 maturin build --release",
        env=env,
        cwd=rs_root,
    )
    whls = sorted(wheels_dir.glob("arknova_rs-*.whl"), key=lambda p: p.stat().st_mtime)
    assert whls, f"No arknova_rs wheel built under {wheels_dir}"
    whl = whls[-1]

    pylibs_root = rs_root / "pylibs"
    if pylibs_root.exists():
        shutil.rmtree(pylibs_root)
    pylibs_root.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pylibs_root), str(whl)],
        desc="U-F5-1 isolated pip install --no-deps --target pylibs",
        env=env,
        cwd=rs_root,
    )
    report["wheel"] = whl.name
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M4-Free5 Unit Gate Suite (U-F5-1 / U-F5-2 / U-F5-3, <3 min A100/L4).")
    ap.add_argument("--ckpt", type=str, default="/ema_3000M.pt", help="Read-only base M4 3B checkpoint")
    ap.add_argument("--rs-root", type=str, default=str(_default_rs_root()), help="Isolated arknova-rs workspace root")
    ap.add_argument("--oracle-root", type=str, default=str(_default_oracle_root()), help="Read-only Frozen Python Oracle root")
    ap.add_argument("--out-dir", type=str, default="/content/research_opt_runs/verify_free5")
    ap.add_argument("--threads", type=int, default=6, help="<=6 on --shared-a100; 8 on exclusive L4")
    ap.add_argument("--shared-a100", action="store_true", default=False, help="Enforce <=6 threads & <=28 GiB VRAM")
    ap.add_argument("--upg-rows", type=int, default=2000, help="Target Upgrade/UoW row checks in U-F5-2")
    ap.add_argument("--skip-build", action="store_true", default=False, help="Skip cargo test/clippy/maturin build")
    ap.add_argument("--skip-parity", action="store_true", default=False, help="Skip 90+10 Frozen Oracle parity")
    ap.add_argument("--gates", type=str, default="uf5_1,uf5_2,uf5_3", help="Comma-separated gates: uf5_1,uf5_2,uf5_3")
    # Internal isolated child entrypoints
    ap.add_argument("--_internal-uf5-1a", action="store_true", default=False)
    ap.add_argument("--_internal-uf5-1b", action="store_true", default=False)
    ap.add_argument("--_internal-uf5-2", action="store_true", default=False)
    ap.add_argument("--_internal-uf5-3", action="store_true", default=False)
    ap.add_argument("--_internal-out", type=str, default="")
    args = ap.parse_args()

    rs_root = Path(args.rs_root).resolve()
    oracle_root = Path(args.oracle_root).resolve()

    if args._internal_uf5_1a:
        _run_uf5_1a_parity_child(rs_root, oracle_root, args.threads, Path(args._internal_out))
        return
    if args._internal_uf5_1b:
        _run_uf5_1b_env_child(rs_root, oracle_root, args.ckpt, args.threads, Path(args._internal_out))
        return
    if args._internal_uf5_2:
        _run_uf5_2_model_child(rs_root, oracle_root, args.ckpt, args.threads, args.upg_rows, Path(args._internal_out))
        return
    if args._internal_uf5_3:
        _run_uf5_3_search_child(rs_root, oracle_root, args.ckpt, args.threads, Path(args._internal_out))
        return

    if args.shared_a100 and args.threads > 6:
        raise RuntimeError(f"Guardrail violation: --shared-a100 requires --threads <= 6 (got {args.threads})!")
    if rs_root.name in ("arknova-rs", "arknova_work"):
        raise RuntimeError(f"SAFETY REFUSAL: refusing to run build/unit tests inside protected root {rs_root}!")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gates = {g.strip().lower() for g in args.gates.split(",") if g.strip()}
    env = _build_env(rs_root=rs_root, oracle_root=oracle_root, threads=args.threads, shared_a100=args.shared_a100)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "rs_root": str(rs_root),
        "oracle_root": str(oracle_root),
        "ckpt": args.ckpt,
        "threads": args.threads,
        "shared_a100": args.shared_a100,
        "gates_requested": sorted(gates),
        "pre_nvidia_smi": _nvidia_smi(),
    }

    if "uf5_1" in gates:
        print("\n================ GATE U-F5-1: RUST BUILD/CLIPPY/ORACLE/CURRICULUM/AUDIT ================", flush=True)
        u1: dict[str, Any] = {}
        if not args.skip_build:
            u1["build_and_rust_tests"] = gate_build_and_rust_tests(
                rs_root, oracle_root, out_dir, threads=args.threads, shared_a100=args.shared_a100
            )
        if not args.skip_parity:
            p_json = out_dir / "gate_uf5_1a_parity.json"
            _run_cmd(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_internal-uf5-1a",
                    "--rs-root", str(rs_root),
                    "--oracle-root", str(oracle_root),
                    "--threads", str(args.threads),
                    "--_internal-out", str(p_json),
                ],
                desc="U-F5-1a 90+10 Frozen Oracle Parity (max_obs_diff == 0.0)",
                env=env,
                cwd=rs_root,
            )
            u1["oracle_parity"] = json.loads(p_json.read_text(encoding="utf-8"))

        e_json = out_dir / "gate_uf5_1b_env.json"
        _run_cmd(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_internal-uf5-1b",
                "--rs-root", str(rs_root),
                "--oracle-root", str(oracle_root),
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--_internal-out", str(e_json),
            ],
            desc="U-F5-1b PpoVecEnv Curriculum / Reset / BootstrapMeta & AuditSeatStats.first_upg_taken",
            env=env,
            cwd=rs_root,
        )
        u1["env_curriculum_audit"] = json.loads(e_json.read_text(encoding="utf-8"))
        summary["gate_uf5_1"] = u1

    if "uf5_2" in gates:
        print("\n================ GATE U-F5-2: DUAL-ROW MASKS / CURR_FILM / W3 SAFE KL ================", flush=True)
        m_json = out_dir / "gate_uf5_2_model.json"
        _run_cmd(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_internal-uf5-2",
                "--rs-root", str(rs_root),
                "--oracle-root", str(oracle_root),
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--upg-rows", str(args.upg_rows),
                "--_internal-out", str(m_json),
            ],
            desc="U-F5-2 Dual-Side Per-Row Drop-1/First-Upg Masks + curr_film_{val,obs} + W3 Safe KL",
            env=env,
            cwd=rs_root,
        )
        summary["gate_uf5_2"] = json.loads(m_json.read_text(encoding="utf-8"))

    if "uf5_3" in gates:
        print("\n================ GATE U-F5-3: MACROSEARCH FORCE-EXPAND & FRAME_SCOPE=4 ================", flush=True)
        s_json = out_dir / "gate_uf5_3_search.json"
        _run_cmd(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_internal-uf5-3",
                "--rs-root", str(rs_root),
                "--oracle-root", str(oracle_root),
                "--ckpt", args.ckpt,
                "--threads", str(args.threads),
                "--_internal-out", str(s_json),
            ],
            desc="U-F5-3 MacroSearch force_expand_all_upgrades & frame_scope=4 (UpgradeOnly)",
            env=env,
            cwd=rs_root,
        )
        summary["gate_uf5_3"] = json.loads(s_json.read_text(encoding="utf-8"))

    summary["post_nvidia_smi"] = _nvidia_smi()
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["overall_status"] = "PASS"
    out_summary = out_dir / "verify_free5_unit_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[VERIFY M4-FREE5 UNIT ALL PASS] saved {out_summary} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
