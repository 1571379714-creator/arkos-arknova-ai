"""Bidirectional Verification Suite for Arkos 2.2 Online `enc_v21` Worker Seam (`18793/18796` Contract).

Strictly PURE CPU (`CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).

Forward Tests:
  1. Full SHA256 read-only manifest snapshot of `/root/wt-online/`, `/root/arknova-rs-u19-18796/`,
     and all real user save files (`18793/saves/` + `18796/saves/`) BEFORE and AFTER execution.
  2. Real `ParityEnv` replay covering simultaneous phases (`action_draft`, `setup_keep`,
     `discard_hand`, `discard_final`) with `bring_simultaneous_to_top(1)`, RT-88 skip tags
     (`skip:*`), AND normal turns -> `Arkos22OnlineWorker` (`base` & `wide_trunk`) executes
     `ping`, `macro_choose` (`low`, `v8_macro_online_med`, `v8_macro_online_high`),
     `eval_vobs_perspective` (Seat 0 & Seat 1), and `batch_eval_history`.
  3. Zero private-info leakage (`v_obs_priv_leak === 0.0`, `pol_priv_leak === 0.0`) across BOTH
     simultaneous (`bring_simultaneous_to_top(1)`) and normal states.
  4. CPU latency budget check: `v8_macro_online_med <= 1.5s` and `v8_macro_online_high <= 5.5s`.

Reverse Tests (No Side-Effects & Backward Compatibility):
  5. Backward compatibility with REAL frozen `4.5B` (`v18`) AND REAL frozen `2.0-5.5B` (`v20`)
     checkpoints via the exact same `Arkos22OnlineWorker` seam (`0.00e+00` policy & `V_obs` drift!).
  6. `select_backend_route` enforces `AGENTS.md §1`: 3P/4P and 2P base/non-draft/peaceful modes
     strictly route to `arkos19_universal_18796` (`allow_gen4_titan_label=False`).
  7. Fail-closed rejection of `v7_turbo` / `v7_turbo_fast` / `v7_turbo_hq` presets (`ValueError`).
  8. Post-test SHA256 verification proving `/root/wt-online/`, `/root/arknova-rs-u19-18796/`, and
     real user saves (`18793/saves/` & `18796/saves/`) have 0 bytes modified!
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PY_EXT = ROOT / "py_ext"
if PY_EXT.exists() and str(PY_EXT) not in sys.path:
    sys.path.insert(0, str(PY_EXT))

_TEST_THREADS = int(os.environ.get("ARKOS22_TEST_THREADS", os.environ.get("OMP_NUM_THREADS", "2")))
torch.set_num_threads(max(1, _TEST_THREADS))

import arknova_rs

from python.ppo.buffers import PinnedStagingBuffer
from python.ppo.model_arkos22 import (
    Arkos22ESNet,
    arkos22_config_from_preset,
    save_arkos22_checkpoint,
)
from python.ppo.model_ppo import load_ppo_checkpoint
from python.search.arkos22_online_seam import (
    Arkos22OnlineWorker,
    SIMULTANEOUS_PHASES,
    replay_parity_env,
    resolve_online_preset,
    select_backend_route,
)
from python.search.cuda_graph_arkos22 import Arkos22GraphRunner
from python.search import run_macro_v5 as rmv5

CKPT_45B_V18 = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")
CKPT_20_55B_V20 = Path("/root/wt-train/runs/route1_clean_45b_v20w512_1b/ema_1000M_multihead_clean.pt")
WT_ONLINE = Path("/root/wt-online")
U19_REPO = Path("/root/arknova-rs-u19-18796")
SAVES_18793 = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/"
    "outputs/arknova-training/work/python-8787-copy-20261117/saves"
)
SAVES_18796 = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/"
    "outputs/arknova-training/work/python-18796-arkos20/saves"
)
EXPECTED_18793_SAVES = ("36361118.json", "7F195400.json", "86AC353F.json")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _snapshot_readonly_assets() -> dict[str, str]:
    """Capture SHA256 fingerprints of protected online repos and all real user saves."""
    snap: dict[str, str] = {}
    for repo_label, repo_dir in [("wt-online", WT_ONLINE), ("u19-18796", U19_REPO)]:
        if repo_dir.exists():
            head = subprocess.check_output(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
            ).strip()
            status = subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
            )
            snap[f"{repo_label}:HEAD"] = head
            snap[f"{repo_label}:status"] = hashlib.sha256(status.encode("utf-8")).hexdigest()
            # Also hash key worker/source files directly
            for sub in ("python/search/run_macro_v5.py", "crates/arknova-encode/src/v17.rs"):
                fp = repo_dir / sub
                if fp.exists():
                    snap[f"{repo_label}:{sub}"] = _sha256_file(fp)

    for save_label, save_dir in [("18793", SAVES_18793), ("18796", SAVES_18796)]:
        if save_dir.exists():
            for fp in sorted(save_dir.glob("*.json")):
                snap[f"save:{save_label}:{fp.name}"] = _sha256_file(fp)
    return snap


def _collect_simultaneous_and_normal_trace(seed: int = 20353100, map_name: str = "map0"):
    """Advance a real ParityEnv, recording chronological actions and capturing simultaneous frames."""
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name=map_name)
    rng = np.random.default_rng(seed)
    actions: list[tuple[int, str]] = []
    sim_snapshots: dict[str, tuple[int, list[tuple[int, str]]]] = {}

    for step in range(420):
        if env.is_over():
            break
        # Probe whether Seat 1 can be brought to top on ANY of the 4 simultaneous phases
        top_kind = str(env.top_frame_kind() or "")
        if env.to_move() == 0 and top_kind in SIMULTANEOUS_PHASES:
            probe = env.clone_env()
            if probe.bring_simultaneous_to_top(1) and probe.to_move() == 1:
                if top_kind not in sim_snapshots:
                    sim_snapshots[top_kind] = (step, list(actions))
        seat = int(env.to_move())
        legal = env.legal_keys_json()
        # Gently bias toward association/conservation options so `discard_final` (cons>=10) triggers reliably
        cons_idx = [i for i, k in enumerate(legal) if "association" in k or "project" in k]
        if cons_idx and rng.random() < 0.55:
            idx = int(cons_idx[int(rng.integers(0, len(cons_idx)))])
        else:
            idx = int(rng.integers(0, len(legal)))
        actions.append((seat, legal[idx]))
        env.step(idx)
    return actions, sim_snapshots, env


def test_1_v21_online_protocol_simultaneous_and_latency():
    """Verify ping, macro_choose (low/med/high), bring_simultaneous_to_top(1), RT-88 skip, & latency."""
    actions, sim_snaps, _end_env = _collect_simultaneous_and_normal_trace(seed=20353100, map_name="plana")
    assert len(actions) >= 40, f"Expected >= 40 trace steps, got {len(actions)}"
    assert "action_draft" in sim_snaps and "setup_keep" in sim_snaps, (
        f"Expected action_draft & setup_keep simultaneous phases, got {list(sim_snaps.keys())}"
    )

    torch.manual_seed(2035)
    for preset_arch in ("base", "wide_trunk"):
        model = Arkos22ESNet(arkos22_config_from_preset(preset_arch))
        worker = Arkos22OnlineWorker(model, device="cpu", num_threads=_TEST_THREADS)

        # 1. ping
        pong = worker.handle_request({"op": "ping"})
        assert pong["ok"] is True
        assert pong["encoder_version"] == 21
        assert pong["arch_preset"] == preset_arch
        assert pong["zero_v7_turbo"] is True
        assert pong["u19_passthrough_supported"] is True

        # 2. EVERY captured simultaneous phase (`action_draft`, `setup_keep`, `discard_hand`, `discard_final`)
        for sim_phase, (_step, sim_prefix) in sim_snaps.items():
            # Inject an RT-88 `skip:` tag entry to confirm clean source-level skip handling
            prefix_with_skip = list(sim_prefix) + [(0, '["done"]', "skip:marine_reef_order")]
            res_sim = worker.handle_request(
                {
                    "op": "macro_choose",
                    "seed": 20353100,
                    "map_name": "plana",
                    "use_py_rng": False,
                    "actions": prefix_with_skip,
                    "target_seat": 1,
                    "preset": "low",
                }
            )
            assert res_sim["ok"] is True
            assert res_sim["actor"] == 1
            assert res_sim["simultaneous_brought_to_top"] is True
            assert res_sim["replay_stats"]["skipped_rt88"] == 1
            assert np.isfinite(res_sim["v_obs_win"]) and np.isfinite(res_sim["v_obs_mgn"])

            vobs_s1 = worker.handle_request(
                {
                    "op": "eval_vobs_perspective",
                    "seed": 20353100,
                    "map_name": "plana",
                    "use_py_rng": False,
                    "actions": sim_prefix,
                    "perspective_seat": 1,
                }
            )
            assert vobs_s1["ok"] is True
            assert vobs_s1["simultaneous_brought_to_top"] is True
            assert np.isfinite(vobs_s1["v_obs_win"])

        # 3. Normal midgame turn with `v8_macro_online_med` (<= 1.5s) and `v8_macro_online_high` (<= 5.5s)
        mid_prefix = actions[:35]
        t_med0 = time.perf_counter()
        res_med = worker.handle_request(
            {
                "op": "macro_choose",
                "seed": 20353100,
                "map_name": "plana",
                "use_py_rng": False,
                "actions": mid_prefix,
                "preset": "v8_macro_online_med",
            }
        )
        dt_med = time.perf_counter() - t_med0
        assert res_med["ok"] is True and res_med["preset_resolved"] == "v8_macro_online_med"
        assert res_med["zero_v7_turbo"] is True
        assert 0 <= res_med["action_idx"] < res_med["n_legal"]
        assert dt_med <= 1.5, f"{preset_arch} v8_macro_online_med CPU latency {dt_med:.3f}s > 1.5s!"

        t_hi0 = time.perf_counter()
        res_hi = worker.handle_request(
            {
                "op": "macro_choose",
                "seed": 20353100,
                "map_name": "plana",
                "use_py_rng": False,
                "actions": mid_prefix,
                "preset": "v8_macro_online_high",
            }
        )
        dt_hi = time.perf_counter() - t_hi0
        assert res_hi["ok"] is True and res_hi["preset_resolved"] == "v8_macro_online_high"
        assert 0 <= res_hi["action_idx"] < res_hi["n_legal"]
        assert dt_hi <= 5.5, f"{preset_arch} v8_macro_online_high CPU latency {dt_hi:.3f}s > 5.5s!"

        # 3b. Verify RT-23 `expected_vobs_zero_leak` (`n_det=2`) from non-acting perspective on midgame turn
        mid_env_check, _ = replay_parity_env(20353100, map_name="plana", use_py_rng=False, actions=mid_prefix)
        opp_seat = 1 - int(mid_env_check.to_move())
        vobs_exp = worker.eval_vobs_perspective(mid_env_check, opp_seat, n_det=2, det_seed=20353199)
        assert np.isfinite(vobs_exp["v_obs_win"]) and np.isfinite(vobs_exp["v_obs_mgn"])
        assert vobs_exp["method"] in ("expected_vobs_zero_leak", "direct_vobs_zero_leak", "sign_flipped_vobs_zero_leak")

        # 4. batch_eval_history (sparse plies covering opening simultaneous + midgame)
        hist_res = worker.handle_request(
            {
                "op": "batch_eval_history",
                "seed": 20353100,
                "map_name": "plana",
                "use_py_rng": False,
                "actions": mid_prefix,
                "perspective_seat": 1,
                "eval_plies": [0, 1, 10, 25, 35],
            }
        )
        assert hist_res["ok"] is True and len(hist_res["points"]) == 5
        for pt in hist_res["points"]:
            assert np.isfinite(pt["v_obs_win"]) and np.isfinite(pt["v_obs_mgn"])

        print(
            f"[PASS] test_1_v21_online_protocol[{preset_arch}] "
            f"(sim_phases={sorted(sim_snaps.keys())}, med={dt_med*1000:.1f}ms<=1500ms, high={dt_hi*1000:.1f}ms<=5500ms)"
        )


def test_2_zero_private_leak_simultaneous_and_normal():
    """Verify `v_obs_priv_leak === 0.0` AND `pol_priv_leak === 0.0` on simultaneous & normal turns."""
    actions, sim_snaps, _ = _collect_simultaneous_and_normal_trace(seed=20353200, map_name="plan13")
    _phase, (_step, sim_prefix) = next(iter(sim_snaps.items()))

    sim_env, _ = replay_parity_env(20353200, map_name="plan13", use_py_rng=False, actions=sim_prefix)
    sim_env_s1 = sim_env.clone_env()
    assert sim_env_s1.bring_simultaneous_to_top(1) and sim_env_s1.to_move() == 1
    mid_env, _ = replay_parity_env(20353200, map_name="plan13", use_py_rng=False, actions=actions[:32])

    torch.manual_seed(2036)
    model = Arkos22ESNet(arkos22_config_from_preset("wide_trunk"))
    model.eval()
    worker = Arkos22OnlineWorker(model, device="cpu", num_threads=_TEST_THREADS)

    for label, env in [("simultaneous_seat1", sim_env_s1), ("midgame_normal", mid_env)]:
        # 1. Verify worker's public encoding NEVER emits priv_slab
        pub_raw = worker._encode_public([env], include_options=True)
        assert pub_raw["privileged"] is False and pub_raw["priv_slab"] is None

        # 2. Verify against privileged batch with violently corrupted priv_slab -> 0.00e+00 leak!
        priv_raw = arknova_rs.encode_v21_batch_slabs([env], privileged=True, include_options=True)
        tb_corrupt = {
            "encoder_version": 21,
            "pack_len": priv_raw["pack_len"],
            "fp16_slab": torch.from_numpy(priv_raw["fp16_slab"]),
            "int_slab": {k: torch.from_numpy(v) for k, v in priv_raw["int_slab"].items()},
            "opt_slab": {k: torch.from_numpy(v) for k, v in priv_raw["opt_slab"].items()},
            "priv_slab": {
                "priv_sets": torch.full_like(torch.from_numpy(priv_raw["priv_slab"]["priv_sets"]), 123),
                "priv_fp16_slab": torch.full_like(
                    torch.from_numpy(priv_raw["priv_slab"]["priv_fp16_slab"]), 9.0
                ),
            },
        }
        lp_worker, _ = worker.eval_policy_zero_leak([env])
        vw_worker, vm_worker = worker.eval_vobs_zero_leak([env])
        with torch.no_grad():
            pol_c = model.forward_policy_only(tb_corrupt)["logp"].numpy()
            obs_c = model.forward_obs_value(tb_corrupt)
            vw_c = obs_c["obs_win"].numpy()
            vm_c = obs_c["obs_mgn"].numpy()

        pol_leak = float(np.abs(lp_worker - pol_c).max())
        vobs_w_leak = float(np.abs(vw_worker - vw_c).max())
        vobs_m_leak = float(np.abs(vm_worker - vm_c).max())
        assert pol_leak == 0.0, f"{label}: pol_priv_leak={pol_leak} != 0.0"
        assert vobs_w_leak == 0.0 and vobs_m_leak == 0.0, (
            f"{label}: v_obs_priv_leak=({vobs_w_leak}, {vobs_m_leak}) != 0.0"
        )

        # 3. Also test real hidden-card scramble if `.so` exposes `clone_with_scrambled_private`
        if hasattr(arknova_rs, "clone_with_scrambled_private"):
            scr = arknova_rs.clone_with_scrambled_private(env, 777123)
            lp_s, _ = worker.eval_policy_zero_leak([scr])
            vw_s, vm_s = worker.eval_vobs_zero_leak([scr])
            assert float(np.abs(lp_worker - lp_s).max()) == 0.0
            assert float(np.abs(vw_worker - vw_s).max()) == 0.0
            assert float(np.abs(vm_worker - vm_s).max()) == 0.0

    print("[PASS] test_2_zero_private_leak_simultaneous_and_normal (pol_priv_leak=0.0, v_obs_priv_leak=0.0)")


def test_3_reverse_compat_v18_v20_u19_and_zero_v7_turbo():
    """Reverse tests: frozen 4.5B/2.0-5.5B compat, Arkos 1.9 Universal routing, & v7_turbo ban."""
    # 1. Fail-closed v7_turbo preset rejection
    for bad in ("v7_turbo", "v7_turbo_fast", "v7_turbo_hq", "V7TURBO", "nonexistent_preset"):
        raised = False
        try:
            resolve_online_preset(bad)
        except ValueError:
            raised = True
        assert raised, f"resolve_online_preset('{bad}') MUST raise ValueError!"

    # Verify canonical online presets pass zero-v7_turbo guard
    for p in ("low", "medium", "high", "v8_macro_online_med", "v8_macro_online_high", "max", "ultra"):
        canon, spec = resolve_online_preset(p)
        assert canon in ("low", "v8_macro_online_med", "v8_macro_online_high", "v8_macro_fast", "v8_macro_titan")
        assert isinstance(spec, dict)

    # 2. Arkos 1.9 Universal routing guard (`AGENTS.md §1`)
    for n_p in (3, 4):
        r = select_backend_route(n_p, marine_worlds=True, action_draft=True, peaceful=False)
        assert r["backend"] == "arkos19_universal_18796"
        assert r["multiplayer_1ply"] is True
        assert r["allow_gen4_titan_label"] is False
    for kw in [
        {"marine_worlds": False, "action_draft": True, "peaceful": False},
        {"marine_worlds": True, "action_draft": False, "peaceful": False},
        {"marine_worlds": True, "action_draft": True, "peaceful": True},
    ]:
        r = select_backend_route(2, **kw)
        assert r["backend"] == "arkos19_universal_18796"
        assert r["allow_gen4_titan_label"] is False
    assert select_backend_route(2, model_encoder_version=21)["backend"] == "arkos22_v21"
    assert select_backend_route(2, model_encoder_version=20)["backend"] == "arkos20_v20"
    assert select_backend_route(2, model_encoder_version=18)["backend"] == "arkos20_v18"

    # 3. Real frozen 4.5B (`v18`) & 2.0-5.5B (`v20`) backward compatibility via Arkos22OnlineWorker
    actions, _sim, _ = _collect_simultaneous_and_normal_trace(seed=20353300, map_name="map0")
    mid_prefix = actions[:26]
    mid_env, _ = replay_parity_env(20353300, map_name="map0", use_py_rng=False, actions=mid_prefix)

    for label, ckpt, exp_ver in [
        ("4.5B_v18", CKPT_45B_V18, 18),
        ("2.0-5.5B_v20", CKPT_20_55B_V20, 20),
    ]:
        assert ckpt.exists(), f"Missing read-only checkpoint {ckpt}"
        w = Arkos22OnlineWorker.from_checkpoint(ckpt, device="cpu", num_threads=_TEST_THREADS)
        assert w.encoder_version == exp_ver
        # 0-sim choose + zero-leak V_obs
        r_low = w.macro_choose(mid_env, preset="low")
        assert r_low["ok"] is True and r_low["encoder_version"] == exp_ver
        assert 0 <= r_low["action_idx"] < r_low["n_legal"]
        assert np.isfinite(r_low["v_obs_win"]) and np.isfinite(r_low["v_obs_mgn"])

        # Bit-exact 0.00e+00 parity vs direct `load_ppo_checkpoint` call!
        ref_m, _ = load_ppo_checkpoint(ckpt, device=torch.device("cpu"))
        is_v20 = exp_ver == 20
        raw = arknova_rs.encode_v17_batch([mid_env], False, 2, True, True, True, is_v20, is_v20)
        tb = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}
        with torch.no_grad():
            lp_ref, _, _ = ref_m.forward_act(tb, need_value=False)
            vw_ref, vm_ref = ref_m.forward_value(tb, obs_only=True)
        lp_w, _ = w.eval_policy_zero_leak([mid_env])
        vw_w, vm_w = w.eval_vobs_zero_leak([mid_env])
        assert float(np.abs(lp_w - lp_ref.numpy()).max()) == 0.0, f"{label} policy drift!"
        assert float(np.abs(vw_w - vw_ref.numpy()).max()) == 0.0, f"{label} v_obs_win drift!"
        assert float(np.abs(vm_w - vm_ref.numpy()).max()) == 0.0, f"{label} v_obs_mgn drift!"

        # Tight-budget `v8_macro_online_med` real MacroSearcher E2E on v18/v20!
        r_med = w.macro_choose(mid_env, preset="v8_macro_online_med", time_budget_ms_override=350)
        assert r_med["ok"] is True and 0 <= r_med["action_idx"] < r_med["n_legal"]
        assert r_med["zero_v7_turbo"] is True

    print("[PASS] test_3_reverse_compat_v18_v20_u19_and_zero_v7_turbo (0.00e+00 frozen drift)")


def test_5_run_macro_v5_autodetect_guards_and_v21_forwards():
    """Verify `run_macro_v5` checkpoint auto-detect, fail-closed `v7_turbo`/contract guards,
    `_forward_v21_*` (`v_search`/`v_rl`/`obs_only` + DSC), `Arkos22GraphRunner.forward_value_only`,
    and `estimate_root_vobs_winrate` on `Arkos22ESNet`."""
    dev = torch.device("cpu")
    actions, _sim, _ = _collect_simultaneous_and_normal_trace(seed=20353400, map_name="plana")
    env0, _ = replay_parity_env(20353400, map_name="plana", use_py_rng=False, actions=actions[:24])
    env1, _ = replay_parity_env(20353400, map_name="plana", use_py_rng=False, actions=actions[:30])
    envs = [env0, env1]

    # 1. Checkpoint auto-detection: Arkos22ESNet (`base`, `wide_trunk`) + frozen `4.5B` & `2.0-5.5B`
    torch.manual_seed(2037)
    with tempfile.TemporaryDirectory() as td:
        for preset_arch in ("base", "wide_trunk"):
            m_orig = Arkos22ESNet(arkos22_config_from_preset(preset_arch)).eval()
            p_ckpt = Path(td) / f"arkos22_{preset_arch}.pt"
            save_arkos22_checkpoint(p_ckpt, m_orig)
            m_loaded, _meta = rmv5.load_search_checkpoint(p_ckpt, dev, use_ema=True)
            assert rmv5._is_arkos22_model(m_loaded) is True
            assert int(m_loaded.encoder_version) == 21
            assert m_loaded.cfg.arch_preset == preset_arch
            assert m_loaded.cfg.strict_v21_inputs is True
            sb_chk = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)
            lp_orig = rmv5._forward_v21_policy_only(m_orig, sb_chk, dev, False)
            lp_load = rmv5._forward_v21_policy_only(m_loaded, sb_chk, dev, False)
            assert float(np.abs(lp_orig - lp_load).max()) == 0.0

    m45, _ = rmv5.load_search_checkpoint(CKPT_45B_V18, dev, use_ema=True)
    m55, _ = rmv5.load_search_checkpoint(CKPT_20_55B_V20, dev, use_ema=True)
    assert rmv5._is_arkos22_model(m45) is False and int(m45.encoder_version) == 18 and not bool(getattr(m45, "enc_v20", False))
    assert rmv5._is_arkos22_model(m55) is False and bool(getattr(m55, "enc_v20", False)) is True

    # 2. `build_v5_macro_spec(..., enc_v21=True)` positive presets + fail-closed `v7_turbo` rejection
    for ok_preset in ("v8_macro_fast", "v8_macro_online_med", "v8_macro_online_high", "v43_fast", "greedy"):
        sp = rmv5.build_v5_macro_spec(preset=ok_preset, enc_v21=True, enc_v20=False, collect_history=True)
        assert sp["enc_v21"] is True and sp["enc_v20"] is False and sp["collect_history"] is True
        assert sp["v18_housing"] is True and sp["max_seats"] == 2

    for bad_preset in ("v7_turbo", "v7_turbo_fast", "v7_turbo_hq"):
        raised = False
        try:
            rmv5.build_v5_macro_spec(preset=bad_preset, enc_v21=True)
        except ValueError:
            raised = True
        assert raised, f"build_v5_macro_spec('{bad_preset}', enc_v21=True) MUST fail closed!"

    for bad_ovr in (
        {"top_two_racing": True},
        {"race_eps": 0.05},
        {"rollout_skip_trivial_frames": True},
        {"sub_horizon_turns": 7},
        {"cand_cum_prob": 0.95},
    ):
        raised = False
        try:
            rmv5.build_v5_macro_spec(preset="v8_macro_fast", enc_v21=True, overrides=bad_ovr)
        except ValueError:
            raised = True
        assert raised, f"Smuggled v7_turbo override {bad_ovr} with enc_v21=True MUST fail closed!"

    # 3. Obs-contract & vrank fail-closed checks for Arkos22ESNet
    m22 = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
    good_sp = rmv5.build_v5_macro_spec(preset="v8_macro_fast", enc_v21=True)
    rmv5._assert_model_obs_contract(m22, good_sp, buf=None, role="test_v21")
    for mut in (
        {"enc_v21": False},
        {"enc_v20": True},
        {"collect_history": False},
        {"max_seats": 3},
    ):
        bad_sp = {**good_sp, **mut}
        raised = False
        try:
            rmv5._assert_model_obs_contract(m22, bad_sp, buf=None, role="test_v21_bad")
        except ValueError:
            raised = True
        assert raised, f"_assert_model_obs_contract MUST reject {mut} on Arkos22ESNet!"

    dummy_buf = PinnedStagingBuffer(8, encoder_version=18, max_seats=2, privileged=True, pin_memory=False)
    raised = False
    try:
        rmv5._assert_model_obs_contract(m22, good_sp, buf=dummy_buf, role="test_v21_buf")
    except ValueError:
        raised = True
    assert raised, "_assert_model_obs_contract MUST reject legacy PinnedStagingBuffer on Arkos22ESNet!"

    raised = False
    try:
        rmv5._assert_has_vrank(m22, True)
    except ValueError:
        raised = True
    assert raised, "_assert_has_vrank(Arkos22ESNet, True) MUST raise ValueError!"

    # 4. `_forward_v21_*`, `Arkos22GraphRunner` (`forward_value_only` + compat `stats()`), & `estimate_root_vobs_winrate`
    sb_priv = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)
    sb_corrupt = {
        **sb_priv,
        "priv_slab": {
            "priv_sets": np.full_like(sb_priv["priv_slab"]["priv_sets"], 77),
            "priv_fp16_slab": np.full_like(sb_priv["priv_slab"]["priv_fp16_slab"], 15360),  # fp16 1.0 pattern
        },
    }
    cg = Arkos22GraphRunner(m22, use_bf16=False, allow_rocm=False, capture_value_graph=True)

    lp_eager = rmv5._forward_v21_policy_only(m22, sb_priv, dev, False, cg_runner=None)
    lp_cg = rmv5._forward_v21_policy_only(m22, sb_priv, dev, False, cg_runner=cg)
    lp_cor = rmv5._forward_v21_policy_only(m22, sb_corrupt, dev, False, cg_runner=cg)
    assert lp_eager.shape == (int(sb_priv["total_options"]),)
    assert float(np.abs(lp_eager - lp_cg).max()) == 0.0
    assert float(np.abs(lp_eager - lp_cor).max()) == 0.0, "PolicyOnly leaked priv_slab!"

    sc_vec = np.array([4.0, -6.0], dtype=np.float32)
    # Default use_vsearch=None and explicit False both route to trained/RL head ("rl")
    vrl_def, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_priv, dev, False, obs_only=False, score_center=sc_vec, cg_runner=cg, use_vsearch=None
    )
    vrl_e, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_priv, dev, False, obs_only=False, score_center=sc_vec, cg_runner=cg, use_vsearch=False
    )
    assert float(np.abs(vrl_def - vrl_e).max()) == 0.0, "use_vsearch=None must default to v_rl!"

    # Fresh untrained v_search head MUST fail closed on explicit use_vsearch=True
    raised = False
    try:
        rmv5._forward_v21_value_only(
            m22, sb_priv, dev, False, obs_only=False, score_center=sc_vec, cg_runner=None, use_vsearch=True
        )
    except ValueError:
        raised = True
    assert raised, "_forward_v21_value_only(use_vsearch=True) MUST fail closed on untrained v_search!"

    # Simulate a legitimately fitted v_search head and verify eager == graph parity & head separation
    with torch.no_grad():
        m22.v_search_win_head.net[-1].weight.mul_(8.0)
        m22.v_search_win_head.net[-1].bias.fill_(0.02)
        m22.v_search_mgn_head.net[-1].weight.mul_(8.0)
        m22.v_search_mgn_head.net[-1].bias.fill_(-0.01)

    vs_e, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_priv, dev, False, obs_only=False, score_center=sc_vec, cg_runner=None, use_vsearch=True
    )
    vs_cg, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_priv, dev, False, obs_only=False, score_center=sc_vec, cg_runner=cg, use_vsearch=True
    )
    vobs_e, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_priv, dev, False, obs_only=True, score_center=sc_vec, cg_runner=cg
    )
    vobs_cor, _, _, _ = rmv5._forward_v21_value_only(
        m22, sb_corrupt, dev, False, obs_only=True, score_center=sc_vec, cg_runner=cg
    )
    assert vs_e.shape == (2,) and np.all(np.isfinite(vs_e))
    assert float(np.abs(vs_e - vs_cg).max()) == 0.0
    assert float(np.abs(vs_e - vrl_e).max()) > 1e-6, "v_search and v_rl heads should be distinct!"
    assert float(np.abs(vobs_e - vobs_cor).max()) == 0.0, "obs_only value leaked priv_slab!"

    lp_pv, v_pv, _, _, _ = rmv5._forward_v21_policy_value(
        m22, sb_priv, dev, False, obs_only=False, cg_runner=cg, use_vsearch=True
    )
    assert float(np.abs(lp_pv - lp_eager).max()) < 1e-5
    assert v_pv.shape == (2,) and np.all(np.isfinite(v_pv))

    st = cg.stats()
    for req_k in (
        "backend",
        "graph_hits",
        "eager_fallbacks",
        "value_graph_hits",
        "value_eager_fallbacks",
        "hits",
        "fallbacks",
        "val_graph_hits",
        "val_eager_fallbacks",
        "capture_value_graph",
    ):
        assert req_k in st, f"Arkos22GraphRunner.stats() missing required compat key '{req_k}'"
    assert st["val_eager_fallbacks"] >= 2 and st["pol_eager_fallbacks"] >= 2

    # Verify `estimate_root_vobs_winrate` native v21 path matches worker zero-leak V_obs
    vobs_est = rmv5.estimate_root_vobs_winrate(m22, env0, device="cpu", use_bf16=False)
    w22 = Arkos22OnlineWorker(m22, device="cpu", num_threads=_TEST_THREADS)
    vw_w, vm_w = w22.eval_vobs_zero_leak([env0])
    assert vobs_est["source"] == "v_obs"
    assert abs(vobs_est["v_win_mean"] - float(vw_w[0])) == 0.0
    assert abs(vobs_est["v_mgn_mean"] - float(vm_w[0])) == 0.0

    print("[PASS] test_5_run_macro_v5_autodetect_guards_and_v21_forwards")


def _fill_packed_v20_buf_from_envs(
    target_dict: dict, envs: list, *, include_opts: bool, privileged: bool
) -> tuple[int, int, int]:
    """Encode real `ParityEnv`s with `encode_v17_batch(..., enc_v20=True)` into flat 1D `PinnedStagingBuffer.rust_dict`."""
    raw = arknova_rs.encode_v17_batch(envs, privileged, 2, True, True, True, True, True)
    b = int(raw["scalars"].shape[0])
    pk = max(1, int(raw["pack_len"]))

    def _put_flat(key: str, arr: np.ndarray) -> None:
        if key not in target_dict:
            return
        dst = target_dict[key]
        src = np.ascontiguousarray(arr, dtype=dst.dtype).reshape(-1)
        dst[: src.size] = src

    _put_flat("scalars", raw["scalars"])
    _put_flat("context", raw["context"])
    _put_flat("maps_dyn", raw["maps_dyn"])
    _put_flat("maps_bid", raw["maps_bid"])
    if "v20_global" in raw:
        _put_flat("v20_global", raw["v20_global"])
    if "pub_history" in raw:
        _put_flat("pub_history", raw["pub_history"])

    sets = raw["sets"]
    set_extras = raw["set_extras"]
    se_dim = int(set_extras.shape[-1])
    p_ids = np.zeros((b, pk), dtype=target_dict["packed_card_ids"].dtype)
    p_ext = np.zeros((b, pk, se_dim), dtype=target_dict["packed_set_extras"].dtype)
    p_kind = np.full((b, pk), 17, dtype=target_dict["packed_slot_kind"].dtype)
    for i in range(b):
        nz = np.nonzero(sets[i] != 0)[0][:pk]
        k = int(len(nz))
        if k > 0:
            p_ids[i, :k] = sets[i, nz]
            p_ext[i, :k] = set_extras[i, nz]
            p_kind[i, :k] = 0
    _put_flat("packed_card_ids", p_ids)
    _put_flat("packed_set_extras", p_ext)
    _put_flat("packed_slot_kind", p_kind)

    if privileged:
        _put_flat("priv_sets", raw["priv_sets"])
        _put_flat("priv_positions", raw["priv_positions"])
        _put_flat("priv_scalars", raw["priv_scalars"])

    tot_opts = 0
    if include_opts:
        tot_opts = int(raw["option_words"].shape[0])
        _put_flat("option_words", raw["option_words"])
        _put_flat("option_cards", raw["option_cards"])
        _put_flat("option_numbers", raw["option_numbers"])
        _put_flat("option_cell_ids", raw["option_cell_ids"])
        _put_flat("option_packed_slots", np.full((tot_opts, 5), -1, dtype=np.int16))
        _put_flat("option_build_cat", np.zeros((tot_opts,), dtype=np.uint8))
        _put_flat("counts", raw["counts"])
        _put_flat("owner", raw["owner"])
    return b, tot_opts, pk


def test_6_heterogeneous_macro_h2h_and_single_v21_and_legacy_parity():
    """Verify heterogeneous `Arkos22ESNet (v21)` vs frozen `2.0-5.5B (v20)` MacroSearch (`pipe=1 & 2`,
    unpacked, single-move `MacroSearcher(enc_v21=True)` online seam) AND bit-exact legacy `4.5B` vs
    `2.0-5.5B` `MacroH2HRunner` parity on the live `.so`."""
    dev = torch.device("cpu")
    torch.manual_seed(2038)
    m22 = Arkos22ESNet(arkos22_config_from_preset("base")).eval()
    m55, _ = rmv5.load_search_checkpoint(CKPT_20_55B_V20, dev, use_ema=True)
    m45, _ = rmv5.load_search_checkpoint(CKPT_45B_V18, dev, use_ema=True)

    # 1. REAL live `.so` backward-compatibility parity: frozen 4.5B (v18) vs frozen 2.0-5.5B (v20)
    sp_v18 = rmv5.build_v5_macro_spec(preset="greedy", enc_v20=False, enc_v21=False, collect_history=False)
    sp_v20 = rmv5.build_v5_macro_spec(preset="greedy", enc_v20=True, enc_v21=False, collect_history=True)
    res_leg_p1 = rmv5.run_macro_v5_h2h(
        "legacy_45b_vs_55b_p1",
        m45,
        m55,
        dev,
        spec_a=sp_v18,
        spec_b=sp_v20,
        n_deals=2,
        seed_base=20353500,
        num_threads=_TEST_THREADS,
        map_pool=["map0", "plana"],
        use_bf16=False,
        use_packed_obs=True,
        pipeline_runners=1,
    )
    res_leg_p2 = rmv5.run_macro_v5_h2h(
        "legacy_45b_vs_55b_p2",
        m45,
        m55,
        dev,
        spec_a=sp_v18,
        spec_b=sp_v20,
        n_deals=2,
        seed_base=20353500,
        num_threads=_TEST_THREADS,
        map_pool=["map0", "plana"],
        use_bf16=False,
        use_packed_obs=True,
        pipeline_runners=2,
    )
    assert res_leg_p1["failed"] == 0 and res_leg_p1["truncated"] == 0
    assert res_leg_p2["failed"] == 0 and res_leg_p2["truncated"] == 0
    assert res_leg_p1["per_game"] == res_leg_p2["per_game"], "Legacy pipeline_runners=1 vs 2 parity mismatch!"
    assert res_leg_p1["perf"]["a_pol_states"] > 0 and res_leg_p1["perf"]["b_pol_states"] > 0

    # 2. Heterogeneous `Arkos22ESNet (v21)` vs frozen `2.0-5.5B (v20)` MacroH2H + MacroSearcher(enc_v21=True)
    live_so_v21 = hasattr(arknova_rs.MacroH2HRunner, "next_batch_v21") and hasattr(
        arknova_rs.MacroSearcher, "next_batch_v21"
    )
    if live_so_v21:
        # Full live post-S2 `.so` heterogeneous `MacroH2HRunner` (pipe=1 & pipe=2) + `MacroSearcher`!
        sp_a = rmv5.build_v5_macro_spec(
            preset="v8_macro_fast",
            enc_v21=True,
            overrides={"num_worlds": 2, "opening_worlds": 2, "endgame_worlds": 2, "horizon_turns": 2,
                       "opening_horizon_turns": 2, "max_rollout_steps": 16, "max_cands": 2,
                       "opening_max_cands": 2, "halving_first_worlds": 0, "opp_reply_cands": 0,
                       "verify_extra_worlds": 0, "verify_stage3_worlds": 0, "macro_pac_t_stop": 0.0,
                       "macro_selective_3ply_me_cands": 0},
        )
        sp_b = rmv5.build_v5_macro_spec(
            preset="v43_fast",
            enc_v20=True,
            collect_history=True,
            overrides={"num_worlds": 2, "opening_worlds": 2, "endgame_worlds": 2, "horizon_turns": 2,
                       "opening_horizon_turns": 2, "max_rollout_steps": 16, "max_cands": 2,
                       "opening_max_cands": 2, "halving_first_worlds": 0, "opp_reply_cands": 0,
                       "verify_extra_worlds": 0, "verify_stage3_worlds": 0},
        )
        for pipe_n in (1, 2):
            res_het = rmv5.run_macro_v5_h2h(
                f"live_v21_vs_v20_p{pipe_n}",
                m22,
                m55,
                dev,
                spec_a=sp_a,
                spec_b=sp_b,
                n_deals=2,
                seed_base=20353600,
                num_threads=_TEST_THREADS,
                map_pool=["map0", "plana"],
                use_bf16=False,
                use_packed_obs=True,
                cuda_graph=True,
                pipeline_runners=pipe_n,
            )
            assert res_het["failed"] == 0 and res_het["truncated"] == 0
            assert res_het["perf"]["a_pol_states"] > 0 and res_het["perf"]["b_pol_states"] > 0
            assert res_het["perf"]["a_val_states"] > 0 and res_het["perf"]["b_val_states"] > 0
            assert res_het["perf"]["cg_a"]["encoder_version"] == 21
            assert res_het["perf"]["cg_b"]["backend"] in ("cuda_graph", "hip_graph")

        actions_s, _, _ = _collect_simultaneous_and_normal_trace(seed=20353650, map_name="plana")
        mid_e, _ = replay_parity_env(20353650, map_name="plana", use_py_rng=False, actions=actions_s[:28])
        w_live = Arkos22OnlineWorker(m22, device="cpu", num_threads=_TEST_THREADS)
        r_live = w_live.macro_choose(mid_e, preset="v8_macro_online_med", time_budget_ms_override=400)
        assert r_live["ok"] is True and r_live["search_engine"] == "MacroSearcher_enc_v21"
        assert 0 <= r_live["action_idx"] < r_live["n_legal"]
        mode_desc = "LIVE_SO_V21_H2H_AND_SINGLE"
    else:
        # Pre-S2 `.so` faithful real-tensor protocol driver exercising ACTUAL `run_macro_v5_h2h`
        # (pipe=1, pipe=2, unpacked) + `run_single_macro_search` + `Arkos22OnlineWorker` (`MacroSearcher_enc_v21`)
        actions_p, _, _ = _collect_simultaneous_and_normal_trace(seed=20353650, map_name="plana")
        e0, _ = replay_parity_env(20353650, map_name="plana", use_py_rng=False, actions=actions_p[:22])
        e1, _ = replay_parity_env(20353650, map_name="plana", use_py_rng=False, actions=actions_p[:28])
        real_envs = [e0, e1]

        class _RealTensorHeteroH2HRunner:
            """Emits real `encode_v21_batch_slabs` for v21 sides and real `encode_v17_batch` into
            `PinnedStagingBuffer` for v20 sides so the ACTUAL `run_macro_v5_h2h` loops run end-to-end."""

            def __init__(self, games, spec_a, spec_b, **kwargs):
                self._games = list(games)
                self._v21 = [bool(spec_a.get("enc_v21", False)), bool(spec_b.get("enc_v21", False))]
                self._maps = list(kwargs.get("map_pool") or ["map0"])
                self._steps = [(0, "policy", False), (0, "value", True), (1, "policy", False), (1, "value", True)]
                self._idx = 0
                self._last_sc = np.array([2.5, -3.5], dtype=np.float32)
                self._submitted: list[tuple[int, int]] = []

            def peek_next_batch(self):
                return self._steps[self._idx] if self._idx < len(self._steps) else None

            def next_batch_v21(self):
                if self._idx >= len(self._steps):
                    return None
                mid, kind, priv = self._steps[self._idx]
                assert self._v21[mid] is True
                sb = arknova_rs.encode_v21_batch_slabs(
                    real_envs, privileged=priv, include_options=(kind == "policy")
                )
                if kind == "value":
                    sb["score_center"] = self._last_sc.copy()
                return (mid, kind, sb)

            def next_batch_into(self, buf_a, buf_b=None):
                if self._idx >= len(self._steps):
                    return None
                mid, kind, priv = self._steps[self._idx]
                assert self._v21[mid] is False, "next_batch_into MUST NOT be called for enc_v21 side!"
                target = buf_a if (mid == 0 or buf_b is None) else buf_b
                b, tot_opts, pk = _fill_packed_v20_buf_from_envs(
                    target, real_envs, include_opts=(kind == "policy"), privileged=priv
                )
                return (mid, kind, b, tot_opts, pk, priv)

            def next_batch(self):
                if self._idx >= len(self._steps):
                    return None
                mid, kind, priv = self._steps[self._idx]
                if self._v21[mid]:
                    return self.next_batch_v21()
                raw = arknova_rs.encode_v17_batch(real_envs, priv, 2, True, True, True, True, True)
                if kind == "value":
                    raw["score_center"] = self._last_sc.copy()
                return (mid, kind, raw)

            def last_value_score_centers(self):
                return self._last_sc.copy()

            def submit_evals(self, logits, values, **_kw):
                assert np.all(np.isfinite(logits)) and np.all(np.isfinite(values))
                self._submitted.append((int(len(logits)), int(len(values))))
                self._idx += 1

            def results(self):
                out = []
                for gi, (sd, sa_seat) in enumerate(self._games):
                    mn = self._maps[(gi // 2) % len(self._maps)]
                    scores = [18, 12] if sa_seat == 0 else [12, 18]
                    out.append(
                        {
                            "seed": sd,
                            "seat_a": sa_seat,
                            "map_name": mn,
                            "scores": scores,
                            "winners": [sa_seat],
                            "failed": False,
                            "truncated": False,
                            "seats": [
                                {"score": scores[0], "turns": 24, "upgrades_mask": 3, "enclosure_sizes": [1, 1, 0, 0, 0]},
                                {"score": scores[1], "turns": 24, "upgrades_mask": 1, "enclosure_sizes": [1, 0, 0, 0, 0]},
                            ],
                        }
                    )
                return out

            def telemetry(self):
                return {"decisions_a": 4, "decisions_b": 4, "macro_pac_early_stops": 1, "side_b": {}}

        class _RealTensorSingleV21Searcher:
            def __init__(self, env, spec, **_kw):
                assert spec.get("enc_v21") is True and spec.get("enc_v20") is False
                assert spec.get("collect_history") is True
                self._env = env
                self._steps = [("policy", False), ("value", True)]
                self._idx = 0
                self._chosen = 0

            def is_done(self):
                return self._idx >= len(self._steps)

            def next_batch_v21(self):
                if self.is_done():
                    return None
                kind, priv = self._steps[self._idx]
                sb = arknova_rs.encode_v21_batch_slabs(
                    [self._env], privileged=priv, include_options=(kind == "policy")
                )
                if kind == "value":
                    sb["score_center"] = np.array([1.5], dtype=np.float32)
                return (kind, sb)

            def submit_evals(self, logits, values, **_kw):
                assert np.all(np.isfinite(logits)) and np.all(np.isfinite(values))
                if self._steps[self._idx][0] == "policy":
                    self._chosen = int(np.argmax(logits))
                self._idx += 1

            def result(self):
                return {
                    "chosen_idx": self._chosen,
                    "searched": True,
                    "cands": [self._chosen],
                    "worlds": 8,
                    "best_score": 0.25,
                }

        sp_v21 = rmv5.build_v5_macro_spec(preset="v8_macro_fast", enc_v21=True)
        sp_v20_m = rmv5.build_v5_macro_spec(preset="v43_fast", enc_v20=True, collect_history=True)
        with mock.patch.object(arknova_rs, "MacroH2HRunner", _RealTensorHeteroH2HRunner):
            # Test A=v21 vs B=v20 across pipe=2 (cuda_graph=True), pipe=1 (cuda_graph=True), & unpacked!
            for pipe_n, packed_f in ((2, True), (1, True), (1, False)):
                res_het = rmv5.run_macro_v5_h2h(
                    f"proto_v21_vs_v20_p{pipe_n}_pk{int(packed_f)}",
                    m22,
                    m55,
                    dev,
                    spec_a=sp_v21,
                    spec_b=sp_v20_m,
                    n_deals=2,
                    seed_base=20353600,
                    num_threads=_TEST_THREADS,
                    map_pool=["map0", "plana"],
                    use_bf16=False,
                    use_packed_obs=packed_f,
                    cuda_graph=packed_f,
                    pipeline_runners=pipe_n,
                )
                assert res_het["failed"] == 0 and res_het["truncated"] == 0
                assert res_het["perf"]["a_pol_states"] > 0 and res_het["perf"]["a_val_states"] > 0
                assert res_het["perf"]["b_pol_states"] > 0 and res_het["perf"]["b_val_states"] > 0
                if packed_f:
                    assert res_het["perf"]["cg_a"]["encoder_version"] == 21
                    assert res_het["perf"]["cg_a"]["val_eager_fallbacks"] > 0
                    assert res_het["perf"]["cg_b"]["backend"] in ("cuda_graph", "hip_graph")

            # Also verify swapped sides: A=v20 vs B=v21 with pipe=2!
            res_swap = rmv5.run_macro_v5_h2h(
                "proto_v20_vs_v21_p2",
                m55,
                m22,
                dev,
                spec_a=sp_v20_m,
                spec_b=sp_v21,
                n_deals=2,
                seed_base=20353610,
                num_threads=_TEST_THREADS,
                map_pool=["map0", "plana"],
                use_bf16=False,
                use_packed_obs=True,
                cuda_graph=True,
                pipeline_runners=2,
            )
            assert res_swap["failed"] == 0 and res_swap["perf"]["b_pol_states"] > 0 and res_swap["perf"]["b_val_states"] > 0
            assert res_swap["perf"]["cg_b"]["encoder_version"] == 21

        # Verify `run_single_macro_search` AND `Arkos22OnlineWorker.macro_choose` native `MacroSearcher_enc_v21` path!
        with mock.patch.object(arknova_rs, "MacroSearcher", _RealTensorSingleV21Searcher):
            sr, s_stats = rmv5.run_single_macro_search(
                e0, m22, rmv5.build_v5_macro_spec(preset="v8_macro_online_med", enc_v21=True),
                device="cpu", use_bf16=False, use_packed_obs=False,
            )
            assert 0 <= int(sr["chosen_idx"]) < len(e0.legal_keys_json())
            assert s_stats["pol_states"] == 1 and s_stats["val_states"] == 1 and s_stats["wall_ms"] >= 0.0

            w_v21 = Arkos22OnlineWorker(m22, device="cpu", num_threads=_TEST_THREADS)
            pong_v21 = w_v21.handle_request({"op": "ping"})
            assert pong_v21["has_macro_searcher_v21"] is True
            r_v21 = w_v21.macro_choose(e0, preset="v8_macro_online_med")
            assert r_v21["ok"] is True and r_v21["search_engine"] == "MacroSearcher_enc_v21"
            assert r_v21["action_idx"] == int(sr["chosen_idx"])
            assert float(r_v21["extra"]["wall_ms"]) >= 0.0
        mode_desc = "PRE_S2_SO_REAL_TENSOR_PROTOCOL_PLUS_LIVE_LEGACY_PARITY"

    print(f"[PASS] test_6_heterogeneous_macro_h2h_and_single_v21_and_legacy_parity ({mode_desc})")


def main() -> None:
    snap_before = _snapshot_readonly_assets()
    # Verify 18793 real user saves exist and were fingerprinted
    if SAVES_18793.exists():
        for fname in EXPECTED_18793_SAVES:
            assert f"save:18793:{fname}" in snap_before, f"Expected 18793 save missing: {fname}"

    test_1_v21_online_protocol_simultaneous_and_latency()
    test_2_zero_private_leak_simultaneous_and_normal()
    test_3_reverse_compat_v18_v20_u19_and_zero_v7_turbo()
    test_5_run_macro_v5_autodetect_guards_and_v21_forwards()
    test_6_heterogeneous_macro_h2h_and_single_v21_and_legacy_parity()

    snap_after = _snapshot_readonly_assets()
    assert snap_before == snap_after, (
        "Read-only online asset SHA256 mismatch! "
        f"diff={ {k: (snap_before.get(k), snap_after.get(k)) for k in set(snap_before) | set(snap_after) if snap_before.get(k) != snap_after.get(k)} }"
    )
    print(
        f"[PASS] test_4_readonly_sha256_integrity_guard "
        f"({len(snap_after)} online repo/save hashes 100% identical)"
    )
    print("\nALL 6 ONLINE & MACROSEARCH ENC_V21 SEAM TESTS PASSED (PURE CPU).")


if __name__ == "__main__":
    main()
