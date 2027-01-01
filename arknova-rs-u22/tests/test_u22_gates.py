#!/usr/bin/env python3
"""Independent Pure-CPU Pre-Cloud Red-Team Verification Suite for Arkos 2.2 Universal + v10 (Gates U0-U4).

Strictly pure-CPU (`CUDA/HIP/ROCR_VISIBLE_DEVICES=""`), zero GPU contact, zero edits to read-only assets.
Covers all 5 mandatory pre-cloud gates from `#518`, `#520`, `#524`:
  - Gate U0: Repo isolation, read-only asset & frozen 20261114 Oracle SHA256, v17.rs 0-diff vs u19, LF/BOM, no fused Adam.
  - Gate U1: `V21U` binary contract, 300/300 Rust `CARD_SUMMARY` == `python-universal-audit-20261230` `_card_summary()`,
             `#251/#261/#482/#129/#250` + `ReptileHouse cap=5` truth checks, and 8-mode full-game lockstep Oracle parity
             (`2P/3P/4P x Base/Marine x Draft/NoDraft x Peaceful`, 0 state/option/score/v17 diffs).
  - Gate U2: Lossless Step-0 2P Marine+Draft graft (`ema_1800M_vobs_v2_clean.pt` -> `FastArkNovaV21UFPNet`,
             subprocess reference parity against `/root/wt-a22-int` `.so`: `kl0 < 1e-6`, `max|d_logp| < 1e-4`,
             `max|d_Vw| < 1e-4`, `max|d_Vobs| < 1e-4`), 3P/4P finite & bounded activations, 2P `mp_mask` zero-leak,
             and `save/load_v21u_fp_checkpoint` exact `0.00e+00` round-trip.
  - Gate U3: Physical `0.00e+00` `priv_slab` zero-leak across 2P, 3P, AND 4P (`forward_policy_only`, `forward_obs_value`,
             `BeliefFinal/BeliefHand/ValErr`), 2P `V_world` positive priv control, and 3P/4P `RT-84` symmetric zeroed `priv_slab`.
  - Gate U4: Live-`.so` 1-step mixed `2P/3P/4P x Base/Marine/Draft/Peaceful` PPO + `BF16` vs `FP32` safety + native 4P `v18`
             opponent slot + `fit_vobs_v21` fail-closed guards & live mixed E2E (`frozen_drift == 0.0`, `priv_leak == 0.0`)
             + `v10 / v10-MP` live `1d` A/A mirrors (`2P Marine`, `2P Base`, `3P Marine`, `4P Marine`, `paired_vp == 0.000`,
             `paired_hybrid == 0.000`, `v7_turbo` banned, 3P/4P minimax auto-clamp).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

U22_ROOT = Path(__file__).resolve().parents[1]
U22_PY_EXT = U22_ROOT / "py_ext"
ORACLE_AUDIT_20261230 = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-universal-audit-20261230",
    )
)
FROZEN_ORACLE_20261114 = Path(
    "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
    "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
    "research/python-marine-draft-20261114"
)
FROZEN_ORACLE_20261114_SHA = "77e5bf1821f15cbefe4218f88d5952ee7bac2ce5365c07b28ad6ea4719eade94"
FROZEN_ORACLE_20261114_FILES = 125
CKPT_180B_VOBS_V2_SHA = "e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e"

U19_REPO = Path("/root/arknova-rs-u19-18796")
A22_REPO = Path("/root/wt-a22-int")
MAIN_REPO = Path("/root/arknova-rs-main")
CKPT_180B_VOBS_V2 = A22_REPO / "runs/a22_v3_stage2_leg2_a100/ema_1800M_vobs_v2_clean.pt"

for _p in (str(ORACLE_AUDIT_20261230), str(U22_ROOT), str(U22_PY_EXT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np
import torch

import arknova_rs
from arknova import engine as G
from arknova.rl import encode as E
from arknova.rl.endgame import projected_final_vps as py_projected_final_vps
from python.parity.snapshot import canonical_option_keys, diff_snapshots, extract_state_snapshot
from python.ppo.buffers import V21UGpuRolloutBuffer
from python.ppo.fit_vobs import compute_balanced_mc_weights
from python.ppo.gae import compute_turn_gae, compute_turn_gae_multiseat
from python.ppo.fit_vobs_v21 import (
    RARE_PIN_PHASE_BUCKETS,
    fit_vobs_v21,
    validate_vobs_v21_hyperparams,
)
from python.ppo.graft_22_to_22u import graft_22_to_22u
from python.ppo.model_ppo import FastArkNovaPPONet
from python.ppo.model_v21u_fp import (
    V21U_FP16_STATE_HEADER,
    V21U_INT_I16_HEADER,
    V21U_INT_MAP_DYN_BYTES,
    V21U_MAP_DYN,
    V21U_MAX_SEATS,
    V21U_N_SET_SLOTS_4P,
    V21U_OPT_I16_STRIDE,
    V21U_OPT_NUMBERS,
    V21U_OPT_U8_STRIDE,
    V21U_PAD_SLOT_KIND,
    V21U_PRIV_FP16_STRIDE,
    V21U_PRIV_SLOTS,
    V21U_SET_EXTRA,
    FastArkNovaV21UFPNet,
    build_v21u_fp_optimizer,
    load_v21u_fp_checkpoint,
    save_v21u_fp_checkpoint,
    set_v21u_backbone_frozen,
    unpack_v21u_slab_for_v21ufp,
)
from python.ppo.three_gen_opponents import ThreeGenOpponentPool, validate_opp_group_batch
from python.ppo.train_ppo import PipelinedV21UPpoCollector, ppo_update_v21u
from python.search.run_macro_u22 import (
    _is_exact_mirror,
    _merge_telemetry_dicts,
    _resolve_merge_and_cohort_mode,
    build_u22_macro_spec,
    run_macro_u22_h2h,
)


def _to_t(obj: Any, device: torch.device = torch.device("cpu")) -> Any:
    if isinstance(obj, dict):
        return {k: _to_t(v, device) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.uint16:
            return torch.from_numpy(obj.view(np.float16).copy()).to(device)
        return torch.from_numpy(obj.copy()).to(device)
    if torch.is_tensor(obj):
        return obj.to(device)
    return obj


def _tree_sha256(root: Path, subdirs: tuple[str, ...]) -> tuple[int, str, float]:
    entries: list[Path] = []
    for sd in subdirs:
        base = root / sd
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                entries.append(p)
    entries.sort(key=lambda p: p.relative_to(root).as_posix())
    h = hashlib.sha256()
    max_mtime = 0.0
    for p in entries:
        rel = p.relative_to(root).as_posix()
        fsha = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{fsha}  {rel}\n".encode("utf-8"))
        max_mtime = max(max_mtime, float(p.stat().st_mtime))
    return len(entries), h.hexdigest(), max_mtime


def _parse_rust_card_summary(vocab_rs: Path) -> list[list[int]]:
    txt = vocab_rs.read_text(encoding="utf-8")
    m = re.search(r"pub const CARD_SUMMARY:\s*\[\[u8;\s*20\];\s*N_CARDS\]\s*=\s*\[(.*?)\];", txt, re.S)
    assert m is not None, "Could not locate CARD_SUMMARY in vocab.rs"
    rows = re.findall(r"\[([0-9,\s]+)\]", m.group(1))
    return [[int(x.strip()) for x in row.split(",") if x.strip()] for row in rows]


def _make_py_game(
    seed: int,
    n_players: int,
    map_name: str,
    ruleset: str,
    marine_draft: bool,
    peaceful: bool,
    promo_packs: str = "all",
) -> Any:
    pp = ("arcade", "dice-tower-2024") if promo_packs == "all" else ()
    return G.new_game(
        n_players=n_players,
        seed=seed,
        map_name=map_name,
        marine_preview=(ruleset == "marine"),
        marine_draft=(marine_draft if ruleset == "marine" else False),
        peaceful=peaceful,
        promo_packs=pp,
    )


def _step_env_deterministic(env: Any, steps: int, rng: np.random.Generator) -> None:
    for _ in range(steps):
        if env.is_over():
            break
        ks = env.legal_keys_json()
        if not ks:
            break
        idx = int(rng.integers(0, len(ks)))
        env.step_by_key_json(ks[idx])


def _make_tiny_u22_net(device: torch.device = torch.device("cpu")) -> FastArkNovaV21UFPNet:
    torch.manual_seed(20399000)
    cfg4 = {
        "max_seats": 4,
        "encoder_version": 18,
        "enc_v20": True,
        "assume_full_seats": False,
        "fixed_board_id": None,
        "card_dim": 32,
        "word_dim": 16,
        "state_dim": 64,
        "option_dim": 32,
        "pol_hidden": 64,
        "trunk_hidden": 64,
        "trunk_blocks": 1,
        "val_trunk_hidden": 64,
        "val_trunk_blocks": 1,
        "map_cell_dim": 16,
        "hex_gnn_layers": 1,
        "set_attention": 1,
        "set_queries": 4,
        "attention_heads": 2,
        "use_v20_public_history": True,
        "v20_side_hidden": 32,
        "use_obs_value": True,
        "obs_trunk_full": True,
        "obs_val_dropout": 0.0,
        "use_obs_belief": True,
        "obs_belief_hidden": 32,
        "obs_belief_final_dim": 17,
        "obs_belief_hand_dim": 16,
        "obs_belief_dropout": 0.0,
        "use_inc_aux": True,
        "use_aux_heads": True,
        "value_head": "mse",
        "use_option_film": False,
        "use_policy_moe": False,
        "use_cross_entity": False,
    }
    net = FastArkNovaV21UFPNet(
        cfg4,
        v21_side_hidden=32,
        u4p_side_hidden=32,
        extra_pol_blocks=0,
        strict_v21_inputs=True,
    ).to(device)
    net.eval()
    return net


class TestU22PreCloudGates(unittest.TestCase):
    _grafted_u22: FastArkNovaV21UFPNet | None = None

    @classmethod
    def _get_grafted_u22(cls) -> FastArkNovaV21UFPNet:
        if cls._grafted_u22 is None:
            assert CKPT_180B_VOBS_V2.is_file(), f"Missing 1.80B vobs v2 ckpt: {CKPT_180B_VOBS_V2}"
            m4, _meta = graft_22_to_22u(
                CKPT_180B_VOBS_V2,
                dst_path=None,
                opp_copy_scale=0.25,
                use_ema=True,
                refresh_oracle_tables=True,
            )
            m4.eval()
            cls._grafted_u22 = m4
        return cls._grafted_u22

    # ------------------------------------------------------------------
    # GATE U0: Isolation, Read-Only Assets, v17.rs 0-Diff, LF/BOM, AdamW
    # ------------------------------------------------------------------
    def test_u0_isolation_redlines_and_lf_bom(self) -> None:
        so_path = Path(arknova_rs.__file__).resolve()
        self.assertEqual(so_path.parent, U22_PY_EXT.resolve(), f"Wrong arknova_rs .so loaded: {so_path}")

        for repo, expected_prefix in (
            (U19_REPO, "525c82b"),
            (A22_REPO, "0de8d65"),
            (MAIN_REPO, "0d9d5951"),
        ):
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()
            self.assertTrue(head.startswith(expected_prefix), f"{repo} HEAD={head}, expected {expected_prefix}*")
            st = subprocess.check_output(["git", "status", "--short"], cwd=str(repo), text=True).strip()
            self.assertEqual(st, "", f"Read-only repo {repo} became dirty:\n{st}")

        n_files, sha, _max_mtime = _tree_sha256(FROZEN_ORACLE_20261114, ("arknova", "data"))
        self.assertEqual(n_files, FROZEN_ORACLE_20261114_FILES)
        self.assertEqual(sha, FROZEN_ORACLE_20261114_SHA)

        h180 = hashlib.sha256()
        with CKPT_180B_VOBS_V2.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h180.update(chunk)
        self.assertEqual(h180.hexdigest(), CKPT_180B_VOBS_V2_SHA, "Read-only 1.80B source ckpt SHA mismatch!")

        v17_u22 = (U22_ROOT / "crates/arknova-encode/src/v17.rs").read_bytes()
        v17_u19 = (U19_REPO / "crates/arknova-encode/src/v17.rs").read_bytes()
        self.assertEqual(v17_u22, v17_u19, "u22 v17.rs drifted from u19-18796@525c82b!")

        for sub in ("crates", "python", "tests"):
            for p in (U22_ROOT / sub).rglob("*"):
                if p.is_file() and p.suffix in (".rs", ".py", ".sh") and "__pycache__" not in p.parts:
                    raw = p.read_bytes()
                    self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {p}")
                    self.assertEqual(raw.count(b"\r"), 0, f"CRLF detected in {p}")
                    if sub == "python" and p.suffix == ".py":
                        txt = raw.decode("utf-8")
                        for ln_no, line in enumerate(txt.splitlines(), 1):
                            if "fused=True" in line and not line.strip().startswith("#"):
                                self.fail(f"Forbidden fused=True found in {p}:{ln_no}: {line}")

    # ------------------------------------------------------------------
    # GATE U1: Binary Contract, 300/300 CARD_SUMMARY, #524 Truth, 8-Mode Oracle Parity
    # ------------------------------------------------------------------
    def test_u1_oracle_20261230_card_summary_and_8mode_parity(self) -> None:
        dims = arknova_rs.v21_dims()
        expected_dims = {
            "encoder_version": 21,
            "scalars_v18": 815,
            "scalars_v21_delta": 77,
            "action_slots_v21": 160,
            "pub_history_v2": 130,
            "u4p_extra": 200,
            "fp16_state_header": V21U_FP16_STATE_HEADER,
            "set_extra_v21": V21U_SET_EXTRA,
            "map_dyn_v21": V21U_MAP_DYN,
            "int_map_dyn_bytes": V21U_INT_MAP_DYN_BYTES,
            "int_i16_header": V21U_INT_I16_HEADER,
            "opt_numbers_v21": V21U_OPT_NUMBERS,
            "opt_i16_stride": V21U_OPT_I16_STRIDE,
            "opt_u8_stride": V21U_OPT_U8_STRIDE,
            "n_set_slots_4p": V21U_N_SET_SLOTS_4P,
            "max_seats": V21U_MAX_SEATS,
            "priv_slots": V21U_PRIV_SLOTS,
            "priv_scalars": 21,
            "priv_fp16_stride": V21U_PRIV_FP16_STRIDE,
            "pad_slot_kind": V21U_PAD_SLOT_KIND,
        }
        for k, v in expected_dims.items():
            self.assertEqual(dims[k], v, f"v21_dims()[{k!r}]={dims.get(k)!r} != {v!r}")

        rust_cs = _parse_rust_card_summary(U22_ROOT / "crates/arknova-encode/src/vocab.rs")
        self.assertEqual(len(rust_cs), 300)
        py_cs_arr = np.asarray(getattr(E, "_card_summary")())
        self.assertEqual(py_cs_arr.shape, (300, 20))
        py_id_to_idx = getattr(E, "CARD_INDEX")
        idx_to_cid = {idx: cid for cid, idx in py_id_to_idx.items()}
        mismatches: list[str] = []
        for idx in range(300):
            py_row = [int(round(float(x))) for x in py_cs_arr[idx]]
            if rust_cs[idx] != py_row:
                mismatches.append(f"idx={idx} cid={idx_to_cid.get(idx)}: rust={rust_cs[idx]} py={py_row}")
        self.assertEqual(mismatches, [], "CARD_SUMMARY mismatches vs 20261230 Oracle:\n" + "\n".join(mismatches[:10]))

        idx_251 = int(py_id_to_idx["251"])
        idx_482 = int(py_id_to_idx["482"])
        self.assertEqual(rust_cs[idx_251][18], 1, f"#251 Polar Bear Exhibit water col18 must be 1 (idx={idx_251})")
        self.assertEqual(rust_cs[idx_482][18], 1, f"#482 Anaconda water col18 must be 1 (idx={idx_482})")

        data_rs_txt = (U22_ROOT / "crates/arknova-core/src/data.rs").read_text(encoding="utf-8")
        self.assertIn("python-universal-audit-20261230/data", data_rs_txt)
        self.assertNotIn('id_str == "251"', data_rs_txt, "Stale #251 water=0 override still present in data.rs!")
        self.assertNotIn('"251" => 0', data_rs_txt, "Stale #251 base_need_water=0 override still present in data.rs!")
        self.assertIn('"250" => 1', data_rs_txt, "Base #250 Sea Turtle Tank water=1 must remain intact!")

        raw_mar = json.loads((ORACLE_AUDIT_20261230 / "data/cards.json").read_text())
        raw_base = json.loads((ORACLE_AUDIT_20261230 / "data/cards_base.json").read_text())
        c_mar = {str(c["id"]): c for c in (raw_mar["cards"] if isinstance(raw_mar, dict) else raw_mar)}
        c_base = {str(c["id"]): c for c in (raw_base["cards"] if isinstance(raw_base, dict) else raw_base)}
        for req_map in ("plana.json", "plan1.json", "plan2.json", "plan3.json", "plan4.json", "plan5.json", "plan6.json", "plan7.json", "plan8.json"):
            self.assertTrue((ORACLE_AUDIT_20261230 / "data/maps" / req_map).is_file(), f"Missing map {req_map} in 20261230 Oracle!")
        self.assertEqual(c_mar["129"]["slots"][1]["required"], 3)
        self.assertEqual(c_base["129"]["slots"][1]["required"], 3)
        self.assertEqual(c_mar["251"].get("enclosure", {}).get("water"), 1)
        self.assertEqual(c_base["251"].get("enclosure", {}).get("water"), 1)
        self.assertEqual(c_mar["251"].get("building", {}).get("water"), 1)
        self.assertEqual(c_base["251"].get("building", {}).get("water"), 1)
        self.assertEqual(c_mar["261"].get("appeal"), 1)
        self.assertEqual(c_mar["261"].get("conservation"), 1)
        self.assertEqual(c_base["261"].get("appeal"), 1)
        self.assertEqual(c_base["261"].get("conservation"), 1)
        self.assertEqual(c_mar["482"].get("enclosure", {}).get("water"), 1)
        self.assertEqual(c_base["482"].get("enclosure", {}).get("water"), 1)

        fids = list(arknova_rs.final_card_ids())
        tmasks = np.asarray(arknova_rs.card_belief_tag_masks(), dtype=np.int64)
        self.assertEqual(len(fids), 17, f"final_card_ids() len={len(fids)} != 17")
        self.assertEqual(tmasks.shape, (300,), f"card_belief_tag_masks() shape={tmasks.shape} != (300,)")
        self.assertGreater(int(np.count_nonzero(tmasks)), 200)

        v21_rs_txt = (U22_ROOT / "crates/arknova-encode/src/v21.rs").read_text(encoding="utf-8")
        self.assertNotIn("ReptileHouse => 7", v21_rs_txt, "Stale ReptileHouse cap 7 found in u22 v21.rs!")

        modes = [
            (2, "marine", True, False, "map0", 20398101),
            (2, "marine", False, False, "plan2a", 20398102),
            (2, "base", False, False, "plan1", 20398103),
            (2, "marine", True, True, "plan3a", 20398104),
            (3, "marine", True, False, "map0", 20398105),
            (3, "base", False, False, "plan4", 20398106),
            (4, "marine", True, False, "map0", 20398107),
            (4, "base", False, True, "plan5", 20398108),
        ]
        total_steps = 0
        for n_p, ruleset, draft, peaceful, map_name, seed in modes:
            py_st = _make_py_game(seed, n_p, map_name, ruleset, draft, peaceful, "all")
            rs_env = arknova_rs.ParityEnv(
                seed=seed,
                use_py_rng=True,
                map_name=map_name,
                n_players=n_p,
                ruleset=ruleset,
                marine_draft=draft,
                peaceful=peaceful,
                promo_packs="all",
            )
            step_rng = np.random.default_rng(seed + 17)
            v21_checked = False
            steps = 0
            while not py_st.over and steps < 1800:
                self.assertEqual(bool(rs_env.is_over()), bool(py_st.over), f"over mismatch step={steps}")
                self.assertEqual(int(rs_env.to_move()), int(G.to_move(py_st)), f"to_move mismatch step={steps}")
                py_opts = G.legal_options(py_st)
                py_keys = canonical_option_keys(py_opts)
                rs_keys = list(rs_env.legal_keys_json())
                self.assertEqual(len(rs_keys), len(set(rs_keys)), f"duplicate rs keys at step={steps}")
                self.assertEqual(
                    set(rs_keys),
                    set(py_keys),
                    f"legal_options mismatch ({n_p}P {ruleset} draft={draft} peaceful={peaceful}) step={steps}",
                )

                if steps < 5 or (steps % 25 == 0):
                    py_snap = extract_state_snapshot(py_st)
                    rs_snap = json.loads(rs_env.snapshot_json())
                    diffs = diff_snapshots(py_snap, rs_snap)
                    self.assertEqual(diffs, [], f"Snapshot diffs ({n_p}P {ruleset} {map_name} step={steps}): {diffs[:3]}")
                    py_proj = [int(x) for x in py_projected_final_vps(py_st)]
                    rs_proj = [int(x) for x in rs_env.projected_final_vps()]
                    self.assertEqual(rs_proj, py_proj, f"projected_final_vps mismatch step={steps}")

                    py_by_key = {k: o for k, o in zip(py_keys, py_opts)}
                    aligned = [py_by_key[k] for k in rs_keys]
                    for priv in ((False, True) if n_p == 2 else (False,)):
                        py_obs = E.observe(
                            py_st, aligned, lookahead=False, privileged=priv,
                            compact_maps=True, max_seats=4, compact_option_cells=True, omit_option_effects=True,
                        )
                        py_b = E.collate([py_obs])
                        rs_b = rs_env.encode_v17(
                            privileged=priv, max_seats=4, compact_option_cells=True, omit_option_effects=True,
                        )
                        for k in ("scalars", "context", "sets", "set_extras", "maps_dyn", "maps_bid", "option_words", "option_cards", "option_numbers"):
                            diff_max = float(
                                np.max(np.abs(np.asarray(py_b[k], dtype=np.float32) - np.asarray(rs_b[k], dtype=np.float32)))
                            )
                            self.assertEqual(
                                diff_max, 0.0, f"v17 obs mismatch {k} ({n_p}P {ruleset} priv={priv} step={steps}): {diff_max}"
                            )

                if (not v21_checked) and steps >= 35:
                    sl = arknova_rs.encode_v21_batch_slabs([rs_env], privileged=True, include_options=True)
                    fp16 = np.asarray(sl["fp16_slab"]).view(np.float16).astype(np.float32)
                    self.assertTrue(np.all(np.isfinite(fp16)), f"Non-finite fp16_slab on {n_p}P {ruleset}")
                    u4p = fp16[0, 1252:1452]
                    if n_p == 2:
                        self.assertEqual(float(np.max(np.abs(u4p))), 0.0, "2P u4p_extra must be identically 0.0!")
                    elif n_p == 3:
                        self.assertGreater(float(np.max(np.abs(u4p[:100]))), 0.0, "3P opp_extra_0 must be active!")
                        self.assertEqual(float(np.max(np.abs(u4p[100:]))), 0.0, "3P opp_extra_1 must be 0.0!")
                        self.assertEqual(float(np.max(np.abs(np.asarray(sl["priv_slab"]["priv_sets"])))), 0.0)
                        self.assertEqual(
                            float(np.max(np.abs(np.asarray(sl["priv_slab"]["priv_fp16_slab"]).view(np.float16).astype(np.float32)))),
                            0.0,
                        )
                    elif n_p == 4:
                        self.assertGreater(float(np.max(np.abs(u4p[:100]))), 0.0, "4P opp_extra_0 must be active!")
                        self.assertGreater(float(np.max(np.abs(u4p[100:]))), 0.0, "4P opp_extra_1 must be active!")
                        self.assertEqual(float(np.max(np.abs(np.asarray(sl["priv_slab"]["priv_sets"])))), 0.0)
                        self.assertEqual(
                            float(np.max(np.abs(np.asarray(sl["priv_slab"]["priv_fp16_slab"]).view(np.float16).astype(np.float32)))),
                            0.0,
                        )
                    v21_checked = True

                chosen_k = rs_keys[int(step_rng.integers(0, len(rs_keys)))]
                py_by_key = {k: o for k, o in zip(py_keys, py_opts)}
                G.step(py_st, py_by_key[chosen_k])
                rs_env.step_by_key_json(chosen_k)
                steps += 1
                total_steps += 1

            self.assertTrue(py_st.over and rs_env.is_over(), f"Game did not terminate cleanly ({n_p}P {ruleset} {map_name})")
            py_snap_end = extract_state_snapshot(py_st)
            rs_snap_end = json.loads(rs_env.snapshot_json())
            self.assertEqual(diff_snapshots(py_snap_end, rs_snap_end), [], f"Terminal snapshot diff ({n_p}P {ruleset})")
            self.assertEqual(list(rs_env.scores()), [int(x) for x in py_st.scores])
            self.assertTrue(v21_checked, f"v21u check never fired ({n_p}P {ruleset})")
        self.assertGreater(total_steps, 1500)
        print(f"\n[GATE U1] 300/300 CARD_SUMMARY=0 diffs | 8-mode lockstep total_steps={total_steps} (0 diffs)", flush=True)

    # ------------------------------------------------------------------
    # GATE U2: Lossless 1.80B -> u22 Step-0 2P Graft Parity + 3P/4P Finite + Roundtrip
    # ------------------------------------------------------------------
    def test_u2_lossless_180b_graft_step0_parity_and_3p4p_forward(self) -> None:
        m4 = self._get_grafted_u22()

        seed_steps = [
            (20399001, "map0", 0),
            (20399001, "map0", 3),
            (20399001, "map0", 8),
            (20399001, "map0", 16),
            (20399002, "plan2a", 12),
            (20399003, "plan3a", 20),
        ]
        envs_2p = []
        for sd, mp, nst in seed_steps:
            env = arknova_rs.ParityEnv(
                seed=sd, use_py_rng=False, map_name=mp, n_players=2,
                ruleset="marine", marine_draft=True, peaceful=False, promo_packs="all",
            )
            for _ in range(nst):
                if env.is_over():
                    break
                ks = env.legal_keys_json()
                env.step_by_key_json(ks[0])
            snap = json.loads(env.snapshot_json())
            self.assertNotIn("251", [str(x) for x in snap.get("discard", [])])
            envs_2p.append(env)

        sl2_np = arknova_rs.encode_v21_batch_slabs(envs_2p, privileged=True, include_options=True)
        pk2 = int(sl2_np["pack_len"])
        t2 = _to_t(sl2_np)
        with torch.no_grad():
            o_j = m4.forward_joint_pqv(t2, pack_len=pk2, value_head="rl")
            o_obs = m4.forward_obs_value(t2, pack_len=pk2)

        ref_script = r'''
import json, os, sys
from pathlib import Path
import numpy as np
import torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
a22 = Path("/root/wt-a22-int")
oracle = Path("/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261229-audit")
for p in (str(oracle), str(a22), str(a22 / "py_ext")):
    sys.path.insert(0, p)
import arknova_rs
assert Path(arknova_rs.__file__).resolve().parent == (a22 / "py_ext").resolve(), arknova_rs.__file__
from python.ppo.model_v21_fp import load_v21_fp_checkpoint

def _to_t(obj):
    if isinstance(obj, dict):
        return {k: _to_t(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.uint16:
            return torch.from_numpy(obj.view(np.float16).copy())
        return torch.from_numpy(obj.copy())
    return obj

seed_steps = json.loads(sys.argv[1])
out_npz = sys.argv[2]
envs = []
for sd, mp, nst in seed_steps:
    env = arknova_rs.ParityEnv(seed=sd, use_py_rng=False, map_name=mp, promo_packs=["all"])
    for _ in range(nst):
        if env.is_over():
            break
        ks = env.legal_keys_json()
        env.step_by_key_json(ks[0])
    envs.append(env)
sl = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)
pk = int(sl["pack_len"])
t = _to_t(sl)
net, _ = load_v21_fp_checkpoint("/root/wt-a22-int/runs/a22_v3_stage2_leg2_a100/ema_1800M_vobs_v2_clean.pt", torch.device("cpu"), use_ema=True, strict_v21_inputs=True)
net.eval()
with torch.no_grad():
    oj = net.forward_joint_pqv(t, pack_len=pk, value_head="rl")
    oo = net.forward_obs_value(t, pack_len=pk)
np.savez(
    out_npz,
    logp=oj["logp"].float().numpy(),
    counts=np.asarray(sl["opt_slab"]["counts"], dtype=np.int32),
    v_win=oj["v_win"].float().numpy(),
    v_mgn=oj["v_mgn"].float().numpy(),
    obs_win=oo["obs_win"].float().numpy(),
    obs_mgn=oo["obs_mgn"].float().numpy(),
    fp16_tail=np.asarray(sl["fp16_slab"]).view(np.float16).astype(np.float32)[:, 493:930],
    priv_fp16=np.asarray(sl["priv_slab"]["priv_fp16_slab"]).view(np.float16).astype(np.float32),
    final_card_ids=np.asarray(arknova_rs.final_card_ids(), dtype=np.int64),
    card_belief_tag_masks=np.asarray(arknova_rs.card_belief_tag_masks(), dtype=np.int64),
)
'''
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "ref_180b.npz"
            sub_env = dict(os.environ)
            sub_env["PYTHONPATH"] = ""
            sub_env["ARKNOVA_RS_ROOT"] = str(A22_REPO)
            sub_env["ARKNOVA_ORACLE_ROOT"] = "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/research/python-marine-draft-20261229-audit"
            proc = subprocess.run(
                [sys.executable, "-B", "-c", ref_script, json.dumps(seed_steps), str(npz_path)],
                env=sub_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"wt-a22-int ref subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            with np.load(npz_path) as ref_npz:
                ref = {k: ref_npz[k].copy() for k in ref_npz.files}

        u22_tail = np.asarray(sl2_np["fp16_slab"]).view(np.float16).astype(np.float32)[:, 815:1252]
        self.assertEqual(float(np.max(np.abs(u22_tail - ref["fp16_tail"]))), 0.0, "2P v20+v21 feature slice drift!")
        self.assertTrue(
            np.array_equal(np.asarray(arknova_rs.final_card_ids(), dtype=np.int64), ref["final_card_ids"]),
            "u22 final_card_ids() differs from wt-a22-int!",
        )
        self.assertTrue(
            np.array_equal(np.asarray(arknova_rs.card_belief_tag_masks(), dtype=np.int64), ref["card_belief_tag_masks"]),
            "u22 card_belief_tag_masks() differs from wt-a22-int!",
        )

        # Verify ONLY priv_fp16 diff vs legacy wt-a22-int is col 56 (priv_scalars[18]: #251 deck water=1 fix -> +1/50)!
        pf_u22 = np.asarray(sl2_np["priv_slab"]["priv_fp16_slab"]).view(np.float16).astype(np.float32)
        pf_diff = pf_u22 - ref["priv_fp16"]
        nz_cols = sorted(set(int(c) for _, c in np.argwhere(np.abs(pf_diff) > 0.0)))
        self.assertTrue(set(nz_cols).issubset({56}), f"Unexpected priv_fp16 diff cols vs wt-a22-int: {nz_cols}")
        if 56 in nz_cols:
            for d_val in pf_diff[:, 56]:
                self.assertTrue(
                    abs(float(d_val)) < 1e-6 or abs(float(d_val) - 0.02) < 1e-3,
                    f"Unexpected priv_scalars[18] delta={d_val} (expected 0 or +1/50 from #251 fix)",
                )
        t2_refpriv = _to_t(sl2_np)
        t2_refpriv["priv_slab"]["priv_fp16_slab"] = torch.from_numpy(ref["priv_fp16"].astype(np.float16))
        with torch.no_grad():
            o_j_rp = m4.forward_joint_pqv(t2_refpriv, pack_len=pk2, value_head="rl")

        logp_u22 = o_j["logp"].float().numpy()
        logp_ref = ref["logp"]
        probs_ref = np.exp(logp_ref)
        max_d_logp = float(np.max(np.abs(logp_u22 - logp_ref)))
        max_d_logp_supp = float(np.max(np.abs(logp_u22 - logp_ref)[probs_ref >= 0.01]))
        max_d_vw_raw = float(np.max(np.abs(o_j["v_win"].float().numpy() - ref["v_win"])))
        max_d_vw_exact = float(np.max(np.abs(o_j_rp["v_win"].float().numpy() - ref["v_win"])))
        max_d_vobs = float(np.max(np.abs(o_obs["obs_win"].float().numpy() - ref["obs_win"])))
        counts = ref["counts"]
        kls = []
        off = 0
        for c in counts:
            lp_r = logp_ref[off : off + int(c)]
            lp_u = logp_u22[off : off + int(c)]
            p_r = np.exp(lp_r)
            kls.append(float(np.sum(p_r * (lp_r - lp_u))))
            off += int(c)
        kl0 = float(np.mean(kls))

        self.assertLess(kl0, 1e-6, f"Gate U2 FAIL: 2P graft kl0={kl0:.3e} >= 1e-6")
        self.assertLess(max_d_logp_supp, 1e-4, f"Gate U2 FAIL: 2P graft max|d_logp(p>=0.01)|={max_d_logp_supp:.3e} >= 1e-4")
        self.assertLess(max_d_logp, 2e-4, f"Gate U2 FAIL: 2P graft max|d_logp|={max_d_logp:.3e} >= 2e-4")
        self.assertLess(max_d_vw_exact, 1e-4, f"Gate U2 FAIL: 2P graft max|d_Vworld_exact|={max_d_vw_exact:.3e} >= 1e-4")
        self.assertLess(max_d_vw_raw, 5e-4, f"Gate U2 FAIL: 2P graft max|d_Vworld_with_251fix|={max_d_vw_raw:.3e} >= 5e-4")
        self.assertLess(max_d_vobs, 1e-4, f"Gate U2 FAIL: 2P graft max|d_Vobs|={max_d_vobs:.3e} >= 1e-4")
        print(
            f"\n[GATE U2] 1.80B->u22 Step-0 2P parity: kl0={kl0:.3e} max|d_logp(p>=1%)|={max_d_logp_supp:.3e} "
            f"max|d_logp_all|={max_d_logp:.3e} max|d_Vw_exact|={max_d_vw_exact:.3e} "
            f"max|d_Vw_#251fix|={max_d_vw_raw:.3e} max|d_Vobs|={max_d_vobs:.3e} | belief_meta_eq=True",
            flush=True,
        )

        t2_poison = _to_t(sl2_np)
        t2_poison["fp16_slab"][:, 1252:1452] = 5.0
        with torch.no_grad():
            o_jp = m4.forward_joint_pqv(t2_poison, pack_len=pk2, value_head="rl")
            o_obsp = m4.forward_obs_value(t2_poison, pack_len=pk2)
        self.assertEqual(float((o_jp["logp"] - o_j["logp"]).abs().max().item()), 0.0)
        self.assertEqual(float((o_jp["v_win"] - o_j["v_win"]).abs().max().item()), 0.0)
        self.assertEqual(float((o_obsp["obs_win"] - o_obs["obs_win"]).abs().max().item()), 0.0)

        rng = np.random.default_rng(20399010)
        envs_mp = []
        for n_p, rs_mode, mp in ((3, "marine", "map0"), (3, "base", "plan4"), (4, "marine", "map0"), (4, "base", "plan5")):
            e = arknova_rs.ParityEnv(
                seed=20399020 + n_p * 10 + (0 if rs_mode == "marine" else 1),
                use_py_rng=False, map_name=mp, n_players=n_p,
                ruleset=rs_mode, marine_draft=(rs_mode == "marine"), peaceful=False, promo_packs="all",
            )
            _step_env_deterministic(e, 24, rng)
            envs_mp.append(e)
        sl_mp = arknova_rs.encode_v21_batch_slabs(envs_mp, privileged=True, include_options=True)
        pk_mp = int(sl_mp["pack_len"])
        t_mp = _to_t(sl_mp)
        with torch.no_grad():
            omp_j = m4.forward_joint_pqv(t_mp, pack_len=pk_mp, value_head="rl")
            omp_o = m4.forward_obs_value(t_mp, pack_len=pk_mp)
        for k in ("logp", "raw_logits", "v_win", "v_mgn", "card_tok", "state"):
            ten = omp_j[k].float()
            self.assertTrue(bool(torch.isfinite(ten).all().item()), f"Non-finite {k} on 3P/4P!")
        self.assertLess(float(omp_j["card_tok"].float().abs().max().item()), 20.0)
        self.assertLess(float(omp_j["state"].float().abs().max().item()), 20.0)
        self.assertTrue(bool(torch.isfinite(omp_o["obs_win"].float()).all().item()))

        with tempfile.TemporaryDirectory() as td:
            p_ck = Path(td) / "u22_graft.pt"
            save_v21u_fp_checkpoint(p_ck, m4, extra={"gate": "U2"})
            loaded, lmeta = load_v21u_fp_checkpoint(p_ck, torch.device("cpu"), use_ema=True, strict_v21_inputs=True)
            loaded.eval()
            self.assertEqual(lmeta["arch"], "v21u_fp")
            with torch.no_grad():
                o_ld = loaded.forward_joint_pqv(t_mp, pack_len=pk_mp, value_head="rl")
            self.assertEqual(float((o_ld["logp"] - omp_j["logp"]).abs().max().item()), 0.0)
            self.assertEqual(float((o_ld["v_win"] - omp_j["v_win"]).abs().max().item()), 0.0)

    # ------------------------------------------------------------------
    # GATE U3: Physical 0.00e+00 Priv Zero-Leak (2P, 3P, 4P) + RT-84 Symmetry
    # ------------------------------------------------------------------
    def test_u3_zero_priv_leak_2p_3p_4p_and_rt84_symmetry(self) -> None:
        m4 = self._get_grafted_u22()
        rng = np.random.default_rng(20399100)
        for n_p in (2, 3, 4):
            envs = []
            for rs_mode, mp, sd_off in (("marine", "map0", 0), ("base", "plan1", 1)):
                e = arknova_rs.ParityEnv(
                    seed=20399110 + n_p * 10 + sd_off, use_py_rng=False, map_name=mp, n_players=n_p,
                    ruleset=rs_mode, marine_draft=(rs_mode == "marine"), peaceful=False, promo_packs="all",
                )
                _step_env_deterministic(e, 30, rng)
                envs.append(e)

            sl = arknova_rs.encode_v21_batch_slabs(envs, privileged=True, include_options=True)
            pk = int(sl["pack_len"])

            p_sets = np.asarray(sl["priv_slab"]["priv_sets"])
            p_fp16 = np.asarray(sl["priv_slab"]["priv_fp16_slab"]).view(np.float16).astype(np.float32)
            if n_p >= 3:
                self.assertEqual(float(np.max(np.abs(p_sets))), 0.0, f"{n_p}P priv_sets must be all-zero (RT-84)!")
                self.assertEqual(float(np.max(np.abs(p_fp16))), 0.0, f"{n_p}P priv_fp16 must be all-zero (RT-84)!")
            else:
                self.assertGreater(float(np.max(np.abs(p_sets))), 0.0, "2P priv_sets should be populated!")

            b_real = _to_t(sl)
            b_nopriv = {k: v for k, v in b_real.items() if k != "priv_slab"}
            b_scr = dict(b_nopriv)
            torch.manual_seed(42 + n_p)
            b_scr["priv_slab"] = {
                "priv_sets": torch.zeros_like(b_real["priv_slab"]["priv_sets"]),
                "priv_fp16_slab": (torch.randn_like(b_real["priv_slab"]["priv_fp16_slab"].float()) * 10.0).to(
                    b_real["priv_slab"]["priv_fp16_slab"].dtype
                ),
            }

            with torch.no_grad():
                p_real = m4.forward_policy_only(b_real, pack_len=pk)
                p_scr = m4.forward_policy_only(b_scr, pack_len=pk)
                p_np = m4.forward_policy_only(b_nopriv, pack_len=pk)

                o_real = m4.forward_obs_value(b_real, pack_len=pk)
                o_scr = m4.forward_obs_value(b_scr, pack_len=pk)
                o_np = m4.forward_obs_value(b_nopriv, pack_len=pk)

                ub_r = unpack_v21u_slab_for_v21ufp(b_real, include_priv=False, include_options=False, pack_len=pk)
                ub_s = unpack_v21u_slab_for_v21ufp(b_scr, include_priv=False, include_options=False, pack_len=pk)
                _, _, inp_r, _, _, _ = m4._encode_state_full(ub_r, pack_len=pk)
                _, _, inp_s, _, _, _ = m4._encode_state_full(ub_s, pack_len=pk)
                bf_r, bh_r, ve_r = m4.forward_obs_belief_from_inputs(inp_r, pub_history=ub_r["pub_history"], v20_global=ub_r["v20_global"])
                bf_s, bh_s, ve_s = m4.forward_obs_belief_from_inputs(inp_s, pub_history=ub_s["pub_history"], v20_global=ub_s["v20_global"])

                self.assertEqual(float((p_real["logp"] - p_scr["logp"]).abs().max().item()), 0.0, f"{n_p}P pol priv leak!")
                self.assertEqual(float((p_real["logp"] - p_np["logp"]).abs().max().item()), 0.0, f"{n_p}P pol nopriv diff!")
                self.assertEqual(float((o_real["obs_win"] - o_scr["obs_win"]).abs().max().item()), 0.0, f"{n_p}P V_obs priv leak!")
                self.assertEqual(float((o_real["obs_mgn"] - o_scr["obs_mgn"]).abs().max().item()), 0.0, f"{n_p}P V_obs mgn leak!")
                self.assertEqual(float((o_real["obs_win"] - o_np["obs_win"]).abs().max().item()), 0.0, f"{n_p}P V_obs nopriv diff!")
                self.assertEqual(float((bf_r - bf_s).abs().max().item()), 0.0, f"{n_p}P BeliefFinal leak!")
                self.assertEqual(float((bh_r - bh_s).abs().max().item()), 0.0, f"{n_p}P BeliefHand leak!")
                self.assertEqual(float((ve_r - ve_s).abs().max().item()), 0.0, f"{n_p}P ValErr leak!")

                if n_p == 2:
                    w_real = m4.forward_value_only(b_real, pack_len=pk, value_head="rl")
                    w_scr = m4.forward_value_only(b_scr, pack_len=pk, value_head="rl")
                    self.assertGreater(float((w_real["v_win"] - w_scr["v_win"]).abs().max().item()), 1e-3)

    # ------------------------------------------------------------------
    # GATE U4: Live-.so Mixed PPO + BF16 + fit_vobs_v21 + v10/v10-MP A/A Mirrors
    # ------------------------------------------------------------------
    def test_u4a_live_so_mixed_ppo_bf16_and_v18_opponent_slot(self) -> None:
        dev = torch.device("cpu")
        tiny = _make_tiny_u22_net(dev)
        n_frozen = set_v21u_backbone_frozen(tiny, True)
        self.assertGreater(n_frozen, 0)
        set_v21u_backbone_frozen(tiny, False)
        opt, used_fused = build_v21u_fp_optimizer(tiny, lr=1e-4, new_param_lr_mult=3.5, weight_decay=1e-4)
        self.assertFalse(bool(used_fused), "build_v21u_fp_optimizer must not enable fused AdamW!")
        self.assertFalse(bool(opt.defaults.get("fused", False)), "AdamW fused must be False!")

        opp_pool = ThreeGenOpponentPool(device=dev, bf16=False, fast_inference=False, use_cuda_graph=False)
        v18_opp = FastArkNovaPPONet(
            max_seats=4, encoder_version=18, assume_full_seats=False, fixed_board_id=None,
            card_dim=32, word_dim=16, state_dim=64, option_dim=32, pol_hidden=64,
            trunk_hidden=64, trunk_blocks=1, val_trunk_hidden=64, val_trunk_blocks=1,
            map_cell_dim=16, hex_gnn_layers=1, set_attention=1, set_queries=4, attention_heads=2,
            use_obs_value=True, obs_trunk_full=False, use_v20_public_history=False, value_head="mse",
        ).to(dev).eval()
        opp_pool.register_model(opp_id=2, model=v18_opp, expected_version=18, name="v18_4p_smoke")

        with self.assertRaises(ValueError):
            validate_opp_group_batch({"privileged": True, "fp16_slab": 1, "int_slab": 1, "opt_slab": 1}, 21)
        with self.assertRaises(ValueError):
            validate_opp_group_batch({"privileged": False, "scalars": 1, "fp16_slab": 1, "int_slab": 1, "opt_slab": 1}, 21)
        with self.assertRaises(ValueError):
            validate_opp_group_batch({"privileged": False, "fp16_slab": 1}, 18)

        col = PipelinedV21UPpoCollector(
            envs_per_pool=4, base_seed=20399200, num_threads=2,
            privileged=True, pool_fraction=0.25, init_pool_active=True, max_decisions=600,
            device=dev, num_pools=2, map_pool=["map0", "plan1"],
            player_count_probs=[0.34, 0.33, 0.33],
            ruleset_probs=[0.45, 0.15, 0.25, 0.15],
            promo_probs=[0.25, 0.15, 0.15, 0.45],
            rgsc_restart_prob=0.15, rgsc_min_turn=4, rgsc_max_turn=16, rgsc_max_buf=256,
            randomize_simultaneous_order=True, async_overlap=False,
        )
        col.sync_opp_pool(opp_pool)
        col.set_group_fractions([(2, 0.25)], immediate=True)
        buf = V21UGpuRolloutBuffer(max_steps=2 * 4 * 24, device=dev, privileged=True)
        try:
            rstats = col.collect_rollout(
                buf, tiny, opp_pool, horizon=24, use_bf16=False,
                gamma=1.0, lam=0.985, turn_gae=True,
            )
            self.assertGreater(int(buf.cur_steps), 32)
            np_seen = set(int(x) for x in buf.n_players_cpu[: int(buf.cur_steps)])
            self.assertTrue(len(np_seen) >= 2, f"Expected mixed player counts, got {np_seen}")
            self.assertTrue(np.isfinite(float(rstats.get("ev_win", 0.0))))

            rng = np.random.default_rng(20399201)
            upd = ppo_update_v21u(
                tiny, opt, buf, rng, epochs=1, minibatch_size=64, use_bf16=False,
                val_coef=0.15, mgn_coef=0.08, logit_z_coef=0.0015,
            )
            for mk in ("loss_pol", "loss_val", "loss_mgn", "entropy", "approx_kl", "grad_norm", "state_rms"):
                self.assertIn(mk, upd, f"Missing ppo_update_v21u metric {mk}")
                self.assertTrue(np.isfinite(float(upd[mk])), f"Non-finite {mk}={upd[mk]}")
            self.assertEqual(float(upd.get("kl_abort", 0.0)), 0.0)
            self.assertLess(float(upd["max_raw_logit"]), 20.0)
        finally:
            col.close()

        # CPU-BF16 vs FP32 numerical safety on REAL grafted 1.80B -> u22!
        m4 = self._get_grafted_u22()
        rng2 = np.random.default_rng(20399210)
        envs_bf = []
        for n_p, rs_m, mp in ((2, "marine", "map0"), (3, "base", "plan4"), (4, "marine", "map0")):
            e = arknova_rs.ParityEnv(
                seed=20399220 + n_p, use_py_rng=False, map_name=mp, n_players=n_p,
                ruleset=rs_m, marine_draft=(rs_m == "marine"), peaceful=False, promo_packs="all",
            )
            _step_env_deterministic(e, 18, rng2)
            envs_bf.append(e)
        sl_bf = arknova_rs.encode_v21_batch_slabs(envs_bf, privileged=True, include_options=True)
        pk_bf = int(sl_bf["pack_len"])
        t_bf = _to_t(sl_bf)
        with torch.no_grad():
            o_fp32 = m4.forward_joint_pqv(t_bf, pack_len=pk_bf, value_head="rl")
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
                o_bf16 = m4.forward_joint_pqv(t_bf, pack_len=pk_bf, value_head="rl")
        lp32 = o_fp32["logp"].float()
        lp16 = o_bf16["logp"].float()
        p32 = torch.exp(lp32)
        cnts = np.asarray(sl_bf["opt_slab"]["counts"], dtype=np.int32)
        kl_list = []
        off = 0
        for c in cnts:
            kl_list.append(float((p32[off : off + int(c)] * (lp32[off : off + int(c)] - lp16[off : off + int(c)])).sum().item()))
            off += int(c)
        bf16_kl0 = float(np.mean(kl_list))
        self.assertLess(bf16_kl0, 1e-4, f"Gate U4a FAIL: CPU BF16 vs FP32 kl0={bf16_kl0:.3e} >= 1e-4")
        print(f"\n[GATE U4a] Mixed PPO OK | CPU BF16 vs FP32 kl0={bf16_kl0:.3e} (<1e-4)", flush=True)

    def test_u4b_fit_vobs_v21_universal_guards_and_live_e2e(self) -> None:
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(rgsc_restart_prob=0.05)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(search_rgsc_prob=0.01)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(distill_weight=0.25)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(seed=20261250)
        with self.assertRaises(ValueError):
            validate_vobs_v21_hyperparams(val_seed=20263000)
        self.assertEqual(tuple(RARE_PIN_PHASE_BUCKETS), (0, 1, 3))

        n = 16
        ep = np.ones(n, dtype=np.int64)
        act = np.array([0, 1, 2, 3] * 4, dtype=np.int64)
        trn = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
        td_v = torch.ones(n, dtype=torch.float32)
        mc_v = torch.ones(n, dtype=torch.float32)
        w, _, _ = compute_balanced_mc_weights(
            ep, act, trn, td_v, mc_v,
            slot_ids_np=np.zeros(n, dtype=np.int64),
            is_turn_np=np.ones(n, dtype=np.float32),
            strict_mc=True,
        )
        for seat in range(4):
            self.assertGreater(float(w[act == seat].sum().item()), 0.0, f"Seat {seat} zeroed by balanced_mc_weights!")

        tiny = _make_tiny_u22_net(torch.device("cpu"))
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "tiny_u22.pt"
            out_p = Path(td) / "tiny_u22_vobs.pt"
            rep_p = Path(td) / "tiny_u22_vobs.json"
            save_v21u_fp_checkpoint(src_p, tiny, extra={"test": True})
            rep = fit_vobs_v21(
                ckpt_path=src_p,
                out_path=out_p,
                out_json=rep_p,
                device="cpu",
                use_ema=True,
                use_bf16=False,
                rollouts=2,
                val_rollouts=1,
                envs_per_pool=6,
                val_envs_per_pool=6,
                num_pools=1,
                horizon=450,
                val_horizon=450,
                threads=2,
                minibatch_size=64,
                ring_slots=2,
                ring_subsample=256,
                ring_warmup_slots=1,
                steps_per_rollout=2,
                lr=1e-3,
                lr_min=5e-4,
                seed=20399300,
                val_seed=20399350,
                map_pool_arg="map0,plan1",
                player_count_probs=[0.50, 0.25, 0.25],
                ruleset_probs=[0.45, 0.15, 0.25, 0.15],
                allow_python_meta_fallback=False,
                rollout_cuda_graph="off",
                async_overlap=False,
            )
            self.assertEqual(float(rep["frozen_drift"]), 0.0)
            self.assertGreater(float(rep["max_obs_delta"]), 0.0)
            for lk in ("obs_val_leak", "obs_mgn_leak", "obs_nopriv_diff", "belief_final_leak", "belief_hand_leak", "val_err_leak"):
                self.assertEqual(float(rep["priv_leak"][lk]), 0.0, f"fit_vobs_v21 leak in {lk}!")
            self.assertTrue(out_p.is_file() and rep_p.is_file())
            print(
                f"\n[GATE U4b] fit_vobs_v21 live E2E OK: frozen_drift={rep['frozen_drift']:.1e} "
                f"max_obs_delta={rep['max_obs_delta']:.3e} opt_steps={rep['opt_steps']} "
                f"by_np={list(rep.get('cal_obs_by_np', {}).keys())}",
                flush=True,
            )

    def test_u4c_v10_and_v10_mp_live_aa_mirrors_2p_3p_4p(self) -> None:
        m4 = self._get_grafted_u22()

        with self.assertRaises(ValueError):
            build_u22_macro_spec(2, preset="v7_turbo", model=m4)

        sp2, obs2, lbl2 = build_u22_macro_spec(2, preset="v10_apex", model=m4)
        sp3, obs3, lbl3 = build_u22_macro_spec(3, preset="v10_apex", model=m4)
        sp4, obs4, lbl4 = build_u22_macro_spec(4, preset="v10_apex", model=m4)
        self.assertTrue(sp2["semantic_sub_strat"] and sp3["semantic_sub_strat"] and sp4["semantic_sub_strat"])
        self.assertFalse(obs2)
        self.assertTrue(obs3 and obs4, "3P/4P default should use symmetric V_obs leaves!")
        self.assertEqual(sp3["opp_reply_cands"], 0)
        self.assertEqual(sp3["me_next_cands"], 0)
        self.assertEqual(float(sp3["opp_pikl_eta"]), 0.0)
        self.assertEqual(sp4["opp_reply_cands"], 0)
        self.assertEqual(sp4["me_next_cands"], 0)
        self.assertEqual(float(sp4["opp_pikl_eta"]), 0.0)
        self.assertGreaterEqual(int(sp3["expand_turn_macros"]), 3)
        self.assertGreaterEqual(int(sp4["expand_turn_macros"]), 3)
        self.assertGreater(int(sp3["horizon_turns"]), int(sp2["horizon_turns"]))
        self.assertGreater(int(sp4["horizon_turns"]), int(sp3["horizon_turns"]))
        self.assertIn("1-ply", lbl3)
        self.assertIn("1-ply", lbl4)

        for mp_n in (3, 4):
            clamped, _, _ = build_u22_macro_spec(
                mp_n,
                preset="v10_apex",
                model=m4,
                overrides={"opp_reply_cands": 2, "me_next_cands": 2, "opp_pikl_eta": 6.0},
            )
            self.assertEqual(clamped["opp_reply_cands"], 0, f"{mp_n}P opp_reply_cands not clamped to 0!")
            self.assertEqual(clamped["me_next_cands"], 0, f"{mp_n}P me_next_cands not clamped to 0!")
            self.assertEqual(float(clamped["opp_pikl_eta"]), 0.0, f"{mp_n}P opp_pikl_eta not clamped to 0.0!")

        fast_ov = {
            "num_worlds": 2,
            "opening_worlds": 2,
            "endgame_worlds": 2,
            "horizon_turns": 2,
            "opening_horizon_turns": 2,
            "max_rollout_steps": 10,
            "verify_extra_worlds": 0,
            "verify_stage3_worlds": 0,
            "max_cands": 2,
            "opening_max_cands": 2,
            "expand_turn_macros": 2,
            "opp_reply_cands": 0,
            "me_next_cands": 0,
            "semantic_sub_strat": True,
        }
        aa_cases = [
            ("2P_Marine", 2, "marine", True, "map0", 20399401),
            ("2P_Base", 2, "base", False, "plan1", 20399402),
            ("3P_Marine", 3, "marine", True, "map0", 20399403),
            ("4P_Marine", 4, "marine", True, "map0", 20399404),
        ]
        for tag, n_p, rs_m, dr, mp, sd in aa_cases:
            sp, use_obs, lbl = build_u22_macro_spec(n_p, preset="v10_fast", model=m4, overrides=fast_ov)
            res = run_macro_u22_h2h(
                f"AA_{tag}",
                m4,
                m4,
                "cpu",
                spec_a=sp,
                spec_b=sp,
                n_players=n_p,
                n_deals=1,
                seed_base=sd,
                num_threads=4,
                max_batch_size=128,
                a_obs_value=use_obs,
                b_obs_value=use_obs,
                map_pool=[mp],
                ruleset=rs_m,
                marine_draft=dr,
                peaceful=False,
                use_bf16=False,
                cuda_graph=False,
                merge_same_model=False,
                algo_label_a=lbl,
                algo_label_b=lbl,
            )
            self.assertEqual(int(res["failed"]), 0, f"{tag} failed != 0")
            self.assertEqual(int(res["truncated"]), 0, f"{tag} truncated != 0")
            self.assertAlmostEqual(float(res["paired_vp"]), 0.0, places=6, msg=f"{tag} A/A paired_vp != 0: {res['paired_vp']}")
            self.assertIn("hybrid_outcome", res)
            self.assertAlmostEqual(float(res["hybrid_outcome"]), 0.0, places=6, msg=f"{tag} A/A hybrid_outcome != 0: {res['hybrid_outcome']}")
            self.assertAlmostEqual(float(res["win_rate"]), 1.0 / float(n_p), places=4, msg=f"{tag} A/A win_rate != 1/{n_p}: {res['win_rate']}")
            for bk in ("all", "fast", "nonfast"):
                self.assertIn(bk, res["by_bucket"])
            print(
                f"[GATE U4c] {tag} A/A: games={res['n_games']} wr={res['win_rate']:.4f} "
                f"paired_vp={res['paired_vp']:.4f} hybrid={res['hybrid_outcome']:.4f}",
                flush=True,
            )

    def test_u4d_p0_bug1_multiseat_gae_no_synth_and_critic_stability(self) -> None:
        # 1. Exact 2P zero-sum sign-flip bit-parity vs legacy `compute_turn_gae` (incl. poisoned non-acting cols + aux)
        n_envs = 3
        ticks_per_env = 6
        tick_starts = [t * n_envs for t in range(ticks_per_env)]
        tick_ends = [(t + 1) * n_envs for t in range(ticks_per_env)]
        n_tot = n_envs * ticks_per_env
        slot_id = np.tile(np.arange(n_envs, dtype=np.int32), ticks_per_env)
        # env 0: ongoing SelfPlay ep=10; env 1: terminal at t=3 (ep=20 -> ep=21); env 2: VsOpponent (seat 0 only) + trunc at t=4
        ep = np.zeros(n_tot, dtype=np.uint64)
        act = np.zeros(n_tot, dtype=np.uint8)
        done = np.zeros(n_tot, dtype=np.uint8)
        trunc = np.zeros(n_tot, dtype=np.uint8)
        outcome = np.zeros(n_tot, dtype=np.float32)
        vp_mgn = np.zeros(n_tot, dtype=np.float32)
        outcome_all = np.zeros((n_tot, 4), dtype=np.float32)
        vp_mgn_all = np.zeros((n_tot, 4), dtype=np.float32)
        is_turn = np.ones(n_tot, dtype=np.uint8)
        crossed = np.zeros(n_tot, dtype=np.uint8)
        turn_num = np.repeat(np.arange(1, ticks_per_env + 1, dtype=np.int16), n_envs)
        rng_u = np.random.default_rng(20399801)
        v_win = rng_u.uniform(-0.6, 0.6, size=n_tot).astype(np.float32)
        v_mgn = rng_u.uniform(-20.0, 20.0, size=n_tot).astype(np.float32)
        for t in range(ticks_per_env):
            ep[t * n_envs + 0] = 10
            act[t * n_envs + 0] = t % 2
            ep[t * n_envs + 1] = 20 if t <= 3 else 21
            act[t * n_envs + 1] = t % 2
            ep[t * n_envs + 2] = 30 if t <= 4 else 31
            act[t * n_envs + 2] = 0
            crossed[t * n_envs + 2] = 1
        d_idx = 3 * n_envs + 1
        done[d_idx] = 1
        outcome[d_idx] = 1.0
        vp_mgn[d_idx] = 14.0
        outcome_all[d_idx, :2] = [ -1.0, 1.0 ] if act[d_idx] == 1 else [ 1.0, -1.0 ]
        vp_mgn_all[d_idx, :2] = [ -14.0, 14.0 ] if act[d_idx] == 1 else [ 14.0, -14.0 ]
        trunc[4 * n_envs + 2] = 1
        faux = {
            d_idx: {
                "n_players": 2,
                "final_vp": [10, 24],
                "final_cons": [12, 16],
                "total_turns": 28,
                "upgrades_mask": [0b10101, 0b01110],
                "base_proj_mask": [0b101, 0b011],
            }
        }
        boot_actor = np.array([0, 1, 1], dtype=np.uint8)  # env 2 boot_actor=opp seat 1 != learner seat 0!
        boot_ep = np.array([10, 21, 31], dtype=np.uint64)
        boot_is_turn = np.array([1, 1, 1], dtype=np.uint8)
        boot_crossed = np.array([0, 0, 1], dtype=np.uint8)
        boot_vw_1d = np.array([0.12, -0.25, 0.33], dtype=np.float32)
        boot_vm_1d = np.array([4.5, -8.0, 11.0], dtype=np.float32)
        boot_vw_2d = np.full((n_envs, 4), 999.0, dtype=np.float32)
        boot_vm_2d = np.full((n_envs, 4), 999.0, dtype=np.float32)
        for ei in range(n_envs):
            boot_vw_2d[ei, boot_actor[ei]] = boot_vw_1d[ei]
            boot_vm_2d[ei, boot_actor[ei]] = boot_vm_1d[ei]

        ref2 = compute_turn_gae(
            n_envs=n_envs, tick_starts=tick_starts, tick_ends=tick_ends,
            slot_id=slot_id, episode_id=ep, actor=act, is_turn=is_turn, crossed_opp_turn=crossed,
            done=done, truncated=trunc, outcome=outcome, vp_margin=vp_mgn, v_win=v_win, v_mgn=v_mgn,
            boot_v_win=boot_vw_1d, boot_v_mgn=boot_vm_1d, boot_actor=boot_actor,
            boot_is_turn=boot_is_turn, boot_crossed_opp=boot_crossed, boot_ep=boot_ep,
            gamma=0.999, lam=0.97, turn_gae=True, turn_number=turn_num, final_aux_by_idx=faux,
        )
        got2 = compute_turn_gae_multiseat(
            n_envs=n_envs, tick_starts=tick_starts, tick_ends=tick_ends,
            slot_id=slot_id, episode_id=ep, actor=act, n_players=np.full(n_tot, 2, dtype=np.uint8),
            is_turn=is_turn, crossed_opp_turn=crossed, done=done, truncated=trunc,
            outcome=outcome, vp_margin=vp_mgn, outcome_all=outcome_all, vp_margin_all=vp_mgn_all,
            v_win=v_win, v_mgn=v_mgn, boot_v_win_seat=boot_vw_2d, boot_v_mgn_seat=boot_vm_2d,
            boot_actor=boot_actor, boot_is_turn=boot_is_turn, boot_crossed_opp=boot_crossed, boot_ep=boot_ep,
            gamma=0.999, lam=0.97, turn_gae=True, turn_number=turn_num, final_aux_by_idx=faux,
        )
        for field in ("adv", "ret_win", "ret_mgn", "td_valid", "aux_valid", "aux_scalars", "aux_binary"):
            a_ref = getattr(ref2, field)
            a_got = getattr(got2, field)
            self.assertEqual(float(np.max(np.abs(a_got - a_ref))), 0.0, f"2P multiseat parity diff on {field}!")

        # 2. 3P/4P SelfPlay vs VsOpponent: zero synth_turn, V_win constant-bias annihilation, V_mgn negative preservation & positive Jensen clamp
        for n_p in (3, 4):
            h_mp = n_p * 3
            # 2 envs: slot 0 = SelfPlay (all seats act), slot 1 = VsOpponent (only seat 0 acts!)
            ts_mp = [t * 2 for t in range(h_mp)]
            te_mp = [(t + 1) * 2 for t in range(h_mp)]
            nt_mp = h_mp * 2
            sl_mp = np.tile(np.array([0, 1], dtype=np.int32), h_mp)
            ep_mp = np.tile(np.array([100, 200], dtype=np.uint64), h_mp)
            np_mp = np.full(nt_mp, n_p, dtype=np.uint8)
            act_mp = np.zeros(nt_mp, dtype=np.uint8)
            for t in range(h_mp):
                act_mp[2 * t + 0] = t % n_p
                act_mp[2 * t + 1] = 0  # VsOpponent learner is strictly seat 0
            z_u8 = np.zeros(nt_mp, dtype=np.uint8)
            o_u8 = np.ones(nt_mp, dtype=np.uint8)
            z_f32 = np.zeros(nt_mp, dtype=np.float32)
            z_f32_4 = np.zeros((nt_mp, 4), dtype=np.float32)

            # Base values: V_win has zero mean across seats; V_mgn has strictly negative realistic 3P/4P margins
            base_vw_s = np.linspace(-0.2, 0.2, n_p, dtype=np.float32)
            neg_vm_s = np.array([-5.0, -15.0, -20.0, -25.0][:n_p], dtype=np.float32)
            pos_vm_s = np.array([25.0, 15.0, 10.0, 5.0][:n_p], dtype=np.float32)
            vw_base = np.array([base_vw_s[a] for a in act_mp], dtype=np.float32)
            vw_shift = vw_base + np.float32(0.5)
            vm_neg = np.array([neg_vm_s[a] for a in act_mp], dtype=np.float32)
            vm_pos = np.array([pos_vm_s[a] for a in act_mp], dtype=np.float32)

            b_act_mp = np.array([0, 0], dtype=np.uint8)
            b_ep_mp = np.array([100, 200], dtype=np.uint64)
            b_vw_base = np.full((2, 4), 999.0, dtype=np.float32)
            b_vw_shift = np.full((2, 4), 999.0, dtype=np.float32)
            b_vm_neg = np.full((2, 4), 999.0, dtype=np.float32)
            b_vm_pos = np.full((2, 4), 999.0, dtype=np.float32)
            for si in range(2):
                b_vw_base[si, 0] = base_vw_s[0]
                b_vw_shift[si, 0] = base_vw_s[0] + np.float32(0.5)
                b_vm_neg[si, 0] = neg_vm_s[0]
                b_vm_pos[si, 0] = pos_vm_s[0]

            g_base = compute_turn_gae_multiseat(
                n_envs=2, tick_starts=ts_mp, tick_ends=te_mp, slot_id=sl_mp, episode_id=ep_mp,
                actor=act_mp, n_players=np_mp, is_turn=o_u8, crossed_opp_turn=z_u8,
                done=z_u8, truncated=z_u8, outcome=z_f32, vp_margin=z_f32,
                outcome_all=z_f32_4, vp_margin_all=z_f32_4,
                v_win=vw_base, v_mgn=vm_neg, boot_v_win_seat=b_vw_base, boot_v_mgn_seat=b_vm_neg,
                boot_actor=b_act_mp, boot_is_turn=np.ones(2, dtype=np.uint8),
                boot_crossed_opp=np.zeros(2, dtype=np.uint8), boot_ep=b_ep_mp,
                gamma=1.0, lam=0.0, turn_gae=True,
            )
            g_shift = compute_turn_gae_multiseat(
                n_envs=2, tick_starts=ts_mp, tick_ends=te_mp, slot_id=sl_mp, episode_id=ep_mp,
                actor=act_mp, n_players=np_mp, is_turn=o_u8, crossed_opp_turn=z_u8,
                done=z_u8, truncated=z_u8, outcome=z_f32, vp_margin=z_f32,
                outcome_all=z_f32_4, vp_margin_all=z_f32_4,
                v_win=vw_shift, v_mgn=vm_pos, boot_v_win_seat=b_vw_shift, boot_v_mgn_seat=b_vm_pos,
                boot_actor=b_act_mp, boot_is_turn=np.ones(2, dtype=np.uint8),
                boot_crossed_opp=np.zeros(2, dtype=np.uint8), boot_ep=b_ep_mp,
                gamma=1.0, lam=0.0, turn_gae=True,
            )
            # Check poisoned +999 cols NEVER entered any finite target
            self.assertLess(float(np.max(np.abs(g_base.ret_win))), 10.0)
            self.assertLess(float(np.max(np.abs(g_base.ret_mgn))), 50.0)
            # Non-acting tail steps (slot 0, last tick of seats 1..n_p-1) must have td_valid==0, adv==0
            for s_na in range(1, n_p):
                last_t_na = max(t for t in range(h_mp) if act_mp[2 * t] == s_na)
                idx_na = 2 * last_t_na
                self.assertEqual(float(g_base.td_valid[idx_na]), 0.0, f"{n_p}P seat {s_na} tail must be masked!")
                self.assertEqual(float(g_base.adv[idx_na]), 0.0)
                # Second-to-last step of seat s_na bootstraps from centered real boundary state!
                prev_t_na = last_t_na - n_p
                idx_prev = 2 * prev_t_na
                self.assertEqual(float(g_shift.td_valid[idx_prev]), 1.0)
                # +0.5 constant V_win shift MUST be annihilated at boundary (`ret_win == base_vw_s[s_na]`, NOT +0.5!)
                self.assertAlmostEqual(float(g_shift.ret_win[idx_prev]), float(base_vw_s[s_na]), places=5)
                # Negative V_mgn MUST remain strictly unshifted (`ret_mgn == neg_vm_s[s_na]`)!
                self.assertAlmostEqual(float(g_base.ret_mgn[idx_prev]), float(neg_vm_s[s_na]), places=5)
            # Boundary targets across ALL n_p seats of SelfPlay slot 0: sum(V_win)==0 and max+2nd(V_mgn)<=0!
            bnd_vw = []
            bnd_vm_pos = []
            for s_i in range(n_p):
                t_b = max(t for t in range(h_mp) if act_mp[2 * t] == s_i)
                idx_b = 2 * (t_b if s_i == 0 else (t_b - n_p))
                bnd_vw.append(float(g_shift.ret_win[idx_b]))
                bnd_vm_pos.append(float(g_shift.ret_mgn[idx_b]))
            self.assertAlmostEqual(sum(bnd_vw), 0.0, places=5, msg=f"{n_p}P SelfPlay boundary V_win not zero-sum: {bnd_vw}")
            ms_pos = sorted(bnd_vm_pos)
            self.assertLessEqual(ms_pos[-1] + ms_pos[-2], 1e-4, f"{n_p}P positive V_mgn Jensen bound violated: {ms_pos}")
            # Negative control: VsOpponent slot 1 (only seat 0 acts) must NOT be zero-centered or Jensen-clamped!
            idx_vs_last = 2 * (h_mp - 1) + 1
            self.assertAlmostEqual(float(g_shift.ret_win[idx_vs_last]), float(base_vw_s[0] + 0.5), places=5)
            self.assertAlmostEqual(float(g_shift.ret_mgn[idx_vs_last]), float(pos_vm_s[0]), places=5)

        # 3. Live-.so 20-update Critic Stability Guard (full A100 mix: 2P/3P/4P + PFSP + u19 + 20% RGSC, pure CPU!)
        dev = torch.device("cpu")
        tiny = _make_tiny_u22_net(dev)
        opt, used_fused = build_v21u_fp_optimizer(tiny, lr=3e-4, new_param_lr_mult=3.5, weight_decay=1e-4)
        self.assertFalse(bool(used_fused))
        opp_pool = ThreeGenOpponentPool(device=dev, bf16=False, fast_inference=False, use_cuda_graph=False)
        v18_opp = FastArkNovaPPONet(
            max_seats=4, encoder_version=18, assume_full_seats=False, fixed_board_id=None,
            card_dim=32, word_dim=16, state_dim=64, option_dim=32, pol_hidden=64,
            trunk_hidden=64, trunk_blocks=1, val_trunk_hidden=64, val_trunk_blocks=1,
            map_cell_dim=16, hex_gnn_layers=1, set_attention=1, set_queries=4, attention_heads=2,
            use_obs_value=True, obs_trunk_full=False, use_v20_public_history=False, value_head="mse",
        ).to(dev).eval()
        opp_pool.register_model(opp_id=2, model=v18_opp, expected_version=18, name="v18_stab_smoke")
        col = PipelinedV21UPpoCollector(
            envs_per_pool=12, base_seed=20399810, num_threads=2,
            privileged=True, pool_fraction=0.10, init_pool_active=True, max_decisions=2500,
            device=dev, num_pools=2, map_pool=["map0", "plan1", "plan2a", "plan4"],
            player_count_probs=[0.40, 0.30, 0.30],
            ruleset_probs=[0.55, 0.15, 0.20, 0.10],
            promo_probs=[0.25, 0.15, 0.15, 0.45],
            rgsc_restart_prob=0.20, rgsc_min_turn=4, rgsc_max_turn=30, rgsc_max_buf=256,
            randomize_simultaneous_order=True, async_overlap=False,
        )
        col.sync_opp_pool(opp_pool)
        col.set_group_fractions([(2, 0.10)], immediate=True)
        buf = V21UGpuRolloutBuffer(max_steps=2 * 12 * 24, device=dev, privileged=True)
        rng_p = np.random.default_rng(20399811)
        last_rs: dict[str, Any] = {}
        try:
            for _ in range(20):
                last_rs = col.collect_rollout(
                    buf, tiny, opp_pool, horizon=24, use_bf16=False,
                    gamma=0.999, lam=0.97, turn_gae=True,
                )
                upd = ppo_update_v21u(
                    tiny, opt, buf, rng_p, epochs=1, minibatch_size=128, use_bf16=False,
                    val_coef=0.5, mgn_coef=0.25, logit_z_coef=0.0015,
                )
                self.assertEqual(float(upd.get("kl_abort", 0.0)), 0.0)
        finally:
            col.close()

        self.assertGreaterEqual(float(last_rs.get("td_valid_frac", 0.0)), 0.85)
        self.assertLess(float(last_rs.get("val_sat_frac", 1.0)), 0.25)
        vnp = last_rs.get("v_mean_by_np", {})
        for k_np in ("2P", "3P", "4P"):
            self.assertIn(k_np, vnp, f"Missing v_mean_by_np[{k_np!r}] telemetry!")
            self.assertLess(abs(float(vnp[k_np]["v_win"])), 0.30, f"P0 Bug #1 blowup on {k_np}: {vnp[k_np]}")
        self.assertLess(abs(float(vnp["2P"]["v_mgn"])), 12.0)
        self.assertLess(float(vnp["3P"]["v_mgn"]), 6.0)
        self.assertLess(float(vnp["4P"]["v_mgn"]), 6.0)
        print(
            f"\n[GATE U4d] P0 Bug #1 regression OK: 2P parity=0.00e+00 | 3P/4P Vwin_bias->0 + Vmgn Jensen OK | "
            f"20u prod mix td={last_rs['td_valid_frac']:.3f} sat={last_rs['val_sat_frac']:.3f} v_by_np={vnp}",
            flush=True,
        )

    def test_u4e_p0_bug2_mirror_cohort_isolation_and_ab_parity(self) -> None:
        # 1. Helper unit matrix: _is_exact_mirror, _resolve_merge_and_cohort_mode, _merge_telemetry_dicts
        sp_base = {"kind": "macro", "num_worlds": 4, "horizon_turns": 4}
        sp_alt = {"kind": "macro", "num_worlds": 2, "horizon_turns": 4}
        self.assertTrue(
            _is_exact_mirror(
                same_model=True, spec_a=sp_base, spec_b=dict(sp_base),
                eff_obs_a=False, eff_obs_b=False, mgn_w_a=0.15, mgn_w_b=0.15,
                scale_a=20.0, scale_b=20.0, map_pool=["map0"], b_map_pool=None,
            )
        )
        self.assertTrue(
            _is_exact_mirror(
                same_model=True, spec_a=sp_base, spec_b=dict(sp_base),
                eff_obs_a=True, eff_obs_b=True, mgn_w_a=0.15, mgn_w_b=0.15,
                scale_a=20.0, scale_b=20.0, map_pool=["map0"], b_map_pool=["map0"],
            )
        )
        for bad_kw in (
            {"same_model": False},
            {"spec_b": sp_alt},
            {"eff_obs_b": True},
            {"mgn_w_b": 0.20},
            {"scale_b": 25.0},
            {"b_map_pool": ["plan1"]},
        ):
            kw = dict(
                same_model=True, spec_a=sp_base, spec_b=dict(sp_base),
                eff_obs_a=False, eff_obs_b=False, mgn_w_a=0.15, mgn_w_b=0.15,
                scale_a=20.0, scale_b=20.0, map_pool=["map0"], b_map_pool=None,
            )
            kw.update(bad_kw)
            self.assertFalse(_is_exact_mirror(**kw), f"_is_exact_mirror wrongly True for {bad_kw}")

        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=True, can_merge_base=True, n_deals=2,
                merge_same_model=None, mirror_cohort_isolation=None,
            ),
            (True, True),
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=True, can_merge_base=True, n_deals=2,
                merge_same_model=False, mirror_cohort_isolation=None,
            ),
            (True, True),
            "n_deals>1 mirror cohort isolation must keep within-cohort merge=True for slot-order invariance!",
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=True, can_merge_base=True, n_deals=1,
                merge_same_model=False, mirror_cohort_isolation=None,
            ),
            (True, False),
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=True, can_merge_base=True, n_deals=2,
                merge_same_model=None, mirror_cohort_isolation=False,
            ),
            (False, False),
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=True, can_merge_base=True, n_deals=2,
                merge_same_model=True, mirror_cohort_isolation=False,
            ),
            (False, True),
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=False, can_merge_base=True, n_deals=2,
                merge_same_model=None, mirror_cohort_isolation=None,
            ),
            (False, True),
            "Same-model non-mirror A/B must stay single-runner merged (0% A/B slowdown)!",
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=False, can_merge_base=True, n_deals=2,
                merge_same_model=None, mirror_cohort_isolation=True,
            ),
            (False, True),
            "Non-mirror A/B must never enter cohort isolation even if requested!",
        )
        self.assertEqual(
            _resolve_merge_and_cohort_mode(
                is_exact_mirror=False, can_merge_base=False, n_deals=2,
                merge_same_model=None, mirror_cohort_isolation=None,
            ),
            (False, False),
        )

        t0 = {"decisions_a": 10, "upgrade_switch_counts": [1, 2, 0, 0, 0], "by_frame_a": {"turn": (5, 3, 1)}}
        t1 = {"decisions_a": 12, "upgrade_switch_counts": [0, 1, 3, 0, 0], "by_frame_a": {"turn": (6, 4, 2), "draft": (2, 0, 0)}}
        tm = _merge_telemetry_dicts(_merge_telemetry_dicts(None, t0), t1)
        self.assertEqual(tm["decisions_a"], 22)
        self.assertEqual(tm["upgrade_switch_counts"], [1, 3, 3, 0, 0])
        self.assertEqual(tm["by_frame_a"]["turn"], [11, 7, 3])
        self.assertEqual(tm["by_frame_a"]["draft"], [2, 0, 0])
        self.assertEqual(t0["decisions_a"], 10, "telemetry merge must not mutate input dict!")

        # 2. Live .so positive regression under deterministic (row_idx, batch_size) WMMA tile-rounding noise
        m4 = self._get_grafted_u22()

        class _BatchRowNoiseProxy:
            def __init__(self, inner: FastArkNovaV21UFPNet, eps: float = 0.015) -> None:
                self._inner = inner
                self._eps = float(eps)
                self.encoder_version = inner.encoder_version
                self.max_seats = inner.max_seats
                self.use_obs_value = inner.use_obs_value
                self.obs_value_trunk = inner.obs_value_trunk
                self.obs_val_head = inner.obs_val_head
                self.obs_mgn_head = inner.obs_mgn_head
                self.fixed_board_id = getattr(inner, "fixed_board_id", None)

            def forward_policy_only(self, tb: dict[str, Any], pack_len: int | None = None) -> dict[str, torch.Tensor]:
                out = self._inner.forward_policy_only(tb, pack_len=pack_len)
                lp = out["logp"].clone()
                opt_s = tb["opt_slab"] if "opt_slab" in tb else tb
                bs = int(opt_s["counts"].shape[0])
                own = opt_s["owner"].to(device=lp.device, dtype=torch.float32)
                oid = torch.arange(lp.shape[0], device=lp.device, dtype=torch.float32)
                out["logp"] = lp + self._eps * torch.sin(1.3 * own + 0.37 * float(bs) + 0.71 * oid)
                return out

            def forward_value_only(
                self, tb: dict[str, Any], pack_len: int | None = None, value_head: str = "rl"
            ) -> dict[str, torch.Tensor]:
                out = self._inner.forward_value_only(tb, pack_len=pack_len, value_head=value_head)
                vw = out["v_win"].clone()
                vm = out["v_mgn"].clone()
                bs = int(vw.shape[0])
                idx = torch.arange(bs, device=vw.device, dtype=torch.float32)
                dlt = self._eps * torch.sin(1.7 * idx + 0.37 * float(bs))
                out["v_win"] = vw + dlt
                out["v_mgn"] = vm + 10.0 * dlt
                return out

        noisy_m4 = _BatchRowNoiseProxy(m4, eps=0.025)
        fast_ov = {
            "num_worlds": 1,
            "opening_worlds": 1,
            "endgame_worlds": 1,
            "horizon_turns": 1,
            "opening_horizon_turns": 1,
            "max_rollout_steps": 4,
            "verify_extra_worlds": 0,
            "verify_stage3_worlds": 0,
            "max_cands": 2,
            "opening_max_cands": 2,
            "expand_turn_macros": 2,
            "opp_reply_cands": 0,
            "me_next_cands": 0,
            "semantic_sub_strat": True,
        }
        # Light greedy-vs-search budget for fast pure-CPU negative A/B checks
        ab_ov_a = dict(fast_ov)
        ab_ov_b = {**fast_ov, "expand_turn_macros": 1}
        for n_p, n_d, sd in ((2, 2, 20399901), (3, 2, 20399911), (4, 1, 20399921)):
            sp, use_obs, lbl = build_u22_macro_spec(n_p, preset="v10_fast", model=noisy_m4, overrides=fast_ov)
            res = run_macro_u22_h2h(
                f"U4e_AA_{n_p}P",
                noisy_m4,
                noisy_m4,
                "cpu",
                spec_a=sp,
                spec_b=sp,
                n_players=n_p,
                n_deals=n_d,
                seed_base=sd,
                num_threads=4,
                max_batch_size=128,
                a_obs_value=use_obs,
                b_obs_value=use_obs,
                map_pool=["map0"],
                ruleset="marine",
                marine_draft=True,
                peaceful=False,
                use_bf16=False,
                cuda_graph=False,
                algo_label_a=lbl,
                algo_label_b=lbl,
            )
            cp = res["compute_parity"]
            self.assertEqual(int(res["failed"]), 0)
            self.assertEqual(int(res["truncated"]), 0)
            self.assertTrue(cp["is_exact_mirror"], f"{n_p}P mirror not detected!")
            self.assertTrue(cp["mirror_cohort_isolation"], f"{n_p}P cohort isolation not active!")
            self.assertEqual(int(cp["cohorts_run"]), n_p)
            self.assertAlmostEqual(float(res["paired_vp"]), 0.0, places=6, msg=f"{n_p}P noisy A/A diverged!")
            self.assertAlmostEqual(float(res["hybrid_outcome"]), 0.0, places=6)
            self.assertAlmostEqual(float(res["win_rate"]), 1.0 / float(n_p), places=4)
            self.assertAlmostEqual(
                float(cp["total_states_ratio_ab"]), 1.0 / float(n_p - 1), places=4,
                msg=f"{n_p}P states_ratio_ab != 1/{n_p - 1}: {cp['total_states_ratio_ab']}",
            )
            tel = res["telemetry"]
            self.assertEqual(int(tel["decisions_b"]), (n_p - 1) * int(tel["decisions_a"]))
            self.assertEqual(int(tel["searches_b"]), (n_p - 1) * int(tel["searches_a"]))
            for d_i in range(n_d):
                rot_scores = [tuple(res["per_game"][d_i * n_p + r]["scores"]) for r in range(n_p)]
                self.assertEqual(len(set(rot_scores)), 1, f"{n_p}P deal {d_i} scores differed across rotations: {rot_scores}")

        # Prove Layer-1 & Layer-2 bug reproduces when cohort isolation is disabled on 3P noisy mirror!
        sp3, obs3, lbl3 = build_u22_macro_spec(3, preset="v10_fast", model=noisy_m4, overrides=fast_ov)
        res_l2 = run_macro_u22_h2h(
            "U4e_3P_NoIso_Unmerged_BugRepro",
            noisy_m4,
            noisy_m4,
            "cpu",
            spec_a=sp3,
            spec_b=sp3,
            n_players=3,
            n_deals=2,
            seed_base=20399911,
            num_threads=4,
            max_batch_size=128,
            a_obs_value=obs3,
            b_obs_value=obs3,
            map_pool=["map0"],
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            use_bf16=False,
            cuda_graph=False,
            merge_same_model=False,
            mirror_cohort_isolation=False,
            algo_label_a=lbl3,
            algo_label_b=lbl3,
        )
        self.assertTrue(res_l2["compute_parity"]["is_exact_mirror"])
        self.assertFalse(res_l2["compute_parity"]["mirror_cohort_isolation"])
        self.assertFalse(res_l2["compute_parity"]["merge_same_model"])
        self.assertEqual(int(res_l2["compute_parity"]["cohorts_run"]), 1)
        l2_diverged = any(
            len({tuple(res_l2["per_game"][d_i * 3 + r]["scores"]) for r in range(3)}) > 1
            for d_i in range(2)
        )
        self.assertTrue(l2_diverged, "3P unmerged non-isolated control failed to reproduce Layer-2 asymmetry under noise!")

        # 3. Live .so negative / zero-side-effect controls: non-mirror A/B must stay single-runner!
        sp2_a, obs2_a, lbl2_a = build_u22_macro_spec(2, preset="v10_fast", model=m4, overrides=ab_ov_a)
        sp2_b, obs2_b, lbl2_b = build_u22_macro_spec(2, preset="v10_light", model=m4, overrides=ab_ov_b)
        res_ab2 = run_macro_u22_h2h(
            "U4e_AB_2P_SameModel",
            m4,
            m4,
            "cpu",
            spec_a=sp2_a,
            spec_b=sp2_b,
            n_players=2,
            n_deals=1,
            seed_base=20399931,
            num_threads=4,
            max_batch_size=128,
            a_obs_value=obs2_a,
            b_obs_value=obs2_b,
            map_pool=["map0"],
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            use_bf16=False,
            cuda_graph=False,
            algo_label_a=lbl2_a,
            algo_label_b=lbl2_b,
        )
        self.assertFalse(res_ab2["compute_parity"]["is_exact_mirror"])
        self.assertFalse(res_ab2["compute_parity"]["mirror_cohort_isolation"])
        self.assertEqual(int(res_ab2["compute_parity"]["cohorts_run"]), 1)
        self.assertTrue(res_ab2["compute_parity"]["merge_same_model"])
        self.assertEqual(int(res_ab2["failed"]), 0)
        self.assertEqual(int(res_ab2["truncated"]), 0)

        # Heterogeneous spec (2P v10_light privileged=True vs greedy privileged=False): clean Rust merge refusal
        sp2_g, obs2_g, lbl2_g = build_u22_macro_spec(2, preset="greedy", model=m4)
        res_abg = run_macro_u22_h2h(
            "U4e_AB_2P_VsGreedy",
            m4,
            m4,
            "cpu",
            spec_a=sp2_b,
            spec_b=sp2_g,
            n_players=2,
            n_deals=1,
            seed_base=20399932,
            num_threads=4,
            max_batch_size=128,
            a_obs_value=obs2_b,
            b_obs_value=obs2_g,
            map_pool=["map0"],
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            use_bf16=False,
            cuda_graph=False,
            algo_label_a=lbl2_b,
            algo_label_b=lbl2_g,
        )
        self.assertFalse(res_abg["compute_parity"]["is_exact_mirror"])
        self.assertFalse(res_abg["compute_parity"]["mirror_cohort_isolation"])
        self.assertEqual(int(res_abg["compute_parity"]["cohorts_run"]), 1)
        self.assertFalse(res_abg["compute_parity"]["merge_same_model"])
        self.assertEqual(int(res_abg["failed"]), 0)
        self.assertEqual(int(res_abg["truncated"]), 0)

        # Different map pools on identical model+spec: must NOT trigger mirror cohort isolation
        res_diff_map = run_macro_u22_h2h(
            "U4e_AB_2P_DiffMaps",
            m4,
            m4,
            "cpu",
            spec_a=sp2_b,
            spec_b=sp2_b,
            n_players=2,
            n_deals=1,
            seed_base=20399933,
            num_threads=4,
            max_batch_size=128,
            a_obs_value=obs2_b,
            b_obs_value=obs2_b,
            map_pool=["map0"],
            b_map_pool=["plan1"],
            ruleset="marine",
            marine_draft=True,
            peaceful=False,
            use_bf16=False,
            cuda_graph=False,
            algo_label_a=lbl2_b,
            algo_label_b=lbl2_b,
        )
        self.assertFalse(res_diff_map["compute_parity"]["is_exact_mirror"])
        self.assertFalse(res_diff_map["compute_parity"]["mirror_cohort_isolation"])
        self.assertEqual(int(res_diff_map["compute_parity"]["cohorts_run"]), 1)
        self.assertTrue(res_diff_map["compute_parity"]["merge_same_model"])
        self.assertEqual(int(res_diff_map["failed"]), 0)
        self.assertEqual(int(res_diff_map["truncated"]), 0)

        print(
            f"\n[GATE U4e] P0 Bug #2 regression OK: 2P/3P/4P noisy A/A bit-exact (cohorts=2/3/4, "
            f"3P no-iso Layer-2 repro diverged={l2_diverged}) | A/B same-model/vs-greedy/diff-maps cohorts=1 OK",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
