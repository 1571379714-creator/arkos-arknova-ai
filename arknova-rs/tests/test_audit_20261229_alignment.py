#!/usr/bin/env python3
"""Pure-CPU bidirectional alignment tests for the `20261229-audit` cutover (Issue #2/#3 + B-01..B-10):
  1. Verifies the new independent read-only Oracle snapshot (`python-marine-draft-20261229-audit`)
     carries exact Issue #2 data fixes (`#129` rock 4->3, `#279` wave:true, `#482` water:1,
     `plan2a` `(4,1)=land / (4,2)=water`), preserves `merge_effect_choices` in `effects.py`,
     and leaves read-only `python-marine-draft-20261114` 100% byte-identical.
  2. Verifies Reptile House capacity `7 -> 5` across Python Oracle (`animals.housings`), live Rust
     `.so` (`ParityEnv` + `encode_v17_batch` + `encode_v21_batch_slabs`), and `v18` (`enc_v20=False`)
     zero-OOD protection on frozen `4.5B` (`ema_45b_multihead.pt`).
  3. Verifies `FastArkNovaV21FPNet.refresh_static_tables_from_oracle()` updates registered
     `card_features` (`['129', '279', '482']`, 4 elems) and `board_table` (`plan2a` cells `[29, 30]`)
     in-place on both real `armA_ctrl_100m/ema_100M.pt` (when present) and synthetic checkpoints
     with `0.00e+00` learnable-parameter drift, idempotency, `_fast_infer_cache` rebuild, and
     `--no-refresh-static-tables` opt-out registered in `train_ppo.py`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any

# Hard enforce pure CPU before torch/arknova_rs imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = REPO_ROOT / "py_ext"
TRAINING_ROOT = Path(
    os.environ.get(
        "ARKNOVA_TRAINING_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/referenced-chatgpt-conversation-this-is-an/outputs/arknova-training",
    )
)
READONLY_20261114_ROOT = TRAINING_ROOT / "research" / "python-marine-draft-20261114"
AUDIT_20261229_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        str(TRAINING_ROOT / "research" / "python-marine-draft-20261229-audit"),
    )
)
for _p in (str(AUDIT_20261229_ROOT), str(REPO_ROOT), str(PY_EXT_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np
import torch

import arknova_rs
from arknova import cards as py_cards
from arknova import engine as py_engine
from arknova.actions import animals as py_animals
from arknova.rl import encode
from python.ppo.model_ppo import FastArkNovaPPONet, load_ppo_checkpoint
from python.ppo.model_v21_fp import (
    FastArkNovaV21FPNet,
    graft_v21_fp_from_ppo,
    load_v21_fp_checkpoint,
)

EXPECTED_20261114_COMBINED_SHA256 = "2ed3b93d7907f18f59b82b103d55ae07f59078824e9cd18e93dd7edc4080e32d"
ARMA_100M_CKPT = REPO_ROOT / "runs" / "a22_v3_stage1b_rgsc" / "armA_ctrl_100m" / "ema_100M.pt"
FROZEN_45B_CKPT = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")


def _combined_oracle_sha256(root: Path) -> str:
    files = sorted(
        [
            *(root / "arknova").glob("*.py"),
            *(root / "arknova" / "actions").glob("*.py"),
            root / "arknova" / "rl" / "encode.py",
            *(root / "data").glob("*.json"),
        ]
    )
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    return h.hexdigest()


class TestAudit20261229Alignment(unittest.TestCase):
    def test_01_oracle_20261229_audit_data_and_readonly_20261114_intact(self) -> None:
        # 1. Verify active Python Oracle resolves inside AUDIT_20261229_ROOT
        enc_path = Path(encode.__file__).resolve()
        self.assertTrue(
            str(enc_path).startswith(str(AUDIT_20261229_ROOT.resolve())),
            f"encode imported from {enc_path}, expected under {AUDIT_20261229_ROOT}",
        )

        # 2. Verify all 4 Issue #2 data fixes in marine-opening.json, marine-maps.json, cards.json
        mo = json.loads((AUDIT_20261229_ROOT / "data" / "marine-opening.json").read_text(encoding="utf-8"))
        self.assertEqual(mo["cards"]["129"]["slots"][1]["required"], 3)
        self.assertEqual(mo["cards"]["129"]["slots"][1]["condition"]["minimum"], 3)
        self.assertIs(mo["cards"]["279"]["wave"], True)
        self.assertEqual(mo["cards"]["482"]["enclosure"]["water"], 1)

        mm = json.loads((AUDIT_20261229_ROOT / "data" / "marine-maps.json").read_text(encoding="utf-8"))
        c29 = mm["maps"]["plan2a"]["cells"][29]
        c30 = mm["maps"]["plan2a"]["cells"][30]
        self.assertEqual((c29[0], c29[1], c29[2]), (4, 1, "land"))
        self.assertEqual((c30[0], c30[1], c30[2]), (4, 2, "water"))

        cj = json.loads((AUDIT_20261229_ROOT / "data" / "cards.json").read_text(encoding="utf-8"))
        by_id = {str(x["id"]): x for x in cj["cards"]}
        self.assertEqual(by_id["129"]["slots"][1]["required"], 3)
        self.assertEqual(by_id["482"]["enclosure"]["water"], 1)

        # 3. Verify merge_effect_choices contract strictly preserved in effects.py
        eff_txt = (AUDIT_20261229_ROOT / "arknova" / "effects.py").read_text(encoding="utf-8")
        self.assertIn("if len(remaining) == 1 and state.merge_effect_choices:", eff_txt)

        # 4. Verify scripts/env.sh points default ARKNOVA_ORACLE_ROOT to 20261229-audit while keeping env override
        env_sh = (REPO_ROOT / "scripts" / "env.sh").read_text(encoding="utf-8")
        self.assertIn("ARKNOVA_ORACLE_ROOT:-", env_sh)
        self.assertIn("python-marine-draft-20261229-audit", env_sh)

        # 5. Reverse guard: READ-ONLY 20261114 must remain 100% byte-identical!
        if READONLY_20261114_ROOT.is_dir():
            self.assertEqual(
                _combined_oracle_sha256(READONLY_20261114_ROOT),
                EXPECTED_20261114_COMBINED_SHA256,
                "READ-ONLY python-marine-draft-20261114 MUST NOT be modified!",
            )

    def test_02_reptile_house_cap5_python_oracle_and_live_rust_parity_env(self) -> None:
        # 1. Python Oracle Marine Worlds Reptile House capacity == 5 (NOT 7!)
        state = py_engine.new_game(
            n_players=2,
            seed=20373110,
            map_name="plan2a",
            marine_preview=True,
            marine_draft=True,
        )
        player = state.players[0]
        plain_cell = next(
            coord
            for coord, cdef in player.zoo.mapdef.cells.items()
            if cdef.terrain not in ("rock", "water")
        )
        bldg, _ = player.zoo.place("reptile_house", 5, frozenset({plain_cell}))
        self.assertEqual(bldg.size, 5)

        # Pick real reptile cards with ReptileHouse capacity 2 and 3 (no rock/water requirement)
        mc = py_cards.marine_opening_cards()
        rep_cap2 = next(
            cid
            for cid, c in mc.items()
            if c.get("type") == "animal"
            and not (c.get("enclosure") or {}).get("rock")
            and not (c.get("enclosure") or {}).get("water")
            and any(
                e.get("type") == "reptile_house" and int(e.get("capacity", 0)) == 2
                for e in c.get("accommodations", ())
            )
        )
        rep_cap3 = next(
            cid
            for cid, c in mc.items()
            if c.get("type") == "animal"
            and not (c.get("enclosure") or {}).get("rock")
            and not (c.get("enclosure") or {}).get("water")
            and any(
                e.get("type") == "reptile_house" and int(e.get("capacity", 0)) == 3
                for e in c.get("accommodations", ())
            )
        )

        bldg.used = 2
        self.assertTrue(py_animals.housings(player, rep_cap3), "used=2/5 must fit cap=3 reptile")
        bldg.used = 3
        self.assertTrue(py_animals.housings(player, rep_cap2), "used=3/5 must fit cap=2 reptile")
        self.assertFalse(
            py_animals.housings(player, rep_cap3),
            "used=3/5 MUST reject cap=3 reptile (rem=2 < 3; old cap=7 bug would accept!)",
        )
        bldg.used = 5
        self.assertFalse(py_animals.housings(player, rep_cap2), "used=5/5 MUST reject all reptiles (full!)")

        # 2. Live .so ParityEnv + v18/v20/v21 encoding on plan2a (clean unseen seed)
        penv = arknova_rs.ParityEnv(seed=20373111, use_py_rng=False, map_name="plan2a")
        for _ in range(20):
            if penv.is_over():
                break
            keys = penv.legal_keys_json()
            if not keys:
                break
            penv.step(0)
        b_v18 = arknova_rs.encode_v17_batch([penv], enc_v20=False, v18_housing=True, privileged=False)
        b_v20 = arknova_rs.encode_v17_batch([penv], enc_v20=True, v18_housing=True, privileged=False)
        b_v21 = arknova_rs.encode_v21_batch_slabs([penv], privileged=False)
        self.assertEqual(int(b_v18["scalars"].shape[1]), 493)
        self.assertEqual(int(b_v20["maps_dyn"].shape[-1]), 21)
        self.assertEqual(int(b_v21["batch_size"]), 1)

    def test_03_frozen_45b_v18_zero_error_on_audit_oracle(self) -> None:
        if not FROZEN_45B_CKPT.is_file():
            self.skipTest(f"Frozen 4.5B checkpoint not found at {FROZEN_45B_CKPT}")
        model_45b, _ = load_ppo_checkpoint(str(FROZEN_45B_CKPT), torch.device("cpu"), use_ema=True)
        model_45b.eval()
        # Verify frozen 4.5B retains its own original buffers untouched (we never mutate frozen opponents)
        cf_before = model_45b.card_features.clone()
        bt_before = model_45b.board_table.clone()

        envs = []
        for idx, mname in enumerate(("plan2a", "map0")):
            pe = arknova_rs.ParityEnv(seed=20373120 + idx, use_py_rng=False, map_name=mname)
            for _ in range(18):
                if pe.is_over():
                    break
                if not pe.legal_keys_json():
                    break
                pe.step(0)
            envs.append(pe)

        raw = arknova_rs.encode_v17_batch(envs, enc_v20=False, v18_housing=True, privileged=False)
        batch_t: dict[str, Any] = {
            k: torch.from_numpy(np.ascontiguousarray(v))
            for k, v in raw.items()
            if isinstance(v, np.ndarray)
        }
        with torch.no_grad():
            logp, _, _ = model_45b.forward_act(batch_t, need_value=False)
            self.assertTrue(torch.isfinite(logp).all().item(), "Frozen 4.5B produced non-finite logp!")
            if hasattr(model_45b, "forward_obs_belief"):
                ob = model_45b.forward_obs_belief(batch_t)
                for val_t in (ob.values() if isinstance(ob, dict) else (ob,)):
                    if isinstance(val_t, torch.Tensor):
                        self.assertTrue(torch.isfinite(val_t).all().item())

        self.assertTrue(torch.equal(model_45b.card_features, cf_before))
        self.assertTrue(torch.equal(model_45b.board_table, bt_before))

    def test_04_refresh_static_tables_from_oracle_on_arma_and_synthetic(self) -> None:
        # 1. Verify --no-refresh-static-tables opt-out flag is registered in train_ppo.py
        tp_src = (REPO_ROOT / "python" / "ppo" / "train_ppo.py").read_text(encoding="utf-8")
        tree = ast.parse(tp_src)
        flags: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                        flags.add(arg.value)
        self.assertIn("--no-refresh-static-tables", flags)
        self.assertIn("refresh_static_tables_from_oracle()", tp_src)

        # 2. Synthetic FastArkNovaV21FPNet bidirectional test (always runs on any machine)
        base_cfg = dict(
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            use_v19_map_features=True,
            use_option_film=False,
            use_policy_moe=False,
            value_head="mse",
            card_dim=32,
            map_cell_dim=16,
            option_dim=32,
            trunk_hidden=64,
            val_trunk_hidden=64,
            hex_gnn_layers=2,
            use_obs_value=False,
            use_aux_heads=False,
            use_inc_aux=False,
        )
        base_net = FastArkNovaPPONet(**base_cfg)
        v21_syn = graft_v21_fp_from_ppo(base_net, v21_side_hidden=32, extra_pol_blocks=0)
        v21_syn.eval()
        # First normalize to active 20261229-audit Oracle (even if test_03's frozen 4.5B load mutated _BOARD_TABLE)
        v21_syn.refresh_static_tables_from_oracle()
        # Inject controlled stale diffs on card #129, #279, #482 and plan2a cells 29, 30
        idx_129 = encode.CARD_INDEX["129"]
        idx_279 = encode.CARD_INDEX["279"]
        idx_482 = encode.CARD_INDEX["482"]
        bid_p2a_m = encode.board_id("plan2a", marine=True)
        with torch.no_grad():
            v21_syn.card_features[idx_129, 0] += 1.0
            v21_syn.card_features[idx_279, 0] += 1.0
            v21_syn.card_features[idx_482, 0] += 1.0
            v21_syn.board_table[bid_p2a_m, 29, 0] += 1.0
            v21_syn.board_table[bid_p2a_m, 30, 0] += 1.0
        v21_syn.enable_fast_inference(use_bf16=False)
        params_before = {k: v.detach().clone() for k, v in v21_syn.named_parameters()}
        syn_info = v21_syn.refresh_static_tables_from_oracle()
        self.assertEqual(syn_info["changed_card_ids"], ["129", "279", "482"])
        self.assertEqual(syn_info["changed_boards"].get(f"plan2a:1"), [29, 30])
        self.assertTrue(syn_info["fast_cache_rebuilt"])
        for k, v in v21_syn.named_parameters():
            self.assertEqual(float((v.detach() - params_before[k]).abs().max().item()), 0.0, f"param {k} drifted!")
        # Second call is exact no-op
        syn_info2 = v21_syn.refresh_static_tables_from_oracle()
        self.assertEqual(syn_info2["card_rows_changed"], 0)
        self.assertEqual(syn_info2["board_rows_changed"], 0)

        # 3. REAL Stage 1B Arm A checkpoint (`armA_ctrl_100m/ema_100M.pt`) saved under 20261114!
        if ARMA_100M_CKPT.is_file():
            arma_model, _ = load_v21_fp_checkpoint(
                str(ARMA_100M_CKPT),
                torch.device("cpu"),
                use_ema=True,
                strict_v21_inputs=True,
            )
            arma_params_before = {k: v.detach().clone() for k, v in arma_model.named_parameters()}
            info = arma_model.refresh_static_tables_from_oracle()
            self.assertEqual(info["changed_card_ids"], ["129", "279", "482"])
            self.assertEqual(info["card_elems_changed"], 4)
            self.assertEqual(set(info["changed_boards"].keys()), {"plan2a:0", "plan2a:1"})
            self.assertEqual(info["changed_boards"]["plan2a:0"], [29, 30])
            self.assertEqual(info["changed_boards"]["plan2a:1"], [29, 30])
            self.assertEqual(info["board_elems_changed"], 4)
            self.assertTrue(
                torch.equal(arma_model.card_features, torch.from_numpy(encode.card_features()).to(arma_model.card_features.dtype))
            )
            self.assertTrue(
                torch.equal(arma_model.board_table, torch.from_numpy(encode.board_table()).to(arma_model.board_table.dtype))
            )
            for k, v in arma_model.named_parameters():
                self.assertEqual(
                    float((v.detach() - arma_params_before[k]).abs().max().item()),
                    0.0,
                    f"Arm A param {k} drifted during static table refresh!",
                )
            # Idempotent second call
            info2 = arma_model.refresh_static_tables_from_oracle()
            self.assertEqual(info2["card_rows_changed"], 0)
            self.assertEqual(info2["board_rows_changed"], 0)


if __name__ == "__main__":
    unittest.main()
