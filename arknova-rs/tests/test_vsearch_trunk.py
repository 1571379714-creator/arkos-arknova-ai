#!/usr/bin/env python3
"""CPU E2E unit tests for Plan C Phase 1: unfrozen 5.37M `vsearch_trunk`."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

RS_ROOT = Path(__file__).resolve().parents[1]
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-marine-draft-20261114",
    )
)
for p in (str(RS_ROOT / "py_ext"), str(RS_ROOT), str(ORACLE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from python.ppo.model_ppo import (
    FastArkNovaPPONet,
    VSEARCH_PREFIXES,
    export_vsearch_trunk_as_base_world,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    strip_obs_belief_to_vobs_only,
)
from python.ppo.train_vsearch_trunk import (
    build_vsearch_trunk_model,
    harvest_vin_trajectories,
    load_vin_shards,
    save_vin_shard,
)

CKPT_45B_MH = Path("/root/arknova-rs-v6/runs/arkos20_m0_45b_belief_local/ema_45b_multihead.pt")


class TestVSearchTrunk(unittest.TestCase):
    def test_01_build_step0_and_e2e_cpu_train_promote(self) -> None:
        self.assertTrue(CKPT_45B_MH.is_file(), f"Missing {CKPT_45B_MH}")
        dev = torch.device("cpu")
        net, _meta = build_vsearch_trunk_model(CKPT_45B_MH, dev, use_ema=True)
        self.assertTrue(net.use_vsearch_head)
        self.assertTrue(net.vsearch_use_trunk)
        self.assertIsNotNone(net.vsearch_trunk)
        self.assertIsNone(net.vsearch_res_mlp)

        train_params = [p for n, p in net.named_parameters() if p.requires_grad]
        train_names = [n for n, p in net.named_parameters() if p.requires_grad]
        self.assertTrue(all(n.startswith(VSEARCH_PREFIXES) for n in train_names))
        self.assertEqual(sum(p.numel() for p in train_params), 5371522)

        # Live CPU 2-game greedy v_in harvest
        data, sb, spk, stats = harvest_vin_trajectories(
            net,
            dev,
            preset="greedy",
            n_games=2,
            batch_games=2,
            seed_base=20290001,
            map_pool=["map0"],
            num_threads=2,
            max_batch_size=64,
            sample_stride=2,
            vsearch_buf_cap=4096,
            use_bf16=False,
            cuda_graph=False,
            label="UNIT",
        )
        self.assertGreater(stats["samples"], 10)
        self.assertEqual(stats["v_in_dim"], 3848)
        self.assertIsNotNone(sb)

        # Exact 0.00e+00 Step-0 parity on forward_value
        net.eval()
        with torch.no_grad():
            bw, bm = net.forward_value(sb, pack_len=spk, use_vsearch=False)
            vw, vm = net.forward_value(sb, pack_len=spk, use_vsearch=True)
            self.assertEqual(float((bw - vw).abs().max().item()), 0.0)
            self.assertEqual(float((bm - vm).abs().max().item()), 0.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shard_p = td_p / "unit_vin.npz"
            out_ckpt = td_p / "vsearch_trunk.pt"
            out_prom = td_p / "promoted.pt"
            out_json = td_p / "report.json"
            save_vin_shard(shard_p, data, meta_info=stats, sample_batch=sb, sample_pk=spk)

            loaded, sb2, spk2, _ = load_vin_shards([shard_p], dev, expected_vin_dim=3848)
            self.assertEqual(len(loaded["z_win"]), len(data["z_win"]))
            self.assertIsNotNone(sb2)

            # Run CLI train mode on CPU (2 tiny epochs)
            cmd = [
                sys.executable,
                str(RS_ROOT / "python/ppo/train_vsearch_trunk.py"),
                "--ckpt",
                str(CKPT_45B_MH),
                "--search-shards",
                str(shard_p),
                "--val-search-shards",
                str(shard_p),
                "--out",
                str(out_ckpt),
                "--out-promoted",
                str(out_prom),
                "--out-json",
                str(out_json),
                "--epochs",
                "2",
                "--steps-per-epoch",
                "2",
                "--batch-size",
                "16",
                "--lr",
                "1e-4",
                "--anchor-l2-coef",
                "0.01",
                "--device",
                "cpu",
                "--no-bf16",
                "--no-gpu-lock",
                "--seed",
                "20290010",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(out_ckpt.is_file())
            self.assertTrue(out_prom.is_file())

            # Reload trained vsearch_trunk ckpt & verify promoted export exact parity
            trained, _ = load_ppo_checkpoint(out_ckpt, dev, use_ema=True)
            prom, _ = load_ppo_checkpoint(out_prom, dev, use_ema=False)
            src, _ = load_ppo_checkpoint(CKPT_45B_MH, dev, use_ema=True)

            with torch.no_grad():
                tw_vs, tm_vs = trained.forward_value(sb, pack_len=spk, use_vsearch=True)
                tw_base, tm_base = trained.forward_value(sb, pack_len=spk, use_vsearch=False)
                pw, pm = prom.forward_value(sb, pack_len=spk)
                sw, sm = src.forward_value(sb, pack_len=spk)
                # Base world in trained == original 4.5B (0.00e+00)
                self.assertEqual(float((tw_base - sw).abs().max().item()), 0.0)
                # Promoted base world == trained use_vsearch=True (0.00e+00)
                self.assertEqual(float((pw - tw_vs).abs().max().item()), 0.0)
                self.assertEqual(float((pm - tm_vs).abs().max().item()), 0.0)
                # Training actually moved vsearch_trunk away from base
                self.assertGreater(float((tw_vs - tw_base).abs().max().item()), 1e-6)
                # V_obs untouched (0.00e+00)
                o_src, _ = src.forward_value(sb, pack_len=spk, obs_only=True)
                o_prom, _ = prom.forward_value(sb, pack_len=spk, obs_only=True)
                self.assertEqual(float((o_src - o_prom).abs().max().item()), 0.0)

            # Stripping to 18793 vobs-only works cleanly
            stripped = strip_obs_belief_to_vobs_only(trained, device=dev)
            self.assertFalse(getattr(stripped, "use_vsearch_head", False))
            self.assertIsNone(getattr(stripped, "vsearch_trunk", None))


    def test_02_enc_v20_pub_history_step0_and_e2e_cpu_train_promote(self) -> None:
        """RT-02: Verify init_vsearch_from_base copies value_trunk_v20_side -> vsearch_v20_side
        (exact 0.0 Step-0 parity even with non-zero side weights!) and train_vsearch_trunk E2E on enc_v20+pub_history!"""
        torch.manual_seed(19)
        dev = torch.device("cpu")
        base_v20 = FastArkNovaPPONet(
            encoder_version=18,
            set_encoder="set_film",
            set_attention=1,
            set_queries=8,
            card_dim=32,
            word_dim=16,
            state_dim=64,
            option_dim=32,
            pol_hidden=32,
            trunk_hidden=64,
            trunk_blocks=1,
            val_trunk_hidden=64,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            value_head="mse",
            privileged_value=True,
            use_obs_value=False,
            enc_v20=True,
            use_v20_public_history=True,
        ).eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(77)
            base_v20.value_trunk_v20_side[-1].weight.copy_(
                torch.randn(base_v20.value_trunk_v20_side[-1].weight.shape, generator=g) * 0.10
            )
            base_v20.value_trunk_v20_side[-1].bias.fill_(0.05)

        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            base_p = td / "base_v20.pt"
            save_ppo_checkpoint(base_p, base_v20)

            net, _ = build_vsearch_trunk_model(base_p, dev, use_ema=False)
            self.assertIsNotNone(net.vsearch_v20_side)

            data, sample_batch, sample_pk, _stats = harvest_vin_trajectories(
                net,
                dev,
                preset="greedy",
                n_games=2,
                batch_games=2,
                seed_base=20278820,
                map_pool=["map0"],
                num_threads=2,
                max_batch_size=128,
                sample_stride=4,
                vsearch_buf_cap=512,
                use_bf16=False,
                cuda_graph=False,
                label="V20_UNIT",
            )
            self.assertIn("v20_global", data)
            self.assertIn("pub_history", data)
            self.assertIsNotNone(sample_batch)
            assert sample_batch is not None
            self.assertIn("v20_global", sample_batch)
            self.assertIn("pub_history", sample_batch)

            with torch.no_grad():
                bw, bm = net.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=False)
                vw, vm = net.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=True)
                self.assertEqual(float((bw - vw).abs().max().item()), 0.0)
                self.assertEqual(float((bm - vm).abs().max().item()), 0.0)

            with torch.no_grad():
                net.vsearch_v20_side[-1].weight.add_(0.03)
                vw2, vm2 = net.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=True)
            promoted = export_vsearch_trunk_as_base_world(net).eval()
            with torch.no_grad():
                pw, pm = promoted.forward_value(sample_batch, pack_len=sample_pk, use_vsearch=False)
                self.assertLess(float((vw2 - pw).abs().max().item()), 1e-6)
                self.assertLess(float((vm2 - pm).abs().max().item()), 1e-6)

if __name__ == "__main__":
    unittest.main(verbosity=2)
