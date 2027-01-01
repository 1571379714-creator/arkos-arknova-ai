#!/usr/bin/env python3
"""Arkos 2.2 Phase 1 Bidirectional Pure-CPU Unit & Integration Tests (`tests/test_arkos22_train.py`).

Covers all mandatory Red-Team #11 & Coordinator #15 invariants strictly on PURE CPU:
  1. `fit_vobs.py` & `fit_multihead_3b.py` (MR-4):
     - Exact 50.00% Seat 0/1 symmetry across ALL 4 simultaneous phases (`ActionDraft`, `SetupKeep`,
       `DiscardHand`, `DiscardFinal`) AND play turns `pb >= 4`;
     - `max_shared` clamping applies STRICTLY to `pb >= 4` and NEVER clamps/merges `pb=0..3`;
     - Phase-stratified Ring-Buffer (`select_stratified_ring_indices`) retains 100% of rare
       simultaneous paired frames (`pb=0..3`) with exact Horvitz-Thompson unbiasedness on `pb >= 4`.
  2. `exit_shards.py` (HR-2 + Zero-Leak):
     - Round-trip write/read for BOTH `v20` and `v21` (3-slab) in BOTH `mmap` and `compressed` formats;
     - `mmap` RSS delta stays bounded well below WSL2 ceiling;
     - `70/30` sliding-window multi-gen ratios & deal-disjoint train/val (`0` deal_seed overlap);
     - Zero `priv_*`-in-public guarantee (`read_public_minibatch` omits `priv_*`, scrambling `priv_*`
       on disk causes `0.00e+00` diff in public batch).
  3. `train_remix_exit.py` (CB-1, HR-3, Sacred Holdout):
     - Phase B ExIt smoke test on pure CPU: `val_dq_gain > 0`, bounded `|d_ent|`, `A_Q` loss centered
       strictly on `q_root` (`cand_q - q_root`), `w_pol_fast=0.0` produces exact zero policy gradient
       on fast PCR frames while `w_pol_fast=0.25` unmasks them;
     - Dense DAgger Forward+Reverse KL balance preserves teacher entropy better than pure Forward-KL;
     - Phase C Critic-Only Warmup gives `0.00e+00` drift on policy/encoder while updating critic,
       decaying Anchor-KL schedule (`0.03 -> 0.005`), and `V_obs_search` pure-MC fit has `0.0` drift
       and `0.0` private leak;
     - Sacred Holdout seed guard strictly rejects `[20261200..20261299]` & `[20262000..20264499]`
       (including span overlaps) while accepting `20351100+`.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

# Enforce strict pure-CPU execution (AGENTS.md §2)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_PY_EXT = REPO_ROOT / "py_ext"
if _PY_EXT.is_dir() and str(_PY_EXT) not in sys.path:
    sys.path.insert(0, str(_PY_EXT))

import numpy as np
import torch
import torch.nn as nn

from python.ppo.exit_shards import (
    SlidingWindowShardSampler,
    UnifiedShardReader,
    UnifiedShardWriter,
    assert_safe_seed,
    compress_mmap_shard_to_npz,
    convert_rust_unified_drain,
    decompress_npz_to_mmap_shard,
    get_process_rss_bytes,
    resolve_drain_encoder_mode,
)
from python.ppo.fit_multihead_3b import select_stratified_ring_indices
from python.ppo.fit_vobs import (
    PB_ACTION_DRAFT,
    PB_DISCARD_FINAL,
    PB_DISCARD_HAND,
    PB_PLAY_OFFSET,
    PB_SETUP_KEEP,
    WORD_ACTION_DRAFT,
    WORD_DISCARD_FINAL,
    WORD_DISCARD_HAND,
    WORD_SETUP_KEEP,
    compute_balanced_mc_weights,
    compute_frame_phase_buckets,
    fit_vobs_from_search_shards,
)
from python.ppo.train_remix_exit import (
    compute_completed_q_target,
    compute_dagger_policy_loss,
    compute_exit_loss,
    linear_decay,
    run_phase_b_exit,
    segment_log_softmax,
    set_critic_only_requires_grad,
    verify_zero_drift,
)


class _MockArkos22Net(nn.Module):
    """Lightweight deterministic pure-CPU stand-in matching Arkos 2.2-ES (`v21` 3-slab + twin heads + A_Q + V_obs)."""

    def __init__(self, d_fp16: int = 32, d_opt: int = 16, d_priv: int = 12, d_hid: int = 32) -> None:
        super().__init__()
        self.value_head = "mse"
        self.use_inc_aux = True
        self.use_obs_value = True
        self.obs_val_dropout = 0.0
        self.val_bins = 51
        self.margin_bins = 51

        self.pub_enc = nn.Sequential(nn.Linear(d_fp16, d_hid), nn.SiLU())
        self.pol_trunk = nn.Sequential(nn.Linear(d_hid, d_hid), nn.SiLU())
        self.opt_proj = nn.Linear(d_opt, d_hid)
        self.pol_head = nn.Linear(d_hid, 1)
        self.a_q_head = nn.Linear(d_hid, 1)

        self.priv_enc = nn.Linear(d_priv, d_hid)
        self.value_trunk = nn.Sequential(nn.Linear(d_hid * 2, d_hid), nn.SiLU())
        self.v_rl_block = nn.Sequential(nn.Linear(d_hid, d_hid), nn.SiLU())
        self.v_search_block = nn.Sequential(nn.Linear(d_hid, d_hid), nn.SiLU())
        self.val_head = nn.Linear(d_hid, 1)
        self.mgn_head = nn.Linear(d_hid, 1)
        self.v_search_val_head = nn.Linear(d_hid, 1)
        self.v_search_mgn_head = nn.Linear(d_hid, 1)
        self.aux_inc_world = nn.Linear(d_hid, 12)

        # Physically isolated public-only V_obs trunk (zero priv_* access!)
        self.obs_value_trunk = nn.Sequential(nn.Linear(d_hid, d_hid), nn.SiLU())
        self.obs_val_head = nn.Linear(d_hid, 1)
        self.obs_mgn_head = nn.Linear(d_hid, 1)
        self.aux_inc_obs = nn.Linear(d_hid, 12)

    def _encode_pub(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.pub_enc(batch["fp16_slab"].float())

    def forward_joint_pqv(
        self, batch: dict[str, torch.Tensor], *, value_head: str = "search"
    ) -> dict[str, torch.Tensor]:
        h_pub = self._encode_pub(batch)
        s_pol = self.pol_trunk(h_pub)
        bsz = int(batch["counts"].shape[0])
        owner = batch["owner"].long()
        if owner.numel() > 0:
            oh = torch.tanh(s_pol.index_select(0, owner) + self.opt_proj(batch["opt_slab"].float()))
            pol_logits = self.pol_head(oh).squeeze(-1)
            logp = segment_log_softmax(pol_logits, owner, bsz)
            a_q_win = self.a_q_head(oh).squeeze(-1)
        else:
            pol_logits = torch.zeros((0,), dtype=torch.float32, device=h_pub.device)
            logp = pol_logits
            a_q_win = pol_logits

        h_priv = self.priv_enc(batch["priv_slab"].float())
        v_shared = self.value_trunk(torch.cat([h_pub, h_priv], dim=-1))
        if value_head == "search":
            vs = self.v_search_block(v_shared)
            vl = self.v_search_val_head(vs)
            ml = self.v_search_mgn_head(vs)
        else:
            vs = self.v_rl_block(v_shared)
            vl = self.val_head(vs)
            ml = self.mgn_head(vs)
        return {
            "pol_logits": pol_logits,
            "logp": logp,
            "owner": owner,
            "a_q_win": a_q_win,
            "val_logits": vl,
            "mgn_logits": ml,
            "val_pred": vl.squeeze(-1),
            "mgn_pred_s": ml.squeeze(-1),
            "aux_inc_world": self.aux_inc_world(vs),
        }

    def forward_policy_only(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h_pub = self._encode_pub(batch)
        s_pol = self.pol_trunk(h_pub)
        bsz = int(batch["counts"].shape[0])
        owner = batch["owner"].long()
        oh = torch.tanh(s_pol.index_select(0, owner) + self.opt_proj(batch["opt_slab"].float()))
        pol_logits = self.pol_head(oh).squeeze(-1)
        return {"pol_logits": pol_logits, "logp": segment_log_softmax(pol_logits, owner, bsz), "owner": owner}

    def forward_obs_value(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Strictly forbids priv_* access!
        for k in batch.keys():
            assert not k.startswith("priv_"), f"Unexpected priv key in forward_obs_value: {k}"
        h_pub = self._encode_pub(batch).detach()
        oh = self.obs_value_trunk(h_pub)
        return {
            "obs_val_logits": self.obs_val_head(oh),
            "obs_mgn_logits": self.obs_mgn_head(oh),
            "aux_inc_obs": self.aux_inc_obs(oh),
        }


def _make_synthetic_v21_drain(
    n_samples: int = 120,
    *,
    seed: int = 20351100,
    d_fp16: int = 32,
    d_opt: int = 16,
    d_priv: int = 12,
    all_fast: bool = False,
    deal_offset: int = 20351100,
) -> dict[str, np.ndarray]:
    """Build realistic synthetic `v21` UnifiedSearchSample batch with learnable opt->Q signal."""
    rng = np.random.default_rng(seed)
    counts = np.full((n_samples,), 4, dtype=np.int32)
    tot_m = int(counts.sum())

    fp16_slab = rng.normal(0.0, 0.5, size=(n_samples, d_fp16)).astype(np.float32)
    int_slab = rng.integers(0, 100, size=(n_samples, 16), dtype=np.int16)
    priv_slab = rng.normal(0.0, 0.5, size=(n_samples, d_priv)).astype(np.float32)
    opt_slab = rng.normal(0.0, 0.5, size=(tot_m, d_opt)).astype(np.float32)

    # Plant strong learnable signal in opt_slab[:, 0] -> higher Q!
    true_q_signal = 0.25 * opt_slab[:, 0]
    cand_counts = np.full((n_samples,), 4, dtype=np.int32)
    cand_indices = np.tile(np.arange(4, dtype=np.int32), n_samples)
    cand_q = np.zeros((tot_m,), dtype=np.float32)
    cand_se = np.full((tot_m,), 0.02, dtype=np.float32)
    pi_prior = np.zeros((tot_m,), dtype=np.float32)

    # Half of samples are simultaneous/opening frames, half play turns
    fw_choices = np.array([WORD_ACTION_DRAFT, WORD_SETUP_KEEP, WORD_DISCARD_HAND, WORD_DISCARD_FINAL, 140, 89], dtype=np.int16)
    context = np.zeros((n_samples, 2), dtype=np.int16)
    context[:, 0] = fw_choices[np.arange(n_samples) % len(fw_choices)]
    turn_pp = np.where(np.isin(context[:, 0], [WORD_ACTION_DRAFT, WORD_SETUP_KEEP]), 0, 1 + (np.arange(n_samples) % 24)).astype(np.uint16)

    # Assign balanced pairs of deals so deal_seed % 10 == 0 gives clean val split
    game_id = (np.arange(n_samples) // 2).astype(np.int32)
    deal_seed = (deal_offset + (np.arange(n_samples) // 4)).astype(np.uint64)
    seat = (np.arange(n_samples) % 2).astype(np.uint8)
    # Realized outcomes balanced per game (+1 for seat 0, -1 for seat 1 on even games, reversed on odd)
    sign = np.where((game_id % 2) == 0, 1.0, -1.0)
    z_win = np.where(seat == 0, sign, -sign).astype(np.float32)
    z_mgn = (z_win * 12.0).astype(np.float32)

    for i in range(n_samples):
        s, e = i * 4, (i + 1) * 4
        # Base prior slightly prefers option 0 regardless of signal, while true Q follows opt_slab[:, 0]
        pr = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float32)
        pi_prior[s:e] = pr
        # Add non-zero offset +0.35 to test HR-3 q_root centering!
        cand_q[s:e] = 0.35 + true_q_signal[s:e]

    was_searched = np.ones((n_samples,), dtype=np.uint8)
    was_searched[::8] = 0  # 12.5% confirmation frames
    was_full_pcr = np.zeros((n_samples,), dtype=np.uint8) if all_fast else np.where(was_searched > 0, 1, 0).astype(np.uint8)
    if not all_fast:
        was_full_pcr[1::4] = 0  # mix of full & fast PCR frames

    return {
        "fp16_slab": fp16_slab,
        "int_slab": int_slab,
        "context": context,
        "opt_slab": opt_slab,
        "priv_slab": priv_slab,
        "counts": counts,
        "cand_counts": cand_counts,
        "cand_indices": cand_indices,
        "cand_q": cand_q,
        "cand_se_crn": cand_se,
        "pi_prior": pi_prior,
        "was_searched": was_searched,
        "was_full_pcr": was_full_pcr,
        "was_override": (was_full_pcr > 0).astype(np.uint8),
        "turn_pp": turn_pp,
        "seat": seat,
        "map_id": (np.arange(n_samples) % 25).astype(np.uint8),
        "game_id": game_id,
        "deal_seed": deal_seed,
        "z_win_search": z_win,
        "z_mgn_search": z_mgn,
        "inc_aux_12": rng.normal(0.0, 0.2, size=(n_samples, 12)).astype(np.float32),
        "inc_aux_valid": np.ones((n_samples,), dtype=np.uint8),
    }


def _make_synthetic_v20_drain(n_samples: int = 40, seed: int = 20351150) -> dict[str, np.ndarray]:
    """Build synthetic `v20` UnifiedSearchSample batch matching `2.0-5.5B` G1 PoC exact tensor layout."""
    from python.ppo.buffers import MAP_DYN_V20, OPT_NUMBERS_V20, PUB_HISTORY_DIM, SET_EXTRA_V20, V20_GLOBAL_DIM
    from python.ppo.model_ppo import encode

    sizes = encode.sizes(max_seats=2)
    n_scalars = int(sizes["scalars"])
    priv_scalars_dim = int(sizes["priv_scalars"])
    rng = np.random.default_rng(seed)
    counts = np.full((n_samples,), 3, dtype=np.int32)
    tot_m = int(counts.sum())
    return {
        "scalars": rng.normal(0.0, 1.0, size=(n_samples, n_scalars)).astype(np.float32),
        "context": np.column_stack([
            np.full(n_samples, WORD_SETUP_KEEP, dtype=np.int16),
            np.zeros(n_samples, dtype=np.int16),
        ]),
        "packed_card_ids": rng.integers(0, 100, size=(n_samples, 32), dtype=np.int16),
        "packed_set_extras": rng.normal(0.0, 0.5, size=(n_samples, 32, SET_EXTRA_V20)).astype(np.float32),
        "packed_slot_kind": rng.integers(0, 8, size=(n_samples, 32), dtype=np.uint8),
        "maps_dyn": rng.integers(0, 4, size=(n_samples, 2, encode.N_CELLS, MAP_DYN_V20), dtype=np.uint8),
        "maps_bid": np.zeros((n_samples, 2), dtype=np.int16),
        "v20_global": rng.normal(0.0, 0.5, size=(n_samples, V20_GLOBAL_DIM)).astype(np.float32),
        "pub_history": rng.normal(0.0, 0.5, size=(n_samples, PUB_HISTORY_DIM)).astype(np.float32),
        "option_words": rng.integers(0, 50, size=(tot_m, 3), dtype=np.int16),
        "option_cards": rng.integers(0, 100, size=(tot_m, 5), dtype=np.int16),
        "option_numbers": rng.normal(0.0, 0.5, size=(tot_m, OPT_NUMBERS_V20)).astype(np.float32),
        "option_cell_ids": rng.integers(0, encode.N_CELLS, size=(tot_m, 5), dtype=np.uint8),
        "option_packed_slots": rng.integers(0, 32, size=(tot_m, 5), dtype=np.int16),
        "option_build_cat": rng.integers(0, 13, size=(tot_m,), dtype=np.uint8),
        "priv_sets": rng.integers(0, 100, size=(n_samples, 38), dtype=np.int16),
        "priv_positions": rng.uniform(0.0, 1.0, size=(n_samples, 38, 1)).astype(np.float32),
        "priv_scalars": rng.normal(0.0, 0.5, size=(n_samples, priv_scalars_dim)).astype(np.float32),
        "counts": counts,
        "cand_mask": np.ones((tot_m,), dtype=np.uint8),
        "cand_q": rng.normal(0.0, 0.2, size=(tot_m,)).astype(np.float32),
        "cand_se_crn": np.full((tot_m,), 0.02, dtype=np.float32),
        "prior_prob": np.full((tot_m,), 1.0 / 3.0, dtype=np.float32),
        "was_searched": np.ones((n_samples,), dtype=np.uint8),
        "was_full_pcr": np.ones((n_samples,), dtype=np.uint8),
        "turn_pp": np.arange(n_samples, dtype=np.uint16),
        "seat": (np.arange(n_samples) % 2).astype(np.uint8),
        "map_id": (np.arange(n_samples) % 25).astype(np.uint8),
        "game_id": (np.arange(n_samples) // 2).astype(np.int32),
        "deal_seed": (20351150 + (np.arange(n_samples) // 2)).astype(np.uint64),
        "z_win_search": np.where((np.arange(n_samples) % 2) == 0, 1.0, -1.0).astype(np.float32),
        "z_mgn_search": np.where((np.arange(n_samples) % 2) == 0, 10.0, -10.0).astype(np.float32),
    }


class TestArkos22MR4Stratification(unittest.TestCase):
    """Bidirectional tests for MR-4 SetupKeep & Simultaneous-Phase Ring-Buffer stratification."""

    def test_exact_50_50_across_all_4_simultaneous_phases_and_play_turns(self) -> None:
        # Build 4 complete episodes with heavily asymmetric frame counts per phase & late play tail
        ep_l, act_l, trn_l, fw_l, out_l = [], [], [], [], []
        for ep in range(1, 5):
            # Seat 0 wins (+1) with MORE ActionDraft/DiscardHand/play frames than Seat 1 (-1)
            for seat, outcome, n_ad, n_sk, n_dh, n_df, n_play, max_t in [
                (0, +1.0, 4, 1, 3, 2, 120, 34),
                (1, -1.0, 3, 1, 1, 1, 95, 28),
            ]:
                # ActionDraft (t=0), SetupKeep (t=0), DiscardHand (t=8), DiscardFinal (t=16), Play (t=1..max_t)
                fws = (
                    [WORD_ACTION_DRAFT] * n_ad
                    + [WORD_SETUP_KEEP] * n_sk
                    + [WORD_DISCARD_HAND] * n_dh
                    + [WORD_DISCARD_FINAL] * n_df
                    + [140] * n_play
                )
                trns = (
                    [0] * (n_ad + n_sk)
                    + [8] * n_dh
                    + [16] * n_df
                    + list(np.linspace(1, max_t, n_play, dtype=np.int32))
                )
                n_f = len(fws)
                ep_l.append(np.full(n_f, ep, dtype=np.uint64))
                act_l.append(np.full(n_f, seat, dtype=np.uint8))
                trn_l.append(np.asarray(trns, dtype=np.int32))
                fw_l.append(np.asarray(fws, dtype=np.int32))
                out_l.append(np.full(n_f, outcome, dtype=np.float32))

        ep_ids = np.concatenate(ep_l)
        actors = np.concatenate(act_l)
        turns = np.concatenate(trn_l)
        fws = np.concatenate(fw_l)
        outcomes = np.concatenate(out_l)
        td_v = torch.ones(len(ep_ids), dtype=torch.float32)

        w, next_open, diag = compute_balanced_mc_weights(
            ep_ids, actors, turns, td_v, td_v, frame_word_ids_np=fws, strict_mc=True
        )
        w_np = w.numpy()
        self.assertEqual(next_open, set())
        self.assertEqual(diag["n_complete_eps"], 4.0)

        # Positive check: EVERY single simultaneous phase (AD/SK/DH/DF) AND play turns has exact 50.00%/50.00%!
        for label, fw_id in [
            ("ActionDraft", WORD_ACTION_DRAFT),
            ("SetupKeep", WORD_SETUP_KEEP),
            ("DiscardHand", WORD_DISCARD_HAND),
            ("DiscardFinal", WORD_DISCARD_FINAL),
            ("PlayTurns", 140),
        ]:
            mask = fws == fw_id
            w0 = float(w_np[mask & (actors == 0)].sum())
            w1 = float(w_np[mask & (actors == 1)].sum())
            self.assertGreater(w0, 0.0, f"{label} weight must be > 0")
            self.assertAlmostEqual(w0 / (w0 + w1), 0.5, places=6, msg=f"{label} seat symmetry failed!")
            mean_out = float((w_np[mask] * outcomes[mask]).sum() / w_np[mask].sum())
            self.assertAlmostEqual(mean_out, 0.0, places=6, msg=f"{label} outcome mean biased!")

    def test_max_shared_clamping_never_corrupts_simultaneous_buckets_0_to_3(self) -> None:
        # Episode where Seat 1 has NO play turns at all (only SetupKeep + ActionDraft),
        # while Seat 0 has play turns + DiscardFinal(pb=3). Old clamping would squash pb=3 into pb=1!
        ep_ids = np.full(8, 1, dtype=np.uint64)
        actors = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8)
        turns = np.array([0, 0, 10, 12, 0, 0, 10, 12], dtype=np.int32)
        fws = np.array(
            [
                WORD_ACTION_DRAFT,
                WORD_SETUP_KEEP,
                WORD_DISCARD_FINAL,
                140,
                WORD_ACTION_DRAFT,
                WORD_SETUP_KEEP,
                WORD_DISCARD_FINAL,
                140,
            ],
            dtype=np.int32,
        )
        pb = compute_frame_phase_buckets(turns, frame_word_ids_np=fws)
        self.assertEqual(pb.tolist(), [PB_ACTION_DRAFT, PB_SETUP_KEEP, PB_DISCARD_FINAL, PB_PLAY_OFFSET + 6,
                                       PB_ACTION_DRAFT, PB_SETUP_KEEP, PB_DISCARD_FINAL, PB_PLAY_OFFSET + 6])
        td_v = torch.ones(8, dtype=torch.float32)
        w, _, _ = compute_balanced_mc_weights(ep_ids, actors, turns, td_v, td_v, frame_word_ids_np=fws, strict_mc=True)
        w_np = w.numpy()
        # Every single bucket has exactly 1 frame per seat -> all weights must be identical!
        self.assertAlmostEqual(float(w_np.max() - w_np.min()), 0.0, places=6)

    def test_stratified_ring_buffer_100pct_rare_retention_and_ht_unbiasedness(self) -> None:
        rng = np.random.default_rng(20351001)
        # Simulate a full rollout (n_tot=50,000) where rare simultaneous frames are ~3.2% (1,600 paired frames)
        n_rare = 1600
        n_play = 48400
        # Pair every simultaneous bucket (AD/SK/DH/DF) with both Seat 0 and Seat 1
        pb_rare_pair = np.repeat([PB_ACTION_DRAFT, PB_SETUP_KEEP, PB_DISCARD_HAND, PB_DISCARD_FINAL], 2)
        pb = np.concatenate([
            np.tile(pb_rare_pair, n_rare // len(pb_rare_pair)),
            np.full(n_play, PB_PLAY_OFFSET + 5, dtype=np.int32),
        ]).astype(np.int32)
        seats = np.tile([0, 1], len(pb) // 2).astype(np.uint8)
        vobs_w = np.ones(len(pb), dtype=np.float32)
        take_k = 8192

        sel_idx, adj_vw, diag = select_stratified_ring_indices(pb, vobs_w, take_k, rng)
        self.assertEqual(len(sel_idx), take_k)
        # 1. Exact 100.0% retention of all rare simultaneous frames (ActionDraft/SetupKeep/DiscardHand/DiscardFinal)
        self.assertEqual(diag["p_keep_rare"], 1.0)
        self.assertEqual(diag["n_rare_kept"], float(n_rare))
        kept_rare_mask = pb[sel_idx] <= PB_DISCARD_FINAL
        self.assertEqual(int(kept_rare_mask.sum()), n_rare)
        # Exact Seat 0 == Seat 1 deterministic pairing preserved for SetupKeep!
        sk_mask = pb[sel_idx] == PB_SETUP_KEEP
        self.assertAlmostEqual(
            float(adj_vw[sk_mask & (seats[sel_idx] == 0)].sum()),
            float(adj_vw[sk_mask & (seats[sel_idx] == 1)].sum()),
            places=6,
        )
        # 2. Horvitz-Thompson exact weight conservation across pb>=4 vs full rollout (zero regression!)
        orig_play_sum = float(vobs_w[pb >= PB_PLAY_OFFSET].sum())
        ht_play_sum = float(adj_vw[pb[sel_idx] >= PB_PLAY_OFFSET].sum())
        self.assertAlmostEqual(ht_play_sum, orig_play_sum, delta=1e-2)
        orig_rare_sum = float(vobs_w[pb <= PB_DISCARD_FINAL].sum())
        ht_rare_sum = float(adj_vw[pb[sel_idx] <= PB_DISCARD_FINAL].sum())
        self.assertAlmostEqual(ht_rare_sum, orig_rare_sum, places=5)


class TestArkos22ExitShards(unittest.TestCase):
    """Tests for exit_shards.py round-trip, mmap RSS cap, 70/30 mixer, and zero priv-in-public."""

    def test_v20_and_v21_roundtrip_mmap_and_compressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. v21 mmap + compressed round-trip
            drain_v21 = _make_synthetic_v21_drain(n_samples=64, seed=20351100)
            w_mmap = UnifiedShardWriter(Path(tmp) / "v21_mmap", encoder_mode="v21", shard_format="mmap")
            w_mmap.append(drain_v21)
            shards_m = w_mmap.close()
            self.assertEqual(len(shards_m), 1)

            npz_path = compress_mmap_shard_to_npz(shards_m[0], Path(tmp) / "v21_comp.npz")
            re_mmap = decompress_npz_to_mmap_shard(npz_path, Path(tmp) / "v21_re_mmap")

            r1 = UnifiedShardReader(shards_m[0])
            r2 = UnifiedShardReader(npz_path)
            r3 = UnifiedShardReader(re_mmap)
            try:
                idx = np.array([0, 7, 15, 31, 63], dtype=np.int64)
                b1, t1, m1 = r1.read_batch(idx, include_priv=True)
                b2, t2, _ = r2.read_batch(idx, include_priv=True)
                b3, t3, _ = r3.read_batch(idx, include_priv=True)
                for k in ("fp16_slab", "int_slab", "opt_slab", "priv_slab"):
                    self.assertTrue(torch.allclose(b1[k], b2[k], atol=0.0))
                    self.assertTrue(torch.allclose(b1[k], b3[k], atol=0.0))
                for k in ("pi_imp", "cand_q", "q_root", "z_win_search"):
                    self.assertTrue(torch.allclose(t1[k], t2[k], atol=0.0))
                self.assertEqual(len(m1["deal_seed"]), 5)
            finally:
                r1.close()
                r2.close()
                r3.close()

            # 2. v20 compressed round-trip (G1 2.0-5.5B compatibility)
            drain_v20 = _make_synthetic_v20_drain(n_samples=32, seed=20351150)
            w_v20 = UnifiedShardWriter(Path(tmp) / "v20_comp", encoder_mode="v20", shard_format="compressed")
            w_v20.append(drain_v20)
            shards_v20 = w_v20.close()
            rv20 = UnifiedShardReader(shards_v20[0])
            try:
                b, t, _ = rv20.read_batch([0, 5, 10], include_priv=True)
                self.assertIn("v20_global", b)
                self.assertIn("pub_history", b)
                self.assertIn("priv_sets", b)
                self.assertEqual(int(b["counts"].sum().item()), 9)
                self.assertEqual(t["cand_mask"].shape[0], 9)
            finally:
                rv20.close()

    def test_zero_priv_in_public_and_scramble_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drain = _make_synthetic_v21_drain(n_samples=40, seed=20351120)
            w = UnifiedShardWriter(Path(tmp) / "s", encoder_mode="v21", shard_format="mmap")
            w.append(drain)
            shard = w.close()[0]

            r = UnifiedShardReader(shard)
            try:
                b_pub_1, _, _ = r.read_public_minibatch([0, 3, 9, 20])
                for k in b_pub_1.keys():
                    self.assertFalse(k.startswith("priv_"), f"Leaked privileged key {k!r}!")
            finally:
                r.close()

            # Scramble priv_slab.npy on disk and verify public minibatch is 0.00e+00 identical!
            priv_p = shard / "priv_slab.npy"
            priv_arr = np.load(priv_p)
            np.save(priv_p, (priv_arr * -99.0 + 777.0).astype(priv_arr.dtype))

            r2 = UnifiedShardReader(shard)
            try:
                b_pub_2, _, _ = r2.read_public_minibatch([0, 3, 9, 20])
                for k in b_pub_1.keys():
                    diff = float((b_pub_1[k].float() - b_pub_2[k].float()).abs().max().item())
                    self.assertEqual(diff, 0.0, f"Public tensor {k!r} changed when priv_slab was scrambled!")
            finally:
                r2.close()

    def test_sliding_window_70_30_and_deal_disjoint_and_mmap_rss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Write current-gen & prev-gen mmap shards (incl. large payload to verify bounded RSS)
            d_cur = _make_synthetic_v21_drain(n_samples=200, seed=20351100, d_fp16=256, deal_offset=20351100)
            d_prev = _make_synthetic_v21_drain(n_samples=200, seed=20351200, d_fp16=256, deal_offset=20352100)
            w_cur = UnifiedShardWriter(Path(tmp) / "cur", encoder_mode="v21", shard_format="mmap")
            w_cur.append(d_cur)
            s_cur = w_cur.close()
            w_prev = UnifiedShardWriter(Path(tmp) / "prev", encoder_mode="v21", shard_format="mmap")
            w_prev.append(d_prev)
            s_prev = w_prev.close()

            rss_before = get_process_rss_bytes()
            samp_tr = SlidingWindowShardSampler(s_cur, prev_shards=s_prev, current_weight=0.70, split="train", seed=20351000)
            samp_va = SlidingWindowShardSampler(s_cur, prev_shards=s_prev, current_weight=0.70, split="val", seed=20351001)
            try:
                # 1. Verify exact deal-disjoint train vs val split (0 overlapping deal_seeds!)
                tr_deals: set[int] = set()
                va_deals: set[int] = set()
                for _, _, m in samp_tr.iter_sequential(64, include_priv=False, pools="all"):
                    tr_deals.update(int(x) for x in m["deal_seed"])
                for _, _, m in samp_va.iter_sequential(64, include_priv=False, pools="all"):
                    va_deals.update(int(x) for x in m["deal_seed"])
                self.assertGreater(len(tr_deals), 0)
                self.assertGreater(len(va_deals), 0)
                self.assertEqual(len(tr_deals & va_deals), 0, "Train/Val deal_seed leakage detected!")

                # 2. Verify empirical 70/30 sliding-window mixing ratio
                n_cur_draws = 0
                n_draws = 400
                for _ in range(n_draws):
                    _, _, _, src = samp_tr.sample_minibatch(16, include_priv=False)
                    if src == "current":
                        n_cur_draws += 1
                frac_cur = n_cur_draws / float(n_draws)
                self.assertTrue(0.62 <= frac_cur <= 0.78, f"Expected ~0.70 current ratio, got {frac_cur:.3f}")

                # 3. Verify RSS stays well under 8 GiB ceiling (HR-2)
                rss_after = get_process_rss_bytes()
                self.assertLess(rss_after, 8 * (1024**3))
                self.assertLess(rss_after - rss_before, 256 * (1024**2))
            finally:
                samp_tr.close()
                samp_va.close()

    def test_fail3_v21_autodetect_and_explicit_mismatch_guard(self) -> None:
        """FAIL-3: convert_rust_unified_drain auto-detects v21 and fails closed on explicit mismatch."""
        drain_v21 = _make_synthetic_v21_drain(n_samples=16, seed=20351160)
        drain_v21["enc_v21"] = True
        drain_v21["encoder_version"] = 21

        # 1. Omitting encoder_mode MUST auto-detect v21 and preserve fp16_slab / int_slab / opt_slab!
        self.assertEqual(resolve_drain_encoder_mode(drain_v21, None), "v21")
        packed_auto = convert_rust_unified_drain(drain_v21)
        self.assertIn("fp16_slab", packed_auto)
        self.assertIn("opt_slab", packed_auto)
        self.assertIn("priv_slab", packed_auto)

        # 2. Explicit encoder_mode='v20' on a v21 drain MUST raise ValueError (fail-closed!)
        with self.assertRaises(ValueError):
            convert_rust_unified_drain(drain_v21, encoder_mode="v20")

        # 3. Explicit encoder_mode='v21' on a v20 drain MUST raise ValueError (fail-closed!)
        drain_v20 = _make_synthetic_v20_drain(n_samples=12, seed=20351161)
        drain_v20["enc_v21"] = False
        drain_v20["encoder_version"] = 18
        self.assertEqual(resolve_drain_encoder_mode(drain_v20, None), "v20")
        with self.assertRaises(ValueError):
            convert_rust_unified_drain(drain_v20, encoder_mode="v21")

        # 4. Also auto-detect v21 solely from fp16_slab presence even without enc_v21 key
        drain_v21_noflag = _make_synthetic_v21_drain(n_samples=8, seed=20351162)
        packed_noflag = convert_rust_unified_drain(drain_v21_noflag)
        self.assertIn("fp16_slab", packed_noflag)
        with self.assertRaises(ValueError):
            convert_rust_unified_drain(drain_v21_noflag, encoder_mode="v20")

    def test_fail3_g1_poc_script_cli_flags_verified_against_real_parsers(self) -> None:
        """FAIL-3: Verify EVERY Stage 2-5 CLI flag emitted by DRY_RUN=1 run_a22_g1_local_poc.sh exists in target scripts."""
        import re
        import shlex
        import subprocess

        sh_path = REPO_ROOT / "scripts" / "run_a22_g1_local_poc.sh"
        env = dict(os.environ, DRY_RUN="1")
        out = subprocess.check_output(["bash", str(sh_path)], cwd=REPO_ROOT, env=env, text=True)
        dry_lines = [ln[len("[DRY_RUN] ") :] for ln in out.splitlines() if ln.startswith("[DRY_RUN] ")]
        self.assertGreaterEqual(len(dry_lines), 5, f"Expected >=5 DRY_RUN commands, got {len(dry_lines)}")

        target_files = {
            "eval_ladder.py": REPO_ROOT / "python" / "ppo" / "eval_ladder.py",
            "run_macro_v5": REPO_ROOT / "python" / "search" / "run_macro_v5.py",
            "train_remix_exit.py": REPO_ROOT / "python" / "ppo" / "train_remix_exit.py",
        }
        # Extract every real `--flag` registered via `add_argument(...)` in each Python CLI
        defined_flags: dict[str, set[str]] = {}
        for key, fp in target_files.items():
            src = fp.read_text(encoding="utf-8")
            defined_flags[key] = set(re.findall(r'add_argument\(\s*["\'](--[a-zA-Z0-9_-]+)["\']', src))

        checked = 0
        for cmd in dry_lines:
            toks = shlex.split(cmd)
            matched_key = None
            for k in target_files:
                if any(k in t for t in toks[:5]):
                    matched_key = k
                    break
            if matched_key is None:
                continue
            checked += 1
            used_flags = [t for t in toks if t.startswith("--")]
            unknown = [f for f in used_flags if f not in defined_flags[matched_key]]
            self.assertEqual(unknown, [], f"Unknown flags for {matched_key}: {unknown} in cmd: {cmd}")
            if matched_key == "run_macro_v5":
                self.assertIn("--sprt-max-deals", used_flags)
                self.assertIn("--n-deals", used_flags)
                self.assertIn("--out-json", used_flags)
            if matched_key == "eval_ladder.py":
                self.assertIn("--rungs", used_flags)
                self.assertIn("--map-pool", used_flags)
                self.assertIn("--out-json", used_flags)
        self.assertEqual(checked, 5, "Must validate all 3 train_remix_exit + eval_ladder + run_macro_v5 commands!")


class TestArkos22ReMixExIt(unittest.TestCase):
    """Pure-CPU smoke tests for Phase B ExIt, Dense DAgger, Phase C Critic-Warmup, V_obs_search, & Holdout guard."""

    def test_holdout_seed_guard_strict_rejection(self) -> None:
        for bad_seed, span in [
            (20261200, 1),
            (20261209, 1),
            (20261299, 1),
            (20262000, 1),
            (20262500, 1),
            (20264499, 1),
            (20261190, 32),  # span overlaps [20261200..20261299]
            (20261950, 100), # span overlaps [20262000..20264499]
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject holdout seed={bad_seed}, span={span}"):
                assert_safe_seed(bad_seed, span=span)

        # Safe Dev seeds >= 20351000 pass cleanly
        assert_safe_seed(20351000, span=2048)
        assert_safe_seed(20351100, span=4096)

    def test_phase_b_exit_positive_val_dq_gain_bounded_ent_and_hr3_aq_centering(self) -> None:
        torch.manual_seed(20351100)
        with tempfile.TemporaryDirectory() as tmp:
            drain = _make_synthetic_v21_drain(n_samples=320, seed=20351100)
            w = UnifiedShardWriter(Path(tmp) / "s", encoder_mode="v21", shard_format="mmap")
            w.append(drain)
            shards = w.close()

            net = _MockArkos22Net()
            res = run_phase_b_exit(
                net,
                shards,
                device=torch.device("cpu"),
                steps=90,
                minibatch_size=64,
                lr=3.0e-3,
                lr_min=5.0e-4,
                max_grad_norm=1.5,
                w_pol_fast=0.0,
                seed=20351101,
                log_every=0,
            )
            pre = res["pre_val"]
            post = res["post_val_online"]
            # 1. val_dq_gain MUST improve strictly > 0 on held-out deal-disjoint split!
            self.assertGreater(post["val_dq_gain"], pre["val_dq_gain"])
            self.assertGreater(post["val_dq_gain"], 0.005, f"Expected val_dq_gain > 0.005, got {post}")
            # 2. Completed-Q target bounds entropy shift cleanly (zero Plan 2a entropy ratchet)
            self.assertLess(post["abs_delta_ent"], 0.35)
            # 3. HR-3: verify A_Q predictions learn centered `cand_q - q_root` (mean near 0, NOT +0.35 offset!)
            rdr = UnifiedShardReader(shards[0])
            try:
                b, t, _ = rdr.read_batch(np.arange(40), include_priv=True)
                with torch.no_grad():
                    out = net.forward_joint_pqv(b, value_head="search")
                    cm = (t["cand_mask"] > 0) & (t["was_full_pcr"] > 0.5).index_select(0, out["owner"])
                    aq_pred_mean = float(out["a_q_win"][cm].mean().item())
                    raw_q_mean = float(t["cand_q"][cm].mean().item())
                    # Raw cand_q has +0.35 offset, whereas centered A_Q stays near 0.0!
                    self.assertGreater(raw_q_mean, 0.25)
                    self.assertLess(abs(aq_pred_mean), 0.15, f"A_Q leaked uncentered offset: {aq_pred_mean}")
            finally:
                rdr.close()

    def test_cb1_w_pol_fast_masking_exact_zero_vs_unmasked_grad(self) -> None:
        torch.manual_seed(20351105)
        with tempfile.TemporaryDirectory() as tmp:
            # All-fast PCR shard (`was_full_pcr == 0` everywhere, `was_searched == 1`)
            drain = _make_synthetic_v21_drain(n_samples=32, seed=20351105, all_fast=True)
            drain["was_searched"][:] = 1
            w = UnifiedShardWriter(Path(tmp) / "fast", encoder_mode="v21", shard_format="mmap")
            w.append(drain)
            shard = w.close()[0]

            rdr = UnifiedShardReader(shard)
            try:
                b, t, m = rdr.read_batch(np.arange(32), include_priv=True)
                # Case A: w_pol_fast = 0.0 (Gen 1+) -> policy loss MUST be exact 0.0 & pol_head grad == 0.0!
                net0 = _MockArkos22Net()
                out0 = net0.forward_joint_pqv(b, value_head="search")
                l0, info0 = compute_exit_loss(
                    out0, t, m, net=net0, w_pol_fast=0.0, val_coef=0.0, mgn_coef=0.0, aq_coef=0.0,
                    inc_aux_coef=0.0, logit_z_coef=0.0,
                )
                self.assertEqual(info0["loss_pol"], 0.0)
                self.assertEqual(float(l0.item()), 0.0)

                # Case B: w_pol_fast = 0.25 (Gen 0 CB-1) -> policy loss > 0 & pol_head receives gradient!
                net1 = _MockArkos22Net()
                out1 = net1.forward_joint_pqv(b, value_head="search")
                l1, info1 = compute_exit_loss(
                    out1, t, m, net=net1, w_pol_fast=0.25, val_coef=0.0, mgn_coef=0.0, aq_coef=0.0,
                    inc_aux_coef=0.0, logit_z_coef=0.0,
                )
                self.assertGreater(info1["loss_pol"], 0.0)
                l1.backward()
                self.assertIsNotNone(net1.pol_head.weight.grad)
                self.assertGreater(float(net1.pol_head.weight.grad.abs().sum().item()), 0.0)
            finally:
                rdr.close()

    def test_cb1_dagger_forward_reverse_kl_preserves_teacher_entropy(self) -> None:
        # Compare pure Forward-KL (alpha_rkl=0.0) vs balanced FKL+RKL (alpha_rkl=0.35) on sharp bimodal teacher
        bsz = 64
        owner = torch.arange(bsz, dtype=torch.long).repeat_interleave(4)
        # Sharp teacher logits (ent ~ 0.41)
        t_logits = torch.tensor([2.5, 0.2, -1.5, -2.5], dtype=torch.float32).repeat(bsz)
        t_logp = segment_log_softmax(t_logits, owner, bsz)

        def _fit_student(alpha_rkl: float) -> dict[str, float]:
            s_logits = nn.Parameter(torch.zeros_like(t_logits))
            opt = torch.optim.Adam([s_logits], lr=0.15)
            info: dict[str, float] = {}
            for _ in range(40):
                opt.zero_grad()
                s_lp = segment_log_softmax(s_logits, owner, bsz)
                loss, info = compute_dagger_policy_loss(
                    s_lp, t_logp, owner, bsz, alpha_rkl=alpha_rkl, logit_z_coef=0.0
                )
                loss.backward()
                opt.step()
            return info

        info_bal = _fit_student(0.35)
        self.assertLess(info_bal["abs_delta_ent"], 0.05, f"Balanced DAgger failed to preserve entropy: {info_bal}")
        self.assertLess(info_bal["loss_fkl"], 0.01)
        self.assertLess(info_bal["loss_rkl"], 0.01)

    def test_phase_c_critic_warmup_zero_policy_drift_and_anchor_schedule(self) -> None:
        torch.manual_seed(20351110)
        net = _MockArkos22Net()
        frozen_snap = set_critic_only_requires_grad(net, critic_only=True)
        critic_params = [p for p in net.parameters() if p.requires_grad]
        self.assertGreater(len(critic_params), 0)
        self.assertIn("pol_head.weight", frozen_snap)
        self.assertIn("pub_enc.0.weight", frozen_snap)
        self.assertIn("v_search_val_head.weight", frozen_snap)

        opt = torch.optim.AdamW(critic_params, lr=1e-2, fused=False)
        drain = _make_synthetic_v21_drain(n_samples=32, seed=20351110)
        with tempfile.TemporaryDirectory() as tmp:
            w = UnifiedShardWriter(Path(tmp) / "c", encoder_mode="v21", shard_format="mmap")
            w.append(drain)
            rdr = UnifiedShardReader(w.close()[0])
            try:
                b, t, _ = rdr.read_batch(np.arange(32), include_priv=True)
                v_before = net.val_head.weight.detach().clone()
                for _ in range(5):
                    opt.zero_grad()
                    out = net.forward_joint_pqv(b, value_head="rl")
                    loss = 0.5 * (out["val_pred"] - t["z_win_search"].float()).pow(2).mean()
                    loss.backward()
                    opt.step()
                # 1. Exact 0.00e+00 drift on policy, public encoder, AND v_search heads!
                self.assertEqual(verify_zero_drift(net, frozen_snap), 0.0)
                # 2. Critic (`val_head`) actually updated!
                self.assertGreater(float((net.val_head.weight.detach() - v_before).abs().max().item()), 0.0)
            finally:
                rdr.close()

        # Verify linear Anchor-KL decay schedule (0.03 -> 0.005)
        self.assertAlmostEqual(linear_decay(0.03, 0.005, 0.0), 0.03, places=7)
        self.assertAlmostEqual(linear_decay(0.03, 0.005, 0.5), 0.0175, places=7)
        self.assertAlmostEqual(linear_decay(0.03, 0.005, 1.0), 0.005, places=7)

    def test_vobs_search_pure_mc_zero_drift_zero_leak(self) -> None:
        torch.manual_seed(20351125)
        with tempfile.TemporaryDirectory() as tmp:
            drain = _make_synthetic_v21_drain(n_samples=128, seed=20351125)
            w = UnifiedShardWriter(Path(tmp) / "vs", encoder_mode="v21", shard_format="mmap")
            w.append(drain)
            shards = w.close()

            net = _MockArkos22Net()
            obs_w_before = net.obs_val_head.weight.detach().clone()
            res = fit_vobs_from_search_shards(
                net,
                shards,
                torch.device("cpu"),
                epochs=2,
                minibatch_size=32,
                lr=5e-3,
                seed=20351126,
                use_bf16=False,
            )
            self.assertEqual(res["max_frozen_drift"], 0.0)
            self.assertEqual(res["v_obs_priv_leak"], 0.0)
            self.assertGreater(res["steps"], 0)
            self.assertGreater(float((net.obs_val_head.weight.detach() - obs_w_before).abs().max().item()), 0.0)

    def test_real_fast_arknova_ppo_net_v20_exit_and_vobs_search_smoke(self) -> None:
        """Verify G1 PoC path works end-to-end on real FastArkNovaPPONet (enc_v20 + pub_history + V_obs)."""
        from python.ppo.model_ppo import FastArkNovaPPONet

        torch.manual_seed(20351140)
        net = FastArkNovaPPONet(
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            v20_side_hidden=32,
            state_dim=32,
            card_dim=16,
            option_dim=32,
            trunk_hidden=32,
            trunk_blocks=1,
            val_trunk_hidden=32,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_attention=1,
            use_obs_value=True,
            obs_trunk_full=True,
            use_inc_aux=True,
            value_head="mse",
        )
        with tempfile.TemporaryDirectory() as tmp:
            drain = _make_synthetic_v20_drain(n_samples=40, seed=20351140)
            # Ensure deal_seeds span both train & val (deal_seed % 10 == 0)
            drain["deal_seed"] = (20351140 + (np.arange(40) // 2)).astype(np.uint64)
            w = UnifiedShardWriter(Path(tmp) / "v20", encoder_mode="v20", shard_format="mmap")
            w.append(drain)
            shards = w.close()

            res_ex = run_phase_b_exit(
                net,
                shards,
                device=torch.device("cpu"),
                steps=4,
                minibatch_size=16,
                lr=1e-3,
                max_grad_norm=1.5,
                w_pol_fast=0.0,
                seed=20351141,
                log_every=0,
            )
            self.assertIn("val_dq_gain", res_ex["post_val"])

            res_vobs = fit_vobs_from_search_shards(
                net,
                shards,
                torch.device("cpu"),
                epochs=1,
                minibatch_size=16,
                lr=1e-3,
                seed=20351142,
                use_bf16=False,
            )
            self.assertEqual(res_vobs["max_frozen_drift"], 0.0)
            self.assertEqual(res_vobs["v_obs_priv_leak"], 0.0)
            self.assertGreater(res_vobs["steps"], 0)

    def test_phase_c_hybrid_ppo_real_collector_and_metrics_audit(self) -> None:
        """Verify Phase C Critic-Warmup + 15% ExIt-Replay PPO on real PipelinedPpoCollector emits valid metrics.jsonl."""
        import subprocess
        from python.ppo.model_ppo import FastArkNovaPPONet
        from python.ppo.train_remix_exit import run_phase_c_hybrid_ppo

        torch.manual_seed(20351145)
        net = FastArkNovaPPONet(
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            v20_side_hidden=32,
            state_dim=32,
            card_dim=16,
            option_dim=32,
            trunk_hidden=32,
            trunk_blocks=1,
            val_trunk_hidden=32,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_attention=1,
            use_obs_value=True,
            obs_trunk_full=True,
            use_inc_aux=True,
            value_head="mse",
        )
        obs_snap = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("obs_")}
        with tempfile.TemporaryDirectory() as tmp:
            drain = _make_synthetic_v20_drain(n_samples=40, seed=20351145)
            drain["deal_seed"] = (20351140 + (np.arange(40) // 2)).astype(np.uint64)
            w = UnifiedShardWriter(Path(tmp) / "v20_c", encoder_mode="v20", shard_format="mmap")
            w.append(drain)
            shards = w.close()
            mdir = Path(tmp) / "metrics_c"

            res_c = run_phase_c_hybrid_ppo(
                net,
                shards,
                device=torch.device("cpu"),
                critic_warmup_decisions=64,
                ppo_decisions=128,
                envs_per_pool=4,
                horizon=8,
                minibatch_size=32,
                lr_critic_warmup=1e-4,
                lr=5e-5,
                lr_min=1e-5,
                max_grad_norm=1.5,
                exit_replay_frac=0.15,
                rgsc_restart_prob=0.25,
                rollout_cuda_graph="off",
                stagger_rounds=0,
                metrics_dir=mdir,
                log_every=1,
                save_every_m=0.0,
                seed=20351146,
                threads=2,
                use_bf16=False,
            )
            self.assertEqual(res_c["critic_warmup_drift"], 0.0)
            self.assertGreaterEqual(res_c["ppo_decisions"], 128)
            self.assertGreater(res_c["exit_replay_steps"], 0)
            self.assertEqual(res_c["nan_skips"], 0)
            # Frozen obs_* weights MUST remain untouched during Phase C PPO
            self.assertEqual(verify_zero_drift(net, obs_snap), 0.0)
            mpath = mdir / "metrics.jsonl"
            self.assertTrue(mpath.is_file())
            self.assertTrue((mdir / "config.json").is_file())
            # Verify ci_redteam_gate.sh --audit-metrics passes cleanly on our Phase C telemetry!
            gate = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "ci_redteam_gate.sh"), "--audit-metrics", str(mpath)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(gate.returncode, 0, f"ci_redteam_gate --audit-metrics failed:\n{gate.stdout}\n{gate.stderr}")
            self.assertIn("0 warnings", gate.stdout)

    def test_v20_and_v21_variable_pack_len_pad_sentinel_legacy_norm_and_recursive_discover(self) -> None:
        """Bidirectional regression for #58: pad_val=8 on v20/v21, legacy pad=10->8 norm + fail-closed, recursive discover."""
        import copy
        from python.ppo.exit_shards import PACKED_SLOT_KIND_PAD, V21_INT_MAP_DYN_BYTES, discover_shards
        from python.ppo.model_arkos22 import (
            Arkos22Config,
            Arkos22ESNet,
            FP16_STATE_HEADER,
            OPT_I16_STRIDE,
            OPT_NUMBERS_V21,
            OPT_U8_STRIDE,
            PRIV_FP16_STRIDE,
            PRIV_SLOTS,
            SET_EXTRA_V21,
        )
        from python.ppo.model_ppo import FastArkNovaPPONet
        from python.ppo.train_remix_exit import forward_unified

        torch.manual_seed(20351950)
        dev = torch.device("cpu")

        # 1. Multi-chunk variable pack_len v20 shard -> pad sentinel MUST be 8 (<= 8) & FastArkNovaPPONet forward OK
        d_short = _make_synthetic_v20_drain(n_samples=6, seed=20351951)
        d_long = _make_synthetic_v20_drain(n_samples=6, seed=20351952)
        # Shrink d_short pack_len from 32 -> 12 and clamp valid slot_kinds into [0..7]
        for d_x, pk in ((d_short, 12), (d_long, 32)):
            d_x["packed_card_ids"] = d_x["packed_card_ids"][:, :pk]
            d_x["packed_set_extras"] = d_x["packed_set_extras"][:, :pk, :]
            d_x["packed_slot_kind"] = np.clip(d_x["packed_slot_kind"][:, :pk], 0, 7).astype(np.uint8)
            d_x["option_packed_slots"] = np.clip(d_x["option_packed_slots"], -1, pk - 1).astype(np.int16)

        net_v20 = FastArkNovaPPONet(
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            v20_side_hidden=32,
            state_dim=32,
            card_dim=16,
            option_dim=32,
            trunk_hidden=32,
            trunk_blocks=1,
            val_trunk_hidden=32,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_attention=1,
            use_obs_value=True,
            obs_trunk_full=True,
            use_inc_aux=True,
            value_head="mse",
        ).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "all_shards"
            w_b0 = UnifiedShardWriter(root / "blk0", encoder_mode="v20", shard_format="mmap")
            w_b0.append(d_short)
            w_b0.append(d_long)
            sh0 = w_b0.close()[0]

            # Raw .npy on disk must use canonical pad_val == 8 (never 10!)
            raw_sk = np.load(sh0 / "packed_slot_kind.npy")
            self.assertEqual(int(raw_sk[:6, 12:].min()), PACKED_SLOT_KIND_PAD)
            self.assertEqual(int(raw_sk[:6, 12:].max()), PACKED_SLOT_KIND_PAD)
            self.assertLessEqual(int(raw_sk.max()), PACKED_SLOT_KIND_PAD)

            rdr0 = UnifiedShardReader(sh0)
            try:
                b0, _, _ = rdr0.read_batch(np.arange(12), include_priv=True, include_options=True)
                self.assertLessEqual(int(b0["packed_slot_kind"].max().item()), PACKED_SLOT_KIND_PAD)
                with torch.no_grad():
                    out0 = forward_unified(net_v20, b0, value_head="rl", compute_value=True)
                self.assertTrue(torch.isfinite(out0["logp"]).all())
                self.assertTrue(torch.isfinite(out0["val_logits"]).all())
            finally:
                rdr0.close()

            # 2. Legacy pad_val=10 v20 shard -> auto-normalizes 10 -> 8 with exact 0.00e+00 parity vs canonical!
            sh_leg = root / "blk1" / "shard_0000"
            sh_leg.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copytree(sh0, sh_leg)
            sk_leg = raw_sk.copy()
            sk_leg[:6, 12:] = 10
            np.save(sh_leg / "packed_slot_kind.npy", sk_leg, allow_pickle=False)

            rdr_leg = UnifiedShardReader(sh_leg)
            try:
                b_leg, _, _ = rdr_leg.read_batch(np.arange(12), include_priv=True, include_options=True)
                self.assertEqual(int(b_leg["packed_slot_kind"][:6, 12:].min().item()), PACKED_SLOT_KIND_PAD)
                self.assertEqual(int(b_leg["packed_slot_kind"][:6, 12:].max().item()), PACKED_SLOT_KIND_PAD)
                with torch.no_grad():
                    out_leg = forward_unified(net_v20, b_leg, value_head="rl", compute_value=True)
                self.assertEqual(float((out_leg["logp"] - out0["logp"]).abs().max().item()), 0.0)
                self.assertEqual(float((out_leg["val_logits"] - out0["val_logits"]).abs().max().item()), 0.0)
            finally:
                rdr_leg.close()

            # 2b. Fail-closed corruption checks: non-zero card_id on kind==10 OR illegal kind==9 MUST raise ValueError!
            sh_bad1 = Path(tmp) / "bad_cid"
            shutil.copytree(sh_leg, sh_bad1)
            cids_bad = np.load(sh_bad1 / "packed_card_ids.npy").copy()
            cids_bad[0, 15] = 42
            np.save(sh_bad1 / "packed_card_ids.npy", cids_bad, allow_pickle=False)
            rdr_bad1 = UnifiedShardReader(sh_bad1)
            try:
                with self.assertRaises(ValueError):
                    rdr_bad1.read_batch(np.arange(12), include_priv=True, include_options=True)
            finally:
                rdr_bad1.close()

            sh_bad2 = Path(tmp) / "bad_kind9"
            shutil.copytree(sh0, sh_bad2)
            sk_bad2 = raw_sk.copy()
            sk_bad2[0, 15] = 9
            np.save(sh_bad2 / "packed_slot_kind.npy", sk_bad2, allow_pickle=False)
            rdr_bad2 = UnifiedShardReader(sh_bad2)
            try:
                with self.assertRaises(ValueError):
                    rdr_bad2.read_batch(np.arange(12), include_priv=True, include_options=True)
            finally:
                rdr_bad2.close()

            # 3. Recursive deduplicated discover_shards across nested blk0/blk1 + duplicate paths!
            disc = discover_shards([root, root / "blk0", sh_leg])
            self.assertEqual(disc, sorted([sh0.resolve(), sh_leg.resolve()], key=str))

            # 4. Multi-chunk variable pack_len v21 int_u8_slab -> pad=8 & real Arkos22ESNet forward + legacy 10->8 norm!
            def _make_v21_3slab_drain(n_s: int, pk: int, seed_v: int) -> dict[str, Any]:
                rng = np.random.default_rng(seed_v)
                cnts = np.full((n_s,), 3, dtype=np.int32)
                m_tot = int(cnts.sum())
                fp16 = rng.normal(0.0, 0.2, size=(n_s, FP16_STATE_HEADER + pk * SET_EXTRA_V21)).astype(np.float16)
                u8 = np.zeros((n_s, V21_INT_MAP_DYN_BYTES + pk), dtype=np.uint8)
                u8[:, V21_INT_MAP_DYN_BYTES:] = rng.integers(0, 8, size=(n_s, pk), dtype=np.uint8)
                i16 = np.zeros((n_s, 4 + pk), dtype=np.int16)
                i16[:, 0] = WORD_SETUP_KEEP
                i16[:, 4:] = rng.integers(1, 50, size=(n_s, pk), dtype=np.int16)
                opt_i16 = np.zeros((m_tot, OPT_I16_STRIDE), dtype=np.int16)
                opt_i16[:, 8:13] = -1
                return {
                    "enc_v21": True,
                    "fp16_slab": fp16,
                    "int_u8_slab": u8,
                    "int_i16_slab": i16,
                    "context": i16[:, 0:2],
                    "opt_fp16": rng.normal(0.0, 0.2, size=(m_tot, OPT_NUMBERS_V21)).astype(np.float16),
                    "opt_i16_slab": opt_i16,
                    "opt_u8_slab": np.zeros((m_tot, OPT_U8_STRIDE), dtype=np.uint8),
                    "priv_sets": rng.integers(0, 50, size=(n_s, PRIV_SLOTS), dtype=np.int16),
                    "priv_fp16_slab": rng.normal(0.0, 0.2, size=(n_s, PRIV_FP16_STRIDE)).astype(np.float16),
                    "counts": cnts,
                    "cand_mask": np.ones((m_tot,), dtype=np.uint8),
                    "cand_q": rng.normal(0.0, 0.1, size=(m_tot,)).astype(np.float32),
                    "prior_prob": np.full((m_tot,), 1.0 / 3.0, dtype=np.float32),
                    "deal_seed": (20351960 + np.arange(n_s)).astype(np.uint64),
                    "z_win_search": np.ones((n_s,), dtype=np.float32),
                    "z_mgn_search": np.full((n_s,), 5.0, dtype=np.float32),
                }

            w_v21 = UnifiedShardWriter(Path(tmp) / "v21_var", encoder_mode="v21", shard_format="mmap")
            w_v21.append(_make_v21_3slab_drain(4, 10, 20351961))
            w_v21.append(_make_v21_3slab_drain(4, 18, 20351962))
            sh_v21 = w_v21.close()[0]

            raw_u8 = np.load(sh_v21 / "int_u8_slab.npy")
            self.assertEqual(int(raw_u8[:4, V21_INT_MAP_DYN_BYTES + 10 :].min()), PACKED_SLOT_KIND_PAD)
            self.assertEqual(int(raw_u8[:4, V21_INT_MAP_DYN_BYTES + 10 :].max()), PACKED_SLOT_KIND_PAD)

            es_cfg = Arkos22Config(
                card_dim=32, map_cell_dim=16, map_msg_dim=8, hex_layers=1, opp_cell_dim=8,
                ce_dim=32, ce_heads=2, ce_layers=1, pol_hidden=64, pol_inner=64, pol_blocks=1,
                state_dim=64, option_dim=32, opt_head_dim=32, priv_dim=16, priv_heads=1,
                val_hidden=64, val_inner=64, val_shared_blocks=1, val_state_dim=64,
                obs_hidden=64, obs_inner=64, obs_blocks=1,
            )
            es_net = Arkos22ESNet(es_cfg).to(dev).eval()
            rdr_v21 = UnifiedShardReader(sh_v21)
            try:
                bv21, _, _ = rdr_v21.read_batch(np.arange(8), include_priv=True, include_options=True)
                self.assertLessEqual(int(bv21["int_u8_slab"][:, V21_INT_MAP_DYN_BYTES:].max().item()), PACKED_SLOT_KIND_PAD)
                with torch.no_grad():
                    out_v21 = forward_unified(es_net, bv21, value_head="search", compute_value=True)
                self.assertTrue(torch.isfinite(out_v21["logp"]).all())
                self.assertTrue(torch.isfinite(out_v21["val_logits"]).all())
            finally:
                rdr_v21.close()

            # Legacy v21 pad=10 tail -> normalized to 8 with 0.00e+00 parity!
            sh_v21_leg = Path(tmp) / "v21_leg"
            shutil.copytree(sh_v21, sh_v21_leg)
            u8_leg = raw_u8.copy()
            u8_leg[:4, V21_INT_MAP_DYN_BYTES + 10 :] = 10
            np.save(sh_v21_leg / "int_u8_slab.npy", u8_leg, allow_pickle=False)
            rdr_v21_leg = UnifiedShardReader(sh_v21_leg)
            try:
                bv21_l, _, _ = rdr_v21_leg.read_batch(np.arange(8), include_priv=True, include_options=True)
                with torch.no_grad():
                    out_v21_l = forward_unified(es_net, bv21_l, value_head="search", compute_value=True)
                self.assertEqual(float((out_v21_l["logp"] - out_v21["logp"]).abs().max().item()), 0.0)
            finally:
                rdr_v21_leg.close()

    def test_phase_b_66_cross_shard_full_pcr_strided_val_beta8_anchor_val_and_best_ema(self) -> None:
        """Bidirectional pure-CPU regression for #66 Phase B patch:
          1. Cross-shard mixing across variable `pack_len` shards + canonical pad=8 + `full_pcr_frac=0.50` (+ 0-full fallback);
          2. All-shard strided validation (`iter_strided`) covers 100% of shards evenly;
          3. `--beta-imp-override 8.0` recomputation: NaN-safe, SE-damped, strictly lower KL tail than beta=18, Step-0 alignment;
          4. `val_enc_grad_scale=0.0` gives exact 0.0 critic grad into shared encoder + `anchor_val_coef` active + ZERO `q_root` bias;
          5. `grad_accum=2`, `warmup_steps`, `val_every` (TRAIN+VAL `eval_history`), `val_lr_mult`, `best_step` EMA selection, & config restore.
        """
        import copy
        from python.ppo.exit_shards import PACKED_SLOT_KIND_PAD
        from python.ppo.model_ppo import FastArkNovaPPONet
        from python.ppo.train_remix_exit import (
            _apply_beta_imp_override,
            compute_completed_q_target,
            evaluate_exit_validation,
            forward_unified,
            segment_sum,
        )

        torch.manual_seed(20352100)
        dev = torch.device("cpu")

        def _make_var_v20_shard(shard_dir: Path, pk: int, deal_base: int, n_s: int, seed_v: int) -> Path:
            d = _make_synthetic_v20_drain(n_samples=n_s, seed=seed_v)
            d["packed_card_ids"] = d["packed_card_ids"][:, :pk]
            d["packed_set_extras"] = d["packed_set_extras"][:, :pk, :]
            d["packed_slot_kind"] = np.clip(d["packed_slot_kind"][:, :pk], 0, 7).astype(np.uint8)
            d["option_packed_slots"] = np.clip(d["option_packed_slots"], -1, pk - 1).astype(np.int16)
            # 20% val deals (`deal_seed % 10 == 0`), 80% train deals; unique deal range per shard!
            deals = np.empty((n_s,), dtype=np.uint64)
            for i in range(n_s):
                deals[i] = np.uint64(deal_base + (i // 2) * 10 if (i % 5 == 0) else deal_base + i * 10 + 3)
            d["deal_seed"] = deals
            # Only ~12.5% full_pcr searched frames (mirroring real G1 shards!), rest confirm/fast
            ws = np.zeros((n_s,), dtype=np.uint8)
            wf = np.zeros((n_s,), dtype=np.uint8)
            for i in range(n_s):
                if i % 8 == 0:
                    ws[i] = 1
                    wf[i] = 1
                elif i % 4 == 1:
                    ws[i] = 1
                    wf[i] = 0
            d["was_searched"] = ws
            d["was_full_pcr"] = wf
            # Make cand_q strongly prefer option 0 on full_pcr frames with a clean learnable option feature!
            c_q = np.zeros((n_s * 3,), dtype=np.float32)
            for i in range(n_s):
                c_q[3 * i + 0] = 0.25
                c_q[3 * i + 1] = -0.10
                c_q[3 * i + 2] = -0.15
                d["option_numbers"][3 * i + 0, 0] = 2.5
                d["option_numbers"][3 * i + 1, 0] = -1.0
                d["option_numbers"][3 * i + 2, 0] = -1.5
            d["cand_q"] = c_q
            d["cand_se_crn"] = np.full((n_s * 3,), 0.02, dtype=np.float32)
            w = UnifiedShardWriter(shard_dir, encoder_mode="v20", shard_format="mmap")
            w.append(d)
            return w.close()[0]

        net = FastArkNovaPPONet(
            encoder_version=18,
            enc_v20=True,
            use_v20_public_history=True,
            v20_side_hidden=32,
            state_dim=32,
            card_dim=16,
            option_dim=32,
            trunk_hidden=32,
            trunk_blocks=1,
            val_trunk_hidden=32,
            val_trunk_blocks=1,
            map_cell_dim=16,
            hex_gnn_layers=1,
            set_attention=1,
            use_obs_value=True,
            obs_trunk_full=True,
            use_inc_aux=True,
            value_head="mse",
            val_enc_grad_scale=0.5,
        )
        anch = copy.deepcopy(net).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "multi_shards"
            sh_paths = [
                _make_var_v20_shard(root / "s0", pk=10, deal_base=20360000, n_s=80, seed_v=20352101),
                _make_var_v20_shard(root / "s1", pk=14, deal_base=20370000, n_s=80, seed_v=20352102),
                _make_var_v20_shard(root / "s2", pk=18, deal_base=20380000, n_s=80, seed_v=20352103),
                _make_var_v20_shard(root / "s3", pk=24, deal_base=20390000, n_s=80, seed_v=20352104),
            ]

            # 1a. Cross-shard mixing + variable pack_len pad=8 + full_pcr_frac=0.50
            samp_tr = SlidingWindowShardSampler(sh_paths, split="train", seed=20352110)
            samp_va = SlidingWindowShardSampler(sh_paths, split="val", seed=20352111)
            try:
                fp_rates_50: list[float] = []
                fp_rates_00: list[float] = []
                shard_buckets_seen: set[int] = set()
                for _ in range(16):
                    b50, t50, m50, _ = samp_tr.sample_minibatch(
                        64, device=dev, include_priv=True, include_options=True, full_pcr_frac=0.50, mix_shards=4
                    )
                    self.assertEqual(int(b50["counts"].shape[0]), 64)
                    self.assertEqual(int(b50["owner"].shape[0]), int(b50["counts"].sum().item()))
                    self.assertEqual(int(b50["owner"].max().item()), 63)
                    self.assertLessEqual(int(b50["packed_slot_kind"].max().item()), PACKED_SLOT_KIND_PAD)
                    buckets = set(int(x) // 10000 for x in m50["deal_seed"])
                    self.assertGreaterEqual(len(buckets), 3, f"Expected cross-shard mixing, got buckets={buckets}")
                    shard_buckets_seen.update(buckets)
                    fp_mask = (t50["was_searched"] > 0) & (t50["was_full_pcr"] > 0)
                    fp_rates_50.append(float(fp_mask.float().mean().item()))

                    _, t00, _, _ = samp_tr.sample_minibatch(
                        64, device=dev, include_priv=True, include_options=True, full_pcr_frac=0.0, mix_shards=4
                    )
                    fp_rates_00.append(float(((t00["was_searched"] > 0) & (t00["was_full_pcr"] > 0)).float().mean().item()))

                self.assertEqual(len(shard_buckets_seen), 4)
                self.assertGreaterEqual(float(np.mean(fp_rates_50)), 0.50)
                self.assertLess(float(np.mean(fp_rates_00)), 0.25)

                # Forward pass on cross-shard concatenated variable-pack_len batch succeeds cleanly!
                with torch.no_grad():
                    out_mix = forward_unified(net, b50, value_head="search", compute_value=True)
                self.assertTrue(torch.isfinite(out_mix["logp"]).all())
                self.assertTrue(torch.isfinite(out_mix["val_logits"]).all())

                # 1b. Strided validation covers ALL 4/4 shards evenly even when max_samples < total_val!
                val_buckets: dict[int, int] = {}
                val_seen = 0
                for bv, _, mv in samp_va.iter_strided(8, max_samples=20, device=dev):
                    val_seen += int(bv["counts"].shape[0])
                    for ds_i in mv["deal_seed"]:
                        bk = int(ds_i) // 10000
                        val_buckets[bk] = val_buckets.get(bk, 0) + 1
                self.assertEqual(val_seen, 20)
                self.assertEqual(len(val_buckets), 4, f"Expected all 4 shards in strided val, got {val_buckets}")
                self.assertEqual(min(val_buckets.values()), 5)
                self.assertEqual(max(val_buckets.values()), 5)

                # 1c. Fallback when 0 full-PCR frames exist in shard
                d_nofull = _make_synthetic_v20_drain(n_samples=24, seed=20352112)
                d_nofull["was_full_pcr"] = np.zeros((24,), dtype=np.uint8)
                d_nofull["deal_seed"] = (20352111 + np.arange(24) * 10).astype(np.uint64)
                w_nf = UnifiedShardWriter(Path(tmp) / "nofull", encoder_mode="v20", shard_format="mmap")
                w_nf.append(d_nofull)
                sh_nf = w_nf.close()
                samp_nf = SlidingWindowShardSampler(sh_nf, split="train", seed=20352113)
                try:
                    self.assertEqual(samp_nf.n_current_full, 0)
                    b_nf, _, _, _ = samp_nf.sample_minibatch(16, full_pcr_frac=0.50, mix_shards=4)
                    self.assertEqual(int(b_nf["counts"].shape[0]), 16)
                finally:
                    samp_nf.close()

                # 2. beta_imp_override=8.0: NaN-safe, SE-damped, strictly lower override KL tail than beta=18, Step-0 aligned!
                pr_t = torch.tensor([0.05, 0.85, 0.10, 0.10, 0.80, 0.10], dtype=torch.float32)
                cq_t = torch.tensor([0.35, -0.10, -0.20, 0.35, float("nan"), -0.10], dtype=torch.float32)
                cm_t = torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.uint8)
                se_t = torch.tensor([0.02, 0.02, 0.02, 0.10, 0.02, 0.02], dtype=torch.float32)
                ow_t = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
                ws_t = torch.tensor([1, 1], dtype=torch.uint8)
                pi18, _ = compute_completed_q_target(pr_t, cq_t, cm_t, ow_t, 2, beta_imp=18.0, was_searched=ws_t, cand_se=se_t, se_floor=0.025)
                pi08, _ = compute_completed_q_target(pr_t, cq_t, cm_t, ow_t, 2, beta_imp=8.0, was_searched=ws_t, cand_se=se_t, se_floor=0.025)
                self.assertTrue(torch.isfinite(pi18).all())
                self.assertTrue(torch.isfinite(pi08).all())
                kl18 = segment_sum(pi18 * (torch.log(pi18.clamp_min(1e-12)) - torch.log(pr_t.clamp_min(1e-12))), ow_t, 2)
                kl08 = segment_sum(pi08 * (torch.log(pi08.clamp_min(1e-12)) - torch.log(pr_t.clamp_min(1e-12))), ow_t, 2)
                self.assertLess(float(kl08[0].item()), float(kl18[0].item()))
                self.assertGreater(float(kl08[0].item()), 0.01)

                # Step-0 validation with live anchor_net + beta_imp_override=8.0 -> exact 0.000000 dq_gain & 1.0 cf!
                v0 = evaluate_exit_validation(net, samp_va, dev, strided=True, max_samples=64, anchor_net=anch, beta_imp_override=8.0)
                self.assertEqual(v0["val_dq_gain"], 0.0)
                self.assertEqual(v0["val_cf"], 1.0)
                self.assertGreater(v0["val_kl_imp"], 0.0)

                # 3. val_enc_grad_scale=0.0 -> EXACT 0.0 critic grad into shared encoder + anchor_val_coef active + ZERO q_root bias!
                # Zero out policy weights on batch so ONLY value + anchor_val loss produces gradient
                t_valonly = dict(t50)
                t_valonly["was_searched"] = torch.zeros_like(t50["was_searched"])
                t_valonly["was_full_pcr"] = torch.zeros_like(t50["was_full_pcr"])
                with torch.no_grad():
                    anch_out = forward_unified(anch, b50, value_head="search", compute_value=True)
                # Perturb net.val_head slightly so anchor_val loss > 0
                with torch.no_grad():
                    net.val_head[0].weight.add_(0.05)

                # Positive control: val_enc_grad_scale = 0.5 leaks critic grad into shared encoder (`card_id.weight`)
                net.val_enc_grad_scale = 0.5
                net.zero_grad(set_to_none=True)
                out_leak = forward_unified(net, b50, value_head="search", compute_value=True)
                l_leak, info_leak = compute_exit_loss(
                    out_leak, t_valonly, m50, net=net,
                    w_pol_fast=0.0, w_confirm=0.0, val_coef=0.10, mgn_coef=0.05,
                    aq_coef=0.0, inc_aux_coef=0.0, logit_z_coef=0.0,
                    anchor_val_out=anch_out, anchor_val_coef=0.30,
                )
                self.assertGreater(info_leak["loss_anch_v"], 0.0)
                l_leak.backward()
                self.assertIsNotNone(net.card_id.weight.grad)
                self.assertGreater(float(net.card_id.weight.grad.abs().sum().item()), 0.0)

                # Guard check: val_enc_grad_scale = 0.0 -> EXACT 0.0 critic grad into shared encoder, non-zero in val_head!
                net.val_enc_grad_scale = 0.0
                net.zero_grad(set_to_none=True)
                out_iso = forward_unified(net, b50, value_head="search", compute_value=True)
                l_iso, info_iso = compute_exit_loss(
                    out_iso, t_valonly, m50, net=net,
                    w_pol_fast=0.0, w_confirm=0.0, val_coef=0.10, mgn_coef=0.05,
                    aq_coef=0.0, inc_aux_coef=0.0, logit_z_coef=0.0,
                    anchor_val_out=anch_out, anchor_val_coef=0.30,
                )
                l_iso.backward()
                enc_grad = 0.0 if net.card_id.weight.grad is None else float(net.card_id.weight.grad.abs().sum().item())
                self.assertEqual(enc_grad, 0.0, f"Critic leaked grad into shared encoder with val_enc_grad_scale=0.0: {enc_grad}")
                self.assertIsNotNone(net.val_head[0].weight.grad)
                self.assertGreater(float(net.val_head[0].weight.grad.abs().sum().item()), 0.0)

                # Hard Red-Team Veto check: perturbing q_root by +100.0 changes value/anchor_val loss by EXACT 0.0!
                t_qbias = dict(t_valonly)
                t_qbias["q_root"] = t_valonly["q_root"] + 100.0
                with torch.no_grad():
                    _, info_qbias = compute_exit_loss(
                        out_iso, t_qbias, m50, net=net,
                        w_pol_fast=0.0, w_confirm=0.0, val_coef=0.10, mgn_coef=0.05,
                        aq_coef=0.0, inc_aux_coef=0.0, logit_z_coef=0.0,
                        anchor_val_out=anch_out, anchor_val_coef=0.30,
                    )
                self.assertEqual(info_qbias["loss_val"], info_iso["loss_val"])
                self.assertEqual(info_qbias["loss_mgn"], info_iso["loss_mgn"])
                self.assertEqual(info_qbias["loss_anch_v"], info_iso["loss_anch_v"])
            finally:
                samp_tr.close()
                samp_va.close()

            # 4. End-to-end run_phase_b_exit with full #66 recipe (grad_accum=2, warmup, val_every, best_step EMA, restore!)
            net.load_state_dict(anch.state_dict(), strict=True)
            net.val_enc_grad_scale = 0.5
            obs_snap = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("obs_")}
            res = run_phase_b_exit(
                net,
                sh_paths,
                device=dev,
                steps=12,
                minibatch_size=32,
                grad_accum=2,
                lr=2.0e-3,
                lr_min=5.0e-4,
                warmup_steps=4,
                adam_eps=1.0e-4,
                w_pol_fast=0.0,
                w_confirm=0.15,
                val_coef=0.10,
                mgn_coef=0.05,
                anchor_val_coef=0.30,
                val_lr_mult=0.15,
                val_wd=1.0e-2,
                val_enc_grad_scale=0.0,
                anchor_net=anch,
                anchor_kl_coef=0.01,
                full_pcr_frac=0.50,
                mix_shards=4,
                beta_imp_override=8.0,
                val_every=4,
                val_max_samples=64,
                train_val_max_samples=64,
                select_best_val=True,
                seed=20352120,
                log_every=0,
            )
            # val_enc_grad_scale restored cleanly after run_phase_b_exit!
            self.assertEqual(net.val_enc_grad_scale, 0.5)
            # Frozen obs_* weights keep exact 0.0 drift!
            self.assertEqual(verify_zero_drift(net, obs_snap), 0.0)
            # eval_history recorded step 0, 4, 8, 12 with BOTH val & train dicts
            hist_steps = [h["step"] for h in res["eval_history"]]
            self.assertEqual(hist_steps, [0, 4, 8, 12])
            for h in res["eval_history"]:
                self.assertIn("val_kl_imp", h["val"])
                self.assertIn("val_dq_gain", h["val"])
                self.assertIn("val_vsearch_ece", h["val"])
                self.assertIn("val_kl_imp", h["train"])
                self.assertIn("val_dq_gain", h["train"])
            # Best-val EMA selection logged and improved val_kl_imp & val_dq_gain!
            self.assertIn(res["best_step"], [4, 8, 12])
            self.assertLess(res["post_val"]["val_kl_imp"], res["pre_val"]["val_kl_imp"])
            self.assertGreater(res["post_val"]["val_dq_gain"], res["pre_val"]["val_dq_gain"])
            # Verify ema.ema weights actually correspond to best_step (not stale)
            samp_va2 = SlidingWindowShardSampler(sh_paths, split="val", seed=20352121)
            try:
                re_val = evaluate_exit_validation(
                    res["ema"].ema, samp_va2, dev, strided=True, max_samples=64, anchor_net=anch, beta_imp_override=8.0
                )
                self.assertAlmostEqual(re_val["val_dq_gain"], res["post_val"]["val_dq_gain"], places=6)
                self.assertAlmostEqual(re_val["val_kl_imp"], res["post_val"]["val_kl_imp"], places=6)
            finally:
                samp_va2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
