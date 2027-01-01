"""Pure-CPU unit & integration tests for Arkos 2.2 Search (`Arkos-Search v8` + Regime A0/A1 PCR).

Covers:
  1. CB-4 `hidden_reveal_epoch` invalidation on real engine events (`SearchDeckMisses`,
     `DeckReshuffled`, `DeckPopped`, `RevealAllHand`) + `probing_venom` immunity (bidirectional).
  2. 0-bit private-info leak audit on `SingleV8Runner` root policy & full search decision under
     `clone_with_scrambled_private` (real `constrained_determinize_v2`) + strict `priv_*` segregation.
  3. True CRN `A/A == 0.000 VP` single-deal mirror determinism on CPU for `H_roll in {0, 2, 4}`
     (`HR-1` bridge) with `CB-3` honest `PolicyOnly`/`JointLeaf`/`ValueOnly` dispatch audit.
  4. `UnifiedSearchSample` canonical schema, Completed-Q math (`sum(pi_imp)==1`, `cand_mask`),
     Canonical 12-Target `inc_aux_12`, realized `z_win_search`/`z_mgn_search`, and Asymmetric PCR
     (`was_full_pcr == 1` on opening/upgrade frames) for BOTH Regime A0 (`MacroPcrRunner`, `bpb=2`,
     decoupled `SetupKeep 16/70`) and Regime A1 (`GumbelIsMctsRunner`).
  5. Cross-engine `V8` vs `v43_fast` & `v43_titan` smoke H2H, `time_budget_ms` deadline check,
     full-disclosure statistics JSON, and Sacred Holdout seed hard-block in `run_v8_search.py`.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

# Enforce pure CPU for all tests (AGENTS.md Section 2.2)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_EXT = (_REPO_ROOT / "py_ext").resolve()
for _p in (str(_REPO_ROOT), str(_PY_EXT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import arknova_rs
from python.search import run_v8_search as v8_mod

PRIV_KEYS = ("priv_sets", "priv_positions", "priv_scalars")
PUBLIC_OBS_KEYS = (
    "scalars",
    "context",
    "packed_card_ids",
    "packed_set_extras",
    "packed_slot_kind",
    "maps_dyn",
    "maps_bid",
    "v20_global",
    "pub_history",
)


def _advance_to_multi_option_turn(seed: int, min_steps: int = 8) -> arknova_rs.ParityEnv:
    env = arknova_rs.ParityEnv(seed=seed, use_py_rng=False, map_name="map0")
    steps = 0
    while not env.is_over() and steps < 200:
        n = len(env.legal_keys_json())
        if steps >= min_steps and n >= 3:
            return env
        env.step(0)
        steps += 1
    raise RuntimeError(f"Failed to reach multi-option state for seed={seed}")


def _run_single_v8(
    runner: arknova_rs.SingleV8Runner,
    env: arknova_rs.ParityEnv,
    scorer: v8_mod.MockCpuScorer,
    *,
    elapsed_ms_override: int | None = None,
) -> tuple[dict, list[tuple[str, dict]]]:
    runner.start_move(env)
    if elapsed_ms_override is not None:
        runner.set_elapsed_ms_override(elapsed_ms_override)
    batches: list[tuple[str, dict]] = []
    guard = 0
    while not runner.is_done():
        nxt = runner.next_batch()
        if nxt is None:
            break
        kind, batch = nxt
        batches.append((kind, batch))
        logits, values, aq = scorer.eval_batch(kind, batch)
        runner.submit_evals(logits=logits, values=values, aq=aq)
        guard += 1
        assert guard < 2000
    res = runner.take_result()
    assert res is not None
    return res, batches


def _validate_unified_batch(ub: dict, *, check_opening_full_pcr: bool = True) -> None:
    expected_keys = set(arknova_rs.unified_search_sample_schema())
    assert expected_keys.issubset(set(ub.keys())), f"Missing schema keys: {expected_keys - set(ub.keys())}"
    b = int(ub["batch_size"])
    m = int(ub["total_options"])
    assert b > 0 and m > 0
    assert ub["inc_aux_12"].shape == (b, 12)
    assert np.all(np.isfinite(ub["inc_aux_12"]))
    assert ub["inc_aux_valid"].shape == (b,)
    assert np.all(ub["inc_aux_valid"] == 1)
    assert ub["q_root"].shape == (b,)
    assert np.all(np.isfinite(ub["q_root"]))
    assert ub["z_win_search"].shape == (b,)
    assert np.all(np.isin(ub["z_win_search"], [-1.0, 0.0, 1.0]))
    assert np.all(np.isfinite(ub["z_mgn_search"]))
    # Segregated priv_* shapes
    assert ub["priv_sets"].shape[0] == b
    assert ub["priv_positions"].shape[0] == b and ub["priv_positions"].ndim == 3
    assert ub["priv_scalars"].shape[0] == b

    counts = ub["counts"]
    cand_counts = ub["cand_counts"]
    pi_prior = ub["pi_prior"]
    pi_imp = ub["pi_imp"]
    cand_q = ub["cand_q"]
    cand_mask = ub["cand_mask"]
    frame_kind = ub["frame_kind"]
    was_full_pcr = ub["was_full_pcr"]
    assert int(counts.sum()) == m
    assert int(cand_counts.sum()) == int(ub["total_cands"]) == len(ub["cand_indices"])

    off = 0
    for i in range(b):
        c = int(counts[i])
        assert c > 1
        p0 = pi_prior[off : off + c]
        p1 = pi_imp[off : off + c]
        cm = cand_mask[off : off + c]
        cq = cand_q[off : off + c]
        assert abs(float(p0.sum()) - 1.0) < 1e-3, f"pi_prior sum={p0.sum()}"
        assert abs(float(p1.sum()) - 1.0) < 1e-3, f"pi_imp sum={p1.sum()}"
        assert np.all(p1 >= -1e-6)
        assert int(cm.sum()) == int(cand_counts[i])
        if cm.any():
            assert np.all(np.isfinite(cq[cm == 1]))
        if check_opening_full_pcr and int(frame_kind[i]) in (1, 2, 3, 4, 7):
            assert int(was_full_pcr[i]) == 1, f"opening/upgrade frame_kind={frame_kind[i]} must draw full PCR"
        off += c


# ============================================================================
# Test Suite (Standalone unittest — works with python -B, unittest, and pytest)
# ============================================================================


class TestArkos22Search(unittest.TestCase):
    def test_cb4_hidden_reveal_epoch_invalidation_and_probing_venom_immunity(self) -> None:
        spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v20=True,
            collect_history=True,
            enable_subtree_reuse=True,
            num_worlds=2,
            sims_per_world=8,
        )
        runner = arknova_rs.SingleV8Runner(spec, det_seed=20261225, num_threads=2, max_batch_size=128)
        scorer = v8_mod.MockCpuScorer(enc_v20=True)
        # Play real moves until we hit an intra-turn deterministic child state eligible for subtree reuse!
        env = arknova_rs.ParityEnv(seed=777, use_py_rng=False, map_name="map0")
        reusable_env = None
        for _ in range(120):
            if env.is_over():
                break
            n = len(env.legal_keys_json())
            if n <= 1:
                env.step(0)
                continue
            res, _ = _run_single_v8(runner, env, scorer)
            env.step(int(res["chosen_idx"]))
            while not env.is_over() and len(env.legal_keys_json()) == 1:
                env.step(0)
            if not env.is_over() and runner.can_reuse_for(env):
                reusable_env = env
                break
        assert reusable_env is not None, "Expected intra-turn deterministic subtree reuse candidate!"
        env = reusable_env
        # Positive: unchanged state / epoch preserves reuse eligibility
        assert runner.can_reuse_for(env) is True
        ep0 = arknova_rs.state_hidden_reveal_epoch(env)

        # Reverse / no-side-effect: probing_venom MUST NOT mutate hidden_reveal_epoch or break reuse!
        env_venom = arknova_rs.probe_hidden_reveal_event(env, "probing_venom_noop")
        assert arknova_rs.state_hidden_reveal_epoch(env_venom) == ep0
        assert runner.can_reuse_for(env_venom) is True

        # Positive CB-4 invalidation: SearchDeckMisses (preserves deck.len()!) MUST increment epoch & invalidate reuse!
        env_miss = arknova_rs.probe_hidden_reveal_event(env, "search_deck_misses")
        assert arknova_rs.state_hidden_reveal_epoch(env_miss) > ep0
        assert runner.can_reuse_for(env_miss) is False

        # Positive CB-4 invalidation: DeckReshuffled (+ DeckPopped)
        env_shuf = arknova_rs.probe_hidden_reveal_event(env, "deck_reshuffled")
        assert arknova_rs.state_hidden_reveal_epoch(env_shuf) >= ep0 + 2
        assert runner.can_reuse_for(env_shuf) is False

        # Positive CB-4 invalidation: DeckPopped & RevealAllHand
        env_pop = arknova_rs.probe_hidden_reveal_event(env, "deck_popped")
        assert arknova_rs.state_hidden_reveal_epoch(env_pop) > ep0
        assert runner.can_reuse_for(env_pop) is False

        env_rev = arknova_rs.probe_hidden_reveal_event(env, "reveal_all_hand")
        assert arknova_rs.state_hidden_reveal_epoch(env_rev) > ep0
        assert runner.can_reuse_for(env_rev) is False

        # Wall-clock timeout override sanity (Axis B online safety)
        spec_timed = {**spec, "time_budget_ms": 100, "sims_per_world": 64}
        r_timed = arknova_rs.SingleV8Runner(spec_timed, det_seed=20261225, num_threads=2, max_batch_size=128)
        res_t, _ = _run_single_v8(r_timed, env, scorer, elapsed_ms_override=500)
        assert res_t["timed_out"] is True

    def test_zero_bit_private_info_leak_audit_single_v8(self) -> None:
        env_a = _advance_to_multi_option_turn(seed=888, min_steps=14)
        env_b = arknova_rs.clone_with_scrambled_private(env_a, det_seed=99999)
        assert arknova_rs.state_hidden_reveal_epoch(env_a) == arknova_rs.state_hidden_reveal_epoch(env_b)

        spec = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v20=True,
            collect_history=True,
            num_worlds=3,
            sims_per_world=6,
        )
        scorer = v8_mod.MockCpuScorer(enc_v20=True)
        r_a = arknova_rs.SingleV8Runner(spec, det_seed=424242, num_threads=2, max_batch_size=128)
        r_b = arknova_rs.SingleV8Runner(spec, det_seed=424242, num_threads=2, max_batch_size=128)

        res_a, batches_a = _run_single_v8(r_a, env_a, scorer)
        res_b, batches_b = _run_single_v8(r_b, env_b, scorer)

        # First batch MUST be root_policy with ZERO priv_* keys and 0.0 max_abs_diff
        k_a, b_a = batches_a[0]
        k_b, b_b = batches_b[0]
        assert k_a == "root_policy" and k_b == "root_policy"
        for pk in PRIV_KEYS:
            assert pk not in b_a, f"LEAK: {pk} present in root_policy batch!"
            assert pk not in b_b
        for pubk in PUBLIC_OBS_KEYS:
            diff = float(np.max(np.abs(b_a[pubk].astype(np.float64) - b_b[pubk].astype(np.float64))))
            assert diff == 0.0, f"LEAK: public tensor '{pubk}' changed by {diff} under private scramble!"

        # Entire search output MUST be 100% bit-identical under hidden zone scrambling!
        assert res_a["chosen_idx"] == res_b["chosen_idx"]
        assert res_a["greedy_idx"] == res_b["greedy_idx"]
        assert np.allclose(res_a["pi_imp"], res_b["pi_imp"], atol=0.0, rtol=0.0)
        assert float(res_a["q_root"]) == float(res_b["q_root"])

    def test_v8_aa_mirror_zero_vp_and_h_roll_bridge_0_2_4(self) -> None:
        for h_roll in (0, 2, 4):
            with self.subTest(h_roll=h_roll):
                spec = v8_mod.build_v8_spec(
                    "v8_smoke",
                    enc_v20=True,
                    collect_history=True,
                    h_roll_turns=h_roll,
                    num_worlds=2,
                    sims_per_world=4,
                )
                scorer = v8_mod.MockCpuScorer(enc_v20=True)
                games = [(95100 + h_roll, 0), (95100 + h_roll, 1)]
                runner = arknova_rs.GumbelIsMctsRunner(
                    games,
                    spec,
                    spec,
                    det_base_seed=20261225,
                    num_threads=2,
                    max_batch_size=256,
                    map_pool=["map0"],
                )
                runner.set_merge_same_model(True)
                seen_kinds: set[str] = set()
                while not runner.is_done():
                    nxt = runner.next_batch()
                    if nxt is None:
                        break
                    _mid, kind, batch = nxt
                    seen_kinds.add(kind)
                    if kind in ("root_policy", "rollout_policy"):
                        for pk in PRIV_KEYS:
                            assert pk not in batch, f"CB-3/Zero-Leak: {pk} must NEVER appear in {kind}!"
                        assert "option_words" in batch
                    elif kind == "joint_leaf":
                        for pk in PRIV_KEYS:
                            assert pk in batch
                        assert "option_words" in batch
                    elif kind == "rollout_leaf_value":
                        for pk in PRIV_KEYS:
                            assert pk in batch
                        assert "option_words" not in batch, "CB-3: rollout_leaf_value must omit options!"
                    logits, values, aq = scorer.eval_batch(kind, batch)
                    runner.submit_evals(logits=logits, values=values, aq=aq)

                res = runner.results()
                assert len(res) == 2
                vp0 = res[0]["scores"][res[0]["seat_a"]] - res[0]["scores"][1 - res[0]["seat_a"]]
                vp1 = res[1]["scores"][res[1]["seat_a"]] - res[1]["scores"][1 - res[1]["seat_a"]]
                assert vp0 + vp1 == 0, f"A/A mirror for H_roll={h_roll} MUST achieve exact 0.000 VP (got {vp0}+{vp1})"

                tel = runner.telemetry()
                sa = tel["side_a"]
                assert sa["joint_leaf_states"] > 0
                if h_roll == 0:
                    assert sa["rollout_pol_states"] == 0
                    assert sa["rollout_val_states"] == 0
                    assert "rollout_policy" not in seen_kinds
                else:
                    assert sa["rollout_pol_states"] > 0, f"H_roll={h_roll} must dispatch RolloutPolicy!"
                    assert "rollout_policy" in seen_kinds

    def test_unified_search_sample_regime_a0_macro_pcr_and_setup_funnel(self) -> None:
        s1_default = v8_mod.build_v8_spec("pcr_a0", enc_v20=True, collect_history=True)
        assert s1_default["build_per_bucket"] == 2
        assert s1_default["max_cands"] == 6
        assert s1_default["v6_setup_funnel"] is False
        assert s1_default["force_expand_all_upgrades"] is False

        base = v8_mod.build_v8_spec(
            "pcr_a0",
            enc_v20=True,
            collect_history=True,
            build_per_bucket=2,
            setup_funnel=True,
            overrides={
                "num_worlds": 2,
                "opening_worlds": 2,
                "endgame_worlds": 2,
                "max_cands": 3,
                "opening_max_cands": 4,
                "horizon_turns": 2,
                "opening_horizon_turns": 2,
                "max_rollout_steps": 16,
                "opp_reply_cands": 1,
                "me_next_cands": 1,
                "verify_extra_worlds": 0,
                "verify_stage3_worlds": 0,
                "v6_setup_stage1_cands": 6,
                "v6_setup_stage1_worlds": 2,
                "v6_setup_stage1_horizon": 2,
                "v6_setup_stage2_cands": 2,
                "v6_setup_stage2_horizon": 2,
            },
        )
        assert base["build_per_bucket"] == 2
        assert base["v6_setup_funnel"] is True
        assert base["force_expand_all_upgrades"] is False
        fast = {**base, "num_worlds": 1, "opening_worlds": 1, "max_cands": 2}
        scorer = v8_mod.MockCpuScorer(enc_v20=True)
        batches: list[dict] = []
        res, tel, _gt = v8_mod.run_match_chunk(
            [(96001, 0), (96001, 1)],
            base,
            base,
            scorer,
            scorer,
            det_base_seed=20261225,
            num_threads=2,
            max_batch_size=256,
            map_pool=["map0"],
            use_macro_pcr_runner=True,
            record_unified=True,
            pcr_enabled=True,
            pcr_p_full_opening=1.0,
            pcr_p_full_mid=0.30,
            pcr_fast_spec=fast,
            merge_same_model=True,
            export_unified_batches=batches,
        )
        vp0 = res[0]["scores"][res[0]["seat_a"]] - res[0]["scores"][1 - res[0]["seat_a"]]
        vp1 = res[1]["scores"][res[1]["seat_a"]] - res[1]["scores"][1 - res[1]["seat_a"]]
        assert vp0 + vp1 == 0, "Regime A0 MacroPcr A/A mirror MUST achieve exact 0.000 VP!"
        assert tel["side_a"]["v6_setup_funnels"] > 0, "Decoupled SetupKeep 16/70 funnel must fire!"
        assert len(batches) > 0
        _validate_unified_batch(batches[0], check_opening_full_pcr=True)

    def test_unified_search_sample_regime_a1_v8_pcr(self) -> None:
        full = v8_mod.build_v8_spec(
            "v8_smoke",
            enc_v20=True,
            collect_history=True,
            build_per_bucket=2,
            num_worlds=2,
            sims_per_world=4,
        )
        fast = {**full, "num_worlds": 1, "opening_worlds": 1, "sims_per_world": 2}
        scorer = v8_mod.MockCpuScorer(enc_v20=True)
        batches: list[dict] = []
        res, tel, _gt = v8_mod.run_match_chunk(
            [(96101, 0), (96101, 1)],
            full,
            full,
            scorer,
            scorer,
            det_base_seed=20261225,
            num_threads=2,
            max_batch_size=256,
            map_pool=["map0"],
            use_macro_pcr_runner=False,
            record_unified=True,
            pcr_enabled=True,
            pcr_p_full_opening=1.0,
            pcr_p_full_mid=0.30,
            pcr_fast_spec=fast,
            merge_same_model=True,
            export_unified_batches=batches,
        )
        vp0 = res[0]["scores"][res[0]["seat_a"]] - res[0]["scores"][1 - res[0]["seat_a"]]
        vp1 = res[1]["scores"][res[1]["seat_a"]] - res[1]["scores"][1 - res[1]["seat_a"]]
        assert vp0 + vp1 == 0, "Regime A1 V8 PCR A/A mirror MUST achieve exact 0.000 VP!"
        assert tel["side_a"]["full_pcr_searches"] > 0
        assert tel["side_a"]["fast_pcr_searches"] > 0
        assert len(batches) > 0
        _validate_unified_batch(batches[0], check_opening_full_pcr=True)

    def test_cross_engine_v8_vs_macro_presets_and_full_disclosure(self) -> None:
        for opp_preset in ("v43_fast", "v43_titan"):
            with self.subTest(opp_preset=opp_preset):
                spec_a = v8_mod.build_v8_spec("v8_smoke", enc_v20=False, collect_history=True)
                spec_b = v8_mod.build_v8_spec(
                    opp_preset,
                    enc_v20=False,
                    collect_history=True,
                    overrides={
                        "num_worlds": 2,
                        "opening_worlds": 2,
                        "endgame_worlds": 2,
                        "max_cands": 3,
                        "opening_max_cands": 3,
                        "horizon_turns": 2,
                        "opening_horizon_turns": 2,
                        "max_rollout_steps": 14,
                        "opp_reply_cands": 1,
                        "me_next_cands": 1,
                        "verify_extra_worlds": 0,
                        "verify_stage3_worlds": 0,
                    },
                )
                scorer = v8_mod.MockCpuScorer(enc_v20=False)
                games = [(97001, 0), (97001, 1), (97002, 0), (97002, 1)]
                res, tel, gt = v8_mod.run_match_chunk(
                    games,
                    spec_a,
                    spec_b,
                    scorer,
                    scorer,
                    det_base_seed=20261225,
                    num_threads=2,
                    max_batch_size=256,
                    map_pool=["plana", "plan1a"],
                    merge_same_model=True,
                )
                summary = v8_mod.summarize_h2h_results(
                    res,
                    tel,
                    gpu_time_s=gt,
                    wall_time_s=1.0,
                    sprt_cfg={"vp0": 0.0, "vp1": 1.5, "min_deals": 200},
                )
                assert summary["all"]["games"] == 4
                assert summary["all"]["truncated"] == 0
                assert summary["fast"] is not None and summary["nonfast"] is not None
                for key in (
                    "wr_pct",
                    "mean_vp",
                    "p_wr",
                    "p_vp",
                    "paired_sd",
                    "mde_80pct_vp",
                    "power_at_1vp",
                    "power_warnings",
                ):
                    assert key in summary["all"]
                assert summary["sprt"] is not None
                assert summary["compute_parity"]["total_nn_states_a"] > 0
                assert summary["compute_parity"]["total_nn_states_b"] > 0

    def test_holdout_hard_block_and_config_validation(self) -> None:
        # Sacred Holdout ranges MUST raise ValueError without confirm_holdout_oneshot
        for bad_seed in (20261200, 20261250, 20261299, 20262000, 20264499):
            with self.assertRaisesRegex(ValueError, "HOLDOUT VIOLATION"):
                v8_mod.assert_non_holdout_seeds(bad_seed, 1)
        # Spanning into holdout also blocked
        with self.assertRaisesRegex(ValueError, "HOLDOUT VIOLATION"):
            v8_mod.assert_non_holdout_seeds(20261195, 10)
        # Explicit one-shot confirmation allowed; non-holdout seed allowed
        v8_mod.assert_non_holdout_seeds(20261200, 1, confirm_holdout_oneshot=True)
        v8_mod.assert_non_holdout_seeds(20265000, 50)

        # RT-73 config validation: build_per_bucket == 0 MUST raise ValueError
        bad_spec = v8_mod.build_v8_spec("v8_smoke", overrides={"build_per_bucket": 0})
        with self.assertRaisesRegex(ValueError, "build_per_bucket"):
            arknova_rs.SingleV8Runner(bad_spec)

    def test_cli_main_mock_cpu_aa_zero_vp(self) -> None:
        rc = v8_mod.main(
            [
                "--preset-a",
                "v8_smoke",
                "--preset-b",
                "v8_smoke",
                "--mock-cpu",
                "--seed-base",
                "20265100",
                "--deals",
                "1",
                "--threads",
                "2",
                "--maps",
                "map0",
                "--sprt",
            ]
        )
        assert rc == 0


if __name__ == "__main__":
    unittest.main(verbosity=2)
