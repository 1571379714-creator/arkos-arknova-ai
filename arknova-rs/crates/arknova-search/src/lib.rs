//! Ark Nova Route B pure-Rust search layer:
//! - `buckets`: 13-bucket `act_build` stratification + endgame candidate selector
//! - `endgame`: zero-leak batched CRN Exact Endgame Solver (`<1.0s/game`)
//! - `gumbel`: Macro-Aware Bucketed Gumbel MCTS (Sequential Halving + Completed-Q + Passthrough)
//! - `batch_pool`: Multi-core `rayon` concurrent search pool (`B = 512..1024`)

pub mod batch_pool;
pub mod buckets;
pub mod endgame;
pub mod eval_match;
pub mod gumbel;
pub mod gumbel_is_mcts;
pub mod macro_search;
pub mod ppo_env;
pub mod replay;
pub mod rgsc_buffer;
pub mod search_rgsc_seed;

pub use batch_pool::{GumbelBatchPool, PoolStats, SelfPlaySample};
pub use buckets::{
    act_build_bucket, build_exact_sig, dedup_build_options_exact, select_endgame_candidates,
    select_v5_build_candidates, stratified_build_candidates, BuildExactSig, N_BUILD_BUCKETS,
};
pub use endgame::{
    exact_leaf_value, is_endgame, BatchKind, EndgameConfig, EndgameMatchRunner, MatchGameResult,
};
pub use eval_match::{AgentSpec, AuditSeatStats, H2HGameResult, HeadToHeadRunner};
pub use gumbel::{GumbelConfig, GumbelResult, GumbelSearch, SearchNode};
pub use gumbel_is_mcts::{
    GumbelIsMcts, SingleV8Runner, V8AgentSpec, V8BatchKind, V8Config, V8EncodedBatch,
    V8ExportConfig, V8H2HRunner, V8Node, V8ReuseCache, V8SearchResult, V8SideTelemetry,
    V8Telemetry, V8WorldTree,
};
pub use macro_search::{
    backfill_unified_samples, compute_completed_q_pi_imp, encode_unified_drain_batch, encode_unified_drain_batch_with_v21,
    frame_kind_code, is_pcr_opening_or_upgrade, BreakIncomeTracker, ExitDrainBatch,
    MacroBatchKind, MacroConfig, MacroExportConfig, MacroPcrExportConfig, MacroGameResult, MacroH2HRunner, MacroResult,
    MacroSearch, MacroSeatStats, MacroSideTelemetry, MacroTelemetry, PackedMacroMeta, PackedSingleMacroMeta,
    SiblingDrainBatch, SingleMacroRunner, UnifiedAgentSpec, UnifiedSearchDrainBatch,
    UnifiedSearchSample, VSearchDrainBatch,
};
pub use ppo_env::{
    compute_opp_next_turn_targets, BootstrapMeta, DelayedTerminal, FinalAuxTargets,
    InitialEncodeMeta, OppBreakEvent, OppGroupSlice, OppTurnEvent, PpoAuditGame, PpoEnvConfig,
    PpoError, PpoStats, PpoVecEnv, SlotMode, StepMeta,
};
pub use replay::{encode_sample_refs, ReplayBuffer, SampledBatch};
pub use rgsc_buffer::{RgscBuffer, RgscEntry, RgscStats};
pub use search_rgsc_seed::{
    prepare_search_rgsc_restart, reconstruct_rgsc_entry_from_seed, validate_clean_search_source,
    SearchRgscSeedBuffer, SearchRgscSourceMeta, SearchRgscStats, SearchTrajectorySeed,
    ALLOWED_CLEAN_SEARCH_SOURCES, SEARCH_RGSC_DEFAULT_MAX_TURN, SEARCH_RGSC_DEFAULT_MIN_TURN,
    SEARCH_RGSC_MAX_PROB,
};

pub fn encoder_version() -> u32 {
    arknova_encode::ENCODER_V17_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::engine;
    use arknova_core::ids::{ActionKind, BuildingKind, CardId};
    use arknova_core::rng::GameRng;
    use arknova_core::state::{ActionKey, BuildVerb, Frame, GameState};
    use arknova_encode::v17::{encode_batch, EncodeConfig};
    use smallvec::SmallVec;

    /// Deterministic non-privileged mock NN evaluator keyed purely by public+actor v17 encoding.
    fn mock_eval(
        st: &GameState,
        opts: &[ActionKey],
        data: &arknova_core::data::GameData,
    ) -> (Vec<f32>, f32) {
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: false,
        };
        let b = encode_batch(&[(st, opts)], cfg, data);
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &x in &b.scalars {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        for &x in &b.sets {
            h ^= x as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        let val = (((h & 0xFFFF) as f32) / 32768.0) - 1.0;
        let mut logits = Vec::with_capacity(opts.len());
        for i in 0..opts.len() {
            let mut oh = h ^ (i as u64);
            for j in 0..3 {
                oh ^= b.option_words[i * 3 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            for j in 0..5 {
                oh ^= b.option_cards[i * 5 + j] as u64;
                oh = oh.wrapping_mul(0x100_0000_01B3);
            }
            let l = (((oh & 0xFFFF) as f32) / 32768.0) - 1.0;
            logits.push(l);
        }
        (logits, val)
    }

    /// Mandatory Unit Test 1 (Iron Law #4):
    /// Verify same-player sequential sub-decisions NEVER flip value sign,
    /// while crossing an actor change boundary flips sign EXACTLY ONCE!
    #[test]
    fn backup_sign_same_player_no_flip_opponent_flips() {
        let gd = game_data();
        let mut st0 = engine::new_game(42, gd, true);
        // Complete draft + setup to reach Seat 0's first Turn
        for _ in 0..8 {
            let o = engine::legal_options(&st0, gd);
            engine::step_trusted(&mut st0, &o[0], gd);
        }
        assert_eq!(engine::to_move(&st0), 0);
        assert!(matches!(st0.stack.last(), Some(Frame::Turn { player: 0 })));

        let opts0 = engine::legal_options(&st0, gd);
        // Pick a `Build` action (stays on Seat 0 in `ActBuild`!)
        let e0 = opts0
            .iter()
            .position(|o| {
                matches!(
                    o,
                    ActionKey::Act {
                        action: ActionKind::Build,
                        x: 0,
                        ..
                    }
                )
            })
            .expect("seat 0 can Build");
        let mut st1 = st0.clone();
        engine::step_trusted(&mut st1, &opts0[e0], gd);
        assert_eq!(
            engine::to_move(&st1),
            0,
            "ActBuild must still belong to actor 0"
        );
        let opts1 = engine::legal_options(&st1, gd);
        // Pick a Pavilion/Kiosk placement on Seat 0 -> ends turn -> transitions to Seat 1!
        let e1 = opts1
            .iter()
            .position(|o| {
                matches!(
                    o,
                    ActionKey::Build {
                        verb: BuildVerb::Build,
                        kind: BuildingKind::Pavilion | BuildingKind::Kiosk,
                        ..
                    }
                )
            })
            .expect("seat 0 can build pavilion/kiosk");
        let mut st2 = st1.clone();
        engine::step_trusted(&mut st2, &opts1[e1], gd);
        assert_eq!(
            engine::to_move(&st2),
            1,
            "After seat 0 finishes build, actor must be 1"
        );
        let opts2 = engine::legal_options(&st2, gd);

        // Manually construct 3-node chain: node 0 (actor 0) -> node 1 (actor 0) -> node 2 (actor 1)
        let mut rng = GameRng::fast(1);
        let mut search = GumbelSearch::start_with_budget(
            &st0,
            opts0.clone(),
            GumbelConfig::default(),
            4,
            true,
            &mut rng,
            gd,
        );
        let n0 = SearchNode::new(st0, opts0.clone(), &vec![0.0; opts0.len()], 0.0);
        let n1 = SearchNode::new(st1, opts1.clone(), &vec![0.0; opts1.len()], 0.0);
        let n2 = SearchNode::new(st2, opts2.clone(), &vec![0.0; opts2.len()], 0.0);
        search.worlds[0].nodes = vec![n0, n1, n2];
        search.worlds[0].nodes[0].children[e0] = Some(1);
        search.worlds[0].nodes[1].children[e1] = Some(2);

        // Case A: Same-player leaf (actor 0 -> actor 0): +0.80 must stay +0.80 at BOTH node 1 and node 0!
        let other_e1 = (e1 + 1) % opts1.len();
        search.backup(&[(0, e0), (1, other_e1)], 0.80, 0);
        assert!((search.worlds[0].nodes[1].q_value(other_e1) - 0.80).abs() < 1e-6);
        assert!((search.worlds[0].nodes[0].q_value(e0) - 0.80).abs() < 1e-6);

        // Case B: Opponent leaf (actor 1 evaluates +0.60 for seat 1 => -0.60 for seat 0!):
        // Node 2 (actor 1) records +0.60; Node 1 (actor 0) flips to -0.60; Node 0 (actor 0) stays -0.60 (avg with +0.80 = +0.10)!
        search.backup(&[(0, e0), (1, e1), (2, 0)], 0.60, 1);
        assert!(
            (search.worlds[0].nodes[2].q_value(0) - 0.60).abs() < 1e-6,
            "node 2 (actor 1) must record +0.60"
        );
        assert!(
            (search.worlds[0].nodes[1].q_value(e1) - (-0.60)).abs() < 1e-6,
            "node 1 (actor 0) must flip to -0.60"
        );
        assert!(
            (search.worlds[0].nodes[0].q_value(e0) - 0.10).abs() < 1e-6,
            "node 0 (actor 0) must NOT double-flip! expected (+0.80 - 0.60)/2 = +0.10, got {}",
            search.worlds[0].nodes[0].q_value(e0)
        );
    }

    /// Mandatory Unit Test 2 (Iron Law #4):
    /// Verify `act_build` 13-bucket stratification guarantees rare big buildings (Enclosure-5,
    /// Aviary, Reptile House, Aquariums) enter the root Gumbel candidate pool even when 40+
    /// Pavilion/Kiosk spots have massively higher priors!
    #[test]
    fn act_build_13_bucket_stratification_guarantees_big_building() {
        let gd = game_data();
        let mut st = engine::new_game(7, gd, true);
        for _ in 0..8 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        // Give Seat 0 upgraded Build + plenty of money so ALL building categories are legal!
        st.players[0].set_upgraded(ActionKind::Build);
        st.players[0].money = 50;
        // Start Build at strength 5
        let build_idx = st.players[0]
            .slots
            .iter()
            .position(|&a| a == ActionKind::Build)
            .unwrap();
        st.players[0].slots.remove(build_idx);
        st.players[0].slots.push(ActionKind::Build);
        let turn_opts = engine::legal_options(&st, gd);
        let act_build = turn_opts
            .iter()
            .find(|o| {
                matches!(
                    o,
                    ActionKey::Act {
                        action: ActionKind::Build,
                        x: 0,
                        ..
                    }
                )
            })
            .unwrap()
            .clone();
        engine::step_trusted(&mut st, &act_build, gd);
        assert!(matches!(st.stack.last(), Some(Frame::ActBuild { .. })));

        let opts = engine::legal_options(&st, gd);
        assert!(
            opts.len() >= 40,
            "expected >= 40 act_build options, got {}",
            opts.len()
        );

        // Adversarial logits: give Pavilion/Kiosk +10.0, all big buildings -10.0!
        let mut logits = Vec::with_capacity(opts.len());
        let mut legal_buckets = [false; N_BUILD_BUCKETS];
        for opt in &opts {
            let b = act_build_bucket(opt);
            legal_buckets[b] = true;
            if b <= 1 {
                logits.push(10.0f32);
            } else {
                logits.push(-10.0f32);
            }
        }
        // Confirm big building buckets (enc5=6, reptile=10, aviary=11) are legal
        assert!(legal_buckets[6], "enclosure size 5 should be legal");
        assert!(legal_buckets[10], "reptile house should be legal");
        assert!(legal_buckets[11], "aviary should be legal");

        let cfg = GumbelConfig {
            add_gumbel_noise: false,
            build_per_bucket_k: 2,
            build_max_cands: 24,
            ..GumbelConfig::default()
        };
        let mut rng = GameRng::fast(99);
        let mut search =
            GumbelSearch::start_with_budget(&st, opts.clone(), cfg, 16, true, &mut rng, gd);
        // Apply adversarial root logits; subsequent leaves use neutral mock eval
        let mut first = true;
        while !search.is_done() {
            let (ls, lo) = search.pending_eval().unwrap();
            let lo_vec = lo.to_vec();
            let ls_clone = ls.clone();
            if first {
                first = false;
                search.apply_eval(&logits, 0.0, gd);
            } else {
                let (l, v) = mock_eval(&ls_clone, &lo_vec, gd);
                search.apply_eval(&l, v, gd);
            }
        }
        let res = search.take_result().unwrap();
        let mut covered = [false; N_BUILD_BUCKETS];
        for &ci in &res.considered_cands {
            covered[act_build_bucket(&opts[ci])] = true;
        }
        for b in 0..N_BUILD_BUCKETS {
            if legal_buckets[b] {
                assert!(
                    covered[b],
                    "legal act_build bucket {b} was drowned out by high-prior pavilions!"
                );
            }
        }
    }

    fn run_gumbel_with_mock(
        st: &GameState,
        det_seed: u64,
        use_priv: bool,
        gd: &arknova_core::data::GameData,
    ) -> GumbelResult {
        use arknova_encode::v17::{encode_batch, EncodeConfig};
        let opts = engine::legal_options(st, gd);
        let cfg = GumbelConfig {
            add_gumbel_noise: true,
            use_privileged_value: use_priv,
            ..GumbelConfig::default()
        };
        let mut rng = GameRng::fast(det_seed);
        let mut search = GumbelSearch::start_with_budget(st, opts, cfg, 12, true, &mut rng, gd);
        while !search.is_done() {
            let (ls, lo) = search.pending_eval().unwrap();
            let ls_c = ls.clone();
            let lo_c = lo.to_vec();
            let (l, mut v) = mock_eval(&ls_c, &lo_c, gd);
            if use_priv {
                // Adversarial value check: hash EVERY encoded `priv_*` tensor bit into `v`!
                // If ANY single bit of true hidden state leaked past `determinize`, `r1 != r2`!
                let enc = encode_batch(
                    &[(&ls_c, lo_c.as_slice())],
                    EncodeConfig {
                        max_seats: 2,
                        privileged: true,
                        compact_option_cells: true,
                        omit_option_effects: true,
                        v18_housing: true,
                    },
                    gd,
                );
                let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
                for &x in &enc.priv_sets {
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x as u64);
                }
                for &x in &enc.priv_positions {
                    h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (x.to_bits() as u64);
                }
                for &x in &enc.priv_scalars {
                    h = h.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (x.to_bits() as u64);
                }
                let priv_signal = (((h >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
                v = 0.5 * v + 0.5 * priv_signal;
            }
            search.apply_eval(&l, v, gd);
        }
        search.take_result().unwrap()
    }

    fn scramble_all_6_hidden_zones(
        base: &GameState,
        actor: u8,
        gd: &arknova_core::data::GameData,
    ) -> GameState {
        let mut s = base.clone();
        let opp = 1 - (actor as usize);
        let mut r = GameRng::fast(0xDEAD_BEEF_CAFE_BABEu64 ^ (actor as u64));
        // Reseed true RNG differently
        s.rng = GameRng::fast(0x1111_2222_3333_4444);

        // Zones 1+2+3+4
        let mut pool = s.deck.clone();
        let mut pub_rem = s.players[opp].public_hand.clone();
        let mut kept = Vec::new();
        let mut hcnt = 0usize;
        for &c in &s.players[opp].hand {
            if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                pub_rem.remove(i);
                kept.push(c);
            } else {
                pool.push(c);
                hcnt += 1;
            }
        }
        let tcnt = s.players[opp].tucked.len();
        pool.extend_from_slice(&s.players[opp].tucked);
        let pshapes: Vec<(CardId, usize)> = s.players[opp]
            .marine_pouches
            .iter()
            .map(|(k, v)| (*k, v.len()))
            .collect();
        for (_, v) in &s.players[opp].marine_pouches {
            pool.extend_from_slice(v);
        }
        let display_hidden = matches!(
            s.stack.last(),
            Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
        );
        let mut dslots = Vec::new();
        if display_hidden {
            for (i, slot) in s.display.iter().enumerate() {
                if let Some(c) = *slot {
                    pool.push(c);
                    dslots.push(i);
                }
            }
        }
        r.shuffle(&mut pool);
        let mut pos = 0;
        kept.extend_from_slice(&pool[pos..pos + hcnt]);
        pos += hcnt;
        s.players[opp].hand = kept;
        s.players[opp].tucked = pool[pos..pos + tcnt].to_vec();
        pos += tcnt;
        s.players[opp].marine_pouches.clear();
        for (k, len) in pshapes.into_iter().rev() {
            let mut v = SmallVec::new();
            v.extend_from_slice(&pool[pos..pos + len]);
            pos += len;
            s.players[opp].marine_pouches.push((k, v));
        }
        if display_hidden {
            for i in dslots {
                s.display[i] = Some(pool[pos]);
                pos += 1;
            }
        }
        s.deck = pool[pos..].to_vec();

        // Zone 5: final_deck + final_discard + opp final_cards
        let mut fpool = s.final_deck.clone();
        let fdcnt = s.final_discard.len();
        fpool.extend_from_slice(&s.final_discard);
        let ofcnt = s.players[opp].final_cards.len();
        fpool.extend_from_slice(&s.players[opp].final_cards);
        r.shuffle(&mut fpool);
        s.players[opp].final_cards = SmallVec::from_slice(&fpool[..ofcnt]);
        s.final_discard = fpool[ofcnt..ofcnt + fdcnt].to_vec();
        s.final_deck = fpool[ofcnt + fdcnt..].to_vec();

        // Zone 6: action_draft opponent hidden zones
        if let Some(ref mut ad) = s.action_draft {
            let mut dp: Vec<_> = ad.packets[opp]
                .iter()
                .chain(ad.kept[opp].iter())
                .chain(ad.pool.iter())
                .copied()
                .collect();
            r.shuffle(&mut dp);
            let pl = ad.packets[opp].len();
            let kl = ad.kept[opp].len();
            ad.packets[opp] = SmallVec::from_slice(&dp[..pl]);
            ad.kept[opp] = SmallVec::from_slice(&dp[pl..pl + kl]);
            ad.pool = SmallVec::from_slice(&dp[pl + kl..]);
        }
        let _ = gd;
        s
    }

    /// Mandatory Unit Test 3 (Iron Law #4):
    /// Verify Gumbel MCTS search outputs are 100% BIT-IDENTICAL when scrambling ALL 6 hidden zones
    /// across `action_draft`, `setup_keep`, midgame (with pouches + final_discard), and endgame!
    #[test]
    fn gumbel_search_zero_leak_all_6_zones_across_4_phases() {
        let gd = game_data();
        let mut st = engine::new_game(314, gd, true);

        let check_zero_leak = |state: &GameState, label: &str| {
            let actor = engine::to_move(state);
            let scrambled = scramble_all_6_hidden_zones(state, actor, gd);
            for use_priv in [false, true] {
                let r1 = run_gumbel_with_mock(state, 999_999, use_priv, gd);
                let r2 = run_gumbel_with_mock(&scrambled, 999_999, use_priv, gd);
                assert_eq!(
                    r1.chosen_idx, r2.chosen_idx,
                    "{label} (priv={use_priv}): chosen_idx leaked!"
                );
                assert_eq!(
                    r1.improved_policy, r2.improved_policy,
                    "{label} (priv={use_priv}): improved_policy leaked!"
                );
                assert_eq!(
                    r1.root_q.to_bits(),
                    r2.root_q.to_bits(),
                    "{label} (priv={use_priv}): root_q leaked!"
                );
            }
        };

        // Phase 1: action_draft
        assert_eq!(st.stack.last().unwrap().kind_str(), "action_draft");
        check_zero_leak(&st, "action_draft");

        for _ in 0..6 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        // Phase 2: setup_keep (display hidden!)
        assert_eq!(st.stack.last().unwrap().kind_str(), "setup_keep");
        check_zero_leak(&st, "setup_keep");

        for _ in 0..2 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        // Phase 3: midgame with public_hand, tucked, marine_pouches, and final_discard populated!
        let p1_pub = st.players[1].hand[0];
        st.players[1].public_hand.push(p1_pub);
        let t1 = st.deck.pop().unwrap();
        st.players[1].tucked.push(t1);
        let pa = st.deck.pop().unwrap();
        let pb = st.deck.pop().unwrap();
        st.players[1].add_pouch_cards(gd.special.c401, &[pa, pb]);
        let fd = st.final_deck.pop().unwrap();
        st.final_discard.push(fd);
        check_zero_leak(&st, "midgame_pouches_final_discard");

        // Phase 4: endgame (near crossing, conservation=10 -> target=90, appeal=78 -> VP=-12 >= -18)
        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        assert!(is_endgame(&st, -18));
        check_zero_leak(&st, "endgame");
    }

    /// Mandatory Unit Test 4:
    /// Verify Synchronized Multi-World PIMC-Gumbel (`num_worlds = 4`) is 100% 0-bit zero-leak
    /// across ALL 6 hidden zones x 4 game phases (even hashing every `priv_*` bit into leaf value),
    /// and executes exact pooled multi-world Sequential Halving with valid normalized improved policy!
    #[test]
    fn multi_world_gumbel_zero_leak_all_6_zones_and_pooling() {
        let gd = game_data();
        let mut st = engine::new_game(314, gd, true);

        let run_mw =
            |state: &GameState, num_worlds: usize, budget: u32, use_priv: bool| -> GumbelResult {
                let opts = engine::legal_options(state, gd);
                let cfg = GumbelConfig {
                    add_gumbel_noise: false,
                    use_privileged_value: use_priv,
                    num_worlds,
                    ..GumbelConfig::default()
                };
                let mut rng = GameRng::fast(777_777);
                let mut search =
                    GumbelSearch::start_with_budget(state, opts, cfg, budget, true, &mut rng, gd);
                while !search.is_done() {
                    let pe: Vec<(usize, GameState, Vec<ActionKey>)> = search
                        .pending_evals()
                        .into_iter()
                        .map(|(wi, s, o)| (wi, s.clone(), o.to_vec()))
                        .collect();
                    assert!(!pe.is_empty());
                    for (wi, ls_c, lo_c) in pe {
                        let (l, mut v) = mock_eval(&ls_c, &lo_c, gd);
                        if use_priv {
                            let enc = encode_batch(
                                &[(&ls_c, lo_c.as_slice())],
                                EncodeConfig {
                                    max_seats: 2,
                                    privileged: true,
                                    compact_option_cells: true,
                                    omit_option_effects: true,
                                    v18_housing: true,
                                },
                                gd,
                            );
                            let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
                            for &x in &enc.priv_sets {
                                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x as u64);
                            }
                            for &x in &enc.priv_positions {
                                h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (x.to_bits() as u64);
                            }
                            for &x in &enc.priv_scalars {
                                h = h.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (x.to_bits() as u64);
                            }
                            let priv_signal = (((h >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
                            v = 0.5 * v + 0.5 * priv_signal;
                        }
                        search.apply_eval_world(wi, &l, v, gd);
                    }
                }
                let res = search.take_result().unwrap();
                let psum: f32 = res.improved_policy.iter().sum();
                assert!(
                    (psum - 1.0).abs() < 1e-4,
                    "improved_policy must sum to 1, got {psum}"
                );
                res
            };

        let check = |state: &GameState, label: &str| {
            let actor = engine::to_move(state);
            let scrambled = scramble_all_6_hidden_zones(state, actor, gd);
            for use_priv in [false, true] {
                let r1 = run_mw(state, 4, 32, use_priv);
                let r2 = run_mw(&scrambled, 4, 32, use_priv);
                assert_eq!(
                    r1.chosen_idx, r2.chosen_idx,
                    "{label} (K=4 priv={use_priv}) chosen_idx leaked!"
                );
                assert_eq!(
                    r1.improved_policy, r2.improved_policy,
                    "{label} (K=4 priv={use_priv}) policy leaked!"
                );
                assert_eq!(
                    r1.root_q.to_bits(),
                    r2.root_q.to_bits(),
                    "{label} (K=4 priv={use_priv}) root_q leaked!"
                );
                assert_eq!(r1.sims_done, 32, "{label} expected exact 32 pooled sims");
            }
        };

        check(&st, "action_draft");
        for _ in 0..6 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        check(&st, "setup_keep");
        for _ in 0..2 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let p1_pub = st.players[1].hand[0];
        st.players[1].public_hand.push(p1_pub);
        let t1 = st.deck.pop().unwrap();
        st.players[1].tucked.push(t1);
        let pa = st.deck.pop().unwrap();
        let pb = st.deck.pop().unwrap();
        st.players[1].add_pouch_cards(gd.special.c401, &[pa, pb]);
        let fd = st.final_deck.pop().unwrap();
        st.final_discard.push(fd);
        check(&st, "midgame_pouches_final_discard");
        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        check(&st, "endgame");
    }
}
