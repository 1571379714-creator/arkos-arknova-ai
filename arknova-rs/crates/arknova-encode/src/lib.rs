//! Pure-Rust zero-copy `v17`/`v18` feature encoder (`arknova/rl/encode.py` VERSION=17 + packed PPO fast-path).

pub mod public_history;
pub mod v17;
pub mod v21;
pub mod vocab;

pub use v17::{
    count_present_set_slots, encode_batch, encode_batch_packed_into,
    encode_batch_packed_v20_into, encode_batch_v20, encode_one_into, encode_one_packed_into,
    encode_one_packed_into_v20, encode_option_row_v20, encode_v20_global, option_build_cat, write_option_v20_extensions, EncodeConfig,
    EncodedBatch, EncodedBatchV20, PackedEncodeResult, PackedOptionBuffers,
    PackedStateBuffers, PACKED_SLOT_KIND_PAD,
};
pub use vocab::{
    CELL_FEATURES_V18, MAP_DYN_V20, N_CARDS, N_CELLS, N_WORDS, OPT_NUMBERS_V20,
    SET_EXTRA_V18, SET_EXTRA_V20, V20_GLOBAL_DIM, VERSION as ENCODER_V17_VERSION,
    VERSION as ENCODER_VERSION,
};

pub fn slice_scope() -> &'static str {
    arknova_core::SLICE_SCOPE
}

pub fn encoder_version() -> u32 {
    vocab::VERSION
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::engine;
    use arknova_core::ids::{ActionKind, BuildingKind, CardId, Continent};
    use arknova_core::state::{AnimalPlayVerb, BuildVerb, GameState, ProjectVerb};

    /// Exact mirror of `model.py:549` (`build_option_categories`) operating on encoded arrays.
    fn ref_build_cat_from_encoded(words: &[i16], numbers: &[f32]) -> u8 {
        let w0 = words[0];
        let w1 = words[1];
        let is_bld =
            w0 == vocab::WORD_BUILD || w0 == vocab::WORD_ENGINEER || w0 == vocab::WORD_BUILD_EXTRA;
        if !is_bld {
            return 12;
        }
        let kind_words = [
            vocab::word_id("pavilion"),
            vocab::word_id("kiosk"),
            vocab::word_id("enclosure"),
            vocab::word_id("petting_zoo"),
            vocab::word_id("small_aquarium"),
            vocab::word_id("large_aquarium"),
            vocab::word_id("reptile_house"),
            vocab::word_id("aviary"),
        ];
        let Some(kind_idx) = kind_words.iter().position(|&kw| kw == w1) else {
            return 12;
        };
        match kind_idx {
            0 => 0,
            1 => 1,
            2 => {
                let enc_size = ((numbers[0] * 5.0 - 1.0).round() as i32).clamp(1, 5) as u8;
                1 + enc_size
            }
            k => (k as u8) + 4,
        }
    }

    #[test]
    fn enum_word_ids_match_str_lookup() {
        for a in ActionKind::ALL {
            assert_eq!(v17::action_kind_word_id(a), vocab::word_id(a.as_str()));
        }
        for v in [
            BuildVerb::Build,
            BuildVerb::Engineer,
            BuildVerb::BuildExtra,
            BuildVerb::Place,
        ] {
            assert_eq!(v17::build_verb_word_id(v), vocab::word_id(v.as_str()));
        }
        for k in [
            BuildingKind::Enclosure,
            BuildingKind::Kiosk,
            BuildingKind::Pavilion,
            BuildingKind::PettingZoo,
            BuildingKind::ReptileHouse,
            BuildingKind::Aviary,
            BuildingKind::SmallAquarium,
            BuildingKind::LargeAquarium,
            BuildingKind::Unique,
            BuildingKind::Tunnel,
            BuildingKind::Removed,
        ] {
            assert_eq!(v17::building_kind_word_id(k), vocab::word_id(k.as_str()));
        }
        for v in [
            ProjectVerb::Support,
            ProjectVerb::PlayProject,
            ProjectVerb::PlayProjectDisplay,
            ProjectVerb::Release,
            ProjectVerb::PlayRelease,
            ProjectVerb::PlayReleaseDisplay,
        ] {
            assert_eq!(v17::project_verb_word_id(v), vocab::word_id(v.as_str()));
        }
        for v in [
            AnimalPlayVerb::Play,
            AnimalPlayVerb::PlayDisplay,
            AnimalPlayVerb::AquariumPlay,
            AnimalPlayVerb::AquariumPlayDisplay,
        ] {
            assert_eq!(v17::animal_play_verb_word_id(v), vocab::word_id(v.as_str()));
        }
        for c in Continent::ALL {
            assert_eq!(v17::continent_word_id(c), vocab::word_id(c.as_str()));
        }
    }

    #[test]
    fn encodes_opening_and_midgame_shapes() {
        let gd = game_data();
        let mut st = engine::new_game(0, gd, true);
        let opts = engine::legal_options(&st, gd);
        let cfg = EncodeConfig::default();
        let batch = encode_batch(&[(&st, opts.as_slice())], cfg, gd);
        assert_eq!(batch.batch_size, 1);
        assert_eq!(batch.scalars.len(), vocab::TOTAL_SCALARS_2P);
        assert_eq!(batch.sets.len(), vocab::N_SET_SLOTS_2P);
        assert_eq!(batch.total_options, opts.len());
        assert_eq!(batch.counts, vec![opts.len() as i32]);
        assert!(batch.pack_len >= 1);

        let mut states = Vec::with_capacity(40);
        let mut opt_vecs = Vec::with_capacity(40);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let o = engine::legal_options(&st, gd);
            let chosen = o[0].clone();
            states.push(st.clone());
            opt_vecs.push(o);
            engine::step_trusted(&mut st, &chosen, gd);
        }
        let pairs: Vec<_> = states
            .iter()
            .zip(opt_vecs.iter())
            .map(|(s, o)| (s, o.as_slice()))
            .collect();
        let b2 = encode_batch(&pairs, cfg, gd);
        assert_eq!(b2.batch_size, pairs.len());
        assert_eq!(b2.owner.len(), b2.total_options);
    }

    #[test]
    fn packed_matches_unpacked_and_build_cat_bit_exact() {
        let gd = game_data();
        let mut states = Vec::new();
        let mut opt_vecs = Vec::new();
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        for seed in [7u64, 42, 1337] {
            let mut st = engine::new_game(seed, gd, false);
            for step in 0..140 {
                if st.over {
                    break;
                }
                // Inject public_hand visibility midgame to exercise SLICE_OTHER_KNOWN too!
                if step == 30 {
                    let opp = 1 - (engine::to_move(&st) as usize);
                    if let Some(&c) = st.players[opp].hand.first() {
                        if !st.players[opp].public_hand.contains(&c) {
                            st.players[opp].public_hand.push(c);
                        }
                    }
                }
                let o = engine::legal_options(&st, gd);
                if step % 3 == 0 {
                    states.push(st.clone());
                    opt_vecs.push(o.clone());
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let chosen = o[(rng as usize) % o.len()].clone();
                engine::step_trusted(&mut st, &chosen, gd);
            }
        }
        let pairs: Vec<_> = states
            .iter()
            .zip(opt_vecs.iter())
            .map(|(s, o)| (s, o.as_slice()))
            .collect();
        let b = pairs.len();
        assert!(b >= 80);

        // Slice boundaries for slot_kind verification
        let slice_of = |slot_idx: usize| -> u8 {
            match slot_idx {
                0..24 => 0,
                24..72 => 1,
                72..120 => 2,
                120..126 => 3,
                126..138 => 4,
                138..143 => 5,
                143..167 => 6,
                _ => 7,
            }
        };

        for (v18, priv_on) in [(false, false), (true, false), (true, true)] {
            let cfg = EncodeConfig {
                max_seats: 2,
                privileged: priv_on,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: v18,
            };
            let ref_b = encode_batch(&pairs, cfg, gd);
            let se = cfg.set_extra_stride();
            let map_len = 2 * vocab::N_CELLS * cfg.cell_feature_stride();
            let m_cap = ref_b.total_options + 64;

            // Intentionally pre-fill ALL buffers with dirty sentinel values to verify 100% overwrite!
            let mut scalars = vec![-99.0f32; b * cfg.total_scalars()];
            let mut context = vec![-7i16; b * 2];
            let mut packed_card_ids = vec![-9i16; b * vocab::N_SET_SLOTS_2P];
            let mut packed_set_extras = vec![-5.0f32; b * vocab::N_SET_SLOTS_2P * se];
            let mut packed_slot_kind = vec![255u8; b * vocab::N_SET_SLOTS_2P];
            let mut maps_dyn = vec![255u8; b * map_len];
            let mut maps_bid = vec![-1i16; b * 2];
            let mut priv_sets = vec![-3i16; b * vocab::PRIV_SLOTS];
            let mut priv_pos = vec![-4.0f32; b * vocab::PRIV_SLOTS];
            let mut priv_sc = vec![-6.0f32; b * vocab::PRIV_SCALARS];

            let mut opt_words = vec![-1i16; m_cap * 3];
            let mut opt_cards = vec![-1i16; m_cap * 5];
            let mut opt_numbers = vec![-2.0f32; m_cap * 15];
            let mut opt_cells = vec![250u8; m_cap * vocab::MAX_OPTION_CELLS];
            let mut opt_slots = vec![-8i16; m_cap * 5];
            let mut opt_bcat = vec![99u8; m_cap];
            let mut counts = vec![-1i32; b];
            let mut owner = vec![-1i32; m_cap];

            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut packed_card_ids,
                packed_set_extras: &mut packed_set_extras,
                packed_slot_kind: &mut packed_slot_kind,
                maps_dyn: &mut maps_dyn,
                maps_bid: &mut maps_bid,
                priv_sets: if priv_on { Some(&mut priv_sets) } else { None },
                priv_positions: if priv_on { Some(&mut priv_pos) } else { None },
                priv_scalars: if priv_on { Some(&mut priv_sc) } else { None },
            };
            let mut ob = PackedOptionBuffers {
                option_words: &mut opt_words,
                option_cards: &mut opt_cards,
                option_numbers: &mut opt_numbers,
                option_cell_ids: &mut opt_cells,
                option_packed_slots: &mut opt_slots,
                option_build_cat: &mut opt_bcat,
                counts: &mut counts,
                owner: &mut owner,
            };

            let res = encode_batch_packed_into(&pairs, cfg, gd, &mut sb, Some(&mut ob))
                .expect("packed encode succeeded");
            assert_eq!(res.batch_size, b);
            assert_eq!(res.total_options, ref_b.total_options);
            assert_eq!(res.pack_len, ref_b.pack_len);

            // Bit-exact checks for shared state & option tensors
            assert_eq!(scalars, ref_b.scalars);
            assert_eq!(context, ref_b.context);
            assert_eq!(maps_dyn, ref_b.maps_dyn);
            assert_eq!(maps_bid, ref_b.maps_bid);
            if priv_on {
                assert_eq!(priv_sets, ref_b.priv_sets);
                assert_eq!(priv_pos, ref_b.priv_positions);
                assert_eq!(priv_sc, ref_b.priv_scalars);
            } else {
                // Verify priv buffers were NOT touched when priv_on == false
                assert!(priv_sets.iter().all(|&x| x == -3));
            }

            let m = res.total_options;
            assert_eq!(&opt_words[..m * 3], ref_b.option_words.as_slice());
            assert_eq!(&opt_cards[..m * 5], ref_b.option_cards.as_slice());
            assert_eq!(&opt_numbers[..m * 15], ref_b.option_numbers.as_slice());
            assert_eq!(
                &opt_cells[..m * vocab::MAX_OPTION_CELLS],
                ref_b.option_cells.as_slice()
            );
            assert_eq!(counts, ref_b.counts);
            for i in 0..m {
                assert_eq!(owner[i] as i64, ref_b.owner[i]);
                let ref_cat = ref_build_cat_from_encoded(
                    &opt_words[i * 3..(i + 1) * 3],
                    &opt_numbers[i * 15..(i + 1) * 15],
                );
                assert_eq!(opt_bcat[i], ref_cat, "build_cat mismatch at opt {i}");
            }

            // Verify packed card tokens match stable compaction of unpacked `sets > 0`
            let pl = res.pack_len;
            let mut off = 0usize;
            for bi in 0..b {
                let mut orig_to_packed = [0i16; vocab::N_SET_SLOTS_2P + 1];
                let mut p = 0usize;
                for orig in 0..vocab::N_SET_SLOTS_2P {
                    let cid = ref_b.sets[bi * vocab::N_SET_SLOTS_2P + orig];
                    if cid > 0 {
                        assert_eq!(packed_card_ids[bi * pl + p], cid);
                        assert_eq!(packed_slot_kind[bi * pl + p], slice_of(orig));
                        let dst_se = &packed_set_extras[(bi * pl + p) * se..(bi * pl + p + 1) * se];
                        let src_se = &ref_b.set_extras[(bi * vocab::N_SET_SLOTS_2P + orig) * se
                            ..(bi * vocab::N_SET_SLOTS_2P + orig + 1) * se];
                        assert_eq!(dst_se, src_se);
                        orig_to_packed[orig + 1] = (p + 1) as i16;
                        p += 1;
                    }
                }
                for pad in p..pl {
                    assert_eq!(packed_card_ids[bi * pl + pad], 0);
                    assert_eq!(packed_slot_kind[bi * pl + pad], PACKED_SLOT_KIND_PAD);
                    for k in 0..se {
                        assert_eq!(packed_set_extras[(bi * pl + pad) * se + k], 0.0);
                    }
                }
                // Verify option_packed_slots maps 1:1 to exact unpacked option_slots!
                let n = ref_b.counts[bi] as usize;
                for oi in 0..n {
                    let row = off + oi;
                    for j in 0..5 {
                        let ref_s = ref_b.option_slots[row * 5 + j] as usize;
                        let pk_s = opt_slots[row * 5 + j];
                        if ref_s == 0 {
                            assert_eq!(pk_s, 0);
                        } else {
                            assert_eq!(pk_s, orig_to_packed[ref_s]);
                            assert!(pk_s >= 1 && (pk_s as usize) <= pl);
                            assert_eq!(
                                packed_card_ids[bi * pl + (pk_s as usize) - 1],
                                opt_cards[row * 5 + j]
                            );
                        }
                    }
                }
                off += n;
            }

            // Also verify state-only (bootstrap) mode matches bit-for-bit!
            let mut sc2 = vec![-1.0f32; b * cfg.total_scalars()];
            let mut cx2 = vec![-1i16; b * 2];
            let mut pc2 = vec![-1i16; b * vocab::N_SET_SLOTS_2P];
            let mut pe2 = vec![-1.0f32; b * vocab::N_SET_SLOTS_2P * se];
            let mut pk2 = vec![200u8; b * vocab::N_SET_SLOTS_2P];
            let mut md2 = vec![200u8; b * map_len];
            let mut mb2 = vec![-1i16; b * 2];
            let mut ps2 = vec![-1i16; b * vocab::PRIV_SLOTS];
            let mut pp2 = vec![-1.0f32; b * vocab::PRIV_SLOTS];
            let mut pc_s2 = vec![-1.0f32; b * vocab::PRIV_SCALARS];
            let mut sb2 = PackedStateBuffers {
                scalars: &mut sc2,
                context: &mut cx2,
                packed_card_ids: &mut pc2,
                packed_set_extras: &mut pe2,
                packed_slot_kind: &mut pk2,
                maps_dyn: &mut md2,
                maps_bid: &mut mb2,
                priv_sets: if priv_on { Some(&mut ps2) } else { None },
                priv_positions: if priv_on { Some(&mut pp2) } else { None },
                priv_scalars: if priv_on { Some(&mut pc_s2) } else { None },
            };
            let res2 = encode_batch_packed_into(&pairs, cfg, gd, &mut sb2, None)
                .expect("bootstrap packed encode succeeded");
            assert_eq!(res2.total_options, 0);
            assert_eq!(res2.pack_len, pl);
            assert_eq!(sc2, scalars);
            assert_eq!(cx2, context);
            assert_eq!(&pc2[..b * pl], &packed_card_ids[..b * pl]);
            assert_eq!(&pe2[..b * pl * se], &packed_set_extras[..b * pl * se]);
            assert_eq!(&pk2[..b * pl], &packed_slot_kind[..b * pl]);
            assert_eq!(md2, maps_dyn);
            assert_eq!(mb2, maps_bid);
            if priv_on {
                assert_eq!(ps2, priv_sets);
                assert_eq!(pp2, priv_pos);
                assert_eq!(pc_s2, priv_sc);
            }
        }
    }

    /// Mutates hidden card IDENTITIES (not just order!) across all 6 hidden zones and verifies
    /// bit-identical public packed tensors (`scalars`, `context`, `packed_*`, `maps_*`, `option_*`).
    #[test]
    fn packed_zero_leak_six_hidden_zones_identity_mutation() {
        let gd = game_data();

        let mutate_hidden_identities = |orig: &GameState| -> GameState {
            let mut st = orig.clone();
            let actor = engine::to_move(&st) as usize;
            let opp = 1 - actor;

            // Collect opp unknown hand indices + deck cards -> swap identities between them!
            let pub_hand = st.players[opp].public_hand.clone();
            let unk_indices: Vec<usize> = st.players[opp]
                .hand
                .iter()
                .enumerate()
                .filter(|(_, c)| !pub_hand.contains(c))
                .map(|(i, _)| i)
                .collect();
            for (k, &hi) in unk_indices.iter().enumerate() {
                if k < st.deck.len() {
                    let dk_i = st.deck.len() - 1 - k;
                    std::mem::swap(&mut st.players[opp].hand[hi], &mut st.deck[dk_i]);
                }
            }
            // Swap opp tucked & marine pouches identities with deck
            for t in &mut st.players[opp].tucked {
                if let Some(d) = st.deck.first_mut() {
                    std::mem::swap(t, d);
                }
            }
            for (_, pouch_cards) in &mut st.players[opp].marine_pouches {
                for pc in pouch_cards.iter_mut() {
                    if st.deck.len() >= 3 {
                        std::mem::swap(pc, &mut st.deck[2]);
                    }
                }
            }
            // Swap opening display identities during ActionDraft / SetupKeep
            if matches!(
                st.stack.last(),
                Some(
                    arknova_core::state::Frame::ActionDraft { .. }
                        | arknova_core::state::Frame::SetupKeep { .. }
                )
            ) {
                for c in st.display.iter_mut().flatten() {
                    if let Some(d) = st.deck.get_mut(5) {
                        std::mem::swap(c, d);
                    }
                }
            }
            // Swap opp final_cards & final_discard identities with final_deck
            for fc in &mut st.players[opp].final_cards {
                if let Some(fd) = st.final_deck.first_mut() {
                    std::mem::swap(fc, fd);
                }
            }
            for fdis in &mut st.final_discard {
                if let Some(fd) = st.final_deck.last_mut() {
                    std::mem::swap(fdis, fd);
                }
            }
            // Mutate action_draft opp packet/kept/required/pool
            if let Some(ref mut ad) = st.action_draft {
                ad.packets[opp].reverse();
                ad.kept[opp].reverse();
                ad.required[opp] = None;
            }
            // Also reverse remaining deck order
            st.deck.reverse();
            st
        };

        #[derive(Debug, PartialEq)]
        struct PublicEnc {
            pack_len: usize,
            scalars: Vec<f32>,
            context: Vec<i16>,
            pcid: Vec<i16>,
            pse: Vec<f32>,
            psk: Vec<u8>,
            md: Vec<u8>,
            mb: Vec<i16>,
            ow: Vec<i16>,
            oc: Vec<i16>,
            on: Vec<f32>,
            ol: Vec<u8>,
            os: Vec<i16>,
            obc: Vec<u8>,
        }

        let encode_public = |st: &GameState| -> PublicEnc {
            let opts = engine::legal_options(st, gd);
            let cfg = EncodeConfig {
                max_seats: 2,
                privileged: false,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
            };
            let se = cfg.set_extra_stride();
            let map_len = 2 * vocab::N_CELLS * cfg.cell_feature_stride();
            let m = opts.len().max(1);
            let mut scalars = vec![0.0f32; cfg.total_scalars()];
            let mut context = vec![0i16; 2];
            let mut pcid = vec![0i16; vocab::N_SET_SLOTS_2P];
            let mut pse = vec![0.0f32; vocab::N_SET_SLOTS_2P * se];
            let mut psk = vec![0u8; vocab::N_SET_SLOTS_2P];
            let mut md = vec![0u8; map_len];
            let mut mb = vec![0i16; 2];
            let mut ow = vec![0i16; m * 3];
            let mut oc = vec![0i16; m * 5];
            let mut on = vec![0.0f32; m * 15];
            let mut ol = vec![0u8; m * vocab::MAX_OPTION_CELLS];
            let mut os = vec![0i16; m * 5];
            let mut obc = vec![0u8; m];
            let mut cnt = vec![0i32; 1];
            let mut own = vec![0i32; m];
            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut pcid,
                packed_set_extras: &mut pse,
                packed_slot_kind: &mut psk,
                maps_dyn: &mut md,
                maps_bid: &mut mb,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            let mut ob = PackedOptionBuffers {
                option_words: &mut ow,
                option_cards: &mut oc,
                option_numbers: &mut on,
                option_cell_ids: &mut ol,
                option_packed_slots: &mut os,
                option_build_cat: &mut obc,
                counts: &mut cnt,
                owner: &mut own,
            };
            let res =
                encode_batch_packed_into(&[(st, opts.as_slice())], cfg, gd, &mut sb, Some(&mut ob))
                    .expect("encode ok");
            let pl = res.pack_len;
            PublicEnc {
                pack_len: res.pack_len,
                scalars,
                context,
                pcid: pcid[..pl].to_vec(),
                pse: pse[..pl * se].to_vec(),
                psk: psk[..pl].to_vec(),
                md,
                mb,
                ow,
                oc,
                on,
                ol,
                os,
                obc,
            }
        };

        let mut st = engine::new_game(77, gd, false);
        // 1. ActionDraft phase
        assert_eq!(
            encode_public(&st),
            encode_public(&mutate_hidden_identities(&st))
        );
        // 2. SetupKeep phase
        for _ in 0..6 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        assert_eq!(
            encode_public(&st),
            encode_public(&mutate_hidden_identities(&st))
        );
        // 3. Midgame with opp public_hand, tucked, marine_pouches, final_discard populated
        for _ in 0..10 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let opp = 1 - (engine::to_move(&st) as usize);
        let pub_c = st.players[opp].hand[0];
        st.players[opp].public_hand.push(pub_c);
        let t1 = st.deck.pop().unwrap();
        st.players[opp].tucked.push(t1);
        let pa = st.deck.pop().unwrap();
        let pb = st.deck.pop().unwrap();
        st.players[opp].add_pouch_cards(gd.special.c401, &[pa, pb]);
        let fd = st.final_deck.pop().unwrap();
        st.final_discard.push(fd);
        let orig_pub = encode_public(&st);
        let mut_st = mutate_hidden_identities(&st);
        assert_ne!(
            st.players[opp].hand, mut_st.players[opp].hand,
            "opp hand identities must actually change"
        );
        assert_ne!(
            st.players[opp].final_cards, mut_st.players[opp].final_cards,
            "opp final identities must change"
        );
        assert_eq!(
            orig_pub,
            encode_public(&mut_st),
            "public packed encoding leaked hidden identities!"
        );
        // Suppress unused import warning on CardId
        let _ = CardId::NONE;
    }

    #[test]
    fn packed_zero_leak_and_parity_plan11_stored_cards() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(777, arknova_core::ids::MapId::Plan11, gd, false);
        for _ in 0..10 {
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let actor = engine::to_move(&st) as usize;
        let opp = 1 - actor;
        let my_s0 = st.deck.pop().unwrap();
        let my_s1 = st.deck.pop().unwrap();
        let opp_s0 = st.deck.pop().unwrap();
        let opp_s1 = st.deck.pop().unwrap();
        st.players[actor].stored_cards.extend_from_slice(&[my_s0, my_s1]);
        st.players[opp].stored_cards.extend_from_slice(&[opp_s0, opp_s1]);

        let opts = engine::legal_options(&st, gd);
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let encode_packed = |s: &arknova_core::state::GameState| -> (Vec<f32>, Vec<i16>, Vec<u8>) {
            let pl = count_present_set_slots(s).max(1);
            let se = cfg.set_extra_stride();
            let map_len = cfg.max_seats * vocab::N_CELLS * cfg.cell_feature_stride();
            let mut scalars = vec![0.0f32; cfg.total_scalars()];
            let mut context = vec![0i16; 2];
            let mut pcid = vec![0i16; pl];
            let mut pse = vec![0.0f32; pl * se];
            let mut psk = vec![0u8; pl];
            let mut md = vec![0u8; map_len];
            let mut mb = vec![0i16; cfg.max_seats];
            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut pcid,
                packed_set_extras: &mut pse,
                packed_slot_kind: &mut psk,
                maps_dyn: &mut md,
                maps_bid: &mut mb,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            encode_batch_packed_into(&[(s, opts.as_slice())], cfg, gd, &mut sb, None)
                .expect("encode ok");
            (scalars, pcid, psk)
        };

        let (sc1, pc1, pk1) = encode_packed(&st);
        // Actor's own 2 stored cards must appear with slice_kind=7
        let stored_ids: Vec<i16> = pc1
            .iter()
            .zip(pk1.iter())
            .filter_map(|(&cid, &k)| if k == 7 { Some(cid) } else { None })
            .collect();
        assert_eq!(stored_ids, vec![my_s0.0 as i16, my_s1.0 as i16]);

        // Mutating opponent's stored_cards identities (swapping with deck to preserve deck.len() & stored_cards.len()=2) MUST NOT change public encoding!
        let mut st_mut = st.clone();
        let alt0 = st_mut.deck[0];
        let alt1 = st_mut.deck[1];
        st_mut.deck[0] = opp_s0;
        st_mut.deck[1] = opp_s1;
        st_mut.players[opp].stored_cards.clear();
        st_mut.players[opp].stored_cards.extend_from_slice(&[alt0, alt1]);
        assert_ne!(st.players[opp].stored_cards, st_mut.players[opp].stored_cards);
        let (sc2, pc2, pk2) = encode_packed(&st_mut);
        assert_eq!(sc1, sc2, "opp stored_cards identity leaked into scalars!");
        assert_eq!(pc1, pc2, "opp stored_cards identity leaked into packed_card_ids!");
        assert_eq!(pk1, pk2, "opp stored_cards identity leaked into packed_slot_kind!");
    }

    #[test]
    fn enc_v20_prefix_bit_identity_and_packed_unpacked_parity() {
        let gd = game_data();
        let mut states = Vec::new();
        let mut opt_vecs = Vec::new();
        let mut rng: u64 = 0x5EED_C0DE_2026_2020;
        for seed in [11u64, 29, 103] {
            let mut st = engine::new_game(seed, gd, false);
            for step in 0..150 {
                if st.over {
                    break;
                }
                let o = engine::legal_options(&st, gd);
                if step % 3 == 0 {
                    states.push(st.clone());
                    opt_vecs.push(o.clone());
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let chosen = o[(rng as usize) % o.len()].clone();
                engine::step_trusted(&mut st, &chosen, gd);
            }
        }
        let pairs: Vec<_> = states
            .iter()
            .zip(opt_vecs.iter())
            .map(|(s, o)| (s, o.as_slice()))
            .collect();
        let b = pairs.len();
        assert!(b >= 80);

        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: true,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let leg = encode_batch(&pairs, cfg, gd);
        let v20_off = encode_batch_v20(&pairs, cfg, false, gd);
        assert!(!v20_off.enc_v20);
        assert!(v20_off.v20_global.is_empty());
        assert_eq!(leg.scalars, v20_off.base.scalars);
        assert_eq!(leg.set_extras, v20_off.base.set_extras);
        assert_eq!(leg.maps_dyn, v20_off.base.maps_dyn);
        assert_eq!(leg.option_numbers, v20_off.base.option_numbers);

        // enc_v20 = true (unpacked)
        let v20_on = encode_batch_v20(&pairs, cfg, true, gd);
        assert!(v20_on.enc_v20);
        assert_eq!(v20_on.v20_global.len(), b * vocab::V20_GLOBAL_DIM);
        assert!(v20_on.v20_global.iter().all(|x| x.is_finite()));
        assert!(v20_on.base.set_extras.iter().all(|x| x.is_finite()));
        assert!(v20_on.base.option_numbers.iter().all(|x| x.is_finite()));

        // Exact 0.00e+00 prefix bit-identity vs legacy v18!
        assert_eq!(leg.scalars, v20_on.base.scalars);
        assert_eq!(leg.context, v20_on.base.context);
        assert_eq!(leg.sets, v20_on.base.sets);
        assert_eq!(leg.maps_bid, v20_on.base.maps_bid);
        assert_eq!(leg.option_words, v20_on.base.option_words);
        assert_eq!(leg.option_cards, v20_on.base.option_cards);
        assert_eq!(leg.option_cells, v20_on.base.option_cells);
        let n_slots = cfg.n_set_slots();
        for i in 0..(b * n_slots) {
            let leg_sl = &leg.set_extras[i * vocab::SET_EXTRA_V18..(i + 1) * vocab::SET_EXTRA_V18];
            let v20_sl = &v20_on.base.set_extras[i * vocab::SET_EXTRA_V20..i * vocab::SET_EXTRA_V20 + vocab::SET_EXTRA_V18];
            assert_eq!(leg_sl, v20_sl, "set_extras prefix mismatch at slot {i}");
        }
        for i in 0..(b * cfg.max_seats * vocab::N_CELLS) {
            let leg_c = &leg.maps_dyn[i * vocab::CELL_FEATURES_V18..(i + 1) * vocab::CELL_FEATURES_V18];
            let v20_c = &v20_on.base.maps_dyn[i * vocab::MAP_DYN_V20..i * vocab::MAP_DYN_V20 + vocab::CELL_FEATURES_V18];
            assert_eq!(leg_c, v20_c, "maps_dyn prefix mismatch at cell {i}");
        }
        for i in 0..leg.total_options {
            let leg_n = &leg.option_numbers[i * vocab::OPTION_NUMBERS..(i + 1) * vocab::OPTION_NUMBERS];
            let v20_n = &v20_on.base.option_numbers[i * vocab::OPT_NUMBERS_V20..i * vocab::OPT_NUMBERS_V20 + vocab::OPTION_NUMBERS];
            assert_eq!(leg_n, v20_n, "option_numbers prefix mismatch at opt {i}");
        }

        // Packed v20 MUST match unpacked v20 bit-for-bit!
        let pl = v20_on.base.pack_len;
        let tot_m = v20_on.base.total_options;
        let mut scalars = vec![0.0f32; b * cfg.total_scalars()];
        let mut context = vec![0i16; b * 2];
        let mut pcid = vec![0i16; b * pl];
        let mut pse = vec![0.0f32; b * pl * vocab::SET_EXTRA_V20];
        let mut psk = vec![0u8; b * pl];
        let mut md = vec![0u8; b * cfg.max_seats * vocab::N_CELLS * vocab::MAP_DYN_V20];
        let mut mb = vec![0i16; b * cfg.max_seats];
        let mut ps = vec![0i16; b * vocab::PRIV_SLOTS];
        let mut pp = vec![0.0f32; b * vocab::PRIV_SLOTS];
        let mut pc = vec![0.0f32; b * vocab::PRIV_SCALARS];
        let mut ow = vec![0i16; tot_m * 3];
        let mut oc = vec![0i16; tot_m * 5];
        let mut on = vec![0.0f32; tot_m * vocab::OPT_NUMBERS_V20];
        let mut ol = vec![0u8; tot_m * vocab::MAX_OPTION_CELLS];
        let mut os = vec![0i16; tot_m * 5];
        let mut obc = vec![0u8; tot_m];
        let mut cnt = vec![0i32; b];
        let mut own = vec![0i32; tot_m];
        let mut vg = vec![0.0f32; b * vocab::V20_GLOBAL_DIM];
        let mut sb = PackedStateBuffers {
            scalars: &mut scalars,
            context: &mut context,
            packed_card_ids: &mut pcid,
            packed_set_extras: &mut pse,
            packed_slot_kind: &mut psk,
            maps_dyn: &mut md,
            maps_bid: &mut mb,
            priv_sets: Some(&mut ps),
            priv_positions: Some(&mut pp),
            priv_scalars: Some(&mut pc),
        };
        let mut ob = PackedOptionBuffers {
            option_words: &mut ow,
            option_cards: &mut oc,
            option_numbers: &mut on,
            option_cell_ids: &mut ol,
            option_packed_slots: &mut os,
            option_build_cat: &mut obc,
            counts: &mut cnt,
            owner: &mut own,
        };
        let res = encode_batch_packed_v20_into(&pairs, cfg, true, gd, &mut sb, Some(&mut ob), Some(&mut vg))
            .expect("packed v20 encode ok");
        assert_eq!(res.batch_size, b);
        assert_eq!(res.total_options, tot_m);
        assert_eq!(res.pack_len, pl);
        assert_eq!(scalars, v20_on.base.scalars);
        assert_eq!(md, v20_on.base.maps_dyn);
        assert_eq!(on, v20_on.base.option_numbers);
        assert_eq!(vg, v20_on.v20_global);
        // Verify packed set_extras for every non-zero card slot matches unpacked set_extras[0..18]
        for bi in 0..b {
            let mut p = 0usize;
            for si in 0..n_slots {
                let cid = v20_on.base.sets[bi * n_slots + si];
                if cid == 0 {
                    continue;
                }
                assert_eq!(pcid[bi * pl + p], cid);
                let u_se = &v20_on.base.set_extras[(bi * n_slots + si) * vocab::SET_EXTRA_V20..(bi * n_slots + si + 1) * vocab::SET_EXTRA_V20];
                let p_se = &pse[(bi * pl + p) * vocab::SET_EXTRA_V20..(bi * pl + p + 1) * vocab::SET_EXTRA_V20];
                assert_eq!(u_se, p_se, "packed vs unpacked v20 set_extras mismatch b={bi} p={p}");
                p += 1;
            }
        }
    }

    #[test]
    fn enc_v20_all_new_features_and_hidden_zone_invariance() {
        use arknova_core::hex::Building;
        use arknova_core::ids::{BonusTile, CellId, University};
        use arknova_core::state::{ActionKey, Frame, ProjectSlotOwner};

        let gd = game_data();
        let mut st = engine::new_game(42, gd, false);
        // Advance past opening draft into a Turn frame
        for _ in 0..40 {
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let me = engine::to_move(&st) as usize;
        let opp = 1 - me;
        let map_def = gd.map(st.players[me].zoo.map_id);
        let bits = &map_def.bits;

        // 1. Project 3-tier slots: set base_projects[0] to pos1=Blocked, pos2=me, pos3=opp
        // and base_projects[1] to pos1=None(open), pos2=Blocked, pos3=None(open)
        let pid0 = st.base_projects[0];
        st.project_tokens.retain(|x| x.0 != pid0);
        st.set_project_token(pid0, 1, ProjectSlotOwner::Blocked);
        st.set_project_token(pid0, 2, ProjectSlotOwner::Player(me as u8));
        st.set_project_token(pid0, 3, ProjectSlotOwner::Player(opp as u8));

        let pid1 = st.base_projects[1];
        st.project_tokens.retain(|x| x.0 != pid1);
        st.set_project_token(pid1, 2, ProjectSlotOwner::Blocked);

        // 2. Place two adjacent size-2 standard enclosures + PettingZoo(used=1/3) + ReptileHouse(used=2/5) + Aviary(used=3/5)
        let plain_cells: Vec<usize> = (0..vocab::N_CELLS)
            .filter(|&i| (bits.plain_mask & (1u64 << i)) != 0)
            .collect();
        // Find a 4-cell chain of adjacent plain cells (a, b, c, d) so EncA={a,b} and EncB={c,d} are adjacent!
        let mut enc_pair: Option<(usize, usize, usize, usize)> = None;
        'outer: for &a in &plain_cells {
            let mut nb_a = bits.nbr_mask[a] & bits.plain_mask;
            while nb_a != 0 {
                let b_c = nb_a.trailing_zeros() as usize;
                nb_a &= nb_a - 1;
                let mut nb_b = bits.nbr_mask[b_c] & bits.plain_mask & !((1u64 << a) | (1u64 << b_c));
                while nb_b != 0 {
                    let c = nb_b.trailing_zeros() as usize;
                    nb_b &= nb_b - 1;
                    let nb_c = bits.nbr_mask[c] & bits.plain_mask & !((1u64 << a) | (1u64 << b_c) | (1u64 << c));
                    if nb_c != 0 {
                        let d = nb_c.trailing_zeros() as usize;
                        enc_pair = Some((a, b_c, c, d));
                        break 'outer;
                    }
                }
            }
        }
        let (ca, cb, cc, cd) = enc_pair.expect("4-cell plain chain");
        let used_mask = (1u64 << ca) | (1u64 << cb) | (1u64 << cc) | (1u64 << cd);
        let free_plain: Vec<usize> = plain_cells
            .iter()
            .copied()
            .filter(|&i| (used_mask & (1u64 << i)) == 0)
            .collect();
        let n_fp = free_plain.len();
        let pz_cell = free_plain[n_fp - 1];
        let rh_cell = free_plain[n_fp - 2];
        let av_cell = free_plain[n_fp - 3];

        st.players[me].zoo.buildings.clear();
        st.players[me].zoo.cell_owner = [CellId::INVALID; vocab::N_CELLS];
        let add_bldg = |pl: &mut arknova_core::state::Player, id: u8, kind: BuildingKind, size: u8, cells: u64, occupied: bool, used: u8| {
            pl.zoo.buildings.push(Building {
                id,
                kind,
                size,
                cells,
                occupied,
                used,
                name: CardId::NONE,
                extra_size: 0,
            });
            let mut m = cells;
            while m != 0 {
                let ci = m.trailing_zeros() as usize;
                m &= m - 1;
                pl.zoo.cell_owner[ci] = id;
            }
        };
        add_bldg(&mut st.players[me], 0, BuildingKind::Enclosure, 2, (1u64 << ca) | (1u64 << cb), false, 0);
        add_bldg(&mut st.players[me], 1, BuildingKind::Enclosure, 2, (1u64 << cc) | (1u64 << cd), true, 0);
        add_bldg(&mut st.players[me], 2, BuildingKind::PettingZoo, 3, 1u64 << pz_cell, false, 1);
        add_bldg(&mut st.players[me], 3, BuildingKind::ReptileHouse, 5, 1u64 << rh_cell, false, 2);
        add_bldg(&mut st.players[me], 4, BuildingKind::Aviary, 5, 1u64 << av_cell, false, 3);
        st.players[me].zoo.sync_masks(bits);

        // 3. Populate v20_global fields
        st.players[me].workers_out = [1, 0, 2, 1];
        st.players[opp].workers_out = [0, 1, 0, 2];
        st.players[me].tucked.push(CardId(1));
        st.players[me].tucked.push(CardId(2));
        st.players[opp].tucked.push(CardId(3));
        st.players[me].marine_pouches.push((CardId(10), [CardId(4), CardId(5), CardId(6)].into_iter().collect()));
        st.players[opp].marine_pouches.push((CardId(11), [CardId(7)].into_iter().collect()));
        st.players[me].development_claims = 0b0101;
        st.players[opp].development_claims = 0b0010;
        st.players[me].turns_taken = 16;
        st.players[opp].turns_taken = 15;
        st.players[me].camouflages.push(CardId(20));
        st.players[opp].camouflages.push(CardId(21));
        st.players[opp].camouflages.push(CardId(22));
        st.final_card_discarded = true;
        st.break_by = Some(opp as u8);
        // Held tile Sponsor (idx 8): claimed & unused for me, claimed & USED for opp
        st.players[me].claim_track_tile(BonusTile::Sponsor);
        st.players[opp].claim_track_tile(BonusTile::Sponsor);
        st.players[opp].mark_track_tile_used(BonusTile::Sponsor);
        // Instant tile Money10 (idx 0): claimed & marked used for me
        st.players[me].claim_track_tile(BonusTile::Money10);
        st.players[me].mark_track_tile_used(BonusTile::Money10);
        // Passive tile SnapAndHandLimit1 (idx 14): claimed for opp
        st.players[opp].claim_track_tile(BonusTile::SnapAndHandLimit1);

        // 4. Construct a Build frame + synthetic Build options (one on a bonus cell adjacent to EncA, one BuildExtra)
        let bonus_cell = (0..vocab::N_CELLS)
            .find(|&i| map_def.cells[i].bonus.is_some() && (st.players[me].zoo.occ_mask & (1u64 << i)) == 0)
            .expect("free bonus cell");
        let adj_to_enca = (0..vocab::N_CELLS)
            .find(|&i| ((bits.nbr_mask[ca] | bits.nbr_mask[cb]) & (1u64 << i)) != 0 && (st.players[me].zoo.occ_mask & (1u64 << i)) == 0 && (bits.plain_mask & (1u64 << i)) != 0)
            .expect("empty plain cell adjacent to EncA");
        st.stack.push(Frame::ActBuild {
            player: me as u8,
            budget: 5,
            built: Default::default(),
            upgraded: false,
            variant: 1,
            terrain: 0,
            normal_done: false,
            engineer_used: false,
            extra_done: false,
        });
        let opts = vec![
            ActionKey::Build {
                verb: BuildVerb::Build,
                kind: BuildingKind::Kiosk,
                size: 1,
                cells: 1u64 << adj_to_enca,
            },
            ActionKey::Build {
                verb: BuildVerb::BuildExtra,
                kind: BuildingKind::Pavilion,
                size: 1,
                cells: 1u64 << bonus_cell,
            },
            ActionKey::Done,
        ];

        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let batch = encode_batch_v20(&[(&st, opts.as_slice())], cfg, true, gd);

        // Check (a) Conservation project 3-tier slots
        let p0_slot = 126usize; // SLICE_PROJECTS
        let p0_se = &batch.base.set_extras[p0_slot * vocab::SET_EXTRA_V20..(p0_slot + 1) * vocab::SET_EXTRA_V20];
        // pos1=Blocked => [0,0,0], pos2=me => [1,0,0], pos3=opp => [0,1,0]
        assert_eq!(&p0_se[9..18], &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let p1_slot = 127usize;
        let p1_se = &batch.base.set_extras[p1_slot * vocab::SET_EXTRA_V20..(p1_slot + 1) * vocab::SET_EXTRA_V20];
        // pos1=open => [0,0,1], pos2=Blocked => [0,0,0], pos3=open => [0,0,1]
        assert_eq!(&p1_se[9..18], &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

        // Check (b) maps_dyn[13..21] for me (seat 0 in perspective)
        let md_me = |ci: usize| &batch.base.maps_dyn[ci * vocab::MAP_DYN_V20..(ci + 1) * vocab::MAP_DYN_V20];
        // EncA (empty size 2): rem=2, used=0; EncB (occupied size 2): rem=0, used=2
        assert_eq!((md_me(ca)[13], md_me(ca)[14]), (2, 0));
        assert_eq!((md_me(cc)[13], md_me(cc)[14]), (0, 2));
        // PettingZoo(1/3): rem=2, used=1; ReptileHouse(2/5): rem=3, used=2; Aviary(3/5): rem=2, used=3
        assert_eq!((md_me(pz_cell)[13], md_me(pz_cell)[14]), (2, 1));
        assert_eq!((md_me(rh_cell)[13], md_me(rh_cell)[14]), (3, 2));
        assert_eq!((md_me(av_cell)[13], md_me(av_cell)[14]), (2, 3));
        // Boundary separation: cell cb is adjacent to ca (same bldg 0) AND cc (different bldg 1)
        // So cb's same_bldg_nbr sum MUST be exactly 1 (only ca, NOT cc!)
        let cb_same_cnt: u8 = md_me(cb)[15..21].iter().sum();
        let cc_same_cnt: u8 = md_me(cc)[15..21].iter().sum();
        assert_eq!(cb_same_cnt, 1, "cb must link only to ca, not adjacent EncB cell cc");
        assert_eq!(cc_same_cnt, 1, "cc must link only to cd, not adjacent EncA cell cb");

        // Check (c) option_numbers[15..27]
        let on0 = &batch.base.option_numbers[0..vocab::OPT_NUMBERS_V20];
        let on1 = &batch.base.option_numbers[vocab::OPT_NUMBERS_V20..2 * vocab::OPT_NUMBERS_V20];
        let on2 = &batch.base.option_numbers[2 * vocab::OPT_NUMBERS_V20..3 * vocab::OPT_NUMBERS_V20];
        assert!((on0[15] - 2.0 / 20.0).abs() < 1e-6, "Build size-1 Kiosk costs 2");
        assert!(on0[24] >= 1.0 / 6.0 - 1e-6, "Kiosk adjacent to EncA must see >=1 adj building");
        assert!((on1[15] - 3.0 / 20.0).abs() < 1e-6, "Unupgraded BuildExtra costs 3");
        let bonus_sum: f32 = on1[18..24].iter().sum();
        assert!(bonus_sum > 0.0, "Build on bonus_cell must report covered bonus");
        assert_eq!(&on2[15..vocab::OPT_NUMBERS_V20], &[0.0f32; 19], "Non-build Done option must have zero v20 suffix");

        // Check (d) v20_global[0..70]
        let vg = &batch.v20_global;
        assert_eq!(&vg[0..4], &[0.5, 0.0, 1.0, 0.5]);
        assert_eq!(&vg[4..8], &[0.0, 0.5, 0.0, 1.0]);
        assert!((vg[8] - 1.0 / 3.0).abs() < 1e-6 && (vg[9] - 2.0 / 3.0).abs() < 1e-6);
        assert!((vg[10] - 2.0 / 5.0).abs() < 1e-6 && (vg[11] - 3.0 / 5.0).abs() < 1e-6);
        assert!((vg[12] - 3.0 / 5.0).abs() < 1e-6 && (vg[13] - 2.0 / 5.0).abs() < 1e-6);
        assert_eq!(&vg[14..20], &[0.0; 6], "opp has no special enclosures built");
        assert!((vg[20] - 0.2).abs() < 1e-6); // me tucked 2/10
        assert!((vg[21] - 0.3).abs() < 1e-6); // me pouches 3/10
        assert!((vg[22] - 0.5).abs() < 1e-6); // me dev_claims 2/4
        assert!((vg[23] - 16.0 / 40.0).abs() < 1e-6); // me turns 16/40
        assert!((vg[24] - 0.25).abs() < 1e-6); // me camouflages 1/4
        assert!((vg[25] - 0.1).abs() < 1e-6); // opp tucked 1/10
        assert!((vg[26] - 0.1).abs() < 1e-6); // opp pouches 1/10
        assert!((vg[27] - 0.25).abs() < 1e-6); // opp dev_claims 1/4
        assert!((vg[28] - 15.0 / 40.0).abs() < 1e-6); // opp turns 15/40
        assert!((vg[29] - 0.5).abs() < 1e-6); // opp camouflages 2/4
        for (i, &uni) in University::ANIMAL.iter().enumerate() {
            let expected = f32::from(arknova_core::effects::can_take_university(&st, opp as u8, uni, false));
            assert_eq!(vg[30 + i], expected);
        }
        assert_eq!(&vg[36..40], &[1.0, 0.0, 1.0, 0.0]); // final_card_discarded=1, break_by=opp
        assert_eq!(vg[40], 1.0, "me Money10 claimed");
        assert_eq!(vg[40 + 8], 1.0, "me Sponsor held & unused");
        assert_eq!(vg[55 + 8], 0.0, "opp Sponsor already used => 0");
        assert_eq!(vg[55 + 14], 1.0, "opp SnapAndHandLimit1 claimed => 1");

        // 5. Hidden-zone invariance check on v20_global: scrambling hidden card IDs MUST produce 0-bit diff!
        let mut st_scram = st.clone();
        st_scram.deck.reverse();
        st_scram.players[opp].hand.reverse();
        st_scram.players[opp].final_cards.reverse();
        st_scram.players[opp].tucked[0] = CardId(99);
        st_scram.players[opp].marine_pouches[0].1[0] = CardId(100);
        let mut vg_scram = vec![0.0f32; vocab::V20_GLOBAL_DIM];
        encode_v20_global(&st_scram, gd, &mut vg_scram);
        assert_eq!(vg.as_slice(), vg_scram.as_slice(), "v20_global leaked hidden card identity!");
    }

    #[test]
    fn enc_v20_animal_universities_and_release_extra_workers() {
        use arknova_core::ids::{CardId, University};
        use arknova_core::state::{ActionKey, Frame, ProjectTarget, ProjectVerb, ReleaseChoice};

        let gd = game_data();
        let mut st = engine::new_game(77, gd, false);
        for _ in 0..40 {
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }

        // 1. All 6 Marine Worlds animal universities + 3 base universities
        let mut uni_opts: Vec<ActionKey> = University::ANIMAL
            .iter()
            .map(|&u| ActionKey::University {
                uni: u,
                extra_workers: 1,
            })
            .collect();
        uni_opts.push(ActionKey::University {
            uni: University::Hand,
            extra_workers: 0,
        });
        uni_opts.push(ActionKey::University {
            uni: University::Science2,
            extra_workers: 0,
        });
        uni_opts.push(ActionKey::University {
            uni: University::ScienceRep,
            extra_workers: 0,
        });

        // 2. Release ProjectSupport with release=Some(_) and extra_workers = 0, 1, 2
        let pid = st.base_projects[0];
        let mut rel_opts: Vec<ActionKey> = (0u8..=2u8)
            .map(|ew| ActionKey::ProjectSupport {
                verb: ProjectVerb::Release,
                target: ProjectTarget::Card(pid),
                pos: 2,
                token: 0,
                payments: Default::default(),
                release: Some(ReleaseChoice {
                    animal: CardId(1),
                    ordinary: None,
                    alloc: Default::default(),
                }),
                extra_workers: ew,
            })
            .collect();
        // Also non-release Support with extra_workers = 2
        rel_opts.push(ActionKey::ProjectSupport {
            verb: ProjectVerb::Support,
            target: ProjectTarget::Card(pid),
            pos: 1,
            token: 0,
            payments: Default::default(),
            release: None,
            extra_workers: 2,
        });

        let mut all_opts = uni_opts;
        all_opts.extend(rel_opts);
        let m = all_opts.len();
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let b_v18 = encode_batch(&[(&st, all_opts.as_slice())], cfg, gd);
        let b_v20 = encode_batch_v20(&[(&st, all_opts.as_slice())], cfg, true, gd);
        assert_eq!(vocab::OPT_NUMBERS_V20, 34);

        // Under v18, all 6 animal universities collapse to identical rows (backward compat verified)
        for i in 1..6 {
            assert_eq!(
                &b_v18.option_words[0..3],
                &b_v18.option_words[i * 3..(i + 1) * 3]
            );
            assert_eq!(
                &b_v18.option_numbers[0..vocab::OPTION_NUMBERS],
                &b_v18.option_numbers[i * vocab::OPTION_NUMBERS..(i + 1) * vocab::OPTION_NUMBERS]
            );
        }

        // Prefix [0..15] MUST stay 100% bit-identical to v18 across all options!
        for i in 0..m {
            assert_eq!(
                &b_v18.option_numbers[i * vocab::OPTION_NUMBERS..(i + 1) * vocab::OPTION_NUMBERS],
                &b_v20.base.option_numbers[i * vocab::OPT_NUMBERS_V20..i * vocab::OPT_NUMBERS_V20 + vocab::OPTION_NUMBERS],
                "prefix [0..15] mismatch at opt {i}"
            );
        }

        // Under v20, the 6 animal universities have 6 distinct one-hot entries in [27..33]
        for i in 0..6 {
            let row = &b_v20.base.option_numbers[i * 34..(i + 1) * 34];
            assert_eq!(&row[15..27], &[0.0f32; 12]);
            for j in 0..6 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert_eq!(row[27 + j], want, "animal uni {i} slot {j}");
            }
            assert_eq!(row[33], 0.0);
        }
        // Base universities (indices 6, 7, 8) have all zeros in [27..34]
        for i in 6..9 {
            let row = &b_v20.base.option_numbers[i * 34..(i + 1) * 34];
            assert_eq!(&row[27..34], &[0.0f32; 7]);
        }
        // Release ProjectSupport (indices 9, 10, 11 -> ew=0,1,2) & Support (index 12 -> ew=2)
        for (idx, ew) in [(9usize, 0.0f32), (10, 1.0), (11, 2.0), (12, 2.0)] {
            let row = &b_v20.base.option_numbers[idx * 34..(idx + 1) * 34];
            assert_eq!(&row[15..33], &[0.0f32; 18]);
            assert!((row[33] - ew / 3.0).abs() < 1e-6, "ProjectSupport idx={idx} ew={ew} got {}", row[33]);
        }

        // Packed v20 MUST match unpacked option_numbers bit-for-bit!
        let pl = b_v20.base.pack_len;
        let mut scalars = vec![0.0f32; cfg.total_scalars()];
        let mut context = vec![0i16; 2];
        let mut pcid = vec![0i16; pl];
        let mut pse = vec![0.0f32; pl * vocab::SET_EXTRA_V20];
        let mut psk = vec![0u8; pl];
        let mut md = vec![0u8; cfg.max_seats * vocab::N_CELLS * vocab::MAP_DYN_V20];
        let mut mb = vec![0i16; cfg.max_seats];
        let mut ow = vec![0i16; m * 3];
        let mut oc = vec![0i16; m * 5];
        let mut on = vec![0.0f32; m * vocab::OPT_NUMBERS_V20];
        let mut ol = vec![0u8; m * vocab::MAX_OPTION_CELLS];
        let mut os = vec![0i16; m * 5];
        let mut obc = vec![0u8; m];
        let mut cnt = vec![0i32; 1];
        let mut own = vec![0i32; m];
        let mut vg = vec![0.0f32; vocab::V20_GLOBAL_DIM];
        let mut sb = PackedStateBuffers {
            scalars: &mut scalars,
            context: &mut context,
            packed_card_ids: &mut pcid,
            packed_set_extras: &mut pse,
            packed_slot_kind: &mut psk,
            maps_dyn: &mut md,
            maps_bid: &mut mb,
            priv_sets: None,
            priv_positions: None,
            priv_scalars: None,
        };
        let mut ob = PackedOptionBuffers {
            option_words: &mut ow,
            option_cards: &mut oc,
            option_numbers: &mut on,
            option_cell_ids: &mut ol,
            option_packed_slots: &mut os,
            option_build_cat: &mut obc,
            counts: &mut cnt,
            owner: &mut own,
        };
        encode_batch_packed_v20_into(&[(&st, all_opts.as_slice())], cfg, true, gd, &mut sb, Some(&mut ob), Some(&mut vg))
            .expect("packed v20 encode ok");
        assert_eq!(on, b_v20.base.option_numbers);
        assert_eq!(vg, b_v20.v20_global);
    }

    #[test]
    fn enc_v20_rem_euclid_and_six_hidden_zones_zero_leak() {
        use arknova_core::ids::MapId;
        use arknova_core::state::{ActionKey, Frame};

        let gd = game_data();
        let mut st = engine::new_game_with_map(20269941, MapId::Plan11, gd, false);
        // Advance past opening setup so display is visible and Turn frame is active for player 0
        for _ in 0..10 {
            if matches!(st.stack.last(), Some(Frame::Turn { player: 0 })) {
                break;
            }
            let opts = engine::legal_options(&st, gd);
            if opts.is_empty() {
                break;
            }
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        st.stack.clear();
        st.stack.push(Frame::Turn { player: 0 });

        // 1) RT-66: verify v18 native prefix bit-identity across enc_v20=false/true on display_mark & Target(1)
        let disp_cid = st.display[0].expect("display[0] present");
        st.set_display_mark(disp_cid, 1);
        let opts = vec![ActionKey::Target(1), ActionKey::Target(0)];
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let b_v18 = encode_batch_v20(&[(&st, opts.as_slice())], cfg, false, gd);
        let b_base = encode_batch_v20(&[(&st, opts.as_slice())], cfg, true, gd);
        // Target(1) when fplayer=0: ((0 - 1) % 2) == -1 -> option_numbers[0] == 0.0, bit-identical to v18!
        assert_eq!(
            b_base.base.option_numbers[0], b_v18.base.option_numbers[0],
            "Target(1) v18 prefix col 0 must be bit-identical under enc_v20=true"
        );
        // Display mark rel seat in unpacked set_extras slot SLICE_DISPLAY + 0, col 3 must match v18 (-1.0)!
        let disp_slot = v17::SLICE_DISPLAY;
        let rel_unpacked = b_base.base.set_extras[disp_slot * vocab::SET_EXTRA_V20 + 3];
        assert_eq!(
            rel_unpacked,
            b_v18.base.set_extras[disp_slot * vocab::SET_EXTRA_V18 + 3],
            "unpacked display_mark v18 prefix col 3 must match v18 (-1.0)"
        );

        // 2) Mutate ALL 6 hidden zones + RNG while keeping zone counts identical; verify exact 0-bit diff!
        let mut st_mut = st.clone();
        // Ensure opponent has non-empty hidden zones to scramble meaningfully
        if st_mut.players[1].hand.len() >= 2 {
            let c_a = st_mut.players[1].hand[0];
            let c_b = st_mut.deck[0];
            st_mut.players[1].hand[0] = c_b;
            st_mut.deck[0] = c_a;
            st_mut.players[1].public_hand.clear();
            st.players[1].public_hand.clear();
        }
        // Populate both states with same-length hidden tucked, marine_pouches, stored_cards, final_cards
        let filler_a = CardId(10);
        let filler_b = CardId(20);
        st.players[1].tucked.push(filler_a);
        st_mut.players[1].tucked.push(filler_b);
        st.players[1].add_pouch_cards(CardId(1), &[filler_a]);
        st_mut.players[1].add_pouch_cards(CardId(1), &[filler_b]);
        st.players[1].stored_cards.push(filler_a);
        st_mut.players[1].stored_cards.push(filler_b);
        // Scramble hidden deck, final_deck, opp final_cards, and RNG
        st_mut.deck.reverse();
        st_mut.final_deck.reverse();
        if let Some(&fc_alt) = st_mut.final_deck.first() {
            if !st_mut.players[1].final_cards.is_empty() {
                st_mut.players[1].final_cards[0] = fc_alt;
            }
        }
        let _ = st_mut.rng.randrange(999_999);

        let b1 = encode_batch_v20(&[(&st, opts.as_slice())], cfg, true, gd);
        let b2 = encode_batch_v20(&[(&st_mut, opts.as_slice())], cfg, true, gd);
        assert_eq!(b1.base.scalars, b2.base.scalars, "v20 scalar leak across 6 hidden zones!");
        assert_eq!(b1.base.sets, b2.base.sets, "v20 sets leak across 6 hidden zones!");
        assert_eq!(b1.base.set_extras, b2.base.set_extras, "v20 set_extras leak across 6 hidden zones!");
        assert_eq!(b1.base.maps_dyn, b2.base.maps_dyn, "v20 maps_dyn leak across 6 hidden zones!");
        assert_eq!(b1.base.option_numbers, b2.base.option_numbers, "v20 option_numbers leak!");
        assert_eq!(b1.v20_global, b2.v20_global, "v20_global leak across 6 hidden zones!");

        // Packed v20 MUST also have exact 0-bit diff AND packed display_mark rel == +1.0!
        let enc_packed = |s: &GameState| {
            let pl = count_present_set_slots(s).max(1);
            let m = opts.len();
            let mut scalars = vec![0.0f32; cfg.total_scalars()];
            let mut context = vec![0i16; 2];
            let mut pcid = vec![0i16; pl];
            let mut pse = vec![0.0f32; pl * vocab::SET_EXTRA_V20];
            let mut psk = vec![0u8; pl];
            let mut md = vec![0u8; cfg.max_seats * vocab::N_CELLS * vocab::MAP_DYN_V20];
            let mut mb = vec![0i16; cfg.max_seats];
            let mut ow = vec![0i16; m * 3];
            let mut oc = vec![0i16; m * 5];
            let mut on = vec![0.0f32; m * vocab::OPT_NUMBERS_V20];
            let mut ol = vec![0u8; m * vocab::MAX_OPTION_CELLS];
            let mut os = vec![0i16; m * 5];
            let mut obc = vec![0u8; m];
            let mut cnt = vec![0i32; 1];
            let mut own = vec![0i32; m];
            let mut vg = vec![0.0f32; vocab::V20_GLOBAL_DIM];
            let mut sb = PackedStateBuffers {
                scalars: &mut scalars,
                context: &mut context,
                packed_card_ids: &mut pcid,
                packed_set_extras: &mut pse,
                packed_slot_kind: &mut psk,
                maps_dyn: &mut md,
                maps_bid: &mut mb,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            let mut ob = PackedOptionBuffers {
                option_words: &mut ow,
                option_cards: &mut oc,
                option_numbers: &mut on,
                option_cell_ids: &mut ol,
                option_packed_slots: &mut os,
                option_build_cat: &mut obc,
                counts: &mut cnt,
                owner: &mut own,
            };
            encode_batch_packed_v20_into(&[(s, opts.as_slice())], cfg, true, gd, &mut sb, Some(&mut ob), Some(&mut vg))
                .expect("packed v20 encode ok");
            (scalars, pcid, pse, psk, md, on, vg)
        };
        let p1 = enc_packed(&st);
        let p2 = enc_packed(&st_mut);
        assert_eq!(p1, p2, "packed v20 leak across 6 hidden zones!");
        // Confirm packed display_mark rel == -1.0 (bit-identical to v18) for disp_cid
        let disp_pos = p1.1.iter().zip(p1.3.iter()).position(|(&cid, &sk)| cid == disp_cid.0 as i16 && sk == 3)
            .expect("disp_cid in packed display");
        assert_eq!(p1.2[disp_pos * vocab::SET_EXTRA_V20 + 3], -1.0, "packed display_mark v18 prefix col 3 must match v18 (-1.0)");
    }

    #[test]
    fn signed_mod_rem_euclid_target_and_display_mark_parity() {
        use arknova_core::state::{ActionKey, Frame};

        let gd = game_data();
        let mut st = engine::new_game(20268801, gd, false);
        // Advance past ActionDraft & SetupKeep so display is visible
        for _ in 0..16 {
            let o = engine::legal_options(&st, gd);
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            engine::step_trusted(&mut st, &o[0], gd);
        }
        assert!(matches!(st.stack.last(), Some(Frame::Turn { .. })));

        // 1. ActionKey::Target(q) preserves v18 native prefix bit-identity across enc_v20=false/true (RT-66):
        //    Both enc_v20=false and enc_v20=true preserve `_encode_cy.pyx:202` signed `%` (-1 for 0-1)
        //    so graft_v20 achieves exact 0.00e+00 Step-0 equivalence and frozen v18 opponents have 0 OOD!
        for &(fplayer, target_q, exp_v18, exp_v20) in &[
            (0u8, 1u8, -1i32, -1i32),
            (1u8, 0u8, 1i32, 1i32),
            (0u8, 0u8, 0i32, 0i32),
            (1u8, 1u8, 0i32, 0i32),
        ] {
            let frame = Frame::Turn { player: fplayer };
            let mut w18 = [0i16; 3];
            let mut c18 = [0i16; 5];
            let mut n18 = [0.0f32; vocab::OPTION_NUMBERS];
            let mut cl18 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &ActionKey::Target(target_q), true, false,
                &mut w18, &mut c18, &mut n18, &mut cl18,
            );
            let want18 = ((exp_v18 + 1) as f32) / 5.0;
            assert!(
                (n18[0] - want18).abs() < 1e-6,
                "v18 Target({target_q}) fplayer={fplayer}: expected {want18}, got {}", n18[0]
            );
            let mut w20 = [0i16; 3];
            let mut c20 = [0i16; 5];
            let mut n20 = [0.0f32; vocab::OPT_NUMBERS_V20];
            let mut cl20 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &ActionKey::Target(target_q), true, true,
                &mut w20, &mut c20, &mut n20, &mut cl20,
            );
            let want20 = ((exp_v20 + 1) as f32) / 5.0;
            assert!(
                (n20[0] - want20).abs() < 1e-6,
                "v20 Target({target_q}) fplayer={fplayer}: expected {want20}, got {}", n20[0]
            );
        }

        // 2. Display mark owner relative seat preserves v18 native prefix bit-identity in BOTH unpacked & packed paths (RT-66):
        let marked_cid = st.display.iter().flatten().copied().next().expect("display card");
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        for &(me_seat, owner_seat, exp_v18, exp_v20) in &[
            (0u8, 1u8, -1.0f32, -1.0f32),
            (1u8, 0u8, 1.0f32, 1.0f32),
            (0u8, 0u8, 0.0f32, 0.0f32),
            (1u8, 1u8, 0.0f32, 0.0f32),
        ] {
            let mut s_case = st.clone();
            s_case.stack.clear();
            s_case.stack.push(Frame::Turn { player: me_seat });
            s_case.display_marks.clear();
            s_case.display_marks.push((marked_cid, owner_seat));

            for &(use_v20, expected_rel) in &[(false, exp_v18), (true, exp_v20)] {
                let se = cfg.set_extra_stride_v20(use_v20);
                // Unpacked check
                let eb = encode_batch_v20(&[(&s_case, &[])], cfg, use_v20, gd);
                let disp_pos = (120..126)
                    .find(|&slot| eb.base.sets[slot] == marked_cid.0 as i16)
                    .expect("marked card in unpacked display");
                let unp_rel = eb.base.set_extras[disp_pos * se + 3];
                assert!(
                    (unp_rel - expected_rel).abs() < 1e-6,
                    "unpacked display mark (v20={use_v20}, me={me_seat}, owner={owner_seat}): expected {expected_rel}, got {unp_rel}"
                );

                // Packed check
                let pl = count_present_set_slots(&s_case).max(1);
                let map_len = cfg.max_seats * vocab::N_CELLS * cfg.cell_feature_stride_v20(use_v20);
                let mut scalars = vec![0.0f32; cfg.total_scalars()];
                let mut context = vec![0i16; 2];
                let mut pcid = vec![0i16; pl];
                let mut pse = vec![0.0f32; pl * se];
                let mut psk = vec![0u8; pl];
                let mut md = vec![0u8; map_len];
                let mut mb = vec![0i16; cfg.max_seats];
                let mut vg = vec![0.0f32; vocab::V20_GLOBAL_DIM];
                let mut sb = PackedStateBuffers {
                    scalars: &mut scalars,
                    context: &mut context,
                    packed_card_ids: &mut pcid,
                    packed_set_extras: &mut pse,
                    packed_slot_kind: &mut psk,
                    maps_dyn: &mut md,
                    maps_bid: &mut mb,
                    priv_sets: None,
                    priv_positions: None,
                    priv_scalars: None,
                };
                encode_batch_packed_v20_into(
                    &[(&s_case, &[])],
                    cfg,
                    use_v20,
                    gd,
                    &mut sb,
                    None,
                    if use_v20 { Some(&mut vg) } else { None },
                )
                .unwrap();
                let p_idx = (0..pl)
                    .find(|&idx| psk[idx] == 3 && pcid[idx] == marked_cid.0 as i16)
                    .expect("marked card in packed display");
                let pck_rel = pse[p_idx * se + 3];
                assert!(
                    (pck_rel - expected_rel).abs() < 1e-6,
                    "packed display mark (v20={use_v20}, me={me_seat}, owner={owner_seat}): expected {expected_rel}, got {pck_rel}"
                );
            }
        }
    }

    #[test]
    fn v20_option_ext_distinguishes_all_6_animal_unis_and_release_extra_workers_without_breaking_v18()
    {
        use arknova_core::ids::University;
        use arknova_core::state::{ActionKey, Frame, ProjectTarget, ProjectVerb, ReleaseChoice};

        let gd = game_data();
        let st = engine::new_game(20268802, gd, false);
        let frame = Frame::Turn { player: 0 };

        // 1. All 6 Marine Worlds animal universities MUST be pairwise distinct in v20 [27..33],
        //    while v18 [0..15] remains 100% bit-identical (zero OOD for active v18 4.5B weights!).
        let mut uni_v20_vecs: Vec<[f32; vocab::OPT_NUMBERS_V20]> = Vec::new();
        for (i, &uni) in University::ANIMAL.iter().enumerate() {
            let opt = ActionKey::University {
                uni,
                extra_workers: 1,
            };
            let mut w18 = [0i16; 3];
            let mut c18 = [0i16; 5];
            let mut n18 = [0.0f32; vocab::OPTION_NUMBERS];
            let mut cl18 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &opt, true, false, &mut w18, &mut c18, &mut n18, &mut cl18,
            );

            let mut w20 = [0i16; 3];
            let mut c20 = [0i16; 5];
            let mut n20 = [0.0f32; vocab::OPT_NUMBERS_V20];
            let mut cl20 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &opt, true, true, &mut w20, &mut c20, &mut n20, &mut cl20,
            );

            // Exact v18 prefix preservation
            assert_eq!(w18, w20);
            assert_eq!(c18, c20);
            assert_eq!(cl18, cl20);
            assert_eq!(&n20[..vocab::OPTION_NUMBERS], &n18[..]);

            // Exact v7-aligned one-hot at [27..33]
            let expected_idx = 27 + ((uni as usize) - 3);
            assert_eq!(expected_idx, 27 + i);
            for (slot, &val) in n20.iter().enumerate().take(33).skip(27) {
                let want = if slot == expected_idx { 1.0 } else { 0.0 };
                assert_eq!(val, want, "uni={uni:?} slot={slot}");
            }
            assert_eq!(n20[33], 0.0);
            uni_v20_vecs.push(n20);
        }
        for i in 0..uni_v20_vecs.len() {
            for j in (i + 1)..uni_v20_vecs.len() {
                assert_ne!(
                    uni_v20_vecs[i], uni_v20_vecs[j],
                    "animal universities {i} and {j} must not collapse in v20"
                );
            }
        }

        // 2. ProjectSupport with `release: Some(...)` preserves `extra_workers / 3.0` at v20 [33]
        //    while keeping v18 [0..15] bit-identical (zero OOD for active v18 4.5B weights!).
        let proj_cid = st.base_projects[0];
        let anim_cid = st.deck[0];
        let mut rel_v20_slot33 = Vec::new();
        for ew in 0u8..=2 {
            let opt = ActionKey::ProjectSupport {
                verb: ProjectVerb::Release,
                target: ProjectTarget::Card(proj_cid),
                pos: 0,
                token: 0,
                payments: Default::default(),
                release: Some(ReleaseChoice {
                    animal: anim_cid,
                    ordinary: None,
                    alloc: Default::default(),
                }),
                extra_workers: ew,
            };
            let mut w18 = [0i16; 3];
            let mut c18 = [0i16; 5];
            let mut n18 = [0.0f32; vocab::OPTION_NUMBERS];
            let mut cl18 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &opt, true, false, &mut w18, &mut c18, &mut n18, &mut cl18,
            );

            let mut w20 = [0i16; 3];
            let mut c20 = [0i16; 5];
            let mut n20 = [0.0f32; vocab::OPT_NUMBERS_V20];
            let mut cl20 = [0u8; vocab::MAX_OPTION_CELLS];
            encode_option_row_v20(
                &st, &frame, &opt, true, true, &mut w20, &mut c20, &mut n20, &mut cl20,
            );

            assert_eq!(&n20[..vocab::OPTION_NUMBERS], &n18[..]);
            assert!((n20[33] - (ew as f32) / 3.0).abs() < 1e-6);
            rel_v20_slot33.push(n20[33]);
        }
        assert!(rel_v20_slot33[0] < rel_v20_slot33[1] && rel_v20_slot33[1] < rel_v20_slot33[2]);

        // 3. End-to-end encode_one_into with v18 (stride=15) vs v20 (stride=34) option buffers:
        //    all 6 animal universities + Release(extra_workers=2) produce exact v20 extensions while v18 [0..15] is bit-identical!
        let mut st_turn = st.clone();
        st_turn.stack.clear();
        st_turn.stack.push(frame.clone());
        let mut test_opts: Vec<ActionKey> = University::ANIMAL
            .iter()
            .map(|&uni| ActionKey::University {
                uni,
                extra_workers: 0,
            })
            .collect();
        test_opts.push(ActionKey::ProjectSupport {
            verb: ProjectVerb::Release,
            target: ProjectTarget::Card(proj_cid),
            pos: 0,
            token: 0,
            payments: Default::default(),
            release: Some(ReleaseChoice {
                animal: anim_cid,
                ordinary: None,
                alloc: Default::default(),
            }),
            extra_workers: 2,
        });
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let n_opts = test_opts.len();
        let run_one = |opt_stride: usize| -> Vec<f32> {
            let mut scalars = vec![0.0f32; cfg.total_scalars()];
            let mut context = vec![0i16; 2];
            let mut sets = vec![0i16; cfg.n_set_slots()];
            let mut set_extras = vec![0.0f32; cfg.n_set_slots() * cfg.set_extra_stride()];
            let mut maps_dyn = vec![0u8; cfg.max_seats * vocab::N_CELLS * cfg.cell_feature_stride()];
            let mut maps_bid = vec![0i16; cfg.max_seats];
            let mut priv_sets = vec![0i16; vocab::PRIV_SLOTS];
            let mut priv_pos = vec![0.0f32; vocab::PRIV_SLOTS];
            let mut priv_scalars = vec![0.0f32; vocab::PRIV_SCALARS];
            let mut opt_words = vec![0i16; n_opts * 3];
            let mut opt_cards = vec![0i16; n_opts * 5];
            let mut opt_numbers = vec![0.0f32; n_opts * opt_stride];
            let mut opt_cells = vec![0u8; n_opts * cfg.option_cell_stride()];
            let mut opt_slots = vec![0i16; n_opts * 5];
            encode_one_into(
                &st_turn,
                &test_opts,
                cfg,
                gd,
                &mut scalars,
                &mut context,
                &mut sets,
                &mut set_extras,
                &mut maps_dyn,
                &mut maps_bid,
                &mut priv_sets,
                &mut priv_pos,
                &mut priv_scalars,
                &mut opt_words,
                &mut opt_cards,
                &mut opt_numbers,
                &mut opt_cells,
                &mut opt_slots,
            );
            opt_numbers
        };
        let nums_v18 = run_one(vocab::OPTION_NUMBERS);
        let nums_v20 = run_one(vocab::OPT_NUMBERS_V20);
        for i in 0..n_opts {
            assert_eq!(
                &nums_v20[i * vocab::OPT_NUMBERS_V20..i * vocab::OPT_NUMBERS_V20 + vocab::OPTION_NUMBERS],
                &nums_v18[i * vocab::OPTION_NUMBERS..(i + 1) * vocab::OPTION_NUMBERS],
                "v20 prefix [0..15] drifted from v18 on opt {i}"
            );
        }
        for i in 0..6 {
            assert_eq!(nums_v20[i * vocab::OPT_NUMBERS_V20 + 27 + i], 1.0);
        }
        assert!((nums_v20[6 * vocab::OPT_NUMBERS_V20 + 33] - (2.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn test_reptile_house_cap5_core_v17_and_v18_zero_ood() {
        use arknova_core::data::AccommodationKind;
        use arknova_core::hex::Building;
        use arknova_core::ids::{BuildingKind, CardId, CellId};
        use arknova_core::state::{ActionKey, Frame};

        let gd = game_data();
        let mut st = engine::new_game(20373101, gd, false);
        for _ in 0..40 {
            if matches!(st.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let o = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &o[0], gd);
        }
        let me = engine::to_move(&st) as usize;
        let bits = &gd.map(st.players[me].zoo.map_id).bits;
        let rh_cell = (0..vocab::N_CELLS)
            .find(|&i| (bits.plain_mask & (1u64 << i)) != 0)
            .expect("plain cell");

        let make_state_with_rh = |used: u8| {
            let mut s = st.clone();
            s.players[me].zoo.buildings.clear();
            s.players[me].zoo.cell_owner = [CellId::INVALID; vocab::N_CELLS];
            s.players[me].zoo.buildings.push(Building {
                id: 0,
                kind: BuildingKind::ReptileHouse,
                size: 5,
                cells: 1u64 << rh_cell,
                occupied: false,
                used,
                name: CardId::NONE,
                extra_size: 0,
            });
            s.players[me].zoo.cell_owner[rh_cell] = 0;
            s.players[me].zoo.sync_masks(bits);
            s
        };

        let st_u2 = make_state_with_rh(2);
        let st_u3 = make_state_with_rh(3);
        let st_u5 = make_state_with_rh(5);

        // 1. Core housings() enforces official ReptileHouse capacity = 5 (NOT 7!)
        let rep_cap2 = gd
            .cards
            .iter()
            .find(|c| {
                c.accommodations
                    .iter()
                    .any(|a| a.kind == AccommodationKind::ReptileHouse && a.capacity == 2)
                    && c.enc_rock == 0
                    && c.enc_water == 0
            })
            .expect("reptile card with ReptileHouse cap=2");
        let rep_cap3 = gd
            .cards
            .iter()
            .find(|c| {
                c.accommodations
                    .iter()
                    .any(|a| a.kind == AccommodationKind::ReptileHouse && a.capacity == 3)
                    && c.enc_rock == 0
                    && c.enc_water == 0
            })
            .expect("reptile card with ReptileHouse cap=3");

        assert!(
            !arknova_core::actions::animals::housings(&st_u2.players[me], rep_cap3, gd).is_empty(),
            "used=2/5 must fit cap=3 reptile (rem=3)"
        );
        assert!(
            !arknova_core::actions::animals::housings(&st_u3.players[me], rep_cap2, gd).is_empty(),
            "used=3/5 must fit cap=2 reptile (rem=2)"
        );
        assert!(
            arknova_core::actions::animals::housings(&st_u3.players[me], rep_cap3, gd).is_empty(),
            "used=3/5 MUST reject cap=3 reptile (rem=2 < 3; old cap=7 bug would have accepted)"
        );
        assert!(
            arknova_core::actions::animals::housings(&st_u5.players[me], rep_cap2, gd).is_empty(),
            "used=5/5 MUST reject all reptiles (full!)"
        );

        // 2. v17/v20 (`enc_v20=true`) encodes exact 5-slot used/rem & normalization
        let opts = vec![ActionKey::Done];
        let cfg = EncodeConfig {
            max_seats: 2,
            privileged: false,
            compact_option_cells: true,
            omit_option_effects: true,
            v18_housing: true,
        };
        let b_v20_u2 = encode_batch_v20(&[(&st_u2, opts.as_slice())], cfg, true, gd);
        let b_v20_u5 = encode_batch_v20(&[(&st_u5, opts.as_slice())], cfg, true, gd);
        let md2 = &b_v20_u2.base.maps_dyn[rh_cell * vocab::MAP_DYN_V20..(rh_cell + 1) * vocab::MAP_DYN_V20];
        let md5 = &b_v20_u5.base.maps_dyn[rh_cell * vocab::MAP_DYN_V20..(rh_cell + 1) * vocab::MAP_DYN_V20];
        assert_eq!((md2[13], md2[14]), (3, 2));
        assert_eq!((md5[13], md5[14]), (0, 5));
        assert!((b_v20_u2.v20_global[10] - 2.0 / 5.0).abs() < 1e-6);
        assert!((b_v20_u2.v20_global[11] - 3.0 / 5.0).abs() < 1e-6);
        assert!((b_v20_u5.v20_global[10] - 1.0).abs() < 1e-6);
        assert!((b_v20_u5.v20_global[11] - 0.0).abs() < 1e-6);

        // 3. Reverse (0-OOD guard): frozen v18 (`enc_v20=false`) is 0.000e+00 invariant to ReptileHouse cap/used!
        let b_v18_u2 = encode_batch(&[(&st_u2, opts.as_slice())], cfg, gd);
        let b_v18_u5 = encode_batch(&[(&st_u5, opts.as_slice())], cfg, gd);
        assert_eq!(b_v18_u2.scalars, b_v18_u5.scalars, "v18 scalars must have 0.000e+00 drift");
        assert_eq!(b_v18_u2.maps_dyn, b_v18_u5.maps_dyn, "v18 maps_dyn must have 0.000e+00 drift");
        assert_eq!(b_v18_u2.set_extras, b_v18_u5.set_extras, "v18 set_extras must have 0.000e+00 drift");
        assert_eq!(
            b_v18_u2.option_numbers, b_v18_u5.option_numbers,
            "v18 option_numbers must have 0.000e+00 drift"
        );
    }
}
