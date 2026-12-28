//! Pure-Rust zero-copy `v17`/`v18` feature encoder (`arknova/rl/encode.py` VERSION=17 + packed PPO fast-path).

pub mod v17;
pub mod vocab;

pub use v17::{
    count_present_set_slots, count_present_set_slots_for_seat, encode_batch,
    encode_batch_packed_as_seats_into, encode_batch_packed_into, encode_one_into,
    encode_one_packed_into, option_build_cat, EncodeConfig, EncodedBatch, PackedEncodeResult,
    PackedOptionBuffers, PackedStateBuffers, PACKED_SLOT_KIND_PAD,
};
pub use vocab::{
    N_CARDS, N_CELLS, N_WORDS, VERSION as ENCODER_V17_VERSION, VERSION as ENCODER_VERSION,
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
                euclid_rel_seat: false,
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
                euclid_rel_seat: false,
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
            euclid_rel_seat: false,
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
    fn packed_parity_and_zero_leak_max_seats4_base_and_marine() {
        use arknova_core::ids::{MapId, Ruleset, PROMO_ALL};
        use arknova_core::state::GameConfig;
        let gd = game_data();
        let maps = [MapId::Map0, MapId::PlanA, MapId::Plan5a, MapId::Plan11];
        for &(use_marine, n_p, seed) in &[
            (true, 3u8, 4201u64),
            (true, 4u8, 4202u64),
            (false, 3u8, 4203u64),
            (false, 4u8, 4204u64),
        ] {
            let rs = if use_marine { Ruleset::Marine } else { Ruleset::Base };
            let gcfg = GameConfig::with_seat_maps_slice(n_p, rs, use_marine, false, PROMO_ALL, &maps[..n_p as usize]);
            let mut st = engine::new_game_with_config(seed, &gcfg, gd, false);
            for _ in 0..80 {
                if st.over {
                    break;
                }
                let opts = engine::legal_options(&st, gd);
                engine::step_trusted(&mut st, &opts[0], gd);
            }
            assert!(!st.over);
            let opts = engine::legal_options(&st, gd);
            // RT-84: Verify 3P/4P strictly rejects `privileged: true` in `encode_batch_packed_into`!
            let bad_cfg = EncodeConfig {
                max_seats: 4,
                privileged: true,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
                euclid_rel_seat: false,
            };
            let pl_bad = count_present_set_slots(&st).max(1);
            let mut b_sc = vec![0.0f32; bad_cfg.total_scalars()];
            let mut b_ctx = vec![0i16; 2];
            let mut b_pc = vec![0i16; pl_bad];
            let mut b_se = vec![0.0f32; pl_bad * bad_cfg.set_extra_stride()];
            let mut b_sk = vec![0u8; pl_bad];
            let mut b_md = vec![0u8; bad_cfg.max_seats * vocab::N_CELLS * bad_cfg.cell_feature_stride()];
            let mut b_mb = vec![0i16; bad_cfg.max_seats];
            let mut b_ps = vec![0i16; vocab::PRIV_SLOTS];
            let mut b_pp = vec![0.0f32; vocab::PRIV_SLOTS];
            let mut b_psc = vec![0.0f32; vocab::PRIV_SCALARS];
            let mut bad_sb = PackedStateBuffers {
                scalars: &mut b_sc,
                context: &mut b_ctx,
                packed_card_ids: &mut b_pc,
                packed_set_extras: &mut b_se,
                packed_slot_kind: &mut b_sk,
                maps_dyn: &mut b_md,
                maps_bid: &mut b_mb,
                priv_sets: Some(&mut b_ps),
                priv_positions: Some(&mut b_pp),
                priv_scalars: Some(&mut b_psc),
            };
            assert!(
                encode_batch_packed_into(&[(&st, opts.as_slice())], bad_cfg, gd, &mut bad_sb, None).is_err(),
                "3P/4P privileged=true must be rejected (RT-84)"
            );
            let cfg = EncodeConfig {
                max_seats: 4,
                privileged: false,
                compact_option_cells: true,
                omit_option_effects: true,
                v18_housing: true,
                euclid_rel_seat: false,
            };
            let unp = encode_batch(&[(&st, opts.as_slice())], cfg, gd);
            let pl = count_present_set_slots(&st).max(1);
            let se = cfg.set_extra_stride();
            let map_len = cfg.max_seats * vocab::N_CELLS * cfg.cell_feature_stride();
            let mut scalars = vec![0.0f32; cfg.total_scalars()];
            let mut context = vec![0i16; 2];
            let mut pcid = vec![0i16; pl];
            let mut pse = vec![0.0f32; pl * se];
            let mut psk = vec![0u8; pl];
            let mut md = vec![0u8; map_len];
            let mut mb = vec![0i16; cfg.max_seats];
            let mut ps = vec![0i16; vocab::PRIV_SLOTS];
            let mut pp = vec![0.0f32; vocab::PRIV_SLOTS];
            let mut psc = vec![0.0f32; vocab::PRIV_SCALARS];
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
                priv_scalars: Some(&mut psc),
            };
            encode_batch_packed_into(&[(&st, opts.as_slice())], cfg, gd, &mut sb, None)
                .expect("packed encode ok");
            assert_eq!(scalars, unp.scalars);
            assert_eq!(context, unp.context);
            assert_eq!(md, unp.maps_dyn);
            assert_eq!(mb, unp.maps_bid);
            let mut exp_ids = Vec::new();
            let mut exp_ex = Vec::new();
            for (i, &cid) in unp.sets.iter().enumerate() {
                if cid > 0 {
                    exp_ids.push(cid);
                    exp_ex.extend_from_slice(&unp.set_extras[i * se..(i + 1) * se]);
                }
            }
            assert_eq!(&pcid[..exp_ids.len()], exp_ids.as_slice());
            assert_eq!(&pse[..exp_ex.len()], exp_ex.as_slice());
            for &pad_k in &psk[exp_ids.len()..] {
                assert_eq!(pad_k, 12);
            }
            let actor = engine::to_move(&st) as usize;
            let mut st_mut = st.clone();
            st_mut.deck.reverse();
            for o in 0..(n_p as usize) {
                if o == actor {
                    continue;
                }
                if !st_mut.players[o].final_cards.is_empty() && !st_mut.deck.is_empty() {
                    let old_f = st_mut.players[o].final_cards[0];
                    st_mut.players[o].final_cards[0] = st_mut.deck[0];
                    st_mut.deck[0] = old_f;
                }
            }
            let mut sc2 = vec![0.0f32; cfg.total_scalars()];
            let mut ctx2 = vec![0i16; 2];
            let mut pc2 = vec![0i16; pl];
            let mut pse2 = vec![0.0f32; pl * se];
            let mut psk2 = vec![0u8; pl];
            let mut md2 = vec![0u8; map_len];
            let mut mb2 = vec![0i16; cfg.max_seats];
            let mut sb2 = PackedStateBuffers {
                scalars: &mut sc2,
                context: &mut ctx2,
                packed_card_ids: &mut pc2,
                packed_set_extras: &mut pse2,
                packed_slot_kind: &mut psk2,
                maps_dyn: &mut md2,
                maps_bid: &mut mb2,
                priv_sets: None,
                priv_positions: None,
                priv_scalars: None,
            };
            encode_batch_packed_into(&[(&st_mut, opts.as_slice())], EncodeConfig { privileged: false, ..cfg }, gd, &mut sb2, None)
                .expect("packed encode mut ok");
            assert_eq!(scalars, sc2);
            assert_eq!(pcid, pc2);
            assert_eq!(pse, pse2);
            assert_eq!(psk, psk2);
            assert_eq!(md, md2);
            assert_eq!(mb, mb2);
        }
    }
}
