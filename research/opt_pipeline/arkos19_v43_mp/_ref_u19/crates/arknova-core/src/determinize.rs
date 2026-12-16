//! 6-Zone Zero-Leak Determinization for Imperfect-Information Search (Phase 1 Gate G3).
//!
//! Determinizes ALL 6 hidden zones from `actor`'s perspective with strict canonical sorting before
//! shuffling (so scrambling any hidden zone in the true state yields bit-identical output for the
//! same `det_rng` seed!):
//!   1. `state.deck` (zoo draw pile)
//!   2. Opponent's non-public `hand` cards (`hand \ public_hand`, multiset-aware)
//!   3. Opponent's face-down `tucked` and `marine_pouches` cards
//!   4. Opening hidden `display` (ONLY if `action_draft` is active — otherwise display is public)
//!   5. `state.final_deck` + `state.final_discard` + opponent's `final_cards`
//!   6. Opening `action_draft` hidden opponent packets/kept/required/final/pool
//!
//! Also reseeds `state.rng` from `det_rng` so future shuffles never leak the true RNG stream.

use crate::data::GameData;
use crate::ids::{ActionCardVariant, CardId, MAX_PLAYERS};
use crate::rng::GameRng;
use crate::state::{Frame, GameState};
use smallvec::SmallVec;

pub fn determinize(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
) -> GameState {
    let mut w = state.clone();
    // Reseed RNG from det_rng so future draws/shuffles never leak the real game's RNG state.
    let a = det_rng.randrange(1 << 30) as u64;
    let b = det_rng.randrange(1 << 30) as u64;
    let c = det_rng.randrange(1 << 30) as u64;
    let reseed = (a << 34) ^ (b << 17) ^ c;
    w.rng = GameRng::fast(reseed);

    let display_hidden = matches!(
        w.stack.last(),
        Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
    );

    // ---- Zones 1, 2, 3, 4: Hidden zoo cards ---------------------------------
    let mut zoo_pool: Vec<CardId> = Vec::with_capacity(w.deck.len() + 24);
    zoo_pool.extend_from_slice(&w.deck);

    // Zone 4: during opening action_draft or setup_keep, display is hidden (matches `encode.py:1082`).
    let mut hidden_display_slots: SmallVec<[usize; 6]> = SmallVec::new();
    if display_hidden {
        for (i, slot) in w.display.iter().enumerate() {
            if let Some(cid) = *slot {
                zoo_pool.push(cid);
                hidden_display_slots.push(i);
            }
        }
    }

    struct OppZooHidden {
        seat: usize,
        kept_hand: Vec<CardId>,
        hidden_hand_cnt: usize,
        kept_stored: SmallVec<[CardId; 3]>,
        hidden_stored_cnt: usize,
        tucked_cnt: usize,
        pouch_shapes: SmallVec<[(CardId, usize); 4]>,
    }

    let mut opp_zoo: SmallVec<[OppZooHidden; MAX_PLAYERS]> = SmallVec::new();
    for (seat, pl) in w.players.iter().enumerate() {
        if seat as u8 == actor {
            continue;
        }
        let mut pub_rem = pl.public_hand.clone();
        let mut kept_hand = Vec::with_capacity(pl.hand.len());
        let mut hidden_hand_cnt = 0usize;
        for &cid in &pl.hand {
            if let Some(pos) = pub_rem.iter().position(|&c| c == cid) {
                pub_rem.remove(pos);
                kept_hand.push(cid);
            } else {
                zoo_pool.push(cid);
                hidden_hand_cnt += 1;
            }
        }
        let mut kept_stored: SmallVec<[CardId; 3]> = SmallVec::new();
        let mut hidden_stored_cnt = 0usize;
        for &cid in &pl.stored_cards {
            if let Some(pos) = pub_rem.iter().position(|&c| c == cid) {
                pub_rem.remove(pos);
                kept_stored.push(cid);
            } else {
                zoo_pool.push(cid);
                hidden_stored_cnt += 1;
            }
        }
        // Zone 3: opponent tucked & marine_pouches (face-down hidden cards!)
        let tucked_cnt = pl.tucked.len();
        zoo_pool.extend_from_slice(&pl.tucked);

        // Sort pouch keys canonically so even map ordering cannot leak hidden info!
        let mut pouch_shapes: SmallVec<[(CardId, usize); 4]> = pl
            .marine_pouches
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (*k, v.len()))
            .collect();
        pouch_shapes.sort_by_key(|&(k, _)| data.lex_rank(k));
        for (_, v) in &pl.marine_pouches {
            zoo_pool.extend_from_slice(v);
        }

        opp_zoo.push(OppZooHidden {
            seat,
            kept_hand,
            hidden_hand_cnt,
            kept_stored,
            hidden_stored_cnt,
            tucked_cnt,
            pouch_shapes,
        });
    }

    // Canonical sort BEFORE shuffle -> zero order leakage from true hidden state!
    zoo_pool.sort_by_key(|&c| data.lex_rank(c));
    det_rng.shuffle(&mut zoo_pool);

    let mut pos = 0usize;
    for info in opp_zoo {
        let pl = &mut w.players[info.seat];
        let mut new_hand = info.kept_hand;
        new_hand.extend_from_slice(&zoo_pool[pos..pos + info.hidden_hand_cnt]);
        pos += info.hidden_hand_cnt;
        pl.hand = new_hand;

        if !info.kept_stored.is_empty() || info.hidden_stored_cnt > 0 {
            let mut new_stored = info.kept_stored;
            new_stored.extend_from_slice(&zoo_pool[pos..pos + info.hidden_stored_cnt]);
            pos += info.hidden_stored_cnt;
            pl.stored_cards = new_stored;
        }

        pl.tucked.clear();
        pl.tucked
            .extend_from_slice(&zoo_pool[pos..pos + info.tucked_cnt]);
        pos += info.tucked_cnt;

        pl.marine_pouches.clear();
        for (src, len) in info.pouch_shapes {
            let mut v = SmallVec::new();
            v.extend_from_slice(&zoo_pool[pos..pos + len]);
            pos += len;
            pl.marine_pouches.push((src, v));
        }
    }
    if display_hidden {
        for slot_idx in hidden_display_slots {
            w.display[slot_idx] = Some(zoo_pool[pos]);
            pos += 1;
        }
    }
    w.deck.clear();
    w.deck.extend_from_slice(&zoo_pool[pos..]);

    // ---- Zone 5: Hidden final scoring cards (`final_deck`, `final_discard`, opp `final_cards`) ----
    let mut final_pool: Vec<CardId> =
        Vec::with_capacity(w.final_deck.len() + w.final_discard.len() + 4);
    final_pool.extend_from_slice(&w.final_deck);
    let fdisc_cnt = w.final_discard.len();
    final_pool.extend_from_slice(&w.final_discard);
    let mut opp_final_cnts: SmallVec<[(usize, usize); MAX_PLAYERS]> = SmallVec::new();
    for (seat, pl) in w.players.iter().enumerate() {
        if seat as u8 != actor {
            let n = pl.final_cards.len();
            final_pool.extend_from_slice(&pl.final_cards);
            opp_final_cnts.push((seat, n));
        }
    }
    final_pool.sort_by_key(|&c| data.lex_rank(c));
    det_rng.shuffle(&mut final_pool);

    let mut fpos = 0usize;
    for (seat, n) in opp_final_cnts {
        w.players[seat].final_cards.clear();
        w.players[seat]
            .final_cards
            .extend_from_slice(&final_pool[fpos..fpos + n]);
        fpos += n;
    }
    w.final_discard.clear();
    w.final_discard
        .extend_from_slice(&final_pool[fpos..fpos + fdisc_cnt]);
    fpos += fdisc_cnt;
    w.final_deck.clear();
    w.final_deck.extend_from_slice(&final_pool[fpos..]);

    // ---- Zone 6: Opening `action_draft` hidden packets / kept / required / final / pool ----
    let n_p = w.n_players();
    if let Some(ref mut ad) = w.action_draft {
        let mut opp_meta: SmallVec<[(usize, usize, usize, bool, bool); MAX_PLAYERS]> = SmallVec::new();
        let mut dpool: SmallVec<[ActionCardVariant; 20]> = SmallVec::new();
        for opp in 0..n_p {
            if opp == actor as usize {
                continue;
            }
            opp_meta.push((
                opp,
                ad.packets[opp].len(),
                ad.kept[opp].len(),
                ad.required[opp].is_some(),
                ad.final_picks[opp].is_some(),
            ));
            dpool.extend_from_slice(&ad.packets[opp]);
            dpool.extend_from_slice(&ad.kept[opp]);
        }
        dpool.extend_from_slice(&ad.pool);

        // Canonical sort by (action, variant) before shuffle -> zero leakage!
        dpool.sort_by_key(|v| (v.action as u8, v.variant));
        det_rng.shuffle(&mut dpool);

        let mut dpos = 0usize;
        for &(opp, pkt_len, kept_len, _, _) in &opp_meta {
            ad.packets[opp].clear();
            ad.packets[opp].extend_from_slice(&dpool[dpos..dpos + pkt_len]);
            dpos += pkt_len;

            ad.kept[opp].clear();
            ad.kept[opp].extend_from_slice(&dpool[dpos..dpos + kept_len]);
            dpos += kept_len;
        }
        ad.pool.clear();
        ad.pool.extend_from_slice(&dpool[dpos..]);

        for &(opp, _, _, had_req, had_final) in &opp_meta {
            if ad.round == 3 && ad.kept[opp].len() >= 2 {
                let first_act = ad.kept[opp][0].action;
                if ad.kept[opp].iter().all(|c| c.action == first_act) {
                    if let Some(pidx) = ad.pool.iter().position(|c| c.action != first_act) {
                        let swapped = ad.pool[pidx];
                        let old_last = *ad.kept[opp].last().unwrap();
                        *ad.kept[opp].last_mut().unwrap() = swapped;
                        ad.pool[pidx] = old_last;
                    }
                }
            }
            if had_req && !ad.kept[opp].is_empty() {
                ad.required[opp] = Some(*ad.kept[opp].last().unwrap());
            } else {
                ad.required[opp] = None;
            }
            if had_final {
                let kept = &ad.kept[opp];
                let req = ad.required[opp];
                let mut valid_pair = None;
                for i in 0..kept.len() {
                    for j in (i + 1)..kept.len() {
                        let (a, b) = (kept[i], kept[j]);
                        if a.action != b.action && (req.is_none() || req == Some(a) || req == Some(b)) {
                            valid_pair = Some([a, b]);
                            break;
                        }
                    }
                    if valid_pair.is_some() {
                        break;
                    }
                }
                if valid_pair.is_none() && kept.len() >= 2 {
                    let first_act = kept[0].action;
                    if let Some(pidx) = ad.pool.iter().position(|c| c.action != first_act) {
                        let swapped = ad.pool[pidx];
                        let old_last = *ad.kept[opp].last().unwrap();
                        *ad.kept[opp].last_mut().unwrap() = swapped;
                        ad.pool[pidx] = old_last;
                        valid_pair = Some([ad.kept[opp][0], swapped]);
                    }
                }
                ad.final_picks[opp] = valid_pair;
            } else {
                ad.final_picks[opp] = None;
            }
        }
    }

    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;
    use crate::engine;

    fn assert_zero_leak_for_state(base: &GameState, actor: u8, data: &GameData) {
        let opp = 1 - (actor as usize);
        let mut scrambled = base.clone();

        // Scramble ALL 6 hidden zones + true RNG!
        let mut scram_rng = GameRng::fast(0xDEAD_BEEF_CAFE_BABE);
        scrambled.rng = GameRng::fast(999_999);

        // 1+2+3+4: Scramble deck, opp hidden hand, opp tucked, opp pouches, and (if draft) display
        let mut pool = scrambled.deck.clone();
        let mut pub_rem = scrambled.players[opp].public_hand.clone();
        let mut kept = Vec::new();
        let mut hcnt = 0;
        for &c in &scrambled.players[opp].hand {
            if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                pub_rem.remove(i);
                kept.push(c);
            } else {
                pool.push(c);
                hcnt += 1;
            }
        }
        let tcnt = scrambled.players[opp].tucked.len();
        pool.extend_from_slice(&scrambled.players[opp].tucked);
        let scnt = scrambled.players[opp].stored_cards.len();
        pool.extend_from_slice(&scrambled.players[opp].stored_cards);
        let pshapes: Vec<(CardId, usize)> = scrambled.players[opp]
            .marine_pouches
            .iter()
            .map(|&(k, ref v)| (k, v.len()))
            .collect();
        for (_, v) in &scrambled.players[opp].marine_pouches {
            pool.extend_from_slice(v);
        }
        let display_hidden = matches!(
            scrambled.stack.last(),
            Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
        );
        let mut dslots = Vec::new();
        if display_hidden {
            for (i, slot) in scrambled.display.iter().enumerate() {
                if let Some(c) = *slot {
                    pool.push(c);
                    dslots.push(i);
                }
            }
        }
        scram_rng.shuffle(&mut pool);
        let mut pos = 0;
        kept.extend_from_slice(&pool[pos..pos + hcnt]);
        pos += hcnt;
        scrambled.players[opp].hand = kept;
        scrambled.players[opp].tucked = pool[pos..pos + tcnt].to_vec();
        pos += tcnt;
        scrambled.players[opp].stored_cards.clear();
        scrambled.players[opp]
            .stored_cards
            .extend_from_slice(&pool[pos..pos + scnt]);
        pos += scnt;
        scrambled.players[opp].marine_pouches.clear();
        for (k, len) in pshapes.into_iter().rev() {
            let mut v = SmallVec::new();
            v.extend_from_slice(&pool[pos..pos + len]);
            pos += len;
            scrambled.players[opp].marine_pouches.push((k, v));
        }
        if display_hidden {
            for i in dslots {
                scrambled.display[i] = Some(pool[pos]);
                pos += 1;
            }
        }
        scrambled.deck = pool[pos..].to_vec();

        // 5: Scramble final_deck + final_discard + opp final_cards
        let mut fpool = scrambled.final_deck.clone();
        let fdcnt = scrambled.final_discard.len();
        fpool.extend_from_slice(&scrambled.final_discard);
        let ofcnt = scrambled.players[opp].final_cards.len();
        fpool.extend_from_slice(&scrambled.players[opp].final_cards);
        scram_rng.shuffle(&mut fpool);
        scrambled.players[opp].final_cards = SmallVec::from_slice(&fpool[..ofcnt]);
        scrambled.final_discard = fpool[ofcnt..ofcnt + fdcnt].to_vec();
        scrambled.final_deck = fpool[ofcnt + fdcnt..].to_vec();

        // 6: Scramble action_draft opponent hidden zones
        if let Some(ref mut ad) = scrambled.action_draft {
            let mut dp: Vec<_> = ad.packets[opp]
                .iter()
                .chain(ad.kept[opp].iter())
                .chain(ad.pool.iter())
                .copied()
                .collect();
            scram_rng.shuffle(&mut dp);
            let pl = ad.packets[opp].len();
            let kl = ad.kept[opp].len();
            ad.packets[opp] = SmallVec::from_slice(&dp[..pl]);
            ad.kept[opp] = SmallVec::from_slice(&dp[pl..pl + kl]);
            ad.pool = SmallVec::from_slice(&dp[pl + kl..]);
        }

        // Determinize BOTH base and scrambled with the EXACT same det_rng seed -> MUST BE BIT-IDENTICAL!
        let mut r1 = GameRng::fast(424242);
        let mut r2 = GameRng::fast(424242);
        let d1 = determinize(base, actor, &mut r1, data);
        let d2 = determinize(&scrambled, actor, &mut r2, data);
        assert_eq!(
            d1.to_snapshot_json(data),
            d2.to_snapshot_json(data),
            "6-zone zero-leak determinization failed for actor {actor}!"
        );
    }

    #[test]
    fn zero_leak_all_6_zones_across_game_phases() {
        let data = game_data();
        // 1. Action draft (round 1 & round 2 & round 3)
        let mut st = engine::new_game(123, data, true);
        assert_zero_leak_for_state(&st, 0, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);
        assert_zero_leak_for_state(&st, 1, data);
        for _ in 0..5 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        // 2. Setup keep
        assert_eq!(st.stack.last().unwrap().kind_str(), "setup_keep");
        assert_zero_leak_for_state(&st, 0, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);
        assert_zero_leak_for_state(&st, 1, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);

        // 3. Midgame with public_hand, tucked, marine_pouches, and final_discard populated!
        let c401 = data.special.c401;
        let p1_pub = st.players[1].hand[0];
        st.players[1].public_hand.push(p1_pub);
        let tucked_card = st.deck.pop().unwrap();
        st.players[1].tucked.push(tucked_card);
        let pouch_a = st.deck.pop().unwrap();
        let pouch_b = st.deck.pop().unwrap();
        st.players[1].add_pouch_cards(c401, &[pouch_a, pouch_b]);
        let fd_card = st.final_deck.pop().unwrap();
        st.final_discard.push(fd_card);

        assert_zero_leak_for_state(&st, 0, data);
        assert_zero_leak_for_state(&st, 1, data);

        // Verify actor's own hand, public opp hand, and own final_cards are preserved!
        let mut r = GameRng::fast(777);
        let det = determinize(&st, 0, &mut r, data);
        assert_eq!(det.players[0].hand, st.players[0].hand);
        assert_eq!(det.players[0].final_cards, st.players[0].final_cards);
        assert!(det.players[1].hand.contains(&p1_pub));
        assert_eq!(det.players[1].hand.len(), st.players[1].hand.len());
        assert_eq!(det.players[1].tucked.len(), 1);
        assert_eq!(det.players[1].marine_pouches[0].1.len(), 2);
        assert_eq!(det.final_discard.len(), 1);
    }

    #[test]
    fn zero_leak_plan11_stored_cards() {
        let data = game_data();
        let mut st = engine::new_game_with_map(321, crate::ids::MapId::Plan11, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        // Populate both seats' Plan 11 Caves stored_cards
        let s0a = st.deck.pop().unwrap();
        let s0b = st.deck.pop().unwrap();
        let s1a = st.deck.pop().unwrap();
        let s1b = st.deck.pop().unwrap();
        st.players[0].stored_cards.extend_from_slice(&[s0a, s0b]);
        st.players[1].stored_cards.extend_from_slice(&[s1a, s1b]);

        // Scrambling opp's hidden stored_cards + deck must yield bit-identical determinization!
        assert_zero_leak_for_state(&st, 0, data);
        assert_zero_leak_for_state(&st, 1, data);

        // Actor's own stored_cards must be preserved verbatim; opp count preserved with zero leak
        let mut r0 = GameRng::fast(888);
        let det0 = determinize(&st, 0, &mut r0, data);
        assert_eq!(det0.players[0].stored_cards.as_slice(), &[s0a, s0b]);
        assert_eq!(det0.players[1].stored_cards.len(), 2);

        let mut r1 = GameRng::fast(888);
        let det1 = determinize(&st, 1, &mut r1, data);
        assert_eq!(det1.players[1].stored_cards.as_slice(), &[s1a, s1b]);
        assert_eq!(det1.players[0].stored_cards.len(), 2);
    }
}
