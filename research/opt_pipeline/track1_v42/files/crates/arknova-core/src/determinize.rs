//! 6-Zone Zero-Leak Determinization for Imperfect-Information Search (Phase 1 Gate G3 & Public-Info v2).
//!
//! Determinizes ALL 6 hidden zones from `actor`'s perspective with strict canonical sorting before
//! shuffling (so scrambling any hidden zone in the true state yields bit-identical output for the
//! same `det_rng` seed!):
//!   1. `state.deck` (zoo draw pile, plus Public-Info v2 `search_deck` bottom-miss pinning)
//!   2. Opponent's non-public `hand` cards (`hand \ public_hand`, multiset-aware; v2 reverse-epoch Hall-safe)
//!   3. Opponent's face-down `tucked` and `marine_pouches` cards (v2 pouch/hand joint temporal constraints)
//!   4. Opening hidden `display` (ONLY if `action_draft` or `setup_keep` is active — otherwise public)
//!   5. `state.final_deck` + `state.final_discard` + opponent's `final_cards` (v2 excludes actor's own
//!      discarded finals until draw-through or reshuffle)
//!   6. Opening `action_draft` hidden opponent packets/kept/required/final/pool (v2 enforces exact
//!      Round 2/3 passed-card constraints)
//!
//! Also reseeds `state.rng` from `det_rng` so future shuffles never leak the true RNG stream.

use crate::data::GameData;
use crate::ids::{ActionCardVariant, CardId, N_PLAYERS};
use crate::public_events::PublicKnowledgeTracker;
use crate::rng::GameRng;
use crate::state::{Frame, GameState};
use smallvec::SmallVec;
use std::cmp::Reverse;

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
        tucked_cnt: usize,
        pouch_shapes: SmallVec<[(CardId, usize); 4]>,
    }

    let mut opp_zoo: SmallVec<[OppZooHidden; N_PLAYERS]> = SmallVec::new();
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
    let mut opp_final_cnts: SmallVec<[(usize, usize); N_PLAYERS]> = SmallVec::new();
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
    if let Some(ref mut ad) = w.action_draft {
        let opp = 1 - (actor as usize);
        let pkt_len = ad.packets[opp].len();
        let kept_len = ad.kept[opp].len();
        let had_req = ad.required[opp].is_some();
        let had_final = ad.final_picks[opp].is_some();

        let mut dpool: SmallVec<[ActionCardVariant; 20]> = SmallVec::new();
        dpool.extend_from_slice(&ad.packets[opp]);
        dpool.extend_from_slice(&ad.kept[opp]);
        dpool.extend_from_slice(&ad.pool);

        // Canonical sort by (action, variant) before shuffle -> zero leakage!
        dpool.sort_by_key(|v| (v.action as u8, v.variant));
        det_rng.shuffle(&mut dpool);

        let mut dpos = 0usize;
        ad.packets[opp].clear();
        ad.packets[opp].extend_from_slice(&dpool[dpos..dpos + pkt_len]);
        dpos += pkt_len;

        ad.kept[opp].clear();
        ad.kept[opp].extend_from_slice(&dpool[dpos..dpos + kept_len]);
        dpos += kept_len;

        ad.pool.clear();
        ad.pool.extend_from_slice(&dpool[dpos..]);

        // Ensure Round 3 invariant: `kept[opp]` MUST contain >= 2 distinct action categories
        // (in real games, a 3-of-a-kind automatically draws a complement card of a different action).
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

        // Ensure Round 3 invariants (required / final_picks stay legal if opponent already submitted)
        if had_req && !ad.kept[opp].is_empty() {
            ad.required[opp] = Some(*ad.kept[opp].last().unwrap());
        } else {
            ad.required[opp] = None;
        }
        if had_final {
            // Pick a valid pair of distinct-category cards from opponent's determinized `kept`.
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
                // If all kept happened to share a category (rare 1-in-500), swap one from pool.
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

    w
}

/// 6-Zone Zero-Leak Determinization with optional Public-Board Bayesian Final-Card Weighting.
/// When `final_card_beta <= 0.0`, delegates identically to `determinize`.
/// When `final_card_beta > 0.0`, opponent's hidden `final_cards` are sampled without replacement
/// from the canonically-sorted `final_pool` with weight `exp(beta * final_conservation(opp_public_zoo, cid))`
/// once the opponent has made >= 10 turns or discarded a final card.
/// Strictly 0-bit zero-leak: NEVER inspects which card was truly in `opp.final_cards`.
pub fn determinize_with_belief(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
    final_card_beta: f32,
) -> GameState {
    if final_card_beta <= 0.0 {
        return determinize(state, actor, det_rng, data);
    }
    let mut w = determinize(state, actor, det_rng, data);
    // Re-sample Zone 5 (`final_deck` + `final_discard` + opp `final_cards`) with public-board weights.
    // Note: `w` already has Zone 5 canonically pooled & shuffled, and we canonically sort again before sampling!
    let opp = 1 - (actor as usize);
    let opp_cnt = w.players[opp].final_cards.len();
    if opp_cnt == 0 || (!w.final_card_discarded && w.players[opp].turns_taken < 10) {
        return w;
    }
    let fdisc_cnt = w.final_discard.len();
    let mut final_pool: Vec<CardId> =
        Vec::with_capacity(w.final_deck.len() + fdisc_cnt + opp_cnt);
    final_pool.extend_from_slice(&w.final_deck);
    final_pool.extend_from_slice(&w.final_discard);
    final_pool.extend_from_slice(&w.players[opp].final_cards);
    // Canonical sort -> 100% invariant to true Zone 5 assignment!
    final_pool.sort_by_key(|&c| data.lex_rank(c));

    // Score each candidate final card strictly on opponent's PUBLIC zoo state
    let mut weights: Vec<f64> = final_pool
        .iter()
        .map(|&cid| {
            let cons = crate::scoring::final_conservation(&w, opp, cid, data) as f64;
            (cons * (final_card_beta as f64)).exp()
        })
        .collect();

    let mut chosen_opp: SmallVec<[CardId; 4]> = SmallVec::new();
    for _ in 0..opp_cnt {
        if final_pool.is_empty() {
            break;
        }
        let sum_w: f64 = weights.iter().sum::<f64>().max(1e-12);
        let u = ((det_rng.randrange(1 << 30) as f64) / ((1u64 << 30) as f64)) * sum_w;
        let mut acc = 0.0f64;
        let mut pick = final_pool.len() - 1;
        for (i, &wt) in weights.iter().enumerate() {
            acc += wt;
            if acc >= u {
                pick = i;
                break;
            }
        }
        chosen_opp.push(final_pool.remove(pick));
        weights.remove(pick);
    }

    // Shuffle remaining pool into final_discard + final_deck
    det_rng.shuffle(&mut final_pool);
    w.players[opp].final_cards = chosen_opp;
    w.final_discard.clear();
    w.final_discard
        .extend_from_slice(&final_pool[..fdisc_cnt.min(final_pool.len())]);
    w.final_deck.clear();
    if fdisc_cnt < final_pool.len() {
        w.final_deck.extend_from_slice(&final_pool[fdisc_cnt..]);
    }
    w
}

// ============================================================================
// Public-Info v2: Constrained Reverse-Epoch Hall-Safe Zero-Leak Determinizer
// ============================================================================

#[inline]
fn take_from_pool(pool: &mut Vec<CardId>, target: CardId) -> bool {
    if let Some(pos) = pool.iter().position(|&c| c == target) {
        pool.remove(pos);
        true
    } else {
        false
    }
}

#[inline]
fn take_draft_from_pool(
    pool: &mut SmallVec<[ActionCardVariant; 20]>,
    target: ActionCardVariant,
) -> bool {
    if let Some(pos) = pool.iter().position(|&c| c == target) {
        pool.remove(pos);
        true
    } else {
        false
    }
}

struct DestBucket {
    epoch: u16,
    source: Option<CardId>,
    is_hand: bool,
    cap: usize,
    assigned: Vec<CardId>,
}

fn reconcile_pouch_buckets(
    buckets: &mut Vec<DestBucket>,
    source: Option<CardId>,
    target_total: usize,
    fallback_epoch: u16,
) {
    let mut sum = 0usize;
    for b in buckets.iter() {
        if !b.is_hand && b.source == source {
            sum += b.cap;
        }
    }
    if sum < target_total {
        buckets.push(DestBucket {
            epoch: fallback_epoch,
            source,
            is_hand: false,
            cap: target_total - sum,
            assigned: Vec::new(),
        });
    } else if sum > target_total {
        let mut excess = sum - target_total;
        for b in buckets.iter_mut().rev() {
            if !b.is_hand && b.source == source && excess > 0 {
                let take = b.cap.min(excess);
                b.cap -= take;
                excess -= take;
            }
        }
    }
}

fn pick_valid_draft_pair(
    kept: &[ActionCardVariant],
    req: Option<ActionCardVariant>,
) -> Option<[ActionCardVariant; 2]> {
    for i in 0..kept.len() {
        for j in (i + 1)..kept.len() {
            let (a, b) = (kept[i], kept[j]);
            if a.action != b.action && (req.is_none() || req == Some(a) || req == Some(b)) {
                return Some([a, b]);
            }
        }
    }
    None
}

/// Public-Info v2 Constrained Zero-Leak Determinizer (`final_card_beta == 0.0`).
pub fn constrained_determinize_v2(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
) -> GameState {
    constrained_determinize_v2_with_belief(state, actor, pk, det_rng, data, 0.0)
}

/// Public-Info v2 Constrained Zero-Leak Determinizer with optional Bayesian Final-Card Weighting.
///
/// Guarantees 0-bit zero-leak BY CONSTRUCTION:
/// - Pools ALL cards from `state.deck`, `opp.hand`, `opp.tucked`, `opp.marine_pouches` (and hidden
///   `display`) into ONE canonically sorted multiset `zoo_pool`, NEVER inspecting which hidden zone
///   any card originated from or reading `state.players[opp].public_hand`.
/// - Places `pk.opp_certain_hand`, `pk.opp_certain_pouched` (ordered by `(max_epoch ASC, enter_epoch
///   DESC, lex_rank ASC)`), and `pk.opp_ambiguous` (ordered by `(enter_epoch DESC, lex_rank ASC)`)
///   into temporally eligible destination buckets with capacity-weighted sampling (Hall-safe at every
///   step!). Neither pouched Base Projects (`AbProject`) nor known opponent cards can ever leak into
///   `state.deck`.
/// - Pins revealed `pk.search_deck_bottom_misses` at exact bottom positions of `state.deck`.
/// - Sanitizes `w.players[opp].public_hand = pk.sanitized_public_hand(data)` (eliminating reshuffle
///   ghost cards and cards proven pouched via `RevealAllHand`).
/// - In Zone 5, excludes `pk.self_discarded_final_pile` (pinned into `final_discard`) and
///   `pk.self_discarded_final_bottom` (pinned at exact depth in `final_deck`) from `opp.final_cards`
///   until draw-through or reshuffle invalidates them.
/// - In Zone 6 (`ActionDraft`), enforces exact Round 2 (`draft_passed_r1`) and Round 3
///   (`draft_passed_r1 \ {kept[actor][2]}` + `draft_passed_r2`) opponent constraints.
pub fn constrained_determinize_v2_with_belief(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
    final_card_beta: f32,
) -> GameState {
    debug_assert_eq!(pk.actor, actor);
    let mut w = state.clone();
    let a = det_rng.randrange(1 << 30) as u64;
    let b = det_rng.randrange(1 << 30) as u64;
    let c = det_rng.randrange(1 << 30) as u64;
    let reseed = (a << 34) ^ (b << 17) ^ c;
    w.rng = GameRng::fast(reseed);

    let opp = 1 - (actor as usize);
    let display_hidden = matches!(
        w.stack.last(),
        Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
    );

    // ---- Zones 1, 2, 3, 4: Unified Canonical Pool + Reverse-Epoch Hall-Safe Placement ----
    let deck_len = w.deck.len();
    let opp_hand_len = w.players[opp].hand.len();
    let opp_tucked_len = w.players[opp].tucked.len();
    let mut pouch_shapes: SmallVec<[(CardId, usize); 4]> = w.players[opp]
        .marine_pouches
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (*k, v.len()))
        .collect();
    pouch_shapes.sort_by_key(|&(k, _)| data.lex_rank(k));

    let mut zoo_pool: Vec<CardId> =
        Vec::with_capacity(deck_len + opp_hand_len + opp_tucked_len + 16);
    zoo_pool.extend_from_slice(&w.deck);
    zoo_pool.extend_from_slice(&w.players[opp].hand);
    zoo_pool.extend_from_slice(&w.players[opp].tucked);
    for (_, v) in &w.players[opp].marine_pouches {
        zoo_pool.extend_from_slice(v);
    }
    let mut hidden_display_slots: SmallVec<[usize; 6]> = SmallVec::new();
    if display_hidden {
        for (i, slot) in w.display.iter().enumerate() {
            if let Some(cid) = *slot {
                zoo_pool.push(cid);
                hidden_display_slots.push(i);
            }
        }
    }
    // Canonical sort -> 100% invariant to true hidden card locations & order!
    zoo_pool.sort_by_key(|&cid| data.lex_rank(cid));

    // Build destination buckets: opponent pouches (ascending epoch) + opponent hand (epoch = u16::MAX).
    let mut buckets: Vec<DestBucket> = Vec::with_capacity(pk.pouch_events.len() + 2);
    for ev in &pk.pouch_events {
        let valid_source = match ev.source {
            None => opp_tucked_len > 0,
            Some(src) => pouch_shapes.iter().any(|&(k, _)| k == src),
        };
        if valid_source && ev.count > 0 {
            buckets.push(DestBucket {
                epoch: ev.epoch,
                source: ev.source,
                is_hand: false,
                cap: ev.count as usize,
                assigned: Vec::with_capacity(ev.count as usize),
            });
        }
    }
    let fallback_epoch = pk.pouch_epoch.saturating_add(1);
    reconcile_pouch_buckets(&mut buckets, None, opp_tucked_len, fallback_epoch);
    for &(src, len) in &pouch_shapes {
        reconcile_pouch_buckets(&mut buckets, Some(src), len, fallback_epoch);
    }
    buckets.retain(|b| b.cap > 0);
    buckets.sort_by_key(|b| (b.epoch, b.source.map(|c| data.lex_rank(c))));
    let hand_bidx = buckets.len();
    buckets.push(DestBucket {
        epoch: u16::MAX,
        source: None,
        is_hand: true,
        cap: opp_hand_len,
        assigned: Vec::with_capacity(opp_hand_len),
    });

    // 1. Place `opp_certain_hand` into the hand bucket.
    let mut cert_hand = pk.opp_certain_hand.clone();
    cert_hand.sort_by_key(|&cid| data.lex_rank(cid));
    cert_hand.dedup();
    for cid in cert_hand {
        if buckets[hand_bidx].cap > 0 && take_from_pool(&mut zoo_pool, cid) {
            buckets[hand_bidx].assigned.push(cid);
            buckets[hand_bidx].cap -= 1;
        }
    }

    // 2. Place `opp_certain_pouched` FIRST (disjoint reveal blocks in reverse enter_epoch -> Hall-safe!).
    let mut cert_pouched = pk.opp_certain_pouched.clone();
    cert_pouched.sort_by_key(|cp| (cp.max_epoch, Reverse(cp.enter_epoch), data.lex_rank(cp.card)));
    for cp in cert_pouched {
        let mut total_cap = 0usize;
        for b in &buckets[..hand_bidx] {
            if b.cap > 0 && b.epoch > cp.enter_epoch && b.epoch <= cp.max_epoch {
                total_cap += b.cap;
            }
        }
        if total_cap > 0 && take_from_pool(&mut zoo_pool, cp.card) {
            let mut u = det_rng.randrange(total_cap);
            for b in &mut buckets[..hand_bidx] {
                if b.cap > 0 && b.epoch > cp.enter_epoch && b.epoch <= cp.max_epoch {
                    if u < b.cap {
                        b.assigned.push(cp.card);
                        b.cap -= 1;
                        break;
                    }
                    u -= b.cap;
                }
            }
        }
    }

    // 3. Place `opp_ambiguous` SECOND in descending enter_epoch (nested suffix property -> Hall-safe!).
    let mut amb = pk.opp_ambiguous.clone();
    amb.sort_by_key(|a_card| (Reverse(a_card.enter_epoch), data.lex_rank(a_card.card)));
    for a_card in amb {
        let mut total_cap = 0usize;
        for b in &buckets {
            if b.cap > 0 && b.epoch > a_card.enter_epoch {
                total_cap += b.cap;
            }
        }
        if total_cap > 0 && take_from_pool(&mut zoo_pool, a_card.card) {
            let mut u = det_rng.randrange(total_cap);
            for b in &mut buckets {
                if b.cap > 0 && b.epoch > a_card.enter_epoch {
                    if u < b.cap {
                        b.assigned.push(a_card.card);
                        b.cap -= 1;
                        break;
                    }
                    u -= b.cap;
                }
            }
        }
    }

    // 4. Pin revealed `search_deck` bottom misses into exact bottom slots of `w.deck`.
    let mut deck_slots: Vec<Option<CardId>> = vec![None; deck_len];
    for blk in &pk.search_deck_bottom_misses {
        for (offset, &cid) in blk.cards.iter().rev().enumerate() {
            let depth_from_top = blk.remaining_above.saturating_add(offset);
            if depth_from_top < deck_len {
                let idx = deck_len - 1 - depth_from_top;
                if deck_slots[idx].is_none() && take_from_pool(&mut zoo_pool, cid) {
                    deck_slots[idx] = Some(cid);
                }
            }
        }
    }

    // 5. Shuffle remaining unknown zoo pool and fill remaining bucket / display / deck capacities.
    det_rng.shuffle(&mut zoo_pool);
    let mut pos = 0usize;
    for b in &mut buckets {
        if b.cap > 0 {
            b.assigned
                .extend_from_slice(&zoo_pool[pos..pos + b.cap]);
            pos += b.cap;
            b.cap = 0;
        }
    }

    // Write back opponent hand, tucked, marine_pouches, and sanitized `public_hand`.
    {
        let pl = &mut w.players[opp];
        pl.hand = std::mem::take(&mut buckets[hand_bidx].assigned);
        pl.tucked.clear();
        for b in &buckets[..hand_bidx] {
            if b.source.is_none() {
                pl.tucked.extend_from_slice(&b.assigned);
            }
        }
        pl.marine_pouches.clear();
        for (src, _) in pouch_shapes {
            let mut v = SmallVec::new();
            for b in &buckets[..hand_bidx] {
                if b.source == Some(src) {
                    v.extend_from_slice(&b.assigned);
                }
            }
            pl.marine_pouches.push((src, v));
        }
        pl.public_hand = pk.sanitized_public_hand(data);
    }

    if display_hidden {
        for slot_idx in hidden_display_slots {
            w.display[slot_idx] = Some(zoo_pool[pos]);
            pos += 1;
        }
    }
    w.deck.clear();
    for slot in deck_slots {
        if let Some(cid) = slot {
            w.deck.push(cid);
        } else {
            w.deck.push(zoo_pool[pos]);
            pos += 1;
        }
    }
    debug_assert_eq!(pos, zoo_pool.len());

    // ---- Zone 5: Hidden Final Scoring Cards (excluding actor's own discarded finals) ----
    let fdeck_len = w.final_deck.len();
    let fdisc_cnt = w.final_discard.len();
    let opp_fcnt = w.players[opp].final_cards.len();
    let mut final_pool: Vec<CardId> = Vec::with_capacity(fdeck_len + fdisc_cnt + opp_fcnt);
    final_pool.extend_from_slice(&w.final_deck);
    final_pool.extend_from_slice(&w.final_discard);
    final_pool.extend_from_slice(&w.players[opp].final_cards);
    final_pool.sort_by_key(|&cid| data.lex_rank(cid));

    // Pin actor's own discarded final cards in `final_discard` (invalidated on FinalDeckReshuffled).
    let mut self_pile = pk.self_discarded_final_pile.clone();
    self_pile.sort_by_key(|&cid| data.lex_rank(cid));
    let mut pinned_fdisc: Vec<CardId> = Vec::with_capacity(fdisc_cnt);
    for cid in self_pile {
        if pinned_fdisc.len() < fdisc_cnt && take_from_pool(&mut final_pool, cid) {
            pinned_fdisc.push(cid);
        }
    }

    // Pin actor's own `DiscardFinal` bottom card(s) at exact depth in `final_deck`
    // (invalidated automatically when `FinalDeckPopped` draws through `remaining_above == 0`).
    let mut fdeck_slots: Vec<Option<CardId>> = vec![None; fdeck_len];
    for entry in &pk.self_discarded_final_bottom {
        if entry.remaining_above < fdeck_len {
            let idx = fdeck_len - 1 - entry.remaining_above;
            if fdeck_slots[idx].is_none() && take_from_pool(&mut final_pool, entry.card) {
                fdeck_slots[idx] = Some(entry.card);
            }
        }
    }

    let use_belief =
        final_card_beta > 0.0 && (w.final_card_discarded || w.players[opp].turns_taken >= 10);
    let mut chosen_opp_finals: SmallVec<[CardId; 4]> = SmallVec::new();
    if use_belief && opp_fcnt > 0 && !final_pool.is_empty() {
        let mut weights: Vec<f64> = final_pool
            .iter()
            .map(|&cid| {
                let cons = crate::scoring::final_conservation(&w, opp, cid, data) as f64;
                (cons * (final_card_beta as f64)).exp()
            })
            .collect();
        for _ in 0..opp_fcnt {
            if final_pool.is_empty() {
                break;
            }
            let sum_w: f64 = weights.iter().sum::<f64>().max(1e-12);
            let u = ((det_rng.randrange(1 << 30) as f64) / ((1u64 << 30) as f64)) * sum_w;
            let mut acc = 0.0f64;
            let mut pick = final_pool.len() - 1;
            for (i, &wt) in weights.iter().enumerate() {
                acc += wt;
                if acc >= u {
                    pick = i;
                    break;
                }
            }
            chosen_opp_finals.push(final_pool.remove(pick));
            weights.remove(pick);
        }
        det_rng.shuffle(&mut final_pool);
    } else {
        det_rng.shuffle(&mut final_pool);
        let take_opp = opp_fcnt.min(final_pool.len());
        chosen_opp_finals.extend_from_slice(&final_pool[..take_opp]);
        final_pool.drain(..take_opp);
    }

    w.players[opp].final_cards = chosen_opp_finals;
    let rem_fdisc = fdisc_cnt.saturating_sub(pinned_fdisc.len());
    let mut fpos = 0usize;
    let fill_fdisc = rem_fdisc.min(final_pool.len());
    pinned_fdisc.extend_from_slice(&final_pool[..fill_fdisc]);
    fpos += fill_fdisc;
    w.final_discard = pinned_fdisc;

    w.final_deck.clear();
    for slot in fdeck_slots {
        if let Some(cid) = slot {
            w.final_deck.push(cid);
        } else if fpos < final_pool.len() {
            w.final_deck.push(final_pool[fpos]);
            fpos += 1;
        }
    }
    debug_assert_eq!(fpos, final_pool.len());

    // ---- Zone 6: Opening `action_draft` with Round 2 & Round 3 Passed-Card Constraints ----
    if let Some(ref mut ad) = w.action_draft {
        let pkt_len = ad.packets[opp].len();
        let kept_len = ad.kept[opp].len();
        let had_req = ad.required[opp].is_some();
        let had_final = ad.final_picks[opp].is_some();

        let mut dpool: SmallVec<[ActionCardVariant; 20]> = SmallVec::new();
        dpool.extend_from_slice(&ad.packets[opp]);
        dpool.extend_from_slice(&ad.kept[opp]);
        dpool.extend_from_slice(&ad.pool);
        dpool.sort_by_key(|v| (v.action as u8, v.variant));

        let mut handled_v2 = false;

        if ad.round == 2 && pk.draft_passed_r1.len() == 2 {
            let mut r1_cards = pk.draft_passed_r1.clone();
            r1_cards.sort_by_key(|v| (v.action as u8, v.variant));
            let c0 = r1_cards[0];
            let c1 = r1_cards[1];
            if dpool.contains(&c0) && dpool.contains(&c1) {
                take_draft_from_pool(&mut dpool, c0);
                take_draft_from_pool(&mut dpool, c1);
                det_rng.shuffle(&mut dpool);
                ad.packets[opp].clear();
                ad.kept[opp].clear();
                if !ad.submitted[opp] && pkt_len == 2 {
                    // Opponent has not picked yet in R2: their entire packet is exact `draft_passed_r1`!
                    ad.packets[opp].push(c0);
                    ad.packets[opp].push(c1);
                    let take_k = kept_len.min(dpool.len());
                    ad.kept[opp].extend_from_slice(&dpool[..take_k]);
                    dpool.drain(..take_k);
                    handled_v2 = true;
                } else if ad.submitted[opp] && pkt_len == 1 && kept_len >= 1 {
                    // Opponent already picked 1 of `draft_passed_r1` into `kept[opp]` and left the other in `packets[opp]`.
                    let (pkt_c, kept_c) = if det_rng.randrange(2) == 0 {
                        (c0, c1)
                    } else {
                        (c1, c0)
                    };
                    ad.packets[opp].push(pkt_c);
                    let unknown_k = kept_len.saturating_sub(1).min(dpool.len());
                    ad.kept[opp].extend_from_slice(&dpool[..unknown_k]);
                    dpool.drain(..unknown_k);
                    ad.kept[opp].push(kept_c);
                    handled_v2 = true;
                }
                if handled_v2 {
                    ad.pool.clear();
                    ad.pool.extend_from_slice(&dpool);
                } else {
                    // Put back on unexpected shape so fallback handles cleanly
                    dpool.push(c0);
                    dpool.push(c1);
                    dpool.sort_by_key(|v| (v.action as u8, v.variant));
                }
            }
        } else if ad.round == 3
            && pk.draft_passed_r1.len() == 2
            && pk.draft_passed_r2.len() == 1
            && ad.kept[actor as usize].len() >= 3
            && kept_len >= 3
        {
            // `c_ret` is the exact card opponent returned from our R1 passed packet (`kept[actor][2]`).
            let c_ret = ad.kept[actor as usize][2];
            let c_kept_r2 = pk.draft_passed_r1.iter().copied().find(|&c| c != c_ret);
            let c_passed_r2 = pk.draft_passed_r2[0];
            if let Some(c_r2) = c_kept_r2 {
                if c_r2 != c_passed_r2 && dpool.contains(&c_r2) && dpool.contains(&c_passed_r2) {
                    take_draft_from_pool(&mut dpool, c_r2);
                    take_draft_from_pool(&mut dpool, c_passed_r2);
                    det_rng.shuffle(&mut dpool);

                    ad.packets[opp].clear();
                    ad.kept[opp].clear();

                    if had_req && kept_len == 4 {
                        // Opponent triggered 3-of-a-kind complement draw:
                        // R1 pick must match `c_r2.action` (when `c_r2.action == c_passed_r2.action`),
                        // and 4th complement card must have a different action category.
                        let r1_pos = if c_r2.action == c_passed_r2.action {
                            dpool
                                .iter()
                                .position(|c| c.action == c_r2.action)
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        let r1_pick = dpool.remove(r1_pos);
                        let comp_pos = dpool
                            .iter()
                            .position(|c| c.action != r1_pick.action)
                            .unwrap_or(0);
                        let comp_card = dpool.remove(comp_pos);
                        ad.kept[opp].push(r1_pick);
                        ad.kept[opp].push(c_r2);
                        ad.kept[opp].push(c_passed_r2);
                        ad.kept[opp].push(comp_card);
                        ad.required[opp] = Some(comp_card);
                    } else {
                        // Normal 3-card kept (no 3-of-a-kind): if `c_r2` and `c_passed_r2` share an
                        // action category, R1 pick MUST have a different action category!
                        let r1_pos = if c_r2.action == c_passed_r2.action {
                            dpool
                                .iter()
                                .position(|c| c.action != c_r2.action)
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        let r1_pick = dpool.remove(r1_pos);
                        ad.kept[opp].push(r1_pick);
                        ad.kept[opp].push(c_r2);
                        ad.kept[opp].push(c_passed_r2);
                        while ad.kept[opp].len() < kept_len && !dpool.is_empty() {
                            ad.kept[opp].push(dpool.remove(0));
                        }
                        ad.required[opp] = if had_req {
                            ad.kept[opp].last().copied()
                        } else {
                            None
                        };
                    }
                    ad.pool.clear();
                    ad.pool.extend_from_slice(&dpool);
                    handled_v2 = true;
                }
            }
        }

        if !handled_v2 {
            det_rng.shuffle(&mut dpool);
            let mut dpos = 0usize;
            ad.packets[opp].clear();
            ad.packets[opp].extend_from_slice(&dpool[dpos..dpos + pkt_len]);
            dpos += pkt_len;

            ad.kept[opp].clear();
            ad.kept[opp].extend_from_slice(&dpool[dpos..dpos + kept_len]);
            dpos += kept_len;

            ad.pool.clear();
            ad.pool.extend_from_slice(&dpool[dpos..]);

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
        }

        if had_final {
            let mut valid_pair = pick_valid_draft_pair(&ad.kept[opp], ad.required[opp]);
            if valid_pair.is_none() && ad.kept[opp].len() >= 2 {
                let first_act = ad.kept[opp][0].action;
                if let Some(pidx) = ad.pool.iter().position(|c| c.action != first_act) {
                    let swapped = ad.pool[pidx];
                    let old_last = *ad.kept[opp].last().unwrap();
                    *ad.kept[opp].last_mut().unwrap() = swapped;
                    ad.pool[pidx] = old_last;
                    if had_req {
                        ad.required[opp] = Some(swapped);
                    }
                    valid_pair = Some([ad.kept[opp][0], swapped]);
                }
            }
            ad.final_picks[opp] = valid_pair;
        } else {
            ad.final_picks[opp] = None;
        }
    }

    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;
    use crate::effects as E;
    use crate::engine;
    use crate::ids::ProjectCategory;
    use crate::public_events::{capture_public_events, PublicEvent};

    fn scramble_state_all_zones(base: &GameState, actor: u8, corrupt_public_hand: bool) -> GameState {
        let opp = 1 - (actor as usize);
        let mut scrambled = base.clone();

        let mut scram_rng = GameRng::fast(0xDEAD_BEEF_CAFE_BABE ^ (actor as u64));
        scrambled.rng = GameRng::fast(999_999);

        let mut pool = scrambled.deck.clone();
        let mut kept = Vec::new();
        let mut hcnt = 0usize;
        if corrupt_public_hand {
            // Adversarially scramble EVERY card in opp.hand + tucked + pouches + deck + corrupt public_hand!
            pool.extend_from_slice(&scrambled.players[opp].hand);
            hcnt = scrambled.players[opp].hand.len();
            scrambled.players[opp].public_hand.clear();
            if let Some(&first_dk) = scrambled.deck.first() {
                scrambled.players[opp].public_hand.push(first_dk);
            }
        } else {
            let mut pub_rem = scrambled.players[opp].public_hand.clone();
            for &c in &scrambled.players[opp].hand {
                if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                    pub_rem.remove(i);
                    kept.push(c);
                } else {
                    pool.push(c);
                    hcnt += 1;
                }
            }
        }
        let tcnt = scrambled.players[opp].tucked.len();
        pool.extend_from_slice(&scrambled.players[opp].tucked);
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

        // Zone 5: Scramble final_deck + final_discard + opp final_cards
        let mut fpool = scrambled.final_deck.clone();
        let fdcnt = scrambled.final_discard.len();
        fpool.extend_from_slice(&scrambled.final_discard);
        let ofcnt = scrambled.players[opp].final_cards.len();
        fpool.extend_from_slice(&scrambled.players[opp].final_cards);
        scram_rng.shuffle(&mut fpool);
        scrambled.players[opp].final_cards = SmallVec::from_slice(&fpool[..ofcnt]);
        scrambled.final_discard = fpool[ofcnt..ofcnt + fdcnt].to_vec();
        scrambled.final_deck = fpool[ofcnt + fdcnt..].to_vec();

        // Zone 6: Scramble action_draft opponent hidden zones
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

        scrambled
    }

    fn assert_zero_leak_for_state(base: &GameState, actor: u8, data: &GameData) {
        let scrambled = scramble_state_all_zones(base, actor, false);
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

    fn assert_v2_zero_leak_for_state(
        base: &GameState,
        actor: u8,
        pk: &PublicKnowledgeTracker,
        data: &GameData,
    ) {
        let scrambled = scramble_state_all_zones(base, actor, true);
        for beta in [0.0f32, 0.7f32] {
            let mut r1 = GameRng::fast(424242);
            let mut r2 = GameRng::fast(424242);
            let d1 = constrained_determinize_v2_with_belief(base, actor, pk, &mut r1, data, beta);
            let d2 =
                constrained_determinize_v2_with_belief(&scrambled, actor, pk, &mut r2, data, beta);
            assert_eq!(
                d1.to_snapshot_json(data),
                d2.to_snapshot_json(data),
                "v2 6+1-zone zero-leak failed for actor {actor} beta={beta}!"
            );
        }
    }

    fn step_tracked(
        st: &mut GameState,
        opt: &crate::state::ActionKey,
        pks: &mut [PublicKnowledgeTracker; 2],
        data: &GameData,
    ) {
        let evs = capture_public_events(|| {
            engine::step_trusted(st, opt, data);
        });
        for pk in pks.iter_mut() {
            pk.observe_all(&evs);
        }
    }

    #[test]
    fn zero_leak_all_6_zones_across_game_phases() {
        let data = game_data();
        let mut st = engine::new_game(123, data, true);
        assert_zero_leak_for_state(&st, 0, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);
        assert_zero_leak_for_state(&st, 1, data);
        for _ in 0..5 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        assert_eq!(st.stack.last().unwrap().kind_str(), "setup_keep");
        assert_zero_leak_for_state(&st, 0, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);
        assert_zero_leak_for_state(&st, 1, data);
        let opts = engine::legal_options(&st, data);
        engine::step_trusted(&mut st, &opts[0], data);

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

        let mut rng = GameRng::fast(777);
        let det = determinize(&st, 0, &mut rng, data);
        assert!(det.players[1].hand.contains(&p1_pub));
        assert_eq!(det.players[1].hand.len(), st.players[1].hand.len());
        assert_eq!(det.players[1].tucked.len(), 1);
        assert_eq!(det.players[1].marine_pouches[0].1.len(), 2);
        assert_eq!(det.final_discard.len(), 1);
    }

    #[test]
    fn v2_zero_leak_all_6_plus_1_zones_across_4_phases() {
        let data = game_data();
        let mut st = engine::new_game(123, data, true);
        let mut pks = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];

        // Phase 1: ActionDraft R1 -> R2 -> R3
        for _ in 0..6 {
            let actor = engine::to_move(&st);
            assert_v2_zero_leak_for_state(&st, actor, &pks[actor as usize], data);
            let opts = engine::legal_options(&st, data);
            step_tracked(&mut st, &opts[0], &mut pks, data);
        }

        // Phase 2: SetupKeep
        assert_eq!(st.stack.last().unwrap().kind_str(), "setup_keep");
        for _ in 0..2 {
            let actor = engine::to_move(&st);
            assert_v2_zero_leak_for_state(&st, actor, &pks[actor as usize], data);
            let opts = engine::legal_options(&st, data);
            step_tracked(&mut st, &opts[0], &mut pks, data);
        }

        // Phase 3: Midgame with public_hand, pouch, tucked, search_deck misses, final bottom & discard
        let evs = capture_public_events(|| {
            let taken = E::take_from_display(&mut st, 0, data);
            E::to_hand(&mut st, 1, taken, true);
        });
        pks[0].observe_all(&evs);
        pks[1].observe_all(&evs);

        let c401 = data.special.c401;
        let p1_tuck = st.players[1].hand.pop().unwrap();
        st.players[1].tucked.push(p1_tuck);
        pks[0].observe(&PublicEvent::PouchTuck {
            player: 1,
            source: None,
            count: 1,
        });
        let p1_pouch = st.players[1].hand.pop().unwrap();
        st.players[1].add_pouch_cards(c401, &[p1_pouch]);
        pks[0].observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(c401),
            count: 1,
        });

        let evs_search = capture_public_events(|| {
            E::search_deck(&mut st, 0, |cid| data.card(cid).card_type == crate::ids::CardType::Sponsor, false);
        });
        pks[0].observe_all(&evs_search);
        pks[1].observe_all(&evs_search);

        // Actor 0 discards a final card to bottom of final_deck and another to final_discard
        let f_bot = st.players[0].final_cards.pop().unwrap();
        st.final_deck.insert(0, f_bot);
        pks[0].observe(&PublicEvent::FinalDiscardToBottom {
            player: 0,
            card: f_bot,
            final_deck_len_after: st.final_deck.len(),
        });
        let f_pile = st.final_deck.pop().unwrap();
        pks[0].observe(&PublicEvent::FinalDeckPopped);
        pks[1].observe(&PublicEvent::FinalDeckPopped);
        st.final_discard.push(f_pile);
        pks[0].observe(&PublicEvent::FinalDiscardToPile {
            player: 0,
            cards: vec![f_pile],
        });
        st.final_card_discarded = true;
        st.players[0].turns_taken = 12;
        st.players[1].turns_taken = 12;

        assert_v2_zero_leak_for_state(&st, 0, &pks[0], data);
        assert_v2_zero_leak_for_state(&st, 1, &pks[1], data);

        // Phase 4: Endgame
        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 74;
        assert_v2_zero_leak_for_state(&st, 0, &pks[0], data);
        assert_v2_zero_leak_for_state(&st, 1, &pks[1], data);
    }

    #[test]
    fn v2_pouch_swap_zero_leak_and_no_impossible_world() {
        let data = game_data();
        let mut st = engine::new_game(20261301, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let mut pk0 = PublicKnowledgeTracker::new(0);
        let src1 = data.special.c401;
        let src2 = data.initial_marine_deck_base[12];

        // Epoch 0 -> 1: opp publicly takes card A, then pouches 1 card into src1
        let card_a = st.deck.pop().unwrap();
        st.players[1].hand.push(card_a);
        st.players[1].public_hand.push(card_a);
        pk0.observe(&PublicEvent::PublicToHand {
            player: 1,
            card: card_a,
        });
        // Truly pouch card_a into src1
        let pos_a = st.players[1].hand.iter().position(|&c| c == card_a).unwrap();
        st.players[1].hand.remove(pos_a);
        st.players[1].add_pouch_cards(src1, &[card_a]);
        pk0.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src1),
            count: 1,
        });

        // Epoch 1 -> 2: opp publicly takes card B, then pouches 1 card into src2
        let card_b = st.deck.pop().unwrap();
        st.players[1].hand.push(card_b);
        st.players[1].public_hand.push(card_b);
        pk0.observe(&PublicEvent::PublicToHand {
            player: 1,
            card: card_b,
        });
        let tucked2 = st.players[1].hand.remove(0);
        st.players[1].add_pouch_cards(src2, &[tucked2]);
        pk0.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src2),
            count: 1,
        });

        // Verify temporal constraint BEFORE reveal: card_b MUST NEVER land in src1 (epoch 1 <= enter_epoch 1)!
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        let mut saw_a_in_hand = false;
        let mut saw_a_in_src1 = false;
        let mut saw_b_in_src2 = false;
        for seed in 0..200u64 {
            let mut rng = GameRng::fast(1000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert!(!w.deck.contains(&card_a), "card_a leaked into deck!");
            assert!(!w.deck.contains(&card_b), "card_b leaked into deck!");
            let s1_cards = w.players[1]
                .marine_pouches
                .iter()
                .find(|(k, _)| *k == src1)
                .map(|(_, v)| v.as_slice())
                .unwrap_or(&[]);
            let s2_cards = w.players[1]
                .marine_pouches
                .iter()
                .find(|(k, _)| *k == src2)
                .map(|(_, v)| v.as_slice())
                .unwrap_or(&[]);
            assert!(
                !s1_cards.contains(&card_b),
                "IMPOSSIBLE WORLD: card_b entered after src1 pouch yet landed in src1!"
            );
            if w.players[1].hand.contains(&card_a) {
                saw_a_in_hand = true;
            }
            if s1_cards.contains(&card_a) {
                saw_a_in_src1 = true;
            }
            if s2_cards.contains(&card_b) {
                saw_b_in_src2 = true;
            }
        }
        assert!(saw_a_in_hand && saw_a_in_src1 && saw_b_in_src2);

        // Now opp reveals entire hand -> card_a is NOT in hand, so card_a is PROVEN in src1/src2!
        let cur_hand = st.players[1].hand.clone();
        pk0.observe(&PublicEvent::RevealAllHand {
            player: 1,
            cards: cur_hand,
        });
        assert!(!pk0.sanitized_public_hand(data).contains(&card_a));
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        for seed in 0..50u64 {
            let mut rng = GameRng::fast(5000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert!(!w.players[1].hand.contains(&card_a));
            assert!(!w.players[1].public_hand.contains(&card_a));
            assert!(!w.deck.contains(&card_a));
        }
    }

    #[test]
    fn v2_ab_project_pouch_never_leaks_into_zoo_deck() {
        let data = game_data();
        let mut st = engine::new_game(20261302, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let mut pk0 = PublicKnowledgeTracker::new(0);
        let base_proj = st.base_project_deck.pop().unwrap();
        assert_eq!(
            data.card(base_proj).project_category,
            Some(ProjectCategory::Base)
        );
        let evs = capture_public_events(|| {
            E::to_hand(&mut st, 1, base_proj, true);
        });
        pk0.observe_all(&evs);

        // Opp pouches the Base Project face-down into marine_pouches!
        let pos = st.players[1]
            .hand
            .iter()
            .position(|&c| c == base_proj)
            .unwrap();
        st.players[1].hand.remove(pos);
        st.players[1].add_pouch_cards(data.special.c401, &[base_proj]);
        pk0.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(data.special.c401),
            count: 1,
        });

        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        for seed in 0..200u64 {
            let mut rng = GameRng::fast(8000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert!(
                !w.deck.contains(&base_proj),
                "IMPOSSIBLE WORLD: Base Conservation Project leaked into zoo deck!"
            );
            let in_hand = w.players[1].hand.contains(&base_proj);
            let in_pouch = w.players[1]
                .marine_pouches
                .iter()
                .any(|(_, v)| v.contains(&base_proj));
            assert!(in_hand ^ in_pouch);
        }
    }

    #[test]
    fn v2_reshuffle_ghost_card_eliminated_and_blind_draw_zero_leak() {
        let data = game_data();
        let mut st = engine::new_game(20261303, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let mut pk0 = PublicKnowledgeTracker::new(0);

        // Opp publicly takes ghost_card, then discards it (leaving ghost_card permanently in stale `public_hand`!)
        let ghost_card = st.deck.pop().unwrap();
        let evs1 = capture_public_events(|| {
            E::to_hand(&mut st, 1, ghost_card, true);
        });
        pk0.observe_all(&evs1);
        assert!(st.players[1].public_hand.contains(&ghost_card));

        let pos = st.players[1]
            .hand
            .iter()
            .position(|&c| c == ghost_card)
            .unwrap();
        st.players[1].hand.remove(pos);
        st.discard.push(ghost_card);
        pk0.observe(&PublicEvent::PublicLeaveHand {
            player: 1,
            card: ghost_card,
        });

        // Simulate reshuffle where ghost_card returns to deck (removing it from discard)
        let popped_disc = st.discard.pop().unwrap();
        assert_eq!(popped_disc, ghost_card);
        st.deck.push(ghost_card);
        pk0.observe(&PublicEvent::DeckReshuffled);
        // Raw GameState STILL has stale ghost_card in `public_hand`!
        assert!(st.players[1].public_hand.contains(&ghost_card));
        // PublicKnowledgeTracker sanitized_public_hand MUST NOT contain ghost_card!
        assert!(!pk0.sanitized_public_hand(data).contains(&ghost_card));

        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);

        // Even if opp blind-draws ghost_card into their hand, v2 MUST treat it as unknown (no leak!)
        let dpos = st.deck.iter().position(|&c| c == ghost_card).unwrap();
        st.deck.remove(dpos);
        st.players[1].hand.push(ghost_card);
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);

        let mut in_deck_cnt = 0usize;
        for seed in 0..100u64 {
            let mut rng = GameRng::fast(9000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert!(
                !w.players[1].public_hand.contains(&ghost_card),
                "stale ghost_card survived in determinized public_hand!"
            );
            if w.deck.contains(&ghost_card) {
                in_deck_cnt += 1;
            }
        }
        assert!(
            in_deck_cnt > 50,
            "blind-drawn post-reshuffle ghost_card was erroneously pinned in opp.hand! in_deck={in_deck_cnt}"
        );
    }

    #[test]
    fn v2_final_deck_draw_through_and_reshuffle_invalidation() {
        let data = game_data();
        let mut st = engine::new_game(20261304, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let mut pk0 = PublicKnowledgeTracker::new(0);

        // Trim final_deck to 2 cards so draw-through is fast to test
        while st.final_deck.len() > 2 {
            let c = st.final_deck.pop().unwrap();
            st.final_discard.push(c);
        }
        // Actor 0 discards f_bot to bottom of final_deck (`remaining_above = 2`) and f_pile to final_discard
        let f_bot = st.players[0].final_cards.pop().unwrap();
        st.final_deck.insert(0, f_bot);
        pk0.observe(&PublicEvent::FinalDiscardToBottom {
            player: 0,
            card: f_bot,
            final_deck_len_after: st.final_deck.len(),
        });
        let f_pile = st.final_discard[0];
        pk0.observe(&PublicEvent::FinalDiscardToPile {
            player: 0,
            cards: vec![f_pile],
        });

        // Before draw-through: NEITHER f_bot NOR f_pile may ever be assigned to opp.final_cards!
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        for seed in 0..100u64 {
            let mut rng = GameRng::fast(11000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert!(!w.players[1].final_cards.contains(&f_bot));
            assert!(!w.players[1].final_cards.contains(&f_pile));
            assert_eq!(w.final_deck[0], f_bot);
            assert!(w.final_discard.contains(&f_pile));
        }

        // Draw through ALL 3 cards of final_deck (2 above + f_bot itself) -> opp receives f_bot!
        let d1 = st.final_deck.pop().unwrap();
        pk0.observe(&PublicEvent::FinalDeckPopped);
        st.final_discard.push(d1);
        let d2 = st.final_deck.pop().unwrap();
        pk0.observe(&PublicEvent::FinalDeckPopped);
        st.final_discard.push(d2);
        let d3 = st.final_deck.pop().unwrap();
        assert_eq!(d3, f_bot);
        pk0.observe(&PublicEvent::FinalDeckPopped);
        st.players[1].final_cards.push(d3);

        // `f_bot` exclusion MUST now be invalidated (f_bot can appear in opp.final_cards without impossible world!)
        assert!(pk0.self_discarded_final_bottom.is_empty());
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        let mut saw_f_bot_in_opp = false;
        for seed in 0..200u64 {
            let mut rng = GameRng::fast(12000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            if w.players[1].final_cards.contains(&f_bot) {
                saw_f_bot_in_opp = true;
            }
            assert!(!w.players[1].final_cards.contains(&f_pile));
        }
        assert!(saw_f_bot_in_opp, "f_bot should be eligible for opp after draw-through!");

        // FinalDeckReshuffled invalidates f_pile too!
        std::mem::swap(&mut st.final_deck, &mut st.final_discard);
        pk0.observe(&PublicEvent::FinalDeckReshuffled);
        assert!(pk0.self_discarded_final_pile.is_empty());
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        let mut saw_f_pile_in_opp = false;
        for seed in 0..200u64 {
            let mut rng = GameRng::fast(13000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            if w.players[1].final_cards.contains(&f_pile) {
                saw_f_pile_in_opp = true;
            }
        }
        assert!(saw_f_pile_in_opp, "f_pile should be eligible for opp after reshuffle!");
    }

    #[test]
    fn v2_action_draft_r2_r3_deterministic_constraints_zero_leak() {
        let data = game_data();
        let mut st = engine::new_game(20261305, data, false);
        let mut pks = [PublicKnowledgeTracker::new(0), PublicKnowledgeTracker::new(1)];

        // Round 1: seat 0 then seat 1 pick
        let o0 = engine::legal_options(&st, data);
        step_tracked(&mut st, &o0[0], &mut pks, data);
        let o1 = engine::legal_options(&st, data);
        step_tracked(&mut st, &o1[0], &mut pks, data);
        assert_eq!(pks[0].draft_passed_r1.len(), 2);
        assert_eq!(pks[1].draft_passed_r1.len(), 2);

        // Round 2, seat 0 acting (!submitted[1]): opp packet MUST equal pks[0].draft_passed_r1
        assert_eq!(st.action_draft.as_ref().unwrap().round, 2);
        assert_v2_zero_leak_for_state(&st, 0, &pks[0], data);
        for seed in 0..50u64 {
            let mut rng = GameRng::fast(14000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pks[0], &mut rng, data);
            let pkt = &w.action_draft.as_ref().unwrap().packets[1];
            assert_eq!(pkt.len(), 2);
            for c in &pks[0].draft_passed_r1 {
                assert!(pkt.contains(c));
            }
        }
        let o2 = engine::legal_options(&st, data);
        step_tracked(&mut st, &o2[0], &mut pks, data);

        // Round 2, seat 1 acting (submitted[0] == true): 1 of pks[1].draft_passed_r1 in packet[0], 1 in kept[0]
        assert_v2_zero_leak_for_state(&st, 1, &pks[1], data);
        for seed in 0..50u64 {
            let mut rng = GameRng::fast(15000 + seed);
            let w = constrained_determinize_v2(&st, 1, &pks[1], &mut rng, data);
            let ad = w.action_draft.as_ref().unwrap();
            for c in &pks[1].draft_passed_r1 {
                assert!(ad.packets[0].contains(c) ^ ad.kept[0].contains(c));
            }
        }
        let o3 = engine::legal_options(&st, data);
        step_tracked(&mut st, &o3[0], &mut pks, data);

        // Round 3, seat 0 acting: 2 of opp's kept cards are DETERMINISTICALLY known!
        assert_eq!(st.action_draft.as_ref().unwrap().round, 3);
        let c_ret = st.action_draft.as_ref().unwrap().kept[0][2];
        let c_kept_r2 = pks[0]
            .draft_passed_r1
            .iter()
            .copied()
            .find(|&c| c != c_ret)
            .unwrap();
        let c_passed_r2 = pks[0].draft_passed_r2[0];
        assert_v2_zero_leak_for_state(&st, 0, &pks[0], data);
        for seed in 0..50u64 {
            let mut rng = GameRng::fast(16000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pks[0], &mut rng, data);
            let kept1 = &w.action_draft.as_ref().unwrap().kept[1];
            assert!(kept1.contains(&c_kept_r2));
            assert!(kept1.contains(&c_passed_r2));
        }
    }

    #[test]
    fn v2_search_deck_bottom_misses_excluded_until_draw_or_reshuffle() {
        let data = game_data();
        let mut st = engine::new_game(20261306, data, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, data);
            engine::step_trusted(&mut st, &opts[0], data);
        }
        let mut pk0 = PublicKnowledgeTracker::new(0);

        // Force a search_deck with at least 3 misses before finding a sponsor/animal
        let target_cid = st.deck[st.deck.len() - 5];
        let evs = capture_public_events(|| {
            let found = E::search_deck(&mut st, 0, |cid| cid == target_cid, false);
            assert_eq!(found, Some(target_cid));
        });
        pk0.observe_all(&evs);
        assert_eq!(pk0.search_deck_bottom_misses.len(), 1);
        let misses = pk0.search_deck_bottom_misses[0].cards.clone();
        assert_eq!(misses.len(), 4);

        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
        for seed in 0..50u64 {
            let mut rng = GameRng::fast(17000 + seed);
            let w = constrained_determinize_v2(&st, 0, &pk0, &mut rng, data);
            assert_eq!(&w.deck[0..4], misses.as_slice());
            for &m in &misses {
                assert!(!w.players[1].hand.contains(&m));
            }
        }

        // After reshuffle, bottom misses are cleared and can be freely dealt!
        pk0.observe(&PublicEvent::DeckReshuffled);
        assert!(pk0.search_deck_bottom_misses.is_empty());
        assert_v2_zero_leak_for_state(&st, 0, &pk0, data);
    }
}
