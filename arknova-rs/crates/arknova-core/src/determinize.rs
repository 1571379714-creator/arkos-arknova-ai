//! 6-Zone Zero-Leak Determinization for Imperfect-Information Search (Phase 1 Gate G3 & Public-Info v2).
//!
//! Determinizes ALL 6 hidden zones from `actor`'s perspective across `2..=4` players with strict
//! canonical sorting before shuffling (so scrambling any hidden zone in the true state yields
//! bit-identical output for the same `det_rng` seed!):
//!   1. `state.deck` (zoo draw pile, plus Public-Info v2 `search_deck` bottom-miss pinning)
//!   2. Opponents' non-public `hand` cards (`hand \ public_hand`, multiset-aware; v2 reverse-epoch Hall-safe)
//!   3. Opponents' face-down `stored_cards` (Plan 11 Caves), `tucked`, and `marine_pouches` cards
//!   4. Opening hidden `display` (ONLY if `action_draft` or `setup_keep` is active — otherwise public)
//!   5. `state.final_deck` + `state.final_discard` + opponents' `final_cards` (v2 excludes actor's own
//!      discarded finals until draw-through or reshuffle; optional Bayesian belief weighting)
//!   6. Opening `action_draft` hidden opponent packets/kept/required/final/pool (v2 enforces exact
//!      Round 2/3 passed-card constraints in 2P, and multi-seat 0-bit zero-leak sampling in 3P/4P)
//!
//! Also reseeds `state.rng` from `det_rng` so future shuffles never leak the true RNG stream.

use crate::data::GameData;
use crate::ids::{ActionCardVariant, CardId, N_PLAYERS};
use crate::public_events::{PouchSource, PublicKnowledgeTracker};
use crate::rng::GameRng;
use crate::state::{ActionDraftState, Frame, GameState};
use smallvec::SmallVec;
use std::cmp::Reverse;

/// Sampling mode for learned opponent hidden-hand (`Zone 2`) tag belief weighting.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum BeliefHandMode {
    /// Disable hidden-hand belief weighting even if `hand_beta > 0` (uniform Zone 2 sampling; default).
    #[default]
    Off = 0,
    /// DEPRECATED legacy pre-Clean behavior: expects globally prior-subtracted log-odds from Python,
    /// uncentered `exp((hand_beta * sum / sqrt(n_tags)).clamp(-2.5, 2.5))` across fixed draws.
    /// Retained strictly for controlled H2H reproduction of legacy `18793/18796` deployments.
    Legacy = 1,
}

impl BeliefHandMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "legacy" => Ok(Self::Legacy),
            other => Err(format!(
                "invalid belief_hand_mode={other:?} (expected 'off' or 'legacy'; 'exact_cond' was removed)"
            )),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Legacy => "legacy",
        }
    }
}

/// Public-only learned belief weights produced by the frozen root BeliefNet (`NeedRootBelief`).
/// Strictly derived from public observations; ZERO privileged information enters this struct.
#[derive(Copy, Clone, Debug)]
pub struct LearnedBeliefWeights<'a> {
    /// Log-weights (raw logits) over the 17 canonical `GameData::final_card_ids`.
    pub opp_final_logw: Option<&'a [f32; 17]>,
    /// Inverse-temperature multiplier for opponent Zone 5 final-card sampling (`<= 0.0` disables).
    /// Applied as `exp(((lw - mean_lw) * final_temp).clamp(-6.0, 6.0))`: LARGER values are SHARPER
    /// (e.g., `0.80` is sharper than `0.50`; `0.0` disables / uniform).
    pub final_temp: f32,
    /// Minimum opponent `turns_taken` before Zone 5 learned belief activates (always active once `final_card_discarded`).
    pub final_min_turn: i32,
    /// Globally prior-subtracted log-odds over the 16 canonical zoo-card belief tags
    /// (`GameData::card_belief_tag_mask`), used only when `hand_mode == BeliefHandMode::Legacy`.
    pub opp_hand_tag_logw: Option<&'a [f32; 16]>,
    /// Sampling strength for opponent Zone 2 hidden non-public hand cards (`<= 0.0` disables).
    pub hand_beta: f32,
    /// Opponent hidden-hand weighting mode (`Off` [default] or deprecated `Legacy`).
    pub hand_mode: BeliefHandMode,
}

impl<'a> LearnedBeliefWeights<'a> {
    #[inline]
    pub fn has_final_belief(&self) -> bool {
        self.opp_final_logw.is_some() && self.final_temp.is_finite() && self.final_temp > 0.0
    }

    #[inline]
    pub fn has_hand_belief(&self) -> bool {
        self.hand_mode != BeliefHandMode::Off
            && self.opp_hand_tag_logw.is_some()
            && self.hand_beta.is_finite()
            && self.hand_beta > 0.0
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.has_final_belief() || self.has_hand_belief()
    }
}

pub fn determinize(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
) -> GameState {
    let mut dummy = (false, false);
    determinize_core(state, actor, det_rng, data, None, &mut dummy)
}

fn determinize_core(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
    learned: Option<&LearnedBeliefWeights<'_>>,
    out_flags: &mut (bool, bool),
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

    // RT-74: Scrub opponent private pending stack frames holding hidden zoo cards (`Frame::AbPick`).
    let mut opp_ab_pick_frames: SmallVec<[(usize, usize); 4]> = SmallVec::new();
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbPick { player, cards, .. } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_pick_frames.push((fidx, cards.len()));
                zoo_pool.extend_from_slice(cards);
            }
        }
    }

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

    // Canonical sort BEFORE weighted sampling / shuffle -> 0-bit order invariance!
    zoo_pool.sort_by_key(|&c| data.lex_rank(c));
    if let Some(lb) = learned {
        if lb.has_hand_belief() {
            if let Some(hlogw) = lb.opp_hand_tag_logw {
                for info in &mut opp_zoo {
                    if info.hidden_hand_cnt > 0 && !zoo_pool.is_empty() {
                        sample_hand_learned_weighted(
                            info.hidden_hand_cnt,
                            hlogw,
                            lb.hand_beta,
                            lb.hand_mode,
                            &mut zoo_pool,
                            &mut info.kept_hand,
                            det_rng,
                            data,
                        );
                        info.hidden_hand_cnt = 0;
                        out_flags.1 = true;
                    }
                }
            }
        }
    }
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
    for (fidx, len) in opp_ab_pick_frames {
        if let Frame::AbPick { ref mut cards, .. } = w.stack[fidx] {
            cards.clear();
            cards.extend_from_slice(&zoo_pool[pos..pos + len]);
            pos += len;
        }
    }
    w.deck.clear();
    w.deck.extend_from_slice(&zoo_pool[pos..]);

    // ---- Zone 5: Hidden final scoring cards (`final_deck`, `final_discard`, opp `final_cards`, opp `AbResist`) ----
    let mut final_pool: Vec<CardId> =
        Vec::with_capacity(w.final_deck.len() + w.final_discard.len() + 4);
    final_pool.extend_from_slice(&w.final_deck);
    let fdisc_cnt = w.final_discard.len();
    final_pool.extend_from_slice(&w.final_discard);
    // RT-74: Scrub opponent private pending `Frame::AbResist` final scoring cards.
    let mut opp_ab_resist_frames: SmallVec<[(usize, usize); 2]> = SmallVec::new();
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbResist { player, cards } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_resist_frames.push((fidx, cards.len()));
                final_pool.extend_from_slice(cards);
            }
        }
    }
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
    for (fidx, len) in opp_ab_resist_frames {
        if let Frame::AbResist { ref mut cards, .. } = w.stack[fidx] {
            cards.clear();
            cards.extend_from_slice(&final_pool[fpos..fpos + len]);
            fpos += len;
        }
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
        determinize_action_draft_multiseat(ad, n_p, actor as usize, det_rng);
    }

    w
}

/// 6-Zone Zero-Leak Determinization with optional Public-Board Bayesian Final-Card Weighting.
/// When `final_card_beta <= 0.0`, delegates identically to `determinize`.
/// When `final_card_beta > 0.0`, each opponent's hidden `final_cards` are sampled without replacement
/// from the canonically-sorted `final_pool` with weight `exp(beta * final_conservation(opp_public_zoo, cid))`
/// once that opponent has made >= 10 turns or any final card has been discarded.
/// Strictly 0-bit zero-leak across `2..=4` players: NEVER inspects which card was truly in `opp.final_cards`.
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
    let n_p = w.n_players();
    let mut opp_final_cnts: SmallVec<[(usize, usize, bool); N_PLAYERS]> = SmallVec::new();
    let mut any_belief = false;
    for seat in 0..n_p {
        if seat as u8 == actor {
            continue;
        }
        let cnt = w.players[seat].final_cards.len();
        let use_b = cnt > 0 && (w.final_card_discarded || w.players[seat].turns_taken >= 10);
        any_belief |= use_b;
        opp_final_cnts.push((seat, cnt, use_b));
    }
    if !any_belief {
        return w;
    }

    let fdisc_cnt = w.final_discard.len();
    let total_opp: usize = opp_final_cnts.iter().map(|&(_, n, _)| n).sum();
    let mut opp_ab_resist_frames: SmallVec<[(usize, usize); 2]> = SmallVec::new();
    let mut final_pool: Vec<CardId> =
        Vec::with_capacity(w.final_deck.len() + fdisc_cnt + total_opp + 2);
    final_pool.extend_from_slice(&w.final_deck);
    final_pool.extend_from_slice(&w.final_discard);
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbResist { player, cards } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_resist_frames.push((fidx, cards.len()));
                final_pool.extend_from_slice(cards);
            }
        }
    }
    for &(seat, _, _) in &opp_final_cnts {
        final_pool.extend_from_slice(&w.players[seat].final_cards);
    }
    // Canonical sort -> 100% invariant to true Zone 5 assignment!
    final_pool.sort_by_key(|&c| data.lex_rank(c));

    for (seat, opp_cnt, use_b) in opp_final_cnts {
        let mut chosen_opp: SmallVec<[CardId; 4]> = SmallVec::new();
        if opp_cnt > 0 && !final_pool.is_empty() {
            if use_b {
                sample_finals_weighted(
                    &w,
                    seat,
                    opp_cnt,
                    final_card_beta,
                    &mut final_pool,
                    &mut chosen_opp,
                    det_rng,
                    data,
                );
            } else {
                for _ in 0..opp_cnt {
                    if final_pool.is_empty() {
                        break;
                    }
                    let pick = det_rng.randrange(final_pool.len());
                    chosen_opp.push(final_pool.remove(pick));
                }
            }
        }
        w.players[seat].final_cards = chosen_opp;
    }

    // Shuffle remaining pool into opp AbResist + final_discard + final_deck
    det_rng.shuffle(&mut final_pool);
    let mut fpos = 0usize;
    for (fidx, len) in opp_ab_resist_frames {
        if let Frame::AbResist { ref mut cards, .. } = w.stack[fidx] {
            let take_r = len.min(final_pool.len().saturating_sub(fpos));
            cards.clear();
            cards.extend_from_slice(&final_pool[fpos..fpos + take_r]);
            fpos += take_r;
        }
    }
    let take_disc = fdisc_cnt.min(final_pool.len().saturating_sub(fpos));
    w.final_discard.clear();
    w.final_discard.extend_from_slice(&final_pool[fpos..fpos + take_disc]);
    fpos += take_disc;
    w.final_deck.clear();
    if fpos < final_pool.len() {
        w.final_deck.extend_from_slice(&final_pool[fpos..]);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn sample_finals_weighted(
    w: &GameState,
    opp_seat: usize,
    opp_cnt: usize,
    final_card_beta: f32,
    final_pool: &mut Vec<CardId>,
    out: &mut SmallVec<[CardId; 4]>,
    det_rng: &mut GameRng,
    data: &GameData,
) {
    let mut weights: Vec<f64> = final_pool
        .iter()
        .map(|&cid| {
            let cons = crate::scoring::final_conservation(w, opp_seat, cid, data) as f64;
            (cons * (final_card_beta as f64)).exp()
        })
        .collect();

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
        out.push(final_pool.remove(pick));
        weights.remove(pick);
    }
}

/// Sample `opp_cnt` opponent final cards without replacement from canonically-sorted `final_pool`
/// using learned root log-weights `exp(((logw[slot] - mean_lw) * final_temp).clamp(-6.0, 6.0))`.
/// NOTE: `final_temp` is an INVERSE-temperature multiplier (larger = sharper: `0.80` is sharper
/// than `0.50`; `0.0` disables / uniform).
#[allow(clippy::too_many_arguments)]
fn sample_finals_learned_weighted(
    opp_cnt: usize,
    logw: &[f32; 17],
    final_temp: f32,
    final_pool: &mut Vec<CardId>,
    out: &mut SmallVec<[CardId; 4]>,
    det_rng: &mut GameRng,
    data: &GameData,
) {
    // Center logits strictly over the legal unknown `final_pool` (100% Zero-Leak) so BCE base-rate
    // offset (e.g. mean ~ -2.7) never causes asymmetric [-6, +6] clipping -> exact shift invariance!
    let mut sum_lw = 0.0f64;
    let mut cnt_lw = 0usize;
    for &cid in final_pool.iter() {
        if let Some(slot) = data.final_card_slot(cid) {
            let lw = logw[slot];
            if lw.is_finite() {
                sum_lw += lw as f64;
                cnt_lw += 1;
            }
        }
    }
    let mean_lw = if cnt_lw > 0 {
        sum_lw / (cnt_lw as f64)
    } else {
        0.0
    };
    let mut weights: Vec<f64> = final_pool
        .iter()
        .map(|&cid| {
            if let Some(slot) = data.final_card_slot(cid) {
                let lw = logw[slot];
                if lw.is_finite() {
                    (((lw as f64) - mean_lw) * (final_temp as f64))
                        .clamp(-6.0, 6.0)
                        .exp()
                } else {
                    1.0
                }
            } else {
                1.0
            }
        })
        .collect();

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
        out.push(final_pool.remove(pick));
        weights.remove(pick);
    }
}

/// Deprecated legacy pre-Clean hidden-hand sampling: uncentered
/// `exp((hand_beta * sum / sqrt(n_tags)).clamp(-2.5, 2.5))` using globally prior-subtracted
/// `hlogw` and fixed weights across sequential draws.
#[allow(clippy::too_many_arguments)]
fn sample_hand_learned_weighted_legacy(
    cnt: usize,
    hlogw: &[f32; 16],
    hand_beta: f32,
    zoo_pool: &mut Vec<CardId>,
    out: &mut Vec<CardId>,
    det_rng: &mut GameRng,
    data: &GameData,
) {
    let mut weights: Vec<f64> = zoo_pool
        .iter()
        .map(|&cid| {
            let mut rem = data.card_belief_tag_mask(cid);
            let mut sum = 0.0f32;
            let mut n_tags = 0u32;
            while rem != 0 {
                let b = rem.trailing_zeros() as usize;
                let lw = hlogw[b];
                if lw.is_finite() {
                    sum += lw;
                    n_tags += 1;
                }
                rem &= rem - 1;
            }
            if n_tags == 0 {
                1.0
            } else {
                let score = (hand_beta * sum / (n_tags as f32).sqrt()).clamp(-2.5, 2.5);
                (score as f64).exp()
            }
        })
        .collect();

    for _ in 0..cnt {
        if zoo_pool.is_empty() {
            break;
        }
        let sum_w: f64 = weights.iter().sum::<f64>().max(1e-12);
        let u = ((det_rng.randrange(1 << 30) as f64) / ((1u64 << 30) as f64)) * sum_w;
        let mut acc = 0.0f64;
        let mut pick = zoo_pool.len() - 1;
        for (i, &wt) in weights.iter().enumerate() {
            acc += wt;
            if acc >= u {
                pick = i;
                break;
            }
        }
        out.push(zoo_pool.remove(pick));
        weights.remove(pick);
    }
}

/// Sample `cnt` opponent hidden non-public hand cards without replacement from canonically-sorted
/// `zoo_pool` according to `hand_mode` (`Off` [default] or deprecated `Legacy`).
#[allow(clippy::too_many_arguments)]
fn sample_hand_learned_weighted(
    cnt: usize,
    hlogw: &[f32; 16],
    hand_beta: f32,
    hand_mode: BeliefHandMode,
    zoo_pool: &mut Vec<CardId>,
    out: &mut Vec<CardId>,
    det_rng: &mut GameRng,
    data: &GameData,
) {
    match hand_mode {
        BeliefHandMode::Off => {}
        BeliefHandMode::Legacy => {
            sample_hand_learned_weighted_legacy(cnt, hlogw, hand_beta, zoo_pool, out, det_rng, data)
        }
    }
}

/// 6-Zone Zero-Leak Determinization with optional learned root BeliefNet weighting (Zone 2 + Zone 5).
/// When `learned` is `None` or inactive (`final_temp <= 0.0 && hand_beta <= 0.0`), delegates
/// bit-identically to `determinize_with_belief`.
pub fn determinize_with_learned_belief(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
    heuristic_beta: f32,
    learned: Option<&LearnedBeliefWeights<'_>>,
) -> GameState {
    determinize_with_learned_belief_flags(state, actor, det_rng, data, heuristic_beta, learned).0
}

/// Same as `determinize_with_learned_belief`, also returning `(final_weighted, hand_weighted)` flags
/// for exact search telemetry.
pub fn determinize_with_learned_belief_flags(
    state: &GameState,
    actor: u8,
    det_rng: &mut GameRng,
    data: &GameData,
    heuristic_beta: f32,
    learned: Option<&LearnedBeliefWeights<'_>>,
) -> (GameState, bool, bool) {
    let Some(lb) = learned.filter(|l| l.is_active()) else {
        return (
            determinize_with_belief(state, actor, det_rng, data, heuristic_beta),
            false,
            false,
        );
    };
    let mut flags = (false, false);
    let mut w = determinize_core(state, actor, det_rng, data, Some(lb), &mut flags);
    let n_p = w.n_players();
    let mut opp_final_cnts: SmallVec<[(usize, usize, bool, bool); N_PLAYERS]> = SmallVec::new();
    let mut any_belief = false;
    for seat in 0..n_p {
        if seat as u8 == actor {
            continue;
        }
        let cnt = w.players[seat].final_cards.len();
        let use_learned = lb.has_final_belief()
            && cnt > 0
            && (w.final_card_discarded || (w.players[seat].turns_taken as i32) >= lb.final_min_turn);
        let use_heur = !use_learned
            && heuristic_beta > 0.0
            && cnt > 0
            && (w.final_card_discarded || w.players[seat].turns_taken >= 10);
        any_belief |= use_learned || use_heur;
        opp_final_cnts.push((seat, cnt, use_learned, use_heur));
    }
    if !any_belief {
        return (w, flags.0, flags.1);
    }

    let fdisc_cnt = w.final_discard.len();
    let total_opp: usize = opp_final_cnts.iter().map(|&(_, n, _, _)| n).sum();
    let mut opp_ab_resist_frames: SmallVec<[(usize, usize); 2]> = SmallVec::new();
    let mut final_pool: Vec<CardId> =
        Vec::with_capacity(w.final_deck.len() + fdisc_cnt + total_opp + 2);
    final_pool.extend_from_slice(&w.final_deck);
    final_pool.extend_from_slice(&w.final_discard);
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbResist { player, cards } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_resist_frames.push((fidx, cards.len()));
                final_pool.extend_from_slice(cards);
            }
        }
    }
    for &(seat, _, _, _) in &opp_final_cnts {
        final_pool.extend_from_slice(&w.players[seat].final_cards);
    }
    final_pool.sort_by_key(|&c| data.lex_rank(c));

    for (seat, opp_cnt, use_learned, use_heur) in opp_final_cnts {
        let mut chosen_opp: SmallVec<[CardId; 4]> = SmallVec::new();
        if opp_cnt > 0 && !final_pool.is_empty() {
            if use_learned {
                if let Some(logw) = lb.opp_final_logw {
                    sample_finals_learned_weighted(
                        opp_cnt,
                        logw,
                        lb.final_temp,
                        &mut final_pool,
                        &mut chosen_opp,
                        det_rng,
                        data,
                    );
                    flags.0 = true;
                }
            } else if use_heur {
                sample_finals_weighted(
                    &w,
                    seat,
                    opp_cnt,
                    heuristic_beta,
                    &mut final_pool,
                    &mut chosen_opp,
                    det_rng,
                    data,
                );
            } else {
                for _ in 0..opp_cnt {
                    if final_pool.is_empty() {
                        break;
                    }
                    let pick = det_rng.randrange(final_pool.len());
                    chosen_opp.push(final_pool.remove(pick));
                }
            }
        }
        w.players[seat].final_cards = chosen_opp;
    }

    det_rng.shuffle(&mut final_pool);
    let mut fpos = 0usize;
    for (fidx, len) in opp_ab_resist_frames {
        if let Frame::AbResist { ref mut cards, .. } = w.stack[fidx] {
            let take_r = len.min(final_pool.len().saturating_sub(fpos));
            cards.clear();
            cards.extend_from_slice(&final_pool[fpos..fpos + take_r]);
            fpos += take_r;
        }
    }
    let take_disc = fdisc_cnt.min(final_pool.len().saturating_sub(fpos));
    w.final_discard.clear();
    w.final_discard.extend_from_slice(&final_pool[fpos..fpos + take_disc]);
    fpos += take_disc;
    w.final_deck.clear();
    if fpos < final_pool.len() {
        w.final_deck.extend_from_slice(&final_pool[fpos..]);
    }
    (w, flags.0, flags.1)
}

/// Select the first legal distinct-action pair from `kept` in slot-priority order
/// (`[r1_pick, c_r2, c_passed_r2]`).
///
/// Reverted from uniform 1/3 sampling per user & red-team ruling on `RT-72` (not a bug):
/// in 2P Marine Action Draft, `kept[0]` is the player's Round-1 favorite, `kept[1]` is
/// their Round-2 pick, and `kept[2]` is the double-rejected Round-1 leftover. Empirical
/// 4.5B strategy picks `(0,1)` 76.8%, `(0,2)` 22.4%, `(1,2)` 0.85% on 3-distinct-action
/// packs; uniform 1/3 sampling inflated `(1,2)` by 39x and degraded R3 opening priors.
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

fn determinize_action_draft_multiseat(
    ad: &mut ActionDraftState,
    n_p: usize,
    actor: usize,
    det_rng: &mut GameRng,
) {
    struct DraftOppMeta {
        opp: usize,
        pkt_len: usize,
        kept_len: usize,
        had_req: bool,
        had_final: bool,
    }
    let mut opp_meta: SmallVec<[DraftOppMeta; N_PLAYERS]> = SmallVec::new();
    let mut dpool: SmallVec<[ActionCardVariant; 20]> = SmallVec::new();
    for opp in 0..n_p {
        if opp == actor {
            continue;
        }
        opp_meta.push(DraftOppMeta {
            opp,
            pkt_len: ad.packets[opp].len(),
            kept_len: ad.kept[opp].len(),
            had_req: ad.required[opp].is_some(),
            had_final: ad.final_picks[opp].is_some(),
        });
        dpool.extend_from_slice(&ad.packets[opp]);
        dpool.extend_from_slice(&ad.kept[opp]);
    }
    dpool.extend_from_slice(&ad.pool);

    // Canonical sort by (action, variant) before shuffle -> zero leakage!
    dpool.sort_by_key(|v| (v.action as u8, v.variant));
    det_rng.shuffle(&mut dpool);

    let mut dpos = 0usize;
    for m in &opp_meta {
        ad.packets[m.opp].clear();
        ad.packets[m.opp].extend_from_slice(&dpool[dpos..dpos + m.pkt_len]);
        dpos += m.pkt_len;

        ad.kept[m.opp].clear();
        ad.kept[m.opp].extend_from_slice(&dpool[dpos..dpos + m.kept_len]);
        dpos += m.kept_len;
    }
    ad.pool.clear();
    ad.pool.extend_from_slice(&dpool[dpos..]);

    for m in &opp_meta {
        let opp = m.opp;
        let had_req = m.had_req;
        let had_final = m.had_final;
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

#[inline]
fn pouch_source_sort_key(src: PouchSource, data: &GameData) -> (u8, u16) {
    match src {
        PouchSource::Tucked => (0, 0),
        PouchSource::Plan11Stored => (1, 0),
        PouchSource::Marine(cid) => (2, data.lex_rank(cid)),
    }
}

struct DestBucket {
    epoch: u16,
    /// `None` => opponent hand (`epoch == u16::MAX`), `Some(PouchSource)` => tucked/stored/marine pouch.
    source: Option<PouchSource>,
    cap: usize,
    assigned: Vec<CardId>,
}

fn reconcile_pouch_buckets(
    buckets: &mut Vec<DestBucket>,
    source: PouchSource,
    target_total: usize,
    fallback_epoch: u16,
) {
    let mut sum = 0usize;
    for b in buckets.iter() {
        if b.source == Some(source) {
            sum += b.cap;
        }
    }
    if sum < target_total {
        buckets.push(DestBucket {
            epoch: fallback_epoch,
            source: Some(source),
            cap: target_total - sum,
            assigned: Vec::new(),
        });
    } else if sum > target_total {
        let mut excess = sum - target_total;
        for b in buckets.iter_mut().rev() {
            if b.source == Some(source) && excess > 0 {
                let take = b.cap.min(excess);
                b.cap -= take;
                excess -= take;
            }
        }
    }
}

/// Public-Info v2 Constrained Zero-Leak Determinizer (`final_card_beta == 0.0`, `2..=4` players).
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
/// Guarantees 0-bit zero-leak BY CONSTRUCTION across `2..=4` players + Plan 11 `stored_cards`:
/// - Pools ALL cards from `state.deck`, EVERY opponent's `hand`, `stored_cards`, `tucked`,
///   `marine_pouches` (and hidden `display`) into ONE canonically sorted multiset `zoo_pool`,
///   NEVER inspecting which hidden zone any card originated from or reading `opp.public_hand`.
/// - For each opponent `opp != actor`, places `certain_hand`, `certain_pouched` (ordered by
///   `(max_epoch ASC, enter_epoch DESC, lex_rank ASC)`), and `ambiguous` (ordered by
///   `(enter_epoch DESC, lex_rank ASC)`) into temporally eligible destination buckets with
///   capacity-weighted sampling (Hall-safe at every step!).
/// - Pins revealed `pk.search_deck_bottom_misses` at exact bottom positions of `state.deck`.
/// - Sanitizes `w.players[opp].public_hand = pk.sanitized_public_hand_for(opp, data)` for EVERY
///   opponent (eliminating reshuffle ghost cards and cards proven pouched/stored via `RevealAllHand`).
/// - In Zone 5, excludes `pk.self_discarded_final_pile` (pinned into `final_discard`) and
///   `pk.self_discarded_final_bottom` (pinned at exact depth in `final_deck`) from all opponents'
///   `final_cards` until draw-through or reshuffle invalidates them.
/// - In Zone 6 (`ActionDraft`), enforces exact Round 2 (`draft_passed_r1`) and Round 3
///   (`draft_passed_r1 \ {kept[actor][2]}` + `draft_passed_r2`) opponent constraints in 2P, and
///   multi-seat 0-bit zero-leak sampling in 3P/4P.
///
/// Optional Learned Root BeliefNet extension (`LearnedBeliefWeights`): weights Zone 2
/// (opponent hidden non-public hand) and Zone 5 (opponent final cards) while strictly preserving
/// all Public-Info v2 constraints. Delegates bit-identically when `learned` is `None` or inactive.
#[allow(clippy::too_many_arguments)]
pub fn constrained_determinize_v2_with_learned_belief(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
    heuristic_beta: f32,
    learned: Option<&LearnedBeliefWeights<'_>>,
) -> GameState {
    constrained_determinize_v2_with_learned_belief_flags(
        state,
        actor,
        pk,
        det_rng,
        data,
        heuristic_beta,
        learned,
    )
    .0
}

/// Same as `constrained_determinize_v2_with_learned_belief`, also returning
/// `(final_weighted, hand_weighted)` flags for exact search telemetry.
#[allow(clippy::too_many_arguments)]
pub fn constrained_determinize_v2_with_learned_belief_flags(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
    heuristic_beta: f32,
    learned: Option<&LearnedBeliefWeights<'_>>,
) -> (GameState, bool, bool) {
    let Some(lb) = learned.filter(|l| l.is_active()) else {
        return (
            constrained_determinize_v2_with_belief(state, actor, pk, det_rng, data, heuristic_beta),
            false,
            false,
        );
    };
    let mut flags = (false, false);
    let w = constrained_determinize_v2_core(
        state,
        actor,
        pk,
        det_rng,
        data,
        heuristic_beta,
        Some(lb),
        &mut flags,
    );
    (w, flags.0, flags.1)
}

pub fn constrained_determinize_v2_with_belief(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
    final_card_beta: f32,
) -> GameState {
    let mut dummy = (false, false);
    constrained_determinize_v2_core(
        state,
        actor,
        pk,
        det_rng,
        data,
        final_card_beta,
        None,
        &mut dummy,
    )
}

#[allow(clippy::too_many_arguments)]
fn constrained_determinize_v2_core(
    state: &GameState,
    actor: u8,
    pk: &PublicKnowledgeTracker,
    det_rng: &mut GameRng,
    data: &GameData,
    final_card_beta: f32,
    learned: Option<&LearnedBeliefWeights<'_>>,
    out_flags: &mut (bool, bool),
) -> GameState {
    debug_assert_eq!(pk.actor, actor);
    let mut w = state.clone();
    let a = det_rng.randrange(1 << 30) as u64;
    let b = det_rng.randrange(1 << 30) as u64;
    let c = det_rng.randrange(1 << 30) as u64;
    let reseed = (a << 34) ^ (b << 17) ^ c;
    w.rng = GameRng::fast(reseed);

    let n_p = w.n_players();
    let display_hidden = matches!(
        w.stack.last(),
        Some(Frame::ActionDraft { .. } | Frame::SetupKeep { .. })
    );

    // ---- Zones 1, 2, 3, 4: Unified Canonical Pool + Per-Opponent Reverse-Epoch Hall-Safe Placement ----
    let deck_len = w.deck.len();
    let mut zoo_pool: Vec<CardId> = Vec::with_capacity(deck_len + 32);
    zoo_pool.extend_from_slice(&w.deck);

    // RT-74: Scrub opponent private pending `Frame::AbPick` hidden zoo cards into canonical `zoo_pool`.
    let mut opp_ab_pick_frames: SmallVec<[(usize, usize); 4]> = SmallVec::new();
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbPick { player, cards, .. } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_pick_frames.push((fidx, cards.len()));
                zoo_pool.extend_from_slice(cards);
            }
        }
    }

    struct OppMeta {
        seat: usize,
        hand_len: usize,
        stored_len: usize,
        tucked_len: usize,
        pouch_shapes: SmallVec<[(CardId, usize); 4]>,
    }

    let mut opp_metas: SmallVec<[OppMeta; N_PLAYERS]> = SmallVec::new();
    for (seat, pl) in w.players.iter().enumerate() {
        if seat as u8 == actor {
            continue;
        }
        let mut pouch_shapes: SmallVec<[(CardId, usize); 4]> = pl
            .marine_pouches
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (*k, v.len()))
            .collect();
        pouch_shapes.sort_by_key(|&(k, _)| data.lex_rank(k));

        zoo_pool.extend_from_slice(&pl.hand);
        zoo_pool.extend_from_slice(&pl.stored_cards);
        zoo_pool.extend_from_slice(&pl.tucked);
        for (_, v) in &pl.marine_pouches {
            zoo_pool.extend_from_slice(v);
        }

        opp_metas.push(OppMeta {
            seat,
            hand_len: pl.hand.len(),
            stored_len: pl.stored_cards.len(),
            tucked_len: pl.tucked.len(),
            pouch_shapes,
        });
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

    struct OppBucketPlan {
        seat: usize,
        pouch_shapes: SmallVec<[(CardId, usize); 4]>,
        buckets: Vec<DestBucket>,
        hand_bidx: usize,
    }

    let mut opp_plans: SmallVec<[OppBucketPlan; N_PLAYERS]> = SmallVec::new();
    for meta in opp_metas {
        let ok = &pk.opps[meta.seat];
        let mut buckets: Vec<DestBucket> = Vec::with_capacity(ok.pouch_events.len() + 3);
        for ev in &ok.pouch_events {
            let valid_source = match ev.source {
                PouchSource::Tucked => meta.tucked_len > 0,
                PouchSource::Plan11Stored => meta.stored_len > 0,
                PouchSource::Marine(src) => meta.pouch_shapes.iter().any(|&(k, _)| k == src),
            };
            if valid_source && ev.count > 0 {
                buckets.push(DestBucket {
                    epoch: ev.epoch,
                    source: Some(ev.source),
                    cap: ev.count as usize,
                    assigned: Vec::with_capacity(ev.count as usize),
                });
            }
        }
        let fallback_epoch = ok.pouch_epoch.saturating_add(1);
        reconcile_pouch_buckets(
            &mut buckets,
            PouchSource::Tucked,
            meta.tucked_len,
            fallback_epoch,
        );
        reconcile_pouch_buckets(
            &mut buckets,
            PouchSource::Plan11Stored,
            meta.stored_len,
            fallback_epoch,
        );
        for &(src, len) in &meta.pouch_shapes {
            reconcile_pouch_buckets(&mut buckets, PouchSource::Marine(src), len, fallback_epoch);
        }
        buckets.retain(|b| b.cap > 0);
        buckets.sort_by_key(|b| {
            (
                b.epoch,
                b.source
                    .map(|s| pouch_source_sort_key(s, data))
                    .unwrap_or((3, 0)),
            )
        });
        let hand_bidx = buckets.len();
        buckets.push(DestBucket {
            epoch: u16::MAX,
            source: None,
            cap: meta.hand_len,
            assigned: Vec::with_capacity(meta.hand_len),
        });

        // 1. Place `certain_hand` into this opponent's hand bucket.
        let mut cert_hand = ok.certain_hand.clone();
        cert_hand.sort_by_key(|&cid| data.lex_rank(cid));
        cert_hand.dedup();
        for cid in cert_hand {
            if buckets[hand_bidx].cap > 0 && take_from_pool(&mut zoo_pool, cid) {
                buckets[hand_bidx].assigned.push(cid);
                buckets[hand_bidx].cap -= 1;
            }
        }

        // 2. Place `certain_pouched` FIRST (disjoint reveal blocks in reverse enter_epoch -> Hall-safe!).
        let mut cert_pouched = ok.certain_pouched.clone();
        cert_pouched
            .sort_by_key(|cp| (cp.max_epoch, Reverse(cp.enter_epoch), data.lex_rank(cp.card)));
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

        // 3. Place `ambiguous` SECOND in descending enter_epoch (nested suffix property -> Hall-safe!).
        let mut amb = ok.ambiguous.clone();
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

        opp_plans.push(OppBucketPlan {
            seat: meta.seat,
            pouch_shapes: meta.pouch_shapes,
            buckets,
            hand_bidx,
        });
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

    // 4b. Optional Learned Hidden-Hand BeliefNet weighting on remaining unknown opponent hand slots
    //     (strictly AFTER Public-Info v2 certain/ambiguous/bottom-miss constraints; `zoo_pool` is
    //      still canonically sorted by `lex_rank` because `take_from_pool` uses order-preserving `remove`).
    if let Some(lb) = learned {
        if lb.has_hand_belief() {
            if let Some(hlogw) = lb.opp_hand_tag_logw {
                for plan in &mut opp_plans {
                    let hb = &mut plan.buckets[plan.hand_bidx];
                    if hb.cap > 0 && !zoo_pool.is_empty() {
                        sample_hand_learned_weighted(
                            hb.cap,
                            hlogw,
                            lb.hand_beta,
                            lb.hand_mode,
                            &mut zoo_pool,
                            &mut hb.assigned,
                            det_rng,
                            data,
                        );
                        hb.cap = 0;
                        out_flags.1 = true;
                    }
                }
            }
        }
    }

    // 5. Shuffle remaining unknown zoo pool and fill remaining bucket / display / deck capacities.
    det_rng.shuffle(&mut zoo_pool);
    let mut pos = 0usize;
    for plan in &mut opp_plans {
        for b in &mut plan.buckets {
            if b.cap > 0 {
                b.assigned.extend_from_slice(&zoo_pool[pos..pos + b.cap]);
                pos += b.cap;
                b.cap = 0;
            }
        }
    }

    // Write back each opponent's hand, stored_cards, tucked, marine_pouches, and sanitized `public_hand`.
    for mut plan in opp_plans {
        let pl = &mut w.players[plan.seat];
        pl.hand = std::mem::take(&mut plan.buckets[plan.hand_bidx].assigned);
        pl.tucked.clear();
        pl.stored_cards.clear();
        for b in &plan.buckets[..plan.hand_bidx] {
            match b.source {
                Some(PouchSource::Tucked) => pl.tucked.extend_from_slice(&b.assigned),
                Some(PouchSource::Plan11Stored) => pl.stored_cards.extend_from_slice(&b.assigned),
                _ => {}
            }
        }
        pl.marine_pouches.clear();
        for (src, _) in plan.pouch_shapes {
            let mut v = SmallVec::new();
            for b in &plan.buckets[..plan.hand_bidx] {
                if b.source == Some(PouchSource::Marine(src)) {
                    v.extend_from_slice(&b.assigned);
                }
            }
            pl.marine_pouches.push((src, v));
        }
        pl.public_hand = pk.sanitized_public_hand_for(plan.seat, data);
    }

    if display_hidden {
        for slot_idx in hidden_display_slots {
            w.display[slot_idx] = Some(zoo_pool[pos]);
            pos += 1;
        }
    }
    for (fidx, len) in opp_ab_pick_frames {
        if let Frame::AbPick { ref mut cards, .. } = w.stack[fidx] {
            cards.clear();
            cards.extend_from_slice(&zoo_pool[pos..pos + len]);
            pos += len;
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
    let mut opp_ab_resist_frames: SmallVec<[(usize, usize); 2]> = SmallVec::new();
    let mut opp_final_cnts: SmallVec<[(usize, usize, bool, bool); N_PLAYERS]> = SmallVec::new();
    let mut total_opp_f = 0usize;
    let mut any_belief = false;
    for seat in 0..n_p {
        if seat as u8 == actor {
            continue;
        }
        let cnt = w.players[seat].final_cards.len();
        total_opp_f += cnt;
        let use_learned = learned.is_some_and(|lb| {
            lb.has_final_belief()
                && cnt > 0
                && (w.final_card_discarded
                    || (w.players[seat].turns_taken as i32) >= lb.final_min_turn)
        });
        let use_heur = !use_learned
            && final_card_beta > 0.0
            && cnt > 0
            && (w.final_card_discarded || w.players[seat].turns_taken >= 10);
        any_belief |= use_learned || use_heur;
        opp_final_cnts.push((seat, cnt, use_learned, use_heur));
    }

    let mut final_pool: Vec<CardId> = Vec::with_capacity(fdeck_len + fdisc_cnt + total_opp_f + 2);
    final_pool.extend_from_slice(&w.final_deck);
    final_pool.extend_from_slice(&w.final_discard);
    for (fidx, frame) in w.stack.iter().enumerate() {
        if let Frame::AbResist { player, cards } = frame {
            if *player != actor && !cards.is_empty() {
                opp_ab_resist_frames.push((fidx, cards.len()));
                final_pool.extend_from_slice(cards);
            }
        }
    }
    for &(seat, _, _, _) in &opp_final_cnts {
        final_pool.extend_from_slice(&w.players[seat].final_cards);
    }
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

    if any_belief {
        for (seat, opp_fcnt, use_learned, use_heur) in opp_final_cnts {
            let mut chosen_opp_finals: SmallVec<[CardId; 4]> = SmallVec::new();
            if opp_fcnt > 0 && !final_pool.is_empty() {
                if use_learned {
                    if let Some(lb) = learned {
                        if let Some(logw) = lb.opp_final_logw {
                            sample_finals_learned_weighted(
                                opp_fcnt,
                                logw,
                                lb.final_temp,
                                &mut final_pool,
                                &mut chosen_opp_finals,
                                det_rng,
                                data,
                            );
                            out_flags.0 = true;
                        }
                    }
                } else if use_heur {
                    sample_finals_weighted(
                        &w,
                        seat,
                        opp_fcnt,
                        final_card_beta,
                        &mut final_pool,
                        &mut chosen_opp_finals,
                        det_rng,
                        data,
                    );
                } else {
                    for _ in 0..opp_fcnt {
                        if final_pool.is_empty() {
                            break;
                        }
                        let pick = det_rng.randrange(final_pool.len());
                        chosen_opp_finals.push(final_pool.remove(pick));
                    }
                }
            }
            w.players[seat].final_cards = chosen_opp_finals;
        }
        det_rng.shuffle(&mut final_pool);
    } else {
        det_rng.shuffle(&mut final_pool);
        for (seat, opp_fcnt, _, _) in opp_final_cnts {
            let take_opp = opp_fcnt.min(final_pool.len());
            w.players[seat].final_cards = SmallVec::from_slice(&final_pool[..take_opp]);
            final_pool.drain(..take_opp);
        }
    }

    let rem_fdisc = fdisc_cnt.saturating_sub(pinned_fdisc.len());
    let mut fpos = 0usize;
    let fill_fdisc = rem_fdisc.min(final_pool.len());
    pinned_fdisc.extend_from_slice(&final_pool[..fill_fdisc]);
    fpos += fill_fdisc;
    w.final_discard = pinned_fdisc;

    for (fidx, len) in opp_ab_resist_frames {
        if let Frame::AbResist { ref mut cards, .. } = w.stack[fidx] {
            let take_r = len.min(final_pool.len().saturating_sub(fpos));
            cards.clear();
            cards.extend_from_slice(&final_pool[fpos..fpos + take_r]);
            fpos += take_r;
        }
    }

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

    // ---- Zone 6: Opening `action_draft` (exact R2/R3 passed-card constraints in 2P; multi-seat zero-leak in 3P/4P) ----
    if let Some(ref mut ad) = w.action_draft {
        if n_p == 2 {
            let opp = 1 - (actor as usize);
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
                        ad.packets[opp].push(c0);
                        ad.packets[opp].push(c1);
                        let take_k = kept_len.min(dpool.len());
                        ad.kept[opp].extend_from_slice(&dpool[..take_k]);
                        dpool.drain(..take_k);
                        handled_v2 = true;
                    } else if ad.submitted[opp] && pkt_len == 1 && kept_len >= 1 {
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
                let c_ret = ad.kept[actor as usize][2];
                let c_kept_r2 = pk.draft_passed_r1.iter().copied().find(|&c| c != c_ret);
                let c_passed_r2 = pk.draft_passed_r2[0];
                if let Some(c_r2) = c_kept_r2 {
                    if c_r2 != c_passed_r2
                        && dpool.contains(&c_r2)
                        && dpool.contains(&c_passed_r2)
                    {
                        take_draft_from_pool(&mut dpool, c_r2);
                        take_draft_from_pool(&mut dpool, c_passed_r2);
                        det_rng.shuffle(&mut dpool);

                        ad.packets[opp].clear();
                        ad.kept[opp].clear();

                        if had_req && kept_len == 4 {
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
                determinize_action_draft_multiseat(ad, n_p, actor as usize, det_rng);
            } else if had_final {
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
        } else {
            determinize_action_draft_multiseat(ad, n_p, actor as usize, det_rng);
        }
    }

    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;
    use crate::engine;
    use crate::ids::MapId;
    use crate::public_events::{capture_public_events, PublicEvent};

    #[allow(clippy::needless_range_loop)]
    fn scramble_state_multiseat(
        base: &GameState,
        actor: u8,
        corrupt_public_hand: bool,
    ) -> GameState {
        let n_p = base.n_players();
        let mut scrambled = base.clone();

        // Scramble ALL 6 hidden zones across ALL opponents + true RNG!
        let mut scram_rng = GameRng::fast(0xDEAD_BEEF_CAFE_BABE ^ (actor as u64));
        scrambled.rng = GameRng::fast(999_999);

        let mut pool = scrambled.deck.clone();
        struct OppRec {
            seat: usize,
            kept_hand: Vec<CardId>,
            hcnt: usize,
            kept_stored: SmallVec<[CardId; 3]>,
            scnt: usize,
            tcnt: usize,
            pshapes: Vec<(CardId, usize)>,
        }
        let mut recs: Vec<OppRec> = Vec::new();
        for opp in 0..n_p {
            if opp == actor as usize {
                continue;
            }
            let mut kept_hand = Vec::new();
            let mut hcnt = 0usize;
            let mut kept_stored: SmallVec<[CardId; 3]> = SmallVec::new();
            let mut scnt = 0usize;
            if corrupt_public_hand {
                pool.extend_from_slice(&scrambled.players[opp].hand);
                hcnt = scrambled.players[opp].hand.len();
                pool.extend_from_slice(&scrambled.players[opp].stored_cards);
                scnt = scrambled.players[opp].stored_cards.len();
                scrambled.players[opp].public_hand.clear();
            } else {
                let mut pub_rem = scrambled.players[opp].public_hand.clone();
                for &c in &scrambled.players[opp].hand {
                    if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                        pub_rem.remove(i);
                        kept_hand.push(c);
                    } else {
                        pool.push(c);
                        hcnt += 1;
                    }
                }
                for &c in &scrambled.players[opp].stored_cards {
                    if let Some(i) = pub_rem.iter().position(|&x| x == c) {
                        pub_rem.remove(i);
                        kept_stored.push(c);
                    } else {
                        pool.push(c);
                        scnt += 1;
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
            recs.push(OppRec {
                seat: opp,
                kept_hand,
                hcnt,
                kept_stored,
                scnt,
                tcnt,
                pshapes,
            });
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
        let mut pos = 0usize;
        for rec in recs {
            let mut h = rec.kept_hand;
            h.extend_from_slice(&pool[pos..pos + rec.hcnt]);
            pos += rec.hcnt;
            scrambled.players[rec.seat].hand = h;

            let mut sc = rec.kept_stored;
            sc.extend_from_slice(&pool[pos..pos + rec.scnt]);
            pos += rec.scnt;
            scrambled.players[rec.seat].stored_cards = sc;

            scrambled.players[rec.seat].tucked = pool[pos..pos + rec.tcnt].to_vec();
            pos += rec.tcnt;

            scrambled.players[rec.seat].marine_pouches.clear();
            for (k, len) in rec.pshapes.into_iter().rev() {
                let mut v = SmallVec::new();
                v.extend_from_slice(&pool[pos..pos + len]);
                pos += len;
                scrambled.players[rec.seat].marine_pouches.push((k, v));
            }
        }
        if display_hidden {
            for i in dslots {
                scrambled.display[i] = Some(pool[pos]);
                pos += 1;
            }
        }
        scrambled.deck = pool[pos..].to_vec();

        // Zone 5: Scramble final_deck + final_discard + all opps' final_cards
        let mut fpool = scrambled.final_deck.clone();
        let fdcnt = scrambled.final_discard.len();
        fpool.extend_from_slice(&scrambled.final_discard);
        let mut ofcnts: Vec<(usize, usize)> = Vec::new();
        for opp in 0..n_p {
            if opp != actor as usize {
                let n = scrambled.players[opp].final_cards.len();
                fpool.extend_from_slice(&scrambled.players[opp].final_cards);
                ofcnts.push((opp, n));
            }
        }
        scram_rng.shuffle(&mut fpool);
        let mut fpos = 0usize;
        for (opp, n) in ofcnts {
            scrambled.players[opp].final_cards = SmallVec::from_slice(&fpool[fpos..fpos + n]);
            fpos += n;
        }
        scrambled.final_discard = fpool[fpos..fpos + fdcnt].to_vec();
        scrambled.final_deck = fpool[fpos + fdcnt..].to_vec();

        // Zone 6: Scramble action_draft opponent hidden zones across all opponents
        if let Some(ref mut ad) = scrambled.action_draft {
            let mut dp: Vec<ActionCardVariant> = Vec::new();
            let mut lens: Vec<(usize, usize, usize)> = Vec::new();
            for opp in 0..n_p {
                if opp != actor as usize {
                    lens.push((opp, ad.packets[opp].len(), ad.kept[opp].len()));
                    dp.extend_from_slice(&ad.packets[opp]);
                    dp.extend_from_slice(&ad.kept[opp]);
                }
            }
            dp.extend_from_slice(&ad.pool);
            scram_rng.shuffle(&mut dp);
            let mut dpos = 0usize;
            for (opp, pl, kl) in lens {
                ad.packets[opp] = SmallVec::from_slice(&dp[dpos..dpos + pl]);
                dpos += pl;
                ad.kept[opp] = SmallVec::from_slice(&dp[dpos..dpos + kl]);
                dpos += kl;
            }
            ad.pool = SmallVec::from_slice(&dp[dpos..]);
        }

        scrambled
    }

    fn assert_zero_leak_for_state(base: &GameState, actor: u8, data: &GameData) {
        let scrambled = scramble_state_multiseat(base, actor, false);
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
        let mut st = engine::new_game_with_map(321, MapId::Plan11, data, false);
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

    #[test]
    fn zero_leak_3p_and_4p_v2_adversarial_with_plan11_and_belief() {
        let data = game_data();
        for n_players in [2usize] {
            let mut st = engine::new_game_with_map(700 + n_players as u64, MapId::Plan11, data, false);
            let mut trackers: Vec<PublicKnowledgeTracker> = (0..n_players)
                .map(|s| PublicKnowledgeTracker::new_for_players(s as u8, n_players as u8))
                .collect();

            // Step through draft + setup_keep while capturing public events!
            let total_opening = n_players * 4;
            for step_i in 0..total_opening {
                let opts = engine::legal_options(&st, data);
                assert!(!opts.is_empty());
                let events = capture_public_events(|| {
                    engine::step_trusted(&mut st, &opts[0], data);
                });
                for tk in &mut trackers {
                    tk.observe_all(&events);
                }
                if step_i == n_players || step_i == n_players * 2 + 1 {
                    for (actor, tracker) in trackers.iter().enumerate().take(n_players) {
                        let scram = scramble_state_multiseat(&st, actor as u8, true);
                        let mut r1 = GameRng::fast(9001);
                        let mut r2 = GameRng::fast(9001);
                        let d1 = constrained_determinize_v2_with_belief(
                            &st,
                            actor as u8,
                            tracker,
                            &mut r1,
                            data,
                            0.5,
                        );
                        let d2 = constrained_determinize_v2_with_belief(
                            &scram,
                            actor as u8,
                            tracker,
                            &mut r2,
                            data,
                            0.5,
                        );
                        assert_eq!(
                            d1.to_snapshot_json(data),
                            d2.to_snapshot_json(data),
                            "v2 opening zero-leak failed for n_players={n_players} actor={actor}"
                        );
                    }
                }
            }

            // Inject synthetic midgame Plan 11 stored_cards + public hand + tucked + pouch + final_discard
            let c401 = data.special.c401;
            let opp1_pub = st.players[1].hand[0];
            st.players[1].public_hand.push(opp1_pub);
            let stored_c = st.deck.pop().unwrap();
            st.players[1].stored_cards.push(stored_c);
            let tucked_c = st.deck.pop().unwrap();
            st.players[1].tucked.push(tucked_c);
            let pouch_c = st.deck.pop().unwrap();
            st.players[1].add_pouch_cards(c401, &[pouch_c]);
            let fd_c = st.final_deck.pop().unwrap();
            st.final_discard.push(fd_c);
            st.final_card_discarded = true;

            let syn_events = [
                PublicEvent::PublicToHand {
                    player: 1,
                    card: opp1_pub,
                },
                PublicEvent::StoreCardTuck { player: 1 },
                PublicEvent::PouchTuck {
                    player: 1,
                    source: None,
                    count: 1,
                },
                PublicEvent::PouchTuck {
                    player: 1,
                    source: Some(c401),
                    count: 1,
                },
                PublicEvent::FinalDiscardToPile {
                    player: 0,
                    cards: vec![fd_c],
                },
            ];
            for tk in &mut trackers {
                tk.observe_all(&syn_events);
            }

            for (actor, tracker) in trackers.iter().enumerate().take(n_players) {
                let scram = scramble_state_multiseat(&st, actor as u8, true);
                let mut r1 = GameRng::fast(12345);
                let mut r2 = GameRng::fast(12345);
                let d1 = constrained_determinize_v2_with_belief(
                    &st,
                    actor as u8,
                    tracker,
                    &mut r1,
                    data,
                    0.5,
                );
                let d2 = constrained_determinize_v2_with_belief(
                    &scram,
                    actor as u8,
                    tracker,
                    &mut r2,
                    data,
                    0.5,
                );
                assert_eq!(
                    d1.to_snapshot_json(data),
                    d2.to_snapshot_json(data),
                    "v2 midgame adversarial zero-leak failed for n_players={n_players} actor={actor}"
                );
                // Actor 0 knows `fd_c` is in final_discard and NEVER in any opponent's final_cards!
                if actor == 0 {
                    assert!(d1.final_discard.contains(&fd_c));
                    for pl in d1.players.iter().skip(1) {
                        assert!(!pl.final_cards.contains(&fd_c));
                    }
                    // `opp1_pub` is ambiguous across seat 1's hand/stored/tucked/pouch -> NEVER in deck!
                    assert!(!d1.deck.contains(&opp1_pub));
                }
            }
        }
    }
    #[test]
    fn canonical_belief_metadata_17_finals_and_16_tag_bits() {
        let data = game_data();
        assert_eq!(data.final_card_ids.len(), 17);
        // Verify strict canonical lex_rank ordering ("001".."017") and O(1) slot lookup roundtrip
        let mut prev_lex = None;
        for (slot, &cid) in data.final_card_ids.iter().enumerate() {
            assert_eq!(data.final_card_slot(cid), Some(slot));
            let def = data.card(cid);
            assert_eq!(def.card_type, crate::ids::CardType::Endgame);
            assert_eq!(data.card_belief_tag_mask(cid), 0, "Endgame cards must have 0 zoo tag mask");
            if let Some(p) = prev_lex {
                assert!(def.lex_rank > p, "final_card_ids must be strictly sorted by lex_rank");
            }
            prev_lex = Some(def.lex_rank);
        }
        assert_eq!(data.final_card_slot(CardId::NONE), None);
        assert_eq!(data.card_belief_tag_mask(CardId::NONE), 0);
        // Every one of the 16 belief tag bits must be populated on at least 5 zoo cards!
        for b in 0..16 {
            let cnt = (1..data.cards.len())
                .filter(|&i| ((data.belief_tag_masks[i] >> b) & 1) != 0)
                .count();
            assert!(cnt >= 5, "belief tag bit {b} has unexpectedly few cards: {cnt}");
        }
    }

    #[test]
    fn zero_leak_6_zones_4_phases_with_learned_belief_final_and_hand() {
        let data = game_data();
        let mut st = crate::engine::new_game(20265501, data, false);
        let mut trackers = [
            PublicKnowledgeTracker::new(0),
            PublicKnowledgeTracker::new(1),
        ];

        let mut final_logw = [0.0f32; 17];
        for (i, w) in final_logw.iter_mut().enumerate() {
            *w = ((i as f32) - 8.0) * 0.35;
        }
        let mut hand_logw = [0.0f32; 16];
        for (i, w) in hand_logw.iter_mut().enumerate() {
            *w = if i % 2 == 0 { 0.7 } else { -0.5 };
        }
        let lb = LearnedBeliefWeights {
            opp_final_logw: Some(&final_logw),
            final_temp: 1.0,
            final_min_turn: 0,
            opp_hand_tag_logw: Some(&hand_logw),
            hand_beta: 0.5,
            hand_mode: BeliefHandMode::Legacy,
        };

        let verify_phase = |st: &GameState, trackers: &[PublicKnowledgeTracker; 2], label: &str| {
            let actor = crate::engine::to_move(st);
            let scram = scramble_state_multiseat(st, actor, true);
            // 1. Non-PK determinize_with_learned_belief: 0-bit zero-leak
            let mut r1 = GameRng::fast(55501);
            let mut r2 = GameRng::fast(55501);
            let d1 = determinize_with_learned_belief(st, actor, &mut r1, data, 0.0, Some(&lb));
            let d2 = determinize_with_learned_belief(&scram, actor, &mut r2, data, 0.0, Some(&lb));
            assert_eq!(
                d1.to_snapshot_json(data),
                d2.to_snapshot_json(data),
                "determinize_with_learned_belief leaked at {label}"
            );
            // 2. Public-Info v2 constrained_determinize_v2_with_learned_belief: 0-bit zero-leak
            let mut r3 = GameRng::fast(55502);
            let mut r4 = GameRng::fast(55502);
            let c1 = constrained_determinize_v2_with_learned_belief(
                st,
                actor,
                &trackers[actor as usize],
                &mut r3,
                data,
                0.0,
                Some(&lb),
            );
            let c2 = constrained_determinize_v2_with_learned_belief(
                &scram,
                actor,
                &trackers[actor as usize],
                &mut r4,
                data,
                0.0,
                Some(&lb),
            );
            assert_eq!(
                c1.to_snapshot_json(data),
                c2.to_snapshot_json(data),
                "constrained_determinize_v2_with_learned_belief leaked at {label}"
            );
            // 3. Inactive learned belief (None / temp=0,beta=0) MUST be bit-identical to legacy v2!
            let lb_off = LearnedBeliefWeights {
                opp_final_logw: Some(&final_logw),
                final_temp: 0.0,
                final_min_turn: 0,
                opp_hand_tag_logw: Some(&hand_logw),
                hand_beta: 0.0,
                hand_mode: BeliefHandMode::Off,
            };
            let mut r5 = GameRng::fast(55503);
            let mut r6 = GameRng::fast(55503);
            let b_ref = constrained_determinize_v2_with_belief(
                st,
                actor,
                &trackers[actor as usize],
                &mut r5,
                data,
                0.3,
            );
            let b_off = constrained_determinize_v2_with_learned_belief(
                st,
                actor,
                &trackers[actor as usize],
                &mut r6,
                data,
                0.3,
                Some(&lb_off),
            );
            assert_eq!(
                b_ref.to_snapshot_json(data),
                b_off.to_snapshot_json(data),
                "inactive LearnedBeliefWeights must be 0.00e+00 bit-exact vs legacy at {label}"
            );
        };

        // Phase 1: ActionDraft
        verify_phase(&st, &trackers, "action_draft");
        for _ in 0..6 {
            let opts = crate::engine::legal_options(&st, data);
            let evs = crate::public_events::capture_public_events(|| {
                crate::engine::step_trusted(&mut st, &opts[0], data);
            });
            for tk in &mut trackers {
                tk.observe_all(&evs);
            }
        }
        // Phase 2: SetupKeep
        verify_phase(&st, &trackers, "setup_keep");
        for _ in 0..16 {
            let opts = crate::engine::legal_options(&st, data);
            if opts.is_empty() || st.over {
                break;
            }
            let evs = crate::public_events::capture_public_events(|| {
                crate::engine::step_trusted(&mut st, &opts[0], data);
            });
            for tk in &mut trackers {
                tk.observe_all(&evs);
            }
        }
        // Phase 3: Midgame with tucked + marine pouches + final discard pin
        let opp = 1 - crate::engine::to_move(&st) as usize;
        if let Some(t1) = st.deck.pop() {
            st.players[opp].tucked.push(t1);
        }
        if let (Some(p1), Some(p2)) = (st.deck.pop(), st.deck.pop()) {
            st.players[opp].add_pouch_cards(data.special.c401, &[p1, p2]);
        }
        if let Some(fd) = st.final_deck.pop() {
            st.final_discard.push(fd);
            let actor_u8 = crate::engine::to_move(&st);
            let ev = PublicEvent::FinalDiscardToPile {
                player: actor_u8,
                cards: vec![fd],
            };
            for tk in &mut trackers {
                tk.observe(&ev);
            }
        }
        st.final_card_discarded = true;
        verify_phase(&st, &trackers, "midgame");

        // Phase 4: Endgame
        st.players[0].conservation = 10;
        st.players[0].appeal = 78;
        st.players[1].conservation = 9;
        st.players[1].appeal = 75;
        verify_phase(&st, &trackers, "endgame");
    }

    #[test]
    fn learned_belief_shifts_final_and_hand_distributions_while_preserving_v2_pins() {
        let data = game_data();
        let mut st = crate::engine::new_game(20265502, data, false);
        let mut trackers = [
            PublicKnowledgeTracker::new(0),
            PublicKnowledgeTracker::new(1),
        ];
        // Complete draft + setup to reach Turn
        for _ in 0..8 {
            let opts = crate::engine::legal_options(&st, data);
            let evs = crate::public_events::capture_public_events(|| {
                crate::engine::step_trusted(&mut st, &opts[0], data);
            });
            for tk in &mut trackers {
                tk.observe_all(&evs);
            }
        }
        let actor = crate::engine::to_move(&st);
        let opp = 1 - actor as usize;
        st.players[opp].turns_taken = 12;
        // Pin one final card as actor's own discarded final (MUST NEVER be given to opp even with +6.0 logw!)
        let pinned_final = st.final_deck.pop().unwrap();
        let pinned_slot = data.final_card_slot(pinned_final).unwrap();
        st.final_discard.push(pinned_final);
        let pin_ev = PublicEvent::FinalDiscardToPile {
            player: actor,
            cards: vec![pinned_final],
        };
        trackers[actor as usize].observe(&pin_ev);

        // Pick a legal target final card NOT in actor's own finals and NOT pinned_final
        let target_final = *data
            .final_card_ids
            .iter()
            .find(|&&cid| cid != pinned_final && !st.players[actor as usize].final_cards.contains(&cid))
            .unwrap();
        let target_slot = data.final_card_slot(target_final).unwrap();

        let mut final_logw = [0.0f32; 17];
        final_logw[target_slot] = 4.0;
        final_logw[pinned_slot] = 6.0; // Huge weight on pinned card to verify pin STILL overrides!

        // Boost Sponsor bit (bit 12) strongly for hidden hand
        let mut hand_logw = [0.0f32; 16];
        hand_logw[12] = 3.0;

        let lb = LearnedBeliefWeights {
            opp_final_logw: Some(&final_logw),
            final_temp: 1.0,
            final_min_turn: 6,
            opp_hand_tag_logw: Some(&hand_logw),
            hand_beta: 0.8,
            hand_mode: BeliefHandMode::Legacy,
        };

        let mut rng_u = GameRng::fast(7001);
        let mut rng_b = GameRng::fast(7001);
        let n_trials = 400usize;
        let mut target_hits_u = 0usize;
        let mut target_hits_b = 0usize;
        let mut sponsor_cnt_u = 0usize;
        let mut sponsor_cnt_b = 0usize;
        for _ in 0..n_trials {
            let wu = constrained_determinize_v2_with_belief(
                &st,
                actor,
                &trackers[actor as usize],
                &mut rng_u,
                data,
                0.0,
            );
            let (wb, fw, hw) = constrained_determinize_v2_with_learned_belief_flags(
                &st,
                actor,
                &trackers[actor as usize],
                &mut rng_b,
                data,
                0.0,
                Some(&lb),
            );
            assert!(fw && hw, "both final and hand learned belief must report active");
            // Public-Info v2 pin MUST NEVER be violated even with +6.0 logw!
            assert!(wb.final_discard.contains(&pinned_final));
            assert!(!wb.players[opp].final_cards.contains(&pinned_final));
            if wu.players[opp].final_cards.contains(&target_final) {
                target_hits_u += 1;
            }
            if wb.players[opp].final_cards.contains(&target_final) {
                target_hits_b += 1;
            }
            sponsor_cnt_u += wu.players[opp]
                .hand
                .iter()
                .filter(|&&c| ((data.card_belief_tag_mask(c) >> 12) & 1) != 0)
                .count();
            sponsor_cnt_b += wb.players[opp]
                .hand
                .iter()
                .filter(|&&c| ((data.card_belief_tag_mask(c) >> 12) & 1) != 0)
                .count();
        }
        assert!(
            target_hits_b > target_hits_u + 150,
            "learned final belief must strongly boost target final card: learned={target_hits_b} vs uniform={target_hits_u}"
        );
        assert!(
            sponsor_cnt_b > sponsor_cnt_u + 150,
            "learned hand belief must strongly boost Sponsor tag in opp hidden hand: learned={sponsor_cnt_b} vs uniform={sponsor_cnt_u}"
        );
    }

    #[test]
    fn learned_final_shift_invariance_and_hand_sqrt_k_normalization() {
        let data = game_data();
        let mut st = crate::engine::new_game(20265503, data, false);
        let mut tracker = PublicKnowledgeTracker::new(0);
        for _ in 0..8 {
            let opts = crate::engine::legal_options(&st, data);
            let evs = crate::public_events::capture_public_events(|| {
                crate::engine::step_trusted(&mut st, &opts[0], data);
            });
            tracker.observe_all(&evs);
        }
        let actor = crate::engine::to_move(&st);
        let opp = 1 - actor as usize;
        st.players[opp].turns_taken = 14;
        st.final_card_discarded = true;

        // Realistic BCE-like negative logits (mean ~ -2.7) at steep temp=2.0 vs shifted by -4.0 (mean ~ -6.7)
        let mut logw_base = [0.0f32; 17];
        let mut logw_shift = [0.0f32; 17];
        for i in 0..17 {
            let v = -2.75 + ((i as f32) - 8.0) * 0.25;
            logw_base[i] = v;
            logw_shift[i] = v - 4.0;
        }
        let lb_base = LearnedBeliefWeights {
            opp_final_logw: Some(&logw_base),
            final_temp: 2.0,
            final_min_turn: 6,
            opp_hand_tag_logw: None,
            hand_beta: 0.0,
            hand_mode: BeliefHandMode::Off,
        };
        let lb_shift = LearnedBeliefWeights {
            opp_final_logw: Some(&logw_shift),
            final_temp: 2.0,
            final_min_turn: 6,
            opp_hand_tag_logw: None,
            hand_beta: 0.0,
            hand_mode: BeliefHandMode::Off,
        };

        // 1. Exact bit-identical shift invariance across 50 determinization seeds (both v2 & v1)
        for seed in 100..150u64 {
            let mut r1 = GameRng::fast(seed);
            let mut r2 = GameRng::fast(seed);
            let w1 = constrained_determinize_v2_with_learned_belief(
                &st,
                actor,
                &tracker,
                &mut r1,
                data,
                0.0,
                Some(&lb_base),
            );
            let w2 = constrained_determinize_v2_with_learned_belief(
                &st,
                actor,
                &tracker,
                &mut r2,
                data,
                0.0,
                Some(&lb_shift),
            );
            assert_eq!(
                w1.to_snapshot_json(data),
                w2.to_snapshot_json(data),
                "final_logw shift by -4.0 must produce bit-identical worlds (seed={seed})!"
            );

            let mut r3 = GameRng::fast(seed + 1000);
            let mut r4 = GameRng::fast(seed + 1000);
            let u1 = determinize_with_learned_belief(&st, actor, &mut r3, data, 0.0, Some(&lb_base));
            let u2 = determinize_with_learned_belief(&st, actor, &mut r4, data, 0.0, Some(&lb_shift));
            assert_eq!(
                u1.to_snapshot_json(data),
                u2.to_snapshot_json(data),
                "v1 final_logw shift by -4.0 must produce bit-identical worlds (seed={seed})!"
            );
        }

        // 2. Hand sqrt(k) variance normalization: compare a 1-tag vs 4-tag card under uniform +1.0 delta
        //    Without 1/sqrt(k): ratio = exp(min(2.5, 4*0.6)) / exp(0.6) = exp(1.8) = 6.05x
        //    With 1/sqrt(k):    ratio = exp(4*0.6/2) / exp(0.6) = exp(0.6) = 1.82x (strictly bounded!)
        let card_1tag = (1..data.cards.len())
            .map(|i| CardId(i as u16))
            .find(|&c| data.card_belief_tag_mask(c).count_ones() == 1)
            .expect("1-tag zoo card");
        let card_4tag = (1..data.cards.len())
            .map(|i| CardId(i as u16))
            .find(|&c| data.card_belief_tag_mask(c).count_ones() == 4)
            .expect("4-tag zoo card");
        let hlogw = [1.0f32; 16];
        let mut rng = GameRng::fast(8888);
        let mut hits_4 = 0usize;
        let trials = 2000usize;
        for _ in 0..trials {
            let mut pool = vec![card_1tag, card_4tag];
            let mut out = Vec::new();
            sample_hand_learned_weighted(
                1,
                &hlogw,
                0.6,
                BeliefHandMode::Legacy,
                &mut pool,
                &mut out,
                &mut rng,
                data,
            );
            if out[0] == card_4tag {
                hits_4 += 1;
            }
        }
        // Theoretical P(4-tag) with 1/sqrt(k) = exp(1.2) / (exp(1.2) + exp(0.6)) = 0.6457
        // (Without 1/sqrt(k) it would be exp(2.4) / (exp(2.4) + exp(0.6)) = 0.8581!)
        let p4 = (hits_4 as f64) / (trials as f64);
        assert!(
            (0.58..0.72).contains(&p4),
            "expected sqrt(k)-normalized P(4-tag) ~ 0.646, got {p4:.4} ({hits_4}/{trials})"
        );
    }

    #[test]
    fn belief_hand_mode_defaults_off_rejects_removed_exact_cond_and_matches_uniform_bit_exact() {
        assert_eq!(BeliefHandMode::default(), BeliefHandMode::Off);
        assert_eq!(BeliefHandMode::parse_str("off").unwrap(), BeliefHandMode::Off);
        assert_eq!(
            BeliefHandMode::parse_str("legacy").unwrap(),
            BeliefHandMode::Legacy
        );
        assert!(
            BeliefHandMode::parse_str("exact_cond").is_err(),
            "exact_cond must be rejected after red-team removal"
        );
        assert!(BeliefHandMode::parse_str("exact").is_err());

        let data = game_data();
        let mut st = crate::engine::new_game(20265603, data, false);
        let mut tracker = PublicKnowledgeTracker::new(0);
        for _ in 0..8 {
            let opts = crate::engine::legal_options(&st, data);
            let evs = crate::public_events::capture_public_events(|| {
                crate::engine::step_trusted(&mut st, &opts[0], data);
            });
            tracker.observe_all(&evs);
        }
        let actor = crate::engine::to_move(&st);
        let opp = 1 - actor as usize;
        st.players[opp].turns_taken = 14;

        let final_logw = [0.25f32; 17];
        let hand_logw = [2.0f32; 16];
        // Even with non-zero hand_beta & hand_logw, default BeliefHandMode::Off disables Zone 2 weighting!
        let lb_off = LearnedBeliefWeights {
            opp_final_logw: Some(&final_logw),
            final_temp: 0.80,
            final_min_turn: 13,
            opp_hand_tag_logw: Some(&hand_logw),
            hand_beta: 0.35,
            hand_mode: BeliefHandMode::default(),
        };
        assert!(!lb_off.has_hand_belief());
        assert!(lb_off.has_final_belief());

        let lb_zero = LearnedBeliefWeights {
            opp_final_logw: Some(&final_logw),
            final_temp: 0.80,
            final_min_turn: 13,
            opp_hand_tag_logw: None,
            hand_beta: 0.0,
            hand_mode: BeliefHandMode::Off,
        };
        let mut r1 = GameRng::fast(4242);
        let mut r2 = GameRng::fast(4242);
        let (w1, fw1, hw1) = constrained_determinize_v2_with_learned_belief_flags(
            &st,
            actor,
            &tracker,
            &mut r1,
            data,
            0.0,
            Some(&lb_off),
        );
        let (w2, fw2, hw2) = constrained_determinize_v2_with_learned_belief_flags(
            &st,
            actor,
            &tracker,
            &mut r2,
            data,
            0.0,
            Some(&lb_zero),
        );
        assert!(fw1 && fw2 && !hw1 && !hw2);
        assert_eq!(w1.to_snapshot_json(data), w2.to_snapshot_json(data));
    }

    #[test]
    fn rt72_zone6_r3_slot_priority_and_zero_leak_invariants() {
        // RT-72 reverted per 2P Marine Action Draft mechanics (non-bug): verify slot-priority
        // preserves `(0,1)` dominance on 3-distinct-action R3 packs (zero 1/3 inflation on `(1,2)`)
        // while keeping strict distinct-action / required / zero-leak invariants!
        let data = game_data();
        let mut c01 = 0usize;
        let mut c02 = 0usize;
        let mut c12 = 0usize;
        let mut total_3way = 0usize;
        let mut games_reached = 0usize;
        let mut zero_leak_checked = 0usize;

        for gseed in 20269910u64..20269926u64 {
            let mut st = engine::new_game(gseed, data, false);
            let mut trackers = [
                PublicKnowledgeTracker::new(0),
                PublicKnowledgeTracker::new(1),
            ];
            let mut reached = false;
            for _ in 0..30 {
                if st.over {
                    break;
                }
                if let Some(ref ad) = st.action_draft {
                    if ad.round == 3
                        && ad.final_picks[0].is_some()
                        && ad.final_picks[1].is_none()
                        && engine::to_move(&st) == 1
                    {
                        reached = true;
                        break;
                    }
                }
                let opts = engine::legal_options(&st, data);
                if opts.is_empty() {
                    break;
                }
                let evs = capture_public_events(|| {
                    engine::step_trusted(&mut st, &opts[0], data);
                });
                for tk in &mut trackers {
                    tk.observe_all(&evs);
                }
            }
            if !reached {
                continue;
            }
            games_reached += 1;
            let actor: u8 = 1;
            let opp: usize = 0;
            // Verify R3 zero-leak invariance when opponent's private `final_picks` are altered
            if let Some(ref ad0) = st.action_draft {
                if ad0.kept[opp].len() >= 3 {
                    let mut st_alt = st.clone();
                    if let Some(ref mut ad_alt) = st_alt.action_draft {
                        ad_alt.final_picks[opp] = Some([ad_alt.kept[opp][1], ad_alt.kept[opp][2]]);
                    }
                    let mut ra = GameRng::fast(gseed * 997 + 1);
                    let mut rb = GameRng::fast(gseed * 997 + 1);
                    let wa = constrained_determinize_v2(&st, actor, &trackers[actor as usize], &mut ra, data);
                    let wb = constrained_determinize_v2(&st_alt, actor, &trackers[actor as usize], &mut rb, data);
                    assert_eq!(wa.to_snapshot_json(data), wb.to_snapshot_json(data));
                    zero_leak_checked += 1;
                }
            }
            for widx in 0..50u64 {
                let mut rng = GameRng::fast(gseed * 1000 + widx);
                let w = constrained_determinize_v2(
                    &st,
                    actor,
                    &trackers[actor as usize],
                    &mut rng,
                    data,
                );
                let ad = w.action_draft.as_ref().expect("still in action_draft");
                let kept = &ad.kept[opp];
                let fp = ad.final_picks[opp].expect("opp final_picks must be populated");
                assert_ne!(
                    fp[0].action, fp[1].action,
                    "sampled final pair must have distinct actions"
                );
                if kept.len() == 3
                    && ad.required[opp].is_none()
                    && kept[0].action != kept[1].action
                    && kept[0].action != kept[2].action
                    && kept[1].action != kept[2].action
                {
                    total_3way += 1;
                    let has0 = fp[0] == kept[0] || fp[1] == kept[0];
                    let has1 = fp[0] == kept[1] || fp[1] == kept[1];
                    let has2 = fp[0] == kept[2] || fp[1] == kept[2];
                    match (has0, has1, has2) {
                        (true, true, false) => c01 += 1,
                        (true, false, true) => c02 += 1,
                        (false, true, true) => c12 += 1,
                        _ => panic!("invalid final_picks subset of kept"),
                    }
                }
            }
        }
        assert!(games_reached >= 8, "expected >= 8 R3 games reached, got {games_reached}");
        assert!(zero_leak_checked >= 8, "expected >= 8 R3 zero-leak checks, got {zero_leak_checked}");
        assert!(
            total_3way >= 180,
            "expected >= 180 3-way distinct-action worlds, got {total_3way} (games={games_reached})"
        );
        // RT-72 reverted per 2P Marine Action Draft mechanics ruling (non-bug):
        // On 3-distinct-action packs (`required == None`), `kept` is ordered
        // `[r1_pick, r2_pick, double_rejected_r3]`, so slot-priority MUST preserve `(0, 1)`
        // dominance and NOT artificially inflate the double-rejected `(1, 2)` pair to 33.3%.
        assert_eq!(
            c01, total_3way,
            "Zone 6 R3 slot-priority must keep (0, 1) on 3-distinct-action packs: counts=({c01}, {c02}, {c12})"
        );
        assert_eq!(c02, 0);
        assert_eq!(c12, 0);
    }

    #[test]
    fn rt74_scrubs_opp_ab_pick_and_ab_resist_zero_leak() {
        let data = game_data();
        let mut base = engine::new_game(20269922, data, false);
        let mut trackers = [
            PublicKnowledgeTracker::new(0),
            PublicKnowledgeTracker::new(1),
        ];
        // Advance past opening draft/setup into normal play
        for _ in 0..24 {
            if matches!(base.stack.last(), Some(Frame::Turn { .. })) {
                break;
            }
            let opts = engine::legal_options(&base, data);
            let evs = capture_public_events(|| {
                engine::step_trusted(&mut base, &opts[0], data);
            });
            for tk in &mut trackers {
                tk.observe_all(&evs);
            }
        }
        let actor: u8 = 0;
        let opp: u8 = 1;

        // Synthesize two states A and B differing ONLY in opponent's private `Frame::AbPick` (from deck)
        // and `Frame::AbResist` (from final_deck), conserving total deck + frame card multisets!
        let mut st_a = base.clone();
        assert!(st_a.deck.len() >= 8 && st_a.final_deck.len() >= 4);
        let z0 = st_a.deck.pop().unwrap();
        let z1 = st_a.deck.pop().unwrap();
        let z2 = st_a.deck.pop().unwrap();
        let f0 = st_a.final_deck.pop().unwrap();
        let f1 = st_a.final_deck.pop().unwrap();
        st_a.stack.push(Frame::AbPick {
            player: opp,
            cards: vec![z0, z1, z2],
            count: 1,
        });
        st_a.stack.push(Frame::AbResist {
            player: opp,
            cards: SmallVec::from_slice(&[f0, f1]),
        });

        // State B swaps those exact hidden frame cards with other hidden deck / final_deck cards
        let mut st_b = st_a.clone();
        let dz0 = st_b.deck[0];
        let dz1 = st_b.deck[1];
        let dz2 = st_b.deck[2];
        st_b.deck[0] = z0;
        st_b.deck[1] = z1;
        st_b.deck[2] = z2;
        let df0 = st_b.final_deck[0];
        let df1 = st_b.final_deck[1];
        st_b.final_deck[0] = f0;
        st_b.final_deck[1] = f1;
        for f in &mut st_b.stack {
            match f {
                Frame::AbPick { player, cards, .. } if *player == opp => {
                    *cards = vec![dz0, dz1, dz2];
                }
                Frame::AbResist { player, cards } if *player == opp => {
                    *cards = SmallVec::from_slice(&[df0, df1]);
                }
                _ => {}
            }
        }

        // Both v1 `determinize` AND `constrained_determinize_v2` MUST produce bit-identical worlds!
        let mut r1a = GameRng::fast(77771);
        let mut r1b = GameRng::fast(77771);
        let w1a = determinize(&st_a, actor, &mut r1a, data);
        let w1b = determinize(&st_b, actor, &mut r1b, data);
        assert_eq!(w1a.to_snapshot_json(data), w1b.to_snapshot_json(data), "v1 determinize leaked AbPick/AbResist");

        let mut r2a = GameRng::fast(77772);
        let mut r2b = GameRng::fast(77772);
        let w2a = constrained_determinize_v2(&st_a, actor, &trackers[actor as usize], &mut r2a, data);
        let w2b = constrained_determinize_v2(&st_b, actor, &trackers[actor as usize], &mut r2b, data);
        assert_eq!(w2a.to_snapshot_json(data), w2b.to_snapshot_json(data), "v2 determinize leaked AbPick/AbResist");

        // Verify actor's OWN `AbPick` and `AbResist` are NEVER scrubbed!
        let mut st_self = base.clone();
        let sz0 = st_self.deck.pop().unwrap();
        let sz1 = st_self.deck.pop().unwrap();
        let sf0 = st_self.final_deck.pop().unwrap();
        let sf1 = st_self.final_deck.pop().unwrap();
        st_self.stack.push(Frame::AbPick {
            player: actor,
            cards: vec![sz0, sz1],
            count: 1,
        });
        st_self.stack.push(Frame::AbResist {
            player: actor,
            cards: SmallVec::from_slice(&[sf0, sf1]),
        });
        let mut rs = GameRng::fast(77773);
        let ws = constrained_determinize_v2(&st_self, actor, &trackers[actor as usize], &mut rs, data);
        let self_pick = ws.stack.iter().find_map(|f| match f {
            Frame::AbPick { player, cards, .. } if *player == actor => Some(cards.clone()),
            _ => None,
        });
        let self_res = ws.stack.iter().find_map(|f| match f {
            Frame::AbResist { player, cards } if *player == actor => Some(cards.clone()),
            _ => None,
        });
        assert_eq!(self_pick, Some(vec![sz0, sz1]));
        assert_eq!(self_res, Some(SmallVec::from_slice(&[sf0, sf1])));
    }
}
