//! Zero-cost non-persistent public event capture & per-seat `PublicKnowledgeTracker` (Public-Info v2).
//!
//! Architecture & Oracle-Parity Guarantee:
//! - Adds ZERO fields to `GameState` or `Player`, ZERO changes to rules, RNG, `to_snapshot_json`,
//!   or `v17`/`v18` observation layouts.
//! - When no capture guard is active (`SINK_ACTIVE == false`, the default during training, parity,
//!   and search rollouts), `emit_if` executes a single thread-local `bool` check with zero allocation.
//! - Inside `engine::filter_marine_venom`, `pause_public_events()` + `state.probing_venom` double-guard
//!   ensures venom lookahead probes can never emit synthetic events into real-game trackers.

use crate::data::GameData;
use crate::ids::{ActionCardVariant, CardId, MAX_PLAYERS};
use smallvec::SmallVec;
use std::cell::{Cell, RefCell};

/// Observable game events emitted strictly during real-game stepping for `PublicKnowledgeTracker`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublicEvent {
    /// A card entered `player`'s hand face-up (display take, snap, search hit, scuba, AbProject, etc.).
    PublicToHand { player: u8, card: CardId },
    /// A card left `player`'s hand face-up (played to zoo/project, discarded, sold, boosted, glided).
    PublicLeaveHand { player: u8, card: CardId },
    /// 2p Pilfering transferred `card` from `victim`'s hand to `thief`'s hand.
    /// Zero-leak rule: tracker for `actor` only inspects `card` when `actor == victim` (saw which own
    /// card was stolen) or `actor == thief` (saw the card enter own hand).
    PilferTransfer {
        thief: u8,
        victim: u8,
        card: CardId,
    },
    /// `player` tucked `count` face-down card(s) from hand into `source` (`None` = `AbPouch` tucked,
    /// `Some(cid)` = `MarinePouch` under `cid`).
    PouchTuck {
        player: u8,
        source: Option<CardId>,
        count: u8,
    },
    /// `player` released an animal or discarded a sponsor (`source`), revealing its `cards` to discard.
    PouchRelease {
        player: u8,
        source: CardId,
        cards: Vec<CardId>,
    },
    /// `player` revealed their entire hand face-up (`MarineHunterProof` -> `ActionKey::Reveal`).
    RevealAllHand { player: u8, cards: Vec<CardId> },
    /// A single card was popped from the top of `state.deck`.
    DeckPopped,
    /// `state.discard` was reshuffled into `state.deck`.
    DeckReshuffled,
    /// `search_deck` placed revealed misses at the bottom of `state.deck` (stored bottom-to-top,
    /// matching `state.deck[0..k]` layout) beneath `above_count` remaining cards.
    SearchDeckMisses {
        misses_bottom_to_top: Vec<CardId>,
        above_count: usize,
    },
    /// `player` discarded final scoring card `card` to the bottom (`index 0`) of `state.final_deck`.
    /// Zero-leak rule: tracker for `actor` ONLY records this when `player == actor`.
    FinalDiscardToBottom {
        player: u8,
        card: CardId,
        final_deck_len_after: usize,
    },
    /// `player` discarded final scoring card(s) to `state.final_discard` (`AbResist` / `MarineAdapt`).
    /// Zero-leak rule: tracker for `actor` ONLY records this when `player == actor`.
    FinalDiscardToPile { player: u8, cards: Vec<CardId> },
    /// A single card was popped from the top of `state.final_deck`.
    FinalDeckPopped,
    /// `state.final_discard` was reshuffled into `state.final_deck`.
    FinalDeckReshuffled,
    /// `player` picked in ActionDraft `round` (`1` or `2`), passing `passed` to the opponent.
    /// Zero-leak rule: tracker for `actor` ONLY records this when `player == actor`.
    DraftPassed {
        player: u8,
        round: u8,
        passed: SmallVec<[ActionCardVariant; 3]>,
    },
    /// `Frame::Break` transitioned `phase 1 -> 2` (strictly AFTER hand-limit discard, display
    /// refill, and any pre-break `Sponsors(X)` cash; strictly BEFORE any seat receives break income).
    BreakIncomeBegin {
        money: [i32; MAX_PLAYERS],
        appeal: [i32; MAX_PLAYERS],
        conservation: [i32; MAX_PLAYERS],
    },
    /// `Frame::Break` completed `phase == 3` (strictly AFTER all seats finished ALL break income
    /// including appeal, kiosks, flat map income, and interactive Arcade/Marine `BreakOrder`
    /// sponsors; strictly BEFORE `check_end(state, true)`).
    BreakIncomeEnd {
        money: [i32; MAX_PLAYERS],
        appeal: [i32; MAX_PLAYERS],
        conservation: [i32; MAX_PLAYERS],
    },
}

thread_local! {
    static SINK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static SINK_PAUSED: Cell<u32> = const { Cell::new(0) };
    static SINK_BUF: RefCell<Vec<PublicEvent>> = const { RefCell::new(Vec::new()) };
}

/// Panic-safe RAII guard that pauses thread-local public event emission while alive.
pub struct PauseGuard {
    _private: (),
}

impl Drop for PauseGuard {
    #[inline]
    fn drop(&mut self) {
        SINK_PAUSED.with(|p| p.set(p.get().saturating_sub(1)));
    }
}

/// Pause public event emission on the current thread (used by `filter_marine_venom`).
#[inline]
pub fn pause_public_events() -> PauseGuard {
    SINK_PAUSED.with(|p| p.set(p.get().saturating_add(1)));
    PauseGuard { _private: () }
}

/// Returns `true` iff a capture guard is active and not paused on the current thread.
#[inline]
pub fn is_active() -> bool {
    SINK_ACTIVE.with(Cell::get) && SINK_PAUSED.with(Cell::get) == 0
}

/// Zero-cost conditional event emission. The closure `f` is never evaluated unless capture is active
/// and `!probing_venom`.
#[inline]
pub fn emit_if<F: FnOnce() -> PublicEvent>(probing_venom: bool, f: F) {
    if !probing_venom && is_active() {
        let ev = f();
        SINK_BUF.with(|b| b.borrow_mut().push(ev));
    }
}

/// Run `f` while capturing all emitted `PublicEvent`s on the current thread, returning `(result, events)`.
/// Panic-safe and nesting-safe.
pub fn capture_public_events_ret<R, F: FnOnce() -> R>(f: F) -> (R, Vec<PublicEvent>) {
    struct CaptureGuard {
        prev_active: bool,
        prev_buf: Vec<PublicEvent>,
    }

    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            SINK_ACTIVE.with(|a| a.set(self.prev_active));
            SINK_BUF.with(|b| {
                *b.borrow_mut() = std::mem::take(&mut self.prev_buf);
            });
        }
    }

    let prev_active = SINK_ACTIVE.with(|a| a.replace(true));
    let prev_buf = SINK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    let guard = CaptureGuard {
        prev_active,
        prev_buf,
    };
    let res = f();
    let captured = SINK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    drop(guard);
    (res, captured)
}

/// Convenience wrapper when `f` returns `()`.
pub fn capture_public_events<F: FnOnce()>(f: F) -> Vec<PublicEvent> {
    capture_public_events_ret(f).1
}

/// One opponent face-down pouch/tuck event at a strictly increasing `epoch >= 1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PouchEvent {
    pub epoch: u16,
    /// `None` = `AbPouch` (`opp.tucked`); `Some(cid)` = `MarinePouch` under `cid`.
    pub source: Option<CardId>,
    pub count: u8,
}

/// A publicly known opponent card that entered opponent's hand before one or more pouch events
/// (`epoch > enter_epoch`), so it may currently sit in either `opp.hand` or one of those pouches.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AmbiguousCard {
    pub card: CardId,
    pub enter_epoch: u16,
}

/// A publicly known opponent card proven NOT in `opp.hand` (by `RevealAllHand` at `max_epoch`),
/// so it MUST sit in one of the opponent's pouch events with `enter_epoch < epoch <= max_epoch`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CertainPouchedCard {
    pub card: CardId,
    pub enter_epoch: u16,
    pub max_epoch: u16,
}

/// Revealed bottom-of-deck misses from `search_deck`, stored bottom-to-top (`cards[0]` deepest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BottomMissBlock {
    pub cards: Vec<CardId>,
    pub remaining_above: usize,
}

/// Actor's own discarded final scoring card placed at the bottom of `final_deck`, invalidated as
/// soon as `remaining_above == 0` and another `FinalDeckPopped` occurs (or on `FinalDeckReshuffled`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FinalBottomEntry {
    pub card: CardId,
    pub remaining_above: usize,
}

/// Strictly 0-bit zero-leak per-seat tracker of all public + actor-observable card deductions.
#[derive(Clone, Debug)]
pub struct PublicKnowledgeTracker {
    pub actor: u8,
    pub opp: u8,
    pub pouch_epoch: u16,
    pub pouch_events: Vec<PouchEvent>,
    /// Cards proven to be in `opp.hand` right now.
    pub opp_certain_hand: Vec<CardId>,
    /// Cards known to be in `opp.hand` OR an opponent pouch with `epoch > enter_epoch`.
    pub opp_ambiguous: Vec<AmbiguousCard>,
    /// Cards proven NOT in `opp.hand` (via `RevealAllHand`), constrained to pouches in `(enter_epoch, max_epoch]`.
    pub opp_certain_pouched: Vec<CertainPouchedCard>,
    /// Revealed `search_deck` misses currently known to sit at the bottom of `state.deck`.
    pub search_deck_bottom_misses: Vec<BottomMissBlock>,
    /// Actor's own `DiscardFinal` card(s) sitting at known depth in `state.final_deck`.
    pub self_discarded_final_bottom: SmallVec<[FinalBottomEntry; 2]>,
    /// Actor's own `AbResist` / `MarineAdapt` discarded final card(s) sitting in `state.final_discard`.
    pub self_discarded_final_pile: SmallVec<[CardId; 4]>,
    /// Exact 2 action-card variants `actor` passed to `opp` in ActionDraft Round 1.
    pub draft_passed_r1: SmallVec<[ActionCardVariant; 3]>,
    /// Exact 1 action-card variant `actor` passed to `opp` in ActionDraft Round 2.
    pub draft_passed_r2: SmallVec<[ActionCardVariant; 3]>,
}

impl PublicKnowledgeTracker {
    pub fn new(actor: u8) -> Self {
        Self {
            actor,
            opp: 1 - actor,
            pouch_epoch: 0,
            pouch_events: Vec::new(),
            opp_certain_hand: Vec::new(),
            opp_ambiguous: Vec::new(),
            opp_certain_pouched: Vec::new(),
            search_deck_bottom_misses: Vec::new(),
            self_discarded_final_bottom: SmallVec::new(),
            self_discarded_final_pile: SmallVec::new(),
            draft_passed_r1: SmallVec::new(),
            draft_passed_r2: SmallVec::new(),
        }
    }

    fn remove_opp_card(&mut self, card: CardId) {
        self.opp_certain_hand.retain(|&c| c != card);
        self.opp_ambiguous.retain(|a| a.card != card);
        self.opp_certain_pouched.retain(|cp| cp.card != card);
    }

    fn add_opp_certain_hand(&mut self, card: CardId) {
        self.remove_opp_card(card);
        self.opp_certain_hand.push(card);
    }

    pub fn observe_all(&mut self, events: &[PublicEvent]) {
        for ev in events {
            self.observe(ev);
        }
    }

    pub fn observe(&mut self, ev: &PublicEvent) {
        match ev {
            PublicEvent::PublicToHand { player, card } => {
                if *player == self.opp {
                    self.add_opp_certain_hand(*card);
                }
            }
            PublicEvent::PublicLeaveHand { player, card } => {
                if *player == self.opp {
                    self.remove_opp_card(*card);
                }
            }
            PublicEvent::PilferTransfer {
                thief,
                victim,
                card,
            } => {
                // Zero-leak: actor ONLY observes `card` if actor was the victim or the thief.
                if *victim == self.actor && *thief == self.opp {
                    self.add_opp_certain_hand(*card);
                } else if *thief == self.actor && *victim == self.opp {
                    self.remove_opp_card(*card);
                }
            }
            PublicEvent::PouchTuck {
                player,
                source,
                count,
            } => {
                if *player == self.opp && *count > 0 {
                    let prev_epoch = self.pouch_epoch;
                    self.pouch_epoch = self.pouch_epoch.saturating_add(1);
                    let new_epoch = self.pouch_epoch;
                    for card in self.opp_certain_hand.drain(..) {
                        self.opp_ambiguous.push(AmbiguousCard {
                            card,
                            enter_epoch: prev_epoch,
                        });
                    }
                    self.pouch_events.push(PouchEvent {
                        epoch: new_epoch,
                        source: *source,
                        count: *count,
                    });
                }
            }
            PublicEvent::PouchRelease {
                player,
                source,
                cards,
            } => {
                if *player == self.opp {
                    self.pouch_events.retain(|e| e.source != Some(*source));
                    for &c in cards {
                        self.remove_opp_card(c);
                    }
                    // Promote ambiguous cards that have no remaining eligible pouch event back to certain hand.
                    let mut still_amb = Vec::with_capacity(self.opp_ambiguous.len());
                    for a in self.opp_ambiguous.drain(..) {
                        if self.pouch_events.iter().any(|e| e.epoch > a.enter_epoch) {
                            still_amb.push(a);
                        } else if !self.opp_certain_hand.contains(&a.card) {
                            self.opp_certain_hand.push(a.card);
                        }
                    }
                    self.opp_ambiguous = still_amb;
                    // Defensive prune on certain_pouched if all its eligible pouches were released.
                    let events = &self.pouch_events;
                    self.opp_certain_pouched.retain(|cp| {
                        events
                            .iter()
                            .any(|e| e.epoch > cp.enter_epoch && e.epoch <= cp.max_epoch)
                    });
                }
            }
            PublicEvent::RevealAllHand { player, cards } => {
                if *player == self.opp {
                    let reveal_epoch = self.pouch_epoch;
                    for a in self.opp_ambiguous.drain(..) {
                        if !cards.contains(&a.card)
                            && self
                                .pouch_events
                                .iter()
                                .any(|e| e.epoch > a.enter_epoch && e.epoch <= reveal_epoch)
                            && !self.opp_certain_pouched.iter().any(|cp| cp.card == a.card)
                        {
                            self.opp_certain_pouched.push(CertainPouchedCard {
                                card: a.card,
                                enter_epoch: a.enter_epoch,
                                max_epoch: reveal_epoch,
                            });
                        }
                    }
                    self.opp_certain_pouched.retain(|cp| !cards.contains(&cp.card));
                    self.opp_certain_hand.clear();
                    for &c in cards {
                        if !self.opp_certain_hand.contains(&c) {
                            self.opp_certain_hand.push(c);
                        }
                    }
                }
            }
            PublicEvent::DeckPopped => {
                for blk in &mut self.search_deck_bottom_misses {
                    if blk.remaining_above > 0 {
                        blk.remaining_above -= 1;
                    } else {
                        blk.cards.pop();
                    }
                }
                self.search_deck_bottom_misses
                    .retain(|blk| !blk.cards.is_empty());
            }
            PublicEvent::DeckReshuffled => {
                self.search_deck_bottom_misses.clear();
            }
            PublicEvent::SearchDeckMisses {
                misses_bottom_to_top,
                above_count,
            } => {
                if !misses_bottom_to_top.is_empty() {
                    self.search_deck_bottom_misses.push(BottomMissBlock {
                        cards: misses_bottom_to_top.clone(),
                        remaining_above: *above_count,
                    });
                }
            }
            PublicEvent::FinalDiscardToBottom {
                player,
                card,
                final_deck_len_after,
            } => {
                if *player == self.actor {
                    self.self_discarded_final_bottom.retain(|e| e.card != *card);
                    self.self_discarded_final_bottom.push(FinalBottomEntry {
                        card: *card,
                        remaining_above: final_deck_len_after.saturating_sub(1),
                    });
                }
            }
            PublicEvent::FinalDiscardToPile { player, cards } => {
                if *player == self.actor {
                    for &c in cards {
                        if !self.self_discarded_final_pile.contains(&c) {
                            self.self_discarded_final_pile.push(c);
                        }
                    }
                }
            }
            PublicEvent::FinalDeckPopped => {
                let mut i = 0usize;
                while i < self.self_discarded_final_bottom.len() {
                    if self.self_discarded_final_bottom[i].remaining_above > 0 {
                        self.self_discarded_final_bottom[i].remaining_above -= 1;
                        i += 1;
                    } else {
                        // Draw-through invalidation: bottom card was just popped from final_deck!
                        self.self_discarded_final_bottom.remove(i);
                    }
                }
            }
            PublicEvent::FinalDeckReshuffled => {
                self.self_discarded_final_bottom.clear();
                self.self_discarded_final_pile.clear();
            }
            PublicEvent::DraftPassed {
                player,
                round,
                passed,
            } => {
                if *player == self.actor {
                    if *round == 1 {
                        self.draft_passed_r1 = passed.clone();
                    } else if *round == 2 {
                        self.draft_passed_r2 = passed.clone();
                    }
                }
            }
            PublicEvent::BreakIncomeBegin { .. } | PublicEvent::BreakIncomeEnd { .. } => {}
        }
    }

    /// Canonically sorted list of cards that are currently in `opp.hand` OR ambiguously in `opp.hand`
    /// vs a pouch (`opp_certain_hand ∪ opp_ambiguous`), strictly excluding played/discarded/reshuffled
    /// ghost cards and cards proven pouched via `RevealAllHand`.
    pub fn sanitized_public_hand(&self, data: &GameData) -> Vec<CardId> {
        let mut out = Vec::with_capacity(self.opp_certain_hand.len() + self.opp_ambiguous.len());
        out.extend_from_slice(&self.opp_certain_hand);
        for a in &self.opp_ambiguous {
            out.push(a.card);
        }
        out.sort_by_key(|&c| data.lex_rank(c));
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;

    #[test]
    fn tracker_pouch_reveal_release_and_draw_through() {
        let gd = game_data();
        let c1 = gd.initial_marine_deck_base[0];
        let c2 = gd.initial_marine_deck_base[1];
        let c3 = gd.initial_marine_deck_base[2];
        let src1 = gd.special.c401;
        let src2 = gd.initial_marine_deck_base[10];
        let f1 = gd.initial_final_deck[0];
        let f2 = gd.initial_final_deck[1];

        let mut pk = PublicKnowledgeTracker::new(0);
        // Opponent takes c1 publicly, then pouches 1 into src1 (epoch 1)
        pk.observe(&PublicEvent::PublicToHand { player: 1, card: c1 });
        assert_eq!(pk.opp_certain_hand, vec![c1]);
        pk.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src1),
            count: 1,
        });
        assert!(pk.opp_certain_hand.is_empty());
        assert_eq!(
            pk.opp_ambiguous,
            vec![AmbiguousCard {
                card: c1,
                enter_epoch: 0
            }]
        );
        // Opponent takes c2 publicly, then reveals hand = [c2, c3] -> c1 proven pouched in (0, 1]!
        pk.observe(&PublicEvent::PublicToHand { player: 1, card: c2 });
        pk.observe(&PublicEvent::RevealAllHand {
            player: 1,
            cards: vec![c2, c3],
        });
        assert_eq!(pk.opp_certain_pouched.len(), 1);
        assert_eq!(pk.opp_certain_pouched[0].card, c1);
        assert_eq!(pk.opp_certain_pouched[0].max_epoch, 1);
        assert!(!pk.sanitized_public_hand(gd).contains(&c1));
        assert!(pk.sanitized_public_hand(gd).contains(&c2));
        assert!(pk.sanitized_public_hand(gd).contains(&c3));

        // Second pouch into src2 (epoch 2) makes c2, c3 ambiguous with enter_epoch=1
        pk.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src2),
            count: 1,
        });
        // Releasing src2 revealing c3 promotes c2 back to opp_certain_hand (no pouch with epoch > 1!)
        pk.observe(&PublicEvent::PouchRelease {
            player: 1,
            source: src2,
            cards: vec![c3],
        });
        assert_eq!(pk.opp_certain_hand, vec![c2]);
        assert!(pk.opp_ambiguous.is_empty());
        assert_eq!(pk.opp_certain_pouched.len(), 1);

        // Zone 5 draw-through invalidation
        pk.observe(&PublicEvent::FinalDiscardToBottom {
            player: 0,
            card: f1,
            final_deck_len_after: 3, // remaining_above = 2
        });
        pk.observe(&PublicEvent::FinalDiscardToPile {
            player: 0,
            cards: vec![f2],
        });
        // Opponent's discard must be IGNORED by actor 0's tracker!
        pk.observe(&PublicEvent::FinalDiscardToBottom {
            player: 1,
            card: gd.initial_final_deck[2],
            final_deck_len_after: 4,
        });
        assert_eq!(pk.self_discarded_final_bottom.len(), 1);
        assert_eq!(pk.self_discarded_final_bottom[0].remaining_above, 2);
        pk.observe(&PublicEvent::FinalDeckPopped);
        assert_eq!(pk.self_discarded_final_bottom[0].remaining_above, 1);
        pk.observe(&PublicEvent::FinalDeckPopped);
        assert_eq!(pk.self_discarded_final_bottom[0].remaining_above, 0);
        // Third pop draws f1 off the bottom -> MUST invalidate immediately!
        pk.observe(&PublicEvent::FinalDeckPopped);
        assert!(pk.self_discarded_final_bottom.is_empty());
        // Reshuffle invalidates final_discard exclusion too
        assert_eq!(pk.self_discarded_final_pile.as_slice(), &[f2]);
        pk.observe(&PublicEvent::FinalDeckReshuffled);
        assert!(pk.self_discarded_final_pile.is_empty());
    }

    #[test]
    fn pause_guard_suppresses_events_and_restores() {
        let gd = game_data();
        let c1 = gd.initial_marine_deck_base[0];
        let events = capture_public_events(|| {
            emit_if(false, || PublicEvent::DeckPopped);
            {
                let _p = pause_public_events();
                emit_if(false, || PublicEvent::PublicToHand { player: 1, card: c1 });
            }
            emit_if(true, || PublicEvent::DeckReshuffled);
            emit_if(false, || PublicEvent::FinalDeckPopped);
        });
        assert_eq!(
            events,
            vec![PublicEvent::DeckPopped, PublicEvent::FinalDeckPopped]
        );
    }

    #[test]
    fn break_income_events_exact_and_zero_after_final_break() {
        let gd = game_data();
        let mut st = crate::engine::new_game(20310001, gd, false);
        let mut rng: u64 = 0x517C_C1B7_2722_0A95;
        let mut in_break = false;
        let mut pre_money = [0i32; MAX_PLAYERS];
        let mut total_gain = [0i32; 2];
        let mut breaks_completed = 0usize;
        let mut last_break_step = 0usize;
        let mut steps = 0usize;

        while !st.over && steps < 2500 {
            let opts = crate::engine::legal_options(&st, gd);
            if opts.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let pick = &opts[(rng as usize) % opts.len()];
            let evs = capture_public_events(|| {
                crate::engine::step_trusted(&mut st, pick, gd);
            });
            for ev in evs {
                match ev {
                    PublicEvent::BreakIncomeBegin { money, .. } => {
                        assert!(!in_break, "nested BreakIncomeBegin without BreakIncomeEnd");
                        in_break = true;
                        pre_money = money;
                    }
                    PublicEvent::BreakIncomeEnd { money, .. } => {
                        assert!(in_break, "BreakIncomeEnd without matching BreakIncomeBegin");
                        in_break = false;
                        total_gain[0] += money[0] - pre_money[0];
                        total_gain[1] += money[1] - pre_money[1];
                        breaks_completed += 1;
                        last_break_step = steps;
                    }
                    _ => {}
                }
            }
            steps += 1;
        }
        assert!(st.over, "test game should reach terminal state");
        assert!(
            !in_break,
            "game ended with unmatched BreakIncomeBegin still open"
        );
        assert!(
            breaks_completed >= 2,
            "expected >= 2 breaks in a full game, saw {breaks_completed}"
        );
        assert!(
            total_gain[0] >= 10 && total_gain[1] >= 10,
            "expected positive realized break income across game, got {:?}",
            total_gain
        );
        assert!(
            steps > last_break_step,
            "game should have post-final-break steps with zero subsequent break events"
        );
    }
}
