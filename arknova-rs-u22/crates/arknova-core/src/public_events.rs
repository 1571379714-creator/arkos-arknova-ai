//! Zero-cost non-persistent public event capture & multi-seat (`2..=4`) `PublicKnowledgeTracker`
//! (Public-Info v2 for `Arkos 1.9 Universal`).
//!
//! Architecture & Oracle-Parity Guarantee:
//! - Adds ZERO fields to `GameState` or `Player`, ZERO changes to rules, RNG, `to_snapshot_json`,
//!   or `v17`/`v18` observation layouts.
//! - When no capture guard is active (`SINK_ACTIVE == false`, the default during training, parity,
//!   and search rollouts), `emit_if` executes a single thread-local `bool` check with zero allocation.
//! - Inside `engine::filter_marine_venom`, `pause_public_events()` + `state.probing_venom` double-guard
//!   ensures venom lookahead probes can never emit synthetic events into real-game trackers.
//! - Full 2P/3P/4P + Plan 11 (`stored_cards`) + Base/Marine `PilferTransfer` zero-leak support.

use crate::data::GameData;
use crate::ids::{ActionCardVariant, CardId, MAX_PLAYERS};
use smallvec::SmallVec;
use std::cell::{Cell, RefCell};

/// Destination bucket type for a face-down hand-to-zone tuck event.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PouchSource {
    /// `AbPouch` (`player.tucked`).
    Tucked,
    /// `MarinePouch` tucked face-down under card `CardId`.
    Marine(CardId),
    /// Plan 11 (Caves) `player.stored_cards`.
    Plan11Stored,
}

/// Observable game events emitted strictly during real-game stepping for `PublicKnowledgeTracker`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublicEvent {
    /// A card entered `player`'s hand face-up (display take, snap, search hit, scuba, AbProject, etc.).
    PublicToHand { player: u8, card: CardId },
    /// A card left `player`'s hand face-up (played to zoo/project, discarded, sold, boosted, glided).
    PublicLeaveHand { player: u8, card: CardId },
    /// Pilfering transferred `card` from `victim`'s hand to `thief`'s hand.
    /// - When `public == true` (Base game): all seats observe `card` moving `victim -> thief`.
    /// - When `public == false` (Marine): tracker for `actor` ONLY inspects `card` when
    ///   `actor == victim` or `actor == thief`; for a blind 3P/4P `opp2 -> opp1` pilfer,
    ///   conservatively clears `victim`'s hand knowledge (`certain_hand` + `ambiguous`) with 0 leak.
    PilferTransfer {
        thief: u8,
        victim: u8,
        card: CardId,
        public: bool,
    },
    /// `player` tucked `count` face-down card(s) from hand into `source` (`None` = `AbPouch` tucked,
    /// `Some(cid)` = `MarinePouch` under `cid`).
    PouchTuck {
        player: u8,
        source: Option<CardId>,
        count: u8,
    },
    /// Plan 11 (Caves): `player` stored 1 face-down card from hand into `player.stored_cards`.
    StoreCardTuck { player: u8 },
    /// Plan 11 (Caves): `player` returned 1 face-down card from `player.stored_cards` back to hand.
    StoreCardReturn { player: u8, remaining_stored: u8 },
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
    /// `player` picked in ActionDraft `round` (`1` or `2`), passing `passed` to `(player + 1) % n`.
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

impl PublicEvent {
    /// Returns `true` iff this event reveals or shuffles hidden-zone information that
    /// invalidates determinized intra-turn MCTS subtrees (`CB-4`).
    #[inline]
    pub fn is_hidden_reveal(&self) -> bool {
        matches!(
            self,
            PublicEvent::DeckPopped
                | PublicEvent::DeckReshuffled
                | PublicEvent::SearchDeckMisses { .. }
                | PublicEvent::RevealAllHand { .. }
                | PublicEvent::PouchRelease { .. }
                | PublicEvent::PilferTransfer { .. }
                | PublicEvent::FinalDiscardToBottom { .. }
                | PublicEvent::FinalDiscardToPile { .. }
                | PublicEvent::FinalDeckPopped
                | PublicEvent::FinalDeckReshuffled
        )
    }
}

/// Increment `state.hidden_reveal_epoch` on any hidden-info-revealing transition
/// (`CB-4`), strictly ignoring venom lookahead probes (`state.probing_venom == true`).
#[inline]
pub fn mark_hidden_reveal(state: &mut crate::state::GameState) {
    if !state.probing_venom {
        state.hidden_reveal_epoch = state.hidden_reveal_epoch.wrapping_add(1);
    }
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

/// One opponent face-down pouch/tuck/store event at a strictly increasing `epoch >= 1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PouchEvent {
    pub epoch: u16,
    pub source: PouchSource,
    pub count: u8,
}

/// A publicly known opponent card that entered opponent's hand before one or more pouch/store events
/// (`epoch > enter_epoch`), so it may currently sit in either `opp.hand` or one of those hidden zones.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AmbiguousCard {
    pub card: CardId,
    pub enter_epoch: u16,
}

/// A publicly known opponent card proven NOT in `opp.hand` (by `RevealAllHand` at `max_epoch`),
/// so it MUST sit in one of the opponent's pouch/store events with `enter_epoch < epoch <= max_epoch`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CertainPouchedCard {
    pub card: CardId,
    pub enter_epoch: u16,
    pub max_epoch: u16,
}

/// Per-opponent tracked public card & pouch/store temporal knowledge (0-bit zero-leak).
#[derive(Clone, Debug, Default)]
pub struct OppKnowledge {
    pub pouch_epoch: u16,
    pub pouch_events: Vec<PouchEvent>,
    /// Cards proven to be in `opp.hand` right now.
    pub certain_hand: Vec<CardId>,
    /// Cards known to be in `opp.hand` OR an opponent pouch/stored zone with `epoch > enter_epoch`.
    pub ambiguous: Vec<AmbiguousCard>,
    /// Cards proven NOT in `opp.hand` (via `RevealAllHand`), constrained to `(enter_epoch, max_epoch]`.
    pub certain_pouched: Vec<CertainPouchedCard>,
}

impl OppKnowledge {
    fn remove_card(&mut self, card: CardId) {
        self.certain_hand.retain(|&c| c != card);
        self.ambiguous.retain(|a| a.card != card);
        self.certain_pouched.retain(|cp| cp.card != card);
    }

    fn add_certain_hand(&mut self, card: CardId) {
        self.remove_card(card);
        self.certain_hand.push(card);
    }

    fn record_tuck(&mut self, source: PouchSource, count: u8) {
        if count == 0 {
            return;
        }
        let prev_epoch = self.pouch_epoch;
        self.pouch_epoch = self.pouch_epoch.saturating_add(1);
        let new_epoch = self.pouch_epoch;
        for card in self.certain_hand.drain(..) {
            self.ambiguous.push(AmbiguousCard {
                card,
                enter_epoch: prev_epoch,
            });
        }
        self.pouch_events.push(PouchEvent {
            epoch: new_epoch,
            source,
            count,
        });
    }

    fn reconcile_after_event_removal(&mut self) {
        let mut still_amb = Vec::with_capacity(self.ambiguous.len());
        for a in self.ambiguous.drain(..) {
            if self.pouch_events.iter().any(|e| e.epoch > a.enter_epoch) {
                still_amb.push(a);
            } else if !self.certain_hand.contains(&a.card) {
                self.certain_hand.push(a.card);
            }
        }
        self.ambiguous = still_amb;
        let events = &self.pouch_events;
        self.certain_pouched.retain(|cp| {
            events
                .iter()
                .any(|e| e.epoch > cp.enter_epoch && e.epoch <= cp.max_epoch)
        });
    }

    fn record_pouch_release(&mut self, source: CardId, cards: &[CardId]) {
        self.pouch_events
            .retain(|e| e.source != PouchSource::Marine(source));
        for &c in cards {
            self.remove_card(c);
        }
        self.reconcile_after_event_removal();
    }

    fn record_store_return(&mut self, remaining_stored: u8) {
        // Any `certain_pouched` card that could have lived in a Plan 11 `stored_cards` bucket
        // might now have returned face-down to `opp.hand` -> demote to `ambiguous`!
        let events = &self.pouch_events;
        let mut kept_cp = Vec::with_capacity(self.certain_pouched.len());
        for cp in self.certain_pouched.drain(..) {
            let could_be_stored = events.iter().any(|e| {
                e.source == PouchSource::Plan11Stored
                    && e.epoch > cp.enter_epoch
                    && e.epoch <= cp.max_epoch
            });
            if could_be_stored {
                if !self.ambiguous.iter().any(|a| a.card == cp.card) {
                    self.ambiguous.push(AmbiguousCard {
                        card: cp.card,
                        enter_epoch: cp.enter_epoch,
                    });
                }
            } else {
                kept_cp.push(cp);
            }
        }
        self.certain_pouched = kept_cp;

        if remaining_stored == 0 {
            self.pouch_events
                .retain(|e| e.source != PouchSource::Plan11Stored);
        } else if let Some(pos) = self
            .pouch_events
            .iter()
            .position(|e| e.source == PouchSource::Plan11Stored && e.count > 0)
        {
            // Remove the EARLIEST Plan11Stored epoch so the latest epoch remains alive,
            // preventing a card taken between two stores from being falsely promoted to
            // `certain_hand` when the earlier-stored card is returned first!
            self.pouch_events[pos].count -= 1;
            if self.pouch_events[pos].count == 0 {
                self.pouch_events.remove(pos);
            }
        }
        self.reconcile_after_event_removal();
    }

    fn record_reveal_all_hand(&mut self, cards: &[CardId]) {
        let reveal_epoch = self.pouch_epoch;
        for a in self.ambiguous.drain(..) {
            if !cards.contains(&a.card)
                && self
                    .pouch_events
                    .iter()
                    .any(|e| e.epoch > a.enter_epoch && e.epoch <= reveal_epoch)
                && !self.certain_pouched.iter().any(|cp| cp.card == a.card)
            {
                self.certain_pouched.push(CertainPouchedCard {
                    card: a.card,
                    enter_epoch: a.enter_epoch,
                    max_epoch: reveal_epoch,
                });
            }
        }
        self.certain_pouched.retain(|cp| !cards.contains(&cp.card));
        self.certain_hand.clear();
        for &c in cards {
            if !self.certain_hand.contains(&c) {
                self.certain_hand.push(c);
            }
        }
    }

    pub fn sanitized_public_hand(&self, data: &GameData) -> Vec<CardId> {
        let mut out = Vec::with_capacity(self.certain_hand.len() + self.ambiguous.len());
        out.extend_from_slice(&self.certain_hand);
        for a in &self.ambiguous {
            out.push(a.card);
        }
        out.sort_by_key(|&c| data.lex_rank(c));
        out.dedup();
        out
    }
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

/// Strictly 0-bit zero-leak per-seat tracker of all public + actor-observable card deductions
/// across `2..=4` players.
#[derive(Clone, Debug)]
pub struct PublicKnowledgeTracker {
    pub actor: u8,
    pub n_players: u8,
    /// Per-seat opponent tracking indexed by seat `0..MAX_PLAYERS` (`opps[actor]` stays empty).
    pub opps: [OppKnowledge; MAX_PLAYERS],
    /// Revealed `search_deck` misses currently known to sit at the bottom of `state.deck`.
    pub search_deck_bottom_misses: Vec<BottomMissBlock>,
    /// Actor's own `DiscardFinal` card(s) sitting at known depth in `state.final_deck`.
    pub self_discarded_final_bottom: SmallVec<[FinalBottomEntry; 2]>,
    /// Actor's own `AbResist` / `MarineAdapt` discarded final card(s) sitting in `state.final_discard`.
    pub self_discarded_final_pile: SmallVec<[CardId; 4]>,
    /// Exact 2 action-card variants `actor` passed in ActionDraft Round 1.
    pub draft_passed_r1: SmallVec<[ActionCardVariant; 3]>,
    /// Exact 1 action-card variant `actor` passed in ActionDraft Round 2.
    pub draft_passed_r2: SmallVec<[ActionCardVariant; 3]>,
}

impl PublicKnowledgeTracker {
    pub fn new(actor: u8) -> Self {
        Self::new_for_players(actor, (actor + 1).max(2))
    }

    pub fn new_for_players(actor: u8, n_players: u8) -> Self {
        debug_assert!((2..=MAX_PLAYERS as u8).contains(&n_players));
        debug_assert!(actor < n_players);
        Self {
            actor,
            n_players,
            opps: std::array::from_fn(|_| OppKnowledge::default()),
            search_deck_bottom_misses: Vec::new(),
            self_discarded_final_bottom: SmallVec::new(),
            self_discarded_final_pile: SmallVec::new(),
            draft_passed_r1: SmallVec::new(),
            draft_passed_r2: SmallVec::new(),
        }
    }

    pub fn observe_all(&mut self, events: &[PublicEvent]) {
        for ev in events {
            self.observe(ev);
        }
    }

    pub fn observe(&mut self, ev: &PublicEvent) {
        match ev {
            PublicEvent::PublicToHand { player, card } => {
                let s = *player as usize;
                for (other, ok) in self.opps.iter_mut().enumerate() {
                    if other != s {
                        ok.remove_card(*card);
                    }
                }
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].add_certain_hand(*card);
                }
            }
            PublicEvent::PublicLeaveHand { player, card } => {
                let s = *player as usize;
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].remove_card(*card);
                }
            }
            PublicEvent::PilferTransfer {
                thief,
                victim,
                card,
                public,
            } => {
                let t = *thief as usize;
                let v = *victim as usize;
                if *public {
                    // Base game: card revealed face-up to all seats!
                    if *victim != self.actor && v < MAX_PLAYERS {
                        self.opps[v].remove_card(*card);
                    }
                    if *thief != self.actor && t < MAX_PLAYERS {
                        self.opps[t].add_certain_hand(*card);
                    }
                } else if *victim == self.actor && *thief != self.actor && t < MAX_PLAYERS {
                    // Marine: actor saw which own card was stolen by `thief`!
                    self.opps[t].add_certain_hand(*card);
                } else if *thief == self.actor && *victim != self.actor && v < MAX_PLAYERS {
                    // Marine: actor saw which card they stole from `victim`!
                    self.opps[v].remove_card(*card);
                } else if *thief != self.actor && *victim != self.actor && v < MAX_PLAYERS {
                    // Marine 3P/4P: blind pilfer between two opponents — actor did NOT see which
                    // card moved from `victim.hand` to `thief.hand`. Conservatively clear `victim`'s
                    // hand/ambiguous claims (preserving `certain_pouched`) -> 0-bit leak & Hall-safe!
                    self.opps[v].certain_hand.clear();
                    self.opps[v].ambiguous.clear();
                }
            }
            PublicEvent::PouchTuck {
                player,
                source,
                count,
            } => {
                let s = *player as usize;
                if *player != self.actor && s < MAX_PLAYERS {
                    let src = match *source {
                        None => PouchSource::Tucked,
                        Some(cid) => PouchSource::Marine(cid),
                    };
                    self.opps[s].record_tuck(src, *count);
                }
            }
            PublicEvent::StoreCardTuck { player } => {
                let s = *player as usize;
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].record_tuck(PouchSource::Plan11Stored, 1);
                }
            }
            PublicEvent::StoreCardReturn {
                player,
                remaining_stored,
            } => {
                let s = *player as usize;
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].record_store_return(*remaining_stored);
                }
            }
            PublicEvent::PouchRelease {
                player,
                source,
                cards,
            } => {
                let s = *player as usize;
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].record_pouch_release(*source, cards);
                }
            }
            PublicEvent::RevealAllHand { player, cards } => {
                let s = *player as usize;
                for (other, ok) in self.opps.iter_mut().enumerate() {
                    if other != s {
                        for &c in cards {
                            ok.remove_card(c);
                        }
                    }
                }
                if *player != self.actor && s < MAX_PLAYERS {
                    self.opps[s].record_reveal_all_hand(cards);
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

    /// Canonically sorted sanitized `public_hand` for opponent seat `seat` (`certain_hand ∪ ambiguous`),
    /// strictly excluding played/discarded/reshuffled ghost cards and cards proven pouched/stored.
    pub fn sanitized_public_hand_for(&self, seat: usize, data: &GameData) -> Vec<CardId> {
        if seat >= MAX_PLAYERS || seat as u8 == self.actor {
            return Vec::new();
        }
        self.opps[seat].sanitized_public_hand(data)
    }

    /// Backward-compatible 2P helper returning sanitized `public_hand` for `1 - self.actor`.
    pub fn sanitized_public_hand(&self, data: &GameData) -> Vec<CardId> {
        debug_assert!(self.n_players == 2 && self.actor < 2);
        self.sanitized_public_hand_for(1 - (self.actor as usize), data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;

    #[test]
    fn tracker_pouch_reveal_release_plan11_and_3p_pilfer() {
        let gd = game_data();
        let c1 = gd.initial_marine_deck_base[0];
        let c2 = gd.initial_marine_deck_base[1];
        let c3 = gd.initial_marine_deck_base[2];
        let c4 = gd.initial_marine_deck_base[3];
        let src1 = gd.special.c401;
        let src2 = gd.initial_marine_deck_base[10];
        let f1 = gd.initial_final_deck[0];
        let f2 = gd.initial_final_deck[1];

        let mut pk = PublicKnowledgeTracker::new_for_players(0, 4);
        // Seat 1 takes c1 publicly, then pouches 1 into src1 (epoch 1)
        pk.observe(&PublicEvent::PublicToHand { player: 1, card: c1 });
        assert_eq!(pk.opps[1].certain_hand, vec![c1]);
        pk.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src1),
            count: 1,
        });
        assert!(pk.opps[1].certain_hand.is_empty());
        assert_eq!(
            pk.opps[1].ambiguous,
            vec![AmbiguousCard {
                card: c1,
                enter_epoch: 0
            }]
        );
        // Seat 1 takes c2 publicly, then reveals hand = [c2, c3] -> c1 proven pouched in (0, 1]!
        pk.observe(&PublicEvent::PublicToHand { player: 1, card: c2 });
        pk.observe(&PublicEvent::RevealAllHand {
            player: 1,
            cards: vec![c2, c3],
        });
        assert_eq!(pk.opps[1].certain_pouched.len(), 1);
        assert_eq!(pk.opps[1].certain_pouched[0].card, c1);
        assert!(!pk.sanitized_public_hand_for(1, gd).contains(&c1));
        assert!(pk.sanitized_public_hand_for(1, gd).contains(&c2));
        assert!(pk.sanitized_public_hand_for(1, gd).contains(&c3));

        // Second pouch into src2 (epoch 2), then release revealing c3 -> promotes c2 back to certain_hand!
        pk.observe(&PublicEvent::PouchTuck {
            player: 1,
            source: Some(src2),
            count: 1,
        });
        pk.observe(&PublicEvent::PouchRelease {
            player: 1,
            source: src2,
            cards: vec![c3],
        });
        assert_eq!(pk.opps[1].certain_hand, vec![c2]);
        assert!(pk.opps[1].ambiguous.is_empty());

        // Plan 11 stored_cards on Seat 2: take c4 publicly -> StoreCardTuck -> RevealAllHand([]) -> StoreCardReturn(0) -> c4 back in certain_hand!
        pk.observe(&PublicEvent::PublicToHand { player: 2, card: c4 });
        pk.observe(&PublicEvent::StoreCardTuck { player: 2 });
        assert!(pk.opps[2].certain_hand.is_empty());
        assert_eq!(pk.opps[2].ambiguous.len(), 1);
        pk.observe(&PublicEvent::RevealAllHand {
            player: 2,
            cards: vec![],
        });
        assert_eq!(pk.opps[2].certain_pouched.len(), 1);
        assert_eq!(pk.opps[2].certain_pouched[0].card, c4);
        pk.observe(&PublicEvent::StoreCardReturn {
            player: 2,
            remaining_stored: 0,
        });
        assert!(pk.opps[2].certain_pouched.is_empty());
        assert_eq!(pk.opps[2].certain_hand, vec![c4]);

        // Multi-store regression on Seat 2: store #1 -> take c5 publicly -> store #2 ->
        // return 1 (remaining_stored=1) MUST keep c5 ambiguous (NOT falsely promote to certain_hand)!
        let c5 = gd.initial_marine_deck_base[4];
        pk.observe(&PublicEvent::StoreCardTuck { player: 2 });
        pk.observe(&PublicEvent::PublicToHand { player: 2, card: c5 });
        pk.observe(&PublicEvent::StoreCardTuck { player: 2 });
        pk.observe(&PublicEvent::StoreCardReturn {
            player: 2,
            remaining_stored: 1,
        });
        assert!(!pk.opps[2].certain_hand.contains(&c5));
        assert!(pk.opps[2].ambiguous.iter().any(|a| a.card == c5));
        pk.observe(&PublicEvent::StoreCardReturn {
            player: 2,
            remaining_stored: 0,
        });
        assert!(pk.opps[2].certain_hand.contains(&c5));
        assert!(pk.opps[2].ambiguous.is_empty());

        // 4P blind Marine PilferTransfer (seat 3 steals from seat 2): seat 2's hand knowledge cleared safely!
        pk.observe(&PublicEvent::PilferTransfer {
            thief: 3,
            victim: 2,
            card: c4,
            public: false,
        });
        assert!(pk.opps[2].certain_hand.is_empty());
        assert!(pk.opps[3].certain_hand.is_empty());

        // Base-game public PilferTransfer (seat 3 steals c2 from seat 1): moves publicly seat 1 -> seat 3!
        pk.observe(&PublicEvent::PilferTransfer {
            thief: 3,
            victim: 1,
            card: c2,
            public: true,
        });
        assert!(!pk.opps[1].certain_hand.contains(&c2));
        assert_eq!(pk.opps[3].certain_hand, vec![c2]);

        // Zone 5 draw-through invalidation
        pk.observe(&PublicEvent::FinalDiscardToBottom {
            player: 0,
            card: f1,
            final_deck_len_after: 3,
        });
        pk.observe(&PublicEvent::FinalDiscardToPile {
            player: 0,
            cards: vec![f2],
        });
        pk.observe(&PublicEvent::FinalDiscardToBottom {
            player: 3,
            card: gd.initial_final_deck[2],
            final_deck_len_after: 4,
        });
        assert_eq!(pk.self_discarded_final_bottom.len(), 1);
        pk.observe(&PublicEvent::FinalDeckPopped);
        pk.observe(&PublicEvent::FinalDeckPopped);
        pk.observe(&PublicEvent::FinalDeckPopped);
        assert!(pk.self_discarded_final_bottom.is_empty());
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
                emit_if(false, || PublicEvent::PublicToHand {
                    player: 1,
                    card: c1,
                });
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
