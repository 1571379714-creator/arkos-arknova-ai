//! Strictly public, sidecar per-seat action-history tracker (`PUB_HISTORY_DIM = 128`) for
//! Plan 1 (`BeliefNet V2 + Opponent Next-Turn Intent`).
//!
//! Zero-Leak & Oracle-Parity Guarantees:
//! - Adds ZERO fields to `GameState` or `Player` -> guaranteed `0.00e+00` Oracle parity diff!
//! - Completely ignores opening hidden frames (`ActionDraft`, `DraftRound`, `SetupKeep`) where
//!   `state.display`, opening hands, and action-draft packets are hidden.
//! - NEVER inspects `hand`, `final_cards`, `deck`, `final_deck`, `final_discard`, `tucked`,
//!   `marine_pouches`, `stored_cards`, `rng`, or `action_draft`!
//! - Encodes strictly public observables (`ActionKey` public decisions, post-opening `display`,
//!   `zoo_cards`, face-up `discard`, `appeal`, `conservation`, `break_pos`, `reputation`,
//!   `turns_taken`, `final_card_discarded`) -> 0-bit invariant to all 6 hidden zones!

use crate::data::GameData;
use crate::ids::{ActionKind, CardId, N_PLAYERS};
use crate::state::{ActionKey, Frame, GameState, ProjectTarget};
use crate::tables as T;

/// Fixed feature dimension of the public opponent history vector.
pub const PUB_HISTORY_DIM: usize = 128;

/// Number of most recent opponent `Frame::Turn` events retained in the ring buffer.
const RECENT_K: usize = 8;

/// Lightweight, stack-allocated (`Copy`), strictly public pre-step snapshot (~128 bytes, ~15ns).
/// Allows `PpoVecEnv` and `MacroH2HRunner` to record public history with ZERO `GameState::clone()`.
#[derive(Copy, Clone, Debug)]
pub struct PublicPreSnap {
    pub is_opening_hidden: bool,
    pub is_turn: bool,
    pub is_cards_upgraded: bool,
    pub is_take_card: bool,
    pub is_break_limit_discard: bool,
    pub is_break_phase: bool,
    pub is_hand_discard_frame: bool,
    pub is_upgrade_or_worker: bool,
    pub is_act_sponsors: bool,
    pub display: [Option<CardId>; T::DISPLAY_SIZE],
    pub rep_folders: usize,
    pub slot_strengths: [i32; 5],
    pub appeal: [i32; N_PLAYERS],
    pub conservation: [i32; N_PLAYERS],
    pub actor_zoo_len: usize,
    pub actor_support_len: usize,
    pub discard_len: usize,
    pub break_pos: i32,
}

impl PublicPreSnap {
    /// Capture strictly public pre-step observables for `actor`.
    /// Never reads any hidden zone (`hand`, `deck`, `final_cards`, `tucked`, `pouches`, `rng`).
    #[inline]
    pub fn capture(pre: &GameState, actor: u8) -> Self {
        let top = pre.stack.last();
        let is_opening_hidden = matches!(
            top,
            Some(Frame::ActionDraft { .. } | Frame::DraftRound { .. } | Frame::SetupKeep { .. })
        );
        // Strictly hide opening frames (display & action-card slots are not yet revealed/assigned!)
        if is_opening_hidden {
            return Self {
                is_opening_hidden: true,
                is_turn: false,
                is_cards_upgraded: false,
                is_take_card: false,
                is_break_limit_discard: false,
                is_break_phase: false,
                is_hand_discard_frame: false,
                is_upgrade_or_worker: false,
                is_act_sponsors: false,
                display: [None; T::DISPLAY_SIZE],
                rep_folders: 0,
                slot_strengths: [1; 5],
                appeal: [0; N_PLAYERS],
                conservation: [0; N_PLAYERS],
                actor_zoo_len: 0,
                actor_support_len: 0,
                discard_len: 0,
                break_pos: 0,
            };
        }
        let is_turn = matches!(top, Some(Frame::Turn { .. }));
        let is_cards_upgraded = matches!(
            top,
            Some(Frame::ActCards {
                upgraded: true,
                ..
            })
        );
        let is_take_card = matches!(top, Some(Frame::TakeCard { .. }));
        let is_break_limit_discard = matches!(
            top,
            Some(Frame::DiscardHand { limit: Some(_), .. })
        );
        let is_break_phase = is_break_limit_discard
            || pre.stack.iter().any(|f| {
                matches!(
                    f,
                    Frame::Break { .. }
                        | Frame::TokenBreakOrder { .. }
                        | Frame::BreakIncomeEntry { .. }
                )
            });
        let is_hand_discard_frame = matches!(top, Some(Frame::DiscardHand { .. }));
        let is_upgrade_or_worker = matches!(top, Some(Frame::UpgradeOrWorker { .. }));
        let is_act_sponsors = matches!(top, Some(Frame::ActSponsors { .. }));

        let seat = (actor as usize).min(pre.players.len().saturating_sub(1));
        let pl = &pre.players[seat];
        let mut slot_strengths = [1i32; 5];
        if is_turn && pl.slots.len() == 5 {
            for ak in ActionKind::ALL {
                slot_strengths[ak.idx()] = pl.slot_strength(ak);
            }
        }
        let mut appeal = [0i32; N_PLAYERS];
        let mut conservation = [0i32; N_PLAYERS];
        for (i, p) in pre.players.iter().take(N_PLAYERS).enumerate() {
            appeal[i] = p.appeal;
            conservation[i] = p.conservation;
        }
        Self {
            is_opening_hidden: false,
            is_turn,
            is_cards_upgraded,
            is_take_card,
            is_break_limit_discard,
            is_break_phase,
            is_hand_discard_frame,
            is_upgrade_or_worker,
            is_act_sponsors,
            display: pre.display,
            rep_folders: T::reputation_folders(pl.reputation),
            slot_strengths,
            appeal,
            conservation,
            actor_zoo_len: pl.zoo_cards.len(),
            actor_support_len: pl.support_history.len(),
            discard_len: pre.discard.len(),
            break_pos: pre.break_pos,
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct TurnEvent {
    action_idx: u8, // 0..5
    strength: f32,
    appeal_delta: f32,
    cons_delta: f32,
}

#[derive(Clone, Debug, Default)]
struct SeatHistory {
    action_counts: [u32; 5],
    total_turn_actions: u32,
    x_token_spends: u32,
    break_pushes: u32,
    sponsor_x_cash: u32,
    display_takes: u32,
    blind_draw_skips: u32,
    break_discards: u32,
    projects_supported: u32,
    took_2cp_worker: bool,
    any_public_action: bool,
    pref_tags: [f32; 16],
    last_played_or_taken_mask: u16,
    last_discarded_or_skipped_mask: u16,
    recent_turns: [TurnEvent; RECENT_K],
    recent_len: usize,
}

impl SeatHistory {
    #[inline]
    fn add_mask_pref(&mut self, mask: u16, delta: f32) {
        let mut rem = mask;
        while rem != 0 {
            let b = rem.trailing_zeros() as usize;
            self.pref_tags[b] += delta;
            rem &= rem - 1;
        }
    }

    #[inline]
    fn push_turn(&mut self, ev: TurnEvent) {
        // Shift right so slot 0 is ALWAYS the most recent Turn event
        for i in (1..RECENT_K).rev() {
            self.recent_turns[i] = self.recent_turns[i - 1];
        }
        self.recent_turns[0] = ev;
        if self.recent_len < RECENT_K {
            self.recent_len += 1;
        }
    }
}

/// Strictly public sidecar action-history tracker (per-seat, 0-bit Zero-Leak, 0 `GameState` edits).
#[derive(Clone, Debug)]
pub struct PublicHistoryTracker {
    seats: [SeatHistory; N_PLAYERS],
    /// Seat whose `Frame::Turn` is currently resolving (used to accumulate full-turn public
    /// `appeal` & `conservation` deltas across multi-frame sub-actions).
    active_turn_seat: Option<usize>,
}

impl Default for PublicHistoryTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicHistoryTracker {
    pub fn new() -> Self {
        Self {
            seats: std::array::from_fn(|_| SeatHistory::default()),
            active_turn_seat: None,
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.seats {
            *s = SeatHistory::default();
        }
        self.active_turn_seat = None;
    }

    /// Record one public transition `(pre, act, post)` by `actor`.
    /// Strictly ignores opening hidden frames (`ActionDraft / DraftRound / SetupKeep`) and NEVER
    /// accesses any hidden zone.
    pub fn record_public_action(
        &mut self,
        actor: u8,
        pre: &GameState,
        act: &ActionKey,
        post: &GameState,
        data: &GameData,
    ) {
        let snap = PublicPreSnap::capture(pre, actor);
        self.record_public_action_snap(actor, &snap, act, post, data);
    }

    /// Zero-clone fast path using a pre-captured strictly public `PublicPreSnap`.
    pub fn record_public_action_snap(
        &mut self,
        actor: u8,
        pre: &PublicPreSnap,
        act: &ActionKey,
        post: &GameState,
        data: &GameData,
    ) {
        if pre.is_opening_hidden {
            return;
        }
        let seat = actor as usize;
        if seat >= N_PLAYERS || seat >= post.players.len() {
            return;
        }

        // RT-84: Break-phase frames (Break / TokenBreakOrder / BreakIncomeEntry / break limit discard)
        // must NEVER bleed their public appeal/conservation income into the previous turn's recent_turns[0].
        if pre.is_break_phase {
            self.active_turn_seat = None;
        }

        // Accumulate public appeal/conservation deltas onto active turn's ring slot 0 BEFORE
        // starting a new Turn event (or on sub-steps within the same turn).
        if !pre.is_turn {
            if let Some(ts) = self.active_turn_seat {
                if ts < N_PLAYERS && ts < post.players.len() && self.seats[ts].recent_len > 0 {
                    let da = (post.players[ts].appeal - pre.appeal[ts]) as f32;
                    let dc = (post.players[ts].conservation - pre.conservation[ts]) as f32;
                    self.seats[ts].recent_turns[0].appeal_delta += da;
                    self.seats[ts].recent_turns[0].cons_delta += dc;
                }
            }
        }

        let sh = &mut self.seats[seat];
        sh.any_public_action = true;

        // 1. Frame::Turn macro actions
        if pre.is_turn {
            match *act {
                ActionKey::Act { action, x, .. } => {
                    let aidx = action.idx();
                    sh.action_counts[aidx] += 1;
                    sh.total_turn_actions += 1;
                    if x > 0 {
                        sh.x_token_spends += 1;
                    }
                    let eff_str = (pre.slot_strengths[aidx] + x).clamp(1, 7) as f32;
                    let da = (post.players[seat].appeal - pre.appeal[seat]) as f32;
                    let dc = (post.players[seat].conservation - pre.conservation[seat]) as f32;
                    sh.push_turn(TurnEvent {
                        action_idx: aidx as u8,
                        strength: eff_str,
                        appeal_delta: da,
                        cons_delta: dc,
                    });
                    self.active_turn_seat = Some(seat);
                }
                ActionKey::XToken(_) => {
                    // RT-84: ActionKey::XToken gains +1 X-token (returns action card to slot 1);
                    // it does NOT spend an X-token!
                    sh.total_turn_actions += 1;
                    self.active_turn_seat = None;
                }
                _ => {}
            }
        }
        if post.stack.iter().any(|f| {
            matches!(
                f,
                Frame::Break { .. }
                    | Frame::TokenBreakOrder { .. }
                    | Frame::BreakIncomeEntry { .. }
            )
        }) {
            self.active_turn_seat = None;
        }
        let sh = &mut self.seats[seat];

        // 2. Voluntary break push & Sponsors(X) cash
        let break_advanced = post.break_pos > pre.break_pos
            || (post.break_pos < pre.break_pos && matches!(act, ActionKey::Act { action: ActionKind::Cards, .. } | ActionKey::SponsorMoneyMode | ActionKey::Break));
        if break_advanced
            && (matches!(
                act,
                ActionKey::Act {
                    action: ActionKind::Cards,
                    ..
                } | ActionKey::SponsorMoneyMode
                    | ActionKey::Break
            ) || pre.is_act_sponsors)
        {
            sh.break_pushes += 1;
        }
        if matches!(act, ActionKey::SponsorMoneyMode)
            || (pre.is_act_sponsors && matches!(act, ActionKey::Break))
        {
            sh.sponsor_x_cash += 1;
        }

        // 3. 2-CP worker taken (UpgradeOrWorker -> Worker)
        if pre.is_upgrade_or_worker && matches!(act, ActionKey::Worker) {
            sh.took_2cp_worker = true;
        }

        // 4. Projects supported (strictly public support_history growth)
        let post_supp = post.players[seat].support_history.len();
        if post_supp > pre.actor_support_len {
            sh.projects_supported += (post_supp - pre.actor_support_len) as u32;
        }

        // 5. Revealed 16-tag preferences from Display Take / Snap / Blind Deck Draw
        let mut played_from_display = false;
        match *act {
            ActionKey::Display(idx)
            | ActionKey::TakeFolder(idx)
            | ActionKey::TakeSmall(idx) => {
                let idx_u = idx as usize;
                if let Some(c_taken) = pre.display.get(idx_u).copied().flatten() {
                    let m = data.card_belief_tag_mask(c_taken);
                    sh.add_mask_pref(m, 1.0);
                    if m != 0 {
                        sh.last_played_or_taken_mask = m;
                    }
                    sh.display_takes += 1;
                    // Penalize unchosen display cards within public reputation range
                    for (j, slot) in pre
                        .display
                        .iter()
                        .enumerate()
                        .take(pre.rep_folders.min(T::DISPLAY_SIZE))
                    {
                        if j != idx_u {
                            if let Some(c_skip) = *slot {
                                sh.add_mask_pref(data.card_belief_tag_mask(c_skip), -0.20);
                            }
                        }
                    }
                }
            }
            ActionKey::Snap(idx) | ActionKey::SponsorDiscardSnap(_, Some(idx)) => {
                let idx_u = idx as usize;
                if let Some(c_taken) = pre.display.get(idx_u).copied().flatten() {
                    let m = data.card_belief_tag_mask(c_taken);
                    sh.add_mask_pref(m, 1.0);
                    if m != 0 {
                        sh.last_played_or_taken_mask = m;
                    }
                    sh.display_takes += 1;
                    // Snap sees ALL 6 display slots
                    for (j, slot) in pre.display.iter().enumerate() {
                        if j != idx_u {
                            if let Some(c_skip) = *slot {
                                sh.add_mask_pref(data.card_belief_tag_mask(c_skip), -0.20);
                            }
                        }
                    }
                }
            }
            ActionKey::SnapTwo(i, j) => {
                let iu = i as usize;
                let ju = j as usize;
                let mut taken_union = 0u16;
                for &idx_u in &[iu, ju] {
                    if let Some(c_taken) = pre.display.get(idx_u).copied().flatten() {
                        let m = data.card_belief_tag_mask(c_taken);
                        sh.add_mask_pref(m, 1.0);
                        taken_union |= m;
                        sh.display_takes += 1;
                    }
                }
                if taken_union != 0 {
                    sh.last_played_or_taken_mask = taken_union;
                }
                for (k, slot) in pre.display.iter().enumerate() {
                    if k != iu && k != ju {
                        if let Some(c_skip) = *slot {
                            sh.add_mask_pref(data.card_belief_tag_mask(c_skip), -0.20);
                        }
                    }
                }
            }
            ActionKey::SponsorPlayDisplay { folder, .. }
            | ActionKey::AnimalPlay {
                target: ProjectTarget::Folder(folder),
                ..
            }
            | ActionKey::ProjectSupport {
                target: ProjectTarget::Folder(folder),
                ..
            } => {
                let fu = folder as usize;
                if let Some(c_taken) = pre.display.get(fu).copied().flatten() {
                    let m = data.card_belief_tag_mask(c_taken);
                    sh.add_mask_pref(m, 1.0);
                    if m != 0 {
                        sh.last_played_or_taken_mask = m;
                    }
                    sh.display_takes += 1;
                    played_from_display = true;
                }
            }
            ActionKey::Deck if pre.is_cards_upgraded || pre.is_take_card => {
                // Blind deck draw while legal display cards were available within reputation range!
                let mut skip_union = 0u16;
                let mut any_in_range = false;
                for slot in pre.display.iter().take(pre.rep_folders.min(T::DISPLAY_SIZE)) {
                    if let Some(c_skip) = *slot {
                        any_in_range = true;
                        let m = data.card_belief_tag_mask(c_skip);
                        sh.add_mask_pref(m, -0.25);
                        skip_union |= m;
                    }
                }
                if any_in_range {
                    sh.blind_draw_skips += 1;
                    if skip_union != 0 {
                        sh.last_discarded_or_skipped_mask = skip_union;
                    }
                }
            }
            _ => {}
        }

        // 6. Publicly played zoo cards (Animal / Sponsor entering face-up `zoo_cards`)
        let post_zoo_len = post.players[seat].zoo_cards.len();
        if !played_from_display && post_zoo_len > pre.actor_zoo_len {
            let mut play_union = 0u16;
            for &cid in &post.players[seat].zoo_cards[pre.actor_zoo_len..post_zoo_len] {
                let m = data.card_belief_tag_mask(cid);
                sh.add_mask_pref(m, 0.50);
                play_union |= m;
            }
            if play_union != 0 {
                sh.last_played_or_taken_mask = play_union;
            }
        }

        // 7. Public face-up hand discards (`post.discard` growth caused by a hand-discard action;
        //    strictly NEVER reads `DiscardFinal`, `Tuck`, or `StoreCard`!)
        let is_voluntary_hand_discard = pre.is_hand_discard_frame
            || matches!(
                act,
                ActionKey::Discard(_)
                    | ActionKey::DiscardHand(_)
                    | ActionKey::Act {
                        discard: Some(_),
                        ..
                    }
                    | ActionKey::SponsorDiscardMoney(_)
                    | ActionKey::SponsorDiscardCoupon(_)
                    | ActionKey::SponsorDiscardPlay(_, _)
                    | ActionKey::SponsorDiscardSnap(_, _)
                    | ActionKey::DiscardPerson(_)
                    | ActionKey::Sell(_)
                    | ActionKey::Harbor(_)
                    | ActionKey::Glide(_)
            );
        if is_voluntary_hand_discard && post.discard.len() > pre.discard_len {
            let mut disc_union = 0u16;
            for &cid in &post.discard[pre.discard_len..] {
                let m = data.card_belief_tag_mask(cid);
                sh.add_mask_pref(m, -0.40);
                disc_union |= m;
            }
            if disc_union != 0 {
                sh.last_discarded_or_skipped_mask = disc_union;
            }
            if pre.is_break_limit_discard {
                sh.break_discards += (post.discard.len() - pre.discard_len) as u32;
            }
        }
    }

    /// Encode the 128-dim strictly public opponent history vector from `actor`'s perspective.
    /// In 2P: encodes `opp = 1 - actor`. In multi-seat: encodes primary opponent `(actor + 1) % n_p`.
    /// Guaranteed 0-bit invariant to all 6 hidden zones of `state`!
    pub fn encode_for_actor(&self, actor: u8, state: &GameState, out: &mut [f32; PUB_HISTORY_DIM]) {
        out.fill(0.0);
        let n_p = state.n_players().min(N_PLAYERS);
        if n_p < 2 {
            return;
        }
        let opp = ((actor as usize) + 1) % n_p;
        let h = &self.seats[opp];
        let pl = &state.players[opp];

        // [0..16]: Cumulative opponent public action profile
        let tot = h.total_turn_actions.max(1) as f32;
        for i in 0..5 {
            out[i] = (h.action_counts[i] as f32) / tot;
        }
        out[5] = ((h.x_token_spends as f32) / tot).clamp(0.0, 2.0);
        out[6] = ((h.break_pushes as f32) / tot).clamp(0.0, 2.0);
        out[7] = ((h.sponsor_x_cash as f32) / tot).clamp(0.0, 1.0);
        out[8] = ((h.display_takes as f32) / 10.0).clamp(0.0, 2.0);
        out[9] = ((h.blind_draw_skips as f32) / 10.0).clamp(0.0, 2.0);
        out[10] =
            ((h.projects_supported as f32) / (h.action_counts[3].max(1) as f32)).clamp(0.0, 2.0);
        out[11] = ((h.break_discards as f32) / 10.0).clamp(0.0, 2.0);
        out[12] = if h.took_2cp_worker { 1.0 } else { 0.0 };
        out[13] = if state.final_card_discarded { 1.0 } else { 0.0 };
        out[14] = ((pl.turns_taken as f32) / 35.0).clamp(0.0, 2.0);
        out[15] = if h.total_turn_actions > 0 || h.any_public_action {
            1.0
        } else {
            0.0
        };

        // [16..32]: Revealed 16-tag preference
        for b in 0..16 {
            out[16 + b] = (h.pref_tags[b] / 4.0).tanh();
        }

        // [32..48]: last_played_or_taken_mask expanded to 16 floats
        for b in 0..16 {
            out[32 + b] = if ((h.last_played_or_taken_mask >> b) & 1) != 0 {
                1.0
            } else {
                0.0
            };
        }

        // [48..64]: last_discarded_or_skipped_mask expanded to 16 floats
        for b in 0..16 {
            out[48 + b] = if ((h.last_discarded_or_skipped_mask >> b) & 1) != 0 {
                1.0
            } else {
                0.0
            };
        }

        // [64..128]: Recent K=8 opponent Frame::Turn events x 8 floats (slot 0 = most recent)
        for (k, ev) in h
            .recent_turns
            .iter()
            .enumerate()
            .take(h.recent_len.min(RECENT_K))
        {
            let base = 64 + k * 8;
            let aidx = (ev.action_idx as usize).min(4);
            out[base + aidx] = 1.0;
            out[base + 5] = (ev.strength / 5.0).clamp(0.0, 2.0);
            out[base + 6] = (ev.appeal_delta / 10.0).clamp(-1.0, 2.0);
            out[base + 7] = (ev.cons_delta / 4.0).clamp(-1.0, 2.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;
    use crate::engine;
    use crate::ids::MapId;
    use crate::rng::GameRng;

    #[test]
    fn public_history_zero_leak_all_6_hidden_zones_and_opening_guard() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(20266101, MapId::Map0, gd, false);
        let mut hist = PublicHistoryTracker::new();

        // 1. Opening phase (ActionDraft + SetupKeep): tracker MUST ignore hidden opening steps!
        for _ in 0..8 {
            let actor = engine::to_move(&st);
            let opts = engine::legal_options(&st, gd);
            let pre = st.clone();
            engine::step_trusted(&mut st, &opts[0], gd);
            hist.record_public_action(actor, &pre, &opts[0], &st, gd);
        }
        let mut enc_open = [0.0f32; PUB_HISTORY_DIM];
        hist.encode_for_actor(0, &st, &mut enc_open);
        assert!(
            enc_open.iter().all(|&x| x == 0.0),
            "PublicHistoryTracker must remain all-zero after hidden ActionDraft/SetupKeep!"
        );

        // 2. Play 40 mid-game steps and verify 0-bit invariance under scrambling all 6 hidden zones!
        let mut rng = GameRng::fast(20266102);
        for _ in 0..40 {
            if st.over {
                break;
            }
            let actor = engine::to_move(&st);
            let opts = engine::legal_options(&st, gd);
            if opts.is_empty() {
                break;
            }
            let pick = rng.randrange(opts.len());
            let pre = st.clone();
            engine::step_trusted(&mut st, &opts[pick], gd);
            hist.record_public_action(actor, &pre, &opts[pick], &st, gd);
        }
        // Populate tucked, marine pouches, final_discard, and scramble all 6 hidden zones on copy
        let actor = engine::to_move(&st);
        let opp = 1 - actor as usize;
        if let Some(t1) = st.deck.pop() {
            st.players[opp].tucked.push(t1);
        }
        if let (Some(p1), Some(p2)) = (st.deck.pop(), st.deck.pop()) {
            st.players[opp].add_pouch_cards(gd.special.c401, &[p1, p2]);
        }
        let mut scram = st.clone();
        scram.deck.reverse();
        scram.final_deck.reverse();
        scram.final_discard.reverse();
        scram.players[opp].hand.reverse();
        scram.players[opp].final_cards.reverse();
        scram.players[opp].tucked.reverse();
        let _ = scram.rng.randrange(1 << 20);

        let mut out_real = [0.0f32; PUB_HISTORY_DIM];
        let mut out_scram = [0.0f32; PUB_HISTORY_DIM];
        hist.encode_for_actor(actor, &st, &mut out_real);
        hist.encode_for_actor(actor, &scram, &mut out_scram);
        assert_eq!(out_real, out_scram, "encode_for_actor leaked hidden zone!");
        assert!(out_real.iter().all(|x| x.is_finite()));
        assert_eq!(out_real[15], 1.0, "valid_flag must be 1.0 after midgame actions");
    }

    #[test]
    fn public_history_revealed_display_preference_and_turn_ring() {
        let gd = game_data();
        let mut st = engine::new_game_with_map(20266103, MapId::Map0, gd, false);
        // Complete draft + setup
        for _ in 0..8 {
            let opts = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        let mut hist = PublicHistoryTracker::new();
        // Force seat 1 (opp of seat 0) to take a Turn (Cards) and snap a known display card!
        let c_taken = st.display[0].expect("display[0] occupied");
        let c_skip = st.display[1].expect("display[1] occupied");
        let m_taken = gd.card_belief_tag_mask(c_taken);
        let m_skip = gd.card_belief_tag_mask(c_skip);
        assert_ne!(m_taken, 0);

        // Synthetic public Turn(Cards) + Snap(0) on seat 1
        let pre_turn = st.clone();
        let mut post_turn = st.clone();
        post_turn.players[1].appeal += 5;
        post_turn.players[1].conservation += 2;
        post_turn.players[1].turns_taken += 1;
        hist.record_public_action(
            1,
            &pre_turn,
            &ActionKey::Act {
                action: ActionKind::Cards,
                x: 1,
                discard: None,
            },
            &post_turn,
            gd,
        );
        // Sub-step: Snap(0) while on ActCards
        let mut pre_snap = post_turn.clone();
        pre_snap.stack.push(Frame::ActCards {
            player: 1,
            draw: 1,
            discard: 0,
            may_snap: true,
            upgraded: false,
            drawn: 0,
            snap_count: 1,
            clever_cost: None,
        });
        let mut post_snap = pre_snap.clone();
        post_snap.display[0] = None;
        hist.record_public_action(1, &pre_snap, &ActionKey::Snap(0), &post_snap, gd);

        let mut out = [0.0f32; PUB_HISTORY_DIM];
        hist.encode_for_actor(0, &post_snap, &mut out);
        // Action rate: Cards (idx 2) == 1.0, x_token_rate (idx 5) == 1.0, display_takes (idx 8) == 0.1
        assert!((out[2] - 1.0).abs() < 1e-6);
        assert!((out[5] - 1.0).abs() < 1e-6);
        assert!((out[8] - 0.1).abs() < 1e-6);
        assert_eq!(out[15], 1.0);
        // Taken card's unique tags must have strictly positive pref_tags[16..32] & 1.0 in last_played_or_taken[32..48]
        for b in 0..16 {
            let in_t = ((m_taken >> b) & 1) != 0;
            let in_s = ((m_skip >> b) & 1) != 0;
            if in_t {
                assert_eq!(out[32 + b], 1.0);
                if !in_s {
                    assert!(out[16 + b] > 0.0, "taken-only tag {b} must have positive pref");
                }
            }
        }
        // Recent turn ring slot 0 [64..72]: Cards one-hot, appeal_delta=0.5, cons_delta=0.5
        assert_eq!(out[64 + 2], 1.0);
        assert!((out[64 + 6] - 0.5).abs() < 1e-5);
        assert!((out[64 + 7] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn public_history_rt84_xtoken_gain_animal_display_break_isolation() {
        use crate::state::{AnimalHousing, AnimalModifiers, AnimalPhase, AnimalPlayVerb};

        let gd = game_data();
        let mut st = engine::new_game_with_map(20266109, MapId::Map0, gd, false);
        for _ in 0..8 {
            let opts = engine::legal_options(&st, gd);
            engine::step_trusted(&mut st, &opts[0], gd);
        }
        let mut hist = PublicHistoryTracker::new();

        // 1. ActionKey::XToken gains +1 X-token and MUST NOT increment x_token_spends (out[5] == 0.0)
        hist.record_public_action(1, &st, &ActionKey::XToken(ActionKind::Build), &st, gd);
        let mut out = [0.0f32; PUB_HISTORY_DIM];
        hist.encode_for_actor(0, &st, &mut out);
        assert_eq!(out[5], 0.0, "XToken gain must NOT increment x_token_spends!");

        // 2. Turn(Animals) + AnimalPlay from display folder 0 MUST increment display_takes (out[8] == 0.1)
        let mut post_turn = st.clone();
        post_turn.players[1].appeal += 2;
        hist.record_public_action(
            1,
            &st,
            &ActionKey::Act {
                action: ActionKind::Animals,
                x: 0,
                discard: None,
            },
            &post_turn,
            gd,
        );
        let mut pre_ap = post_turn.clone();
        pre_ap.stack.push(Frame::ActAnimals {
            player: 1,
            remaining: 1,
            played: 0,
            phase: AnimalPhase::Play,
            all_small: false,
            upgraded: true,
            variant: 0,
            strength: 5,
        });
        let mut post_ap = pre_ap.clone();
        post_ap.display[0] = None;
        hist.record_public_action(
            1,
            &pre_ap,
            &ActionKey::AnimalPlay {
                verb: AnimalPlayVerb::PlayDisplay,
                target: ProjectTarget::Folder(0),
                housing: AnimalHousing::Building(0),
                modifiers: AnimalModifiers::default(),
            },
            &post_ap,
            gd,
        );
        hist.encode_for_actor(0, &post_ap, &mut out);
        assert!((out[8] - 0.1).abs() < 1e-6, "AnimalPlayDisplay must increment display_takes, got {}", out[8]);

        // 3. Break-phase appeal/cons income MUST NOT bleed into recent_turns[0] (stays at +2 -> 0.2)
        let mut pre_brk = post_ap.clone();
        pre_brk.stack.push(Frame::Break {
            player: 1,
            phase: 2,
            order: Default::default(),
        });
        let mut post_brk = pre_brk.clone();
        post_brk.players[1].appeal += 10;
        post_brk.players[1].conservation += 4;
        hist.record_public_action(1, &pre_brk, &ActionKey::Done, &post_brk, gd);
        hist.encode_for_actor(0, &post_brk, &mut out);
        assert!(
            (out[64 + 6] - 0.2).abs() < 1e-5 && out[64 + 7].abs() < 1e-5,
            "Break income bled into recent_turns[0]! appeal_d={}, cons_d={}",
            out[64 + 6],
            out[64 + 7]
        );
    }
}
