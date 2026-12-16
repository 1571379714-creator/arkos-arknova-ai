//! Cards action (`arknova/actions/cards_action.py`) with all 4 Marine Worlds action-card variants.

use crate::data::GameData;
use crate::effects as E;
use crate::ids::ActionKind;
use crate::state::{ActionKey, Frame, GameState};
use crate::tables as T;
use smallvec::SmallVec;

pub fn start(state: &mut GameState, p: u8, strength: i32, data: &GameData) {
    let upgraded = E::is_upgraded(state, p, ActionKind::Cards);
    let idx = (strength.clamp(1, 5) - 1) as usize;
    let (draw, mut discard, mut may_snap) = if upgraded {
        T::CARDS_TABLE_II[idx]
    } else {
        T::CARDS_TABLE_I[idx]
    };
    let variant = E::action_variant(state, p, ActionKind::Cards);
    let mut snap_count = 1u8;
    if variant == 1 {
        discard = 0;
    } else if variant == 3 {
        may_snap = strength >= if upgraded { 2 } else { 3 };
        snap_count = if upgraded && strength >= 5 { 2 } else { 1 };
    }
    let clever_cost = if variant == 4 {
        Some(if upgraded { 0 } else { 2 })
    } else {
        None
    };
    state.push(Frame::ActCards {
        player: p,
        draw,
        discard,
        may_snap,
        upgraded,
        drawn: 0,
        snap_count,
        clever_cost,
    });
    if variant == 2 {
        state.push(Frame::MarineDigging {
            player: p,
            left: if upgraded { 2 } else { 1 },
        });
    }
    E::advance_break(state, p, 2, data);
}

pub fn options(state: &GameState, frame: &Frame) -> Vec<ActionKey> {
    let Frame::ActCards {
        player: p,
        may_snap,
        upgraded,
        drawn,
        snap_count,
        ..
    } = *frame
    else {
        unreachable!()
    };
    let mut out = Vec::with_capacity(24);
    if !state.deck.is_empty() || !state.discard.is_empty() {
        out.push(ActionKey::Deck);
    }
    if upgraded {
        for i in E::cards_in_range(state, p) {
            out.push(ActionKey::Display(i));
        }
    }
    if may_snap && drawn == 0 {
        let mut occupied: SmallVec<[u8; T::DISPLAY_SIZE]> = SmallVec::new();
        for (i, c) in state.display.iter().enumerate() {
            if c.is_some() {
                occupied.push(i as u8);
            }
        }
        for &i in &occupied {
            out.push(ActionKey::Snap(i));
        }
        if snap_count == 2 {
            for a in 0..occupied.len() {
                for b in (a + 1)..occupied.len() {
                    out.push(ActionKey::SnapTwo(occupied[a], occupied[b]));
                }
            }
        }
    }
    if out.is_empty() {
        out.push(ActionKey::Skip);
    }
    out
}

fn finish_cards_frame(state: &mut GameState, p: u8, clever_cost: Option<i32>) {
    state.stack.pop();
    if let Some(cost) = clever_cost {
        if let Some(ref mut turn) = state.turn {
            turn.after.push(Frame::CardsVariantClever {
                player: p,
                cost,
                paid: false,
            });
        }
    }
}

pub fn apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let (p, draw, discard, upgraded, clever_cost) = match *state.stack.last().unwrap() {
        Frame::ActCards {
            player,
            draw,
            discard,
            upgraded,
            clever_cost,
            ..
        } => (player, draw, discard, upgraded, clever_cost),
        _ => unreachable!(),
    };
    match *option {
        ActionKey::Skip => {
            finish_cards_frame(state, p, clever_cost);
            return;
        }
        ActionKey::Snap(folder) => {
            finish_cards_frame(state, p, clever_cost);
            let card = E::take_from_display(state, folder as usize, data);
            E::to_hand(state, p, card, true);
            return;
        }
        ActionKey::SnapTwo(f1, f2) => {
            finish_cards_frame(state, p, clever_cost);
            let c1 = E::take_from_display(state, f1 as usize, data);
            E::to_hand(state, p, c1, true);
            let c2 = E::take_from_display(state, f2 as usize, data);
            E::to_hand(state, p, c2, true);
            return;
        }
        ActionKey::Deck if !upgraded => {
            for _ in 0..draw {
                if let Some(cid) = E::draw_from_deck(state) {
                    E::to_hand(state, p, cid, false);
                }
            }
            if let Some(Frame::ActCards { ref mut drawn, .. }) = state.stack.last_mut() {
                *drawn = draw;
            }
        }
        ActionKey::Deck => {
            if let Some(cid) = E::draw_from_deck(state) {
                E::to_hand(state, p, cid, false);
            }
            if let Some(Frame::ActCards { ref mut drawn, .. }) = state.stack.last_mut() {
                *drawn += 1;
            }
        }
        ActionKey::Display(folder) => {
            let cid = E::take_from_display(state, folder as usize, data);
            E::to_hand(state, p, cid, true);
            if let Some(Frame::ActCards { ref mut drawn, .. }) = state.stack.last_mut() {
                *drawn += 1;
            }
        }
        _ => panic!("illegal option {option:?} for ActCards"),
    }

    let done = matches!(
        state.stack.last(),
        Some(Frame::ActCards { drawn, draw, .. }) if *drawn >= *draw
    );
    if done {
        finish_cards_frame(state, p, clever_cost);
        if discard > 0 && !state.players[p as usize].hand.is_empty() {
            state.push(Frame::DiscardHand {
                player: p,
                count: discard as i32,
                limit: None,
            });
        }
    }
}

pub fn clever_options(state: &GameState, frame: &Frame) -> Vec<ActionKey> {
    let Frame::CardsVariantClever {
        player: p,
        cost,
        paid,
    } = *frame
    else {
        unreachable!()
    };
    let player = &state.players[p as usize];
    if cost > 0 {
        let mut out = Vec::with_capacity(2);
        if player.money >= cost {
            out.push(ActionKey::Pay);
        }
        out.push(ActionKey::Skip);
        return out;
    }
    let mut out: Vec<ActionKey> = player
        .slots
        .iter()
        .copied()
        .map(ActionKey::Clever)
        .collect();
    if !paid {
        out.push(ActionKey::Skip);
    }
    out
}

pub fn clever_apply(state: &mut GameState, option: &ActionKey) {
    match *option {
        ActionKey::Pay => {
            if let Some(Frame::CardsVariantClever {
                player,
                ref mut cost,
                ref mut paid,
            }) = state.stack.last_mut()
            {
                state.players[*player as usize].money -= *cost;
                *cost = 0;
                *paid = true;
            }
        }
        ActionKey::Clever(action) => {
            let frame = state.stack.pop().unwrap();
            E::move_action_to_front(state, frame.player(), action);
        }
        ActionKey::Skip => {
            state.stack.pop();
        }
        _ => panic!("illegal option {option:?} for CardsVariantClever"),
    }
}
