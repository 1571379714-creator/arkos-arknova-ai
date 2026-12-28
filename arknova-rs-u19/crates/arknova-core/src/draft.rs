//! 3-round Marine Worlds physical action-card draft (`arknova/draft.py`).

use crate::ids::{ActionCardVariant, MAX_PLAYERS};
use crate::state::{ActionDraftState, ActionKey, Frame, GameState};
use smallvec::SmallVec;

pub fn begin(state: &mut GameState) {
    let n = state.n_players();
    let mut deck = ActionCardVariant::ALL_20.to_vec();
    state.rng.shuffle(&mut deck);
    let mut packets: SmallVec<[SmallVec<[ActionCardVariant; 3]>; MAX_PLAYERS]> = SmallVec::new();
    for i in 0..n {
        let mut pkt = SmallVec::new();
        pkt.extend_from_slice(&deck[i * 3..(i + 1) * 3]);
        packets.push(pkt);
    }
    let mut pool = SmallVec::new();
    pool.extend_from_slice(&deck[n * 3..]);

    let mut kept = SmallVec::new();
    let mut required = SmallVec::new();
    let mut final_picks = SmallVec::new();
    let mut submitted = SmallVec::new();
    for _ in 0..n {
        kept.push(SmallVec::new());
        required.push(None);
        final_picks.push(None);
        submitted.push(false);
    }

    state.action_draft = Some(ActionDraftState {
        round: 1,
        packets,
        pool,
        kept,
        required,
        final_picks,
        submitted,
    });
    schedule(state);
}

pub fn schedule(state: &mut GameState) {
    let n = state.n_players();
    state.push(Frame::DraftRound { player: 0 });
    for seat in (0..n).rev() {
        state.push(Frame::ActionDraft { player: seat as u8 });
    }
}

pub fn options(state: &GameState, player: u8) -> Vec<ActionKey> {
    let d = state
        .action_draft
        .as_ref()
        .expect("action_draft missing during ActionDraft");
    let seat = player as usize;
    if d.round < 3 {
        d.packets[seat]
            .iter()
            .copied()
            .map(ActionKey::DraftPick)
            .collect()
    } else {
        let kept = &d.kept[seat];
        let req = d.required[seat];
        let mut out = Vec::with_capacity(6);
        for i in 0..kept.len() {
            for j in (i + 1)..kept.len() {
                let a = kept[i];
                let b = kept[j];
                if a.action != b.action && (req.is_none() || req == Some(a) || req == Some(b)) {
                    out.push(ActionKey::DraftFinal(a, b));
                }
            }
        }
        out
    }
}

pub fn apply(state: &mut GameState, player: u8, option: &ActionKey) {
    let seat = player as usize;
    let d = state
        .action_draft
        .as_mut()
        .expect("action_draft missing during apply");
    if d.round < 3 {
        if let ActionKey::DraftPick(card) = *option {
            let pos = d.packets[seat]
                .iter()
                .position(|&c| c == card)
                .expect("draft card not in packet");
            d.packets[seat].remove(pos);
            d.kept[seat].push(card);
            let round_now = d.round;
            let probing = state.probing_venom;
            let passed = &d.packets[seat];
            crate::public_events::emit_if(probing, || {
                crate::public_events::PublicEvent::DraftPassed {
                    player,
                    round: round_now,
                    passed: passed.clone(),
                }
            });
        } else {
            panic!("invalid option {option:?} for draft round {}", d.round);
        }
    } else if let ActionKey::DraftFinal(a, b) = *option {
        d.final_picks[seat] = Some([a, b]);
    } else {
        panic!("invalid option {option:?} for draft round 3");
    }
    d.submitted[seat] = true;
}

pub fn advance(state: &mut GameState) -> Option<SmallVec<[[ActionCardVariant; 2]; MAX_PLAYERS]>> {
    let n = state.n_players();
    let round = state
        .action_draft
        .as_ref()
        .expect("action_draft missing in advance")
        .round;
    if round == 3 {
        let d = state.action_draft.take().unwrap();
        let mut out = SmallVec::new();
        for seat in 0..n {
            out.push(
                d.final_picks[seat]
                    .unwrap_or_else(|| panic!("seat {seat} final draft pick missing")),
            );
        }
        return Some(out);
    }

    // Rotate packets (`packets[-1:] + packets[:-1]`).
    {
        let d = state.action_draft.as_mut().unwrap();
        d.packets.rotate_right(1);
        d.round += 1;
        d.submitted.fill(false);
    }

    if state.action_draft.as_ref().unwrap().round == 3 {
        for seat in 0..n {
            let need_complement = {
                let d = state.action_draft.as_mut().unwrap();
                let pkt = d.packets[seat].clone();
                d.kept[seat].extend_from_slice(&pkt);
                let first_act = d.kept[seat][0].action;
                d.kept[seat].iter().all(|c| c.action == first_act)
            };
            if need_complement {
                let first_act = state.action_draft.as_ref().unwrap().kept[seat][0].action;
                let eligible: SmallVec<[ActionCardVariant; 14]> = state
                    .action_draft
                    .as_ref()
                    .unwrap()
                    .pool
                    .iter()
                    .copied()
                    .filter(|c| c.action != first_act)
                    .collect();
                let card = *state.rng.choice(&eligible).expect("non-empty eligible");
                let d = state.action_draft.as_mut().unwrap();
                let pos = d
                    .pool
                    .iter()
                    .position(|&c| c == card)
                    .expect("complement card not in pool");
                d.pool.remove(pos);
                d.required[seat] = Some(card);
                d.kept[seat].push(card);
            }
        }
        let d = state.action_draft.as_mut().unwrap();
        for pkt in &mut d.packets {
            pkt.clear();
        }
    }
    schedule(state);
    None
}
