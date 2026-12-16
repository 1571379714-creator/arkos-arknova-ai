//! All 55 Marine animal abilities + 14 Reef abilities (`arknova/abilities_basic.py`, `abilities_action.py`, `marine.py`).

use crate::data::{AnimalAbility, GameData};
use crate::effects as E;
use crate::ids::{
    ActionKind, BuildingKind, CardId, CardType, Icon, ResourceKind, TokenKind, MAX_PLAYERS,
};
use crate::marine;
use crate::state::{ActionKey, Frame, GameState, MarineEffectSource};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};

fn icons_everywhere(state: &GameState, icon: Icon, data: &GameData) -> i32 {
    state
        .players
        .iter()
        .map(|pl| pl.icons(data)[icon.idx()] as i32)
        .sum()
}

fn draw_into_hand(state: &mut GameState, p: u8, n: usize) {
    for _ in 0..n {
        if let Some(c) = E::draw_from_deck(state) {
            E::to_hand(state, p, c, false);
        }
    }
}

fn offer_pick(state: &mut GameState, p: u8, revealed: Vec<CardId>, keep: usize) {
    if revealed.len() <= keep {
        for c in revealed {
            E::to_hand(state, p, c, false);
        }
    } else {
        state.push(Frame::AbPick {
            player: p,
            cards: revealed,
            count: keep,
        });
    }
}

#[derive(Copy, Clone, Debug)]
enum TargetStat {
    Appeal,
    Conservation,
}

fn ability_targets(
    state: &GameState,
    p: u8,
    stat: TargetStat,
    minimum: i32,
    data: &GameData,
) -> SmallVec<[u8; MAX_PLAYERS]> {
    if state.is_marine() {
        let c225 = data.special.c225;
        let mut eligible: SmallVec<[(u8, i32); MAX_PLAYERS]> = SmallVec::new();
        for (q, pl) in state.players.iter().enumerate() {
            if !pl.has_card(c225) {
                let v = match stat {
                    TargetStat::Appeal => pl.appeal,
                    TargetStat::Conservation => pl.conservation,
                };
                eligible.push((q as u8, v));
            }
        }
        let top = eligible.iter().map(|&(_, v)| v).max().unwrap_or(-1);
        let mut out = SmallVec::new();
        for (q, v) in eligible {
            if v == top && top >= minimum {
                out.push(q);
            }
        }
        return out;
    }
    let mut vals: SmallVec<[i32; MAX_PLAYERS]> = SmallVec::new();
    for pl in &state.players {
        vals.push(match stat {
            TargetStat::Appeal => pl.appeal,
            TargetStat::Conservation => pl.conservation,
        });
    }
    let top = vals.iter().copied().max().unwrap_or(-1);
    let mut out = SmallVec::new();
    if top < minimum {
        return out;
    }
    for (q, &v) in vals.iter().enumerate() {
        let q_u8 = q as u8;
        if v == top && q_u8 != p && E::affected(state, q_u8, data) {
            out.push(q_u8);
        }
    }
    out
}

pub fn offer_pilfer(state: &mut GameState, thief: u8, target: u8, data: &GameData) {
    if state.is_marine() {
        if thief == target || !E::affected(state, target, data) {
            return;
        }
        let victim = &state.players[target as usize];
        if victim.hand.is_empty() {
            pilfer_transfer(state, thief, target, false);
            return;
        }
        if victim.money < 5 {
            pilfer_transfer(state, thief, target, true);
            return;
        }
    }
    state.push(Frame::AbPilfer {
        player: target,
        thief,
    });
}

pub fn pilfer_transfer(state: &mut GameState, thief: u8, victim: u8, give_card: bool) {
    if give_card {
        let n = state.players[victim as usize].hand.len();
        let idx = state.rng.randrange(n);
        let transferred = state.players[victim as usize].hand.remove(idx);
        let public = !state.is_marine();
        E::to_hand(state, thief, transferred, public);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PilferTransfer {
                thief,
                victim,
                card: transferred,
                public,
            }
        });
    } else {
        let paid = state.players[victim as usize].money.min(5);
        state.players[victim as usize].money -= paid;
        state.players[thief as usize].money += paid;
    }
}

pub fn pilfer_stat(state: &mut GameState, p: u8, conservation: bool, data: &GameData) {
    let (stat, minimum) = if conservation {
        (TargetStat::Conservation, 1)
    } else {
        (TargetStat::Appeal, 0)
    };
    let targets = ability_targets(state, p, stat, minimum, data);
    if targets.len() == 1 {
        offer_pilfer(state, p, targets[0], data);
    } else if !targets.is_empty() {
        state.push(Frame::AbPilferPick {
            player: p,
            candidates: targets,
        });
    }
}

pub fn offer_hypnosis(state: &mut GameState, p: u8, target: u8, reach: u8, data: &GameData) {
    if state.is_marine() {
        if target != p && E::affected(state, target, data) {
            E::after_finishing(
                state,
                Frame::MarineHypnosisExecute {
                    player: p,
                    owner: target,
                },
            );
        }
        return;
    }
    let k = (if reach > 0 { reach } else { 1 }) as usize;
    let slots: SmallVec<[ActionKind; 5]> = state.players[target as usize]
        .slots
        .iter()
        .copied()
        .take(k)
        .collect();
    crate::engine::offer_extra_action(state, p, &slots, Some(target), true);
}

/// Unified Marine animal/reef effect executor matching `marine.py:_animal_effect`.
pub fn execute_ability(
    state: &mut GameState,
    p: u8,
    source: MarineEffectSource,
    ab: AnimalAbility,
    data: &GameData,
) {
    match ab {
        AnimalAbility::Appeal(v) => E::gain(state, p, ResourceKind::Appeal, v, source, data),
        AnimalAbility::Conservation(v) => {
            E::gain(state, p, ResourceKind::Conservation, v, source, data)
        }
        AnimalAbility::Reputation(v) => {
            E::gain(state, p, ResourceKind::Reputation, v, source, data)
        }
        AnimalAbility::Money(v) => E::gain(state, p, ResourceKind::Money, v, source, data),
        AnimalAbility::Mark => E::after_finishing(state, Frame::MarineMark { player: p }),
        AnimalAbility::Digging(v) => {
            if state.is_marine() {
                state.push(Frame::MarineDigging { player: p, left: v });
            } else if v > 0 {
                state.push(Frame::AbDig { player: p, left: v });
            }
        }
        AnimalAbility::Trade => {
            state.push(Frame::MarineTrade { player: p });
        }
        AnimalAbility::SharkAttack(v) => {
            if !marine::shark_targets(state, p, data).is_empty() {
                state.push(Frame::MarineSharkAttack {
                    player: p,
                    count: v as usize,
                });
            }
        }
        AnimalAbility::Camouflage => {
            if let MarineEffectSource::Card(cid) = source {
                state.players[p as usize].camouflages.push(cid);
            }
        }
        AnimalAbility::SeaAnimalMagnet => {
            for i in 0..T::DISPLAY_SIZE {
                if let Some(cid) = state.display[i] {
                    if data.card(cid).tags.contains(&Icon::SeaAnimal) {
                        let taken = E::take_from_display(state, i, data);
                        E::to_hand(state, p, taken, true);
                    }
                }
            }
        }
        AnimalAbility::TakeCardInRange => {
            state.push(Frame::MarineTakeInRange { player: p });
        }
        AnimalAbility::ExtraShift => {
            E::offer_return_worker(state, p);
        }
        AnimalAbility::CutDown => {
            let has_empty = state.players[p as usize]
                .zoo
                .buildings
                .iter()
                .any(|b| b.kind == BuildingKind::Enclosure && !b.occupied);
            if has_empty {
                state.push(Frame::MarineSawing { player: p });
            }
        }
        AnimalAbility::Glide(v) => {
            if !state.players[p as usize].hand.is_empty() {
                state.push(Frame::MarineGlide {
                    player: p,
                    count: v as usize,
                });
            }
        }
        AnimalAbility::Pouch(v) => {
            if !state.players[p as usize].hand.is_empty() && v > 0 {
                if state.is_marine() {
                    let src_cid = match source {
                        MarineEffectSource::Card(cid) => cid,
                        MarineEffectSource::Static(_) => CardId::NONE,
                    };
                    state.push(Frame::MarinePouch {
                        player: p,
                        source: src_cid,
                        count: v as usize,
                    });
                } else {
                    state.push(Frame::AbPouch {
                        player: p,
                        left: v as i32,
                    });
                }
            }
        }
        AnimalAbility::Adapt(v) => {
            E::adapt(state, p, v as usize);
        }
        AnimalAbility::ScubaDive => {
            let icons = state.players[p as usize].icons(data);
            let cnt = (icons[Icon::SeaAnimal.idx()] + icons[Icon::Reptile.idx()]) as usize;
            let mut revealed = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                if let Some(c) = E::draw_from_deck(state) {
                    revealed.push(c);
                }
            }
            if revealed
                .iter()
                .any(|&c| data.card(c).card_type == CardType::Sponsor)
            {
                state.push(Frame::MarineScuba {
                    player: p,
                    cards: revealed,
                });
            } else {
                state.discard.extend_from_slice(&revealed);
            }
        }
        AnimalAbility::MonkeyGang => {
            E::search_icon(state, p, Icon::Primate, true, data);
        }
        AnimalAbility::Marketing => {
            state.push(Frame::PaidSponsor {
                player: p,
                token_card: None,
                free_people: false,
            });
        }
        AnimalAbility::Symbiosis => {
            if let MarineEffectSource::Card(src) = source {
                marine::open_symbiosis(state, p, src, smallvec![src], data);
            }
        }
        AnimalAbility::FlockAnimal(_) => {}
        // Basic abilities (`abilities_basic.py`)
        AnimalAbility::Sprint(v) => draw_into_hand(state, p, v as usize),
        AnimalAbility::Jumping(v) => {
            E::advance_break(state, p, v, data);
            E::gain(state, p, ResourceKind::Money, v, source, data);
        }
        AnimalAbility::Inventive(v) => {
            E::gain(state, p, ResourceKind::XToken, v, source, data);
        }
        AnimalAbility::InventiveBear => {
            let n = icons_everywhere(state, Icon::Bear, data).min(3);
            E::gain(state, p, ResourceKind::XToken, n, source, data);
        }
        AnimalAbility::InventivePrimary => {
            let n = state.players[p as usize].icons(data)[Icon::Primate.idx()];
            let amt = if n >= 5 {
                3
            } else if n >= 3 {
                2
            } else if n >= 1 {
                1
            } else {
                0
            };
            E::gain(state, p, ResourceKind::XToken, amt, source, data);
        }
        AnimalAbility::Pack => {
            let amt = state.players[p as usize].icons(data)[Icon::Predator.idx()] as i32;
            E::gain(state, p, ResourceKind::Appeal, amt, source, data);
        }
        AnimalAbility::PettingZooAnimal => {
            let amt = 3 * (state.players[p as usize].icons(data)[Icon::Pet.idx()] as i32);
            E::gain(state, p, ResourceKind::Appeal, amt, source, data);
        }
        AnimalAbility::WaterAffinity(v) => {
            if let MarineEffectSource::Card(cid) = source {
                let player = &state.players[p as usize];
                if let Some((bid, _)) = player.housing_of(cid) {
                    let bld = player.zoo.buildings[bid as usize];
                    if player.zoo.adjacent_terrain(
                        &data.map(player.zoo.map_id).bits,
                        bld.cells,
                        crate::ids::Terrain::Water,
                    ) > 0
                    {
                        E::gain(state, p, ResourceKind::Appeal, v, source, data);
                    }
                }
            }
        }
        AnimalAbility::IconicAnimal(icon) => {
            let amt = icons_everywhere(state, icon, data).min(8);
            E::gain(state, p, ResourceKind::Appeal, amt, source, data);
        }
        AnimalAbility::FullThroated => {
            E::gain(state, p, ResourceKind::Worker, 1, source, data);
        }
        AnimalAbility::Perception4 => {
            let mut revealed = Vec::with_capacity(4);
            for _ in 0..4 {
                if let Some(c) = E::draw_from_deck(state) {
                    revealed.push(c);
                }
            }
            offer_pick(state, p, revealed, 2);
        }
        AnimalAbility::Scavenging(v) => {
            state.rng.shuffle(&mut state.discard);
            let take_n = (v as usize).min(state.discard.len());
            let mut taken = Vec::with_capacity(take_n);
            for _ in 0..take_n {
                if let Some(c) = state.discard.pop() {
                    taken.push(c);
                }
            }
            offer_pick(state, p, taken, 1);
        }
        AnimalAbility::Hunter(v) => {
            E::run_hunter(state, p, v as usize, data);
        }
        AnimalAbility::Snapping(n) => {
            state.push(Frame::AbSnap {
                player: p,
                left: n as i32,
                can_replenish: false,
                replenish_between: n > 1,
                mandatory: false,
            });
        }
        AnimalAbility::SponsorMagnet => {
            for i in 0..T::DISPLAY_SIZE {
                if let Some(cid) = state.display[i] {
                    if data.card(cid).card_type == CardType::Sponsor {
                        let taken = E::take_from_display(state, i, data);
                        E::to_hand(state, p, taken, true);
                    }
                }
            }
        }
        AnimalAbility::SunBathing(v) => {
            if !state.players[p as usize].hand.is_empty() && v > 0 {
                state.push(Frame::AbSun { player: p, left: v });
            }
        }
        AnimalAbility::Resistance => {
            let mut drawn: SmallVec<[CardId; 2]> = SmallVec::new();
            if state.is_marine() {
                for _ in 0..2 {
                    if state.final_deck.is_empty() && !state.final_discard.is_empty() {
                        std::mem::swap(&mut state.final_deck, &mut state.final_discard);
                        state.rng.shuffle(&mut state.final_deck);
                        crate::public_events::emit_if(state.probing_venom, || {
                            crate::public_events::PublicEvent::FinalDeckReshuffled
                        });
                    }
                    if let Some(c) = state.final_deck.pop() {
                        crate::public_events::emit_if(state.probing_venom, || {
                            crate::public_events::PublicEvent::FinalDeckPopped
                        });
                        drawn.push(c);
                    }
                }
            } else {
                for _ in 0..2 {
                    if let Some(c) = state.final_deck.pop() {
                        crate::public_events::emit_if(state.probing_venom, || {
                            crate::public_events::PublicEvent::FinalDeckPopped
                        });
                        drawn.push(c);
                    }
                }
            }
            if drawn.len() == 1 {
                state.players[p as usize].final_cards.push(drawn[0]);
            } else if !drawn.is_empty() {
                state.push(Frame::AbResist {
                    player: p,
                    cards: drawn,
                });
            }
        }
        AnimalAbility::Assertion => {
            if !state.base_project_deck.is_empty() {
                state.push(Frame::AbProject {
                    player: p,
                    only: None,
                });
            }
        }
        AnimalAbility::Dominance => {
            let c108 = data.special.c108;
            if state.base_project_deck.contains(&c108) {
                state.push(Frame::AbProject {
                    player: p,
                    only: Some(c108),
                });
            }
        }
        // Action abilities (`abilities_action.py`)
        AnimalAbility::Clever => {
            E::after_finishing(state, Frame::Clever { player: p });
        }
        AnimalAbility::Boost(action) => {
            E::after_finishing(state, Frame::AbBoost { player: p, action });
        }
        AnimalAbility::Multiplier(action) => {
            E::add_action_token(state, p, action, TokenKind::Multiplier);
        }
        AnimalAbility::Action(action) => {
            crate::engine::offer_extra_action(state, p, &[action], None, true);
        }
        AnimalAbility::Determination => {
            crate::engine::offer_extra_action(state, p, &ActionKind::ALL, None, false);
        }
        AnimalAbility::Posturing(v) => {
            let is_tile = matches!(source, MarineEffectSource::Static("posturing_3"));
            let n = if v > 0 { v } else { 1 };
            let kinds = smallvec![(BuildingKind::Kiosk, 1), (BuildingKind::Pavilion, 1)];
            if !state.is_marine() || is_tile {
                for _ in 0..n {
                    state.push(Frame::FreeBuild {
                        player: p,
                        kinds: kinds.clone(),
                        left: 0,
                    });
                }
            } else {
                state.push(Frame::FreeBuild {
                    player: p,
                    kinds,
                    left: n,
                });
            }
        }
        AnimalAbility::Peacocking => {
            state.push(Frame::FreeBuild {
                player: p,
                kinds: smallvec![(BuildingKind::Aviary, 5)],
                left: 0,
            });
        }
        AnimalAbility::Venom(v) => {
            let my_appeal = state.players[p as usize].appeal;
            let count = (if v > 0 { v } else { 1 }) as usize;
            let n_p = state.n_players();
            for q in 0..n_p {
                let q_u8 = q as u8;
                if q_u8 == p
                    || state.players[q].appeal <= my_appeal
                    || !E::affected(state, q_u8, data)
                {
                    continue;
                }
                if state.is_marine() {
                    let slots: SmallVec<[ActionKind; 5]> =
                        state.players[q].slots.iter().copied().take(count).collect();
                    for act in slots {
                        E::add_action_token(state, q_u8, act, TokenKind::Venom);
                    }
                } else {
                    let slots: SmallVec<[ActionKind; 5]> = state.players[q].slots.clone();
                    let mut left = count;
                    for act in slots {
                        if left == 0 {
                            break;
                        }
                        if E::add_action_token(state, q_u8, act, TokenKind::Venom) {
                            left -= 1;
                        }
                    }
                }
            }
        }
        AnimalAbility::Constriction => {
            let my_app = state.players[p as usize].appeal;
            let my_cons = state.players[p as usize].conservation;
            let n_p = state.n_players();
            for q in 0..n_p {
                let q_u8 = q as u8;
                if q_u8 == p || !E::affected(state, q_u8, data) {
                    continue;
                }
                let left = usize::from(state.players[q].appeal > my_app)
                    + usize::from(state.players[q].conservation > my_cons);
                if state.is_marine() {
                    if left > 0 {
                        let len = state.players[q].slots.len();
                        let start = len.saturating_sub(left);
                        let slots: SmallVec<[ActionKind; 5]> =
                            state.players[q].slots[start..].iter().copied().collect();
                        for act in slots {
                            E::add_action_token(state, q_u8, act, TokenKind::Constriction);
                        }
                    }
                } else {
                    let slots: SmallVec<[ActionKind; 5]> = state.players[q].slots.clone();
                    let mut rem = left;
                    for act in slots.into_iter().rev() {
                        if rem == 0 {
                            break;
                        }
                        if E::add_action_token(state, q_u8, act, TokenKind::Constriction) {
                            rem -= 1;
                        }
                    }
                }
            }
        }
        AnimalAbility::Pilfering1 => {
            pilfer_stat(state, p, false, data);
        }
        AnimalAbility::Pilfering2 => {
            if state.is_marine() {
                state.push(Frame::MarinePilferConservation { player: p });
                pilfer_stat(state, p, false, data);
            } else {
                pilfer_stat(state, p, true, data);
                pilfer_stat(state, p, false, data);
            }
        }
        AnimalAbility::Hypnosis(reach) => {
            let targets = ability_targets(state, p, TargetStat::Appeal, 0, data);
            if targets.len() == 1 {
                offer_hypnosis(state, p, targets[0], reach, data);
            } else if !targets.is_empty() {
                state.push(Frame::AbHypnosisPick {
                    player: p,
                    candidates: targets,
                    reach,
                });
            }
        }
    }
}

// ---- Choice handlers for ability frames -------------------------------------

pub fn ab_pick_apply(state: &mut GameState, option: &ActionKey) {
    let ActionKey::Pick(cid) = *option else {
        panic!("bad option {option:?} for AbPick");
    };
    let (p, done) = {
        let Frame::AbPick {
            player,
            ref mut cards,
            ref mut count,
        } = *state.stack.last_mut().unwrap()
        else {
            unreachable!()
        };
        let pos = cards.iter().position(|&c| c == cid).unwrap();
        cards.remove(pos);
        *count -= 1;
        (player, *count == 0 || cards.is_empty())
    };
    E::to_hand(state, p, cid, false);
    if done {
        let frame = state.stack.pop().unwrap();
        if let Frame::AbPick { cards, .. } = frame {
            state.discard.extend_from_slice(&cards);
        }
    }
}

pub fn ab_resist_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let Frame::AbResist { player: p, cards } = frame else {
        unreachable!()
    };
    let ActionKey::Keep(ref keep) = *option else {
        panic!("bad option {option:?} for AbResist");
    };
    let kept = keep[0];
    state.players[p as usize].final_cards.push(kept);
    if state.is_marine() {
        for &c in &cards {
            if c != kept {
                state.final_discard.push(c);
            }
        }
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::FinalDiscardToPile {
                player: p,
                cards: cards.iter().copied().filter(|&c| c != kept).collect(),
            }
        });
    } else {
        for &c in &cards {
            if c != kept {
                state.final_deck.insert(0, c);
                let fd_len = state.final_deck.len();
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::FinalDiscardToBottom {
                        player: p,
                        card: c,
                        final_deck_len_after: fd_len,
                    }
                });
            }
        }
    }
}

pub fn ab_dig_options(state: &GameState, p: u8) -> Vec<ActionKey> {
    let mut opts: Vec<ActionKey> = state
        .display
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.map(|_| ActionKey::DiscardDisplay(i as u8)))
        .collect();
    for &c in &state.players[p as usize].hand {
        opts.push(ActionKey::DiscardHand(c));
    }
    opts.push(ActionKey::Done);
    opts
}

pub fn ab_dig_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let (p, pop_now) = {
        let Frame::AbDig {
            player,
            ref mut left,
        } = *state.stack.last_mut().unwrap()
        else {
            unreachable!()
        };
        *left -= 1;
        let pop_now = matches!(option, ActionKey::Done) || *left <= 0;
        (player, pop_now)
    };
    if pop_now {
        state.stack.pop();
    }
    match *option {
        ActionKey::DiscardDisplay(folder) => {
            E::discard_from_display(state, folder as usize, true, data);
        }
        ActionKey::DiscardHand(cid) => {
            let drawn = E::draw_from_deck(state);
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == cid).unwrap();
            hand.remove(pos);
            state.discard.push(cid);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: cid,
                }
            });
            if let Some(d) = drawn {
                E::to_hand(state, p, d, false);
            }
        }
        ActionKey::Done => {}
        _ => panic!("illegal option {option:?} for AbDig"),
    }
}

/// Resolve animal abilities in Base game (`abilities.py:resolve`), pushing in reversed printed order.
pub fn resolve_base(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let abs: SmallVec<[AnimalAbility; 4]> = data
        .card(card_id)
        .active_marine_abilities(state.peaceful)
        .iter()
        .copied()
        .collect();
    for ab in abs.into_iter().rev() {
        if matches!(ab, AnimalAbility::FlockAnimal(_)) {
            continue;
        }
        execute_ability(state, p, MarineEffectSource::Card(card_id), ab, data);
    }
}

pub fn ab_project_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    if let ActionKey::TakeCard(cid) = *option {
        let pos = state
            .base_project_deck
            .iter()
            .position(|&c| c == cid)
            .unwrap();
        state.base_project_deck.remove(pos);
        E::to_hand(state, frame.player(), cid, true);
    }
}

pub fn ab_boost_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let Frame::AbBoost { player: p, action } = frame else {
        unreachable!()
    };
    if let ActionKey::Boost(slot) = *option {
        let slots = &mut state.players[p as usize].slots;
        let pos = slots.iter().position(|&a| a == action).unwrap();
        slots.remove(pos);
        slots.insert((slot - 1) as usize, action);
    }
}
